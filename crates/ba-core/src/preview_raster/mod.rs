//! Headless, deterministic workbench previews. Right-handed, Y up, camera
//! looking down -Z. Inputs are world-space polygons (including smooth flags).
//! Pixels are top-left first, straight sRGB RGBA; depth is positive axial
//! camera distance, or infinity for background.
use crate::bmesh::Mesh;
use anyhow::{Result, bail, ensure};
use glam::{Mat4, Vec2, Vec3};
use std::sync::{Arc, OnceLock};

mod clip;
mod draw;
mod gpu;
mod scene;

pub use scene::{
    Instance, InstanceCloud, MeshKey, PreparedMesh, PreparedScene, TRI_SMOOTH, TRI_WIRE_0,
    TRI_WIRE_1, TRI_WIRE_2, unit_octahedron_mesh,
};

#[derive(Debug, Clone, Copy)]
pub enum Projection {
    Perspective { vertical_fov: f32 },
    Orthographic { height: f32 },
}

#[derive(Debug, Clone, Copy)]
pub struct Camera {
    pub eye: Vec3,
    pub target: Vec3,
    pub up: Vec3,
    pub projection: Projection,
    pub near: f32,
    pub far: f32,
    /// Normalized sensor shift in viewport fractions (Blender `shift_x` /
    /// `shift_y` scaled by `viewfac / pixel_dim`). Positive shifts move the
    /// camera window right/up (moving projected scene points left/down).
    pub shift: Vec2,
    /// Pixel aspect ratio (`pixel_aspect_x / pixel_aspect_y`, default 1.0).
    pub pixel_aspect: f32,
}
impl Default for Camera {
    fn default() -> Self {
        Self {
            eye: Vec3::new(0., 0., 5.),
            target: Vec3::ZERO,
            up: Vec3::Y,
            projection: Projection::Perspective {
                vertical_fov: 45f32.to_radians(),
            },
            near: 0.01,
            far: 10000.,
            shift: Vec2::ZERO,
            pixel_aspect: 1.0,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Preset {
    Workbench,
    Wireframe,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Shading {
    /// Use the mesh's per-polygon smooth flags.
    Clay,
    Flat,
    Smooth,
    /// Analytic studio matcap with specular lobe and rim.
    Matcap,
}

/// Requested execution device for preview rasterization.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Device {
    #[default]
    Auto,
    Cpu,
    Gpu,
}

/// Actual backend that produced a rendered preview frame.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Backend {
    Cpu,
    Gpu,
}

/// Persistent GPU preview buffer cache counters.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GpuCacheStats {
    pub uploads: u64,
    pub hits: u64,
    pub frames: u64,
    pub cached_meshes: usize,
}

#[derive(Clone, Copy, Debug)]
pub struct Settings {
    pub width: usize,
    pub height: usize,
    pub preset: Preset,
    pub shading: Shading,
    pub background: [u8; 4],
    pub clay: [u8; 3],
    pub ink: [u8; 3],
    /// 2x2 ordered supersampling, resolved per tile.
    pub ssaa: bool,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            width: 512,
            height: 512,
            preset: Preset::Workbench,
            shading: Shading::Clay,
            background: [48, 50, 55, 255],
            clay: [215, 210, 202],
            ink: [14, 15, 17],
            ssaa: false,
        }
    }
}

#[derive(Debug, PartialEq)]
pub struct Frame {
    pub width: usize,
    pub height: usize,
    pub rgba: Vec<[u8; 4]>,
    pub depth: Vec<f32>,
}

pub(super) struct View {
    pub(super) world_to_view: Mat4,
    pub(super) half: Vec2,
    pub(super) scale: Vec2,
    pub(super) shift_ndc: Vec2,
    pub(super) perspective: bool,
    pub(super) near: f32,
    pub(super) far: f32,
}

impl View {
    fn new(c: Camera, w: usize, h: usize) -> Result<Self> {
        let extent = match c.projection {
            Projection::Perspective { vertical_fov: f } => {
                ensure!(f > 0. && f < std::f32::consts::PI, "invalid FOV (radians)");
                (f * 0.5).tan()
            }
            Projection::Orthographic { height } => height * 0.5,
        };
        let dir = c.target - c.eye;
        ensure!(
            dir.normalize_or_zero()
                .cross(c.up.normalize_or_zero())
                .length_squared()
                > 1e-12,
            "invalid camera basis"
        );
        let pixel_aspect = if c.pixel_aspect.is_finite() && c.pixel_aspect > 0. {
            c.pixel_aspect
        } else {
            1.0
        };
        let shift_ndc = if c.shift.is_finite() {
            c.shift * 2.0
        } else {
            Vec2::ZERO
        };
        let world_to_view = Mat4::look_at_rh(c.eye, c.target, c.up.normalize());
        let half = Vec2::new(w as f32, h as f32) * 0.5;
        let scale = Vec2::new(h as f32 / (w as f32 * pixel_aspect), 1.) / extent;
        ensure!(
            world_to_view.is_finite()
                && extent > 0.
                && extent.is_finite()
                && scale.is_finite()
                && shift_ndc.is_finite()
                && c.near > 0.
                && c.far.is_finite()
                && c.far > c.near,
            "invalid camera frustum"
        );
        Ok(Self {
            world_to_view,
            half,
            scale,
            shift_ndc,
            perspective: matches!(c.projection, Projection::Perspective { .. }),
            near: c.near,
            far: c.far,
        })
    }
    fn transform(&self, p: Vec3) -> Vec3 {
        let p = self.world_to_view.transform_point3(p);
        let z = -p.z;
        let w = if self.perspective { z } else { 1. };
        (p.truncate() * self.scale - self.shift_ndc * w).extend(z)
    }
    #[inline(always)]
    fn w(&self, p: Vec3) -> f32 {
        if self.perspective { p.z } else { 1. }
    }
    #[inline(always)]
    fn project(&self, p: Vec3) -> Vec2 {
        (Vec2::ONE + Vec2::new(p.x, -p.y) / self.w(p)) * self.half
    }
}

impl Camera {
    /// Pixel-edge coordinates and axial depth. None outside the frustum.
    pub fn project(self, point: Vec3, width: usize, height: usize) -> Result<Option<Vec3>> {
        ensure!(width > 0 && height > 0, "empty frame");
        let view = View::new(self, width, height)?;
        let p = view.transform(point);
        Ok((p.is_finite()
            && (view.near..=view.far).contains(&p.z)
            && p.truncate().abs().max_element() <= view.w(p))
        .then(|| view.project(p).extend(p.z)))
    }
}

fn pixels(w: usize, h: usize, ssaa: bool) -> Result<(usize, usize, usize)> {
    let factor = if ssaa { 2usize } else { 1usize };
    let (Some(sw), Some(sh), Some(n)) = (w.checked_mul(factor), h.checked_mul(factor), w.checked_mul(h))
    else {
        bail!("invalid frame dimensions");
    };
    ensure!(
        w > 0
            && h > 0
            && u32::try_from(sw).is_ok()
            && u32::try_from(sh).is_ok()
            && n.checked_mul(4).is_some_and(|b| b <= isize::MAX as usize),
        "invalid frame dimensions"
    );
    Ok((n, sw, sh))
}

#[inline]
fn gpu_disabled_by_env() -> bool {
    std::env::var("BAKU_GPU").as_deref() == Ok("0")
}

/// Exact IEC 61966-2-1 sRGB-to-linear conversion for an 8-bit channel value.
#[inline]
pub fn srgb_to_linear_u8(u: u8) -> f32 {
    static TABLE: OnceLock<[f32; 256]> = OnceLock::new();
    let table = TABLE.get_or_init(|| {
        std::array::from_fn(|i| {
            let s = i as f32 / 255.0;
            if s <= 0.04045 {
                s / 12.92
            } else {
                ((s + 0.055) / 1.055).powf(2.4)
            }
        })
    });
    table[usize::from(u)]
}

/// Deterministic CPU-only preview render of a [`Mesh`]. Never probes or
/// initializes the GPU backend.
pub fn render(mesh: &Mesh, camera: Camera, settings: Settings) -> Result<Frame> {
    let (_, sw, sh) = pixels(settings.width, settings.height, settings.ssaa)?;
    let view = View::new(camera, sw, sh)?;
    let (chunks, grid) = clip::prepare_bmesh(mesh, &view, &settings, sw, sh)?;
    Ok(draw::rasterize(
        chunks,
        grid,
        &settings,
        view.perspective,
        true,
    ))
}

/// Render a [`Mesh`] using the requested [`Device`].
pub fn render_with_device(
    mesh: &Mesh,
    camera: Camera,
    settings: Settings,
    device: Device,
) -> Result<Frame> {
    if device == Device::Cpu || (device == Device::Auto && gpu_disabled_by_env()) {
        return render(mesh, camera, settings);
    }
    let prepared = Arc::new(PreparedMesh::from_bmesh(mesh)?);
    let scene = PreparedScene::from_mesh(prepared);
    render_scene_opts(&scene, camera, settings, device, true).map(|(frame, _)| frame)
}

/// Render a [`PreparedScene`] with depth output enabled.
pub fn render_scene(
    scene: &PreparedScene,
    camera: Camera,
    settings: Settings,
    device: Device,
) -> Result<(Frame, Backend)> {
    render_scene_opts(scene, camera, settings, device, true)
}

/// Render a [`PreparedScene`] using `device`. When `need_depth` is `false`,
/// `Frame::depth` is left empty to skip depth allocation, conversion, and
/// GPU readback.
pub fn render_scene_opts(
    scene: &PreparedScene,
    camera: Camera,
    settings: Settings,
    device: Device,
    need_depth: bool,
) -> Result<(Frame, Backend)> {
    let (_, sw, sh) = pixels(settings.width, settings.height, settings.ssaa)?;
    let view = View::new(camera, sw, sh)?;
    match device {
        Device::Cpu => {
            let (chunks, grid) = clip::prepare_scene(scene, &view, &settings, sw, sh)?;
            let frame = draw::rasterize(chunks, grid, &settings, view.perspective, need_depth);
            Ok((frame, Backend::Cpu))
        }
        Device::Gpu => {
            let frame = gpu::render_scene(scene, &view, &settings, need_depth)?;
            Ok((frame, Backend::Gpu))
        }
        Device::Auto => {
            if !gpu_disabled_by_env()
                && let Ok(frame) = gpu::render_scene(scene, &view, &settings, need_depth)
            {
                return Ok((frame, Backend::Gpu));
            }
            let (chunks, grid) = clip::prepare_scene(scene, &view, &settings, sw, sh)?;
            let frame = draw::rasterize(chunks, grid, &settings, view.perspective, need_depth);
            Ok((frame, Backend::Cpu))
        }
    }
}

/// Release idle GPU preview resources and cached mesh buffers.
pub fn release_idle() {
    gpu::release_idle();
}

/// Return `true` if a GPU preview adapter is available (and `BAKU_GPU != 0`).
pub fn gpu_available() -> bool {
    !gpu_disabled_by_env() && gpu::is_available()
}

/// Return GPU preview cache counters.
pub fn gpu_stats() -> GpuCacheStats {
    gpu::stats()
}

/// Row-major contact sheet; unused cells retain the background overhead-free.
/// Prepares the mesh once and renders all cameras deterministically on CPU.
pub fn contact_sheet(
    mesh: &Mesh,
    cameras: &[Camera],
    columns: usize,
    settings: Settings,
) -> Result<Frame> {
    ensure!(columns > 0 && !cameras.is_empty(), "empty contact sheet");
    let width = settings.width.checked_mul(columns).unwrap_or_default();
    let height = settings
        .height
        .checked_mul(cameras.len().div_ceil(columns))
        .unwrap_or_default();
    let (n, _, _) = pixels(width, height, false)?;
    let _ = pixels(settings.width, settings.height, settings.ssaa)?;
    let scene = PreparedScene::from_mesh(Arc::new(PreparedMesh::from_bmesh(mesh)?));
    let mut sheet = Frame {
        width,
        height,
        rgba: vec![settings.background; n],
        depth: vec![f32::INFINITY; n],
    };
    for (i, &camera) in cameras.iter().enumerate() {
        let (cell, _) = render_scene_opts(&scene, camera, settings, Device::Cpu, true)?;
        for y in 0..cell.height {
            let dst = (i / columns * cell.height + y) * width + i % columns * cell.width;
            let src = y * cell.width;
            sheet.rgba[dst..dst + cell.width].copy_from_slice(&cell.rgba[src..src + cell.width]);
            sheet.depth[dst..dst + cell.width].copy_from_slice(&cell.depth[src..src + cell.width]);
        }
    }
    Ok(sheet)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bmesh::Face;
    fn square() -> Mesh {
        Mesh {
            positions: vec![
                Vec3::new(-1., -1., 0.),
                Vec3::new(1., -1., 0.),
                Vec3::new(1., 1., 0.),
                Vec3::new(-1., 1., 0.),
            ],
            faces: vec![Face::new([0, 1, 2, 3])],
            ..Default::default()
        }
    }
    #[test]
    fn hidden_edges_and_tessellation_are_not_inked() {
        let settings = Settings {
            width: 64,
            height: 64,
            preset: Preset::Wireframe,
            ssaa: true,
            ..Default::default()
        };
        let camera = Camera {
            projection: Projection::Orthographic { height: 4. },
            ..Default::default()
        };
        let mut mesh = square();
        let front = render(&mesh, camera, settings).unwrap();
        assert_eq!(
            front.depth.iter().filter(|z| z.is_finite()).count(),
            32 * 32
        );
        assert_eq!(front.rgba[32 * 64 + 16][..3], settings.ink);
        assert_ne!(front.rgba[32 * 64 + 32][..3], settings.ink);
        mesh.positions
            .extend(square().positions.iter().map(|&p| p * 0.5 - Vec3::Z));
        mesh.faces.insert(0, Face::new([4, 5, 6, 7]));
        assert_eq!(render(&mesh, camera, settings).unwrap(), front);
        let views = [
            camera,
            Camera {
                eye: -camera.eye,
                ..camera
            },
        ];
        let sheet = contact_sheet(&mesh, &views, 2, settings).unwrap();
        assert_eq!(sheet.width, 128);
        assert_eq!(sheet.depth[32 * 128 + 32], 5.);
        assert_eq!(sheet.depth[32 * 128 + 96], 4.);
    }
    #[test]
    fn near_plane_clip_keeps_visible_fragment() {
        let mut mesh = square();
        mesh.positions[0].z = 5.1;
        let camera = Camera {
            near: 1.,
            ..Default::default()
        };
        let frame = render(
            &mesh,
            camera,
            Settings {
                width: 64,
                height: 64,
                ..Default::default()
            },
        )
        .unwrap();
        assert!(frame.depth.iter().any(|&d| d > 1. && d < 2.));
        assert!(frame.depth.iter().all(|&d| d >= 0.9999));
        assert!(camera.project(mesh.positions[0], 64, 64).unwrap().is_none());
        assert!(
            render(
                &mesh,
                Camera {
                    target: camera.eye,
                    ..camera
                },
                Settings::default()
            )
            .is_err()
        );
    }
    #[test]
    fn prepared_scene_matches_raw_and_skips_depth_when_unneeded() {
        let mesh = square();
        let scene = PreparedScene::from_mesh(Arc::new(PreparedMesh::from_bmesh(&mesh).unwrap()));
        assert_eq!(scene.triangle_count(), 2);
        let camera = Camera::default();
        let settings = Settings {
            width: 128,
            height: 96,
            background: [0, 0, 0, 0],
            ssaa: true,
            ..Default::default()
        };
        let raw = render(&mesh, camera, settings).unwrap();
        let (cached, backend) = render_scene(&scene, camera, settings, Device::Cpu).unwrap();
        assert_eq!(backend, Backend::Cpu);
        assert_eq!(raw, cached);
        let (rgba_only, _) =
            render_scene_opts(&scene, camera, settings, Device::Cpu, false).unwrap();
        assert_eq!(rgba_only.rgba, raw.rgba);
        assert!(rgba_only.depth.is_empty());
        assert_eq!(srgb_to_linear_u8(0), 0.0);
        assert!((srgb_to_linear_u8(255) - 1.0).abs() < 1e-6);
    }
}
