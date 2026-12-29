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
    Instance, InstanceCloud, MeshKey, PointCloud, PreparedMesh, PreparedScene, TRI_SMOOTH,
    TRI_WIRE_0, TRI_WIRE_1, TRI_WIRE_2, unit_octahedron_mesh,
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

    static GPU_TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

    fn arc4(items: Vec<[f32; 4]>) -> Arc<[[f32; 4]]> {
        Arc::from(items)
    }

    fn point_cloud(
        key: MeshKey,
        parent: Mat4,
        points: Vec<[f32; 4]>,
        colors: Option<Vec<[f32; 4]>>,
    ) -> PointCloud {
        PointCloud {
            key,
            parent,
            points: arc4(points),
            colors: colors.map(arc4),
        }
    }

    fn quad_mesh(half: f32, z: f32) -> Mesh {
        Mesh {
            positions: vec![
                Vec3::new(-half, -half, z),
                Vec3::new(half, -half, z),
                Vec3::new(half, half, z),
                Vec3::new(-half, half, z),
            ],
            faces: vec![Face::new([0, 1, 2, 3])],
            ..Default::default()
        }
    }

    fn scene_with_quad(quad: &Mesh, clouds: Vec<PointCloud>) -> PreparedScene {
        PreparedScene {
            instances: vec![Instance {
                mesh: Arc::new(PreparedMesh::from_bmesh(quad).unwrap()),
                transform: Mat4::IDENTITY,
                flipped: false,
            }],
            instance_clouds: Vec::new(),
            point_clouds: clouds,
        }
    }

    #[test]
    fn gpu_point_cloud_analytic_sphere_depth_and_mesh_intersection() {
        if !gpu_available() {
            return;
        }
        let _guard = GPU_TEST_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let quad = quad_mesh(3.0, 0.0);
        let cloud = point_cloud(
            MeshKey::fresh_bmesh(),
            Mat4::IDENTITY,
            vec![[0.0, 0.0, 0.0, 1.0]],
            Some(vec![[0.9, 0.2, 0.2, 1.0]]),
        );
        let scene = scene_with_quad(&quad, vec![cloud]);
        let camera = Camera::default();
        let settings = Settings {
            width: 256,
            height: 256,
            shading: Shading::Clay,
            preset: Preset::Workbench,
            ssaa: false,
            ..Default::default()
        };
        let (frame, backend) =
            render_scene_opts(&scene, camera, settings, Device::Gpu, true).unwrap();
        assert_eq!(backend, Backend::Gpu);
        let idx = |x: usize, y: usize| y * frame.width + x;
        let center = frame.depth[idx(128, 128)];
        assert!(center.is_finite(), "center depth must be finite");
        assert!(
            (center - 4.0).abs() < 0.02,
            "center sphere depth {center} should be 4.0"
        );

        let extent = (45f32.to_radians() * 0.5).tan();
        let scale = 1.0 / extent;
        let ray_hit = |x: usize, y: usize| -> Option<(f32, f32)> {
            let ndc_x = 2.0 * (x as f32 + 0.5) / frame.width as f32 - 1.0;
            let ndc_y = 1.0 - 2.0 * (y as f32 + 0.5) / frame.height as f32;
            let rd = Vec3::new(ndc_x / scale, ndc_y / scale, -1.0).normalize();
            let to_c = Vec3::ZERO - camera.eye;
            let b = to_c.dot(rd);
            let perp = to_c - b * rd;
            let r_perp = perp.length();
            if r_perp >= 1.0 {
                return None;
            }
            let h = (1.0 - r_perp * r_perp).sqrt();
            let p = camera.eye + (b - h) * rd;
            Some((5.0 - p.z, r_perp))
        };
        let sample_x = (128..frame.width)
            .find(|&x| ray_hit(x, 128).is_some_and(|(_, r_perp)| r_perp >= 0.54))
            .expect("ray at ~0.5 radial offset");
        let (expected, r_perp) = ray_hit(sample_x, 128).unwrap();
        assert!(
            (r_perp - 0.55).abs() < 0.05,
            "sample radial offset {r_perp}"
        );
        let actual = frame.depth[idx(sample_x, 128)];
        assert!(actual.is_finite(), "curved sphere sample must hit");
        assert!(
            (actual - expected).abs() < 0.02,
            "pixel {sample_x} depth {actual} vs analytic {expected}"
        );
        assert!(
            actual > 4.08 && actual < 4.5,
            "curved sphere depth {actual} must exceed center, not a flat billboard"
        );

        let outside = frame.depth[idx(221, 128)];
        assert!(outside.is_finite(), "outside ray must hit quad");
        assert!(
            (outside - 5.0).abs() < 0.02,
            "outside ray quad depth {outside} should be 5.0"
        );

        let mut shades = std::collections::HashSet::new();
        for p in &frame.rgba {
            if i32::from(p[0]) > i32::from(p[2]) + 30 {
                shades.insert((p[0], p[1], p[2]));
            }
        }
        assert!(
            shades.len() >= 30,
            "analytic sphere should have smooth shading, got {} shades",
            shades.len()
        );

        let check_variant = |label: &str, cam: Camera, st: Settings| -> Frame {
            let (variant, backend) =
                render_scene_opts(&scene, cam, st, Device::Gpu, true).unwrap();
            assert_eq!(backend, Backend::Gpu, "{label} backend");
            let depth = variant.depth[idx(128, 128)];
            assert!(depth.is_finite(), "{label} center depth finite");
            assert!(
                (depth - 4.0).abs() < 0.02,
                "{label} center depth {depth} should be 4.0"
            );
            variant
        };
        check_variant(
            "matcap",
            camera,
            Settings {
                shading: Shading::Matcap,
                ..settings
            },
        );
        let wire = check_variant(
            "wireframe",
            camera,
            Settings {
                preset: Preset::Wireframe,
                ..settings
            },
        );
        assert_ne!(
            wire.rgba, frame.rgba,
            "wireframe output should differ from workbench"
        );
        check_variant(
            "ssaa",
            camera,
            Settings {
                ssaa: true,
                ..settings
            },
        );
        check_variant(
            "orthographic",
            Camera {
                projection: Projection::Orthographic { height: 6.0 },
                ..camera
            },
            settings,
        );
    }

    #[test]
    fn gpu_point_cloud_culling_subpixel_and_warm_cache() {
        if !gpu_available() {
            return;
        }
        let _guard = GPU_TEST_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let bg = [10, 10, 10, 255];
        let settings = Settings {
            width: 128,
            height: 128,
            background: bg,
            ssaa: false,
            ..Default::default()
        };
        let offscreen_scene = PreparedScene {
            point_clouds: vec![point_cloud(
                MeshKey::fresh_bmesh(),
                Mat4::IDENTITY,
                vec![[0.0, 0.0, 10.0, 0.5], [50.0, 0.0, 0.0, 0.5]],
                None,
            )],
            ..Default::default()
        };
        let (offscreen, backend) =
            render_scene_opts(&offscreen_scene, Camera::default(), settings, Device::Gpu, true)
                .unwrap();
        assert_eq!(backend, Backend::Gpu);
        assert!(
            offscreen.rgba.iter().all(|&p| p == bg),
            "offscreen cloud must cull to background"
        );

        let oblique_scene = PreparedScene {
            point_clouds: vec![point_cloud(
                MeshKey::fresh_bmesh(),
                Mat4::IDENTITY,
                vec![[4.0, 0.0, 0.0, 0.4]],
                Some(vec![[1.0, 1.0, 1.0, 1.0]]),
            )],
            ..Default::default()
        };
        let oblique_camera = Camera {
            projection: Projection::Perspective {
                vertical_fov: 90f32.to_radians(),
            },
            ..Default::default()
        };
        let (oblique, backend) =
            render_scene_opts(&oblique_scene, oblique_camera, settings, Device::Gpu, true)
                .unwrap();
        assert_eq!(backend, Backend::Gpu);
        let right_fg = (0..oblique.height).any(|y| {
            (3 * oblique.width / 4..oblique.width)
                .any(|x| oblique.rgba[y * oblique.width + x] != bg)
        });
        assert!(
            right_fg,
            "oblique FOV right-edge sphere should be visible"
        );

        // Off-axis perspective sphere has visible front-facing pixels with view-space
        // n.z < 0 on its inner limb; shading must remain continuous across n.z == 0.
        let limb_scene = PreparedScene {
            point_clouds: vec![point_cloud(
                MeshKey::fresh_bmesh(),
                Mat4::IDENTITY,
                vec![[-3.0, 0.0, 0.0, 1.2]],
                Some(vec![[0.9, 0.2, 0.6, 1.0]]),
            )],
            ..Default::default()
        };
        for shading in [Shading::Clay, Shading::Matcap] {
            let limb_settings = Settings {
                width: 256,
                height: 256,
                shading,
                background: bg,
                ssaa: false,
                ..Default::default()
            };
            let (limb, backend) = render_scene_opts(
                &limb_scene,
                oblique_camera,
                limb_settings,
                Device::Gpu,
                true,
            )
            .unwrap();
            assert_eq!(backend, Backend::Gpu);
            // Verify every visible front-facing pixel with view-space n.z < 0 matches
            // the exact unflipped outward-normal shading (not the inverted -n normal).
            let center_v = Vec3::new(-3.0, 0.0, -5.0);
            let radius = 1.2f32;
            let y = limb.height / 2;
            let ndc_y = 1.0 - (y as f32 + 0.5) / limb.height as f32 * 2.0;
            let mut neg_nz_checked = 0usize;
            for x in 0..limb.width {
                let ndc_x = (x as f32 + 0.5) / limb.width as f32 * 2.0 - 1.0;
                // 90 deg vertical FOV on a square viewport => scale = (1, 1).
                let rd = Vec3::new(ndc_x, ndc_y, -1.0).normalize();
                let b = center_v.dot(rd);
                let perp = center_v - b * rd;
                let d2 = perp.length_squared();
                if d2 >= radius * radius * 0.99 {
                    continue;
                }
                let hit = rd * (b - (radius * radius - d2).sqrt());
                let n = (hit - center_v).normalize();
                if n.z >= -0.05 {
                    continue;
                }
                let light = n.dot(Vec3::new(-0.39, 0.62, 0.68)).max(0.0);
                let mut value = 0.43 + 0.51 * light + 0.06 * n.y;
                if shading == Shading::Matcap {
                    let gloss = n.dot(Vec3::new(-0.21, 0.32, 0.923)).max(0.0);
                    let rim = 1.0 - n.dot(-rd).max(0.0);
                    value += 0.36 * gloss.powi(32) + 0.25 * rim * rim * rim;
                }
                let expected_r = (0.9 * 255.0 * value + 0.5).floor().clamp(0.0, 255.0) as u8;
                let actual_r = limb.rgba[y * limb.width + x][0];
                assert!(
                    actual_r.abs_diff(expected_r) <= 1,
                    "off-axis sphere ({shading:?}) at x={x} (n.z={:.3}): got r={actual_r}, expected {expected_r}",
                    n.z
                );
                neg_nz_checked += 1;
            }
            assert!(
                neg_nz_checked >= 2,
                "expected visible front-facing pixels with n.z < -0.05, got {neg_nz_checked}"
            );
        }

        let straddle_scene = PreparedScene {
            point_clouds: vec![point_cloud(
                MeshKey::fresh_bmesh(),
                Mat4::IDENTITY,
                vec![[0.0, 0.0, 4.95, 0.2]],
                Some(vec![[1.0, 1.0, 1.0, 1.0]]),
            )],
            ..Default::default()
        };
        let straddle_camera = Camera {
            near: 0.1,
            ..Default::default()
        };
        let (straddle, backend) = render_scene_opts(
            &straddle_scene,
            straddle_camera,
            settings,
            Device::Gpu,
            true,
        )
        .unwrap();
        assert_eq!(backend, Backend::Gpu);
        assert!(
            straddle.depth.iter().all(|d| !d.is_nan()),
            "near-plane sphere depths must never be NaN"
        );
        assert!(
            straddle.rgba.iter().any(|&p| p != bg),
            "near-plane sphere must leave foreground"
        );

        let tiny_key = MeshKey::fresh_bmesh();
        let tiny_cloud = point_cloud(
            tiny_key,
            Mat4::IDENTITY,
            vec![[0.0, 0.0, 0.0, 0.005]],
            Some(vec![[1.0, 1.0, 1.0, 1.0]]),
        );
        let tiny_scene = PreparedScene {
            point_clouds: vec![tiny_cloud.clone()],
            ..Default::default()
        };
        let (tiny, backend) =
            render_scene_opts(&tiny_scene, Camera::default(), settings, Device::Gpu, true)
                .unwrap();
        assert_eq!(backend, Backend::Gpu);
        assert!(
            tiny.rgba
                .iter()
                .any(|p| p[0] > bg[0] || p[1] > bg[1] || p[2] > bg[2]),
            "sub-pixel sphere should brighten pixels above background"
        );
        assert!(
            tiny.rgba
                .iter()
                .all(|p| p[0] < 240 && p[1] < 240 && p[2] < 240),
            "sub-pixel sphere should be softly attenuated below full white"
        );

        let quad = quad_mesh(3.0, 0.01);
        let quad_only_scene = scene_with_quad(&quad, Vec::new());
        let occluded_scene = scene_with_quad(&quad, vec![tiny_cloud]);
        let (quad_only, backend) = render_scene_opts(
            &quad_only_scene,
            Camera::default(),
            settings,
            Device::Gpu,
            true,
        )
        .unwrap();
        assert_eq!(backend, Backend::Gpu);
        let (occluded, backend) = render_scene_opts(
            &occluded_scene,
            Camera::default(),
            settings,
            Device::Gpu,
            true,
        )
        .unwrap();
        assert_eq!(backend, Backend::Gpu);
        assert_eq!(
            occluded.rgba, quad_only.rgba,
            "sub-pixel sphere must not poke through closer quad"
        );
        assert_eq!(
            occluded.depth, quad_only.depth,
            "occluded sub-pixel sphere must not alter depth"
        );

        let cache_cloud = point_cloud(
            MeshKey::fresh_bmesh(),
            Mat4::IDENTITY,
            vec![[0.0, 0.0, 0.0, 0.6]],
            Some(vec![[0.2, 0.9, 0.3, 1.0]]),
        );
        let cache_scene = PreparedScene {
            point_clouds: vec![cache_cloud],
            ..Default::default()
        };
        let (_, backend) =
            render_scene_opts(&cache_scene, Camera::default(), settings, Device::Gpu, true)
                .unwrap();
        assert_eq!(backend, Backend::Gpu);
        let before = gpu_stats();
        let orbit = Camera {
            eye: Vec3::new(3.0, 2.0, 4.0),
            ..Default::default()
        };
        let (_, backend) =
            render_scene_opts(&cache_scene, orbit, settings, Device::Gpu, true).unwrap();
        assert_eq!(backend, Backend::Gpu);
        let after = gpu_stats();
        assert_eq!(
            after.uploads, before.uploads,
            "orbit must reuse cached point cloud buffers: {before:?} -> {after:?}"
        );
        assert!(
            after.hits > before.hits,
            "orbit must increment cache hits: {before:?} -> {after:?}"
        );

        let shared_key = MeshKey::fresh_bmesh();
        let left = point_cloud(
            shared_key,
            Mat4::from_translation(Vec3::new(-1.2, 0.0, 0.0)),
            vec![[0.0, 0.0, 0.0, 0.35]],
            Some(vec![[1.0, 1.0, 1.0, 1.0]]),
        );
        let right = point_cloud(
            shared_key,
            Mat4::from_translation(Vec3::new(1.2, 0.0, 0.0)),
            vec![[0.0, 0.0, 0.0, 0.35]],
            Some(vec![[1.0, 1.0, 1.0, 1.0]]),
        );
        let duplicate_scene = PreparedScene {
            point_clouds: vec![left, right],
            ..Default::default()
        };
        let duplicate_settings = Settings {
            width: 256,
            height: 256,
            background: bg,
            ..Default::default()
        };
        let (dup, backend) = render_scene_opts(
            &duplicate_scene,
            Camera::default(),
            duplicate_settings,
            Device::Gpu,
            true,
        )
        .unwrap();
        assert_eq!(backend, Backend::Gpu);
        let has_left = (0..dup.height).any(|y| {
            (0..dup.width / 2).any(|x| dup.rgba[y * dup.width + x] != bg)
        });
        let has_right = (0..dup.height).any(|y| {
            (dup.width / 2..dup.width).any(|x| dup.rgba[y * dup.width + x] != bg)
        });
        assert!(
            has_left && has_right,
            "duplicate same-key point clouds must both render: left={has_left} right={has_right}"
        );
    }

    #[test]
    fn gpu_instance_cloud_compute_cull_and_warm_cache() {
        if !gpu_available() {
            return;
        }
        let _guard = GPU_TEST_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let bg = [20, 22, 24, 255];
        let settings = Settings {
            width: 256,
            height: 256,
            background: bg,
            ssaa: false,
            ..Default::default()
        };
        let mut transforms: Vec<[f32; 12]> = Vec::with_capacity(1000);
        let mut colors: Vec<[f32; 4]> = Vec::with_capacity(1000);
        for i in 0..500 {
            let gx = i % 25;
            let gy = i / 25;
            let x = (gx as f32 / 24.0 - 0.5) * 3.0;
            let y = (gy as f32 / 19.0 - 0.5) * 2.4;
            let sx = 0.045 + 0.01 * (i % 4) as f32;
            let sy = 0.07;
            let sz = 0.03 + 0.005 * ((i / 4) % 3) as f32;
            transforms.push([
                sx, 0.0, 0.0, x, 0.0, sy, 0.0, y, 0.0, 0.0, sz, 0.0,
            ]);
            let r = (i % 5) as f32 / 4.0;
            let g = ((i / 5) % 5) as f32 / 4.0;
            let b = ((i / 25) % 4) as f32 / 3.0;
            colors.push([r, g, b, 1.0]);
        }
        for i in 0..500 {
            let gx = i % 25;
            let gy = i / 25;
            let x = (gx as f32 / 24.0 - 0.5) * 3.0;
            let y = (gy as f32 / 19.0 - 0.5) * 2.4;
            transforms.push([
                0.05, 0.0, 0.0, x, 0.0, 0.05, 0.0, y, 0.0, 0.0, 0.05, 20.0,
            ]);
            colors.push([0.5, 0.5, 0.5, 1.0]);
        }
        let transforms: Arc<[[f32; 12]]> = Arc::from(transforms);
        let colors: Arc<[[f32; 4]]> = Arc::from(colors);
        let cloud = InstanceCloud {
            key: MeshKey::fresh_bmesh(),
            mesh: unit_octahedron_mesh(),
            parent: Mat4::IDENTITY,
            transforms,
            colors: Some(colors),
        };
        let scene = PreparedScene {
            instance_clouds: vec![cloud.clone()],
            ..Default::default()
        };
        let (frame, backend) =
            render_scene_opts(&scene, Camera::default(), settings, Device::Gpu, true).unwrap();
        assert_eq!(backend, Backend::Gpu);
        assert!(
            frame.rgba.iter().any(|&p| p != bg),
            "front grid instances must render"
        );
        let mut distinct = std::collections::HashSet::new();
        for p in &frame.rgba {
            if *p != bg {
                distinct.insert((p[0], p[1], p[2]));
            }
        }
        assert!(
            distinct.len() >= 8,
            "per-instance colors should produce distinct output, got {}",
            distinct.len()
        );

        let look_away = Camera {
            eye: Vec3::new(0.0, 0.0, 5.0),
            target: Vec3::new(0.0, 100.0, 5.0),
            up: Vec3::Z,
            ..Default::default()
        };
        let (hidden, backend) =
            render_scene_opts(&scene, look_away, settings, Device::Gpu, true).unwrap();
        assert_eq!(backend, Backend::Gpu);
        assert!(
            hidden.rgba.iter().all(|&p| p == bg),
            "looking away must cull every instance"
        );

        let before = gpu_stats();
        let mut moved = cloud;
        moved.parent = Mat4::from_translation(Vec3::new(0.3, -0.2, 0.0));
        let moved_scene = PreparedScene {
            instance_clouds: vec![moved],
            ..Default::default()
        };
        let orbit = Camera {
            eye: Vec3::new(3.0, 2.0, 4.0),
            ..Default::default()
        };
        let (orbited, backend) =
            render_scene_opts(&moved_scene, orbit, settings, Device::Gpu, true).unwrap();
        assert_eq!(backend, Backend::Gpu);
        assert!(
            orbited.rgba.iter().any(|&p| p != bg),
            "orbited translated cloud must stay visible"
        );
        let after = gpu_stats();
        assert_eq!(
            after.uploads, before.uploads,
            "orbit/translate must reuse cached mesh: {before:?} -> {after:?}"
        );
        assert!(
            after.hits > before.hits,
            "orbit/translate must increment hits: {before:?} -> {after:?}"
        );
    }

    #[test]
    fn cpu_point_cloud_fallback_renders() {
        let cloud = point_cloud(
            MeshKey::fresh_bmesh(),
            Mat4::IDENTITY,
            vec![[0.0, 0.0, 0.0, 1.0], [0.0, 0.0, 0.0, 0.0]],
            Some(vec![[0.9, 0.2, 0.2, 1.0], [1.0, 1.0, 1.0, 1.0]]),
        );
        let scene = PreparedScene {
            point_clouds: vec![cloud],
            ..Default::default()
        };
        let settings = Settings {
            width: 65,
            height: 65,
            ssaa: false,
            ..Default::default()
        };
        let (frame, backend) =
            render_scene_opts(&scene, Camera::default(), settings, Device::Cpu, true).unwrap();
        assert_eq!(backend, Backend::Cpu);
        assert!(
            frame.rgba.iter().any(|&p| p != settings.background),
            "CPU point cloud must leave foreground"
        );
        let center = frame.depth[32 * frame.width + 32];
        assert!(center.is_finite(), "CPU center depth finite");
        assert!(
            (center - 4.0).abs() < 0.05,
            "CPU center depth {center} near 4.0"
        );
    }
}
