//! Both preview and production rendering consume the published graph. A
//! renderer subscribes to that same store and survives ordinary edits.
use super::{NativeEngine, Result, ShimError};
use crate::{
    bmesh::{Corner, Face, Mesh},
    cycles_live::{LiveConfig, LiveFrame, LiveRenderer},
    preview_raster::{self, Camera, Projection},
    schema_oracle,
};
use ba_scene_graph::Snapshot;
use glam::{Vec2, Vec3};
use serde_json::{Value, json};
use std::{
    sync::{
        Arc,
        atomic::{AtomicU64, Ordering},
    },
    time::{Duration, Instant},
};

/// Sendable job-cancellation token. A cancellation affects only calls already
/// in flight on this engine, including the interval between progressive frames.
#[derive(Clone, Default)]
pub struct RenderCancel(Arc<AtomicU64>);
impl RenderCancel {
    pub fn cancel(&self) {
        self.0.fetch_add(1, Ordering::Release);
    }
    fn counter(&self) -> u64 {
        self.0.load(Ordering::Acquire)
    }
}

/// One rendered image and its metadata, ready for the native render pipeline
/// and PNG output.
#[derive(Debug, Clone, PartialEq)]
pub struct RenderOutput {
    pub width: u32,
    pub height: u32,
    /// Top-left first, straight sRGB RGBA8.
    pub rgba: Vec<u8>,
    /// Positive axial camera depth, or infinity for background. Empty for
    /// Cycles frames, whose worker output is not a depth raster.
    pub depth: Vec<f32>,
    /// Scene-linear RGBA float pixels when the engine produced them.
    pub linear: Vec<[f32; 4]>,
    pub frame: i32,
    pub revision: u64,
    pub samples: u32,
    pub render_ms: f64,
    pub elapsed_ms: f64,
    pub engine: String,
}

impl RenderOutput {
    fn from_preview(
        frame: preview_raster::Frame,
        snapshot: &Snapshot,
        preset: preview_raster::Preset,
        elapsed_ms: f64,
    ) -> Self {
        let mut rgba = Vec::with_capacity(frame.rgba.len() * 4);
        for pixel in frame.rgba {
            rgba.extend_from_slice(&pixel);
        }
        Self {
            width: frame.width as u32,
            height: frame.height as u32,
            rgba,
            depth: frame.depth,
            linear: Vec::new(),
            frame: snapshot.root_record().frame,
            revision: snapshot.revision(),
            samples: 0,
            render_ms: elapsed_ms,
            elapsed_ms,
            engine: match preset {
                preview_raster::Preset::Workbench => "workbench",
                preview_raster::Preset::Wireframe => "wireframe",
            }
            .to_owned(),
        }
    }

    fn from_live(frame: LiveFrame, snapshot: &Snapshot, elapsed_ms: f64) -> Self {
        let render_ms = if frame.elapsed_ms.is_finite() && frame.elapsed_ms >= 0.0 {
            frame.elapsed_ms
        } else {
            elapsed_ms
        };
        Self {
            width: frame.width,
            height: frame.height,
            rgba: frame.rgba8,
            depth: Vec::new(),
            linear: frame.linear,
            frame: snapshot.root_record().frame,
            revision: snapshot.revision(),
            samples: frame.samples_done,
            render_ms,
            elapsed_ms,
            engine: "CYCLES".to_owned(),
        }
    }

    /// The top-left RGBA8 pixels.
    pub fn rgba8(&self) -> &[u8] {
        &self.rgba
    }

    /// Alias for [`Self::rgba8`].
    pub fn pixels(&self) -> &[u8] {
        &self.rgba
    }

    pub fn pixel_count(&self) -> usize {
        self.width as usize * self.height as usize
    }

    fn check_raster(&self) -> Result<()> {
        let expected = (self.width as usize)
            .checked_mul(self.height as usize)
            .and_then(|n| n.checked_mul(4))
            .ok_or_else(|| ShimError::value("render output dimensions overflow"))?;
        if self.width == 0 || self.height == 0 || self.rgba.len() != expected {
            return Err(ShimError::value(format!(
                "render output is {}x{} with {} RGBA bytes, expected {expected}",
                self.width,
                self.height,
                self.rgba.len()
            )));
        }
        Ok(())
    }

    /// Encode this frame as an 8-bit RGBA PNG.
    pub fn to_png(&self) -> Result<Vec<u8>> {
        use image::codecs::png::{CompressionType, FilterType, PngEncoder};
        use image::{ExtendedColorType, ImageEncoder};
        self.check_raster()?;
        let mut png = Vec::new();
        PngEncoder::new_with_quality(&mut png, CompressionType::Best, FilterType::Adaptive)
            .write_image(
                &self.rgba,
                self.width,
                self.height,
                ExtendedColorType::Rgba8,
            )
            .map_err(|e| ShimError::value(format!("Could not encode PNG: {e}")))?;
        Ok(png)
    }

    /// Write an RGBA PNG to `path`, returning the number of bytes written.
    pub fn write_png(&self, path: impl AsRef<std::path::Path>) -> Result<u64> {
        let bytes = self.to_png()?;
        let path = path.as_ref();
        std::fs::write(path, &bytes)?;
        Ok(bytes.len() as u64)
    }

    /// Alias for [`Self::write_png`].
    pub fn save_png(&self, path: impl AsRef<std::path::Path>) -> Result<u64> {
        self.write_png(path)
    }
}

fn preview_frame(
    snapshot: &Snapshot,
    settings: preview_raster::Settings,
) -> Result<preview_raster::Frame> {
    let camera = snapshot_camera(snapshot, settings.width as u32, settings.height as u32)?;
    Ok(preview_raster::render(
        &preview_mesh(snapshot)?,
        camera,
        settings,
    )?)
}

fn parse_preview_mode(mode: &str) -> Result<preview_raster::Preset> {
    match mode.trim().to_ascii_lowercase().as_str() {
        "workbench" | "solid" => Ok(preview_raster::Preset::Workbench),
        "wireframe" => Ok(preview_raster::Preset::Wireframe),
        other => Err(ShimError::invalid(format!(
            "Unknown preview preset '{other}'"
        ))),
    }
}

/// Render a preview raster directly from a BSG1 snapshot.
pub fn render_preview_raster(
    snapshot: &Snapshot,
    mode: impl AsRef<str>,
    width: u32,
    height: u32,
) -> Result<RenderOutput> {
    let preset = parse_preview_mode(mode.as_ref())?;
    let settings = preview_raster::Settings {
        width: width as usize,
        height: height as usize,
        preset,
        ..Default::default()
    };
    let started = Instant::now();
    let frame = preview_frame(snapshot, settings)?;
    let elapsed_ms = started.elapsed().as_secs_f64() * 1000.0;
    Ok(RenderOutput::from_preview(
        frame, snapshot, preset, elapsed_ms,
    ))
}

impl NativeEngine {
    pub fn gpu_enabled(&self) -> bool {
        self.gpu
    }
    pub fn gpu_info_json(&self) -> Result<String> {
        let device = self.renderer.as_ref().map(|r| r.config().device.as_str());
        let backend = if !self.gpu {
            "NONE"
        } else {
            device.unwrap_or("lazy")
        };
        Ok(json!({"enabled": self.gpu, "backend": backend, "device": device}).to_string())
    }
    pub fn gpu_release(&mut self) -> Result<()> {
        self.renderer.take();
        self.delivered = None;
        self.render_object_set = None;
        Ok(())
    }

    fn current_render_object_set(&self) -> [u8; 32] {
        let s = self.snapshot();
        let root = s.root_record();
        let mut names: Vec<([u8; 32], u32, bool)> = crate::scene::entities(&s)
            .map(|e| (e.name, e.visibility, e.geometry != [0; 16]))
            .collect();
        names.sort_unstable();
        let mut h = blake3::Hasher::new();
        h.update(&(names.len() as u64).to_le_bytes());
        for (name, vis, geom) in names {
            h.update(&name);
            h.update(&vis.to_le_bytes());
            h.update(&[u8::from(geom)]);
        }
        h.update(&(crate::scene::ids(&s, root.lights).count() as u64).to_le_bytes());
        h.update(&(crate::scene::ids(&s, root.cameras).count() as u64).to_le_bytes());
        *h.finalize().as_bytes()
    }
    pub fn release_gpu(&mut self) -> Result<()> {
        self.gpu_release()
    }
    pub fn renderer_running(&self) -> bool {
        self.renderer
            .as_ref()
            .is_some_and(|renderer| !renderer.is_closed())
    }
    pub fn stop_renderer(&mut self) {
        let _ = self.gpu_release();
    }
    pub fn render_cancel(&self) {
        self.cancel.cancel();
    }
    pub fn cancel_render(&self) {
        self.render_cancel();
    }
    pub fn cancel_token(&self) -> RenderCancel {
        self.cancel.clone()
    }
    pub fn schema_describe(
        &self,
        params: &Value,
    ) -> std::result::Result<Value, ba_protocol::CommandError> {
        schema_oracle::describe(params)
    }
    pub fn schema_describe_with_poll<F>(
        &self,
        params: &Value,
        poll: F,
    ) -> std::result::Result<Value, ba_protocol::CommandError>
    where
        F: FnOnce(&str) -> Option<String>,
    {
        schema_oracle::describe_with_poll(params, poll)
    }
    pub fn schema_search(
        &self,
        params: &Value,
    ) -> std::result::Result<Value, ba_protocol::CommandError> {
        schema_oracle::search(params)
    }
    pub fn render_preview(
        &self,
        settings: preview_raster::Settings,
    ) -> Result<preview_raster::Frame> {
        preview_frame(&self.snapshot(), settings)
    }
    /// Preview with the output metadata and helpers needed by render.frame.
    pub fn render_preview_output(
        &self,
        settings: preview_raster::Settings,
    ) -> Result<RenderOutput> {
        let started = Instant::now();
        let snapshot = self.snapshot();
        let preset = settings.preset;
        let frame = preview_frame(&snapshot, settings)?;
        let elapsed_ms = started.elapsed().as_secs_f64() * 1000.0;
        Ok(RenderOutput::from_preview(
            frame, &snapshot, preset, elapsed_ms,
        ))
    }
    pub fn render_preview_named(
        &self,
        mode: impl AsRef<str>,
        width: u32,
        height: u32,
    ) -> Result<RenderOutput> {
        render_preview_raster(&self.snapshot(), mode, width, height)
    }
    pub fn render_workbench(&self, width: u32, height: u32) -> Result<RenderOutput> {
        self.render_preview_named("workbench", width, height)
    }
    pub fn render_wireframe(&self, width: u32, height: u32) -> Result<RenderOutput> {
        self.render_preview_named("wireframe", width, height)
    }
    pub fn live_renderer(&mut self, config: LiveConfig) -> Result<&LiveRenderer> {
        if !self.gpu && !config.device.eq_ignore_ascii_case("CPU") {
            return Err(ShimError::invalid(
                "GPU rendering is disabled for this session",
            ));
        }
        if self
            .renderer
            .as_ref()
            .is_none_or(|live| live.is_closed() || live.config() != &config)
        {
            self.renderer = Some(LiveRenderer::start(&self.store, config)?);
        }
        Ok(self.renderer.as_ref().unwrap())
    }
    /// Wait for the final milestone for this exact revision. Retain the
    /// renderer across frame changes; repeated requests for a consumed frame
    /// need a new worker because the live protocol is revision-triggered.
    pub fn render_cycles(
        &mut self,
        config: LiveConfig,
        timeout: Duration,
        mut progress: impl FnMut(&LiveFrame),
    ) -> Result<LiveFrame> {
        let revision = self.snapshot().revision();
        let target = *config
            .samples
            .last()
            .ok_or_else(|| ShimError::value("missing sample milestone"))?;
        let cancel = self.cancel_token();
        let start = cancel.counter();
        let now = Instant::now();
        let obj_set = self.current_render_object_set();
        if self.delivered == Some(revision)
            || (self.render_object_set.is_some() && self.render_object_set != Some(obj_set))
        {
            self.renderer.take();
        }
        let live = self.live_renderer(config)?;
        let result = loop {
            if start != cancel.counter() {
                break Err(ShimError::invalid("The render was cancelled"));
            }
            let left = timeout.saturating_sub(now.elapsed());
            if left.is_zero() {
                break Err(ShimError::invalid("live frame timed out"));
            }
            match live.recv_timeout(left.min(Duration::from_millis(50))) {
                Ok(frame) if frame.revision == revision => {
                    progress(&frame);
                    if frame.samples_done >= target {
                        break Ok(frame);
                    }
                }
                Ok(_) => continue,
                Err(e) if e.to_string() == "timed out waiting for live frame" => continue,
                Err(e) => break Err(e.into()),
            }
        };
        if result.is_ok() {
            self.delivered = Some(revision);
            self.render_object_set = Some(obj_set);
        } else {
            self.renderer.take();
        }
        result
    }
    /// Convenience wrapper around [`NativeEngine::render_cycles`] returning
    /// encoded output metadata and pixels.
    pub fn render_cycles_output(
        &mut self,
        config: LiveConfig,
        timeout: Duration,
        progress: impl FnMut(&LiveFrame),
    ) -> Result<RenderOutput> {
        self.render_cycles_output_cancellable(config, timeout, || false, progress)
    }
    /// Like [`Self::render_cycles_output`], also polling `cancelled` on each wait slice.
    pub fn render_cycles_output_cancellable(
        &mut self,
        config: LiveConfig,
        timeout: Duration,
        mut cancelled: impl FnMut() -> bool,
        mut progress: impl FnMut(&LiveFrame),
    ) -> Result<RenderOutput> {
        let started = Instant::now();
        let revision = self.snapshot().revision();
        let target = *config
            .samples
            .last()
            .ok_or_else(|| ShimError::value("missing sample milestone"))?;
        let cancel = self.cancel_token();
        let start = cancel.counter();
        let obj_set = self.current_render_object_set();
        if self.delivered == Some(revision)
            || (self.render_object_set.is_some() && self.render_object_set != Some(obj_set))
        {
            self.renderer.take();
        }
        let live = self.live_renderer(config)?;
        let result = loop {
            if start != cancel.counter() || cancelled() {
                break Err(ShimError::invalid("The render was cancelled"));
            }
            let left = timeout.saturating_sub(started.elapsed());
            if left.is_zero() {
                break Err(ShimError::invalid("live frame timed out"));
            }
            match live.recv_timeout(left.min(Duration::from_millis(50))) {
                Ok(frame) if frame.revision == revision => {
                    progress(&frame);
                    if frame.samples_done >= target {
                        break Ok(frame);
                    }
                }
                Ok(_) => continue,
                Err(e) if e.to_string() == "timed out waiting for live frame" => continue,
                Err(e) => break Err(e.into()),
            }
        };
        let frame = match result {
            Ok(frame) => {
                self.delivered = Some(revision);
                self.render_object_set = Some(obj_set);
                frame
            }
            Err(err) => {
                self.renderer.take();
                return Err(err);
            }
        };
        let snapshot = self.snapshot();
        let elapsed_ms = started.elapsed().as_secs_f64() * 1000.0;
        Ok(RenderOutput::from_live(frame, &snapshot, elapsed_ms))
    }
}

/// Transform a BSG1 affine (rows `[a b c x; d e f y; g h i z]`) point.
fn transform_point(affine: &[f32; 12], point: [f32; 3]) -> Vec3 {
    let [x, y, z] = point;
    Vec3::new(
        affine[0] * x + affine[1] * y + affine[2] * z + affine[3],
        affine[4] * x + affine[5] * y + affine[6] * z + affine[7],
        affine[8] * x + affine[9] * y + affine[10] * z + affine[11],
    )
}

fn affine_columns(affine: &[f32; 12]) -> [Vec3; 3] {
    [
        Vec3::new(affine[0], affine[4], affine[8]),
        Vec3::new(affine[1], affine[5], affine[9]),
        Vec3::new(affine[2], affine[6], affine[10]),
    ]
}

/// Convert the visible BSG1 mesh instances of `snapshot` into a bmesh for
/// deterministic preview rasterization. Instances are already world-space.
pub fn preview_mesh(snapshot: &Snapshot) -> Result<Mesh> {
    let mut mesh = Mesh::default();
    for entity in crate::scene::entities(snapshot) {
        if entity.visibility == 0 || entity.geometry == [0; 16] {
            continue;
        }
        let Some(view) = snapshot.mesh_view(entity.geometry) else {
            continue;
        };
        if view.positions.is_empty() || view.indices.is_empty() {
            continue;
        }
        let base = mesh.positions.len();
        for index in 0..view.positions.len() {
            let Some(position) = view.position(index) else {
                return Err(ShimError::value("invalid BSG1 mesh position stream"));
            };
            let world = transform_point(&entity.transform, position);
            if !world.is_finite() {
                return Err(ShimError::value("non-finite BSG1 mesh position"));
            }
            mesh.positions.push(world);
        }
        let columns = affine_columns(&entity.transform);
        let reflected = columns[0].dot(columns[1].cross(columns[2])) < 0.0;
        for tri in 0..view.indices.len() {
            let Some([a, b, c]) = view.triangle(tri) else {
                return Err(ShimError::value("invalid BSG1 mesh triangle stream"));
            };
            let mut indices = [a, b, c];
            if reflected {
                indices.swap(1, 2);
            }
            if indices.iter().any(|&i| i as usize >= view.positions.len()) {
                return Err(ShimError::value("BSG1 mesh index out of range"));
            }
            let ia = base + indices[0] as usize;
            let ib = base + indices[1] as usize;
            let ic = base + indices[2] as usize;
            if ia == ib || ib == ic || ia == ic {
                continue;
            }
            let smooth = view.tri_flags.get(tri).is_none_or(|flag| flag & 1 != 0);
            let material = view
                .tri_material
                .get(tri)
                .map(|row| u32::from_le_bytes(*row))
                .unwrap_or(0);
            let corner = |vertex: usize| Corner {
                vertex,
                uv: Vec2::ZERO,
            };
            mesh.faces.push(Face {
                corners: vec![corner(ia), corner(ib), corner(ic)],
                material,
                smooth,
            });
        }
    }
    Ok(mesh)
}

fn snapshot_camera(snapshot: &Snapshot, width: u32, height: u32) -> Result<Camera> {
    let settings = snapshot.render_settings();
    let root = snapshot.root_record();
    let camera_id = if snapshot.camera(settings.camera).is_some() {
        settings.camera
    } else {
        crate::scene::ids(snapshot, root.cameras)
            .next()
            .ok_or_else(|| ShimError::value("The scene has no active camera"))?
    };
    let camera = snapshot
        .camera(camera_id)
        .ok_or_else(|| ShimError::value("The scene has no active camera"))?;
    let entity = snapshot
        .entity(camera.entity)
        .or_else(|| snapshot.entity(camera_id))
        .ok_or_else(|| ShimError::value("The scene camera object is missing"))?;
    let affine = entity.transform;
    if !affine.iter().all(|v| v.is_finite()) {
        return Err(ShimError::value(
            "The scene camera has a non-finite transform",
        ));
    }
    let columns = affine_columns(&affine);
    let eye = Vec3::new(affine[3], affine[7], affine[11]);
    let forward = (-columns[2]).normalize_or_zero();
    let up = columns[1].normalize_or_zero();
    if forward.length_squared() <= 1e-12
        || up.length_squared() <= 1e-12
        || forward.cross(up).length_squared() <= 1e-12
    {
        return Err(ShimError::value("The scene camera has an invalid basis"));
    }
    let target = eye + forward;
    let near = if camera.near.is_finite() && camera.near > 0.0 {
        camera.near
    } else {
        0.01
    };
    let far = if camera.far.is_finite() && camera.far > near {
        camera.far
    } else {
        near + 1000.0
    };
    let aspect_x = if settings.aspect[0].is_finite() && settings.aspect[0] > 0.0 {
        settings.aspect[0]
    } else {
        1.0
    };
    let aspect_y = if settings.aspect[1].is_finite() && settings.aspect[1] > 0.0 {
        settings.aspect[1]
    } else {
        1.0
    };
    let pixel_w = width as f32 * aspect_x;
    let pixel_h = height as f32 * aspect_y;
    let aspect = pixel_w / pixel_h;
    if !aspect.is_finite() || aspect <= 0.0 {
        return Err(ShimError::value("invalid render aspect"));
    }
    let projection = match camera.projection {
        1 => {
            if !camera.lens_mm.is_finite()
                || camera.lens_mm <= 0.0
                || !camera.sensor_x_mm.is_finite()
                || camera.sensor_x_mm <= 0.0
                || !camera.sensor_y_mm.is_finite()
                || camera.sensor_y_mm <= 0.0
                || camera.fit > 2
            {
                return Err(ShimError::value("invalid perspective camera optics"));
            }
            let sensor = if camera.fit == 2 {
                camera.sensor_y_mm
            } else {
                camera.sensor_x_mm
            };
            let horizontal = camera.fit == 1 || (camera.fit == 0 && pixel_w >= pixel_h);
            let tangent = sensor / (2.0 * camera.lens_mm);
            let vertical_tangent = if horizontal {
                tangent / aspect
            } else {
                tangent
            };
            let fov = 2.0 * vertical_tangent.atan();
            if !fov.is_finite() || fov <= 0.0 || fov >= std::f32::consts::PI {
                return Err(ShimError::value("invalid perspective camera field of view"));
            }
            Projection::Perspective { vertical_fov: fov }
        }
        2 => {
            if !camera.ortho_scale.is_finite() || camera.ortho_scale <= 0.0 {
                return Err(ShimError::value("invalid orthographic camera scale"));
            }
            let longest = pixel_w.max(pixel_h);
            let extent = camera.ortho_scale * (pixel_h / longest);
            Projection::Orthographic { height: extent }
        }
        other => {
            return Err(ShimError::value(format!(
                "Unsupported BSG1 camera projection {other}"
            )));
        }
    };
    Ok(Camera {
        eye,
        target,
        up,
        projection,
        near,
        far,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dom::ResetSpec;

    #[test]
    fn preview_uses_the_published_world_space_mesh() -> Result<()> {
        let bytes = ResetSpec {
            factory: true,
            ..Default::default()
        }
        .encode()?;
        let engine = NativeEngine::from_bytes(&bytes)?;
        let mesh = preview_mesh(&engine.snapshot())?;
        assert_eq!(mesh.faces.len(), 12);
        let settings = preview_raster::Settings {
            width: 96,
            height: 64,
            ..Default::default()
        };
        let clay = engine.render_preview(settings)?;
        let wire = engine.render_preview(preview_raster::Settings {
            preset: preview_raster::Preset::Wireframe,
            ..settings
        })?;
        assert!(clay.depth.iter().any(|z| z.is_finite()));
        assert_ne!(clay.rgba, wire.rgba);
        let named = engine.render_workbench(48, 32)?;
        assert_eq!((named.width, named.height), (48, 32));
        assert_eq!(named.rgba.len(), 48 * 32 * 4);
        assert_eq!(named.engine, "workbench");
        assert_eq!(named.revision, engine.snapshot().revision());
        Ok(())
    }

    #[test]
    fn render_output_encodes_and_writes_png() -> Result<()> {
        let output = RenderOutput {
            width: 2,
            height: 2,
            rgba: vec![
                255, 0, 0, 255, 0, 255, 0, 255, 0, 0, 255, 255, 10, 20, 30, 128,
            ],
            depth: vec![1.0; 4],
            linear: Vec::new(),
            frame: 3,
            revision: 7,
            samples: 4,
            render_ms: 1.5,
            elapsed_ms: 2.5,
            engine: "CYCLES".to_owned(),
        };
        let png = output.to_png()?;
        assert_eq!(&png[..8], &[137u8, 80, 78, 71, 13, 10, 26, 10][..]);
        let decoded = image::load_from_memory(&png)
            .map_err(|e| ShimError::value(e.to_string()))?
            .to_rgba8();
        assert_eq!((decoded.width(), decoded.height()), (2, 2));
        assert_eq!(decoded.into_raw(), output.rgba);
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("still.png");
        assert_eq!(output.write_png(&path)?, png.len() as u64);
        assert_eq!(std::fs::read(&path)?, png);
        Ok(())
    }
}
