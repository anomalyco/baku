//! Persistent, hardware-accelerated `wgpu` Workbench + Wireframe preview
//! rasterizer. Matches the CPU `preview_raster` 1:1 (framing, projection,
//! two-sided shading, wireframe, transparent-film alpha, 2x2 SSAA, axial depth)
//! using zero-deindexing vertex pulling, content-keyed mesh buffer caching,
//! contiguous instance batching, and reverse-Z `Depth32Float`.

use std::collections::{HashMap, HashSet};
use std::mem::size_of;
use std::sync::atomic::{AtomicU8, Ordering};
use std::sync::{Arc, Mutex, OnceLock, PoisonError, mpsc};
use std::time::Duration;

use anyhow::{Context as _, Result, bail, ensure};
use ba_fluid_gpu::gpu_context::GpuContext;
use bytemuck::{Pod, Zeroable};
use glam::{Mat3, Mat4, Vec3};
use wgpu::util::DeviceExt;

use super::scene::affine_row_major_to_mat4;
use super::{
    Frame, GpuCacheStats, MeshKey, PreparedMesh, PreparedScene, Preset, Settings, Shading, View,
};

const SHADER_SOURCE: &str = include_str!("preview.wgsl");
const PIPELINE_CACHE_NAME: &str = "preview";
const READBACK_TIMEOUT: Duration = Duration::from_secs(30);
const REQUIRED_STORAGE_BUFFERS: u32 = 6;
const REQUIRED_STORAGE_TEXTURES: u32 = 2;
const INITIAL_INSTANCE_CAPACITY: usize = 64;
const RESOLVE_WORKGROUP: u32 = 8;

const PROBE_UNKNOWN: u8 = 0;
const PROBE_AVAILABLE: u8 = 1;
const PROBE_UNAVAILABLE: u8 = 2;

static PROBE: AtomicU8 = AtomicU8::new(PROBE_UNKNOWN);
static STATE: OnceLock<Mutex<Option<GpuPreviewState>>> = OnceLock::new();

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Uniforms {
    scale_shift: [f32; 4],
    clip_wire: [f32; 4],
    clay: [f32; 4],
    ink: [f32; 4],
    mode: [u32; 4],
    background: [u32; 4],
    out_size: [u32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GpuInstance {
    model_to_view: [[f32; 4]; 4],
    normal_to_view: [[f32; 4]; 4],
    /// Linear RGBA override; `w == 0.0` selects `uniforms.clay.xyz`.
    color: [f32; 4],
}

struct DrawRun {
    key: MeshKey,
    start: u32,
    end: u32,
}

struct CachedGpuMesh {
    positions: wgpu::Buffer,
    indices: wgpu::Buffer,
    tri_flags: wgpu::Buffer,
    smooth_normals: Option<wgpu::Buffer>,
    face_normals: Option<wgpu::Buffer>,
    bind_group: wgpu::BindGroup,
    last_used_frame: u64,
    tri_count: u32,
}

struct SsaaTargets {
    resolved_color: wgpu::Texture,
    resolved_color_view: wgpu::TextureView,
    resolve_color_bg: wgpu::BindGroup,
    resolved_depth: Option<wgpu::Texture>,
    resolve_depth_bg: Option<wgpu::BindGroup>,
}

struct RenderTargets {
    out_w: u32,
    out_h: u32,
    ssaa: bool,
    padded_bpr: u32,
    copy_bytes: u64,
    color_tex: wgpu::Texture,
    color_view: wgpu::TextureView,
    depth_tex: wgpu::Texture,
    depth_view: wgpu::TextureView,
    ssaa_targets: Option<SsaaTargets>,
    color_staging: Option<wgpu::Buffer>,
    depth_staging: Option<wgpu::Buffer>,
}

struct GpuPreviewState {
    ctx: Arc<GpuContext>,
    frame_bgl: wgpu::BindGroupLayout,
    mesh_bgl: wgpu::BindGroupLayout,
    resolve_color_bgl: wgpu::BindGroupLayout,
    resolve_depth_bgl: wgpu::BindGroupLayout,
    render_pipeline: wgpu::RenderPipeline,
    resolve_color_pipeline: wgpu::ComputePipeline,
    resolve_depth_pipeline: wgpu::ComputePipeline,
    uniforms_buf: wgpu::Buffer,
    instances_buf: wgpu::Buffer,
    frame_bg: wgpu::BindGroup,
    dummy_storage: wgpu::Buffer,
    meshes: HashMap<MeshKey, CachedGpuMesh>,
    targets: Option<RenderTargets>,
    frame_counter: u64,
    stats: GpuCacheStats,
}

impl Drop for GpuPreviewState {
    fn drop(&mut self) {
        self.ctx.save_pipeline_cache(PIPELINE_CACHE_NAME);
    }
}

enum ScopeError {
    OutOfMemory(wgpu::Error),
    Validation(wgpu::Error),
}

impl ScopeError {
    fn into_anyhow(self, what: &str) -> anyhow::Error {
        match self {
            Self::OutOfMemory(err) => anyhow::anyhow!("GPU out of memory during {what}: {err}"),
            Self::Validation(err) => anyhow::anyhow!("GPU validation error during {what}: {err}"),
        }
    }
}

fn pop_scopes(
    val_scope: wgpu::ErrorScopeGuard,
    oom_scope: wgpu::ErrorScopeGuard,
) -> std::result::Result<(), ScopeError> {
    let val = pollster::block_on(val_scope.pop());
    let oom = pollster::block_on(oom_scope.pop());
    if let Some(err) = oom {
        return Err(ScopeError::OutOfMemory(err));
    }
    if let Some(err) = val {
        return Err(ScopeError::Validation(err));
    }
    Ok(())
}

fn gpu_disabled_by_env() -> bool {
    std::env::var("BAKU_GPU").as_deref() == Ok("0")
}

fn has_required_limits(limits: &wgpu::Limits) -> bool {
    limits.max_storage_buffers_per_shader_stage >= REQUIRED_STORAGE_BUFFERS
        && limits.max_storage_textures_per_shader_stage >= REQUIRED_STORAGE_TEXTURES
}

pub(super) fn is_available() -> bool {
    if gpu_disabled_by_env() {
        return false;
    }
    if STATE
        .get()
        .and_then(|slot| slot.try_lock().ok())
        .is_some_and(|guard| guard.is_some())
    {
        return true;
    }
    match PROBE.load(Ordering::Acquire) {
        PROBE_AVAILABLE => true,
        PROBE_UNAVAILABLE => false,
        _ => {
            let ok = GpuContext::acquire().is_ok_and(|ctx| {
                ctx.summary.device_type != "Cpu" && has_required_limits(&ctx.device.limits())
            });
            PROBE.store(
                if ok {
                    PROBE_AVAILABLE
                } else {
                    PROBE_UNAVAILABLE
                },
                Ordering::Release,
            );
            ok
        }
    }
}

pub(super) fn release_idle() {
    if let Some(mut slot) = STATE.get().and_then(|s| s.try_lock().ok())
        && let Some(state) = slot.take()
    {
        state.ctx.save_pipeline_cache(PIPELINE_CACHE_NAME);
        drop(state);
    }
    PROBE.store(PROBE_UNKNOWN, Ordering::Release);
}

pub(super) fn stats() -> GpuCacheStats {
    let Some(slot) = STATE.get() else {
        return GpuCacheStats::default();
    };
    let guard = slot.lock().unwrap_or_else(PoisonError::into_inner);
    guard.as_ref().map_or_else(GpuCacheStats::default, |state| {
        let mut s = state.stats;
        s.cached_meshes = state.meshes.len();
        s
    })
}

pub(super) fn render_scene(
    scene: &PreparedScene,
    view: &View,
    settings: &Settings,
    need_depth: bool,
) -> Result<Frame> {
    let out_w = u32::try_from(settings.width).context("frame width exceeds u32")?;
    let out_h = u32::try_from(settings.height).context("frame height exceeds u32")?;
    ensure!(out_w > 0 && out_h > 0, "empty frame");
    let factor = if settings.ssaa { 2u32 } else { 1u32 };
    let sample_w = out_w
        .checked_mul(factor)
        .context("supersampled frame width exceeds u32")?;
    let sample_h = out_h
        .checked_mul(factor)
        .context("supersampled frame height exceeds u32")?;

    let (gpu_instances, draws, active_meshes) = collect_visible(scene, view)?;
    if draws.is_empty() {
        return empty_frame(settings, need_depth);
    }

    ensure!(!gpu_disabled_by_env(), "GPU preview disabled by BAKU_GPU=0");
    let _gate = crate::dom::gpu_gate::enter("preview.raster")?;

    let mut slot = STATE
        .get_or_init(|| Mutex::new(None))
        .lock()
        .unwrap_or_else(PoisonError::into_inner);
    if slot.is_none() {
        match GpuPreviewState::new() {
            Ok(state) => {
                PROBE.store(PROBE_AVAILABLE, Ordering::Release);
                *slot = Some(state);
            }
            Err(err) => {
                PROBE.store(PROBE_UNAVAILABLE, Ordering::Release);
                return Err(err);
            }
        }
    }
    let state = slot.as_mut().context("GPU preview state unavailable")?;
    state.render(&RenderRequest {
        view,
        settings,
        out_w,
        out_h,
        sample_w,
        sample_h,
        need_depth,
        instances: &gpu_instances,
        draws: &draws,
        active_meshes: &active_meshes,
    })
}

struct RenderRequest<'a> {
    view: &'a View,
    settings: &'a Settings,
    out_w: u32,
    out_h: u32,
    sample_w: u32,
    sample_h: u32,
    need_depth: bool,
    instances: &'a [GpuInstance],
    draws: &'a [DrawRun],
    active_meshes: &'a [Arc<PreparedMesh>],
}

fn empty_frame(settings: &Settings, need_depth: bool) -> Result<Frame> {
    let count = settings
        .width
        .checked_mul(settings.height)
        .context("frame pixel count overflow")?;
    Ok(Frame {
        width: settings.width,
        height: settings.height,
        rgba: vec![settings.background; count],
        depth: if need_depth {
            vec![f32::INFINITY; count]
        } else {
            Vec::new()
        },
    })
}

type VisibleBatch = (Vec<GpuInstance>, Vec<DrawRun>, Vec<Arc<PreparedMesh>>);

fn push_visible_instance(
    instances: &mut Vec<GpuInstance>,
    draws: &mut Vec<DrawRun>,
    active_meshes: &mut Vec<Arc<PreparedMesh>>,
    seen: &mut HashSet<MeshKey>,
    mesh: &Arc<PreparedMesh>,
    model_to_view: Mat4,
    color: [f32; 4],
) -> Result<()> {
    let idx = u32::try_from(instances.len()).context("instance count exceeds u32")?;
    let next = idx.checked_add(1).context("instance count exceeds u32")?;
    instances.push(GpuInstance {
        model_to_view: model_to_view.to_cols_array_2d(),
        normal_to_view: normal_matrix(model_to_view).to_cols_array_2d(),
        color,
    });

    let key = mesh.key;
    if let Some(last) = draws.last_mut().filter(|run| run.key == key) {
        last.end = next;
    } else {
        draws.push(DrawRun {
            key,
            start: idx,
            end: next,
        });
    }
    if seen.insert(key) {
        active_meshes.push(Arc::clone(mesh));
    }
    Ok(())
}

fn cloud_color(colors: Option<&[[f32; 4]]>, index: usize) -> [f32; 4] {
    let Some(c) = colors.and_then(|list| list.get(index)) else {
        return [1.0, 1.0, 1.0, 0.0];
    };
    let channel = |v: f32| {
        if v.is_finite() {
            v.clamp(0.0, 1.0)
        } else {
            0.0
        }
    };
    [channel(c[0]), channel(c[1]), channel(c[2]), 1.0]
}

fn collect_visible(scene: &PreparedScene, view: &View) -> Result<VisibleBatch> {
    let mut instances = Vec::new();
    let mut draws: Vec<DrawRun> = Vec::new();
    let mut active_meshes = Vec::new();
    let mut seen = HashSet::new();

    for inst in &scene.instances {
        if inst.mesh.indices.is_empty() {
            continue;
        }
        let model_to_view = view.world_to_view * inst.transform;
        ensure!(model_to_view.is_finite(), "projection overflow");
        if !aabb_in_frustum(
            inst.mesh.bounds_min,
            inst.mesh.bounds_max,
            &model_to_view,
            view,
        ) {
            continue;
        }
        push_visible_instance(
            &mut instances,
            &mut draws,
            &mut active_meshes,
            &mut seen,
            &inst.mesh,
            model_to_view,
            [1.0, 1.0, 1.0, 0.0],
        )?;
    }

    for cloud in &scene.instance_clouds {
        if cloud.mesh.indices.is_empty() || cloud.transforms.is_empty() {
            continue;
        }
        let parent_to_view = view.world_to_view * cloud.parent;
        for (i, m) in cloud.transforms.iter().enumerate() {
            let local = affine_row_major_to_mat4(m);
            let model_to_view = parent_to_view * local;
            ensure!(model_to_view.is_finite(), "projection overflow");
            if !aabb_in_frustum(
                cloud.mesh.bounds_min,
                cloud.mesh.bounds_max,
                &model_to_view,
                view,
            ) {
                continue;
            }
            push_visible_instance(
                &mut instances,
                &mut draws,
                &mut active_meshes,
                &mut seen,
                &cloud.mesh,
                model_to_view,
                cloud_color(cloud.colors.as_deref(), i),
            )?;
        }
    }

    Ok((instances, draws, active_meshes))
}

fn normal_matrix(model_to_view: Mat4) -> Mat4 {
    let upper = Mat3::from_mat4(model_to_view);
    let det = upper.determinant();
    let normal = if det.is_finite() && det.abs() > f32::MIN_POSITIVE {
        let inv_t = upper.inverse().transpose();
        if inv_t.is_finite() { inv_t } else { upper }
    } else {
        upper
    };
    Mat4::from_mat3(normal)
}

fn aabb_in_frustum(bmin: Vec3, bmax: Vec3, model_to_view: &Mat4, view: &View) -> bool {
    if !bmin.is_finite() || !bmax.is_finite() {
        return true;
    }
    let xs = [bmin.x, bmax.x];
    let ys = [bmin.y, bmax.y];
    let zs = [bmin.z, bmax.z];
    let mut all_out = 0b11_1111u8;

    for &x in &xs {
        for &y in &ys {
            for &z in &zs {
                let v = model_to_view.transform_point3(Vec3::new(x, y, z));
                let depth = -v.z;
                let w = if view.perspective { depth } else { 1.0 };
                let x_c = v.x * view.scale.x - view.shift_ndc.x * w;
                let y_c = v.y * view.scale.y - view.shift_ndc.y * w;
                if !x_c.is_finite() || !y_c.is_finite() || !depth.is_finite() {
                    return true;
                }
                let mut code = 0u8;
                if depth < view.near {
                    code |= 1 << 0;
                }
                if depth > view.far {
                    code |= 1 << 1;
                }
                if x_c < -w {
                    code |= 1 << 2;
                }
                if x_c > w {
                    code |= 1 << 3;
                }
                if y_c < -w {
                    code |= 1 << 4;
                }
                if y_c > w {
                    code |= 1 << 5;
                }
                all_out &= code;
                if all_out == 0 {
                    return true;
                }
            }
        }
    }
    all_out == 0
}

fn storage_bgl_entry(binding: u32, visibility: wgpu::ShaderStages) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only: true },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn uniform_bgl_entry(binding: u32, visibility: wgpu::ShaderStages) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: wgpu::BufferSize::new(size_of::<Uniforms>() as u64),
        },
        count: None,
    }
}

fn texture_bgl_entry(
    binding: u32,
    sample_type: wgpu::TextureSampleType,
) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Texture {
            sample_type,
            view_dimension: wgpu::TextureViewDimension::D2,
            multisampled: false,
        },
        count: None,
    }
}

fn storage_tex_bgl_entry(binding: u32, format: wgpu::TextureFormat) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::StorageTexture {
            access: wgpu::StorageTextureAccess::WriteOnly,
            format,
            view_dimension: wgpu::TextureViewDimension::D2,
        },
        count: None,
    }
}

fn create_frame_bg(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    uniforms_buf: &wgpu::Buffer,
    instances_buf: &wgpu::Buffer,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("preview.frame_bg"),
        layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: uniforms_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: instances_buf.as_entire_binding(),
            },
        ],
    })
}

fn create_mesh_bg(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    buffers: [&wgpu::Buffer; 5],
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("preview.mesh_bg"),
        layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: buffers[0].as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: buffers[1].as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: buffers[2].as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: buffers[3].as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 4,
                resource: buffers[4].as_entire_binding(),
            },
        ],
    })
}

fn create_texture_2d(
    device: &wgpu::Device,
    label: &str,
    width: u32,
    height: u32,
    format: wgpu::TextureFormat,
    usage: wgpu::TextureUsages,
) -> wgpu::Texture {
    device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage,
        view_formats: &[],
    })
}

fn create_staging_buffer(device: &wgpu::Device, label: &str, size: u64) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    })
}

fn pack_tri_flags(flags: &[u8]) -> Vec<u32> {
    let mut packed = Vec::with_capacity(flags.len().div_ceil(4));
    for chunk in flags.chunks(4) {
        let mut bytes = [0u8; 4];
        bytes[..chunk.len()].copy_from_slice(chunk);
        packed.push(u32::from_le_bytes(bytes));
    }
    packed
}

fn check_storage_size(bytes: usize, max_storage: u64, what: &str) -> Result<()> {
    let len = u64::try_from(bytes).context("buffer byte size exceeds u64")?;
    ensure!(len > 0, "{what} buffer is empty");
    ensure!(
        len <= max_storage,
        "{what} buffer ({len} bytes) exceeds device limit ({max_storage} bytes)"
    );
    Ok(())
}

fn upload_storage(device: &wgpu::Device, label: &str, contents: &[u8]) -> wgpu::Buffer {
    device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some(label),
        contents,
        usage: wgpu::BufferUsages::STORAGE,
    })
}

fn build_uniforms(req: &RenderRequest<'_>) -> Uniforms {
    let s = req.settings;
    let v = req.view;
    let preset = match s.preset {
        Preset::Workbench => 0u32,
        Preset::Wireframe => 1u32,
    };
    let shading = match s.shading {
        Shading::Clay => 0u32,
        Shading::Flat => 1u32,
        Shading::Smooth => 2u32,
        Shading::Matcap => 3u32,
    };
    let wire_width = if s.ssaa { 2.5 } else { 1.25 };
    Uniforms {
        scale_shift: [v.scale.x, v.scale.y, v.shift_ndc.x, v.shift_ndc.y],
        clip_wire: [v.near, v.far, wire_width, 0.0],
        clay: [
            f32::from(s.clay[0]),
            f32::from(s.clay[1]),
            f32::from(s.clay[2]),
            0.0,
        ],
        ink: [
            f32::from(s.ink[0]),
            f32::from(s.ink[1]),
            f32::from(s.ink[2]),
            0.0,
        ],
        mode: [u32::from(v.perspective), preset, shading, 0],
        background: [
            u32::from(s.background[0]),
            u32::from(s.background[1]),
            u32::from(s.background[2]),
            u32::from(s.background[3]),
        ],
        out_size: [req.out_w, req.out_h, 0, 0],
    }
}

fn decode_axial_depth(z_ndc: f32, perspective: bool, near: f64, far: f64) -> f32 {
    if z_ndc <= 0.0 || z_ndc.is_nan() {
        f32::INFINITY
    } else if perspective {
        ((near * far) / (near + f64::from(z_ndc) * (far - near))) as f32
    } else {
        (far - f64::from(z_ndc) * (far - near)) as f32
    }
}

fn wait_map(
    rx: mpsc::Receiver<std::result::Result<(), wgpu::BufferAsyncError>>,
    what: &str,
) -> Result<()> {
    match rx.recv_timeout(READBACK_TIMEOUT) {
        Ok(Ok(())) => Ok(()),
        Ok(Err(err)) => bail!("failed to map {what} staging buffer: {err}"),
        Err(mpsc::RecvTimeoutError::Timeout) => {
            bail!("timed out waiting to map {what} staging buffer")
        }
        Err(mpsc::RecvTimeoutError::Disconnected) => {
            bail!("{what} staging buffer map callback was dropped")
        }
    }
}

impl GpuPreviewState {
    fn new() -> Result<Self> {
        let ctx = GpuContext::acquire()?;
        ensure!(
            ctx.summary.device_type != "Cpu",
            "software adapter: {}",
            ctx.summary.name
        );
        let device = &ctx.device;
        let limits = device.limits();
        ensure!(
            limits.max_storage_buffers_per_shader_stage >= REQUIRED_STORAGE_BUFFERS,
            "adapter '{}' supports only {} storage buffers per stage (need {REQUIRED_STORAGE_BUFFERS})",
            ctx.summary.name,
            limits.max_storage_buffers_per_shader_stage
        );
        ensure!(
            limits.max_storage_textures_per_shader_stage >= REQUIRED_STORAGE_TEXTURES,
            "adapter '{}' supports only {} storage textures per stage (need {REQUIRED_STORAGE_TEXTURES})",
            ctx.summary.name,
            limits.max_storage_textures_per_shader_stage
        );

        let oom_scope = device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
        let val_scope = device.push_error_scope(wgpu::ErrorFilter::Validation);

        let cache = ctx.pipeline_cache(PIPELINE_CACHE_NAME);
        let shader = ctx.create_shader("preview.raster", SHADER_SOURCE);

        let frame_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("preview.frame_bgl"),
            entries: &[
                uniform_bgl_entry(0, wgpu::ShaderStages::VERTEX_FRAGMENT),
                storage_bgl_entry(1, wgpu::ShaderStages::VERTEX),
            ],
        });
        let mesh_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("preview.mesh_bgl"),
            entries: &[
                storage_bgl_entry(0, wgpu::ShaderStages::VERTEX),
                storage_bgl_entry(1, wgpu::ShaderStages::VERTEX),
                storage_bgl_entry(2, wgpu::ShaderStages::VERTEX),
                storage_bgl_entry(3, wgpu::ShaderStages::VERTEX),
                storage_bgl_entry(4, wgpu::ShaderStages::VERTEX),
            ],
        });
        let resolve_color_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("preview.resolve_color_bgl"),
            entries: &[
                uniform_bgl_entry(0, wgpu::ShaderStages::COMPUTE),
                texture_bgl_entry(2, wgpu::TextureSampleType::Float { filterable: false }),
                storage_tex_bgl_entry(4, wgpu::TextureFormat::Rgba8Unorm),
            ],
        });
        let resolve_depth_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("preview.resolve_depth_bgl"),
            entries: &[
                uniform_bgl_entry(0, wgpu::ShaderStages::COMPUTE),
                texture_bgl_entry(2, wgpu::TextureSampleType::Float { filterable: false }),
                texture_bgl_entry(3, wgpu::TextureSampleType::Depth),
                storage_tex_bgl_entry(4, wgpu::TextureFormat::Rgba8Unorm),
                storage_tex_bgl_entry(5, wgpu::TextureFormat::R32Float),
            ],
        });

        let render_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("preview.render_layout"),
            bind_group_layouts: &[Some(&frame_bgl), Some(&mesh_bgl)],
            immediate_size: 0,
        });
        let render_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("preview.render_pipeline"),
            layout: Some(&render_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_main"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                buffers: &[],
            },
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                strip_index_format: None,
                front_face: wgpu::FrontFace::Ccw,
                cull_mode: None,
                unclipped_depth: false,
                polygon_mode: wgpu::PolygonMode::Fill,
                conservative: false,
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_write_enabled: Some(true),
                depth_compare: Some(wgpu::CompareFunction::Greater),
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState::default(),
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_main"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: wgpu::TextureFormat::Rgba8Unorm,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            multiview_mask: None,
            cache: cache.as_ref(),
        });

        let resolve_color_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("preview.resolve_color_layout"),
            bind_group_layouts: &[Some(&resolve_color_bgl)],
            immediate_size: 0,
        });
        let resolve_color_pipeline =
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("preview.resolve_color_pipeline"),
                layout: Some(&resolve_color_layout),
                module: &shader,
                entry_point: Some("resolve_color"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                cache: cache.as_ref(),
            });

        let resolve_depth_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("preview.resolve_depth_layout"),
            bind_group_layouts: &[Some(&resolve_depth_bgl)],
            immediate_size: 0,
        });
        let resolve_depth_pipeline =
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("preview.resolve_depth_pipeline"),
                layout: Some(&resolve_depth_layout),
                module: &shader,
                entry_point: Some("resolve_color_depth"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                cache: cache.as_ref(),
            });

        let uniforms_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("preview.uniforms"),
            size: size_of::<Uniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let init_inst_bytes = (INITIAL_INSTANCE_CAPACITY * size_of::<GpuInstance>()) as u64;
        let instances_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("preview.instances"),
            size: init_inst_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let frame_bg = create_frame_bg(device, &frame_bgl, &uniforms_buf, &instances_buf);
        let dummy_storage = upload_storage(device, "preview.dummy_storage", &[0u8; 16]);

        pop_scopes(val_scope, oom_scope).map_err(|e| e.into_anyhow("preview pipeline creation"))?;

        Ok(Self {
            ctx,
            frame_bgl,
            mesh_bgl,
            resolve_color_bgl,
            resolve_depth_bgl,
            render_pipeline,
            resolve_color_pipeline,
            resolve_depth_pipeline,
            uniforms_buf,
            instances_buf,
            frame_bg,
            dummy_storage,
            meshes: HashMap::new(),
            targets: None,
            frame_counter: 0,
            stats: GpuCacheStats::default(),
        })
    }

    fn max_storage_bytes(&self) -> u64 {
        let limits = self.ctx.device.limits();
        limits
            .max_storage_buffer_binding_size
            .min(limits.max_buffer_size)
    }

    fn evict_unused_meshes(&mut self, current_frame: u64) -> bool {
        let before = self.meshes.len();
        self.meshes
            .retain(|_, mesh| mesh.last_used_frame == current_frame);
        self.stats.cached_meshes = self.meshes.len();
        self.meshes.len() < before
    }

    fn run_with_oom_retry<T>(
        &mut self,
        current_frame: u64,
        what: &str,
        mut op: impl FnMut(&Self) -> T,
    ) -> Result<T> {
        for attempt in 0..2 {
            let oom = self
                .ctx
                .device
                .push_error_scope(wgpu::ErrorFilter::OutOfMemory);
            let val = self
                .ctx
                .device
                .push_error_scope(wgpu::ErrorFilter::Validation);
            let value = op(self);
            match pop_scopes(val, oom) {
                Ok(()) => return Ok(value),
                Err(ScopeError::OutOfMemory(_))
                    if attempt == 0 && self.evict_unused_meshes(current_frame) =>
                {
                    drop(value);
                    let _ = self.ctx.device.poll(wgpu::PollType::Poll);
                }
                Err(err) => return Err(err.into_anyhow(what)),
            }
        }
        unreachable!("loop always returns on attempt 1")
    }

    fn prepare_meshes(
        &mut self,
        active: &[Arc<PreparedMesh>],
        shading: Shading,
        frame_id: u64,
    ) -> Result<()> {
        let max_storage = self.max_storage_bytes();

        // Pin every already-cached mesh needed by this frame before any new
        // upload so OOM eviction never drops a mesh we are about to draw.
        for mesh in active {
            if let Some(entry) = self.meshes.get_mut(&mesh.key) {
                entry.last_used_frame = frame_id;
            }
        }

        for mesh in active {
            let need_smooth =
                shading == Shading::Smooth || (shading != Shading::Flat && mesh.has_smooth);
            let need_flat =
                shading == Shading::Flat || (shading != Shading::Smooth && mesh.has_flat);

            if let Some(existing) = self.meshes.get(&mesh.key) {
                let add_smooth = need_smooth && existing.smooth_normals.is_none();
                let add_flat = need_flat && existing.face_normals.is_none();
                if add_smooth || add_flat {
                    let smooth_bytes = if add_smooth {
                        let bytes = bytemuck::cast_slice::<[f32; 3], u8>(mesh.smooth_normals());
                        check_storage_size(bytes.len(), max_storage, "smooth_normals")?;
                        Some(bytes)
                    } else {
                        None
                    };
                    let face_bytes = if add_flat {
                        let bytes = bytemuck::cast_slice::<[f32; 3], u8>(mesh.face_normals());
                        check_storage_size(bytes.len(), max_storage, "face_normals")?;
                        Some(bytes)
                    } else {
                        None
                    };
                    let (new_smooth, new_flat) =
                        self.run_with_oom_retry(frame_id, "lazy normal upload", |this| {
                            let s = smooth_bytes
                                .map(|b| upload_storage(&this.ctx.device, "preview.smooth_n", b));
                            let f = face_bytes
                                .map(|b| upload_storage(&this.ctx.device, "preview.face_n", b));
                            (s, f)
                        })?;
                    let entry = self
                        .meshes
                        .get_mut(&mesh.key)
                        .context("pinned mesh missing from cache")?;
                    if let Some(buf) = new_smooth {
                        entry.smooth_normals = Some(buf);
                    }
                    if let Some(buf) = new_flat {
                        entry.face_normals = Some(buf);
                    }
                    let smooth_ref = entry.smooth_normals.as_ref().unwrap_or(&self.dummy_storage);
                    let face_ref = entry.face_normals.as_ref().unwrap_or(&self.dummy_storage);
                    entry.bind_group = create_mesh_bg(
                        &self.ctx.device,
                        &self.mesh_bgl,
                        [
                            &entry.positions,
                            &entry.indices,
                            &entry.tri_flags,
                            smooth_ref,
                            face_ref,
                        ],
                    );
                }
                self.stats.hits += 1;
                continue;
            }

            ensure!(
                !mesh.positions.is_empty(),
                "mesh has triangles but no vertices"
            );
            ensure!(
                mesh.tri_flags.len() == mesh.indices.len(),
                "mesh tri_flags length mismatch"
            );
            let tri_count =
                u32::try_from(mesh.indices.len()).context("mesh triangle count exceeds u32")?;
            ensure!(
                u64::from(tri_count) * 3 <= u64::from(u32::MAX),
                "mesh vertex pull count exceeds u32"
            );

            let pos_bytes = bytemuck::cast_slice::<[f32; 3], u8>(&mesh.positions);
            let idx_bytes = bytemuck::cast_slice::<[u32; 3], u8>(&mesh.indices);
            let packed_flags = pack_tri_flags(&mesh.tri_flags);
            let flag_bytes = bytemuck::cast_slice::<u32, u8>(&packed_flags);
            check_storage_size(pos_bytes.len(), max_storage, "positions")?;
            check_storage_size(idx_bytes.len(), max_storage, "indices")?;
            check_storage_size(flag_bytes.len(), max_storage, "tri_flags")?;

            let smooth_bytes = if need_smooth {
                let bytes = bytemuck::cast_slice::<[f32; 3], u8>(mesh.smooth_normals());
                check_storage_size(bytes.len(), max_storage, "smooth_normals")?;
                Some(bytes)
            } else {
                None
            };
            let face_bytes = if need_flat {
                let bytes = bytemuck::cast_slice::<[f32; 3], u8>(mesh.face_normals());
                check_storage_size(bytes.len(), max_storage, "face_normals")?;
                Some(bytes)
            } else {
                None
            };

            let cached = self.run_with_oom_retry(frame_id, "mesh upload", |this| {
                let device = &this.ctx.device;
                let positions = upload_storage(device, "preview.positions", pos_bytes);
                let indices = upload_storage(device, "preview.indices", idx_bytes);
                let tri_flags = upload_storage(device, "preview.tri_flags", flag_bytes);
                let smooth_normals =
                    smooth_bytes.map(|b| upload_storage(device, "preview.smooth_n", b));
                let face_normals = face_bytes.map(|b| upload_storage(device, "preview.face_n", b));
                let smooth_ref = smooth_normals.as_ref().unwrap_or(&this.dummy_storage);
                let face_ref = face_normals.as_ref().unwrap_or(&this.dummy_storage);
                let bind_group = create_mesh_bg(
                    device,
                    &this.mesh_bgl,
                    [&positions, &indices, &tri_flags, smooth_ref, face_ref],
                );
                CachedGpuMesh {
                    positions,
                    indices,
                    tri_flags,
                    smooth_normals,
                    face_normals,
                    bind_group,
                    last_used_frame: frame_id,
                    tri_count,
                }
            })?;

            self.meshes.insert(mesh.key, cached);
            self.stats.uploads += 1;
        }

        self.stats.cached_meshes = self.meshes.len();
        Ok(())
    }

    fn ensure_instances_buf(&mut self, count: usize, frame_id: u64) -> Result<()> {
        let needed = (count as u64)
            .checked_mul(size_of::<GpuInstance>() as u64)
            .context("instance buffer size overflow")?;
        let max_storage = self.max_storage_bytes();
        ensure!(
            needed <= max_storage,
            "instance buffer ({needed} bytes) exceeds device limit ({max_storage} bytes)"
        );
        if self.instances_buf.size() >= needed {
            return Ok(());
        }
        let grown = needed
            .checked_next_power_of_two()
            .unwrap_or(max_storage)
            .min(max_storage)
            .max(needed);
        let (buf, bg) = self.run_with_oom_retry(frame_id, "instance buffer resize", |this| {
            let buf = this.ctx.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("preview.instances"),
                size: grown,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let bg = create_frame_bg(&this.ctx.device, &this.frame_bgl, &this.uniforms_buf, &buf);
            (buf, bg)
        })?;
        self.instances_buf = buf;
        self.frame_bg = bg;
        Ok(())
    }

    fn ensure_targets(&mut self, req: &RenderRequest<'_>, frame_id: u64) -> Result<()> {
        let ssaa = req.settings.ssaa;
        let matches = self
            .targets
            .as_ref()
            .is_some_and(|t| t.out_w == req.out_w && t.out_h == req.out_h && t.ssaa == ssaa);
        if !matches {
            let unpadded_bpr = req.out_w.checked_mul(4).context("row byte size overflow")?;
            let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
            let padded_bpr = unpadded_bpr
                .checked_add(align - 1)
                .context("aligned row byte size overflow")?
                & !(align - 1);
            let copy_bytes = u64::from(padded_bpr) * u64::from(req.out_h);
            let max_buf = self.ctx.device.limits().max_buffer_size;
            ensure!(
                copy_bytes <= max_buf,
                "readback buffer ({copy_bytes} bytes) exceeds device limit ({max_buf} bytes)"
            );

            // Drop old targets before allocating replacements to avoid peak-VRAM doubling.
            self.targets = None;
            let targets =
                self.run_with_oom_retry(frame_id, "render target allocation", |this| {
                    let device = &this.ctx.device;
                    let sample_usage = if ssaa {
                        wgpu::TextureUsages::RENDER_ATTACHMENT
                            | wgpu::TextureUsages::TEXTURE_BINDING
                    } else {
                        wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC
                    };
                    let color_tex = create_texture_2d(
                        device,
                        "preview.color",
                        req.sample_w,
                        req.sample_h,
                        wgpu::TextureFormat::Rgba8Unorm,
                        sample_usage,
                    );
                    let color_view = color_tex.create_view(&wgpu::TextureViewDescriptor::default());
                    let depth_tex = create_texture_2d(
                        device,
                        "preview.depth",
                        req.sample_w,
                        req.sample_h,
                        wgpu::TextureFormat::Depth32Float,
                        sample_usage,
                    );
                    let depth_view = depth_tex.create_view(&wgpu::TextureViewDescriptor::default());

                    let ssaa_targets = ssaa.then(|| {
                        let resolved_color = create_texture_2d(
                            device,
                            "preview.resolved_color",
                            req.out_w,
                            req.out_h,
                            wgpu::TextureFormat::Rgba8Unorm,
                            wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::COPY_SRC,
                        );
                        let resolved_color_view =
                            resolved_color.create_view(&wgpu::TextureViewDescriptor::default());
                        let resolve_color_bg =
                            device.create_bind_group(&wgpu::BindGroupDescriptor {
                                label: Some("preview.resolve_color_bg"),
                                layout: &this.resolve_color_bgl,
                                entries: &[
                                    wgpu::BindGroupEntry {
                                        binding: 0,
                                        resource: this.uniforms_buf.as_entire_binding(),
                                    },
                                    wgpu::BindGroupEntry {
                                        binding: 2,
                                        resource: wgpu::BindingResource::TextureView(&color_view),
                                    },
                                    wgpu::BindGroupEntry {
                                        binding: 4,
                                        resource: wgpu::BindingResource::TextureView(
                                            &resolved_color_view,
                                        ),
                                    },
                                ],
                            });
                        SsaaTargets {
                            resolved_color,
                            resolved_color_view,
                            resolve_color_bg,
                            resolved_depth: None,
                            resolve_depth_bg: None,
                        }
                    });

                    let color_staging = Some(create_staging_buffer(
                        device,
                        "preview.color_staging",
                        copy_bytes,
                    ));

                    RenderTargets {
                        out_w: req.out_w,
                        out_h: req.out_h,
                        ssaa,
                        padded_bpr,
                        copy_bytes,
                        color_tex,
                        color_view,
                        depth_tex,
                        depth_view,
                        ssaa_targets,
                        color_staging,
                        depth_staging: None,
                    }
                })?;
            self.targets = Some(targets);
        }

        // Lazily (re)create staging buffers and SSAA resolved depth target when needed.
        let (need_color_staging, need_depth_staging, need_ssaa_depth, copy_bytes) = {
            let t = self.targets.as_ref().context("render targets missing")?;
            let need_ssaa_depth = req.need_depth
                && t.ssaa_targets
                    .as_ref()
                    .is_some_and(|s| s.resolved_depth.is_none());
            (
                t.color_staging.is_none(),
                req.need_depth && t.depth_staging.is_none(),
                need_ssaa_depth,
                t.copy_bytes,
            )
        };

        if need_color_staging || need_depth_staging || need_ssaa_depth {
            let (new_cs, new_ds, new_rd) =
                self.run_with_oom_retry(frame_id, "readback target allocation", |this| {
                    let device = &this.ctx.device;
                    let cs = need_color_staging.then(|| {
                        create_staging_buffer(device, "preview.color_staging", copy_bytes)
                    });
                    let ds = need_depth_staging.then(|| {
                        create_staging_buffer(device, "preview.depth_staging", copy_bytes)
                    });
                    let rd = need_ssaa_depth.then(|| {
                        let tex = create_texture_2d(
                            device,
                            "preview.resolved_depth",
                            req.out_w,
                            req.out_h,
                            wgpu::TextureFormat::R32Float,
                            wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::COPY_SRC,
                        );
                        let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
                        (tex, view)
                    });
                    (cs, ds, rd)
                })?;

            let t = self.targets.as_mut().context("render targets missing")?;
            if let Some(cs) = new_cs {
                t.color_staging = Some(cs);
            }
            if let Some(ds) = new_ds {
                t.depth_staging = Some(ds);
            }
            if let Some((tex, view)) = new_rd {
                let ssaa_t = t.ssaa_targets.as_mut().context("SSAA targets missing")?;
                let bg = self
                    .ctx
                    .device
                    .create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some("preview.resolve_depth_bg"),
                        layout: &self.resolve_depth_bgl,
                        entries: &[
                            wgpu::BindGroupEntry {
                                binding: 0,
                                resource: self.uniforms_buf.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 2,
                                resource: wgpu::BindingResource::TextureView(&t.color_view),
                            },
                            wgpu::BindGroupEntry {
                                binding: 3,
                                resource: wgpu::BindingResource::TextureView(&t.depth_view),
                            },
                            wgpu::BindGroupEntry {
                                binding: 4,
                                resource: wgpu::BindingResource::TextureView(
                                    &ssaa_t.resolved_color_view,
                                ),
                            },
                            wgpu::BindGroupEntry {
                                binding: 5,
                                resource: wgpu::BindingResource::TextureView(&view),
                            },
                        ],
                    });
                ssaa_t.resolved_depth = Some(tex);
                ssaa_t.resolve_depth_bg = Some(bg);
            }
        }

        Ok(())
    }

    fn render(&mut self, req: &RenderRequest<'_>) -> Result<Frame> {
        let limits = self.ctx.device.limits();
        ensure!(
            req.sample_w <= limits.max_texture_dimension_2d
                && req.sample_h <= limits.max_texture_dimension_2d,
            "render target {}x{} exceeds max_texture_dimension_2d ({})",
            req.sample_w,
            req.sample_h,
            limits.max_texture_dimension_2d
        );
        if req.settings.ssaa {
            let gx = req.out_w.div_ceil(RESOLVE_WORKGROUP);
            let gy = req.out_h.div_ceil(RESOLVE_WORKGROUP);
            ensure!(
                gx <= limits.max_compute_workgroups_per_dimension
                    && gy <= limits.max_compute_workgroups_per_dimension,
                "SSAA resolve dispatch {gx}x{gy} exceeds max_compute_workgroups_per_dimension ({})",
                limits.max_compute_workgroups_per_dimension
            );
        }

        self.frame_counter = self.frame_counter.wrapping_add(1);
        let frame_id = self.frame_counter;

        self.prepare_meshes(req.active_meshes, req.settings.shading, frame_id)?;
        self.ensure_instances_buf(req.instances.len(), frame_id)?;
        self.ensure_targets(req, frame_id)?;

        // Take staging buffers out while mapping so any error or timeout never
        // leaves a mapped or map-pending buffer cached for the next frame.
        let (color_staging, depth_staging, padded_bpr, copy_bytes) = {
            let t = self.targets.as_mut().context("render targets missing")?;
            let cs = t
                .color_staging
                .take()
                .context("color staging buffer missing")?;
            let ds = if req.need_depth {
                Some(
                    t.depth_staging
                        .take()
                        .context("depth staging buffer missing")?,
                )
            } else {
                None
            };
            (cs, ds, t.padded_bpr, t.copy_bytes)
        };

        let device = &self.ctx.device;
        let queue = &self.ctx.queue;
        let targets = self.targets.as_ref().context("render targets missing")?;

        let oom_scope = device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
        let val_scope = device.push_error_scope(wgpu::ErrorFilter::Validation);

        let uniforms = build_uniforms(req);
        queue.write_buffer(&self.uniforms_buf, 0, bytemuck::bytes_of(&uniforms));
        queue.write_buffer(&self.instances_buf, 0, bytemuck::cast_slice(req.instances));

        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("preview.frame"),
        });

        let bg = req.settings.background;
        let clear_color = wgpu::Color {
            r: f64::from(bg[0]) / 255.0,
            g: f64::from(bg[1]) / 255.0,
            b: f64::from(bg[2]) / 255.0,
            a: f64::from(bg[3]) / 255.0,
        };
        let depth_store = if req.need_depth {
            wgpu::StoreOp::Store
        } else {
            wgpu::StoreOp::Discard
        };

        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("preview.raster_pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &targets.color_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(clear_color),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &targets.depth_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(0.0),
                        store: depth_store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(&self.render_pipeline);
            pass.set_bind_group(0, &self.frame_bg, &[]);
            for run in req.draws {
                let mesh = self
                    .meshes
                    .get(&run.key)
                    .context("cached mesh missing during draw")?;
                pass.set_bind_group(1, &mesh.bind_group, &[]);
                pass.draw(0..mesh.tri_count * 3, run.start..run.end);
            }
        }

        let copy_extent = wgpu::Extent3d {
            width: req.out_w,
            height: req.out_h,
            depth_or_array_layers: 1,
        };
        let copy_layout = wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(padded_bpr),
            rows_per_image: Some(req.out_h),
        };

        let (color_src, depth_src, depth_aspect) = if let Some(ssaa_t) = &targets.ssaa_targets {
            {
                let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("preview.ssaa_resolve"),
                    timestamp_writes: None,
                });
                if req.need_depth {
                    let resolve_bg = ssaa_t
                        .resolve_depth_bg
                        .as_ref()
                        .context("SSAA depth resolve bind group missing")?;
                    cpass.set_pipeline(&self.resolve_depth_pipeline);
                    cpass.set_bind_group(0, resolve_bg, &[]);
                } else {
                    cpass.set_pipeline(&self.resolve_color_pipeline);
                    cpass.set_bind_group(0, &ssaa_t.resolve_color_bg, &[]);
                }
                cpass.dispatch_workgroups(
                    req.out_w.div_ceil(RESOLVE_WORKGROUP),
                    req.out_h.div_ceil(RESOLVE_WORKGROUP),
                    1,
                );
            }
            (
                &ssaa_t.resolved_color,
                ssaa_t.resolved_depth.as_ref(),
                wgpu::TextureAspect::All,
            )
        } else {
            (
                &targets.color_tex,
                Some(&targets.depth_tex),
                wgpu::TextureAspect::DepthOnly,
            )
        };

        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: color_src,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &color_staging,
                layout: copy_layout,
            },
            copy_extent,
        );

        if let Some(ds) = &depth_staging {
            let src = depth_src.context("depth source texture missing")?;
            encoder.copy_texture_to_buffer(
                wgpu::TexelCopyTextureInfo {
                    texture: src,
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: depth_aspect,
                },
                wgpu::TexelCopyBufferInfo {
                    buffer: ds,
                    layout: copy_layout,
                },
                copy_extent,
            );
        }

        let sub = queue.submit(Some(encoder.finish()));

        let color_slice = color_staging.slice(..copy_bytes);
        let (color_tx, color_rx) = mpsc::channel();
        color_slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = color_tx.send(res);
        });

        let depth_rx = depth_staging.as_ref().map(|ds| {
            let (tx, rx) = mpsc::channel();
            ds.slice(..copy_bytes)
                .map_async(wgpu::MapMode::Read, move |res| {
                    let _ = tx.send(res);
                });
            rx
        });

        let poll_res = device.poll(wgpu::PollType::Wait {
            submission_index: Some(sub),
            timeout: Some(READBACK_TIMEOUT),
        });
        let scope_res = pop_scopes(val_scope, oom_scope);

        match poll_res {
            Ok(status) if status.wait_finished() => {}
            Ok(status) => bail!("GPU preview poll did not finish ({status:?})"),
            Err(wgpu::PollError::Timeout) => {
                bail!("GPU preview timed out after {READBACK_TIMEOUT:?}")
            }
            Err(err) => bail!("GPU preview poll failed: {err}"),
        }
        scope_res.map_err(|e| e.into_anyhow("preview frame"))?;

        wait_map(color_rx, "color")?;
        if let Some(rx) = depth_rx {
            wait_map(rx, "depth")?;
        }

        let width = req.out_w as usize;
        let height = req.out_h as usize;
        let row_bytes = width * 4;
        let stride = padded_bpr as usize;

        let rgba = {
            let mapped = match color_slice.get_mapped_range() {
                Ok(view) => view,
                Err(err) => {
                    color_staging.unmap();
                    if let Some(ds) = &depth_staging {
                        ds.unmap();
                    }
                    bail!("color mapped range unavailable: {err}");
                }
            };
            let mut rgba = vec![[0u8; 4]; width * height];
            let dst: &mut [u8] = bytemuck::cast_slice_mut(&mut rgba);
            if stride == row_bytes {
                dst.copy_from_slice(&mapped[..dst.len()]);
            } else {
                for (y, dst_row) in dst.chunks_exact_mut(row_bytes).enumerate() {
                    let off = y * stride;
                    dst_row.copy_from_slice(&mapped[off..off + row_bytes]);
                }
            }
            drop(mapped);
            color_staging.unmap();
            rgba
        };

        let depth = if let Some(ds) = &depth_staging {
            let mapped = match ds.slice(..copy_bytes).get_mapped_range() {
                Ok(view) => view,
                Err(err) => {
                    ds.unmap();
                    bail!("depth mapped range unavailable: {err}");
                }
            };
            let perspective = req.view.perspective;
            let near = f64::from(req.view.near);
            let far = f64::from(req.view.far);
            let mut depth = Vec::with_capacity(width * height);
            for y in 0..height {
                let off = y * stride;
                let row = &mapped[off..off + row_bytes];
                for &chunk in row.as_chunks::<4>().0 {
                    let z_ndc = f32::from_le_bytes(chunk);
                    depth.push(decode_axial_depth(z_ndc, perspective, near, far));
                }
            }
            drop(mapped);
            ds.unmap();
            depth
        } else {
            Vec::new()
        };

        if let Some(t) = self.targets.as_mut() {
            t.color_staging = Some(color_staging);
            if let Some(ds) = depth_staging {
                t.depth_staging = Some(ds);
            }
        }

        self.stats.frames += 1;
        self.stats.cached_meshes = self.meshes.len();

        Ok(Frame {
            width,
            height,
            rgba,
            depth,
        })
    }
}
