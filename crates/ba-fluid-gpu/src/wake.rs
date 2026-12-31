//! Production hull-locked shallow-water Kelvin wake with coupled draining
//! surfactant webs, depth-stratified bubbles and breaking spray.
//!
//! The same pure, deterministic field model runs on the GPU through the
//! embedded WGSL compute shader `wake/wake.wgsl` and on the CPU through
//! [`cpu_frame`]. A frame is a pure function of the configuration and
//! `t_ns`: seeking to any timestamp never depends on previously requested
//! frames, and every temporal term repeats exactly after [`PERIOD_NS`].
//!
//! Coordinates are hull-locked pixel centres: the transom sits at
//! `transom_px`, `+x` is to starboard and `+y` trails aft. `height` is
//! a signed gravity-wave elevation in metres, computed from the stationary
//! deep-water Kelvin phase (dispersion `omega^2 = g k` in the boat frame,
//! cusp half-angle `asin(1/3)`, transverse wavelength `2 pi v^2 / g`)
//! coupled to linearized shallow-water characteristics at an effective
//! depth of half a beam, propeller wash ripples and surfactant damping.
//! This is a reduced-order analytic model, not a time-marched CFD solve.
//!
//! Surfactant coverage is a draining filigree web whose cell centres stay
//! clear, with an additional clear centre window between the twin outboards
//! near the transom. Bubble opacity composites three depth strata
//! independently of coverage and spray so bubbles remain visible beneath
//! foam and breaking crests: near-surface cavitation, mid-depth prop-wash
//! lanes and a deep, broad hull-entrained trail.

use std::mem::size_of;
use std::sync::Arc;

use bytemuck::{Pod, Zeroable, bytes_of, cast_slice};
use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::gpu_context::GpuContext;

pub mod bake;
mod transport;

const WORKGROUP: u32 = 8;

/// Exact period of every temporal term in nanoseconds. Frames at `t` and
/// `t + PERIOD_NS` are identical.
pub const PERIOD_NS: u64 = 2_000_000_000;

const G: f32 = 9.81;
const OMEGA: f32 = std::f32::consts::PI; // 2*pi / 2 s
const PROP_OMEGA: f32 = std::f32::consts::PI * 18.0; // 2*pi * 9 Hz
const BREAK_OMEGA: f32 = std::f32::consts::PI * 3.0; // 2*pi * 1.5 Hz

/// Errors returned by the wake generator. Every variant implements
/// [`std::fmt::Display`] through [`thiserror::Error`].
#[derive(Debug, Error)]
pub enum WakeError {
    /// Configuration is missing, non-finite or outside the bounded grid and
    /// physical parameter ranges.
    #[error("invalid wake configuration: {0}")]
    InvalidConfig(String),
    /// GPU acquisition, shader validation, dispatch or read-back failed.
    #[error("GPU wake error: {0}")]
    Gpu(String),
}

/// Result alias for wake generation.
pub type WakeResult<T> = Result<T, WakeError>;

/// One immersed outboard propeller / thruster in hull coordinates.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Prop {
    /// Lateral offset from the hull centreline in metres (+starboard).
    pub x_offset_m: f32,
    /// Longitudinal distance aft of the transom in metres.
    pub aft_m: f32,
    /// Propeller radius in metres.
    pub radius_m: f32,
    /// Immersion fraction in `0..=1` (0 dry/raised, 1 fully submerged).
    pub immersion: f32,
}

impl Default for Prop {
    fn default() -> Self {
        Self {
            x_offset_m: 0.55,
            aft_m: 0.55,
            radius_m: 0.24,
            immersion: 0.75,
        }
    }
}

fn default_width() -> u32 {
    512
}
fn default_height() -> u32 {
    384
}
fn default_v_boat_m_s() -> f32 {
    6.5
}
fn default_beam_m() -> f32 {
    2.4
}
fn default_length_m() -> f32 {
    6.5
}
fn default_meters_per_px() -> f32 {
    0.04
}
fn default_transom_px() -> [f32; 2] {
    [256.0, 70.0]
}
fn default_props() -> Vec<Prop> {
    vec![
        Prop {
            x_offset_m: -0.55,
            ..Prop::default()
        },
        Prop {
            x_offset_m: 0.55,
            ..Prop::default()
        },
    ]
}

/// Configuration of one hull-locked wake frame. Defaults to a 512x384 grid at
/// 4 cm per pixel with a pair of twin outboards.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct WakeConfig {
    pub width: u32,
    pub height: u32,
    pub v_boat_m_s: f32,
    pub beam_m: f32,
    pub length_m: f32,
    pub meters_per_px: f32,
    pub transom_px: [f32; 2],
    pub props: Vec<Prop>,
}

impl Default for WakeConfig {
    fn default() -> Self {
        Self {
            width: default_width(),
            height: default_height(),
            v_boat_m_s: default_v_boat_m_s(),
            beam_m: default_beam_m(),
            length_m: default_length_m(),
            meters_per_px: default_meters_per_px(),
            transom_px: default_transom_px(),
            props: default_props(),
        }
    }
}

/// Output fields of one wake frame.
///
/// All vectors have `width * height` row-major cells. `normal` is
/// interleaved XYZ (`3 * width * height` floats). `coverage`,
/// `bubble_opacity` and `spray` are unlit values in `0..=1`; `height`
/// is the signed free-surface elevation in metres.
#[derive(Debug, Clone, PartialEq)]
pub struct WakeFrame {
    pub coverage: Vec<f32>,
    pub bubble_opacity: Vec<f32>,
    pub spray: Vec<f32>,
    pub height: Vec<f32>,
    pub normal: Vec<f32>,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default, Pod, Zeroable)]
struct WakeParams {
    dims: [u32; 4],
    boat: [f32; 4],
    transom: [f32; 4],
    aux: [f32; 4],
}

const _: () = assert!(size_of::<WakeParams>() == 64);

/// GPU wake generator owning the compiled compute pipelines.
pub struct WakeGpu {
    ctx: Arc<GpuContext>,
    layout: wgpu::BindGroupLayout,
    fields_pipeline: wgpu::ComputePipeline,
    normals_pipeline: wgpu::ComputePipeline,
}

impl WakeGpu {
    /// Acquires the shared wgpu context, compiles the wake WGSL shader and
    /// builds both compute pipelines.
    pub fn new() -> WakeResult<Self> {
        let ctx = GpuContext::acquire().map_err(|e| WakeError::Gpu(e.to_string()))?;
        let device = &ctx.device;
        let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let module = ctx.create_shader(
            "wake",
            concat!(
                include_str!("wake/transport.wgsl"),
                "\n",
                include_str!("wake/wake.wgsl")
            ),
        );
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("wake"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                storage_entry(1, true),
                storage_entry(2, false),
                storage_entry(3, false),
            ],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("wake"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let pipeline = |entry: &'static str| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry),
                layout: Some(&pipeline_layout),
                module: &module,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: None,
            })
        };
        let fields_pipeline = pipeline("wake_fields");
        let normals_pipeline = pipeline("wake_normals");
        if let Some(error) = pollster::block_on(scope.pop()) {
            return Err(WakeError::Gpu(format!(
                "wake shader validation failed: {error}"
            )));
        }
        Ok(Self {
            ctx,
            layout,
            fields_pipeline,
            normals_pipeline,
        })
    }

    /// Evaluates one deterministic wake frame at timestamp `t_ns`.
    pub fn frame(&self, config: &WakeConfig, t_ns: u64) -> WakeResult<WakeFrame> {
        validate_config(config)?;
        let width = config.width;
        let height = config.height;
        let cells = (u64::from(width) * u64::from(height)) as usize;
        let phase = phase_seconds(t_ns);
        let params = make_params(config, phase);
        let mut props = vec![[0.0_f32; 4]; config.props.len().max(1)];
        for (dst, prop) in props.iter_mut().zip(&config.props) {
            *dst = [prop.x_offset_m, prop.aft_m, prop.radius_m, prop.immersion];
        }
        let cell_bytes = (cells as u64)
            .checked_mul(size_of::<[f32; 4]>() as u64)
            .ok_or_else(|| WakeError::Gpu("wake field byte size overflow".into()))?;
        let prop_bytes = (props.len() as u64)
            .checked_mul(size_of::<[f32; 4]>() as u64)
            .ok_or_else(|| WakeError::Gpu("wake prop byte size overflow".into()))?;
        let device = &self.ctx.device;
        let limits = device.limits();
        let binding_limit = limits
            .max_storage_buffer_binding_size
            .min(limits.max_buffer_size);
        if cell_bytes > binding_limit || prop_bytes > binding_limit {
            return Err(WakeError::Gpu(
                "wake resolution or props exceed device buffer limits".into(),
            ));
        }
        let groups_x = width.div_ceil(WORKGROUP);
        let groups_y = height.div_ceil(WORKGROUP);
        let max_groups = limits.max_compute_workgroups_per_dimension;
        if groups_x > max_groups || groups_y > max_groups {
            return Err(WakeError::Gpu(format!(
                "wake dispatch {groups_x}x{groups_y} exceeds {max_groups} workgroups per axis"
            )));
        }
        let uniform = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("wake params"),
            size: size_of::<WakeParams>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let prop_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("wake props"),
            size: prop_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let fields = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("wake fields"),
            size: cell_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let normals = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("wake normals"),
            size: cell_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        self.ctx.queue.write_buffer(&uniform, 0, bytes_of(&params));
        self.ctx
            .queue
            .write_buffer(&prop_buffer, 0, cast_slice(&props));
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("wake"),
            layout: &self.layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: uniform.as_entire_binding(),
                },
                buffer_entry(1, &prop_buffer),
                buffer_entry(2, &fields),
                buffer_entry(3, &normals),
            ],
        });
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("wake"),
        });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("wake fields"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.fields_pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
            pass.dispatch_workgroups(groups_x, groups_y, 1);
        }
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("wake normals"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.normals_pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
            pass.dispatch_workgroups(groups_x, groups_y, 1);
        }
        self.ctx.queue.submit(Some(encoder.finish()));
        let field_cells: Vec<[f32; 4]> = self
            .ctx
            .read_buffer_typed(&fields, cells)
            .map_err(|e| WakeError::Gpu(e.to_string()))?;
        let normal_cells: Vec<[f32; 4]> = self
            .ctx
            .read_buffer_typed(&normals, cells)
            .map_err(|e| WakeError::Gpu(e.to_string()))?;
        Ok(unpack_frame(field_cells, normal_cells))
    }
}

fn storage_entry(binding: u32, read_only: bool) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn buffer_entry(binding: u32, buffer: &wgpu::Buffer) -> wgpu::BindGroupEntry<'_> {
    wgpu::BindGroupEntry {
        binding,
        resource: buffer.as_entire_binding(),
    }
}

/// Evaluates the same deterministic wake frame on the CPU.
pub fn cpu_frame(config: &WakeConfig, t_ns: u64) -> WakeResult<WakeFrame> {
    validate_config(config)?;
    let width = config.width as usize;
    let height = config.height as usize;
    let cells = width * height;
    let phase = phase_seconds(t_ns);
    let ctx = CellCtx {
        v: config.v_boat_m_s,
        beam: config.beam_m,
        length_m: config.length_m,
        mpp: config.meters_per_px,
        tx: config.transom_px[0],
        ty: config.transom_px[1],
        t: phase,
        props: &config.props,
    };
    let mut fields = vec![[0.0_f32; 4]; cells];
    for row in 0..height {
        for col in 0..width {
            fields[row * width + col] = ctx.cell_fields(col as u32, row as u32);
        }
    }
    let mut normals = vec![[0.0_f32; 4]; cells];
    for row in 0..height {
        for col in 0..width {
            let xm = if col > 0 { col - 1 } else { col };
            let xp = if col + 1 < width { col + 1 } else { col };
            let ym = if row > 0 { row - 1 } else { row };
            let yp = if row + 1 < height { row + 1 } else { row };
            let hm = fields[row * width + xm][3];
            let hp = fields[row * width + xp][3];
            let hu = fields[ym * width + col][3];
            let hd = fields[yp * width + col][3];
            let mpp = config.meters_per_px;
            let dhdx = if xp != xm {
                (hp - hm) / ((xp - xm) as f32 * mpp)
            } else {
                0.0
            };
            let dhdy = if yp != ym {
                (hd - hu) / ((yp - ym) as f32 * mpp)
            } else {
                0.0
            };
            let nx = -dhdx;
            let ny = -dhdy;
            let inv = 1.0 / (nx * nx + ny * ny + 1.0).sqrt();
            normals[row * width + col] = [nx * inv, ny * inv, inv, 0.0];
        }
    }
    Ok(unpack_frame(fields, normals))
}

fn unpack_frame(fields: Vec<[f32; 4]>, normals: Vec<[f32; 4]>) -> WakeFrame {
    let cells = fields.len();
    let mut coverage = Vec::with_capacity(cells);
    let mut bubble_opacity = Vec::with_capacity(cells);
    let mut spray = Vec::with_capacity(cells);
    let mut height = Vec::with_capacity(cells);
    for cell in fields {
        coverage.push(cell[0].clamp(0.0, 1.0));
        bubble_opacity.push(cell[1].clamp(0.0, 1.0));
        spray.push(cell[2].clamp(0.0, 1.0));
        height.push(cell[3]);
    }
    let mut normal = Vec::with_capacity(cells * 3);
    for cell in normals {
        normal.extend_from_slice(&[cell[0], cell[1], cell[2]]);
    }
    WakeFrame {
        coverage,
        bubble_opacity,
        spray,
        height,
        normal,
    }
}

fn phase_seconds(t_ns: u64) -> f32 {
    ((t_ns % PERIOD_NS) as f64 / 1_000_000_000.0) as f32
}

fn make_params(config: &WakeConfig, phase: f32) -> WakeParams {
    WakeParams {
        dims: [config.width, config.height, config.props.len() as u32, 0],
        boat: [
            config.v_boat_m_s,
            config.beam_m,
            config.length_m,
            config.meters_per_px,
        ],
        transom: [config.transom_px[0], config.transom_px[1], phase, 0.0],
        aux: [0.0; 4],
    }
}

/// Validates grid bounds, physical parameters and every propeller entry.
pub fn validate_config(config: &WakeConfig) -> WakeResult<()> {
    let invalid = |message: String| Err(WakeError::InvalidConfig(message));
    if config.width == 0 || config.height == 0 {
        return invalid("width and height must be nonzero".into());
    }
    let cells = u64::from(config.width) * u64::from(config.height);
    if cells > u64::from(u32::MAX) {
        return invalid(format!(
            "resolution {}x{} ({cells} cells) exceeds u32 cell addressing",
            config.width, config.height
        ));
    }
    if !config.v_boat_m_s.is_finite() || !(0.0..=120.0).contains(&config.v_boat_m_s) {
        return invalid(format!(
            "v_boat_m_s must be finite in 0..=120, got {}",
            config.v_boat_m_s
        ));
    }
    if !config.beam_m.is_finite() || !(0.05..=100.0).contains(&config.beam_m) {
        return invalid(format!(
            "beam_m must be finite in 0.05..=100, got {}",
            config.beam_m
        ));
    }
    if !config.length_m.is_finite() || !(0.05..=200.0).contains(&config.length_m) {
        return invalid(format!(
            "length_m must be finite in 0.05..=200, got {}",
            config.length_m
        ));
    }
    if !config.meters_per_px.is_finite() || !(0.0005..=5.0).contains(&config.meters_per_px) {
        return invalid(format!(
            "meters_per_px must be finite in 0.0005..=5, got {}",
            config.meters_per_px
        ));
    }
    if config
        .transom_px
        .iter()
        .any(|v| !v.is_finite() || v.abs() > 65536.)
    {
        return invalid("transom_px must be finite and within ±65536 px".into());
    }
    if u32::try_from(config.props.len()).is_err() {
        return invalid(format!(
            "prop count {} exceeds u32 addressing",
            config.props.len()
        ));
    }
    for (index, prop) in config.props.iter().enumerate() {
        if ![prop.x_offset_m, prop.aft_m, prop.radius_m, prop.immersion]
            .iter()
            .all(|v| v.is_finite())
        {
            return invalid(format!("prop {index} has a non-finite field"));
        }
        if !(-100.0..=100.0).contains(&prop.x_offset_m) {
            return invalid(format!("prop {index} x_offset_m is outside -100..=100 m"));
        }
        if !(-10.0..=100.0).contains(&prop.aft_m) {
            return invalid(format!("prop {index} aft_m is outside -10..=100 m"));
        }
        if !(0.01..=10.0).contains(&prop.radius_m) {
            return invalid(format!("prop {index} radius_m is outside 0.01..=10 m"));
        }
        if !(0.0..=1.0).contains(&prop.immersion) {
            return invalid(format!("prop {index} immersion is outside 0..=1"));
        }
    }
    Ok(())
}

fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    let t = ((x - edge0) / (edge1 - edge0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

fn wake_wedge(x: f32, y: f32) -> (f32, f32) {
    if y <= 0.0 {
        return (0.0, 0.0);
    }
    let disc = y * y - 8.0 * x * x;
    if disc <= 0.0 {
        return (0.0, 0.0);
    }
    let rel = disc / (y * y).max(1e-4);
    (smoothstep(0.0, 0.22, rel), rel)
}

fn wave_amplitude(v: f32, beam: f32, length_m: f32) -> f32 {
    let fr = v / (G * length_m).sqrt();
    (0.16 * fr * (beam / 2.4).powf(0.35)).clamp(0.0, 0.45)
}

fn wave_base(x: f32, y: f32, v: f32, beam: f32, length_m: f32) -> f32 {
    if y <= 0.0 {
        return 0.0;
    }
    let disc = y * y - 8.0 * x * x;
    if disc <= 0.0 {
        return 0.0;
    }
    let rel = disc / (y * y).max(1e-4);
    let wedge = smoothstep(0.0, 0.22, rel);
    if wedge <= 0.0 {
        return 0.0;
    }
    let theta = G / (v * v).max(0.0625);
    let ax = x.abs().max(1e-4);
    let s = disc.max(0.0).sqrt();
    let q1 = (-y + s) / (4.0 * ax);
    let q2 = (-y - s) / (4.0 * ax);
    let r1 = (1.0 + q1 * q1).sqrt();
    let r2 = (1.0 + q2 * q2).sqrt();
    let phi1 = theta * (y + q1 * ax) * r1;
    let phi2 = theta * (y + q2 * ax) * r2;
    let a1 = 1.0 / (1.0 + q1 * q1);
    let a2 = 1.0 / (1.0 + q2 * q2);
    let wave = (a1 * phi1.sin() + a2 * phi2.sin()) / 1.6;
    let amp = wave_amplitude(v, beam, length_m);
    let l0 = 0.75 * length_m;
    let rdecay = (l0 / (l0 + y)).sqrt();
    let onset = smoothstep(0.0, 0.35 * length_m, y);
    amp * wave * rdecay * wedge * onset
}

struct CellCtx<'a> {
    v: f32,
    beam: f32,
    length_m: f32,
    mpp: f32,
    tx: f32,
    ty: f32,
    t: f32,
    props: &'a [Prop],
}

impl CellCtx<'_> {
    fn cell_fields(&self, col: u32, row: u32) -> [f32; 4] {
        let v = self.v;
        let beam = self.beam;
        let length_m = self.length_m;
        let mpp = self.mpp;
        let t = self.t;
        let x = (col as f32 + 0.5 - self.tx) * mpp;
        let y = (row as f32 + 0.5 - self.ty) * mpp;

        let speed_gate = smoothstep(0.0, 1.0, v);
        let speed_spray = (v / 4.0).clamp(0.0, 1.0);
        let ypos = y.max(0.0);
        let (wedge, rel) = wake_wedge(x, y);
        let onset = smoothstep(0.0, 0.35 * length_m, ypos);
        let wake_region = if y > 0.0 { wedge * onset } else { 0.0 };

        let amp = wave_amplitude(v, beam, length_m);
        // Effective water depth is half the beam in the reduced hull model.
        let h_wave = wave_base(x, y, v, beam, length_m)
            + transport::shallow(x, y, v, beam, length_m, 0.5 * beam);
        let strain = (h_wave.abs() / (amp + 1e-4)).clamp(0.0, 1.0);

        let mut h_prop = 0.0_f32;
        let mut prop_env = 0.0_f32;
        let mut bn_prop = 0.0_f32;
        let mut bm_prop = 0.0_f32;
        let mut bd_prop = 0.0_f32;
        let mut prop_spray = 0.0_f32;

        for (i, p) in self.props.iter().enumerate() {
            let px = p.x_offset_m;
            let py = p.aft_m;
            let rad = p.radius_m;
            let imm = p.immersion.clamp(0.0, 1.0);
            let dxp = x - px;
            let dyp = y - py;
            let s = dyp.max(0.0);
            let onset_p = smoothstep(-0.8 * rad, 0.7 * rad, dyp);
            let dir = if px >= 0.0 { 1.0_f32 } else { -1.0_f32 };
            let seed = i as f32 * 1.7 + 0.9 * dir;
            let pulse = 0.5 + 0.5 * (PROP_OMEGA * t * dir - 18.0 * s + seed).sin();
            let pulse2 = 0.5 + 0.5 * (PROP_OMEGA * t * dir - 24.0 * s + seed * 1.3 + 0.7).sin();

            let spread = rad * (1.05 + 0.14 * s);
            let cxn = dxp / spread;
            let core = (-cxn * cxn).exp();
            let decay = (-s / (1.6 * length_m)).exp();
            let wash = imm * core * onset_p * decay;

            let kp = 17.5;
            let ph = kp * s - PROP_OMEGA * t * dir + seed + 0.8 * (2.2 * dxp / rad + 1.1 * s).sin();
            h_prop += wash * 0.025 * (v / 8.0).clamp(0.0, 1.0) * ph.sin() * (0.55 + 0.45 * pulse);

            prop_env = prop_env.max(imm * core * onset_p * (-s / (2.4 * length_m)).exp());

            let spread_n = rad * (0.85 + 0.10 * s);
            let cxn_n = dxp / spread_n;
            bn_prop += imm
                * (-cxn_n * cxn_n).exp()
                * onset_p
                * (-s / (0.45 * length_m)).exp()
                * (0.35 + 0.65 * pulse);

            let spread_m = rad * (1.25 + 0.15 * s);
            let cxm = dxp / spread_m;
            bm_prop += imm
                * (-cxm * cxm).exp()
                * onset_p
                * (-s / (1.3 * length_m)).exp()
                * (0.75 + 0.25 * pulse2);

            let spread_d = rad * (1.6 + 0.18 * s);
            let cxd = dxp / spread_d;
            bd_prop += imm
                * (-cxd * cxd).exp()
                * smoothstep(-rad, 1.5 * rad, dyp)
                * (-s / (3.2 * length_m)).exp();

            let spread_s = rad * (0.75 + 0.30 * s);
            let cxs = dxp / spread_s;
            let rooster = imm
                * (-cxs * cxs).exp()
                * smoothstep(0.0, 0.5 * rad, dyp)
                * (-s / (0.45 * length_m)).exp()
                * (0.2 + 0.8 * pulse * pulse);
            prop_spray += rooster;
        }

        let edge_prox = transport::film_edge(x, y, t, v, beam);
        let drain = 0.5
            + 0.5
                * (2.0 * OMEGA * t - 0.9 * y + 1.7 * (0.8 * x + OMEGA * t).sin() + 2.0 * strain)
                    .sin();
        let web_width = 0.025 + 0.055 * drain;
        let web_cells = 1.0 - smoothstep(web_width, 0.16 + 0.06 * drain, edge_prox);

        let absx = x.abs();
        let centre_window = (1.0 - smoothstep(0.08 * beam, 0.20 * beam, absx))
            * smoothstep(0.0, 0.05 * length_m, ypos)
            * (1.0 - smoothstep(1.0 * length_m, 2.2 * length_m, ypos));
        let surf_env =
            (wake_region * (-ypos / (2.0 * length_m)).exp() * (0.45 + 0.55 * speed_spray))
                .max(0.75 * prop_env);
        let drain_keep = (0.72 + 0.28 * drain) * (1.0 - 0.35 * strain);
        let coverage = (surf_env * web_cells * drain_keep * (1.0 - centre_window) * speed_gate)
            .clamp(0.0, 1.0);

        let bp = 0.5
            + 0.5
                * (BREAK_OMEGA * t - 2.0 * ypos / (0.25 * length_m).max(0.1)
                    + 1.3 * x / beam.max(0.1))
                .sin();
        let wn = (h_wave / (amp + 1e-4)).clamp(-1.5, 1.5);
        let crest = wn.max(0.0);
        let crest4 = crest * crest * crest * crest;
        let rdec_spray = 0.75 / (1.0 + ypos / (1.1 * length_m));
        let edge_break = 1.0 - 0.55 * rel;
        let break_spray = crest4
            * wake_region
            * rdec_spray
            * (0.35 + 0.65 * bp)
            * edge_break
            * 0.80
            * speed_spray;

        let transom_pulse = 0.5 + 0.5 * (2.0 * OMEGA * t + 0.6).sin();
        let transom_w = (0.22 * beam).max(0.05);
        let tb = (absx - 0.35 * beam) / transom_w;
        let transom_band = (-tb * tb).exp();
        let transom_spray = if y > 0.0 {
            transom_band
                * (-ypos / (0.22 * length_m)).exp()
                * smoothstep(0.0, 0.08 * length_m, ypos)
                * (0.35 + 0.65 * transom_pulse)
                * 0.45
                * speed_spray
        } else {
            0.0
        };
        let spray = ((prop_spray * (v / 3.0).clamp(0.0, 1.0) * 0.9 + break_spray + transom_spray)
            * speed_gate)
            .clamp(0.0, 1.0);

        let hw = (0.55 * beam + 0.12 * ypos).max(0.1);
        let hx = x / hw;
        let hull_deep = (-hx * hx).exp()
            * (-ypos / (3.5 * length_m)).exp()
            * smoothstep(0.0, 0.25 * length_m, ypos)
            * (v / 5.0).clamp(0.0, 1.0)
            * if y > 0.0 { 1.0 } else { 0.0 };
        let transom_aerate = if y > 0.0 {
            transom_band
                * (-ypos / (0.30 * length_m)).exp()
                * smoothstep(0.0, 0.06 * length_m, ypos)
                * (0.45 + 0.55 * transom_pulse)
                * 0.35
        } else {
            0.0
        };
        let wake_mid = wake_region * (-ypos / (1.2 * length_m)).exp() * 0.22 * speed_spray;

        let b_near = ((bn_prop + 0.55 * break_spray + transom_aerate) * speed_gate).clamp(0.0, 1.0);
        let b_mid = ((bm_prop + wake_mid) * speed_gate).clamp(0.0, 1.0);
        let b_deep = ((0.75 * bd_prop + 0.55 * hull_deep) * speed_gate).clamp(0.0, 1.0);
        let bubble = (1.0 - (1.0 - 0.60 * b_near) * (1.0 - 0.45 * b_mid) * (1.0 - 0.35 * b_deep))
            .clamp(0.0, 1.0);

        // Keep the optically thin tail representable when subtraction from one
        // rounds to zero. Foam implies a positive entrained-air column.
        let bubble = bubble.max(0.02 * coverage);
        let height_m = h_wave * (1.0 - 0.30 * coverage) + h_prop;
        [coverage, bubble, spray, height_m]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn base_config(width: u32, height: u32) -> WakeConfig {
        WakeConfig {
            width,
            height,
            meters_per_px: 0.04,
            transom_px: [width as f32 * 0.5, height as f32 * 0.16],
            ..WakeConfig::default()
        }
    }

    fn index(config: &WakeConfig, x: u32, y: u32) -> usize {
        (y * config.width + x) as usize
    }

    fn max_abs(values: &[f32]) -> f32 {
        values.iter().fold(0.0_f32, |m, v| m.max(v.abs()))
    }

    #[test]
    fn defaults_are_twin_outboards_and_serde_roundtrips() {
        let config = WakeConfig::default();
        assert_eq!(config.props.len(), 2);
        assert!(config.props[0].x_offset_m < 0.0);
        assert!(config.props[1].x_offset_m > 0.0);
        assert_eq!(config.props[0].x_offset_m, -config.props[1].x_offset_m);
        for prop in &config.props {
            assert!(prop.radius_m > 0.0);
            assert!((0.0..=1.0).contains(&prop.immersion));
        }
        validate_config(&config).unwrap();
        let json = serde_json::to_string(&config).unwrap();
        let roundtrip: WakeConfig = serde_json::from_str(&json).unwrap();
        assert_eq!(roundtrip, config);
        let from_empty: WakeConfig = serde_json::from_str("{}").unwrap();
        assert_eq!(from_empty, config);
        let prop_json = serde_json::to_string(&config.props[0]).unwrap();
        let prop: Prop = serde_json::from_str(&prop_json).unwrap();
        assert_eq!(prop, config.props[0]);
    }

    #[test]
    fn invalid_configurations_are_rejected_with_display_errors() {
        let base = WakeConfig::default();
        let mut bad = Vec::new();
        let mut c = base.clone();
        c.width = 0;
        bad.push(c);
        let mut c = base.clone();
        c.height = 0;
        bad.push(c);
        let mut c = base.clone();
        c.v_boat_m_s = f32::NAN;
        bad.push(c);
        let mut c = base.clone();
        c.beam_m = -1.0;
        bad.push(c);
        let mut c = base.clone();
        c.length_m = 0.0;
        bad.push(c);
        let mut c = base.clone();
        c.meters_per_px = 0.0;
        bad.push(c);
        let mut c = base.clone();
        c.transom_px = [f32::INFINITY, 0.0];
        bad.push(c);
        let mut c = base.clone();
        c.props[0].radius_m = -0.2;
        bad.push(c);
        let mut c = base.clone();
        c.props[0].immersion = 1.5;
        bad.push(c);
        let mut c = base.clone();
        c.props[0].x_offset_m = f32::NAN;
        bad.push(c);
        let mut c = base.clone();
        c.width = 65_536;
        c.height = 65_536;
        bad.push(c);
        let gpu = WakeGpu::new().ok();
        for config in bad {
            let err = match cpu_frame(&config, 0) {
                Ok(_) => panic!("invalid config was accepted"),
                Err(err) => err,
            };
            assert!(!err.to_string().is_empty());
            if let Some(gpu) = &gpu {
                assert!(gpu.frame(&config, 0).is_err());
            }
        }
    }

    #[test]
    fn dimensions_above_the_old_cap_evaluate() {
        let config = base_config(4097, 8);
        validate_config(&config).unwrap();
        let frame = cpu_frame(&config, 0).unwrap();
        assert_eq!(frame.coverage.len(), 4097 * 8);
        let mut many = base_config(16, 16);
        many.props = (0..65)
            .map(|i| Prop {
                x_offset_m: (i as f32 - 32.0) * 0.01,
                ..Prop::default()
            })
            .collect();
        validate_config(&many).unwrap();
        let frame = cpu_frame(&many, 0).unwrap();
        assert_eq!(frame.coverage.len(), 256);
    }

    #[test]
    fn fields_are_finite_bounded_and_normals_unit_length() {
        let config = base_config(256, 192);
        let frame = cpu_frame(&config, 1_234_567_890).unwrap();
        let n = (config.width * config.height) as usize;
        assert_eq!(frame.coverage.len(), n);
        assert_eq!(frame.bubble_opacity.len(), n);
        assert_eq!(frame.spray.len(), n);
        assert_eq!(frame.height.len(), n);
        assert_eq!(frame.normal.len(), n * 3);
        for v in frame
            .coverage
            .iter()
            .chain(&frame.bubble_opacity)
            .chain(&frame.spray)
            .chain(&frame.height)
            .chain(&frame.normal)
        {
            assert!(v.is_finite(), "non-finite field value {v}");
        }
        for i in 0..n {
            assert!((0.0..=1.0).contains(&frame.coverage[i]));
            assert!((0.0..=1.0).contains(&frame.bubble_opacity[i]));
            assert!((0.0..=1.0).contains(&frame.spray[i]));
            let nx = frame.normal[3 * i];
            let ny = frame.normal[3 * i + 1];
            let nz = frame.normal[3 * i + 2];
            let len = (nx * nx + ny * ny + nz * nz).sqrt();
            assert!((len - 1.0).abs() < 1e-4, "normal not unit: {len}");
            assert!(nz > 0.0);
        }
        assert!(max_abs(&frame.height) > 0.005);
    }

    #[test]
    fn pure_seek_repeat_and_time_variation() {
        let config = base_config(256, 192);
        let t = 3_210_987_654_u64;
        let a = cpu_frame(&config, t).unwrap();
        let b = cpu_frame(&config, t).unwrap();
        assert_eq!(a.coverage, b.coverage);
        assert_eq!(a.bubble_opacity, b.bubble_opacity);
        assert_eq!(a.spray, b.spray);
        assert_eq!(a.height, b.height);
        assert_eq!(a.normal, b.normal);
        let repeat = cpu_frame(&config, t + PERIOD_NS).unwrap();
        assert_eq!(a.coverage, repeat.coverage);
        assert_eq!(a.bubble_opacity, repeat.bubble_opacity);
        assert_eq!(a.spray, repeat.spray);
        assert_eq!(a.height, repeat.height);
        assert_eq!(a.normal, repeat.normal);
        let huge = cpu_frame(&config, u64::MAX).unwrap();
        let huge_repeat = cpu_frame(&config, u64::MAX % PERIOD_NS).unwrap();
        assert_eq!(huge.spray, huge_repeat.spray);
        let later = cpu_frame(&config, t + 500_000_000).unwrap();
        let spray_diff = a
            .spray
            .iter()
            .zip(&later.spray)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0_f32, f32::max);
        let cover_diff = a
            .coverage
            .iter()
            .zip(&later.coverage)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0_f32, f32::max);
        assert!(spray_diff > 0.02, "spray did not animate: {spray_diff}");
        assert!(cover_diff > 0.01, "coverage did not animate: {cover_diff}");
    }

    #[test]
    fn kelvin_wavelength_wedge_and_speed_scaling() {
        let mut config = WakeConfig {
            width: 640,
            height: 560,
            v_boat_m_s: 2.5,
            beam_m: 2.4,
            length_m: 6.5,
            meters_per_px: 0.05,
            transom_px: [320.0, 24.0],
            props: vec![],
        };
        let frame = cpu_frame(&config, 0).unwrap();
        let mpp = config.meters_per_px;
        let ty = config.transom_px[1];
        // Zero crossings along the centreline give half a transverse wavelength.
        let col = config.width / 2;
        let mut crossings = Vec::new();
        let mut prev = 0.0_f32;
        for row in ((ty + 2.0 / mpp) as u32)..(config.height - 8) {
            let h = frame.height[index(&config, col, row)];
            if row > (ty + 2.0 / mpp) as u32 && prev * h < 0.0 {
                let y_m = (row as f32 + 0.5 - ty) * mpp;
                crossings.push(y_m);
            }
            prev = h;
        }
        assert!(
            crossings.len() >= 8,
            "too few wave crossings: {crossings:?}"
        );
        let spacing: f32 =
            crossings.windows(2).map(|w| w[1] - w[0]).sum::<f32>() / (crossings.len() - 1) as f32;
        let measured = spacing * 2.0;
        let expected = 2.0 * std::f32::consts::PI * config.v_boat_m_s.powi(2) / 9.81;
        assert!(
            (measured - expected).abs() / expected < 0.12,
            "measured transverse wavelength {measured} m, expected {expected} m"
        );
        // Energy is confined inside the Kelvin wedge and vanishes outside it.
        let row_inside = ((ty + 20.0 / mpp) as u32).min(config.height - 1);
        let mut inside_peak = 0.0_f32;
        let mut outer_peak = 0.0_f32;
        let mut edge_ratio = 0.0_f32;
        let y = (row_inside as f32 + 0.5 - ty) * mpp;
        for x in 0..config.width {
            let xm = (x as f32 + 0.5 - config.transom_px[0]) * mpp;
            let h = frame.height[index(&config, x, row_inside)].abs();
            if xm.abs() <= 0.33 * y {
                inside_peak = inside_peak.max(h);
            } else if xm.abs() >= 0.37 * y {
                outer_peak = outer_peak.max(h);
            }
            if h > 1e-7 {
                edge_ratio = edge_ratio.max(xm.abs() / y);
            }
        }
        assert!(
            inside_peak > 0.01,
            "no Kelvin waves inside wedge: {inside_peak}"
        );
        assert_eq!(
            outer_peak, 0.0,
            "energy leaked outside the wedge: {outer_peak}"
        );
        assert!(
            (0.25..=0.36).contains(&edge_ratio),
            "wedge half-angle tangent {edge_ratio} not near 1/(2 sqrt 2)"
        );
        // Higher speed raises wave amplitude.
        config.v_boat_m_s = 6.0;
        let fast = cpu_frame(&config, 0).unwrap();
        let rms = |f: &[f32]| {
            let mut sum = 0.0_f32;
            let mut count = 0usize;
            for row in (config.transom_px[1] as u32 + 4)..config.height {
                for x in 0..config.width {
                    let h = f[index(&config, x, row)];
                    sum += h * h;
                    count += 1;
                }
            }
            (sum / count as f32).sqrt()
        };
        assert!(rms(&fast.height) > rms(&frame.height) * 1.4);
    }

    #[test]
    fn surfactant_webs_drain_with_clear_centres_and_center_window() {
        let config = base_config(320, 256);
        let frame = cpu_frame(&config, 2_000_000_000).unwrap();
        let max_cov = frame.coverage.iter().fold(0.0_f32, |m, v| m.max(*v));
        assert!(max_cov > 0.2, "surfactant coverage too weak: {max_cov}");
        let tx = config.transom_px[0];
        let ty = config.transom_px[1];
        // The centre window between the outboards is clear.
        let mut centre_sum = 0.0_f32;
        let mut centre_count = 0usize;
        let mut flank_sum = 0.0_f32;
        let mut flank_count = 0usize;
        let y_start = (ty + 0.35 / config.meters_per_px) as u32;
        let y_end = (ty + 4.0 / config.meters_per_px).min((config.height - 1) as f32) as u32;
        for row in y_start..=y_end {
            for col in 0..config.width {
                let x = (col as f32 + 0.5 - tx) * config.meters_per_px;
                if x.abs() < 0.12 * config.beam_m {
                    centre_sum += frame.coverage[index(&config, col, row)];
                    centre_count += 1;
                } else if x.abs() > 0.25 * config.beam_m && x.abs() < 0.7 * config.beam_m {
                    flank_sum += frame.coverage[index(&config, col, row)];
                    flank_count += 1;
                }
            }
        }
        let centre_mean = centre_sum / centre_count as f32;
        let flank_mean = flank_sum / flank_count as f32;
        assert!(centre_mean < 0.02, "centre window not clear: {centre_mean}");
        assert!(
            flank_mean > centre_mean + 0.03,
            "flanks should carry surfactant webs: centre {centre_mean}, flank {flank_mean}"
        );
        // Cell centres of the draining web are clear while strands are strong.
        let mut low = 0usize;
        let mut high = 0usize;
        for row in y_start..=y_end {
            for col in 0..config.width {
                let c = frame.coverage[index(&config, col, row)];
                if c < 0.01 {
                    low += 1;
                } else if c > 0.15 {
                    high += 1;
                }
            }
        }
        assert!(low > 0 && high > 0, "web lacks clear windows or strands");
        let later = cpu_frame(&config, 2_000_000_000 + PERIOD_NS / 4).unwrap();
        let drain_diff = frame
            .coverage
            .iter()
            .zip(&later.coverage)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            drain_diff > 0.03,
            "surfactant web did not drain: {drain_diff}"
        );
    }

    #[test]
    fn bubbles_persist_under_foam_and_spray_and_are_depth_stratified() {
        let config = base_config(384, 300);
        let frame = cpu_frame(&config, 1_300_000_000).unwrap();
        let n = (config.width * config.height) as usize;
        let mut under_foam = 0usize;
        let mut under_spray = 0usize;
        for i in 0..n {
            if frame.coverage[i] > 0.18 && frame.bubble_opacity[i] > 0.05 {
                under_foam += 1;
            }
            if frame.spray[i] > 0.15 && frame.bubble_opacity[i] > 0.03 {
                under_spray += 1;
            }
        }
        assert!(under_foam > 20, "bubbles hidden under foam: {under_foam}");
        assert!(
            under_spray > 20,
            "bubbles hidden under spray: {under_spray}"
        );
        // Deep bubbles outlast breaking spray far downstream in the wake.
        let ty = config.transom_px[1];
        let far_start = (ty + 1.4 * config.length_m / config.meters_per_px) as u32;
        let mut far_bubble = 0.0_f32;
        let mut far_spray = 0.0_f32;
        let mut far_count = 0usize;
        for row in far_start..(config.height - 4) {
            for col in 0..config.width {
                let i = index(&config, col, row);
                let x = (col as f32 + 0.5 - config.transom_px[0]) * config.meters_per_px;
                if x.abs() < 0.35 * config.beam_m {
                    far_bubble += frame.bubble_opacity[i];
                    far_spray += frame.spray[i];
                    far_count += 1;
                }
            }
        }
        assert!(far_count > 0);
        let far_bubble = far_bubble / far_count as f32;
        let far_spray = far_spray / far_count as f32;
        assert!(
            far_bubble > far_spray && far_bubble > 0.005,
            "deep bubbles did not persist behind spray: bubble {far_bubble}, spray {far_spray}"
        );
        // Near-field bubble opacity peaks around the prop wash rather than the
        // clear centre window.
        let row = (ty + 1.0 / config.meters_per_px) as u32;
        let prop_col =
            (config.transom_px[0] + config.props[1].x_offset_m / config.meters_per_px) as u32;
        let centre_col = config.width / 2;
        let prop_b = frame.bubble_opacity[index(&config, prop_col, row)];
        let centre_b = frame.bubble_opacity[index(&config, centre_col, row)];
        assert!(
            prop_b > centre_b,
            "prop lane bubbles {prop_b} should exceed centre {centre_b}"
        );
    }

    #[test]
    fn twin_props_immersion_and_normal_derivation_are_physical() {
        let mut config = base_config(320, 256);
        let frame = cpu_frame(&config, 700_000_000).unwrap();
        let ty = config.transom_px[1];
        let row = (ty + 0.75 / config.meters_per_px) as u32;
        let prop_col =
            (config.transom_px[0] + config.props[1].x_offset_m / config.meters_per_px) as u32;
        let centre_col = config.width / 2;
        let prop_s = frame.spray[index(&config, prop_col, row)];
        let centre_s = frame.spray[index(&config, centre_col, row)];
        assert!(
            prop_s > centre_s + 0.02,
            "twin outboard spray not localised: prop {prop_s}, centre {centre_s}"
        );
        // Raising the props (zero immersion) removes prop spray and bubbles.
        let mut dry = config.clone();
        for prop in &mut dry.props {
            prop.immersion = 0.0;
        }
        let dry_frame = cpu_frame(&dry, 700_000_000).unwrap();
        let wet_sum: f32 = frame.bubble_opacity.iter().sum();
        let dry_sum: f32 = dry_frame.bubble_opacity.iter().sum();
        assert!(
            wet_sum > dry_sum + 1.0,
            "immersion did not add prop bubbles: wet {wet_sum}, dry {dry_sum}"
        );
        // Normals are the outward normal of the height field.
        let mut checked = 0usize;
        for r in 4..(config.height - 4) {
            for c in 4..(config.width - 4) {
                let i = index(&config, c, r);
                let dhdx = (frame.height[index(&config, c + 1, r)]
                    - frame.height[index(&config, c - 1, r)])
                    / (2.0 * config.meters_per_px);
                let dhdy = (frame.height[index(&config, c, r + 1)]
                    - frame.height[index(&config, c, r - 1)])
                    / (2.0 * config.meters_per_px);
                if dhdx.abs() + dhdy.abs() < 0.01 {
                    continue;
                }
                let inv = 1.0 / (dhdx * dhdx + dhdy * dhdy + 1.0).sqrt();
                let nx = -dhdx * inv;
                let ny = -dhdy * inv;
                assert!((frame.normal[3 * i] - nx).abs() < 2e-4);
                assert!((frame.normal[3 * i + 1] - ny).abs() < 2e-4);
                checked += 1;
                if checked >= 64 {
                    break;
                }
            }
            if checked >= 64 {
                break;
            }
        }
        assert!(checked > 0, "no sloped normals found");
        // Calm water has no wake energy.
        config.v_boat_m_s = 0.0;
        let calm = cpu_frame(&config, 700_000_000).unwrap();
        assert_eq!(max_abs(&calm.height), 0.0);
        assert_eq!(calm.spray.iter().copied().fold(0.0_f32, f32::max), 0.0);
        assert_eq!(calm.coverage.iter().copied().fold(0.0_f32, f32::max), 0.0);
    }

    #[test]
    fn gpu_cpu_parity() {
        let gpu = match WakeGpu::new() {
            Ok(gpu) => gpu,
            Err(error) => {
                eprintln!("skipping GPU parity test: {error}");
                return;
            }
        };
        let config = base_config(192, 144);
        for t_ns in [0_u64, 1_300_000_000, 6_750_000_000, 12_500_000_000] {
            let cpu = cpu_frame(&config, t_ns).unwrap();
            let gpu_frame = gpu.frame(&config, t_ns).unwrap();
            let max_diff = |a: &[f32], b: &[f32]| {
                a.iter()
                    .zip(b)
                    .map(|(x, y)| (x - y).abs())
                    .fold(0.0_f32, f32::max)
            };
            assert!(
                max_diff(&cpu.coverage, &gpu_frame.coverage) < 2e-4,
                "coverage parity at {t_ns}: {}",
                max_diff(&cpu.coverage, &gpu_frame.coverage)
            );
            assert!(
                max_diff(&cpu.bubble_opacity, &gpu_frame.bubble_opacity) < 2e-4,
                "bubble parity at {t_ns}: {}",
                max_diff(&cpu.bubble_opacity, &gpu_frame.bubble_opacity)
            );
            assert!(
                max_diff(&cpu.spray, &gpu_frame.spray) < 2e-4,
                "spray parity at {t_ns}: {}",
                max_diff(&cpu.spray, &gpu_frame.spray)
            );
            assert!(
                max_diff(&cpu.height, &gpu_frame.height) < 2e-4,
                "height parity at {t_ns}: {}",
                max_diff(&cpu.height, &gpu_frame.height)
            );
            assert!(
                max_diff(&cpu.normal, &gpu_frame.normal) < 2e-4,
                "normal parity at {t_ns}: {}",
                max_diff(&cpu.normal, &gpu_frame.normal)
            );
        }
        // Single-prop and zero-prop configs also match.
        let mut single = config.clone();
        single.props.truncate(1);
        single.props[0].x_offset_m = 0.0;
        let cpu = cpu_frame(&single, 2_000_000_000).unwrap();
        let gpu_frame = gpu.frame(&single, 2_000_000_000).unwrap();
        for (a, b) in cpu.height.iter().zip(&gpu_frame.height) {
            assert!((a - b).abs() < 2e-4);
        }
        let mut empty = config.clone();
        empty.props.clear();
        let cpu = cpu_frame(&empty, 2_000_000_000).unwrap();
        let gpu_frame = gpu.frame(&empty, 2_000_000_000).unwrap();
        for (a, b) in cpu.coverage.iter().zip(&gpu_frame.coverage) {
            assert!((a - b).abs() < 2e-4);
        }
    }
}
