//! First thickness mode of a bonded incompressible layer. A material cell
//! deforms by F = [s 0 u; 0 s v; 0 0 l], s = l^(-1/2). Thus det F = 1 and
//! the Neo-Hookean energy density is G/2 (u² + v² + l² + 2/l - 3).
//! Extra in-plane restraint is orthotropic; a tension-only fibre family
//! recruits in negative y. All coordinates are in the moving anchor frame.
//! Unlike the general tet solver this reduction can replay each cell's
//! entire load history in one invocation, with no inter-cell barriers.
use crate::Result;
use ba_fluid_gpu::gpu_context::{GpuContext, gpu_available};
use bytemuck::{Pod, Zeroable};
use std::sync::{Arc, Mutex, OnceLock, PoisonError};
use std::time::Duration;
use wgpu::BufferUsages as Usage;

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct Layer {
    /// Effective shear length in m, shear modulus Pa, density kg/m³, damping ratio.
    pub material: [f32; 4],
    /// Additional x/y linear modulus, symmetric cubic envelope modulus and
    /// negative-y cubic fibre modulus, all as multiples of shear modulus.
    pub envelope: [f32; 4],
    /// Acceleration in the modelled pose (m/s²), parallel support / tangent stiffness.
    pub reference: [f32; 4],
    /// Support's target offset (m) from that pose, and maximum outward
    /// displacement (m) at contact; use f32::MAX for free space.
    pub support: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct Response {
    /// Translation of outer face (m), in-plane stretch relative to measured pose.
    pub motion: [f32; 4],
    /// Add xyz to recover unloaded point (m); w is unloaded in-plane stretch.
    pub unload: [f32; 4],
    /// Relative velocity (m/s); w = current normal stretch relative to unloaded.
    pub velocity: [f32; 4],
}

/// Backend mode values shared with the FFI raw entry points.
/// 0 prefers the GPU and falls back to the CPU; 1 forces the CPU;
/// 2 requires the GPU and never falls back.
pub const BA_SOFT_AUTO: u32 = 0;
pub const BA_SOFT_FORCE_CPU: u32 = 1;
pub const BA_SOFT_REQUIRE_GPU: u32 = 2;

// Smallest binary32 normal stretch strictly above the compression pole at -1.
// A physical layer cannot have negative thickness, so contact limits are
// clamped here to keep an extreme load from driving through the singularity.
const MIN_STRAIN: f32 = -1.0 + f32::EPSILON * 0.5;

// Guarded Newton/bisection is strictly bounded so a shader or worker can never
// spin on degenerate coefficients or an extreme impulse.
const MAX_ROOT_ITERS: usize = 64;

// Solve the monotone scalar constitutive law in strain coordinates, including
// Newmark's effective stiffness. The safeguarded Newton iteration is bounded
// and falls back to bisection inside the monotone bracket, so it always
// terminates with a finite value. The linear term alone brackets the root;
// compression has a pole at -1. Specialized on `NORMAL` at compile time while
// preserving exact IEEE-754 operation order in the normal operating regime.
#[inline]
fn root_done<const NORMAL: bool>(x: f32) -> f32 {
    if NORMAL && x <= -1. {
        MIN_STRAIN
    } else {
        x
    }
}

#[inline]
fn root<const NORMAL: bool>(rhs: f32, linear: f32, shear: f32, cubic: f32) -> f32 {
    if rhs == 0. {
        return 0.;
    }
    let bound = rhs / linear;
    if !bound.is_finite() {
        if NORMAL && bound == f32::NEG_INFINITY {
            return MIN_STRAIN;
        }
        return bound;
    }
    if !NORMAL && cubic == 0. {
        return bound;
    }
    let mut lo = bound.min(0.);
    if NORMAL {
        lo = lo.max(-1.);
    }
    let mut hi = bound.max(0.);
    let mut x = rhs / (linear + if NORMAL { 2. * shear } else { 0. });
    if !(x > lo && x < hi) {
        x = lo + (hi - lo) * 0.5;
        if !(x > lo && x < hi) {
            return root_done::<NORMAL>(x);
        }
    }
    for _ in 0..MAX_ROOT_ITERS {
        let l = 1. + x;
        // l - 1/l² = x + x(l+1)/l², avoids cancellation near zero.
        let n = if NORMAL { shear / (l * l) } else { 0. };
        let k = cubic * x * x;
        let error = (linear + k + if NORMAL { n * (l + 1.) } else { 0. }) * x - rhs;
        if !error.is_finite() {
            let mid = lo + (hi - lo) * 0.5;
            if !(mid > lo && mid < hi) {
                return root_done::<NORMAL>(x);
            }
            x = mid;
            continue;
        }
        if error.abs() <= 2. * f32::EPSILON * rhs.abs() {
            return root_done::<NORMAL>(x);
        }
        if error < 0. {
            lo = x;
        } else {
            hi = x;
        }
        let derivative = linear + 3. * k + if NORMAL { 2. * n / l } else { 0. };
        let next = x - error / derivative;
        x = if next > lo && next < hi {
            next
        } else {
            lo + (hi - lo) * 0.5
        };
        if !(x > lo && x < hi) {
            return root_done::<NORMAL>(x);
        }
    }
    let mid = lo + (hi - lo) * 0.5;
    root_done::<NORMAL>(if mid > lo && mid < hi && mid.is_finite() {
        mid
    } else if x.is_finite() {
        x
    } else {
        lo
    })
}

#[inline]
fn solve_axis<const AXIS: usize, const NORMAL: bool>(
    p: &Layer,
    h: f32,
    g: f32,
    zeta: f32,
    loads: &[[f32; 4]],
    out: &mut Response,
) {
    let linear = if NORMAL {
        g
    } else {
        g * (1. + p.envelope[AXIS])
    };
    let tangent = if NORMAL { 3. * g } else { linear };
    let cub_sym = g * p.envelope[2];
    let cub_neg = g * (p.envelope[2] + p.envelope[3]);
    let cubic = |rhs: f32| {
        if AXIS == 1 && rhs < 0. {
            cub_neg
        } else {
            cub_sym
        }
    };
    let ref_load = p.reference[AXIS] / h;
    let measured = root::<NORMAL>(ref_load, linear, g, cubic(ref_load));
    let support = tangent * p.reference[3];
    let bias = support * (measured + p.support[AXIS] / h);
    let damping = 2. * zeta * (tangent + support).sqrt();
    let eff = linear + support;
    let limit = if NORMAL {
        // A contact limit may only stop outward motion; never let it push the
        // normal strain through the incompressibility pole at -1.
        (measured + p.support[3] / h).max(MIN_STRAIN)
    } else {
        f32::INFINITY
    };
    let first = loads[0][AXIS];
    let (mut strain, mut speed, mut acceleration) = (0., 0., 0.);
    let mut settled = true;
    for load in loads {
        settled &= load[AXIS] == first;
        if settled && load[3] > 0. {
            continue;
        }
        let dt = load[3];
        // First sample is settled. Thereafter average acceleration
        // (Newmark beta=1/4, gamma=1/2); dt belongs to the load, not display fps.
        let predicted_normal = strain + dt * (speed + 0.25 * dt * acceleration);
        let v_normal = speed + 0.5 * dt * acceleration;
        // Far outside the physical operating regime the nonlinear stiffness
        // can make the explicit-frequency range of average acceleration
        // unstable at a coarse dt. Fall back to L-stable backward Euler only
        // when the local tangent exceeds the small-strain tangent by a wide
        // margin (or the strain leaves its finite physical envelope); normal
        // and published loads keep the exact bitwise average-acceleration path.
        let stiffness = |x: f32| {
            if !x.is_finite() || x.abs() > 8. || (NORMAL && 1. + x <= 0.05) {
                return f32::INFINITY;
            }
            let l = 1. + x;
            let k = 3. * cubic(x) * x * x;
            let n = if NORMAL { 2. * g / (l * l * l) } else { 0. };
            let small = eff + if NORMAL { 2. * g } else { 0. };
            (eff + k + n) / small
        };
        let stiff_strain = stiffness(strain);
        let stiff_pred = stiffness(predicted_normal);
        let use_be = dt > 0.
            && (stiff_strain > 4096.
                || stiff_pred > 4096.
                || ((predicted_normal - strain).abs() > 1.
                    && (stiff_strain > 16. || stiff_pred > 16.)));
        let rate = if dt > 0. {
            if use_be { 1. / dt } else { 2. / dt }
        } else {
            0.
        };
        let predicted = if use_be {
            strain + dt * speed
        } else {
            predicted_normal
        };
        let v = if use_be { speed } else { v_normal };
        let k = rate * (rate + damping);
        let rhs = load[AXIS] / h + bias + k * predicted - damping * v;
        let mut next = root::<NORMAL>(rhs, eff + k, g, cubic(rhs));
        if NORMAL {
            next = next.min(limit);
        }
        acceleration = rate * rate * (next - predicted);
        speed = v + rate * (next - predicted);
        if NORMAL && next >= limit && speed > 0. {
            speed = 0.;
            acceleration = 0.;
        }
        strain = next;
    }
    out.motion[AXIS] = h * (strain - measured);
    out.unload[AXIS] = -h * measured;
    out.velocity[AXIS] = h * speed;
    if NORMAL {
        out.motion[3] = ((1. + measured) / (1. + strain)).sqrt();
        out.unload[3] = (1. + measured).sqrt();
        out.velocity[3] = 1. + strain;
    }
}

fn cpu(p: Layer, loads: &[[f32; 4]]) -> Response {
    let [h, mu, rho, zeta] = p.material;
    let g = mu / (rho * h * h);
    let mut out = Response::zeroed();
    solve_axis::<0, false>(&p, h, g, zeta, loads, &mut out);
    solve_axis::<1, false>(&p, h, g, zeta, loads, &mut out);
    solve_axis::<2, true>(&p, h, g, zeta, loads, &mut out);
    out
}

#[inline]
fn valid_cell(c: &Layer, row: &[[f32; 4]]) -> bool {
    let [h, mu, rho, zeta] = c.material;
    if !(h.is_finite()
        && mu.is_finite()
        && rho.is_finite()
        && zeta.is_finite()
        && h > 0.
        && mu > 0.
        && rho > 0.
        && zeta >= 0.)
    {
        return false;
    }
    let g = mu / (rho * h * h);
    if !(g.is_finite() && g > 0.) {
        return false;
    }
    if !(c.envelope[0].is_finite()
        && c.envelope[1].is_finite()
        && c.envelope[2].is_finite()
        && c.envelope[3].is_finite()
        && c.envelope[0] >= 0.
        && c.envelope[1] >= 0.
        && c.envelope[2] >= 0.
        && c.envelope[3] >= 0.
        && c.reference[0].is_finite()
        && c.reference[1].is_finite()
        && c.reference[2].is_finite()
        && c.reference[3].is_finite()
        && c.reference[3] >= 0.
        && c.support[0].is_finite()
        && c.support[1].is_finite()
        && c.support[2].is_finite()
        && c.support[3].is_finite())
    {
        return false;
    }
    let first = row[0];
    if !(first[0].is_finite() && first[1].is_finite() && first[2].is_finite() && first[3] == 0.) {
        return false;
    }
    for v in &row[1..] {
        if !(v[0].is_finite() && v[1].is_finite() && v[2].is_finite() && v[3].is_finite() && v[3] > 0.) {
            return false;
        }
    }
    true
}

#[inline]
fn valid_response(r: &Response) -> bool {
    r.velocity[3] > 0.
        && r.unload[3] > 0.
        && r.motion.iter().all(|v| v.is_finite())
        && r.unload.iter().all(|v| v.is_finite())
        && r.velocity.iter().all(|v| v.is_finite())
}

fn worker_count(cells: usize, total_samples: usize, min_samples: usize) -> usize {
    if cells < 64 || total_samples < min_samples {
        return 1;
    }
    let hw = std::thread::available_parallelism().map_or(1, usize::from);
    hw.min(cells.div_ceil(32)).max(1)
}

fn validate_all(cells: &[Layer], loads: &[[f32; 4]], stride: usize) -> bool {
    let threads = worker_count(cells.len(), loads.len(), 262_144);
    if threads == 1 {
        return cells
            .iter()
            .zip(loads.chunks_exact(stride))
            .all(|(c, row)| valid_cell(c, row));
    }
    let chunk = cells.len().div_ceil(threads);
    std::thread::scope(|scope| {
        let handles: Vec<_> = cells
            .chunks(chunk)
            .zip(loads.chunks(chunk * stride))
            .map(|(cs, ls)| {
                scope.spawn(move || {
                    cs.iter()
                        .zip(ls.chunks_exact(stride))
                        .all(|(c, row)| valid_cell(c, row))
                })
            })
            .collect();
        handles.into_iter().all(|h| h.join().unwrap_or(false))
    })
}

/// Typed failure for [`solve_checked`], distinguishing caller input errors from
/// GPU or runtime failures so FFI callers can report accurate status codes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum LayerError {
    /// Empty or non-rectangular history, invalid material/load values, or a
    /// load that collapses the layer outside numeric range.
    InvalidInput(&'static str),
    /// GPU device acquisition, allocation/OOM, read-back, or worker failure.
    Runtime(String),
}

impl std::fmt::Display for LayerError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::InvalidInput(msg) => f.write_str(msg),
            Self::Runtime(msg) => f.write_str(msg),
        }
    }
}

impl std::error::Error for LayerError {}

fn solve_cpu(
    cells: &[Layer],
    loads: &[[f32; 4]],
    stride: usize,
) -> std::result::Result<Vec<Response>, LayerError> {
    let threads = worker_count(cells.len(), loads.len(), 16_384);
    if threads == 1 {
        let mut out = Vec::with_capacity(cells.len());
        for (&c, row) in cells.iter().zip(loads.chunks_exact(stride)) {
            if !valid_cell(&c, row) {
                return Err(LayerError::InvalidInput(
                    "invalid layer material or load history",
                ));
            }
            let r = cpu(c, row);
            if !valid_response(&r) {
                return Err(LayerError::InvalidInput(
                    "layer collapsed or load outside numeric range",
                ));
            }
            out.push(r);
        }
        return Ok(out);
    }
    let mut out = vec![Response::zeroed(); cells.len()];
    let chunk = cells.len().div_ceil(threads);
    let results: Vec<std::result::Result<(), LayerError>> = std::thread::scope(|scope| {
        let handles: Vec<_> = cells
            .chunks(chunk)
            .zip(loads.chunks(chunk * stride))
            .zip(out.chunks_mut(chunk))
            .map(|((cs, ls), dst)| {
                scope.spawn(move || {
                    for ((&c, row), slot) in cs.iter().zip(ls.chunks_exact(stride)).zip(dst) {
                        if !valid_cell(&c, row) {
                            return Err(LayerError::InvalidInput(
                                "invalid layer material or load history",
                            ));
                        }
                        let r = cpu(c, row);
                        if !valid_response(&r) {
                            return Err(LayerError::InvalidInput(
                                "layer collapsed or load outside numeric range",
                            ));
                        }
                        *slot = r;
                    }
                    Ok(())
                })
            })
            .collect();
        handles
            .into_iter()
            .map(|h| {
                h.join()
                    .unwrap_or_else(|_| Err(LayerError::Runtime("layer worker panicked".into())))
            })
            .collect()
    });
    for res in results {
        res?;
    }
    Ok(out)
}

/// Each cell receives the same number of local specific force samples
/// (gravity minus carrier acceleration, xyz m/s², elapsed seconds w).
/// Cell-major. The first sample has zero dt. No scene or previous call needed.
pub fn solve(cells: &[Layer], loads: &[[f32; 4]], force_cpu: bool) -> Result<Vec<Response>> {
    solve_checked(cells, loads, force_cpu).map_err(|e| e.to_string())
}

/// Like [`solve`], returning a typed [`LayerError`] separating invalid inputs
/// from GPU/runtime failures. In auto mode (`!force_cpu`), GPU acquisition,
/// allocation/OOM, adapter-limit, and read-back errors fall back to CPU after
/// inputs have been validated.
pub fn solve_checked(
    cells: &[Layer],
    loads: &[[f32; 4]],
    force_cpu: bool,
) -> std::result::Result<Vec<Response>, LayerError> {
    solve_checked_mode(
        cells,
        loads,
        if force_cpu {
            BA_SOFT_FORCE_CPU
        } else {
            BA_SOFT_AUTO
        },
    )
}

/// Like [`solve_checked`] with an explicit backend mode:
/// [`BA_SOFT_AUTO`] prefers the GPU and falls back on failure,
/// [`BA_SOFT_FORCE_CPU`] skips the GPU entirely, and
/// [`BA_SOFT_REQUIRE_GPU`] never falls back — an unavailable GPU or any GPU
/// error is returned as [`LayerError::Runtime`].
pub fn solve_checked_mode(
    cells: &[Layer],
    loads: &[[f32; 4]],
    mode: u32,
) -> std::result::Result<Vec<Response>, LayerError> {
    solve_with_mode(cells, loads, mode, gpu_available, gpu)
}

#[cfg(test)]
fn solve_with_gpu(
    cells: &[Layer],
    loads: &[[f32; 4]],
    force_cpu: bool,
    has_gpu: impl FnOnce() -> bool,
    run_gpu: impl FnOnce(&[Layer], &[[f32; 4]], usize) -> Result<Vec<Response>>,
) -> std::result::Result<Vec<Response>, LayerError> {
    solve_with_mode(
        cells,
        loads,
        if force_cpu {
            BA_SOFT_FORCE_CPU
        } else {
            BA_SOFT_AUTO
        },
        has_gpu,
        run_gpu,
    )
}

fn solve_with_mode(
    cells: &[Layer],
    loads: &[[f32; 4]],
    mode: u32,
    has_gpu: impl FnOnce() -> bool,
    run_gpu: impl FnOnce(&[Layer], &[[f32; 4]], usize) -> Result<Vec<Response>>,
) -> std::result::Result<Vec<Response>, LayerError> {
    if cells.is_empty() || loads.is_empty() || !loads.len().is_multiple_of(cells.len()) {
        return Err(LayerError::InvalidInput(
            "expected a nonempty rectangular layer history",
        ));
    }
    let stride = loads.len() / cells.len();
    match mode {
        BA_SOFT_AUTO => {
            if !has_gpu() {
                return solve_cpu(cells, loads, stride);
            }
            if !validate_all(cells, loads, stride) {
                return Err(LayerError::InvalidInput(
                    "invalid layer material or load history",
                ));
            }
            let Ok(output) = run_gpu(cells, loads, stride) else {
                return solve_cpu(cells, loads, stride);
            };
            if !output.iter().all(valid_response) {
                return Err(LayerError::InvalidInput(
                    "layer collapsed or load outside numeric range",
                ));
            }
            Ok(output)
        }
        BA_SOFT_FORCE_CPU => solve_cpu(cells, loads, stride),
        BA_SOFT_REQUIRE_GPU => {
            if !validate_all(cells, loads, stride) {
                return Err(LayerError::InvalidInput(
                    "invalid layer material or load history",
                ));
            }
            if !has_gpu() {
                return Err(LayerError::Runtime(
                    "GPU layer backend required but unavailable".into(),
                ));
            }
            let output = run_gpu(cells, loads, stride)
                .map_err(|e| LayerError::Runtime(format!("GPU layer backend failed: {e}")))?;
            if !output.iter().all(valid_response) {
                return Err(LayerError::InvalidInput(
                    "layer collapsed or load outside numeric range",
                ));
            }
            Ok(output)
        }
        _ => Err(LayerError::InvalidInput("invalid layer backend mode")),
    }
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Meta {
    count: u32,
    stride: u32,
    width: u32,
    _pad: u32,
}

struct LayerPipe {
    ctx: Arc<GpuContext>,
    pipeline: wgpu::ComputePipeline,
    layout: wgpu::BindGroupLayout,
    scratch: Mutex<Option<LayerScratch>>,
}

struct LayerScratch {
    params: wgpu::Buffer,
    input: wgpu::Buffer,
    output: wgpu::Buffer,
    meta: wgpu::Buffer,
    staging: wgpu::Buffer,
    bind: wgpu::BindGroup,
}

impl LayerScratch {
    fn alloc_buf(device: &wgpu::Device, label: &str, size: u64, usage: Usage) -> wgpu::Buffer {
        device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size: size.max(16),
            usage,
            mapped_at_creation: false,
        })
    }

    fn make_bind(
        device: &wgpu::Device,
        layout: &wgpu::BindGroupLayout,
        params: &wgpu::Buffer,
        input: &wgpu::Buffer,
        output: &wgpu::Buffer,
        meta: &wgpu::Buffer,
    ) -> wgpu::BindGroup {
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("layer"),
            layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: params.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: input.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: output.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: meta.as_entire_binding(),
                },
            ],
        })
    }

    fn ensure(
        existing: Option<Self>,
        device: &wgpu::Device,
        layout: &wgpu::BindGroupLayout,
        params_bytes: u64,
        input_bytes: u64,
        output_bytes: u64,
        max_binding: u64,
    ) -> Self {
        let grow = |need: u64| need.checked_next_power_of_two().unwrap_or(need).min(max_binding);
        let Some(mut s) = existing else {
            let params = Self::alloc_buf(device, "layer params", grow(params_bytes), Usage::STORAGE | Usage::COPY_DST);
            let input = Self::alloc_buf(device, "layer loads", grow(input_bytes), Usage::STORAGE | Usage::COPY_DST);
            let output = Self::alloc_buf(device, "layer output", grow(output_bytes), Usage::STORAGE | Usage::COPY_SRC);
            let meta = Self::alloc_buf(device, "layer meta", size_of::<Meta>() as u64, Usage::UNIFORM | Usage::COPY_DST);
            let staging = Self::alloc_buf(device, "layer staging", grow(output_bytes), Usage::MAP_READ | Usage::COPY_DST);
            let bind = Self::make_bind(device, layout, &params, &input, &output, &meta);
            return Self { params, input, output, meta, staging, bind };
        };
        let mut rebind = false;
        if s.params.size() < params_bytes {
            s.params = Self::alloc_buf(device, "layer params", grow(params_bytes), Usage::STORAGE | Usage::COPY_DST);
            rebind = true;
        }
        if s.input.size() < input_bytes {
            s.input = Self::alloc_buf(device, "layer loads", grow(input_bytes), Usage::STORAGE | Usage::COPY_DST);
            rebind = true;
        }
        if s.output.size() < output_bytes {
            s.output = Self::alloc_buf(device, "layer output", grow(output_bytes), Usage::STORAGE | Usage::COPY_SRC);
            rebind = true;
        }
        if s.staging.size() < output_bytes {
            s.staging = Self::alloc_buf(device, "layer staging", grow(output_bytes), Usage::MAP_READ | Usage::COPY_DST);
        }
        if rebind {
            s.bind = Self::make_bind(device, layout, &s.params, &s.input, &s.output, &s.meta);
        }
        s
    }
}

fn layer_pipe() -> Result<&'static LayerPipe> {
    // acquire() shares a Weak context. Keep the owning context alongside
    // the cached pipeline: even a scene-free call must use the same device
    // for its bind groups and command encoder on subsequent frames.
    static PIPE: OnceLock<LayerPipe> = OnceLock::new();
    if let Some(pipe) = PIPE.get() {
        return Ok(pipe);
    }
    let ctx = GpuContext::acquire().map_err(|e| e.to_string())?;
    Ok(PIPE.get_or_init(|| {
        let module = ctx.create_shader("layer", include_str!("layer.wgsl"));
        let pipeline = ctx
            .device
            .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("layer"),
                layout: None,
                module: &module,
                entry_point: Some("solve"),
                compilation_options: Default::default(),
                cache: None,
            });
        let layout = pipeline.get_bind_group_layout(0);
        LayerPipe {
            ctx,
            pipeline,
            layout,
            scratch: Mutex::new(None),
        }
    }))
}

fn gpu(cells: &[Layer], loads: &[[f32; 4]], stride: usize) -> Result<Vec<Response>> {
    let pipe = layer_pipe()?;
    let device = &pipe.ctx.device;
    let queue = &pipe.ctx.queue;
    let limits = device.limits();
    let max_binding = limits
        .max_storage_buffer_binding_size
        .min(limits.max_buffer_size);
    let max_wg = limits.max_compute_workgroups_per_dimension as usize;
    let row_bytes = (stride as u64).saturating_mul(size_of::<[f32; 4]>() as u64);
    let stride_u32 = u32::try_from(stride).map_err(|_| "layer batch exceeds adapter limits")?;
    if max_wg == 0
        || row_bytes > max_binding
        || (size_of::<Layer>() as u64) > max_binding
        || (size_of::<Response>() as u64) > max_binding
    {
        return Err("layer batch exceeds adapter limits".into());
    }
    // Chunk along independent cells when a batch exceeds a single storage
    // binding or u32 load-index range; no artificial cell-count ceiling.
    let max_cells_by_buf = (max_binding / row_bytes)
        .min(max_binding / size_of::<Layer>() as u64)
        .min(max_binding / size_of::<Response>() as u64);
    let max_cells_by_idx = (u32::MAX as u64) / (stride as u64);
    let max_cells_by_wg = (max_wg as u64).saturating_mul(max_wg as u64).saturating_mul(64);
    let chunk_cells = max_cells_by_buf
        .min(max_cells_by_idx)
        .min(max_cells_by_wg)
        .min(cells.len() as u64) as usize;
    if chunk_cells == 0 {
        return Err("layer batch exceeds adapter limits".into());
    }

    // Take ownership of the cached buffers while mapping so concurrent callers
    // never block each other and a failed map never leaves a buffer mapped.
    let mut scratch = pipe
        .scratch
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .take();
    let mut result = vec![Response::zeroed(); cells.len()];
    for ((cs, ls), dst) in cells
        .chunks(chunk_cells)
        .zip(loads.chunks(chunk_cells * stride))
        .zip(result.chunks_mut(chunk_cells))
    {
        let params_bytes = size_of_val(cs) as u64;
        let input_bytes = size_of_val(ls) as u64;
        let output_bytes = size_of_val(dst) as u64;
        let oom_scope = device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
        let s = LayerScratch::ensure(
            scratch.take(),
            device,
            &pipe.layout,
            params_bytes,
            input_bytes,
            output_bytes,
            max_binding,
        );
        if let Some(err) = pop_error_scope_now(device, oom_scope) {
            return Err(format!("layer GPU out of memory: {err}"));
        }
        let groups = cs.len().div_ceil(64);
        let gx = groups.min(max_wg);
        let gy = groups.div_ceil(gx);
        let meta = Meta {
            count: cs.len() as u32,
            stride: stride_u32,
            width: (gx * 64) as u32,
            _pad: 0,
        };
        queue.write_buffer(&s.params, 0, bytemuck::cast_slice(cs));
        queue.write_buffer(&s.input, 0, bytemuck::cast_slice(ls));
        queue.write_buffer(&s.meta, 0, bytemuck::bytes_of(&meta));
        let mut encoder = device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            pass.set_pipeline(&pipe.pipeline);
            pass.set_bind_group(0, &s.bind, &[]);
            pass.dispatch_workgroups(gx as u32, gy as u32, 1);
        }
        encoder.copy_buffer_to_buffer(&s.output, 0, &s.staging, 0, output_bytes);
        let submission = queue.submit([encoder.finish()]);

        let slice = s.staging.slice(..output_bytes);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        match device.poll(wgpu::PollType::Wait {
            submission_index: Some(submission),
            timeout: Some(Duration::from_secs(30)),
        }) {
            Ok(status) if status.wait_finished() => {}
            Ok(status) => return Err(format!("layer GPU read-back did not finish ({status:?})")),
            Err(e) => return Err(format!("layer GPU read-back failed: {e}")),
        }
        rx.recv()
            .map_err(|_| "layer GPU read-back callback dropped".to_owned())?
            .map_err(|e| format!("layer GPU read-back map failed: {e}"))?;
        {
            let view = slice
                .get_mapped_range()
                .map_err(|e| format!("layer GPU read-back view failed: {e}"))?;
            bytemuck::cast_slice_mut(dst).copy_from_slice(&view);
        }
        s.staging.unmap();
        scratch = Some(s);
    }
    if let Some(s) = scratch {
        let mut slot = pipe.scratch.lock().unwrap_or_else(PoisonError::into_inner);
        if slot
            .as_ref()
            .is_none_or(|cur| s.input.size() >= cur.input.size())
        {
            *slot = Some(s);
        }
    }
    Ok(result)
}

fn pop_error_scope_now(
    device: &wgpu::Device,
    scope: wgpu::ErrorScopeGuard,
) -> Option<wgpu::Error> {
    let mut fut = std::pin::pin!(scope.pop());
    let mut cx = std::task::Context::from_waker(std::task::Waker::noop());
    match fut.as_mut().poll(&mut cx) {
        std::task::Poll::Ready(err) => err,
        std::task::Poll::Pending => {
            let _ = device.poll(wgpu::PollType::Poll);
            match fut.as_mut().poll(&mut cx) {
                std::task::Poll::Ready(err) => err,
                std::task::Poll::Pending => None,
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::Cell;

    fn sample_cell() -> Layer {
        Layer {
            material: [0.096, 750., 960., 0.32],
            envelope: [0.8, 1.1, 1.5, 8.],
            reference: [0., -9.81, 0., 0.],
            support: [0., 0., 0., f32::MAX],
        }
    }

    fn sample_loads(cells: usize, stride: usize) -> Vec<[f32; 4]> {
        (0..cells * stride)
            .map(|i| {
                let step = i % stride;
                let t = step as f32 * 0.1;
                [
                    3.0 * t.cos(),
                    -9.81 + 5.0 * t.sin(),
                    -1.5 * t.sin(),
                    if step == 0 { 0.0 } else { 1.0 / 120.0 },
                ]
            })
            .collect()
    }

    #[test]
    fn auto_mode_falls_back_to_cpu_on_gpu_oom_and_unavailable() {
        let cells = [sample_cell(), sample_cell()];
        let loads = sample_loads(cells.len(), 16);
        let expected = solve_checked(&cells, &loads, true).expect("cpu solve");

        for reason in [
            "Vulkan ERROR_OUT_OF_DEVICE_MEMORY",
            "layer GPU out of memory: allocation failed",
            "no usable GPU device",
        ] {
            let gpu_calls = Cell::new(0usize);
            let actual = solve_with_gpu(
                &cells,
                &loads,
                false,
                || true,
                |_, _, _| {
                    gpu_calls.set(gpu_calls.get() + 1);
                    Err(reason.to_owned())
                },
            )
            .expect("auto mode must fall back to CPU on GPU failure");
            assert_eq!(gpu_calls.get(), 1, "reason={reason}");
            assert_eq!(actual.len(), expected.len());
            for (a, e) in actual.iter().zip(&expected) {
                assert_eq!(a.motion, e.motion);
                assert_eq!(a.unload, e.unload);
                assert_eq!(a.velocity, e.velocity);
            }
        }
    }

    #[test]
    fn force_cpu_skips_gpu_probe_and_execution() {
        let cells = [sample_cell()];
        let loads = sample_loads(1, 8);
        let probes = Cell::new(0usize);
        let gpu_calls = Cell::new(0usize);
        let out = solve_with_gpu(
            &cells,
            &loads,
            true,
            || {
                probes.set(probes.get() + 1);
                true
            },
            |_, _, _| {
                gpu_calls.set(gpu_calls.get() + 1);
                Err("must not run".into())
            },
        )
        .expect("force_cpu solve");
        assert_eq!(probes.get(), 0);
        assert_eq!(gpu_calls.get(), 0);
        assert_eq!(out.len(), 1);
        assert!(valid_response(&out[0]));
    }

    #[test]
    fn invalid_inputs_return_invalid_input_without_calling_gpu() {
        let ok_cell = sample_cell();
        let mut bad_mu = ok_cell;
        bad_mu.material[1] = -10.0;
        let mut nan_env = ok_cell;
        nan_env.envelope[0] = f32::NAN;

        let cases: Vec<(Vec<Layer>, Vec<[f32; 4]>)> = vec![
            (vec![], vec![[0.; 4]]),
            (vec![ok_cell], vec![]),
            (vec![ok_cell, ok_cell], vec![[0.; 4], [0., 0., 0., 0.01], [0.; 4]]),
            (vec![bad_mu], vec![[0., -9.81, 0., 0.]]),
            (vec![nan_env], vec![[0., -9.81, 0., 0.]]),
            (vec![ok_cell], vec![[0., -9.81, 0., 0.01]]),
            (vec![ok_cell], vec![[0., -9.81, 0., 0.], [0., -9.81, 0., 0.]]),
        ];
        for (cells, loads) in cases {
            let gpu_calls = Cell::new(0usize);
            let err = solve_with_gpu(
                &cells,
                &loads,
                false,
                || true,
                |_, _, _| {
                    gpu_calls.set(gpu_calls.get() + 1);
                    Err("must not run".into())
                },
            )
            .expect_err("invalid input must fail");
            assert!(matches!(err, LayerError::InvalidInput(_)), "got {err:?}");
            assert_eq!(gpu_calls.get(), 0);
        }

        // Non-finite/collapsed GPU response on valid-shape input still fails as InvalidInput.
        let err = solve_with_gpu(
            &[ok_cell],
            &[[0., -9.81, 0., 0.]],
            false,
            || true,
            |_, _, _| Ok(vec![Response::zeroed()]),
        )
        .expect_err("collapsed response must fail");
        assert!(matches!(err, LayerError::InvalidInput(_)), "got {err:?}");
    }

    #[test]
    fn require_gpu_never_falls_back_to_cpu() {
        let cells = [sample_cell()];
        let loads = sample_loads(1, 8);
        let expected = solve_checked_mode(&cells, &loads, BA_SOFT_FORCE_CPU).expect("cpu solve");

        let gpu_calls = Cell::new(0usize);
        let err = solve_with_mode(
            &cells,
            &loads,
            BA_SOFT_REQUIRE_GPU,
            || false,
            |_, _, _| {
                gpu_calls.set(gpu_calls.get() + 1);
                Err("must not run".into())
            },
        )
        .expect_err("require_gpu without an adapter must fail");
        assert!(matches!(err, LayerError::Runtime(_)), "got {err:?}");
        assert_eq!(gpu_calls.get(), 0);

        let gpu_calls = Cell::new(0usize);
        let err = solve_with_mode(
            &cells,
            &loads,
            BA_SOFT_REQUIRE_GPU,
            || true,
            |_, _, _| {
                gpu_calls.set(gpu_calls.get() + 1);
                Err("device lost".into())
            },
        )
        .expect_err("require_gpu must not fall back on a GPU failure");
        assert!(matches!(err, LayerError::Runtime(_)), "got {err:?}");
        assert_eq!(gpu_calls.get(), 1);

        let runs = Cell::new(0usize);
        let out = solve_with_mode(
            &cells,
            &loads,
            BA_SOFT_REQUIRE_GPU,
            || true,
            |_, _, _| {
                runs.set(runs.get() + 1);
                Ok(expected.clone())
            },
        )
        .expect("require_gpu success");
        assert_eq!(runs.get(), 1);
        assert_eq!(out.len(), expected.len());
        assert_eq!(out[0].motion, expected[0].motion);

        let err = solve_with_mode(
            &cells,
            &loads,
            7,
            || true,
            |_, _, _| Err("must not run".into()),
        )
        .expect_err("unknown mode must fail");
        assert!(matches!(err, LayerError::InvalidInput(_)), "got {err:?}");
    }

    #[test]
    fn root_is_bounded_and_finite_for_extreme_coefficients() {
        for cubic in [0.0f32, 1.5, 1.5e3] {
            for rhs in [
                -1.0e20f32, -1.0e12, -1.0e6, -1e-20, 1e-20, 1.0e6, 1.0e12, 1.0e20,
            ] {
                let shear = root::<true>(rhs, 1e-3, 1e3, cubic);
                assert!(
                    shear.is_finite() && shear > -1.0,
                    "normal root rhs={rhs} cubic={cubic} -> {shear}"
                );
                let tangential = root::<false>(rhs, 1e-3, 1e3, cubic);
                assert!(
                    tangential.is_finite(),
                    "shear root rhs={rhs} cubic={cubic} -> {tangential}"
                );
            }
        }
    }

    #[test]
    fn contact_limit_never_sags_through_the_layer_thickness() {
        for h in [0.02f32, 0.03, 0.05] {
            let mut cell = sample_cell();
            cell.material[0] = h;
            cell.reference = [0., 0., -9.81, 0.];
            cell.support = [0., 0., 0., -0.24];
            let loads = [
                [0., 0., -9.81, 0.],
                [0., 0., -5000., 1.0 / 60.0],
                [0., 0., -5000., 1.0 / 60.0],
            ];
            let out = solve_checked(&[cell], &loads, true).expect("bounded solve");
            assert!(out[0].motion.iter().all(|v| v.is_finite()));
            assert!(
                out[0].motion[2].abs() <= h * 1.01,
                "h={h} sag={}",
                out[0].motion[2]
            );
        }
    }
}