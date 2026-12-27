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
use wgpu::{BufferUsages as Usage, util::DeviceExt};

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

// Solve the monotone scalar constitutive law in strain coordinates, including
// Newmark's effective stiffness. No iteration limit or displacement clipping.
// The linear term alone brackets the root; compression has a pole at -1.
fn root(rhs: f32, linear: f32, shear: f32, cubic: f32, normal: bool) -> f32 {
    if rhs == 0. {
        return 0.;
    }
    let bound = rhs / linear;
    if !bound.is_finite() {
        return bound;
    }
    let mut lo = bound.min(0.);
    if normal {
        lo = lo.max(-1.);
    }
    let mut hi = bound.max(0.);
    let mut x = rhs / (linear + if normal { 2. * shear } else { 0. });
    if x <= lo || x >= hi {
        x = lo + (hi - lo) * 0.5;
    }
    loop {
        let l = 1. + x;
        // l - 1/l² = x + x(l+1)/l², avoids cancellation near zero.
        let n = if normal { shear / (l * l) } else { 0. };
        let k = cubic * x * x;
        let error = (linear + k + n * (l + 1.)) * x - rhs;
        if error.abs() <= 2. * f32::EPSILON * rhs.abs() {
            return x;
        }
        if error < 0. {
            lo = x;
        } else {
            hi = x;
        }
        let next = x - error / (linear + 3. * k + if normal { 2. * n / l } else { 0. });
        x = if next > lo && next < hi {
            next
        } else {
            lo + (hi - lo) * 0.5
        };
        if x == lo || x == hi {
            return x;
        }
    }
}

fn cpu(p: Layer, loads: &[[f32; 4]]) -> Response {
    let [h, mu, rho, zeta] = p.material;
    let g = mu / (rho * h * h);
    let mut out = Response::zeroed();
    for axis in 0..3 {
        let normal = axis == 2;
        let linear = if normal {
            g
        } else {
            g * (1. + p.envelope[axis])
        };
        let tangent = if normal { 3. * g } else { linear };
        let cubic = |rhs: f32| {
            g * (p.envelope[2]
                + if axis == 1 && rhs < 0. {
                    p.envelope[3]
                } else {
                    0.
                })
        };
        let ref_load = p.reference[axis] / h;
        let measured = root(ref_load, linear, g, cubic(ref_load), normal);
        let support = tangent * p.reference[3];
        let bias = support * (measured + p.support[axis] / h);
        let damping = 2. * zeta * (tangent + support).sqrt();
        let (mut strain, mut speed, mut acceleration) = (0., 0., 0.);
        let mut settled = true;
        for load in loads {
            settled &= load[axis] == loads[0][axis];
            if settled && load[3] > 0. {
                continue;
            }
            let dt = load[3];
            // First sample is settled. Thereafter average acceleration
            // (Newmark beta=1/4, gamma=1/2); dt belongs to the load, not display fps.
            let rate = if dt > 0. { 2. / dt } else { 0. };
            let predicted = strain + dt * (speed + 0.25 * dt * acceleration);
            let v = speed + 0.5 * dt * acceleration;
            let k = rate * (rate + damping);
            let rhs = load[axis] / h + bias + k * predicted - damping * v;
            let mut next = root(rhs, linear + support + k, g, cubic(rhs), normal);
            if normal {
                next = next.min(measured + p.support[3] / h);
            }
            acceleration = rate * rate * (next - predicted);
            speed = v + rate * (next - predicted);
            if normal && next >= measured + p.support[3] / h && speed > 0. {
                speed = 0.;
                acceleration = 0.;
            }
            strain = next;
        }
        out.motion[axis] = h * (strain - measured);
        out.unload[axis] = -h * measured;
        out.velocity[axis] = h * speed;
        if normal {
            out.motion[3] = ((1. + measured) / (1. + strain)).sqrt();
            out.unload[3] = (1. + measured).sqrt();
            out.velocity[3] = 1. + strain;
        }
    }
    out
}

/// Each cell receives the same number of local specific force samples
/// (gravity minus carrier acceleration, xyz m/s², elapsed seconds w).
/// Cell-major. The first sample has zero dt. No scene or previous call needed.
pub fn solve(cells: &[Layer], loads: &[[f32; 4]], force_cpu: bool) -> Result<Vec<Response>> {
    if cells.is_empty() || loads.is_empty() || !loads.len().is_multiple_of(cells.len()) {
        return Err("expected a nonempty rectangular layer history".into());
    }
    let stride = loads.len() / cells.len();
    for (c, row) in cells.iter().zip(loads.chunks_exact(stride)) {
        if !bytemuck::cast_slice::<_, f32>(std::slice::from_ref(c))
            .iter()
            .all(|v| v.is_finite())
            || c.material[..3].iter().any(|&v| v <= 0.)
            || c.material[3] < 0.
            || c.envelope.iter().any(|&v| v < 0.)
            || c.reference[3] < 0.
            || row[0][3] != 0.
            || row
                .iter()
                .enumerate()
                .any(|(i, v)| !v.iter().all(|x| x.is_finite()) || (i != 0 && v[3] <= 0.))
        {
            return Err("invalid layer material or load history".into());
        }
    }
    let output = if !force_cpu && gpu_available() {
        gpu(cells, loads)?
    } else {
        cells
            .iter()
            .zip(loads.chunks_exact(stride))
            .map(|(&c, row)| cpu(c, row))
            .collect()
    };
    if output.iter().any(|r| {
        !(r.velocity[3] > 0. && r.unload[3] > 0.)
            || !bytemuck::cast_slice::<_, f32>(std::slice::from_ref(r))
                .iter()
                .all(|v| v.is_finite())
    }) {
        return Err("layer collapsed or load outside numeric range".into());
    }
    Ok(output)
}

fn gpu(cells: &[Layer], loads: &[[f32; 4]]) -> Result<Vec<Response>> {
    let ctx = GpuContext::acquire().map_err(|e| e.to_string())?;
    let device = &ctx.device;
    let limits = device.limits();
    let size = (cells.len() * size_of::<Response>()) as u64;
    let groups = cells.len().div_ceil(64);
    if groups > limits.max_compute_workgroups_per_dimension as usize
        || [size, size_of_val(cells) as u64, size_of_val(loads) as u64]
            .into_iter()
            .any(|n| n > limits.max_storage_buffer_binding_size || n > limits.max_buffer_size)
    {
        return Err("layer batch exceeds adapter limits".into());
    }
    // acquire() shares a Weak context. Keep the owning context alongside
    // the cached pipeline: even a scene-free call must use the same device
    // for its bind groups and command encoder on subsequent frames.
    static PIPE: std::sync::OnceLock<(std::sync::Arc<GpuContext>, wgpu::ComputePipeline)> =
        std::sync::OnceLock::new();
    let (ctx, pipeline) = PIPE.get_or_init(|| {
        let module = ctx.create_shader("layer", include_str!("layer.wgsl"));
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("layer"),
            layout: None,
            module: &module,
            entry_point: Some("solve"),
            compilation_options: Default::default(),
            cache: None,
        });
        (ctx.clone(), pipeline)
    });
    let device = &ctx.device;
    let upload = |contents| {
        device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("layer input"),
            contents,
            usage: Usage::STORAGE,
        })
    };
    let params = upload(bytemuck::cast_slice(cells));
    let input = upload(bytemuck::cast_slice(loads));
    let output = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("layer output"),
        size,
        usage: Usage::STORAGE | Usage::COPY_SRC,
        mapped_at_creation: false,
    });
    let bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("layer"),
        layout: &pipeline.get_bind_group_layout(0),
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
        ],
    });
    let mut encoder = device.create_command_encoder(&Default::default());
    {
        let mut pass = encoder.begin_compute_pass(&Default::default());
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, &bind, &[]);
        pass.dispatch_workgroups(groups as u32, 1, 1);
    }
    ctx.queue.submit([encoder.finish()]);
    ctx.read_buffer_typed(&output, cells.len())
        .map_err(|e| e.to_string())
}
