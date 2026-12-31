//! Coarse GPU incompressible wind around moving solids.
use std::num::NonZeroU64;
use std::sync::Arc;

use bytemuck::{Pod, Zeroable};
use glam::Vec3;
use wgpu::{BindGroup, Buffer, BufferUsages as Usage};

use crate::{
    SnowError, SnowResult, SnowSolver,
    air::WindConfig,
    gpu::{
        Access::{self, Read as R, Uniform as U, Write as W},
        Kernel, dynamic_layout, shader, storage,
    },
    solver::{COLLIDER, COMMON, Slot},
};
use ba_fluid_gpu::gpu_context::GpuContext;

const WIND: &str = include_str!("../shaders/wind.wgsl");
const STEP_STRIDE: u64 = 256;
const SUBSTEPS: u32 = 2;
const PRE_ROLL: u32 = 40;
const PRESSURE_ITERATIONS: u32 = 32;
const WORKGROUP: u32 = 256;
const ROW: u32 = 65_535;

fn dispatch_rows(groups: u32) -> (u32, u32) {
    (groups.min(ROW), groups.div_ceil(ROW))
}

pub(crate) const SAMPLE: &str = r##"
fn wn_hash(x: vec3<i32>, seed: u32) -> u32 {
  var h = bitcast<u32>(x.x) * 0x9e3779b1u + seed * 0x85ebca6bu;
  h ^= bitcast<u32>(x.y) * 0xc2b2ae35u;
  h = (h ^ (h >> 15u)) * 0x2c1b3c6du;
  h ^= bitcast<u32>(x.z) * 0x297a2d39u;
  h = (h ^ (h >> 13u)) * 0x3c6ef372u;
  return h ^ (h >> 16u);
}

fn wn_grad(h: u32) -> vec3<f32> {
  let a = f32(h & 1023u) * (2.0 / 1023.0) - 1.0;
  let b = f32((h >> 10u) & 1023u) * (2.0 / 1023.0) - 1.0;
  let c = f32((h >> 20u) & 1023u) * (2.0 / 1023.0) - 1.0;
  let v = vec3<f32>(a, b, c);
  return v / max(length(v), 1e-4);
}

fn wn_noise(p: vec3<f32>, seed: u32) -> vec4<f32> {
  let ii = floor(p);
  let f = p - ii;
  let i = vec3<i32>(ii);
  let u = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);
  let du = 30.0 * f * f * (f * (f - 2.0) + 1.0);
  var value = 0.0;
  var grad = vec3<f32>(0.0);
  for (var k = 0; k < 8; k++) {
    let c = vec3<i32>(k & 1, (k >> 1) & 1, (k >> 2) & 1);
    let cf = vec3<f32>(c);
    let g = wn_grad(wn_hash(i + c, seed));
    let d = f - cf;
    let dotv = dot(g, d);
    let wx = select(1.0 - u.x, u.x, c.x == 1);
    let wy = select(1.0 - u.y, u.y, c.y == 1);
    let wz = select(1.0 - u.z, u.z, c.z == 1);
    let dx = select(-du.x, du.x, c.x == 1);
    let dy = select(-du.y, du.y, c.y == 1);
    let dz = select(-du.z, du.z, c.z == 1);
    let w = wx * wy * wz;
    value += w * dotv;
    grad += vec3<f32>(dx * wy * wz, wx * dy * wz, wx * wy * dz) * dotv + w * g;
  }
  return vec4<f32>(value, grad);
}

fn wn_curl(p: vec3<f32>, seed: u32) -> vec3<f32> {
  let ax = wn_noise(p + vec3<f32>(17.3, 5.1, 9.7), seed);
  let ay = wn_noise(p + vec3<f32>(3.9, 21.4, 6.2), seed + 101u);
  let az = wn_noise(p + vec3<f32>(8.6, 2.8, 15.9), seed + 211u);
  let gx = ax.yzw;
  let gy = ay.yzw;
  let gz = az.yzw;
  return vec3<f32>(gz.y - gy.z, gx.z - gz.x, gy.x - gx.y);
}

fn wn_sample(pos: vec3<f32>) -> vec4<f32> {
  let dims = vec3<f32>(wind_grid.dims.xyz);
  let f = clamp((pos - wind_grid.origin_cell.xyz) / wind_grid.origin_cell.w - 0.5, vec3<f32>(0.0), dims - 1.0);
  let ii = vec3<i32>(floor(f));
  let t = f - vec3<f32>(ii);
  let hi = vec3<i32>(dims) - 1;
  let i0 = clamp(ii, vec3<i32>(0), hi);
  let i1 = min(i0 + vec3<i32>(1), hi);
  let d = wind_grid.dims.xyz;
  let row = d.x;
  let sheet = d.x * d.y;
  let x0 = u32(i0.x); let y0 = u32(i0.y); let z0 = u32(i0.z);
  let x1 = u32(i1.x); let y1 = u32(i1.y); let z1 = u32(i1.z);
  let v000 = wind_field[x0 + row * y0 + sheet * z0];
  let v100 = wind_field[x1 + row * y0 + sheet * z0];
  let v010 = wind_field[x0 + row * y1 + sheet * z0];
  let v110 = wind_field[x1 + row * y1 + sheet * z0];
  let v001 = wind_field[x0 + row * y0 + sheet * z1];
  let v101 = wind_field[x1 + row * y0 + sheet * z1];
  let v011 = wind_field[x0 + row * y1 + sheet * z1];
  let v111 = wind_field[x1 + row * y1 + sheet * z1];
  let a = mix(v000, v100, t.x);
  let b = mix(v010, v110, t.x);
  let c = mix(v001, v101, t.x);
  let e = mix(v011, v111, t.x);
  return mix(mix(a, b, t.y), mix(c, e, t.y), t.z);
}

fn wind_at(x: vec3<f32>) -> vec3<f32> {
  let grid = wn_sample(x);
  let eddy = 1.0 / max(wind_grid.eddy.y, 1e-6);
  let r = eddy * 0.72;
  var solid = max(grid.w, 0.0);
  solid = max(solid, wn_sample(x + vec3<f32>(r, 0.0, 0.0)).w);
  solid = max(solid, wn_sample(x - vec3<f32>(r, 0.0, 0.0)).w);
  solid = max(solid, wn_sample(x + vec3<f32>(0.0, r, 0.0)).w);
  solid = max(solid, wn_sample(x - vec3<f32>(0.0, r, 0.0)).w);
  solid = max(solid, wn_sample(x + vec3<f32>(0.0, 0.0, r)).w);
  solid = max(solid, wn_sample(x - vec3<f32>(0.0, 0.0, r)).w);
  let fade = 1.0 - smoothstep(0.0, 1.0, clamp(solid, 0.0, 1.0));

  let mean = wind_grid.mean.xyz;
  let time = wind_grid.mean.w;
  let mean_speed = length(mean);
  let local_speed = length(grid.xyz);
  let fraction = clamp(local_speed / max(mean_speed, 1e-3), 0.0, 1.0);
  let seed = u32(max(wind_grid.eddy.z, 0.0));
  let inv = max(wind_grid.eddy.y, 1e-6);
  let flow = x - mean * time;
  let evolution = vec3<f32>(0.31, -0.19, 0.27) * time;
  let curl0 = wn_curl((flow + evolution) * inv + vec3<f32>(1.3, 2.7, 4.1), seed);
  let curl1 = wn_curl((flow + evolution) * (2.0 * inv) + vec3<f32>(7.1, 3.3, 5.7), seed + 37u);
  let curl2 = wn_curl((flow + evolution) * (4.0 * inv) + vec3<f32>(2.9, 8.3, 6.1), seed + 83u);
  let swirl = curl0 * 0.55 + curl1 * 0.30 + curl2 * 0.15;
  let amp = wind_grid.eddy.x * fade * fraction * 1.15;
  return grid.xyz + swirl * amp;
}
"##;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub(crate) struct WindGrid {
    pub dims: [u32; 4],
    pub origin_cell: [f32; 4],
    pub mean: [f32; 4],
    pub eddy: [f32; 4],
}

struct Kernels {
    init: Kernel,
    voxelise: Kernel,
    advect_forward: Kernel,
    advect_correct: Kernel,
    diverge: Kernel,
    pressure_red: Kernel,
    pressure_black: Kernel,
    project: Kernel,
}

struct Groups {
    init: BindGroup,
    voxelise: BindGroup,
    advect_forward: BindGroup,
    advect_correct: BindGroup,
    diverge: BindGroup,
    pressure_red: BindGroup,
    pressure_black: BindGroup,
    project: BindGroup,
}

pub(crate) struct Wind {
    ctx: Arc<GpuContext>,
    grid: Buffer,
    data: WindGrid,
    cells: u32,
    fields: [Buffer; 2],
    scratch: Buffer,
    solid: Buffer,
    pressure: Buffer,
    divergence: Buffer,
    mask: Buffer,
    gust: f32,
    step_uniform: Buffer,
    step_group: BindGroup,
    dyn_layout: wgpu::BindGroupLayout,
    kernels: Kernels,
    started: bool,
}

fn step_group_layout(
    ctx: &GpuContext,
    layout: &wgpu::BindGroupLayout,
    buffer: &Buffer,
) -> BindGroup {
    ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("snow wind step"),
        layout,
        entries: &[wgpu::BindGroupEntry {
            binding: 0,
            resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                buffer,
                offset: 0,
                size: NonZeroU64::new(16),
            }),
        }],
    })
}

impl Wind {
    pub fn new(solver: &SnowSolver, cfg: &WindConfig) -> SnowResult<Self> {
        let bad = |m: &str| Err(SnowError::InvalidConfig(m.into()));
        if !cfg.velocity.iter().all(|v| v.is_finite()) {
            return bad("wind velocity must be finite");
        }
        if !cfg.gust.is_finite() || !(0.0..=1.0).contains(&cfg.gust) {
            return bad("wind gust must be within [0, 1]");
        }
        if !cfg.turbulence.is_finite() || cfg.turbulence < 0.0 {
            return bad("wind turbulence must be zero or more");
        }
        if !cfg.eddy.is_finite() || cfg.eddy <= 0.0 {
            return bad("wind eddy size must be positive");
        }
        if !cfg.cell.is_finite() || cfg.cell < 0.0 {
            return bad("wind cell must be zero or more");
        }
        let sc = solver.config();
        let lo = Vec3::from(sc.min);
        let hi = Vec3::from(sc.max);
        let extent = hi - lo;
        let longest = extent.max_element();
        let cell = if cfg.cell > 0.0 {
            cfg.cell
        } else {
            (longest / 96.0).max(4.0 * sc.cell)
        };
        let mut dims = [0u32; 3];
        for (axis, v) in extent.to_array().into_iter().enumerate() {
            let n = (v / cell).ceil().max(1.0);
            if !n.is_finite() || n > u32::MAX as f32 {
                return Err(SnowError::Overflow {
                    kind: "snow wind grid",
                    needed: u64::MAX,
                    capacity: u64::from(u32::MAX),
                });
            }
            dims[axis] = n as u32;
        }
        let mut total = 1u64;
        for &n in &dims {
            total = total.checked_mul(u64::from(n)).ok_or(SnowError::Overflow {
                kind: "snow wind grid",
                needed: u64::MAX,
                capacity: u64::from(u32::MAX),
            })?;
        }
        let cells = u32::try_from(total).map_err(|_| SnowError::Overflow {
            kind: "snow wind grid",
            needed: total,
            capacity: u64::from(u32::MAX),
        })?;

        let ctx = solver.ctx.clone();
        let grid = ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("snow wind grid"),
            size: size_of::<WindGrid>() as u64,
            usage: Usage::UNIFORM | Usage::COPY_DST | Usage::COPY_SRC,
            mapped_at_creation: false,
        });
        let bytes = total * 16;
        let fields = [
            storage(&ctx, "snow wind field", bytes, Usage::empty())?,
            storage(&ctx, "snow wind field", bytes, Usage::empty())?,
        ];
        let scratch = storage(&ctx, "snow wind scratch", bytes, Usage::empty())?;
        let solid = storage(&ctx, "snow wind solid", bytes, Usage::empty())?;
        let pressure = storage(&ctx, "snow wind pressure", total * 4, Usage::empty())?;
        let divergence = storage(&ctx, "snow wind divergence", total * 4, Usage::empty())?;
        let mask = storage(&ctx, "snow wind mask", total * 4, Usage::empty())?;

        let dyn_layout = dynamic_layout(&ctx);
        let module = shader(&ctx, "snow wind", &[COMMON, COLLIDER, WIND].concat());
        let kernel = |entry: &str, bindings: &[(u32, Access)]| {
            Kernel::new(&ctx, &module, entry, bindings, Some(&dyn_layout))
        };
        let kernels = Kernels {
            init: kernel("init", &[(0, U), (2, W)]),
            voxelise: kernel(
                "voxelise",
                &[(0, U), (3, W), (8, U), (9, R), (10, R), (11, R)],
            ),
            advect_forward: kernel("advect_forward", &[(0, U), (1, R), (2, W), (3, W), (4, W)]),
            advect_correct: kernel("advect_correct", &[(0, U), (1, R), (2, W), (3, W), (4, W)]),
            diverge: kernel("diverge", &[(0, U), (1, R), (6, W), (7, W)]),
            pressure_red: kernel("pressure_red", &[(0, U), (5, W), (6, W), (7, W)]),
            pressure_black: kernel("pressure_black", &[(0, U), (5, W), (6, W), (7, W)]),
            project: kernel("project", &[(0, U), (1, R), (2, W), (3, W), (5, W)]),
        };

        let step_uniform = ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("snow wind step"),
            size: STEP_STRIDE,
            usage: Usage::UNIFORM | Usage::COPY_DST,
            mapped_at_creation: false,
        });
        let step_group = step_group_layout(&ctx, &dyn_layout, &step_uniform);

        let data = WindGrid {
            dims: [dims[0], dims[1], dims[2], 0],
            origin_cell: [lo.x, lo.y, lo.z, cell],
            mean: [cfg.velocity[0], cfg.velocity[1], cfg.velocity[2], 0.0],
            eddy: [cfg.turbulence, 1.0 / cfg.eddy, cfg.seed as f32, 0.0],
        };
        ctx.queue.write_buffer(&grid, 0, bytemuck::bytes_of(&data));

        Ok(Self {
            ctx,
            grid,
            data,
            cells,
            fields,
            scratch,
            solid,
            pressure,
            divergence,
            mask,
            gust: cfg.gust,
            step_uniform,
            step_group,
            dyn_layout,
            kernels,
            started: false,
        })
    }

    /// The solver may have moved its buffers since the last frame.
    fn groups(&self, solver: &SnowSolver) -> Groups {
        let now = solver.buffer(Slot::Now);
        let shapes = solver.buffer(Slot::Shapes);
        let poses = solver.buffer(Slot::Poses);
        let lattice = solver.buffer(Slot::Lattice);
        let ctx = &self.ctx;
        Groups {
            init: self
                .kernels
                .init
                .bind(ctx, &[(0, &self.grid), (2, &self.fields[0])]),
            voxelise: self.kernels.voxelise.bind(
                ctx,
                &[
                    (0, &self.grid),
                    (3, &self.solid),
                    (8, now),
                    (9, shapes),
                    (10, poses),
                    (11, lattice),
                ],
            ),
            advect_forward: self.kernels.advect_forward.bind(
                ctx,
                &[
                    (0, &self.grid),
                    (1, &self.fields[0]),
                    (2, &self.scratch),
                    (3, &self.solid),
                    (4, &self.scratch),
                ],
            ),
            advect_correct: self.kernels.advect_correct.bind(
                ctx,
                &[
                    (0, &self.grid),
                    (1, &self.fields[0]),
                    (2, &self.fields[1]),
                    (3, &self.solid),
                    (4, &self.scratch),
                ],
            ),
            diverge: self.kernels.diverge.bind(
                ctx,
                &[
                    (0, &self.grid),
                    (1, &self.fields[1]),
                    (6, &self.divergence),
                    (7, &self.mask),
                ],
            ),
            pressure_red: self.kernels.pressure_red.bind(
                ctx,
                &[
                    (0, &self.grid),
                    (5, &self.pressure),
                    (6, &self.divergence),
                    (7, &self.mask),
                ],
            ),
            pressure_black: self.kernels.pressure_black.bind(
                ctx,
                &[
                    (0, &self.grid),
                    (5, &self.pressure),
                    (6, &self.divergence),
                    (7, &self.mask),
                ],
            ),
            project: self.kernels.project.bind(
                ctx,
                &[
                    (0, &self.grid),
                    (1, &self.fields[1]),
                    (2, &self.fields[0]),
                    (3, &self.solid),
                    (5, &self.pressure),
                ],
            ),
        }
    }

    fn write_steps(&mut self, rows: &[[f32; 4]]) {
        let bytes = rows.len() as u64 * STEP_STRIDE;
        if self.step_uniform.size() < bytes {
            self.step_uniform = self.ctx.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("snow wind step"),
                size: bytes,
                usage: Usage::UNIFORM | Usage::COPY_DST,
                mapped_at_creation: false,
            });
            self.step_group = step_group_layout(&self.ctx, &self.dyn_layout, &self.step_uniform);
        }
        let mut data = vec![0f32; rows.len() * (STEP_STRIDE / 4) as usize];
        for (i, row) in rows.iter().enumerate() {
            let at = i * (STEP_STRIDE / 4) as usize;
            data[at..at + 4].copy_from_slice(row);
        }
        self.ctx
            .queue
            .write_buffer(&self.step_uniform, 0, bytemuck::cast_slice(&data));
    }

    pub fn encode(
        &mut self,
        solver: &SnowSolver,
        encoder: &mut wgpu::CommandEncoder,
        frame: u32,
    ) -> SnowResult<()> {
        let bound = self.groups(solver);
        let solver_substeps = solver.substeps();
        let fps = solver.config().fps;
        let dframe = 1.0 / fps;
        let dt = dframe / SUBSTEPS as f32;
        let t_end = frame as f32 * dframe;
        let t0 = t_end - dframe;
        let n = SUBSTEPS as u64;
        let mut rows: Vec<[f32; 4]> = Vec::new();
        // Pre-roll once so the first delivered frame already has a wake.
        if !self.started {
            for p in 0..PRE_ROLL {
                let t = t0 - (PRE_ROLL - p) as f32 * dt;
                rows.push([t, dt, 0.0, self.gust]);
            }
        }
        for s in 0..SUBSTEPS {
            let t = t0 + s as f32 * dt;
            let sp = if solver_substeps > 1 {
                let k = (u64::from(s + 1) * u64::from(solver_substeps)) / n;
                k.saturating_sub(1).min(u64::from(solver_substeps - 1)) as f32
            } else {
                0.0
            };
            rows.push([t, dt, sp, self.gust]);
        }
        self.data.mean[3] = t_end;
        self.ctx
            .queue
            .write_buffer(&self.grid, 0, bytemuck::bytes_of(&self.data));
        self.write_steps(&rows);

        let cells = self.cells;
        let groups = cells.div_ceil(WORKGROUP);
        if !self.started {
            encoder.clear_buffer(&self.pressure, 0, None);
        }
        let dispatch =
            |pass: &mut wgpu::ComputePass<'_>, kernel: &Kernel, group: &BindGroup, n: u32| {
                pass.set_pipeline(&kernel.pipeline);
                pass.set_bind_group(0, group, &[]);
                let (gx, gy) = dispatch_rows(n);
                pass.dispatch_workgroups(gx, gy, 1);
            };
        if !self.started {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("snow wind init"),
                timestamp_writes: None,
            });
            pass.set_bind_group(1, &self.step_group, &[0]);
            dispatch(&mut pass, &self.kernels.init, &bound.init, groups);
        }
        for (row, _) in rows.iter().enumerate() {
            let offset = row as u32 * STEP_STRIDE as u32;
            {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("snow wind"),
                    timestamp_writes: None,
                });
                pass.set_bind_group(1, &self.step_group, &[offset]);
                dispatch(&mut pass, &self.kernels.voxelise, &bound.voxelise, groups);
                dispatch(
                    &mut pass,
                    &self.kernels.advect_forward,
                    &bound.advect_forward,
                    groups,
                );
                dispatch(
                    &mut pass,
                    &self.kernels.advect_correct,
                    &bound.advect_correct,
                    groups,
                );
                dispatch(&mut pass, &self.kernels.diverge, &bound.diverge, groups);
                for _ in 0..PRESSURE_ITERATIONS {
                    dispatch(
                        &mut pass,
                        &self.kernels.pressure_red,
                        &bound.pressure_red,
                        groups,
                    );
                    dispatch(
                        &mut pass,
                        &self.kernels.pressure_black,
                        &bound.pressure_black,
                        groups,
                    );
                }
                dispatch(&mut pass, &self.kernels.project, &bound.project, groups);
            }
        }
        self.started = true;
        Ok(())
    }

    pub fn field(&self) -> &wgpu::Buffer {
        &self.fields[0]
    }

    pub fn uniform(&self) -> &wgpu::Buffer {
        &self.grid
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{SnowCollider, SnowConfig, SnowMaterial};
    use ba_fluid_gpu::collider::{ColliderKeyframe, ColliderShape};

    fn gpu() -> bool {
        let ok = ba_fluid_gpu::gpu_context::gpu_available();
        if !ok {
            eprintln!("no GPU adapter; skipped");
        }
        ok
    }

    fn config(min: [f32; 3], max: [f32; 3], colliders: Vec<SnowCollider>) -> SnowConfig {
        SnowConfig {
            cell: 0.04,
            fps: 24.0,
            min,
            max,
            colliders,
            materials: vec![SnowMaterial::packed()],
            ..Default::default()
        }
    }

    fn wind_config(cell: f32, vel: [f32; 3]) -> WindConfig {
        WindConfig {
            velocity: vel,
            gust: 0.25,
            turbulence: 0.35,
            eddy: 0.8,
            cell,
            seed: 1,
        }
    }

    fn step(wind: &mut Wind, solver: &SnowSolver, frame: u32) {
        let mut encoder = wind.ctx.device.create_command_encoder(&Default::default());
        wind.encode(solver, &mut encoder, frame).unwrap();
        wind.ctx.queue.submit(Some(encoder.finish()));
    }

    fn read_field(wind: &Wind, buffer: &Buffer) -> Vec<[f32; 4]> {
        wind.ctx
            .read_buffer_typed::<[f32; 4]>(buffer, wind.cells as usize)
            .unwrap()
    }

    fn at(field: &[[f32; 4]], dims: [u32; 3], idx: [u32; 3]) -> [f32; 4] {
        let i = idx[0] + dims[0] * (idx[1] + dims[1] * idx[2]);
        field[i as usize]
    }

    fn divergence(field: &[[f32; 4]], dims: [u32; 3], h: f32) -> (f64, f32) {
        let mut sum = 0.0;
        let mut count = 0u64;
        let mut max = 0.0f32;
        for z in 1..dims[2] - 1 {
            for y in 1..dims[1] - 1 {
                for x in 1..dims[0] - 1 {
                    let c = at(field, dims, [x, y, z]);
                    if c[3] > 0.5 {
                        continue;
                    }
                    let xp = at(field, dims, [x + 1, y, z]);
                    let xm = at(field, dims, [x - 1, y, z]);
                    let yp = at(field, dims, [x, y + 1, z]);
                    let ym = at(field, dims, [x, y - 1, z]);
                    let zp = at(field, dims, [x, y, z + 1]);
                    let zm = at(field, dims, [x, y, z - 1]);
                    let d = (xp[0] - xm[0] + yp[1] - ym[1] + zp[2] - zm[2]) / (2.0 * h);
                    sum += f64::from(d) * f64::from(d);
                    max = max.max(d.abs());
                    count += 1;
                }
            }
        }
        ((sum / count.max(1) as f64).sqrt(), max)
    }

    fn box_collider(center: [f32; 3], half: [f32; 3]) -> SnowCollider {
        SnowCollider::new(
            "box",
            ColliderShape::Box {
                center,
                half_extents: half,
            },
        )
    }

    #[test]
    fn projection_reduces_divergence() {
        if !gpu() {
            return;
        }
        let mut solver = SnowSolver::new(config(
            [-1.2, -1.2, 0.0],
            [1.2, 1.2, 1.2],
            vec![box_collider([0.0, 0.0, 0.6], [0.18, 0.18, 0.6])],
        ))
        .unwrap();
        solver.prepare_air(0).unwrap();
        let mut cfg = wind_config(0.08, [3.0, 0.0, 0.0]);
        cfg.gust = 0.0;
        cfg.turbulence = 0.0;
        let mut wind = Wind::new(&solver, &cfg).unwrap();
        for frame in 1..=6 {
            step(&mut wind, &solver, frame);
        }
        let raw = read_field(&wind, &wind.fields[1]);
        let projected = read_field(&wind, &wind.fields[0]);
        let h = wind.data.origin_cell[3];
        let dims = [wind.data.dims[0], wind.data.dims[1], wind.data.dims[2]];
        let before = divergence(&raw, dims, h);
        let after = divergence(&projected, dims, h);
        eprintln!("divergence before {:?} after {:?}", before, after);
        assert!(
            before.0 > 0.05,
            "flow should be divergent before projection"
        );
        assert!(
            after.0 < before.0 * 0.8,
            "before {before:?} after {after:?}"
        );
        assert!(
            after.0 < 0.02 * 3.0 / f64::from(h),
            "projected divergence {after:?}"
        );
    }

    #[test]
    fn uniform_flow_stays_uniform() {
        if !gpu() {
            return;
        }
        let mut solver =
            SnowSolver::new(config([-1.0, -1.0, 0.0], [1.0, 1.0, 1.0], vec![])).unwrap();
        solver.prepare_air(0).unwrap();
        solver.prepare_air(0).unwrap();
        let mut cfg = wind_config(0.1, [4.0, 0.0, 0.0]);
        cfg.gust = 0.0;
        cfg.turbulence = 0.0;
        let mut wind = Wind::new(&solver, &cfg).unwrap();
        for frame in 1..=3 {
            step(&mut wind, &solver, frame);
        }
        let field = read_field(&wind, &wind.fields[0]);
        let mut worst = 0.0f32;
        for c in &field {
            if c[3] > 0.5 {
                continue;
            }
            worst = worst
                .max((c[0] - 4.0).abs())
                .max(c[1].abs())
                .max(c[2].abs());
        }
        let u = wind
            .ctx
            .read_buffer_typed::<u32>(wind.uniform(), 16)
            .unwrap();
        eprintln!("uniform worst deviation {worst}");
        assert_eq!(
            &u[0..4],
            &[wind.data.dims[0], wind.data.dims[1], wind.data.dims[2], 0]
        );
        assert_eq!(f32::from_bits(u[7]), 0.1);
        assert!(worst < 1e-3, "worst {worst}");
    }

    #[test]
    fn box_wake_is_slow_and_sides_are_fast() {
        if !gpu() {
            return;
        }
        let mut solver = SnowSolver::new(config(
            [-1.5, -1.5, 0.0],
            [1.5, 1.5, 1.5],
            vec![box_collider([0.0, 0.0, 0.75], [0.2, 0.2, 0.75])],
        ))
        .unwrap();
        solver.prepare_air(0).unwrap();
        let mut cfg = wind_config(0.08, [4.0, 0.0, 0.0]);
        cfg.gust = 0.0;
        cfg.turbulence = 0.0;
        let mut wind = Wind::new(&solver, &cfg).unwrap();
        for frame in 1..=10 {
            step(&mut wind, &solver, frame);
        }
        let field = read_field(&wind, &wind.fields[0]);
        let dims = [wind.data.dims[0], wind.data.dims[1], wind.data.dims[2]];
        let h = wind.data.origin_cell[3];
        let o = wind.data.origin_cell;
        let orig = Vec3::new(o[0], o[1], o[2]);
        let sample = |p: Vec3| -> [f32; 4] {
            let c = ((p - orig) / h - 0.5).round().as_uvec3();
            at(
                &field,
                dims,
                [
                    c.x.min(dims[0] - 1),
                    c.y.min(dims[1] - 1),
                    c.z.min(dims[2] - 1),
                ],
            )
        };
        let behind = sample(Vec3::new(0.7, 0.0, 0.75))[0];
        let beside = sample(Vec3::new(0.0, 0.65, 0.75))[0];
        let inflow = sample(Vec3::new(-1.2, 0.0, 0.75))[0];
        eprintln!("inflow {inflow} beside {beside} behind {behind}");
        assert!(behind < beside, "behind {behind} beside {beside}");
        assert!(beside > inflow * 1.02, "beside {beside} inflow {inflow}");
        assert!(beside > 4.0, "beside {beside} should exceed the mean wind");
    }

    #[test]
    fn moving_solid_drags_still_air() {
        if !gpu() {
            return;
        }
        let key = |frame: u32, x: f32| ColliderKeyframe {
            frame: frame as i32,
            translation: [x, 0.0, 0.0],
            rotation: [0.0, 0.0, 0.0, 1.0],
        };
        let moving = box_collider([0.0, 0.0, 0.5], [0.15, 0.15, 0.25])
            .keys(vec![key(0, -0.6), key(24, 0.6)]);
        let mut solver =
            SnowSolver::new(config([-1.2, -1.2, 0.0], [1.2, 1.2, 1.0], vec![moving])).unwrap();
        solver.prepare_air(0).unwrap();
        let mut cfg = wind_config(0.08, [0.0, 0.0, 0.0]);
        cfg.gust = 0.0;
        cfg.turbulence = 0.0;
        let mut wind = Wind::new(&solver, &cfg).unwrap();
        for frame in 1..=8 {
            step(&mut wind, &solver, frame);
        }
        let field = read_field(&wind, &wind.fields[0]);
        let mut fastest = 0.0f32;
        for c in &field {
            if c[3] < 0.5 {
                let speed = Vec3::new(c[0], c[1], c[2]).length();
                fastest = fastest.max(speed);
            }
        }
        eprintln!("moving solid fastest air speed {fastest}");
        assert!(fastest > 0.1, "air was not dragged: {fastest}");
    }

    #[test]
    fn no_nan_over_100_frames() {
        if !gpu() {
            return;
        }
        let key = |frame: u32| ColliderKeyframe {
            frame: frame as i32,
            translation: [0.3 * ((frame as f32) * 0.05).sin(), 0.0, 0.0],
            rotation: [0.0, 0.0, 0.0, 1.0],
        };
        let moving =
            box_collider([0.0, 0.0, 0.4], [0.15, 0.15, 0.3]).keys((0..=120).map(key).collect());
        let mut solver =
            SnowSolver::new(config([-1.0, -1.0, 0.0], [1.0, 1.0, 0.8], vec![moving])).unwrap();
        solver.prepare_air(0).unwrap();
        let mut cfg = wind_config(0.14, [2.5, 0.4, 0.0]);
        cfg.gust = 0.5;
        cfg.turbulence = 0.6;
        cfg.eddy = 0.5;
        let mut wind = Wind::new(&solver, &cfg).unwrap();
        for frame in 1..=100 {
            step(&mut wind, &solver, frame);
        }
        let field = read_field(&wind, &wind.fields[0]);
        for c in &field {
            assert!(c[0].is_finite() && c[1].is_finite() && c[2].is_finite() && c[3].is_finite());
            assert!(c[3] == 0.0 || c[3] == 1.0);
        }
    }

    #[test]
    fn a_long_storm_keeps_its_direction_and_strength() {
        if !gpu() {
            return;
        }
        let solids = vec![
            box_collider([0.0, 0.0, -0.1], [3.0, 3.0, 0.1]),
            box_collider([0.0, 2.2, 1.0], [3.0, 0.3, 1.2]),
            box_collider([0.3, 0.2, 0.4], [0.7, 0.35, 0.4]),
        ];
        let mut solver =
            SnowSolver::new(config([-2.0, -2.0, -0.05], [2.0, 2.0, 2.0], solids)).unwrap();
        solver.prepare_air(0).unwrap();
        let mut cfg = wind_config(0.1, [3.4, 0.5, 0.0]);
        cfg.gust = 0.45;
        cfg.turbulence = 0.9;
        cfg.eddy = 1.1;
        let mut wind = Wind::new(&solver, &cfg).unwrap();
        for frame in 1..=360 {
            step(&mut wind, &solver, frame);
            if frame % 60 != 0 {
                continue;
            }
            let field = read_field(&wind, &wind.fields[0]);
            let air: Vec<_> = field.iter().filter(|c| c[3] < 0.5).collect();
            let along = air.iter().map(|c| c[0]).sum::<f32>() / air.len() as f32;
            let fastest = air
                .iter()
                .map(|c| Vec3::new(c[0], c[1], c[2]).length())
                .fold(0.0, f32::max);
            eprintln!("frame {frame} along {along} fastest {fastest}");
            assert!((2.0..5.5).contains(&along), "frame {frame}: {along}");
            assert!(fastest < 14.0, "frame {frame}: {fastest}");
        }
    }

    #[test]
    fn dispatch_is_two_dimensional_past_the_device_limit() {
        assert_eq!(dispatch_rows(0), (0, 0));
        assert_eq!(dispatch_rows(1), (1, 1));
        assert_eq!(dispatch_rows(ROW), (ROW, 1));
        let groups = ROW + 1;
        let (gx, gy) = dispatch_rows(groups);
        assert_eq!((gx, gy), (ROW, 2));
        assert_eq!(gx * gy, groups + ROW - 1);
        for index in [0, ROW - 1, ROW, groups - 1] {
            let x = index % ROW;
            let y = index / ROW;
            assert!(x < gx && y < gy);
            assert_eq!(x + y * ROW, index);
        }
    }

    #[test]
    fn sample_shader_compiles() {
        if !gpu() {
            return;
        }
        let mut solver =
            SnowSolver::new(config([-0.5, -0.5, 0.0], [0.5, 0.5, 0.5], vec![])).unwrap();
        solver.prepare_air(0).unwrap();
        solver.prepare_air(0).unwrap();
        let header = r#"
struct WindGrid {
  dims: vec4<u32>,
  origin_cell: vec4<f32>,
  mean: vec4<f32>,
  eddy: vec4<f32>,
};
@group(0) @binding(0) var<uniform> wind_grid: WindGrid;
@group(0) @binding(1) var<storage, read> wind_field: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> wind_out: array<vec4<f32>>;
@compute @workgroup_size(1)
fn check(@builtin(global_invocation_id) id: vec3<u32>) {
  wind_out[id.x] = vec4<f32>(wind_at(vec3<f32>(0.0, 0.0, 0.2)), 0.0);
}
"#;
        let _module = solver
            .ctx
            .create_shader("wind sample check", &[header, SAMPLE].concat());
    }

    #[test]
    #[ignore]
    fn timing_96x96x48() {
        if !gpu() {
            return;
        }
        let mut solver = SnowSolver::new(config(
            [0.0, 0.0, 0.0],
            [4.8, 4.8, 2.4],
            vec![box_collider([2.4, 2.4, 0.8], [0.3, 0.3, 0.5])],
        ))
        .unwrap();
        solver.prepare_air(0).unwrap();
        let cfg = wind_config(0.05, [5.0, 0.5, 0.0]);
        let mut wind = Wind::new(&solver, &cfg).unwrap();
        step(&mut wind, &solver, 1);
        wind.ctx
            .device
            .poll(wgpu::PollType::Wait {
                submission_index: None,
                timeout: None,
            })
            .unwrap();
        let n = 30;
        let start = std::time::Instant::now();
        for frame in 2..2 + n {
            step(&mut wind, &solver, frame);
        }
        wind.ctx
            .device
            .poll(wgpu::PollType::Wait {
                submission_index: None,
                timeout: None,
            })
            .unwrap();
        let ms = start.elapsed().as_secs_f64() * 1e3 / f64::from(n);
        eprintln!(
            "96x96x48: {ms:.3} ms/frame on local GPU (2 substeps, {PRESSURE_ITERATIONS} SOR)"
        );
    }
}
