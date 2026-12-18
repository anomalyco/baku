//! An authored lake at rest. The hydrostatic columns are time independent;
//! only the capillary sheet evolves. RN02 stores its projected render state,
//! so a cache reader needs neither GPU resources nor a rebuilt terrain map.
use super::{Puddle, PuddlePreset};
use crate::{
    FluidError, FluidResult,
    capillary::{CapillaryConfig, entry, storage},
    gpu_context::GpuContext,
    mesher::FluidMesh,
    sequence::Surface,
    shallow_water::{ShallowWaterConfig, ShallowWaterSolver, Transport},
};
use bytemuck::{Pod, Zeroable, bytes_of};
use glam::Vec2;
use std::{collections::BTreeMap, f32::consts::FRAC_PI_2, time::Instant};
use wgpu::{Buffer, BufferUsages as Usage, ComputePipeline};

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Params {
    dims: [u32; 4],
    grid: [f32; 4],
    shore: [f32; 4],
    phase: [f32; 4],
}

impl Params {
    fn new(p: &Puddle) -> Self {
        let n = p.resolution.clamp(32, 1024);
        let radius = Vec2::from(p.radius);
        let reach = radius * (1. + p.shape_noise) + Vec2::splat(p.wet_rim_m);
        // Leave one dry cell around even an unperturbed circle's collar.
        let pitch = 2. * reach / (n - 2) as f32;
        let origin = Vec2::from(p.center) - (0.5 * n as f32) * pitch;
        let depth = p.depth_mm * 0.001;
        let bank = (0.05 * radius.min_element()).max(2.5 * pitch.min_element());
        // Keep a visible 80 micron film over the road, or one representable
        // step for scenes whose world-space datum has less precision.
        let collar = (p.road_z + 0.00008).max(p.road_z.next_up());
        let lift = (0.48 * depth).min(0.0006);
        Self {
            dims: [n, n, (n * n).div_ceil(128), 0],
            grid: [origin.x, origin.y, pitch.x, pitch.y],
            shore: [depth, bank, collar, lift],
            phase: [1., 0., 0., 0.],
        }
    }
}

// Positive inside. Periodic angular octaves avoid a noise seam and give one
// connected outline. Convert the radial residual to metres using its local
// gradient, so the dark collar has a similar width on long and short axes.
fn distance(offset: Vec2, radius: Vec2, noise: f32) -> f32 {
    let q = offset / radius;
    let rho = q.length();
    if rho < 0.5 {
        return (1. - rho) * radius.min_element();
    }
    let theta = q.y.atan2(q.x);
    let mut edge = 1.;
    let mut derivative = 0.;
    for (frequency, amplitude, phase) in [
        (2., 0.25, 0.7),
        (3., 0.28, -1.9),
        (5., 0.18, 2.5),
        (9., 0.14, 0.3),
        (16., 0.09, -2.1),
        (29., 0.06, 1.4),
    ] {
        let (s, c) = (frequency * theta + phase).sin_cos();
        edge += noise * amplitude * s;
        derivative += noise * frequency * amplitude * c;
    }
    let dir = q / rho;
    let grad = (dir - dir.perp() * (derivative / rho)) / radius;
    (edge - rho) / grad.length()
}

impl Puddle {
    pub(super) fn surface_z(&self) -> f32 {
        let [_, _, collar, lift] = Params::new(self).shore;
        collar + lift
    }

    /// Derive the temporary solver definition. The bed is relative to
    /// `surface_z - base_depth_m`; fill to a constant absolute head, with
    /// no elliptical pool multiplier or local-thickness override.
    #[must_use]
    pub fn water_config(&self) -> ShallowWaterConfig {
        let params = Params::new(self);
        let n = params.dims[0];
        let [ox, oy, dx, dy] = params.grid;
        let [depth, bank, collar, lift] = params.shore;
        let pitch = Vec2::new(dx, dy);
        let radius = Vec2::from(self.radius);
        let mut bed = Vec::with_capacity((n * n) as usize);
        for y in 0..n {
            for x in 0..n {
                let offset =
                    (Vec2::new(x as f32, y as f32) - Vec2::splat(0.5 * (n - 1) as f32)) * pitch;
                let d = distance(offset, radius, self.shape_noise);
                // Continue the slope above the head through the dry rim.
                // This also encodes its sub-cell contour in the fixed bed.
                bed.push(depth * (1. - d / bank).max(0.));
            }
        }
        let blood = self.preset == PuddlePreset::BloodPool;
        let sheet = CapillaryConfig {
            depth_m: depth,
            damping_s: if blood { 4.5 } else { 2.4 },
            density_kg_m3: if blood { 1060. } else { 1000. },
            sigma_n_m: if blood { 0.058 } else { 0.072 },
            viscosity: if blood { 0.0045 } else { 0.001 },
            yield_pa: 0.,
            ..Default::default()
        };
        ShallowWaterConfig {
            resolution: [n; 2],
            origin_xy: [ox, oy],
            size_xy: (pitch * n as f32).to_array(),
            surface_z: collar + lift,
            base_depth_m: depth,
            bed,
            capillary: Some(sheet),
            transport: Some(Transport::Pinned),
            sponge_border: false,
            substeps_per_frame: 1,
            ..Default::default()
        }
    }
}

pub(super) struct Basin {
    params: Params,
    uniform: Buffer,
    fields: Buffer,
    partials: Buffer,
    layout: wgpu::BindGroupLayout,
    kernels: [ComputePipeline; 4],
}

impl Basin {
    pub(super) fn new(
        ctx: &GpuContext,
        config: &Puddle,
        solver: &ShallowWaterSolver,
    ) -> FluidResult<Self> {
        config.validate()?;
        let params = Params::new(config);
        let cells = u64::from(params.dims[0] * params.dims[1]);
        if solver.rain_bed().size() != 4 * cells || solver.rain_wave()?.size() != 16 * cells {
            return Err(FluidError::InvalidConfig(
                "puddle and sheet resolutions differ".into(),
            ));
        }
        let device = &ctx.device;
        let make = |name, size, usage| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(name),
                size,
                usage,
                mapped_at_creation: false,
            })
        };
        let uniform = make(
            "basin parameters",
            size_of::<Params>() as u64,
            Usage::UNIFORM | Usage::COPY_DST,
        );
        let partials = make(
            "basin reduction",
            16 * u64::from(params.dims[2]),
            Usage::STORAGE,
        );
        let fields = make(
            "pinned render fields",
            32 * cells,
            Usage::STORAGE | Usage::COPY_SRC,
        );
        let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let label = Some("basin projection");
        let mut settings = storage(0, true);
        settings.ty = wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: None,
        };
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label,
            entries: &[
                settings,
                storage(1, true),
                storage(2, true),
                storage(3, false),
                storage(4, true),
                storage(5, false),
            ],
        });
        let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label,
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let module = ctx.create_shader("basin", crate::shaders::BASIN);
        let kernels = [
            "basin_reduce",
            "basin_mean",
            "basin_project",
            "basin_normals",
        ]
        .map(|name| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(name),
                layout: Some(&pl),
                module: &module,
                entry_point: Some(name),
                compilation_options: Default::default(),
                cache: None,
            })
        });
        if let Some(err) = pollster::block_on(scope.pop()) {
            return Err(FluidError::GpuExecution(format!("basin projection: {err}")));
        }
        Ok(Self {
            params,
            uniform,
            fields,
            partials,
            layout,
            kernels,
        })
    }

    pub(super) fn sample(
        &self,
        ctx: &GpuContext,
        solver: &ShallowWaterSolver,
        other: Option<(&ShallowWaterSolver, f32)>,
    ) -> FluidResult<Vec<[f32; 4]>> {
        let mut params = self.params;
        let a = solver.rain_wave()?;
        let b = if let Some((second, alpha)) = other {
            let b = second.rain_wave()?;
            if !(0.0..=1.).contains(&alpha) || a.size() != b.size() {
                return Err(FluidError::InvalidConfig(
                    "invalid puddle loop phase or resolution".into(),
                ));
            }
            // Variance-preserving crossfade. Select the endpoints exactly,
            // including at the seam where cos(pi/2) would round below zero.
            let (sin, cos) = (alpha * FRAC_PI_2).sin_cos();
            params.phase = if alpha == 1. {
                [0., 1., 1., 0.]
            } else {
                [cos, sin, alpha, 0.]
            };
            b
        } else {
            a
        };
        ctx.queue.write_buffer(&self.uniform, 0, bytes_of(&params));
        let group = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("basin time levels"),
            layout: &self.layout,
            entries: &[
                entry(0, &self.uniform),
                entry(1, a),
                entry(2, b),
                entry(3, &self.fields),
                entry(4, solver.rain_bed()),
                entry(5, &self.partials),
            ],
        });
        let mut enc = ctx.device.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_bind_group(0, &group, &[]);
            let blocks = params.dims[2];
            for (kernel, count) in self.kernels.iter().zip([blocks, 1, blocks, blocks]) {
                pass.set_pipeline(kernel);
                pass.dispatch_workgroups(count, 1, 1);
            }
        }
        ctx.queue.submit(Some(enc.finish()));
        ctx.read_buffer_typed(&self.fields, (2 * params.dims[0] * params.dims[1]) as usize)
    }
}

#[derive(Default)]
struct Footprint {
    mesh: FluidMesh,
    wet: Vec<f32>,
    thickness: Vec<f32>,
    height: Vec<f32>,
    foam: Vec<f32>,
    rim: Vec<f32>,
}

fn smooth(t: f32) -> f32 {
    let t = t.clamp(0., 1.);
    t * t * (3. - 2. * t)
}

impl Footprint {
    fn vertex(
        &mut self,
        xy: Vec2,
        bulk: [f32; 4],
        wave: [f32; 4],
        collar: f32,
        width: f32,
        bank: f32,
    ) -> u32 {
        let [h, nx, ny, bottom] = bulk;
        let [eta, speed, foam, d] = wave;
        let id = self.mesh.positions.len() as u32;
        let nz = (1. - nx * nx - ny * ny).max(0.).sqrt();
        self.mesh
            .positions
            .push(xy.extend((bottom + h + eta).max(collar)).to_array());
        self.mesh.normals.push([nx, ny, nz]);
        self.mesh.velocities.push([0., 0., speed]);
        self.height.push(eta);
        self.thickness.push((h + eta).max(0.));
        self.foam.push(foam);
        // The half-level is the waterline. Give the wet ground a dark
        // inner annulus and fade its coverage to zero at the outer cut.
        let (rim, wet) = if width == 0. {
            (0., 1.)
        } else if d >= 0. {
            (0.5 * (1. - smooth(d / (0.4 * bank))), 1.)
        } else {
            let t = -d / width;
            (0.5 + 0.5 * smooth(t), 1. - smooth(2. * t - 1.))
        };
        self.rim.push(rim);
        self.wet.push(wet);
        id
    }
}

/// The optical layer is a single upward interface over the road. Split the
/// two contour bands explicitly, even for a collar narrower than one cell,
/// and share edge crossings. No side walls or buried bottom faces are needed.
pub(super) fn surface(config: &Puddle, fields: &[[f32; 4]]) -> Surface {
    let started = Instant::now();
    let params = Params::new(config);
    let n = params.dims[0] as usize;
    let [ox, oy, dx, dy] = params.grid;
    let [_, bank, collar, _] = params.shore;
    let width = config.wet_rim_m;
    let (bulk, waves) = fields.split_at(n * n);
    let point = |i: usize| {
        Vec2::new(
            ox + (0.5 + (i % n) as f32) * dx,
            oy + (0.5 + (i / n) as f32) * dy,
        )
    };
    let distance = |i: usize| waves[i][3];
    let mut f = Footprint::default();
    let mut ids = vec![u32::MAX; n * n];
    for (i, id) in ids.iter_mut().enumerate() {
        if distance(i) >= -width {
            *id = f.vertex(point(i), bulk[i], waves[i], collar, width, bank);
        }
    }
    let mut crossings = BTreeMap::new();
    let levels = [-width, -0.5 * width, 0., f32::INFINITY];
    let first_band = if width == 0. { 2 } else { 0 };
    for y in 0..n - 1 {
        for x in 0..n - 1 {
            let i = y * n + x;
            let quad = [i, i + 1, i + n + 1, i + n];
            if quad.iter().all(|&j| distance(j) < -width) {
                continue;
            }
            f.mesh.active_cells += 1;
            if quad.iter().all(|&j| distance(j) >= 0.) {
                let [a, b, c, d] = quad.map(|j| ids[j]);
                f.mesh.indices.extend([a, b, c, a, c, d]);
                continue;
            }
            for tri in [[i, i + 1, i + n + 1], [i, i + n + 1, i + n]] {
                let ds = tri.map(distance);
                for band in first_band..3 {
                    let (lo, hi) = (levels[band], levels[band + 1]);
                    if ds.iter().all(|&d| d < lo) || ds.iter().all(|&d| d >= hi) {
                        continue;
                    }
                    // Walk the CCW triangle, adding both intersections in
                    // traversal order if this edge spans the entire band.
                    let mut polygon = [0; 5];
                    let mut count = 0;
                    for k in 0..3 {
                        let (a, b) = (tri[k], tri[(k + 1) % 3]);
                        let (da, db) = (distance(a), distance(b));
                        if (lo..=hi).contains(&da) {
                            polygon[count] = ids[a];
                            count += 1;
                        }
                        let cuts = if da < db {
                            [band, band + 1]
                        } else {
                            [band + 1, band]
                        };
                        for level in cuts {
                            let d = levels[level];
                            if !(d > da.min(db) && d < da.max(db)) {
                                continue;
                            }
                            let key = (a.min(b), a.max(b), level);
                            polygon[count] = *crossings.entry(key).or_insert_with(|| {
                                let xy = point(a).lerp(point(b), (d - da) / (db - da));
                                f.vertex(
                                    xy,
                                    [0., 0., 0., collar],
                                    [0., 0., 0., d],
                                    collar,
                                    width,
                                    bank,
                                )
                            });
                            count += 1;
                        }
                    }
                    for k in 2..count {
                        f.mesh
                            .indices
                            .extend([polygon[0], polygon[k - 1], polygon[k]]);
                    }
                }
            }
        }
    }
    f.mesh.extract_ms = started.elapsed().as_secs_f64() * 1000.;
    Surface {
        mesh: f.mesh,
        scalars: vec![
            ("height", f.height),
            ("foam", f.foam),
            ("thickness", f.thickness),
            ("wet_mask", f.wet),
            ("rain_rim", f.rim),
        ],
    }
}
