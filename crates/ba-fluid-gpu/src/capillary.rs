//! Independent gravity-capillary ripple sheet on a moving or pinned film.
//! The wave state is optical displacement, never a second volume source.
//! Only rain and explicit drop volume deposit into the mobile layer.
use crate::{
    FluidError, FluidResult,
    collider::{Collider, ColliderShape},
    gpu_context::GpuContext,
};
use bytemuck::{Pod, Zeroable, bytes_of, cast_slice};
use glam::{Vec2, Vec3};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Pool {
    pub center: [f32; 2],
    pub radii: [f32; 2],
    /// Optional local depth (m) added inside the pool ellipse on top of
    /// `local_depth_m` (0 starts dry outside the pool).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub depth_m: Option<f32>,
}
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Grout {
    pub spacing: [f32; 2],
    #[serde(default)]
    pub offset: [f32; 2],
    pub width_m: f32,
    pub depth_m: f32,
}
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Drop {
    /// One-based step including preroll.
    pub frame: u32,
    pub center: [f32; 2],
    pub radius_m: f32,
    pub impulse_m_s: f32,
    #[serde(default)]
    pub volume_ml: f32,
}
fn default_drop_radius_m() -> f32 {
    0.002
}
fn default_rain_frame() -> u32 {
    1
}

/// Inclusive solver frames including preroll; SI drop radius.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Rain {
    #[serde(default)]
    pub rate_mm_hr: f32,
    /// Optional total rainfall depth (mm) distributed evenly across
    /// `start_frame..=end_frame`. Mutually exclusive with a nonzero `rate_mm_hr`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub total_depth_mm: Option<f32>,
    #[serde(default = "default_drop_radius_m")]
    pub drop_radius_m: f32,
    #[serde(default)]
    pub seed: u64,
    #[serde(default = "default_rain_frame")]
    pub start_frame: u32,
    #[serde(default = "default_rain_frame")]
    pub end_frame: u32,
}
impl Rain {
    fn deposit(&self, grid: Grid, frame: u32, dt: f32, target: &mut [[f32; 4]]) -> FluidResult<()> {
        let (dx, dy) = grid.pitch;
        let extent = Vec2::new(dx * grid.dims[0] as f32, dy * grid.dims[1] as f32);
        let (volume, uniform_depth) = if let Some(total_mm) = self.total_depth_mm {
            let span = f64::from(self.end_frame - self.start_frame + 1);
            let depth_m = (f64::from(total_mm) / 1000.0) / span;
            let vol = (depth_m * f64::from(extent.x) * f64::from(extent.y)) as f32;
            (vol, Some(depth_m as f32))
        } else {
            (self.rate_mm_hr * dt / 3_600_000. * extent.x * extent.y, None)
        };
        // Super-drops bound the work for mist. Preserve the integrated
        // frame volume even for clipped impacts and very light rain.
        let r = self.drop_radius_m;
        let sphere = 4. * std::f32::consts::PI / 3. * r.powi(3);
        let samples = (extent.x * extent.y / r.max(dx.max(dy)).powi(2)).ceil() as usize;
        let mut seed = self.seed ^ (u64::from(frame) << 32);
        let mut uniform = || {
            seed = seed.wrapping_add(0x9e3779b97f4a7c15);
            let mut z = seed;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
            ((z ^ (z >> 31)) >> 40) as f32 / 16777216.
        };
        // Heavy fast-forward storm steps (`total_depth_mm`) can represent tens of
        // thousands of physical drops per step. Deposit the exact uniform depth
        // directly so large grids stay smooth and conserve volume to machine
        // precision, then add zero-mass ripple kicks.
        if let Some(depth_m) = uniform_depth
            && volume / sphere > 16384.0
        {
            for cell in target.iter_mut() {
                cell[0] += depth_m;
            }
            let kicks = samples.max(2);
            for _ in 0..kicks {
                let center = Vec2::from(grid.origin) + extent * Vec2::new(uniform(), uniform());
                grid.splat(target, center, r, 0.0, -0.05)?;
            }
            return Ok(());
        }
        let n = ((volume / sphere).ceil() as usize).clamp(2, samples.max(2));
        for _ in 0..n {
            let center = Vec2::from(grid.origin) + extent * Vec2::new(uniform(), uniform());
            let represented = volume / n as f32;
            // A fractional drop has only the corresponding fraction of the
            // nominal momentum. Never inject a finite kick at vanishing rain.
            grid.splat(
                target,
                center,
                r,
                represented,
                -0.05 * (represented / sphere).min(1.),
            )?;
        }
        Ok(())
    }
}
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct CapillaryConfig {
    /// Optional elliptical fill. Otherwise use the layer's normal initial state.
    pub pool: Option<Pool>,
    pub grout: Option<Grout>,
    /// Additional signed bed heights in metres, one per cell (row major).
    pub bed: Vec<f32>,
    pub drops: Vec<Drop>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub rain: Option<Rain>,
    /// Initial thickness relative to the local bed. Zero starts dry.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub local_depth_m: Option<f32>,
    /// Id of a keyed, upright box in the solver (XY chart).
    pub driver: Option<String>,
    pub sigma_n_m: f32,
    pub density_kg_m3: f32,
    pub depth_m: f32,
    pub damping_s: f32,
    /// Dynamic viscosity for short-wave damping (Pa s).
    pub viscosity: f32,
    pub yield_pa: f32,
    pub wake_gain: f32,
}
impl Default for CapillaryConfig {
    fn default() -> Self {
        Self {
            pool: None,
            grout: None,
            bed: vec![],
            drops: vec![],
            rain: None,
            local_depth_m: None,
            driver: None,
            sigma_n_m: 0.058,
            density_kg_m3: 1060.,
            depth_m: 0.0018,
            damping_s: 3.5,
            viscosity: 0.0045,
            yield_pa: 1.3,
            wake_gain: 4.0,
        }
    }
}
impl CapillaryConfig {
    pub(crate) fn issues(&self, res: [u32; 2], errors: &mut Vec<String>) {
        let mut check = |ok: bool, why: &str| {
            if !ok {
                errors.push(format!("capillary.{why}"));
            }
        };
        let cells = u64::from(res[0]) * u64::from(res[1]);
        check(
            res[0] > 0 && res[1] > 0 && cells <= u64::from(u32::MAX),
            "resolution must be nonzero and fit u32 cell addressing",
        );
        check(
            self.bed.is_empty()
                || (self.bed.len() as u64 == u64::from(res[0]) * u64::from(res[1])
                    && self.bed.iter().all(|h| h.is_finite())),
            "bed needs one finite height per cell",
        );
        if let Some(p) = &self.pool {
            check(
                Vec2::from(p.center).is_finite(),
                "pool.center must be finite",
            );
            check(
                p.radii.into_iter().all(|r| (0.0001..=1000.).contains(&r)),
                "pool.radii must be in 0.0001..=1000 m",
            );
            check(
                p.depth_m.is_none_or(|h| h.is_finite() && h >= 0.),
                "pool.depth_m must be finite and nonnegative",
            );
        }
        if let Some(g) = &self.grout {
            check(
                g.spacing
                    .into_iter()
                    .all(|s| s.is_finite() && s > g.width_m),
                "grout.spacing must exceed width",
            );
            check(
                Vec2::from(g.offset).is_finite(),
                "grout.offset must be finite",
            );
            check(
                (0.0001..=1.).contains(&g.width_m),
                "grout.width_m must be in 0.0001..=1",
            );
            check(
                (0.0..=0.25).contains(&g.depth_m),
                "grout.depth_m must be in 0..=0.25",
            );
        }
        let mut last = 0;
        for (i, drop) in self.drops.iter().enumerate() {
            check(
                drop.frame > 0 && drop.frame >= last,
                &format!("drops[{i}].frame must be positive and nondecreasing"),
            );
            check(
                Vec2::from(drop.center).is_finite(),
                &format!("drops[{i}].center must be finite"),
            );
            check(
                (0.0001..=10.).contains(&drop.radius_m),
                &format!("drops[{i}].radius_m must be in 0.0001..=10"),
            );
            check(
                drop.impulse_m_s.abs() <= 5.,
                &format!("drops[{i}].impulse_m_s must be in -5..=5"),
            );
            check(
                (0.0..=10000.).contains(&drop.volume_ml),
                &format!("drops[{i}].volume_ml must be in 0..=10000"),
            );
            last = drop.frame;
        }
        if let Some(r) = &self.rain {
            if let Some(total_mm) = r.total_depth_mm {
                check(
                    r.rate_mm_hr == 0.,
                    "rain.total_depth_mm conflicts with rate_mm_hr",
                );
                check(
                    total_mm.is_finite() && total_mm > 0. && total_mm <= 5000.,
                    "rain.total_depth_mm must be in (0, 5000] mm",
                );
            } else {
                check(
                    r.rate_mm_hr.is_finite() && r.rate_mm_hr > 0.,
                    "rain.rate_mm_hr must be finite and positive",
                );
            }
            check(
                (0.00001..=10.).contains(&r.drop_radius_m),
                "rain.drop_radius_m must be in 0.00001..=10",
            );
            check(r.start_frame > 0, "rain.start_frame must be positive");
            check(
                r.end_frame >= r.start_frame,
                "rain.end_frame precedes start_frame",
            );
        }
        check(
            self.local_depth_m.is_none_or(|h| h.is_finite() && h >= 0.),
            "local_depth_m must be finite and nonnegative",
        );
        for (name, x, lo, hi) in [
            ("sigma_n_m", self.sigma_n_m, 0., 2.),
            ("density_kg_m3", self.density_kg_m3, 1., 10000.),
            ("depth_m", self.depth_m, 0.00001, 0.1),
            ("damping_s", self.damping_s, 0., 1000.),
            ("viscosity", self.viscosity, 0., 1000.),
            ("yield_pa", self.yield_pa, 0., 10000.),
            ("wake_gain", self.wake_gain, 0., 100.),
        ] {
            check(
                (lo..=hi).contains(&x),
                &format!("{name} must be in {lo}..={hi}"),
            );
        }
    }
    pub(crate) fn bed_z(&self, p: Vec2, i: usize) -> f32 {
        let mut z = self.bed.get(i).copied().unwrap_or(0.);
        if let Some(g) = &self.grout {
            let pitch = Vec2::from(g.spacing);
            let q = (p - Vec2::from(g.offset)) / pitch;
            let dist = ((q - q.round()) * pitch).abs().min_element();
            let t = (2. * dist / g.width_m).clamp(0., 1.);
            z -= g.depth_m * (1. - t * t * (3. - 2. * t));
        }
        z
    }

    // depth_m also sets the ripple dispersion scale. Its default is not a fill request.
    // The script parser normalizes explicit pool depths (even the default) to local_depth_m.
    fn local_fill(&self, has_bed: bool) -> Option<f32> {
        self.local_depth_m.or_else(|| {
            (self.pool.is_some() && has_bed && self.depth_m != Self::default().depth_m)
                .then_some(self.depth_m)
        })
    }

    pub(crate) fn head_filled_pool(&self, layer_bed: &[f32]) -> bool {
        let has_bed = !self.bed.is_empty() || !layer_bed.is_empty();
        let has_pool_depth = self.pool.as_ref().is_some_and(|p| p.depth_m.is_some());
        self.pool.is_some() && has_bed && !has_pool_depth && self.local_fill(has_bed).is_none()
    }

    pub(crate) fn fill(&self, p: Vec2, head: f32, bed: f32) -> f32 {
        let wet = if let Some(pool) = &self.pool {
            let d = ((p - Vec2::from(pool.center)) / Vec2::from(pool.radii)).length();
            let a = ((1. - d) / 0.09).clamp(0., 1.);
            a * a * (3. - 2. * a)
        } else {
            1.0
        };
        if let Some(pool_depth) = self.pool.as_ref().and_then(|pool| pool.depth_m) {
            return self.local_depth_m.unwrap_or(0.) + wet * pool_depth;
        }
        wet * self
            .local_fill(!self.bed.is_empty())
            .unwrap_or_else(|| (head - bed).max(0.))
    }
}

#[repr(C)]
#[derive(Clone, Copy, Default, Pod, Zeroable)]
struct Uniforms {
    dims: [u32; 4],
    grid: [f32; 4],
    physics: [f32; 4],
    time: [f32; 4],
    body: [f32; 4],
    tool: [f32; 4],
    motion: [f32; 4],
    kick: [f32; 4],
}

// Fixed-step thin films precompute up to 256 poses; adaptive shallow
// water needs only one end pose and samples the GPU clock at each step.
const POSE_STRIDE: u32 = 256;

struct Waves {
    chart: Grid,
    uniform: wgpu::Buffer,
    states: [wgpu::Buffer; 2],
    groups: Vec<wgpu::BindGroup>,
    drive: wgpu::ComputePipeline,
    lap: wgpu::ComputePipeline,
    advance: wgpu::ComputePipeline,
    phase: usize,
    params: Uniforms,
    frame: u32,
    bulk_steps: u32,
}

pub(crate) struct Sheet {
    pub bed: wgpu::Buffer,
    pub force: wgpu::Buffer,
    waves: Option<Waves>,
}

pub(crate) enum Forcing<'a> {
    Scene(&'a [Collider]),
    /// Precipitation already populated `Sheet::force` on the GPU.
    Rain,
}

pub(crate) fn storage(binding: u32, read_only: bool) -> wgpu::BindGroupLayoutEntry {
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
pub(crate) fn entry(binding: u32, b: &wgpu::Buffer) -> wgpu::BindGroupEntry<'_> {
    wgpu::BindGroupEntry {
        binding,
        resource: b.as_entire_binding(),
    }
}

#[derive(Clone, Copy)]
pub(crate) struct Grid {
    pub dims: [u32; 2],
    pub origin: [f32; 2],
    pub pitch: (f32, f32),
    pub film: bool,
    pub plane_origin: [f32; 3],
    pub gravity: f32,
    pub u: [f32; 3],
    pub v: [f32; 3],
}

impl Grid {
    // Accumulate only inside each footprint. Normalize the clipped Gaussian;
    // kicks without an explicit volume add exactly zero mass.
    fn splat(
        self,
        target: &mut [[f32; 4]],
        center: Vec2,
        radius: f32,
        volume: f32,
        impulse: f32,
    ) -> FluidResult<()> {
        let (dx, dy) = self.pitch;
        let r = radius.max(dx.max(dy));
        let extent = |axis: usize, pitch: f32| {
            let c = center[axis] - self.origin[axis];
            (((c - 3. * r) / pitch).floor() as u32)
                ..(((c + 3. * r) / pitch).ceil() as u32).min(self.dims[axis])
        };
        let visit = |sample: &mut dyn FnMut(usize, f32, f32)| {
            for y in extent(1, dy) {
                for x in extent(0, dx) {
                    let i = (y * self.dims[0] + x) as usize;
                    let d = ((self.position(i) - center) / r).length_squared();
                    if d < 9. {
                        sample(i, d, (-d).exp());
                    }
                }
            }
        };
        let mut sum = 0.0f64;
        visit(&mut |_, _, w| sum += f64::from(w));
        if sum == 0. {
            return Err(FluidError::InvalidConfig(
                "capillary drop outside grid".into(),
            ));
        }
        let scale = volume / (sum as f32 * dx * dy);
        visit(&mut |i, d, w| {
            target[i][0] += scale * w;
            target[i][1] += impulse * (1. - d) * w;
        });
        Ok(())
    }

    pub fn position(self, i: usize) -> Vec2 {
        let nx = self.dims[0] as usize;
        Vec2::from(self.origin)
            + Vec2::new((i % nx) as f32 + 0.5, (i / nx) as f32 + 0.5) * Vec2::from(self.pitch)
    }
}

impl Sheet {
    pub fn new(
        ctx: &GpuContext,
        cfg: Option<&CapillaryConfig>,
        grid: Grid,
        bulk: [&wgpu::Buffer; 2],
    ) -> FluidResult<Self> {
        Self::with_clock(ctx, cfg, grid, bulk, None)
    }

    pub fn with_clock(
        ctx: &GpuContext,
        cfg: Option<&CapillaryConfig>,
        grid: Grid,
        bulk: [&wgpu::Buffer; 2],
        clock: Option<&wgpu::Buffer>,
    ) -> FluidResult<Self> {
        let device = &ctx.device;
        let [x, y] = grid.dims;
        let count = if cfg.is_some() {
            u64::from(
                x.checked_mul(y)
                    .ok_or_else(|| FluidError::InvalidConfig("capillary cell count overflow".into()))?,
            )
        } else {
            1
        };
        let limits = device.limits();
        let binding_limit = limits
            .max_storage_buffer_binding_size
            .min(limits.max_buffer_size);
        let state_bytes = count.checked_mul(16).ok_or(FluidError::BufferOverflow {
            kind: "capillary sheet state",
            needed: u64::MAX,
            capacity: binding_limit,
        })?;
        if state_bytes > binding_limit {
            return Err(FluidError::BufferOverflow {
                kind: "capillary sheet state",
                needed: state_bytes,
                capacity: binding_limit,
            });
        }
        let make = |label, bytes| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: bytes,
                usage: wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_DST
                    | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            })
        };
        let bed = make("film bed", 4 * count);
        let force = make("film forcing", state_bytes);
        let Some(cfg) = cfg else {
            return Ok(Self {
                bed,
                force,
                waves: None,
            });
        };
        let heights: Vec<f32> = (0..count as usize)
            .map(|i| cfg.bed_z(grid.position(i), i))
            .collect();
        ctx.queue.write_buffer(&bed, 0, cast_slice(&heights));
        let states = [
            make("capillary A", state_bytes),
            make("capillary B", state_bytes),
        ];
        let carry = make("sub-ULP precipitation", 4 * count);
        let laplacian = make("capillary Laplacian", 4 * count);
        let uniform = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("capillary parameters"),
            size: u64::from(POSE_STRIDE) * 256,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("capillary sheet"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: true,
                        min_binding_size: None,
                    },
                    count: None,
                },
                storage(1, false),
                storage(2, false),
                storage(3, false),
                storage(4, false),
                storage(5, true),
                storage(6, false),
                storage(7, false),
                storage(8, true),
            ],
        });
        let mut groups = vec![];
        for field in bulk {
            for phase in 0..2 {
                groups.push(device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("capillary time levels"),
                    layout: &layout,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                                buffer: &uniform,
                                offset: 0,
                                size: wgpu::BufferSize::new(size_of::<Uniforms>() as u64),
                            }),
                        },
                        entry(1, field),
                        entry(2, &states[phase]),
                        entry(3, &states[1 - phase]),
                        entry(4, &laplacian),
                        entry(5, &bed),
                        entry(6, &force),
                        entry(7, &carry),
                        // Fixed-step films ignore the clock; bind an existing
                        // read-only resource rather than allocating a dummy.
                        entry(8, clock.unwrap_or(&bed)),
                    ],
                }));
            }
        }
        let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let module = ctx.create_shader("capillary", crate::shaders::CAPILLARY);
        let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("capillary"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let pipeline = |name| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(name),
                layout: Some(&pl),
                module: &module,
                entry_point: Some(name),
                compilation_options: Default::default(),
                cache: None,
            })
        };
        let [ox, oy] = grid.origin;
        let (dx, dy) = grid.pitch;
        let params = Uniforms {
            dims: [x, y, u32::from(grid.film), 0],
            grid: [ox, oy, dx, dy],
            physics: [
                grid.gravity,
                cfg.sigma_n_m / cfg.density_kg_m3,
                cfg.depth_m,
                cfg.damping_s,
            ],
            time: [0., 0., 0., cfg.wake_gain],
            ..Default::default()
        };
        let waves = Waves {
            chart: grid,
            uniform,
            states,
            groups,
            drive: pipeline("drive_sheet"),
            lap: pipeline("sheet_laplacian"),
            advance: pipeline("step_sheet"),
            phase: 0,
            frame: 0,
            bulk_steps: 1,
            params,
        };
        if let Some(e) = pollster::block_on(scope.pop()) {
            return Err(FluidError::GpuExecution(format!(
                "capillary shader validation failed: {e}"
            )));
        }
        Ok(Self {
            bed,
            force,
            waves: Some(waves),
        })
    }

    pub fn prepare(
        &mut self,
        ctx: &GpuContext,
        cfg: Option<&CapillaryConfig>,
        dt: f32,
        substeps: u32,
        forcing: Forcing<'_>,
        driver_frame: Option<u32>,
    ) -> FluidResult<()> {
        // Only pose zero consumes a deposit. A rain receiver must not
        // overwrite the GPU payload with scene drops or a moving driver.
        let (colliders, kick): (&[Collider], f32) = match forcing {
            Forcing::Scene(colliders) => (colliders, 0.),
            Forcing::Rain => {
                if cfg.is_none_or(|c| c.driver.is_some() || c.rain.is_some() || !c.drops.is_empty())
                {
                    return Err(FluidError::InvalidConfig(
                        "rain requires a capillary sheet without a driver, rain or drops".into(),
                    ));
                }
                (&[], 1.)
            }
        };
        let (Some(w), Some(cfg)) = (&mut self.waves, cfg) else {
            return Ok(());
        };
        let p = &mut w.params;
        let [_, _, dx, dy] = p.grid;
        // Highest eigenvalue of -Lap and the dispersive fourth-order
        // term determine the stability interval, independently of bulk CFL.
        let k = 4. * (dx.recip().powi(2) + dy.recip().powi(2));
        let omega = (p.physics[2] * k * (p.physics[0] + p.physics[1] * k)).sqrt();
        let steps = (dt * omega / 1.5).ceil().max(1.) as u32;
        if !dt.is_finite() || dt <= 0. || steps > 256 {
            return Err(FluidError::InvalidConfig(
                "capillary CFL: use a higher fps or larger spacing".into(),
            ));
        }
        // A moving contact drives both layers on the bulk clock. Drop-only
        // sheets keep their independent CFL cadence and single injection.
        w.bulk_steps = substeps;
        let drives = if cfg.driver.is_some() { substeps } else { 1 };
        p.dims[3] = steps.div_ceil(drives);
        p.time[1] = dt / drives as f32;
        p.time[0] = p.time[1] / p.dims[3] as f32;
        p.kick = [kick, 2. * cfg.viscosity / cfg.density_kg_m3, 0., 0.];
        let frame = w.frame + 1;
        let start = cfg.drops.partition_point(|d| d.frame < frame);
        let end = cfg.drops.partition_point(|d| d.frame <= frame);
        let rain = cfg
            .rain
            .as_ref()
            .filter(|r| (r.start_frame..=r.end_frame).contains(&frame));
        if start < end || rain.is_some() {
            let mut deposits = vec![[0.; 4]; (p.dims[0] * p.dims[1]) as usize];
            for drop in &cfg.drops[start..end] {
                w.chart.splat(
                    &mut deposits,
                    drop.center.into(),
                    drop.radius_m,
                    drop.volume_ml * 1e-6,
                    drop.impulse_m_s,
                )?;
            }
            if let Some(rain) = rain {
                rain.deposit(w.chart, frame, dt, &mut deposits)?;
            }
            // drive_sheet consumes this once before reusing the same
            // storage for moving-body forces on subsequent substeps.
            ctx.queue
                .write_buffer(&self.force, 0, cast_slice(&deposits));
            p.kick[0] = 1.;
        }
        if let Some(id) = &cfg.driver {
            let mut matches = colliders.iter().filter(|c| c.enabled && c.id == *id);
            let Some(c) = matches.next() else {
                return Err(FluidError::InvalidConfig(format!(
                    "capillary.driver: missing collider '{id}'"
                )));
            };
            let ColliderShape::Box {
                center,
                half_extents,
            } = c.shape
            else {
                return Err(FluidError::InvalidConfig(
                    "capillary.driver must be a Box".into(),
                ));
            };
            let pose_time = f64::from(driver_frame.unwrap_or(frame));
            let pose = c.pose(pose_time, dt);
            let u0 = Vec3::from(w.chart.u).normalize();
            let v0 = Vec3::from(w.chart.v).normalize();
            let local = glam::Mat3::from_cols(u0, v0, u0.cross(v0)).transpose();
            if matches.next().is_some() || (local * (pose.rotation * Vec3::Z)).z < 0.99999 {
                return Err(FluidError::InvalidConfig(
                    "capillary.driver must identify one upright box".into(),
                ));
            }
            let world = pose.world(center.into());
            let centre = local * (world - Vec3::from(w.chart.plane_origin));
            let u = local * (pose.rotation * Vec3::X);
            let velocity = local * pose.velocity(world);
            p.body = [centre.x, centre.y, u.x, u.y];
            p.tool = [
                half_extents[0],
                half_extents[1],
                centre.z - half_extents[2],
                (local * pose.angular_velocity).z,
            ];
            p.motion = [velocity.x, velocity.y, 1., velocity.z];
        }
        w.frame = frame;
        let poses = if w.chart.film { drives } else { 1 };
        let mut records = vec![[0u8; POSE_STRIDE as usize]; poses as usize];
        for (i, record) in records.iter_mut().enumerate() {
            // Keyframe interpolation is linear with constant angular velocity
            // between consecutive integer frames. Time runs back from the end.
            p.time[2] = (poses - 1 - i as u32) as f32 * p.time[1];
            record[..size_of::<Uniforms>()].copy_from_slice(bytes_of(p));
            p.kick[0] = 0.;
        }
        ctx.queue.write_buffer(&w.uniform, 0, cast_slice(&records));
        Ok(())
    }

    pub fn drive(&self, pass: &mut wgpu::ComputePass<'_>, a: bool, wg: u32, step: u32) {
        if let Some(w) = &self.waves {
            if step != 0 && w.params.motion[2] == 0. {
                return;
            }
            let step = if w.chart.film { step } else { 0 };
            pass.set_pipeline(&w.drive);
            pass.set_bind_group(
                0,
                &w.groups[usize::from(!a) * 2 + w.phase],
                &[step * POSE_STRIDE],
            );
            dispatch_sheet(pass, wg);
        }
    }
    pub fn advance(&mut self, pass: &mut wgpu::ComputePass<'_>, a: bool, wg: u32, step: u32) {
        if let Some(w) = &mut self.waves {
            let step = if w.params.motion[2] == 0. {
                if step + 1 != w.bulk_steps {
                    return;
                }
                0
            } else if w.chart.film {
                step
            } else {
                0
            };
            for _ in 0..w.params.dims[3] {
                pass.set_pipeline(&w.lap);
                pass.set_bind_group(
                    0,
                    &w.groups[usize::from(!a) * 2 + w.phase],
                    &[step * POSE_STRIDE],
                );
                dispatch_sheet(pass, wg);
                pass.set_pipeline(&w.advance);
                dispatch_sheet(pass, wg);
                w.phase = 1 - w.phase;
            }
        }
    }
    /// Completed solver steps recorded on the capillary sheet (including warmup).
    pub(crate) fn frame(&self) -> u32 {
        self.waves.as_ref().map_or(0, |w| w.frame)
    }

    /// A pinned receiver samples the live time level without a host round trip.
    pub(crate) fn wave_front(&self) -> FluidResult<&wgpu::Buffer> {
        self.waves
            .as_ref()
            .map(|w| &w.states[w.phase])
            .ok_or_else(|| {
                FluidError::InvalidConfig("pinned rain requires a capillary sheet".into())
            })
    }

    pub fn read(&self, ctx: &GpuContext) -> FluidResult<Vec<[f32; 4]>> {
        if let Some(w) = &self.waves {
            ctx.read_buffer_typed(
                &w.states[w.phase],
                (w.params.dims[0] * w.params.dims[1]) as usize,
            )
        } else {
            Ok(vec![])
        }
    }
}

/// Contour only the bulk depth; perturbing this test with a ringing
/// height field makes the shore flicker. Filter *surface elevation*
/// rather than depth so submerged tile joints do not emboss the pool.
pub(crate) fn surface(
    patch: &crate::thin_film::ThinFilmConfig,
    fields: &[[f32; 4]],
    cutoff: f32,
    scale: f32,
    water: Option<(f32, bool)>,
) -> crate::sequence::Surface {
    let started = std::time::Instant::now();
    let [nx, ny] = patch.resolution.map(|n| n as usize);
    let base = water.map(|(depth, _)| depth);
    let (bulk, ripples) = fields.split_at(nx * ny);
    let mobile: Vec<_> = bulk
        .iter()
        .enumerate()
        .map(|(i, &[h, q, r, mask])| {
            if base.is_none() {
                return [h, q, r, mask];
            }
            if matches!(water, Some((_, false))) {
                return [h, q, r, (h * 3500.).clamp(0., 1.)];
            }
            let left = if i.is_multiple_of(nx) {
                0.
            } else {
                bulk[i - 1][1]
            };
            let bottom = if i < nx { 0. } else { bulk[i - nx][2] };
            [
                h,
                0.5 * (q + left),
                0.5 * (r + bottom),
                (h * 3500.).clamp(0., 1.),
            ]
        })
        .collect();
    let film = crate::thin_film::ThinFilmConfig {
        capillary: None,
        ..patch.clone()
    };
    let mut s = film.surface(&mobile, cutoff, scale);
    let pitch = Vec2::from(patch.cell_size());
    let origin = Vec3::from(patch.origin);
    let u = Vec3::from(patch.tangent_u).normalize();
    let v = Vec3::from(patch.tangent_v).normalize();
    let n = u.cross(v).normalize();
    let index = |x: i32, y: i32| {
        x.clamp(0, nx as i32 - 1) as usize + nx * y.clamp(0, ny as i32 - 1) as usize
    };
    let mut heights = Vec::with_capacity(nx * ny);
    for (i, cell) in mobile.iter().enumerate() {
        let x = (i % nx) as i32;
        let y = (i / nx) as i32;
        let eta = |i: usize| mobile[i][0] * scale + ripples[i][3];
        let mut sum = 4. * eta(i);
        let mut weight = 4.;
        for j in [
            index(x - 1, y),
            index(x + 1, y),
            index(x, y - 1),
            index(x, y + 1),
        ] {
            if mobile[j][0] > cutoff {
                sum += eta(j);
                weight += 1.;
            }
        }
        heights.push(if cell[0] > cutoff {
            sum / weight + ripples[i][0]
        } else {
            ripples[i][3]
        });
    }
    let mut wave = Vec::with_capacity(s.mesh.vertex_count());
    let mut foam = Vec::with_capacity(s.mesh.vertex_count());
    let mut z = Vec::with_capacity(s.mesh.vertex_count());
    let mut bed = Vec::with_capacity(s.mesh.vertex_count());
    for (k, pair) in s
        .mesh
        .positions
        .as_chunks_mut::<2>()
        .0
        .iter_mut()
        .enumerate()
    {
        let point = Vec3::from(pair[1]);
        let r = point - origin;
        let grid = Vec2::new(r.dot(u), r.dot(v)) / pitch - 0.5;
        let [x, y] = grid.floor().as_ivec2().to_array();
        let t = grid - grid.floor();
        let read = |a: i32, b: i32| {
            let i = index(a, b);
            let grad = Vec2::new(
                heights[index(a + 1, b)] - heights[index(a - 1, b)],
                heights[index(a, b + 1)] - heights[index(a, b - 1)],
            ) / (2. * pitch);
            glam::Vec4::new(heights[i], grad.x, grad.y, ripples[i][3])
        };
        let q = read(x, y)
            .lerp(read(x + 1, y), t.x)
            .lerp(read(x, y + 1).lerp(read(x + 1, y + 1), t.x), t.y);
        let raw = |a, b| glam::Vec4::from(ripples[index(a, b)]);
        let a = raw(x, y)
            .lerp(raw(x + 1, y), t.x)
            .lerp(raw(x, y + 1).lerp(raw(x + 1, y + 1), t.x), t.y);
        let h = s.scalars[0].1[2 * k];
        let coverage = (h / cutoff.max(0.00008)).clamp(0., 1.);
        let tail = (Vec3::from(pair[0]) - point).dot(n).max(1e-6);
        let height = tail + coverage * ((q.x - q.w).max(1e-6) - tail);
        let foot = point + n * (q.w + 0.000035);
        *pair = [(foot + height * n).to_array(), foot.to_array()];
        s.mesh.normals[k * 2] = (n - u * q.y - v * q.z).normalize().to_array();
        s.mesh.velocities[k * 2] = (Vec3::from(s.mesh.velocities[k * 2]) + n * a.y).to_array();
        wave.extend([a.x, 0.]);
        foam.extend([a.z, 0.]);
        bed.extend([q.w; 2]);
        z.extend([q.w + height - base.unwrap_or(0.), q.w - base.unwrap_or(0.)]);
    }
    if base.is_some() {
        s.scalars.insert(0, ("height", z));
        s.scalars.insert(1, ("foam", foam));
    } else {
        s.scalars.push(("foam", foam));
    }
    s.scalars.push(("capillary", wave));
    s.scalars.push(("bed", bed));
    s.mesh.extract_ms = started.elapsed().as_secs_f64() * 1000.;
    s
}

// 4096² cells at 128 lanes require 131072 groups. All sheet entry
// points flatten the two-dimensional launch and guard their tail.
pub(crate) fn dispatch_sheet(pass: &mut wgpu::ComputePass<'_>, groups: u32) {
    let rows = groups.div_ceil(65535).max(1);
    pass.dispatch_workgroups(groups.div_ceil(rows), rows, 1);
}

#[test]
fn pool_masks_head_unless_filled_locally() {
    let mut cap = CapillaryConfig {
        pool: Some(Pool {
            center: [0.; 2],
            radii: [1.; 2],
            depth_m: None,
        }),
        bed: vec![-0.003, 0.04],
        ..Default::default()
    };
    let head = 0.0011;
    for &bed in &cap.bed {
        assert_eq!(cap.fill(Vec2::ZERO, head, bed), (head - bed).max(0.));
    }
    for depth in [0., 0.0015, 0.002] {
        cap.local_depth_m = Some(depth);
        for &bed in &cap.bed {
            assert_eq!(cap.fill(Vec2::ZERO, head, bed), depth);
            assert_eq!(cap.fill(Vec2::ONE, head, bed), 0.);
        }
    }
}
