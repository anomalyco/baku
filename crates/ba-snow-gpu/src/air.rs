//! Everything airborne: wind, falling crystals and powder torn off the snow.
use bytemuck::{Pod, Zeroable};
use glam::Vec3;
use wgpu::{Buffer, BufferUsages as Usage};

use crate::{
    AirborneSnow, SnowError, SnowResult, SnowSolver,
    gpu::{Access, Kernel, shader, storage},
    solver::{COLLIDER, COMMON, Slot},
    wind::Wind,
};

/// Moving air around the scene's solids.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WindConfig {
    /// Mean wind, m/s.
    pub velocity: [f32; 3],
    /// Relative strength of slow gusts, 0..1.
    pub gust: f32,
    /// Speed of unresolved eddies, m/s.
    pub turbulence: f32,
    /// Size of the largest unresolved eddies, metres.
    pub eddy: f32,
    /// Air grid cell, metres; 0 picks one from the bounds.
    pub cell: f32,
    pub seed: u32,
}

impl Default for WindConfig {
    fn default() -> Self {
        Self {
            velocity: [0.0; 3],
            gust: 0.25,
            turbulence: 0.35,
            eddy: 0.8,
            cell: 0.0,
            seed: 1,
        }
    }
}

/// Falling snow.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SnowfallConfig {
    /// Flakes in the air at any time.
    pub flakes: u32,
    /// Maximum dimension range, metres.
    pub size: [f32; 2],
    /// Relative shares: dendrites, plates, graupel, aggregates.
    pub mix: [f32; 4],
    /// Millimetres of fresh snow the landing flakes build up per second.
    /// Real storms reach 0.03; film time wants more. Zero: flakes vanish on landing.
    pub accumulation: f32,
    /// Material of the snow they build.
    pub material: u32,
    pub seed: u32,
}

impl Default for SnowfallConfig {
    fn default() -> Self {
        Self {
            flakes: 20_000,
            size: [0.002, 0.007],
            mix: [0.35, 0.1, 0.1, 0.45],
            accumulation: 0.0,
            material: 0,
            seed: 1,
        }
    }
}

/// Fine snow thrown up by motion.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PowderConfig {
    /// Most grains alive at once.
    pub capacity: u32,
    /// Surface speed that starts to shed grains, m/s.
    pub threshold: f32,
    /// Grains shed per point and second at twice the threshold.
    pub rate: f32,
    /// Grain radius range, metres.
    pub radius: [f32; 2],
    pub seed: u32,
}

impl Default for PowderConfig {
    fn default() -> Self {
        Self {
            capacity: 400_000,
            threshold: 0.6,
            rate: 90.0,
            radius: [0.00015, 0.0015],
            seed: 1,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Sky {
    count: [u32; 4],
    time: [f32; 4],
    size: [f32; 4],
    mix_to: [f32; 4],
    shed: [f32; 4],
    lo: [f32; 4],
    hi: [f32; 4],
}

const STEPS: u32 = 4;
/// Seconds flown before the first frame, so shelter behind solids is there from the start.
const PREROLL: f32 = 2.5;

pub struct AirField {
    wind: Wind,
    fall: Option<SnowfallConfig>,
    powder: Option<PowderConfig>,
    flakes: u32,
    grain_capacity: u32,
    sky: Buffer,
    pool: Buffer,
    pool_next: Buffer,
    deposits: Buffer,
    tally: Buffer,
    kernels: Vec<Kernel>,
    grains: u32,
    started: bool,
}

const SEED: usize = 0;
const FLAKES: usize = 1;
const SHED: usize = 2;
const GRAINS: usize = 3;
const KEEP: usize = 4;
const FINISH: usize = 5;
const DEPOSIT: usize = 6;

fn check(ok: bool, what: &str) -> SnowResult<()> {
    ok.then_some(())
        .ok_or_else(|| SnowError::InvalidConfig(what.into()))
}

impl AirField {
    pub fn new(
        solver: &mut SnowSolver,
        wind: Option<WindConfig>,
        fall: Option<SnowfallConfig>,
        powder: Option<PowderConfig>,
    ) -> SnowResult<Option<Self>> {
        if fall.is_none() && powder.is_none() {
            return Ok(None);
        }
        if let Some(f) = &fall {
            check(f.flakes > 0, "snowfall needs at least one flake")?;
            check(
                f.size[0] > 0.0 && f.size[1] >= f.size[0] && f.size[1].is_finite(),
                "flake sizes must be positive and ordered",
            )?;
            check(
                f.mix.iter().all(|m| m.is_finite() && *m >= 0.0) && f.mix.iter().sum::<f32>() > 0.0,
                "flake mix must have a positive share",
            )?;
            check(
                f.accumulation.is_finite() && f.accumulation >= 0.0,
                "accumulation must be zero or more",
            )?;
            check(
                (f.material as usize) < solver.config.materials.len(),
                "snowfall uses a missing material",
            )?;
        }
        if let Some(p) = &powder {
            check(p.capacity > 0, "powder needs capacity")?;
            check(
                p.threshold > 0.0 && p.rate >= 0.0 && p.rate.is_finite(),
                "powder threshold must be positive and rate zero or more",
            )?;
            check(
                p.radius[0] > 0.0 && p.radius[1] >= p.radius[0] && p.radius[1].is_finite(),
                "grain radii must be positive and ordered",
            )?;
        }
        solver.prepare_air(0)?;
        let ctx = &solver.ctx;
        let wind = Wind::new(
            solver,
            &wind.unwrap_or(WindConfig {
                gust: 0.0,
                turbulence: 0.04,
                ..Default::default()
            }),
        )?;
        let flakes = fall.map_or(0, |f| f.flakes);
        let grain_capacity = powder.map_or(0, |p| p.capacity);
        let total = u64::from(flakes) + u64::from(grain_capacity);
        let source = [
            COMMON,
            "struct WindGrid { dims: vec4<u32>, origin_cell: vec4<f32>, mean: vec4<f32>, eddy: vec4<f32> };\n",
            include_str!("../shaders/air.wgsl"),
            crate::wind::SAMPLE,
            COLLIDER,
        ]
        .concat();
        let module = shader(ctx, "snow air", &source);
        let kernels = [
            "seed_flakes",
            "flakes",
            "shed",
            "grains",
            "keep",
            "finish",
            "deposit",
        ]
        .map(|entry| Kernel::new(ctx, &module, entry, &bindings(entry), None))
        .into();
        Ok(Some(Self {
            wind,
            fall,
            powder,
            flakes,
            grain_capacity,
            sky: ctx.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("snow sky"),
                size: size_of::<Sky>() as u64,
                usage: Usage::UNIFORM | Usage::COPY_DST,
                mapped_at_creation: false,
            }),
            pool: storage(ctx, "airborne snow", total * 64, Usage::empty())?,
            pool_next: storage(
                ctx,
                "airborne snow",
                if grain_capacity > 0 { total * 64 } else { 64 },
                Usage::empty(),
            )?,
            deposits: storage(
                ctx,
                "snow deposits",
                u64::from(grain_capacity) * 16,
                Usage::empty(),
            )?,
            tally: storage(ctx, "airborne count", 16, Usage::empty())?,
            kernels,
            grains: 0,
            started: false,
        }))
    }

    /// Powder grains in the air.
    pub fn grains(&self) -> u32 {
        self.grains
    }

    fn sky(&self, solver: &SnowSolver, frame: u32, preroll: bool) -> Sky {
        let c = &solver.config;
        let fall = self.fall.unwrap_or_default();
        let powder = self.powder.unwrap_or_default();
        let sum: f32 = fall.mix.iter().sum();
        let mut acc = 0.0;
        let mix_to = fall.mix.map(|m| {
            acc += m / sum;
            acc
        });
        let extent = Vec3::from(c.max) - Vec3::from(c.min);
        // The mean fall speed sets how much snow each landing stands for.
        let flux = self.flakes as f32 * 0.9 / extent.z;
        let landing = fall.accumulation
            * 1e-3
            * c.materials[fall.material as usize].density
            * extent.x
            * extent.y
            / flux.max(1e-9);
        Sky {
            count: [
                self.flakes,
                self.grain_capacity,
                frame,
                fall.seed ^ powder.seed.rotate_left(16),
            ],
            time: [
                1.0 / c.fps,
                STEPS as f32,
                landing,
                Vec3::from(c.gravity).length(),
            ],
            size: [
                fall.size[0],
                fall.size[1],
                powder.radius[0],
                powder.radius[1],
            ],
            mix_to,
            shed: [
                powder.threshold,
                powder.rate,
                fall.material as f32,
                f32::from(u8::from(preroll)),
            ],
            lo: Vec3::from(c.min)
                .extend(f32::from(u8::from(solver.coupling.is_some())))
                .to_array(),
            hi: Vec3::from(c.max).extend(0.0).to_array(),
        }
    }

    fn group(&self, solver: &SnowSolver, kernel: usize, entry: &str) -> wgpu::BindGroup {
        let p = solver.particle_side;
        let pick = |b: u32| -> &Buffer {
            match b {
                0 => solver.buffer(Slot::Now),
                1 => &self.sky,
                2 => &self.pool,
                3 => &self.pool_next,
                4 => &self.tally,
                5 => solver.buffer(Slot::Place(p)),
                6 => solver.buffer(Slot::StrainA(p)),
                7 => solver.buffer(Slot::StrainB(p)),
                8 => solver.buffer(Slot::Motion(p)),
                9 => solver.buffer(Slot::Counters),
                10 => solver.buffer(Slot::FullPages),
                11 => solver.buffer(Slot::Cells),
                12 => solver.buffer(Slot::Materials),
                13 => solver.buffer(Slot::Shapes),
                14 => solver.buffer(Slot::Poses),
                15 => solver.buffer(Slot::Lattice),
                16 => self.wind.uniform(),
                17 => self.wind.field(),
                19 => &self.deposits,
                // Dry runs never access this binding. Reuse a disjoint buffer
                // already owned by the solver instead of allocating wet state.
                _ if solver.coupling.is_some() => solver.buffer(Slot::WetStain(p)),
                _ => solver.buffer(Slot::Load),
            }
        };
        let list: Vec<_> = bindings(entry).iter().map(|&(b, _)| (b, pick(b))).collect();
        self.kernels[kernel].bind(&solver.ctx, &list)
    }

    /// Flies one frame. Runs after the solver finished the same frame.
    pub fn step(&mut self, solver: &mut SnowSolver) -> SnowResult<()> {
        solver.prepare_air(self.flakes / 8 + self.grain_capacity / 4)?;
        let ctx = solver.ctx.clone();
        let flakes = self.flakes.div_ceil(64);
        if !self.started {
            self.started = true;
            let rounds = if self.flakes > 0 {
                (PREROLL * solver.config.fps).ceil() as u32
            } else {
                0
            };
            for round in 0..rounds {
                let sky = self.sky(solver, round.wrapping_sub(rounds), true);
                ctx.queue
                    .write_buffer(&self.sky, 0, bytemuck::bytes_of(&sky));
                let mut encoder = ctx.device.create_command_encoder(&Default::default());
                if round == 0 {
                    self.wind.encode(solver, &mut encoder, solver.frame())?;
                    self.run(solver, &mut encoder, &[(SEED, "seed_flakes", flakes)]);
                } else {
                    self.run(solver, &mut encoder, &[(FLAKES, "flakes", flakes)]);
                }
                ctx.queue.submit([encoder.finish()]);
            }
        }
        let sky = self.sky(solver, solver.frame(), false);
        ctx.queue
            .write_buffer(&self.sky, 0, bytemuck::bytes_of(&sky));
        let mut encoder = ctx.device.create_command_encoder(&Default::default());
        self.wind.encode(solver, &mut encoder, solver.frame())?;
        if self.flakes > 0 {
            self.run(solver, &mut encoder, &[(FLAKES, "flakes", flakes)]);
        }
        if self.powder.is_some() {
            let points = solver.stats().active.div_ceil(256).max(1);
            let grains = self.grain_capacity.div_ceil(64);
            encoder.clear_buffer(&self.deposits, 0, None);
            self.run(
                solver,
                &mut encoder,
                &[
                    (SHED, "shed", points),
                    (GRAINS, "grains", grains),
                    (DEPOSIT, "deposit", grains),
                    (KEEP, "keep", grains),
                    (FINISH, "finish", 1),
                ],
            );
        }
        ctx.queue.submit([encoder.finish()]);
        let t = ctx.read_buffer_typed::<u32>(&self.tally, 4)?;
        self.grains = t[0];
        if t[2] > 0 {
            return Err(SnowError::Overflow {
                kind: "settling snow",
                needed: u64::from(t[2]) + u64::from(solver.stats().particles),
                capacity: solver.stats().particles.into(),
            });
        }
        // Reconcile GPU appends and dead donors before a particle read or
        // the empty-mesh fast path can see the old host count.
        solver.sort_all()
    }

    fn run(
        &self,
        solver: &SnowSolver,
        encoder: &mut wgpu::CommandEncoder,
        list: &[(usize, &'static str, u32)],
    ) {
        let groups: Vec<_> = list
            .iter()
            .map(|&(k, entry, _)| self.group(solver, k, entry))
            .collect();
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("snow air"),
            timestamp_writes: None,
        });
        for (&(k, _, n), group) in list.iter().zip(&groups) {
            pass.set_pipeline(&self.kernels[k].pipeline);
            pass.set_bind_group(0, group, &[]);
            pass.dispatch_workgroups(n.min(ROW), n.div_ceil(ROW), 1);
        }
    }

    pub fn read(&self, solver: &SnowSolver) -> SnowResult<Vec<AirborneSnow>> {
        let n = self.flakes as usize + self.grains as usize;
        if n == 0 || !self.started {
            return Ok(Vec::new());
        }
        Ok(solver.ctx.read_buffer_typed(&self.pool, n)?)
    }
}

const ROW: u32 = 65_535;

fn bindings(entry: &str) -> Vec<(u32, Access)> {
    use Access::{Read as R, Uniform as U, Write as W};
    let solids = [
        (0, U),
        (10, R),
        (11, R),
        (13, R),
        (14, R),
        (15, R),
        (16, U),
        (17, R),
    ];
    let points = [(5, W), (6, W), (7, W), (8, W), (9, W), (12, R), (18, W)];
    let mut list = match entry {
        "seed_flakes" => vec![(1, U), (2, W), (16, U)],
        "flakes" => [&solids[..], &points, &[(1, U), (2, W), (4, W)]].concat(),
        "shed" => [
            &points[..],
            &[(0, U), (1, U), (2, W), (4, W), (13, R), (14, R), (15, R)],
        ]
        .concat(),
        "grains" => [
            &solids[..],
            &points,
            &[(1, U), (2, W), (3, W), (4, W), (19, W)],
        ]
        .concat(),
        "deposit" => [&points[..], &[(0, U), (1, U), (2, W), (4, W), (19, W)]].concat(),
        "keep" => vec![(1, U), (2, W), (3, W), (4, W)],
        _ => vec![(4, W)],
    };
    list.sort_unstable_by_key(|b| b.0);
    list
}
