//! Substep loop. Stages own their buffers and kernels and run in a fixed order.
use super::assembly::{Assembly, SeamPair, closed_from_start};
use super::gpu::ComputePass;
use super::gpu::{self, Access};
use super::{Body, Config, Frame, Garment, seam};
use crate::{Point, Result};
use ba_fluid_gpu::gpu_context::GpuContext;
use bytemuck::{Pod, Zeroable};
use glam::Vec4;
use std::any::Any;
use std::ops::Range;
use std::sync::Arc;
use wgpu::{Buffer, BufferUsages as Usage};

pub(crate) type V = [f32; 4];
pub(crate) const STATUS_WORDS: usize = 80;
/// Set in status word 0 by a stage whose buffers were too small. The frame is
/// then restored, the buffers grown and the frame run again.
pub(crate) const FAIL_CAPACITY: u32 = 2;
const FAIL_STATE: u32 = 1;

/// Centralized `status` buffer word indices (mirrors `core.wgsl`).
pub(crate) const STATUS_FLAGS: usize = 0;
pub(crate) const STATUS_BODY_LINKS: usize = 4;
pub(crate) const STATUS_BODY_TOUCHES: usize = 5;
pub(crate) const STATUS_BODY_TOUCH_COUNT: usize = 6;
pub(crate) const STATUS_BEND_URGE: usize = 8;
pub(crate) const STATUS_BEND_URGE_FRAC: usize = 9;
pub(crate) const STATUS_CONTACT_BASE: usize = 40;
pub(crate) const STATUS_NEED_PAIRS: usize = 40;
pub(crate) const STATUS_NEED_CONTACTS: usize = 41;
pub(crate) const STATUS_NEED_CUTS: usize = 42;
pub(crate) const STATUS_STRAY: usize = 43;
pub(crate) const STATUS_CROSSING: usize = 44;
pub(crate) const STATUS_MORE: usize = 45;
pub(crate) const STATUS_ALL_CUTS: usize = 46;
pub(crate) const STATUS_ALL_TIES: usize = 47;
pub(crate) const STATUS_ROUNDS: usize = 48;
pub(crate) const STATUS_TOUCHING: usize = 49;
pub(crate) const STATUS_LET_THROUGH: usize = 50;
pub(crate) const STATUS_TANGLES: usize = 51;
pub(crate) const STATUS_SEARCHES: usize = 52;
pub(crate) const STATUS_MEAN: usize = 53; // 4 words: 53..57
pub(crate) const STATUS_MEAN_LEN: usize = 4;
pub(crate) const STATUS_WIDEST: usize = 57;
pub(crate) const STATUS_PUSHED: usize = 58;
pub(crate) const STATUS_MOST_NEAR: usize = 59;
pub(crate) const STATUS_CLOSE: usize = 60;
pub(crate) const STATUS_NEED_MEETS: usize = 61;
pub(crate) const STATUS_WILD: usize = 62;

const _: () = {
    assert!(STATUS_WORDS.is_multiple_of(4));
    let used: [usize; 29] = [
        STATUS_FLAGS,
        STATUS_BODY_LINKS,
        STATUS_BODY_TOUCHES,
        STATUS_BODY_TOUCH_COUNT,
        STATUS_BEND_URGE,
        STATUS_BEND_URGE_FRAC,
        STATUS_NEED_PAIRS,
        STATUS_NEED_CONTACTS,
        STATUS_NEED_CUTS,
        STATUS_STRAY,
        STATUS_CROSSING,
        STATUS_MORE,
        STATUS_ALL_CUTS,
        STATUS_ALL_TIES,
        STATUS_ROUNDS,
        STATUS_TOUCHING,
        STATUS_LET_THROUGH,
        STATUS_TANGLES,
        STATUS_SEARCHES,
        STATUS_MEAN,
        STATUS_MEAN + 1,
        STATUS_MEAN + 2,
        STATUS_MEAN + 3,
        STATUS_WIDEST,
        STATUS_PUSHED,
        STATUS_MOST_NEAR,
        STATUS_CLOSE,
        STATUS_NEED_MEETS,
        STATUS_WILD,
    ];
    let mut i = 0;
    while i < used.len() {
        assert!(used[i] < STATUS_WORDS);
        let mut j = i + 1;
        while j < used.len() {
            assert!(used[i] != used[j]);
            j += 1;
        }
        i += 1;
    }
    assert!(STATUS_MEAN_LEN == 4);
    assert!(STATUS_CONTACT_BASE == STATUS_NEED_PAIRS);
};

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Substep {
    gravity: V,
    time: V,
    counts: [u32; 4],
    keep: V,
}

/// Cloth state shared by all stages. Garments are concatenated in input order.
pub(crate) struct Core {
    pub ctx: Arc<GpuContext>,
    pub vertices: usize,
    pub triangles: usize,
    /// Bind group 0: substep uniform, `x`, `origin`, `v`, `status`, `repair`.
    pub layout: wgpu::BindGroupLayout,
    pub position: Buffer,
    pub origin: Buffer,
    pub velocity: Buffer,
    pub repair: Buffer,
    /// Movement of each vertex by contacts between cloth in the last substep.
    pub pushed: Buffer,
    /// Body stage carry [0..n) and exact tensile restoring acceleration [n..2n).
    pub body_carry: Buffer,
    pub status: Buffer,
    /// Movement of each vertex by the pull of its threads in the last substep.
    pub pulled: Buffer,
}

/// One substep as seen by a stage that is encoding its dispatches.
#[derive(Clone, Copy)]
#[allow(dead_code)] // Until every stage has landed.
pub(crate) struct Tick {
    pub index: u32,
    pub count: u32,
    /// Dynamic offset of bind group 0.
    pub offset: u32,
}

/// Work done on the GPU at a fixed place in every substep.
///
/// Stages never read back during a frame. State that outlives a frame is listed
/// in `state`, so that a frame can be run again after a buffer had to grow.
pub(crate) trait Stage: Send + Any {
    /// Uploads what this frame needs. `seconds` is the time at its start.
    fn begin_frame(&mut self, core: &Core, frame: &Frame, dt: f32, seconds: f32) -> Result<()>;
    /// Records GPU-side copies needed before the first run of a frame.
    fn prepare(&self, _encoder: &mut wgpu::CommandEncoder) {}
    /// Bind group 0 is set. Set group 1 and pipelines, then dispatch.
    fn encode(&self, core: &Core, pass: &mut ComputePass<'_>, tick: Tick);
    /// Buffers of fixed size to save and restore with the cloth state.
    fn state(&self) -> Vec<&Buffer> {
        vec![]
    }
    /// Takes over from the same stage of the cloth before a seam closed. The cloth
    /// is then built anew with fewer vertices, the same triangles and other hinges.
    fn resume(&mut self, core: &Core, before: &dyn Stage) -> Result<()> {
        let (from, to) = (before.state(), self.state());
        if from.len() != to.len() || from.iter().zip(&to).any(|(a, b)| a.size() != b.size()) {
            return Err("a cloth stage lost its state where a seam closed".into());
        }
        let mut encoder = core.ctx.device.create_command_encoder(&Default::default());
        for (from, to) in from.into_iter().zip(to) {
            encoder.copy_buffer_to_buffer(from, 0, to, 0, from.size());
        }
        core.ctx.queue.submit([encoder.finish()]);
        Ok(())
    }
    /// Called with the status words of every frame that went well.
    fn done(&mut self, _status: &[u32]) {}
    /// Name in the timings.
    fn name(&self) -> &'static str {
        std::any::type_name::<Self>().rsplit("::").next().unwrap()
    }
    /// Fewest substeps this stage needs in a frame of that length, where the caller
    /// leaves the choice.
    fn substeps(&self, _seconds: f32) -> u32 {
        1
    }
    /// Called with the status words after `FAIL_CAPACITY`. True when something grew.
    fn grow(&mut self, _core: &Core, _status: &[u32]) -> Result<bool> {
        Ok(false)
    }
    /// Restores stage-private state when a frame fails or is cancelled.
    fn rollback(&mut self, _core: &Core) {}
}

pub struct Simulation {
    pub(super) core: Core,
    config: Config,
    garments: Vec<Garment>,
    /// As of the last frame.
    bodies: Vec<Body>,
    ranges: Vec<Range<usize>>,
    /// Vertex of the solver for every vertex given, and back for targets.
    vertex_of: Vec<u32>,
    target_of: Vec<u32>,
    /// Solver vertices pinned only because all their triangles are slivers.
    sliver_only: Vec<bool>,
    masses: Vec<f32>,
    /// Per seam pair of all garments.
    closed: Vec<bool>,
    seams: Vec<SeamPair>,
    goal: Buffer,
    goals: Vec<[V; 2]>,
    own: wgpu::BindGroup,
    predict: wgpu::ComputePipeline,
    finish: wgpu::ComputePipeline,
    uniform: Buffer,
    shared: wgpu::BindGroup,
    stride: usize,
    /// Forces that change the velocity, before the free flight.
    forces: Vec<Box<dyn Stage>>,
    /// Corrections of the new position, in order.
    pub(super) stages: Vec<Box<dyn Stage>>,
    checkpoint: Vec<Buffer>,
    /// Status and positions, read back together once per frame.
    result: Buffer,
    clock: Option<Clock>,
    /// Ends the measured time of a stage: it waits for all that came before.
    fence: wgpu::ComputePipeline,
    /// Dispatches of each part in the last frame.
    dispatches: Vec<u32>,
    /// Milliseconds the CPU took to record the last frame.
    encoding: f32,
    /// Usual edge length, and the longest way of a vertex in the last frame.
    edge: f32,
    way: f32,
    /// Length of the last substep, 0 before the first.
    dt: f32,
    last: Vec<V>,
    frame: u32,
    /// GPU passes executed by the most recent successful `advance` call.
    last_passes: u32,
    /// Peak body-touch count recorded in the most recent successful `advance` call.
    last_body_touches: u32,
    #[cfg(test)]
    pub(crate) runs: u32,
}

/// Times every part of every substep when `BA_CLOTH_TIMINGS` is set. The parts
/// then run in passes of their own with a wait after each, which costs a little.
struct Clock {
    queries: wgpu::QuerySet,
    ticks: Buffer,
}

/// What one stage cost in the last frame.
#[derive(Clone, Copy, Debug)]
pub struct Part {
    pub name: &'static str,
    /// On the GPU. 0 unless `BA_CLOTH_TIMINGS` is set.
    pub ms: f32,
    pub dispatches: u32,
}

impl Core {
    pub fn dispatch(&self, pass: &mut ComputePass<'_>, items: usize, group: u32) {
        pass.dispatch_workgroups((items as u32).div_ceil(group), 1, 1);
    }

    fn share(&self, uniform: &Buffer) -> wgpu::BindGroup {
        let mut entries = vec![wgpu::BindGroupEntry {
            binding: 0,
            resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                buffer: uniform,
                offset: 0,
                size: wgpu::BufferSize::new(size_of::<Substep>() as u64),
            }),
        }];
        let state = [
            &self.position,
            &self.origin,
            &self.velocity,
            &self.status,
            &self.repair,
        ];
        entries.extend((1..).zip(state).map(|(binding, b)| wgpu::BindGroupEntry {
            binding,
            resource: b.as_entire_binding(),
        }));
        self.ctx
            .device
            .create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("cloth state"),
                layout: &self.layout,
                entries: &entries,
            })
    }
}

/// Steps per second that falling, swinging and folding need. A finer mesh needs
/// no more: pulls cross the cloth on the coarse levels, not edge by edge.
const RATE: f32 = 960.;
/// Share of the pull that a substep takes over from the last one. All of it would
/// make the cloth ring: what is wrong in it has to fade.
const KEEP: f32 = 0.5;

/// Substeps for a frame of `seconds` in which nothing moves further than `way`:
/// more than usual only where things would pass more than an edge in one step.
fn choose(edge: f32, seconds: f32, way: f32) -> u32 {
    let steps = (way / edge).max(RATE * seconds);
    // Rounding must not add a step to a whole number.
    (steps - 1e-3).ceil().max(1.) as u32
}

/// Edge length that nine in ten triangles exceed. A few slivers do not count.
fn usual_edge(cloth: &Assembly) -> f32 {
    let area = |c: &[glam::Vec2; 3]| 0.5 * (c[1] - c[0]).perp_dot(c[2] - c[0]).abs();
    let mut edges: Vec<f32> = cloth
        .corners
        .iter()
        .map(|c| (area(c) * 4. / 3f32.sqrt()).sqrt())
        .collect();
    edges.sort_unstable_by(f32::total_cmp);
    edges[edges.len() / 10]
}

fn furthest<'a>(pairs: impl Iterator<Item = (&'a Point, &'a Point)>) -> f32 {
    let far = |(a, b): (&Point, &Point)| glam::Vec3::from(*a).distance_squared((*b).into());
    pairs.map(far).fold(0., f32::max).sqrt()
}
fn substeps(ctx: &GpuContext, stride: usize, count: u32) -> Buffer {
    ctx.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("cloth substeps"),
        size: (stride * count as usize) as u64,
        usage: Usage::UNIFORM | Usage::COPY_DST,
        mapped_at_creation: false,
    })
}

impl Simulation {
    /// Bodies are given at frame 0. Garments start in their given pose, at rest.
    pub fn new(config: Config, garments: &[Garment], bodies: &[Body]) -> Result<Self> {
        let ctx = GpuContext::acquire().map_err(|e| e.to_string())?;
        Self::with_context(ctx, config, garments, bodies)
    }

    pub fn with_context(
        ctx: Arc<GpuContext>,
        config: Config,
        garments: &[Garment],
        bodies: &[Body],
    ) -> Result<Self> {
        for body in bodies {
            body.validate()?;
        }
        config.validate_with(garments, bodies)?;
        let closed = closed_from_start(garments);
        let assembly = Assembly::sewn(garments, &closed)?;
        Self::build(ctx, config, garments, bodies, closed, &assembly)
    }

    fn build(
        ctx: Arc<GpuContext>,
        config: Config,
        garments: &[Garment],
        bodies: &[Body],
        closed: Vec<bool>,
        assembly: &Assembly,
    ) -> Result<Self> {
        let n = assembly.positions.len();
        let positions: Vec<V> = assembly
            .positions
            .iter()
            .zip(&assembly.inverse_mass)
            .zip(&assembly.pins)
            .map(|((p, w), pin)| [p[0], p[1], p[2], if *pin == 1. { 0. } else { *w }])
            .collect();
        let write = [Access::Write; 5];
        let core = Core {
            vertices: n,
            triangles: assembly.triangles.len(),
            layout: gpu::layout(
                &ctx,
                "cloth state",
                &[&[Access::Uniform][..], &write].concat(),
                true,
            ),
            position: gpu::upload(&ctx, "cloth position", &positions)?,
            origin: gpu::upload(&ctx, "cloth origin", &positions)?,
            velocity: gpu::storage::<V>(&ctx, "cloth velocity", n, Usage::empty())?,
            repair: gpu::storage::<V>(&ctx, "cloth repair", n, Usage::empty())?,
            pushed: gpu::storage::<V>(&ctx, "cloth pushed", n, Usage::empty())?,
            body_carry: gpu::storage::<V>(&ctx, "body carry", 2 * n, Usage::empty())?,
            status: gpu::storage::<u32>(&ctx, "cloth status", STATUS_WORDS, Usage::empty())?,
            pulled: gpu::storage::<V>(&ctx, "cloth pulled", n, Usage::empty())?,
            ctx: ctx.clone(),
        };
        let goals: Vec<[V; 2]> = assembly
            .positions
            .iter()
            .zip(&assembly.pins)
            .zip(&assembly.pin_stiffness)
            .map(|((p, pin), k)| [[p[0], p[1], p[2], *pin], [p[0], p[1], p[2], *k]])
            .collect();
        let goal = gpu::upload(&ctx, "cloth goals", &goals)?;
        let layout = gpu::layout(&ctx, "cloth step", &[Access::Read; 2], false);
        let module = gpu::shader(&ctx, "cloth step", include_str!("step.wgsl"));
        let kernel = |entry| gpu::kernel(&ctx, &module, entry, &core.layout, Some(&layout));
        let stride = size_of::<Substep>()
            .next_multiple_of(ctx.device.limits().min_uniform_buffer_offset_alignment as usize);
        let uniform = substeps(&ctx, stride, 1);
        let mut given = 0;
        let ranges = garments.iter().map(|g| {
            given += g.positions.len();
            given - g.positions.len()..given
        });
        let mut sim = Self {
            ranges: ranges.collect(),
            vertex_of: assembly.vertex_of.clone(),
            target_of: assembly.target_of.clone(),
            sliver_only: assembly.sliver_only.clone(),
            masses: assembly.inverse_mass.iter().map(|w| 1. / w).collect(),
            closed,
            seams: assembly.seams.clone(),
            own: gpu::bind(&ctx, &layout, &[&goal, &core.pushed]),
            goal,
            goals,
            result: ctx.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("cloth result"),
                size: ((STATUS_WORDS / 4 + n) * size_of::<V>()) as u64,
                usage: Usage::MAP_READ | Usage::COPY_DST,
                mapped_at_creation: false,
            }),
            clock: None,
            fence: kernel("fence"),
            dispatches: vec![],
            encoding: 0.,
            edge: usual_edge(assembly),
            way: 0.,
            dt: 0.,
            last: positions,
            predict: kernel("predict"),
            finish: kernel("finish"),
            shared: core.share(&uniform),
            uniform,
            stride,
            forces: super::forces(&core, &config, assembly, bodies)?,
            stages: super::stages(&core, &config, assembly, bodies)?,
            garments: garments.to_vec(),
            bodies: bodies.to_vec(),
            checkpoint: vec![],
            frame: 0,
            last_passes: 0,
            last_body_touches: 0,
            #[cfg(test)]
            runs: 0,
            core,
            config,
        };
        sim.checkpoint = sim.live().iter().map(|b| sim.twin(b)).collect();
        gpu::flush_pipeline_cache(&sim.core.ctx);
        Ok(sim)
    }

    fn twin(&self, live: &Buffer) -> Buffer {
        self.core.ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("cloth checkpoint"),
            size: live.size(),
            usage: Usage::COPY_DST | Usage::COPY_SRC,
            mapped_at_creation: false,
        })
    }

    fn live(&self) -> Vec<&Buffer> {
        let stages = self.forces.iter().chain(&self.stages);
        let own = [&self.core.position, &self.core.velocity];
        own.into_iter()
            .chain([&self.core.pulled, &self.core.pushed])
            .chain(stages.flat_map(|s| s.state()))
            .collect()
    }

    /// Frames advanced so far; the starting pose is frame 0.
    pub fn frame(&self) -> u32 {
        self.frame
    }

    /// Vertices of each garment within the points that `advance` returns.
    pub fn ranges(&self) -> &[Range<usize>] {
        &self.ranges
    }

    pub fn adapter(&self) -> String {
        let s = &self.core.ctx.summary;
        format!("{} ({})", s.name, s.backend)
    }

    /// Number of GPU frame passes executed by the last `advance` call (1 when no retry occurred).
    pub fn last_passes(&self) -> u32 {
        self.last_passes
    }

    /// Peak number of active body-ridge touches in the last `advance` call.
    pub fn last_body_touches(&self) -> u32 {
        self.last_body_touches
    }

    /// Replaces the GPU read-back timeout (`None` waits without a deadline).
    pub fn set_timeout(&mut self, timeout: Option<std::time::Duration>) {
        self.config.timeout = timeout;
    }

    /// Replaces the cooperative cancellation flag.
    pub fn set_cancel(&mut self, cancel: Option<Arc<std::sync::atomic::AtomicBool>>) {
        self.config.cancel = cancel;
    }

    fn is_cancelled(&self) -> bool {
        self.config
            .cancel
            .as_ref()
            .is_some_and(|flag| flag.load(std::sync::atomic::Ordering::Acquire))
    }

    fn alloc_result(ctx: &GpuContext, vertices: usize) -> Buffer {
        ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("cloth result"),
            size: ((STATUS_WORDS / 4 + vertices) * size_of::<V>()) as u64,
            usage: Usage::MAP_READ | Usage::COPY_DST,
            mapped_at_creation: false,
        })
    }

    fn restore_checkpoint(&mut self, prev_goals: Vec<[V; 2]>, prev_dt: f32, had_run: bool) {
        self.goals = prev_goals;
        self.dt = prev_dt;
        self.core
            .ctx
            .queue
            .write_buffer(&self.goal, 0, bytemuck::cast_slice(&self.goals));
        if had_run {
            let mut encoder = self
                .core
                .ctx
                .device
                .create_command_encoder(&Default::default());
            for (live, kept) in self.live().into_iter().zip(&self.checkpoint) {
                encoder.copy_buffer_to_buffer(kept, 0, live, 0, live.size());
            }
            self.core.ctx.queue.submit([encoder.finish()]);
        }
        for stage in self.forces.iter_mut().chain(&mut self.stages) {
            stage.rollback(&self.core);
        }
    }

    fn begin(&mut self, frame: &Frame, count: u32) -> Result<()> {
        let dt = 1. / (self.config.fps * count as f32);
        let seconds = self.frame as f32 / self.config.fps;
        for (i, g) in self.goals.iter_mut().enumerate() {
            let hold = g[0][3];
            g[0] = [g[1][0], g[1][1], g[1][2], hold];
            if let Some(t) = frame.targets.get(self.target_of[i] as usize) {
                g[1][..3].copy_from_slice(t);
            }
        }
        let bytes = self.stride * count as usize;
        if (self.uniform.size() as usize) < bytes {
            self.uniform = substeps(&self.core.ctx, self.stride, count);
            self.shared = self.core.share(&self.uniform);
        }
        // Pulls are kept times the squared time step, so they change with it.
        let change = if self.dt > 0. {
            (dt / self.dt).powi(2)
        } else {
            1.
        };
        self.dt = dt;
        let mut params = vec![0u8; bytes];
        let [gx, gy, gz] = self.config.gravity;
        for (k, slot) in params.chunks_exact_mut(self.stride).enumerate() {
            let step = Substep {
                gravity: [gx, gy, gz, dt],
                time: [
                    k as f32 / count as f32,
                    (k + 1) as f32 / count as f32,
                    1. / dt,
                    seconds + (k + 1) as f32 * dt,
                ],
                counts: [
                    self.core.vertices as u32,
                    self.core.triangles as u32,
                    k as u32,
                    count,
                ],
                keep: if k == 0 {
                    [KEEP * change, change, 0., 0.]
                } else {
                    [KEEP, 1., 0., 0.]
                },
            };
            slot[..size_of::<Substep>()].copy_from_slice(bytemuck::bytes_of(&step));
        }
        let queue = &self.core.ctx.queue;
        queue.write_buffer(&self.goal, 0, bytemuck::cast_slice(&self.goals));
        queue.write_buffer(&self.uniform, 0, &params);
        for stage in self.forces.iter_mut().chain(&mut self.stages) {
            stage.begin_frame(&self.core, frame, dt, seconds)?;
        }
        Ok(())
    }

    /// Substeps for the coming frame. Depends only on what is known before it.
    fn plan(&self, frame: &Frame) -> u32 {
        let seconds = 1. / self.config.fps;
        let fall = glam::Vec3::from(self.config.gravity).length() * seconds * seconds;
        let goals = self.goals.iter().zip(&self.target_of);
        let pins = goals.filter(|(g, _)| g[0][3] > 0.).filter_map(|(g, &i)| {
            let there = glam::Vec3::from(*frame.targets.get(i as usize)?);
            Some(there.distance(Vec4::from(g[1]).truncate()))
        });
        let bodies = self
            .bodies
            .iter()
            .flat_map(|b| &b.positions)
            .zip(frame.bodies);
        let way = pins.fold(self.way + fall, f32::max);
        // A moving rim can cross the interior of a face between samples.
        // Resolve its approach and departure on either half of a cloth edge.
        let sweep = furthest(bodies);
        choose(self.edge, seconds, way.max(4. * sweep))
    }

    /// Forces, free flight, corrections and the new velocity, in order.
    fn parts(&self) -> Vec<&'static str> {
        let forces = self.forces.iter().map(|s| s.name());
        let stages = self.stages.iter().map(|s| s.name());
        forces
            .chain(["Flight"])
            .chain(stages)
            .chain(["Finish"])
            .collect()
    }

    fn encode(&self, pass: &mut ComputePass<'_>, part: usize, tick: Tick) {
        let own = |pipeline, pass: &mut ComputePass<'_>| {
            pass.set_bind_group(1, &self.own, &[]);
            pass.set_pipeline(pipeline);
            self.core.dispatch(pass, self.core.vertices, 256);
        };
        let first = self.forces.len();
        if part < first {
            self.forces[part].encode(&self.core, pass, tick);
        } else if part == first {
            own(&self.predict, pass);
        } else if let Some(stage) = self.stages.get(part - first - 1) {
            stage.encode(&self.core, pass, tick);
        } else {
            own(&self.finish, pass);
        }
    }

    fn start_clock(&mut self, count: u32) -> Result<()> {
        if std::env::var_os("BA_CLOTH_TIMINGS").is_none() {
            return Ok(());
        }
        let ctx = &self.core.ctx;
        let stamps = self.parts().len() as u32 * count + 1;
        if !ctx
            .device
            .features()
            .contains(wgpu::Features::TIMESTAMP_QUERY)
        {
            return Err("this GPU cannot time its work".into());
        }
        if stamps > wgpu::QUERY_SET_MAX_QUERIES {
            return Err("too many substeps to time".into());
        }
        if self
            .clock
            .as_ref()
            .is_some_and(|c| c.queries.count() == stamps)
        {
            return Ok(());
        }
        self.clock = Some(Clock {
            queries: ctx.device.create_query_set(&wgpu::QuerySetDescriptor {
                label: Some("cloth clock"),
                ty: wgpu::QueryType::Timestamp,
                count: stamps,
            }),
            ticks: ctx.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("cloth clock"),
                size: 8 * stamps as u64,
                usage: Usage::QUERY_RESOLVE | Usage::COPY_SRC,
                mapped_at_creation: false,
            }),
        });
        Ok(())
    }

    /// What every part of the last frame cost. Milliseconds are those of the GPU
    /// and need `BA_CLOTH_TIMINGS`.
    pub fn costs(&self) -> Result<Vec<Part>> {
        let mut out: Vec<Part> = self
            .parts()
            .into_iter()
            .zip(&self.dispatches)
            .map(|(name, &dispatches)| Part {
                name,
                ms: 0.,
                dispatches,
            })
            .collect();
        if let Some(clock) = &self.clock {
            let ctx = &self.core.ctx;
            let ticks: Vec<u64> = ctx
                .read_buffer_typed(&clock.ticks, clock.queries.count() as usize)
                .map_err(|e| e.to_string())?;
            let ms = ctx.queue.get_timestamp_period() * 1e-6;
            let count = out.len();
            for (k, pair) in ticks.windows(2).enumerate() {
                out[k % count].ms += pair[1].saturating_sub(pair[0]) as f32 * ms;
            }
        }
        Ok(out)
    }

    /// Milliseconds the CPU took to record the last frame.
    pub fn recording(&self) -> f32 {
        self.encoding
    }

    fn run(&mut self, count: u32, restore: bool) {
        let start = std::time::Instant::now();
        let ctx = &self.core.ctx;
        let mut encoder = ctx.device.create_command_encoder(&Default::default());
        encoder.clear_buffer(&self.core.status, 0, None);
        if !restore {
            for stage in self.forces.iter().chain(&self.stages) {
                stage.prepare(&mut encoder);
            }
        }
        for (live, kept) in self.live().into_iter().zip(&self.checkpoint) {
            let (from, to) = if restore { (kept, live) } else { (live, kept) };
            encoder.copy_buffer_to_buffer(from, 0, to, 0, live.size());
        }
        let parts = self.parts().len();
        let ticks = (0..count).map(|index| Tick {
            index,
            count,
            offset: index * self.stride as u32,
        });
        let mut dispatches = vec![0; parts];
        if let Some(clock) = &self.clock {
            let stamp = |encoder: &mut wgpu::CommandEncoder, index| {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: None,
                    timestamp_writes: Some(wgpu::ComputePassTimestampWrites {
                        query_set: &clock.queries,
                        beginning_of_pass_write_index: None,
                        end_of_pass_write_index: Some(index),
                    }),
                });
                pass.set_bind_group(0, &self.shared, &[0]);
                pass.set_bind_group(1, &self.own, &[]);
                pass.set_pipeline(&self.fence);
                pass.dispatch_workgroups(1, 1, 1);
            };
            stamp(&mut encoder, 0);
            for tick in ticks {
                for (part, count) in dispatches.iter_mut().enumerate() {
                    let pass = encoder.begin_compute_pass(&Default::default());
                    let mut pass = ComputePass::new(pass);
                    pass.set_bind_group(0, &self.shared, &[tick.offset]);
                    self.encode(&mut pass, part, tick);
                    *count += pass.dispatches;
                    drop(pass);
                    stamp(&mut encoder, tick.index * parts as u32 + part as u32 + 1);
                }
            }
            encoder.resolve_query_set(&clock.queries, 0..clock.queries.count(), &clock.ticks, 0);
        } else {
            let mut pass = ComputePass::new(encoder.begin_compute_pass(&Default::default()));
            for tick in ticks {
                pass.set_bind_group(0, &self.shared, &[tick.offset]);
                for (part, count) in dispatches.iter_mut().enumerate() {
                    let before = pass.dispatches;
                    self.encode(&mut pass, part, tick);
                    *count += pass.dispatches - before;
                }
            }
        }
        let (status, position) = (&self.core.status, &self.core.position);
        encoder.copy_buffer_to_buffer(status, 0, &self.result, 0, status.size());
        let points = (self.core.vertices * size_of::<V>()) as u64;
        encoder.copy_buffer_to_buffer(position, 0, &self.result, status.size(), points);
        ctx.queue.submit([encoder.finish()]);
        self.dispatches = dispatches;
        self.encoding = start.elapsed().as_secs_f32() * 1000.;
    }

    /// Runs one frame and returns the vertices of all garments in the world.
    pub fn advance(&mut self, frame: &Frame) -> Result<Vec<Point>> {
        if !frame.targets.is_empty() {
            crate::points(frame.targets, self.vertex_of.len())?;
        }
        if !frame.bodies.is_empty() {
            let count = self.bodies.iter().map(|b| b.positions.len()).sum();
            crate::points(frame.bodies, count)?;
        }
        let count = self.config.substeps.unwrap_or_else(|| {
            let stages = self.forces.iter().chain(&self.stages);
            let needs = stages.map(|s| s.substeps(1. / self.config.fps));
            needs.fold(self.plan(frame), u32::max)
        });
        if self.is_cancelled() {
            return Err("cloth simulation cancelled".into());
        }
        self.start_clock(count)?;
        let prev_goals = self.goals.clone();
        let prev_dt = self.dt;
        if let Err(e) = self.begin(frame, count) {
            self.restore_checkpoint(prev_goals, prev_dt, false);
            return Err(e);
        }
        let mut passes = 1u32;
        self.run(count, false);
        loop {
            let read = self.core.ctx.map_read_typed_with::<V>(
                &self.result,
                STATUS_WORDS / 4 + self.core.vertices,
                self.config.timeout,
                self.config.cancel.as_deref(),
            );
            let mut points: Vec<V> = match read {
                Ok(p) => p,
                Err(e) => {
                    // Replace the staging buffer in case a timed-out/cancelled map is still pending.
                    self.result = Self::alloc_result(&self.core.ctx, self.core.vertices);
                    self.restore_checkpoint(prev_goals, prev_dt, true);
                    return Err(e.to_string());
                }
            };
            let status: Vec<u32> = points
                .drain(..STATUS_WORDS / 4)
                .flatten()
                .map(f32::to_bits)
                .collect();
            if status[STATUS_FLAGS] & FAIL_STATE != 0 {
                self.restore_checkpoint(prev_goals, prev_dt, true);
                return Err(format!("cloth became unstable in frame {}", self.frame + 1));
            }
            if status[STATUS_FLAGS] & FAIL_CAPACITY != 0 {
                if self.is_cancelled() {
                    self.restore_checkpoint(prev_goals, prev_dt, true);
                    return Err("cloth simulation cancelled".into());
                }
                let mut grew = false;
                for stage in self.forces.iter_mut().chain(&mut self.stages) {
                    match stage.grow(&self.core, &status) {
                        Ok(g) => grew |= g,
                        Err(e) => {
                            self.restore_checkpoint(prev_goals, prev_dt, true);
                            return Err(e);
                        }
                    }
                }
                if !grew {
                    self.restore_checkpoint(prev_goals, prev_dt, true);
                    return Err("cloth ran out of GPU memory for its contacts".into());
                }
                passes += 1;
                self.run(count, true);
                #[cfg(test)]
                {
                    self.runs += 1;
                }
                continue;
            }
            self.last_passes = passes;
            self.last_body_touches = status[STATUS_BODY_TOUCH_COUNT];
            for stage in self.forces.iter_mut().chain(&mut self.stages) {
                stage.done(&status);
            }
            self.way = points
                .iter()
                .zip(&self.last)
                .map(|(a, b)| {
                    (Vec4::from(*a) - Vec4::from(*b))
                        .truncate()
                        .length_squared()
                })
                .fold(0., f32::max)
                .sqrt();
            self.last.copy_from_slice(&points);
            self.frame += 1;
            let mut left = frame.bodies;
            for body in &mut self.bodies {
                if !left.is_empty() {
                    let (own, rest) = left.split_at(body.positions.len());
                    body.positions.copy_from_slice(own);
                    left = rest;
                }
            }
            if let Some(closed) = seam::met(&self.seams, &self.closed, self.frame, &points) {
                points = self.sew(closed, &points)?;
            }
            let at = |i: &u32| {
                let [x, y, z, _] = points[*i as usize];
                [x, y, z]
            };
            return Ok(self.vertex_of.iter().map(at).collect());
        }
    }

    /// For every vertex in given numbering, whether it was pinned only because
    /// all its triangles are slivers (not because the caller pinned it).
    pub fn pinned_slivers(&self) -> Vec<bool> {
        self.vertex_of
            .iter()
            .map(|&v| self.sliver_only.get(v as usize).copied().unwrap_or(false))
            .collect()
    }

    /// Current vertices of all garments in the world, in their given numbering.
    pub fn positions(&self) -> Vec<Point> {
        self.vertex_of
            .iter()
            .map(|&i| {
                let [x, y, z, _] = self.last[i as usize];
                [x, y, z]
            })
            .collect()
    }

    /// Advances until the cloth comes to rest or `max_steps` frames have run.
    ///
    /// Runs up to `max_steps` calls to [`Self::advance`] with the same `frame`,
    /// stopping early once the peak per-vertex displacement of a step falls
    /// below `max_disp_m`. Returns the last positions and the number of steps
    /// actually run.
    pub fn settle(
        &mut self,
        frame: &Frame,
        max_steps: u32,
        max_disp_m: f32,
    ) -> Result<(Vec<Point>, u32)> {
        if !max_disp_m.is_finite() || max_disp_m < 0. {
            return Err("settle tolerance must be finite and non-negative".into());
        }
        let mut points = self.positions();
        let mut steps = 0u32;
        for _ in 0..max_steps {
            let next = self.advance(frame)?;
            let peak = next
                .iter()
                .zip(&points)
                .map(|(a, b)| {
                    let dx = a[0] - b[0];
                    let dy = a[1] - b[1];
                    let dz = a[2] - b[2];
                    (dx * dx + dy * dy + dz * dz).sqrt()
                })
                .fold(0f32, f32::max);
            points = next;
            steps += 1;
            if peak < max_disp_m {
                break;
            }
        }
        Ok((points, steps))
    }
    /// Seam pairs that have not closed yet, as vertices of all garments in order.
    pub fn open_seams(&self) -> Vec<[u32; 2]> {
        let mut given = vec![0; self.core.vertices];
        for (i, &k) in self.vertex_of.iter().enumerate().rev() {
            given[k as usize] = i as u32;
        }
        let pairs = self.seams.iter();
        pairs.map(|s| s.ids.map(|k| given[k as usize])).collect()
    }

    /// Builds the cloth anew with these seams closed: joined vertices meet at
    /// their center of mass and keep their momentum.
    fn sew(&mut self, closed: Vec<bool>, points: &[V]) -> Result<Vec<V>> {
        let ctx = self.core.ctx.clone();
        let velocities: Vec<V> = ctx
            .read_buffer_typed(&self.core.velocity, self.core.vertices)
            .map_err(|e| e.to_string())?;
        let pulled: Vec<V> = ctx
            .read_buffer_typed(&self.core.pulled, self.core.vertices)
            .map_err(|e| e.to_string())?;
        let assembly = Assembly::sewn(&self.garments, &closed)?;
        let mut next = Self::build(
            ctx,
            self.config.clone(),
            &self.garments,
            &self.bodies,
            closed,
            &assembly,
        )?;
        let n = next.core.vertices;
        let (mut x, mut v) = (vec![Vec4::ZERO; n], vec![Vec4::ZERO; n]);
        // The same pull moves the joint mass less: by the mean, as with speed.
        let mut p = vec![Vec4::ZERO; n];
        let mut mass = vec![0f32; n];
        let mut joined = vec![false; self.core.vertices];
        for (&old, &new) in self.vertex_of.iter().zip(&next.vertex_of) {
            let (old, new) = (old as usize, new as usize);
            if !std::mem::replace(&mut joined[old], true) {
                mass[new] += self.masses[old];
                let share = self.masses[old] / mass[new];
                let away = Vec4::from(points[old]) - x[new];
                x[new] += away * share;
                let faster = Vec4::from(velocities[old]) - v[new];
                v[new] += faster * share;
                let further = Vec4::from(pulled[old]) - p[new];
                p[new] += further * share;
            }
        }
        for (i, x) in x.iter_mut().enumerate() {
            let held = next.goals[i][0][3] == 1.;
            x.w = if held { 0. } else { 1. / next.masses[i] };
        }
        let x: Vec<V> = x.iter().map(|x| x.to_array()).collect();
        let v: Vec<V> = v.iter().map(|v| v.to_array()).collect();
        let p: Vec<V> = p.iter().map(|p| p.to_array()).collect();
        next.core
            .ctx
            .queue
            .write_buffer(&next.core.pulled, 0, bytemuck::cast_slice(&p));
        for (goal, &i) in next.goals.iter_mut().zip(&next.target_of) {
            let last = self.goals[self.vertex_of[i as usize] as usize][1];
            goal[0][..3].copy_from_slice(&last[..3]);
            goal[1][..3].copy_from_slice(&last[..3]);
        }
        next.core
            .ctx
            .queue
            .write_buffer(&next.core.position, 0, bytemuck::cast_slice(&x));
        next.core
            .ctx
            .queue
            .write_buffer(&next.core.velocity, 0, bytemuck::cast_slice(&v));
        for (new, old) in next.forces.iter_mut().zip(&self.forces) {
            new.resume(&next.core, &**old)?;
        }
        for new in &mut next.stages {
            if let Some(old) = self.stages.iter().find(|s| s.name() == new.name()) {
                new.resume(&next.core, &**old)?;
            }
        }
        next.frame = self.frame;
        next.way = self.way;
        next.dt = self.dt;
        next.last_passes = self.last_passes;
        next.last_body_touches = self.last_body_touches;
        next.last.copy_from_slice(&x);
        *self = next;
        Ok(x)
    }
}

#[cfg(test)]
impl Simulation {
    /// Drops every other stage, to test one alone.
    pub(crate) fn keep<T: Stage>(&mut self) {
        let wanted = |s: &dyn Stage| (s as &dyn Any).is::<T>();
        self.forces.retain(|s| wanted(&**s));
        self.stages.retain(|s| wanted(&**s));
        self.checkpoint = self.live().iter().map(|b| self.twin(b)).collect();
    }

    /// Drops one stage, to measure or test the others.
    pub(crate) fn drop_stage(&mut self, name: &str) {
        self.forces.retain(|s| s.name() != name);
        self.stages.retain(|s| s.name() != name);
        self.checkpoint = self.live().iter().map(|b| self.twin(b)).collect();
    }

    pub(crate) fn set_velocity(&self, velocity: &[V]) {
        let queue = &self.core.ctx.queue;
        queue.write_buffer(&self.core.velocity, 0, bytemuck::cast_slice(velocity));
    }

    pub(crate) fn forces(&self) -> &[Box<dyn Stage>] {
        &self.forces
    }

    pub(crate) fn stage<T: Stage>(&self) -> &T {
        let stages = self.forces.iter().chain(&self.stages);
        let mut found = stages.filter_map(|s| (&**s as &dyn Any).downcast_ref());
        found.next().expect("no such stage")
    }

    pub(crate) fn core(&self) -> &Core {
        &self.core
    }

    pub(crate) fn velocity(&self) -> Result<Vec<V>> {
        self.core
            .ctx
            .read_buffer_typed(&self.core.velocity, self.core.vertices)
            .map_err(|e| e.to_string())
    }
}

#[test]
fn only_fast_cloth_gets_more_substeps_and_without_a_ceiling() {
    let frame = 1. / 24.;
    assert_eq!(choose(0.014, frame, 0.1), 40);
    assert_eq!(choose(0.0045, frame, 0.1), 40);
    assert_eq!(choose(0.0045, frame, 0.45), 100);
    assert_eq!(choose(0.0045, frame, 4.5), 1000);
}

#[test]
fn status_indices_match_core_wgsl() {
    let expected = [
        ("STATUS_FLAGS", STATUS_FLAGS),
        ("STATUS_BODY_LINKS", STATUS_BODY_LINKS),
        ("STATUS_BODY_TOUCHES", STATUS_BODY_TOUCHES),
        ("STATUS_BODY_TOUCH_COUNT", STATUS_BODY_TOUCH_COUNT),
        ("STATUS_BEND_URGE", STATUS_BEND_URGE),
        ("STATUS_BEND_URGE_FRAC", STATUS_BEND_URGE_FRAC),
        ("STATUS_NEED_PAIRS", STATUS_NEED_PAIRS),
        ("STATUS_NEED_CONTACTS", STATUS_NEED_CONTACTS),
        ("STATUS_NEED_CUTS", STATUS_NEED_CUTS),
        ("STATUS_STRAY", STATUS_STRAY),
        ("STATUS_CROSSING", STATUS_CROSSING),
        ("STATUS_MORE", STATUS_MORE),
        ("STATUS_ALL_CUTS", STATUS_ALL_CUTS),
        ("STATUS_ALL_TIES", STATUS_ALL_TIES),
        ("STATUS_ROUNDS", STATUS_ROUNDS),
        ("STATUS_TOUCHING", STATUS_TOUCHING),
        ("STATUS_LET_THROUGH", STATUS_LET_THROUGH),
        ("STATUS_TANGLES", STATUS_TANGLES),
        ("STATUS_SEARCHES", STATUS_SEARCHES),
        ("STATUS_MEAN", STATUS_MEAN),
        ("STATUS_WIDEST", STATUS_WIDEST),
        ("STATUS_PUSHED", STATUS_PUSHED),
        ("STATUS_MOST_NEAR", STATUS_MOST_NEAR),
        ("STATUS_CLOSE", STATUS_CLOSE),
        ("STATUS_NEED_MEETS", STATUS_NEED_MEETS),
        ("STATUS_WILD", STATUS_WILD),
    ];
    let mut parsed = Vec::new();
    for line in include_str!("core.wgsl").lines() {
        let Some(rest) = line.trim().strip_prefix("const STATUS_") else {
            continue;
        };
        let (name_tail, rhs) = rest.split_once('=').expect("STATUS_ const has '='");
        let name = format!("STATUS_{}", name_tail.split(':').next().unwrap().trim());
        let value = rhs
            .split(';')
            .next()
            .unwrap()
            .trim()
            .strip_suffix('u')
            .expect("STATUS_ const has 'u' suffix")
            .parse::<usize>()
            .expect("STATUS_ const is a usize");
        parsed.push((name, value));
    }
    let expected: Vec<(String, usize)> = expected
        .into_iter()
        .map(|(k, v)| (k.to_owned(), v))
        .collect();
    assert_eq!(parsed, expected);
}
