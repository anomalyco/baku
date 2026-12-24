//! Substep loop. Stages own their buffers and kernels and run in a fixed order.
use super::assembly::Assembly;
use super::gpu::{self, Access};
use super::{Body, Config, Frame, Garment};
use crate::{Point, Result};
use ba_fluid_gpu::gpu_context::GpuContext;
use bytemuck::{Pod, Zeroable};
use std::ops::Range;
use std::sync::Arc;
use wgpu::{Buffer, BufferUsages as Usage, ComputePass};

pub(crate) type V = [f32; 4];
pub(crate) const STATUS_WORDS: usize = 64;
/// Set in status word 0 by a stage whose buffers were too small. The frame is
/// then restored, the buffers grown and the frame run again.
pub(crate) const FAIL_CAPACITY: u32 = 2;
const FAIL_STATE: u32 = 1;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Substep {
    gravity: V,
    time: V,
    counts: [u32; 4],
}

/// Cloth state shared by all stages. Garments are concatenated in input order.
pub(crate) struct Core {
    pub ctx: Arc<GpuContext>,
    pub vertices: usize,
    pub triangles: usize,
    /// Bind group 0: substep uniform, `x`, `origin`, `v`, `status`.
    pub layout: wgpu::BindGroupLayout,
    pub position: Buffer,
    pub origin: Buffer,
    pub velocity: Buffer,
    pub status: Buffer,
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
pub(crate) trait Stage: Send {
    /// Uploads what this frame needs. `seconds` is the time at its start.
    fn begin_frame(&mut self, core: &Core, frame: &Frame, dt: f32, seconds: f32) -> Result<()>;
    /// Bind group 0 is set. Set group 1 and pipelines, then dispatch.
    fn encode(&self, core: &Core, pass: &mut ComputePass<'_>, tick: Tick);
    /// Buffers of fixed size to save and restore with the cloth state.
    fn state(&self) -> Vec<&Buffer> {
        vec![]
    }
    /// Called with the status words after `FAIL_CAPACITY`. True when something grew.
    fn grow(&mut self, _core: &Core, _status: &[u32]) -> Result<bool> {
        Ok(false)
    }
}

pub struct Simulation {
    core: Core,
    config: Config,
    ranges: Vec<Range<usize>>,
    body_vertices: usize,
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
    stages: Vec<Box<dyn Stage>>,
    checkpoint: Vec<Buffer>,
    frame: u32,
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
        let state = [&self.position, &self.origin, &self.velocity, &self.status];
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
        config.validate()?;
        for body in bodies {
            body.validate()?;
        }
        let assembly = Assembly::new(garments)?;
        let n = assembly.positions.len();
        let positions: Vec<V> = assembly
            .positions
            .iter()
            .zip(&assembly.inverse_mass)
            .zip(&assembly.pins)
            .map(|((p, w), pin)| [p[0], p[1], p[2], if *pin == 1. { 0. } else { *w }])
            .collect();
        let write = [Access::Write; 4];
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
            status: gpu::storage::<u32>(&ctx, "cloth status", STATUS_WORDS, Usage::empty())?,
            ctx: ctx.clone(),
        };
        let goals: Vec<[V; 2]> = assembly
            .positions
            .iter()
            .zip(&assembly.pins)
            .map(|(p, pin)| [[p[0], p[1], p[2], *pin], [p[0], p[1], p[2], 0.]])
            .collect();
        let goal = gpu::upload(&ctx, "cloth goals", &goals)?;
        let layout = gpu::layout(&ctx, "cloth step", &[Access::Read], false);
        let module = gpu::shader(&ctx, "cloth step", include_str!("step.wgsl"));
        let kernel = |entry| gpu::kernel(&ctx, &module, entry, &core.layout, Some(&layout));
        let stride = size_of::<Substep>()
            .next_multiple_of(ctx.device.limits().min_uniform_buffer_offset_alignment as usize);
        let uniform = substeps(&ctx, stride, 1);
        let mut sim = Self {
            ranges: assembly.ranges.clone(),
            body_vertices: bodies.iter().map(|b| b.positions.len()).sum(),
            own: gpu::bind(&ctx, &layout, &[&goal]),
            goal,
            goals,
            predict: kernel("predict"),
            finish: kernel("finish"),
            shared: core.share(&uniform),
            uniform,
            stride,
            forces: super::forces(&core, &config, &assembly)?,
            stages: super::stages(&core, &config, &assembly, bodies)?,
            checkpoint: vec![],
            frame: 0,
            core,
            config,
        };
        sim.checkpoint = sim
            .live()
            .into_iter()
            .map(|b| {
                ctx.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("cloth checkpoint"),
                    size: b.size(),
                    usage: Usage::COPY_DST | Usage::COPY_SRC,
                    mapped_at_creation: false,
                })
            })
            .collect();
        Ok(sim)
    }

    fn live(&self) -> Vec<&Buffer> {
        let stages = self.forces.iter().chain(&self.stages);
        [&self.core.position, &self.core.velocity]
            .into_iter()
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

    fn begin(&mut self, frame: &Frame, count: u32) -> Result<()> {
        let dt = 1. / (self.config.fps * count as f32);
        let seconds = self.frame as f32 / self.config.fps;
        for (i, g) in self.goals.iter_mut().enumerate() {
            let hold = g[0][3];
            g[0] = [g[1][0], g[1][1], g[1][2], hold];
            if let Some(t) = frame.targets.get(i) {
                g[1][..3].copy_from_slice(t);
            }
        }
        let bytes = self.stride * count as usize;
        if (self.uniform.size() as usize) < bytes {
            self.uniform = substeps(&self.core.ctx, self.stride, count);
            self.shared = self.core.share(&self.uniform);
        }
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

    fn run(&self, count: u32, restore: bool) {
        let ctx = &self.core.ctx;
        let mut encoder = ctx.device.create_command_encoder(&Default::default());
        encoder.clear_buffer(&self.core.status, 0, None);
        for (live, kept) in self.live().into_iter().zip(&self.checkpoint) {
            let (from, to) = if restore { (kept, live) } else { (live, kept) };
            encoder.copy_buffer_to_buffer(from, 0, to, 0, live.size());
        }
        let mut pass = encoder.begin_compute_pass(&Default::default());
        let vertices = self.core.vertices;
        for index in 0..count {
            let offset = index * self.stride as u32;
            let tick = Tick {
                index,
                count,
                offset,
            };
            pass.set_bind_group(0, &self.shared, &[offset]);
            for stage in &self.forces {
                stage.encode(&self.core, &mut pass, tick);
            }
            pass.set_bind_group(1, &self.own, &[]);
            pass.set_pipeline(&self.predict);
            self.core.dispatch(&mut pass, vertices, 256);
            for stage in &self.stages {
                stage.encode(&self.core, &mut pass, tick);
            }
            pass.set_bind_group(1, &self.own, &[]);
            pass.set_pipeline(&self.finish);
            self.core.dispatch(&mut pass, vertices, 256);
        }
        drop(pass);
        ctx.queue.submit([encoder.finish()]);
    }

    /// Runs one frame and returns the vertices of all garments in the world.
    pub fn advance(&mut self, frame: &Frame) -> Result<Vec<Point>> {
        if !frame.targets.is_empty() {
            crate::points(frame.targets, self.core.vertices)?;
        }
        if !frame.bodies.is_empty() {
            crate::points(frame.bodies, self.body_vertices)?;
        }
        let count = self.config.substeps.unwrap_or(40);
        self.begin(frame, count)?;
        self.run(count, false);
        loop {
            let ctx = &self.core.ctx;
            let status: Vec<u32> = ctx
                .read_buffer_typed(&self.core.status, STATUS_WORDS)
                .map_err(|e| e.to_string())?;
            if status[0] & FAIL_CAPACITY != 0 {
                let mut grew = false;
                for stage in self.forces.iter_mut().chain(&mut self.stages) {
                    grew |= stage.grow(&self.core, &status)?;
                }
                if !grew {
                    return Err("cloth ran out of GPU memory for its contacts".into());
                }
                self.run(count, true);
                continue;
            }
            if status[0] & FAIL_STATE != 0 {
                return Err(format!("cloth became unstable in frame {}", self.frame + 1));
            }
            let points: Vec<V> = ctx
                .read_buffer_typed(&self.core.position, self.core.vertices)
                .map_err(|e| e.to_string())?;
            self.frame += 1;
            return Ok(points.iter().map(|p| [p[0], p[1], p[2]]).collect());
        }
    }
}

#[cfg(test)]
impl Simulation {
    pub(crate) fn set_velocity(&self, velocity: &[V]) {
        let queue = &self.core.ctx.queue;
        queue.write_buffer(&self.core.velocity, 0, bytemuck::cast_slice(velocity));
    }

    pub(crate) fn velocity(&self) -> Result<Vec<V>> {
        self.core
            .ctx
            .read_buffer_typed(&self.core.velocity, self.core.vertices)
            .map_err(|e| e.to_string())
    }
}
