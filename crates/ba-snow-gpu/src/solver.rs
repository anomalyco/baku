use std::{collections::HashMap, sync::Arc};

use bytemuck::{Pod, Zeroable};
use glam::{Quat, Vec3};
use wgpu::{Buffer, BufferUsages as Usage};

use crate::{
    SnowCollider, SnowConfig, SnowError, SnowParticle, SnowResult,
    gpu::{
        Access::{self, Read as R, Uniform as U, Write as W},
        Clock, Kernel, Staging, dynamic_layout, shader, storage,
    },
    sdf::MeshSdf,
};
use ba_fluid_gpu::{
    collider::{ColliderPose, ColliderShape, TriangleMeshData},
    gpu_context::GpuContext,
};

pub(crate) const COMMON: &str = include_str!("../shaders/common.wgsl");
pub(crate) const COLLIDER: &str = include_str!("../shaders/collider.wgsl");
const FIXED: f32 = 262_144.0;
/// Cells kept free around the requested bounds: two blocks for the stencil
/// and two in which leaving snow is caught.
const PAD: u32 = 16;
const UNIFORM_STRIDE: u64 = 256;
const COUNTERS: u64 = 16;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub(crate) struct FrameUniform {
    pub pages: [u32; 4],
    pub origin_dx: [f32; 4],
    pub gravity: [f32; 4],
    pub unit: [f32; 4],
    pub control: [u32; 4],
    pub wake: [f32; 4],
    pub carry: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct MaterialUniform([[f32; 4]; 6]);

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Shape {
    kind: [u32; 4],
    dims: [u32; 4],
    origin: [f32; 4],
    p0: [f32; 4],
    p1: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Pose {
    rotation: [f32; 4],
    origin: [f32; 4],
    linear: [f32; 4],
    angular: [f32; 4],
}

/// Contact impulse one collider received over a frame.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct ContactLoad {
    /// Newton second.
    pub impulse: [f32; 3],
    /// About the world origin, newton metre second.
    pub angular_impulse: [f32; 3],
}

/// Partition of `0..steps` into sort batches preserving even parity when `sorts <= steps`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SortBatchPlan {
    pub sorts: u32,
    pub every: u32,
    pub batches: Vec<(u32, u32)>,
    /// True when `batches.len()` is odd (only reachable for `sorts > steps`),
    /// requiring a trailing layout pass and `layout_side ^= 1` to keep the live
    /// grid on the settled side.
    pub trailing_layout_flip: bool,
}

/// Compute the exact sort-batch partition used by [`SnowSolver::step_frame`].
pub fn sort_batch_plan(steps: u32, raw_every: u32) -> SortBatchPlan {
    let raw_every = raw_every.max(1);
    // Both parities return to their start only after an even number of sorts.
    let sorts = steps.div_ceil(raw_every).next_multiple_of(2);
    let every = if sorts == 0 {
        1
    } else {
        steps.div_ceil(sorts).max(1)
    };
    let mut batches = Vec::with_capacity(sorts as usize);
    let mut done = 0u32;
    let mut step = 0u32;
    while step < steps {
        done += 1;
        // Spread substeps evenly across the even `sorts` count so we do not
        // finish one batch early on an odd parity (every batch stays <= `every`).
        let end = if sorts <= steps {
            ((u64::from(done) * u64::from(steps)) / u64::from(sorts)) as u32
        } else {
            (step + every).min(steps)
        };
        batches.push((step, end));
        step = end;
    }
    SortBatchPlan {
        sorts,
        every,
        trailing_layout_flip: done % 2 == 1,
        batches,
    }
}

#[derive(Debug, Clone, Default)]
pub struct SnowStats {
    pub frame: u32,
    pub substeps: u32,
    pub sorts: u32,
    pub particles: u32,
    /// Particles stepped next frame; the rest lie still at no cost.
    pub active: u32,
    pub blocks: u32,
    pub active_blocks: u32,
    pub grid_blocks: u32,
    /// Snow removed at the world bounds since the start.
    pub escaped: u32,
    /// Particle or node steps held back by the per-step travel limit this frame.
    pub limited: u32,
    pub max_speed: f32,
    /// GPU milliseconds by pass, when `BA_SNOW_TIMINGS` is set.
    pub timings: Vec<(&'static str, f64)>,
}

/// Buffer names; parity-dependent ones resolve through [`State`].
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub(crate) enum Slot {
    Now,
    Sort,
    Materials,
    Place(u8),
    StrainA(u8),
    StrainB(u8),
    Motion(u8),
    WetStain(u8),
    Pages(u8),
    Keys(u8),
    Grid(u8),
    NearIn,
    NearOut,
    Blocks,
    Sums,
    Touch,
    Tally,
    Bins,
    Spot,
    Counters,
    Chunks,
    Args,
    Shapes,
    Poses,
    PosesNext,
    Lattice,
    Load,
    FullPages,
    FullKeys,
    Found,
    Cells,
    CellChunks,
    Stir,
    Busy,
    Bricks,
    BrickKeys,
    BrickInfo,
    BrickChunks,
    Field,
    RoughField,
    Totals,
    MeshArgs,
    Vertices,
    Triangles,
}
use Slot::*;

struct Pass {
    kernel: Kernel,
    /// Slots written for particle parity 0 and layout parity 0.
    slots: Vec<(u32, Slot)>,
    substep: bool,
}

pub struct SnowSolver {
    pub(crate) ctx: Arc<GpuContext>,
    pub(crate) config: SnowConfig,
    pub(crate) pages: [u32; 3],
    pub(crate) origin: Vec3,
    passes: HashMap<&'static str, Pass>,
    groups: HashMap<(&'static str, u8, u8), wgpu::BindGroup>,
    pub(crate) buffers: HashMap<Slot, Buffer>,
    substeps_uniform: Buffer,
    substeps_group: Option<wgpu::BindGroup>,
    pub(crate) substeps_layout: wgpu::BindGroupLayout,
    pub(crate) coupling: Option<crate::coupling::CouplingGpu>,
    pub(crate) clock: Option<Clock>,
    pub(crate) particle_side: u8,
    layout_side: u8,
    pub(crate) particles: u32,
    pub(crate) particle_capacity: u32,
    grid_capacity: u32,
    full_capacity: u32,
    frame: u32,
    pub(crate) sorted: bool,
    max_speed: f32,
    /// Highest log compaction anywhere; sets how stiff the snow really is.
    densest: f32,
    /// Step length the stored grid velocities are expressed in.
    grid_dt: f32,
    pub(crate) stats: SnowStats,
    contact: Vec<ContactLoad>,
    pub(crate) mesh_capacity: crate::mesher::MeshCapacity,
    pub(crate) staging: Staging,
}

fn other(slot: Slot, p: u8, l: u8) -> Slot {
    match slot {
        Place(s) => Place(s ^ p),
        StrainA(s) => StrainA(s ^ p),
        StrainB(s) => StrainB(s ^ p),
        Motion(s) => Motion(s ^ p),
        WetStain(s) => WetStain(s ^ p),
        Pages(s) => Pages(s ^ l),
        Keys(s) => Keys(s ^ l),
        Grid(s) => Grid(s ^ l),
        s => s,
    }
}

fn hash(mut x: u32) -> u32 {
    x ^= x >> 16;
    x = x.wrapping_mul(0x7feb_352d);
    x ^= x >> 15;
    x = x.wrapping_mul(0x846c_a68b);
    x ^ (x >> 16)
}

fn lattice_noise(p: Vec3, seed: u32) -> f32 {
    let i = p.floor();
    let f = p - i;
    let f = f * f * (Vec3::splat(3.0) - 2.0 * f);
    let i = i.as_ivec3();
    let at = |x: i32, y: i32, z: i32| {
        let h = hash((i.x + x) as u32 ^ hash((i.y + y) as u32 ^ hash((i.z + z) as u32 ^ seed)));
        h as f32 / u32::MAX as f32
    };
    let row = |y, z| at(0, y, z) + (at(1, y, z) - at(0, y, z)) * f.x;
    let sheet = |z| row(0, z) + (row(1, z) - row(0, z)) * f.y;
    sheet(0) + (sheet(1) - sheet(0)) * f.z
}

/// Strength varies in lumps a few cells wide, which is what makes broken snow
/// come apart in clods instead of a uniform crumble.
fn strength_noise(cells: Vec3) -> f32 {
    let n = 0.66 * lattice_noise(cells / 6.0, 11) + 0.34 * lattice_noise(cells / 2.1, 23);
    ((n - 0.5) * 2.6 + 0.5).clamp(0.0, 1.0)
}

impl SnowSolver {
    pub fn new(config: SnowConfig) -> SnowResult<Self> {
        Self::with_context(GpuContext::acquire()?, config)
    }

    pub fn with_context(ctx: Arc<GpuContext>, config: SnowConfig) -> SnowResult<Self> {
        config.validate()?;
        let mut pages = [0u32; 3];
        for (axis, n) in pages.iter_mut().enumerate() {
            let cells =
                ((config.max[axis] - config.min[axis]) / config.cell).ceil() + (2 * PAD) as f32;
            if cells > 16_384.0 {
                return Err(SnowError::InvalidConfig(format!(
                    "bounds span {cells} cells on axis {axis}; positions address 16384. Use larger cells or tighter bounds"
                )));
            }
            *n = (cells as u32).div_ceil(4);
        }
        let origin = Vec3::from(config.min) - Vec3::splat(PAD as f32 * config.cell);
        let substeps_layout = dynamic_layout(&ctx);
        let substeps_uniform = ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("snow substeps"),
            size: UNIFORM_STRIDE,
            usage: Usage::UNIFORM | Usage::COPY_DST,
            mapped_at_creation: false,
        });
        let mut solver = Self {
            clock: Clock::new(&ctx),
            passes: passes(&ctx, &substeps_layout),
            groups: HashMap::new(),
            buffers: HashMap::new(),
            substeps_uniform,
            substeps_group: None,
            substeps_layout,
            coupling: None,
            particle_side: 0,
            layout_side: 0,
            particles: 0,
            particle_capacity: 0,
            grid_capacity: 0,
            full_capacity: 0,
            frame: 0,
            sorted: false,
            max_speed: 0.0,
            densest: 0.0,
            grid_dt: 0.0,
            stats: SnowStats::default(),
            contact: vec![ContactLoad::default(); config.colliders.len()],
            mesh_capacity: Default::default(),
            staging: Default::default(),
            ctx,
            config,
            pages,
            origin,
        };
        solver.create_static()?;
        solver.grow_grid(256)?;
        solver.grow_full(256)?;
        solver.grow_particles(1)?;
        Ok(solver)
    }

    pub(crate) fn page_count(&self) -> SnowResult<u64> {
        let [x, y, z] = self.pages.map(u64::from);
        Ok(x * y * z)
    }

    pub(crate) fn put(
        &mut self,
        slot: Slot,
        label: &'static str,
        bytes: u64,
        extra: Usage,
    ) -> SnowResult<()> {
        let buffer = storage(&self.ctx, label, bytes, extra)?;
        self.buffers.insert(slot, buffer);
        self.groups.clear();
        Ok(())
    }

    fn upload<T: Pod>(&mut self, slot: Slot, label: &'static str, data: &[T]) -> SnowResult<()> {
        let bytes: &[u8] = bytemuck::cast_slice(data);
        if self
            .buffers
            .get(&slot)
            .is_none_or(|b| b.size() < bytes.len() as u64)
        {
            self.put(slot, label, bytes.len() as u64, Usage::empty())?;
        }
        self.ctx.queue.write_buffer(&self.buffers[&slot], 0, bytes);
        Ok(())
    }

    fn create_static(&mut self) -> SnowResult<()> {
        for slot in [Now, Sort] {
            let buffer = self.ctx.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("snow frame"),
                size: size_of::<FrameUniform>() as u64,
                usage: Usage::UNIFORM | Usage::COPY_DST,
                mapped_at_creation: false,
            });
            self.buffers.insert(slot, buffer);
        }
        let pages = self.page_count()? * 4;
        self.put(Pages(0), "snow pages", pages, Usage::empty())?;
        self.put(Pages(1), "snow pages", pages, Usage::empty())?;
        self.put(FullPages, "snow pages", pages, Usage::empty())?;
        self.put(Stir, "snow stir", pages, Usage::empty())?;
        self.put(Busy, "snow busy", pages, Usage::empty())?;
        self.put(Counters, "snow counters", COUNTERS * 4, Usage::empty())?;
        self.put(Args, "snow args", 16 * 16, Usage::INDIRECT)?;
        self.put(
            Load,
            "snow load",
            self.config.colliders.len().max(1) as u64 * 48,
            Usage::empty(),
        )?;

        let mut shapes = Vec::new();
        let mut lattice: Vec<f32> = Vec::new();
        for c in &self.config.colliders {
            let mut s = Shape::zeroed();
            s.kind[2] = u32::MAX;
            match &c.solid.shape {
                ColliderShape::Plane { normal, offset } => {
                    let n = Vec3::from(*normal);
                    s.p0 = (n / n.length()).extend(0.0).to_array();
                    s.p1[3] = offset / n.length();
                }
                ColliderShape::Box {
                    center,
                    half_extents,
                } => {
                    s.kind[0] = 1;
                    s.p0 = Vec3::from(*center).extend(0.0).to_array();
                    s.p1 = Vec3::from(*half_extents).extend(0.0).to_array();
                }
                ColliderShape::Sphere { center, radius } => {
                    s.kind[0] = 2;
                    s.p0 = Vec3::from(*center).extend(*radius).to_array();
                }
                ColliderShape::Capsule { a, b, radius } => {
                    s.kind[0] = 3;
                    s.p0 = Vec3::from(*a).extend(*radius).to_array();
                    s.p1 = Vec3::from(*b).extend(0.0).to_array();
                }
                ColliderShape::Cylinder {
                    center,
                    radius,
                    half_height,
                } => {
                    s.kind[0] = 4;
                    s.p0 = Vec3::from(*center).extend(*radius).to_array();
                    s.p1[3] = *half_height;
                }
                ColliderShape::TriangleMesh(mesh) => {
                    let sdf = build_collider_sdf(
                        c,
                        mesh,
                        self.config.cell,
                        self.config.min,
                        self.config.max,
                    )?;
                    s.kind[0] = 5;
                    s.kind[1] = u32::try_from(lattice.len()).map_err(|_| {
                        SnowError::InvalidGeometry(
                            "collider lattices exceed 32-bit addressing".into(),
                        )
                    })?;
                    s.dims = [sdf.dims[0], sdf.dims[1], sdf.dims[2], 0];
                    s.origin = [sdf.origin[0], sdf.origin[1], sdf.origin[2], sdf.voxel];
                    lattice.extend_from_slice(&sdf.phi);
                }
            }
            shapes.push(s);
        }
        if shapes.is_empty() {
            shapes.push(Shape::zeroed());
        }
        if lattice.is_empty() {
            lattice.push(0.0);
        }
        self.upload(Shapes, "snow solids", &shapes)?;
        self.upload(Lattice, "snow lattice", &lattice)
    }

    fn mask_words(&self) -> u32 {
        (self.config.colliders.len() as u32).div_ceil(32)
    }

    fn grow_grid(&mut self, blocks: u32) -> SnowResult<()> {
        let old_capacity = self.grid_capacity;
        let n = u64::from(blocks);
        let live = [Grid(self.layout_side), Keys(self.layout_side)]
            .map(|s| (s, self.buffers.get(&s).cloned()));
        for side in 0..2 {
            self.put(Grid(side), "snow grid", n * 64 * 16, Usage::empty())?;
            self.put(Keys(side), "snow keys", (n + 1) * 4, Usage::empty())?;
        }
        self.put(Sums, "snow sums", n * 64 * 16, Usage::empty())?;
        self.put(Blocks, "snow blocks", n * 16, Usage::empty())?;
        self.put(NearIn, "snow near", n * 27 * 4, Usage::empty())?;
        self.put(NearOut, "snow near", n * 27 * 4, Usage::empty())?;
        self.put(Tally, "snow tally", n * 12, Usage::empty())?;
        self.put(Bins, "snow bins", n * 256, Usage::empty())?;
        self.put(
            Touch,
            "snow touch",
            n * 4 * u64::from(self.mask_words().max(1)),
            Usage::empty(),
        )?;
        self.put(Chunks, "snow chunks", (n / 256 + 2) * 4, Usage::empty())?;
        let mut encoder = self.ctx.device.create_command_encoder(&Default::default());
        for (slot, buffer) in live {
            if let Some(old) = buffer {
                let bytes = match slot {
                    Grid(_) => u64::from(old_capacity) * 1024,
                    _ => u64::from(old_capacity) * 4,
                };
                encoder.copy_buffer_to_buffer(&old, 0, &self.buffers[&slot], 0, bytes);
                if let Keys(_) = slot {
                    encoder.copy_buffer_to_buffer(&old, bytes, &self.buffers[&slot], n * 4, 4);
                }
            }
        }
        encoder.clear_buffer(&self.buffers[&Pages(self.layout_side ^ 1)], 0, None);
        self.ctx.queue.submit([encoder.finish()]);
        self.grid_capacity = blocks;
        Ok(())
    }

    fn grow_full(&mut self, blocks: u32) -> SnowResult<()> {
        let n = u64::from(blocks);
        self.put(FullKeys, "snow full keys", (n + 1) * 4, Usage::empty())?;
        self.put(Found, "snow found", n * 4, Usage::empty())?;
        self.put(Cells, "snow cells", (n + 5) * 256, Usage::empty())?;
        self.put(
            CellChunks,
            "snow cell chunks",
            (n / 4 + 260 + 65_536) * 4,
            Usage::empty(),
        )?;
        let mut encoder = self.ctx.device.create_command_encoder(&Default::default());
        encoder.clear_buffer(&self.buffers[&FullPages], 0, None);
        self.ctx.queue.submit([encoder.finish()]);
        self.full_capacity = blocks;
        Ok(())
    }

    fn grow_particles(&mut self, count: u32) -> SnowResult<()> {
        let n = u64::from(count);
        let old = [
            Place(self.particle_side),
            StrainA(self.particle_side),
            StrainB(self.particle_side),
            Motion(self.particle_side),
        ]
        .map(|s| (s, self.buffers.get(&s).cloned()));
        let old_wet = self
            .coupling
            .as_ref()
            .and_then(|_| self.buffers.get(&WetStain(self.particle_side)).cloned());
        for side in 0..2 {
            self.put(Place(side), "snow place", n * 16, Usage::empty())?;
            self.put(StrainA(side), "snow strain", n * 16, Usage::empty())?;
            self.put(StrainB(side), "snow strain", n * 16, Usage::empty())?;
            self.put(Motion(side), "snow motion", n * 16, Usage::empty())?;
            if self.coupling.is_some() {
                self.put(WetStain(side), "snow wet stain", n * 16, Usage::empty())?;
            }
        }
        self.put(Spot, "snow spot", n * 8, Usage::empty())?;
        let mut encoder = self.ctx.device.create_command_encoder(&Default::default());
        for (slot, buffer) in old {
            if let Some(buffer) = buffer.filter(|_| self.particles > 0) {
                encoder.copy_buffer_to_buffer(
                    &buffer,
                    0,
                    &self.buffers[&slot],
                    0,
                    u64::from(self.particles) * 16,
                );
            }
        }
        if let Some(buffer) = old_wet.filter(|_| self.particles > 0) {
            encoder.copy_buffer_to_buffer(
                &buffer,
                0,
                &self.buffers[&WetStain(self.particle_side)],
                0,
                u64::from(self.particles) * 16,
            );
        }
        self.ctx.queue.submit([encoder.finish()]);
        self.particle_capacity = count;
        Ok(())
    }

    pub(crate) fn buffer(&self, slot: Slot) -> &Buffer {
        &self.buffers[&slot]
    }

    /// Brings solids and room for `settling` new points up to date.
    pub(crate) fn prepare_air(&mut self, settling: u32) -> SnowResult<()> {
        if !self.buffers.contains_key(&Poses) || !self.buffers.contains_key(&Materials) {
            let now = self.uniform(self.frame.max(1), 1.0);
            self.ctx
                .queue
                .write_buffer(&self.buffers[&Now], 0, bytemuck::bytes_of(&now));
            let poses = self.pose_table(self.frame.max(1));
            self.upload(Poses, "snow poses", &poses)?;
            let table = self.material_table();
            self.upload(Materials, "snow materials", &table)?;
        }
        let needed = self.particles.saturating_add(settling);
        if needed > self.particle_capacity {
            self.grow_particles(needed.saturating_add(needed / 4))?;
        }
        Ok(())
    }

    /// Points were added, thinned or removed on the GPU since the last sort.
    pub(crate) fn disturbed(&mut self) {
        self.sorted = false;
    }

    pub fn config(&self) -> &SnowConfig {
        &self.config
    }

    pub fn frame(&self) -> u32 {
        self.frame
    }

    pub fn stats(&self) -> &SnowStats {
        &self.stats
    }

    /// Contact impulse per collider over the last frame; zero unless
    /// [`SnowConfig::measure_contact`] is set.
    pub fn contact(&self) -> &[ContactLoad] {
        &self.contact
    }

    /// Adds snow between frames. Points with zero velocity start at rest
    /// under their overburden and wake when something reaches them.
    pub fn add(&mut self, points: &[SnowParticle], at_rest: bool) -> SnowResult<()> {
        if points.is_empty() {
            return Ok(());
        }
        let total =
            u32::try_from(u64::from(self.particles) + points.len() as u64).map_err(|_| {
                SnowError::Overflow {
                    kind: "snow particles",
                    needed: points.len() as u64,
                    capacity: u32::MAX.into(),
                }
            })?;
        let cell = self.config.cell;
        let mut place = Vec::with_capacity(points.len());
        let mut a = Vec::with_capacity(points.len());
        let mut b = Vec::with_capacity(points.len());
        let up = -Vec3::from(self.config.gravity);
        let mut keys = Vec::with_capacity(points.len());
        let limit = Vec3::from(self.pages.map(|n| (n * 4) as f32)) - Vec3::splat(8.6);
        for (i, p) in points.iter().enumerate() {
            let m = self
                .config
                .materials
                .get(p.material as usize)
                .ok_or_else(|| {
                    SnowError::InvalidConfig(format!(
                        "particle {i} uses missing material {}",
                        p.material
                    ))
                })?;
            let x = (Vec3::from(p.position) - self.origin) / cell;
            if !x.is_finite() || x.min_element() < 8.6 || (limit - x).min_element() < 0.0 {
                return Err(SnowError::InvalidConfig(format!(
                    "snow at {:?} lies outside the bounds",
                    p.position
                )));
            }
            if !(p.fill > 0.0 && p.fill <= 1.0) || !Vec3::from(p.velocity).is_finite() {
                return Err(SnowError::InvalidConfig(format!(
                    "particle {i} has invalid fill or velocity"
                )));
            }
            let fixed = (x * FIXED).round().to_array().map(|v| v as u32);
            place.push([fixed[0], fixed[1], fixed[2], p.compaction.to_bits()]);
            let noise = (strength_noise(x) * 255.0) as u32;
            let mut attr = p.material
                | (((p.fill * 1023.0).round() as u32).max(1) << 8)
                | (noise << 18)
                | ((hash(self.particles + i as u32) >> 28) << 28);
            if at_rest {
                let stiff = (m.stiffening * p.compaction.clamp(-0.7, m.stiff_limit())).exp();
                let load = -m.density * up.length() * p.overburden.max(0.0)
                    / ((m.bulk() + 4.0 / 3.0 * m.shear()) * stiff);
                a.push([0.0, 0.0, load, p.damage]);
            } else {
                attr |= 1 << 26;
                let v = Vec3::from(p.velocity);
                a.push([v.x, v.y, v.z, p.damage]);
            }
            b.push([0.0, 0.0, 0.0, f32::from_bits(attr)]);
            let block = fixed.map(|v| ((v - 131_072) >> 20) as u64);
            let key = block[0]
                + u64::from(self.pages[0]) * (block[1] + u64::from(self.pages[1]) * block[2]);
            if keys.last() != Some(&key) {
                keys.push(key);
            }
        }
        if total > self.particle_capacity {
            let grown = if self.particles == 0 {
                total
            } else {
                total.saturating_add(total / 4)
            };
            self.grow_particles(grown)?;
        }
        keys.sort_unstable();
        keys.dedup();
        let blocks = keys.len() as u32;
        let needed = self.stats.blocks + blocks;
        if needed + needed / 4 > self.full_capacity {
            self.grow_full(needed + needed / 2 + 256)?;
        }
        let at = u64::from(self.particles) * 16;
        let q = &self.ctx.queue;
        q.write_buffer(
            &self.buffers[&Place(self.particle_side)],
            at,
            bytemuck::cast_slice(&place),
        );
        q.write_buffer(
            &self.buffers[&StrainA(self.particle_side)],
            at,
            bytemuck::cast_slice(&a),
        );
        q.write_buffer(
            &self.buffers[&StrainB(self.particle_side)],
            at,
            bytemuck::cast_slice(&b),
        );
        if self.coupling.is_some() {
            let wet: Vec<[f32; 4]> = points
                .iter()
                .map(|p| {
                    let w = self
                        .config
                        .materials
                        .get(p.material as usize)
                        .map_or(0.0, |m| m.wetness);
                    crate::coupling::pack_wet_stain_init(w)
                })
                .collect();
            q.write_buffer(
                &self.buffers[&WetStain(self.particle_side)],
                at,
                bytemuck::cast_slice(&wet),
            );
        }
        self.particles = total;
        self.densest = points
            .iter()
            .map(|p| p.compaction)
            .fold(self.densest, f32::max);
        q.write_buffer(&self.buffers[&Counters], 0, bytemuck::bytes_of(&total));
        self.sorted = false;
        self.stats.blocks = needed;
        Ok(())
    }

    pub(crate) fn substeps(&self) -> u32 {
        if self.config.substeps > 0 {
            return self.config.substeps;
        }
        let c = &self.config;
        let elastic = c
            .materials
            .iter()
            .map(|m| {
                m.wave_speed(self.densest)
                    .max(m.wave_speed(self.densest + 0.12))
                    / c.courant.min(m.particle_courant())
            })
            .fold(0.0, f32::max);
        // A tool must not cross more than a third of a cell between contacts.
        let tool = 3.0
            * c.collider_speed(self.frame + 1)
                .max(c.collider_speed(self.frame));
        (elastic.max(tool) / (c.fps * c.cell)).ceil().max(1.0) as u32
    }

    pub(crate) fn dt(&self) -> f32 {
        1.0 / (self.config.fps * self.substeps() as f32)
    }

    pub(crate) fn uniform(&self, frame: u32, drift: f32) -> FrameUniform {
        let c = &self.config;
        let dt = self.dt();
        let reference = c.materials[0].density * c.spacing().powi(3);
        let g = Vec3::from(c.gravity) * dt * dt / c.cell;
        FrameUniform {
            pages: [
                self.pages[0],
                self.pages[1],
                self.pages[2],
                c.colliders.len() as u32,
            ],
            origin_dx: self.origin.extend(c.cell).to_array(),
            gravity: g.extend(drift).to_array(),
            unit: [dt, c.cell / dt, c.cell * dt * dt / reference, reference],
            control: [frame, c.rest_frames, self.mask_words(), self.grid_capacity],
            wake: [c.rest_speed, 1.0 / c.fps, 2.0, self.substeps() as f32],
            carry: [
                if self.grid_dt > 0.0 {
                    dt / self.grid_dt
                } else {
                    1.0
                },
                c.rest_speed * 1.6,
                c.collider_speed(frame) / (c.fps * c.cell),
                0.0,
            ],
        }
    }

    fn material_table(&self) -> Vec<MaterialUniform> {
        let c = &self.config;
        let dt = self.dt();
        let reference = c.materials[0].density;
        c.materials
            .iter()
            .map(|m| {
                // Frobenius norms: a shear stress s has norm sqrt(2) s.
                let norm = std::f32::consts::SQRT_2;
                let sin = m.friction_deg.to_radians().sin();
                let friction = (2.0f32 / 3.0).sqrt() * 6.0 * sin / (3.0 - sin);
                // Softening strain over one cell opens a crack of the given width.
                let opening = c.cell / m.crack_opening;
                let slip = c.cell / m.crack_slip;
                MaterialUniform([
                    [m.bulk(), 2.0 * m.shear(), m.stiffening, m.ice_limit()],
                    [m.crush, m.crush_hardening, m.tensile, m.cohesion * norm],
                    [friction, opening, slip, m.healing],
                    [
                        m.strength_hardening,
                        1.0 - (-dt / m.sinter_time).exp(),
                        m.density / reference,
                        4.0 * dt * dt / (c.cell * c.cell * reference),
                    ],
                    [
                        1.0 - m.displacement,
                        1.0 - (-dt * m.damping).exp(),
                        m.variation,
                        m.residual,
                    ],
                    [m.stiff_limit(), m.wetness, m.swelling() * norm, 0.0],
                ])
            })
            .collect()
    }

    fn pose_table(&self, frame: u32) -> Vec<Pose> {
        let n = self.substeps();
        let frame_dt = 1.0 / self.config.fps;
        let mut out = Vec::with_capacity(n as usize * self.config.colliders.len().max(1));
        for s in 0..n {
            let t = f64::from(frame) - 1.0 + f64::from(s + 1) / f64::from(n);
            for c in &self.config.colliders {
                let mut pose = Pose::zeroed();
                if !c.solid.enabled {
                    // Park it where nothing can touch it.
                    pose.rotation = Quat::IDENTITY.to_array();
                    pose.origin = [1.0e9, 1.0e9, 1.0e9, 0.0];
                    out.push(pose);
                    continue;
                }
                let p = c.pose(t, frame_dt);
                let centre = p.pivot + p.translation;
                pose.rotation = p.rotation.to_array();
                pose.origin = (centre - p.rotation * p.pivot).extend(0.0).to_array();
                pose.linear = (p.linear_velocity - p.angular_velocity.cross(centre))
                    .extend(c.friction)
                    .to_array();
                pose.angular = p.angular_velocity.extend(c.adhesion).to_array();
                out.push(pose);
            }
        }
        if out.is_empty() {
            out.push(Pose::zeroed());
        }
        out
    }

    fn bind(&mut self, name: &'static str) {
        let key = (name, self.particle_side, self.layout_side);
        if self.groups.contains_key(&key) {
            return;
        }
        let pass = &self.passes[name];
        let buffers: Vec<_> = pass
            .slots
            .iter()
            .map(|&(b, s)| {
                (
                    b,
                    &self.buffers[&other(s, self.particle_side, self.layout_side)],
                )
            })
            .collect();
        let group = pass.kernel.bind(&self.ctx, &buffers);
        self.groups.insert(key, group);
    }

    /// `at`: indirect argument row, or a direct group count.
    pub(crate) fn record(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        label: &'static str,
        list: &[(&'static str, At)],
        substep: u32,
    ) {
        for (name, _) in list {
            self.bind(name);
        }
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some(label),
            timestamp_writes: self.clock.as_ref().and_then(|c| c.writes(label)),
        });
        for &(name, at) in list {
            self.dispatch(&mut pass, name, at, substep);
        }
    }

    fn dispatch(&self, pass: &mut wgpu::ComputePass<'_>, name: &'static str, at: At, substep: u32) {
        let p = &self.passes[name];
        pass.set_pipeline(&p.kernel.pipeline);
        pass.set_bind_group(
            0,
            &self.groups[&(name, self.particle_side, self.layout_side)],
            &[],
        );
        if p.substep {
            pass.set_bind_group(
                1,
                self.substeps_group.as_ref(),
                &[substep * UNIFORM_STRIDE as u32],
            );
        }
        match at {
            At::Row(row) => {
                pass.dispatch_workgroups_indirect(&self.buffers[&Args], u64::from(row) * 16)
            }
            At::Mesh(row) => {
                pass.dispatch_workgroups_indirect(&self.buffers[&MeshArgs], u64::from(row) * 16)
            }
            At::Groups(n) => pass.dispatch_workgroups(n, 1, 1),
            At::Once => pass.dispatch_workgroups(1, 1, 1),
        }
    }

    fn encode_full_sort(&mut self, encoder: &mut wgpu::CommandEncoder) {
        self.encode_full_sort_inner(encoder, None);
    }

    fn encode_full_sort_inner(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        liq: Option<&ba_fluid_gpu::LiquidCouplingView<'_>>,
    ) {
        // A second sort in one frame must not take its own marks for motion.
        encoder.clear_buffer(&self.buffers[&Stir], 0, None);
        use At::*;
        if self.coupling.is_none() {
            self.record(
                encoder,
                "rest",
                &[
                    ("full.begin", Once),
                    ("full.forget", Row(10)),
                    ("full.claim", Row(0)),
                    ("full.plan", Once),
                    ("full.measure", Row(0)),
                    ("full.classify", Row(7)),
                    ("full.wake_near", Row(7)),
                    ("full.hold_ring", Row(7)),
                    ("full.order", Row(7)),
                    ("full.zero_cells", Row(8)),
                    ("full.count", Row(0)),
                    ("full.scan_cells", Row(8)),
                    ("full.scan_chunks", Row(9)),
                    ("full.scan_top", Once),
                    ("full.scan_finish", Row(8)),
                    ("full.move_particles", Row(0)),
                    ("full.finish", Once),
                ],
                0,
            );
        } else {
            self.record(
                encoder,
                "rest",
                &[
                    ("full.begin", Once),
                    ("full.forget", Row(10)),
                    ("full.claim", Row(0)),
                    ("full.plan", Once),
                    ("full.measure", Row(0)),
                ],
                0,
            );
            if let Some(liq) = liq {
                self.encode_wake_from_liquid(encoder, liq);
            }
            self.record(
                encoder,
                "rest",
                &[
                    ("full.classify", Row(7)),
                    ("full.wake_near", Row(7)),
                    ("full.hold_ring", Row(7)),
                    ("full.order", Row(7)),
                    ("full.zero_cells", Row(8)),
                    ("full.count", Row(0)),
                    ("full.scan_cells", Row(8)),
                    ("full.scan_chunks", Row(9)),
                    ("full.scan_top", Once),
                    ("full.scan_finish", Row(8)),
                ],
                0,
            );
            self.encode_move_wet_full(encoder);
            self.record(
                encoder,
                "rest",
                &[("full.move_particles", Row(0)), ("full.finish", Once)],
                0,
            );
        }
        self.particle_side ^= 1;
    }

    /// Rebuilds the block lists of the moving snow. Flips both parities.
    fn encode_layout(&mut self, encoder: &mut wgpu::CommandEncoder, substep: u32) {
        use At::*;
        encoder.clear_buffer(&self.buffers[&Blocks], 0, None);
        if self.coupling.is_none() {
            self.record(
                encoder,
                "sort",
                &[
                    ("layout.begin", Once),
                    ("layout.forget", Row(11)),
                    ("layout.claim", Row(1)),
                    ("layout.plan", Once),
                    ("layout.number", Row(4)),
                    ("layout.count", Row(1)),
                    ("layout.scan_bins", Row(2)),
                    ("layout.scan_chunk", Row(6)),
                    ("layout.scan_top", Once),
                    ("layout.scan_block", Row(4)),
                    ("layout.move_particles", Row(1)),
                    ("layout.halo", Row(4)),
                    ("layout.plan", Once),
                    ("layout.number_halo", Row(5)),
                    ("layout.link", Row(4)),
                    ("layout.reach", Row(5)),
                ],
                substep,
            );
        } else {
            self.record(
                encoder,
                "sort",
                &[
                    ("layout.begin", Once),
                    ("layout.forget", Row(11)),
                    ("layout.claim", Row(1)),
                    ("layout.plan", Once),
                    ("layout.number", Row(4)),
                    ("layout.count", Row(1)),
                    ("layout.scan_bins", Row(2)),
                    ("layout.scan_chunk", Row(6)),
                    ("layout.scan_top", Once),
                    ("layout.scan_block", Row(4)),
                ],
                substep,
            );
            self.encode_move_wet_layout(encoder);
            self.record(
                encoder,
                "sort",
                &[
                    ("layout.move_particles", Row(1)),
                    ("layout.halo", Row(4)),
                    ("layout.plan", Once),
                    ("layout.number_halo", Row(5)),
                    ("layout.link", Row(4)),
                    ("layout.reach", Row(5)),
                ],
                substep,
            );
        }
        self.particle_side ^= 1;
        self.layout_side ^= 1;
    }

    fn submit(&mut self, encoder: wgpu::CommandEncoder) -> SnowResult<Vec<u32>> {
        self.ctx.queue.submit([encoder.finish()]);
        Ok(self
            .ctx
            .read_buffer_typed::<u32>(&self.buffers[&Counters], COUNTERS as usize)?)
    }

    pub(crate) fn sort_all(&mut self) -> SnowResult<()> {
        let u = self.uniform(self.frame + 1, 1.0);
        self.ctx
            .queue
            .write_buffer(&self.buffers[&Sort], 0, bytemuck::bytes_of(&u));
        let poses = self.pose_table(self.frame + 1);
        self.upload(PosesNext, "snow poses", &poses)?;
        let table = self.material_table();
        self.upload(Materials, "snow materials", &table)?;
        loop {
            self.write_forget_rows();
            let mut encoder = self.ctx.device.create_command_encoder(&Default::default());
            self.encode_full_sort(&mut encoder);
            let c = self.submit(encoder)?;
            if self.outgrown(&c)? {
                continue;
            }
            self.absorb(&c)?;
            break;
        }
        self.sorted = true;
        Ok(())
    }

    /// Rows 10 and 11 cover whole key lists; the shader stops at the live count.
    fn write_forget_rows(&self) {
        let rows = [
            [self.full_capacity.div_ceil(64), 1, 1, 0],
            [self.grid_capacity.div_ceil(64), 1, 1, 0],
        ];
        self.ctx
            .queue
            .write_buffer(&self.buffers[&Args], 160, bytemuck::cast_slice(&rows));
    }

    /// A sort that ran out of block slots leaves its input untouched: make
    /// room and tell the caller to sort again.
    fn outgrown(&mut self, c: &[u32]) -> SnowResult<bool> {
        if c[7] & 2 == 0 {
            return Ok(false);
        }
        self.particle_side ^= 1;
        self.grow_full(c[4].saturating_add(c[4] / 2 + 256))?;
        self.ctx.queue.write_buffer(
            &self.buffers[&Counters],
            28,
            bytemuck::bytes_of(&(c[7] & !2)),
        );
        self.ctx.queue.write_buffer(
            &self.buffers[&Counters],
            32,
            bytemuck::bytes_of(&self.stats.escaped),
        );
        Ok(true)
    }

    fn absorb(&mut self, c: &[u32]) -> SnowResult<()> {
        if c[7] & 1 != 0 {
            return Err(SnowError::Overflow {
                kind: "snow grid blocks",
                needed: c[2].max(c[3]).into(),
                capacity: self.grid_capacity.into(),
            });
        }
        self.particles = c[0];
        let s = &mut self.stats;
        s.particles = c[0];
        s.active = c[1];
        s.blocks = c[4];
        s.active_blocks = c[5];
        s.escaped = c[8];
        s.max_speed = f32::from_bits(c[10]);
        self.max_speed = s.max_speed;
        self.densest = f32::from_bits(c[15]);
        Ok(())
    }

    pub fn step_frame(&mut self) -> SnowResult<SnowStats> {
        self.step_frame_internal(None)
    }

    pub(crate) fn step_frame_internal(
        &mut self,
        coupled: Option<(&ba_fluid_gpu::LiquidCouplingView<'_>, &crate::SnowLiquidCoupling)>,
    ) -> SnowResult<SnowStats> {
        if !self.sorted {
            self.sort_all()?;
        }
        // The stencil halo of thin, scattered snow is several times its own
        // block count, so leave generous headroom and grow before stepping.
        let want =
            u64::from(self.stats.active_blocks) * 8 + u64::from(self.stats.grid_blocks) + 1024;
        let want = want.min(self.page_count()?) as u32;
        if want > self.grid_capacity {
            self.grow_grid(want.saturating_add(want / 4))?;
        }
        if self.stats.blocks + self.stats.blocks / 2 > self.full_capacity {
            self.grow_full(self.stats.blocks * 2 + 256)?;
        }

        self.frame += 1;
        let steps = self.substeps();
        let dt = self.dt();
        let g = Vec3::from(self.config.gravity).length();
        let fastest = (self.max_speed * 1.25 + 0.3 + g / self.config.fps)
            .max(self.config.collider_speed(self.frame) * 1.25);
        let per_step = fastest * dt / self.config.cell;
        let raw_every = ((0.85 / per_step) as u32).max(1);
        let plan = sort_batch_plan(steps, raw_every);
        let every = plan.every;
        let drift = (per_step * every as f32 * 1.1).clamp(0.2, 0.98);

        let now = self.uniform(self.frame, drift);
        self.ctx
            .queue
            .write_buffer(&self.buffers[&Now], 0, bytemuck::bytes_of(&now));
        let next = self.uniform(self.frame + 1, 1.0);
        self.ctx
            .queue
            .write_buffer(&self.buffers[&Sort], 0, bytemuck::bytes_of(&next));
        let table = self.material_table();
        self.upload(Materials, "snow materials", &table)?;
        let poses = self.pose_table(self.frame);
        self.upload(Poses, "snow poses", &poses)?;
        let poses = self.pose_table(self.frame + 1);
        self.upload(PosesNext, "snow poses", &poses)?;
        self.write_substeps(steps, every);
        self.write_forget_rows();
        self.ctx.queue.write_buffer(
            &self.buffers[&Counters],
            36,
            bytemuck::cast_slice(&[0u32; 5]),
        );

        if let Some(clock) = &self.clock {
            clock.begin();
        }
        let mut encoder = self.ctx.device.create_command_encoder(&Default::default());
        encoder.clear_buffer(&self.buffers[&Load], 0, None);
        if let Some((liq, cfg)) = coupled {
            self.encode_liquid_to_snow_particles(&mut encoder, liq, cfg);
        }
        let mut done = 0;
        for &(step, end) in &plan.batches {
            self.encode_layout(&mut encoder, step);
            done += 1;
            if let Some((liq, _)) = coupled {
                self.encode_steps_coupled(&mut encoder, step, end, liq);
            } else {
                self.encode_steps(&mut encoder, step, end);
            }
        }
        if plan.trailing_layout_flip {
            // Only reachable when `sorts > steps` (odd `steps` with `every == 1`).
            // Return active particles to the starting `particle_side` so sleeping
            // particles in `counters[1]..counters[0]` stay aligned for `full_sort`.
            self.encode_layout(&mut encoder, steps - 1);
            done += 1;
            self.record(
                &mut encoder,
                "observe",
                &[("step.observe_first", At::Row(2))],
                steps - 1,
            );
            // That trailing layout never ran `grid.settle`, so the live grid and
            // its matching page table remain on the opposite layout side.
            self.layout_side ^= 1;
        } else {
            self.record(
                &mut encoder,
                "observe",
                &[("step.observe", At::Row(2))],
                steps - 1,
            );
        }
        self.encode_full_sort(&mut encoder);
        if let Some((_, cfg)) = coupled
            && cfg.stain_wicking > 0.0
        {
            self.encode_wick_stain(&mut encoder);
        }
        if let Some(clock) = &self.clock {
            clock.resolve(&mut encoder);
        }
        let c = self.submit(encoder)?;
        self.grid_dt = dt;
        if self.outgrown(&c)? {
            self.sort_all()?;
        } else {
            self.absorb(&c)?;
        }
        let timings = match &self.clock {
            Some(clock) => clock.read(&self.ctx)?,
            None => Vec::new(),
        };
        let s = &mut self.stats;
        s.frame = self.frame;
        s.substeps = steps;
        s.sorts = done;
        s.grid_blocks = c[3];
        s.limited = c[9] + c[12] + c[13];
        s.timings = timings;
        if self.config.measure_contact {
            self.read_contact()?;
        }
        Ok(self.stats.clone())
    }

    fn encode_steps(&mut self, encoder: &mut wgpu::CommandEncoder, from: u32, to: u32) {
        for name in ["step.advance_first", "step.advance", "grid.settle"] {
            self.bind(name);
        }
        if self.clock.is_some() {
            for step in from..to {
                let first = if step == from {
                    "step.advance_first"
                } else {
                    "step.advance"
                };
                self.record(encoder, "transfer", &[(first, At::Row(2))], step);
                self.record(encoder, "grid", &[("grid.settle", At::Row(3))], step);
            }
            return;
        }
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("snow steps"),
            timestamp_writes: None,
        });
        for step in from..to {
            let first = if step == from {
                "step.advance_first"
            } else {
                "step.advance"
            };
            self.dispatch(&mut pass, first, At::Row(2), step);
            self.dispatch(&mut pass, "grid.settle", At::Row(3), step);
        }
    }

    fn write_substeps(&mut self, steps: u32, every: u32) {
        let bytes = u64::from(steps) * UNIFORM_STRIDE;
        if self.substeps_uniform.size() < bytes || self.substeps_group.is_none() {
            self.substeps_uniform = self.ctx.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("snow substeps"),
                size: bytes,
                usage: Usage::UNIFORM | Usage::COPY_DST,
                mapped_at_creation: false,
            });
            self.substeps_group = Some(self.ctx.device.create_bind_group(
                &wgpu::BindGroupDescriptor {
                    label: Some("snow substeps"),
                    layout: &self.substeps_layout,
                    entries: &[wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                            buffer: &self.substeps_uniform,
                            offset: 0,
                            size: std::num::NonZeroU64::new(16),
                        }),
                    }],
                },
            ));
        }
        let mut data = vec![0u32; (bytes / 4) as usize];
        for (s, row) in data
            .as_chunks_mut::<{ (UNIFORM_STRIDE / 4) as usize }>()
            .0
            .iter_mut()
            .enumerate()
        {
            row[..4].copy_from_slice(&[s as u32, self.config.measure_contact.into(), steps, every]);
        }
        self.ctx
            .queue
            .write_buffer(&self.substeps_uniform, 0, bytemuck::cast_slice(&data));
    }

    fn read_contact(&mut self) -> SnowResult<()> {
        let raw = self
            .ctx
            .read_buffer_typed::<u32>(&self.buffers[&Load], self.config.colliders.len() * 12)?;
        for (load, words) in self.contact.iter_mut().zip(raw.as_chunks::<12>().0) {
            let wide = |i: usize| {
                let bits = u64::from(words[2 * i]) | (u64::from(words[2 * i + 1]) << 32);
                (bits as i64 as f64 / 67_108_864.0) as f32
            };
            load.impulse = [wide(0), wide(1), wide(2)];
            load.angular_impulse = [wide(3), wide(4), wide(5)];
        }
        Ok(())
    }

    pub(crate) fn encode_emit_vertices_coupled(&self, encoder: &mut wgpu::CommandEncoder) {
        let Some(gpu) = &self.coupling else {
            return;
        };
        let p = self.particle_side;
        let bind = gpu.emit_vertices_coupled.bind(
            &self.ctx,
            &[
                (0, &self.buffers[&Now]),
                (1, &self.buffers[&Place(p)]),
                (2, &self.buffers[&StrainA(p)]),
                (3, &self.buffers[&StrainB(p)]),
                (4, &self.buffers[&Motion(p)]),
                (5, &self.buffers[&FullPages]),
                (6, &self.buffers[&Cells]),
                (7, &self.buffers[&Bricks]),
                (8, &self.buffers[&BrickKeys]),
                (10, &self.buffers[&Field]),
                (11, &self.buffers[&BrickInfo]),
                (12, &self.buffers[&Totals]),
                (13, &self.buffers[&Vertices]),
                (17, &self.buffers[&Materials]),
                (19, &self.buffers[&WetStain(p)]),
            ],
        );
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("snow mesh coupled"),
            timestamp_writes: self.clock.as_ref().and_then(|c| c.writes("surface")),
        });
        pass.set_pipeline(&gpu.emit_vertices_coupled.pipeline);
        pass.set_bind_group(0, &bind, &[]);
        pass.dispatch_workgroups_indirect(&self.buffers[&MeshArgs], 0);
    }

    fn encode_move_wet_layout(&self, encoder: &mut wgpu::CommandEncoder) {
        let Some(gpu) = &self.coupling else {
            return;
        };
        let p = self.particle_side;
        let bind = gpu.move_wet_layout.bind(
            &self.ctx,
            &[
                (0, &self.buffers[&WetStain(p)]),
                (1, &self.buffers[&WetStain(p ^ 1)]),
                (2, &self.buffers[&Spot]),
                (3, &self.buffers[&Counters]),
                (4, &self.buffers[&Blocks]),
                (5, &self.buffers[&Bins]),
            ],
        );
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("snow move wet layout"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&gpu.move_wet_layout.pipeline);
        pass.set_bind_group(0, &bind, &[]);
        pass.dispatch_workgroups_indirect(&self.buffers[&Args], 16);
    }

    fn encode_move_wet_full(&self, encoder: &mut wgpu::CommandEncoder) {
        let Some(gpu) = &self.coupling else {
            return;
        };
        let p = self.particle_side;
        let bind = gpu.move_wet_full.bind(
            &self.ctx,
            &[
                (0, &self.buffers[&WetStain(p)]),
                (1, &self.buffers[&WetStain(p ^ 1)]),
                (2, &self.buffers[&Spot]),
                (3, &self.buffers[&Counters]),
                (5, &self.buffers[&Cells]),
            ],
        );
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("snow move wet full"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&gpu.move_wet_full.pipeline);
        pass.set_bind_group(0, &bind, &[]);
        pass.dispatch_workgroups_indirect(&self.buffers[&Args], 0);
    }

    pub(crate) fn ensure_materials_uploaded(&mut self) -> SnowResult<()> {
        let table = self.material_table();
        self.upload(Materials, "snow materials", &table)
    }

    fn encode_wake_from_liquid(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        liq: &ba_fluid_gpu::LiquidCouplingView<'_>,
    ) {
        let Some(gpu) = &self.coupling else {
            return;
        };
        let (Some([pore_a, _]), Some(mb)) = (&gpu.pore_state, &gpu.melt_budget) else {
            return;
        };
        let bind = gpu.wake_from_liquid.bind(
            &self.ctx,
            &[
                (3, &self.buffers[&Counters]),
                (6, &self.buffers[&Sort]),
                (7, &gpu.params),
                (17, liq.grid_vel),
                (19, &self.buffers[&Found]),
                (20, &self.buffers[&Stir]),
                (26, pore_a),
                (33, mb),
            ],
        );
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("snow wake from liquid"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&gpu.wake_from_liquid.pipeline);
        pass.set_bind_group(0, &bind, &[]);
        pass.dispatch_workgroups_indirect(&self.buffers[&Args], 7 * 16);
    }

    fn encode_liquid_to_snow_particles(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        liq: &ba_fluid_gpu::LiquidCouplingView<'_>,
        cfg: &crate::SnowLiquidCoupling,
    ) {
        let Some(gpu) = &self.coupling else {
            return;
        };
        let (Some(sc), Some([pore_a, _]), Some([dye_a, _]), Some(mb), Some(ma)) = (
            &gpu.snow_cell,
            &gpu.pore_state,
            &gpu.pore_dye,
            &gpu.melt_budget,
            &gpu.melt_actual,
        ) else {
            return;
        };
        let p = self.particle_side;
        let bind = gpu.liquid_to_snow_particles.bind(
            &self.ctx,
            &[
                (1, &self.buffers[&WetStain(p)]),
                (3, &self.buffers[&Counters]),
                (6, &self.buffers[&Now]),
                (7, &gpu.params),
                (8, &self.buffers[&Place(p)]),
                (10, &self.buffers[&Motion(p)]),
                (13, sc),
                (17, liq.grid_vel),
                (18, liq.impact_accum.unwrap_or(liq.grid_vel_prev)),
                (21, &self.buffers[&StrainA(p)]),
                (22, &self.buffers[&StrainB(p)]),
                (23, &self.buffers[&Materials]),
                (26, pore_a),
                (28, dye_a),
                (33, mb),
                (34, ma),
            ],
        );
        let ov_total = gpu.last_overlap_size[0]
            .saturating_mul(gpu.last_overlap_size[1])
            .saturating_mul(gpu.last_overlap_size[2]);
        let do_exfil =
            ov_total > 0 && liq.particle_count > 0 && cfg.wet_rate > 0.0 && gpu.dead_slots.is_some();
        if do_exfil {
            encoder.clear_buffer(&gpu.dead_meta, 0, None);
        }
        let commit_bind = (ov_total > 0).then(|| {
            gpu.commit_meltwater
                .bind(&self.ctx, &[(7, &gpu.params), (27, pore_a), (33, mb), (34, ma)])
        });
        let exfil_binds = if do_exfil {
            let ds = gpu.dead_slots.as_ref().expect("dead_slots");
            let collect = gpu.collect_dead_slots.bind(
                &self.ctx,
                &[
                    (7, &gpu.params),
                    (35, liq.particles),
                    (37, ds),
                    (38, &gpu.dead_meta),
                ],
            );
            let exfil = gpu.exfiltrate_pore_liquid.bind(
                &self.ctx,
                &[
                    (6, &self.buffers[&Now]),
                    (7, &gpu.params),
                    (13, sc),
                    (27, pore_a),
                    (29, dye_a),
                    (35, liq.particles),
                    (36, liq.obs_sdf),
                    (37, ds),
                    (38, &gpu.dead_meta),
                ],
            );
            Some((collect, exfil))
        } else {
            None
        };
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("snow liquid particles"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&gpu.liquid_to_snow_particles.pipeline);
        pass.set_bind_group(0, &bind, &[]);
        pass.dispatch_workgroups_indirect(&self.buffers[&Args], 16);
        if let Some(cb) = &commit_bind {
            let (gx, gy, gz) = crate::coupling::flat_groups(ov_total, 64);
            pass.set_pipeline(&gpu.commit_meltwater.pipeline);
            pass.set_bind_group(0, cb, &[]);
            pass.dispatch_workgroups(gx, gy, gz);
        }
        if let Some((collect, exfil)) = &exfil_binds {
            let (px, py, pz) = crate::coupling::flat_groups(liq.particle_count, 128);
            pass.set_pipeline(&gpu.collect_dead_slots.pipeline);
            pass.set_bind_group(0, collect, &[]);
            pass.dispatch_workgroups(px, py, pz);
            let (gx, gy, gz) = crate::coupling::flat_groups(ov_total, 64);
            pass.set_pipeline(&gpu.exfiltrate_pore_liquid.pipeline);
            pass.set_bind_group(0, exfil, &[]);
            pass.dispatch_workgroups(gx, gy, gz);
        }
    }

    fn encode_wick_stain(&self, encoder: &mut wgpu::CommandEncoder) {
        let Some(gpu) = &self.coupling else {
            return;
        };
        if self.particles == 0 {
            return;
        }
        let p = self.particle_side;
        let bind = gpu.wick_stain.bind(
            &self.ctx,
            &[
                (0, &self.buffers[&WetStain(p)]),
                (1, &self.buffers[&WetStain(p ^ 1)]),
                (3, &self.buffers[&Counters]),
                (6, &self.buffers[&Now]),
                (7, &gpu.params),
                (8, &self.buffers[&Place(p)]),
                (11, &self.buffers[&FullPages]),
                (12, &self.buffers[&Cells]),
            ],
        );
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("snow wick stain"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&gpu.wick_stain.pipeline);
            pass.set_bind_group(0, &bind, &[]);
            pass.dispatch_workgroups_indirect(&self.buffers[&Args], 0);
        }
        encoder.copy_buffer_to_buffer(
            &self.buffers[&WetStain(p ^ 1)],
            0,
            &self.buffers[&WetStain(p)],
            0,
            u64::from(self.particles) * 16,
        );
    }

    pub(crate) fn sort_all_with_liquid(
        &mut self,
        liq: &ba_fluid_gpu::LiquidCouplingView<'_>,
    ) -> SnowResult<()> {
        let u = self.uniform(self.frame + 1, 1.0);
        self.ctx
            .queue
            .write_buffer(&self.buffers[&Sort], 0, bytemuck::bytes_of(&u));
        let poses = self.pose_table(self.frame + 1);
        self.upload(PosesNext, "snow poses", &poses)?;
        let table = self.material_table();
        self.upload(Materials, "snow materials", &table)?;
        loop {
            self.write_forget_rows();
            let mut encoder = self.ctx.device.create_command_encoder(&Default::default());
            self.encode_full_sort_inner(&mut encoder, Some(liq));
            let c = self.submit(encoder)?;
            if self.outgrown(&c)? {
                continue;
            }
            self.absorb(&c)?;
            break;
        }
        self.sorted = true;
        Ok(())
    }

    fn encode_steps_coupled(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        from: u32,
        to: u32,
        liq: &ba_fluid_gpu::LiquidCouplingView<'_>,
    ) {
        self.bind("grid.settle");
        let p = self.particle_side;
        let l = self.layout_side;
        let Some(gpu) = &self.coupling else {
            return;
        };
        let make_step_bind = |near: Slot, grid: Slot| {
            gpu.advance_coupled.bind(
                &self.ctx,
                &[
                    (0, &self.buffers[&Now]),
                    (1, &self.buffers[&Materials]),
                    (2, &self.buffers[&Place(p)]),
                    (3, &self.buffers[&StrainA(p)]),
                    (4, &self.buffers[&StrainB(p)]),
                    (5, &self.buffers[&Blocks]),
                    (6, &self.buffers[&near]),
                    (7, &self.buffers[&NearOut]),
                    (8, &self.buffers[&grid]),
                    (9, &self.buffers[&Sums]),
                    (10, &self.buffers[&Touch]),
                    (11, &self.buffers[&Shapes]),
                    (12, &self.buffers[&Poses]),
                    (13, &self.buffers[&Lattice]),
                    (14, &self.buffers[&Counters]),
                    (16, &self.buffers[&WetStain(p)]),
                ],
            )
        };
        let step_first_bind = make_step_bind(NearIn, Grid(l ^ 1));
        let step_next_bind = make_step_bind(NearOut, Grid(l));
        let grid_couple_bind = gpu.liquid_to_snow_grid.bind(
            &self.ctx,
            &[
                (6, &self.buffers[&Now]),
                (7, &gpu.params),
                (17, liq.grid_vel),
                (18, liq.impact_accum.unwrap_or(liq.grid_vel_prev)),
                (24, &self.buffers[&Keys(l)]),
                (25, &self.buffers[&Grid(l)]),
            ],
        );

        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("snow coupled steps"),
            timestamp_writes: None,
        });
        for step in from..to {
            pass.set_pipeline(&gpu.advance_coupled.pipeline);
            pass.set_bind_group(
                0,
                if step == from {
                    &step_first_bind
                } else {
                    &step_next_bind
                },
                &[],
            );
            pass.set_bind_group(
                1,
                self.substeps_group.as_ref(),
                &[step * UNIFORM_STRIDE as u32],
            );
            pass.dispatch_workgroups_indirect(&self.buffers[&Args], 2 * 16);

            self.dispatch(&mut pass, "grid.settle", At::Row(3), step);

            pass.set_pipeline(&gpu.liquid_to_snow_grid.pipeline);
            pass.set_bind_group(0, &grid_couple_bind, &[]);
            pass.dispatch_workgroups_indirect(&self.buffers[&Args], 3 * 16);
        }
    }

    /// Reads every particle back, in solver order.
    pub fn read_particles(&self) -> SnowResult<Vec<SnowParticle>> {
        let n = self.particles as usize;
        if n == 0 {
            return Ok(Vec::new());
        }
        let p = self.particle_side;
        let place = self
            .ctx
            .read_buffer_typed::<[u32; 4]>(&self.buffers[&Place(p)], n)?;
        let a = self
            .ctx
            .read_buffer_typed::<[f32; 4]>(&self.buffers[&StrainA(p)], n)?;
        let b = self
            .ctx
            .read_buffer_typed::<[f32; 4]>(&self.buffers[&StrainB(p)], n)?;
        let motion = self
            .ctx
            .read_buffer_typed::<[f32; 4]>(&self.buffers[&Motion(p)], n)?;
        Ok(place
            .iter()
            .zip(&a)
            .zip(b.iter().zip(&motion))
            .map(|((x, a), (b, v))| {
                let attr = b[3].to_bits();
                let cells = Vec3::new(x[0] as f32, x[1] as f32, x[2] as f32) / FIXED;
                SnowParticle {
                    position: (self.origin + cells * self.config.cell).to_array(),
                    fill: ((attr >> 8) & 1023) as f32 / 1023.0,
                    velocity: [v[0], v[1], v[2]],
                    material: attr & 255,
                    compaction: f32::from_bits(x[3]),
                    damage: a[3],
                    overburden: a[0] + a[1] + a[2],
                    reserved: 0,
                }
            })
            .collect())
    }

    /// Kilograms carried by one particle.
    pub fn particle_mass(&self, p: &SnowParticle) -> f32 {
        self.config.materials[p.material as usize].density * self.config.spacing().powi(3) * p.fill
    }
}

#[derive(Clone, Copy)]
pub(crate) enum At {
    Row(u32),
    Mesh(u32),
    Groups(u32),
    Once,
}

fn passes(ctx: &GpuContext, substep: &wgpu::BindGroupLayout) -> HashMap<&'static str, Pass> {
    let mut out = HashMap::new();
    let mut add = |name: &'static str,
                   module: &wgpu::ShaderModule,
                   entry: &str,
                   slots: &[(u32, Slot, Access)],
                   dynamic: bool| {
        let layout: Vec<_> = slots.iter().map(|&(b, _, a)| (b, a)).collect();
        out.insert(
            name,
            Pass {
                kernel: Kernel::new(ctx, module, entry, &layout, dynamic.then_some(substep)),
                slots: slots.iter().map(|&(b, s, _)| (b, s)).collect(),
                substep: dynamic,
            },
        );
    };
    let solids = |at: u32, poses: Slot| [(at, Shapes, R), (at + 1, poses, R), (at + 2, Lattice, R)];

    let layout = shader(
        ctx,
        "snow layout",
        &[COMMON, include_str!("../shaders/layout.wgsl"), COLLIDER].concat(),
    );
    // In these passes `Keys(1)`/`Pages(1)` are the layout being built.
    let f = (0, Now, U);
    let pages = (7, Pages(1), W);
    let keys = (8, Keys(1), W);
    let tally = (9, Tally, W);
    let spot = (10, Spot, W);
    let counters = (11, Counters, W);
    let bins = (22, Bins, W);
    let blocks = (12, Blocks, W);
    add("layout.begin", &layout, "begin", &[counters], false);
    add("layout.forget", &layout, "forget", &[f, pages, keys], false);
    add(
        "layout.claim",
        &layout,
        "claim",
        &[f, (1, Place(0), R), pages, keys, spot, counters],
        false,
    );
    add(
        "layout.plan",
        &layout,
        "plan",
        &[f, counters, (21, Args, W)],
        false,
    );
    add(
        "layout.number",
        &layout,
        "number",
        &[f, pages, keys, tally, counters, bins],
        false,
    );
    add(
        "layout.count",
        &layout,
        "count",
        &[
            f,
            (1, Place(0), R),
            (3, StrainB(0), R),
            pages,
            tally,
            spot,
            counters,
            bins,
        ],
        false,
    );
    add(
        "layout.scan_bins",
        &layout,
        "scan_bins",
        &[f, tally, counters, bins],
        false,
    );
    add(
        "layout.scan_chunk",
        &layout,
        "scan_chunk",
        &[f, tally, counters, blocks, (20, Chunks, W)],
        false,
    );
    add(
        "layout.scan_top",
        &layout,
        "scan_top",
        &[f, counters, (20, Chunks, W)],
        false,
    );
    add(
        "layout.scan_block",
        &layout,
        "scan_block",
        &[f, keys, tally, counters, blocks, (20, Chunks, W)],
        false,
    );
    add(
        "layout.move_particles",
        &layout,
        "move_particles",
        &[
            (1, Place(0), R),
            (2, StrainA(0), R),
            (3, StrainB(0), R),
            (4, Place(1), W),
            (5, StrainA(1), W),
            (6, StrainB(1), W),
            spot,
            counters,
            blocks,
            bins,
        ],
        false,
    );
    add(
        "layout.halo",
        &layout,
        "halo",
        &[f, pages, keys, tally, counters],
        false,
    );
    add(
        "layout.number_halo",
        &layout,
        "number_halo",
        &[f, pages, keys, counters],
        false,
    );
    add(
        "layout.link",
        &layout,
        "link",
        &[
            f,
            pages,
            keys,
            counters,
            (13, NearIn, W),
            (14, NearOut, W),
            (15, Pages(0), R),
        ],
        false,
    );
    let mut slots = vec![f, keys, counters, (16, Touch, W)];
    slots.extend(solids(17, Poses));
    add("layout.reach", &layout, "reach", &slots, true);

    let step = shader(
        ctx,
        "snow step",
        &[
            COMMON,
            include_str!("../shaders/snow.wgsl"),
            include_str!("../shaders/step.wgsl"),
            COLLIDER,
        ]
        .concat(),
    );
    for (name, near, grid) in [
        ("step.advance_first", NearIn, Grid(1)),
        ("step.advance", NearOut, Grid(0)),
    ] {
        let mut slots = vec![
            f,
            (1, Materials, R),
            (2, Place(0), W),
            (3, StrainA(0), W),
            (4, StrainB(0), W),
            (5, Blocks, R),
            (6, near, R),
            (7, NearOut, R),
            (8, grid, R),
            (9, Sums, W),
            (10, Touch, R),
            (14, Counters, W),
        ];
        slots.extend(solids(11, Poses));
        add(name, &step, "advance", &slots, true);
    }
    for (name, near, grid) in [
        ("step.observe_first", NearIn, Grid(1)),
        ("step.observe", NearOut, Grid(0)),
    ] {
        let slots = [
            f,
            (2, Place(0), W),
            (5, Blocks, R),
            (6, near, R),
            (8, grid, R),
            (15, Motion(0), W),
        ];
        add(name, &step, "observe", &slots, false);
    }

    let grid = shader(
        ctx,
        "snow grid",
        &[COMMON, include_str!("../shaders/grid.wgsl"), COLLIDER].concat(),
    );
    let mut slots = vec![
        f,
        (5, Keys(0), R),
        (8, Grid(0), W),
        (9, Sums, W),
        (10, Touch, R),
        (14, Counters, W),
        (15, Load, W),
    ];
    slots.extend(solids(11, Poses));
    add("grid.settle", &grid, "settle", &slots, true);

    let full = shader(
        ctx,
        "snow rest",
        &[COMMON, include_str!("../shaders/full.wgsl"), COLLIDER].concat(),
    );
    let f = (0, Sort, U);
    let pages = (7, FullPages, W);
    let keys = (8, FullKeys, W);
    let found = (9, Found, W);
    let cells = (12, Cells, W);
    let chunks = (20, CellChunks, W);
    let stir = (15, Stir, W);
    let place = (1, Place(0), W);
    let attr = (3, StrainB(0), W);
    let args = (21, Args, W);
    add("full.begin", &full, "begin", &[counters, args], false);
    add("full.forget", &full, "forget", &[pages, keys], false);
    add(
        "full.claim",
        &full,
        "claim",
        &[f, place, attr, pages, keys, found, spot, counters],
        false,
    );
    add("full.plan", &full, "plan", &[keys, counters, args], false);
    add(
        "full.measure",
        &full,
        "measure",
        &[
            f,
            place,
            (2, StrainA(0), R),
            attr,
            spot,
            counters,
            (13, Motion(0), R),
            stir,
        ],
        false,
    );
    let mut slots = vec![f, keys, found, counters, stir, (16, Busy, W)];
    slots.extend(solids(17, PosesNext));
    add("full.classify", &full, "classify", &slots, false);
    add(
        "full.wake_near",
        &full,
        "wake_near",
        &[f, keys, found, counters, stir],
        false,
    );
    add(
        "full.hold_ring",
        &full,
        "hold_ring",
        &[f, keys, found, counters, stir],
        false,
    );
    add(
        "full.order",
        &full,
        "order",
        &[f, pages, keys, found, counters, stir],
        false,
    );
    add("full.zero_cells", &full, "zero_cells", &[cells], false);
    add(
        "full.count",
        &full,
        "count",
        &[place, pages, keys, spot, counters, cells],
        false,
    );
    add(
        "full.scan_cells",
        &full,
        "scan_cells",
        &[cells, chunks],
        false,
    );
    add(
        "full.scan_chunks",
        &full,
        "scan_chunks",
        &[keys, counters, chunks],
        false,
    );
    add(
        "full.scan_top",
        &full,
        "scan_top",
        &[keys, counters, chunks],
        false,
    );
    add(
        "full.scan_finish",
        &full,
        "scan_finish",
        &[cells, chunks],
        false,
    );
    add(
        "full.move_particles",
        &full,
        "move_particles",
        &[
            f,
            place,
            (2, StrainA(0), R),
            attr,
            (4, Place(1), W),
            (5, StrainA(1), W),
            (6, StrainB(1), W),
            keys,
            spot,
            counters,
            cells,
            (13, Motion(0), R),
            (14, Motion(1), W),
            stir,
        ],
        false,
    );
    let mesh = shader(
        ctx,
        "snow mesh",
        &[COMMON, include_str!("../shaders/mesh.wgsl")].concat(),
    );
    let bricks = (7, Bricks, W);
    let brick_keys = (8, BrickKeys, W);
    let field = (10, Field, W);
    let info = (11, BrickInfo, W);
    let totals = (12, Totals, W);
    let brick_chunks = (15, BrickChunks, W);
    let place = (1, Place(0), R);
    let full_pages = (5, FullPages, R);
    let bins = (6, Cells, R);
    let mut mesh_pass = |name, entry: &str, slots: &[_]| add(name, &mesh, entry, slots, false);
    mesh_pass("mesh.forget", "forget", &[bricks, brick_keys]);
    mesh_pass("mesh.begin", "begin", &[totals]);
    mesh_pass(
        "mesh.claim",
        "claim",
        &[f, bricks, brick_keys, (9, FullKeys, R), totals],
    );
    mesh_pass("mesh.number", "number", &[bricks, brick_keys, totals]);
    mesh_pass(
        "mesh.plan",
        "plan",
        &[brick_keys, totals, (16, MeshArgs, W)],
    );
    mesh_pass(
        "mesh.splat",
        "splat",
        &[
            f,
            place,
            (2, StrainA(0), R),
            (3, StrainB(0), R),
            full_pages,
            bins,
            brick_keys,
            (18, RoughField, W),
            totals,
        ],
    );
    mesh_pass(
        "mesh.relax",
        "relax",
        &[f, bricks, brick_keys, field, totals, (18, RoughField, W)],
    );
    mesh_pass(
        "mesh.classify",
        "classify",
        &[f, bricks, brick_keys, field, info, totals],
    );
    mesh_pass(
        "mesh.scan_chunk",
        "scan_chunk",
        &[brick_keys, info, totals, brick_chunks],
    );
    mesh_pass(
        "mesh.scan_top",
        "scan_top",
        &[brick_keys, totals, brick_chunks],
    );
    mesh_pass(
        "mesh.scan_finish",
        "scan_finish",
        &[brick_keys, info, totals, brick_chunks],
    );
    mesh_pass(
        "mesh.emit_vertices",
        "emit_vertices",
        &[
            f,
            place,
            (2, StrainA(0), R),
            (3, StrainB(0), R),
            (4, Motion(0), R),
            full_pages,
            bins,
            bricks,
            brick_keys,
            field,
            info,
            totals,
            (13, Vertices, W),
            (17, Materials, R),
        ],
    );
    mesh_pass(
        "mesh.emit_triangles",
        "emit_triangles",
        &[
            f,
            bricks,
            brick_keys,
            field,
            info,
            totals,
            (14, Triangles, W),
        ],
    );
    add(
        "full.finish",
        &full,
        "finish",
        &[keys, counters, cells, args],
        false,
    );
    out
}

/// Conservative collider-local AABB of the snow domain (expanded by `pad`),
/// or `None` when unbounded constant velocity prevents bounding the swept region.
fn collider_domain_bounds(
    c: &SnowCollider,
    dom_min: [f32; 3],
    dom_max: [f32; 3],
    pad: f32,
) -> Option<([f32; 3], [f32; 3])> {
    if c.solid.keyframes.is_empty()
        && (c.solid.linear_velocity != [0.0; 3] || c.solid.angular_velocity != [0.0; 3])
    {
        return None;
    }
    let dmin = Vec3::from(dom_min) - Vec3::splat(pad);
    let dmax = Vec3::from(dom_max) + Vec3::splat(pad);
    if c.solid.keyframes.is_empty() {
        return Some((dmin.to_array(), dmax.to_array()));
    }
    let corners = [
        Vec3::new(dmin.x, dmin.y, dmin.z),
        Vec3::new(dmax.x, dmin.y, dmin.z),
        Vec3::new(dmin.x, dmax.y, dmin.z),
        Vec3::new(dmax.x, dmax.y, dmin.z),
        Vec3::new(dmin.x, dmin.y, dmax.z),
        Vec3::new(dmax.x, dmin.y, dmax.z),
        Vec3::new(dmin.x, dmax.y, dmax.z),
        Vec3::new(dmax.x, dmax.y, dmax.z),
    ];
    let mut lo = Vec3::splat(f32::INFINITY);
    let mut hi = Vec3::splat(f32::NEG_INFINITY);
    let include_pose = |p: ColliderPose, lo: &mut Vec3, hi: &mut Vec3| {
        let centre = p.pivot + p.translation;
        let origin = centre - p.rotation * p.pivot;
        let inv_rot = p.rotation.conjugate();
        for corner in corners {
            let local = inv_rot * (corner - origin);
            *lo = lo.min(local);
            *hi = hi.max(local);
        }
    };
    if c.solid.keyframes.len() == 1 {
        include_pose(c.pose(f64::from(c.solid.keyframes[0].frame), 1.0), &mut lo, &mut hi);
    } else {
        let center = (dmin + dmax) * 0.5;
        let radius = (dmax - dmin).length() * 0.5;
        for seg in c.solid.keyframes.windows(2) {
            let f0 = f64::from(seg[0].frame);
            let span = f64::from(seg[1].frame.saturating_sub(seg[0].frame));
            let qa = Quat::from_array(seg[0].rotation).normalize();
            let qb = Quat::from_array(seg[1].rotation).normalize();
            let rot_angle = qa.angle_between(qb);
            let steps = ((rot_angle / 0.25).ceil() as u32).clamp(4, 64);
            let half_step = 0.5 * rot_angle / steps as f32;
            let sagitta_factor = 1.0 - half_step.cos();
            for sub in 0..=steps {
                let t = f0 + span * (f64::from(sub) / f64::from(steps));
                let p = c.pose(t, 1.0);
                include_pose(p, &mut lo, &mut hi);
                let centre = p.pivot + p.translation;
                let origin = centre - p.rotation * p.pivot;
                let local_center = p.rotation.conjugate() * (center - origin);
                let sagitta = center.distance(centre) * sagitta_factor;
                let pad_r = radius + sagitta;
                lo = lo.min(local_center - Vec3::splat(pad_r));
                hi = hi.max(local_center + Vec3::splat(pad_r));
            }
        }
    }
    (lo.is_finite() && hi.is_finite()).then_some((lo.to_array(), hi.to_array()))
}

pub(crate) fn build_collider_sdf(
    c: &SnowCollider,
    mesh: &TriangleMeshData,
    cell: f32,
    dom_min: [f32; 3],
    dom_max: [f32; 3],
) -> SnowResult<MeshSdf> {
    let shell = if c.shell > 0.0 { c.shell } else { 0.5 * cell };
    let margin = 3.0 * cell;
    let bounds = collider_domain_bounds(c, dom_min, dom_max, shell);
    // Small tools get a lattice finer than the grid; size against the overlap
    // with the snow domain so large world meshes don't blow up the GPU lattice.
    let extent = (0..3)
        .map(|k| {
            let (mut lo, mut hi) = mesh
                .vertices
                .iter()
                .fold((f32::MAX, f32::MIN), |(lo, hi), v| {
                    (lo.min(v[k]), hi.max(v[k]))
                });
            if let Some((bmin, bmax)) = bounds {
                lo = lo.max(bmin[k]);
                hi = hi.min(bmax[k]);
            }
            (hi - lo).max(0.0)
        })
        .fold(0.0, f32::max);
    let voxel = if extent < 128.0 * cell {
        0.5 * cell
    } else {
        cell
    };
    match bounds {
        Some(bounds) => {
            MeshSdf::build_bounded(&mesh.vertices, &mesh.triangles, voxel, margin, shell, bounds)
        }
        None => MeshSdf::build(&mesh.vertices, &mesh.triangles, voxel, margin, shell),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn oversized_ground_mesh_sizes_lattice_from_snow_domain() {
        // Reproduces #616: 107 x 116 x 10.6 m ground mesh vs 16 x 12 x 2.5 m snow domain at 5 cm.
        let vertices = vec![
            [130.8, -79.3, -2.5],
            [237.7, -79.3, -2.5],
            [237.7, 36.6, 8.1],
            [130.8, 36.6, 8.1],
            // Flat ground strip passing through the snow domain at z = -0.5.
            [175.0, -55.0, -0.5],
            [200.0, -55.0, -0.5],
            [200.0, -35.0, -0.5],
            [175.0, -35.0, -0.5],
        ];
        let triangles = vec![[0, 1, 2], [0, 2, 3], [4, 5, 6], [4, 6, 7]];
        let mesh = TriangleMeshData {
            vertices,
            triangles,
        };
        let collider = SnowCollider::new("ground", ColliderShape::TriangleMesh(mesh.clone()));
        let dom_min = [180.0, -50.0, -1.5];
        let dom_max = [196.0, -38.0, 1.0];
        let sdf = build_collider_sdf(&collider, &mesh, 0.05, dom_min, dom_max).unwrap();
        // Unbounded would be ~4.39e9 entries; domain-bounded is ~4.7M entries.
        assert!(
            sdf.phi.len() < 10_000_000,
            "expected domain-sized lattice, got {} entries (dims {:?})",
            sdf.phi.len(),
            sdf.dims
        );
        // Surface at z = -0.5 with default shell 0.025 m is accurately represented inside the domain
        // (half-voxel offset samples |z - (-0.5)| - 0.025 in [-0.025, 0.0]).
        let on_ground = sdf.sample([188.0, -44.0, -0.5]);
        assert!(
            (-0.026..=0.005).contains(&on_ground),
            "on_ground={on_ground}"
        );
        let above_ground = sdf.sample([188.0, -44.0, 0.0]);
        assert!(
            (above_ground - (0.5 - 0.025)).abs() < 0.05,
            "above_ground={above_ground}"
        );
    }

    #[test]
    fn keyframed_rotating_collider_bounds_include_swept_domain() {
        use ba_fluid_gpu::collider::ColliderKeyframe;
        let mesh = TriangleMeshData {
            vertices: vec![
                [-50.0, -50.0, 0.0],
                [50.0, -50.0, 0.0],
                [50.0, 50.0, 0.0],
                [-50.0, 50.0, 0.0],
            ],
            triangles: vec![[0, 1, 2], [0, 2, 3]],
        };
        let collider = SnowCollider::new("deck", ColliderShape::TriangleMesh(mesh.clone())).keys(
            vec![
                ColliderKeyframe {
                    frame: 0,
                    translation: [0.0, 0.0, 0.0],
                    rotation: Quat::IDENTITY.to_array(),
                },
                ColliderKeyframe {
                    frame: 10,
                    translation: [2.0, 0.0, 0.0],
                    rotation: Quat::from_rotation_z(std::f32::consts::FRAC_PI_2).to_array(),
                },
            ],
        );
        let dom_min = [-1.0, -1.0, -0.5];
        let dom_max = [1.0, 1.0, 1.0];
        let (lo, hi) = collider_domain_bounds(&collider, dom_min, dom_max, 0.05).unwrap();
        // Verify every mid-frame inverse-transformed domain corner lies inside [lo, hi].
        for step in 0..=20 {
            let p = collider.pose(f64::from(step) * 0.5, 1.0 / 24.0);
            let centre = p.pivot + p.translation;
            let origin = centre - p.rotation * p.pivot;
            let inv = p.rotation.conjugate();
            for &x in &[dom_min[0], dom_max[0]] {
                for &y in &[dom_min[1], dom_max[1]] {
                    for &z in &[dom_min[2], dom_max[2]] {
                        let local = inv * (Vec3::new(x, y, z) - origin);
                        assert!(local.x >= lo[0] && local.x <= hi[0], "x out: {local:?}");
                        assert!(local.y >= lo[1] && local.y <= hi[1], "y out: {local:?}");
                        assert!(local.z >= lo[2] && local.z <= hi[2], "z out: {local:?}");
                    }
                }
            }
        }
        // Still orders of magnitude smaller than the 100 x 100 m mesh.
        assert!(hi[0] - lo[0] < 12.0 && hi[1] - lo[1] < 12.0);
    }
}
