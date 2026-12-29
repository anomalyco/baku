use std::{
    collections::{HashMap, HashSet},
    sync::Arc,
};

use bytemuck::{Pod, Zeroable};
use glam::{Quat, Vec3};
use wgpu::{Buffer, BufferUsages as Usage};

use crate::{
    SnowConfig, SnowError, SnowParticle, SnowResult,
    gpu::{
        Access::{self, Read as R, Uniform as U, Write as W},
        Clock, Kernel, Staging, dynamic_layout, poll_wait, shader, storage, write_chunked,
    },
    sdf::MeshSdf,
};
use ba_fluid_gpu::{collider::ColliderShape, gpu_context::GpuContext};

pub(crate) const COMMON: &str = include_str!("../shaders/common.wgsl");
pub(crate) const COLLIDER: &str = include_str!("../shaders/collider.wgsl");
pub(crate) const FIXED: f32 = 262_144.0;
/// Cells kept free around the requested bounds: two blocks for the stencil
/// and two in which leaving snow is caught.
const PAD: u32 = 16;
const UNIFORM_STRIDE: u64 = 256;
pub(crate) const COUNTERS: u64 = 16;
/// Macro-tile edge in `4^3` MPM blocks (`4` blocks = `16` cells per axis).
/// Strictly encloses the 3-block Surface Nets meshing halo while keeping the
/// GPU-resident window tightly fitted around narrow tracks and footprints.
pub(crate) const TILE_SHIFT: u32 = 2;
pub(crate) const TILE_BLOCKS: u32 = 1 << TILE_SHIFT;
/// Double-buffered GPU particle footprint (`Place`, `StrainA`, `StrainB`, `Motion` x 2 + `Spot`).
pub(crate) const PARTICLE_GPU_BYTES: u64 = 136;
/// Bit flag in `StrainB.w` marking a frozen 1-ring ghost-boundary particle.
const FROZEN_BIT: u32 = 1 << 27;
/// Threshold above which buffer replacements wait for the GPU before allocating
/// the next buffer, avoiding transient 2x VRAM spikes.
const SYNC_FREE_BYTES: u64 = 64 * 1024 * 1024;

/// Lossless 48-byte host-resident representation of a sleeping snow particle
/// (sleeping particles always have zero velocity).
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub(crate) struct PackedParticle {
    pub place: [u32; 4],
    pub strain_a: [f32; 4],
    pub strain_b: [f32; 4],
}

/// One sleeping `4^3`-block (`16^3`-cell) macro-tile parked in host RAM.
pub(crate) struct ParkedTile {
    pub particles: Vec<PackedParticle>,
    pub block_min: [u32; 3],
    pub block_max: [u32; 3],
    /// Exact occupancy bitset over the `4 * 4 * 4 = 64` blocks in this tile.
    block_mask: u64,
    pub blocks: u32,
    pub max_compaction: f32,
}

impl Default for ParkedTile {
    fn default() -> Self {
        Self {
            particles: Vec::new(),
            block_min: [u32::MAX; 3],
            block_max: [0; 3],
            block_mask: 0,
            blocks: 0,
            max_compaction: 0.0,
        }
    }
}

impl ParkedTile {
    /// Appends a particle belonging to block `b` inside this tile.
    /// Returns `true` if `b` was newly occupied in this tile.
    #[inline]
    pub(crate) fn push(&mut self, p: PackedParticle, b: [u32; 3]) -> bool {
        let comp = f32::from_bits(p.place[3]);
        if comp > self.max_compaction {
            self.max_compaction = comp;
        }
        for k in 0..3 {
            self.block_min[k] = self.block_min[k].min(b[k]);
            self.block_max[k] = self.block_max[k].max(b[k]);
        }
        let local = (b[0] & 3) + 4 * ((b[1] & 3) + 4 * (b[2] & 3));
        let bit = 1u64 << local;
        let is_new = (self.block_mask & bit) == 0;
        if is_new {
            self.block_mask |= bit;
            self.blocks += 1;
        }
        self.particles.push(p);
        is_new
    }
}

#[inline]
pub(crate) fn block_of_fixed(place: [u32; 4]) -> [u32; 3] {
    [
        (place[0] - 131_072) >> 20,
        (place[1] - 131_072) >> 20,
        (place[2] - 131_072) >> 20,
    ]
}

#[inline]
pub(crate) fn tile_of_block(b: [u32; 3]) -> [u32; 3] {
    [b[0] >> TILE_SHIFT, b[1] >> TILE_SHIFT, b[2] >> TILE_SHIFT]
}

/// Exact GPU and host-parked memory accounting for a [`SnowSolver`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SnowVramStats {
    pub particles: u64,
    pub grid: u64,
    pub full: u64,
    pub pages: u64,
    pub mesh: u64,
    pub colliders: u64,
    pub staging: u64,
    pub other: u64,
    pub total: u64,
    pub peak: u64,
    pub host_parked_bytes: u64,
    pub parked_particles: u64,
    pub parked_tiles: u32,
    pub resident_particles: u32,
}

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
    /// Particles currently resident in GPU VRAM.
    pub resident_particles: u32,
    /// Sleeping particles parked losslessly in host RAM.
    pub parked_particles: u64,
    /// Sleeping `16^3`-cell macro-tiles parked in host RAM.
    pub parked_tiles: u32,
    /// Current GPU buffer bytes owned by this solver.
    pub vram_bytes: u64,
    /// Peak GPU buffer bytes owned by this solver since creation.
    pub peak_vram_bytes: u64,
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
    TileWake,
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
    deforming: Option<crate::sdf::DeformingSdfGpu>,
    feedback: Option<crate::sdf::ContactFeedbackGpu>,
    pub(crate) clock: Option<Clock>,
    pub(crate) particle_side: u8,
    layout_side: u8,
    pub(crate) particles: u32,
    pub(crate) particle_capacity: u32,
    pub(crate) gpu_blocks: u32,
    active_halo: u32,
    grid_capacity: u32,
    pub(crate) full_capacity: u32,
    pub(crate) frame: u32,
    pub(crate) sorted: bool,
    max_speed: f32,
    /// Highest log compaction anywhere; sets how stiff the snow really is.
    densest: f32,
    /// Step length the stored grid velocities are expressed in.
    grid_dt: f32,
    pub(crate) stats: SnowStats,
    contact: Vec<ContactLoad>,
    pub(crate) mesh_capacity: crate::mesher::MeshCapacity,
    pub(crate) refine: Option<crate::mesh_refine::RefineGpu>,
    pub(crate) brick_mesh_cache: crate::mesher::ResidentBrickCache,
    pub(crate) staging: Staging,
    /// Monotonic count of authored particles added (keeps crumb-noise seeds
    /// identical whether particles are added in one call or streamed/parked).
    added_total: u64,
    /// Sleeping macro-tiles parked losslessly in host RAM.
    pub(crate) parked: HashMap<[u32; 3], ParkedTile>,
    pub(crate) parked_particles: u64,
    pub(crate) parked_blocks: u32,
    parked_densest: f32,
    /// Macro-tile bounds around newly added awake particles waiting for the
    /// next `sync_active_window`.
    pending_awake_tiles: Vec<([u32; 3], [u32; 3])>,
    /// Cached per-macro-tile extracted surface meshes (used when `parked` is non-empty).
    pub(crate) tile_mesh_cache: HashMap<[u32; 3], crate::mesher::CachedTileMesh>,
    /// False when an `AirField` is attached (airborne snow reads the full domain).
    paging_allowed: bool,
    air_active: bool,
    /// Peak GPU buffer bytes observed on this solver.
    pub(crate) peak_vram_bytes: u64,
}

impl Drop for SnowSolver {
    fn drop(&mut self) {
        self.groups.clear();
        self.substeps_group = None;
        for (_, buffer) in self.buffers.drain() {
            buffer.destroy();
        }
        self.substeps_uniform.destroy();
        self.refine = None;
        self.staging.release();
        self.coupling = None;
        poll_wait(&self.ctx);
    }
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
            deforming: None,
            feedback: None,
            particle_side: 0,
            layout_side: 0,
            particles: 0,
            particle_capacity: 0,
            gpu_blocks: 0,
            active_halo: 0,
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
            refine: None,
            brick_mesh_cache: Default::default(),
            staging: Default::default(),
            added_total: 0,
            parked: HashMap::new(),
            parked_particles: 0,
            parked_blocks: 0,
            parked_densest: 0.0,
            pending_awake_tiles: Vec::new(),
            tile_mesh_cache: HashMap::new(),
            paging_allowed: true,
            air_active: false,
            peak_vram_bytes: 0,
            ctx,
            config,
            pages,
            origin,
        };
        solver.create_static()?;
        solver.resize_grid(256, false)?;
        solver.grow_full(256)?;
        solver.resize_particles(1)?;
        solver.refresh_stats_memory();
        Ok(solver)
    }

    pub(crate) fn page_count(&self) -> SnowResult<u64> {
        let [x, y, z] = self.pages.map(u64::from);
        x.checked_mul(y)
            .and_then(|xy| xy.checked_mul(z))
            .ok_or(SnowError::Overflow {
                kind: "snow pages",
                needed: u64::MAX,
                capacity: u64::from(u32::MAX),
            })
    }

    #[inline]
    pub(crate) fn unpage(&self, key: u32) -> [u32; 3] {
        let px = self.pages[0];
        let py = self.pages[1];
        [key % px, (key / px) % py, key / (px * py)]
    }

    /// Removes and immediately destroys a buffer slot, returning its byte size.
    pub(crate) fn remove_slot(&mut self, slot: Slot) -> u64 {
        if let Some(old) = self.buffers.remove(&slot) {
            let size = old.size();
            self.groups.clear();
            old.destroy();
            size
        } else {
            0
        }
    }

    /// Allocates `slot`, destroying any previous buffer in that slot *before*
    /// requesting the new allocation to avoid transient 2x VRAM spikes.
    pub(crate) fn put(
        &mut self,
        slot: Slot,
        label: &'static str,
        bytes: u64,
        extra: Usage,
    ) -> SnowResult<()> {
        let freed = self.remove_slot(slot);
        if freed >= SYNC_FREE_BYTES {
            poll_wait(&self.ctx);
        }
        let buffer = storage(&self.ctx, label, bytes, extra)?;
        self.buffers.insert(slot, buffer);
        self.groups.clear();
        self.record_peak_vram();
        Ok(())
    }

    /// Current GPU buffer bytes owned by this solver.
    pub fn vram_bytes(&self) -> u64 {
        let bufs: u64 = self.buffers.values().map(Buffer::size).sum();
        let refine = self.refine.as_ref().map_or(0, |r| r.vram_bytes());
        bufs + refine + self.substeps_uniform.size() + self.staging.bytes()
    }

    /// Detailed GPU and host-parked memory breakdown for this solver.
    pub fn vram_stats(&self) -> SnowVramStats {
        let mut s = SnowVramStats::default();
        for (slot, buf) in &self.buffers {
            let n = buf.size();
            match slot {
                Place(_) | StrainA(_) | StrainB(_) | Motion(_) | WetStain(_) | Spot => {
                    s.particles += n;
                }
                Grid(_) | Keys(_) | Sums | Blocks | NearIn | NearOut | Tally | Bins | Touch
                | Chunks => s.grid += n,
                FullKeys | Found | Cells | CellChunks => s.full += n,
                Pages(_) | FullPages | Stir | Busy | TileWake => s.pages += n,
                Bricks | BrickKeys | BrickInfo | BrickChunks | Field | RoughField | Totals
                | MeshArgs | Vertices | Triangles => s.mesh += n,
                Shapes | Poses | PosesNext | Lattice | Load => s.colliders += n,
                Now | Sort | Materials | Counters | Args => s.other += n,
            }
        }
        s.mesh += self.refine.as_ref().map_or(0, |r| r.vram_bytes());
        s.other += self.substeps_uniform.size();
        s.staging = self.staging.bytes();
        s.total = s.particles
            + s.grid
            + s.full
            + s.pages
            + s.mesh
            + s.colliders
            + s.staging
            + s.other;
        s.peak = self.peak_vram_bytes.max(s.total);
        s.host_parked_bytes = self
            .parked_particles
            .saturating_mul(size_of::<PackedParticle>() as u64);
        s.parked_particles = self.parked_particles;
        s.parked_tiles = self.parked.len() as u32;
        s.resident_particles = self.particles;
        s
    }

    pub(crate) fn record_peak_vram(&mut self) {
        let cur = self.vram_bytes();
        if cur > self.peak_vram_bytes {
            self.peak_vram_bytes = cur;
        }
    }

    pub(crate) fn refresh_stats_memory(&mut self) {
        self.record_peak_vram();
        self.stats.resident_particles = self.particles;
        self.stats.parked_particles = self.parked_particles;
        self.stats.parked_tiles = self.parked.len() as u32;
        self.stats.particles =
            (u64::from(self.particles) + self.parked_particles).min(u64::from(u32::MAX)) as u32;
        self.stats.blocks = self.gpu_blocks.saturating_add(self.parked_blocks);
        self.stats.vram_bytes = self.vram_bytes();
        self.stats.peak_vram_bytes = self.peak_vram_bytes;
    }

    /// Immediately destroys transient mesher and staging GPU buffers (and
    /// shrinks the active grid when no snow is active). Safe to call between
    /// frames; the next `mesh()` or `step_frame()` recreates only what it needs.
    pub fn release_scratch(&mut self) {
        self.release_mesh_scratch();
        self.staging.release();
        if self.stats.active == 0 && self.grid_capacity > 256 {
            let _ = self.resize_grid(256, false);
        }
        self.groups.clear();
        poll_wait(&self.ctx);
        self.refresh_stats_memory();
    }

    /// Disables host-side sleeping-tile paging and brings any parked tiles back
    /// onto the GPU (used when `AirField` requires full-domain GPU residency).
    pub(crate) fn disable_tile_paging(&mut self) -> SnowResult<()> {
        self.air_active = true;
        self.paging_allowed = false;
        self.page_in_all()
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
        write_chunked(&self.ctx, &self.buffers[&slot], 0, bytes);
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
        let td = self.tile_dims();
        let tile_bytes = u64::from(td[0]) * u64::from(td[1]) * u64::from(td[2]) * 4;
        self.put(TileWake, "snow tile wake", tile_bytes, Usage::empty())?;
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
        let mut deform_slots = Vec::new();
        let buf_limit_floats = (self
            .ctx
            .summary
            .max_storage_buffer_binding_size
            .min(self.ctx.summary.max_buffer_size)
            / 4)
        .min(u64::from(u32::MAX - 1));
        for (ci, c) in self.config.colliders.iter().enumerate() {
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
                    let cell = self.config.cell;
                    // Small tools get a lattice finer than the grid; it moves with them.
                    let is_static_world = c.solid.keyframes.is_empty()
                        && c.solid.linear_velocity == [0.0; 3]
                        && c.solid.angular_velocity == [0.0; 3];
                    let clamp = is_static_world.then_some((self.config.min, self.config.max));
                    let extent = (0..3)
                        .map(|k| {
                            let (mut lo, mut hi) = mesh
                                .vertices
                                .iter()
                                .fold((f32::MAX, f32::MIN), |(lo, hi), v| {
                                    (lo.min(v[k]), hi.max(v[k]))
                                });
                            if let Some((cmin, cmax)) = clamp {
                                lo = lo.max(cmin[k] - 6.0 * cell);
                                hi = hi.min(cmax[k] + 6.0 * cell);
                            }
                            (hi - lo).max(0.0)
                        })
                        .fold(0.0, f32::max);
                    let voxel = if extent < 128.0 * cell {
                        0.5 * cell
                    } else {
                        cell
                    };
                    let shell = if c.shell > 0.0 { c.shell } else { 0.5 * cell };
                    let sdf = MeshSdf::build_in_bounds(
                        &mesh.vertices,
                        &mesh.triangles,
                        voxel,
                        3.0 * cell,
                        shell,
                        clamp,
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
                ColliderShape::DeformingMesh(mesh) => {
                    let cell = self.config.cell;
                    let shell = if c.shell > 0.0 { c.shell } else { 0.5 * cell };
                    let bvh = ba_fluid_gpu::collider::DeformingBvh::new_in_domain(
                        mesh,
                        Some((self.config.min, self.config.max, 4.0 * cell + shell)),
                    )?;
                    let slot_floats = bvh.snow_slot_floats();
                    let cur_offset = u32::try_from(lattice.len()).map_err(|_| {
                        SnowError::InvalidGeometry(
                            "collider lattices exceed 32-bit addressing".into(),
                        )
                    })?;
                    lattice.resize(lattice.len() + slot_floats, 0.0);
                    let next_offset = u32::try_from(lattice.len()).map_err(|_| {
                        SnowError::InvalidGeometry(
                            "collider lattices exceed 32-bit addressing".into(),
                        )
                    })?;
                    lattice.resize(lattice.len() + slot_floats, 0.0);

                    let sdf_voxel = 2.0 * cell;
                    let max_vox = if bvh.is_empty() {
                        0
                    } else {
                        crate::sdf::max_deforming_sdf_voxels(
                            mesh,
                            self.config.min,
                            self.config.max,
                            2.0 * cell,
                            sdf_voxel,
                        )
                    };
                    let (sdf_offset, sdf_capacity) = if max_vox > 0
                        && (lattice.len() as u64)
                            .saturating_add(4)
                            .saturating_add(max_vox)
                            <= buf_limit_floats
                    {
                        let off = lattice.len() as u32;
                        let cap = max_vox as u32;
                        lattice.resize(lattice.len() + 4 + cap as usize, 0.0);
                        (off, cap)
                    } else {
                        (u32::MAX, 0)
                    };

                    s.kind[0] = 6;
                    s.kind[1] = cur_offset;
                    s.kind[2] = next_offset;
                    s.kind[3] = u32::from(bvh.is_open());
                    deform_slots.push(crate::sdf::DeformingSlot {
                        collider_index: ci,
                        cur_offset,
                        next_offset,
                        sdf_offset,
                        sdf_capacity,
                        sdf_voxel,
                        shell,
                        bvh,
                        scratch: Vec::with_capacity(slot_floats),
                        next_scratch: Vec::with_capacity(slot_floats),
                        next_bounds: ([0.0; 3], [0.0; 3], 0.0),
                        params_buf: crate::sdf::DeformingSdfGpu::make_params_buffer(&self.ctx),
                        last_cur_frame: None,
                        last_next_frame: None,
                        pending_sdf_voxels: 0,
                    });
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
        self.upload(Lattice, "snow lattice", &lattice)?;
        if !deform_slots.is_empty() {
            let mut gpu = crate::sdf::DeformingSdfGpu::new(&self.ctx, deform_slots);
            gpu.prepare(&self.ctx, &self.config, &self.buffers[&Lattice], 1, 1);
            let mut enc = self.ctx.device.create_command_encoder(&Default::default());
            gpu.encode(&self.ctx, &mut enc, &self.buffers[&Lattice]);
            self.ctx.queue.submit([enc.finish()]);
            self.deforming = Some(gpu);
        }
        self.feedback = crate::sdf::ContactFeedbackGpu::new(&self.ctx, &self.config)?;
        Ok(())
    }

    fn mask_words(&self) -> u32 {
        (self.config.colliders.len() as u32).div_ceil(32)
    }

    fn resize_grid(&mut self, blocks: u32, keep_live: bool) -> SnowResult<()> {
        let blocks = blocks.max(1);
        let old_capacity = self.grid_capacity;
        let n = u64::from(blocks);
        let l = self.layout_side;
        // Free all non-live scratch slots before allocating replacements.
        let mut freed = 0u64;
        for slot in [
            Grid(l ^ 1),
            Keys(l ^ 1),
            Sums,
            Blocks,
            NearIn,
            NearOut,
            Tally,
            Bins,
            Touch,
            Chunks,
        ] {
            freed += self.remove_slot(slot);
        }
        if !keep_live || old_capacity == 0 {
            freed += self.remove_slot(Grid(l));
            freed += self.remove_slot(Keys(l));
        }
        if freed >= SYNC_FREE_BYTES {
            poll_wait(&self.ctx);
        }
        if keep_live && old_capacity > 0 {
            let copy_blocks = u64::from(old_capacity.min(blocks));
            let old_grid = self.buffers.remove(&Grid(l));
            let old_keys = self.buffers.remove(&Keys(l));
            let new_grid = storage(&self.ctx, "snow grid", n * 64 * 16, Usage::empty())?;
            let new_keys = storage(&self.ctx, "snow keys", (n + 1) * 4, Usage::empty())?;
            let mut encoder = self.ctx.device.create_command_encoder(&Default::default());
            if let Some(ref old) = old_grid {
                encoder.copy_buffer_to_buffer(old, 0, &new_grid, 0, copy_blocks * 1024);
            }
            if let Some(ref old) = old_keys {
                encoder.copy_buffer_to_buffer(old, 0, &new_keys, 0, copy_blocks * 4);
                encoder.copy_buffer_to_buffer(
                    old,
                    u64::from(old_capacity) * 4,
                    &new_keys,
                    n * 4,
                    4,
                );
            }
            encoder.clear_buffer(&self.buffers[&Pages(l ^ 1)], 0, None);
            self.ctx.queue.submit([encoder.finish()]);
            let mut old_bytes = 0u64;
            if let Some(old) = old_grid {
                old_bytes += old.size();
                old.destroy();
            }
            if let Some(old) = old_keys {
                old_bytes += old.size();
                old.destroy();
            }
            if old_bytes >= SYNC_FREE_BYTES {
                poll_wait(&self.ctx);
            }
            self.buffers.insert(Grid(l), new_grid);
            self.buffers.insert(Keys(l), new_keys);
        } else {
            self.put(Grid(l), "snow grid", n * 64 * 16, Usage::empty())?;
            self.put(Keys(l), "snow keys", (n + 1) * 4, Usage::empty())?;
            let mut encoder = self.ctx.device.create_command_encoder(&Default::default());
            encoder.clear_buffer(&self.buffers[&Pages(0)], 0, None);
            encoder.clear_buffer(&self.buffers[&Pages(1)], 0, None);
            self.ctx.queue.submit([encoder.finish()]);
        }
        self.put(Grid(l ^ 1), "snow grid", n * 64 * 16, Usage::empty())?;
        self.put(Keys(l ^ 1), "snow keys", (n + 1) * 4, Usage::empty())?;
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
        self.groups.clear();
        self.grid_capacity = blocks;
        self.record_peak_vram();
        Ok(())
    }

    pub(crate) fn grow_full(&mut self, blocks: u32) -> SnowResult<()> {
        let blocks = blocks.max(1);
        let n = u64::from(blocks);
        let mut freed = 0u64;
        for slot in [FullKeys, Found, Cells, CellChunks] {
            freed += self.remove_slot(slot);
        }
        if freed >= SYNC_FREE_BYTES {
            poll_wait(&self.ctx);
        }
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
        self.record_peak_vram();
        Ok(())
    }

    pub(crate) fn resize_particles(&mut self, count: u32) -> SnowResult<()> {
        let count = count.max(1);
        let n = u64::from(count);
        let p = self.particle_side;
        let copy_n = u64::from(self.particles.min(count));
        let coupled = self.coupling.is_some();

        // Destroy the inactive ping-pong side and Spot first so resizing never
        // holds two full double-buffered particle sets in VRAM simultaneously.
        let mut freed = self.remove_slot(Spot);
        for slot in [Place(p ^ 1), StrainA(p ^ 1), StrainB(p ^ 1), Motion(p ^ 1)] {
            freed += self.remove_slot(slot);
        }
        if coupled {
            freed += self.remove_slot(WetStain(p ^ 1));
        }
        if freed >= SYNC_FREE_BYTES {
            poll_wait(&self.ctx);
        }

        let mut live_slots = vec![
            (Place(p), "snow place"),
            (StrainA(p), "snow strain"),
            (StrainB(p), "snow strain"),
            (Motion(p), "snow motion"),
        ];
        if coupled {
            live_slots.push((WetStain(p), "snow wet stain"));
        }
        for (slot, label) in live_slots {
            let old = self.buffers.remove(&slot);
            if copy_n == 0
                && let Some(old) = old
            {
                let sz = old.size();
                old.destroy();
                if sz >= SYNC_FREE_BYTES {
                    poll_wait(&self.ctx);
                }
                let buf = storage(&self.ctx, label, n * 16, Usage::empty())?;
                self.buffers.insert(slot, buf);
                continue;
            }
            let buf = storage(&self.ctx, label, n * 16, Usage::empty())?;
            if let Some(old) = old {
                let mut encoder = self.ctx.device.create_command_encoder(&Default::default());
                encoder.copy_buffer_to_buffer(&old, 0, &buf, 0, copy_n * 16);
                self.ctx.queue.submit([encoder.finish()]);
                let sz = old.size();
                old.destroy();
                if sz >= SYNC_FREE_BYTES {
                    poll_wait(&self.ctx);
                }
            }
            self.buffers.insert(slot, buf);
        }

        self.put(Place(p ^ 1), "snow place", n * 16, Usage::empty())?;
        self.put(StrainA(p ^ 1), "snow strain", n * 16, Usage::empty())?;
        self.put(StrainB(p ^ 1), "snow strain", n * 16, Usage::empty())?;
        self.put(Motion(p ^ 1), "snow motion", n * 16, Usage::empty())?;
        if coupled {
            self.put(WetStain(p ^ 1), "snow wet stain", n * 16, Usage::empty())?;
        }
        self.put(Spot, "snow spot", n * 8, Usage::empty())?;
        self.groups.clear();
        self.particle_capacity = count;
        self.record_peak_vram();
        Ok(())
    }

    pub(crate) fn buffer(&self, slot: Slot) -> &Buffer {
        &self.buffers[&slot]
    }

    /// Brings solids and room for `settling` new points up to date.
    pub(crate) fn prepare_air(&mut self, settling: u32) -> SnowResult<()> {
        if self.paging_allowed || !self.parked.is_empty() {
            self.disable_tile_paging()?;
        }
        if !self.buffers.contains_key(&Poses) || !self.buffers.contains_key(&Materials) {
            let now = self.uniform(self.frame.max(1), 1.0);
            self.ctx
                .queue
                .write_buffer(&self.buffers[&Now], 0, bytemuck::bytes_of(&now));
            let f = self.frame.max(1);
            self.prepare_deforming(f, f + 1);
            if self.deforming.is_some() {
                let mut enc = self.ctx.device.create_command_encoder(&Default::default());
                self.encode_deforming_sdf(&mut enc);
                self.ctx.queue.submit([enc.finish()]);
            }
            let poses = self.pose_table(f, false);
            self.upload(Poses, "snow poses", &poses)?;
            let table = self.material_table();
            self.upload(Materials, "snow materials", &table)?;
        }
        let needed = self.particles.saturating_add(settling);
        if needed > self.particle_capacity {
            self.resize_particles(needed.saturating_add(needed / 4))?;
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

    /// True if per-vertex snow contact feedback is tracked for `collider_index`.
    pub fn has_vertex_contact(&self, collider_index: usize) -> bool {
        self.feedback
            .as_ref()
            .is_some_and(|fb| fb.has_collider(collider_index))
    }

    /// Reads accumulated per-vertex `snow_pack`, `snow_wet`, and `snow_stain`
    /// feedback for `collider_index`. Returns an empty `Vec` when tracking is
    /// disabled for that collider.
    pub fn vertex_contact(
        &self,
        collider_index: usize,
    ) -> SnowResult<Vec<crate::SolidVertexContact>> {
        match &self.feedback {
            Some(fb) => fb.read(&self.ctx, collider_index),
            None => Ok(Vec::new()),
        }
    }

    /// Reads accumulated per-vertex snow contact feedback for all tracked colliders in one GPU readback.
    pub fn all_vertex_contacts(&self) -> SnowResult<Vec<crate::SolidContactFrame>> {
        match &self.feedback {
            Some(fb) => fb.read_all(&self.ctx),
            None => Ok(Vec::new()),
        }
    }

    /// Adds snow between frames. Points with zero velocity start at rest
    /// under their overburden and wake when something reaches them.
    pub fn add(&mut self, points: &[SnowParticle], at_rest: bool) -> SnowResult<()> {
        if points.is_empty() {
            return Ok(());
        }
        let cell = self.config.cell;
        let up = -Vec3::from(self.config.gravity);
        let limit = Vec3::from(self.pages.map(|n| (n * 4) as f32)) - Vec3::splat(8.6);
        let target = self.effective_tile_vram_target();
        let projected_gpu_bytes = (u64::from(self.particles) + points.len() as u64)
            .saturating_mul(PARTICLE_GPU_BYTES);
        let park_directly = at_rest
            && target < u64::MAX
            && (!self.parked.is_empty() || projected_gpu_bytes > target);

        if park_directly {
            // Validate upfront so a bad point never partially mutates `parked`.
            for (i, p) in points.iter().enumerate() {
                if (p.material as usize) >= self.config.materials.len() {
                    return Err(SnowError::InvalidConfig(format!(
                        "particle {i} uses missing material {}",
                        p.material
                    )));
                }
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
            }
            let up_len = up.length();
            let base_id = self.added_total;
            let mut touched_tiles = HashSet::new();
            let has_mesh_cache = !self.tile_mesh_cache.is_empty();
            for (i, p) in points.iter().enumerate() {
                let m = &self.config.materials[p.material as usize];
                let x = (Vec3::from(p.position) - self.origin) / cell;
                let fixed = (x * FIXED).round().to_array().map(|v| v as u32);
                let place = [fixed[0], fixed[1], fixed[2], p.compaction.to_bits()];
                let noise = (strength_noise(x) * 255.0) as u32;
                let attr = p.material
                    | (((p.fill * 1023.0).round() as u32).max(1) << 8)
                    | (noise << 18)
                    | ((hash((base_id + i as u64) as u32) >> 28) << 28);
                let stiff = (m.stiffening * p.compaction.clamp(-0.7, m.stiff_limit())).exp();
                let load = -m.density * up_len * p.overburden.max(0.0)
                    / ((m.bulk() + 4.0 / 3.0 * m.shear()) * stiff);
                let packed = PackedParticle {
                    place,
                    strain_a: [0.0, 0.0, load, p.damage],
                    strain_b: [0.0, 0.0, 0.0, f32::from_bits(attr)],
                };
                let blk = block_of_fixed(place);
                let tile_key = tile_of_block(blk);
                if self.parked.entry(tile_key).or_default().push(packed, blk) {
                    self.parked_blocks = self.parked_blocks.saturating_add(1);
                }
                if p.compaction > self.parked_densest {
                    self.parked_densest = p.compaction;
                }
                if has_mesh_cache {
                    touched_tiles.insert(tile_key);
                }
            }
            for t in touched_tiles {
                self.invalidate_tile_mesh(t);
            }
            self.parked_particles += points.len() as u64;
            self.added_total += points.len() as u64;
            self.densest = self.densest.max(self.parked_densest);
            self.refresh_stats_memory();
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
        let mut place = Vec::with_capacity(points.len());
        let mut a = Vec::with_capacity(points.len());
        let mut b = Vec::with_capacity(points.len());
        let mut keys = Vec::with_capacity(points.len());
        let base_id = self.added_total;
        let up_len = up.length();
        let mut awake_lo = Vec3::splat(f32::MAX);
        let mut awake_hi = Vec3::splat(f32::MIN);
        let mut awake_speed = 0.0f32;
        let mut touched_tiles = HashSet::new();
        let has_mesh_cache = !self.tile_mesh_cache.is_empty();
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
            let pl = [fixed[0], fixed[1], fixed[2], p.compaction.to_bits()];
            place.push(pl);
            let noise = (strength_noise(x) * 255.0) as u32;
            let mut attr = p.material
                | (((p.fill * 1023.0).round() as u32).max(1) << 8)
                | (noise << 18)
                | ((hash((base_id + i as u64) as u32) >> 28) << 28);
            if at_rest {
                let stiff = (m.stiffening * p.compaction.clamp(-0.7, m.stiff_limit())).exp();
                let load = -m.density * up_len * p.overburden.max(0.0)
                    / ((m.bulk() + 4.0 / 3.0 * m.shear()) * stiff);
                a.push([0.0, 0.0, load, p.damage]);
            } else {
                attr |= 1 << 26;
                let v = Vec3::from(p.velocity);
                a.push([v.x, v.y, v.z, p.damage]);
                let pos = Vec3::from(p.position);
                awake_lo = awake_lo.min(pos);
                awake_hi = awake_hi.max(pos);
                awake_speed = awake_speed.max(v.length());
            }
            b.push([0.0, 0.0, 0.0, f32::from_bits(attr)]);
            let blk = block_of_fixed(pl);
            if has_mesh_cache {
                touched_tiles.insert(tile_of_block(blk));
            }
            let key = u64::from(blk[0])
                + u64::from(self.pages[0])
                    * (u64::from(blk[1]) + u64::from(self.pages[1]) * u64::from(blk[2]));
            if keys.last() != Some(&key) {
                keys.push(key);
            }
        }
        if !at_rest && !self.parked.is_empty() {
            let frame_dt = 1.0 / self.config.fps;
            let reach = (awake_speed + up_len * frame_dt) * frame_dt * 2.0 + 16.0 * cell;
            if let Some(range) =
                self.world_aabb_to_tile_range(awake_lo - Vec3::splat(reach), awake_hi + Vec3::splat(reach))
            {
                self.pending_awake_tiles.push(range);
            }
        }
        for t in touched_tiles {
            self.invalidate_tile_mesh(t);
        }
        if total > self.particle_capacity {
            let grown = if self.particles == 0 {
                total
            } else {
                total.saturating_add(total / 4)
            };
            self.resize_particles(grown)?;
        }
        keys.sort_unstable();
        keys.dedup();
        let blocks = keys.len() as u32;
        let needed = self.gpu_blocks.saturating_add(blocks);
        if needed + needed / 4 > self.full_capacity {
            self.grow_full(needed + needed / 2 + 256)?;
        }
        let at = u64::from(self.particles) * 16;
        let byte_len = (points.len() as u64) * 16;
        let side = self.particle_side;
        write_chunked(&self.ctx, &self.buffers[&Place(side)], at, bytemuck::cast_slice(&place));
        write_chunked(&self.ctx, &self.buffers[&StrainA(side)], at, bytemuck::cast_slice(&a));
        write_chunked(&self.ctx, &self.buffers[&StrainB(side)], at, bytemuck::cast_slice(&b));
        {
            let mut encoder = self.ctx.device.create_command_encoder(&Default::default());
            encoder.clear_buffer(&self.buffers[&Motion(side)], at, Some(byte_len));
            self.ctx.queue.submit([encoder.finish()]);
        }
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
            write_chunked(
                &self.ctx,
                &self.buffers[&WetStain(side)],
                at,
                bytemuck::cast_slice(&wet),
            );
        }
        self.particles = total;
        self.added_total += points.len() as u64;
        self.densest = points
            .iter()
            .map(|p| p.compaction)
            .fold(self.densest, f32::max);
        self.ctx
            .queue
            .write_buffer(&self.buffers[&Counters], 0, bytemuck::bytes_of(&total));
        self.sorted = false;
        self.gpu_blocks = needed;
        self.refresh_stats_memory();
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
                f32::from_bits(u32::from(!c.active_tiles)),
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

    fn pose_table(&self, frame: u32, use_next_slot: bool) -> Vec<Pose> {
        let n = self.substeps();
        let frame_dt = 1.0 / self.config.fps;
        let slot_bias = if use_next_slot { 2.0 } else { 0.0 };
        let mut out = Vec::with_capacity(n as usize * self.config.colliders.len().max(1));
        for s in 0..n {
            let alpha = (s + 1) as f32 / n as f32;
            let t = f64::from(frame) - 1.0 + f64::from(s + 1) / f64::from(n);
            for c in &self.config.colliders {
                let mut pose = Pose::zeroed();
                if !c.solid.enabled {
                    // Park it where nothing can touch it.
                    pose.rotation = Quat::IDENTITY.to_array();
                    pose.origin = [1.0e9, 1.0e9, 1.0e9, -1.0];
                    out.push(pose);
                    continue;
                }
                if matches!(&c.solid.shape, ColliderShape::DeformingMesh(_)) {
                    pose.rotation = Quat::IDENTITY.to_array();
                    pose.origin = [0.0, 0.0, 0.0, slot_bias + alpha];
                    pose.linear = [0.0, 0.0, 0.0, c.friction];
                    pose.angular = [0.0, 0.0, 0.0, c.adhesion];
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

    /// Refits and updates all deforming mesh collider BVHs and GPU narrow-band
    /// midpoint SDFs in-place for `frame` (and `frame + 1` for wake queries),
    /// then waits for the GPU update to finish.
    pub fn update_deforming_colliders(&mut self, frame: u32) -> SnowResult<()> {
        let Some(deform) = &mut self.deforming else {
            return Ok(());
        };
        let lattice = &self.buffers[&Lattice];
        deform.prepare(&self.ctx, &self.config, lattice, frame.max(1), frame.max(1) + 1);
        let mut encoder = self.ctx.device.create_command_encoder(&Default::default());
        deform.encode(&self.ctx, &mut encoder, lattice);
        self.ctx.queue.submit([encoder.finish()]);
        let _ = self.ctx.device.poll(wgpu::PollType::wait_indefinitely());
        Ok(())
    }

    fn prepare_deforming(&mut self, cur_frame: u32, next_frame: u32) {
        if let Some(deform) = &mut self.deforming {
            let lattice = &self.buffers[&Lattice];
            deform.prepare(&self.ctx, &self.config, lattice, cur_frame, next_frame);
        }
    }

    fn encode_deforming_sdf(&mut self, encoder: &mut wgpu::CommandEncoder) {
        if let Some(deform) = &mut self.deforming {
            let lattice = &self.buffers[&Lattice];
            deform.encode(&self.ctx, encoder, lattice);
        }
    }

    fn encode_contact_feedback(&self, encoder: &mut wgpu::CommandEncoder) {
        let Some(fb) = &self.feedback else {
            return;
        };
        let p = self.particle_side;
        let ws = self
            .coupling
            .as_ref()
            .and_then(|_| self.buffers.get(&WetStain(p)));
        fb.encode(
            &self.ctx,
            encoder,
            &self.buffers[&Now],
            &self.buffers[&Place(p)],
            &self.buffers[&StrainB(p)],
            &self.buffers[&FullPages],
            &self.buffers[&Cells],
            &self.buffers[&Materials],
            &self.buffers[&Counters],
            ws,
        );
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
        encoder.clear_buffer(&self.buffers[&TileWake], 0, None);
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
                    ("full.count_halo", Row(7)),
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
                &[
                    ("full.move_particles", Row(0)),
                    ("full.count_halo", Row(7)),
                    ("full.finish", Once),
                ],
                0,
            );
        }
        self.particle_side ^= 1;
    }

    /// Bins the currently uploaded GPU particles into `FullPages`/`FullKeys`/`Cells`
    /// for slabbed meshing without touching `Busy`, `PosesNext`, or active
    /// particle velocities.
    pub(crate) fn bin_only_for_mesh(&mut self) -> SnowResult<u32> {
        let mut u = self.uniform(self.frame + 1, 1.0);
        // Bit 1 (`2u`): keep `motion_in` even though `Stir` is zeroed.
        u.carry[3] = f32::from_bits(2u32);
        self.ctx
            .queue
            .write_buffer(&self.buffers[&Sort], 0, bytemuck::bytes_of(&u));
        let table = self.material_table();
        self.upload(Materials, "snow materials", &table)?;
        loop {
            self.write_forget_rows();
            let mut encoder = self.ctx.device.create_command_encoder(&Default::default());
            encoder.clear_buffer(&self.buffers[&Stir], 0, None);
            use At::*;
            self.record(
                &mut encoder,
                "rest",
                &[
                    ("full.begin", Once),
                    ("full.forget", Row(10)),
                    ("full.claim", Row(0)),
                    ("full.plan", Once),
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
            self.particle_side ^= 1;
            let c = self.submit(encoder)?;
            if self.outgrown(&c)? {
                continue;
            }
            self.particles = c[0];
            self.gpu_blocks = c[4];
            return Ok(c[4]);
        }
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
        self.prepare_deforming(self.frame.max(1), self.frame + 1);
        let poses = self.pose_table(self.frame + 1, true);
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
        self.gpu_blocks = c[4];
        self.active_halo = c[11];
        let s = &mut self.stats;
        s.active = c[1];
        s.active_blocks = c[5];
        s.escaped = c[8];
        s.max_speed = f32::from_bits(c[10]);
        self.max_speed = s.max_speed;
        self.densest = f32::from_bits(c[15]).max(self.parked_densest);
        self.refresh_stats_memory();
        Ok(())
    }

    pub fn step_frame(&mut self) -> SnowResult<SnowStats> {
        self.step_frame_internal(None)
    }

    pub(crate) fn step_frame_internal(
        &mut self,
        coupled: Option<(&ba_fluid_gpu::LiquidCouplingView<'_>, &crate::SnowLiquidCoupling)>,
    ) -> SnowResult<SnowStats> {
        if coupled.is_some() && !self.parked.is_empty() {
            self.page_in_all()?;
        } else {
            self.sync_active_window(self.frame + 1)?;
        }
        if !self.sorted {
            self.sort_all()?;
        }
        if !self.tile_mesh_cache.is_empty() && self.stats.active_blocks > 0 {
            self.invalidate_active_mesh_tiles()?;
        }

        // Zero-active fast path: skip all P2G/grid/G2P substeps and layout
        // sorts when every block is asleep.
        if self.stats.active == 0 && coupled.is_none() {
            self.frame += 1;
            let steps = self.substeps();
            if self.grid_capacity > 1024 {
                self.resize_grid(256, false)?;
            }
            // Keep `Slot::Now` populated so coupled meshing or downstream
            // readers that inspect `Now` after an idle frame see valid bounds.
            let now = self.uniform(self.frame, 1.0);
            self.ctx
                .queue
                .write_buffer(&self.buffers[&Now], 0, bytemuck::bytes_of(&now));
            if self.air_active {
                let table = self.material_table();
                self.upload(Materials, "snow materials", &table)?;
                self.prepare_deforming(self.frame, self.frame + 1);
                if self.deforming.is_some() {
                    let mut enc = self.ctx.device.create_command_encoder(&Default::default());
                    self.encode_deforming_sdf(&mut enc);
                    self.ctx.queue.submit([enc.finish()]);
                }
                let poses = self.pose_table(self.frame, false);
                self.upload(Poses, "snow poses", &poses)?;
            }
            if self.config.collider_speed(self.frame + 1) > 0.0 || !self.config.active_tiles {
                self.sort_all()?;
            }
            let p = self.particle_side;
            if self.feedback.is_some()
                && self.sorted
                && self.config.collider_speed(self.frame) > 0.0
                && self.buffers.contains_key(&Slot::FullPages)
                && self.buffers.contains_key(&Slot::Cells)
                && self.buffers.contains_key(&Now)
                && self.buffers.contains_key(&Counters)
                && self.buffers.contains_key(&Materials)
                && self.buffers.contains_key(&Place(p))
                && self.buffers.contains_key(&StrainB(p))
            {
                let has_ws = self.coupling.is_some();
                if let Some(fb) = &mut self.feedback {
                    fb.prepare(&self.ctx, &self.config, self.frame, has_ws);
                }
                let mut enc = self.ctx.device.create_command_encoder(&Default::default());
                self.encode_contact_feedback(&mut enc);
                self.ctx.queue.submit([enc.finish()]);
            }
            if self.config.measure_contact {
                self.contact.fill(ContactLoad::default());
            }
            let s = &mut self.stats;
            s.frame = self.frame;
            s.substeps = steps;
            s.sorts = 0;
            s.grid_blocks = 0;
            s.limited = 0;
            s.timings.clear();
            self.evict_sleeping_tiles()?;
            self.refresh_stats_memory();
            return Ok(self.stats.clone());
        }

        // Size the active sparse grid from the exact 1-ring halo counted by
        // `full.count_halo` (tight for dense slabs, generous for sparse spray),
        // and shrink it back down once blocks settle and re-sleep.
        let page_limit = self.page_count()?.min(u64::from(u32::MAX)) as u32;
        let halo = u64::from(self.active_halo).max(u64::from(self.stats.active_blocks));
        let want = (halo * 2 + u64::from(self.stats.grid_blocks) / 2 + 1024)
            .min(u64::from(page_limit)) as u32;
        if want > self.grid_capacity {
            let grown = want.saturating_add(want / 4).min(page_limit);
            self.resize_grid(grown, true)?;
        } else if self.grid_capacity > want.saturating_mul(2)
            && self.grid_capacity > 1024
            && self.stats.grid_blocks <= want
        {
            self.resize_grid(want, self.stats.grid_blocks > 0)?;
        }
        if self.gpu_blocks + self.gpu_blocks / 2 > self.full_capacity {
            self.grow_full(self.gpu_blocks.saturating_mul(2).saturating_add(256))?;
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
        self.prepare_deforming(self.frame, self.frame + 1);
        let has_ws = self.coupling.is_some();
        if let Some(fb) = &mut self.feedback {
            fb.prepare(&self.ctx, &self.config, self.frame, has_ws);
        }
        let poses = self.pose_table(self.frame, false);
        self.upload(Poses, "snow poses", &poses)?;
        let poses = self.pose_table(self.frame + 1, true);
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
        self.encode_deforming_sdf(&mut encoder);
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
        self.encode_contact_feedback(&mut encoder);
        if let Some(clock) = &self.clock {
            clock.resolve(&mut encoder);
        }
        let c = self.submit(encoder)?;
        self.grid_dt = dt;
        if self.outgrown(&c)? {
            self.sort_all()?;
            if self.feedback.is_some() {
                let mut fb_enc = self.ctx.device.create_command_encoder(&Default::default());
                self.encode_contact_feedback(&mut fb_enc);
                self.ctx.queue.submit([fb_enc.finish()]);
            }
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
        if !self.tile_mesh_cache.is_empty() && self.stats.active_blocks > 0 {
            self.invalidate_active_mesh_tiles()?;
        }
        if coupled.is_none() {
            self.evict_sleeping_tiles()?;
        }
        self.refresh_stats_memory();
        Ok(self.stats.clone())
    }

    /// Soft GPU-residency target in bytes for double-buffered particle storage.
    pub(crate) fn effective_tile_vram_target(&self) -> u64 {
        if !self.config.active_tiles || !self.paging_allowed || self.coupling.is_some() {
            return u64::MAX;
        }
        if self.config.tile_vram_target != 0 {
            return self.config.tile_vram_target;
        }
        let binding = self
            .ctx
            .summary
            .max_storage_buffer_binding_size
            .min(self.ctx.summary.max_buffer_size);
        let vram = self.ctx.summary.device_local_vram_bytes;
        let from_vram = if vram > 0 {
            vram / 32
        } else {
            1024 * 1024 * 1024
        };
        from_vram.min(binding / 2).max(128 * 1024 * 1024)
    }

    pub(crate) fn invalidate_tile_mesh(&mut self, t: [u32; 3]) {
        if self.tile_mesh_cache.is_empty() {
            return;
        }
        for dz in -1i32..=1 {
            let Some(z) = t[2].checked_add_signed(dz) else {
                continue;
            };
            for dy in -1i32..=1 {
                let Some(y) = t[1].checked_add_signed(dy) else {
                    continue;
                };
                for dx in -1i32..=1 {
                    let Some(x) = t[0].checked_add_signed(dx) else {
                        continue;
                    };
                    self.tile_mesh_cache.remove(&[x, y, z]);
                }
            }
        }
    }

    fn invalidate_active_mesh_tiles(&mut self) -> SnowResult<()> {
        let n = self.stats.active_blocks as usize;
        if n == 0 || self.tile_mesh_cache.is_empty() {
            return Ok(());
        }
        let keys = self
            .ctx
            .read_buffer_typed::<u32>(&self.buffers[&FullKeys], n)?;
        let mut tiles = HashSet::new();
        for key in keys {
            tiles.insert(tile_of_block(self.unpage(key)));
        }
        for t in tiles {
            self.invalidate_tile_mesh(t);
        }
        Ok(())
    }

    fn tile_dims(&self) -> [u32; 3] {
        self.pages.map(|p| p.div_ceil(TILE_BLOCKS).max(1))
    }

    fn world_aabb_to_tile_range(&self, lo: Vec3, hi: Vec3) -> Option<([u32; 3], [u32; 3])> {
        let tile_world = self.config.cell * (4 * TILE_BLOCKS) as f32;
        let dims = self.tile_dims();
        let mut tlo = [0u32; 3];
        let mut thi = [0u32; 3];
        for k in 0..3 {
            let a = ((lo[k] - self.origin[k]) / tile_world).floor();
            let b = ((hi[k] - self.origin[k]) / tile_world).floor();
            if b < 0.0 || a >= dims[k] as f32 {
                return None;
            }
            tlo[k] = a.max(0.0) as u32;
            thi[k] = (b.max(0.0) as u32).min(dims[k] - 1);
        }
        Some((tlo, thi))
    }

    fn read_tile_wake(&self) -> SnowResult<Vec<u32>> {
        let dims = self.tile_dims();
        let count = (dims[0] as usize) * (dims[1] as usize) * (dims[2] as usize);
        Ok(self
            .ctx
            .read_buffer_typed::<u32>(&self.buffers[&TileWake], count)?)
    }

    /// Computes the exact set of macro-tiles that can contain a `level >= 1`
    /// block on `frames`. Only `level >= 1` blocks participate in `layout` and
    /// `step`; fast-particle ballistic lookahead is recorded directly per
    /// macro-tile in `TileWake` by `full.measure`, avoiding global-`max_speed`
    /// over-expansion around slow settling blocks.
    ///
    /// Returns `None` when the entire domain is required (e.g. a moving plane).
    fn needed_tiles(
        &self,
        frames: &[u32],
        active_keys: &[u32],
        tile_wake: &[u32],
    ) -> Option<HashSet<[u32; 3]>> {
        let dims = self.tile_dims();
        let total_tiles = u64::from(dims[0]) * u64::from(dims[1]) * u64::from(dims[2]);
        let mut set = HashSet::new();
        let insert_range = |set: &mut HashSet<[u32; 3]>, lo: [u32; 3], hi: [u32; 3]| -> bool {
            let span = u64::from(hi[0] - lo[0] + 1)
                * u64::from(hi[1] - lo[1] + 1)
                * u64::from(hi[2] - lo[2] + 1);
            if span >= total_tiles {
                return false;
            }
            for z in lo[2]..=hi[2] {
                for y in lo[1]..=hi[1] {
                    for x in lo[0]..=hi[0] {
                        set.insert([x, y, z]);
                    }
                }
            }
            true
        };

        for &(lo, hi) in &self.pending_awake_tiles {
            if !insert_range(&mut set, lo, hi) {
                return None;
            }
        }

        // Exact ballistic-path + 2-block wake/hold-ring marks from `full.measure`.
        let (dx_t, dy_t) = (dims[0], dims[1]);
        for (i, &w) in tile_wake.iter().enumerate() {
            if w != 0 {
                let i = i as u32;
                set.insert([i % dx_t, (i / dx_t) % dy_t, i / (dx_t * dy_t)]);
            }
        }

        let cell = self.config.cell;
        let frame_dt = 1.0 / self.config.fps;
        let span = Vec3::from(self.config.max).distance(self.config.min.into());
        // (wake.z + 4.4) cells for level-3 contact + 2 blocks (8 cells) for
        // wake_near/hold_ring + 2.1 cells margin (swept AABB already covers
        // the collider's motion over the whole frame).
        let pad = Vec3::splat(16.5 * cell);
        for &f in frames {
            for c in &self.config.colliders {
                match c.moving_swept_aabb(f, frame_dt, span) {
                    None => {}
                    Some(None) => return None,
                    Some(Some((lo, hi))) => {
                        if let Some((tlo, thi)) = self.world_aabb_to_tile_range(lo - pad, hi + pad)
                            && !insert_range(&mut set, tlo, thi)
                        {
                            return None;
                        }
                    }
                }
            }
        }

        // Keep every tile that currently owns an active (level >= 1) block.
        // Level-3 (±2) and level-2 (±1) halos are already marked in `TileWake`,
        // so level-1 frozen ghost blocks do not expand into an extra tile ring.
        for &key in active_keys {
            set.insert(tile_of_block(self.unpage(key)));
        }
        Some(set)
    }

    /// Saves the 2-block-expanded tile ranges of currently active blocks into
    /// `pending_awake_tiles` before an operation sets `self.sorted = false`.
    /// (`TileWake` is preserved on the GPU until the next `encode_full_sort`.)
    pub(crate) fn remember_active_tile_ranges(&mut self, active_keys: &[u32]) {
        if active_keys.is_empty() {
            return;
        }
        let mut tiles = HashSet::new();
        for &key in active_keys {
            tiles.insert(tile_of_block(self.unpage(key)));
        }
        for t in tiles {
            self.pending_awake_tiles.push((t, t));
        }
    }

    fn sync_active_window(&mut self, frame: u32) -> SnowResult<bool> {
        if self.parked.is_empty() {
            self.pending_awake_tiles.clear();
            return Ok(false);
        }
        if self.effective_tile_vram_target() == u64::MAX {
            self.pending_awake_tiles.clear();
            self.page_in_all()?;
            return Ok(true);
        }
        let active_keys = if self.sorted && self.stats.active_blocks > 0 {
            self.ctx.read_buffer_typed::<u32>(
                &self.buffers[&FullKeys],
                self.stats.active_blocks as usize,
            )?
        } else {
            Vec::new()
        };
        let tile_wake = if self.stats.active_blocks > 0 || self.frame > 0 {
            self.read_tile_wake()?
        } else {
            Vec::new()
        };
        let needed = self.needed_tiles(&[frame], &active_keys, &tile_wake);
        self.pending_awake_tiles.clear();
        let Some(needed) = needed else {
            self.page_in_all()?;
            return Ok(true);
        };
        let mut to_load: Vec<[u32; 3]> = needed
            .into_iter()
            .filter(|t| self.parked.contains_key(t))
            .collect();
        if to_load.is_empty() {
            return Ok(false);
        }
        to_load.sort_unstable();
        self.page_in_tiles(&to_load)?;
        Ok(true)
    }

    pub(crate) fn page_in_all(&mut self) -> SnowResult<()> {
        if self.parked.is_empty() {
            return Ok(());
        }
        let mut keys: Vec<[u32; 3]> = self.parked.keys().copied().collect();
        keys.sort_unstable();
        self.page_in_tiles(&keys)
    }

    fn page_in_tiles(&mut self, tiles: &[[u32; 3]]) -> SnowResult<()> {
        let mut add_count = 0u64;
        let mut add_blocks = 0u32;
        for t in tiles {
            if let Some(tile) = self.parked.get(t) {
                add_count += tile.particles.len() as u64;
                add_blocks = add_blocks.saturating_add(tile.blocks);
            }
        }
        if add_count == 0 {
            return Ok(());
        }
        let total = u32::try_from(u64::from(self.particles) + add_count).map_err(|_| {
            SnowError::Overflow {
                kind: "snow particles",
                needed: u64::from(self.particles) + add_count,
                capacity: u32::MAX.into(),
            }
        })?;
        if total > self.particle_capacity {
            let grown = if total > 8_000_000 {
                total.saturating_add(total / 16)
            } else if total > 4_000_000 {
                total.saturating_add(total / 8)
            } else {
                total.saturating_add(total / 4)
            };
            self.resize_particles(grown)?;
        }
        let needed_blocks = self.gpu_blocks.saturating_add(add_blocks);
        if needed_blocks + needed_blocks / 4 > self.full_capacity {
            self.grow_full(needed_blocks + needed_blocks / 2 + 256)?;
        }

        const BATCH: usize = 1_000_000;
        let mut place = Vec::with_capacity((add_count as usize).min(BATCH));
        let mut sa = Vec::with_capacity((add_count as usize).min(BATCH));
        let mut sb = Vec::with_capacity((add_count as usize).min(BATCH));
        let side = self.particle_side;
        let start_at = u64::from(self.particles) * 16;
        let mut cursor = self.particles;
        let mut recompute_densest = false;

        let flush = |ctx: &GpuContext,
                     buffers: &HashMap<Slot, Buffer>,
                     cursor: &mut u32,
                     place: &mut Vec<[u32; 4]>,
                     sa: &mut Vec<[f32; 4]>,
                     sb: &mut Vec<[f32; 4]>| {
            if place.is_empty() {
                return;
            }
            let at = u64::from(*cursor) * 16;
            write_chunked(ctx, &buffers[&Place(side)], at, bytemuck::cast_slice(place));
            write_chunked(ctx, &buffers[&StrainA(side)], at, bytemuck::cast_slice(sa));
            write_chunked(ctx, &buffers[&StrainB(side)], at, bytemuck::cast_slice(sb));
            *cursor += place.len() as u32;
            place.clear();
            sa.clear();
            sb.clear();
        };

        for t in tiles {
            let Some(tile) = self.parked.remove(t) else {
                continue;
            };
            self.parked_particles -= tile.particles.len() as u64;
            self.parked_blocks = self.parked_blocks.saturating_sub(tile.blocks);
            if tile.max_compaction >= self.parked_densest {
                recompute_densest = true;
            }
            for p in tile.particles {
                place.push(p.place);
                sa.push(p.strain_a);
                sb.push(p.strain_b);
                if place.len() >= BATCH {
                    flush(&self.ctx, &self.buffers, &mut cursor, &mut place, &mut sa, &mut sb);
                }
            }
        }
        flush(&self.ctx, &self.buffers, &mut cursor, &mut place, &mut sa, &mut sb);

        // Zero Motion for newly paged-in sleeping particles so no stale velocity
        // is ever seen by `full.measure`.
        let mut encoder = self.ctx.device.create_command_encoder(&Default::default());
        encoder.clear_buffer(&self.buffers[&Motion(side)], start_at, Some(add_count * 16));
        self.ctx.queue.submit([encoder.finish()]);

        if recompute_densest {
            self.parked_densest = self
                .parked
                .values()
                .map(|t| t.max_compaction)
                .fold(0.0, f32::max);
        }
        self.particles = total;
        self.gpu_blocks = needed_blocks;
        self.ctx
            .queue
            .write_buffer(&self.buffers[&Counters], 0, bytemuck::bytes_of(&total));
        self.sorted = false;
        self.refresh_stats_memory();
        Ok(())
    }

    /// Parks settled sleeping macro-tiles outside the upcoming active window
    /// back to host RAM and shrinks GPU particle/full buffers when idle.
    fn evict_sleeping_tiles(&mut self) -> SnowResult<()> {
        let target = self.effective_tile_vram_target();
        if target == u64::MAX || !self.sorted {
            return Ok(());
        }
        let active_blocks = self.stats.active_blocks;
        let active_count = self.stats.active;
        if self.gpu_blocks <= active_blocks || self.particles <= active_count {
            return Ok(());
        }
        let cur_bytes = u64::from(self.particles).saturating_mul(PARTICLE_GPU_BYTES);
        if cur_bytes <= target {
            return Ok(());
        }
        let full_keys = self
            .ctx
            .read_buffer_typed::<u32>(&self.buffers[&FullKeys], self.gpu_blocks as usize)?;
        let active_keys = &full_keys[..active_blocks as usize];
        let tile_wake = self.read_tile_wake()?;
        let lookahead: &[u32] = if cur_bytes > target.saturating_mul(2) {
            &[self.frame + 1]
        } else {
            &[self.frame + 1, self.frame + 2]
        };
        let Some(needed) = self.needed_tiles(lookahead, active_keys, &tile_wake) else {
            return Ok(());
        };
        let sleep_blocks = (self.gpu_blocks - active_blocks) as usize;
        let mut evict_flags = Vec::with_capacity(sleep_blocks);
        let mut evict_blocks = 0u32;
        for &key in &full_keys[active_blocks as usize..] {
            let t = tile_of_block(self.unpage(key));
            let ev = !needed.contains(&t);
            if ev {
                evict_blocks += 1;
            }
            evict_flags.push(ev);
        }
        if evict_blocks == 0 {
            return Ok(());
        }
        // Hysteresis prevents thrashing when only a tiny fringe just fell asleep.
        if target > 1
            && evict_blocks.saturating_mul(4) < self.gpu_blocks
            && cur_bytes < target.saturating_mul(2)
        {
            return Ok(());
        }

        // Read cell-start offsets for the sleeping blocks (`64` cells/block + 1 sentinel).
        let cell_offset = u64::from(active_blocks) * 64 * 4;
        let cell_words = sleep_blocks * 64 + 1;
        let cell_starts: Vec<u32> = self.staging.read_ranges(
            &self.ctx,
            &[(&self.buffers[&Cells], cell_offset, (cell_words * 4) as u64)],
            |bytes| {
                let words: &[u32] = bytemuck::cast_slice(bytes);
                (0..=sleep_blocks).map(|i| words[i * 64]).collect()
            },
        )?;

        let mut evict_runs: Vec<(u32, u32)> = Vec::new();
        let mut keep_runs: Vec<(u32, u32)> = Vec::new();
        for (i, &ev) in evict_flags.iter().enumerate() {
            let (s, e) = (cell_starts[i], cell_starts[i + 1]);
            if s >= e {
                continue;
            }
            let runs = if ev { &mut evict_runs } else { &mut keep_runs };
            if let Some(last) = runs.last_mut().filter(|r| r.1 == s) {
                last.1 = e;
            } else {
                runs.push((s, e));
            }
        }

        // Read evicted sleeping particles back in bounded chunks so `Staging`
        // never balloons.
        const READ_CHUNK: u32 = 1_500_000;
        let p = self.particle_side;
        let mut batch_runs: Vec<(u32, u32)> = Vec::new();
        let mut evicted_total = 0u64;
        let mut run_idx = 0usize;
        let mut run_pos = evict_runs.first().map_or(0, |r| r.0);
        while run_idx < evict_runs.len() {
            batch_runs.clear();
            let mut batch_count = 0u32;
            while run_idx < evict_runs.len() && batch_count < READ_CHUNK {
                let (_, end) = evict_runs[run_idx];
                let take = (end - run_pos).min(READ_CHUNK - batch_count);
                batch_runs.push((run_pos, run_pos + take));
                batch_count += take;
                run_pos += take;
                if run_pos >= end {
                    run_idx += 1;
                    run_pos = evict_runs.get(run_idx).map_or(0, |r| r.0);
                }
            }
            if batch_count == 0 {
                break;
            }
            let mut sources = Vec::with_capacity(batch_runs.len() * 3);
            let buf_pl = &self.buffers[&Place(p)];
            let buf_sa = &self.buffers[&StrainA(p)];
            let buf_sb = &self.buffers[&StrainB(p)];
            for &(s, e) in &batch_runs {
                sources.push((buf_pl, u64::from(s) * 16, u64::from(e - s) * 16));
            }
            for &(s, e) in &batch_runs {
                sources.push((buf_sa, u64::from(s) * 16, u64::from(e - s) * 16));
            }
            for &(s, e) in &batch_runs {
                sources.push((buf_sb, u64::from(s) * 16, u64::from(e - s) * 16));
            }
            let plane = (batch_count as usize) * 16;
            let parked = &mut self.parked;
            let parked_blocks = &mut self.parked_blocks;
            let parked_densest = &mut self.parked_densest;
            self.staging.read_ranges(&self.ctx, &sources, |bytes| {
                let (pl_b, rest) = bytes.split_at(plane);
                let (sa_b, sb_b) = rest.split_at(plane);
                let pls: &[[u32; 4]] = bytemuck::cast_slice(pl_b);
                let sas: &[[f32; 4]] = bytemuck::cast_slice(sa_b);
                let sbs: &[[f32; 4]] = bytemuck::cast_slice(sb_b);
                for i in 0..pls.len() {
                    let mut sb = sbs[i];
                    sb[3] = f32::from_bits(sb[3].to_bits() & !FROZEN_BIT);
                    let packed = PackedParticle {
                        place: pls[i],
                        strain_a: sas[i],
                        strain_b: sb,
                    };
                    let blk = block_of_fixed(packed.place);
                    let t = tile_of_block(blk);
                    if parked.entry(t).or_default().push(packed, blk) {
                        *parked_blocks = parked_blocks.saturating_add(1);
                    }
                    let comp = f32::from_bits(packed.place[3]);
                    if comp > *parked_densest {
                        *parked_densest = comp;
                    }
                }
            })?;
            evicted_total += u64::from(batch_count);
        }
        self.parked_particles += evicted_total;

        // Compact kept particles (`0..active_count` + `keep_runs`).
        let mut new_count = active_count;
        if !keep_runs.is_empty() {
            let dst = p ^ 1;
            let mut encoder = self.ctx.device.create_command_encoder(&Default::default());
            let copy_all = |enc: &mut wgpu::CommandEncoder, src_off: u32, dst_off: u32, len: u32| {
                if len == 0 {
                    return;
                }
                let (so, doff, bytes) = (
                    u64::from(src_off) * 16,
                    u64::from(dst_off) * 16,
                    u64::from(len) * 16,
                );
                for (a, b) in [
                    (Place(p), Place(dst)),
                    (StrainA(p), StrainA(dst)),
                    (StrainB(p), StrainB(dst)),
                    (Motion(p), Motion(dst)),
                ] {
                    enc.copy_buffer_to_buffer(&self.buffers[&a], so, &self.buffers[&b], doff, bytes);
                }
            };
            copy_all(&mut encoder, 0, 0, active_count);
            for &(s, e) in &keep_runs {
                let len = e - s;
                copy_all(&mut encoder, s, new_count, len);
                new_count += len;
            }
            self.ctx.queue.submit([encoder.finish()]);
            self.particle_side = dst;
        }

        self.remember_active_tile_ranges(active_keys);
        self.particles = new_count;
        self.gpu_blocks = self.gpu_blocks.saturating_sub(evict_blocks);
        self.ctx
            .queue
            .write_buffer(&self.buffers[&Counters], 0, bytemuck::bytes_of(&new_count));
        self.sorted = false;

        // Shrink GPU particle/full buffers when the resident working set drops sharply.
        if self.particle_capacity
            > self
                .particles
                .saturating_add(self.particles / 2)
                .max(4096)
            && u64::from(self.particle_capacity).saturating_mul(PARTICLE_GPU_BYTES) > target
        {
            let shrunk = self.particles.saturating_add(self.particles / 8).max(256);
            self.resize_particles(shrunk)?;
        }
        if self.full_capacity > self.gpu_blocks.saturating_mul(3).max(4096) {
            let shrunk = self.gpu_blocks.saturating_mul(2).max(256);
            self.grow_full(shrunk)?;
        }
        self.refresh_stats_memory();
        Ok(())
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
        self.prepare_deforming(self.frame.max(1), self.frame + 1);
        let poses = self.pose_table(self.frame + 1, true);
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

    #[inline]
    fn unpack_particle(
        &self,
        x: &[u32; 4],
        a: &[f32; 4],
        b: &[f32; 4],
        vel: [f32; 3],
    ) -> SnowParticle {
        let attr = b[3].to_bits();
        let cells = Vec3::new(x[0] as f32, x[1] as f32, x[2] as f32) / FIXED;
        SnowParticle {
            position: (self.origin + cells * self.config.cell).to_array(),
            fill: ((attr >> 8) & 1023) as f32 / 1023.0,
            velocity: vel,
            material: attr & 255,
            compaction: f32::from_bits(x[3]),
            damage: a[3],
            overburden: a[0] + a[1] + a[2],
            reserved: 0,
        }
    }

    /// Reads every particle back (GPU-resident followed by host-parked sleeping
    /// tiles in deterministic tile order).
    pub fn read_particles(&self) -> SnowResult<Vec<SnowParticle>> {
        let n = self.particles as usize;
        let total = n + self.parked_particles as usize;
        if total == 0 {
            return Ok(Vec::new());
        }
        let mut out = Vec::with_capacity(total);
        if n > 0 {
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
            for ((x, a), (b, v)) in place.iter().zip(&a).zip(b.iter().zip(&motion)) {
                if b[3].to_bits() == u32::MAX {
                    continue;
                }
                out.push(self.unpack_particle(x, a, b, [v[0], v[1], v[2]]));
            }
        }
        if !self.parked.is_empty() {
            let mut keys: Vec<[u32; 3]> = self.parked.keys().copied().collect();
            keys.sort_unstable();
            for key in keys {
                for pk in &self.parked[&key].particles {
                    out.push(self.unpack_particle(&pk.place, &pk.strain_a, &pk.strain_b, [0.0; 3]));
                }
            }
        }
        Ok(out)
    }

    /// Reads only particles whose world position lies inside `[min, max]`,
    /// inspecting only overlapping host-parked macro-tiles plus GPU-resident
    /// particles.
    pub fn read_particles_in_bounds(
        &self,
        min: [f32; 3],
        max: [f32; 3],
    ) -> SnowResult<Vec<SnowParticle>> {
        let lo = Vec3::from(min);
        let hi = Vec3::from(max);
        let inside = |pos: [f32; 3]| {
            pos[0] >= lo.x
                && pos[0] <= hi.x
                && pos[1] >= lo.y
                && pos[1] <= hi.y
                && pos[2] >= lo.z
                && pos[2] <= hi.z
        };
        let mut out = Vec::new();
        let n = self.particles as usize;
        if n > 0 {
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
            for ((x, a), (b, v)) in place.iter().zip(&a).zip(b.iter().zip(&motion)) {
                let sp = self.unpack_particle(x, a, b, [v[0], v[1], v[2]]);
                if inside(sp.position) {
                    out.push(sp);
                }
            }
        }
        if !self.parked.is_empty()
            && let Some((tlo, thi)) = self.world_aabb_to_tile_range(
                lo - Vec3::splat(self.config.cell),
                hi + Vec3::splat(self.config.cell),
            )
        {
            for z in tlo[2]..=thi[2] {
                for y in tlo[1]..=thi[1] {
                    for x in tlo[0]..=thi[0] {
                        if let Some(tile) = self.parked.get(&[x, y, z]) {
                            for pk in &tile.particles {
                                let sp = self.unpack_particle(
                                    &pk.place,
                                    &pk.strain_a,
                                    &pk.strain_b,
                                    [0.0; 3],
                                );
                                if inside(sp.position) {
                                    out.push(sp);
                                }
                            }
                        }
                    }
                }
            }
        }
        Ok(out)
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
            (22, TileWake, W),
        ],
        false,
    );
    let mut slots = vec![f, keys, found, counters, stir, (16, Busy, W), (22, TileWake, W)];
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
        "mesh.mark_full",
        "mark_full",
        &[full_pages, bins, bricks, (9, FullKeys, R)],
    );
    mesh_pass(
        "mesh.mark_interior",
        "mark_interior",
        &[f, bricks, (9, FullKeys, R)],
    );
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
            field,
            (18, RoughField, W),
            totals,
        ],
    );
    mesh_pass(
        "mesh.close",
        "close_field",
        &[f, bricks, brick_keys, field, totals, (18, RoughField, W)],
    );
    mesh_pass(
        "mesh.open",
        "open_field",
        &[f, bricks, brick_keys, field, totals, (18, RoughField, W)],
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
        "full.count_halo",
        &full,
        "count_halo",
        &[f, keys, counters, stir],
        false,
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
