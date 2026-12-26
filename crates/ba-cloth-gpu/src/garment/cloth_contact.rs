//! Cloth against cloth, within and between garments.
//!
//! A search every few substeps lists the pairs of features that could come near
//! before the next one. Every substep turns the pairs that touch into contacts
//! and solves them together, normal push and friction at once. Then `guard.rs`
//! makes sure that nothing has passed through anything.
//!
//! A dispatch costs its barrier even when it has nothing to do. So a frame only
//! records what the last ones needed, and runs again with more when that was
//! not enough.
use super::assembly::{Assembly, join};
use super::body::Fence;
use super::bvh::{self, Bvh, Motion};
use super::gpu::ComputePass;
use super::gpu::{self, Access};
use super::guard::Guard;
use super::sim::{self, Core, STATUS_WORDS, Stage, Tick, V};
use super::{Config, Frame};
use crate::{Face, Result};
use bytemuck::{Pod, Zeroable};
use glam::{Vec2, Vec3};
use std::collections::HashMap;
use std::sync::Arc;
use wgpu::{Buffer, BufferUsages as Usage, ComputePipeline};

/// Solver steps per substep. They start from the pushes of the last substep.
const STEPS: usize = 4;
/// Neighbours in the cloth touch at this share of their distance at rest, so
/// that shear alone brings none of them into contact.
const NEAR: f32 = 0.75;
const TOP: u32 = 1 << 31;
/// Frames that have to go well with less before less is recorded.
pub(crate) const PATIENCE: u32 = 12;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Tune {
    slack: f32,
    every: u32,
    recovery: f32,
    first: u32,
    /// 1 while cloth starts inside cloth, 2 when it may also get there.
    tangled: u32,
    edges: u32,
    reach: f32,
    heaviest: f32,
    mean: [f32; 3],
    grid: f32,
    mode: u32,
    leaves: u32,
    most: f32,
    shorter: u32,
    /// Capacities: pairs, contacts, cuts, meets.
    room: [u32; 4],
    /// Hash table slot counts of `kept[0]` and `kept[1]` (powers of two).
    places: [u32; 2],
    /// 1 when `aim` decays `slack` at the start of the frame.
    decay: u32,
    pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Sides {
    ids: Face,
    /// Bits of the vertices that no triangle before lists.
    corners: u32,
    /// Edge ids, `TOP` set where another triangle lists the edge.
    edges: Face,
    part: u32,
}

/// Contacts by feature, kept over a search. `places` is a hash table into them.
struct Kept {
    list: Buffer,
    places: Buffer,
    capacity: u32,
    slots: u32,
}

/// Buffers that grow with the number of contacts.
struct Lists {
    pairs: Buffer,
    pushes: Buffer,
    near: Buffer,
    contacts: Buffer,
    cuts: Buffer,
    room: Buffer,
    /// Pairs, contacts, cuts, pairs of faces.
    sizes: [u32; 4],
}

struct Kernels {
    aim: ComputePipeline,
    check_stray: ComputePipeline,
    check_late_stray: ComputePipeline,
    keep: ComputePipeline,
    find: ComputePipeline,
    compare: ComputePipeline,
    compare_late: ComputePipeline,
    touch: ComputePipeline,
    settle: ComputePipeline,
    solve: ComputePipeline,
    apply: ComputePipeline,
    apply_last: ComputePipeline,
    plan: ComputePipeline,
    plan_search: ComputePipeline,
    plan_stray: ComputePipeline,
    plan_late: ComputePipeline,
    plan_compare: ComputePipeline,
    tangle: [ComputePipeline; 5],
}

/// Places in the buffer of dispatch sizes, as numbered in `cloth_contact_plan.wgsl`.
pub(crate) mod size {
    pub const PAIRS: u64 = 0;
    pub const CONTACTS: u64 = 16;
    pub const CUTS: u64 = 32;
    pub const MOVED: u64 = 48;
    pub const AGAIN: u64 = 64;
    pub const FIRST: u64 = 80;
    pub const NEAR: u64 = 96;
    pub const MEETS: u64 = 112;
    pub const APPLY: u64 = 128;
    pub const SETTLE: u64 = 144;
    pub const FENCE: u64 = 160;
    pub const FIND: u64 = 176;
    pub const TREE: u64 = 192;
    pub const AIM: u64 = 256;
    pub const KEEP: u64 = 272;
}

/// Records dispatches of kernels that share the bindings of a frame.
pub(crate) struct Record<'a, 'p> {
    pub pass: &'a mut ComputePass<'p>,
    pub vertices: usize,
    pub sizes: &'a Buffer,
    pub bind: &'a wgpu::BindGroup,
    pub plan: &'a wgpu::BindGroup,
}

impl Record<'_, '_> {
    /// As many as an earlier plan has counted.
    pub fn sized(&mut self, kernel: &ComputePipeline, at: u64) {
        self.pass.set_pipeline(kernel);
        self.pass.dispatch_workgroups_indirect(self.sizes, at);
    }

    pub fn vertices(&mut self, kernel: &ComputePipeline) {
        self.pass.set_pipeline(kernel);
        let groups = self.vertices.div_ceil(256) as u32;
        self.pass.dispatch_workgroups(groups, 1, 1);
    }

    /// For kernels that number their items with `item`.
    pub fn items(&mut self, kernel: &ComputePipeline, count: usize) {
        self.pass.set_pipeline(kernel);
        let groups = count.div_ceil(64) as u32;
        let rows = groups.div_ceil(65535).max(1);
        self.pass.dispatch_workgroups(groups.min(65535), rows, 1);
    }

    /// Keeps the cloth out of bodies, everywhere or where a plan says so.
    pub fn fence(&mut self, fence: Option<&Fence>, at: Option<u64>) {
        let Some(fence) = fence else { return };
        fence.set(self.pass);
        match at {
            None => {
                let groups = self.vertices.div_ceil(64) as u32;
                self.pass.dispatch_workgroups(groups, 1, 1);
            }
            Some(at) => self.pass.dispatch_workgroups_indirect(self.sizes, at),
        }
        fence.run_heavy(self.pass);
        self.pass.set_bind_group(1, self.bind, &[]);
    }

    pub fn plan(&mut self, kernel: &ComputePipeline) {
        self.pass.set_bind_group(1, self.plan, &[]);
        self.pass.set_pipeline(kernel);
        self.pass.dispatch_workgroups(1, 1, 1);
        self.pass.set_bind_group(1, self.bind, &[]);
    }

    /// Expands `pairs` in-substep if any vertex moved outside its searched ball
    /// (0 workgroups otherwise; preserves exact momentum and avoids retries).
    pub fn expand_late(&mut self, late: &LateSearch<'_>, at: u64) {
        self.sized(late.check, at);
        self.plan(late.plan);
        late.tree.encode_indirect(self.pass, self.sizes, size::TREE);
        self.pass.set_bind_group(1, self.bind, &[]);
        self.sized(late.find, size::FIND);
        self.plan(late.plan_compare);
        self.sized(late.compare, size::MEETS);
    }
}

pub(crate) struct LateSearch<'a> {
    pub check: &'a ComputePipeline,
    pub plan: &'a ComputePipeline,
    pub find: &'a ComputePipeline,
    pub plan_compare: &'a ComputePipeline,
    pub compare: &'a ComputePipeline,
    pub tree: &'a Bvh,
}

pub(crate) struct ClothContact {
    tune: Tune,
    /// Way of cloth against itself that a search should cover, m.
    path: f32,
    /// Mean velocity in the last two frames, and mean speed against it, m/s.
    drift: [Vec3; 2],
    spread: f32,
    dt: f32,
    /// Most substeps between searches, and frames since many vertices strayed.
    patience: u32,
    steady: u32,
    vertices: usize,
    /// Frames without pairs and without contacts.
    alone: [u32; 2],
    /// Look for crossings at the start of the frame.
    look: bool,
    uniform: Buffer,
    layout: wgpu::BindGroupLayout,
    plan_layout: wgpu::BindGroupLayout,
    /// Faces, edges, traits, rest neighbours, vertex state and counters, by binding.
    fixed: Vec<Buffer>,
    /// Disabled part-collision pairs and per-triangle layers.
    part_meta: Buffer,
    /// Start-of-frame checkpoints restored on retry so truncated runs leave nothing behind.
    slack_saved: Buffer,
    searched_saved: Buffer,
    /// True once `slack_saved` already reflects this frame's 0.8 decay.
    saved_decayed: bool,
    counts: Buffer,
    sizes: Buffer,
    lists: Lists,
    /// As of the start of the frame, and of the last search within it.
    kept: [Kept; 2],
    tree: Bvh,
    kernels: Kernels,
    guard: Guard,
    fence: Option<Arc<Fence>>,
    /// With `kept` in the same order.
    binds: [wgpu::BindGroup; 2],
    plan: wgpu::BindGroup,
}

impl Lists {
    fn alloc(core: &Core, label: &str, count: u32, words: usize) -> Result<Buffer> {
        gpu::storage::<u32>(
            &core.ctx,
            label,
            count.max(1) as usize * words,
            Usage::empty(),
        )
    }

    fn near_len(pairs: u32, meets: u32) -> u32 {
        pairs.max(meets.saturating_mul(2))
    }

    fn new(core: &Core, sizes: [u32; 4]) -> Result<Self> {
        let ctx = &core.ctx;
        let [pairs, contacts, cuts, meets] = sizes;
        let room = ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("cloth contact room"),
            size: 16,
            usage: Usage::UNIFORM | Usage::COPY_DST,
            mapped_at_creation: false,
        });
        ctx.queue
            .write_buffer(&room, 0, bytemuck::cast_slice(&sizes));
        Ok(Self {
            pairs: Self::alloc(core, "cloth pairs", pairs, 8)?,
            pushes: Self::alloc(core, "cloth pushes", pairs, 4)?,
            near: Self::alloc(core, "cloth near pairs", Self::near_len(pairs, meets), 1)?,
            contacts: Self::alloc(core, "cloth contacts", contacts, 16)?,
            // Second half `[cuts..2*cuts)` holds per-substep tangle crossing links.
            cuts: Self::alloc(core, "cloth cuts", cuts, 16)?,
            room,
            sizes,
        })
    }

    /// Reallocates only the buffers whose capacity actually grew.
    fn grow(&mut self, core: &Core, next: [u32; 4]) -> Result<()> {
        let [old_pairs, old_contacts, old_cuts, old_meets] = self.sizes;
        let [pairs, contacts, cuts, meets] = next;
        if pairs > old_pairs {
            self.pairs = Self::alloc(core, "cloth pairs", pairs, 8)?;
            self.pushes = Self::alloc(core, "cloth pushes", pairs, 4)?;
        }
        let new_near = Self::near_len(pairs, meets);
        if new_near > Self::near_len(old_pairs, old_meets) {
            self.near = Self::alloc(core, "cloth near pairs", new_near, 1)?;
        }
        if contacts > old_contacts {
            self.contacts = Self::alloc(core, "cloth contacts", contacts, 16)?;
        }
        if cuts > old_cuts {
            self.cuts = Self::alloc(core, "cloth cuts", cuts, 16)?;
        }
        core.ctx
            .queue
            .write_buffer(&self.room, 0, bytemuck::cast_slice(&next));
        self.sizes = next;
        Ok(())
    }
}

impl Kept {
    /// Slots of the hash table, at most half of them in use.
    fn places(contacts: u32) -> u32 {
        contacts.saturating_mul(2).next_power_of_two().max(64)
    }

    fn new(core: &Core, contacts: u32) -> Result<Self> {
        let slots = Self::places(contacts);
        let list = contacts.max(1) as usize * 8;
        Ok(Self {
            list: gpu::storage::<u32>(&core.ctx, "cloth kept", list, Usage::empty())?,
            places: gpu::storage::<u32>(&core.ctx, "cloth places", slots as usize, Usage::empty())?,
            capacity: contacts,
            slots,
        })
    }
}

impl ClothContact {
    pub fn new(core: &Core, config: &Config, cloth: &Assembly) -> Result<Self> {
        let ctx = &core.ctx;
        let n = core.vertices;
        let (faces, edges) = sides(&cloth.triangles, &cloth.triangle_part);
        let traits = traits(config, cloth);
        let part_meta = gpu::upload(ctx, "cloth part meta", &build_part_meta(config, cloth))?;
        let reach = traits.iter().fold(0f32, |r, t| r.max(t[0]));
        let near = neighbours(cloth, &faces, &edges, 1.6 * 2. * reach);
        let mut lengths: Vec<f32> = cloth
            .corners
            .iter()
            .flat_map(|c| [0, 1, 2].map(|k| c[k].distance(c[(k + 1) % 3])))
            .collect();
        let middle = lengths.len() / 2;
        let length = *lengths.select_nth_unstable_by(middle, f32::total_cmp).1;
        let state =
            |label, words: usize| gpu::storage::<u32>(ctx, label, n * words, Usage::empty());
        let fixed = vec![
            gpu::upload(ctx, "cloth faces", &faces)?,
            gpu::upload(ctx, "cloth features", &features(cloth, &faces, &edges))?,
            gpu::upload(ctx, "cloth traits", &traits)?,
            gpu::upload(ctx, "cloth neighbours", &near)?,
            state("cloth slack", 2)?,
            state("cloth moved", 4)?,
            state("cloth lifted", 4)?,
            state("cloth searched", 8)?,
            state("cloth sums", 8)?,
            state("cloth zones", 36)?,
        ];
        let slack_saved = state("cloth slack saved", 2)?;
        let searched_saved = state("cloth searched saved", 8)?;
        let layout = {
            use Access::{Read, Uniform, Write};
            let mut access = vec![Uniform];
            access.extend([Read; 4]);
            access.extend([Write; 10]);
            access.extend([Read, Write, Write, Write, Write, Write, Read]);
            gpu::layout(ctx, "cloth contact", &access, false)
        };
        let plan_layout = gpu::layout(
            ctx,
            "cloth contact plan",
            &[
                Access::Uniform,
                Access::Write,
                Access::Write,
                Access::Uniform,
            ],
            false,
        );
        let shared = [
            bvh::WGSL,
            include_str!("geometry.wgsl"),
            include_str!("pairs.wgsl"),
        ]
        .concat();
        let source = [&shared, include_str!("cloth_contact.wgsl")].concat();
        let module = gpu::shader(ctx, "cloth contact", &source);
        let plan = include_str!("cloth_contact_plan.wgsl");
        let plan = gpu::shader(ctx, "cloth contact plan", plan);
        let kernel = |entry| gpu::kernel(ctx, &module, entry, &core.layout, Some(&layout));
        let planner =
            |entry: &str| gpu::kernel(ctx, &plan, entry, &core.layout, Some(&plan_layout));
        let source = [&shared, include_str!("tangle.wgsl")].concat();
        let tangle = gpu::shader(ctx, "cloth tangle", &source);
        let untangle = |entry| gpu::kernel(ctx, &tangle, entry, &core.layout, Some(&layout));
        let kernels = Kernels {
            aim: kernel("aim"),
            check_stray: kernel("check_stray"),
            check_late_stray: kernel("check_late_stray"),
            keep: kernel("keep"),
            find: kernel("find"),
            compare: kernel("compare"),
            compare_late: kernel("compare_late"),
            touch: kernel("touch"),
            settle: kernel("settle"),
            solve: kernel("solve"),
            apply: kernel("apply"),
            apply_last: kernel("apply_last"),
            plan: planner("plan"),
            plan_search: planner("plan_search"),
            plan_stray: planner("plan_stray"),
            plan_late: planner("plan_late"),
            plan_compare: planner("plan_compare"),
            tangle: [
                untangle("release"),
                untangle("cross_faces"),
                planner("plan_pull"),
                untangle("pull"),
                untangle("come_out"),
            ],
        };
        let guard = Guard::new(core, &shared, &layout, planner);
        let rest = &cloth.positions;
        let motion = Motion::Own(&fixed[7]);
        let tree = Bvh::new(core, "cloth boxes", &cloth.triangles, rest, motion, 0.)?;
        let count = cloth.triangles.len() as u32;
        let lists = Lists::new(core, [4 * count, count, 1024, 8 * count])?;
        let kept = [Kept::new(core, count)?, Kept::new(core, count)?];
        let uniform = ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("cloth contact settings"),
            size: size_of::<Tune>() as u64,
            usage: Usage::UNIFORM | Usage::COPY_DST,
            mapped_at_creation: false,
        });
        let counts = gpu::storage::<u32>(ctx, "cloth contact counts", 32, Usage::empty())?;
        let sizes = gpu::storage::<u32>(ctx, "cloth contact sizes", 80, Usage::INDIRECT)?;
        let bind = |kept| {
            bind(
                core, &layout, &uniform, &fixed, &counts, &lists, &tree, kept, &part_meta,
            )
        };
        let binds = [bind(&kept[0]), bind(&kept[1])];
        let plan = [&uniform, &counts, &sizes, &lists.room];
        let plan = gpu::bind(ctx, &plan_layout, &plan);
        Ok(Self {
            tune: Tune {
                slack: reach,
                every: 8,
                // A thickness of the thickest cloth in 4 ms.
                recovery: 2. * reach / 0.004,
                first: 1,
                tangled: 0,
                edges: edges.len() as u32,
                reach,
                heaviest: *cloth
                    .inverse_mass
                    .iter()
                    .min_by(|a, b| a.total_cmp(b))
                    .unwrap(),
                mean: [0.; 3],
                grid: spacing(
                    cloth
                        .positions
                        .iter()
                        .flatten()
                        .fold(0., |m, p| p.abs().max(m)),
                ),
                mode: 2,
                leaves: tree.leaves(),
                most: 0.5 * length,
                shorter: 0,
                room: lists.sizes,
                places: [kept[0].slots, kept[1].slots],
                decay: 1,
                pad: 0,
            },
            path: length,
            drift: [Vec3::ZERO; 2],
            spread: 0.,
            dt: 0.,
            patience: 8,
            steady: PATIENCE,
            vertices: n,
            alone: [0; 2],
            look: true,
            uniform,
            layout,
            plan_layout,
            fixed,
            part_meta,
            slack_saved,
            searched_saved,
            saved_decayed: false,
            counts,
            sizes,
            lists,
            kept,
            tree,
            kernels,
            guard,
            fence: None,
            binds,
            plan,
        })
    }

    /// Way of every vertex in this substep, as speed and as repair.
    pub fn way(&self) -> [Buffer; 2] {
        [self.fixed[5].clone(), self.fixed[6].clone()]
    }

    /// Counter buffer (read by `body::Fence` to check `SETTLED`).
    pub fn counts_buffer(&self) -> Buffer {
        self.counts.clone()
    }

    /// Bodies that the cloth may not be pushed into.
    pub fn keep_out(&mut self, fence: Arc<Fence>) {
        self.fence = Some(fence);
    }

    fn record<'a, 'p>(
        &'a self,
        core: &Core,
        pass: &'a mut ComputePass<'p>,
        kept: usize,
    ) -> Record<'a, 'p> {
        let bind = &self.binds[kept];
        pass.set_bind_group(1, bind, &[]);
        Record {
            pass,
            vertices: core.vertices,
            sizes: &self.sizes,
            bind,
            plan: &self.plan,
        }
    }

    /// Substeps in which cloth moves no further against itself than `path`.
    fn covered(&self) -> u32 {
        ((self.path / (self.spread * self.dt).max(1e-9)) as u32).max(1)
    }

    fn tune(&mut self, core: &Core) {
        self.tune.room = self.lists.sizes;
        self.tune.places = [self.kept[0].slots, self.kept[1].slots];
        let queue = &core.ctx.queue;
        queue.write_buffer(&self.uniform, 0, bytemuck::bytes_of(&self.tune));
    }

    #[cfg(test)]
    pub(crate) fn set_list_sizes(&mut self, core: &Core, sizes: [u32; 4]) -> Result<()> {
        self.lists = Lists::new(core, sizes)?;
        self.kept = [Kept::new(core, sizes[1])?, Kept::new(core, sizes[1])?];
        self.rebind(core);
        self.tune(core);
        Ok(())
    }

    #[cfg(test)]
    pub(crate) fn list_sizes(&self) -> [u32; 4] {
        self.lists.sizes
    }

    fn rebind(&mut self, core: &Core) {
        self.binds = [0, 1].map(|k| {
            bind(
                core,
                &self.layout,
                &self.uniform,
                &self.fixed,
                &self.counts,
                &self.lists,
                &self.tree,
                &self.kept[k],
                &self.part_meta,
            )
        });
        let plan = [&self.uniform, &self.counts, &self.sizes, &self.lists.room];
        self.plan = gpu::bind(&core.ctx, &self.plan_layout, &plan);
    }
}

#[allow(clippy::too_many_arguments)]
fn bind(
    core: &Core,
    layout: &wgpu::BindGroupLayout,
    uniform: &Buffer,
    fixed: &[Buffer],
    counts: &Buffer,
    lists: &Lists,
    tree: &Bvh,
    kept: &Kept,
    part_meta: &Buffer,
) -> wgpu::BindGroup {
    let mut buffers = vec![uniform];
    let (state, zones) = fixed.split_at(fixed.len() - 1);
    buffers.extend(state);
    buffers.extend([
        counts,
        &lists.pairs,
        &lists.pushes,
        &lists.contacts,
        &lists.cuts,
        &tree.nodes,
        &kept.list,
        &kept.places,
    ]);
    buffers.extend(zones);
    buffers.push(&lists.near);
    buffers.push(&core.pushed);
    buffers.push(part_meta);
    gpu::bind(&core.ctx, layout, &buffers)
}

/// Distance of the numbers just below the next power of two, for coordinates
/// that may still grow by a metre.
fn spacing(widest: f32) -> f32 {
    (((widest + 1.).log2().floor() as i32 + 1 - 24) as f32).exp2()
}

/// Mean velocity at the start of the frame and mean speed against it, m/s.
fn speeds(status: &[u32]) -> [f32; 4] {
    [0, 1, 2, 3].map(|at| status[sim::STATUS_MEAN + at] as i32 as f32 * (-22f32).exp2())
}

impl Stage for ClothContact {
    fn begin_frame(&mut self, core: &Core, _: &Frame, dt: f32, _: f32) -> Result<()> {
        self.tune.first = 1;
        self.tune.decay = 1;
        self.saved_decayed = false;
        self.tune.shorter = 0;
        let [now, before] = self.drift;
        self.tune.mean = ((2. * now - before) * dt).to_array();
        self.dt = dt;
        self.tune.every = self.covered().min(self.patience);
        if self.tune.tangled != 0 {
            self.tune.every = 1;
        }
        if self.tune.tangled != 0 || self.fence.is_some() {
            self.guard.ensure_cuts();
        }
        self.tune.mode = match self.alone {
            [pairs, _] if pairs >= PATIENCE => 0,
            [_, contacts] if contacts >= PATIENCE => 1,
            _ => 2,
        };
        if self.kept[0].capacity < self.kept[1].capacity {
            self.kept[0] = Kept::new(core, self.lists.sizes[1])?;
            self.rebind(core);
        }
        let mut encoder = core.ctx.device.create_command_encoder(&Default::default());
        encoder.copy_buffer_to_buffer(
            &self.fixed[4],
            0,
            &self.slack_saved,
            0,
            self.slack_saved.size(),
        );
        encoder.copy_buffer_to_buffer(
            &self.fixed[7],
            0,
            &self.searched_saved,
            0,
            self.searched_saved.size(),
        );
        core.ctx.queue.submit([encoder.finish()]);
        self.tune(core);
        Ok(())
    }

    fn encode(&self, core: &Core, pass: &mut ComputePass<'_>, tick: Tick) {
        let k = &self.kernels;
        let start = usize::from(tick.index > 0);
        let search = tick.index.is_multiple_of(self.tune.every);
        let vertices = core.vertices;
        let edges = self.tune.edges as usize;
        if search {
            // The boxes take the paths that `aim` writes.
            let places = self.kept[start].slots as usize;
            let mut to = self.record(core, pass, start);
            to.items(&k.aim, vertices.max(places));
            to.plan(&k.plan_search);
            self.tree.encode_indirect(pass, &self.sizes, size::TREE);
        } else {
            // In-substep recovery: re-search indirectly only if a vertex strayed
            // outside its searched path (0 workgroups otherwise).
            let mut to = self.record(core, pass, start);
            to.vertices(&k.check_stray);
            to.plan(&k.plan_stray);
            to.sized(&k.aim, size::AIM);
            self.tree.encode_indirect(pass, &self.sizes, size::TREE);
        }
        let mut to = self.record(core, pass, start);
        if search {
            if tick.index > 0 || self.tune.first == 1 {
                to.sized(&k.keep, size::KEEP);
            }
            if self.tune.tangled != 0 || self.look && tick.index == 0 {
                let [release, cross, count, pull, come_out] = &k.tangle;
                to.items(release, vertices);
                to.items(cross, edges);
                to.plan(count);
                if self.tune.tangled != 0 {
                    to.sized(pull, size::CUTS);
                    to.items(come_out, vertices);
                }
            }
            to.sized(&k.find, size::FIND);
            to.plan(&k.plan_compare);
            to.sized(&k.compare, size::MEETS);
            if self.tune.mode > 0 {
                to.plan(&k.plan);
            }
        } else {
            to.sized(&k.keep, size::KEEP);
            to.sized(&k.find, size::FIND);
            to.plan(&k.plan_compare);
            to.sized(&k.compare, size::MEETS);
            if self.tune.mode > 0 {
                to.plan(&k.plan);
            }
        }
        if self.tune.mode > 0 {
            to.sized(&k.touch, size::PAIRS);
        }
        if self.tune.mode < 2 {
            self.guard.watch(&mut to);
            if let Some(fence) = &self.fence {
                fence.release(core, pass);
            }
            return;
        }
        to.plan(&k.plan);
        to.sized(&k.settle, size::SETTLE);
        for step in 1..=STEPS {
            to.sized(&k.solve, size::CONTACTS);
            if step < STEPS {
                to.sized(&k.apply, size::APPLY);
            } else {
                to.sized(&k.apply_last, size::SETTLE);
            }
        }
        let fence = self.fence.as_deref();
        to.fence(fence, Some(size::FENCE));
        let late = LateSearch {
            check: &k.check_late_stray,
            plan: &k.plan_late,
            find: &k.find,
            plan_compare: &k.plan_compare,
            compare: &k.compare_late,
            tree: &self.tree,
        };
        to.expand_late(&late, size::FENCE);
        self.guard.encode(&mut to, &k.plan, fence, &late);
        if let Some(fence) = fence {
            fence.release(core, pass);
        }
    }

    fn done(&mut self, status: &[u32]) {
        self.guard.settle(
            status[sim::STATUS_ALL_CUTS] > 0,
            status[sim::STATUS_ROUNDS] as usize,
        );
        let used = [
            status[sim::STATUS_NEED_PAIRS],
            status[sim::STATUS_NEED_CONTACTS],
        ];
        for (alone, used) in self.alone.iter_mut().zip(used) {
            *alone = if used == 0 { *alone + 1 } else { 0 };
        }
        let [x, y, z, spread] = speeds(status);
        self.drift = [Vec3::new(x, y, z), self.drift[0]];
        self.spread = spread;
        self.tune.grid = spacing(status[sim::STATUS_WIDEST] as f32);
        let many = |count: u32| count as usize * 64 > self.vertices;
        if many(status[sim::STATUS_STRAY]) || many(status[sim::STATUS_WILD]) {
            self.steady = 0;
            self.patience = (self.tune.every / 2).max(1);
        } else {
            self.steady += 1;
            if self.steady >= PATIENCE && (status[sim::STATUS_CLOSE] as usize) * 256 < self.vertices
            {
                self.patience += self.patience / 4 + 1;
            }
        }
        // If the last substep began without crossings, the guard was in force.
        self.tune.tangled = u32::from(self.tune.tangled == 2 || status[sim::STATUS_TANGLES] > 0);
        // Bodies have the last word and may push cloth through cloth.
        self.look = self.fence.is_some();
    }

    fn grow(&mut self, core: &Core, status: &[u32]) -> Result<bool> {
        debug_assert_eq!(status.len(), STATUS_WORDS);
        self.tune.first = 0;
        let needed = [
            status[sim::STATUS_NEED_PAIRS],
            status[sim::STATUS_NEED_CONTACTS],
            status[sim::STATUS_NEED_CUTS],
            status[sim::STATUS_NEED_MEETS],
        ];
        let mut next = self.lists.sizes;
        for (size, need) in next.iter_mut().zip(needed) {
            if need > *size {
                *size = size.saturating_mul(2).max(need);
            }
        }
        let whole = next == self.lists.sizes;
        let body_overflow =
            status[sim::STATUS_BODY_LINKS] > 0 || status[sim::STATUS_BODY_TOUCHES] > 0;
        let overflow = !whole || body_overflow;
        let mut grew = !whole;
        if !whole {
            if next[1] != self.lists.sizes[1] {
                self.kept[1] = Kept::new(core, next[1])?;
            }
            self.lists.grow(core, next)?;
            self.rebind(core);
        }
        // Stray and over-pushed vertices are recovered in-substep and never
        // trigger a whole-frame retry.
        if !body_overflow && status[sim::STATUS_MORE] > 0 {
            self.tune.mode = 2;
            self.alone = [0; 2];
            grew = true;
        }
        if !body_overflow && self.tune.tangled == 0 && status[sim::STATUS_TANGLES] > 0 {
            self.tune.tangled = 1;
            self.tune.every = 1;
            self.guard.ensure_cuts();
            grew = true;
        }
        // A run that lost pairs says nothing about crossings.
        if !overflow && status[sim::STATUS_CROSSING] > 0 {
            // Held cloth can leave no room at all for what is between. That then
            // passes through, and comes out again as soon as it can.
            if !self.guard.insist() {
                self.tune.tangled = 2;
                self.tune.every = 1;
            }
            grew = true;
        }
        let mut encoder = core.ctx.device.create_command_encoder(&Default::default());
        encoder.copy_buffer_to_buffer(
            &self.searched_saved,
            0,
            &self.fixed[7],
            0,
            self.searched_saved.size(),
        );
        encoder.copy_buffer_to_buffer(
            &self.slack_saved,
            0,
            &self.fixed[4],
            0,
            self.slack_saved.size(),
        );
        self.tune.decay = u32::from(!self.saved_decayed);
        encoder.clear_buffer(&self.counts, 0, None);
        encoder.clear_buffer(&self.sizes, 0, None);
        core.ctx.queue.submit([encoder.finish()]);
        self.tune(core);
        Ok(grew)
    }

    fn rollback(&mut self, core: &Core) {
        let mut encoder = core.ctx.device.create_command_encoder(&Default::default());
        encoder.copy_buffer_to_buffer(
            &self.searched_saved,
            0,
            &self.fixed[7],
            0,
            self.searched_saved.size(),
        );
        encoder.copy_buffer_to_buffer(
            &self.slack_saved,
            0,
            &self.fixed[4],
            0,
            self.slack_saved.size(),
        );
        encoder.clear_buffer(&self.counts, 0, None);
        encoder.clear_buffer(&self.sizes, 0, None);
        core.ctx.queue.submit([encoder.finish()]);
        self.tune.first = 1;
        self.tune.decay = 1;
        self.tune(core);
    }
}

fn build_part_meta(config: &Config, cloth: &Assembly) -> Vec<u32> {
    let mut disabled: Vec<[u32; 2]> = config
        .disabled_collisions
        .iter()
        .map(|&[a, b]| [a.min(b), a.max(b)])
        .collect();
    disabled.sort_unstable();
    disabled.dedup();
    let mut out = Vec::with_capacity(1 + 2 * disabled.len() + cloth.triangle_layer.len());
    out.push(disabled.len() as u32);
    for [a, b] in disabled {
        out.push(a);
        out.push(b);
    }
    out.extend_from_slice(&cloth.triangle_layer);
    out
}

/// Every triangle with its edges, and every edge once.
fn sides(triangles: &[Face], parts: &[u32]) -> (Vec<Sides>, Vec<[u32; 2]>) {
    let mut edges = vec![];
    let mut listed = std::collections::HashSet::with_capacity(triangles.len());
    let mut known: HashMap<[u32; 2], u32> = HashMap::with_capacity(2 * triangles.len());
    let faces = triangles.iter().enumerate().map(|(t, &ids)| {
        let own = [0, 1, 2].map(|k| {
            let (a, b) = (ids[k], ids[(k + 1) % 3]);
            let key = [a.min(b), a.max(b)];
            match known.get(&key) {
                Some(&e) => e | TOP,
                None => {
                    let e = edges.len() as u32;
                    known.insert(key, e);
                    edges.push(key);
                    e
                }
            }
        });
        Sides {
            ids,
            corners: (0..3).map(|k| u32::from(listed.insert(ids[k])) << k).sum(),
            edges: own,
            part: parts.get(t).copied().unwrap_or(0),
        }
    });
    (faces.collect(), edges)
}

/// Half thickness and friction of every vertex, mean of the fabrics around it
/// by area. The last word is alike for vertices that a seam or zero-length tie
/// joins: they have to meet.
fn traits(config: &Config, cloth: &Assembly) -> Vec<V> {
    let n = cloth.positions.len();
    let mut tied = Vec::new();
    for ([a, b0, b1], t, rest, _) in super::attach::resolved_ties(config, cloth) {
        if rest == 0. {
            tied.push([a, b0]);
            if t > 0. && b1 != b0 {
                tied.push([a, b1]);
            }
        }
    }
    let (kin, _) = join(n, cloth.seams.iter().map(|s| s.ids).chain(tied));
    let mut out = vec![[0f32; 4]; n];
    for ((face, c), &m) in cloth
        .triangles
        .iter()
        .zip(&cloth.corners)
        .zip(&cloth.triangle_material)
    {
        let area = (c[1] - c[0]).perp_dot(c[2] - c[0]).abs();
        let m = &cloth.materials[m as usize];
        for &i in face {
            let t = &mut out[i as usize];
            t[0] += area * 0.5 * m.thickness;
            t[1] += area * m.friction[0];
            t[2] += area * m.friction[1];
            t[3] += area;
        }
    }
    for (t, kin) in out.iter_mut().zip(kin) {
        let area = t[3];
        *t = [t[0] / area, t[1] / area, t[2] / area, f32::from_bits(kin)];
    }
    out
}

/// Vertices: id, layer, a triangle there, place of the garment in the order of
/// wear. Then edges: ends and triangles.
fn features(cloth: &Assembly, faces: &[Sides], edges: &[[u32; 2]]) -> Vec<[u32; 4]> {
    let n = cloth.positions.len();
    // Order by `(layer, garment)` so panel-level layers within one garment
    // (such as a collar over its own shirt) order cleanly too.
    let mut keys: Vec<(u32, usize)> = Vec::new();
    for (g, range) in cloth.ranges.iter().enumerate() {
        for i in range.clone() {
            keys.push((cloth.layers[i], g));
        }
    }
    keys.sort_unstable();
    keys.dedup();
    let ends = (0..n as u32).map(|i| [i, i]).chain(edges.iter().copied());
    let mut out: Vec<[u32; 4]> = ends.map(|[a, b]| [a, b, u32::MAX, u32::MAX]).collect();
    for (g, range) in cloth.ranges.iter().enumerate() {
        for i in range.clone() {
            let layer = cloth.layers[i];
            let place = keys.binary_search(&(layer, g)).unwrap() as u32;
            out[i][1] = layer;
            out[i][3] = place;
        }
    }
    for (t, face) in (0..).zip(faces) {
        for i in face.ids {
            out[i as usize][2] = t;
        }
        for e in face.edges {
            let edge = &mut out[n + (e & !TOP) as usize];
            edge[if edge[2] == u32::MAX { 2 } else { 3 }] = t;
        }
    }
    out
}

/// For every vertex the triangles, then for every edge the edges, that are
/// closer at rest than `reach`, with the distance at which they touch instead.
/// Distances are measured along the cloth, laid flat around the feature. The
/// result starts with where each list begins, and where the last one ends.
fn neighbours(cloth: &Assembly, faces: &[Sides], edges: &[[u32; 2]], reach: f32) -> Vec<u32> {
    let n = cloth.positions.len();
    // More than two triangles meet at an edge where several panels are sewn.
    let mut across: Vec<[u32; 2]> = (0..)
        .zip(faces)
        .flat_map(|(t, face)| face.edges.map(|e| [e & !TOP, t]))
        .collect();
    across.sort_unstable();
    let at_edge = |e: usize| {
        let start = across.partition_point(|a| (a[0] as usize) < e);
        across[start..]
            .iter()
            .take_while(move |a| a[0] as usize == e)
    };
    let mut around = vec![u32::MAX; n];
    for (t, face) in (0..).zip(faces) {
        for v in face.ids {
            around[v as usize] = around[v as usize].min(t);
        }
    }
    let mut first = vec![0];
    let mut near: Vec<(u32, f32)> = vec![];
    let mut laid: Vec<(u32, [Vec2; 3])> = vec![];
    let vertices = (0..n as u32).zip(around).map(|(i, t)| ([i, i], t));
    let sides = (0..edges.len()).map(|e| (edges[e], at_edge(e).next().unwrap()[1]));
    for (own, seed) in vertices.chain(sides) {
        let vertex = own[0] == own[1];
        let spot = |face: &Sides, flat: &[Vec2; 3], v: u32| {
            face.ids.iter().position(|&i| i == v).map(|k| flat[k])
        };
        laid.clear();
        laid.push((seed, cloth.corners[seed as usize]));
        let own = own.map(|v| (v, spot(&faces[seed as usize], &laid[0].1, v).unwrap()));
        let from = [own[0].1, own[1].1];
        let begin = near.len();
        let mut at = 0;
        while at < laid.len() {
            let (t, flat) = laid[at];
            at += 1;
            let face = &faces[t as usize];
            if vertex && !face.ids.contains(&own[0].0) {
                let away = [0, 1, 2]
                    .map(|k| between(from, [flat[k], flat[(k + 1) % 3]]))
                    .into_iter()
                    .fold(f32::INFINITY, f32::min);
                near.push((t, away));
            }
            for k in 0..3 {
                let side = [flat[k], flat[(k + 1) % 3]];
                let away = between(from, side);
                let e = (face.edges[k] & !TOP) as usize;
                if !vertex && !edges[e].iter().any(|v| own.iter().any(|o| o.0 == *v)) {
                    near.push((e as u32, away));
                }
                if away >= reach {
                    continue;
                }
                for &[_, t] in at_edge(e) {
                    if laid.iter().any(|l| l.0 == t) {
                        continue;
                    }
                    let next = &faces[t as usize];
                    let rest = cloth.corners[t as usize];
                    let ends =
                        [face.ids[k], face.ids[(k + 1) % 3]].map(|v| spot(next, &rest, v).unwrap());
                    laid.push((t, beside(rest, ends, side)));
                }
            }
        }
        let mut own = near.split_off(begin);
        own.sort_by(|a, b| a.0.cmp(&b.0).then(a.1.total_cmp(&b.1)));
        own.dedup_by_key(|n| n.0);
        near.extend(
            own.into_iter()
                .filter(|n| n.1 < reach)
                .map(|(id, away)| (id, NEAR * away)),
        );
        first.push(near.len() as u32);
    }
    let begin = first.len() as u32;
    let mut out: Vec<u32> = first.iter().map(|k| begin + 2 * k).collect();
    out.extend(near.iter().flat_map(|(id, away)| [*id, away.to_bits()]));
    out
}

/// `flat` turned and moved so that the points `from` in it come to lie on `to`.
fn beside(flat: [Vec2; 3], from: [Vec2; 2], to: [Vec2; 2]) -> [Vec2; 3] {
    let turn = (to[1] - to[0])
        .rotate((from[1] - from[0]) * Vec2::new(1., -1.))
        .normalize_or(Vec2::X);
    let (a, b) = (0.5 * (from[0] + from[1]), 0.5 * (to[0] + to[1]));
    flat.map(|p| b + turn.rotate(p - a))
}

/// Distance of two segments in the plane.
fn between(a: [Vec2; 2], b: [Vec2; 2]) -> f32 {
    let side = |p: [Vec2; 2], q: Vec2| (p[1] - p[0]).perp_dot(q - p[0]);
    if side(a, b[0]) * side(a, b[1]) < 0. && side(b, a[0]) * side(b, a[1]) < 0. {
        return 0.;
    }
    let to = |p: Vec2, s: [Vec2; 2]| {
        let e = s[1] - s[0];
        let l = e.length_squared();
        let t = if l > 0. {
            ((p - s[0]).dot(e) / l).clamp(0., 1.)
        } else {
            0.
        };
        p.distance(s[0] + t * e)
    };
    to(a[0], b)
        .min(to(a[1], b))
        .min(to(b[0], a))
        .min(to(b[1], a))
}
