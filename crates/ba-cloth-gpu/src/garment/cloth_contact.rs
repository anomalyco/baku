//! Cloth against cloth, within and between garments.
//!
//! A search every few substeps lists the pairs of features that could come near
//! before the next one. Every substep turns the pairs that touch into contacts
//! and solves them together, normal push and friction at once. Then `guard.rs`
//! makes sure that nothing has passed through anything.
use super::Frame;
use super::assembly::{Assembly, join};
use super::body::Fence;
use super::bvh::{self, Bvh, Motion};
use super::gpu::ComputePass;
use super::gpu::{self, Access};
use super::guard::Guard;
use super::sim::{Core, STATUS_WORDS, Stage, Tick, V};
use crate::{Face, Result};
use bytemuck::{Pod, Zeroable};
use glam::Vec2;
use std::collections::HashMap;
use std::sync::Arc;
use wgpu::{Buffer, BufferUsages as Usage, ComputePipeline};

/// Solver steps per substep. They start from the pushes of the last substep.
const STEPS: usize = 4;
/// Neighbours in the cloth touch at this share of their distance at rest, so
/// that shear alone brings none of them into contact.
const NEAR: f32 = 0.75;
const TOP: u32 = 1 << 31;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Tune {
    slack: f32,
    path: f32,
    recovery: f32,
    first: u32,
    triangles: u32,
    edges: u32,
    reach: f32,
    heaviest: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Sides {
    ids: Face,
    pad: u32,
    /// Edge ids, `TOP` set where another triangle lists the edge.
    edges: Face,
    pad2: u32,
}

/// Contacts by feature, kept over a search. `places` is a hash table into them.
struct Kept {
    list: Buffer,
    places: Buffer,
}

/// Buffers that grow with the number of contacts.
struct Lists {
    pairs: Buffer,
    pushes: Buffer,
    contacts: Buffer,
    cuts: Buffer,
    room: Buffer,
    /// Pairs, contacts, cuts, places.
    sizes: [u32; 4],
}

struct Kernels {
    begin: ComputePipeline,
    aim: ComputePipeline,
    forget: ComputePipeline,
    keep: ComputePipeline,
    find_faces: ComputePipeline,
    find_edges: ComputePipeline,
    touch: ComputePipeline,
    settle: ComputePipeline,
    solve: ComputePipeline,
    apply: ComputePipeline,
    plan_search: ComputePipeline,
    plan_touch: ComputePipeline,
    plan_solve: ComputePipeline,
}

/// Places in the buffer of dispatch sizes, as numbered in `cloth_contact_plan.wgsl`.
pub(crate) mod size {
    pub const VERTICES: u64 = 0;
    pub const EDGES: u64 = 16;
    pub const PLACES: u64 = 32;
    pub const LAST: u64 = 48;
    pub const PAIRS: u64 = 64;
    pub const CONTACTS: u64 = 80;
    pub const CUTS: u64 = 96;
    pub const MOVED: u64 = 112;
    pub const AGAIN: u64 = 128;
    pub const FIRST: u64 = 144;
}

pub(crate) struct ClothContact {
    tune: Tune,
    uniform: Buffer,
    layout: wgpu::BindGroupLayout,
    plan_layout: wgpu::BindGroupLayout,
    /// Faces, edges, traits, rest neighbours, vertex state and counters, by binding.
    fixed: Vec<Buffer>,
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
    fn new(core: &Core, [pairs, contacts, cuts, _]: [u32; 4]) -> Result<Self> {
        let ctx = &core.ctx;
        let make = |label, count: u32, words: usize| {
            gpu::storage::<u32>(ctx, label, count as usize * words, Usage::empty())
        };
        let places = Kept::places(contacts);
        let sizes = [pairs, contacts, cuts, places];
        let room = ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("cloth contact room"),
            size: 16,
            usage: Usage::UNIFORM | Usage::COPY_DST,
            mapped_at_creation: false,
        });
        ctx.queue
            .write_buffer(&room, 0, bytemuck::cast_slice(&sizes));
        Ok(Self {
            pairs: make("cloth pairs", pairs, 8)?,
            pushes: make("cloth pushes", pairs, 4)?,
            contacts: make("cloth contacts", contacts, 16)?,
            cuts: make("cloth cuts", cuts, 8)?,
            room,
            sizes,
        })
    }
}

impl Kept {
    /// Slots of the hash table, at most half of them in use.
    fn places(contacts: u32) -> u32 {
        (2 * contacts).next_power_of_two().max(64)
    }

    fn new(core: &Core, contacts: u32) -> Result<Self> {
        let places = Self::places(contacts) as usize;
        let list = contacts as usize * 8;
        Ok(Self {
            list: gpu::storage::<u32>(&core.ctx, "cloth kept", list, Usage::empty())?,
            places: gpu::storage::<u32>(&core.ctx, "cloth places", places, Usage::empty())?,
        })
    }
}

impl ClothContact {
    pub fn new(core: &Core, cloth: &Assembly) -> Result<Self> {
        let ctx = &core.ctx;
        let n = core.vertices;
        let (faces, edges) = sides(&cloth.triangles);
        let traits = traits(cloth);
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
            state("cloth slack", 1)?,
            state("cloth moved", 4)?,
            state("cloth lifted", 4)?,
            state("cloth searched", 8)?,
            state("cloth sums", 8)?,
            state("cloth zones", 51)?,
        ];
        let layout = {
            use Access::{Read, Uniform, Write};
            let mut access = vec![Uniform];
            access.extend([Read; 4]);
            access.extend([Write; 10]);
            access.extend([Read, Write, Write, Write]);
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
        let kernels = Kernels {
            begin: kernel("begin"),
            aim: kernel("aim"),
            forget: kernel("forget"),
            keep: kernel("keep"),
            find_faces: kernel("find_faces"),
            find_edges: kernel("find_edges"),
            touch: kernel("touch"),
            settle: kernel("settle"),
            solve: kernel("solve"),
            apply: kernel("apply"),
            plan_search: planner("plan_search"),
            plan_touch: planner("plan_touch"),
            plan_solve: planner("plan_solve"),
        };
        let guard = Guard::new(core, &shared, &layout, planner);
        let rest = &cloth.positions;
        let motion = Motion::Own(&fixed[7]);
        let tree = Bvh::new(core, "cloth boxes", &cloth.triangles, rest, motion, 0.)?;
        let count = cloth.triangles.len() as u32;
        let lists = Lists::new(core, [4 * count, count, 1024, 0])?;
        let kept = [Kept::new(core, count)?, Kept::new(core, count)?];
        let uniform = ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("cloth contact settings"),
            size: size_of::<Tune>() as u64,
            usage: Usage::UNIFORM | Usage::COPY_DST,
            mapped_at_creation: false,
        });
        let counts = gpu::storage::<u32>(ctx, "cloth contact counts", 32, Usage::empty())?;
        let sizes = gpu::storage::<u32>(ctx, "cloth contact sizes", 64, Usage::INDIRECT)?;
        let bind = |kept| {
            bind(
                core, &layout, &uniform, &fixed, &counts, &lists, &tree, kept,
            )
        };
        let binds = [bind(&kept[0]), bind(&kept[1])];
        let plan = [&uniform, &counts, &sizes, &lists.room];
        let plan = gpu::bind(ctx, &plan_layout, &plan);
        Ok(Self {
            tune: Tune {
                slack: 0.1 * length,
                path: length,
                // A thickness of the thickest cloth in 4 ms.
                recovery: 2. * reach / 0.004,
                first: 1,
                triangles: count,
                edges: edges.len() as u32,
                reach,
                heaviest: *cloth
                    .inverse_mass
                    .iter()
                    .min_by(|a, b| a.total_cmp(b))
                    .unwrap(),
            },
            uniform,
            layout,
            plan_layout,
            fixed,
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

    /// Bodies that the cloth may not be pushed into.
    pub fn keep_out(&mut self, fence: Arc<Fence>) {
        self.fence = Some(fence);
    }

    fn tune(&self, core: &Core) {
        let queue = &core.ctx.queue;
        queue.write_buffer(&self.uniform, 0, bytemuck::bytes_of(&self.tune));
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
    gpu::bind(&core.ctx, layout, &buffers)
}

impl Stage for ClothContact {
    fn begin_frame(&mut self, core: &Core, _: &Frame, _: f32, _: f32) -> Result<()> {
        self.tune.first = 1;
        self.tune(core);
        if self.kept[0].places.size() < self.kept[1].places.size() {
            self.kept[0] = Kept::new(core, self.lists.sizes[1])?;
            self.rebind(core);
        }
        Ok(())
    }

    fn encode(&self, core: &Core, pass: &mut ComputePass<'_>, tick: Tick) {
        let k = &self.kernels;
        let bind = &self.binds[usize::from(tick.index > 0)];
        let plan = |pass: &mut ComputePass<'_>, kernel| {
            pass.set_bind_group(1, &self.plan, &[]);
            pass.set_pipeline(kernel);
            pass.dispatch_workgroups(1, 1, 1);
            pass.set_bind_group(1, bind, &[]);
        };
        let sized = |pass: &mut ComputePass<'_>, kernel, at| {
            pass.set_pipeline(kernel);
            pass.dispatch_workgroups_indirect(&self.sizes, at);
        };
        let all = |pass: &mut ComputePass<'_>, kernel| {
            pass.set_pipeline(kernel);
            core.dispatch(pass, core.vertices, 256);
        };
        pass.set_bind_group(1, bind, &[]);
        all(pass, &k.begin);
        plan(pass, &k.plan_search);
        sized(pass, &k.aim, size::VERTICES);
        sized(pass, &k.forget, size::PLACES);
        sized(pass, &k.keep, size::LAST);
        self.tree.encode(core, pass);
        pass.set_bind_group(1, bind, &[]);
        sized(pass, &k.find_faces, size::VERTICES);
        sized(pass, &k.find_edges, size::EDGES);
        plan(pass, &k.plan_touch);
        sized(pass, &k.touch, size::PAIRS);
        plan(pass, &k.plan_solve);
        all(pass, &k.settle);
        for _ in 0..STEPS {
            sized(pass, &k.solve, size::CONTACTS);
            all(pass, &k.apply);
        }
        if let Some(fence) = &self.fence {
            fence.set(pass);
            core.dispatch(pass, core.vertices, 64);
            pass.set_bind_group(1, bind, &[]);
        }
        let fence = self.fence.as_deref();
        self.guard
            .encode(core, pass, &self.sizes, bind, &self.plan, fence);
        if let Some(fence) = fence {
            fence.release(core, pass);
        }
    }

    fn done(&mut self, status: &[u32]) {
        self.guard.settle(status[48] as usize);
    }

    fn grow(&mut self, core: &Core, status: &[u32]) -> Result<bool> {
        debug_assert_eq!(status.len(), STATUS_WORDS);
        self.tune.first = 0;
        let mut next = self.lists.sizes;
        for (size, &need) in next.iter_mut().zip(&status[40..43]) {
            if need > *size {
                *size = need + need / 2;
            }
        }
        let mut grew = next != self.lists.sizes;
        if grew {
            if next[1] != self.lists.sizes[1] {
                self.kept[1] = Kept::new(core, next[1])?;
            }
            self.lists = Lists::new(core, next)?;
            self.rebind(core);
        }
        // Vertices that left the space searched have widened it.
        grew |= status[43] != 0;
        // A run that missed pairs says nothing about crossings.
        if !grew && status[44] != 0 {
            grew = self.guard.insist(status[44])?;
        }
        self.tune(core);
        Ok(grew)
    }
}

/// Every triangle with its edges, and every edge once.
fn sides(triangles: &[Face]) -> (Vec<Sides>, Vec<[u32; 2]>) {
    let mut edges = vec![];
    let mut known: HashMap<[u32; 2], u32> = HashMap::with_capacity(2 * triangles.len());
    let faces = triangles.iter().map(|&ids| {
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
            pad: 0,
            edges: own,
            pad2: 0,
        }
    });
    (faces.collect(), edges)
}

/// Half thickness and friction of every vertex, mean of the fabrics around it
/// by area. The last word is alike for vertices that a seam is about to join:
/// they have to meet.
fn traits(cloth: &Assembly) -> Vec<V> {
    let n = cloth.positions.len();
    let (kin, _) = join(n, cloth.seams.iter().map(|s| s.ids));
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

/// Vertices, then edges: ends, a triangle there, and the place of the garment in
/// the order of wear.
fn features(cloth: &Assembly, faces: &[Sides], edges: &[[u32; 2]]) -> Vec<[u32; 4]> {
    let n = cloth.positions.len();
    let mut worn: Vec<usize> = (0..cloth.ranges.len()).collect();
    worn.sort_by_key(|&g| cloth.layers[cloth.ranges[g].start]);
    let ends = (0..n as u32).map(|i| [i, i]).chain(edges.iter().copied());
    let mut out: Vec<[u32; 4]> = ends.map(|[a, b]| [a, b, 0, 0]).collect();
    for (place, &g) in (0..).zip(&worn) {
        for i in cloth.ranges[g].clone() {
            out[i][3] = place;
        }
    }
    for (e, [a, _]) in edges.iter().enumerate() {
        out[n + e][3] = out[*a as usize][3];
    }
    for (t, face) in (0..).zip(faces) {
        for i in face.ids {
            out[i as usize][2] = t;
        }
        for e in face.edges {
            out[n + (e & !TOP) as usize][2] = t;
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
