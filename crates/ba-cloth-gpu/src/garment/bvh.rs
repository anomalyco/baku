//! Box hierarchy over triangles or edges whose vertices move but whose topology
//! does not.
//!
//! The leaves are ordered once so that every subtree is a compact patch of the
//! surface. Nodes are numbered from the root down, children of `n` are `4n + 1`
//! to `4n + 4`, so nothing but boxes is stored and refitting takes two
//! dispatches up to a million primitives.
//!
//! ```text
//! let margin = 0.002; // added on every side of every box
//! let motion = Motion::Cloth { substeps: 4. };
//! let tree = Bvh::new(core, "cloth boxes", &triangles, &rest_positions, motion, margin)?;
//! tree.encode(core, pass); // in Stage::encode; replaces bind group 1
//! ```
//!
//! An edge is the triangle `[a, b, b]`, a point `[a, a, a]`. A leaf box covers
//! the straight path of its vertices over the given number of substeps, the
//! current one included. For cloth that is `origin` to `origin + n (x - origin)`,
//! so 0 fits the start of the substep and 1 the substep itself. `Motion::Frame`
//! takes any two `array<vec4f>` by vertex id that hold a start and an end of the
//! frame.
//!
//! A shader that searches the tree starts with `bvh::WGSL`, binds `tree.nodes`
//! as `array<BvhNode>` and visits all primitives whose box meets `lo`–`hi`:
//!
//! ```text
//! var n = 0u;
//! loop {
//!     let node = nodes[n];
//!     let hit = bvh_overlaps(node, lo, hi);
//!     let inner = node.primitive == BVH_INNER;
//!     if hit && !inner { visit(node.primitive); } // index in the list given to `new`
//!     n = bvh_next(n, hit && inner);
//!     if n == 0u { break; }
//! }
//! ```
//!
//! The order of the visits is the same in every run. An empty tree has one box
//! that meets nothing.
use super::gpu::ComputePass;
use super::gpu::{self, Access};
use super::sim::Core;
use crate::{Face, Point, Result};
use bytemuck::{Pod, Zeroable};
use glam::Vec3;
use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap};
use wgpu::{Buffer, BufferUsages as Usage};

pub(crate) const WGSL: &str = include_str!("bvh.wgsl");
const NONE: u32 = u32::MAX;
/// Nodes of one level that a workgroup of the refit covers.
const GROUP: usize = 1024;
/// Where vertex `i` is `n` substeps after the start of the current one.
const CLOTH_PATH: &str = "
fn at(i: u32, n: f32) -> vec3f {
    if n == 1. { return x[i].xyz; }
    return origin[i].xyz + (x[i].xyz - origin[i].xyz) * n;
}";
const FRAME_PATH: &str = "
@group(1) @binding(3) var<storage, read> start: array<vec4f>;
@group(1) @binding(4) var<storage, read> end: array<vec4f>;
fn at(i: u32, n: f32) -> vec3f {
    let t = u.time.x + (u.time.y - u.time.x) * n;
    return start[i].xyz + (end[i].xyz - start[i].xyz) * t;
}";

/// The way of vertex `i` in the whole frame.
const WAY_PATH: &str = "
@group(1) @binding(3) var<storage, read> start: array<vec4f>;
@group(1) @binding(4) var<storage, read> end: array<vec4f>;
fn at(i: u32, n: f32) -> vec3f { return end[i].xyz - start[i].xyz; }";

/// Every vertex with its own path and margin: `own[i][0]` is the start and, in
/// w, room on every side. `own[i][1]` is the way per substep and the number of
/// substeps.
const OWN_PATH: &str = "
@group(1) @binding(3) var<storage, read> own: array<array<vec4f, 2>>;
fn at(i: u32, n: f32) -> vec3f { return own[i][0].xyz + n * own[i][1].w * own[i][1].xyz; }
fn room(i: u32) -> f32 { return own[i][0].w; }";
const NO_ROOM: &str = "
fn room(i: u32) -> f32 { return 0.; }";

/// Where the vertices are, and how many substeps ahead the boxes reach.
#[derive(Clone, Copy)]
pub(crate) enum Motion<'a> {
    Own(&'a Buffer),
    /// Boxes of what the primitives move from the start to the end of a frame, not
    /// of where they are. Next to a tree over the same primitives, whose nodes have
    /// the same numbers, they tell where each box is at any time.
    Way {
        start: &'a Buffer,
        end: &'a Buffer,
    },
    Cloth {
        substeps: f32,
    },
    Frame {
        start: &'a Buffer,
        end: &'a Buffer,
        substeps: f32,
    },
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub(crate) struct Node {
    pub lo: Point,
    pub primitive: u32,
    pub hi: Point,
    unused: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Level {
    first: u32,
    count: u32,
    leaves: u32,
    substeps: f32,
    margin: f32,
    pad: [u32; 3],
}

/// WGSL with a function `kept(primitive: u32) -> bool` for the index in the
/// caller's list. Primitives that are not kept have an empty box until the next
/// refit. The source may call `at(vertex, substeps)` and binds its buffers, for
/// reading, in group 1 after those of the motion: from 5 on for `Motion::Frame`
/// and `Motion::Way`,
/// from 3 on for `Motion::Cloth`.
pub(crate) struct Keep<'a> {
    pub source: &'a str,
    pub buffers: &'a [&'a Buffer],
}

pub(crate) struct Bvh {
    pub nodes: Buffer,
    /// Node of the first leaf.
    pub first_leaf: u32,
    refit: wgpu::ComputePipeline,
    /// Bind group and number of nodes of every dispatch, from the leaves up.
    levels: Vec<(wgpu::BindGroup, usize)>,
    leaves: u32,
}

impl Bvh {
    pub fn new(
        core: &Core,
        label: &str,
        primitives: &[Face],
        rest: &[Point],
        motion: Motion<'_>,
        margin: f32,
    ) -> Result<Self> {
        let all = Keep {
            source: "fn kept(primitive: u32) -> bool { return true; }",
            buffers: &[],
        };
        Self::filtered(core, label, primitives, rest, motion, margin, all)
    }

    /// A tree over a changing part of the primitives.
    pub fn filtered(
        core: &Core,
        label: &str,
        primitives: &[Face],
        rest: &[Point],
        motion: Motion<'_>,
        margin: f32,
        keep: Keep<'_>,
    ) -> Result<Self> {
        let ctx = &core.ctx;
        let count = primitives.len();
        let order: Vec<[u32; 4]> = order(primitives, rest)
            .into_iter()
            .map(|i| {
                let [a, b, c] = primitives[i as usize];
                [a, b, c, i]
            })
            .collect();
        // The root is never a leaf and brothers are always four, so a walk may take
        // all children of a node at once.
        let mut first = 1;
        while 3 * first + 1 < count {
            first = 4 * first + 1;
        }
        let empty = Node {
            lo: [3e38; 3],
            primitive: NONE,
            hi: [-3e38; 3],
            unused: 0,
        };
        let nodes = vec![empty; first + count.max(1).next_multiple_of(4)];
        let nodes = gpu::upload(ctx, label, &nodes)?;
        let order = gpu::upload(ctx, label, &order)?;
        let (path, mut given, substeps) = match motion {
            Motion::Own(paths) => ([OWN_PATH, ""], vec![paths], 1.),
            Motion::Way { start, end } => ([WAY_PATH, NO_ROOM], vec![start, end], 0.),
            Motion::Cloth { substeps } => ([CLOTH_PATH, NO_ROOM], vec![], substeps),
            Motion::Frame {
                start,
                end,
                substeps,
            } => ([FRAME_PATH, NO_ROOM], vec![start, end], substeps),
        };
        let mut access = vec![Access::Uniform, Access::Read, Access::Write];
        given.extend(keep.buffers);
        access.extend(given.iter().map(|_| Access::Read));
        let layout = gpu::layout(ctx, label, &access, false);
        let refit = include_str!("bvh_refit.wgsl");
        let source = [WGSL, refit, path[0], path[1], keep.source].concat();
        let module = gpu::shader(ctx, label, &source);
        let mut levels = vec![];
        let mut level = Level {
            first: first as u32,
            count: count as u32,
            leaves: 1,
            substeps,
            margin,
            pad: [0; 3],
        };
        while level.count > 0 {
            let uniform = ctx.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: size_of::<Level>() as u64,
                usage: Usage::UNIFORM | Usage::COPY_DST,
                mapped_at_creation: false,
            });
            ctx.queue
                .write_buffer(&uniform, 0, bytemuck::bytes_of(&level));
            let buffers = [&[&uniform, &order, &nodes][..], &given].concat();
            levels.push((gpu::bind(ctx, &layout, &buffers), level.count as usize));
            if level.first as usize <= GROUP / 3 {
                break;
            }
            for _ in 0..5 {
                level.first = (level.first - 1) / 4;
            }
            level.count = level.count.div_ceil(GROUP as u32);
            level.leaves = 0;
        }
        Ok(Self {
            nodes,
            first_leaf: first as u32,
            refit: gpu::kernel(ctx, &module, "refit", &core.layout, Some(&layout)),
            levels,
            leaves: first as u32,
        })
    }

    /// Node of the first leaf. The others follow, four to a parent.
    pub fn leaves(&self) -> u32 {
        self.leaves
    }

    pub fn encode(&self, core: &Core, pass: &mut ComputePass<'_>) {
        pass.set_pipeline(&self.refit);
        for (group, nodes) in &self.levels {
            pass.set_bind_group(1, group, &[]);
            core.dispatch(pass, *nodes, GROUP as u32);
        }
    }

    /// Refits each level with indirect dispatch args stored as consecutive
    /// 16-byte slots starting at `offset` (at most 4 levels for any `u32` count).
    pub fn encode_indirect(&self, pass: &mut ComputePass<'_>, sizes: &Buffer, offset: u64) {
        debug_assert!(self.levels.len() <= 4);
        pass.set_pipeline(&self.refit);
        for (k, (group, _)) in self.levels.iter().enumerate() {
            pass.set_bind_group(1, group, &[]);
            pass.dispatch_workgroups_indirect(sizes, offset + 16 * k as u64);
        }
    }
}

/// The surface around the primitives, with vertices at the same place joined.
struct Surface<'a> {
    primitives: &'a [Face],
    rest: &'a [Point],
    joined: Vec<u32>,
}

/// Primitives in the order of the leaves. Every subtree gets one connected patch
/// where there is one, never mixed with a surface that is only close by, so the
/// boxes stay small when the cloth folds or a limb moves away from another.
fn order(primitives: &[Face], rest: &[Point]) -> Vec<u32> {
    let mut places = HashMap::with_capacity(rest.len());
    let joined = (0..)
        .zip(rest)
        .map(|(i, p)| *places.entry(p.map(|v| (v + 0.).to_bits())).or_insert(i))
        .collect();
    let surface = Surface {
        primitives,
        rest,
        joined,
    };
    let mut items: Vec<u32> = (0..primitives.len() as u32).collect();
    surface.split(&mut items, &mut vec![NONE; rest.len()]);
    items
}

impl Surface<'_> {
    fn corners(&self, item: u32) -> [usize; 3] {
        self.primitives[item as usize].map(|v| self.joined[v as usize] as usize)
    }

    fn split(&self, items: &mut [u32], slot: &mut [u32]) {
        if items.len() <= 4 {
            return;
        }
        let mut child = 4;
        while child * 4 < items.len() {
            child *= 4;
        }
        let cut = items.len().div_ceil(child).div_ceil(2) * child;
        self.arrange(items, cut, slot);
        let (left, right) = items.split_at_mut(cut);
        if left.len() > 1 << 12 {
            let mut other = vec![NONE; slot.len()];
            std::thread::scope(|scope| {
                scope.spawn(|| self.split(left, &mut other));
                self.split(right, slot);
            });
        } else {
            self.split(left, slot);
            self.split(right, slot);
        }
    }

    /// Brings the first `cut` items of the best cut to the front. `slot` is
    /// scratch by vertex, all `NONE` between calls.
    fn arrange(&self, items: &mut [u32], cut: usize, slot: &mut [u32]) {
        let mut vertices = vec![];
        for &item in &*items {
            for v in self.corners(item) {
                if slot[v] == NONE {
                    slot[v] = vertices.len() as u32;
                    vertices.push(v);
                }
            }
        }
        let faces: Vec<[usize; 3]> = items
            .iter()
            .map(|&i| self.corners(i).map(|v| slot[v] as usize))
            .collect();
        for &v in &vertices {
            slot[v] = NONE;
        }
        let points: Vec<Vec3> = vertices.iter().map(|&v| self.rest[v].into()).collect();
        let mut first = vec![0; vertices.len() + 1];
        for f in &faces {
            for v in f {
                first[v + 1] += 1;
            }
        }
        for v in 0..vertices.len() {
            first[v + 1] += first[v];
        }
        let mut next = first.clone();
        let mut around = vec![0; 3 * faces.len()];
        for (i, f) in faces.iter().enumerate() {
            for &v in f {
                around[next[v]] = i;
                next[v] += 1;
            }
        }

        let mut patch = vec![usize::MAX; vertices.len()];
        let mut centers: Vec<(Vec3, usize)> = vec![];
        let mut queue = vec![];
        for start in 0..vertices.len() {
            if patch[start] != usize::MAX {
                continue;
            }
            let id = centers.len();
            patch[start] = id;
            queue.push(start);
            let (mut sum, mut n) = (Vec3::ZERO, 0);
            while let Some(v) = queue.pop() {
                sum += points[v];
                n += 1;
                for &f in &around[first[v]..first[v + 1]] {
                    for w in faces[f] {
                        if patch[w] == usize::MAX {
                            patch[w] = id;
                            queue.push(w);
                        }
                    }
                }
            }
            centers.push((sum / n as f32, start));
        }
        // Separate patches are lined up along the axis they spread over most.
        let lo = centers.iter().fold(Vec3::INFINITY, |b, c| b.min(c.0));
        let hi = centers.iter().fold(Vec3::NEG_INFINITY, |b, c| b.max(c.0));
        let axis = (hi - lo).max_position();
        let mut line: Vec<usize> = (0..centers.len()).collect();
        line.sort_by(|&a, &b| {
            centers[a].0[axis]
                .total_cmp(&centers[b].0[axis])
                .then(a.cmp(&b))
        });
        let mut sizes = vec![0; centers.len()];
        for f in &faces {
            sizes[patch[f[0]]] += 1;
        }
        let mut rank = vec![0; centers.len()];
        let mut before = 0;
        let mut divided = line[0];
        for (r, &p) in line.iter().enumerate() {
            rank[p] = r;
            if before < cut {
                divided = p;
            }
            before += sizes[p];
        }

        let away = |start: usize| {
            let mut far = vec![f32::INFINITY; vertices.len()];
            let mut heap = BinaryHeap::from([(Reverse(0u32), start)]);
            far[start] = 0.;
            let mut last = start;
            while let Some((Reverse(bits), v)) = heap.pop() {
                let d = f32::from_bits(bits);
                if d > far[v] {
                    continue;
                }
                last = v;
                for &f in &around[first[v]..first[v + 1]] {
                    for w in faces[f] {
                        let through = d + points[v].distance(points[w]);
                        if through < far[w] {
                            far[w] = through;
                            heap.push((Reverse(through.to_bits()), w));
                        }
                    }
                }
            }
            (far, last)
        };
        let (_, end) = away(centers[divided].1);
        let (far, _) = away(end);
        let along = |k: usize| points.iter().map(|p| p[k]).collect();
        // Across the way from end to end, or across an axis: the cut that parts
        // the fewest vertices leaves the roundest patches.
        let mut best = usize::MAX;
        let mut chosen = vec![];
        for field in [far, along(0), along(1), along(2)] {
            let mut keyed: Vec<(usize, f32, usize)> = faces
                .iter()
                .enumerate()
                .map(|(i, f)| {
                    let p = patch[f[0]];
                    let inside = p == divided;
                    let d = if inside {
                        f.iter().map(|&v| field[v]).sum()
                    } else {
                        0.
                    };
                    (rank[p], d, i)
                })
                .collect();
            keyed.select_nth_unstable_by(cut, |a, b| {
                a.0.cmp(&b.0).then(a.1.total_cmp(&b.1)).then(a.2.cmp(&b.2))
            });
            let mut sides = vec![0u8; vertices.len()];
            for (at, key) in keyed.iter().enumerate() {
                for v in faces[key.2] {
                    sides[v] |= if at < cut { 1 } else { 2 };
                }
            }
            let parted = sides.iter().filter(|&&s| s == 3).count();
            if parted < best {
                best = parted;
                chosen = keyed.iter().map(|key| items[key.2]).collect();
            }
        }
        items.copy_from_slice(&chosen);
    }
}

#[cfg(test)]
mod tests {
    use super::super::sim::{Stage, Tick};
    use super::super::{Config, Frame, Garment, Simulation, testing};
    use super::*;

    const PROBE: &str = "
@group(1) @binding(0) var<storage, read> nodes: array<BvhNode>;
@group(1) @binding(1) var<storage, read> queries: array<BvhNode>;
@group(1) @binding(2) var<storage, read_write> total: atomic<u32>;
@group(1) @binding(3) var<storage, read_write> found: array<vec2u>;
@compute @workgroup_size(64)
fn probe(@builtin(global_invocation_id) id: vec3u) {
    if id.x >= arrayLength(&queries) || queries[id.x].primitive == BVH_INNER { return; }
    let q = queries[id.x];
    var n = 0u;
    loop {
        let node = nodes[n];
        let hit = bvh_overlaps(node, q.lo, q.hi);
        let inner = node.primitive == BVH_INNER;
        if hit && !inner {
            let slot = atomicAdd(&total, 1u);
            if slot < arrayLength(&found) { found[slot] = vec2u(q.primitive, node.primitive); }
        }
        n = bvh_next(n, hit && inner);
        if n == 0u { break; }
    }
}";

    /// Finds the pairs of overlapping boxes of two trees.
    struct Probe {
        trees: [Bvh; 2],
        kernel: wgpu::ComputePipeline,
        group: wgpu::BindGroup,
    }
    impl Stage for Probe {
        fn begin_frame(&mut self, _: &Core, _: &Frame, _: f32, _: f32) -> Result<()> {
            Ok(())
        }
        fn encode(&self, core: &Core, pass: &mut ComputePass<'_>, tick: Tick) {
            if tick.index == 0 {
                self.trees.iter().for_each(|t| t.encode(core, pass));
                pass.set_pipeline(&self.kernel);
                pass.set_bind_group(1, &self.group, &[]);
                core.dispatch(pass, self.trees[1].nodes.size() as usize / 32, 64);
            }
        }
    }

    /// Compares a search on the GPU with a search through all pairs.
    fn check(points: Vec<Point>, faces: Vec<Face>, a: &[Face], b: &[Face]) -> usize {
        let garment = Garment::new("mesh", points.clone(), faces, testing::cotton());
        let config = Config {
            gravity: [0., 0., -3.],
            ..Config::default()
        };
        let mut sim = Simulation::new(config, &[garment], &[]).unwrap();
        let core = &sim.core;
        let ctx = core.ctx.clone();
        let margin = 0.003;
        // The second list moves as if it belonged to a body.
        let homogeneous = |fall: f32| {
            let at: Vec<[f32; 4]> = points
                .iter()
                .map(|p| [p[0], p[1], p[2] - fall, 1.])
                .collect();
            gpu::upload(&ctx, "path", &at).unwrap()
        };
        let [start, end] = [homogeneous(0.), homogeneous(0.4)];
        let trees = [
            (a, Motion::Cloth { substeps: 1. }),
            (
                b,
                Motion::Frame {
                    start: &start,
                    end: &end,
                    substeps: 4.,
                },
            ),
        ]
        .map(|(list, motion)| Bvh::new(core, "boxes", list, &points, motion, margin).unwrap());
        let access = [Access::Read, Access::Read, Access::Write, Access::Write];
        let layout = gpu::layout(&ctx, "probe", &access, false);
        let module = gpu::shader(&ctx, "probe", &[WGSL, PROBE].concat());
        let total = gpu::storage::<u32>(&ctx, "total", 1, Usage::empty()).unwrap();
        let room = (a.len() * b.len()).clamp(1, 1 << 24);
        let found = gpu::storage::<[u32; 2]>(&ctx, "found", room, Usage::empty()).unwrap();
        let buffers = [&trees[0].nodes, &trees[1].nodes, &total, &found];
        let probe = Probe {
            group: gpu::bind(&ctx, &layout, &buffers),
            kernel: gpu::kernel(&ctx, &module, "probe", &core.layout, Some(&layout)),
            trees,
        };
        let nodes = probe.trees.each_ref().map(|t| t.nodes.clone());
        sim.stages = vec![Box::new(probe)];
        sim.advance(&Frame::default()).unwrap();

        let h = 1. / (24. * 40.);
        let mut boxes = vec![];
        for (nodes, (list, down)) in nodes.into_iter().zip([(a, 3. * h * h), (b, 0.04)]) {
            let refit = &sim.core;
            let n = nodes.size() as usize / size_of::<Node>();
            let all: Vec<Node> = refit.ctx.read_buffer_typed(&nodes, n).unwrap();
            let mut leaves: Vec<Node> = all.into_iter().filter(|n| n.primitive != NONE).collect();
            leaves.sort_by_key(|n| n.primitive);
            assert_eq!(leaves.len(), list.len());
            for (leaf, p) in leaves.iter().zip(list) {
                for k in 0..3 {
                    let fall = if k == 2 { down } else { 0. };
                    let at = p.map(|v| points[v as usize][k]);
                    let lo = at.iter().fold(f32::MAX, |m, v| m.min(*v)) - fall - margin;
                    let hi = at.iter().fold(f32::MIN, |m, v| m.max(*v)) + margin;
                    assert!((leaf.lo[k] - lo).abs() < 2e-5, "{} {lo}", leaf.lo[k]);
                    assert!((leaf.hi[k] - hi).abs() < 2e-5, "{} {hi}", leaf.hi[k]);
                }
            }
            boxes.push(leaves);
        }
        let mut expected = vec![];
        for q in &boxes[1] {
            for n in &boxes[0] {
                if (0..3).all(|k| n.lo[k] <= q.hi[k] && n.hi[k] >= q.lo[k]) {
                    expected.push([q.primitive, n.primitive]);
                }
            }
        }
        let n: Vec<u32> = ctx.read_buffer_typed(&total, 1).unwrap();
        assert_eq!(n[0] as usize, expected.len());
        let mut pairs: Vec<[u32; 2]> = ctx.read_buffer_typed(&found, n[0] as usize).unwrap();
        pairs.truncate(n[0] as usize);
        pairs.sort_unstable();
        expected.sort_unstable();
        assert!(pairs == expected);
        pairs.len()
    }

    fn noise(i: usize) -> f32 {
        let mut h = i as u32 ^ 0x9e37_79b9;
        for _ in 0..3 {
            h = (h ^ (h >> 15)).wrapping_mul(0x85eb_ca6b);
        }
        (h >> 8) as f32 / (1 << 24) as f32
    }

    fn edges(faces: &[Face]) -> Vec<Face> {
        let mut all: Vec<Face> = faces
            .iter()
            .flat_map(|&[a, b, c]| [[a, b], [b, c], [c, a]])
            .map(|[a, b]| [a.min(b), a.max(b), a.max(b)])
            .collect();
        all.sort_unstable();
        all.dedup();
        all
    }

    #[test]
    fn a_search_finds_every_overlapping_box_and_no_other() {
        if !ba_fluid_gpu::gpu_context::gpu_available() {
            return;
        }
        // A sheet rolled up twice, so far parts of the surface lie close.
        let (mut points, faces) = testing::sheet(50, 41, [1., 0.6], 1.);
        for p in &mut points {
            let turn = 12. * (p[0] + 0.5);
            let r = 0.05 + 0.004 * turn;
            (p[0], p[2]) = (r * turn.cos(), 1. + r * turn.sin());
        }
        let folded = check(points.clone(), faces.clone(), &faces, &faces);
        assert!(folded > 4 * faces.len(), "{folded}");
        let lines = edges(&faces);
        check(points, faces.clone(), &lines, &faces);

        for count in [1, 4, 5, 17, 1024, 1025, 1500] {
            let points: Vec<Point> = (0..3 * count)
                .map(|i| {
                    let near = noise(i / 3 * 7);
                    [near, noise(i / 3 * 7 + 1), noise(i / 3 * 7 + 2)]
                        .map(|c| c + 0.1 * noise(i * 11 + (c * 1e4) as usize))
                })
                .collect();
            let soup: Vec<Face> = (0..count as u32)
                .map(|t| [3 * t, 3 * t + 1, 3 * t + 2])
                .collect();
            check(points.clone(), soup.clone(), &soup, &soup);
            check(points, soup.clone(), &soup, &[]);
        }
    }

    #[test]
    fn a_large_tree_is_refitted_to_the_root() {
        if !ba_fluid_gpu::gpu_context::gpu_available() {
            return;
        }
        let (points, faces) = testing::sheet(300, 200, [3., 2.], 1.);
        let garment = Garment::new("sheet", points.clone(), faces.clone(), testing::cotton());
        let mut sim = Simulation::new(Config::default(), &[garment], &[]).unwrap();
        let core = &sim.core;
        let trees = [&faces[..], &[]].map(|list| {
            let motion = Motion::Cloth { substeps: 1. };
            Bvh::new(core, "boxes", list, &points, motion, 0.).unwrap()
        });
        let nodes = trees[0].nodes.clone();
        struct Refit([Bvh; 2]);
        impl Stage for Refit {
            fn begin_frame(&mut self, _: &Core, _: &Frame, _: f32, _: f32) -> Result<()> {
                Ok(())
            }
            fn encode(&self, core: &Core, pass: &mut ComputePass<'_>, _: Tick) {
                self.0.iter().for_each(|t| t.encode(core, pass));
            }
        }
        sim.stages = vec![Box::new(Refit(trees))];
        let end = sim.advance(&Frame::default()).unwrap()[0][2];
        let root: Vec<Node> = sim.core.ctx.read_buffer_typed(&nodes, 1).unwrap();
        assert_eq!((root[0].lo[0], root[0].hi[1]), (-1.5, 1.));
        assert_eq!(root[0].lo[2], end);
        assert!(root[0].hi[2] > end);
    }

    #[test]
    fn leaves_that_are_neighbours_lie_together() {
        let (points, faces) = testing::sheet(180, 280, [1.8, 2.8], 0.);
        let started = std::time::Instant::now();
        let order = order(&faces, &points);
        println!("{} triangles in {:?}", faces.len(), started.elapsed());
        let mut seen = order.clone();
        seen.sort_unstable();
        assert!(seen.iter().enumerate().all(|(i, &p)| i == p as usize));
        // A patch of 64 triangles covers 32 squares of 1 cm. Tight around a
        // square patch its box measures 32 cm²; strips would be far larger.
        let area: f32 = order
            .as_chunks::<64>()
            .0
            .iter()
            .map(|patch| {
                let at = patch.iter().flat_map(|&t| faces[t as usize]);
                let (lo, hi) = at.fold((Vec3::INFINITY, Vec3::NEG_INFINITY), |(lo, hi), v| {
                    let p = Vec3::from(points[v as usize]);
                    (lo.min(p), hi.max(p))
                });
                (hi - lo).truncate().element_product()
            })
            .sum::<f32>()
            / (faces.len() / 64) as f32;
        println!("mean box of 64 triangles: {:.1} cm²", area * 1e4);
        assert!(area < 0.0032 * 1.7, "{area}");
    }
}
