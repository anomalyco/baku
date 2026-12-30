//! Cloth against moving bodies.
//!
//! Body vertices move in a straight line from the last frame to this one and are
//! taken at the time of each substep. A search every few substeps finds the
//! surfaces a vertex could meet before the next one; if anything moves further
//! than it allowed for, the search runs again at once. See `body.wgsl`.
use super::assembly::Assembly;
use super::bvh::{self, Bvh, Keep, Motion};
use super::gpu::ComputePass;
use super::gpu::{self, Access};
use super::sim::{Core, STATUS_BODY_LINKS, STATUS_BODY_TOUCHES, Stage, Tick, V};
use super::{Body, Config, Frame};
use crate::{Face, Point, Result};
use bytemuck::{Pod, Zeroable};
use glam::{DVec3, Vec3};
use std::any::Any;
use std::collections::HashMap;
use std::sync::{Arc, Mutex};
use wgpu::{Buffer, BufferUsages as Usage};

const NONE: u32 = u32::MAX;
/// Substeps between two searches for all sharp edges near cloth. Fast cloth asks
/// more often, and what it no longer needs would pile up.
const TURN: u32 = 8;
/// Time in which cloth put on inside a body comes out, s.
const RECOVERY: f32 = 0.08;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Setup {
    shells: u32,
    links: u32,
    touches: u32,
    gap: f32,
    travel: f32,
    recovery: f32,
    layers: u32,
    longest: f32,
    reach: f32,
    leaves: u32,
    grain: f32,
    turn: u32,
    pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct Watch {
    at: Point,
    reach: f32,
    drift: Point,
    since: u32,
    head: u32,
    clear: f32,
    far: u32,
    near: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct Link {
    w: Point,
    triangle: u32,
    moved: Point,
    entry: u32,
    depth: f32,
    side: f32,
    next: u32,
    pad: u32,
    plane: V,
}

/// A connected part of a body.
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct Shell {
    lo: Point,
    gap: f32,
    hi: Point,
    friction: f32,
    solid: u32,
    first: u32,
    pad: [u32; 2],
}

/// A body edge, or a corner with `b` = `NONE` and its edges in `left`, `right`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct Ridge {
    a: u32,
    b: u32,
    left: u32,
    right: u32,
    shell: u32,
    blunt: f32,
    sharp: [f32; 2],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct ClothTri {
    ids: [u32; 4],
    rest: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct EdgeParams {
    count: u32,
    reach_max: f32,
    min_gap: f32,
    pad: u32,
}

/// All bodies as one mesh. Vertices at the same place of a body are one in its
/// topology, so a surface cut open for its texture still has an inside.
#[derive(Default)]
struct Surface {
    points: Vec<Point>,
    border: Vec<bool>,
    triangles: Vec<[u32; 4]>,
    across: Vec<[u32; 4]>,
    fans: Vec<u32>,
    shells: Vec<Shell>,
    ridges: Vec<Ridge>,
    /// Edges around each corner.
    spokes: Vec<u32>,
}

/// One triangle at an edge: edge number and whether it runs from low to high id.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct Side {
    edge: [u32; 2],
    triangle: usize,
    k: usize,
    forward: bool,
}

fn sides(faces: &[Face], id: impl Fn(u32) -> u32) -> Vec<Side> {
    let mut all: Vec<Side> = (0..)
        .zip(faces)
        .flat_map(|(triangle, f)| (0..3).map(move |k| (triangle, k, f[k], f[(k + 1) % 3])))
        .map(|(triangle, k, a, b)| {
            let (a, b) = (id(a), id(b));
            Side {
                edge: [a.min(b), a.max(b)],
                triangle,
                k,
                forward: a < b,
            }
        })
        .collect();
    all.sort_unstable();
    all
}

fn bounds(points: impl Iterator<Item = Vec3>) -> (Vec3, Vec3) {
    points.fold((Vec3::INFINITY, Vec3::NEG_INFINITY), |(lo, hi), p| {
        (lo.min(p), hi.max(p))
    })
}

impl Surface {
    fn new(bodies: &[Body], exterior: bool, cloth: &[Point]) -> Self {
        let mut out = Self::default();
        let mut corner_of = vec![];
        let extent = bounds(cloth.iter().copied().map(Vec3::from));
        for body in bodies {
            out.add(body, &mut corner_of, exterior, extent);
        }
        let n = out.points.len();
        let around = |lists: Vec<Vec<u32>>, base: usize| {
            let mut flat = vec![0; lists.len() + 1];
            let mut all = vec![];
            for (v, list) in lists.iter().enumerate() {
                flat[v] = (base + all.len()) as u32;
                all.extend(list);
            }
            flat[lists.len()] = (base + all.len()) as u32;
            (flat, all)
        };
        // Every vertex of a joined corner sees all triangles around it.
        let mut fans = vec![vec![]; n];
        for (t, f) in (0..).zip(&out.triangles) {
            for &v in &f[..3] {
                fans[corner_of[v as usize] as usize].push(t);
            }
        }
        for v in 0..n {
            let c = corner_of[v] as usize;
            if c != v {
                fans[v] = fans[c].clone();
                out.border[v] = out.border[c];
            }
        }
        let (first, all) = around(fans, n + 1);
        out.fans = [first, all].concat();
        let mut spokes = vec![vec![]; n];
        for (e, r) in (0..).zip(&out.ridges) {
            for v in [r.a, r.b] {
                spokes[corner_of[v as usize] as usize].push(e);
            }
        }
        for (v, list) in spokes.iter().enumerate() {
            if !list.is_empty() {
                out.ridges.push(Ridge {
                    a: v as u32,
                    b: NONE,
                    left: out.spokes.len() as u32,
                    right: list.len() as u32,
                    shell: out.ridges[list[0] as usize].shell,
                    blunt: 0.,
                    sharp: [0.; 2],
                });
                out.spokes.extend(list);
            }
        }
        out
    }

    fn add(&mut self, body: &Body, corner_of: &mut Vec<u32>, exterior: bool, cloth: (Vec3, Vec3)) {
        let base = self.points.len() as u32;
        let first = self.triangles.len();
        let mut places = HashMap::new();
        for (i, p) in (base..).zip(&body.positions) {
            let key = p.map(|v| (v + 0.).to_bits());
            corner_of.push(*places.entry(key).or_insert(i));
        }
        self.points.extend(&body.positions);
        self.border.resize(self.points.len(), false);
        let faces: Vec<Face> = body.triangles.iter().map(|f| f.map(|v| base + v)).collect();
        let at = |v: u32| Vec3::from(body.positions[(v - base) as usize]);
        let sides = sides(&faces, |v| corner_of[v as usize]);

        // Two triangles meet across an edge. More than two, or two that cannot
        // face the same way, leave each other's surface at a border there.
        let mut across = vec![[NONE; 3]; faces.len()];
        let mut turned = vec![[false; 3]; faces.len()];
        for pair in sides.chunk_by(|a, b| a.edge == b.edge) {
            if let [a, b] = pair
                && a.triangle != b.triangle
            {
                across[a.triangle][a.k] = b.triangle as u32;
                across[b.triangle][b.k] = a.triangle as u32;
                turned[a.triangle][a.k] = a.forward == b.forward;
                turned[b.triangle][b.k] = a.forward == b.forward;
            }
        }
        let mut shell_of = vec![NONE; faces.len()];
        let mut flip = vec![false; faces.len()];
        let mut shells = vec![];
        for start in 0..faces.len() {
            if shell_of[start] != NONE {
                continue;
            }
            let id = shells.len() as u32;
            shell_of[start] = id;
            let mut members = vec![start];
            let mut next = 0;
            let mut closed = true;
            while next < members.len() {
                let t = members[next];
                next += 1;
                for k in 0..3 {
                    if across[t][k] == NONE {
                        closed = false;
                        continue;
                    }
                    let other = across[t][k] as usize;
                    let same = flip[t] ^ turned[t][k];
                    if shell_of[other] == NONE {
                        shell_of[other] = id;
                        flip[other] = same;
                        members.push(other);
                    } else if flip[other] != same {
                        closed = false;
                        across[t][k] = NONE;
                        for back in &mut across[other] {
                            if *back == t as u32 {
                                *back = NONE;
                            }
                        }
                    }
                }
            }
            let origin = at(faces[start][0]).as_dvec3();
            let volume: f64 = members
                .iter()
                .map(|&t| {
                    let [a, b, c] = faces[t].map(|v| at(v).as_dvec3() - origin);
                    a.dot(DVec3::cross(b, c))
                })
                .sum();
            let oriented = members.iter().all(|&t| !flip[t]);
            // An inward shell may be a room. Only reverse it when the cloth
            // starts provably outside, so a thin moving solid has a single
            // entering side even if both faces lie within the same substep.
            let mut outside = volume > 0.;
            if closed && oriented && volume < 0. {
                let (lo, hi) = bounds(members.iter().flat_map(|&t| faces[t].map(at)));
                if hi.cmplt(cloth.0).any() || lo.cmpgt(cloth.1).any() {
                    for &t in &members {
                        flip[t] = true;
                    }
                    outside = true;
                }
            }
            let solid = if closed && oriented && outside {
                1
            } else if exterior && !closed && oriented {
                // No volume: retain the open-edge tests for sharp features.
                2
            } else {
                0
            };
            shells.push(Shell {
                lo: [0.; 3],
                gap: body.gap,
                hi: [0.; 3],
                friction: body.friction,
                solid,
                first: (first + start) as u32,
                pad: [0; 2],
            });
        }
        let base_shell = self.shells.len() as u32;
        let opposite = |t: usize, k: usize| faces[t][(k + 2) % 3];
        for pair in sides.chunk_by(|a, b| a.edge == b.edge) {
            for (i, s) in pair.iter().enumerate() {
                let (t, k) = (s.triangle, s.k);
                let other = across[t][k];
                if other != NONE && i > 0 {
                    continue;
                }
                let (mut a, mut b) = (faces[t][k], faces[t][(k + 1) % 3]);
                if flip[t] {
                    (a, b) = (b, a);
                }
                let left = opposite(t, k);
                let right = if other == NONE {
                    for v in [a, b] {
                        self.border[corner_of[v as usize] as usize] = true;
                    }
                    NONE
                } else {
                    opposite(pair[1].triangle, pair[1].k)
                };
                let along = (at(b) - at(a)).normalize_or_zero();
                let height = |v: u32| (at(v) - at(a)).cross(along).length();
                let width = if right == NONE {
                    height(left)
                } else {
                    height(left).min(height(right))
                };
                // Store the signed adjacent triangle height so sharpness is tested
                // per pair using each cloth edge's own rest length and thickness.
                let w = width.max(1e-30);
                self.ridges.push(Ridge {
                    a,
                    b,
                    left,
                    right,
                    shell: base_shell + shell_of[t],
                    blunt: if shells[shell_of[t] as usize].solid == 1 {
                        w
                    } else {
                        -w
                    },
                    sharp: [0.; 2],
                });
            }
        }
        for (t, f) in faces.iter().enumerate() {
            let ([a, b, c], [ab, bc, ca]) = (*f, across[t]);
            let link = |t: u32| if t == NONE { NONE } else { first as u32 + t };
            let [ab, bc, ca] = [ab, bc, ca].map(link);
            let shell = base_shell + shell_of[t];
            if flip[t] {
                self.triangles.push([a, c, b, shell]);
                self.across.push([ca, bc, ab, NONE]);
            } else {
                self.triangles.push([a, b, c, shell]);
                self.across.push([ab, bc, ca, NONE]);
            }
        }
        self.shells.extend(shells);
    }
}

struct Kernels {
    sharpen: wgpu::ComputePipeline,
    sharpen_corners: wgpu::ComputePipeline,
    check: wgpu::ComputePipeline,
    renew: wgpu::ComputePipeline,
    reset_edges: wgpu::ComputePipeline,
    measure: wgpu::ComputePipeline,
    plan: wgpu::ComputePipeline,
    plan_heavy: wgpu::ComputePipeline,
    seek: wgpu::ComputePipeline,
    adopt: wgpu::ComputePipeline,
    brink: wgpu::ComputePipeline,
    press: wgpu::ComputePipeline,
    brace: wgpu::ComputePipeline,
    alloc_planes: wgpu::ComputePipeline,
    scatter_planes: wgpu::ComputePipeline,
    stop: wgpu::ComputePipeline,
    stop_heavy: wgpu::ComputePipeline,
    settle: wgpu::ComputePipeline,
}

/// Keeps the contacts between cloth from pushing it into a body. Runs between
/// their rounds, on the way that they keep for every vertex, and restores
/// inverse mass after them.
pub(crate) struct Fence {
    fence: wgpu::ComputePipeline,
    fence_heavy: wgpu::ComputePipeline,
    release: wgpu::ComputePipeline,
    layout: wgpu::BindGroupLayout,
    way: [Buffer; 2],
    cc_counts: Buffer,
    groups: Buffer,
    /// Made anew when the lists of the body stage grow.
    own: Mutex<wgpu::BindGroup>,
}

impl Fence {
    /// Sets the kernel, for groups of 64 vertices. Replaces bind group 1.
    pub fn set(&self, pass: &mut ComputePass<'_>) {
        pass.set_pipeline(&self.fence);
        pass.set_bind_group(1, &self.own.lock().unwrap(), &[]);
    }

    /// Dispatches the parallel 256-thread reduction for vertices with many planes.
    pub fn run_heavy(&self, pass: &mut ComputePass<'_>) {
        pass.set_pipeline(&self.fence_heavy);
        pass.dispatch_workgroups_indirect(&self.groups, 48);
    }

    pub fn release(&self, core: &Core, pass: &mut ComputePass<'_>) {
        pass.set_pipeline(&self.release);
        pass.set_bind_group(1, &self.own.lock().unwrap(), &[]);
        core.dispatch(pass, core.vertices, 256);
    }
}

/// Lists that grow with the number of contacts.
struct Lists {
    links: Buffer,
    /// Links at the start of the frame.
    kept: Buffer,
    planes: Buffer,
    own: wgpu::BindGroup,
    room: [usize; 2],
}

pub(crate) struct Bodies {
    fps: f32,
    surface: Surface,
    prev_points: Vec<Point>,
    prev_fitted: bool,
    cloth: Vec<Face>,
    setup: Setup,
    uniform: Buffer,
    start: Buffer,
    end: Buffer,
    shells: Buffer,
    cover: Buffer,
    carry: Buffer,
    heads: Buffer,
    used: Buffer,
    fence: Option<Arc<Fence>>,
    watch: Buffer,
    groups: Buffer,
    /// Tables of the main bind group in order, without the lists.
    tables: Vec<Buffer>,
    /// Triangles where they are at the start of the frame and what they move in it,
    /// then the same for sharp edges and corners.
    trees: [Bvh; 4],
    kernels: Kernels,
    layout: wgpu::BindGroupLayout,
    planner: wgpu::BindGroup,
    edges: wgpu::BindGroup,
    /// Whether the trees are out of date in this frame.
    moving: bool,
    /// Whether they show the body where it is now.
    fitted: bool,
    /// Whether `prepare` must copy `end` into `start` (no new pose was uploaded).
    copy_end: bool,
    lists: Lists,
}

fn homogeneous(points: &[Point], border: &[bool]) -> Vec<V> {
    let at = points.iter().zip(border);
    at.map(|(p, &b)| [p[0], p[1], p[2], b as u32 as f32])
        .collect()
}

impl Bodies {
    pub fn new(core: &Core, config: &Config, cloth: &Assembly, bodies: &[Body]) -> Result<Self> {
        let ctx = &core.ctx;
        let n = core.vertices;
        let mut cover = vec![[0f32; 4]; n];
        let mut rest_edge = vec![0f32; n];
        let mut tri_rest = Vec::with_capacity(cloth.triangles.len());
        let mut reach = 0f32;
        for (t, face) in cloth.triangles.iter().enumerate() {
            let m = &cloth.materials[cloth.triangle_material[t] as usize];
            let corners = cloth.corners[t];
            let lens = [0, 1, 2].map(|k| corners[k].distance(corners[(k + 1) % 3]));
            let most = lens[0].max(lens[1]).max(lens[2]);
            tri_rest.push([lens[0], lens[1], lens[2], most]);
            reach = reach.max(most);
            for &i in face {
                let idx = i as usize;
                rest_edge[idx] = rest_edge[idx].max(most);
                let c = &mut cover[idx];
                c[0] = c[0].max(0.5 * m.thickness);
                c[1] += m.body_friction[0];
                c[2] += m.body_friction[1];
                c[3] += 1.;
            }
        }
        for (i, c) in cover.iter_mut().enumerate() {
            let held = cloth.pins[i] == 1.;
            let weight = if held { 0. } else { cloth.inverse_mass[i] };
            *c = [c[0], c[1] / c[3], c[2] / c[3], weight];
        }
        let cover_half = cover.iter().fold(0f32, |m, c| m.max(c[0]));
        let half = cover.iter().fold(f32::INFINITY, |m, c| m.min(c[0]));
        let min_body_gap = bodies
            .iter()
            .filter(|b| !b.triangles.is_empty())
            .fold(f32::INFINITY, |m, b| m.min(b.gap));
        let cover = gpu::upload(ctx, "cloth cover", &cover)?;
        let mut answers = vec![0; cloth.triangles.len()];
        for pair in sides(&cloth.triangles, |v| v).chunk_by(|a, b| a.edge == b.edge) {
            answers[pair[0].triangle] |= 1u32 << pair[0].k;
        }
        let corners: Vec<ClothTri> = cloth
            .triangles
            .iter()
            .zip(&answers)
            .zip(tri_rest)
            .map(|((&[a, b, c], &edges), rest)| ClothTri {
                ids: [a, b, c, edges],
                rest,
            })
            .collect();

        let surface = Surface::new(bodies, config.exterior_contact, &cloth.positions);
        let still = homogeneous(&surface.points, &surface.border);
        let start = gpu::upload(ctx, "body start", &still)?;
        let end = gpu::upload(ctx, "body end", &still)?;
        let ridges = gpu::upload(ctx, "body ridges", &surface.ridges)?;
        let spokes = gpu::upload(ctx, "body spokes", &surface.spokes)?;
        let shells = gpu::upload(ctx, "body shells", &surface.shells)?;
        let watch = vec![
            Watch {
                head: NONE,
                ..Watch::zeroed()
            };
            n
        ];
        let watch = gpu::upload(ctx, "body watch", &watch)?;
        let used = gpu::storage::<u32>(ctx, "body counts", 8, Usage::empty())?;
        let groups = gpu::storage::<u32>(ctx, "body groups", 16, Usage::INDIRECT)?;
        ctx.queue
            .write_buffer(&groups, 0, bytemuck::cast_slice(&[[0u32, 1, 1]; 5]));

        let motion = Motion::Frame {
            start: &start,
            end: &end,
            substeps: 0.,
        };
        let rounding = 1e-5;
        let faces: Vec<Face> = surface
            .triangles
            .iter()
            .map(|t| [t[0], t[1], t[2]])
            .collect();
        let points = &surface.points;
        let way = Motion::Way {
            start: &start,
            end: &end,
        };
        let boxes = Bvh::new(core, "body boxes", &faces, points, motion, rounding)?;
        let ways = Bvh::new(core, "body ways", &faces, points, way, rounding)?;
        let lines: Vec<Face> = surface
            .ridges
            .iter()
            .map(|r| {
                let b = if r.b == NONE { r.a } else { r.b };
                [r.a, b, b]
            })
            .collect();
        let data = include_str!("body_data.wgsl");
        let kept = [data, include_str!("body_kept.wgsl")].concat();
        let sharp_ones = |motion| {
            let keep = Keep {
                source: &kept,
                buffers: &[&ridges],
            };
            Bvh::filtered(core, "body ridges", &lines, points, motion, rounding, keep)
        };
        let (ridge_boxes, ridge_ways) = (sharp_ones(motion)?, sharp_ones(way)?);

        let mut lengths: Vec<f32> = (surface.ridges.iter())
            .filter(|r| r.b != NONE)
            .map(|r| [r.a, r.b].map(|v| Vec3::from(surface.points[v as usize])))
            .map(|[a, b]| a.distance(b))
            .collect();
        let middle = lengths.len() / 2;
        let grain = *lengths.select_nth_unstable_by(middle, f32::total_cmp).1;
        let setup = Setup {
            shells: surface.shells.len() as u32,
            links: 0,
            touches: 0,
            gap: bodies.iter().fold(0., |g, b| b.gap.max(g)),
            travel: 0.,
            recovery: 0.,
            layers: config.self_collision as u32,
            longest: reach,
            reach: cover_half,
            leaves: boxes.first_leaf,
            grain,
            turn: TURN,
            pad: 0,
        };
        let uniform = ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("body setup"),
            size: size_of::<Setup>() as u64,
            usage: Usage::UNIFORM | Usage::COPY_DST,
            mapped_at_creation: false,
        });
        let t_count = core.triangles;
        let mut heads_init = vec![0u32; 7 * n + t_count];
        heads_init[n..n + t_count].fill(NONE);
        for (i, &r) in rest_edge.iter().enumerate() {
            let bits = r.to_bits();
            heads_init[2 * n + t_count + i] = bits;
            heads_init[6 * n + t_count + i] = bits;
        }
        let heads = gpu::upload(ctx, "body planes of vertices", &heads_init)?;
        let carry = core.body_carry.clone();
        let sums = gpu::storage::<[u32; 24]>(ctx, "body pushes", n, Usage::empty())?;
        let triangles: Vec<[[u32; 4]; 2]> = (surface.triangles.iter())
            .zip(&surface.across)
            .map(|(&ids, &across)| [ids, across])
            .collect();
        let tables = vec![
            gpu::upload(ctx, "body triangles", &triangles)?,
            gpu::upload(ctx, "body fans", &surface.fans)?,
            shells.clone(),
            ridges.clone(),
            boxes.nodes.clone(),
            ways.nodes.clone(),
            ridge_boxes.nodes.clone(),
            ridge_ways.nodes.clone(),
            cover.clone(),
            gpu::upload(ctx, "cloth corners", &corners)?,
            watch.clone(),
            used.clone(),
            sums,
            carry.clone(),
            heads.clone(),
        ];
        let access = [
            &[Access::Uniform][..],
            &[Access::Read; 12],
            &[Access::Write; 9],
        ]
        .concat();
        let layout = gpu::layout(ctx, "cloth on bodies", &access, false);
        let source = [
            bvh::WGSL,
            include_str!("geometry.wgsl"),
            data,
            include_str!("body_planes.wgsl"),
            include_str!("body.wgsl"),
        ]
        .concat();
        let module = gpu::shader(ctx, "cloth on bodies", &source);
        let kernel = |entry| gpu::kernel(ctx, &module, entry, &core.layout, Some(&layout));
        let access = [&[Access::Uniform][..], &[Access::Write; 4]].concat();
        let plan_layout = gpu::layout(ctx, "body plan", &access, false);
        let source = [data, include_str!("body_plan.wgsl")].concat();
        let module = gpu::shader(ctx, "body plan", &source);
        let planned = |entry| gpu::kernel(ctx, &module, entry, &core.layout, Some(&plan_layout));
        let access = [Access::Read, Access::Write, Access::Read, Access::Uniform];
        let edge_layout = gpu::layout(ctx, "body edges", &access, false);
        let source = [data, include_str!("body_sharp.wgsl")].concat();
        let module = gpu::shader(ctx, "body edges", &source);
        let sharpen = gpu::kernel(ctx, &module, "sharpen", &core.layout, Some(&edge_layout));
        let sharpen_corners = gpu::kernel(
            ctx,
            &module,
            "sharpen_corners",
            &core.layout,
            Some(&edge_layout),
        );
        let edge_params = gpu::uniform(
            ctx,
            "body edge params",
            &EdgeParams {
                count: surface.ridges.len() as u32,
                reach_max: reach,
                min_gap: if min_body_gap.is_finite() {
                    min_body_gap + half
                } else {
                    half
                },
                pad: 0,
            },
        );
        let edges = gpu::bind(ctx, &edge_layout, &[&end, &ridges, &spokes, &edge_params]);
        let kernels = Kernels {
            sharpen,
            sharpen_corners,
            check: planned("check"),
            plan: planned("plan"),
            plan_heavy: planned("plan_heavy"),
            renew: kernel("renew"),
            reset_edges: kernel("reset_edges"),
            measure: kernel("measure"),
            seek: kernel("seek"),
            adopt: kernel("adopt"),
            brink: kernel("brink"),
            press: kernel("press"),
            brace: kernel("brace"),
            alloc_planes: kernel("alloc_planes"),
            scatter_planes: kernel("scatter_planes"),
            stop: kernel("stop"),
            stop_heavy: kernel("stop_heavy"),
            settle: kernel("settle"),
        };
        let planner = gpu::bind(
            ctx,
            &plan_layout,
            &[&uniform, &watch, &used, &groups, &heads],
        );
        let room = [2 * n, 8 * cloth.triangles.len()].map(|n| n.max(1024));
        let lists = Lists::new(core, &layout, &uniform, [&start, &end], &tables, room)?;
        let prev_points = surface.points.clone();
        Ok(Self {
            fps: config.fps,
            cloth: cloth.triangles.clone(),
            surface,
            prev_points,
            prev_fitted: false,
            setup,
            uniform,
            start,
            end,
            shells,
            cover,
            carry,
            heads,
            used,
            fence: None,
            watch,
            groups,
            tables,
            trees: [boxes, ways, ridge_boxes, ridge_ways],
            kernels,
            layout,
            planner,
            edges,
            moving: true,
            fitted: false,
            copy_end: false,
            lists,
        })
    }

    /// `way` holds the way of every vertex since the start of the substep, as speed
    /// and as repair.
    pub fn fence(&mut self, core: &Core, way: [Buffer; 2], cc_counts: Buffer) -> Arc<Fence> {
        let ctx = &core.ctx;
        let access = [
            Access::Read,
            Access::Write,
            Access::Read,
            Access::Write,
            Access::Write,
            Access::Read,
            Access::Read,
            Access::Read,
            Access::Read,
        ];
        let layout = gpu::layout(ctx, "body fence", &access, false);
        let source = [
            include_str!("body_data.wgsl"),
            include_str!("body_planes.wgsl"),
            include_str!("body_fence.wgsl"),
        ]
        .concat();
        let module = gpu::shader(ctx, "body fence", &source);
        let kernel = |entry| gpu::kernel(ctx, &module, entry, &core.layout, Some(&layout));
        let fence = Arc::new(Fence {
            fence: kernel("fence"),
            fence_heavy: kernel("fence_heavy"),
            release: kernel("release"),
            own: Mutex::new(self.fence_group(core, &layout, &way, &cc_counts)),
            layout,
            way,
            cc_counts,
            groups: self.groups.clone(),
        });
        self.fence = Some(fence.clone());
        fence
    }

    fn fence_group(
        &self,
        core: &Core,
        layout: &wgpu::BindGroupLayout,
        way: &[Buffer; 2],
        cc_counts: &Buffer,
    ) -> wgpu::BindGroup {
        let buffers = [
            &self.watch,
            &self.heads,
            &self.lists.planes,
            &way[0],
            &way[1],
            &self.cover,
            &self.carry,
            cc_counts,
            &self.used,
        ];
        gpu::bind(&core.ctx, layout, &buffers)
    }

    fn write_setup(&mut self, core: &Core) {
        let [links, touches] = self.lists.room.map(|n| n as u32);
        self.setup.links = links;
        self.setup.touches = touches;
        core.ctx
            .queue
            .write_buffer(&self.uniform, 0, bytemuck::bytes_of(&self.setup));
    }
}

impl Lists {
    fn new(
        core: &Core,
        layout: &wgpu::BindGroupLayout,
        uniform: &Buffer,
        path: [&Buffer; 2],
        tables: &[Buffer],
        room: [usize; 2],
    ) -> Result<Self> {
        let ctx = &core.ctx;
        let list = |label| gpu::storage::<Link>(ctx, label, room[0], Usage::empty());
        let links = list("body links")?;
        let fresh = list("body links found")?;
        let touches = gpu::storage::<[u32; 12]>(ctx, "body touches", room[1], Usage::empty())?;
        let plane_cap = room[1].saturating_mul(3).saturating_add(room[0]).max(1);
        let planes = gpu::storage::<V>(ctx, "body planes", plane_cap, Usage::empty())?;
        let mut buffers = vec![uniform, path[0], path[1]];
        buffers.extend(tables);
        buffers.extend([&links, &fresh, &touches, &planes]);
        Ok(Self {
            own: gpu::bind(ctx, layout, &buffers),
            kept: list("body links kept")?,
            links,
            planes,
            room,
        })
    }
}

impl Stage for Bodies {
    fn begin_frame(&mut self, core: &Core, frame: &Frame, dt: f32, _: f32) -> Result<()> {
        let ctx = &core.ctx;
        self.prev_points.copy_from_slice(&self.surface.points);
        self.prev_fitted = self.fitted;
        for s in &mut self.surface.shells {
            (s.lo, s.hi) = ([f32::INFINITY; 3], [f32::NEG_INFINITY; 3]);
        }
        for t in &self.surface.triangles {
            let s = &mut self.surface.shells[t[3] as usize];
            for &v in &t[..3] {
                let p = Vec3::from(self.surface.points[v as usize]);
                s.lo = p.min(s.lo.into()).into();
                s.hi = p.max(s.hi.into()).into();
            }
        }
        ctx.queue
            .write_buffer(&self.shells, 0, bytemuck::cast_slice(&self.surface.shells));
        let substeps = (1. / (self.fps * dt)).round();
        self.setup.travel = 0.;
        self.setup.recovery = 1. - (-dt / RECOVERY).exp();
        if !frame.bodies.is_empty() {
            // `queue.write_buffer` runs before the frame's command encoder, so
            // upload the previous pose into `start` directly instead of issuing
            // a separate submit to copy `end` -> `start` before overwriting `end`.
            let start = homogeneous(&self.surface.points, &self.surface.border);
            ctx.queue
                .write_buffer(&self.start, 0, bytemuck::cast_slice(&start));
            let far = self.surface.points.iter().zip(frame.bodies);
            let far = far.map(|(&a, &b)| Vec3::from(a).distance_squared(b.into()));
            self.setup.travel = far.fold(0., f32::max).sqrt() / substeps;
            self.surface.points.copy_from_slice(frame.bodies);
            let end = homogeneous(frame.bodies, &self.surface.border);
            ctx.queue
                .write_buffer(&self.end, 0, bytemuck::cast_slice(&end));
            self.copy_end = false;
        } else {
            self.copy_end = true;
        }
        self.moving = self.setup.travel > 0. || !self.fitted;
        self.fitted = self.setup.travel == 0.;
        self.write_setup(core);
        Ok(())
    }

    fn prepare(&self, encoder: &mut wgpu::CommandEncoder) {
        if self.copy_end {
            encoder.copy_buffer_to_buffer(&self.end, 0, &self.start, 0, self.end.size());
        }
        let links = &self.lists.links;
        encoder.copy_buffer_to_buffer(links, 0, &self.lists.kept, 0, links.size());
    }

    fn encode(&self, core: &Core, pass: &mut ComputePass<'_>, tick: Tick) {
        let k = &self.kernels;
        let (vertices, triangles) = (core.vertices, core.triangles);
        let searching = tick.index == 0;
        if searching && self.moving {
            pass.set_bind_group(1, &self.edges, &[]);
            pass.set_pipeline(&k.sharpen);
            core.dispatch(pass, self.surface.ridges.len(), 64);
            pass.set_pipeline(&k.sharpen_corners);
            core.dispatch(pass, self.surface.ridges.len(), 64);
            self.trees.iter().for_each(|t| t.encode(core, pass));
        }
        if !searching {
            pass.set_bind_group(1, &self.planner, &[]);
            pass.set_pipeline(&k.check);
            core.dispatch(pass, vertices, 256);
        }
        pass.set_bind_group(1, &self.lists.own, &[]);
        let turn = tick.index.is_multiple_of(TURN);
        if turn {
            pass.set_pipeline(&k.renew);
            pass.dispatch_workgroups(1, 1, 1);
        }
        if searching {
            pass.set_pipeline(&k.reset_edges);
            core.dispatch(pass, vertices, 256);
            pass.set_pipeline(&k.measure);
            core.dispatch(pass, triangles, 256);
        }
        for (kernel, items, group, offset, all) in [
            (&k.seek, vertices, 64, 12, searching),
            (&k.adopt, vertices, 64, 12, searching),
            (&k.brink, triangles, 64, 24, turn),
        ] {
            pass.set_pipeline(kernel);
            if all {
                core.dispatch(pass, items, group);
            } else {
                pass.dispatch_workgroups_indirect(&self.groups, offset);
            }
        }
        pass.set_bind_group(1, &self.planner, &[]);
        pass.set_pipeline(&k.plan);
        pass.dispatch_workgroups(1, 1, 1);
        pass.set_bind_group(1, &self.lists.own, &[]);
        pass.set_pipeline(&k.press);
        pass.dispatch_workgroups_indirect(&self.groups, 36);
        pass.set_pipeline(&k.settle);
        core.dispatch(pass, vertices, 64);
        pass.set_pipeline(&k.brace);
        pass.dispatch_workgroups_indirect(&self.groups, 36);
        pass.set_pipeline(&k.alloc_planes);
        core.dispatch(pass, vertices, 256);
        pass.set_pipeline(&k.scatter_planes);
        pass.dispatch_workgroups_indirect(&self.groups, 36);
        pass.set_bind_group(1, &self.planner, &[]);
        pass.set_pipeline(&k.plan_heavy);
        pass.dispatch_workgroups(1, 1, 1);
        pass.set_bind_group(1, &self.lists.own, &[]);
        pass.set_pipeline(&k.stop);
        core.dispatch(pass, vertices, 64);
        pass.set_pipeline(&k.stop_heavy);
        pass.dispatch_workgroups_indirect(&self.groups, 48);
    }

    fn state(&self) -> Vec<&Buffer> {
        vec![&self.watch, &self.carry]
    }

    /// Sewn vertices take the links of all vertices they were made of.
    fn resume(&mut self, core: &Core, before: &dyn Stage) -> Result<()> {
        let before: &dyn Any = before;
        let before = before
            .downcast_ref::<Self>()
            .filter(|b| b.cloth.len() == self.cloth.len())
            .ok_or("the body stage lost its state where a seam closed")?;
        let read = |e: ba_fluid_gpu::error::FluidError| e.to_string();
        let ctx = &core.ctx;
        let old_n = before.watch.size() as usize / size_of::<Watch>();
        let old: Vec<Watch> = ctx.read_buffer_typed(&before.watch, old_n).map_err(read)?;
        let links: Vec<Link> = ctx
            .read_buffer_typed(&before.lists.links, before.lists.room[0])
            .map_err(read)?;
        let mut watch = vec![
            Watch {
                head: NONE,
                ..Watch::zeroed()
            };
            core.vertices
        ];
        let mut moved = vec![];
        let mut done = vec![false; old_n];
        let corners = before
            .cloth
            .iter()
            .flatten()
            .zip(self.cloth.iter().flatten());
        for (&from, &to) in corners {
            if std::mem::replace(&mut done[from as usize], true) {
                continue;
            }
            let mut l = old[from as usize].head;
            while l != NONE {
                let mut link = links[l as usize];
                l = std::mem::replace(&mut link.next, watch[to as usize].head);
                watch[to as usize].head = moved.len() as u32;
                moved.push(link);
            }
        }
        if moved.len() > self.lists.room[0] {
            let room = [moved.len(), self.lists.room[1]];
            self.set_room(core, room)?;
        }
        ctx.queue
            .write_buffer(&self.watch, 0, bytemuck::cast_slice(&watch));
        ctx.queue
            .write_buffer(&self.lists.links, 0, bytemuck::cast_slice(&moved));
        Ok(())
    }

    fn grow(&mut self, core: &Core, status: &[u32]) -> Result<bool> {
        let needed = [STATUS_BODY_LINKS, STATUS_BODY_TOUCHES].map(|k| status[k] as usize);
        let room = [0, 1].map(|k| {
            let now = self.lists.room[k];
            if needed[k] > now {
                now.saturating_mul(2).max(needed[k].saturating_mul(2))
            } else {
                now
            }
        });
        let grew = room != self.lists.room;
        let kept = self.lists.kept.clone();
        if grew {
            self.set_room(core, room)?;
        }
        // The frame runs again whichever stage had to grow.
        let ctx = &core.ctx;
        let mut encoder = ctx.device.create_command_encoder(&Default::default());
        for to in [&self.lists.links, &self.lists.kept] {
            if *to != kept {
                encoder.copy_buffer_to_buffer(&kept, 0, to, 0, kept.size());
            }
        }
        ctx.queue.submit([encoder.finish()]);
        self.write_setup(core);
        Ok(grew)
    }

    fn rollback(&mut self, core: &Core) {
        self.surface.points.copy_from_slice(&self.prev_points);
        self.fitted = false;
        let _ = self.prev_fitted;
        let end = homogeneous(&self.surface.points, &self.surface.border);
        let ctx = &core.ctx;
        ctx.queue
            .write_buffer(&self.end, 0, bytemuck::cast_slice(&end));
        let mut encoder = ctx.device.create_command_encoder(&Default::default());
        let len = self.lists.kept.size().min(self.lists.links.size());
        encoder.copy_buffer_to_buffer(&self.lists.kept, 0, &self.lists.links, 0, len);
        ctx.queue.submit([encoder.finish()]);
    }
}

impl Bodies {
    fn set_room(&mut self, core: &Core, room: [usize; 2]) -> Result<()> {
        let path = [&self.start, &self.end];
        self.lists = Lists::new(core, &self.layout, &self.uniform, path, &self.tables, room)?;
        if let Some(fence) = &self.fence {
            *fence.own.lock().unwrap() =
                self.fence_group(core, &fence.layout, &fence.way, &fence.cc_counts);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::super::measure::{crossings, penetration};
    use super::super::testing::{cotton, sheet};
    use super::super::{Garment, Simulation};
    use super::*;
    use glam::Quat;
    use std::f32::consts::{PI, TAU};
    use std::slice::from_ref;

    type Mesh = (Vec<Point>, Vec<Face>);

    fn gpu() -> bool {
        ba_fluid_gpu::gpu_context::gpu_available()
    }

    fn body(mesh: Mesh, gap: f32) -> Body {
        Body {
            name: "body".into(),
            positions: mesh.0,
            triangles: mesh.1,
            friction: 1.,
            gap,
        }
    }

    /// Closed tube along Z with `profile` rings of radius and height from one tip
    /// to the other.
    fn lathe(profile: &[[f32; 2]], around: usize) -> Mesh {
        let last = profile.len() - 1;
        let mut points = vec![[0., 0., profile[0][1]]];
        for &[r, z] in &profile[1..last] {
            for k in 0..around {
                let a = TAU * k as f32 / around as f32;
                points.push([r * a.cos(), r * a.sin(), z]);
            }
        }
        points.push([0., 0., profile[last][1]]);
        let ring = |j: usize, k: usize| (1 + j * around + k % around) as u32;
        let top = points.len() as u32 - 1;
        let mut faces = vec![];
        for k in 0..around {
            faces.push([0, ring(0, k + 1), ring(0, k)]);
            for j in 0..last - 2 {
                let [a, b] = [ring(j, k), ring(j, k + 1)];
                let [c, d] = [ring(j + 1, k + 1), ring(j + 1, k)];
                faces.extend([[a, b, c], [a, c, d]]);
            }
            faces.push([ring(last - 2, k), ring(last - 2, k + 1), top]);
        }
        (points, faces)
    }

    fn ball(r: f32, rings: usize) -> Mesh {
        let profile: Vec<_> = (0..=rings)
            .map(|j| {
                let a = PI * j as f32 / rings as f32;
                [r * a.sin(), -r * a.cos()]
            })
            .collect();
        lathe(&profile, 2 * rings)
    }

    fn capsule(r: f32, length: f32, rings: usize) -> Mesh {
        let half = rings / 2;
        let arc = |j: usize, z: f32| {
            let a = PI * j as f32 / (2 * half) as f32;
            [r * a.sin(), z - r * a.cos()]
        };
        let steps = (length / (PI * r / rings as f32)).ceil() as usize;
        let mut profile: Vec<_> = (0..=half).map(|j| arc(j, -0.5 * length)).collect();
        profile.extend((1..steps).map(|k| [r, (k as f32 / steps as f32 - 0.5) * length]));
        profile.extend((half..=2 * half).map(|j| arc(j, 0.5 * length)));
        lathe(&profile, 2 * rings)
    }

    fn block(size: Point) -> Mesh {
        let at = |i: usize| [i & 1, i >> 1 & 1, i >> 2 & 1];
        let points = (0..8)
            .map(|i| std::array::from_fn(|k| (at(i)[k] as f32 - 0.5) * size[k]))
            .collect();
        let quads = [
            [0, 2, 3, 1],
            [4, 5, 7, 6],
            [0, 1, 5, 4],
            [2, 6, 7, 3],
            [0, 4, 6, 2],
            [1, 3, 7, 5],
        ];
        let faces = quads
            .iter()
            .flat_map(|&[a, b, c, d]| [[a, b, c], [a, c, d]])
            .collect();
        (points, faces)
    }

    #[test]
    fn reversed_solid_is_distinct_from_a_room_and_an_open_sheet() {
        let mut cube = block([1.; 3]);
        for tri in &mut cube.1 {
            tri.swap(1, 2);
        }
        let bodies = [body(cube, 0.)];
        for exterior in [true, false] {
            let room = Surface::new(&bodies, exterior, &[[0.; 3]]);
            assert_eq!(room.shells[0].solid, 0);
            let slab = Surface::new(&bodies, exterior, &[[2., 0., 0.]]);
            assert_eq!(slab.shells[0].solid, 1);
            assert_eq!(slab.triangles[0], [0, 2, 3, 0]);
        }
        let open = [body(sheet(2, 2, [1., 1.], 0.), 0.)];
        assert_eq!(Surface::new(&open, false, &[[0.; 3]]).shells[0].solid, 0);
        assert_eq!(Surface::new(&open, true, &[[0.; 3]]).shells[0].solid, 2);
    }

    fn place(mesh: &mut Mesh, f: impl Fn(Vec3) -> Vec3) {
        for p in &mut mesh.0 {
            *p = f((*p).into()).into();
        }
    }

    /// One run with the exact check after every frame.
    struct Shot {
        sim: Simulation,
        garment: Garment,
        body: Body,
        points: Vec<Point>,
        speed: f32,
    }

    impl Shot {
        fn new(garment: Garment, body: Body) -> Self {
            Self::with(Config::default(), garment, body)
        }

        fn with(config: Config, garment: Garment, body: Body) -> Self {
            Self {
                sim: Simulation::new(config, from_ref(&garment), from_ref(&body)).unwrap(),
                points: garment.positions.clone(),
                garment,
                body,
                speed: 0.,
            }
        }

        fn step(&mut self, body: Option<Vec<Point>>) {
            if let Some(points) = body {
                self.body.positions = points;
            }
            let frame = Frame {
                bodies: &self.body.positions,
                ..Frame::default()
            };
            let next = self.sim.advance(&frame).unwrap();
            let way = next.iter().zip(&self.points);
            let way = way.map(|(&a, &b)| Vec3::from(a).distance_squared(b.into()));
            self.speed = (way.sum::<f32>() / next.len() as f32).sqrt() * 24.;
            self.points = next;
        }

        /// Vertices inside, edges through, triangles crossing the body.
        fn through(&self) -> [usize; 3] {
            let (faces, body) = (&self.garment.triangles, &self.body);
            let p = penetration(&self.points, faces, &body.positions, &body.triangles).unwrap();
            [p.vertices.len(), p.edges.len(), p.triangles.len()]
        }

        fn clear(&self, when: usize) {
            assert_eq!(self.through(), [0; 3], "frame {when}");
        }
    }

    fn cloth(nx: usize, ny: usize, size: [f32; 2], z: f32) -> Garment {
        let (points, faces) = sheet(nx, ny, size, z);
        Garment::new("sheet", points, faces, cotton())
    }

    #[test]
    fn friction_holds_below_its_angle_and_slides_right_above_it() {
        if !gpu() {
            return;
        }
        // Static 0.4 holds up to 21.8 degrees, kinetic 0.3 slows a slide. The plate
        // itself moves at a steady speed, which must not matter.
        for (degrees, speed) in [(15f32, 0.), (21., 1.), (23., 0.), (35., 1.)] {
            let a = degrees.to_radians();
            let config = Config {
                gravity: [9.81 * a.sin(), 0., -9.81 * a.cos()],
                air_density: 0.,
                ..Config::default()
            };
            let mut plate = block([20., 4., 0.1]);
            place(&mut plate, |p| p - Vec3::Z * 0.05);
            let still = plate.0.clone();
            let gap = 0.001;
            let garment = cloth(12, 12, [0.3, 0.3], gap + 0.0002);
            let mut shot = Shot::with(config, garment, body(plate, gap));
            let start = shot.points.clone();
            shot.sim
                .set_velocity(&vec![[0., speed, 0., 0.]; start.len()]);
            for f in 1..=24 {
                let way = Vec3::Y * speed * f as f32 / 24.;
                let at = still.iter().map(|&p| (Vec3::from(p) + way).into());
                shot.step(Some(at.collect()));
            }
            let way = Vec3::Y * speed;
            let went: Vec<Vec3> = (shot.points.iter().zip(&start))
                .map(|(&a, &b)| Vec3::from(a) - Vec3::from(b) - way)
                .collect();
            let mean = went.iter().map(|w| w.x).sum::<f32>() / start.len() as f32;
            let most = went.iter().map(|w| w.length()).fold(0., f32::max);
            println!("{degrees} degrees: {:.4} mm in 1 s", mean * 1e3);
            if degrees > 21.8 {
                let expected = 0.5 * 9.81 * (a.sin() - 0.3 * a.cos()) * (1. + 1. / 960.);
                assert!((mean / expected - 1.).abs() < 0.01, "{mean} {expected}");
            } else {
                assert!(most < 2e-5, "{most}");
            }
            shot.clear(24);
        }
    }

    #[test]
    fn a_sheet_drapes_over_a_ball_an_edge_and_a_spike() {
        if !gpu() {
            return;
        }
        let mut table = block([0.4, 1., 0.3]);
        place(&mut table, |p| p + Vec3::new(-0.05, 0., -0.15));
        let mut spike = lathe(&[[0., -0.4], [0.12, -0.4], [0.06, -0.2], [0., 0.]], 24);
        place(&mut spike, |p| p + Vec3::new(0.011, 0.007, 0.));
        let bodies = [("ball", ball(0.15, 24)), ("table", table), ("spike", spike)];
        for (name, mesh) in bodies {
            let top = mesh.0.iter().fold(f32::MIN, |m, p| m.max(p[2]));
            let garment = cloth(40, 40, [0.6, 0.6], top + 0.05);
            let mut shot = Shot::new(garment, body(mesh, 0.001));
            for f in 0..96 {
                shot.step(None);
                shot.clear(f);
            }
            println!("{name}: {:.2} mm/s", shot.speed * 1e3);
            assert!(shot.speed < 0.03, "{name} {}", shot.speed);
        }
    }

    /// A sheet hanging from its top edge in the XZ plane.
    fn curtain(n: usize, size: f32) -> Garment {
        let (mut points, faces) = sheet(n, n, [size, size], 0.);
        for p in &mut points {
            *p = [p[0], 0., p[1]];
        }
        let mut garment = Garment::new("curtain", points, faces, cotton());
        garment.pins = vec![0.; garment.positions.len()];
        garment.pins[n * (n + 1)..].fill(1.);
        garment
    }

    #[test]
    fn a_limb_at_twelve_metres_per_second_takes_the_sheet_along() {
        if !gpu() {
            return;
        }
        let limb = capsule(0.04, 0.5, 12);
        let at = |t: f32| {
            // Swings around a shoulder above the sheet, 12 m/s at the hand.
            let angle = (12. / 0.6 * t - 1.4).min(1.4);
            let turn = Quat::from_rotation_x(angle);
            let place = |p: &Point| turn * (Vec3::from(*p) - Vec3::Z * 0.35) + Vec3::Z * 0.35;
            let points = limb.0.iter().map(|p| place(p).into());
            points.collect::<Vec<Point>>()
        };
        let mut shot = Shot::new(curtain(40, 0.8), body((at(0.), limb.1.clone()), 0.001));
        for f in 1..=72 {
            shot.step(Some(at(f as f32 / 24.)));
            shot.clear(f);
        }
        println!("limb: {:.2} mm/s", shot.speed * 1e3);
    }

    #[test]
    fn a_blade_never_gets_through_a_sheet() {
        if !gpu() {
            return;
        }
        // 1 mm thin and 15 m/s fast: 16 times its thickness in a substep.
        for kind in ["closed", "inside out", "open"] {
            let mut blade = block([0.5, 0.2, 0.001]);
            match kind {
                "closed" => blade.1.iter_mut().for_each(|f| f.swap(1, 2)),
                "open" => blade.1.truncate(2),
                _ => {}
            }
            // Trading two axes turns the faces round.
            place(&mut blade, |p| Vec3::new(p.x, p.z - 0.3, p.y - 0.05));
            let at = |t: f32| {
                let way = Vec3::Y * (15. * t).min(0.55);
                let points = blade.0.iter().map(|&p| (Vec3::from(p) + way).into());
                points.collect::<Vec<Point>>()
            };
            let mut shot = Shot::new(curtain(30, 0.8), body(blade.clone(), 0.001));
            for f in 1..=24 {
                shot.step(Some(at(f as f32 / 24.)));
                // An open plate has no inside, so count any triangles that meet.
                let mut all = shot.points.clone();
                all.extend(&shot.body.positions);
                let mut faces = shot.garment.triangles.clone();
                let (cloth, n) = (faces.len() as u32, shot.points.len() as u32);
                faces.extend(shot.body.triangles.iter().map(|f| f.map(|v| v + n)));
                let mut meet = crossings(&all, &faces, &[]);
                meet.retain(|p| p[0] < cloth && p[1] >= cloth);
                assert!(meet.is_empty(), "{kind} frame {f}: {meet:?}");
            }
            let pushed = shot.points.iter().filter(|p| p[1] > 0.2).count();
            assert!(pushed > 100, "{pushed}");
        }
    }

    #[test]
    fn cloth_between_closing_limbs_stays_calm_and_comes_out_clean() {
        if !gpu() {
            return;
        }
        let limb = capsule(0.04, 0.5, 16);
        let count = limb.0.len() as u32;
        let mut faces = limb.1.clone();
        faces.extend(limb.1.iter().map(|f| f.map(|v| v + count)));
        // Free space between the limbs: open, then 8 mm into each other as in many
        // animated armpits, then open again.
        let space = |f: usize| match f {
            0..12 => 0.06 - 0.068 * f as f32 / 12.,
            12..48 => -0.008,
            48..60 => -0.008 + 0.068 * (f - 48) as f32 / 12.,
            _ => 0.06,
        };
        let at = |f: usize| {
            let side = |y: f32| {
                limb.0.iter().map(move |&p| {
                    (Quat::from_rotation_y(1.2) * Vec3::from(p) + Vec3::Y * y).into()
                })
            };
            let y = 0.04 + 0.5 * space(f);
            side(-y).chain(side(y)).collect::<Vec<Point>>()
        };
        let mut shot = Shot::new(curtain(60, 0.8), body((at(0), faces), 0.001));
        let axis = Quat::from_rotation_y(1.2) * Vec3::Z;
        let (mut fastest, mut held) = (0f32, 0);
        for f in 1..=84 {
            let before = shot.points.clone();
            shot.step(Some(at(f)));
            if space(f) > 0.004 {
                shot.clear(f);
            }
            if !(24..=48).contains(&f) {
                continue;
            }
            for (&a, &b) in shot.points.iter().zip(&before) {
                let a = Vec3::from(a);
                let to = |y: f32| (a - axis * a.dot(axis) - Vec3::Y * y).length();
                let y = 0.04 + 0.5 * space(f);
                if to(y).max(to(-y)) < 0.0411 && a.dot(axis).abs() < 0.25 {
                    held += 1;
                    let v = a.distance(b.into()) * 24.;
                    fastest = fastest.max(v);
                }
            }
        }
        println!("pinched {}: at most {:.2} mm/s", held / 25, fastest * 1e3);
        assert!(held > 500);
        assert!(fastest < 0.005, "{fastest}");
    }

    #[test]
    fn cloth_that_starts_partly_inside_comes_out_without_a_jump() {
        if !gpu() {
            return;
        }
        let config = Config {
            gravity: [0.; 3],
            ..Config::default()
        };
        // The sheet cuts off a cap of the ball, 4 cm deep in the middle.
        let garment = cloth(40, 40, [0.5, 0.5], 0.11);
        let mut shot = Shot::with(config, garment, body(ball(0.15, 24), 0.001));
        assert!(shot.through()[0] > 50);
        for f in 1..=48 {
            let before = shot.points.clone();
            shot.step(None);
            let way = shot.points.iter().zip(&before);
            let way = way.map(|(&a, &b)| Vec3::from(a).distance(b.into()) * 24.);
            let fastest = way.fold(0., f32::max);
            assert!(fastest < 1., "frame {f} {fastest}");
            if f > 6 {
                shot.clear(f);
            }
        }
        println!("freed: {:.2} mm/s", shot.speed * 1e3);
    }

    /// A torso with a waist, in frame `f` of a dance.
    fn torso(rings: usize, around: usize, f: f32, sway: f32) -> Mesh {
        let profile: Vec<[f32; 2]> = (0..=rings)
            .map(|j| {
                let s = j as f32 / rings as f32;
                let waist = 0.13 - 0.03 * (-((s - 0.5) / 0.15).powi(2)).exp();
                [waist * (1. - (2. * s - 1.).powi(8)).max(0.).sqrt(), s * 0.6]
            })
            .collect();
        let mut mesh = lathe(&profile, around);
        let t = f / 24.;
        let swing = (t * 3.).min(1.);
        let bend = sway * 1.1 * swing * (t * 4.).sin();
        let twist = sway * 0.6 * swing * (t * 2.6).sin();
        place(&mut mesh, |p| {
            // Turns by equal steps over 20 cm around the waist.
            let s = ((p.z - 0.2) / 0.2).clamp(0., 1.);
            let mut spine = Vec3::Z * p.z.min(0.2);
            let steps = 16;
            let up = |a: f32| Vec3::new(0., -(bend * a).sin(), (bend * a).cos());
            for k in 0..steps {
                let a = s * (k as f32 + 0.5) / steps as f32;
                spine += up(a) * (s * 0.2 / steps as f32);
            }
            spine += up(s) * (p.z - 0.4).max(0.);
            let turn = Quat::from_rotation_x(bend * s) * Quat::from_rotation_z(twist * s);
            spine + turn * Vec3::new(1.3 * p.x, 0.9 * p.y, 0.)
        });
        mesh
    }

    fn sleeve(n: u32, rows: u32, size: [f32; 2]) -> Garment {
        let mut points = vec![];
        for j in 0..=rows {
            for k in 0..n {
                let a = TAU * k as f32 / n as f32;
                let z = 0.14 + 0.34 * j as f32 / rows as f32;
                points.push([size[0] * a.cos(), size[1] * a.sin(), z]);
            }
        }
        let mut faces = vec![];
        for j in 0..rows {
            for k in 0..n {
                let id = |j: u32, k: u32| j * n + k % n;
                let [a, b, c, d] = [id(j, k), id(j, k + 1), id(j + 1, k + 1), id(j + 1, k)];
                faces.extend([[a, b, c], [a, c, d]]);
            }
        }
        Garment::new("sleeve", points, faces, cotton())
    }

    #[test]
    fn a_sleeve_stays_outside_a_bending_and_twisting_torso() {
        if !gpu() {
            return;
        }
        let run = |self_collision| {
            let config = Config {
                self_collision,
                ..Config::default()
            };
            let garment = sleeve(72, 34, [0.19, 0.135]);
            let mut shot = Shot::with(config, garment, body(torso(48, 48, 0., 1.), 0.002));
            if !self_collision {
                // Bodies answer for themselves here, not for the tension solver.
                shot.sim.drop_stage("Tension");
            }
            for f in 1..=96 {
                shot.step(Some(torso(48, 48, f as f32, 1.).0));
                shot.clear(f);
            }
            shot.points
        };
        for self_collision in [true, false] {
            let a = run(self_collision);
            let b = run(self_collision);
            let a_bytes: &[u8] = bytemuck::cast_slice(&a);
            let b_bytes: &[u8] = bytemuck::cast_slice(&b);
            assert!(
                a_bytes == b_bytes,
                "two 96-frame runs differ (self_collision={self_collision})"
            );
        }
    }

    /// Prints the cost of a large moving body in a large garment. Needs
    /// `BA_CLOTH_TIMINGS`.
    #[test]
    #[ignore = "a measurement"]
    fn cost_of_a_large_body() {
        for (rings, around, n, rows) in [(224, 224, 364, 137), (100, 100, 364, 137)] {
            let config = Config {
                substeps: Some(40),
                self_collision: false,
                gravity: [0.; 3],
                ..Config::default()
            };
            let torso_at = |f: f32| torso(rings, around, f, 0.4);
            // Snug and weightless, so that most of it stays on the body.
            let garment = sleeve(n, rows, [0.172, 0.1195]);
            let mut shot = Shot::with(config, garment, body(torso_at(0.), 0.002));

            let sizes = [shot.garment.triangles.len(), shot.body.triangles.len()];
            println!("{sizes:?} triangles on {}", shot.sim.adapter());
            for f in 1..=48 {
                let start = std::time::Instant::now();
                shot.step(Some(torso_at(f as f32).0));
                let total = start.elapsed().as_secs_f32() * 1e3;
                if f % 8 == 0 {
                    let parts = shot.sim.costs().unwrap();
                    let all: f32 = parts.iter().map(|p| p.ms).sum();
                    let own = parts.iter().find(|p| p.name == "Bodies");
                    let own = own.map_or(0., |p| p.ms);
                    println!("frame {f}: bodies {own:.2} ms, all {all:.1} ms, whole {total:.1} ms");
                }
            }
            shot.clear(48);
        }
    }
}
