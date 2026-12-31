//! Tension, compression and shear over long distances. A sweep over the mesh
//! carries a pull only a few edges far, so on its own it lets a large cloth sag
//! and creep. Here the stress in the cloth is first found on a few nodes, with
//! smooth weights in between, and the triangles start from there.
//!
//! Only stress passes between the levels, never a movement. The vertices then
//! move by that stress in the threads around them, just as they do in
//! `Membrane`. So however rough the guess, it is a pull along threads: it keeps
//! linear and angular momentum and does no work on cloth that folds without
//! strain. (Moving vertices with the nodes instead feeds waves and folds.)
use super::Frame;
use super::assembly::Assembly;
use super::gpu::ComputePass;
use super::gpu::{self, Access};
use super::membrane::Fabric;
use super::sim::{Core, Stage, Tick, V};
use crate::{Face, Result};
use bytemuck::{Pod, Zeroable};
use glam::{Mat2, Mat3, Vec2, Vec3};
use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap};
use std::f32::consts::PI;
use wgpu::{Buffer, BufferUsages as Usage};

/// Distance between the nodes of the finest level in edges, and how much larger
/// it gets per level.
pub(super) const SPACING: f32 = 5.;
const GROWTH: f32 = 6.;
/// Smoothing passes that turn the areas of the nodes into weights.
const SMOOTHING: usize = 5;
/// Most nodes of the coarsest level, which is solved in one workgroup.
const ROOM: usize = 100;
/// Steps on the coarsest level, a power of two, and the spread of eigenvalues that
/// they cover.
const STEPS: usize = 4;
const SPREAD: f64 = 30.;
/// Steps on every other level. They are left the waves that the level above it
/// cannot see.
const EASES: usize = 3;
const WAVES: f64 = 16.;
const NONE: u32 = u32::MAX;

/// Smallest turn between two frames.
fn wrap(angle: f32) -> f32 {
    angle - 2. * PI * (angle / (2. * PI)).round()
}

/// Turns strain (warp, weft, shear) into a frame turned by `angle`. Stress turns
/// back by its transpose.
fn turning(angle: f32) -> Mat3 {
    if angle == 0. {
        return Mat3::IDENTITY;
    }
    let (sin, cos) = (2. * angle).sin_cos();
    let turned = |v: Vec3| {
        let (mean, apart, across) = (0.5 * (v.y + v.x), 0.5 * (v.y - v.x), v.z * 0.5);
        let (d, o) = (apart * cos - across * sin, apart * sin + across * cos);
        Vec3::new(mean - d, mean + d, 2. * o)
    };
    Mat3::from_cols(turned(Vec3::X), turned(Vec3::Y), turned(Vec3::Z))
}

/// Rest corners with the same winding everywhere: a mirrored panel is seen from
/// its other side.
pub(crate) fn corners(cloth: &Assembly) -> Vec<[Vec2; 3]> {
    cloth.corners.iter().map(upright).collect()
}

pub(crate) fn upright(c: &[Vec2; 3]) -> [Vec2; 3] {
    let mirrored = (c[1] - c[0]).perp_dot(c[2] - c[0]) < 0.;
    c.map(|p| if mirrored { Vec2::new(-p.x, p.y) } else { p })
}

pub(crate) fn gradients(corners: &[Vec2; 3]) -> V {
    let [a, b, c] = *corners;
    let inverse = Mat2::from_cols(b - a, c - a).inverse().transpose();
    [
        inverse.x_axis.x,
        inverse.x_axis.y,
        inverse.y_axis.x,
        inverse.y_axis.y,
    ]
}

/// Lists one after the other.
struct Lists<T> {
    starts: Vec<u32>,
    entries: Vec<T>,
}

impl<T: Copy> Lists<T> {
    /// By key, in the order of `items`.
    fn group(n: usize, items: &[(u32, T)]) -> Self {
        let mut starts = vec![0; n + 1];
        for (key, _) in items {
            starts[*key as usize + 1] += 1;
        }
        for i in 0..n {
            starts[i + 1] += starts[i];
        }
        let mut entries: Vec<T> = items.iter().map(|i| i.1).collect();
        let mut next = starts.clone();
        for (key, item) in items {
            entries[next[*key as usize] as usize] = *item;
            next[*key as usize] += 1;
        }
        Self { starts, entries }
    }

    fn len(&self) -> usize {
        self.starts.len() - 1
    }

    fn row(&self, i: usize) -> &[T] {
        &self.entries[self.starts[i] as usize..self.starts[i + 1] as usize]
    }
}

struct Heap(BinaryHeap<Reverse<(u32, u32)>>);

impl Heap {
    // Bits of positive floats sort like the floats.
    fn push(&mut self, d: f32, i: u32) {
        self.0.push(Reverse((d.to_bits(), i)));
    }
    fn pop(&mut self) -> Option<(f32, u32)> {
        let Reverse((bits, i)) = self.0.pop()?;
        Some((f32::from_bits(bits), i))
    }
}

/// The mesh at rest.
struct Surface {
    flat: Vec<[Vec2; 3]>,
    /// Neighbours of a vertex and their distance in edges.
    links: Lists<(u32, f32)>,
    /// Triangles at a vertex.
    fans: Lists<u32>,
    /// Triangle over the edge opposite to each corner, and the turn from its frame.
    across: Vec<[(u32, f32); 3]>,
    /// A triangle at each vertex, whose frame the vertex uses.
    home: Vec<u32>,
}

/// How a vertex or node follows the nodes of the level above.
#[derive(Clone, Copy)]
struct Share {
    node: u32,
    weight: f32,
    /// Turn from the frame of the node.
    turn: f32,
}

struct Level {
    /// Vertex of each node.
    seats: Vec<u32>,
    /// Per vertex on the finest level, per node of the finer level above it.
    shares: Lists<Share>,
    /// Strain at a node by stress at another, in their frames.
    response: Lists<(u32, Mat3)>,
    /// Inverse stiffness times area.
    give: Vec<Mat3>,
}

impl Surface {
    fn new(cloth: &Assembly) -> Self {
        let n = cloth.positions.len();
        let flat = corners(cloth);
        let mut home = vec![NONE; n];
        let mut fans = Vec::with_capacity(3 * flat.len());
        // Edge, triangle and the corner opposite.
        let mut sides: Vec<([u32; 2], u32, usize)> = Vec::with_capacity(3 * flat.len());
        for (t, f) in (0u32..).zip(&cloth.triangles) {
            if cloth.thread_tri.get(t as usize).copied().unwrap_or(false) { continue; }
            for k in 0..3 {
                let [a, b] = [f[(k + 1) % 3], f[(k + 2) % 3]];
                sides.push(([a.min(b), a.max(b)], t, k));
                fans.push((f[k], t));
                home[f[k] as usize] = home[f[k] as usize].min(t);
            }
        }
        sides.sort_unstable();
        let along = |&([a, _], t, k): &([u32; 2], u32, usize)| {
            let (c, f) = (&flat[t as usize], &cloth.triangles[t as usize]);
            let (i, j) = ((k + 1) % 3, (k + 2) % 3);
            if f[i] == a { c[j] - c[i] } else { c[i] - c[j] }
        };
        let mut across = vec![[(NONE, 0.); 3]; flat.len()];
        let mut scale = vec![(0f32, 0f32); n];
        for same in sides.chunk_by(|a, b| a.0 == b.0) {
            for i in same[0].0 {
                scale[i as usize].0 += along(&same[0]).length();
                scale[i as usize].1 += 1.;
            }
            // Where three or more panels meet each leads on to the next.
            if same.len() > 1 {
                for (s, next) in same.iter().zip(same.iter().cycle().skip(1)) {
                    let turn = along(next).angle_to(along(s));
                    across[s.1 as usize][s.2] = (next.1, turn);
                }
            }
        }
        let scale = |i: u32| scale[i as usize].0 / scale[i as usize].1;
        let mut links = vec![];
        for same in sides.chunk_by(|a, b| a.0 == b.0) {
            let [a, b] = same[0].0;
            let length = 2. * along(&same[0]).length() / (scale(a) + scale(b));
            links.extend([(a, (b, length)), (b, (a, length))]);
        }
        Self {
            links: Lists::group(n, &links),
            fans: Lists::group(n, &fans),
            flat,
            across,
            home,
        }
    }

    /// Vertices about `spacing` edges apart, picked from `candidates`, and the
    /// nearest one to every vertex.
    fn settle(&self, candidates: impl Iterator<Item = u32>, spacing: f32) -> (Vec<u32>, Vec<u32>) {
        let n = self.home.len();
        let mut distance = vec![f32::INFINITY; n];
        let mut owner = vec![NONE; n];
        let mut seats = vec![];
        let mut heap = Heap(BinaryHeap::new());
        for i in candidates {
            if self.home[i as usize] == NONE || distance[i as usize] < spacing {
                continue;
            }
            let node = seats.len() as u32;
            seats.push(i);
            distance[i as usize] = 0.;
            owner[i as usize] = node;
            heap.push(0., i);
            while let Some((d, i)) = heap.pop() {
                if d > distance[i as usize] {
                    continue;
                }
                for &(j, length) in self.links.row(i as usize) {
                    if d + length < distance[j as usize] {
                        distance[j as usize] = d + length;
                        owner[j as usize] = node;
                        heap.push(d + length, j);
                    }
                }
            }
        }
        if !seats.is_empty() {
            for o in owner.iter_mut() {
                if *o == NONE { *o = 0; }
            }
        }
        (seats, owner)
    }

    /// Turn of every triangle that touches the vertices of `inside` from its frame
    /// to that of `home`.
    fn unfold(
        &self,
        cloth: &Assembly,
        home: u32,
        inside: &dyn Fn(u32) -> bool,
        seen: &mut [bool],
    ) -> Vec<(u32, f32)> {
        let mut out = vec![(home, 0f32)];
        seen[home as usize] = true;
        let mut k = 0;
        while k < out.len() {
            let (t, turn) = out[k];
            k += 1;
            for (next, over) in self.across[t as usize] {
                if next != NONE
                    && !seen[next as usize]
                    && cloth.triangles[next as usize].iter().any(|&i| inside(i))
                {
                    seen[next as usize] = true;
                    out.push((next, wrap(turn + over)));
                }
            }
        }
        for (t, _) in &out {
            seen[*t as usize] = false;
        }
        out
    }
}

/// Spreads what each item belongs to over its neighbours, until the weights are
/// smooth. They add up to one.
fn smooth<'a>(owner: Vec<u32>, near: impl Fn(usize) -> &'a [(u32, f32)]) -> Vec<Vec<(u32, f32)>> {
    let mut now: Vec<Vec<(u32, f32)>> = owner.into_iter().map(|c| vec![(c, 1.)]).collect();
    for pass in 0..SMOOTHING {
        now = (0..now.len())
            .map(|i| {
                let row = near(i);
                let mut next: Vec<(u32, f32)> = now[i].iter().map(|s| (s.0, 0.5 * s.1)).collect();
                let part = if row.is_empty() {
                    0.
                } else {
                    0.5 / row.len() as f32
                };
                for &(j, _) in row {
                    for &(c, weight) in &now[j as usize] {
                        match next.iter_mut().find(|n| n.0 == c) {
                            Some(n) => n.1 += part * weight,
                            None => next.push((c, part * weight)),
                        }
                    }
                }
                if pass + 1 == SMOOTHING {
                    next.retain(|n| n.1 > 0.03);
                }
                let sum: f32 = next.iter().map(|n| n.1).sum();
                next.iter_mut().for_each(|n| n.1 /= sum);
                next
            })
            .collect();
    }
    now
}

/// Sums blocks per node pair, sorted by node.
fn collect(n: usize, mut blocks: Vec<([u32; 2], Mat3)>) -> Lists<(u32, Mat3)> {
    blocks.sort_by_key(|b| b.0);
    let mut out: Vec<(u32, (u32, Mat3))> = vec![];
    for same in blocks.chunk_by(|a, b| a.0 == b.0) {
        let [c, d] = same[0].0;
        let sum = same.iter().fold(Mat3::ZERO, |s, b| s + b.1);
        out.push((c, (d, sum)));
    }
    Lists::group(n, &out)
}

impl Level {
    fn finest(surface: &Surface, cloth: &Assembly) -> Self {
        let n = surface.home.len();
        let (seats, owner) = surface.settle(0..n as u32, SPACING);
        let weights = smooth(owner, |i| surface.links.row(i));
        let mut carried = vec![];
        for (i, row) in (0u32..).zip(&weights) {
            carried.extend(row.iter().map(|&(c, _)| (c, i)));
        }
        let carried = Lists::group(seats.len(), &carried);
        // Turn from each triangle to the nodes that its corners follow.
        let mut turns: Vec<(u32, (u32, f32))> = vec![];
        let mut seen = vec![false; surface.flat.len()];
        let mut inside = vec![false; n];
        for (c, &seat) in (0u32..).zip(&seats) {
            for &i in carried.row(c as usize) {
                inside[i as usize] = true;
            }
            let near = |i: u32| inside[i as usize];
            let chart = surface.unfold(cloth, surface.home[seat as usize], &near, &mut seen);
            turns.extend(chart.into_iter().map(|(t, turn)| (t, (c, turn))));
            for &i in carried.row(c as usize) {
                inside[i as usize] = false;
            }
        }
        let turns = Lists::group(surface.flat.len(), &turns);
        // Weights that thinning left in loose bits have no common frame.
        let turn = |t: u32, c: u32| {
            let row = turns.row(t as usize);
            row.iter().find(|r| r.0 == c).map_or(0., |r| r.1)
        };
        let mut shares = vec![];
        for (i, row) in (0u32..).zip(&weights) {
            for &(node, weight) in row {
                let home = surface.home[i as usize];
                let turn = if home == NONE { 0. } else { -turn(home, node) };
                shares.push((i, Share { node, weight, turn }));
            }
        }

        let mut give = vec![Mat3::ZERO; seats.len()];
        let mut blocks = vec![];
        // Stress of each node in each triangle, in the frame of the triangle.
        let stress: Vec<Vec<(u32, Mat3)>> = (0u32..)
            .zip(&cloth.triangles)
            .map(|(t, face)| {
                let mut row: Vec<(u32, f32)> = vec![];
                for &i in face {
                    for &(c, weight) in &weights[i as usize] {
                        match row.iter_mut().find(|r| r.0 == c) {
                            Some(r) => r.1 += weight / 3.,
                            None => row.push((c, weight / 3.)),
                        }
                    }
                }
                let turned = |(c, weight)| (c, turning(turn(t, c)).transpose() * weight);
                row.into_iter().map(turned).collect()
            })
            .collect();
        let area = |t: usize| {
            let [a, b, c] = surface.flat[t];
            0.5 * (b - a).perp_dot(c - a)
        };
        for (t, row) in stress.iter().enumerate() {
            if cloth.thread_tri.get(t).copied().unwrap_or(false) { continue; }
            let m = &cloth.materials[cloth.triangle_material[t] as usize];
            let [warp, weft] = m.stretch;
            let both = m.poisson * (warp * weft).sqrt();
            let soft = Mat3::from_cols(
                Vec3::new(warp, both, 0.),
                Vec3::new(both, weft, 0.),
                Vec3::new(0., 0., m.shear),
            )
            .inverse();
            for (c, stress) in row {
                // The weights of a triangle add up to one, so this bounds the give.
                let weight = stress.determinant().abs().cbrt();
                if weight > 0. {
                    let turn = *stress / weight;
                    give[*c as usize] += turn.transpose() * soft * turn * (area(t) * weight);
                }
            }
        }
        // Movement of a vertex along x and y by the stress of a node.
        let mut pull: Vec<(u32, [Vec3; 2])> = vec![];
        for i in 0..n as u32 {
            let w = cloth.inverse_mass[i as usize];
            if cloth.pins[i as usize] == 1. {
                continue;
            }
            pull.clear();
            let fan = surface.fans.row(i as usize);
            let near = |j: u32| j == i;
            let chart = surface.unfold(cloth, surface.home[i as usize], &near, &mut seen);
            for &t in fan {
                let k = cloth.triangles[t as usize].iter().position(|&v| v == i);
                let g = gradients(&surface.flat[t as usize]);
                let g = [
                    Vec2::new(-g[0] - g[2], -g[1] - g[3]),
                    Vec2::new(g[0], g[1]),
                    Vec2::new(g[2], g[3]),
                ][k.expect("a fan holds its vertex")]
                    * area(t as usize);
                let turn = chart.iter().find(|p| p.0 == t).map_or(0., |p| p.1);
                let (sin, cos) = turn.sin_cos();
                // Along x: weft and shear. Along y: warp and shear.
                let (x, y) = (Vec3::new(0., g.x, g.y), Vec3::new(g.y, 0., g.x));
                let force = [x * cos - y * sin, x * sin + y * cos];
                for (c, stress) in &stress[t as usize] {
                    let add = force.map(|f| stress.transpose() * f);
                    match pull.iter_mut().find(|p| p.0 == *c) {
                        Some(p) => {
                            p.1[0] += add[0];
                            p.1[1] += add[1];
                        }
                        None => pull.push((*c, add)),
                    }
                }
            }
            for (c, p) in &pull {
                for (d, q) in &pull {
                    let block = |a: Vec3, b: Vec3| Mat3::from_cols(a * b.x, a * b.y, a * b.z);
                    blocks.push(([*c, *d], (block(p[0], q[0]) + block(p[1], q[1])) * w));
                }
            }
        }
        Self {
            response: collect(seats.len(), blocks),
            shares: Lists::group(n, &shares),
            seats,
            give,
        }
    }

    fn above(&self, surface: &Surface, cloth: &Assembly, spacing: f32) -> Self {
        let (seats, owner) = surface.settle(self.seats.iter().copied(), spacing);
        let own = self.seats.iter().map(|&i| owner[i as usize]).collect();
        let near: Vec<(u32, (u32, f32))> = (0..self.seats.len())
            .flat_map(|c| {
                let row = self.response.row(c).iter();
                row.filter(move |r| r.0 != c as u32)
                    .map(move |r| (c as u32, (r.0, 1.)))
            })
            .collect();
        let near = Lists::group(self.seats.len(), &near);
        let weights = smooth(own, |c| near.row(c));
        let mut carried = vec![];
        for (c, row) in (0u32..).zip(&weights) {
            carried.extend(row.iter().map(|&(d, _)| (d, c)));
        }
        let carried = Lists::group(seats.len(), &carried);
        let mut seen = vec![false; surface.flat.len()];
        let mut shares = vec![];
        let mut inside = vec![false; owner.len()];
        for (d, &seat) in (0u32..).zip(&seats) {
            // All vertices around the finer nodes that follow this one.
            let nodes = carried.row(d as usize);
            let mut touched = vec![];
            for &c in nodes {
                let mut ring = vec![self.seats[c as usize]];
                inside[ring[0] as usize] = true;
                touched.push(ring[0]);
                for _ in 0..SPACING as usize {
                    let mut next = vec![];
                    for &(j, _) in ring.iter().flat_map(|&i| surface.links.row(i as usize)) {
                        if !std::mem::replace(&mut inside[j as usize], true) {
                            next.push(j);
                        }
                    }
                    touched.extend(&next);
                    ring = next;
                }
            }
            let near = |i: u32| inside[i as usize];
            let mut chart = surface.unfold(cloth, surface.home[seat as usize], &near, &mut seen);
            chart.sort_unstable_by_key(|p| p.0);
            for i in touched {
                inside[i as usize] = false;
            }
            for &c in nodes {
                let home = surface.home[self.seats[c as usize] as usize];
                let turn = chart.binary_search_by_key(&home, |p| p.0);
                let row = &weights[c as usize];
                let weight = row.iter().find(|r| r.0 == d).map_or(0., |r| r.1);
                shares.push((
                    c,
                    Share {
                        node: d,
                        weight,
                        turn: turn.map_or(0., |k| -chart[k].1),
                    },
                ));
            }
        }
        let shares = Lists::group(self.seats.len(), &shares);
        // Stress of a node here by stress of one above.
        let follow = |s: &Share| turning(-s.turn).transpose() * s.weight;
        let mut blocks = vec![];
        let mut give = vec![Mat3::ZERO; seats.len()];
        for c in 0..self.seats.len() {
            for (d, block) in self.response.row(c) {
                for s in shares.row(c) {
                    let left = follow(s).transpose() * *block;
                    for t in shares.row(*d as usize) {
                        blocks.push(([s.node, t.node], left * follow(t)));
                    }
                }
            }
            for s in shares.row(c) {
                let turn = turning(-s.turn).transpose();
                give[s.node as usize] += turn.transpose() * self.give[c] * turn * s.weight;
            }
        }
        Self {
            response: collect(seats.len(), blocks),
            shares,
            seats,
            give,
        }
    }
}

/// Lengths of steps that together leave the least of every wave whose eigenvalue
/// is between `top` / `spread` and `top`, in an order in which none of them
/// overshoots far (Chebyshev). Longer equal steps would let short waves grow.
fn paces(top: f64, spread: f64, count: usize) -> Vec<f32> {
    let low = top / spread;
    let (middle, half) = (0.5 * (top + low), 0.5 * (top - low));
    let mut order = vec![0];
    while order.len() < count {
        let n = 2 * order.len();
        order = order.iter().flat_map(|&k| [k, n - 1 - k]).collect();
    }
    let angle = |k: usize| std::f64::consts::PI * (2 * k + 1) as f64 / (2 * count) as f64;
    order
        .into_iter()
        .filter(|&k| k < count)
        .map(|k| (1. / (middle + half * angle(k).cos())) as f32)
        .collect()
}

impl Level {
    /// Largest eigenvalue of the response when every node steps on its own. The give
    /// of the threads and bent cloth only make it smaller.
    fn top(&self) -> f64 {
        let own = |c: usize| {
            let own = self.response.row(c).iter().find(|r| r.0 as usize == c);
            own.map_or(Mat3::ZERO, |r| {
                let scale = r.1.x_axis.x.max(r.1.y_axis.y).max(r.1.z_axis.z);
                if !(scale > f32::MIN_POSITIVE) {
                    return Mat3::ZERO;
                }
                let unit = r.1 / scale;
                if unit.determinant().abs() > 1e-12 {
                    unit.inverse() / scale
                } else {
                    Mat3::ZERO
                }
            })
        };
        let own: Vec<Mat3> = (0..self.seats.len()).map(own).collect();
        let size = |x: &[Vec3]| x.iter().map(|v| v.length_squared()).sum::<f32>().sqrt();
        // Not in step with any pattern of the mesh.
        let mut x: Vec<Vec3> = (0..own.len())
            .map(|i| Vec3::from([1., 2., 3.].map(|k| (i as f32 * 12.9898 * k + k).sin())))
            .collect();
        let mut top = 0f32;
        for _ in 0..60 {
            let sum = |c: usize| {
                let row = self.response.row(c).iter();
                row.map(|(d, m)| *m * x[*d as usize]).sum::<Vec3>()
            };
            let y: Vec<Vec3> = own
                .iter()
                .enumerate()
                .map(|(c, own)| *own * sum(c))
                .collect();
            top = top.max(size(&y) / size(&x).max(f32::MIN_POSITIVE));
            let scale = 1. / size(&y).max(f32::MIN_POSITIVE);
            x = y.into_iter().map(|v| v * scale).collect();
        }
        // The search comes near from below; a level with all nodes pinned has top 0.
        1.1 * f64::from(top).max(1.)
    }
}

fn levels(surface: &Surface, cloth: &Assembly) -> Vec<Level> {
    let mut out = vec![Level::finest(surface, cloth)];
    let mut spacing = SPACING;
    loop {
        spacing *= GROWTH;
        let last = &out[out.len() - 1];
        if out.len() > 1 && last.seats.len() <= ROOM {
            return out;
        }
        let next = last.above(surface, cloth, spacing);
        if next.seats.len() == last.seats.len() {
            // Loose bits of cloth, too many for one workgroup and none to join.
            return out;
        }
        out.push(next);
    }
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Entry {
    id: u32,
    weight: f32,
    turn: f32,
}

/// Response between two nodes, in columns.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Block {
    columns: [[f32; 3]; 3],
    node: u32,
}

/// Symmetric: diagonal, then warp with weft, warp with shear, weft with shear.
type Six = [f32; 6];

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub(crate) struct Flat {
    ids: Face,
    area: f32,
    pub gradients: V,
    /// Turns from the frame of the triangle to those of its three vertices.
    turns: [f32; 3],
    material: u32,
    /// Inverse stiffness: warp, weft, coupling, shear, m/N.
    give: V,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct EaseParams {
    count: u32,
    pace: f32,
    pad: [u32; 2],
}

fn uniform<T: Pod>(ctx: &ba_fluid_gpu::gpu_context::GpuContext, label: &str, value: &T) -> Buffer {
    let buffer = ctx.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size: size_of::<T>().next_multiple_of(16) as u64,
        usage: Usage::UNIFORM | Usage::COPY_DST,
        mapped_at_creation: false,
    });
    ctx.queue
        .write_buffer(&buffer, 0, bytemuck::bytes_of(value));
    buffer
}

struct Step {
    pipeline: wgpu::ComputePipeline,
    bind: wgpu::BindGroup,
    groups: u32,
}

pub(crate) struct Tension {
    steps: Vec<Step>,
    /// Stress at every vertex from this stage, times the squared time step, in the
    /// frame of the vertex. Pull counts negative.
    pub loads: Buffer,
    /// Turns from the frame of each triangle to those of its three vertices.
    pub turns: Vec<[f32; 3]>,
    /// First entry of each vertex, triangle and corner per entry, triangles.
    pub fans: [Buffer; 3],
    /// Pull of every triangle, kept from one substep to the next.
    pub pulls: Buffer,
}

fn six(m: Mat3) -> Six {
    [
        m.x_axis.x, m.y_axis.y, m.z_axis.z, m.x_axis.y, m.x_axis.z, m.y_axis.z,
    ]
}

impl Tension {
    pub fn new(core: &Core, cloth: &Assembly) -> Result<Self> {
        let ctx = &core.ctx;
        let surface = Surface::new(cloth);
        let levels = levels(&surface, cloth);
        let source = [
            &format!("const ROOM = {ROOM}u;const STEPS = {STEPS}u;\n"),
            include_str!("strain.wgsl"),
            include_str!("coarse.wgsl"),
        ]
        .concat();
        let module = gpu::shader(ctx, "cloth tension", &source);
        let vectors = |label, n: usize| gpu::storage::<V>(ctx, label, n, Usage::empty());
        let (read, write) = (Access::Read, Access::Write);
        let mut kernels: HashMap<&'static str, (wgpu::BindGroupLayout, wgpu::ComputePipeline)> =
            HashMap::new();
        let mut steps = vec![];
        let mut step = |entry: &'static str,
                        reads: &[&Buffer],
                        writes: &[&Buffer],
                        params: Option<&Buffer>,
                        groups: usize| {
            let (layout, pipeline) = kernels.entry(entry).or_insert_with(|| {
                let mut access = vec![read; reads.len()];
                access.extend(std::iter::repeat_n(write, writes.len()));
                if params.is_some() {
                    access.push(Access::Uniform);
                }
                let layout = gpu::layout(ctx, entry, &access, false);
                let pipeline = gpu::kernel(ctx, &module, entry, &core.layout, Some(&layout));
                (layout, pipeline)
            });
            let mut buffers =
                Vec::with_capacity(reads.len() + writes.len() + usize::from(params.is_some()));
            buffers.extend_from_slice(reads);
            buffers.extend_from_slice(writes);
            buffers.extend(params);
            steps.push(Step {
                pipeline: pipeline.clone(),
                bind: gpu::bind(ctx, layout, &buffers),
                groups: groups as u32,
            });
        };

        let mut seen = vec![false; surface.flat.len()];
        let mut turns = vec![[0f32; 3]; surface.flat.len()];
        for i in 0..core.vertices as u32 {
            if surface.home[i as usize] == NONE { continue; }
            let near = |j: u32| j == i;
            for (t, turn) in surface.unfold(cloth, surface.home[i as usize], &near, &mut seen) {
                let k = cloth.triangles[t as usize].iter().position(|&v| v == i);
                if let Some(k) = k {
                    turns[t as usize][k] = turn;
                }
            }
        }
        let flat = |(t, face): (usize, &Face)| {
            let [a, b, c] = surface.flat[t];
            Flat {
                ids: *face,
                area: 0.5 * (b - a).perp_dot(c - a),
                gradients: gradients(&surface.flat[t]),
                turns: turns[t],
                material: cloth.triangle_material[t],
                give: Fabric::from(&cloth.materials[cloth.triangle_material[t] as usize])
                    .compliance,
            }
        };
        let flats: Vec<Flat> = cloth.triangles.iter().enumerate().map(flat).collect();
        let flats = gpu::upload(ctx, "cloth flat triangles", &flats)?;
        // Triangles at each vertex, with its corner in the lowest two bits.
        let corner = |i: u32, t: u32| {
            let k = cloth.triangles[t as usize].iter().position(|&v| v == i);
            t << 2 | k.unwrap_or(0) as u32
        };
        let fans: Vec<u32> = (0..core.vertices as u32)
            .flat_map(|i| surface.fans.row(i as usize).iter().map(move |t| (i, *t)))
            .map(|(i, t)| corner(i, t))
            .collect();
        let fan_starts = gpu::upload(ctx, "cloth fan rows", &surface.fans.starts)?;
        let fans = gpu::upload(ctx, "cloth fans", &fans)?;
        let loads = vectors("cloth loads", core.vertices)?;
        let pulls =
            gpu::storage::<[V; 2]>(ctx, "cloth thread pulls", core.triangles, Usage::empty())?;

        let limits: Vec<[f32; 2]> = cloth.materials.iter().map(|m| m.max_stretch).collect();
        let limits = gpu::upload(ctx, "cloth stretch limits", &limits)?;
        // Up: strain at the vertices, then at the nodes of each level.
        let bends = gpu::storage::<[V; 3]>(ctx, "cloth bends", core.vertices, Usage::empty())?;
        step(
            "measure",
            &[&fan_starts, &fans, &flats, &pulls, &core.pulled, &limits],
            &[&bends],
            None,
            core.vertices.div_ceil(64),
        );
        // Strain, then what bent threads add to the response.
        let sums: Vec<Buffer> = levels
            .iter()
            .map(|l| {
                gpu::storage::<[V; 3]>(ctx, "cloth node strains", l.seats.len(), Usage::empty())
            })
            .collect::<Result<_>>()?;
        for (k, level) in levels.iter().enumerate() {
            let mut below = vec![];
            for i in 0..level.shares.len() {
                for s in level.shares.row(i) {
                    let turn = -s.turn;
                    let id = i as u32;
                    let weight = s.weight;
                    below.push((s.node, Entry { id, weight, turn }));
                }
            }
            let below = Lists::group(level.seats.len(), &below);
            step(
                "gather",
                &[
                    &gpu::upload(ctx, "cloth node rows", &below.starts)?,
                    &gpu::upload(ctx, "cloth node entries", &below.entries)?,
                    if k == 0 { &bends } else { &sums[k - 1] },
                ],
                &[&sums[k]],
                None,
                level.seats.len(),
            );
        }

        // Down: stress at the nodes, starting from the coarser level.
        let mut above: Option<Buffer> = None;
        for (k, level) in levels.iter().enumerate().rev() {
            let n = level.seats.len();
            let mut blocks: Vec<Block> = level
                .response
                .entries
                .iter()
                .map(|(node, m)| Block {
                    columns: m.to_cols_array_2d(),
                    node: *node,
                })
                .collect();
            // Place each row's diagonal block first so `ease` and `solve_all`
            // can read it without scanning or sharing it across cooperating lanes.
            for i in 0..n {
                let start = level.response.starts[i] as usize;
                let end = level.response.starts[i + 1] as usize;
                if let Some(pos) = blocks[start..end].iter().position(|b| b.node == i as u32) {
                    blocks.swap(start, start + pos);
                }
            }
            let starts = gpu::upload(ctx, "cloth response rows", &level.response.starts)?;
            let blocks = gpu::upload(ctx, "cloth responses", &blocks)?;
            let give: Vec<Six> = level.give.iter().map(|m| six(*m)).collect();
            let give = gpu::upload(ctx, "cloth node give", &give)?;
            let mut stress = vectors("cloth node stress", n)?;
            let ease_paces = match &above {
                None if n <= ROOM => {
                    let params = uniform(ctx, "cloth solve params", &[n as u32, 0, 0, 0]);
                    step(
                        "solve_all",
                        &[
                            &starts,
                            &blocks,
                            &give,
                            &sums[k],
                            &gpu::upload(ctx, "cloth paces", &paces(level.top(), SPREAD, STEPS))?,
                        ],
                        &[&stress],
                        Some(&params),
                        usize::from(n > 0),
                    );
                    vec![]
                }
                None => {
                    // More disconnected pieces than fit in `solve_all`'s workgroup
                    // memory: iterate `ease` starting from the zeroed `stress` buffer.
                    paces(level.top(), SPREAD, STEPS)
                }
                Some(coarser) => {
                    let (rows, entries) = follow(ctx, &levels[k + 1].shares)?;
                    let params = uniform(ctx, "cloth follow params", &[n as u32, 0, 0, 0]);
                    step(
                        "follow",
                        &[&rows, &entries, coarser],
                        &[&stress],
                        Some(&params),
                        n.div_ceil(64),
                    );
                    paces(level.top(), WAVES, EASES)
                }
            };
            for pace in ease_paces {
                let next = vectors("cloth node stress", n)?;
                let params = uniform(
                    ctx,
                    "cloth ease params",
                    &EaseParams {
                        count: n as u32,
                        pace,
                        pad: [0; 2],
                    },
                );
                step(
                    "ease",
                    &[&starts, &blocks, &give, &sums[k], &stress],
                    &[&next],
                    Some(&params),
                    n.div_ceil(8),
                );
                stress = next;
            }
            above = Some(stress);
        }
        if let Some(stress) = &above {
            let (rows, entries) = follow(ctx, &levels[0].shares)?;
            let params = uniform(ctx, "cloth follow params", &[core.vertices as u32, 0, 0, 0]);
            step(
                "follow",
                &[&rows, &entries, stress],
                &[&loads],
                Some(&params),
                core.vertices.div_ceil(64),
            );
        }
        step(
            "pull",
            &[&fan_starts, &fans, &flats, &loads, &core.pulled],
            &[&core.body_carry],
            None,
            core.vertices.div_ceil(64),
        );
        Ok(Self {
            steps,
            loads,
            turns,
            fans: [fan_starts, fans, flats],
            pulls,
        })
    }
}

fn follow(
    ctx: &ba_fluid_gpu::gpu_context::GpuContext,
    shares: &Lists<Share>,
) -> Result<(Buffer, Buffer)> {
    let entry = |s: &Share| Entry {
        id: s.node,
        weight: s.weight,
        turn: s.turn,
    };
    let entries: Vec<Entry> = shares.entries.iter().map(entry).collect();
    Ok((
        gpu::upload(ctx, "cloth share rows", &shares.starts)?,
        gpu::upload(ctx, "cloth shares", &entries)?,
    ))
}

impl Stage for Tension {
    fn state(&self) -> Vec<&Buffer> {
        vec![&self.pulls]
    }

    fn begin_frame(&mut self, _: &Core, _: &Frame, _: f32, _: f32) -> Result<()> {
        Ok(())
    }

    fn encode(&self, _: &Core, pass: &mut ComputePass<'_>, _: Tick) {
        for step in &self.steps {
            pass.set_pipeline(&step.pipeline);
            pass.set_bind_group(1, &step.bind, &[]);
            pass.dispatch_workgroups(step.groups, 1, 1);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::Garment;
    use super::super::testing::{cotton, sheet};
    use super::*;

    #[test]
    fn steps_shrink_every_wave_within_their_reach() {
        for (count, spread) in [(1, 4.), (EASES, WAVES), (STEPS, SPREAD), (16, 100.)] {
            let steps = paces(3.3, spread, count);
            assert_eq!(steps.len(), count);
            for k in 0..=400 {
                let value = 3.3 * (1. / spread + (1. - 1. / spread) * k as f64 / 400.);
                let (mut left, mut most) = (1f64, 1f64);
                for step in &steps {
                    left *= 1. - f64::from(*step) * value;
                    most = most.max(left.abs());
                }
                assert!(left.abs() < 0.65, "{count}: {value} {left}");
                assert!(most < 20., "{count}: {value} {most}");
            }
        }
    }

    #[test]
    fn no_wave_of_the_mesh_outgrows_the_steps() {
        for (n, warp) in [(40, [0., 1., 0.]), (90, [0.6, 0.8, 0.])] {
            let (points, faces) = sheet(n, n, [1., 1.], 0.);
            let mut g = Garment::new("sheet", points, faces, cotton());
            g.rest = super::super::Rest::Shape {
                positions: g.positions.clone(),
                warp,
            };
            let cloth = Assembly::new(std::slice::from_ref(&g)).unwrap();
            for level in levels(&Surface::new(&cloth), &cloth) {
                let mut x: Vec<Vec3> = (0..level.seats.len())
                    .map(|i| {
                        let at = |k: usize| (i % k) as f32 - 0.5 * (k - 1) as f32;
                        Vec3::new(at(7), at(5), at(3))
                    })
                    .collect();
                let size = |x: &[Vec3]| x.iter().map(|v| v.length()).fold(0., f32::max);
                let start = size(&x);
                let steps = paces(level.top(), SPREAD, STEPS);
                for pace in steps.into_iter().cycle().take(4 * STEPS) {
                    let step = |c: usize| {
                        let row = level.response.row(c);
                        let own = row.iter().find(|r| r.0 as usize == c).unwrap().1;
                        let all: Vec3 = row.iter().map(|(d, m)| *m * x[*d as usize]).sum();
                        x[c] - pace * (own.inverse() * all)
                    };
                    x = (0..x.len()).map(step).collect();
                }
                assert!(size(&x) < start, "{} {start}", size(&x));
            }
        }
    }

    #[test]
    fn more_than_room_disconnected_pieces_fall_back_cleanly() {
        let pieces = ROOM + 20;
        let mut points = Vec::with_capacity(pieces * 4);
        let mut faces = Vec::with_capacity(pieces * 2);
        let mut pins = Vec::with_capacity(pieces * 4);
        for p in 0..pieces {
            let base = points.len() as u32;
            let ox = (p % 12) as f32 * 0.2;
            let oy = (p / 12) as f32 * 0.2;
            // Upright 5 cm quad, top edge pinned on every even piece.
            points.extend([
                [ox, oy, 0.],
                [ox + 0.05, oy, 0.],
                [ox + 0.05, oy, 0.05],
                [ox, oy, 0.05],
            ]);
            faces.extend([[base, base + 1, base + 2], [base, base + 2, base + 3]]);
            let hold = if p % 2 == 0 { 1. } else { 0. };
            pins.extend([0., 0., hold, hold]);
        }
        let mut g = Garment::new("confetti", points.clone(), faces, cotton());
        g.pins = pins;
        let cloth = Assembly::new(std::slice::from_ref(&g)).unwrap();
        let built = levels(&Surface::new(&cloth), &cloth);
        assert!(
            built.last().unwrap().seats.len() > ROOM,
            "expected coarsest level > {ROOM}, got {}",
            built.last().unwrap().seats.len()
        );
        if !ba_fluid_gpu::gpu_context::gpu_available() {
            return;
        }
        let config = super::super::Config {
            self_collision: false,
            substeps: Some(8),
            ..Default::default()
        };
        let mut sim = super::super::Simulation::new(config, &[g], &[]).unwrap();
        let mut out = vec![];
        for _ in 0..6 {
            out = sim.advance(&Frame::default()).unwrap();
        }
        assert_eq!(out.len(), points.len());
        for (i, p) in out.iter().enumerate() {
            assert!(
                p.iter().all(|c| c.is_finite()),
                "vertex {i} not finite: {p:?}"
            );
        }
        // Free pieces must have dropped under gravity without exploding.
        for p in (1..pieces).step_by(2) {
            let z0 = points[p * 4][2];
            let z1 = out[p * 4][2];
            assert!(z1 < z0 - 0.01 && z1 > z0 - 1., "piece {p}: {z0} -> {z1}");
        }
    }
}
