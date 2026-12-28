//! Bending: folds return to their rest angle, creases stay.
//!
//! Over one substep the cloth relaxes along the gradient of its bending energy.
//! Threads bend far too stiffly for a single explicit or damped step: at 3 mm
//! edges a damped step leaves leather a hundred times too soft. A few passes of a
//! stabilized Runge–Kutta–Chebyshev scheme reach s² times as far as one and keep
//! the stiffness of every smooth bend exact.
//!
//! Moments are gathered around each vertex. Every fold then has one torque and moves
//! its four corners with it, so linear and angular momentum stay.
use super::Frame;
use super::assembly::Assembly;
use super::gpu::ComputePass;
use super::gpu::{self, Access};
use super::sim::{Core, STATUS_BEND_URGE, Stage, Tick, V};
use crate::Result;
use bytemuck::{Pod, Zeroable};
use glam::Vec3;
use std::any::Any;
use std::collections::HashMap;
use wgpu::{Buffer, BufferUsages as Usage};

/// What the passes may leave of the shortest folds. Never less than nothing: a fold
/// that comes back mirrored feeds the stages after this one, until cloth under
/// compression shakes itself apart.
const REMAINDER: f64 = 0.3;
/// Room for folds that harden. Where it does not do, `gather` lets the fold be softer.
const ROOM: f64 = 1.05;
/// Share of the cloth whose folds may be too fast for the passes. Such folds,
/// between slivers, stay stable but bend softer.
const FAST: f64 = 0.001;
/// Upper area tail ignored when sizing the global substep rate, so a single
/// stiff panel (such as a collar or waistband) cannot inflate the whole frame.
const URGE_TAIL: f64 = 0.25;
/// Stiffness of a fold over the inertia of a substep, for a turn of one radian from
/// edge to edge, up to which the stages after this one can hold it. Beyond, every
/// substep opens it and the threads throw it back.
const CALM: f64 = 25.;
/// Length of cloth over which `Material::crease_angle` is measured, m.
const CREASE_SPAN: f32 = 0.01;
/// Weighted Gershgorin (Collatz–Wielandt) sweeps on `|M^{-1} K|` used to tighten
/// the rigorous spectral-radius upper bound in `Net::pace`.
const PACE_SWEEPS: usize = 4;
/// Width of one coalesced warp tile in `gather`, `follow`, and `push`.
const TILE: usize = 32;
const WG_FOLD: u32 = 128;
const WG_TORQUE: u32 = 256;

const FLAG_FIRST: u32 = 1;
const FLAG_LAST: u32 = 2;
const FLAG_SECOND: u32 = 4;
const FLAG_SPOKE_OVERFLOW: u32 = 8;
const FLAG_HAS_SLIP: u32 = 16;

/// How a fold turns into a crease.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Slip {
    /// Torque that starts it, N·m, and radians per torque beyond.
    most: f32,
    give: f32,
    /// 1/s. 0 where nothing ever stays.
    rate: f32,
}

/// Cloth around a vertex that bends as one.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Node {
    /// Range of `Net::spokes` (on CPU) or overflow `spokes` (on GPU), without its end.
    spokes: [u32; 2],
    vertex: u32,
    /// Growth of the moment with its square, and damping time, s.
    hardening: f32,
    damping: f32,
    /// Bound of the fastest motion it takes part in, 1/s².
    fastest: f32,
    /// 1 on the single node that copies `x[vertex]` into `flight[vertex]`.
    owner: u32,
    /// This node's share of total bending cloth area, summing to 1.
    area_share: f32,
}

/// Moment of the node at one end of a fold per radian.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct End {
    moment: [f32; 3],
    node: u32,
}

/// The same fold as seen from the node.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Spoke {
    moment: [f32; 3],
    fold: u32,
}

/// Triangle at a vertex: its next two corners, and the folds over the edges to
/// them and over the edge between them, with `NEGATIVE` where they turn back.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Share {
    ids: [u32; 2],
    folds: [u32; 3],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Pass {
    /// How far the last pass is continued, and the new step, s².
    carry: f32,
    step: f32,
    /// Largest stable rate, 1/s².
    room: f32,
    /// `FLAG_*` bits.
    flags: u32,
    /// Share of the whole way that counts in the end.
    part: f32,
    /// Fastest rate that is no sliver's, 1/s² over `CALM`.
    usual: f32,
    /// Explicit element counts so empty or padded buffers are never indexed OOB.
    folds: u32,
    nodes: u32,
    ends: u32,
    nodes_hi: u32,
    n8_pad: u32,
    n4_pad: u32,
    nc: u32,
    pad: [u32; 3],
}

/// Passes over one substep, for a decay rate up to `reach` / substep², and the share
/// of their way that counts. Chebyshev polynomials swing around zero. Leaving out a
/// part of the way lifts them, so that what is left lies between 0 and `REMAINDER`.
fn chebyshev(count: usize) -> (Vec<[f64; 2]>, f64, f64) {
    let part = 1. - 0.5 * REMAINDER;
    let edge = ((part / (1. - part)).acosh() / count as f64).cosh();
    let (mut t, mut slope) = (vec![1., edge], vec![0., 1.]);
    for k in 2..=count {
        slope.push(2. * t[k - 1] + 2. * edge * slope[k - 1] - slope[k - 2]);
        t.push(2. * edge * t[k - 1] - t[k - 2]);
    }
    let scale = t[count] / slope[count] / part;
    let passes = (1..=count).map(|k| {
        if k == 1 {
            [0., scale / edge]
        } else {
            [t[k - 2] / t[k], 2. * scale * t[k - 1] / t[k]]
        }
    });
    (passes.collect(), (edge + 1.) / scale, part)
}

/// Fastest decay around a node: 1/s² elastic, 1/s from damping, and its area.
struct Speed {
    elastic: f64,
    damped: f64,
    area: f64,
}

/// Largest rate, when the upper `tail` share of cloth area is left out.
fn quantile(speeds: &[Speed], tail: f64, rate: impl Fn(&Speed) -> f64) -> f64 {
    let mut order: Vec<(f64, f64)> = speeds
        .iter()
        .filter_map(|s| {
            let r = rate(s);
            (r.is_finite() && s.area > 0.).then_some((r, s.area))
        })
        .collect();
    let total: f64 = order.iter().map(|(_, area)| *area).sum();
    order.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));
    let mut left = tail * total;
    let need = order.iter().find(|(_, area)| {
        left -= area;
        left < 0.
    });
    need.map_or(0., |n| n.0)
}

/// Largest rate, when the slivers are left out.
fn largest(speeds: &[Speed], rate: impl Fn(&Speed) -> f64) -> f64 {
    quantile(speeds, FAST, rate)
}

fn passes(speeds: &[Speed], dt: f64) -> usize {
    let need = largest(speeds, |s| ROOM * dt * (dt * s.elastic + s.damped));
    // The reach grows with the square of the count.
    let mut count = 1;
    while chebyshev(count).1 < need {
        count += 1;
    }
    count
}

/// Returns `fan` ordered as a single closed, consistently signed cycle if it has
/// 4..=8 triangles where every consecutive pair shares its spoke vertex and signed
/// spoke fold (`out[k].ids[0] == out[k-1].ids[1]` and `out[k].folds[0] == out[k-1].folds[1]`).
fn closed_fan(fan: &[Share]) -> Option<[Share; 8]> {
    let d = fan.len();
    if !(4..=8).contains(&d) {
        return None;
    }
    let mut out = [Share::zeroed(); 8];
    let mut used = [false; 8];
    out[0] = fan[0];
    used[0] = true;
    for k in 1..d {
        let prev = out[k - 1];
        let next = (0..d).find(|&j| {
            !used[j] && fan[j].ids[0] == prev.ids[1] && fan[j].folds[0] == prev.folds[1]
        })?;
        used[next] = true;
        out[k] = fan[next];
    }
    let last = out[d - 1];
    if last.ids[1] == out[0].ids[0] && last.folds[1] == out[0].folds[0] {
        Some(out)
    } else {
        None
    }
}

struct PackedFans {
    vperm: Vec<u32>,
    fan8_vf: Vec<[u32; 2]>,
    fan8_g: Vec<u32>,
    fan8_deg: Vec<u32>,
    fan4_vf: Vec<[u32; 2]>,
    fan4_g: Vec<u32>,
    starts: Vec<u32>,
    shares: Vec<Share>,
    n8_pad: usize,
    n4_pad: usize,
    nc: usize,
}

fn pack_fans(n: usize, raw_starts: &[u32], all_shares: &[Share]) -> PackedFans {
    let mut g8: Vec<(u32, usize, [Share; 8])> = Vec::new();
    let mut g4: Vec<(u32, [Share; 8])> = Vec::new();
    let mut gc: Vec<u32> = Vec::new();
    for v in 0..n {
        let fan = &all_shares[raw_starts[v] as usize..raw_starts[v + 1] as usize];
        match closed_fan(fan) {
            Some(ring) if fan.len() == 4 => g4.push((v as u32, ring)),
            Some(ring) => g8.push((v as u32, fan.len(), ring)),
            None => gc.push(v as u32),
        }
    }
    let n8_pad = g8.len().next_multiple_of(TILE);
    let n4_pad = g4.len().next_multiple_of(TILE);
    let nc = gc.len();
    let mut vperm = vec![BORDER; n8_pad + n4_pad + nc];
    let mut fan8_vf = vec![[BORDER; 2]; 8 * n8_pad];
    let mut fan8_g = vec![BORDER; 8 * n8_pad];
    let mut fan8_deg = vec![0u32; n8_pad];
    for (idx, (v, d, ring)) in g8.into_iter().enumerate() {
        vperm[idx] = v;
        fan8_deg[idx] = d as u32;
        for (k, s) in ring[..d].iter().enumerate() {
            fan8_vf[k * n8_pad + idx] = [s.ids[0], s.folds[0]];
            fan8_g[k * n8_pad + idx] = s.folds[2];
        }
    }
    let mut fan4_vf = vec![[BORDER; 2]; 4 * n4_pad];
    let mut fan4_g = vec![BORDER; 4 * n4_pad];
    for (idx, (v, ring)) in g4.into_iter().enumerate() {
        vperm[n8_pad + idx] = v;
        for (k, s) in ring[..4].iter().enumerate() {
            fan4_vf[k * n4_pad + idx] = [s.ids[0], s.folds[0]];
            fan4_g[k * n4_pad + idx] = s.folds[2];
        }
    }
    let mut starts = Vec::with_capacity(nc + 1);
    starts.push(0);
    let mut shares = Vec::new();
    for (idx, v) in gc.into_iter().enumerate() {
        vperm[n8_pad + n4_pad + idx] = v;
        let fan = &all_shares[raw_starts[v as usize] as usize..raw_starts[v as usize + 1] as usize];
        shares.extend_from_slice(fan);
        starts.push(shares.len() as u32);
    }
    PackedFans {
        vperm,
        fan8_vf,
        fan8_g,
        fan8_deg,
        fan4_vf,
        fan4_g,
        starts,
        shares,
        n8_pad,
        n4_pad,
        nc,
    }
}

struct PackedNodes {
    nodes: Vec<Node>,
    ends: Vec<[End; 2]>,
    ell_lo: Vec<Spoke>,
    ell_hi: Vec<Spoke>,
    extra: Vec<Spoke>,
    nodes_hi: usize,
}

/// The cloth as the kernels read it.
struct Net {
    fold_ids: Vec<[u32; 4]>,
    fold_heights: Vec<[f32; 2]>,
    slips: Vec<Slip>,
    ends: Vec<[End; 2]>,
    nodes: Vec<Node>,
    spokes: Vec<Spoke>,
    /// Change of a node's moment by the height of each corner around it, flat.
    weights: Vec<(u32, Vec3)>,
    /// First of them per node, and the end.
    first_weight: Vec<usize>,
    fans: PackedFans,
    speeds: Vec<Speed>,
    has_slip: bool,
}

/// Edge of a triangle that does not fold (also marks empty ELLPACK/padding slots).
const BORDER: u32 = u32::MAX;
const NEGATIVE: u32 = 1 << 31;
/// Hinges whose edge or either triangle altitude is below this share of the
/// mesh's median edge length are degenerate slivers and carry no bending.
const SLIVER_SKIP: f32 = 0.05;
/// Effective altitude of any remaining skinny triangle is floored to this share
/// of the median (and no more than its own edge length), so a 40 µm needle cannot
/// ask Chebyshev passes for a 1/h² stiffness or leak one into a neighbour node.
const SLIVER_FLOOR: f32 = 0.5;

impl Net {
    fn new(cloth: &Assembly) -> Self {
        let n = cloth.positions.len();
        // Characteristic edge length of the rest mesh, and each triangle's area
        // with the sliver altitude floor applied.
        let mut lengths = Vec::with_capacity(3 * cloth.triangles.len());
        let mut tri_area = Vec::with_capacity(cloth.triangles.len());
        for corners in &cloth.corners {
            let [a, b, c] = *corners;
            let ab = (b - a).length();
            let bc = (c - b).length();
            let ca = (a - c).length();
            lengths.extend(
                [ab, bc, ca]
                    .into_iter()
                    .filter(|l| l.is_finite() && *l > 0.),
            );
            tri_area.push(0.5 * (b - a).perp_dot(c - a).abs());
        }
        lengths.sort_unstable_by(f32::total_cmp);
        let median_edge = lengths
            .get(lengths.len() / 2)
            .copied()
            .unwrap_or(1.)
            .max(f32::MIN_POSITIVE);
        let tiny = SLIVER_SKIP * median_edge;
        let tri_area_reg: Vec<f32> = cloth
            .corners
            .iter()
            .zip(&tri_area)
            .map(|(corners, &area)| {
                let [a, b, c] = *corners;
                let longest = (b - a).length().max((c - b).length()).max((a - c).length());
                if !(longest > 0.) {
                    return area;
                }
                let floor = SLIVER_FLOOR * median_edge.min(longest);
                let height = 2. * area / longest;
                if height >= floor {
                    area
                } else {
                    0.5 * longest * floor
                }
            })
            .collect();
        // Fold over the edge from each corner of a triangle to the next.
        let mut edges = vec![BORDER; 3 * cloth.triangles.len()];
        let mut fold_ids = Vec::with_capacity(cloth.hinges.len());
        let mut fold_heights = Vec::with_capacity(cloth.hinges.len());
        let mut slips = Vec::with_capacity(cloth.hinges.len());
        let mut has_slip = false;
        // Turn of a fold by the height of each of its corners, and its area.
        let mut slopes = Vec::with_capacity(cloth.hinges.len());
        let mut areas = Vec::with_capacity(cloth.hinges.len());
        let mut active = Vec::with_capacity(cloth.hinges.len());
        let mut hinge_scale = Vec::with_capacity(cloth.hinges.len());
        for (h, id) in cloth.hinges.iter().zip(0u32..) {
            let sides = [0, 1].map(|side| {
                let t = h.triangles[side] as usize;
                let face = cloth.triangles[t];
                let forward = |k: &usize| [face[*k], face[(k + 1) % 3]] == h.ids[..2];
                let backward = |k: &usize| [face[(k + 1) % 3], face[*k]] == h.ids[..2];
                let ahead = (0..3).find(forward);
                let k = ahead.or_else(|| (0..3).find(backward));
                let k = k.expect("a hinge joins its triangles");
                // Folds are measured with the first triangle on the left.
                let sign = if ahead.is_some() == (side == 0) {
                    0
                } else {
                    NEGATIVE
                };
                edges[3 * t + k] = id | sign;
                let at = |j: usize| cloth.corners[t][(k + j) % 3];
                let e = at(1) - at(0);
                let c = at(2) - at(0);
                let ee = e.length_squared();
                if ee > 0. {
                    let long = ee.sqrt();
                    let foot = e.dot(c) / ee;
                    let foot = if ahead.is_some() { foot } else { 1. - foot };
                    (e.perp_dot(c).abs() / long, foot, long)
                } else {
                    (0., 0., 0.)
                }
            });
            let [(p, f, long_a), (q, g, long_b)] = sides;
            let long = 0.5 * (long_a + long_b);
            let sliver = |t: u32| cloth.thread_tri.get(t as usize).copied().unwrap_or(false);
            let keep = long > tiny && p > tiny && q > tiny && !sliver(h.triangles[0]) && !sliver(h.triangles[1]);
            active.push(keep);
            let floor = SLIVER_FLOOR * median_edge.min(long);
            let (p_eff, q_eff) = if keep {
                (p.max(floor), q.max(floor))
            } else {
                (0., 0.)
            };
            hinge_scale.push(if keep { (p / p_eff).min(q / q_eff) } else { 0. });
            let ip = if keep { 1. / p } else { 0. };
            let iq = if keep { 1. / q } else { 0. };
            slopes.push([(1. - f) * ip + (1. - g) * iq, f * ip + g * iq, -ip, -iq]);
            areas.push(if keep {
                long * (p_eff + q_eff) / 6.
            } else {
                0.
            });
            fold_ids.push(h.ids);
            fold_heights.push([p * p, q * q]);
            let fabric = |pick: &dyn Fn(&super::Material) -> f32| {
                let kind = |t: u32| cloth.triangle_material[t as usize] as usize;
                let of = |t: u32| pick(&cloth.materials[kind(t)]);
                0.5 * (of(h.triangles[0]) + of(h.triangles[1]))
            };
            let limit = fabric(&|m| m.crease_angle) * h.width / CREASE_SPAN;
            let slips_at_all = keep && !h.pressed && h.rigidity > 0. && limit < f32::INFINITY;
            slips.push(if slips_at_all {
                let rate = fabric(&|m| m.crease_rate);
                if rate > 0. {
                    has_slip = true;
                }
                Slip {
                    most: limit * h.rigidity,
                    give: 1. / h.rigidity,
                    rate,
                }
            } else {
                Slip::zeroed()
            });
        }

        // The triangles at every vertex, as triangle × 3 + corner.
        let mut raw_starts = vec![0u32; n + 1];
        for &i in cloth.triangles.iter().flatten() {
            raw_starts[i as usize + 1] += 1;
        }
        for i in 0..n {
            raw_starts[i + 1] += raw_starts[i];
        }
        let mut next = raw_starts.clone();
        let mut around = vec![0u32; edges.len()];
        for (&i, id) in cloth.triangles.iter().flatten().zip(0u32..) {
            around[next[i as usize] as usize] = id;
            next[i as usize] += 1;
        }
        let all_shares: Vec<Share> = around
            .iter()
            .map(|&side| {
                let (t, k) = (side as usize / 3, side as usize % 3);
                Share {
                    ids: [1, 2].map(|j| cloth.triangles[t][(k + j) % 3]),
                    folds: [0, 2, 1].map(|j| edges[3 * t + (k + j) % 3]),
                }
            })
            .collect();
        let fans = pack_fans(n, &raw_starts, &all_shares);

        let mut net = Self {
            fold_ids,
            fold_heights,
            slips,
            ends: vec![<[End; 2]>::zeroed(); cloth.hinges.len()],
            nodes: Vec::with_capacity(n),
            spokes: Vec::with_capacity(cloth.spokes.len()),
            weights: Vec::with_capacity(8 * n),
            first_weight: Vec::with_capacity(n + 1),
            fans,
            speeds: vec![],
            has_slip,
        };
        let mut rest = &cloth.nodes[..];
        for v in 0..n {
            let own = rest.partition_point(|k| k.vertex as usize == v);
            let (own, others) = rest.split_at(own);
            rest = others;
            for (idx, node) in own.iter().enumerate() {
                let id = net.nodes.len() as u32;
                let first = net.spokes.len() as u32;
                let start = net.weights.len();
                net.first_weight.push(start);
                net.weights.push((v as u32, Vec3::ZERO));
                // A node's root scales as sqrt(area). Use the fan's flattened
                // area so a sliver tip cannot carry an enormous bending moment.
                let mut tris = Vec::with_capacity(8);
                for s in &cloth.spokes[node.spokes.clone()] {
                    let fold = s.hinge as usize;
                    if !active[fold] {
                        continue;
                    }
                    for &t in &cloth.hinges[fold].triangles {
                        let t = t as usize;
                        if !tris.contains(&t) {
                            tris.push(t);
                        }
                    }
                }
                let (mut a_orig, mut a_reg) = (0., 0.);
                for &t in &tris {
                    a_orig += tri_area[t] / 3.;
                    a_reg += tri_area_reg[t] / 3.;
                }
                let area_scale = if a_orig > 0. && a_reg > 0. {
                    (a_orig / a_reg).sqrt()
                } else {
                    0.
                };
                let mut area = 0.;
                for s in &cloth.spokes[node.spokes.clone()] {
                    let fold = s.hinge as usize;
                    if !active[fold] {
                        continue;
                    }
                    let ids = cloth.hinges[fold].ids;
                    let end = usize::from(ids[0] as usize != v);
                    let scaled = s.moment * (area_scale * hinge_scale[fold]);
                    let moment = scaled.to_array();
                    net.ends[fold][end] = End { moment, node: id };
                    net.spokes.push(Spoke {
                        moment,
                        fold: s.hinge,
                    });
                    for (i, slope) in ids.into_iter().zip(slopes[fold]) {
                        let weight = scaled * slope;
                        match net.weights[start..].iter_mut().find(|w| w.0 == i) {
                            Some(w) => w.1 += weight,
                            None => net.weights.push((i, weight)),
                        }
                    }
                    area += areas[fold];
                }
                net.nodes.push(Node {
                    spokes: [first, net.spokes.len() as u32],
                    vertex: v as u32,
                    hardening: node.hardening,
                    damping: node.damping,
                    fastest: 0.,
                    owner: u32::from(idx == 0),
                    area_share: 0.,
                });
                net.speeds.push(Speed {
                    elastic: 0.,
                    damped: 0.,
                    area: f64::from(area),
                });
            }
            if own.is_empty() {
                // Nothing bends here, but the passes read the place of every vertex.
                net.first_weight.push(net.weights.len());
                net.nodes.push(Node {
                    vertex: v as u32,
                    owner: 1,
                    ..Node::zeroed()
                });
                net.speeds.push(Speed {
                    elastic: 0.,
                    damped: 0.,
                    area: 0.,
                });
            }
        }
        net.first_weight.push(net.weights.len());
        let total_area: f64 = net.speeds.iter().map(|s| s.area).sum();
        if total_area > 0. {
            for (node, speed) in net.nodes.iter_mut().zip(&net.speeds) {
                node.area_share = (speed.area / total_area) as f32;
            }
        }
        net.pace(cloth);
        net
    }

    /// Reorders nodes so `deg > 4` precedes `deg <= 4` (heavier tiles launch first)
    /// and packs spokes into coalesced 4+4 ELLPACK arrays plus a CSR overflow tail
    /// for `deg > 8`.
    fn pack_nodes(&self) -> PackedNodes {
        let m = self.nodes.len();
        let mut order = Vec::with_capacity(m);
        for (i, node) in self.nodes.iter().enumerate() {
            if node.spokes[1] - node.spokes[0] > 4 {
                order.push(i);
            }
        }
        let nodes_hi = order.len();
        for (i, node) in self.nodes.iter().enumerate() {
            if node.spokes[1] - node.spokes[0] <= 4 {
                order.push(i);
            }
        }
        let mut remap = vec![0u32; m];
        for (new_id, &old_id) in order.iter().enumerate() {
            remap[old_id] = new_id as u32;
        }
        let empty = Spoke {
            moment: [0.; 3],
            fold: BORDER,
        };
        let mut ell_lo = vec![empty; 4 * m];
        let mut ell_hi = vec![empty; 4 * nodes_hi];
        let mut extra = Vec::new();
        let mut nodes = Vec::with_capacity(m);
        for (new_id, &old_id) in order.iter().enumerate() {
            let mut node = self.nodes[old_id];
            let own = &self.spokes[node.spokes[0] as usize..node.spokes[1] as usize];
            for (slot, &s) in own.iter().take(4).enumerate() {
                ell_lo[slot * m + new_id] = s;
            }
            if own.len() > 4 {
                for (slot, &s) in own[4..].iter().take(4).enumerate() {
                    ell_hi[slot * nodes_hi + new_id] = s;
                }
            }
            let first = extra.len() as u32;
            if own.len() > 8 {
                extra.extend_from_slice(&own[8..]);
            }
            node.spokes = [first, extra.len() as u32];
            nodes.push(node);
        }
        let ends = self
            .ends
            .iter()
            .map(|pair| {
                pair.map(|e| End {
                    moment: e.moment,
                    node: remap.get(e.node as usize).copied().unwrap_or(0),
                })
            })
            .collect();
        PackedNodes {
            nodes,
            ends,
            ell_lo,
            ell_hi,
            extra,
            nodes_hi,
        }
    }

    /// Bounds the fastest motions by weighted Gershgorin (Collatz–Wielandt) row
    /// sums of `D^{-1} (M^{-1} K) D` on the flat rest mesh. For any strictly
    /// positive `d`, `max_i (|M^{-1} K| d)_i / d_i >= rho(|M^{-1} K|) >= rho(M^{-1} K)`.
    /// Starting from `d_i = sqrt(w_i)` (symmetric `M^{-1/2} K M^{-1/2}`) and
    /// running a few positive sweeps eliminates the boundary/degree-alternation
    /// overestimate of raw row sums while keeping a rigorous upper bound.
    fn pace(&mut self, cloth: &Assembly) {
        let n = cloth.positions.len();
        let mut starts = vec![0usize; n + 1];
        for (i, _) in &self.weights {
            starts[*i as usize + 1] += 1;
        }
        for i in 0..n {
            starts[i + 1] += starts[i];
        }
        // Nodes that each vertex moves, and by how much.
        let mut next = starts.clone();
        let mut moved = vec![(0u32, Vec3::ZERO); self.weights.len()];
        for node in 0..self.nodes.len() {
            for &(i, weight) in &self.weights[self.first_weight[node]..self.first_weight[node + 1]]
            {
                moved[next[i as usize]] = (node as u32, weight);
                next[i as usize] += 1;
            }
        }
        let mut slot = vec![u32::MAX; n];
        let mut row: Vec<(u32, f32)> = vec![];
        let mut abs_starts = Vec::with_capacity(n + 1);
        abs_starts.push(0usize);
        let mut abs_entries: Vec<(u32, f32)> = Vec::with_capacity(16 * n);
        for i in 0..n {
            let wi = cloth.inverse_mass[i];
            if cloth.pins[i] >= 1. || !(wi > 0.) {
                abs_starts.push(abs_entries.len());
                continue;
            }
            row.clear();
            for &(node, mine) in &moved[starts[i]..starts[i + 1]] {
                let node = node as usize;
                for &(k, weight) in
                    &self.weights[self.first_weight[node]..self.first_weight[node + 1]]
                {
                    let s = &mut slot[k as usize];
                    if *s == u32::MAX {
                        *s = row.len() as u32;
                        row.push((k, 0.));
                    }
                    row[*s as usize].1 += mine.dot(weight);
                }
            }
            for &(k, val) in &row {
                slot[k as usize] = u32::MAX;
                if cloth.pins[k as usize] < 1. && cloth.inverse_mass[k as usize] > 0. && val != 0. {
                    abs_entries.push((k, val.abs() * wi));
                }
            }
            abs_starts.push(abs_entries.len());
        }
        let mut d: Vec<f64> = (0..n)
            .map(|i| {
                let wi = cloth.inverse_mass[i];
                if cloth.pins[i] < 1. && wi > 0. {
                    f64::from(wi).sqrt()
                } else {
                    0.
                }
            })
            .collect();
        let mut nd = vec![0f64; n];
        let mut rates = vec![0f32; n];
        for _ in 0..PACE_SWEEPS {
            let mut top = 0f64;
            for i in 0..n {
                if d[i] == 0. {
                    nd[i] = 0.;
                    continue;
                }
                let mut s = 0f64;
                for &(k, a) in &abs_entries[abs_starts[i]..abs_starts[i + 1]] {
                    s += f64::from(a) * d[k as usize];
                }
                nd[i] = s;
                rates[i] = if s > 0. {
                    ((s / d[i]) as f32).next_up()
                } else {
                    0.
                };
                if s > top {
                    top = s;
                }
            }
            if !(top > 0. && top.is_finite()) {
                break;
            }
            let inv = 1. / top;
            for i in 0..n {
                if d[i] > 0. {
                    // Keep `d` strictly positive for disconnected/soft components.
                    d[i] = (nd[i] * inv).max(1e-30);
                }
            }
        }
        for (id, (node, speed)) in self.nodes.iter_mut().zip(&mut self.speeds).enumerate() {
            let own = self.weights[self.first_weight[id]..self.first_weight[id + 1]].iter();
            node.fastest = own.fold(0f32, |r, w| r.max(rates[w.0 as usize]));
            speed.elastic = node.fastest.into();
            speed.damped = f64::from(node.fastest * node.damping);
        }
    }
}

/// Last angle of a fold that has not been measured yet.
const UNKNOWN: f32 = 1e9;

struct Layouts {
    measure: wgpu::BindGroupLayout,
    gather: wgpu::BindGroupLayout,
    reangle: wgpu::BindGroupLayout,
    follow: wgpu::BindGroupLayout,
    torque: wgpu::BindGroupLayout,
    push: wgpu::BindGroupLayout,
}

struct Binds {
    measure: wgpu::BindGroup,
    gather: wgpu::BindGroup,
    reangle: [wgpu::BindGroup; 2],
    follow: wgpu::BindGroup,
    torque: wgpu::BindGroup,
    push: [wgpu::BindGroup; 2],
}

struct Buffers {
    fold_ids: Buffer,
    fold_heights: Buffer,
    slips: Buffer,
    ends: Buffer,
    nodes: Buffer,
    ell_lo: Buffer,
    ell_hi: Buffer,
    spokes: Buffer,
    vperm: Buffer,
    fan8_vf: Buffer,
    fan8_g: Buffer,
    fan8_deg: Buffer,
    fan4_vf: Buffer,
    fan4_g: Buffer,
    starts: Buffer,
    shares: Buffer,
    stress: Buffer,
    turns: Buffer,
    base_angle: Buffer,
    first: Buffer,
    moments: Buffer,
    flight: Buffer,
    fold_val: Buffer,
    moves: [Buffer; 2],
}

fn bind_with_pass(
    ctx: &ba_fluid_gpu::gpu_context::GpuContext,
    label: &str,
    layout: &wgpu::BindGroupLayout,
    uniform: &Buffer,
    rest: &[&Buffer],
) -> wgpu::BindGroup {
    let mut entries = Vec::with_capacity(1 + rest.len());
    entries.push(wgpu::BindGroupEntry {
        binding: 0,
        resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
            buffer: uniform,
            offset: 0,
            size: wgpu::BufferSize::new(size_of::<Pass>() as u64),
        }),
    });
    entries.extend((1..).zip(rest).map(|(binding, b)| wgpu::BindGroupEntry {
        binding,
        resource: b.as_entire_binding(),
    }));
    ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some(label),
        layout,
        entries: &entries,
    })
}

pub(crate) struct Bending {
    measure: wgpu::ComputePipeline,
    gather: wgpu::ComputePipeline,
    reangle: wgpu::ComputePipeline,
    follow: wgpu::ComputePipeline,
    torque: wgpu::ComputePipeline,
    push: wgpu::ComputePipeline,
    layouts: Layouts,
    bufs: Buffers,
    /// Rest angle and last angle per fold.
    states: Buffer,
    /// The two triangles of every fold.
    triangles: Vec<[u32; 2]>,
    speeds: Vec<Speed>,
    /// Fastest elastic rate that is no sliver's, 1/s².
    usual: f64,
    /// Substeps per second that the folds of the last frame asked for.
    urge: f32,
    dt: f32,
    count: usize,
    stride: usize,
    static_flags: u32,
    binds: Option<Binds>,
    folds: usize,
    nodes: usize,
    nodes_hi: usize,
    ends: usize,
    n8_pad: usize,
    n4_pad: usize,
    nc: usize,
    push_groups: u32,
}

impl Bending {
    pub fn new(core: &Core, cloth: &Assembly) -> Result<Self> {
        let ctx = &core.ctx;
        let net = Net::new(cloth);
        let packed = net.pack_nodes();
        let stiff = net.speeds.iter().any(|s| s.elastic > 0.);
        let states: Vec<[f32; 2]> = cloth.hinges.iter().map(|h| [h.angle, UNKNOWN]).collect();
        let mut static_flags = 0u32;
        if !packed.extra.is_empty() {
            static_flags |= FLAG_SPOKE_OVERFLOW;
        }
        if net.has_slip {
            static_flags |= FLAG_HAS_SLIP;
        }

        use Access::{Read as R, Uniform as U, Write as W};
        let layouts = Layouts {
            measure: gpu::layout(ctx, "bend measure", &[U, R, R, R, R, R, W, W, W], false),
            gather: gpu::layout(ctx, "bend gather", &[U, R, R, R, R, R, W, W, W, W], false),
            reangle: gpu::layout(ctx, "bend reangle", &[U, R, R, R, R, W], false),
            follow: gpu::layout(ctx, "bend follow", &[U, R, R, R, R, R, R, W], false),
            torque: gpu::layout(ctx, "bend torque", &[U, R, R, W], false),
            push: gpu::layout(
                ctx,
                "bend push",
                &[U, R, R, R, R, R, R, R, R, R, R, R, W],
                true,
            ),
        };
        let module = gpu::shader(ctx, "cloth bending", include_str!("bend.wgsl"));
        let kernel = |entry, layout| gpu::kernel(ctx, &module, entry, &core.layout, Some(layout));

        let states = gpu::upload(ctx, "cloth fold angles", &states)?;
        let (folds, nodes, ends) = (net.fold_ids.len(), packed.nodes.len(), packed.ends.len());
        let (n8_pad, n4_pad, nc) = (net.fans.n8_pad, net.fans.n4_pad, net.fans.nc);
        let push_groups = (n8_pad / TILE + n4_pad / TILE + nc.div_ceil(TILE)) as u32;
        let blank = |label, len| gpu::storage::<V>(ctx, label, len, Usage::empty());
        let bufs = Buffers {
            fold_ids: gpu::upload(ctx, "cloth fold ids", &net.fold_ids)?,
            fold_heights: gpu::upload(ctx, "cloth fold heights", &net.fold_heights)?,
            slips: gpu::upload(ctx, "cloth creases", &net.slips)?,
            ends: gpu::upload(ctx, "cloth ends of folds", &packed.ends)?,
            nodes: gpu::upload(ctx, "cloth nodes", &packed.nodes)?,
            ell_lo: gpu::upload(ctx, "cloth ell spokes lo", &packed.ell_lo)?,
            ell_hi: gpu::upload(ctx, "cloth ell spokes hi", &packed.ell_hi)?,
            spokes: gpu::upload(ctx, "cloth overflow spokes", &packed.extra)?,
            vperm: gpu::upload(ctx, "cloth bend vperm", &net.fans.vperm)?,
            fan8_vf: gpu::upload(ctx, "cloth bend fan8 vf", &net.fans.fan8_vf)?,
            fan8_g: gpu::upload(ctx, "cloth bend fan8 g", &net.fans.fan8_g)?,
            fan8_deg: gpu::upload(ctx, "cloth bend fan8 deg", &net.fans.fan8_deg)?,
            fan4_vf: gpu::upload(ctx, "cloth bend fan4 vf", &net.fans.fan4_vf)?,
            fan4_g: gpu::upload(ctx, "cloth bend fan4 g", &net.fans.fan4_g)?,
            starts: gpu::upload(ctx, "cloth first shares", &net.fans.starts)?,
            shares: gpu::upload(ctx, "cloth overflow shares", &net.fans.shares)?,
            stress: blank("cloth bending stress", nodes)?,
            turns: blank("cloth fold turns", folds)?,
            base_angle: gpu::storage::<f32>(ctx, "cloth fold base angle", folds, Usage::empty())?,
            first: blank("cloth first moments", nodes)?,
            moments: blank("cloth moments", nodes)?,
            flight: blank("cloth free flight", core.vertices)?,
            fold_val: gpu::storage::<f32>(ctx, "cloth fold scalar", folds, Usage::empty())?,
            moves: [
                blank("cloth bending moves", core.vertices)?,
                blank("cloth bending moves", core.vertices)?,
            ],
        };
        Ok(Self {
            measure: kernel("measure", &layouts.measure),
            gather: kernel("gather", &layouts.gather),
            reangle: kernel("reangle", &layouts.reangle),
            follow: kernel("follow", &layouts.follow),
            torque: kernel("torque", &layouts.torque),
            push: kernel("push", &layouts.push),
            layouts,
            bufs,
            states,
            triangles: cloth.hinges.iter().map(|h| h.triangles).collect(),
            usual: quantile(&net.speeds, URGE_TAIL, |s| s.elastic),
            urge: 0.,
            speeds: net.speeds,
            dt: 0.,
            count: 0,
            stride: size_of::<Pass>()
                .next_multiple_of(ctx.device.limits().min_uniform_buffer_offset_alignment as usize),
            static_flags,
            binds: None,
            folds: if stiff { folds } else { 0 },
            nodes,
            nodes_hi: packed.nodes_hi,
            ends: if stiff { ends } else { 0 },
            n8_pad,
            n4_pad,
            nc,
            push_groups,
        })
    }

    fn plan(&mut self, core: &Core, dt: f32) {
        let ctx = &core.ctx;
        let step = f64::from(dt);
        self.count = passes(&self.speeds, step);
        let (passes, reach, part) = chebyshev(self.count);
        let mut bytes = vec![0u8; self.stride * self.count];
        for (k, (slot, [carry, scale])) in
            bytes.chunks_exact_mut(self.stride).zip(passes).enumerate()
        {
            let mut flags = self.static_flags;
            if k == 0 {
                flags |= FLAG_FIRST;
            }
            if k + 1 == self.count {
                flags |= FLAG_LAST;
            }
            if k == 1 {
                flags |= FLAG_SECOND;
            }
            let pass = Pass {
                carry: carry as f32,
                step: (scale * step * step) as f32,
                room: (reach / (step * step)) as f32,
                flags,
                part: part as f32,
                usual: (self.usual / CALM) as f32,
                folds: self.folds as u32,
                nodes: self.nodes as u32,
                ends: self.ends as u32,
                nodes_hi: self.nodes_hi as u32,
                n8_pad: self.n8_pad as u32,
                n4_pad: self.n4_pad as u32,
                nc: self.nc as u32,
                pad: [0; 3],
            };
            slot[..size_of::<Pass>()].copy_from_slice(bytemuck::bytes_of(&pass));
        }
        let uniform = ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("cloth bending passes"),
            size: bytes.len() as u64,
            usage: Usage::UNIFORM | Usage::COPY_DST,
            mapped_at_creation: false,
        });
        ctx.queue.write_buffer(&uniform, 0, &bytes);
        let b = &self.bufs;
        let l = &self.layouts;
        let [one, two] = &b.moves;
        self.binds = Some(Binds {
            measure: bind_with_pass(
                ctx,
                "bend measure",
                &l.measure,
                &uniform,
                &[
                    &b.fold_ids,
                    &b.fold_heights,
                    &b.slips,
                    &b.ends,
                    &b.stress,
                    &self.states,
                    &b.turns,
                    &b.base_angle,
                ],
            ),
            gather: bind_with_pass(
                ctx,
                "bend gather",
                &l.gather,
                &uniform,
                &[
                    &b.nodes, &b.ell_lo, &b.ell_hi, &b.spokes, &b.turns, &b.flight, &b.stress,
                    &b.first, &b.moments,
                ],
            ),
            reangle: [one, two].map(|here| {
                bind_with_pass(
                    ctx,
                    "bend reangle",
                    &l.reangle,
                    &uniform,
                    &[&b.fold_ids, &b.base_angle, &b.flight, here, &b.fold_val],
                )
            }),
            follow: bind_with_pass(
                ctx,
                "bend follow",
                &l.follow,
                &uniform,
                &[
                    &b.nodes,
                    &b.ell_lo,
                    &b.ell_hi,
                    &b.spokes,
                    &b.first,
                    &b.fold_val,
                    &b.moments,
                ],
            ),
            torque: bind_with_pass(
                ctx,
                "bend torque",
                &l.torque,
                &uniform,
                &[&b.ends, &b.moments, &b.fold_val],
            ),
            push: [[one, two], [two, one]].map(|[here, other]| {
                bind_with_pass(
                    ctx,
                    "bend push",
                    &l.push,
                    &uniform,
                    &[
                        &b.flight,
                        &b.fold_val,
                        &b.vperm,
                        &b.fan8_vf,
                        &b.fan8_g,
                        &b.fan8_deg,
                        &b.fan4_vf,
                        &b.fan4_g,
                        &b.starts,
                        &b.shares,
                        here,
                        other,
                    ],
                )
            }),
        });
        self.dt = dt;
    }
}

impl Stage for Bending {
    fn begin_frame(&mut self, core: &Core, _: &Frame, dt: f32, _: f32) -> Result<()> {
        if self.folds > 0 && self.dt != dt {
            self.plan(core, dt);
        }
        Ok(())
    }

    fn encode(&self, core: &Core, pass: &mut ComputePass<'_>, _: Tick) {
        let Some(binds) = &self.binds else { return };
        for k in 0..self.count {
            let side = k % 2;
            if k == 0 {
                pass.set_pipeline(&self.measure);
                pass.set_bind_group(1, &binds.measure, &[]);
                core.dispatch(pass, self.folds, WG_FOLD);
                pass.set_pipeline(&self.gather);
                pass.set_bind_group(1, &binds.gather, &[]);
                core.dispatch(pass, self.nodes, TILE as u32);
            } else {
                pass.set_pipeline(&self.reangle);
                pass.set_bind_group(1, &binds.reangle[side], &[]);
                core.dispatch(pass, self.folds, WG_FOLD);
                pass.set_pipeline(&self.follow);
                pass.set_bind_group(1, &binds.follow, &[]);
                core.dispatch(pass, self.nodes, TILE as u32);
            }
            pass.set_pipeline(&self.torque);
            pass.set_bind_group(1, &binds.torque, &[]);
            core.dispatch(pass, self.ends, WG_TORQUE);
            pass.set_pipeline(&self.push);
            pass.set_bind_group(1, &binds.push[side], &[(k * self.stride) as u32]);
            pass.dispatch_workgroups(self.push_groups, 1, 1);
        }
    }

    fn done(&mut self, status: &[u32]) {
        let whole = status[STATUS_BEND_URGE] as f64;
        let frac = status[super::sim::STATUS_BEND_URGE_FRAC] as f64 / 4_294_967_296.;
        self.urge = (whole + frac) as f32;
    }

    fn substeps(&self, seconds: f32) -> u32 {
        (self.urge * seconds).ceil() as u32
    }

    fn state(&self) -> Vec<&Buffer> {
        vec![&self.states, &self.bufs.stress]
    }

    /// Folds are known by their two triangles. Those across the new seams start at rest.
    /// Creases wait one substep for the moments of the new nodes.
    fn resume(&mut self, core: &Core, before: &dyn Stage) -> Result<()> {
        let before: &dyn Any = before;
        let before = before.downcast_ref::<Self>().ok_or("the folds were lost")?;
        let known: HashMap<[u32; 2], usize> = (0..)
            .zip(&before.triangles)
            .map(|(i, &pair)| (pair, i))
            .collect();
        self.urge = before.urge;
        let mut encoder = core.ctx.device.create_command_encoder(&Default::default());
        let from: Vec<Option<usize>> = self
            .triangles
            .iter()
            .map(|pair| known.get(pair).copied())
            .collect();
        let mut to = 0;
        for run in from.chunk_by(|a, b| a.map(|a| a + 1) == *b) {
            if let Some(first) = run[0] {
                let bytes = |folds: usize| (folds * size_of::<[f32; 2]>()) as u64;
                let (first, len) = (bytes(first), bytes(run.len()));
                encoder.copy_buffer_to_buffer(&before.states, first, &self.states, bytes(to), len);
            }
            to += run.len();
        }
        core.ctx.queue.submit([encoder.finish()]);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::super::testing::{cotton, sheet};
    use super::super::{Config, Garment, Rest, RestFold, Simulation};
    use super::*;
    use glam::{DVec3, Vec3};
    use std::f64::consts::{PI, TAU};

    fn gpu() -> bool {
        ba_fluid_gpu::gpu_context::gpu_available()
    }

    fn floating(fps: f32, substeps: u32) -> Config {
        Config {
            fps,
            gravity: [0.; 3],
            substeps: Some(substeps),
            ..Default::default()
        }
    }

    fn bending_only(config: Config, g: &Garment) -> Simulation {
        let mut sim = Simulation::new(config, std::slice::from_ref(g), &[]).unwrap();
        sim.keep::<Bending>();
        sim
    }

    fn random(seed: &mut u32) -> f32 {
        *seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        (*seed >> 8) as f32 / (1 << 24) as f32 - 0.5
    }

    /// Pairs of triangles far from each other, each in its own pose, all with
    /// the same flat pattern.
    fn pairs(
        poses: &[[DVec3; 4]],
        pattern: [[f32; 2]; 4],
        fabric: super::super::Material,
    ) -> Garment {
        let mut points = vec![];
        let mut faces = vec![];
        let mut corners = vec![];
        for pose in poses {
            let i = points.len() as u32;
            points.extend(pose.map(|p| p.as_vec3().to_array()));
            faces.extend([[i, i + 1, i + 2], [i + 1, i, i + 3]]);
            let [a, b, c, d] = pattern;
            corners.extend([[a, b, c], [b, a, d]]);
        }
        let mut g = Garment::new("pairs", points, faces, fabric);
        g.rest = Rest::Pattern { corners };
        g.folds = RestFold::Flat;
        g
    }

    fn angle([a, b, c, d]: [DVec3; 4]) -> f64 {
        let e = b - a;
        let (l, r) = (e.cross(c - a), (d - a).cross(e));
        e.normalize().dot(l.cross(r)).atan2(l.dot(r))
    }

    /// Torque per radian of a fold that has no neighbours.
    fn alone(cloth: &Assembly, k: usize) -> f64 {
        let own = cloth.spokes.iter().filter(|s| s.hinge as usize == k);
        own.map(|s| f64::from(s.moment.length_squared())).sum()
    }

    const PATTERN: [[f32; 2]; 4] = [[0., 0.], [0.005, 0.], [0.001, 0.004], [0.004, -0.006]];

    /// The pattern, folded by `angle` and away from the axes.
    fn folded(angle: f64) -> [DVec3; 4] {
        let [a, b, c, d] = PATTERN.map(|p| DVec3::new(p[0].into(), p[1].into(), 0.));
        let (s, co) = angle.sin_cos();
        let d = DVec3::new(d.x, d.y * co, d.y * s);
        let turn = glam::DQuat::from_euler(glam::EulerRot::XYZ, 0.4, -1.1, 2.);
        [a, b, c, d].map(|p| turn * p)
    }

    #[test]
    fn torques_are_the_slope_of_the_bending_energy() {
        if !gpu() {
            return;
        }
        let wanted: Vec<f64> = (-31..=31)
            .filter(|k| *k != 0)
            .map(|k| f64::from(k) * 0.1)
            .collect();
        let poses: Vec<_> = wanted.iter().map(|a| folded(*a)).collect();
        let mut fabric = cotton();
        fabric.damping[1] = 0.;
        let g = pairs(&poses, PATTERN, fabric);
        let cloth = Assembly::new(std::slice::from_ref(&g)).unwrap();
        let sim = {
            // Short enough that the step is the force.
            let mut sim = bending_only(floating(3e4, 1), &g);
            sim.advance(&Frame::default()).unwrap();
            sim
        };
        let v = sim.velocity().unwrap();
        for (k, pose) in poses.iter().enumerate() {
            let sign = angle(*pose);
            assert!((sign - wanted[k]).abs() < 1e-6, "{sign} {}", wanted[k]);
            let rigidity = alone(&cloth, k);
            let energy = |p: [DVec3; 4]| 0.5 * rigidity * angle(p).powi(2);
            let force = |i: usize| {
                DVec3::from_array([DVec3::X, DVec3::Y, DVec3::Z].map(|axis| {
                    let mut p = *pose;
                    p[i] += axis * 1e-8;
                    let up = energy(p);
                    p[i] -= axis * 2e-8;
                    (energy(p) - up) / 2e-8
                }))
            };
            let forces = [0, 1, 2, 3].map(force);
            let size = forces.iter().map(|f| f.length()).fold(0., f64::max);
            for (i, want) in forces.iter().enumerate() {
                let w = f64::from(cloth.inverse_mass[4 * k + i]);
                let [x, y, z, _] = v[4 * k + i].map(f64::from);
                let got = DVec3::new(x, y, z) * 3e4 / w;
                assert!(
                    (got - *want).length() < 0.01 * size,
                    "{}: {got} {want}",
                    wanted[k]
                );
            }
        }
    }

    #[test]
    fn a_fold_pushed_past_half_a_turn_opens_the_way_it_closed() {
        if !gpu() {
            return;
        }
        let poses = [folded(3.), folded(-3.)];
        let mut fabric = cotton();
        fabric.damping[1] = 0.;
        fabric.bend = [1e-7; 3];
        let g = pairs(&poses, PATTERN, fabric);
        let cloth = Assembly::new(std::slice::from_ref(&g)).unwrap();
        // Whole cloth, as triangles that stretch turn motion into folding work.
        let config = Config {
            self_collision: false,
            air_density: 0.,
            ..floating(4000., 1)
        };
        let mut sim = Simulation::new(config, std::slice::from_ref(&g), &[]).unwrap();
        // Swing the second triangle through the first.
        let mut v = vec![[0f32; 4]; 8];
        for (k, pose) in poses.iter().enumerate() {
            let [a, b, c, d] = *pose;
            let axis = (b - a).normalize() * [1., -1.][k];
            for (p, spin, i) in [(c, -100., 2), (d, 100., 3)] {
                let u = axis.cross(p - a) * spin;
                v[4 * k + i] = u.extend(0.).as_vec4().to_array();
            }
        }
        sim.set_velocity(&v);
        let mut last = [3., -3.];
        let (mut most, mut least) = (0f64, last);
        let kinetic = |sim: &Simulation| -> f64 {
            let v = sim.velocity().unwrap();
            let each = v.iter().zip(&cloth.inverse_mass);
            each.map(|(v, w)| 0.5 * f64::from(Vec3::new(v[0], v[1], v[2]).length_squared() / w))
                .sum()
        };
        let stored = |last: &[f64; 2]| -> f64 {
            let each = last.iter().zip(0..);
            each.map(|(a, k)| 0.5 * alone(&cloth, k) * a * a).sum()
        };
        let start = kinetic(&sim) + stored(&last);
        for _ in 0..400 {
            let points = sim.advance(&Frame::default()).unwrap();
            for (k, last) in last.iter_mut().enumerate() {
                let p = [0, 1, 2, 3].map(|i| Vec3::from(points[4 * k + i]).as_dvec3());
                let a = angle(p);
                *last = a + TAU * ((*last - a) / TAU).round();
                most = most.max(last.abs());
                if last.abs() < least[k].abs() {
                    least[k] = *last;
                }
            }
            let now = kinetic(&sim) + stored(&last);
            assert!(now < 1.02 * start, "{now} {start}");
        }
        assert!(most > PI, "never crossed: {most}");
        assert!(least[0] < 1. && least[1] > -1., "{least:?}");
    }

    #[test]
    fn triangles_without_area_do_not_fly_apart() {
        if !gpu() {
            return;
        }
        // The last pair is whole.
        let poses: Vec<_> = [0., 1e-9, 1e-7, 1e-6, 1e-5, 1e-4, 4e-3]
            .iter()
            .flat_map(|height| {
                let mut one = folded(2.);
                // The third corner sinks into the edge.
                let foot = one[0] + (one[1] - one[0]) * 0.3;
                one[2] = foot + (one[2] - foot).normalize() * *height;
                let mut two = folded(-1.);
                two[3] = two[0].lerp(two[1], 0.6) + (two[3] - two[0]).normalize() * *height;
                [one, two]
            })
            .collect();
        let mut fabric = cotton();
        fabric.bend = [1e-3; 3];
        let g = pairs(&poses, PATTERN, fabric);
        let mut sim = bending_only(floating(1000., 1), &g);
        let points = sim.advance(&Frame::default()).unwrap();
        let each = points.iter().zip(&g.positions);
        let moved: Vec<f32> = each
            .map(|(p, q)| Vec3::from(*p).distance(Vec3::from(*q)))
            .collect();
        let most = |of: &[f32]| of.iter().copied().fold(0., f32::max);
        let (flat, whole) = moved.split_at(moved.len() - 8);
        assert!(most(flat) < 1.5 * most(whole), "{moved:?}");
    }

    /// Flat pattern in a crumpled start.
    fn crumpled(n: usize, size: f32, amount: f32) -> Garment {
        let (flat, faces) = sheet(n, n, [size, size], 0.);
        let mut g = Garment::new("sheet", flat.clone(), faces, cotton());
        g.rest = Rest::Shape {
            positions: flat,
            warp: [0., 1., 0.],
        };
        g.folds = RestFold::Flat;
        let mut seed = 9;
        for v in g.positions.iter_mut().flatten() {
            *v += amount * random(&mut seed);
        }
        g
    }

    #[test]
    fn folds_never_move_or_spin_the_whole() {
        if !gpu() {
            return;
        }
        let g = crumpled(16, 0.2, 0.004);
        let cloth = Assembly::new(std::slice::from_ref(&g)).unwrap();
        let mut sim = bending_only(floating(24., 40), &g);
        let (mut most, mut whirl) = (0f64, 0f64);
        for _ in 0..6 {
            let points = sim.advance(&Frame::default()).unwrap();
            let v = sim.velocity().unwrap();
            let (mut linear, mut angular) = (DVec3::ZERO, DVec3::ZERO);
            let (mut all, mut spin) = (0., 0.);
            for ((p, v), w) in points.iter().zip(v).zip(&cloth.inverse_mass) {
                let p = Vec3::from(*p).as_dvec3();
                let push = Vec3::new(v[0], v[1], v[2]).as_dvec3() / f64::from(*w);
                linear += push;
                angular += p.cross(push);
                all += push.length();
                spin += p.length() * push.length();
            }
            // Against the largest push so far: the cloth calms, rounding does not.
            most = most.max(all);
            whirl = whirl.max(spin);
            println!("{} {}", linear.length() / most, angular.length() / whirl);
            assert!(linear.length() < 1e-3 * most, "{linear} of {most}");
            assert!(angular.length() < 1e-3 * whirl, "{angular} of {whirl}");
        }
    }

    #[test]
    fn stiff_cloth_on_a_fine_mesh_calms_down() {
        if !gpu() {
            return;
        }
        // Thick leather with 2 mm edges, hundreds of times past what one explicit
        // step could take, and crumpled by half an edge.
        let mut g = crumpled(32, 0.064, 0.001);
        g.materials[0] = super::super::Material::leather();
        let mut sim = Simulation::new(floating(24., 40), std::slice::from_ref(&g), &[]).unwrap();
        for _ in 0..4 {
            sim.advance(&Frame::default()).unwrap();
        }
        let v = sim.velocity().unwrap();
        let speed = v
            .iter()
            .map(|v| Vec3::new(v[0], v[1], v[2]).length_squared());
        let speed = (speed.sum::<f32>() / v.len() as f32).sqrt();
        assert!(speed < 0.005, "{speed}");
    }
    #[test]
    fn passes_follow_every_decay_rate_within_reach() {
        for count in [1, 2, 3, 4, 8, 20] {
            let (passes, reach, part) = chebyshev(count);
            let decay = |z: f64| {
                let (mut last, mut now) = (1., 1.);
                for [carry, step] in &passes {
                    let next = now + carry * (now - last) - step * z * now;
                    (last, now) = (now, next);
                }
                1. - part * (1. - now)
            };
            assert!((decay(1e-6) - (1. - 1e-6)).abs() < 1e-10);
            assert!(reach > 0.68 * (count * count) as f64, "{count}: {reach}");
            for k in 0..=1000 {
                let z = reach * f64::from(k) / 1000.;
                let left = decay(z);
                assert!((-1e-9..=1.).contains(&left), "{count} {z}: {left}");
                assert!(left < 0.301 || z < 0.75 * reach, "{count} {z}: {left}");
            }
        }
    }

    #[test]
    fn the_bound_on_the_fastest_fold_is_safe_and_close() {
        for (uneven, crushed) in [(0., 0.), (0.004, 0.), (0.004, 0.01), (0., 0.1)] {
            let mut g = crumpled(12, 0.12, 0.);
            let mut seed = 5;
            for v in g.positions.iter_mut().flat_map(|p| &mut p[..2]) {
                *v += uneven * random(&mut seed);
            }
            g.rest = Rest::Shape {
                positions: g.positions.clone(),
                warp: [0., 1., 0.],
            };
            let cloth = Assembly::new(std::slice::from_ref(&g)).unwrap();
            let net = Net::new(&cloth);
            let bound = net.nodes.iter().map(|n| n.fastest).fold(0., f32::max);
            // Any pose: the triangles may face anywhere.
            let shape: Vec<Vec3> = cloth
                .positions
                .iter()
                .map(|p| {
                    let away = [0; 3].map(|_| crushed * random(&mut seed));
                    Vec3::from(*p) + Vec3::from(away)
                })
                .collect();
            let mut ways: Vec<Vec3> = shape
                .iter()
                .map(|_| Vec3::from([0; 3].map(|_| random(&mut seed))))
                .collect();
            let mut fastest = 0.;
            for _ in 0..500 {
                let mut forces = vec![Vec3::ZERO; ways.len()];
                for node in 0..net.nodes.len() {
                    let v = net.nodes[node].vertex as usize;
                    let [first, end] = net.nodes[node].spokes.map(|k| k as usize);
                    // Weights of the whole triangles, turned any way.
                    let own: Vec<_> = net.spokes[first..end]
                        .iter()
                        .flat_map(|s| {
                            let h = &cloth.hinges[s.fold as usize];
                            let end = usize::from(h.ids[0] as usize != v);
                            let (along, left, right) =
                                (h.ids[1 - end], h.ids[2 + end], h.ids[3 - end]);
                            let at = |i: u32| shape[i as usize] - shape[v];
                            let [e, p, q] = [at(along), at(left), at(right)];
                            let [l, r] = [e.cross(p), q.cross(e)].map(|n| n.normalize());
                            let sides = [0, 1].map(|side| {
                                let t = h.triangles[side ^ end] as usize;
                                let rest = |id: u32| {
                                    let k = cloth.triangles[t].iter().position(|&i| i == id);
                                    cloth.corners[t][k.unwrap()]
                                };
                                let a = rest(v as u32);
                                let e = rest(along) - a;
                                let c = rest([left, right][side]) - a;
                                (
                                    e.length() / e.perp_dot(c).abs(),
                                    e.dot(c) / e.length_squared(),
                                )
                            });
                            let m = Vec3::from(s.moment);
                            let [(a, f), (b, g)] = sides;
                            [
                                (v, m, l * a * (1. - f) + r * b * (1. - g)),
                                (along as usize, m, l * a * f + r * b * g),
                                (left as usize, m, -l * a),
                                (right as usize, m, -r * b),
                            ]
                        })
                        .collect();
                    let moment = own
                        .iter()
                        .fold(Vec3::ZERO, |sum, (i, m, g)| sum + *m * g.dot(ways[*i]));
                    for (i, m, g) in own {
                        forces[i] += g * m.dot(moment);
                    }
                }
                let size = ways.iter().map(|w| w.length_squared()).sum::<f32>().sqrt();
                for ((way, force), w) in ways.iter_mut().zip(&forces).zip(&cloth.inverse_mass) {
                    *way = *force * *w;
                }
                fastest = ways.iter().map(|w| w.length_squared()).sum::<f32>().sqrt() / size;
                ways.iter_mut().for_each(|w| *w /= fastest * size);
            }
            println!("{uneven} {crushed}: bound {bound} fastest {fastest}");
            assert!(bound > fastest, "{bound} {fastest}");
            assert!(bound < 2. * fastest || crushed > 0., "{bound} {fastest}");
        }
    }

    #[test]
    fn a_sharp_fold_in_stiff_cloth_opens_with_no_more_than_its_energy() {
        if !gpu() {
            return;
        }
        let (columns, rows, edge) = (6, 17, 0.0025);
        let (flat, faces) = sheet(columns, rows, [6. * edge, 17. * edge], 0.);
        let fold = flat[8 * (columns + 1)][1];
        for substeps in [40, 80] {
            let fabric = super::super::Material::linen();
            let mut g = Garment::new("strip", flat.clone(), faces.clone(), fabric);
            g.rest = Rest::Shape {
                positions: flat.clone(),
                warp: [0., 1., 0.],
            };
            g.folds = RestFold::Flat;
            // One row up and the others back over the lower half.
            for p in g.positions.iter_mut().filter(|p| p[1] > fold + 1e-6) {
                *p = [p[0], fold + edge - (p[1] - fold), edge];
            }
            let config = Config {
                air_density: 0.,
                self_collision: false,
                ..floating(24., substeps)
            };
            let cloth = Assembly::new(std::slice::from_ref(&g)).unwrap();
            let stored: f64 = cloth
                .nodes
                .iter()
                .map(|node| {
                    let spokes = cloth.spokes[node.spokes.clone()].iter();
                    let moment = spokes.fold(Vec3::ZERO, |m, s| {
                        let p = cloth.hinges[s.hinge as usize].ids;
                        let p = p.map(|i| Vec3::from(g.positions[i as usize]).as_dvec3());
                        m + s.moment * angle(p) as f32
                    });
                    let square = f64::from(moment.length_squared());
                    0.5 * square * (1. + 0.5 * f64::from(node.hardening) * square)
                })
                .sum();
            let mut sim = Simulation::new(config, std::slice::from_ref(&g), &[]).unwrap();
            let mut most = 0f64;
            for _ in 0..12 {
                sim.advance(&Frame::default()).unwrap();
                let v = sim.velocity().unwrap();
                let each = v.iter().zip(&cloth.inverse_mass);
                let kinetic = each.map(|(v, w)| {
                    0.5 * f64::from(Vec3::new(v[0], v[1], v[2]).length_squared() / w)
                });
                most = most.max(kinetic.sum());
            }
            assert!(most < stored, "{substeps}: {most} of {stored}");
        }
    }

    /// Angle a strip opens to after its middle centimetre lay folded for a second
    /// and a half, 180° when it forgets the fold. Weightless it returns to its rest
    /// shape, so the angles that its threads kept tell without letting it go.
    fn recovery(fabric: super::super::Material) -> f64 {
        let (columns, clamp, loose, edge) = (6, 3, 4, 0.0025f32);
        let rows = 2 * clamp + loose;
        let size = [columns as f32 * edge, rows as f32 * edge];
        let (mut flat, faces) = sheet(columns, rows, size, 0.);
        // The loose part starts at 0.
        flat.iter_mut()
            .for_each(|p| p[1] += 0.5 * size[1] - clamp as f32 * edge);
        let length = loose as f32 * edge;
        let gap = 2.2 * fabric.thickness;
        let mut g = Garment::new("strip", flat.clone(), faces, fabric);
        g.rest = Rest::Shape {
            positions: flat.clone(),
            warp: [0., 1., 0.],
        };
        g.folds = RestFold::Flat;
        let held = |p: &[f32; 3]| p[1] < 1e-6 || p[1] > length - 1e-6;
        g.pins = flat.iter().map(|p| f32::from(held(p))).collect();
        let config = Config {
            self_collision: false,
            air_density: 0.,
            gravity: [0.; 3],
            ..Default::default()
        };
        let mut sim = Simulation::new(config, std::slice::from_ref(&g), &[]).unwrap();
        for frame in 1..=84 {
            // Around in a circle, then together.
            let a = std::f32::consts::PI * (frame as f32 / 24.).min(1.);
            let shut = ((frame as f32 - 24.) / 24.).clamp(0., 1.);
            let (s, c) = a.sin_cos();
            let round = length / a;
            let high = (1. - shut) * round * (1. - c) + shut * gap;
            let mut targets = flat.clone();
            for p in targets.iter_mut().filter(|p| p[1] > length - 1e-6) {
                let along = p[1] - length;
                *p = [p[0], round * s + along * c, high + along * s];
            }
            let frame = Frame {
                targets: &targets,
                ..Default::default()
            };
            sim.advance(&frame).unwrap();
        }
        let states = &sim.stage::<Bending>().states;
        let count = Assembly::new(&[g.clone()]).unwrap().hinges.len();
        let states: Vec<[f32; 2]> = sim.core().ctx.read_buffer_typed(states, count).unwrap();
        // Along the middle column every fold turns by its share across the strip.
        let cloth = Assembly::new(&[g]).unwrap();
        let mut kept = 0.;
        for (h, state) in cloth.hinges.iter().zip(&states) {
            let [a, b] = [0, 1].map(|k| flat[h.ids[k] as usize]);
            kept += f64::from(state[0] * (b[0] - a[0]).abs() / size[0]);
        }
        180. - kept.abs().to_degrees()
    }

    #[test]
    fn linen_keeps_a_fold_that_wool_forgets() {
        if !gpu() {
            return;
        }
        let of = |name: &str| recovery(super::super::Material::named(name).unwrap());
        let found = super::super::Material::NAMES.map(|name| {
            let angle = of(name);
            println!("{name:16} {angle:4.0}°");
            (name, angle)
        });
        let of = |name: &str| found.iter().find(|f| f.0 == name).unwrap().1;
        // Published angles of finished cloth.
        assert!((60. ..100.).contains(&of("linen")));
        assert!((80. ..120.).contains(&of("cotton_poplin")));
        assert!((125. ..160.).contains(&of("wool_suiting")));
        assert!(of("linen") + 10. < of("cotton_poplin"));
    }

    #[test]
    fn pinch_vertex_has_one_flight_owner_and_stays_finite() {
        // Two separate folded triangle pairs meeting only at vertex 0.
        let points = vec![
            [0., 0., 0.],
            [0.01, 0., 0.],
            [0.005, 0.008, 0.002],
            [0.005, -0.008, 0.002],
            [-0.01, 0., 0.],
            [-0.005, -0.008, 0.002],
            [-0.005, 0.008, 0.002],
        ];
        let faces = vec![[0, 1, 2], [1, 0, 3], [0, 4, 5], [4, 0, 6]];
        let mut g = Garment::new("bowtie", points, faces, cotton());
        g.folds = RestFold::Flat;
        let cloth = Assembly::new(std::slice::from_ref(&g)).unwrap();
        let net = Net::new(&cloth);
        let mut counts = vec![0u32; cloth.positions.len()];
        let mut owners = vec![0u32; cloth.positions.len()];
        for node in &net.nodes {
            counts[node.vertex as usize] += 1;
            owners[node.vertex as usize] += node.owner;
        }
        assert!(
            counts[0] >= 2,
            "expected multiple nodes at pinch vertex: {counts:?}"
        );
        assert!(
            owners.iter().all(|&o| o == 1),
            "each vertex needs one owner: {owners:?}"
        );
        if !gpu() {
            return;
        }
        let mut sim = bending_only(floating(24., 10), &g);
        let out = sim.advance(&Frame::default()).unwrap();
        assert!(out.iter().flatten().all(|x| x.is_finite()));
    }

    #[test]
    fn single_triangle_without_folds_and_status_word_isolation() {
        if !gpu() {
            return;
        }
        let points = vec![[0., 0., 0.], [0.01, 0., 0.], [0., 0.01, 0.]];
        let g = Garment::new("one", points, vec![[0, 1, 2]], cotton());
        let mut sim = bending_only(floating(24., 4), &g);
        let out = sim.advance(&Frame::default()).unwrap();
        assert!(out.iter().flatten().all(|x| x.is_finite()));

        // `done` must read STATUS_BEND_URGE and ignore STATUS_CLOSE.
        let cloth = Assembly::new(std::slice::from_ref(&g)).unwrap();
        let mut bending = Bending::new(sim.core(), &cloth).unwrap();
        let mut status = [0u32; super::super::sim::STATUS_WORDS];
        status[super::super::sim::STATUS_CLOSE] = 50_000;
        status[STATUS_BEND_URGE] = 240;
        bending.done(&status);
        assert_eq!(bending.substeps(1. / 24.), 10);
    }
}
