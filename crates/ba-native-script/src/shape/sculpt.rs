//! Pure-Rust curve-driven organic & planar sculpt brushes with X-symmetry,
//! BVH surface projection, local adaptive refinement, and volume-preserving Taubin smooth.

use super::poly::edge_key;
use super::remesh::taubin_smooth;
use super::{bounds, check_size, count, diag, flag, num, orient, point, positive};
use crate::Geometry;
use anyhow::{Context, Result, bail, ensure};
use glam::{DVec3, Vec3};
use serde_json::{Value, json};
use std::collections::BTreeMap;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum BrushKind {
    Grab,
    Clay,
    Crease,
    Ridge,
    Pinch,
    Flatten,
    Inflate,
    Deflate,
    Smooth,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum Falloff {
    #[default]
    Smooth,
    Sharp,
    Sphere,
    Linear,
    Constant,
}

impl Falloff {
    fn parse(v: Option<&Value>, default: Self) -> Result<Self> {
        let Some(s) = v.filter(|x| !x.is_null()).and_then(Value::as_str) else {
            return Ok(default);
        };
        match s.trim().to_ascii_lowercase().as_str() {
            "smooth" => Ok(Self::Smooth),
            "sharp" => Ok(Self::Sharp),
            "sphere" | "round" => Ok(Self::Sphere),
            "linear" | "cone" => Ok(Self::Linear),
            "constant" | "flat" => Ok(Self::Constant),
            other => Err(diag::unknown(
                "BA302",
                "falloff",
                other,
                &["smooth", "sharp", "sphere", "linear", "constant"],
                |h| format!("\"{h}\""),
            )),
        }
    }

    #[inline]
    fn eval(self, t: f64) -> f64 {
        if t >= 1.0 {
            return 0.0;
        }
        let t = t.max(0.0);
        match self {
            Self::Smooth => (1.0 - t) * (1.0 - t) * (1.0 + 2.0 * t),
            Self::Sharp => {
                let u = 1.0 - t;
                u * u * u
            }
            Self::Sphere => (1.0 - t * t).max(0.0).sqrt(),
            Self::Linear => 1.0 - t,
            Self::Constant => 1.0,
        }
    }
}

/// Parse symmetry bitmask (`bit 0 = X, bit 1 = Y, bit 2 = Z`). Default is `1` (`"x"`).
fn parse_symmetry(v: Option<&Value>, default_mask: u8) -> Result<u8> {
    let Some(val) = v else {
        return Ok(default_mask);
    };
    if val.is_null() {
        return Ok(0);
    }
    if let Some(b) = val.as_bool() {
        return Ok(if b { 1 } else { 0 });
    }
    let Some(s) = val.as_str() else {
        bail!("error[BA302]: symmetry must be 'x', 'y', 'z', 'xy', 'xz', 'xyz', or false");
    };
    let clean = s.trim().to_ascii_lowercase();
    if matches!(clean.as_str(), "" | "none" | "false" | "off") {
        return Ok(0);
    }
    let mut mask = 0u8;
    for ch in clean.chars() {
        match ch {
            'x' => mask |= 1,
            'y' => mask |= 2,
            'z' => mask |= 4,
            _ => {
                return Err(diag::unknown(
                    "BA302",
                    "symmetry",
                    s,
                    &["x", "y", "z", "xy", "xz", "xyz", "none"],
                    |h| format!("\"{h}\""),
                ));
            }
        }
    }
    Ok(mask)
}

#[inline]
fn reflect_vec(mut v: DVec3, sym_bits: u8) -> DVec3 {
    if sym_bits & 1 != 0 {
        v.x = -v.x;
    }
    if sym_bits & 2 != 0 {
        v.y = -v.y;
    }
    if sym_bits & 4 != 0 {
        v.z = -v.z;
    }
    v
}

// --- Smooth vertex normals ---

fn compute_vertex_normals(g: &Geometry) -> Vec<DVec3> {
    let mut normals = vec![DVec3::ZERO; g.positions.len()];
    for &[a, b, c] in &g.indices {
        let pa = Vec3::from_array(g.positions[a as usize]).as_dvec3();
        let pb = Vec3::from_array(g.positions[b as usize]).as_dvec3();
        let pc = Vec3::from_array(g.positions[c as usize]).as_dvec3();
        // Area-weighted face normal
        let fn_raw = (pb - pa).cross(pc - pa);
        normals[a as usize] += fn_raw;
        normals[b as usize] += fn_raw;
        normals[c as usize] += fn_raw;
    }
    for n in &mut normals {
        *n = n.normalize_or_zero();
    }
    normals
}

// --- Fast Flat Triangle AABB BVH for O(log F) surface projection ---

struct BvhNode {
    lo: DVec3,
    hi: DVec3,
    left: u32,
    right_or_count: u32,
    is_leaf: bool,
}

struct TriBvh {
    nodes: Vec<BvhNode>,
    tri_order: Vec<usize>,
}

impl TriBvh {
    fn build(g: &Geometry) -> Self {
        let nt = g.indices.len();
        let mut tri_boxes: Vec<(DVec3, DVec3, DVec3)> = Vec::with_capacity(nt);
        for t in &g.indices {
            let a = Vec3::from_array(g.positions[t[0] as usize]).as_dvec3();
            let b = Vec3::from_array(g.positions[t[1] as usize]).as_dvec3();
            let c = Vec3::from_array(g.positions[t[2] as usize]).as_dvec3();
            let lo = a.min(b).min(c);
            let hi = a.max(b).max(c);
            tri_boxes.push((lo, hi, (a + b + c) / 3.0));
        }
        let mut tri_order: Vec<usize> = (0..nt).collect();
        let mut nodes = Vec::with_capacity(nt * 2);
        if nt > 0 {
            Self::build_rec(&tri_boxes, &mut tri_order, 0, nt, &mut nodes);
        }
        Self { nodes, tri_order }
    }

    fn build_rec(
        boxes: &[(DVec3, DVec3, DVec3)],
        order: &mut [usize],
        start: usize,
        end: usize,
        nodes: &mut Vec<BvhNode>,
    ) -> u32 {
        let mut lo = DVec3::splat(f64::INFINITY);
        let mut hi = DVec3::splat(f64::NEG_INFINITY);
        let mut c_lo = DVec3::splat(f64::INFINITY);
        let mut c_hi = DVec3::splat(f64::NEG_INFINITY);
        for &ti in &order[start..end] {
            lo = lo.min(boxes[ti].0);
            hi = hi.max(boxes[ti].1);
            c_lo = c_lo.min(boxes[ti].2);
            c_hi = c_hi.max(boxes[ti].2);
        }
        let idx = nodes.len() as u32;
        let cnt = end - start;
        if cnt <= 8 {
            nodes.push(BvhNode {
                lo,
                hi,
                left: start as u32,
                right_or_count: cnt as u32,
                is_leaf: true,
            });
            return idx;
        }
        nodes.push(BvhNode {
            lo,
            hi,
            left: 0,
            right_or_count: 0,
            is_leaf: false,
        });
        let ax = (c_hi - c_lo).max_position();
        let mid = start + cnt / 2;
        order[start..end].select_nth_unstable_by(cnt / 2, |&a, &b| {
            boxes[a].2[ax].total_cmp(&boxes[b].2[ax]).then_with(|| a.cmp(&b))
        });
        let left = Self::build_rec(boxes, order, start, mid, nodes);
        let right = Self::build_rec(boxes, order, mid, end, nodes);
        nodes[idx as usize].left = left;
        nodes[idx as usize].right_or_count = right;
        idx
    }

    fn nearest(&self, g: &Geometry, v_normals: &[DVec3], p: DVec3) -> (DVec3, DVec3) {
        if self.nodes.is_empty() {
            return (p, DVec3::Z);
        }
        let mut best_d2 = f64::INFINITY;
        let mut best_pt = p;
        let mut best_n = DVec3::Z;
        let mut stack = vec![0u32];

        while let Some(ni) = stack.pop() {
            let node = &self.nodes[ni as usize];
            let clamped = p.clamp(node.lo, node.hi);
            if (clamped - p).length_squared() > best_d2 {
                continue;
            }
            if node.is_leaf {
                let s = node.left as usize;
                let e = s + node.right_or_count as usize;
                for &ti in &self.tri_order[s..e] {
                    let t = g.indices[ti];
                    let a = Vec3::from_array(g.positions[t[0] as usize]).as_dvec3();
                    let b = Vec3::from_array(g.positions[t[1] as usize]).as_dvec3();
                    let c = Vec3::from_array(g.positions[t[2] as usize]).as_dvec3();
                    let (q, bu, bv, bw) = closest_pt_on_tri(p, a, b, c);
                    let d2 = (q - p).length_squared();
                    if d2 < best_d2 {
                        best_d2 = d2;
                        best_pt = q;
                        let n_interp = (v_normals[t[0] as usize] * bu
                            + v_normals[t[1] as usize] * bv
                            + v_normals[t[2] as usize] * bw)
                            .normalize_or_zero();
                        best_n = if n_interp.length_squared() > 0.25 {
                            n_interp
                        } else {
                            (b - a).cross(c - a).normalize_or_zero()
                        };
                    }
                }
            } else {
                let l = node.left;
                let r = node.right_or_count;
                let dl = (p.clamp(self.nodes[l as usize].lo, self.nodes[l as usize].hi) - p).length_squared();
                let dr = (p.clamp(self.nodes[r as usize].lo, self.nodes[r as usize].hi) - p).length_squared();
                if dl < dr {
                    if dr <= best_d2 {
                        stack.push(r);
                    }
                    if dl <= best_d2 {
                        stack.push(l);
                    }
                } else {
                    if dl <= best_d2 {
                        stack.push(l);
                    }
                    if dr <= best_d2 {
                        stack.push(r);
                    }
                }
            }
        }
        (best_pt, best_n)
    }
}

#[inline]
fn closest_pt_on_tri(p: DVec3, a: DVec3, b: DVec3, c: DVec3) -> (DVec3, f64, f64, f64) {
    let ab = b - a;
    let ac = c - a;
    let ap = p - a;
    let d1 = ab.dot(ap);
    let d2 = ac.dot(ap);
    if d1 <= 0.0 && d2 <= 0.0 {
        return (a, 1.0, 0.0, 0.0);
    }
    let bp = p - b;
    let d3 = ab.dot(bp);
    let d4 = ac.dot(bp);
    if d3 >= 0.0 && d4 <= d3 {
        return (b, 0.0, 1.0, 0.0);
    }
    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        let v = d1 / (d1 - d3);
        return (a + ab * v, 1.0 - v, v, 0.0);
    }
    let cp = p - c;
    let d5 = ab.dot(cp);
    let d6 = ac.dot(cp);
    if d6 >= 0.0 && d5 <= d6 {
        return (c, 0.0, 0.0, 1.0);
    }
    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        let w = d2 / (d2 - d6);
        return (a + ac * w, 1.0 - w, 0.0, w);
    }
    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        let w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        return (b + (c - b) * w, 0.0, 1.0 - w, w);
    }
    let sum = va + vb + vc;
    if sum.abs() <= 1e-30 {
        return (a, 1.0, 0.0, 0.0);
    }
    let inv = 1.0 / sum;
    let v = vb * inv;
    let w = vc * inv;
    (a + ab * v + ac * w, 1.0 - v - w, v, w)
}

// --- Curve spline upsampling & resampling ---

fn catmull_rom_upsample(pts: &[DVec3], per_span: usize) -> Vec<DVec3> {
    if pts.len() < 3 || per_span <= 1 {
        return pts.to_vec();
    }
    let n = pts.len();
    let mut out = Vec::with_capacity((n - 1) * per_span + 1);
    for i in 0..(n - 1) {
        let p0 = if i == 0 { pts[0] * 2.0 - pts[1] } else { pts[i - 1] };
        let p1 = pts[i];
        let p2 = pts[i + 1];
        let p3 = if i + 2 >= n { pts[n - 1] * 2.0 - pts[n - 2] } else { pts[i + 2] };
        for k in 0..per_span {
            let t = k as f64 / per_span as f64;
            let t2 = t * t;
            let t3 = t2 * t;
            let q = 0.5
                * ((p1 * 2.0)
                    + (-p0 + p2) * t
                    + (p0 * 2.0 - p1 * 5.0 + p2 * 4.0 - p3) * t2
                    + (-p0 + p1 * 3.0 - p2 * 3.0 + p3) * t3);
            out.push(q);
        }
    }
    out.push(*pts.last().unwrap());
    out
}

fn densify_polyline(pts: &[DVec3], max_step: f64) -> Vec<DVec3> {
    if pts.len() <= 1 || max_step <= 1e-9 {
        return pts.to_vec();
    }
    let mut out = Vec::with_capacity(pts.len() * 2);
    out.push(pts[0]);
    for w in pts.windows(2) {
        let len = (w[1] - w[0]).length();
        let steps = ((len / max_step).ceil() as usize).clamp(1, 256);
        for k in 1..=steps {
            out.push(w[0].lerp(w[1], k as f64 / steps as f64));
        }
    }
    out
}

#[derive(Clone, Copy)]
struct CurveSample {
    pos: DVec3,
    normal: DVec3,
    plane_center: DVec3,
    plane_normal: DVec3,
}

fn reflect_curve(samples: &[CurveSample], sym_bits: u8) -> Vec<CurveSample> {
    samples
        .iter()
        .map(|s| CurveSample {
            pos: reflect_vec(s.pos, sym_bits),
            normal: reflect_vec(s.normal, sym_bits),
            plane_center: reflect_vec(s.plane_center, sym_bits),
            plane_normal: reflect_vec(s.plane_normal, sym_bits),
        })
        .collect()
}

fn curve_bounds(samples: &[CurveSample], r: f64) -> (DVec3, DVec3) {
    let mut lo = DVec3::splat(f64::INFINITY);
    let mut hi = DVec3::splat(f64::NEG_INFINITY);
    for s in samples {
        lo = lo.min(s.pos);
        hi = hi.max(s.pos);
    }
    (lo - DVec3::splat(r), hi + DVec3::splat(r))
}

/// Find closest point on sampled curve, returning `(dist, interp_pos, interp_normal, interp_plane_center, interp_plane_normal)`.
fn closest_on_curve(samples: &[CurveSample], p: DVec3) -> (f64, DVec3, DVec3, DVec3, DVec3) {
    if samples.len() == 1 {
        let s = samples[0];
        return ((p - s.pos).length(), s.pos, s.normal, s.plane_center, s.plane_normal);
    }
    let mut best_d2 = f64::INFINITY;
    let mut best = (samples[0].pos, samples[0].normal, samples[0].plane_center, samples[0].plane_normal);
    for w in samples.windows(2) {
        let a = w[0].pos;
        let b = w[1].pos;
        let ab = b - a;
        let den = ab.length_squared();
        let t = if den > 1e-24 { ((p - a).dot(ab) / den).clamp(0.0, 1.0) } else { 0.0 };
        let q = a + ab * t;
        let d2 = (p - q).length_squared();
        if d2 < best_d2 {
            best_d2 = d2;
            let n = w[0].normal.lerp(w[1].normal, t).normalize_or_zero();
            let pc = w[0].plane_center.lerp(w[1].plane_center, t);
            let pn = w[0].plane_normal.lerp(w[1].plane_normal, t).normalize_or_zero();
            best = (q, n, pc, pn);
        }
    }
    (best_d2.sqrt(), best.0, best.1, best.2, best.3)
}

fn seg_curve_dist_sq(a: DVec3, b: DVec3, pts: &[DVec3]) -> f64 {
    if pts.is_empty() {
        return f64::INFINITY;
    }
    if pts.len() == 1 {
        let ab = b - a;
        let den = ab.length_squared();
        let t = if den > 1e-24 { ((pts[0] - a).dot(ab) / den).clamp(0.0, 1.0) } else { 0.0 };
        return (a + ab * t - pts[0]).length_squared();
    }
    let mid = (a + b) * 0.5;
    let mut best = f64::INFINITY;
    for q in [a, mid, b] {
        for w in pts.windows(2) {
            let d = w[1] - w[0];
            let den = d.length_squared();
            let t = if den > 1e-24 { ((q - w[0]).dot(d) / den).clamp(0.0, 1.0) } else { 0.0 };
            best = best.min((w[0] + d * t - q).length_squared());
        }
    }
    best
}

/// Local adaptive watertight triangle refinement inside the active symmetric brush footprint.
fn refine_for_stroke(
    g: &mut Geometry,
    raw_pts: &[DVec3],
    sym_mask: u8,
    radius: f64,
    bbox_diag: f64,
    fine: bool,
) -> Result<bool> {
    let target_edge = if fine {
        (radius * 0.36).max(bbox_diag * 0.0020)
    } else {
        (radius * 0.55).max(bbox_diag * 0.0032)
    };
    let reach = radius * 1.2;

    // Generate all symmetric curve copies for symmetric edge selection
    let mut sym_curves = Vec::new();
    for bits in 0..8u8 {
        if (bits & !sym_mask) == 0 {
            let c: Vec<DVec3> = raw_pts.iter().map(|&p| reflect_vec(p, bits)).collect();
            sym_curves.push(c);
        }
    }

    let mut any_refined = false;
    for _pass in 0..4 {
        let mut curve_lo = DVec3::splat(f64::INFINITY);
        let mut curve_hi = DVec3::splat(f64::NEG_INFINITY);
        for c in &sym_curves {
            for &p in c {
                curve_lo = curve_lo.min(p - DVec3::splat(reach));
                curve_hi = curve_hi.max(p + DVec3::splat(reach));
            }
        }

        let mut split_edges: BTreeMap<(u32, u32), u32> = BTreeMap::new();
        for t in &g.indices {
            for k in 0..3 {
                let u = t[k];
                let v = t[(k + 1) % 3];
                let ek = edge_key(u, v);
                if split_edges.contains_key(&ek) {
                    continue;
                }
                let pa = Vec3::from_array(g.positions[ek.0 as usize]).as_dvec3();
                let pb = Vec3::from_array(g.positions[ek.1 as usize]).as_dvec3();
                let elo = pa.min(pb);
                let ehi = pa.max(pb);
                if ehi.x < curve_lo.x || elo.x > curve_hi.x
                    || ehi.y < curve_lo.y || elo.y > curve_hi.y
                    || ehi.z < curve_lo.z || elo.z > curve_hi.z
                {
                    continue;
                }
                let len = (pb - pa).length();
                if len <= target_edge {
                    continue;
                }
                let mut min_d2 = f64::INFINITY;
                for c in &sym_curves {
                    min_d2 = min_d2.min(seg_curve_dist_sq(pa, pb, c));
                }
                if min_d2 <= (reach + len * 0.5).powi(2) {
                    split_edges.insert(ek, u32::MAX);
                }
            }
        }

        if split_edges.is_empty() {
            break;
        }
        check_size(
            g.positions.len().checked_add(split_edges.len()).context("sculpt vertex overflow")?,
            g.indices.len().checked_mul(4).context("sculpt triangle overflow")?,
        )?;

        for (&(u, v), mid_slot) in &mut split_edges {
            let pa = Vec3::from_array(g.positions[u as usize]).as_dvec3();
            let pb = Vec3::from_array(g.positions[v as usize]).as_dvec3();
            let mut m = (pa + pb) * 0.5;
            if (sym_mask & 1 != 0) && (pa.x + pb.x).abs() <= 1e-12 {
                m.x = 0.0;
            }
            let id = g.positions.len() as u32;
            g.positions.push(m.as_vec3().to_array());
            *mid_slot = id;
        }

        let old_tris = std::mem::take(&mut g.indices);
        let mut new_tris = Vec::with_capacity(old_tris.len() + split_edges.len() * 2);
        for [a, b, c] in old_tris {
            let mab = split_edges.get(&edge_key(a, b)).copied();
            let mbc = split_edges.get(&edge_key(b, c)).copied();
            let mca = split_edges.get(&edge_key(c, a)).copied();
            match (mab, mbc, mca) {
                (None, None, None) => new_tris.push([a, b, c]),
                (Some(m), None, None) => new_tris.extend([[a, m, c], [m, b, c]]),
                (None, Some(m), None) => new_tris.extend([[a, b, m], [a, m, c]]),
                (None, None, Some(m)) => new_tris.extend([[a, b, m], [m, b, c]]),
                (Some(m1), Some(m2), None) => {
                    new_tris.push([m1, b, m2]);
                    push_sym_quad(&g.positions, [a, m1, m2, c], &mut new_tris);
                }
                (None, Some(m1), Some(m2)) => {
                    new_tris.push([m1, c, m2]);
                    push_sym_quad(&g.positions, [b, m1, m2, a], &mut new_tris);
                }
                (Some(m2), None, Some(m1)) => {
                    new_tris.push([m1, a, m2]);
                    push_sym_quad(&g.positions, [c, m1, m2, b], &mut new_tris);
                }
                (Some(m0), Some(m1), Some(m2)) => {
                    new_tris.extend([[a, m0, m2], [m0, b, m1], [m2, m1, c], [m0, m1, m2]]);
                }
            }
        }
        g.indices = new_tris;
        any_refined = true;
    }
    Ok(any_refined)
}

fn diag_sym_score(u: DVec3, v: DVec3) -> (f64, f64, f64) {
    // Order endpoints canonically by (z, y, |x|) — invariant under x -> -x!
    let (p0, p1) = if (u.z, u.y, u.x.abs()) <= (v.z, v.y, v.x.abs()) {
        (u, v)
    } else {
        (v, u)
    };
    (p0.x.abs(), p1.x.abs(), p0.y + p0.z)
}

fn push_sym_quad(positions: &[[f32; 3]], [a, b, c, d]: [u32; 4], out: &mut Vec<[u32; 3]>) {
    let pa = Vec3::from_array(positions[a as usize]).as_dvec3();
    let pb = Vec3::from_array(positions[b as usize]).as_dvec3();
    let pc = Vec3::from_array(positions[c as usize]).as_dvec3();
    let pd = Vec3::from_array(positions[d as usize]).as_dvec3();
    let lac = (pc - pa).length_squared();
    let lbd = (pd - pb).length_squared();
    let scale = lac.max(lbd).max(1e-18);
    let split_ac = if (lac - lbd).abs() > 1e-6 * scale {
        lac < lbd
    } else {
        diag_sym_score(pa, pc) <= diag_sym_score(pb, pd)
    };
    if split_ac {
        out.extend([[a, b, c], [a, c, d]]);
    } else {
        out.extend([[a, b, d], [b, c, d]]);
    }
}

pub(crate) struct StrokeSpec {
    pub(crate) kind: BrushKind,
    pub(crate) pts: Vec<DVec3>,
    pub(crate) grab_delta: DVec3,
    pub(crate) radius: f64,
    pub(crate) strength: f64,
    pub(crate) falloff: Falloff,
    pub(crate) sym_mask: u8,
    pub(crate) project: bool,
    pub(crate) spline: bool,
    pub(crate) dyntopo: bool,
    pub(crate) pinch: f64,
    pub(crate) flatten: f64,
    pub(crate) explicit_normal: Option<DVec3>,
    pub(crate) iterations: usize,
    pub(crate) smooth_all: bool,
}

impl StrokeSpec {
    fn parse(v: &Value, batch_opts: &Value) -> Result<Self> {
        let obj = v.as_object().context("error[BA301]: sculpt stroke must be an object")?;
        let kind_str = obj
            .get("brush")
            .or_else(|| obj.get("op"))
            .or_else(|| obj.get("kind"))
            .or_else(|| obj.get("type"))
            .and_then(Value::as_str)
            .context("error[BA301]: sculpt stroke requires 'brush' (e.g. 'clay', 'crease', 'pinch', 'flatten', 'inflate', 'grab', 'smooth')")?;

        let kind = match kind_str.trim().to_ascii_lowercase().as_str() {
            "grab" | "pull" => BrushKind::Grab,
            "clay" | "clay_strips" | "claystrips" | "draw" => BrushKind::Clay,
            "crease" | "carve" => BrushKind::Crease,
            "ridge" => BrushKind::Ridge,
            "pinch" => BrushKind::Pinch,
            "flatten" | "scrape" | "plane" => BrushKind::Flatten,
            "inflate" | "blob" => BrushKind::Inflate,
            "deflate" => BrushKind::Deflate,
            "smooth" | "relax" => BrushKind::Smooth,
            other => {
                return Err(diag::unknown(
                    "BA301",
                    "sculpt brush",
                    other,
                    &["clay", "crease", "ridge", "pinch", "flatten", "inflate", "grab", "smooth"],
                    |h| format!("{{ brush: \"{h}\", ... }}"),
                ));
            }
        };

        let batch_sym = parse_symmetry(batch_opts.get("symmetry").or_else(|| batch_opts.get("mirror")), 1)?;
        let sym_mask = parse_symmetry(obj.get("symmetry").or_else(|| obj.get("mirror")), batch_sym)?;

        let def_proj = kind != BrushKind::Grab;
        let batch_proj = flag(batch_opts.get("project").unwrap_or(&Value::Null), def_proj, "project")?;
        let project = flag(obj.get("project").unwrap_or(&Value::Null), batch_proj, "project")?;

        let batch_dyn = flag(
            batch_opts.get("dyntopo").or_else(|| batch_opts.get("subdivide")).unwrap_or(&Value::Null),
            kind != BrushKind::Smooth,
            "dyntopo",
        )?;
        let dyntopo = flag(
            obj.get("dyntopo")
                .or_else(|| obj.get("subdivide"))
                .or_else(|| obj.get("tessellate"))
                .unwrap_or(&Value::Null),
            if kind == BrushKind::Smooth { false } else { batch_dyn },
            "dyntopo",
        )?;

        let linear = flag(obj.get("linear").unwrap_or(&Value::Null), false, "linear")?;
        let spline = !linear && flag(obj.get("spline").unwrap_or(&Value::Null), true, "spline")?;

        let def_falloff = match kind {
            BrushKind::Crease | BrushKind::Ridge => Falloff::Sharp,
            _ => Falloff::Smooth,
        };
        let falloff = Falloff::parse(obj.get("falloff").or_else(|| batch_opts.get("falloff")), def_falloff)?;

        let iterations = count(
            obj.get("iterations").or_else(|| obj.get("iters")).unwrap_or(&Value::Null),
            4,
            1,
            64,
            "iterations",
        )?;

        // Check for whole-mesh smooth (`at: "all"` or omitted `at`/`path` on smooth)
        let at_val = obj.get("at").or_else(|| obj.get("from")).or_else(|| obj.get("pos")).or_else(|| obj.get("center"));
        let path_val = obj.get("path").or_else(|| obj.get("curve")).or_else(|| obj.get("points"));

        if kind == BrushKind::Smooth
            && (at_val.and_then(Value::as_str) == Some("all")
                || (at_val.is_none() && path_val.is_none()))
        {
            let strength = obj
                .get("s")
                .or_else(|| obj.get("strength"))
                .filter(|x| !x.is_null())
                .map(|x| num(x, "strength"))
                .transpose()?
                .unwrap_or(0.7) as f64;
            return Ok(Self {
                kind,
                pts: Vec::new(),
                grab_delta: DVec3::ZERO,
                radius: 1.0,
                strength,
                falloff,
                sym_mask,
                project: false,
                spline: false,
                dyntopo: false,
                pinch: 0.0,
                flatten: 0.0,
                explicit_normal: None,
                iterations,
                smooth_all: true,
            });
        }

        let r_val = obj
            .get("r")
            .or_else(|| obj.get("radius"))
            .context("error[BA302]: sculpt stroke requires positive 'radius' (or 'r')")?;
        let radius = positive(r_val, "radius")? as f64;

        let def_s = match kind {
            BrushKind::Grab => 1.0,
            BrushKind::Flatten | BrushKind::Pinch | BrushKind::Smooth => 0.6,
            _ => 0.01,
        };
        let raw_strength = match obj.get("s").or_else(|| obj.get("strength")).or_else(|| obj.get("depth")) {
            Some(sv) if !sv.is_null() => num(sv, "strength")? as f64,
            _ if matches!(kind, BrushKind::Grab | BrushKind::Flatten | BrushKind::Pinch | BrushKind::Smooth) => def_s,
            _ => bail!("error[BA302]: sculpt stroke '{kind_str}' requires 'strength' (or 's')"),
        };
        let unclamped = flag(obj.get("unclamped").unwrap_or(&Value::Null), false, "unclamped")?;
        let strength = if !unclamped
            && matches!(
                kind,
                BrushKind::Clay | BrushKind::Crease | BrushKind::Ridge | BrushKind::Inflate | BrushKind::Deflate
            ) {
            raw_strength.clamp(-radius * 0.95, radius * 0.95)
        } else {
            raw_strength
        };

        let mut pts: Vec<DVec3> = Vec::new();
        if let Some(pv) = path_val.filter(|x| !x.is_null()) {
            let arr = pv.as_array().filter(|a| !a.is_empty()).context("error[BA302]: stroke 'path' must be a non-empty array of [x,y,z] points")?;
            if arr.len() == 3 && arr.iter().all(Value::is_number) {
                pts.push(point(pv, "path")?.as_dvec3());
            } else {
                for p in arr {
                    pts.push(point(p, "path")?.as_dvec3());
                }
            }
        } else if let Some(av) = at_val.filter(|x| !x.is_null()) {
            if let Some(arr) = av.as_array()
                && !arr.is_empty()
                && arr[0].is_array()
            {
                for p in arr {
                    pts.push(point(p, "at")?.as_dvec3());
                }
            } else {
                pts.push(point(av, "at")?.as_dvec3());
            }
        } else {
            bail!("error[BA302]: sculpt stroke '{kind_str}' requires 'at: [x,y,z]' or 'path: [[x,y,z], ...]'");
        }

        let grab_delta = if kind == BrushKind::Grab {
            if let Some(dv) = obj.get("delta").filter(|x| !x.is_null()) {
                point(dv, "delta")?.as_dvec3()
            } else if let Some(tv) = obj.get("to").filter(|x| !x.is_null()) {
                let to_pt = point(tv, "to")?.as_dvec3();
                to_pt - pts[0]
            } else if pts.len() >= 2 {
                let d = *pts.last().unwrap() - pts[0];
                pts.truncate(1);
                d
            } else {
                bail!("error[BA302]: grab stroke requires 'to: [x,y,z]' or 'delta: [dx,dy,dz]'");
            }
        } else {
            DVec3::ZERO
        };

        let pinch = match obj.get("pinch").filter(|x| !x.is_null()) {
            None => 0.65,
            Some(Value::Bool(b)) => if *b { 0.75 } else { 0.0 },
            Some(x) => num(x, "pinch")?.clamp(0.0, 1.0) as f64,
        };
        let flatten = match obj.get("flatten").filter(|x| !x.is_null()) {
            None => 0.6,
            Some(Value::Bool(b)) => if *b { 0.75 } else { 0.0 },
            Some(x) => num(x, "flatten")?.clamp(0.0, 1.0) as f64,
        };
        let explicit_normal = match obj.get("normal").filter(|x| !x.is_null()) {
            Some(nv) => {
                let n = point(nv, "normal")?.as_dvec3().normalize_or_zero();
                ensure!(n.length_squared() > 0.5, "error[BA302]: flatten normal must be non-zero");
                Some(n)
            }
            None => None,
        };

        Ok(Self {
            kind,
            pts,
            grab_delta,
            radius,
            strength,
            falloff,
            sym_mask,
            project,
            spline,
            dyntopo,
            pinch,
            flatten,
            explicit_normal,
            iterations,
            smooth_all: false,
        })
    }
}

fn prepare_curve_samples(
    g: &Geometry,
    v_normals: &[DVec3],
    bvh: &TriBvh,
    spec: &StrokeSpec,
) -> Vec<CurveSample> {
    let base_pts = if spec.spline && spec.pts.len() >= 3 {
        catmull_rom_upsample(&spec.pts, 5)
    } else {
        spec.pts.clone()
    };
    let dense = densify_polyline(&base_pts, (spec.radius * 0.35).max(1e-5));
    let mut samples: Vec<CurveSample> = dense
        .into_iter()
        .map(|raw_p| {
            let (mut proj_p, mut n) = bvh.nearest(g, v_normals, raw_p);
            if (spec.sym_mask & 1 != 0) && raw_p.x.abs() <= 1e-12 {
                proj_p.x = 0.0;
                n.x = 0.0;
                n = n.normalize_or_zero();
            }
            if (spec.sym_mask & 2 != 0) && raw_p.y.abs() <= 1e-12 {
                proj_p.y = 0.0;
                n.y = 0.0;
                n = n.normalize_or_zero();
            }
            if (spec.sym_mask & 4 != 0) && raw_p.z.abs() <= 1e-12 {
                proj_p.z = 0.0;
                n.z = 0.0;
                n = n.normalize_or_zero();
            }
            let pos = if spec.project { proj_p } else { raw_p };
            let normal = spec.explicit_normal.unwrap_or(n);
            CurveSample {
                pos,
                normal,
                plane_center: pos,
                plane_normal: normal,
            }
        })
        .collect();

    // For Clay & Flatten, compute local falloff-weighted patch center & normal around each sample
    if matches!(spec.kind, BrushKind::Clay | BrushKind::Flatten) {
        let r = spec.radius;
        let r2 = r * r;
        let mut raw_planes = Vec::with_capacity(samples.len());
        for s in &samples {
            let mut w_sum = 0.0;
            let mut p_sum = DVec3::ZERO;
            let mut n_sum = DVec3::ZERO;
            for (vi, &vp_arr) in g.positions.iter().enumerate() {
                let vp = Vec3::from_array(vp_arr).as_dvec3();
                let d2 = (vp - s.pos).length_squared();
                if d2 > r2 {
                    continue;
                }
                let vn = v_normals[vi];
                if vn.dot(s.normal) < -0.25 {
                    continue;
                }
                let w = spec.falloff.eval(d2.sqrt() / r);
                if w > 0.0 {
                    w_sum += w;
                    p_sum += vp * w;
                    n_sum += vn * w;
                }
            }
            if w_sum > 1e-9 {
                let pc = p_sum / w_sum;
                let pn = spec
                    .explicit_normal
                    .unwrap_or_else(|| {
                        let nn = n_sum.normalize_or_zero();
                        if nn.length_squared() > 0.25 { nn } else { s.normal }
                    });
                raw_planes.push((pc, pn));
            } else {
                raw_planes.push((s.pos, spec.explicit_normal.unwrap_or(s.normal)));
            }
        }
        // Smooth local planes along curve neighbors so Clay Strips are silky ribbon planes
        let m = raw_planes.len();
        for j in 0..m {
            let jm = j.saturating_sub(1);
            let jp = (j + 1).min(m - 1);
            samples[j].plane_center = (raw_planes[jm].0 + raw_planes[j].0 * 2.0 + raw_planes[jp].0) * 0.25;
            samples[j].plane_normal = spec.explicit_normal.unwrap_or_else(|| {
                (raw_planes[jm].1 + raw_planes[j].1 * 2.0 + raw_planes[jp].1)
                    .normalize_or_zero()
            });
            if samples[j].plane_normal.length_squared() < 0.25 {
                samples[j].plane_normal = samples[j].normal;
            }
        }
    }

    samples
}

fn apply_one_stroke(g: &mut Geometry, spec: &StrokeSpec) -> Result<()> {
    if spec.smooth_all {
        taubin_smooth(g, spec.iterations, spec.strength.clamp(0.0, 1.0));
        return Ok(());
    }

    let (lo, hi) = bounds(g);
    let bbox_diag = (hi - lo).length().max(1e-5) as f64;

    // Initial surface projection before dyntopo so off-surface strokes project onto the mesh first!
    let v_normals_0 = compute_vertex_normals(g);
    let bvh_0 = TriBvh::build(g);
    let pre_pts: Vec<DVec3> = if spec.project {
        let up = if spec.spline && spec.pts.len() >= 3 {
            catmull_rom_upsample(&spec.pts, 4)
        } else {
            spec.pts.clone()
        };
        densify_polyline(&up, (spec.radius * 0.4).max(1e-5))
            .into_iter()
            .map(|p| {
                let mut q = bvh_0.nearest(g, &v_normals_0, p).0;
                if (spec.sym_mask & 1 != 0) && p.x.abs() <= 1e-12 {
                    q.x = 0.0;
                }
                q
            })
            .collect()
    } else {
        spec.pts.clone()
    };

    if spec.dyntopo {
        let fine = matches!(spec.kind, BrushKind::Crease | BrushKind::Ridge | BrushKind::Pinch);
        refine_for_stroke(g, &pre_pts, spec.sym_mask, spec.radius, bbox_diag, fine)?;
    }

    let v_normals = compute_vertex_normals(g);
    let bvh = TriBvh::build(g);
    let primary_curve = prepare_curve_samples(g, &v_normals, &bvh, spec);

    // Build all active symmetric curve copies + grab deltas
    struct SymCopy {
        curve: Vec<CurveSample>,
        grab_d: DVec3,
        bounds: (DVec3, DVec3),
    }
    let mut copies: Vec<SymCopy> = Vec::new();
    for bits in 0..8u8 {
        if (bits & !spec.sym_mask) == 0 {
            let curve = if bits == 0 {
                primary_curve.clone()
            } else {
                reflect_curve(&primary_curve, bits)
            };
            let grab_d = reflect_vec(spec.grab_delta, bits);
            let bounds = curve_bounds(&curve, spec.radius);
            copies.push(SymCopy { curve, grab_d, bounds });
        }
    }

    if spec.kind == BrushKind::Smooth {
        // Localized symmetric Taubin smooth
        let nv = g.positions.len();
        let mut weights = vec![0.0f64; nv];
        for (vi, &p_arr) in g.positions.iter().enumerate() {
            let p = Vec3::from_array(p_arr).as_dvec3();
            let mut w_max = 0.0f64;
            for SymCopy { curve, bounds: (clo, chi), .. } in &copies {
                if p.x < clo.x || p.x > chi.x || p.y < clo.y || p.y > chi.y || p.z < clo.z || p.z > chi.z {
                    continue;
                }
                let (d, _, cn, _, _) = closest_on_curve(curve, p);
                if d < spec.radius {
                    let face_guard = ((v_normals[vi].dot(cn) - 0.05) / 0.35).clamp(0.0, 1.0);
                    w_max = w_max.max(spec.falloff.eval(d / spec.radius) * face_guard);
                }
            }
            weights[vi] = w_max;
        }
        if weights.iter().all(|&w| w <= 0.0) {
            return Ok(());
        }
        let mut adj: Vec<Vec<u32>> = vec![Vec::new(); nv];
        for &[a, b, c] in &g.indices {
            adj[a as usize].extend([b, c]);
            adj[b as usize].extend([c, a]);
            adj[c as usize].extend([a, b]);
        }
        for nbrs in &mut adj {
            nbrs.sort_unstable();
            nbrs.dedup();
        }
        let mut pos: Vec<DVec3> = g
            .positions
            .iter()
            .map(|&p| Vec3::from_array(p).as_dvec3())
            .collect();
        let mut next = pos.clone();
        let s = spec.strength.clamp(0.0, 1.0);
        for _ in 0..spec.iterations {
            for base_step in [0.50 * s, -0.53 * s] {
                for i in 0..nv {
                    let wi = weights[i];
                    if wi <= 0.0 || adj[i].is_empty() {
                        next[i] = pos[i];
                        continue;
                    }
                    let mut sum = DVec3::ZERO;
                    for &u in &adj[i] {
                        sum += pos[u as usize];
                    }
                    let avg = sum / (adj[i].len() as f64);
                    let mut np = pos[i] + (avg - pos[i]) * (base_step * wi);
                    if (spec.sym_mask & 1 != 0) && pos[i].x == 0.0 {
                        np.x = 0.0;
                    }
                    if (spec.sym_mask & 2 != 0) && pos[i].y == 0.0 {
                        np.y = 0.0;
                    }
                    if (spec.sym_mask & 4 != 0) && pos[i].z == 0.0 {
                        np.z = 0.0;
                    }
                    next[i] = np;
                }
                std::mem::swap(&mut pos, &mut next);
            }
        }
        for (dst, src) in g.positions.iter_mut().zip(pos) {
            *dst = src.as_vec3().to_array();
        }
        return Ok(());
    }

    // Displacement brushes: snapshot base positions & normals once so symmetric copies commute bit-for-bit!
    let base_pos: Vec<DVec3> = g
        .positions
        .iter()
        .map(|&p| Vec3::from_array(p).as_dvec3())
        .collect();
    let r = spec.radius;

    for (vi, &p) in base_pos.iter().enumerate() {
        let vn = v_normals[vi];
        let mut w_max = 0.0f64;
        let mut w_sum = 0.0f64;
        let mut delta_sum = DVec3::ZERO;

        for SymCopy { curve, grab_d, bounds: (clo, chi) } in &copies {
            if p.x < clo.x || p.x > chi.x || p.y < clo.y || p.y > chi.y || p.z < clo.z || p.z > chi.z {
                continue;
            }
            let (d, q, cn, pc, pn) = closest_on_curve(curve, p);
            if d >= r {
                continue;
            }
            let t = d / r;
            let mut w = spec.falloff.eval(t);
            if spec.kind != BrushKind::Grab {
                let face_guard = ((vn.dot(cn) - 0.05) / 0.35).clamp(0.0, 1.0);
                w *= face_guard;
            }
            if w <= 1e-12 {
                continue;
            }

            let disp = match spec.kind {
                BrushKind::Grab => *grab_d * (spec.strength * w),
                BrushKind::Clay => {
                    // Clay Strips: blend between flat offset plane (pc + strength * pn) and normal push
                    let target_offset = (pc + pn * spec.strength - p).dot(pn);
                    let planar_push = pn * target_offset;
                    let pure_push = pn * spec.strength;
                    pure_push.lerp(planar_push, spec.flatten) * w
                }
                BrushKind::Crease | BrushKind::Ridge => {
                    // Anti-beading smooth furrow: C1-at-center (1 - t^2)^2 trough + centerline-aligning tangential pull
                    // pulls vertices straddling the curve directly onto the smooth 3D spline!
                    let dir_sign = if spec.kind == BrushKind::Ridge { 1.0 } else { -1.0 };
                    let groove_w = (1.0 - t * t).max(0.0).powi(2) * (w / spec.falloff.eval(t).max(1e-12));
                    let normal_depth = cn * (dir_sign * spec.strength * groove_w);
                    let to_q = q - p;
                    let tangent_pull = to_q - cn * to_q.dot(cn);
                    let pinch_w = ((1.0 - t) * (1.0 - t) * spec.pinch * 0.82).clamp(0.0, 0.88);
                    normal_depth + tangent_pull * pinch_w
                }
                BrushKind::Pinch => {
                    let to_q = q - p;
                    let tangent_pull = to_q - cn * to_q.dot(cn);
                    let factor = (spec.strength * w).clamp(-0.92, 0.92);
                    tangent_pull * factor
                }
                BrushKind::Flatten => {
                    let factor = (spec.strength.clamp(0.0, 1.0)) * w;
                    let dist_to_plane = (pc - p).dot(pn);
                    pn * (dist_to_plane * factor)
                }
                BrushKind::Inflate | BrushKind::Deflate => {
                    let s = if spec.kind == BrushKind::Deflate {
                        -spec.strength
                    } else {
                        spec.strength
                    };
                    let eff_n = (vn * 0.7 + cn * 0.3).normalize_or_zero();
                    eff_n * (s * w)
                }
                BrushKind::Smooth => DVec3::ZERO,
            };

            w_max = w_max.max(w);
            w_sum += w;
            delta_sum += disp;
        }

        if w_sum > 1e-15 {
            let mut final_p = p + delta_sum * (w_max / w_sum);
            if (spec.sym_mask & 1 != 0) && p.x == 0.0 {
                final_p.x = 0.0;
            }
            if (spec.sym_mask & 2 != 0) && p.y == 0.0 {
                final_p.y = 0.0;
            }
            if (spec.sym_mask & 4 != 0) && p.z == 0.0 {
                final_p.z = 0.0;
            }
            g.positions[vi] = final_p.as_vec3().to_array();
        }
    }

    Ok(())
}

pub(crate) fn apply_strokes(g: &Geometry, a: &[Value], o: &Value) -> Result<Geometry> {
    let strokes_arr = a
        .first()
        .and_then(Value::as_array)
        .context("error[BA301]: sculpt() expects an array of strokes: [{ brush: 'clay', path: [...], r: 0.02, s: 0.01 }, ...]")?;
    if strokes_arr.is_empty() {
        return Ok(g.clone());
    }
    let mut specs = Vec::with_capacity(strokes_arr.len());
    for sv in strokes_arr {
        specs.push(StrokeSpec::parse(sv, o)?);
    }
    let mut out = g.clone();
    for spec in &specs {
        apply_one_stroke(&mut out, spec)?;
    }
    orient(&mut out);
    Ok(out)
}

/// Convenience dispatcher for single chained brush calls (`grab`, `clay`, `sculpt_crease`, `pinch`, `flatten`, `inflate`, `sculpt_smooth`).
pub(crate) fn apply_single_brush(g: &Geometry, brush: &str, a: &[Value], o: &Value) -> Result<Geometry> {
    let mut stroke = match o.as_object() {
        Some(m) => Value::Object(m.clone()),
        None => json!({}),
    };
    let map = stroke.as_object_mut().unwrap();
    map.insert("brush".into(), json!(brush));

    match brush {
        "grab" => {
            if let Some(from) = a.first() && !from.is_null() {
                map.insert("from".into(), from.clone());
            }
            if let Some(to) = a.get(1) && !to.is_null() {
                map.insert("to".into(), to.clone());
            }
            if let Some(r) = a.get(2) && !r.is_null() {
                map.insert("r".into(), r.clone());
            }
        }
        "smooth" => {
            if let Some(target) = a.first() && !target.is_null() {
                if target.is_object() {
                    if let Some(tm) = target.as_object() {
                        for (k, v) in tm {
                            map.insert(k.clone(), v.clone());
                        }
                    }
                } else {
                    map.insert("at".into(), target.clone());
                }
            }
            if let Some(r) = a.get(1) && !r.is_null() {
                map.insert("r".into(), r.clone());
            }
            if let Some(s) = a.get(2) && !s.is_null() {
                map.insert("s".into(), s.clone());
            }
        }
        _ => {
            if let Some(target) = a.first() && !target.is_null() {
                if target.as_array().is_some_and(|arr| !arr.is_empty() && arr[0].is_array()) {
                    map.insert("path".into(), target.clone());
                } else {
                    map.insert("at".into(), target.clone());
                }
            }
            if let Some(r) = a.get(1) && !r.is_null() {
                map.insert("r".into(), r.clone());
            }
            if let Some(s) = a.get(2) && !s.is_null() {
                map.insert("s".into(), s.clone());
            }
        }
    }

    apply_strokes(g, &[json!([stroke])], &json!({}))
}