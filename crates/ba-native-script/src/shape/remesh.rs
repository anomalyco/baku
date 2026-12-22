//! Pure-Rust voxel remesher (`voxelRemesh(voxelSize, { smooth?, blend?, adaptivity?, symmetry? })`).
//! Fuses arbitrary multi-part blockouts (from `.add(...)` or `.join(...)`) into a clean, uniform,
//! watertight, sculpture-ready 2-manifold mesh in milliseconds.

use super::{bounds, check_size, count, diag, num, orient, positive, require_solid};
use crate::Geometry;
use anyhow::{Context, Result, bail, ensure};
use glam::{DVec2, DVec3, Vec3};
use manifold_rust::linalg::Vec3 as MVec3;
use manifold_rust::manifold::Manifold;
use manifold_rust::types::Box as MBox;
use serde_json::Value;
use std::collections::{BTreeMap, BTreeSet, BinaryHeap, HashMap};

/// Exact squared distance from 3D point `p` to 3D triangle `(a, b, c)`.
#[inline]
pub(crate) fn point_tri_dist_sq(p: DVec3, a: DVec3, b: DVec3, c: DVec3) -> f64 {
    let ab = b - a;
    let ac = c - a;
    let ap = p - a;
    let d1 = ab.dot(ap);
    let d2 = ac.dot(ap);
    if d1 <= 0.0 && d2 <= 0.0 {
        return ap.length_squared();
    }
    let bp = p - b;
    let d3 = ab.dot(bp);
    let d4 = ac.dot(bp);
    if d3 >= 0.0 && d4 <= d3 {
        return bp.length_squared();
    }
    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        let v = d1 / (d1 - d3);
        return (a + ab * v - p).length_squared();
    }
    let cp = p - c;
    let d5 = ab.dot(cp);
    let d6 = ac.dot(cp);
    if d6 >= 0.0 && d5 <= d6 {
        return cp.length_squared();
    }
    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        let w = d2 / (d2 - d6);
        return (a + ac * w - p).length_squared();
    }
    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        let w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        return (b + (c - b) * w - p).length_squared();
    }
    let denom = 1.0 / (va + vb + vc);
    let v = vb * denom;
    let w = vc * denom;
    (a + ab * v + ac * w - p).length_squared()
}

/// Closest point on 2D triangle `(a, b, c)` to 2D point `p`, returning `(dist_sq, bary_u, bary_v, bary_w)`.
#[inline]
fn closest_2d_tri_bary(p: DVec2, a: DVec2, b: DVec2, c: DVec2) -> (f64, f64, f64, f64) {
    let ab = b - a;
    let ac = c - a;
    let ap = p - a;
    let d1 = ab.dot(ap);
    let d2 = ac.dot(ap);
    if d1 <= 0.0 && d2 <= 0.0 {
        return (ap.length_squared(), 1.0, 0.0, 0.0);
    }
    let bp = p - b;
    let d3 = ab.dot(bp);
    let d4 = ac.dot(bp);
    if d3 >= 0.0 && d4 <= d3 {
        return (bp.length_squared(), 0.0, 1.0, 0.0);
    }
    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        let v = d1 / (d1 - d3);
        let q = a + ab * v;
        return ((q - p).length_squared(), 1.0 - v, v, 0.0);
    }
    let cp = p - c;
    let d5 = ab.dot(cp);
    let d6 = ac.dot(cp);
    if d6 >= 0.0 && d5 <= d6 {
        return (cp.length_squared(), 0.0, 0.0, 1.0);
    }
    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        let w = d2 / (d2 - d6);
        let q = a + ac * w;
        return ((q - p).length_squared(), 1.0 - w, 0.0, w);
    }
    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        let w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        let q = b + (c - b) * w;
        return ((q - p).length_squared(), 0.0, 1.0 - w, w);
    }
    let sum = va + vb + vc;
    if sum.abs() <= 1e-30 {
        return (ap.length_squared(), 1.0, 0.0, 0.0);
    }
    let inv = 1.0 / sum;
    let v = vb * inv;
    let w = vc * inv;
    let u = 1.0 - v - w;
    (0.0, u, v, w)
}

struct SdfGrid {
    origin: DVec3,
    h: f64,
    nx: usize,
    ny: usize,
    nz: usize,
    values: Vec<f32>,
}

impl SdfGrid {
    #[inline]
    fn idx(&self, ix: usize, iy: usize, iz: usize) -> usize {
        (iz * self.ny + iy) * self.nx + ix
    }



    #[inline]
    fn sample(&self, p: DVec3) -> f64 {
        let gx = ((p.x - self.origin.x) / self.h).clamp(0.0, (self.nx - 1) as f64 - 1e-9);
        let gy = ((p.y - self.origin.y) / self.h).clamp(0.0, (self.ny - 1) as f64 - 1e-9);
        let gz = ((p.z - self.origin.z) / self.h).clamp(0.0, (self.nz - 1) as f64 - 1e-9);
        let i0 = gx as usize;
        let j0 = gy as usize;
        let k0 = gz as usize;
        let tx = gx - i0 as f64;
        let ty = gy - j0 as f64;
        let tz = gz - k0 as f64;
        let i1 = (i0 + 1).min(self.nx - 1);
        let j1 = (j0 + 1).min(self.ny - 1);
        let k1 = (k0 + 1).min(self.nz - 1);

        let v = |i, j, k| self.values[self.idx(i, j, k)] as f64;
        let c00 = v(i0, j0, k0) * (1.0 - tx) + v(i1, j0, k0) * tx;
        let c10 = v(i0, j1, k0) * (1.0 - tx) + v(i1, j1, k0) * tx;
        let c01 = v(i0, j0, k1) * (1.0 - tx) + v(i1, j0, k1) * tx;
        let c11 = v(i0, j1, k1) * (1.0 - tx) + v(i1, j1, k1) * tx;
        let c0 = c00 * (1.0 - ty) + c10 * ty;
        let c1 = c01 * (1.0 - ty) + c11 * ty;
        c0 * (1.0 - tz) + c1 * tz
    }
}

/// Accumulate generalized winding crossings along cyclic ray axis `w_ax` (`(u_ax, v_ax, w_ax)` right-handed).
fn accum_axis_winding(
    g: &Geometry,
    grid_origin: DVec3,
    h: f64,
    dims: [usize; 3],
    axes: [usize; 3],
    inside_votes: &mut [u8],
) {
    let [u, v, w] = axes;
    let (nu, nv, nw) = (dims[u], dims[v], dims[w]);
    let eps_u = 1.37e-7 * h;
    let eps_v = 2.91e-7 * h;
    let mut diff = vec![0i32; nu * nv * nw];

    for tri in &g.indices {
        let a = Vec3::from_array(g.positions[tri[0] as usize]).as_dvec3();
        let b = Vec3::from_array(g.positions[tri[1] as usize]).as_dvec3();
        let c = Vec3::from_array(g.positions[tri[2] as usize]).as_dvec3();

        let area2 = (b[u] - a[u]) * (c[v] - a[v]) - (b[v] - a[v]) * (c[u] - a[u]);
        if area2.abs() <= 1e-20 {
            continue;
        }
        let u_min = a[u].min(b[u]).min(c[u]);
        let u_max = a[u].max(b[u]).max(c[u]);
        let v_min = a[v].min(b[v]).min(c[v]);
        let v_max = a[v].max(b[v]).max(c[v]);

        let iu0 = (((u_min - (grid_origin[u] + eps_u)) / h).ceil().max(0.0) as usize).min(nu);
        let iu1 = (((u_max - (grid_origin[u] + eps_u)) / h).floor() as isize).clamp(-1, nu as isize - 1);
        let iv0 = (((v_min - (grid_origin[v] + eps_v)) / h).ceil().max(0.0) as usize).min(nv);
        let iv1 = (((v_max - (grid_origin[v] + eps_v)) / h).floor() as isize).clamp(-1, nv as isize - 1);
        if iu1 < iu0 as isize || iv1 < iv0 as isize {
            continue;
        }
        // Entering outward-oriented solid along +w crosses a face with normal[w] < 0 (area2 < 0)
        let dw = if area2 < 0.0 { 1i32 } else { -1i32 };
        let inv_area2 = 1.0 / area2;

        for iv in iv0..=(iv1 as usize) {
            let py = grid_origin[v] + eps_v + iv as f64 * h;
            for iu in iu0..=(iu1 as usize) {
                let px = grid_origin[u] + eps_u + iu as f64 * h;
                let e0 = (b[u] - a[u]) * (py - a[v]) - (b[v] - a[v]) * (px - a[u]);
                let e1 = (c[u] - b[u]) * (py - b[v]) - (c[v] - b[v]) * (px - b[u]);
                let e2 = (a[u] - c[u]) * (py - c[v]) - (a[v] - c[v]) * (px - c[u]);
                let inside_2d = if area2 > 0.0 {
                    e0 > 0.0 && e1 > 0.0 && e2 > 0.0
                } else {
                    e0 < 0.0 && e1 < 0.0 && e2 < 0.0
                };
                if !inside_2d {
                    continue;
                }
                let hit_w = (e1 * a[w] + e2 * b[w] + e0 * c[w]) * inv_area2;
                let kw = ((hit_w - grid_origin[w]) / h).ceil();
                if kw < nw as f64 {
                    let iw = (kw.max(0.0)) as usize;
                    diff[(iw * nv + iv) * nu + iu] += dw;
                }
            }
        }
    }

    let stride_x = 1usize;
    let stride_y = dims[0];
    let stride_z = dims[0] * dims[1];
    let strides = [stride_x, stride_y, stride_z];
    let (su, sv, sw) = (strides[u], strides[v], strides[w]);

    for iv in 0..nv {
        for iu in 0..nu {
            let mut w_acc = 0i32;
            let base_uv = iv * sv + iu * su;
            for iw in 0..nw {
                w_acc += diff[(iw * nv + iv) * nu + iu];
                if w_acc > 0 {
                    inside_votes[base_uv + iw * sw] += 1;
                }
            }
        }
    }
}

///Separable 3D tent/Gaussian smoothing on the SDF field for DynaMesh-style seam blending.
fn blur_sdf(values: &mut [f32], nx: usize, ny: usize, nz: usize, passes: usize) {
    let mut tmp = values.to_vec();
    let idx = |x: usize, y: usize, z: usize| (z * ny + y) * nx + x;
    for _ in 0..passes {
        // X pass
        for z in 0..nz {
            for y in 0..ny {
                for x in 0..nx {
                    let xm = x.saturating_sub(1);
                    let xp = (x + 1).min(nx - 1);
                    tmp[idx(x, y, z)] = 0.25 * values[idx(xm, y, z)]
                        + 0.5 * values[idx(x, y, z)]
                        + 0.25 * values[idx(xp, y, z)];
                }
            }
        }
        // Y pass
        for z in 0..nz {
            for y in 0..ny {
                let ym = y.saturating_sub(1);
                let yp = (y + 1).min(ny - 1);
                for x in 0..nx {
                    values[idx(x, y, z)] = 0.25 * tmp[idx(x, ym, z)]
                        + 0.5 * tmp[idx(x, y, z)]
                        + 0.25 * tmp[idx(x, yp, z)];
                }
            }
        }
        // Z pass
        for z in 0..nz {
            let zm = z.saturating_sub(1);
            let zp = (z + 1).min(nz - 1);
            for y in 0..ny {
                for x in 0..nx {
                    tmp[idx(x, y, z)] = 0.25 * values[idx(x, y, zm)]
                        + 0.5 * values[idx(x, y, z)]
                        + 0.25 * values[idx(x, y, zp)];
                }
            }
        }
        values.copy_from_slice(&tmp);
    }
}

/// Deterministic Taubin volume-preserving smoothing (`lambda = 0.5`, `mu = -0.53`).
pub(crate) fn taubin_smooth(g: &mut Geometry, iterations: usize, strength: f64) {
    if iterations == 0 || g.positions.is_empty() || g.indices.is_empty() || strength <= 0.0 {
        return;
    }
    let nv = g.positions.len();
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
    let s = strength.clamp(0.0, 1.0);
    let lambda = 0.50 * s;
    let mu = -0.53 * s;

    for _ in 0..iterations {
        for step in [lambda, mu] {
            for i in 0..nv {
                let nbrs = &adj[i];
                if nbrs.is_empty() {
                    next[i] = pos[i];
                    continue;
                }
                let mut sum = DVec3::ZERO;
                for &u in nbrs {
                    sum += pos[u as usize];
                }
                let avg = sum / (nbrs.len() as f64);
                next[i] = pos[i] + (avg - pos[i]) * step;
            }
            std::mem::swap(&mut pos, &mut next);
        }
    }

    for (dst, src) in g.positions.iter_mut().zip(pos) {
        *dst = src.as_vec3().to_array();
    }
}

/// Deterministic manifold edge-flipping pass that improves vertex valence toward 6
/// and removes Marching-Tetrahedra diagonal anisotropy without folding triangles.
fn improve_valence_flips(g: &mut Geometry) {
    let nv = g.positions.len();
    let nt = g.indices.len();
    if nv < 4 || nt < 2 {
        return;
    }
    let mut valence = vec![0i32; nv];
    let mut he_to_tri: BTreeMap<(u32, u32), (usize, usize)> = BTreeMap::new();
    let mut edge_set: BTreeSet<(u32, u32)> = BTreeSet::new();
    for (ti, t) in g.indices.iter().enumerate() {
        for k in 0..3 {
            let u = t[k];
            let v = t[(k + 1) % 3];
            let ek = if u < v { (u, v) } else { (v, u) };
            if edge_set.insert(ek) {
                valence[u as usize] += 1;
                valence[v as usize] += 1;
            }
            he_to_tri.insert((u, v), (ti, k));
        }
    }

    let edges: Vec<(u32, u32)> = edge_set.iter().copied().collect();
    let mut tri_locked = vec![false; nt];

    for (u_lo, v_hi) in edges {
        let (u, v) = if he_to_tri.contains_key(&(u_lo, v_hi)) {
            (u_lo, v_hi)
        } else {
            (v_hi, u_lo)
        };
        let Some(&(t0, k0)) = he_to_tri.get(&(u, v)) else { continue };
        let Some(&(t1, k1)) = he_to_tri.get(&(v, u)) else { continue };
        if t0 == t1 || tri_locked[t0] || tri_locked[t1] {
            continue;
        }
        let c = g.indices[t0][(k0 + 2) % 3];
        let d = g.indices[t1][(k1 + 2) % 3];
        if c == d || edge_set.contains(&(c.min(d), c.max(d))) {
            continue;
        }
        let dev = |x: i32| (x - 6) * (x - 6);
        let before_v = dev(valence[u as usize]) + dev(valence[v as usize]) + dev(valence[c as usize]) + dev(valence[d as usize]);
        let after_v = dev(valence[u as usize] - 1) + dev(valence[v as usize] - 1) + dev(valence[c as usize] + 1) + dev(valence[d as usize] + 1);
        if after_v >= before_v {
            continue;
        }
        // Check geometric validity: new triangles [c, d, v] and [d, c, u] (wait: check winding!)
        // Old t0 = [u, v, c], old t1 = [v, u, d].
        // Replacing (u, v) with (c, d):
        // New tri A = [u, d, c], New tri B = [d, v, c]!
        // Check boundary half-edges of quad (u -> d -> v -> c -> u):
        // Old t0 had (v -> c) and (c -> u); old t1 had (u -> d) and (d -> v).
        // New A [u, d, c] has (u -> d), (d -> c), (c -> u); New B [d, v, c] has (d -> v), (v -> c), (c -> d)!
        // Half-edges match 100%!
        let pu = Vec3::from_array(g.positions[u as usize]).as_dvec3();
        let pv = Vec3::from_array(g.positions[v as usize]).as_dvec3();
        let pc = Vec3::from_array(g.positions[c as usize]).as_dvec3();
        let pd = Vec3::from_array(g.positions[d as usize]).as_dvec3();

        let n_old0 = (pv - pu).cross(pc - pu).normalize_or_zero();
        let n_old1 = (pu - pv).cross(pd - pv).normalize_or_zero();
        if n_old0.dot(n_old1) < 0.7 {
            // Preserve sharp feature creases!
            continue;
        }
        let n_avg = (n_old0 + n_old1).normalize_or_zero();
        let raw_a = (pd - pu).cross(pc - pu);
        let raw_b = (pv - pd).cross(pc - pd);
        let na = raw_a.normalize_or_zero();
        let nb = raw_b.normalize_or_zero();
        if na.dot(n_avg) < 0.75 || nb.dot(n_avg) < 0.75 {
            continue;
        }
        // Check minimum triangle compactness doesn't degrade badly
        let qual = |p0: DVec3, p1: DVec3, p2: DVec3| {
            let area = (p1 - p0).cross(p2 - p0).length();
            let per2 = (p1 - p0).length_squared() + (p2 - p1).length_squared() + (p0 - p2).length_squared();
            area / per2.max(1e-20)
        };
        let q_old = qual(pu, pv, pc).min(qual(pv, pu, pd));
        let q_new = qual(pu, pd, pc).min(qual(pd, pv, pc));
        if q_new < q_old * 0.85 {
            continue;
        }

        g.indices[t0] = [u, d, c];
        g.indices[t1] = [d, v, c];
        tri_locked[t0] = true;
        tri_locked[t1] = true;
        edge_set.remove(&(u.min(v), u.max(v)));
        edge_set.insert((c.min(d), c.max(d)));
        valence[u as usize] -= 1;
        valence[v as usize] -= 1;
        valence[c as usize] += 1;
        valence[d as usize] += 1;
    }
}

/// Pure-Rust manifold-preserving QEM edge-collapse pass for `adaptivity > 0`.
fn adaptive_decimate(g: &mut Geometry, adaptivity: f64) {
    let target_tris = ((g.indices.len() as f64) * (1.0 - adaptivity.clamp(0.0, 0.92) * 0.85)).round() as usize;
    let target_tris = target_tris.max(12);
    if g.indices.len() <= target_tris {
        return;
    }
    let nv = g.positions.len();
    let mut pos: Vec<DVec3> = g
        .positions
        .iter()
        .map(|&p| Vec3::from_array(p).as_dvec3())
        .collect();
    let mut tris: Vec<Option<[u32; 3]>> = g.indices.iter().copied().map(Some).collect();
    let mut alive_tris = g.indices.len();

    // Per-vertex quadric (A matrix + b vector + c scalar)
    #[derive(Clone, Copy, Default)]
    struct Q {
        a00: f64, a01: f64, a02: f64, a11: f64, a12: f64, a22: f64,
        b0: f64, b1: f64, b2: f64, c: f64,
    }
    impl Q {
        fn add_plane(&mut self, n: DVec3, d: f64, w: f64) {
            self.a00 += w * n.x * n.x;
            self.a01 += w * n.x * n.y;
            self.a02 += w * n.x * n.z;
            self.a11 += w * n.y * n.y;
            self.a12 += w * n.y * n.z;
            self.a22 += w * n.z * n.z;
            self.b0 += w * d * n.x;
            self.b1 += w * d * n.y;
            self.b2 += w * d * n.z;
            self.c += w * d * d;
        }
        fn plus(self, o: Self) -> Self {
            Self {
                a00: self.a00 + o.a00, a01: self.a01 + o.a01, a02: self.a02 + o.a02,
                a11: self.a11 + o.a11, a12: self.a12 + o.a12, a22: self.a22 + o.a22,
                b0: self.b0 + o.b0, b1: self.b1 + o.b1, b2: self.b2 + o.b2, c: self.c + o.c,
            }
        }
        fn eval(&self, p: DVec3) -> f64 {
            let quad = self.a00 * p.x * p.x + self.a11 * p.y * p.y + self.a22 * p.z * p.z
                + 2.0 * (self.a01 * p.x * p.y + self.a02 * p.x * p.z + self.a12 * p.y * p.z);
            let lin = 2.0 * (self.b0 * p.x + self.b1 * p.y + self.b2 * p.z);
            (quad + lin + self.c).max(0.0)
        }
    }

    let mut quadrics = vec![Q::default(); nv];
    let mut vert_tris: Vec<Vec<usize>> = vec![Vec::new(); nv];
    let mut edges = BTreeSet::new();

    for (ti, t_opt) in tris.iter().enumerate() {
        let Some(t) = *t_opt else { continue };
        let [a, b, c] = t.map(|v| pos[v as usize]);
        let cross = (b - a).cross(c - a);
        let area = 0.5 * cross.length();
        let n = cross.normalize_or_zero();
        let d = -n.dot(a);
        for &v in &t {
            quadrics[v as usize].add_plane(n, d, area.max(1e-12));
            vert_tris[v as usize].push(ti);
        }
        for (u, v) in [(t[0], t[1]), (t[1], t[2]), (t[2], t[0])] {
            edges.insert(if u < v { (u, v) } else { (v, u) });
        }
    }

    #[derive(Clone, Copy)]
    struct Cand {
        cost_bits: u64,
        u: u32,
        v: u32,
        ver_u: u32,
        ver_v: u32,
    }
    impl PartialEq for Cand {
        fn eq(&self, o: &Self) -> bool {
            self.cost_bits == o.cost_bits && self.u == o.u && self.v == o.v
        }
    }
    impl Eq for Cand {}
    impl PartialOrd for Cand {
        fn partial_cmp(&self, o: &Self) -> Option<std::cmp::Ordering> {
            Some(self.cmp(o))
        }
    }
    impl Ord for Cand {
        fn cmp(&self, o: &Self) -> std::cmp::Ordering {
            // Min-heap: reverse compare on non-negative f64 bits
            o.cost_bits
                .cmp(&self.cost_bits)
                .then_with(|| o.u.cmp(&self.u))
                .then_with(|| o.v.cmp(&self.v))
        }
    }

    let (lo, hi) = bounds(g);
    let max_err = ((hi - lo).length() as f64 * 0.015 * adaptivity).powi(3);
    let mut ver = vec![0u32; nv];
    let mut removed = vec![false; nv];
    let mut heap = BinaryHeap::with_capacity(edges.len());

    let eval_edge = |u: u32, v: u32, pos: &[DVec3], qs: &[Q]| -> (f64, DVec3) {
        let q = qs[u as usize].plus(qs[v as usize]);
        let pu = pos[u as usize];
        let pv = pos[v as usize];
        let pm = (pu + pv) * 0.5;
        let mut best = (q.eval(pm), pm);
        for cand in [pu, pv] {
            let e = q.eval(cand);
            if e < best.0 {
                best = (e, cand);
            }
        }
        best
    };

    for (u, v) in edges {
        let (cost, _) = eval_edge(u, v, &pos, &quadrics);
        if cost <= max_err {
            heap.push(Cand {
                cost_bits: cost.max(0.0).to_bits(),
                u,
                v,
                ver_u: 0,
                ver_v: 0,
            });
        }
    }

    let neighbors_of = |v: u32, vert_tris: &[Vec<usize>], tris: &[Option<[u32; 3]>]| -> BTreeSet<u32> {
        let mut set = BTreeSet::new();
        for &ti in &vert_tris[v as usize] {
            if let Some(t) = tris[ti] {
                for x in t {
                    if x != v {
                        set.insert(x);
                    }
                }
            }
        }
        set
    };

    while alive_tris > target_tris
        && let Some(c) = heap.pop()
    {
        let (u, v) = (c.u, c.v);
        if removed[u as usize] || removed[v as usize] || ver[u as usize] != c.ver_u || ver[v as usize] != c.ver_v {
            continue;
        }
        let (cost, p_new) = eval_edge(u, v, &pos, &quadrics);
        if cost > max_err {
            break;
        }
        // Manifold link condition: common 1-ring neighbors of u and v must be exactly 2!
        let nu_set = neighbors_of(u, &vert_tris, &tris);
        if !nu_set.contains(&v) {
            continue;
        }
        let nv_set = neighbors_of(v, &vert_tris, &tris);
        let common = nu_set.intersection(&nv_set).count();
        if common != 2 {
            continue;
        }
        // Check no non-collapsed incident triangle flips normal or degenerates!
        let mut ok = true;
        let mut shared_count = 0usize;
        for &ti in vert_tris[u as usize].iter().chain(vert_tris[v as usize].iter()) {
            let Some(t) = tris[ti] else { continue };
            let has_u = t.contains(&u);
            let has_v = t.contains(&v);
            if has_u && has_v {
                shared_count += 1;
                continue;
            }
            let [a0, b0, c0] = t.map(|x| pos[x as usize]);
            let [a1, b1, c1] = t.map(|x| if x == u || x == v { p_new } else { pos[x as usize] });
            let n0 = (b0 - a0).cross(c0 - a0).normalize_or_zero();
            let raw1 = (b1 - a1).cross(c1 - a1);
            let area2 = raw1.length();
            let per2 = (b1 - a1).length_squared() + (c1 - b1).length_squared() + (a1 - c1).length_squared();
            if area2 <= 1e-6 * per2 || raw1.normalize_or_zero().dot(n0) < 0.35 {
                ok = false;
                break;
            }
        }
        if !ok || shared_count != 4 {
            // shared_count == 4 because the 2 collapsed triangles appear in both vert_tris[u] and vert_tris[v]
            continue;
        }

        // Collapse v -> u!
        pos[u as usize] = p_new;
        quadrics[u as usize] = quadrics[u as usize].plus(quadrics[v as usize]);
        removed[v as usize] = true;
        ver[u as usize] += 1;

        let v_list = std::mem::take(&mut vert_tris[v as usize]);
        for ti in v_list {
            let Some(t) = tris[ti] else { continue };
            if t.contains(&u) {
                tris[ti] = None;
                alive_tris = alive_tris.saturating_sub(1);
            } else {
                let mut nt = t;
                for x in &mut nt {
                    if *x == v {
                        *x = u;
                    }
                }
                tris[ti] = Some(nt);
                vert_tris[u as usize].push(ti);
            }
        }
        vert_tris[u as usize].retain(|&ti| tris[ti].is_some());
        vert_tris[u as usize].sort_unstable();
        vert_tris[u as usize].dedup();

        let new_nbrs = neighbors_of(u, &vert_tris, &tris);
        for nb in new_nbrs {
            ver[nb as usize] += 1;
            let (a, b) = if u < nb { (u, nb) } else { (nb, u) };
            let (ncost, _) = eval_edge(a, b, &pos, &quadrics);
            if ncost <= max_err {
                heap.push(Cand {
                    cost_bits: ncost.max(0.0).to_bits(),
                    u: a,
                    v: b,
                    ver_u: ver[a as usize],
                    ver_v: ver[b as usize],
                });
            }
        }
    }

    // Compact output
    let mut remap = vec![u32::MAX; nv];
    let mut out_pos = Vec::new();
    let mut out_tris = Vec::with_capacity(alive_tris);
    for t in tris.into_iter().flatten() {
        if t[0] == t[1] || t[1] == t[2] || t[0] == t[2] {
            continue;
        }
        let mut nt = [0u32; 3];
        for (k, &old) in t.iter().enumerate() {
            let slot = &mut remap[old as usize];
            if *slot == u32::MAX {
                *slot = out_pos.len() as u32;
                out_pos.push(pos[old as usize].as_vec3().to_array());
            }
            nt[k] = *slot;
        }
        out_tris.push(nt);
    }
    if !out_tris.is_empty() {
        g.positions = out_pos;
        g.indices = out_tris;
    }
}

pub(crate) fn voxel_remesh(g: &Geometry, a: &[Value], o: &Value) -> Result<Geometry> {
    let (lo_v, hi_v) = bounds(g);
    let span_v = hi_v - lo_v;
    let max_span = span_v.max_element();
    let min_span = span_v.min_element();
    ensure!(
        max_span.is_finite() && max_span > 0.0,
        "error[BA303]: cannot voxelRemesh an empty mesh"
    );

    let voxel_val = a
        .first()
        .filter(|v| !v.is_null() && !v.is_object())
        .or_else(|| o.get("voxelSize"))
        .or_else(|| o.get("size"));
    let h_f32 = match voxel_val {
        Some(v) => positive(v, "voxelSize")?,
        None => (max_span / 56.0).max(1e-4),
    };
    let h = h_f32 as f64;
    ensure!(
        h <= (max_span as f64) * 0.5,
        "error[BA302]: voxelSize ({h_f32}) is too large for mesh bounds ({:.4} x {:.4} x {:.4}) | fix: pass voxelSize <= {:.4}",
        span_v.x,
        span_v.y,
        span_v.z,
        (min_span * 0.2).max(max_span * 0.02)
    );

    let opts = if let Some(first_obj) = a.first().filter(|v| v.is_object()) {
        first_obj
    } else {
        o
    };

    let smooth_iters = count(
        opts.get("smooth").unwrap_or(&Value::Null),
        4,
        0,
        64,
        "smooth",
    )?;
    let blend = opts
        .get("blend")
        .or_else(|| opts.get("smoothRadius"))
        .filter(|v| !v.is_null())
        .map(|v| num(v, "blend"))
        .transpose()?
        .unwrap_or(0.0) as f64;
    ensure!(blend >= 0.0, "error[BA302]: voxelRemesh blend radius must be non-negative");

    let adaptivity = opts
        .get("adaptivity")
        .filter(|v| !v.is_null())
        .map(|v| num(v, "adaptivity"))
        .transpose()?
        .unwrap_or(0.0) as f64;
    ensure!(
        (0.0..1.0).contains(&adaptivity),
        "error[BA302]: voxelRemesh adaptivity must be in [0, 1)"
    );

    let sym_axis = match opts.get("symmetry").and_then(Value::as_str) {
        Some("x" | "X") => Some(0usize),
        Some("y" | "Y") => Some(1usize),
        Some("z" | "Z") => Some(2usize),
        Some("none" | "false" | "") | None => None,
        Some(other) => return Err(diag::unknown("BA302", "symmetry", other, &["x", "y", "z", "none"], |s| format!("\"{s}\""))),
    };

    let pad = 3.0 * h + blend;
    let mut lo = lo_v.as_dvec3() - DVec3::splat(pad);
    let mut hi = hi_v.as_dvec3() + DVec3::splat(pad);

    // Center symmetry axis (or naturally centered X blockout) symmetrically around 0.0!
    for ax in 0..3 {
        if sym_axis == Some(ax) || (ax == 0 && (lo_v.x + hi_v.x).abs() <= span_v.x * 0.02) {
            let reach = lo[ax].abs().max(hi[ax].abs());
            lo[ax] = -reach;
            hi[ax] = reach;
        }
    }

    let span = hi - lo;
    let nx = ((span.x / h).ceil() as usize).max(4) + 1;
    let ny = ((span.y / h).ceil() as usize).max(4) + 1;
    let nz = ((span.z / h).ceil() as usize).max(4) + 1;
    let total = nx
        .checked_mul(ny)
        .and_then(|n| n.checked_mul(nz))
        .context("error[BA302]: voxelRemesh grid resolution overflow; increase voxelSize")?;

    // Re-center exact grid origin symmetrically around [lo, hi] midpoint
    let center = (lo + hi) * 0.5;
    let origin = DVec3::new(
        center.x - 0.5 * ((nx - 1) as f64) * h,
        center.y - 0.5 * ((ny - 1) as f64) * h,
        center.z - 0.5 * ((nz - 1) as f64) * h,
    );
    let grid_hi = DVec3::new(
        origin.x + ((nx - 1) as f64) * h,
        origin.y + ((ny - 1) as f64) * h,
        origin.z + ((nz - 1) as f64) * h,
    );

    // Auto-orient each connected component individually so any reversed loft/shell in a `.join()` bundle has outward winding!
    let oriented_g = orient_connected_components(g);
    let g = &oriented_g;

    // 1. 3-axis generalized winding inside/outside majority vote + single-voxel speckle cleanup
    let mut inside_votes = vec![0u8; total];
    let dims = [nx, ny, nz];
    accum_axis_winding(g, origin, h, dims, [0, 1, 2], &mut inside_votes);
    accum_axis_winding(g, origin, h, dims, [1, 2, 0], &mut inside_votes);
    accum_axis_winding(g, origin, h, dims, [2, 0, 1], &mut inside_votes);

    let mut is_inside: Vec<bool> = inside_votes.iter().map(|&v| v >= 2).collect();
    clean_isolated_voxel_specks(&mut is_inside, nx, ny, nz);

    // Identify true boundary-band grid vertices (at least one 3x3x3 neighbor has opposite inside/outside sign).
    // Deep interior vertices inside a `.join()` overlap get far negative SDF so buried internal walls are 100% invisible!
    let boundary_band = compute_boundary_mask(&is_inside, nx, ny, nz);

    // 2. Narrow-band exact point-to-triangle distance splatting (only onto true exterior boundary band!)
    let band = 2.6 * h + blend;
    let far_d2 = (band + h).powi(2);
    let mut dist_sq = vec![far_d2; total];
    let strides = [1usize, nx, nx * ny];

    for tri in &g.indices {
        let a = Vec3::from_array(g.positions[tri[0] as usize]).as_dvec3();
        let b = Vec3::from_array(g.positions[tri[1] as usize]).as_dvec3();
        let c = Vec3::from_array(g.positions[tri[2] as usize]).as_dvec3();
        // Skip triangles completely buried deep inside the union interior!
        if is_triangle_buried([a, b, c], origin, h, dims, &is_inside, &boundary_band) {
            continue;
        }
        let n_raw = (b - a).cross(c - a);
        let w = n_raw.abs().max_position();
        let u = (w + 1) % 3;
        let v = (w + 2) % 3;

        let t_min = a.min(b).min(c);
        let t_max = a.max(b).max(c);

        let iu0 = (((t_min[u] - band - origin[u]) / h).floor().max(0.0) as usize).min(dims[u] - 1);
        let iu1 = (((t_max[u] + band - origin[u]) / h).ceil().max(0.0) as usize).min(dims[u] - 1);
        let iv0 = (((t_min[v] - band - origin[v]) / h).floor().max(0.0) as usize).min(dims[v] - 1);
        let iv1 = (((t_max[v] + band - origin[v]) / h).ceil().max(0.0) as usize).min(dims[v] - 1);
        let iw_min_all = (((t_min[w] - band - origin[w]) / h).floor().max(0.0) as usize).min(dims[w] - 1);
        let iw_max_all = (((t_max[w] + band - origin[w]) / h).ceil().max(0.0) as usize).min(dims[w] - 1);

        let a2 = DVec2::new(a[u], a[v]);
        let b2 = DVec2::new(b[u], b[v]);
        let c2 = DVec2::new(c[u], c[v]);
        let band2 = band * band;
        let w_margin = 2.6 * band;

        for iv in iv0..=iv1 {
            let pv = origin[v] + iv as f64 * h;
            for iu in iu0..=iu1 {
                let pu = origin[u] + iu as f64 * h;
                let (d2_2d, bu, bv, bw) = closest_2d_tri_bary(DVec2::new(pu, pv), a2, b2, c2);
                if d2_2d > band2 {
                    continue;
                }
                let qw = bu * a[w] + bv * b[w] + bw * c[w];
                let iw0 = (((qw - w_margin - origin[w]) / h).floor().max(0.0) as usize).max(iw_min_all);
                let iw1 = (((qw + w_margin - origin[w]) / h).ceil().max(0.0) as usize).min(iw_max_all);
                if iw0 > iw1 {
                    continue;
                }
                let base_uv = iv * strides[v] + iu * strides[u];
                for iw in iw0..=iw1 {
                    let flat_idx = base_uv + iw * strides[w];
                    if !boundary_band[flat_idx] {
                        continue;
                    }
                    let pw = origin[w] + iw as f64 * h;
                    let mut p = DVec3::ZERO;
                    p[u] = pu;
                    p[v] = pv;
                    p[w] = pw;
                    let d2 = point_tri_dist_sq(p, a, b, c);
                    let slot = &mut dist_sq[flat_idx];
                    if d2 < *slot {
                        *slot = d2;
                    }
                }
            }
        }
    }

    let mut values = Vec::with_capacity(total);
    for ((&d2, &ins), &on_bnd) in dist_sq.iter().zip(is_inside.iter()).zip(boundary_band.iter()) {
        let d = if on_bnd { d2.sqrt().max(1e-4 * h) } else { band + h };
        let signed = if ins { -d } else { d };
        values.push(signed as f32);
    }

    if blend > 0.0 {
        let passes = ((blend / h).round() as usize).clamp(1, 12);
        blur_sdf(&mut values, nx, ny, nz, passes);
    }

    if let Some(ax) = sym_axis {
        let mut sym_vals = values.clone();
        for iz in 0..nz {
            for iy in 0..ny {
                for ix in 0..nx {
                    let coords = [ix, iy, iz];
                    let mut mcoords = coords;
                    mcoords[ax] = dims[ax] - 1 - coords[ax];
                    let i0 = (coords[2] * ny + coords[1]) * nx + coords[0];
                    let i1 = (mcoords[2] * ny + mcoords[1]) * nx + mcoords[0];
                    sym_vals[i0] = 0.5 * (values[i0] + values[i1]);
                }
            }
        }
        values = sym_vals;
    }

    // Ensure outer boundary cells stay strictly positive (closed volume) and avoid exact 0.0 nodal slivers
    let eps = (1e-4 * h) as f32;
    let pos_floor = (0.25 * h) as f32;
    for iz in 0..nz {
        let bz = iz == 0 || iz + 1 == nz;
        for iy in 0..ny {
            let by = iy == 0 || iy + 1 == ny;
            for ix in 0..nx {
                let bx = ix == 0 || ix + 1 == nx;
                let slot = &mut values[(iz * ny + iy) * nx + ix];
                if bx || by || bz {
                    *slot = slot.max(pos_floor);
                } else if slot.abs() < eps {
                    *slot = if *slot >= 0.0 { eps } else { -eps };
                }
            }
        }
    }

    let grid = SdfGrid {
        origin,
        h,
        nx,
        ny,
        nz,
        values,
    };

    // 3. Extract guaranteed closed 2-manifold surface via Manifold::level_set
    let mbox = MBox::from_points(
        MVec3::new(origin.x, origin.y, origin.z),
        MVec3::new(grid_hi.x, grid_hi.y, grid_hi.z),
    );
    let manifold = Manifold::level_set(
        |p: MVec3| -grid.sample(DVec3::new(p.x, p.y, p.z)),
        mbox,
        h,
    );
    let gl = manifold.get_mesh_glp::<f64, u32>(-1);
    ensure!(
        gl.num_tri() > 0,
        "error[BA303]: voxelRemesh produced no surface (voxelSize {h_f32} may be larger than thin features) | fix: reduce voxelSize to {:.4}",
        (min_span * 0.15).max(max_span * 0.015)
    );
    check_size(gl.num_vert(), gl.num_tri())?;

    let mut ids: HashMap<[u32; 3], u32> = HashMap::with_capacity(gl.num_vert());
    let mut raw_pos = Vec::with_capacity(gl.num_vert());
    let mut remap = Vec::with_capacity(gl.num_vert());
    for i in 0..gl.num_vert() {
        let p = gl.get_vert_pos(i);
        let p = [p[0] as f32, p[1] as f32, p[2] as f32];
        ensure!(
            p[0].is_finite() && p[1].is_finite() && p[2].is_finite(),
            "error[BA302]: voxelRemesh produced non-finite vertices"
        );
        let key = [p[0].to_bits(), p[1].to_bits(), p[2].to_bits()];
        let id = *ids.entry(key).or_insert_with(|| {
            let id = raw_pos.len() as u32;
            raw_pos.push(p);
            id
        });
        remap.push(id);
    }

    let mut tris = Vec::with_capacity(gl.num_tri());
    for i in 0..gl.num_tri() {
        let t = gl.get_tri_verts(i);
        let (Some(&a), Some(&b), Some(&c)) = (
            remap.get(t[0] as usize),
            remap.get(t[1] as usize),
            remap.get(t[2] as usize),
        ) else {
            bail!("error[BA305]: voxelRemesh produced invalid triangle index");
        };
        if a == b || b == c || a == c {
            continue;
        }
        tris.push([a, b, c]);
    }
    let mut out_id = vec![u32::MAX; raw_pos.len()];
    let mut positions = Vec::new();
    let mut indices = Vec::with_capacity(tris.len());
    for t in tris {
        let mut tri = [0u32; 3];
        for (k, &old) in t.iter().enumerate() {
            let slot = &mut out_id[old as usize];
            if *slot == u32::MAX {
                *slot = positions.len() as u32;
                positions.push(raw_pos[old as usize]);
            }
            tri[k] = *slot;
        }
        indices.push(tri);
    }

    let mut out = Geometry { positions, indices };
    orient(&mut out);

    // 4. Heal any saddle-point pinched vertices, run valence edge flips + Taubin smooth + optional QEM adaptivity
    heal_extracted_manifold(&mut out, h);
    improve_valence_flips(&mut out);
    if smooth_iters > 0 {
        taubin_smooth(&mut out, smooth_iters, 1.0);
    }
    if adaptivity > 0.0 {
        adaptive_decimate(&mut out, adaptivity);
    }
    heal_extracted_manifold(&mut out, h);
    if let Some(ax) = sym_axis {
        let mut pm = super::poly::PolyMesh::from_geometry(&out, &BTreeMap::new());
        if super::poly::mirror_axis(&mut pm, ax, &serde_json::json!({ "about": 0.0, "clip": true })).is_ok()
            && let Ok(mut sym_g) = pm.to_geometry()
        {
            orient(&mut sym_g);
            out = sym_g;
        }
    }
    require_solid(out, "reduce voxelSize so thin features stay resolved")
}

/// Orient each connected triangle shell independently so `.join(...)` bundles containing an inverted loft still union properly.
fn orient_connected_components(g: &Geometry) -> Geometry {
    let nv = g.positions.len();
    let nt = g.indices.len();
    if nv == 0 || nt == 0 {
        return g.clone();
    }
    let mut parent: Vec<usize> = (0..nv).collect();
    let find = |p: &mut [usize], mut x: usize| -> usize {
        while p[x] != x {
            p[x] = p[p[x]];
            x = p[x];
        }
        x
    };
    for &[a, b, c] in &g.indices {
        let ra = find(&mut parent, a as usize);
        let rb = find(&mut parent, b as usize);
        let rc = find(&mut parent, c as usize);
        parent[rb] = ra;
        parent[rc] = ra;
    }
    let mut comp_vol: BTreeMap<usize, f64> = BTreeMap::new();
    let mut comp_orig: BTreeMap<usize, DVec3> = BTreeMap::new();
    for &[a, b, c] in &g.indices {
        let r = find(&mut parent, a as usize);
        let pa = Vec3::from_array(g.positions[a as usize]).as_dvec3();
        let pb = Vec3::from_array(g.positions[b as usize]).as_dvec3();
        let pc = Vec3::from_array(g.positions[c as usize]).as_dvec3();
        let o = *comp_orig.entry(r).or_insert(pa);
        *comp_vol.entry(r).or_default() += (pa - o).dot((pb - o).cross(pc - o));
    }
    let mut indices = g.indices.clone();
    for t in &mut indices {
        let r = find(&mut parent, t[0] as usize);
        if comp_vol.get(&r).copied().unwrap_or(0.0) < 0.0 {
            t.swap(1, 2);
        }
    }
    Geometry {
        positions: g.positions.clone(),
        indices,
    }
}

fn clean_isolated_voxel_specks(is_inside: &mut [bool], nx: usize, ny: usize, nz: usize) {
    let idx = |x: usize, y: usize, z: usize| (z * ny + y) * nx + x;
    let copy = is_inside.to_vec();
    for z in 1..nz.saturating_sub(1) {
        for y in 1..ny.saturating_sub(1) {
            for x in 1..nx.saturating_sub(1) {
                let c = copy[idx(x, y, z)];
                let nbrs = [
                    copy[idx(x - 1, y, z)],
                    copy[idx(x + 1, y, z)],
                    copy[idx(x, y - 1, z)],
                    copy[idx(x, y + 1, z)],
                    copy[idx(x, y, z - 1)],
                    copy[idx(x, y, z + 1)],
                ];
                if nbrs.iter().all(|&n| n != c) {
                    is_inside[idx(x, y, z)] = !c;
                }
            }
        }
    }
}

fn compute_boundary_mask(is_inside: &[bool], nx: usize, ny: usize, nz: usize) -> Vec<bool> {
    let idx = |x: usize, y: usize, z: usize| (z * ny + y) * nx + x;
    // Mark grid vertices within 2 voxels of any sign change so the narrow-band gradient is smooth!
    let mut near1 = vec![false; is_inside.len()];
    for z in 0..nz {
        for y in 0..ny {
            for x in 0..nx {
                let c = is_inside[idx(x, y, z)];
                let mut diff = false;
                for dz in z.saturating_sub(1)..=(z + 1).min(nz - 1) {
                    for dy in y.saturating_sub(1)..=(y + 1).min(ny - 1) {
                        for dx in x.saturating_sub(1)..=(x + 1).min(nx - 1) {
                            if is_inside[idx(dx, dy, dz)] != c {
                                diff = true;
                                break;
                            }
                        }
                        if diff { break; }
                    }
                    if diff { break; }
                }
                near1[idx(x, y, z)] = diff;
            }
        }
    }
    let mut near2 = near1.clone();
    for z in 0..nz {
        for y in 0..ny {
            for x in 0..nx {
                if near1[idx(x, y, z)] {
                    for dz in z.saturating_sub(1)..=(z + 1).min(nz - 1) {
                        for dy in y.saturating_sub(1)..=(y + 1).min(ny - 1) {
                            for dx in x.saturating_sub(1)..=(x + 1).min(nx - 1) {
                                near2[idx(dx, dy, dz)] = true;
                            }
                        }
                    }
                }
            }
        }
    }
    near2
}

fn is_triangle_buried(
    [a, b, c]: [DVec3; 3],
    origin: DVec3,
    h: f64,
    dims: [usize; 3],
    is_inside: &[bool],
    boundary_band: &[bool],
) -> bool {
    let lo = a.min(b).min(c);
    let hi = a.max(b).max(c);
    let ix0 = (((lo.x - origin.x) / h).floor().max(0.0) as usize).min(dims[0] - 1);
    let ix1 = (((hi.x - origin.x) / h).ceil().max(0.0) as usize).min(dims[0] - 1);
    let iy0 = (((lo.y - origin.y) / h).floor().max(0.0) as usize).min(dims[1] - 1);
    let iy1 = (((hi.y - origin.y) / h).ceil().max(0.0) as usize).min(dims[1] - 1);
    let iz0 = (((lo.z - origin.z) / h).floor().max(0.0) as usize).min(dims[2] - 1);
    let iz1 = (((hi.z - origin.z) / h).ceil().max(0.0) as usize).min(dims[2] - 1);
    // Check sample points across the triangle (vertices + midpoints + centroid):
    // if every nearby grid cell is deep inside (!boundary_band && is_inside), this triangle is completely buried!
    let samples = [a, b, c, (a + b) * 0.5, (b + c) * 0.5, (c + a) * 0.5, (a + b + c) / 3.0];
    if (ix1 - ix0) <= 4 && (iy1 - iy0) <= 4 && (iz1 - iz0) <= 4 {
        for iz in iz0..=iz1 {
            for iy in iy0..=iy1 {
                for ix in ix0..=ix1 {
                    let flat = (iz * dims[1] + iy) * dims[0] + ix;
                    if !is_inside[flat] || boundary_band[flat] {
                        return false;
                    }
                }
            }
        }
        return true;
    }
    for s in samples {
        let ix = (((s.x - origin.x) / h).round().max(0.0) as usize).min(dims[0] - 1);
        let iy = (((s.y - origin.y) / h).round().max(0.0) as usize).min(dims[1] - 1);
        let iz = (((s.z - origin.z) / h).round().max(0.0) as usize).min(dims[2] - 1);
        let flat = (iz * dims[1] + iy) * dims[0] + ix;
        if !is_inside[flat] || boundary_band[flat] {
            return false;
        }
    }
    false
}

/// Heal saddle-point pinched vertices, tiny floating dust tetrahedra, and degenerate slivers
/// so `topology::inspect` guarantees `watertight == true` across all voxel grid parities.
fn heal_extracted_manifold(g: &mut Geometry, h: f64) {
    if let Some(repaired) = crate::boolean::repair_degenerates(g)
        && !repaired.indices.is_empty()
    {
        *g = repaired;
    }
    split_pinched_vertices(g, h);
    prune_dust_and_orient_components(g);
    if let Some(repaired) = crate::boolean::repair_degenerates(g)
        && !repaired.indices.is_empty()
    {
        *g = repaired;
    }
    split_pinched_vertices(g, h);
}

fn split_pinched_vertices(g: &mut Geometry, h: f64) {
    if g.indices.is_empty() || g.positions.is_empty() {
        return;
    }
    let corner_count = g.indices.len() * 3;
    let mut he_map: BTreeMap<(u32, u32), Vec<usize>> = BTreeMap::new();
    for (fi, face) in g.indices.iter().enumerate() {
        for k in 0..3 {
            let u = face[k];
            let v = face[(k + 1) % 3];
            he_map.entry((u, v)).or_default().push(fi * 3 + k);
        }
    }
    let mut opposite = vec![usize::MAX; corner_count];
    for (&(u, v), c_uv) in &he_map {
        if u < v
            && c_uv.len() == 1
            && let Some(c_vu) = he_map.get(&(v, u))
            && c_vu.len() == 1
        {
            opposite[c_uv[0]] = c_vu[0];
            opposite[c_vu[0]] = c_uv[0];
        }
    }

    let mut visited = vec![false; corner_count];
    let mut seen_vert = vec![false; g.positions.len()];
    let mut extra_cycles: Vec<(u32, Vec<usize>)> = Vec::new();

    for start in 0..corner_count {
        if visited[start] {
            continue;
        }
        let v = g.indices[start / 3][start % 3];
        let mut cycle = Vec::new();
        let mut corner = start;
        let mut closed_ok = true;
        loop {
            visited[corner] = true;
            cycle.push(corner);
            let across = opposite[corner];
            if across == usize::MAX {
                closed_ok = false;
                break;
            }
            let base = across - (across % 3);
            corner = base + (across % 3 + 1) % 3;
            if corner == start {
                break;
            }
            if visited[corner] {
                closed_ok = false;
                break;
            }
        }
        if closed_ok {
            if seen_vert[v as usize] {
                extra_cycles.push((v, cycle));
            } else {
                seen_vert[v as usize] = true;
            }
        }
    }

    if extra_cycles.is_empty() {
        return;
    }

    for (v, cycle) in extra_cycles {
        let pv = Vec3::from_array(g.positions[v as usize]).as_dvec3();
        let mut centroid_sum = DVec3::ZERO;
        for &c in &cycle {
            let tri = g.indices[c / 3];
            let tc = (Vec3::from_array(g.positions[tri[0] as usize]).as_dvec3()
                + Vec3::from_array(g.positions[tri[1] as usize]).as_dvec3()
                + Vec3::from_array(g.positions[tri[2] as usize]).as_dvec3())
                / 3.0;
            centroid_sum += tc;
        }
        let avg_c = centroid_sum / (cycle.len() as f64);
        let nudge = (avg_c - pv).normalize_or_zero() * (1e-4 * h);
        let new_id = g.positions.len() as u32;
        g.positions.push((pv + nudge).as_vec3().to_array());
        for c in cycle {
            g.indices[c / 3][c % 3] = new_id;
        }
    }
}

fn prune_dust_and_orient_components(g: &mut Geometry) {
    let nv = g.positions.len();
    if nv == 0 || g.indices.is_empty() {
        return;
    }
    let mut parent: Vec<usize> = (0..nv).collect();
    let find = |p: &mut [usize], mut x: usize| -> usize {
        while p[x] != x {
            p[x] = p[p[x]];
            x = p[x];
        }
        x
    };
    for &[a, b, c] in &g.indices {
        let ra = find(&mut parent, a as usize);
        let rb = find(&mut parent, b as usize);
        let rc = find(&mut parent, c as usize);
        parent[rb] = ra;
        parent[rc] = ra;
    }
    let mut comp_tris: BTreeMap<usize, Vec<[u32; 3]>> = BTreeMap::new();
    for &t in &g.indices {
        let r = find(&mut parent, t[0] as usize);
        comp_tris.entry(r).or_default().push(t);
    }
    let mut comp_vols: Vec<(f64, Vec<[u32; 3]>)> = Vec::with_capacity(comp_tris.len());
    for (_, mut tris) in comp_tris {
        let o = Vec3::from_array(g.positions[tris[0][0] as usize]).as_dvec3();
        let vol6: f64 = tris
            .iter()
            .map(|t| {
                let [a, b, c] = t.map(|i| Vec3::from_array(g.positions[i as usize]).as_dvec3() - o);
                a.dot(b.cross(c))
            })
            .sum();
        if vol6 < 0.0 {
            for t in &mut tris {
                t.swap(1, 2);
            }
        }
        comp_vols.push((vol6.abs(), tris));
    }
    let max_vol = comp_vols.iter().map(|(v, _)| *v).fold(0.0f64, f64::max);
    let mut kept_tris = Vec::with_capacity(g.indices.len());
    for (vol, tris) in comp_vols {
        // Drop tiny <= 8-triangle saddle-voxel specks with < 0.01% of main volume
        if tris.len() <= 8 && vol < max_vol * 1e-4 {
            continue;
        }
        kept_tris.extend(tris);
    }
    if kept_tris.is_empty() {
        return;
    }
    // Compact unreferenced vertices so `all_used` in `topology::inspect` stays true!
    let mut remap = vec![u32::MAX; g.positions.len()];
    let mut new_pos = Vec::with_capacity(g.positions.len());
    let mut new_tris = Vec::with_capacity(kept_tris.len());
    for t in kept_tris {
        let mut nt = [0u32; 3];
        for (k, &old) in t.iter().enumerate() {
            let slot = &mut remap[old as usize];
            if *slot == u32::MAX {
                *slot = new_pos.len() as u32;
                new_pos.push(g.positions[old as usize]);
            }
            nt[k] = *slot;
        }
        new_tris.push(nt);
    }
    g.positions = new_pos;
    g.indices = new_tris;
}
pub(super) struct MeshSdfSampler {
    grid: SdfGrid,
    lo: DVec3,
    hi: DVec3,
}

impl MeshSdfSampler {
    pub(super) fn from_geometry(g: &Geometry) -> Result<Self> {
        let oriented = orient_connected_components(g);
        let (lo_v, hi_v) = bounds(&oriented);
        let span_v = (hi_v - lo_v).max(Vec3::splat(1e-4));
        let h = (span_v.max_element() as f64 / 72.0).max(1e-4);
        let pad = 3.0 * h;
        let lo = lo_v.as_dvec3() - DVec3::splat(pad);
        let hi = hi_v.as_dvec3() + DVec3::splat(pad);
        let span = hi - lo;
        let nx = ((span.x / h).ceil() as usize).max(4) + 1;
        let ny = ((span.y / h).ceil() as usize).max(4) + 1;
        let nz = ((span.z / h).ceil() as usize).max(4) + 1;
        let total = nx
            .checked_mul(ny)
            .and_then(|n| n.checked_mul(nz))
            .context("sdf.mesh grid overflow")?;
        let dims = [nx, ny, nz];
        let mut inside_votes = vec![0u8; total];
        accum_axis_winding(&oriented, lo, h, dims, [0, 1, 2], &mut inside_votes);
        accum_axis_winding(&oriented, lo, h, dims, [1, 2, 0], &mut inside_votes);
        accum_axis_winding(&oriented, lo, h, dims, [2, 0, 1], &mut inside_votes);
        let mut is_inside: Vec<bool> = inside_votes.iter().map(|&v| v >= 2).collect();
        clean_isolated_voxel_specks(&mut is_inside, nx, ny, nz);
        let boundary_band = compute_boundary_mask(&is_inside, nx, ny, nz);

        let band = 2.6 * h;
        let far_d2 = (band + h).powi(2);
        let mut dist_sq = vec![far_d2; total];
        let strides = [1usize, nx, nx * ny];
        for tri in &oriented.indices {
            let a = Vec3::from_array(oriented.positions[tri[0] as usize]).as_dvec3();
            let b = Vec3::from_array(oriented.positions[tri[1] as usize]).as_dvec3();
            let c = Vec3::from_array(oriented.positions[tri[2] as usize]).as_dvec3();
            if is_triangle_buried([a, b, c], lo, h, dims, &is_inside, &boundary_band) {
                continue;
            }
            let n_raw = (b - a).cross(c - a);
            let w = n_raw.abs().max_position();
            let u = (w + 1) % 3;
            let v = (w + 2) % 3;
            let t_min = a.min(b).min(c);
            let t_max = a.max(b).max(c);
            let iu0 = (((t_min[u] - band - lo[u]) / h).floor().max(0.0) as usize).min(dims[u] - 1);
            let iu1 = (((t_max[u] + band - lo[u]) / h).ceil().max(0.0) as usize).min(dims[u] - 1);
            let iv0 = (((t_min[v] - band - lo[v]) / h).floor().max(0.0) as usize).min(dims[v] - 1);
            let iv1 = (((t_max[v] + band - lo[v]) / h).ceil().max(0.0) as usize).min(dims[v] - 1);
            let iw_min_all = (((t_min[w] - band - lo[w]) / h).floor().max(0.0) as usize).min(dims[w] - 1);
            let iw_max_all = (((t_max[w] + band - lo[w]) / h).ceil().max(0.0) as usize).min(dims[w] - 1);
            let (a2, b2, c2) = (DVec2::new(a[u], a[v]), DVec2::new(b[u], b[v]), DVec2::new(c[u], c[v]));
            let band2 = band * band;
            let w_margin = 2.6 * band;
            for iv in iv0..=iv1 {
                let pv = lo[v] + iv as f64 * h;
                for iu in iu0..=iu1 {
                    let pu = lo[u] + iu as f64 * h;
                    let (d2_2d, bu, bv, bw) = closest_2d_tri_bary(DVec2::new(pu, pv), a2, b2, c2);
                    if d2_2d > band2 {
                        continue;
                    }
                    let qw = bu * a[w] + bv * b[w] + bw * c[w];
                    let iw0 = (((qw - w_margin - lo[w]) / h).floor().max(0.0) as usize).max(iw_min_all);
                    let iw1 = (((qw + w_margin - lo[w]) / h).ceil().max(0.0) as usize).min(iw_max_all);
                    let base_uv = iv * strides[v] + iu * strides[u];
                    for iw in iw0..=iw1 {
                        let flat_idx = base_uv + iw * strides[w];
                        if !boundary_band[flat_idx] {
                            continue;
                        }
                        let pw = lo[w] + iw as f64 * h;
                        let mut p = DVec3::ZERO;
                        p[u] = pu;
                        p[v] = pv;
                        p[w] = pw;
                        let d2 = point_tri_dist_sq(p, a, b, c);
                        if d2 < dist_sq[flat_idx] {
                            dist_sq[flat_idx] = d2;
                        }
                    }
                }
            }
        }
        let values: Vec<f32> = dist_sq
            .iter()
            .zip(is_inside.iter())
            .zip(boundary_band.iter())
            .map(|((&d2, &ins), &on_bnd)| {
                let d = if on_bnd { d2.sqrt().max(1e-4 * h) } else { band + h };
                (if ins { -d } else { d }) as f32
            })
            .collect();
        let grid_hi = DVec3::new(
            lo.x + (nx - 1) as f64 * h,
            lo.y + (ny - 1) as f64 * h,
            lo.z + (nz - 1) as f64 * h,
        );
        Ok(Self {
            grid: SdfGrid { origin: lo, h, nx, ny, nz, values },
            lo: lo_v.as_dvec3(),
            hi: grid_hi.min(hi_v.as_dvec3()),
        })
    }

    #[inline]
    pub(super) fn bounds(&self) -> (DVec3, DVec3) {
        (self.lo, self.hi)
    }

    #[inline]
    pub(super) fn eval(&self, p: DVec3) -> f64 {
        let g_hi = DVec3::new(
            self.grid.origin.x + (self.grid.nx - 1) as f64 * self.grid.h,
            self.grid.origin.y + (self.grid.ny - 1) as f64 * self.grid.h,
            self.grid.origin.z + (self.grid.nz - 1) as f64 * self.grid.h,
        );
        let clamped = p.clamp(self.grid.origin, g_hi);
        let outside = (p - clamped).length();
        self.grid.sample(clamped) + outside
    }
}

pub(super) fn postprocess_isosurface(
    mut out: Geometry,
    h: f64,
    smooth_iters: usize,
    adaptivity: f64,
    sym_axis: Option<usize>,
) -> Result<Geometry> {
    orient(&mut out);
    heal_extracted_manifold(&mut out, h);
    improve_valence_flips(&mut out);
    if smooth_iters > 0 {
        taubin_smooth(&mut out, smooth_iters, 1.0);
    }
    if adaptivity > 0.0 {
        adaptive_decimate(&mut out, adaptivity);
    }
    heal_extracted_manifold(&mut out, h);
    if let Some(ax) = sym_axis {
        let mut pm = super::poly::PolyMesh::from_geometry(&out, &BTreeMap::new());
        if super::poly::mirror_axis(&mut pm, ax, &serde_json::json!({ "about": 0.0, "clip": true })).is_ok()
            && let Ok(mut sym_g) = pm.to_geometry()
        {
            orient(&mut sym_g);
            out = sym_g;
        }
    }
    require_solid(out, "reduce voxelSize so thin features stay resolved")
}