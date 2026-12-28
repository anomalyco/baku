//! Dynamic sphere, capsule and stackless-BVH triangle-mesh colliders.
//! Zero hardcoded collider-count caps. Shared by the CPU reference and GPU solver.

use crate::Error;
use bytemuck::{Pod, Zeroable};
use glam::Vec3;
use rayon::prelude::*;

pub const BVH_NONE: u32 = u32::MAX;
pub const TRI_DOUBLE_SIDED: u32 = 1;

/// Moving or stationary sphere collider in world metres.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SphereCollider {
    pub prev_center: [f32; 3],
    pub center: [f32; 3],
    pub radius: f32,
}

impl SphereCollider {
    pub fn stationary(center: [f32; 3], radius: f32) -> Self {
        Self {
            prev_center: center,
            center,
            radius,
        }
    }

    pub fn moving(prev_center: [f32; 3], center: [f32; 3], radius: f32) -> Self {
        Self {
            prev_center,
            center,
            radius,
        }
    }

    pub fn validate(&self) -> Result<(), Error> {
        if !self.prev_center.iter().all(|v| v.is_finite())
            || !self.center.iter().all(|v| v.is_finite())
            || !self.radius.is_finite()
            || self.radius <= 0.0
        {
            return Err(Error::Invalid("invalid sphere collider"));
        }
        Ok(())
    }
}

/// Moving or stationary capsule collider (segment `a..b` swept by `radius`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CapsuleCollider {
    pub prev_a: [f32; 3],
    pub prev_b: [f32; 3],
    pub a: [f32; 3],
    pub b: [f32; 3],
    pub radius: f32,
}

impl CapsuleCollider {
    pub fn stationary(a: [f32; 3], b: [f32; 3], radius: f32) -> Self {
        Self {
            prev_a: a,
            prev_b: b,
            a,
            b,
            radius,
        }
    }

    pub fn moving(
        prev_a: [f32; 3],
        prev_b: [f32; 3],
        a: [f32; 3],
        b: [f32; 3],
        radius: f32,
    ) -> Self {
        Self {
            prev_a,
            prev_b,
            a,
            b,
            radius,
        }
    }

    pub fn validate(&self) -> Result<(), Error> {
        if self
            .prev_a
            .iter()
            .chain(&self.prev_b)
            .chain(&self.a)
            .chain(&self.b)
            .any(|v| !v.is_finite())
            || !self.radius.is_finite()
            || self.radius <= 0.0
        {
            return Err(Error::Invalid("invalid capsule collider"));
        }
        Ok(())
    }
}

/// 32-byte stackless flat binary BVH node with an escape (skip) pointer.
/// Internal nodes have `tri == BVH_NONE` and their left child at `idx + 1`;
/// the right child lives at `nodes[idx + 1].escape`. `escape == BVH_NONE` ends traversal.
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable, PartialEq)]
pub struct BvhNode {
    pub lo: [f32; 3],
    pub escape: u32,
    pub hi: [f32; 3],
    pub tri: u32,
}

/// Deforming triangle-mesh collider accelerated by a stackless BVH.
/// Each leaf AABB bounds the triangle's full swept path from `prev_positions`
/// to `positions`, so moving bodies and thin cloth are queried conservatively.
#[derive(Clone, Debug)]
pub struct MeshCollider {
    pub prev_positions: Vec<[f32; 3]>,
    pub positions: Vec<[f32; 3]>,
    pub normals: Vec<[f32; 3]>,
    pub triangles: Vec<[u32; 3]>,
    pub tri_flags: Vec<u32>,
    pub nodes: Vec<BvhNode>,
    /// Maximum signed depth (metres) pushed out of a single-sided closed mesh.
    pub max_penetration_depth: f32,
}

impl MeshCollider {
    /// Build a stationary mesh collider. `double_sided` should be `true` for
    /// thin open shells (cloth, garments) and `false` for closed outward-wound bodies.
    pub fn new(
        positions: Vec<[f32; 3]>,
        triangles: Vec<[u32; 3]>,
        double_sided: bool,
    ) -> Result<Self, Error> {
        let prev = positions.clone();
        Self::moving(prev, positions, triangles, double_sided)
    }

    /// Build a moving/deforming mesh collider from previous and current vertex positions.
    pub fn moving(
        prev_positions: Vec<[f32; 3]>,
        positions: Vec<[f32; 3]>,
        triangles: Vec<[u32; 3]>,
        double_sided: bool,
    ) -> Result<Self, Error> {
        let flag = if double_sided { TRI_DOUBLE_SIDED } else { 0 };
        let tri_flags = vec![flag; triangles.len()];
        Self::with_flags(prev_positions, positions, triangles, tri_flags)
    }

    pub fn with_flags(
        prev_positions: Vec<[f32; 3]>,
        positions: Vec<[f32; 3]>,
        triangles: Vec<[u32; 3]>,
        tri_flags: Vec<u32>,
    ) -> Result<Self, Error> {
        if prev_positions.len() != positions.len() || tri_flags.len() != triangles.len() {
            return Err(Error::Invalid("mesh collider buffer length mismatch"));
        }
        if positions
            .iter()
            .chain(&prev_positions)
            .flatten()
            .any(|v| !v.is_finite())
        {
            return Err(Error::Invalid("non-finite mesh collider vertex"));
        }
        let vlen = positions.len();
        if u32::try_from(vlen).is_err() || u32::try_from(triangles.len()).is_err() {
            return Err(Error::Invalid("mesh collider index overflow"));
        }
        for &[a, b, c] in &triangles {
            if (a as usize) >= vlen || (b as usize) >= vlen || (c as usize) >= vlen {
                return Err(Error::Invalid("mesh collider triangle index out of bounds"));
            }
        }
        let normals = compute_vertex_normals(&positions, &triangles);
        let nodes = build_bvh(&prev_positions, &positions, &triangles);
        Ok(Self {
            prev_positions,
            positions,
            normals,
            triangles,
            tri_flags,
            nodes,
            max_penetration_depth: 0.025,
        })
    }

    /// Merge multiple mesh colliders (e.g. closed body + double-sided cloth) into one BVH.
    pub fn merge(parts: &[&MeshCollider]) -> Result<Self, Error> {
        let mut prev = Vec::new();
        let mut curr = Vec::new();
        let mut tris = Vec::new();
        let mut flags = Vec::new();
        let mut max_depth = 0.025f32;
        for part in parts {
            let base = u32::try_from(curr.len())
                .map_err(|_| Error::Invalid("merged mesh collider vertex overflow"))?;
            prev.extend_from_slice(&part.prev_positions);
            curr.extend_from_slice(&part.positions);
            tris.extend(part.triangles.iter().map(|t| [t[0] + base, t[1] + base, t[2] + base]));
            flags.extend_from_slice(&part.tri_flags);
            max_depth = max_depth.max(part.max_penetration_depth);
        }
        let mut merged = Self::with_flags(prev, curr, tris, flags)?;
        merged.max_penetration_depth = max_depth;
        Ok(merged)
    }

    /// O(N) refit for a deforming mesh with unchanged topology.
    /// Shifts the previous frame to the old `positions` and updates `positions` to `next`.
    pub fn advance_positions(&mut self, next: &[[f32; 3]]) -> Result<(), Error> {
        if next.len() != self.positions.len() {
            return Err(Error::Invalid("deforming mesh vertex count changed"));
        }
        if next.iter().flatten().any(|v| !v.is_finite()) {
            return Err(Error::Invalid("non-finite deformed mesh vertex"));
        }
        std::mem::swap(&mut self.prev_positions, &mut self.positions);
        self.positions.copy_from_slice(next);
        self.normals = compute_vertex_normals(&self.positions, &self.triangles);
        self.refit();
        Ok(())
    }

    /// O(N) refit with explicit `prev` and `curr` positions.
    pub fn set_positions(&mut self, prev: &[[f32; 3]], curr: &[[f32; 3]]) -> Result<(), Error> {
        if prev.len() != self.positions.len() || curr.len() != self.positions.len() {
            return Err(Error::Invalid("deforming mesh vertex count changed"));
        }
        if prev.iter().chain(curr).flatten().any(|v| !v.is_finite()) {
            return Err(Error::Invalid("non-finite deformed mesh vertex"));
        }
        self.prev_positions.copy_from_slice(prev);
        self.positions.copy_from_slice(curr);
        self.normals = compute_vertex_normals(&self.positions, &self.triangles);
        self.refit();
        Ok(())
    }

    /// Bottom-up O(N) BVH AABB refit.
    pub fn refit(&mut self) {
        for idx in (0..self.nodes.len()).rev() {
            let tri = self.nodes[idx].tri;
            if tri != BVH_NONE {
                let (lo, hi) = tri_swept_bounds(
                    &self.prev_positions,
                    &self.positions,
                    self.triangles[tri as usize],
                );
                self.nodes[idx].lo = lo.to_array();
                self.nodes[idx].hi = hi.to_array();
            } else {
                let left = idx + 1;
                let right = self.nodes[left].escape as usize;
                let lo = Vec3::from(self.nodes[left].lo).min(Vec3::from(self.nodes[right].lo));
                let hi = Vec3::from(self.nodes[left].hi).max(Vec3::from(self.nodes[right].hi));
                self.nodes[idx].lo = lo.to_array();
                self.nodes[idx].hi = hi.to_array();
            }
        }
    }

    pub fn is_empty(&self) -> bool {
        self.triangles.is_empty()
    }

    /// Pack BVH nodes, triangle indices and vertices into a single `vec4f` GPU buffer.
    /// Returns `(data, tri_offset_vec4, vert_offset_vec4)`.
    pub(crate) fn pack_gpu(&self) -> (Vec<[f32; 4]>, u32, u32) {
        let node_v4 = self.nodes.len() * 2;
        let tri_v4 = self.triangles.len();
        let vert_v4 = self.positions.len() * 3;
        let mut out = Vec::with_capacity((node_v4 + tri_v4 + vert_v4).max(1));
        for n in &self.nodes {
            out.push([n.lo[0], n.lo[1], n.lo[2], f32::from_bits(n.escape)]);
            out.push([n.hi[0], n.hi[1], n.hi[2], f32::from_bits(n.tri)]);
        }
        let tri_off = out.len() as u32;
        for (&[a, b, c], &f) in self.triangles.iter().zip(&self.tri_flags) {
            out.push([
                f32::from_bits(a),
                f32::from_bits(b),
                f32::from_bits(c),
                f32::from_bits(f),
            ]);
        }
        let vert_off = out.len() as u32;
        for i in 0..self.positions.len() {
            let p0 = self.prev_positions[i];
            let p1 = self.positions[i];
            let n = self.normals[i];
            out.push([p0[0], p0[1], p0[2], 0.0]);
            out.push([p1[0], p1[1], p1[2], 0.0]);
            out.push([n[0], n[1], n[2], 0.0]);
        }
        if out.is_empty() {
            out.push([0.0; 4]);
        }
        (out, tri_off, vert_off)
    }
}

/// Complete collider set for a simulation step or settle call.
#[derive(Clone, Debug, Default)]
pub struct Colliders {
    pub spheres: Vec<SphereCollider>,
    pub capsules: Vec<CapsuleCollider>,
    pub mesh: Option<MeshCollider>,
}

impl Colliders {
    pub fn validate(&self) -> Result<(), Error> {
        for s in &self.spheres {
            s.validate()?;
        }
        for c in &self.capsules {
            c.validate()?;
        }
        if let Some(m) = &self.mesh
            && (!m.max_penetration_depth.is_finite() || m.max_penetration_depth < 0.0)
        {
            return Err(Error::Invalid("invalid mesh max_penetration_depth"));
        }
        Ok(())
    }

    pub fn is_empty(&self) -> bool {
        self.spheres.is_empty()
            && self.capsules.is_empty()
            && self.mesh.as_ref().is_none_or(MeshCollider::is_empty)
    }
}

/// Area-weighted smooth vertex normals for reliable inside/outside sign tests on edges/vertices.
/// Accumulates across coincident (quantized 1e-6 m) vertices so UV-seam / split-normal
/// duplicates receive the true symmetric outward pseudo-normal.
pub fn compute_vertex_normals(positions: &[[f32; 3]], triangles: &[[u32; 3]]) -> Vec<[f32; 3]> {
    use std::collections::HashMap;
    let mut acc = vec![Vec3::ZERO; positions.len()];
    for &[i0, i1, i2] in triangles {
        let a = Vec3::from(positions[i0 as usize]);
        let b = Vec3::from(positions[i1 as usize]);
        let c = Vec3::from(positions[i2 as usize]);
        let n = (b - a).cross(c - a);
        acc[i0 as usize] += n;
        acc[i1 as usize] += n;
        acc[i2 as usize] += n;
    }
    let key = |p: [f32; 3]| {
        [
            (p[0] * 1e6).round() as i64,
            (p[1] * 1e6).round() as i64,
            (p[2] * 1e6).round() as i64,
        ]
    };
    let mut welded: HashMap<[i64; 3], Vec3> = HashMap::with_capacity(positions.len());
    for (&p, &n) in positions.iter().zip(&acc) {
        *welded.entry(key(p)).or_insert(Vec3::ZERO) += n;
    }
    positions
        .iter()
        .map(|&p| welded[&key(p)].normalize_or_zero().to_array())
        .collect()
}

fn tri_swept_bounds(prev: &[[f32; 3]], curr: &[[f32; 3]], [i0, i1, i2]: [u32; 3]) -> (Vec3, Vec3) {
    let a0 = Vec3::from(prev[i0 as usize]);
    let b0 = Vec3::from(prev[i1 as usize]);
    let c0 = Vec3::from(prev[i2 as usize]);
    let a1 = Vec3::from(curr[i0 as usize]);
    let b1 = Vec3::from(curr[i1 as usize]);
    let c1 = Vec3::from(curr[i2 as usize]);
    (
        a0.min(b0).min(c0).min(a1).min(b1).min(c1),
        a0.max(b0).max(c0).max(a1).max(b1).max(c1),
    )
}

/// Build a deterministic stackless binary BVH using longest-axis median splits.
/// Produces exactly `2 * N - 1` nodes for `N >= 1` triangles (0 nodes if empty).
fn build_bvh(prev: &[[f32; 3]], curr: &[[f32; 3]], triangles: &[[u32; 3]]) -> Vec<BvhNode> {
    let n = triangles.len();
    if n == 0 {
        return Vec::new();
    }
    let mut bounds = Vec::with_capacity(n);
    let mut centroids = Vec::with_capacity(n);
    for &t in triangles {
        let (lo, hi) = tri_swept_bounds(prev, curr, t);
        bounds.push((lo, hi));
        centroids.push((lo + hi) * 0.5);
    }
    let mut order: Vec<u32> = (0..n as u32).collect();
    let mut nodes = Vec::with_capacity(2 * n - 1);

    fn emit(
        slice: &mut [u32],
        bounds: &[(Vec3, Vec3)],
        centroids: &[Vec3],
        nodes: &mut Vec<BvhNode>,
        escape: u32,
    ) {
        let idx = nodes.len();
        if slice.len() == 1 {
            let tri = slice[0];
            let (lo, hi) = bounds[tri as usize];
            nodes.push(BvhNode {
                lo: lo.to_array(),
                escape,
                hi: hi.to_array(),
                tri,
            });
            return;
        }
        let mut lo = Vec3::splat(f32::INFINITY);
        let mut hi = Vec3::splat(f32::NEG_INFINITY);
        let mut clo = Vec3::splat(f32::INFINITY);
        let mut chi = Vec3::splat(f32::NEG_INFINITY);
        for &t in slice.iter() {
            let (bl, bh) = bounds[t as usize];
            lo = lo.min(bl);
            hi = hi.max(bh);
            let c = centroids[t as usize];
            clo = clo.min(c);
            chi = chi.max(c);
        }
        let ext = chi - clo;
        let axis = if ext.x >= ext.y && ext.x >= ext.z {
            0
        } else if ext.y >= ext.z {
            1
        } else {
            2
        };
        let mid = slice.len() / 2;
        slice.select_nth_unstable_by(mid, |&a, &b| {
            centroids[a as usize][axis]
                .total_cmp(&centroids[b as usize][axis])
                .then_with(|| a.cmp(&b))
        });
        nodes.push(BvhNode {
            lo: lo.to_array(),
            escape,
            hi: hi.to_array(),
            tri: BVH_NONE,
        });
        let (left, right) = slice.split_at_mut(mid);
        // A full binary tree of `left.len()` leaves always occupies `2 * left.len() - 1` nodes.
        let right_idx = (idx + 1 + 2 * left.len() - 1) as u32;
        emit(left, bounds, centroids, nodes, right_idx);
        debug_assert_eq!(nodes.len(), right_idx as usize);
        emit(right, bounds, centroids, nodes, escape);
    }

    emit(&mut order, &bounds, &centroids, &mut nodes, BVH_NONE);
    nodes
}

/// Closest point on triangle `(a, b, c)` to `p` (Ericson Voronoi-region test).
/// Returns `(closest_point, bary_w, bary_u, bary_v)` with `closest = w*a + u*b + v*c`.
#[inline]
pub fn closest_point_triangle(p: Vec3, a: Vec3, b: Vec3, c: Vec3) -> (Vec3, f32, f32, f32) {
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
        let v = d1 / (d1 - d3).max(1e-20);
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
        let w = d2 / (d2 - d6).max(1e-20);
        return (a + ac * w, 1.0 - w, 0.0, w);
    }
    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        let w = (d4 - d3) / ((d4 - d3) + (d5 - d6)).max(1e-20);
        return (b + (c - b) * w, 0.0, 1.0 - w, w);
    }
    let denom = 1.0 / (va + vb + vc).max(1e-30);
    let u = vb * denom;
    let v = vc * denom;
    let w = 1.0 - u - v;
    (a + ab * u + ac * v, w, u, v)
}

/// Contact hit returned by [`query_contact`]. `gap < 0` means penetration of `-gap`.
#[derive(Clone, Copy, Debug)]
pub struct ContactHit {
    pub gap: f32,
    pub normal: Vec3,
    pub velocity: Vec3,
}

impl Default for ContactHit {
    fn default() -> Self {
        Self {
            gap: 1e6,
            normal: Vec3::ZERO,
            velocity: Vec3::ZERO,
        }
    }
}

#[inline]
pub(crate) fn safe_unit(v: Vec3, fallback: Vec3) -> Vec3 {
    let d2 = v.length_squared();
    if d2 > 1e-18 {
        v * d2.sqrt().recip()
    } else {
        fallback
    }
}

/// Query the deepest (most negative `gap`) contact for a particle moving from
/// `prev_p` (at frame fraction `t0`) to `p` (at frame fraction `t1`), with
/// effective clearance `clearance = strand_radius + margin`.
pub fn query_contact(
    colliders: &Colliders,
    prev_p: Vec3,
    p: Vec3,
    clearance: f32,
    t0: f32,
    t1: f32,
    inv_frame_dt: f32,
) -> ContactHit {
    let mut best = ContactHit::default();

    for s in &colliders.spheres {
        let c0 = Vec3::from(s.prev_center);
        let c1 = Vec3::from(s.center);
        let c = c0.lerp(c1, t1);
        let d = p - c;
        let dist = d.length();
        let gap = dist - (s.radius + clearance);
        if gap < best.gap {
            best = ContactHit {
                gap,
                normal: safe_unit(d, Vec3::Z),
                velocity: (c1 - c0) * inv_frame_dt,
            };
        }
    }

    for cap in &colliders.capsules {
        let a0 = Vec3::from(cap.prev_a);
        let b0 = Vec3::from(cap.prev_b);
        let a1 = Vec3::from(cap.a);
        let b1 = Vec3::from(cap.b);
        let a = a0.lerp(a1, t1);
        let b = b0.lerp(b1, t1);
        let ab = b - a;
        let u = ((p - a).dot(ab) / ab.length_squared().max(1e-20)).clamp(0.0, 1.0);
        let q = a + ab * u;
        let d = p - q;
        let gap = d.length() - (cap.radius + clearance);
        if gap < best.gap {
            let va = (a1 - a0) * inv_frame_dt;
            let vb = (b1 - b0) * inv_frame_dt;
            best = ContactHit {
                gap,
                normal: safe_unit(d, Vec3::Z),
                velocity: va.lerp(vb, u),
            };
        }
    }

    if let Some(mesh) = &colliders.mesh
        && !mesh.nodes.is_empty()
    {
        let search = clearance.max(mesh.max_penetration_depth);
        let sweep_pad = clearance + 1e-4;
        let s_lo = p.min(prev_p) - Vec3::splat(sweep_pad);
        let s_hi = p.max(prev_p) + Vec3::splat(sweep_pad);
        let mut best_mesh_dist2 = search * search;
        let mut mesh_hit: Option<ContactHit> = None;
        let mut swept_hit: Option<ContactHit> = None;

        #[inline]
        fn node_dist2(node: &BvhNode, p: Vec3) -> f32 {
            let dx = (node.lo[0] - p.x).max(0.0).max(p.x - node.hi[0]);
            let dy = (node.lo[1] - p.y).max(0.0).max(p.y - node.hi[1]);
            let dz = (node.lo[2] - p.z).max(0.0).max(p.z - node.hi[2]);
            dx * dx + dy * dy + dz * dz
        }
        #[inline]
        fn node_in_box(node: &BvhNode, lo: Vec3, hi: Vec3) -> bool {
            node.lo[0] <= hi.x
                && node.lo[1] <= hi.y
                && node.lo[2] <= hi.z
                && node.hi[0] >= lo.x
                && node.hi[1] >= lo.y
                && node.hi[2] >= lo.z
        }

        // Closer-child-first traversal shrinks `best_mesh_dist2` immediately on dense meshes.
        // Median-split BVH depth is <= ceil(log2(u32::MAX)) = 32; 64 slots never overflow.
        let mut stack = [0u32; 64];
        let mut sp = 1usize;
        let p_moved = prev_p != p;
        let sweep_r2 = sweep_pad * sweep_pad;
        while sp > 0 {
            sp -= 1;
            let idx = stack[sp] as usize;
            let node = &mesh.nodes[idx];
            let near_p = node_dist2(node, p) < best_mesh_dist2;
            let in_sweep = node_in_box(node, s_lo, s_hi);
            if !near_p && !in_sweep {
                continue;
            }
            if node.tri == BVH_NONE {
                let left = idx + 1;
                let right = mesh.nodes[left].escape as usize;
                let dl = node_dist2(&mesh.nodes[left], p);
                let dr = node_dist2(&mesh.nodes[right], p);
                let vl = dl < best_mesh_dist2 || (in_sweep && node_in_box(&mesh.nodes[left], s_lo, s_hi));
                let vr = dr < best_mesh_dist2 || (in_sweep && node_in_box(&mesh.nodes[right], s_lo, s_hi));
                if vl && vr {
                    if dl <= dr {
                        if sp + 2 <= stack.len() {
                            stack[sp] = right as u32;
                            stack[sp + 1] = left as u32;
                            sp += 2;
                        }
                    } else if sp + 2 <= stack.len() {
                        stack[sp] = left as u32;
                        stack[sp + 1] = right as u32;
                        sp += 2;
                    }
                } else if vl && sp < stack.len() {
                    stack[sp] = left as u32;
                    sp += 1;
                } else if vr && sp < stack.len() {
                    stack[sp] = right as u32;
                    sp += 1;
                }
                continue;
            }
            let ti = node.tri as usize;

            let [i0, i1, i2] = mesh.triangles[ti];
            let flags = mesh.tri_flags[ti];
            let double_sided = (flags & TRI_DOUBLE_SIDED) != 0;

            let pa0 = Vec3::from(mesh.prev_positions[i0 as usize]);
            let pb0 = Vec3::from(mesh.prev_positions[i1 as usize]);
            let pc0 = Vec3::from(mesh.prev_positions[i2 as usize]);
            let pa1 = Vec3::from(mesh.positions[i0 as usize]);
            let pb1 = Vec3::from(mesh.positions[i1 as usize]);
            let pc1 = Vec3::from(mesh.positions[i2 as usize]);
            let tri_static = pa0 == pa1 && pb0 == pb1 && pc0 == pc1;

            let (a, b, c) = if tri_static {
                (pa1, pb1, pc1)
            } else {
                (pa0.lerp(pa1, t1), pb0.lerp(pb1, t1), pc0.lerp(pc1, t1))
            };
            let raw_n = (b - a).cross(c - a);
            let raw_n2 = raw_n.length_squared();
            if raw_n2 < 1e-24 {
                continue;
            }
            let fn_cur = raw_n * raw_n2.sqrt().recip();

            // Swept plane-crossing check against the moving triangle (prevents tunneling through
            // thin cloth and fast-moving shoulders/limbs).
            let mut d0_cached = 0.0f32;
            let need_sweep = in_sweep && (p_moved || !tri_static);
            if need_sweep || double_sided {
                let (a_prev, b_prev, c_prev, fn_prev) = if tri_static {
                    (a, b, c, fn_cur)
                } else {
                    let ap = pa0.lerp(pa1, t0);
                    let bp = pb0.lerp(pb1, t0);
                    let cp = pc0.lerp(pc1, t0);
                    (ap, bp, cp, safe_unit((bp - ap).cross(cp - ap), fn_cur))
                };
                let d0 = (prev_p - a_prev).dot(fn_prev);
                d0_cached = d0;
                if need_sweep {
                    let d1 = (p - a).dot(fn_cur);
                    let crossed = if double_sided {
                        (d0 > 0.0 && d1 < 0.0) || (d0 < 0.0 && d1 > 0.0)
                    } else {
                        d0 >= -1e-5 && d1 < 0.0
                    };
                    if crossed {
                        let denom = d0 - d1;
                        if denom.abs() > 1e-12 {
                            let frac = (d0 / denom).clamp(0.0, 1.0);
                            let pm = prev_p.lerp(p, frac);
                            let (am, bm, cm) = if tri_static {
                                (a, b, c)
                            } else {
                                (a_prev.lerp(a, frac), b_prev.lerp(b, frac), c_prev.lerp(c, frac))
                            };
                            let (qm, bw, bu, bv) = closest_point_triangle(pm, am, bm, cm);
                            if pm.distance_squared(qm) <= sweep_r2 {
                                let side = if double_sided && d0 < 0.0 { -1.0 } else { 1.0 };
                                let interior = bw > 1e-4 && bu > 1e-4 && bv > 1e-4;
                                let n = if double_sided || interior {
                                    fn_cur * side
                                } else {
                                    let vn = Vec3::from(mesh.normals[i0 as usize]) * bw
                                        + Vec3::from(mesh.normals[i1 as usize]) * bu
                                        + Vec3::from(mesh.normals[i2 as usize]) * bv;
                                    safe_unit(vn, fn_cur)
                                };
                                let q_cur = a * bw + b * bu + c * bv;
                                let gap = (p - q_cur).dot(n) - clearance;
                                let vel = if tri_static {
                                    Vec3::ZERO
                                } else {
                                    ((pa1 - pa0) * bw + (pb1 - pb0) * bu + (pc1 - pc0) * bv)
                                        * inv_frame_dt
                                };
                                if swept_hit.is_none_or(|h| gap < h.gap) {
                                    swept_hit = Some(ContactHit {
                                        gap,
                                        normal: n,
                                        velocity: vel,
                                    });
                                }
                            }
                        }
                    }
                }
            }

            if !near_p {
                continue;
            }

            // Closest-point proximity / signed-distance check.
            let (q, bw, bu, bv) = closest_point_triangle(p, a, b, c);
            let diff = p - q;
            let dist2 = diff.length_squared();
            if dist2 < best_mesh_dist2 {
                let dist = dist2.sqrt();
                let vel = if tri_static {
                    Vec3::ZERO
                } else {
                    ((pa1 - pa0) * bw + (pb1 - pb0) * bu + (pc1 - pc0) * bv) * inv_frame_dt
                };
                if double_sided {
                    if dist < clearance {
                        let side = if d0_cached < 0.0 { -1.0 } else { 1.0 };
                        let n = if dist > 1e-7 {
                            let s = if diff.dot(fn_cur) * side >= 0.0 {
                                1.0
                            } else {
                                -1.0
                            };
                            diff * (s / dist)
                        } else {
                            fn_cur * side
                        };
                        let signed = if diff.dot(fn_cur) * side >= 0.0 {
                            dist
                        } else {
                            -dist
                        };
                        best_mesh_dist2 = dist2;
                        mesh_hit = Some(ContactHit {
                            gap: signed - clearance,
                            normal: n,
                            velocity: vel,
                        });
                    }
                } else {
                    // Use face normal inside the triangle, smooth vertex pseudo-normal on edges/verts.
                    let interior = bw > 1e-4 && bu > 1e-4 && bv > 1e-4;
                    let ref_n = if interior {
                        fn_cur
                    } else {
                        let vn = Vec3::from(mesh.normals[i0 as usize]) * bw
                            + Vec3::from(mesh.normals[i1 as usize]) * bu
                            + Vec3::from(mesh.normals[i2 as usize]) * bv;
                        safe_unit(vn, fn_cur)
                    };
                    let inside = diff.dot(ref_n) < 0.0;
                    if !inside || dist <= mesh.max_penetration_depth {
                        let signed = if inside { -dist } else { dist };
                        let n = if dist > 1e-7 {
                            if inside { -diff / dist } else { diff / dist }
                        } else {
                            ref_n
                        };
                        best_mesh_dist2 = dist2;
                        mesh_hit = Some(ContactHit {
                            gap: signed - clearance,
                            normal: n,
                            velocity: vel,
                        });
                    }
                }
            }
        }

        if let Some(h) = swept_hit
            && h.gap < best.gap
        {
            best = h;
        }
        if let Some(h) = mesh_hit
            && h.gap < best.gap
        {
            best = h;
        }
    }

    best
}


/// Closest points between two 3D line segments `(p0, p1)` and `(q0, q1)` (Ericson §5.1.9).
/// Returns `(s, t, cp, cq)` with `s, t in [0, 1]`, `cp = p0 + s*(p1-p0)`, `cq = q0 + t*(q1-q0)`.
#[inline]
pub fn closest_points_segments(p0: Vec3, p1: Vec3, q0: Vec3, q1: Vec3) -> (f32, f32, Vec3, Vec3) {
    let d1 = p1 - p0;
    let d2 = q1 - q0;
    let r = p0 - q0;
    let a = d1.dot(d1);
    let e = d2.dot(d2);
    let f = d2.dot(r);
    let eps = 1e-18;

    let (mut s, mut t);
    if a <= eps && e <= eps {
        return (0.0, 0.0, p0, q0);
    }
    if a <= eps {
        s = 0.0;
        t = (f / e).clamp(0.0, 1.0);
    } else {
        let c = d1.dot(r);
        if e <= eps {
            t = 0.0;
            s = (-c / a).clamp(0.0, 1.0);
        } else {
            let b = d1.dot(d2);
            let denom = a * e - b * b;
            if denom > 1e-18 * a * e {
                s = ((b * f - c * e) / denom).clamp(0.0, 1.0);
            } else {
                s = 0.0;
            }
            t = (b * s + f) / e;
            if t < 0.0 {
                t = 0.0;
                s = (-c / a).clamp(0.0, 1.0);
            } else if t > 1.0 {
                t = 1.0;
                s = ((b - c) / a).clamp(0.0, 1.0);
            }
        }
    }
    (s, t, p0 + d1 * s, q0 + d2 * t)
}

/// Contact hit returned by [`query_segment_contact`] for a rod edge `(a, b)`.
/// `gap < 0` means penetration of `-gap` at parameter `s in [0, 1]` along `(a, b)`.
#[derive(Clone, Copy, Debug)]
pub struct SegmentContactHit {
    pub gap: f32,
    pub s: f32,
    pub normal: Vec3,
    pub velocity: Vec3,
}

impl Default for SegmentContactHit {
    fn default() -> Self {
        Self {
            gap: 1e6,
            s: 0.5,
            normal: Vec3::ZERO,
            velocity: Vec3::ZERO,
        }
    }
}

/// Möller-Trumbore segment `(a, b)` vs triangle `(v0, v1, v2)` intersection.
/// Returns `Some(s)` with `s in [0, 1]` when the segment pierces the triangle.
#[inline]
fn segment_intersects_triangle(a: Vec3, b: Vec3, v0: Vec3, v1: Vec3, v2: Vec3) -> Option<f32> {
    let dir = b - a;
    let e1 = v1 - v0;
    let e2 = v2 - v0;
    let pvec = dir.cross(e2);
    let det = e1.dot(pvec);
    if det.abs() < 1e-16 {
        return None;
    }
    let inv_det = 1.0 / det;
    let tvec = a - v0;
    let u = tvec.dot(pvec) * inv_det;
    if !(-1e-5..=1.0 + 1e-5).contains(&u) {
        return None;
    }
    let qvec = tvec.cross(e1);
    let v = dir.dot(qvec) * inv_det;
    if v < -1e-5 || u + v > 1.0 + 1e-5 {
        return None;
    }
    let s = e2.dot(qvec) * inv_det;
    if (0.0..=1.0).contains(&s) {
        Some(s)
    } else {
        None
    }
}

/// Query the deepest (most negative `gap`) continuous segment-vs-collider contact
/// for a rod edge moving from `(prev_a, prev_b)` (at `t0`) to `(a, b)` (at `t1`),
/// with endpoint clearances `clear_a = r_a + margin` and `clear_b = r_b + margin`.
///
/// Tests spheres, capsules, and BVH triangle faces & edges (including sharp-edge
/// cutting where both endpoints lie outside the mesh while the segment interior
/// slices across a mesh edge, plus swept edge-edge crossings).
#[allow(clippy::too_many_arguments)]
pub fn query_segment_contact(
    colliders: &Colliders,
    prev_a: Vec3,
    prev_b: Vec3,
    a: Vec3,
    b: Vec3,
    clear_a: f32,
    clear_b: f32,
    t0: f32,
    t1: f32,
    inv_frame_dt: f32,
) -> SegmentContactHit {
    let mut best = SegmentContactHit::default();
    let ab = b - a;
    let ab_len2 = ab.length_squared().max(1e-20);

    for sp in &colliders.spheres {
        let c0 = Vec3::from(sp.prev_center);
        let c1 = Vec3::from(sp.center);
        let c = c0.lerp(c1, t1);
        let s = ((c - a).dot(ab) / ab_len2).clamp(0.0, 1.0);
        let cp = a + ab * s;
        let clear = clear_a + (clear_b - clear_a) * s;
        let d = cp - c;
        let gap = d.length() - (sp.radius + clear);
        if gap < best.gap {
            best = SegmentContactHit {
                gap,
                s,
                normal: safe_unit(d, Vec3::Z),
                velocity: (c1 - c0) * inv_frame_dt,
            };
        }
    }

    for cap in &colliders.capsules {
        let ca0 = Vec3::from(cap.prev_a);
        let cb0 = Vec3::from(cap.prev_b);
        let ca1 = Vec3::from(cap.a);
        let cb1 = Vec3::from(cap.b);
        let ca = ca0.lerp(ca1, t1);
        let cb = cb0.lerp(cb1, t1);
        let (s, t, cp, cq) = closest_points_segments(a, b, ca, cb);
        let clear = clear_a + (clear_b - clear_a) * s;
        let d = cp - cq;
        let gap = d.length() - (cap.radius + clear);
        if gap < best.gap {
            let va = (ca1 - ca0) * inv_frame_dt;
            let vb = (cb1 - cb0) * inv_frame_dt;
            best = SegmentContactHit {
                gap,
                s,
                normal: safe_unit(d, Vec3::Z),
                velocity: va.lerp(vb, t),
            };
        }
    }

    if let Some(mesh) = &colliders.mesh
        && !mesh.nodes.is_empty()
    {
        let max_clear = clear_a.max(clear_b);
        let search = max_clear.max(mesh.max_penetration_depth);
        let search2 = search * search;
        let pad = max_clear + 1e-4;
        let q_lo = a.min(b).min(prev_a).min(prev_b) - Vec3::splat(pad);
        let q_hi = a.max(b).max(prev_a).max(prev_b) + Vec3::splat(pad);
        let seg_moved = prev_a != a || prev_b != b;
        let max_seg_disp = prev_a.distance(a).max(prev_b.distance(b));

        // Track closest proximity edge-edge hit (dist < clear), swept edge-edge crossing,
        // and deepest interior sharp-edge cut when the segment pierces a triangle.
        let mut pierced = false;
        let mut pierce_min = 1.0f32;
        let mut pierce_max = 0.0f32;
        let mut best_prox: Option<SegmentContactHit> = None;
        let mut best_swept: Option<SegmentContactHit> = None;
        let mut best_cut_dist2 = search * search;
        let mut best_cut: Option<SegmentContactHit> = None;
        let mut best_face_s = 0.5f32;
        let mut best_face_n = Vec3::Z;
        let mut best_face_v = Vec3::ZERO;

        let mut idx = 0u32;
        while idx != BVH_NONE {
            let node = &mesh.nodes[idx as usize];
            if node.lo[0] > q_hi.x
                || node.lo[1] > q_hi.y
                || node.lo[2] > q_hi.z
                || node.hi[0] < q_lo.x
                || node.hi[1] < q_lo.y
                || node.hi[2] < q_lo.z
            {
                idx = node.escape;
                continue;
            }
            if node.tri == BVH_NONE {
                idx += 1;
                continue;
            }
            let ti = node.tri as usize;
            idx = node.escape;

            let [i0, i1, i2] = mesh.triangles[ti];
            let double_sided = (mesh.tri_flags[ti] & TRI_DOUBLE_SIDED) != 0;

            let pa0 = Vec3::from(mesh.prev_positions[i0 as usize]);
            let pb0 = Vec3::from(mesh.prev_positions[i1 as usize]);
            let pc0 = Vec3::from(mesh.prev_positions[i2 as usize]);
            let pa1 = Vec3::from(mesh.positions[i0 as usize]);
            let pb1 = Vec3::from(mesh.positions[i1 as usize]);
            let pc1 = Vec3::from(mesh.positions[i2 as usize]);

            let tri_static = pa0 == pa1 && pb0 == pb1 && pc0 == pc1;
            let (v0, v1, v2) = if tri_static {
                (pa1, pb1, pc1)
            } else {
                (pa0.lerp(pa1, t1), pb0.lerp(pb1, t1), pc0.lerp(pc1, t1))
            };
            let raw_n = (v1 - v0).cross(v2 - v0);
            let raw_n2 = raw_n.length_squared();
            if raw_n2 < 1e-24 {
                continue;
            }
            let fn_cur = raw_n * raw_n2.sqrt().recip();

            let (v0_p, v1_p, v2_p) = if tri_static {
                (v0, v1, v2)
            } else {
                (pa0.lerp(pa1, t0), pb0.lerp(pb1, t0), pc0.lerp(pc1, t0))
            };

            if let Some(sh) = segment_intersects_triangle(a, b, v0, v1, v2) {
                pierced = true;
                pierce_min = pierce_min.min(sh);
                pierce_max = pierce_max.max(sh);
                best_face_s = sh;
                best_face_n = fn_cur;
                best_face_v = if tri_static {
                    Vec3::ZERO
                } else {
                    ((pa1 - pa0) + (pb1 - pb0) + (pc1 - pc0)) * (inv_frame_dt / 3.0)
                };
            }

            let n0 = Vec3::from(mesh.normals[i0 as usize]);
            let n1 = Vec3::from(mesh.normals[i1 as usize]);
            let n2 = Vec3::from(mesh.normals[i2 as usize]);
            let any_motion = seg_moved || !tri_static;
            let sweep_lim = if tri_static {
                (max_seg_disp + pad).min(search)
            } else {
                search
            };
            let sweep_lim2 = sweep_lim * sweep_lim;

            let edges = [
                (v0, v1, v0_p, v1_p, pa0, pa1, pb0, pb1, n0, n1),
                (v1, v2, v1_p, v2_p, pb0, pb1, pc0, pc1, n1, n2),
                (v2, v0, v2_p, v0_p, pc0, pc1, pa0, pa1, n2, n0),
            ];
            for (e0, e1, e0_p, e1_p, ea0, ea1, eb0, eb1, ne0, ne1) in edges {
                let (s, t, cp, cq) = closest_points_segments(a, b, e0, e1);
                let diff = cp - cq;
                let dist2 = diff.length_squared();
                if dist2 >= search2 {
                    continue;
                }
                let clear = clear_a + (clear_b - clear_a) * s;
                let in_prox = dist2 < clear * clear;
                let interior_s = s > 1e-3 && s < 1.0 - 1e-3;
                let can_sweep = interior_s && any_motion && dist2 <= sweep_lim2;
                let can_cut = interior_s
                    && dist2 < best_cut_dist2
                    && (double_sided || diff.dot(fn_cur) < 0.0);
                if !in_prox && !can_sweep && !can_cut {
                    continue;
                }
                let dist = dist2.sqrt();
                let en = safe_unit(ne0.lerp(ne1, t), fn_cur);
                let vel = if tri_static {
                    Vec3::ZERO
                } else {
                    ((ea1 - ea0) * (1.0 - t) + (eb1 - eb0) * t) * inv_frame_dt
                };

                let prev_diff = if any_motion {
                    prev_a.lerp(prev_b, s) - e0_p.lerp(e1_p, t)
                } else {
                    diff
                };

                // 1. Direct capsule-vs-edge proximity (within clearance).
                if dist < clear {
                    let (signed, n) = if double_sided {
                        let ref_dir = safe_unit(prev_diff, en);
                        let same = diff.dot(ref_dir) >= 0.0;
                        let nrm = if dist > 1e-7 {
                            if same { diff / dist } else { -diff / dist }
                        } else {
                            ref_dir
                        };
                        (if same { dist } else { -dist }, nrm)
                    } else {
                        let inside = diff.dot(en) < 0.0 && diff.dot(fn_cur) < 0.0;
                        let nrm = if dist > 1e-7 {
                            if inside { -diff / dist } else { diff / dist }
                        } else {
                            en
                        };
                        (if inside { -dist } else { dist }, nrm)
                    };
                    let gap = signed - clear;
                    if best_prox.is_none_or(|h| gap < h.gap) {
                        best_prox = Some(SegmentContactHit {
                            gap,
                            s,
                            normal: n,
                            velocity: vel,
                        });
                    }
                }

                // 2. Swept edge-edge crossing (segment interior sweeps past a sharp mesh edge).
                if s > 1e-3 && s < 1.0 - 1e-3 {
                    let d_prev_en = prev_diff.dot(en);
                    let d_curr_en = diff.dot(en);
                    let crossed = if double_sided {
                        (d_prev_en > 1e-6 && d_curr_en < 0.0)
                            || (d_prev_en < -1e-6 && d_curr_en > 0.0)
                    } else {
                        d_prev_en >= -1e-5 && d_curr_en < 0.0 && diff.dot(fn_cur) < 0.0
                    };
                    if crossed {
                        let denom = d_prev_en - d_curr_en;
                        if denom.abs() > 1e-12 {
                            let frac = (d_prev_en / denom).clamp(0.0, 1.0);
                            let mid_diff = prev_diff.lerp(diff, frac);
                            if mid_diff.length_squared() <= (clear + 1e-4) * (clear + 1e-4) {
                                let side = if double_sided && d_prev_en < 0.0 {
                                    -1.0
                                } else {
                                    1.0
                                };
                                let n = if dist > 1e-7 && (-diff).dot(en * side) > 0.0 {
                                    -diff / dist
                                } else {
                                    en * side
                                };
                                let gap = -dist - clear;
                                if best_swept.is_none_or(|h| gap < h.gap) {
                                    best_swept = Some(SegmentContactHit {
                                        gap,
                                        s,
                                        normal: n,
                                        velocity: vel,
                                    });
                                }
                            }
                        }
                    }

                    // 3. Candidate sharp-edge cut (accepted below only when the segment
                    // actually pierces a triangle of the mesh, preventing false positives
                    // for segments lying completely outside a convex face).
                    if dist2 < best_cut_dist2
                        && dist <= mesh.max_penetration_depth
                        && (double_sided || (diff.dot(en) < 0.0 && diff.dot(fn_cur) < 0.0))
                    {
                        let n = if dist > 1e-7 { -diff / dist } else { en };
                        best_cut_dist2 = dist2;
                        best_cut = Some(SegmentContactHit {
                            gap: -dist - clear,
                            s,
                            normal: n,
                            velocity: vel,
                        });
                    }
                }
            }
        }

        if let Some(h) = best_prox
            && h.gap < best.gap
        {
            best = h;
        }
        if let Some(h) = best_swept
            && h.gap < best.gap
        {
            best = h;
        }
        if pierced {
            if let Some(h) = best_cut
                && h.s >= pierce_min - 0.05
                && h.s <= pierce_max + 0.05
            {
                if h.gap < best.gap {
                    best = h;
                }
            } else if pierce_max > pierce_min + 1e-5 {
                // Segment enters and exits the mesh without a nearer edge inside
                // [pierce_min, pierce_max]; query the midpoint signed distance.
                let sm = 0.5 * (pierce_min + pierce_max);
                let pm = a.lerp(b, sm);
                let prev_pm = prev_a.lerp(prev_b, sm);
                let clear = clear_a + (clear_b - clear_a) * sm;
                let mh = query_contact(colliders, prev_pm, pm, clear, t0, t1, inv_frame_dt);
                if mh.gap < best.gap {
                    best = SegmentContactHit {
                        gap: mh.gap,
                        s: sm,
                        normal: mh.normal,
                        velocity: mh.velocity,
                    };
                }
            } else if best.gap >= 0.0 {
                // Single-triangle pierce (e.g. one endpoint inside or grazing).
                let clear = clear_a + (clear_b - clear_a) * best_face_s;
                let gap = -clear;
                if gap < best.gap {
                    best = SegmentContactHit {
                        gap,
                        s: best_face_s,
                        normal: best_face_n,
                        velocity: best_face_v,
                    };
                }
            }
        }
    }

    best
}
/// Apply static + kinetic Coulomb friction in position space against a moving surface.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn apply_coulomb(
    p: Vec3,
    prev_p: Vec3,
    surf_vel: Vec3,
    normal: Vec3,
    penetration: f32,
    h: f32,
    mu_s: f32,
    mu_k: f32,
) -> Vec3 {
    let disp = p - prev_p - surf_vel * h;
    let rel_t = disp - normal * disp.dot(normal);
    let len = rel_t.length();
    if len <= 1e-12 {
        return p;
    }
    if len <= mu_s * penetration {
        p - rel_t
    } else {
        let slide = (mu_k * penetration / len).min(1.0);
        p - rel_t * slide
    }
}

#[derive(Clone, Copy)]
struct MeshClosestHit {
    q: Vec3,
    normal: Vec3,
    signed: f32,
}

#[inline]
fn bvh_node_dist2(node: &BvhNode, p: Vec3) -> f32 {
    let dx = (node.lo[0] - p.x).max(0.0).max(p.x - node.hi[0]);
    let dy = (node.lo[1] - p.y).max(0.0).max(p.y - node.hi[1]);
    let dz = (node.lo[2] - p.z).max(0.0).max(p.z - node.hi[2]);
    dx * dx + dy * dy + dz * dz
}

/// Closest point, outward smooth normal and signed distance to the current mesh
/// within `max_search` metres, accelerated by the mesh's stackless BVH.
fn query_mesh_closest(mesh: &MeshCollider, p: Vec3, max_search: f32) -> Option<MeshClosestHit> {
    if mesh.nodes.is_empty()
        || mesh.triangles.is_empty()
        || !p.is_finite()
        || !max_search.is_finite()
        || max_search < 0.0
    {
        return None;
    }
    let mut best_dist2 = max_search * max_search;
    // (triangle, closest point, w, u, v, face normal)
    let mut best: Option<(u32, Vec3, f32, f32, f32, Vec3)> = None;
    let mut stack = [0u32; 64];
    if mesh.nodes.is_empty() {
        return None;
    }
    stack[0] = 0;
    let mut sp = 1usize;
    while sp > 0 {
        sp -= 1;
        let idx = stack[sp] as usize;
        let Some(node) = mesh.nodes.get(idx) else {
            continue;
        };
        if bvh_node_dist2(node, p) > best_dist2 {
            continue;
        }
        if node.tri == BVH_NONE {
            let left = idx + 1;
            let Some(left_node) = mesh.nodes.get(left) else {
                continue;
            };
            let right = left_node.escape as usize;
            let dl = mesh
                .nodes
                .get(left)
                .map_or(f32::INFINITY, |n| bvh_node_dist2(n, p));
            let dr = mesh
                .nodes
                .get(right)
                .map_or(f32::INFINITY, |n| bvh_node_dist2(n, p));
            let vl = dl <= best_dist2;
            let vr = dr <= best_dist2;
            if vl && vr {
                if sp + 2 <= stack.len() {
                    if dl <= dr {
                        stack[sp] = right as u32;
                        stack[sp + 1] = left as u32;
                    } else {
                        stack[sp] = left as u32;
                        stack[sp + 1] = right as u32;
                    }
                    sp += 2;
                }
            } else if vl && sp < stack.len() {
                stack[sp] = left as u32;
                sp += 1;
            } else if vr && sp < stack.len() {
                stack[sp] = right as u32;
                sp += 1;
            }
            continue;
        }
        let ti = node.tri as usize;
        let Some(&[i0, i1, i2]) = mesh.triangles.get(ti) else {
            continue;
        };
        let (Some(&pa), Some(&pb), Some(&pc)) = (
            mesh.positions.get(i0 as usize),
            mesh.positions.get(i1 as usize),
            mesh.positions.get(i2 as usize),
        ) else {
            continue;
        };
        let a = Vec3::from(pa);
        let b = Vec3::from(pb);
        let c = Vec3::from(pc);
        let raw_n = (b - a).cross(c - a);
        let n2 = raw_n.length_squared();
        if n2 < 1e-24 {
            continue;
        }
        let face_n = raw_n * n2.sqrt().recip();
        let (q, w, u, v) = closest_point_triangle(p, a, b, c);
        let dist2 = (p - q).length_squared();
        let take = match best {
            None => dist2 <= best_dist2,
            Some((bt, _, _, _, _, _)) => {
                dist2 < best_dist2 || (dist2 == best_dist2 && (ti as u32) < bt)
            }
        };
        if take {
            best_dist2 = dist2;
            best = Some((ti as u32, q, w, u, v, face_n));
        }
    }
    let (ti, q, w, u, v, face_n) = best?;
    let [i0, i1, i2] = mesh.triangles[ti as usize];
    let fallback = face_n;
    let n0 = mesh
        .normals
        .get(i0 as usize)
        .map_or(fallback, |&n| Vec3::from(n));
    let n1 = mesh
        .normals
        .get(i1 as usize)
        .map_or(fallback, |&n| Vec3::from(n));
    let n2 = mesh
        .normals
        .get(i2 as usize)
        .map_or(fallback, |&n| Vec3::from(n));
    let mut smooth = n0 * w + n1 * u + n2 * v;
    let sl2 = smooth.length_squared();
    if sl2 > 1e-12 {
        smooth *= sl2.sqrt().recip();
        if smooth.dot(face_n) < 0.0 {
            smooth = -smooth;
        }
    } else {
        smooth = face_n;
    }
    let diff = p - q;
    let dist = diff.length();
    let signed = if diff.dot(face_n) < 0.0 { -dist } else { dist };
    Some(MeshClosestHit {
        q,
        normal: smooth,
        signed,
    })
}

#[inline]
fn lift_point_outside_mesh(
    mesh: &MeshCollider,
    point: &mut [f32; 3],
    radius: f32,
    clearance: f32,
    max_depth: f32,
) -> bool {
    let p = Vec3::from(*point);
    let need = (radius + clearance).max(0.0);
    let search = max_depth + need;
    let Some(hit) = query_mesh_closest(mesh, p, search) else {
        return false;
    };
    if hit.signed < need && hit.signed > -max_depth {
        let target = hit.q + hit.normal * need;
        if target.is_finite() && target.distance_squared(p) > 1e-24 {
            *point = target.to_array();
            return true;
        }
    }
    false
}

#[allow(clippy::too_many_arguments)]
fn clamp_strand(
    points: &mut [[f32; 3]],
    radii: &[f32],
    base_index: usize,
    mesh: &MeshCollider,
    clearance: f32,
    max_depth: f32,
    keep_roots: bool,
    preserve_length: bool,
) -> usize {
    let n = points.len();
    if n == 0 {
        return 0;
    }
    let first = usize::from(keep_roots && n > 1);
    let radius_at = |j: usize| -> f32 {
        radii
            .get(base_index + j)
            .copied()
            .filter(|r| r.is_finite() && *r >= 0.0)
            .unwrap_or(35e-6)
    };

    let (orig_len, orig_dir) = if preserve_length {
        let mut lens = Vec::with_capacity(n.saturating_sub(1));
        let mut dirs = Vec::with_capacity(n.saturating_sub(1));
        for j in 1..n {
            let d = Vec3::from(points[j]) - Vec3::from(points[j - 1]);
            let len = d.length();
            lens.push(if len.is_finite() { len } else { 0.0 });
            dirs.push(safe_unit(d, Vec3::Y));
        }
        (lens, dirs)
    } else {
        (Vec::new(), Vec::new())
    };
    let mut lifted_flags = if preserve_length {
        vec![false; n]
    } else {
        Vec::new()
    };
    let mut lifted = 0usize;

    for j in first..n {
        if lift_point_outside_mesh(mesh, &mut points[j], radius_at(j), clearance, max_depth) {
            if preserve_length {
                if !lifted_flags[j] {
                    lifted_flags[j] = true;
                    lifted += 1;
                }
            } else {
                lifted += 1;
            }
        }
    }

    if preserve_length {
        // Restore segment lengths root->tip along the clamped strand directions,
        // falling back to the preceding direction (then the original direction) if
        // clamping collapsed consecutive points.
        let mut prev_dir = Vec3::ZERO;
        let mut have_prev = false;
        let mut prev_clamped = Vec3::from(points[0]);
        for j in 1..n {
            let cur_clamped = Vec3::from(points[j]);
            let raw = cur_clamped - prev_clamped;
            prev_clamped = cur_clamped;
            let prev = Vec3::from(points[j - 1]);
            let len = raw.length();
            let mut dir = if len > 1e-9 {
                raw * len.recip()
            } else if have_prev {
                prev_dir
            } else {
                orig_dir[j - 1]
            };
            if !dir.is_finite() || dir.length_squared() < 1e-18 {
                dir = orig_dir[j - 1];
            }
            if !dir.is_finite() || dir.length_squared() < 1e-18 {
                dir = Vec3::Y;
            }
            prev_dir = dir;
            have_prev = true;
            let target_len = orig_len[j - 1];
            if target_len.is_finite() && target_len >= 0.0 {
                points[j] = (prev + dir * target_len).to_array();
            }
        }
        // A light second pass ensures length restoration never re-sinks a point.
        for j in first..n {
            if lift_point_outside_mesh(mesh, &mut points[j], radius_at(j), clearance, max_depth)
                && !lifted_flags[j]
            {
                lifted_flags[j] = true;
                lifted += 1;
            }
        }
    }
    lifted
}

/// Clamp every strand point cleanly outside a closed triangle mesh using its BVH.
///
/// A point is lifted to `radius + clearance` along the smooth outward vertex-interpolated
/// normal when its signed distance is below that clearance and above `-max_depth`
/// (the depth guard avoids snapping points from deep inside a thin head/ear).
/// When `keep_roots` is true, point `j == 0` of every strand is never moved so
/// anchored roots stay on the follicle. When `preserve_length` is true, original
/// segment lengths are restored root->tip after lifting, followed by a light second
/// clamp pass. Returns the number of distinct points lifted. Runs in parallel over
/// strands via rayon when there are 16 or more strands.
#[allow(clippy::too_many_arguments)]
pub fn clamp_strands_outside_mesh(
    offsets: &[u32],
    positions: &mut [[f32; 3]],
    radii: &[f32],
    mesh: &MeshCollider,
    clearance: f32,
    max_depth: f32,
    keep_roots: bool,
    preserve_length: bool,
) -> usize {
    if offsets.len() < 2 || positions.is_empty() || mesh.nodes.is_empty() {
        return 0;
    }
    if !clearance.is_finite() || !max_depth.is_finite() || clearance < 0.0 || max_depth < 0.0 {
        return 0;
    }
    let total = positions.len();
    if offsets[0] != 0 || offsets.iter().any(|&o| o as usize > total) {
        return 0;
    }
    if offsets.windows(2).any(|w| w[1] < w[0]) {
        return 0;
    }
    if *offsets.last().unwrap_or(&0) as usize != total {
        return 0;
    }
    let strand_count = offsets.len() - 1;
    let mut slices: Vec<&mut [[f32; 3]]> = Vec::with_capacity(strand_count);
    let mut rest = &mut positions[..];
    let mut consumed = 0usize;
    for s in 0..strand_count {
        let start = offsets[s] as usize;
        let end = offsets[s + 1] as usize;
        let (_, tail) = rest.split_at_mut(start - consumed);
        let (chunk, tail2) = tail.split_at_mut(end - start);
        slices.push(chunk);
        rest = tail2;
        consumed = end;
    }
    if strand_count >= 16 {
        slices
            .par_iter_mut()
            .enumerate()
            .map(|(s, strand)| {
                clamp_strand(
                    strand,
                    radii,
                    offsets[s] as usize,
                    mesh,
                    clearance,
                    max_depth,
                    keep_roots,
                    preserve_length,
                )
            })
            .sum()
    } else {
        slices
            .iter_mut()
            .enumerate()
            .map(|(s, strand)| {
                clamp_strand(
                    strand,
                    radii,
                    offsets[s] as usize,
                    mesh,
                    clearance,
                    max_depth,
                    keep_roots,
                    preserve_length,
                )
            })
            .sum()
    }
}