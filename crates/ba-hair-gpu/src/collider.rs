//! Dynamic sphere, capsule and stackless-BVH triangle-mesh colliders.
//! Zero hardcoded collider-count caps. Shared by the CPU reference and GPU solver.

use crate::Error;
use bytemuck::{Pod, Zeroable};
use glam::Vec3;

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
pub fn compute_vertex_normals(positions: &[[f32; 3]], triangles: &[[u32; 3]]) -> Vec<[f32; 3]> {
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
    acc.into_iter()
        .map(|n| n.normalize_or_zero().to_array())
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

        let mut idx = 0u32;
        while idx != BVH_NONE {
            let node = &mesh.nodes[idx as usize];
            let dx = (node.lo[0] - p.x).max(0.0).max(p.x - node.hi[0]);
            let dy = (node.lo[1] - p.y).max(0.0).max(p.y - node.hi[1]);
            let dz = (node.lo[2] - p.z).max(0.0).max(p.z - node.hi[2]);
            let near_p = dx * dx + dy * dy + dz * dz < best_mesh_dist2;
            let in_sweep = node.lo[0] <= s_hi.x
                && node.lo[1] <= s_hi.y
                && node.lo[2] <= s_hi.z
                && node.hi[0] >= s_lo.x
                && node.hi[1] >= s_lo.y
                && node.hi[2] >= s_lo.z;
            if !near_p && !in_sweep {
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
            let flags = mesh.tri_flags[ti];
            let double_sided = (flags & TRI_DOUBLE_SIDED) != 0;

            let pa0 = Vec3::from(mesh.prev_positions[i0 as usize]);
            let pb0 = Vec3::from(mesh.prev_positions[i1 as usize]);
            let pc0 = Vec3::from(mesh.prev_positions[i2 as usize]);
            let pa1 = Vec3::from(mesh.positions[i0 as usize]);
            let pb1 = Vec3::from(mesh.positions[i1 as usize]);
            let pc1 = Vec3::from(mesh.positions[i2 as usize]);

            let a = pa0.lerp(pa1, t1);
            let b = pb0.lerp(pb1, t1);
            let c = pc0.lerp(pc1, t1);
            let raw_n = (b - a).cross(c - a);
            if raw_n.length_squared() < 1e-24 {
                continue;
            }
            let fn_cur = raw_n.normalize();

            // Swept plane-crossing check against the moving triangle (prevents tunneling through
            // thin cloth and fast-moving shoulders/limbs).
            let a_prev = pa0.lerp(pa1, t0);
            let b_prev = pb0.lerp(pb1, t0);
            let c_prev = pc0.lerp(pc1, t0);
            let fn_prev = safe_unit((b_prev - a_prev).cross(c_prev - a_prev), fn_cur);
            let d0 = (prev_p - a_prev).dot(fn_prev);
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
                    let am = a_prev.lerp(a, frac);
                    let bm = b_prev.lerp(b, frac);
                    let cm = c_prev.lerp(c, frac);
                    let (qm, bw, bu, bv) = closest_point_triangle(pm, am, bm, cm);
                    if pm.distance_squared(qm) <= (clearance + 1e-4) * (clearance + 1e-4) {
                        let side = if double_sided && d0 < 0.0 { -1.0 } else { 1.0 };
                        let n = fn_cur * side;
                        let gap = (p - a).dot(n) - clearance;
                        let vel = ((pa1 - pa0) * bw + (pb1 - pb0) * bu + (pc1 - pc0) * bv)
                            * inv_frame_dt;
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

            // Closest-point proximity / signed-distance check.
            let (q, bw, bu, bv) = closest_point_triangle(p, a, b, c);
            let diff = p - q;
            let dist2 = diff.length_squared();
            if dist2 < best_mesh_dist2 {
                let dist = dist2.sqrt();
                let vel =
                    ((pa1 - pa0) * bw + (pb1 - pb0) * bu + (pc1 - pc0) * bv) * inv_frame_dt;
                if double_sided {
                    if dist < clearance {
                        let side = if d0 < 0.0 { -1.0 } else { 1.0 };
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