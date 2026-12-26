//! Time-interpolated binary BVH for animated triangle mesh colliders.
//!
//! Stores frame-start (`boxes0`) and frame-end (`boxes1`) AABBs over a fixed
//! topology. At substep fraction `alpha in [0, 1]`, the bounding box of every
//! node is `(1 - alpha) * boxes0[i] + alpha * boxes1[i]`, which is exact and
//! conservative for linearly interpolated vertices without frame-swept bloat.

use glam::Vec3A;
use std::collections::HashMap;

const LEAF_SIZE: usize = 16;

#[derive(Clone, Copy, Debug)]
pub(crate) struct Aabb {
    pub min: Vec3A,
    pub max: Vec3A,
}

impl Aabb {
    #[inline]
    pub fn empty() -> Self {
        Self {
            min: Vec3A::splat(f32::INFINITY),
            max: Vec3A::splat(f32::NEG_INFINITY),
        }
    }

    #[inline]
    pub fn from_tri(a: Vec3A, b: Vec3A, c: Vec3A) -> Self {
        Self {
            min: a.min(b).min(c),
            max: a.max(b).max(c),
        }
    }

    #[inline]
    pub fn union(self, other: Self) -> Self {
        Self {
            min: self.min.min(other.min),
            max: self.max.max(other.max),
        }
    }

    #[inline]
    pub fn lerp(a: Self, b: Self, t: f32) -> Self {
        let s = 1.0 - t;
        Self {
            min: a.min * s + b.min * t,
            max: a.max * s + b.max * t,
        }
    }

    #[inline]
    pub fn dist_sq(self, p: Vec3A) -> f32 {
        let q = p.clamp(self.min, self.max);
        (p - q).length_squared()
    }
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct BvhNode {
    /// If `count == 0`, internal node: left child is `index + 1`, right child is `first`.
    /// If `count > 0`, leaf node: `order[first .. first + count]`.
    pub first: u32,
    pub count: u32,
    /// Bitwise OR of face group masks in this subtree.
    pub group_mask: u32,
}

/// Per-collider topology metadata and time-interpolated BVH.
#[derive(Clone, Debug)]
pub(crate) struct ColliderBvh {
    /// Local triangle indices `[0..tri_count)` in BVH leaf order.
    pub order: Vec<u32>,
    /// Triangle vertex indices reordered into BVH leaf order for cache-linear refit.
    ordered_tris: Vec<[u32; 3]>,
    /// Global triangle vertex indices (copied into a flat slice for locality).
    pub tris: Vec<[u32; 3]>,
    /// Per-local-triangle group bitmask.
    pub groups: Vec<u32>,
    /// Per-local-triangle border bits:
    /// bits 0..3 = edges (0,1), (1,2), (2,0) are boundary edges (count == 1).
    /// bits 3..6 = vertices 0, 1, 2 touch any boundary edge.
    pub border: Vec<u8>,
    /// Per-local-triangle adjacent triangle index across edges (0,1), (1,2), (2,0), or `u32::MAX`.
    pub adj: Vec<[u32; 3]>,
    /// True when every edge is shared by at least 2 triangles (no open boundary).
    pub closed: bool,
    pub nodes: Vec<BvhNode>,
    pub boxes0: Vec<Aabb>,
    pub boxes1: Vec<Aabb>,
    pub built: bool,
    pub first_vertex: usize,
    pub vertex_count: usize,
    /// Maximum vertex displacement (metres) between frame start and frame end.
    pub max_disp: f32,
}

impl ColliderBvh {
    pub fn new(
        first_vertex: usize,
        vertex_count: usize,
        tris: &[[u32; 3]],
        default_group: u32,
        face_groups: Option<&[u32]>,
    ) -> Self {
        let n = tris.len();
        let groups: Vec<u32> = match face_groups {
            Some(fg) => fg.to_vec(),
            None => vec![default_group; n],
        };

        // Compute edge adjacency & border flags (deterministic).
        let mut edge_map: HashMap<(u32, u32), (u32, u8, u32)> = HashMap::with_capacity(n * 2);
        let mut adj = vec![[u32::MAX; 3]; n];
        for (ti, tri) in tris.iter().enumerate() {
            let edges = [(tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])];
            for (ei, &(u, v)) in edges.iter().enumerate() {
                let key = if u < v { (u, v) } else { (v, u) };
                edge_map
                    .entry(key)
                    .and_modify(|entry| {
                        if entry.2 == 1 {
                            adj[ti][ei] = entry.0;
                            adj[entry.0 as usize][entry.1 as usize] = ti as u32;
                        }
                        entry.2 += 1;
                    })
                    .or_insert((ti as u32, ei as u8, 1));
            }
        }

        let mut border = vec![0u8; n];
        let mut border_vert = vec![false; vertex_count];
        let mut closed = n > 0;
        for (ti, tri) in tris.iter().enumerate() {
            let edges = [(tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])];
            for (ei, &(u, v)) in edges.iter().enumerate() {
                let key = if u < v { (u, v) } else { (v, u) };
                if edge_map.get(&key).is_some_and(|e| e.2 == 1) {
                    border[ti] |= 1 << ei;
                    closed = false;
                    border_vert[u as usize - first_vertex] = true;
                    border_vert[v as usize - first_vertex] = true;
                }
            }
        }
        for (ti, tri) in tris.iter().enumerate() {
            for (vi, &v) in tri.iter().enumerate() {
                if border_vert[v as usize - first_vertex] {
                    border[ti] |= 1 << (3 + vi);
                }
            }
        }

        Self {
            order: (0..n as u32).collect(),
            ordered_tris: Vec::new(),
            tris: tris.to_vec(),
            groups,
            border,
            adj,
            closed,
            nodes: Vec::new(),
            boxes0: Vec::new(),
            boxes1: Vec::new(),
            built: false,
            first_vertex,
            vertex_count,
            max_disp: 0.0,
        }
    }

    /// Build BVH topology from `verts` (first frame) and initialize both `boxes0` and `boxes1`.
    pub fn build(&mut self, verts: &[[f32; 3]]) {
        let n = self.tris.len();
        self.nodes.clear();
        self.boxes0.clear();
        self.boxes1.clear();
        self.max_disp = 0.0;
        if n == 0 {
            self.built = true;
            return;
        }
        let mut centroids = Vec::with_capacity(n);
        let mut tri_boxes = Vec::with_capacity(n);
        for tri in &self.tris {
            let a = Vec3A::from_array(verts[tri[0] as usize]);
            let b = Vec3A::from_array(verts[tri[1] as usize]);
            let c = Vec3A::from_array(verts[tri[2] as usize]);
            tri_boxes.push(Aabb::from_tri(a, b, c));
            centroids.push((a + b + c) * (1.0 / 3.0));
        }
        for (i, slot) in self.order.iter_mut().enumerate() {
            *slot = i as u32;
        }
        let cap = (n / (LEAF_SIZE / 2)).max(1) * 2 + 4;
        self.nodes.reserve(cap);
        self.boxes1.reserve(cap);
        build_rec(
            &mut self.order,
            &centroids,
            &tri_boxes,
            &self.groups,
            0,
            n,
            &mut self.nodes,
            &mut self.boxes1,
        );
        self.ordered_tris.clear();
        self.ordered_tris.extend(self.order.iter().map(|&ti| self.tris[ti as usize]));
        self.boxes0.clone_from(&self.boxes1);
        self.built = true;
    }

    /// Advance frame: previous `boxes1` becomes `boxes0`, and `boxes1` is refitted
    /// in a single bottom-up pass against `verts1`. When `static_frame` is true,
    /// `boxes0` is set equal to `boxes1` (zero motion, used on first frame / settle).
    pub fn update_frame(&mut self, verts0: &[[f32; 3]], verts1: &[[f32; 3]], static_frame: bool) {
        if !self.built {
            self.build(verts1);
            return;
        }
        if self.nodes.is_empty() {
            self.max_disp = 0.0;
            return;
        }
        if static_frame {
            self.refit_into(verts1);
            self.boxes0.copy_from_slice(&self.boxes1);
            self.max_disp = 0.0;
            return;
        }
        std::mem::swap(&mut self.boxes0, &mut self.boxes1);
        self.refit_into(verts1);
        // Track max vertex displacement for fast-collider safety.
        let mut max_sq = 0.0f32;
        let end = self.first_vertex + self.vertex_count;
        for (a, b) in verts0[self.first_vertex..end]
            .iter()
            .zip(&verts1[self.first_vertex..end])
        {
            let d = Vec3A::from_array(*b) - Vec3A::from_array(*a);
            let sq = d.length_squared();
            if sq > max_sq {
                max_sq = sq;
            }
        }
        self.max_disp = max_sq.sqrt();
    }

    #[inline]
    fn refit_into(&mut self, verts: &[[f32; 3]]) {
        let nodes = &self.nodes;
        let boxes = &mut self.boxes1;
        let otris = &self.ordered_tris;
        for i in (0..nodes.len()).rev() {
            let node = nodes[i];
            if node.count > 0 {
                let start = node.first as usize;
                let end = start + node.count as usize;
                let mut b = Aabb::empty();
                for &tri in &otris[start..end] {
                    let p0 = Vec3A::from_array(verts[tri[0] as usize]);
                    let p1 = Vec3A::from_array(verts[tri[1] as usize]);
                    let p2 = Vec3A::from_array(verts[tri[2] as usize]);
                    b.min = b.min.min(p0).min(p1).min(p2);
                    b.max = b.max.max(p0).max(p1).max(p2);
                }
                boxes[i] = b;
            } else {
                boxes[i] = boxes[i + 1].union(boxes[node.first as usize]);
            }
        }
    }

    /// Interpolated triangle vertices at `alpha in [0, 1]`.
    #[inline]
    pub fn tri_at(
        &self,
        local_tri: u32,
        verts0: &[[f32; 3]],
        verts1: &[[f32; 3]],
        alpha: f32,
    ) -> (Vec3A, Vec3A, Vec3A) {
        let tri = self.tris[local_tri as usize];
        if alpha >= 1.0 {
            return (
                Vec3A::from_array(verts1[tri[0] as usize]),
                Vec3A::from_array(verts1[tri[1] as usize]),
                Vec3A::from_array(verts1[tri[2] as usize]),
            );
        }
        if alpha <= 0.0 {
            return (
                Vec3A::from_array(verts0[tri[0] as usize]),
                Vec3A::from_array(verts0[tri[1] as usize]),
                Vec3A::from_array(verts0[tri[2] as usize]),
            );
        }
        let s = 1.0 - alpha;
        let a = Vec3A::from_array(verts0[tri[0] as usize]) * s
            + Vec3A::from_array(verts1[tri[0] as usize]) * alpha;
        let b = Vec3A::from_array(verts0[tri[1] as usize]) * s
            + Vec3A::from_array(verts1[tri[1] as usize]) * alpha;
        let c = Vec3A::from_array(verts0[tri[2] as usize]) * s
            + Vec3A::from_array(verts1[tri[2] as usize]) * alpha;
        (a, b, c)
    }

    /// Find the closest triangle matching `mask` within `max_dist` of `p` at time `alpha`.
    /// Tie-breaking is strictly by smallest `local_tri` index for 0-bit determinism.
    #[allow(clippy::too_many_arguments)]
    pub fn closest_point(
        &self,
        p: Vec3A,
        max_dist: f32,
        mask: u32,
        alpha: f32,
        verts0: &[[f32; 3]],
        verts1: &[[f32; 3]],
        hint: u32,
    ) -> Option<ClosestHit> {
        if self.nodes.is_empty() || (self.nodes[0].group_mask & mask) == 0 {
            return None;
        }
        let mut best_sq = max_dist * max_dist;
        let mut best: Option<ClosestHit> = None;

        // Warm-start with cached hint triangle to tighten `best_sq` immediately.
        if (hint as usize) < self.tris.len() && (self.groups[hint as usize] & mask) != 0 {
            let (a, b, c) = self.tri_at(hint, verts0, verts1, alpha);
            let (q, bary, feat) = closest_on_triangle(p, a, b, c);
            let d2 = (p - q).length_squared();
            if d2 <= best_sq {
                best_sq = d2;
                best = Some(ClosestHit {
                    tri: hint,
                    point: q,
                    bary,
                    dist_sq: d2,
                    feature: feat,
                });
            }
        }

        let root_d2 = Aabb::lerp(self.boxes0[0], self.boxes1[0], alpha).dist_sq(p);
        if root_d2 > best_sq {
            return best;
        }

        let mut stack = [(0u32, 0.0f32); 64];
        let mut sp = 1usize;
        stack[0] = (0, root_d2);

        while sp > 0 {
            sp -= 1;
            let (idx_u, box_d2) = stack[sp];
            if box_d2 > best_sq {
                continue;
            }
            let idx = idx_u as usize;
            let node = self.nodes[idx];
            if (node.group_mask & mask) == 0 {
                continue;
            }
            if node.count > 0 {
                let start = node.first as usize;
                let end = start + node.count as usize;
                for &ti in &self.order[start..end] {
                    if (self.groups[ti as usize] & mask) == 0 {
                        continue;
                    }
                    let (a, b, c) = self.tri_at(ti, verts0, verts1, alpha);
                    let (q, bary, feat) = closest_on_triangle(p, a, b, c);
                    let d2 = (p - q).length_squared();
                    if d2 < best_sq
                        || (d2 == best_sq && best.is_none_or(|cur| ti < cur.tri))
                    {
                        best_sq = d2;
                        best = Some(ClosestHit {
                            tri: ti,
                            point: q,
                            bary,
                            dist_sq: d2,
                            feature: feat,
                        });
                    }
                }
            } else {
                let left = idx + 1;
                let right = node.first as usize;
                let dl = if (self.nodes[left].group_mask & mask) != 0 {
                    Aabb::lerp(self.boxes0[left], self.boxes1[left], alpha).dist_sq(p)
                } else {
                    f32::INFINITY
                };
                let dr = if (self.nodes[right].group_mask & mask) != 0 {
                    Aabb::lerp(self.boxes0[right], self.boxes1[right], alpha).dist_sq(p)
                } else {
                    f32::INFINITY
                };
                // Push farther child first so closer child is popped next.
                if dl <= dr {
                    if dr <= best_sq && sp < stack.len() {
                        stack[sp] = (right as u32, dr);
                        sp += 1;
                    }
                    if dl <= best_sq && sp < stack.len() {
                        stack[sp] = (left as u32, dl);
                        sp += 1;
                    }
                } else {
                    if dl <= best_sq && sp < stack.len() {
                        stack[sp] = (left as u32, dl);
                        sp += 1;
                    }
                    if dr <= best_sq && sp < stack.len() {
                        stack[sp] = (right as u32, dr);
                        sp += 1;
                    }
                }
            }
        }
        best
    }

    /// Visit all triangles matching `mask` whose AABB (at `alpha`) is within `radius` of `p`.
    /// Results are appended in sorted `local_tri` order when the caller sorts `out`.
    #[allow(clippy::too_many_arguments)]
    pub fn query_sphere(
        &self,
        p: Vec3A,
        radius: f32,
        mask: u32,
        alpha: f32,
        verts0: &[[f32; 3]],
        verts1: &[[f32; 3]],
        out: &mut Vec<ClosestHit>,
    ) {
        out.clear();
        if self.nodes.is_empty() || (self.nodes[0].group_mask & mask) == 0 {
            return;
        }
        let r2 = radius * radius;
        if Aabb::lerp(self.boxes0[0], self.boxes1[0], alpha).dist_sq(p) > r2 {
            return;
        }
        let mut stack = [0u32; 64];
        let mut sp = 1usize;
        stack[0] = 0;
        while sp > 0 {
            sp -= 1;
            let idx = stack[sp] as usize;
            let node = self.nodes[idx];
            if (node.group_mask & mask) == 0 {
                continue;
            }
            if node.count > 0 {
                let start = node.first as usize;
                let end = start + node.count as usize;
                for &ti in &self.order[start..end] {
                    if (self.groups[ti as usize] & mask) == 0 {
                        continue;
                    }
                    let (a, b, c) = self.tri_at(ti, verts0, verts1, alpha);
                    let (q, bary, feat) = closest_on_triangle(p, a, b, c);
                    let d2 = (p - q).length_squared();
                    if d2 <= r2 {
                        out.push(ClosestHit {
                            tri: ti,
                            point: q,
                            bary,
                            dist_sq: d2,
                            feature: feat,
                        });
                    }
                }
            } else {
                let left = idx + 1;
                let right = node.first as usize;
                if (self.nodes[right].group_mask & mask) != 0
                    && Aabb::lerp(self.boxes0[right], self.boxes1[right], alpha).dist_sq(p) <= r2
                    && sp < stack.len()
                {
                    stack[sp] = right as u32;
                    sp += 1;
                }
                if (self.nodes[left].group_mask & mask) != 0
                    && Aabb::lerp(self.boxes0[left], self.boxes1[left], alpha).dist_sq(p) <= r2
                    && sp < stack.len()
                {
                    stack[sp] = left as u32;
                    sp += 1;
                }
            }
        }
        // Sort by triangle index so traversal order never leaks into floating-point sums.
        out.sort_unstable_by_key(|h| h.tri);
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum TriFeature {
    Face,
    Edge(u8),   // 0: (a,b), 1: (b,c), 2: (c,a)
    Vertex(u8), // 0: a, 1: b, 2: c
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct ClosestHit {
    pub tri: u32,
    pub point: Vec3A,
    pub bary: [f32; 3],
    pub dist_sq: f32,
    pub feature: TriFeature,
}

#[allow(clippy::too_many_arguments)]
fn build_rec(
    order: &mut [u32],
    centroids: &[Vec3A],
    tri_boxes: &[Aabb],
    groups: &[u32],
    start: usize,
    end: usize,
    nodes: &mut Vec<BvhNode>,
    boxes: &mut Vec<Aabb>,
) -> usize {
    let mut bounds = Aabb::empty();
    let mut c_min = Vec3A::splat(f32::INFINITY);
    let mut c_max = Vec3A::splat(f32::NEG_INFINITY);
    let mut mask = 0u32;
    for &ti in &order[start..end] {
        let t = ti as usize;
        bounds = bounds.union(tri_boxes[t]);
        let c = centroids[t];
        c_min = c_min.min(c);
        c_max = c_max.max(c);
        mask |= groups[t];
    }
    let idx = nodes.len();
    let count = end - start;
    if count <= LEAF_SIZE {
        nodes.push(BvhNode {
            first: start as u32,
            count: count as u32,
            group_mask: mask,
        });
        boxes.push(bounds);
        return idx;
    }
    let ext = c_max - c_min;
    let axis = if ext.x >= ext.y && ext.x >= ext.z {
        0
    } else if ext.y >= ext.z {
        1
    } else {
        2
    };
    let mid = start + count / 2;
    // Median split on longest centroid axis (deterministic tie-break by tri index).
    // Guarantees tree depth <= ceil(log2(n)) + 1 (always fits in the 64-entry stack).
    order[start..end].select_nth_unstable_by(mid - start, |&a, &b| {
        centroids[a as usize][axis]
            .total_cmp(&centroids[b as usize][axis])
            .then_with(|| a.cmp(&b))
    });
    nodes.push(BvhNode {
        first: 0,
        count: 0,
        group_mask: mask,
    });
    boxes.push(bounds);
    let left = build_rec(order, centroids, tri_boxes, groups, start, mid, nodes, boxes);
    debug_assert_eq!(left, idx + 1);
    let right = build_rec(order, centroids, tri_boxes, groups, mid, end, nodes, boxes);
    nodes[idx].first = right as u32;
    idx
}

/// Ericson's real-time closest point on triangle `(a, b, c)` to `p`.
/// Returns `(closest_point, barycentric, feature)`.
#[inline]
pub(crate) fn closest_on_triangle(
    p: Vec3A,
    a: Vec3A,
    b: Vec3A,
    c: Vec3A,
) -> (Vec3A, [f32; 3], TriFeature) {
    let ab = b - a;
    let ac = c - a;
    let ap = p - a;
    let d1 = ab.dot(ap);
    let d2 = ac.dot(ap);
    if d1 <= 0.0 && d2 <= 0.0 {
        return (a, [1.0, 0.0, 0.0], TriFeature::Vertex(0));
    }

    let bp = p - b;
    let d3 = ab.dot(bp);
    let d4 = ac.dot(bp);
    if d3 >= 0.0 && d4 <= d3 {
        return (b, [0.0, 1.0, 0.0], TriFeature::Vertex(1));
    }

    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        let denom = d1 - d3;
        let v = if denom > 0.0 { d1 / denom } else { 0.0 };
        return (a + ab * v, [1.0 - v, v, 0.0], TriFeature::Edge(0));
    }

    let cp = p - c;
    let d5 = ab.dot(cp);
    let d6 = ac.dot(cp);
    if d6 >= 0.0 && d5 <= d6 {
        return (c, [0.0, 0.0, 1.0], TriFeature::Vertex(2));
    }

    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        let denom = d2 - d6;
        let w = if denom > 0.0 { d2 / denom } else { 0.0 };
        return (a + ac * w, [1.0 - w, 0.0, w], TriFeature::Edge(2));
    }

    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        let denom = (d4 - d3) + (d5 - d6);
        let w = if denom > 0.0 { (d4 - d3) / denom } else { 0.0 };
        return (b + (c - b) * w, [0.0, 1.0 - w, w], TriFeature::Edge(1));
    }

    let sum = va + vb + vc;
    if sum <= 0.0 {
        return (a, [1.0, 0.0, 0.0], TriFeature::Vertex(0));
    }
    let inv = 1.0 / sum;
    let v = vb * inv;
    let w = vc * inv;
    let u = 1.0 - v - w;
    (a + ab * v + ac * w, [u, v, w], TriFeature::Face)
}
