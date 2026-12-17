//! Dual-tree branch and bound. A lower bound is on *both* subtrees;
//! points and the upper bound always come from the same feature pair.
use super::{Bounds, Node, Point, Surface, Tri, edges, normal, segment};
use glam::DVec4;

#[derive(Clone, Copy)]
struct Best {
    d2: f64,
    a: Point,
    b: Point,
}

impl Best {
    fn consider(&mut self, a: Point, b: Point) {
        let d2 = a.distance_squared(b);
        if d2 < self.d2 {
            *self = Self { d2, a, b };
        }
    }

    // A minimum is a piercing edge, vertex/face, vertex/edge (including
    // endpoints), or an interior common perpendicular of two skew edges.
    // Parallel edges reduce to vertex/edge; collapsed faces to segments.
    fn triangles(&mut self, a: Tri, b: Tri) {
        for (t, face, reverse) in [(a, b, false), (b, a, true)] {
            let n = normal(face);
            let n2 = n.length_squared();
            let inside = |p: Point| {
                edges(face)
                    .iter()
                    .all(|&(u, v)| (v - u).cross(p - u).dot(n) >= 0.)
            };
            for (p, q) in edges(t) {
                let mut update = |x| {
                    if reverse {
                        self.consider(x, p)
                    } else {
                        self.consider(p, x)
                    }
                };
                if n2 > 0. {
                    let d = (p - face[0]).dot(n);
                    let e = (q - face[0]).dot(n);
                    if (d < 0.) != (e < 0.) {
                        let x = p.lerp(q, d / (d - e));
                        if inside(x) {
                            self.consider(x, x);
                            return;
                        }
                    }
                    if inside(p) {
                        update(p - n * (d / n2));
                        continue;
                    }
                }
                for (u, v) in edges(face) {
                    let dir = v - u;
                    let len = dir.length_squared();
                    update(if len == 0. {
                        u
                    } else {
                        u + dir * ((p - u).dot(dir) / len).clamp(0., 1.)
                    });
                }
            }
        }
        for (p, q) in edges(a) {
            let u = q - p;
            for (x, y) in edges(b) {
                let v = y - x;
                let n = u.cross(v);
                let den = n.length_squared();
                if den == 0. {
                    continue;
                }
                let s = (x - p).cross(v).dot(n);
                let t = (x - p).cross(u).dot(n);
                if (0. ..=den).contains(&s) && (0. ..=den).contains(&t) {
                    self.consider(p + u * (s / den), x + v * (t / den));
                }
            }
        }
    }
}

#[derive(Clone, Copy)]
struct Branch<'a> {
    nodes: &'a [Node],
    all: &'a [Tri],
    leaf: &'a [Tri],
    bounds: Bounds,
}

impl<'a> Branch<'a> {
    fn root(s: &'a Surface) -> Self {
        Self {
            nodes: &s.nodes,
            all: &s.tris,
            leaf: &s.tris,
            bounds: s.bounds,
        }
    }

    fn search(self, other: Self, best: &mut Best) {
        if self.nodes.is_empty() && other.nodes.is_empty() {
            for &a in self.leaf {
                let ab = Bounds::of(&a);
                for &b in other.leaf {
                    let bb = Bounds::of(&b);
                    if (ab.0 - bb.1)
                        .max(bb.0 - ab.1)
                        .max(Point::ZERO)
                        .length_squared()
                        < best.d2
                    {
                        best.triangles(a, b);
                        if best.d2 == 0. {
                            return;
                        }
                    }
                }
            }
            return;
        }
        let left = self.leaf.len() >= other.leaf.len();
        let (split, fixed) = if left { (self, other) } else { (other, self) };
        let (node, rest) = split.nodes.split_first().unwrap();
        let delta = |k: usize| {
            let d = (node.lo[k] - fixed.bounds.1[k])
                .max(DVec4::splat(fixed.bounds.0[k]) - node.hi[k])
                .max(DVec4::ZERO);
            d * d
        };
        let mut lower = delta(0) + delta(1) + delta(2);
        loop {
            let i = lower.min_position();
            if lower[i] >= best.d2 {
                return;
            }
            lower[i] = f64::INFINITY;
            let (nodes, leaf) = node.child(rest, split.all, i);
            if leaf.is_empty() {
                continue;
            }
            let bounds = Bounds(
                Point::from_array(node.lo.map(|x| x[i])),
                Point::from_array(node.hi.map(|x| x[i])),
            );
            let child = Self {
                nodes,
                leaf,
                bounds,
                ..split
            };
            if left {
                child.search(fixed, best)
            } else {
                fixed.search(child, best)
            }
        }
    }
}

// The separating axes for two convex polyhedra are their face normals
// and pairwise edge cross products. Projection uses both possible exits
// (interval overlap alone underestimates depth for a contained solid).
fn convex_depth(a: &Surface, b: &Surface) -> Option<f64> {
    if !a.closed || !b.closed || a.tris.len().max(b.tris.len()) > 64 {
        return None;
    }
    let project = |s: &Surface, n: Point| {
        s.tris
            .as_flattened()
            .iter()
            .fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), p| {
                let d = p.dot(n);
                (lo.min(d), hi.max(d))
            })
    };
    let mut depth = f64::INFINITY;
    for (s, t) in [(a, b), (b, a)] {
        for &tri in &s.tris {
            let n = normal(tri).try_normalize()?;
            let (lo, hi) = project(s, n);
            let d = tri[0].dot(n);
            let eps = 64. * f64::EPSILON * (lo.abs() + hi.abs() + hi - lo);
            if d - lo > eps && hi - d > eps {
                return None;
            }
            let (l, h) = project(t, n);
            depth = depth.min(hi - l).min(h - lo);
        }
    }
    for &ta in &a.tris {
        for (p, q) in edges(ta) {
            for &tb in &b.tris {
                for (x, y) in edges(tb) {
                    if let Some(n) = (q - p).cross(y - x).try_normalize() {
                        let (lo, hi) = project(a, n);
                        let (l, h) = project(b, n);
                        depth = depth.min(hi - l).min(h - lo);
                    }
                }
            }
        }
    }
    Some(depth.max(0.))
}

type Indexed<'a> = (&'a [Point], &'a [[usize; 3]]);

// When the surfaces have a positive separation, winding is constant
// over each connected component. One vertex per component is sufficient,
// including when only a tiny disconnected island lies inside the solid.
// Use original indices: a BVH leaf can contain several different shells.
fn contained((points, faces): Indexed<'_>, solid: &Surface) -> Option<f64> {
    if !solid.closed {
        return None;
    }
    let mut parents = vec![usize::MAX; points.len()];
    fn root(parents: &mut [usize], mut i: usize) -> usize {
        if parents[i] == usize::MAX {
            parents[i] = i;
        }
        while parents[i] != i {
            parents[i] = parents[parents[i]];
            i = parents[i];
        }
        i
    }
    for &[a, b, c] in faces {
        let mut r = root(&mut parents, a);
        for i in [b, c] {
            let t = root(&mut parents, i);
            parents[r.max(t)] = r.min(t);
            r = r.min(t);
        }
    }
    parents.into_iter().enumerate().find_map(|(i, parent)| {
        let p = points[i];
        if parent != i || !solid.bounds.overlaps(Bounds(p, p)) {
            return None;
        }
        let depth = -solid.signed_distance(p);
        (depth > 0.).then_some(depth)
    })
}

// The triangle and the edge are already coplanar. Clip the triangle
// to the line, then intersect its interval with [0, length]. Return
// which side(s) of the line contain triangle interior.
fn clip_edge(
    tri: Tri,
    p: Point,
    axis: Point,
    side: Point,
    length: f64,
    eps: f64,
) -> Option<(f64, f64, bool, bool)> {
    let d = tri.map(|x| {
        let t = (x - p).dot(side);
        if t.abs() <= eps { 0. } else { t }
    });
    let t = tri.map(|x| (x - p).dot(axis));
    let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
    for i in 0..3 {
        let j = (i + 1) % 3;
        let x = if d[i] == 0. {
            t[i]
        } else if d[i] * d[j] < 0. {
            t[i] + (t[j] - t[i]) * d[i] / (d[i] - d[j])
        } else {
            continue;
        };
        lo = lo.min(x);
        hi = hi.max(x);
    }
    lo = lo.max(0.);
    hi = hi.min(length);
    let positive = d.iter().any(|&x| x > 0.);
    let negative = d.iter().any(|&x| x < 0.);
    (hi - lo > eps && (positive || negative)).then_some((lo, hi, positive, negative))
}

// A triangle on either side of an internal edge need not straddle
// anything individually. Look at the two incident faces as one fan.
// Boundary edges have no mate and therefore cannot certify a crossing.
fn transverse_edge((points, faces): Indexed<'_>, other: &Surface, eps: f64) -> Option<Point> {
    let mut first = std::collections::HashMap::new();
    for &[a, b, c] in faces {
        for (i, j, k) in [(a, b, c), (b, c, a), (c, a, b)] {
            let edge = (i.min(j), i.max(j));
            let (p, q) = (points[i], points[j]);
            let bounds = Bounds::of(&[p, q]);
            if !bounds.overlaps(other.bounds) {
                continue;
            }
            let Some(l) = first.insert(edge, k) else {
                continue;
            };
            let Some(axis) = (q - p).try_normalize() else {
                continue;
            };
            let (a, b) = (points[k] - p, points[l] - p);
            let Some(side) = axis.cross(a).try_normalize() else {
                continue;
            };
            // Measure angles around the edge from the first incident ray.
            let radial = side.cross(axis);
            let angle = |r: Point| {
                r.dot(side)
                    .atan2(r.dot(radial))
                    .rem_euclid(std::f64::consts::TAU)
            };
            let split = angle(b);
            let length = p.distance(q);
            let mut hit = None;
            // A cut along an edge of *both* sheets needs material on
            // both sides over the same positive-length interval.
            let mut spans = Vec::new();
            Node::visit(
                &other.nodes,
                &other.tris,
                &other.tris,
                &|node| bounds.mask(node),
                &mut |leaf| {
                    for &tri in leaf {
                        if hit.is_some() {
                            return;
                        }
                        let Some(n) = normal(tri).try_normalize() else {
                            continue;
                        };
                        if (p - tri[0]).dot(n).abs() > eps || (q - tri[0]).dot(n).abs() > eps {
                            continue;
                        }
                        // Clip in the other triangle's own plane. A face interior
                        // crosses only if the two incident vertices straddle it.
                        let across = axis.cross(n);
                        let Some((lo, hi, positive, negative)) =
                            clip_edge(tri, p, axis, across, length, eps)
                        else {
                            continue;
                        };
                        let (u, v) = (a.dot(n), b.dot(n));
                        if positive && negative {
                            if u.min(v) < -eps && u.max(v) > eps {
                                hit = Some(p + axis * ((lo + hi) * 0.5));
                                return;
                            }
                            continue;
                        }
                        // Two folds cross iff their rays alternate A-B-A-B.
                        // Coincident rays are contact, not a strict alternation.
                        let ray = if positive { across } else { -across };
                        if (u.abs() <= eps && a.dot(ray) > 0.)
                            || (v.abs() <= eps && b.dot(ray) > 0.)
                        {
                            continue;
                        }
                        let sector = angle(ray) < split;
                        for &(previous, start, end) in &spans {
                            let (left, right) = (lo.max(start), hi.min(end));
                            if previous != sector && right - left > eps {
                                hit = Some(p + axis * ((left + right) * 0.5));
                                return;
                            }
                        }
                        spans.push((sector, lo, hi));
                    }
                },
            );
            if hit.is_some() {
                return hit;
            }
        }
    }
    None
}

impl Surface {
    // Identical shells need not enclose their bounding-box centre (a
    // torus, or separate islands). A face centroid itself is on the
    // boundary, so step off it on both sides to allow reversed winding.
    // Neither the normal nor the offset alone proves shared volume.
    fn common_interior(&self, other: &Self, eps: f64) -> Option<f64> {
        if !self.closed || !other.closed {
            return None;
        }
        let lo = self.bounds.0.max(other.bounds.0);
        let hi = self.bounds.1.min(other.bounds.1);
        if !lo.cmplt(hi).all() {
            return None;
        }
        let probe = |p: Point| {
            if !p.cmpgt(lo).all() || !p.cmplt(hi).all() {
                return None;
            }
            let depth = -self.signed_distance(p);
            if depth <= eps {
                return None;
            }
            let depth = depth.min(-other.signed_distance(p));
            (depth > eps).then_some(depth)
        };
        if let Some(d) = probe((lo + hi) * 0.5) {
            return Some(d);
        }
        for &tri in &self.tris {
            let Some(n) = normal(tri).try_normalize() else {
                continue;
            };
            let [a, b, c] = tri;
            let center = (a + b + c) / 3.;
            let mut step = a.distance(b).min(b.distance(c)).min(c.distance(a)) * 1e-6;
            // Only centroids on a shared boundary need this fallback.
            // Ordinary interior points are tested by inside_witness.
            if !center.cmpge(lo).all()
                || !center.cmple(hi).all()
                || other.nearest_squared(center) > step * step
            {
                continue;
            }
            // Also cover walls thinner than the initial local offset.
            while step > eps {
                if let Some(d) = probe(center - n * step).or_else(|| probe(center + n * step)) {
                    return Some(d);
                }
                step *= 0.125;
            }
        }
        None
    }

    // Test *every* component, even when the closest pair belongs to a
    // different shell. A winding of either sign counts under reflection.
    fn inside_witness(&self, solid: &Self, eps: f64) -> Option<f64> {
        if !solid.closed {
            return None;
        }
        for &[a, b, c] in &self.tris {
            for p in [
                a,
                b,
                c,
                (a + b + c) / 3.,
                (a + b) * 0.5,
                (b + c) * 0.5,
                (c + a) * 0.5,
            ] {
                if p.cmpgt(solid.bounds.0).all() && p.cmplt(solid.bounds.1).all() {
                    let depth = -solid.signed_distance(p);
                    if depth > eps {
                        return Some(depth);
                    }
                }
            }
        }
        None
    }

    fn crossing(&self, other: &Self) -> Option<(Point, Tri, Tri)> {
        for &a in &self.tris {
            let bounds = Bounds::of(&a);
            if !bounds.overlaps(other.bounds) {
                continue;
            }
            let mut hit = None;
            Node::visit(
                &other.nodes,
                &other.tris,
                &other.tris,
                &|node| bounds.mask(node),
                &mut |leaf| {
                    if hit.is_none() {
                        hit = leaf
                            .iter()
                            .find_map(|&b| segment(a, b).map(|(l, h)| ((l + h) * 0.5, a, b)));
                    }
                },
            );
            if hit.is_some() {
                return hit;
            }
        }
        None
    }

    /// Try a separating direction before constructing either index. The
    /// centre line is only a hint for finding candidate triangles. Their
    /// closest pair is globally optimal if the perpendicular planes
    /// through the two witnesses support the complete point sets. Loose
    /// points can only spoil the certificate, never produce witnesses.
    pub(in crate::handlers::spatial) fn support_clearance(
        [a, b]: [Indexed<'_>; 2],
    ) -> Option<(f64, Point, Point, bool)> {
        let center = |g: Indexed<'_>| {
            let Bounds(lo, hi) = Bounds::of(g.0);
            (lo + hi) * 0.5
        };
        let dir = center(b) - center(a);
        if dir == Point::ZERO {
            return None;
        }
        let fan = |(points, faces): Indexed<'_>, axis: Point| {
            let mut index = 0;
            let mut high = f64::NEG_INFINITY;
            for (i, p) in points.iter().enumerate() {
                let dot = p.dot(axis);
                if dot > high {
                    index = i;
                    high = dot;
                }
            }
            faces
                .iter()
                .filter(|f| f.contains(&index))
                .take(12)
                .map(|t| t.map(|i| points[i]))
                .collect::<Vec<_>>()
        };
        let (left, right) = (fan(a, dir), fan(b, -dir));
        let mut best = Best {
            d2: f64::INFINITY,
            a: Point::ZERO,
            b: Point::ZERO,
        };
        for &x in &left {
            for &y in &right {
                best.triangles(x, y);
            }
        }
        if !best.d2.is_finite() || best.d2 == 0. {
            return None;
        }
        let n = best.b - best.a;
        // Project relative to each witness to avoid cancellation far
        // from the scene origin. If either support fails, use the BVH.
        let supports =
            |points: &[Point], p: Point, n: Point| points.iter().all(|&v| (v - p).dot(n) <= 0.);
        (supports(a.0, best.a, n) && supports(b.0, best.b, -n))
            .then(|| (best.d2.sqrt(), best.a, best.b, false))
    }

    fn closest(&self, other: &Self, limit: f64) -> Best {
        let mut best = Best {
            d2: limit,
            a: Point::ZERO,
            b: Point::ZERO,
        };
        Branch::root(self).search(Branch::root(other), &mut best);
        best
    }

    /// Already proved separated by the *unclipped* bounds. No closure,
    /// convexity or containment test may be run on the clipped surface.
    pub(in crate::handlers::spatial) fn separated_gap(&self, other: &Self) -> f64 {
        self.closest(other, f64::INFINITY).d2.sqrt()
    }

    // Lint needs no penetration depth: clip traversal to the expanded
    // sweep radius and discard zero-distance contacts before solid tests.
    pub(in crate::handlers::spatial::lint) fn near_gap(
        &self,
        other: &Self,
        meshes: [Indexed<'_>; 2],
        seam: f64,
        radius: f64,
    ) -> Option<(f64, Point, Point)> {
        let bound = (radius * radius).next_up();
        let best = self.closest(other, bound);
        if best.d2 >= bound || best.d2 <= seam * seam {
            return None;
        }
        if self.bounds.overlaps(other.bounds)
            && (contained(meshes[0], other).is_some() || contained(meshes[1], self).is_some())
        {
            return None;
        }
        Some((best.d2.sqrt(), best.a, best.b))
    }

    /// Signed distance, surface witnesses and intersection (open meshes
    /// can cross without a meaningful signed penetration).
    pub(in crate::handlers::spatial) fn clearance(
        &self,
        other: &Self,
        meshes: [Indexed<'_>; 2],
    ) -> (f64, Point, Point, bool) {
        let best = self.closest(other, f64::INFINITY);
        let eps = 64.
            * f64::EPSILON
            * (self.bounds.1 - self.bounds.0)
                .max_element()
                .max((other.bounds.1 - other.bounds.0).max_element());
        let d = best.d2.sqrt();
        let gap = if d <= eps { 0. } else { d };
        let separate = (gap, best.a, best.b, false);
        if !self.bounds.overlaps(other.bounds) {
            return separate;
        }
        if let Some(depth) = convex_depth(self, other) {
            return if depth > eps {
                (-depth, best.a, best.b, true)
            } else {
                separate
            };
        }
        if gap > 0. {
            return match contained(meshes[0], other).or_else(|| contained(meshes[1], self)) {
                Some(depth) => (-depth, best.a, best.b, true),
                None => separate,
            };
        }
        let crossing = self.crossing(other);
        if let Some((p, a, b)) = crossing {
            for (tri, solid) in [(a, other), (b, self)] {
                if !solid.closed {
                    continue;
                }
                for v in tri {
                    let mut t = 0.5;
                    while t > f64::EPSILON {
                        let depth = -solid.signed_distance(p.lerp(v, t));
                        if depth > eps {
                            return (-depth, p, p, true);
                        }
                        t *= 0.5;
                    }
                }
            }
        }
        if let Some(depth) = self.common_interior(other, eps) {
            return (-depth, best.a, best.b, true);
        }
        if let Some((p, _, _)) = crossing {
            return (0., p, p, true);
        }
        if let Some(depth) = self
            .inside_witness(other, eps)
            .or_else(|| other.inside_witness(self, eps))
        {
            return (-depth, best.a, best.b, true);
        }
        if let Some(p) =
            transverse_edge(meshes[0], other, eps).or_else(|| transverse_edge(meshes[1], self, eps))
        {
            return (0., p, p, true);
        }
        separate
    }
}
