//! The shim reports crossing counts and bounds, not segments or distances.
//! Index the same evaluated triangles lazily for those measurements.
mod clearance;
mod folds;
mod open;
pub(super) use folds::new_crossings;
use glam::{DVec3 as Point, DVec4};

pub(super) type Tri = [Point; 3];

#[derive(Clone, Copy)]
pub(super) struct Bounds(pub Point, pub Point);

impl Bounds {
    pub fn of(points: &[Point]) -> Self {
        points
            .iter()
            .fold(Self(Point::MAX, Point::MIN), |Self(lo, hi), &p| {
                Self(lo.min(p), hi.max(p))
            })
    }

    fn mask(self, node: &Node) -> u32 {
        let axis = |k: usize| {
            node.lo[k].cmple(DVec4::splat(self.1[k])) & node.hi[k].cmpge(DVec4::splat(self.0[k]))
        };
        (axis(0) & axis(1) & axis(2)).bitmask()
    }

    pub fn overlaps(self, other: Self) -> bool {
        self.0.cmple(other.1).all() && self.1.cmpge(other.0).all()
    }
}

// Four consecutive binary grandchildren share one cache-aligned node.
// The lanes are in traversal order. Keep the old median partitions and
// leaf size: both the stride samples and outline sum depend on tri order.
#[derive(Clone, Copy, Default)]
#[repr(align(64))]
struct Node {
    lo: [DVec4; 3],
    hi: [DVec4; 3],
    ranges: [(usize, usize); 4],
}

// Self queries need stable face IDs through partitioning. Keep ordinary
// surfaces packed as before, without an index side table or indirection.
trait Primitive: Send {
    fn bounds(slice: &[Self]) -> Bounds
    where
        Self: Sized;
    fn key(&self, axis: usize) -> f64;
}

impl Primitive for Tri {
    fn bounds(slice: &[Self]) -> Bounds {
        Bounds::of(slice.as_flattened())
    }
    fn key(&self, axis: usize) -> f64 {
        self[0][axis] + self[1][axis] + self[2][axis]
    }
}

fn split<T: Primitive>(tris: &mut [T], bounds: Bounds) -> (&mut [T], &mut [T]) {
    let axis = (bounds.1 - bounds.0).max_position();
    let mid = tris.len() / 2;
    tris.select_nth_unstable_by(mid, |a, b| a.key(axis).total_cmp(&b.key(axis)));
    tris.split_at_mut(mid)
}

impl Node {
    // A balanced median split needs at most ceil(n/4) triangles per child.
    // Allocate each subtree as one contiguous slice so workers never have
    // to synchronize on an arena or fix up pointers after construction.
    fn capacity(n: usize) -> usize {
        if n <= 8 {
            0
        } else {
            1 + 4 * Self::capacity(n.div_ceil(4))
        }
    }

    fn build<T: Primitive>(
        nodes: &mut [Self],
        tris: &mut [T],
        start: usize,
        bounds: Bounds,
        parallel: bool,
    ) {
        let Some((node, rest)) = nodes.split_first_mut() else {
            return;
        };
        if tris.len() <= 8 {
            return;
        }
        let (left, right) = split(tris, bounds);
        let half = rest.len() / 2;
        let (l, r) = rest.split_at_mut(half);
        let (ln, rn) = node.ranges.split_at_mut(2);
        let mid = start + left.len();
        let build = |slice: &mut [T], nodes: &mut [Node], first, ranges: &mut [(usize, usize)]| {
            let bounds = T::bounds(slice);
            if slice.len() <= 8 {
                ranges[0] = (first, slice.len());
                return [bounds, bounds];
            }
            let (a, b) = split(slice, bounds);
            let (an, bn) = nodes.split_at_mut(nodes.len() / 2);
            let ab = T::bounds(a);
            let bb = T::bounds(b);
            ranges[0] = (first, a.len());
            ranges[1] = (first + a.len(), b.len());
            let next = first + a.len();
            // The four subtrees occupy disjoint ranges. Split large
            // jobs once more without changing traversal or peak ties.
            if parallel && a.len() >= 16384 {
                std::thread::scope(|s| {
                    s.spawn(|| Self::build(an, a, first, ab, false));
                    Self::build(bn, b, next, bb, false);
                });
            } else {
                Self::build(an, a, first, ab, false);
                Self::build(bn, b, next, bb, false);
            }
            [ab, bb]
        };
        let parallel = left.len() >= 32768 && parallel;
        let mut lhs = || build(left, l, start, ln);
        let mut rhs = || build(right, r, mid, rn);
        let ([a, b], [c, d]) = if parallel {
            std::thread::scope(|s| {
                let left = s.spawn(lhs);
                let right = rhs();
                (left.join().unwrap(), right)
            })
        } else {
            (lhs(), rhs())
        };
        let bounds = [a, b, c, d];
        node.lo = std::array::from_fn(|k| DVec4::from(bounds.map(|b| b.0[k])));
        node.hi = std::array::from_fn(|k| DVec4::from(bounds.map(|b| b.1[k])));
    }

    fn child<'a, T>(&self, rest: &'a [Self], tris: &'a [T], i: usize) -> (&'a [Self], &'a [T]) {
        let (start, len) = self.ranges[i];
        let width = rest.len() / 4;
        let nodes = if len <= 8 {
            &[][..]
        } else {
            &rest[i * width..(i + 1) * width]
        };
        (nodes, &tris[start..start + len])
    }

    fn visit(
        nodes: &[Self],
        tris: &[Tri],
        leaf: &[Tri],
        test: &impl Fn(&Self) -> u32,
        f: &mut impl FnMut(&[Tri]),
    ) {
        let Some((node, rest)) = nodes.split_first() else {
            return f(leaf);
        };
        let mut mask = test(node);
        while mask != 0 {
            let i = mask.trailing_zeros() as usize;
            mask &= mask - 1;
            let (children, chunk) = node.child(rest, tris, i);
            if !chunk.is_empty() {
                Self::visit(children, tris, chunk, test, f);
            }
        }
    }

    fn nearest(nodes: &[Self], tris: &[Tri], leaf: &[Tri], p: Point, best: &mut f64) {
        let Some((node, rest)) = nodes.split_first() else {
            for &t in leaf {
                *best = best.min(distance_squared(t, p));
            }
            return;
        };
        let delta = |i: usize| {
            let x = DVec4::splat(p[i]);
            let d = x - x.max(node.lo[i]).min(node.hi[i]);
            d * d
        };
        let mut distances = delta(0) + delta(1) + delta(2);
        loop {
            let i = distances.min_position();
            if distances[i] >= *best {
                return;
            }
            let (children, chunk) = node.child(rest, tris, i);
            if !chunk.is_empty() {
                Self::nearest(children, tris, chunk, p, best);
            }
            distances[i] = f64::INFINITY;
        }
    }
}

fn edges([a, b, c]: Tri) -> [(Point, Point); 3] {
    [(a, b), (b, c), (c, a)]
}

fn normal([a, b, c]: Tri) -> Point {
    (b - a).cross(c - a)
}

/// Strict separating-axis test in the common plane. One triangle
/// entirely on or outside any edge excludes positive-area overlap.
fn coplanar_overlap(a: Tri, b: Tri) -> bool {
    let extent = edges(a)
        .into_iter()
        .chain(edges(b))
        .map(|(p, q)| p.distance(q))
        .fold(0., f64::max);
    let tol = 8. * f32::EPSILON as f64 * extent;
    let Some(n) = normal(a).try_normalize() else {
        return false;
    };
    let Some(m) = normal(b).try_normalize() else {
        return false;
    };
    if b.iter().any(|p| (*p - a[0]).dot(n).abs() > tol)
        || a.iter().any(|p| (*p - b[0]).dot(m).abs() > tol)
    {
        return false;
    }
    let overlaps = |t: Tri, other: Tri, normal: Point| {
        edges(t).iter().all(|&(p, q)| {
            let inward = normal.cross(q - p);
            let margin = tol * inward.length();
            other.iter().any(|r| (*r - p).dot(inward) > margin)
        })
    };
    overlaps(a, b, n) && overlaps(b, a, m)
}

pub(in crate::handlers::spatial) fn distance_squared(t: Tri, p: Point) -> f64 {
    if t.contains(&p) {
        return 0.;
    }
    let n = normal(t);
    if n.length_squared() > 0.
        && edges(t)
            .iter()
            .all(|&(a, b)| n.dot((b - a).cross(p - a)) >= 0.)
    {
        return n.dot(p - t[0]).powi(2) / n.length_squared();
    }
    edges(t)
        .into_iter()
        .map(|(a, b)| {
            let d = b - a;
            if d == Point::ZERO {
                return p.distance_squared(a);
            }
            let u = ((p - a).dot(d) / d.length_squared()).clamp(0., 1.);
            p.distance_squared(a + d * u)
        })
        .fold(f64::INFINITY, f64::min)
}

// Slice each triangle by the other's plane, then overlap the two intervals
// along the line common to both planes. Strict straddling excludes touch.
fn segment(a: Tri, b: Tri) -> Option<(Point, Point)> {
    // Most leaf candidates do not straddle both planes. Reject them
    // before normalizing the intersection line or interpolating its ends.
    let signed = |t: Tri, origin: Point, n: Point| {
        let d = t.map(|p| (p - origin).dot(n));
        (d.iter().any(|&x| x < 0.) && d.iter().any(|&x| x > 0.)).then_some(d)
    };
    let nb = normal(b);
    let da = signed(a, b[0], nb)?;
    let na = normal(a);
    let db = signed(b, a[0], na)?;
    let dir = na.cross(nb).try_normalize()?;
    let slice = |t: Tri, d: [f64; 3]| {
        let mut pts = [Point::ZERO; 2];
        let mut count = 0;
        for i in 0..3 {
            let j = (i + 1) % 3;
            if (d[i] < 0.) != (d[j] < 0.) {
                pts[count] = t[i].lerp(t[j], d[i] / (d[i] - d[j]));
                count += 1;
            }
        }
        if pts[0].dot(dir) > pts[1].dot(dir) {
            pts.swap(0, 1);
        }
        pts
    };
    let [a0, a1] = slice(a, da);
    let [b0, b1] = slice(b, db);
    let lo = if a0.dot(dir) > b0.dot(dir) { a0 } else { b0 };
    let hi = if a1.dot(dir) < b1.dot(dir) { a1 } else { b1 };
    if (hi - lo).dot(dir) <= 0. {
        return None;
    }
    Some((lo, hi))
}

#[derive(Default)]
pub(super) struct Scratch {
    depths: Vec<f64>,
    forward: Vec<f64>,
    reverse: Vec<f64>,
    open: open::Crossings,
}

pub(in crate::handlers::spatial) struct Surface {
    bounds: Bounds,
    nodes: Vec<Node>,
    tris: Vec<Tri>,
    pub(super) closed: bool,
}

/// Bucket by the smaller vertex first. The other endpoint only needs
/// sorting within one vertex's fan (usually a handful of neighbours).
/// Keep the packed sort for small meshes and very sparse point clouds.
pub(super) fn closed(points: usize, faces: &[[usize; 3]]) -> bool {
    let edges = || {
        faces
            .iter()
            .flat_map(|&[a, b, c]| [(a, b), (b, c), (c, a)].map(|(u, v)| (u.min(v), u.max(v))))
    };
    if faces.len() < 4096 || points > 3 * faces.len() {
        let mut keys: Vec<_> = edges()
            .map(|(u, v)| ((u as u64) << 32) | v as u64)
            .collect();
        keys.sort_unstable();
        return keys.chunk_by(|a, b| a == b).all(|group| group.len() == 2);
    }
    let mut ends = vec![0usize; points + 1];
    for (u, _) in edges() {
        ends[u] += 1;
    }
    let mut total = 0;
    for end in &mut ends {
        if !end.is_multiple_of(2) {
            return false;
        }
        total += *end;
        *end = total;
    }
    let mut neighbours = vec![0u32; total];
    for (u, v) in edges() {
        ends[u] -= 1;
        neighbours[ends[u]] = v as u32;
    }
    ends.windows(2).all(|w| {
        let fan = &mut neighbours[w[0]..w[1]];
        fan.sort_unstable();
        fan.chunk_by(|a, b| a == b).all(|group| group.len() == 2)
    })
}

impl Surface {
    // Supporting planes for fitted parts. Skip an entire subtree if its
    // furthest AABB corner cannot advance the plane.
    pub(super) fn support(&self, dir: Point) -> f64 {
        let best = std::cell::Cell::new(f64::NEG_INFINITY);
        Node::visit(
            &self.nodes,
            &self.tris,
            &self.tris,
            &|node| {
                let extent = |i: usize| {
                    let corner = if dir[i] > 0. { node.hi[i] } else { node.lo[i] };
                    corner * dir[i]
                };
                (extent(0) + extent(1) + extent(2))
                    .cmpgt(DVec4::splat(best.get()))
                    .bitmask()
            },
            &mut |leaf| {
                for p in leaf.as_flattened() {
                    best.set(best.get().max(dir.dot(*p)));
                }
            },
        );
        best.get()
    }

    pub fn new(points: &[Point], faces: &[[usize; 3]]) -> Self {
        Self::build(points, faces, true)
    }

    pub(in crate::handlers::spatial) fn build(
        points: &[Point],
        faces: &[[usize; 3]],
        classify: bool,
    ) -> Self {
        let mut tris: Vec<_> = faces.iter().map(|face| face.map(|i| points[i])).collect();
        let closed = || classify && closed(points.len(), faces);
        let mut nodes = vec![Node::default(); Node::capacity(tris.len())];
        let mut build = || {
            let bounds = Bounds::of(tris.as_flattened());
            Node::build(
                &mut nodes,
                &mut tris,
                0,
                bounds,
                rayon::current_thread_index().is_none(),
            );
            bounds
        };
        let (bounds, closed) =
            if classify && faces.len() >= 32768 && rayon::current_thread_index().is_none() {
                std::thread::scope(|s| {
                    let check = s.spawn(closed);
                    (build(), check.join().unwrap())
                })
            } else {
                (build(), closed())
            };
        Self {
            bounds,
            nodes,
            closed,
            tris,
        }
    }

    // Signed exits minus entries: an inward shell subtracts a cavity rather
    // than filling it. Discard ambiguous rays instead of merging nearby hits
    // (which would lose real intersections through very thin walls).
    fn winding(&self, p: Point, dir: Point) -> Option<i64> {
        let intersects = |node: &Node| {
            let entry = |k: usize| (node.lo[k] - p[k]) / dir[k];
            let exit = |k: usize| (node.hi[k] - p[k]) / dir[k];
            let lo = entry(0).max(entry(1).max(entry(2))).max(DVec4::ZERO);
            let hi = exit(0).min(exit(1).min(exit(2)));
            lo.cmple(hi).bitmask()
        };
        let mut winding = 0;
        let mut grazed = false;
        Node::visit(
            &self.nodes,
            &self.tris,
            &self.tris,
            &intersects,
            &mut |leaf| {
                for chunk in leaf.chunks(4) {
                    // Transpose just the active leaf. Padding is a degenerate
                    // triangle, so it can never contribute a crossing.
                    let mut batch = [[Point::ZERO; 3]; 4];
                    batch[..chunk.len()].copy_from_slice(chunk);
                    let col = |j: usize, k: usize| DVec4::from(batch.map(|t| t[j][k]));
                    let [x, y, z] = std::array::from_fn(|k| col(0, k));
                    let (ax, ay, az) = (col(1, 0) - x, col(1, 1) - y, col(1, 2) - z);
                    let (bx, by, bz) = (col(2, 0) - x, col(2, 1) - y, col(2, 2) - z);
                    let (hx, hy, hz) = (
                        dir.y * bz - dir.z * by,
                        dir.z * bx - dir.x * bz,
                        dir.x * by - dir.y * bx,
                    );
                    let det = ax * hx + ay * hy + az * hz;
                    let (sx, sy, sz) = (p.x - x, p.y - y, p.z - z);
                    let u = (sx * hx + sy * hy + sz * hz) / det;
                    let (qx, qy, qz) = (sy * az - sz * ay, sz * ax - sx * az, sx * ay - sy * ax);
                    let v = (dir.x * qx + dir.y * qy + dir.z * qz) / det;
                    let edge = u.min(v).min(1. - u - v);
                    let distance = (bx * qx + by * qy + bz * qz) / det;
                    let hit = det.cmpne(DVec4::ZERO)
                        & edge.cmpge(DVec4::splat(-1e-10))
                        & distance.cmpgt(DVec4::ZERO);
                    grazed |= (hit & edge.cmple(DVec4::splat(1e-10))).any();
                    let exits = (hit & det.cmplt(DVec4::ZERO)).bitmask().count_ones();
                    winding += 2 * i64::from(exits) - i64::from(hit.bitmask().count_ones());
                }
            },
        );
        (!grazed).then_some(winding)
    }

    #[cfg(test)]
    fn depth(&self, p: Point) -> Option<f64> {
        self.probe_depth(p, false)
    }

    fn probe_depth(&self, p: Point, crossing: bool) -> Option<f64> {
        if !self.closed || !p.cmpge(self.bounds.0).all() || !p.cmple(self.bounds.1).all() {
            return None;
        }
        self.depth_inside_bounds(p, crossing)
    }

    fn winding_at(&self, p: Point) -> Option<i64> {
        [
            Point::new(1., 0.61982371, 0.37139531),
            Point::new(0.27182818, 1., 0.73205081),
            Point::new(0.41421356, 0.14159265, 1.),
        ]
        .into_iter()
        .find_map(|dir| self.winding(p, dir))
    }

    fn nearest_squared(&self, p: Point) -> f64 {
        self.nearest_below(p, f64::INFINITY)
    }

    /// Return min(limit, squared point-to-surface distance). A point on
    /// another part of a partition is also a valid global upper bound.
    pub(in crate::handlers::spatial) fn nearest_below(&self, p: Point, mut limit: f64) -> f64 {
        let delta = (self.bounds.0 - p).max(p - self.bounds.1).max(Point::ZERO);
        if delta.length_squared() < limit {
            Node::nearest(&self.nodes, &self.tris, &self.tris, p, &mut limit);
        }
        limit
    }

    pub fn signed_distance(&self, p: Point) -> f64 {
        let d = self.nearest_squared(p).sqrt();
        // Either orientation encloses volume, including under a mirrored transform.
        if d > 0.
            && self.closed
            && self.bounds.overlaps(Bounds(p, p))
            && self.winding_at(p).is_some_and(|w| w != 0)
        {
            -d
        } else {
            d
        }
    }

    fn depth_inside_bounds(&self, p: Point, crossing: bool) -> Option<f64> {
        if self.winding_at(p)? <= 0 {
            return None;
        }
        let d = self.nearest_squared(p);
        let eps = (self.bounds.1 - self.bounds.0).max_element() * 1e-8;
        // Only a confirmed crossing can use sub-epsilon inward samples.
        // A failed winding or nearest probe is unknown, never a zero.
        (d.is_finite() && d > if crossing { 0. } else { eps * eps }).then(|| d.sqrt())
    }

    fn sample_inside(&self, other: &Self, depths: &mut Vec<f64>, crossing: bool) -> bool {
        if !other.closed {
            return false;
        }
        let start = depths.len();
        // Vertices, edge midpoints and face interiors also cover coarse boxes
        // with no strictly interior vertices. Bound work on dense meshes.
        let stride = self.tris.len().div_ceil(4096).max(1);
        // Neighbouring triangles repeatedly query the very same vertex
        // and midpoint. Keep a small direct-mapped cache local to this
        // direction of the pair. Hits still contribute their full weight
        // to p95; never merge nearby but distinct samples.
        let mut recent = [(Point::NAN, None); 128];
        let mut probe = |p: Point| {
            if !p.cmpge(other.bounds.0).all() || !p.cmple(other.bounds.1).all() {
                return None;
            }
            let hash =
                p.x.to_bits() ^ p.y.to_bits().rotate_left(21) ^ p.z.to_bits().rotate_left(42);
            let slot = &mut recent[(hash.wrapping_mul(0x9e3779b97f4a7c15) >> 57) as usize];
            if slot.0 != p {
                *slot = (p, other.depth_inside_bounds(p, crossing));
            }
            slot.1
        };
        for &t in self.tris.iter().step_by(stride) {
            for (a, b) in edges(t) {
                depths.extend(probe(a));
                depths.extend(probe((a + b) * 0.5));
            }
            depths.extend(other.probe_depth((t[0] + t[1] + t[2]) / 3., crossing));
        }
        depths.len() > start
    }

    /// On consistently oriented closed meshes, opposite normals bound
    /// adjacent interiors; equal normals put both solids on the same side.
    fn shared_face(&self, other: &Self) -> Option<bool> {
        if self.tris.len() > other.tris.len() {
            return other.shared_face(self);
        }
        let mut contact = None;
        for &a in &self.tris {
            let bounds = Bounds::of(&a);
            if !bounds.overlaps(other.bounds) {
                continue;
            }
            Node::visit(
                &other.nodes,
                &other.tris,
                &other.tris,
                &|node| bounds.mask(node),
                &mut |leaf| {
                    for &b in leaf {
                        if coplanar_overlap(a, b) {
                            let volume =
                                self.closed && other.closed && normal(a).dot(normal(b)) > 0.;
                            contact = Some(volume || contact == Some(true));
                        }
                    }
                },
            );
            if contact == Some(true) {
                break;
            }
        }
        contact
    }

    pub(super) fn measure(
        &self,
        other: &Self,
        crossings: u64,
        mm: f64,
        scratch: &mut Scratch,
        parallel: bool,
    ) -> Option<Measurement> {
        let Scratch {
            depths,
            forward,
            reverse,
            open,
        } = scratch;
        open.depths.clear();
        open.limit = (super::SEAM_MM + 8. * f32::EPSILON as f64) / mm;
        depths.clear();
        let crossing = crossings > 0 && self.closed && other.closed;
        // One dense pair can dominate an otherwise small batch. Both
        // sample sets are independent of the ordered seam traversal.
        let parallel = parallel && (self.closed || other.closed);
        let (a_in_b, b_in_a, outline, contacts) =
            if parallel && self.tris.len().min(other.tris.len()) >= 512 {
                forward.clear();
                reverse.clear();
                let result = std::thread::scope(|s| {
                    let a = s.spawn(|| self.sample_inside(other, forward, crossing));
                    let b = s.spawn(|| other.sample_inside(self, reverse, crossing));
                    let (outline, contacts) = self.seams(other, crossings, depths, open);
                    (a.join().unwrap(), b.join().unwrap(), outline, contacts)
                });
                depths.append(forward);
                depths.append(reverse);
                result
            } else {
                let a = self.sample_inside(other, depths, crossing);
                let b = other.sample_inside(self, depths, crossing);
                let (outline, contacts) = self.seams(other, crossings, depths, open);
                (a, b, outline, contacts)
            };
        if crossings == 0 && !a_in_b && !b_in_a && !self.shared_face(other)? {
            depths.push(0.);
        }
        // Prefer inward probes whenever a closed solid yielded a measurement.
        if depths.is_empty() {
            std::mem::swap(depths, &mut open.depths);
        }
        let p95 = depths.len().saturating_sub(1) * 95 / 100;
        let (max, p95) = if depths.is_empty() {
            (None, None)
        } else {
            let (_, value, above) = depths.select_nth_unstable_by(p95, f64::total_cmp);
            let largest = above.iter().copied().fold(*value, f64::max);
            (Some(largest * mm), Some(*value * mm))
        };
        Some(Measurement {
            contacts,
            a_in_b,
            b_in_a,
            outline_mm: outline * mm,
            max,
            p95,
        })
    }

    fn seams(
        &self,
        other: &Self,
        crossings: u64,
        depths: &mut Vec<f64>,
        open: &mut open::Crossings,
    ) -> (f64, Vec<Point>) {
        let mut outline = 0.;
        let mut contacts = Vec::with_capacity(if crossings > 0 { 48 } else { 0 });
        let mut segments = 0;
        if crossings > 0 {
            for &a in &self.tris {
                let bounds = Bounds::of(&a);
                if !bounds.overlaps(other.bounds) {
                    continue;
                }
                Node::visit(
                    &other.nodes,
                    &other.tris,
                    &other.tris,
                    &|node| bounds.mask(node),
                    &mut |leaf| {
                        for &b in leaf {
                            if let Some((lo, hi)) = segment(a, b) {
                                if !self.closed || !other.closed {
                                    open.measure((self, a), (other, b), lo, hi);
                                }
                                outline += lo.distance(hi);
                                // Probe just inside narrow crossings that miss the regular samples.
                                let mid = (lo + hi) * 0.5;
                                // Probe actual seams, not empty corners of their bounding box.
                                // Keep the same first 16 segments, but a
                                // shared endpoint needs only one visibility ray.
                                if segments < 16 {
                                    segments += 1;
                                    for p in [lo, mid, hi] {
                                        if !contacts.contains(&p) {
                                            contacts.push(p);
                                        }
                                    }
                                }
                                for (t, solid) in [(a, other), (b, self)] {
                                    if !solid.closed {
                                        continue;
                                    }
                                    for p in t {
                                        for f in [0.5, 0.125, 0.03125, 0.0078125] {
                                            if let Some(d) = solid.probe_depth(
                                                mid.lerp(p, f),
                                                self.closed && other.closed,
                                            ) {
                                                depths.push(d);
                                                break;
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    },
                );
            }
        }
        (outline, contacts)
    }
}

pub(super) struct Measurement {
    pub contacts: Vec<Point>,
    pub a_in_b: bool,
    pub b_in_a: bool,
    pub outline_mm: f64,
    pub max: Option<f64>,
    pub p95: Option<f64>,
}

#[cfg(test)]
mod tests {
    use super::*;
    fn shell(
        lo: Point,
        hi: Point,
        inward: bool,
        points: &mut Vec<Point>,
        faces: &mut Vec<[usize; 3]>,
    ) {
        let base = points.len();
        for z in [lo.z, hi.z] {
            for (x, y) in [(lo.x, lo.y), (hi.x, lo.y), (hi.x, hi.y), (lo.x, hi.y)] {
                points.push(Point::new(x, y, z));
            }
        }
        for [a, b, c, d] in [
            [0, 3, 2, 1],
            [4, 5, 6, 7],
            [0, 1, 5, 4],
            [5, 1, 2, 6],
            [2, 3, 7, 6],
            [3, 0, 4, 7],
        ] {
            for mut t in [[a, b, c], [a, c, d]] {
                if inward {
                    t.reverse();
                }
                faces.push(t.map(|i| base + i));
            }
        }
    }

    #[test]
    fn closed_crossings_require_measured_depth() {
        let cube = |lo, hi, inward| {
            let (mut points, mut faces) = (vec![], vec![]);
            shell(lo, hi, inward, &mut points, &mut faces);
            Surface::new(&points, &faces)
        };
        // A reversed solid still crosses but cannot provide positive winding.
        let reversed = cube(-Point::ONE, Point::ONE, true);
        let other = cube(Point::splat(-0.5), Point::splat(1.5), true);
        let hit = reversed
            .measure(&other, 4, 1000., &mut Scratch::default(), false)
            .unwrap();
        assert_eq!(hit.max, None);
        // The inside samples are real, but below the relative surface epsilon.
        let a = cube(Point::splat(-1.), Point::new(0., 1., 1.), false);
        let b = cube(
            Point::new(-1e-9, -0.5, -0.5),
            Point::new(1., 0.5, 0.5),
            false,
        );
        let hit = a
            .measure(&b, 4, 1000., &mut Scratch::default(), false)
            .unwrap();
        assert!(hit.max.is_some_and(|d| d > 0. && d < 0.5), "{:?}", hit.max);
    }

    #[test]
    fn oriented_room_and_diagonal() {
        let (mut points, mut faces) = (vec![], vec![]);
        shell(
            Point::splat(-350.),
            Point::splat(350.),
            false,
            &mut points,
            &mut faces,
        );
        assert_eq!(Surface::new(&points, &faces).depth(Point::ZERO), Some(350.));
        // The first ray exits the cavity exactly on the inner X wall's diagonal.
        shell(
            Point::new(-200., -176., -11.),
            Point::new(200., 242., 291.),
            true,
            &mut points,
            &mut faces,
        );
        let room = Surface::new(&points, &faces);
        assert_eq!(room.depth(Point::ZERO), None);
        assert_eq!(room.depth(Point::X * 250.), Some(50.));
        let (mut points, mut faces) = (vec![], vec![]);
        shell(
            Point::splat(-2.),
            Point::splat(2.),
            true,
            &mut points,
            &mut faces,
        );
        assert_eq!(Surface::new(&points, &faces).depth(Point::ZERO), None);
    }

    #[test]
    fn outline_is_segment_length_not_box_perimeter() {
        let a = [Point::ZERO, Point::X * 2., Point::Y * 2.];
        let b = [
            Point::new(0.5, 0., -1.),
            Point::new(0.5, 0., 1.),
            Point::new(0.5, 3., 0.),
        ];
        let (lo, hi) = segment(a, b).unwrap();
        assert!((lo.distance(hi) - 1.5).abs() < 1e-9);
        assert!(segment(a, a).is_none());
        assert_eq!(distance_squared(a, Point::new(2., 2., 1.)), 3.);
        let faces = [[0, 1, 2]];
        let hit = Surface::new(&a, &faces)
            .clearance(&Surface::new(&b, &faces), [(&a, &faces), (&b, &faces)]);
        assert!(hit.3);
        assert_eq!(
            (hit.0, hit.1, hit.2),
            (0., (lo + hi) * 0.5, (lo + hi) * 0.5)
        );
    }

    #[test]
    fn open_crossings_measure_transverse_overhang_in_either_order() {
        let surface = |tri: Tri| Surface::new(&tri, &[[0, 1, 2]]);
        let ground = surface([-Point::X - Point::Y, Point::X - Point::Y, Point::Y]);
        for mm in [0.1, 0.5, 5.] {
            let sheet = surface([
                Point::Z,
                -Point::X * 0.25 - Point::Z * (mm / 1000.),
                Point::X * 0.25 - Point::Z * (mm / 1000.),
            ]);
            for (a, b) in [(&ground, &sheet), (&sheet, &ground)] {
                let hit = a
                    .measure(b, 1, 1000., &mut Scratch::default(), false)
                    .unwrap();
                assert!((hit.max.unwrap() - mm).abs() < 1e-9);
                assert_eq!(hit.max, hit.p95);
            }
        }
    }

    #[test]
    fn tapered_sheets_compare_depth_at_the_same_cross_section() {
        let sheet = |x: f64, axis: Point| {
            Surface::new(
                &[
                    Point::X * x + axis * 0.0008,
                    Point::X * x - axis * 0.0008,
                    -Point::X * x,
                ],
                &[[0, 1, 2]],
            )
        };
        let a = sheet(1., Point::Y * 100.);
        let b = sheet(-1., Point::Y * 100. + Point::Z);
        let m = a
            .measure(&b, 1, 1000., &mut Scratch::default(), false)
            .unwrap();
        assert!((m.max.unwrap() - 0.4).abs() < 0.0001, "{:?}", m.max);
    }

    #[test]
    fn internal_edges_do_not_end_open_crossings() {
        let ground = Surface::new(
            &[
                Point::X * 3. - Point::Y,
                -Point::X * 3. - Point::Y,
                Point::Y,
            ],
            &[[0, 1, 2]],
        );
        for depth in [0.005, 0.5] {
            let rows = [-depth, -0.0002, -0.0001, 0.0001, 0.0002, depth];
            let points: Vec<_> = rows
                .into_iter()
                .flat_map(|z| [-1., 1.].map(|x| Point::new(x, 0., z)))
                .collect();
            let faces: Vec<_> = (0..points.len() - 2)
                .step_by(2)
                .flat_map(|i| [[i, i + 1, i + 2], [i + 1, i + 3, i + 2]])
                .collect();
            let sheet = Surface::new(&points, &faces);
            for (a, b) in [(&ground, &sheet), (&sheet, &ground)] {
                let m = a
                    .measure(b, 2, 1000., &mut Scratch::default(), false)
                    .unwrap();
                assert!(
                    (m.max.unwrap() - depth * 1000.).abs() < 1e-9,
                    "{depth}: {:?}",
                    m.max
                );
            }
        }
    }

    #[test]
    fn disjoint_shells_across_uneven_subtrees() {
        let (mut points, mut faces) = (vec![], vec![]);
        // 132 triangles split across an incomplete last level, including
        // both 8-triangle leaves and 9-triangle internal subtrees.
        for i in 0..11 {
            let center = Point::X * (4 * i) as f64;
            shell(
                center - Point::ONE,
                center + Point::ONE,
                false,
                &mut points,
                &mut faces,
            );
        }
        let surface = Surface::new(&points, &faces);
        for i in 0..11 {
            let center = Point::X * (4 * i) as f64;
            assert_eq!(surface.depth(center + Point::Y * 0.25), Some(0.75));
            assert_eq!(surface.depth(center + Point::X * 2.), None);
        }
    }

    #[test]
    fn dense_fans_require_exact_edge_multiplicity() {
        // A bipyramid has two high-valence poles and a ring of short fans.
        let ring = 2048;
        let mut faces = Vec::new();
        for i in 0..ring {
            let j = (i + 1) % ring;
            faces.extend([[0, i + 2, j + 2], [1, j + 2, i + 2]]);
        }
        assert!(closed(ring + 2, &faces));
        // A second copy of a face twice keeps every degree even, but
        // three edges now have multiplicity four instead of two.
        faces.extend([faces[0]; 2]);
        assert!(!closed(ring + 2, &faces));
        faces.truncate(4096);
        faces[0][0] = 1;
        assert!(!closed(ring + 2, &faces));
    }

    #[test]
    fn rounded_flush_faces_need_area_and_opposite_normals_for_a_joint() {
        let tri = [Point::ZERO, Point::X, Point::Y];
        let offset = Point::Z * f64::from(f32::EPSILON);
        assert!(coplanar_overlap(tri, tri.map(|p| p + offset)));
        assert!(!coplanar_overlap(tri, tri.map(|p| p + Point::X - offset)));
        assert!(!coplanar_overlap(tri, tri.map(|p| p + Point::Z * 0.001)));
    }

    #[test]
    fn near_gap_accepts_positive_gaps_and_rejects_contact_and_containment() {
        let cube = |lo: Point, hi: Point| {
            let (mut points, mut faces) = (vec![], vec![]);
            shell(lo, hi, false, &mut points, &mut faces);
            let surface = Surface::new(&points, &faces);
            (points, faces, surface)
        };
        let (ap, af, a) = cube(-Point::ONE, Point::ONE);
        let gap = |x: f64| {
            let (bp, bf, b) = cube(Point::new(x, -1., -1.), Point::new(x + 1., 1., 1.));
            (
                a.near_gap(&b, [(&ap, &af), (&bp, &bf)], 0.02),
                b.near_gap(&a, [(&bp, &bf), (&ap, &af)], 0.02),
            )
        };
        for (x, expected) in [(1.0001, 0.0001), (1.002, 0.002)] {
            for (reverse, hit) in [gap(x).0, gap(x).1].into_iter().enumerate() {
                let (d, _, _) =
                    hit.unwrap_or_else(|| panic!("missing gap at {x} reverse={reverse}"));
                assert!((d - expected).abs() < 1e-12, "{d}");
            }
        }
        // Inclusive threshold: radius equals the measured separation.
        let (bp, bf, b) = cube(Point::new(1.0001, -1., -1.), Point::new(2.0001, 1., 1.));
        let hit = a.near_gap(&b, [(&ap, &af), (&bp, &bf)], 0.0001).unwrap();
        assert!((hit.0 - 0.0001).abs() < 1e-12);
        // Exact touch, intersections, containment and pairs beyond the radius do not warn.
        for x in [1., 0.999, 1.021] {
            assert!(gap(x).0.is_none() && gap(x).1.is_none(), "x={x}");
        }
        let (cp, cf, c) = cube(Point::splat(-0.5), Point::splat(0.5));
        assert!(a.near_gap(&c, [(&ap, &af), (&cp, &cf)], 2.).is_none());
    }
}
