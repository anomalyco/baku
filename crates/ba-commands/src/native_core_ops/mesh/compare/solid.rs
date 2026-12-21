//! Signed clearance between two regions of a surface: the exact gap where they are apart, a
//! witnessed interior depth where one reaches into the other. The measurement is the one
//! spatial.clearance makes between two objects.

use crate::native_core_ops::geom::TriBvh;
use crate::native_core_ops::geom::bvh;
use crate::native_core_ops::geom::math::V3;
use glam::DVec3;
use std::collections::{HashMap, HashSet};

type Tri = [DVec3; 3];

#[derive(Clone, Copy)]
struct Bounds(DVec3, DVec3);

impl Bounds {
    fn of(points: impl IntoIterator<Item = DVec3>) -> Self {
        points
            .into_iter()
            .fold(Self(DVec3::MAX, DVec3::MIN), |Self(lo, hi), p| {
                Self(lo.min(p), hi.max(p))
            })
    }

    fn overlaps(self, other: Self) -> bool {
        self.0.cmple(other.1).all() && self.1.cmpge(other.0).all()
    }

    fn holds(self, p: DVec3) -> bool {
        self.overlaps(Self(p, p))
    }

    fn extent(self) -> f64 {
        (self.1 - self.0).max_element()
    }
}

fn edges([a, b, c]: Tri) -> [(DVec3, DVec3); 3] {
    [(a, b), (b, c), (c, a)]
}

fn normal([a, b, c]: Tri) -> DVec3 {
    (b - a).cross(c - a)
}

/// The faces of one region, indexed for distance and containment queries.
pub(super) struct Solid {
    points: Vec<DVec3>,
    faces: Vec<[usize; 3]>,
    bvh: TriBvh,
    bounds: Bounds,
    /// Every edge joins exactly two faces, so the surface encloses a volume.
    closed: bool,
}

fn closed(faces: &[[usize; 3]]) -> bool {
    let mut keys: Vec<(usize, usize)> = faces
        .iter()
        .flat_map(|&[a, b, c]| [(a, b), (b, c), (c, a)])
        .map(|(u, v)| (u.min(v), u.max(v)))
        .collect();
    keys.sort_unstable();
    keys.chunk_by(|a, b| a == b).all(|group| group.len() == 2)
}

impl Solid {
    /// The region made of `faces`, which index `points`; only the vertices its faces use
    /// belong to it. None when no triangle has area.
    pub(super) fn new(points: &[V3], faces: &[[u32; 3]]) -> Option<Self> {
        let bvh = TriBvh::build(points, faces);
        if bvh.is_empty() {
            return None;
        }
        let mut slots: HashMap<u32, usize> = HashMap::new();
        let mut used = Vec::new();
        let mut local = Vec::with_capacity(faces.len());
        for face in faces {
            let mut corners = [0; 3];
            for (corner, &vertex) in corners.iter_mut().zip(face) {
                let point = DVec3::from_array(*points.get(vertex as usize)?);
                *corner = *slots.entry(vertex).or_insert_with(|| {
                    used.push(point);
                    used.len() - 1
                });
            }
            local.push(corners);
        }
        Some(Self {
            bounds: Bounds::of(used.iter().copied()),
            closed: closed(&local),
            bvh,
            points: used,
            faces: local,
        })
    }

    fn tri(&self, face: usize) -> Tri {
        self.faces[face].map(|v| self.points[v])
    }

    fn tris(&self) -> impl Iterator<Item = Tri> + '_ {
        (0..self.faces.len()).map(|face| self.tri(face))
    }

    fn nearest(&self, p: DVec3) -> f64 {
        self.bvh
            .closest_point(p.to_array())
            .map_or(f64::INFINITY, |hit| hit.distance)
    }

    /// How far inside this closed surface `p` lies: None outside it, on it, or when the
    /// surface is open. The nearest point is only looked for once `p` is known to be inside.
    fn interior_depth(&self, p: DVec3) -> Option<f64> {
        if !self.closed || !self.bounds.holds(p) || !self.bvh.contains(p.to_array()) {
            return None;
        }
        Some(self.nearest(p)).filter(|&depth| depth > 0.)
    }
}

/// The separating axes of two convex polyhedra are their face normals and pairwise edge
/// cross products. Each projection takes the nearer of both exits: interval overlap alone
/// underestimates the depth of a contained solid. None unless both are small and convex.
fn convex_depth(a: &Solid, b: &Solid) -> Option<f64> {
    if !a.closed || !b.closed || a.faces.len().max(b.faces.len()) > 64 {
        return None;
    }
    let project = |s: &Solid, n: DVec3| {
        s.points
            .iter()
            .fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), p| {
                let d = p.dot(n);
                (lo.min(d), hi.max(d))
            })
    };
    let mut depth = f64::INFINITY;
    for (s, t) in [(a, b), (b, a)] {
        for tri in s.tris() {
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
    for ta in a.tris() {
        for (p, q) in edges(ta) {
            for tb in b.tris() {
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

/// How deep `mesh` lies inside `solid` when their surfaces are apart: then each connected
/// part is wholly inside or outside, so one vertex per part decides, also when only a small
/// separate island is inside.
fn contained(mesh: &Solid, solid: &Solid) -> Option<f64> {
    if !solid.closed {
        return None;
    }
    let mut parents: Vec<usize> = (0..mesh.points.len()).collect();
    fn root(parents: &mut [usize], mut i: usize) -> usize {
        while parents[i] != i {
            parents[i] = parents[parents[i]];
            i = parents[i];
        }
        i
    }
    for &[a, b, c] in &mesh.faces {
        let mut r = root(&mut parents, a);
        for i in [b, c] {
            let t = root(&mut parents, i);
            parents[r.max(t)] = r.min(t);
            r = r.min(t);
        }
    }
    parents.into_iter().enumerate().find_map(|(i, parent)| {
        if parent != i {
            return None;
        }
        solid.interior_depth(mesh.points[i])
    })
}

/// Where the surfaces pass through each other: the middle of one shared segment and the two
/// triangles that share it.
fn crossing(a: &Solid, b: &Solid) -> Option<(DVec3, Tri, Tri)> {
    let &(i, j) = bvh::intersecting_pairs(&a.bvh, &b.bvh, 1).first()?;
    let (ta, tb) = (a.bvh.triangle(i)?, b.bvh.triangle(j)?);
    let [lo, hi] = bvh::tri_tri_crossing(ta, tb)?;
    let middle = (DVec3::from_array(lo) + DVec3::from_array(hi)) * 0.5;
    Some((middle, ta.map(DVec3::from_array), tb.map(DVec3::from_array)))
}

/// A depth both closed solids share. Identical shells need not enclose the centre of their
/// common box (a torus, separate islands), and a face centre on a shared boundary is inside
/// neither, so such centres are stepped off the face to both sides.
fn common_interior(a: &Solid, b: &Solid, eps: f64) -> Option<f64> {
    if !a.closed || !b.closed {
        return None;
    }
    let lo = a.bounds.0.max(b.bounds.0);
    let hi = a.bounds.1.min(b.bounds.1);
    if !lo.cmplt(hi).all() {
        return None;
    }
    let probe = |p: DVec3| {
        if !p.cmpgt(lo).all() || !p.cmplt(hi).all() {
            return None;
        }
        let depth = a.interior_depth(p).filter(|&depth| depth > eps)?;
        let depth = depth.min(b.interior_depth(p)?);
        (depth > eps).then_some(depth)
    };
    if let Some(depth) = probe((lo + hi) * 0.5) {
        return Some(depth);
    }
    for tri in a.tris() {
        let Some(n) = normal(tri).try_normalize() else {
            continue;
        };
        let [p, q, r] = tri;
        let centre = (p + q + r) / 3.;
        let mut step = p.distance(q).min(q.distance(r)).min(r.distance(p)) * 1e-6;
        if !centre.cmpge(lo).all() || !centre.cmple(hi).all() || b.nearest(centre) > step {
            continue;
        }
        // Walls thinner than the first offset need a shorter step.
        while step > eps {
            if let Some(depth) = probe(centre - n * step).or_else(|| probe(centre + n * step)) {
                return Some(depth);
            }
            step *= 0.125;
        }
    }
    None
}

/// The first value `probe` gives for a sample point of `mesh`: face by face its corners,
/// its centre and its edge middles, a corner or an edge shared by several faces once.
fn sample<T>(mesh: &Solid, mut probe: impl FnMut(DVec3) -> Option<T>) -> Option<T> {
    let mut corners = vec![false; mesh.points.len()];
    let mut edges = HashSet::new();
    for &face in &mesh.faces {
        let [a, b, c] = face.map(|v| mesh.points[v]);
        for (v, p) in face.into_iter().zip([a, b, c]) {
            if !std::mem::replace(&mut corners[v], true)
                && let Some(found) = probe(p)
            {
                return Some(found);
            }
        }
        if let Some(found) = probe((a + b + c) / 3.) {
            return Some(found);
        }
        let [i, j, k] = face;
        for ((u, v), middle) in
            [(i, j), (j, k), (k, i)]
                .into_iter()
                .zip([(a + b) * 0.5, (b + c) * 0.5, (c + a) * 0.5])
        {
            if edges.insert((u.min(v), u.max(v)))
                && let Some(found) = probe(middle)
            {
                return Some(found);
            }
        }
    }
    None
}

/// How deep some sample point of `mesh` lies inside `solid`, whichever part of the mesh
/// the closest pair belongs to.
fn inside_witness(mesh: &Solid, solid: &Solid, eps: f64) -> Option<f64> {
    if !solid.closed {
        return None;
    }
    sample(mesh, |p| {
        (p.cmpgt(solid.bounds.0).all() && p.cmplt(solid.bounds.1).all())
            .then(|| solid.interior_depth(p))
            .flatten()
            .filter(|&depth| depth > eps)
    })
}

/// Triangle boxes in a median-split tree, answering which triangles reach into a box.
struct BoxTree {
    nodes: Vec<BoxNode>,
    order: Vec<usize>,
}

struct BoxNode {
    bounds: Bounds,
    start: usize,
    end: usize,
    /// The second child; the first follows its parent. 0 for a leaf.
    right: usize,
}

impl BoxTree {
    fn new(solid: &Solid) -> Self {
        let boxes: Vec<Bounds> = solid.tris().map(Bounds::of).collect();
        let mut tree = Self {
            nodes: Vec::new(),
            order: (0..boxes.len()).collect(),
        };
        tree.split(&boxes, 0, boxes.len());
        tree
    }

    fn split(&mut self, boxes: &[Bounds], start: usize, end: usize) {
        let bounds = self.order[start..end]
            .iter()
            .fold(Bounds(DVec3::MAX, DVec3::MIN), |Bounds(lo, hi), &i| {
                Bounds(lo.min(boxes[i].0), hi.max(boxes[i].1))
            });
        let index = self.nodes.len();
        self.nodes.push(BoxNode {
            bounds,
            start,
            end,
            right: 0,
        });
        if end - start <= 8 {
            return;
        }
        let axis = (bounds.1 - bounds.0).max_position();
        let key = |i: usize| boxes[i].0[axis] + boxes[i].1[axis];
        let mid = (start + end) / 2;
        self.order[start..end].select_nth_unstable_by(mid - start, |&x, &y| {
            key(x).total_cmp(&key(y)).then(x.cmp(&y))
        });
        self.split(boxes, start, mid);
        self.nodes[index].right = self.nodes.len();
        self.split(boxes, mid, end);
    }

    /// The faces of every leaf whose box meets `bounds`.
    fn reach(&self, bounds: Bounds, out: &mut Vec<usize>) {
        let mut stack = vec![0];
        while let Some(index) = stack.pop() {
            let Some(node) = self.nodes.get(index) else {
                continue;
            };
            if !node.bounds.overlaps(bounds) {
                continue;
            }
            if node.right == 0 {
                out.extend_from_slice(&self.order[node.start..node.end]);
            } else {
                stack.extend([node.right, index + 1]);
            }
        }
    }
}

/// The stretch of a mesh edge covered by a triangle lying in a plane through that edge: the
/// triangle clipped to the edge's line and to the edge's length, with the side(s) of the line
/// that hold triangle interior.
fn clip_edge(
    tri: Tri,
    p: DVec3,
    axis: DVec3,
    side: DVec3,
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

/// A point where an inner edge of `mesh` passes through `other` while lying in the plane of
/// its triangles there, which no single triangle straddles. The two faces at the edge are
/// read as one fold: it crosses a face whose interior spans the edge when its wings end on
/// opposite sides, and it crosses another fold along a shared edge when their wings
/// alternate around it. A border edge has one face and proves nothing.
fn transverse_edge(mesh: &Solid, other: &Solid, eps: f64) -> Option<DVec3> {
    let mut tree = None;
    let mut first = HashMap::new();
    let mut near = Vec::new();
    for &[a, b, c] in &mesh.faces {
        for (i, j, k) in [(a, b, c), (b, c, a), (c, a, b)] {
            let (p, q) = (mesh.points[i], mesh.points[j]);
            let bounds = Bounds::of([p, q]);
            if !bounds.overlaps(other.bounds) {
                continue;
            }
            let Some(l) = first.insert((i.min(j), i.max(j)), k) else {
                continue;
            };
            let Some(axis) = (q - p).try_normalize() else {
                continue;
            };
            let (wing, mate) = (mesh.points[k] - p, mesh.points[l] - p);
            let Some(side) = axis.cross(wing).try_normalize() else {
                continue;
            };
            // Angles around the edge, from the first wing.
            let radial = side.cross(axis);
            let angle = |r: DVec3| {
                r.dot(side)
                    .atan2(r.dot(radial))
                    .rem_euclid(std::f64::consts::TAU)
            };
            let split = angle(mate);
            let length = p.distance(q);
            let mut spans: Vec<(bool, f64, f64)> = Vec::new();
            near.clear();
            tree.get_or_insert_with(|| BoxTree::new(other))
                .reach(bounds, &mut near);
            for &face in &near {
                let tri = other.tri(face);
                let Some(n) = normal(tri).try_normalize() else {
                    continue;
                };
                if (p - tri[0]).dot(n).abs() > eps || (q - tri[0]).dot(n).abs() > eps {
                    continue;
                }
                let across = axis.cross(n);
                let Some((lo, hi, positive, negative)) =
                    clip_edge(tri, p, axis, across, length, eps)
                else {
                    continue;
                };
                let (u, v) = (wing.dot(n), mate.dot(n));
                if positive && negative {
                    if u.min(v) < -eps && u.max(v) > eps {
                        return Some(p + axis * ((lo + hi) * 0.5));
                    }
                    continue;
                }
                // Coincident wings are contact, not an alternation.
                let ray = if positive { across } else { -across };
                if (u.abs() <= eps && wing.dot(ray) > 0.) || (v.abs() <= eps && mate.dot(ray) > 0.)
                {
                    continue;
                }
                let sector = angle(ray) < split;
                for &(previous, start, end) in &spans {
                    let (left, right) = (lo.max(start), hi.min(end));
                    if previous != sector && right - left > eps {
                        return Some(p + axis * ((left + right) * 0.5));
                    }
                }
                spans.push((sector, lo, hi));
            }
        }
    }
    None
}

/// The signed distance between two regions and whether they intersect. Apart, it is the
/// exact minimum distance between their triangles. Crossing regions and a closed region
/// holding (part of) the other intersect: the distance is then minus a depth found inside,
/// or zero for open sheets, which cross without a depth.
pub(super) fn measure(a: &Solid, b: &Solid) -> (f64, bool) {
    let Some(hit) = bvh::closest_pair(&a.bvh, &b.bvh) else {
        return (f64::INFINITY, false);
    };
    let eps = 64. * f64::EPSILON * a.bounds.extent().max(b.bounds.extent());
    let gap = if hit.distance <= eps {
        0.
    } else {
        hit.distance
    };
    let separate = (gap, false);
    if !a.bounds.overlaps(b.bounds) {
        return separate;
    }
    if let Some(depth) = convex_depth(a, b) {
        return if depth > eps {
            (-depth, true)
        } else {
            separate
        };
    }
    if gap > 0. {
        return match contained(a, b).or_else(|| contained(b, a)) {
            Some(depth) => (-depth, true),
            None => separate,
        };
    }
    let crossing = crossing(a, b);
    if let Some((p, ta, tb)) = crossing {
        for (tri, solid) in [(ta, b), (tb, a)] {
            if !solid.closed {
                continue;
            }
            for v in tri {
                let mut t = 0.5;
                while t > f64::EPSILON {
                    if let Some(depth) = solid.interior_depth(p.lerp(v, t))
                        && depth > eps
                    {
                        return (-depth, true);
                    }
                    t *= 0.5;
                }
            }
        }
    }
    if let Some(depth) = common_interior(a, b, eps) {
        return (-depth, true);
    }
    if crossing.is_some() {
        return (0., true);
    }
    if let Some(depth) = inside_witness(a, b, eps).or_else(|| inside_witness(b, a, eps)) {
        return (-depth, true);
    }
    if transverse_edge(a, b, eps)
        .or_else(|| transverse_edge(b, a, eps))
        .is_some()
    {
        return (0., true);
    }
    separate
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::native_core_ops::geom::author;

    /// A cube of side 2 around the origin, optionally without its last face.
    fn cube(open: bool) -> Solid {
        let geometry = author::cube(1.0);
        let points: Vec<V3> = geometry
            .positions
            .iter()
            .map(|p| p.map(f64::from))
            .collect();
        let mut faces: Vec<[u32; 3]> = author::polygons(&geometry)
            .iter()
            .flat_map(|quad| [[quad[0], quad[1], quad[2]], [quad[0], quad[2], quad[3]]])
            .collect();
        if open {
            faces.truncate(10);
        }
        Solid::new(&points, &faces).unwrap()
    }

    #[test]
    fn a_shared_corner_or_edge_is_sampled_once() {
        let solid = cube(false);
        let mut probes: Vec<DVec3> = Vec::new();
        let found = sample(&solid, |p| {
            probes.push(p);
            None::<()>
        });
        assert!(found.is_none());
        // 8 corners, 12 face centres and 18 edge middles, not 7 points for each face.
        assert_eq!(probes.len(), 8 + 12 + 18);
        for (i, p) in probes.iter().enumerate() {
            assert!(!probes[..i].contains(p), "{p} twice");
        }
        assert_eq!(
            sample(&solid, |p| (p.x > 0.5).then_some(p)),
            probes.iter().copied().find(|p| p.x > 0.5)
        );
    }

    #[test]
    fn depth_is_measured_inside_a_closed_surface_only() {
        let solid = cube(false);
        let depth = solid.interior_depth(DVec3::new(0.25, 0.0, 0.5)).unwrap();
        assert!((depth - 0.5).abs() < 1e-12);
        assert_eq!(solid.interior_depth(DVec3::new(1.0, 0.0, 0.0)), None);
        assert_eq!(solid.interior_depth(DVec3::new(1.5, 0.0, 0.0)), None);
        assert_eq!(solid.interior_depth(DVec3::splat(f64::NAN)), None);
        assert_eq!(cube(true).interior_depth(DVec3::new(0.25, 0.0, 0.5)), None);
    }

    #[test]
    fn a_region_uses_only_its_own_vertices() {
        // A far point no face uses does not widen the region's bounds.
        let geometry = author::cube(1.0);
        let mut points: Vec<V3> = geometry
            .positions
            .iter()
            .map(|p| p.map(f64::from))
            .collect();
        points.push([100.0; 3]);
        let faces: Vec<[u32; 3]> = author::polygons(&geometry)
            .iter()
            .flat_map(|quad| [[quad[0], quad[1], quad[2]], [quad[0], quad[2], quad[3]]])
            .collect();
        let solid = Solid::new(&points, &faces).unwrap();
        assert_eq!(solid.points.len(), 8);
        assert!((solid.bounds.extent() - 2.0).abs() < 1e-12);
        assert!(solid.closed);
        assert!(Solid::new(&points, &[[0, 1, 99]]).is_none());
    }
}
