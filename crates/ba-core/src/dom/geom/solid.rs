//! Signed clearance between two triangle surfaces: the exact gap where they are apart, a
//! witnessed interior depth where one reaches into the other.

use super::{TriBvh, V3, bvh};
use glam::DVec3;
use std::collections::{HashMap, HashSet};
use std::sync::OnceLock;

/// An evaluated world-space triangle mesh whose vertices are identified by position: the
/// evaluated surface splits a vertex along UV and normal seams, and gaps, sections and
/// closedness are about the sheet those copies form together.
pub struct Welded {
    pub points: Vec<DVec3>,
    /// The triangles with three different vertices.
    pub faces: Vec<[usize; 3]>,
    /// The triangles with corners in one place: the segment between the two vertices left,
    /// or a point when both are one. They have no area and join nothing, but they are where
    /// the mesh is: a mesh scaled to nothing is made of them.
    pub slivers: Vec<[usize; 2]>,
}

/// Joins triangle corners at one position into one vertex.
#[derive(Default)]
pub struct Welder {
    ids: HashMap<[u64; 3], usize>,
    points: Vec<DVec3>,
    faces: Vec<[usize; 3]>,
    slivers: Vec<[usize; 2]>,
    /// The slivers so far, each kept once.
    listed: HashSet<[usize; 2]>,
}

impl Welder {
    /// Adds triangles over `positions`. A triangle with two corners at one position is kept
    /// as the segment or the point it is. False when a triangle names a vertex that is not
    /// there.
    pub fn add(&mut self, positions: &[V3], triangles: &[[u32; 3]]) -> bool {
        self.faces.reserve(triangles.len());
        for triangle in triangles {
            let mut face = [0; 3];
            for (corner, &vertex) in face.iter_mut().zip(triangle) {
                let Some(p) = positions.get(vertex as usize) else {
                    return false;
                };
                // Adding zero folds -0.0 into 0.0, which are one position.
                let p = p.map(|x| x + 0.0);
                *corner = *self.ids.entry(p.map(f64::to_bits)).or_insert_with(|| {
                    self.points.push(DVec3::from_array(p));
                    self.points.len() - 1
                });
            }
            let [a, b, c] = face;
            if a != b && b != c && c != a {
                self.faces.push(face);
                continue;
            }
            // Two corners are one vertex: what is left is the other one, if any.
            let other = if a == b { c } else { b };
            let sliver = [a.min(other), a.max(other)];
            if self.listed.insert(sliver) {
                self.slivers.push(sliver);
            }
        }
        true
    }

    /// The mesh, when it has triangles and every vertex is finite.
    pub fn finish(self) -> Option<Welded> {
        let any = !self.faces.is_empty() || !self.slivers.is_empty();
        (any && self.points.iter().all(|p| p.is_finite())).then_some(Welded {
            points: self.points,
            faces: self.faces,
            slivers: self.slivers,
        })
    }
}

type Tri = [DVec3; 3];

/// Distance in scene units (negative: penetration depth), a witness on each surface and
/// whether the surfaces intersect.
pub type Measurement = (f64, DVec3, DVec3, bool);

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

    /// The box widened by `margin` on every side.
    fn grown(self, margin: f64) -> Self {
        Self(self.0 - DVec3::splat(margin), self.1 + DVec3::splat(margin))
    }
}

fn edges([a, b, c]: Tri) -> [(DVec3, DVec3); 3] {
    [(a, b), (b, c), (c, a)]
}

fn normal([a, b, c]: Tri) -> DVec3 {
    (b - a).cross(c - a)
}

/// One object's evaluated surface, indexed for distance and containment queries.
pub struct Solid {
    points: Vec<DVec3>,
    /// Every face with three corners apart, those on one line too: they have no area but
    /// still join their neighbours.
    faces: Vec<[usize; 3]>,
    /// What the faces without area cover where no face with area does: segments between
    /// two vertices, and points where both ends are one vertex. A mesh scaled to nothing
    /// along an axis or two is made of these.
    slivers: Vec<[usize; 2]>,
    /// The mesh's faces with two or three corners in one place, as it gave them.
    given: Vec<[usize; 2]>,
    /// The faces with area.
    bvh: TriBvh,
    bounds: Bounds,
    /// The surface encloses a volume: see [`encloses`].
    closed: bool,
    face_tree: OnceLock<BoxTree>,
    sliver_tree: OnceLock<BoxTree>,
}

/// Three points on one line as the two segments between them: end, middle, end.
fn spanned([a, b, c]: [usize; 3], points: &[DVec3]) -> [usize; 3] {
    let length = |u: usize, v: usize| points[u].distance_squared(points[v]);
    let (ab, bc, ca) = (length(a, b), length(b, c), length(c, a));
    if ab >= bc && ab >= ca {
        [a, c, b]
    } else if bc >= ca {
        [b, a, c]
    } else {
        [c, b, a]
    }
}

/// The segments and points of `found` that no face with area has as an edge or a corner,
/// each once: segments first, then the points no segment ends at.
fn uncovered(
    found: Vec<[usize; 2]>,
    faces: &[[usize; 3]],
    bvh: &TriBvh,
    points: usize,
) -> Vec<[usize; 2]> {
    if found.is_empty() {
        return found;
    }
    let mut corners = vec![false; points];
    let mut edges = HashSet::new();
    for (index, &[a, b, c]) in faces.iter().enumerate() {
        if bvh.triangle(index as u32).is_some() {
            for (u, v) in [(a, b), (b, c), (c, a)] {
                corners[u] = true;
                edges.insert((u.min(v), u.max(v)));
            }
        }
    }
    let mut kept = Vec::new();
    for &[u, v] in &found {
        if u != v && edges.insert((u.min(v), u.max(v))) {
            corners[u] = true;
            corners[v] = true;
            kept.push([u.min(v), u.max(v)]);
        }
    }
    for &[u, v] in &found {
        if u == v && !std::mem::replace(&mut corners[u], true) {
            kept.push([u, u]);
        }
    }
    kept
}

/// Slivers that lie along one line, as the fewest segments covering them. A mesh scaled to
/// nothing along two axes is every one of its edges laid along that line, end to end and
/// over each other.
fn merged(slivers: Vec<[usize; 2]>, points: &[DVec3], scale: f64) -> Vec<[usize; 2]> {
    let Some(&[first, _]) = slivers.first().filter(|_| slivers.len() > 1) else {
        return slivers;
    };
    let origin = points[first];
    let reach = |i: usize| points[i] - origin;
    let along = slivers
        .iter()
        .flatten()
        .map(|&i| reach(i))
        .max_by(|a, b| a.length_squared().total_cmp(&b.length_squared()))
        .and_then(|far| far.try_normalize());
    let Some(along) = along else {
        return slivers;
    };
    let tolerance = 64. * f64::EPSILON * scale;
    let on_line = |i: usize| (reach(i) - along * reach(i).dot(along)).length() <= tolerance;
    if !slivers.iter().flatten().all(|&i| on_line(i)) {
        return slivers;
    }
    let at = |i: usize| reach(i).dot(along);
    let mut spans: Vec<[usize; 2]> = slivers
        .into_iter()
        .map(|[u, v]| if at(u) <= at(v) { [u, v] } else { [v, u] })
        .collect();
    spans.sort_by(|a, b| at(a[0]).total_cmp(&at(b[0])).then(a.cmp(b)));
    let mut runs: Vec<[usize; 2]> = Vec::new();
    for [start, end] in spans {
        match runs.last_mut() {
            Some(run) if at(start) <= at(run[1]) => {
                if at(end) > at(run[1]) {
                    run[1] = end;
                }
            }
            _ => runs.push([start, end]),
        }
    }
    // Which way along the line they were read is of no account.
    for run in &mut runs {
        run.sort_unstable();
    }
    runs.sort_unstable();
    runs
}

/// Whether every edge joins exactly two faces.
fn watertight(faces: &[[usize; 3]]) -> bool {
    let mut keys: Vec<(usize, usize)> = faces
        .iter()
        .flat_map(|&[a, b, c]| [(a, b), (b, c), (c, a)])
        .map(|(u, v)| (u.min(v), u.max(v)))
        .collect();
    keys.sort_unstable();
    keys.chunk_by(|a, b| a == b).all(|group| group.len() == 2)
}

/// The vertex that stands for the connected part `i` is in.
fn root(parents: &mut [usize], mut i: usize) -> usize {
    while parents[i] != i {
        parents[i] = parents[parents[i]];
        i = parents[i];
    }
    i
}

/// Joins the connected parts of the vertices of `linked`, each to the lowest vertex.
fn join(parents: &mut [usize], linked: &[usize]) {
    let Some((&first, rest)) = linked.split_first() else {
        return;
    };
    let mut r = root(parents, first);
    for &i in rest {
        let t = root(parents, i);
        parents[r.max(t)] = r.min(t);
        r = r.min(t);
    }
}

/// Whether the vertices `part` lie in one plane, as far as coordinates of size `scale` can
/// tell. The plane is the one through three of them that are far apart, so that a part of
/// many small faces is judged by its whole extent.
fn flat(points: &[DVec3], part: &[usize], scale: f64) -> bool {
    let Some(&first) = part.first() else {
        return true;
    };
    let origin = points[first];
    let farthest = |measure: &dyn Fn(DVec3) -> f64| {
        part.iter()
            .map(|&i| points[i] - origin)
            .max_by(|a, b| measure(*a).total_cmp(&measure(*b)))
            .unwrap_or(DVec3::ZERO)
    };
    let along = farthest(&|v| v.length_squared());
    let across = farthest(&|v| along.cross(v).length_squared());
    let Some(n) = along.cross(across).try_normalize() else {
        return true;
    };
    let tolerance = 64. * f64::EPSILON * scale;
    part.iter()
        .all(|&i| (points[i] - origin).dot(n).abs() <= tolerance)
}

/// Whether the faces enclose a volume: every edge joins exactly two of them, and some
/// connected part of them is not flat. A flat part is both sides of one sheet, what a solid
/// scaled to nothing along one axis becomes: it encloses nothing, and since a ray passes
/// both sides or neither it takes nothing from what the parts beside it enclose. `scale`
/// is the size of the coordinates, which bounds their rounding.
fn encloses(points: &[DVec3], faces: &[[usize; 3]], scale: f64) -> bool {
    if faces.is_empty() || !watertight(faces) {
        return false;
    }
    let mut parents: Vec<usize> = (0..points.len()).collect();
    for face in faces {
        join(&mut parents, face);
    }
    let mut parts: HashMap<usize, Vec<usize>> = HashMap::new();
    let mut listed = vec![false; points.len()];
    for &vertex in faces.iter().flatten() {
        if !std::mem::replace(&mut listed[vertex], true) {
            parts
                .entry(root(&mut parents, vertex))
                .or_default()
                .push(vertex);
        }
    }
    parts.values().any(|part| !flat(points, part, scale))
}

impl Solid {
    /// Broad phase rejection before a pairwise intersection query.
    pub fn bounds_overlap(&self, other: &Self) -> bool {
        self.bounds.overlaps(other.bounds)
    }
    /// None when the mesh has nothing to measure.
    pub fn new(mesh: Welded) -> Option<Self> {
        let Welded {
            points,
            faces,
            slivers: mut found,
        } = mesh;
        let positions: Vec<[f64; 3]> = points.iter().map(|p| p.to_array()).collect();
        let triangles: Vec<[u32; 3]> = faces.iter().map(|f| f.map(|v| v as u32)).collect();
        let bvh = TriBvh::build(&positions, &triangles);
        let given = found.clone();
        // A face on one line is the segments between its corners.
        for (index, &face) in faces.iter().enumerate() {
            if bvh.triangle(index as u32).is_none() {
                let [end, middle, other] = spanned(face, &points);
                found.extend([[end, middle], [middle, other]]);
            }
        }
        let bounds = Bounds::of(points.iter().copied());
        // Rounding grows with how far from the origin the coordinates are.
        let scale = bounds.0.abs().max(bounds.1.abs()).max_element();
        let slivers = merged(uncovered(found, &faces, &bvh, points.len()), &points, scale);
        if bvh.is_empty() && slivers.is_empty() {
            return None;
        }
        Some(Self {
            bounds,
            closed: !bvh.is_empty() && encloses(&points, &faces, scale),
            bvh,
            given,
            points,
            faces,
            slivers,
            face_tree: OnceLock::new(),
            sliver_tree: OnceLock::new(),
        })
    }

    /// Whether this was built from exactly this mesh.
    pub fn is(&self, mesh: &Welded) -> bool {
        self.points == mesh.points && self.faces == mesh.faces && self.given == mesh.slivers
    }

    /// The ends of a sliver.
    fn segment(&self, [u, v]: [usize; 2]) -> [DVec3; 2] {
        [self.points[u], self.points[v]]
    }

    /// The faces by their boxes.
    fn face_tree(&self) -> &BoxTree {
        self.face_tree
            .get_or_init(|| BoxTree::over(self.tris().map(Bounds::of).collect()))
    }

    /// The slivers by their boxes.
    fn sliver_tree(&self) -> &BoxTree {
        self.sliver_tree.get_or_init(|| {
            BoxTree::over(
                self.slivers
                    .iter()
                    .map(|&sliver| Bounds::of(self.segment(sliver)))
                    .collect(),
            )
        })
    }

    /// The closest points of the segment `p`-`q` and this surface, when they are nearer
    /// than `limit`: the distance, the point of the segment and the point of the surface.
    /// `slivers` tells whether this surface's own slivers count.
    fn nearest_to_segment(
        &self,
        [p, q]: [DVec3; 2],
        mut limit: f64,
        slivers: bool,
    ) -> Option<(f64, DVec3, DVec3)> {
        let mut found = None;
        let mut near = Vec::new();
        if !self.bvh.is_empty() {
            // One end of the segment bounds how far the faces worth a look can be.
            if let Some(hit) = self.bvh.closest_point(p.to_array())
                && hit.distance < limit
            {
                limit = hit.distance;
                found = Some((limit, p, DVec3::from_array(hit.point)));
            }
            if limit > 0. && limit.is_finite() {
                self.face_tree()
                    .reach(Bounds::of([p, q]).grown(limit), &mut near);
                for &face in &near {
                    let (distance, on_segment, on_face) = segment_triangle(p, q, self.tri(face));
                    if distance < limit {
                        limit = distance;
                        found = Some((distance, on_segment, on_face));
                    }
                }
            }
        }
        if slivers && limit > 0. {
            near.clear();
            if limit.is_finite() {
                self.sliver_tree()
                    .reach(Bounds::of([p, q]).grown(limit), &mut near);
            } else {
                near.extend(0..self.slivers.len());
            }
            for &sliver in &near {
                let [u, v] = self.segment(self.slivers[sliver]);
                let (on_segment, on_sliver) = bvh::segment_segment_closest(
                    p.to_array(),
                    q.to_array(),
                    u.to_array(),
                    v.to_array(),
                );
                let (on_segment, on_sliver) =
                    (DVec3::from_array(on_segment), DVec3::from_array(on_sliver));
                let distance = on_segment.distance(on_sliver);
                if distance < limit {
                    limit = distance;
                    found = Some((distance, on_segment, on_sliver));
                }
            }
        }
        found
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
            // A face with the solid on both sides of it, or with no thickness behind it.
            if hi - lo <= eps || (d - lo > eps && hi - d > eps) {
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

/// The distance between the segment `p`-`q` and a triangle, with the closest point of each:
/// zero where the segment passes through the triangle, else the least over the segment's
/// ends against the triangle and the segment against the triangle's edges.
fn segment_triangle(p: DVec3, q: DVec3, tri: Tri) -> (f64, DVec3, DVec3) {
    let n = normal(tri);
    if n.length_squared() > 0. {
        let (side_p, side_q) = ((p - tri[0]).dot(n), (q - tri[0]).dot(n));
        if (side_p < 0.) != (side_q < 0.) {
            let x = p.lerp(q, side_p / (side_p - side_q));
            if edges(tri)
                .iter()
                .all(|&(u, v)| (v - u).cross(x - u).dot(n) >= 0.)
            {
                return (0., x, x);
            }
        }
    }
    let corners = tri.map(|corner| corner.to_array());
    let mut best = (f64::INFINITY, p, tri[0]);
    let mut consider = |on_segment: DVec3, on_face: DVec3| {
        let distance = on_segment.distance(on_face);
        if distance < best.0 {
            best = (distance, on_segment, on_face);
        }
    };
    for end in [p, q] {
        let on_face = bvh::closest_point_on_triangle(end.to_array(), corners);
        consider(end, DVec3::from_array(on_face));
    }
    for (u, v) in edges(tri) {
        let (on_segment, on_edge) =
            bvh::segment_segment_closest(p.to_array(), q.to_array(), u.to_array(), v.to_array());
        consider(DVec3::from_array(on_segment), DVec3::from_array(on_edge));
    }
    best
}

/// The closest points of two surfaces, slivers included: the distance, the point of `a`
/// and the point of `b`. None when a surface has nothing to measure.
fn closest(a: &Solid, b: &Solid) -> Option<(f64, DVec3, DVec3)> {
    let mut best = bvh::closest_pair(&a.bvh, &b.bvh).map(|hit| {
        (
            hit.distance,
            DVec3::from_array(hit.point_a),
            DVec3::from_array(hit.point_b),
        )
    });
    let limit = |best: &Option<(f64, DVec3, DVec3)>| best.map_or(f64::INFINITY, |found| found.0);
    for &sliver in &a.slivers {
        if let Some(nearer) = b.nearest_to_segment(a.segment(sliver), limit(&best), true) {
            best = Some(nearer);
        }
    }
    // Sliver against sliver is done; what is left is these against the faces of `a`.
    for &sliver in &b.slivers {
        if let Some((distance, on_b, on_a)) =
            a.nearest_to_segment(b.segment(sliver), limit(&best), false)
        {
            best = Some((distance, on_a, on_b));
        }
    }
    best
}

/// How deep `mesh` lies inside `solid` when their surfaces are apart: then each connected
/// part is wholly inside or outside, so one vertex per part decides, also when only a small
/// separate island is inside.
fn contained(mesh: &Solid, solid: &Solid) -> Option<f64> {
    if !solid.closed {
        return None;
    }
    let mut parents: Vec<usize> = (0..mesh.points.len()).collect();
    for face in &mesh.faces {
        join(&mut parents, face);
    }
    for sliver in &mesh.slivers {
        join(&mut parents, sliver);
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

/// Where along the segment `p`-`q`, from 0 at `p` to 1 at `q`, it passes through a
/// triangle or ends on it. A segment lying in the triangle's plane passes nowhere.
fn cut(p: DVec3, q: DVec3, tri: Tri) -> Option<f64> {
    let n = normal(tri);
    let (side_p, side_q) = ((p - tri[0]).dot(n), (q - tri[0]).dot(n));
    if side_p * side_q > 0. || side_p == side_q {
        return None;
    }
    let t = side_p / (side_p - side_q);
    // Two ends a hair off the plane on one side can multiply to nothing.
    if !(0. ..=1.).contains(&t) {
        return None;
    }
    let x = p.lerp(q, t);
    // A little outside counts: a cut too many only splits a stretch in two, a cut missed
    // where two faces share an edge would join the inside to the outside.
    let slack = -1e-9 * n.length_squared();
    edges(tri)
        .iter()
        .all(|&(u, v)| (v - u).cross(x - u).dot(n) >= slack)
        .then_some(t)
}

/// How deep the slivers of `mesh` reach into `solid`. The solid's faces cut a sliver into
/// stretches, each wholly inside or outside it; the depth is the greatest found at the
/// middle of a stretch or at an end of the sliver, wherever those ends are.
fn sliver_depth(mesh: &Solid, solid: &Solid, eps: f64) -> Option<f64> {
    if !solid.closed {
        return None;
    }
    let mut deepest: Option<f64> = None;
    let (mut near, mut cuts) = (Vec::new(), Vec::new());
    for &sliver in &mesh.slivers {
        let [p, q] = mesh.segment(sliver);
        let reach = Bounds::of([p, q]);
        if !reach.overlaps(solid.bounds) {
            continue;
        }
        near.clear();
        solid.face_tree().reach(reach, &mut near);
        cuts.clear();
        cuts.extend([0., 1.]);
        cuts.extend(near.iter().filter_map(|&face| cut(p, q, solid.tri(face))));
        cuts.sort_by(f64::total_cmp);
        let middles = cuts
            .windows(2)
            .filter(|stretch| stretch[1] > stretch[0])
            .map(|stretch| p.lerp(q, (stretch[0] + stretch[1]) * 0.5));
        for probe in [p, q].into_iter().chain(middles) {
            if let Some(depth) = solid.interior_depth(probe)
                && depth > eps
                && deepest.is_none_or(|found| depth > found)
            {
                deepest = Some(depth);
            }
        }
    }
    deepest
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

/// Boxes in a median-split tree, answering which of them reach into a box.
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
    fn over(boxes: Vec<Bounds>) -> Self {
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

    /// The boxes of every leaf that meets `bounds`, by index.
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
            other.face_tree().reach(bounds, &mut near);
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

/// The signed distance between two surfaces with a witness on each. Apart, it is the exact
/// minimum distance between their triangles. Crossing surfaces and a closed solid holding
/// (part of) the other intersect: the distance is then minus a depth found inside, or zero
/// for open sheets, which cross without a depth.
pub fn measure(a: &Solid, b: &Solid) -> Measurement {
    let Some((distance, on_a, on_b)) = closest(a, b) else {
        return (f64::INFINITY, DVec3::ZERO, DVec3::ZERO, false);
    };
    let eps = 64. * f64::EPSILON * a.bounds.extent().max(b.bounds.extent());
    let gap = if distance <= eps { 0. } else { distance };
    let separate = (gap, on_a, on_b, false);
    if !a.bounds.overlaps(b.bounds) {
        return separate;
    }
    if let Some(depth) = convex_depth(a, b) {
        return if depth > eps {
            (-depth, on_a, on_b, true)
        } else {
            separate
        };
    }
    if gap > 0. {
        return match contained(a, b).or_else(|| contained(b, a)) {
            Some(depth) => (-depth, on_a, on_b, true),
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
                        return (-depth, p, p, true);
                    }
                    t *= 0.5;
                }
            }
        }
    }
    if let Some(depth) = common_interior(a, b, eps) {
        return (-depth, on_a, on_b, true);
    }
    if let Some((p, _, _)) = crossing {
        return (0., p, p, true);
    }
    if let Some(depth) = sliver_depth(a, b, eps).or_else(|| sliver_depth(b, a, eps)) {
        return (-depth, on_a, on_b, true);
    }
    if let Some(depth) = inside_witness(a, b, eps).or_else(|| inside_witness(b, a, eps)) {
        return (-depth, on_a, on_b, true);
    }
    if let Some(p) = transverse_edge(a, b, eps).or_else(|| transverse_edge(b, a, eps)) {
        return (0., p, p, true);
    }
    separate
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A cube of side 2 around the origin, optionally without its last face.
    fn cube(open: bool) -> Solid {
        let points = (0..8)
            .map(|i| {
                let axis = |bit| if i & bit == 0 { -1.0 } else { 1.0 };
                DVec3::new(axis(4), axis(2), axis(1))
            })
            .collect();
        let mut faces: Vec<_> = [
            [0, 1, 3, 2],
            [2, 3, 7, 6],
            [6, 7, 5, 4],
            [4, 5, 1, 0],
            [2, 6, 4, 0],
            [7, 3, 1, 5],
        ]
        .into_iter()
        .flat_map(|[a, b, c, d]| [[a, b, c], [a, c, d]])
        .collect();
        if open {
            faces.truncate(10);
        }
        Solid::new(Welded {
            points,
            faces,
            slivers: Vec::new(),
        })
        .unwrap()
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
        // The first face in full, then what the second adds to it.
        let [a, b, c] = solid.tri(0);
        assert_eq!(
            probes[..7],
            [
                a,
                b,
                c,
                (a + b + c) / 3.,
                (a + b) * 0.5,
                (b + c) * 0.5,
                (c + a) * 0.5
            ]
        );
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
    fn mesh(points: &[[f64; 3]], faces: &[[usize; 3]], slivers: &[[usize; 2]]) -> Solid {
        Solid::new(Welded {
            points: points.iter().map(|&p| DVec3::from_array(p)).collect(),
            faces: faces.to_vec(),
            slivers: slivers.to_vec(),
        })
        .unwrap()
    }

    #[test]
    fn faces_without_area_are_the_segments_no_other_face_covers() {
        let points = [
            [0.0, 0.0, 0.0],
            [2.0, 0.0, 0.0],
            [0.0, 2.0, 0.0],
            [1.0, 0.0, 0.0],
            [5.0, 0.0, 0.0],
            [9.0, 9.0, 9.0],
        ];
        // One face with area; one on its edge, split at the middle; one running on from
        // that edge; the edge again as a face with two corners in one place; two points.
        let solid = mesh(
            &points,
            &[[0, 1, 2], [0, 3, 1], [3, 1, 4]],
            &[[0, 1], [5, 5], [2, 2]],
        );
        assert_eq!(solid.bvh.len(), 1);
        assert!(!solid.closed);
        // Half of the split edge is new, as is the run beyond it and the point far away.
        assert_eq!(solid.slivers, [[1, 3], [0, 3], [1, 4], [5, 5]]);
        assert_eq!(spanned([3, 1, 4], &solid.points), [4, 1, 3]);
        assert_eq!(spanned([1, 4, 3], &solid.points), [4, 1, 3]);

        // Nothing but slivers is still a surface, of no volume.
        let line = mesh(&points, &[[0, 3, 1]], &[]);
        assert!(line.bvh.is_empty() && !line.closed);
        assert_eq!(line.slivers, [[0, 1]]);
        let nothing = Solid::new(Welded {
            points: Vec::new(),
            faces: Vec::new(),
            slivers: Vec::new(),
        });
        assert!(nothing.is_none());
    }

    #[test]
    fn slivers_are_measured_against_faces_and_each_other() {
        let triangle = [
            DVec3::new(-1.0, 0.0, 0.0),
            DVec3::new(1.0, 0.0, 0.0),
            DVec3::new(0.0, 0.0, -1.0),
        ];
        let at = |x: f64, y: f64, z: f64| DVec3::new(x, y, z);
        // Through the face, beside it, end on and over an edge.
        let (d, on_segment, on_face) =
            segment_triangle(at(0.0, -1.0, -0.5), at(0.0, 1.0, -0.5), triangle);
        assert_eq!(
            (d, on_segment, on_face),
            (0.0, at(0.0, 0.0, -0.5), at(0.0, 0.0, -0.5))
        );
        let (d, on_segment, on_face) =
            segment_triangle(at(0.0, 1.0, -0.5), at(0.0, 3.0, -0.5), triangle);
        assert_eq!(
            (d, on_segment, on_face),
            (1.0, at(0.0, 1.0, -0.5), at(0.0, 0.0, -0.5))
        );
        let (d, on_segment, on_face) =
            segment_triangle(at(-3.0, 2.0, 1.0), at(3.0, 2.0, 1.0), triangle);
        assert!((d - 5f64.sqrt()).abs() < 1e-12);
        assert!((on_segment.y, on_segment.z) == (2.0, 1.0) && (on_face.y, on_face.z) == (0.0, 0.0));
        // A point is a segment of no length.
        let (d, _, on_face) = segment_triangle(at(0.0, 2.0, -0.5), at(0.0, 2.0, -0.5), triangle);
        assert_eq!((d, on_face), (2.0, at(0.0, 0.0, -0.5)));

        let sheet = mesh(
            &[[-1.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, -1.0]],
            &[[0, 1, 2]],
            &[],
        );
        let point = mesh(&[[0.0, 1.0, -0.5]], &[], &[[0, 0]]);
        let line = mesh(&[[0.0, 3.0, -0.5], [0.0, 3.0, 4.0]], &[], &[[0, 1]]);
        for (a, b, gap) in [
            (&sheet, &point, 1.0),
            (&point, &line, 2.0),
            (&line, &sheet, 3.0),
        ] {
            let (distance, on_a, on_b, hit) = measure(a, b);
            assert!((distance - gap).abs() < 1e-12 && !hit, "{distance}");
            assert!((on_a.distance(on_b) - gap).abs() < 1e-12);
            let (back, from_b, from_a, _) = measure(b, a);
            assert_eq!((back, from_a, from_b), (distance, on_a, on_b));
        }
    }
    #[test]
    fn a_surface_encloses_when_it_is_watertight_and_not_flat() {
        let square = [
            DVec3::new(0.0, 0.0, 0.0),
            DVec3::new(1.0, 0.0, 0.0),
            DVec3::new(1.0, 1.0, 0.0),
            DVec3::new(0.0, 1.0, 0.0),
        ];
        // Both sides of one square, as a cube scaled flat welds: every edge joins two faces.
        let both_sides = [[0, 1, 2], [0, 2, 3], [3, 2, 1], [3, 1, 0]];
        let bounds = |points: &[DVec3]| {
            let Bounds(lo, hi) = Bounds::of(points.iter().copied());
            lo.abs().max(hi.abs()).max_element()
        };
        assert!(watertight(&both_sides));
        assert!(!encloses(&square, &both_sides, bounds(&square)));
        // Turned out of the axes and set far from the origin it is as flat.
        let turn = glam::DMat4::from_translation(DVec3::new(900.0, -400.0, 250.0))
            * glam::DMat4::from_euler(glam::EulerRot::XYZ, 0.7, 0.4, 0.2);
        let turned = square.map(|p| turn.transform_point3(p));
        assert!(!encloses(&turned, &both_sides, bounds(&turned)));
        // Lifting one corner by a hair makes a sliver of a solid, and it encloses.
        let mut lifted = turned;
        lifted[2] += DVec3::new(0.0, 0.0, 1e-9);
        assert!(encloses(&lifted, &both_sides, bounds(&lifted)));
        // One side alone is open, and nothing is nothing.
        assert!(!encloses(&square, &both_sides[..2], bounds(&square)));
        assert!(!encloses(&square, &[], bounds(&square)));

        // A solid stays one with a flat part beside it; flat parts alone do not make one.
        let solid = cube(false);
        assert!(solid.closed);
        let mut points = solid.points.clone();
        let base = points.len();
        points.extend(square.map(|p| p + DVec3::new(4.0, 0.0, 0.0)));
        let island = both_sides.map(|face| face.map(|v| v + base));
        let mut faces = solid.faces.clone();
        faces.extend(island);
        assert!(encloses(&points, &faces, bounds(&points)));
        let mut twice = island.to_vec();
        points.extend(square.map(|p| p + DVec3::new(8.0, 0.0, 0.0)));
        twice.extend(both_sides.map(|face| face.map(|v| v + base + 4)));
        assert!(!encloses(&points, &twice, bounds(&points)));
        // A cube scaled flat is two triangles a side, and holds nothing.
        let flattened: Vec<DVec3> = solid.points.iter().map(|p| p.with_z(0.0)).collect();
        assert!(flat(&flattened, &[0, 1, 2, 3, 4, 5, 6, 7], 1.0));
        assert!(!flat(&solid.points, &[0, 1, 2, 3, 4, 5, 6, 7], 1.0));
    }

    #[test]
    fn a_sliver_is_as_deep_as_the_middle_of_its_stretch_inside() {
        let solid = cube(false);
        let at = |x: f64, y: f64, z: f64| DVec3::new(x, y, z);
        let face = solid.tri(0);
        let centre = (face[0] + face[1] + face[2]) / 3.;
        let out = (face[1] - face[0]).cross(face[2] - face[0]).normalize();
        // Through a face, ending on it, in its plane and beside it.
        assert_eq!(cut(centre + out, centre - out, face), Some(0.5));
        assert_eq!(cut(centre + out, centre, face), Some(1.0));
        assert_eq!(cut(face[0], face[1], face), None);
        assert_eq!(cut(centre + out, centre + out * 2., face), None);
        // Two ends a hair above a face are on one side of it, however small their product.
        let floor = [at(0.0, 0.0, 0.0), at(1.0, 0.0, 0.0), at(0.0, 1.0, 0.0)];
        assert_eq!(cut(at(0.2, 0.2, 1e-200), at(0.2, 0.2, 2e-200), floor), None);
        assert_eq!(
            cut(at(0.2, 0.2, 1e-200), at(0.2, 0.2, -1e-200), floor),
            Some(0.5)
        );
        assert_eq!(
            cut(
                centre + out + out.any_orthonormal_vector() * 9.,
                centre - out,
                face
            ),
            None
        );

        let line = |p: DVec3, q: DVec3| {
            Solid::new(Welded {
                points: vec![p, q],
                faces: Vec::new(),
                slivers: vec![[0, 1]],
            })
            .unwrap()
        };
        let eps = 1e-12;
        let deep = |sliver: &Solid, expected: f64| {
            sliver_depth(sliver, &solid, eps).is_some_and(|depth| (depth - expected).abs() < eps)
        };
        // In at y = -1, out at y = 1, both ends and the middle of the line outside.
        let through = line(at(0.5, -2.0, 0.0), at(0.5, 10.0, 0.0));
        assert!(deep(&through, 0.5));
        // One end inside: that end, deeper than the middle of the stretch that leads to it.
        let into = line(at(0.0, -3.0, 0.0), at(0.0, 0.0, 0.0));
        assert!(deep(&into, 1.0));
        let barely = line(at(0.0, -3.0, 0.0), at(0.0, -0.5, 0.0));
        assert!(deep(&barely, 0.5));
        // Wholly inside, along a face, past the solid, and against a sheet.
        let within = line(at(-0.5, 0.0, 0.0), at(0.5, 0.0, 0.0));
        assert!(deep(&within, 1.0));
        let along = line(at(-2.0, 1.0, 0.0), at(2.0, 1.0, 0.0));
        assert_eq!(sliver_depth(&along, &solid, eps), None);
        let past = line(at(-2.0, 1.5, 0.0), at(2.0, 1.5, 0.0));
        assert_eq!(sliver_depth(&past, &solid, eps), None);
        assert_eq!(sliver_depth(&through, &cube(true), eps), None);
        assert_eq!(sliver_depth(&solid, &solid, eps), None);
        // The measurement says so either way round.
        for (a, b) in [(&through, &solid), (&solid, &through)] {
            let (distance, _, _, hit) = measure(a, b);
            assert!((distance + 0.5).abs() < eps && hit, "{distance}");
        }
    }
    #[test]
    fn slivers_along_one_line_merge_into_the_segments_that_cover_them() {
        let points: Vec<DVec3> = [0.0, 1.0, 2.0, 3.0, 5.0, 6.0, 9.0]
            .iter()
            .map(|&t| DVec3::new(t, 2.0, -1.0))
            .collect();
        // Two runs with a gap between 3 and 5, and a point alone at 9: end to end, over
        // each other, back to front and a point within a run.
        let slivers = vec![[1, 0], [1, 2], [0, 3], [2, 2], [4, 5], [5, 4], [6, 6]];
        assert_eq!(merged(slivers, &points, 10.0), [[0, 3], [4, 5], [6, 6]]);
        assert_eq!(merged(vec![[3, 1]], &points, 10.0), [[3, 1]]);
        assert_eq!(
            merged(vec![[2, 2], [2, 2]], &points, 10.0),
            [[2, 2], [2, 2]]
        );
        // Off the line by a hair they are left as they are.
        let mut bent = points.clone();
        bent[2] += DVec3::new(0.0, 1e-9, 0.0);
        let slivers = vec![[0, 1], [1, 2], [2, 3]];
        assert_eq!(merged(slivers.clone(), &bent, 10.0), slivers);
        // A solid of slivers along one line measures as that line.
        let line = Solid::new(Welded {
            points,
            faces: vec![[0, 1, 2], [1, 2, 3]],
            slivers: vec![[4, 5], [3, 3]],
        })
        .unwrap();
        assert_eq!(line.slivers, [[0, 3], [4, 5]]);
    }
}
