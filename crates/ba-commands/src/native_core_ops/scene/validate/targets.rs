//! scene.validate `targets`: geometric support and light → subject evidence from evaluated
//! meshes.
//!
//! Read-only: the evaluated triangles and world matrices come from the engine's current
//! snapshot. Rays are cast against one object at a time, so coincident faces of two objects
//! (a box resting on a floor) are both seen: each ray takes the object's local space through
//! the inverse of its evaluated world matrix, and returns every intersection along it in one
//! BVH traversal (no re-casting past a hit, no epsilon); a hit's normal goes back to world
//! space by the inverse-transpose. Line-of-sight blockers are the first surface a ray meets
//! among the objects the camera sees in a render.
//!
//! Sampling is deterministic: fixed 9×9 grids, no randomness.

use super::{Enabled, tree_holds};
use crate::native_core_ops::geom::capture;
use crate::native_core_ops::support::{f64_param, not_found, round, validation};
use ba_blend::scene::{Light, Object};
use ba_core::dom::eval::EvaluatedMesh;
use ba_core::dom::{Kind as Datablock, NativeEngine};
use ba_core::engine_abi::CommandError;
use ba_scene_graph::Entity;
use serde_json::{Map, Value, json};
use std::collections::{BTreeMap, HashMap};
use std::rc::Rc;

type V3 = [f64; 3];

const GRID: usize = 9;
/// Rays cast down from the subject's lowest geometry (vertices within the band of its minimum
/// world z, and the centres of triangles wholly inside it), sampled evenly beyond this count.
const LOW_RAYS: usize = 256;
/// Triangles read per object per call. A read costs about 80 bytes per triangle while the call
/// runs (vertices, indices, BVH order and nodes), so 4M is about 320 MB for one object,
/// released when the call returns; a larger mesh is `unknown` (too_many_triangles) rather than
/// an unbounded allocation.
const MAX_TRIANGLES: usize = 4_000_000;
/// Geometry-nodes node types whose output can hold instances made from geometry that held
/// none: every node that builds instances, less the ones that only reorder, transform or
/// duplicate instances already in their input (a producer upstream is found), plus Bake and
/// simulation output, which replay stored geometry that may hold them. Convex Hull, Fill
/// Curve, Curve to Mesh and Curve to Points emit one instance per Grease Pencil layer. A tree
/// holding one (nested groups included) makes its object an instancer here even if a later
/// node realizes them: unknown, never partial.
const INSTANCE_NODES: [&str; 14] = [
    "GeometryNodeCollectionInfo",
    "GeometryNodeConvexHull",
    "GeometryNodeFillCurve",
    "GeometryNodeCurveToMesh",
    "GeometryNodeCurveToPoints",
    "GeometryNodeGeometryToInstance",
    "GeometryNodeGreasePencilToCurves",
    "GeometryNodeImportOBJ",
    "GeometryNodeInstanceOnPoints",
    "GeometryNodeObjectInfo",
    "GeometryNodeSplitToInstances",
    "GeometryNodeStringToCurves",
    "GeometryNodeBake",
    "GeometryNodeSimulationOutput",
];
/// Lowest geometry: the bottom 5% of the height of each connected part and of the whole subject.
const LOW_FRACTION: f64 = 0.05;
/// Light-linking, transmission and indirect light are never evaluated; see the result schema.
const DEFAULT_TOLERANCE: f64 = 0.001;
/// How far a line of sight toward a sun is followed.
const SUN_RANGE: f64 = 1e6;
fn sub(a: V3, b: V3) -> V3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
fn add(a: V3, b: V3) -> V3 {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}
fn mul(a: V3, s: f64) -> V3 {
    [a[0] * s, a[1] * s, a[2] * s]
}
fn dot(a: V3, b: V3) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
fn cross(a: V3, b: V3) -> V3 {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}
fn len(a: V3) -> f64 {
    dot(a, a).sqrt()
}
fn unit(a: V3) -> V3 {
    let l = len(a);
    if l > 0.0 { mul(a, 1.0 / l) } else { a }
}
fn angle_deg(a: V3, b: V3) -> f64 {
    let d = dot(unit(a), unit(b)).clamp(-1.0, 1.0);
    d.acos().to_degrees()
}
/// Six decimals; what is not a number reads as zero.
fn round6(x: f64) -> f64 {
    if x.is_finite() { round(x, 6) } else { 0.0 }
}
fn ratio(n: usize, of: usize) -> f64 {
    if of == 0 {
        0.0
    } else {
        round6(n as f64 / of as f64)
    }
}
/// Two unit vectors at right angles to `w` (and to each other).
fn basis(w: V3) -> (V3, V3) {
    let helper = if w[2].abs() < 0.9 {
        [0.0, 0.0, 1.0]
    } else {
        [1.0, 0.0, 0.0]
    };
    let u = unit(cross(helper, w));
    (u, cross(w, u))
}

/// An affine object matrix: `m[row][col]`, the linear part and translation, with its inverse.
#[derive(Clone, Copy)]
struct Affine {
    m: [[f64; 4]; 4],
    inv: [[f64; 3]; 3],
}

impl Affine {
    /// From a row-major matrix; None when it is not all numbers or its linear part cannot be
    /// inverted.
    fn from_rows(m: [[f64; 4]; 4]) -> Option<Self> {
        let l = |r: usize, c: usize| m[r][c];
        let det = l(0, 0) * (l(1, 1) * l(2, 2) - l(1, 2) * l(2, 1))
            - l(0, 1) * (l(1, 0) * l(2, 2) - l(1, 2) * l(2, 0))
            + l(0, 2) * (l(1, 0) * l(2, 1) - l(1, 1) * l(2, 0));
        let finite = m.iter().flatten().all(|v| v.is_finite());
        if !finite || !det.is_finite() || det.abs() < 1e-300 {
            return None;
        }
        // The adjugate over the determinant: entry (r, c) is the cofactor of (c, r).
        let inv: [[f64; 3]; 3] = std::array::from_fn(|r| {
            std::array::from_fn(|c| {
                let (r1, r2) = ((c + 1) % 3, (c + 2) % 3);
                let (c1, c2) = ((r + 1) % 3, (r + 2) % 3);
                (l(r1, c1) * l(r2, c2) - l(r1, c2) * l(r2, c1)) / det
            })
        });
        Some(Self { m, inv })
    }
    fn point(&self, p: V3) -> V3 {
        let m = &self.m;
        [
            m[0][0] * p[0] + m[0][1] * p[1] + m[0][2] * p[2] + m[0][3],
            m[1][0] * p[0] + m[1][1] * p[1] + m[1][2] * p[2] + m[1][3],
            m[2][0] * p[0] + m[2][1] * p[1] + m[2][2] * p[2] + m[2][3],
        ]
    }
    fn translation(&self) -> V3 {
        [self.m[0][3], self.m[1][3], self.m[2][3]]
    }
    /// The world direction of a local axis column (not normalized).
    fn axis(&self, c: usize) -> V3 {
        [self.m[0][c], self.m[1][c], self.m[2][c]]
    }
    fn inv_dir(&self, d: V3) -> V3 {
        let i = &self.inv;
        [
            i[0][0] * d[0] + i[0][1] * d[1] + i[0][2] * d[2],
            i[1][0] * d[0] + i[1][1] * d[1] + i[1][2] * d[2],
            i[2][0] * d[0] + i[2][1] * d[1] + i[2][2] * d[2],
        ]
    }
    fn inv_point(&self, p: V3) -> V3 {
        self.inv_dir(sub(p, self.translation()))
    }
    /// A local normal in world space: by the inverse-transpose of the linear part.
    fn normal(&self, n: V3) -> V3 {
        let i = &self.inv;
        unit([
            i[0][0] * n[0] + i[1][0] * n[1] + i[2][0] * n[2],
            i[0][1] * n[0] + i[1][1] * n[1] + i[2][1] * n[2],
            i[0][2] * n[0] + i[1][2] * n[1] + i[2][2] * n[2],
        ])
    }
}

/// One evaluated mesh object: local triangles with a BVH, and its world matrix.
struct Mesh {
    world: Affine,
    verts: Vec<[f32; 3]>,
    tris: Vec<[u32; 3]>,
    nodes: Vec<Node>,
    order: Vec<u32>,
    /// World-space bounds of the evaluated vertices.
    lo: V3,
    hi: V3,
}

struct Node {
    lo: V3,
    hi: V3,
    /// Leaf: first index into `order` and count; inner: left child (right = left + 1), count 0.
    first: u32,
    count: u32,
}

const LEAF: usize = 4;

/// One intersection: the world ray parameter (the direction's length is kept), the triangle, and
/// whether the ray enters the solid there (it meets the face's front: the winding normal faces
/// against the ray).
#[derive(Clone, Copy)]
struct Hit {
    t: f64,
    tri: u32,
    entering: bool,
}

/// Whether a ray's hits on one object can be read as entries and exits of a closed solid: an even
/// count, alternating enter, exit, enter, ... Open or non-manifold geometry along the ray, or
/// inverted normals, fail it.
fn closed(hits: &[Hit]) -> bool {
    hits.len().is_multiple_of(2)
        && hits
            .iter()
            .enumerate()
            .all(|(i, h)| h.entering == i.is_multiple_of(2))
}

impl Mesh {
    fn build(world: Affine, verts: Vec<[f32; 3]>, tris: Vec<[u32; 3]>) -> Self {
        // Bounds of the triangles only: loose vertices and edges are no surface.
        let mut used = vec![false; verts.len()];
        for t in &tris {
            for v in t {
                used[*v as usize] = true;
            }
        }
        let mut lo = [f64::INFINITY; 3];
        let mut hi = [f64::NEG_INFINITY; 3];
        for v in verts.iter().zip(&used).filter(|(_, u)| **u).map(|(v, _)| v) {
            let w = world.point([v[0] as f64, v[1] as f64, v[2] as f64]);
            for a in 0..3 {
                lo[a] = lo[a].min(w[a]);
                hi[a] = hi[a].max(w[a]);
            }
        }
        let mut mesh = Self {
            world,
            verts,
            order: (0..tris.len() as u32).collect(),
            tris,
            nodes: Vec::new(),
            lo,
            hi,
        };
        if !mesh.tris.is_empty() {
            let centroids: Vec<V3> = (0..mesh.tris.len()).map(|i| mesh.centroid(i)).collect();
            mesh.nodes.push(Node {
                lo: [0.0; 3],
                hi: [0.0; 3],
                first: 0,
                count: 0,
            });
            mesh.split(0, 0, mesh.tris.len(), &centroids);
        }
        mesh
    }
    fn vert(&self, i: u32) -> V3 {
        let v = self.verts[i as usize];
        [v[0] as f64, v[1] as f64, v[2] as f64]
    }
    fn corners(&self, tri: usize) -> [V3; 3] {
        let t = self.tris[tri];
        [self.vert(t[0]), self.vert(t[1]), self.vert(t[2])]
    }
    fn centroid(&self, tri: usize) -> V3 {
        let [a, b, c] = self.corners(tri);
        mul(add(add(a, b), c), 1.0 / 3.0)
    }
    /// Node `at` covers `order[first..end]`: its bounds, then a median split on its longest axis.
    fn split(&mut self, at: usize, first: usize, end: usize, centroids: &[V3]) {
        let mut lo = [f64::INFINITY; 3];
        let mut hi = [f64::NEG_INFINITY; 3];
        for &tri in &self.order[first..end] {
            for p in self.corners(tri as usize) {
                for a in 0..3 {
                    lo[a] = lo[a].min(p[a]);
                    hi[a] = hi[a].max(p[a]);
                }
            }
        }
        self.nodes[at].lo = lo;
        self.nodes[at].hi = hi;
        if end - first <= LEAF {
            self.nodes[at].first = first as u32;
            self.nodes[at].count = (end - first) as u32;
            return;
        }
        let ext = sub(hi, lo);
        let axis = (0..3)
            .max_by(|&a, &b| ext[a].total_cmp(&ext[b]))
            .unwrap_or(0);
        let mid = (first + end) / 2;
        self.order[first..end].select_nth_unstable_by(mid - first, |a, b| {
            centroids[*a as usize][axis].total_cmp(&centroids[*b as usize][axis])
        });
        let left = self.nodes.len();
        self.nodes.push(Node {
            lo: [0.0; 3],
            hi: [0.0; 3],
            first: 0,
            count: 0,
        });
        self.nodes.push(Node {
            lo: [0.0; 3],
            hi: [0.0; 3],
            first: 0,
            count: 0,
        });
        self.nodes[at].first = left as u32;
        self.nodes[at].count = 0;
        self.split(left, first, mid, centroids);
        self.split(left + 1, mid, end, centroids);
    }

    /// Every intersection of the world ray `o + t·d` (0 ≤ t ≤ t_max) with this object, sorted by
    /// t. Both faces count. Hits at one t facing the same way are one (a ray along an edge or
    /// through a vertex meets several triangles there).
    fn hits(&self, o: V3, d: V3, t_max: f64) -> Vec<Hit> {
        let mut out = Vec::new();
        if self.nodes.is_empty() {
            return out;
        }
        let (lo, ld) = (self.world.inv_point(o), self.world.inv_dir(d));
        let inv = [1.0 / ld[0], 1.0 / ld[1], 1.0 / ld[2]];
        let mut stack = vec![0usize];
        while let Some(at) = stack.pop() {
            let n = &self.nodes[at];
            if !slab(lo, inv, n.lo, n.hi, t_max) {
                continue;
            }
            if n.count == 0 {
                stack.push(n.first as usize);
                stack.push(n.first as usize + 1);
                continue;
            }
            for &tri in &self.order[n.first as usize..(n.first + n.count) as usize] {
                let corners = self.corners(tri as usize);
                if let Some(t) = intersect(lo, ld, corners)
                    && t <= t_max
                {
                    // In local space: n_w · d_w = (M⁻ᵀ n) · (M d_l) = n · d_l.
                    let [a, b, c] = corners;
                    let entering = dot(cross(sub(b, a), sub(c, a)), ld) < 0.0;
                    out.push(Hit { t, tri, entering });
                }
            }
        }
        out.sort_by(|a, b| a.t.total_cmp(&b.t));
        let eps = 1e-9 * t_max.max(1.0);
        out.dedup_by(|b, a| b.entering == a.entering && (b.t - a.t).abs() <= eps);
        out
    }

    /// A hit's world normal (the triangle's, by winding, through the inverse-transpose).
    fn normal(&self, tri: u32) -> V3 {
        let [a, b, c] = self.corners(tri as usize);
        self.world.normal(cross(sub(b, a), sub(c, a)))
    }

    /// XY of the subject's lowest geometry, from its triangles only (loose vertices and edges
    /// are no surface): in the whole subject and in each connected part, every triangle vertex
    /// within the bottom LOW_FRACTION of that part's height (at least `min_band`) and the centre
    /// of every triangle wholly inside it. Each group gets an even share of the LOW_RAYS, sampled
    /// evenly within it, so one low feature never crowds out another.
    fn low_points(&self, min_band: f64) -> Vec<[f64; 2]> {
        let world: Vec<V3> = (0..self.verts.len() as u32)
            .map(|i| self.world.point(self.vert(i)))
            .collect();
        // Connected parts: union-find over the triangles' vertices.
        let mut parent: Vec<u32> = (0..self.verts.len() as u32).collect();
        fn find(parent: &mut [u32], mut v: u32) -> u32 {
            while parent[v as usize] != v {
                parent[v as usize] = parent[parent[v as usize] as usize];
                v = parent[v as usize];
            }
            v
        }
        for t in &self.tris {
            for e in [(t[0], t[1]), (t[1], t[2])] {
                let (a, b) = (find(&mut parent, e.0), find(&mut parent, e.1));
                parent[a.max(b) as usize] = a.min(b);
            }
        }
        let part_of: Vec<u32> = self.tris.iter().map(|t| find(&mut parent, t[0])).collect();
        let mut ranges: BTreeMap<u32, (f64, f64)> = BTreeMap::new();
        for (t, part) in self.tris.iter().zip(&part_of) {
            let r = ranges
                .entry(*part)
                .or_insert((f64::INFINITY, f64::NEG_INFINITY));
            for v in t {
                r.0 = r.0.min(world[*v as usize][2]);
                r.1 = r.1.max(world[*v as usize][2]);
            }
        }
        let band = |(lo, hi): (f64, f64)| lo + min_band.max(LOW_FRACTION * (hi - lo));
        let whole = band((self.lo[2], self.hi[2]));
        // Group 0 is the whole subject; then one per connected part, in vertex order.
        let index: BTreeMap<u32, usize> = ranges
            .keys()
            .enumerate()
            .map(|(i, p)| (*p, i + 1))
            .collect();
        let mut groups: Vec<Vec<[f64; 2]>> = vec![Vec::new(); ranges.len() + 1];
        for (t, part) in self.tris.iter().zip(&part_of) {
            let c = t.map(|i| world[i as usize]);
            for (g, limit) in [(0, whole), (index[part], band(ranges[part]))] {
                let low = |p: &V3| p[2] <= limit;
                groups[g].extend(c.iter().filter(|p| low(p)).map(|p| [p[0], p[1]]));
                if c.iter().all(low) {
                    let m = mul(add(add(c[0], c[1]), c[2]), 1.0 / 3.0);
                    groups[g].push([m[0], m[1]]);
                }
            }
        }
        let key = |p: &[f64; 2]| (p[0].to_bits(), p[1].to_bits());
        let quota = (LOW_RAYS / groups.len()).max(1);
        let mut taken = std::collections::BTreeSet::new();
        let mut points = Vec::new();
        for mut group in groups {
            let mut own = std::collections::BTreeSet::new();
            group.retain(|p| own.insert(key(p)));
            let n = group.len();
            let share = (0..n.min(quota)).map(|k| group[k * n / n.min(quota)]);
            points.extend(share.filter(|p| taken.insert(key(p))));
        }
        if points.len() > LOW_RAYS {
            let n = points.len();
            points = (0..LOW_RAYS).map(|k| points[k * n / LOW_RAYS]).collect();
        }
        points
    }

    fn corners_world(&self) -> [V3; 8] {
        let (l, h) = (self.lo, self.hi);
        let mut out = [[0.0; 3]; 8];
        for (i, c) in out.iter_mut().enumerate() {
            *c = [
                if i & 1 == 0 { l[0] } else { h[0] },
                if i & 2 == 0 { l[1] } else { h[1] },
                if i & 4 == 0 { l[2] } else { h[2] },
            ];
        }
        out
    }
    fn center(&self) -> V3 {
        mul(add(self.lo, self.hi), 0.5)
    }
    fn diag(&self) -> f64 {
        len(sub(self.hi, self.lo))
    }
}

fn slab(o: V3, inv: V3, lo: V3, hi: V3, t_max: f64) -> bool {
    let (mut t0, mut t1) = (0.0f64, t_max);
    for a in 0..3 {
        let (mut ta, mut tb) = ((lo[a] - o[a]) * inv[a], (hi[a] - o[a]) * inv[a]);
        if ta > tb {
            std::mem::swap(&mut ta, &mut tb);
        }
        // NaN (a zero direction component on the box face) keeps the interval as it is.
        if ta > t0 {
            t0 = ta;
        }
        if tb < t1 {
            t1 = tb;
        }
        if t0 > t1 {
            return false;
        }
    }
    true
}

/// Möller–Trumbore, two-sided, edges inclusive.
fn intersect(o: V3, d: V3, [a, b, c]: [V3; 3]) -> Option<f64> {
    let (e1, e2) = (sub(b, a), sub(c, a));
    let p = cross(d, e2);
    let det = dot(e1, p);
    if det.abs() <= 1e-15 * len(e1) * len(e2) * len(d) {
        return None;
    }
    let inv = 1.0 / det;
    let s = sub(o, a);
    let u = dot(s, p) * inv;
    const SLACK: f64 = 1e-9;
    if !(-SLACK..=1.0 + SLACK).contains(&u) {
        return None;
    }
    let q = cross(s, e1);
    let v = dot(d, q) * inv;
    if v < -SLACK || u + v > 1.0 + SLACK {
        return None;
    }
    let t = dot(e2, q) * inv;
    (t >= 0.0).then_some(t)
}

// ---- evaluated reads ----

/// What one named object is, for the targets.
enum Eval {
    Mesh(Box<Mesh>),
    Light { world: Affine, data: Box<Light> },
    Other(&'static str),
}

/// A light setting as a number: one a file holds as something else is zero.
fn setting(value: f32) -> f64 {
    let value = f64::from(value);
    if value.is_finite() { value } else { 0.0 }
}

/// Its evaluated triangles with a BVH, or why it has no surface to measure.
fn read_mesh(evaluated: EvaluatedMesh) -> Result<Mesh, &'static str> {
    let t = evaluated.transform;
    let mut m = [[0.0; 4]; 4];
    for (r, row) in m.iter_mut().take(3).enumerate() {
        for (c, cell) in row.iter_mut().enumerate() {
            *cell = f64::from(t[r * 4 + c]);
        }
    }
    m[3][3] = 1.0;
    let world = Affine::from_rows(m).ok_or("not_evaluated")?;
    let count = evaluated.positions.len();
    // Triangles index vertices with 32 bits.
    if evaluated.triangles.len() > MAX_TRIANGLES || u32::try_from(count).is_err() {
        return Err("too_many_triangles");
    }
    let tris: Vec<[u32; 3]> = evaluated
        .triangles
        .into_iter()
        .filter(|t| t.iter().all(|v| (*v as usize) < count))
        .collect();
    if tris.is_empty() {
        return Err("no_triangles");
    }
    // A vertex that is not a number, or one the matrix throws out of range, leaves no
    // surface to cast rays at.
    if !evaluated.positions.iter().flatten().all(|v| v.is_finite()) {
        return Err("not_evaluated");
    }
    let mesh = Mesh::build(world, evaluated.positions, tris);
    if !mesh.lo.iter().chain(&mesh.hi).all(|v| v.is_finite()) {
        return Err("not_evaluated");
    }
    Ok(mesh)
}

struct Reader<'a> {
    engine: &'a NativeEngine,
    /// What the view layer lets renders and viewports reach.
    enabled: &'a Enabled,
    cache: BTreeMap<String, Rc<Eval>>,
    /// Every surface the camera sees in a render, built for the first light target.
    blockers: Option<Vec<(String, Mesh)>>,
}

impl<'a> Reader<'a> {
    fn new(engine: &'a NativeEngine, enabled: &'a Enabled) -> Self {
        Self {
            engine,
            enabled,
            cache: BTreeMap::new(),
            blockers: None,
        }
    }

    fn original(&self, name: &str) -> Option<Object> {
        let handle = self.engine.find(Datablock::Object, name).ok()?;
        self.engine.document().object(handle.old())
    }

    fn get(&mut self, name: &str) -> Rc<Eval> {
        if let Some(hit) = self.cache.get(name) {
            return hit.clone();
        }
        let eval = Rc::new(self.read(name));
        self.cache.insert(name.to_string(), eval.clone());
        eval
    }

    fn read(&self, name: &str) -> Eval {
        let Some(object) = self.original(name) else {
            return Eval::Other("not_evaluated");
        };
        // What does not render takes no part: as subject, support or light it is unknown, and
        // it is never a blocker.
        let renders = !object.hide_render && self.enabled.render.contains(&object.old);
        if matches!(object.kind.as_str(), "LIGHT" | "MESH") && !renders {
            return Eval::Other("not_rendered");
        }
        match object.kind.as_str() {
            "LIGHT" => {
                let file = self.engine.document();
                let Some(data) = file.lights().find(|light| light.old == object.data) else {
                    return Eval::Other("not_a_mesh");
                };
                // A type no light has shines in no known way.
                if !matches!(data.kind.as_str(), "POINT" | "SUN" | "SPOT" | "AREA") {
                    return Eval::Other("not_evaluated");
                }
                // A light scaled to nothing has no direction to shine in.
                let world = capture::object(self.engine, name)
                    .ok()
                    .and_then(|info| Affine::from_rows(info.matrix_world));
                match world {
                    Some(world) => Eval::Light {
                        world,
                        data: Box::new(data),
                    },
                    None => Eval::Other("not_evaluated"),
                }
            }
            "MESH" => {
                let Ok(evaluated) = self.engine.evaluated_mesh_named(name) else {
                    return Eval::Other(if self.has_faces(&object) {
                        "not_evaluated"
                    } else {
                        "no_triangles"
                    });
                };
                if evaluated.flags & Entity::AUTHORED_HIDDEN != 0 {
                    return Eval::Other("not_rendered");
                }
                // Objects hidden in the viewport are not evaluated for it, and one scaled to
                // nothing has no surface.
                let shown = !object.hide_viewport && self.enabled.viewport.contains(&object.old);
                if !shown || evaluated.visibility == 0 {
                    return Eval::Other("not_evaluated");
                }
                // Its own mesh is not all of it: never a partial measurement.
                if self.instances(&object) {
                    return Eval::Other("instances");
                }
                read_mesh(evaluated).map_or_else(Eval::Other, |m| Eval::Mesh(Box::new(m)))
            }
            _ => Eval::Other("not_a_mesh"),
        }
    }

    fn has_faces(&self, object: &Object) -> bool {
        self.engine
            .document()
            .mesh(object.data)
            .is_ok_and(|mesh| mesh.face_count() > 0)
    }

    /// Whether the object emits instances: by vertices, faces, a collection or particles, or
    /// by an enabled (viewport) geometry-nodes modifier whose tree holds an INSTANCE_NODES
    /// node.
    fn instances(&self, object: &Object) -> bool {
        const INSTANCER: i16 = (1 << 4) | (1 << 8) | (1 << 9) | (1 << 11);
        const VIEWPORT: i64 = 1;
        if object.transflag & INSTANCER != 0 {
            return true;
        }
        self.engine.document().get(object.old).is_some_and(|raw| {
            raw.list("modifiers").any(|modifier| {
                modifier.ty() == "NodesModifierData"
                    && modifier.int("modifier.mode") & VIEWPORT != 0
                    && modifier
                        .follow("node_group")
                        .is_some_and(|tree| tree_holds(tree, &INSTANCE_NODES))
            })
        })
    }

    /// Light linking is not evaluated: whether the light names a receiver or blocker
    /// collection.
    fn light_linked(&self, light: &str) -> bool {
        self.original(light)
            .and_then(|object| self.engine.document().get(object.old))
            .and_then(|raw| raw.follow("light_linking"))
            .is_some_and(|linking| {
                linking.ptr("receiver_collection") != 0 || linking.ptr("blocker_collection") != 0
            })
    }

    /// The first surface the camera sees in a render along the ray `o + t·d` within `reach`:
    /// its object and distance.
    fn first_seen(&mut self, o: V3, d: V3, reach: f64) -> Option<(&str, f64)> {
        const CAMERA: u32 = 1;
        let (engine, enabled) = (self.engine, self.enabled);
        let blockers = self.blockers.get_or_insert_with(|| {
            let mut objects: HashMap<&str, u64> = HashMap::new();
            for object in engine.document().ids("OB") {
                objects.entry(object.id_name()).or_insert(object.old());
            }
            let renders = |name: &str| {
                objects
                    .get(name)
                    .is_some_and(|object| enabled.render.contains(object))
            };
            engine
                .evaluated_meshes()
                .unwrap_or_default()
                .into_iter()
                .filter(|mesh| mesh.visibility & CAMERA != 0 && renders(&mesh.name))
                .filter_map(|mesh| {
                    let name = mesh.name.clone();
                    read_mesh(mesh).ok().map(|mesh| (name, mesh))
                })
                .collect()
        });
        blockers
            .iter()
            .filter_map(|(name, mesh)| {
                let hit = mesh.hits(o, d, reach).first().map(|hit| hit.t)?;
                Some((name.as_str(), hit))
            })
            .min_by(|a, b| a.1.total_cmp(&b.1))
    }
}

// ---- the targets ----
/// One parsed `targets` item.
struct Target {
    subject: String,
    kind: Kind,
}
enum Kind {
    Support { support: String, tolerance: f64 },
    Light(String),
}

fn invalid(index: usize, message: &str) -> CommandError {
    validation(format!("params.targets[{index}]: {message}"))
        .with_hint("Each target is {subject, support[, tolerance]} or {subject, light}.")
}

fn parse(params: &Value) -> Result<Vec<Target>, CommandError> {
    let Some(items) = params.get("targets").and_then(Value::as_array) else {
        return Ok(Vec::new());
    };
    let mut out = Vec::with_capacity(items.len());
    for (index, t) in items.iter().enumerate() {
        let s = |k: &str| t.get(k).and_then(Value::as_str).map(str::to_string);
        let subject = s("subject").ok_or_else(|| invalid(index, "subject is required"))?;
        let kind = match (s("support"), s("light")) {
            (Some(support), None) => Kind::Support {
                support,
                tolerance: f64_param(t, "tolerance").unwrap_or(DEFAULT_TOLERANCE),
            },
            (None, Some(light)) if t.get("tolerance").is_none() => Kind::Light(light),
            (None, Some(_)) => return Err(invalid(index, "tolerance applies to support only")),
            _ => return Err(invalid(index, "give exactly one of support or light")),
        };
        out.push(Target { subject, kind });
    }
    Ok(out)
}

/// The evidence for every target, in order, and the issues it raises. No targets, no work.
pub(super) fn evaluate(
    engine: &NativeEngine,
    enabled: &Enabled,
    params: &Value,
) -> Result<(Vec<Value>, Vec<Value>), CommandError> {
    let targets = parse(params)?;
    if targets.is_empty() {
        return Ok((Vec::new(), Vec::new()));
    }
    let mut reader = Reader::new(engine, enabled);
    for (index, t) in targets.iter().enumerate() {
        let names = match &t.kind {
            Kind::Support { support, .. } => [&t.subject, support],
            Kind::Light(light) => [&t.subject, light],
        };
        for name in names {
            if reader.original(name).is_none() {
                return Err(not_found(format!(
                    "params.targets[{index}]: no object named '{name}'"
                )));
            }
        }
        if let Kind::Light(light) = &t.kind
            && reader.original(light).is_none_or(|ob| ob.kind != "LIGHT")
        {
            return Err(invalid(index, &format!("'{light}' is not a LIGHT object")));
        }
    }
    let mut entries = Vec::new();
    let mut issues = Vec::new();
    for t in &targets {
        let entry = match &t.kind {
            Kind::Support { support, tolerance } => {
                support_entry(&mut reader, &t.subject, support, *tolerance)
            }
            Kind::Light(light) => light_entry(&mut reader, &t.subject, light),
        };
        raise(&entry, &mut issues);
        entries.push(entry);
    }
    Ok((entries, issues))
}
fn unknown(mut entry: Map<String, Value>, reasons: Vec<String>) -> Value {
    entry.insert("state".into(), json!("unknown"));
    entry.insert("reasons".into(), json!(reasons));
    Value::Object(entry)
}

fn support_entry(reader: &mut Reader<'_>, subject: &str, support: &str, tolerance: f64) -> Value {
    let mut entry = Map::new();
    entry.insert("subject".into(), json!(subject));
    entry.insert("support".into(), json!(support));
    entry.insert("tolerance".into(), json!(tolerance));
    let (s, b) = (reader.get(subject), reader.get(support));
    let mut reasons = Vec::new();
    for (role, eval) in [("subject", &s), ("support", &b)] {
        match eval.as_ref() {
            Eval::Mesh(_) => {}
            Eval::Light { .. } => reasons.push(format!("{role}:not_a_mesh")),
            Eval::Other(why) => reasons.push(format!("{role}:{why}")),
        }
    }
    let (Eval::Mesh(s), Eval::Mesh(b)) = (s.as_ref(), b.as_ref()) else {
        return unknown(entry, reasons);
    };
    // Rays straight down (world −Z): a 9×9 grid of cell centres over the subject's world XY
    // bounds, and one from each point of its lowest geometry, which thin legs and pins are.
    let top = s.hi[2].max(b.hi[2]) + 1.0 + 0.01 * s.diag();
    let t_max = top - (s.lo[2].min(b.lo[2]) - 1.0);
    let (cx, cy) = (
        (s.hi[0] - s.lo[0]) / GRID as f64,
        (s.hi[1] - s.lo[1]) / GRID as f64,
    );
    let mut rays: Vec<[f64; 2]> = (0..GRID * GRID)
        .map(|k| {
            let (i, j) = (k / GRID, k % GRID);
            [
                s.lo[0] + (i as f64 + 0.5) * cx,
                s.lo[1] + (j as f64 + 0.5) * cy,
            ]
        })
        .collect();
    let band = tolerance.max(1e-3 * s.diag());
    rays.extend(s.low_points(band));
    let down = [0.0, 0.0, -1.0];
    let mut clearances = Vec::new();
    let (mut samples, mut low_samples) = (0usize, 0usize);
    let (mut open_subject, mut open_support, mut inside_support) = (0usize, 0usize, 0usize);
    for (k, [x, y]) in rays.into_iter().enumerate() {
        let o = [x, y, top];
        let subject_hits = s.hits(o, down, t_max);
        // The subject's top and bottom surfaces on this ray: its first and last intersections.
        let (Some(first), Some(last)) = (subject_hits.first(), subject_hits.last()) else {
            continue;
        };
        let (t_top, t_bottom) = (first.t, last.t);
        samples += 1;
        if k >= GRID * GRID {
            low_samples += 1;
        }
        // An odd count (a cup's bottom with no lid, an open tube) has no exit to pair with.
        if !subject_hits.len().is_multiple_of(2) {
            open_subject += 1;
            continue;
        }
        let support_hits = b.hits(o, down, t_max);
        let above = support_hits.iter().filter(|h| h.t < t_top).count();
        if above > 0 {
            // Support above the subject's top: inside it when an odd number of its surfaces lie
            // above, which reads only on a closed, outward-facing support along this ray.
            if !closed(&support_hits) {
                open_support += 1;
                continue;
            }
            if !above.is_multiple_of(2) {
                // The subject's top is inside the support. A support surface between its top and
                // bottom crosses it: a penetration from there. With none, a hollow shell (a room
                // made of an outward-facing box, standing on its floor's inner face) and a solid
                // block around the subject look the same along the ray: no measurement.
                match support_hits.iter().find(|h| h.t >= t_top && h.t < t_bottom) {
                    Some(h) => clearances.push(h.t - t_bottom),
                    None => inside_support += 1,
                }
                continue;
            }
        }
        // A support surface between the subject's top and bottom is inside it (depth from the
        // highest such surface); otherwise the nearest one at or below its bottom. A closed
        // support wholly above the subject (a ceiling, a shelf) takes no part.
        let support_hits = distances(support_hits);
        let inside = support_hits.iter().find(|t| **t >= t_top && **t < t_bottom);
        let below = support_hits.iter().find(|t| **t >= t_bottom);
        if let Some(t) = inside.or(below) {
            clearances.push(t - t_bottom);
        }
    }
    let unpaired = open_subject + open_support;
    entry.insert("unpaired".into(), json!(unpaired));
    entry.insert("inside_support".into(), json!(inside_support));
    if inside_support > 0 && clearances.is_empty() {
        if open_subject > 0 {
            reasons.push("subject:open_mesh".into());
        }
        if open_support > 0 {
            reasons.push("support:open_mesh".into());
        }
        reasons.push("support:inside_support".into());
        entry.insert("samples".into(), json!(samples));
        entry.insert("low_samples".into(), json!(low_samples));
        return unknown(entry, reasons);
    }
    if samples > 0 && unpaired == samples {
        if open_subject > 0 {
            reasons.push("subject:open_mesh".into());
        }
        if open_support > 0 {
            reasons.push("support:open_mesh".into());
        }
        entry.insert("samples".into(), json!(samples));
        entry.insert("low_samples".into(), json!(low_samples));
        return unknown(entry, reasons);
    }
    entry.insert("samples".into(), json!(samples));
    entry.insert("low_samples".into(), json!(low_samples));
    entry.insert("support_hits".into(), json!(clearances.len()));
    entry.insert(
        "support_hit_ratio".into(),
        json!(ratio(clearances.len(), samples - unpaired - inside_support)),
    );
    entry.insert("cell".into(), json!(round6(cx.max(cy))));
    if samples == 0 {
        reasons.push("subject:no_rays_hit".into());
        return unknown(entry, reasons);
    }
    let Some(min) = clearances.iter().copied().reduce(f64::min) else {
        reasons.push("support_not_below".into());
        return unknown(entry, reasons);
    };
    let contact = clearances.iter().filter(|d| d.abs() <= tolerance).count();
    let state = if min.abs() <= tolerance {
        "resting"
    } else if min > 0.0 {
        "floating"
    } else {
        "penetrating"
    };
    entry.insert("state".into(), json!(state));
    entry.insert("clearance".into(), json!(round6(min)));
    entry.insert("penetration".into(), json!(round6((-min).max(0.0))));
    entry.insert(
        "contact_ratio".into(),
        json!(ratio(contact, clearances.len())),
    );
    Value::Object(entry)
}

/// The ray parameters of hits, in order.
fn distances(hits: Vec<Hit>) -> Vec<f64> {
    hits.into_iter().map(|h| h.t).collect()
}

/// A subject sample: a point on its light-facing surface and the world normal there.
struct Sample {
    p: V3,
    n: V3,
}

fn light_entry(reader: &mut Reader<'_>, subject: &str, light: &str) -> Value {
    let mut entry = Map::new();
    entry.insert("subject".into(), json!(subject));
    entry.insert("light".into(), json!(light));
    let mut reasons = Vec::new();
    // Light linking is not evaluated: a linked light gets the reason, whatever else it shows.
    if reader.light_linked(light) {
        reasons.push("light_linking".to_string());
    }
    let (s, l) = (reader.get(subject), reader.get(light));
    let s = match s.as_ref() {
        Eval::Mesh(m) => Some(m),
        Eval::Light { .. } => {
            reasons.push("subject:not_a_mesh".into());
            None
        }
        Eval::Other(why) => {
            reasons.push(format!("subject:{why}"));
            None
        }
    };
    let lw = match l.as_ref() {
        Eval::Light { world, data } => Some((*world, data)),
        Eval::Other(why) => {
            reasons.push(format!("light:{why}"));
            None
        }
        Eval::Mesh(_) => None,
    };
    let (Some(s), Some((lw, data))) = (s, lw) else {
        return unknown(entry, reasons);
    };
    let kind = data.kind.as_str();
    entry.insert("type".into(), json!(kind));
    // Blender lights emit along their local −Z.
    let emit = unit(mul(lw.axis(2), -1.0));
    let pos = lw.translation();
    let corners = s.corners_world();
    let center = s.center();
    let reach = s.diag() + 1.0;
    let mut samples: Vec<Sample> = Vec::new();
    let sun = kind == "SUN";
    let from_point = |dir: V3, origin: V3, t_max: f64, samples: &mut Vec<Sample>| {
        if let Some(h) = s.hits(origin, dir, t_max).first() {
            samples.push(Sample {
                p: add(origin, mul(dir, h.t)),
                n: s.normal(h.tri),
            });
        }
    };
    let grid = |w: V3| {
        let (u, v) = basis(w);
        let (mut a0, mut a1, mut b0, mut b1) = (f64::MAX, f64::MIN, f64::MAX, f64::MIN);
        for c in corners {
            let q = sub(c, center);
            (a0, a1) = (a0.min(dot(q, u)), a1.max(dot(q, u)));
            (b0, b1) = (b0.min(dot(q, v)), b1.max(dot(q, v)));
        }
        let mut points = Vec::with_capacity(GRID * GRID);
        for i in 0..GRID {
            for j in 0..GRID {
                let a = a0 + (i as f64 + 0.5) * (a1 - a0) / GRID as f64;
                let b = b0 + (j as f64 + 0.5) * (b1 - b0) / GRID as f64;
                points.push(add(center, add(mul(u, a), mul(v, b))));
            }
        }
        points
    };
    if sun {
        // Parallel rays along the sun's direction: its location never matters.
        for target in grid(emit) {
            from_point(
                emit,
                sub(target, mul(emit, reach)),
                2.0 * reach,
                &mut samples,
            );
        }
    } else {
        let inside = (0..3).all(|a| pos[a] >= s.lo[a] && pos[a] <= s.hi[a]);
        if inside {
            reasons.push("light_inside_subject".into());
            return unknown(entry, reasons);
        }
        for target in grid(unit(sub(center, pos))) {
            let to = sub(target, pos);
            from_point(unit(to), pos, len(to) + reach, &mut samples);
        }
    }
    entry.insert("samples".into(), json!(samples.len()));
    if samples.is_empty() {
        reasons.push("subject:no_rays_hit".into());
        return unknown(entry, reasons);
    }
    // Line of sight, from each sample back toward the light: the first render-visible surface.
    let eps = 1e-5 * reach.max(1.0);
    let mut blocked: BTreeMap<String, usize> = BTreeMap::new();
    for p in &samples {
        let to_light = sub(pos, p.p);
        let back = if sun { mul(emit, -1.0) } else { unit(to_light) };
        // A sun is beyond everything: any surface on the way blocks it.
        let range = if sun { SUN_RANGE } else { len(to_light) };
        let Some((name, distance)) = reader.first_seen(add(p.p, mul(back, eps)), back, range)
        else {
            continue;
        };
        let before_light = sun || distance < len(to_light) - 2.0 * eps;
        if name != subject && before_light {
            *blocked.entry(name.to_string()).or_default() += 1;
        }
    }
    let n = samples.len();
    let blocked_count: usize = blocked.values().sum();
    entry.insert("unblocked_ratio".into(), json!(ratio(n - blocked_count, n)));
    let mut blockers: Vec<(String, usize)> = blocked.into_iter().collect();
    blockers.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    let blockers: Vec<Value> = blockers
        .into_iter()
        .map(|(name, count)| {
            let mut b = json!({"name": name, "ratio": ratio(count, n)});
            if reader
                .original(&name)
                .is_some_and(|ob| ob.visibility.hide_shadow)
            {
                b["visible_shadow"] = json!(false);
            }
            b
        })
        .collect();
    entry.insert("blockers".into(), json!(blockers));
    match kind {
        "SPOT" => {
            // A spot scaled unevenly across its axis has an elliptical cone, which this round
            // cone model does not measure: the evidence stands, the state is unknown.
            let (sx, sy) = (len(lw.axis(0)), len(lw.axis(1)));
            if (sx - sy).abs() > 1e-6 * sx.max(sy) {
                reasons.push("spot_non_uniform_scale".into());
            }
            let half = setting(data.spot_size) / 2.0;
            let blend = setting(data.spot_blend);
            let cos_half = half.cos();
            // Blender's spot falloff: full inside cos ≥ cos_half + (1 − cos_half)·blend.
            let full_cos = cos_half + (1.0 - cos_half) * blend;
            let cos_of = |p: &Sample| dot(emit, unit(sub(p.p, pos)));
            let inside = samples.iter().filter(|p| cos_of(p) >= cos_half).count();
            let full = samples.iter().filter(|p| cos_of(p) >= full_cos).count();
            let to_center = sub(center, pos);
            let radius = corners
                .iter()
                .map(|c| angle_deg(sub(*c, pos), to_center))
                .fold(0.0, f64::max);
            entry.insert(
                "cone_half_angle_deg".into(),
                json!(round6(half.to_degrees())),
            );
            entry.insert("blend".into(), json!(round6(blend)));
            entry.insert(
                "axis_to_subject_deg".into(),
                json!(round6(angle_deg(emit, to_center))),
            );
            entry.insert("subject_angular_radius_deg".into(), json!(round6(radius)));
            entry.insert("in_cone_ratio".into(), json!(ratio(inside, n)));
            entry.insert("full_ratio".into(), json!(ratio(full, n)));
        }
        "AREA" => {
            let facing = samples
                .iter()
                .filter(|p| dot(emit, sub(p.p, pos)) > 0.0)
                .count();
            let spread = setting(data.area_spread);
            let in_spread = samples
                .iter()
                .filter(|p| angle_deg(emit, sub(p.p, pos)) <= spread.to_degrees() / 2.0)
                .count();
            let side = match facing {
                0 => "back",
                f if f == n => "front",
                _ => "mixed",
            };
            entry.insert("emitting_side".into(), json!(side));
            entry.insert("facing_ratio".into(), json!(ratio(facing, n)));
            entry.insert(
                "angle_to_subject_deg".into(),
                json!(round6(angle_deg(emit, sub(center, pos)))),
            );
            entry.insert("spread_deg".into(), json!(round6(spread.to_degrees())));
            entry.insert("in_spread_ratio".into(), json!(ratio(in_spread, n)));
        }
        "SUN" => {
            let toward = mul(emit, -1.0);
            let facing = samples.iter().filter(|p| dot(p.n, toward) > 0.0).count();
            let incidence: Vec<f64> = samples.iter().map(|p| angle_deg(p.n, toward)).collect();
            let mean = incidence.iter().sum::<f64>() / n as f64;
            entry.insert("direction".into(), json!(emit.map(round6)));
            entry.insert(
                "elevation_deg".into(),
                json!(round6(toward[2].clamp(-1.0, 1.0).asin().to_degrees())),
            );
            entry.insert("facing_ratio".into(), json!(ratio(facing, n)));
            entry.insert(
                "incidence_deg".into(),
                json!({
                    "min": round6(incidence.iter().copied().fold(f64::MAX, f64::min)),
                    "mean": round6(mean),
                    "max": round6(incidence.iter().copied().fold(f64::MIN, f64::max)),
                }),
            );
        }
        _ => {}
    }
    if reasons.is_empty() {
        entry.insert("state".into(), json!("measured"));
    } else {
        entry.insert("state".into(), json!("unknown"));
        entry.insert("reasons".into(), json!(reasons));
    }
    Value::Object(entry)
}

/// Warnings for clear geometric contradictions only; an unknown target is an info issue.
fn raise(entry: &Value, issues: &mut Vec<Value>) {
    let subject = entry["subject"].as_str().unwrap_or_default();
    let mut push = |severity: &str, code: &str, message: String| {
        issues.push(
            json!({"severity": severity, "code": code, "object": subject, "message": message}),
        );
    };
    let state = entry["state"].as_str().unwrap_or_default();
    if state == "unknown" {
        let reasons: Vec<&str> = entry["reasons"]
            .as_array()
            .into_iter()
            .flatten()
            .filter_map(Value::as_str)
            .collect();
        push(
            "info",
            "target_unknown",
            format!("Target on '{subject}' is unknown: {}", reasons.join(", ")),
        );
    }
    if let Some(support) = entry["support"].as_str() {
        match state {
            "floating" => push(
                "warning",
                "support_gap",
                format!(
                    "'{subject}' floats {} above '{support}'",
                    entry["clearance"]
                ),
            ),
            "penetrating" => push(
                "warning",
                "support_penetration",
                format!(
                    "'{subject}' sinks {} into '{support}'",
                    entry["penetration"]
                ),
            ),
            _ => {}
        }
        return;
    }
    let light = entry["light"].as_str().unwrap_or_default();
    if entry["in_cone_ratio"] == json!(0.0) {
        push(
            "warning",
            "light_misses_subject",
            format!("Spot '{light}' cone covers none of '{subject}'"),
        );
    }
    if entry["emitting_side"] == "back" {
        push(
            "warning",
            "light_faces_away",
            format!("Area light '{light}' faces away from '{subject}'"),
        );
    }
    if entry["unblocked_ratio"] == json!(0.0) {
        push(
            "warning",
            "light_blocked",
            format!("Every sampled line from '{light}' to '{subject}' is blocked"),
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// One triangle in the XY plane, as an evaluated mesh at the origin.
    fn triangle() -> EvaluatedMesh {
        EvaluatedMesh {
            entity: [1; 16],
            name: "Tri".into(),
            geometry: [2; 16],
            visibility: 63,
            flags: 0,
            transform: [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0],
            positions: vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            triangles: vec![[0, 1, 2]],
            normals: Vec::new(),
            corner_normals: false,
            uvs: Vec::new(),
            tri_material: vec![0],
            tri_flags: vec![0],
            slots: Vec::new(),
        }
    }

    fn refusal(mesh: EvaluatedMesh) -> Option<&'static str> {
        read_mesh(mesh).err()
    }

    #[test]
    fn a_mesh_without_a_measurable_surface_is_refused() {
        let whole = read_mesh(triangle()).expect("mesh");
        assert_eq!(whole.lo, [0.0, 0.0, 0.0]);
        assert_eq!(whole.hi, [1.0, 1.0, 0.0]);
        // Triangles that name no vertex are no triangles.
        let mut stray = triangle();
        stray.triangles = vec![[0, 1, 9], [7, 8, 9]];
        assert_eq!(refusal(stray), Some("no_triangles"));
        let mut bare = triangle();
        bare.triangles.clear();
        assert_eq!(refusal(bare), Some("no_triangles"));
        // A vertex or a matrix that is not a number leaves no bounds to sample.
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let mut vertex = triangle();
            vertex.positions[1][0] = bad;
            assert_eq!(refusal(vertex), Some("not_evaluated"), "{bad}");
            let mut matrix = triangle();
            matrix.transform[3] = bad;
            assert_eq!(refusal(matrix), Some("not_evaluated"), "{bad}");
        }
        let mut huge = triangle();
        huge.transform[0] = f32::MAX;
        huge.positions[1][0] = f32::MAX;
        assert_eq!(
            refusal(huge),
            None,
            "a large but finite mesh is still a mesh"
        );
        let mut flat = triangle();
        flat.transform[0] = 0.0;
        assert_eq!(refusal(flat), Some("not_evaluated"));
    }
}
