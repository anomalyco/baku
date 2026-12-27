//! Birth clearance against a triangle mesh without a walk over every
//! triangle for every particle.
//!
//! `signed distance >= skin` holds when no triangle is within `skin` and the
//! point is not inside. The first is a range query. For the second, the
//! generalized winding number is the signed number of times a ray leaves the
//! mesh, less the solid angle of a cap that closes its rim. A closed mesh has
//! no rim, and only the ray is left.

use std::f64::consts::PI;
use std::sync::{Mutex, OnceLock};

use glam::{DVec3, Vec3};

use super::{
    ColliderPose, ColliderShape, DeformingBvh, DeformingMeshData, Node, SDF_FAR, TriangleMeshData,
    closest_point_on_triangle, cross, len, len_sq, mesh_bvh, solid_angle, sub,
};

#[derive(Debug)]
struct DeformingClearance {
    bvh: DeformingBvh,
}

impl DeformingClearance {
    fn new(mesh: &DeformingMeshData) -> Option<Self> {
        DeformingBvh::new(mesh).ok().map(|bvh| Self { bvh })
    }

    fn evaluate(&mut self, mesh: &DeformingMeshData, frame: f64, frame_dt: f32, p: Vec3) -> (Vec3, f32) {
        let (i0, i1, alpha, span) = mesh.interval(frame);
        let interval_dt = if span > 0.0 { span * frame_dt } else { frame_dt };
        self.bvh.refit_interval(mesh, i0, i1, interval_dt);
        let (n, d) = self.bvh.evaluate_sdf_at(p.to_array(), alpha);
        (Vec3::from(n), d)
    }
}

/// What the birth test keeps of one collider between frames.
#[derive(Debug, Default)]
pub(crate) struct Clearance {
    bounds: OnceLock<(Vec3, Vec3)>,
    mesh: OnceLock<MeshClearance>,
    deforming: OnceLock<Option<Mutex<DeformingClearance>>>,
}

impl Clearance {
    /// `pose.evaluate(shape, world).1 >= skin`, for a positive skin, evaluated
    /// at the initial snapshot for deforming meshes (used by unit tests).
    #[cfg(test)]
    pub(crate) fn clear(
        &self,
        shape: &ColliderShape,
        pose: &ColliderPose,
        world: Vec3,
        skin: f32,
    ) -> bool {
        self.clear_at(shape, pose, 0.0, 1.0 / 24.0, world, skin)
    }

    /// `signed_distance >= skin` at fractional `frame`, using a lazy BVH for
    /// triangle and deforming meshes so per-particle birth tests run in `O(log T)`.
    pub(crate) fn clear_at(
        &self,
        shape: &ColliderShape,
        pose: &ColliderPose,
        frame: f64,
        frame_dt: f32,
        world: Vec3,
        skin: f32,
    ) -> bool {
        if let ColliderShape::DeformingMesh(mesh) = shape {
            let (lo, hi) = *self.bounds.get_or_init(|| {
                let (a, b) = mesh.total_bounds();
                (Vec3::from(a), Vec3::from(b))
            });
            if world.cmplt(lo - skin).any() || world.cmpgt(hi + skin).any() {
                return true;
            }
            if let Some(mutex) = self
                .deforming
                .get_or_init(|| DeformingClearance::new(mesh).map(Mutex::new))
                .as_ref()
            {
                let mut guard = mutex.lock().unwrap_or_else(|e| e.into_inner());
                let (_, dist) = guard.evaluate(mesh, frame, frame_dt, world);
                return dist >= skin;
            }
            return pose.evaluate(shape, world).1 >= skin;
        }
        let ColliderShape::TriangleMesh(mesh) = shape else {
            return pose.evaluate(shape, world).1 >= skin;
        };
        // A nozzle is rarely inside the box around a mesh: build nothing for it.
        let (lo, hi) = *self.bounds.get_or_init(|| {
            let far = Vec3::splat(f32::INFINITY);
            mesh.vertices.iter().fold((far, -far), |(lo, hi), v| {
                (lo.min(Vec3::from(*v)), hi.max(Vec3::from(*v)))
            })
        });
        let local = pose.local(world);
        if local.cmplt(lo - skin).any() || local.cmpgt(hi + skin).any() {
            return true;
        }
        self.mesh
            .get_or_init(|| MeshClearance::new(mesh))
            .clear(local, skin)
    }

    /// Outward unit normal and signed distance at fractional `frame`, using the
    /// cached BVH for deforming meshes instead of an `O(T)` per-particle scan.
    pub(crate) fn evaluate_at(
        &self,
        shape: &ColliderShape,
        pose: &ColliderPose,
        frame: f64,
        frame_dt: f32,
        world: Vec3,
    ) -> (Vec3, f32) {
        if let ColliderShape::DeformingMesh(mesh) = shape
            && let Some(mutex) = self
                .deforming
                .get_or_init(|| DeformingClearance::new(mesh).map(Mutex::new))
                .as_ref()
        {
            let mut guard = mutex.lock().unwrap_or_else(|e| e.into_inner());
            return guard.evaluate(mesh, frame, frame_dt, world);
        }
        pose.evaluate(shape, world)
    }
}

/// A rim edge joined to the apex. A negative weight turns the triangle around.
#[derive(Debug)]
struct Cap {
    corners: [DVec3; 3],
    weight: i32,
}

#[derive(Debug)]
struct MeshClearance {
    nodes: Vec<Node>,
    /// The triangle of each node.
    corners: Vec<[[f32; 3]; 3]>,
    /// `None` for a rim so long that the sum over every triangle is cheaper.
    cap: Option<Vec<Cap>>,
    /// Largest coordinate, for the rounding of a closest point.
    reach: f32,
    /// Whether any triangle has an area: there is no surface without one.
    solid: bool,
}

/// The distance and the brute-force winding sum skip the same triangles.
fn has_area([a, b, c]: [[f32; 3]; 3]) -> bool {
    let area2 = len(cross(sub(b, a), sub(c, a)));
    area2.is_finite() && area2 > 0.0
}

impl MeshClearance {
    fn new(mesh: &TriangleMeshData) -> Self {
        let vertices = &mesh.vertices;
        let triangles: Vec<[u32; 3]> = mesh
            .triangles
            .iter()
            .copied()
            .filter(|t| t.iter().all(|&i| (i as usize) < vertices.len()))
            .collect();
        let nodes = mesh_bvh(vertices, &triangles);
        let corners: Vec<_> = nodes
            .iter()
            .map(|n| triangles[n.tri as usize].map(|i| vertices[i as usize]))
            .collect();
        let (lo, hi) = nodes
            .first()
            .map_or((Vec3::ZERO, Vec3::ZERO), |root| (root.lo, root.hi));
        let cap = cap(vertices, &triangles, (0.5 * (lo + hi)).as_dvec3());
        Self {
            // A cap triangle costs about four solid angles in single precision.
            cap: (4 * cap.len() <= corners.len()).then_some(cap),
            reach: lo.abs().max(hi.abs()).max_element(),
            solid: corners.iter().any(|t| has_area(*t)),
            nodes,
            corners,
        }
    }

    fn clear(&self, p: Vec3, skin: f32) -> bool {
        if !self.solid {
            return SDF_FAR >= skin;
        }
        !self.within(p, skin) && !self.inside(p)
    }

    /// Whether the closest point of the mesh is nearer than `skin`.
    fn within(&self, p: Vec3, skin: f32) -> bool {
        // A closest point is rounded, and may leave the box of its triangle.
        let slack = skin + 64.0 * f32::EPSILON * self.reach.max(p.abs().max_element());
        let (lo, hi) = (p - slack, p + slack);
        let mut i = 0;
        while let Some(node) = self.nodes.get(i) {
            if node.lo.cmpgt(hi).any() || node.hi.cmplt(lo).any() {
                i = node.end as usize;
                continue;
            }
            let [a, b, c] = self.corners[i];
            if has_area([a, b, c]) {
                let (q, _) = closest_point_on_triangle(p.to_array(), a, b, c);
                if len_sq(sub(p.to_array(), q)).sqrt() < skin {
                    return true;
                }
            }
            i += 1;
        }
        false
    }

    fn inside(&self, p: Vec3) -> bool {
        self.winding(p).unwrap_or_else(|| self.winding_sum(p)) > 0.5
    }

    /// The winding number along the ray to the nearest face of the box around
    /// the mesh: the one with the fewest triangles on its way.
    fn winding(&self, p: Vec3) -> Option<f64> {
        let root = self.nodes.first()?;
        let (mut axis, mut forward, mut nearest) = (0, true, f32::INFINITY);
        for k in 0..3 {
            for (ahead, gap) in [(true, root.hi[k] - p[k]), (false, p[k] - root.lo[k])] {
                if gap < nearest {
                    (axis, forward, nearest) = (k, ahead, gap);
                }
            }
        }
        self.winding_along(p, axis, forward)
    }

    /// `None` on a triangle or on the cap, where a ray has no side to start
    /// from, and without a cap. The skin has already rejected a point on a
    /// triangle of the mesh.
    fn winding_along(&self, p: Vec3, axis: usize, forward: bool) -> Option<f64> {
        let (u, v) = ((axis + 1) % 3, (axis + 2) % 3);
        let off = |lo: Vec3, hi: Vec3| {
            let behind = if forward {
                hi[axis] < p[axis]
            } else {
                lo[axis] > p[axis]
            };
            behind || p[u] < lo[u] || p[u] > hi[u] || p[v] < lo[v] || p[v] > hi[v]
        };
        // A turn of the frame about the origin that puts the ray on +X.
        let origin = p.as_dvec3();
        let sign = if forward { 1.0 } else { -1.0 };
        let turn = |q: DVec3| {
            let q = q - origin;
            DVec3::new(sign * q[axis], sign * q[u], q[v])
        };
        let cap = self.cap.as_ref()?;
        let mut crossings = 0;
        let mut i = 0;
        while let Some(node) = self.nodes.get(i) {
            if off(node.lo, node.hi) {
                i = node.end as usize;
                continue;
            }
            // Most nodes on the way down hold a triangle off the ray.
            let [a, b, c] = self.corners[i].map(Vec3::from);
            if !off(a.min(b).min(c), a.max(b).max(c)) {
                crossings += crossing([a, b, c].map(|q| turn(q.as_dvec3())))?;
            }
            i += 1;
        }
        let mut angle = 0.0;
        for cap in cap {
            crossings += cap.weight * crossing(cap.corners.map(turn))?;
            let [a, b, c] = cap.corners.map(|q| q - origin);
            let numer = a.dot(b.cross(c));
            let (la, lb, lc) = (a.length(), b.length(), c.length());
            let denom = la * lb * lc + a.dot(b) * lc + b.dot(c) * la + c.dot(a) * lb;
            // On the cap the angle is the mean of its two sides, and the
            // nudged ray starts on one of them.
            let noise = 1.0e-12 * la * lb * lc;
            if numer.abs() <= noise && denom <= noise {
                return None;
            }
            angle += f64::from(cap.weight) * 2.0 * numer.atan2(denom);
        }
        Some(f64::from(crossings) - angle / (4.0 * PI))
    }

    /// The solid angle of every triangle, as `mesh_sdf_point` sums it.
    fn winding_sum(&self, p: Vec3) -> f64 {
        let p = p.to_array();
        let sum: f32 = self
            .corners
            .iter()
            .filter(|t| has_area(**t))
            .map(|&[a, b, c]| solid_angle(sub(a, p), sub(b, p), sub(c, p)))
            .sum();
        f64::from(sum / (4.0 * std::f32::consts::PI))
    }
}

/// The boundary of the mesh as a chain, closed towards `apex`. Seams repeat a
/// vertex, so an edge is known by its two positions. A degenerate triangle
/// stays in the chain: without it, its neighbours would gain a rim.
fn cap(vertices: &[[f32; 3]], triangles: &[[u32; 3]], apex: DVec3) -> Vec<Cap> {
    let mut first = std::collections::HashMap::new();
    let welded: Vec<u32> = vertices
        .iter()
        .zip(0u32..)
        .map(|(v, i)| *first.entry(v.map(|x| (x + 0.0).to_bits())).or_insert(i))
        .collect();
    let mut edges: Vec<(u32, u32, i32)> = triangles
        .iter()
        .flat_map(|t| {
            let [a, b, c] = t.map(|i| welded[i as usize]);
            [(a, b), (b, c), (c, a)]
        })
        .filter(|(i, j)| i != j)
        .map(|(i, j)| if i < j { (i, j, 1) } else { (j, i, -1) })
        .collect();
    edges.sort_unstable();
    let point = |i: u32| Vec3::from(vertices[i as usize]).as_dvec3();
    edges
        .chunk_by(|a, b| (a.0, a.1) == (b.0, b.1))
        .filter_map(|run| {
            let weight: i32 = run.iter().map(|e| e.2).sum();
            let (i, j, _) = run[0];
            (weight != 0).then(|| Cap {
                corners: [point(j), point(i), apex],
                weight,
            })
        })
        .collect()
}

/// `a * d - b * c` with the right sign (Kahan): the error of one product is
/// recovered by a fused multiply-add.
fn det2(a: f64, b: f64, c: f64, d: f64) -> f64 {
    let w = b * c;
    let e = (-b).mul_add(c, w);
    let f = a.mul_add(d, -w);
    f + e
}

/// Signed crossing of the +X ray from the origin with one triangle: `1`
/// where the ray leaves through the front face, `-1` through the back.
///
/// The ray is nudged by `(0, eps, eps^2)` for an infinitesimal `eps`, so one
/// through a shared edge or vertex meets exactly one of the triangles around
/// it, and a triangle seen edge-on is never met.
fn crossing([a, b, c]: [DVec3; 3]) -> Option<i32> {
    let edge = |p: DVec3, q: DVec3| {
        let e = det2(p.y, p.z, q.y, q.z);
        let side = if e != 0.0 {
            e
        } else if p.z != q.z {
            p.z - q.z
        } else {
            q.y - p.y
        };
        (e, side)
    };
    let (ea, sa) = edge(b, c);
    let (eb, sb) = edge(c, a);
    let (ec, sc) = edge(a, b);
    let front = sa > 0.0 && sb > 0.0 && sc > 0.0;
    if !front && !(sa < 0.0 && sb < 0.0 && sc < 0.0) {
        return Some(0);
    }
    // The hit is at x = depth / (ea + eb + ec), behind the origin or ahead of it.
    let terms = [a.x * ea, b.x * eb, c.x * ec];
    let depth: f64 = terms.iter().sum();
    if depth.abs() <= 1.0e-14 * terms.iter().map(|t| t.abs()).sum::<f64>() {
        return None;
    }
    Some(match (front, depth > 0.0) {
        (true, true) => 1,
        (false, false) => -1,
        _ => 0,
    })
}
#[cfg(test)]
mod tests {
    use glam::Quat;

    use super::super::{Collider, ColliderKeyframe, mesh_sdf_point};
    use super::*;

    const SKIN: f32 = 0.015;

    /// The test this module replaces.
    fn reference(mesh: &TriangleMeshData, p: Vec3, skin: f32) -> bool {
        mesh_sdf_point(mesh, p.to_array()).1 >= skin
    }

    impl MeshClearance {
        fn rim(&self) -> usize {
            self.cap.as_ref().map_or(usize::MAX, Vec::len)
        }
    }

    /// The winding number as a sum of every solid angle, in double precision.
    fn solid_angles(mesh: &TriangleMeshData, p: Vec3) -> f64 {
        let o = p.as_dvec3();
        let sum: f64 = mesh
            .triangles
            .iter()
            .map(|t| {
                let [a, b, c] = t.map(|i| Vec3::from(mesh.vertices[i as usize]).as_dvec3() - o);
                let (la, lb, lc) = (a.length(), b.length(), c.length());
                let denom = la * lb * lc + a.dot(b) * lc + b.dot(c) * la + c.dot(a) * lb;
                2.0 * a.dot(b.cross(c)).atan2(denom)
            })
            .sum();
        sum / (4.0 * PI)
    }

    struct Rng(u64);

    impl Rng {
        fn unit(&mut self) -> f32 {
            self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            ((z ^ (z >> 31)) >> 40) as f32 / (1u64 << 24) as f32
        }

        fn point(&mut self, lo: Vec3, hi: Vec3) -> Vec3 {
            lo + (hi - lo) * Vec3::new(self.unit(), self.unit(), self.unit())
        }
    }

    /// A profile in the (radius, height) half plane, turned about Z. A
    /// counter-clockwise profile faces outward. Every ring keeps its own
    /// vertices, so a point of the profile on the axis leaves coincident
    /// vertices and zero-area triangles behind.
    fn lathe(profile: &[[f32; 2]], closed: bool, segments: u32) -> TriangleMeshData {
        let rings = profile.len() as u32;
        let vertices = profile
            .iter()
            .flat_map(|&[r, z]| {
                (0..segments).map(move |k| {
                    let (s, c) = (std::f32::consts::TAU * k as f32 / segments as f32).sin_cos();
                    [r * c, r * s, z]
                })
            })
            .collect();
        let triangles = (0..rings - u32::from(!closed))
            .flat_map(|i| {
                (0..segments).flat_map(move |k| {
                    let at = |ring: u32, k: u32| (ring % rings) * segments + k % segments;
                    let [a, b, c, d] = [at(i, k), at(i, k + 1), at(i + 1, k + 1), at(i + 1, k)];
                    [[a, b, c], [a, c, d]]
                })
            })
            .collect();
        TriangleMeshData {
            vertices,
            triangles,
        }
    }

    /// A thick-walled vessel: a floor, a wall, and a cavity open to the top.
    fn vessel(segments: u32) -> TriangleMeshData {
        let profile = [
            [0.0, 0.0],
            [1.0, 0.0],
            [1.0, 1.0],
            [0.8, 1.0],
            [0.8, 0.2],
            [0.0, 0.2],
        ];
        lathe(&profile, true, segments)
    }

    /// The same vessel as a sheet without thickness.
    fn cup(segments: u32) -> TriangleMeshData {
        lathe(&[[0.0, 0.0], [1.0, 0.0], [1.0, 1.0]], false, segments)
    }

    fn block(lo: [f32; 3], hi: [f32; 3]) -> TriangleMeshData {
        let vertices = (0..8)
            .map(|i| std::array::from_fn(|a| if i >> a & 1 == 0 { lo[a] } else { hi[a] }))
            .collect();
        let quads = [
            [0, 4, 6, 2],
            [1, 3, 7, 5],
            [0, 1, 5, 4],
            [2, 6, 7, 3],
            [0, 2, 3, 1],
            [4, 5, 7, 6],
        ];
        TriangleMeshData {
            vertices,
            triangles: quads
                .iter()
                .flat_map(|&[a, b, c, d]| [[a, b, c], [a, c, d]])
                .collect(),
        }
    }

    fn flipped(mut mesh: TriangleMeshData) -> TriangleMeshData {
        for t in &mut mesh.triangles {
            t.swap(1, 2);
        }
        mesh
    }

    fn merged(parts: &[TriangleMeshData]) -> TriangleMeshData {
        let mut out = TriangleMeshData {
            vertices: Vec::new(),
            triangles: Vec::new(),
        };
        for part in parts {
            let base = out.vertices.len() as u32;
            out.vertices.extend(&part.vertices);
            out.triangles
                .extend(part.triangles.iter().map(|t| t.map(|i| i + base)));
        }
        out
    }

    /// Every triangle with vertices of its own, as along a UV seam.
    fn unwelded(mesh: &TriangleMeshData) -> TriangleMeshData {
        TriangleMeshData {
            vertices: mesh
                .triangles
                .iter()
                .flat_map(|t| t.map(|i| mesh.vertices[i as usize]))
                .collect(),
            triangles: (0..mesh.triangles.len() as u32)
                .map(|i| [3 * i, 3 * i + 1, 3 * i + 2])
                .collect(),
        }
    }

    fn bounds(mesh: &TriangleMeshData) -> (Vec3, Vec3) {
        let far = Vec3::splat(f32::INFINITY);
        mesh.vertices.iter().fold((far, -far), |(lo, hi), v| {
            (lo.min(Vec3::from(*v)), hi.max(Vec3::from(*v)))
        })
    }

    /// Random points around the mesh, then points just inside and just
    /// outside the skin of random triangles.
    fn samples(mesh: &TriangleMeshData, count: usize, seed: u64) -> Vec<Vec3> {
        let mut rng = Rng(seed);
        let (lo, hi) = bounds(mesh);
        let pad = 0.1 * (hi - lo).max_element();
        let mut points: Vec<Vec3> = (0..count).map(|_| rng.point(lo - pad, hi + pad)).collect();
        for i in 0..count {
            let t = mesh.triangles[i * 7919 % mesh.triangles.len()];
            let [a, b, c] = t.map(|i| Vec3::from(mesh.vertices[i as usize]));
            let Some(n) = (b - a).cross(c - a).try_normalize() else {
                continue;
            };
            let (u, v) = (rng.unit(), rng.unit());
            let (u, v) = if u + v > 1.0 {
                (1.0 - u, 1.0 - v)
            } else {
                (u, v)
            };
            let on = a + (b - a) * u + (c - a) * v;
            let offset = [0.0, 0.5, 0.98, 1.02, 2.0][i % 5] * SKIN;
            points.push(on + n * offset);
            points.push(on - n * offset);
        }
        points
    }

    struct Tally {
        kept: usize,
        rejected: usize,
    }

    /// Agreement with the brute-force test on every point. Away from the
    /// surface the winding number must also match the sum of solid angles;
    /// only an open mesh has points where that sum is 1/2, and there the old
    /// single-precision sum and this one may round to different sides.
    fn agrees(mesh: &TriangleMeshData, points: &[Vec3]) -> Tally {
        mesh.validate().expect("valid mesh");
        let fast = MeshClearance::new(mesh);
        let closed = fast.rim() == 0;
        let capped = fast.cap.is_some();
        let mut tally = Tally {
            kept: 0,
            rejected: 0,
        };
        for &p in points {
            let expected = reference(mesh, p, SKIN);
            let exact = solid_angles(mesh, p);
            let got = fast.clear(p, SKIN);
            if capped && !fast.within(p, SKIN) {
                let winding = fast.winding(p).expect("a point off the surface");
                let tolerance = if closed { 0.0 } else { 1.0e-9 };
                assert!(
                    (winding - exact.round()).abs() <= tolerance || !closed,
                    "closed mesh winding {winding} at {p}"
                );
                assert!(
                    (winding - exact).abs() <= tolerance.max(1.0e-9),
                    "winding {winding} != {exact} at {p}"
                );
            }
            assert!(
                got == expected || (!closed && (exact - 0.5).abs() < 1.0e-4),
                "clear {got} != {expected} at {p} (winding {exact})"
            );
            if got {
                tally.kept += 1;
            } else {
                tally.rejected += 1;
            }
        }
        tally
    }

    #[test]
    fn hollow_vessel_matches_brute_force() {
        let mesh = vessel(96);
        let fast = MeshClearance::new(&mesh);
        assert!(fast.rim() == 0, "a lathed solid has no rim");
        let tally = agrees(&mesh, &samples(&mesh, 3000, 1));
        assert!(tally.kept > 1000 && tally.rejected > 1000);
        // The cavity is inside the box of the vessel, and outside the vessel.
        assert!(fast.clear(Vec3::new(0.1, 0.2, 0.6), SKIN));
        assert!(!fast.clear(Vec3::new(0.9, 0.0, 0.6), SKIN));
        assert!(!fast.clear(Vec3::new(0.1, 0.2, 0.1), SKIN));
        assert!(!fast.clear(Vec3::new(0.1, 0.2, 0.2 + 0.5 * SKIN), SKIN));

        // Off the axes and far from the origin, where coordinates are coarse.
        let turn = Quat::from_euler(glam::EulerRot::XYZ, 0.4, 1.3, -2.2);
        let mut far = vessel(40);
        for v in &mut far.vertices {
            *v = (turn * Vec3::from(*v) + Vec3::new(700.0, -1300.0, 250.0)).to_array();
        }
        assert!(MeshClearance::new(&far).rim() == 0);
        let tally = agrees(&far, &samples(&far, 3000, 16));
        assert!(tally.kept > 1000 && tally.rejected > 1000);
    }

    #[test]
    fn overlapping_and_nested_shells_match_brute_force() {
        let outer = block([-1.0; 3], [1.0; 3]);
        let overlap = merged(&[outer.clone(), block([0.25, -0.5, -0.5], [1.75, 0.5, 0.5])]);
        let tally = agrees(&overlap, &samples(&overlap, 4000, 2));
        assert!(tally.kept > 500 && tally.rejected > 2000);

        // Twice inside is still inside.
        let nested = merged(&[outer.clone(), block([-0.5; 3], [0.5; 3])]);
        agrees(&nested, &samples(&nested, 4000, 3));
        let fast = MeshClearance::new(&nested);
        assert_eq!(fast.winding(Vec3::new(0.1, 0.2, 0.3)), Some(2.0));
        assert!(!fast.clear(Vec3::new(0.1, 0.2, 0.3), SKIN));

        // An inner shell that faces inward is a cavity.
        let hollow = merged(&[outer, flipped(block([-0.5; 3], [0.5; 3]))]);
        agrees(&hollow, &samples(&hollow, 4000, 4));
        let fast = MeshClearance::new(&hollow);
        assert_eq!(fast.winding(Vec3::new(0.1, 0.2, 0.3)), Some(0.0));
        assert!(fast.clear(Vec3::new(0.1, 0.2, 0.3), SKIN));
        assert!(!fast.clear(Vec3::new(0.75, 0.2, 0.3), SKIN));

        // Inside out, nothing is inside: only the skin rejects.
        let inverted = flipped(block([-1.0; 3], [1.0; 3]));
        agrees(&inverted, &samples(&inverted, 2000, 5));
        assert!(MeshClearance::new(&inverted).clear(Vec3::ZERO, SKIN));
    }

    #[test]
    fn seams_and_degenerate_triangles_leave_no_rim() {
        let mesh = unwelded(&vessel(48));
        let fast = MeshClearance::new(&mesh);
        assert!(fast.rim() == 0, "seams close by position");
        let tally = agrees(&mesh, &samples(&mesh, 4000, 6));
        assert!(tally.kept > 1000 && tally.rejected > 1000);

        // A sliver across a face, and a triangle folded onto an edge.
        let mut cube = block([-1.0; 3], [1.0; 3]);
        cube.vertices.push([0.0, 0.0, 1.0]);
        cube.triangles.extend([[0, 8, 0].map(|i| i + 4), [4, 6, 8]]);
        cube.triangles.retain(|t| t[0] != t[2]);
        cube.triangles.push([0, 1, 1].map(|i| i * 4));
        cube.triangles.retain(|t| t[1] != t[2]);
        cube.vertices.push([-1.0, 0.0, -1.0]);
        cube.triangles.push([0, 9, 2]);
        agrees(&cube, &samples(&cube, 3000, 7));
    }

    /// Rays along faces, along edges and through corners and diagonals: a
    /// lattice that shares its coordinates with the mesh.
    #[test]
    fn rays_through_edges_and_vertices_count_once() {
        let shapes = [
            block([-1.0; 3], [1.0; 3]),
            unwelded(&block([-1.0; 3], [1.0; 3])),
            merged(&[
                block([-1.0; 3], [1.0; 3]),
                block([1.0, -1.0, -1.0], [2.0, 1.0, 1.0]),
            ]),
            vessel(8),
        ];
        for mesh in &shapes {
            let fast = MeshClearance::new(mesh);
            assert!(fast.rim() == 0);
            let mut checked = 0;
            for i in -10..=10 {
                for j in -6..=6 {
                    for k in -6..=6 {
                        let p = Vec3::new(i as f32, j as f32, k as f32) * 0.25;
                        if mesh_sdf_point(mesh, p.to_array()).1.abs() < 1.0e-3 {
                            assert!(!fast.clear(p, SKIN));
                            continue;
                        }
                        let exact = solid_angles(mesh, p).round();
                        assert_eq!(fast.winding(p), Some(exact), "at {p}");
                        for ray in 0..6 {
                            let winding = fast.winding_along(p, ray / 2, ray % 2 == 0);
                            assert_eq!(winding, Some(exact), "ray {ray} at {p}");
                        }
                        assert_eq!(fast.clear(p, SKIN), reference(mesh, p, SKIN), "at {p}");
                        checked += 1;
                    }
                }
            }
            assert!(checked > 2000);
        }
    }

    #[test]
    fn open_meshes_keep_the_generalized_winding_number() {
        let cup = cup(64);
        let fast = MeshClearance::new(&cup);
        assert_eq!(fast.rim(), 64, "one cap triangle per rim edge");
        let tally = agrees(&cup, &samples(&cup, 3000, 8));
        assert!(tally.kept > 1000 && tally.rejected > 1000);
        // Deep in the cup is inside; above the rim is not.
        assert!(!fast.clear(Vec3::new(0.1, 0.2, 0.3), SKIN));
        assert!(fast.clear(Vec3::new(0.1, 0.2, 1.05), SKIN));

        // A solid with one face missing, and a vessel with a hole in its floor.
        let mut open = block([-1.0; 3], [1.0; 3]);
        open.triangles.truncate(10);
        agrees(&open, &samples(&open, 3000, 9));
        let mut holed = vessel(48);
        holed.triangles.drain(0..7);
        assert!(MeshClearance::new(&holed).rim() > 0);
        agrees(&holed, &samples(&holed, 4000, 10));

        // Lattice points on the cap itself fall back to the full sum.
        for mesh in [&cup, &open] {
            let fast = MeshClearance::new(mesh);
            for i in -6..=6 {
                for j in -6..=6 {
                    for k in -6..=6 {
                        let p = Vec3::new(i as f32, j as f32, k as f32) * 0.25;
                        let exact = solid_angles(mesh, p);
                        if (exact - 0.5).abs() > 1.0e-4 {
                            assert_eq!(fast.clear(p, SKIN), reference(mesh, p, SKIN), "at {p}");
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn small_meshes_match_brute_force() {
        let triangle = TriangleMeshData {
            vertices: vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            triangles: vec![[0, 1, 2]],
        };
        agrees(&triangle, &samples(&triangle, 2000, 11));
        let sheet = TriangleMeshData {
            vertices: vec![
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [1.0, 1.0, 0.3],
                [0.0, 1.0, 0.0],
            ],
            triangles: vec![[0, 1, 2], [0, 2, 3]],
        };
        agrees(&sheet, &samples(&sheet, 2000, 12));
        let tetrahedron = TriangleMeshData {
            vertices: vec![
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0],
            ],
            triangles: vec![[0, 2, 1], [0, 1, 3], [1, 2, 3], [2, 0, 3]],
        };
        // Mostly rim: these are summed triangle by triangle, as before.
        assert!(MeshClearance::new(&triangle).cap.is_none());
        assert!(MeshClearance::new(&sheet).cap.is_none());
        let tally = agrees(&tetrahedron, &samples(&tetrahedron, 4000, 13));
        assert!(tally.kept > 1000 && tally.rejected > 1000);
        // A vessel a few voxels across: the skin is most of the cavity.
        let mut tiny = vessel(12);
        for v in &mut tiny.vertices {
            *v = v.map(|x| 0.05 * x);
        }
        let tally = agrees(&tiny, &samples(&tiny, 4000, 14));
        assert!(tally.kept > 100 && tally.rejected > 1000);
    }

    #[test]
    fn keyed_poses_and_other_shapes_match_evaluate() {
        let mut vessel = Collider {
            id: "vessel".into(),
            shape: ColliderShape::TriangleMesh(vessel(48)),
            linear_velocity: [0.0; 3],
            angular_velocity: [0.0; 3],
            keyframes: vec![
                ColliderKeyframe {
                    frame: 0,
                    translation: [0.0; 3],
                    rotation: Quat::IDENTITY.to_array(),
                },
                ColliderKeyframe {
                    frame: 4,
                    translation: [0.6, -0.3, 0.4],
                    rotation: Quat::from_euler(glam::EulerRot::XYZ, 0.7, -1.1, 2.3).to_array(),
                },
            ],
            pivot: Some([0.2, 0.1, 0.5]),
            sticky: false,
            friction_override: None,
            adhesion_override: None,
            enabled: true,
        };
        vessel.validate().expect("valid collider");
        let ball = Collider {
            shape: ColliderShape::Sphere {
                center: [0.3, 0.0, 0.4],
                radius: 0.5,
            },
            ..vessel.clone()
        };
        let mut rng = Rng(15);
        let (mut kept, mut rejected) = (0, 0);
        for collider in [&vessel, &ball] {
            let clearance = Clearance::default();
            for frame in [0.0, 1.5, 3.0, 4.0, 9.0] {
                let pose = collider.pose(frame, 1.0 / 24.0);
                for _ in 0..1500 {
                    let world = pose.world(rng.point(Vec3::splat(-1.2), Vec3::splat(1.2)));
                    let expected = pose.evaluate(&collider.shape, world).1 >= SKIN;
                    assert_eq!(
                        clearance.clear(&collider.shape, &pose, world, SKIN),
                        expected,
                        "frame {frame} at {world}"
                    );
                    if expected {
                        kept += 1;
                    } else {
                        rejected += 1;
                    }
                }
            }
        }
        assert!(kept > 2000 && rejected > 500);
        vessel.keyframes.clear();
        let clearance = Clearance::default();
        let pose = vessel.pose(0.0, 1.0 / 24.0);
        assert!(clearance.clear(&vessel.shape, &pose, Vec3::new(0.0, 0.0, 1.5), SKIN));
        assert!(
            clearance.mesh.get().is_none(),
            "nothing is built off the mesh"
        );
        assert!(!clearance.clear(&vessel.shape, &pose, Vec3::new(0.9, 0.0, 0.5), SKIN));
    }

    /// A still pool born inside the vessel: the batch a session filters.
    #[test]
    fn a_pool_in_a_vessel_keeps_the_same_particles() {
        use crate::emitter::{LiquidEmitter, LiquidEmitterShape};

        let domain = crate::DomainConfig {
            resolution: [64, 64, 32],
            domain_min: [-1.2, -1.2, -0.1],
            domain_max: [1.2, 1.2, 1.1],
            ..Default::default()
        };
        let skin = 0.15 * domain.voxel_size();
        let mesh = vessel(64);
        let fast = MeshClearance::new(&mesh);
        let (mut kept, mut rejected) = (0, 0);
        for jitter in [0.0, 0.25] {
            let emitter = LiquidEmitter {
                keyframes: Vec::new(),
                phase: None,
                id: "pool".into(),
                shape: LiquidEmitterShape::Box {
                    min: [-1.0, -1.0, 0.0],
                    max: [1.0, 1.0, 0.5],
                },
                initial_velocity: [0.0; 3],
                continuous: false,
                particles_per_cell: 2,
                start_frame: 0,
                end_frame: None,
                jitter,
                enabled: true,
            };
            let batch = emitter
                .emit_particles(&domain, 0, domain.seed, 1 << 20)
                .expect("a pool");
            assert!(batch.len() > 20_000);
            for particle in &batch {
                let p = Vec3::from_slice(&particle.pos_mass[..3]);
                let expected = reference(&mesh, p, skin);
                assert_eq!(fast.clear(p, skin), expected, "at {p}");
                if expected {
                    kept += 1;
                } else {
                    rejected += 1;
                }
            }
        }
        assert!(kept > 5000 && rejected > 5000);
    }
}
