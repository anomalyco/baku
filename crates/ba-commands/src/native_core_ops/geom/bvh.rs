//! Triangle bounding-volume hierarchy: closest points, intersections and rays.
//!
//! Everything is double precision. Distances are exact up to rounding: every query prunes
//! with bounding boxes only and decides on the triangles themselves.
//!
//! Two notions of contact are kept apart. Triangles *meet* when they share a point, which is
//! what a zero distance means. Surfaces *cross* when one passes through the other: each
//! triangle has corners strictly on both sides of the other's plane and they share a segment
//! of positive length. Touching, a shared edge or corner and coplanar overlap are meetings
//! but not crossings; [`intersects`], [`intersecting_pairs`] and [`intersection_segments`]
//! report crossings.

use super::math::{V3, add, cross, distance, dot, lerp, normalize, scale, sub};

const LEAF_SIZE: usize = 4;

/// Ray directions for the containment vote: unrelated to each other and to the axes.
const DIRECTIONS: [V3; 7] = [
    [0.537_729_1, 0.291_613_7, 0.791_084_3],
    [-0.613_352_9, 0.741_203_1, 0.272_911_7],
    [0.303_547_1, -0.867_219_3, 0.394_872_9],
    [-0.223_106_7, -0.412_739_1, -0.883_102_9],
    [0.881_094_3, 0.127_351_9, -0.455_472_1],
    [-0.707_915_3, -0.318_297_7, 0.630_517_9],
    [0.136_172_9, 0.655_738_1, -0.742_601_3],
];

/// How close to a triangle's border (in barycentric units) a containment ray may pass
/// before its count is distrusted.
const BORDER: f64 = 1e-9;

#[derive(Clone, Copy, Debug)]
struct Node {
    min: V3,
    max: V3,
    /// A leaf holds triangles `first..second`; an inner node has children `first`, `second`.
    first: u32,
    second: u32,
    leaf: bool,
}

/// A hierarchy over a triangle soup.
#[derive(Clone, Debug)]
pub struct TriBvh {
    /// The kept triangles, leaf by leaf.
    tris: Vec<[V3; 3]>,
    /// The input index of each kept triangle.
    ids: Vec<u32>,
    /// Where each input triangle is in `tris`; `u32::MAX` for a skipped one.
    slots: Vec<u32>,
    nodes: Vec<Node>,
}

/// The closest point of a surface to a query point.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PointHit {
    /// The closest point on the surface.
    pub point: V3,
    /// Its distance from the query point.
    pub distance: f64,
    /// Index of the triangle in the list the hierarchy was built from.
    pub triangle: u32,
}

/// Where a ray meets a surface.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RayHit {
    /// Ray parameter: `point = origin + t * dir`, a distance when `dir` has unit length.
    pub t: f64,
    /// Where the ray meets the triangle.
    pub point: V3,
    /// Index of the triangle in the list the hierarchy was built from.
    pub triangle: u32,
    /// The triangle's unit normal by its winding (not turned towards the ray).
    pub normal: V3,
}

/// The closest points of two surfaces.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PairHit {
    /// The distance between the surfaces; 0 when they meet.
    pub distance: f64,
    /// The closest point on the first surface.
    pub point_a: V3,
    /// The closest point on the second surface.
    pub point_b: V3,
    /// Index of the first surface's triangle in the list its hierarchy was built from.
    pub tri_a: u32,
    /// Index of the second surface's triangle in the list its hierarchy was built from.
    pub tri_b: u32,
}

fn dist2(a: V3, b: V3) -> f64 {
    let d = sub(a, b);
    dot(d, d)
}

fn tri_bounds(tri: &[V3; 3]) -> (V3, V3) {
    let (mut min, mut max) = (tri[0], tri[0]);
    for p in &tri[1..] {
        for i in 0..3 {
            min[i] = min[i].min(p[i]);
            max[i] = max[i].max(p[i]);
        }
    }
    (min, max)
}

fn point_box_dist2(p: V3, min: V3, max: V3) -> f64 {
    (0..3)
        .map(|i| {
            let d = (min[i] - p[i]).max(p[i] - max[i]).max(0.0);
            d * d
        })
        .sum()
}

fn box_box_dist2(a: (V3, V3), b: (V3, V3)) -> f64 {
    (0..3)
        .map(|i| {
            let d = (b.0[i] - a.1[i]).max(a.0[i] - b.1[i]).max(0.0);
            d * d
        })
        .sum()
}

fn boxes_touch(a: (V3, V3), b: (V3, V3)) -> bool {
    (0..3).all(|i| a.0[i] <= b.1[i] && b.0[i] <= a.1[i])
}

/// The range of ray parameters within `0..=t_max` inside a box, widened by a rounding
/// margin so that a hit on the box's own boundary is never lost.
fn ray_box(origin: V3, dir: V3, t_max: f64, min: V3, max: V3) -> Option<f64> {
    let (mut t0, mut t1) = (0.0f64, t_max);
    for i in 0..3 {
        if dir[i] == 0.0 {
            if origin[i] < min[i] || origin[i] > max[i] {
                return None;
            }
            continue;
        }
        let (a, b) = ((min[i] - origin[i]) / dir[i], (max[i] - origin[i]) / dir[i]);
        let (near, far) = if a <= b { (a, b) } else { (b, a) };
        let margin = 1e-12 * (1.0 + near.abs().max(far.abs()));
        t0 = t0.max(near - margin);
        t1 = t1.min(far + margin);
        if t0 > t1 {
            return None;
        }
    }
    Some(t0)
}

/// The largest coordinate of `points`, sign aside.
fn magnitude(points: &[V3]) -> f64 {
    points
        .iter()
        .flatten()
        .fold(0.0, |most: f64, x| most.max(x.abs()))
}

/// Coordinates of these magnitudes can be squared, and the squares multiplied, as the
/// distance arithmetic does, without overflowing or underflowing.
const SQUARABLE: std::ops::Range<f64> = 1e-50..1e50;

/// The factor that brings coordinates of magnitude `extent` near one, when they are too
/// large or too small to square: a power of two, which scales without rounding. `None`
/// when they can be squared as they are, or cannot be scaled at all.
fn rescale(extent: f64) -> Option<f64> {
    if extent == 0.0 || !extent.is_finite() || SQUARABLE.contains(&extent) {
        return None;
    }
    // Within the exponents whose power of two and its inverse are both finite.
    let exponent = extent.log2().floor().clamp(-1022.0, 1023.0) as i32;
    Some(2f64.powi(-exponent))
}

/// Whether a triangle has area: a normal that is not zero. The normal of a triangle too
/// small to square is taken with its edges at a magnitude of one.
fn has_area(tri: &[V3; 3]) -> bool {
    let (ab, ac) = (sub(tri[1], tri[0]), sub(tri[2], tri[0]));
    let normal = cross(ab, ac);
    if dot(normal, normal) > 0.0 {
        return true;
    }
    let m = magnitude(&[ab, ac]);
    m > 0.0 && {
        let normal = cross(ab.map(|x| x / m), ac.map(|x| x / m));
        dot(normal, normal) > 0.0
    }
}

// The arithmetic below multiplies coordinates, up to five of them. Every entry point
// brings coordinates that cannot be multiplied into the range where they can ([`rescale`])
// and answers in the caller's units; the `plain_` functions do the arithmetic and call
// only each other, so that one query is worked at one scale.

fn scaled_tri(tri: &[V3; 3], k: f64) -> [V3; 3] {
    tri.map(|corner| scale(corner, k))
}

/// The point of segment `a`-`b` closest to `p`.
pub fn closest_point_on_segment(p: V3, a: V3, b: V3) -> V3 {
    match rescale(magnitude(&[p, a, b])) {
        None => plain_point_on_segment(p, a, b),
        Some(k) => scale(
            plain_point_on_segment(scale(p, k), scale(a, k), scale(b, k)),
            1.0 / k,
        ),
    }
}

fn plain_point_on_segment(p: V3, a: V3, b: V3) -> V3 {
    let ab = sub(b, a);
    let len2 = dot(ab, ab);
    if len2 > 0.0 {
        lerp(a, b, (dot(sub(p, a), ab) / len2).clamp(0.0, 1.0))
    } else {
        a
    }
}

/// Below this squared sine of the corner angle at the first corner, a triangle is thin: the
/// area terms that sort a point into the regions of [`closest_point_on_triangle`] are small
/// differences of large products and lose their digits.
const THIN: f64 = 1e-6;

/// Below this squared sine, a thin triangle has no normal to speak of and is its edges.
const FLAT: f64 = 1e-16;

/// The closest point of a thin triangle with normal `n`. A point over the inside is dropped
/// along the normal, whose direction survives where the region tests do not; any other
/// point, and every point of a triangle too flat for a normal, is closest to an edge. The
/// answer is off by no more than about 1e-8 of the triangle's size.
fn plain_point_on_thin_triangle(p: V3, tri: [V3; 3], n: V3) -> V3 {
    let [a, b, c] = tri;
    let (ab, ac, ap) = (sub(b, a), sub(c, a), sub(p, a));
    let nn = dot(n, n);
    if nn > FLAT * dot(ab, ab) * dot(ac, ac) {
        let (wb, wc) = (dot(cross(ap, ac), n) / nn, dot(cross(ab, ap), n) / nn);
        if wb >= 0.0 && wc >= 0.0 && wb + wc <= 1.0 {
            return add(a, add(scale(ab, wb), scale(ac, wc)));
        }
    }
    let mut best = (f64::INFINITY, a);
    for (s, e) in [(a, b), (b, c), (c, a)] {
        let q = plain_point_on_segment(p, s, e);
        let d = dist2(p, q);
        if d < best.0 {
            best = (d, q);
        }
    }
    best.1
}

/// The point of a triangle closest to `p`. A triangle with corners on one line, or within
/// rounding of one, is treated as its edges.
pub fn closest_point_on_triangle(p: V3, tri: [V3; 3]) -> V3 {
    match rescale(magnitude(&[p, tri[0], tri[1], tri[2]])) {
        None => plain_point_on_triangle(p, tri),
        Some(k) => scale(
            plain_point_on_triangle(scale(p, k), scaled_tri(&tri, k)),
            1.0 / k,
        ),
    }
}

fn plain_point_on_triangle(p: V3, tri: [V3; 3]) -> V3 {
    let [a, b, c] = tri;
    let (ab, ac, ap) = (sub(b, a), sub(c, a), sub(p, a));
    let n = cross(ab, ac);
    // A normal that is not a number is not wide either.
    let wide = dot(n, n) > THIN * dot(ab, ab) * dot(ac, ac);
    if !wide {
        return plain_point_on_thin_triangle(p, tri, n);
    }
    let (d1, d2) = (dot(ab, ap), dot(ac, ap));
    if d1 <= 0.0 && d2 <= 0.0 {
        return a;
    }
    let bp = sub(p, b);
    let (d3, d4) = (dot(ab, bp), dot(ac, bp));
    if d3 >= 0.0 && d4 <= d3 {
        return b;
    }
    let cp = sub(p, c);
    let (d5, d6) = (dot(ab, cp), dot(ac, cp));
    if d6 >= 0.0 && d5 <= d6 {
        return c;
    }
    let vc = d1 * d4 - d3 * d2;
    let vb = d5 * d2 - d1 * d6;
    let va = d3 * d6 - d5 * d4;
    let q = if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        lerp(a, b, d1 / (d1 - d3))
    } else if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        lerp(a, c, d2 / (d2 - d6))
    } else if va <= 0.0 && d4 - d3 >= 0.0 && d5 - d6 >= 0.0 {
        lerp(b, c, (d4 - d3) / ((d4 - d3) + (d5 - d6)))
    } else {
        let sum = va + vb + vc;
        add(a, add(scale(ab, vb / sum), scale(ac, vc / sum)))
    };
    if q.iter().all(|x| x.is_finite()) {
        return q;
    }
    plain_point_on_thin_triangle(p, tri, [0.0; 3])
}

/// The closest points of segments `p1`-`q1` and `p2`-`q2`, one on each.
pub fn segment_segment_closest(p1: V3, q1: V3, p2: V3, q2: V3) -> (V3, V3) {
    match rescale(magnitude(&[p1, q1, p2, q2])) {
        None => plain_segment_pair(p1, q1, p2, q2),
        Some(k) => {
            let (on_first, on_second) =
                plain_segment_pair(scale(p1, k), scale(q1, k), scale(p2, k), scale(q2, k));
            (scale(on_first, 1.0 / k), scale(on_second, 1.0 / k))
        }
    }
}

fn plain_segment_pair(p1: V3, q1: V3, p2: V3, q2: V3) -> (V3, V3) {
    let (d1, d2, r) = (sub(q1, p1), sub(q2, p2), sub(p1, p2));
    let (a, e, f) = (dot(d1, d1), dot(d2, d2), dot(d2, r));
    if a <= 0.0 && e <= 0.0 {
        return (p1, p2);
    }
    if a <= 0.0 {
        return (p1, lerp(p2, q2, (f / e).clamp(0.0, 1.0)));
    }
    let c = dot(d1, r);
    if e <= 0.0 {
        return (lerp(p1, q1, (-c / a).clamp(0.0, 1.0)), p2);
    }
    let b = dot(d1, d2);
    let denom = a * e - b * b;
    let mut s = if denom > 0.0 {
        ((b * f - c * e) / denom).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let mut t = ((b * s + f) / e).clamp(0.0, 1.0);
    // Each point is then moved to the closest point to the other, which settles the clamped
    // cases and takes the cancellation out of nearly parallel ones.
    for _ in 0..2 {
        s = ((b * t - c) / a).clamp(0.0, 1.0);
        t = ((b * s + f) / e).clamp(0.0, 1.0);
    }
    (lerp(p1, q1, s), lerp(p2, q2, t))
}

/// Möller-Trumbore without the range checks: the ray parameter and the barycentric weights
/// of the second and third corner where the ray's line meets the triangle's plane.
fn ray_plane(origin: V3, dir: V3, tri: &[V3; 3]) -> Option<(f64, f64, f64)> {
    let place = rescale(magnitude(&[origin, tri[0], tri[1], tri[2]]));
    let aim = rescale(magnitude(&[dir]));
    if place.is_none() && aim.is_none() {
        return plain_ray_plane(origin, dir, tri);
    }
    // The places and the direction are scaled apart: the weights are those of the scaled
    // ray, and its parameter counts scaled directions along scaled places.
    let (places, aims) = (place.unwrap_or(1.0), aim.unwrap_or(1.0));
    let (t, u, v) = plain_ray_plane(
        scale(origin, places),
        scale(dir, aims),
        &scaled_tri(tri, places),
    )?;
    Some((t * aims / places, u, v))
}

fn plain_ray_plane(origin: V3, dir: V3, tri: &[V3; 3]) -> Option<(f64, f64, f64)> {
    let (e1, e2) = (sub(tri[1], tri[0]), sub(tri[2], tri[0]));
    let h = cross(dir, e2);
    let det = dot(e1, h);
    let parallel = 1e-30 * dot(e1, e1) * dot(e2, e2) * dot(dir, dir);
    if det * det <= parallel || !det.is_finite() {
        return None;
    }
    let s = sub(origin, tri[0]);
    let q = cross(s, e1);
    Some((dot(e2, q) / det, dot(s, h) / det, dot(dir, q) / det))
}

/// Where the ray `origin + t * dir`, `t >= 0`, meets a triangle: `(t, u, v)` with `u` and
/// `v` the barycentric weights of the second and third corner. Both faces are hit, borders
/// included; a ray parallel to the triangle misses.
pub fn ray_triangle(origin: V3, dir: V3, tri: [V3; 3]) -> Option<(f64, f64, f64)> {
    ray_plane(origin, dir, &tri)
        .filter(|&(t, u, v)| t >= 0.0 && u >= 0.0 && v >= 0.0 && u + v <= 1.0)
}

/// The part of a triangle lying in the plane of `other`, whose normal is `n`, as a segment
/// (a point when only a corner is in the plane), and whether the triangle has corners
/// strictly on both sides. `None` when the triangle misses the plane or lies in it. A corner
/// the two triangles share is in the plane whatever rounding says, so that neighbours in one
/// mesh meet along their common edge or corner and nowhere else.
fn plane_cut(tri: &[V3; 3], other: &[V3; 3], n: V3) -> Option<([V3; 2], bool)> {
    let d = tri.map(|p| {
        if other.contains(&p) {
            0.0
        } else {
            dot(n, sub(p, other[0]))
        }
    });
    let above = d.iter().any(|&x| x > 0.0);
    let below = d.iter().any(|&x| x < 0.0);
    let on = d.iter().filter(|&&x| x == 0.0).count();
    if on == 3 || (on == 0 && !(above && below)) {
        return None;
    }
    let mut points = [[0.0; 3]; 2];
    let mut count = 0;
    for i in 0..3 {
        let j = (i + 1) % 3;
        let point = if d[i] == 0.0 {
            tri[i]
        } else if d[j] != 0.0 && (d[i] > 0.0) != (d[j] > 0.0) {
            lerp(tri[i], tri[j], d[i] / (d[i] - d[j]))
        } else {
            continue;
        };
        if count < 2 {
            points[count] = point;
            count += 1;
        }
    }
    match count {
        0 => None,
        1 => Some(([points[0], points[0]], false)),
        _ => Some((points, above && below)),
    }
}

/// The factor for a pair of triangles ([`rescale`]).
fn rescale_pair(a: &[V3; 3], b: &[V3; 3]) -> Option<f64> {
    rescale(magnitude(&[a[0], a[1], a[2], b[0], b[1], b[2]]))
}

/// The segment two triangles share and whether they cross there.
fn contact(a: &[V3; 3], b: &[V3; 3]) -> Option<([V3; 2], bool)> {
    match rescale_pair(a, b) {
        None => plain_contact(a, b),
        Some(k) => {
            let (segment, crossing) = plain_contact(&scaled_tri(a, k), &scaled_tri(b, k))?;
            Some((segment.map(|end| scale(end, 1.0 / k)), crossing))
        }
    }
}

fn plain_contact(a: &[V3; 3], b: &[V3; 3]) -> Option<([V3; 2], bool)> {
    let na = cross(sub(a[1], a[0]), sub(a[2], a[0]));
    let nb = cross(sub(b[1], b[0]), sub(b[2], b[0]));
    let (in_b, a_straddles) = plane_cut(a, b, nb)?;
    let (in_a, b_straddles) = plane_cut(b, a, na)?;
    let line = cross(na, nb);
    if line == [0.0; 3] {
        return None;
    }
    let along = |p: V3| dot(line, sub(p, in_b[0]));
    let ordered = |[p, q]: [V3; 2]| if along(p) <= along(q) { [p, q] } else { [q, p] };
    let ([a0, a1], [b0, b1]) = (ordered(in_b), ordered(in_a));
    let lo = if along(a0) >= along(b0) { a0 } else { b0 };
    let hi = if along(a1) <= along(b1) { a1 } else { b1 };
    let (t0, t1) = (along(lo), along(hi));
    if t0 > t1 || t0.is_nan() || t1.is_nan() {
        return None;
    }
    Some(([lo, hi], a_straddles && b_straddles && t1 > t0))
}

/// The segment two triangles share where their planes cross, touching included: the ends
/// coincide when they meet in a single point. `None` for triangles that do not meet and for
/// coplanar or parallel ones, whose overlap is not a segment. A corner is on the side of a
/// plane its signed distance says, without a tolerance: in the plane only at exactly zero,
/// or when it is a corner of the other triangle too.
pub fn tri_tri_intersection(a: [V3; 3], b: [V3; 3]) -> Option<[V3; 2]> {
    contact(&a, &b).map(|(segment, _)| segment)
}

/// The segment along which two triangles cross: as [`tri_tri_intersection`], but `None`
/// unless each triangle has corners strictly on both sides of the other's plane and the
/// segment has length.
pub fn tri_tri_crossing(a: [V3; 3], b: [V3; 3]) -> Option<[V3; 2]> {
    contact(&a, &b)
        .filter(|&(_, crossing)| crossing)
        .map(|(segment, _)| segment)
}

/// The distance between two triangles and a closest point on each. Triangles that meet are
/// at distance 0 with both points at one shared point; otherwise the minimum is taken over
/// the six corner-triangle and nine edge-edge pairs, where it always lies. Coplanar
/// overlapping triangles come out at rounding distance of zero.
pub fn tri_tri_distance(a: [V3; 3], b: [V3; 3]) -> (f64, V3, V3) {
    match rescale_pair(&a, &b) {
        None => plain_tri_tri_distance(a, b),
        Some(k) => {
            let (distance, on_a, on_b) =
                plain_tri_tri_distance(scaled_tri(&a, k), scaled_tri(&b, k));
            (distance / k, scale(on_a, 1.0 / k), scale(on_b, 1.0 / k))
        }
    }
}

fn plain_tri_tri_distance(a: [V3; 3], b: [V3; 3]) -> (f64, V3, V3) {
    if let Some(([p, q], _)) = plain_contact(&a, &b) {
        let shared = lerp(p, q, 0.5);
        return (0.0, shared, shared);
    }
    let mut best = (f64::INFINITY, a[0], b[0]);
    let mut consider = |pa: V3, pb: V3| {
        let d = dist2(pa, pb);
        if d < best.0 {
            best = (d, pa, pb);
        }
    };
    for i in 0..3 {
        consider(a[i], plain_point_on_triangle(a[i], b));
        consider(plain_point_on_triangle(b[i], a), b[i]);
    }
    for i in 0..3 {
        for j in 0..3 {
            let (pa, pb) = plain_segment_pair(a[i], a[(i + 1) % 3], b[j], b[(j + 1) % 3]);
            consider(pa, pb);
        }
    }
    (best.0.sqrt(), best.1, best.2)
}

/// The unit normal of a triangle by its winding. Edges whose product is not a number, or
/// is nothing, are taken at a magnitude of one.
fn unit_normal(tri: &[V3; 3]) -> V3 {
    let (ab, ac) = (sub(tri[1], tri[0]), sub(tri[2], tri[0]));
    let normal = cross(ab, ac);
    let m = magnitude(&[ab, ac]);
    let usable = normal != [0.0; 3] && normal.iter().all(|x| x.is_finite());
    if usable || m == 0.0 || !m.is_finite() {
        return normalize(normal);
    }
    normalize(cross(ab.map(|x| x / m), ac.map(|x| x / m)))
}

impl TriBvh {
    /// Builds the hierarchy over `triangles`, which index `positions`. Triangles with an
    /// index out of range, a non-finite corner or no area are left out; hits still name
    /// triangles by their index in `triangles`.
    pub fn build(positions: &[V3], triangles: &[[u32; 3]]) -> Self {
        let mut kept: Vec<(u32, [V3; 3])> = Vec::with_capacity(triangles.len());
        for (i, triangle) in triangles.iter().enumerate() {
            let corners = triangle.map(|v| positions.get(v as usize).copied());
            let [Some(a), Some(b), Some(c)] = corners else {
                continue;
            };
            let finite = [a, b, c].iter().flatten().all(|x| x.is_finite());
            if finite && has_area(&[a, b, c]) {
                kept.push((i as u32, [a, b, c]));
            }
        }
        let centroids: Vec<V3> = kept
            .iter()
            .map(|(_, t)| scale(add(add(t[0], t[1]), t[2]), 1.0 / 3.0))
            .collect();
        let mut order: Vec<u32> = (0..kept.len() as u32).collect();
        let mut nodes = Vec::new();
        if !kept.is_empty() {
            split(&mut nodes, &mut order, 0, kept.len(), &kept, &centroids);
        }
        let ids: Vec<u32> = order.iter().map(|&i| kept[i as usize].0).collect();
        let mut slots = vec![u32::MAX; triangles.len()];
        for (slot, &id) in ids.iter().enumerate() {
            slots[id as usize] = slot as u32;
        }
        Self {
            tris: order.iter().map(|&i| kept[i as usize].1).collect(),
            ids,
            slots,
            nodes,
        }
    }

    /// The same hierarchy with every coordinate multiplied by `k`.
    fn scaled(&self, k: f64) -> Self {
        Self {
            tris: self
                .tris
                .iter()
                .map(|tri| tri.map(|corner| scale(corner, k)))
                .collect(),
            ids: self.ids.clone(),
            slots: self.slots.clone(),
            nodes: self
                .nodes
                .iter()
                .map(|node| Node {
                    min: scale(node.min, k),
                    max: scale(node.max, k),
                    ..*node
                })
                .collect(),
        }
    }

    /// The number of triangles kept.
    pub fn len(&self) -> usize {
        self.tris.len()
    }

    /// Whether no triangle was kept.
    pub fn is_empty(&self) -> bool {
        self.tris.is_empty()
    }

    /// The bounding box of the kept triangles.
    pub fn bounds(&self) -> Option<(V3, V3)> {
        self.nodes.first().map(|root| (root.min, root.max))
    }

    /// The corners of input triangle `i`; `None` when it was left out.
    pub fn triangle(&self, i: u32) -> Option<[V3; 3]> {
        let slot = *self.slots.get(i as usize)?;
        self.tris.get(slot as usize).copied()
    }

    fn node_box(&self, node: u32) -> (V3, V3) {
        let node = &self.nodes[node as usize];
        (node.min, node.max)
    }

    /// The point of the surface closest to `p`; `None` for an empty hierarchy.
    pub fn closest_point(&self, p: V3) -> Option<PointHit> {
        let root = self.nodes.first()?;
        match rescale(magnitude(&[p, root.min, root.max])) {
            None => self.closest_point_at(p, |corner| corner),
            Some(k) => {
                let hit = self.closest_point_at(scale(p, k), |corner| scale(corner, k))?;
                Some(PointHit {
                    point: scale(hit.point, 1.0 / k),
                    distance: hit.distance / k,
                    triangle: hit.triangle,
                })
            }
        }
    }

    /// [`closest_point`](Self::closest_point) with every corner of the hierarchy read
    /// through `at`.
    fn closest_point_at(&self, p: V3, at: impl Fn(V3) -> V3) -> Option<PointHit> {
        let root = self.nodes.first()?;
        let mut best = (f64::INFINITY, [0.0; 3], 0usize);
        let mut stack = vec![(0u32, point_box_dist2(p, at(root.min), at(root.max)))];
        while let Some((index, bound)) = stack.pop() {
            if bound >= best.0 {
                continue;
            }
            let node = &self.nodes[index as usize];
            if node.leaf {
                let (first, end) = (node.first as usize, node.second as usize);
                for (slot, tri) in self.tris.iter().enumerate().take(end).skip(first) {
                    let q = closest_point_on_triangle(p, tri.map(&at));
                    let d = dist2(p, q);
                    if d < best.0 {
                        best = (d, q, slot);
                    }
                }
                continue;
            }
            let mut children = [node.first, node.second].map(|child| {
                let (min, max) = self.node_box(child);
                (child, point_box_dist2(p, at(min), at(max)))
            });
            if children[0].1 < children[1].1 {
                children.swap(0, 1);
            }
            stack.extend(children);
        }
        best.0.is_finite().then(|| PointHit {
            point: best.1,
            distance: best.0.sqrt(),
            triangle: self.ids[best.2],
        })
    }

    /// Calls `visit` with the slot of every triangle whose box the ray reaches within
    /// `limit()`, nearer boxes first.
    fn along_ray(
        &self,
        origin: V3,
        dir: V3,
        limit: &dyn Fn() -> f64,
        visit: &mut dyn FnMut(usize),
    ) {
        let Some(root) = self.nodes.first() else {
            return;
        };
        let Some(enter) = ray_box(origin, dir, limit(), root.min, root.max) else {
            return;
        };
        let mut stack = vec![(0u32, enter)];
        while let Some((index, enter)) = stack.pop() {
            if enter > limit() {
                continue;
            }
            let node = &self.nodes[index as usize];
            if node.leaf {
                (node.first as usize..node.second as usize).for_each(&mut *visit);
                continue;
            }
            let mut children = [node.first, node.second].map(|child| {
                let (min, max) = self.node_box(child);
                (child, ray_box(origin, dir, limit(), min, max))
            });
            if children[0].1 < children[1].1 {
                children.swap(0, 1);
            }
            stack.extend(
                children
                    .into_iter()
                    .filter_map(|(child, enter)| Some((child, enter?))),
            );
        }
    }

    fn ray_hit(&self, origin: V3, dir: V3, slot: usize, t: f64) -> RayHit {
        RayHit {
            t,
            point: add(origin, scale(dir, t)),
            triangle: self.ids[slot],
            normal: unit_normal(&self.tris[slot]),
        }
    }

    /// The first triangle the ray `origin + t * dir` meets with `0 <= t <= t_max`. Both
    /// faces are hit; of several triangles at the same `t` the lowest index is reported.
    pub fn raycast(&self, origin: V3, dir: V3, t_max: f64) -> Option<RayHit> {
        let best = std::cell::Cell::new((t_max, usize::MAX));
        self.along_ray(origin, dir, &|| best.get().0, &mut |slot| {
            if let Some((t, _, _)) = ray_triangle(origin, dir, self.tris[slot]) {
                let (limit, held) = best.get();
                let first = held == usize::MAX || self.ids[slot] < self.ids[held];
                if t < limit || (t == limit && first) {
                    best.set((t, slot));
                }
            }
        });
        let (t, slot) = best.get();
        (slot != usize::MAX).then(|| self.ray_hit(origin, dir, slot, t))
    }

    /// Every triangle the ray meets with `0 <= t <= t_max`, nearest first. A ray through a
    /// shared edge or corner reports each triangle it touches.
    pub fn raycast_all(&self, origin: V3, dir: V3, t_max: f64) -> Vec<RayHit> {
        let mut hits = Vec::new();
        self.along_ray(origin, dir, &|| t_max, &mut |slot| {
            if let Some((t, _, _)) = ray_triangle(origin, dir, self.tris[slot])
                && t <= t_max
            {
                hits.push(self.ray_hit(origin, dir, slot, t));
            }
        });
        hits.sort_by(|a, b| a.t.total_cmp(&b.t).then(a.triangle.cmp(&b.triangle)));
        hits
    }

    /// How many triangles a ray from `origin` passes through, and whether the count can be
    /// trusted: it cannot when the ray starts on a triangle, runs along one or passes
    /// through a border, where a crossing may be counted twice or not at all.
    fn crossings(&self, origin: V3, dir: V3) -> (usize, bool) {
        let (mut count, mut clean) = (0usize, true);
        let (min, max) = self.bounds().unwrap_or(([0.0; 3], [0.0; 3]));
        // The margin at the start of the ray is told against the surface's reach where
        // that is of a magnitude of one.
        let k = rescale(magnitude(&[origin, min, max])).unwrap_or(1.0);
        let start = BORDER * (1.0 + distance(min, max) * k) / k;
        self.along_ray(origin, dir, &|| f64::INFINITY, &mut |slot| {
            let Some((t, u, v)) = ray_plane(origin, dir, &self.tris[slot]) else {
                clean = false;
                return;
            };
            let inside = u.min(v).min(1.0 - u - v);
            if inside < -BORDER || t < -start {
                return;
            }
            if inside <= BORDER || t <= start {
                clean = false;
            }
            if inside >= 0.0 && t >= 0.0 {
                count += 1;
            }
        });
        (count, clean)
    }

    /// Whether `p` is inside a closed surface, by the parity of the triangles a ray from `p`
    /// passes through. Rays in a few fixed directions vote, those that graze an edge or a
    /// corner only when no other is left, so shared edges are not counted twice. A point on
    /// the surface itself, or a surface with holes, has no dependable answer.
    pub fn contains(&self, p: V3) -> bool {
        let Some((min, max)) = self.bounds() else {
            return false;
        };
        if (0..3).any(|i| p[i] < min[i] || p[i] > max[i]) {
            return false;
        }
        let (mut trusted, mut doubtful) = ([0usize; 2], [0usize; 2]);
        for dir in DIRECTIONS {
            let (count, clean) = self.crossings(p, dir);
            let votes = if clean { &mut trusted } else { &mut doubtful };
            votes[count % 2] += 1;
            if trusted[0] + trusted[1] == 3 {
                break;
            }
        }
        let votes = if trusted[0] + trusted[1] > 0 {
            trusted
        } else {
            doubtful
        };
        votes[1] > votes[0]
    }
}

fn split(
    nodes: &mut Vec<Node>,
    order: &mut [u32],
    start: usize,
    end: usize,
    kept: &[(u32, [V3; 3])],
    centroids: &[V3],
) -> u32 {
    let (mut min, mut max) = ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]);
    let (mut lo, mut hi) = (min, max);
    for &i in &order[start..end] {
        let (tri_min, tri_max) = tri_bounds(&kept[i as usize].1);
        let centroid = centroids[i as usize];
        for axis in 0..3 {
            min[axis] = min[axis].min(tri_min[axis]);
            max[axis] = max[axis].max(tri_max[axis]);
            lo[axis] = lo[axis].min(centroid[axis]);
            hi[axis] = hi[axis].max(centroid[axis]);
        }
    }
    let index = nodes.len();
    nodes.push(Node {
        min,
        max,
        first: start as u32,
        second: end as u32,
        leaf: true,
    });
    if end - start > LEAF_SIZE {
        let extent = sub(hi, lo);
        let axis = (0..3)
            .max_by(|&a, &b| extent[a].total_cmp(&extent[b]))
            .unwrap_or(0);
        let mid = start + (end - start) / 2;
        order[start..end].select_nth_unstable_by(mid - start, |a, b| {
            centroids[*a as usize][axis]
                .total_cmp(&centroids[*b as usize][axis])
                .then(a.cmp(b))
        });
        let first = split(nodes, order, start, mid, kept, centroids);
        let second = split(nodes, order, mid, end, kept, centroids);
        nodes[index] = Node {
            min,
            max,
            first,
            second,
            leaf: false,
        };
    }
    index as u32
}

/// Which of two nodes to open: the one that is not a leaf, or the larger.
fn opens_first(a: &Node, b: &Node) -> bool {
    !a.leaf && (b.leaf || dist2(a.min, a.max) >= dist2(b.min, b.max))
}

/// An upper bound for the distance between two surfaces, from walking between closest
/// points a few times.
fn seed_pair(a: &TriBvh, b: &TriBvh) -> Option<(usize, usize)> {
    let mut point = a.tris.first()?[0];
    let mut pair = None;
    for _ in 0..3 {
        let on_b = b.closest_point(point)?;
        let on_a = a.closest_point(on_b.point)?;
        point = on_a.point;
        pair = Some((
            a.slots[on_a.triangle as usize] as usize,
            b.slots[on_b.triangle as usize] as usize,
        ));
    }
    pair
}

/// The closest points of two surfaces: the exact minimum distance between any triangle of
/// `a` and any of `b`, found by descending both hierarchies and discarding pairs of boxes
/// farther apart than the best pair so far. The distance is 0, with both points at one
/// shared point, when any two triangles meet. `None` when either surface is empty.
pub fn closest_pair(a: &TriBvh, b: &TriBvh) -> Option<PairHit> {
    let (root_a, root_b) = (a.nodes.first()?, b.nodes.first()?);
    if let Some(k) = rescale(magnitude(&[root_a.min, root_a.max, root_b.min, root_b.max])) {
        let hit = closest_pair(&a.scaled(k), &b.scaled(k))?;
        return Some(PairHit {
            distance: hit.distance / k,
            point_a: scale(hit.point_a, 1.0 / k),
            point_b: scale(hit.point_b, 1.0 / k),
            ..hit
        });
    }
    let (slot_a, slot_b) = seed_pair(a, b)?;
    let (distance, point_a, point_b) = tri_tri_distance(a.tris[slot_a], b.tris[slot_b]);
    let mut best = (
        distance * distance,
        distance,
        point_a,
        point_b,
        slot_a,
        slot_b,
    );
    let mut stack = vec![(0u32, 0u32, box_box_dist2(a.node_box(0), b.node_box(0)))];
    while let Some((index_a, index_b, bound)) = stack.pop() {
        if best.0 <= 0.0 {
            break;
        }
        if bound >= best.0 {
            continue;
        }
        let (node_a, node_b) = (&a.nodes[index_a as usize], &b.nodes[index_b as usize]);
        if node_a.leaf && node_b.leaf {
            let (first_a, end_a) = (node_a.first as usize, node_a.second as usize);
            let (first_b, end_b) = (node_b.first as usize, node_b.second as usize);
            for (slot_a, tri_a) in a.tris.iter().enumerate().take(end_a).skip(first_a) {
                let box_a = tri_bounds(tri_a);
                for (slot_b, tri_b) in b.tris.iter().enumerate().take(end_b).skip(first_b) {
                    if box_box_dist2(box_a, tri_bounds(tri_b)) >= best.0 {
                        continue;
                    }
                    let (d, pa, pb) = tri_tri_distance(*tri_a, *tri_b);
                    if d * d < best.0 {
                        best = (d * d, d, pa, pb, slot_a, slot_b);
                    }
                }
            }
            continue;
        }
        let mut children = if opens_first(node_a, node_b) {
            [(node_a.first, index_b), (node_a.second, index_b)]
        } else {
            [(index_a, node_b.first), (index_a, node_b.second)]
        }
        .map(|(ca, cb)| (ca, cb, box_box_dist2(a.node_box(ca), b.node_box(cb))));
        if children[0].2 < children[1].2 {
            children.swap(0, 1);
        }
        stack.extend(children);
    }
    Some(PairHit {
        distance: best.1,
        point_a: best.2,
        point_b: best.3,
        tri_a: a.ids[best.4],
        tri_b: b.ids[best.5],
    })
}

/// Calls `visit` with each pair of crossing triangles and their shared segment until it
/// returns false.
fn each_crossing(a: &TriBvh, b: &TriBvh, visit: &mut dyn FnMut(u32, u32, [V3; 2]) -> bool) {
    if a.is_empty() || b.is_empty() {
        return;
    }
    let mut stack = vec![(0u32, 0u32)];
    while let Some((index_a, index_b)) = stack.pop() {
        if !boxes_touch(a.node_box(index_a), b.node_box(index_b)) {
            continue;
        }
        let (node_a, node_b) = (&a.nodes[index_a as usize], &b.nodes[index_b as usize]);
        if node_a.leaf && node_b.leaf {
            for slot_a in node_a.first as usize..node_a.second as usize {
                for slot_b in node_b.first as usize..node_b.second as usize {
                    if let Some(segment) = tri_tri_crossing(a.tris[slot_a], b.tris[slot_b])
                        && !visit(a.ids[slot_a], b.ids[slot_b], segment)
                    {
                        return;
                    }
                }
            }
        } else if opens_first(node_a, node_b) {
            stack.extend([(node_a.second, index_b), (node_a.first, index_b)]);
        } else {
            stack.extend([(index_a, node_b.second), (index_a, node_b.first)]);
        }
    }
}

/// Whether the two surfaces cross anywhere. Surfaces that only touch, overlap in coplanar
/// faces or lie one inside the other do not.
pub fn intersects(a: &TriBvh, b: &TriBvh) -> bool {
    !intersecting_pairs(a, b, 1).is_empty()
}

/// Up to `limit` pairs of crossing triangles (index in `a`, index in `b`), sorted.
pub fn intersecting_pairs(a: &TriBvh, b: &TriBvh, limit: usize) -> Vec<(u32, u32)> {
    let mut pairs = Vec::new();
    if limit > 0 {
        each_crossing(a, b, &mut |tri_a, tri_b, _| {
            pairs.push((tri_a, tri_b));
            pairs.len() < limit
        });
    }
    pairs.sort_unstable();
    pairs
}

/// The segments along which triangles of the two surfaces cross, one per crossing pair.
/// Together they trace the curves where the surfaces intersect.
pub fn intersection_segments(a: &TriBvh, b: &TriBvh) -> Vec<[V3; 2]> {
    let mut found = Vec::new();
    each_crossing(a, b, &mut |tri_a, tri_b, segment| {
        found.push((tri_a, tri_b, segment));
        true
    });
    found.sort_by_key(|&(tri_a, tri_b, _)| (tri_a, tri_b));
    found.into_iter().map(|(_, _, segment)| segment).collect()
}

#[cfg(test)]
mod tests {
    use super::super::author;
    use super::super::math::{
        M4, distance, identity, length, transform_point, v3, with_translation,
    };
    use super::*;

    /// SplitMix64 as a uniform value in -1..1.
    fn next(state: &mut u64) -> f64 {
        *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = *state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        (z >> 11) as f64 / (1u64 << 52) as f64 - 1.0
    }

    fn point(state: &mut u64, size: f64, offset: V3) -> V3 {
        add(
            offset,
            [next(state) * size, next(state) * size, next(state) * size],
        )
    }

    fn triangle(state: &mut u64, size: f64, offset: V3) -> [V3; 3] {
        let centre = point(state, 1.0, offset);
        [0; 3].map(|_| point(state, size, centre))
    }

    /// Fan triangles of polygon geometry placed by `m`.
    fn soup(geometry: &author::MeshGeometry, m: &M4) -> (Vec<V3>, Vec<[u32; 3]>) {
        let positions = geometry
            .positions
            .iter()
            .map(|&p| transform_point(m, v3(p)))
            .collect();
        let triangles = author::polygons(geometry)
            .iter()
            .flat_map(|face| {
                face[1..]
                    .windows(2)
                    .map(|pair| [face[0], pair[0], pair[1]])
                    .collect::<Vec<_>>()
            })
            .collect();
        (positions, triangles)
    }

    fn bvh_of(geometry: &author::MeshGeometry, m: &M4) -> TriBvh {
        let (positions, triangles) = soup(geometry, m);
        TriBvh::build(&positions, &triangles)
    }

    fn cube_at(half: f32, centre: V3) -> TriBvh {
        bvh_of(&author::cube(half), &with_translation(&identity(), centre))
    }

    fn rotation_z(angle: f64, centre: V3) -> M4 {
        let (s, c) = angle.sin_cos();
        let mut m = identity();
        m[0][0] = c;
        m[0][1] = -s;
        m[1][0] = s;
        m[1][1] = c;
        with_translation(&m, centre)
    }

    /// The distance by the definition: zero when an edge of one passes through the other,
    /// else the least corner-triangle or edge-edge distance.
    fn reference_distance(a: [V3; 3], b: [V3; 3]) -> f64 {
        let pierces = |tri: [V3; 3], other: [V3; 3]| {
            (0..3).any(|i| {
                let (p, q) = (other[i], other[(i + 1) % 3]);
                ray_triangle(p, sub(q, p), tri).is_some_and(|(t, _, _)| t <= 1.0)
            })
        };
        if pierces(a, b) || pierces(b, a) {
            return 0.0;
        }
        let mut best = f64::INFINITY;
        for i in 0..3 {
            best = best.min(distance(a[i], closest_point_on_triangle(a[i], b)));
            best = best.min(distance(b[i], closest_point_on_triangle(b[i], a)));
            for j in 0..3 {
                let (p, q) = segment_segment_closest(a[i], a[(i + 1) % 3], b[j], b[(j + 1) % 3]);
                best = best.min(distance(p, q));
            }
        }
        best
    }

    fn distance_to_triangle(p: V3, tri: [V3; 3]) -> f64 {
        distance(p, closest_point_on_triangle(p, tri))
    }

    #[test]
    fn closest_point_on_triangle_covers_every_region() {
        let tri = [[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 2.0, 0.0]];
        for (p, expected) in [
            ([0.5, 0.5, 3.0], [0.5, 0.5, 0.0]),
            ([-1.0, -1.0, 1.0], [0.0, 0.0, 0.0]),
            ([3.0, -1.0, 0.0], [2.0, 0.0, 0.0]),
            ([-1.0, 3.0, 0.0], [0.0, 2.0, 0.0]),
            ([1.0, -2.0, 0.5], [1.0, 0.0, 0.0]),
            ([-2.0, 1.0, 0.5], [0.0, 1.0, 0.0]),
            ([2.0, 2.0, 1.0], [1.0, 1.0, 0.0]),
        ] {
            assert!(
                distance(closest_point_on_triangle(p, tri), expected) < 1e-12,
                "{p:?}"
            );
        }
        // A triangle without area behaves as its longest edge.
        let flat = [[0.0; 3], [1.0, 0.0, 0.0], [3.0, 0.0, 0.0]];
        assert!(
            distance(
                closest_point_on_triangle([2.0, 1.0, 0.0], flat),
                [2.0, 0.0, 0.0]
            ) < 1e-12
        );
        let dot_tri = [[1.0; 3]; 3];
        assert_eq!(
            closest_point_on_triangle([4.0, 1.0, 1.0], dot_tri),
            [1.0; 3]
        );
        assert_eq!(
            closest_point_on_segment([0.5, 1.0, 0.0], [0.0; 3], [1.0, 0.0, 0.0]),
            [0.5, 0.0, 0.0]
        );
    }

    #[test]
    fn segment_pairs() {
        let x = ([0.0; 3], [1.0, 0.0, 0.0]);
        for (p2, q2, expected) in [
            ([0.5, -1.0, 1.0], [0.5, 1.0, 1.0], 1.0),
            ([2.0, 0.0, 0.0], [3.0, 0.0, 0.0], 1.0),
            ([0.0, 2.0, 0.0], [1.0, 2.0, 0.0], 2.0),
            ([0.25, 0.0, 0.0], [0.75, 0.0, 0.0], 0.0),
            ([2.0, 1.0, 0.0], [2.0, 1.0, 0.0], 2.0f64.sqrt()),
            ([0.5, 1.0, -1.0], [0.5, -1.0, 1.0], 0.0),
        ] {
            let (a, b) = segment_segment_closest(x.0, x.1, p2, q2);
            assert!((distance(a, b) - expected).abs() < 1e-12, "{p2:?} {q2:?}");
            let (b2, a2) = segment_segment_closest(p2, q2, x.0, x.1);
            assert!((distance(a2, b2) - expected).abs() < 1e-12);
        }
        assert_eq!(
            segment_segment_closest([1.0; 3], [1.0; 3], [2.0; 3], [2.0; 3]),
            ([1.0; 3], [2.0; 3])
        );
    }

    #[test]
    fn triangle_distance_matches_its_definition_on_random_pairs() {
        let mut seed = 2024;
        let (mut meeting, mut apart) = (0, 0);
        for round in 0..3000 {
            let spread = [0.0, 0.5, 1.5][round % 3];
            let a = triangle(&mut seed, 1.5, [0.0; 3]);
            let b = triangle(&mut seed, 1.5, [spread, 0.0, 0.0]);
            let (d, pa, pb) = tri_tri_distance(a, b);
            let reference = reference_distance(a, b);
            assert!(
                (d - reference).abs() < 1e-9,
                "round {round}: {d} != {reference}"
            );
            assert!((distance(pa, pb) - d).abs() < 1e-9);
            // The witnesses lie on their triangles and neither has a closer point on the
            // other triangle, which makes the pair the closest one.
            assert!(distance_to_triangle(pa, a) < 1e-9 && distance_to_triangle(pb, b) < 1e-9);
            assert!(
                distance_to_triangle(pa, b) > d - 1e-9 && distance_to_triangle(pb, a) > d - 1e-9
            );
            let (flipped, _, _) = tri_tri_distance(b, a);
            assert!((flipped - d).abs() < 1e-9);
            if d == 0.0 {
                meeting += 1;
                assert!(tri_tri_crossing(a, b).is_some());
            } else {
                apart += 1;
                assert!(tri_tri_intersection(a, b).is_none());
                // No sampled pair of points is closer.
                for _ in 0..8 {
                    let weights = |s: &mut u64| {
                        let (u, v) = (next(s).abs(), next(s).abs());
                        if u + v > 1.0 {
                            (1.0 - u, 1.0 - v)
                        } else {
                            (u, v)
                        }
                    };
                    let on = |t: [V3; 3], (u, v): (f64, f64)| {
                        add(
                            t[0],
                            add(scale(sub(t[1], t[0]), u), scale(sub(t[2], t[0]), v)),
                        )
                    };
                    let (qa, qb) = (on(a, weights(&mut seed)), on(b, weights(&mut seed)));
                    assert!(distance(qa, qb) > d - 1e-9);
                }
            }
        }
        assert!(
            meeting > 200 && apart > 200,
            "{meeting} meeting, {apart} apart"
        );
    }

    #[test]
    fn closest_pair_matches_brute_force_on_random_soups() {
        let mut seed = 99;
        let (mut meeting, mut apart) = (0, 0);
        for round in 0..400 {
            let build = |seed: &mut u64, count: usize, offset: V3| {
                let tris: Vec<[V3; 3]> = (0..count).map(|_| triangle(seed, 0.4, offset)).collect();
                let positions: Vec<V3> = tris.iter().flatten().copied().collect();
                let indices: Vec<[u32; 3]> = (0..count as u32)
                    .map(|i| [3 * i, 3 * i + 1, 3 * i + 2])
                    .collect();
                (TriBvh::build(&positions, &indices), tris)
            };
            let gap = [0.0, 1.0, 2.5, 4.0][round % 4];
            let (count_a, count_b) = (3 + round % 37, 2 + (round * 7) % 41);
            let (a, tris_a) = build(&mut seed, count_a, [0.0; 3]);
            let (b, tris_b) = build(&mut seed, count_b, [gap, 0.3 * gap, 0.0]);
            assert_eq!((a.len(), b.len()), (count_a, count_b));
            let mut brute = f64::INFINITY;
            for ta in &tris_a {
                for tb in &tris_b {
                    brute = brute.min(tri_tri_distance(*ta, *tb).0);
                }
            }
            let hit = closest_pair(&a, &b).unwrap();
            assert!(
                (hit.distance - brute).abs() < 1e-9,
                "round {round}: {} != {brute}",
                hit.distance
            );
            assert!((distance(hit.point_a, hit.point_b) - hit.distance).abs() < 1e-9);
            let (ta, tb) = (tris_a[hit.tri_a as usize], tris_b[hit.tri_b as usize]);
            assert_eq!(a.triangle(hit.tri_a), Some(ta));
            assert!(distance_to_triangle(hit.point_a, ta) < 1e-9);
            assert!(distance_to_triangle(hit.point_b, tb) < 1e-9);
            assert!((tri_tri_distance(ta, tb).0 - hit.distance).abs() < 1e-12);
            let swapped = closest_pair(&b, &a).unwrap();
            assert!((swapped.distance - brute).abs() < 1e-9);

            let crossing: Vec<(u32, u32)> = (0..count_a as u32)
                .flat_map(|i| (0..count_b as u32).map(move |j| (i, j)))
                .filter(|&(i, j)| {
                    tri_tri_crossing(tris_a[i as usize], tris_b[j as usize]).is_some()
                })
                .collect();
            assert_eq!(intersecting_pairs(&a, &b, usize::MAX), crossing);
            assert_eq!(intersects(&a, &b), !crossing.is_empty());
            assert_eq!(intersection_segments(&a, &b).len(), crossing.len());
            if brute == 0.0 {
                meeting += 1
            } else {
                apart += 1
            }

            // Closest points and rays agree with a scan of every triangle.
            let p = point(&mut seed, 2.0, [0.0; 3]);
            let nearest = a.closest_point(p).unwrap();
            let scan = tris_a
                .iter()
                .map(|t| distance_to_triangle(p, *t))
                .fold(f64::INFINITY, f64::min);
            assert!((nearest.distance - scan).abs() < 1e-9);
            assert!((distance(p, nearest.point) - scan).abs() < 1e-9);
            let dir = normalize(point(&mut seed, 1.0, [0.0; 3]));
            let scan = tris_a
                .iter()
                .filter_map(|t| ray_triangle(p, dir, *t))
                .map(|(t, _, _)| t)
                .fold(f64::INFINITY, f64::min);
            match a.raycast(p, dir, f64::INFINITY) {
                Some(hit) => assert!((hit.t - scan).abs() < 1e-9),
                None => assert!(scan.is_infinite()),
            }
            let all = a.raycast_all(p, dir, f64::INFINITY);
            assert_eq!(
                all.len(),
                tris_a
                    .iter()
                    .filter(|t| ray_triangle(p, dir, **t).is_some())
                    .count()
            );
            assert!(all.windows(2).all(|pair| pair[0].t <= pair[1].t));
        }
        assert!(
            meeting > 50 && apart > 50,
            "{meeting} meeting, {apart} apart"
        );
    }

    #[test]
    fn cubes_at_a_gap() {
        let a = cube_at(1.0, [0.0; 3]);
        assert_eq!(a.len(), 12);
        assert_eq!(a.bounds(), Some(([-1.0; 3], [1.0; 3])));
        for gap in [0.125, 0.5, 1.0, 3.0, 64.0] {
            for axis in 0..3 {
                let mut centre = [0.0; 3];
                centre[axis] = 2.0 + gap;
                let b = cube_at(1.0, centre);
                let hit = closest_pair(&a, &b).unwrap();
                assert_eq!(hit.distance, gap, "axis {axis}");
                assert_eq!(hit.point_a[axis], 1.0);
                assert_eq!(hit.point_b[axis], 1.0 + gap);
                assert_eq!(distance(hit.point_a, hit.point_b), gap);
                assert!(!intersects(&a, &b));
            }
        }
        let hit = closest_pair(&a, &cube_at(1.0, [2.1, 0.0, 0.0])).unwrap();
        assert!((hit.distance - 0.1).abs() < 1e-12);
        // Diagonal neighbours are closest at their corners.
        let hit = closest_pair(&a, &cube_at(1.0, [3.0, 3.0, 3.0])).unwrap();
        assert!((hit.distance - 3.0f64.sqrt()).abs() < 1e-12);
        assert_eq!((hit.point_a, hit.point_b), ([1.0; 3], [2.0; 3]));
    }

    #[test]
    fn overlapping_touching_and_nested_cubes() {
        let a = cube_at(1.0, [0.0; 3]);
        let overlapping = cube_at(1.0, [1.5, 0.5, 0.25]);
        let hit = closest_pair(&a, &overlapping).unwrap();
        assert_eq!(hit.distance, 0.0);
        assert_eq!(hit.point_a, hit.point_b);
        assert!(a.closest_point(hit.point_a).unwrap().distance < 1e-12);
        assert!(overlapping.closest_point(hit.point_a).unwrap().distance < 1e-12);
        assert!(intersects(&a, &overlapping));

        // Face to face: the surfaces meet but do not cross.
        let touching = cube_at(1.0, [2.0, 0.0, 0.0]);
        assert!(closest_pair(&a, &touching).unwrap().distance < 1e-12);
        assert!(!intersects(&a, &touching));
        assert!(intersection_segments(&a, &touching).is_empty());
        let resting = cube_at(0.5, [0.25, 0.25, 1.5]);
        assert!(closest_pair(&a, &resting).unwrap().distance < 1e-12);
        assert!(!intersects(&a, &resting));

        let inner = cube_at(0.5, [0.25, 0.0, 0.0]);
        let hit = closest_pair(&a, &inner).unwrap();
        assert_eq!(hit.distance, 0.25);
        assert_eq!((hit.point_a[0], hit.point_b[0]), (1.0, 0.75));
        assert!(!intersects(&a, &inner));
        let (corners, _) = soup(
            &author::cube(0.5),
            &with_translation(&identity(), [0.25, 0.0, 0.0]),
        );
        assert!(corners.iter().all(|&p| a.contains(p)));
        let (corners, _) = soup(&author::cube(1.0), &identity());
        assert!(corners.iter().all(|&p| !inner.contains(p)));
    }

    #[test]
    fn rotated_cubes() {
        let a = cube_at(1.0, [0.0; 3]);
        let quarter = std::f64::consts::FRAC_PI_4;
        // An edge of the turned cube faces the other's side.
        let b = bvh_of(&author::cube(1.0), &rotation_z(quarter, [4.0, 0.0, 0.0]));
        let hit = closest_pair(&a, &b).unwrap();
        assert!(
            (hit.distance - (3.0 - 2.0f64.sqrt())).abs() < 1e-12,
            "{}",
            hit.distance
        );
        assert!(
            (hit.point_a[0] - 1.0).abs() < 1e-12
                && (hit.point_b[0] - (4.0 - 2.0f64.sqrt())).abs() < 1e-12
        );
        // Both turned: edge against edge along the diagonal.
        let c = bvh_of(&author::cube(1.0), &rotation_z(quarter, [0.0; 3]));
        let hit = closest_pair(&c, &b).unwrap();
        assert!((hit.distance - (4.0 - 2.0 * 2.0f64.sqrt())).abs() < 1e-12);
        let near = bvh_of(&author::cube(1.0), &rotation_z(quarter, [2.2, 0.0, 0.0]));
        assert_eq!(closest_pair(&a, &near).unwrap().distance, 0.0);
        assert!(intersects(&a, &near));
        for angle in [0.1, 0.7, 1.3, 2.9] {
            let turned = bvh_of(&author::cube(1.0), &rotation_z(angle, [0.0, 5.0, 0.0]));
            let reach = (angle.sin().abs() + angle.cos().abs()) * 1.0;
            let hit = closest_pair(&a, &turned).unwrap();
            assert!(
                (hit.distance - (4.0 - reach)).abs() < 1e-12,
                "angle {angle}: {}",
                hit.distance
            );
        }
    }

    #[test]
    fn spheres_within_the_tessellation_bound() {
        let (segments, rings) = (32u32, 16u32);
        let sphere = author::uv_sphere(1.0, segments, rings);
        let facet = 0.5
            * (std::f64::consts::PI / f64::from(rings))
                .hypot(std::f64::consts::TAU / f64::from(segments));
        let sag = 1.0 - facet.cos();
        let a = bvh_of(&sphere, &identity());
        assert_eq!(
            a.len(),
            (segments * 2 + segments * (rings - 2) * 2) as usize
        );
        for centre in [
            [3.0, 0.0, 0.0],
            [0.0, 0.0, 2.5],
            [1.7, -2.1, 0.9],
            [-2.0, 2.0, -2.0],
            [0.4, 0.3, 2.2],
        ] {
            let b = bvh_of(&sphere, &with_translation(&identity(), centre));
            let gap = length(centre) - 2.0;
            let hit = closest_pair(&a, &b).unwrap();
            assert!(
                hit.distance > gap - 1e-6 && hit.distance < gap + 2.0 * sag + 1e-6,
                "{centre:?}: {}",
                hit.distance
            );
            assert!(!intersects(&a, &b));
        }
        let overlapping = bvh_of(&sphere, &with_translation(&identity(), [1.2, 0.5, 0.1]));
        assert_eq!(closest_pair(&a, &overlapping).unwrap().distance, 0.0);
        let segments = intersection_segments(&a, &overlapping);
        // The spheres meet in a circle of radius sqrt(1 - (d / 2)^2).
        let half = 0.5 * length([1.2, 0.5, 0.1]);
        let circle = std::f64::consts::TAU * (1.0 - half * half).sqrt();
        let traced: f64 = segments.iter().map(|[p, q]| distance(*p, *q)).sum();
        assert!(
            traced > 0.97 * circle && traced < circle,
            "{traced} of {circle}"
        );

        let mut seed = 5;
        for _ in 0..400 {
            let p = point(&mut seed, 1.3, [0.0; 3]);
            let r = length(p);
            if r < 1.0 - sag - 1e-6 {
                assert!(a.contains(p), "{p:?}");
            } else if r > 1.0 + 1e-6 {
                assert!(!a.contains(p), "{p:?}");
            }
            let nearest = a.closest_point(p).unwrap().distance;
            assert!(
                nearest > (r - 1.0).abs() - sag - 1e-6 && nearest < (r - 1.0).abs() + sag + 1e-6
            );
        }
        // Rays through the poles and the seam pass corners and edges shared by many faces.
        for p in [
            [0.0; 3],
            [0.0, 0.0, 0.5],
            [0.5, 0.0, 0.0],
            [0.0, 0.0, -0.99],
        ] {
            assert!(a.contains(p), "{p:?}");
        }
        for p in [
            [0.0, 0.0, 1.01],
            [1.01, 0.0, 0.0],
            [0.0, 0.0, -3.0],
            [0.9, 0.9, 0.0],
        ] {
            assert!(!a.contains(p), "{p:?}");
        }
    }

    #[test]
    fn rays_against_a_cube() {
        let cube = cube_at(1.0, [0.0; 3]);
        let x = [1.0, 0.0, 0.0];
        let outside = cube.raycast([-5.0, 0.2, 0.3], x, f64::INFINITY).unwrap();
        assert_eq!(outside.t, 4.0);
        assert_eq!(outside.point, [-1.0, 0.2, 0.3]);
        assert_eq!(outside.normal, [-1.0, 0.0, 0.0]);
        assert_eq!(
            cube.triangle(outside.triangle).unwrap().map(|p| p[0]),
            [-1.0; 3]
        );
        let inside = cube.raycast([0.0, 0.2, 0.3], x, f64::INFINITY).unwrap();
        assert_eq!((inside.t, inside.normal), (1.0, [1.0, 0.0, 0.0]));
        assert_eq!(cube.raycast([-5.0, 0.2, 0.3], x, 3.0), None);
        assert_eq!(
            cube.raycast([-5.0, 0.2, 0.3], x, 4.0).map(|hit| hit.t),
            Some(4.0)
        );
        assert_eq!(
            cube.raycast([-5.0, 0.2, 0.3], [0.0, 1.0, 0.0], f64::INFINITY),
            None
        );
        assert_eq!(
            cube.raycast([-5.0, 0.2, 0.3], [-1.0, 0.0, 0.0], f64::INFINITY),
            None
        );
        // The parameter is in units of the direction's length.
        assert_eq!(
            cube.raycast([-5.0, 0.2, 0.3], [2.0, 0.0, 0.0], f64::INFINITY)
                .unwrap()
                .t,
            2.0
        );
        let through: Vec<f64> = cube
            .raycast_all([-5.0, 0.2, 0.3], x, f64::INFINITY)
            .iter()
            .map(|h| h.t)
            .collect();
        assert_eq!(through, [4.0, 6.0]);
        assert_eq!(cube.raycast_all([-5.0, 0.2, 0.3], x, 5.0).len(), 1);
        // Along a face diagonal both triangles of the face are met; one hit is reported.
        let diagonal = cube.raycast([-5.0, 0.0, 0.0], x, f64::INFINITY).unwrap();
        assert_eq!(diagonal.t, 4.0);
        let slanted = normalize([1.0, 0.5, 0.25]);
        let hit = cube
            .raycast([-3.0, -1.0, -0.5], slanted, f64::INFINITY)
            .unwrap();
        assert!((hit.point[0] + 1.0).abs() < 1e-12 && (hit.t - 2.0 / slanted[0]).abs() < 1e-12);

        assert!(cube.contains([0.0; 3]) && cube.contains([0.9, -0.9, 0.9]));
        assert!(!cube.contains([1.1, 0.0, 0.0]) && !cube.contains([0.0, 0.0, -7.0]));
    }

    #[test]
    fn half_offset_cubes_cross_along_three_units() {
        let a = cube_at(0.5, [0.5; 3]);
        let b = cube_at(0.5, [1.0; 3]);
        let segments = intersection_segments(&a, &b);
        let total: f64 = segments.iter().map(|[p, q]| distance(*p, *q)).sum();
        assert!((total - 3.0).abs() < 1e-12, "{total}");
        for [p, q] in &segments {
            for end in [p, q] {
                assert!(a.closest_point(*end).unwrap().distance < 1e-12);
                assert!(b.closest_point(*end).unwrap().distance < 1e-12);
            }
        }
        let pairs = intersecting_pairs(&a, &b, usize::MAX);
        assert_eq!(pairs.len(), segments.len());
        assert!(pairs.windows(2).all(|pair| pair[0] < pair[1]));
        assert_eq!(intersecting_pairs(&a, &b, 2).len(), 2);
        assert!(intersecting_pairs(&a, &b, 0).is_empty());
        assert!(intersects(&a, &b) && intersects(&b, &a));
        assert_eq!(closest_pair(&a, &b).unwrap().distance, 0.0);
        assert!(a.contains([0.75; 3]) && b.contains([0.75; 3]) && !a.contains([1.25; 3]));
    }

    #[test]
    fn triangle_contacts() {
        let floor = [[-2.0, -2.0, 0.0], [2.0, -2.0, 0.0], [0.0, 2.0, 0.0]];
        let through = [[0.0, 0.0, -1.0], [0.0, 0.0, 1.0], [1.0, 0.0, 1.0]];
        let [p, q] = tri_tri_crossing(floor, through).unwrap();
        assert!((distance(p, q) - 0.5).abs() < 1e-12 && p[2].abs() < 1e-12 && q[2].abs() < 1e-12);
        assert_eq!(tri_tri_distance(floor, through).0, 0.0);
        // Standing on the plane with an edge, or with a corner: a meeting, not a crossing.
        let standing = [[0.0, 0.0, 0.0], [0.5, 0.0, 0.0], [0.0, 0.0, 1.0]];
        assert_eq!(
            tri_tri_intersection(floor, standing),
            Some([[0.0; 3], [0.5, 0.0, 0.0]])
        );
        assert_eq!(tri_tri_crossing(floor, standing), None);
        let tip = [[0.0, 0.0, 0.0], [0.5, 0.0, 1.0], [0.0, 0.5, 1.0]];
        assert_eq!(tri_tri_intersection(floor, tip), Some([[0.0; 3], [0.0; 3]]));
        assert_eq!(tri_tri_crossing(floor, tip), None);
        assert_eq!(tri_tri_distance(floor, tip), (0.0, [0.0; 3], [0.0; 3]));
        // Coplanar triangles share no segment, yet are at distance zero when they overlap.
        let coplanar = [[-1.0, -1.0, 0.0], [1.0, -1.0, 0.0], [0.0, 5.0, 0.0]];
        assert_eq!(tri_tri_intersection(floor, coplanar), None);
        assert_eq!(tri_tri_distance(floor, coplanar).0, 0.0);
        assert_eq!(tri_tri_intersection(floor, floor), None);
        assert_eq!(tri_tri_distance(floor, floor).0, 0.0);
        let lifted = coplanar.map(|p| add(p, [0.0, 0.0, 0.75]));
        assert_eq!(tri_tri_intersection(floor, lifted), None);
        assert_eq!(tri_tri_distance(floor, lifted).0, 0.75);
        // The planes cross but the triangles are apart along the shared line.
        let aside = through.map(|p| add(p, [5.0, 0.0, 0.0]));
        assert_eq!(tri_tri_intersection(floor, aside), None);
        assert!((tri_tri_distance(floor, aside).0 - 16.0 / 20.0f64.sqrt()).abs() < 1e-12);
        assert_eq!(
            ray_triangle([0.2, 0.2, 1.0], [0.0, 0.0, -1.0], floor).map(|hit| hit.0),
            Some(1.0)
        );
        assert_eq!(ray_triangle([0.2, 0.2, 1.0], [0.0, 0.0, 1.0], floor), None);
        assert_eq!(ray_triangle([0.2, 0.2, 1.0], [1.0, 0.0, 0.0], floor), None);
    }

    #[test]
    fn a_surface_does_not_cross_itself_along_shared_edges() {
        for geometry in [author::cube(1.0), author::uv_sphere(1.0, 24, 12)] {
            let m = rotation_z(0.37, [0.3, -1.1, 0.7]);
            let (a, b) = (bvh_of(&geometry, &m), bvh_of(&geometry, &m));
            assert!(!intersects(&a, &b));
            assert!(intersecting_pairs(&a, &a, usize::MAX).is_empty());
            assert_eq!(closest_pair(&a, &b).unwrap().distance, 0.0);
        }
        // Two fins through each other do cross, and each pair is reported both ways round.
        let positions = [
            [-1.0, 0.0, -1.0],
            [1.0, 0.0, -1.0],
            [0.0, 0.0, 1.0],
            [0.0, -1.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 3.0],
            [1.0, -1.0, 4.0],
            [1.0, 1.0, 4.0],
        ];
        let fins = TriBvh::build(&positions, &[[0, 1, 2], [3, 4, 5], [5, 6, 7]]);
        assert_eq!(
            intersecting_pairs(&fins, &fins, usize::MAX),
            [(0, 1), (1, 0)]
        );
        let neighbours = (fins.triangle(1).unwrap(), fins.triangle(2).unwrap());
        assert_eq!(
            tri_tri_distance(neighbours.0, neighbours.1),
            (0.0, positions[5], positions[5])
        );
        assert_eq!(tri_tri_crossing(neighbours.0, neighbours.1), None);
    }

    #[test]
    fn unusable_triangles_are_left_out() {
        let positions = [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [2.0, 0.0, 0.0],
            [f64::NAN, 0.0, 0.0],
            [0.0, 0.0, 5.0],
        ];
        let triangles = [
            [0, 1, 3],
            [0, 1, 99],
            [0, 1, 4],
            [1, 1, 2],
            [0, 1, 2],
            [0, 2, 5],
        ];
        let bvh = TriBvh::build(&positions, &triangles);
        assert_eq!(bvh.len(), 2);
        assert!(!bvh.is_empty());
        for skipped in [0, 1, 2, 3, 6, 77] {
            assert_eq!(bvh.triangle(skipped), None);
        }
        assert_eq!(
            bvh.triangle(4),
            Some([positions[0], positions[1], positions[2]])
        );
        assert_eq!(bvh.closest_point([0.2, 0.2, -3.0]).unwrap().triangle, 4);
        assert_eq!(
            bvh.raycast([-1.0, 0.5, 2.0], [1.0, 0.0, 0.0], 10.0)
                .unwrap()
                .triangle,
            5
        );

        let empty = TriBvh::build(&positions, &[[0, 1, 3]]);
        assert!(empty.is_empty() && empty.bounds().is_none());
        assert_eq!(empty.closest_point([0.0; 3]), None);
        assert_eq!(empty.raycast([0.0; 3], [1.0, 0.0, 0.0], 1.0), None);
        assert!(empty.raycast_all([0.0; 3], [1.0, 0.0, 0.0], 1.0).is_empty());
        assert!(!empty.contains([0.0; 3]));
        assert_eq!(closest_pair(&empty, &bvh), None);
        assert_eq!(closest_pair(&bvh, &empty), None);
        assert!(!intersects(&bvh, &empty) && intersection_segments(&empty, &bvh).is_empty());
    }

    #[test]
    fn large_surfaces_stay_exact() {
        let sphere = author::uv_sphere(1.0, 96, 48);
        let a = bvh_of(&sphere, &identity());
        let b = bvh_of(&sphere, &with_translation(&identity(), [2.5, 0.4, -0.3]));
        assert_eq!(a.len(), 96 * 2 + 96 * 46 * 2);
        let hit = closest_pair(&a, &b).unwrap();
        let (mut scan, mut slots) = (f64::INFINITY, (0, 0));
        // The closest pair lies between the facing caps; scan those.
        let facing = |bvh: &TriBvh, towards: V3| -> Vec<(u32, [V3; 3])> {
            (0..bvh.len() as u32)
                .filter_map(|i| Some((i, bvh.triangle(i)?)))
                .filter(|(_, t)| dot(sub(t[0], towards), sub(t[0], towards)) < 1.0)
                .collect()
        };
        let direction = normalize([2.5, 0.4, -0.3]);
        for (i, ta) in facing(&a, direction) {
            for (j, tb) in facing(&b, sub([2.5, 0.4, -0.3], direction)) {
                let d = tri_tri_distance(ta, tb).0;
                if d < scan {
                    (scan, slots) = (d, (i, j));
                }
            }
        }
        assert!(
            (hit.distance - scan).abs() < 1e-12,
            "{} != {scan} at {slots:?}",
            hit.distance
        );
        assert!(hit.distance > length([2.5, 0.4, -0.3]) - 2.0);
    }

    /// The closest point of a triangle's three edges, which is all of a triangle without
    /// width.
    fn closest_on_edges(p: V3, tri: [V3; 3]) -> V3 {
        let mut best = (f64::INFINITY, tri[0]);
        for i in 0..3 {
            let q = closest_point_on_segment(p, tri[i], tri[(i + 1) % 3]);
            if distance(p, q) < best.0 {
                best = (distance(p, q), q);
            }
        }
        best.1
    }

    #[test]
    fn a_sliver_is_measured_as_its_edges() {
        // Corners within rounding of one line, yet with an area above zero.
        let tri = [
            [0.1, 0.9, 0.1],
            [0.2, 0.20000000000000007, 1.2000000000000002],
            [0.4, -1.1999999999999997, 3.4000000000000004],
        ];
        let p = [1.0, 1.0, 1.0];
        let q = closest_point_on_triangle(p, tri);
        assert!(distance(q, closest_on_edges(p, tri)) < 1e-12, "{q:?}");
        assert!(distance(q, [0.1591, 0.4865, 0.7497]) < 1e-4, "{q:?}");
        assert!((distance(p, q) - 1.0166).abs() < 1e-4, "{q:?}");

        let bvh = TriBvh::build(&tri, &[[0, 1, 2]]);
        assert_eq!(bvh.len(), 1);
        let hit = bvh.closest_point(p).unwrap();
        assert!((hit.distance - distance(p, q)).abs() < 1e-12);
        let (d, on_sliver, _) = tri_tri_distance(tri, [p, [1.0, 2.0, 1.0], [1.0, 1.0, 2.0]]);
        assert!((d - distance(p, q)).abs() < 1e-9 && distance(on_sliver, q) < 1e-9);
    }

    #[test]
    fn near_collinear_triangles_match_their_edges() {
        let mut seed = 77;
        let widths = [0.0, 1e-16, 1e-14, 1e-12, 1e-10, 1e-8, 1e-6, 1e-4];
        let mut rounds = 0;
        for round in 0..4000 {
            let width = widths[round % widths.len()];
            let a = point(&mut seed, 1.0, [0.0; 3]);
            let along = normalize(point(&mut seed, 1.0, [0.0; 3]));
            let across = normalize(cross(along, point(&mut seed, 1.0, [0.0; 3])));
            if (length(along) - 1.0).abs() > 1e-9 || (length(across) - 1.0).abs() > 1e-9 {
                continue;
            }
            // Either sign: `a` is an end of the sliver or lies between the other corners.
            let reach = |s: &mut u64| {
                let x = next(s);
                x.signum() * (0.2 + x.abs())
            };
            let b = add(a, scale(along, reach(&mut seed)));
            let c = add(add(a, scale(along, reach(&mut seed))), scale(across, width));
            let p = point(&mut seed, 2.0, a);
            for tri in [[a, b, c], [b, c, a], [c, a, b], [a, c, b]] {
                let q = closest_point_on_triangle(p, tri);
                let on_edges = closest_on_edges(p, tri);
                let what = format!("round {round}, width {width}: {p:?} {tri:?} gave {q:?}");
                // On the triangle, never farther than its edges and closer by no more than
                // the sliver is wide.
                assert!(
                    distance(q, closest_on_edges(q, tri)) <= width + 1e-12,
                    "{what}"
                );
                let (d, edge) = (distance(p, q), distance(p, on_edges));
                assert!(d <= edge + 1e-12 && d >= edge - width - 1e-12, "{what}");
                // No corner is on the far side of the closest point.
                for corner in tri {
                    assert!(dot(sub(p, q), sub(corner, q)) <= 1e-7, "{what}");
                }
            }
            rounds += 1;
        }
        assert!(rounds > 3900, "{rounds}");
    }

    #[test]
    fn distances_survive_squares_that_leave_the_range() {
        // A point farther than a square can hold.
        let cube = cube_at(1.0, [0.0; 3]);
        let hit = cube.closest_point([1e155, 0.0, 0.0]).expect("a far point");
        assert!((hit.distance / 1e155 - 1.0).abs() < 1e-12, "{hit:?}");
        assert!(hit.point.iter().all(|x| x.abs() <= 1.0 + 1e-9), "{hit:?}");
        let hit = cube
            .closest_point([-3e200, 4e200, 0.0])
            .expect("a far point");
        assert!((hit.distance / 5e200 - 1.0).abs() < 1e-12, "{hit:?}");

        // Two surfaces that far apart.
        let far = bvh_of(
            &author::cube(1.0),
            &with_translation(&identity(), [1e160, 0.0, 0.0]),
        );
        let pair = closest_pair(&cube, &far).expect("far surfaces");
        assert!((pair.distance / 1e160 - 1.0).abs() < 1e-12, "{pair:?}");
        assert!((closest_pair(&far, &cube).unwrap().distance / 1e160 - 1.0).abs() < 1e-12);

        // Whole scenes at a magnitude whose squares overflow or underflow: a unit cube and
        // one three units beside it, scaled.
        for size in [1e160, 1e80, 1.0, 1e-80, 1e-170, 1e-300] {
            let scaled = |centre: V3| {
                let mut m = with_translation(&identity(), scale(centre, size));
                for (i, row) in m.iter_mut().enumerate().take(3) {
                    row[i] = size;
                }
                bvh_of(&author::cube(1.0), &m)
            };
            let (a, b) = (scaled([0.0; 3]), scaled([5.0, 0.5, 0.0]));
            assert_eq!((a.len(), b.len()), (12, 12), "size {size}");
            let pair = closest_pair(&a, &b).expect("surfaces");
            assert!(
                (pair.distance / size - 3.0).abs() < 1e-9,
                "size {size}: {pair:?}"
            );
            assert!((distance(pair.point_a, pair.point_b) / size - 3.0).abs() < 1e-9);
            // Over a face, over an edge and beyond a corner.
            for (p, expected) in [
                ([0.25, -0.5, 4.0], 3.0),
                ([3.0, 3.0, 0.5], 8.0f64.sqrt()),
                ([2.0, 3.0, -3.0], 3.0),
            ] {
                let hit = a.closest_point(scale(p, size)).expect("a point");
                assert!(
                    (hit.distance / size - expected).abs() < 1e-9,
                    "size {size}, {p:?}: {hit:?}"
                );
                assert!((distance(hit.point, scale(p, size)) / size - expected).abs() < 1e-9);
            }
        }
    }

    /// Folds the bits of `values` into `digest` (FNV-1a).
    fn fold(digest: &mut u64, values: &[f64]) {
        for value in values {
            for byte in value.to_bits().to_le_bytes() {
                *digest = (*digest ^ u64::from(byte)).wrapping_mul(0x0000_0100_0000_01b3);
            }
        }
    }

    fn flag(value: bool) -> f64 {
        f64::from(u8::from(value))
    }

    /// A random soup of `count` triangles around `centre`.
    fn random_soup(seed: &mut u64, count: u32, centre: V3) -> TriBvh {
        let positions: Vec<V3> = (0..count)
            .flat_map(|_| triangle(seed, 0.6, centre))
            .collect();
        let triangles: Vec<[u32; 3]> = (0..count).map(|i| [3 * i, 3 * i + 1, 3 * i + 2]).collect();
        TriBvh::build(&positions, &triangles)
    }

    /// The bits of everything a fixed battery of queries returns at ordinary scale, folded
    /// by family: distances, contacts, rays and the queries of a hierarchy. The geometry is
    /// made with exact arithmetic only, so the digests are the same on every machine.
    fn ordinary_digests() -> [u64; 4] {
        let mut out = [0xcbf2_9ce4_8422_2325u64; 4];
        let mut seed = 4242;
        for round in 0..2000 {
            let spread = [0.0, 0.5, 1.5][round % 3];
            let a = triangle(&mut seed, 1.5, [0.0; 3]);
            let b = triangle(&mut seed, 1.5, [spread, 0.0, 0.0]);
            let p = point(&mut seed, 3.0, [0.0; 3]);
            let dir = point(&mut seed, 1.0, [0.0; 3]);

            fold(&mut out[0], &closest_point_on_segment(p, a[0], a[1]));
            fold(&mut out[0], &closest_point_on_triangle(p, a));
            let (on_a, on_b) = segment_segment_closest(a[0], a[1], b[0], b[1]);
            fold(&mut out[0], &on_a);
            fold(&mut out[0], &on_b);
            let (d, on_a, on_b) = tri_tri_distance(a, b);
            fold(&mut out[0], &[d]);
            fold(&mut out[0], &on_a);
            fold(&mut out[0], &on_b);

            for found in [tri_tri_intersection(a, b), tri_tri_crossing(a, b)] {
                match found {
                    Some([lo, hi]) => {
                        fold(&mut out[1], &lo);
                        fold(&mut out[1], &hi);
                    }
                    None => fold(&mut out[1], &[-1.0]),
                }
            }

            match ray_triangle(p, dir, a) {
                Some((t, u, v)) => fold(&mut out[2], &[t, u, v]),
                None => fold(&mut out[2], &[-1.0]),
            }
        }

        let soup = random_soup(&mut seed, 400, [0.2, -0.1, 0.4]);
        let cube = cube_at(0.75, [0.5, 0.25, 0.125]);
        let digest = &mut out[3];
        for _ in 0..300 {
            let p = point(&mut seed, 2.0, [0.0; 3]);
            let dir = normalize(point(&mut seed, 1.0, [0.0; 3]));
            for surface in [&soup, &cube] {
                let hit = surface.closest_point(p).unwrap();
                fold(digest, &hit.point);
                fold(digest, &[hit.distance, f64::from(hit.triangle)]);
                fold(digest, &[flag(surface.contains(p))]);
                match surface.raycast(p, dir, 10.0) {
                    Some(hit) => {
                        fold(digest, &[hit.t, f64::from(hit.triangle)]);
                        fold(digest, &hit.point);
                        fold(digest, &hit.normal);
                    }
                    None => fold(digest, &[-1.0]),
                }
                for hit in surface.raycast_all(p, dir, 10.0) {
                    fold(digest, &[hit.t, f64::from(hit.triangle)]);
                    fold(digest, &hit.normal);
                }
            }
        }
        for offset in [
            [0.5, 0.25, 0.125],
            [3.0, 0.0, 0.0],
            [1.5, 1.5, 1.5],
            [0.0, 0.0, 0.25],
        ] {
            let other = cube_at(0.75, offset);
            for surface in [&soup, &cube] {
                let pair = closest_pair(surface, &other).unwrap();
                fold(digest, &[pair.distance]);
                fold(digest, &[f64::from(pair.tri_a), f64::from(pair.tri_b)]);
                fold(digest, &pair.point_a);
                fold(digest, &pair.point_b);
                fold(digest, &[flag(intersects(surface, &other))]);
                for (i, j) in intersecting_pairs(surface, &other, 10_000) {
                    fold(digest, &[f64::from(i), f64::from(j)]);
                }
                for [lo, hi] in intersection_segments(surface, &other) {
                    fold(digest, &lo);
                    fold(digest, &hi);
                }
            }
        }
        out
    }

    #[test]
    fn ordinary_coordinates_are_measured_bit_for_bit_as_before() {
        // What the battery returned when no entry point scaled anything.
        assert_eq!(
            ordinary_digests(),
            [
                0x4683_7b07_4145_eb10,
                0xace2_3c30_46bb_75c9,
                0x32d7_d0d2_8602_8c1a,
                0xb797_bd7b_405d_4735,
            ]
        );
        // Each entry point is its plain arithmetic there, to the bit.
        let (mut entry, mut plain) = (0u64, 0u64);
        let mut seed = 99;
        for _ in 0..2000 {
            let a = triangle(&mut seed, 1.5, [0.0; 3]);
            let b = triangle(&mut seed, 1.5, [0.5, 0.0, 0.0]);
            let p = point(&mut seed, 3.0, [0.0; 3]);
            let dir = point(&mut seed, 1.0, [0.0; 3]);
            fold(&mut entry, &closest_point_on_segment(p, a[0], a[1]));
            fold(&mut plain, &plain_point_on_segment(p, a[0], a[1]));
            fold(&mut entry, &closest_point_on_triangle(p, a));
            fold(&mut plain, &plain_point_on_triangle(p, a));
            for (digest, (on_a, on_b)) in [
                (&mut entry, segment_segment_closest(a[0], a[1], b[0], b[1])),
                (&mut plain, plain_segment_pair(a[0], a[1], b[0], b[1])),
            ] {
                fold(digest, &on_a);
                fold(digest, &on_b);
            }
            for (digest, (d, on_a, on_b)) in [
                (&mut entry, tri_tri_distance(a, b)),
                (&mut plain, plain_tri_tri_distance(a, b)),
            ] {
                fold(digest, &[d]);
                fold(digest, &on_a);
                fold(digest, &on_b);
            }
            for (digest, found) in [
                (&mut entry, contact(&a, &b)),
                (&mut plain, plain_contact(&a, &b)),
            ] {
                match found {
                    Some(([lo, hi], crossing)) => {
                        fold(digest, &lo);
                        fold(digest, &hi);
                        fold(digest, &[flag(crossing)]);
                    }
                    None => fold(digest, &[-1.0]),
                }
            }
            for (digest, found) in [
                (&mut entry, ray_plane(p, dir, &a)),
                (&mut plain, plain_ray_plane(p, dir, &a)),
            ] {
                match found {
                    Some((t, u, v)) => fold(digest, &[t, u, v]),
                    None => fold(digest, &[-1.0]),
                }
            }
        }
        assert_eq!(entry, plain);
    }

    /// Sizes whose products leave the range of a float, and one that needs no care: about
    /// 1e60, 1e100 and 1e200 and their inverses, as powers of two, which scale the corners
    /// without rounding them.
    fn sizes() -> [f64; 7] {
        [0, 200, 332, 664, -200, -332, -664].map(|exponent| 2f64.powi(exponent))
    }

    fn sized(tri: [V3; 3], size: f64) -> [V3; 3] {
        tri.map(|p| scale(p, size))
    }

    /// `geometry` at `size` times its size, moved by `centre` times `size`.
    fn sized_bvh(geometry: &author::MeshGeometry, centre: V3, size: f64) -> TriBvh {
        let mut m = with_translation(&identity(), scale(centre, size));
        for (i, row) in m.iter_mut().enumerate().take(3) {
            row[i] = size;
        }
        bvh_of(geometry, &m)
    }

    /// Whether `found` is `expected` times `size`, to nine digits of the size.
    fn near(found: V3, expected: V3, size: f64) -> bool {
        distance(scale(found, 1.0 / size), expected) < 1e-9
    }

    const FLOOR: [V3; 3] = [[-1.0, -1.0, 0.0], [1.0, -1.0, 0.0], [0.0, 1.0, 0.0]];
    const BLADE: [V3; 3] = [[0.0, -0.5, -1.0], [0.0, 0.5, -1.0], [0.0, 0.0, 1.0]];

    #[test]
    fn crossings_are_found_at_any_size() {
        for size in sizes() {
            let (floor, blade) = (sized(FLOOR, size), sized(BLADE, size));
            for found in [
                tri_tri_crossing(floor, blade),
                tri_tri_intersection(blade, floor),
            ] {
                let [lo, hi] = found.unwrap_or_else(|| panic!("size {size}: no crossing"));
                let (lo, hi) = if lo[1] <= hi[1] { (lo, hi) } else { (hi, lo) };
                assert!(
                    near(lo, [0.0, -0.25, 0.0], size) && near(hi, [0.0, 0.25, 0.0], size),
                    "size {size}: {lo:?} {hi:?}"
                );
            }
            // Beside the floor, in a plane that is not parallel to it.
            let beside = sized(BLADE.map(|p| add(p, [0.0, 5.0, 0.0])), size);
            assert_eq!(tri_tri_intersection(floor, beside), None, "size {size}");
            assert_eq!(tri_tri_crossing(beside, floor), None, "size {size}");
            // Touching in one corner is a meeting, not a crossing.
            let touching = sized(BLADE.map(|p| add(p, [0.0, 0.0, 1.0])), size);
            assert!(
                tri_tri_intersection(floor, touching).is_some(),
                "size {size}"
            );
            assert_eq!(tri_tri_crossing(floor, touching), None, "size {size}");

            let cube = author::cube(1.0);
            let unit = (
                sized_bvh(&cube, [0.0; 3], 1.0),
                sized_bvh(&cube, [1.25, 0.75, 0.5], 1.0),
            );
            let (a, b) = (
                sized_bvh(&cube, [0.0; 3], size),
                sized_bvh(&cube, [1.25, 0.75, 0.5], size),
            );
            assert!(intersects(&a, &b) && intersects(&b, &a), "size {size}");
            let pairs = intersecting_pairs(&a, &b, usize::MAX);
            assert!(!pairs.is_empty(), "size {size}");
            assert_eq!(pairs, intersecting_pairs(&unit.0, &unit.1, usize::MAX));
            let segments = intersection_segments(&a, &b);
            let expected = intersection_segments(&unit.0, &unit.1);
            assert_eq!(segments.len(), expected.len(), "size {size}");
            for (found, expected) in segments.iter().zip(&expected) {
                assert!(
                    near(found[0], expected[0], size) && near(found[1], expected[1], size),
                    "size {size}: {found:?} is not {expected:?}"
                );
            }
            let apart = sized_bvh(&cube, [5.0, 0.0, 0.0], size);
            assert!(!intersects(&a, &apart), "size {size}");
            assert!(intersection_segments(&a, &apart).is_empty());
        }
    }

    #[test]
    fn rays_and_containment_hold_at_any_size() {
        let ball = author::uv_sphere(1.0, 16, 8);
        for size in sizes() {
            // Through the floor from above; the weights do not depend on the size.
            let origin = scale([0.25, -0.5, 5.0], size);
            let (t, u, v) = ray_triangle(origin, [0.0, 0.0, -1.0], sized(FLOOR, size))
                .unwrap_or_else(|| panic!("size {size}: the ray misses"));
            assert!((t / size - 5.0).abs() < 1e-9, "size {size}: {t}");
            assert!((u - 0.5).abs() < 1e-9 && (v - 0.25).abs() < 1e-9, "{u} {v}");
            // A direction of that length reaches it at a parameter of five.
            let (t, _, _) = ray_triangle(origin, [0.0, 0.0, -size], sized(FLOOR, size))
                .unwrap_or_else(|| panic!("size {size}: the long ray misses"));
            assert!((t - 5.0).abs() < 1e-9, "size {size}: {t}");
            assert_eq!(
                ray_triangle(origin, [0.0, 0.0, 1.0], sized(FLOOR, size)),
                None
            );
            let beside = scale([3.0, 3.0, 5.0], size);
            assert_eq!(
                ray_triangle(beside, [0.0, 0.0, -1.0], sized(FLOOR, size)),
                None
            );

            let solid = sized_bvh(&ball, [2.0, 0.0, 0.0], size);
            assert_eq!(solid.len(), 16 * 2 + 16 * 6 * 2, "size {size}");
            let above = scale([2.0, 0.0, 5.0], size);
            let hit = solid
                .raycast(above, [0.0, 0.0, -1.0], f64::INFINITY)
                .unwrap_or_else(|| panic!("size {size}: the ray misses the ball"));
            assert!((hit.t / size - 4.0).abs() < 1e-6, "size {size}: {}", hit.t);
            assert!(near(hit.point, [2.0, 0.0, 1.0], size), "size {size}");
            assert!((length(hit.normal) - 1.0).abs() < 1e-12, "{:?}", hit.normal);
            assert!(hit.normal[2] > 0.9, "size {size}: {:?}", hit.normal);
            // The ray enters at the pole and leaves at the other, through every triangle
            // of both fans.
            let through = solid.raycast_all(above, [0.0, 0.0, -1.0], f64::INFINITY);
            assert_eq!(through.len(), 32, "size {size}");
            assert!((through[0].t / size - 4.0).abs() < 1e-6);
            assert!((through[31].t / size - 6.0).abs() < 1e-6);
            assert!(
                solid.raycast(above, [0.0, 0.0, -1.0], 3.0 * size).is_none(),
                "size {size}"
            );
            assert!(
                solid
                    .raycast(above, [0.0, 0.0, 1.0], f64::INFINITY)
                    .is_none()
            );

            for (p, inside) in [
                ([2.0, 0.0, 0.0], true),
                ([2.5, 0.25, -0.375], true),
                ([1.25, 0.125, 0.25], true),
                // Within the box of the ball, outside the ball.
                ([2.875, 0.875, 0.875], false),
                ([1.125, -0.875, 0.75], false),
                ([4.0, 0.0, 0.0], false),
            ] {
                assert_eq!(solid.contains(scale(p, size)), inside, "size {size}: {p:?}");
            }
        }
    }

    #[test]
    fn distances_hold_at_any_size() {
        for size in sizes() {
            let at = |p: V3| scale(p, size);
            assert!(
                near(
                    closest_point_on_segment(
                        at([0.5, 2.0, 0.0]),
                        at([0.0; 3]),
                        at([1.0, 0.0, 0.0])
                    ),
                    [0.5, 0.0, 0.0],
                    size
                ),
                "size {size}"
            );
            assert!(near(
                closest_point_on_segment(at([4.0, 2.0, 0.0]), at([0.0; 3]), at([1.0, 0.0, 0.0])),
                [1.0, 0.0, 0.0],
                size
            ));
            for (p, expected) in [
                ([0.25, -0.5, 3.0], [0.25, -0.5, 0.0]),
                ([0.0, -3.0, 1.0], [0.0, -1.0, 0.0]),
                ([-4.0, -4.0, 0.5], [-1.0, -1.0, 0.0]),
                ([2.0, 1.0, 0.0], [0.4, 0.2, 0.0]),
            ] {
                let q = closest_point_on_triangle(at(p), sized(FLOOR, size));
                assert!(near(q, expected, size), "size {size}, {p:?}: {q:?}");
            }
            let (on_x, on_y) = segment_segment_closest(
                at([0.0; 3]),
                at([1.0, 0.0, 0.0]),
                at([0.5, -1.0, 2.0]),
                at([0.5, 1.0, 2.0]),
            );
            assert!(
                near(on_x, [0.5, 0.0, 0.0], size) && near(on_y, [0.5, 0.0, 2.0], size),
                "size {size}: {on_x:?} {on_y:?}"
            );
            // Parallel triangles three apart, and crossing ones.
            let lifted = sized(FLOOR.map(|p| add(p, [0.25, 0.0, 3.0])), size);
            let (d, on_floor, on_lifted) = tri_tri_distance(sized(FLOOR, size), lifted);
            assert!((d / size - 3.0).abs() < 1e-9, "size {size}: {d}");
            assert!((distance(on_floor, on_lifted) / size - 3.0).abs() < 1e-9);
            let (d, shared, same) = tri_tri_distance(sized(FLOOR, size), sized(BLADE, size));
            assert_eq!(d, 0.0, "size {size}");
            assert!(
                shared == same && near(shared, [0.0; 3], size),
                "size {size}"
            );

            let cube = author::cube(1.0);
            let (a, b) = (
                sized_bvh(&cube, [0.0; 3], size),
                sized_bvh(&cube, [5.0, 0.5, 0.0], size),
            );
            let pair = closest_pair(&a, &b).expect("surfaces");
            assert!((pair.distance / size - 3.0).abs() < 1e-9, "size {size}");
            let hit = a.closest_point(at([3.0, 3.0, 0.5])).expect("a point");
            assert!(
                (hit.distance / size - 8.0f64.sqrt()).abs() < 1e-9,
                "size {size}"
            );
            assert!(near(hit.point, [1.0, 1.0, 0.5], size), "size {size}");
        }
    }
}
