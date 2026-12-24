// Closest features of points, triangles and segments. Everything is measured
// from a nearby point, so accuracy depends on the size of the features and not
// on where in the world they are. Include this source behind `core.wgsl`.

/// Closest point to `p` on the segment `a`–`b`, as the share of `b`.
fn on_segment(p: vec3f, a: vec3f, b: vec3f) -> f32 {
    let e = b - a;
    let l = dot(e, e);
    if l == 0. { return 0.; }
    return clamp(dot(p - a, e) / l, 0., 1.);
}

/// Barycentric weights of the closest point to `p` on a triangle. Weights are
/// 0 or more and sum to 1 but for rounding: weigh differences such as `b - a`,
/// not world positions. A triangle without area is treated as its edges.
fn closest_on_triangle(p: vec3f, a: vec3f, b: vec3f, c: vec3f) -> vec3f {
    let pa = a - p;
    let pb = b - p;
    let pc = c - p;
    let ab = b - a;
    let ac = c - a;
    let n = cross(ab, ac);
    let area = dot(n, n);
    let size = max(dot(ab, ab), dot(ac, ac));
    if area > 1e-10 * size * size {
        let w = vec3f(dot(n, cross(pb, pc)), dot(n, cross(pc, pa)), dot(n, cross(pa, pb)));
        if all(w > vec3f(0.)) { return w / (w.x + w.y + w.z); }
    }
    // Outside the prism over the triangle the closest point is on an edge.
    let s = vec3f(on_segment(p, a, b), on_segment(p, b, c), on_segment(p, c, a));
    let da = pa + s.x * ab;
    let db = pb + s.y * (c - b);
    let dc = pc - s.z * ac;
    let d = vec3f(dot(da, da), dot(db, db), dot(dc, dc));
    if d.x <= d.y && d.x <= d.z { return vec3f(1. - s.x, s.x, 0.); }
    if d.y <= d.z { return vec3f(0., 1. - s.y, s.y); }
    return vec3f(s.z, 0., 1. - s.z);
}

/// Closest points of the segments `a`–`b` and `c`–`d`, as the shares of `b` and
/// `d`. Parallel segments meet in the middle of their overlap, so that the
/// result does not jump between their ends.
fn closest_on_segments(a: vec3f, b: vec3f, c: vec3f, d: vec3f) -> vec2f {
    let u = b - a;
    let w = d - c;
    let r = a - c;
    let uu = dot(u, u);
    let ww = dot(w, w);
    let n = cross(u, w);
    let nn = dot(n, n);
    if nn > 1e-8 * uu * ww {
        // Both inside: the connecting line is along `n`.
        let s = dot(cross(w, r), n) / nn;
        let t = dot(cross(u, r), n) / nn;
        if s > 0. && s < 1. && t > 0. && t < 1. { return vec2f(s, t); }
    } else if uu > 0. && ww > 0. {
        let p = -dot(r, u) / uu;
        let q = p + dot(w, u) / uu;
        let lo = max(min(p, q), 0.);
        let hi = min(max(p, q), 1.);
        if lo < hi {
            let s = 0.5 * (lo + hi);
            return vec2f(s, on_segment(a + s * u, c, d));
        }
    }
    // Otherwise an end of one of them takes part.
    var best = vec2f(0., on_segment(a, c, d));
    var e = r - best.y * w;
    var least = dot(e, e);
    let t1 = on_segment(b, c, d);
    e = r + u - t1 * w;
    var l = dot(e, e);
    if l < least { least = l; best = vec2f(1., t1); }
    let s0 = on_segment(c, a, b);
    e = r + s0 * u;
    l = dot(e, e);
    if l < least { least = l; best = vec2f(s0, 0.); }
    let s1 = on_segment(d, a, b);
    e = r + s1 * u - w;
    l = dot(e, e);
    if l < least { best = vec2f(s1, 1.); }
    return best;
}