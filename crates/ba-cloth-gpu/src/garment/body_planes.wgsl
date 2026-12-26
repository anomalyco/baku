// Exact, order-independent selection of the plane a vertex has passed furthest,
// over a contiguous per-vertex slice `planes[base .. base + count]`.
fn before(a: vec4f, b: vec4f) -> bool {
    // Total order over raw bits so ties (including w, signed zero and NaN)
    // resolve identically regardless of slice order or reduction width.
    let ua = bitcast<vec4u>(a);
    let ub = bitcast<vec4u>(b);
    if ua.x != ub.x { return ua.x < ub.x; }
    if ua.y != ub.y { return ua.y < ub.y; }
    if ua.z != ub.z { return ua.z < ub.z; }
    return ua.w < ub.w;
}

fn worse(d: f32, c: vec4f, best_d: f32, best_c: vec4f) -> bool {
    return d < best_d || (d == best_d && d < 0. && before(c, best_c));
}

fn worst_plane_slice(p: vec3f, base: u32, count: u32) -> vec4f {
    var worst = vec4f(0.);
    var least = 0.;
    let end = base + count;
    for (var k = base; k < end; k++) {
        let c = planes[k];
        let d = dot(p, c.xyz) - c.w;
        if worse(d, c, least, worst) { least = d; worst = c; }
    }
    return worst;
}

var<workgroup> wg_plane: array<vec4f, 256>;
var<workgroup> wg_dist: array<f32, 256>;
var<workgroup> wg_pos: vec4f;
var<workgroup> wg_done: u32;

// Cooperative 256-thread reduction over `planes[base .. base + count]`.
// Must be called from uniform control flow with identical (p, base, count).
fn worst_plane_wg(p: vec3f, base: u32, count: u32, lid: u32) -> vec4f {
    var worst = vec4f(0.);
    var least = 0.;
    let end = base + count;
    for (var k = base + lid; k < end; k += 256u) {
        let c = planes[k];
        let d = dot(p, c.xyz) - c.w;
        if worse(d, c, least, worst) { least = d; worst = c; }
    }
    wg_plane[lid] = worst;
    wg_dist[lid] = least;
    workgroupBarrier();
    for (var stride = 128u; stride > 0u; stride >>= 1u) {
        if lid < stride {
            let od = wg_dist[lid + stride];
            let oc = wg_plane[lid + stride];
            if worse(od, oc, wg_dist[lid], wg_plane[lid]) {
                wg_dist[lid] = od;
                wg_plane[lid] = oc;
            }
        }
        workgroupBarrier();
    }
    return wg_plane[0];
}

// Share of the way from `still` to `p` that stays within the reach of the last
// search. Nobody knows what is beyond, but moving along with the body is safe.
fn within_reach(i: u32, still: vec3f, p: vec3f) -> f32 {
    let w = watch[i];
    if w.far == 2u {
        let dd = dot(w.drift, w.drift);
        let s = select(0., clamp(dot(p - w.at, w.drift) / dd, 0., 1.), dd > 1e-30);
        if distance(p, w.at + s * w.drift) <= w.reach { return 1.; }
    }
    let a = still - w.at - w.drift * f32(u.counts.z + 1u - w.since);
    let b = p - still;
    let bb = dot(b, b);
    if !(bb > 1e-30) { return select(0., 1., bb >= 0.); }
    if distance(a, -b) <= w.reach { return 1.; }
    let ab = dot(a, b);
    let root = sqrt(max(ab * ab + bb * (w.reach * w.reach - dot(a, a)), 0.));
    let t = (root - ab) / bb;
    if !(t >= 0.) { return 0.; }
    return min(t, 1.);
}

// Exact test: whether a unit-normal plane `dot(x, n) >= offset` can be crossed
// by any point inside vertex `i`'s `within_reach` ball (including `still`).
fn plane_reachable(i: u32, n: vec3f, offset: f32) -> bool {
    let w = watch[i];
    let center = w.at + w.drift * f32(u.counts.z + 1u - w.since);
    let still = origin[i].xyz + carry[i].xyz;
    var r = max(max(w.reach, 0.), distance(still, center));
    if w.far == 2u {
        let eps = 1e-5 * max(1., length(center) + length(w.drift) + r);
        let d0 = dot(w.at, n) - offset;
        let d1 = dot(center, n) - offset;
        let ds = dot(still, n) - offset;
        return min(min(d0, d1) - max(w.reach, 0.), ds) <= eps;
    }
    let eps = 1e-5 * max(1., length(center) + r);
    return dot(center, n) - offset <= r + eps;
}