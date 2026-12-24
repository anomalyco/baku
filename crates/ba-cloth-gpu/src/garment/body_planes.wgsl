// The plane a vertex has passed the furthest, whatever the order of its list.
fn worst_plane(p: vec3f, first: u32, head: u32) -> vec4f {
    var worst = vec4f(0.);
    var least = 0.;
    for (var k = first; k != NONE; k = touches[k / 3u].next[k % 3u]) {
        let c = touches[k / 3u].plane;
        let d = dot(p, c.xyz) - c.w;
        if d < least || (d == least && d < 0. && before(c, worst)) { least = d; worst = c; }
    }
    for (var l = head; l != NONE; l = links[l].next) {
        let c = links[l].plane;
        let d = dot(p, c.xyz) - c.w;
        if d < least || (d == least && d < 0. && before(c, worst)) { least = d; worst = c; }
    }
    return worst;
}
fn before(a: vec4f, b: vec4f) -> bool {
    // Total order over raw bits so ties (including w, signed zero and NaN)
    // resolve identically regardless of list order.
    let ua = bitcast<vec4u>(a);
    let ub = bitcast<vec4u>(b);
    if ua.x != ub.x { return ua.x < ub.x; }
    if ua.y != ub.y { return ua.y < ub.y; }
    if ua.z != ub.z { return ua.z < ub.z; }
    return ua.w < ub.w;
}

// Share of the way from `still` to `p` that stays within the reach of the last
// search. Nobody knows what is beyond, but moving along with the body is safe.
fn within_reach(i: u32, still: vec3f, p: vec3f) -> f32 {
    let w = watch[i];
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
