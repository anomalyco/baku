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
    if a.x != b.x { return a.x < b.x; }
    if a.y != b.y { return a.y < b.y; }
    return a.z < b.z;
}

// Share of the way from `still` to `p` that stays within the reach of the last
// search. Nobody knows what is beyond, but moving along with the body is safe.
fn within_reach(i: u32, still: vec3f, p: vec3f) -> f32 {
    let w = watch[i];
    let a = still - w.at - w.drift * f32(u.counts.z + 1u - w.since);
    let b = p - still;
    let bb = dot(b, b);
    if bb == 0. || distance(a, -b) <= w.reach { return 1.; }
    let ab = dot(a, b);
    let root = sqrt(max(ab * ab + bb * (w.reach * w.reach - dot(a, a)), 0.));
    return clamp((root - ab) / bb, 0., 1.);
}
