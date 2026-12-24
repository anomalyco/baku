// Leaves out body edges and corners that are hollow or almost flat.
@group(1) @binding(5) var<storage, read> ridges: array<Ridge>;
@group(1) @binding(6) var<storage, read> spokes: array<u32>;

fn sharp(r: Ridge) -> bool {
    if r.right == NONE { return true; }
    let a = at(r.a, 0.);
    let e = at(r.b, 0.) - a;
    let l = at(r.left, 0.) - a;
    let o = at(r.right, 0.) - a;
    let n = cross(e, l);
    let m = cross(o, e);
    return (dot(o, n) < 0. || r.blunt < 0.) && atan2(length(cross(n, m)), dot(n, m)) > abs(r.blunt);
}

fn kept(primitive: u32) -> bool {
    let r = ridges[primitive];
    if r.b != NONE { return sharp(r); }
    for (var k = r.left; k < r.left + r.right; k++) {
        if sharp(ridges[spokes[k]]) { return true; }
    }
    return false;
}
