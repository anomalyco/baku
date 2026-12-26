// Per-ridge sharpness taken once per frame: stores (theta, theta / width) into
// `ridges[id].sharp_x/y` for convex edges (and both sides of open sheets) that
// are sharp for at least the longest cloth edge, (1e30, 1e30) on borders, or
// (0, 0) otherwise. Corners store the componentwise max over their incident
// edges so `brink` can test sharpness exactly per cloth edge/triangle using its
// own rest length.
struct EdgeParams {
    count: u32,
    reach_max: f32,
    min_gap: f32,
    pad: u32,
}
@group(1) @binding(0) var<storage, read> body: array<vec4f>;
@group(1) @binding(1) var<storage, read_write> ridges: array<Ridge>;
@group(1) @binding(2) var<storage, read> spokes: array<u32>;
@group(1) @binding(3) var<uniform> edge_params: EdgeParams;

fn edge_sharpness(r: Ridge) -> vec2f {
    if r.right == NONE { return vec2f(1e30, 1e30); }
    let a = body[r.a].xyz;
    let e = body[r.b].xyz - a;
    let l = body[r.left].xyz - a;
    let o = body[r.right].xyz - a;
    let n = cross(e, l);
    let m = cross(o, e);
    if !(dot(o, n) < 0. || r.blunt < 0.) { return vec2f(0.); }
    let theta = atan2(length(cross(n, m)), dot(n, m));
    if !(theta > 0.) { return vec2f(0.); }
    let w = max(abs(r.blunt), 1e-30);
    let s = vec2f(theta, min(theta / w, 1e30));
    let rm = edge_params.reach_max;
    let g = edge_params.min_gap;
    if s.x * rm > 2. * g || s.y * rm * rm > 4. * g {
        return s;
    }
    return vec2f(0.);
}

@compute @workgroup_size(64)
fn sharpen(@builtin(global_invocation_id) id: vec3u) {
    if id.x >= edge_params.count { return; }
    let r = ridges[id.x];
    if r.b == NONE { return; }
    let s = edge_sharpness(r);
    ridges[id.x].sharp_x = s.x;
    ridges[id.x].sharp_y = s.y;
}

@compute @workgroup_size(64)
fn sharpen_corners(@builtin(global_invocation_id) id: vec3u) {
    if id.x >= edge_params.count { return; }
    let r = ridges[id.x];
    if r.b != NONE { return; }
    var best = vec2f(0.);
    for (var k = r.left; k < r.left + r.right; k++) {
        let e = ridges[spokes[k]];
        best = max(best, vec2f(e.sharp_x, e.sharp_y));
    }
    ridges[id.x].sharp_x = best.x;
    ridges[id.x].sharp_y = best.y;
}