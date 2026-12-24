// Which body edges are neither hollow nor almost flat. Taken once per frame.
@group(1) @binding(0) var<storage, read> body: array<vec4f>;
@group(1) @binding(1) var<storage, read> ridges: array<Ridge>;
@group(1) @binding(2) var<storage, read_write> sharp: array<u32>;
@group(1) @binding(3) var<uniform> edge_counts: vec4u;

fn is_sharp(r: Ridge) -> bool {
    if r.right == NONE { return true; }
    let a = body[r.a].xyz;
    let e = body[r.b].xyz - a;
    let l = body[r.left].xyz - a;
    let o = body[r.right].xyz - a;
    let n = cross(e, l);
    let m = cross(o, e);
    return (dot(o, n) < 0. || r.blunt < 0.) && atan2(length(cross(n, m)), dot(n, m)) > abs(r.blunt);
}

@compute @workgroup_size(64)
fn sharpen(@builtin(global_invocation_id) id: vec3u) {
    if id.x >= edge_counts.x || ridges[id.x].b == NONE { return; }
    sharp[id.x] = u32(is_sharp(ridges[id.x]));
}
