// The lee: how much of the wind other cloth and bodies keep from a triangle.
// A surface straight upwind takes away the share |n.w| of the wind that it
// blocks, less the further away it is: wakes fill up again.
struct Air { wind: vec4f }
struct Surface { ids: array<u32, 3>, drag: f32, skin_drag: f32, lift: f32 }
@group(1) @binding(0) var<uniform> air: Air;
@group(1) @binding(1) var<storage, read> surface: array<Surface>;
@group(1) @binding(2) var<storage, read_write> shelter: array<vec2f>;
@group(1) @binding(3) var<storage, read> cloth_nodes: array<BvhNode>;
@group(1) @binding(4) var<storage, read> body_nodes: array<BvhNode>;
@group(1) @binding(5) var<storage, read> body_faces: array<array<u32, 3>>;
@group(1) @binding(6) var<storage, read> body_points: array<vec4f>;

fn crosses(node: BvhNode, p: vec3f, inverse: vec3f) -> bool {
    let a = (node.lo - p) * inverse;
    let b = (node.hi - p) * inverse;
    let near = min(a, b);
    let far = max(a, b);
    return max(max(near.x, near.y), max(near.z, 0.)) <= min(min(far.x, far.y), min(far.z, WAKE));
}

// Share of the wind that passes the triangle on its way to p.
fn past(p: vec3f, way: vec3f, a: vec3f, b: vec3f, c: vec3f) -> f32 {
    let e = b - a;
    let f = c - a;
    let area = cross(e, f);
    let facing = dot(way, area);
    if facing == 0. { return 1.; }
    let t = dot(a - p, area) / facing;
    let q = p + t * way - a;
    let s = vec2f(dot(cross(q, f), area), dot(cross(e, q), area)) / dot(area, area);
    if t <= 0. || t >= WAKE || s.x < 0. || s.y < 0. || s.x + s.y > 1. { return 1.; }
    let fade = 1. - t / WAKE;
    return 1. - abs(facing) / length(area) * fade * fade;
}

@compute @workgroup_size(64)
fn hide(@builtin(global_invocation_id) id: vec3u) {
    if id.x >= u.counts.y { return; }
    let ids = surface[id.x].ids;
    let p = (x[ids[0]].xyz + x[ids[1]].xyz + x[ids[2]].xyz) / 3.;
    let way = -air.wind.xyz / air.wind.w;
    // Axes the ray does not move along: far beyond any box instead of infinite.
    let inverse = 1. / select(way, vec3f(1e-20), abs(way) < vec3f(1e-20));
    var open = 1.;
    var n = 0u;
    loop {
        let node = cloth_nodes[n];
        let hit = crosses(node, p, inverse);
        let inner = node.primitive == BVH_INNER;
        if hit && !inner {
            let other = surface[node.primitive].ids;
            var joined = false;
            for (var k = 0u; k < 9u; k++) { joined = joined || ids[k / 3u] == other[k % 3u]; }
            if !joined { open *= past(p, way, x[other[0]].xyz, x[other[1]].xyz, x[other[2]].xyz); }
        }
        n = bvh_next(n, hit && inner);
        if n == 0u { break; }
    }
    loop {
        let node = body_nodes[n];
        let hit = crosses(node, p, inverse);
        let inner = node.primitive == BVH_INNER;
        if hit && !inner {
            let f = body_faces[node.primitive];
            open *= past(p, way, body_points[f[0]].xyz, body_points[f[1]].xyz, body_points[f[2]].xyz);
        }
        n = bvh_next(n, hit && inner);
        if n == 0u { break; }
    }
    shelter[id.x] = vec2f(shelter[id.x].y, 1. - open);
}
