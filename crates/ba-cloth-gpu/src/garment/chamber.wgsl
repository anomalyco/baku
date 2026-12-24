// Overpressure in closed pockets. Every wall is pushed out by p A n, a third at
// each corner, which is the slope of the volume by its vertices.
struct Pocket { amount: f32, is_sealed: u32, anchor: u32, first_part: u32, parts: u32 }
struct Wall { ids: array<u32, 3>, pocket: u32 }
struct Node { vertex: u32, pocket: u32, start: u32, end: u32 }
struct Part { wall: u32, wall_end: u32, node: u32, node_end: u32 }
struct Skin { vertex: u32, start: u32, end: u32 }
struct Size { area: vec4f, volume: vec4f } // a third of A n; volume and its rate
@group(1) @binding(0) var<storage, read> pockets: array<Pocket>;
@group(1) @binding(1) var<storage, read> walls: array<Wall>;
@group(1) @binding(2) var<storage, read> nodes: array<Node>;
@group(1) @binding(3) var<storage, read> corners: array<u32>;
@group(1) @binding(4) var<storage, read> parts: array<Part>;
@group(1) @binding(5) var<storage, read> skins: array<Skin>;
@group(1) @binding(6) var<storage, read> skin_nodes: array<u32>;
@group(1) @binding(7) var<storage, read_write> sizes: array<Size>;
@group(1) @binding(8) var<storage, read_write> slopes: array<vec4f>;
@group(1) @binding(9) var<storage, read_write> sums: array<vec4f>;
@group(1) @binding(10) var<storage, read_write> pressure: array<f32>;
struct Counts { walls: u32, nodes: u32, parts: u32, pockets: u32, skins: u32, pad0: u32, pad1: u32, pad2: u32 }
@group(1) @binding(11) var<uniform> counts: Counts;

@compute @workgroup_size(64)
fn measure(@builtin(global_invocation_id) id: vec3u) {
    if id.x >= counts.walls { return; }
    let wall = walls[id.x];
    let anchor = x[pockets[wall.pocket].anchor].xyz;
    let a = x[wall.ids[0]].xyz - anchor;
    let b = x[wall.ids[1]].xyz - anchor;
    let c = x[wall.ids[2]].xyz - anchor;
    let area = cross(b - a, c - a) / 6.;
    let rate = dot(area, v[wall.ids[0]].xyz + v[wall.ids[1]].xyz + v[wall.ids[2]].xyz);
    sizes[id.x] = Size(vec4f(area, 0.), vec4f(dot(area, a), rate, 0., 0.));
}

@compute @workgroup_size(64)
fn gather(@builtin(global_invocation_id) id: vec3u) {
    if id.x >= counts.nodes { return; }
    let node = nodes[id.x];
    var slope = vec3f(0.);
    for (var k = node.start; k < node.end; k++) { slope += sizes[corners[k]].area.xyz; }
    slopes[id.x] = vec4f(slope, x[node.vertex].w * dot(slope, slope));
}

// Sums run in the order of the mesh, never in the order of arrival.
@compute @workgroup_size(64)
fn add(@builtin(global_invocation_id) id: vec3u) {
    if id.x >= counts.parts { return; }
    let part = parts[id.x];
    var sum = vec4f(0.);
    for (var k = part.wall; k < part.wall_end; k++) {
        sum += vec4f(sizes[k].volume.xy, 0., 0.);
    }
    for (var k = part.node; k < part.node_end; k++) { sum.z += slopes[k].w; }
    sums[id.x] = sum;
}

// The pressure at the end of the substep, from the volume that it will itself
// have blown up by then. Taking today's would let small pockets explode.
@compute @workgroup_size(64)
fn balance(@builtin(global_invocation_id) id: vec3u) {
    if id.x >= counts.pockets { return; }
    let pocket = pockets[id.x];
    if pocket.is_sealed == 0u { return; }
    var sum = vec4f(0.);
    for (var k = 0u; k < pocket.parts; k++) { sum += sums[pocket.first_part + k]; }
    let dt = u.gravity.w;
    let volume = sum.x + dt * sum.y;
    let give = dt * dt * sum.z;
    pressure[id.x] = 2. * pocket.amount / (volume + sqrt(volume * volume + 4. * give * pocket.amount));
}

@compute @workgroup_size(64)
fn inflate(@builtin(global_invocation_id) id: vec3u) {
    if id.x >= counts.skins { return; }
    let skin = skins[id.x];
    var force = vec3f(0.);
    for (var k = skin.start; k < skin.end; k++) {
        let n = skin_nodes[k];
        force += pressure[nodes[n].pocket] * slopes[n].xyz;
    }
    let i = skin.vertex;
    v[i] = vec4f(v[i].xyz + u.gravity.w * x[i].w * force, 0.);
}
