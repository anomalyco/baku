// Threads of the cloth: warp and weft hardly stretch, never squash, and shear
// until they jam. All three strains of a triangle are solved together. A
// workgroup loads one patch and sweeps over it several times before it stores it.
//
// All patches run at once. A vertex at their borders has a copy in each, with
// an equal share of the mass, and goes where the copies go on average. That keeps
// the momentum and lets no patch have the last word. The next layout of patches has
// its borders elsewhere.
struct Patch { vertices: u32, vertex_count: u32, rounds: u32, round_count: u32, triangles: u32 }
struct Triangle { corners: u32, material: u32, id: u32, gradients: vec4f, turns: vec3f }
struct Fabric { compliance: vec4f, limits: vec4f }
struct Copy { id: u32, share: f32 }
@group(1) @binding(0) var<uniform> stage: vec4u; // 1 in x once a layout has run
@group(1) @binding(1) var<storage, read> patches: array<Patch>;
@group(1) @binding(2) var<storage, read> ids: array<Copy>;
@group(1) @binding(3) var<storage, read> rounds: array<u32>;
@group(1) @binding(4) var<storage, read> triangles: array<Triangle>;
@group(1) @binding(5) var<storage, read> fabrics: array<Fabric>;
@group(1) @binding(6) var<storage, read> loads: array<vec4f>;
// Copies of every vertex in the layout that ran before, and their ways times share.
@group(1) @binding(7) var<storage, read> copy_starts: array<u32>;
@group(1) @binding(8) var<storage, read> copies: array<u32>;
@group(1) @binding(9) var<storage, read> ways_before: array<vec4f>;
@group(1) @binding(10) var<storage, read_write> ways_out: array<vec4f>;
@group(1) @binding(11) var<storage, read_write> totals: array<Pull>;

struct Vertex { start: vec4f, way: vec3f } // w: inverse mass of the copy
struct Local { gradients: vec4f, before: vec3f, corners: u32 } // strain before the substep
var<workgroup> vertices: array<Vertex, ROOM_VERTICES>;
var<workgroup> local: array<Local, ROOM>;
var<workgroup> pulls: array<array<f32, 6>, ROOM>;

fn corners(packed: u32) -> vec3u {
    return (vec3u(packed) >> vec3u(0u, 8u, 16u)) & vec3u(255u);
}

fn merged(i: u32) -> vec3f {
    var sum = vec3f(0.);
    for (var k = copy_starts[i]; k < copy_starts[i + 1u]; k++) { sum += ways_before[copies[k]].xyz; }
    return sum;
}

fn relax(index: u32, slot: u32) {
    let t = local[slot];
    let g = t.gradients;
    let at = corners(t.corners);
    let a = vertices[at.x];
    let b = vertices[at.y];
    let c = vertices[at.z];
    let mass = vec3f(a.start.w, b.start.w, c.start.w);
    if all(mass == vec3f(0.)) { return; }
    let fabric = fabrics[triangles[index].material];
    // Ways are added up on their own, as positions are too coarse for them.
    let s = strain(vec3f(0.), b.start.xyz - a.start.xyz + (b.way - a.way), c.start.xyz - a.start.xyz + (c.way - a.way), g);
    let gx = vec3f(-g.x - g.z, g.x, g.z);
    let gy = vec3f(-g.y - g.w, g.y, g.w);
    let xx = dot(mass, gx * gx);
    let yy = dot(mass, gy * gy);
    let xy = dot(mass, gx * gy);
    // Response of the three strains to pushes along them.
    let bent = vec2f(dot(s.by_warp, s.by_warp), dot(s.by_weft, s.by_weft));
    let ss = xx * bent.y + yy * bent.x + 2. * xy * dot(s.by_weft, s.by_warp);
    let wf = xy * dot(s.warp, s.weft);
    let ws = xy * dot(s.warp, s.by_weft);
    let fs = xy * dot(s.weft, s.by_warp);
    let dt = u.gravity.w;
    let give = fabric.compliance * (2. * abs(g.x * g.w - g.y * g.z) / (dt * dt));
    let lag = fabric.limits.z / dt;
    let rate = 1. + lag;

    let p = pulls[slot];
    let held = Pull(vec3f(p[0], p[1], p[2]), vec3f(p[3], p[4], p[5]));
    let total = vec3f(
        dot(held.warp, s.warp),
        dot(held.weft, s.weft),
        (dot(held.warp, s.by_warp) + dot(held.weft, s.by_weft)) / (bent.x + bent.y),
    );
    let left = lag * t.before - rate * s.value
        - vec3f(give.x * total.x + give.z * total.y, give.z * total.x + give.y * total.y, give.w * total.z);
    let system = mat3x3f(
        rate * yy + give.x, rate * wf + give.z, rate * ws,
        rate * wf + give.z, rate * xx + give.y, rate * fs,
        rate * ws, rate * fs, rate * ss + give.w,
    );
    var push = solve3(system, left);
    // Threads that would pass their limit stop there, whatever force it takes.
    let after = s.value.xy + vec2f(yy * push.x + wf * push.y + ws * push.z, wf * push.x + xx * push.y + fs * push.z);
    push -= vec3f(max(after - fabric.limits.xy, vec2f(0.)) / max(vec2f(yy, xx), vec2f(1e-30)), 0.);
    // The pull turns with the threads. That works like a spring across them, which
    // is solved as one, so that tight cloth stays calm.
    let next = total + push;
    let along = pull_of(push, s);
    let aim = pull_of(next, s);
    let more_warp = along.warp + (aim.warp - held.warp - along.warp) / (1. + abs(next.x) * yy);
    let more_weft = along.weft + (aim.weft - held.weft - along.weft) / (1. + abs(next.y) * xx);
    let f = held.weft + more_weft;
    let w = held.warp + more_warp;
    pulls[slot] = array<f32, 6>(f.x, f.y, f.z, w.x, w.y, w.z);
    vertices[at.x].way = a.way + mass.x * (gx.x * more_weft + gy.x * more_warp);
    vertices[at.y].way = b.way + mass.y * (gx.y * more_weft + gy.y * more_warp);
    vertices[at.z].way = c.way + mass.z * (gx.z * more_weft + gy.z * more_warp);
}

@compute @workgroup_size(WIDTH)
fn solve(@builtin(workgroup_id) group: vec3u, @builtin(local_invocation_index) lane: u32) {
    let p = patches[group.x];
    for (var k = lane; k < p.vertex_count; k += WIDTH) {
        let i = ids[p.vertices + k];
        let at = x[i.id];
        var way = vec3f(0.);
        if stage.x != 0u { way = merged(i.id); }
        vertices[k] = Vertex(vec4f(at.xyz, at.w / i.share), way);
    }
    let count = rounds[p.rounds + p.round_count - 1u] - p.triangles;
    for (var k = lane; k < count; k += WIDTH) {
        let t = triangles[p.triangles + k];
        let at = corners(t.corners);
        let i = vec3u(ids[p.vertices + at.x].id, ids[p.vertices + at.y].id, ids[p.vertices + at.z].id);
        let s = strain(origin[i.x].xyz, origin[i.y].xyz, origin[i.z].xyz, t.gradients);
        local[k] = Local(t.gradients, s.value, t.corners);
                var pull = totals[t.id];
        if stage.x == 0u {
            pull = Pull(u.keep.x * pull.weft, u.keep.x * pull.warp);
            // The coarse levels already pull this much; the triangles add the rest.
            let load = (turned(loads[i.x].xyz, -t.turns.x, 1.)
                + turned(loads[i.y].xyz, -t.turns.y, 1.)
                + turned(loads[i.z].xyz, -t.turns.z, 1.)) / 3.;
            let area = 0.5 / abs(t.gradients.x * t.gradients.w - t.gradients.y * t.gradients.z);
            let more = pull_of(area * load, s);
            pull = Pull(pull.weft + more.weft, pull.warp + more.warp);
        }
        pulls[k] = array<f32, 6>(pull.weft.x, pull.weft.y, pull.weft.z, pull.warp.x, pull.warp.y, pull.warp.z);
    }
    for (var sweep = 0u; sweep < SWEEPS; sweep++) {
        var start = p.triangles;
        for (var round = 0u; round < p.round_count; round++) {
            let end = rounds[p.rounds + round];
            workgroupBarrier();
            for (var t = start + lane; t < end; t += WIDTH) { relax(t, t - p.triangles); }
            start = end;
        }
    }
    workgroupBarrier();
    for (var k = lane; k < p.vertex_count; k += WIDTH) { 
        ways_out[p.vertices + k] = vec4f(ids[p.vertices + k].share * vertices[k].way, 0.);
    }
    for (var k = lane; k < count; k += WIDTH) {
        let f = pulls[k];
        totals[triangles[p.triangles + k].id] = Pull(vec3f(f[0], f[1], f[2]), vec3f(f[3], f[4], f[5]));
    }
}

@group(1) @binding(0) var<storage, read> fan_starts: array<u32>;
@group(1) @binding(1) var<storage, read> fans: array<u32>; // triangle and corner
@group(1) @binding(2) var<storage, read> flats: array<Flat>;
@group(1) @binding(3) var<storage, read> pulled: array<Pull>;
@group(1) @binding(10) var<storage, read_write> moved_by_pull: array<vec4f>;

// Moves the vertices to where their copies went.
//
// Threads pulled along their way at the end of the substep, which is stable but
// brakes everything that turns. For the speed they pull along their way at its
// start, as then the pull has no torque. Only waves too short for the substep
// keep the brake, as it calms them.
@compute @workgroup_size(64)
fn settle(@builtin(global_invocation_id) id: vec3u) {
    if id.x >= u.counts.x { return; }
    let at = x[id.x];
    let w = at.w;
    if w == 0. { return; }
    shift(id.x, at, merged(id.x));
        var sum = vec3f(0.);
    var all = vec3f(0.);
    for (var k = fan_starts[id.x]; k < fan_starts[id.x + 1u]; k++) {
        let corner = fans[k] & 3u;
        let t = fans[k] >> 2u;
        let ids = flats[t].ids;
        let g = flats[t].gradients;
        let a = origin[ids[0]];
        let b = origin[ids[1]];
        let c = origin[ids[2]];
        let s = strain(a.xyz, b.xyz, c.xyz, g);
        let p = pulled[t];
        let push = vec3f(
            dot(p.warp, s.warp),
            dot(p.weft, s.weft),
            (dot(p.warp, s.by_warp) + dot(p.weft, s.by_weft)) / (dot(s.by_warp, s.by_warp) + dot(s.by_weft, s.by_weft)),
        );
                let gx = vec3f(-g.x - g.z, g.x, g.z);
        let gy = vec3f(-g.y - g.w, g.y, g.w);
        all += gx[corner] * p.weft + gy[corner] * p.warp;
        let start = pull_of(push, s);
        let mass = vec3f(a.w, b.w, c.w);
        let fast = abs(push.x) * dot(mass, gy * gy) + abs(push.y) * dot(mass, gx * gx);
        let weft = start.weft - p.weft;
        let warp = start.warp - p.warp;
        // A triangle that whirls around within the substep keeps it too.
        let turn = 100. * (dot(weft, weft) + dot(warp, warp)) / max(dot(p.weft, p.weft) + dot(p.warp, p.warp), 1e-30);
        sum += (gx[corner] * weft + gy[corner] * warp) / ((1. + fast * fast) * (1. + turn * turn));
    }
        repair[id.x] -= vec4f(w * sum, 0.);
    moved_by_pull[id.x] = vec4f(w * all, 0.);
}
