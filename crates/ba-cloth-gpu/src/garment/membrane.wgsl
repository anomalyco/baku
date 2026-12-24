// Threads of the cloth: warp and weft hardly stretch, never squash, and shear
// until they jam. All three strains of a triangle are solved together. A
// workgroup loads one patch and sweeps over it several times before it stores it.
struct Patch { vertices: u32, vertex_count: u32, rounds: u32, round_count: u32, triangles: u32 }
struct Triangle { corners: u32, material: u32, id: u32, gradients: vec4f, turns: vec3f }
struct Fabric { compliance: vec4f, limits: vec4f }
@group(1) @binding(0) var<uniform> first_patch: vec4u; // 1 in y when loaded again
@group(1) @binding(1) var<storage, read> patches: array<Patch>;
@group(1) @binding(2) var<storage, read> ids: array<u32>;
@group(1) @binding(3) var<storage, read> rounds: array<u32>;
@group(1) @binding(4) var<storage, read> triangles: array<Triangle>;
@group(1) @binding(5) var<storage, read> fabrics: array<Fabric>;
@group(1) @binding(6) var<storage, read_write> totals: array<Pull>;
@group(1) @binding(7) var<storage, read> loads: array<vec4f>;
@group(1) @binding(8) var<storage, read_write> plans: array<Plan>;

// A triangle as it is when its patch is loaded. Within a substep it moves so
// little that its strain follows in a straight line.
struct Plan {
    warp: vec3f,
    warp_bend: f32, // inverse length of the thread
    weft: vec3f,
    weft_bend: f32,
    by_warp: vec3f,
    rate: f32, // how much damping adds to stiffness
    by_weft: vec3f,
    warp_limit: f32,
    strain: vec3f,
    weft_limit: f32,
    before: vec3f, // strain before the substep
    bent: f32, // inverse square of the shear's derivative
    // Symmetric, as in `full`: inverse of response and give, response, give.
    solve_line: vec3f,
    give_shear: f32,
    solve_mixed: vec3f,
    give_mixed: f32,
    line: vec3f,
    give_warp: f32,
    mixed: vec3f,
    give_weft: f32,
}

// Squared change of shape within a sweep that still counts as small.
const FAR: f32 = 0.0025;

var<workgroup> starts: array<vec4f, ROOM_VERTICES>;
// Way from there. Added up on its own, as positions are too coarse for it.
var<workgroup> ways: array<vec3f, ROOM_VERTICES>;
var<workgroup> pulls: array<Pull, ROOM>;

fn corners(t: Triangle) -> vec3u {
    return (vec3u(t.corners) >> vec3u(0u, 8u, 16u)) & vec3u(255u);
}

fn times(line: vec3f, mixed: vec3f, v: vec3f) -> vec3f {
    return line * v + vec3f(mixed.x * v.y + mixed.y * v.z, mixed.x * v.x + mixed.z * v.z, mixed.y * v.x + mixed.z * v.y);
}

fn plan(t: Triangle, way: mat3x3f, before: vec3f) -> Plan {
    let fabric = fabrics[t.material];
    let g = t.gradients;
    let at = corners(t);
    let a = starts[at.x];
    let b = starts[at.y];
    let c = starts[at.z];
    let mass = vec3f(a.w, b.w, c.w);
    let e = b.xyz - a.xyz + (way[1] - way[0]);
    let f = c.xyz - a.xyz + (way[2] - way[0]);
    let s = strain(vec3f(0.), e, f, g);
    let gx = vec3f(-g.x - g.z, g.x, g.z);
    let gy = vec3f(-g.y - g.w, g.y, g.w);
    let xx = dot(mass, gx * gx);
    let yy = dot(mass, gy * gy);
    let xy = dot(mass, gx * gy);
    var p: Plan;
    p.warp = s.warp;
    p.weft = s.weft;
    p.warp_bend = 1. / max(length(e * g.y + f * g.w), 1e-6);
    p.weft_bend = 1. / max(length(e * g.x + f * g.z), 1e-6);
    p.by_warp = s.by_warp;
    p.by_weft = s.by_weft;
    p.strain = s.value;
    p.bent = 1. / (dot(s.by_warp, s.by_warp) + dot(s.by_weft, s.by_weft));
    p.warp_limit = fabric.limits.x;
    p.weft_limit = fabric.limits.y;
    // Response of the three strains to pushes along them.
    p.line = vec3f(
        yy,
        xx,
        xx * dot(s.by_weft, s.by_weft) + yy * dot(s.by_warp, s.by_warp) + 2. * xy * dot(s.by_weft, s.by_warp),
    );
    p.mixed = vec3f(xy * dot(s.warp, s.weft), xy * dot(s.warp, s.by_weft), xy * dot(s.weft, s.by_warp));
    let area = 0.5 / abs(g.x * g.w - g.y * g.z);
    let dt = u.gravity.w;
    let give = fabric.compliance / (area * dt * dt);
    p.give_warp = give.x;
    p.give_weft = give.y;
    p.give_mixed = give.z;
    p.give_shear = give.w;
    let lag = fabric.limits.z / dt;
    p.rate = 1. + lag;
    p.before = before;
    let l = p.rate * p.line + give.xyw;
    let m = p.rate * p.mixed + vec3f(give.z, 0., 0.);
    let line = l.yxx * l.zzy - m.zyx * m.zyx;
    let mixed = vec3f(m.y * m.z - m.x * l.z, m.x * m.z - m.y * l.y, m.x * m.y - m.z * l.x);
    let d = max(l.x * line.x + m.x * mixed.x + m.y * mixed.y, 1e-30);
    p.solve_line = line / d;
    p.solve_mixed = mixed / d;
    return p;
}

fn relax(index: u32, slot: u32) {
    let t = triangles[index];
    var p = plans[index];
    let at = corners(t);
    let mass = vec3f(starts[at.x].w, starts[at.y].w, starts[at.z].w);
    if p.line.x + p.line.y == 0. { return; }
    let g = t.gradients;
    let gx = vec3f(-g.x - g.z, g.x, g.z);
    let gy = vec3f(-g.y - g.w, g.y, g.w);
    let way = mat3x3f(ways[at.x], ways[at.y], ways[at.z]);
    var along_y = way * gy;
    var along_x = way * gx;
    if dot(along_y, along_y) + dot(along_x, along_x) > FAR {
        // Next to a hard pull a triangle may move further. It starts anew from there.
        p = plan(t, way, p.before);
        along_y = vec3f(0.);
        along_x = vec3f(0.);
    }
    let now = p.strain + vec3f(
        dot(p.warp, along_y),
        dot(p.weft, along_x),
        dot(p.by_warp, along_y) + dot(p.by_weft, along_x),
    );
    let held = pulls[slot];
    let total = vec3f(
        dot(held.warp, p.warp),
        dot(held.weft, p.weft),
        (dot(held.warp, p.by_warp) + dot(held.weft, p.by_weft)) * p.bent,
    );
    let give = times(vec3f(p.give_warp, p.give_weft, p.give_shear), vec3f(p.give_mixed, 0., 0.), total);
    var push = times(p.solve_line, p.solve_mixed, (p.rate - 1.) * p.before - p.rate * now - give);
    // Threads that would pass their limit stop there, whatever force it takes.
    let after = now.xy + times(p.line, p.mixed, push).xy;
    let over = max(after - vec2f(p.warp_limit, p.weft_limit), vec2f(0.));
    push -= vec3f(over / max(p.line.xy, vec2f(1e-30)), 0.);
    // The pull turns with the threads. That works like a spring across them, which
    // is solved as one, so that tight cloth stays calm.
    let next = total + push;
    let tight = next.xy * vec2f(p.warp_bend, p.weft_bend);
    let along = Pull(push.y * p.weft + push.z * p.by_weft, push.x * p.warp + push.z * p.by_warp);
    let aim_warp = next.x * p.warp + next.z * p.by_warp + tight.x * (along_y - dot(along_y, p.warp) * p.warp);
    let aim_weft = next.y * p.weft + next.z * p.by_weft + tight.y * (along_x - dot(along_x, p.weft) * p.weft);
    let more_warp = along.warp + (aim_warp - held.warp - along.warp) / (1. + abs(tight.x) * p.line.x);
    let more_weft = along.weft + (aim_weft - held.weft - along.weft) / (1. + abs(tight.y) * p.line.y);
    pulls[slot] = Pull(held.weft + more_weft, held.warp + more_warp);
    ways[at.x] = way[0] + mass.x * (gx.x * more_weft + gy.x * more_warp);
    ways[at.y] = way[1] + mass.y * (gx.y * more_weft + gy.y * more_warp);
    ways[at.z] = way[2] + mass.z * (gx.z * more_weft + gy.z * more_warp);
}

@compute @workgroup_size(WIDTH)
fn solve(@builtin(workgroup_id) group: vec3u, @builtin(local_invocation_index) lane: u32) {
    let p = patches[first_patch.x + group.x];
    for (var k = lane; k < p.vertex_count; k += WIDTH) {
        starts[k] = x[ids[p.vertices + k]];
        ways[k] = vec3f(0.);
    }
    let count = rounds[p.rounds + p.round_count - 1u] - p.triangles;
    workgroupBarrier();
    for (var k = lane; k < count; k += WIDTH) {
        let t = triangles[p.triangles + k];
        let at = corners(t);
        let i = vec3u(ids[p.vertices + at.x], ids[p.vertices + at.y], ids[p.vertices + at.z]);
        let s = strain(origin[i.x].xyz, origin[i.y].xyz, origin[i.z].xyz, t.gradients);
        plans[p.triangles + k] = plan(t, mat3x3f(), s.value);
        if first_patch.y == 0u {
            // The coarse levels already pull this much; the triangles add the rest.
            let load = (turned(loads[i.x].xyz, -t.turns.x, 1.)
                + turned(loads[i.y].xyz, -t.turns.y, 1.)
                + turned(loads[i.z].xyz, -t.turns.z, 1.)) / 3.;
            let area = 0.5 / abs(t.gradients.x * t.gradients.w - t.gradients.y * t.gradients.z);
            let more = pull_of(area * load, s);
            pulls[k] = Pull(totals[t.id].weft + more.weft, totals[t.id].warp + more.warp);
        } else {
            pulls[k] = totals[t.id];
        }
    }
    storageBarrier();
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
    for (var k = lane; k < p.vertex_count; k += WIDTH) { shift(ids[p.vertices + k], starts[k], ways[k]); }
    for (var k = lane; k < count; k += WIDTH) { totals[triangles[p.triangles + k].id] = pulls[k]; }
}

@group(1) @binding(0) var<storage, read> fan_starts: array<u32>;
@group(1) @binding(1) var<storage, read> fans: array<u32>; // triangle and corner
@group(1) @binding(2) var<storage, read> flats: array<Flat>;
@group(1) @binding(3) var<storage, read> pulled: array<Pull>;

// Threads pulled along their way at the end of the substep, which is stable but
// brakes everything that turns. For the speed they pull along their way at its
// start, as then the pull has no torque. Only waves too short for the substep
// keep the brake, as it calms them.
@compute @workgroup_size(64)
fn spin(@builtin(global_invocation_id) id: vec3u) {
    if id.x >= u.counts.x { return; }
    let w = origin[id.x].w;
    if w == 0. { return; }
    var sum = vec3f(0.);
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
        let start = pull_of(push, s);
        let gx = vec3f(-g.x - g.z, g.x, g.z);
        let gy = vec3f(-g.y - g.w, g.y, g.w);
        let mass = vec3f(a.w, b.w, c.w);
        let fast = abs(push.x) * dot(mass, gy * gy) + abs(push.y) * dot(mass, gx * gx);
        let weft = start.weft - p.weft;
        let warp = start.warp - p.warp;
        // A triangle that whirls around within the substep keeps it too.
        let turn = 100. * (dot(weft, weft) + dot(warp, warp)) / max(dot(p.weft, p.weft) + dot(p.warp, p.warp), 1e-30);
        sum += (gx[corner] * weft + gy[corner] * warp) / ((1. + fast * fast) * (1. + turn * turn));
    }
    repair[id.x] -= vec4f(w * sum, 0.);
}
