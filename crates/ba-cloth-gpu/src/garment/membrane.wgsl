// Threads of the cloth: warp and weft hardly stretch, never squash, and shear
// until they jam. All three strains of a triangle are solved together. A
// workgroup loads one patch and sweeps over it several times before it stores it.
//
// All patches run at once. A vertex at their borders has a copy in each, with
// an equal share of the mass, and goes where the copies go on average. That keeps
// the momentum and lets no patch have the last word. The next layout of patches has
// its borders elsewhere. A final colored pass relaxes the triangles touching the
// last layout's shared vertices with their full mass and no averaging.
struct Patch { vertices: u32, vertex_count: u32, rounds: u32, round_count: u32, triangles: u32 }
struct Triangle { corners: u32, material: u32, id: u32, gradients: vec4f, turns: vec3f }
struct Fabric { compliance: vec4f, limits: vec4f }
struct Copy { id: u32, share: f32 }
// Strain and thread frame at the start of the substep, cached once in pass 0.
// value.w = shear slope, warp.w = dot(mass, gy * gy), weft.w = dot(mass, gx * gx).
struct Origin { value: vec4f, warp: vec4f, weft: vec4f }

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
@group(1) @binding(12) var<storage, read_write> cached: array<Origin>;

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

// Coupled two-sided active-set correction for warp and weft strain in [-lim, lim],
// keeping the shear row satisfied via its Schur complement (k_shear = rate / s_zz).
fn clamp_coupled(
    after: vec2f,
    lim: vec2f,
    yy: f32,
    xx: f32,
    wf: f32,
    ws: f32,
    fs: f32,
    k_shear: f32,
) -> vec3f {
    var goal = clamp(after, -lim, lim);
    let over = after - goal;
    if over.x == 0. && over.y == 0. { return vec3f(0.); }
    let hyy = yy - (k_shear * ws) * ws;
    let hxx = xx - (k_shear * fs) * fs;
    let hwf = wf - (k_shear * ws) * fs;
    let top = max(hyy, hxx);
    if !(top > 1e-30) { return vec3f(0.); }
    let lo = max(1e-6 * top, 1e-30);
    let sy = max(hyy, lo);
    let sx = max(hxx, lo);
    var side = select(vec2f(-1.), vec2f(1.), over > vec2f(0.));
    var dp = vec2f(0.);
    if over.y == 0. {
        let dx = -over.x / sy;
        let ny = after.y + hwf * dx;
        if abs(ny) <= lim.y {
            dp = vec2f(dx, 0.);
            return vec3f(dp, -k_shear * (ws * dp.x + fs * dp.y));
        }
        goal.y = clamp(ny, -lim.y, lim.y);
        side.y = select(-1., 1., ny > 0.);
    } else if over.x == 0. {
        let dy = -over.y / sx;
        let nx = after.x + hwf * dy;
        if abs(nx) <= lim.x {
            dp = vec2f(0., dy);
            return vec3f(dp, -k_shear * (ws * dp.x + fs * dp.y));
        }
        goal.x = clamp(nx, -lim.x, lim.x);
        side.x = select(-1., 1., nx > 0.);
    }
    let iy = inverseSqrt(sy);
    let ix = inverseSqrt(sx);
    let c = (hwf * iy) * ix;
    let det = 1. - c * c;
    let rhs = goal - after;
    if det > 1e-6 {
        let ry = rhs.x * iy;
        let rx = rhs.y * ix;
        dp = vec2f((ry - c * rx) * iy, (rx - c * ry) * ix) / det;
        // Drop a constraint if fixing the other already pulled it inside; if it
        // crossed to the opposite bound, re-solve against that bound.
        if dp.x * side.x > 0. {
            let dy = rhs.y / sx;
            let nx = after.x + hwf * dy;
            if abs(nx) <= lim.x {
                dp = vec2f(0., dy);
            } else {
                let ry2 = (clamp(nx, -lim.x, lim.x) - after.x) * iy;
                dp = vec2f((ry2 - c * rx) * iy, (rx - c * ry2) * ix) / det;
            }
        } else if dp.y * side.y > 0. {
            let dx = rhs.x / sy;
            let ny = after.y + hwf * dx;
            if abs(ny) <= lim.y {
                dp = vec2f(dx, 0.);
            } else {
                let rx2 = (clamp(ny, -lim.y, lim.y) - after.y) * ix;
                dp = vec2f((ry - c * rx2) * iy, (rx2 - c * ry) * ix) / det;
            }
        }
    } else {
        dp = 0.5 * vec2f(rhs.x / sy, rhs.y / sx);
    }
    return vec3f(dp, -k_shear * (ws * dp.x + fs * dp.y));
}

struct Relaxed { more_weft: vec3f, more_warp: vec3f }

fn relax_tri(
    a: Vertex,
    b: Vertex,
    c: Vertex,
    g: vec4f,
    before: vec3f,
    fabric: Fabric,
    held: Pull,
) -> Relaxed {
    let mass = vec3f(a.start.w, b.start.w, c.start.w);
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
    let inv_dt = u.time.z;
    let give = fabric.compliance * (2. * abs(g.x * g.w - g.y * g.z) * inv_dt * inv_dt);
    let lag = fabric.limits.z * inv_dt;
    let rate = 1. + lag;

    let bent_sum = bent.x + bent.y;
    let total = vec3f(
        dot(held.warp, s.warp),
        dot(held.weft, s.weft),
        select(0., (dot(held.warp, s.by_warp) + dot(held.weft, s.by_weft)) / max(bent_sum, 1e-20), bent_sum > 1e-20),
    );
    let left = lag * before - rate * s.value
        - vec3f(give.x * total.x + give.z * total.y, give.z * total.x + give.y * total.y, give.w * total.z);
    let s_zz = rate * ss + give.w;
    let system = mat3x3f(
        rate * yy + give.x, rate * wf + give.z, rate * ws,
        rate * wf + give.z, rate * xx + give.y, rate * fs,
        rate * ws, rate * fs, s_zz,
    );
    var push = solve3(system, left);
    let lim = fabric.limits.xy;
    let k_shear = select(0., rate / max(s_zz, 1e-30), s_zz > 1e-30);
    // Threads that would pass their limit stop there, coupled with shear.
    let after = s.value.xy + vec2f(yy * push.x + wf * push.y + ws * push.z, wf * push.x + xx * push.y + fs * push.z);
    if any(abs(after) > lim) {
        push += clamp_coupled(after, lim, yy, xx, wf, ws, fs, k_shear);
    }
    // The pull turns with the threads. That works like a spring across them, which
    // is solved as one, so that tight cloth stays calm.
    let next = total + push;
    let along = pull_of(push, s);
    let aim = pull_of(next, s);
    var more_warp = along.warp + (aim.warp - held.warp - along.warp) / (1. + abs(next.x) * yy);
    var more_weft = along.weft + (aim.weft - held.weft - along.weft) / (1. + abs(next.y) * xx);
    // Re-check limits after the rotation term, which can couple back into warp/weft.
    let du = xx * more_weft + xy * more_warp;
    let dw = xy * more_weft + yy * more_warp;
    let post = s.value.xy + vec2f(dot(s.warp, dw), dot(s.weft, du));
    if any(abs(post) > lim) {
        let fix = pull_of(clamp_coupled(post, lim, yy, xx, wf, ws, fs, k_shear), s);
        more_weft += fix.weft;
        more_warp += fix.warp;
    }
    return Relaxed(more_weft, more_warp);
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
    let p = pulls[slot];
    let held = Pull(vec3f(p[0], p[1], p[2]), vec3f(p[3], p[4], p[5]));
    let r = relax_tri(a, b, c, g, t.before, fabrics[triangles[index].material], held);
    let f = held.weft + r.more_weft;
    let w = held.warp + r.more_warp;
    pulls[slot] = array<f32, 6>(f.x, f.y, f.z, w.x, w.y, w.z);
    let gx = vec3f(-g.x - g.z, g.x, g.z);
    let gy = vec3f(-g.y - g.w, g.y, g.w);
    vertices[at.x].way = a.way + mass.x * (gx.x * r.more_weft + gy.x * r.more_warp);
    vertices[at.y].way = b.way + mass.y * (gx.y * r.more_weft + gy.y * r.more_warp);
    vertices[at.z].way = c.way + mass.z * (gx.z * r.more_weft + gy.z * r.more_warp);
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
        var pull = totals[t.id];
        var before: vec3f;
        if stage.x == 0u {
            let at = corners(t.corners);
            let i = vec3u(ids[p.vertices + at.x].id, ids[p.vertices + at.y].id, ids[p.vertices + at.z].id);
            let a = origin[i.x];
            let b = origin[i.y];
            let c = origin[i.z];
            let g = t.gradients;
            let s = strain(a.xyz, b.xyz, c.xyz, g);
            let gx = vec3f(-g.x - g.z, g.x, g.z);
            let gy = vec3f(-g.y - g.w, g.y, g.w);
            let mass = vec3f(a.w, b.w, c.w);
            cached[t.id] = Origin(
                vec4f(s.value, s.slope),
                vec4f(s.warp, dot(mass, gy * gy)),
                vec4f(s.weft, dot(mass, gx * gx)),
            );
            before = s.value;
            pull = Pull(u.keep.x * pull.weft, u.keep.x * pull.warp);
            // The coarse levels already pull this much; the triangles add the rest.
            let load = (turned(loads[i.x].xyz, -t.turns.x, 1.)
                + turned(loads[i.y].xyz, -t.turns.y, 1.)
                + turned(loads[i.z].xyz, -t.turns.z, 1.)) / 3.;
            let det_g = abs(g.x * g.w - g.y * g.z);
            let area = select(0., 0.5 / max(det_g, 1e-30), det_g > 1e-30);
            let more = pull_of(area * load, s);
            pull = Pull(pull.weft + more.weft, pull.warp + more.warp);
        } else {
            before = cached[t.id].value.xyz;
        }
        local[k] = Local(t.gradients, before, t.corners);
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

@group(1) @binding(0) var<storage, read> merge_starts: array<u32>;
@group(1) @binding(1) var<storage, read> merge_copies: array<u32>;
@group(1) @binding(2) var<storage, read> merge_before: array<vec4f>;
@group(1) @binding(3) var<storage, read_write> merge_out: array<vec4f>;

// Averages the vertex copies of the last patch layout into one displacement per
// vertex, keeping displacements separate from coarse world positions.
@compute @workgroup_size(64)
fn merge(@builtin(global_invocation_id) id: vec3u) {
    if id.x >= u.counts.x { return; }
    var sum = vec3f(0.);
    for (var k = merge_starts[id.x]; k < merge_starts[id.x + 1u]; k++) {
        sum += merge_before[merge_copies[k]].xyz;
    }
    merge_out[id.x] = vec4f(sum, 0.);
}

@group(1) @binding(0) var<uniform> border_range: vec4u; // start, count
@group(1) @binding(1) var<storage, read> border_items: array<vec2u>; // triangle id, material
@group(1) @binding(2) var<storage, read> flats: array<Flat>;
@group(1) @binding(3) var<storage, read> border_fabrics: array<Fabric>;
@group(1) @binding(4) var<storage, read> cached_in: array<Origin>;
@group(1) @binding(5) var<storage, read_write> merged_ways: array<vec4f>;
@group(1) @binding(6) var<storage, read_write> border_totals: array<Pull>;

// One non-overlapping color of triangles touching a shared vertex of the last
// patch layout. Same-color triangles share no vertex, so writes never race.
@compute @workgroup_size(64)
fn border(@builtin(global_invocation_id) id: vec3u) {
    if id.x >= border_range.y { return; }
    let item = border_items[border_range.x + id.x];
    let t = item.x;
    let flat = flats[t];
    let i0 = flat.ids[0];
    let i1 = flat.ids[1];
    let i2 = flat.ids[2];
    let a = Vertex(x[i0], merged_ways[i0].xyz);
    let b = Vertex(x[i1], merged_ways[i1].xyz);
    let c = Vertex(x[i2], merged_ways[i2].xyz);
    let mass = vec3f(a.start.w, b.start.w, c.start.w);
    if all(mass == vec3f(0.)) { return; }
    let g = flat.gradients;
    let held = border_totals[t];
    let r = relax_tri(a, b, c, g, cached_in[t].value.xyz, border_fabrics[item.y], held);
    border_totals[t] = Pull(held.weft + r.more_weft, held.warp + r.more_warp);
    let gx = vec3f(-g.x - g.z, g.x, g.z);
    let gy = vec3f(-g.y - g.w, g.y, g.w);
    merged_ways[i0] = vec4f(a.way + mass.x * (gx.x * r.more_weft + gy.x * r.more_warp), 0.);
    merged_ways[i1] = vec4f(b.way + mass.y * (gx.y * r.more_weft + gy.y * r.more_warp), 0.);
    merged_ways[i2] = vec4f(c.way + mass.z * (gx.z * r.more_weft + gy.z * r.more_warp), 0.);
}

@group(1) @binding(0) var<storage, read> fan_starts: array<u32>;
@group(1) @binding(1) var<storage, read> fans: array<u32>; // triangle and corner
@group(1) @binding(3) var<storage, read> pulled: array<Pull>;
@group(1) @binding(5) var<storage, read> ways_in: array<vec4f>;
@group(1) @binding(6) var<storage, read_write> moved_by_pull: array<vec4f>;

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
    shift(id.x, at, ways_in[id.x].xyz);
    var sum = vec3f(0.);
    var all = vec3f(0.);
    for (var k = fan_starts[id.x]; k < fan_starts[id.x + 1u]; k++) {
        let corner = fans[k] & 3u;
        let t = fans[k] >> 2u;
        let g = flats[t].gradients;
        let o = cached_in[t];
        var s: Strain;
        s.value = o.value.xyz;
        s.warp = o.warp.xyz;
        s.weft = o.weft.xyz;
        s.slope = o.value.w;
        let sine = clamp(dot(s.weft, s.warp), -0.9999, 0.9999);
        s.by_weft = (s.slope / max(s.value.y + 1., 1e-6)) * (s.warp - sine * s.weft);
        s.by_warp = (s.slope / max(s.value.x + 1., 1e-6)) * (s.weft - sine * s.warp);
        let p = pulled[t];
        let push = push_of(p, s);
        let gx = vec3f(-g.x - g.z, g.x, g.z);
        let gy = vec3f(-g.y - g.w, g.y, g.w);
        all += gx[corner] * p.weft + gy[corner] * p.warp;
        let start = pull_of(push, s);
        let fast = abs(push.x) * o.warp.w + abs(push.y) * o.weft.w;
        let weft = start.weft - p.weft;
        let warp = start.warp - p.warp;
        // A triangle that whirls around within the substep keeps it too.
        let turn = 100. * (dot(weft, weft) + dot(warp, warp)) / max(dot(p.weft, p.weft) + dot(p.warp, p.warp), 1e-30);
        sum += (gx[corner] * weft + gy[corner] * warp) / ((1. + fast * fast) * (1. + turn * turn));
    }
    repair[id.x] -= vec4f(w * sum, 0.);
    moved_by_pull[id.x] = vec4f(w * all, 0.);
}
