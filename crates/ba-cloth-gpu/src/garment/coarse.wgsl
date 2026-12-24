struct Entry { id: u32, weight: f32, turn: f32 }
// Strain times area, and the response to stress that flat cloth does not have:
// bent and crumpled threads pull their vertices even where the stress is even.
struct Sum { strain: vec3f, line: vec3f, mixed: vec3f }
struct Block { m: array<f32, 9>, node: u32 }

@group(1) @binding(0) var<storage, read> starts: array<u32>;
@group(1) @binding(1) var<storage, read> fans: array<u32>; // triangle and corner
@group(1) @binding(2) var<storage, read> flats: array<Flat>;

@group(1) @binding(3) var<storage, read> kept: array<Pull>; // before `u.keep`
@group(1) @binding(5) var<storage, read_write> bends_out: array<Sum>;
// Movement by the pull of all threads at the end of the last substep, along the
// threads as they lay then. A steady load is thus found once and not in every
// substep anew. It joins the cloth only after bending, which would fight it.
@group(1) @binding(4) var<storage, read> pulled: array<vec4f>;

fn pulled_on(i: u32) -> vec3f { return x[i].xyz + u.keep.x * pulled[i].xyz; }

fn slopes(g: vec4f, corner: u32) -> vec2f {
    switch corner {
        case 0u: { return vec2f(-g.x - g.z, -g.y - g.w); }
        case 1u: { return g.xy; }
        default: { return g.zw; }
    }
}

@compute @workgroup_size(64)
fn measure(@builtin(global_invocation_id) id: vec3u) {
    if id.x >= u.counts.x { return; }
    var strains = vec3f(0.);
    // Threads around the vertex, in its frame: where they would run if it were flat.
    var weft = vec3f(0.);
    var warp = vec3f(0.);
    // Pull by a unit of warp, weft and shear stress in the frame of the vertex, one
    // coordinate each, and what flat cloth would have of it along weft and warp.
    var pull_x = vec3f(0.);
    var pull_y = vec3f(0.);
    var pull_z = vec3f(0.);
    var by_weft = vec3f(0.);
    var by_warp = vec3f(0.);
    for (var k = starts[id.x]; k < starts[id.x + 1u]; k++) {
        let corner = fans[k] & 3u;
        let t = flats[fans[k] >> 2u];
        let turn = t.turns[corner];
        let s = strain(pulled_on(t.ids[0]), pulled_on(t.ids[1]), pulled_on(t.ids[2]), t.gradients);
        // Strain that the pull kept from the last substep does not explain.
        let p = kept[fans[k] >> 2u];
        let push = vec3f(
            dot(p.warp, s.warp),
            dot(p.weft, s.weft),
            (dot(p.warp, s.by_warp) + dot(p.weft, s.by_weft)) / (dot(s.by_warp, s.by_warp) + dot(s.by_weft, s.by_weft)),
        ) * (u.keep.x * u.time.z * u.time.z / t.area);
        let give = vec3f(t.give.x * push.x + t.give.z * push.y, t.give.z * push.x + t.give.y * push.y, t.give.w * push.z);
        strains += t.area / 3. * turned(s.value + give, turn, 0.5);
        let c = cos(turn);
        let n = sin(turn);
        weft += t.area * (c * s.weft - n * s.warp);
        warp += t.area * (n * s.weft + c * s.warp);
        let g = slopes(t.gradients, corner);
        let own = transpose(mat3x3f(g.y * s.warp, g.x * s.weft, g.x * s.by_weft + g.y * s.by_warp));
        pull_x += t.area * turned(own[0], turn, 0.5);
        pull_y += t.area * turned(own[1], turn, 0.5);
        pull_z += t.area * turned(own[2], turn, 0.5);
        by_weft += t.area * turned(vec3f(-g.y * n, g.x * c, g.y * c - g.x * n), turn, 0.5);
        by_warp += t.area * turned(vec3f(g.y * c, g.x * n, g.x * c + g.y * n), turn, 0.5);
    }
    let even = weft + warp;
    let odd = weft - warp;
    let p = even / max(length(even), 1e-30);
    let q = odd / max(length(odd), 1e-30);
    let flat_weft = 0.70710678 * (p + q);
    let flat_warp = 0.70710678 * (p - q);
    let pull = transpose(mat3x3f(
        pull_x - flat_weft.x * by_weft - flat_warp.x * by_warp,
        pull_y - flat_weft.y * by_weft - flat_warp.y * by_warp,
        pull_z - flat_weft.z * by_weft - flat_warp.z * by_warp,
    ));
    let w = x[id.x].w;
    bends_out[id.x] = Sum(
        strains,
        w * vec3f(dot(pull[0], pull[0]), dot(pull[1], pull[1]), dot(pull[2], pull[2])),
        w * vec3f(dot(pull[0], pull[1]), dot(pull[0], pull[2]), dot(pull[1], pull[2])),
    );
}

@group(1) @binding(1) var<storage, read> entries: array<Entry>;
@group(1) @binding(2) var<storage, read> sums_in: array<Sum>;
@group(1) @binding(3) var<storage, read_write> sums_out: array<Sum>;

fn full(line: vec3f, mixed: vec3f) -> mat3x3f {
    return mat3x3f(line.x, mixed.x, mixed.y, mixed.x, line.y, mixed.z, mixed.y, mixed.z, line.z);
}

var<workgroup> parts: array<Sum, 64>;

// One workgroup per node: a node has some eighty entries, too many to add up one
// after the other.
@compute @workgroup_size(64)
fn gather(@builtin(workgroup_id) group: vec3u, @builtin(local_invocation_index) lane: u32) {
    let i = group.x;
    var sum: Sum;
    for (var k = starts[i] + lane; k < starts[i + 1u]; k += 64u) {
        let e = entries[k];
        let own = sums_in[e.id];
        sum.strain += e.weight * turned(own.strain, e.turn, 0.5);
        var m = full(own.line, own.mixed);
        if e.turn != 0. {
            m = transpose(mat3x3f(turned(m[0], e.turn, 0.5), turned(m[1], e.turn, 0.5), turned(m[2], e.turn, 0.5)));
            m = mat3x3f(turned(m[0], e.turn, 0.5), turned(m[1], e.turn, 0.5), turned(m[2], e.turn, 0.5));
        }
        sum.line += e.weight * vec3f(m[0][0], m[1][1], m[2][2]);
        sum.mixed += e.weight * vec3f(m[0][1], m[0][2], m[1][2]);
    }
    parts[lane] = sum;
    // Always in the same order, so that the same strains give the same bits.
    for (var stride = 1u; stride < 64u; stride *= 2u) {
        workgroupBarrier();
        if lane % (2u * stride) == 0u {
            let other = parts[lane + stride];
            sum.strain += other.strain;
            sum.line += other.line;
            sum.mixed += other.mixed;
            parts[lane] = sum;
        }
    }
    if lane == 0u { sums_out[i] = sum; }
}

@group(1) @binding(1) var<storage, read> blocks: array<Block>;
@group(1) @binding(2) var<storage, read> gives: array<array<f32, 6>>;
@group(1) @binding(3) var<storage, read> sums: array<Sum>;
@group(1) @binding(4) var<storage, read> stress_in: array<vec4f>;
@group(1) @binding(5) var<storage, read> pace: array<f32>;
@group(1) @binding(6) var<storage, read_write> stress_out: array<vec4f>;

fn block(b: Block) -> mat3x3f {
    return mat3x3f(b.m[0], b.m[1], b.m[2], b.m[3], b.m[4], b.m[5], b.m[6], b.m[7], b.m[8]);
}

// Response of a node to its own stress. Its block comes first in its row.
fn own_response(i: u32, s: Sum) -> mat3x3f {
    let g = gives[i];
    let rate = u.time.z * u.time.z;
    let m = full(s.line + rate * vec3f(g[0], g[1], g[2]), s.mixed + rate * vec3f(g[3], g[4], g[5]));
    return m + block(blocks[starts[i]]);
}

@compute @workgroup_size(64)
fn ease(@builtin(global_invocation_id) id: vec3u) {
    let i = id.x;
    if i >= arrayLength(&sums) || i + 1u >= arrayLength(&starts) { return; }
    if starts[i] == starts[i + 1u] { return; }
    let sum = sums[i];
    let own = own_response(i, sum);
    let stress = stress_in[i].xyz;
    var left = -sum.strain - own * stress;
    // Four at a time, so that the reads do not wait for each other.
    let end = starts[i + 1u];
    for (var k = starts[i] + 1u; k < end; k += 4u) {
        let a = blocks[k];
        let b = blocks[k + 1u];
        let c = blocks[k + 2u];
        let d = blocks[k + 3u];
        left -= block(a) * stress_in[a.node].xyz + block(b) * stress_in[b.node].xyz
            + block(c) * stress_in[c.node].xyz + block(d) * stress_in[d.node].xyz;
    }
    stress_out[i] = vec4f(stress + pace[0] * solve3(own, left), 0.);
}

@group(1) @binding(4) var<storage, read> paces: array<f32>;
@group(1) @binding(5) var<storage, read_write> stress_all: array<vec4f>;
struct Node { stress: vec3f, first: u32, strain: vec3f, last: u32, line: vec3f, mixed: vec3f }
var<workgroup> node: array<Node, ROOM>;
var<workgroup> next: array<vec3f, ROOM>;

// The coarsest level, all of it in one workgroup: many cheap steps of all nodes
// at once.
@compute @workgroup_size(256)
fn solve_all(@builtin(local_invocation_index) lane: u32) {
    let count = arrayLength(&starts) - 1u;
    for (var i = lane; i < count; i += 256u) {
        let first = starts[i];
        let last = starts[i + 1u];
        if first == last {
            node[i] = Node(vec3f(0.), first, vec3f(0.), last, vec3f(1.), vec3f(0.));
            continue;
        }
        let s = sums[i];
        let own = own_response(i, s);
        node[i] = Node(
            vec3f(0.), first, s.strain, last,
            vec3f(own[0][0], own[1][1], own[2][2]), vec3f(own[0][1], own[0][2], own[1][2]),
        );
    }
    for (var step = 0u; step < STEPS; step++) {
        workgroupBarrier();
        for (var i = lane; i < count; i += 256u) {
            let n = node[i];
            if n.first == n.last { continue; }
            let own = full(n.line, n.mixed);
            var left = -n.strain - own * n.stress;
            for (var k = n.first + 1u; k < n.last; k += 4u) {
                let a = blocks[k];
                let b = blocks[k + 1u];
                let c = blocks[k + 2u];
                let d = blocks[k + 3u];
                left -= block(a) * node[a.node].stress + block(b) * node[b.node].stress
                    + block(c) * node[c.node].stress + block(d) * node[d.node].stress;
            }
            next[i] = n.stress + paces[step] * solve3(own, left);
        }
        workgroupBarrier();
        for (var i = lane; i < count; i += 256u) {
            if node[i].first != node[i].last { node[i].stress = next[i]; }
        }
    }
    for (var i = lane; i < count; i += 256u) { stress_all[i] = vec4f(node[i].stress, 0.); }
}

@group(1) @binding(2) var<storage, read> stress_above: array<vec4f>;
@group(1) @binding(3) var<storage, read_write> stress_here: array<vec4f>;

@compute @workgroup_size(64)
fn follow(@builtin(global_invocation_id) id: vec3u) {
    if id.x >= arrayLength(&stress_here) || id.x + 1u >= arrayLength(&starts) { return; }
    var sum = vec3f(0.);
    for (var k = starts[id.x]; k < starts[id.x + 1u]; k++) {
        let e = entries[k];
        sum += e.weight * turned(stress_above[e.id].xyz, e.turn, 1.);
    }
    stress_here[id.x] = vec4f(sum, 0.);
}

@group(1) @binding(3) var<storage, read> loads: array<vec4f>;

// Moves the vertices by the stress. The shape is that of the start of the
// substep, which keeps the energy of waves in taut cloth.
@compute @workgroup_size(64)
fn pull(@builtin(global_invocation_id) id: vec3u) {
    if id.x >= u.counts.x { return; }
    let p = x[id.x];
    if p.w == 0. { return; }
    var move_by = vec3f(0.);
    for (var k = starts[id.x]; k < starts[id.x + 1u]; k++) {
        let corner = fans[k] & 3u;
        let t = flats[fans[k] >> 2u];
        let a = origin[t.ids[0]].xyz;
        let b = origin[t.ids[1]].xyz;
        let c = origin[t.ids[2]].xyz;
        let load = (turned(loads[t.ids[0]].xyz, -t.turns.x, 1.)
            + turned(loads[t.ids[1]].xyz, -t.turns.y, 1.)
            + turned(loads[t.ids[2]].xyz, -t.turns.z, 1.)) / 3.;
        let p = pull_of(t.area * load, strain(a, b, c, t.gradients));
        let g = slopes(t.gradients, corner);
        move_by += g.x * p.weft + g.y * p.warp;
    }
    shift(id.x, p, p.w * move_by + u.keep.x * pulled[id.x].xyz);
}
