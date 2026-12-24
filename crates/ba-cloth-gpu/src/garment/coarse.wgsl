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
    return select(select(g.zw, g.xy, corner == 1u), vec2f(-g.x - g.z, -g.y - g.w), corner == 0u);
}

// What a triangle adds to its vertex.
struct Around {
    strains: vec3f,
    // Threads in the frame of the vertex: where they would run if it were flat.
    weft: vec3f,
    warp: vec3f,
    // Pull by a unit of warp, weft and shear stress in the frame of the vertex, one
    // coordinate each, and what flat cloth would have of it along weft and warp.
    pull_x: vec3f,
    pull_y: vec3f,
    pull_z: vec3f,
    by_weft: vec3f,
    by_warp: vec3f,
}

// Nothing past the last one. Three of them are asked for at a time, so that their
// reads do not wait for each other.
fn around(k: u32, last: u32) -> Around {
    let fan = fans[min(k, last)];
    let corner = fan & 3u;
    let t = flats[fan >> 2u];
    let p = kept[fan >> 2u];
    let area = select(0., t.area, k <= last);
    let turn = t.turns[corner];
    let s = strain(pulled_on(t.ids[0]), pulled_on(t.ids[1]), pulled_on(t.ids[2]), t.gradients);
    // Strain that the pull kept from the last substep does not explain.
    let push = vec3f(
        dot(p.warp, s.warp),
        dot(p.weft, s.weft),
        (dot(p.warp, s.by_warp) + dot(p.weft, s.by_weft)) / (dot(s.by_warp, s.by_warp) + dot(s.by_weft, s.by_weft)),
    ) * (u.keep.x * u.time.z * u.time.z / t.area);
    let give = vec3f(t.give.x * push.x + t.give.z * push.y, t.give.z * push.x + t.give.y * push.y, t.give.w * push.z);
    let c = cos(turn);
    let n = sin(turn);
    let g = slopes(t.gradients, corner);
    let own = transpose(mat3x3f(g.y * s.warp, g.x * s.weft, g.x * s.by_weft + g.y * s.by_warp));
    return Around(
        area / 3. * turned(s.value + give, turn, 0.5),
        area * (c * s.weft - n * s.warp),
        area * (n * s.weft + c * s.warp),
        area * turned(own[0], turn, 0.5),
        area * turned(own[1], turn, 0.5),
        area * turned(own[2], turn, 0.5),
        area * turned(vec3f(-g.y * n, g.x * c, g.y * c - g.x * n), turn, 0.5),
        area * turned(vec3f(g.y * c, g.x * n, g.x * c + g.y * n), turn, 0.5),
    );
}

@compute @workgroup_size(64)
fn measure(@builtin(global_invocation_id) id: vec3u) {
    if id.x >= u.counts.x { return; }
    let end = starts[id.x + 1u];
    if starts[id.x] == end {
        bends_out[id.x] = Sum(vec3f(0.), vec3f(0.), vec3f(0.));
        return;
    }
    var sum: Around;
    for (var k = starts[id.x]; k < end; k += 3u) {
        let a = around(k, end - 1u);
        let b = around(k + 1u, end - 1u);
        let c = around(k + 2u, end - 1u);
        sum.strains += a.strains + b.strains + c.strains;
        sum.weft += a.weft + b.weft + c.weft;
        sum.warp += a.warp + b.warp + c.warp;
        sum.pull_x += a.pull_x + b.pull_x + c.pull_x;
        sum.pull_y += a.pull_y + b.pull_y + c.pull_y;
        sum.pull_z += a.pull_z + b.pull_z + c.pull_z;
        sum.by_weft += a.by_weft + b.by_weft + c.by_weft;
        sum.by_warp += a.by_warp + b.by_warp + c.by_warp;
    }
    let even = sum.weft + sum.warp;
    let odd = sum.weft - sum.warp;
    let p = even / max(length(even), 1e-30);
    let q = odd / max(length(odd), 1e-30);
    let flat_weft = 0.70710678 * (p + q);
    let flat_warp = 0.70710678 * (p - q);
    let pull = transpose(mat3x3f(
        sum.pull_x - flat_weft.x * sum.by_weft - flat_warp.x * sum.by_warp,
        sum.pull_y - flat_weft.y * sum.by_weft - flat_warp.y * sum.by_warp,
        sum.pull_z - flat_weft.z * sum.by_weft - flat_warp.z * sum.by_warp,
    ));
    let w = x[id.x].w;
    bends_out[id.x] = Sum(
        sum.strains,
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

fn own_response(i: u32) -> mat3x3f {
    let g = gives[i];
    let rate = u.time.z * u.time.z;
    let s = sums[i];
    return full(s.line + rate * vec3f(g[0], g[1], g[2]), s.mixed + rate * vec3f(g[3], g[4], g[5]));
}

@compute @workgroup_size(64)
fn ease(@builtin(global_invocation_id) id: vec3u) {
    let i = id.x;
    if i >= arrayLength(&sums) || i + 1u >= arrayLength(&starts) { return; }
    if starts[i] == starts[i + 1u] { return; }
    var own = own_response(i);
    let stress = stress_in[i].xyz;
    var left = -sums[i].strain - own * stress;
    for (var k = starts[i]; k < starts[i + 1u]; k++) {
        let b = blocks[k];
        let m = block(b);
        left -= m * stress_in[b.node].xyz;
        if b.node == i { own += m; }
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
    // Lists of single numbers are padded at the end. Counted by them, zeros would
    // be written behind `stress_all`, into whatever buffer lies there.
    let count = arrayLength(&stress_all);
    for (var i = lane; i < count; i += 256u) {
        let g = gives[i];
        let rate = u.time.z * u.time.z;
        let s = sums[i];
        var line = s.line + rate * vec3f(g[0], g[1], g[2]);
        var mixed = s.mixed + rate * vec3f(g[3], g[4], g[5]);
        node[i] = Node(vec3f(0.), starts[i], s.strain, starts[i + 1u], line, mixed);
    }
    for (var step = 0u; step < STEPS; step++) {
        workgroupBarrier();
        for (var i = lane; i < count; i += 256u) {
            let n = node[i];
            if n.first == n.last { continue; }
            var own = full(n.line, n.mixed);
            var left = -n.strain - own * n.stress;
            for (var k = n.first; k < n.last; k++) {
                let b = blocks[k];
                let m = block(b);
                left -= m * node[b.node].stress;
                if b.node == i { own += m; }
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

fn pull_at(k: u32, last: u32) -> vec3f {
    let fan = fans[min(k, last)];
    let t = flats[fan >> 2u];
    let a = origin[t.ids[0]].xyz;
    let b = origin[t.ids[1]].xyz;
    let c = origin[t.ids[2]].xyz;
    let load = (turned(loads[t.ids[0]].xyz, -t.turns.x, 1.)
        + turned(loads[t.ids[1]].xyz, -t.turns.y, 1.)
        + turned(loads[t.ids[2]].xyz, -t.turns.z, 1.)) / 3.;
    let p = pull_of(select(0., t.area, k <= last) * load, strain(a, b, c, t.gradients));
    let g = slopes(t.gradients, fan & 3u);
    return g.x * p.weft + g.y * p.warp;
}

// Moves the vertices by the stress. The shape is that of the start of the
// substep, which keeps the energy of waves in taut cloth.
@compute @workgroup_size(64)
fn pull(@builtin(global_invocation_id) id: vec3u) {
    if id.x >= u.counts.x { return; }
    let p = x[id.x];
    let end = starts[id.x + 1u];
    if p.w == 0. || starts[id.x] == end { return; }
    var move_by = vec3f(0.);
    for (var k = starts[id.x]; k < end; k += 3u) {
        move_by += pull_at(k, end - 1u) + pull_at(k + 1u, end - 1u) + pull_at(k + 2u, end - 1u);
    }
    shift(id.x, p, p.w * move_by + u.keep.x * pulled[id.x].xyz);
}
