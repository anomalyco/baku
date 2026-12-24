struct Entry { id: u32, weight: f32, turn: f32 }
// Strain times area, and the response to stress that flat cloth does not have:
// bent and crumpled threads pull their vertices even where the stress is even.
struct Sum { strain: vec3f, line: vec3f, mixed: vec3f }
struct Block { m: array<f32, 9>, node: u32 }

@group(1) @binding(0) var<storage, read> starts: array<u32>;
@group(1) @binding(1) var<storage, read> fans: array<u32>; // triangle and corner
@group(1) @binding(2) var<storage, read> flats: array<Flat>;

@group(1) @binding(4) var<storage, read_write> bends_out: array<Sum>;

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
    for (var k = starts[id.x]; k < starts[id.x + 1u]; k++) {
        let corner = fans[k] & 3u;
        let t = flats[fans[k] >> 2u];
        let turn = t.turns[corner];
        let s = strain(x[t.ids[0]].xyz, x[t.ids[1]].xyz, x[t.ids[2]].xyz, t.gradients);
        // Strain that the pull kept from the last substep does not explain.
        let p = kept[fans[k] >> 2u];
        let push = vec3f(
            dot(p.warp, s.warp),
            dot(p.weft, s.weft),
            (dot(p.warp, s.by_warp) + dot(p.weft, s.by_weft)) / (dot(s.by_warp, s.by_warp) + dot(s.by_weft, s.by_weft)),
        ) * (u.time.z * u.time.z / t.area);
        let give = vec3f(t.give.x * push.x + t.give.z * push.y, t.give.z * push.x + t.give.y * push.y, t.give.w * push.z);
        strains += t.area / 3. * turned(s.value + give, turn, 0.5);
        weft += t.area * (cos(turn) * s.weft - sin(turn) * s.warp);
        warp += t.area * (sin(turn) * s.weft + cos(turn) * s.warp);
    }
    let even = weft + warp;
    let odd = weft - warp;
    let p = even / max(length(even), 1e-30);
    let q = odd / max(length(odd), 1e-30);
    let flat_weft = 0.70710678 * (p + q);
    let flat_warp = 0.70710678 * (p - q);
    // Pull by a unit of warp, weft and shear stress in the frame of the vertex.
    var pull = mat3x3f();
    for (var k = starts[id.x]; k < starts[id.x + 1u]; k++) {
        let corner = fans[k] & 3u;
        let t = flats[fans[k] >> 2u];
        let turn = t.turns[corner];
        let s = strain(x[t.ids[0]].xyz, x[t.ids[1]].xyz, x[t.ids[2]].xyz, t.gradients);
        let own_weft = cos(turn) * flat_weft + sin(turn) * flat_warp;
        let own_warp = cos(turn) * flat_warp - sin(turn) * flat_weft;
        let g = slopes(t.gradients, corner);
        let own = transpose(mat3x3f(
            g.y * (s.warp - own_warp),
            g.x * (s.weft - own_weft),
            g.x * (s.by_weft - own_warp) + g.y * (s.by_warp - own_weft),
        ));
        pull += t.area * transpose(mat3x3f(turned(own[0], turn, 0.5), turned(own[1], turn, 0.5), turned(own[2], turn, 0.5)));
    }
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

@compute @workgroup_size(64)
fn gather_nodes(@builtin(global_invocation_id) id: vec3u) {
    if id.x >= arrayLength(&sums_out) || id.x + 1u >= arrayLength(&starts) { return; }
    var sum: Sum;
    for (var k = starts[id.x]; k < starts[id.x + 1u]; k++) {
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
    sums_out[id.x] = sum;
}

@group(1) @binding(1) var<storage, read> blocks: array<Block>;
@group(1) @binding(2) var<storage, read> gives: array<array<f32, 6>>;
@group(1) @binding(3) var<storage, read> sums: array<Sum>;
@group(1) @binding(4) var<storage, read> stress_in: array<vec4f>;
@group(1) @binding(5) var<storage, read_write> stress_out: array<vec4f>;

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
    stress_out[i] = vec4f(stress + EASE * solve3(own, left), 0.);
}

@group(1) @binding(4) var<storage, read> round_starts: array<u32>;
@group(1) @binding(5) var<storage, read> order: array<u32>;
@group(1) @binding(6) var<storage, read_write> stress_all: array<vec4f>;
var<workgroup> local: array<vec3f, ROOM>;

@compute @workgroup_size(64)
fn solve_all(@builtin(local_invocation_index) lane: u32) {
    let rounds = arrayLength(&round_starts) - 1u;
    let count = arrayLength(&starts) - 1u;
    for (var k = lane; k < count; k += 64u) { local[k] = vec3f(0.); }
    for (var sweep = 0u; sweep < SWEEPS; sweep++) {
        for (var step = 0u; step < 2u * rounds; step++) {
            var round = step;
            if step >= rounds { round = 2u * rounds - 1u - step; }
            workgroupBarrier();
            for (var n = round_starts[round] + lane; n < round_starts[round + 1u]; n += 64u) {
                let i = order[n];
                if starts[i] == starts[i + 1u] { continue; }
                var own = own_response(i);
                var left = -sums[i].strain;
                for (var k = starts[i]; k < starts[i + 1u]; k++) {
                    let b = blocks[k];
                    if b.node == i { own += block(b); } else { left -= block(b) * local[b.node]; }
                }
                local[i] = solve3(own, left);
            }
        }
    }
    workgroupBarrier();
    for (var k = lane; k < count; k += 64u) { stress_all[k] = vec4f(local[k], 0.); }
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
    shift(id.x, p, p.w * move_by);
}

// Starts from the pull at the end of the last substep, along the threads as they
// lay then. A steady load is thus found once and not in every substep anew.
@group(1) @binding(3) var<storage, read> kept: array<Pull>;
@compute @workgroup_size(64)
fn resume(@builtin(global_invocation_id) id: vec3u) {
    if id.x >= u.counts.x { return; }
    let p = x[id.x];
    if p.w == 0. { return; }
    var move_by = vec3f(0.);
    for (var k = starts[id.x]; k < starts[id.x + 1u]; k++) {
        let g = slopes(flats[fans[k] >> 2u].gradients, fans[k] & 3u);
        let pull = kept[fans[k] >> 2u];
        move_by += g.x * pull.weft + g.y * pull.warp;
    }
    shift(id.x, p, p.w * move_by);
}

@group(1) @binding(0) var<storage, read> step_change: array<f32>;
@group(1) @binding(1) var<storage, read_write> fading: array<Pull>;
// All of the old pull would make the cloth ring: what is wrong in it has to fade.
@compute @workgroup_size(64)
fn fade(@builtin(global_invocation_id) id: vec3u) {
    if id.x >= u.counts.y { return; }
    var part = KEEP;
    if u.counts.z == 0u { part *= step_change[0]; }
    fading[id.x] = Pull(part * fading[id.x].weft, part * fading[id.x].warp);
}
