struct Entry { id: u32, weight: f32, turn: f32 }
// Strain times area, and the response to stress that flat cloth does not have:
// bent and crumpled threads pull their vertices even where the stress is even.
struct Sum { strain: vec3f, line: vec3f, mixed: vec3f }
struct Block { m: array<f32, 9>, node: u32 }

@group(1) @binding(0) var<storage, read> starts: array<u32>;
@group(1) @binding(1) var<storage, read> fans: array<u32>; // triangle and corner
@group(1) @binding(2) var<storage, read> flats: array<Flat>;

@group(1) @binding(3) var<storage, read> kept: array<Pull>; // before `u.keep`
// Movement by the pull of all threads at the end of the last substep, along the
// threads as they lay then. A steady load is thus found once and not in every
// substep anew. It joins the cloth only after bending, which would fight it.
@group(1) @binding(4) var<storage, read> pulled: array<vec4f>;
@group(1) @binding(5) var<storage, read> limits: array<vec2f>;
@group(1) @binding(6) var<storage, read_write> bends_out: array<Sum>;

fn pulled_on(i: u32) -> vec3f { return x[i].xyz + u.keep.x * pulled[i].xyz; }

fn slopes(g: vec4f, corner: u32) -> vec2f {
    return select(select(g.zw, g.xy, corner == 1u), vec2f(-g.x - g.z, -g.y - g.w), corner == 0u);
}

@compute @workgroup_size(64)
fn measure(@builtin(global_invocation_id) id: vec3u) {
    if id.x >= u.counts.x { return; }
    let first = starts[id.x];
    let end = starts[id.x + 1u];
    if first == end {
        bends_out[id.x] = Sum(vec3f(0.), vec3f(0.), vec3f(0.));
        return;
    }
    var strains = vec3f(0.);
    var weft = vec3f(0.);
    var warp = vec3f(0.);
    var pull_x = vec3f(0.);
    var pull_y = vec3f(0.);
    var pull_z = vec3f(0.);
    var by_weft = vec3f(0.);
    var by_warp = vec3f(0.);
    let keep_rate = u.keep.x * u.time.z * u.time.z;
    for (var k = first; k < end; k++) {
        let fan = fans[k];
        let corner = fan & 3u;
        let ti = fan >> 2u;
        let t = flats[ti];
        let p = kept[ti];
        let area = t.area;
        let s = strain(pulled_on(t.ids[0]), pulled_on(t.ids[1]), pulled_on(t.ids[2]), t.gradients);
        // Strain that the elastic part of the kept pull does not explain.
        // Force past the hard stretch limit carries zero compliance, so clamp
        // the explained warp/weft strain to the fabric's limit.
        let inv_area = select(0., keep_rate / max(area, 1e-30), area > 1e-30);
        let push = push_of(p, s) * inv_area;
        let lim = limits[t.material];
        let give_xy = clamp(
            vec2f(t.give.x * push.x + t.give.z * push.y, t.give.z * push.x + t.give.y * push.y),
            -lim,
            lim,
        );
        let resid = s.value + vec3f(give_xy, t.give.w * push.z);
        let g = slopes(t.gradients, corner);
        let c0 = g.y * s.warp;
        let c1 = g.x * s.weft;
        let c2 = g.x * s.by_weft + g.y * s.by_warp;
        let ox = vec3f(c0.x, c1.x, c2.x);
        let oy = vec3f(c0.y, c1.y, c2.y);
        let oz = vec3f(c0.z, c1.z, c2.z);
        let turn = t.turns[corner];
        if turn == 0. {
            strains += (area * (1. / 3.)) * resid;
            weft += area * s.weft;
            warp += area * s.warp;
            pull_x += area * ox;
            pull_y += area * oy;
            pull_z += area * oz;
            by_weft += area * vec3f(0., g.x, g.y);
            by_warp += area * vec3f(g.y, 0., g.x);
        } else {
            let c = cos(turn);
            let n = sin(turn);
            let s2 = 2. * n * c;
            let c2 = c * c - n * n;
            strains += (area * (1. / 3.)) * turned_sc(resid, s2, c2, 0.5, 2.);
            weft += area * (c * s.weft - n * s.warp);
            warp += area * (n * s.weft + c * s.warp);
            pull_x += area * turned_sc(ox, s2, c2, 0.5, 2.);
            pull_y += area * turned_sc(oy, s2, c2, 0.5, 2.);
            pull_z += area * turned_sc(oz, s2, c2, 0.5, 2.);
            by_weft += area * turned_sc(vec3f(-g.y * n, g.x * c, g.y * c - g.x * n), s2, c2, 0.5, 2.);
            by_warp += area * turned_sc(vec3f(g.y * c, g.x * n, g.x * c + g.y * n), s2, c2, 0.5, 2.);
        }
    }
    let even = weft + warp;
    let odd = weft - warp;
    let p = even * inverseSqrt(max(dot(even, even), 1e-30));
    let q = odd * inverseSqrt(max(dot(odd, odd), 1e-30));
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

var<workgroup> parts: array<Sum, 32>;

// One warp per node: a node has some eighty entries, reduced in a fixed tree
// order so the same strains always give the same bits.
@compute @workgroup_size(32)
fn gather(@builtin(workgroup_id) group: vec3u, @builtin(local_invocation_index) lane: u32) {
    let i = group.x;
    var sum: Sum;
    let end = starts[i + 1u];
    for (var k = starts[i] + lane; k < end; k += 32u) {
        let e = entries[k];
        let own = sums_in[e.id];
        if e.turn == 0. {
            sum.strain += e.weight * own.strain;
            sum.line += e.weight * own.line;
            sum.mixed += e.weight * own.mixed;
        } else {
            let s2 = sin(2. * e.turn);
            let c2 = cos(2. * e.turn);
            sum.strain += e.weight * turned_sc(own.strain, s2, c2, 0.5, 2.);
            var m = full(own.line, own.mixed);
            m = transpose(mat3x3f(
                turned_sc(m[0], s2, c2, 0.5, 2.),
                turned_sc(m[1], s2, c2, 0.5, 2.),
                turned_sc(m[2], s2, c2, 0.5, 2.),
            ));
            m = mat3x3f(
                turned_sc(m[0], s2, c2, 0.5, 2.),
                turned_sc(m[1], s2, c2, 0.5, 2.),
                turned_sc(m[2], s2, c2, 0.5, 2.),
            );
            sum.line += e.weight * vec3f(m[0][0], m[1][1], m[2][2]);
            sum.mixed += e.weight * vec3f(m[0][1], m[0][2], m[1][2]);
        }
    }
    parts[lane] = sum;
    // Always in the same order, so that the same strains give the same bits.
    for (var stride = 16u; stride > 0u; stride >>= 1u) {
        workgroupBarrier();
        if lane < stride {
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
struct EaseParams { count: u32, pace: f32, pad0: u32, pad1: u32 }
@group(1) @binding(4) var<storage, read> stress_in: array<vec4f>;
@group(1) @binding(5) var<storage, read_write> stress_out: array<vec4f>;
@group(1) @binding(6) var<uniform> ease_params: EaseParams;

fn block(b: Block) -> mat3x3f {
    return mat3x3f(b.m[0], b.m[1], b.m[2], b.m[3], b.m[4], b.m[5], b.m[6], b.m[7], b.m[8]);
}

fn own_response(i: u32) -> mat3x3f {
    let g = gives[i];
    let rate = u.time.z * u.time.z;
    let s = sums[i];
    return full(s.line + rate * vec3f(g[0], g[1], g[2]), s.mixed + rate * vec3f(g[3], g[4], g[5]));
}

var<workgroup> ease_acc: array<vec3f, 64>;

// Eight lanes cooperate per node (8 nodes per workgroup) so rows of ~18 blocks
// spread across the GPU and read neighboring blocks together. Each row places
// its diagonal block first when present.
@compute @workgroup_size(64)
fn ease(@builtin(workgroup_id) group: vec3u, @builtin(local_invocation_index) lane: u32) {
    let slot = lane >> 3u;
    let sub = lane & 7u;
    let i = group.x * 8u + slot;
    var acc = vec3f(0.);
    var first = 0u;
    var last = 0u;
    if i < ease_params.count {
        first = starts[i];
        last = starts[i + 1u];
        for (var k = first + sub; k < last; k += 8u) {
            let b = blocks[k];
            acc += block(b) * stress_in[b.node].xyz;
        }
    }
    ease_acc[lane] = acc;
    workgroupBarrier();
    if sub == 0u && i < ease_params.count {
        if first == last {
            stress_out[i] = vec4f(0.);
            return;
        }
        let base = slot << 3u;
        let row_sum = ((ease_acc[base] + ease_acc[base + 1u]) + (ease_acc[base + 2u] + ease_acc[base + 3u]))
            + ((ease_acc[base + 4u] + ease_acc[base + 5u]) + (ease_acc[base + 6u] + ease_acc[base + 7u]));
        var own = own_response(i);
        let stress = stress_in[i].xyz;
        let left = -sums[i].strain - own * stress - row_sum;
        let b0 = blocks[first];
        let has_diag = b0.node == i;
        if has_diag { own += block(b0); }
        let pace = select(ease_params.pace, 1., has_diag && last == first + 1u);
        stress_out[i] = vec4f(stress + pace * solve3(own, left), 0.);
    }
}

@group(1) @binding(4) var<storage, read> paces: array<f32>;
@group(1) @binding(5) var<storage, read_write> stress_all: array<vec4f>;
@group(1) @binding(6) var<uniform> solve_params: vec4u;
struct Node {
    stress: vec3f, first: u32,
    strain: vec3f, last: u32,
    line: vec3f, mixed: vec3f,
    inv_line: vec3f, inv_mixed: vec3f,
}
var<workgroup> node: array<Node, ROOM>;
var<workgroup> next: array<vec3f, ROOM>;
var<workgroup> sa_acc: array<vec3f, 256>;

// The coarsest level, all of it in one workgroup: diagonal inverses are built
// once, step 0 skips the zero-stress matrix product, and two lanes share each row.
@compute @workgroup_size(256)
fn solve_all(@builtin(local_invocation_index) lane: u32) {
    let count = solve_params.x;
    let rate = u.time.z * u.time.z;
    let pace0 = select(0., paces[0], STEPS > 0u);
    for (var i = lane; i < count; i += 256u) {
        let g = gives[i];
        let s = sums[i];
        var first = starts[i];
        let last = starts[i + 1u];
        let line = s.line + rate * vec3f(g[0], g[1], g[2]);
        let mixed = s.mixed + rate * vec3f(g[3], g[4], g[5]);
        var inv_l = vec3f(0.);
        var inv_m = vec3f(0.);
        var st = vec3f(0.);
        if first != last {
            var own = full(line, mixed);
            let b0 = blocks[first];
            let has_diag = b0.node == i;
            if has_diag { own += block(b0); }
            let inv = inv3_sym(own);
            inv_l = inv[0];
            inv_m = inv[1];
            if has_diag && last == first + 1u {
                // Uncoupled node (eigenvalue 1): solve its 3x3 block directly
                // instead of applying Chebyshev paces that overshoot at 1.
                st = full(inv_l, inv_m) * (-s.strain);
                first = last;
            } else if STEPS > 0u {
                st = pace0 * (full(inv_l, inv_m) * (-s.strain));
            }
        }
        node[i] = Node(st, first, s.strain, last, line, mixed, inv_l, inv_m);
    }
    // Pick the widest lane-per-node fanout that fits all nodes in one 256-thread
    // pass (4 for <= 64, 3 for <= 85, 2 otherwise).
    let width = select(select(2u, 3u, count <= 85u), 4u, count <= 64u);
    let per_pass = 256u / width;
    let grp = lane / width;
    let sub = lane - grp * width;
    for (var step = 1u; step < STEPS; step++) {
        workgroupBarrier();
        let pace = paces[step];
        for (var base = 0u; base < count; base += per_pass) {
            let i = base + grp;
            var acc = vec3f(0.);
            if grp < per_pass && i < count {
                let first = node[i].first;
                let last = node[i].last;
                for (var k = first + sub; k < last; k += width) {
                    let b = blocks[k];
                    acc += block(b) * node[b.node].stress;
                }
            }
            sa_acc[lane] = acc;
            workgroupBarrier();
            if sub == 0u && grp < per_pass && i < count {
                let n = node[i];
                if n.first != n.last {
                    var row_sum = sa_acc[lane] + sa_acc[lane + 1u];
                    if width >= 3u { row_sum += sa_acc[lane + 2u]; }
                    if width >= 4u { row_sum += sa_acc[lane + 3u]; }
                    let left = -n.strain - full(n.line, n.mixed) * n.stress - row_sum;
                    next[i] = n.stress + pace * (full(n.inv_line, n.inv_mixed) * left);
                }
            }
            if base + per_pass < count {
                workgroupBarrier();
            }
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
@group(1) @binding(4) var<uniform> follow_params: vec4u;

@compute @workgroup_size(64)
fn follow(@builtin(global_invocation_id) id: vec3u) {
    if id.x >= follow_params.x { return; }
    var sum = vec3f(0.);
    let end = starts[id.x + 1u];
    for (var k = starts[id.x]; k < end; k++) {
        let e = entries[k];
        sum += e.weight * turned(stress_above[e.id].xyz, e.turn, 1.);
    }
    stress_here[id.x] = vec4f(sum, 0.);
}

@group(1) @binding(3) var<storage, read> loads: array<vec4f>;
@group(1) @binding(5) var<storage, read_write> elastic_out: array<vec4f>; // [n..2n) tensile accel (m/s^2)

// Moves the vertices by the stress. The shape is that of the start of the
// substep, which keeps the energy of waves in taut cloth. Also records each
// vertex's exact tensile restoring acceleration at `origin` for body friction.
@compute @workgroup_size(64)
fn pull(@builtin(global_invocation_id) id: vec3u) {
    if id.x >= u.counts.x { return; }
    let p = x[id.x];
    let first = starts[id.x];
    let end = starts[id.x + 1u];
    if p.w == 0. || first == end {
        elastic_out[u.counts.x + id.x] = vec4f(0.);
        return;
    }
    var move_by = vec3f(0.);
    var elastic_f = vec3f(0.);
    for (var k = first; k < end; k++) {
        let fan = fans[k];
        let t = flats[fan >> 2u];
        let a = origin[t.ids[0]].xyz;
        let b = origin[t.ids[1]].xyz;
        let c = origin[t.ids[2]].xyz;
        let s = strain(a, b, c, t.gradients);
        let load = (turned(loads[t.ids[0]].xyz, -t.turns.x, 1.)
            + turned(loads[t.ids[1]].xyz, -t.turns.y, 1.)
            + turned(loads[t.ids[2]].xyz, -t.turns.z, 1.)) * (t.area * (1. / 3.));
        let pl = pull_of(load, s);
        let g = slopes(t.gradients, fan & 3u);
        move_by += g.x * pl.weft + g.y * pl.warp;
        let det = t.give.x * t.give.y - t.give.z * t.give.z;
        if det > 1e-30 {
            let inv_det = 1. / det;
            let sw = max((t.give.y * s.value.x - t.give.z * s.value.y) * inv_det, 0.);
            let sf = max((t.give.x * s.value.y - t.give.z * s.value.x) * inv_det, 0.);
            elastic_f -= t.area * (g.x * sf * s.weft + g.y * sw * s.warp);
        }
    }
    elastic_out[u.counts.x + id.x] = vec4f(origin[id.x].w * elastic_f, 0.);
    shift(id.x, p, p.w * move_by + u.keep.x * pulled[id.x].xyz);
}
