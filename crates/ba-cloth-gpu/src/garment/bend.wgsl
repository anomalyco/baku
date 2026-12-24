// Bending. The first pass measures every fold (`measure`) and adds up the moment
// around every node (`gather`). Later passes compute each fold's angle change once
// (`reangle`) and gather the updated node moments (`follow`). Each pass then
// evaluates every fold's torque once into a compact `f32` buffer (`torque`) and
// accumulates the vertex forces in the present pose (`push`), so corners of a sharp
// fold move along an arc without repeating the two-hop `ends -> moments` gather
// six times per fold or spilling a large `End` prefetch array.
struct Pass {
    carry: f32,
    step: f32,
    room: f32,
    flags: u32,
    part: f32,
    usual: f32,
    folds: u32,
    nodes: u32,
    ends: u32,
    pad0: u32,
    pad1: u32,
    pad2: u32,
}
struct Fold { ids: vec4u, heights: vec2f } // squared, at rest
struct Slip { most: f32, give: f32, rate: f32 } // torque that slips, radians per torque, 1/s
struct Node {
    spokes: vec2u, // first, end
    vertex: u32,
    hardening: f32,
    damping: f32,
    fastest: f32,
    owner: u32, // 1 on the single node that copies x[vertex] into flight[vertex]
    pad: u32,
}
struct End { moment: vec3f, node: u32 }
struct Spoke { moment: vec3f, fold: u32 }
struct Share { ids: array<u32, 2>, folds: array<u32, 3> } // the top bit of a fold is its sign
@group(1) @binding(0) var<uniform> now: Pass;
@group(1) @binding(1) var<storage, read_write> states: array<vec2f>; // angle at rest and last
@group(1) @binding(2) var<storage, read_write> stress: array<vec4f>; // moments without damping
@group(1) @binding(3) var<storage, read_write> turns: array<vec4f>; // angle past rest, change, squeeze, angle
@group(1) @binding(4) var<storage, read_write> first: array<vec4f>; // moment in free flight, growth
@group(1) @binding(5) var<storage, read_write> moments: array<vec4f>;
@group(1) @binding(6) var<storage, read_write> flight: array<vec4f>; // positions the passes start from
@group(1) @binding(7) var<storage, read_write> fold_val: array<f32>; // delta angle (reangle->follow), then torque (torque->push)
@group(1) @binding(8) var<storage, read> folds: array<Fold>;
@group(1) @binding(9) var<storage, read> slips: array<Slip>;
@group(1) @binding(10) var<storage, read> ends: array<array<End, 2>>; // of every fold
@group(1) @binding(11) var<storage, read> nodes: array<Node>;
@group(1) @binding(12) var<storage, read> spokes: array<Spoke>;
@group(1) @binding(13) var<storage, read> starts: array<u32>; // shares of a vertex
@group(1) @binding(14) var<storage, read> shares: array<Share>;
@group(1) @binding(15) var<storage, read> here: array<vec4f>; // ways after the last pass
@group(1) @binding(16) var<storage, read_write> other: array<vec4f>; // the pass before, then the next

const CALM: f32 = 25.;
const TAU: f32 = 6.28318530718;
// Squared sine of a corner that is no corner. Below, rounding decides the area.
const NO_CORNER: f32 = 1e-10;
// Floor well above f32 min normal so reciprocals and inverseSqrt stay finite.
const TINY_SQ: f32 = 1e-30;
// Sentinel squeeze for a fold with a degenerate triangle.
const DEGENERATE: f32 = 1e30;
// Largest f32 strictly representable as u32.
const MAX_U32_F32: f32 = 4294967040.;

// Neighbours are fetched in batches to overlap indirect load latency. Because
// `torque` and `reangle` materialize scalar values per fold, no `End` or `e/p/q`
// arrays are held live across the batch.
const BATCH: u32 = 8u;

var<workgroup> wg_urge: atomic<u32>;

struct Turned { angle: f32, squeeze: f32 }

// Same sign as `fold_angle`: positive bends away from the front. A triangle
// without area faces no side; its fold stays as it was. A fold that is pushed past
// half a turn keeps counting, so it opens the way it closed.
fn angle(f: Fold, a: vec3f, b: vec3f, c: vec3f, d: vec3f, last: f32) -> Turned {
    let e = b - a;
    let p = c - a;
    let q = d - a;
    let l = cross(e, p);
    let r = cross(q, e);
    let ee = dot(e, e);
    let ll = dot(l, l);
    let rr = dot(r, r);
    let known = last < 1e8;
    let fallback = Turned(select(0., last, known), DEGENERATE);
    if !(ee > TINY_SQ)
        || !(ll > max(NO_CORNER * ee * dot(p, p), TINY_SQ))
        || !(rr > max(NO_CORNER * ee * dot(q, q), TINY_SQ))
    {
        return fallback;
    }
    let sy = dot(e * inverseSqrt(ee), cross(l, r));
    let cx = dot(l, r);
    if sy == 0. && cx == 0. { return fallback; }
    let turned = atan2(sy, cx);
    let squeeze = min(ee * max(f.heights.x / ll, f.heights.y / rr), DEGENERATE);
    return Turned(select(turned, turned + TAU * round((last - turned) / TAU), known), squeeze);
}

@compute @workgroup_size(64)
fn measure(@builtin(global_invocation_id) id: vec3u) {
    let j = id.x;
    if j >= now.folds { return; }
    let f = folds[j];
    var state = states[j];
    // Threads slip where the torque asks for more than the crease angle. Going by
    // the torque of the last substep and not by the angle of the single fold, a
    // crease only ever takes energy out and never keeps a ripple that nothing
    // presses.
    let slip = slips[j];
    if slip.rate > 0. && j < now.ends {
        let e = ends[j];
        let t = dot(e[0].moment, stress[e[0].node].xyz) + dot(e[1].moment, stress[e[1].node].xyz);
        let past = abs(t) - slip.most;
        if past > 0. { state.x += sign(t) * past * slip.give * (1. - exp(-slip.rate * u.gravity.w)); }
    }
    let a = origin[f.ids.x].xyz;
    let before = angle(f, a, origin[f.ids.y].xyz, origin[f.ids.z].xyz, origin[f.ids.w].xyz, state.y).angle;
    let after = angle(f, x[f.ids.x].xyz, x[f.ids.y].xyz, x[f.ids.z].xyz, x[f.ids.w].xyz, before);
    states[j] = vec2f(state.x, after.angle);
    turns[j] = vec4f(after.angle - state.x, after.angle - before, after.squeeze, after.angle);
}

@compute @workgroup_size(64)
fn gather(
    @builtin(global_invocation_id) id: vec3u,
    @builtin(local_invocation_index) lid: u32,
) {
    // Workgroup memory is not zero-initialized by the pipeline.
    if lid == 0u { atomicStore(&wg_urge, 0u); }
    var my_urge = 0u;
    let j = id.x;
    if j < now.nodes {
        let node = nodes[j];
        if node.owner != 0u {
            flight[node.vertex] = x[node.vertex];
        }
        var bent = vec3f(0.);
        var change = vec3f(0.);
        var squeeze = 1.;
        var sharp = 0.;
        for (var begins = node.spokes.x; begins < node.spokes.y; begins += BATCH) {
            var m: array<vec3f, BATCH>;
            var fid: array<u32, BATCH>;
            for (var k = 0u; k < BATCH; k++) {
                let s = spokes[min(begins + k, node.spokes.y - 1u)];
                m[k] = s.moment;
                fid[k] = s.fold;
            }
            var turned: array<vec4f, BATCH>;
            for (var k = 0u; k < BATCH; k++) { turned[k] = turns[fid[k]]; }
            for (var k = 0u; k < BATCH; k++) {
                if begins + k >= node.spokes.y { break; }
                let t = turned[k];
                bent += m[k] * t.x;
                change += m[k] * t.y;
                squeeze = max(squeeze, t.z);
                if t.z < DEGENERATE {
                    sharp = max(sharp, abs(t.x));
                }
            }
        }
        let harder = node.hardening * dot(bent, bent);
        let rate = node.damping * u.time.z;
        // Triangles that lost their height, sharp folds that hardened and strong torques
        // that turn with their triangles would act faster than the passes can follow.
        // They get what is stable.
        let growth = 1. + 3. * harder + rate;
        var share = 0.;
        if squeeze < DEGENERATE {
            let demand = (growth + sharp) * squeeze * node.fastest;
            if demand > 0. {
                share = min(1., now.room / max(demand, TINY_SQ));
            } else if demand == 0. {
                share = 1.;
            }
            if sharp > 0. && node.fastest > 0. && now.usual > 0. {
                // A non-interpenetrating hinge turns at most half a turn (pi);
                // multi-turn unwrapped angles are already softened by `share`
                // above and must not inflate the whole frame's substep count.
                let turn = min(sharp, 0.5 * TAU);
                let ask = ceil(turn * sqrt(min(node.fastest / CALM, now.usual)));
                if ask > 0. {
                    my_urge = u32(min(ask, MAX_U32_F32));
                }
            }
        }
        bent *= 1. + harder;
        stress[j] = vec4f(share * bent, 0.);
        let moment = share * (bent + rate * change);
        first[j] = vec4f(moment, share * growth);
        moments[j] = vec4f(moment, 0.);
    }
    workgroupBarrier();
    if my_urge > 0u { atomicMax(&wg_urge, my_urge); }
    workgroupBarrier();
    if lid == 0u {
        let best = atomicLoad(&wg_urge);
        if best > 0u { atomicMax(&status[STATUS_BEND_URGE], best); }
    }
}

fn way(i: u32) -> vec3f { return here[i].xyz; }

@compute @workgroup_size(64)
fn reangle(@builtin(global_invocation_id) id: vec3u) {
    let j = id.x;
    if j >= now.folds { return; }
    let ids = folds[j].ids;
    let a = flight[ids.x].xyz;
    let own = way(ids.x);
    let e = flight[ids.y].xyz - a + (way(ids.y) - own);
    let p = flight[ids.z].xyz - a + (way(ids.z) - own);
    let q = flight[ids.w].xyz - a + (way(ids.w) - own);
    let l = cross(e, p);
    let r = cross(q, e);
    let ee = dot(e, e);
    let ll = dot(l, l);
    let rr = dot(r, r);
    var delta = 0.;
    if (ee > TINY_SQ)
        && (ll > max(NO_CORNER * ee * dot(p, p), TINY_SQ))
        && (rr > max(NO_CORNER * ee * dot(q, q), TINY_SQ))
    {
        let sy = dot(e * inverseSqrt(ee), cross(l, r));
        let cx = dot(l, r);
        if sy != 0. || cx != 0. {
            let turned = atan2(sy, cx) - turns[j].w;
            delta = turned - TAU * round(turned / TAU);
        }
    }
    fold_val[j] = delta;
}

@compute @workgroup_size(64)
fn follow(@builtin(global_invocation_id) id: vec3u) {
    let j = id.x;
    if j >= now.nodes { return; }
    let node = nodes[j];
    var more = vec3f(0.);
    for (var begins = node.spokes.x; begins < node.spokes.y; begins += BATCH) {
        var m: array<vec3f, BATCH>;
        var fid: array<u32, BATCH>;
        for (var k = 0u; k < BATCH; k++) {
            let s = spokes[min(begins + k, node.spokes.y - 1u)];
            m[k] = s.moment;
            fid[k] = s.fold;
        }
        var d: array<f32, BATCH>;
        for (var k = 0u; k < BATCH; k++) { d[k] = fold_val[fid[k]]; }
        for (var k = 0u; k < BATCH; k++) {
            if begins + k >= node.spokes.y { break; }
            more += m[k] * d[k];
        }
    }
    let start = first[j];
    moments[j] = vec4f(start.xyz + start.w * more, 0.);
}

@compute @workgroup_size(64)
fn torque(@builtin(global_invocation_id) id: vec3u) {
    let j = id.x;
    if j >= now.ends || j >= now.folds { return; }
    let e = ends[j];
    fold_val[j] = dot(e[0].moment, moments[e[0].node].xyz) + dot(e[1].moment, moments[e[1].node].xyz);
}

// Two sides of a triangle from a corner, and what turns heights into angles.
struct Shape { normal: vec3f, along: f32, across: f32, both: f32, least: f32 }

fn shape(p: vec3f, q: vec3f) -> Shape {
    let n = cross(p, q);
    let nn = dot(n, n);
    let pp = dot(p, p);
    let qq = dot(q, q);
    if !(pp > TINY_SQ) || !(qq > TINY_SQ) || !(nn > max(NO_CORNER * pp * qq, TINY_SQ)) {
        return Shape();
    }
    let least = inverseSqrt(nn);
    return Shape(n * least, sqrt(pp), sqrt(qq), dot(p, q), least);
}

@compute @workgroup_size(64)
fn push(@builtin(global_invocation_id) id: vec3u) {
    let i = id.x;
    if i >= u.counts.x { return; }
    // Passes add up small ways. Rounded positions would shake a stiff cloth more
    // with every pass.
    var next = vec3f(0.);
    let p = flight[i];
    let count = min(now.ends, now.folds);
    if p.w > 0. && count > 0u {
        let last_end = count - 1u;
        let begin = (now.flags & 1u) != 0u;
        let last = select(way(i), vec3f(0.), begin);
        var force = vec3f(0.);
        let end = starts[i + 1u];
        for (var begins = starts[i]; begins < end; begins += BATCH) {
            var around: array<Share, BATCH>;
            for (var k = 0u; k < BATCH; k++) { around[k] = shares[min(begins + k, end - 1u)]; }
            var b: array<vec3f, BATCH>;
            var d: array<vec3f, BATCH>;
            var tq: array<vec3f, BATCH>;
            for (var k = 0u; k < BATCH; k++) {
                let c = around[k];
                b[k] = flight[c.ids[0]].xyz - p.xyz;
                d[k] = flight[c.ids[1]].xyz - p.xyz;
                if !begin {
                    b[k] += way(c.ids[0]) - last;
                    d[k] += way(c.ids[1]) - last;
                }
                for (var m = 0u; m < 3u; m++) {
                    let fold = c.folds[m];
                    let t = fold_val[min(fold & 0x7fffffffu, last_end)];
                    tq[k][m] = select(select(t, -t, (fold >> 31u) == 1u), 0., fold == 0xffffffffu);
                }
            }
            for (var k = 0u; k < BATCH; k++) {
                if begins + k >= end { break; }
                let s = shape(b[k], d[k]);
                if s.least == 0. { continue; }
                force += s.normal * s.least * (length(d[k] - b[k]) * tq[k].z
                    - (s.along - s.both / s.along) * tq[k].x
                    - (s.across - s.both / s.across) * tq[k].y);
            }
        }
        next = now.step * p.w * force;
        if !begin {
            // Before the first pass there was no way yet, only that of the last substep.
            let before = select(other[i].xyz, vec3f(0.), (now.flags & 4u) != 0u);
            next += last + now.carry * (last - before);
        }
    }
    if (now.flags & 2u) != 0u {
        if p.w > 0. { shift(i, p, now.part * next); }
    } else {
        other[i] = vec4f(next, 0.);
    }
}
