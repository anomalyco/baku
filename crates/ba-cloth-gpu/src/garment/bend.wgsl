// Bending. The first pass measures every fold (`measure`) and adds up the moment
// around every vertex (`gather`). Later passes measure how far the folds around it
// have turned since (`follow`). Each pass ends with the forces on every vertex
// (`push`), in its present pose: corners of a sharp fold move along an arc.
// A dispatch costs more than what it reads here, so `push` finds the torques of the
// folds around it from the moments, though each fold is then done four times.
struct Pass { carry: f32, step: f32, room: f32, flags: u32, part: f32, usual: f32 }
struct Fold { ids: vec4u, heights: vec2f } // squared, at rest
struct Slip { most: f32, give: f32, rate: f32 } // torque that slips, radians per torque, 1/s
struct Node {
    spokes: vec2u, // first, end
    vertex: u32,
    hardening: f32,
    damping: f32,
    fastest: f32,
    pad: vec2u,
}
struct End { moment: vec3f, node: u32 }
// The edge goes from the vertex to `along`, with `left` and `right` across.
struct Spoke { moment: vec3f, fold: u32, along: u32, left: u32, right: u32 }
struct Share { ids: array<u32, 2>, folds: array<u32, 3> } // the top bit of a fold is its sign
@group(1) @binding(0) var<uniform> now: Pass;
@group(1) @binding(1) var<storage, read_write> states: array<vec2f>; // angle at rest and last
@group(1) @binding(2) var<storage, read_write> stress: array<vec4f>; // moments without damping
@group(1) @binding(3) var<storage, read_write> turns: array<vec4f>; // angle past rest, change, squeeze, angle
@group(1) @binding(4) var<storage, read_write> first: array<vec4f>; // moment in free flight, growth
@group(1) @binding(5) var<storage, read_write> moments: array<vec4f>;
@group(1) @binding(6) var<storage, read_write> flight: array<vec4f>; // positions the passes start from
@group(1) @binding(7) var<storage, read> folds: array<Fold>;
@group(1) @binding(8) var<storage, read> slips: array<Slip>;
@group(1) @binding(9) var<storage, read> ends: array<array<End, 2>>; // of every fold
@group(1) @binding(10) var<storage, read> nodes: array<Node>;
@group(1) @binding(11) var<storage, read> spokes: array<Spoke>;
@group(1) @binding(12) var<storage, read> starts: array<u32>; // shares of a vertex
@group(1) @binding(13) var<storage, read> shares: array<Share>;
@group(1) @binding(14) var<storage, read> here: array<vec4f>; // ways after the last pass
@group(1) @binding(15) var<storage, read_write> other: array<vec4f>; // the pass before, then the next

const URGE: u32 = 60u; // status word
const CALM: f32 = 25.;
const TAU: f32 = 6.28318530718;
// Squared sine of a corner that is no corner. Below, rounding decides the area.
const NO_CORNER: f32 = 1e-10;

// Neighbours are fetched this many at a time. One by one, a thread would spend its
// time waiting: for the index, then for what it points to, and again for the next.
const BATCH: u32 = 6u;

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
    if ll <= NO_CORNER * ee * dot(p, p) || rr <= NO_CORNER * ee * dot(q, q) { return Turned(select(0., last, known), 1e30); }
    let turned = atan2(dot(e, cross(l, r)) * inverseSqrt(ee), dot(l, r));
    let squeeze = ee * max(f.heights.x / ll, f.heights.y / rr);
    return Turned(select(turned, turned + TAU * round((last - turned) / TAU), known), squeeze);
}

@compute @workgroup_size(64)
fn measure(@builtin(global_invocation_id) id: vec3u) {
    let j = id.x;
    if j >= arrayLength(&folds) { return; }
    let f = folds[j];
    var state = states[j];
    // Threads slip where the torque asks for more than the crease angle. Going by
    // the torque of the last substep and not by the angle of the single fold, a
    // crease only ever takes energy out and never keeps a ripple that nothing
    // presses.
    let slip = slips[j];
    if slip.rate > 0. {
        let e = ends[j];
        let torque = dot(e[0].moment, stress[e[0].node].xyz) + dot(e[1].moment, stress[e[1].node].xyz);
        let past = abs(torque) - slip.most;
        if past > 0. { state.x += sign(torque) * past * slip.give * (1. - exp(-slip.rate * u.gravity.w)); }
    }
    let a = origin[f.ids.x].xyz;
    let before = angle(f, a, origin[f.ids.y].xyz, origin[f.ids.z].xyz, origin[f.ids.w].xyz, state.y).angle;
    let after = angle(f, x[f.ids.x].xyz, x[f.ids.y].xyz, x[f.ids.z].xyz, x[f.ids.w].xyz, before);
    states[j] = vec2f(state.x, after.angle);
    turns[j] = vec4f(after.angle - state.x, after.angle - before, after.squeeze, after.angle);
}

@compute @workgroup_size(64)
fn gather(@builtin(global_invocation_id) id: vec3u) {
    let j = id.x;
    if j >= arrayLength(&nodes) { return; }
    let node = nodes[j];
    flight[node.vertex] = x[node.vertex];
    var bent = vec3f(0.);
    var change = vec3f(0.);
    var squeeze = 1.;
    var sharp = 0.;
    for (var begins = node.spokes.x; begins < node.spokes.y; begins += BATCH) {
      var around: array<Spoke, BATCH>;
      for (var k = 0u; k < BATCH; k++) { around[k] = spokes[min(begins + k, node.spokes.y - 1u)]; }
      var turned: array<vec4f, BATCH>;
      for (var k = 0u; k < BATCH; k++) { turned[k] = turns[around[k].fold]; }
      for (var k = 0u; k < BATCH; k++) {
        if begins + k >= node.spokes.y { break; }
        let s = around[k];
        let t = turned[k];
        bent += s.moment * t.x;
        change += s.moment * t.y;
        squeeze = max(squeeze, t.z);
        sharp = max(sharp, abs(t.x));
      }
    }
    let harder = node.hardening * dot(bent, bent);
    let rate = node.damping * u.time.z;
    // Triangles that lost their height, sharp folds that hardened and strong torques
    // that turn with their triangles would act faster than the passes can follow.
    // They get what is stable.
    let growth = 1. + 3. * harder + rate;
    let share = min(1., now.room / max((growth + sharp) * squeeze * node.fastest, 1e-30));
    atomicMax(&status[URGE], u32(ceil(sharp * sqrt(min(node.fastest / CALM, now.usual)))));
    bent *= 1. + harder;
    stress[j] = vec4f(share * bent, 0.);
    let moment = share * (bent + rate * change);
    first[j] = vec4f(moment, share * growth);
    moments[j] = vec4f(moment, 0.);
}

// Two sides of a triangle from a corner, and what turns heights into angles.
struct Shape { normal: vec3f, along: f32, across: f32, both: f32, least: f32 }

fn shape(p: vec3f, q: vec3f) -> Shape {
    let n = cross(p, q);
    let nn = dot(n, n);
    if nn <= NO_CORNER * dot(p, p) * dot(q, q) { return Shape(); }
    let least = inverseSqrt(nn);
    return Shape(n * least, length(p), length(q), dot(p, q), least);
}

fn way(i: u32) -> vec3f { return here[i].xyz; }

@compute @workgroup_size(64)
fn follow(@builtin(global_invocation_id) id: vec3u) {
    let j = id.x;
    if j >= arrayLength(&nodes) { return; }
    let node = nodes[j];
    let a = flight[node.vertex].xyz;
    let own = way(node.vertex);
    var more = vec3f(0.);
    for (var begins = node.spokes.x; begins < node.spokes.y; begins += BATCH) {
        var around: array<Spoke, BATCH>;
        for (var k = 0u; k < BATCH; k++) { around[k] = spokes[min(begins + k, node.spokes.y - 1u)]; }
        var e: array<vec3f, BATCH>;
        var p: array<vec3f, BATCH>;
        var q: array<vec3f, BATCH>;
        var before: array<f32, BATCH>;
        for (var k = 0u; k < BATCH; k++) {
            let s = around[k];
            e[k] = flight[s.along].xyz - a + (way(s.along) - own);
            p[k] = flight[s.left].xyz - a + (way(s.left) - own);
            q[k] = flight[s.right].xyz - a + (way(s.right) - own);
            before[k] = turns[s.fold].w;
        }
        for (var k = 0u; k < BATCH; k++) {
            if begins + k >= node.spokes.y { break; }
            let l = cross(e[k], p[k]);
            let r = cross(q[k], e[k]);
            let ee = dot(e[k], e[k]);
            if dot(l, l) <= NO_CORNER * ee * dot(p[k], p[k]) || dot(r, r) <= NO_CORNER * ee * dot(q[k], q[k]) { continue; }
            let turned = atan2(dot(e[k], cross(l, r)) * inverseSqrt(ee), dot(l, r)) - before[k];
            more += around[k].moment * (turned - TAU * round(turned / TAU));
        }
    }
    let start = first[j];
    moments[j] = vec4f(start.xyz + start.w * more, 0.);
}

@compute @workgroup_size(64)
fn push(@builtin(global_invocation_id) id: vec3u) {
    let i = id.x;
    if i >= u.counts.x { return; }
    // Passes add up small ways. Rounded positions would shake a stiff cloth more
    // with every pass.
    var next = vec3f(0.);
    let p = flight[i];
    if p.w > 0. {
        let begin = (now.flags & 1u) != 0u;
        let last = select(way(i), vec3f(0.), begin);
        var force = vec3f(0.);
        let end = starts[i + 1u];
        for (var begins = starts[i]; begins < end; begins += BATCH) {
            var around: array<Share, BATCH>;
            for (var k = 0u; k < BATCH; k++) { around[k] = shares[min(begins + k, end - 1u)]; }
            var bent: array<array<End, 2>, 3 * BATCH>;
            var b: array<vec3f, BATCH>;
            var d: array<vec3f, BATCH>;
            for (var k = 0u; k < BATCH; k++) {
                let c = around[k];
                b[k] = flight[c.ids[0]].xyz - p.xyz;
                d[k] = flight[c.ids[1]].xyz - p.xyz;
                if !begin {
                    b[k] += way(c.ids[0]) - last;
                    d[k] += way(c.ids[1]) - last;
                }
                for (var m = 0u; m < 3u; m++) { bent[3u * k + m] = ends[min(c.folds[m] & 0x7fffffffu, arrayLength(&ends) - 1u)]; }
            }
            var torque: array<vec3f, BATCH>;
            for (var k = 0u; k < BATCH; k++) {
                for (var m = 0u; m < 3u; m++) {
                    let fold = around[k].folds[m];
                    let e = bent[3u * k + m];
                    let t = dot(e[0].moment, moments[e[0].node].xyz) + dot(e[1].moment, moments[e[1].node].xyz);
                    torque[k][m] = select(select(t, -t, (fold >> 31u) == 1u), 0., fold == 0xffffffffu);
                }
            }
            for (var k = 0u; k < BATCH; k++) {
                if begins + k >= end { break; }
                let s = shape(b[k], d[k]);
                if s.least == 0. { continue; }
                force += s.normal * s.least * (length(d[k] - b[k]) * torque[k].z
                    - (s.along - s.both / s.along) * torque[k].x
                    - (s.across - s.both / s.across) * torque[k].y);
            }
        }
        next = now.step * p.w * force;
        if !begin {
            // Before the first pass there was no way yet, only that of the last substep.
            let before = select(other[i].xyz, vec3f(0.), (now.flags & 4u) != 0u);
            next += last + now.carry * (last - before);
        }
    }
    other[i] = vec4f(next, 0.);
    if (now.flags & 2u) != 0u { shift(i, p, now.part * next); }
}
