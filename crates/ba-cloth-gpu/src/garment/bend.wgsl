// Bending in two kernels per pass: `turn` measures every fold, `bend` gathers
// the torques of its folds at every vertex.
struct Pass { carry: f32, step: f32, room: f32, flags: u32 }
struct Fold {
    ids: vec4u,
    shares: vec4f,
    bound: f32,
    rigidity: f32,
    hardening: f32,
    damping: f32,
    crease: f32,
    rate: f32,
    links: vec2u, // first, count
}
struct Turn {
    // Derivative of the angle by the two opposite corners, and where along the
    // edge their feet are. The two ends of the edge balance them.
    c: vec4f,
    d: vec4f,
    start: vec4f, // now's first three in free flight, growth of the third
    now: vec4f, // angle past rest, damped change, torque from hardening, root of the damping
}
struct Link { fold: u32, torque: f32 }
@group(1) @binding(0) var<uniform> now: Pass;
@group(1) @binding(1) var<storage, read_write> states: array<vec4f>; // angle at rest and last, 1 once known
@group(1) @binding(2) var<storage, read_write> moves: array<array<vec4f, 2>>; // after this pass and the one before
@group(1) @binding(3) var<storage, read_write> turns: array<Turn>;
@group(1) @binding(4) var<storage, read> folds: array<Fold>;
@group(1) @binding(5) var<storage, read> links: array<Link>;
@group(1) @binding(6) var<storage, read> roles: array<u32>;
@group(1) @binding(7) var<storage, read> starts: array<u32>;

const TAU: f32 = 6.28318530718;

struct Corners { e: vec3f, p: vec3f, q: vec3f, l: vec3f, r: vec3f }

fn corners(a: vec3f, b: vec3f, c: vec3f, d: vec3f) -> Corners {
    let e = b - a;
    let p = c - a;
    let q = d - a;
    return Corners(e, p, q, cross(e, p), cross(q, e));
}

// A triangle without area faces no side, so there is no angle to it.
fn faces(k: Corners) -> bool { return min(dot(k.e, k.e), min(dot(k.l, k.l), dot(k.r, k.r))) > 0.; }

// Same sign as `fold_angle`: positive bends away from the front.
fn angle(k: Corners) -> f32 {
    return atan2(dot(normalize(k.e), cross(k.l, k.r)), dot(k.l, k.r));
}

// A fold that is pushed past half a turn keeps counting, so it opens the way it
// closed instead of snapping through.
fn near(a: f32, last: f32) -> f32 { return a + TAU * round((last - a) / TAU); }

// The angle of free flight and its derivative. All passes of the substep use
// these: a fold that turns while they run would feed back into them.
fn measure(j: u32) -> Turn {
    let f = folds[j];
    var state = states[j];
    let before = corners(origin[f.ids.x].xyz, origin[f.ids.y].xyz, origin[f.ids.z].xyz, origin[f.ids.w].xyz);
    let dt = u.gravity.w;
    if faces(before) {
        let a = angle(before);
        state.y = select(a, near(a, state.y), state.z == 1.);
        state.z = 1.;
        let past = state.y - state.x;
        if abs(past) > f.crease {
            state.x += sign(past) * (abs(past) - f.crease) * (1. - exp(-f.rate * dt));
        }
        states[j] = state;
    }
    let a = x[f.ids.x];
    let b = x[f.ids.y];
    let c = x[f.ids.z];
    let d = x[f.ids.w];
    let k = corners(a.xyz, b.xyz, c.xyz, d.xyz);
    if !faces(k) { return Turn(); }
    var turned = angle(k);
    if state.z == 1. { turned = near(turned, state.y); }
    let past = turned - state.x;
    let change = select(0., turned - state.y, state.z == 1.);

    let ee = dot(k.e, k.e);
    let gc = -k.l * (sqrt(ee) / dot(k.l, k.l));
    let gd = -k.r * (sqrt(ee) / dot(k.r, k.r));
    let s = dot(k.p, k.e) / ee;
    let t = dot(k.q, k.e) / ee;
    let ga = (1. - s) * gc + (1. - t) * gd;
    let gb = s * gc + t * gd;
    let squares = vec4f(dot(ga, ga), dot(gb, gb), dot(gc, gc), dot(gd, gd));
    let mobility = dot(vec4f(a.w, b.w, c.w, d.w) * f.shares, squares);
    let harder = f.hardening * past * past;
    let rate = f.damping / dt;
    // Folds of triangles that lost most of their height would act faster than
    // the passes can follow. They get what is stable.
    let speed = f.bound * (1. + 3. * harder + rate) * mobility;
    let scale = sqrt(min(1., now.room / max(speed, 1e-30)));
    let start = scale * vec3f(past, sqrt(rate) * change, f.rigidity * harder * past);
    return Turn(
        vec4f(scale * gc, s),
        vec4f(scale * gd, t),
        vec4f(start, 3. * f.rigidity * harder),
        vec4f(start, sqrt(rate)),
    );
}

fn moved(i: u32) -> vec3f { return moves[i][now.flags & 1u].xyz; }

@compute @workgroup_size(64)
fn turn(@builtin(global_invocation_id) id: vec3u) {
    let j = id.x;
    if j >= arrayLength(&folds) { return; }
    if (now.flags & 2u) != 0u {
        turns[j] = measure(j);
        return;
    }
    let ids = folds[j].ids;
    let t = turns[j];
    let a = moved(ids.x);
    let e = moved(ids.y) - a;
    let by = dot(t.c.xyz, moved(ids.z) - a - t.c.w * e) + dot(t.d.xyz, moved(ids.w) - a - t.d.w * e);
    turns[j].now = vec4f(t.start.xyz + by * vec3f(1., t.now.w, t.start.w), t.now.w);
}

@compute @workgroup_size(64)
fn bend(@builtin(global_invocation_id) id: vec3u) {
    let i = id.x;
    if i >= u.counts.x { return; }
    let first = (now.flags & 2u) != 0u;
    // Passes add up small moves. Rounded positions would shake a stiff cloth
    // more with every pass.
    var next = vec3f(0.);
    let p = x[i];
    if p.w > 0. {
        var force = vec3f(0.);
        for (var k = starts[i]; k < starts[i + 1u]; k++) {
            let role = roles[k];
            let own = turns[role >> 2u];
            let row = folds[role >> 2u].links;
            var torque = own.now.z;
            for (var n = row.x; n < row.x + row.y; n++) {
                let link = links[n];
                let turn = turns[link.fold].now;
                torque += link.torque * (turn.x + own.now.w * turn.y);
            }
            var slope: vec3f;
            switch role & 3u {
                case 0u: { slope = (own.c.w - 1.) * own.c.xyz + (own.d.w - 1.) * own.d.xyz; }
                case 1u: { slope = -own.c.w * own.c.xyz - own.d.w * own.d.xyz; }
                case 2u: { slope = own.c.xyz; }
                default: { slope = own.d.xyz; }
            }
            force -= torque * slope;
        }
        next = now.step * p.w * force;
        if !first {
            let here = moved(i);
            next += here;
            if now.carry != 0. { next += now.carry * (here - moves[i][1u - (now.flags & 1u)].xyz); }
        }
    }
    if first { moves[i][0] = vec4f(0.); }
    moves[i][1u - (now.flags & 1u)] = vec4f(next, 0.);
    if (now.flags & 4u) != 0u {
        let q = p.xyz + next;
        x[i] = vec4f(q, p.w);
        repair[i] += vec4f((q - p.xyz) - next, 0.);
    }
}
