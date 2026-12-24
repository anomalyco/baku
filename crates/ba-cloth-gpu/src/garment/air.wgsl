// Air on cloth. With r the wind relative to a triangle, n its normal, A its area:
//   pressure  1/2 rho A drag |r.n| (r.n) n
//   friction  1/2 rho A skin_drag |r| (r - (r.n) n), both sides together
//   lift      1/2 rho A lift (r.n)/|r| (n |r|² - r (r.n)), square to r
// All three are K r with a matrix K that only takes energy out of the relative
// motion: the first two are symmetric and positive, lift is antisymmetric. K is
// frozen for the substep and the velocity solved for, so no wind is too strong
// for a light cloth and none is ever overtaken.
struct Octave {
    cell: vec3i, scale: f32,
    part: vec3f, speed: f32,
    turn: f32, turn_rate: f32,
}
struct Air {
    wind: vec4f,
    density: f32, damping: f32, seconds: f32, seed: u32,
    gust: f32, gust_part: f32, gust_cell: i32, gust_rate: f32,
    octaves: array<Octave, 4>,
}
struct Surface { ids: array<u32, 3>, drag: f32, skin_drag: f32, lift: f32, lee: u32 }
struct Panel { normal: vec4f, relative: vec4f, wind: vec4f } // w = pressure, friction, lift per corner
@group(1) @binding(0) var<uniform> air: Air;
@group(1) @binding(1) var<storage, read> surface: array<Surface>;
@group(1) @binding(2) var<storage, read> start: array<u32>;
@group(1) @binding(3) var<storage, read> list: array<u32>;
@group(1) @binding(4) var<storage, read_write> panels: array<Panel>;
@group(1) @binding(5) var<storage, read> shelter: array<array<vec4f, 2>>;

fn scramble(p: vec3u) -> vec3u {
    var h = p * 1664525u + 1013904223u;
    h.x += h.y * h.z; h.y += h.z * h.x; h.z += h.x * h.y;
    h ^= h >> vec3u(16u);
    h.x += h.y * h.z; h.y += h.z * h.x; h.z += h.x * h.y;
    return h;
}
fn spread(h: vec3u) -> vec3f { return vec3f(h) * (2. / 4294967296.) - 1.; }

// Smooth noise around 0 along the time axis, rms 1.
fn swell(cell: i32, f: f32, row: u32) -> f32 {
    let low = spread(scramble(vec3u(bitcast<u32>(cell), air.seed, row))).x;
    let high = spread(scramble(vec3u(bitcast<u32>(cell + 1), air.seed, row))).x;
    let s = f * f * f * (f * (f * 6. - 15.) + 10.);
    return mix(low * f, high * (f - 1.), s) / 0.140695;
}

// Fronts that travel with the mean wind: every point sees the same gusts, later.
fn gusts(p: vec3f, seconds: f32) -> f32 {
    let delay = dot(p, air.wind.xyz) / (air.wind.w * air.wind.w);
    let t = air.gust_part + (seconds - delay) * air.gust_rate;
    var sum = 0.;
    for (var k = 0u; k < 3u; k++) {
        let finer = f32(1u << k);
        // Each octave starts elsewhere, or all would be calm at the same time.
        let q = t * finer + 0.37 * f32(k);
        let whole = floor(q);
        sum += swell((air.gust_cell << k) + i32(whole), q - whole, k) / finer;
    }
    return sum / sqrt(1. + 1. / 4. + 1. / 16.);
}

// Curl of a random vector field, so the eddies neither pile up nor thin out the
// air. The random slopes at each cell corner turn, which keeps eddies changing
// while the wind carries them along. rms 1 in each direction.
fn eddies(p: vec3f, cell: vec3i, turn: f32, row: u32) -> vec3f {
    let base = floor(p);
    let f = p - base;
    let s = f * f * f * (f * (f * 6. - 15.) + 10.);
    let ds = 30. * f * f * (f - 1.) * (f - 1.);
    var sum = vec3f(0.);
    for (var k = 0u; k < 8u; k++) {
        let o = vec3u(k & 1u, (k >> 1u) & 1u, k >> 2u);
        let far = o == vec3u(1u);
        let d = f - vec3f(o);
        let w = select(1. - s, s, far);
        let dw = select(-ds, ds, far);
        let weight = w.x * w.y * w.z;
        let slope = vec3f(dw.x * w.y * w.z, w.x * dw.y * w.z, w.x * w.y * dw.z);
        var h = scramble(bitcast<vec3u>(cell + vec3i(base) + vec3i(o)) + vec3u(air.seed, row, 0u));
        // Whole turns only, so the angle can wrap.
        let angle = turn * f32(1u + (h.x >> 30u));
        let now = vec2f(cos(angle), sin(angle));
        var rows: array<vec3f, 3>;
        for (var c = 0u; c < 3u; c++) {
            h = scramble(h + c);
            let first = spread(h);
            h = scramble(h);
            rows[c] = now.x * first + now.y * spread(h);
        }
        let value = vec3f(dot(rows[0], d), dot(rows[1], d), dot(rows[2], d));
        let curl = vec3f(rows[2].y - rows[1].z, rows[0].z - rows[2].x, rows[1].x - rows[0].y);
        sum += weight * curl + cross(slope, value);
    }
    return sum / 0.704412;
}

fn wind_at(p: vec3f, seconds: f32) -> vec3f {
    let mean = air.wind.xyz;
    if air.wind.w == 0. { return mean; }
    var w = mean;
    if air.gust > 0. { w *= 1. + air.gust * gusts(p, seconds); }
    if air.octaves[0].speed > 0. {
        for (var k = 0u; k < 4u; k++) {
            let o = air.octaves[k];
            let q = (p - mean * seconds) * o.scale - o.part;
            w += o.speed * eddies(q, -o.cell, o.turn + o.turn_rate * seconds, k);
        }
    }
    return w;
}

@compute @workgroup_size(64)
fn press(@builtin(global_invocation_id) id: vec3u) {
    if id.x >= u.counts.y { return; }
    let s = surface[id.x];
    let a = x[s.ids[0]].xyz;
    let b = x[s.ids[1]].xyz;
    let c = x[s.ids[2]].xyz;
    let across = cross(b - a, c - a);
    let doubled = length(across);
    var normal = vec3f(0.);
    if doubled > 0. { normal = across / doubled; }
    let lee = mix(shelter[s.lee][0], shelter[s.lee][1], u.time.y);
    let wind = lee.xyz + (1. - lee.w) * wind_at((a + b + c) / 3., u.time.y * air.seconds);
    let own = (v[s.ids[0]].xyz + v[s.ids[1]].xyz + v[s.ids[2]].xyz) / 3.;
    let r = wind - own;
    let speed = length(r);
    let through = dot(r, normal);
    // A third of 1/2 rho A for each corner.
    let k = air.density * doubled / 12.;
    var lift = 0.;
    if speed > 0. {
        lift = through / speed;
        // Broadside the flow has long torn off. Lift would push a sheet that
        // falls flat sideways, the faster it slides the more.
        lift *= smoothstep(0., 0.3, sqrt(max(1. - lift * lift, 0.)));
    }
    panels[id.x] = Panel(
        vec4f(normal, k * s.drag * abs(through)),
        vec4f(r, k * s.skin_drag * speed),
        vec4f(wind, k * s.lift * lift),
    );
}

fn outer(a: vec3f, b: vec3f) -> mat3x3f { return mat3x3f(a * b.x, a * b.y, a * b.z); }

@compute @workgroup_size(64)
fn push(@builtin(global_invocation_id) id: vec3u) {
    let i = id.x;
    if i >= u.counts.x { return; }
    let p = x[i];
    if p.w == 0. { return; }
    var k = mat3x3f();
    var force = vec3f(0.);
    for (var e = start[i]; e < start[i + 1u]; e++) {
        let panel = panels[list[e]];
        let n = panel.normal.xyz;
        let r = panel.relative.xyz;
        let skin = panel.relative.w;
        let nn = outer(n, n);
        var own = (panel.normal.w - skin) * nn + panel.wind.w * (outer(n, r) - outer(r, n));
        own += mat3x3f(skin, 0., 0., 0., skin, 0., 0., 0., skin);
        k += own;
        force += own * panel.wind.xyz;
    }
    // Weight belongs to the balance: a falling sheet settles at the exact speed.
    let dt = u.gravity.w;
    let fall = dt * u.gravity.xyz;
    let one = 1. + dt * air.damping;
    let system = dt * p.w * k + mat3x3f(one, 0., 0., 0., one, 0., 0., 0., one);
    let goal = v[i].xyz + fall + dt * p.w * force;
    v[i] = vec4f(solve3(system, goal) - fall, 0.);
}

fn solve3(m: mat3x3f, r: vec3f) -> vec3f {
    let bc = cross(m[1], m[2]);
    let d = dot(m[0], bc);
    return vec3f(dot(r, bc), dot(m[0], cross(r, m[2])), dot(m[0], cross(m[1], r))) / d;
}
