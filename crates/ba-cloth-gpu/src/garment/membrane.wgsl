// Threads of the cloth: warp and weft hardly stretch, never squash, and shear
// until they jam. One triangle at a time, all three strains together.
struct Triangle { ids: array<u32, 3>, material: u32, gradients: vec4f }
struct Fabric { compliance: vec4f, limits: vec4f }
struct Slice { start: u32, count: u32, first: u32 }
@group(1) @binding(0) var<uniform> slice: Slice;
@group(1) @binding(1) var<storage, read> triangles: array<Triangle>;
@group(1) @binding(2) var<storage, read> fabrics: array<Fabric>;
@group(1) @binding(3) var<storage, read_write> pushes: array<vec4f>; // total of this substep

struct Strain {
    value: vec3f, // warp, weft, shear
    warp: vec3f, // thread directions
    weft: vec3f,
    // Derivative of the shear by the stretched weft and warp thread.
    by_weft: vec3f,
    by_warp: vec3f,
}

// Threads are measured by length, so squashed cloth pushes back as hard as
// stretched cloth. The shear energy -G/2 ln(1 - sin²) is the usual one for small
// angles and grows without bound before the triangle loses its area.
fn strain(a: vec3f, b: vec3f, c: vec3f, g: vec4f) -> Strain {
    let e = b - a;
    let f = c - a;
    let u = e * g.x + f * g.z;
    let w = e * g.y + f * g.w;
    let lu = max(length(u), 1e-6);
    let lw = max(length(w), 1e-6);
    var s: Strain;
    s.weft = u / lu;
    s.warp = w / lw;
    let sine = clamp(dot(s.weft, s.warp), -0.9999, 0.9999);
    let room = 1. - sine * sine;
    let size = sqrt(max(-log(room), 0.));
    var slope = 1.;
    var shear = sine;
    if abs(sine) > 0.01 {
        shear = sign(sine) * size;
        slope = sine / (room * shear);
    }
    s.value = vec3f(lw - 1., lu - 1., shear);
    s.by_weft = slope * (s.warp - sine * s.weft) / lu;
    s.by_warp = slope * (s.weft - sine * s.warp) / lw;
    return s;
}

@compute @workgroup_size(64)
fn solve(@builtin(global_invocation_id) id: vec3u) {
    if id.x >= slice.count { return; }
    let t = triangles[slice.start + id.x];
    let fabric = fabrics[t.material];
    let g = t.gradients;
    let a = x[t.ids[0]];
    let b = x[t.ids[1]];
    let c = x[t.ids[2]];
    let mass = vec3f(a.w, b.w, c.w);
    if all(mass == vec3f(0.)) { return; }
    let s = strain(a.xyz, b.xyz, c.xyz, g);
    let before = strain(origin[t.ids[0]].xyz, origin[t.ids[1]].xyz, origin[t.ids[2]].xyz, g);

    let gx = vec3f(-g.x - g.z, g.x, g.z);
    let gy = vec3f(-g.y - g.w, g.y, g.w);
    let shear = mat3x3f(
        gx.x * s.by_weft + gy.x * s.by_warp,
        gx.y * s.by_weft + gy.y * s.by_warp,
        gx.z * s.by_weft + gy.z * s.by_warp,
    );
    // Inverse mass as the three strains feel it.
    let ww = dot(mass, gy * gy);
    let ff = dot(mass, gx * gx);
    let wf = dot(mass, gx * gy) * dot(s.warp, s.weft);
    let ws = dot(mass * gy, s.warp * shear);
    let fs = dot(mass * gx, s.weft * shear);
    let ss = dot(mass, vec3f(dot(shear[0], shear[0]), dot(shear[1], shear[1]), dot(shear[2], shear[2])));
    let area = 0.5 / abs(g.x * g.w - g.y * g.z);
    let dt = u.gravity.w;
    let soft = fabric.compliance / (area * dt * dt);
    let lag = fabric.limits.z / dt;
    let k = 1. + lag;
    var system = mat3x3f(
        k * ww + soft.x, k * wf + soft.z, k * ws,
        k * wf + soft.z, k * ff + soft.y, k * fs,
        k * ws, k * fs, k * ss + soft.w,
    );
    var total = vec3f(0.);
    if slice.first == 0u { total = pushes[slice.start + id.x].xyz; }
    let carried = vec3f(dot(soft.xz, total.xy), dot(soft.zy, total.xy), soft.w * total.z);
    var goal = lag * before.value - k * s.value - carried;
    var push = solve3(system, goal);
    // Threads that would pass their limit stop there, whatever force it takes.
    let after = s.value.xy + vec2f(dot(vec3f(ww, wf, ws), push), dot(vec3f(wf, ff, fs), push));
    let taut = after > fabric.limits.xy;
    if any(taut) {
        system = transpose(system);
        if taut.x { system[0] = vec3f(ww, wf, ws); goal.x = fabric.limits.x - s.value.x; }
        if taut.y { system[1] = vec3f(wf, ff, fs); goal.y = fabric.limits.y - s.value.y; }
        push = solve3(transpose(system), goal);
    }
    pushes[slice.start + id.x] = vec4f(total + push, 0.);
    let along_warp = push.x * s.warp;
    let along_weft = push.y * s.weft;
    let move_a = gy.x * along_warp + gx.x * along_weft + push.z * shear[0];
    let move_b = gy.y * along_warp + gx.y * along_weft + push.z * shear[1];
    let move_c = gy.z * along_warp + gx.z * along_weft + push.z * shear[2];
    x[t.ids[0]] = vec4f(a.xyz + a.w * move_a, a.w);
    x[t.ids[1]] = vec4f(b.xyz + b.w * move_b, b.w);
    x[t.ids[2]] = vec4f(c.xyz + c.w * move_c, c.w);
}

fn solve3(m: mat3x3f, r: vec3f) -> vec3f {
    let bc = cross(m[1], m[2]);
    let d = dot(m[0], bc);
    return vec3f(dot(r, bc), dot(m[0], cross(r, m[2])), dot(m[0], cross(m[1], r))) / d;
}