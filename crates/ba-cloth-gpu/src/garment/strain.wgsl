// A triangle at rest, as `Flat` in coarse.rs.
struct Flat { ids: array<u32, 3>, area: f32, gradients: vec4f, turns: vec3f, give: vec4f }

struct Strain {
    value: vec3f, // warp, weft, shear
    warp: vec3f, // thread directions
    weft: vec3f,
    // Derivative of the shear by the stretched weft and warp thread.
    by_weft: vec3f,
    by_warp: vec3f,
    slope: f32,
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
    var slope = 1.;
    var shear = sine;
    if abs(sine) > 0.01 {
        shear = sign(sine) * sqrt(-log(room));
        slope = sine / (room * shear);
    }
    s.value = vec3f(lw - 1., lu - 1., shear);
    s.by_weft = slope * (s.warp - sine * s.weft) / lu;
    s.by_warp = slope * (s.weft - sine * s.warp) / lw;
    s.slope = slope;
    return s;
}

// Warp, weft and shear in a frame turned by `angle`. `half` is 0.5 for strain,
// whose shear counts twice, and 1 for stress.
fn turned(v: vec3f, angle: f32, half: f32) -> vec3f {
    let s = sin(2. * angle);
    let c = cos(2. * angle);
    let mean = 0.5 * (v.y + v.x);
    let apart = 0.5 * (v.y - v.x);
    let across = v.z * half;
    let d = apart * c - across * s;
    return vec3f(mean - d, mean + d, (apart * s + across * c) / half);
}

// Solves a symmetric positive (semi-)definite 3x3 system after symmetric
// equilibration D = diag(1 / sqrt(s_ii)) so the determinant stays O(1).
fn solve3(m: mat3x3f, r: vec3f) -> vec3f {
    let diag = vec3f(m[0][0], m[1][1], m[2][2]);
    let top = max(diag.x, max(diag.y, diag.z));
    if !(top > 1e-30) { return vec3f(0.); }
    let safe = max(diag, vec3f(max(1e-6 * top, 1e-30)));
    let inv = inverseSqrt(safe);
    let a01 = (m[1][0] * inv.x) * inv.y;
    let a02 = (m[2][0] * inv.x) * inv.z;
    let a12 = (m[2][1] * inv.y) * inv.z;
    let a = mat3x3f(
        vec3f(1., a01, a02),
        vec3f(a01, 1., a12),
        vec3f(a02, a12, 1.),
    );
    let b = r * inv;
    let bc = cross(a[1], a[2]);
    let d = dot(a[0], bc);
    if !(abs(d) >= 1e-12) { return vec3f(0.); }
    let y = vec3f(dot(b, bc), dot(a[0], cross(b, a[2])), dot(a[0], cross(a[1], b))) / d;
    return y * inv;
}

// Pull on the weft and the warp of a triangle, as vectors: a corner moves by it
// times its slopes along x and y.
struct Pull { weft: vec3f, warp: vec3f }

fn pull_of(push: vec3f, s: Strain) -> Pull {
    return Pull(push.y * s.weft + push.z * s.by_weft, push.x * s.warp + push.z * s.by_warp);
}

fn push_of(p: Pull, s: Strain) -> vec3f {
    let denom = dot(s.by_warp, s.by_warp) + dot(s.by_weft, s.by_weft);
    let shear = select(0., (dot(p.warp, s.by_warp) + dot(p.weft, s.by_weft)) / max(denom, 1e-20), denom > 1e-20);
    return vec3f(dot(p.warp, s.warp), dot(p.weft, s.weft), shear);
}
