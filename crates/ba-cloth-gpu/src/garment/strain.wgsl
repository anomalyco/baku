// A triangle at rest, as `Flat` in coarse.rs.
struct Flat { ids: array<u32, 3>, area: f32, gradients: vec4f, turns: vec3f, material: u32, give: vec4f }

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
    let uu = dot(u, u);
    let ww = dot(w, w);
    let inv_lu = inverseSqrt(max(uu, 1e-12));
    let inv_lw = inverseSqrt(max(ww, 1e-12));
    let lu = select(1e-6, uu * inv_lu, uu > 1e-12);
    let lw = select(1e-6, ww * inv_lw, ww > 1e-12);
    var s: Strain;
    s.weft = u * inv_lu;
    s.warp = w * inv_lw;
    let sine = clamp(dot(s.weft, s.warp), -0.9999, 0.9999);
    let room = 1. - sine * sine;
    var slope = 1.;
    var shear = sine;
    if abs(sine) > 0.01 {
        shear = sign(sine) * sqrt(-log(room));
        slope = sine / (room * shear);
    }
    s.value = vec3f(lw - 1., lu - 1., shear);
    s.by_weft = (slope * inv_lu) * (s.warp - sine * s.weft);
    s.by_warp = (slope * inv_lw) * (s.weft - sine * s.warp);
    s.slope = slope;
    return s;
}

// Warp, weft and shear in a frame turned by `angle`, given sin(2*angle) and
// cos(2*angle). `half` is 0.5 for strain, whose shear counts twice, and 1 for stress.
fn turned_sc(v: vec3f, s: f32, c: f32, half: f32, inv_half: f32) -> vec3f {
    let mean = 0.5 * (v.y + v.x);
    let apart = 0.5 * (v.y - v.x);
    let across = v.z * half;
    let d = apart * c - across * s;
    return vec3f(mean - d, mean + d, (apart * s + across * c) * inv_half);
}

fn turned(v: vec3f, angle: f32, half: f32) -> vec3f {
    if angle == 0. { return v; }
    let s = sin(2. * angle);
    let c = cos(2. * angle);
    return turned_sc(v, s, c, half, select(1., 2., half == 0.5));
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
    let c00 = 1. - a12 * a12;
    let c01 = a02 * a12 - a01;
    let c02 = a01 * a12 - a02;
    let d = c00 + a01 * c01 + a02 * c02;
    if !(abs(d) >= 1e-12) { return vec3f(0.); }
    let c11 = 1. - a02 * a02;
    let c12 = a01 * a02 - a12;
    let c22 = 1. - a01 * a01;
    let b = r * inv;
    let inv_d = 1. / d;
    let y = vec3f(
        c00 * b.x + c01 * b.y + c02 * b.z,
        c01 * b.x + c11 * b.y + c12 * b.z,
        c02 * b.x + c12 * b.y + c22 * b.z,
    ) * inv_d;
    return y * inv;
}

// Inverse of a symmetric positive (semi-)definite 3x3 matrix, returned as
// (diagonal, off-diagonal (01, 02, 12)) using the same equilibration as solve3.
fn inv3_sym(m: mat3x3f) -> array<vec3f, 2> {
    let diag = vec3f(m[0][0], m[1][1], m[2][2]);
    let top = max(diag.x, max(diag.y, diag.z));
    if !(top > 1e-30) { return array<vec3f, 2>(vec3f(0.), vec3f(0.)); }
    let safe = max(diag, vec3f(max(1e-6 * top, 1e-30)));
    let inv = inverseSqrt(safe);
    let a01 = (m[1][0] * inv.x) * inv.y;
    let a02 = (m[2][0] * inv.x) * inv.z;
    let a12 = (m[2][1] * inv.y) * inv.z;
    let c00 = 1. - a12 * a12;
    let c01 = a02 * a12 - a01;
    let c02 = a01 * a12 - a02;
    let d = c00 + a01 * c01 + a02 * c02;
    if !(abs(d) >= 1e-12) { return array<vec3f, 2>(vec3f(0.), vec3f(0.)); }
    let c11 = 1. - a02 * a02;
    let c12 = a01 * a02 - a12;
    let c22 = 1. - a01 * a01;
    let inv_d = 1. / d;
    let s = inv * inv_d;
    return array<vec3f, 2>(
        vec3f(c00 * inv.x * s.x, c11 * inv.y * s.y, c22 * inv.z * s.z),
        vec3f(c01 * inv.x * s.y, c02 * inv.x * s.z, c12 * inv.y * s.z),
    );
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
