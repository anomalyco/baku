// Generic body-triangle attachments (anisotropic N/m springs) and
// cross-garment vertex/edge ties (colored XPBD distance constraints).

struct AttachVertex {
    vertex: u32,
    first: u32,
    count: u32,
    pad: u32,
}

struct Anchor {
    tri: vec3u,
    offset: f32,
    bary: vec3f,
    k_n: f32,
    k_t: f32,
    pad0: f32,
    pad1: f32,
    pad2: f32,
}

struct TieItem {
    a: u32,
    b0: u32,
    b1: u32,
    t: f32,
    rest: f32,
    compliance: f32, // 1 / stiffness (m/N), 0 for rigid
    pad0: f32,
    pad1: f32,
}

struct Params {
    first: u32,
    count: u32,
    mode: u32, // 0 = isotropic pre-pass, 1 = anisotropic remainder post-pass
    pad: u32,
}

@group(1) @binding(0) var<uniform> params: Params;
@group(1) @binding(1) var<storage, read> verts: array<AttachVertex>;
@group(1) @binding(2) var<storage, read> anchors: array<Anchor>;
@group(1) @binding(3) var<storage, read> body_start: array<vec4f>;
@group(1) @binding(4) var<storage, read> body_end: array<vec4f>;
@group(1) @binding(5) var<storage, read> ties: array<TieItem>;

fn body_at(i: u32, t: f32) -> vec3f {
    let a = body_start[i].xyz;
    return a + (body_end[i].xyz - a) * t;
}

fn anchor_frame(a: Anchor, t: f32) -> array<vec3f, 2> {
    let p0 = body_at(a.tri.x, t);
    let p1 = body_at(a.tri.y, t);
    let p2 = body_at(a.tri.z, t);
    let c = cross(p1 - p0, p2 - p0);
    let l = length(c);
    let n = select(vec3f(0., 0., 1.), c / l, l > 1e-20);
    let q = p0 * a.bary.x + p1 * a.bary.y + p2 * a.bary.z + n * a.offset;
    return array<vec3f, 2>(q, n);
}

@compute @workgroup_size(64)
fn solve_attach(@builtin(global_invocation_id) id: vec3u) {
    if id.x >= params.count { return; }
    let av = verts[id.x];
    let p = x[av.vertex];
    if p.w == 0. { return; }
    let dt = u.gravity.w;
    let wdt2 = p.w * dt * dt;
    let t = u.time.y;
    if params.mode == 0u {
        // Isotropic part via exact completion of the square before Tension/Membrane.
        var k_sum = 0.;
        var rhs = vec3f(0.);
        for (var k = av.first; k < av.first + av.count; k++) {
            let a = anchors[k];
            let k_iso = min(a.k_n, a.k_t);
            if k_iso <= 0. { continue; }
            let f = anchor_frame(a, t);
            k_sum += k_iso;
            rhs += k_iso * (f[0] - p.xyz);
        }
        if k_sum <= 0. { return; }
        let denom = 1. + wdt2 * k_sum;
        let step = (wdt2 * rhs) / denom;
        shift(av.vertex, vec4f(p.xyz, p.w / denom), step);
        return;
    }
    // Anisotropic remainder: exact 3x3 implicit solve for (I + w dt^2 K) dx = w dt^2 K (q - x).
    var m = mat3x3f(1., 0., 0., 0., 1., 0., 0., 0., 1.);
    var rhs = vec3f(0.);
    var live = false;
    for (var k = av.first; k < av.first + av.count; k++) {
        let a = anchors[k];
        let k_iso = min(a.k_n, a.k_t);
        let dk_n = a.k_n - k_iso;
        let dk_t = a.k_t - k_iso;
        if dk_n <= 0. && dk_t <= 0. { continue; }
        live = true;
        let f = anchor_frame(a, t);
        let q = f[0];
        let n = f[1];
        let d = q - p.xyz;
        let dn = dot(d, n);
        let diff = (dk_n - dk_t) * wdt2;
        let diag = dk_t * wdt2;
        m += mat3x3f(
            n * (n.x * diff) + vec3f(diag, 0., 0.),
            n * (n.y * diff) + vec3f(0., diag, 0.),
            n * (n.z * diff) + vec3f(0., 0., diag),
        );
        rhs += wdt2 * (dk_n * dn * n + dk_t * (d - dn * n));
    }
    if !live { return; }
    let r = mat3x3f(cross(m[1], m[2]), cross(m[2], m[0]), cross(m[0], m[1]));
    let det = dot(m[0], r[0]);
    if !(det > 1e-30) { return; }
    let step = (r * rhs) / det;
    shift(av.vertex, p, step);
}

@compute @workgroup_size(64)
fn solve_ties(@builtin(global_invocation_id) id: vec3u) {
    if id.x >= params.count { return; }
    let tie = ties[params.first + id.x];
    let pa = x[tie.a];
    let pb0 = x[tie.b0];
    let same_b = tie.b0 == tie.b1 || tie.t == 0.;
    let pb1 = select(x[tie.b1], pb0, same_b);
    let t = select(tie.t, 0., same_b);
    let s = 1. - t;
    let b = pb0.xyz * s + pb1.xyz * t;
    let d = b - pa.xyz;
    let len = length(d);
    if !(len > 1e-12) { return; }
    let c = len - tie.rest;
    if abs(c) <= 1e-12 { return; }
    let w_b = select(pb0.w * s * s + pb1.w * t * t, pb0.w, same_b);
    let w_sum = pa.w + w_b;
    if w_sum == 0. { return; }
    let inv_dt = u.time.z;
    let alpha = tie.compliance * inv_dt * inv_dt;
    let dl = c / (w_sum + alpha);
    let n = d / len;
    if pa.w > 0. { shift(tie.a, pa, (pa.w * dl) * n); }
    if same_b {
        if pb0.w > 0. { shift(tie.b0, pb0, (-pb0.w * dl) * n); }
    } else {
        if pb0.w > 0. { shift(tie.b0, pb0, (-pb0.w * s * dl) * n); }
        if pb1.w > 0. { shift(tie.b1, pb1, (-pb1.w * t * dl) * n); }
    }
}