
// Finite world-space receivers. The caller supplies one local flight segment.
struct SurfaceHit {
    time: f32,
    uv: vec2<f32>,
    normal: vec3<f32>,
}
@group(0) @binding(8) var<storage, read> contact_rows: array<vec4<f32>>;

fn contact_miss() -> SurfaceHit {
    return SurfaceHit(-1.0, vec2<f32>(0.0), vec3<f32>(0.0));
}

fn contact_chart_hit(origin: vec3<f32>, velocity: vec3<f32>, limit: f32,
                     info: vec4<f32>) -> SurfaceHit {
    let end = u32(info.y);
    let grid = info.zw;
    // Finite reciprocals for parallel slabs, including rays on a box face.
    let sign_v = select(vec3<f32>(-1.0), vec3<f32>(1.0), velocity >= vec3<f32>(0.0));
    let inv = sign_v / max(abs(velocity), vec3<f32>(1e-20));
    var best = contact_miss();
    var nearest = limit;
    var best_id = 0xffffffffu;
    var row = 1u;
    while (row < end) {
        let lo = contact_rows[row];
        let hi = contact_rows[row + 1u];
        let rel_lo = lo.xyz - origin;
        let rel_hi = hi.xyz - origin;
        // Conservative bounds only; the triangle test uses unpadded vertices.
        let pad = vec3<f32>(1e-6) + 5e-7 * max(abs(rel_lo), abs(rel_hi));
        let t0 = (rel_lo - pad) * inv;
        let t1 = (rel_hi + pad) * inv;
        let enter = min(t0, t1);
        let leave = max(t0, t1);
        if (max(max(enter.x, enter.y), max(enter.z, 0.0)) >
            min(min(leave.x, leave.y), min(leave.z, nearest))) {
            row = u32(lo.w); // skip the entire subtree
            continue;
        }

        let a = contact_rows[row + 2u];
        let b = contact_rows[row + 3u];
        let c = contact_rows[row + 4u];
        row += 5u;
        let n = vec3<f32>(a.w, b.w, c.w);
        let speed = -dot(n, velocity);
        if (speed <= 0.0) { continue; }
        let da = a.xyz - origin;
        let t = -dot(n, da) / speed;
        let id = u32(hi.w);
        if (t < 0.0 || t > nearest || (t == nearest && id >= best_id)) { continue; }

        // Symmetric edge functions: adjacent faces evaluate a shared edge
        // with opposite signs. Their ratios are the barycentric weights.
        let db = b.xyz - origin;
        let dc = c.xyz - origin;
        let wa = dot(velocity, cross(c.xyz - b.xyz, db + dc));
        let wb = dot(velocity, cross(a.xyz - c.xyz, dc + da));
        let wc = dot(velocity, cross(b.xyz - a.xyz, da + db));
        let area = wa + wb + wc;
        if (min(wa, min(wb, wc)) < 0.0 || area <= 0.0) { continue; }

        let cell_id = id >> 1u;
        let stride = u32(grid.x);
        let cell = vec2<f32>(f32(cell_id % stride), f32(cell_id / stride));
        let offset = select(vec2<f32>(wb + wc, wc), vec2<f32>(wb, wb + wc),
                            (id & 1u) != 0u) / area;
        let uv = ((cell + offset) / grid) * vec2<f32>(p.u.w, p.v.w);
        best = SurfaceHit(t, uv, normalize(n));
        nearest = t;
        best_id = id;
    }
    return best;
}

fn surface_hit(origin: vec3<f32>, velocity: vec3<f32>, limit: f32) -> SurfaceHit {
    let info = contact_rows[0];
    if (info.y > 0.0) {
        return contact_chart_hit(origin, velocity, limit, info);
    }

    let delta = origin - p.plane.xyz;
    let k = info.x;
    if (k == 0.0) {
        let vn = dot(velocity, p.normal.xyz);
        if (vn >= 0.0) { return contact_miss(); }
        let t = -dot(delta, p.normal.xyz) / vn;
        if (t < 0.0 || t > limit) { return contact_miss(); }
        let q = delta + t * velocity;
        let uv = vec2<f32>(dot(q, p.u.xyz), dot(q, p.v.xyz));
        if (any(uv < vec2<f32>(0.0)) || any(uv > vec2<f32>(p.u.w, p.v.w))) {
            return contact_miss();
        }
        return SurfaceHit(t, uv, p.normal.xyz);
    }

    let v0 = dot(delta, p.v.xyz);
    let dv = dot(velocity, p.v.xyz);
    let v1 = v0 + limit * dv;
    if (max(v0, v1) < 0.0 || min(v0, v1) > p.v.w) { return contact_miss(); }

    // In the U,N section the signed cylinder is k*(x*x+z*z)-2*z = 0.
    // Shift near the receiver to avoid subtracting large squared distances;
    // never form the potentially enormous radius of a nearly flat panel.
    let xz = vec2<f32>(dot(delta, p.u.xyz), dot(delta, p.normal.xyz));
    let d = vec2<f32>(dot(velocity, p.u.xyz), dot(velocity, p.normal.xyz));
    let dd = dot(d, d);
    if (dd == 0.0) { return contact_miss(); }
    let shift = clamp(-dot(xz, d) / dd, 0.0, limit);
    let q = xz + shift * d;
    let a = k * dd;
    let b = k * dot(q, d) - d.y;
    let c = k * dot(q, q) - 2.0 * q.y;
    let disc = b * b - a * c;
    if (disc <= 0.0) { return contact_miss(); }

    // Only the +sqrt root has negative normal speed, for either sign of k.
    // Rationalize that root when b is positive to avoid cancellation.
    let root = sqrt(disc);
    var dt: f32;
    if (b > 0.0) {
        dt = -c / (b + root);
    } else {
        if (a == 0.0) { return contact_miss(); }
        dt = (root - b) / a;
    }
    let t = shift + dt;
    if (t < 0.0 || t > limit) { return contact_miss(); }
    let v = v0 + t * dv;
    if (v < 0.0 || v > p.v.w) { return contact_miss(); }
    let section = q + dt * d;
    let sa = k * section.x;
    let ca = 1.0 - k * section.y;
    // Near the origin the chord's U projection equals the arc to f32
    // precision. Avoid amplifying small-angle atan2 errors on shallow bends.
    var u = section.x;
    if (ca <= 0.0 || abs(sa) > 0.0005) {
        u = atan2(sa, ca) / k;
    }
    if (u < 0.0 || u > p.u.w) { return contact_miss(); }
    let n = normalize(ca * p.normal.xyz - sa * p.u.xyz);
    if (dot(n, velocity) >= 0.0) { return contact_miss(); }
    return SurfaceHit(t, vec2<f32>(u, v), n);
}
