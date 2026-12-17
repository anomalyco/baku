// Primitive-pair contacts for sphere (0), box (1), capsule (2).
// Capsules have their segment along local +Z/-Z. Normal always points from B to A.

fn prim_otherIndices(i: u32) -> vec2u {
    if (i == 0u) { return vec2u(1u, 2u); }
    if (i == 1u) { return vec2u(0u, 2u); }
    return vec2u(0u, 1u);
}

fn prim_componentSign(v: f32) -> f32 {
    if (abs(v) <= 1e-7) { return 1.0; }
    return select(-1.0, 1.0, v > 0.0);
}

fn prim_canonicalAxisSign(a: vec3f) -> f32 {
    if (abs(a.x) > 1e-7) { return select(-1.0, 1.0, a.x > 0.0); }
    if (abs(a.y) > 1e-7) { return select(-1.0, 1.0, a.y > 0.0); }
    return select(-1.0, 1.0, a.z >= 0.0);
}

fn prim_perp(v: vec3f) -> vec3f {
    let l = length(v);
    if (l <= 1e-7) { return vec3f(0.0, 1.0, 0.0); }
    let a = v / l;
    let refv = select(vec3f(1.0, 0.0, 0.0), vec3f(0.0, 1.0, 0.0), abs(a.x) > 0.9);
    var p = cross(a, refv);
    let pl = length(p);
    if (pl <= 1e-7) {
        p = cross(a, vec3f(0.0, 0.0, 1.0));
        let pl2 = length(p);
        if (pl2 <= 1e-7) { return vec3f(0.0, 1.0, 0.0); }
        return p / pl2;
    }
    return p / pl;
}

struct prim_Poly {
    v: array<vec3f, 16>,
    n: u32,
}

fn prim_clipHalf(poly: prim_Poly, axis: vec3f, origin: vec3f, limit: f32) -> prim_Poly {
    // FXC cannot dynamically index an array member of an output struct.
    var points: array<vec3f, 16>;
    var len = 0u;
    let count = poly.n;
    if (count == 0u) { return prim_Poly(points,len); }
    for (var i = 0u; i < count; i = i + 1u) {
        let p = poly.v[i];
        let q = poly.v[(i + 1u) % count];
        let dp = dot(p - origin, axis) - limit;
        let dq = dot(q - origin, axis) - limit;
        if (dp <= 0.0) {
            points[len] = p;
            len++;
            if (dq > 0.0) {
                let t = dp / (dp - dq);
                points[len] = p + (q - p) * t;
                len++;
            }
        } else if (dq <= 0.0) {
            let t = dp / (dp - dq);
            points[len] = p + (q - p) * t;
            len++;
        }
    }
    return prim_Poly(points,len);
}

struct prim_SegClosest {
    a: vec3f,
    b: vec3f,
}

fn prim_closestSegSeg(p0: vec3f, p1: vec3f, q0: vec3f, q1: vec3f) -> prim_SegClosest {
    var res: prim_SegClosest;
    let d1 = p1 - p0;
    let d2 = q1 - q0;
    let r = p0 - q0;
    let a = dot(d1, d1);
    let e = dot(d2, d2);
    let eps = 1e-10;
    if (a <= eps && e <= eps) {
        res.a = p0;
        res.b = q0;
        return res;
    }
    if (a <= eps) {
        let t = clamp(dot(d2, r) / e, 0.0, 1.0);
        res.a = p0;
        res.b = q0 + d2 * t;
        return res;
    }
    let c = dot(d1, r);
    if (e <= eps) {
        let s = clamp(-c / a, 0.0, 1.0);
        res.a = p0 + d1 * s;
        res.b = q0;
        return res;
    }
    let b = dot(d1, d2);
    let f = dot(d2, r);
    let denom = a * e - b * b;
    var s = 0.0;
    if (denom > eps) {
        s = clamp((b * f - c * e) / denom, 0.0, 1.0);
    }
    var t = (b * s + f) / e;
    if (t < 0.0) {
        t = 0.0;
        s = clamp(-c / a, 0.0, 1.0);
    } else if (t > 1.0) {
        t = 1.0;
        s = clamp((b - c) / a, 0.0, 1.0);
    }
    res.a = p0 + d1 * s;
    res.b = q0 + d2 * t;
    return res;
}

fn prim_overlapMid(ac: f32, ah: f32, bc: f32, bh: f32) -> f32 {
    let lo = max(-ah, bc - bh);
    let hi = min(ah, bc + bh);
    if (lo > hi) { return clamp(bc, -ah, ah); }
    return (lo + hi) * 0.5;
}

fn prim_sphereSphere(a: State, ia: Info, b: State, ib: Info) -> Contact {
    let ra = ia.dim.x;
    let rb = ib.dim.x;
    let delta = a.p.xyz - b.p.xyz;
    let dist = length(delta);
    var n = vec3f(0.0, 1.0, 0.0);
    if (dist > 1e-7) { n = delta / dist; }
    let depth = ra + rb - dist;
    if (depth <= 0.0) { return miss(); }
    let pa = a.p.xyz - n * ra;
    let pb = b.p.xyz + n * rb;
    return Contact(n, depth, (pa + pb) * 0.5);
}

// Returns normal from box to sphere.
fn prim_sphereBox(s: State, si: Info, b: State, bi: Info) -> Contact {
    let rs = si.dim.x;
    let sc = s.p.xyz;
    let bc = b.p.xyz;
    let h = bi.dim.xyz;
    let rl = inverseRotate(b.q, sc - bc);
    let ql = clamp(rl, -h, h);
    let diff = rl - ql;
    let d2 = dot(diff, diff);
    var nLocal = vec3f(0.0, 0.0, 0.0);
    var depth = 0.0;
    var boxPointLocal = vec3f(0.0, 0.0, 0.0);
    if (d2 > 1e-18) {
        let dist = sqrt(d2);
        nLocal = diff / dist;
        depth = rs - dist;
        boxPointLocal = ql;
    } else {
        let mx = h.x - abs(rl.x);
        let my = h.y - abs(rl.y);
        let mz = h.z - abs(rl.z);
        var margin = mx;
        var axis = 0u;
        if (my < margin) { margin = my; axis = 1u; }
        if (mz < margin) { margin = mz; axis = 2u; }
        var nSign = 1.0;
        if (axis == 0u) {
            nSign = prim_componentSign(rl.x);
            nLocal = vec3f(nSign, 0.0, 0.0);
        } else if (axis == 1u) {
            nSign = prim_componentSign(rl.y);
            nLocal = vec3f(0.0, nSign, 0.0);
        } else {
            nSign = prim_componentSign(rl.z);
            nLocal = vec3f(0.0, 0.0, nSign);
        }
        depth = rs + margin;
        boxPointLocal = rl + nLocal * margin;
    }
    if (depth <= 0.0) { return miss(); }
    let nWorld = rotate(b.q, nLocal);
    let boxWorld = bc + rotate(b.q, boxPointLocal);
    return Contact(nWorld, depth, boxWorld - nWorld * (depth * 0.5));
}

// Returns normal from capsule to sphere.
fn prim_sphereCapsule(s: State, si: Info, cap: State, ci: Info) -> Contact {
    let rs = si.dim.x;
    let rc = ci.dim.x;
    let hs = ci.dim.z;
    let sc = s.p.xyz;
    let cc = cap.p.xyz;
    let capAxis = rotate(cap.q, vec3f(0.0, 0.0, 1.0));
    let e0 = cc - capAxis * hs;
    let e1 = cc + capAxis * hs;
    let d = e1 - e0;
    let a = dot(d, d);
    var t = 0.0;
    if (a > 1e-12) { t = clamp(dot(sc - e0, d) / a, 0.0, 1.0); }
    let q = e0 + d * t;
    let diff = sc - q;
    let dist = length(diff);
    var n = vec3f(0.0, 1.0, 0.0);
    if (dist > 1e-7) {
        n = diff / dist;
    } else {
        n = prim_perp(capAxis);
        n = n * prim_canonicalAxisSign(n);
    }
    let depth = rs + rc - dist;
    if (depth <= 0.0) { return miss(); }
    let pa = sc - n * rs;
    let pb = q + n * rc;
    return Contact(n, depth, (pa + pb) * 0.5);
}

struct prim_SegBox {
    segPoint: vec3f,
    boxPoint: vec3f,
    dist2: f32,
}

// Analytic closest points between a segment and an AABB centered at the origin.
fn prim_closestSegBox(p0: vec3f, p1: vec3f, h: vec3f) -> prim_SegBox {
    let d = p1 - p0;
    var ts: array<f32, 8>;
    var n = 0u;
    ts[n] = 0.0;
    n = n + 1u;
    ts[n] = 1.0;
    n = n + 1u;
    for (var i = 0u; i < 3u; i = i + 1u) {
        let di = d[i];
        if (abs(di) > 1e-10) {
            let hi = h[i];
            let p0i = p0[i];
            let t1 = (hi - p0i) / di;
            let t2 = (-hi - p0i) / di;
            if (t1 > 0.0 && t1 < 1.0) {
                ts[n] = t1;
                n = n + 1u;
            }
            if (t2 > 0.0 && t2 < 1.0) {
                ts[n] = t2;
                n = n + 1u;
            }
        }
    }
    // insertion sort
    for (var i = 1u; i < n; i = i + 1u) {
        let key = ts[i];
        var j = i;
        while (j > 0u && ts[j - 1u] > key) {
            ts[j] = ts[j - 1u];
            j = j - 1u;
        }
        ts[j] = key;
    }
    var bestT = 0.0;
    var bestD2 = 1e30;
    // check breakpoints themselves
    for (var k = 0u; k < n; k = k + 1u) {
        let t = ts[k];
        let p = p0 + d * t;
        let q = clamp(p, -h, h);
        let diff = p - q;
        let d2 = dot(diff, diff);
        if (d2 < bestD2) {
            bestD2 = d2;
            bestT = t;
        }
    }
    // check analytic stationary point on every piece
    if (n >= 2u) {
        for (var k = 0u; k < n - 1u; k = k + 1u) {
            let ta = ts[k];
            let tb = ts[k + 1u];
            if (tb - ta <= 1e-12) { continue; }
            let mid = (ta + tb) * 0.5;
            var A = 0.0;
            var B = 0.0;
            for (var i = 0u; i < 3u; i = i + 1u) {
                let pi = p0[i] + d[i] * mid;
                let hi = h[i];
                if (pi > hi) {
                    let ai = d[i];
                    let bi = p0[i] - hi;
                    A = A + ai * ai;
                    B = B + ai * bi;
                } else if (pi < -hi) {
                    let ai = d[i];
                    let bi = p0[i] + hi;
                    A = A + ai * ai;
                    B = B + ai * bi;
                }
            }
            var t = mid;
            if (A > 1e-12) { t = clamp(-B / A, ta, tb); }
            let p = p0 + d * t;
            let q = clamp(p, -h, h);
            let diff = p - q;
            let d2 = dot(diff, diff);
            if (d2 < bestD2) {
                bestD2 = d2;
                bestT = t;
            }
        }
    }
    var out: prim_SegBox;
    out.segPoint = p0 + d * bestT;
    out.boxPoint = clamp(out.segPoint, -h, h);
    out.dist2 = bestD2;
    return out;
}

fn prim_segmentInsideMid(p0: vec3f, p1: vec3f, h: vec3f) -> vec3f {
    let d = p1 - p0;
    var tmin = 0.0;
    var tmax = 1.0;
    for (var i = 0u; i < 3u; i = i + 1u) {
        let di = d[i];
        let hi = h[i];
        let p0i = p0[i];
        if (abs(di) > 1e-10) {
            let t1 = (-hi - p0i) / di;
            let t2 = (hi - p0i) / di;
            tmin = max(tmin, min(t1, t2));
            tmax = min(tmax, max(t1, t2));
        }
    }
    if (tmin > tmax) { return (p0 + p1) * 0.5; }
    return p0 + d * ((tmin + tmax) * 0.5);
}

// Returns normal from capsule to box.
fn prim_boxCapsule(box: State, bi: Info, cap: State, ci: Info) -> Contact {
    let bc = box.p.xyz;
    let h = bi.dim.xyz;
    let r = ci.dim.x;
    let hs = ci.dim.z;
    let ca = cap.p.xyz;
    let axis = rotate(cap.q, vec3f(0.0, 0.0, 1.0));
    let w0 = ca - axis * hs;
    let w1 = ca + axis * hs;
    let p0 = inverseRotate(box.q, w0 - bc);
    let p1 = inverseRotate(box.q, w1 - bc);
    let sb = prim_closestSegBox(p0, p1, h);
    if (sb.dist2 > 1e-18) {
        let dist = sqrt(sb.dist2);
        let outLocal = (sb.segPoint - sb.boxPoint) / dist;
        let depth = r - dist;
        if (depth <= 0.0) { return miss(); }
        let nLocal = -outLocal;
        let capWitness = sb.segPoint - outLocal * r;
        let pointLocal = (sb.boxPoint + capWitness) * 0.5;
        return Contact(rotate(box.q, nLocal), depth, bc + rotate(box.q, pointLocal));
    }
    // Centerline touches or enters the box: choose the minimum-translation exit face.
    var bestD = 1e30;
    var outIdx = 0u;
    var outSign = 1.0;
    for (var i = 0u; i < 3u; i = i + 1u) {
        let lo = min(p0[i], p1[i]);
        let hi = max(p0[i], p1[i]);
        let dp = h[i] - lo + r;
        if (dp < bestD) {
            bestD = dp;
            outIdx = i;
            outSign = 1.0;
        }
        let dm = h[i] + hi + r;
        if (dm < bestD) {
            bestD = dm;
            outIdx = i;
            outSign = -1.0;
        }
    }
    var outLocal = vec3f(0.0, 0.0, 0.0);
    if (outIdx == 0u) {
        outLocal = vec3f(outSign, 0.0, 0.0);
    } else if (outIdx == 1u) {
        outLocal = vec3f(0.0, outSign, 0.0);
    } else {
        outLocal = vec3f(0.0, 0.0, outSign);
    }
    let mid = prim_segmentInsideMid(p0, p1, h);
    // A crossing centreline can have a shorter escape along a box
    // edge cross-axis, e.g. a diagonal capsule grazing a corner.
    for (var k=0u;k<3u;k++) {
        let edge = select(vec3f(0),vec3f(1),vec3u(0,1,2)==vec3u(k));
        let raw = cross(p1-p0,edge);
        if dot(raw,raw)<1e-12 { continue; }
        let n = normalize(raw);
        let offset = dot(n,mid);
        let depth = dot(abs(n),h)+r-abs(offset);
        if depth<bestD {
            bestD=depth;
            outLocal=select(n,-n,offset<0.0);
            outIdx=3u;
        }
    }
    let nLocal = -outLocal;
    if outIdx==3u {
        return Contact(rotate(box.q,nLocal),bestD,bc+rotate(box.q,mid+outLocal*(bestD*0.5-r)));
    }
    var faceLocal = clamp(mid, -h, h);
    if (outIdx == 0u) { faceLocal.x = outSign * h.x; }
    else if (outIdx == 1u) { faceLocal.y = outSign * h.y; }
    else { faceLocal.z = outSign * h.z; }
    return Contact(rotate(box.q, nLocal), bestD, bc + rotate(box.q, faceLocal));
}

fn prim_capsuleCapsule(a: State, ia: Info, b: State, ib: Info) -> Contact {
    let ra = ia.dim.x;
    let rb = ib.dim.x;
    let ha = ia.dim.z;
    let hb = ib.dim.z;
    let ca = a.p.xyz;
    let cb = b.p.xyz;
    let axA = rotate(a.q, vec3f(0.0, 0.0, 1.0));
    let axB = rotate(b.q, vec3f(0.0, 0.0, 1.0));
    let p0 = ca - axA * ha;
    let p1 = ca + axA * ha;
    let q0 = cb - axB * hb;
    let q1 = cb + axB * hb;
    let sc = prim_closestSegSeg(p0, p1, q0, q1);
    let diff = sc.a - sc.b;
    let dist = length(diff);
    var n = vec3f(0.0, 1.0, 0.0);
    if (dist > 1e-7) {
        n = diff / dist;
    } else {
        let d1 = p1 - p0;
        let d2 = q1 - q0;
        let cr = cross(d1, d2);
        let cl = length(cr);
        if (cl > 1e-7) {
            let c = cr / cl;
            n = c * prim_canonicalAxisSign(c);
        } else {
            var axis = d1;
            if (dot(axis, axis) <= 1e-12) { axis = d2; }
            if (dot(axis, axis) <= 1e-12) {
                n = vec3f(0.0, 1.0, 0.0);
            } else {
                n = prim_perp(axis);
                n = n * prim_canonicalAxisSign(n);
            }
        }
    }
    let depth = ra + rb - dist;
    if (depth <= 0.0) { return miss(); }
    let pa = sc.a - n * ra;
    let pb = sc.b + n * rb;
    return Contact(n, depth, (pa + pb) * 0.5);
}

fn prim_boxBox(a: State, ia: Info, b: State, ib: Info) -> Contact {
    let ca = a.p.xyz;
    let cb = b.p.xyz;
    let ha = ia.dim.xyz;
    let hb = ib.dim.xyz;
    let U = array<vec3f, 3>(
        rotate(a.q, vec3f(1.0, 0.0, 0.0)),
        rotate(a.q, vec3f(0.0, 1.0, 0.0)),
        rotate(a.q, vec3f(0.0, 0.0, 1.0))
    );
    let V = array<vec3f, 3>(
        rotate(b.q, vec3f(1.0, 0.0, 0.0)),
        rotate(b.q, vec3f(0.0, 1.0, 0.0)),
        rotate(b.q, vec3f(0.0, 0.0, 1.0))
    );

    // Exact/aligned box fast path: relative axes are a signed permutation.
    var aligned = true;
    for (var i = 0u; i < 3u; i = i + 1u) {
        for (var j = 0u; j < 3u; j = j + 1u) {
            let v = abs(dot(U[i], V[j]));
            if (v > 1e-5 && v < 1.0 - 1e-5) { aligned = false; }
        }
    }
    if (aligned) {
        let hpX = abs(dot(U[0], V[0])) * hb.x + abs(dot(U[0], V[1])) * hb.y + abs(dot(U[0], V[2])) * hb.z;
        let hpY = abs(dot(U[1], V[0])) * hb.x + abs(dot(U[1], V[1])) * hb.y + abs(dot(U[1], V[2])) * hb.z;
        let hpZ = abs(dot(U[2], V[0])) * hb.x + abs(dot(U[2], V[1])) * hb.y + abs(dot(U[2], V[2])) * hb.z;
        let dRel = inverseRotate(a.q, cb - ca);
        let ovX = ha.x + hpX - abs(dRel.x);
        let ovY = ha.y + hpY - abs(dRel.y);
        let ovZ = ha.z + hpZ - abs(dRel.z);
        if (ovX < -1e-6 || ovY < -1e-6 || ovZ < -1e-6) { return miss(); }
        var bestAxis = 0u;
        var depth = ovX;
        if (ovY < depth) { depth = ovY; bestAxis = 1u; }
        if (ovZ < depth) { depth = ovZ; bestAxis = 2u; }
        let midX = prim_overlapMid(0.0, ha.x, dRel.x, hpX);
        let midY = prim_overlapMid(0.0, ha.y, dRel.y, hpY);
        let midZ = prim_overlapMid(0.0, ha.z, dRel.z, hpZ);
        if (bestAxis == 0u) {
            let sgn = select(-1.0, 1.0, dRel.x <= 0.0);
            let n = U[0] * sgn;
            let p = ca + U[0] * (sgn * (-ha.x + depth * 0.5)) + U[1] * midY + U[2] * midZ;
            return Contact(n, max(depth, 0.0), p);
        }
        if (bestAxis == 1u) {
            let sgn = select(-1.0, 1.0, dRel.y <= 0.0);
            let n = U[1] * sgn;
            let p = ca + U[1] * (sgn * (-ha.y + depth * 0.5)) + U[0] * midX + U[2] * midZ;
            return Contact(n, max(depth, 0.0), p);
        }
        let sgn = select(-1.0, 1.0, dRel.z <= 0.0);
        let n = U[2] * sgn;
        let p = ca + U[2] * (sgn * (-ha.z + depth * 0.5)) + U[0] * midX + U[1] * midY;
        return Contact(n, max(depth, 0.0), p);
    }

    // Generic 15-axis SAT.
    let t = ca - cb;
    var bestDepth = 1e30;
    var bestKind = 0u; // 1 = A face, 2 = B face, 3 = edge
    var bestI = 0u;
    var bestJ = 0u;
    var bestN = vec3f(0.0, 1.0, 0.0);

    for (var i = 0u; i < 3u; i = i + 1u) {
        let u = U[i];
        var bSup = 0.0;
        for (var j = 0u; j < 3u; j = j + 1u) {
            bSup = bSup + hb[j] * abs(dot(V[j], u));
        }
        let s = dot(t, u);
        let ov = ha[i] + bSup - abs(s);
        if (ov <= 0.0) { return miss(); }
        var n = u * select(-1.0, 1.0, s >= 0.0);
        if (abs(s) <= 1e-7) { n = u * prim_canonicalAxisSign(u); }
        if (ov < bestDepth - 1e-7) {
            bestDepth = ov;
            bestKind = 1u;
            bestI = i;
            bestN = n;
        }
    }
    for (var j = 0u; j < 3u; j = j + 1u) {
        let v = V[j];
        var aSup = 0.0;
        for (var i = 0u; i < 3u; i = i + 1u) {
            aSup = aSup + ha[i] * abs(dot(U[i], v));
        }
        let s = dot(t, v);
        let ov = hb[j] + aSup - abs(s);
        if (ov <= 0.0) { return miss(); }
        var n = v * select(-1.0, 1.0, s >= 0.0);
        if (abs(s) <= 1e-7) { n = v * prim_canonicalAxisSign(v); }
        if (ov < bestDepth - 1e-7) {
            bestDepth = ov;
            bestKind = 2u;
            bestJ = j;
            bestN = n;
        }
    }
    for (var i = 0u; i < 3u; i = i + 1u) {
        for (var j = 0u; j < 3u; j = j + 1u) {
            let raw = cross(U[i], V[j]);
            let l2 = dot(raw, raw);
            if (l2 <= 1e-12) { continue; }
            let L = raw / sqrt(l2);
            var aSup = 0.0;
            for (var k = 0u; k < 3u; k = k + 1u) {
                aSup = aSup + ha[k] * abs(dot(U[k], L));
            }
            var bSup = 0.0;
            for (var k = 0u; k < 3u; k = k + 1u) {
                bSup = bSup + hb[k] * abs(dot(V[k], L));
            }
            let s = dot(t, L);
            let ov = aSup + bSup - abs(s);
            if (ov <= 0.0) { return miss(); }
            var n = L * select(-1.0, 1.0, s >= 0.0);
            if (abs(s) <= 1e-7) { n = L * prim_canonicalAxisSign(L); }
            let bias = 1e-5 * max(1.0, bestDepth);
            if (ov < bestDepth - bias) {
                bestDepth = ov;
                bestKind = 3u;
                bestI = i;
                bestJ = j;
                bestN = n;
            }
        }
    }
    if (bestKind == 0u) { return miss(); }

    if (bestKind == 3u) {
        let i = bestI;
        let j = bestJ;
        var ac = ca;
        for (var k = 0u; k < 3u; k = k + 1u) {
            if (k != i) {
                ac = ac + U[k] * (ha[k] * prim_componentSign(dot(U[k], -bestN)));
            }
        }
        var bc = cb;
        for (var k = 0u; k < 3u; k = k + 1u) {
            if (k != j) {
                bc = bc + V[k] * (hb[k] * prim_componentSign(dot(V[k], bestN)));
            }
        }
        let p0 = ac - U[i] * ha[i];
        let p1 = ac + U[i] * ha[i];
        let q0 = bc - V[j] * hb[j];
        let q1 = bc + V[j] * hb[j];
        let sc = prim_closestSegSeg(p0, p1, q0, q1);
        return Contact(bestN, bestDepth, (sc.a + sc.b) * 0.5);
    }

    // Face contact: clip the incident face against the reference side planes.
    var refCenter = ca;
    var refHalf = ha;
    var incCenter = cb;
    var incHalf = hb;
    var refAxes = U;
    var incAxes = V;
    var refIdx = bestI;
    var refN = -bestN;
    if (bestKind == 2u) {
        refCenter = cb;
        refHalf = hb;
        incCenter = ca;
        incHalf = ha;
        refAxes = V;
        incAxes = U;
        refIdx = bestJ;
        refN = bestN;
    }
    let incTarget = -refN;
    var incJ = 0u;
    var maxDot = abs(dot(incAxes[0], incTarget));
    let d1 = abs(dot(incAxes[1], incTarget));
    if (d1 > maxDot) { maxDot = d1; incJ = 1u; }
    let d2 = abs(dot(incAxes[2], incTarget));
    if (d2 > maxDot) { maxDot = d2; incJ = 2u; }
    let incAxis = incAxes[incJ];
    let incSign = select(-1.0, 1.0, dot(incAxis, incTarget) >= 0.0);
    let incNormal = incAxis * incSign;
    let incFaceCenter = incCenter + incNormal * incHalf[incJ];
    let incOther = prim_otherIndices(incJ);
    let e1 = incAxes[incOther.x] * incHalf[incOther.x];
    let e2 = incAxes[incOther.y] * incHalf[incOther.y];
    var poly: prim_Poly;
    poly.n = 4u;
    poly.v[0] = incFaceCenter - e1 - e2;
    poly.v[1] = incFaceCenter + e1 - e2;
    poly.v[2] = incFaceCenter + e1 + e2;
    poly.v[3] = incFaceCenter - e1 + e2;
    let refOther = prim_otherIndices(refIdx);
    let rA = refAxes[refOther.x];
    let rB = refAxes[refOther.y];
    let limA = refHalf[refOther.x];
    let limB = refHalf[refOther.y];
    poly = prim_clipHalf(poly, rA, refCenter, limA);
    poly = prim_clipHalf(poly, -rA, refCenter, limA);
    poly = prim_clipHalf(poly, rB, refCenter, limB);
    poly = prim_clipHalf(poly, -rB, refCenter, limB);
    if (poly.n == 0u) {
        return Contact(bestN, bestDepth, (ca + cb) * 0.5);
    }
    let refPoint = refCenter + refN * refHalf[refIdx];
    var maxD = -1e30;
    for (var k = 0u; k < poly.n; k = k + 1u) {
        let dd = -dot(poly.v[k] - refPoint, refN);
        if (dd > maxD) { maxD = dd; }
    }
    if (maxD <= 0.0) {
        return Contact(bestN, bestDepth, (ca + cb) * 0.5);
    }
    let tol = 1e-5 + 1e-4 * abs(maxD);
    var sum = vec3f(0.0, 0.0, 0.0);
    var cnt = 0u;
    for (var k = 0u; k < poly.n; k = k + 1u) {
        let p = poly.v[k];
        let dd = -dot(p - refPoint, refN);
        if (dd >= maxD - tol) {
            sum = sum + p + refN * (dd * 0.5);
            cnt = cnt + 1u;
        }
    }
    if (cnt == 0u) {
        return Contact(bestN, bestDepth, (ca + cb) * 0.5);
    }
    return Contact(bestN, maxD, sum / f32(cnt));
}
