// Convex / mesh collision helpers. All helper symbols are prefixed poly.
// Contact normal points from B to A, depth is positive on overlap, point is world space.

fn polyNorm(v: vec3f) -> vec3f {
    let l2 = dot(v, v);
    if (l2 > 1e-18) { return v * inverseSqrt(l2); }
    return vec3f(0.0, 1.0, 0.0);
}

fn polyToWorld(s: State, l: vec3f) -> vec3f {
    return s.p.xyz + rotate(s.q, l);
}

fn polyTriVert(t: Triangle, k: u32) -> vec3f {
    if (k == 0u) { return t.a.xyz; }
    if (k == 1u) { return t.b.xyz; }
    return t.c.xyz;
}

fn polyWorldTri(s: State, inf: Info, idx: u32) -> Triangle {
    let t = triangles[inf.geo.y + idx];
    return Triangle(
        vec4f(polyToWorld(s, t.a.xyz), 0.0),
        vec4f(polyToWorld(s, t.b.xyz), 0.0),
        vec4f(polyToWorld(s, t.c.xyz), 0.0)
    );
}

fn polyAxisUnit(k: u32) -> vec3f {
    if (k == 0u) { return vec3f(1.0, 0.0, 0.0); }
    if (k == 1u) { return vec3f(0.0, 1.0, 0.0); }
    return vec3f(0.0, 0.0, 1.0);
}

fn polyBoxCornerLocal(inf: Info, idx: u32) -> vec3f {
    let h = inf.dim.xyz;
    let sx = select(-1.0, 1.0, (idx & 1u) != 0u);
    let sy = select(-1.0, 1.0, (idx & 2u) != 0u);
    let sz = select(-1.0, 1.0, (idx & 4u) != 0u);
    return vec3f(sx * h.x, sy * h.y, sz * h.z);
}

fn polySupportLocal(s: State, inf: Info, dirW: vec3f) -> vec3f {
    let d = inverseRotate(s.q, dirW);
    if (inf.geo.x == 1u) {
        let h = inf.dim.xyz;
        return vec3f(
            select(-h.x, h.x, d.x >= 0.0),
            select(-h.y, h.y, d.y >= 0.0),
            select(-h.z, h.z, d.z >= 0.0)
        );
    }
    let base = inf.geo.y;
    let cnt = inf.geo.z;
    var best = vec3f(0.0, 0.0, 0.0);
    var bestD = -1e30;
    for (var i = 0u; i < cnt; i = i + 1u) {
        let t = triangles[base + i];
        let va = t.a.xyz;
        let da = dot(va, d);
        if (da > bestD) { bestD = da; best = va; }
        let vb = t.b.xyz;
        let db = dot(vb, d);
        if (db > bestD) { bestD = db; best = vb; }
        let vc = t.c.xyz;
        let dc = dot(vc, d);
        if (dc > bestD) { bestD = dc; best = vc; }
    }
    return best;
}

fn polySupportWorld(s: State, inf: Info, dirW: vec3f) -> vec3f {
    return polyToWorld(s, polySupportLocal(s, inf, dirW));
}

fn polyInterval(s: State, inf: Info, axis: vec3f) -> vec2f {
    let p1 = polySupportWorld(s, inf, axis);
    let p2 = polySupportWorld(s, inf, -axis);
    let a = dot(p1, axis);
    let b = dot(p2, axis);
    return vec2f(min(a, b), max(a, b));
}

// Support face / edge centroid: average of unique vertices on the support plane.
fn polySupportPoint(s: State, inf: Info, dir: vec3f) -> vec3f {
    let maxD = dot(polySupportWorld(s, inf, dir), dir);
    let tol = max(1e-5, 2e-5 * abs(inf.dim.w));
    if (inf.geo.x == 1u) {
        var sum = vec3f(0.0, 0.0, 0.0);
        var cnt = 0.0;
        for (var i = 0u; i < 8u; i = i + 1u) {
            let w = polyToWorld(s, polyBoxCornerLocal(inf, i));
            if (dot(w, dir) >= maxD - tol) {
                sum = sum + w;
                cnt = cnt + 1.0;
            }
        }
        if (cnt > 0.0) { return sum / cnt; }
        return polySupportWorld(s, inf, dir);
    }
    var pts: array<vec3f, 24>;
    var n = 0u;
    let base = inf.geo.y;
    let cnt = inf.geo.z;
    for (var i = 0u; i < cnt; i = i + 1u) {
        let t = triangles[base + i];
        for (var k = 0u; k < 3u; k = k + 1u) {
            let w = polyToWorld(s, polyTriVert(t, k));
            if (dot(w, dir) >= maxD - tol) {
                var dup = false;
                for (var j = 0u; j < n; j = j + 1u) {
                    let dd = pts[j] - w;
                    if (dot(dd, dd) < 1e-8) { dup = true; break; }
                }
                if (!dup && n < 24u) {
                    pts[n] = w;
                    n = n + 1u;
                }
            }
        }
    }
    if (n == 0u) { return polySupportWorld(s, inf, dir); }
    var sum = vec3f(0.0, 0.0, 0.0);
    for (var j = 0u; j < n; j = j + 1u) {
        sum = sum + pts[j];
    }
    return sum / f32(n);
}

fn polyInside(s: State, inf: Info, p: vec3f, tol: f32) -> bool {
    if (inf.geo.x == 1u) {
        return all(abs(inverseRotate(s.q, p - s.p.xyz)) <= inf.dim.xyz + vec3f(tol));
    }
    let l = inverseRotate(s.q, p - s.p.xyz);
    for (var i = 0u; i < inf.geo.z; i = i + 1u) {
        let t = triangles[inf.geo.y + i];
        let n = cross(t.b.xyz - t.a.xyz, t.c.xyz - t.a.xyz);
        if (dot(n, l - t.a.xyz) > tol * sqrt(dot(n, n))) { return false; }
    }
    return true;
}

// The unique vertices of one body within another, summed by how far they are beyond the
// plane `limit` along `dir`, with the sum of those weights.
fn polyPressing(s: State, inf: Info, other: State, io: Info, dir: vec3f, limit: f32, slop: f32) -> vec4f {
    var pts: array<vec3f, 24>;
    var n = 0u;
    var sum = vec4f(0.0);
    let isBox = inf.geo.x == 1u;
    let cnt = select(inf.geo.z * 3u, 8u, isBox);
    for (var i = 0u; i < cnt; i = i + 1u) {
        var w = vec3f(0.0);
        if (isBox) {
            w = polyToWorld(s, polyBoxCornerLocal(inf, i));
        } else {
            w = polyToWorld(s, polyTriVert(triangles[inf.geo.y + i / 3u], i % 3u));
        }
        let weight = dot(w, dir) - limit + slop;
        if (weight <= 0.0 || n >= 24u || !polyInside(other, io, w, slop)) { continue; }
        var dup = false;
        for (var j = 0u; j < n; j = j + 1u) {
            let dd = pts[j] - w;
            if (dot(dd, dd) < 1e-8) { dup = true; break; }
        }
        if (dup) { continue; }
        pts[n] = w;
        n = n + 1u;
        sum = sum + weight * vec4f(w, 1.0);
    }
    return sum;
}

// Where two bodies press on each other: the middle of the vertices of either that are
// within the other, deeper ones counting more, so that it does not jump when a body tips.
// The middle of a whole face would pull it to the centre of a floor.
fn polyFacePoint(a: State, ia: Info, b: State, ib: Info, n: vec3f) -> vec3f {
    let slop = 5e-3 * min(ia.dim.w, ib.dim.w);
    let top = dot(polySupportWorld(b, ib, n), n);
    let bottom = dot(polySupportWorld(a, ia, -n), n);
    let sum = polyPressing(a, ia, b, ib, -n, -top, slop) + polyPressing(b, ib, a, ia, n, bottom, slop);
    if (sum.w > 0.0) { return sum.xyz / sum.w; }
    // Edges that cross without a vertex in the other body.
    return 0.5 * (polySupportPoint(a, ia, -n) + polySupportPoint(b, ib, n));
}

struct PolyEdge {
    a: vec3f,
    b: vec3f,
}

fn polyEdgeCount(inf: Info) -> u32 {
    if (inf.geo.x == 1u) { return 12u; }
    if (inf.geo.x == 3u) { return inf.geo.z * 3u; }
    return 0u;
}

fn polyEdge(s: State, inf: Info, idx: u32) -> PolyEdge {
    if (inf.geo.x == 1u) {
        let axis = idx / 4u;
        let rem = idx % 4u;
        let h = inf.dim.xyz;
        let s0 = select(-1.0, 1.0, (rem & 1u) != 0u);
        let s1 = select(-1.0, 1.0, (rem & 2u) != 0u);
        var p = vec3f(0.0, 0.0, 0.0);
        var q = vec3f(0.0, 0.0, 0.0);
        if (axis == 0u) {
            p = vec3f(-h.x, s0 * h.y, s1 * h.z);
            q = vec3f(h.x, s0 * h.y, s1 * h.z);
        } else if (axis == 1u) {
            p = vec3f(s0 * h.x, -h.y, s1 * h.z);
            q = vec3f(s0 * h.x, h.y, s1 * h.z);
        } else {
            p = vec3f(s0 * h.x, s1 * h.y, -h.z);
            q = vec3f(s0 * h.x, s1 * h.y, h.z);
        }
        return PolyEdge(polyToWorld(s, p), polyToWorld(s, q));
    }
    let e = idx / 3u;
    let k = idx % 3u;
    let t = triangles[inf.geo.y + e];
    let la = polyTriVert(t, k);
    let lb = polyTriVert(t, (k + 1u) % 3u);
    return PolyEdge(polyToWorld(s, la), polyToWorld(s, lb));
}

fn polyTriEdge(t: Triangle, k: u32) -> PolyEdge {
    if (k == 0u) { return PolyEdge(t.a.xyz, t.b.xyz); }
    if (k == 1u) { return PolyEdge(t.b.xyz, t.c.xyz); }
    return PolyEdge(t.c.xyz, t.a.xyz);
}

struct PolySegPair {
    p: vec3f,
    q: vec3f,
    d2: f32,
}

fn polyClosestSegments(p1: vec3f, q1: vec3f, p2: vec3f, q2: vec3f) -> PolySegPair {
    let d1 = q1 - p1;
    let d2 = q2 - p2;
    let r = p1 - p2;
    let a = dot(d1, d1);
    let e = dot(d2, d2);
    let f = dot(d2, r);
    var s = 0.0;
    var t = 0.0;
    if (a <= 1e-12) {
        if (e > 1e-12) { t = clamp(f / e, 0.0, 1.0); }
    } else {
        let c = dot(d1, r);
        if (e <= 1e-12) {
            t = 0.0;
            s = clamp(-c / a, 0.0, 1.0);
        } else {
            let b = dot(d1, d2);
            let denom = a * e - b * b;
            if (denom > 1e-12) {
                s = clamp((b * f - c * e) / denom, 0.0, 1.0);
            } else {
                s = 0.0;
            }
            t = (b * s + f) / e;
            if (t < 0.0) {
                t = 0.0;
                s = clamp(-c / a, 0.0, 1.0);
            } else if (t > 1.0) {
                t = 1.0;
                s = clamp((b - c) / a, 0.0, 1.0);
            }
        }
    }
    let cp = p1 + d1 * s;
    let cq = p2 + d2 * t;
    let dd = cp - cq;
    return PolySegPair(cp, cq, dot(dd, dd));
}

fn polyClosestPointTriangle(p: vec3f, a: vec3f, b: vec3f, c: vec3f) -> vec3f {
    let ab = b - a;
    let ac = c - a;
    let ap = p - a;
    let d1 = dot(ab, ap);
    let d2 = dot(ac, ap);
    if (d1 <= 0.0 && d2 <= 0.0) { return a; }
    let bp = p - b;
    let d3 = dot(ab, bp);
    let d4 = dot(ac, bp);
    if (d3 >= 0.0 && d4 <= d3) { return b; }
    let vc = d1 * d4 - d3 * d2;
    if (vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0) {
        let v = d1 / max(d1 - d3, 1e-20);
        return a + ab * v;
    }
    let cp = p - c;
    let d5 = dot(ab, cp);
    let d6 = dot(ac, cp);
    if (d6 >= 0.0 && d5 <= d6) { return c; }
    let vb = d5 * d2 - d1 * d6;
    if (vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0) {
        let w = d2 / max(d2 - d6, 1e-20);
        return a + ac * w;
    }
    let va = d3 * d6 - d5 * d4;
    if (va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0) {
        let w = (d4 - d3) / max((d4 - d3) + (d5 - d6), 1e-20);
        return b + (c - b) * w;
    }
    let denom = max(va + vb + vc, 1e-20);
    let v = vb / denom;
    let w = vc / denom;
    return a + ab * v + ac * w;
}

struct PolySegTri {
    s: vec3f,
    t: vec3f,
    d2: f32,
}

fn polyPointInTri(p: vec3f, a: vec3f, b: vec3f, c: vec3f, n: vec3f) -> bool {
    let c0 = dot(n, cross(b - a, p - a));
    let c1 = dot(n, cross(c - b, p - b));
    let c2 = dot(n, cross(a - c, p - c));
    return (c0 >= 0.0 && c1 >= 0.0 && c2 >= 0.0) ||
           (c0 <= 0.0 && c1 <= 0.0 && c2 <= 0.0);
}

fn polySegTriClosest(s0: vec3f, s1: vec3f, tri: Triangle) -> PolySegTri {
    let a = tri.a.xyz;
    let b = tri.b.xyz;
    let c = tri.c.xyz;
    let n = cross(b - a, c - a);
    let nl2 = dot(n, n);
    let e = s1 - s0;
    let el = sqrt(dot(e, e));
    let dn = dot(n, e);
    let nl = sqrt(nl2);
    if (nl2 > 1e-20 && abs(dn) > 1e-12 * nl) {
        let tt = dot(n, a - s0) / dn;
        if (tt >= 0.0 && tt <= 1.0) {
            let p = s0 + e * tt;
            if (polyPointInTri(p, a, b, c, n)) {
                return PolySegTri(p, p, 0.0);
            }
        }
    }
    var bestS = s0;
    var bestT = polyClosestPointTriangle(s0, a, b, c);
    var bestD = dot(bestT - s0, bestT - s0);
    let q1 = polyClosestPointTriangle(s1, a, b, c);
    let dd1 = q1 - s1;
    let d1 = dot(dd1, dd1);
    if (d1 < bestD) { bestD = d1; bestS = s1; bestT = q1; }
    // Parallel segment over the triangle interior: closest pair can be interior-interior.
    if (nl2 > 1e-20 && abs(dn) <= 1e-7 * nl * el + 1e-12 * nl) {
        let invnl2 = 1.0 / nl2;
        let p0 = s0 - n * (dot(n, s0 - a) * invnl2);
        let p1 = s1 - n * (dot(n, s1 - a) * invnl2);
        let pd = p1 - p0;
        let pd2 = dot(pd, pd);
        var tp = -1.0;
        var qt = p0;
        if (polyPointInTri(p0, a, b, c, n)) {
            tp = 0.0;
            qt = p0;
        } else if (polyPointInTri(p1, a, b, c, n)) {
            tp = 1.0;
            qt = p1;
        } else if (pd2 > 1e-16) {
            let s0e = polyClosestSegments(p0, p1, a, b);
            let s1e = polyClosestSegments(p0, p1, b, c);
            let s2e = polyClosestSegments(p0, p1, c, a);
            var hd = s0e.d2;
            var hp = s0e.p;
            if (s1e.d2 < hd) { hd = s1e.d2; hp = s1e.p; }
            if (s2e.d2 < hd) { hd = s2e.d2; hp = s2e.p; }
            if (hd < 1e-12) {
                tp = dot(hp - p0, pd) / pd2;
                qt = hp;
            }
        }
        if (tp >= 0.0 && tp <= 1.0) {
            let sp = s0 + e * tp;
            let dd = sp - qt;
            let dp = dot(dd, dd);
            if (dp < bestD) { bestD = dp; bestS = sp; bestT = qt; }
        }
    }
    let pe0 = polyClosestSegments(s0, s1, a, b);
    if (pe0.d2 < bestD) { bestD = pe0.d2; bestS = pe0.p; bestT = pe0.q; }
    let pe1 = polyClosestSegments(s0, s1, b, c);
    if (pe1.d2 < bestD) { bestD = pe1.d2; bestS = pe1.p; bestT = pe1.q; }
    let pe2 = polyClosestSegments(s0, s1, c, a);
    if (pe2.d2 < bestD) { bestD = pe2.d2; bestS = pe2.p; bestT = pe2.q; }
    return PolySegTri(bestS, bestT, bestD);
}

fn polyTriInterval(t: Triangle, axis: vec3f) -> vec2f {
    let a = dot(t.a.xyz, axis);
    let b = dot(t.b.xyz, axis);
    let c = dot(t.c.xyz, axis);
    return vec2f(min(a, min(b, c)), max(a, max(b, c)));
}

fn polyTriSupportPoint(t: Triangle, dir: vec3f) -> vec3f {
    let da = dot(t.a.xyz, dir);
    let db = dot(t.b.xyz, dir);
    let dc = dot(t.c.xyz, dir);
    let m = max(da, max(db, dc));
    let tol = 1e-5;
    var sum = vec3f(0.0, 0.0, 0.0);
    var cnt = 0.0;
    if (da >= m - tol) { sum = sum + t.a.xyz; cnt = cnt + 1.0; }
    if (db >= m - tol) { sum = sum + t.b.xyz; cnt = cnt + 1.0; }
    if (dc >= m - tol) { sum = sum + t.c.xyz; cnt = cnt + 1.0; }
    return sum / max(cnt, 1.0);
}

struct PolySat {
    depth: f32,
    normal: vec3f,
    point: vec3f,
    hit: u32,
    sep: u32,
    face: u32,
}

fn polySatAxis(a: State, ia: Info, b: State, ib: Info, axisRaw: vec3f,
               st: PolySat, ea: PolyEdge, eb: PolyEdge, isEdge: bool) -> PolySat {
    let l2 = dot(axisRaw, axisRaw);
    if (l2 < 1e-12) { return st; }
    let axis = axisRaw * inverseSqrt(l2);
    let pa = polyInterval(a, ia, axis);
    let pb = polyInterval(b, ib, axis);
    let d1 = pb.y - pa.x;
    let d2 = pa.y - pb.x;
    if (d1 <= 0.0 || d2 <= 0.0) {
        var r = st;
        r.sep = 1u;
        return r;
    }
    var depth = d1;
    var n = axis;
    if (d2 < d1) { depth = d2; n = -axis; }
    if (st.hit != 0u && depth >= st.depth) { return st; }
    var point = vec3f(0.0, 0.0, 0.0);
    if (isEdge) {
        // Parallel edges give the same SAT axis; only the supporting
        // edges can supply witness points for the impulse lever arms.
        let closeA = select(pa.x,pa.y,d2<d1);
        let closeB = select(pb.y,pb.x,d2<d1);
        if abs(dot(ea.a,axis)-closeA)>1e-5 || abs(dot(eb.a,axis)-closeB)>1e-5 { return st; }
        let sp = polyClosestSegments(ea.a, ea.b, eb.a, eb.b);
        point = 0.5 * (sp.p + sp.q);
    } else {
        // Found once the axis is, see polyConvexConvex.
        return PolySat(depth, n, point, 1u, 0u, 1u);
    }
    return PolySat(depth, n, point, 1u, 0u, 0u);
}

fn polyConvexConvex(a: State, ia: Info, b: State, ib: Info) -> Contact {
    var st = PolySat(1e30, vec3f(0.0, 0.0, 0.0), vec3f(0.0, 0.0, 0.0), 0u, 0u, 0u);
    let zedge = PolyEdge(vec3f(0.0, 0.0, 0.0), vec3f(0.0, 0.0, 0.0));
    // Face normals of A.
    if (ia.geo.x == 1u) {
        for (var k = 0u; k < 3u; k = k + 1u) {
            let ax = rotate(a.q, polyAxisUnit(k));
            st = polySatAxis(a, ia, b, ib, ax, st, zedge, zedge, false);
            if (st.sep != 0u) { break; }
        }
    } else {
        let cnt = ia.geo.z;
        for (var i = 0u; i < cnt; i = i + 1u) {
            let t = polyWorldTri(a, ia, i);
            let ax = cross(t.b.xyz - t.a.xyz, t.c.xyz - t.a.xyz);
            st = polySatAxis(a, ia, b, ib, ax, st, zedge, zedge, false);
            if (st.sep != 0u) { break; }
        }
    }
    if (st.sep != 0u) { return miss(); }
    // Face normals of B.
    if (ib.geo.x == 1u) {
        for (var k = 0u; k < 3u; k = k + 1u) {
            let ax = rotate(b.q, polyAxisUnit(k));
            st = polySatAxis(a, ia, b, ib, ax, st, zedge, zedge, false);
            if (st.sep != 0u) { break; }
        }
    } else {
        let cnt = ib.geo.z;
        for (var i = 0u; i < cnt; i = i + 1u) {
            let t = polyWorldTri(b, ib, i);
            let ax = cross(t.b.xyz - t.a.xyz, t.c.xyz - t.a.xyz);
            st = polySatAxis(a, ia, b, ib, ax, st, zedge, zedge, false);
            if (st.sep != 0u) { break; }
        }
    }
    if (st.sep != 0u) { return miss(); }
    // Edge-edge cross axes.
    let eca = polyEdgeCount(ia);
    let ecb = polyEdgeCount(ib);
    for (var i = 0u; i < eca; i = i + 1u) {
        if (st.sep != 0u) { break; }
        let ea = polyEdge(a, ia, i);
        let da = ea.b - ea.a;
        for (var j = 0u; j < ecb; j = j + 1u) {
            let eb = polyEdge(b, ib, j);
            let ax = cross(da, eb.b - eb.a);
            st = polySatAxis(a, ia, b, ib, ax, st, ea, eb, true);
            if (st.sep != 0u) { break; }
        }
    }
    if (st.sep != 0u || st.hit == 0u) { return miss(); }
    if (st.face != 0u) { st.point = polyFacePoint(a, ia, b, ib, st.normal); }
    return Contact(st.normal, st.depth, st.point);
}

fn polySatAxisTri(a: State, ia: Info, tri: Triangle, axisRaw: vec3f,
                  st: PolySat, ea: PolyEdge, eb: PolyEdge, isEdge: bool) -> PolySat {
    let l2 = dot(axisRaw, axisRaw);
    if (l2 < 1e-12) { return st; }
    let axis = axisRaw * inverseSqrt(l2);
    let pa = polyInterval(a, ia, axis);
    let pb = polyTriInterval(tri, axis);
    let d1 = pb.y - pa.x;
    let d2 = pa.y - pb.x;
    if (d1 <= 0.0 || d2 <= 0.0) {
        var r = st;
        r.sep = 1u;
        return r;
    }
    var depth = d1;
    var n = axis;
    if (d2 < d1) { depth = d2; n = -axis; }
    if abs(pb.y-pb.x)<1e-6 {
        // For a thin triangle take the approach side, not the closest
        // exit through the back of the surface after a fast substep.
        let before = dot(a.p.xyz-a.v.xyz*cfg.gravity.w,axis);
        if before>=pb.y { depth=d1; n=axis; }
        if before<=pb.x { depth=d2; n=-axis; }
    }
    if (st.hit != 0u && depth >= st.depth) { return st; }
    var point = vec3f(0.0, 0.0, 0.0);
    if (isEdge) {
        // Parallel edges give the same SAT axis; only the supporting
        // edges can supply witness points for the impulse lever arms.
        let closeA = select(pa.x,pa.y,d2<d1);
        let closeB = select(pb.y,pb.x,d2<d1);
        if abs(dot(ea.a,axis)-closeA)>1e-5 || abs(dot(eb.a,axis)-closeB)>1e-5 { return st; }
        let sp = polyClosestSegments(ea.a, ea.b, eb.a, eb.b);
        point = 0.5 * (sp.p + sp.q);
    } else {
        let ca = polySupportPoint(a, ia, -n);
        // The mesh triangle can be much larger than the incident face.
        // Project the actual support feature, never the triangle centroid.
        let cb = polyClosestPointTriangle(ca,tri.a.xyz,tri.b.xyz,tri.c.xyz);
        point = 0.5 * (ca + cb);
    }
    return PolySat(depth, n, point, 1u, 0u, 0u);
}

fn polyConvexTri(a: State, ia: Info, tri: Triangle) -> Contact {
    var st = PolySat(1e30, vec3f(0.0, 0.0, 0.0), vec3f(0.0, 0.0, 0.0), 0u, 0u, 0u);
    let zedge = PolyEdge(vec3f(0.0, 0.0, 0.0), vec3f(0.0, 0.0, 0.0));
    // Faces of A.
    if (ia.geo.x == 1u) {
        for (var k = 0u; k < 3u; k = k + 1u) {
            let ax = rotate(a.q, polyAxisUnit(k));
            st = polySatAxisTri(a, ia, tri, ax, st, zedge, zedge, false);
            if (st.sep != 0u) { break; }
        }
    } else {
        let cnt = ia.geo.z;
        for (var i = 0u; i < cnt; i = i + 1u) {
            let t = polyWorldTri(a, ia, i);
            let ax = cross(t.b.xyz - t.a.xyz, t.c.xyz - t.a.xyz);
            st = polySatAxisTri(a, ia, tri, ax, st, zedge, zedge, false);
            if (st.sep != 0u) { break; }
        }
    }
    if (st.sep != 0u) { return miss(); }
    // Triangle face normal.
    let tn = cross(tri.b.xyz - tri.a.xyz, tri.c.xyz - tri.a.xyz);
    st = polySatAxisTri(a, ia, tri, tn, st, zedge, zedge, false);
    if (st.sep != 0u) { return miss(); }
    // Edge-edge cross axes.
    let eca = polyEdgeCount(ia);
    for (var i = 0u; i < eca; i = i + 1u) {
        if (st.sep != 0u) { break; }
        let ea = polyEdge(a, ia, i);
        let da = ea.b - ea.a;
        for (var k = 0u; k < 3u; k = k + 1u) {
            let eb = polyTriEdge(tri, k);
            let ax = cross(da, eb.b - eb.a);
            st = polySatAxisTri(a, ia, tri, ax, st, ea, eb, true);
            if (st.sep != 0u) { break; }
        }
    }
    if (st.sep != 0u || st.hit == 0u) { return miss(); }
    return Contact(st.normal, st.depth, st.point);
}

struct PolyManifold {
    normal: vec3f,
    point: vec3f,
    depth: f32,
    best: f32,
    count: f32,
    hit: u32,
}

fn polyManifoldAdd(m: PolyManifold, c: Contact, tol: f32) -> PolyManifold {
    if (c.depth <= 0.0) { return m; }
    if (m.hit == 0u) {
        return PolyManifold(c.normal, c.point, c.depth, c.depth, 1.0, 1u);
    }
    if (c.depth > m.best + tol) {
        return PolyManifold(c.normal, c.point, c.depth, c.depth, 1.0, 1u);
    }
    let curN = polyNorm(m.normal);
    if (c.depth >= m.best - tol && dot(c.normal, curN) > 0.25) {
        return PolyManifold(
            m.normal + c.normal,
            m.point + c.point,
            m.depth + c.depth,
            max(m.best, c.depth),
            m.count + 1.0,
            1u
        );
    }
    return m;
}

fn polyManifoldFinish(m: PolyManifold) -> Contact {
    if (m.hit == 0u) { return miss(); }
    return Contact(polyNorm(m.normal), m.depth / m.count, m.point / m.count);
}

fn polySphereMesh(a: State, ia: Info, b: State, ib: Info) -> Contact {
    let r = ia.dim.x;
    if (r <= 0.0) { return miss(); }
    let c = a.p.xyz;
    let cnt = ib.geo.z;
    let tol = max(1e-3, 0.005 * abs(ia.dim.w));
    var m = PolyManifold(vec3f(0.0, 0.0, 0.0), vec3f(0.0, 0.0, 0.0), 0.0, 0.0, 0.0, 0u);
    for (var i = 0u; i < cnt; i = i + 1u) {
        let tri = polyWorldTri(b, ib, i);
        let q = polyClosestPointTriangle(c, tri.a.xyz, tri.b.xyz, tri.c.xyz);
        let v = c - q;
        let d2 = dot(v, v);
        if (d2 < r * r) {
            let d = sqrt(max(d2, 0.0));
            let depth = r - d;
            var n = vec3f(0.0, 1.0, 0.0);
            if (d > 1e-8) {
                n = v / d;
            } else {
                n = polyNorm(cross(tri.b.xyz - tri.a.xyz, tri.c.xyz - tri.a.xyz));
            }
            let point = q - n * (depth * 0.5);
            m = polyManifoldAdd(m, Contact(n, depth, point), tol);
        }
    }
    return polyManifoldFinish(m);
}

fn polyCapsuleTriInterior(s0: vec3f, s1: vec3f, r: f32, tri: Triangle) -> Contact {
    var st = PolySat(1e30, vec3f(0.0, 0.0, 0.0), vec3f(0.0, 0.0, 0.0), 0u, 0u, 0u);
    let axes = array<vec3f, 4>(
        cross(tri.b.xyz - tri.a.xyz, tri.c.xyz - tri.a.xyz),
        cross(tri.b.xyz - tri.a.xyz, s1 - s0),
        cross(tri.c.xyz - tri.b.xyz, s1 - s0),
        cross(tri.a.xyz - tri.c.xyz, s1 - s0)
    );
    for (var i = 0u; i < 4u; i = i + 1u) {
        let l2 = dot(axes[i], axes[i]);
        if (l2 < 1e-12) { continue; }
        let axis = axes[i] * inverseSqrt(l2);
        let pa = polyCapsuleInterval(s0, s1, r, axis);
        let pb = polyTriInterval(tri, axis);
        let d1 = pb.y - pa.x;
        let d2 = pa.y - pb.x;
        if (d1 <= 0.0 || d2 <= 0.0) { return miss(); }
        var depth = d1;
        var n = axis;
        if (d2 < d1) { depth = d2; n = -axis; }
        if (st.hit != 0u && depth >= st.depth) { continue; }
        var e = s0;
        if (dot(s1, n) < dot(s0, n)) { e = s1; }
        let ca = e - n * r;
        let cb = polyTriSupportPoint(tri, n);
        st = PolySat(depth, n, 0.5 * (ca + cb), 1u, 0u, 0u);
    }
    if (st.hit == 0u) { return miss(); }
    return Contact(st.normal, st.depth, st.point);
}

fn polyCapsuleMesh(a: State, ia: Info, b: State, ib: Info) -> Contact {
    let r = ia.dim.x;
    if (r <= 0.0) { return miss(); }
    let axisW = rotate(a.q, vec3f(0.0, 0.0, 1.0));
    let hz = ia.dim.z;
    let s0 = a.p.xyz - axisW * hz;
    let s1 = a.p.xyz + axisW * hz;
    let cnt = ib.geo.z;
    let tol = max(1e-3, 0.005 * abs(ia.dim.w));
    var m = PolyManifold(vec3f(0.0, 0.0, 0.0), vec3f(0.0, 0.0, 0.0), 0.0, 0.0, 0.0, 0u);
    for (var i = 0u; i < cnt; i = i + 1u) {
        let tri = polyWorldTri(b, ib, i);
        let st = polySegTriClosest(s0, s1, tri);
        if (st.d2 < r * r) {
            var c = Contact(vec3f(0.0, 1.0, 0.0), 0.0, st.t);
            if (st.d2 <= 1e-12) {
                c = polyCapsuleTriInterior(s0, s1, r, tri);
            } else {
                let d = sqrt(max(st.d2, 0.0));
                let depth = r - d;
                let n = (st.s - st.t) / d;
                c = Contact(n, depth, st.t - n * (depth * 0.5));
            }
            m = polyManifoldAdd(m, c, tol);
        }
    }
    return polyManifoldFinish(m);
}

fn polyConvexMesh(a: State, ia: Info, b: State, ib: Info) -> Contact {
    let cnt = ib.geo.z;
    let tol = max(1e-3, 0.005 * abs(ia.dim.w));
    var m = PolyManifold(vec3f(0.0, 0.0, 0.0), vec3f(0.0, 0.0, 0.0), 0.0, 0.0, 0.0, 0u);
    for (var i = 0u; i < cnt; i = i + 1u) {
        let tri = polyWorldTri(b, ib, i);
        let c = polyConvexTri(a, ia, tri);
        m = polyManifoldAdd(m, c, tol);
    }
    return polyManifoldFinish(m);
}

fn polyHullSphere(hull: State, hi: Info, sph: State, si: Info) -> Contact {
    let r = si.dim.x;
    if (r <= 0.0) { return miss(); }
    let c = sph.p.xyz;
    let cnt = hi.geo.z;
    var inside = true;
    for (var i = 0u; i < cnt; i = i + 1u) {
        let t = polyWorldTri(hull, hi, i);
        let n = cross(t.b.xyz - t.a.xyz, t.c.xyz - t.a.xyz);
        let nl = sqrt(dot(n, n));
        if (nl > 1e-9) {
            if (dot(n, c - t.a.xyz) > 1e-4 * nl) { inside = false; }
        }
    }
    var bestD2 = 1e30;
    var bestQ = c;
    var bestOut = vec3f(0.0, 1.0, 0.0);
    for (var i = 0u; i < cnt; i = i + 1u) {
        let t = polyWorldTri(hull, hi, i);
        let q = polyClosestPointTriangle(c, t.a.xyz, t.b.xyz, t.c.xyz);
        let v = q - c;
        let d2 = dot(v, v);
        if (d2 < bestD2) {
            bestD2 = d2;
            bestQ = q;
            let nn = cross(t.b.xyz - t.a.xyz, t.c.xyz - t.a.xyz);
            if (dot(nn, nn) > 1e-18) { bestOut = polyNorm(nn); }
        }
    }
    let d = sqrt(max(bestD2, 0.0));
    if (inside) {
        var n = -bestOut;
        if (d > 1e-8) { n = (c - bestQ) / d; }
        let depth = r + d;
        return Contact(n, depth, bestQ);
    }
    if (d >= r) { return miss(); }
    var n = -bestOut;
    if (d > 1e-8) { n = (bestQ - c) / d; }
    let depth = r - d;
    let point = bestQ + n * (depth * 0.5);
    return Contact(n, depth, point);
}

fn polySegmentIntersectsHull(hull: State, hi: Info, s0: vec3f, s1: vec3f) -> bool {
    let dir = s1 - s0;
    let cnt = hi.geo.z;
    var tmin = 0.0;
    var tmax = 1.0;
    for (var i = 0u; i < cnt; i = i + 1u) {
        let t = polyWorldTri(hull, hi, i);
        let n = cross(t.b.xyz - t.a.xyz, t.c.xyz - t.a.xyz);
        let nl = sqrt(dot(n, n));
        if (nl < 1e-9) { continue; }
        let nn = n / nl;
        let c0 = dot(nn, s0 - t.a.xyz);
        let cd = dot(nn, dir);
        let eps = 1e-5;
        if (abs(cd) < 1e-9) {
            if (c0 > eps) { return false; }
        } else if (cd > 0.0) {
            tmax = min(tmax, (eps - c0) / cd);
        } else {
            tmin = max(tmin, (eps - c0) / cd);
        }
        if (tmin > tmax) { return false; }
    }
    return tmin <= tmax;
}

fn polyCapsuleInterval(s0: vec3f, s1: vec3f, r: f32, axis: vec3f) -> vec2f {
    let d0 = dot(s0, axis);
    let d1 = dot(s1, axis);
    return vec2f(min(d0, d1) - r, max(d0, d1) + r);
}

fn polyHullCapsuleAxis(hull: State, hi: Info, s0: vec3f, s1: vec3f, r: f32,
                       axisRaw: vec3f, st: PolySat, edge: PolyEdge, isEdge: bool) -> PolySat {
    let l2 = dot(axisRaw, axisRaw);
    if (l2 < 1e-12) { return st; }
    let axis = axisRaw * inverseSqrt(l2);
    let pa = polyInterval(hull, hi, axis);
    let pb = polyCapsuleInterval(s0, s1, r, axis);
    let d1 = pb.y - pa.x;
    let d2 = pa.y - pb.x;
    if (d1 <= 0.0 || d2 <= 0.0) {
        var rr = st;
        rr.sep = 1u;
        return rr;
    }
    var depth = d1;
    var n = axis;
    if (d2 < d1) { depth = d2; n = -axis; }
    if (st.hit != 0u && depth >= st.depth) { return st; }
    var point = vec3f(0.0, 0.0, 0.0);
    if (isEdge) {
        if abs(dot(edge.a,axis)-select(pa.x,pa.y,d2<d1))>1e-5 { return st; }
        let sp = polyClosestSegments(edge.a, edge.b, s0, s1);
        point = 0.5 * (sp.p + sp.q + n * r);
    } else {
        let ca = polySupportPoint(hull, hi, -n);
        var e = s0;
        if (dot(s1, n) > dot(s0, n)) { e = s1; }
        let cb = e + n * r;
        point = 0.5 * (ca + cb);
    }
    return PolySat(depth, n, point, 1u, 0u, 0u);
}

fn polyHullCapsuleSat(hull: State, hi: Info, s0: vec3f, s1: vec3f, r: f32) -> Contact {
    var st = PolySat(1e30, vec3f(0.0, 0.0, 0.0), vec3f(0.0, 0.0, 0.0), 0u, 0u, 0u);
    let zedge = PolyEdge(vec3f(0.0, 0.0, 0.0), vec3f(0.0, 0.0, 0.0));
    let cnt = hi.geo.z;
    for (var i = 0u; i < cnt; i = i + 1u) {
        let t = polyWorldTri(hull, hi, i);
        let ax = cross(t.b.xyz - t.a.xyz, t.c.xyz - t.a.xyz);
        st = polyHullCapsuleAxis(hull, hi, s0, s1, r, ax, st, zedge, false);
        if (st.sep != 0u) { break; }
    }
    if (st.sep != 0u) { return miss(); }
    let seg = s1 - s0;
    let eca = polyEdgeCount(hi);
    for (var i = 0u; i < eca; i = i + 1u) {
        if (st.sep != 0u) { break; }
        let ea = polyEdge(hull, hi, i);
        let ax = cross(ea.b - ea.a, seg);
        st = polyHullCapsuleAxis(hull, hi, s0, s1, r, ax, st, ea, true);
        if (st.sep != 0u) { break; }
    }
    if (st.sep != 0u || st.hit == 0u) { return miss(); }
    return Contact(st.normal, st.depth, st.point);
}

fn polyHullCapsule(hull: State, hi: Info, cap: State, ci: Info) -> Contact {
    let r = ci.dim.x;
    if (r <= 0.0) { return miss(); }
    let hz = ci.dim.z;
    if (hz <= 1e-6) {
        var si = ci;
        si.geo.x = 0u;
        si.dim.x = r;
        return polyHullSphere(hull, hi, cap, si);
    }
    let axisW = rotate(cap.q, vec3f(0.0, 0.0, 1.0));
    let s0 = cap.p.xyz - axisW * hz;
    let s1 = cap.p.xyz + axisW * hz;
    if (polySegmentIntersectsHull(hull, hi, s0, s1)) {
        return polyHullCapsuleSat(hull, hi, s0, s1, r);
    }
    var bestD2 = 1e30;
    var bestS = s0;
    var bestQ = s0;
    let cnt = hi.geo.z;
    for (var i = 0u; i < cnt; i = i + 1u) {
        let t = polyWorldTri(hull, hi, i);
        let st = polySegTriClosest(s0, s1, t);
        if (st.d2 < bestD2) {
            bestD2 = st.d2;
            bestS = st.s;
            bestQ = st.t;
        }
    }
    let d = sqrt(max(bestD2, 0.0));
    if (d >= r) { return miss(); }
    var n = vec3f(0.0, 1.0, 0.0);
    if (d > 1e-8) { n = (bestQ - bestS) / d; }
    let depth = r - d;
    let point = bestQ + n * (depth * 0.5);
    return Contact(n, depth, point);
}

fn polyFlip(c: Contact) -> Contact {
    if (c.depth <= 0.0) { return c; }
    return Contact(-c.normal, c.depth, c.point);
}
