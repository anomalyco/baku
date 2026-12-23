//! Inline spatial QA: topology, 3D AABB contact-graph connectivity, clearances, scale and framing.
use crate::{Draft, Object, topology};
use anyhow::Result;
use base64::{Engine, engine::general_purpose::STANDARD};
use glam::Vec3;
use serde_json::{Value, json};
use std::collections::{HashSet, VecDeque};

fn round4(v: f32) -> f64 {
    ((f64::from(v)) * 10_000.0).round() / 10_000.0
}

fn world_aabb(obj: &Object) -> Option<(Vec3, Vec3)> {
    if obj.geometry.positions.is_empty() {
        return None;
    }
    let m = obj.transform.matrix();
    let mut lo = Vec3::splat(f32::INFINITY);
    let mut hi = Vec3::splat(f32::NEG_INFINITY);
    for &p in &obj.geometry.positions {
        let w = m.transform_point3(Vec3::from_array(p));
        lo = lo.min(w);
        hi = hi.max(w);
    }
    (lo.is_finite() && hi.is_finite()).then_some((lo, hi))
}

/// Signed axis-aligned box gap: negative = minimum penetration depth, positive = Euclidean distance.
pub(super) fn aabb_gap(a0: Vec3, a1: Vec3, b0: Vec3, b1: Vec3) -> f32 {
    let sep = (a0 - b1).max(b0 - a1);
    let outside = sep.max(Vec3::ZERO);
    if outside.length_squared() > 0. {
        outside.length()
    } else {
        sep.max_element() // <= 0
    }
}

pub(crate) fn inspect_scene(draft: &Draft, opts: &Value) -> Result<Value> {
    let allow_floating: HashSet<&str> = opts["allowFloating"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(Value::as_str)
        .collect();
    let max_pairs = opts["maxPairs"].as_u64().unwrap_or(12) as usize;
    let ground_opt = opts["groundZ"].as_f64().map(|v| v as f32);

    let mut items: Vec<(&Object, Vec3, Vec3)> = Vec::new();
    let mut total_tris = 0usize;
    let mut watertight = 0usize;
    let mut open = Vec::new();
    let mut non_manifold = Vec::new();
    let mut non_watertight = Vec::new();
    let mut default_mat = 0usize;
    let mut scene_lo = Vec3::splat(f32::INFINITY);
    let mut scene_hi = Vec3::splat(f32::NEG_INFINITY);

    for obj in &draft.doc.meshes {
        let rec = crate::studio::named(&draft.doc.studio["objects"], &obj.name);
        if rec.is_some_and(|r| r["studioRig"] == true || r["isDecal"] == true || r["linked"] == false) {
            continue;
        }
        let Some((lo, hi)) = world_aabb(obj) else {
            continue;
        };
        total_tris += obj.geometry.indices.len();
        scene_lo = scene_lo.min(lo);
        scene_hi = scene_hi.max(hi);
        if obj.material.is_none() {
            default_mat += 1;
        }
        if let Ok(rep) = topology::inspect(obj) {
            let wt = rep["watertight"] == true;
            let be = rep["boundary_edges"].as_u64().unwrap_or(0);
            let nm = rep["non_manifold_edges"].as_u64().unwrap_or(0);
            if wt {
                watertight += 1;
            } else {
                let is_cloth = rec.is_some_and(|r| r["isCloth"] == true);
                // Cloth is an open sheet by design: its boundary is not a defect.
                if be > 0 {
                    if !is_cloth {
                        open.push(json!({"name": obj.name, "boundaryEdges": be}));
                    }
                } else if nm == 0 {
                    non_watertight.push(json!({"name": obj.name, "reason": "degenerate, pinched, or inconsistent winding"}));
                }
            }
            if nm > 0 {
                non_manifold.push(json!({"name": obj.name, "nonManifoldEdges": nm}));
            }
        }
        items.push((obj, lo, hi));
    }

    let parts = items.len();
    let mut warnings = Vec::new();
    if parts == 0 {
        return Ok(json!({
            "ok": true,
            "geometryOk": true,
            "parts": 0,
            "watertight": 0,
            "open": [],
            "nonManifold": [],
            "nonWatertight": [],
            "triangles": 0,
            "bbox": null,
            "floating": [],
            "clearances": [],
            "warnings": [{"code": "BA204", "message": "scene has no committed subject parts", "fix": "call .put(\"Name\") on a shape"}]
        }));
    }

    let size = scene_hi - scene_lo;
    let max_dim = size.max_element();
    let ground_z = ground_opt.unwrap_or(scene_lo.z);
    let tol = (max_dim * 0.004).max(0.002);

    // 3D AABB contact-graph BFS rooted at grounded parts (avoids false positives on cantilevered arms/bulbs!).
    let mut grounded = vec![false; parts];
    let mut queue = VecDeque::new();
    for (i, (_, lo, _)) in items.iter().enumerate() {
        if lo.z <= ground_z + tol {
            grounded[i] = true;
            queue.push_back(i);
        }
    }
    while let Some(u) = queue.pop_front() {
        let (_, a0, a1) = items[u];
        for v in 0..parts {
            if grounded[v] {
                continue;
            }
            let (_, b0, b1) = items[v];
            if aabb_gap(a0, a1, b0, b1) <= tol {
                grounded[v] = true;
                queue.push_back(v);
            }
        }
    }
    let mut floating = Vec::new();
    for (i, (obj, lo, _)) in items.iter().enumerate() {
        if !grounded[i] && !allow_floating.contains(obj.name.as_str()) {
            let gap = lo.z - ground_z;
            floating.push(json!({"name": obj.name, "gap_m": round4(gap), "groundZ": round4(ground_z)}));
        }
    }


    // Only report explicit pairs if given; otherwise report up to max_pairs intersecting/near pairs (skip clear!).
    let mut clearances = Vec::new();
    if let Some(pairs) = opts["pairs"].as_array() {
        for pair in pairs {
            if let (Some(a), Some(b)) = (pair[0].as_str(), pair[1].as_str())
                && let (Some((_, a0, a1)), Some((_, b0, b1))) = (
                    items.iter().find(|(o, _, _)| o.name == a),
                    items.iter().find(|(o, _, _)| o.name == b),
                )
            {
                let gap = aabb_gap(*a0, *a1, *b0, *b1);
                let status = if gap < -0.0005 { "intersecting" } else if gap <= 0.0005 { "contact" } else if gap <= 0.005 { "near" } else { "clear" };
                clearances.push(json!({"a": a, "b": b, "gap_m": round4(gap), "status": status}));
            }
        }
    } else if parts <= 120 {
        let mut raw = Vec::new();
        for i in 0..parts {
            for j in (i + 1)..parts {
                let gap = aabb_gap(items[i].1, items[i].2, items[j].1, items[j].2);
                if gap < -0.002 {
                    raw.push((gap, json!({"a": items[i].0.name, "b": items[j].0.name, "gap_m": round4(gap), "status": "intersecting"})));
                }
            }
        }
        raw.sort_by(|a, b| a.0.total_cmp(&b.0));
        clearances = raw.into_iter().take(max_pairs).map(|(_, v)| v).collect();
    }

    if !open.is_empty() {
        warnings.push(json!({"code": "BA504", "message": format!("{} open (non-watertight) part(s)", open.len()), "fix": "use .solidify(t) or check loft caps"}));
    }
    if !floating.is_empty() {
        warnings.push(json!({"code": "BA501", "message": format!("{} disconnected floating part(s)", floating.len()), "fix": "seat with .on(base) or .z0(0)"}));
    }
    if max_dim > 200. || max_dim < 0.0005 {
        warnings.push(json!({"code": "BA505", "message": format!("unusual scene extent {:.4} m (check cm()/mm() units)", max_dim), "fix": "ba.shape uses meters; wrap dimensions in cm() or mm()"}));
    }
    let lights = draft.doc.studio["objects"]
        .as_array()
        .map_or(usize::from(draft.doc.light.is_some()), |arr| {
            arr.iter().filter(|o| o["type"] == "LIGHT" && o["linked"] != false).count()
        });
    let has_sky_world = draft.doc.studio["worlds"]
        .as_array()
        .is_some_and(|ws| {
            ws.iter().any(|w| {
                w["tree"]["nodes"]
                    .as_array()
                    .is_some_and(|ns| ns.iter().any(|n| n["type"] == "ShaderNodeTexSky"))
            })
        });
    if lights == 0 && !has_sky_world {
        warnings.push(json!({"code": "BA506", "message": "scene has no lights", "fix": "call studio(\"product\"), sky(\"nishita\"), or add light(...)"}));
    }
    if !non_watertight.is_empty() {
        warnings.push(json!({"code": "BA504", "message": format!("{} non-watertight part(s) without boundary edges", non_watertight.len()), "fix": "inspect degenerate/sliver triangles or overlapping boolean copies"}));
    }
    let geometry_ok = open.is_empty() && non_manifold.is_empty() && non_watertight.is_empty();
    Ok(json!({
        "ok": geometry_ok,
        "geometryOk": geometry_ok,
        "parts": parts,
        "watertight": watertight,
        "open": open,
        "nonManifold": non_manifold,
        "nonWatertight": non_watertight,
        "triangles": total_tris,
        "defaultMat": default_mat,
        "lights": lights,
        "bbox": {
            "min": [round4(scene_lo.x), round4(scene_lo.y), round4(scene_lo.z)],
            "max": [round4(scene_hi.x), round4(scene_hi.y), round4(scene_hi.z)],
            "size": [round4(size.x), round4(size.y), round4(size.z)],
        },
        "floating": floating,
        "clearances": if opts["pairs"].is_array() { clearances } else { vec![] },
        "warnings": warnings,
    }))
}

pub(crate) fn pair_clearance(draft: &Draft, a: &str, b: &str) -> Result<Value> {
    let find_obj = |name: &str| {
        draft.doc.meshes.iter().find(|o| o.name == name)
    };
    let oa = find_obj(a).ok_or_else(|| {
        let names: Vec<&str> = draft.doc.meshes.iter().map(|o| o.name.as_str()).collect();
        super::diag::unknown("BA202", "part", a, &names, |h| format!("clearance(\"{h}\", \"{b}\")"))
    })?;
    let ob = find_obj(b).ok_or_else(|| {
        let names: Vec<&str> = draft.doc.meshes.iter().map(|o| o.name.as_str()).collect();
        super::diag::unknown("BA202", "part", b, &names, |h| format!("clearance(\"{a}\", \"{h}\")"))
    })?;
    let (a0, a1) = world_aabb(oa).unwrap_or((Vec3::ZERO, Vec3::ZERO));
    let (b0, b1) = world_aabb(ob).unwrap_or((Vec3::ZERO, Vec3::ZERO));
    let gap = aabb_gap(a0, a1, b0, b1);
    let status = if gap < -0.0005 { "intersecting" } else if gap <= 0.0005 { "contact" } else if gap <= 0.005 { "near" } else { "clear" };
    Ok(json!({"a": a, "b": b, "gap_m": round4(gap), "status": status}))
}
/// The evaluated world-space triangles of the scene's meshes, for exact spatial queries:
/// per object whether it is a user part and whether it is watertight, its vertices as
/// little-endian f64 triples and its triangles as little-endian u32 triples, in base64.
/// `names` selects objects, hidden ones included; without it every visible mesh is read.
pub(crate) fn surfaces(draft: &Draft, names: &Value) -> Result<Value> {
    let evaluated = crate::studio::evaluated(&draft.doc)?;
    let wanted: Option<Vec<&str>> = names
        .as_array()
        .map(|list| list.iter().filter_map(Value::as_str).collect());
    let mut found: Vec<(&Object, bool)> = evaluated
        .meshes
        .iter()
        .filter(|obj| wanted.as_ref().is_none_or(|w| w.contains(&obj.name.as_str())))
        .map(|obj| (obj, true))
        .collect();
    // A hidden object is not evaluated; a request that names it still measures its mesh.
    for name in wanted.iter().flatten() {
        if !found.iter().any(|(obj, _)| obj.name == *name)
            && let Some(obj) = draft.doc.meshes.iter().find(|obj| obj.name == *name)
        {
            found.push((obj, false));
        }
    }
    let mut out = Vec::with_capacity(found.len());
    for (obj, visible) in found {
        let rec = crate::studio::named(&draft.doc.studio["objects"], &obj.name);
        let world = obj.transform.matrix().as_dmat4();
        let mut positions = Vec::with_capacity(obj.geometry.positions.len() * 24);
        for &p in &obj.geometry.positions {
            for x in world.transform_point3(Vec3::from_array(p).as_dvec3()).to_array() {
                positions.extend_from_slice(&x.to_le_bytes());
            }
        }
        let mut triangles = Vec::with_capacity(obj.geometry.indices.len() * 12);
        for corner in obj.geometry.indices.iter().flatten() {
            triangles.extend_from_slice(&corner.to_le_bytes());
        }
        out.push(json!({
            "name": obj.name,
            "visible": visible,
            "part": rec.is_none_or(|r| r["studioRig"] != true && r["isDecal"] != true),
            "closed": topology::inspect(obj).is_ok_and(|rep| rep["watertight"] == true),
            "positions": STANDARD.encode(positions),
            "triangles": STANDARD.encode(triangles),
        }));
    }
    Ok(json!(out))
}

// --- Triangle-exact BVH clearance & intersection (R13 Polish 3) ---
#[derive(Clone, Copy)]
struct Tri([Vec3; 3]);

struct BvhNode {
    lo: Vec3,
    hi: Vec3,
    left: u32,
    right: u32,
    start: u32,
    count: u32,
}

struct MeshBvh {
    tris: Vec<Tri>,
    order: Vec<u32>,
    nodes: Vec<BvhNode>,
}

fn tri_aabb(t: &Tri) -> (Vec3, Vec3) {
    (t.0[0].min(t.0[1]).min(t.0[2]), t.0[0].max(t.0[1]).max(t.0[2]))
}

fn aabb_dist2(a0: Vec3, a1: Vec3, b0: Vec3, b1: Vec3) -> f32 {
    let d = (b0 - a1).max(a0 - b1).max(Vec3::ZERO);
    d.length_squared()
}

fn aabb_overlap_eps(a0: Vec3, a1: Vec3, b0: Vec3, b1: Vec3, eps: f32) -> bool {
    a0.x <= b1.x + eps && a1.x + eps >= b0.x
        && a0.y <= b1.y + eps && a1.y + eps >= b0.y
        && a0.z <= b1.z + eps && a1.z + eps >= b0.z
}

impl MeshBvh {
    fn from_object(obj: &Object) -> Self {
        let m = obj.transform.matrix();
        let pts: Vec<Vec3> = obj.geometry.positions.iter().map(|&p| m.transform_point3(Vec3::from_array(p))).collect();
        let mut tris = Vec::with_capacity(obj.geometry.indices.len());
        for &[i0, i1, i2] in &obj.geometry.indices {
            if let (Some(&a), Some(&b), Some(&c)) = (pts.get(i0 as usize), pts.get(i1 as usize), pts.get(i2 as usize)) {
                tris.push(Tri([a, b, c]));
            }
        }
        let mut order: Vec<u32> = (0..tris.len() as u32).collect();
        let mut nodes = Vec::new();
        if !tris.is_empty() {
            Self::build(&tris, &mut order, 0, tris.len(), &mut nodes);
        }
        Self { tris, order, nodes }
    }

    fn build(tris: &[Tri], order: &mut [u32], start: usize, end: usize, nodes: &mut Vec<BvhNode>) -> u32 {
        let mut lo = Vec3::splat(f32::INFINITY);
        let mut hi = Vec3::splat(f32::NEG_INFINITY);
        for &idx in &order[start..end] {
            let (t0, t1) = tri_aabb(&tris[idx as usize]);
            lo = lo.min(t0);
            hi = hi.max(t1);
        }
        let me = nodes.len() as u32;
        nodes.push(BvhNode { lo, hi, left: 0, right: 0, start: start as u32, count: (end - start) as u32 });
        if end - start <= 8 {
            return me;
        }
        let ext = hi - lo;
        let axis = if ext.x >= ext.y && ext.x >= ext.z { 0 } else if ext.y >= ext.z { 1 } else { 2 };
        let mid_v = (lo[axis] + hi[axis]) * 0.5;
        let mut mid = start;
        for i in start..end {
            let t = &tris[order[i] as usize];
            let c = (t.0[0][axis] + t.0[1][axis] + t.0[2][axis]) / 3.0;
            if c < mid_v {
                order.swap(i, mid);
                mid += 1;
            }
        }
        if mid == start || mid == end {
            mid = (start + end) / 2;
        }
        let left = Self::build(tris, order, start, mid, nodes);
        let right = Self::build(tris, order, mid, end, nodes);
        nodes[me as usize].left = left;
        nodes[me as usize].right = right;
        nodes[me as usize].count = 0;
        me
    }
}

fn seg_tri_cross_strict(p0: Vec3, p1: Vec3, t: &Tri, tol: f32) -> bool {
    let d = p1 - p0;
    let d2 = d.length_squared();
    let e1 = t.0[1] - t.0[0];
    let e2 = t.0[2] - t.0[0];
    let n = e1.cross(e2);
    let n2 = n.length_squared();
    if d2 <= 1e-24 || n2 <= 1e-24 { return false; }
    let h = d.cross(e2);
    let a = e1.dot(h);
    // Scale-relative parallelism check (a^2 vs |d|^2 * |n|^2)
    if a * a <= 1e-14 * d2 * n2 { return false; }
    let f = 1.0 / a;
    let s = p0 - t.0[0];
    let u = f * s.dot(h);
    if !(-1e-5..=1.0 + 1e-5).contains(&u) { return false; }
    let q = s.cross(e1);
    let v = f * d.dot(q);
    if v < -1e-5 || u + v > 1.0 + 1e-5 { return false; }
    let r = f * e2.dot(q);
    // Dimensionless interior-crossing check (never divide world-space tol by edge length |d|)
    const R_EPS: f32 = 1e-4;
    if !(r > R_EPS && r < 1.0 - R_EPS) {
        return false;
    }
    if tol > 0.0 {
        let n_unit = n / n2.sqrt();
        let d0 = (p0 - t.0[0]).dot(n_unit).abs();
        let d1 = (p1 - t.0[0]).dot(n_unit).abs();
        return d0 > tol && d1 > tol;
    }
    true
}

fn tri_tri_intersect(a: &Tri, b: &Tri, tol: f32) -> bool {
    for i in 0..3 {
        if seg_tri_cross_strict(a.0[i], a.0[(i + 1) % 3], b, tol) { return true; }
        if seg_tri_cross_strict(b.0[i], b.0[(i + 1) % 3], a, tol) { return true; }
    }
    false
}

fn pt_tri_dist2(p: Vec3, t: &Tri) -> f32 {
    let (a, b, c) = (t.0[0], t.0[1], t.0[2]);
    let ab = b - a;
    let ac = c - a;
    let ap = p - a;
    let d1 = ab.dot(ap);
    let d2 = ac.dot(ap);
    if d1 <= 0.0 && d2 <= 0.0 { return ap.length_squared(); }
    let bp = p - b;
    let d3 = ab.dot(bp);
    let d4 = ac.dot(bp);
    if d3 >= 0.0 && d4 <= d3 { return bp.length_squared(); }
    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        let v = d1 / (d1 - d3);
        return (p - (a + ab * v)).length_squared();
    }
    let cp = p - c;
    let d5 = ab.dot(cp);
    let d6 = ac.dot(cp);
    if d6 >= 0.0 && d5 <= d6 { return cp.length_squared(); }
    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        let w = d2 / (d2 - d6);
        return (p - (a + ac * w)).length_squared();
    }
    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        let w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        return (p - (b + (c - b) * w)).length_squared();
    }
    let denom = 1.0 / (va + vb + vc).max(1e-20);
    let v = vb * denom;
    let w = vc * denom;
    (p - (a + ab * v + ac * w)).length_squared()
}

fn seg_seg_dist2(p1: Vec3, q1: Vec3, p2: Vec3, q2: Vec3) -> f32 {
    let d1 = q1 - p1;
    let d2 = q2 - p2;
    let r = p1 - p2;
    let a = d1.dot(d1);
    let e = d2.dot(d2);
    let f = d2.dot(r);
    let (s, t) = if a <= 1e-20 && e <= 1e-20 {
        (0.0, 0.0)
    } else if a <= 1e-20 {
        (0.0, (f / e).clamp(0.0, 1.0))
    } else {
        let c = d1.dot(r);
        if e <= 1e-20 {
            ((-c / a).clamp(0.0, 1.0), 0.0)
        } else {
            let b = d1.dot(d2);
            let denom = a * e - b * b;
            // Scale-relative collinearity check (denom has units m^4)
            let mut s = if denom > 1e-7 * a * e { ((b * f - c * e) / denom).clamp(0.0, 1.0) } else { 0.0 };
            let mut t = (b * s + f) / e;
            if t < 0.0 { t = 0.0; s = (-c / a).clamp(0.0, 1.0); }
            else if t > 1.0 { t = 1.0; s = ((b - c) / a).clamp(0.0, 1.0); }
            (s, t)
        }
    };
    ((p1 + d1 * s) - (p2 + d2 * t)).length_squared()
}

fn tri_tri_dist2(a: &Tri, b: &Tri) -> (f32, bool) {
    if tri_tri_intersect(a, b, 0.0) { return (0.0, true); }
    let mut best = f32::INFINITY;
    for i in 0..3 {
        best = best.min(pt_tri_dist2(a.0[i], b)).min(pt_tri_dist2(b.0[i], a));
    }
    for i in 0..3 {
        let (a0, a1) = (a.0[i], a.0[(i + 1) % 3]);
        for j in 0..3 {
            best = best.min(seg_seg_dist2(a0, a1, b.0[j], b.0[(j + 1) % 3]));
        }
    }
    (best, false)
}

fn bvh_min_dist2(a: &MeshBvh, b: &MeshBvh) -> (f32, bool) {
    if a.nodes.is_empty() || b.nodes.is_empty() { return (0.0, false); }
    let mut best = f32::INFINITY;
    let mut stack = vec![(0u32, 0u32)];
    while let Some((ia, ib)) = stack.pop() {
        let na = &a.nodes[ia as usize];
        let nb = &b.nodes[ib as usize];
        if aabb_dist2(na.lo, na.hi, nb.lo, nb.hi) >= best { continue; }
        if na.count > 0 && nb.count > 0 {
            for &ta in &a.order[na.start as usize..(na.start + na.count) as usize] {
                let tri_a = &a.tris[ta as usize];
                let (ta0, ta1) = tri_aabb(tri_a);
                for &tb in &b.order[nb.start as usize..(nb.start + nb.count) as usize] {
                    let tri_b = &b.tris[tb as usize];
                    let (tb0, tb1) = tri_aabb(tri_b);
                    if aabb_dist2(ta0, ta1, tb0, tb1) >= best { continue; }
                    let (d2, crossed) = tri_tri_dist2(tri_a, tri_b);
                    if crossed { return (0.0, true); }
                    if d2 < best { best = d2; }
                }
            }
        } else if nb.count > 0 || (na.count == 0 && (na.hi - na.lo).length_squared() >= (nb.hi - nb.lo).length_squared()) {
            let dl = aabb_dist2(a.nodes[na.left as usize].lo, a.nodes[na.left as usize].hi, nb.lo, nb.hi);
            let dr = aabb_dist2(a.nodes[na.right as usize].lo, a.nodes[na.right as usize].hi, nb.lo, nb.hi);
            if dl < dr {
                stack.push((na.right, ib));
                stack.push((na.left, ib));
            } else {
                stack.push((na.left, ib));
                stack.push((na.right, ib));
            }
        } else {
            let dl = aabb_dist2(na.lo, na.hi, b.nodes[nb.left as usize].lo, b.nodes[nb.left as usize].hi);
            let dr = aabb_dist2(na.lo, na.hi, b.nodes[nb.right as usize].lo, b.nodes[nb.right as usize].hi);
            if dl < dr {
                stack.push((ia, nb.right));
                stack.push((ia, nb.left));
            } else {
                stack.push((ia, nb.left));
                stack.push((ia, nb.right));
            }
        }
    }
    (best, false)
}

fn bvh_intersects(a: &MeshBvh, b: &MeshBvh, tol: f32) -> bool {
    if a.nodes.is_empty() || b.nodes.is_empty() { return false; }
    let mut stack = vec![(0u32, 0u32)];
    while let Some((ia, ib)) = stack.pop() {
        let na = &a.nodes[ia as usize];
        let nb = &b.nodes[ib as usize];
        if !aabb_overlap_eps(na.lo, na.hi, nb.lo, nb.hi, 0.0) { continue; }
        if na.count > 0 && nb.count > 0 {
            for &ta in &a.order[na.start as usize..(na.start + na.count) as usize] {
                let tri_a = &a.tris[ta as usize];
                let (ta0, ta1) = tri_aabb(tri_a);
                for &tb in &b.order[nb.start as usize..(nb.start + nb.count) as usize] {
                    let tri_b = &b.tris[tb as usize];
                    let (tb0, tb1) = tri_aabb(tri_b);
                    if !aabb_overlap_eps(ta0, ta1, tb0, tb1, 0.0) { continue; }
                    if tri_tri_intersect(tri_a, tri_b, tol) { return true; }
                }
            }
        } else if nb.count > 0 || (na.count == 0 && (na.hi - na.lo).length_squared() >= (nb.hi - nb.lo).length_squared()) {
            stack.push((na.left, ib));
            stack.push((na.right, ib));
        } else {
            stack.push((ia, nb.left));
            stack.push((ia, nb.right));
        }
    }
    false
}

pub(crate) fn exact_pair_clearance(draft: &Draft, a: &str, b: &str) -> Result<Value> {
    let find_obj = |name: &str| draft.doc.meshes.iter().find(|o| o.name == name);
    let oa = find_obj(a).ok_or_else(|| super::diag::err("BA202", format!("part '{a}' not found"), Some(a), "", None))?;
    let ob = find_obj(b).ok_or_else(|| super::diag::err("BA202", format!("part '{b}' not found"), Some(b), "", None))?;
    let ba = MeshBvh::from_object(oa);
    let bb = MeshBvh::from_object(ob);
    let (d2, hit) = bvh_min_dist2(&ba, &bb);
    let gap = if hit { 0.0 } else { d2.sqrt() };
    let status = if hit { "intersecting" } else if gap <= 0.0002 { "contact" } else if gap <= 0.005 { "near" } else { "clear" };
    Ok(json!({
        "a": a, "b": b, "mode": "exact",
        "gap_m": (gap * 1_000_000.0).round() / 1_000_000.0,
        "gap_mm": (gap * 1000.0 * 1000.0).round() / 1000.0,
        "status": status,
    }))
}

pub(crate) fn exact_overlaps(draft: &Draft, tol: f32) -> Value {
    let items: Vec<(&str, MeshBvh)> = draft
        .doc
        .meshes
        .iter()
        .filter(|o| {
            let rec = crate::studio::named(&draft.doc.studio["objects"], &o.name);
            rec.is_none_or(|r| r["studioRig"] != true && r["isDecal"] != true && r["linked"] != false)
        })
        .map(|o| (o.name.as_str(), MeshBvh::from_object(o)))
        .collect();
    let mut overlaps = Vec::new();
    for i in 0..items.len() {
        for j in (i + 1)..items.len() {
            if bvh_intersects(&items[i].1, &items[j].1, tol.max(0.0)) {
                overlaps.push(json!({ "a": items[i].0, "b": items[j].0 }));
            }
        }
    }
    json!({ "ok": true, "mode": "exact", "count": overlaps.len(), "overlaps": overlaps })
}