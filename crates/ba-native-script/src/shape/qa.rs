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
fn aabb_gap(a0: Vec3, a1: Vec3, b0: Vec3, b1: Vec3) -> f32 {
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