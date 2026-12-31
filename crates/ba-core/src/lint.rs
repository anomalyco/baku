//! Default native scene diagnostics over the evaluated BSG1 snapshot.
//!
//! The result matches the default scene.lint contract: advisory findings,
//! frame list, severity counts and ok=true. Checks use only data carried by
//! the lowered blend scene (UVs, transforms, mesh topology and materials).
use crate::{SceneStore, blend_bridge::load_blend_to_store, scene};
use anyhow::{Context, Result};
use ba_data_abi::scene_graph::{Entity, Id, MaterialGraph, NULL, Snapshot, shader::Value as ShaderValue};
use glam::{DVec2, DVec3};
use serde_json::{Map, Value, json};
use std::collections::BTreeMap;
use std::f64::consts::SQRT_2;
use std::path::Path;

pub fn lint(blend: &Path, options: &Value) -> Result<Value> {
    let empty = ba_data_abi::scene_graph::Scene::default()
        .build()
        .context("build empty native scene")?;
    let mut store = SceneStore::new(empty);
    let loaded = load_blend_to_store(blend, &mut store)
        .with_context(|| format!("load {}", blend.display()))?;
    let snapshot = store
        .pin(loaded.revision)
        .context("missing imported revision")?;
    Ok(analyze(&snapshot, options))
}

struct MeshData {
    name: String,
    points: Vec<DVec3>,
    tris: Vec<[usize; 3]>,
    bounds: (DVec3, DVec3),
    slot_graphs: Vec<Option<MaterialGraph>>,
    tri_material: Vec<u32>,
    uv: Option<Vec<[DVec2; 3]>>,
}

impl MeshData {
    fn triangle(&self, i: usize) -> [DVec3; 3] {
        self.tris[i].map(|j| self.points[j])
    }
}

struct Finding {
    severity: &'static str,
    error: bool,
    value: f64,
    samples: u64,
    details: Map<String, Value>,
}

fn name(s: &Snapshot, e: &Entity) -> String {
    s.bytes(e.name)
        .filter(|b| b.len() >= 8)
        .and_then(|b| {
            let count = u32::from_le_bytes(b[0..4].try_into().ok()?);
            let len = u32::from_le_bytes(b[4..8].try_into().ok()?) as usize;
            (count == 1 && len == b.len() - 8)
                .then(|| std::str::from_utf8(&b[8..]).ok())
                .flatten()
        })
        .filter(|n| !n.is_empty())
        .map(str::to_owned)
        .unwrap_or_else(|| format!("Mesh.{:032x}", u128::from_be_bytes(e.id)))
}

fn transform(t: &[f32; 12], p: [f32; 3]) -> DVec3 {
    let (x, y, z) = (f64::from(p[0]), f64::from(p[1]), f64::from(p[2]));
    DVec3::new(
        f64::from(t[0]) * x + f64::from(t[1]) * y + f64::from(t[2]) * z + f64::from(t[3]),
        f64::from(t[4]) * x + f64::from(t[5]) * y + f64::from(t[6]) * z + f64::from(t[7]),
        f64::from(t[8]) * x + f64::from(t[9]) * y + f64::from(t[10]) * z + f64::from(t[11]),
    )
}

fn uv_nodes(graph: &MaterialGraph) -> (bool, bool) {
    let mut checks = false;
    let mut texture = false;
    for node in graph.nodes.values() {
        match node.ty {
            "image_texture" => {
                checks = true;
                texture = true;
            }
            "noise_texture" => checks = true,
            _ => {}
        }
        if node
            .params
            .values()
            .any(|v| matches!(v, ShaderValue::Asset(h) if *h != NULL))
        {
            texture = true;
        }
    }
    (checks, texture)
}

fn effective_slots(s: &Snapshot, e: &Entity, view_slots: &[Id]) -> Vec<Id> {
    if e.override_slots == NULL {
        view_slots.to_vec()
    } else {
        s.bytes(e.override_slots)
            .map(|b| b.as_chunks::<16>().0.to_vec())
            .unwrap_or_else(|| view_slots.to_vec())
    }
}

fn analyze(s: &Snapshot, options: &Value) -> Value {
    let frame = i64::from(s.root_record().frame);
    let mut findings: BTreeMap<(Vec<String>, &'static str), Finding> = BTreeMap::new();
    let mut meshes = Vec::new();

    for e in scene::entities(s) {
        if e.visibility == 0 || e.geometry == [0; 16] {
            continue;
        }
        let Some(view) = s.mesh_view(e.geometry) else {
            continue;
        };
        let count = view.positions.len().min(view.indices.len());
        if count == 0 {
            continue;
        }
        let points: Vec<_> = (0..view.positions.len())
            .filter_map(|i| view.position(i).map(|p| transform(&e.transform, p)))
            .collect();
        let mut tris = Vec::with_capacity(view.indices.len());
        for i in 0..view.indices.len() {
            let Some(t) = view.triangle(i) else { continue };
            let t = [t[0] as usize, t[1] as usize, t[2] as usize];
            if t[0] < points.len()
                && t[1] < points.len()
                && t[2] < points.len()
                && t[0] != t[1]
                && t[1] != t[2]
                && t[0] != t[2]
            {
                tris.push(t);
            }
        }
        if tris.is_empty() {
            continue;
        }
        let mut lo = DVec3::splat(f64::INFINITY);
        let mut hi = DVec3::splat(f64::NEG_INFINITY);
        for t in &tris {
            for &i in t {
                lo = lo.min(points[i]);
                hi = hi.max(points[i]);
            }
        }
        let slots = effective_slots(s, &e, view.slots);
        let slot_graphs: Vec<_> = slots.iter().map(|id| s.material(*id)).collect();
        let tri_material: Vec<u32> = view
            .tri_material
            .iter()
            .map(|row| u32::from_le_bytes(*row))
            .collect();
        let uv = view.uv.and_then(|raw| {
            if raw.len() != view.indices.len() * 3 {
                return None;
            }
            let mut out = Vec::with_capacity(view.indices.len());
            for tri in 0..view.indices.len() {
                let mut corners = [[0.; 2]; 3];
                for (k, corner) in corners.iter_mut().enumerate() {
                    let row = raw[tri * 3 + k];
                    *corner = [
                        f32::from_le_bytes(row[0..4].try_into().ok()?) as f64,
                        f32::from_le_bytes(row[4..8].try_into().ok()?) as f64,
                    ];
                }
                out.push(corners.map(DVec2::from_array));
            }
            Some(out)
        });
        let mesh = MeshData {
            name: name(s, &e),
            points,
            tris,
            bounds: (lo, hi),
            slot_graphs,
            tri_material,
            uv,
        };
        if options["profile"] != "geometry_only" {
            check_uv(&mesh, &mut findings);
        }
        meshes.push(mesh);
    }

    for i in 0..meshes.len() {
        for j in i + 1..meshes.len() {
            check_pair(&meshes[i], &meshes[j], options, &mut findings);
        }
    }

    let mut want = Vec::new();
    for ((objects, kind), f) in findings {
        let mut row = Map::new();
        for (key, value) in f.details {
            row.insert(key, value);
        }
        let pair = objects.len() == 2;
        let uv_kind = kind.starts_with("uv_");
        row.insert("kind".into(), json!(kind));
        row.insert("objects".into(), json!(&objects));
        row.insert("severity".into(), json!(f.severity));
        row.insert("frame".into(), json!(frame));
        row.insert("first_frame".into(), json!(frame));
        row.insert("last_frame".into(), json!(frame));
        row.insert("frames_affected".into(), json!(1));
        if pair && !uv_kind {
            row.insert("motion".into(), json!("static"));
        } else if uv_kind && kind != "uv_missing" {
            row.insert("triangle_samples".into(), json!(f.samples));
        }
        want.push((f.error, f.value, objects, kind, Value::Object(row)));
    }
    want.sort_by(|a, b| {
        b.0.cmp(&a.0)
            .then_with(|| b.1.total_cmp(&a.1))
            .then_with(|| a.2.cmp(&b.2))
            .then_with(|| a.3.cmp(b.3))
    });
    let mut rows: Vec<_> = want.into_iter().map(|v| v.4).collect();
    let errors = rows.iter().filter(|r| r["severity"] == "error").count();
    let warnings = rows.len() - errors;
    rows.truncate(options["top"].as_u64().unwrap_or(20) as usize);
    let ok = match options["fail_on"].as_str() {
        Some("warning") => errors + warnings == 0,
        Some("error") => errors == 0,
        _ => true,
    };
    json!({
        "ok": ok,
        "errors": errors,
        "warnings": warnings,
        "frames": [frame],
        "findings": rows,
    })
}

fn record(
    map: &mut BTreeMap<(Vec<String>, &'static str), Finding>,
    objects: Vec<String>,
    kind: &'static str,
    severity: &'static str,
    error: bool,
    value: f64,
    details: Value,
) {
    let samples = 1;
    let key = (objects, kind);
    let details = details.as_object().cloned().unwrap_or_default();
    map.entry(key)
        .and_modify(|f| {
            f.samples += samples;
            if value > f.value || (error && !f.error) {
                f.value = value;
                f.error = error;
                f.severity = severity;
                f.details = details.clone();
            }
        })
        .or_insert(Finding {
            severity,
            error,
            value,
            samples,
            details,
        });
}

fn check_uv(mesh: &MeshData, findings: &mut BTreeMap<(Vec<String>, &'static str), Finding>) {
    let slot_check: Vec<bool> = mesh
        .slot_graphs
        .iter()
        .map(|g| g.as_ref().is_none_or(|g| uv_nodes(g).0))
        .collect();
    let needs_uv = mesh.slot_graphs.iter().flatten().any(|g| uv_nodes(g).1);
    let checked = |i: usize| -> bool {
        mesh.tri_material
            .get(i)
            .and_then(|m| slot_check.get(*m as usize))
            .copied()
            .unwrap_or(true)
    };
    let Some(uv) = &mesh.uv else {
        if needs_uv {
            record(
                findings,
                vec![mesh.name.clone()],
                "uv_missing",
                "error",
                true,
                1.,
                json!({
                    "message": format!("Mesh {:?} uses an image texture but has no UV map.", mesh.name),
                    "fix_hint": format!("Unwrap {} or add the UV map its material reads.", mesh.name),
                }),
            );
        }
        return;
    };
    let mut metrics: Vec<Option<(f64, f64)>> = vec![None; mesh.tris.len()];
    let mut groups: BTreeMap<u32, Vec<f64>> = BTreeMap::new();
    for (i, metric) in metrics.iter_mut().enumerate() {
        if !checked(i) {
            continue;
        }
        let tri = mesh.triangle(i);
        let corner_uv = uv.get(i).copied().unwrap_or([DVec2::ZERO; 3]);
        if tri.iter().any(|v| !v.is_finite()) || corner_uv.iter().any(|v| !v.is_finite()) {
            continue;
        }
        let Some((ratio, signed)) = uv_metric(tri, corner_uv) else {
            continue;
        };
        *metric = Some((ratio, signed));
        if signed.abs() > 0. {
            groups
                .entry(mesh.tri_material.get(i).copied().unwrap_or(0))
                .or_default()
                .push(signed.abs());
        }
    }
    let medians: BTreeMap<u32, f64> = groups
        .into_iter()
        .map(|(slot, mut values)| {
            let n = values.len();
            if n == 0 {
                (slot, 0.)
            } else {
                let (lower, mid, _) = values.select_nth_unstable_by(n / 2, f64::total_cmp);
                let left = if n % 2 == 0 {
                    *lower.iter().max_by(|a, b| a.total_cmp(b)).unwrap()
                } else {
                    *mid
                };
                (slot, (left + *mid) * 0.5)
            }
        })
        .collect();
    for (i, metric) in metrics.into_iter().enumerate() {
        let Some((ratio, signed)) = metric else {
            continue;
        };
        let mut push =
            |kind: &'static str, severity: &'static str, error: bool, value: f64, extra: Value| {
                let mut details = Map::new();
                details.insert("triangle".into(), json!(i));
                if let Some(obj) = extra.as_object() {
                    details.extend(obj.clone());
                }
                details.insert(
                    "message".into(),
                    json!(format!(
                        "Mesh {:?}: {} on triangle {}.",
                        mesh.name,
                        kind.replace('_', " "),
                        i
                    )),
                );
                details.insert(
                    "fix_hint".into(),
                    json!(format!(
                        "Inspect and repair the UV layout of {}.",
                        mesh.name
                    )),
                );
                record(
                    findings,
                    vec![mesh.name.clone()],
                    kind,
                    severity,
                    error,
                    value,
                    Value::Object(details),
                );
            };
        if signed.abs() == 0. {
            push("uv_collapsed", "error", true, 1., json!({}));
            continue;
        }
        if signed < 0. {
            push("uv_flipped", "warning", false, 1., json!({}));
        }
        let above = |value: f64, limit: f64| value - limit > 32. * f64::EPSILON;
        if above(ratio, 1.5) {
            let error = above(ratio, 2.5);
            push(
                "uv_anisotropy",
                if error { "error" } else { "warning" },
                error,
                ratio,
                json!({"ratio": ratio}),
            );
        }
        let slot = mesh.tri_material.get(i).copied().unwrap_or(0);
        let median = medians.get(&slot).copied().unwrap_or(0.);
        if median > 0. {
            let density = signed.abs();
            let deviation = if density >= median {
                density / median
            } else {
                median / density
            };
            if above(deviation, SQRT_2) {
                let error = above(deviation, 2.);
                push(
                    "uv_density",
                    if error { "error" } else { "warning" },
                    error,
                    deviation,
                    json!({"ratio": deviation}),
                );
            }
        }
    }
}

fn uv_metric(tri: [DVec3; 3], uv: [DVec2; 3]) -> Option<(f64, f64)> {
    let a = tri[1] - tri[0];
    let b = tri[2] - tri[0];
    let n = a.cross(b);
    let area = n.length();
    if !area.is_finite() || area == 0. {
        return None;
    }
    let du = uv[1] - uv[0];
    let eu = uv[2] - uv[0];
    let len = a.length();
    if !len.is_finite() || len == 0. {
        return None;
    }
    let dot = a.dot(b);
    let (x, y) = (du.x / len, du.y / len);
    let s = (eu.x * len - x * dot) / area;
    let t = (eu.y * len - y * dot) / area;
    let det = (du.x * eu.y - du.y * eu.x) / area;
    let trace = (x * x + y * y) + (s * s + t * t);
    let disc = (trace * trace - 4. * det * det).max(0.).sqrt();
    let ratio = (trace + disc) * 0.5 / det.abs();
    let density = det.abs().sqrt().copysign(det);
    density.is_finite().then_some((ratio, density))
}

fn min_max(a: (DVec3, DVec3), b: (DVec3, DVec3)) -> bool {
    a.0.x <= b.1.x
        && a.1.x >= b.0.x
        && a.0.y <= b.1.y
        && a.1.y >= b.0.y
        && a.0.z <= b.1.z
        && a.1.z >= b.0.z
}

fn overlap(a: (DVec3, DVec3), b: (DVec3, DVec3)) -> Option<DVec3> {
    min_max(a, b).then(|| a.1.min(b.1) - a.0.max(b.0))
}

fn segment_triangle(p: DVec3, q: DVec3, tri: [DVec3; 3]) -> bool {
    const EPS: f64 = 1e-9;
    let e1 = tri[1] - tri[0];
    let e2 = tri[2] - tri[0];
    let dir = q - p;
    let h = dir.cross(e2);
    let det = e1.dot(h);
    if det.abs() < 1e-14 {
        return false;
    }
    let inv = 1. / det;
    let s = p - tri[0];
    let u = inv * s.dot(h);
    if !(-EPS..=1. + EPS).contains(&u) {
        return false;
    }
    let qvec = s.cross(e1);
    let v = inv * dir.dot(qvec);
    if v < -EPS || u + v > 1. + EPS {
        return false;
    }
    let t = inv * e2.dot(qvec);
    t > EPS && t < 1. - EPS
}

fn triangles_intersect(a: [DVec3; 3], b: [DVec3; 3]) -> bool {
    for i in 0..3 {
        if segment_triangle(a[i], a[(i + 1) % 3], b) || segment_triangle(b[i], b[(i + 1) % 3], a) {
            return true;
        }
    }
    false
}

fn point_in_mesh(p: DVec3, tris: &[[DVec3; 3]]) -> bool {
    let mut angle = 0.;
    for &tri in tris {
        let a = tri[0] - p;
        let b = tri[1] - p;
        let c = tri[2] - p;
        let la = a.length();
        let lb = b.length();
        let lc = c.length();
        if la == 0. || lb == 0. || lc == 0. {
            continue;
        }
        let denom = la * lb * lc + a.dot(b) * lc + b.dot(c) * la + c.dot(a) * lb;
        angle += 2. * a.dot(b.cross(c)).atan2(denom);
    }
    angle.abs() > 2. * std::f64::consts::PI
}

fn check_pair(
    a: &MeshData,
    b: &MeshData,
    options: &Value,
    findings: &mut BTreeMap<(Vec<String>, &'static str), Finding>,
) {
    let gap = options["near_gap_mm"].as_f64().unwrap_or(10.) / 1000.;
    let extent = overlap(a.bounds, b.bounds);
    if extent.is_none() && distance(a.bounds, b.bounds) > gap {
        return;
    }
    let overlap_extent = extent.unwrap_or_default();
    let mut left: Vec<_> = (0..a.tris.len()).map(|i| a.triangle(i)).collect();
    let mut right: Vec<_> = (0..b.tris.len()).map(|i| b.triangle(i)).collect();
    let mut closest = Closest {
        distance: gap,
        a: DVec3::ZERO,
        b: DVec3::ZERO,
    };
    let crossings = crossings(&mut left, &mut right, &mut closest);
    let names = vec![a.name.clone(), b.name.clone()];
    if crossings == 0 && closest.distance > 0. && closest.a != closest.b {
        let mm = closest.distance * 1000.;
        record(
            findings,
            names,
            "near_gap",
            "warning",
            false,
            mm,
            json!({
                "gap_mm":mm,"a":a.name,"b":b.name,"closest_a":closest.a.to_array(),"closest_b":closest.b.to_array(),
                "message":format!("{} and {} have a {mm:.4} mm gap.",a.name,b.name),
                "fix_hint":format!("Close the {mm:.4} mm gap between {} and {}, or allowlist this pair.",a.name,b.name)
            }),
        );
        return;
    }
    if extent.is_none() || options["include_static"] != true {
        return;
    }
    if crossings > 0 {
        record(
            findings,
            names,
            "intersection",
            "error",
            true,
            overlap_extent.min_element(),
            json!({
                "intersecting_tris": crossings,
                "message": format!("Parts {:?} and {:?} intersect ({} triangle crossings).", a.name, b.name, crossings),
                "fix_hint": format!("Move {} and {} apart or boolean union them.", a.name, b.name),
            }),
        );
        return;
    }
    // A bounding-box center may lie in a hole or inside a much smaller
    // concentric object. Test a surface point after rejecting crossings.
    let inside = |small: &MeshData, big: &MeshData, tris: &[[DVec3; 3]]| {
        small.bounds.0.cmpge(big.bounds.0).all()
            && small.bounds.1.cmple(big.bounds.1).all()
            && point_in_mesh(small.triangle(0)[0], tris)
    };
    let a_in_b = inside(a, b, &right);
    let b_in_a = inside(b, a, &left);
    if a_in_b || b_in_a {
        record(
            findings,
            names,
            "containment",
            "error",
            true,
            overlap_extent.min_element(),
            json!({
                "intersecting_tris":0,"a_in_b":a_in_b,"b_in_a":b_in_a,
                "message": format!("One of {:?} and {:?} encloses the other.", a.name, b.name),
                "fix_hint": "Separate the solids or cut out the inner object."
            }),
        );
    }
}

type Triangle = [DVec3; 3];

fn bounds(tris: &[Triangle]) -> (DVec3, DVec3) {
    tris.iter().flatten().fold(
        (DVec3::splat(f64::INFINITY), DVec3::splat(f64::NEG_INFINITY)),
        |(lo, hi), &p| (lo.min(p), hi.max(p)),
    )
}

fn distance(a: (DVec3, DVec3), b: (DVec3, DVec3)) -> f64 {
    (a.0.max(b.0) - a.1.min(b.1)).max(DVec3::ZERO).length()
}

struct Closest {
    distance: f64,
    a: DVec3,
    b: DVec3,
}

impl Closest {
    fn consider(&mut self, a: DVec3, b: DVec3) {
        let d = a.distance(b);
        if d <= self.distance {
            *self = Self { distance: d, a, b };
        }
    }

    fn pair(&mut self, a: Triangle, b: Triangle) {
        // Minimum distance between disjoint triangles is attained by
        // a vertex/face or edge/edge pair, including parallel edges.
        for i in 0..3 {
            if let Some(q) = project(a[i], b) {
                self.consider(a[i], q)
            }
            if let Some(p) = project(b[i], a) {
                self.consider(p, b[i])
            }
            for j in 0..3 {
                let (p, q) = (a[i], b[j]);
                let (u, v) = (a[(i + 1) % 3] - p, b[(j + 1) % 3] - q);
                let (uu, vv, uv) = (u.dot(u), v.dot(v), u.dot(v));
                let (ur, vr) = (u.dot(p - q), v.dot(p - q));
                if uu > 0. {
                    self.consider(p + (-ur / uu).clamp(0., 1.) * u, q);
                }
                if vv > 0. {
                    self.consider(p, q + (vr / vv).clamp(0., 1.) * v);
                }
                let det = uu * vv - uv * uv;
                if det > 0. {
                    let t = (uv * vr - vv * ur) / det;
                    let s = (uu * vr - uv * ur) / det;
                    if (0.0..=1.).contains(&t) && (0.0..=1.).contains(&s) {
                        self.consider(p + t * u, q + s * v);
                    }
                }
            }
        }
    }
}

fn project(p: DVec3, [a, b, c]: Triangle) -> Option<DVec3> {
    let n = (b - a).cross(c - a).try_normalize()?;
    let q = p - n * (p - a).dot(n);
    [(a, b), (b, c), (c, a)]
        .iter()
        .all(|&(x, y)| (y - x).cross(q - x).dot(n) >= 0.)
        .then_some(q)
}

// Median split of the larger set; preserve operand order for closest_a/b.
fn crossings(a: &mut [Triangle], b: &mut [Triangle], best: &mut Closest) -> usize {
    let (left, right) = (bounds(a), bounds(b));
    if distance(left, right) > best.distance {
        return 0;
    }
    if a.len().max(b.len()) <= 6 {
        let mut count = 0;
        for &ta in a.iter() {
            for &tb in b.iter() {
                if triangles_intersect(ta, tb) {
                    count += 1;
                    best.distance = 0.;
                } else if best.distance > 0. {
                    best.pair(ta, tb);
                }
            }
        }
        return count;
    }
    if a.len() >= b.len() {
        let (lo, hi) = split(a, left);
        crossings(lo, b, best) + crossings(hi, b, best)
    } else {
        let (lo, hi) = split(b, right);
        crossings(a, lo, best) + crossings(a, hi, best)
    }
}

fn split(tris: &mut [Triangle], extent: (DVec3, DVec3)) -> (&mut [Triangle], &mut [Triangle]) {
    let axis = (extent.1 - extent.0).max_position();
    let center = |t: &Triangle| t[0][axis] + t[1][axis] + t[2][axis];
    let mid = tris.len() / 2;
    tris.select_nth_unstable_by(mid, |x, y| center(x).total_cmp(&center(y)));
    tris.split_at_mut(mid)
}
