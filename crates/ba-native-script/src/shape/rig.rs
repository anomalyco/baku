//! Skeletal rig validation and vertex-weight computation (auto capsule weights + explicit/region masks).
use super::diag;
use crate::Draft;
use anyhow::{Context, Result, bail, ensure};
use glam::Vec3;
use serde_json::{Value, json};
use std::collections::{HashMap, HashSet};

fn v3(v: &Value) -> Result<Vec3> {
    let a = v.as_array().filter(|a| a.len() == 3).context("expected [x,y,z]")?;
    let x = a[0].as_f64().context("x")? as f32;
    let y = a[1].as_f64().context("y")? as f32;
    let z = a[2].as_f64().context("z")? as f32;
    ensure!(x.is_finite() && y.is_finite() && z.is_finite(), "non-finite bone coordinate");
    Ok(Vec3::new(x, y, z))
}

fn dist_point_segment(p: Vec3, a: Vec3, b: Vec3) -> f32 {
    let ab = b - a;
    let len2 = ab.length_squared();
    if len2 <= 1e-12 {
        return p.distance(a);
    }
    let t = (p - a).dot(ab) / len2;
    let proj = a + ab * t.clamp(0.0, 1.0);
    p.distance(proj)
}

/// Validate bone definitions (unique names, valid parents, acyclic, head != tail) and return topologically ordered bones.
pub(super) fn validate(p: &Value) -> Result<Value> {
    let bones = p["bones"].as_array().context("error[BA301]: rig requires bones array")?;
    ensure!(!bones.is_empty(), "error[BA301]: rig requires at least one bone");
    let mut by_name: HashMap<String, usize> = HashMap::new();
    for (i, b) in bones.iter().enumerate() {
        let name = b["name"].as_str().filter(|s| !s.is_empty()).context("error[BA201]: bone missing name")?;
        ensure!(name.len() < 64, "error[BA201]: bone name '{name}' exceeds 63 chars");
        if by_name.insert(name.to_owned(), i).is_some() {
            bail!("error[BA201]: duplicate bone name '{name}'");
        }
        let h = v3(&b["head"])?;
        let t = v3(&b["tail"])?;
        ensure!(h.distance(t) > 1e-5, "error[BA303]: bone '{name}' has zero length (head == tail)");
    }
    // Check parents exist & no cycle
    let mut state = vec![0u8; bones.len()]; // 0=unvisited, 1=visiting, 2=done
    let mut order = Vec::with_capacity(bones.len());
    fn visit(i: usize, bones: &[Value], by_name: &HashMap<String, usize>, state: &mut [u8], order: &mut Vec<usize>) -> Result<()> {
        if state[i] == 2 { return Ok(()); }
        if state[i] == 1 {
            bail!("error[BA303]: cyclic bone parent chain involving '{}'", bones[i]["name"].as_str().unwrap_or("?"));
        }
        state[i] = 1;
        if let Some(pn) = bones[i]["parent"].as_str().filter(|s| !s.is_empty()) {
            let Some(&pi) = by_name.get(pn) else {
                let cands: Vec<&str> = by_name.keys().map(String::as_str).collect();
                return Err(diag::unknown("BA202", "parent bone", pn, &cands, |_| String::new()));
            };
            visit(pi, bones, by_name, state, order)?;
        }
        state[i] = 2;
        order.push(i);
        Ok(())
    }
    for i in 0..bones.len() {
        visit(i, bones, &by_name, &mut state, &mut order)?;
    }
    let sorted: Vec<Value> = order.into_iter().map(|i| bones[i].clone()).collect();
    Ok(json!({ "ok": true, "bones": sorted }))
}

/// Compute normalized per-vertex bone weights (`"auto"`, single bone name, or explicit `{ Bone: mask }`).
pub(super) fn compute_skin(draft: &Draft, p: &Value) -> Result<Value> {
    let part = p["part"].as_str().context("error[BA301]: skin requires part name")?;
    let obj = draft.doc.meshes.iter().find(|m| m.name == part).ok_or_else(|| {
        diag::err("BA202", format!("part '{part}' not found"), Some(part), "commit part with .put() before .skin()", None)
    })?;
    let bones = p["bones"].as_array().context("error[BA301]: skin requires rig bones")?;
    let groups: Vec<String> = bones.iter().filter_map(|b| b["name"].as_str().map(str::to_owned)).collect();
    let segs: Vec<(Vec3, Vec3)> = bones
        .iter()
        .map(|b| Ok((v3(&b["head"])?, v3(&b["tail"])?)))
        .collect::<Result<_>>()?;
    let g_idx: HashMap<&str, usize> = groups.iter().enumerate().map(|(i, s)| (s.as_str(), i)).collect();
    let m = obj.transform.matrix();
    let verts: Vec<Vec3> = obj.geometry.positions.iter().map(|&pt| m.transform_point3(Vec3::from_array(pt))).collect();
    let mode = &p["mode"];
    let falloff = p["falloff"].as_f64().unwrap_or(2.5).clamp(0.5, 12.0) as f32;
    let max_inf = p["maxInfluences"].as_u64().unwrap_or(4).clamp(1, 16) as usize;

    let mut weights_out: Vec<Vec<[Value; 2]>> = Vec::with_capacity(verts.len());
    if mode.is_null() || mode.as_str() == Some("auto") {
        let mut infl = Vec::with_capacity(segs.len());
        for &pt in &verts {
            infl.clear();
            for (bi, &(a, b)) in segs.iter().enumerate() {
                let d = dist_point_segment(pt, a, b).max(1e-4);
                let w = 1.0 / d.powf(falloff);
                infl.push((bi, w));
            }
            infl.sort_by(|x, y| y.1.total_cmp(&x.1));
            infl.truncate(max_inf);
            let sum: f32 = infl.iter().map(|x| x.1).sum::<f32>().max(1e-12);
            let row = infl.iter().filter(|x| x.1 / sum >= 0.005).map(|&(bi, w)| {
                let wn = ((w / sum) * 10000.0).round() / 10000.0;
                [json!(bi), json!(wn)]
            }).collect();
            weights_out.push(row);
        }
    } else if let Some(bname) = mode.as_str() {
        let Some(&bi) = g_idx.get(bname) else {
            let cands: Vec<&str> = groups.iter().map(String::as_str).collect();
            return Err(diag::unknown("BA202", "bone", bname, &cands, |_| String::new()));
        };
        for _ in &verts {
            weights_out.push(vec![[json!(bi), json!(1.0)]]);
        }
    } else if let Some(map) = mode.as_object() {
        let mut rules: Vec<(usize, Value)> = Vec::new();
        for (bname, spec) in map {
            let Some(&bi) = g_idx.get(bname.as_str()) else {
                let cands: Vec<&str> = groups.iter().map(String::as_str).collect();
                return Err(diag::unknown("BA202", "bone", bname, &cands, |_| String::new()));
            };
            rules.push((bi, spec.clone()));
        }
        let mut idx_sets: Vec<Option<HashSet<usize>>> = rules.iter().map(|(_, s)| {
            s.as_array().map(|arr| arr.iter().filter_map(Value::as_u64).map(|x| x as usize).collect())
        }).collect();
        let _ = &mut idx_sets;
        for (vi, &pt) in verts.iter().enumerate() {
            let mut row_raw: Vec<(usize, f32)> = Vec::new();
            for (ri, (bi, spec)) in rules.iter().enumerate() {
                let w = if let Some(n) = spec.as_f64() {
                    n as f32
                } else if let Some(set) = &idx_sets[ri] {
                    if set.contains(&vi) { 1.0 } else { 0.0 }
                } else if let Some(obj_s) = spec.as_object() {
                    let ok = obj_s.get("xMin").and_then(Value::as_f64).is_none_or(|v| pt.x >= v as f32)
                        && obj_s.get("xMax").and_then(Value::as_f64).is_none_or(|v| pt.x <= v as f32)
                        && obj_s.get("yMin").and_then(Value::as_f64).is_none_or(|v| pt.y >= v as f32)
                        && obj_s.get("yMax").and_then(Value::as_f64).is_none_or(|v| pt.y <= v as f32)
                        && obj_s.get("zMin").and_then(Value::as_f64).is_none_or(|v| pt.z >= v as f32)
                        && obj_s.get("zMax").and_then(Value::as_f64).is_none_or(|v| pt.z <= v as f32);
                    if ok { obj_s.get("weight").and_then(Value::as_f64).unwrap_or(1.0) as f32 } else { 0.0 }
                } else {
                    0.0
                };
                if w > 0.0 { row_raw.push((*bi, w)); }
            }
            let sum: f32 = row_raw.iter().map(|x| x.1).sum::<f32>().max(1e-12);
            let row = row_raw.into_iter().map(|(bi, w)| [json!(bi), json!(((w / sum) * 10000.0).round() / 10000.0)]).collect();
            weights_out.push(row);
        }
    } else {
        bail!("error[BA301]: skin mode must be 'auto', a bone name, or {{ BoneName: mask }}");
    }
    Ok(json!({ "ok": true, "groups": groups, "vertices": verts.len(), "weights": weights_out }))
}