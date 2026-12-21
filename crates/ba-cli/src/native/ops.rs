//! Native session operations for `ba-cli` / `ba-mcp` `ba_call` so QA, inspection,
//! snapshots, contact sheets, asset import, and GPU physics run directly on the
//! `ba-core` native session directory without promoting to `ba-daemon`.
use super::{script, warm, write_atomic};
use anyhow::{Context, Result, bail, ensure};
use serde_json::{Map, Value, json};
use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

fn confine_write_path(root: &Path, target: &Path) -> Result<PathBuf> {
    let base = fs::canonicalize(root)
        .with_context(|| format!("invalid root '{}'", root.display()))?;
    let cand = if target.is_absolute() { target.to_path_buf() } else { base.join(target) };
    let parent = cand.parent().context("output path missing parent directory")?;
    let canon_parent = fs::canonicalize(parent)
        .with_context(|| format!("output parent directory missing for '{}'", target.display()))?;
    ensure!(canon_parent.starts_with(&base), "output path '{}' escapes root '{}'", target.display(), base.display());
    let file_name = cand.file_name().context("output path missing filename")?;
    let resolved = canon_parent.join(file_name);
    match fs::symlink_metadata(&resolved) {
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(resolved),
        Err(e) => Err(e.into()),
        Ok(_) => {
            let canon = fs::canonicalize(&resolved)
                .with_context(|| format!("cannot resolve output path '{}'", target.display()))?;
            ensure!(canon.starts_with(&base), "output symlink '{}' escapes root '{}'", target.display(), base.display());
            Ok(canon)
        }
    }
}

fn cwd_root(p: &Value) -> Result<PathBuf> {
    if let Some(r) = p.get("root").and_then(Value::as_str).filter(|s| !s.is_empty()) {
        Ok(PathBuf::from(r))
    } else {
        Ok(std::env::current_dir()?)
    }
}

fn eval_js(dir: &Path, code: &str, params: Value, root: Option<&Path>) -> Result<Value> {
    let mut req = json!({ "code": code, "params": params });
    if let Some(r) = root {
        req["root"] = json!(r);
    }
    let out = script::run(dir, &req)?;
    Ok(out["result"].clone())
}

fn validate_snap_name(name: &str) -> Result<&str> {
    let n = name.trim();
    ensure!(
        !n.is_empty()
            && n.len() <= 64
            && n.chars().all(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '-')),
        "error[BA201]: snapshot name must be 1..64 ASCII letters, digits, '_' or '-'"
    );
    Ok(n)
}

fn scene_summary(dir: &Path) -> Result<Value> {
    eval_js(
        dir,
        r#"
        const parts = ba.shape.doc.list();
        const out = {};
        for (const p of parts) {
            let st = null;
            try { st = ba.shape.doc.toShape(p.name).stats(); } catch (_) {}
            out[p.name] = {
                mat: p.mat ?? null,
                visible: p.visible !== false,
                bbox: p.bbox ?? null,
                vertices: st?.vertices ?? 0,
                triangles: st?.triangles ?? 0,
            };
        }
        return { parts: out, info: ba.shape.doc.info() };
        "#,
        json!({}),
        None,
    )
}

pub(super) fn dispatch(dir: &Path, cmd: &str, p: &Value) -> Result<Value> {
    let root = cwd_root(p)?;
    match cmd {
        "scene.inspect" => {
            let summary = scene_summary(dir)?;
            let mut objects = Vec::new();
            if let Some(map) = summary["parts"].as_object() {
                for (name, rec) in map {
                    objects.push(json!({
                        "name": name,
                        "type": "MESH",
                        "material": rec["mat"],
                        "visible": rec["visible"],
                        "vertices": rec["vertices"],
                        "triangles": rec["triangles"],
                        "bbox": rec["bbox"],
                    }));
                }
            }
            let cams = eval_js(
                dir,
                r#"return Array.from(C.scene.objects).filter(o=>o.type==="CAMERA").map(o=>({name:o.name,location:Array.from(o.location),lens:o.data?.lens??50}));"#,
                json!({}),
                None,
            )?;
            let lights = eval_js(
                dir,
                r#"return Array.from(C.scene.objects).filter(o=>o.type==="LIGHT").map(o=>({name:o.name,kind:o.data?.type??"POINT",energy:o.data?.energy??0}));"#,
                json!({}),
                None,
            )?;
            Ok(json!({
                "ok": true,
                "engine": "ba-core",
                "object_count": objects.len(),
                "objects": objects,
                "cameras": cams,
                "lights": lights,
                "info": summary["info"],
            }))
        }
        "scene.object_inspect" => {
            let name = p["name"]
                .as_str()
                .or_else(|| p["object"].as_str())
                .context("scene.object_inspect requires 'name' or 'object'")?;
            let res = eval_js(
                dir,
                r#"
                const n = params.name;
                const obj = Array.from(C.scene.objects).find(o => o.name === n);
                if (!obj) return { found: false };
                let bbox = null, stats = null;
                if (obj.type === "MESH") {
                    try { bbox = ba.shape.doc.bounds([n]); } catch (_) {}
                    try { stats = ba.shape.doc.toShape(n).stats(); } catch (_) {}
                }
                return {
                    found: true,
                    name: obj.name,
                    type: obj.type,
                    location: Array.from(obj.location ?? [0,0,0]),
                    rotation: Array.from(obj.rotation_euler ?? [0,0,0]),
                    scale: Array.from(obj.scale ?? [1,1,1]),
                    material: obj.material_slots?.[0]?.material?.name ?? null,
                    bbox,
                    stats,
                };
                "#,
                json!({ "name": name }),
                None,
            )?;
            ensure!(res["found"] == true, "error[BA202]: object '{name}' not found");
            Ok(res)
        }
        "scene.validate" => {
            let qa = eval_js(dir, "return { qa: ba.shape.qa(), info: ba.shape.doc.info() };", json!({}), None)?;
            let ok = qa["qa"]["geometryOk"].as_bool().unwrap_or(true);
            Ok(json!({
                "ok": true,
                "valid": ok,
                "engine": "ba-core",
                "qa": qa["qa"],
                "info": qa["info"],
            }))
        }
        "scene.overlaps" => {
            let tol = p["tolerance"].as_f64().unwrap_or(0.0005);
            let res = eval_js(
                dir,
                r#"
                const tol = params.tol;
                const parts = ba.shape.doc.list().filter(x => x.visible !== false && x.bbox);
                const overlaps = [];
                for (let i = 0; i < parts.length; i++) {
                    const a = parts[i], am = a.bbox.min, ax = a.bbox.max;
                    for (let j = i + 1; j < parts.length; j++) {
                        const b = parts[j], bm = b.bbox.min, bx = b.bbox.max;
                        const ox = Math.min(ax[0], bx[0]) - Math.max(am[0], bm[0]);
                        const oy = Math.min(ax[1], bx[1]) - Math.max(am[1], bm[1]);
                        const oz = Math.min(ax[2], bx[2]) - Math.max(am[2], bm[2]);
                        const pen = Math.min(ox, oy, oz);
                        if (pen > tol) {
                            overlaps.push({ a: a.name, b: b.name, penetration_m: Math.round(pen * 1e6) / 1e6, penetration_mm: Math.round(pen * 1e5) / 1e2 });
                        }
                    }
                }
                overlaps.sort((x, y) => y.penetration_m - x.penetration_m);
                return { ok: true, mode: "aabb", count: overlaps.length, overlaps };
                "#,
                json!({ "tol": tol }),
                None,
            )?;
            Ok(res)
        }
        "spatial.clearance" => {
            if let Some(pairs) = p.get("pairs").and_then(Value::as_array) {
                return eval_js(
                    dir,
                    r#"
                    const out = [];
                    for (const pr of params.pairs) {
                        const a = Array.isArray(pr) ? pr[0] : (pr.a ?? pr.object_a ?? pr.from);
                        const b = Array.isArray(pr) ? pr[1] : (pr.b ?? pr.object_b ?? pr.to);
                        const r = ba.shape.clearance(a, b);
                        out.push({ ...r, gap_mm: Math.round((r.gap_m ?? 0) * 1000 * 1000) / 1000 });
                    }
                    return { ok: true, count: out.length, pairs: out };
                    "#,
                    json!({ "pairs": pairs }),
                    None,
                );
            }
            let a = p["a"].as_str().or_else(|| p["object_a"].as_str()).or_else(|| p["from"].as_str())
                .context("spatial.clearance requires 'a' and 'b' (or 'pairs')")?;
            let b = p["b"].as_str().or_else(|| p["object_b"].as_str()).or_else(|| p["to"].as_str())
                .context("spatial.clearance requires 'a' and 'b' (or 'pairs')")?;
            eval_js(
                dir,
                "const r = ba.shape.clearance(params.a, params.b); return { ...r, gap_mm: Math.round((r.gap_m ?? 0) * 1000 * 1000) / 1000 };",
                json!({ "a": a, "b": b }),
                None,
            )
        }
        "mesh.compare" => {
            let a = p["a"].as_str().or_else(|| p["object_a"].as_str()).or_else(|| p["source"].as_str())
                .context("mesh.compare requires 'a' and 'b'")?;
            let b = p["b"].as_str().or_else(|| p["object_b"].as_str()).or_else(|| p["target"].as_str())
                .context("mesh.compare requires 'a' and 'b'")?;
            eval_js(dir, "return ba.shape.compare(params.a, params.b);", json!({ "a": a, "b": b }), None)
        }
        "camera.fit" => {
            let target = p.get("target").or_else(|| p.get("objects")).cloned().unwrap_or_else(|| json!("all"));
            let opts = p.clone();
            eval_js(
                dir,
                r#"
                const { target, ...opts } = params;
                ba.shape.frame(target ?? "all", opts);
                return { ok: true, camera: ba.shape.doc.info().camera };
                "#,
                json!({ "target": target, "azimuth": opts["azimuth"], "elevation": opts["elevation"], "fill": opts["fill"], "fov": opts["fov"], "view": opts["view"], "dof": opts["dof"] }),
                None,
            )
        }
        "camera.project" => {
            let pt = p["point"].as_array().filter(|a| a.len() == 3).context("camera.project requires 'point': [x,y,z]")?;
            eval_js(
                dir,
                r#"
                const camName = params.camera ?? C.scene.camera?.name;
                const cam = Array.from(C.scene.objects).find(o => o.name === camName);
                if (!cam) throw new Error("no active camera");
                const [px, py, pz] = params.point;
                const [cx, cy, cz] = cam.location;
                const [rx, ry, rz] = cam.rotation_euler ?? [0, 0, 0];
                const dx = px - cx, dy = py - cy, dz = pz - cz;
                const sx = Math.sin(rx), cxr = Math.cos(rx), sy = Math.sin(ry), cyr = Math.cos(ry), sz = Math.sin(rz), czr = Math.cos(rz);
                // Inverse ZYX rotation to camera local (forward = -Z, up = +Y, right = +X)
                const x1 = czr * dx + sz * dy, y1 = -sz * dx + czr * dy, z1 = dz;
                const x2 = cyr * x1 - sy * z1, y2 = y1, z2 = sy * x1 + cyr * z1;
                const lx = x2, ly = cxr * y2 + sx * z2, lz = -sx * y2 + cxr * z2;
                const w = C.scene.render.resolution_x, h = C.scene.render.resolution_y;
                const lens = cam.data?.lens ?? 50;
                const sensor = cam.data?.sensor_width ?? 36;
                const [sw, sh] = w >= h ? [sensor, sensor * (h / Math.max(1, w))] : [sensor * (w / Math.max(1, h)), sensor];
                const depth = -lz;
                const u = 0.5 + (lx / Math.max(1e-6, depth)) * (lens / sw);
                const v = 0.5 + (ly / Math.max(1e-6, depth)) * (lens / sh);
                return { ok: true, in_front: depth > 0, in_frame: depth > 0 && u >= 0 && u <= 1 && v >= 0 && v <= 1, u, v, x_px: u * w, y_px: (1 - v) * h, depth };
                "#,
                json!({ "point": pt, "camera": p["camera"] }),
                None,
            )
        }
        "snapshot.save" => {
            let name = validate_snap_name(p["name"].as_str().context("snapshot.save requires 'name'")?)?;
            let snap_dir = dir.join("snapshots");
            fs::create_dir_all(&snap_dir)?;
            let bin = dir.join("scene.bin");
            let snap_bin = snap_dir.join(format!("{name}.bin"));
            if bin.is_file() {
                write_atomic(&snap_bin, &fs::read(&bin)?)?;
            } else if snap_bin.try_exists()? {
                fs::remove_file(&snap_bin)?;
            }
            let summary = scene_summary(dir)?;
            write_atomic(&snap_dir.join(format!("{name}.json")), &serde_json::to_vec(&summary)?)?;
            Ok(json!({ "ok": true, "engine": "ba-core", "name": name, "parts": summary["parts"].as_object().map_or(0, Map::len) }))
        }
        "snapshot.list" => {
            let snap_dir = dir.join("snapshots");
            let mut names = Vec::new();
            if snap_dir.is_dir() {
                for e in fs::read_dir(&snap_dir)?.flatten() {
                    if let Some(stem) = e.path().file_stem().and_then(|s| s.to_str())
                        && e.path().extension().and_then(|s| s.to_str()) == Some("json")
                    {
                        names.push(stem.to_owned());
                    }
                }
            }
            names.sort();
            Ok(json!({ "ok": true, "snapshots": names }))
        }
        "snapshot.diff" => {
            let snap_dir = dir.join("snapshots");
            let from_name = p["from"].as_str().or_else(|| p["name"].as_str()).context("snapshot.diff requires 'name' or 'from'")?;
            let from_path = snap_dir.join(format!("{}.json", validate_snap_name(from_name)?));
            ensure!(from_path.is_file(), "error[BA202]: snapshot '{from_name}' not found");
            let from_val: Value = serde_json::from_slice(&fs::read(from_path)?)?;
            let to_val: Value = if let Some(to_name) = p["to"].as_str() {
                let tp = snap_dir.join(format!("{}.json", validate_snap_name(to_name)?));
                ensure!(tp.is_file(), "error[BA202]: snapshot '{to_name}' not found");
                serde_json::from_slice(&fs::read(tp)?)?
            } else {
                scene_summary(dir)?
            };
            let empty = Map::new();
            let a: BTreeMap<&String, &Value> = from_val["parts"].as_object().unwrap_or(&empty).iter().collect();
            let b: BTreeMap<&String, &Value> = to_val["parts"].as_object().unwrap_or(&empty).iter().collect();
            let mut added = Vec::new();
            let mut removed = Vec::new();
            let mut changed = Vec::new();
            let mut unchanged = 0usize;
            for (k, vb) in &b {
                match a.get(k) {
                    None => added.push((*k).clone()),
                    Some(va) if va != vb => changed.push((*k).clone()),
                    Some(_) => unchanged += 1,
                }
            }
            for k in a.keys() {
                if !b.contains_key(k) {
                    removed.push((*k).clone());
                }
            }
            let mut info_changed = Map::new();
            let ia = from_val["info"].as_object().unwrap_or(&empty);
            let ib = to_val["info"].as_object().unwrap_or(&empty);
            for (k, vb) in ib {
                if ia.get(k) != Some(vb) {
                    info_changed.insert(k.clone(), json!({ "from": ia.get(k).cloned().unwrap_or(Value::Null), "to": vb }));
                }
            }
            for (k, va) in ia {
                if !ib.contains_key(k) {
                    info_changed.insert(k.clone(), json!({ "from": va, "to": Value::Null }));
                }
            }
            Ok(json!({
                "ok": true,
                "from": from_name,
                "to": p["to"].as_str().unwrap_or("current"),
                "added": added,
                "removed": removed,
                "changed": changed,
                "info_changed": info_changed,
                "unchanged_count": unchanged,
            }))
        }
        "snapshot.restore" => {
            let name = validate_snap_name(p["name"].as_str().context("snapshot.restore requires 'name'")?)?;
            let snap_json = dir.join("snapshots").join(format!("{name}.json"));
            ensure!(snap_json.is_file(), "error[BA202]: snapshot '{name}' not found");
            let snap_bin = dir.join("snapshots").join(format!("{name}.bin"));
            let live_bin = dir.join("scene.bin");
            warm::stop(dir);
            if snap_bin.is_file() {
                write_atomic(&live_bin, &fs::read(&snap_bin)?)?;
            } else if live_bin.try_exists()? {
                fs::remove_file(&live_bin)?;
            }
            Ok(json!({ "ok": true, "engine": "ba-core", "restored": name }))
        }
        "render.contact_sheet" => {
            let out_path = PathBuf::from(
                p["path"].as_str().or_else(|| p["out"].as_str()).unwrap_or("contact_sheet.png"),
            );
            let resolved = confine_write_path(&root, &out_path)?;
            let tw = p["tile_width"].as_u64().or_else(|| p["width"].as_u64()).unwrap_or(400).clamp(1, u32::MAX as u64) as u32;
            let th = p["tile_height"].as_u64().or_else(|| p["height"].as_u64()).unwrap_or(tw as u64).clamp(1, u32::MAX as u64) as u32;
            let spp = p["samples"].as_u64().or_else(|| p["spp"].as_u64()).unwrap_or(12).clamp(1, u32::MAX as u64) as u32;
            let device = p["device"].as_str().unwrap_or("GPU");
            let denoise = p["denoise"].as_bool().unwrap_or(true);
            let mut info = if let Some(imgs) = p.get("images").and_then(Value::as_array) {
                let mut paths = Vec::with_capacity(imgs.len());
                for item in imgs {
                    if let Some(s) = item.as_str() {
                        paths.push(confine_write_path(&root, Path::new(s))?);
                    }
                }
                ensure!(!paths.is_empty(), "render.contact_sheet images array is empty");
                let cols = p["cols"].as_u64().unwrap_or_else(|| (paths.len() as f64).sqrt().ceil() as u64).clamp(1, paths.len() as u64) as usize;
                let (cw, ch) = crate::run_cmd::compose_sheet(&paths, cols, &resolved)?;
                json!({ "path": resolved, "width": cw, "height": ch, "tiles": paths.len() })
            } else if let Some(views_arr) = p.get("views").and_then(Value::as_array) {
                let mut scripts = Vec::with_capacity(views_arr.len());
                for v in views_arr {
                    let mut s = String::new();
                    if let Some(fr) = v["frame"].as_i64() {
                        s.push_str(&format!("ba.shape._evalFrame({fr});"));
                    }
                    if let (Some(loc), Some(tgt)) = (v["location"].as_array(), v["target"].as_array()) {
                        let lens = v["lens"].as_f64().unwrap_or(50.0);
                        s.push_str(&format!("ba.shape.camera({{at:{},look:{},lens:{lens}}});", json!(loc), json!(tgt)));
                    } else {
                        let az = v["azimuth"].as_f64().unwrap_or(32.0);
                        let el = v["elevation"].as_f64().unwrap_or(18.0);
                        s.push_str(&format!("ba.shape.frame('all',{{azimuth:{az},elevation:{el},fill:0.82}});"));
                    }
                    scripts.push(s);
                }
                let cols = p["cols"].as_u64().unwrap_or_else(|| (scripts.len() as f64).sqrt().ceil() as u64).clamp(1, scripts.len().max(1) as u64) as usize;
                crate::run_cmd::render_custom_sheet(dir, &root, &scripts, cols, &resolved, (tw, th), spp, device, denoise)?
            } else if let Some(frames_arr) = p.get("frames").and_then(Value::as_array) {
                let scripts: Vec<String> = frames_arr.iter().filter_map(Value::as_i64).map(|f| format!("ba.shape._evalFrame({f});")).collect();
                let cols = p["cols"].as_u64().unwrap_or_else(|| (scripts.len() as f64).sqrt().ceil() as u64).clamp(1, scripts.len().max(1) as u64) as usize;
                crate::run_cmd::render_custom_sheet(dir, &root, &scripts, cols, &resolved, (tw, th), spp, device, denoise)?
            } else {
                let preset = p["views"].as_str().or_else(|| p["preset"].as_str()).unwrap_or("four_angles");
                let preset = if matches!(preset, "four_angles" | "orbit" | "ortho3" | "4" | "8" | "3") { preset } else { "four_angles" };
                crate::run_cmd::render_contact_sheet(dir, &root, preset, &resolved, (tw, th), spp, device, denoise)?
            };
            info["ok"] = json!(true);
            info["engine"] = json!("ba-core");
            info["preview"] = json!({ "path": resolved });
            Ok(info)
        }
        "asset.import" => {
            let path = p["path"].as_str().context("asset.import requires 'path'")?;
            // Resolve relative paths under root when provided
            let opts = p.clone();
            eval_js(dir, "return ba.shape.import(params.path, params.opts);", json!({ "path": path, "opts": opts }), Some(&root))
        }
        "cloth.presets" => eval_js(dir, "return ba.cloth.presets();", json!({}), None),
        "fluid.presets" => eval_js(dir, "return ba.fluid.presets();", json!({}), None),
        "cloth.solve" => eval_js(dir, "return ba.cloth.solve(params);", p.clone(), Some(&root)),
        "fluid.solve" => eval_js(dir, "return ba.fluid.solve(params);", p.clone(), Some(&root)),
        "rigid.solve" => eval_js(dir, "return ba.rigid.solve(params);", p.clone(), Some(&root)),
        other => bail!("error[BA404]: unsupported native op '{other}'"),
    }
}