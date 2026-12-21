//! Native GPU physics inside `ba.shape` / `ba run` (zero `libbaku` / daemon fallback).
//!
//! Uses Baku's pure-Rust `wgpu` crates (`ba-cloth-gpu`, `ba-fluid-gpu`, `ba-rigid-gpu`)
//! directly on `Draft::doc` meshes and transforms.
use super::diag;
use crate::{Draft, Geometry, Transform};
use anyhow::{Result, ensure};
use ba_cloth_gpu::{Fabric, PRESETS as CLOTH_PRESETS, Settings as ClothSettings, Solver as ClothSolver, Topology as ClothTopology};
use ba_fluid_gpu::{
    collider::{Collider, ColliderShape, TriangleMeshData},
    config::{DomainConfig, LiquidPreset, SolverMode},
    emitter::{LiquidEmitter, LiquidEmitterShape},
    gpu_context::GpuContext,
    session::FluidSession,
};
use ba_rigid_gpu::{Body as RigidBody, Settings as RigidSettings, Shape as RigidShape};
use glam::{EulerRot, Mat4, Quat, Vec3};
type WorldMesh = (Vec<[f32; 3]>, Vec<[u32; 3]>, Mat4);
use serde_json::{Value, json};
use std::time::Instant;

fn vec3_opt(v: Option<&Value>, def: [f32; 3]) -> [f32; 3] {
    v.and_then(Value::as_array)
        .filter(|a| a.len() == 3)
        .map(|a| {
            [
                a[0].as_f64().unwrap_or(def[0] as f64) as f32,
                a[1].as_f64().unwrap_or(def[1] as f64) as f32,
                a[2].as_f64().unwrap_or(def[2] as f64) as f32,
            ]
        })
        .unwrap_or(def)
}

fn world_mesh(draft: &Draft, name: &str) -> Result<WorldMesh> {
    let obj = draft
        .doc
        .meshes
        .iter()
        .find(|m| m.name == name)
        .ok_or_else(|| diag::err("BA202", format!("part '{name}' not found"), Some(name), "commit the part with .put(name) first", None))?;
    let m = obj.transform.matrix();
    let pts = obj
        .geometry
        .positions
        .iter()
        .map(|&p| m.transform_point3(Vec3::from_array(p)).to_array())
        .collect();
    let indices = if m.determinant() < 0.0 {
        obj.geometry.indices.iter().map(|&[a, b, c]| [a, c, b]).collect()
    } else {
        obj.geometry.indices.clone()
    };
    Ok((pts, indices, m))
}

fn find_fabric(name: &str) -> Fabric {
    let key = name.trim().to_ascii_lowercase().replace(['-', ' '], "_");
    let alias = match key.as_str() {
        "cotton" => "cotton_twill",
        "wool" => "wool_coat",
        "velvet" | "felt" => "wool_coat",
        "satin" | "chiffon" => "silk",
        "canvas" => "denim",
        other => other,
    };
    CLOTH_PRESETS
        .iter()
        .find(|f| f.name == alias)
        .copied()
        .unwrap_or_else(|| CLOTH_PRESETS.iter().find(|f| f.name == "linen").copied().unwrap_or(CLOTH_PRESETS[0]))
}

fn is_collider_candidate(draft: &Draft, obj_name: &str, exclude: &[String], include_rig: bool) -> bool {
    if exclude.iter().any(|e| e == obj_name) {
        return false;
    }
    let rec = crate::studio::named(&draft.doc.studio["objects"], obj_name);
    if rec.is_some_and(|r| r["isDecal"] == true || r["linked"] == false) {
        return false;
    }
    if !include_rig && rec.is_some_and(|r| r["studioRig"] == true) {
        return false;
    }
    true
}

fn aabb_of(pts: &[[f32; 3]]) -> ([f32; 3], [f32; 3]) {
    let mut lo = Vec3::splat(f32::INFINITY);
    let mut hi = -lo;
    for &p in pts {
        let v = Vec3::from_array(p);
        lo = lo.min(v);
        hi = hi.max(v);
    }
    if !lo.is_finite() {
        return ([0.0; 3], [0.0; 3]);
    }
    (lo.to_array(), hi.to_array())
}

/// The machine GPU slot a solve holds while it runs, when the hosting process queues for
/// one: a solve started from the CLI then waits its turn behind renders and other solves
/// instead of sharing the GPU with them.
fn gpu_slot(solver: &str) -> Result<Option<ba_core::dom::gpu_gate::Guard>> {
    ba_core::dom::gpu_gate::enter(solver).map_err(|e| {
        diag::err("BA403", format!("no GPU slot for {solver}: {e:#}"), None, "wait for the GPU work in progress, or raise gpu_slots in the config", None)
    })
}

/// Run native GPU XPBD cloth (`ba-cloth-gpu`) on a committed mesh in `Draft::doc`.
/// Updates `target`'s geometry in-place to the final frame (baked in world space, identity transform).
pub(super) fn cloth(draft: &mut Draft, p: &Value) -> Result<Value> {
    let t0 = Instant::now();
    let target = p["target"]
        .as_str()
        .or_else(|| p["object"].as_str())
        .or_else(|| p["cloth"].as_str())
        .ok_or_else(|| diag::err("BA301", "cloth() requires a target part name", None, "ba.shape.cloth('Cloth', { preset: 'linen', frames: 60 })", None))?
        .to_owned();
    let (rest, tris, _m) = world_mesh(draft, &target)?;
    ensure!(
        !rest.is_empty() && !tris.is_empty(),
        "error[BA303]: cloth target '{target}' has empty geometry"
    );

    let preset_name = p["preset"].as_str().or_else(|| p["fabric"].as_str()).unwrap_or("linen");
    let mut fabric = find_fabric(preset_name);
    if let Some(v) = p["bend"].as_f64() { fabric.bend = v as f32; }
    if let Some(v) = p["stretch"].as_f64() { fabric.stretch = v as f32; }
    if let Some(v) = p["friction"].as_f64() { fabric.friction = v as f32; }
    if let Some(v) = p["kg_m2"].as_f64() { fabric.kg_m2 = v as f32; }

    let frames = p["frames"].as_u64().unwrap_or(60).max(1) as usize;
    let mut settings = ClothSettings {
        substeps: 16,
        thickness: 0.008,
        self_distance: 0.008,
        ..ClothSettings::default()
    };
    if let Some(v) = p["fps"].as_f64() { settings.fps = (v as f32).clamp(1.0, 1000.0); }
    settings.gravity = vec3_opt(p.get("gravity"), settings.gravity);
    settings.wind = vec3_opt(p.get("wind"), settings.wind);
    if let Some(v) = p["damping"].as_f64() { settings.damping = v as f32; }
    if let Some(v) = p["substeps"].as_u64() { settings.substeps = (v as u32).clamp(8, 20); }
    if let Some(v) = p["iterations"].as_u64() { settings.iterations = (v as u32).clamp(1, 2); }
    if let Some(v) = p["thickness"].as_f64() { settings.thickness = (v as f32).clamp(1e-5, 10.0); }
    if let Some(v) = p["selfDistance"].as_f64().or_else(|| p["self_distance"].as_f64()) {
        settings.self_distance = v as f32;
    }

    // Build pin weights (0 = free, 1 = pinned)
    let mut pins = vec![0.0f32; rest.len()];
    if let Some(arr) = p.get("pins").and_then(Value::as_array) {
        if arr.len() == rest.len() && arr.iter().all(|v| v.as_f64().is_some_and(|x| (0.0..=1.0).contains(&x))) && arr.iter().any(|v| v.is_f64()) {
            for (dst, src) in pins.iter_mut().zip(arr) {
                *dst = src.as_f64().unwrap_or(0.0).clamp(0.0, 1.0) as f32;
            }
        } else {
            for idx in arr.iter().filter_map(Value::as_u64) {
                if let Some(slot) = pins.get_mut(idx as usize) {
                    *slot = 1.0;
                }
            }
        }
    } else if let Some(mode) = p.get("pin").and_then(Value::as_str) {
        let (lo, hi) = aabb_of(&rest);
        let eps_x = (hi[0] - lo[0]).max(1e-4) * 0.02;
        let eps_y = (hi[1] - lo[1]).max(1e-4) * 0.02;
        let eps_z = (hi[2] - lo[2]).max(1e-4) * 0.02;
        for (i, &pt) in rest.iter().enumerate() {
            let hit = match mode {
                "top" => pt[2] >= hi[2] - eps_z,
                "bottom" => pt[2] <= lo[2] + eps_z,
                "corners" => (pt[0] <= lo[0] + eps_x || pt[0] >= hi[0] - eps_x) && (pt[1] <= lo[1] + eps_y || pt[1] >= hi[1] - eps_y),
                "top_corners" => pt[2] >= hi[2] - eps_z && (pt[0] <= lo[0] + eps_x || pt[0] >= hi[0] - eps_x),
                _ => false,
            };
            if hit { pins[i] = 1.0; }
        }
    }

    // Gather static collider triangles (explicit list or all other scene meshes + optional floor)
    let mut body_pts: Vec<[f32; 3]> = Vec::new();
    let mut body_tris: Vec<[u32; 3]> = Vec::new();

    let explicit_colliders: Option<Vec<String>> = p.get("colliders").and_then(Value::as_array).map(|arr| {
        arr.iter().filter_map(Value::as_str).map(str::to_owned).collect()
    });
    let exclude = vec![target.clone()];
    let (names, is_explicit): (Vec<String>, bool) = if let Some(list) = explicit_colliders {
        (list, true)
    } else {
        (
            draft
                .doc
                .meshes
                .iter()
                .filter(|m| is_collider_candidate(draft, &m.name, &exclude, false))
                .map(|m| m.name.clone())
                .collect(),
            false,
        )
    };
    for cname in &names {
        if cname == &target { continue; }
        let (cp, ct, _) = match world_mesh(draft, cname) {
            Ok(v) => v,
            Err(e) if is_explicit => return Err(e),
            Err(_) => continue,
        };
        let base = u32::try_from(body_pts.len()).map_err(|_| diag::err("BA303", "cloth collider vertices exceed u32", None, "", None))?;
        ensure!(body_pts.len().checked_add(cp.len()).is_some_and(|n| u32::try_from(n).is_ok()), "error[BA303]: cloth collider vertices exceed u32");
        let n_cp = cp.len();
        body_pts.extend_from_slice(&cp);
        for &f in &ct {
            if (f[0] as usize) < n_cp && (f[1] as usize) < n_cp && (f[2] as usize) < n_cp {
                body_tris.push([f[0] + base, f[1] + base, f[2] + base]);
            }
        }
    }
    if p.get("floor").and_then(Value::as_bool).unwrap_or(true) {
        let (lo_c, hi_c) = aabb_of(&rest);
        let default_floor = {
            let bmin = aabb_of(&body_pts).0[2];
            if body_pts.is_empty() || !bmin.is_finite() { 0.0 } else { bmin.min(0.0) }
        };
        let floor_z = p.get("floorZ").or_else(|| p.get("floor_z")).and_then(Value::as_f64).map_or(default_floor, |v| v as f32);
        let span = ((hi_c[0] - lo_c[0]).max(hi_c[1] - lo_c[1]).max(2.0)) * 4.0;
        let cx = (lo_c[0] + hi_c[0]) * 0.5;
        let cy = (lo_c[1] + hi_c[1]) * 0.5;
        let base = body_pts.len() as u32;
        body_pts.extend_from_slice(&[
            [cx - span, cy - span, floor_z],
            [cx + span, cy - span, floor_z],
            [cx + span, cy + span, floor_z],
            [cx - span, cy + span, floor_z],
        ]);
        body_tris.extend_from_slice(&[[base, base + 1, base + 2], [base, base + 2, base + 3]]);
    }

    let topo = ClothTopology::new(&rest, &tris, &[], &pins, fabric)
        .map_err(|e| diag::err("BA303", format!("cloth topology failed: {e}"), None, "ensure the cloth is a subdivided mesh (e.g. plane(w, d, { segs: 48 }))", None))?;
    let _slot = gpu_slot("cloth.solve")?;
    let mut solver = ClothSolver::new(topo, settings, &body_pts, &body_tris)
        .map_err(|e| diag::err("BA403", format!("GPU cloth solver init failed: {e}"), None, "ensure a compatible GPU/Vulkan/Metal adapter is available", None))?;
    let adapter = solver.adapter();
    let mut final_pts = rest.clone();
    for _ in 0..frames {
        final_pts = solver
            .advance(&rest, &body_pts)
            .map_err(|e| diag::err("BA403", format!("GPU cloth step failed: {e}"), None, "try fewer substeps or a coarser mesh", None))?;
    }

    // Write solved world-space vertices back onto target (resetting transform to identity)
    if let Some(obj) = draft.doc.meshes.iter_mut().find(|m| m.name == target) {
        // Geometry stores {positions, indices} only; normals are recomputed on export/render.
        // Keep the winding already flipped in world_mesh if the source transform was mirrored.
        obj.geometry.positions = final_pts;
        obj.geometry.indices = tris.clone();
        obj.transform = Transform::default();
        draft.dirty = true;
    }
    Ok(json!({
        "ok": true,
        "engine": "ba-cloth-gpu",
        "adapter": adapter,
        "target": target,
        "preset": fabric.name,
        "frames": frames,
        "vertices": rest.len(),
        "triangles": tris.len(),
        "colliders": names.len(),
        "elapsed_ms": (t0.elapsed().as_secs_f64() * 1000.0 * 10.0).round() / 10.0,
    }))
}

fn find_liquid_preset(name: &str) -> LiquidPreset {
    match name.trim().to_ascii_lowercase().as_str() {
        "water" => LiquidPreset::Water,
        "honey" => LiquidPreset::Honey,
        "oil" => LiquidPreset::Oil,
        "milk" => LiquidPreset::Milk,
        "mercury" => LiquidPreset::Mercury,
        "slime" => LiquidPreset::Slime,
        "goo" | "ooze" => LiquidPreset::Ooze,
        _ => LiquidPreset::Water,
    }
}

/// Run native GPU liquid simulation (`ba-fluid-gpu`) and commit the extracted Marching Cubes mesh.
pub(super) fn fluid(draft: &mut Draft, p: &Value) -> Result<Value> {
    let t0 = Instant::now();
    let out_name = p["name"].as_str().unwrap_or("Fluid").to_owned();
    let res_val = p["resolution"].as_u64().or_else(|| p["res"].as_u64()).unwrap_or(48).clamp(16, 512) as u32;
    let res_arr = p["resolution"].as_array().filter(|a| a.len() == 3).map(|a| [
        a[0].as_u64().unwrap_or(48).clamp(16, 512) as u32,
        a[1].as_u64().unwrap_or(48).clamp(16, 512) as u32,
        a[2].as_u64().unwrap_or(48).clamp(16, 512) as u32,
    ]).unwrap_or([res_val, res_val, res_val]);
    let res = res_arr[0].max(res_arr[1]).max(res_arr[2]);
    let frames = p["frames"].as_u64().unwrap_or(24).clamp(1, usize::MAX as u64) as usize;
    let preset_name = p["preset"].as_str().unwrap_or("water");

    let mut cfg = DomainConfig {
        mode: SolverMode::Liquid,
        resolution: res_arr,
        ..DomainConfig::default()
    };
    cfg.liquid.preset = find_liquid_preset(preset_name);
    cfg.gravity = vec3_opt(p.get("gravity"), cfg.gravity);
    if let Some(v) = p["fps"].as_f64().filter(|x| x.is_finite()) { cfg.fps = (v as f32).clamp(1.0, 1000.0); }
    if let Some(dmin) = p.get("domainMin").or_else(|| p.get("min")) {
        cfg.domain_min = vec3_opt(Some(dmin), cfg.domain_min);
    } else if let Some(d) = p.get("domain").and_then(Value::as_object) {
        cfg.domain_min = vec3_opt(d.get("min"), cfg.domain_min);
        cfg.domain_max = vec3_opt(d.get("max"), cfg.domain_max);
    }
    if let Some(dmax) = p.get("domainMax").or_else(|| p.get("max")) {
        cfg.domain_max = vec3_opt(Some(dmax), cfg.domain_max);
    }
    if let Some(center) = p.get("center") {
        let c = vec3_opt(Some(center), [0.0, 0.0, 0.5]);
        let sz = p.get("size").and_then(Value::as_f64).map(|s| [s as f32; 3]).unwrap_or_else(|| vec3_opt(p.get("size"), [0.6, 0.6, 0.6]));
        cfg.domain_min = [c[0] - sz[0] * 0.5, c[1] - sz[1] * 0.5, c[2] - sz[2] * 0.5];
        cfg.domain_max = [c[0] + sz[0] * 0.5, c[1] + sz[1] * 0.5, c[2] + sz[2] * 0.5];
    }

    let _slot = gpu_slot("fluid.solve")?;
    let mut session = FluidSession::new();
    session
        .init_domain(cfg.clone())
        .map_err(|e| diag::err("BA403", format!("fluid domain init failed: {e}"), None, "check domain min < max and resolution >= 16", None))?;

    // Emitters (default: sphere in upper center of domain)
    let em_list: Vec<Value> = if let Some(arr) = p.get("emitters").and_then(Value::as_array) {
        arr.clone()
    } else if let Some(em) = p.get("emitter") {
        vec![em.clone()]
    } else {
        let cx = (cfg.domain_min[0] + cfg.domain_max[0]) * 0.5;
        let cy = (cfg.domain_min[1] + cfg.domain_max[1]) * 0.5;
        let cz = cfg.domain_min[2] + (cfg.domain_max[2] - cfg.domain_min[2]) * 0.55;
        let r = ((cfg.domain_max[0] - cfg.domain_min[0]).min(cfg.domain_max[1] - cfg.domain_min[1]) * 0.25).max(0.02);
        vec![json!({"kind": "sphere", "center": [cx, cy, cz], "radius": r, "continuous": false})]
    };
    for (idx, em) in em_list.iter().enumerate() {
        let shape = if em["kind"].as_str() == Some("box") {
            LiquidEmitterShape::Box {
                min: vec3_opt(em.get("min"), cfg.domain_min),
                max: vec3_opt(em.get("max"), cfg.domain_max),
            }
        } else {
            let cx = (cfg.domain_min[0] + cfg.domain_max[0]) * 0.5;
            let cy = (cfg.domain_min[1] + cfg.domain_max[1]) * 0.5;
            let cz = cfg.domain_min[2] + (cfg.domain_max[2] - cfg.domain_min[2]) * 0.55;
            let r = em["radius"].as_f64().unwrap_or(0.08) as f32;
            LiquidEmitterShape::Sphere {
                center: vec3_opt(em.get("center").or_else(|| em.get("at")), [cx, cy, cz]),
                radius: r.max(0.005),
            }
        };
        let emitter = LiquidEmitter {
            keyframes: Vec::new(),
            phase: None,
            id: format!("emitter_{idx}"),
            shape,
            initial_velocity: vec3_opt(em.get("velocity"), [0.0, 0.0, 0.0]),
            continuous: em["continuous"].as_bool().unwrap_or(false),
            particles_per_cell: em["ppc"].as_u64().unwrap_or(8).clamp(1, 27) as u32,
            start_frame: em["startFrame"].as_u64().unwrap_or(0) as u32,
            end_frame: em["endFrame"].as_u64().map(|v| v as u32),
            jitter: 0.75,
            enabled: true,
        };
        session
            .add_emitter(emitter)
            .map_err(|e| diag::err("BA303", format!("fluid emitter failed: {e}"), None, "ensure emitter fits inside the domain", None))?;
    }

    // Optional mesh colliders
    if let Some(cols) = p.get("colliders").and_then(Value::as_array) {
        for cname in cols.iter().filter_map(Value::as_str) {
            if let Ok((pts, tris, _)) = world_mesh(draft, cname)
                && !pts.is_empty()
                && !tris.is_empty()
            {
                let col = Collider {
                    id: cname.to_owned(),
                    shape: ColliderShape::TriangleMesh(TriangleMeshData {
                        vertices: pts,
                        triangles: tris,
                    }),
                    linear_velocity: [0.0; 3],
                    angular_velocity: [0.0; 3],
                    keyframes: Vec::new(),
                    pivot: None,
                    sticky: false,
                    friction_override: None,
                    adhesion_override: None,
                    enabled: true,
                };
                let _ = session.add_obstacle(col);
            }
        }
    }

    for _ in 0..frames {
        session
            .step_frame()
            .map_err(|e| diag::err("BA403", format!("fluid step failed: {e}"), None, "try lower resolution or fewer frames", None))?;
    }
    let mesh = session
        .extract_mesh()
        .map_err(|e| diag::err("BA403", format!("fluid mesh extract failed: {e}"), None, "ensure emitter seeded particles inside the domain", None))?;
    let mut indices = Vec::with_capacity(mesh.indices.len() / 3);
    for tri in mesh.indices.as_chunks::<3>().0 {
        indices.push([tri[0], tri[1], tri[2]]);
    }
    let vcount = mesh.positions.len();
    let tcount = indices.len();
    let geom = Geometry {
        positions: mesh.positions,
        indices,
    };
    let res_obj = if let Some(existing) = draft.doc.meshes.iter_mut().find(|m| m.name == out_name) {
        existing.geometry = geom;
        existing.transform = Transform::default();
        draft.dirty = true;
        json!({"object": out_name, "replaced": true})
    } else {
        let r = draft.add("Fluid", &json!({"name": out_name}), geom)?;
        draft.dirty = true;
        r
    };
    Ok(json!({
        "ok": true,
        "engine": "ba-fluid-gpu",
        "object": res_obj["object"],
        "preset": preset_name,
        "resolution": res,
        "frames": frames,
        "vertices": vcount,
        "triangles": tcount,
        "elapsed_ms": (t0.elapsed().as_secs_f64() * 1000.0 * 10.0).round() / 10.0,
    }))
}

/// Run native GPU rigid-body simulation (`ba-rigid-gpu`) on committed meshes, returning per-frame poses.
pub(super) fn rigid(draft: &mut Draft, p: &Value) -> Result<Value> {
    let t0 = Instant::now();
    let specs = p["bodies"]
        .as_array()
        .ok_or_else(|| diag::err("BA301", "rigid() requires a 'bodies' array of { name, mass?, static?, restitution?, friction? }", None, "", None))?;
    let frames = p["frames"].as_u64().unwrap_or(60).max(1) as u32;
    let mut settings = RigidSettings {
        frames,
        fps: p["fps"].as_f64().unwrap_or(24.0) as f32,
        gravity: Vec3::from_array(vec3_opt(p.get("gravity"), [0.0, 0.0, -9.81])),
        substeps: p["substeps"].as_u64().unwrap_or(6).clamp(1, 32) as u32,
        iterations: p["iterations"].as_u64().unwrap_or(6).clamp(1, 32) as u32,
        ..RigidSettings::default()
    };
    if let Some(mb) = p["budgetMb"].as_u64() {
        settings.budget_bytes = mb.saturating_mul(1024 * 1024);
    }

    let mut bodies = Vec::with_capacity(specs.len());
    let mut names = Vec::with_capacity(specs.len());
    let mut init_centers = Vec::with_capacity(specs.len());
    for item in specs {
        let name = item["name"]
            .as_str()
            .or_else(|| item["target"].as_str())
            .ok_or_else(|| diag::err("BA301", "each rigid body requires 'name'", None, "", None))?;
        let (pts, _, _) = world_mesh(draft, name)?;
        let (lo, hi) = aabb_of(&pts);
        let center = Vec3::new((lo[0] + hi[0]) * 0.5, (lo[1] + hi[1]) * 0.5, (lo[2] + hi[2]) * 0.5);
        let half = Vec3::new(
            ((hi[0] - lo[0]) * 0.5).max(1e-4),
            ((hi[1] - lo[1]) * 0.5).max(1e-4),
            ((hi[2] - lo[2]) * 0.5).max(1e-4),
        );
        let is_static = item["static"].as_bool().unwrap_or(false) || item["mass"].as_f64() == Some(0.0);
        let mass = if is_static { 0.0 } else { item["mass"].as_f64().unwrap_or(1.0).max(1e-4) as f32 };
        let shape = if item["shape"].as_str() == Some("sphere") {
            RigidShape::Sphere { radius: half.max_element() }
        } else {
            RigidShape::Box { half }
        };
        let mut body = RigidBody::new(shape, center, mass);
        if let Some(r) = item["restitution"].as_f64() { body.restitution = r as f32; }
        if let Some(f) = item["friction"].as_f64() { body.friction = f as f32; }
        bodies.push(body);
        names.push(name.to_owned());
        init_centers.push(center);
    }

    // Optional ground plane at floorZ (default 0)
    if p.get("floor").and_then(Value::as_bool).unwrap_or(true) {
        let fz = p.get("floorZ").and_then(Value::as_f64).unwrap_or(0.0) as f32;
        bodies.push(RigidBody::new(
            RigidShape::Box { half: Vec3::new(500.0, 500.0, 0.5) },
            Vec3::new(0.0, 0.0, fz - 0.5),
            0.0,
        ));
    }

    let _slot = gpu_slot("rigid.solve")?;
    let ctx = GpuContext::acquire()
        .map_err(|e| diag::err("BA403", format!("GPU context unavailable for rigid(): {e}"), None, "", None))?;
    let timeline = ba_rigid_gpu::solve(&ctx.device, &ctx.queue, &bodies, settings)
        .map_err(|e| diag::err("BA403", format!("GPU rigid solve failed: {e}"), None, "", None))?;

    // Return compact pose deltas (and apply final frame to Draft meshes when apply != false)
    let apply = p.get("apply").and_then(Value::as_bool).unwrap_or(true);
    let mut poses_out = Vec::new();
    if let Some(last) = timeline.last() {
        for (i, name) in names.iter().enumerate() {
            if let Some(pose) = last.get(i) {
                let delta = pose.position - init_centers[i];
                let (rz, ry, rx) = pose.rotation.to_euler(EulerRot::ZYX);
                poses_out.push(json!({
                    "name": name,
                    "position": pose.position.to_array(),
                    "delta": delta.to_array(),
                    "rotation_rad": [rx, ry, rz],
                }));
                if apply && let Some(obj) = draft.doc.meshes.iter_mut().find(|m| m.name == *name) {
                    let c0 = init_centers[i];
                    let q: Quat = pose.rotation;
                    let m_old = obj.transform.matrix();
                    for pt in &mut obj.geometry.positions {
                        let w = m_old.transform_point3(Vec3::from_array(*pt));
                        let moved = pose.position + q * (w - c0);
                        *pt = moved.to_array();
                    }
                    obj.transform = Transform::default();
                    draft.dirty = true;
                }
            }
        }
    }
    Ok(json!({
        "ok": true,
        "engine": "ba-rigid-gpu",
        "adapter": ctx.summary.name,
        "bodies": names.len(),
        "frames": timeline.len(),
        "final": poses_out,
        "elapsed_ms": (t0.elapsed().as_secs_f64() * 1000.0 * 10.0).round() / 10.0,
    }))
}

pub(super) fn cloth_presets() -> Value {
    json!(CLOTH_PRESETS)
}

pub(super) fn fluid_presets() -> Value {
    ba_fluid_gpu::list_presets_json()
}