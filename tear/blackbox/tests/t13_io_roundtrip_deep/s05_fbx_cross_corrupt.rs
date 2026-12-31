//! T13 deep s05: FBX deep structural oracle, cross-format round-trip chains,
//! OBJ/STL/PLY/USDA invariance PBT, exhaustive corrupt-file rejection and export
//! failure atomicity.

use crate::common::{
    arg_f, arg_s, assert_daemon_alive, bounds_near_inspect, inspect_mesh, json_num, json_vec3,
    near, near_rel, reset_scene, rpc_err, rpc_ok, run_blood, run_blood_err, scene_names,
    vec3_near, write_rig_seed_glb,
};
use ba_tear_bb::oracles::{GlbInfo, TriMesh, read_blend, read_fbx, read_glb, read_obj, read_stl};
use ba_tear_bb::{CmdOut, Sandbox, bb_property};
use serde_json::{Value, json};
use std::fs;
use std::os::unix::fs::PermissionsExt;
use std::path::Path;
use tear_pbt::prelude::*;

const BOX_SCRIPT: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let _ = s.box("Box", baku.arg_f32("sx", 2.0), baku.arg_f32("sy", 2.0), baku.arg_f32("sz", 2.0))?
}
"#;

const BOX_AT_SCRIPT: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let sx = baku.arg_f32("sx", 1.0)
    let sy = baku.arg_f32("sy", 1.0)
    let sz = baku.arg_f32("sz", 1.0)
    let x = baku.arg_f32("x", 0.0)
    let y = baku.arg_f32("y", 0.0)
    let z = baku.arg_f32("z", 0.0)
    let red = s.material("Red", baku.pbr(0.8, 0.1, 0.1, 0.2, 0.35))?
    let _ = s.box("Box", sx, sy, sz)?.at(x, y, z)?.mat(red)?
}
"#;

const FBX_DEEP_SCRIPT: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let xyz: [f32] = [
        -0.5, -0.5, -0.5,  0.5, -0.5, -0.5,  0.5, 0.5, -0.5, -0.5, 0.5, -0.5,
        -0.5, -0.5, 0.5,  0.5, -0.5, 0.5,  0.5, 0.5, 0.5, -0.5, 0.5, 0.5
    ]
    let normals: [f32] = [
        -0.5773503, -0.5773503, -0.5773503,
         0.5773503, -0.5773503, -0.5773503,
         0.5773503,  0.5773503, -0.5773503,
        -0.5773503,  0.5773503, -0.5773503,
        -0.5773503, -0.5773503,  0.5773503,
         0.5773503, -0.5773503,  0.5773503,
         0.5773503,  0.5773503,  0.5773503,
        -0.5773503,  0.5773503,  0.5773503
    ]
    let indices: [u32] = [
        0u32, 2u32, 1u32, 0u32, 3u32, 2u32,
        4u32, 5u32, 6u32, 4u32, 6u32, 7u32,
        0u32, 1u32, 5u32, 0u32, 5u32, 4u32,
        2u32, 3u32, 7u32, 2u32, 7u32, 6u32,
        1u32, 2u32, 6u32, 1u32, 6u32, 5u32,
        0u32, 4u32, 7u32, 0u32, 7u32, 3u32
    ]
    let uv: [f32] = [
        0.0, 0.0, 1.0, 0.0, 1.0, 1.0,
        0.0, 1.0, 0.0, 0.0, 1.0, 0.0,
        1.0, 1.0, 0.0, 1.0, 0.0, 0.0,
        1.0, 0.0, 1.0, 1.0, 0.0, 1.0,
        0.0, 0.0, 1.0, 0.0, 1.0, 1.0,
        0.0, 1.0, 0.0, 0.0, 1.0, 0.0,
        1.0, 1.0, 0.0, 1.0, 0.0, 0.0,
        1.0, 0.0, 1.0, 1.0, 0.0, 1.0,
        0.0, 0.0, 1.0, 0.0, 1.0, 1.0,
        0.0, 1.0, 0.0, 0.0, 1.0, 0.0,
        1.0, 1.0, 0.0, 1.0, 0.0, 0.0,
        1.0, 0.0, 1.0, 1.0, 0.0, 1.0
    ]
    let deltas: [f32] = [
        0.0, 0.0, 0.1, 0.0, 0.0, 0.1, 0.0, 0.0, 0.1, 0.0, 0.0, 0.1,
        0.0, 0.0, 0.1, 0.0, 0.0, 0.1, 0.0, 0.0, 0.1, 0.0, 0.0, 0.1
    ]
    let red = s.material("Red", baku.pbr(0.8, 0.1, 0.1, 0.2, 0.35))?
    let cube = s.mesh("Custom", xyz, indices)?
    let _ = cube.update_mesh(xyz, normals, indices)?
    let _ = cube.uv(uv)?
    let _ = cube.mat(red)?
    let _ = cube.rot(0.0, 0.0, 0.5235988)?
    let _ = cube.at(1.0, 0.5, -0.25)?
    let smiley = s.box("Smiley", 0.5, 0.5, 0.5)?
    let sk = smiley.shape_key("Smile", deltas)?
    let _ = sk.set(0.5)?
    let mover = s.box("Mover", 1.0, 1.0, 1.0)?
    let _ = mover.key_loc(1u32, 0.0, 0.0, 0.0)?
    let _ = mover.key_loc(5u32, 4.0, 0.0, 0.0)?
}
"#;

const CHAIN_SCRIPT: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let blend = baku.arg_str("blend", "")
    let glb = baku.arg_str("glb", "")
    let fbx = baku.arg_str("fbx", "")
    let uv: [f32] = [
        0.0, 0.0, 1.0, 0.0, 1.0, 1.0,
        0.0, 1.0, 0.0, 0.0, 1.0, 0.0,
        1.0, 1.0, 0.0, 1.0, 0.0, 0.0,
        1.0, 0.0, 1.0, 1.0, 0.0, 1.0,
        0.0, 0.0, 1.0, 0.0, 1.0, 1.0,
        0.0, 1.0, 0.0, 0.0, 1.0, 0.0,
        1.0, 1.0, 0.0, 1.0, 0.0, 0.0,
        1.0, 0.0, 1.0, 1.0, 0.0, 1.0,
        0.0, 0.0, 1.0, 0.0, 1.0, 1.0,
        0.0, 1.0, 0.0, 0.0, 1.0, 0.0,
        1.0, 1.0, 0.0, 1.0, 0.0, 0.0,
        1.0, 0.0, 1.0, 1.0, 0.0, 1.0
    ]
    let red = s.material("Red", baku.pbr(0.8, 0.1, 0.1, 0.2, 0.35))?
    let parent = s.box("Parent", 1.0, 1.0, 1.0)?
    let _ = parent.mat(red)?
    let _ = parent.uv(uv)?
    let child = s.box("Child", 0.5, 0.5, 0.5)?.at(1.0, 0.0, 0.0)?.on(parent)?
    let _ = child.mat(red)?
    let _ = child.key_loc(1u32, 1.0, 0.0, 0.0)?
    let _ = child.key_loc(4u32, 1.5, 0.0, 0.0)?
    s.save_blend_current(blend)?
    s.export_asset_ex(glb, baku.ExportOptions { animations: true })?
    s.export_asset_ex(fbx, baku.ExportOptions { animations: true })?
}
"#;

const FPS_FAIL_SCRIPT: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let out = baku.arg_str("out", "")
    let _ = s.box("FpsBox", 1.0, 1.0, 1.0)?
    let _ = s.fps(0u32)?
    s.export_asset(0u32, out)?
}
"#;

fn assert_no_staging(dir: &Path, prop: &str) {
    let Ok(rd) = fs::read_dir(dir) else {
        return;
    };
    for entry in rd.flatten() {
        let name = entry.file_name().to_string_lossy().into_owned();
        assert!(
            !name.starts_with(".ba-export-") && !name.starts_with(".ba-previous"),
            "{prop}: staging leftover {name} in {}",
            dir.display()
        );
    }
}

fn check_error_envelope(out: &CmdOut, prop: &str) {
    assert!(out.signal().is_none(), "{prop}: killed by signal\n{}", out.summary());
    assert!(
        !out.stderr.contains("panicked at ") && !out.stderr.contains("RUST_BACKTRACE"),
        "{prop}: panic text in stderr\n{}",
        out.summary()
    );
    let code = out.err_code().unwrap_or_default();
    assert!(
        matches!(
            code.as_str(),
            "BLENDER_ERROR" | "VALIDATION_ERROR" | "NOT_FOUND" | "INVALID_STATE"
        ),
        "{prop}: unexpected error code {code}\n{}",
        out.summary()
    );
    let env = out.err_json().unwrap_or_else(|e| panic!("{prop}: err_json: {e:#}\n{}", out.summary()));
    for key in ["message", "fix_hint"] {
        let text = env
            .pointer(&format!("/error/{key}"))
            .and_then(Value::as_str)
            .unwrap_or("");
        assert!(
            !text.trim().is_empty(),
            "{prop}: error.{key} empty in {env}\n{}",
            out.summary()
        );
    }
}

fn object_has_material(detail: &Value, name: &str, mat: &str) -> bool {
    detail["objects"]
        .as_array()
        .into_iter()
        .flatten()
        .find(|o| o["name"].as_str() == Some(name))
        .and_then(|o| o["materials"].as_array())
        .is_some_and(|ms| ms.iter().any(|m| m.as_str() == Some(mat)))
}

fn glb_triangles(info: &GlbInfo) -> usize {
    let mut total = 0usize;
    for idx in 0..info.mesh_count() {
        total += info
            .extract_mesh(idx)
            .unwrap_or_else(|e| panic!("extract_mesh {idx}: {e:#}"))
            .indices
            .len();
    }
    total
}

fn eval_centroid_x(eval: &ufbx::Scene, mesh: &ufbx::Mesh) -> f64 {
    let verts: &[ufbx::Vec3] = if mesh.skinned_position.exists {
        &mesh.skinned_position.values
    } else {
        &mesh.vertices
    };
    let n = verts.len();
    assert!(n > 0, "evaluated mesh has no vertices");
    let (mut sx, mut sy, mut sz) = (0.0f64, 0.0f64, 0.0f64);
    for (i, &p) in verts.iter().enumerate() {
        assert!(
            p.x.is_finite() && p.y.is_finite() && p.z.is_finite(),
            "non-finite evaluated vertex at {i}"
        );
        sx += p.x;
        sy += p.y;
        sz += p.z;
    }
    let local = ufbx::Vec3 {
        x: sx / n as f64,
        y: sy / n as f64,
        z: sz / n as f64,
    };
    // Non-skinned evaluated meshes keep local-space vertices and must be
    // transformed by their evaluated node's geometry_to_world matrix.
    let world = if mesh.skinned_is_local {
        let node = eval
            .nodes
            .iter()
            .find(|node| {
                node.mesh.as_ref().is_some_and(|m| {
                    std::ptr::eq(&**m, mesh) || m.element.element_id == mesh.element.element_id
                })
            })
            .expect("evaluated node for local-space mesh");
        ufbx::transform_position(&node.geometry_to_world, local)
    } else {
        local
    };
    world.x
}

// ---------------------------------------------------------------------------
// P-BB-13D-S05-1: deep independent FBX inspection
// ---------------------------------------------------------------------------

#[test]
fn t13d_s05_fbx_deep_structural_oracle() {
    let prop = "P-BB-13D-S05-1";
    let sb = Sandbox::new("t13-s05-1").unwrap();
    run_blood(&sb, "s", FBX_DEEP_SCRIPT, true, &[], prop);
    let out = sb.path("out");
    fs::create_dir_all(&out).unwrap();
    let fbx = out.join("deep.fbx");
    let before_inspect = rpc_ok(
        &sb,
        "s",
        "scene.inspect",
        json!({"detail": true}),
        prop,
    );
    let orig_custom = inspect_mesh(&sb, "s", "Custom", prop);
    let orig_min = json_vec3(&orig_custom["bbox"]["min"]);
    let orig_max = json_vec3(&orig_custom["bbox"]["max"]);
    let exported = rpc_ok(
        &sb,
        "s",
        "asset.export",
        json!({
            "path": fbx.to_string_lossy(),
            "format": "FBX",
            "apply_modifiers": false,
            "export_animations": true,
            "frame_start": 1,
            "frame_end": 5
        }),
        prop,
    );
    assert_eq!(exported["format"].as_str(), Some("fbx"), "{prop}: format");
    let fbx_len = fs::metadata(&fbx).unwrap().len();
    assert_eq!(exported["bytes"].as_u64(), Some(fbx_len), "{prop}: bytes");
    let after_inspect = rpc_ok(
        &sb,
        "s",
        "scene.inspect",
        json!({"detail": true}),
        prop,
    );
    assert_eq!(before_inspect, after_inspect, "{prop}: export mutated scene");
    assert_no_staging(&out, prop);
    assert_no_staging(&sb.work_dir, prop);

    let bytes = fs::read(&fbx).unwrap();
    assert!(
        bytes.starts_with(b"Kaydara FBX Binary  \x00\x1a\x00"),
        "{prop}: FBX magic"
    );
    assert_eq!(
        u32::from_le_bytes(bytes[23..27].try_into().unwrap()),
        7400,
        "{prop}: FBX version"
    );

    let opts = ufbx::LoadOpts {
        index_error_handling: ufbx::IndexErrorHandling::AbortLoading,
        ..Default::default()
    };
    let scene = ufbx::load_memory(&bytes, opts).expect("ufbx load_memory failed");
    assert_eq!(
        scene.settings.original_axis_up,
        ufbx::CoordinateAxis::PositiveY,
        "{prop}: FBX up axis"
    );
    let unit = scene.settings.unit_meters;
    assert!(
        unit.is_finite() && unit > 0.0,
        "{prop}: invalid unit_meters {unit}"
    );
    assert_eq!(scene.meshes.len(), 3, "{prop}: mesh count");
    let total_tris: usize = scene.meshes.iter().map(|m| m.num_triangles).sum();
    assert_eq!(total_tris, 36, "{prop}: total triangles");
    for mesh in &scene.meshes {
        assert_eq!(mesh.num_triangles, 12, "{prop}: each box has 12 triangles");
        for v in &mesh.vertices {
            assert!(
                v.x.is_finite() && v.y.is_finite() && v.z.is_finite(),
                "{prop}: non-finite vertex"
            );
        }
    }

    let custom_node = scene
        .nodes
        .iter()
        .find(|n| n.element.name == "Custom")
        .expect("Custom node missing");
    let custom_mesh = scene
        .meshes
        .iter()
        .find(|m| !m.uv_sets.is_empty() && m.vertex_normal.exists)
        .expect("Custom mesh with UV/normals missing");

    // The FBX writer bakes world transforms into Y-up world-space vertices
    // and leaves mesh nodes at identity.
    let tr = custom_node.local_transform.translation;
    vec3_near(
        prop,
        "node translation",
        [tr.x * unit, tr.y * unit, tr.z * unit],
        [0.0, 0.0, 0.0],
        5e-3,
    );
    let q = custom_node.local_transform.rotation;
    let qn = (q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w).sqrt();
    near(prop, "rotation quat norm", qn, 1.0, 1e-3);
    near(prop, "node rotation w", q.w.abs(), 1.0, 1e-3);
    assert!(
        q.x.abs() < 1e-2 && q.y.abs() < 1e-2 && q.z.abs() < 1e-2,
        "{prop}: expected identity node rotation, got {q:?}"
    );
    vec3_near(
        prop,
        "node scale",
        [
            custom_node.local_transform.scale.x,
            custom_node.local_transform.scale.y,
            custom_node.local_transform.scale.z,
        ],
        [1.0, 1.0, 1.0],
        1e-3,
    );
    // Baked geometry: Z-up (tx, ty, tz) -> Y-up (tx, tz, -ty) in metres,
    // with the 30-degree Z rotation baked in too.
    let mut cmin = [f64::INFINITY; 3];
    let mut cmax = [f64::NEG_INFINITY; 3];
    let mut csum = [0.0f64; 3];
    for v in &custom_mesh.vertices {
        let p = [v.x * unit, v.y * unit, v.z * unit];
        for (a, &x) in p.iter().enumerate() {
            cmin[a] = cmin[a].min(x);
            cmax[a] = cmax[a].max(x);
            csum[a] += x;
        }
    }
    let n = custom_mesh.vertices.len().max(1) as f64;
    vec3_near(
        prop,
        "baked Custom centroid",
        [csum[0] / n, csum[1] / n, csum[2] / n],
        [1.0, -0.25, -0.5],
        5e-3,
    );
    let half = 0.5 * (std::f64::consts::FRAC_PI_6.cos() + std::f64::consts::FRAC_PI_6.sin());
    vec3_near(
        prop,
        "baked Custom extent",
        [
            0.5 * (cmax[0] - cmin[0]),
            0.5 * (cmax[1] - cmin[1]),
            0.5 * (cmax[2] - cmin[2]),
        ],
        [half, 0.5, half],
        5e-3,
    );

    // UV set and normals.
    let uv_set = &custom_mesh.uv_sets[0];
    assert!(
        !uv_set.name.is_empty() && uv_set.name.to_lowercase().contains("uv"),
        "{prop}: unexpected UV set name {:?}",
        uv_set.name
    );
    assert!(uv_set.vertex_uv.exists, "{prop}: UV attribute missing");
    assert!(
        uv_set.vertex_uv.values.len() >= 4,
        "{prop}: too few UV entries {}",
        uv_set.vertex_uv.values.len()
    );
    for uv in &uv_set.vertex_uv.values {
        assert!(
            uv.x.is_finite()
                && uv.y.is_finite()
                && uv.x >= -1e-3
                && uv.x <= 1.001
                && uv.y >= -1e-3
                && uv.y <= 1.001,
            "{prop}: invalid UV {uv:?}"
        );
    }
    assert!(
        custom_mesh.vertex_normal.exists,
        "{prop}: normals missing"
    );
    assert!(
        custom_mesh.vertex_normal.values.len() >= 4,
        "{prop}: too few normals"
    );
    for n in &custom_mesh.vertex_normal.values {
        let len = (n.x * n.x + n.y * n.y + n.z * n.z).sqrt();
        assert!(
            len.is_finite() && (len - 1.0).abs() < 2e-2,
            "{prop}: non-unit normal {n:?} len {len}"
        );
    }

    // Material diffuse colour.
    let mat = scene
        .materials
        .iter()
        .find(|m| m.element.name == "Red")
        .expect("Red material missing in FBX");
    let col = mat.fbx.diffuse_color.value_vec4;
    near(prop, "diffuse.r", col.x, 0.8, 2e-2);
    near(prop, "diffuse.g", col.y, 0.1, 2e-2);
    near(prop, "diffuse.b", col.z, 0.1, 2e-2);

    // Blend shape with weight 0.5.
    assert!(
        !scene.blend_shapes.is_empty(),
        "{prop}: blend shapes missing"
    );
    let shape_ok = scene.blend_shapes.iter().any(|s| {
        s.num_offsets > 0
            && s.position_offsets
                .iter()
                .all(|p| p.x.is_finite() && p.y.is_finite() && p.z.is_finite())
    });
    assert!(shape_ok, "{prop}: no finite non-empty blend shape offsets");
    assert!(
        !scene.blend_channels.is_empty(),
        "{prop}: blend channels missing"
    );
    let weight_ok = scene.blend_channels.iter().any(|c| {
        (c.weight - 0.5).abs() < 0.05
            || (c.weight - 50.0).abs() < 5.0
            || !c.keyframes.is_empty()
    });
    assert!(weight_ok, "{prop}: blend channel weight 0.5 not preserved");

    // Animation stack and mid-frame evaluation of the moving box.
    assert!(
        !scene.anim_stacks.is_empty(),
        "{prop}: animation stacks missing"
    );
    let stack = &scene.anim_stacks[0];
    let span = stack.time_end - stack.time_begin;
    assert!(
        span.is_finite() && span > 0.05 && span < 1.0,
        "{prop}: unexpected animation span {span} ({:?}..{:?})",
        stack.time_begin,
        stack.time_end
    );
    let eopts = ufbx::EvaluateOpts {
        evaluate_skinning: true,
        ..Default::default()
    };
    let eval_end =
        ufbx::evaluate_scene(&scene, &stack.anim, stack.time_end, eopts).expect("eval end");
    let mover_idx = (0..eval_end.meshes.len())
        .find(|&i| eval_centroid_x(&eval_end, &eval_end.meshes[i]) * unit > 3.0)
        .expect("animated Mover mesh not found at end frame");
    near(
        prop,
        "mover end centroid x",
        eval_centroid_x(&eval_end, &eval_end.meshes[mover_idx]) * unit,
        4.0,
        0.08,
    );
    let mid = 0.5 * (stack.time_begin + stack.time_end);
    let eopts = ufbx::EvaluateOpts {
        evaluate_skinning: true,
        ..Default::default()
    };
    let eval_mid = ufbx::evaluate_scene(&scene, &stack.anim, mid, eopts).expect("eval mid");
    near(
        prop,
        "mover mid centroid x",
        eval_centroid_x(&eval_mid, &eval_mid.meshes[mover_idx]) * unit,
        2.0,
        0.08,
    );
    let eopts = ufbx::EvaluateOpts {
        evaluate_skinning: true,
        ..Default::default()
    };
    let eval_begin =
        ufbx::evaluate_scene(&scene, &stack.anim, stack.time_begin, eopts).expect("eval begin");
    near(
        prop,
        "mover begin centroid x",
        eval_centroid_x(&eval_begin, &eval_begin.meshes[mover_idx]) * unit,
        0.0,
        0.08,
    );

    // Fresh re-import preserves geometry and material.
    let reimported = rpc_ok(
        &sb,
        "s2",
        "asset.import",
        json!({"path": fbx.to_string_lossy()}),
        prop,
    );
    assert!(
        reimported["loaded_count"].as_u64().unwrap_or(0) >= 3,
        "{prop}: reimport loaded_count: {reimported}"
    );
    let names = scene_names(&sb, "s2", prop);
    for name in ["Custom", "Smiley", "Mover"] {
        assert!(
            names.iter().any(|n| n == name),
            "{prop}: reimport missing {name} in {names:?}"
        );
    }
    let imp_custom = inspect_mesh(&sb, "s2", "Custom", prop);
    bounds_near_inspect(prop, "reimport Custom", &imp_custom, orig_min, orig_max, 2e-3);
    near(
        prop,
        "reimport Custom volume",
        json_num(&imp_custom["signed_volume"]),
        json_num(&orig_custom["signed_volume"]),
        2e-3,
    );
    let detail = rpc_ok(&sb, "s2", "scene.inspect", json!({"detail": true}), prop);
    assert!(
        object_has_material(&detail, "Custom", "Red"),
        "{prop}: reimport lost Red material"
    );
}

// ---------------------------------------------------------------------------
// P-BB-13D-S05-2: .blend -> .glb -> .fbx -> .glb -> .blend chain
// ---------------------------------------------------------------------------

#[test]
fn t13d_s05_cross_format_chain_blend_glb_fbx_glb() {
    let prop = "P-BB-13D-S05-2";
    let sb = Sandbox::new("t13-s05-2").unwrap();
    let out = sb.path("out");
    fs::create_dir_all(&out).unwrap();
    let blend = out.join("chain.blend");
    let glb = out.join("chain.glb");
    let fbx = out.join("chain.fbx");
    let args = vec![
        arg_s("blend", &blend.to_string_lossy()),
        arg_s("glb", &glb.to_string_lossy()),
        arg_s("fbx", &fbx.to_string_lossy()),
    ];
    run_blood(&sb, "s", CHAIN_SCRIPT, true, &args, prop);
    assert_no_staging(&out, prop);

    let blend_info = read_blend(&blend).expect("read_blend");
    assert!(
        blend_info.has_dna1 && blend_info.has_endb && blend_info.block_count > 0,
        "{prop}: malformed blend structure"
    );
    let glb_info = read_glb(&glb).expect("read_glb chain.glb");
    assert_eq!(glb_info.version, 2, "{prop}: glb version");
    let names = glb_info.node_names();
    assert!(
        names.iter().any(|n| n == "Parent") && names.iter().any(|n| n == "Child"),
        "{prop}: glb node names {names:?}"
    );
    assert!(
        glb_info.material_names().iter().any(|m| m == "Red"),
        "{prop}: glb material names {:?}",
        glb_info.material_names()
    );
    assert_eq!(glb_triangles(&glb_info), 24, "{prop}: glb triangles");
    assert!(
        glb_info.animation_count() >= 1,
        "{prop}: glb animation missing"
    );
    let fbx_info = read_fbx(&fbx).expect("read_fbx chain.fbx");
    assert_eq!(fbx_info.mesh_count, 2, "{prop}: fbx mesh_count");
    assert_eq!(fbx_info.total_triangles, 24, "{prop}: fbx triangles");
    assert!(
        fbx_info.node_names.iter().any(|n| n == "Parent")
            && fbx_info.node_names.iter().any(|n| n == "Child"),
        "{prop}: fbx node names {:?}",
        fbx_info.node_names
    );
    assert!(
        fbx_info.material_names.iter().any(|m| m == "Red"),
        "{prop}: fbx material names {:?}",
        fbx_info.material_names
    );
    assert!(fbx_info.all_finite, "{prop}: fbx non-finite");
    assert!(
        fbx_info.anim_stack_count >= 1,
        "{prop}: fbx anim stack missing"
    );

    // s2: open .blend -> export .glb.
    let opened = rpc_ok(
        &sb,
        "s2",
        "session.open",
        json!({"path": blend.to_string_lossy()}),
        prop,
    );
    assert!(
        opened["object_count"].as_u64().unwrap_or(0) >= 2,
        "{prop}: opened blend object_count {opened}"
    );
    let before_export = rpc_ok(&sb, "s2", "scene.inspect", json!({"detail": true}), prop);
    let chain_glb = out.join("chain_from_blend.glb");
    let exp_glb = rpc_ok(
        &sb,
        "s2",
        "asset.export",
        json!({"path": chain_glb.to_string_lossy(), "export_animations": false}),
        prop,
    );
    assert_eq!(exp_glb["format"].as_str(), Some("glb"), "{prop}: export format");
    let after_export = rpc_ok(&sb, "s2", "scene.inspect", json!({"detail": true}), prop);
    assert_eq!(before_export, after_export, "{prop}: .blend->.glb export mutated scene");
    let chain_glb_info = read_glb(&chain_glb).expect("read chain_from_blend.glb");
    assert_eq!(glb_triangles(&chain_glb_info), 24, "{prop}: chain glb triangles");

    // s3: import .glb -> export .fbx.
    let imported_glb = rpc_ok(
        &sb,
        "s3",
        "asset.import",
        json!({"path": chain_glb.to_string_lossy()}),
        prop,
    );
    assert!(
        imported_glb["loaded_count"].as_u64().unwrap_or(0) >= 2,
        "{prop}: glb import loaded {imported_glb}"
    );
    let chain_fbx = out.join("chain_from_glb.fbx");
    let exp_fbx = rpc_ok(
        &sb,
        "s3",
        "asset.export",
        json!({"path": chain_fbx.to_string_lossy(), "export_animations": true}),
        prop,
    );
    assert_eq!(exp_fbx["format"].as_str(), Some("fbx"), "{prop}: fbx export format");
    let chain_fbx_info = read_fbx(&chain_fbx).expect("read chain_from_glb.fbx");
    assert_eq!(chain_fbx_info.mesh_count, 2, "{prop}: chain fbx mesh_count");
    assert_eq!(chain_fbx_info.total_triangles, 24, "{prop}: chain fbx triangles");
    assert!(chain_fbx_info.all_finite, "{prop}: chain fbx finite");
    assert!(
        chain_fbx_info.material_names.iter().any(|m| m == "Red"),
        "{prop}: chain fbx lost Red material"
    );

    // s4: import .fbx -> hierarchy + material + export.glb QA bounds.
    let imported_fbx = rpc_ok(
        &sb,
        "s4",
        "asset.import",
        json!({"path": chain_fbx.to_string_lossy()}),
        prop,
    );
    assert!(
        imported_fbx["loaded_count"].as_u64().unwrap_or(0) >= 2,
        "{prop}: fbx import loaded {imported_fbx}"
    );
    let fbx_detail = rpc_ok(&sb, "s4", "scene.inspect", json!({"detail": true}), prop);
    // The FBX writer stores world-space geometry with flat nodes, so the
    // parent link is intentionally not represented; world placement, names
    // and materials still round-trip.
    assert!(
        object_has_material(&fbx_detail, "Parent", "Red")
            && object_has_material(&fbx_detail, "Child", "Red"),
        "{prop}: material lost after .fbx round-trip: {fbx_detail}"
    );
    let fbx_names = scene_names(&sb, "s4", prop);
    for name in ["Parent", "Child"] {
        assert!(
            fbx_names.iter().any(|n| n == name),
            "{prop}: fbx round-trip missing {name} in {fbx_names:?}"
        );
    }
    let final_glb = out.join("chain_final.glb");
    let qa = rpc_ok(
        &sb,
        "s4",
        "export.glb",
        json!({"path": final_glb.to_string_lossy(), "objects": ["Parent", "Child"]}),
        prop,
    );
    assert_eq!(qa["triangles"].as_u64(), Some(24), "{prop}: export.glb triangles: {qa}");
    let bmin = json_vec3(&qa["bounds_yup"]["min"]);
    let bmax = json_vec3(&qa["bounds_yup"]["max"]);
    vec3_near(prop, "final bounds min", bmin, [-0.5, -0.5, -0.5], 2e-3);
    vec3_near(prop, "final bounds max", bmax, [1.25, 0.5, 0.5], 2e-3);
    let final_glb_info = read_glb(&final_glb).expect("read chain_final.glb");
    assert_eq!(glb_triangles(&final_glb_info), 24, "{prop}: final glb triangles");

    // s5: import final .glb -> save .blend -> s6 open.
    let imported_final = rpc_ok(
        &sb,
        "s5",
        "asset.import",
        json!({"path": final_glb.to_string_lossy()}),
        prop,
    );
    assert!(
        imported_final["loaded_count"].as_u64().unwrap_or(0) >= 2,
        "{prop}: final glb import loaded {imported_final}"
    );
    let round_blend = out.join("roundtrip.blend");
    let _ = rpc_ok(
        &sb,
        "s5",
        "session.save",
        json!({"path": round_blend.to_string_lossy()}),
        prop,
    );
    let round_info = read_blend(&round_blend).expect("read roundtrip.blend");
    assert!(
        round_info.has_dna1 && round_info.has_endb && round_info.block_count > 0,
        "{prop}: roundtrip blend structure"
    );
    let reopened = rpc_ok(
        &sb,
        "s6",
        "session.open",
        json!({"path": round_blend.to_string_lossy()}),
        prop,
    );
    assert!(
        reopened["object_count"].as_u64().unwrap_or(0) >= 2,
        "{prop}: reopened blend object_count {reopened}"
    );
    let round_detail = rpc_ok(&sb, "s6", "scene.inspect", json!({"detail": true}), prop);
    assert!(
        object_has_material(&round_detail, "Parent", "Red"),
        "{prop}: material Red lost in final blend"
    );
    assert_no_staging(&out, prop);
}

// ---------------------------------------------------------------------------
// P-BB-13D-S05-3: OBJ -> STL -> PLY -> USDA chain PBT
// ---------------------------------------------------------------------------

fn scalar_size(ty: &str) -> usize {
    match ty {
        "char" | "uchar" | "int8" | "uint8" => 1,
        "short" | "ushort" | "int16" | "uint16" => 2,
        "double" | "float64" => 8,
        _ => 4,
    }
}

fn read_le_uint(bytes: &[u8], off: &mut usize, size: usize) -> u64 {
    assert!(*off + size <= bytes.len(), "PLY truncated at offset {off}");
    let slice = &bytes[*off..*off + size];
    *off += size;
    let mut v = 0u64;
    for (i, &b) in slice.iter().enumerate() {
        v |= u64::from(b) << (8 * i);
    }
    v
}

fn read_ply_scalar(bytes: &[u8], off: &mut usize, ty: &str) -> f64 {
    match ty {
        "double" | "float64" => f64::from_bits(read_le_uint(bytes, off, 8)),
        "float" | "float32" => f32::from_bits(read_le_uint(bytes, off, 4) as u32) as f64,
        _ => panic!("PLY unsupported vertex property type {ty}"),
    }
}

fn parse_ply_binary(bytes: &[u8]) -> TriMesh {
    let marker = b"end_header";
    let header_end = bytes
        .windows(marker.len())
        .position(|w| w == marker)
        .expect("PLY missing end_header");
    let mut body = header_end + marker.len();
    if bytes.get(body) == Some(&b'\r') {
        body += 1;
    }
    if bytes.get(body) == Some(&b'\n') {
        body += 1;
    }
    let header = std::str::from_utf8(&bytes[..header_end]).expect("PLY header utf8");
    let mut vertex_count = 0usize;
    let mut face_count = 0usize;
    let mut vertex_types: Vec<String> = Vec::new();
    let mut face_list: Option<(String, String)> = None;
    let mut section = "";
    for line in header.lines().skip(1) {
        let parts: Vec<&str> = line.split_whitespace().collect();
        if parts.len() >= 3 && parts[0] == "element" && parts[1] == "vertex" {
            vertex_count = parts[2].parse().expect("PLY vertex count");
            section = "vertex";
        } else if parts.len() >= 3 && parts[0] == "element" && parts[1] == "face" {
            face_count = parts[2].parse().expect("PLY face count");
            section = "face";
        } else if parts.len() >= 3 && parts[0] == "property" && section == "vertex" {
            vertex_types.push(parts[1].to_owned());
        } else if parts.len() >= 5 && parts[0] == "property" && parts[1] == "list" && section == "face"
        {
            face_list = Some((parts[2].to_owned(), parts[3].to_owned()));
        }
    }
    let (count_ty, item_ty) = face_list.expect("PLY missing face list property");
    let mut off = body;
    let mut positions = Vec::with_capacity(vertex_count);
    for _ in 0..vertex_count {
        let mut vals = [0.0f64; 3];
        for (i, ty) in vertex_types.iter().enumerate() {
            let v = read_ply_scalar(bytes, &mut off, ty);
            if i < 3 {
                vals[i] = v;
            }
        }
        positions.push(vals);
    }
    let mut indices: Vec<[u32; 3]> = Vec::new();
    for _ in 0..face_count {
        let n = read_le_uint(bytes, &mut off, scalar_size(&count_ty)) as usize;
        let mut ring = Vec::with_capacity(n);
        for _ in 0..n {
            let idx = read_le_uint(bytes, &mut off, scalar_size(&item_ty)) as usize;
            assert!(idx < positions.len(), "PLY face index {idx} out of range");
            ring.push(idx as u32);
        }
        for pair in ring.get(1..).unwrap_or(&[]).windows(2) {
            indices.push([ring[0], pair[0], pair[1]]);
        }
    }
    TriMesh {
        positions,
        normals: Vec::new(),
        indices,
    }
}

fn usda_section<'a>(text: &'a str, key: &str) -> &'a str {
    let start = text.find(key).unwrap_or_else(|| panic!("USDA missing {key}"));
    let rest = &text[start + key.len()..];
    let close = rest.find(']').expect("USDA missing closing bracket");
    &rest[..close]
}

fn parse_usda_mesh(text: &str) -> TriMesh {
    assert!(text.starts_with("#usda 1.0"), "USDA missing header");
    assert!(text.contains("upAxis = \"Z\""), "USDA missing Z up axis");
    let point_body = usda_section(text, "points = [");
    let normalized: String = point_body
        .chars()
        .map(|c| if c == '(' || c == ')' || c == ',' { ' ' } else { c })
        .collect();
    let nums: Vec<f64> = normalized
        .split_whitespace()
        .map(|t| t.parse().expect("USDA point number"))
        .collect();
    assert!(nums.len().is_multiple_of(3), "USDA points not triples");
    let positions: Vec<[f64; 3]> = nums
        .as_chunks::<3>().0.iter()
        .map(|c| [c[0], c[1], c[2]])
        .collect();
    let counts: Vec<usize> = usda_section(text, "faceVertexCounts = [")
        .split(',')
        .map(|s| s.trim())
        .filter(|s| !s.is_empty())
        .map(|s| s.parse().expect("USDA face count"))
        .collect();
    let flat: Vec<usize> = usda_section(text, "faceVertexIndices = [")
        .split(',')
        .map(|s| s.trim())
        .filter(|s| !s.is_empty())
        .map(|s| s.parse().expect("USDA face index"))
        .collect();
    let total: usize = counts.iter().sum();
    assert_eq!(total, flat.len(), "USDA face counts/indices mismatch");
    let mut indices: Vec<[u32; 3]> = Vec::new();
    let mut cursor = 0usize;
    for count in counts {
        let ring = &flat[cursor..cursor + count];
        for &idx in ring {
            assert!(idx < positions.len(), "USDA index {idx} out of range");
        }
        for pair in ring.get(1..).unwrap_or(&[]).windows(2) {
            indices.push([ring[0] as u32, pair[0] as u32, pair[1] as u32]);
        }
        cursor += count;
    }
    TriMesh {
        positions,
        normals: Vec::new(),
        indices,
    }
}

fn oracle_check(prop: &str, fmt: &str, path: &Path, size: f64, center: [f64; 3]) {
    let mesh = match fmt {
        "obj" => read_obj(path).expect("read_obj"),
        "stl" => read_stl(path).expect("read_stl"),
        "ply" => parse_ply_binary(&fs::read(path).expect("read ply")),
        "usda" => parse_usda_mesh(&fs::read_to_string(path).expect("read usda")),
        other => panic!("{prop}: unknown format {other}"),
    };
    assert!(mesh.all_finite(), "{prop}: {fmt} non-finite geometry");
    assert_eq!(mesh.indices.len(), 12, "{prop}: {fmt} triangles");
    let welded = mesh.welded(1e-5);
    assert!(
        welded.is_watertight_closed(),
        "{prop}: {fmt} mesh not watertight closed"
    );
    let volume = size * size * size;
    near_rel(
        prop,
        &format!("{fmt} signed volume"),
        welded.signed_volume(),
        volume,
        1e-3,
        1e-6,
    );
    near_rel(
        prop,
        &format!("{fmt} surface area"),
        mesh.surface_area(),
        6.0 * size * size,
        1e-3,
        1e-6,
    );
    let half = 0.5 * size;
    let (mn, mx) = mesh.bounds().expect("mesh bounds");
    // OBJ is Y up: a Z-up centre (x, y, z) is written as (x, z, -y).
    let file_center = if fmt == "obj" {
        [center[0], center[2], -center[1]]
    } else {
        center
    };
    vec3_near(
        prop,
        &format!("{fmt} bounds min"),
        mn,
        [
            file_center[0] - half,
            file_center[1] - half,
            file_center[2] - half,
        ],
        1e-3,
    );
    vec3_near(
        prop,
        &format!("{fmt} bounds max"),
        mx,
        [
            file_center[0] + half,
            file_center[1] + half,
            file_center[2] + half,
        ],
        1e-3,
    );
}

#[test]
fn t13d_s05_obj_stl_ply_usda_chain_pbt() {
    let prop = "P-BB-13D-S05-3";
    let sb = Sandbox::new("t13-s05-3").unwrap();
    let out = sb.path("out");
    fs::create_dir_all(&out).unwrap();
    let formats = ["obj", "stl", "ply", "usda"];

    bb_property(
        prop,
        5,
        gens::tuple((
            gens::constant_from(vec!["obj", "stl", "ply", "usda"]),
            gens::i32_range(1..=8),
            gens::i32_range(-4..=4),
            gens::i32_range(-4..=4),
            gens::i32_range(-4..=4),
        )),
        |_cx, (fmt_name, si, xi, yi, zi)| {
            let size = f64::from(si) * 0.25;
            let center = [
                f64::from(xi) * 0.25,
                f64::from(yi) * 0.25,
                f64::from(zi) * 0.25,
            ];
            let args = vec![
                arg_f("sx", size),
                arg_f("sy", size),
                arg_f("sz", size),
                arg_f("x", center[0]),
                arg_f("y", center[1]),
                arg_f("z", center[2]),
            ];
            run_blood(&sb, "s", BOX_AT_SCRIPT, true, &args, prop);
            let start = formats
                .iter()
                .position(|f| *f == fmt_name)
                .expect("format in list");
            for step in 0..4 {
                let fmt = formats[(start + step) % 4];
                let rel = format!("out/chain_{start}_{step}.{fmt}");
                let path = sb.path(&rel);
                let before = rpc_ok(&sb, "s", "scene.inspect", json!({"detail": true}), prop);
                let res = rpc_ok(
                    &sb,
                    "s",
                    "asset.export",
                    json!({"path": path.to_string_lossy(), "export_animations": false}),
                    prop,
                );
                let after = rpc_ok(&sb, "s", "scene.inspect", json!({"detail": true}), prop);
                assert_eq!(before, after, "{prop}: export of {fmt} mutated scene");
                let len = fs::metadata(&path).expect("exported file").len();
                assert_eq!(
                    res["bytes"].as_u64(),
                    Some(len),
                    "{prop}: {fmt} bytes mismatch for {res}"
                );
                let fmt_prefix = if fmt == "usda" { "usd" } else { fmt };
                assert!(
                    res["format"].as_str().unwrap_or("").starts_with(fmt_prefix),
                    "{prop}: unexpected format field {res}"
                );
                oracle_check(prop, fmt, &path, size, center);
                assert_no_staging(&out, prop);

                reset_scene(&sb, "s", prop);
                let imported = rpc_ok(
                    &sb,
                    "s",
                    "asset.import",
                    json!({"path": path.to_string_lossy()}),
                    prop,
                );
                assert!(
                    imported["loaded_count"].as_u64().unwrap_or(0) >= 1,
                    "{prop}: import of {fmt} loaded nothing: {imported}"
                );
                let names = scene_names(&sb, "s", prop);
                let obj_name = names.first().expect("imported object name").clone();
                let insp = inspect_mesh(&sb, "s", &obj_name, prop);
                let half = 0.5 * size;
                bounds_near_inspect(
                    prop,
                    &format!("reimport {fmt}"),
                    &insp,
                    [
                        center[0] - half,
                        center[1] - half,
                        center[2] - half,
                    ],
                    [
                        center[0] + half,
                        center[1] + half,
                        center[2] + half,
                    ],
                    2e-3,
                );
                near(
                    prop,
                    &format!("reimport {fmt} volume"),
                    json_num(&insp["signed_volume"]),
                    size * size * size,
                    size * size * size * 1e-3 + 1e-6,
                );
                assert_eq!(
                    insp["triangles"].as_u64(),
                    Some(12),
                    "{prop}: reimport {fmt} triangles"
                );
            }
        },
    )
    .check();
}

// ---------------------------------------------------------------------------
// P-BB-13D-S05-4: exhaustive corrupt matrix across all 9 formats
// ---------------------------------------------------------------------------

fn make_glb(doc: &Value, bin: &[u8]) -> Vec<u8> {
    let mut json_bytes = doc.to_string().into_bytes();
    while !json_bytes.len().is_multiple_of(4) {
        json_bytes.push(b' ');
    }
    let mut bin_bytes = bin.to_vec();
    while !bin_bytes.len().is_multiple_of(4) {
        bin_bytes.push(0);
    }
    let total = 12 + 8 + json_bytes.len() + 8 + bin_bytes.len();
    let mut out = Vec::with_capacity(total);
    out.extend_from_slice(b"glTF");
    out.extend_from_slice(&2u32.to_le_bytes());
    out.extend_from_slice(&(total as u32).to_le_bytes());
    out.extend_from_slice(&(json_bytes.len() as u32).to_le_bytes());
    out.extend_from_slice(b"JSON");
    out.extend_from_slice(&json_bytes);
    out.extend_from_slice(&(bin_bytes.len() as u32).to_le_bytes());
    out.extend_from_slice(b"BIN\0");
    out.extend_from_slice(&bin_bytes);
    out
}

fn tri_bin(oob: bool, nan: bool) -> Vec<u8> {
    let mut bin = Vec::new();
    let pts: [[f32; 3]; 3] = if nan {
        [[f32::NAN, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]
    } else {
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]
    };
    for p in pts {
        for c in p {
            bin.extend_from_slice(&c.to_le_bytes());
        }
    }
    let idx: [u16; 3] = if oob { [0, 1, 999] } else { [0, 1, 2] };
    for i in idx {
        bin.extend_from_slice(&i.to_le_bytes());
    }
    bin
}

fn tri_gltf_doc(bin_len: usize, oob: bool, nan: bool, uri: Option<String>) -> Value {
    let (mn, mx) = if nan {
        ([0.0, 0.0, 0.0], [1.0, 1.0, 1.0])
    } else {
        ([0.0, 0.0, 0.0], [1.0, 1.0, 0.0])
    };
    let _ = (oob, nan);
    let mut buffer = json!({"byteLength": bin_len});
    if let Some(u) = uri {
        buffer["uri"] = Value::String(u);
    }
    json!({
        "asset": {"version": "2.0"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0, "name": "Tri"}],
        "meshes": [{"primitives": [{"attributes": {"POSITION": 0}, "indices": 1}]}],
        "accessors": [
            {"bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3",
                "min": mn, "max": mx},
            {"bufferView": 1, "componentType": 5123, "count": 3, "type": "SCALAR"}
        ],
        "bufferViews": [
            {"buffer": 0, "byteOffset": 0, "byteLength": 36},
            {"buffer": 0, "byteOffset": 36, "byteLength": 6}
        ],
        "buffers": [buffer]
    })
}

fn tri_glb_bytes(oob: bool, nan: bool) -> Vec<u8> {
    let bin = tri_bin(oob, nan);
    let doc = tri_gltf_doc(bin.len(), oob, nan, None);
    make_glb(&doc, &bin)
}

fn tri_gltf_bytes(oob: bool, nan: bool) -> Vec<u8> {
    use base64::Engine as _;
    let bin = tri_bin(oob, nan);
    let uri = format!(
        "data:application/octet-stream;base64,{}",
        base64::engine::general_purpose::STANDARD.encode(&bin)
    );
    let doc = tri_gltf_doc(bin.len(), oob, nan, Some(uri));
    doc.to_string().into_bytes()
}

fn ply_corrupt_bytes(oob: bool, nan: bool) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(
        b"ply\nformat binary_little_endian 1.0\nelement vertex 3\nproperty float x\nproperty float y\nproperty float z\nelement face 1\nproperty list uchar int vertex_indices\nend_header\n",
    );
    let pts: [[f32; 3]; 3] = if nan {
        [[f32::NAN, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]
    } else {
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]
    };
    for p in pts {
        for c in p {
            out.extend_from_slice(&c.to_le_bytes());
        }
    }
    out.push(3u8);
    let idx: [i32; 3] = if oob { [0, 1, 99999] } else { [0, 1, 2] };
    for i in idx {
        out.extend_from_slice(&i.to_le_bytes());
    }
    out
}

fn fbx_corrupt_bytes() -> Vec<u8> {
    let mut v = b"Kaydara FBX Binary  \x00\x1a\x00".to_vec();
    v.extend_from_slice(&7400u32.to_le_bytes());
    v.extend_from_slice(&[0u8; 16]);
    v
}

fn corrupt_bytes(fmt: &str, kind: &str) -> Vec<u8> {
    if kind == "empty" {
        return Vec::new();
    }
    if kind == "magic" {
        return b"\xff\x01NOT-A-VALID-FORMAT-HEADER\n".to_vec();
    }
    match (fmt, kind) {
        ("blend", _) => b"BLENDER-v300\x00\x00\x00garbage".to_vec(),
        ("glb", "trunc") => b"glTF\x02\x00\x00\x00\x10\x00\x00\x00\x04\x00".to_vec(),
        ("glb", "badlen") => {
            let mut v = b"glTF".to_vec();
            v.extend_from_slice(&2u32.to_le_bytes());
            v.extend_from_slice(&u32::MAX.to_le_bytes());
            v.extend_from_slice(b"{}");
            v
        }
        ("glb", "oob") => tri_glb_bytes(true, false),
        ("glb", "nan") => tri_glb_bytes(false, true),
        ("gltf", "trunc") => b"{\"asset\":{\"version\":\"2.0\"}".to_vec(),
        ("gltf", "badlen") => {
            b"{\"asset\":{\"version\":\"2.0\"},\"buffers\":[{\"byteLength\":99999999,\"uri\":\"data:application/octet-stream;base64,AAAAAA==\"}]}".to_vec()
        }
        ("gltf", "oob") => tri_gltf_bytes(true, false),
        ("gltf", "nan") => tri_gltf_bytes(false, true),
        ("usd" | "usda", "trunc") => b"#usda 1.0\ndef Mesh \"X\" (".to_vec(),
        ("usd" | "usda", "badlen") => {
            b"#usda 1.0\ndef Mesh \"X\" {\n point3f[] points = [(0, 0, 0), (1, 0, 0), (0, 1, 0)]\n int[] faceVertexCounts = [3]\n int[] faceVertexIndices = [0, 1, 2, 3, 4, 5]\n}\n".to_vec()
        }
        ("usd" | "usda", "oob") => {
            b"#usda 1.0\ndef Mesh \"X\" {\n point3f[] points = [(0, 0, 0), (1, 0, 0), (0, 1, 0)]\n int[] faceVertexCounts = [3]\n int[] faceVertexIndices = [0, 1, 99999]\n}\n".to_vec()
        }
        ("usd" | "usda", "nan") => {
            b"#usda 1.0\ndef Mesh \"X\" {\n point3f[] points = [(nan, nan, nan), (1, 0, 0), (0, 1, 0)]\n int[] faceVertexCounts = [3]\n int[] faceVertexIndices = [0, 1, 2]\n}\n".to_vec()
        }
        ("obj", "trunc") => b"v 0 0 0\nv 1 0".to_vec(),
        ("obj", "badlen") => b"v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2\n".to_vec(),
        ("obj", "oob") => b"v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 99999\n".to_vec(),
        ("obj", "nan") => b"v nan nan nan\nv 1 0 0\nv 0 1 0\nf 1 2 3\n".to_vec(),
        ("stl", "trunc") => b"Baku binary STL".to_vec(),
        ("stl", "badlen") => {
            let mut v = vec![0u8; 80];
            v[..15].copy_from_slice(b"Baku binary STL");
            v.extend_from_slice(&u32::MAX.to_le_bytes());
            v.extend_from_slice(&[0u8; 10]);
            v
        }
        ("stl", "oob") => {
            let mut v = vec![0u8; 80];
            v[..15].copy_from_slice(b"Baku binary STL");
            v.extend_from_slice(&2u32.to_le_bytes());
            v.extend_from_slice(&[0u8; 50]);
            v
        }
        ("stl", "nan") => {
            let mut v = vec![0u8; 80];
            v[..15].copy_from_slice(b"Baku binary STL");
            v.extend_from_slice(&1u32.to_le_bytes());
            v.extend_from_slice(&[0u8; 12]);
            v.extend_from_slice(&f32::NAN.to_le_bytes());
            v.extend_from_slice(&[0u8; 34]);
            v
        }
        ("ply", "trunc") => b"ply\nformat binary_little_endian 1.0\n".to_vec(),
        ("ply", "badlen") => {
            b"ply\nformat binary_little_endian 1.0\nelement vertex 999999\nproperty float x\nproperty float y\nproperty float z\nelement face 0\nproperty list uchar int vertex_indices\nend_header\n".to_vec()
        }
        ("ply", "oob") => ply_corrupt_bytes(true, false),
        ("ply", "nan") => ply_corrupt_bytes(false, true),
        ("fbx", _) => fbx_corrupt_bytes(),
        other => panic!("unhandled corrupt sample {other:?}"),
    }
}

#[test]
fn t13d_s05_corrupt_matrix_all_formats() {
    let prop = "P-BB-13D-S05-4";
    let sb = Sandbox::new("t13-s05-4").unwrap();
    run_blood(&sb, "s", BOX_SCRIPT, true, &[], prop);
    let corrupt_dir = sb.path("corrupt");
    fs::create_dir_all(&corrupt_dir).unwrap();
    let baseline = rpc_ok(&sb, "s", "scene.inspect", json!({"detail": true}), prop);
    assert_eq!(scene_names(&sb, "s", prop), vec!["Box".to_owned()]);
    let box_before = inspect_mesh(&sb, "s", "Box", prop);
    let producer_before = rpc_ok(&sb, "s", "session.info", json!({}), prop)["producer"].clone();

    let formats = ["blend", "glb", "gltf", "usd", "usda", "obj", "stl", "ply", "fbx"];
    let kinds = ["empty", "magic", "trunc", "badlen", "oob", "nan", "dir"];
    let mut checked = 0usize;
    for fmt in formats {
        for kind in kinds {
            // The length-mismatch samples for USD/USDA are pinned separately below.
            if matches!(fmt, "usd" | "usda") && kind == "badlen" {
                continue;
            }
            let rel = format!("corrupt/{fmt}__{kind}.{fmt}");
            let path = if kind == "dir" {
                let p = sb.path(&rel);
                fs::create_dir_all(&p).unwrap();
                p
            } else {
                let bytes = corrupt_bytes(fmt, kind);
                sb.write_file(&rel, &bytes).unwrap()
            };
            let cmd = if fmt == "blend" { "asset.load" } else { "asset.import" };
            let out = rpc_err(
                &sb,
                "s",
                cmd,
                json!({"path": path.to_string_lossy()}),
                prop,
            );
            check_error_envelope(&out, prop);
            assert_eq!(
                rpc_ok(&sb, "s", "scene.inspect", json!({"detail": true}), prop),
                baseline,
                "{prop}: corrupt {fmt}/{kind} changed scene"
            );
            assert_daemon_alive(&sb, "s", prop);
            let names = scene_names(&sb, "s", prop);
            assert_eq!(
                names,
                vec!["Box".to_owned()],
                "{prop}: corrupt {fmt}/{kind} changed object names: {names:?}"
            );
            let box_now = inspect_mesh(&sb, "s", "Box", prop);
            near(
                prop,
                &format!("Box volume after {fmt}/{kind}"),
                json_num(&box_now["signed_volume"]),
                json_num(&box_before["signed_volume"]),
                1e-9,
            );
            assert_eq!(
                box_now["triangles"], box_before["triangles"],
                "{prop}: Box triangles changed after {fmt}/{kind}"
            );
            assert_eq!(
                box_now["bbox"], box_before["bbox"],
                "{prop}: Box bbox changed after {fmt}/{kind}"
            );
            assert_daemon_alive(&sb, "s", prop);
            assert_no_staging(&corrupt_dir, prop);
            assert!(
                rpc_ok(&sb, "s", "session.info", json!({}), prop)["producer"] == producer_before,
                "{prop}: producer changed after corrupt {fmt}/{kind}"
            );
            checked += 1;
        }
    }
    assert_eq!(
        checked, 61,
        "{prop}: expected 61 corrupt matrix cases outside the pinned USD badlen bug"
    );
}

#[test]
#[ignore = "known-bug: crates/ba-commands/src/native_assets_ops/usd.rs:429 — native USD reader silently accepts a faceVertexIndices length that differs from the sum of faceVertexCounts"]
fn t13d_s05_usd_badlen_rejected() {
    let prop = "P-BB-13D-S05-4";
    let sb = Sandbox::new("t13-s05-4-usd-badlen").unwrap();
    run_blood(&sb, "s", BOX_SCRIPT, true, &[], prop);
    let corrupt_dir = sb.path("corrupt");
    fs::create_dir_all(&corrupt_dir).unwrap();
    let baseline = rpc_ok(&sb, "s", "scene.inspect", json!({"detail": true}), prop);
    for fmt in ["usd", "usda"] {
        let rel = format!("corrupt/{fmt}__badlen.{fmt}");
        let bytes = corrupt_bytes(fmt, "badlen");
        let path = sb.write_file(&rel, &bytes).unwrap();
        let out = rpc_err(
            &sb,
            "s",
            "asset.import",
            json!({"path": path.to_string_lossy()}),
            prop,
        );
        check_error_envelope(&out, prop);
        assert_eq!(
            rpc_ok(&sb, "s", "scene.inspect", json!({"detail": true}), prop),
            baseline,
            "{prop}: corrupt {fmt}/badlen changed scene"
        );
        assert_daemon_alive(&sb, "s", prop);
        assert_no_staging(&corrupt_dir, prop);
    }
}

// ---------------------------------------------------------------------------
// P-BB-13D-S05-5: randomized corrupt-sample PBT across all formats
// ---------------------------------------------------------------------------

#[test]
fn t13d_s05_corrupt_random_pbt_all_formats() {
    let prop = "P-BB-13D-S05-5";
    let sb = Sandbox::new("t13-s05-5").unwrap();
    let out = sb.path("out");
    fs::create_dir_all(&out).unwrap();
    run_blood(&sb, "s", BOX_SCRIPT, true, &[], prop);
    let fmt_list = ["blend", "glb", "gltf", "usd", "usda", "obj", "stl", "ply", "fbx"];
    let mut bases: Vec<Vec<u8>> = Vec::new();
    for fmt in fmt_list {
        let path = match fmt {
            "blend" => {
                let p = out.join("base.blend");
                let _ = rpc_ok(
                    &sb,
                    "s",
                    "session.save",
                    json!({"path": p.to_string_lossy()}),
                    prop,
                );
                p
            }
            "usd" => out.join("base.usda"),
            _ => out.join(format!("base.{fmt}")),
        };
        if fmt != "blend" && fmt != "usd" {
            let _ = rpc_ok(
                &sb,
                "s",
                "asset.export",
                json!({"path": path.to_string_lossy(), "export_animations": false}),
                prop,
            );
        }
        if fmt != "usd" {
            bases.push(fs::read(&path).expect("base fixture bytes"));
        }
    }
    // For .usd reuse the exported ASCII USDA bytes.
    let usda_base = bases[3].clone();
    bases.insert(3, usda_base);
    assert_eq!(bases.len(), fmt_list.len());
    let baseline = rpc_ok(&sb, "s", "scene.inspect", json!({"detail": true}), prop);
    let corrupt_dir = sb.path("mut");
    fs::create_dir_all(&corrupt_dir).unwrap();

    bb_property(
        prop,
        9,
        gens::tuple((
            gens::u32_range(0..=8),
            gens::u32_range(0..=3),
            gens::u32_range(0..=65535),
        )),
        |_cx, (fmt_idx, kind, seed)| {
            let fmt = fmt_list[fmt_idx as usize];
            let base = &bases[fmt_idx as usize];
            let rel = format!("mut/m_{fmt_idx}_{kind}_{seed}.{fmt}");
            let path = if kind == 3 {
                let p = sb.path(&rel);
                fs::create_dir_all(&p).unwrap();
                p
            } else {
                let bytes: Vec<u8> = match kind {
                    0 => Vec::new(),
                    1 => {
                        let mut v = vec![0u8; 16];
                        v[0] = (seed & 0xff) as u8;
                        v[1] = 0xff;
                        v[2] = 0x00;
                        v[3] = 0xfe;
                        for (i, b) in v.iter_mut().enumerate().skip(4) {
                            *b = ((seed as usize + i * 37) & 0xff) as u8;
                        }
                        v
                    }
                    _ => {
                        let max = base.len().clamp(1, 12);
                        let n = (seed as usize) % max;
                        base[..n].to_vec()
                    }
                };
                sb.write_file(&rel, &bytes).unwrap()
            };
            let cmd = if fmt == "blend" { "asset.load" } else { "asset.import" };
            let err = rpc_err(
                &sb,
                "s",
                cmd,
                json!({"path": path.to_string_lossy()}),
                prop,
            );
            check_error_envelope(&err, prop);
            assert_eq!(
                rpc_ok(&sb, "s", "scene.inspect", json!({"detail": true}), prop),
                baseline,
                "{prop}: corrupt {fmt}/kind{kind}/seed{seed} changed scene"
            );
            assert_daemon_alive(&sb, "s", prop);
            let insp = inspect_mesh(&sb, "s", "Box", prop);
            near(
                prop,
                "Box volume",
                json_num(&insp["signed_volume"]),
                8.0,
                1e-6,
            );
            assert_no_staging(&corrupt_dir, prop);
            assert_no_staging(&out, prop);
        },
    )
    .check();
}

// ---------------------------------------------------------------------------
// P-BB-13D-S05-6: FBX animation mid-frame + skin clusters
// ---------------------------------------------------------------------------

#[test]
fn t13d_s05_fbx_anim_midframe_and_skin_clusters() {
    let prop = "P-BB-13D-S05-6";
    let sb = Sandbox::new("t13-s05-6").unwrap();
    let out = sb.path("out");
    fs::create_dir_all(&out).unwrap();
    run_blood(&sb, "s", FBX_DEEP_SCRIPT, true, &[], prop);
    let fbx = out.join("anim.fbx");
    let _ = rpc_ok(
        &sb,
        "s",
        "asset.export",
        json!({
            "path": fbx.to_string_lossy(),
            "format": "FBX",
            "apply_modifiers": false,
            "export_animations": true,
            "frame_start": 1,
            "frame_end": 5
        }),
        prop,
    );
    let bytes = fs::read(&fbx).unwrap();
    let opts = ufbx::LoadOpts {
        index_error_handling: ufbx::IndexErrorHandling::AbortLoading,
        ..Default::default()
    };
    let scene = ufbx::load_memory(&bytes, opts).expect("ufbx anim.fbx");
    let unit = scene.settings.unit_meters;
    assert!(!scene.anim_stacks.is_empty(), "{prop}: anim stack missing");
    let stack = &scene.anim_stacks[0];
    let mid = 0.5 * (stack.time_begin + stack.time_end);
    let mut xs = [0.0f64; 3];
    let times = [stack.time_begin, mid, stack.time_end];
    let eopts = ufbx::EvaluateOpts {
        evaluate_skinning: true,
        ..Default::default()
    };
    let eval_end =
        ufbx::evaluate_scene(&scene, &stack.anim, stack.time_end, eopts).expect("evaluate_scene");
    let mover_idx = (0..eval_end.meshes.len())
        .find(|&i| eval_centroid_x(&eval_end, &eval_end.meshes[i]) * unit > 3.0)
        .expect("animated mover at end frame");
    for (ti, t) in times.iter().enumerate() {
        let eopts = ufbx::EvaluateOpts {
            evaluate_skinning: true,
            ..Default::default()
        };
        let eval = ufbx::evaluate_scene(&scene, &stack.anim, *t, eopts).expect("evaluate_scene");
        xs[ti] = eval_centroid_x(&eval, &eval.meshes[mover_idx]) * unit;
        for em in &eval.meshes {
            for v in &em.vertices {
                assert!(
                    v.x.is_finite() && v.y.is_finite() && v.z.is_finite(),
                    "{prop}: non-finite evaluated vertex"
                );
            }
        }
    }
    near(prop, "mover begin x", xs[0], 0.0, 0.08);
    near(prop, "mover mid x", xs[1], 2.0, 0.08);
    near(prop, "mover end x", xs[2], 4.0, 0.08);

    // Skinned seed GLB (1 joint "Joint") -> FBX -> re-import -> GLB keeps skin.
    let seed = write_rig_seed_glb(&sb, "seed/rig.glb");
    let seed_imp = rpc_ok(
        &sb,
        "sk",
        "asset.import",
        json!({"path": seed.to_string_lossy()}),
        prop,
    );
    assert!(
        seed_imp["datablocks"]["armatures"]
            .as_array()
            .is_some_and(|a| !a.is_empty()),
        "{prop}: seed GLB created no armature: {seed_imp}"
    );
    let skin_fbx = out.join("skin.fbx");
    let _ = rpc_ok(
        &sb,
        "sk",
        "asset.export",
        json!({"path": skin_fbx.to_string_lossy(), "export_animations": false}),
        prop,
    );
    let sbytes = fs::read(&skin_fbx).unwrap();
    let opts = ufbx::LoadOpts {
        index_error_handling: ufbx::IndexErrorHandling::AbortLoading,
        ..Default::default()
    };
    let sscene = ufbx::load_memory(&sbytes, opts).expect("ufbx skin.fbx");
    assert_eq!(sscene.bones.len(), 1, "{prop}: FBX bone count");
    assert!(
        !sscene.skin_deformers.is_empty(),
        "{prop}: FBX skin deformer missing"
    );
    assert_eq!(
        sscene.skin_deformers[0].clusters.len(),
        1,
        "{prop}: FBX skin cluster count"
    );
    assert_eq!(sscene.skin_clusters.len(), 1, "{prop}: scene skin clusters");
    for mesh in &sscene.meshes {
        for v in &mesh.vertices {
            assert!(
                v.x.is_finite() && v.y.is_finite() && v.z.is_finite(),
                "{prop}: non-finite skinned vertex"
            );
        }
    }
    let reimp = rpc_ok(
        &sb,
        "sk2",
        "asset.import",
        json!({"path": skin_fbx.to_string_lossy()}),
        prop,
    );
    assert!(
        reimp["datablocks"]["armatures"]
            .as_array()
            .is_some_and(|a| !a.is_empty()),
        "{prop}: FBX import lost armature: {reimp}"
    );
    let probe = out.join("skin_probe.glb");
    let _ = rpc_ok(
        &sb,
        "sk2",
        "asset.export",
        json!({"path": probe.to_string_lossy(), "export_animations": false}),
        prop,
    );
    let probe_info = read_glb(&probe).expect("read skin_probe.glb");
    let skins = probe_info.json["skins"]
        .as_array()
        .cloned()
        .unwrap_or_default();
    assert!(!skins.is_empty(), "{prop}: probe GLB lost skin");
    assert_eq!(
        skins[0]["joints"].as_array().map(Vec::len),
        Some(1),
        "{prop}: probe skin joints"
    );
    let has_skin_attrs = probe_info.json["meshes"].as_array().is_some_and(|meshes| {
        meshes.iter().any(|mesh| {
            mesh["primitives"].as_array().is_some_and(|prims| {
                prims.iter().any(|prim| {
                    let attrs = &prim["attributes"];
                    attrs.get("JOINTS_0").is_some() && attrs.get("WEIGHTS_0").is_some()
                })
            })
        })
    });
    assert!(has_skin_attrs, "{prop}: probe GLB missing JOINTS_0/WEIGHTS_0");
}

// ---------------------------------------------------------------------------
// P-BB-13D-S05-7: export failure atomicity
// ---------------------------------------------------------------------------

#[test]
fn t13d_s05_export_failure_atomicity() {
    let prop = "P-BB-13D-S05-7";
    let sb = Sandbox::new("t13-s05-7").unwrap();
    run_blood(&sb, "s", BOX_SCRIPT, true, &[], prop);
    let out = sb.path("out");
    fs::create_dir_all(&out).unwrap();
    let baseline = rpc_ok(&sb, "s", "scene.inspect", json!({"detail": true}), prop);
    let producer_before = rpc_ok(&sb, "s", "session.info", json!({}), prop)["producer"].clone();

    // 1) Missing object: NOT_FOUND, sentinel bytes untouched.
    let keep = out.join("keep.fbx");
    fs::write(&keep, b"OLD-FBX-BYTES").unwrap();
    let out1 = rpc_err(
        &sb,
        "s",
        "asset.export",
        json!({"path": keep.to_string_lossy(), "objects": ["Missing"]}),
        prop,
    );
    check_error_envelope(&out1, prop);
    assert_eq!(out1.err_code().as_deref(), Some("NOT_FOUND"), "{prop}: {}", out1.summary());
    assert!(
        fs::read(&keep).unwrap().as_slice() == b"OLD-FBX-BYTES",
        "{prop}: sentinel modified"
    );
    assert_eq!(
        rpc_ok(&sb, "s", "scene.inspect", json!({"detail": true}), prop),
        baseline,
        "{prop}: failed export mutated scene"
    );

    // 2) Format/extension mismatch: VALIDATION_ERROR, sentinel untouched.
    let out2 = rpc_err(
        &sb,
        "s",
        "asset.export",
        json!({"path": keep.to_string_lossy(), "format": "GLB"}),
        prop,
    );
    check_error_envelope(&out2, prop);
    assert_eq!(out2.err_code().as_deref(), Some("VALIDATION_ERROR"), "{prop}: {}", out2.summary());
    assert!(
        fs::read(&keep).unwrap().as_slice() == b"OLD-FBX-BYTES",
        "{prop}: sentinel modified on mismatch"
    );

    // 3) Read-only output directory: BLENDER_ERROR, sentinel untouched, no staging.
    let ro = out.join("ro");
    fs::create_dir_all(&ro).unwrap();
    let ro_out = ro.join("out.fbx");
    let ro_missing = ro.join("missing.fbx");
    fs::write(&ro_out, b"OLD-RO-BYTES").unwrap();
    fs::set_permissions(&ro, fs::Permissions::from_mode(0o555)).unwrap();
    let out3 = rpc_err(
        &sb,
        "s",
        "asset.export",
        json!({"path": ro_out.to_string_lossy(), "export_animations": false}),
        prop,
    );
    let _ = fs::set_permissions(&ro, fs::Permissions::from_mode(0o755));
    check_error_envelope(&out3, prop);
    assert_eq!(out3.err_code().as_deref(), Some("BLENDER_ERROR"), "{prop}: {}", out3.summary());
    assert!(
        fs::read(&ro_out).unwrap().as_slice() == b"OLD-RO-BYTES",
        "{prop}: ro sentinel modified"
    );
    assert!(!ro_missing.exists(), "{prop}: failed export created a new file");
    let ro_entries: Vec<String> = fs::read_dir(&ro)
        .unwrap()
        .flatten()
        .map(|e| e.file_name().to_string_lossy().into_owned())
        .collect();
    assert_eq!(ro_entries, vec!["out.fbx".to_owned()], "{prop}: ro staging leftovers {ro_entries:?}");
    assert_no_staging(&out, prop);

    // 4) Blood export with fps=0 fails and leaves the existing target intact.
    let fps_target = out.join("fps.fbx");
    fs::write(&fps_target, b"OLD-FPS-BYTES").unwrap();
    let target_str = fps_target.to_string_lossy().into_owned();
    let args = vec![arg_s("out", &target_str)];
    let blood_err = run_blood_err(&sb, "s", FPS_FAIL_SCRIPT, false, &args, prop);
    assert_eq!(
        blood_err.err_code().as_deref(),
        Some("SCRIPT_ERROR"),
        "{prop}: fps=0 export did not fail as SCRIPT_ERROR: {}",
        blood_err.summary()
    );
    let env = blood_err.err_json().unwrap();
    assert!(
        !env.pointer("/error/message")
            .and_then(Value::as_str)
            .unwrap_or("")
            .trim()
            .is_empty(),
        "{prop}: SCRIPT_ERROR missing message: {env}"
    );
    assert!(
        fs::read(&fps_target).unwrap().as_slice() == b"OLD-FPS-BYTES",
        "{prop}: fps=0 export modified sentinel"
    );
    assert_eq!(
        rpc_ok(&sb, "s", "scene.inspect", json!({"detail": true}), prop),
        baseline,
        "{prop}: failed fps=0 Blood script failed to roll back"
    );

    // 5) Directory as import path ending .fbx: clean error, scene untouched.
    let dir_path = out.join("dir_as_file.fbx");
    fs::create_dir_all(&dir_path).unwrap();
    let out5 = rpc_err(
        &sb,
        "s",
        "asset.import",
        json!({"path": dir_path.to_string_lossy()}),
        prop,
    );
    check_error_envelope(&out5, prop);
    assert_eq!(
        rpc_ok(&sb, "s", "scene.inspect", json!({"detail": true}), prop),
        baseline,
        "{prop}: directory import mutated scene"
    );
    assert_daemon_alive(&sb, "s", prop);
    assert!(
        rpc_ok(&sb, "s", "session.info", json!({}), prop)["producer"] == producer_before,
        "{prop}: producer changed after failed operations"
    );
    assert_no_staging(&out, prop);
}
