//! T07 deep submodule S09: shape keys, UV layers/unwrap, mesh attributes, bmesh_ops
//! preservation, and join transform/material/volume invariants.

use crate::common::{
    arg_b, arg_f, arg_s, blood_stdout, bounds_near_inspect, dist3, inspect_mesh, inspect_object,
    json_num, json_vec3, near, reset_scene, rpc_err_code, rpc_ok, run_blood, run_blood_err,
    scene_names,
};
use ba_tear_bb::oracles::{GlbInfo, read_glb};
use ba_tear_bb::{Sandbox, bb_property};
use serde_json::{Value, json};
use std::collections::BTreeSet;
use tear_pbt::prelude::*;

fn round4(value: f32) -> f64 {
    (f64::from(value) * 10_000.0).round() / 10_000.0
}

fn clamp01(value: f64) -> f64 {
    value.clamp(0.0, 1.0)
}

fn tag_values(stdout: &str, tag: &str) -> Vec<String> {
    let prefix = format!("{tag}=");
    stdout
        .lines()
        .filter_map(|line| line.strip_prefix(&prefix))
        .map(|raw| raw.trim().to_owned())
        .collect()
}

fn tag_floats(stdout: &str, tag: &str) -> Vec<f64> {
    tag_values(stdout, tag)
        .into_iter()
        .map(|raw| {
            raw.parse::<f64>()
                .unwrap_or_else(|e| panic!("bad float '{raw}' for tag {tag}: {e}"))
        })
        .collect()
}

fn tag_u64_one(stdout: &str, tag: &str) -> u64 {
    let values = tag_values(stdout, tag);
    assert_eq!(values.len(), 1, "expected exactly one '{tag}=' line in:\n{stdout}");
    values[0]
        .parse::<u64>()
        .unwrap_or_else(|e| panic!("bad integer '{}' for tag {tag}: {e}", values[0]))
}

fn json_positions(value: &Value) -> Vec<[f64; 3]> {
    value
        .as_array()
        .map(|items| items.iter().map(json_vec3).collect())
        .unwrap_or_default()
}

fn assert_positions_near(prop: &str, what: &str, got: &[[f64; 3]], want: &[[f64; 3]], tol: f64) {
    assert_eq!(
        got.len(),
        want.len(),
        "{prop}: {what}: position count mismatch ({} vs {})",
        got.len(),
        want.len()
    );
    for (index, (a, b)) in got.iter().zip(want).enumerate() {
        for (axis, (ga, wa)) in a.iter().zip(b).enumerate() {
            near(
                prop,
                &format!("{what}[{index}][{axis}]"),
                *ga,
                *wa,
                tol,
            );
        }
    }
}

fn assert_watertight(prop: &str, what: &str, inspected: &Value) {
    assert_eq!(
        inspected["watertight"].as_bool(),
        Some(true),
        "{prop}: {what}: not watertight: {inspected}"
    );
    assert_eq!(
        inspected["boundary_edges"].as_u64(),
        Some(0),
        "{prop}: {what}: boundary edges: {inspected}"
    );
    assert_eq!(
        inspected["non_manifold_edges"].as_u64(),
        Some(0),
        "{prop}: {what}: non-manifold edges: {inspected}"
    );
}

fn mesh_volume(prop: &str, inspected: &Value) -> f64 {
    let vol = json_num(&inspected["signed_volume"]);
    assert!(vol.is_finite(), "{prop}: non-finite signed_volume: {inspected}");
    vol
}

// ---------------------------------------------------------------------------
// GLB helpers
// ---------------------------------------------------------------------------

fn glb_vec2(glb: &GlbInfo, accessor_idx: usize) -> Vec<[f64; 2]> {
    let acc = &glb.json["accessors"][accessor_idx];
    assert_eq!(
        acc["componentType"].as_u64(),
        Some(5126),
        "accessor {accessor_idx} is not FLOAT (5126): {acc}"
    );
    assert_eq!(
        acc["type"].as_str(),
        Some("VEC2"),
        "accessor {accessor_idx} is not VEC2: {acc}"
    );
    let bv_idx = acc["bufferView"]
        .as_u64()
        .unwrap_or_else(|| panic!("accessor {accessor_idx} missing bufferView")) as usize;
    let bv = &glb.json["bufferViews"][bv_idx];
    let bv_off = bv["byteOffset"].as_u64().unwrap_or(0) as usize;
    let acc_off = acc["byteOffset"].as_u64().unwrap_or(0) as usize;
    let stride = bv["byteStride"].as_u64().unwrap_or(0) as usize;
    let count = acc["count"]
        .as_u64()
        .unwrap_or_else(|| panic!("accessor {accessor_idx} missing count")) as usize;
    let step = if stride == 0 { 8 } else { stride };
    let start = bv_off + acc_off;
    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        let off = start + i * step;
        assert!(
            off + 8 <= glb.bin.len(),
            "GLB VEC2 accessor {accessor_idx} truncated at sample {i}"
        );
        let u = f32::from_le_bytes(glb.bin[off..off + 4].try_into().expect("u bytes"));
        let v = f32::from_le_bytes(glb.bin[off + 4..off + 8].try_into().expect("v bytes"));
        out.push([f64::from(u), f64::from(v)]);
    }
    out
}

fn glb_node_primitive<'a>(glb: &'a GlbInfo, name: &str) -> &'a Value {
    let node = glb.json["nodes"]
        .as_array()
        .and_then(|nodes| nodes.iter().find(|n| n["name"].as_str() == Some(name)))
        .unwrap_or_else(|| panic!("GLB node '{name}' missing: {}", glb.json));
    let mesh_idx = node["mesh"]
        .as_u64()
        .unwrap_or_else(|| panic!("GLB node '{name}' has no mesh")) as usize;
    &glb.json["meshes"][mesh_idx]["primitives"][0]
}

fn glb_texcoord(glb: &GlbInfo, prim: &Value, layer: usize) -> Vec<[f64; 2]> {
    let key = format!("TEXCOORD_{layer}");
    let idx = prim["attributes"][&key]
        .as_u64()
        .unwrap_or_else(|| panic!("GLB primitive missing {key}: {prim}")) as usize;
    glb_vec2(glb, idx)
}

fn tri_uv_area(a: [f64; 2], b: [f64; 2], c: [f64; 2]) -> f64 {
    ((b[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (b[1] - a[1])).abs() * 0.5
}

fn check_glb_uvs(prop: &str, what: &str, glb: &GlbInfo, prim: &Value, layer: usize) -> Vec<[f64; 2]> {
    let uvs = glb_texcoord(glb, prim, layer);
    assert!(!uvs.is_empty(), "{prop}: {what}: TEXCOORD_{layer} empty");
    for (i, uv) in uvs.iter().enumerate() {
        assert!(
            uv[0].is_finite() && uv[1].is_finite(),
            "{prop}: {what}: TEXCOORD_{layer}[{i}] non-finite: {uv:?}"
        );
        assert!(
            (-1e-4..=1.0 + 1e-4).contains(&uv[0]) && (-1e-4..=1.0 + 1e-4).contains(&uv[1]),
            "{prop}: {what}: TEXCOORD_{layer}[{i}] outside [0,1]: {uv:?}"
        );
    }
    let indices = glb
        .read_indices(
            prim["indices"]
                .as_u64()
                .unwrap_or_else(|| panic!("{prop}: {what}: missing indices")) as usize,
        )
        .unwrap_or_else(|e| panic!("{prop}: {what}: read GLB indices: {e:#}"));
    assert!(!indices.is_empty(), "{prop}: {what}: no GLB indices");
    let mut max_area = 0.0_f64;
    for tri in indices.as_chunks::<3>().0 {
        let u0 = uvs[tri[0] as usize];
        let u1 = uvs[tri[1] as usize];
        let u2 = uvs[tri[2] as usize];
        let area = tri_uv_area(u0, u1, u2);
        assert!(
            area > 1e-8,
            "{prop}: {what}: collapsed UV triangle {tri:?} area={area} (layer {layer})"
        );
        max_area = max_area.max(area);
    }
    assert!(
        max_area > 1e-5,
        "{prop}: {what}: layer {layer} max UV triangle area too small: {max_area}"
    );
    uvs
}

fn uv_pair_set(uvs: &[[f64; 2]]) -> BTreeSet<(i64, i64)> {
    uvs.iter()
        .map(|uv| {
            (
                (uv[0] * 10_000.0).round() as i64,
                (uv[1] * 10_000.0).round() as i64,
            )
        })
        .collect()
}

// ---------------------------------------------------------------------------
// P-BB-07D-S09-1: shape-key superposition, clamping, persistence, GPU refusal
// ---------------------------------------------------------------------------

const SHAPEKEY_SCRIPT: &str = r#"use baku;

priv fn say(line: str) needs { std.sys.Stdio } {
    std.sys.Stdio.write_out(std.bytes.of_str("${line}\n")) ?? ()
}

pub fn run(s: baku.Scene) needs { baku.Baku, std.sys.Stdio } fails { baku.BaError } {
    let w1 = baku.arg_f32("w1", 0.0)
    let w2 = baku.arg_f32("w2", 0.0)
    let save = baku.arg_bool("save", false)
    let blend = baku.arg_str("blend", "sk.blend")
    let k = s.mesh("K",
        [0.0f32, 0.0, 0.0,  1.0, 0.0, 0.0,  0.0, 1.0, 0.0,  0.0, 0.0, 1.0],
        [0u32, 2u32, 1u32,  0u32, 1u32, 3u32,  1u32, 2u32, 3u32,  2u32, 0u32, 3u32])?
    let sk1 = k.shape_key("LiftX",
        [1.0f32, 0.0, 0.0,  1.0, 2.0, 0.0,  0.0, 1.0, 3.0,  -1.0, 0.0, 1.0])?
    let _ = sk1.set(w1)?
    let sk2 = k.shape_key("LiftZ",
        [0.0f32, 1.0, 0.0,  1.0, 0.0, 1.0,  0.0, 1.0, -0.5,  2.0, 0.0, 1.0])?
    let _ = sk2.set(w2)?
    let names = k.shape_keys()?
    for n in names { say("n=${n}") }
    let base = k.read_mesh()?
    let bpos = base.positions
    for v in bpos { say("b=${v}") }
    let md = k.read_evaluated_mesh()?
    let epos = md.positions
    for v in epos { say("e=${v}") }
    if save {
        s.save_blend_current(blend)?
        let s2 = baku.Scene.open_native(blend)?
        let k2 = s2.object("K")?
        let rnames = k2.shape_keys()?
        for n in rnames { say("rn=${n}") }
        let md2 = k2.read_evaluated_mesh()?
        let rpos = md2.positions
        for v in rpos { say("r=${v}") }
    }
}
"#;

const SHAPEKEY_ERR_SCRIPT: &str = r#"use baku;

pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let case = baku.arg_str("case", "dup")
    let k = s.mesh("E",
        [0.0f32, 0.0, 0.0,  1.0, 0.0, 0.0,  0.0, 1.0, 0.0,  0.0, 0.0, 1.0],
        [0u32, 2u32, 1u32,  0u32, 1u32, 3u32,  1u32, 2u32, 3u32,  2u32, 0u32, 3u32])?
    if case == "dup" {
        let _ = k.shape_key("Dup", [0.0f32, 0.0, 0.0,  1.0, 0.0, 0.0,  0.0, 1.0, 0.0,  0.0, 0.0, 1.0])?
        let _ = k.shape_key("Dup", [1.0f32, 0.0, 0.0,  1.0, 0.0, 0.0,  0.0, 1.0, 0.0,  0.0, 0.0, 1.0])?
    } else if case == "len" {
        let _ = k.shape_key("Bad", [0.0f32, 0.0, 0.0,  1.0, 0.0, 0.0,  0.0, 1.0, 0.0,  0.0, 0.0, 1.0,  0.0, 0.0])?
    } else if case == "unknown" {
        let _ = k.set_shape_key("Nope", 0.5)?
    }
}
"#;

#[test]
fn t07d_s09_shape_keys_superposition_clamp_identity_and_gpu_refusal() {
    let prop = "P-BB-07D-S09-1";
    let sb = Sandbox::new("t07-s09-1").expect("sandbox");
    let session = "s";

    let base: [[f64; 3]; 4] = [
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
    ];
    let d1: [[f64; 3]; 4] = [[1.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 3.0], [-1.0, 0.0, 0.0]];
    let d2: [[f64; 3]; 4] = [[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [0.0, 0.0, -0.5], [2.0, 0.0, 0.0]];
    let base_flat: Vec<f64> = base.iter().flatten().copied().collect();
    let expected_flat = |w1: f64, w2: f64| -> Vec<f64> {
        let (c1, c2) = (clamp01(w1), clamp01(w2));
        let mut out = Vec::with_capacity(12);
        for ((bv, v1), v2) in base.iter().zip(d1).zip(d2) {
            for ((b, x1), x2) in bv.iter().zip(v1).zip(v2) {
                out.push(b + c1 * x1 + c2 * x2);
            }
        }
        out
    };

    let blend_path = sb.path("sk.blend").to_string_lossy().into_owned();
    let names_expected: Vec<String> = ["Basis", "LiftX", "LiftZ"]
        .iter()
        .map(|s| (*s).to_owned())
        .collect();

    // Identity weights: stored mesh and evaluated mesh both equal base.
    let out = run_blood(
        &sb,
        session,
        SHAPEKEY_SCRIPT,
        true,
        &[arg_f("w1", 0.0), arg_f("w2", 0.0), arg_b("save", false), arg_s("blend", &blend_path)],
        prop,
    );
    let stdout = blood_stdout(&out).to_owned();
    let names = tag_values(&stdout, "n");
    assert_eq!(names, names_expected, "{prop}: shape key names");
    let base_read = tag_floats(&stdout, "b");
    let eval_read = tag_floats(&stdout, "e");
    assert_eq!(base_read.len(), 12, "{prop}: read_mesh positions length");
    assert_eq!(eval_read.len(), 12, "{prop}: evaluated positions length");
    for (i, (&got, &want)) in base_read.iter().zip(&base_flat).enumerate() {
        near(prop, &format!("identity read_mesh[{i}]"), got, want, 1e-6);
    }
    for (i, (&got, &want)) in eval_read.iter().zip(&expected_flat(0.0, 0.0)).enumerate() {
        near(prop, &format!("identity eval[{i}]"), got, want, 2e-4);
    }

    // Stored metadata and raw weights; GPU refusal and AUTO fallback.
    let insp = inspect_object(&sb, session, "K", prop);
    let blocks = insp["key_blocks"]
        .as_array()
        .unwrap_or_else(|| panic!("{prop}: key_blocks missing: {insp}"));
    assert_eq!(blocks.len(), 3, "{prop}: key block count: {insp}");
    let block_names: Vec<&str> = blocks.iter().filter_map(|b| b["name"].as_str()).collect();
    assert_eq!(block_names, vec!["Basis", "LiftX", "LiftZ"], "{prop}: key_blocks names");
    for block in blocks {
        near(prop, "slider_min", json_num(&block["slider_min"]), 0.0, 1e-6);
        near(prop, "slider_max", json_num(&block["slider_max"]), 1.0, 1e-6);
    }
    let gpu = rpc_err_code(
        &sb,
        session,
        "mesh.evaluate",
        json!({"objects": ["K"], "solver": "GPU"}),
        "INVALID_STATE",
        prop,
    );
    assert!(
        gpu.summary().to_lowercase().contains("shape keys"),
        "{prop}: GPU refusal should mention shape keys:\n{}",
        gpu.summary()
    );
    let auto = rpc_ok(
        &sb,
        session,
        "mesh.evaluate",
        json!({"objects": ["K"], "solver": "AUTO"}),
        prop,
    );
    assert_eq!(
        auto["results"][0]["solver"].as_str(),
        Some("BLENDER"),
        "{prop}: AUTO should fall back to BLENDER: {auto}"
    );
    let fallback = auto["results"][0]["fallback"].as_str().unwrap_or("");
    assert!(
        fallback.to_lowercase().contains("shape key"),
        "{prop}: AUTO fallback reason missing shape-key text: {auto}"
    );

    // Deterministic non-trivial cases: one key exact, saturation clamp, save/reopen.
    for (w1, w2, save) in [(1.0_f64, 0.0_f64, false), (2.5_f64, -0.5_f64, true)] {
        let args = vec![
            arg_f("w1", w1),
            arg_f("w2", w2),
            arg_b("save", save),
            arg_s("blend", &blend_path),
        ];
        let out = run_blood(&sb, session, SHAPEKEY_SCRIPT, true, &args, prop);
        let stdout = blood_stdout(&out).to_owned();
        let expected = expected_flat(w1, w2);
        let eval_read = tag_floats(&stdout, "e");
        assert_eq!(eval_read.len(), 12, "{prop}: eval length");
        for (i, (&got, &want)) in eval_read.iter().zip(&expected).enumerate() {
            near(prop, &format!("case({w1},{w2}) eval[{i}]"), got, want, 2e-4);
        }
        let base_read = tag_floats(&stdout, "b");
        for (i, (&got, &want)) in base_read.iter().zip(&base_flat).enumerate() {
            near(prop, &format!("case({w1},{w2}) base[{i}]"), got, want, 1e-6);
        }
        let insp = inspect_object(&sb, session, "K", prop);
        let blocks = insp["key_blocks"].as_array().cloned().unwrap_or_default();
        let stored: Vec<f64> = blocks
            .iter()
            .filter(|b| b["name"].as_str() != Some("Basis"))
            .map(|b| json_num(&b["value"]))
            .collect();
        assert_eq!(stored.len(), 2, "{prop}: stored block values: {insp}");
        near(prop, "stored w1 raw", stored[0], w1, 2e-3);
        near(prop, "stored w2 raw", stored[1], w2, 2e-3);
        let blender = rpc_ok(
            &sb,
            session,
            "mesh.evaluate",
            json!({"objects": ["K"], "solver": "BLENDER"}),
            prop,
        );
        let pts = json_positions(&blender["results"][0]["positions"]);
        assert_eq!(pts.len(), 4, "{prop}: BLENDER evaluated vertex count");
        let expected_pts: Vec<[f64; 3]> = (0..4)
            .map(|v| [expected[v * 3], expected[v * 3 + 1], expected[v * 3 + 2]])
            .collect();
        assert_positions_near(prop, "mesh.evaluate BLENDER", &pts, &expected_pts, 1e-3);
        if save {
            let reopened_names = tag_values(&stdout, "rn");
            assert_eq!(reopened_names, names_expected, "{prop}: reopened key names");
            let reopened = tag_floats(&stdout, "r");
            assert_eq!(reopened.len(), 12, "{prop}: reopened positions length");
            for (i, (&got, &want)) in reopened.iter().zip(&expected).enumerate() {
                near(prop, &format!("reopened eval[{i}]"), got, want, 2e-4);
            }
        }
    }

    // PBT: random weights over [-1.5, 2.5]^2 verify exact clamped superposition.
    let generator = gens::tuple((
        gens::f32_range(-1.5..=2.5),
        gens::f32_range(-1.5..=2.5),
    ));
    bb_property(prop, 6, generator, |_cx, (w1, w2)| {
        let w1 = round4(w1);
        let w2 = round4(w2);
        let args = vec![
            arg_f("w1", w1),
            arg_f("w2", w2),
            arg_b("save", false),
            arg_s("blend", &blend_path),
        ];
        let out = run_blood(&sb, session, SHAPEKEY_SCRIPT, true, &args, prop);
        let stdout = blood_stdout(&out).to_owned();
        let expected = expected_flat(w1, w2);
        let eval_read = tag_floats(&stdout, "e");
        assert_eq!(eval_read.len(), 12, "{prop}: eval length");
        for (i, (&got, &want)) in eval_read.iter().zip(&expected).enumerate() {
            near(
                prop,
                &format!("pbt({w1},{w2}) eval[{i}]"),
                got,
                want,
                2e-4,
            );
        }
        let base_read = tag_floats(&stdout, "b");
        assert_eq!(base_read.len(), 12, "{prop}: base length");
        for (i, (&got, &want)) in base_read.iter().zip(&base_flat).enumerate() {
            near(prop, &format!("pbt({w1},{w2}) base[{i}]"), got, want, 1e-6);
        }
        let insp = inspect_object(&sb, session, "K", prop);
        let blocks = insp["key_blocks"].as_array().cloned().unwrap_or_default();
        let stored: Vec<f64> = blocks
            .iter()
            .filter(|b| b["name"].as_str() != Some("Basis"))
            .map(|b| json_num(&b["value"]))
            .collect();
        assert_eq!(stored.len(), 2, "{prop}: pbt stored values: {insp}");
        near(prop, "pbt stored w1", stored[0], w1, 2e-3);
        near(prop, "pbt stored w2", stored[1], w2, 2e-3);
    })
    .check();

    // Error matrix on constant Blood script.
    for case in ["dup", "len", "unknown"] {
        let out = run_blood_err(
            &sb,
            session,
            SHAPEKEY_ERR_SCRIPT,
            true,
            &[arg_s("case", case)],
            prop,
        );
        assert!(
            !out.summary().is_empty(),
            "{prop}: error case {case} produced empty summary"
        );
    }
}

// ---------------------------------------------------------------------------
// P-BB-07D-S09-2: bmesh subdivide preserves shape keys, UVs, colors, attrs
// ---------------------------------------------------------------------------

const SUBDIV_PRE_SCRIPT: &str = r#"use baku;

pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let p = s.plane("P", 2.0, 2.0)?
    let sk = p.shape_key("LiftZ",
        [-1.0f32, -1.0, 1.0,  1.0, -1.0, 1.0,  1.0, 1.0, 1.0,  -1.0, 1.0, 1.0])?
    let _ = sk.set(1.0)?
    let _ = p.attr_set_colors("Tint", baku.Domain.Point, [1.0f32, 0.0, 0.0, 1.0,  0.0, 1.0, 0.0, 1.0,  0.0, 0.0, 1.0, 1.0,  1.0, 1.0, 1.0, 1.0])?
    let _ = p.attribute("heat", baku.Domain.Point, 1u32, [0.1f32, 0.2, 0.3, 0.4])?
    let _ = p.uv_add("Detail")?
    let _ = p.uv_named("Detail", [0.25f32, 0.25,  0.75, 0.25,  0.75, 0.75,  0.25, 0.75])?
    let _ = p.uv_add("Atlas")?
    let _ = p.uv_named("Atlas", [0.1f32, 0.2,  0.8, 0.2,  0.8, 0.7,  0.1, 0.7])?
}
"#;

const SUBDIV_READ_SCRIPT: &str = r#"use baku;

priv fn say(line: str) needs { std.sys.Stdio } {
    std.sys.Stdio.write_out(std.bytes.of_str("${line}\n")) ?? ()
}

pub fn run(s: baku.Scene) needs { baku.Baku, std.sys.Stdio } fails { baku.BaError } {
    let p = s.object("P")?
    let keys = p.shape_keys()?
    for n in keys { say("k=${n}") }
    let names = p.attr_names()?
    for n in names { say("a=${n}") }
    let generic = p.attributes()?
    for n in generic { say("g=${n}") }
    let layers = p.uv_layers()?
    for n in layers { say("u=${n}") }
    let cols = p.attr_read_colors("Tint")?
    for v in cols { say("c=${v}") }
    let md = p.read_evaluated_mesh()?
    let ppos = md.positions
    for v in ppos { say("x=${v}") }
}
"#;

#[test]
fn t07d_s09_bmesh_subdivide_preserves_shape_keys_uvs_colors_attrs() {
    let prop = "P-BB-07D-S09-2";
    let sb = Sandbox::new("t07-s09-2").expect("sandbox");
    let session = "s";
    run_blood(&sb, session, SUBDIV_PRE_SCRIPT, true, &[], prop);

    let subdiv = rpc_ok(
        &sb,
        session,
        "mesh.bmesh_ops",
        json!({
            "object": "P",
            "ops": [{"op": "subdivide", "cuts": 1, "smoothness": 0.0}],
        }),
        prop,
    );
    assert_eq!(subdiv["vertices"].as_u64(), Some(9), "{prop}: subdivide vertices: {subdiv}");
    assert_eq!(subdiv["polygons"].as_u64(), Some(4), "{prop}: subdivide polygons: {subdiv}");
    assert_eq!(subdiv["ops_applied"], json!(["subdivide"]), "{prop}: ops_applied");
    bounds_near_inspect(prop, "subdivide bbox", &subdiv, [-1.0, -1.0, 0.0], [1.0, 1.0, 0.0], 1e-4);

    let insp = inspect_object(&sb, session, "P", prop);
    let blocks = insp["key_blocks"].as_array().cloned().unwrap_or_default();
    assert_eq!(blocks.len(), 2, "{prop}: key blocks after subdivide: {insp}");
    assert_eq!(blocks[0]["name"].as_str(), Some("Basis"), "{prop}: basis block");
    assert_eq!(blocks[1]["name"].as_str(), Some("LiftZ"), "{prop}: LiftZ block");
    near(prop, "LiftZ value", json_num(&blocks[1]["value"]), 1.0, 1e-3);
    near(prop, "LiftZ slider_min", json_num(&blocks[1]["slider_min"]), 0.0, 1e-6);
    near(prop, "LiftZ slider_max", json_num(&blocks[1]["slider_max"]), 1.0, 1e-6);

    let out = run_blood(&sb, session, SUBDIV_READ_SCRIPT, false, &[], prop);
    let stdout = blood_stdout(&out).to_owned();
    let keys = tag_values(&stdout, "k");
    assert_eq!(keys, vec!["Basis".to_owned(), "LiftZ".to_owned()], "{prop}: readback keys");
    let attr_names: BTreeSet<String> = tag_values(&stdout, "a").into_iter().collect();
    for want in ["Tint", "Detail", "Atlas", "UVMap", "heat"] {
        assert!(attr_names.contains(want), "{prop}: attr_names missing {want}: {attr_names:?}");
    }
    let generic: BTreeSet<String> = tag_values(&stdout, "g").into_iter().collect();
    assert!(generic.contains("heat"), "{prop}: generic attributes missing heat: {generic:?}");
    for colored in ["Tint", "Detail", "Atlas", "UVMap"] {
        assert!(
            !generic.contains(colored),
            "{prop}: generic attributes should exclude {colored}: {generic:?}"
        );
    }
    let layers: BTreeSet<String> = tag_values(&stdout, "u").into_iter().collect();
    let want_layers: BTreeSet<String> = ["UVMap", "Detail", "Atlas"]
        .iter()
        .map(|s| (*s).to_owned())
        .collect();
    assert_eq!(layers, want_layers, "{prop}: uv layers");

    let cols = tag_floats(&stdout, "c");
    assert_eq!(cols.len(), 36, "{prop}: Tint point colors should be 9*4=36, got {}", cols.len());
    assert!(
        cols.iter().all(|v| v.is_finite() && (0.0..=1.0).contains(v)),
        "{prop}: Tint colors out of [0,1]: {cols:?}"
    );
    let original_colors: [[f64; 4]; 4] = [
        [1.0, 0.0, 0.0, 1.0],
        [0.0, 1.0, 0.0, 1.0],
        [0.0, 0.0, 1.0, 1.0],
        [1.0, 1.0, 1.0, 1.0],
    ];
    for want in original_colors {
        let found = (0..9).any(|i| {
            (0..4).all(|ch| (cols[i * 4 + ch] - want[ch]).abs() <= 1e-5)
        });
        assert!(found, "{prop}: original corner color {want:?} not preserved among {cols:?}");
    }

    let pos = tag_floats(&stdout, "x");
    assert_eq!(pos.len(), 27, "{prop}: evaluated positions should be 9*3=27");
    assert!(pos.iter().all(|v| v.is_finite()), "{prop}: non-finite evaluated position");
    for (v, xyz) in pos.as_chunks::<3>().0.iter().enumerate() {
        let x = xyz[0];
        let y = xyz[1];
        let z = xyz[2];
        assert!(
            (-1.001..=1.001).contains(&x) && (-1.001..=1.001).contains(&y),
            "{prop}: vertex {v} xy out of bounds: ({x},{y})"
        );
        near(prop, &format!("subdivided shape-key z[{v}]"), z, 1.0, 1e-5);
    }

    let glb_path = sb.path("subdiv.glb");
    let glb_path_s = glb_path.to_string_lossy().into_owned();
    let exported = rpc_ok(
        &sb,
        session,
        "export.glb",
        json!({"path": glb_path_s, "objects": ["P"]}),
        prop,
    );
    assert_eq!(exported["objects"].as_u64(), Some(1), "{prop}: exported objects: {exported}");
    let glb = read_glb(&glb_path).unwrap_or_else(|e| panic!("{prop}: read GLB: {e:#}"));
    let prim = glb_node_primitive(&glb, "P");
    for layer in 0..3 {
        let key = format!("TEXCOORD_{layer}");
        assert!(
            prim["attributes"].get(&key).is_some(),
            "{prop}: GLB primitive missing {key}: {prim}"
        );
        let _ = check_glb_uvs(prop, "P", &glb, prim, layer);
    }
    let mesh = glb.extract_mesh(0).unwrap_or_else(|e| panic!("{prop}: extract GLB mesh: {e:#}"));
    assert!(mesh.all_finite(), "{prop}: GLB mesh non-finite");
    assert!(!mesh.positions.is_empty(), "{prop}: GLB mesh empty");
    for p in &mesh.positions {
        near(prop, "GLB baked shape-key Y", p[1], 1.0, 1e-3);
        assert!(
            (-1.001..=1.001).contains(&p[0]) && (-1.001..=1.001).contains(&p[2]),
            "{prop}: GLB position out of bounds: {p:?}"
        );
    }
}

// ---------------------------------------------------------------------------
// P-BB-07D-S09-3: bmesh_ops volume/winding/smoothing/deform/merge invariants
// ---------------------------------------------------------------------------

const DEFORM_SCRIPT: &str = r#"use baku;

pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let _ = s.mesh("Sm",
        [0.0f32, 0.0, 0.0,  1.0, 0.0, 0.0,  0.0, 1.0, 0.0,  0.0, 0.0, 1.0],
        [0u32, 2u32, 1u32,  0u32, 1u32, 3u32,  1u32, 2u32, 3u32,  2u32, 0u32, 3u32])?
    let _ = s.box("G1", 1.0, 1.0, 1.0)?
    let _ = s.box("G2", 1.0, 1.0, 1.0)?
    let _ = s.box("N1", 1.0, 1.0, 1.0)?
    let _ = s.box("N2", 1.0, 1.0, 1.0)?
    let _ = s.box("N3", 1.0, 1.0, 1.0)?
    let _ = s.box("N0", 1.0, 1.0, 1.0)?
    let _ = s.mesh("Inv",
        [0.0f32, 0.0, 0.0,  1.0, 0.0, 0.0,  0.0, 1.0, 0.0,  0.0, 0.0, 1.0],
        [0u32, 2u32, 1u32,  0u32, 1u32, 3u32,  1u32, 2u32, 3u32,  2u32, 0u32, 3u32])?.recalc_normals(true)?
}
"#;

fn eval_positions(
    sb: &Sandbox,
    session: &str,
    name: &str,
    prop: &str,
) -> Vec<[f64; 3]> {
    let out = rpc_ok(
        sb,
        session,
        "mesh.evaluate",
        json!({"objects": [name], "solver": "BLENDER"}),
        prop,
    );
    json_positions(&out["results"][0]["positions"])
}

fn max_disp_from_unit_cube(positions: &[[f64; 3]]) -> f64 {
    const CUBE: [[f64; 3]; 8] = [
        [-0.5, -0.5, -0.5],
        [-0.5, -0.5, 0.5],
        [-0.5, 0.5, -0.5],
        [-0.5, 0.5, 0.5],
        [0.5, -0.5, -0.5],
        [0.5, -0.5, 0.5],
        [0.5, 0.5, -0.5],
        [0.5, 0.5, 0.5],
    ];
    positions
        .iter()
        .map(|p| CUBE.iter().map(|&c| dist3(*p, c)).fold(f64::INFINITY, f64::min))
        .fold(0.0_f64, f64::max)
}

#[test]
fn t07d_s09_bmesh_extrude_inset_recalc_smooth_deform_merge() {
    let prop = "P-BB-07D-S09-3";
    let sb = Sandbox::new("t07-s09-3").expect("sandbox");
    let session = "s";
    reset_scene(&sb, session, prop);
    let tetra_pos = json!([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]);
    let tetra_out = json!([0, 2, 1, 0, 1, 3, 1, 2, 3, 2, 0, 3]);
    let tetra_in = json!([0, 1, 2, 0, 3, 1, 1, 3, 2, 2, 3, 0]);
    let sixth = 1.0 / 6.0;

    // Base tetrahedron and face-0 extrusion volume gain area*height = 0.5*0.25.
    let _ = rpc_ok(
        &sb,
        session,
        "mesh.from_buffers",
        json!({"name": "T", "positions": tetra_pos.clone(), "indices": tetra_out.clone()}),
        prop,
    );
    let base = inspect_mesh(&sb, session, "T", prop);
    assert_watertight(prop, "base tetra", &base);
    assert_eq!(base["genus"].as_u64(), Some(0), "{prop}: base genus");
    near(prop, "base tetra volume", mesh_volume(prop, &base), sixth, 1e-4);

    let extrude = rpc_ok(
        &sb,
        session,
        "mesh.bmesh_ops",
        json!({
            "object": "T",
            "ops": [{
                "op": "extrude",
                "offset": [0.0, 0.0, -0.25],
                "scale": 1.0,
                "selection": {"faces": [0]}
            }],
        }),
        prop,
    );
    assert_eq!(extrude["vertices"].as_u64(), Some(7), "{prop}: extrude verts: {extrude}");
    assert_eq!(extrude["polygons"].as_u64(), Some(7), "{prop}: extrude polys: {extrude}");
    let ex = inspect_mesh(&sb, session, "T", prop);
    assert_watertight(prop, "extruded tetra", &ex);
    assert_eq!(ex["connected_components"].as_u64(), Some(1), "{prop}: extruded components");
    near(prop, "extruded volume", mesh_volume(prop, &ex), sixth + 0.5 * 0.25, 1e-4);
    bounds_near_inspect(prop, "extruded bbox", &ex, [0.0, 0.0, -0.25], [1.0, 1.0, 1.0], 1e-4);

    // Inset face 0 with zero depth keeps volume and adds border faces.
    let _ = rpc_ok(
        &sb,
        session,
        "mesh.from_buffers",
        json!({"name": "I", "positions": tetra_pos.clone(), "indices": tetra_out.clone()}),
        prop,
    );
    let inset = rpc_ok(
        &sb,
        session,
        "mesh.bmesh_ops",
        json!({
            "object": "I",
            "ops": [{
                "op": "inset",
                "thickness": 0.05,
                "depth": 0.0,
                "selection": {"faces": [0]}
            }],
        }),
        prop,
    );
    assert_eq!(inset["vertices"].as_u64(), Some(7), "{prop}: inset verts: {inset}");
    assert_eq!(inset["polygons"].as_u64(), Some(7), "{prop}: inset polys: {inset}");
    let ins = inspect_mesh(&sb, session, "I", prop);
    assert_watertight(prop, "inset tetra", &ins);
    near(prop, "inset volume", mesh_volume(prop, &ins), sixth, 1e-4);
    bounds_near_inspect(prop, "inset bbox", &ins, [0.0, 0.0, 0.0], [1.0, 1.0, 1.0], 1e-4);

    // Inward-wound tetrahedron is fixed by recalc_normals.
    let _ = rpc_ok(
        &sb,
        session,
        "mesh.from_buffers",
        json!({"name": "In", "positions": tetra_pos.clone(), "indices": tetra_in.clone()}),
        prop,
    );
    let inward = inspect_mesh(&sb, session, "In", prop);
    assert_watertight(prop, "inward tetra", &inward);
    near(prop, "inward tetra volume", mesh_volume(prop, &inward), -sixth, 1e-4);
    let _ = rpc_ok(
        &sb,
        session,
        "mesh.bmesh_ops",
        json!({"object": "In", "ops": [{"op": "recalc_normals"}]}),
        prop,
    );
    let fixed = inspect_mesh(&sb, session, "In", prop);
    assert_watertight(prop, "recalculated tetra", &fixed);
    near(prop, "recalculated volume", mesh_volume(prop, &fixed), sixth, 1e-4);

    // Blood recalc_normals(true) reverses an outward tetrahedron inward.
    run_blood(&sb, session, DEFORM_SCRIPT, false, &[], prop);
    let inv = inspect_mesh(&sb, session, "Inv", prop);
    assert_watertight(prop, "inside-out tetra", &inv);
    near(prop, "inside-out volume", mesh_volume(prop, &inv), -sixth, 1e-4);

    // bmesh smooth factor 0.5 on a tetrahedron: each vertex lerps halfway to the mean of its three neighbors.
    let _ = rpc_ok(
        &sb,
        session,
        "mesh.bmesh_ops",
        json!({"object": "Sm", "ops": [{"op": "smooth", "factor": 0.5, "iterations": 1}]}),
        prop,
    );
    let sm = inspect_mesh(&sb, session, "Sm", prop);
    assert_watertight(prop, "smoothed tetra", &sm);
    let smooth_sixth = 1.0 / 6.0;
    near(prop, "smoothed tetra volume", mesh_volume(prop, &sm), 1.0 / 162.0, 1e-6);
    bounds_near_inspect(
        prop,
        "smoothed tetra bbox",
        &sm,
        [smooth_sixth, smooth_sixth, smooth_sixth],
        [0.5, 0.5, 0.5],
        1e-5,
    );
    let smooth_pts = eval_positions(&sb, session, "Sm", prop);
    let want_smooth = [
        [smooth_sixth, smooth_sixth, smooth_sixth],
        [0.5, smooth_sixth, smooth_sixth],
        [smooth_sixth, 0.5, smooth_sixth],
        [smooth_sixth, smooth_sixth, 0.5],
    ];
    assert_positions_near(prop, "smoothed tetra positions", &smooth_pts, &want_smooth, 1e-5);

    // Gaussian deform: deterministic, bounded, non-zero, watertight.
    let gauss_op = json!({
        "op": "gaussian_deform",
        "center": [0.5, 0.5, 0.5],
        "radius": 0.6,
        "offset": [0.2, 0.0, 0.0],
        "along_normal": false,
    });
    for name in ["G1", "G2"] {
        let out = rpc_ok(
            &sb,
            session,
            "mesh.bmesh_ops",
            json!({"object": name, "ops": [gauss_op.clone()]}),
            prop,
        );
        assert_eq!(out["vertices"].as_u64(), Some(8), "{prop}: gaussian verts on {name}: {out}");
    }
    let g1 = inspect_mesh(&sb, session, "G1", prop);
    let g2 = inspect_mesh(&sb, session, "G2", prop);
    assert_watertight(prop, "gaussian cube", &g1);
    near(prop, "gaussian deterministic volume", mesh_volume(prop, &g1), mesh_volume(prop, &g2), 1e-6);
    assert!(
        (mesh_volume(prop, &g1) - 1.0).abs() > 1e-3,
        "{prop}: gaussian deform did not change volume: {g1}"
    );
    near(prop, "gaussian max x", json_vec3(&g1["bbox"]["max"])[0], 0.7, 1e-3);
    let gpts = eval_positions(&sb, session, "G1", prop);
    assert_eq!(gpts.len(), 8, "{prop}: gaussian evaluated vertex count");
    let gdisp = max_disp_from_unit_cube(&gpts);
    assert!(gdisp > 0.15, "{prop}: gaussian max displacement too small: {gdisp}");
    assert!(gdisp <= 0.2 + 1e-3, "{prop}: gaussian displacement exceeded offset bound: {gdisp}");

    // Noise displace: deterministic per seed, seed-sensitive, zero-strength identity, bounded.
    let noise_op = |seed: u32, strength: f64| {
        json!({
            "op": "noise_displace",
            "strength": strength,
            "scale": 2.0,
            "seed": seed,
            "octaves": 3,
            "along_normal": true,
        })
    };
    for name in ["N1", "N2"] {
        let _ = rpc_ok(
            &sb,
            session,
            "mesh.bmesh_ops",
            json!({"object": name, "ops": [noise_op(7, 0.2)]}),
            prop,
        );
    }
    let _ = rpc_ok(
        &sb,
        session,
        "mesh.bmesh_ops",
        json!({"object": "N3", "ops": [noise_op(8, 0.2)]}),
        prop,
    );
    let _ = rpc_ok(
        &sb,
        session,
        "mesh.bmesh_ops",
        json!({"object": "N0", "ops": [noise_op(7, 0.0)]}),
        prop,
    );
    let n1 = inspect_mesh(&sb, session, "N1", prop);
    let n2 = inspect_mesh(&sb, session, "N2", prop);
    assert_watertight(prop, "noise cube", &n1);
    near(prop, "noise deterministic volume", mesh_volume(prop, &n1), mesh_volume(prop, &n2), 1e-6);
    let n1_pts = eval_positions(&sb, session, "N1", prop);
    let n2_pts = eval_positions(&sb, session, "N2", prop);
    assert_positions_near(prop, "noise same seed", &n1_pts, &n2_pts, 1e-6);
    let n3_pts = eval_positions(&sb, session, "N3", prop);
    let seed_delta = n1_pts
        .iter()
        .zip(&n3_pts)
        .map(|(a, b)| dist3(*a, *b))
        .fold(0.0_f64, f64::max);
    assert!(seed_delta > 1e-4, "{prop}: noise seed change had no effect: {seed_delta}");
    let ndisp = max_disp_from_unit_cube(&n1_pts);
    assert!(ndisp > 1e-3, "{prop}: noise displacement is zero: {ndisp}");
    assert!(ndisp <= 0.2 + 5e-3, "{prop}: noise displacement exceeded strength bound: {ndisp}");
    let n0 = inspect_mesh(&sb, session, "N0", prop);
    near(prop, "zero-strength noise volume", mesh_volume(prop, &n0), 1.0, 1e-6);
    bounds_near_inspect(prop, "zero-strength noise bbox", &n0, [-0.5, -0.5, -0.5], [0.5, 0.5, 0.5], 1e-5);

    // Merge by distance: two seam-duplicated triangles weld from 6 to 4 verts.
    let _ = rpc_ok(
        &sb,
        session,
        "mesh.from_buffers",
        json!({
            "name": "Merge",
            "positions": [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0,
                          0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 0.0],
            "indices": [0, 1, 2, 3, 4, 5],
        }),
        prop,
    );
    let before = inspect_mesh(&sb, session, "Merge", prop);
    assert_eq!(before["vertices"].as_u64(), Some(6), "{prop}: pre-merge verts: {before}");
    assert_eq!(before["boundary_edges"].as_u64(), Some(6), "{prop}: pre-merge boundary");
    let merged = rpc_ok(
        &sb,
        session,
        "mesh.bmesh_ops",
        json!({"object": "Merge", "ops": [{"op": "merge_by_distance", "distance": 0.001}]}),
        prop,
    );
    assert_eq!(merged["vertices"].as_u64(), Some(4), "{prop}: merged verts: {merged}");
    assert_eq!(merged["polygons"].as_u64(), Some(2), "{prop}: merged polys: {merged}");
    let after = inspect_mesh(&sb, session, "Merge", prop);
    assert_eq!(after["vertices"].as_u64(), Some(4), "{prop}: inspect merged verts: {after}");
    assert_eq!(after["triangles"].as_u64(), Some(2), "{prop}: inspect merged tris: {after}");
    assert_eq!(after["boundary_edges"].as_u64(), Some(4), "{prop}: merged boundary: {after}");
    assert_eq!(after["watertight"].as_bool(), Some(false), "{prop}: merged watertight");
}

// ---------------------------------------------------------------------------
// P-BB-07D-S09-4: UV unwrap methods, lightmap/smart packing, multi-UV layers
// ---------------------------------------------------------------------------

const UV_SCRIPT: &str = r#"use baku;

priv fn say(line: str) needs { std.sys.Stdio } {
    std.sys.Stdio.write_out(std.bytes.of_str("${line}\n")) ?? ()
}

pub fn run(s: baku.Scene) needs { baku.Baku, std.sys.Stdio } fails { baku.BaError } {
    let c1 = s.cylinder("C_smart", 0.5, 1.0, 12u32)?.uv_unwrap("UVMap", "smart", 0.05)?
    let _ = c1.uv_set_active_render("UVMap")?
    let uv_before = c1.read_mesh()?.uvs
    for v in uv_before { say("cb=${v}") }
    let _ = c1.uv_add("Packed")?
    let _ = c1.uv_smart_project_named("Packed", 66.0, 0.02)?
    let _ = c1.uv_add("Light")?
    let _ = c1.uv_lightmap_pack_named("Light", 0.02)?
    let _ = c1.uv_set_active("UVMap")?
    let uv_after = c1.read_mesh()?.uvs
    for v in uv_after { say("ca=${v}") }
    let c_layers = c1.uv_layers()?
    for n in c_layers { say("cl=${n}") }

    let c2 = s.cylinder("C_angle", 0.5, 1.0, 12u32)?.uv_unwrap("UVMap", "angle", 0.05)?
    let _ = c2.uv_set_active_render("UVMap")?
    let c3 = s.cylinder("C_box", 0.5, 1.0, 12u32)?.uv_unwrap("UVMap", "box", 0.05)?
    let _ = c3.uv_set_active_render("UVMap")?

    let p = s.plane("P", 2.0, 2.0)?
    let _ = p.uv_add("Atlas")?
    let _ = p.uv_named("Atlas", [0.1f32, 0.2,  0.8, 0.2,  0.8, 0.7,  0.1, 0.7])?
    let _ = p.uv_add("Detail")?
    let _ = p.uv_named("Detail", [0.25f32, 0.25,  0.75, 0.25,  0.75, 0.75,  0.25, 0.75])?
    let _ = p.uv_set_active_render("Atlas")?
    let atlas_uv = p.read_mesh()?.uvs
    for v in atlas_uv { say("aa=${v}") }
    let _ = p.uv_set_active("Detail")?
    let edit_uv = p.read_mesh()?.uvs
    for v in edit_uv { say("dd=${v}") }
    let _ = p.uv_set_active_render("Detail")?
    let detail_uv = p.read_mesh()?.uvs
    for v in detail_uv { say("dr=${v}") }
    let _ = p.uv_set_active_render("Atlas")?
    let p_layers = p.uv_layers()?
    for n in p_layers { say("pl=${n}") }

    let r = s.plane("R", 1.0, 1.0)?
    let _ = r.uv_add("Extra")?
    let _ = r.uv_remove("Extra")?
    let r_layers = r.uv_layers()?
    let rcount = r_layers.len()
    say("rc=${rcount}")
}
"#;

const UV_ERR_SCRIPT: &str = r#"use baku;

pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let case = baku.arg_str("case", "margin")
    let p = s.plane("P", 2.0, 2.0)?
    if case == "margin" {
        let _ = p.uv_unwrap("UVMap", "smart", 0.5)?
    } else if case == "method" {
        let _ = p.uv_unwrap("UVMap", "bogus", 0.05)?
    } else if case == "dup" {
        let _ = p.uv_add("Detail")?
        let _ = p.uv_add("Detail")?
    } else if case == "remove_default" {
        let _ = p.uv_remove("UVMap")?
    } else if case == "remove_missing" {
        let _ = p.uv_remove("Nope")?
    } else if case == "active_missing" {
        let _ = p.uv_set_active("Nope")?
    } else if case == "angle0" {
        let _ = p.uv_smart_project(0.0, 0.05)?
    } else if case == "angle181" {
        let _ = p.uv_smart_project(181.0, 0.05)?
    } else if case == "proj_margin" {
        let _ = p.uv_smart_project(66.0, 0.5)?
    } else if case == "active_edit_remove" {
        let _ = p.uv_add("Detail")?
        let _ = p.uv_set_active("Detail")?
        let _ = p.uv_remove("Detail")?
    } else if case == "render_remove" {
        let _ = p.uv_add("Detail")?
        let _ = p.uv_set_active_render("Detail")?
        let _ = p.uv_remove("Detail")?
    }
}
"#;

#[test]
fn t07d_s09_uv_unwrap_pack_multi_layers_active_and_export() {
    let prop = "P-BB-07D-S09-4";
    let sb = Sandbox::new("t07-s09-4").expect("sandbox");
    let session = "s";
    let out = run_blood(&sb, session, UV_SCRIPT, true, &[], prop);
    let stdout = blood_stdout(&out).to_owned();

    let cb = tag_floats(&stdout, "cb");
    let ca = tag_floats(&stdout, "ca");
    assert!(!cb.is_empty(), "{prop}: initial UVMap readback empty");
    assert_eq!(cb.len(), ca.len(), "{prop}: UVMap corner count changed after named projections");
    for (i, (&before, &after)) in cb.iter().zip(&ca).enumerate() {
        near(prop, &format!("UVMap preserved[{i}]"), after, before, 1e-6);
    }
    let c_layers: BTreeSet<String> = tag_values(&stdout, "cl").into_iter().collect();
    for want in ["UVMap", "Packed", "Light"] {
        assert!(c_layers.contains(want), "{prop}: C_smart uv_layers missing {want}: {c_layers:?}");
    }

    let atlas = tag_floats(&stdout, "aa");
    let edit_read = tag_floats(&stdout, "dd");
    let detail = tag_floats(&stdout, "dr");
    let want_atlas = [0.1, 0.2, 0.8, 0.2, 0.8, 0.7, 0.1, 0.7];
    let want_detail = [0.25, 0.25, 0.75, 0.25, 0.75, 0.75, 0.25, 0.75];
    assert_eq!(atlas.len(), 8, "{prop}: active-render Atlas readback length");
    assert_eq!(edit_read.len(), 8, "{prop}: edit-active readback length");
    assert_eq!(detail.len(), 8, "{prop}: active-render Detail readback length");
    for (i, (&got, &want)) in atlas.iter().zip(&want_atlas).enumerate() {
        near(prop, &format!("Atlas active-render[{i}]"), got, want, 1e-5);
    }
    // read_mesh.uvs follows the render/default UV layer; editing active Detail must not change it.
    for (i, (&got, &want)) in edit_read.iter().zip(&want_atlas).enumerate() {
        near(prop, &format!("render layer during active-edit[{i}]"), got, want, 1e-5);
    }
    for (i, (&got, &want)) in detail.iter().zip(&want_detail).enumerate() {
        near(prop, &format!("Detail active-render[{i}]"), got, want, 1e-5);
    }
    let p_layers: BTreeSet<String> = tag_values(&stdout, "pl").into_iter().collect();
    let want_p_layers: BTreeSet<String> = ["UVMap", "Atlas", "Detail"]
        .iter()
        .map(|s| (*s).to_owned())
        .collect();
    assert_eq!(p_layers, want_p_layers, "{prop}: plane uv_layers");
    assert_eq!(tag_u64_one(&stdout, "rc"), 1, "{prop}: uv_add/uv_remove roundtrip layers");

    let glb_path = sb.path("uv.glb");
    let glb_path_s = glb_path.to_string_lossy().into_owned();
    let exported = rpc_ok(
        &sb,
        session,
        "export.glb",
        json!({"path": glb_path_s, "objects": ["C_smart", "C_angle", "C_box", "P"]}),
        prop,
    );
    assert_eq!(exported["objects"].as_u64(), Some(4), "{prop}: exported objects: {exported}");
    let glb = read_glb(&glb_path).unwrap_or_else(|e| panic!("{prop}: read GLB: {e:#}"));

    // Each unwrap method produces finite [0,1] UVs with positive triangle area.
    for name in ["C_smart", "C_angle", "C_box"] {
        let prim = glb_node_primitive(&glb, name);
        let _ = check_glb_uvs(prop, name, &glb, prim, 0);
    }
    // C_smart's named projections export as additional TEXCOORD layers with positive area.
    let c_prim = glb_node_primitive(&glb, "C_smart");
    assert!(
        c_prim["attributes"].get("TEXCOORD_2").is_some(),
        "{prop}: C_smart should export 3 UV layers: {c_prim}"
    );
    for layer in 0..3 {
        let _ = check_glb_uvs(prop, "C_smart", &glb, c_prim, layer);
    }

    // Plane P: three layers export with V flipped (u, 1-v), matching authored sets.
    let p_prim = glb_node_primitive(&glb, "P");
    let expected_sets = [
        uv_pair_set(&[[0.0, 1.0], [1.0, 1.0], [1.0, 0.0], [0.0, 0.0]]),
        uv_pair_set(&[[0.1, 0.8], [0.8, 0.8], [0.8, 0.3], [0.1, 0.3]]),
        uv_pair_set(&[[0.25, 0.75], [0.75, 0.75], [0.75, 0.25], [0.25, 0.25]]),
    ];
    let mut matched = Vec::new();
    for layer in 0..3 {
        let uvs = check_glb_uvs(prop, "P", &glb, p_prim, layer);
        let got = uv_pair_set(&uvs);
        let hit = expected_sets.iter().position(|want| *want == got);
        let idx = hit.unwrap_or_else(|| {
            panic!("{prop}: P TEXCOORD_{layer} set {got:?} did not match any flipped authored layer")
        });
        matched.push(idx);
    }
    matched.sort_unstable();
    assert_eq!(matched, vec![0, 1, 2], "{prop}: P layers should map one-to-one to authored layers");

    // Error matrix on constant script.
    for case in [
        "margin",
        "method",
        "dup",
        "remove_default",
        "remove_missing",
        "active_missing",
        "angle0",
        "angle181",
        "proj_margin",
        "active_edit_remove",
        "render_remove",
    ] {
        let out = run_blood_err(
            &sb,
            session,
            UV_ERR_SCRIPT,
            true,
            &[arg_s("case", case)],
            prop,
        );
        assert!(
            !out.summary().is_empty(),
            "{prop}: UV error case {case} produced empty summary"
        );
    }
}

// ---------------------------------------------------------------------------
// P-BB-07D-S09-5: join transform/mirror/material/volume additivity PBT
// ---------------------------------------------------------------------------

const JOIN_SCRIPT: &str = r#"use baku;

priv fn say(line: str) needs { std.sys.Stdio } {
    std.sys.Stdio.write_out(std.bytes.of_str("${line}\n")) ?? ()
}

pub fn run(s: baku.Scene) needs { baku.Baku, std.sys.Stdio } fails { baku.BaError } {
    let sx = baku.arg_f32("sx", 1.0)
    let sy = baku.arg_f32("sy", 1.0)
    let sz = baku.arg_f32("sz", 1.0)
    let tx = baku.arg_f32("tx", 0.0)
    let ty = baku.arg_f32("ty", 0.0)
    let tz = baku.arg_f32("tz", 0.0)
    let mir = baku.arg_bool("mirror", false)
    let ma = s.material("MatA", baku.pbr(1.0, 0.0, 0.0, 0.0, 0.5))?
    let mb = s.material("MatB", baku.pbr(0.0, 0.0, 1.0, 0.0, 0.5))?
    let a = s.box("A", 1.0, 1.0, 1.0)?.mat(ma)?
    let bxs = if mir { 0.0 - sx } else { sx }
    let b = s.box("B", 1.0, 1.0, 1.0)?.mat(mb)?.rot(0.0, 0.0, 1.5707963)?.scale(bxs, sy, sz)?.at(tx, ty, tz)?
    let _ = a.join([b])?
    let md = a.read_mesh()?
    let zero = 0u32
    let one = 0u32
    for m in md.face_materials {
        if m == 0u32 {
            zero = zero + 1u32
        } else if m == 1u32 {
            one = one + 1u32
        }
    }
    say("zero=${zero}")
    say("one=${one}")
    let slots = a.material_slots()?
    let slot_count = slots.len()
    say("slots=${slot_count}")
    let counts = a.mesh_counts()?
    say("verts=${counts.verts}")
    say("faces=${counts.faces}")
    say("tris=${counts.tris}")
}
"#;

#[test]
fn t07d_s09_join_transform_mirror_materials_volume_additivity() {
    let prop = "P-BB-07D-S09-5";
    let sb = Sandbox::new("t07-s09-5").expect("sandbox");
    let session = "s";
    let generator = gens::tuple((
        gens::f32_range(0.4..=1.6),
        gens::f32_range(0.4..=1.6),
        gens::f32_range(0.4..=1.6),
        gens::f32_range(-2.0..=2.0),
        gens::f32_range(-2.0..=2.0),
        gens::f32_range(-2.0..=2.0),
        gens::bool(),
    ));
    bb_property(prop, 5, generator, |_cx, (sx, sy, sz, tx, ty, tz, mirror)| {
        let (sx, sy, sz) = (round4(sx), round4(sy), round4(sz));
        let (tx, ty, tz) = (round4(tx), round4(ty), round4(tz));
        let args = vec![
            arg_f("sx", sx),
            arg_f("sy", sy),
            arg_f("sz", sz),
            arg_f("tx", tx),
            arg_f("ty", ty),
            arg_f("tz", tz),
            arg_b("mirror", mirror),
        ];
        let out = run_blood(&sb, session, JOIN_SCRIPT, true, &args, prop);
        let stdout = blood_stdout(&out).to_owned();
        assert_eq!(tag_u64_one(&stdout, "zero"), 12, "{prop}: MatA face count");
        assert_eq!(tag_u64_one(&stdout, "one"), 12, "{prop}: MatB face count");
        assert_eq!(tag_u64_one(&stdout, "slots"), 2, "{prop}: material slot count");
        assert_eq!(tag_u64_one(&stdout, "verts"), 16, "{prop}: joined verts");
        assert_eq!(tag_u64_one(&stdout, "faces"), 24, "{prop}: joined faces");
        assert_eq!(tag_u64_one(&stdout, "tris"), 24, "{prop}: joined tris");

        let inspected = inspect_mesh(&sb, session, "A", prop);
        assert_watertight(prop, "joined A", &inspected);
        assert_eq!(
            inspected["connected_components"].as_u64(),
            Some(2),
            "{prop}: joined components: {inspected}"
        );
        assert_eq!(inspected["vertices"].as_u64(), Some(16), "{prop}: inspect verts");
        assert_eq!(inspected["triangles"].as_u64(), Some(24), "{prop}: inspect tris");
        let vol = mesh_volume(prop, &inspected);
        assert!(vol > 0.0, "{prop}: joined volume not positive: {vol}");
        let want_vol = 1.0 + sx * sy * sz;
        near(prop, "join volume additivity", vol, want_vol, 2e-3);

        let b_min = [tx - sy / 2.0, ty - sx / 2.0, tz - sz / 2.0];
        let b_max = [tx + sy / 2.0, ty + sx / 2.0, tz + sz / 2.0];
        let want_min = [
            (-0.5_f64).min(b_min[0]),
            (-0.5_f64).min(b_min[1]),
            (-0.5_f64).min(b_min[2]),
        ];
        let want_max = [
            0.5_f64.max(b_max[0]),
            0.5_f64.max(b_max[1]),
            0.5_f64.max(b_max[2]),
        ];
        bounds_near_inspect(prop, "joined AABB", &inspected, want_min, want_max, 2e-3);

        let obj = inspect_object(&sb, session, "A", prop);
        let mats: Vec<&str> = obj["materials"]
            .as_array()
            .map(|rows| rows.iter().filter_map(Value::as_str).collect())
            .unwrap_or_default();
        assert_eq!(mats, vec!["MatA", "MatB"], "{prop}: target-first material slots: {obj}");

        let names = scene_names(&sb, session, prop);
        assert!(names.iter().any(|n| n == "A"), "{prop}: A missing from scene: {names:?}");
        assert!(
            names.iter().all(|n| n != "B"),
            "{prop}: joined source B still in scene: {names:?}"
        );
    })
    .check();
}

// ---------------------------------------------------------------------------
// P-BB-07D-S09-6: mesh attribute SDK roundtrip/validation and bmesh survival
// ---------------------------------------------------------------------------

const ATTR_SCRIPT: &str = r#"use baku;

priv fn say(line: str) needs { std.sys.Stdio } {
    std.sys.Stdio.write_out(std.bytes.of_str("${line}\n")) ?? ()
}

pub fn run(s: baku.Scene) needs { baku.Baku, std.sys.Stdio } fails { baku.BaError } {
    let a = s.plane("A", 2.0, 2.0)?
    let _ = a.attribute("heat", baku.Domain.Point, 1u32, [0.1f32, 0.2, 0.3, 0.4])?
    let _ = a.attribute("vec", baku.Domain.Corner, 3u32, [1.0f32, 0.0, 0.0,  0.0, 1.0, 0.0,  0.0, 0.0, 1.0,  0.5, 0.5, 0.5])?
    let _ = a.attribute("fac", baku.Domain.Face, 4u32, [1.0f32, 0.5, 0.25, 1.0])?
    let _ = a.attribute("crease", baku.Domain.Edge, 1u32, [0.1f32, 0.2, 0.3, 0.4])?
    let _ = a.attr_add("flag", baku.Domain.Face, baku.AttrKind.Bool)?
    let _ = a.attr_add("ids", baku.Domain.Point, baku.AttrKind.Int)?
    let _ = a.attr_add("uv2", baku.Domain.Corner, baku.AttrKind.Float2)?
    let _ = a.attr_add("bytes", baku.Domain.Corner, baku.AttrKind.ByteColor)?
    let _ = a.attr_set_colors("Tint", baku.Domain.Point, [1.0f32, 0.0, 0.0, 1.0,  0.0, 1.0, 0.0, 1.0,  0.0, 0.0, 1.0, 1.0,  0.25, 0.5, 0.75, 1.0])?
    let _ = a.attr_set_colors("CornerCol", baku.Domain.Corner, [0.1f32, 0.2, 0.3, 1.0,  0.4, 0.5, 0.6, 1.0,  0.7, 0.8, 0.9, 1.0,  0.2, 0.4, 0.6, 0.8])?
    let tint = a.attr_read_colors("Tint")?
    for v in tint { say("t=${v}") }
    let ccol = a.attr_read_colors("CornerCol")?
    for v in ccol { say("c=${v}") }
    let fac = a.attr_read_colors("fac")?
    for v in fac { say("f=${v}") }
    let _ = a.attr_set_colors("Over", baku.Domain.Point, [1.0f32, 0.0, 0.0, 1.0,  1.0, 0.0, 0.0, 1.0,  1.0, 0.0, 0.0, 1.0,  1.0, 0.0, 0.0, 1.0])?
    let _ = a.attribute("Over", baku.Domain.Point, 4u32, [0.0f32, 1.0, 0.0, 1.0,  0.0, 1.0, 0.0, 1.0,  0.0, 1.0, 0.0, 1.0,  0.0, 1.0, 0.0, 1.0])?
    let over = a.attr_read_colors("Over")?
    for v in over { say("o=${v}") }
    let names = a.attr_names()?
    for n in names { say("n=${n}") }
    let generic = a.attributes()?
    for n in generic { say("g=${n}") }
    let _ = a.attr_remove("Tint")?
    let names2 = a.attr_names()?
    for n in names2 { say("n2=${n}") }
}
"#;

const ATTR_READ_SCRIPT: &str = r#"use baku;

priv fn say(line: str) needs { std.sys.Stdio } {
    std.sys.Stdio.write_out(std.bytes.of_str("${line}\n")) ?? ()
}

pub fn run(s: baku.Scene) needs { baku.Baku, std.sys.Stdio } fails { baku.BaError } {
    let a = s.object("A")?
    let names = a.attr_names()?
    for n in names { say("n=${n}") }
    let ccol = a.attr_read_colors("CornerCol")?
    for v in ccol { say("c=${v}") }
    let counts = a.mesh_counts()?
    say("verts=${counts.verts}")
    say("faces=${counts.faces}")
}
"#;

const ATTR_ERR_SCRIPT: &str = r#"use baku;

pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let case = baku.arg_str("case", "width")
    let a = s.plane("A", 2.0, 2.0)?
    if case == "width" {
        let _ = a.attribute("bad", baku.Domain.Point, 2u32, [0.0f32, 0.0, 0.0, 0.0])?
    } else if case == "len" {
        let _ = a.attribute("bad", baku.Domain.Point, 1u32, [0.0f32, 0.0, 0.0])?
    } else if case == "dup_add" {
        let _ = a.attr_add("flag", baku.Domain.Face, baku.AttrKind.Bool)?
        let _ = a.attr_add("flag", baku.Domain.Face, baku.AttrKind.Bool)?
    } else if case == "color_len" {
        let _ = a.attr_set_colors("Tint", baku.Domain.Point, [1.0f32, 0.0, 0.0, 1.0])?
    } else if case == "read_missing" {
        let _ = a.attr_read_colors("Missing")?
    } else if case == "read_noncolor" {
        let _ = a.attribute("heat", baku.Domain.Point, 1u32, [0.1f32, 0.2, 0.3, 0.4])?
        let _ = a.attr_read_colors("heat")?
    } else if case == "remove_missing" {
        let _ = a.attr_remove("Missing")?
    } else if case == "read_removed" {
        let _ = a.attr_set_colors("Tint", baku.Domain.Point, [1.0f32, 0.0, 0.0, 1.0,  0.0, 1.0, 0.0, 1.0,  0.0, 0.0, 1.0, 1.0,  0.25, 0.5, 0.75, 1.0])?
        let _ = a.attr_remove("Tint")?
        let _ = a.attr_read_colors("Tint")?
    }
}
"#;

#[test]
fn t07d_s09_mesh_attribute_sdk_roundtrip_validation_and_bmesh_survival() {
    let prop = "P-BB-07D-S09-6";
    let sb = Sandbox::new("t07-s09-6").expect("sandbox");
    let session = "s";
    let out = run_blood(&sb, session, ATTR_SCRIPT, true, &[], prop);
    let stdout = blood_stdout(&out).to_owned();

    let tint = tag_floats(&stdout, "t");
    let want_tint = [1.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.25, 0.5, 0.75, 1.0];
    assert_eq!(tint.len(), 16, "{prop}: Tint color readback length");
    for (i, (&got, &want)) in tint.iter().zip(&want_tint).enumerate() {
        near(prop, &format!("Tint roundtrip[{i}]"), got, want, 1e-6);
    }
    let ccol = tag_floats(&stdout, "c");
    let want_ccol = [0.1, 0.2, 0.3, 1.0, 0.4, 0.5, 0.6, 1.0, 0.7, 0.8, 0.9, 1.0, 0.2, 0.4, 0.6, 0.8];
    assert_eq!(ccol.len(), 16, "{prop}: CornerCol readback length");
    for (i, (&got, &want)) in ccol.iter().zip(&want_ccol).enumerate() {
        near(prop, &format!("CornerCol roundtrip[{i}]"), got, want, 1e-6);
    }
    let fac = tag_floats(&stdout, "f");
    assert_eq!(fac.len(), 4, "{prop}: face color readback length");
    for (i, (&got, &want)) in fac.iter().zip(&[1.0, 0.5, 0.25, 1.0]).enumerate() {
        near(prop, &format!("fac roundtrip[{i}]"), got, want, 1e-6);
    }
    let over = tag_floats(&stdout, "o");
    let want_over = [0.0, 1.0, 0.0, 1.0];
    assert_eq!(over.len(), 16, "{prop}: overwritten attribute readback length");
    for (i, &got) in over.iter().enumerate() {
        near(
            prop,
            &format!("Over overwrite[{i}]"),
            got,
            want_over[i % 4],
            1e-6,
        );
    }

    let attr_names: BTreeSet<String> = tag_values(&stdout, "n").into_iter().collect();
    for want in [
        "heat", "vec", "fac", "crease", "flag", "ids", "uv2", "bytes", "Tint", "CornerCol", "Over",
        "UVMap",
    ] {
        assert!(attr_names.contains(want), "{prop}: attr_names missing {want}: {attr_names:?}");
    }
    let generic: BTreeSet<String> = tag_values(&stdout, "g").into_iter().collect();
    for want in ["heat", "vec", "crease", "flag", "ids"] {
        assert!(generic.contains(want), "{prop}: attributes() missing {want}: {generic:?}");
    }
    for excluded in ["Tint", "CornerCol", "Over", "uv2", "fac", "bytes", "UVMap"] {
        assert!(
            !generic.contains(excluded),
            "{prop}: attributes() should exclude non-generic {excluded}: {generic:?}"
        );
    }
    let names2: BTreeSet<String> = tag_values(&stdout, "n2").into_iter().collect();
    assert!(!names2.contains("Tint"), "{prop}: removed Tint still listed: {names2:?}");
    assert!(names2.contains("CornerCol"), "{prop}: CornerCol lost after Tint removal: {names2:?}");

    // Transform-only bmesh op preserves all attributes and color values.
    let moved = rpc_ok(
        &sb,
        session,
        "mesh.bmesh_ops",
        json!({"object": "A", "ops": [{"op": "transform", "translate": [1.0, 0.0, 0.0]}]}),
        prop,
    );
    assert_eq!(moved["vertices"].as_u64(), Some(4), "{prop}: moved verts: {moved}");
    assert_eq!(moved["polygons"].as_u64(), Some(1), "{prop}: moved polys: {moved}");
    let out = run_blood(&sb, session, ATTR_READ_SCRIPT, false, &[], prop);
    let stdout2 = blood_stdout(&out).to_owned();
    let names_after: BTreeSet<String> = tag_values(&stdout2, "n").into_iter().collect();
    for want in [
        "heat", "vec", "fac", "crease", "flag", "ids", "uv2", "bytes", "CornerCol", "Over",
        "UVMap",
    ] {
        assert!(
            names_after.contains(want),
            "{prop}: attr_names after bmesh transform missing {want}: {names_after:?}"
        );
    }
    let ccol_after = tag_floats(&stdout2, "c");
    assert_eq!(ccol_after.len(), 16, "{prop}: CornerCol after transform length");
    for (i, (&got, &want)) in ccol_after.iter().zip(&want_ccol).enumerate() {
        near(prop, &format!("CornerCol after transform[{i}]"), got, want, 1e-6);
    }
    assert_eq!(tag_u64_one(&stdout2, "verts"), 4, "{prop}: readback verts after transform");
    assert_eq!(tag_u64_one(&stdout2, "faces"), 1, "{prop}: readback faces after transform");
    let insp = inspect_mesh(&sb, session, "A", prop);
    assert_eq!(insp["vertices"].as_u64(), Some(4), "{prop}: inspect verts: {insp}");
    assert_eq!(insp["triangles"].as_u64(), Some(2), "{prop}: inspect tris: {insp}");
    assert_eq!(insp["watertight"].as_bool(), Some(false), "{prop}: plane should be open");
    bounds_near_inspect(prop, "translated plane bbox", &insp, [0.0, -1.0, 0.0], [2.0, 1.0, 0.0], 1e-4);

    // Error matrix on constant script.
    for case in [
        "width",
        "len",
        "dup_add",
        "color_len",
        "read_missing",
        "read_noncolor",
        "remove_missing",
        "read_removed",
    ] {
        let out = run_blood_err(
            &sb,
            session,
            ATTR_ERR_SCRIPT,
            true,
            &[arg_s("case", case)],
            prop,
        );
        assert!(
            !out.summary().is_empty(),
            "{prop}: attribute error case {case} produced empty summary"
        );
    }
}

// ---------------------------------------------------------------------------
// P-BB-07D-S09-7 (known-bug): join should preserve source shape keys
// ---------------------------------------------------------------------------

const JOIN_SHAPEKEY_SCRIPT: &str = r#"use baku;

priv fn say(line: str) needs { std.sys.Stdio } {
    std.sys.Stdio.write_out(std.bytes.of_str("${line}\n")) ?? ()
}

pub fn run(s: baku.Scene) needs { baku.Baku, std.sys.Stdio } fails { baku.BaError } {
    let a = s.box("A", 1.0, 1.0, 1.0)?
    let b = s.plane("B", 1.0, 1.0)?
    let sk = b.shape_key("LiftZ",
        [-0.5f32, -0.5, 1.0,  0.5, -0.5, 1.0,  0.5, 0.5, 1.0,  -0.5, 0.5, 1.0])?
    let _ = sk.set(1.0)?
    let _ = a.join([b])?
    let keys = a.shape_keys()?
    for n in keys { say("k=${n}") }
    let md = a.read_evaluated_mesh()?
    let apos = md.positions
    for v in apos { say("p=${v}") }
}
"#;

#[test]
#[ignore = "known-bug: crates/ba-ffi/src/engine/mesh_ops.rs:1377 — object.join drops source shape keys instead of merging them into the target"]
fn t07d_s09_join_preserves_source_shape_keys() {
    let prop = "P-BB-07D-S09-7";
    let sb = Sandbox::new("t07-s09-7").expect("sandbox");
    let session = "s";
    let out = run_blood(&sb, session, JOIN_SHAPEKEY_SCRIPT, true, &[], prop);
    let stdout = blood_stdout(&out).to_owned();
    let keys = tag_values(&stdout, "k");
    assert!(
        keys.iter().any(|k| k == "LiftZ"),
        "{prop}: joined target A lost source shape key LiftZ; keys={keys:?}"
    );
    let pos = tag_floats(&stdout, "p");
    assert!(!pos.is_empty(), "{prop}: joined evaluated positions empty");
    let max_z = (0..pos.len() / 3)
        .map(|i| pos[i * 3 + 2])
        .fold(f64::NEG_INFINITY, f64::max);
    near(prop, "joined shape-key lifted max z", max_z, 1.0, 1e-4);
}
