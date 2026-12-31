//! T07-deep s10: modifier stack ordering, lifecycle and mesh.compare.

use crate::common::{
    arg_f, arg_s, arg_u, assert_closed_inspect, bounds_near_inspect, dist3, inspect_mesh,
    inspect_object, json_num, json_vec3, near, rpc_ok, run_blood,
};
use ba_tear_bb::{Sandbox, bb_property};
use serde_json::{Value, json};
use tear_pbt::prelude::*;

fn round4(value: f32) -> f64 {
    (f64::from(value) * 10_000.0).round() / 10_000.0
}

fn modifier_rows(detail: &Value) -> Vec<(String, String, bool, bool)> {
    detail["modifiers"]
        .as_array()
        .map(|items| {
            items
                .iter()
                .map(|m| {
                    (
                        m["name"].as_str().unwrap_or("").to_owned(),
                        m["type"].as_str().unwrap_or("").to_owned(),
                        m["show_viewport"].as_bool().unwrap_or(false),
                        m["show_render"].as_bool().unwrap_or(false),
                    )
                })
                .collect()
        })
        .unwrap_or_default()
}

fn assert_stack(
    prop: &str,
    what: &str,
    detail: &Value,
    want: &[(&str, &str, bool, bool)],
) {
    let rows = modifier_rows(detail);
    assert_eq!(
        rows.len(),
        want.len(),
        "{prop}: {what}: modifier count, got {rows:?}, want {want:?}"
    );
    for (index, (row, expected)) in rows.iter().zip(want).enumerate() {
        assert_eq!(row.0.as_str(), expected.0, "{prop}: {what}: modifier {index} name");
        assert_eq!(row.1.as_str(), expected.1, "{prop}: {what}: modifier {index} type");
        assert_eq!(row.2, expected.2, "{prop}: {what}: modifier {index} show_viewport");
        assert_eq!(row.3, expected.3, "{prop}: {what}: modifier {index} show_render");
    }
}

fn signed_volume(prop: &str, what: &str, inspect: &Value) -> f64 {
    let vol = json_num(&inspect["signed_volume"]);
    assert!(vol.is_finite(), "{prop}: {what}: non-finite signed_volume: {inspect}");
    vol
}

fn assert_mesh_close_to(
    prop: &str,
    what: &str,
    got: &Value,
    want: &Value,
    volume_tol: f64,
    bbox_tol: f64,
) {
    assert_eq!(
        got["triangles"].as_u64(),
        want["triangles"].as_u64(),
        "{prop}: {what}: triangle count mismatch"
    );
    near(
        prop,
        &format!("{what}: volume"),
        signed_volume(prop, what, got),
        signed_volume(prop, what, want),
        volume_tol,
    );
    bounds_near_inspect(
        prop,
        what,
        got,
        json_vec3(&want["bbox"]["min"]),
        json_vec3(&want["bbox"]["max"]),
        bbox_tol,
    );
}

fn assert_finite_stats(prop: &str, what: &str, stats: &Value) {
    for key in ["mean", "p50", "p95", "p99", "max"] {
        let value = json_num(&stats[key]);
        assert!(
            value.is_finite() && value >= 0.0,
            "{prop}: {what}.{key}: expected finite non-negative, got {value}"
        );
    }
}

fn compare_meshes(
    sb: &Sandbox,
    session: &str,
    a: &str,
    b: &str,
    resolution: u32,
    prop: &str,
) -> Value {
    rpc_ok(
        sb,
        session,
        "mesh.compare",
        json!({
            "a": a,
            "b": b,
            "frames": [1],
            "regions": "none",
            "resolution": resolution,
        }),
        prop,
    )
}

fn assert_compare_frames(prop: &str, what: &str, cmp: &Value) {
    let frames = cmp["frames"].as_array().cloned().unwrap_or_default();
    assert_eq!(frames.len(), 1, "{prop}: {what}: expected one compare frame");
    assert_eq!(frames[0]["frame"].as_i64(), Some(1), "{prop}: {what}: frame number");
    let summary = &cmp["summary"];
    for direction in ["symmetric_mm", "a_to_b_mm", "b_to_a_mm"] {
        assert_finite_stats(prop, &format!("{what} {direction}"), &summary[direction]);
    }
    assert_eq!(summary["new_gaps"].as_u64(), Some(0), "{prop}: {what}: new_gaps");
    assert_eq!(
        summary["new_crossings"].as_u64(),
        Some(0),
        "{prop}: {what}: new_crossings"
    );
    let iou = json_num(&summary["silhouette_iou"]);
    assert!(
        iou.is_finite() && (0.0..=1.0).contains(&iou),
        "{prop}: {what}: silhouette_iou {iou}"
    );
}

fn eval_positions(sb: &Sandbox, session: &str, name: &str, prop: &str) -> Vec<[f64; 3]> {
    let out = rpc_ok(
        sb,
        session,
        "mesh.evaluate",
        json!({"objects": [name], "solver": "BLENDER", "frames": [1]}),
        prop,
    );
    let positions: Vec<[f64; 3]> = out["results"][0]["positions"]
        .as_array()
        .map(|items| items.iter().map(json_vec3).collect())
        .unwrap_or_default();
    assert!(!positions.is_empty(), "{prop}: mesh.evaluate({name}) returned no positions");
    positions
}

fn assert_positions_near(
    prop: &str,
    what: &str,
    got: &[[f64; 3]],
    want: &[[f64; 3]],
    tol: f64,
) {
    assert_eq!(got.len(), want.len(), "{prop}: {what}: position count mismatch");
    for (index, (a, b)) in got.iter().zip(want).enumerate() {
        for axis in 0..3 {
            near(
                prop,
                &format!("{what}[{index}][{axis}]"),
                a[axis],
                b[axis],
                tol,
            );
        }
    }
}

fn hausdorff(a: &[[f64; 3]], b: &[[f64; 3]]) -> f64 {
    fn directed(a: &[[f64; 3]], b: &[[f64; 3]]) -> f64 {
        a.iter()
            .map(|&p| {
                b.iter()
                    .map(|&q| dist3(p, q))
                    .fold(f64::INFINITY, f64::min)
            })
            .fold(0.0, f64::max)
    }
    assert!(!a.is_empty() && !b.is_empty(), "hausdorff requires non-empty point sets");
    directed(a, b).max(directed(b, a))
}

fn assert_eval_hausdorff(
    prop: &str,
    what: &str,
    got: &[[f64; 3]],
    want: &[[f64; 3]],
    tol: f64,
) {
    assert_eq!(got.len(), want.len(), "{prop}: {what}: position count mismatch");
    let distance = hausdorff(got, want);
    assert!(
        distance.is_finite() && distance <= tol,
        "{prop}: {what}: Hausdorff distance {distance} exceeds {tol}"
    );
}

const ORDER_BS_SCRIPT: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let bs = s.box("BS", 1.0, 1.0, 1.0)?
    let _ = bs.add_modifier("Bev", baku.ModifierSpec { kind: baku.ModifierKind.Bevel, param0: 0.06, count: 1u32 })?
    let _ = bs.set_modifier_param("Bev", "angle_limit", 0.01)?
    let _ = bs.add_modifier("Sub", baku.ModifierSpec { kind: baku.ModifierKind.Subsurf, count: 1u32 })?
    let rev = s.box("SB", 1.0, 1.0, 1.0)?
    let _ = rev.add_modifier("Sub", baku.ModifierSpec { kind: baku.ModifierKind.Subsurf, count: 1u32 })?
    let _ = rev.add_modifier("Bev", baku.ModifierSpec { kind: baku.ModifierKind.Bevel, param0: 0.06, count: 1u32 })?
    let _ = rev.set_modifier_param("Bev", "angle_limit", 0.01)?
}
"#;

const SOLIDIFY_BEVEL_SCRIPT: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let step = baku.arg_str("step", "build")
    let target = baku.arg_str("target", "SoB")
    if step == "build" {
        let sob = s.box("SoB", 1.0, 1.0, 1.0)?
        let _ = sob.add_modifier("Sol", baku.ModifierSpec { kind: baku.ModifierKind.Solidify, param0: 0.06, param1: 0.0 })?
        let _ = sob.add_modifier("Bev", baku.ModifierSpec { kind: baku.ModifierKind.Bevel, param0: 0.04, count: 1u32 })?
        let _ = sob.set_modifier_param("Bev", "angle_limit", 0.01)?
        let bso = s.box("BSo", 1.0, 1.0, 1.0)?
        let _ = bso.add_modifier("Bev", baku.ModifierSpec { kind: baku.ModifierKind.Bevel, param0: 0.04, count: 1u32 })?
        let _ = bso.set_modifier_param("Bev", "angle_limit", 0.01)?
        let _ = bso.add_modifier("Sol", baku.ModifierSpec { kind: baku.ModifierKind.Solidify, param0: 0.06, param1: 0.0 })?
    } else if step == "apply" {
        let _ = s.object(target)?.apply_modifiers()?
    } else if step == "remove" {
        let _ = s.object(target)?.remove_modifier("Bev")?
    } else if step == "clear" {
        let _ = s.object(target)?.clear_modifiers()?
    }
}
"#;

const LIFE_SCRIPT: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let step = baku.arg_str("step", "build")
    let target = baku.arg_str("target", "Life")
    let mod_name = baku.arg_str("mod", "Bev")
    let param = baku.arg_str("param", "show_render")
    let val = baku.arg_f32("val", 1.0)
    if step == "build" {
        let sub_ref = s.box("SubRef", 1.0, 1.0, 1.0)?
        let _ = sub_ref.add_modifier("Sub", baku.ModifierSpec { kind: baku.ModifierKind.Subsurf, count: 1u32 })?
        let life = s.box("Life", 1.0, 1.0, 1.0)?
        let _ = life.add_modifier("Sub", baku.ModifierSpec { kind: baku.ModifierKind.Subsurf, count: 1u32 })?
        let _ = life.add_modifier("Bev", baku.ModifierSpec { kind: baku.ModifierKind.Bevel, param0: 0.05, count: 2u32 })?
        let _ = life.set_modifier_param("Bev", "angle_limit", 0.01)?
    } else if step == "flag" {
        let o = s.object(target)?
        let _ = o.set_modifier_param(mod_name, param, val)?
    } else if step == "apply" {
        let _ = s.object(target)?.apply_modifiers()?
    }
}
"#;

const COMPARE_SCRIPT: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let a = s.box("A", 1.0, 1.0, 1.0)?
    let _ = a.add_modifier("Sub", baku.ModifierSpec { kind: baku.ModifierKind.Subsurf, count: 1u32 })?
    let b = s.box("B", 1.0, 1.0, 1.0)?
    let _ = b.add_modifier("Sub", baku.ModifierSpec { kind: baku.ModifierKind.Subsurf, count: 1u32 })?
    let c = s.box("C", 1.0, 1.0, 1.0)?
    let _ = c.add_modifier("Sub", baku.ModifierSpec { kind: baku.ModifierKind.Subsurf, count: 2u32 })?
    let _ = s.box("Flat", 1.0, 1.0, 1.0)?
    let lifted = s.box("Lifted", 1.0, 1.0, 1.0)?
    let _ = lifted.add_modifier("Disp", baku.ModifierSpec { kind: baku.ModifierKind.Displace, param0: 0.4 })?
}
"#;

const DISPLACE_SCRIPT: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let sub = s.box("SubRef", 1.0, 1.0, 1.0)?
    let _ = sub.add_modifier("Sub", baku.ModifierSpec { kind: baku.ModifierKind.Subsurf, count: 1u32 })?
    let ds = s.box("DS", 1.0, 1.0, 1.0)?
    let _ = ds.add_modifier("Disp", baku.ModifierSpec { kind: baku.ModifierKind.Displace, param0: 0.4 })?
    let _ = ds.add_modifier("Sub", baku.ModifierSpec { kind: baku.ModifierKind.Subsurf, count: 1u32 })?
    let sd = s.box("SD", 1.0, 1.0, 1.0)?
    let _ = sd.add_modifier("Sub", baku.ModifierSpec { kind: baku.ModifierKind.Subsurf, count: 1u32 })?
    let _ = sd.add_modifier("Disp", baku.ModifierSpec { kind: baku.ModifierKind.Displace, param0: 0.4 })?
    let m0 = s.box("M0", 1.0, 1.0, 1.0)?
    let _ = m0.add_modifier("Sub", baku.ModifierSpec { kind: baku.ModifierKind.Subsurf, count: 1u32 })?
    let _ = m0.add_modifier("Disp", baku.ModifierSpec { kind: baku.ModifierKind.Displace, param0: 0.4 })?
    let _ = m0.set_modifier_param("Disp", "mid_level", 0.0)?
}
"#;

const DESTRUCTIVE_SCRIPT: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let _ = s.mesh("M",
        [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 0.0,
         0.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0, 1.0, 1.0, 0.0, 1.0, 1.0],
        [0u32, 2u32, 1u32, 0u32, 3u32, 2u32,
         4u32, 5u32, 6u32, 4u32, 6u32, 7u32,
         0u32, 1u32, 5u32, 0u32, 5u32, 4u32,
         3u32, 7u32, 6u32, 3u32, 6u32, 2u32,
         1u32, 2u32, 6u32, 1u32, 6u32, 5u32])?
        .mirror_axes(baku.BA_AXIS_X)?
    let _ = s.mesh("MB",
        [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 0.0,
         0.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0, 1.0, 1.0, 0.0, 1.0, 1.0],
        [0u32, 2u32, 1u32, 0u32, 3u32, 2u32,
         4u32, 5u32, 6u32, 4u32, 6u32, 7u32,
         0u32, 1u32, 5u32, 0u32, 5u32, 4u32,
         3u32, 7u32, 6u32, 3u32, 6u32, 2u32,
         1u32, 2u32, 6u32, 1u32, 6u32, 5u32])?
        .mirror_axes(baku.BA_AXIS_X)?.bevel_ex(0.08, 1u32, 0.5, false)?
    let _ = s.mesh("BM",
        [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 0.0,
         0.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0, 1.0, 1.0, 0.0, 1.0, 1.0],
        [0u32, 2u32, 1u32, 0u32, 3u32, 2u32,
         4u32, 5u32, 6u32, 4u32, 6u32, 7u32,
         0u32, 1u32, 5u32, 0u32, 5u32, 4u32,
         3u32, 7u32, 6u32, 3u32, 6u32, 2u32,
         1u32, 2u32, 6u32, 1u32, 6u32, 5u32])?
        .bevel_ex(0.08, 1u32, 0.5, false)?.mirror_axes(baku.BA_AXIS_X)?
    let _ = s.mesh("AM",
        [0.2, 0.0, 0.0, 1.2, 0.0, 0.0, 1.2, 1.0, 0.0, 0.2, 1.0, 0.0,
         0.2, 0.0, 1.0, 1.2, 0.0, 1.0, 1.2, 1.0, 1.0, 0.2, 1.0, 1.0],
        [0u32, 2u32, 1u32, 0u32, 3u32, 2u32,
         4u32, 5u32, 6u32, 4u32, 6u32, 7u32,
         0u32, 1u32, 5u32, 0u32, 5u32, 4u32,
         3u32, 7u32, 6u32, 3u32, 6u32, 2u32,
         0u32, 4u32, 7u32, 0u32, 7u32, 3u32,
         1u32, 2u32, 6u32, 1u32, 6u32, 5u32])?
        .array(3u32, [1.5, 0.0, 0.0])?.mirror_axes(baku.BA_AXIS_X)?
    let _ = s.mesh("MA",
        [0.2, 0.0, 0.0, 1.2, 0.0, 0.0, 1.2, 1.0, 0.0, 0.2, 1.0, 0.0,
         0.2, 0.0, 1.0, 1.2, 0.0, 1.0, 1.2, 1.0, 1.0, 0.2, 1.0, 1.0],
        [0u32, 2u32, 1u32, 0u32, 3u32, 2u32,
         4u32, 5u32, 6u32, 4u32, 6u32, 7u32,
         0u32, 1u32, 5u32, 0u32, 5u32, 4u32,
         3u32, 7u32, 6u32, 3u32, 6u32, 2u32,
         0u32, 4u32, 7u32, 0u32, 7u32, 3u32,
         1u32, 2u32, 6u32, 1u32, 6u32, 5u32])?
        .mirror_axes(baku.BA_AXIS_X)?.array(3u32, [1.5, 0.0, 0.0])?
}
"#;

const PROP_SCRIPT: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let step = baku.arg_str("step", "build")
    let w = baku.arg_f32("w", 0.03)
    let seg = baku.arg_u32("seg", 1u32)
    let lvl = baku.arg_u32("lvl", 1u32)
    let th = baku.arg_f32("th", 0.05)
    let target = baku.arg_str("target", "BS")
    if step == "build" {
        let bs = s.box("BS", 1.0, 1.0, 1.0)?
        let _ = bs.add_modifier("Bev", baku.ModifierSpec { kind: baku.ModifierKind.Bevel, param0: w, count: seg })?
        let _ = bs.set_modifier_param("Bev", "angle_limit", 0.01)?
        let _ = bs.add_modifier("Sub", baku.ModifierSpec { kind: baku.ModifierKind.Subsurf, count: lvl })?
        let sb = s.box("SB", 1.0, 1.0, 1.0)?
        let _ = sb.add_modifier("Sub", baku.ModifierSpec { kind: baku.ModifierKind.Subsurf, count: lvl })?
        let _ = sb.add_modifier("Bev", baku.ModifierSpec { kind: baku.ModifierKind.Bevel, param0: w, count: seg })?
        let _ = sb.set_modifier_param("Bev", "angle_limit", 0.01)?
        let sob = s.box("SoB", 1.0, 1.0, 1.0)?
        let _ = sob.add_modifier("Sol", baku.ModifierSpec { kind: baku.ModifierKind.Solidify, param0: th, param1: 0.0 })?
        let _ = sob.add_modifier("Bev", baku.ModifierSpec { kind: baku.ModifierKind.Bevel, param0: w, count: seg })?
        let _ = sob.set_modifier_param("Bev", "angle_limit", 0.01)?
        let bso = s.box("BSo", 1.0, 1.0, 1.0)?
        let _ = bso.add_modifier("Bev", baku.ModifierSpec { kind: baku.ModifierKind.Bevel, param0: w, count: seg })?
        let _ = bso.set_modifier_param("Bev", "angle_limit", 0.01)?
        let _ = bso.add_modifier("Sol", baku.ModifierSpec { kind: baku.ModifierKind.Solidify, param0: th, param1: 0.0 })?
    } else if step == "apply" {
        let _ = s.object(target)?.apply_modifiers()?
    }
}
"#;

#[test]
fn t07d_s10_bevel_subsurf_order_noncommutative() {
    let prop = "P-BB-07D-S10-1";
    let sb = Sandbox::new("t07-s10-1").expect("sandbox");
    run_blood(&sb, "s", ORDER_BS_SCRIPT, true, &[], prop);

    let bs_obj = inspect_object(&sb, "s", "BS", prop);
    assert_stack(
        prop,
        "BS",
        &bs_obj,
        &[("Bev", "BEVEL", true, true), ("Sub", "SUBSURF", true, true)],
    );
    let sb_obj = inspect_object(&sb, "s", "SB", prop);
    assert_stack(
        prop,
        "SB",
        &sb_obj,
        &[("Sub", "SUBSURF", true, true), ("Bev", "BEVEL", true, true)],
    );

    let bs = inspect_mesh(&sb, "s", "BS", prop);
    let sb_mesh = inspect_mesh(&sb, "s", "SB", prop);
    assert_closed_inspect(prop, "BS", &bs);
    assert_closed_inspect(prop, "SB", &sb_mesh);
    for (name, value) in [("BS", &bs), ("SB", &sb_mesh)] {
        assert_eq!(value["connected_components"].as_u64(), Some(1), "{prop}: {name}: components");
        assert_eq!(value["genus"].as_u64(), Some(0), "{prop}: {name}: genus");
        assert!(signed_volume(prop, name, value) > 0.2, "{prop}: {name}: volume too small");
    }
    let bs_tris = bs["triangles"].as_u64().unwrap_or(0);
    let sb_tris = sb_mesh["triangles"].as_u64().unwrap_or(0);
    assert!(bs_tris > 12 && sb_tris > 12, "{prop}: both orders must add geometry");
    assert_ne!(bs_tris, sb_tris, "{prop}: bevel/subsurf order must change triangle count");

    let cmp = compare_meshes(&sb, "s", "BS", "SB", 24, prop);
    assert_compare_frames(prop, "BS vs SB", &cmp);
    let summary = &cmp["summary"];
    let sym_max = json_num(&summary["symmetric_mm"]["max"]);
    let sym_mean = json_num(&summary["symmetric_mm"]["mean"]);
    assert!(sym_max > 1.0, "{prop}: Bevel->Sub vs Sub->Bevel symmetric max {sym_max} mm");
    assert!(sym_mean > 0.1, "{prop}: Bevel->Sub vs Sub->Bevel symmetric mean {sym_mean} mm");
    assert!(json_num(&summary["a_to_b_mm"]["max"]) > 0.5, "{prop}: a_to_b max");
    assert!(json_num(&summary["b_to_a_mm"]["max"]) > 0.5, "{prop}: b_to_a max");

    let first = eval_positions(&sb, "s", "BS", prop);
    let second = eval_positions(&sb, "s", "BS", prop);
    assert_positions_near(prop, "BS deterministic eval", &second, &first, 1e-6);

    let bs_after = inspect_object(&sb, "s", "BS", prop);
    assert_stack(
        prop,
        "BS after reads",
        &bs_after,
        &[("Bev", "BEVEL", true, true), ("Sub", "SUBSURF", true, true)],
    );
}

#[test]
fn t07d_s10_solidify_bevel_order_and_apply() {
    let prop = "P-BB-07D-S10-2";
    let sb = Sandbox::new("t07-s10-2").expect("sandbox");
    run_blood(
        &sb,
        "s",
        SOLIDIFY_BEVEL_SCRIPT,
        true,
        &[arg_s("step", "build")],
        prop,
    );

    let sob_obj = inspect_object(&sb, "s", "SoB", prop);
    assert_stack(
        prop,
        "SoB",
        &sob_obj,
        &[("Sol", "SOLIDIFY", true, true), ("Bev", "BEVEL", true, true)],
    );
    let bso_obj = inspect_object(&sb, "s", "BSo", prop);
    assert_stack(
        prop,
        "BSo",
        &bso_obj,
        &[("Bev", "BEVEL", true, true), ("Sol", "SOLIDIFY", true, true)],
    );

    let sob = inspect_mesh(&sb, "s", "SoB", prop);
    let bso = inspect_mesh(&sb, "s", "BSo", prop);
    assert_closed_inspect(prop, "SoB", &sob);
    assert_closed_inspect(prop, "BSo", &bso);
    for (name, value) in [("SoB", &sob), ("BSo", &bso)] {
        assert_eq!(value["connected_components"].as_u64(), Some(2), "{prop}: {name}: shells");
        assert!(signed_volume(prop, name, value) > 0.1, "{prop}: {name}: volume too small");
    }
    let vol_diff = (signed_volume(prop, "SoB", &sob) - signed_volume(prop, "BSo", &bso)).abs();
    assert!(vol_diff > 1.2e-3, "{prop}: Solidify/Bevel volume difference {vol_diff}");

    let cmp = compare_meshes(&sb, "s", "SoB", "BSo", 24, prop);
    assert_compare_frames(prop, "SoB vs BSo", &cmp);
    let summary = &cmp["summary"];
    assert!(json_num(&summary["symmetric_mm"]["max"]) > 1.0, "{prop}: SoB vs BSo max gap");
    assert!(json_num(&summary["symmetric_mm"]["mean"]) > 0.05, "{prop}: SoB vs BSo mean gap");

    let before_inspect = inspect_mesh(&sb, "s", "SoB", prop);
    let before_positions = eval_positions(&sb, "s", "SoB", prop);
    let _ = run_blood(
        &sb,
        "s",
        SOLIDIFY_BEVEL_SCRIPT,
        false,
        &[arg_s("step", "apply"), arg_s("target", "SoB")],
        prop,
    );

    let applied_obj = inspect_object(&sb, "s", "SoB", prop);
    assert_stack(prop, "SoB applied", &applied_obj, &[]);
    let applied = inspect_mesh(&sb, "s", "SoB", prop);
    assert_closed_inspect(prop, "SoB applied", &applied);
    assert_mesh_close_to(prop, "SoB apply", &applied, &before_inspect, 1e-4, 1e-3);
    let after_positions = eval_positions(&sb, "s", "SoB", prop);
    assert_eval_hausdorff(prop, "SoB apply", &after_positions, &before_positions, 1e-5);

    let bso_after = inspect_object(&sb, "s", "BSo", prop);
    assert_stack(
        prop,
        "BSo untouched",
        &bso_after,
        &[("Bev", "BEVEL", true, true), ("Sol", "SOLIDIFY", true, true)],
    );
    let bso_beveled = inspect_mesh(&sb, "s", "BSo", prop);
    let _ = run_blood(
        &sb,
        "s",
        SOLIDIFY_BEVEL_SCRIPT,
        false,
        &[arg_s("step", "remove"), arg_s("target", "BSo")],
        prop,
    );
    let bso_removed_obj = inspect_object(&sb, "s", "BSo", prop);
    assert_stack(prop, "BSo remove", &bso_removed_obj, &[("Sol", "SOLIDIFY", true, true)]);
    let bso_removed = inspect_mesh(&sb, "s", "BSo", prop);
    assert_closed_inspect(prop, "BSo remove", &bso_removed);
    assert_eq!(bso_removed["connected_components"].as_u64(), Some(2), "{prop}: BSo remove shells");
    assert_ne!(
        bso_removed["triangles"].as_u64(),
        bso_beveled["triangles"].as_u64(),
        "{prop}: removing Bevel must change triangle count"
    );
    let _ = run_blood(
        &sb,
        "s",
        SOLIDIFY_BEVEL_SCRIPT,
        false,
        &[arg_s("step", "clear"), arg_s("target", "BSo")],
        prop,
    );
    let bso_cleared_obj = inspect_object(&sb, "s", "BSo", prop);
    assert_stack(prop, "BSo clear", &bso_cleared_obj, &[]);
    let bso_cleared = inspect_mesh(&sb, "s", "BSo", prop);
    assert_closed_inspect(prop, "BSo clear", &bso_cleared);
    assert_eq!(bso_cleared["triangles"].as_u64(), Some(12), "{prop}: cleared base triangles");
    near(prop, "BSo cleared volume", signed_volume(prop, "BSo", &bso_cleared), 1.0, 1e-3);
    bounds_near_inspect(
        prop,
        "BSo cleared",
        &bso_cleared,
        [-0.5, -0.5, -0.5],
        [0.5, 0.5, 0.5],
        1e-3,
    );
}

#[test]
fn t07d_s10_lifecycle_flags_save_reopen() {
    let prop = "P-BB-07D-S10-3";
    let sb = Sandbox::new("t07-s10-3").expect("sandbox");
    run_blood(
        &sb,
        "s",
        LIFE_SCRIPT,
        true,
        &[arg_s("step", "build")],
        prop,
    );

    let life_obj = inspect_object(&sb, "s", "Life", prop);
    assert_stack(
        prop,
        "Life initial",
        &life_obj,
        &[("Sub", "SUBSURF", true, true), ("Bev", "BEVEL", true, true)],
    );
    let sub_ref = inspect_mesh(&sb, "s", "SubRef", prop);
    assert_closed_inspect(prop, "SubRef", &sub_ref);
    assert_eq!(sub_ref["triangles"].as_u64(), Some(72), "{prop}: SubRef triangles");
    let life_full = inspect_mesh(&sb, "s", "Life", prop);
    assert_closed_inspect(prop, "Life full", &life_full);
    let full_tris = life_full["triangles"].as_u64().unwrap_or(0);
    let full_vol = signed_volume(prop, "Life full", &life_full);
    assert!(full_tris > 72, "{prop}: Bevel must add triangles over SubRef");
    let full_positions = eval_positions(&sb, "s", "Life", prop);

    let flag = |target: &str, module: &str, param: &str, value: f64| {
        [
            arg_s("step", "flag"),
            arg_s("target", target),
            arg_s("mod", module),
            arg_s("param", param),
            arg_f("val", value),
        ]
    };

    let _ = run_blood(
        &sb,
        "s",
        LIFE_SCRIPT,
        false,
        &flag("Life", "Bev", "show_render", 0.0),
        prop,
    );
    let life_render_off = inspect_object(&sb, "s", "Life", prop);
    assert_stack(
        prop,
        "Life render off",
        &life_render_off,
        &[("Sub", "SUBSURF", true, true), ("Bev", "BEVEL", true, false)],
    );
    let life_sub_only = inspect_mesh(&sb, "s", "Life", prop);
    assert_closed_inspect(prop, "Life render off", &life_sub_only);
    assert_mesh_close_to(prop, "Life render off vs SubRef", &life_sub_only, &sub_ref, 1e-4, 1e-3);

    let _ = run_blood(
        &sb,
        "s",
        LIFE_SCRIPT,
        false,
        &flag("Life", "Bev", "show_render", 1.0),
        prop,
    );
    let _ = run_blood(
        &sb,
        "s",
        LIFE_SCRIPT,
        false,
        &flag("Life", "Bev", "show_viewport", 0.0),
        prop,
    );
    let life_vp_obj = inspect_object(&sb, "s", "Life", prop);
    assert_stack(
        prop,
        "Life viewport off",
        &life_vp_obj,
        &[("Sub", "SUBSURF", true, true), ("Bev", "BEVEL", false, true)],
    );
    let sub_vp = eval_positions(&sb, "s", "SubRef", prop);
    let life_vp = eval_positions(&sb, "s", "Life", prop);
    assert_eval_hausdorff(prop, "Life viewport off vs SubRef", &life_vp, &sub_vp, 1e-5);

    let _ = run_blood(
        &sb,
        "s",
        LIFE_SCRIPT,
        false,
        &flag("Life", "Bev", "show_viewport", 1.0),
        prop,
    );
    let life_restored = eval_positions(&sb, "s", "Life", prop);
    assert_eval_hausdorff(prop, "Life viewport restored", &life_restored, &full_positions, 1e-5);

    let _ = run_blood(
        &sb,
        "s",
        LIFE_SCRIPT,
        false,
        &flag("Life", "Bev", "show_render", 0.0),
        prop,
    );
    let save_path = sb.work_dir.join("s10_stack.blend");
    let save_str = save_path.to_string_lossy().into_owned();
    let _ = rpc_ok(&sb, "s", "session.save", json!({"path": save_str}), prop);
    let _ = rpc_ok(&sb, "r", "session.open", json!({"path": save_str}), prop);

    let saved_obj = inspect_object(&sb, "r", "Life", prop);
    assert_stack(
        prop,
        "Life reopened",
        &saved_obj,
        &[("Sub", "SUBSURF", true, true), ("Bev", "BEVEL", true, false)],
    );
    let sub_ref_r = inspect_mesh(&sb, "r", "SubRef", prop);
    assert_closed_inspect(prop, "SubRef reopened", &sub_ref_r);
    let life_saved = inspect_mesh(&sb, "r", "Life", prop);
    assert_mesh_close_to(prop, "Life reopened render off", &life_saved, &sub_ref_r, 1e-4, 1e-3);

    let _ = run_blood(
        &sb,
        "r",
        LIFE_SCRIPT,
        false,
        &flag("Life", "Bev", "show_render", 1.0),
        prop,
    );
    let life_reopened_full = inspect_mesh(&sb, "r", "Life", prop);
    assert_eq!(
        life_reopened_full["triangles"].as_u64(),
        Some(full_tris),
        "{prop}: reopened full stack triangles"
    );
    near(
        prop,
        "reopened full volume",
        signed_volume(prop, "reopened full", &life_reopened_full),
        full_vol,
        1e-4,
    );
    let reopened_positions = eval_positions(&sb, "r", "Life", prop);
    assert_eval_hausdorff(prop, "reopened full", &reopened_positions, &full_positions, 1e-5);

    let _ = run_blood(
        &sb,
        "r",
        LIFE_SCRIPT,
        false,
        &flag("Life", "Bev", "show_render", 0.0),
        prop,
    );
    let _ = run_blood(
        &sb,
        "r",
        LIFE_SCRIPT,
        false,
        &[arg_s("step", "apply"), arg_s("target", "Life")],
        prop,
    );
    let applied_obj = inspect_object(&sb, "r", "Life", prop);
    assert_stack(prop, "Life applied", &applied_obj, &[]);
    let applied = inspect_mesh(&sb, "r", "Life", prop);
    assert_closed_inspect(prop, "Life applied", &applied);
    assert_mesh_close_to(prop, "Life applied vs SubRef", &applied, &sub_ref_r, 1e-4, 1e-3);
    let applied_positions = eval_positions(&sb, "r", "Life", prop);
    let sub_positions_r = eval_positions(&sb, "r", "SubRef", prop);
    assert_eval_hausdorff(
        prop,
        "Life applied vs SubRef",
        &applied_positions,
        &sub_positions_r,
        1e-5,
    );
}

#[test]
#[ignore = "known-bug: crates/ba-core/src/dom/mod.rs:1750-1769 — nested transaction publishes the viewport-evaluated graph to self.store while outer rollback restores only self.doc (not self.store), so mesh.inspect after mesh.evaluate reads the viewport stack"]
fn t07d_s10_inspect_render_stack_after_viewport_read() {
    let prop = "P-BB-07D-S10-3B";
    let sb = Sandbox::new("t07-s10-3b").expect("sandbox");
    run_blood(
        &sb,
        "s",
        LIFE_SCRIPT,
        true,
        &[arg_s("step", "build")],
        prop,
    );
    let full = inspect_mesh(&sb, "s", "Life", prop);
    assert_closed_inspect(prop, "Life full", &full);
    let full_tris = full["triangles"].as_u64().unwrap_or(0);
    let full_vol = signed_volume(prop, "Life full", &full);

    let _ = run_blood(
        &sb,
        "s",
        LIFE_SCRIPT,
        false,
        &[
            arg_s("step", "flag"),
            arg_s("target", "Life"),
            arg_s("mod", "Bev"),
            arg_s("param", "show_viewport"),
            arg_f("val", 0.0),
        ],
        prop,
    );
    let _ = eval_positions(&sb, "s", "Life", prop);
    let inspected = inspect_mesh(&sb, "s", "Life", prop);
    assert_eq!(
        inspected["triangles"].as_u64(),
        Some(full_tris),
        "{prop}: mesh.inspect must use render stack"
    );
    near(
        prop,
        "Life render volume while viewport off",
        signed_volume(prop, "Life render", &inspected),
        full_vol,
        1e-4,
    );
}

#[test]
fn t07d_s10_compare_modifier_identity_and_displaced_gap() {
    let prop = "P-BB-07D-S10-4";
    let sb = Sandbox::new("t07-s10-4").expect("sandbox");
    run_blood(&sb, "s", COMPARE_SCRIPT, true, &[], prop);

    let a = inspect_mesh(&sb, "s", "A", prop);
    let b = inspect_mesh(&sb, "s", "B", prop);
    let c = inspect_mesh(&sb, "s", "C", prop);
    for (name, value, tris) in [("A", &a, 72u64), ("B", &b, 72), ("C", &c, 288)] {
        assert_closed_inspect(prop, name, value);
        assert_eq!(value["genus"].as_u64(), Some(0), "{prop}: {name}: genus");
        assert_eq!(value["triangles"].as_u64(), Some(tris), "{prop}: {name}: triangles");
    }

    let same = compare_meshes(&sb, "s", "A", "B", 16, prop);
    assert_compare_frames(prop, "A vs B", &same);
    for direction in ["symmetric_mm", "a_to_b_mm", "b_to_a_mm"] {
        for key in ["mean", "p50", "p95", "p99", "max"] {
            let value = json_num(&same["summary"][direction][key]);
            assert!(
                value.abs() <= 1e-6,
                "{prop}: identical modifier eval {direction}.{key} = {value}"
            );
        }
    }
    near(prop, "A vs B silhouette", json_num(&same["summary"]["silhouette_iou"]), 1.0, 1e-12);
    let same_views = same["frames"][0]["views"].as_array().cloned().unwrap_or_default();
    assert_eq!(same_views.len(), 3, "{prop}: default compare views");
    for view in &same_views {
        assert_eq!(view["changed_silhouette_pixels"].as_u64(), Some(0), "{prop}: changed pixels");
        let contour = json_num(&view["contour_displacement_px"]["max"]);
        assert!(contour.is_finite() && contour.abs() <= 1e-9, "{prop}: contour max {contour}");
    }

    let diff = compare_meshes(&sb, "s", "A", "C", 16, prop);
    assert_compare_frames(prop, "A vs C", &diff);
    let summary = &diff["summary"];
    let max_gap = json_num(&summary["symmetric_mm"]["max"]);
    assert!(max_gap > 0.5, "{prop}: Sub1 vs Sub2 symmetric max {max_gap} mm");
    assert!(json_num(&summary["symmetric_mm"]["mean"]) > 0.0, "{prop}: Sub1 vs Sub2 mean");
    assert!(json_num(&summary["symmetric_mm"]["p95"]) > 0.0, "{prop}: Sub1 vs Sub2 p95");
    assert!(
        json_num(&summary["a_to_b_mm"]["max"]) <= 1e-9,
        "{prop}: Sub1 vertices lie on the finer Sub2 limit surface, a_to_b max {} mm",
        json_num(&summary["a_to_b_mm"]["max"])
    );
    assert!(
        json_num(&summary["a_to_b_mm"]["mean"]) <= 1e-9,
        "{prop}: Sub1 vertices lie on the finer Sub2 limit surface, a_to_b mean {} mm",
        json_num(&summary["a_to_b_mm"]["mean"])
    );
    assert!(json_num(&summary["b_to_a_mm"]["max"]) > 0.0, "{prop}: Sub1 vs Sub2 b_to_a");

    let gap = compare_meshes(&sb, "s", "Flat", "Lifted", 16, prop);
    assert_compare_frames(prop, "Flat vs Lifted", &gap);
    let gap_summary = &gap["summary"];
    near(
        prop,
        "displaced symmetric max",
        json_num(&gap_summary["symmetric_mm"]["max"]),
        200.0,
        1.0,
    );
    assert!(json_num(&gap_summary["symmetric_mm"]["mean"]) > 50.0, "{prop}: displaced mean");
    near(
        prop,
        "displaced a_to_b max",
        json_num(&gap_summary["a_to_b_mm"]["max"]),
        200.0,
        1.0,
    );
    near(
        prop,
        "displaced b_to_a max",
        json_num(&gap_summary["b_to_a_mm"]["max"]),
        200.0,
        1.0,
    );
}

#[test]
fn t07d_s10_displace_subsurf_commutes() {
    let prop = "P-BB-07D-S10-5";
    let sb = Sandbox::new("t07-s10-5").expect("sandbox");
    run_blood(&sb, "s", DISPLACE_SCRIPT, true, &[], prop);

    let ds_obj = inspect_object(&sb, "s", "DS", prop);
    assert_stack(
        prop,
        "DS",
        &ds_obj,
        &[("Disp", "DISPLACE", true, true), ("Sub", "SUBSURF", true, true)],
    );
    let sd_obj = inspect_object(&sb, "s", "SD", prop);
    assert_stack(
        prop,
        "SD",
        &sd_obj,
        &[("Sub", "SUBSURF", true, true), ("Disp", "DISPLACE", true, true)],
    );
    let m0_obj = inspect_object(&sb, "s", "M0", prop);
    assert_stack(
        prop,
        "M0",
        &m0_obj,
        &[("Sub", "SUBSURF", true, true), ("Disp", "DISPLACE", true, true)],
    );

    let sub_ref = inspect_mesh(&sb, "s", "SubRef", prop);
    let ds = inspect_mesh(&sb, "s", "DS", prop);
    let sd = inspect_mesh(&sb, "s", "SD", prop);
    let m0 = inspect_mesh(&sb, "s", "M0", prop);
    assert_closed_inspect(prop, "SubRef", &sub_ref);
    let sub_tris = sub_ref["triangles"].as_u64().unwrap_or(0);
    let sub_vol = signed_volume(prop, "SubRef", &sub_ref);
    for (name, value) in [("DS", &ds), ("SD", &sd), ("M0", &m0)] {
        assert_closed_inspect(prop, name, value);
        assert_eq!(value["connected_components"].as_u64(), Some(1), "{prop}: {name}: components");
        assert_eq!(value["genus"].as_u64(), Some(0), "{prop}: {name}: genus");
        assert_eq!(value["triangles"].as_u64(), Some(sub_tris), "{prop}: {name}: triangles");
        near(
            prop,
            &format!("{name} volume"),
            signed_volume(prop, name, value),
            sub_vol,
            1e-4,
        );
    }

    let sub_min = json_vec3(&sub_ref["bbox"]["min"]);
    let sub_max = json_vec3(&sub_ref["bbox"]["max"]);
    let ds_min = json_vec3(&ds["bbox"]["min"]);
    let ds_max = json_vec3(&ds["bbox"]["max"]);
    let sd_min = json_vec3(&sd["bbox"]["min"]);
    let sd_max = json_vec3(&sd["bbox"]["max"]);
    let m0_min = json_vec3(&m0["bbox"]["min"]);
    let m0_max = json_vec3(&m0["bbox"]["max"]);
    for axis in 0..3 {
        near(prop, &format!("DS vs SD min[{axis}]"), ds_min[axis], sd_min[axis], 1e-3);
        near(prop, &format!("DS vs SD max[{axis}]"), ds_max[axis], sd_max[axis], 1e-3);
    }
    for axis in 0..2 {
        near(
            prop,
            &format!("DS bbox min[{axis}] vs SubRef"),
            ds_min[axis],
            sub_min[axis],
            1e-3,
        );
        near(
            prop,
            &format!("DS bbox max[{axis}] vs SubRef"),
            ds_max[axis],
            sub_max[axis],
            1e-3,
        );
        near(
            prop,
            &format!("SD bbox min[{axis}] vs SubRef"),
            sd_min[axis],
            sub_min[axis],
            1e-3,
        );
        near(
            prop,
            &format!("SD bbox max[{axis}] vs SubRef"),
            sd_max[axis],
            sub_max[axis],
            1e-3,
        );
    }
    near(prop, "DS z shift min", ds_min[2] - sub_min[2], 0.2, 1e-3);
    near(prop, "DS z shift max", ds_max[2] - sub_max[2], 0.2, 1e-3);
    near(prop, "SD z shift min", sd_min[2] - sub_min[2], 0.2, 1e-3);
    near(prop, "SD z shift max", sd_max[2] - sub_max[2], 0.2, 1e-3);
    near(prop, "M0 z shift min", m0_min[2] - sub_min[2], 0.4, 1e-3);
    near(prop, "M0 z shift max", m0_max[2] - sub_max[2], 0.4, 1e-3);

    let cmp = compare_meshes(&sb, "s", "DS", "SD", 16, prop);
    assert_compare_frames(prop, "DS vs SD", &cmp);
    let summary = &cmp["summary"];
    let sym_max = json_num(&summary["symmetric_mm"]["max"]);
    let sym_mean = json_num(&summary["symmetric_mm"]["mean"]);
    assert!(sym_max <= 0.01, "{prop}: DS vs SD symmetric max {sym_max} mm");
    assert!(sym_mean <= 0.01, "{prop}: DS vs SD symmetric mean {sym_mean} mm");
    let iou = json_num(&summary["silhouette_iou"]);
    assert!(iou >= 1.0 - 1e-6, "{prop}: DS vs SD silhouette_iou {iou}");
}

#[test]
fn t07d_s10_destructive_mirror_array_bevel_order() {
    let prop = "P-BB-07D-S10-6";
    let sb = Sandbox::new("t07-s10-6").expect("sandbox");
    run_blood(&sb, "s", DESTRUCTIVE_SCRIPT, true, &[], prop);

    for name in ["M", "MB", "BM", "AM", "MA"] {
        let detail = inspect_object(&sb, "s", name, prop);
        assert_stack(prop, name, &detail, &[]);
    }

    let m = inspect_mesh(&sb, "s", "M", prop);
    assert_closed_inspect(prop, "M", &m);
    assert_eq!(m["connected_components"].as_u64(), Some(1), "{prop}: M components");
    assert_eq!(m["genus"].as_u64(), Some(0), "{prop}: M genus");
    near(prop, "M volume", signed_volume(prop, "M", &m), 2.0, 1e-3);
    bounds_near_inspect(prop, "M", &m, [-1.0, 0.0, 0.0], [1.0, 1.0, 1.0], 1e-3);

    let mb = inspect_mesh(&sb, "s", "MB", prop);
    let bm = inspect_mesh(&sb, "s", "BM", prop);
    assert_closed_inspect(prop, "MB mirror->bevel", &mb);
    assert_closed_inspect(prop, "BM bevel->mirror", &bm);
    let mb_vol = signed_volume(prop, "MB", &mb);
    let bm_vol = signed_volume(prop, "BM", &bm);
    assert!(mb_vol > 0.5 && bm_vol > 0.5, "{prop}: bevel orders volume too small");
    assert!(
        (mb_vol - bm_vol).abs() > 1e-4,
        "{prop}: mirror->bevel vs bevel->mirror volumes {mb_vol} vs {bm_vol}"
    );
    let cmp = compare_meshes(&sb, "s", "MB", "BM", 16, prop);
    assert_compare_frames(prop, "MB vs BM", &cmp);
    assert!(
        json_num(&cmp["summary"]["symmetric_mm"]["max"]) > 1.0,
        "{prop}: mirror/bevel order symmetric max gap"
    );
    assert!(
        json_num(&cmp["summary"]["symmetric_mm"]["mean"]) > 0.0,
        "{prop}: mirror/bevel order symmetric mean gap"
    );

    let am = inspect_mesh(&sb, "s", "AM", prop);
    let ma = inspect_mesh(&sb, "s", "MA", prop);
    assert_closed_inspect(prop, "AM array->mirror", &am);
    assert_closed_inspect(prop, "MA mirror->array", &ma);
    near(prop, "AM volume", signed_volume(prop, "AM", &am), 6.0, 0.05);
    near(prop, "MA volume", signed_volume(prop, "MA", &ma), 6.0, 0.05);
    let am_min = json_vec3(&am["bbox"]["min"]);
    let am_max = json_vec3(&am["bbox"]["max"]);
    let ma_min = json_vec3(&ma["bbox"]["min"]);
    let ma_max = json_vec3(&ma["bbox"]["max"]);
    assert!(am_min[0] < -4.0, "{prop}: array->mirror bbox min x {}", am_min[0]);
    assert!(ma_min[0] > -1.5, "{prop}: mirror->array bbox min x {}", ma_min[0]);
    near(prop, "AM max x", am_max[0], 4.2, 1e-3);
    near(prop, "MA max x", ma_max[0], 4.2, 1e-3);
    for axis in 1..3 {
        near(prop, &format!("AM min[{axis}]"), am_min[axis], 0.0, 1e-3);
        near(prop, &format!("AM max[{axis}]"), am_max[axis], 1.0, 1e-3);
        near(prop, &format!("MA min[{axis}]"), ma_min[axis], 0.0, 1e-3);
        near(prop, &format!("MA max[{axis}]"), ma_max[axis], 1.0, 1e-3);
    }
    let cmp = compare_meshes(&sb, "s", "AM", "MA", 16, prop);
    assert_compare_frames(prop, "AM vs MA", &cmp);
    assert!(
        json_num(&cmp["summary"]["symmetric_mm"]["max"]) > 100.0,
        "{prop}: array/mirror order symmetric max gap"
    );
    assert!(
        json_num(&cmp["summary"]["symmetric_mm"]["mean"]) > 5.0,
        "{prop}: array/mirror order symmetric mean gap"
    );
}

#[test]
fn t07d_s10_modifier_stack_order_property() {
    let prop = "P-BB-07D-S10-7";
    let sb = Sandbox::new("t07-s10-7").expect("sandbox");
    let generator = gens::tuple((
        gens::f32_range(0.01..=0.04),
        gens::u32_range(1..=2),
        gens::u32_range(1..=2),
        gens::f32_range(0.03..=0.08),
    ));
    bb_property(prop, 6, generator, |_cx, (w, seg, lvl, th)| {
        let w = round4(w);
        let th = round4(th);
        let args = [
            arg_s("step", "build"),
            arg_f("w", w),
            arg_u("seg", seg),
            arg_u("lvl", lvl),
            arg_f("th", th),
        ];
        let _ = run_blood(&sb, "s", PROP_SCRIPT, true, &args, prop);

        let bs_obj = inspect_object(&sb, "s", "BS", prop);
        assert_stack(
            prop,
            "BS",
            &bs_obj,
            &[("Bev", "BEVEL", true, true), ("Sub", "SUBSURF", true, true)],
        );
        let sb_obj = inspect_object(&sb, "s", "SB", prop);
        assert_stack(
            prop,
            "SB",
            &sb_obj,
            &[("Sub", "SUBSURF", true, true), ("Bev", "BEVEL", true, true)],
        );
        let sob_obj = inspect_object(&sb, "s", "SoB", prop);
        assert_stack(
            prop,
            "SoB",
            &sob_obj,
            &[("Sol", "SOLIDIFY", true, true), ("Bev", "BEVEL", true, true)],
        );
        let bso_obj = inspect_object(&sb, "s", "BSo", prop);
        assert_stack(
            prop,
            "BSo",
            &bso_obj,
            &[("Bev", "BEVEL", true, true), ("Sol", "SOLIDIFY", true, true)],
        );

        let bs = inspect_mesh(&sb, "s", "BS", prop);
        let sb_mesh = inspect_mesh(&sb, "s", "SB", prop);
        let sob = inspect_mesh(&sb, "s", "SoB", prop);
        let bso = inspect_mesh(&sb, "s", "BSo", prop);
        assert_closed_inspect(prop, "BS", &bs);
        assert_closed_inspect(prop, "SB", &sb_mesh);
        assert_closed_inspect(prop, "SoB", &sob);
        assert_closed_inspect(prop, "BSo", &bso);
        for (name, value) in [("BS", &bs), ("SB", &sb_mesh)] {
            assert_eq!(value["connected_components"].as_u64(), Some(1), "{prop}: {name}: components");
            assert_eq!(value["genus"].as_u64(), Some(0), "{prop}: {name}: genus");
        }
        for (name, value) in [("SoB", &sob), ("BSo", &bso)] {
            assert_eq!(value["connected_components"].as_u64(), Some(2), "{prop}: {name}: shells");
        }
        assert_ne!(
            bs["triangles"].as_u64(),
            sb_mesh["triangles"].as_u64(),
            "{prop}: BS/SB triangle counts must differ (w={w}, seg={seg}, lvl={lvl})"
        );
        let bs_vol = signed_volume(prop, "BS", &bs);
        let sb_vol = signed_volume(prop, "SB", &sb_mesh);
        assert!(
            (bs_vol - sb_vol).abs() > 1e-4,
            "{prop}: BS/SB volume diff too small: {bs_vol} vs {sb_vol}"
        );
        let cmp_bs = compare_meshes(&sb, "s", "BS", "SB", 16, prop);
        assert_compare_frames(prop, "BS vs SB", &cmp_bs);
        let min_gap = 1000.0 * w * 0.05;
        let bs_sym_max = json_num(&cmp_bs["summary"]["symmetric_mm"]["max"]);
        assert!(
            bs_sym_max > min_gap,
            "{prop}: BS/SB symmetric max {bs_sym_max} <= {min_gap} (w={w})"
        );
        assert!(
            json_num(&cmp_bs["summary"]["symmetric_mm"]["mean"]) > 0.0,
            "{prop}: BS/SB symmetric mean must be positive"
        );

        let sob_vol = signed_volume(prop, "SoB", &sob);
        let bso_vol = signed_volume(prop, "BSo", &bso);
        assert!(
            (sob_vol - bso_vol).abs() > 0.5 * w * th,
            "{prop}: SoB/BSo volume diff too small: {sob_vol} vs {bso_vol} (w={w}, th={th})"
        );
        let cmp_sob = compare_meshes(&sb, "s", "SoB", "BSo", 16, prop);
        assert_compare_frames(prop, "SoB vs BSo", &cmp_sob);
        let sob_sym_max = json_num(&cmp_sob["summary"]["symmetric_mm"]["max"]);
        assert!(
            sob_sym_max > min_gap,
            "{prop}: SoB/BSo symmetric max {sob_sym_max} <= {min_gap} (w={w})"
        );
        assert!(
            json_num(&cmp_sob["summary"]["symmetric_mm"]["mean"]) > 0.0,
            "{prop}: SoB/BSo symmetric mean must be positive"
        );

        let before = inspect_mesh(&sb, "s", "BS", prop);
        let before_positions = eval_positions(&sb, "s", "BS", prop);
        let apply_args = [
            arg_s("step", "apply"),
            arg_s("target", "BS"),
            arg_f("w", w),
            arg_u("seg", seg),
            arg_u("lvl", lvl),
            arg_f("th", th),
        ];
        let _ = run_blood(&sb, "s", PROP_SCRIPT, false, &apply_args, prop);
        let applied_obj = inspect_object(&sb, "s", "BS", prop);
        assert_stack(prop, "BS applied", &applied_obj, &[]);
        let after = inspect_mesh(&sb, "s", "BS", prop);
        assert_closed_inspect(prop, "BS applied", &after);
        assert_mesh_close_to(prop, "BS apply", &after, &before, 1e-4, 1e-3);
        let after_positions = eval_positions(&sb, "s", "BS", prop);
        assert_eval_hausdorff(prop, "BS apply", &after_positions, &before_positions, 1e-5);
    })
    .check();
}
