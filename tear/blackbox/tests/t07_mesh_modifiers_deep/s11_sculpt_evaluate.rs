//! T07 deep section 11: sculpt strokes locality/symmetry/refusals, `mesh.from_buffers`,
//! `mesh.evaluate`, and modifier/shape-key composition.

use crate::common::{
    arg_f, arg_u, assert_closed_inspect, dist3, export_glb_info, inspect_mesh, inspect_object,
    json_num, json_vec3, near, reset_scene, rpc_err_code, rpc_ok, run_blood, run_blood_err,
};
use ba_tear_bb::{Sandbox, bb_property};
use serde_json::{Value, json};
use tear_pbt::prelude::*;

const SC_SPHERE: &str = r#"use baku;

pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let r = baku.arg_f32("r", 1.0)
    let segs = baku.arg_u32("segs", 24u32)
    let _ = s.sphere("S", r, segs)?
}
"#;

const SC_CUBE_ARGS: &str = r#"use baku;

pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let _ = s.box("C", baku.arg_f32("x", 1.0), baku.arg_f32("y", 1.0), baku.arg_f32("z", 1.0))?
}
"#;

const SC_CUBE: &str = r#"use baku;

pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let _ = s.box("C", 1.0, 1.0, 1.0)?
}
"#;

const SC_SHEETS: &str = r#"use baku;

pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let _ = s.mesh("Sheets", [0.0,0.0,0.0, 0.01,0.0,0.0, 0.0,0.01,0.0, 0.0,0.0,0.002, 0.01,0.0,0.002, 0.0,0.01,0.002], [0u32,1u32,2u32, 3u32,4u32,5u32])?
}
"#;

const SC_MASK: &str = r#"use baku;

pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let o = s.box("M", 1.0, 1.0, 1.0)?
    let _ = o.vertex_group("M", [1.0,0.5,0.0,1.0,0.5,0.0,1.0,0.5])?
}
"#;

const SC_WORLD: &str = r#"use baku;

pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let o = s.box("W", 1.0, 1.0, 1.0)?
    let p = o.at(1.0, 2.0, 3.0)?
    let _ = p.scale(2.0, 2.0, 2.0)?
}
"#;

const SC_PLANE_KEY: &str = r#"use baku;

pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let p = s.plane("K", 2.0, 2.0)?
    let _ = p.shape_key("Lift", [-1.0,-1.0,0.0, 1.0,-1.0,0.0, 1.0,1.0,0.5, -1.0,1.0,0.5])?
}
"#;

const SC_FLAT: &str = r#"use baku;

pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let p = s.plane("Holder", 1.0, 1.0)?.scale(0.000000000000000000000000000001, 0.000000000000000000000000000001, 0.000000000000000000000000000001)?
    let o = s.plane("Flat", 1.0, 1.0)?.scale(0.000000000000000000000000000001, 0.000000000000000000000000000001, 0.000000000000000000000000000001)?.parent(p)?
}
"#;

const SC_EVAL: &str = r#"use baku;

pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let o = s.mesh("E", [0.0,0.0,0.0, 1.0,0.0,0.0, 0.0,1.0,0.0, 0.0,0.0,1.0], [0u32,2u32,1u32, 0u32,1u32,3u32, 1u32,2u32,3u32, 2u32,0u32,3u32])?
    let q = o.at(2.0, 0.0, 0.0)?
    let sk = q.shape_key("Shift", [0.0,0.0,0.5, 1.0,0.0,0.5, 0.0,1.0,0.5, 0.0,0.0,1.5])?
    let _ = sk.key(1u32, 0.0)?
    let _ = sk.key(10u32, 1.0)?
    let _ = q.add_modifier("Sub", baku.ModifierSpec { kind: baku.ModifierKind.Subsurf, count: 1u32 })?
    s.frame(1u32)?
}
"#;

const SC_FRAME: &str = r#"use baku;

pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let f = baku.arg_u32("f", 10u32)
    s.frame(f)?
}
"#;

const SC_TETRA_KEY_SETUP: &str = r#"use baku;

pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let o = s.mesh("K", [0.0,0.0,0.0, 1.0,0.0,0.0, 0.0,1.0,0.0, 0.0,0.0,1.0], [0u32,2u32,1u32, 0u32,1u32,3u32, 1u32,2u32,3u32, 2u32,0u32,3u32])?
    let sk = o.shape_key("Lift", [0.0,0.0,0.5, 1.0,0.0,0.5, 0.0,1.0,0.5, 0.0,0.0,1.5])?
    let _ = sk.set(0.0)?
    let _ = o.add_modifier("Sub", baku.ModifierSpec { kind: baku.ModifierKind.Subsurf, count: 1u32 })?
}
"#;

const SC_TETRA_KEY_APPLY: &str = r#"use baku;

pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let o = s.object("K")?
    let _ = o.apply_modifiers()?
}
"#;

const SC_SET_WEIGHT: &str = r#"use baku;

pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let o = s.object("K")?
    let w = baku.arg_f32("w", 1.0)
    let _ = o.set_shape_key("Lift", w)?
}
"#;

fn row_positions(row: &Value) -> Vec<[f64; 3]> {
    row["positions"]
        .as_array()
        .map(|items| items.iter().map(json_vec3).collect())
        .unwrap_or_default()
}

fn row_normals(row: &Value) -> Vec<[f64; 3]> {
    row["normals"]
        .as_array()
        .map(|items| items.iter().map(json_vec3).collect())
        .unwrap_or_default()
}

fn eval_object_positions(sb: &Sandbox, session: &str, object: &str, prop: &str) -> Vec<[f64; 3]> {
    let result = rpc_ok(
        sb,
        session,
        "mesh.evaluate",
        json!({"objects": [object], "solver": "BLENDER"}),
        prop,
    );
    row_positions(&result["results"][0])
}

fn sculpt_one(sb: &Sandbox, session: &str, object: &str, space: &str, stroke: Value, prop: &str) -> Value {
    let mut params = json!({"object": object, "strokes": [stroke]});
    if space != "object" {
        params["space"] = json!(space);
    }
    rpc_ok(sb, session, "mesh.sculpt_strokes", params, prop)
}

fn sorted_strings(prop: &str, what: &str, value: &Value) -> Vec<String> {
    let items = value
        .as_array()
        .unwrap_or_else(|| panic!("{prop}: {what}: expected array"));
    let mut out: Vec<String> = items
        .iter()
        .map(|v| {
            v.as_str()
                .unwrap_or_else(|| panic!("{prop}: {what}: expected string"))
                .to_owned()
        })
        .collect();
    out.sort();
    out
}

fn modifier_names(inspect: &Value) -> Vec<String> {
    inspect["modifiers"]
        .as_array()
        .map(|arr| {
            arr.iter()
                .filter_map(|m| m["name"].as_str().map(str::to_owned))
                .collect()
        })
        .unwrap_or_default()
}

fn key_block_entries(inspect: &Value) -> Vec<(String, f64)> {
    inspect["key_blocks"]
        .as_array()
        .map(|arr| {
            arr.iter()
                .map(|k| (k["name"].as_str().unwrap_or("").to_owned(), json_num(&k["value"])))
                .collect()
        })
        .unwrap_or_default()
}

fn falloff_weight(kind: &str, t: f64) -> f64 {
    let t = t.clamp(0.0, 1.0);
    match kind {
        "smooth" => (1.0 - t).powi(2) * (1.0 + 2.0 * t),
        "sphere" => (1.0 - t * t).max(0.0).sqrt(),
        "sharp" => (1.0 - t).powi(2),
        _ => 1.0,
    }
}

fn fresh_sphere(sb: &Sandbox, session: &str, prop: &str) -> Vec<[f64; 3]> {
    reset_scene(sb, session, prop);
    let _ = run_blood(
        sb,
        session,
        SC_SPHERE,
        false,
        &[arg_f("r", 1.0), arg_u("segs", 24)],
        prop,
    );
    eval_object_positions(sb, session, "S", prop)
}

fn fresh_cube(sb: &Sandbox, session: &str, prop: &str) -> Vec<[f64; 3]> {
    reset_scene(sb, session, prop);
    let _ = run_blood(
        sb,
        session,
        SC_CUBE_ARGS,
        false,
        &[arg_f("x", 1.0), arg_f("y", 1.0), arg_f("z", 1.0)],
        prop,
    );
    eval_object_positions(sb, session, "C", prop)
}

fn check_eval_row(
    prop: &str,
    what: &str,
    row: &Value,
    expected_verts: usize,
    expected_tris: usize,
) -> Vec<[f64; 3]> {
    let positions = row_positions(row);
    assert_eq!(positions.len(), expected_verts, "{prop}: {what}: vertex count");
    let normals = row_normals(row);
    assert_eq!(normals.len(), expected_verts, "{prop}: {what}: normal count");
    for (i, n) in normals.iter().enumerate() {
        for c in n {
            assert!(c.is_finite(), "{prop}: {what}: non-finite normal {i}");
        }
        let len = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
        near(prop, &format!("{what}: unit normal {i}"), len, 1.0, 1e-3);
    }
    let faces = row["faces"]
        .as_array()
        .unwrap_or_else(|| panic!("{prop}: {what}: faces missing"));
    let mut tri_sum = 0usize;
    for (fi, face) in faces.iter().enumerate() {
        let idx = face
            .as_array()
            .unwrap_or_else(|| panic!("{prop}: {what}: face {fi} not array"));
        assert!(idx.len() >= 3, "{prop}: {what}: face {fi} shorter than 3");
        tri_sum += idx.len() - 2;
        for corner in idx {
            let ci = corner
                .as_u64()
                .unwrap_or_else(|| panic!("{prop}: {what}: face {fi} bad index"));
            assert!(
                (ci as usize) < expected_verts,
                "{prop}: {what}: face {fi} index {ci} >= {expected_verts}"
            );
        }
    }
    assert_eq!(tri_sum, expected_tris, "{prop}: {what}: triangle sum");
    positions
}

#[test]
fn t07d_s11_sculpt_radius_falloff_sign_pbt() {
    const PROP: &str = "P-BB-07D-S11-1";
    let sb = Sandbox::new("t07-s11-1").expect("sandbox");
    let session = "s";

    bb_property(
        PROP,
        6,
        gens::tuple((
            gens::bool(),
            gens::usize_range(0..=3),
            gens::f32_range(0.28..=0.72),
            gens::f32_range(0.01..=0.06),
        )),
        |_cx, (deflate, falloff_idx, radius, strength)| {
            let before = fresh_sphere(&sb, session, PROP);
            assert!(before.len() >= 24, "{PROP}: sphere has too few vertices");
            let falloff = ["smooth", "sphere", "sharp", "constant"][falloff_idx];
            let op = if deflate { "deflate" } else { "inflate" };
            let radius_f = f64::from(radius);
            let strength_f = f64::from(strength);
            let stroke = json!({
                "op": op,
                "at": [1.0, 0.0, 0.0],
                "radius": radius_f,
                "strength": strength_f,
                "falloff": falloff,
                "topology_aware": false,
                "mirror": "none"
            });
            let res = sculpt_one(&sb, session, "S", "object", stroke, PROP);
            assert_eq!(res["strokes_applied"].as_i64(), Some(1), "{PROP}: strokes_applied");
            let after = eval_object_positions(&sb, session, "S", PROP);
            assert_eq!(after.len(), before.len(), "{PROP}: vertex count changed");
            let mut affected = 0usize;
            let mut max_disp = 0.0_f64;
            for (b, a) in before.iter().zip(after.iter()) {
                let d = dist3(*b, *a);
                if a != b {
                    affected += 1;
                }
                if d > max_disp {
                    max_disp = d;
                }
                let dist = dist3(*b, [1.0, 0.0, 0.0]);
                if dist > radius_f + 1e-4 {
                    assert_eq!(
                        a, b,
                        "{PROP}: vertex at dist {dist} > radius {radius_f} must be strictly unchanged"
                    );
                } else if dist < radius_f - 1e-4 {
                    let t = dist / radius_f;
                    let w = falloff_weight(falloff, t);
                    let want = strength_f * w;
                    let tol = 4e-6 + 5e-5 * want;
                    assert!(
                        (d - want).abs() <= tol,
                        "{PROP}: {op}/{falloff} radius {radius_f} strength {strength_f} dist {dist}: |disp| {d} != {want} (tol {tol})"
                    );
                    if d > 1e-5 {
                        let dot = (a[0] - b[0]) * b[0] + (a[1] - b[1]) * b[1] + (a[2] - b[2]) * b[2];
                        if deflate {
                            assert!(dot < 0.0, "{PROP}: deflate displacement must point inward, dot {dot}");
                        } else {
                            assert!(dot > 0.0, "{PROP}: inflate displacement must point outward, dot {dot}");
                        }
                    }
                }
            }
            assert_eq!(
                res["vertices_affected"].as_u64(),
                Some(affected as u64),
                "{PROP}: vertices_affected mismatch"
            );
            let reported_mm = json_num(&res["max_displacement_mm"]);
            near(PROP, "max_displacement_mm", reported_mm, max_disp * 1000.0, 0.5);
            let bd = &res["bounds_delta"];
            for key in ["min", "max"] {
                for v in json_vec3(&bd[key]) {
                    assert!(v.is_finite(), "{PROP}: bounds_delta.{key} must be finite");
                }
            }
        },
    )
    .check();

    // Fixed appendix: linearity in strength, deflate/inflate negation, exact replay.
    let before0 = fresh_sphere(&sb, session, PROP);
    let stroke_inflate = |strength: f64| {
        json!({
            "op": "inflate",
            "at": [1.0, 0.0, 0.0],
            "radius": 0.5,
            "strength": strength,
            "falloff": "smooth",
            "topology_aware": false,
            "mirror": "none"
        })
    };
    let _ = sculpt_one(&sb, session, "S", "object", stroke_inflate(0.04), PROP);
    let after_inflate = eval_object_positions(&sb, session, "S", PROP);

    let before1 = fresh_sphere(&sb, session, PROP);
    assert_eq!(before0, before1, "{PROP}: fresh spheres must be identical");
    let _ = sculpt_one(&sb, session, "S", "object", stroke_inflate(0.08), PROP);
    let after_double = eval_object_positions(&sb, session, "S", PROP);
    for ((b, a1), a2) in before0.iter().zip(after_inflate.iter()).zip(after_double.iter()) {
        for axis in 0..3 {
            let d1 = a1[axis] - b[axis];
            let d2 = a2[axis] - b[axis];
            near(PROP, "strength linearity", d2, 2.0 * d1, 1e-4 * (1.0 + d2.abs()));
        }
    }

    let before2 = fresh_sphere(&sb, session, PROP);
    let deflate_stroke = json!({
        "op": "deflate",
        "at": [1.0, 0.0, 0.0],
        "radius": 0.5,
        "strength": 0.04,
        "falloff": "smooth",
        "topology_aware": false,
        "mirror": "none"
    });
    let _ = sculpt_one(&sb, session, "S", "object", deflate_stroke, PROP);
    let after_deflate = eval_object_positions(&sb, session, "S", PROP);
    assert_eq!(before0, before2, "{PROP}: fresh spheres must be identical");
    for ((b, a_inf), a_def) in before0.iter().zip(after_inflate.iter()).zip(after_deflate.iter()) {
        for axis in 0..3 {
            let d_inf = a_inf[axis] - b[axis];
            let d_def = a_def[axis] - b[axis];
            near(PROP, "deflate negation", d_def, -d_inf, 2e-5);
        }
    }

    let before3 = fresh_sphere(&sb, session, PROP);
    assert_eq!(before0, before3, "{PROP}: fresh spheres must be identical");
    let _ = sculpt_one(&sb, session, "S", "object", stroke_inflate(0.04), PROP);
    let after_replay = eval_object_positions(&sb, session, "S", PROP);
    assert_eq!(
        after_inflate, after_replay,
        "{PROP}: replay must be bit-identical"
    );
}

#[test]
fn t07d_s11_sculpt_mirror_symmetry_replay_order_pbt() {
    const PROP: &str = "P-BB-07D-S11-2";
    let sb = Sandbox::new("t07-s11-2").expect("sandbox");
    let session = "s";

    bb_property(
        PROP,
        6,
        gens::tuple((
            gens::usize_range(0..=2),
            gens::bool(),
            gens::u32_range(65..=90),
            gens::u32_range(3..=8),
        )),
        |_cx, (axis, grab, radius_q, strength_q)| {
            let before = fresh_cube(&sb, session, PROP);
            assert_eq!(before.len(), 8, "{PROP}: cube must have 8 vertices");
            let axis_name = ["x", "y", "z"][axis];
            let radius = f64::from(radius_q) / 100.0;
            let strength = f64::from(strength_q) / 100.0;
            let stroke = if grab {
                json!({
                    "op": "grab",
                    "at": [0.3, 0.1, -0.2],
                    "radius": radius,
                    "delta": [0.02, -0.01, 0.015],
                    "falloff": "constant",
                    "topology_aware": false,
                    "mirror": axis_name
                })
            } else {
                json!({
                    "op": "inflate",
                    "at": [0.3, 0.1, -0.2],
                    "radius": radius,
                    "strength": strength,
                    "falloff": "constant",
                    "topology_aware": false,
                    "mirror": axis_name
                })
            };
            let res = sculpt_one(&sb, session, "C", "object", stroke, PROP);
            assert_eq!(res["strokes_applied"].as_i64(), Some(1), "{PROP}: strokes_applied");
            let after = eval_object_positions(&sb, session, "C", PROP);
            assert_eq!(after.len(), 8, "{PROP}: vertex count changed");
            let mut moved = 0.0_f64;
            for (i, b) in before.iter().enumerate() {
                let mut target = *b;
                target[axis] = -target[axis];
                let Some(j) = before.iter().position(|p| dist3(*p, target) < 1e-6) else {
                    panic!("{PROP}: no mirror counterpart for vertex {i}");
                };
                let ap = after[i];
                let aq = after[j];
                assert!(
                    (ap[axis] + aq[axis]).abs() <= 1e-4,
                    "{PROP}: mirror {axis_name} axis pair {i}/{j}: {ap:?} vs {aq:?}"
                );
                for (k, (x, y)) in ap.iter().zip(aq.iter()).enumerate() {
                    if k != axis {
                        assert!(
                            (x - y).abs() <= 1e-4,
                            "{PROP}: mirror {axis_name} off-axis {k} pair {i}/{j}: {ap:?} vs {aq:?}"
                        );
                    }
                }
                let d = dist3(*b, ap);
                if d > moved {
                    moved = d;
                }
            }
            assert!(
                moved > 1e-5,
                "{PROP}: stroke mirror={axis_name} grab={grab} radius={radius} moved nothing"
            );
        },
    )
    .check();

    // Multi-stroke order: stroke 2's footprint depends on stroke 1's move.
    let g1 = json!({
        "op": "grab",
        "at": [0.5, 0.5, 0.5],
        "radius": 0.25,
        "delta": [0.4, 0.0, 0.0],
        "falloff": "constant",
        "topology_aware": false
    });
    let g2 = json!({
        "op": "grab",
        "at": [0.9, 0.5, 0.5],
        "radius": 0.25,
        "delta": [0.0, 0.1, 0.0],
        "falloff": "constant",
        "topology_aware": false
    });
    let before_ab = fresh_cube(&sb, session, PROP);
    let corner = before_ab
        .iter()
        .position(|p| dist3(*p, [0.5, 0.5, 0.5]) < 1e-6)
        .unwrap_or_else(|| panic!("{PROP}: cube corner [0.5,0.5,0.5] missing"));
    let res_ab = rpc_ok(
        &sb,
        session,
        "mesh.sculpt_strokes",
        json!({"object": "C", "strokes": [g1.clone(), g2.clone()]}),
        PROP,
    );
    assert_eq!(res_ab["strokes_applied"].as_i64(), Some(2), "{PROP}: ab strokes_applied");
    let after_ab = eval_object_positions(&sb, session, "C", PROP);

    let before_ba = fresh_cube(&sb, session, PROP);
    assert_eq!(before_ab, before_ba, "{PROP}: fresh cubes must be identical");
    let res_ba = rpc_ok(
        &sb,
        session,
        "mesh.sculpt_strokes",
        json!({"object": "C", "strokes": [g2, g1]}),
        PROP,
    );
    assert_eq!(res_ba["strokes_applied"].as_i64(), Some(2), "{PROP}: ba strokes_applied");
    let after_ba = eval_object_positions(&sb, session, "C", PROP);

    let d_ab = [
        after_ab[corner][0] - before_ab[corner][0],
        after_ab[corner][1] - before_ab[corner][1],
        after_ab[corner][2] - before_ab[corner][2],
    ];
    let d_ba = [
        after_ba[corner][0] - before_ba[corner][0],
        after_ba[corner][1] - before_ba[corner][1],
        after_ba[corner][2] - before_ba[corner][2],
    ];
    near(PROP, "order ab corner dx", d_ab[0], 0.4, 1e-4);
    near(PROP, "order ab corner dy", d_ab[1], 0.1, 1e-4);
    near(PROP, "order ab corner dz", d_ab[2], 0.0, 1e-4);
    near(PROP, "order ba corner dx", d_ba[0], 0.4, 1e-4);
    near(PROP, "order ba corner dy", d_ba[1], 0.0, 1e-4);
    near(PROP, "order ba corner dz", d_ba[2], 0.0, 1e-4);
    for (i, (b, a)) in before_ab.iter().zip(after_ab.iter()).enumerate() {
        if i != corner {
            assert_eq!(a, b, "{PROP}: order ab moved non-corner vertex {i}");
        }
    }
    for (i, (b, a)) in before_ba.iter().zip(after_ba.iter()).enumerate() {
        if i != corner {
            assert_eq!(a, b, "{PROP}: order ba moved non-corner vertex {i}");
        }
    }
    assert!(
        dist3(after_ab[corner], after_ba[corner]) > 0.05,
        "{PROP}: multi-stroke order must be non-commutative"
    );

    let before_replay = fresh_cube(&sb, session, PROP);
    assert_eq!(before_ab, before_replay, "{PROP}: fresh cubes must be identical");
    let _ = rpc_ok(
        &sb,
        session,
        "mesh.sculpt_strokes",
        json!({"object": "C", "strokes": [g1, g2]}),
        PROP,
    );
    let after_replay = eval_object_positions(&sb, session, "C", PROP);
    assert_eq!(after_ab, after_replay, "{PROP}: multi-stroke replay must be bit-identical");
}

#[test]
fn t07d_s11_sculpt_topology_mask_world_e2e() {
    const PROP: &str = "P-BB-07D-S11-3";
    let sb = Sandbox::new("t07-s11-3").expect("sandbox");
    let session = "s";

    // (1) Two disconnected sheets: topology_aware locks the other component.
    reset_scene(&sb, session, PROP);
    let _ = run_blood(&sb, session, SC_SHEETS, false, &[], PROP);
    let before_sheets = eval_object_positions(&sb, session, "Sheets", PROP);
    assert_eq!(before_sheets.len(), 6, "{PROP}: sheets vertex count");
    let aware_stroke = json!({
        "op": "inflate",
        "at": [0.002, 0.002, 0.0],
        "radius": 0.02,
        "strength": 0.01,
        "falloff": "constant",
        "topology_aware": true
    });
    let res_aware = sculpt_one(&sb, session, "Sheets", "object", aware_stroke, PROP);
    assert_eq!(res_aware["strokes_applied"].as_i64(), Some(1));
    let after_aware = eval_object_positions(&sb, session, "Sheets", PROP);
    for (b, a) in before_sheets.iter().zip(after_aware.iter()).take(3) {
        near(PROP, "sheet A z lift", a[2] - b[2], 0.01, 1e-5);
        near(PROP, "sheet A x unchanged", a[0] - b[0], 0.0, 1e-6);
        near(PROP, "sheet A y unchanged", a[1] - b[1], 0.0, 1e-6);
    }
    for (b, a) in before_sheets.iter().zip(after_aware.iter()).skip(3) {
        assert_eq!(a, b, "{PROP}: topology_aware must lock the disconnected sheet B");
    }

    reset_scene(&sb, session, PROP);
    let _ = run_blood(&sb, session, SC_SHEETS, false, &[], PROP);
    let before_global = eval_object_positions(&sb, session, "Sheets", PROP);
    let global_stroke = json!({
        "op": "inflate",
        "at": [0.002, 0.002, 0.0],
        "radius": 0.02,
        "strength": 0.01,
        "falloff": "constant",
        "topology_aware": false
    });
    let res_global = sculpt_one(&sb, session, "Sheets", "object", global_stroke, PROP);
    assert_eq!(res_global["strokes_applied"].as_i64(), Some(1));
    let after_global = eval_object_positions(&sb, session, "Sheets", PROP);
    for (b, a) in before_global.iter().zip(after_global.iter()) {
        near(PROP, "global sheets z lift", a[2] - b[2], 0.01, 1e-5);
    }

    // (2) Mask group weights scale displacement and zero-weight vertices stay locked.
    reset_scene(&sb, session, PROP);
    let _ = run_blood(&sb, session, SC_MASK, false, &[], PROP);
    let before_mask = eval_object_positions(&sb, session, "M", PROP);
    assert_eq!(before_mask.len(), 8, "{PROP}: mask cube vertex count");
    let weights = [1.0_f64, 0.5, 0.0, 1.0, 0.5, 0.0, 1.0, 0.5];
    let mask_stroke = json!({
        "op": "inflate",
        "at": [0.0, 0.0, 0.0],
        "radius": 2.0,
        "strength": 0.04,
        "falloff": "constant",
        "topology_aware": false,
        "mask_group": "M"
    });
    let res_mask = sculpt_one(&sb, session, "M", "object", mask_stroke.clone(), PROP);
    assert_eq!(res_mask["strokes_applied"].as_i64(), Some(1));
    let after_mask = eval_object_positions(&sb, session, "M", PROP);
    for (i, ((b, a), w)) in before_mask
        .iter()
        .zip(after_mask.iter())
        .zip(weights.iter())
        .enumerate()
    {
        let d = dist3(*b, *a);
        near(PROP, &format!("mask displacement {i}"), d, 0.04 * w, 2e-5);
        if *w == 0.0 {
            assert_eq!(a, b, "{PROP}: zero-mask vertex {i} must be strictly unchanged");
        }
    }

    let mut bad_stroke = mask_stroke.clone();
    bad_stroke["mask_group"] = json!("Nope");
    rpc_err_code(
        &sb,
        session,
        "mesh.sculpt_strokes",
        json!({"object": "M", "strokes": [bad_stroke]}),
        "VALIDATION_ERROR",
        PROP,
    );
    let unchanged_mask = eval_object_positions(&sb, session, "M", PROP);
    assert_eq!(after_mask, unchanged_mask, "{PROP}: missing mask group must not mutate");
    let mut bad_second = mask_stroke.clone();
    bad_second["mask_group"] = json!("Nope");
    rpc_err_code(
        &sb,
        session,
        "mesh.sculpt_strokes",
        json!({"object": "M", "strokes": [mask_stroke, bad_second]}),
        "VALIDATION_ERROR",
        PROP,
    );
    let unchanged_mask2 = eval_object_positions(&sb, session, "M", PROP);
    assert_eq!(after_mask, unchanged_mask2, "{PROP}: multi-stroke mask error must roll back");

    // (3) World-space grab on a translated/scaled cube.
    reset_scene(&sb, session, PROP);
    let _ = run_blood(&sb, session, SC_WORLD, false, &[], PROP);
    let before_world = eval_object_positions(&sb, session, "W", PROP);
    assert_eq!(before_world.len(), 8, "{PROP}: world cube vertex count");
    let world_stroke = json!({
        "op": "grab",
        "at": [2.0, 3.0, 4.0],
        "radius": 0.5,
        "delta": [0.1, 0.0, 0.0],
        "falloff": "constant",
        "topology_aware": false
    });
    let res_world = sculpt_one(&sb, session, "W", "world", world_stroke, PROP);
    assert_eq!(res_world["strokes_applied"].as_i64(), Some(1));
    assert_eq!(res_world["vertices_affected"].as_u64(), Some(1), "{PROP}: only one world corner hit");
    let after_world = eval_object_positions(&sb, session, "W", PROP);
    let corner = before_world
        .iter()
        .position(|p| dist3(*p, [0.5, 0.5, 0.5]) < 1e-6)
        .unwrap_or_else(|| panic!("{PROP}: world cube corner missing"));
    for (i, (b, a)) in before_world.iter().zip(after_world.iter()).enumerate() {
        if i == corner {
            near(PROP, "world grab local dx", a[0] - b[0], 0.05, 2e-5);
            near(PROP, "world grab local dy", a[1] - b[1], 0.0, 1e-6);
            near(PROP, "world grab local dz", a[2] - b[2], 0.0, 1e-6);
        } else {
            assert_eq!(a, b, "{PROP}: world grab moved non-hit vertex {i}");
        }
    }
    let bd = &res_world["bounds_delta"];
    let bd_max = json_vec3(&bd["max"]);
    let bd_min = json_vec3(&bd["min"]);
    near(PROP, "bounds_delta.max x", bd_max[0], 0.1, 1e-5);
    near(PROP, "bounds_delta.max y", bd_max[1], 0.0, 1e-5);
    near(PROP, "bounds_delta.max z", bd_max[2], 0.0, 1e-5);
    near(PROP, "bounds_delta.min x", bd_min[0], 0.0, 1e-5);
    near(PROP, "bounds_delta.min y", bd_min[1], 0.0, 1e-5);
    near(PROP, "bounds_delta.min z", bd_min[2], 0.0, 1e-5);
    near(PROP, "world max_displacement_mm", json_num(&res_world["max_displacement_mm"]), 100.0, 0.5);
}

#[test]
fn t07d_s11_sculpt_refusals_and_atomic_rollback_e2e() {
    const PROP: &str = "P-BB-07D-S11-4";
    let sb = Sandbox::new("t07-s11-4").expect("sandbox");
    let session = "s";

    // Shape-keyed mesh refusal.
    reset_scene(&sb, session, PROP);
    let _ = run_blood(&sb, session, SC_PLANE_KEY, false, &[], PROP);
    let before_key = eval_object_positions(&sb, session, "K", PROP);
    rpc_err_code(
        &sb,
        session,
        "mesh.sculpt_strokes",
        json!({"object": "K", "strokes": [{
            "op": "grab",
            "at": [0.0, 0.0, 0.0],
            "radius": 1.0,
            "delta": [0.1, 0.0, 0.0],
            "falloff": "constant"
        }]}),
        "INVALID_STATE",
        PROP,
    );
    assert_eq!(
        before_key,
        eval_object_positions(&sb, session, "K", PROP),
        "{PROP}: shape-keyed refusal must not mutate"
    );

    // Missing object.
    rpc_err_code(
        &sb,
        session,
        "mesh.sculpt_strokes",
        json!({"object": "Nope", "strokes": [{
            "op": "grab",
            "at": [0.0, 0.0, 0.0],
            "radius": 1.0,
            "delta": [0.1, 0.0, 0.0],
            "falloff": "constant"
        }]}),
        "NOT_FOUND",
        PROP,
    );

    // Strength schema bounds.
    reset_scene(&sb, session, PROP);
    let _ = run_blood(&sb, session, SC_CUBE, false, &[], PROP);
    let before_cube = eval_object_positions(&sb, session, "C", PROP);
    rpc_err_code(
        &sb,
        session,
        "mesh.sculpt_strokes",
        json!({"object": "C", "strokes": [{
            "op": "inflate",
            "at": [0.5, 0.5, 0.5],
            "radius": 0.6,
            "strength": -0.01,
            "falloff": "constant"
        }]}),
        "VALIDATION_ERROR",
        PROP,
    );
    rpc_err_code(
        &sb,
        session,
        "mesh.sculpt_strokes",
        json!({"object": "C", "strokes": [{
            "op": "smooth",
            "at": [0.5, 0.5, 0.5],
            "radius": 0.6,
            "strength": 1.01
        }]}),
        "VALIDATION_ERROR",
        PROP,
    );
    assert_eq!(
        before_cube,
        eval_object_positions(&sb, session, "C", PROP),
        "{PROP}: invalid strengths must not mutate"
    );

    // Singular world transform.
    reset_scene(&sb, session, PROP);
    let _ = run_blood(&sb, session, SC_FLAT, false, &[], PROP);
    let before_flat = eval_object_positions(&sb, session, "Flat", PROP);
    let singular = rpc_err_code(
        &sb,
        session,
        "mesh.sculpt_strokes",
        json!({"object": "Flat", "space": "world", "strokes": [{
            "op": "grab",
            "at": [0.0, 1.0, 0.0],
            "radius": 0.5,
            "delta": [0.1, 0.0, 0.0],
            "falloff": "constant"
        }]}),
        "VALIDATION_ERROR",
        PROP,
    );
    assert!(
        singular.summary().to_lowercase().contains("singular"),
        "{PROP}: expected singular world transform error\n{}",
        singular.summary()
    );
    assert_eq!(
        before_flat,
        eval_object_positions(&sb, session, "Flat", PROP),
        "{PROP}: singular world transform must not mutate"
    );

    // Runtime curve sampling error in stroke 2 must roll back stroke 1.
    reset_scene(&sb, session, PROP);
    let _ = run_blood(&sb, session, SC_CUBE, false, &[], PROP);
    let before_atomic = eval_object_positions(&sb, session, "C", PROP);
    let atomic_err = rpc_err_code(
        &sb,
        session,
        "mesh.sculpt_strokes",
        json!({"object": "C", "strokes": [
            {
                "op": "inflate",
                "at": [0.5, 0.5, 0.5],
                "radius": 0.6,
                "strength": 0.05,
                "falloff": "constant",
                "topology_aware": false
            },
            {
                "op": "grab",
                "curve": [[0.0, 0.0, 0.0], [100.0, 0.0, 0.0]],
                "radius": 0.001,
                "delta": [0.0, 0.0, 0.1],
                "falloff": "constant"
            }
        ]}),
        "VALIDATION_ERROR",
        PROP,
    );
    assert!(
        atomic_err.summary().contains("16384"),
        "{PROP}: expected curve sampling limit message\n{}",
        atomic_err.summary()
    );
    assert_eq!(
        before_atomic,
        eval_object_positions(&sb, session, "C", PROP),
        "{PROP}: runtime error in stroke 2 must roll back stroke 1 bit-identically"
    );
}

#[test]
fn t07d_s11_from_buffers_edges_and_replace_e2e() {
    const PROP: &str = "P-BB-07D-S11-5";
    let sb = Sandbox::new("t07-s11-5").expect("sandbox");
    let session = "s";
    reset_scene(&sb, session, PROP);

    let octa_positions = [
        1.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 1.0, 0.0,
        0.0, -1.0,
    ];
    let octa_normals = octa_positions;
    let octa_indices = [
        0, 2, 4, 0, 4, 3, 0, 3, 5, 0, 5, 2, 1, 4, 2, 1, 2, 5, 1, 5, 3, 1, 3, 4,
    ];
    let rich_params = json!({
        "name": "Rich",
        "positions": octa_positions,
        "indices": octa_indices,
        "normals": octa_normals,
        "uvs": {
            "B": [0.0,1.0, 0.25,1.0, 0.5,1.0, 0.75,1.0, 1.0,1.0, 0.125,0.5],
            "A": [0.0,0.0, 0.5,0.0, 0.5,0.5, 0.0,0.5, 1.0,0.0, 1.0,0.5]
        },
        "colors": [
            1.0,0.0,0.0, 0.0,1.0,0.0, 0.0,0.0,1.0,
            1.0,1.0,0.0, 1.0,0.0,1.0, 0.0,1.0,1.0
        ],
        "attributes": {
            "id": [1, 2, 3, 4, 5, 6],
            "vec": [1,2,3, 4,5,6, 7,8,9, 10,11,12, 13,14,15, 16,17,18],
            "face_tag": {"data": [0.0,1.0,2.0,3.0,4.0,5.0,6.0,7.0], "domain": "FACE", "type": "FLOAT"},
            "corner_tag": {"data": [0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23], "domain": "CORNER", "type": "INT"}
        }
    });
    let rich = rpc_ok(&sb, session, "mesh.from_buffers", rich_params, PROP);
    assert_eq!(rich["vertices"].as_u64(), Some(6), "{PROP}: rich vertices");
    assert_eq!(rich["triangles"].as_u64(), Some(8), "{PROP}: rich triangles");
    assert_eq!(rich["has_normals"].as_bool(), Some(true), "{PROP}: rich has_normals");
    assert_eq!(rich["up_axis"].as_str(), Some("Z"), "{PROP}: rich up_axis");
    assert_eq!(
        sorted_strings(PROP, "rich uv_layers", &rich["uv_layers"]),
        vec!["A".to_owned(), "B".to_owned()],
        "{PROP}: rich uv_layers"
    );
    assert_eq!(
        sorted_strings(PROP, "rich color_layers", &rich["color_layers"]),
        vec!["Color".to_owned()],
        "{PROP}: rich color_layers"
    );
    assert_eq!(
        sorted_strings(PROP, "rich attributes", &rich["attributes"]),
        vec![
            "corner_tag".to_owned(),
            "face_tag".to_owned(),
            "id".to_owned(),
            "vec".to_owned(),
        ],
        "{PROP}: rich attributes"
    );
    let rich_min = json_vec3(&rich["bounds_min"]);
    let rich_max = json_vec3(&rich["bounds_max"]);
    for (axis, (mn, mx)) in rich_min.iter().zip(rich_max.iter()).enumerate() {
        near(PROP, &format!("rich min axis {axis}"), *mn, -1.0, 1e-6);
        near(PROP, &format!("rich max axis {axis}"), *mx, 1.0, 1e-6);
    }
    let rich_inspect = inspect_mesh(&sb, session, "Rich", PROP);
    assert_closed_inspect(PROP, "Rich", &rich_inspect);
    assert_eq!(rich_inspect["triangles"].as_u64(), Some(8), "{PROP}: rich inspect triangles");
    assert_eq!(rich_inspect["genus"].as_i64(), Some(0), "{PROP}: rich genus");
    assert_eq!(rich_inspect["connected_components"].as_u64(), Some(1), "{PROP}: rich components");
    near(PROP, "rich signed volume", json_num(&rich_inspect["signed_volume"]), 4.0 / 3.0, 1e-4);

    let glb = export_glb_info(&sb, session, &["Rich"], "rich.glb", false, PROP);
    let attrs = glb
        .json
        .pointer("/meshes/0/primitives/0/attributes")
        .and_then(Value::as_object)
        .unwrap_or_else(|| panic!("{PROP}: GLB missing primitive attributes"));
    assert!(attrs.contains_key("NORMAL"), "{PROP}: GLB primitive missing NORMAL");
    assert!(attrs.contains_key("TEXCOORD_0"), "{PROP}: GLB primitive missing TEXCOORD_0");

    // Replace with a bare tetrahedron must drop old layers.
    let tetra_positions = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
    let tetra_indices = [0, 2, 1, 0, 1, 3, 1, 2, 3, 2, 0, 3];
    let replaced = rpc_ok(
        &sb,
        session,
        "mesh.from_buffers",
        json!({
            "name": "Rich",
            "positions": tetra_positions,
            "indices": tetra_indices,
            "replace": true
        }),
        PROP,
    );
    assert_eq!(replaced["vertices"].as_u64(), Some(4), "{PROP}: replace vertices");
    assert_eq!(replaced["triangles"].as_u64(), Some(4), "{PROP}: replace triangles");
    assert_eq!(replaced["has_normals"].as_bool(), Some(false), "{PROP}: replace has_normals");
    assert_eq!(replaced["up_axis"].as_str(), Some("Z"), "{PROP}: replace up_axis");
    assert!(sorted_strings(PROP, "replace uv_layers", &replaced["uv_layers"]).is_empty());
    assert!(sorted_strings(PROP, "replace color_layers", &replaced["color_layers"]).is_empty());
    assert!(sorted_strings(PROP, "replace attributes", &replaced["attributes"]).is_empty());
    let rep_min = json_vec3(&replaced["bounds_min"]);
    let rep_max = json_vec3(&replaced["bounds_max"]);
    for (axis, (mn, mx)) in rep_min.iter().zip(rep_max.iter()).enumerate() {
        near(PROP, &format!("replace min axis {axis}"), *mn, 0.0, 1e-5);
        near(PROP, &format!("replace max axis {axis}"), *mx, 1.0, 1e-5);
    }
    let rep_inspect = inspect_mesh(&sb, session, "Rich", PROP);
    assert_closed_inspect(PROP, "Rich replaced", &rep_inspect);
    assert_eq!(rep_inspect["triangles"].as_u64(), Some(4), "{PROP}: replace inspect triangles");
    assert_eq!(rep_inspect["genus"].as_i64(), Some(0), "{PROP}: replace genus");
    near(
        PROP,
        "replace signed volume",
        json_num(&rep_inspect["signed_volume"]),
        1.0 / 6.0,
        1e-4,
    );
    let rep_obj = inspect_object(&sb, session, "Rich", PROP);
    assert_eq!(
        rep_obj["mesh"]["has_uv"].as_bool(),
        Some(false),
        "{PROP}: replace must drop old UV data"
    );

    // Y-up input mapping: (x,y,z) -> (x,-z,y) for positions and normals.
    let yup = rpc_ok(
        &sb,
        session,
        "mesh.from_buffers",
        json!({
            "name": "Yup",
            "positions": [0.0,0.0,0.0, 1.0,0.0,0.0, 0.0,0.0,-1.0, 0.0,1.0,0.0],
            "indices": tetra_indices,
            "normals": [0.0,0.0,1.0, 0.0,0.0,1.0, 0.0,0.0,1.0, 0.0,0.0,1.0],
            "up_axis": "Y"
        }),
        PROP,
    );
    assert_eq!(yup["vertices"].as_u64(), Some(4), "{PROP}: Yup vertices");
    assert_eq!(yup["triangles"].as_u64(), Some(4), "{PROP}: Yup triangles");
    assert_eq!(yup["up_axis"].as_str(), Some("Y"), "{PROP}: Yup up_axis");
    let yup_min = json_vec3(&yup["bounds_min"]);
    let yup_max = json_vec3(&yup["bounds_max"]);
    for (axis, (mn, mx)) in yup_min.iter().zip(yup_max.iter()).enumerate() {
        near(PROP, &format!("Yup min axis {axis}"), *mn, 0.0, 1e-5);
        near(PROP, &format!("Yup max axis {axis}"), *mx, 1.0, 1e-5);
    }
    let yup_row = rpc_ok(
        &sb,
        session,
        "mesh.evaluate",
        json!({"objects": ["Yup"], "solver": "BLENDER"}),
        PROP,
    );
    let yup_positions = row_positions(&yup_row["results"][0]);
    let want_positions = [
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
    ];
    assert_eq!(yup_positions.len(), 4, "{PROP}: Yup evaluated vertex count");
    for (i, (got, want)) in yup_positions.iter().zip(want_positions.iter()).enumerate() {
        for (axis, (g, w)) in got.iter().zip(want.iter()).enumerate() {
            near(PROP, &format!("Yup pos {i} axis {axis}"), *g, *w, 1e-6);
        }
    }
    let yup_normals = row_normals(&yup_row["results"][0]);
    assert_eq!(yup_normals.len(), 4, "{PROP}: Yup evaluated normal count");
    for (i, n) in yup_normals.iter().enumerate() {
        near(PROP, &format!("Yup normal {i} x"), n[0], 0.0, 1e-5);
        near(PROP, &format!("Yup normal {i} y"), n[1], -1.0, 1e-5);
        near(PROP, &format!("Yup normal {i} z"), n[2], 0.0, 1e-5);
    }
    let yup_inspect = inspect_mesh(&sb, session, "Yup", PROP);
    assert_closed_inspect(PROP, "Yup", &yup_inspect);
    assert_eq!(yup_inspect["genus"].as_i64(), Some(0), "{PROP}: Yup genus");
    near(
        PROP,
        "Yup signed volume",
        json_num(&yup_inspect["signed_volume"]),
        1.0 / 6.0,
        1e-4,
    );
}

#[test]
fn t07d_s11_evaluate_composed_modifier_shapekey_frames_apply_e2e() {
    const PROP: &str = "P-BB-07D-S11-6";
    let sb = Sandbox::new("t07-s11-6").expect("sandbox");
    let session = "s";
    reset_scene(&sb, session, PROP);
    let _ = run_blood(&sb, session, SC_EVAL, false, &[], PROP);

    let result = rpc_ok(
        &sb,
        session,
        "mesh.evaluate",
        json!({"objects": ["E"], "frames": [1, 10], "solver": "BLENDER"}),
        PROP,
    );
    let rows = result["results"]
        .as_array()
        .unwrap_or_else(|| panic!("{PROP}: results missing"));
    assert_eq!(rows.len(), 2, "{PROP}: two frame rows expected");
    let lookup = |frame: i64| {
        rows.iter()
            .find(|row| row["frame"].as_i64() == Some(frame))
            .unwrap_or_else(|| panic!("{PROP}: frame row {frame} missing"))
    };
    let r1 = lookup(1);
    let r10 = lookup(10);
    assert_eq!(r1["solver"].as_str(), Some("BLENDER"), "{PROP}: frame 1 solver");
    assert_eq!(r10["solver"].as_str(), Some("BLENDER"), "{PROP}: frame 10 solver");
    assert_eq!(r1["object"].as_str(), Some("E"), "{PROP}: frame 1 object");
    near(PROP, "frame 1 number", json_num(&r1["frame"]), 1.0, 1e-9);
    near(PROP, "frame 10 number", json_num(&r10["frame"]), 10.0, 1e-9);
    let p1 = check_eval_row(PROP, "eval frame 1", r1, 14, 24);
    let p10 = check_eval_row(PROP, "eval frame 10", r10, 14, 24);
    for (i, (a, b)) in p1.iter().zip(p10.iter()).enumerate() {
        for (axis, c) in a.iter().enumerate() {
            let lo = -1e-4;
            let hi = if axis == 2 { 1.5 + 1e-4 } else { 1.0 + 1e-4 };
            assert!(
                *c >= lo && *c <= hi,
                "{PROP}: frame 1 vertex {i} axis {axis} = {c} outside local unit tetra range"
            );
        }
        near(PROP, &format!("shape key x shift vertex {i}"), b[0] - a[0], 0.0, 1e-4);
        near(PROP, &format!("shape key y shift vertex {i}"), b[1] - a[1], 0.0, 1e-4);
        near(PROP, &format!("shape key z shift vertex {i}"), b[2] - a[2], 0.5, 1e-4);
    }

    let insp1 = inspect_object(&sb, session, "E", PROP);
    near(PROP, "frame restored to 1", json_num(&insp1["frame"]), 1.0, 1e-9);
    assert_eq!(insp1["mesh"]["vertices"].as_u64(), Some(4), "{PROP}: E raw vertices");
    assert_eq!(insp1["mesh"]["polygons"].as_u64(), Some(4), "{PROP}: E raw polygons");
    assert_eq!(modifier_names(&insp1), vec!["Sub".to_owned()], "{PROP}: E modifiers");
    let keys1 = key_block_entries(&insp1);
    assert_eq!(keys1.len(), 2, "{PROP}: E key_blocks count");
    assert_eq!(keys1[0].0, "Basis", "{PROP}: key 0 name");
    assert_eq!(keys1[1].0, "Shift", "{PROP}: key 1 name");
    // The Basis block is the reference key and is always at weight 1.0, as in Blender.
    near(PROP, "Basis weight", keys1[0].1, 1.0, 1e-5);
    // `scene.object_inspect` reports the raw stored key-block weights, not the animated
    // frame value; the animated Shift weight (frame 1 -> 0, frame 10 -> 1) is verified by
    // the per-frame `mesh.evaluate` vertex assertions above.

    let _ = run_blood(&sb, session, SC_FRAME, false, &[arg_u("f", 10)], PROP);
    let insp10 = inspect_object(&sb, session, "E", PROP);
    near(PROP, "frame set to 10", json_num(&insp10["frame"]), 10.0, 1e-9);

    let applied = rpc_ok(
        &sb,
        session,
        "mesh.evaluate",
        json!({"objects": ["E"], "solver": "BLENDER", "apply": true}),
        PROP,
    );
    let arow = &applied["results"][0];
    assert_eq!(arow["created"].as_str(), Some("E.Evaluated"), "{PROP}: created snapshot name");
    assert_eq!(arow["object"].as_str(), Some("E"), "{PROP}: apply source object");
    near(PROP, "apply row frame", json_num(&arow["frame"]), 10.0, 1e-9);
    let pa = check_eval_row(PROP, "apply row", arow, 14, 24);
    for (i, (a, b)) in p10.iter().zip(pa.iter()).enumerate() {
        for (axis, (x, y)) in a.iter().zip(b.iter()).enumerate() {
            near(PROP, &format!("apply row vertex {i} axis {axis}"), *y, *x, 1e-5);
        }
    }

    let eval_obj = inspect_object(&sb, session, "E.Evaluated", PROP);
    assert!(modifier_names(&eval_obj).is_empty(), "{PROP}: snapshot must have no modifiers");
    let loc = json_vec3(&eval_obj["transform"]["location"]);
    near(PROP, "snapshot loc x", loc[0], 2.0, 1e-4);
    near(PROP, "snapshot loc y", loc[1], 0.0, 1e-4);
    near(PROP, "snapshot loc z", loc[2], 0.0, 1e-4);
    let eval_mesh = inspect_mesh(&sb, session, "E.Evaluated", PROP);
    assert_closed_inspect(PROP, "E.Evaluated", &eval_mesh);
    assert_eq!(eval_mesh["triangles"].as_u64(), Some(24), "{PROP}: snapshot triangles");
    assert_eq!(eval_mesh["genus"].as_i64(), Some(0), "{PROP}: snapshot genus");

    let snap_positions = eval_object_positions(&sb, session, "E.Evaluated", PROP);
    assert_eq!(snap_positions.len(), 14, "{PROP}: snapshot evaluated vertices");
    for (i, (a, b)) in p10.iter().zip(snap_positions.iter()).enumerate() {
        for (axis, (x, y)) in a.iter().zip(b.iter()).enumerate() {
            near(PROP, &format!("snapshot eval vertex {i} axis {axis}"), *y, *x, 1e-5);
        }
    }

    let orig = inspect_object(&sb, session, "E", PROP);
    assert_eq!(modifier_names(&orig), vec!["Sub".to_owned()], "{PROP}: original E keeps modifier");
    assert_eq!(orig["mesh"]["vertices"].as_u64(), Some(4), "{PROP}: original E raw vertices");
    assert_eq!(orig["mesh"]["polygons"].as_u64(), Some(4), "{PROP}: original E raw polygons");

    rpc_err_code(
        &sb,
        session,
        "mesh.evaluate",
        json!({"objects": ["E"], "frames": [1], "solver": "BLENDER", "apply": true}),
        "VALIDATION_ERROR",
        PROP,
    );
    rpc_err_code(
        &sb,
        session,
        "mesh.evaluate",
        json!({"objects": ["E", "E.Evaluated"], "solver": "BLENDER", "apply": true}),
        "VALIDATION_ERROR",
        PROP,
    );
    let orig_after = inspect_object(&sb, session, "E", PROP);
    assert_eq!(modifier_names(&orig_after), vec!["Sub".to_owned()], "{PROP}: errors leave scene intact");
}

#[test]
fn t07d_s11_apply_modifiers_shape_key_isolation() {
    const PROP: &str = "P-BB-07D-S11-7";
    let sb = Sandbox::new("t07-s11-7").expect("sandbox");
    let session = "s";
    reset_scene(&sb, session, PROP);
    let _ = run_blood(&sb, session, SC_TETRA_KEY_SETUP, false, &[], PROP);

    let pre = inspect_object(&sb, session, "K", PROP);
    assert_eq!(modifier_names(&pre), vec!["Sub".to_owned()], "{PROP}: setup modifiers");
    assert_eq!(pre["mesh"]["vertices"].as_u64(), Some(4), "{PROP}: setup raw vertices");
    assert_eq!(pre["mesh"]["polygons"].as_u64(), Some(4), "{PROP}: setup raw polygons");
    let pre_keys = key_block_entries(&pre);
    assert_eq!(pre_keys.len(), 2, "{PROP}: setup key blocks count");
    assert_eq!(pre_keys[0].0, "Basis", "{PROP}: setup Basis name");
    assert_eq!(pre_keys[1].0, "Lift", "{PROP}: setup Lift name");
    // mesh.inspect reads the evaluated mesh, so the unapplied Subsurf level 1 is included:
    // the 4 raw triangles become 12 quads -> 24 evaluated triangles (the raw mesh counts above stay 4).
    let pre_mesh = inspect_mesh(&sb, session, "K", PROP);
    assert_closed_inspect(PROP, "K before refusal", &pre_mesh);
    assert_eq!(pre_mesh["triangles"].as_u64(), Some(24), "{PROP}: evaluated tetra triangles");

    let apply_err = run_blood_err(&sb, session, SC_TETRA_KEY_APPLY, false, &[], PROP);
    assert_eq!(
        apply_err.err_code().as_deref(),
        Some("SCRIPT_ERROR"),
        "{PROP}: apply_modifiers on shape-keyed mesh must fail\n{}",
        apply_err.summary()
    );
    assert!(
        apply_err.summary().contains("mesh rewrite does not support shape keys"),
        "{PROP}: apply_modifiers must refuse shape keys cleanly\n{}",
        apply_err.summary()
    );
    let after = inspect_object(&sb, session, "K", PROP);
    assert_eq!(
        modifier_names(&after),
        vec!["Sub".to_owned()],
        "{PROP}: refusal must keep modifiers"
    );
    assert_eq!(after["mesh"]["vertices"].as_u64(), Some(4), "{PROP}: refusal raw vertices");
    assert_eq!(after["mesh"]["polygons"].as_u64(), Some(4), "{PROP}: refusal raw polygons");
    let after_keys = key_block_entries(&after);
    assert_eq!(after_keys, pre_keys, "{PROP}: refusal must keep key blocks unchanged");
    let after_mesh = inspect_mesh(&sb, session, "K", PROP);
    assert_closed_inspect(PROP, "K after refusal", &after_mesh);
    assert_eq!(after_mesh["triangles"].as_u64(), Some(24), "{PROP}: refusal evaluated triangles");

    let _ = run_blood(&sb, session, SC_SET_WEIGHT, false, &[arg_f("w", 0.0)], PROP);
    let row0 = eval_object_positions(&sb, session, "K", PROP);
    let eval0 = rpc_ok(
        &sb,
        session,
        "mesh.evaluate",
        json!({"objects": ["K"], "solver": "BLENDER"}),
        PROP,
    );
    let _ = check_eval_row(PROP, "refused apply weight 0", &eval0["results"][0], 14, 24);
    let _ = run_blood(&sb, session, SC_SET_WEIGHT, false, &[arg_f("w", 1.0)], PROP);
    let row1 = eval_object_positions(&sb, session, "K", PROP);
    assert_eq!(row0.len(), 14, "{PROP}: weight 0 vertex count");
    assert_eq!(row1.len(), 14, "{PROP}: weight 1 vertex count");
    for (i, (a, b)) in row0.iter().zip(row1.iter()).enumerate() {
        near(PROP, &format!("lift x vertex {i}"), b[0] - a[0], 0.0, 1e-3);
        near(PROP, &format!("lift y vertex {i}"), b[1] - a[1], 0.0, 1e-3);
        near(PROP, &format!("lift z vertex {i}"), b[2] - a[2], 0.5, 1e-3);
    }

    let save_path = sb.path("k_apply_sk.blend").to_string_lossy().into_owned();
    let _ = rpc_ok(
        &sb,
        session,
        "session.save",
        json!({"path": save_path, "copy": true}),
        PROP,
    );
    let _ = rpc_ok(&sb, session, "session.open", json!({"path": save_path}), PROP);
    let reopened = inspect_object(&sb, session, "K", PROP);
    assert_eq!(
        modifier_names(&reopened),
        vec!["Sub".to_owned()],
        "{PROP}: reopened modifiers keep Sub"
    );
    let reopened_keys = key_block_entries(&reopened);
    assert_eq!(reopened_keys.len(), 2, "{PROP}: reopened key blocks count");
    assert_eq!(reopened_keys[0].0, "Basis", "{PROP}: reopened Basis name");
    assert_eq!(reopened_keys[1].0, "Lift", "{PROP}: reopened Lift name");
    let reopened_mesh = inspect_mesh(&sb, session, "K", PROP);
    assert_closed_inspect(PROP, "K reopened", &reopened_mesh);
    assert_eq!(reopened_mesh["triangles"].as_u64(), Some(24), "{PROP}: reopened evaluated triangles");
    let reopened_positions = eval_object_positions(&sb, session, "K", PROP);
    assert_eq!(reopened_positions.len(), 14, "{PROP}: reopened vertex count");
    for (i, (a, b)) in row1.iter().zip(reopened_positions.iter()).enumerate() {
        for (axis, (x, y)) in a.iter().zip(b.iter()).enumerate() {
            near(PROP, &format!("reopened vertex {i} axis {axis}"), *y, *x, 1e-4);
        }
    }
}