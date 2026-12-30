//! T07-deep s08: Displace, Shrinkwrap, DataTransfer, Mask and remesh paths.

use crate::common::{
    arg_f, arg_u, assert_closed_inspect, bounds_near_inspect, inspect_mesh, inspect_object,
    json_num, json_vec3, near, near_rel, rpc_ok, run_blood, run_blood_err, run_blood_raw,
};
use ba_tear_bb::{Sandbox, bb_property, require_gpu};
use serde_json::{Value, json};
use std::f64::consts::FRAC_PI_2;
use tear_pbt::prelude::*;

const DISPLACE_PBT_SCRIPT: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let x = baku.arg_f32("x", 1.0)
    let st = baku.arg_f32("st", 0.5)
    let mid = baku.arg_f32("mid", 0.5)
    let a = s.box("DParam", x, x, x)?
    let _ = a.add_modifier("Push", baku.ModifierSpec { kind: baku.ModifierKind.Displace, param0: st })?
    let _ = a.set_modifier_param("Push", "mid_level", mid)?
    let b = s.box("DSet", x, x, x)?
    let _ = b.add_modifier("Push", baku.ModifierSpec { kind: baku.ModifierKind.Displace })?
    let _ = b.set_modifier_param("Push", "strength", st)?
    let _ = b.set_modifier_param("Push", "mid_level", mid)?
}
"#;

const DISPLACE_LOCAL_SCRIPT: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let rx = baku.arg_f32("rx", 1.5707964)
    let st = baku.arg_f32("st", 0.6)
    let c1 = s.box("C1", 1.0, 1.0, 1.0)?
    let _ = c1.add_modifier("D", baku.ModifierSpec { kind: baku.ModifierKind.Displace, param0: 0.0 })?
    let c2 = s.box("C2", 1.0, 1.0, 1.0)?
    let _ = c2.add_modifier("D", baku.ModifierSpec { kind: baku.ModifierKind.Displace, param0: st })?
    let _ = c2.set_modifier_param("D", "mid_level", 1.0)?
    let e1 = s.box("E1", 1.0, 1.0, 1.0)?
    let _ = e1.add_modifier("D", baku.ModifierSpec { kind: baku.ModifierKind.Displace, param0: 0.8 })?
    let _ = e1.set_modifier_param("D", "mid_level", 0.25)?
    let e2 = s.box("E2", 1.0, 1.0, 1.0)?
    let _ = e2.add_modifier("D", baku.ModifierSpec { kind: baku.ModifierKind.Displace, param0: -1.2 })?
    let _ = e2.set_modifier_param("D", "mid_level", 1.5)?
    let r = s.box("Rot", 1.0, 1.0, 1.0)?
    let _ = r.rot(rx, 0.0, 0.0)?
    let _ = r.add_modifier("D", baku.ModifierSpec { kind: baku.ModifierKind.Displace, param0: st })?
}
"#;

const SHRINKWRAP_SCRIPT: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let target = s.plane("TargetP", 2.0, 2.0)?
    let w = s.box("Wrap", 1.0, 1.0, 1.0)?
    let _ = w.add_modifier("WrapMod", baku.ModifierSpec { kind: baku.ModifierKind.Shrinkwrap, target: Option.Some { value: target } })?
    let m = s.plane("Moved", 1.0, 1.0)?.at(0.25, -0.25, 1.0)?
    let _ = m.add_modifier("WrapMod", baku.ModifierSpec { kind: baku.ModifierKind.Shrinkwrap, target: Option.Some { value: target } })?
    let tsphere = s.sphere("TSphere", 1.0, 32u32)?
    let ws = s.box("WrapS", 0.4, 0.4, 0.4)?.at(0.0, 0.0, 0.6)?
    let _ = ws.add_modifier("WrapMod", baku.ModifierSpec { kind: baku.ModifierKind.Shrinkwrap, target: Option.Some { value: tsphere } })?
    let tbox = s.box("TBox", 1.0, 1.0, 1.0)?
    let wb = s.box("WrapB", 1.0, 1.0, 1.0)?.at(0.0, 0.0, 2.0)?
    let _ = wb.add_modifier("WrapMod", baku.ModifierSpec { kind: baku.ModifierKind.Shrinkwrap, target: Option.Some { value: tbox } })?
    let p = s.box("OpPos", 1.0, 1.0, 1.0)?.at(0.0, 0.0, 2.0)?
    let _ = p.shrinkwrap(target, 0.25)?
    let n = s.box("OpNeg", 1.0, 1.0, 1.0)?.at(0.0, 0.0, 2.0)?
    let _ = n.shrinkwrap(target, -0.25)?
    let _ = s.box("Self", 1.0, 1.0, 1.0)?
}
"#;

const SMOOTH_SCRIPT: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let x = baku.arg_f32("x", 1.0)
    let fac = baku.arg_f32("fac", 0.25)
    let it = baku.arg_u32("it", 1u32)
    let _ = s.box("Base", x, x, x)?
    let _ = s.box("A", x, x, x)?.smooth_verts(fac, it)?
    let _ = s.box("B", x, x, x)?.smooth_verts(fac + 0.15, it)?
    let _ = s.box("C", x, x, x)?.smooth_verts(fac, it + 1u32)?
}
"#;

const DATATRANSFER_SCRIPT: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let src = s.box("Src", 1.0, 1.0, 1.0)?
    let dst = s.box("Dst", 1.0, 1.0, 1.0)?
    let _ = dst.add_modifier("DT", baku.ModifierSpec { kind: baku.ModifierKind.DataTransfer, target: Option.Some { value: src } })?
    let _ = dst.set_modifier_param("DT", "mix_factor", 0.75)?
}
"#;

const MASK_SCRIPT: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let m = s.box("MaskKeep", 1.0, 1.0, 1.0)?
    let _ = m.vertex_group("Keep", [1.0f32, 1.0f32, 1.0f32, 1.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32])?
    let _ = m.add_modifier("Mask", baku.ModifierSpec { kind: baku.ModifierKind.Mask, text: "Keep" })?
    let n = s.box("MaskInv", 1.0, 1.0, 1.0)?
    let _ = n.vertex_group("Keep", [1.0f32, 1.0f32, 1.0f32, 1.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32])?
    let _ = n.add_modifier("Mask", baku.ModifierSpec { kind: baku.ModifierKind.Mask, text: "Keep", flags: 1u32 })?
}
"#;

fn eval_objects(sb: &Sandbox, session: &str, objects: &[&str], prop: &str) -> Value {
    rpc_ok(
        sb,
        session,
        "mesh.evaluate",
        json!({ "objects": objects, "solver": "BLENDER" }),
        prop,
    )
}

fn eval_row<'a>(result: &'a Value, name: &str, prop: &str) -> &'a Value {
    result["results"]
        .as_array()
        .and_then(|rows| rows.iter().find(|r| r["object"].as_str() == Some(name)))
        .unwrap_or_else(|| panic!("{prop}: mesh.evaluate missing result for {name}: {result}"))
}

fn positions(row: &Value) -> Vec<[f64; 3]> {
    row["positions"]
        .as_array()
        .map(|ps| ps.iter().map(json_vec3).collect())
        .unwrap_or_default()
}

fn normals(row: &Value) -> Vec<[f64; 3]> {
    row["normals"]
        .as_array()
        .map(|ps| ps.iter().map(json_vec3).collect())
        .unwrap_or_default()
}

fn norm3(p: [f64; 3]) -> f64 {
    (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt()
}

fn faces_u32(row: &Value) -> Vec<Vec<u32>> {
    row["faces"]
        .as_array()
        .map(|fs| {
            fs.iter()
                .map(|f| {
                    f.as_array()
                        .map(|idxs| {
                            idxs.iter()
                                .filter_map(Value::as_u64)
                                .map(|v| v as u32)
                                .collect()
                        })
                        .unwrap_or_default()
                })
                .collect()
        })
        .unwrap_or_default()
}

fn longest_edge(positions: &[[f64; 3]], faces: &[Vec<u32>]) -> f64 {
    let mut longest = 0.0_f64;
    for face in faces {
        if face.len() < 2 {
            continue;
        }
        for (i, &a) in face.iter().enumerate() {
            let b = face[(i + 1) % face.len()];
            if let (Some(pa), Some(pb)) = (positions.get(a as usize), positions.get(b as usize)) {
                let dx = pa[0] - pb[0];
                let dy = pa[1] - pb[1];
                let dz = pa[2] - pb[2];
                longest = longest.max((dx * dx + dy * dy + dz * dz).sqrt());
            }
        }
    }
    longest
}

fn max_radius(positions: &[[f64; 3]]) -> f64 {
    positions.iter().map(|p| norm3(*p)).fold(0.0, f64::max)
}

fn modifier_names(sb: &Sandbox, session: &str, name: &str, prop: &str) -> Vec<String> {
    let info = inspect_object(sb, session, name, prop);
    info["modifiers"]
        .as_array()
        .map(|rows| {
            rows.iter()
                .filter_map(|m| m["name"].as_str().map(str::to_owned))
                .collect()
        })
        .unwrap_or_default()
}

fn assert_unit_normals(prop: &str, what: &str, row: &Value) {
    let ns = normals(row);
    assert!(!ns.is_empty(), "{prop}: {what}: normals missing");
    for (i, n) in ns.iter().enumerate() {
        near(
            prop,
            &format!("{what}.normal[{i}] length"),
            norm3(*n),
            1.0,
            1e-3,
        );
    }
}

fn assert_unit_box(prop: &str, what: &str, mesh: &Value) {
    assert_eq!(
        mesh["vertices"].as_u64(),
        Some(8),
        "{prop}: {what}: vertices {mesh}"
    );
    assert_eq!(
        mesh["triangles"].as_u64(),
        Some(12),
        "{prop}: {what}: triangles {mesh}"
    );
    assert_eq!(
        mesh["watertight"].as_bool(),
        Some(true),
        "{prop}: {what}: watertight {mesh}"
    );
    near(
        prop,
        &format!("{what} volume"),
        json_num(&mesh["signed_volume"]),
        1.0,
        1e-6,
    );
    bounds_near_inspect(
        prop,
        what,
        mesh,
        [-0.5, -0.5, -0.5],
        [0.5, 0.5, 0.5],
        1e-4,
    );
}

fn smooth_expected(
    base: &[[f64; 3]],
    faces: &[Vec<u32>],
    factor: f64,
    iterations: usize,
) -> Vec<[f64; 3]> {
    let mut edges = Vec::new();
    for face in faces {
        for (i, &a) in face.iter().enumerate() {
            let b = face[(i + 1) % face.len()];
            let edge = (a.min(b) as usize, a.max(b) as usize);
            if !edges.contains(&edge) {
                edges.push(edge);
            }
        }
    }
    let mut positions = base.to_vec();
    for _ in 0..iterations {
        let old = positions.clone();
        for (i, out) in positions.iter_mut().enumerate() {
            let mut sum = [0.0_f64; 3];
            let mut degree = 0usize;
            for &(a, b) in &edges {
                if a == i || b == i {
                    let j = if a == i { b } else { a };
                    let p = old[j];
                    sum[0] += p[0];
                    sum[1] += p[1];
                    sum[2] += p[2];
                    degree += 1;
                }
            }
            if degree > 0 {
                let d = degree as f64;
                let o = old[i];
                out[0] = o[0] + (sum[0] / d - o[0]) * factor;
                out[1] = o[1] + (sum[1] / d - o[1]) * factor;
                out[2] = o[2] + (sum[2] / d - o[2]) * factor;
            } else {
                *out = old[i];
            }
        }
    }
    positions
}

fn tri_mesh_volume(positions: &[[f64; 3]], faces: &[Vec<u32>]) -> f64 {
    let mut sum = 0.0_f64;
    for face in faces {
        let Some((&first, rest)) = face.split_first() else {
            continue;
        };
        if rest.len() < 2 {
            continue;
        }
        let a = positions[first as usize];
        for pair in rest.windows(2) {
            let b = positions[pair[0] as usize];
            let c = positions[pair[1] as usize];
            sum += a[0] * (b[1] * c[2] - b[2] * c[1])
                - a[1] * (b[0] * c[2] - b[2] * c[0])
                + a[2] * (b[0] * c[1] - b[1] * c[0]);
        }
    }
    sum / 6.0
}

fn sort_positions(ps: &mut [[f64; 3]]) {
    ps.sort_by(|a, b| {
        a[0].total_cmp(&b[0])
            .then_with(|| a[1].total_cmp(&b[1]))
            .then_with(|| a[2].total_cmp(&b[2]))
    });
}

#[test]
fn t07d_s08_displace_strength_midlevel_invariant() {
    let prop = "P-BB-07D-S08-1";
    let sb = Sandbox::new("t07-s08-1").expect("sandbox");
    bb_property(
        prop,
        6,
        gens::tuple((
            gens::f32_range(0.6..=2.0),
            gens::f32_range(-2.0..=2.0),
            gens::f32_range(-0.5..=1.5),
        )),
        |_cx, (x, st, mid)| {
            let x64 = f64::from(x);
            let st64 = f64::from(st);
            let mid64 = f64::from(mid);
            let shift = (1.0 - mid64) * st64;
            let args = [arg_f("x", x64), arg_f("st", st64), arg_f("mid", mid64)];
            run_blood(&sb, "s", DISPLACE_PBT_SCRIPT, true, &args, prop);
            let eval = eval_objects(&sb, "s", &["DParam", "DSet"], prop);
            let a = eval_row(&eval, "DParam", prop);
            let b = eval_row(&eval, "DSet", prop);
            for row in [a, b] {
                assert_eq!(row["frame"].as_i64(), Some(1), "{prop}: frame");
                assert_eq!(row["solver"].as_str(), Some("BLENDER"), "{prop}: solver");
            }
            let pa = positions(a);
            let pb = positions(b);
            assert_eq!(pa.len(), 8, "{prop}: DParam vertices");
            assert_eq!(pb.len(), 8, "{prop}: DSet vertices");
            assert_eq!(
                a["faces"].as_array().map(Vec::len),
                Some(12),
                "{prop}: DParam faces"
            );
            assert_eq!(
                b["faces"].as_array().map(Vec::len),
                Some(12),
                "{prop}: DSet faces"
            );
            assert_eq!(a["faces"], b["faces"], "{prop}: param0 vs setter faces");
            for (i, (va, vb)) in pa.iter().zip(pb.iter()).enumerate() {
                near(prop, &format!("DParam/DSet v{i} x"), va[0], vb[0], 1e-5);
                near(prop, &format!("DParam/DSet v{i} y"), va[1], vb[1], 1e-5);
                near(prop, &format!("DParam/DSet v{i} z"), va[2], vb[2], 1e-5);
            }
            let half = x64 / 2.0;
            let z_lo = -half + shift;
            let z_hi = half + shift;
            let mut z_min = f64::INFINITY;
            let mut z_max = f64::NEG_INFINITY;
            for (i, p) in pa.iter().enumerate() {
                near(prop, &format!("displace v{i} |x|"), p[0].abs(), half, 1e-4);
                near(prop, &format!("displace v{i} |y|"), p[1].abs(), half, 1e-4);
                assert!(
                    (p[2] - z_lo).abs() <= 2e-4 || (p[2] - z_hi).abs() <= 2e-4,
                    "{prop}: displace v{i} z={} not in {{{z_lo}, {z_hi}}}",
                    p[2]
                );
                z_min = z_min.min(p[2]);
                z_max = z_max.max(p[2]);
            }
            near(prop, "displace z min", z_min, z_lo, 2e-4);
            near(prop, "displace z max", z_max, z_hi, 2e-4);
            let na = normals(a);
            let nb = normals(b);
            assert_eq!(na.len(), 8, "{prop}: DParam normals count");
            assert_eq!(nb.len(), 8, "{prop}: DSet normals count");
            for (i, (va, vb)) in na.iter().zip(nb.iter()).enumerate() {
                near(prop, &format!("normals v{i} x"), va[0], vb[0], 1e-5);
                near(prop, &format!("normals v{i} y"), va[1], vb[1], 1e-5);
                near(prop, &format!("normals v{i} z"), va[2], vb[2], 1e-5);
            }
            assert_unit_normals(prop, "DParam", a);
            let mesh = inspect_mesh(&sb, "s", "DParam", prop);
            assert_eq!(
                mesh["watertight"].as_bool(),
                Some(true),
                "{prop}: watertight {mesh}"
            );
            assert_eq!(
                mesh["boundary_edges"].as_u64(),
                Some(0),
                "{prop}: boundary edges"
            );
            assert_eq!(
                mesh["non_manifold_edges"].as_u64(),
                Some(0),
                "{prop}: non-manifold edges"
            );
            assert_eq!(mesh["genus"].as_u64(), Some(0), "{prop}: genus");
            near_rel(
                prop,
                "displaced volume",
                json_num(&mesh["signed_volume"]),
                x64 * x64 * x64,
                1e-4,
                1e-4,
            );
            bounds_near_inspect(
                prop,
                "displaced bbox",
                &mesh,
                [-half, -half, z_lo],
                [half, half, z_hi],
                2e-4,
            );
        },
    )
    .check();
}

#[test]
fn t07d_s08_displace_local_space_rotation_and_cancellation() {
    let prop = "P-BB-07D-S08-2";
    let sb = Sandbox::new("t07-s08-2").expect("sandbox");
    let args = [arg_f("rx", FRAC_PI_2), arg_f("st", 0.6)];
    run_blood(&sb, "s", DISPLACE_LOCAL_SCRIPT, true, &args, prop);
    let eval = eval_objects(&sb, "s", &["C1", "C2", "E1", "E2", "Rot"], prop);

    let c1 = positions(eval_row(&eval, "C1", prop));
    let c2 = positions(eval_row(&eval, "C2", prop));
    assert_eq!(c1.len(), 8, "{prop}: C1 vertices");
    assert_eq!(c2.len(), 8, "{prop}: C2 vertices");
    for (i, (a, b)) in c1.iter().zip(c2.iter()).enumerate() {
        near(prop, &format!("cancel C1/C2 v{i} x"), a[0], b[0], 1e-5);
        near(prop, &format!("cancel C1/C2 v{i} y"), a[1], b[1], 1e-5);
        near(prop, &format!("cancel C1/C2 v{i} z"), a[2], b[2], 1e-5);
        near(prop, &format!("cancel C1 v{i} |x|"), a[0].abs(), 0.5, 1e-4);
        near(prop, &format!("cancel C1 v{i} |y|"), a[1].abs(), 0.5, 1e-4);
        assert!(
            (a[2].abs() - 0.5).abs() <= 2e-4,
            "{prop}: cancelled displace C1 v{i} z={} not ±0.5",
            a[2]
        );
    }

    let e1 = positions(eval_row(&eval, "E1", prop));
    let e2 = positions(eval_row(&eval, "E2", prop));
    assert_eq!(e1.len(), 8, "{prop}: E1 vertices");
    assert_eq!(e2.len(), 8, "{prop}: E2 vertices");
    for (i, (a, b)) in e1.iter().zip(e2.iter()).enumerate() {
        near(prop, &format!("equal-shift E1/E2 v{i} x"), a[0], b[0], 1e-5);
        near(prop, &format!("equal-shift E1/E2 v{i} y"), a[1], b[1], 1e-5);
        near(prop, &format!("equal-shift E1/E2 v{i} z"), a[2], b[2], 1e-5);
        near(prop, &format!("equal-shift E1 v{i} |x|"), a[0].abs(), 0.5, 1e-4);
        near(prop, &format!("equal-shift E1 v{i} |y|"), a[1].abs(), 0.5, 1e-4);
        assert!(
            (a[2] - 0.1).abs() <= 2e-4 || (a[2] - 1.1).abs() <= 2e-4,
            "{prop}: E1 v{i} z={} not in {{0.1, 1.1}}",
            a[2]
        );
    }

    let rot = positions(eval_row(&eval, "Rot", prop));
    assert_eq!(rot.len(), 8, "{prop}: Rot vertices");
    let mut rz_min = f64::INFINITY;
    let mut rz_max = f64::NEG_INFINITY;
    for (i, p) in rot.iter().enumerate() {
        near(prop, &format!("Rot local v{i} |x|"), p[0].abs(), 0.5, 1e-4);
        near(prop, &format!("Rot local v{i} |y|"), p[1].abs(), 0.5, 1e-4);
        rz_min = rz_min.min(p[2]);
        rz_max = rz_max.max(p[2]);
    }
    near(prop, "Rot local z min", rz_min, -0.2, 2e-4);
    near(prop, "Rot local z max", rz_max, 0.8, 2e-4);

    let mesh = inspect_mesh(&sb, "s", "Rot", prop);
    let bmin = json_vec3(&mesh["bbox"]["min"]);
    let bmax = json_vec3(&mesh["bbox"]["max"]);
    near(prop, "Rot world x min", bmin[0], -0.5, 1e-3);
    near(prop, "Rot world x max", bmax[0], 0.5, 1e-3);
    near(prop, "Rot world z min", bmin[2], -0.5, 1e-3);
    near(prop, "Rot world z max", bmax[2], 0.5, 1e-3);
    near(prop, "Rot world y width", bmax[1] - bmin[1], 1.0, 1e-3);
    let y_center = 0.5 * (bmin[1] + bmax[1]);
    assert!(
        (y_center.abs() - 0.3).abs() <= 1e-3,
        "{prop}: Rot world y center {y_center} should carry local Z shift 0.3"
    );
    near_rel(
        prop,
        "Rot volume",
        json_num(&mesh["signed_volume"]),
        1.0,
        1e-4,
        1e-5,
    );
}

#[test]
fn t07d_s08_shrinkwrap_nearest_surface_transform_and_offset() {
    let prop = "P-BB-07D-S08-3";
    let sb = Sandbox::new("t07-s08-3").expect("sandbox");
    run_blood(&sb, "s", SHRINKWRAP_SCRIPT, true, &[], prop);
    let eval = eval_objects(
        &sb,
        "s",
        &[
            "TargetP", "Wrap", "Moved", "WrapS", "WrapB", "OpPos", "OpNeg",
        ],
        prop,
    );

    let target_row = eval_row(&eval, "TargetP", prop);
    let target = positions(target_row);
    assert_eq!(target.len(), 4, "{prop}: TargetP vertices");
    assert_eq!(
        target_row["faces"].as_array().map(Vec::len),
        Some(1),
        "{prop}: TargetP faces"
    );
    for (i, p) in target.iter().enumerate() {
        near(prop, &format!("TargetP v{i} |x|"), p[0].abs(), 1.0, 1e-4);
        near(prop, &format!("TargetP v{i} |y|"), p[1].abs(), 1.0, 1e-4);
        near(prop, &format!("TargetP v{i} z"), p[2], 0.0, 1e-4);
    }
    let target_mesh = inspect_mesh(&sb, "s", "TargetP", prop);
    assert_eq!(target_mesh["vertices"].as_u64(), Some(4), "{prop}: TargetP inspect");
    assert_eq!(target_mesh["triangles"].as_u64(), Some(2), "{prop}: TargetP tris");
    bounds_near_inspect(
        prop,
        "TargetP",
        &target_mesh,
        [-1.0, -1.0, 0.0],
        [1.0, 1.0, 0.0],
        1e-4,
    );

    let wrap_row = eval_row(&eval, "Wrap", prop);
    let wrap = positions(wrap_row);
    assert_eq!(wrap.len(), 8, "{prop}: Wrap vertices");
    assert_eq!(
        wrap_row["faces"].as_array().map(Vec::len),
        Some(12),
        "{prop}: Wrap faces"
    );
    for (i, p) in wrap.iter().enumerate() {
        near(prop, &format!("Wrap v{i} |x|"), p[0].abs(), 0.5, 1e-4);
        near(prop, &format!("Wrap v{i} |y|"), p[1].abs(), 0.5, 1e-4);
        near(prop, &format!("Wrap v{i} z"), p[2], 0.0, 1e-4);
    }

    let moved_row = eval_row(&eval, "Moved", prop);
    let moved = positions(moved_row);
    assert_eq!(moved.len(), 4, "{prop}: Moved vertices");
    assert_eq!(
        moved_row["faces"].as_array().map(Vec::len),
        Some(1),
        "{prop}: Moved faces"
    );
    for (i, p) in moved.iter().enumerate() {
        near(prop, &format!("Moved v{i} |x|"), p[0].abs(), 0.5, 1e-4);
        near(prop, &format!("Moved v{i} |y|"), p[1].abs(), 0.5, 1e-4);
        near(prop, &format!("Moved v{i} z"), p[2], -1.0, 1e-4);
    }

    let wrap_s = positions(eval_row(&eval, "WrapS", prop));
    assert_eq!(wrap_s.len(), 8, "{prop}: WrapS vertices");
    for (i, p) in wrap_s.iter().enumerate() {
        let world = [p[0], p[1], p[2] + 0.6];
        let r = norm3(world);
        assert!(
            (0.98..=1.001).contains(&r),
            "{prop}: sphere shrinkwrap v{i} radius {r} not on unit sphere"
        );
        assert!(
            world[2] > 0.2,
            "{prop}: sphere shrinkwrap v{i} lost upper-hemisphere z: {world:?}"
        );
    }

    let wrap_b_row = eval_row(&eval, "WrapB", prop);
    let wrap_b = positions(wrap_b_row);
    assert_eq!(wrap_b.len(), 8, "{prop}: WrapB vertices");
    assert_eq!(
        wrap_b_row["faces"].as_array().map(Vec::len),
        Some(12),
        "{prop}: WrapB faces"
    );
    for (i, p) in wrap_b.iter().enumerate() {
        near(prop, &format!("WrapB v{i} |x|"), p[0].abs(), 0.5, 1e-4);
        near(prop, &format!("WrapB v{i} |y|"), p[1].abs(), 0.5, 1e-4);
        near(prop, &format!("WrapB v{i} z"), p[2], -1.5, 1e-4);
    }

    assert_eq!(
        modifier_names(&sb, "s", "Wrap", prop),
        vec!["WrapMod".to_owned()],
        "{prop}: Wrap modifier stack"
    );
    assert_eq!(
        modifier_names(&sb, "s", "Moved", prop),
        vec!["WrapMod".to_owned()],
        "{prop}: Moved modifier stack"
    );
    assert!(
        modifier_names(&sb, "s", "TargetP", prop).is_empty(),
        "{prop}: TargetP must have no modifiers"
    );

    let op_pos = inspect_mesh(&sb, "s", "OpPos", prop);
    assert_eq!(op_pos["vertices"].as_u64(), Some(8), "{prop}: OpPos vertices");
    assert_eq!(op_pos["triangles"].as_u64(), Some(12), "{prop}: OpPos tris");
    bounds_near_inspect(
        prop,
        "OpPos",
        &op_pos,
        [-0.5, -0.5, 0.25],
        [0.5, 0.5, 0.25],
        1e-4,
    );
    let op_neg = inspect_mesh(&sb, "s", "OpNeg", prop);
    assert_eq!(op_neg["vertices"].as_u64(), Some(8), "{prop}: OpNeg vertices");
    assert_eq!(op_neg["triangles"].as_u64(), Some(12), "{prop}: OpNeg tris");
    bounds_near_inspect(
        prop,
        "OpNeg",
        &op_neg,
        [-0.5, -0.5, -0.25],
        [0.5, 0.5, -0.25],
        1e-4,
    );

    let self_before = inspect_mesh(&sb, "s", "Self", prop);
    assert_unit_box(prop, "Self before", &self_before);
    let err = run_blood_err(
        &sb,
        "s",
        r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let a = s.object("Self")?
    let _ = a.shrinkwrap(a, 0.0)?
}
"#,
        false,
        &[],
        prop,
    );
    assert!(!err.success(), "{prop}: self-target shrinkwrap must fail");
    let self_after = inspect_mesh(&sb, "s", "Self", prop);
    assert_unit_box(prop, "Self after refusal", &self_after);
}

#[test]
fn t07d_s08_smooth_verts_contraction_invariant() {
    let prop = "P-BB-07D-S08-4";
    let sb = Sandbox::new("t07-s08-4").expect("sandbox");
    bb_property(
        prop,
        6,
        gens::tuple((
            gens::f32_range(0.6..=2.0),
            gens::f32_range(0.15..=0.4),
            gens::u32_range(1..=3),
        )),
        |_cx, (x, fac, it)| {
            let x64 = f64::from(x);
            let args = [arg_f("x", x64), arg_f("fac", f64::from(fac)), arg_u("it", it)];
            run_blood(&sb, "s", SMOOTH_SCRIPT, true, &args, prop);
            let eval = eval_objects(&sb, "s", &["Base", "A", "B", "C"], prop);
            let base_row = eval_row(&eval, "Base", prop);
            let base_ps = positions(base_row);
            let base_faces = faces_u32(base_row);
            assert_eq!(base_ps.len(), 8, "{prop}: Base vertices");
            assert_eq!(base_faces.len(), 12, "{prop}: Base faces");
            let fac64 = f64::from(fac);
            let expected = [
                (
                    "A",
                    smooth_expected(&base_ps, &base_faces, fac64, it as usize),
                ),
                (
                    "B",
                    smooth_expected(&base_ps, &base_faces, fac64 + 0.15, it as usize),
                ),
                (
                    "C",
                    smooth_expected(&base_ps, &base_faces, fac64, it as usize + 1),
                ),
            ];
            let mut vols = Vec::with_capacity(3);
            for (name, want_ps) in &expected {
                let name = *name;
                let row = eval_row(&eval, name, prop);
                assert_eq!(row["solver"].as_str(), Some("BLENDER"), "{prop}: {name} solver");
                let ps = positions(row);
                assert_eq!(ps.len(), 8, "{prop}: {name} vertices");
                assert_eq!(
                    row["faces"].as_array().map(Vec::len),
                    Some(12),
                    "{prop}: {name} faces"
                );
                let abs_mean = ps
                    .iter()
                    .map(|p| p[0].abs() + p[1].abs() + p[2].abs())
                    .sum::<f64>()
                    / (3.0 * ps.len() as f64);
                assert!(
                    abs_mean > 0.0 && abs_mean < x64 / 2.0 - 1e-4,
                    "{prop}: {name} smoothed half-extent {abs_mean} should shrink from {}",
                    x64 / 2.0
                );
                for (i, (p, want)) in ps.iter().zip(want_ps.iter()).enumerate() {
                    near(prop, &format!("{name} v{i} x"), p[0], want[0], 1e-4);
                    near(prop, &format!("{name} v{i} y"), p[1], want[1], 1e-4);
                    near(prop, &format!("{name} v{i} z"), p[2], want[2], 1e-4);
                }
                let mut cx = 0.0;
                let mut cy = 0.0;
                let mut cz = 0.0;
                for p in &ps {
                    cx += p[0];
                    cy += p[1];
                    cz += p[2];
                }
                let want_c = [
                    want_ps.iter().map(|p| p[0]).sum::<f64>() / 8.0,
                    want_ps.iter().map(|p| p[1]).sum::<f64>() / 8.0,
                    want_ps.iter().map(|p| p[2]).sum::<f64>() / 8.0,
                ];
                near(prop, &format!("{name} centroid x"), cx / 8.0, want_c[0], 1e-4);
                near(prop, &format!("{name} centroid y"), cy / 8.0, want_c[1], 1e-4);
                near(prop, &format!("{name} centroid z"), cz / 8.0, want_c[2], 1e-4);
                let faces = faces_u32(row);
                let mesh = inspect_mesh(&sb, "s", name, prop);
                assert_closed_inspect(prop, name, &mesh);
                assert_eq!(mesh["vertices"].as_u64(), Some(8), "{prop}: {name} inspect verts");
                assert_eq!(mesh["triangles"].as_u64(), Some(12), "{prop}: {name} inspect tris");
                let vol = json_num(&mesh["signed_volume"]);
                near_rel(
                    prop,
                    &format!("{name} volume vs positions"),
                    vol,
                    tri_mesh_volume(&ps, &faces),
                    2e-3,
                    1e-5,
                );
                assert!(
                    vol < x64 * x64 * x64,
                    "{prop}: {name} volume {vol} did not contract below {}",
                    x64 * x64 * x64
                );
                vols.push(vol);
            }
            assert!(
                vols[1] < vols[0],
                "{prop}: larger factor volume {} not below {}",
                vols[1],
                vols[0]
            );
            assert!(
                vols[2] < vols[0],
                "{prop}: extra iteration volume {} not below {}",
                vols[2],
                vols[0]
            );
        },
    )
    .check();
}

#[test]
fn t07d_s08_datatransfer_authoring_identity() {
    let prop = "P-BB-07D-S08-5";
    let sb = Sandbox::new("t07-s08-5").expect("sandbox");
    run_blood(&sb, "s", DATATRANSFER_SCRIPT, true, &[], prop);
    assert_eq!(
        modifier_names(&sb, "s", "Dst", prop),
        vec!["DT".to_owned()],
        "{prop}: Dst modifier stack"
    );
    assert!(
        modifier_names(&sb, "s", "Src", prop).is_empty(),
        "{prop}: Src must have no modifiers"
    );
    let eval = eval_objects(&sb, "s", &["Src", "Dst"], prop);
    let src_row = eval_row(&eval, "Src", prop);
    let dst_row = eval_row(&eval, "Dst", prop);
    for row in [src_row, dst_row] {
        assert_eq!(row["solver"].as_str(), Some("BLENDER"), "{prop}: solver");
        assert_eq!(row["frame"].as_i64(), Some(1), "{prop}: frame");
    }
    let src = positions(src_row);
    let dst = positions(dst_row);
    assert_eq!(src.len(), 8, "{prop}: Src vertices");
    assert_eq!(dst.len(), 8, "{prop}: Dst vertices");
    assert_eq!(
        dst_row["faces"].as_array().map(Vec::len),
        Some(12),
        "{prop}: Dst faces"
    );
    for (i, (a, b)) in src.iter().zip(dst.iter()).enumerate() {
        near(prop, &format!("DataTransfer no-op v{i} x"), a[0], b[0], 1e-5);
        near(prop, &format!("DataTransfer no-op v{i} y"), a[1], b[1], 1e-5);
        near(prop, &format!("DataTransfer no-op v{i} z"), a[2], b[2], 1e-5);
        near(prop, &format!("Dst v{i} |x|"), b[0].abs(), 0.5, 1e-4);
        near(prop, &format!("Dst v{i} |y|"), b[1].abs(), 0.5, 1e-4);
        near(prop, &format!("Dst v{i} |z|"), b[2].abs(), 0.5, 1e-4);
    }
    assert_unit_normals(prop, "Dst", dst_row);
    let mesh = inspect_mesh(&sb, "s", "Dst", prop);
    assert_unit_box(prop, "Dst identity", &mesh);

    let missing = run_blood_err(
        &sb,
        "s",
        r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let d = s.box("NoTgt", 1.0, 1.0, 1.0)?
    let _ = d.add_modifier("DT", baku.ModifierSpec { kind: baku.ModifierKind.DataTransfer })?
}
"#,
        false,
        &[],
        prop,
    );
    assert!(!missing.success(), "{prop}: missing DataTransfer target must fail");

    let self_target = run_blood_err(
        &sb,
        "s",
        r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let d = s.box("SelfD", 1.0, 1.0, 1.0)?
    let _ = d.add_modifier("DT", baku.ModifierSpec { kind: baku.ModifierKind.DataTransfer, target: Option.Some { value: d } })?
}
"#,
        false,
        &[],
        prop,
    );
    assert!(!self_target.success(), "{prop}: self-target DataTransfer must fail");
}

#[test]
#[ignore = "known-bug: crates/ba-ffi/src/engine/mesh_ops.rs:2006 — MASK modifier writes property 'vertex_group' but MaskModifierData SDNA field is 'vgroup' (and properties.rs only aliases defgrp_name), so Obj.add_modifier fails"]
fn t07d_s08_mask_modifier_vertex_group() {
    let prop = "P-BB-07D-S08-6";
    let sb = Sandbox::new("t07-s08-6").expect("sandbox");
    run_blood(&sb, "s", MASK_SCRIPT, true, &[], prop);
    assert_eq!(
        modifier_names(&sb, "s", "MaskKeep", prop),
        vec!["Mask".to_owned()],
        "{prop}: MaskKeep modifier stack"
    );
    assert_eq!(
        modifier_names(&sb, "s", "MaskInv", prop),
        vec!["Mask".to_owned()],
        "{prop}: MaskInv modifier stack"
    );
    let eval = eval_objects(&sb, "s", &["MaskKeep", "MaskInv"], prop);
    let keep_row = eval_row(&eval, "MaskKeep", prop);
    let inv_row = eval_row(&eval, "MaskInv", prop);
    for row in [keep_row, inv_row] {
        assert_eq!(row["solver"].as_str(), Some("BLENDER"), "{prop}: solver");
    }
    let keep = positions(keep_row);
    let inv = positions(inv_row);
    assert_eq!(keep.len(), 4, "{prop}: MaskKeep kept vertices");
    assert_eq!(inv.len(), 4, "{prop}: MaskInv kept vertices");
    let keep_faces = keep_row["faces"].as_array().map(Vec::len).unwrap_or(99);
    assert!(keep_faces <= 12, "{prop}: MaskKeep faces {keep_faces}");
    let keep_mesh = inspect_mesh(&sb, "s", "MaskKeep", prop);
    let inv_mesh = inspect_mesh(&sb, "s", "MaskInv", prop);
    assert_eq!(keep_mesh["vertices"].as_u64(), Some(4), "{prop}: MaskKeep inspect vertices");
    assert_eq!(inv_mesh["vertices"].as_u64(), Some(4), "{prop}: MaskInv inspect vertices");

    let mut all = keep;
    all.extend(inv);
    sort_positions(&mut all);
    let mut want = Vec::with_capacity(8);
    for &x in &[-0.5_f64, 0.5] {
        for &y in &[-0.5_f64, 0.5] {
            for &z in &[-0.5_f64, 0.5] {
                want.push([x, y, z]);
            }
        }
    }
    sort_positions(&mut want);
    assert_eq!(all.len(), 8, "{prop}: mask union size");
    for (i, (got, exp)) in all.iter().zip(want.iter()).enumerate() {
        near(prop, &format!("mask union[{i}] x"), got[0], exp[0], 1e-4);
        near(prop, &format!("mask union[{i}] y"), got[1], exp[1], 1e-4);
        near(prop, &format!("mask union[{i}] z"), got[2], exp[2], 1e-4);
    }
}

#[test]
fn t07d_s08_obj_remesh_gpu_refusal_atomic() {
    let prop = "P-BB-07D-S08-7";
    let sb = Sandbox::new("t07-s08-7").expect("sandbox");
    run_blood(
        &sb,
        "s",
        r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let _ = s.box("R", 1.0, 1.0, 1.0)?
    let _ = s.box("R2", 1.0, 1.0, 1.0)?
    let _ = s.box("CliBox", 1.0, 1.0, 1.0)?
}
"#,
        true,
        &[],
        prop,
    );
    let before_r = inspect_mesh(&sb, "s", "R", prop);
    assert_unit_box(prop, "R before", &before_r);
    let before_r2 = inspect_mesh(&sb, "s", "R2", prop);
    assert_unit_box(prop, "R2 before", &before_r2);

    let out = run_blood_raw(
        &sb,
        "s",
        r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let r = s.object("R")?
    let _ = r.remesh(0.2)?
    let r2 = s.object("R2")?
    let _ = r2.remesh(0.2)?
}
"#,
        false,
        &[],
        &[],
    );
    if out.success() {
        let after_r = inspect_mesh(&sb, "s", "R", prop);
        let after_r2 = inspect_mesh(&sb, "s", "R2", prop);
        for (name, mesh) in [("R", &after_r), ("R2", &after_r2)] {
            assert_closed_inspect(prop, name, mesh);
            assert!(
                mesh["triangles"].as_u64().unwrap_or(0) > 0,
                "{prop}: {name} remeshed triangles"
            );
            near_rel(
                prop,
                &format!("{name} remeshed volume"),
                json_num(&mesh["signed_volume"]),
                1.0,
                0.25,
                1e-5,
            );
            bounds_near_inspect(
                prop,
                &format!("{name} remeshed bbox"),
                mesh,
                [-0.5, -0.5, -0.5],
                [0.5, 0.5, 0.5],
                0.25,
            );
        }
        let eval = eval_objects(&sb, "s", &["R", "R2"], prop);
        let row_r = eval_row(&eval, "R", prop);
        let row_r2 = eval_row(&eval, "R2", prop);
        let pr = positions(row_r);
        let pr2 = positions(row_r2);
        assert!(!pr.is_empty(), "{prop}: R remesh has no vertices");
        assert_eq!(pr.len(), pr2.len(), "{prop}: R/R2 deterministic vertex count");
        for (i, (a, b)) in pr.iter().zip(pr2.iter()).enumerate() {
            near(prop, &format!("remesh det v{i} x"), a[0], b[0], 1e-6);
            near(prop, &format!("remesh det v{i} y"), a[1], b[1], 1e-6);
            near(prop, &format!("remesh det v{i} z"), a[2], b[2], 1e-6);
        }
        assert_eq!(row_r["faces"], row_r2["faces"], "{prop}: R/R2 deterministic faces");
    } else {
        out.assert_err(prop);
        out.assert_no_panic(prop);
        out.assert_no_legacy_error_codes(prop);
        let after_r = inspect_mesh(&sb, "s", "R", prop);
        assert_unit_box(prop, "R after refusal", &after_r);
        let after_r2 = inspect_mesh(&sb, "s", "R2", prop);
        assert_unit_box(prop, "R2 after refusal", &after_r2);
    }

    let before_bad = inspect_mesh(&sb, "s", "R", prop);
    let bad = run_blood_err(
        &sb,
        "s",
        r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let r = s.object("R")?
    let _ = r.remesh(0.0)?
}
"#,
        false,
        &[],
        prop,
    );
    assert!(!bad.success(), "{prop}: remesh(0.0) must fail");
    let after_bad = inspect_mesh(&sb, "s", "R", prop);
    assert_eq!(
        after_bad["vertices"].as_u64(),
        before_bad["vertices"].as_u64(),
        "{prop}: invalid remesh changed R vertices"
    );
    assert_eq!(
        after_bad["triangles"].as_u64(),
        before_bad["triangles"].as_u64(),
        "{prop}: invalid remesh changed R triangles"
    );
    near(
        prop,
        "invalid remesh unchanged volume",
        json_num(&after_bad["signed_volume"]),
        json_num(&before_bad["signed_volume"]),
        1e-8,
    );
    bounds_near_inspect(
        prop,
        "invalid remesh unchanged bbox",
        &after_bad,
        json_vec3(&before_bad["bbox"]["min"]),
        json_vec3(&before_bad["bbox"]["max"]),
        1e-8,
    );

    let cli_before = inspect_mesh(&sb, "s", "CliBox", prop);
    assert_unit_box(prop, "CliBox before", &cli_before);
    let cout = sb
        .ba_json(
            "s",
            "mesh.remesh",
            &json!({ "object": "CliBox", "voxel_size_mm": 200.0 }),
        )
        .expect("spawn ba");
    if cout.success() {
        let result = cout.result().expect("mesh.remesh result");
        assert_eq!(result["object"].as_str(), Some("CliBox"), "{prop}: CLI result object");
        let verts = result["vertices"].as_u64().unwrap_or(0);
        let tris = result["triangles"].as_u64().unwrap_or(0);
        assert!(verts > 0 && tris > 0, "{prop}: CLI remesh counts");
        let mesh = inspect_mesh(&sb, "s", "CliBox", prop);
        assert_closed_inspect(prop, "CliBox remeshed", &mesh);
        assert_eq!(mesh["triangles"].as_u64(), Some(tris), "{prop}: CLI inspect tris vs result");
        near_rel(
            prop,
            "CliBox remeshed volume",
            json_num(&mesh["signed_volume"]),
            1.0,
            0.25,
            1e-5,
        );
    } else {
        cout.assert_err(prop);
        cout.assert_no_panic(prop);
        cout.assert_no_legacy_error_codes(prop);
        assert_eq!(
            cout.err_code().as_deref(),
            Some("INVALID_STATE"),
            "{}",
            cout.summary()
        );
        let cli_after = inspect_mesh(&sb, "s", "CliBox", prop);
        assert_unit_box(prop, "CliBox after refusal", &cli_after);
    }
}

#[test]
#[ignore = "gpu"]
fn gpu_t07d_s08_remesh_voxel_scaling_determinism() {
    let prop = "P-BB-07D-S08-8";
    require_gpu(prop);
    let sb = Sandbox::new_gpu("t07-s08-gpu").expect("gpu sandbox");
    run_blood(
        &sb,
        "s",
        r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let _ = s.box("A", 1.0, 1.0, 1.0)?
    let _ = s.box("B", 1.0, 1.0, 1.0)?
    let _ = s.box("C", 1.0, 1.0, 1.0)?
    let _ = s.box("D", 1.0, 1.0, 1.0)?
}
"#,
        true,
        &[],
        prop,
    );
    let ra = rpc_ok(
        &sb,
        "s",
        "mesh.remesh",
        json!({ "object": "A", "voxel_size_mm": 100.0 }),
        prop,
    );
    let rb = rpc_ok(
        &sb,
        "s",
        "mesh.remesh",
        json!({ "object": "B", "voxel_size_mm": 100.0 }),
        prop,
    );
    let rc = rpc_ok(
        &sb,
        "s",
        "mesh.remesh",
        json!({ "object": "C", "voxel_size_mm": 50.0 }),
        prop,
    );
    let rd = rpc_ok(
        &sb,
        "s",
        "mesh.remesh",
        json!({ "object": "D", "voxel_size_mm": 100.0, "preserve_sharp": false }),
        prop,
    );
    let ia = inspect_mesh(&sb, "s", "A", prop);
    let ib = inspect_mesh(&sb, "s", "B", prop);
    let ic = inspect_mesh(&sb, "s", "C", prop);
    let id = inspect_mesh(&sb, "s", "D", prop);
    for (name, res, mesh) in [("A", &ra, &ia), ("B", &rb, &ib), ("C", &rc, &ic), ("D", &rd, &id)] {
        assert_eq!(res["object"].as_str(), Some(name), "{prop}: {name} result object");
        let rtri = res["triangles"].as_u64().unwrap_or(0);
        assert!(rtri > 0, "{prop}: {name} result triangles");
        assert!(
            res["vertices"].as_u64().unwrap_or(0) > 0,
            "{prop}: {name} result vertices"
        );
        assert_eq!(
            mesh["triangles"].as_u64(),
            Some(rtri),
            "{prop}: {name} inspect triangles vs result"
        );
    }
    assert_eq!(
        ia["vertices"].as_u64(),
        ib["vertices"].as_u64(),
        "{prop}: A/B determinism vertices"
    );
    assert_eq!(
        ia["triangles"].as_u64(),
        ib["triangles"].as_u64(),
        "{prop}: A/B determinism triangles"
    );
    for (name, mesh) in [("A", &ia), ("B", &ib), ("C", &ic), ("D", &id)] {
        assert_closed_inspect(prop, name, mesh);
        near_rel(
            prop,
            &format!("{name} volume"),
            json_num(&mesh["signed_volume"]),
            1.0,
            0.05,
            1e-5,
        );
    }
    bounds_near_inspect(prop, "A", &ia, [-0.5; 3], [0.5; 3], 0.06);
    bounds_near_inspect(prop, "B", &ib, [-0.5; 3], [0.5; 3], 0.06);
    bounds_near_inspect(prop, "C", &ic, [-0.5; 3], [0.5; 3], 0.06);
    bounds_near_inspect(prop, "D", &id, [-0.5; 3], [0.5; 3], 0.1);
    let ta = ia["triangles"].as_u64().unwrap_or(0);
    let tc = ic["triangles"].as_u64().unwrap_or(0);
    assert!(
        tc > 3 * ta,
        "{prop}: C triangles {tc} should exceed 3x A triangles {ta}"
    );

    let eval = rpc_ok(
        &sb,
        "s",
        "mesh.evaluate",
        json!({ "objects": ["A", "B", "C", "D"], "solver": "BLENDER" }),
        prop,
    );
    let row_a = eval_row(&eval, "A", prop);
    let row_b = eval_row(&eval, "B", prop);
    let row_c = eval_row(&eval, "C", prop);
    let row_d = eval_row(&eval, "D", prop);
    let pa = positions(row_a);
    let pb = positions(row_b);
    let pc = positions(row_c);
    let pd = positions(row_d);
    assert!(!pa.is_empty(), "{prop}: A evaluate positions empty");
    assert_eq!(pa.len(), pb.len(), "{prop}: A/B position counts");
    for (i, (a, b)) in pa.iter().zip(pb.iter()).enumerate() {
        near(prop, &format!("A/B det v{i} x"), a[0], b[0], 1e-6);
        near(prop, &format!("A/B det v{i} y"), a[1], b[1], 1e-6);
        near(prop, &format!("A/B det v{i} z"), a[2], b[2], 1e-6);
    }
    assert_eq!(row_a["faces"], row_b["faces"], "{prop}: A/B determinism faces");

    let fa = faces_u32(row_a);
    let fc = faces_u32(row_c);
    let edge_a = longest_edge(&pa, &fa);
    assert!(
        edge_a <= 0.3 + 1e-3,
        "{prop}: A longest edge {edge_a} exceeds 3 voxels"
    );
    let edge_c = longest_edge(&pc, &fc);
    assert!(
        edge_c <= 0.15 + 1e-3,
        "{prop}: C longest edge {edge_c} exceeds 3 voxels"
    );

    let corner = 3.0_f64.sqrt() * 0.5;
    let radius_a = max_radius(&pa);
    near(prop, "A max corner radius", radius_a, corner, 0.02);
    let radius_d = max_radius(&pd);
    assert!(
        radius_d < corner - 0.02,
        "{prop}: preserve_sharp=false max radius {radius_d} should be rounded below {}",
        corner - 0.02
    );

    // Re-remeshing both identical outputs A and B stays closed, bounded within
    // one voxel of the first pass, and deterministic between A and B.
    let _ = rpc_ok(
        &sb,
        "s",
        "mesh.remesh",
        json!({ "object": "A", "voxel_size_mm": 100.0 }),
        prop,
    );
    let _ = rpc_ok(
        &sb,
        "s",
        "mesh.remesh",
        json!({ "object": "B", "voxel_size_mm": 100.0 }),
        prop,
    );
    let ia2 = inspect_mesh(&sb, "s", "A", prop);
    assert_closed_inspect(prop, "A re-remesh", &ia2);
    near_rel(
        prop,
        "A re-remesh volume",
        json_num(&ia2["signed_volume"]),
        1.0,
        0.05,
        1e-5,
    );
    bounds_near_inspect(prop, "A re-remesh", &ia2, [-0.5; 3], [0.5; 3], 0.06);
    let eval2 = rpc_ok(
        &sb,
        "s",
        "mesh.evaluate",
        json!({ "objects": ["A", "B"], "solver": "BLENDER" }),
        prop,
    );
    let row_a2 = eval_row(&eval2, "A", prop);
    let row_b2 = eval_row(&eval2, "B", prop);
    let pa2 = positions(row_a2);
    let pb2 = positions(row_b2);
    assert_eq!(pa2.len(), pb2.len(), "{prop}: re-remesh A/B vertex count mismatch");
    for (i, (a, b)) in pa2.iter().zip(pb2.iter()).enumerate() {
        near(prop, &format!("re-remesh A/B det v{i} x"), a[0], b[0], 1e-6);
        near(prop, &format!("re-remesh A/B det v{i} y"), a[1], b[1], 1e-6);
        near(prop, &format!("re-remesh A/B det v{i} z"), a[2], b[2], 1e-6);
    }
    assert_eq!(row_a2["faces"], row_b2["faces"], "{prop}: re-remesh A/B faces mismatch");
}