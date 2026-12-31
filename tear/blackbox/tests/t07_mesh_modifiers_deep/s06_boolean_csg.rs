//! Boolean CSG deep black-box tests (exact CPU mesh.boolean plus Blood
//! Obj.boolean / Obj.boolean_op).
//!
//! Property IDs: P-BB-07D-S06-1 .. P-BB-07D-S06-6.

use ba_tear_bb::bb_property;
use crate::common::{
    arg_f, arg_s, arg_u, assert_closed_inspect, bounds_near_inspect, inspect_mesh, inspect_object,
    json_num, json_vec3, near, near_rel, reset_scene, rpc_err_code, rpc_ok, run_blood,
    run_blood_err, scene_names, vec3_near,
};
use ba_tear_bb::Sandbox;
use ba_tear_bb::wire::{Client, ErrorCode};
use serde_json::{Value, json};
use tear_pbt::prelude::*;

fn r4(v: f64) -> f64 {
    (v * 1e4).round() / 1e4
}

fn box_operand(size: [f64; 3], center: [f64; 3]) -> Value {
    json!({"type": "box", "size": size, "center": center})
}

fn box_bounds(size: [f64; 3], center: [f64; 3]) -> ([f64; 3], [f64; 3]) {
    (
        [
            center[0] - size[0] * 0.5,
            center[1] - size[1] * 0.5,
            center[2] - size[2] * 0.5,
        ],
        [
            center[0] + size[0] * 0.5,
            center[1] + size[1] * 0.5,
            center[2] + size[2] * 0.5,
        ],
    )
}

fn box_overlap_volume(a: ([f64; 3], [f64; 3]), b: ([f64; 3], [f64; 3])) -> f64 {
    (0..3)
        .map(|i| (a.1[i].min(b.1[i]) - a.0[i].max(b.0[i])).max(0.0))
        .product()
}

fn union_bounds(a: ([f64; 3], [f64; 3]), b: ([f64; 3], [f64; 3])) -> ([f64; 3], [f64; 3]) {
    (
        [
            a.0[0].min(b.0[0]),
            a.0[1].min(b.0[1]),
            a.0[2].min(b.0[2]),
        ],
        [
            a.1[0].max(b.1[0]),
            a.1[1].max(b.1[1]),
            a.1[2].max(b.1[2]),
        ],
    )
}

fn intersect_bounds(a: ([f64; 3], [f64; 3]), b: ([f64; 3], [f64; 3])) -> ([f64; 3], [f64; 3]) {
    (
        [
            a.0[0].max(b.0[0]),
            a.0[1].max(b.0[1]),
            a.0[2].max(b.0[2]),
        ],
        [
            a.1[0].min(b.1[0]),
            a.1[1].min(b.1[1]),
            a.1[2].min(b.1[2]),
        ],
    )
}

fn boolean_op(
    sb: &Sandbox,
    session: &str,
    operation: &str,
    base: Value,
    cutters: Value,
    name: &str,
    prop: &str,
) -> Value {
    rpc_ok(
        sb,
        session,
        "mesh.boolean",
        json!({
            "operation": operation,
            "base": base,
            "cutters": cutters,
            "name": name,
        }),
        prop,
    )
}

fn assert_empty_result(prop: &str, what: &str, v: &Value) {
    assert!(
        v["object"].is_null(),
        "{prop}: {what}: expected null object, got {v}"
    );
    assert_eq!(
        v["vertices"].as_u64(),
        Some(0),
        "{prop}: {what}: vertices {v}"
    );
    assert_eq!(
        v["triangles"].as_u64(),
        Some(0),
        "{prop}: {what}: triangles {v}"
    );
    assert_eq!(
        v["watertight"].as_bool(),
        Some(false),
        "{prop}: {what}: watertight {v}"
    );
    assert_eq!(
        v["boundary_edges"].as_u64(),
        Some(0),
        "{prop}: {what}: boundary {v}"
    );
    assert_eq!(
        v["non_manifold_edges"].as_u64(),
        Some(0),
        "{prop}: {what}: non-manifold {v}"
    );
    assert_eq!(
        v["connected_components"].as_u64(),
        Some(0),
        "{prop}: {what}: components {v}"
    );
    assert!(
        v["genus"].is_null(),
        "{prop}: {what}: expected null genus, got {v}"
    );
    near(
        prop,
        &format!("{what}.signed_volume"),
        json_num(&v["signed_volume"]),
        0.0,
        1e-9,
    );
    assert!(
        v["bbox"].is_null(),
        "{prop}: {what}: expected null bbox, got {v}"
    );
}

fn assert_euler(prop: &str, what: &str, v: &Value) {
    let verts = v["vertices"].as_u64().expect("vertices") as i64;
    let tris = v["triangles"].as_u64().expect("triangles") as i64;
    let comps = v["connected_components"].as_u64().expect("components") as i64;
    let genus = v["genus"]
        .as_u64()
        .unwrap_or_else(|| panic!("{prop}: {what}: genus not an integer: {v}"))
        as i64;
    assert_eq!(
        2 * verts - tris,
        4 * comps - 4 * genus,
        "{prop}: {what}: Euler 2V-T={} != 4c-4g={} in {v}",
        2 * verts - tris,
        4 * comps - 4 * genus
    );
}

fn assert_identity_transform(sb: &Sandbox, session: &str, name: &str, prop: &str) {
    let detail = inspect_object(sb, session, name, prop);
    let tr = &detail["transform"];
    vec3_near(
        prop,
        &format!("{name}.location"),
        json_vec3(&tr["location"]),
        [0.0, 0.0, 0.0],
        1e-5,
    );
    vec3_near(
        prop,
        &format!("{name}.rotation_euler"),
        json_vec3(&tr["rotation_euler"]),
        [0.0, 0.0, 0.0],
        1e-5,
    );
    vec3_near(
        prop,
        &format!("{name}.scale"),
        json_vec3(&tr["scale"]),
        [1.0, 1.0, 1.0],
        1e-5,
    );
}

fn assert_object_transform(
    sb: &Sandbox,
    session: &str,
    name: &str,
    location: [f64; 3],
    prop: &str,
) {
    let detail = inspect_object(sb, session, name, prop);
    let tr = &detail["transform"];
    vec3_near(
        prop,
        &format!("{name}.location"),
        json_vec3(&tr["location"]),
        location,
        2e-4,
    );
    vec3_near(
        prop,
        &format!("{name}.rotation_euler"),
        json_vec3(&tr["rotation_euler"]),
        [0.0, 0.0, 0.0],
        2e-4,
    );
    vec3_near(
        prop,
        &format!("{name}.scale"),
        json_vec3(&tr["scale"]),
        [1.0, 1.0, 1.0],
        2e-4,
    );
}

fn mesh_signature(
    sb: &Sandbox,
    session: &str,
    name: &str,
    prop: &str,
) -> (u64, u64, f64, [f64; 3], [f64; 3]) {
    let v = inspect_mesh(sb, session, name, prop);
    (
        v["vertices"].as_u64().expect("vertices"),
        v["triangles"].as_u64().expect("triangles"),
        json_num(&v["signed_volume"]),
        json_vec3(&v["bbox"]["min"]),
        json_vec3(&v["bbox"]["max"]),
    )
}

fn scene_digest(sb: &Sandbox, session: &str, prop: &str) -> String {
    let v = rpc_ok(sb, session, "session.info", json!({"digest": true}), prop);
    match v.get("digest").and_then(|d| d.get("scene")).and_then(Value::as_str) {
        Some(d) => d.to_owned(),
        None => v["digest"].to_string(),
    }
}

// ---------------------------------------------------------------------------
// P-BB-07D-S06-1: disjoint, strictly contained and partial-overlap box algebra
// ---------------------------------------------------------------------------
#[test]
fn t07d_s06_boolean_disjoint_contained_and_algebra() {
    let prop = "P-BB-07D-S06-1";
    let sb = Sandbox::new("t07-s06-1").expect("sandbox");
    reset_scene(&sb, "s", prop);

    // --- Disjoint boxes ---
    let a_size = [1.0, 1.0, 1.0];
    let a_center = [0.0, 0.0, 0.0];
    let b_size = [1.0, 1.0, 1.0];
    let b_center = [5.0, 0.0, 0.0];
    let a_op = box_operand(a_size, a_center);
    let b_op = box_operand(b_size, b_center);
    let a_bounds = box_bounds(a_size, a_center);
    let b_bounds = box_bounds(b_size, b_center);

    let empty = boolean_op(
        &sb,
        "s",
        "intersect",
        a_op.clone(),
        b_op.clone(),
        "DEmpty",
        prop,
    );
    assert_empty_result(prop, "disjoint intersect", &empty);
    let _ = rpc_err_code(
        &sb,
        "s",
        "mesh.inspect",
        json!({"object": "DEmpty"}),
        "NOT_FOUND",
        prop,
    );

    let union = boolean_op(
        &sb,
        "s",
        "union",
        a_op.clone(),
        b_op.clone(),
        "DUnion",
        prop,
    );
    assert_closed_inspect(prop, "disjoint union", &union);
    assert_eq!(union["connected_components"].as_u64(), Some(2));
    assert_eq!(union["genus"].as_u64(), Some(0));
    near(
        prop,
        "disjoint union volume",
        json_num(&union["signed_volume"]),
        2.0,
        1e-4,
    );
    let (ulo, uhi) = union_bounds(a_bounds, b_bounds);
    bounds_near_inspect(prop, "disjoint union", &union, ulo, uhi, 1e-4);
    assert_euler(prop, "disjoint union", &union);
    assert_identity_transform(&sb, "s", "DUnion", prop);
    let inspected = inspect_mesh(&sb, "s", "DUnion", prop);
    assert_eq!(inspected["triangles"], union["triangles"]);
    assert_eq!(inspected["vertices"], union["vertices"]);
    near(
        prop,
        "disjoint union inspect volume",
        json_num(&inspected["signed_volume"]),
        2.0,
        1e-4,
    );

    let diff_a = boolean_op(
        &sb,
        "s",
        "difference",
        a_op.clone(),
        b_op.clone(),
        "DDiffA",
        prop,
    );
    assert_closed_inspect(prop, "disjoint A-B", &diff_a);
    assert_eq!(diff_a["connected_components"].as_u64(), Some(1));
    assert_eq!(diff_a["genus"].as_u64(), Some(0));
    near(
        prop,
        "disjoint A-B volume",
        json_num(&diff_a["signed_volume"]),
        1.0,
        1e-4,
    );
    bounds_near_inspect(prop, "disjoint A-B", &diff_a, a_bounds.0, a_bounds.1, 1e-4);
    assert_euler(prop, "disjoint A-B", &diff_a);

    let diff_b = boolean_op(
        &sb,
        "s",
        "difference",
        b_op.clone(),
        a_op.clone(),
        "DDiffB",
        prop,
    );
    assert_closed_inspect(prop, "disjoint B-A", &diff_b);
    near(
        prop,
        "disjoint B-A volume",
        json_num(&diff_b["signed_volume"]),
        1.0,
        1e-4,
    );
    bounds_near_inspect(prop, "disjoint B-A", &diff_b, b_bounds.0, b_bounds.1, 1e-4);

    // --- Strict containment ---
    reset_scene(&sb, "s", prop);
    let ca_size = [2.0, 2.0, 2.0];
    let ca_center = [0.0, 0.0, 0.0];
    let cb_size = [0.5, 0.5, 0.5];
    let cb_center = [0.25, -0.1, 0.05];
    let ca_op = box_operand(ca_size, ca_center);
    let cb_op = box_operand(cb_size, cb_center);
    let cb_bounds = box_bounds(cb_size, cb_center);

    let c_union = boolean_op(
        &sb,
        "s",
        "union",
        ca_op.clone(),
        cb_op.clone(),
        "CUnion",
        prop,
    );
    assert_closed_inspect(prop, "contained union", &c_union);
    assert_eq!(c_union["connected_components"].as_u64(), Some(1));
    assert_eq!(c_union["genus"].as_u64(), Some(0));
    near(
        prop,
        "contained union volume",
        json_num(&c_union["signed_volume"]),
        8.0,
        1e-4,
    );
    assert_euler(prop, "contained union", &c_union);

    let c_inter = boolean_op(
        &sb,
        "s",
        "intersect",
        ca_op.clone(),
        cb_op.clone(),
        "CInter",
        prop,
    );
    assert_closed_inspect(prop, "contained intersect", &c_inter);
    assert_eq!(c_inter["connected_components"].as_u64(), Some(1));
    assert_eq!(c_inter["genus"].as_u64(), Some(0));
    near(
        prop,
        "contained intersect volume",
        json_num(&c_inter["signed_volume"]),
        0.125,
        1e-4,
    );
    bounds_near_inspect(
        prop,
        "contained intersect",
        &c_inter,
        cb_bounds.0,
        cb_bounds.1,
        1e-4,
    );
    assert_euler(prop, "contained intersect", &c_inter);

    let c_diff = boolean_op(
        &sb,
        "s",
        "difference",
        ca_op.clone(),
        cb_op.clone(),
        "CDiff",
        prop,
    );
    assert_closed_inspect(prop, "contained A-B", &c_diff);
    assert_eq!(c_diff["connected_components"].as_u64(), Some(2));
    assert_eq!(c_diff["genus"].as_u64(), Some(0));
    near(
        prop,
        "contained A-B volume",
        json_num(&c_diff["signed_volume"]),
        7.875,
        1e-4,
    );
    bounds_near_inspect(
        prop,
        "contained A-B",
        &c_diff,
        [-1.0, -1.0, -1.0],
        [1.0, 1.0, 1.0],
        1e-4,
    );
    assert_euler(prop, "contained A-B", &c_diff);

    let c_inter2 = boolean_op(
        &sb,
        "s",
        "intersect",
        cb_op.clone(),
        ca_op.clone(),
        "CInter2",
        prop,
    );
    near(
        prop,
        "contained B&A volume",
        json_num(&c_inter2["signed_volume"]),
        0.125,
        1e-4,
    );
    assert_closed_inspect(prop, "contained B&A", &c_inter2);

    let c_diff2 = boolean_op(
        &sb,
        "s",
        "difference",
        cb_op.clone(),
        ca_op.clone(),
        "CDiff2",
        prop,
    );
    assert_empty_result(prop, "contained B-A", &c_diff2);

    // --- Partial overlap ---
    reset_scene(&sb, "s", prop);
    let pa_size = [1.0, 1.0, 1.0];
    let pa_center = [0.0, 0.0, 0.0];
    let pb_size = [1.4, 1.4, 1.4];
    let pb_center = [0.3, 0.2, 0.1];
    let pa_op = box_operand(pa_size, pa_center);
    let pb_op = box_operand(pb_size, pb_center);
    let pa_bounds = box_bounds(pa_size, pa_center);
    let pb_bounds = box_bounds(pb_size, pb_center);
    let va = 1.0;
    let vb = 1.4_f64.powi(3);
    let overlap = box_overlap_volume(pa_bounds, pb_bounds);
    assert!(
        overlap > 0.0 && overlap < va && overlap < vb,
        "sanity overlap {overlap}"
    );

    let p_union = boolean_op(
        &sb,
        "s",
        "union",
        pa_op.clone(),
        pb_op.clone(),
        "PUnion",
        prop,
    );
    let p_inter = boolean_op(
        &sb,
        "s",
        "intersect",
        pa_op.clone(),
        pb_op.clone(),
        "PInter",
        prop,
    );
    let p_diff_ab = boolean_op(
        &sb,
        "s",
        "difference",
        pa_op.clone(),
        pb_op.clone(),
        "PDiffAB",
        prop,
    );
    let p_diff_ba = boolean_op(
        &sb,
        "s",
        "difference",
        pb_op.clone(),
        pa_op.clone(),
        "PDiffBA",
        prop,
    );

    let want_union = va + vb - overlap;
    let want_ab = va - overlap;
    let want_ba = vb - overlap;
    for (what, out, want, comps) in [
        ("partial union", &p_union, want_union, 1u64),
        ("partial intersect", &p_inter, overlap, 1u64),
        ("partial A-B", &p_diff_ab, want_ab, 1u64),
        ("partial B-A", &p_diff_ba, want_ba, 1u64),
    ] {
        assert_closed_inspect(prop, what, out);
        assert_eq!(
            out["connected_components"].as_u64(),
            Some(comps),
            "{prop}: {what}: {out}"
        );
        assert_eq!(out["genus"].as_u64(), Some(0), "{prop}: {what}: {out}");
        near(
            prop,
            &format!("{what} volume"),
            json_num(&out["signed_volume"]),
            want,
            1e-4,
        );
        assert_euler(prop, what, out);
    }
    let (pulo, puhi) = union_bounds(pa_bounds, pb_bounds);
    bounds_near_inspect(prop, "partial union", &p_union, pulo, puhi, 1e-4);
    let (pilo, pihi) = intersect_bounds(pa_bounds, pb_bounds);
    bounds_near_inspect(prop, "partial intersect", &p_inter, pilo, pihi, 1e-4);

    // Inclusion-exclusion and partition identities on actual returned volumes.
    let v_union = json_num(&p_union["signed_volume"]);
    let v_inter = json_num(&p_inter["signed_volume"]);
    let v_ab = json_num(&p_diff_ab["signed_volume"]);
    let v_ba = json_num(&p_diff_ba["signed_volume"]);
    near_rel(
        prop,
        "inclusion-exclusion",
        v_union + v_inter,
        va + vb,
        1e-4,
        1e-4,
    );
    near_rel(prop, "partition A", v_ab + v_inter, va, 1e-4, 1e-4);
    near_rel(prop, "partition B", v_ba + v_inter, vb, 1e-4, 1e-4);
    near(
        prop,
        "non-commutative difference",
        (v_ab - v_ba).abs(),
        1.744,
        1e-4,
    );

    // Commutativity of union/intersect under swapped operands.
    let p_union_sw = boolean_op(
        &sb,
        "s",
        "union",
        pb_op.clone(),
        pa_op.clone(),
        "PUnionSw",
        prop,
    );
    let p_inter_sw = boolean_op(
        &sb,
        "s",
        "intersect",
        pb_op.clone(),
        pa_op.clone(),
        "PInterSw",
        prop,
    );
    near_rel(
        prop,
        "union commutative",
        json_num(&p_union_sw["signed_volume"]),
        v_union,
        1e-4,
        1e-4,
    );
    near_rel(
        prop,
        "intersect commutative",
        json_num(&p_inter_sw["signed_volume"]),
        v_inter,
        1e-4,
        1e-4,
    );
    assert_identity_transform(&sb, "s", "PUnion", prop);
    assert_identity_transform(&sb, "s", "PInter", prop);
}

// ---------------------------------------------------------------------------
// P-BB-07D-S06-2: drilled holes, genus/Euler, rotated cylinder cutter
// ---------------------------------------------------------------------------
const HCUT_SCRIPT: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let r = baku.arg_f32("r", 0.3)
    let h = baku.arg_f32("h", 4.0)
    let segs = baku.arg_u32("segs", 48u32)
    let _ = s.cylinder("HCut", r, h, segs)?.rot(1.5707964, 0.0, 0.0)?
}
"#;

#[test]
fn t07d_s06_boolean_drilled_hole_genus_and_euler() {
    let prop = "P-BB-07D-S06-2";
    let sb = Sandbox::new("t07-s06-2").expect("sandbox");
    reset_scene(&sb, "s", prop);
    let tau = std::f64::consts::TAU;

    // Box [2,2,1] minus cylinder r=0.4, h=3, seg=64.
    let box_op = box_operand([2.0, 2.0, 1.0], [0.0, 0.0, 0.0]);
    let cyl_op = json!({
        "type": "cylinder", "radius": 0.4, "height": 3.0,
        "center": [0.0, 0.0, 0.0], "segments": 64
    });
    let removed = (64.0 / 2.0) * 0.4 * 0.4 * (tau / 64.0).sin() * 1.0;
    let drilled_vol = 4.0 - removed;

    let hole = boolean_op(
        &sb,
        "s",
        "difference",
        box_op.clone(),
        cyl_op.clone(),
        "Hole",
        prop,
    );
    assert_closed_inspect(prop, "drilled hole", &hole);
    assert_eq!(hole["connected_components"].as_u64(), Some(1));
    assert_eq!(hole["genus"].as_u64(), Some(1));
    near(
        prop,
        "drilled hole volume",
        json_num(&hole["signed_volume"]),
        drilled_vol,
        1e-3,
    );
    bounds_near_inspect(
        prop,
        "drilled hole",
        &hole,
        [-1.0, -1.0, -0.5],
        [1.0, 1.0, 0.5],
        1e-4,
    );
    assert_euler(prop, "drilled hole", &hole);
    assert_eq!(
        2 * hole["vertices"].as_i64().expect("v") - hole["triangles"].as_i64().expect("t"),
        0
    );

    let inspected = inspect_mesh(&sb, "s", "Hole", prop);
    near(
        prop,
        "drilled hole inspect volume",
        json_num(&inspected["signed_volume"]),
        drilled_vol,
        1e-3,
    );
    assert_eq!(inspected["triangles"], hole["triangles"]);
    assert_eq!(inspected["vertices"], hole["vertices"]);
    assert_identity_transform(&sb, "s", "Hole", prop);

    // Box intersect the same cylinder: exact n-gon prism clipped to height 1.
    let clipped = boolean_op(
        &sb,
        "s",
        "intersect",
        box_op.clone(),
        cyl_op.clone(),
        "HoleClip",
        prop,
    );
    assert_closed_inspect(prop, "hole prism", &clipped);
    assert_eq!(clipped["connected_components"].as_u64(), Some(1));
    assert_eq!(clipped["genus"].as_u64(), Some(0));
    near(
        prop,
        "hole prism volume",
        json_num(&clipped["signed_volume"]),
        removed,
        1e-3,
    );
    bounds_near_inspect(
        prop,
        "hole prism",
        &clipped,
        [-0.4, -0.4, -0.5],
        [0.4, 0.4, 0.5],
        1e-4,
    );
    assert_euler(prop, "hole prism", &clipped);

    // Two disjoint holes: box [4,4,2] minus two cylinders at x=+-1.
    let big_box = box_operand([4.0, 4.0, 2.0], [0.0, 0.0, 0.0]);
    let cutters = json!([
        {"type": "cylinder", "radius": 0.5, "height": 3.0, "center": [-1.0, 0.0, 0.0], "segments": 32},
        {"type": "cylinder", "radius": 0.5, "height": 3.0, "center": [1.0, 0.0, 0.0], "segments": 32},
    ]);
    let each = (32.0 / 2.0) * 0.5 * 0.5 * (tau / 32.0).sin() * 2.0;
    let two_vol = 32.0 - 2.0 * each;
    let two = boolean_op(&sb, "s", "difference", big_box, cutters, "TwoHoles", prop);
    assert_closed_inspect(prop, "two holes", &two);
    assert_eq!(two["connected_components"].as_u64(), Some(1));
    assert_eq!(two["genus"].as_u64(), Some(2));
    near(
        prop,
        "two holes volume",
        json_num(&two["signed_volume"]),
        two_vol,
        2e-3,
    );
    bounds_near_inspect(
        prop,
        "two holes",
        &two,
        [-2.0, -2.0, -1.0],
        [2.0, 2.0, 1.0],
        1e-4,
    );
    assert_euler(prop, "two holes", &two);
    assert_eq!(
        2 * two["vertices"].as_i64().expect("v") - two["triangles"].as_i64().expect("t"),
        -4
    );

    // Rotated scene-object cylinder cutter (axis along Y after 90 deg about X).
    run_blood(
        &sb,
        "s",
        HCUT_SCRIPT,
        true,
        &[arg_f("r", 0.3), arg_f("h", 4.0), arg_u("segs", 48)],
        prop,
    );
    let hcut_before = mesh_signature(&sb, "s", "HCut", prop);
    let cut_vol = (48.0 / 2.0) * 0.09 * (tau / 48.0).sin() * 4.0;
    near(prop, "HCut prism volume", hcut_before.2, cut_vol, 1e-3);
    let (hlo, hhi) = box_bounds([0.6, 4.0, 0.6], [0.0, 0.0, 0.0]);
    bounds_near_inspect(
        prop,
        "HCut",
        &inspect_mesh(&sb, "s", "HCut", prop),
        hlo,
        hhi,
        1e-3,
    );

    let tunnel_removed = (48.0 / 2.0) * 0.09 * (tau / 48.0).sin() * 2.0;
    let tunnel = boolean_op(
        &sb,
        "s",
        "difference",
        box_operand([2.0, 2.0, 2.0], [0.0, 0.0, 0.0]),
        json!("HCut"),
        "Tunnel",
        prop,
    );
    assert_closed_inspect(prop, "tunnel", &tunnel);
    assert_eq!(tunnel["connected_components"].as_u64(), Some(1));
    assert_eq!(tunnel["genus"].as_u64(), Some(1));
    near(
        prop,
        "tunnel volume",
        json_num(&tunnel["signed_volume"]),
        8.0 - tunnel_removed,
        2e-3,
    );
    bounds_near_inspect(
        prop,
        "tunnel",
        &tunnel,
        [-1.0, -1.0, -1.0],
        [1.0, 1.0, 1.0],
        2e-3,
    );
    assert_euler(prop, "tunnel", &tunnel);
    assert_eq!(
        2 * tunnel["vertices"].as_i64().expect("v") - tunnel["triangles"].as_i64().expect("t"),
        0
    );
    assert_identity_transform(&sb, "s", "Tunnel", prop);
    assert_eq!(mesh_signature(&sb, "s", "HCut", prop), hcut_before);
}

// ---------------------------------------------------------------------------
// P-BB-07D-S06-3: 45-degree rotated box operand with exact analytic volumes
// ---------------------------------------------------------------------------
const ROT_BOX_SCRIPT: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let deg = baku.arg_f32("deg", 45.0)
    let rad = deg * 0.017453292
    let _ = s.box("A", 1.0, 1.0, 1.0)?
    let _ = s.box("B", 1.0, 1.0, 1.0)?.rot(0.0, 0.0, rad)?
}
"#;

#[test]
fn t07d_s06_boolean_rotated_operand_analytic() {
    let prop = "P-BB-07D-S06-3";
    let sb = Sandbox::new("t07-s06-3").expect("sandbox");
    reset_scene(&sb, "s", prop);
    run_blood(&sb, "s", ROT_BOX_SCRIPT, true, &[arg_f("deg", 45.0)], prop);

    let a = inspect_mesh(&sb, "s", "A", prop);
    near(prop, "A volume", json_num(&a["signed_volume"]), 1.0, 1e-4);
    bounds_near_inspect(
        prop,
        "A",
        &a,
        [-0.5, -0.5, -0.5],
        [0.5, 0.5, 0.5],
        1e-4,
    );

    let half_diag = std::f64::consts::FRAC_1_SQRT_2;
    let b = inspect_mesh(&sb, "s", "B", prop);
    near(
        prop,
        "B rotation preserves volume",
        json_num(&b["signed_volume"]),
        1.0,
        1e-4,
    );
    bounds_near_inspect(
        prop,
        "B",
        &b,
        [-half_diag, -half_diag, -0.5],
        [half_diag, half_diag, 0.5],
        1e-3,
    );

    let inter_vol = 2.0 * (2.0_f64.sqrt() - 1.0);
    let corner_vol = 4.0 * 0.5 * (1.0 - half_diag).powi(2);
    let union_vol = 2.0 - inter_vol;
    let a_op = json!("A");
    let b_op = json!("B");

    let inter = boolean_op(&sb, "s", "intersect", a_op.clone(), b_op.clone(), "RI", prop);
    assert_closed_inspect(prop, "rotated intersect", &inter);
    assert_eq!(inter["connected_components"].as_u64(), Some(1));
    assert_eq!(inter["genus"].as_u64(), Some(0));
    near(
        prop,
        "rotated intersect volume",
        json_num(&inter["signed_volume"]),
        inter_vol,
        1e-3,
    );
    bounds_near_inspect(
        prop,
        "rotated intersect",
        &inter,
        [-0.5, -0.5, -0.5],
        [0.5, 0.5, 0.5],
        1e-3,
    );
    assert_euler(prop, "rotated intersect", &inter);

    let union = boolean_op(&sb, "s", "union", a_op.clone(), b_op.clone(), "RU", prop);
    assert_closed_inspect(prop, "rotated union", &union);
    assert_eq!(union["connected_components"].as_u64(), Some(1));
    assert_eq!(union["genus"].as_u64(), Some(0));
    near(
        prop,
        "rotated union volume",
        json_num(&union["signed_volume"]),
        union_vol,
        1e-3,
    );
    bounds_near_inspect(
        prop,
        "rotated union",
        &union,
        [-half_diag, -half_diag, -0.5],
        [half_diag, half_diag, 0.5],
        2e-3,
    );
    assert_euler(prop, "rotated union", &union);
    assert_identity_transform(&sb, "s", "RU", prop);

    let diff_ab = boolean_op(&sb, "s", "difference", a_op.clone(), b_op.clone(), "RD", prop);
    assert_closed_inspect(prop, "rotated A-B", &diff_ab);
    assert_eq!(diff_ab["connected_components"].as_u64(), Some(4));
    assert_eq!(diff_ab["genus"].as_u64(), Some(0));
    near(
        prop,
        "rotated A-B volume",
        json_num(&diff_ab["signed_volume"]),
        corner_vol,
        1e-3,
    );
    bounds_near_inspect(
        prop,
        "rotated A-B",
        &diff_ab,
        [-0.5, -0.5, -0.5],
        [0.5, 0.5, 0.5],
        1e-3,
    );
    assert_euler(prop, "rotated A-B", &diff_ab);
    assert_eq!(
        2 * diff_ab["vertices"].as_i64().expect("v")
            - diff_ab["triangles"].as_i64().expect("t"),
        16
    );

    let diff_ba = boolean_op(&sb, "s", "difference", b_op.clone(), a_op.clone(), "RDB", prop);
    assert_closed_inspect(prop, "rotated B-A", &diff_ba);
    assert_eq!(diff_ba["connected_components"].as_u64(), Some(4));
    assert_eq!(diff_ba["genus"].as_u64(), Some(0));
    near(
        prop,
        "rotated B-A volume",
        json_num(&diff_ba["signed_volume"]),
        corner_vol,
        1e-3,
    );
    bounds_near_inspect(
        prop,
        "rotated B-A",
        &diff_ba,
        [-half_diag, -half_diag, -0.5],
        [half_diag, half_diag, 0.5],
        2e-3,
    );
    assert_euler(prop, "rotated B-A", &diff_ba);
    assert_eq!(
        2 * diff_ba["vertices"].as_i64().expect("v")
            - diff_ba["triangles"].as_i64().expect("t"),
        16
    );
    near(
        prop,
        "rotated difference symmetry",
        (json_num(&diff_ab["signed_volume"]) - json_num(&diff_ba["signed_volume"])).abs(),
        0.0,
        1e-3,
    );

    let inter_sw = boolean_op(&sb, "s", "intersect", b_op.clone(), a_op.clone(), "RI2", prop);
    let union_sw = boolean_op(&sb, "s", "union", b_op.clone(), a_op.clone(), "RU2", prop);
    near_rel(
        prop,
        "rotated intersect commutative",
        json_num(&inter_sw["signed_volume"]),
        json_num(&inter["signed_volume"]),
        1e-3,
        1e-3,
    );
    near_rel(
        prop,
        "rotated union commutative",
        json_num(&union_sw["signed_volume"]),
        json_num(&union["signed_volume"]),
        1e-3,
        1e-3,
    );
}

// ---------------------------------------------------------------------------
// P-BB-07D-S06-4: error taxonomy, digest rollback, result naming, preservation
// ---------------------------------------------------------------------------
const OPEN_SOLID_SCRIPT: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let _ = s.plane("OpenPlane", 1.0, 1.0)?
    let _ = s.box("Solid", 2.0, 2.0, 2.0)?
}
"#;

#[test]
fn t07d_s06_boolean_errors_rollback_and_naming() {
    let prop = "P-BB-07D-S06-4";
    let sb = Sandbox::new("t07-s06-4").expect("sandbox");
    reset_scene(&sb, "s", prop);
    run_blood(&sb, "s", OPEN_SOLID_SCRIPT, true, &[], prop);

    let solid_before = mesh_signature(&sb, "s", "Solid", prop);
    let base_box = box_operand([1.0, 1.0, 1.0], [0.0, 0.0, 0.0]);
    let cutter_box = box_operand([1.0, 1.0, 1.0], [0.5, 0.0, 0.0]);

    let assert_refused = |params: Value, what: &str| {
        let before = scene_digest(&sb, "s", prop);
        let _ = rpc_err_code(&sb, "s", "mesh.boolean", params, "VALIDATION_ERROR", prop);
        let after = scene_digest(&sb, "s", prop);
        assert_eq!(before, after, "{prop}: {what} mutated the scene");
        let _ = rpc_err_code(
            &sb,
            "s",
            "mesh.inspect",
            json!({"object": "BadRes"}),
            "NOT_FOUND",
            prop,
        );
    };

    // Missing and invalid operands.
    assert_refused(
        json!({"operation": "difference", "base": "NoSuch", "cutters": cutter_box.clone(), "name": "BadRes"}),
        "missing base",
    );
    assert_refused(
        json!({"operation": "difference", "base": base_box.clone(), "cutters": "NoCut", "name": "BadRes"}),
        "missing cutter",
    );
    assert_refused(
        json!({"operation": "union", "base": "OpenPlane", "cutters": cutter_box.clone(), "name": "BadRes"}),
        "open base",
    );
    assert_refused(
        json!({"operation": "union", "base": base_box.clone(), "cutters": "OpenPlane", "name": "BadRes"}),
        "open cutter",
    );
    assert_refused(
        json!({"operation": "union", "base": base_box.clone(), "cutters": [], "name": "BadRes"}),
        "empty cutters",
    );
    // The 4097-cutter payload exceeds the per-argument CLI limit (E2BIG), so
    // exercise the same validation contract over the daemon's Unix socket.
    let record = sb.session_record("s").expect("session record");
    let mut client = Client::connect(&record.socket_path, Some(record.token.clone()))
        .unwrap_or_else(|e| panic!("{prop}: connect session socket: {}", e.message));
    let before_many = scene_digest(&sb, "s", prop);
    let many = Value::Array(vec![
        box_operand([1.0, 1.0, 1.0], [0.0, 0.0, 0.0]);
        4097
    ]);
    let reply = client
        .call(
            "mesh.boolean",
            json!({"operation": "union", "base": base_box.clone(), "cutters": many, "name": "BadRes"}),
        )
        .unwrap_or_else(|e| panic!("{prop}: 4097 cutters wire failure: {}", e.message));
    let _ = reply
        .expect_err(prop, ErrorCode::ValidationError)
        .unwrap_or_else(|e| panic!("{prop}: 4097 cutters: {e}"));
    let after_many = scene_digest(&sb, "s", prop);
    assert_eq!(before_many, after_many, "{prop}: 4097 cutters mutated the scene");
    let _ = rpc_err_code(
        &sb,
        "s",
        "mesh.inspect",
        json!({"object": "BadRes"}),
        "NOT_FOUND",
        prop,
    );
    assert_refused(
        json!({"operation": "union", "base": {"type": "box", "size": [0.0, 1.0, 1.0]}, "cutters": cutter_box.clone(), "name": "BadRes"}),
        "zero-size box",
    );
    assert_refused(
        json!({"operation": "union", "base": {"type": "torus", "radius": 1.0}, "cutters": cutter_box.clone(), "name": "BadRes"}),
        "unknown primitive",
    );

    // Schema / parameter validation.
    assert_refused(
        json!({"operation": "union", "base": base_box.clone(), "cutters": cutter_box.clone(), "name": "BadRes", "bogus": 1}),
        "unknown key",
    );
    assert_refused(
        json!({
            "operation": "union", "base": base_box.clone(), "cutters": cutter_box.clone(),
            "a": "Solid", "b": "Solid", "op": "union", "name": "BadRes",
        }),
        "mixed forms",
    );
    assert_refused(
        json!({"operation": "xor", "base": base_box.clone(), "cutters": cutter_box.clone(), "name": "BadRes"}),
        "operation xor",
    );
    assert_refused(
        json!({"operation": 5, "base": base_box.clone(), "cutters": cutter_box.clone(), "name": "BadRes"}),
        "operation number",
    );
    assert_refused(
        json!({"base": base_box.clone(), "cutters": cutter_box.clone(), "name": "BadRes"}),
        "missing operation",
    );
    assert_refused(
        json!({"operation": "union", "base": base_box.clone(), "cutters": cutter_box.clone(), "name": ""}),
        "empty name",
    );
    assert_refused(
        json!({"operation": "union", "base": base_box.clone(), "cutters": cutter_box.clone(), "name": "   "}),
        "blank name",
    );
    assert_refused(
        json!({"operation": "union", "base": base_box.clone(), "cutters": cutter_box.clone(), "name": "A".repeat(64)}),
        "64-char name",
    );
    assert_refused(
        json!({"operation": "union", "base": base_box.clone(), "cutters": cutter_box.clone(), "name": "Bad\u{0000}Name"}),
        "NUL name",
    );

    // mesh.inspect missing object uses NOT_FOUND (distinct from mesh.boolean).
    let _ = rpc_err_code(
        &sb,
        "s",
        "mesh.inspect",
        json!({"object": "DefinitelyMissing"}),
        "NOT_FOUND",
        prop,
    );

    // Default and explicit result naming with unique suffixes.
    let first = rpc_ok(
        &sb,
        "s",
        "mesh.boolean",
        json!({"operation": "union", "base": base_box.clone(), "cutters": cutter_box.clone()}),
        prop,
    );
    assert_eq!(first["object"].as_str(), Some("Boolean"));
    assert_closed_inspect(prop, "default name", &first);
    near(
        prop,
        "default name volume",
        json_num(&first["signed_volume"]),
        1.5,
        1e-4,
    );
    assert_euler(prop, "default name", &first);
    assert_identity_transform(&sb, "s", "Boolean", prop);

    let second = rpc_ok(
        &sb,
        "s",
        "mesh.boolean",
        json!({"operation": "union", "base": base_box.clone(), "cutters": cutter_box.clone()}),
        prop,
    );
    assert_eq!(second["object"].as_str(), Some("Boolean.001"));
    assert_identity_transform(&sb, "s", "Boolean.001", prop);

    for (name, want) in [("Dup", 1.5), ("Dup.001", 1.5)] {
        let out = boolean_op(
            &sb,
            "s",
            "union",
            base_box.clone(),
            cutter_box.clone(),
            "Dup",
            prop,
        );
        assert_eq!(out["object"].as_str(), Some(name), "explicit name {name}");
        assert_closed_inspect(prop, name, &out);
        near(
            prop,
            &format!("{name} volume"),
            json_num(&out["signed_volume"]),
            want,
            1e-4,
        );
        assert_identity_transform(&sb, "s", name, prop);
    }

    // Named input mesh preserved by all successful operations.
    assert_eq!(mesh_signature(&sb, "s", "Solid", prop), solid_before);

    // Self difference returns the empty contract and leaves the scene digest intact.
    let names_before = scene_names(&sb, "s", prop);
    let digest_before = scene_digest(&sb, "s", prop);
    let self_null = boolean_op(
        &sb,
        "s",
        "difference",
        json!("Solid"),
        json!("Solid"),
        "SelfNull",
        prop,
    );
    assert_empty_result(prop, "self difference", &self_null);
    let _ = rpc_err_code(
        &sb,
        "s",
        "mesh.inspect",
        json!({"object": "SelfNull"}),
        "NOT_FOUND",
        prop,
    );
    assert_eq!(scene_digest(&sb, "s", prop), digest_before);
    assert_eq!(scene_names(&sb, "s", prop), names_before);
    assert_eq!(mesh_signature(&sb, "s", "Solid", prop), solid_before);
}

// ---------------------------------------------------------------------------
// P-BB-07D-S06-5: randomized box CSG laws (PBT)
// ---------------------------------------------------------------------------
#[test]
fn t07d_s06_boolean_box_algebra_property() {
    let prop = "P-BB-07D-S06-5";
    let sb = Sandbox::new("t07-s06-5").expect("sandbox");
    reset_scene(&sb, "s", prop);

    let generator = gens::tuple((
        gens::u8_range(0..=2),
        gens::tuple((
            gens::f32_range(0.4..=2.0),
            gens::f32_range(0.4..=2.0),
            gens::f32_range(0.4..=2.0),
        )),
        gens::tuple((
            gens::f32_range(0.4..=2.0),
            gens::f32_range(0.4..=2.0),
            gens::f32_range(0.4..=2.0),
        )),
        gens::tuple((
            gens::f32_range(0.0..=1.0),
            gens::f32_range(0.0..=1.0),
            gens::f32_range(0.0..=1.0),
        )),
    ));

    bb_property(prop, 6, generator, |_cx, (regime, dims_a, dims_b, frac)| {
        let aw = r4(f64::from(dims_a.0));
        let ah = r4(f64::from(dims_a.1));
        let ad = r4(f64::from(dims_a.2));
        let bw = r4(f64::from(dims_b.0));
        let bh = r4(f64::from(dims_b.1));
        let bd = r4(f64::from(dims_b.2));
        let fx = r4(f64::from(frac.0));
        let fy = r4(f64::from(frac.1));
        let fz = r4(f64::from(frac.2));

        let (a_size, b_size, b_center) = match regime {
            0 => {
                // Partial overlap on every axis.
                let ovx = aw.min(bw) * (0.2 + 0.5 * fx);
                let ovy = ah.min(bh) * (0.2 + 0.5 * fy);
                let ovz = ad.min(bd) * (0.2 + 0.5 * fz);
                (
                    [aw, ah, ad],
                    [bw, bh, bd],
                    [
                        r4((aw + bw) * 0.5 - ovx),
                        r4((ah + bh) * 0.5 - ovy),
                        r4((ad + bd) * 0.5 - ovz),
                    ],
                )
            }
            1 => {
                // Disjoint with a positive x gap.
                (
                    [aw, ah, ad],
                    [bw, bh, bd],
                    [
                        r4(aw * 0.5 + bw * 0.5 + 0.25 + fx * 0.5),
                        r4((fy - 0.5) * 0.5),
                        r4((fz - 0.5) * 0.5),
                    ],
                )
            }
            _ => {
                // B strictly inside A with positive margin on every axis.
                (
                    [
                        r4(bw + 0.5 + fx * 0.5),
                        r4(bh + 0.5 + fy * 0.5),
                        r4(bd + 0.5 + fz * 0.5),
                    ],
                    [bw, bh, bd],
                    [
                        r4((fx - 0.5) * 0.2),
                        r4((fy - 0.5) * 0.2),
                        r4((fz - 0.5) * 0.2),
                    ],
                )
            }
        };

        reset_scene(&sb, "s", prop);
        let a_center = [0.0, 0.0, 0.0];
        let a_op = box_operand(a_size, a_center);
        let b_op = box_operand(b_size, b_center);
        let a_bounds = box_bounds(a_size, a_center);
        let b_bounds = box_bounds(b_size, b_center);
        let va = a_size[0] * a_size[1] * a_size[2];
        let vb = b_size[0] * b_size[1] * b_size[2];
        let oct = box_overlap_volume(a_bounds, b_bounds);
        let tol_floor = 1e-4;

        let union = boolean_op(&sb, "s", "union", a_op.clone(), b_op.clone(), "U", prop);
        let inter = boolean_op(&sb, "s", "intersect", a_op.clone(), b_op.clone(), "I", prop);
        let diff_ab = boolean_op(&sb, "s", "difference", a_op.clone(), b_op.clone(), "DAB", prop);
        let diff_ba = boolean_op(&sb, "s", "difference", b_op.clone(), a_op.clone(), "DBA", prop);
        let union_sw = boolean_op(&sb, "s", "union", b_op.clone(), a_op.clone(), "USW", prop);
        let inter_sw = boolean_op(&sb, "s", "intersect", b_op.clone(), a_op.clone(), "ISW", prop);

        let check = |what: &str,
                     out: &Value,
                     want: f64,
                     comps: Option<u64>,
                     bbox: Option<([f64; 3], [f64; 3])>| {
            if want <= 1e-9 {
                assert_empty_result(prop, what, out);
            } else {
                assert_closed_inspect(prop, what, out);
                assert!(
                    out["object"].is_string(),
                    "{prop}: {what}: no object in {out}"
                );
                near_rel(
                    prop,
                    what,
                    json_num(&out["signed_volume"]),
                    want,
                    1e-4,
                    tol_floor,
                );
                assert_eq!(
                    out["genus"].as_u64(),
                    Some(0),
                    "{prop}: {what}: genus in {out}"
                );
                assert_euler(prop, what, out);
                if let Some(c) = comps {
                    assert_eq!(
                        out["connected_components"].as_u64(),
                        Some(c),
                        "{prop}: {what}: components in {out}"
                    );
                }
                if let Some((lo, hi)) = bbox {
                    bounds_near_inspect(prop, what, out, lo, hi, 1e-4);
                }
            }
        };

        let (ulo, uhi) = union_bounds(a_bounds, b_bounds);
        let union_comps = if oct <= 1e-9 { 2 } else { 1 };
        check(
            "union",
            &union,
            va + vb - oct,
            Some(union_comps),
            Some((ulo, uhi)),
        );
        check(
            "intersect",
            &inter,
            oct,
            if oct > 1e-9 { Some(1) } else { None },
            if oct > 1e-9 {
                Some(intersect_bounds(a_bounds, b_bounds))
            } else {
                None
            },
        );
        let diff_ab_bbox = if regime == 0 { None } else { Some(a_bounds) };
        let diff_ba_bbox = if regime == 1 { Some(b_bounds) } else { None };
        check("A-B", &diff_ab, va - oct, None, diff_ab_bbox);
        check("B-A", &diff_ba, vb - oct, None, diff_ba_bbox);

        // Commutativity under swapped base/cutters.
        near_rel(
            prop,
            "union commutative",
            json_num(&union_sw["signed_volume"]),
            json_num(&union["signed_volume"]),
            1e-4,
            tol_floor,
        );
        if oct > 1e-9 {
            near_rel(
                prop,
                "intersect commutative",
                json_num(&inter_sw["signed_volume"]),
                json_num(&inter["signed_volume"]),
                1e-4,
                tol_floor,
            );
        } else {
            assert!(
                inter["object"].is_null() && inter_sw["object"].is_null(),
                "{prop}: disjoint intersect must be empty on both orders"
            );
        }

        // Inclusion-exclusion and partition identities on returned volumes.
        let vu = json_num(&union["signed_volume"]);
        let vi = json_num(&inter["signed_volume"]);
        let vab = json_num(&diff_ab["signed_volume"]);
        let vba = json_num(&diff_ba["signed_volume"]);
        near_rel(prop, "inclusion-exclusion", vu + vi, va + vb, 1e-4, tol_floor);
        near_rel(prop, "partition A", vab + vi, va, 1e-4, tol_floor);
        near_rel(prop, "partition B", vba + vi, vb, 1e-4, tol_floor);
    })
    .check();
}

// ---------------------------------------------------------------------------
// P-BB-07D-S06-6: Blood Obj.boolean / Obj.boolean_op semantics and rollback
// ---------------------------------------------------------------------------
const BLOOD_SETUP_SCRIPT: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let dx = baku.arg_f32("dx", 1.75)
    let _ = s.box("Base", 2.0, 2.0, 2.0)?.at(1.0, 2.0, 0.0)?
    let _ = s.box("Cutter", 1.0, 1.0, 1.0)?.at(dx, 2.0, 0.0)?
}
"#;

const BLOOD_MUTATE_SCRIPT: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let kind = baku.arg_u32("kind", 0u32)
    let op = baku.arg_str("op", "difference")
    if kind == 0u32 {
        let _ = s.object("Base")?.boolean(op, s.object("Cutter")?)?
    }
    if kind == 2u32 {
        let _ = s.object("Base")?.boolean_op(baku.BooleanOp.Union, s.object("Cutter")?)?
    }
    if kind == 3u32 {
        let _ = s.object("Base")?.boolean_op(baku.BooleanOp.Intersect, s.object("Cutter")?)?
    }
    if kind == 4u32 {
        let _ = s.object("Base")?.boolean_op(baku.BooleanOp.Diff, s.object("Cutter")?)?
    }
    if kind == 5u32 {
        let _ = s.object("Base")?.boolean("union", s.object("Base")?)?
    }
}
"#;

#[test]
fn t07d_s06_blood_obj_boolean_semantics() {
    let prop = "P-BB-07D-S06-6";
    let sb = Sandbox::new("t07-s06-6").expect("sandbox");
    reset_scene(&sb, "s", prop);

    let setup = |dx: f64| {
        run_blood(
            &sb,
            "s",
            BLOOD_SETUP_SCRIPT,
            true,
            &[arg_f("dx", dx)],
            prop,
        );
    };
    let mutate = |kind: u32, op: &str| {
        run_blood(
            &sb,
            "s",
            BLOOD_MUTATE_SCRIPT,
            false,
            &[arg_u("kind", kind), arg_s("op", op)],
            prop,
        );
    };
    let cutter_hidden = |want_hidden: bool, what: &str| {
        let cut = inspect_object(&sb, "s", "Cutter", prop);
        assert_eq!(
            cut["hide_viewport"].as_bool(),
            Some(want_hidden),
            "{prop}: {what}: Cutter hide_viewport in {cut}"
        );
        assert_eq!(
            cut["hide_render"].as_bool(),
            Some(want_hidden),
            "{prop}: {what}: Cutter hide_render in {cut}"
        );
    };

    // String "difference" via Obj.boolean.
    setup(1.75);
    mutate(0, "difference");
    let base = inspect_mesh(&sb, "s", "Base", prop);
    assert_closed_inspect(prop, "Blood difference", &base);
    assert_eq!(base["connected_components"].as_u64(), Some(1));
    assert_eq!(base["genus"].as_u64(), Some(0));
    near(
        prop,
        "Blood difference volume",
        json_num(&base["signed_volume"]),
        7.25,
        2e-3,
    );
    bounds_near_inspect(
        prop,
        "Blood difference",
        &base,
        [0.0, 1.0, -1.0],
        [2.0, 3.0, 1.0],
        2e-3,
    );
    assert_euler(prop, "Blood difference", &base);
    assert_object_transform(&sb, "s", "Base", [1.0, 2.0, 0.0], prop);
    cutter_hidden(true, "after difference");
    let cut_mesh = inspect_mesh(&sb, "s", "Cutter", prop);
    near(
        prop,
        "Cutter volume preserved",
        json_num(&cut_mesh["signed_volume"]),
        1.0,
        1e-4,
    );
    assert_closed_inspect(prop, "Cutter", &cut_mesh);

    // Hidden cutter remains usable as a named base operand through RPC mesh.boolean.
    let hidden_union = boolean_op(
        &sb,
        "s",
        "union",
        json!("Cutter"),
        box_operand([1.0, 1.0, 1.0], [1.75, 2.0, 0.0]),
        "HiddenUnion",
        prop,
    );
    assert_eq!(hidden_union["object"].as_str(), Some("HiddenUnion"));
    assert_closed_inspect(prop, "hidden union", &hidden_union);
    assert_eq!(hidden_union["connected_components"].as_u64(), Some(1));
    assert_eq!(hidden_union["genus"].as_u64(), Some(0));
    near(
        prop,
        "hidden union volume",
        json_num(&hidden_union["signed_volume"]),
        1.0,
        1e-3,
    );
    cutter_hidden(true, "after RPC hidden union");

    // String "union".
    setup(1.75);
    mutate(0, "union");
    let base = inspect_mesh(&sb, "s", "Base", prop);
    assert_closed_inspect(prop, "Blood string union", &base);
    assert_eq!(base["connected_components"].as_u64(), Some(1));
    assert_eq!(base["genus"].as_u64(), Some(0));
    near(
        prop,
        "Blood string union volume",
        json_num(&base["signed_volume"]),
        8.25,
        2e-3,
    );
    bounds_near_inspect(
        prop,
        "Blood string union",
        &base,
        [0.0, 1.0, -1.0],
        [2.25, 3.0, 1.0],
        2e-3,
    );
    cutter_hidden(true, "after string union");

    // BooleanOp.Union.
    setup(1.75);
    mutate(2, "difference");
    let base = inspect_mesh(&sb, "s", "Base", prop);
    assert_closed_inspect(prop, "Blood boolean_op union", &base);
    assert_eq!(base["connected_components"].as_u64(), Some(1));
    assert_eq!(base["genus"].as_u64(), Some(0));
    near(
        prop,
        "Blood boolean_op union volume",
        json_num(&base["signed_volume"]),
        8.25,
        2e-3,
    );
    cutter_hidden(true, "after boolean_op union");

    // BooleanOp.Intersect.
    setup(1.75);
    mutate(3, "difference");
    let base = inspect_mesh(&sb, "s", "Base", prop);
    assert_closed_inspect(prop, "Blood boolean_op intersect", &base);
    assert_eq!(base["connected_components"].as_u64(), Some(1));
    assert_eq!(base["genus"].as_u64(), Some(0));
    near(
        prop,
        "Blood boolean_op intersect volume",
        json_num(&base["signed_volume"]),
        0.75,
        2e-3,
    );
    bounds_near_inspect(
        prop,
        "Blood boolean_op intersect",
        &base,
        [1.25, 1.5, -0.5],
        [2.0, 2.5, 0.5],
        2e-3,
    );
    cutter_hidden(true, "after boolean_op intersect");

    // BooleanOp.Diff.
    setup(1.75);
    mutate(4, "difference");
    let base = inspect_mesh(&sb, "s", "Base", prop);
    assert_closed_inspect(prop, "Blood boolean_op diff", &base);
    assert_eq!(base["connected_components"].as_u64(), Some(1));
    assert_eq!(base["genus"].as_u64(), Some(0));
    near(
        prop,
        "Blood boolean_op diff volume",
        json_num(&base["signed_volume"]),
        7.25,
        2e-3,
    );
    cutter_hidden(true, "after boolean_op diff");

    // Invalid operation string rolls back cleanly.
    setup(1.75);
    let _ = run_blood_err(
        &sb,
        "s",
        BLOOD_MUTATE_SCRIPT,
        false,
        &[arg_u("kind", 0), arg_s("op", "xor")],
        prop,
    );
    let base = inspect_mesh(&sb, "s", "Base", prop);
    assert_closed_inspect(prop, "xor rollback", &base);
    near(
        prop,
        "xor rollback volume",
        json_num(&base["signed_volume"]),
        8.0,
        1e-4,
    );
    cutter_hidden(false, "after xor error");
    let cut_mesh = inspect_mesh(&sb, "s", "Cutter", prop);
    near(
        prop,
        "xor rollback cutter volume",
        json_num(&cut_mesh["signed_volume"]),
        1.0,
        1e-4,
    );

    // Self cutter rolls back cleanly.
    setup(1.75);
    let _ = run_blood_err(
        &sb,
        "s",
        BLOOD_MUTATE_SCRIPT,
        false,
        &[arg_u("kind", 5), arg_s("op", "union")],
        prop,
    );
    let base = inspect_mesh(&sb, "s", "Base", prop);
    assert_closed_inspect(prop, "self-cutter rollback", &base);
    near(
        prop,
        "self-cutter rollback volume",
        json_num(&base["signed_volume"]),
        8.0,
        1e-4,
    );
    cutter_hidden(false, "after self-cutter error");
    let cut_mesh = inspect_mesh(&sb, "s", "Cutter", prop);
    near(
        prop,
        "self-cutter rollback cutter volume",
        json_num(&cut_mesh["signed_volume"]),
        1.0,
        1e-4,
    );
}