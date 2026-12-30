//! T06 deep submodule S06: world-bound AABBs, spatial clearance/section,
//! scene.overlaps on sheared hierarchies, camera.project and camera.fit.

use crate::common::{
    arg_f, dmat4_near, dist3, json_mat4_row_major, json_num, json_vec3, local_trs_dmat4, near,
    rpc_err_code, rpc_ok, run_blood, vec3_near, world_aabb_dmat4,
};
use ba_tear_bb::{Sandbox, bb_property};
use glam::{DMat4, DVec3};
use serde_json::{Value, json};
use tear_pbt::prelude::*;

type Trs = ([f64; 3], [f64; 3], [f64; 3]);

// ---------------------------------------------------------------------------
// Shared helpers
// ---------------------------------------------------------------------------

fn reset_size(sb: &Sandbox, session: &str, width: u32, height: u32, prop: &str) {
    let _ = rpc_ok(
        sb,
        session,
        "session.reset",
        json!({"width": width, "height": height}),
        prop,
    );
}

fn push_trs(out: &mut Vec<(String, String)>, prefix: &str, t: Trs) {
    for (i, v) in t.0.iter().enumerate() {
        out.push(arg_f(&format!("{prefix}{i}"), *v));
    }
    for (i, v) in t.1.iter().enumerate() {
        out.push(arg_f(&format!("{prefix}{}", i + 3), *v));
    }
    for (i, v) in t.2.iter().enumerate() {
        out.push(arg_f(&format!("{prefix}{}", i + 6), *v));
    }
}

fn push_bounds_args(out: &mut Vec<(String, String)>, prefix: &str, lo: [f64; 3], hi: [f64; 3]) {
    for (i, v) in lo.iter().enumerate() {
        out.push(arg_f(&format!("{prefix}{i}"), *v));
    }
    for (i, v) in hi.iter().enumerate() {
        out.push(arg_f(&format!("{prefix}{}", i + 3), *v));
    }
}

fn trs_f32(loc: (f32, f32, f32), rot: (f32, f32, f32), scale: (f32, f32, f32)) -> Trs {
    (
        [f64::from(loc.0), f64::from(loc.1), f64::from(loc.2)],
        [f64::from(rot.0), f64::from(rot.1), f64::from(rot.2)],
        [f64::from(scale.0), f64::from(scale.1), f64::from(scale.2)],
    )
}

fn aabb_union(
    a: ([f64; 3], [f64; 3]),
    b: ([f64; 3], [f64; 3]),
) -> ([f64; 3], [f64; 3]) {
    let lo = [
        a.0[0].min(b.0[0]),
        a.0[1].min(b.0[1]),
        a.0[2].min(b.0[2]),
    ];
    let hi = [
        a.1[0].max(b.1[0]),
        a.1[1].max(b.1[1]),
        a.1[2].max(b.1[2]),
    ];
    (lo, hi)
}

fn bbox_near(prop: &str, what: &str, bbox: &Value, lo: [f64; 3], hi: [f64; 3], tol: f64) {
    vec3_near(prop, &format!("{what} min"), json_vec3(&bbox["min"]), lo, tol);
    vec3_near(prop, &format!("{what} max"), json_vec3(&bbox["max"]), hi, tol);
}

fn near4(prop: &str, what: &str, value: &Value, want: [f64; 4], tol: f64) {
    let items = value
        .as_array()
        .unwrap_or_else(|| panic!("{prop}: {what}: expected [4], got {value}"));
    assert_eq!(items.len(), 4, "{prop}: {what}: expected 4 items: {value}");
    for (i, (got, expected)) in items.iter().zip(want).enumerate() {
        near(prop, &format!("{what}[{i}]"), json_num(got), expected, tol);
    }
}

fn assert_keys(prop: &str, what: &str, value: &Value, expected: &[&str]) {
    let obj = value
        .as_object()
        .unwrap_or_else(|| panic!("{prop}: {what}: expected JSON object, got {value}"));
    let mut got: Vec<&str> = obj.keys().map(String::as_str).collect();
    let mut want: Vec<&str> = expected.to_vec();
    got.sort_unstable();
    want.sort_unstable();
    assert_eq!(got, want, "{prop}: {what}: unexpected keys in {value}");
}

fn assert_required_keys(prop: &str, what: &str, value: &Value, expected: &[&str]) {
    let obj = value
        .as_object()
        .unwrap_or_else(|| panic!("{prop}: {what}: expected JSON object, got {value}"));
    for key in expected {
        assert!(
            obj.contains_key(*key),
            "{prop}: {what}: missing key {key} in {value}"
        );
    }
    for key in ["queue_wait_ms", "eval_ms", "exec_ms"] {
        if let Some(ms) = obj.get(key).and_then(Value::as_f64) {
            assert!(
                ms.is_finite() && ms >= 0.0,
                "{prop}: {what}: invalid {key}={ms} in {value}"
            );
        }
    }
}

fn string_list(value: &Value) -> Vec<String> {
    value
        .as_array()
        .map(|items| {
            items
                .iter()
                .filter_map(Value::as_str)
                .map(str::to_owned)
                .collect()
        })
        .unwrap_or_default()
}

// ---------------------------------------------------------------------------
// P-BB-06D-S06-1: world AABBs (Blood bounds + CLI evaluated bounds)
// ---------------------------------------------------------------------------

const BOUNDS_SCRIPT: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let p0 = baku.arg_f32("p0", 0.0)
    let p1 = baku.arg_f32("p1", 0.0)
    let p2 = baku.arg_f32("p2", 0.0)
    let p3 = baku.arg_f32("p3", 0.0)
    let p4 = baku.arg_f32("p4", 0.0)
    let p5 = baku.arg_f32("p5", 0.0)
    let p6 = baku.arg_f32("p6", 1.0)
    let p7 = baku.arg_f32("p7", 1.0)
    let p8 = baku.arg_f32("p8", 1.0)
    let c0 = baku.arg_f32("c0", 0.0)
    let c1 = baku.arg_f32("c1", 0.0)
    let c2 = baku.arg_f32("c2", 0.0)
    let c3 = baku.arg_f32("c3", 0.0)
    let c4 = baku.arg_f32("c4", 0.0)
    let c5 = baku.arg_f32("c5", 0.0)
    let c6 = baku.arg_f32("c6", 1.0)
    let c7 = baku.arg_f32("c7", 1.0)
    let c8 = baku.arg_f32("c8", 1.0)
    let ex0 = baku.arg_f32("ex0", 0.0)
    let ex1 = baku.arg_f32("ex1", 0.0)
    let ex2 = baku.arg_f32("ex2", 0.0)
    let ex3 = baku.arg_f32("ex3", 0.0)
    let ex4 = baku.arg_f32("ex4", 0.0)
    let ex5 = baku.arg_f32("ex5", 0.0)
    let py0 = baku.arg_f32("py0", 0.0)
    let py1 = baku.arg_f32("py1", 0.0)
    let py2 = baku.arg_f32("py2", 0.0)
    let py3 = baku.arg_f32("py3", 0.0)
    let py4 = baku.arg_f32("py4", 0.0)
    let py5 = baku.arg_f32("py5", 0.0)
    let ux0 = baku.arg_f32("ux0", 0.0)
    let ux1 = baku.arg_f32("ux1", 0.0)
    let ux2 = baku.arg_f32("ux2", 0.0)
    let ux3 = baku.arg_f32("ux3", 0.0)
    let ux4 = baku.arg_f32("ux4", 0.0)
    let ux5 = baku.arg_f32("ux5", 0.0)
    let p = s.box("P", 2.0, 2.0, 2.0)?.at(p0, p1, p2)?.rot(p3, p4, p5)?.scale(p6, p7, p8)?
    let c = s.box("C", 1.0, 1.0, 1.0)?.at(c0, c1, c2)?.rot(c3, c4, c5)?.scale(c6, c7, c8)?
    let _ = c.parent(p)?
    let mesh = s.mesh("M", [0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 3.0], [0u32, 1u32, 2u32, 0u32, 1u32, 3u32, 0u32, 2u32, 3u32, 1u32, 2u32, 3u32])?
    let m = s.box("Mod", 1.0, 1.0, 1.0)?.add_modifier("Solid", baku.ModifierSpec { kind: baku.ModifierKind.Solidify, param0: 0.5 })?
    let h = s.box("H", 1.0, 1.0, 1.0)?.at(10.0, 10.0, 10.0)?.set_hidden(true)?
    let cam = s.add_camera("Cam", baku.camera(50.0).at(0.0, 5.0, 0.0).look_at(0.0, 0.0, 0.0))?
    let light = s.light(baku.point(100.0, 0.1).at(0.0, 5.0, 0.0))?
    s.frame(0u32)?
    let cb = c.bounds()?
    assert cb.min[0] > ex0 - 0.004 && cb.min[0] < ex0 + 0.004
    assert cb.min[1] > ex1 - 0.004 && cb.min[1] < ex1 + 0.004
    assert cb.min[2] > ex2 - 0.004 && cb.min[2] < ex2 + 0.004
    assert cb.max[0] > ex3 - 0.004 && cb.max[0] < ex3 + 0.004
    assert cb.max[1] > ex4 - 0.004 && cb.max[1] < ex4 + 0.004
    assert cb.max[2] > ex5 - 0.004 && cb.max[2] < ex5 + 0.004
    let ce = c.bounds_evaluated()?
    assert ce.min[0] > ex0 - 0.004 && ce.min[0] < ex0 + 0.004
    assert ce.min[1] > ex1 - 0.004 && ce.min[1] < ex1 + 0.004
    assert ce.min[2] > ex2 - 0.004 && ce.min[2] < ex2 + 0.004
    assert ce.max[0] > ex3 - 0.004 && ce.max[0] < ex3 + 0.004
    assert ce.max[1] > ex4 - 0.004 && ce.max[1] < ex4 + 0.004
    assert ce.max[2] > ex5 - 0.004 && ce.max[2] < ex5 + 0.004
    let co = s.object_bounds(c)?
    assert co.min[0] > cb.min[0] - 0.00001 && co.min[0] < cb.min[0] + 0.00001
    assert co.min[1] > cb.min[1] - 0.00001 && co.min[1] < cb.min[1] + 0.00001
    assert co.min[2] > cb.min[2] - 0.00001 && co.min[2] < cb.min[2] + 0.00001
    assert co.max[0] > cb.max[0] - 0.00001 && co.max[0] < cb.max[0] + 0.00001
    assert co.max[1] > cb.max[1] - 0.00001 && co.max[1] < cb.max[1] + 0.00001
    assert co.max[2] > cb.max[2] - 0.00001 && co.max[2] < cb.max[2] + 0.00001
    let pb = p.bounds()?
    assert pb.min[0] > py0 - 0.004 && pb.min[0] < py0 + 0.004
    assert pb.min[1] > py1 - 0.004 && pb.min[1] < py1 + 0.004
    assert pb.min[2] > py2 - 0.004 && pb.min[2] < py2 + 0.004
    assert pb.max[0] > py3 - 0.004 && pb.max[0] < py3 + 0.004
    assert pb.max[1] > py4 - 0.004 && pb.max[1] < py4 + 0.004
    assert pb.max[2] > py5 - 0.004 && pb.max[2] < py5 + 0.004
    let mb = m.bounds()?
    assert mb.min[0] > -0.504 && mb.min[0] < -0.496
    assert mb.min[1] > -0.504 && mb.min[1] < -0.496
    assert mb.min[2] > -0.504 && mb.min[2] < -0.496
    assert mb.max[0] > 0.496 && mb.max[0] < 0.504
    assert mb.max[1] > 0.496 && mb.max[1] < 0.504
    assert mb.max[2] > 0.496 && mb.max[2] < 0.504
    let me = m.bounds_evaluated()?
    assert me.min[0] > -0.6483 && me.min[0] < -0.6403
    assert me.min[1] > -0.6483 && me.min[1] < -0.6403
    assert me.min[2] > -0.6483 && me.min[2] < -0.6403
    assert me.max[0] > 0.6403 && me.max[0] < 0.6483
    assert me.max[1] > 0.6403 && me.max[1] < 0.6483
    assert me.max[2] > 0.6403 && me.max[2] < 0.6483
    let mm = mesh.bounds()?
    assert mm.min[0] > -0.004 && mm.min[0] < 0.004
    assert mm.min[1] > -0.004 && mm.min[1] < 0.004
    assert mm.min[2] > -0.004 && mm.min[2] < 0.004
    assert mm.max[0] > 1.996 && mm.max[0] < 2.004
    assert mm.max[1] > 0.996 && mm.max[1] < 1.004
    assert mm.max[2] > 2.996 && mm.max[2] < 3.004
    let hb = h.bounds()?
    assert hb.min[0] > 9.496 && hb.min[0] < 9.504
    assert hb.min[1] > 9.496 && hb.min[1] < 9.504
    assert hb.min[2] > 9.496 && hb.min[2] < 9.504
    assert hb.max[0] > 10.496 && hb.max[0] < 10.504
    assert hb.max[1] > 10.496 && hb.max[1] < 10.504
    assert hb.max[2] > 10.496 && hb.max[2] < 10.504
    let cam_obj = cam.as_obj()?
    let cam_b = cam_obj.bounds()?
    assert cam_b.min[0] > -0.004 && cam_b.min[0] < 0.004 && cam_b.max[0] > -0.004 && cam_b.max[0] < 0.004
    assert cam_b.min[1] > 4.996 && cam_b.min[1] < 5.004 && cam_b.max[1] > 4.996 && cam_b.max[1] < 5.004
    assert cam_b.min[2] > -0.004 && cam_b.min[2] < 0.004 && cam_b.max[2] > -0.004 && cam_b.max[2] < 0.004
    let light_obj = light.as_obj()?
    let light_b = light_obj.bounds()?
    assert light_b.min[0] > -0.004 && light_b.min[0] < 0.004 && light_b.max[0] > -0.004 && light_b.max[0] < 0.004
    assert light_b.min[1] > 4.996 && light_b.min[1] < 5.004 && light_b.max[1] > 4.996 && light_b.max[1] < 5.004
    assert light_b.min[2] > -0.004 && light_b.min[2] < 0.004 && light_b.max[2] > -0.004 && light_b.max[2] < 0.004
    let info = s.scene_info()?
    let bounds_ok = match info.bounds {
        .Some { value: b } => b.min[0] > ux0 - 0.004 && b.min[0] < ux0 + 0.004 && b.min[1] > ux1 - 0.004 && b.min[1] < ux1 + 0.004 && b.min[2] > ux2 - 0.004 && b.min[2] < ux2 + 0.004 && b.max[0] > ux3 - 0.004 && b.max[0] < ux3 + 0.004 && b.max[1] > ux4 - 0.004 && b.max[1] < ux4 + 0.004 && b.max[2] > ux5 - 0.004 && b.max[2] < ux5 + 0.004,
        .None => false,
    }
    assert bounds_ok
    assert info.mesh_count == 5u32
    assert info.camera_count == 1u32
    assert info.light_count == 1u32
}
"#;

const BOUNDS_EMPTY_SCRIPT: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let _ = s.box("H", 1.0, 1.0, 1.0)?.at(10.0, 10.0, 10.0)?.set_hidden(true)?
    let _ = s.add_camera("Cam", baku.camera(50.0).at(0.0, 5.0, 0.0).look_at(0.0, 0.0, 0.0))?
    s.frame(0u32)?
    let info = s.scene_info()?
    let none_ok = match info.bounds {
        .Some { value: b } => b.min[0] > 1000000.0,
        .None => true,
    }
    assert none_ok
    assert info.mesh_count == 1u32
    assert info.camera_count == 1u32
}
"#;

fn non_orthogonality(world: &DMat4) -> f64 {
    let cols = world.to_cols_array_2d();
    let c0 = DVec3::new(cols[0][0], cols[0][1], cols[0][2]).normalize();
    let c1 = DVec3::new(cols[1][0], cols[1][1], cols[1][2]).normalize();
    c0.dot(c1).abs()
}

fn bounds_case(sb: &Sandbox, session: &str, prop: &str, parent: Trs, child: Trs) {
    let wp = local_trs_dmat4(parent.0, parent.1, parent.2);
    let wc = wp * local_trs_dmat4(child.0, child.1, child.2);
    let (plo, phi) = world_aabb_dmat4([-1.0; 3], [1.0; 3], &wp);
    let (clo, chi) = world_aabb_dmat4([-0.5; 3], [0.5; 3], &wc);
    let mesh_box = ([0.0, 0.0, 0.0], [2.0, 1.0, 3.0]);
    let mod_base = ([-0.5; 3], [0.5; 3]);
    let (ulo, uhi) = aabb_union(
        aabb_union((plo, phi), (clo, chi)),
        aabb_union(mesh_box, mod_base),
    );

    let mut args = Vec::new();
    push_trs(&mut args, "p", parent);
    push_trs(&mut args, "c", child);
    push_bounds_args(&mut args, "ex", clo, chi);
    push_bounds_args(&mut args, "py", plo, phi);
    push_bounds_args(&mut args, "ux", ulo, uhi);
    let _ = run_blood(sb, session, BOUNDS_SCRIPT, true, &args, prop);

    let inspected = rpc_ok(
        sb,
        session,
        "scene.object_inspect",
        json!({"objects": ["P", "C", "M", "Mod", "Cam"], "frames": [0]}),
        prop,
    );
    let rows = &inspected["frames"][0]["objects"];
    let mod_half = 0.5 + 0.25 / 3.0_f64.sqrt();
    let expected: [(&str, [f64; 3], [f64; 3]); 4] = [
        ("P", plo, phi),
        ("C", clo, chi),
        ("M", [0.0, 0.0, 0.0], [2.0, 1.0, 3.0]),
        ("Mod", [-mod_half; 3], [mod_half; 3]),
    ];
    for (name, lo, hi) in expected {
        let row = crate::common::find_object(rows, name);
        bbox_near(
            prop,
            &format!("object_inspect {name} world_bbox"),
            &row["world_bbox"],
            lo,
            hi,
            2e-3,
        );
    }
    let cam_row = crate::common::find_object(rows, "Cam");
    assert!(
        cam_row["world_bbox"].is_null(),
        "{prop}: camera row world_bbox should be null: {cam_row}"
    );
}

#[test]
fn t06d_s06_01_blood_bounds_sheared_modifier_origin_pbt() {
    let prop = "P-BB-06D-S06-1";
    let sb = Sandbox::new("t06-s06-bounds").expect("sandbox");
    let session = "s";

    bb_property(
        prop,
        6,
        gens::tuple((
            gens::tuple((
                gens::tuple((
                    gens::f32_range(-1.0..=1.0),
                    gens::f32_range(-1.0..=1.0),
                    gens::f32_range(-1.0..=1.0),
                )),
                gens::tuple((
                    gens::f32_range(-1.0..=1.0),
                    gens::f32_range(-1.0..=1.0),
                    gens::f32_range(-1.0..=1.0),
                )),
                gens::tuple((
                    gens::f32_range(0.5..=2.0),
                    gens::f32_range(0.5..=2.0),
                    gens::f32_range(0.5..=2.0),
                )),
            )),
            gens::tuple((
                gens::tuple((
                    gens::f32_range(-1.0..=1.0),
                    gens::f32_range(-1.0..=1.0),
                    gens::f32_range(-1.0..=1.0),
                )),
                gens::tuple((
                    gens::f32_range(-1.0..=1.0),
                    gens::f32_range(-1.0..=1.0),
                    gens::f32_range(-1.0..=1.0),
                )),
                gens::tuple((
                    gens::f32_range(0.5..=2.0),
                    gens::f32_range(0.5..=2.0),
                    gens::f32_range(0.5..=2.0),
                )),
            )),
        )),
        |_cx, (p, c)| {
            let parent = trs_f32(p.0, p.1, p.2);
            let child = trs_f32(c.0, c.1, c.2);
            bounds_case(&sb, session, prop, parent, child);
        },
    )
    .check();

    let sheared_parent: Trs = (
        [0.0, 0.0, 0.0],
        [0.3, -0.2, 0.5],
        [2.0, 0.5, 1.0],
    );
    let sheared_child: Trs = (
        [0.1, 0.2, 0.3],
        [0.7, 0.1, -0.4],
        [1.0, 1.0, 1.0],
    );
    let wc = local_trs_dmat4(sheared_parent.0, sheared_parent.1, sheared_parent.2)
        * local_trs_dmat4(sheared_child.0, sheared_child.1, sheared_child.2);
    assert!(
        non_orthogonality(&wc) > 0.1,
        "{prop}: deterministic child world matrix must be sheared, got {}",
        non_orthogonality(&wc)
    );
    bounds_case(&sb, session, prop, sheared_parent, sheared_child);
    bounds_case(
        &sb,
        session,
        prop,
        ([0.4, -0.3, 0.2], [0.0, 0.0, 1.1], [0.7, 1.8, 0.9]),
        ([-0.2, 0.3, -0.1], [0.2, 0.6, -0.5], [1.4, 0.6, 1.2]),
    );

    // CLI include_bounds consistency on the populated scene.
    let bounded = rpc_ok(
        &sb,
        session,
        "scene.inspect",
        json!({"include_bounds": true}),
        prop,
    );
    let rows = &bounded["objects"];
    let mod_row = crate::common::find_object(rows, "Mod");
    let mod_half = 0.5 + 0.25 / 3.0_f64.sqrt();
    bbox_near(
        prop,
        "inspect Mod world_bbox",
        &mod_row["world_bbox"],
        [-mod_half; 3],
        [mod_half; 3],
        2e-3,
    );
    let cam_row = crate::common::find_object(rows, "Cam");
    assert!(
        cam_row.get("world_bbox").is_none(),
        "{prop}: camera row must omit world_bbox in include_bounds: {cam_row}"
    );
    let light_row = rows
        .as_array()
        .unwrap_or_else(|| panic!("{prop}: inspect rows missing: {bounded}"))
        .iter()
        .find(|row| row["type"] == json!("LIGHT"))
        .unwrap_or_else(|| panic!("{prop}: light row missing: {bounded}"));
    assert!(
        light_row.get("world_bbox").is_none(),
        "{prop}: light row must omit world_bbox in include_bounds: {light_row}"
    );

    let detail = rpc_ok(
        &sb,
        session,
        "scene.object_inspect",
        json!({"name": "Cam"}),
        prop,
    );
    assert_eq!(detail["type"], json!("CAMERA"), "{prop}: Cam detail type");
    bbox_near(
        prop,
        "Cam detail point bbox",
        &detail["world_bbox"],
        [0.0, 5.0, 0.0],
        [0.0, 5.0, 0.0],
        1e-3,
    );

    let _ = run_blood(&sb, session, BOUNDS_EMPTY_SCRIPT, true, &[], prop);
}

// ---------------------------------------------------------------------------
// P-BB-06D-S06-2: spatial.clearance batch, frames, thresholds, symmetry, errors
// ---------------------------------------------------------------------------

const CLEARANCE_SCRIPT: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let _ = s.box("A", 1.0, 1.0, 1.0)?
    let _ = s.box("C", 1.0, 1.0, 1.0)?.at(0.0, 1.004, 0.0)?
    let _ = s.box("B", 1.0, 1.0, 1.0)?.key_loc(0u32, 2.5, 0.0, 0.0)?.key_loc(5u32, 1.0004, 0.0, 0.0)?.key_loc(10u32, 0.8, 0.0, 0.0)?
    s.frame(0u32)?
}
"#;

#[test]
fn t06d_s06_02_clearance_batch_frames_thresholds_e2e() {
    let prop = "P-BB-06D-S06-2";
    let sb = Sandbox::new("t06-s06-clearance").expect("sandbox");
    let session = "s";
    let _ = run_blood(&sb, session, CLEARANCE_SCRIPT, true, &[], prop);

    let batch = rpc_ok(
        &sb,
        session,
        "spatial.clearance",
        json!({
            "pairs": [{"a": "A", "b": "B"}, ["A", "C"]],
            "frames": [0, 5, 10],
        }),
        prop,
    );
    assert_required_keys(
        prop,
        "batch keys",
        &batch,
        &[
            "pairs",
            "gpu",
            "worst_frame",
            "worst_pair",
            "worst_state",
            "min_distance_mm",
            "failing_frames",
            "results",
        ],
    );
    assert_eq!(
        batch["pairs"],
        json!([["A", "B"], ["A", "C"]]),
        "{prop}: pair echo"
    );
    assert_eq!(batch["gpu"], json!([]), "{prop}: gpu must be empty");
    assert_eq!(batch["worst_frame"], json!(10), "{prop}: worst_frame");
    assert_eq!(batch["worst_pair"], json!(0), "{prop}: worst_pair");
    assert_eq!(
        batch["worst_state"],
        json!("INTERSECTING"),
        "{prop}: worst_state"
    );
    near(
        prop,
        "batch min_distance_mm",
        json_num(&batch["min_distance_mm"]),
        0.0,
        1e-9,
    );
    assert_eq!(
        batch["failing_frames"],
        json!([10]),
        "{prop}: failing_frames"
    );

    let rows = batch["results"]
        .as_array()
        .unwrap_or_else(|| panic!("{prop}: results missing: {batch}"));
    assert_eq!(rows.len(), 6, "{prop}: batch row count");
    let expected = [
        (0i64, 0i64, "DISJOINT", 1500.0_f64, 1500.0_f64),
        (0, 1, "NEAR_GAP", 4.0, 4.0),
        (5, 0, "CONTACT", 0.4, 0.4),
        (5, 1, "NEAR_GAP", 4.0, 4.0),
        (10, 0, "INTERSECTING", 0.0, -200.0),
        (10, 1, "NEAR_GAP", 4.0, 4.0),
    ];
    for (row, (frame, pair, state, gap, signed)) in rows.iter().zip(expected) {
        assert_keys(
            prop,
            "batch row keys",
            row,
            &["frame", "pair", "state", "gap_mm", "signed_distance_mm"],
        );
        assert_eq!(row["frame"], json!(frame), "{prop}: row frame");
        assert_eq!(row["pair"], json!(pair), "{prop}: row pair");
        assert_eq!(row["state"], json!(state), "{prop}: row state");
        near(prop, "row gap_mm", json_num(&row["gap_mm"]), gap, 0.1);
        near(
            prop,
            "row signed_distance_mm",
            json_num(&row["signed_distance_mm"]),
            signed,
            0.1,
        );
    }
    assert_eq!(rows[4]["gap_mm"], json!(0.0), "{prop}: intersecting gap 0");

    let single_frame = rpc_ok(
        &sb,
        session,
        "spatial.clearance",
        json!({
            "pairs": [{"a": "A", "b": "B"}, ["A", "C"]],
            "frames": [0],
        }),
        prop,
    );
    assert_eq!(
        single_frame["results"].as_array().map(Vec::len),
        Some(2),
        "{prop}: frame-0 results"
    );
    assert_eq!(
        single_frame["worst_pair"],
        json!(1),
        "{prop}: frame-0 worst_pair"
    );
    assert_eq!(
        single_frame["worst_frame"],
        json!(0),
        "{prop}: frame-0 worst_frame"
    );
    assert_eq!(
        single_frame["worst_state"],
        json!("NEAR_GAP"),
        "{prop}: frame-0 worst_state"
    );
    near(
        prop,
        "frame-0 min_distance_mm",
        json_num(&single_frame["min_distance_mm"]),
        4.0,
        0.05,
    );
    assert_eq!(
        single_frame["failing_frames"],
        json!([]),
        "{prop}: frame-0 failing_frames"
    );

    let single = rpc_ok(
        &sb,
        session,
        "spatial.clearance",
        json!({"a": "A", "b": "C"}),
        prop,
    );
    assert_required_keys(
        prop,
        "single keys",
        &single,
        &[
            "a",
            "b",
            "state",
            "gap_mm",
            "signed_distance_mm",
            "closest_a",
            "closest_b",
        ],
    );
    assert_eq!(single["state"], json!("NEAR_GAP"), "{prop}: single state");
    near(prop, "single gap_mm", json_num(&single["gap_mm"]), 4.0, 0.05);
    near(
        prop,
        "single signed_distance_mm",
        json_num(&single["signed_distance_mm"]),
        4.0,
        0.05,
    );
    let ca = json_vec3(&single["closest_a"]);
    let cb = json_vec3(&single["closest_b"]);
    let witness_mm = dist3(ca, cb) * 1000.0;
    near(
        prop,
        "witness separation mm",
        witness_mm,
        json_num(&single["gap_mm"]),
        0.05,
    );

    let swapped = rpc_ok(
        &sb,
        session,
        "spatial.clearance",
        json!({"a": "C", "b": "A"}),
        prop,
    );
    assert_eq!(
        swapped["state"],
        single["state"],
        "{prop}: swapped state must match"
    );
    near(
        prop,
        "swapped gap_mm",
        json_num(&swapped["gap_mm"]),
        json_num(&single["gap_mm"]),
        1e-4,
    );
    near(
        prop,
        "swapped signed_distance_mm",
        json_num(&swapped["signed_distance_mm"]),
        json_num(&single["signed_distance_mm"]),
        1e-4,
    );
    vec3_near(
        prop,
        "swapped closest_a == closest_b",
        json_vec3(&swapped["closest_a"]),
        cb,
        2e-5,
    );
    vec3_near(
        prop,
        "swapped closest_b == closest_a",
        json_vec3(&swapped["closest_b"]),
        ca,
        2e-5,
    );

    let disjoint = rpc_ok(
        &sb,
        session,
        "spatial.clearance",
        json!({
            "a": "A",
            "b": "C",
            "contact_mm": 0.5,
            "near_gap_mm": 3.9,
        }),
        prop,
    );
    assert_eq!(
        disjoint["state"],
        json!("DISJOINT"),
        "{prop}: near_gap override must classify DISJOINT"
    );
    near(
        prop,
        "disjoint override gap_mm",
        json_num(&disjoint["gap_mm"]),
        4.0,
        0.05,
    );

    let _ = rpc_err_code(
        &sb,
        session,
        "spatial.clearance",
        json!({"a": "A", "b": "C", "contact_mm": 0.5, "near_gap_mm": 0.4}),
        "VALIDATION_ERROR",
        prop,
    );
    let _ = rpc_err_code(
        &sb,
        session,
        "spatial.clearance",
        json!({"a": "A", "b": "A"}),
        "VALIDATION_ERROR",
        prop,
    );
    let _ = rpc_err_code(
        &sb,
        session,
        "spatial.clearance",
        json!({"a": "A", "b": "Ghost"}),
        "VALIDATION_ERROR",
        prop,
    );
    let _ = rpc_err_code(
        &sb,
        session,
        "spatial.clearance",
        json!({"a": "A", "b": "B", "pairs": [["A", "B"]]}),
        "VALIDATION_ERROR",
        prop,
    );
    let _ = rpc_err_code(
        &sb,
        session,
        "spatial.clearance",
        json!({"a": "A", "b": "B", "frame": 0, "frames": [0]}),
        "VALIDATION_ERROR",
        prop,
    );
}

// ---------------------------------------------------------------------------
// P-BB-06D-S06-3: spatial.section hollow loops, plane basis, frames, errors
// ---------------------------------------------------------------------------

const SECTION_SCRIPT: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let _ = s.tube("Pipe", 1.0, 0.5, 2.0, 128u32)?
    let _ = s.box("B", 1.0, 1.0, 1.0)?.at(0.5, 0.0, 1.0)?.key_loc(0u32, 0.5, 0.0, 1.0)?.key_loc(4u32, 0.5, 0.0, 2.0)?
    let _ = s.box("R", 1.0, 1.0, 1.0)?.rot(0.0, 0.0, 0.785398)?
    let _ = s.add_camera("Cam", baku.camera(50.0).at(0.0, -5.0, 0.0).look_at(0.0, 0.0, 0.0))?
    s.frame(0u32)?
}
"#;

fn check_plane(
    prop: &str,
    what: &str,
    out: &Value,
    origin: [f64; 3],
    normal: [f64; 3],
    u: [f64; 3],
    v: [f64; 3],
) {
    vec3_near(
        prop,
        &format!("{what}.origin"),
        json_vec3(&out["plane"]["origin"]),
        origin,
        1e-6,
    );
    vec3_near(
        prop,
        &format!("{what}.normal"),
        json_vec3(&out["plane"]["normal"]),
        normal,
        1e-6,
    );
    vec3_near(
        prop,
        &format!("{what}.u"),
        json_vec3(&out["plane"]["u"]),
        u,
        1e-6,
    );
    vec3_near(
        prop,
        &format!("{what}.v"),
        json_vec3(&out["plane"]["v"]),
        v,
        1e-6,
    );
}

fn check_square_cut(prop: &str, what: &str, out: &Value, bounds: [f64; 4]) {
    assert_eq!(out["open_chains"], json!(0), "{prop}: {what}: open chains");
    let loops = out["loops"]
        .as_array()
        .unwrap_or_else(|| panic!("{prop}: {what}: loops missing: {out}"));
    assert_eq!(loops.len(), 1, "{prop}: {what}: expected one loop: {out}");
    let lp = &loops[0];
    assert_eq!(lp["kind"], json!("outer"), "{prop}: {what}: loop kind");
    assert_eq!(lp["closed"], json!(true), "{prop}: {what}: loop closed");
    near(prop, &format!("{what} area"), json_num(&out["area"]), 1.0, 1e-4);
    near(
        prop,
        &format!("{what} perimeter"),
        json_num(&out["perimeter"]),
        4.0,
        1e-4,
    );
    near(
        prop,
        &format!("{what} loop area"),
        json_num(&lp["area"]),
        1.0,
        1e-4,
    );
    near(
        prop,
        &format!("{what} loop perimeter"),
        json_num(&lp["perimeter"]),
        4.0,
        1e-4,
    );
    near4(
        prop,
        &format!("{what} bounds_2d"),
        &out["bounds_2d"],
        bounds,
        1e-4,
    );
    near4(
        prop,
        &format!("{what} loop bounds_2d"),
        &lp["bounds_2d"],
        bounds,
        1e-4,
    );
    let verts = lp["vertices"]
        .as_array()
        .unwrap_or_else(|| panic!("{prop}: {what}: loop vertices missing: {lp}"));
    assert!(verts.len() >= 4, "{prop}: {what}: loop vertices count");
}

#[test]
fn t06d_s06_03_section_hollow_plane_basis_frames_e2e() {
    let prop = "P-BB-06D-S06-3";
    let sb = Sandbox::new("t06-s06-section").expect("sandbox");
    let session = "s";
    let _ = run_blood(&sb, session, SECTION_SCRIPT, true, &[], prop);

    let pipe = rpc_ok(
        &sb,
        session,
        "spatial.section",
        json!({"object": "Pipe", "frame": 0}),
        prop,
    );
    assert_eq!(pipe["object"], json!("Pipe"), "{prop}: pipe name");
    check_plane(
        prop,
        "pipe plane",
        &pipe,
        [0.0, 0.0, 0.0],
        [0.0, 0.0, 1.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
    );
    assert_eq!(pipe["open_chains"], json!(0), "{prop}: pipe open chains");
    let ploops = pipe["loops"]
        .as_array()
        .unwrap_or_else(|| panic!("{prop}: pipe loops missing: {pipe}"));
    assert_eq!(ploops.len(), 2, "{prop}: pipe loops len: {pipe}");
    let outer = &ploops[0];
    let hole = &ploops[1];
    assert_eq!(outer["kind"], json!("outer"), "{prop}: outer kind");
    assert_eq!(outer["closed"], json!(true), "{prop}: outer closed");
    assert_eq!(hole["kind"], json!("hole"), "{prop}: hole kind");
    assert_eq!(hole["closed"], json!(true), "{prop}: hole closed");
    let outer_area = json_num(&outer["area"]);
    let hole_area = json_num(&hole["area"]);
    assert!(outer_area > 0.0, "{prop}: outer area positive");
    assert!(hole_area < 0.0, "{prop}: hole area negative");
    near(
        prop,
        "pipe outer area",
        outer_area,
        std::f64::consts::PI,
        0.01,
    );
    near(
        prop,
        "pipe hole ratio",
        hole_area.abs() / outer_area,
        0.25,
        1e-3,
    );
    let area = json_num(&pipe["area"]);
    let perimeter = json_num(&pipe["perimeter"]);
    near(prop, "pipe total area sum", area, outer_area + hole_area, 1e-4);
    near(
        prop,
        "pipe total area",
        area,
        0.75 * std::f64::consts::PI,
        0.02,
    );
    let outer_p = json_num(&outer["perimeter"]);
    let hole_p = json_num(&hole["perimeter"]);
    near(
        prop,
        "pipe perimeter sum",
        perimeter,
        outer_p + hole_p,
        1e-4,
    );
    near(
        prop,
        "pipe perimeter",
        perimeter,
        3.0 * std::f64::consts::PI,
        0.02,
    );
    near4(
        prop,
        "pipe bounds_2d",
        &pipe["bounds_2d"],
        [-1.0, -1.0, 1.0, 1.0],
        0.01,
    );
    near4(
        prop,
        "pipe outer bounds_2d",
        &outer["bounds_2d"],
        [-1.0, -1.0, 1.0, 1.0],
        0.01,
    );
    near4(
        prop,
        "pipe hole bounds_2d",
        &hole["bounds_2d"],
        [-0.5, -0.5, 0.5, 0.5],
        0.01,
    );

    let y_cut = rpc_ok(
        &sb,
        session,
        "spatial.section",
        json!({"object": "B", "axis": "y", "value": 0.0, "frame": 0}),
        prop,
    );
    check_plane(
        prop,
        "B y-cut plane",
        &y_cut,
        [0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 0.0, -1.0],
    );
    check_square_cut(prop, "B y-cut", &y_cut, [0.0, -1.5, 1.0, -0.5]);

    let x_cut = rpc_ok(
        &sb,
        session,
        "spatial.section",
        json!({"object": "B", "axis": "x", "value": 0.5, "frame": 0}),
        prop,
    );
    check_plane(
        prop,
        "B x-cut plane",
        &x_cut,
        [0.5, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
    );
    check_square_cut(prop, "B x-cut", &x_cut, [-0.5, 0.5, 0.5, 1.5]);

    let z_cut = rpc_ok(
        &sb,
        session,
        "spatial.section",
        json!({"object": "B", "axis": "z", "value": 1.0, "frame": 0}),
        prop,
    );
    check_plane(
        prop,
        "B z-cut plane",
        &z_cut,
        [0.0, 0.0, 1.0],
        [0.0, 0.0, 1.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
    );
    check_square_cut(prop, "B z-cut", &z_cut, [0.0, -0.5, 1.0, 0.5]);

    let rotated = rpc_ok(
        &sb,
        session,
        "spatial.section",
        json!({"object": "R", "axis": "z", "value": 0.0, "frame": 0}),
        prop,
    );
    let half = std::f64::consts::FRAC_1_SQRT_2;
    check_square_cut(
        prop,
        "R z-cut",
        &rotated,
        [-half, -half, half, half],
    );

    let custom = rpc_ok(
        &sb,
        session,
        "spatial.section",
        json!({
            "object": "B",
            "plane": {"origin": [0.0, 0.0, 1.0], "normal": [0.0, 0.0, 7.0]},
            "frame": 0,
        }),
        prop,
    );
    check_plane(
        prop,
        "custom plane",
        &custom,
        [0.0, 0.0, 1.0],
        [0.0, 0.0, 1.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
    );
    check_square_cut(prop, "custom plane cut", &custom, [0.0, -0.5, 1.0, 0.5]);

    let miss = rpc_ok(
        &sb,
        session,
        "spatial.section",
        json!({"object": "B", "axis": "z", "value": 1.0, "frame": 4}),
        prop,
    );
    assert_eq!(miss["area"], json!(0.0), "{prop}: frame-4 miss area");
    assert_eq!(
        miss["perimeter"],
        json!(0.0),
        "{prop}: frame-4 miss perimeter"
    );
    assert_eq!(miss["open_chains"], json!(0), "{prop}: frame-4 miss chains");
    assert_eq!(miss["loops"], json!([]), "{prop}: frame-4 miss loops");
    assert!(
        miss["bounds_2d"].is_null(),
        "{prop}: frame-4 miss bounds_2d null: {miss}"
    );
    let hit4 = rpc_ok(
        &sb,
        session,
        "spatial.section",
        json!({"object": "B", "axis": "z", "value": 1.0, "frame": 0}),
        prop,
    );
    check_square_cut(prop, "B z-cut frame 0", &hit4, [0.0, -0.5, 1.0, 0.5]);
    let insp = rpc_ok(&sb, session, "scene.inspect", json!({}), prop);
    assert_eq!(
        insp["frame_current"],
        json!(0),
        "{prop}: playhead must be restored to frame 0: {insp}"
    );

    let _ = rpc_err_code(
        &sb,
        session,
        "spatial.section",
        json!({"object": "Cam"}),
        "VALIDATION_ERROR",
        prop,
    );
    let _ = rpc_err_code(
        &sb,
        session,
        "spatial.section",
        json!({
            "object": "B",
            "axis": "z",
            "plane": {"origin": [0.0, 0.0, 0.0], "normal": [0.0, 0.0, 1.0]},
        }),
        "VALIDATION_ERROR",
        prop,
    );
    let _ = rpc_err_code(
        &sb,
        session,
        "spatial.section",
        json!({"object": "B", "plane": {"origin": [0.0, 0.0, 0.0], "normal": [0.0, 0.0, 0.0]}}),
        "VALIDATION_ERROR",
        prop,
    );
}

// ---------------------------------------------------------------------------
// P-BB-06D-S06-4: scene.overlaps AABB oracle on sheared parented siblings (PBT)
// ---------------------------------------------------------------------------

const OVERLAPS_SCRIPT: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let p0 = baku.arg_f32("p0", 0.0)
    let p1 = baku.arg_f32("p1", 0.0)
    let p2 = baku.arg_f32("p2", 0.0)
    let p3 = baku.arg_f32("p3", 0.0)
    let p4 = baku.arg_f32("p4", 0.0)
    let p5 = baku.arg_f32("p5", 0.0)
    let p6 = baku.arg_f32("p6", 1.0)
    let p7 = baku.arg_f32("p7", 1.0)
    let p8 = baku.arg_f32("p8", 1.0)
    let c0 = baku.arg_f32("c0", 0.0)
    let c1 = baku.arg_f32("c1", 0.0)
    let c2 = baku.arg_f32("c2", 0.0)
    let c3 = baku.arg_f32("c3", 0.0)
    let c4 = baku.arg_f32("c4", 0.0)
    let c5 = baku.arg_f32("c5", 0.0)
    let c6 = baku.arg_f32("c6", 1.0)
    let c7 = baku.arg_f32("c7", 1.0)
    let c8 = baku.arg_f32("c8", 1.0)
    let d0 = baku.arg_f32("d0", 0.0)
    let d1 = baku.arg_f32("d1", 0.0)
    let d2 = baku.arg_f32("d2", 0.0)
    let d3 = baku.arg_f32("d3", 0.0)
    let d4 = baku.arg_f32("d4", 0.0)
    let d5 = baku.arg_f32("d5", 0.0)
    let d6 = baku.arg_f32("d6", 1.0)
    let d7 = baku.arg_f32("d7", 1.0)
    let d8 = baku.arg_f32("d8", 1.0)
    let p = s.box("P", 1.0, 1.0, 1.0)?.at(p0, p1, p2)?.rot(p3, p4, p5)?.scale(p6, p7, p8)?
    let c1 = s.box("C1", 1.0, 1.0, 1.0)?.at(c0, c1, c2)?.rot(c3, c4, c5)?.scale(c6, c7, c8)?
    let c2 = s.box("C2", 1.0, 1.0, 1.0)?.at(d0, d1, d2)?.rot(d3, d4, d5)?.scale(d6, d7, d8)?
    let _ = c1.parent(p)?
    let _ = c2.parent(p)?
    s.frame(0u32)?
}
"#;

fn verify_overlaps(
    prop: &str,
    result: &Value,
    a: &str,
    b: &str,
    bbox_a: ([f64; 3], [f64; 3]),
    bbox_b: ([f64; 3], [f64; 3]),
) {
    assert_eq!(result["mode"], json!("aabb"), "{prop}: mode");
    assert_eq!(result["objects_checked"], json!(2), "{prop}: checked");
    assert_eq!(result["frame"], json!(0), "{prop}: frame");
    let lo = [
        bbox_a.0[0].max(bbox_b.0[0]),
        bbox_a.0[1].max(bbox_b.0[1]),
        bbox_a.0[2].max(bbox_b.0[2]),
    ];
    let hi = [
        bbox_a.1[0].min(bbox_b.1[0]),
        bbox_a.1[1].min(bbox_b.1[1]),
        bbox_a.1[2].min(bbox_b.1[2]),
    ];
    let mut dist2 = 0.0;
    let mut apart = false;
    for (&h, &l) in hi.iter().zip(&lo) {
        if h < l {
            apart = true;
            let delta = l - h;
            dist2 += delta * delta;
        }
    }
    if apart {
        assert_eq!(result["aabb_candidates"], json!(0), "{prop}: candidates");
        assert_eq!(result["overlap_count"], json!(0), "{prop}: overlap_count");
        assert_eq!(result["pairs"], json!([]), "{prop}: pairs must be empty");
        let gaps = result["gaps"]
            .as_array()
            .unwrap_or_else(|| panic!("{prop}: gaps missing: {result}"));
        assert_eq!(gaps.len(), 1, "{prop}: one gap row: {result}");
        assert_eq!(gaps[0]["a"], json!(a), "{prop}: gap a");
        assert_eq!(gaps[0]["b"], json!(b), "{prop}: gap b");
        near(
            prop,
            "gap distance",
            json_num(&gaps[0]["distance"]),
            dist2.sqrt(),
            2e-3,
        );
    } else {
        assert_eq!(result["aabb_candidates"], json!(1), "{prop}: candidates");
        assert_eq!(result["overlap_count"], json!(1), "{prop}: overlap_count");
        let pairs = result["pairs"]
            .as_array()
            .unwrap_or_else(|| panic!("{prop}: pairs missing: {result}"));
        assert_eq!(pairs.len(), 1, "{prop}: one pair row: {result}");
        let row = &pairs[0];
        assert_eq!(row["a"], json!(a), "{prop}: pair a");
        assert_eq!(row["b"], json!(b), "{prop}: pair b");
        assert!(
            row.get("intersecting_tris").is_none()
                && row.get("intersection").is_none()
                && row.get("contained").is_none(),
            "{prop}: AABB pair must not carry exact keys: {row}"
        );
        vec3_near(
            prop,
            "overlap min",
            json_vec3(&row["aabb_overlap"]["min"]),
            lo,
            2e-3,
        );
        vec3_near(
            prop,
            "overlap max",
            json_vec3(&row["aabb_overlap"]["max"]),
            hi,
            2e-3,
        );
        let volume = (hi[0] - lo[0]) * (hi[1] - lo[1]) * (hi[2] - lo[2]);
        let vol_a = (bbox_a.1[0] - bbox_a.0[0])
            * (bbox_a.1[1] - bbox_a.0[1])
            * (bbox_a.1[2] - bbox_a.0[2]);
        let vol_b = (bbox_b.1[0] - bbox_b.0[0])
            * (bbox_b.1[1] - bbox_b.0[1])
            * (bbox_b.1[2] - bbox_b.0[2]);
        let smaller = vol_a.min(vol_b);
        let fraction = if smaller > 1e-9 {
            volume / smaller
        } else {
            1.0
        };
        near(
            prop,
            "overlap volume",
            json_num(&row["aabb_overlap_volume"]),
            volume,
            2e-3,
        );
        near(
            prop,
            "overlap fraction",
            json_num(&row["aabb_overlap_fraction"]),
            fraction,
            2e-3,
        );
        if let Some(gaps) = result.get("gaps") {
            let empty = gaps.as_array().is_some_and(Vec::is_empty);
            assert!(empty, "{prop}: overlapping pair gaps must be empty: {gaps}");
        }
    }
}

fn overlaps_case(sb: &Sandbox, session: &str, prop: &str, p: Trs, c1: Trs, c2: Trs) {
    let mut args = Vec::new();
    push_trs(&mut args, "p", p);
    push_trs(&mut args, "c", c1);
    push_trs(&mut args, "d", c2);
    let _ = run_blood(sb, session, OVERLAPS_SCRIPT, true, &args, prop);

    let wp = local_trs_dmat4(p.0, p.1, p.2);
    let w1 = wp * local_trs_dmat4(c1.0, c1.1, c1.2);
    let w2 = wp * local_trs_dmat4(c2.0, c2.1, c2.2);
    let b1 = world_aabb_dmat4([-0.5; 3], [0.5; 3], &w1);
    let b2 = world_aabb_dmat4([-0.5; 3], [0.5; 3], &w2);
    let result = rpc_ok(
        sb,
        session,
        "scene.overlaps",
        json!({"objects": ["C1", "C2"], "gap": true}),
        prop,
    );
    verify_overlaps(prop, &result, "C1", "C2", b1, b2);
}

#[test]
fn t06d_s06_04_overlaps_sheared_parent_aabb_pbt() {
    let prop = "P-BB-06D-S06-4";
    let sb = Sandbox::new("t06-s06-overlaps").expect("sandbox");
    let session = "s";

    bb_property(
        prop,
        8,
        gens::tuple((
            gens::tuple((
                gens::tuple((
                    gens::f32_range(-1.0..=1.0),
                    gens::f32_range(-1.0..=1.0),
                    gens::f32_range(-1.0..=1.0),
                )),
                gens::tuple((
                    gens::f32_range(-1.0..=1.0),
                    gens::f32_range(-1.0..=1.0),
                    gens::f32_range(-1.0..=1.0),
                )),
                gens::tuple((
                    gens::f32_range(0.5..=2.0),
                    gens::f32_range(0.5..=2.0),
                    gens::f32_range(0.5..=2.0),
                )),
            )),
            gens::tuple((
                gens::tuple((
                    gens::f32_range(-1.0..=1.0),
                    gens::f32_range(-1.0..=1.0),
                    gens::f32_range(-1.0..=1.0),
                )),
                gens::tuple((
                    gens::f32_range(-1.0..=1.0),
                    gens::f32_range(-1.0..=1.0),
                    gens::f32_range(-1.0..=1.0),
                )),
                gens::tuple((
                    gens::f32_range(0.5..=2.0),
                    gens::f32_range(0.5..=2.0),
                    gens::f32_range(0.5..=2.0),
                )),
            )),
            gens::tuple((
                gens::tuple((
                    gens::f32_range(-1.0..=1.0),
                    gens::f32_range(-1.0..=1.0),
                    gens::f32_range(-1.0..=1.0),
                )),
                gens::tuple((
                    gens::f32_range(-1.0..=1.0),
                    gens::f32_range(-1.0..=1.0),
                    gens::f32_range(-1.0..=1.0),
                )),
                gens::tuple((
                    gens::f32_range(0.5..=2.0),
                    gens::f32_range(0.5..=2.0),
                    gens::f32_range(0.5..=2.0),
                )),
            )),
        )),
        |_cx, (p, c1, c2)| {
            overlaps_case(
                &sb,
                session,
                prop,
                trs_f32(p.0, p.1, p.2),
                trs_f32(c1.0, c1.1, c1.2),
                trs_f32(c2.0, c2.1, c2.2),
            );
        },
    )
    .check();

    let p: Trs = ([0.0, 0.0, 0.0], [0.3, -0.2, 0.5], [2.0, 0.5, 1.0]);
    let c1: Trs = ([0.2, 0.0, 0.0], [0.0, 0.0, 0.7], [1.0, 1.0, 1.0]);
    let c2: Trs = ([-0.2, 0.2, 0.0], [0.4, 0.0, 0.0], [1.0, 1.0, 1.0]);
    let wp = local_trs_dmat4(p.0, p.1, p.2);
    let w1 = wp * local_trs_dmat4(c1.0, c1.1, c1.2);
    assert!(
        non_orthogonality(&w1) > 0.1,
        "{prop}: fixed child must be sheared, got {}",
        non_orthogonality(&w1)
    );
    overlaps_case(&sb, session, prop, p, c1, c2);

    let w2 = wp * local_trs_dmat4(c2.0, c2.1, c2.2);
    let b1 = world_aabb_dmat4([-0.5; 3], [0.5; 3], &w1);
    let b2 = world_aabb_dmat4([-0.5; 3], [0.5; 3], &w2);
    let mut args = Vec::new();
    push_trs(&mut args, "p", p);
    push_trs(&mut args, "c", c1);
    push_trs(&mut args, "d", c2);
    let _ = run_blood(&sb, session, OVERLAPS_SCRIPT, true, &args, prop);
    let reversed = rpc_ok(
        &sb,
        session,
        "scene.overlaps",
        json!({"objects": ["C2", "C1"], "gap": true}),
        prop,
    );
    verify_overlaps(prop, &reversed, "C2", "C1", b2, b1);
}

// ---------------------------------------------------------------------------
// P-BB-06D-S06-5: camera.project ortho view plane, exact mesh, origin, children,
// hierarchy and range summaries
// ---------------------------------------------------------------------------

const PROJECT_SCRIPT: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let ap = s.box("HParent", 0.5, 0.5, 0.5)?.at(-2.0, 0.0, 0.0)?
    let _ = s.box("HChild", 0.5, 0.5, 0.5)?.at(0.5, 0.0, 0.0)?.parent(ap)?
    let _ = s.box("Box", 1.0, 1.0, 1.0)?.key_loc(0u32, 0.0, 0.0, 0.0)?.key_loc(4u32, 1.0, 0.0, 0.0)?
    let _ = s.mesh("Tri", [0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 1.0, 0.0], [0u32, 1u32, 2u32])?.rot(0.0, 0.0, -0.785398)?
    let main = s.add_camera("Main", baku.camera(50.0).at(0.0, 0.0, 10.0).look_at(0.0, 0.0, 0.0))?
    let _ = s.add_camera("TargetCam", baku.camera(50.0).at(1.0, 0.0, 0.0).look_at(0.0, 0.0, 0.0))?
    let _ = main.activate()?
    let _ = s.camera_ex(baku.CameraEx { projection: 1u32, sensor_fit: 1u32, sensor_x_mm: 36.0, sensor_y_mm: 24.0, shift_x: 0.25, shift_y: -0.25, ortho_scale: 4.0, near: 0.1, far: 100.0, blades: 0u32, blade_rotation: 0.0, aperture_ratio: 1.0 })?
    s.frame(0u32)?
}
"#;

fn ortho_plane(
    scale: f64,
    width: u32,
    height: u32,
    horizontal_fit: bool,
    shift: [f64; 2],
) -> [f64; 4] {
    let aspect_x = f64::from(width);
    let aspect_y = f64::from(height);
    let horizontal = horizontal_fit || aspect_x >= aspect_y;
    let (half_x, half_y) = if horizontal {
        (0.5 * scale, 0.5 * scale * aspect_y / aspect_x)
    } else {
        (0.5 * scale * aspect_x / aspect_y, 0.5 * scale)
    };
    let sx = shift[0] * scale;
    let sy = shift[1] * scale;
    [sx - half_x, sx + half_x, sy - half_y, sy + half_y]
}

fn project_ortho(matrix: &DMat4, plane: [f64; 4], p: [f64; 3]) -> ([f64; 2], f64) {
    let view = matrix.inverse();
    let c = view.transform_point3(DVec3::from_array(p));
    let u = (c.x - plane[0]) / (plane[1] - plane[0]);
    let v = (c.y - plane[2]) / (plane[3] - plane[2]);
    ([u, v], -c.z)
}

fn project_corners(matrix: &DMat4, plane: [f64; 4], corners: &[[f64; 3]]) -> [f64; 4] {
    let mut u0 = f64::INFINITY;
    let mut v0 = f64::INFINITY;
    let mut u1 = f64::NEG_INFINITY;
    let mut v1 = f64::NEG_INFINITY;
    for &p in corners {
        let ([u, v], _depth) = project_ortho(matrix, plane, p);
        u0 = u0.min(u);
        v0 = v0.min(v);
        u1 = u1.max(u);
        v1 = v1.max(v);
    }
    [u0, v0, u1, v1]
}

fn box_corners(lo: [f64; 3], hi: [f64; 3]) -> Vec<[f64; 3]> {
    let mut out = Vec::with_capacity(8);
    for mask in 0..8u8 {
        out.push([
            if mask & 1 != 0 { hi[0] } else { lo[0] },
            if mask & 2 != 0 { hi[1] } else { lo[1] },
            if mask & 4 != 0 { hi[2] } else { lo[2] },
        ]);
    }
    out
}

fn projection_stats(bounds: [f64; 4]) -> (f64, f64, Vec<String>) {
    let [u0, v0, u1, v1] = bounds;
    let inside_u = (u1.min(1.0) - u0.max(0.0)).max(0.0);
    let inside_v = (v1.min(1.0) - v0.max(0.0)).max(0.0);
    let width = u1 - u0;
    let height = v1 - v0;
    let coverage = inside_u * inside_v;
    let visible = match (width > 1e-9, height > 1e-9) {
        (true, true) => coverage / (width * height),
        (true, false) if v0 <= 1.0 && v1 >= 0.0 => inside_u / width,
        (false, true) if u0 <= 1.0 && u1 >= 0.0 => inside_v / height,
        (false, false) if u0 <= 1.0 && u1 >= 0.0 && v0 <= 1.0 && v1 >= 0.0 => 1.0,
        _ => 0.0,
    };
    let mut cropped = Vec::new();
    if u0 < -1e-9 {
        cropped.push("left".to_owned());
    }
    if u1 > 1.0 + 1e-9 {
        cropped.push("right".to_owned());
    }
    if v0 < -1e-9 {
        cropped.push("bottom".to_owned());
    }
    if v1 > 1.0 + 1e-9 {
        cropped.push("top".to_owned());
    }
    (visible, coverage, cropped)
}

fn pixels_of(bounds: [f64; 4], width: f64, height: f64) -> [f64; 4] {
    [
        bounds[0] * width,
        (1.0 - bounds[3]) * height,
        bounds[2] * width,
        (1.0 - bounds[1]) * height,
    ]
}

#[test]
fn t06d_s06_05_camera_project_ortho_exact_origin_hierarchy_range_e2e() {
    let prop = "P-BB-06D-S06-5";
    let sb = Sandbox::new("t06-s06-project").expect("sandbox");
    let session = "s";
    reset_size(&sb, session, 320, 180, prop);
    let _ = run_blood(&sb, session, PROJECT_SCRIPT, false, &[], prop);

    let res = rpc_ok(
        &sb,
        session,
        "camera.project",
        json!({"camera": "Main", "objects": ["Box"]}),
        prop,
    );
    assert_eq!(res["camera"], json!("Main"), "{prop}: camera echo");
    assert_eq!(res["resolution"], json!([320, 180]), "{prop}: resolution");
    assert_eq!(res["frame_start"], json!(0), "{prop}: frame_start");
    assert_eq!(res["frame_end"], json!(0), "{prop}: frame_end");
    assert_eq!(res["frame_count"], json!(1), "{prop}: frame_count");
    assert!(
        res["hint"].is_string(),
        "{prop}: conservative bounds projection needs hint: {res}"
    );
    let info = &res["camera_info"];
    assert_eq!(info["type"], json!("ORTHO"), "{prop}: camera type");
    near(
        prop,
        "ortho_scale",
        json_num(&info["ortho_scale"]),
        4.0,
        1e-4,
    );
    assert_eq!(info["sensor_fit"], json!("HORIZONTAL"), "{prop}: sensor fit");
    near(
        prop,
        "sensor_width",
        json_num(&info["sensor_width"]),
        36.0,
        1e-4,
    );
    assert!(
        info.get("sensor_height").is_none(),
        "{prop}: HORIZONTAL fit must omit sensor_height: {info}"
    );
    near(prop, "shift_x", json_num(&info["shift_x"]), 0.25, 1e-4);
    near(prop, "shift_y", json_num(&info["shift_y"]), -0.25, 1e-4);
    near(
        prop,
        "clip_start",
        json_num(&info["clip_start"]),
        0.1,
        1e-5,
    );
    near(
        prop,
        "clip_end",
        json_num(&info["clip_end"]),
        100.0,
        1e-4,
    );
    let matrix = json_mat4_row_major(prop, "Main matrix_world", &info["matrix_world"]);
    let expected_matrix = DMat4::from_translation(DVec3::new(0.0, 0.0, 10.0));
    dmat4_near(prop, "Main matrix_world", &matrix, &expected_matrix, 1e-5);

    let plane = ortho_plane(4.0, 320, 180, true, [0.25, -0.25]);
    near(prop, "view plane x0", plane[0], -1.0, 1e-9);
    near(prop, "view plane x1", plane[1], 3.0, 1e-9);
    near(prop, "view plane y0", plane[2], -2.125, 1e-9);
    near(prop, "view plane y1", plane[3], 0.125, 1e-9);
    let box_bounds = project_corners(&matrix, plane, &box_corners([-0.5; 3], [0.5; 3]));
    let row = crate::common::find_object(&res["objects"], "Box");
    assert_eq!(row["type"], json!("MESH"), "{prop}: Box type");
    assert_eq!(row["source"], json!("bounds"), "{prop}: Box source");
    assert_eq!(row["in_frame"], json!(true), "{prop}: Box in_frame");
    assert_eq!(row["behind_camera"], json!(false), "{prop}: Box behind");
    near4(prop, "Box bounds", &row["bounds"], box_bounds, 2e-4);
    near4(
        prop,
        "Box pixels",
        &row["pixels"],
        pixels_of(box_bounds, 320.0, 180.0),
        2e-3,
    );
    near4(
        prop,
        "Box expected pixels",
        &row["pixels"],
        [40.0, -30.0, 120.0, 50.0],
        2e-3,
    );
    near(prop, "Box depth near", json_num(&row["depth"][0]), 9.5, 1e-4);
    near(prop, "Box depth far", json_num(&row["depth"][1]), 10.5, 1e-4);
    near(prop, "Box distance", json_num(&row["distance"]), 10.0, 1e-4);
    let (visible, coverage, cropped) = projection_stats(box_bounds);
    near(
        prop,
        "Box visible_fraction",
        json_num(&row["visible_fraction"]),
        visible,
        1e-4,
    );
    near(
        prop,
        "Box frame_coverage",
        json_num(&row["frame_coverage"]),
        coverage,
        1e-4,
    );
    assert_eq!(
        string_list(&row["cropped"]),
        cropped,
        "{prop}: Box cropped edges"
    );
    assert!(
        string_list(&row["clipped"]).is_empty(),
        "{prop}: Box clipped empty"
    );

    // Conservative bbox corners vs exact mesh vertices for the rotated triangle.
    let tri_rot = DMat4::from_rotation_z(-std::f64::consts::FRAC_PI_4);
    let tri_local = [[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
    let tri_verts: Vec<[f64; 3]> = tri_local
        .iter()
        .map(|p| tri_rot.transform_point3(DVec3::from_array(*p)).to_array())
        .collect();
    let tri_corners: Vec<[f64; 3]> = box_corners([0.0, 0.0, 0.0], [2.0, 1.0, 0.0])
        .into_iter()
        .map(|p| tri_rot.transform_point3(DVec3::from_array(p)).to_array())
        .collect();
    let bounds_exact = project_corners(&matrix, plane, &tri_verts);
    let bounds_conservative = project_corners(&matrix, plane, &tri_corners);
    let res_tri = rpc_ok(
        &sb,
        session,
        "camera.project",
        json!({"camera": "Main", "objects": ["Tri"], "frame": 0}),
        prop,
    );
    let row_tri = crate::common::find_object(&res_tri["objects"], "Tri");
    assert_eq!(row_tri["source"], json!("bounds"), "{prop}: Tri bounds source");
    near4(
        prop,
        "Tri conservative bounds",
        &row_tri["bounds"],
        bounds_conservative,
        2e-4,
    );
    assert!(
        res_tri["hint"].is_string(),
        "{prop}: non-exact projection with objects needs hint"
    );
    let res_exact = rpc_ok(
        &sb,
        session,
        "camera.project",
        json!({"camera": "Main", "objects": ["Tri"], "frame": 0, "exact": true}),
        prop,
    );
    let row_exact = crate::common::find_object(&res_exact["objects"], "Tri");
    assert_eq!(row_exact["source"], json!("mesh"), "{prop}: Tri exact source");
    near4(
        prop,
        "Tri exact bounds",
        &row_exact["bounds"],
        bounds_exact,
        2e-4,
    );
    assert!(
        res_exact.get("hint").is_none(),
        "{prop}: exact projection must not carry hint: {res_exact}"
    );
    let width_bounds = bounds_conservative[2] - bounds_conservative[0];
    let width_exact = bounds_exact[2] - bounds_exact[0];
    assert!(
        width_bounds > width_exact + 0.09,
        "{prop}: conservative width {width_bounds} vs exact {width_exact}"
    );
    near(
        prop,
        "Tri width ratio bounds/exact",
        width_bounds / width_exact,
        1.5,
        0.02,
    );

    // Non-mesh origin source: TargetCam at (1, 0, 0).
    let res_target = rpc_ok(
        &sb,
        session,
        "camera.project",
        json!({"camera": "Main", "objects": ["TargetCam"]}),
        prop,
    );
    let row_target = crate::common::find_object(&res_target["objects"], "TargetCam");
    assert_eq!(row_target["type"], json!("CAMERA"), "{prop}: TargetCam type");
    assert_eq!(
        row_target["source"],
        json!("origin"),
        "{prop}: TargetCam source"
    );
    assert_eq!(row_target["in_frame"], json!(true), "{prop}: point in_frame");
    let point_bounds = project_corners(&matrix, plane, &[[1.0, 0.0, 0.0]]);
    near4(prop, "TargetCam bounds", &row_target["bounds"], point_bounds, 1e-4);
    near4(
        prop,
        "TargetCam pixels",
        &row_target["pixels"],
        pixels_of(point_bounds, 320.0, 180.0),
        2e-3,
    );
    near4(
        prop,
        "TargetCam expected pixels",
        &row_target["pixels"],
        [160.0, 10.0, 160.0, 10.0],
        2e-3,
    );
    near(
        prop,
        "TargetCam visible_fraction",
        json_num(&row_target["visible_fraction"]),
        1.0,
        1e-4,
    );
    near(
        prop,
        "TargetCam frame_coverage",
        json_num(&row_target["frame_coverage"]),
        0.0,
        1e-9,
    );
    assert!(
        string_list(&row_target["cropped"]).is_empty(),
        "{prop}: point cropped empty"
    );
    near(
        prop,
        "TargetCam depth near",
        json_num(&row_target["depth"][0]),
        10.0,
        1e-4,
    );
    near(
        prop,
        "TargetCam depth far",
        json_num(&row_target["depth"][1]),
        10.0,
        1e-4,
    );
    near(
        prop,
        "TargetCam distance",
        json_num(&row_target["distance"]),
        dist3([0.0, 0.0, 10.0], [1.0, 0.0, 0.0]),
        1e-4,
    );

    // include_children union vs separate member projections.
    let res_hier = rpc_ok(
        &sb,
        session,
        "camera.project",
        json!({"camera": "Main", "objects": ["HParent"], "include_children": true}),
        prop,
    );
    let hier_row = crate::common::find_object(&res_hier["objects"], "HParent");
    assert_eq!(hier_row["type"], json!("MESH"), "{prop}: hierarchy type");
    assert_eq!(
        hier_row["source"],
        json!("hierarchy_bounds"),
        "{prop}: hierarchy source"
    );
    assert_eq!(
        hier_row["included_count"],
        json!(2),
        "{prop}: hierarchy included_count"
    );
    let res_sep = rpc_ok(
        &sb,
        session,
        "camera.project",
        json!({"camera": "Main", "objects": ["HParent", "HChild"]}),
        prop,
    );
    let row_p = crate::common::find_object(&res_sep["objects"], "HParent");
    let row_c = crate::common::find_object(&res_sep["objects"], "HChild");
    let p_bounds = project_corners(
        &matrix,
        plane,
        &box_corners([-2.25, -0.25, -0.25], [-1.75, 0.25, 0.25]),
    );
    let c_bounds = project_corners(
        &matrix,
        plane,
        &box_corners([-1.75, -0.25, -0.25], [-1.25, 0.25, 0.25]),
    );
    near4(prop, "HParent bounds", &row_p["bounds"], p_bounds, 2e-4);
    near4(prop, "HChild bounds", &row_c["bounds"], c_bounds, 2e-4);
    let union = [
        p_bounds[0].min(c_bounds[0]),
        p_bounds[1].min(c_bounds[1]),
        p_bounds[2].max(c_bounds[2]),
        p_bounds[3].max(c_bounds[3]),
    ];
    near4(
        prop,
        "hierarchy union bounds",
        &hier_row["bounds"],
        union,
        2e-4,
    );
    near(
        prop,
        "hierarchy distance",
        json_num(&hier_row["distance"]),
        dist3([0.0, 0.0, 10.0], [-1.75, 0.0, 0.0]),
        1e-3,
    );

    // Range summary consistency with per-frame rows.
    let res_range = rpc_ok(
        &sb,
        session,
        "camera.project",
        json!({
            "camera": "Main",
            "objects": ["Box"],
            "frame_start": 0,
            "frame_end": 4,
            "per_frame": true,
        }),
        prop,
    );
    assert_eq!(res_range["frame_start"], json!(0), "{prop}: range start");
    assert_eq!(res_range["frame_end"], json!(4), "{prop}: range end");
    assert_eq!(res_range["frame_count"], json!(5), "{prop}: range count");
    let summary = crate::common::find_object(&res_range["objects"], "Box");
    assert!(
        summary.get("behind_camera").is_none(),
        "{prop}: summary row must not carry behind_camera: {summary}"
    );
    assert_eq!(
        summary["frames_in_frame"],
        json!(5),
        "{prop}: summary frames_in_frame"
    );
    assert_eq!(
        summary["frames_behind"],
        json!(0),
        "{prop}: summary frames_behind"
    );
    assert_eq!(summary["in_frame"], json!(true), "{prop}: summary in_frame");
    let pf = res_range["per_frame"]
        .as_array()
        .unwrap_or_else(|| panic!("{prop}: per_frame missing: {res_range}"));
    assert_eq!(pf.len(), 5, "{prop}: per_frame row count");
    let mut u0 = f64::INFINITY;
    let mut v0 = f64::INFINITY;
    let mut u1 = f64::NEG_INFINITY;
    let mut v1 = f64::NEG_INFINITY;
    let mut dmin = f64::INFINITY;
    let mut dmax = f64::NEG_INFINITY;
    let mut vmin = f64::INFINITY;
    let mut vmax = f64::NEG_INFINITY;
    for (index, frame_row) in pf.iter().enumerate() {
        assert_eq!(
            frame_row["frame"],
            json!(index),
            "{prop}: per_frame frame index"
        );
        assert_eq!(
            frame_row["camera"],
            json!("Main"),
            "{prop}: per_frame camera"
        );
        let row = crate::common::find_object(&frame_row["objects"], "Box");
        assert!(
            row.get("behind_camera").is_some(),
            "{prop}: per-frame row must carry behind_camera: {row}"
        );
        let b = [
            json_num(&row["bounds"][0]),
            json_num(&row["bounds"][1]),
            json_num(&row["bounds"][2]),
            json_num(&row["bounds"][3]),
        ];
        u0 = u0.min(b[0]);
        v0 = v0.min(b[1]);
        u1 = u1.max(b[2]);
        v1 = v1.max(b[3]);
        let d = json_num(&row["distance"]);
        dmin = dmin.min(d);
        dmax = dmax.max(d);
        let vis = json_num(&row["visible_fraction"]);
        vmin = vmin.min(vis);
        vmax = vmax.max(vis);
    }
    near4(prop, "summary union bounds", &summary["bounds"], [u0, v0, u1, v1], 2e-5);
    near(
        prop,
        "summary distance min",
        json_num(&summary["distance"]["min"]),
        dmin,
        2e-5,
    );
    near(
        prop,
        "summary distance max",
        json_num(&summary["distance"]["max"]),
        dmax,
        2e-5,
    );
    near(
        prop,
        "summary visible min",
        json_num(&summary["visible_fraction"]["min"]),
        vmin,
        2e-5,
    );
    near(
        prop,
        "summary visible max",
        json_num(&summary["visible_fraction"]["max"]),
        vmax,
        2e-5,
    );

    let _ = rpc_err_code(
        &sb,
        session,
        "camera.project",
        json!({"camera": "Main", "include_children": true}),
        "VALIDATION_ERROR",
        prop,
    );
}

// ---------------------------------------------------------------------------
// P-BB-06D-S06-6: camera.fit ortho lens fit, exact mesh fill, min_frame range
// and 2D-3D pose_lens recovery with refusals
// ---------------------------------------------------------------------------

const FIT_ORTHO_SCRIPT: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let _ = s.box("Box", 1.0, 1.0, 1.0)?.at(2.0, 0.0, 1.0)?
    let cam = s.add_camera("Cam", baku.camera(50.0).at(0.0, -8.0, 0.0).look_at(0.0, 0.0, 0.0))?
    let _ = cam.activate()?
    let _ = s.camera_ex(baku.CameraEx { projection: 1u32, sensor_fit: 1u32, sensor_x_mm: 36.0, sensor_y_mm: 24.0, shift_x: 0.0, shift_y: 0.0, ortho_scale: 10.0, near: 0.1, far: 100.0, blades: 0u32, blade_rotation: 0.0, aperture_ratio: 1.0 })?
    s.frame(0u32)?
}
"#;

const FIT_EXACT_SCRIPT: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let _ = s.mesh("Tri", [0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 1.0, 0.0], [0u32, 1u32, 2u32])?.rot(0.0, 0.0, -0.785398)?
    let cam = s.add_camera("Cam", baku.camera(50.0).at(0.0, 0.0, 10.0).look_at(0.0, 0.0, 0.0))?
    let _ = cam.activate()?
    s.frame(0u32)?
}
"#;

const FIT_MINFRAME_SCRIPT: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let _ = s.box("Box", 1.0, 1.0, 1.0)?.key_loc(0u32, 0.0, 0.0, 0.0)?.key_loc(4u32, 0.0, 0.0, 2.0)?
    let cam = s.add_camera("Cam", baku.camera(50.0).at(0.0, 0.0, 10.0).look_at(0.0, 0.0, 0.0))?
    let _ = cam.activate()?
    s.frame(0u32)?
}
"#;

const FIT_POINTS_SCRIPT: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let _ = s.box("Anchor", 1.0, 1.0, 1.0)?
    let _ = s.add_camera("Truth", baku.camera(35.0).at(2.0, -6.0, 3.0).look_at(0.0, 0.0, 0.0))?
    let _ = s.add_camera("Solve", baku.camera(50.0).at(5.0, -8.0, 3.0).look_at(0.0, 0.0, 0.0))?
    s.frame(0u32)?
}
"#;

#[test]
fn t06d_s06_06_camera_fit_ortho_exact_minframe_points_e2e() {
    let prop = "P-BB-06D-S06-6";
    let sb = Sandbox::new("t06-s06-fit").expect("sandbox");
    let session = "s";

    // Subcase A: orthographic lens fit with centering.
    reset_size(&sb, session, 200, 200, prop);
    let _ = run_blood(&sb, session, FIT_ORTHO_SCRIPT, false, &[], prop);
    let params = json!({
        "camera": "Cam",
        "objects": ["Box"],
        "fill": 0.5,
        "fill_axis": "max",
        "center": true,
    });
    let dry = rpc_ok(&sb, session, "camera.fit", params.clone(), prop);
    assert_eq!(dry["mode"], json!("lens"), "{prop}: ortho default mode");
    assert_eq!(dry["source"], json!("bounds"), "{prop}: ortho source");
    assert_eq!(dry["applied"], json!(false), "{prop}: dry applied");
    assert_eq!(dry["converged"], json!(true), "{prop}: dry converged");
    assert_eq!(dry["frame"], json!(0), "{prop}: dry frame");
    assert_eq!(dry["frame_count"], json!(1), "{prop}: dry frame_count");
    near(
        prop,
        "ortho before fill",
        json_num(&dry["before"]["fill"]),
        0.1,
        1e-3,
    );
    near(
        prop,
        "ortho before scale",
        json_num(&dry["before"]["ortho_scale"]),
        10.0,
        1e-4,
    );
    vec3_near(
        prop,
        "ortho before location",
        json_vec3(&dry["before"]["location"]),
        [0.0, -8.0, 0.0],
        1e-3,
    );
    vec3_near(
        prop,
        "ortho after location",
        json_vec3(&dry["after"]["location"]),
        [2.0, -8.0, 1.0],
        1e-3,
    );
    near(
        prop,
        "ortho after scale",
        json_num(&dry["after"]["ortho_scale"]),
        2.0,
        1e-3,
    );
    near(
        prop,
        "ortho after fill",
        json_num(&dry["after"]["fill"]),
        0.5,
        1e-3,
    );

    let proj_before = rpc_ok(
        &sb,
        session,
        "camera.project",
        json!({"camera": "Cam", "objects": ["Box"]}),
        prop,
    );
    let matrix_before = json_mat4_row_major(
        prop,
        "before cam matrix",
        &proj_before["camera_info"]["matrix_world"],
    );
    let before_row = crate::common::find_object(&proj_before["objects"], "Box");
    let bb = [
        json_num(&before_row["bounds"][0]),
        json_num(&before_row["bounds"][1]),
        json_num(&before_row["bounds"][2]),
        json_num(&before_row["bounds"][3]),
    ];
    near(prop, "before center u", (bb[0] + bb[2]) * 0.5, 0.7, 1e-3);
    near(prop, "before center v", (bb[1] + bb[3]) * 0.5, 0.6, 1e-3);
    near(prop, "before width", bb[2] - bb[0], 0.1, 1e-3);
    near(prop, "before height", bb[3] - bb[1], 0.1, 1e-3);

    let mut apply_params = params;
    apply_params["apply"] = json!(true);
    let applied = rpc_ok(&sb, session, "camera.fit", apply_params, prop);
    assert_eq!(applied["applied"], json!(true), "{prop}: applied flag");
    near(
        prop,
        "applied after fill",
        json_num(&applied["after"]["fill"]),
        json_num(&dry["after"]["fill"]),
        1e-5,
    );
    near(
        prop,
        "applied after scale",
        json_num(&applied["after"]["ortho_scale"]),
        json_num(&dry["after"]["ortho_scale"]),
        1e-5,
    );
    vec3_near(
        prop,
        "applied after location",
        json_vec3(&applied["after"]["location"]),
        json_vec3(&dry["after"]["location"]),
        1e-5,
    );

    let proj_after = rpc_ok(
        &sb,
        session,
        "camera.project",
        json!({"camera": "Cam", "objects": ["Box"]}),
        prop,
    );
    let matrix_after = json_mat4_row_major(
        prop,
        "after cam matrix",
        &proj_after["camera_info"]["matrix_world"],
    );
    near(
        prop,
        "after ortho_scale",
        json_num(&proj_after["camera_info"]["ortho_scale"]),
        2.0,
        1e-4,
    );
    let after_row = crate::common::find_object(&proj_after["objects"], "Box");
    let ab = [
        json_num(&after_row["bounds"][0]),
        json_num(&after_row["bounds"][1]),
        json_num(&after_row["bounds"][2]),
        json_num(&after_row["bounds"][3]),
    ];
    near(prop, "after center u", (ab[0] + ab[2]) * 0.5, 0.5, 1e-3);
    near(prop, "after center v", (ab[1] + ab[3]) * 0.5, 0.5, 1e-3);
    near(prop, "after width", ab[2] - ab[0], 0.5, 1e-3);
    near(prop, "after height", ab[3] - ab[1], 0.5, 1e-3);
    let bc = matrix_before.to_cols_array_2d();
    let ac = matrix_after.to_cols_array_2d();
    for (axis, (b_col, a_col)) in bc.iter().zip(&ac).enumerate().take(3) {
        let b = DVec3::new(b_col[0], b_col[1], b_col[2]).normalize();
        let a = DVec3::new(a_col[0], a_col[1], a_col[2]).normalize();
        near(
            prop,
            &format!("ortho axis {axis} direction dot"),
            a.dot(b),
            1.0,
            1e-4,
        );
    }
    let _ = rpc_err_code(
        &sb,
        session,
        "camera.fit",
        json!({"camera": "Cam", "objects": ["Box"], "fill": 0.5, "mode": "distance"}),
        "INVALID_STATE",
        prop,
    );

    // Subcase B: exact mesh silhouette fit vs conservative bounds.
    reset_size(&sb, session, 320, 180, prop);
    let _ = run_blood(&sb, session, FIT_EXACT_SCRIPT, false, &[], prop);
    let fit = rpc_ok(
        &sb,
        session,
        "camera.fit",
        json!({
            "camera": "Cam",
            "objects": ["Tri"],
            "fill": 0.4,
            "fill_axis": "width",
            "mode": "distance",
            "exact": true,
            "apply": true,
        }),
        prop,
    );
    assert_eq!(fit["source"], json!("mesh"), "{prop}: exact fit source");
    assert_eq!(fit["mode"], json!("distance"), "{prop}: exact fit mode");
    assert_eq!(fit["applied"], json!(true), "{prop}: exact applied");
    assert_eq!(fit["converged"], json!(true), "{prop}: exact converged");
    near(
        prop,
        "exact after fill",
        json_num(&fit["after"]["fill"]),
        0.4,
        0.01,
    );
    near(
        prop,
        "exact lens unchanged",
        json_num(&fit["after"]["lens"]),
        json_num(&fit["before"]["lens"]),
        1e-4,
    );
    near(
        prop,
        "exact lens value",
        json_num(&fit["after"]["lens"]),
        50.0,
        1e-3,
    );
    let before_loc = json_vec3(&fit["before"]["location"]);
    let after_loc = json_vec3(&fit["after"]["location"]);
    assert!(
        dist3(before_loc, after_loc) > 0.1,
        "{prop}: exact distance fit must move camera, moved {}",
        dist3(before_loc, after_loc)
    );
    let res_exact = rpc_ok(
        &sb,
        session,
        "camera.project",
        json!({"camera": "Cam", "objects": ["Tri"], "frame": 0, "exact": true}),
        prop,
    );
    let row_exact = crate::common::find_object(&res_exact["objects"], "Tri");
    assert_eq!(
        row_exact["source"],
        json!("mesh"),
        "{prop}: project exact source"
    );
    let exact_width =
        json_num(&row_exact["bounds"][2]) - json_num(&row_exact["bounds"][0]);
    near(
        prop,
        "project exact width",
        exact_width,
        0.4,
        0.01,
    );
    assert!(
        res_exact.get("hint").is_none(),
        "{prop}: exact project must not hint: {res_exact}"
    );
    let res_bounds = rpc_ok(
        &sb,
        session,
        "camera.project",
        json!({"camera": "Cam", "objects": ["Tri"], "frame": 0, "exact": false}),
        prop,
    );
    let row_bounds = crate::common::find_object(&res_bounds["objects"], "Tri");
    assert_eq!(
        row_bounds["source"],
        json!("bounds"),
        "{prop}: project bounds source"
    );
    assert!(
        res_bounds["hint"].is_string(),
        "{prop}: conservative project needs hint"
    );
    let bounds_width =
        json_num(&row_bounds["bounds"][2]) - json_num(&row_bounds["bounds"][0]);
    assert!(
        bounds_width > exact_width + 0.09,
        "{prop}: conservative width {bounds_width} vs exact {exact_width}"
    );
    near(
        prop,
        "project width ratio",
        bounds_width / exact_width,
        1.5,
        0.02,
    );

    // Subcase C: min_frame range fit.
    reset_size(&sb, session, 320, 180, prop);
    let _ = run_blood(&sb, session, FIT_MINFRAME_SCRIPT, false, &[], prop);
    let minfit = rpc_ok(
        &sb,
        session,
        "camera.fit",
        json!({
            "camera": "Cam",
            "objects": ["Box"],
            "fill": 0.25,
            "fill_axis": "width",
            "mode": "distance",
            "fill_mode": "min_frame",
            "frame_start": 0,
            "frame_end": 4,
        }),
        prop,
    );
    assert_eq!(minfit["frame"], json!(0), "{prop}: minfit start");
    assert_eq!(minfit["frame_count"], json!(5), "{prop}: minfit count");
    assert_eq!(
        minfit["fill_mode"],
        json!("min_frame"),
        "{prop}: minfit mode"
    );
    assert_eq!(minfit["mode"], json!("distance"), "{prop}: minfit solve");
    assert_eq!(minfit["converged"], json!(true), "{prop}: minfit converged");
    assert_eq!(
        minfit["binding_frame"],
        json!(0),
        "{prop}: minfit binding_frame"
    );
    let pf = minfit["per_frame"]
        .as_array()
        .unwrap_or_else(|| panic!("{prop}: minfit per_frame missing: {minfit}"));
    assert_eq!(pf.len(), 5, "{prop}: minfit per_frame len");
    for (index, row) in pf.iter().enumerate() {
        assert_keys(
            prop,
            "minfit per_frame keys",
            row,
            &["frame", "fill", "visible_fraction", "cropped"],
        );
        assert_eq!(row["frame"], json!(index), "{prop}: minfit frame index");
        assert!(
            string_list(&row["cropped"]).is_empty(),
            "{prop}: minfit frame {index} must not crop: {row}"
        );
        near(
            prop,
            &format!("minfit frame {index} visible"),
            json_num(&row["visible_fraction"]),
            1.0,
            1e-3,
        );
    }
    let fill0 = json_num(&pf[0]["fill"]);
    let fill4 = json_num(&pf[4]["fill"]);
    near(prop, "minfit frame0 fill", fill0, 0.25, 0.01);
    assert!(
        fill4 > fill0 + 0.02,
        "{prop}: frame 4 closer must fill more: {fill0} vs {fill4}"
    );

    // Subcase D: 2D-3D points pose_lens recovery.
    reset_size(&sb, session, 320, 240, prop);
    let _ = run_blood(&sb, session, FIT_POINTS_SCRIPT, false, &[], prop);
    let truth = rpc_ok(
        &sb,
        session,
        "camera.project",
        json!({"camera": "Truth", "objects": ["Anchor"]}),
        prop,
    );
    assert_eq!(
        truth["resolution"],
        json!([320, 240]),
        "{prop}: truth resolution"
    );
    let truth_info = &truth["camera_info"];
    assert_eq!(truth_info["type"], json!("PERSP"), "{prop}: truth type");
    let truth_lens = json_num(&truth_info["lens"]);
    near(prop, "truth lens", truth_lens, 35.0, 1e-4);
    let sensor_w = json_num(&truth_info["sensor_width"]);
    near(prop, "truth sensor width", sensor_w, 36.0, 1e-4);
    let truth_matrix = json_mat4_row_major(
        prop,
        "truth matrix",
        &truth_info["matrix_world"],
    );
    let tcols = truth_matrix.to_cols_array_2d();
    let right = DVec3::new(tcols[0][0], tcols[0][1], tcols[0][2]).normalize();
    let up = DVec3::new(tcols[1][0], tcols[1][1], tcols[1][2]).normalize();
    let forward = -DVec3::new(tcols[2][0], tcols[2][1], tcols[2][2]).normalize();
    let eye = DVec3::new(tcols[3][0], tcols[3][1], tcols[3][2]);
    let truth_eye = [eye.x, eye.y, eye.z];
    let world_points = [
        [0.0, 0.0, 0.0],
        [1.2, 0.0, 0.0],
        [0.0, 1.2, 0.0],
        [0.0, 0.0, 1.2],
        [1.0, 1.0, 0.3],
        [0.3, 1.0, 1.0],
        [1.0, 0.2, 1.2],
    ];
    let points: Vec<Value> = world_points
        .iter()
        .map(|&pt| {
            let rel = DVec3::from_array(pt) - eye;
            let depth = rel.dot(forward);
            assert!(depth > 0.5, "{prop}: point {pt:?} behind truth camera");
            let u = rel.dot(right) / depth * truth_lens / sensor_w + 0.5;
            let v = rel.dot(up) / depth * truth_lens / sensor_w * 320.0 / 240.0 + 0.5;
            let px = u * 320.0;
            let py = (1.0 - v) * 240.0;
            json!({"world": pt, "pixel": [px, py]})
        })
        .collect();

    let solve_before = rpc_ok(
        &sb,
        session,
        "camera.project",
        json!({"camera": "Solve", "objects": ["Anchor"]}),
        prop,
    );
    let solve_before_matrix = json_mat4_row_major(
        prop,
        "Solve before matrix",
        &solve_before["camera_info"]["matrix_world"],
    );
    let solve_before_lens = json_num(&solve_before["camera_info"]["lens"]);

    let dry_points = rpc_ok(
        &sb,
        session,
        "camera.fit",
        json!({"camera": "Solve", "points": points.clone(), "solve": "pose_lens"}),
        prop,
    );
    assert_eq!(dry_points["solve"], json!("pose_lens"), "{prop}: solve name");
    assert_eq!(dry_points["applied"], json!(false), "{prop}: points dry");
    assert_eq!(dry_points["converged"], json!(true), "{prop}: points converged");
    assert_eq!(dry_points["points"], json!(7), "{prop}: points echo count");
    let rms_before = dry_points["rms_px_before"]
        .as_f64()
        .unwrap_or_else(|| panic!("{prop}: rms_px_before missing: {dry_points}"));
    assert!(
        rms_before > 1.0,
        "{prop}: perturbed solve camera must start with residual > 1 px, got {rms_before}"
    );
    near(
        prop,
        "points rms_px",
        json_num(&dry_points["rms_px"]),
        0.0,
        0.01,
    );
    near(
        prop,
        "points lens",
        json_num(&dry_points["lens"]),
        35.0,
        0.01,
    );
    assert_eq!(
        dry_points["rotation_mode"],
        json!("XYZ"),
        "{prop}: solved rotation mode"
    );
    let residuals = dry_points["residual_px"]
        .as_array()
        .unwrap_or_else(|| panic!("{prop}: residuals missing: {dry_points}"));
    assert_eq!(residuals.len(), 7, "{prop}: residual count");
    for (index, res) in residuals.iter().enumerate() {
        let value = json_num(res);
        assert!(
            value.is_finite() && value < 0.05,
            "{prop}: residual[{index}] = {value} must be < 0.05 px"
        );
    }
    let solved_matrix = json_mat4_row_major(
        prop,
        "solved matrix",
        &dry_points["matrix_world"],
    );
    dmat4_near(
        prop,
        "solved matrix vs truth",
        &solved_matrix,
        &truth_matrix,
        5e-3,
    );
    let solved_loc = json_vec3(&dry_points["location"]);
    vec3_near(prop, "solved location vs truth", solved_loc, truth_eye, 5e-3);
    let solved_cols = solved_matrix.to_cols_array_2d();
    for (axis, value) in solved_loc.iter().enumerate() {
        near(
            prop,
            &format!("solved location matches matrix[{axis}]"),
            *value,
            solved_cols[3][axis],
            2e-5,
        );
    }

    let solve_after_dry = rpc_ok(
        &sb,
        session,
        "camera.project",
        json!({"camera": "Solve", "objects": ["Anchor"]}),
        prop,
    );
    let solve_after_matrix = json_mat4_row_major(
        prop,
        "Solve after dry matrix",
        &solve_after_dry["camera_info"]["matrix_world"],
    );
    dmat4_near(
        prop,
        "dry solve must not change Solve matrix",
        &solve_after_matrix,
        &solve_before_matrix,
        1e-5,
    );
    near(
        prop,
        "dry solve must not change Solve lens",
        json_num(&solve_after_dry["camera_info"]["lens"]),
        solve_before_lens,
        1e-4,
    );

    let applied_points = rpc_ok(
        &sb,
        session,
        "camera.fit",
        json!({
            "camera": "Solve",
            "points": points.clone(),
            "solve": "pose_lens",
            "apply": true,
        }),
        prop,
    );
    assert_eq!(
        applied_points["applied"],
        json!(true),
        "{prop}: points apply flag"
    );
    let solve_after_apply = rpc_ok(
        &sb,
        session,
        "camera.project",
        json!({"camera": "Solve", "objects": ["Anchor"]}),
        prop,
    );
    near(
        prop,
        "applied Solve lens",
        json_num(&solve_after_apply["camera_info"]["lens"]),
        35.0,
        0.01,
    );
    let applied_matrix = json_mat4_row_major(
        prop,
        "applied Solve matrix",
        &solve_after_apply["camera_info"]["matrix_world"],
    );
    dmat4_near(
        prop,
        "applied Solve matrix vs truth",
        &applied_matrix,
        &truth_matrix,
        5e-3,
    );

    let few = Value::Array(points.iter().take(3).cloned().collect());
    let _ = rpc_err_code(
        &sb,
        session,
        "camera.fit",
        json!({"camera": "Solve", "points": few}),
        "INVALID_STATE",
        prop,
    );
    let _ = rpc_err_code(
        &sb,
        session,
        "camera.fit",
        json!({
            "camera": "Solve",
            "points": [{"world": [0.0, 0.0, 0.0], "pixel": "bad"}],
        }),
        "VALIDATION_ERROR",
        prop,
    );
    let _ = rpc_err_code(
        &sb,
        session,
        "camera.fit",
        json!({"camera": "Solve", "points": points.clone(), "fill": 0.5}),
        "VALIDATION_ERROR",
        prop,
    );
}
