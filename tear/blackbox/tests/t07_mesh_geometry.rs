//! T07 (mesh_geometry) black-box tests.
#![cfg(unix)]

use ba_tear_bb::oracles::{read_glb, read_image, read_obj};
use ba_tear_bb::{CmdOut, Sandbox, bb_property, require_gpu};
use serde_json::{Value, json};
use std::collections::BTreeSet;
use std::fs;
use tear_pbt::prelude::*;

fn round4(value: f32) -> f64 {
    (value as f64 * 10_000.0).round() / 10_000.0
}

fn arg_f(key: &str, value: f64) -> (String, String) {
    (key.to_owned(), format!("{value:.4}"))
}

fn arg_s(key: &str, value: &str) -> (String, String) {
    (key.to_owned(), value.to_owned())
}

fn run_blood(
    sb: &Sandbox,
    session: &str,
    script: &str,
    reset: bool,
    args: &[(String, String)],
    prop: &str,
) -> Value {
    let root = sb.work_dir.to_string_lossy().into_owned();
    let mut extra: Vec<&str> = vec!["--root", &root];
    if reset {
        extra.push("--reset");
    }
    let refs: Vec<(&str, &str)> = args.iter().map(|(k, v)| (k.as_str(), v.as_str())).collect();
    let out = sb.run_blood_args(session, script, &extra, &refs).expect("spawn ba run");
    out.assert_ok(prop);
    out.assert_no_legacy_error_codes(prop);
    out.result().unwrap_or_else(|e| panic!("{prop}: ba run result not JSON: {e:#}\n{}", out.summary()))
}

fn run_blood_err(
    sb: &Sandbox,
    session: &str,
    script: &str,
    reset: bool,
    args: &[(String, String)],
    prop: &str,
) -> CmdOut {
    let root = sb.work_dir.to_string_lossy().into_owned();
    let mut extra: Vec<&str> = vec!["--root", &root];
    if reset {
        extra.push("--reset");
    }
    let refs: Vec<(&str, &str)> = args.iter().map(|(k, v)| (k.as_str(), v.as_str())).collect();
    let out = sb.run_blood_args(session, script, &extra, &refs).expect("spawn ba run");
    out.assert_err(prop);
    out.assert_no_panic(prop);
    out.assert_no_legacy_error_codes(prop);
    out
}

fn ok_json(sb: &Sandbox, session: &str, cmd: &str, params: Value, prop: &str) -> Value {
    let out = sb.ba_json(session, cmd, &params).expect("spawn ba");
    out.assert_ok(prop);
    out.assert_no_legacy_error_codes(prop);
    out.result().unwrap_or_else(|e| panic!("{prop}: {cmd} result not JSON: {e:#}\n{}", out.summary()))
}

fn expect_err(sb: &Sandbox, session: &str, cmd: &str, params: Value, code: &str, prop: &str) {
    let out = sb.ba_json(session, cmd, &params).expect("spawn ba");
    out.assert_err(prop);
    out.assert_no_panic(prop);
    out.assert_no_legacy_error_codes(prop);
    assert_eq!(
        out.err_code().as_deref(),
        Some(code),
        "{prop}: {cmd}: expected error code {code}\n{}",
        out.summary()
    );
}

fn reset_scene(sb: &Sandbox, session: &str, prop: &str) {
    let _ = ok_json(sb, session, "session.reset", json!({}), prop);
}

fn inspect_mesh(sb: &Sandbox, session: &str, name: &str, prop: &str) -> Value {
    ok_json(sb, session, "mesh.inspect", json!({"object": name}), prop)
}

fn json_num(value: &Value) -> f64 {
    value.as_f64().unwrap_or(f64::NAN)
}

fn json_vec3(value: &Value) -> [f64; 3] {
    let Some(items) = value.as_array() else { return [f64::NAN; 3] };
    [
        items.first().map_or(f64::NAN, json_num),
        items.get(1).map_or(f64::NAN, json_num),
        items.get(2).map_or(f64::NAN, json_num),
    ]
}

fn json_positions(value: &Value) -> Vec<[f64; 3]> {
    value.as_array().map(|items| items.iter().map(json_vec3).collect()).unwrap_or_default()
}

fn near(prop: &str, what: &str, got: f64, want: f64, tol: f64) {
    assert!(
        got.is_finite() && (got - want).abs() <= tol,
        "{prop}: {what}: got {got}, want {want} (tolerance {tol})"
    );
}

fn near_rel(prop: &str, what: &str, got: f64, want: f64, rel: f64) {
    near(prop, what, got, want, want.abs() * rel + 1e-9);
}

fn volume(prop: &str, v: &Value) -> f64 {
    let vol = json_num(&v["signed_volume"]);
    assert!(vol.is_finite(), "{prop}: non-finite signed_volume: {v}");
    vol
}

fn assert_closed(prop: &str, what: &str, v: &Value) {
    assert_eq!(v["watertight"].as_bool(), Some(true), "{prop}: {what}: not watertight: {v}");
    assert_eq!(v["boundary_edges"].as_u64(), Some(0), "{prop}: {what}: boundary edges: {v}");
    assert_eq!(v["non_manifold_edges"].as_u64(), Some(0), "{prop}: {what}: non-manifold: {v}");
    assert!(json_num(&v["signed_volume"]) > 0.0, "{prop}: {what}: non-positive volume: {v}");
}

fn bounds_near(prop: &str, what: &str, v: &Value, min: [f64; 3], max: [f64; 3], tol: f64) {
    let lo = json_vec3(&v["bbox"]["min"]);
    let hi = json_vec3(&v["bbox"]["max"]);
    for axis in 0..3 {
        near(prop, &format!("{what} min[{axis}]"), lo[axis], min[axis], tol);
        near(prop, &format!("{what} max[{axis}]"), hi[axis], max[axis], tol);
    }
}

fn scene_names(sb: &Sandbox, session: &str, prop: &str) -> Vec<String> {
    let detail = ok_json(sb, session, "scene.inspect", json!({"detail": true}), prop);
    detail["objects"]
        .as_array()
        .map(|rows| rows.iter().filter_map(|r| r["name"].as_str().map(str::to_owned)).collect())
        .unwrap_or_default()
}

fn object_modifier_names(sb: &Sandbox, session: &str, name: &str, prop: &str) -> Vec<String> {
    let detail = ok_json(sb, session, "scene.object_inspect", json!({"name": name}), prop);
    detail["modifiers"]
        .as_array()
        .map(|items| items.iter().filter_map(|m| m["name"].as_str().map(str::to_owned)).collect())
        .unwrap_or_default()
}

fn eval_mesh(sb: &Sandbox, session: &str, objects: &[&str], solver: &str, prop: &str) -> Value {
    ok_json(sb, session, "mesh.evaluate", json!({"objects": objects, "solver": solver}), prop)
}

fn eval_positions(sb: &Sandbox, session: &str, name: &str, prop: &str) -> Vec<[f64; 3]> {
    let out = eval_mesh(sb, session, &[name], "BLENDER", prop);
    json_positions(&out["results"][0]["positions"])
}

fn assert_positions_near(prop: &str, what: &str, got: &[[f64; 3]], want: &[[f64; 3]], tol: f64) {
    assert_eq!(got.len(), want.len(), "{prop}: {what}: position count mismatch");
    for (index, (a, b)) in got.iter().zip(want).enumerate() {
        for axis in 0..3 {
            near(prop, &format!("{what}[{index}][{axis}]"), a[axis], b[axis], tol);
        }
    }
}

fn box_args(name: &str, dims: [f64; 3], loc: [f64; 3]) -> Vec<(String, String)> {
    vec![
        arg_s("name", name),
        arg_f("x", dims[0]),
        arg_f("y", dims[1]),
        arg_f("z", dims[2]),
        arg_f("px", loc[0]),
        arg_f("py", loc[1]),
        arg_f("pz", loc[2]),
        arg_f("sx", 1.0),
        arg_f("sy", 1.0),
        arg_f("sz", 1.0),
    ]
}

// ---------------------------------------------------------------------------
// Blood scripts
// ---------------------------------------------------------------------------

const CREATE_BOX_SCRIPT: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let name = baku.arg_str("name", "Box")
    let x = baku.arg_f32("x", 1.0)
    let y = baku.arg_f32("y", 1.0)
    let z = baku.arg_f32("z", 1.0)
    let px = baku.arg_f32("px", 0.0)
    let py = baku.arg_f32("py", 0.0)
    let pz = baku.arg_f32("pz", 0.0)
    let sx = baku.arg_f32("sx", 1.0)
    let sy = baku.arg_f32("sy", 1.0)
    let sz = baku.arg_f32("sz", 1.0)
    let _ = s.box(name, x, y, z)?.at(px, py, pz)?.scale(sx, sy, sz)?
}
"#;

const PRIMS_SCRIPT: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let bx = baku.arg_f32("bx", 1.0)
    let by = baku.arg_f32("by", 1.0)
    let bz = baku.arg_f32("bz", 1.0)
    let r = baku.arg_f32("r", 0.5)
    let h = baku.arg_f32("h", 1.0)
    let segs = baku.arg_u32("segs", 16u32)
    let _ = s.box("P_Box", bx, by, bz)?
    let _ = s.plane("P_Plane", bx, by)?
    let _ = s.sphere("P_Sphere", r, segs)?
    let _ = s.cylinder("P_Cyl", r, h, segs)?
    let _ = s.cone("P_Cone", r, h, segs)?
    let _ = s.tube("P_Tube", r, r * 0.5, h, segs)?
    let _ = s.rounded_box("P_RBox", bx, by, bz, 0.1, 3u32)?
    let _ = s.lathe("P_Lathe", [r * 0.5, -h * 0.5, r, -h * 0.5, r, h * 0.5, r * 0.5, h * 0.5], segs, true)?
    let _ = s.sweep("P_Sweep", [-0.1, -0.1, 0.1, -0.1, 0.1, 0.1, -0.1, 0.1], [0.0, 0.0, 0.0, 0.0, 0.0, 1.0])?
    let _ = s.mesh("P_Tetra", [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0], [0u32, 2u32, 1u32, 0u32, 1u32, 3u32, 1u32, 2u32, 3u32, 2u32, 0u32, 3u32])?
}
"#;

const SPHERE_SCRIPT: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let r = baku.arg_f32("r", 0.5)
    let segs = baku.arg_u32("segs", 24u32)
    let _ = s.sphere("S", r, segs)?
}
"#;

const OPEN_PLANE_SCRIPT: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let _ = s.plane("OpenPlane", 1.0, 1.0)?
}
"#;

const EXPORT_OBJ_SCRIPT: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    s.object("I")?.delete()?
    s.object("U")?.delete()?
    s.export_asset_ex(baku.arg_str("path", "out.obj"), baku.ExportOptions { animations: false, objects: ["D"] })?
}
"#;

const INSPECT_SCRIPT: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let _ = s.box("Box", 1.0, 1.0, 1.0)?.at(2.0, 0.0, 0.0)?.scale(2.0, 2.0, 2.0)?
    let _ = s.plane("Plane", 1.0, 1.0)?
    let _ = s.mesh("Flip", [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0], [0u32, 1u32, 2u32, 0u32, 3u32, 1u32, 1u32, 3u32, 2u32, 2u32, 3u32, 0u32])?
    let _ = s.mesh("Two",
        [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0,
         2.0, 0.0, 0.0, 3.0, 0.0, 0.0, 2.0, 1.0, 0.0, 2.0, 0.0, 1.0],
        [0u32, 2u32, 1u32, 0u32, 1u32, 3u32, 1u32, 2u32, 3u32, 2u32, 0u32, 3u32,
         4u32, 6u32, 5u32, 4u32, 5u32, 7u32, 5u32, 6u32, 7u32, 6u32, 4u32, 7u32])?
    let _ = s.lathe("Torus", [0.3, -0.5, 0.5, -0.5, 0.5, 0.5, 0.3, 0.5], 24u32, true)?
    let _ = s.box("Stack", 1.0, 1.0, 1.0)?.add_modifier("Sub", baku.ModifierSpec { kind: baku.ModifierKind.Subsurf, count: 1u32 })?
}
"#;

const CHAIN_SCRIPT: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let _ = s.box("BB", 1.0, 1.0, 1.0)?.bevel(0.05, 2u32)?
    let _ = s.box("SS", 1.0, 1.0, 1.0)?.subsurf(1u32)?
    let _ = s.box("SD", 1.0, 1.0, 1.0)?.subdivide(1u32, 0.0)?
    let _ = s.plane("EX", 1.0, 1.0)?.extrude([0.0, 0.0, 0.2], 1.0)?
    let _ = s.plane("SO", 1.0, 1.0)?.solidify(0.05, 0.0)?
    let _ = s.box("SM", 1.0, 1.0, 1.0)?.smooth_verts(0.3, 2u32)?
    let _ = s.box("RC", 1.0, 1.0, 1.0)?.recalc_normals(false)?
    let _ = s.mesh("MG", [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 0.0], [0u32, 1u32, 2u32, 3u32, 4u32, 5u32])?.merge_by_distance(0.001)?
    let _ = s.box("MR", 1.0, 1.0, 1.0)?.at(0.75, 0.0, 0.0)?.mirror_axes(baku.BA_AXIS_X)?
    let _ = s.box("AR", 1.0, 1.0, 1.0)?.array(3u32, [1.5, 0.0, 0.0])?
    let _ = s.box("CH", 1.0, 1.0, 1.0)?
        .bevel_ex(0.05, 2u32, 0.5, false)?
        .subdivide(1u32, 0.0)?
        .smooth_verts(0.2, 1u32)?
        .recalc_normals(false)?
        .merge_by_distance(0.00001)?
    let _ = s.box("Stack", 1.0, 1.0, 1.0)?
}
"#;

const MOD_SCRIPT: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let step = baku.arg_str("step", "add")
    let level = baku.arg_f32("level", 1.0)
    let o = s.object("Stack")?
    if step == "add" {
        let _ = o.add_modifier("Sub", baku.ModifierSpec { kind: baku.ModifierKind.Subsurf, count: 1u32 })?
    } else if step == "set" {
        let _ = o.set_modifier_param("Sub", "levels", level)?
        let _ = o.set_modifier_param("Sub", "render_levels", level)?
    } else if step == "bevel" {
        let _ = o.add_modifier("Bevel", baku.ModifierSpec { kind: baku.ModifierKind.Bevel, param0: 0.05, count: 2u32 })?
    } else if step == "remove" {
        let _ = o.remove_modifier("Sub")?
    } else if step == "apply" {
        let _ = o.apply_modifiers()?
    } else if step == "clear" {
        let _ = o.clear_modifiers()?
    } else if step == "remove_missing" {
        let _ = o.remove_modifier("NoSuch")?
    } else {
        let _ = o.set_modifier_param("NoSuch", "levels", level)?
    }
}
"#;

const JOIN_SCRIPT: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let a = s.box("A", 1.0, 1.0, 1.0)?
    let b = s.box("B", 1.0, 1.0, 1.0)?.at(2.0, 0.0, 0.0)?
    let _ = a.join([b])?
    let _ = s.box("U", 1.0, 1.0, 1.0)?.uv_unwrap("UVMap", "box", 0.0)?
    let k0 = s.box("K0", 1.0, 1.0, 1.0)?
    let k1 = s.box("K1", 1.0, 1.0, 1.0)?
    let lift: [f32] = [-0.5, -0.5, -0.5, 0.5, -0.5, -0.5, 0.5, 0.5, -0.5, -0.5, 0.5, -0.5,
                        -0.5, -0.5, 1.0, 0.5, -0.5, 1.0, 0.5, 0.5, 1.0, -0.5, 0.5, 1.0]
    let sk = k1.shape_key("Lift", lift)?
    let _ = sk.set(1.0)?
    let sk0 = k0.shape_key("Lift", lift)?
    let _ = sk0.set(0.0)?
}
"#;

const KEYED_SCRIPT: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let k = s.box("Keyed", 1.0, 1.0, 1.0)?
    let shape: [f32] = [-0.5, -0.5, -0.5, 0.5, -0.5, -0.5, 0.5, 0.5, -0.5, -0.5, 0.5, -0.5,
                        -0.5, -0.5, 0.5, 0.5, -0.5, 0.5, 0.5, 0.5, 0.5, -0.5, 0.5, 0.5]
    let _ = k.shape_key("Key", shape)?
}
"#;

// ---------------------------------------------------------------------------
// P-BB-07-1: procedural primitives and custom s.mesh geometry
// ---------------------------------------------------------------------------

#[test]
fn p_bb_07_1_primitives_and_custom_mesh() {
    let prop = "P-BB-07-1";
    let sb = Sandbox::new("t07-p1").expect("sandbox");
    let generator = gens::tuple((
        gens::f32_range(0.6..=2.0),
        gens::f32_range(0.6..=2.0),
        gens::f32_range(0.6..=2.0),
        gens::f32_range(0.5..=1.2),
        gens::f32_range(0.5..=1.5),
        gens::u32_range(16..=32),
    ));
    bb_property(prop, 4, generator, |_cx, (bx, by, bz, r, h, segs)| {
        let (bx, by, bz, r, h) = (round4(bx), round4(by), round4(bz), round4(r), round4(h));
        let args = vec![
            arg_f("bx", bx), arg_f("by", by), arg_f("bz", bz), arg_f("r", r),
            arg_f("h", h), arg_s("segs", &segs.to_string()),
        ];
        run_blood(&sb, "t07p1", PRIMS_SCRIPT, true, &args, prop);
        let pi = std::f64::consts::PI;

        let boxv = inspect_mesh(&sb, "t07p1", "P_Box", prop);
        assert_closed(prop, "box", &boxv);
        assert_eq!(boxv["genus"].as_u64(), Some(0));
        near_rel(prop, "box volume", volume(prop, &boxv), bx * by * bz, 1e-4);
        bounds_near(prop, "box", &boxv, [-bx / 2.0, -by / 2.0, -bz / 2.0],
                    [bx / 2.0, by / 2.0, bz / 2.0], 1e-3);

        let plane = inspect_mesh(&sb, "t07p1", "P_Plane", prop);
        assert_eq!(plane["watertight"].as_bool(), Some(false));
        assert_eq!(plane["vertices"].as_u64(), Some(4));
        assert_eq!(plane["triangles"].as_u64(), Some(2));
        assert_eq!(plane["boundary_edges"].as_u64(), Some(4));
        assert!(plane["genus"].is_null());

        let sphere = inspect_mesh(&sb, "t07p1", "P_Sphere", prop);
        assert_closed(prop, "sphere", &sphere);
        assert_eq!(sphere["genus"].as_u64(), Some(0));
        near_rel(prop, "sphere volume", volume(prop, &sphere), 4.0 / 3.0 * pi * r * r * r, 0.22);
        bounds_near(prop, "sphere", &sphere, [-r, -r, -r], [r, r, r], 0.03 * r + 1e-3);

        let cyl = inspect_mesh(&sb, "t07p1", "P_Cyl", prop);
        assert_closed(prop, "cylinder", &cyl);
        near_rel(prop, "cylinder volume", volume(prop, &cyl), pi * r * r * h, 0.08);
        bounds_near(prop, "cylinder", &cyl, [-r, -r, -h / 2.0], [r, r, h / 2.0], 0.02 * r + 1e-3);

        let cone = inspect_mesh(&sb, "t07p1", "P_Cone", prop);
        assert_closed(prop, "cone", &cone);
        near_rel(prop, "cone volume", volume(prop, &cone), pi * r * r * h / 3.0, 0.08);
        bounds_near(prop, "cone", &cone, [-r, -r, -h / 2.0], [r, r, h / 2.0], 0.02 * r + 1e-3);

        let tube = inspect_mesh(&sb, "t07p1", "P_Tube", prop);
        assert_closed(prop, "tube", &tube);
        assert_eq!(tube["genus"].as_u64(), Some(1));
        near_rel(prop, "tube volume", volume(prop, &tube), 0.75 * pi * r * r * h, 0.08);

        let rbox = inspect_mesh(&sb, "t07p1", "P_RBox", prop);
        assert_closed(prop, "rounded_box", &rbox);
        let box_vol = bx * by * bz;
        let rbox_vol = volume(prop, &rbox);
        assert!((0.78 * box_vol..1.01 * box_vol).contains(&rbox_vol), "{prop}: rbox vol {rbox_vol}");
        bounds_near(prop, "rounded_box", &rbox, [-bx / 2.0, -by / 2.0, -bz / 2.0],
                    [bx / 2.0, by / 2.0, bz / 2.0], 0.01);

        let lathe = inspect_mesh(&sb, "t07p1", "P_Lathe", prop);
        assert_closed(prop, "lathe", &lathe);
        assert_eq!(lathe["genus"].as_u64(), Some(1));
        near_rel(prop, "lathe volume", volume(prop, &lathe), 0.75 * pi * r * r * h, 0.07);
        bounds_near(prop, "lathe", &lathe, [-r, -r, -h / 2.0], [r, r, h / 2.0], 0.02 * r + 1e-3);

        let sweep = inspect_mesh(&sb, "t07p1", "P_Sweep", prop);
        assert_closed(prop, "sweep", &sweep);
        assert_eq!(sweep["genus"].as_u64(), Some(0));
        near_rel(prop, "sweep volume", volume(prop, &sweep), 0.04, 0.05);
        bounds_near(prop, "sweep", &sweep, [-0.1, -0.1, 0.0], [0.1, 0.1, 1.0], 0.01);

        let tetra = inspect_mesh(&sb, "t07p1", "P_Tetra", prop);
        assert_closed(prop, "tetra", &tetra);
        assert_eq!(tetra["genus"].as_u64(), Some(0));
        near(prop, "tetra volume", volume(prop, &tetra), 1.0 / 6.0, 1e-4);
        bounds_near(prop, "tetra", &tetra, [0.0, 0.0, 0.0], [1.0, 1.0, 1.0], 1e-4);
    })
    .check();
}

// ---------------------------------------------------------------------------
// P-BB-07-2: mesh.from_buffers roundtrip, Y-up rotation, atomic rejection
// ---------------------------------------------------------------------------

#[test]
fn p_bb_07_2_from_buffers_roundtrip_and_atomic() {
    let prop = "P-BB-07-2";
    let sb = Sandbox::new("t07-p2").expect("sandbox");
    let generator = gens::tuple((
        gens::f32_range(0.5..=2.0),
        gens::f32_range(-1.0..=1.0),
        gens::f32_range(-1.0..=1.0),
        gens::f32_range(-1.0..=1.0),
        gens::bool(),
    ));
    bb_property(prop, 5, generator, |_cx, (scale, ox, oy, oz, up_y)| {
        let (scale, ox, oy, oz) = (round4(scale), round4(ox), round4(oy), round4(oz));
        reset_scene(&sb, "t07p2", prop);
        let logical = [
            [ox, oy, oz],
            [ox + scale, oy, oz],
            [ox, oy + scale, oz],
            [ox, oy, oz + scale],
        ];
        let mut flat = Vec::with_capacity(12);
        for p in logical {
            if up_y { flat.extend([p[0], p[2], -p[1]]); } else { flat.extend(p); }
        }
        let mut params = json!({
            "name": "Tetra",
            "positions": flat,
            "indices": [0, 2, 1, 0, 1, 3, 1, 2, 3, 2, 0, 3],
        });
        if up_y { params["up_axis"] = json!("Y"); }
        let out = ok_json(&sb, "t07p2", "mesh.from_buffers", params, prop);
        assert_eq!(out["object"].as_str(), Some("Tetra"));
        assert_eq!(out["mesh"].as_str(), Some("Tetra"));
        assert_eq!(out["vertices"].as_u64(), Some(4));
        assert_eq!(out["triangles"].as_u64(), Some(4));
        assert_eq!(out["up_axis"].as_str(), Some(if up_y { "Y" } else { "Z" }));
        assert_eq!(out["has_normals"].as_bool(), Some(false));
        assert_eq!(out["uv_layers"], json!([]));
        assert_eq!(out["color_layers"], json!([]));
        assert_eq!(out["attributes"], json!([]));
        let mut min = [f64::INFINITY; 3];
        let mut max = [f64::NEG_INFINITY; 3];
        for p in logical {
            for axis in 0..3 {
                min[axis] = min[axis].min(p[axis]);
                max[axis] = max[axis].max(p[axis]);
            }
        }
        let got_min = json_vec3(&out["bounds_min"]);
        let got_max = json_vec3(&out["bounds_max"]);
        for axis in 0..3 {
            near(prop, "bounds_min", got_min[axis], min[axis], 1e-4);
            near(prop, "bounds_max", got_max[axis], max[axis], 1e-4);
        }
        let inspected = inspect_mesh(&sb, "t07p2", "Tetra", prop);
        assert_closed(prop, "tetra", &inspected);
        assert_eq!(inspected["genus"].as_u64(), Some(0));
        assert_eq!(inspected["connected_components"].as_u64(), Some(1));
        near_rel(prop, "tetra volume", volume(prop, &inspected), scale * scale * scale / 6.0, 1e-3);
        bounds_near(prop, "tetra", &inspected, min, max, 1e-3);

        let mut truncated = flat.clone();
        truncated.truncate(truncated.len() - 4);
        expect_err(&sb, "t07p2", "mesh.from_buffers",
                   json!({"name": "BadTrunc", "positions": truncated}), "VALIDATION_ERROR", prop);
        expect_err(&sb, "t07p2", "mesh.from_buffers",
                   json!({"name": "BadOob", "positions": flat,
                          "indices": [0, 2, 1, 0, 1, 9, 1, 2, 3, 2, 0, 3]}), "VALIDATION_ERROR", prop);
        let mut infinite = flat.clone();
        infinite[0] = 1e39;
        expect_err(&sb, "t07p2", "mesh.from_buffers",
                   json!({"name": "BadInf", "positions": infinite}), "VALIDATION_ERROR", prop);
        let names = scene_names(&sb, "t07p2", prop);
        assert_eq!(names, vec!["Tetra".to_owned()], "{prop}: rejected buffers created objects");
        let after = inspect_mesh(&sb, "t07p2", "Tetra", prop);
        near(prop, "unchanged volume", volume(prop, &after), volume(prop, &inspected), 1e-6);
    })
    .check();
}

// ---------------------------------------------------------------------------
// P-BB-07-3: mesh.bmesh_ops transform/scale/triangulate and rollback
// ---------------------------------------------------------------------------

#[test]
fn p_bb_07_3_bmesh_ops_transform_scale_rollback() {
    let prop = "P-BB-07-3";
    let sb = Sandbox::new("t07-p3").expect("sandbox");
    let generator = gens::tuple((
        gens::i32_range(-4..=4),
        gens::i32_range(-4..=4),
        gens::i32_range(-4..=4),
        gens::f32_range(0.4..=1.6),
    ));
    bb_property(prop, 6, generator, |_cx, (xi, yi, zi, scale)| {
        let (tx, ty, tz) = (xi as f64 * 0.25, yi as f64 * 0.25, zi as f64 * 0.25);
        let scale = round4(scale);
        run_blood(&sb, "t07p3", CREATE_BOX_SCRIPT, true,
                  &box_args("B", [1.0, 1.0, 1.0], [0.0, 0.0, 0.0]), prop);
        let out = ok_json(&sb, "t07p3", "mesh.bmesh_ops", json!({
            "object": "B",
            "ops": [
                {"op": "transform", "translate": [tx, ty, tz]},
                {"op": "scale_verts", "scale": scale},
                {"op": "triangulate"},
            ],
        }), prop);
        assert_eq!(out["object"].as_str(), Some("B"));
        assert_eq!(out["vertices"].as_u64(), Some(8));
        assert_eq!(out["edges"].as_u64(), Some(18));
        assert_eq!(out["polygons"].as_u64(), Some(12));
        assert_eq!(out["ops_applied"], json!(["transform", "scale_verts", "triangulate"]));
        let center = [scale * tx, scale * ty, scale * tz];
        let half = scale * 0.5;
        let want_min = [center[0] - half, center[1] - half, center[2] - half];
        let want_max = [center[0] + half, center[1] + half, center[2] + half];
        for axis in 0..3 {
            near(prop, &format!("bbox min[{axis}]"), json_num(&out["bbox"]["min"][axis]), want_min[axis], 2e-3);
            near(prop, &format!("bbox max[{axis}]"), json_num(&out["bbox"]["max"][axis]), want_max[axis], 2e-3);
        }
        let inspected = inspect_mesh(&sb, "t07p3", "B", prop);
        assert_closed(prop, "triangulated box", &inspected);
        assert_eq!(inspected["triangles"].as_u64(), Some(12));
        assert_eq!(inspected["vertices"].as_u64(), Some(8));
        near_rel(prop, "cube volume", volume(prop, &inspected), scale * scale * scale, 5e-3);
        bounds_near(prop, "inspected", &inspected, want_min, want_max, 2e-3);

        let before = eval_positions(&sb, "t07p3", "B", prop);
        expect_err(&sb, "t07p3", "mesh.bmesh_ops", json!({
            "object": "B",
            "ops": [
                {"op": "transform", "translate": [0.5, 0.0, 0.0]},
                {"op": "inset", "thickness": 0.1, "selection": {"faces": [999]}},
            ],
        }), "VALIDATION_ERROR", prop);
        expect_err(&sb, "t07p3", "mesh.bmesh_ops",
                   json!({"object": "B", "ops": [{"op": "noise_displace", "strength": 1e39}]}),
                   "VALIDATION_ERROR", prop);
        let after = eval_positions(&sb, "t07p3", "B", prop);
        assert_positions_near(prop, "rollback positions", &after, &before, 1e-6);
        bounds_near(prop, "unchanged", &inspect_mesh(&sb, "t07p3", "B", prop), want_min, want_max, 2e-3);
    })
    .check();
}

// ---------------------------------------------------------------------------
// P-BB-07-4: native CPU CSG boolean volume algebra and export topology
// ---------------------------------------------------------------------------

fn boxes_operand(w: f64, h: f64, d: f64, center: [f64; 3]) -> Value {
    json!({"type": "box", "size": [w, h, d], "center": center})
}

fn bool_result(
    sb: &Sandbox,
    session: &str,
    operation: &str,
    name: &str,
    base: Value,
    cutters: Value,
    prop: &str,
) -> Value {
    ok_json(sb, session, "mesh.boolean", json!({
        "operation": operation, "base": base, "cutters": cutters, "name": name,
    }), prop)
}

#[test]
fn p_bb_07_4_boolean_csg_volume_algebra() {
    let prop = "P-BB-07-4";
    let sb = Sandbox::new("t07-p4").expect("sandbox");
    let generator = gens::tuple((
        gens::f32_range(1.2..=2.0),
        gens::f32_range(1.2..=2.0),
        gens::f32_range(1.2..=2.0),
        gens::f32_range(0.2..=0.7),
    ));
    bb_property(prop, 4, generator, |_cx, (w, h, d, frac)| {
        let (w, h, d, frac) = (round4(w), round4(h), round4(d), round4(frac));
        let shift = (w * frac * 1000.0).round() / 1000.0;
        let single = w * h * d;
        let overlap = (w - shift) * h * d;
        reset_scene(&sb, "t07p4", prop);
        let base = boxes_operand(w, h, d, [0.0, 0.0, 0.0]);
        let cutter = boxes_operand(w, h, d, [shift, 0.0, 0.0]);
        for (operation, name, want) in [
            ("intersect", "I", overlap),
            ("union", "U", 2.0 * single - overlap),
            ("difference", "D", single - overlap),
        ] {
            let out = bool_result(&sb, "t07p4", operation, name, base.clone(), cutter.clone(), prop);
            assert_eq!(out["object"].as_str(), Some(name));
            assert_closed(prop, operation, &out);
            assert_eq!(out["boundary_edges"].as_u64(), Some(0));
            assert_eq!(out["non_manifold_edges"].as_u64(), Some(0));
            assert_eq!(out["connected_components"].as_u64(), Some(1));
            assert_eq!(out["genus"].as_u64(), Some(0));
            near(prop, &format!("{operation} volume"), volume(prop, &out), want, 2e-3);
            let inspected = inspect_mesh(&sb, "t07p4", name, prop);
            near(prop, &format!("{operation} inspect"), volume(prop, &inspected), want, 2e-3);
            assert_eq!(inspected["triangles"].as_u64(), out["triangles"].as_u64());
            assert_eq!(inspected["vertices"].as_u64(), out["vertices"].as_u64());
        }

        let glb_path = sb.path("t07_union.glb");
        let glb_path_s = glb_path.to_string_lossy().into_owned();
        let exported = ok_json(&sb, "t07p4", "export.glb",
                               json!({"objects": ["U"], "path": glb_path_s}), prop);
        assert_eq!(exported["objects"].as_u64(), Some(1));
        assert_eq!(exported["non_manifold_edges"].as_u64(), Some(0));
        let glb = read_glb(&glb_path).expect("read GLB");
        let mesh = glb.extract_mesh(0).expect("extract GLB mesh");
        assert!(mesh.all_finite());
        assert!(!mesh.normals.is_empty());
        assert!(mesh.unit_normals_ok(1e-3), "{prop}: GLB normals not unit");
        let welded = mesh.welded(1e-5);
        assert!(welded.is_watertight_closed(), "{prop}: GLB not closed: {:?}", welded.edge_stats());
        near(prop, "GLB welded volume", welded.signed_volume(), 2.0 * single - overlap, 3e-3);

        let obj_path = sb.path("t07_diff.obj");
        let obj_path_s = obj_path.to_string_lossy().into_owned();
        run_blood(&sb, "t07p4", EXPORT_OBJ_SCRIPT, false, &[arg_s("path", &obj_path_s)], prop);
        let obj_mesh = read_obj(&obj_path).expect("read OBJ");
        assert!(obj_mesh.all_finite());
        let obj_welded = obj_mesh.welded(1e-5);
        assert!(obj_welded.is_watertight_closed(), "{prop}: OBJ not closed: {:?}", obj_welded.edge_stats());
        near(prop, "OBJ welded volume", obj_welded.signed_volume().abs(), single - overlap, 5e-3);
    })
    .check();

    reset_scene(&sb, "t07p4", prop);
    let empty = bool_result(&sb, "t07p4", "intersect", "Empty",
        boxes_operand(1.0, 1.0, 1.0, [0.0, 0.0, 0.0]),
        boxes_operand(1.0, 1.0, 1.0, [5.0, 0.0, 0.0]), prop);
    assert!(empty["object"].is_null());
    assert_eq!(empty["vertices"].as_u64(), Some(0));
    assert_eq!(empty["triangles"].as_u64(), Some(0));
    expect_err(&sb, "t07p4", "mesh.inspect", json!({"object": "Empty"}), "NOT_FOUND", prop);

    let cutters = json!([
        {"type": "box", "size": [1.0, 1.0, 1.0], "center": [-1.0, 0.0, 0.0]},
        {"type": "box", "size": [1.0, 1.0, 1.0], "center": [1.0, 0.0, 0.0]},
    ]);
    let cut2 = bool_result(&sb, "t07p4", "difference", "Cut2",
        boxes_operand(4.0, 4.0, 4.0, [0.0, 0.0, 0.0]), cutters, prop);
    assert_closed(prop, "Cut2", &cut2);
    near(prop, "Cut2 volume", volume(prop, &cut2), 62.0, 1e-2);
    let duplicated = bool_result(&sb, "t07p4", "union", "Cut2",
        boxes_operand(1.0, 1.0, 1.0, [0.0, 0.0, 0.0]),
        boxes_operand(1.0, 1.0, 1.0, [0.5, 0.0, 0.0]), prop);
    assert_eq!(duplicated["object"].as_str(), Some("Cut2.001"));

    run_blood(&sb, "t07p4", OPEN_PLANE_SCRIPT, false, &[], prop);
    expect_err(&sb, "t07p4", "mesh.boolean", json!({
        "operation": "difference", "base": "OpenPlane",
        "cutters": {"type": "box", "size": [1.0, 1.0, 1.0]}, "name": "OpenCut",
    }), "VALIDATION_ERROR", prop);
    expect_err(&sb, "t07p4", "mesh.boolean", json!({
        "operation": "xor",
        "base": {"type": "box", "size": [1.0, 1.0, 1.0]},
        "cutters": {"type": "box", "size": [1.0, 1.0, 1.0]},
    }), "VALIDATION_ERROR", prop);
}

// ---------------------------------------------------------------------------
// P-BB-07-5: sculpt strokes displacement and finiteness
// ---------------------------------------------------------------------------

#[test]
fn p_bb_07_5_sculpt_stroke_displacement() {
    let prop = "P-BB-07-5";
    let sb = Sandbox::new("t07-p5").expect("sandbox");
    let generator = gens::tuple((
        gens::u32_range(0..=3),
        gens::f32_range(0.05..=0.8),
        gens::f32_range(0.35..=0.6),
        gens::bool(),
    ));
    bb_property(prop, 5, generator, |_cx, (kind, param, radius, mirror)| {
        let radius = round4(radius);
        let param = round4(param);
        run_blood(&sb, "t07p5", SPHERE_SCRIPT, true, &[], prop);
        let before = eval_positions(&sb, "t07p5", "S", prop);
        let strength = round4((0.02 + param * 0.05) as f32);
        let (op, mut stroke) = match kind {
            0 => ("inflate", json!({"op": "inflate", "at": [0.5, 0.0, 0.0], "radius": radius, "strength": strength})),
            1 => ("deflate", json!({"op": "deflate", "at": [0.5, 0.0, 0.0], "radius": radius, "strength": strength})),
            2 => ("grab", json!({"op": "grab", "at": [0.5, 0.0, 0.0], "radius": radius,
                                 "delta": [strength, 0.0, 0.0]})),
            _ => ("clay", json!({"op": "clay", "at": [0.5, 0.0, 0.0], "radius": radius, "strength": strength})),
        };
        if mirror { stroke["mirror"] = json!("x"); }
        let out = ok_json(&sb, "t07p5", "mesh.sculpt_strokes",
                          json!({"object": "S", "strokes": [stroke]}), prop);
        assert_eq!(out["object"].as_str(), Some("S"));
        assert_eq!(out["strokes_applied"].as_u64(), Some(1));
        assert!(out["vertices_affected"].as_u64().unwrap_or(0) > 0, "{prop}: {op} no vertices");
        let max_mm = json_num(&out["max_displacement_mm"]);
        assert!(max_mm.is_finite() && max_mm > 0.0, "{prop}: {op} displacement {max_mm}");
        let dmin = json_vec3(&out["bounds_delta"]["min"]);
        let dmax = json_vec3(&out["bounds_delta"]["max"]);
        assert!(dmin.iter().chain(dmax.iter()).all(|v| v.is_finite()));
        if op == "grab" {
            assert!(dmax[0] > strength * 0.25, "{prop}: grab delta x {} too small", dmax[0]);
        }
        let after = eval_positions(&sb, "t07p5", "S", prop);
        assert_eq!(after.len(), before.len());
        let mut computed_max = 0.0f64;
        for (a, b) in after.iter().zip(&before) {
            assert!(a.iter().all(|v| v.is_finite()), "{prop}: {op} non-finite position");
            let d = ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)).sqrt();
            computed_max = computed_max.max(d);
        }
        assert!(computed_max > 1e-5, "{prop}: {op} no measurable displacement");
        near(prop, "max_displacement_mm", max_mm, computed_max * 1000.0, 0.5);
    })
    .check();
}

// ---------------------------------------------------------------------------
// mesh.from_buffers: attributes, validation, replace and rollback
// ---------------------------------------------------------------------------

#[test]
fn mesh_from_buffers_validation_and_replace() {
    let prop = "P-BB-07-6";
    let sb = Sandbox::new("t07-6").expect("sandbox");
    reset_scene(&sb, "t07", prop);
    let positions = json!([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]);
    let indices = json!([0, 2, 1, 0, 1, 3, 1, 2, 3, 2, 0, 3]);
    let attrs = json!({
        "id": {"data": [10, 20, 30, 40], "domain": "POINT", "type": "INT"},
        "face_tint": {"data": [0.1, 0.2, 0.3, 0.4], "domain": "FACE", "type": "FLOAT"},
        "corner_w": {"data": vec![0.5f64; 12], "domain": "CORNER", "type": "FLOAT"},
        "tint": [1, 2, 3, 4, 5, 6, 7, 8],
    });
    let rich = ok_json(&sb, "t07", "mesh.from_buffers", json!({
        "name": "Rich", "positions": positions, "indices": indices,
        "normals": [0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0],
        "uvs": [0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.25, 0.75],
        "colors": [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0],
        "attributes": attrs,
    }), prop);
    assert_eq!(rich["object"].as_str(), Some("Rich"));
    assert_eq!(rich["vertices"].as_u64(), Some(4));
    assert_eq!(rich["triangles"].as_u64(), Some(4));
    assert_eq!(rich["has_normals"].as_bool(), Some(true));
    assert_eq!(rich["uv_layers"], json!(["UVMap"]));
    assert_eq!(rich["color_layers"], json!(["Color"]));
    let names: BTreeSet<String> = rich["attributes"].as_array().map(|items| {
        items.iter().filter_map(Value::as_str).map(str::to_owned).collect()
    }).unwrap_or_default();
    let expected: BTreeSet<String> = ["id", "face_tint", "corner_w", "tint"]
        .into_iter().map(str::to_owned).collect();
    assert_eq!(names, expected, "{prop}: attribute columns: {rich}");

    let glb_path = sb.path("rich.glb");
    let glb_path_s = glb_path.to_string_lossy().into_owned();
    let _ = ok_json(&sb, "t07", "export.glb", json!({"objects": ["Rich"], "path": glb_path_s}), prop);
    let glb = read_glb(&glb_path).expect("read rich GLB");
    let prim = glb.json["meshes"][0]["primitives"][0].clone();
    assert!(prim.pointer("/attributes/NORMAL").is_some(), "{prop}: no NORMAL: {prim}");
    assert!(prim.pointer("/attributes/TEXCOORD_0").is_some(), "{prop}: no TEXCOORD_0: {prim}");

    let _ = ok_json(&sb, "t07", "mesh.from_buffers",
                    json!({"name": "Base", "positions": [0, 0, 0, 1, 0, 0, 0, 1, 0]}), prop);
    let bad: Vec<Value> = vec![
        json!({"name": "BadPos", "positions": [0, 0, 0, 1, 0, 0, 0]}),
        json!({"name": "BadOob", "positions": [0, 0, 0, 1, 0, 0, 0, 1, 0], "indices": [0, 1, 9]}),
        json!({"name": "BadFewIdx", "positions": [0, 0, 0, 1, 0, 0, 0, 1, 0], "indices": [0, 1]}),
        json!({"name": "BadDup", "positions": [0, 0, 0, 1, 0, 0, 0, 1, 0], "indices": [0, 0, 1]}),
        json!({"name": "BadInf", "positions": [0, 0, 0, 1e39, 0, 0, 0, 1, 0]}),
        json!({"name": "BadNorm", "positions": [0, 0, 0, 1, 0, 0, 0, 1, 0], "normals": [0, 0, 1, 0, 0, 1]}),
        json!({"name": "BadZeroNorm", "positions": [0, 0, 0, 1, 0, 0, 0, 1, 0], "normals": [0, 0, 0, 0, 0, 0, 0, 0, 0]}),
        json!({"name": "BadUv", "positions": [0, 0, 0, 1, 0, 0, 0, 1, 0], "uvs": [0, 0, 1, 0]}),
        json!({"name": "BadColor", "positions": [0, 0, 0, 1, 0, 0, 0, 1, 0], "colors": [1, 0, 0, 0, 1]}),
        json!({"name": "BadAttrLen", "positions": [0, 0, 0, 1, 0, 0, 0, 1, 0], "attributes": {"a": {"data": [1, 2]}}}),
        json!({"name": "BadAttrDomain", "positions": [0, 0, 0, 1, 0, 0, 0, 1, 0], "attributes": {"a": {"data": [1, 2, 3], "domain": "EDGE"}}}),
        json!({"name": "BadAttrType", "positions": [0, 0, 0, 1, 0, 0, 0, 1, 0], "attributes": {"a": {"data": [1, 2, 3], "type": "BYTE"}}}),
        json!({"name": "BadAttrReserved", "positions": [0, 0, 0, 1, 0, 0, 0, 1, 0], "attributes": {"position": [1, 2, 3]}}),
        json!({"name": "BadAxis", "positions": [0, 0, 0, 1, 0, 0, 0, 1, 0], "up_axis": "X"}),
        json!({"name": "Rich", "positions": [0, 0, 0, 1, 0, 0, 0, 1, 0]}),
    ];
    for params in bad {
        expect_err(&sb, "t07", "mesh.from_buffers", params, "VALIDATION_ERROR", prop);
    }
    let names_after = scene_names(&sb, "t07", prop);
    assert!(!names_after.iter().any(|n| n.starts_with("Bad")), "{prop}: left objects: {names_after:?}");
    assert!(names_after.iter().any(|n| n.as_str() == "Rich"));
    assert_eq!(inspect_mesh(&sb, "t07", "Rich", prop)["triangles"].as_u64(), Some(4));

    expect_err(&sb, "t07", "mesh.from_buffers",
               json!({"name": "Rich", "replace": true, "positions": [0, 0, 0, 1, 0, 0, 0]}),
               "VALIDATION_ERROR", prop);
    assert_eq!(inspect_mesh(&sb, "t07", "Rich", prop)["triangles"].as_u64(), Some(4));
    let octa = [0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, -1.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, -1.0];
    let replaced = ok_json(&sb, "t07", "mesh.from_buffers", json!({
        "name": "Rich", "replace": true, "positions": octa,
        "indices": [0, 1, 2, 0, 2, 3, 0, 3, 4, 0, 4, 1, 5, 2, 1, 5, 3, 2, 5, 4, 3, 5, 1, 4],
    }), prop);
    assert_eq!(replaced["vertices"].as_u64(), Some(6));
    assert_eq!(replaced["triangles"].as_u64(), Some(8));
    let rich2 = inspect_mesh(&sb, "t07", "Rich", prop);
    assert_closed(prop, "octa", &rich2);
    assert_eq!(rich2["vertices"].as_u64(), Some(6));
    assert_eq!(rich2["triangles"].as_u64(), Some(8));
    near(prop, "octa volume", volume(prop, &rich2), 4.0 / 3.0, 1e-4);
}

// ---------------------------------------------------------------------------
// mesh.inspect: topology, orientation, world space and modifiers
// ---------------------------------------------------------------------------

#[test]
fn mesh_inspect_topology_world_space_and_modifiers() {
    let prop = "P-BB-07-7";
    let sb = Sandbox::new("t07-7").expect("sandbox");
    run_blood(&sb, "t07", INSPECT_SCRIPT, true, &[], prop);

    let box_v = inspect_mesh(&sb, "t07", "Box", prop);
    assert_closed(prop, "Box", &box_v);
    assert_eq!(box_v["genus"].as_u64(), Some(0));
    assert_eq!(box_v["connected_components"].as_u64(), Some(1));
    near(prop, "Box volume", volume(prop, &box_v), 8.0, 1e-4);
    bounds_near(prop, "Box", &box_v, [1.0, -1.0, -1.0], [3.0, 1.0, 1.0], 1e-4);

    let plane = inspect_mesh(&sb, "t07", "Plane", prop);
    assert_eq!(plane["watertight"].as_bool(), Some(false));
    assert_eq!(plane["boundary_edges"].as_u64(), Some(4));
    assert!(plane["genus"].is_null());

    let flip = inspect_mesh(&sb, "t07", "Flip", prop);
    assert_eq!(flip["watertight"].as_bool(), Some(true));
    assert_eq!(flip["boundary_edges"].as_u64(), Some(0));
    assert_eq!(flip["non_manifold_edges"].as_u64(), Some(0));
    near(prop, "Flip volume", volume(prop, &flip), -1.0 / 6.0, 1e-4);

    let two = inspect_mesh(&sb, "t07", "Two", prop);
    assert_closed(prop, "Two", &two);
    assert_eq!(two["connected_components"].as_u64(), Some(2));
    near(prop, "Two volume", volume(prop, &two), 1.0 / 3.0, 1e-4);

    let torus = inspect_mesh(&sb, "t07", "Torus", prop);
    assert_closed(prop, "Torus", &torus);
    assert_eq!(torus["genus"].as_u64(), Some(1));
    assert_eq!(torus["connected_components"].as_u64(), Some(1));
    let want_torus = std::f64::consts::PI * (0.25 - 0.09);
    near_rel(prop, "Torus volume", volume(prop, &torus), want_torus, 0.03);

    let stack = inspect_mesh(&sb, "t07", "Stack", prop);
    assert_closed(prop, "Stack", &stack);
    assert_eq!(stack["triangles"].as_u64(), Some(72), "{prop}: subsurf level1: {stack}");
    assert_eq!(object_modifier_names(&sb, "t07", "Stack", prop), vec!["Sub".to_owned()]);

    expect_err(&sb, "t07", "mesh.inspect", json!({"object": "Nope"}), "NOT_FOUND", prop);
    expect_err(&sb, "t07", "mesh.inspect", json!({}), "VALIDATION_ERROR", prop);
}

// ---------------------------------------------------------------------------
// mesh.bmesh_ops: all operations, selections and error handling
// ---------------------------------------------------------------------------

#[test]
fn mesh_bmesh_ops_all_ops_selection_and_errors() {
    let prop = "P-BB-07-8";
    let sb = Sandbox::new("t07-8").expect("sandbox");
    run_blood(&sb, "t07", CREATE_BOX_SCRIPT, true,
              &box_args("B", [1.0, 1.0, 1.0], [0.0, 0.0, 0.0]), prop);
    let chain = ok_json(&sb, "t07", "mesh.bmesh_ops", json!({
        "object": "B",
        "ops": [
            {"op": "subdivide", "cuts": 1},
            {"op": "extrude", "offset": [0.0, 0.0, 0.2], "scale": 1.0, "selection": {"faces": [0]}},
            {"op": "inset", "thickness": 0.05, "depth": 0.02, "selection": {"faces": [0]}},
            {"op": "bevel", "offset": 0.02, "segments": 2},
            {"op": "bevel", "offset": 0.02, "segments": 1, "affect": "VERTICES", "selection": {"verts": [0, 1]}},
            {"op": "smooth", "factor": 0.3, "iterations": 1},
            {"op": "triangulate"},
        ],
    }), prop);
    assert_eq!(chain["ops_applied"],
               json!(["subdivide", "extrude", "inset", "bevel", "bevel", "smooth", "triangulate"]));
    assert!(chain["vertices"].as_u64().unwrap_or(0) > 8);
    let mesh_b = inspect_mesh(&sb, "t07", "B", prop);
    assert_eq!(mesh_b["triangles"].as_u64(), chain["polygons"].as_u64());
    assert_eq!(mesh_b["watertight"].as_bool(), Some(true), "{prop}: chain kept closed: {mesh_b}");

    for (name, dims) in [
        ("Scale", [1.0, 1.0, 1.0]), ("Move", [1.0, 1.0, 1.0]), ("Rot", [2.0, 1.0, 1.0]),
        ("N1", [1.0, 1.0, 1.0]), ("N2", [1.0, 1.0, 1.0]),
        ("Gauss", [1.0, 1.0, 1.0]), ("Shade", [1.0, 1.0, 1.0]),
    ] {
        run_blood(&sb, "t07", CREATE_BOX_SCRIPT, false,
                  &box_args(name, dims, [0.0, 0.0, 0.0]), prop);
    }

    let scaled = ok_json(&sb, "t07", "mesh.bmesh_ops", json!({
        "object": "Scale", "ops": [{"op": "scale_verts", "scale": [2.0, 1.0, 1.0], "axis_mask": "x"}],
    }), prop);
    assert_eq!(scaled["polygons"].as_u64(), Some(12));
    for axis in 0..3 {
        near(prop, &format!("scaled dim[{axis}]"),
             json_num(&scaled["bbox"]["dimensions"][axis]), [2.0, 1.0, 1.0][axis], 1e-4);
    }
    let moved = ok_json(&sb, "t07", "mesh.bmesh_ops", json!({
        "object": "Move", "ops": [{"op": "transform", "translate": [1.0, 2.0, 3.0]}],
    }), prop);
    for axis in 0..3 {
        near(prop, &format!("moved center[{axis}]"),
             json_num(&moved["bbox"]["center"][axis]), [1.0, 2.0, 3.0][axis], 1e-4);
    }
    let rotated = ok_json(&sb, "t07", "mesh.bmesh_ops", json!({
        "object": "Rot", "ops": [{"op": "transform", "rotate_degrees": [0.0, 0.0, 90.0]}],
    }), prop);
    near(prop, "rotated dim x", json_num(&rotated["bbox"]["dimensions"][0]), 1.0, 0.01);
    near(prop, "rotated dim y", json_num(&rotated["bbox"]["dimensions"][1]), 2.0, 0.01);
    near(prop, "rotated dim z", json_num(&rotated["bbox"]["dimensions"][2]), 1.0, 0.01);

    let noise_ops = json!([{"op": "noise_displace", "strength": 0.1, "scale": 2.0, "seed": 7, "octaves": 3}]);
    let n1 = ok_json(&sb, "t07", "mesh.bmesh_ops", json!({"object": "N1", "ops": noise_ops}), prop);
    let _ = ok_json(&sb, "t07", "mesh.bmesh_ops", json!({"object": "N2", "ops": noise_ops}), prop);
    assert_eq!(n1["vertices"].as_u64(), Some(8));
    let p1 = eval_positions(&sb, "t07", "N1", prop);
    let p2 = eval_positions(&sb, "t07", "N2", prop);
    assert_positions_near(prop, "noise determinism", &p1, &p2, 1e-6);
    let n1_mesh = inspect_mesh(&sb, "t07", "N1", prop);
    assert_eq!(n1_mesh["watertight"].as_bool(), Some(true));
    let n1_bounds = json_vec3(&n1_mesh["bbox"]["max"]);
    assert!(n1_bounds.iter().all(|v| v.is_finite() && v.abs() < 0.8));

    let before_gauss = eval_positions(&sb, "t07", "Gauss", prop);
    let gauss = ok_json(&sb, "t07", "mesh.bmesh_ops", json!({
        "object": "Gauss",
        "ops": [{"op": "gaussian_deform", "center": [0.5, 0.5, 0.5], "radius": 0.6, "delta": 0.1}],
    }), prop);
    assert_eq!(gauss["vertices"].as_u64(), Some(8));
    let after_gauss = eval_positions(&sb, "t07", "Gauss", prop);
    let max_move = after_gauss.iter().zip(&before_gauss).map(|(a, b)| {
        ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)).sqrt()
    }).fold(0.0f64, f64::max);
    near(prop, "gaussian delta", max_move, 0.1, 0.01);

    let shade = ok_json(&sb, "t07", "mesh.bmesh_ops", json!({
        "object": "Shade", "ops": [{"op": "set_smooth_shading", "smooth": true}],
    }), prop);
    assert_eq!(shade["vertices"].as_u64(), Some(8));
    assert_eq!(shade["polygons"].as_u64(), Some(12));

    let merged = ok_json(&sb, "t07", "mesh.from_buffers", json!({
        "name": "Patch",
        "positions": [0, 0, 0, 1, 0, 0, 1, 1, 0, 0, 0, 0, 1, 1, 0, 0, 1, 0],
        "indices": [0, 1, 2, 3, 4, 5],
    }), prop);
    assert_eq!(merged["vertices"].as_u64(), Some(6));
    let welded = ok_json(&sb, "t07", "mesh.bmesh_ops", json!({
        "object": "Patch", "ops": [{"op": "merge_by_distance", "distance": 0.001}],
    }), prop);
    assert_eq!(welded["vertices"].as_u64(), Some(4));
    assert_eq!(welded["polygons"].as_u64(), Some(2));

    let before_bad = eval_positions(&sb, "t07", "Gauss", prop);
    for (params, code) in [
        (json!({"object": "Gauss", "ops": [{"op": "subdivide", "selection": {"verts": [0]}}]}), "VALIDATION_ERROR"),
        (json!({"object": "Gauss", "ops": [{"op": "triangulate", "selection": {"verts": [0]}}]}), "VALIDATION_ERROR"),
        (json!({"object": "Gauss", "ops": [{"op": "extrude", "selection": {"faces": [99]}}]}), "VALIDATION_ERROR"),
        (json!({"object": "Gauss", "ops": [{"op": "unknown_op"}]}), "VALIDATION_ERROR"),
        (json!({"object": "Gauss", "ops": []}), "VALIDATION_ERROR"),
        (json!({"object": "Gauss", "ops": [{"op": "bevel", "segments": 0}]}), "VALIDATION_ERROR"),
        (json!({"object": "Gauss", "ops": [{"op": "merge_by_distance", "distance": 0.0}]}), "VALIDATION_ERROR"),
        (json!({"object": "Gauss", "ops": [{"op": "extrude", "scale": -1.0}]}), "VALIDATION_ERROR"),
        (json!({"object": "Nope", "ops": [{"op": "recalc_normals"}]}), "NOT_FOUND"),
    ] {
        expect_err(&sb, "t07", "mesh.bmesh_ops", params, code, prop);
    }
    let after_bad = eval_positions(&sb, "t07", "Gauss", prop);
    assert_positions_near(prop, "failed ops rollback", &after_bad, &before_bad, 1e-6);
}

// ---------------------------------------------------------------------------
// mesh.decimate
// ---------------------------------------------------------------------------

#[test]
fn mesh_decimate_reduction_bounds_and_validation() {
    let prop = "P-BB-07-9";
    let sb = Sandbox::new("t07-9").expect("sandbox");
    run_blood(&sb, "t07", SPHERE_SCRIPT, true, &[arg_f("r", 1.0), arg_s("segs", "24")], prop);
    let base = inspect_mesh(&sb, "t07", "S", prop);
    assert_closed(prop, "sphere", &base);
    let base_tris = base["triangles"].as_u64().expect("base tris");
    assert!(base_tris >= 100, "{prop}: sphere too sparse: {base_tris}");
    let base_lo = json_vec3(&base["bbox"]["min"]);
    let base_hi = json_vec3(&base["bbox"]["max"]);
    let base_volume = volume(prop, &base);

    let ratio = 0.5;
    let requested = ((base_tris as f64 * ratio).round() as u64).max(1);
    let expected_ratio = base_tris.saturating_sub(base_tris.saturating_sub(requested) & !1);
    let out = ok_json(&sb, "t07", "mesh.decimate", json!({"object": "S", "ratio": ratio}), prop);
    assert_eq!(out["object"].as_str(), Some("S"));
    assert_eq!(out["triangles"].as_u64(), Some(expected_ratio), "{prop}: ratio rounding");
    let after = inspect_mesh(&sb, "t07", "S", prop);
    assert_closed(prop, "decimated", &after);
    assert_eq!(after["triangles"].as_u64(), out["triangles"].as_u64());
    assert_eq!(after["vertices"].as_u64(), out["vertices"].as_u64());
    assert!(out["triangles"].as_u64().unwrap() < base_tris);
    near_rel(prop, "decimated volume", volume(prop, &after), base_volume, 0.08);
    for axis in 0..3 {
        near(prop, &format!("decimated min[{axis}]"),
             json_vec3(&after["bbox"]["min"])[axis], base_lo[axis], 0.08);
        near(prop, &format!("decimated max[{axis}]"),
             json_vec3(&after["bbox"]["max"])[axis], base_hi[axis], 0.08);
    }

    run_blood(&sb, "t07", SPHERE_SCRIPT, true, &[arg_f("r", 1.0), arg_s("segs", "24")], prop);
    let exact = (base_tris / 2) & !1;
    let budget = ok_json(&sb, "t07", "mesh.decimate", json!({"object": "S", "target_tris": exact}), prop);
    assert_eq!(budget["triangles"].as_u64(), Some(exact));
    let after_budget = inspect_mesh(&sb, "t07", "S", prop);
    assert_closed(prop, "budget", &after_budget);
    assert_eq!(after_budget["triangles"].as_u64(), Some(exact));

    let before_pos = eval_positions(&sb, "t07", "S", prop);
    for (params, code) in [
        (json!({"object": "S", "ratio": 0.5, "target_tris": 100}), "VALIDATION_ERROR"),
        (json!({"object": "S"}), "VALIDATION_ERROR"),
        (json!({"object": "S", "ratio": 0.0}), "VALIDATION_ERROR"),
        (json!({"object": "S", "ratio": 1.5}), "VALIDATION_ERROR"),
        (json!({"object": "S", "target_tris": 0}), "VALIDATION_ERROR"),
        (json!({"object": "S", "target_tris": base_tris + 2}), "INVALID_STATE"),
        (json!({"object": "S", "target_tris": 301}), "INVALID_STATE"),
        (json!({"object": "Nope", "ratio": 0.5}), "NOT_FOUND"),
    ] {
        expect_err(&sb, "t07", "mesh.decimate", params, code, prop);
    }
    let after_pos = eval_positions(&sb, "t07", "S", prop);
    assert_positions_near(prop, "decimate rollback", &after_pos, &before_pos, 1e-6);
}

// ---------------------------------------------------------------------------
// mesh.evaluate
// ---------------------------------------------------------------------------

#[test]
fn mesh_evaluate_solvers_frames_apply_and_refusals() {
    let prop = "P-BB-07-10";
    let sb = Sandbox::new("t07-10").expect("sandbox");
    run_blood(&sb, "t07", INSPECT_SCRIPT, true, &[], prop);
    run_blood(&sb, "t07", CREATE_BOX_SCRIPT, false,
              &box_args("Plain", [1.0, 1.0, 1.0], [0.0, 0.0, 0.0]), prop);
    let out = eval_mesh(&sb, "t07", &["Stack", "Plain"], "BLENDER", prop);
    let rows = out["results"].as_array().cloned().unwrap_or_default();
    assert_eq!(rows.len(), 2, "{prop}: evaluate results: {out}");
    let stack = rows.iter().find(|r| r["object"].as_str() == Some("Stack")).expect("Stack");
    assert_eq!(stack["solver"].as_str(), Some("BLENDER"));
    assert_eq!(stack["frame"].as_i64(), Some(1));
    let positions = json_positions(&stack["positions"]);
    let normals = stack["normals"].as_array().cloned().unwrap_or_default();
    let faces = stack["faces"].as_array().cloned().unwrap_or_default();
    assert!(!positions.is_empty());
    assert_eq!(positions.len(), normals.len());
    assert!(positions.iter().flatten().all(|v| v.is_finite()));
    for n in &normals {
        let arr = json_vec3(n);
        assert!(arr.iter().all(|v| v.is_finite()));
        assert!((arr[0] * arr[0] + arr[1] * arr[1] + arr[2] * arr[2]).sqrt() > 0.5);
    }
    assert!(!faces.is_empty());
    for face in &faces {
        let idx = face.as_array().expect("face array");
        assert!(idx.len() >= 3);
        for value in idx {
            assert!((value.as_u64().expect("index") as usize) < positions.len());
        }
    }
    let plain = rows.iter().find(|r| r["object"].as_str() == Some("Plain")).expect("Plain");
    assert_eq!(json_positions(&plain["positions"]).len(), 8);
    assert_eq!(plain["faces"].as_array().map(Vec::len), Some(12));

    let auto = eval_mesh(&sb, "t07", &["Plain"], "AUTO", prop);
    let auto_row = &auto["results"][0];
    assert!(matches!(auto_row["solver"].as_str(), Some("GPU" | "BLENDER")));
    if auto_row["solver"].as_str() == Some("BLENDER") {
        assert!(auto_row["fallback"].as_str().is_some_and(|s| !s.is_empty()),
                "{prop}: AUTO fallback missing reason: {auto}");
    }
    let gpu_out = sb.ba_json("t07", "mesh.evaluate",
        &json!({"objects": ["Stack"], "solver": "GPU"})).expect("spawn ba");
    if gpu_out.success() {
        let gpu = gpu_out.result().expect("GPU result");
        assert_eq!(gpu["results"][0]["solver"].as_str(), Some("GPU"));
        assert!(gpu["results"][0]["positions"].as_array().is_some_and(|r| !r.is_empty()));
    } else {
        gpu_out.assert_err(prop);
        gpu_out.assert_no_panic(prop);
        assert_eq!(gpu_out.err_code().as_deref(), Some("INVALID_STATE"), "{}", gpu_out.summary());
    }

    run_blood(&sb, "t07", r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let a = s.box("Anim", 1.0, 1.0, 1.0)?.key_loc(1u32, 0.0, 0.0, 0.0)?.key_loc(10u32, 5.0, 0.0, 0.0)?
    let shifted: [f32] = [1.5, -0.5, -0.5, 2.5, -0.5, -0.5, 2.5, 0.5, -0.5, 1.5, 0.5, -0.5,
                           1.5, -0.5, 0.5, 2.5, -0.5, 0.5, 2.5, 0.5, 0.5, 1.5, 0.5, 0.5]
    let sk = a.shape_key("Shift", shifted)?
    sk.key(1u32, 0.0)?
    sk.key(10u32, 1.0)?
    s.frame(7u32)?
}
"#, false, &[], prop);
    let multi = ok_json(&sb, "t07", "mesh.evaluate",
        json!({"objects": ["Anim"], "frames": [1, 10], "solver": "BLENDER"}), prop);
    let anim_rows = multi["results"].as_array().cloned().unwrap_or_default();
    assert_eq!(anim_rows.len(), 2);
    let row1 = anim_rows.iter().find(|r| r["frame"].as_i64() == Some(1)).expect("frame 1");
    let row10 = anim_rows.iter().find(|r| r["frame"].as_i64() == Some(10)).expect("frame 10");
    let mean_x = |row: &Value| {
        let ps = json_positions(&row["positions"]);
        ps.iter().map(|p| p[0]).sum::<f64>() / ps.len() as f64
    };
    near(prop, "frame1 x", mean_x(row1), 0.0, 1e-3);
    // mesh.evaluate returns object-local space (excludes key_loc +5.0, includes shape key +2.0).
    near(prop, "frame10 x", mean_x(row10), 2.0, 1e-3);
    let overview = ok_json(&sb, "t07", "scene.inspect", json!({}), prop);
    assert_eq!(overview["frame_current"].as_i64(), Some(7), "{prop}: frame not restored");

    let snapshot = ok_json(&sb, "t07", "mesh.evaluate",
        json!({"objects": ["Anim"], "solver": "BLENDER", "apply": true}), prop);
    let created = snapshot["results"][0]["created"].as_str().expect("created").to_owned();
    assert_eq!(created, "Anim.Evaluated");
    let snap_pos = json_positions(&snapshot["results"][0]["positions"]);
    let snap_obj = eval_mesh(&sb, "t07", &[created.as_str()], "BLENDER", prop);
    let created_pos = json_positions(&snap_obj["results"][0]["positions"]);
    assert_positions_near(prop, "snapshot positions", &created_pos, &snap_pos, 1e-5);
    let current = eval_mesh(&sb, "t07", &["Anim"], "BLENDER", prop);
    let current_pos = json_positions(&current["results"][0]["positions"]);
    assert_positions_near(prop, "snapshot matches frame 7", &created_pos, &current_pos, 1e-5);
    let snap_x = created_pos.iter().map(|p| p[0]).sum::<f64>() / created_pos.len() as f64;
    assert!((0.8..1.8).contains(&snap_x), "{prop}: frame 7 mean x out of range: {snap_x}");

    for (params, code) in [
        (json!({"objects": ["Nope"], "solver": "BLENDER"}), "NOT_FOUND"),
        (json!({"objects": ["Stack", "Plain"], "apply": true}), "VALIDATION_ERROR"),
        (json!({"objects": ["Anim"], "frames": [5], "apply": true}), "VALIDATION_ERROR"),
        (json!({"objects": ["Anim"], "solver": "CPU"}), "VALIDATION_ERROR"),
        (json!({"objects": [], "solver": "BLENDER"}), "VALIDATION_ERROR"),
        (json!({"objects": ["Stack"], "frames": []}), "VALIDATION_ERROR"),
    ] {
        expect_err(&sb, "t07", "mesh.evaluate", params, code, prop);
    }
}

// ---------------------------------------------------------------------------
// mesh.compare
// ---------------------------------------------------------------------------

#[test]
fn mesh_compare_gap_silhouette_and_heatmap_restore() {
    let prop = "P-BB-07-11";
    let sb = Sandbox::new("t07-11").expect("sandbox");
    run_blood(&sb, "t07", CREATE_BOX_SCRIPT, true,
              &box_args("A", [1.0, 1.0, 1.0], [0.0, 0.0, 0.0]), prop);
    run_blood(&sb, "t07", CREATE_BOX_SCRIPT, false,
              &box_args("B", [1.0, 1.0, 1.0], [0.25, 0.0, 0.0]), prop);
    run_blood(&sb, "t07", CREATE_BOX_SCRIPT, false,
              &box_args("Twin", [1.0, 1.0, 1.0], [0.0, 0.0, 0.0]), prop);
    let heat = sb.path("heat.png");
    let heat_s = heat.to_string_lossy().into_owned();
    let out = ok_json(&sb, "t07", "mesh.compare", json!({
        "a": "A", "b": "B", "frames": [1], "resolution": 48, "heatmap_out": heat_s,
    }), prop);
    let frames = out["frames"].as_array().cloned().unwrap_or_default();
    assert_eq!(frames.len(), 1);
    assert_eq!(frames[0]["frame"].as_i64(), Some(1));
    let summary = &out["summary"];
    for direction in ["symmetric_mm", "a_to_b_mm", "b_to_a_mm"] {
        for key in ["mean", "p50", "p95", "p99", "max"] {
            assert!(json_num(&summary[direction][key]).is_finite());
        }
    }
    near(prop, "shifted mean", json_num(&summary["symmetric_mm"]["mean"]), 125.0, 2.0);
    near(prop, "shifted max", json_num(&summary["symmetric_mm"]["max"]), 250.0, 2.0);
    let iou = json_num(&summary["silhouette_iou"]);
    assert!((0.0..1.0).contains(&iou), "{prop}: shifted iou {iou}");
    assert_eq!(summary["new_gaps"].as_u64(), Some(0));
    assert_eq!(summary["new_crossings"].as_u64(), Some(0));
    let views = frames[0]["views"].as_array().cloned().unwrap_or_default();
    assert_eq!(views.len(), 3);
    for view in &views {
        assert!(json_num(&view["silhouette_iou"]) >= 0.0);
        assert!(view["contour_displacement_px"]["max"].as_f64().is_some());
        assert!(view["changed_silhouette_pixels"].as_u64().is_some());
    }
    let img = read_image(&heat).expect("read heatmap");
    assert_eq!(img.width, 3 * 48);
    assert_eq!(img.height, 48);

    let same = ok_json(&sb, "t07", "mesh.compare",
        json!({"a": "A", "b": "Twin", "frames": [1], "resolution": 32}), prop);
    for direction in ["symmetric_mm", "a_to_b_mm", "b_to_a_mm"] {
        for key in ["mean", "p50", "p95", "p99", "max"] {
            assert_eq!(same["summary"][direction][key].as_f64(), Some(0.0));
        }
    }
    assert_eq!(same["summary"]["silhouette_iou"].as_f64(), Some(1.0));
    assert_eq!(same["summary"]["new_gaps"].as_u64(), Some(0));
    assert_eq!(same["summary"]["new_crossings"].as_u64(), Some(0));
    for view in same["frames"][0]["views"].as_array().into_iter().flatten() {
        assert_eq!(view["changed_silhouette_pixels"].as_u64(), Some(0));
        assert_eq!(view["contour_displacement_px"]["max"].as_f64(), Some(0.0));
    }

    let keep = b"existing-heatmap-bytes";
    fs::write(&heat, keep).expect("write sentinel");
    for (params, code) in [
        (json!({"a": "A", "b": "Twin", "resolution": 4, "heatmap_out": heat_s}), "VALIDATION_ERROR"),
        (json!({"a": "A", "b": "Nope", "resolution": 32, "heatmap_out": heat_s}), "NOT_FOUND"),
        (json!({"a": "A", "b": "Twin", "frames": [], "heatmap_out": heat_s}), "VALIDATION_ERROR"),
        (json!({"a": "A", "b": "Twin", "views": [], "heatmap_out": heat_s}), "VALIDATION_ERROR"),
    ] {
        expect_err(&sb, "t07", "mesh.compare", params, code, prop);
    }
    assert_eq!(fs::read(&heat).expect("heatmap preserved"), keep);
}

// ---------------------------------------------------------------------------
// mesh.sculpt_strokes: every brush, mirror, invalidity and rollback
// ---------------------------------------------------------------------------

#[test]
fn mesh_sculpt_strokes_all_brushes_and_rollback() {
    let prop = "P-BB-07-12";
    let sb = Sandbox::new("t07-12").expect("sandbox");
    let brushes: [(&str, Value); 9] = [
        ("inflate", json!({"op": "inflate", "at": [0.5, 0.0, 0.0], "radius": 0.6, "strength": 0.04})),
        ("deflate", json!({"op": "deflate", "at": [0.5, 0.0, 0.0], "radius": 0.6, "strength": 0.04})),
        ("crease", json!({"op": "crease", "at": [0.5, 0.0, 0.0], "radius": 0.4, "strength": 0.02})),
        ("ridge", json!({"op": "ridge", "at": [0.5, 0.0, 0.0], "radius": 0.4, "strength": 0.02})),
        ("flatten", json!({"op": "flatten", "at": [0.5, 0.0, 0.0], "radius": 0.6, "strength": 1.0})),
        ("pinch", json!({"op": "pinch", "at": [0.5, 0.0, 0.0], "radius": 0.6, "strength": 0.5})),
        ("smooth", json!({"op": "smooth", "at": [0.5, 0.0, 0.0], "radius": 0.6, "strength": 0.5, "preserve_volume": true})),
        ("clay", json!({"op": "clay", "at": [0.5, 0.0, 0.0], "radius": 0.6, "strength": 0.03})),
        ("grab", json!({"op": "grab", "at": [0.5, 0.0, 0.0], "radius": 0.6, "delta": [0.1, 0.02, -0.01]})),
    ];
    for (name, stroke) in brushes {
        run_blood(&sb, "t07", SPHERE_SCRIPT, true, &[], prop);
        let before = eval_positions(&sb, "t07", "S", prop);
        let out = ok_json(&sb, "t07", "mesh.sculpt_strokes",
                          json!({"object": "S", "strokes": [stroke]}), prop);
        assert_eq!(out["strokes_applied"].as_u64(), Some(1), "{prop}: {name}");
        assert!(out["vertices_affected"].as_u64().unwrap_or(0) > 0,
                "{prop}: {name} affected no vertices: {out}");
        assert!(json_num(&out["max_displacement_mm"]) > 0.0, "{prop}: {name}");
        let after = eval_positions(&sb, "t07", "S", prop);
        let moved = after.iter().zip(&before).map(|(a, b)| {
            (a[0] - b[0]).abs() + (a[1] - b[1]).abs() + (a[2] - b[2]).abs()
        }).fold(0.0f64, f64::max);
        assert!(moved > 1e-5, "{prop}: {name} did not move vertices");
        if name == "grab" {
            assert!(json_num(&out["bounds_delta"]["max"][0]) > 0.02, "{prop}: grab delta: {out}");
        }
    }

    run_blood(&sb, "t07", SPHERE_SCRIPT, true, &[], prop);
    let mirrored = ok_json(&sb, "t07", "mesh.sculpt_strokes", json!({
        "object": "S",
        "strokes": [{"op": "inflate", "at": [0.5, 0.0, 0.0], "radius": 0.5, "strength": 0.04, "mirror": "x"}],
    }), prop);
    assert!(
        json_num(&mirrored["bounds_delta"]["min"][0]).abs() > 1e-4
            && json_num(&mirrored["bounds_delta"]["max"][0]) > 1e-4,
        "{prop}: mirrored inflate did not reach both sides: {mirrored}"
    );
    let plain = ok_json(&sb, "t07", "mesh.sculpt_strokes", json!({
        "object": "S",
        "strokes": [{"op": "inflate", "at": [-0.5, 0.0, 0.0], "radius": 0.5, "strength": 0.04}],
    }), prop);
    assert!(plain["vertices_affected"].as_u64().unwrap_or(0) > 0);

    run_blood(&sb, "t07", SPHERE_SCRIPT, true, &[], prop);
    let before = eval_positions(&sb, "t07", "S", prop);
    for stroke in [
        json!({"op": "inflate", "at": [0.5, 0.0, 0.0], "curve": [[0.5, 0.0, 0.0], [0.4, 0.0, 0.3]], "radius": 0.4, "strength": 0.02}),
        json!({"op": "inflate", "radius": 0.4, "strength": 0.02}),
        json!({"op": "inflate", "at": [0.5, 0.0, 0.0], "radius": 0.4}),
        json!({"op": "grab", "at": [0.5, 0.0, 0.0], "radius": 0.4}),
        json!({"op": "smooth", "at": [0.5, 0.0, 0.0], "radius": 0.4, "strength": 2.0}),
        json!({"op": "inflate", "at": [0.5, 0.0, 0.0], "radius": 0.0, "strength": 0.02}),
        json!({"op": "twist", "at": [0.5, 0.0, 0.0], "radius": 0.4, "strength": 0.02}),
    ] {
        expect_err(&sb, "t07", "mesh.sculpt_strokes",
                   json!({"object": "S", "strokes": [stroke]}), "VALIDATION_ERROR", prop);
    }
    let after = eval_positions(&sb, "t07", "S", prop);
    assert_positions_near(prop, "sculpt rollback", &after, &before, 1e-6);
}

// ---------------------------------------------------------------------------
// mesh.remesh: validation and GPU-free refusal
// ---------------------------------------------------------------------------

#[test]
fn mesh_remesh_validation_and_gpu_free_refusal() {
    let prop = "P-BB-07-13";
    let sb = Sandbox::new("t07-13").expect("sandbox");
    run_blood(&sb, "t07", CREATE_BOX_SCRIPT, true,
              &box_args("Box", [1.0, 1.0, 1.0], [0.0, 0.0, 0.0]), prop);
    run_blood(&sb, "t07", KEYED_SCRIPT, false, &[], prop);
    let before = inspect_mesh(&sb, "t07", "Box", prop);
    for (params, code) in [
        (json!({"object": "Box"}), "VALIDATION_ERROR"),
        (json!({"object": "Box", "voxel_size_mm": 0.0}), "VALIDATION_ERROR"),
        (json!({"object": "Box", "voxel_size_mm": -1.0}), "VALIDATION_ERROR"),
        (json!({"object": "Box", "voxel_size_mm": 1e39}), "VALIDATION_ERROR"),
        (json!({"object": "Box", "voxel_size_mm": 200.0, "mode": "marching"}), "VALIDATION_ERROR"),
        (json!({"object": "Box", "voxel_size_mm": 200.0, "adaptivity": 1.0}), "VALIDATION_ERROR"),
        (json!({"object": "Box", "voxel_size_mm": 200.0, "adaptivity": -0.1}), "VALIDATION_ERROR"),
        (json!({"object": "Nope", "voxel_size_mm": 200.0}), "NOT_FOUND"),
        (json!({"object": "", "voxel_size_mm": 200.0}), "VALIDATION_ERROR"),
        (json!({"object": "Keyed", "voxel_size_mm": 200.0}), "INVALID_STATE"),
    ] {
        expect_err(&sb, "t07", "mesh.remesh", params, code, prop);
    }
    let after_invalid = inspect_mesh(&sb, "t07", "Box", prop);
    near(prop, "invalid remesh unchanged", volume(prop, &after_invalid), volume(prop, &before), 1e-8);

    let out = sb.ba_json("t07", "mesh.remesh",
        &json!({"object": "Box", "voxel_size_mm": 200.0})).expect("spawn ba");
    if out.success() {
        let result = out.result().expect("remesh result");
        assert_eq!(result["object"].as_str(), Some("Box"));
        assert!(result["vertices"].as_u64().unwrap_or(0) > 0);
        assert!(result["triangles"].as_u64().unwrap_or(0) > 0);
        let remeshed = inspect_mesh(&sb, "t07", "Box", prop);
        assert_closed(prop, "remeshed", &remeshed);
        near_rel(prop, "remeshed volume", volume(prop, &remeshed), volume(prop, &before), 0.2);
        assert_eq!(remeshed["triangles"].as_u64(), result["triangles"].as_u64());
    } else {
        out.assert_err(prop);
        out.assert_no_panic(prop);
        out.assert_no_legacy_error_codes(prop);
        assert_eq!(out.err_code().as_deref(), Some("INVALID_STATE"), "{}", out.summary());
        let after = inspect_mesh(&sb, "t07", "Box", prop);
        near(prop, "refused remesh unchanged", volume(prop, &after), volume(prop, &before), 1e-8);
        assert_eq!(after["triangles"].as_u64(), before["triangles"].as_u64());
    }
}

// ---------------------------------------------------------------------------
// Blood modifiers: chain, stack lifecycle and parameter updates
// ---------------------------------------------------------------------------

#[test]
fn blood_mesh_modifiers_chain_and_stack_lifecycle() {
    let prop = "P-BB-07-14";
    let sb = Sandbox::new("t07-14").expect("sandbox");
    run_blood(&sb, "t07", CHAIN_SCRIPT, true, &[], prop);

    let bevel = inspect_mesh(&sb, "t07", "BB", prop);
    assert_closed(prop, "Bevel", &bevel);
    assert!(bevel["triangles"].as_u64().unwrap_or(0) > 12);
    let sub = inspect_mesh(&sb, "t07", "SS", prop);
    assert_closed(prop, "Subsurf", &sub);
    assert_eq!(sub["triangles"].as_u64(), Some(72));
    let subdiv = inspect_mesh(&sb, "t07", "SD", prop);
    assert_closed(prop, "Subdivide", &subdiv);
    assert!(subdiv["vertices"].as_u64().unwrap_or(0) > 8);
    assert!(subdiv["triangles"].as_u64().unwrap_or(0) > 12);
    let extr = inspect_mesh(&sb, "t07", "EX", prop);
    assert!(extr["vertices"].as_u64().unwrap_or(0) > 4);
    near(prop, "extrude top", json_num(&extr["bbox"]["max"][2]), 0.2, 0.02);
    let solid = inspect_mesh(&sb, "t07", "SO", prop);
    assert_closed(prop, "Solidify", &solid);
    near(prop, "solidify volume", volume(prop, &solid), 0.05, 0.01);
    let smooth = inspect_mesh(&sb, "t07", "SM", prop);
    assert_closed(prop, "SmoothVerts", &smooth);
    let smooth_vol = volume(prop, &smooth);
    assert!((0.1..1.0).contains(&smooth_vol), "{prop}: smooth volume {smooth_vol}");
    let recalc = inspect_mesh(&sb, "t07", "RC", prop);
    assert_closed(prop, "RecalcNormals", &recalc);
    near(prop, "recalc volume", volume(prop, &recalc), 1.0, 1e-3);
    let merged = inspect_mesh(&sb, "t07", "MG", prop);
    assert_eq!(merged["vertices"].as_u64(), Some(4));
    assert_eq!(merged["triangles"].as_u64(), Some(2));
    assert_eq!(merged["boundary_edges"].as_u64(), Some(4));
    let mirror = inspect_mesh(&sb, "t07", "MR", prop);
    assert_closed(prop, "Mirror", &mirror);
    assert_eq!(mirror["connected_components"].as_u64(), Some(2));
    near(prop, "mirror volume", volume(prop, &mirror), 2.0, 1e-3);
    let array = inspect_mesh(&sb, "t07", "AR", prop);
    assert_closed(prop, "Array", &array);
    assert_eq!(array["connected_components"].as_u64(), Some(3));
    near(prop, "array volume", volume(prop, &array), 3.0, 1e-3);
    near(prop, "array max x", json_num(&array["bbox"]["max"][0]), 3.5, 1e-3);
    let chain = inspect_mesh(&sb, "t07", "CH", prop);
    assert_closed(prop, "Chain", &chain);
    assert!(volume(prop, &chain) > 0.1);

    assert!(object_modifier_names(&sb, "t07", "Stack", prop).is_empty());
    let base = inspect_mesh(&sb, "t07", "Stack", prop);
    assert_eq!(base["triangles"].as_u64(), Some(12));

    run_blood(&sb, "t07", MOD_SCRIPT, false, &[arg_s("step", "add")], prop);
    assert_eq!(object_modifier_names(&sb, "t07", "Stack", prop), vec!["Sub".to_owned()]);
    let lvl1 = inspect_mesh(&sb, "t07", "Stack", prop);
    assert_closed(prop, "Stack Sub1", &lvl1);
    assert_eq!(lvl1["triangles"].as_u64(), Some(72));

    run_blood(&sb, "t07", MOD_SCRIPT, false,
              &[arg_s("step", "set"), arg_f("level", 2.0)], prop);
    let lvl2 = inspect_mesh(&sb, "t07", "Stack", prop);
    assert_eq!(lvl2["triangles"].as_u64(), Some(288));

    run_blood(&sb, "t07", MOD_SCRIPT, false, &[arg_s("step", "bevel")], prop);
    assert_eq!(object_modifier_names(&sb, "t07", "Stack", prop),
               vec!["Sub".to_owned(), "Bevel".to_owned()]);
    let both = inspect_mesh(&sb, "t07", "Stack", prop);
    assert_closed(prop, "Stack Sub+Bevel", &both);
    assert!(both["triangles"].as_u64().unwrap_or(0) > 288);

    run_blood(&sb, "t07", MOD_SCRIPT, false, &[arg_s("step", "remove")], prop);
    assert_eq!(object_modifier_names(&sb, "t07", "Stack", prop), vec!["Bevel".to_owned()]);
    let bevel_only = inspect_mesh(&sb, "t07", "Stack", prop);
    assert!(bevel_only["triangles"].as_u64().unwrap_or(0) > 12);

    run_blood(&sb, "t07", MOD_SCRIPT, false, &[arg_s("step", "apply")], prop);
    assert!(object_modifier_names(&sb, "t07", "Stack", prop).is_empty());
    let applied = inspect_mesh(&sb, "t07", "Stack", prop);
    assert_eq!(applied["triangles"].as_u64(), bevel_only["triangles"].as_u64());

    run_blood(&sb, "t07", MOD_SCRIPT, false, &[arg_s("step", "add")], prop);
    assert_eq!(object_modifier_names(&sb, "t07", "Stack", prop), vec!["Sub".to_owned()]);
    let with_sub = inspect_mesh(&sb, "t07", "Stack", prop);
    assert!(with_sub["triangles"].as_u64().unwrap_or(0) > applied["triangles"].as_u64().unwrap_or(0));
    run_blood(&sb, "t07", MOD_SCRIPT, false, &[arg_s("step", "clear")], prop);
    assert!(object_modifier_names(&sb, "t07", "Stack", prop).is_empty());
    let cleared = inspect_mesh(&sb, "t07", "Stack", prop);
    assert_eq!(cleared["triangles"].as_u64(), applied["triangles"].as_u64());

    for step in ["remove_missing", "set_missing"] {
        let out = run_blood_err(&sb, "t07", MOD_SCRIPT, false,
            &[arg_s("step", step), arg_f("level", 1.0)], prop);
        assert!(!out.success());
    }
}

// ---------------------------------------------------------------------------
// Blood join, UV unwrap and shape keys
// ---------------------------------------------------------------------------

#[test]
fn blood_mesh_join_uv_unwrap_and_shape_keys() {
    let prop = "P-BB-07-15";
    let sb = Sandbox::new("t07-15").expect("sandbox");
    run_blood(&sb, "t07", JOIN_SCRIPT, true, &[], prop);

    let joined = inspect_mesh(&sb, "t07", "A", prop);
    assert_closed(prop, "Joined", &joined);
    assert_eq!(joined["vertices"].as_u64(), Some(16));
    assert_eq!(joined["triangles"].as_u64(), Some(24));
    assert_eq!(joined["connected_components"].as_u64(), Some(2));
    near(prop, "joined volume", volume(prop, &joined), 2.0, 1e-3);
    bounds_near(prop, "joined", &joined, [-0.5, -0.5, -0.5], [2.5, 0.5, 0.5], 1e-3);

    let glb_path = sb.path("uv.glb");
    let glb_path_s = glb_path.to_string_lossy().into_owned();
    let exported = ok_json(&sb, "t07", "export.glb",
                           json!({"objects": ["U"], "path": glb_path_s}), prop);
    assert_eq!(exported["objects"].as_u64(), Some(1));
    let glb = read_glb(&glb_path).expect("read UV GLB");
    let prim = glb.json["meshes"][0]["primitives"][0].clone();
    assert!(prim.pointer("/attributes/TEXCOORD_0").is_some(), "{prop}: uv not exported: {prim}");
    let u_mesh = glb.extract_mesh(0).expect("UV mesh");
    assert!(u_mesh.all_finite());
    assert!(u_mesh.unit_normals_ok(1e-3));
    assert!(u_mesh.welded(1e-5).is_watertight_closed());

    let keys = eval_mesh(&sb, "t07", &["K0", "K1"], "BLENDER", prop);
    let rows = keys["results"].as_array().cloned().unwrap_or_default();
    let k0 = rows.iter().find(|r| r["object"].as_str() == Some("K0")).expect("K0");
    let k1 = rows.iter().find(|r| r["object"].as_str() == Some("K1")).expect("K1");
    let p0 = json_positions(&k0["positions"]);
    let p1 = json_positions(&k1["positions"]);
    assert_eq!(p0.len(), 8);
    assert_eq!(p1.len(), 8);
    let max_z = |pts: &[[f64; 3]]| pts.iter().map(|p| p[2]).fold(f64::NEG_INFINITY, f64::max);
    let min_z = |pts: &[[f64; 3]]| pts.iter().map(|p| p[2]).fold(f64::INFINITY, f64::min);
    near(prop, "K0 max z", max_z(&p0), 0.5, 1e-3);
    near(prop, "K0 min z", min_z(&p0), -0.5, 1e-3);
    near(prop, "K1 max z", max_z(&p1), 1.0, 1e-3);
    near(prop, "K1 min z", min_z(&p1), -0.5, 1e-3);
    assert_eq!(k1["faces"].as_array().map(Vec::len), Some(12));
}

// ---------------------------------------------------------------------------
// GPU: voxel remesh and voxel boolean
// ---------------------------------------------------------------------------

#[test]
#[ignore = "gpu"]
fn gpu_mesh_remesh_and_voxel_boolean() {
    let prop = "P-BB-07-G1";
    require_gpu(prop);
    let sb = Sandbox::new_gpu("t07-gpu").expect("gpu sandbox");
    run_blood(&sb, "t07", CREATE_BOX_SCRIPT, true,
              &box_args("Box", [1.0, 1.0, 1.0], [0.0, 0.0, 0.0]), prop);
    let before = inspect_mesh(&sb, "t07", "Box", prop);
    assert_closed(prop, "box", &before);
    let remesh = ok_json(&sb, "t07", "mesh.remesh",
        json!({"object": "Box", "voxel_size_mm": 200.0}), prop);
    assert_eq!(remesh["object"].as_str(), Some("Box"));
    assert!(remesh["vertices"].as_u64().unwrap_or(0) > 0);
    assert!(remesh["triangles"].as_u64().unwrap_or(0) > 0);
    let remeshed = inspect_mesh(&sb, "t07", "Box", prop);
    assert_closed(prop, "remeshed", &remeshed);
    near_rel(prop, "remeshed volume", volume(prop, &remeshed), 1.0, 0.08);
    bounds_near(prop, "remeshed", &remeshed, [-0.5, -0.5, -0.5], [0.5, 0.5, 0.5], 0.12);

    run_blood(&sb, "t07", CREATE_BOX_SCRIPT, false,
              &box_args("Box2", [1.0, 1.0, 1.0], [0.0, 0.0, 0.0]), prop);
    let nets = ok_json(&sb, "t07", "mesh.remesh", json!({
        "object": "Box2", "voxel_size_mm": 200.0, "mode": "surface_nets", "adaptivity": 0.3,
    }), prop);
    assert!(nets["triangles"].as_u64().unwrap_or(0) > 0);
    let nets_inspected = inspect_mesh(&sb, "t07", "Box2", prop);
    assert_closed(prop, "surface nets", &nets_inspected);
    near_rel(prop, "surface nets volume", volume(prop, &nets_inspected), 1.0, 0.12);

    run_blood(&sb, "t07", r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let _ = s.box("VA", 1.0, 1.0, 1.0)?
    let _ = s.box("VB", 1.0, 1.0, 1.0)?.at(0.5, 0.0, 0.0)?
}
"#, true, &[], prop);
    let va_before = inspect_mesh(&sb, "t07", "VA", prop);
    let vb_before = inspect_mesh(&sb, "t07", "VB", prop);
    let voxel = ok_json(&sb, "t07", "mesh.boolean", json!({
        "a": "VA", "b": "VB", "op": "union", "voxel_size_mm": 200.0, "smooth_radius_mm": 0.0,
    }), prop);
    assert_eq!(voxel["object"].as_str(), Some("VA"));
    assert!(voxel["triangles"].as_u64().unwrap_or(0) > 0);
    let merged = inspect_mesh(&sb, "t07", "VA", prop);
    assert_closed(prop, "voxel union", &merged);
    let lower = volume(prop, &va_before).max(volume(prop, &vb_before)) * 0.9;
    let upper = volume(prop, &va_before) + volume(prop, &vb_before) + 0.1;
    let merged_vol = volume(prop, &merged);
    assert!((lower..upper).contains(&merged_vol),
            "{prop}: voxel union volume {merged_vol} not in ({lower}, {upper})");
    let vb_after = inspect_mesh(&sb, "t07", "VB", prop);
    near(prop, "voxel boolean left b intact", volume(prop, &vb_after), volume(prop, &vb_before), 1e-6);

    let smooth = ok_json(&sb, "t07", "mesh.boolean", json!({
        "a": "VA", "b": "VB", "op": "smooth_union", "voxel_size_mm": 200.0, "smooth_radius_mm": 50.0,
    }), prop);
    assert_eq!(smooth["object"].as_str(), Some("VA"));
    let smoothed = inspect_mesh(&sb, "t07", "VA", prop);
    assert_closed(prop, "smooth union", &smoothed);
}
