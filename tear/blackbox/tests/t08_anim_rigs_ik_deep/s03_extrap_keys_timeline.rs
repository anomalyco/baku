use crate::common::{
    arg_f, arg_i, arg_s, arg_u, exr_rgb_mean, find_bone, fmt_f64, json_num, json_vec3, near,
    render_cycles_exr, reset_scene, rpc_ok, run_blood, vec3_near, write_rig_seed_glb,
};
use ba_tear_bb::{Sandbox, bb_property, require_cycles};
use serde_json::{Value, json};
use std::f64::consts::{FRAC_1_SQRT_2, FRAC_PI_2, FRAC_PI_4};
use tear_pbt::prelude::*;

fn r6(value: f64) -> f64 {
    fmt_f64(value).parse::<f64>().expect("r6 parse")
}

fn rows_frame<'a>(prop: &str, result: &'a Value, frame: f64) -> &'a Value {
    result["frames"]
        .as_array()
        .and_then(|rows| rows.iter().find(|r| (json_num(&r["frame"]) - frame).abs() < 1e-6))
        .unwrap_or_else(|| panic!("{prop}: frame row {frame} missing in {}", result["frames"]))
}

fn rows_object<'a>(prop: &str, result: &'a Value, frame: f64, name: &str) -> &'a Value {
    let row = rows_frame(prop, result, frame);
    row["objects"]
        .as_array()
        .and_then(|rs| rs.iter().find(|r| r["name"].as_str() == Some(name)))
        .unwrap_or_else(|| panic!("{prop}: object {name} missing at frame {frame}"))
}

fn fcurves<'a>(prop: &str, detail: &'a Value) -> &'a Vec<Value> {
    detail["fcurves"]
        .as_array()
        .unwrap_or_else(|| panic!("{prop}: fcurves missing in detail"))
}

fn find_fcurve<'a>(prop: &str, detail: &'a Value, path: &str, index: i64) -> &'a Value {
    detail["fcurves"]
        .as_array()
        .and_then(|cs| {
            cs.iter().find(|c| {
                c["data_path"].as_str() == Some(path) && c["index"].as_i64() == Some(index)
            })
        })
        .unwrap_or_else(|| panic!("{prop}: fcurve {path}[{index}] missing"))
}

fn assert_curve(prop: &str, detail: &Value, path: &str, index: i64, key_count: i64) {
    let c = find_fcurve(prop, detail, path, index);
    assert_eq!(
        c["keyframe_count"].as_i64(),
        Some(key_count),
        "{prop}: {path}[{index}] keyframe_count"
    );
    let mods = c["modifiers"]
        .as_array()
        .unwrap_or_else(|| panic!("{prop}: {path}[{index}] modifiers missing"));
    assert!(
        mods.is_empty(),
        "{prop}: {path}[{index}] unexpected modifiers {mods:?}"
    );
}

#[test]
fn t08d_s03_single_key_hold_extrap_fcurves_save_reopen_pbt() {
    const PROP: &str = "P-BB-08D-S03-1";
    let sb = Sandbox::new("t08-s03-1").expect("sandbox");
    let session = "s";
    let script = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let fl = baku.arg_u32("fl", 10u32)
    let fr = baku.arg_u32("fr", 7u32)
    let fs = baku.arg_u32("fs", 13u32)
    let lx = baku.arg_f32("lx", 2.5)
    let ly = baku.arg_f32("ly", -1.25)
    let lz = baku.arg_f32("lz", 0.75)
    let rx = baku.arg_f32("rx", 0.2)
    let ry = baku.arg_f32("ry", 0.3)
    let rz = baku.arg_f32("rz", 0.4)
    let sx = baku.arg_f32("sx", 2.0)
    let sy = baku.arg_f32("sy", 1.5)
    let sz = baku.arg_f32("sz", 0.5)
    let o = s.box("Still", 1.0, 1.0, 1.0)?
    let _ = o.key_loc(fl, lx, ly, lz)?.key_rot(fr, rx, ry, rz)?.key_scale(fs, sx, sy, sz)?
}
"#;
    let blend = sb.path("still.blend");
    let blend_s = blend.to_string_lossy().into_owned();
    let generator = gens::tuple((
        gens::tuple((
            gens::u32_range(3..=15),
            gens::u32_range(3..=15),
            gens::u32_range(3..=15),
        )),
        gens::tuple((
            gens::f32_range(-3.0..=3.0),
            gens::f32_range(-3.0..=3.0),
            gens::f32_range(-3.0..=3.0),
            gens::f32_range(-1.0..=1.0),
            gens::f32_range(-1.0..=1.0),
            gens::f32_range(-1.0..=1.0),
        )),
        gens::tuple((
            gens::f32_range(0.25..=2.5),
            gens::f32_range(0.25..=2.5),
            gens::f32_range(0.25..=2.5),
        )),
    ));
    bb_property(PROP, 5, generator, |_cx, val| {
        let ((fl, fr, fs), (lx, ly, lz, rx, ry, rz), (sx, sy, sz)) = val;
        let lx = r6(lx as f64);
        let ly = r6(ly as f64);
        let lz = r6(lz as f64);
        let rx = r6(rx as f64);
        let ry = r6(ry as f64);
        let rz = r6(rz as f64);
        let sx = r6(sx as f64);
        let sy = r6(sy as f64);
        let sz = r6(sz as f64);
        let args = [
            arg_u("fl", fl),
            arg_u("fr", fr),
            arg_u("fs", fs),
            arg_f("lx", lx),
            arg_f("ly", ly),
            arg_f("lz", lz),
            arg_f("rx", rx),
            arg_f("ry", ry),
            arg_f("rz", rz),
            arg_f("sx", sx),
            arg_f("sy", sy),
            arg_f("sz", sz),
        ];
        let _ = run_blood(&sb, session, script, true, &args, PROP);

        let mut frames: Vec<f64> = vec![-1000.0, -0.5, 0.0, 1.0, 10.0, 12.5, 20.0, 100000.0];
        frames.push(fl as f64);
        frames.push(fr as f64);
        frames.push(fs as f64);
        frames.push(fl as f64 + 0.25);
        frames.push(fr as f64 - 0.5);
        frames.push(fs as f64 + 1.5);
        frames.sort_by(f64::total_cmp);
        frames.dedup_by(|a, b| (*a - *b).abs() < 1e-9);

        let before = rpc_ok(&sb, session, "scene.inspect", json!({}), PROP);
        let frame_before = json_num(&before["frame_current"]);
        let rows = rpc_ok(
            &sb,
            session,
            "scene.object_inspect",
            json!({"objects": ["Still"], "frames": &frames}),
            PROP,
        );
        let after = rpc_ok(&sb, session, "scene.inspect", json!({}), PROP);
        near(
            PROP,
            "frame_current unchanged by scratch rows",
            json_num(&after["frame_current"]),
            frame_before,
            1e-9,
        );
        for &f in &frames {
            let obj = rows_object(PROP, &rows, f, "Still");
            vec3_near(PROP, &format!("loc@{f}"), json_vec3(&obj["location"]), [lx, ly, lz], 3e-3);
            vec3_near(PROP, &format!("rot@{f}"), json_vec3(&obj["rotation_euler"]), [rx, ry, rz], 3e-3);
            vec3_near(PROP, &format!("scale@{f}"), json_vec3(&obj["scale"]), [sx, sy, sz], 3e-3);
        }
        let detail = rpc_ok(&sb, session, "scene.object_inspect", json!({"name": "Still"}), PROP);
        assert_eq!(fcurves(PROP, &detail).len(), 9, "{PROP}: Still fcurve count");
        for path in ["location", "rotation_euler", "scale"] {
            for idx in 0..3 {
                assert_curve(PROP, &detail, path, idx, 1);
            }
        }

        let _ = rpc_ok(&sb, session, "session.save", json!({"path": &blend_s}), PROP);
        reset_scene(&sb, session, PROP);
        let _ = rpc_ok(&sb, session, "session.open", json!({"path": &blend_s}), PROP);
        let rows2 = rpc_ok(
            &sb,
            session,
            "scene.object_inspect",
            json!({"objects": ["Still"], "frames": &frames}),
            PROP,
        );
        for &f in &frames {
            let obj = rows_object(PROP, &rows2, f, "Still");
            vec3_near(
                PROP,
                &format!("reopen loc@{f}"),
                json_vec3(&obj["location"]),
                [lx, ly, lz],
                3e-3,
            );
            vec3_near(
                PROP,
                &format!("reopen rot@{f}"),
                json_vec3(&obj["rotation_euler"]),
                [rx, ry, rz],
                3e-3,
            );
            vec3_near(
                PROP,
                &format!("reopen scale@{f}"),
                json_vec3(&obj["scale"]),
                [sx, sy, sz],
                3e-3,
            );
        }
        let detail2 = rpc_ok(&sb, session, "scene.object_inspect", json!({"name": "Still"}), PROP);
        assert_eq!(fcurves(PROP, &detail2).len(), 9, "{PROP}: reopen fcurve count");
        for path in ["location", "rotation_euler", "scale"] {
            for idx in 0..3 {
                assert_curve(PROP, &detail2, path, idx, 1);
            }
        }
    })
    .check();
}

#[test]
fn t08d_s03_unordered_overwrite_linear_step_subframe_pbt() {
    const PROP: &str = "P-BB-08D-S03-2";
    let sb = Sandbox::new("t08-s03-2").expect("sandbox");
    let session = "s";
    let script = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let f0 = baku.arg_u32("f0", 2u32)
    let f1 = baku.arg_u32("f1", 9u32)
    let f2 = baku.arg_u32("f2", 17u32)
    let v0 = baku.arg_f32("v0", 0.0)
    let v1 = baku.arg_f32("v1", 1.0)
    let v2 = baku.arg_f32("v2", -2.0)
    let vow = baku.arg_f32("vow", 4.0)
    let m = baku.arg_i32("m", 0i32)
    let mode = if m == 1i32 { baku.Interp.Step } else { baku.Interp.Linear }
    let o = s.box("Edit", 1.0, 1.0, 1.0)?
    let o2 = o.key_loc(f2, v2, 7.0, 1.5)?.key_loc(f0, v0, 7.0, 1.5)?.key_loc(f1, v1, 7.0, 1.5)?.key_loc(f1, vow, 7.0, 1.5)?
    let _ = o2.interp(1u32, mode)?
}
"#;
    let generator = gens::tuple((
        gens::tuple((
            gens::u32_range(1..=5),
            gens::u32_range(2..=6),
            gens::u32_range(2..=6),
        )),
        gens::tuple((
            gens::f32_range(-4.0..=4.0),
            gens::f32_range(-4.0..=4.0),
            gens::f32_range(-4.0..=4.0),
            gens::f32_range(-4.0..=4.0),
        )),
        gens::usize_range(0..=1),
    ));
    bb_property(PROP, 6, generator, |_cx, val| {
        let ((a, b, c), (v0, v1, v2, vow), mode) = val;
        let f0 = a;
        let f1 = a + b;
        let f2 = a + b + c;
        let v0 = r6(v0 as f64);
        let v1 = r6(v1 as f64);
        let v2 = r6(v2 as f64);
        let vow = r6(vow as f64);
        let args = [
            arg_u("f0", f0),
            arg_u("f1", f1),
            arg_u("f2", f2),
            arg_f("v0", v0),
            arg_f("v1", v1),
            arg_f("v2", v2),
            arg_f("vow", vow),
            arg_i("m", mode as i32),
        ];
        let _ = run_blood(&sb, session, script, true, &args, PROP);

        let f0f = f0 as f64;
        let f1f = f1 as f64;
        let f2f = f2 as f64;
        let mut frames: Vec<f64> = vec![
            -2.0,
            0.0,
            f0f,
            f0f + 0.5,
            (f0f + f1f) / 2.0,
            f1f,
            (f1f + f2f) / 2.0,
            f2f,
            f2f + 7.0,
            10000.0,
        ];
        frames.sort_by(f64::total_cmp);
        frames.dedup_by(|x, y| (*x - *y).abs() < 1e-9);
        let rows = rpc_ok(
            &sb,
            session,
            "scene.object_inspect",
            json!({"objects": ["Edit"], "frames": &frames}),
            PROP,
        );
        let keys = [(f0f, v0), (f1f, vow), (f2f, v2)];
        for &x in &frames {
            let obj = rows_object(PROP, &rows, x, "Edit");
            let loc = json_vec3(&obj["location"]);
            let (expected, tol) = if let Some(&(_, kv)) =
                keys.iter().find(|(kf, _)| (kf - x).abs() < 1e-9)
            {
                (kv, 3e-3)
            } else if x < f0f {
                (v0, 3e-3)
            } else if x > f2f {
                (v2, 3e-3)
            } else if let Some(w) = keys.windows(2).find(|w| w[0].0 < x && x < w[1].0) {
                if mode == 1 {
                    (w[0].1, 3e-3)
                } else {
                    let t = (x - w[0].0) / (w[1].0 - w[0].0);
                    (
                        w[0].1 + (w[1].1 - w[0].1) * t,
                        5e-3 + 1e-3 * (w[1].1 - w[0].1).abs(),
                    )
                }
            } else {
                panic!("{PROP}: no oracle branch for frame {x}");
            };
            near(PROP, &format!("loc.x@{x} mode={mode}"), loc[0], expected, tol);
            near(PROP, &format!("loc.y@{x}"), loc[1], 7.0, 3e-3);
            near(PROP, &format!("loc.z@{x}"), loc[2], 1.5, 3e-3);
        }
        let detail = rpc_ok(&sb, session, "scene.object_inspect", json!({"name": "Edit"}), PROP);
        assert_eq!(fcurves(PROP, &detail).len(), 3, "{PROP}: only location curves expected");
        for idx in 0..3 {
            assert_curve(PROP, &detail, "location", idx, 3);
        }
    })
    .check();
}

#[test]
fn t08d_s03_unordered_20_0_10_and_overwrite_interp_reset() {
    const PROP: &str = "P-BB-08D-S03-3";
    let sb = Sandbox::new("t08-s03-3").expect("sandbox");
    let session = "s";
    let reset_script = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let o = s.box("Reset", 1.0, 1.0, 1.0)?
    let o2 = o.key_loc(1u32, 0.0, 0.0, 0.0)?.key_loc(5u32, 5.0, 0.0, 0.0)?.key_loc(9u32, 18.0, 0.0, 0.0)?
    let o3 = o2.interp(1u32, baku.Interp.Step)?
    let _ = o3.key_loc(5u32, 10.0, 0.0, 0.0)?
}
"#;
    let _ = run_blood(&sb, session, reset_script, true, &[], PROP);
    let rows = rpc_ok(
        &sb,
        session,
        "scene.object_inspect",
        json!({"objects": ["Reset"], "frames": [-100.0, 1.0, 3.0, 5.0, 7.0, 9.0, 100.0]}),
        PROP,
    );
    for (frame, want_x) in [
        (-100.0, 0.0),
        (1.0, 0.0),
        (3.0, 0.0),
        (5.0, 10.0),
        (7.0, 14.0),
        (9.0, 18.0),
        (100.0, 18.0),
    ] {
        let obj = rows_object(PROP, &rows, frame, "Reset");
        let loc = json_vec3(&obj["location"]);
        near(PROP, &format!("Reset loc.x@{frame}"), loc[0], want_x, 3e-3);
    }
    let detail = rpc_ok(&sb, session, "scene.object_inspect", json!({"name": "Reset"}), PROP);
    assert_eq!(fcurves(PROP, &detail).len(), 3, "{PROP}: Reset curve count");
    for idx in 0..3 {
        assert_curve(PROP, &detail, "location", idx, 3);
    }

    let order_script = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let o = s.box("Order", 1.0, 1.0, 1.0)?
    let o2 = o.key_loc(20u32, 20.0, 0.0, 0.0)?.key_loc(0u32, 0.0, 0.0, 0.0)?.key_loc(10u32, 10.0, 0.0, 0.0)?
    let _ = o2.interp(1u32, baku.Interp.Linear)?
}
"#;
    let _ = run_blood(&sb, session, order_script, true, &[], PROP);
    let rows2 = rpc_ok(
        &sb,
        session,
        "scene.object_inspect",
        json!({"objects": ["Order"], "frames": [-5.0, 0.0, 5.0, 10.0, 15.0, 20.0, 25.0]}),
        PROP,
    );
    for (frame, want_x) in [
        (-5.0, 0.0),
        (0.0, 0.0),
        (5.0, 5.0),
        (10.0, 10.0),
        (15.0, 15.0),
        (20.0, 20.0),
        (25.0, 20.0),
    ] {
        let obj = rows_object(PROP, &rows2, frame, "Order");
        let loc = json_vec3(&obj["location"]);
        near(PROP, &format!("Order loc.x@{frame}"), loc[0], want_x, 3e-3);
        near(PROP, &format!("Order loc.y@{frame}"), loc[1], 0.0, 3e-3);
        near(PROP, &format!("Order loc.z@{frame}"), loc[2], 0.0, 3e-3);
    }
    let detail2 = rpc_ok(&sb, session, "scene.object_inspect", json!({"name": "Order"}), PROP);
    assert_eq!(fcurves(PROP, &detail2).len(), 3, "{PROP}: Order curve count");
    for idx in 0..3 {
        assert_curve(PROP, &detail2, "location", idx, 3);
    }
}

#[test]
fn t08d_s03_interp_channel_scoping_and_camera_light_step() {
    const PROP: &str = "P-BB-08D-S03-4";
    let sb = Sandbox::new("t08-s03-4").expect("sandbox");
    let session = "s";
    let script = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let o = s.box("Scoped", 1.0, 1.0, 1.0)?
    let o2 = o.key_loc(1u32, 1.0, 0.0, 0.0)?.key_loc(5u32, 5.0, 0.0, 0.0)?
    let o3 = o2.key_rot(1u32, 0.0, 0.0, 0.0)?.key_rot(5u32, 0.0, 0.0, 1.5707964)?
    let o4 = o3.key_scale(1u32, 1.0, 1.0, 1.0)?.key_scale(5u32, 2.0, 1.0, 1.0)?
    let _ = o4.interp(1u32, baku.Interp.Step)?.interp(2u32, baku.Interp.Linear)?.interp(3u32, baku.Interp.Linear)?.interp(4u32, baku.Interp.Step)?
    s.shot(baku.Shot { frame: 1u32, name: "Cam", camera: baku.camera(35.0).at(0.0, -5.0, 1.5).look_at(0.0, 0.0, 0.0) })?
    s.camera_key_loc(1u32, 0.0, -5.0, 1.5)?
    s.camera_key_loc(5u32, 4.0, -5.0, 1.5)?
    s.camera_key_lens(1u32, 35.0)?
    s.camera_key_lens(5u32, 75.0)?
    s.camera_interp(baku.Interp.Step)?
    let lamp = s.light(baku.point(100.0, 0.1).at(2.0, -2.0, 3.0))?
    let _ = lamp.key_energy(1u32, 100.0)?.key_energy(5u32, 500.0)?.interp(baku.Interp.Step)?
}
"#;
    let _ = run_blood(&sb, session, script, true, &[], PROP);

    for (frame, want_loc, want_rot_z, want_scale) in [
        (1i64, [1.0, 0.0, 0.0], 0.0, [1.0, 1.0, 1.0]),
        (3, [1.0, 0.0, 0.0], FRAC_PI_4, [1.5, 1.0, 1.0]),
        (5, [5.0, 0.0, 0.0], FRAC_PI_2, [2.0, 1.0, 1.0]),
    ] {
        let d = rpc_ok(
            &sb,
            session,
            "scene.object_inspect",
            json!({"name": "Scoped", "frame": frame}),
            PROP,
        );
        vec3_near(
            PROP,
            &format!("Scoped loc@{frame}"),
            json_vec3(&d["transform"]["location"]),
            want_loc,
            3e-3,
        );
        let rot = json_vec3(&d["transform"]["rotation_euler"]);
        near(PROP, &format!("Scoped rot.x@{frame}"), rot[0], 0.0, 3e-3);
        near(PROP, &format!("Scoped rot.y@{frame}"), rot[1], 0.0, 3e-3);
        near(PROP, &format!("Scoped rot.z@{frame}"), rot[2], want_rot_z, 5e-3);
        vec3_near(
            PROP,
            &format!("Scoped scale@{frame}"),
            json_vec3(&d["transform"]["scale"]),
            want_scale,
            3e-3,
        );
    }
    let scoped_detail = rpc_ok(&sb, session, "scene.object_inspect", json!({"name": "Scoped"}), PROP);
    assert_eq!(fcurves(PROP, &scoped_detail).len(), 9, "{PROP}: Scoped curve count");
    for path in ["location", "rotation_euler", "scale"] {
        for idx in 0..3 {
            assert_curve(PROP, &scoped_detail, path, idx, 2);
        }
    }

    for (frame, want_x, want_lens) in [(1i64, 0.0, 35.0), (3, 0.0, 35.0), (5, 4.0, 75.0)] {
        let d = rpc_ok(
            &sb,
            session,
            "scene.object_inspect",
            json!({"name": "Camera", "frame": frame}),
            PROP,
        );
        let loc = json_vec3(&d["transform"]["location"]);
        near(PROP, &format!("Camera loc.x@{frame}"), loc[0], want_x, 3e-3);
        near(PROP, &format!("Camera loc.y@{frame}"), loc[1], -5.0, 3e-3);
        near(PROP, &format!("Camera loc.z@{frame}"), loc[2], 1.5, 3e-3);
        near(
            PROP,
            &format!("Camera lens@{frame}"),
            json_num(&d["data"]["lens"]),
            want_lens,
            1e-2,
        );
    }

    let overview = rpc_ok(&sb, session, "scene.inspect", json!({}), PROP);
    let lights = overview["lights"].as_array().expect("lights array");
    assert!(!lights.is_empty(), "{PROP}: no lights in scene.inspect");

    let Some(_w) = require_cycles(PROP) else {
        return;
    };
    let light_script = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    s.sky(0.0, 0.0, 0.0)?
    let mat = s.material("M", baku.pbr(0.78, 0.78, 0.78, 0.0, 0.6))?
    let bx = s.box("Lit", 1.4, 1.4, 1.4)?
    bx.mat(mat)?
    s.shot(baku.Shot { frame: 1u32, name: "Main", camera: baku.camera(50.0).at(0.0, -4.5, 1.0).look_at(0.0, 0.0, 0.0) })?
    let lamp = s.light(baku.area(100.0, 1.2).at(2.0, -2.5, 2.8).look_at(0.0, 0.0, 0.0))?
    let _ = lamp.hide_from_camera()?
    let _ = lamp.key_energy(1u32, 100.0)?.key_energy(5u32, 500.0)?.interp(baku.Interp.Step)?
    s.frame_range(1i32, 5i32)?
}
"#;
    let _ = run_blood(&sb, session, light_script, true, &[], PROP);
    let mut means = Vec::new();
    for frame in [1i64, 3, 5] {
        let rel = format!("light_step_f{frame}.exr");
        let (res, info) = render_cycles_exr(&sb, session, &rel, frame, 16, 16, 8, PROP);
        assert_eq!(
            res["file_format"].as_str(),
            Some("OPEN_EXR"),
            "{PROP}: light file_format"
        );
        let mean = exr_rgb_mean(&info);
        for (c, &v) in mean.iter().enumerate() {
            assert!(
                v.is_finite() && v > 0.0,
                "{PROP}: light frame {frame} channel {c} mean={v} not positive finite"
            );
        }
        means.push(mean);
    }
    for c in 0..3 {
        let base = means[0][c];
        let held = (means[1][c] / base - 1.0).abs();
        assert!(
            held <= 0.08,
            "{PROP}: step light frame 3 channel {c} ratio {} vs frame 1 (rel {held})",
            means[1][c] / base
        );
        let jumped = means[2][c] / base;
        assert!(
            (jumped - 5.0).abs() <= 0.75,
            "{PROP}: step light frame 5 channel {c} ratio {jumped} vs frame 1, expected 5"
        );
    }
}

#[test]
fn t08d_s03_timeline_metadata_enrichment_no_fcurve_mutation() {
    const PROP: &str = "P-BB-08D-S03-5";
    let sb = Sandbox::new("t08-s03-5").expect("sandbox");
    let session = "s";
    let script = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let o = s.box("Animated", 1.0, 1.0, 1.0)?
    let o2 = o.key_loc(2u32, 2.0, 0.0, 0.0)?.key_loc(7u32, 7.0, 0.0, 0.0)?.key_loc(15u32, 15.0, 0.0, 0.0)?
    let _ = o2.interp(1u32, baku.Interp.Linear)?
}
"#;
    let _ = run_blood(&sb, session, script, true, &[], PROP);

    let list1 = rpc_ok(&sb, session, "anim.keys.list", json!({}), PROP);
    assert_eq!(
        list1["schema"].as_str(),
        Some("baku.anim-timeline/1"),
        "{PROP}: timeline schema"
    );
    let tracks1 = list1["tracks"].as_array().expect("tracks");
    let track1 = tracks1
        .iter()
        .find(|t| t["actor"].as_str() == Some("Animated"))
        .unwrap_or_else(|| panic!("{PROP}: Animated track missing in {tracks1:?}"));
    let keys1 = track1["keys"].as_array().expect("keys");
    let frames1: Vec<i64> = keys1
        .iter()
        .map(|k| k["frame"].as_i64().expect("key frame"))
        .collect();
    assert_eq!(frames1, vec![2, 7, 15], "{PROP}: enriched key frames");
    for k in keys1 {
        assert_eq!(k["author"].as_str(), Some("animator"), "{PROP}: enriched author");
        assert_eq!(k["ease_in"].as_str(), Some("auto"), "{PROP}: enriched ease_in");
        assert_eq!(k["ease_out"].as_str(), Some("auto"), "{PROP}: enriched ease_out");
    }
    let spark = track1["sparkline"].as_array().expect("sparkline");
    assert!(
        (1..=512).contains(&spark.len()),
        "{PROP}: sparkline length {}",
        spark.len()
    );
    for v in spark {
        let x = json_num(v);
        assert!((0.0..=1.0).contains(&x), "{PROP}: sparkline value {x}");
    }

    let set_res = rpc_ok(
        &sb,
        session,
        "anim.keys.set",
        json!({
            "actor": "Animated",
            "frame": 7,
            "author": "animator",
            "ease_in": "step",
            "ease_out": "ease"
        }),
        PROP,
    );
    assert_eq!(set_res["ok"].as_bool(), Some(true), "{PROP}: keys.set ok");
    assert_eq!(set_res["actor"].as_str(), Some("Animated"), "{PROP}: keys.set actor");
    assert_eq!(set_res["frame"].as_i64(), Some(7), "{PROP}: keys.set frame");
    assert_eq!(set_res["author"].as_str(), Some("animator"), "{PROP}: keys.set author");
    assert_eq!(set_res["ease_in"].as_str(), Some("step"), "{PROP}: keys.set ease_in");
    assert_eq!(set_res["ease_out"].as_str(), Some("ease"), "{PROP}: keys.set ease_out");

    let del_res = rpc_ok(
        &sb,
        session,
        "anim.keys.delete",
        json!({"actor": "Animated", "frame": 7, "author": "animator"}),
        PROP,
    );
    assert_eq!(del_res["ok"].as_bool(), Some(true), "{PROP}: keys.delete ok");
    assert_eq!(del_res["removed"].as_bool(), Some(true), "{PROP}: keys.delete removed");
    assert_eq!(del_res["frame"].as_i64(), Some(7), "{PROP}: keys.delete frame");

    let rows = rpc_ok(
        &sb,
        session,
        "scene.object_inspect",
        json!({"objects": ["Animated"], "frames": [2.0, 7.0, 15.0]}),
        PROP,
    );
    for x in [2.0, 7.0, 15.0] {
        let obj = rows_object(PROP, &rows, x, "Animated");
        let loc = json_vec3(&obj["location"]);
        near(PROP, &format!("Animated loc.x@{x}"), loc[0], x, 3e-3);
        near(PROP, &format!("Animated loc.y@{x}"), loc[1], 0.0, 3e-3);
        near(PROP, &format!("Animated loc.z@{x}"), loc[2], 0.0, 3e-3);
    }
    let detail = rpc_ok(&sb, session, "scene.object_inspect", json!({"name": "Animated"}), PROP);
    assert_eq!(fcurves(PROP, &detail).len(), 3, "{PROP}: Animated curve count");
    for idx in 0..3 {
        assert_curve(PROP, &detail, "location", idx, 3);
    }

    let list2 = rpc_ok(&sb, session, "anim.keys.list", json!({}), PROP);
    assert_eq!(
        list2["schema"].as_str(),
        Some("baku.anim-timeline/1"),
        "{PROP}: second timeline schema"
    );
    let tracks2 = list2["tracks"].as_array().expect("tracks2");
    let track2 = tracks2
        .iter()
        .find(|t| t["actor"].as_str() == Some("Animated"))
        .unwrap_or_else(|| panic!("{PROP}: metadata Animated track missing in {tracks2:?}"));
    assert_eq!(
        track2["clip"].as_str(),
        Some("default"),
        "{PROP}: metadata track clip"
    );
    let keys2 = track2["keys"].as_array().expect("keys2");
    assert!(
        keys2.is_empty(),
        "{PROP}: metadata keys should be empty after delete, got {keys2:?}"
    );
}

#[test]
fn t08d_s03_armature_fractional_bone_keys_and_overwrite() {
    const PROP: &str = "P-BB-08D-S03-6";
    let sb = Sandbox::new("t08-s03-6").expect("sandbox");
    let session = "s";
    let seed = write_rig_seed_glb(&sb, "rig_seed.glb");
    let seed_s = seed.to_string_lossy().into_owned();
    let script = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku, baku.BakuExt } fails { baku.BaError } {
    let seed = baku.arg_str("seed", "rig_seed.glb")
    let _ = s.import_glb(seed)?
    let rig = s.object("Rig")?
    s.armature_put(rig, [
        baku.BoneDef { name: "Root", parent: baku.BONE_ROOT, head: [0.0, 0.0, 0.0], tail: [0.0, 1.0, 0.0], roll: 0.0 }
    ])?
    let _ = rig.key_bones("", baku.BONE_LAYER_REPLACE, [1.5, 3.25], ["Root"], [0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.70710678, 0.70710678], [])?
    let _ = rig.key_bones("", baku.BONE_LAYER_REPLACE, [3.25], ["Root"], [0.0, 0.0, 0.38268343, 0.92387953], [])?
}
"#;
    let args = [arg_s("seed", &seed_s)];
    let _ = run_blood(&sb, session, script, true, &args, PROP);

    let rows = rpc_ok(
        &sb,
        session,
        "scene.object_inspect",
        json!({"objects": ["Rig"], "frames": [1.5, 2.375, 3.25], "bones": true}),
        PROP,
    );
    let s8 = (FRAC_PI_4 / 2.0).sin();
    let c8 = (FRAC_PI_4 / 2.0).cos();
    for (frame, want_tail) in [
        (1.5f64, [0.0, 1.0, 0.0]),
        (2.375, [-s8, c8, 0.0]),
        (3.25, [-FRAC_1_SQRT_2, FRAC_1_SQRT_2, 0.0]),
    ] {
        let rig_obj = rows_object(PROP, &rows, frame, "Rig");
        let bone = find_bone(rig_obj, "Root");
        vec3_near(
            PROP,
            &format!("Root.tail@{frame}"),
            json_vec3(&bone["tail"]),
            want_tail,
            5e-3,
        );
        vec3_near(
            PROP,
            &format!("Root.head@{frame}"),
            json_vec3(&bone["head"]),
            [0.0, 0.0, 0.0],
            5e-3,
        );
    }
    let detail = rpc_ok(&sb, session, "scene.object_inspect", json!({"name": "Rig"}), PROP);
    let cs = fcurves(PROP, &detail);
    assert_eq!(cs.len(), 4, "{PROP}: only 4 quaternion curves expected, got {cs:?}");
    let path = "pose.bones[\"Root\"].rotation_quaternion";
    for idx in 0..4 {
        assert_curve(PROP, &detail, path, idx, 2);
    }
}
