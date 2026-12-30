use crate::common::{
    arg_f, arg_u, exr_rgb_mean, find_object, json_num, json_vec3, near, reset_scene, rpc_ok,
    run_blood,
};
use ba_tear_bb::oracles::read_exr;
use ba_tear_bb::{Sandbox, bb_property, require_cycles};
use serde_json::{Value, json};
use tear_pbt::prelude::*;

fn row_at(result: &Value, frame: f64) -> &Value {
    result["frames"]
        .as_array()
        .and_then(|rows| {
            rows.iter()
                .find(|r| r["frame"].as_f64().is_some_and(|f| (f - frame).abs() < 1e-6))
        })
        .unwrap_or_else(|| panic!("frame row {frame} missing in {result}"))
}

fn smoothstep(t: f64) -> f64 {
    3.0 * t * t - 2.0 * t * t * t
}

fn eval_vertex(ev: &Value, object: &str, frame: i64, index: usize) -> [f64; 3] {
    let row = ev["results"]
        .as_array()
        .and_then(|rows| {
            rows.iter().find(|r| {
                r["object"].as_str() == Some(object) && r["frame"].as_i64() == Some(frame)
            })
        })
        .unwrap_or_else(|| panic!("mesh.evaluate row {object}@{frame} missing"));
    let positions = row["positions"].as_array().expect("positions");
    json_vec3(&positions[index])
}

fn render_mean_with_camera(
    sb: &Sandbox,
    session: &str,
    rel_path: &str,
    frame: i64,
    camera: &str,
    samples: u32,
    prop: &str,
) -> [f64; 3] {
    let path = sb.path(rel_path);
    let res = rpc_ok(
        sb,
        session,
        "render.frame",
        json!({
            "frame": frame,
            "path": path,
            "camera": camera,
            "engine": "CYCLES",
            "device": "CPU",
            "file_format": "OPEN_EXR",
            "width": 16,
            "height": 16,
            "samples": samples,
            "denoise": false,
            "strict_warnings": false,
            "attach": "none",
        }),
        prop,
    );
    assert_eq!(
        res["file_format"].as_str(),
        Some("OPEN_EXR"),
        "{prop}: file_format"
    );
    assert_eq!(res["engine"].as_str(), Some("CYCLES"), "{prop}: engine");
    assert_eq!(res["device"].as_str(), Some("CPU"), "{prop}: device");
    let info =
        read_exr(&path).unwrap_or_else(|e| panic!("{prop}: read_exr {}: {e:#}", path.display()));
    let mean = exr_rgb_mean(&info);
    assert!(
        mean.iter().all(|v| v.is_finite() && *v > 0.0),
        "{prop}: {rel_path} frame {frame} mean={mean:?} not positive finite"
    );
    mean
}

#[test]
fn t08d_s01_step_exact_jump_and_extrapolation_subframes() {
    const PROP: &str = "P-BB-08D-S01-1";
    let sb = Sandbox::new("t08-s01-1").expect("sandbox");
    let session = "s";
    let script = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let f0 = baku.arg_u32("f0", 3u32)
    let q1 = baku.arg_u32("q1", 5u32)
    let q2 = baku.arg_u32("q2", 5u32)
    let v0 = baku.arg_f32("v0", 0.0)
    let v1 = baku.arg_f32("v1", 3.0)
    let v2 = baku.arg_f32("v2", -2.0)
    let f1 = f0 + q1
    let f2 = f1 + q2
    let _ = s.box("StepObj", 1.0, 1.0, 1.0)?
        .key_loc(f0, v0, 0.0, 0.0)?
        .key_loc(f1, v1, 0.0, 0.0)?
        .key_loc(f2, v2, 0.0, 0.0)?
        .interp(1u32, baku.Interp.Step)?
}
"#;
    let args = vec![
        arg_u("f0", 3),
        arg_u("q1", 5),
        arg_u("q2", 5),
        arg_f("v0", 0.0),
        arg_f("v1", 3.0),
        arg_f("v2", -2.0),
    ];
    let _ = run_blood(&sb, session, script, true, &args, PROP);

    let f0 = 3.0_f64;
    let f1 = 8.0_f64;
    let f2 = 13.0_f64;
    let frames = vec![
        0.0,
        f0,
        f0 + 0.5,
        f1 - 0.01,
        f1,
        f1 + 0.01,
        f2 - 0.01,
        f2,
        f2 + 7.0,
    ];
    let result = rpc_ok(
        &sb,
        session,
        "scene.object_inspect",
        json!({"objects": ["StepObj"], "frames": frames}),
        PROP,
    );
    let expected = [
        (0.0, 0.0),
        (f0, 0.0),
        (f0 + 0.5, 0.0),
        (f1 - 0.01, 0.0),
        (f1, 3.0),
        (f1 + 0.01, 3.0),
        (f2 - 0.01, 3.0),
        (f2, -2.0),
        (f2 + 7.0, -2.0),
    ];
    for (frame, want_x) in expected {
        let row = row_at(&result, frame);
        let obj = find_object(&row["objects"], "StepObj");
        let loc = json_vec3(&obj["location"]);
        near(
            PROP,
            &format!("loc.x at frame {frame}"),
            loc[0],
            want_x,
            1e-3,
        );
        near(PROP, &format!("loc.y at frame {frame}"), loc[1], 0.0, 1e-3);
        near(PROP, &format!("loc.z at frame {frame}"), loc[2], 0.0, 1e-3);
    }
}

#[test]
fn t08d_s01_bezier_autoclamped_monotone_and_symmetry() {
    const PROP: &str = "P-BB-08D-S01-2";
    let sb = Sandbox::new("t08-s01-2").expect("sandbox");
    let session = "s";
    let script = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let f0 = baku.arg_u32("f0", 1u32)
    let q1 = baku.arg_u32("q1", 1u32)
    let q2 = baku.arg_u32("q2", 1u32)
    let v0 = baku.arg_f32("v0", 0.0)
    let d1 = baku.arg_f32("d1", 5.0)
    let d2 = baku.arg_f32("d2", 1.0)
    let g1 = 4u32 * q1
    let g2 = 4u32 * q2
    let fm = f0 + g1
    let f1 = fm + g2
    let vm = v0 + d1
    let v1 = vm + d2
    let _ = s.box("Sym", 1.0, 1.0, 1.0)?
        .key_loc(f0, v0, 0.0, 0.0)?
        .key_loc(f1, v1, 0.0, 0.0)?
        .interp(1u32, baku.Interp.Bezier)?
    let _ = s.box("Clamp", 1.0, 1.0, 1.0)?
        .key_loc(f0, v0, 0.0, 0.0)?
        .key_loc(fm, vm, 0.0, 0.0)?
        .key_loc(f1, v1, 0.0, 0.0)?
        .interp(1u32, baku.Interp.Bezier)?
}
"#;

    bb_property(
        PROP,
        7,
        gens::tuple((
            gens::u32_range(1..=4),
            gens::u32_range(1..=3),
            gens::u32_range(1..=3),
            gens::f32_range(-2.0..=2.0),
            gens::f32_range(4.0..=10.0),
            gens::f32_range(0.5..=2.0),
        )),
        |_cx, (a_f0, a_q1, a_q2, a_v0, a_d1, a_d2)| {
            let args = vec![
                arg_u("f0", a_f0),
                arg_u("q1", a_q1),
                arg_u("q2", a_q2),
                arg_f("v0", f64::from(a_v0)),
                arg_f("d1", f64::from(a_d1)),
                arg_f("d2", f64::from(a_d2)),
            ];
            let _ = run_blood(&sb, session, script, true, &args, PROP);

            let f0 = u64::from(a_f0);
            let q1 = u64::from(a_q1);
            let q2 = u64::from(a_q2);
            let g1 = 4 * q1;
            let g2 = 4 * q2;
            let quarter = q1 + q2;
            let fm = f0 + g1;
            let f1 = fm + g2;
            let v0 = f64::from(a_v0);
            let vm = v0 + f64::from(a_d1);
            let v1 = vm + f64::from(a_d2);

            let sym_frames: Vec<u64> = vec![
                f0,
                f0 + quarter,
                f0 + 2 * quarter,
                f0 + 3 * quarter,
                f1,
            ];
            let mut clamp_frames: Vec<u64> = vec![
                f0,
                f0 + q1,
                f0 + 2 * q1,
                f0 + 3 * q1,
                fm - 1,
                fm,
                fm + 1,
                fm + q2,
                fm + 2 * q2,
                fm + 3 * q2,
                f1,
            ];
            clamp_frames.dedup();

            let mut all_frames: Vec<f64> = sym_frames
                .iter()
                .chain(clamp_frames.iter())
                .map(|&f| f as f64)
                .collect();
            all_frames.sort_by(f64::total_cmp);
            all_frames.dedup();

            let result = rpc_ok(
                &sb,
                session,
                "scene.object_inspect",
                json!({"objects": ["Sym", "Clamp"], "frames": all_frames}),
                PROP,
            );

            let sym_xs: Vec<f64> = sym_frames
                .iter()
                .map(|&f| {
                    let row = row_at(&result, f as f64);
                    let obj = find_object(&row["objects"], "Sym");
                    json_vec3(&obj["location"])[0]
                })
                .collect();
            let tol_end = 1e-3;
            assert!(
                (sym_xs[0] - v0).abs() <= tol_end,
                "{PROP}: Sym start {} != {v0}",
                sym_xs[0]
            );
            assert!(
                (sym_xs[4] - v1).abs() <= tol_end,
                "{PROP}: Sym end {} != {v1}",
                sym_xs[4]
            );
            for (t, got) in [0.25_f64, 0.5, 0.75].into_iter().zip(&sym_xs[1..4]) {
                let want = v0 + (v1 - v0) * smoothstep(t);
                assert!(
                    (got - want).abs() <= 3e-3,
                    "{PROP}: Sym smoothstep t={t} got {got} want {want} (v0={v0}, v1={v1})"
                );
            }
            assert!(
                (sym_xs[1] + sym_xs[3] - (v0 + v1)).abs() <= 3e-3,
                "{PROP}: Sym reflection asymmetry {} + {} vs {}",
                sym_xs[1],
                sym_xs[3],
                v0 + v1
            );
            assert!(
                (sym_xs[2] - 0.5 * (v0 + v1)).abs() <= 3e-3,
                "{PROP}: Sym midpoint {} vs {}",
                sym_xs[2],
                0.5 * (v0 + v1)
            );
            for w in sym_xs.windows(2) {
                assert!(
                    w[0] <= w[1] + 1e-3,
                    "{PROP}: Sym non-monotone {:?}",
                    sym_xs
                );
            }

            for (frame, want) in [(f0, v0), (fm, vm), (f1, v1)] {
                let row = row_at(&result, frame as f64);
                let obj = find_object(&row["objects"], "Clamp");
                let x = json_vec3(&obj["location"])[0];
                assert!(
                    (x - want).abs() <= 1e-3,
                    "{PROP}: Clamp key value at {frame} = {x}, want {want}"
                );
            }

            let clamp_xs: Vec<f64> = clamp_frames
                .iter()
                .map(|&f| {
                    let row = row_at(&result, f as f64);
                    let obj = find_object(&row["objects"], "Clamp");
                    let x = json_vec3(&obj["location"])[0];
                    assert!(
                        x >= v0 - 1e-3 && x <= v1 + 1e-3,
                        "{PROP}: Clamp overshoot at {f}: {x} outside [{v0}, {v1}]"
                    );
                    if f <= fm {
                        assert!(
                            x <= vm + 1e-3,
                            "{PROP}: Clamp left segment overshoot at {f}: {x} > {vm}"
                        );
                    } else {
                        assert!(
                            x >= vm - 1e-3,
                            "{PROP}: Clamp right segment undershoot at {f}: {x} < {vm}"
                        );
                    }
                    x
                })
                .collect();
            for w in clamp_xs.windows(2) {
                assert!(
                    w[0] <= w[1] + 1e-3,
                    "{PROP}: Clamp non-monotone {:?}",
                    clamp_xs
                );
            }
        },
    )
    .check();
}

#[test]
fn t08d_s01_per_channel_interpolation_isolation_rotation_radians() {
    const PROP: &str = "P-BB-08D-S01-3";
    let sb = Sandbox::new("t08-s01-3").expect("sandbox");
    let session = "s";
    let script = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let f0 = baku.arg_u32("f0", 1u32)
    let q = baku.arg_u32("q", 2u32)
    let v0 = baku.arg_f32("v0", -1.0)
    let v1 = baku.arg_f32("v1", 2.0)
    let r0 = baku.arg_f32("r0", -1.5)
    let r1 = baku.arg_f32("r1", 1.5)
    let s0 = baku.arg_f32("s0", 1.0)
    let s1 = baku.arg_f32("s1", 2.0)
    let f1 = f0 + 4u32 * q
    let _ = s.box("Mix", 1.0, 1.0, 1.0)?
        .key_loc(f0, v0, 0.0, 0.0)?
        .key_loc(f1, v1, 0.0, 0.0)?
        .key_rot(f0, 0.0, 0.0, r0)?
        .key_rot(f1, 0.0, 0.0, r1)?
        .key_scale(f0, s0, 1.0, 1.0)?
        .key_scale(f1, s1, 1.0, 1.0)?
        .interp(1u32, baku.Interp.Linear)?
        .interp(2u32, baku.Interp.Step)?
        .interp(3u32, baku.Interp.Bezier)?
}
"#;

    bb_property(
        PROP,
        6,
        gens::tuple((
            gens::u32_range(1..=4),
            gens::u32_range(1..=4),
            gens::f32_range(-3.0..=3.0),
            gens::f32_range(-3.0..=3.0),
            gens::f32_range(-3.0..=3.0),
            gens::f32_range(-3.0..=3.0),
            gens::f32_range(0.5..=2.0),
            gens::f32_range(0.5..=2.0),
        )),
        |_cx, (a_f0, a_q, a_v0, a_v1, a_r0, a_r1, a_s0, a_s1)| {
            let args = vec![
                arg_u("f0", a_f0),
                arg_u("q", a_q),
                arg_f("v0", f64::from(a_v0)),
                arg_f("v1", f64::from(a_v1)),
                arg_f("r0", f64::from(a_r0)),
                arg_f("r1", f64::from(a_r1)),
                arg_f("s0", f64::from(a_s0)),
                arg_f("s1", f64::from(a_s1)),
            ];
            let _ = run_blood(&sb, session, script, true, &args, PROP);

            let f0 = u64::from(a_f0);
            let q = u64::from(a_q);
            let f1 = f0 + 4 * q;
            let v0 = f64::from(a_v0);
            let v1 = f64::from(a_v1);
            let r0 = f64::from(a_r0);
            let r1 = f64::from(a_r1);
            let s0 = f64::from(a_s0);
            let s1 = f64::from(a_s1);
            let frames = [f0, f0 + q, f0 + 2 * q, f0 + 3 * q, f1];
            let frame_fs: Vec<f64> = frames.iter().map(|&f| f as f64).collect();
            let result = rpc_ok(
                &sb,
                session,
                "scene.object_inspect",
                json!({
                    "objects": ["Mix"],
                    "frames": frame_fs
                }),
                PROP,
            );
            let ts = [0.0_f64, 0.25, 0.5, 0.75, 1.0];
            let s_lo = s0.min(s1) - 1e-3;
            let s_hi = s0.max(s1) + 1e-3;
            for (&frame, t) in frames.iter().zip(ts) {
                let row = row_at(&result, frame as f64);
                let obj = find_object(&row["objects"], "Mix");
                let loc = json_vec3(&obj["location"]);
                let rot = json_vec3(&obj["rotation_euler"]);
                let scl = json_vec3(&obj["scale"]);

                let want_loc = v0 + t * (v1 - v0);
                assert!(
                    (loc[0] - want_loc).abs() <= 3e-3,
                    "{PROP}: loc.x t={t} got {} want {want_loc}",
                    loc[0]
                );
                assert!(
                    loc[1].abs() <= 1e-3 && loc[2].abs() <= 1e-3,
                    "{PROP}: loc.yz moved {loc:?}"
                );

                let want_rot = if t < 1.0 { r0 } else { r1 };
                assert!(
                    (rot[2] - want_rot).abs() <= 2e-3,
                    "{PROP}: rot.z t={t} got {} want {want_rot}",
                    rot[2]
                );
                assert!(
                    rot[0].abs() <= 1e-3 && rot[1].abs() <= 1e-3,
                    "{PROP}: rot.xy moved {rot:?}"
                );

                let want_scale = s0 + (s1 - s0) * smoothstep(t);
                assert!(
                    (scl[0] - want_scale).abs() <= 4e-3,
                    "{PROP}: scale.x t={t} got {} want {want_scale}",
                    scl[0]
                );
                assert!(
                    scl[0] >= s_lo && scl[0] <= s_hi,
                    "{PROP}: scale.x {} outside [{s_lo}, {s_hi}]",
                    scl[0]
                );
                assert!(
                    (scl[1] - 1.0).abs() <= 1e-3 && (scl[2] - 1.0).abs() <= 1e-3,
                    "{PROP}: scale.yz moved {scl:?}"
                );
            }
        },
    )
    .check();
}

#[test]
fn t08d_s01_shape_camera_light_step_bezier_roundtrip() {
    const PROP: &str = "P-BB-08D-S01-4";
    let sb = Sandbox::new("t08-s01-4").expect("sandbox");
    let session = "s";
    let script = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let step_mesh = s.mesh("TriStep", [0.0f32, 0.0f32, 0.0f32, 1.0f32, 0.0f32, 0.0f32, 0.0f32, 1.0f32, 0.0f32], [0u32, 1u32, 2u32])?
    let _ = step_mesh.shape_key("Smile", [0.0f32, 0.0f32, 0.0f32, 1.0f32, 0.0f32, 0.0f32, 0.0f32, 1.0f32, 1.0f32])?
    let _ = step_mesh.key_shape_key_named("Smile", 1u32, 0.0)?
        .key_shape_key_named("Smile", 11u32, 1.0)?
        .interp(4u32, baku.Interp.Step)?
    let bez_mesh = s.mesh("TriBez", [0.0f32, 0.0f32, 0.0f32, 1.0f32, 0.0f32, 0.0f32, 0.0f32, 1.0f32, 0.0f32], [0u32, 1u32, 2u32])?
    let _ = bez_mesh.shape_key("Smile", [0.0f32, 0.0f32, 0.0f32, 1.0f32, 0.0f32, 0.0f32, 0.0f32, 1.0f32, 1.0f32])?
    let _ = bez_mesh.key_shape_key_named("Smile", 1u32, 0.0)?
        .key_shape_key_named("Smile", 9u32, 1.0)?
        .interp(4u32, baku.Interp.Bezier)?
    s.sky(0.0, 0.0, 0.0)?
    let _ = s.box("LightCatcher", 1.4, 1.4, 1.4)?
    let _ = s.box("LightWall", 20.0, 0.2, 20.0)?.at(0.0, -1.7, 0.0)?
    s.shot(baku.Shot { frame: 1u32, name: "Wide", camera: baku.camera(35.0).at(0.0, -5.0, 1.5).look_at(0.0, 0.0, 0.0) })?
    s.camera_key_lens(1u32, 35.0)?
    s.camera_key_lens(11u32, 85.0)?
    s.camera_interp(baku.Interp.Step)?
    let lamp = s.light(baku.point(100.0, 0.1).at(2.0, -2.0, 3.0))?
    let _ = lamp.key_energy(1u32, 50.0)?.key_energy(11u32, 500.0)?.interp(baku.Interp.Step)?
    let _ = s.add_camera("LightCam", baku.camera(35.0).at(0.0, -5.0, 1.5).look_at(0.0, 0.0, 0.0))?
}
"#;
    let _ = run_blood(&sb, session, script, true, &[], PROP);

    let ev = rpc_ok(
        &sb,
        session,
        "mesh.evaluate",
        json!({"objects": ["TriStep", "TriBez"], "frames": [1, 3, 5, 9, 11], "solver": "BLENDER"}),
        PROP,
    );
    for (frame, want_z) in [(1i64, 0.0f64), (3, 0.0), (5, 0.0), (9, 0.0), (11, 1.0)] {
        let v2 = eval_vertex(&ev, "TriStep", frame, 2);
        assert!(
            (v2[2] - want_z).abs() <= 3e-3,
            "{PROP}: TriStep vertex2.z at frame {frame} = {}, want {want_z}",
            v2[2]
        );
    }
    for (frame, want_z) in [(1i64, 0.0f64), (3, 0.15625), (5, 0.5), (9, 1.0), (11, 1.0)] {
        let v2 = eval_vertex(&ev, "TriBez", frame, 2);
        assert!(
            (v2[2] - want_z).abs() <= 4e-3,
            "{PROP}: TriBez vertex2.z at frame {frame} = {}, want {want_z}",
            v2[2]
        );
    }
    for object in ["TriStep", "TriBez"] {
        let v0 = eval_vertex(&ev, object, 1, 0);
        let v1 = eval_vertex(&ev, object, 1, 1);
        assert!(
            v0[0].abs() <= 2e-3 && v0[1].abs() <= 2e-3 && v0[2].abs() <= 2e-3,
            "{PROP}: {object} base vertex0 moved {v0:?}"
        );
        assert!(
            (v1[0] - 1.0).abs() <= 2e-3 && v1[1].abs() <= 2e-3 && v1[2].abs() <= 2e-3,
            "{PROP}: {object} base vertex1 moved {v1:?}"
        );
    }

    let cam6 = rpc_ok(
        &sb,
        session,
        "scene.object_inspect",
        json!({"name": "Camera", "frame": 6}),
        PROP,
    );
    near(PROP, "camera lens at frame 6", json_num(&cam6["data"]["lens"]), 35.0, 2e-2);
    let cam11 = rpc_ok(
        &sb,
        session,
        "scene.object_inspect",
        json!({"name": "Camera", "frame": 11}),
        PROP,
    );
    near(PROP, "camera lens at frame 11", json_num(&cam11["data"]["lens"]), 85.0, 2e-2);
    let light_base = if require_cycles(PROP).is_some() {
        let render_mean = |prefix: &str, frame: i64| -> [f64; 3] {
            let rel = format!("{prefix}_f{frame}.exr");
            render_mean_with_camera(&sb, session, &rel, frame, "LightCam", 16, PROP)
        };
        let luma = |m: [f64; 3]| m[0] + m[1] + m[2];
        let base = render_mean("step", 1);
        let base_luma = luma(base);
        let mid = render_mean("step", 6);
        let ratio6 = luma(mid) / base_luma;
        assert!(
            (ratio6 - 1.0).abs() <= 0.08,
            "{PROP}: Step light energy ratio at frame 6 = {ratio6:.4}, want 1.0"
        );
        let end = render_mean("step", 11);
        let ratio11 = luma(end) / base_luma;
        assert!(
            (ratio11 - 10.0).abs() / 10.0 <= 0.08,
            "{PROP}: Step light energy ratio at frame 11 = {ratio11:.4}, want 10.0"
        );
        Some(base)
    } else {
        None
    };

    let blend = sb.path("interp_modes.blend");
    let blend_s = blend.to_string_lossy().into_owned();
    let saved = rpc_ok(&sb, session, "session.save", json!({"path": blend_s}), PROP);
    assert!(
        saved["bytes"].as_u64().is_some_and(|b| b > 0),
        "{PROP}: save returned {saved}"
    );
    reset_scene(&sb, session, PROP);
    let opened = rpc_ok(&sb, session, "session.open", json!({"path": blend_s}), PROP);
    assert!(
        opened["object_count"].as_u64().is_some(),
        "{PROP}: open returned {opened}"
    );

    let ev2 = rpc_ok(
        &sb,
        session,
        "mesh.evaluate",
        json!({"objects": ["TriStep", "TriBez"], "frames": [5, 11], "solver": "BLENDER"}),
        PROP,
    );
    let step5 = eval_vertex(&ev2, "TriStep", 5, 2);
    assert!(
        step5[2].abs() <= 3e-3,
        "{PROP}: reopened TriStep frame 5 z = {}",
        step5[2]
    );
    let step11 = eval_vertex(&ev2, "TriStep", 11, 2);
    assert!(
        (step11[2] - 1.0).abs() <= 3e-3,
        "{PROP}: reopened TriStep frame 11 z = {}",
        step11[2]
    );
    let bez5 = eval_vertex(&ev2, "TriBez", 5, 2);
    assert!(
        (bez5[2] - 0.5).abs() <= 4e-3,
        "{PROP}: reopened TriBez frame 5 z = {}",
        bez5[2]
    );
    let cam6b = rpc_ok(
        &sb,
        session,
        "scene.object_inspect",
        json!({"name": "Camera", "frame": 6}),
        PROP,
    );
    near(PROP, "reopened camera lens at frame 6", json_num(&cam6b["data"]["lens"]), 35.0, 2e-2);
    if let Some(base) = light_base {
        let mean =
            render_mean_with_camera(&sb, session, "step_reopen_f6.exr", 6, "LightCam", 16, PROP);
        let ratio = (mean[0] + mean[1] + mean[2]) / (base[0] + base[1] + base[2]);
        assert!(
            (ratio - 1.0).abs() <= 0.08,
            "{PROP}: reopened Step light energy ratio at frame 6 = {ratio:.4}, want 1.0"
        );
    }
}

#[test]
fn t08d_s01_default_keyframe_interpolation_is_linear() {
    const PROP: &str = "P-BB-08D-S01-5";
    let sb = Sandbox::new("t08-s01-5").expect("sandbox");
    let session = "s";
    let script = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    s.sky(0.0, 0.0, 0.0)?
    let _ = s.box("Default", 1.0, 1.0, 1.0)?
        .key_loc(2u32, 0.0, 0.0, 0.0)?
        .key_loc(10u32, 8.0, 0.0, 0.0)?
        .key_rot(2u32, 0.0, 0.0, -1.0)?
        .key_rot(10u32, 0.0, 0.0, 2.0)?
        .key_scale(2u32, 1.0, 1.0, 1.0)?
        .key_scale(10u32, 2.0, 1.0, 1.0)?
    let _ = s.box("LightCatcher", 20.0, 0.2, 20.0)?.at(0.0, -1.7, 0.0)?
    let tri = s.mesh("TriDef", [0.0f32, 0.0f32, 0.0f32, 1.0f32, 0.0f32, 0.0f32, 0.0f32, 1.0f32, 0.0f32], [0u32, 1u32, 2u32])?
    let _ = tri.shape_key("Smile", [0.0f32, 0.0f32, 0.0f32, 1.0f32, 0.0f32, 0.0f32, 0.0f32, 1.0f32, 1.0f32])?
    let _ = tri.key_shape_key_named("Smile", 1u32, 0.0)?.key_shape_key_named("Smile", 9u32, 1.0)?
    s.shot(baku.Shot { frame: 1u32, name: "Wide", camera: baku.camera(35.0).at(0.0, -5.0, 1.5).look_at(0.0, 0.0, 0.0) })?
    s.camera_key_lens(2u32, 35.0)?
    s.camera_key_lens(10u32, 75.0)?
    let lamp = s.light(baku.point(100.0, 0.1).at(2.0, -2.0, 3.0))?
    let _ = lamp.key_energy(2u32, 100.0)?.key_energy(10u32, 900.0)?
    let _ = s.add_camera("LightCam", baku.camera(35.0).at(0.0, -5.0, 1.5).look_at(0.0, 0.0, 0.0))?
}
"#;
    let _ = run_blood(&sb, session, script, true, &[], PROP);

    let frames = vec![2.0_f64, 4.0, 6.0, 8.0, 10.0];
    let result = rpc_ok(
        &sb,
        session,
        "scene.object_inspect",
        json!({"objects": ["Default"], "frames": frames}),
        PROP,
    );
    let want_loc = [0.0_f64, 2.0, 4.0, 6.0,8.0];
    let want_rot = [-1.0_f64, -0.25, 0.5, 1.25, 2.0];
    let want_scale = [1.0_f64, 1.25, 1.5, 1.75, 2.0];
    for ((&frame, loc_want), (rot_want, scale_want)) in frames
        .iter()
        .zip(want_loc)
        .zip(want_rot.into_iter().zip(want_scale))
    {
        let row = row_at(&result, frame);
        let obj = find_object(&row["objects"], "Default");
        let loc = json_vec3(&obj["location"]);
        let rot = json_vec3(&obj["rotation_euler"]);
        let scl = json_vec3(&obj["scale"]);
        assert!(
            (loc[0] - loc_want).abs() <= 3e-3,
            "{PROP}: default loc.x at {frame} = {}, want {loc_want}",
            loc[0]
        );
        assert!(
            (rot[2] - rot_want).abs() <= 3e-3,
            "{PROP}: default rot.z at {frame} = {}, want {rot_want}",
            rot[2]
        );
        assert!(
            (scl[0] - scale_want).abs() <= 4e-3,
            "{PROP}: default scale.x at {frame} = {}, want {scale_want}",
            scl[0]
        );
        assert!(
            loc[1].abs() <= 1e-3
                && loc[2].abs() <= 1e-3
                && rot[0].abs() <= 1e-3
                && rot[1].abs() <= 1e-3
                && (scl[1] - 1.0).abs() <= 1e-3
                && (scl[2] - 1.0).abs() <= 1e-3,
            "{PROP}: unrelated channels moved at {frame}"
        );
    }

    let want_lens = [35.0_f64, 45.0, 55.0, 65.0, 75.0];
    for (&frame, lens_want) in frames.iter().zip(want_lens) {
        let frame_i = frame as i64;
        let cam = rpc_ok(
            &sb,
            session,
            "scene.object_inspect",
            json!({"name": "Camera", "frame": frame_i}),
            PROP,
        );
        near(
            PROP,
            &format!("default camera lens at {frame_i}"),
            json_num(&cam["data"]["lens"]),
            lens_want,
            2e-2,
        );
    }
    if require_cycles(PROP).is_some() {
        let render_mean = |frame: i64| -> [f64; 3] {
            let rel = format!("default_f{frame}.exr");
            render_mean_with_camera(&sb, session, &rel, frame, "LightCam", 16, PROP)
        };
        let base = render_mean(2);
        let base_luma = base[0] + base[1] + base[2];
        for (frame, energy_want) in [(4i64, 300.0_f64), (6, 500.0), (8, 700.0), (10, 900.0)] {
            let mean = render_mean(frame);
            let ratio = (mean[0] + mean[1] + mean[2]) / base_luma;
            let want_ratio = energy_want / 100.0;
            assert!(
                (ratio - want_ratio).abs() / want_ratio <= 0.08,
                "{PROP}: default light energy ratio at frame {frame} = {ratio:.4}, want {want_ratio:.4}"
            );
        }
    }

    let ev = rpc_ok(
        &sb,
        session,
        "mesh.evaluate",
        json!({"objects": ["TriDef"], "frames": [1, 3, 5, 9], "solver": "BLENDER"}),
        PROP,
    );
    for (frame, want_z) in [(1i64, 0.0f64), (3, 0.15625), (5, 0.5), (9, 1.0)] {
        let v2 = eval_vertex(&ev, "TriDef", frame, 2);
        assert!(
            (v2[2] - want_z).abs() <= 4e-3,
            "{PROP}: default shape key smoothstep at {frame} z = {}, want {want_z}",
            v2[2]
        );
    }
}
