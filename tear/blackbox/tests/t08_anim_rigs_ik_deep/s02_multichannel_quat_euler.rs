use ba_tear_bb::{Sandbox, bb_property, require_cycles};
use serde_json::{Value, json};
use std::f64::consts::{FRAC_1_SQRT_2, FRAC_PI_8, PI};
use tear_pbt::prelude::*;

use crate::common::*;

fn row_at(result: &Value, frame: f64) -> &Value {
    let rows = result["frames"].as_array().expect("frames array");
    rows.iter()
        .find(|r| {
            let f = r["frame"].as_f64().expect("frame number");
            (f - frame).abs() < 1e-3
        })
        .unwrap_or_else(|| panic!("missing evaluated row for frame {frame}"))
}

fn mat_entry(value: &Value, row: usize, col: usize) -> f64 {
    value
        .as_array()
        .expect("matrix rows")
        .get(row)
        .and_then(Value::as_array)
        .and_then(|r| r.get(col))
        .and_then(Value::as_f64)
        .unwrap_or_else(|| panic!("matrix entry ({row},{col})"))
}

fn normalize3(v: [f64; 3]) -> [f64; 3] {
    let len = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    [v[0] / len, v[1] / len, v[2] / len]
}

fn forward_of(obj: &Value) -> [f64; 3] {
    let mw = &obj["matrix_world"];
    normalize3([
        -mat_entry(mw, 0, 2),
        -mat_entry(mw, 1, 2),
        -mat_entry(mw, 2, 2),
    ])
}

fn bone_points(rig_row: &Value, bone: &str) -> ([f64; 3], [f64; 3]) {
    let b = find_bone(rig_row, bone);
    (json_vec3(&b["head"]), json_vec3(&b["tail"]))
}

fn quat_rot_xyzw(q: [f64; 4], v: [f64; 3]) -> [f64; 3] {
    let [qx, qy, qz, qw] = q;
    let norm = (qx * qx + qy * qy + qz * qz + qw * qw).sqrt();
    let (x, y, z, w) = (qx / norm, qy / norm, qz / norm, qw / norm);
    let tx = 2.0 * (y * v[2] - z * v[1]);
    let ty = 2.0 * (z * v[0] - x * v[2]);
    let tz = 2.0 * (x * v[1] - y * v[0]);
    [
        v[0] + w * tx + (y * tz - z * ty),
        v[1] + w * ty + (z * tx - x * tz),
        v[2] + w * tz + (x * ty - y * tx),
    ]
}

fn light_cycles_script(interp: &str) -> String {
    format!(
        r#"use baku;
pub fn run(s: baku.Scene) needs {{ baku.Baku }} fails {{ baku.BaError }} {{
    s.sky(0.0, 0.0, 0.0)?
    let mat = s.material("M", baku.pbr(0.78, 0.78, 0.78, 0.0, 0.6))?
    let bx = s.box("Box", 1.4, 1.4, 1.4)?
    bx.mat(mat)?
    s.shot(baku.Shot {{ frame: 1u32, name: "Main", camera: baku.camera(50.0).at(0.0, -4.5, 1.0).look_at(0.0, 0.0, 0.0) }})?
    let lamp = s.light(baku.area(100.0, 1.2).at(2.0, -2.5, 2.8).look_at(0.0, 0.0, 0.0))?
    let _ = lamp.hide_from_camera()?
    let _ = lamp.key_energy(1u32, 100.0)?.key_energy(11u32, 300.0)?
    let _ = lamp.key_color(1u32, 1.0, 0.25, 0.25)?.key_color(11u32, 0.25, 1.0, 0.25)?
    let _ = lamp.interp(baku.Interp.{interp})?
    s.frame_range(1i32, 11i32)?
}}
"#
    )
}

#[test]
fn t08d_s02_multichannel_trs_per_channel_interp_and_persist() {
    const PROP: &str = "P-BB-08D-S02-1";
    let sb = Sandbox::new("t08-s02-1").expect("sandbox");
    let session = "s";
    let blend = sb.path("trs.blend");
    let blend_s = blend.to_string_lossy().into_owned();
    let script = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let o = s.box("Hero", 1.0, 1.0, 1.0)?
    let _ = o.key_loc(0u32, 0.0, 0.0, 0.0)?.key_loc(10u32, 10.0, 0.0, 0.0)?
    let _ = o.key_rot(0u32, 0.0, 0.0, 0.0)?.key_rot(20u32, 0.0, 0.0, 1.5707963)?
    let _ = o.key_scale(5u32, 1.0, 1.0, 1.0)?.key_scale(15u32, 3.0, 1.0, 1.0)?
    let _ = o.interp(1u32, baku.Interp.Linear)?
    let _ = o.interp(2u32, baku.Interp.Step)?
    let _ = o.interp(3u32, baku.Interp.Bezier)?
    s.frame_range(0i32, 25i32)?
    s.save_blend_current(baku.arg_str("save", "trs.blend"))?
}
"#;
    let _ = run_blood(&sb, session, script, true, &[arg_s("save", &blend_s)], PROP);

    let detail = rpc_ok(
        &sb,
        session,
        "scene.object_inspect",
        json!({"name": "Hero", "frame": 5}),
        PROP,
    );
    let fcurves = detail["fcurves"].as_array().expect("fcurves array");
    assert_eq!(
        fcurves.len(),
        9,
        "{PROP}: expected 9 TRS fcurves, got {fcurves:?}"
    );
    let mut seen = std::collections::BTreeSet::new();
    for fc in fcurves {
        let path = fc["data_path"].as_str().expect("data_path").to_string();
        let idx = fc["index"].as_u64().expect("index");
        assert_eq!(
            fc["keyframe_count"].as_u64(),
            Some(2),
            "{PROP}: {path}[{idx}] keyframe_count"
        );
        assert!(seen.insert((path, idx)), "{PROP}: duplicate fcurve path/index");
    }
    for path in ["location", "rotation_euler", "scale"] {
        for idx in 0u64..3 {
            assert!(
                seen.contains(&(path.to_string(), idx)),
                "{PROP}: missing fcurve {path}[{idx}]"
            );
        }
    }

    let _ = rpc_err_code(
        &sb,
        session,
        "scene.object_inspect",
        json!({"name": "Hero", "frame": 5.5}),
        "VALIDATION_ERROR",
        PROP,
    );

    let check_trs = |frames: &[f64], stage: &str| {
        let rows = rpc_ok(
            &sb,
            session,
            "scene.object_inspect",
            json!({"objects": ["Hero"], "frames": frames}),
            PROP,
        );
        for &t in frames {
            let row = row_at(&rows, t);
            let obj = find_object(&row["objects"], "Hero");
            let loc = json_vec3(&obj["local_location"]);
            let rot = json_vec3(&obj["local_rotation_euler"]);
            let scl = json_vec3(&obj["local_scale"]);
            let want_x = if t <= 0.0 {
                0.0
            } else if t < 10.0 {
                t
            } else {
                10.0
            };
            near(PROP, &format!("{stage} loc.x@{t}"), loc[0], want_x, 3e-3);
            assert!(
                loc[1].abs() <= 2e-3 && loc[2].abs() <= 2e-3,
                "{PROP}: {stage} loc y/z leaked at {t}: {loc:?}"
            );
            let want_rot = if t < 20.0 { 0.0 } else { PI / 2.0 };
            near(PROP, &format!("{stage} rot.z@{t}"), rot[2], want_rot, 2e-3);
            assert!(
                rot[0].abs() <= 2e-3 && rot[1].abs() <= 2e-3,
                "{PROP}: {stage} rot x/y leaked at {t}: {rot:?}"
            );
            if t <= 5.0 {
                near(PROP, &format!("{stage} scale.x@{t}"), scl[0], 1.0, 2e-3);
            } else if t >= 15.0 {
                near(PROP, &format!("{stage} scale.x@{t}"), scl[0], 3.0, 2e-3);
            } else if (t - 10.0).abs() < 1e-9 {
                near(
                    PROP,
                    &format!("{stage} scale.x midpoint@{t}"),
                    scl[0],
                    2.0,
                    0.10,
                );
            } else {
                assert!(
                    (1.0 - 0.01..=3.0 + 0.01).contains(&scl[0]),
                    "{PROP}: {stage} scale.x range at {t}: {}",
                    scl[0]
                );
            }
            assert!(
                (scl[1] - 1.0).abs() <= 2e-3 && (scl[2] - 1.0).abs() <= 2e-3,
                "{PROP}: {stage} scale y/z leaked at {t}: {scl:?}"
            );
        }
    };

    let frames = vec![0.0, 4.5, 5.0, 5.5, 8.0, 9.5, 10.0, 15.0, 19.0, 19.5, 20.0, 25.0];
    check_trs(&frames, "authored");

    reset_scene(&sb, session, PROP);
    let _ = rpc_ok(
        &sb,
        session,
        "session.open",
        json!({"path": blend_s}),
        PROP,
    );
    check_trs(&[4.5, 10.0, 19.5, 20.0], "reopened");
}

#[test]
fn t08d_s02_euler_multi_turn_unwrapped_vs_principal_wrap() {
    const PROP: &str = "P-BB-08D-S02-2";
    let sb = Sandbox::new("t08-s02-2").expect("sandbox");
    let session = "s";
    let script = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let f0 = baku.arg_u32("f0", 1u32)
    let f1 = baku.arg_u32("f1", 11u32)
    let tx = baku.arg_f32("tx", 0.0)
    let ty = baku.arg_f32("ty", 0.0)
    let tz = baku.arg_f32("tz", 0.0)
    let p0x = baku.arg_f32("p0x", 0.0)
    let p0y = baku.arg_f32("p0y", 0.0)
    let p0z = baku.arg_f32("p0z", 0.0)
    let p1x = baku.arg_f32("p1x", 0.0)
    let p1y = baku.arg_f32("p1y", 0.0)
    let p1z = baku.arg_f32("p1z", 0.0)
    let spin = s.box("Spin", 0.5, 0.5, 0.5)?
    let _ = spin.key_rot(f0, 0.0, 0.0, 0.0)?.key_rot(f1, tx, ty, tz)?
    let _ = spin.interp(2u32, baku.Interp.Linear)?
    let prin = s.box("Principal", 0.5, 0.5, 0.5)?
    let _ = prin.key_rot(f0, p0x, p0y, p0z)?.key_rot(f1, p1x, p1y, p1z)?
    let _ = prin.interp(2u32, baku.Interp.Linear)?
}
"#;
    let generator = gens::tuple((
        gens::i32_range(0..=2),
        gens::bool(),
        gens::u32_range(1..=2),
        gens::u32_range(1..=8),
        gens::u32_range(2..=10),
    ));
    bb_property(PROP, 6, generator, |_cx, val| {
        let (axis, neg, k, f0, gap) = val;
        let f1 = f0 + gap;
        let sign = if neg { -1.0 } else { 1.0 };
        let theta = sign * (2.0 * f64::from(k)) * PI;
        let (tx, ty, tz) = match axis {
            0 => (theta, 0.0, 0.0),
            1 => (0.0, theta, 0.0),
            _ => (0.0, 0.0, theta),
        };
        let (p0x, p0y, p0z) = match axis {
            0 => (-PI, 0.0, 0.0),
            1 => (0.0, -PI, 0.0),
            _ => (0.0, 0.0, -PI),
        };
        let (p1x, p1y, p1z) = match axis {
            0 => (PI, 0.0, 0.0),
            1 => (0.0, PI, 0.0),
            _ => (0.0, 0.0, PI),
        };
        let args = vec![
            arg_u("f0", f0),
            arg_u("f1", f1),
            arg_f("tx", tx),
            arg_f("ty", ty),
            arg_f("tz", tz),
            arg_f("p0x", p0x),
            arg_f("p0y", p0y),
            arg_f("p0z", p0z),
            arg_f("p1x", p1x),
            arg_f("p1y", p1y),
            arg_f("p1z", p1z),
        ];
        let _ = run_blood(&sb, session, script, true, &args, PROP);
        let f0f = f64::from(f0);
        let gapf = f64::from(gap);
        let us = [0.0, 0.25, 0.5, 0.75, 1.0];
        let frames: Vec<f64> = us.iter().map(|u| f0f + u * gapf).collect();
        let rows = rpc_ok(
            &sb,
            session,
            "scene.object_inspect",
            json!({"objects": ["Spin", "Principal"], "frames": frames}),
            PROP,
        );
        for &u in &us {
            let t = f0f + u * gapf;
            let row = row_at(&rows, t);
            let spot = find_object(&row["objects"], "Spin");
            let raw = json_vec3(&spot["local_rotation_euler"]);
            for (i, &ri) in raw.iter().enumerate() {
                let want = if i == axis as usize { theta * u } else { 0.0 };
                near(PROP, &format!("Spin raw[{i}] u={u}"), ri, want, 2e-3);
            }
            let angle = theta * u;
            let (c, s) = (angle.cos(), angle.sin());
            let rot = match axis {
                0 => [[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]],
                1 => [[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]],
                _ => [[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]],
            };
            let mw = &spot["matrix_world"];
            for (r, rot_row) in rot.iter().enumerate() {
                for (col, &want) in rot_row.iter().enumerate() {
                    let got = mat_entry(mw, r, col);
                    near(PROP, &format!("Spin world[{r}][{col}] u={u}"), got, want, 3e-3);
                }
            }
            let world_rot = json_vec3(&spot["rotation_euler"]);
            for (i, &wr) in world_rot.iter().enumerate() {
                assert!(
                    (-PI - 0.01..=PI + 0.01).contains(&wr),
                    "{PROP}: Spin world rotation_euler[{i}]={wr} not principal at u={u}"
                );
            }
            let prin = find_object(&row["objects"], "Principal");
            let praw = json_vec3(&prin["local_rotation_euler"]);
            for (i, &pri) in praw.iter().enumerate() {
                let want = if i == axis as usize {
                    if u < 1e-9 {
                        -PI
                    } else if u > 1.0 - 1e-9 {
                        PI
                    } else {
                        -PI + 2.0 * PI * u
                    }
                } else {
                    0.0
                };
                near(PROP, &format!("Principal raw[{i}] u={u}"), pri, want, 2e-3);
            }
            if (u - 0.5).abs() < 1e-9 {
                let pm = &prin["matrix_world"];
                for r in 0..3 {
                    for col in 0..3 {
                        let want = if r == col { 1.0 } else { 0.0 };
                        near(
                            PROP,
                            &format!("Principal world[{r}][{col}]"),
                            mat_entry(pm, r, col),
                            want,
                            3e-3,
                        );
                    }
                }
            }
        }
    })
    .check();
}

#[test]
fn t08d_s02_subframe_multisegment_linear_and_step_pbt() {
    const PROP: &str = "P-BB-08D-S02-3";
    let sb = Sandbox::new("t08-s02-3").expect("sandbox");
    let session = "s";
    let script = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let f0 = baku.arg_u32("f0", 2u32)
    let f1 = baku.arg_u32("f1", 5u32)
    let f2 = baku.arg_u32("f2", 8u32)
    let x0 = baku.arg_f32("x0", 0.0)
    let y0 = baku.arg_f32("y0", 0.0)
    let z0 = baku.arg_f32("z0", 0.0)
    let x1 = baku.arg_f32("x1", 0.0)
    let y1 = baku.arg_f32("y1", 0.0)
    let z1 = baku.arg_f32("z1", 0.0)
    let x2 = baku.arg_f32("x2", 0.0)
    let y2 = baku.arg_f32("y2", 0.0)
    let z2 = baku.arg_f32("z2", 0.0)
    let lin = s.box("Linear", 0.5, 0.5, 0.5)?
    let _ = lin.key_loc(f0, x0, y0, z0)?.key_loc(f1, x1, y1, z1)?.key_loc(f2, x2, y2, z2)?
    let _ = lin.interp(1u32, baku.Interp.Linear)?
    let stp = s.box("Step", 0.5, 0.5, 0.5)?
    let _ = stp.key_loc(f0, x0, y0, z0)?.key_loc(f1, x1, y1, z1)?.key_loc(f2, x2, y2, z2)?
    let _ = stp.interp(1u32, baku.Interp.Step)?
}
"#;
    let generator = gens::tuple((
        gens::tuple((
            gens::u32_range(2..=5),
            gens::u32_range(2..=5),
            gens::u32_range(2..=5),
        )),
        gens::tuple((
            gens::f32_range(-4.0..=4.0),
            gens::f32_range(-4.0..=4.0),
            gens::f32_range(-4.0..=4.0),
        )),
        gens::tuple((
            gens::f32_range(-4.0..=4.0),
            gens::f32_range(-4.0..=4.0),
            gens::f32_range(-4.0..=4.0),
        )),
        gens::tuple((
            gens::f32_range(-4.0..=4.0),
            gens::f32_range(-4.0..=4.0),
            gens::f32_range(-4.0..=4.0),
        )),
    ));
    bb_property(PROP, 6, generator, |_cx, val| {
        let ((f0, g1, g2), (a0, b0, c0), (a1, b1, c1), (a2, b2, c2)) = val;
        let f1v = f0 + g1;
        let f2v = f1v + g2;
        let args = vec![
            arg_u("f0", f0),
            arg_u("f1", f1v),
            arg_u("f2", f2v),
            arg_f("x0", f64::from(a0)),
            arg_f("y0", f64::from(b0)),
            arg_f("z0", f64::from(c0)),
            arg_f("x1", f64::from(a1)),
            arg_f("y1", f64::from(b1)),
            arg_f("z1", f64::from(c1)),
            arg_f("x2", f64::from(a2)),
            arg_f("y2", f64::from(b2)),
            arg_f("z2", f64::from(c2)),
        ];
        let _ = run_blood(&sb, session, script, true, &args, PROP);
        let f0f = f64::from(f0);
        let f1f = f64::from(f1v);
        let f2f = f64::from(f2v);
        let queries = [
            f0f - 1.0,
            f0f + 0.25,
            f0f + 0.75,
            f1f - 0.5,
            f1f,
            f1f + 0.5,
            f1f + 0.75,
            f2f - 0.25,
            f2f,
            f2f + 1.0,
        ];
        let frame_before = json_num(
            &rpc_ok(&sb, session, "scene.inspect", json!({}), PROP)["frame_current"],
        );
        let rows = rpc_ok(
            &sb,
            session,
            "scene.object_inspect",
            json!({"objects": ["Linear", "Step"], "frames": queries}),
            PROP,
        );
        let frame_after = json_num(
            &rpc_ok(&sb, session, "scene.inspect", json!({}), PROP)["frame_current"],
        );
        near(PROP, "current frame preserved", frame_after, frame_before, 1e-6);
        let v0 = [f64::from(a0), f64::from(b0), f64::from(c0)];
        let v1 = [f64::from(a1), f64::from(b1), f64::from(c1)];
        let v2 = [f64::from(a2), f64::from(b2), f64::from(c2)];
        for &t in &queries {
            let row = row_at(&rows, t);
            let lin = find_object(&row["objects"], "Linear");
            let stp = find_object(&row["objects"], "Step");
            let l_loc = json_vec3(&lin["local_location"]);
            let s_loc = json_vec3(&stp["local_location"]);
            let l_world = json_vec3(&lin["location"]);
            assert!(
                dist3(l_world, l_loc) <= 2e-3,
                "{PROP}: Linear world/local mismatch at {t}: {l_world:?} vs {l_loc:?}"
            );
            let exp_lin: [f64; 3] = std::array::from_fn(|i| {
                if t <= f0f {
                    v0[i]
                } else if t >= f2f {
                    v2[i]
                } else if t < f1f {
                    v0[i] + (t - f0f) / (f1f - f0f) * (v1[i] - v0[i])
                } else {
                    v1[i] + (t - f1f) / (f2f - f1f) * (v2[i] - v1[i])
                }
            });
            let exp_step: [f64; 3] = std::array::from_fn(|i| {
                if t < f1f {
                    v0[i]
                } else if t < f2f {
                    v1[i]
                } else {
                    v2[i]
                }
            });
            for (c, (got, want)) in l_loc.iter().zip(exp_lin.iter()).enumerate() {
                near(PROP, &format!("linear[{c}]@{t}"), *got, *want, 3e-3);
            }
            for (c, (got, want)) in s_loc.iter().zip(exp_step.iter()).enumerate() {
                near(PROP, &format!("step[{c}]@{t}"), *got, *want, 2e-3);
            }
        }
    })
    .check();
}

#[test]
fn t08d_s02_quaternion_bone_same_hemisphere_nlerp() {
    const PROP: &str = "P-BB-08D-S02-4";
    let sb = Sandbox::new("t08-s02-4").expect("sandbox");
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
    let _ = rig.key_bones("", baku.BONE_LAYER_REPLACE, [1.0, 11.0], ["Root"],
        [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.70710678, 0.70710678], [])?
}
"#;
    let _ = run_blood(&sb, session, script, true, &[arg_s("seed", &seed_s)], PROP);
    let rows = rpc_ok(
        &sb,
        session,
        "scene.object_inspect",
        json!({"objects": ["Rig"], "frames": [1, 3, 6, 9, 11], "bones": true}),
        PROP,
    );
    let q0 = [0.0, 0.0, 0.0, 1.0];
    let q1 = [0.0, 0.0, FRAC_1_SQRT_2, FRAC_1_SQRT_2];
    for frame in [1.0, 3.0, 6.0, 9.0, 11.0] {
        let row = row_at(&rows, frame);
        let rig = find_object(&row["objects"], "Rig");
        let (head, tail) = bone_points(rig, "Root");
        vec3_near(PROP, &format!("Root head @{frame}"), head, [0.0, 0.0, 0.0], 5e-3);
        let u = (frame - 1.0) / 10.0;
        let q = [
            q0[0] * (1.0 - u) + q1[0] * u,
            q0[1] * (1.0 - u) + q1[1] * u,
            q0[2] * (1.0 - u) + q1[2] * u,
            q0[3] * (1.0 - u) + q1[3] * u,
        ];
        let want_tail = quat_rot_xyzw(q, [0.0, 1.0, 0.0]);
        vec3_near(PROP, &format!("Root tail @{frame}"), tail, want_tail, 5e-3);
        let axis = [tail[0] - head[0], tail[1] - head[1], tail[2] - head[2]];
        let len = (axis[0] * axis[0] + axis[1] * axis[1] + axis[2] * axis[2]).sqrt();
        near(PROP, &format!("bone unit length @{frame}"), len, 1.0, 5e-3);
        assert!(
            tail.iter().all(|v| v.is_finite()) && head.iter().all(|v| v.is_finite()),
            "{PROP}: nonfinite bone matrix at {frame}"
        );
    }
}

#[test]
fn t08d_s02_antipodal_quat_shortest_path_keyed_bone() {
    const PROP: &str = "P-BB-08D-S02-5";
    let sb = Sandbox::new("t08-s02-5").expect("sandbox");
    let session = "s";
    let seed = write_rig_seed_glb(&sb, "rig_seed.glb");
    let seed_s = seed.to_string_lossy().into_owned();
    let script = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku, baku.BakuExt } fails { baku.BaError } {
    let seed = baku.arg_str("seed", "rig_seed.glb")
    let q0x = baku.arg_f32("q0x", 0.0)
    let q0y = baku.arg_f32("q0y", 0.0)
    let q0z = baku.arg_f32("q0z", 0.0)
    let q0w = baku.arg_f32("q0w", 1.0)
    let q1x = baku.arg_f32("q1x", 0.0)
    let q1y = baku.arg_f32("q1y", 0.0)
    let q1z = baku.arg_f32("q1z", 0.0)
    let q1w = baku.arg_f32("q1w", 1.0)
    let _ = s.import_glb(seed)?
    let rig = s.object("Rig")?
    s.armature_put(rig, [
        baku.BoneDef { name: "Root", parent: baku.BONE_ROOT, head: [0.0, 0.0, 0.0], tail: [0.0, 1.0, 0.0], roll: 0.0 }
    ])?
    let _ = rig.key_bones("", baku.BONE_LAYER_REPLACE, [1.0, 11.0], ["Root"],
        [q0x, q0y, q0z, q0w, q1x, q1y, q1z, q1w], [])?
}
"#;
    let quat_args = |q0: [f64; 4], q1: [f64; 4], seed: &str| {
        vec![
            arg_s("seed", seed),
            arg_f("q0x", q0[0]),
            arg_f("q0y", q0[1]),
            arg_f("q0z", q0[2]),
            arg_f("q0w", q0[3]),
            arg_f("q1x", q1[0]),
            arg_f("q1y", q1[1]),
            arg_f("q1z", q1[2]),
            arg_f("q1w", q1[3]),
        ]
    };

    // Blender F-Curves interpolate quaternion components independently and
    // keyframes are stored normalized without sign alignment, so antipodal keys
    // (q and -q) are not flipped onto one hemisphere.
    // Case 0: q and -q represent the same +90deg Z rotation; intermediate keys
    // stay on that rotation, while the exact zero-crossing at frame 6 collapses
    // to the raw zero quaternion and uses Blender's 180deg-X fallback.
    let q_pos = [0.0, 0.0, FRAC_1_SQRT_2, FRAC_1_SQRT_2];
    let q_neg = [-q_pos[0], -q_pos[1], -q_pos[2], -q_pos[3]];
    let _ = run_blood(
        &sb,
        session,
        script,
        true,
        &quat_args(q_pos, q_neg, &seed_s),
        PROP,
    );
    let rows = rpc_ok(
        &sb,
        session,
        "scene.object_inspect",
        json!({"objects": ["Rig"], "frames": [1, 3, 6, 9, 11], "bones": true}),
        PROP,
    );
    for frame in [1.0, 3.0, 6.0, 9.0, 11.0] {
        let row = row_at(&rows, frame);
        let rig = find_object(&row["objects"], "Rig");
        let (head, tail) = bone_points(rig, "Root");
        vec3_near(
            PROP,
            &format!("antipodal q/-q head @{frame}"),
            head,
            [0.0, 0.0, 0.0],
            2e-2,
        );
        let want_tail = if (frame - 6.0).abs() < 1e-9 {
            [0.0, -1.0, 0.0]
        } else {
            [-1.0, 0.0, 0.0]
        };
        vec3_near(
            PROP,
            &format!("antipodal q/-q tail @{frame}"),
            tail,
            want_tail,
            2e-2,
        );
        let axis = [tail[0] - head[0], tail[1] - head[1], tail[2] - head[2]];
        let len = (axis[0] * axis[0] + axis[1] * axis[1] + axis[2] * axis[2]).sqrt();
        near(PROP, &format!("antipodal unit axis @{frame}"), len, 1.0, 2e-2);
    }

    // Case 1: identity -> -q(+90deg Z): component-wise interpolation yields the
    // normalized lerp of the raw components, not the +45deg shortest arc.
    let q_id = [0.0, 0.0, 0.0, 1.0];
    let _ = run_blood(
        &sb,
        session,
        script,
        true,
        &quat_args(q_id, q_neg, &seed_s),
        PROP,
    );
    let rows = rpc_ok(
        &sb,
        session,
        "scene.object_inspect",
        json!({"objects": ["Rig"], "frames": [1, 3, 6, 9, 11], "bones": true}),
        PROP,
    );
    for frame in [1.0, 3.0, 6.0, 9.0, 11.0] {
        let u = (frame - 1.0) / 10.0;
        let raw = [
            q_id[0] * (1.0 - u) + q_neg[0] * u,
            q_id[1] * (1.0 - u) + q_neg[1] * u,
            q_id[2] * (1.0 - u) + q_neg[2] * u,
            q_id[3] * (1.0 - u) + q_neg[3] * u,
        ];
        let norm = (raw[0] * raw[0] + raw[1] * raw[1] + raw[2] * raw[2] + raw[3] * raw[3]).sqrt();
        let want_tail = if norm < 1e-6 {
            [0.0, -1.0, 0.0]
        } else {
            quat_rot_xyzw(raw, [0.0, 1.0, 0.0])
        };
        let row = row_at(&rows, frame);
        let rig = find_object(&row["objects"], "Rig");
        let (head, tail) = bone_points(rig, "Root");
        vec3_near(
            PROP,
            &format!("componentwise start->antipodal head @{frame}"),
            head,
            [0.0, 0.0, 0.0],
            2e-2,
        );
        vec3_near(
            PROP,
            &format!("componentwise start->antipodal tail @{frame}"),
            tail,
            want_tail,
            2e-2,
        );
        let axis = [tail[0] - head[0], tail[1] - head[1], tail[2] - head[2]];
        let len = (axis[0] * axis[0] + axis[1] * axis[1] + axis[2] * axis[2]).sqrt();
        near(
            PROP,
            &format!("componentwise unit axis @{frame}"),
            len,
            1.0,
            2e-2,
        );
    }
}

#[test]
fn t08d_s02_keyed_light_energy_color_linear_and_step_cycles() {
    const PROP: &str = "P-BB-08D-S02-6";
    let Some(_w) = require_cycles(PROP) else {
        return;
    };
    let sb = Sandbox::new("t08-s02-6").expect("sandbox");
    let session = "s";
    let render_three = |prefix: &str| -> Vec<[f64; 3]> {
        let mut means = Vec::new();
        for frame in [1i64, 6, 11] {
            let rel = format!("{prefix}_f{frame}.exr");
            let (res, info) = render_cycles_exr(&sb, session, &rel, frame, 16, 16, 8, PROP);
            assert_eq!(res["file_format"].as_str(), Some("OPEN_EXR"), "{PROP}: file_format");
            assert_eq!(res["engine"].as_str(), Some("CYCLES"), "{PROP}: engine");
            assert_eq!(res["device"].as_str(), Some("CPU"), "{PROP}: device");
            assert_eq!(res["width"].as_u64(), Some(16), "{PROP}: width");
            assert_eq!(res["height"].as_u64(), Some(16), "{PROP}: height");
            let mean = exr_rgb_mean(&info);
            for (c, &v) in mean.iter().enumerate() {
                assert!(
                    v.is_finite() && v > 0.0,
                    "{PROP}: {prefix} frame {frame} channel {c} mean={v} not positive finite"
                );
            }
            means.push(mean);
        }
        means
    };

    let _ = run_blood(&sb, session, &light_cycles_script("Linear"), true, &[], PROP);
    let lin = render_three("lin");
    let want_lin = [[1.25, 5.0, 2.0], [0.75, 12.0, 3.0]];
    for (idx, want) in want_lin.iter().enumerate() {
        let got = lin[idx + 1];
        for ((&g, &b), &w) in got.iter().zip(lin[0].iter()).zip(want.iter()) {
            let ratio = g / b;
            let rel = (ratio - w).abs() / w;
            assert!(
                rel <= 0.06,
                "{PROP}: linear frame {} ratio {ratio:.4} vs expected {w:.4} (rel {rel:.4})",
                if idx == 0 { 6 } else { 11 }
            );
        }
    }

    let _ = run_blood(&sb, session, &light_cycles_script("Step"), true, &[], PROP);
    let stp = render_three("stp");
    for (&g, &b) in stp[1].iter().zip(stp[0].iter()) {
        let ratio = g / b;
        let rel = (ratio - 1.0).abs();
        assert!(
            rel <= 0.06,
            "{PROP}: step frame 6 ratio {ratio:.4} vs frame 1 expected 1.0 (rel {rel:.4})"
        );
    }
    let want_step_end = [0.75, 12.0, 3.0];
    for ((&g, &b), &w) in stp[2]
        .iter()
        .zip(stp[0].iter())
        .zip(want_step_end.iter())
    {
        let ratio = g / b;
        let rel = (ratio - w).abs() / w;
        assert!(
            rel <= 0.06,
            "{PROP}: step frame 11 ratio {ratio:.4} vs expected {w:.4} (rel {rel:.4})"
        );
    }
}

#[test]
fn t08d_s02_camera_target_aim_and_glide_analytic_midpoint() {
    const PROP: &str = "P-BB-08D-S02-7";
    let sb = Sandbox::new("t08-s02-7").expect("sandbox");
    let session = "s";

    let target_script = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let _ = s.box("Box", 1.0, 1.0, 1.0)?
    s.shot(baku.Shot { frame: 1u32, name: "Wide", camera: baku.camera(50.0).at(0.0, -5.0, 1.0).look_at(0.0, 0.0, 1.0) })?
    s.camera_key_loc(1u32, 0.0, -5.0, 1.0)?
    s.camera_key_loc(11u32, 0.0, -5.0, 1.0)?
    s.camera_key_target(1u32, 0.0, 0.0, 1.0)?
    s.camera_key_target(11u32, 5.0, 0.0, 1.0)?
    s.camera_interp(baku.Interp.Linear)?
    s.frame_range(1i32, 11i32)?
}
"#;
    let _ = run_blood(&sb, session, target_script, true, &[], PROP);
    let rows = rpc_ok(
        &sb,
        session,
        "scene.object_inspect",
        json!({"objects": ["Camera"], "frames": [1, 6, 11]}),
        PROP,
    );
    for frame in [1.0, 6.0, 11.0] {
        let row = row_at(&rows, frame);
        let cam = find_object(&row["objects"], "Camera");
        let loc = json_vec3(&cam["location"]);
        vec3_near(
            PROP,
            &format!("target camera location @{frame}"),
            loc,
            [0.0, -5.0, 1.0],
            2e-3,
        );
    }
    let cam1 = find_object(&row_at(&rows, 1.0)["objects"], "Camera");
    let cam6 = find_object(&row_at(&rows, 6.0)["objects"], "Camera");
    let cam11 = find_object(&row_at(&rows, 11.0)["objects"], "Camera");
    let fwd1 = forward_of(cam1);
    let fwd6 = forward_of(cam6);
    let fwd11 = forward_of(cam11);
    vec3_near(PROP, "aim frame 1 forward", fwd1, [0.0, 1.0, 0.0], 5e-3);
    let want_fwd11 = normalize3([5.0, 5.0, 0.0]);
    vec3_near(PROP, "aim frame 11 forward", fwd11, want_fwd11, 5e-3);
    let want_fwd6 = [FRAC_PI_8.sin(), FRAC_PI_8.cos(), 0.0];
    vec3_near(PROP, "baked aim midpoint forward", fwd6, want_fwd6, 8e-3);
    let live_mid_dir = normalize3([2.5, 5.0, 0.0]);
    assert!(
        dist3(fwd6, live_mid_dir) > 0.05,
        "{PROP}: frame 6 forward {fwd6:?} matches live target dir {live_mid_dir:?} (expected baked Euler midpoint)"
    );

    let glide_script = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let _ = s.box("Box", 1.5, 1.5, 1.5)?
    s.frame_range(1i32, 5i32)?
    s.shot(baku.Shot { frame: 1u32, name: "Start", camera: baku.camera(50.0).at(-2.0, -6.0, 1.0).look_at(0.0, 0.0, 0.0) })?
    s.shot(baku.Shot { frame: 5u32, name: "Drift", camera: baku.camera(80.0).at(2.0, -6.0, 1.0).look_at(0.0, 0.0, 0.0).glide() })?
}
"#;
    let _ = run_blood(&sb, session, glide_script, true, &[], PROP);
    let overview = rpc_ok(&sb, session, "scene.inspect", json!({}), PROP);
    let shots = overview["shots"].as_array().expect("shots array");
    assert_eq!(shots.len(), 2, "{PROP}: expected 2 shots, got {shots:?}");
    let start_shot = shots
        .iter()
        .find(|s| s["name"].as_str() == Some("Start"))
        .expect("Start shot");
    let drift_shot = shots
        .iter()
        .find(|s| s["name"].as_str() == Some("Drift"))
        .expect("Drift shot");
    assert_eq!(
        start_shot["camera"].as_str(),
        drift_shot["camera"].as_str(),
        "{PROP}: glide shot must reuse previous camera"
    );
    let cameras = overview["cameras"].as_array().expect("cameras array");
    assert_eq!(
        cameras.len(),
        1,
        "{PROP}: glide must not allocate a new camera (cameras={cameras:?})"
    );
    let cam_name = cameras[0]["name"].as_str().expect("camera name").to_string();
    assert_eq!(
        start_shot["camera"].as_str(),
        Some(cam_name.as_str()),
        "{PROP}: shot camera binding"
    );
    let detail = rpc_ok(
        &sb,
        session,
        "scene.object_inspect",
        json!({"name": cam_name, "frame": 3}),
        PROP,
    );
    let lens = json_num(&detail["data"]["lens"]);
    assert!(
        (lens - 65.0).abs() <= 0.1,
        "{PROP}: glide midpoint lens {lens} expected 65.0"
    );

    let rows = rpc_ok(
        &sb,
        session,
        "scene.object_inspect",
        json!({"objects": [cam_name.as_str()], "frames": [1, 3, 5]}),
        PROP,
    );
    let cam1 = find_object(&row_at(&rows, 1.0)["objects"], &cam_name);
    let cam3 = find_object(&row_at(&rows, 3.0)["objects"], &cam_name);
    let cam5 = find_object(&row_at(&rows, 5.0)["objects"], &cam_name);
    vec3_near(
        PROP,
        "glide start location",
        json_vec3(&cam1["location"]),
        [-2.0, -6.0, 1.0],
        5e-3,
    );
    vec3_near(
        PROP,
        "glide midpoint location",
        json_vec3(&cam3["location"]),
        [0.0, -6.0, 1.0],
        5e-3,
    );
    vec3_near(
        PROP,
        "glide end location",
        json_vec3(&cam5["location"]),
        [2.0, -6.0, 1.0],
        5e-3,
    );
    let f0 = normalize3([2.0, 6.0, -1.0]);
    let f1 = normalize3([-2.0, 6.0, -1.0]);
    let fwd1 = forward_of(cam1);
    let fwd3 = forward_of(cam3);
    let fwd5 = forward_of(cam5);
    vec3_near(PROP, "glide start aim", fwd1, f0, 5e-3);
    vec3_near(PROP, "glide end aim", fwd5, f1, 5e-3);
    let cos_pitch = (f0[0] * f0[0] + f0[1] * f0[1]).sqrt();
    let want_mid = [0.0, cos_pitch, f0[2]];
    vec3_near(PROP, "glide midpoint aim", fwd3, want_mid, 1.2e-2);
}
