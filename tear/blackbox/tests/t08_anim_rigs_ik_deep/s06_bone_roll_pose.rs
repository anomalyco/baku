//! Wave 2 deep black-box tests for bone roll, local pose-space deltas,
//! nested FK pose matrices, armature replacement, and key_bones validation.

use crate::common::{
    arg_f, arg_i, arg_s, blood_stdout, dmat4_near, dist3, find_bone, find_object, frame_row,
    json_mat4_row_major, json_vec3, near, reset_scene, rpc_ok, run_blood, run_blood_err,
    vec3_near, write_rig_seed_glb,
};
use ba_tear_bb::{Sandbox, bb_property};
use glam::{DMat4, DQuat, DVec3, EulerRot};
use serde_json::json;
use tear_pbt::prelude::*;

const SCRIPT_ROLL: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku, baku.BakuExt } fails { baku.BaError } {
    let seed = baku.arg_str("seed", "rig_seed.glb")
    let roll = baku.arg_f32("roll", 0.0)
    let ang = baku.arg_f32("ang", 0.0)
    let twist = baku.arg_f32("twist", 0.0)
    let _ = s.import_glb(seed)?
    let rig = s.object("Rig")?
    let _ = s.armature_put(rig, [
        baku.BoneDef { name: "B", parent: baku.BONE_ROOT, head: [0.0, 0.0, 0.0], tail: [0.0, 1.0, 0.0], roll: roll }
    ])?
    let a = ang * 0.5
    let t = twist * 0.5
    let _ = rig.key_bones("", baku.BONE_LAYER_REPLACE, [1.0, 2.0, 3.0], ["B"], [
        0.0, 0.0, 0.0, 1.0,
        std.f32.sin(a), 0.0, 0.0, std.f32.cos(a),
        0.0, std.f32.sin(t), 0.0, std.f32.cos(t)
    ], [])?
}
"#;

const SCRIPT_POSE_DELTA: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku, baku.BakuExt } fails { baku.BaError } {
    let seed = baku.arg_str("seed", "rig_seed.glb")
    let roll = baku.arg_f32("roll", 0.0)
    let ang = baku.arg_f32("ang", 0.0)
    let lx = baku.arg_f32("lx", 0.0)
    let ly = baku.arg_f32("ly", 0.0)
    let lz = baku.arg_f32("lz", 0.0)
    let _ = s.import_glb(seed)?
    let rig = s.object("Rig")?
    let _ = s.armature_put(rig, [
        baku.BoneDef { name: "Root", parent: baku.BONE_ROOT, head: [0.0, 0.0, 0.0], tail: [0.0, 1.0, 0.0], roll: roll },
        baku.BoneDef { name: "Mid", parent: 0, head: [0.0, 1.0, 0.0], tail: [0.0, 2.0, 0.0], roll: roll }
    ])?
    let h = ang * 0.5
    let _ = rig.key_bones("", baku.BONE_LAYER_REPLACE, [1.0, 5.0, 9.0], ["Root"], [
        0.0, 0.0, 0.0, 1.0,
        std.f32.sin(h), 0.0, 0.0, std.f32.cos(h),
        0.0, 0.0, 0.0, 1.0
    ], [
        0.0, 0.0, 0.0,
        lx, ly, lz,
        0.0, 0.0, 0.0
    ])?
}
"#;

const SCRIPT_CHAIN: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku, baku.BakuExt } fails { baku.BaError } {
    let seed = baku.arg_str("seed", "rig_seed.glb")
    let r0 = baku.arg_f32("r0", 0.0)
    let r1 = baku.arg_f32("r1", 0.0)
    let r2 = baku.arg_f32("r2", 0.0)
    let rqx = baku.arg_f32("rqx", 0.0)
    let rqy = baku.arg_f32("rqy", 0.0)
    let rqz = baku.arg_f32("rqz", 0.0)
    let rqw = baku.arg_f32("rqw", 1.0)
    let mqx = baku.arg_f32("mqx", 0.0)
    let mqy = baku.arg_f32("mqy", 0.0)
    let mqz = baku.arg_f32("mqz", 0.0)
    let mqw = baku.arg_f32("mqw", 1.0)
    let rlx = baku.arg_f32("rlx", 0.0)
    let rly = baku.arg_f32("rly", 0.0)
    let rlz = baku.arg_f32("rlz", 0.0)
    let mlx = baku.arg_f32("mlx", 0.0)
    let mly = baku.arg_f32("mly", 0.0)
    let mlz = baku.arg_f32("mlz", 0.0)
    let _ = s.import_glb(seed)?
    let rig = s.object("Rig")?
    let _ = s.armature_put(rig, [
        baku.BoneDef { name: "Root", parent: baku.BONE_ROOT, head: [0.0, 0.0, 0.0], tail: [0.0, 1.0, 0.0], roll: r0 },
        baku.BoneDef { name: "Mid", parent: 0, head: [0.0, 1.0, 0.0], tail: [0.0, 2.0, 0.0], roll: r1 },
        baku.BoneDef { name: "Tip", parent: 1, head: [0.0, 2.0, 0.0], tail: [0.6, 2.8, 0.0], roll: r2 }
    ])?
    let _ = rig.key_bones("", baku.BONE_LAYER_REPLACE, [1.0, 2.0], ["Root", "Mid", "Tip"], [
        0.0, 0.0, 0.0, 1.0,
        0.0, 0.0, 0.0, 1.0,
        0.0, 0.0, 0.0, 1.0,
        rqx, rqy, rqz, rqw,
        mqx, mqy, mqz, mqw,
        0.0, 0.0, 0.0, 1.0
    ], [
        0.0, 0.0, 0.0,
        0.0, 0.0, 0.0,
        0.0, 0.0, 0.0,
        rlx, rly, rlz,
        mlx, mly, mlz,
        0.0, 0.0, 0.0
    ])?
}
"#;

const SCRIPT_REPLACE: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku, baku.BakuExt } fails { baku.BaError } {
    let seed = baku.arg_str("seed", "rig_seed.glb")
    let save = baku.arg_str("save", "rig.blend")
    let phase = baku.arg_i32("phase", 0i32)
    let pi = 3.141592653589793
    if phase == 0i32 {
        let _ = s.import_glb(seed)?
        let rig = s.object("Rig")?
        let r = pi / 6.0
        let _ = s.armature_put(rig, [
            baku.BoneDef { name: "Root", parent: baku.BONE_ROOT, head: [0.0, 0.0, 0.0], tail: [0.0, 1.0, 0.0], roll: r },
            baku.BoneDef { name: "Mid", parent: 0, head: [0.0, 1.0, 0.0], tail: [0.0, 2.0, 0.0], roll: r }
        ])?
        let h = pi * 0.25
        let _ = rig.key_bones("", baku.BONE_LAYER_REPLACE, [1.0, 2.0], ["Root"], [
            0.0, 0.0, 0.0, 1.0,
            std.f32.sin(h), 0.0, 0.0, std.f32.cos(h)
        ], [])?
    }
    if phase == 1i32 {
        let rig = s.object("Rig")?
        let r = pi / 2.0
        let _ = s.armature_put(rig, [
            baku.BoneDef { name: "Root", parent: baku.BONE_ROOT, head: [0.0, 0.0, 0.0], tail: [0.0, 1.0, 0.0], roll: r },
            baku.BoneDef { name: "Mid", parent: 0, head: [0.0, 1.0, 0.0], tail: [0.0, 2.0, 0.0], roll: r }
        ])?
        let _ = s.save_blend_current(save)?
    }
}
"#;

const SCRIPT_VALIDATE: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku, baku.BakuExt } fails { baku.BaError } {
    let seed = baku.arg_str("seed", "rig_seed.glb")
    let op = baku.arg_i32("op", 0i32)
    if op == 0i32 {
        let _ = s.import_glb(seed)?
    }
    let rig = s.object("Rig")?
    if op == 0i32 {
        let _ = s.armature_put(rig, [
            baku.BoneDef { name: "B", parent: baku.BONE_ROOT, head: [0.0, 0.0, 0.0], tail: [0.0, 1.0, 0.0], roll: 0.7 }
        ])?
        let h = 1.5707963267948966 * 0.5
        let _ = rig.key_bones("", baku.BONE_LAYER_REPLACE, [1.0, 3.0], ["B"],
            [0.0, 0.0, 0.0, 1.0, std.f32.sin(h), 0.0, 0.0, std.f32.cos(h)], [])?
    }
    if op == 1i32 {
        let _ = rig.key_bones("", baku.BONE_LAYER_REPLACE, [2.0], ["B"], [0.0, 0.0, 0.0, 2.0], [])?
    }
    if op == 2i32 {
        let _ = rig.key_bones("", baku.BONE_LAYER_REPLACE, [4.0], ["B"], [0.0, 0.0, 0.0, 0.0], [])?
    }
    if op == 3i32 {
        let _ = rig.key_bones("", baku.BONE_LAYER_REPLACE, [5.0, 1.0], ["B"],
            [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0], [])?
    }
    if op == 4i32 {
        let _ = rig.key_bones("", baku.BONE_LAYER_REPLACE, [1.0, 1.0], ["B"],
            [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0], [])?
    }
    if op == 5i32 {
        let _ = rig.key_bones("", baku.BONE_LAYER_REPLACE, [5.0], ["B", "B"],
            [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0], [])?
    }
    if op == 6i32 {
        let _ = rig.key_bones("", baku.BONE_LAYER_REPLACE, [5.0], ["Nope"], [0.0, 0.0, 0.0, 1.0], [])?
    }
    if op == 7i32 {
        let _ = rig.key_bones("", 2u32, [5.0], ["B"], [0.0, 0.0, 0.0, 1.0], [])?
    }
    if op == 8i32 {
        let _ = rig.key_bones("", baku.BONE_LAYER_REPLACE, [5.0], ["B"], [0.0, 0.0, 0.0, 1.0], [0.0, 0.0])?
    }
    if op == 9i32 {
        let _ = rig.key_bones("", baku.BONE_LAYER_REPLACE, [3.0], ["B"], [0.0, 0.0, 0.0, 1.0], [])?
    }
}
"#;

const SCRIPT_OBJ_BONE: &str = r#"use baku;
priv fn say(line: str) needs { std.sys.Stdio } {
    std.sys.Stdio.write_out(std.bytes.of_str("${line}\n")) ?? ()
}
pub fn run(s: baku.Scene) needs { baku.Baku, baku.BakuExt, std.sys.Stdio } fails { baku.BaError } {
    let seed = baku.arg_str("seed", "rig_seed.glb")
    let roll = baku.arg_f32("roll", 0.0)
    let ang = baku.arg_f32("ang", 0.0)
    let _ = s.import_glb(seed)?
    let rig = s.object("Rig")?
    let _ = s.armature_put(rig, [
        baku.BoneDef { name: "B", parent: baku.BONE_ROOT, head: [0.0, 0.0, 0.0], tail: [0.0, 1.0, 0.0], roll: roll }
    ])?
    let h = ang * 0.5
    let _ = rig.key_bones("", baku.BONE_LAYER_REPLACE, [1.0, 2.0], ["B"],
        [0.0, 0.0, 0.0, 1.0, std.f32.sin(h), 0.0, 0.0, std.f32.cos(h)], [])?
    let m1 = rig.bone("B", 1.0)?
    say("m1 ${m1[0]} ${m1[1]} ${m1[2]} ${m1[3]} ${m1[4]} ${m1[5]} ${m1[6]} ${m1[7]} ${m1[8]} ${m1[9]} ${m1[10]} ${m1[11]}")
    let m2 = rig.bone("B", 2.0)?
    say("m2 ${m2[0]} ${m2[1]} ${m2[2]} ${m2[3]} ${m2[4]} ${m2[5]} ${m2[6]} ${m2[7]} ${m2[8]} ${m2[9]} ${m2[10]} ${m2[11]}")
}
"#;

fn rest_y(head: [f64; 3], roll: f64) -> DMat4 {
    DMat4::from_translation(DVec3::from_array(head)) * DMat4::from_rotation_y(roll)
}

fn assert_orthonormal_right_handed(prop: &str, what: &str, m: &DMat4, tol: f64) {
    let x = m.x_axis.truncate();
    let y = m.y_axis.truncate();
    let z = m.z_axis.truncate();
    near(prop, &format!("{what}: |X|^2"), x.length_squared(), 1.0, 2.0 * tol);
    near(prop, &format!("{what}: |Y|^2"), y.length_squared(), 1.0, 2.0 * tol);
    near(prop, &format!("{what}: |Z|^2"), z.length_squared(), 1.0, 2.0 * tol);
    near(prop, &format!("{what}: X.Y"), x.dot(y), 0.0, tol);
    near(prop, &format!("{what}: X.Z"), x.dot(z), 0.0, tol);
    near(prop, &format!("{what}: Y.Z"), y.dot(z), 0.0, tol);
    near(prop, &format!("{what}: det"), m.determinant(), 1.0, tol);
}

fn assert_bone_world(
    prop: &str,
    what: &str,
    rig_row: &serde_json::Value,
    bone_name: &str,
    expected: &DMat4,
    local_tail: [f64; 3],
    tol: f64,
) {
    let b = find_bone(rig_row, bone_name);
    let got = json_mat4_row_major(prop, what, &b["matrix_world"]);
    dmat4_near(prop, what, &got, expected, tol);
    let head = got.transform_point3(DVec3::ZERO);
    let tail = got.transform_point3(DVec3::from_array(local_tail));
    vec3_near(
        prop,
        &format!("{what}.head"),
        json_vec3(&b["head"]),
        [head.x, head.y, head.z],
        tol,
    );
    vec3_near(
        prop,
        &format!("{what}.tail"),
        json_vec3(&b["tail"]),
        [tail.x, tail.y, tail.z],
        tol,
    );
}

fn parse_obj_bone_line(prop: &str, stdout: &str, tag: &str) -> [f64; 12] {
    let line = stdout
        .lines()
        .find(|line| line.starts_with(tag))
        .unwrap_or_else(|| panic!("{prop}: missing stdout line '{tag}' in: {stdout:?}"));
    let vals: Vec<f64> = line[tag.len()..]
        .split_whitespace()
        .map(|part| {
            part.parse::<f64>()
                .unwrap_or_else(|e| panic!("{prop}: bad number {part:?} in {line:?}: {e}"))
        })
        .collect();
    assert_eq!(vals.len(), 12, "{prop}: line '{tag}' expected 12 values: {line:?}");
    [
        vals[0], vals[1], vals[2], vals[3], vals[4], vals[5], vals[6], vals[7], vals[8],
        vals[9], vals[10], vals[11],
    ]
}

fn mat4_from_obj_bone(m: &[f64; 12]) -> DMat4 {
    let cols = [
        [m[0], m[4], m[8], 0.0],
        [m[1], m[5], m[9], 0.0],
        [m[2], m[6], m[10], 0.0],
        [m[3], m[7], m[11], 1.0],
    ];
    DMat4::from_cols_array_2d(&cols)
}

#[test]
fn t08d_s06_bone_roll_local_axis_oracle_pbt() {
    const PROP: &str = "P-BB-08D-S06-1";
    let sb = Sandbox::new("t08-s06-1").expect("sandbox");
    let session = "s";
    let seed = write_rig_seed_glb(&sb, "rig_seed.glb")
        .to_string_lossy()
        .into_owned();
    bb_property(
        PROP,
        8,
        gens::tuple((
            gens::f32_range(-3.1..=3.1),
            gens::f32_range(-3.1..=3.1),
            gens::f32_range(-3.1..=3.1),
        )),
        |_cx, (roll, ang, twist)| {
            let roll = f64::from(roll);
            let ang = f64::from(ang);
            let twist = f64::from(twist);
            let args = [
                arg_s("seed", &seed),
                arg_f("roll", roll),
                arg_f("ang", ang),
                arg_f("twist", twist),
            ];
            let _ = run_blood(&sb, session, SCRIPT_ROLL, true, &args, PROP);
            let result = rpc_ok(
                &sb,
                session,
                "scene.object_inspect",
                json!({"objects": ["Rig"], "frames": [1, 2, 3], "bones": true}),
                PROP,
            );

            let rest = rest_y([0.0, 0.0, 0.0], roll);
            let rig1 = find_object(&frame_row(&result, 1)["objects"], "Rig");
            let b1 = find_bone(rig1, "B");
            let m1 = json_mat4_row_major(PROP, "frame1 rest", &b1["matrix_world"]);
            dmat4_near(PROP, "frame1 rest matrix", &m1, &rest, 5e-4);
            assert_orthonormal_right_handed(PROP, "frame1 rest", &m1, 5e-4);
            vec3_near(
                PROP,
                "frame1 rest X column",
                [m1.x_axis.x, m1.x_axis.y, m1.x_axis.z],
                [roll.cos(), 0.0, -roll.sin()],
                5e-4,
            );
            vec3_near(
                PROP,
                "frame1 rest Y column",
                [m1.y_axis.x, m1.y_axis.y, m1.y_axis.z],
                [0.0, 1.0, 0.0],
                5e-4,
            );
            vec3_near(
                PROP,
                "frame1 rest Z column",
                [m1.z_axis.x, m1.z_axis.y, m1.z_axis.z],
                [roll.sin(), 0.0, roll.cos()],
                5e-4,
            );
            vec3_near(
                PROP,
                "frame1 head",
                json_vec3(&b1["head"]),
                [0.0, 0.0, 0.0],
                5e-4,
            );
            vec3_near(
                PROP,
                "frame1 tail",
                json_vec3(&b1["tail"]),
                [0.0, 1.0, 0.0],
                5e-4,
            );

            let expected_x = rest * DMat4::from_rotation_x(ang);
            let rig2 = find_object(&frame_row(&result, 2)["objects"], "Rig");
            assert_bone_world(
                PROP,
                "frame2 local X pose",
                rig2,
                "B",
                &expected_x,
                [0.0, 1.0, 0.0],
                2e-3,
            );
            let b2 = find_bone(rig2, "B");
            let tail2 = json_vec3(&b2["tail"]);
            vec3_near(
                PROP,
                "frame2 rolled local X tail",
                tail2,
                [
                    ang.sin() * roll.sin(),
                    ang.cos(),
                    ang.sin() * roll.cos(),
                ],
                2e-3,
            );
            near(
                PROP,
                "frame2 bone length",
                dist3(json_vec3(&b2["head"]), tail2),
                1.0,
                3e-4,
            );

            let expected_twist = rest * DMat4::from_rotation_y(twist);
            let rig3 = find_object(&frame_row(&result, 3)["objects"], "Rig");
            assert_bone_world(
                PROP,
                "frame3 local Y twist",
                rig3,
                "B",
                &expected_twist,
                [0.0, 1.0, 0.0],
                2e-3,
            );
            let b3 = find_bone(rig3, "B");
            vec3_near(
                PROP,
                "frame3 twist leaves tail along Y",
                json_vec3(&b3["tail"]),
                [0.0, 1.0, 0.0],
                2e-3,
            );
            vec3_near(
                PROP,
                "frame3 twist leaves Y column",
                [expected_twist.y_axis.x, expected_twist.y_axis.y, expected_twist.y_axis.z],
                [0.0, 1.0, 0.0],
                2e-3,
            );
            near(
                PROP,
                "frame3 bone length",
                dist3(json_vec3(&b3["head"]), json_vec3(&b3["tail"])),
                1.0,
                3e-4,
            );
        },
    )
    .check();
}

#[test]
fn t08d_s06_pose_delta_identity_reset_local_location_pbt() {
    const PROP: &str = "P-BB-08D-S06-2";
    let sb = Sandbox::new("t08-s06-2").expect("sandbox");
    let session = "s";
    let seed = write_rig_seed_glb(&sb, "rig_seed.glb")
        .to_string_lossy()
        .into_owned();
    bb_property(
        PROP,
        7,
        gens::tuple((
            gens::f32_range(-3.1..=3.1),
            gens::f32_range(-3.1..=3.1),
            gens::f32_range(-1.0..=1.0),
            gens::f32_range(-1.0..=1.0),
            gens::f32_range(-1.0..=1.0),
        )),
        |_cx, (roll, ang, lx, ly, lz)| {
            let roll = f64::from(roll);
            let ang = f64::from(ang);
            let lx = f64::from(lx);
            let ly = f64::from(ly);
            let lz = f64::from(lz);
            let args = [
                arg_s("seed", &seed),
                arg_f("roll", roll),
                arg_f("ang", ang),
                arg_f("lx", lx),
                arg_f("ly", ly),
                arg_f("lz", lz),
            ];
            let _ = run_blood(&sb, session, SCRIPT_POSE_DELTA, true, &args, PROP);
            let result = rpc_ok(
                &sb,
                session,
                "scene.object_inspect",
                json!({"objects": ["Rig"], "frames": [1, 5, 9], "bones": true}),
                PROP,
            );

            let rest_root = rest_y([0.0, 0.0, 0.0], roll);
            let rest_mid = rest_y([0.0, 1.0, 0.0], roll);

            for frame in [1, 9] {
                let rig_row = find_object(&frame_row(&result, frame)["objects"], "Rig");
                assert_bone_world(
                    PROP,
                    &format!("frame{frame} Root rest"),
                    rig_row,
                    "Root",
                    &rest_root,
                    [0.0, 1.0, 0.0],
                    5e-4,
                );
                assert_bone_world(
                    PROP,
                    &format!("frame{frame} Mid rest"),
                    rig_row,
                    "Mid",
                    &rest_mid,
                    [0.0, 1.0, 0.0],
                    5e-4,
                );
            }

            let loc = DVec3::new(lx, ly, lz);
            let w_root = rest_root
                * DMat4::from_translation(loc)
                * DMat4::from_rotation_x(ang);
            let w_mid = w_root * (rest_root.inverse() * rest_mid);
            let rig5 = find_object(&frame_row(&result, 5)["objects"], "Rig");
            assert_bone_world(
                PROP,
                "frame5 Root posed",
                rig5,
                "Root",
                &w_root,
                [0.0, 1.0, 0.0],
                3e-3,
            );
            assert_bone_world(
                PROP,
                "frame5 Mid inherited",
                rig5,
                "Mid",
                &w_mid,
                [0.0, 1.0, 0.0],
                3e-3,
            );
            let root5 = find_bone(rig5, "Root");
            let mid5 = find_bone(rig5, "Mid");
            let root_head5 = json_vec3(&root5["head"]);
            let expected_head = rest_root.transform_vector3(loc);
            vec3_near(
                PROP,
                "frame5 Root head local-location offset",
                root_head5,
                [expected_head.x, expected_head.y, expected_head.z],
                3e-3,
            );
            vec3_near(
                PROP,
                "frame5 Mid head follows Root tail",
                json_vec3(&mid5["head"]),
                json_vec3(&root5["tail"]),
                3e-3,
            );
            for frame in [1, 5, 9] {
                let rig_row = find_object(&frame_row(&result, frame)["objects"], "Rig");
                for bone in ["Root", "Mid"] {
                    let b = find_bone(rig_row, bone);
                    near(
                        PROP,
                        &format!("frame{frame} {bone} length"),
                        dist3(json_vec3(&b["head"]), json_vec3(&b["tail"])),
                        1.0,
                        3e-4,
                    );
                }
            }
        },
    )
    .check();
}

#[test]
fn t08d_s06_nested_chain_pose_matrix_oracle_pbt() {
    const PROP: &str = "P-BB-08D-S06-3";
    let sb = Sandbox::new("t08-s06-3").expect("sandbox");
    let session = "s";
    let seed = write_rig_seed_glb(&sb, "rig_seed.glb")
        .to_string_lossy()
        .into_owned();
    bb_property(
        PROP,
        6,
        gens::tuple((
            gens::tuple((
                gens::f32_range(-3.1..=3.1),
                gens::f32_range(-3.1..=3.1),
                gens::f32_range(-3.1..=3.1),
            )),
            gens::tuple((
                gens::f32_range(-3.1..=3.1),
                gens::f32_range(-3.1..=3.1),
                gens::f32_range(-3.1..=3.1),
            )),
            gens::tuple((
                gens::f32_range(-3.1..=3.1),
                gens::f32_range(-3.1..=3.1),
                gens::f32_range(-3.1..=3.1),
            )),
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
        )),
        |_cx, (rolls, root_angles, mid_angles, root_loc, mid_loc)| {
            let r0 = f64::from(rolls.0);
            let r1 = f64::from(rolls.1);
            let r2 = f64::from(rolls.2);
            let q_root = DQuat::from_euler(
                EulerRot::XYZ,
                f64::from(root_angles.0),
                f64::from(root_angles.1),
                f64::from(root_angles.2),
            )
            .normalize();
            let q_mid = DQuat::from_euler(
                EulerRot::XYZ,
                f64::from(mid_angles.0),
                f64::from(mid_angles.1),
                f64::from(mid_angles.2),
            )
            .normalize();
            let root_loc = DVec3::new(
                f64::from(root_loc.0),
                f64::from(root_loc.1),
                f64::from(root_loc.2),
            );
            let mid_loc = DVec3::new(
                f64::from(mid_loc.0),
                f64::from(mid_loc.1),
                f64::from(mid_loc.2),
            );
            let args = [
                arg_s("seed", &seed),
                arg_f("r0", r0),
                arg_f("r1", r1),
                arg_f("r2", r2),
                arg_f("rqx", q_root.x),
                arg_f("rqy", q_root.y),
                arg_f("rqz", q_root.z),
                arg_f("rqw", q_root.w),
                arg_f("mqx", q_mid.x),
                arg_f("mqy", q_mid.y),
                arg_f("mqz", q_mid.z),
                arg_f("mqw", q_mid.w),
                arg_f("rlx", root_loc.x),
                arg_f("rly", root_loc.y),
                arg_f("rlz", root_loc.z),
                arg_f("mlx", mid_loc.x),
                arg_f("mly", mid_loc.y),
                arg_f("mlz", mid_loc.z),
            ];
            let _ = run_blood(&sb, session, SCRIPT_CHAIN, true, &args, PROP);
            let result = rpc_ok(
                &sb,
                session,
                "scene.object_inspect",
                json!({"objects": ["Rig"], "frames": [1, 2], "bones": true}),
                PROP,
            );

            let rig1 = find_object(&frame_row(&result, 1)["objects"], "Rig");
            let mut rest = [DMat4::IDENTITY; 3];
            for (idx, bone) in ["Root", "Mid", "Tip"].into_iter().enumerate() {
                let b = find_bone(rig1, bone);
                let m = json_mat4_row_major(PROP, &format!("frame1 {bone}"), &b["matrix_world"]);
                assert_orthonormal_right_handed(PROP, &format!("frame1 {bone}"), &m, 5e-4);
                let head = json_vec3(&b["head"]);
                let tail = json_vec3(&b["tail"]);
                let dir = (DVec3::new(
                    tail[0] - head[0],
                    tail[1] - head[1],
                    tail[2] - head[2],
                ))
                .normalize();
                vec3_near(
                    PROP,
                    &format!("frame1 {bone} Y column"),
                    [m.y_axis.x, m.y_axis.y, m.y_axis.z],
                    [dir.x, dir.y, dir.z],
                    5e-4,
                );
                vec3_near(
                    PROP,
                    &format!("frame1 {bone} head translation"),
                    [m.w_axis.x, m.w_axis.y, m.w_axis.z],
                    head,
                    5e-4,
                );
                near(
                    PROP,
                    &format!("frame1 {bone} length"),
                    dist3(head, tail),
                    1.0,
                    2e-4,
                );
                rest[idx] = m;
            }

            let l_root = DMat4::from_translation(root_loc) * DMat4::from_quat(q_root);
            let l_mid = DMat4::from_translation(mid_loc) * DMat4::from_quat(q_mid);
            let w_root = rest[0] * l_root;
            let w_mid = w_root * (rest[0].inverse() * rest[1]) * l_mid;
            let w_tip = w_mid * (rest[1].inverse() * rest[2]);
            let rig2 = find_object(&frame_row(&result, 2)["objects"], "Rig");
            for (bone, expected) in [("Root", &w_root), ("Mid", &w_mid), ("Tip", &w_tip)] {
                assert_bone_world(
                    PROP,
                    &format!("frame2 {bone} FK"),
                    rig2,
                    bone,
                    expected,
                    [0.0, 1.0, 0.0],
                    5e-3,
                );
                let b = find_bone(rig2, bone);
                near(
                    PROP,
                    &format!("frame2 {bone} length"),
                    dist3(json_vec3(&b["head"]), json_vec3(&b["tail"])),
                    1.0,
                    2e-4,
                );
            }
        },
    )
    .check();
}

#[test]
fn t08d_s06_armature_replace_preserves_roll_keys_reopen() {
    const PROP: &str = "P-BB-08D-S06-4";
    let sb = Sandbox::new("t08-s06-4").expect("sandbox");
    let session = "s";
    let seed = write_rig_seed_glb(&sb, "rig_seed.glb")
        .to_string_lossy()
        .into_owned();
    let blend = sb.path("rig.blend");
    let blend_str = blend.to_string_lossy().into_owned();

    let args0 = [
        arg_s("seed", &seed),
        arg_s("save", &blend_str),
        arg_i("phase", 0),
    ];
    let _ = run_blood(&sb, session, SCRIPT_REPLACE, true, &args0, PROP);
    let before = rpc_ok(
        &sb,
        session,
        "scene.object_inspect",
        json!({"objects": ["Rig"], "frames": [1, 2], "bones": true}),
        PROP,
    );

    let roll_a = std::f64::consts::PI / 6.0;
    let rest_a = rest_y([0.0, 0.0, 0.0], roll_a);
    let mid_a = rest_y([0.0, 1.0, 0.0], roll_a);
    let rig1 = find_object(&frame_row(&before, 1)["objects"], "Rig");
    assert_bone_world(
        PROP,
        "before frame1 Root roll pi/6",
        rig1,
        "Root",
        &rest_a,
        [0.0, 1.0, 0.0],
        5e-4,
    );
    assert_bone_world(
        PROP,
        "before frame1 Mid roll pi/6",
        rig1,
        "Mid",
        &mid_a,
        [0.0, 1.0, 0.0],
        5e-4,
    );
    let b1 = find_bone(rig1, "Root");
    let m1 = json_mat4_row_major(PROP, "before rest", &b1["matrix_world"]);
    vec3_near(
        PROP,
        "before rest X column",
        [m1.x_axis.x, m1.x_axis.y, m1.x_axis.z],
        [roll_a.cos(), 0.0, -roll_a.sin()],
        5e-4,
    );
    vec3_near(
        PROP,
        "before rest Z column",
        [m1.z_axis.x, m1.z_axis.y, m1.z_axis.z],
        [roll_a.sin(), 0.0, roll_a.cos()],
        5e-4,
    );

    let w_root_a = rest_a * DMat4::from_rotation_x(std::f64::consts::FRAC_PI_2);
    let w_mid_a = w_root_a * (rest_a.inverse() * mid_a);
    let rig2 = find_object(&frame_row(&before, 2)["objects"], "Rig");
    assert_bone_world(
        PROP,
        "before frame2 keyed Root",
        rig2,
        "Root",
        &w_root_a,
        [0.0, 1.0, 0.0],
        2e-3,
    );
    assert_bone_world(
        PROP,
        "before frame2 inherited Mid",
        rig2,
        "Mid",
        &w_mid_a,
        [0.0, 1.0, 0.0],
        2e-3,
    );
    vec3_near(
        PROP,
        "before frame2 Root tail exact roll oracle",
        json_vec3(&find_bone(rig2, "Root")["tail"]),
        [0.5, 0.0, 3.0_f64.sqrt() * 0.5],
        2e-3,
    );

    let args1 = [
        arg_s("seed", &seed),
        arg_s("save", &blend_str),
        arg_i("phase", 1),
    ];
    let _ = run_blood(&sb, session, SCRIPT_REPLACE, false, &args1, PROP);
    let after = rpc_ok(
        &sb,
        session,
        "scene.object_inspect",
        json!({"objects": ["Rig"], "frames": [1, 2], "bones": true}),
        PROP,
    );

    let roll_b = std::f64::consts::FRAC_PI_2;
    let rest_b = rest_y([0.0, 0.0, 0.0], roll_b);
    let mid_b = rest_y([0.0, 1.0, 0.0], roll_b);
    let rig1b = find_object(&frame_row(&after, 1)["objects"], "Rig");
    assert_bone_world(
        PROP,
        "after frame1 Root roll pi/2",
        rig1b,
        "Root",
        &rest_b,
        [0.0, 1.0, 0.0],
        5e-4,
    );
    assert_bone_world(
        PROP,
        "after frame1 Mid roll pi/2",
        rig1b,
        "Mid",
        &mid_b,
        [0.0, 1.0, 0.0],
        5e-4,
    );
    let b1b = find_bone(rig1b, "Root");
    let m1b = json_mat4_row_major(PROP, "after rest", &b1b["matrix_world"]);
    vec3_near(
        PROP,
        "after rest X column",
        [m1b.x_axis.x, m1b.x_axis.y, m1b.x_axis.z],
        [0.0, 0.0, -1.0],
        5e-4,
    );
    vec3_near(
        PROP,
        "after rest Z column",
        [m1b.z_axis.x, m1b.z_axis.y, m1b.z_axis.z],
        [1.0, 0.0, 0.0],
        5e-4,
    );
    vec3_near(
        PROP,
        "after rest head unchanged",
        json_vec3(&b1b["head"]),
        [0.0, 0.0, 0.0],
        5e-4,
    );
    vec3_near(
        PROP,
        "after rest tail unchanged",
        json_vec3(&b1b["tail"]),
        [0.0, 1.0, 0.0],
        5e-4,
    );

    let w_root_b = rest_b * DMat4::from_rotation_x(std::f64::consts::FRAC_PI_2);
    let w_mid_b = w_root_b * (rest_b.inverse() * mid_b);
    let rig2b = find_object(&frame_row(&after, 2)["objects"], "Rig");
    assert_bone_world(
        PROP,
        "after frame2 keyed Root in new roll",
        rig2b,
        "Root",
        &w_root_b,
        [0.0, 1.0, 0.0],
        2e-3,
    );
    assert_bone_world(
        PROP,
        "after frame2 inherited Mid",
        rig2b,
        "Mid",
        &w_mid_b,
        [0.0, 1.0, 0.0],
        2e-3,
    );
    vec3_near(
        PROP,
        "after frame2 Root tail exact roll oracle",
        json_vec3(&find_bone(rig2b, "Root")["tail"]),
        [1.0, 0.0, 0.0],
        2e-3,
    );

    reset_scene(&sb, session, PROP);
    let opened = rpc_ok(
        &sb,
        session,
        "session.open",
        json!({"path": &blend_str}),
        PROP,
    );
    assert!(
        opened["object_count"].as_u64().is_some(),
        "{PROP}: session.open result {opened}"
    );
    let reopened = rpc_ok(
        &sb,
        session,
        "scene.object_inspect",
        json!({"objects": ["Rig"], "frames": [1, 2], "bones": true}),
        PROP,
    );
    let rig1r = find_object(&frame_row(&reopened, 1)["objects"], "Rig");
    let rig2r = find_object(&frame_row(&reopened, 2)["objects"], "Rig");
    assert_bone_world(
        PROP,
        "reopened frame1 Root roll pi/2",
        rig1r,
        "Root",
        &rest_b,
        [0.0, 1.0, 0.0],
        5e-4,
    );
    assert_bone_world(
        PROP,
        "reopened frame2 Keyed Root",
        rig2r,
        "Root",
        &w_root_b,
        [0.0, 1.0, 0.0],
        2e-3,
    );
    assert_bone_world(
        PROP,
        "reopened frame2 Mid",
        rig2r,
        "Mid",
        &w_mid_b,
        [0.0, 1.0, 0.0],
        2e-3,
    );
}

#[test]
fn t08d_s06_key_bones_validation_quat_normalization_rekey() {
    const PROP: &str = "P-BB-08D-S06-5";
    let sb = Sandbox::new("t08-s06-5").expect("sandbox");
    let session = "s";
    let seed = write_rig_seed_glb(&sb, "rig_seed.glb")
        .to_string_lossy()
        .into_owned();

    let args0 = [arg_s("seed", &seed), arg_i("op", 0)];
    let _ = run_blood(&sb, session, SCRIPT_VALIDATE, true, &args0, PROP);
    let baseline = rpc_ok(
        &sb,
        session,
        "scene.object_inspect",
        json!({"objects": ["Rig"], "frames": [1, 3, 5], "bones": true}),
        PROP,
    );
    let rest = rest_y([0.0, 0.0, 0.0], 0.7);
    let posed = rest * DMat4::from_rotation_x(std::f64::consts::FRAC_PI_2);
    let rig1 = find_object(&frame_row(&baseline, 1)["objects"], "Rig");
    assert_bone_world(
        PROP,
        "baseline frame1 rest",
        rig1,
        "B",
        &rest,
        [0.0, 1.0, 0.0],
        5e-4,
    );
    let rig3 = find_object(&frame_row(&baseline, 3)["objects"], "Rig");
    assert_bone_world(
        PROP,
        "baseline frame3 local X 90",
        rig3,
        "B",
        &posed,
        [0.0, 1.0, 0.0],
        2e-3,
    );
    let baseline_frame5 =
        json_mat4_row_major(PROP, "baseline frame5", &find_bone(find_object(&frame_row(&baseline, 5)["objects"], "Rig"), "B")["matrix_world"]);

    for op in [3, 4, 5, 6, 7, 8] {
        let args = [arg_s("seed", &seed), arg_i("op", op)];
        let _out = run_blood_err(&sb, session, SCRIPT_VALIDATE, false, &args, PROP);
    }

    let unchanged = rpc_ok(
        &sb,
        session,
        "scene.object_inspect",
        json!({"objects": ["Rig"], "frames": [1, 3, 5], "bones": true}),
        PROP,
    );
    let rig3u = find_object(&frame_row(&unchanged, 3)["objects"], "Rig");
    assert_bone_world(
        PROP,
        "frame3 unchanged after rejected edits",
        rig3u,
        "B",
        &posed,
        [0.0, 1.0, 0.0],
        2e-3,
    );
    let frame5u = json_mat4_row_major(
        PROP,
        "frame5 after rejected edits",
        &find_bone(
            find_object(&frame_row(&unchanged, 5)["objects"], "Rig"),
            "B",
        )["matrix_world"],
    );
    dmat4_near(
        PROP,
        "rejected key_bones leaves frame5 untouched",
        &frame5u,
        &baseline_frame5,
        2e-3,
    );

    let args1 = [arg_s("seed", &seed), arg_i("op", 1)];
    let _ = run_blood(&sb, session, SCRIPT_VALIDATE, false, &args1, PROP);
    let args2 = [arg_s("seed", &seed), arg_i("op", 2)];
    let _ = run_blood(&sb, session, SCRIPT_VALIDATE, false, &args2, PROP);
    let normalized = rpc_ok(
        &sb,
        session,
        "scene.object_inspect",
        json!({"objects": ["Rig"], "frames": [1, 2, 3, 4], "bones": true}),
        PROP,
    );
    let rig2 = find_object(&frame_row(&normalized, 2)["objects"], "Rig");
    assert_bone_world(
        PROP,
        "non-unit quat normalizes to identity at frame2",
        rig2,
        "B",
        &rest,
        [0.0, 1.0, 0.0],
        5e-4,
    );
    let rig3n = find_object(&frame_row(&normalized, 3)["objects"], "Rig");
    assert_bone_world(
        PROP,
        "frame3 still local X 90",
        rig3n,
        "B",
        &posed,
        [0.0, 1.0, 0.0],
        2e-3,
    );
    let rig4 = find_object(&frame_row(&normalized, 4)["objects"], "Rig");
    assert_bone_world(
        PROP,
        "zero quat falls back to identity at frame4",
        rig4,
        "B",
        &rest,
        [0.0, 1.0, 0.0],
        5e-4,
    );

    let args9 = [arg_s("seed", &seed), arg_i("op", 9)];
    let _ = run_blood(&sb, session, SCRIPT_VALIDATE, false, &args9, PROP);
    let rekeyed = rpc_ok(
        &sb,
        session,
        "scene.object_inspect",
        json!({"objects": ["Rig"], "frames": [1, 3], "bones": true}),
        PROP,
    );
    assert_bone_world(
        PROP,
        "re-keying frame3 identity replaces prior key",
        find_object(&frame_row(&rekeyed, 3)["objects"], "Rig"),
        "B",
        &rest,
        [0.0, 1.0, 0.0],
        5e-4,
    );
}

#[test]
fn t08d_s06_obj_bone_matches_object_inspect_bones() {
    const PROP: &str = "P-BB-08D-S06-6";
    let sb = Sandbox::new("t08-s06-6").expect("sandbox");
    let session = "s";
    let seed = write_rig_seed_glb(&sb, "rig_seed.glb")
        .to_string_lossy()
        .into_owned();
    let roll = 1.1_f64;
    let ang = 0.9_f64;
    let args = [
        arg_s("seed", &seed),
        arg_f("roll", roll),
        arg_f("ang", ang),
    ];
    let result = run_blood(&sb, session, SCRIPT_OBJ_BONE, true, &args, PROP);
    let stdout = blood_stdout(&result);
    let obj_m1 = mat4_from_obj_bone(&parse_obj_bone_line(PROP, stdout, "m1 "));
    let obj_m2 = mat4_from_obj_bone(&parse_obj_bone_line(PROP, stdout, "m2 "));

    let inspect = rpc_ok(
        &sb,
        session,
        "scene.object_inspect",
        json!({"objects": ["Rig"], "frames": [1, 2], "bones": true}),
        PROP,
    );
    let rig1 = find_object(&frame_row(&inspect, 1)["objects"], "Rig");
    let b1 = find_bone(rig1, "B");
    let insp_m1 = json_mat4_row_major(PROP, "inspect frame1 B", &b1["matrix_world"]);
    let rig2 = find_object(&frame_row(&inspect, 2)["objects"], "Rig");
    let b2 = find_bone(rig2, "B");
    let insp_m2 = json_mat4_row_major(PROP, "inspect frame2 B", &b2["matrix_world"]);

    dmat4_near(
        PROP,
        "Obj.bone frame1 matches scene.object_inspect",
        &obj_m1,
        &insp_m1,
        3e-4,
    );
    dmat4_near(
        PROP,
        "Obj.bone frame2 matches scene.object_inspect",
        &obj_m2,
        &insp_m2,
        3e-4,
    );

    let rest = rest_y([0.0, 0.0, 0.0], roll);
    let posed = rest * DMat4::from_rotation_x(ang);
    dmat4_near(PROP, "Obj.bone frame1 analytic rest", &obj_m1, &rest, 2e-3);
    dmat4_near(PROP, "Obj.bone frame2 analytic pose", &obj_m2, &posed, 2e-3);
    assert_orthonormal_right_handed(PROP, "Obj.bone frame1", &obj_m1, 3e-4);
    assert_orthonormal_right_handed(PROP, "Obj.bone frame2", &obj_m2, 3e-4);
    vec3_near(
        PROP,
        "Obj.bone frame1 X column",
        [obj_m1.x_axis.x, obj_m1.x_axis.y, obj_m1.x_axis.z],
        [roll.cos(), 0.0, -roll.sin()],
        2e-3,
    );
    vec3_near(
        PROP,
        "Obj.bone frame2 tail",
        [
            obj_m2.transform_point3(DVec3::new(0.0, 1.0, 0.0)).x,
            obj_m2.transform_point3(DVec3::new(0.0, 1.0, 0.0)).y,
            obj_m2.transform_point3(DVec3::new(0.0, 1.0, 0.0)).z,
        ],
        [
            ang.sin() * roll.sin(),
            ang.cos(),
            ang.sin() * roll.cos(),
        ],
        2e-3,
    );
}
