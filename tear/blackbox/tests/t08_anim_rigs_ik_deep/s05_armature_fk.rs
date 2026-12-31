use ba_tear_bb::bb_property;
use crate::common::{
    arg_f, arg_s, arg_u, assert_daemon_alive, dmat4_near, dist3, find_bone, find_object, frame_row,
    json_mat4_row_major, json_vec3, local_trs_dmat4, near, reset_scene, rpc_ok, run_blood,
    run_blood_err, vec3_near, write_rig_seed_glb,
};
use ba_tear_bb::Sandbox;
use glam::{DMat4, DQuat, DVec3};
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::f64::consts::FRAC_PI_2;
use tear_pbt::prelude::*;

const FK_BRANCH_SCRIPT: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku, baku.BakuExt } fails { baku.BaError } {
    let seed = baku.arg_str("seed", "rig_seed.glb")
    let _ = s.import_glb(seed)?
    let rig = s.object("Rig")?
    s.armature_put(rig, [
        baku.BoneDef { name: "Root", parent: baku.BONE_ROOT, head: [0.0, 0.0, 0.0], tail: [0.0, 1.0, 0.0], roll: 0.0 },
        baku.BoneDef { name: "Spine", parent: 0i32, head: [0.0, 1.0, 0.0], tail: [0.0, 2.0, 0.0], roll: 0.0 },
        baku.BoneDef { name: "Left", parent: 1i32, head: [-0.6, 2.1, 0.0], tail: [-0.6, 3.1, 0.0], roll: 0.0 },
        baku.BoneDef { name: "Right", parent: 1i32, head: [0.7, 1.9, 0.2], tail: [0.7, 2.9, 0.2], roll: 0.0 },
        baku.BoneDef { name: "LeftTip", parent: 2i32, head: [-0.6, 3.1, 0.0], tail: [-0.6, 3.6, 0.0], roll: 0.0 },
        baku.BoneDef { name: "RightTip", parent: 3i32, head: [0.7, 2.9, 0.2], tail: [0.7, 3.4, 0.2], roll: 0.0 }
    ])?
    let _ = rig.key_bones("", baku.BONE_LAYER_REPLACE, [1.0, 5.0],
        ["Root", "Spine", "Left", "Right", "LeftTip", "RightTip"],
        [
            0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0,
            0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0,
            0.0, 0.0, 0.2588190, 0.9659258, 0.1736482, 0.0, 0.0, 0.9848078,
            0.0, 0.0, 0.3007058, 0.9537169, -0.2164396, 0.0, 0.0, 0.9762960,
            0.1305262, 0.0, 0.0, 0.9914449, 0.0, 0.0, 0.3420201, 0.9396926
        ],
        [
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
            0.15, -0.1, 0.2, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
        ])?
    let m = rig.bone("Left", 5.0)?
    let _ = s.box("BoneMark", 0.1, 0.1, 0.1)?.at(m[3], m[7], m[11])?
    let _ = s.box("BoneMarkY", 0.05, 0.05, 0.05)?.at(m[3] + 0.25 * m[1], m[7] + 0.25 * m[5], m[11] + 0.25 * m[9])?
}
"#;

const FK_PBT_SCRIPT: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku, baku.BakuExt } fails { baku.BaError } {
    let seed = baku.arg_str("seed", "rig_seed.glb")
    let _ = s.import_glb(seed)?
    let rig = s.object("Rig")?
    let hx = baku.arg_f32("hx", 0.0)
    let hy = baku.arg_f32("hy", 0.0)
    let hz = baku.arg_f32("hz", 0.0)
    let ox1 = baku.arg_f32("ox1", 0.0)
    let oz1 = baku.arg_f32("oz1", 0.0)
    let oxl = baku.arg_f32("oxl", 0.0)
    let ozl = baku.arg_f32("ozl", 0.0)
    let oxr = baku.arg_f32("oxr", 0.0)
    let ozr = baku.arg_f32("ozr", 0.0)
    let q0x = baku.arg_f32("q0x", 0.0)
    let q0y = baku.arg_f32("q0y", 0.0)
    let q0z = baku.arg_f32("q0z", 0.0)
    let q0w = baku.arg_f32("q0w", 1.0)
    let q1x = baku.arg_f32("q1x", 0.0)
    let q1y = baku.arg_f32("q1y", 0.0)
    let q1z = baku.arg_f32("q1z", 0.0)
    let q1w = baku.arg_f32("q1w", 1.0)
    let q2x = baku.arg_f32("q2x", 0.0)
    let q2y = baku.arg_f32("q2y", 0.0)
    let q2z = baku.arg_f32("q2z", 0.0)
    let q2w = baku.arg_f32("q2w", 1.0)
    let q3x = baku.arg_f32("q3x", 0.0)
    let q3y = baku.arg_f32("q3y", 0.0)
    let q3z = baku.arg_f32("q3z", 0.0)
    let q3w = baku.arg_f32("q3w", 1.0)
    let q4x = baku.arg_f32("q4x", 0.0)
    let q4y = baku.arg_f32("q4y", 0.0)
    let q4z = baku.arg_f32("q4z", 0.0)
    let q4w = baku.arg_f32("q4w", 1.0)
    let q5x = baku.arg_f32("q5x", 0.0)
    let q5y = baku.arg_f32("q5y", 0.0)
    let q5z = baku.arg_f32("q5z", 0.0)
    let q5w = baku.arg_f32("q5w", 1.0)
    let lx = baku.arg_f32("lx", 0.0)
    let ly = baku.arg_f32("ly", 0.0)
    let lz = baku.arg_f32("lz", 0.0)
    let tx = baku.arg_f32("tx", 0.0)
    let ty = baku.arg_f32("ty", 0.0)
    let tz = baku.arg_f32("tz", 0.0)
    let rx = baku.arg_f32("rx", 0.0)
    let ry = baku.arg_f32("ry", 0.0)
    let rz = baku.arg_f32("rz", 0.0)
    let sx = baku.arg_f32("sx", 1.0)
    let sy = baku.arg_f32("sy", 1.0)
    let sz = baku.arg_f32("sz", 1.0)
    let cx = baku.arg_f32("cx", 0.0)
    let cy = baku.arg_f32("cy", 0.0)
    let cz = baku.arg_f32("cz", 0.0)
    let shx = hx + ox1
    let shy = hy + 1.0
    let shz = hz + oz1
    let lhx = shx + oxl
    let lhy = shy + 0.8
    let lhz = shz + ozl
    let rhx = shx + oxr
    let rhy = shy + 0.8
    let rhz = shz + ozr
    s.armature_put(rig, [
        baku.BoneDef { name: "Root", parent: baku.BONE_ROOT, head: [hx, hy, hz], tail: [hx, hy + 1.0, hz], roll: 0.0 },
        baku.BoneDef { name: "Spine", parent: 0i32, head: [shx, shy, shz], tail: [shx, shy + 0.8, shz], roll: 0.0 },
        baku.BoneDef { name: "Left", parent: 1i32, head: [lhx, lhy, lhz], tail: [lhx, lhy + 0.6, lhz], roll: 0.0 },
        baku.BoneDef { name: "Right", parent: 1i32, head: [rhx, rhy, rhz], tail: [rhx, rhy + 0.7, rhz], roll: 0.0 },
        baku.BoneDef { name: "LeftTip", parent: 2i32, head: [lhx, lhy + 0.6, lhz], tail: [lhx, lhy + 1.1, lhz], roll: 0.0 },
        baku.BoneDef { name: "RightTip", parent: 3i32, head: [rhx, rhy + 0.7, rhz], tail: [rhx, rhy + 1.2, rhz], roll: 0.0 }
    ])?
    let _ = rig.key_bones("", baku.BONE_LAYER_REPLACE, [1.0],
        ["Root", "Spine", "Left", "Right", "LeftTip", "RightTip"],
        [q0x, q0y, q0z, q0w, q1x, q1y, q1z, q1w, q2x, q2y, q2z, q2w,
         q3x, q3y, q3z, q3w, q4x, q4y, q4z, q4w, q5x, q5y, q5z, q5w],
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, lx, ly, lz, 0.0, 0.0, 0.0,
         0.0, 0.0, 0.0, 0.0, 0.0, 0.0])?
    let rig2 = rig.at(tx, ty, tz)?.rot(rx, ry, rz)?.scale(sx, sy, sz)?
    let child = s.box("Child", 0.1, 0.1, 0.1)?.at(cx, cy, cz)?
    child.parent_bone(rig2, "Left")?
}
"#;

const FK_OBJ_SCRIPT: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku, baku.BakuExt } fails { baku.BaError } {
    let seed = baku.arg_str("seed", "rig_seed.glb")
    let _ = s.import_glb(seed)?
    let rig = s.object("Rig")?
    s.armature_put(rig, [
        baku.BoneDef { name: "Root", parent: baku.BONE_ROOT, head: [0.0, 0.0, 0.0], tail: [0.0, 1.0, 0.0], roll: 0.0 },
        baku.BoneDef { name: "Spine", parent: 0i32, head: [0.0, 1.0, 0.0], tail: [0.0, 2.0, 0.0], roll: 0.0 },
        baku.BoneDef { name: "Left", parent: 1i32, head: [-0.6, 2.1, 0.0], tail: [-0.6, 3.1, 0.0], roll: 0.0 },
        baku.BoneDef { name: "Right", parent: 1i32, head: [0.7, 1.9, 0.2], tail: [0.7, 2.9, 0.2], roll: 0.0 }
    ])?
    let _ = rig.key_bones("", baku.BONE_LAYER_REPLACE, [1.0, 5.0],
        ["Root", "Spine", "Left", "Right"],
        [
            0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0,
            0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.2164396, 0.9762960, 0.2588190, 0.0, 0.0, 0.9659258,
            0.0, 0.0, -0.3420201, 0.9396926
        ], [])?
    let rig2 = rig.at(1.2, -0.8, 0.4)?.rot(0.35, -0.5, 0.9)?.scale(1.25, 0.85, 1.4)?
    let mesh = s.box("MeshChild", 0.2, 0.2, 0.2)?.at(0.15, -0.2, 0.3)?
    mesh.parent_bone(rig2, "Left")?
    let cam = s.add_camera("CamChild", baku.camera(35.0).at(0.2, 0.1, 0.4))?
    let cam_obj = cam.as_obj()?
    cam_obj.parent_bone(rig2, "Right")?
    let lamp = s.light(baku.area(50.0, 0.5).at(-0.3, 0.2, 0.1))?
    let lamp_obj = lamp.as_obj()?
    lamp_obj.parent_bone(rig2, "Spine")?
    let free = s.box("FreeChild", 0.2, 0.2, 0.2)?.at(0.15, -0.2, 0.3)?
    free.parent_bone(rig2, "Left")?
    let _ = free.unparent()?
}
"#;

const FK_ROLL_SCRIPT: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku, baku.BakuExt } fails { baku.BaError } {
    let seed = baku.arg_str("seed", "rig_seed.glb")
    let _ = s.import_glb(seed)?
    let rig = s.object("Rig")?
    let rig0 = rig.duplicate("RigZero")?
    s.armature_put(rig, [
        baku.BoneDef { name: "Root", parent: baku.BONE_ROOT, head: [0.2, -0.1, 0.3], tail: [0.5, 0.4, 0.8], roll: 0.7 },
        baku.BoneDef { name: "Mid", parent: 0i32, head: [0.6, 0.5, 0.9], tail: [1.4, 0.5, 0.9], roll: -0.4 },
        baku.BoneDef { name: "Up", parent: 1i32, head: [1.4, 0.5, 0.9], tail: [1.4, 0.5, 1.7], roll: 1.1 },
        baku.BoneDef { name: "Side", parent: 2i32, head: [1.8, 0.8, 1.0], tail: [1.8, 1.8, 1.0], roll: 1.5707963 }
    ])?
    s.armature_put(rig0, [
        baku.BoneDef { name: "Root", parent: baku.BONE_ROOT, head: [0.2, -0.1, 0.3], tail: [0.5, 0.4, 0.8], roll: 0.7 },
        baku.BoneDef { name: "Mid", parent: 0i32, head: [0.6, 0.5, 0.9], tail: [1.4, 0.5, 0.9], roll: -0.4 },
        baku.BoneDef { name: "Up", parent: 1i32, head: [1.4, 0.5, 0.9], tail: [1.4, 0.5, 1.7], roll: 1.1 },
        baku.BoneDef { name: "Side", parent: 2i32, head: [1.8, 0.8, 1.0], tail: [1.8, 1.8, 1.0], roll: 0.0 }
    ])?
    let _ = rig.key_bones("", baku.BONE_LAYER_REPLACE, [1.0, 7.0], ["Root", "Mid", "Up", "Side"],
        [
            0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0,
            0.1736482, 0.0, 0.0, 0.9848078, 0.0, 0.0, 0.3007058, 0.9537169,
            0.2164396, 0.0, 0.0, 0.9762960, 0.3420201, 0.0, 0.0, 0.9396926
        ],
        [
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
            0.0, 0.0, 0.0, 0.1, 0.2, -0.15, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
        ])?
    let _ = rig0.key_bones("", baku.BONE_LAYER_REPLACE, [1.0, 7.0], ["Root", "Mid", "Up", "Side"],
        [
            0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0,
            0.1736482, 0.0, 0.0, 0.9848078, 0.0, 0.0, 0.3007058, 0.9537169,
            0.2164396, 0.0, 0.0, 0.9762960, 0.3420201, 0.0, 0.0, 0.9396926
        ],
        [
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
            0.0, 0.0, 0.0, 0.1, 0.2, -0.15, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
        ])?
}
"#;

const FK_PUT_FIRST_SCRIPT: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku, baku.BakuExt } fails { baku.BaError } {
    let seed = baku.arg_str("seed", "rig_seed.glb")
    let _ = s.import_glb(seed)?
    let rig = s.object("Rig")?
    s.armature_put(rig, [
        baku.BoneDef { name: "Tip", parent: 2i32, head: [0.0, 2.0, 0.0], tail: [0.0, 3.0, 0.0], roll: 0.0 },
        baku.BoneDef { name: "Root", parent: baku.BONE_ROOT, head: [0.0, 0.0, 0.0], tail: [0.0, 1.0, 0.0], roll: 0.0 },
        baku.BoneDef { name: "Mid", parent: 1i32, head: [0.0, 1.0, 0.0], tail: [0.0, 2.0, 0.0], roll: 0.0 },
        baku.BoneDef { name: "Extra", parent: 0i32, head: [0.0, 3.0, 0.0], tail: [0.0, 4.0, 0.0], roll: 0.0 }
    ])?
    let _ = rig.key_bones("", baku.BONE_LAYER_REPLACE, [1.0, 5.0], ["Root"],
        [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.5, 0.8660254], [])?
    let m = rig.bone("Tip", 1.0)?
    let _ = s.box("PutMark", 0.05, 0.05, 0.05)?.at(m[3], m[7], m[11])?
}
"#;

const FK_PUT_REPLACE_SCRIPT: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku, baku.BakuExt } fails { baku.BaError } {
    let rig = s.object("Rig")?
    s.armature_put(rig, [
        baku.BoneDef { name: "Root", parent: baku.BONE_ROOT, head: [0.0, 0.0, 0.0], tail: [0.0, 1.0, 0.0], roll: 0.0 },
        baku.BoneDef { name: "Mid", parent: 0i32, head: [0.0, 1.0, 0.0], tail: [0.0, 2.0, 0.0], roll: 0.0 },
        baku.BoneDef { name: "Tip", parent: 1i32, head: [0.0, 2.0, 0.0], tail: [0.0, 3.0, 0.0], roll: 0.0 }
    ])?
}
"#;

const FK_PUT_EXTRA_SCRIPT: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku, baku.BakuExt } fails { baku.BaError } {
    let rig = s.object("Rig")?
    let _ = rig.bone("Extra", 1.0)?
}
"#;

const FK_PUT_NEG_SCRIPT: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku, baku.BakuExt } fails { baku.BaError } {
    let case = baku.arg_u32("case", 99u32)
    let seed = baku.arg_str("seed", "rig_seed.glb")
    let _ = s.import_glb(seed)?
    let rig = s.object("Rig")?
    s.armature_put(rig, [
        baku.BoneDef { name: "Root", parent: baku.BONE_ROOT, head: [0.0, 0.0, 0.0], tail: [0.0, 1.0, 0.0], roll: 0.0 }
    ])?
    if case == 0u32 {
        s.armature_put(rig, [
            baku.BoneDef { name: "Dup", parent: baku.BONE_ROOT, head: [0.0, 0.0, 0.0], tail: [0.0, 1.0, 0.0], roll: 0.0 },
            baku.BoneDef { name: "Dup", parent: baku.BONE_ROOT, head: [0.0, 1.0, 0.0], tail: [0.0, 2.0, 0.0], roll: 0.0 }
        ])?
    }
    if case == 1u32 {
        s.armature_put(rig, [
            baku.BoneDef { name: "Zero", parent: baku.BONE_ROOT, head: [0.5, 0.5, 0.5], tail: [0.5, 0.5, 0.5], roll: 0.0 }
        ])?
    }
    if case == 2u32 {
        s.armature_put(rig, [
            baku.BoneDef { name: "Orphan", parent: 5i32, head: [0.0, 0.0, 0.0], tail: [0.0, 1.0, 0.0], roll: 0.0 }
        ])?
    }
    if case == 3u32 {
        s.armature_put(rig, [
            baku.BoneDef { name: "Self", parent: 0i32, head: [0.0, 0.0, 0.0], tail: [0.0, 1.0, 0.0], roll: 0.0 }
        ])?
    }
    if case == 4u32 {
        s.armature_put(rig, [
            baku.BoneDef { name: "A", parent: 1i32, head: [0.0, 0.0, 0.0], tail: [0.0, 1.0, 0.0], roll: 0.0 },
            baku.BoneDef { name: "B", parent: 0i32, head: [0.0, 1.0, 0.0], tail: [0.0, 2.0, 0.0], roll: 0.0 }
        ])?
    }
    if case == 5u32 {
        let cube = s.box("NotArm", 0.2, 0.2, 0.2)?
        s.armature_put(cube, [
            baku.BoneDef { name: "Root", parent: baku.BONE_ROOT, head: [0.0, 0.0, 0.0], tail: [0.0, 1.0, 0.0], roll: 0.0 }
        ])?
    }
    if case == 6u32 {
        let cube = s.box("BadParent", 0.2, 0.2, 0.2)?
        cube.parent_bone(rig, "NoSuchBone")?
    }
    if case == 7u32 {
        let _ = rig.bone("NoSuchBone", 1.0)?
    }
    if case == 8u32 {
        let _ = rig.key_bones("", baku.BONE_LAYER_REPLACE, [2.0, 1.0], ["Root"],
            [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0], [])?
    }
    if case == 9u32 {
        let _ = rig.key_bones("", baku.BONE_LAYER_REPLACE, [1.0], ["Root", "Root"],
            [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0], [])?
    }
    if case == 10u32 {
        let _ = rig.key_bones("", baku.BONE_LAYER_REPLACE, [1.0], ["Missing"],
            [0.0, 0.0, 0.0, 1.0], [])?
    }
    if case == 11u32 {
        let _ = rig.key_bones("", baku.BONE_LAYER_REPLACE, [1.0], ["Root"],
            [0.0, 0.0, 0.0, 1.0, 0.0], [])?
    }
}
"#;

fn mat3_mul(a: &[f64; 9], b: &[f64; 9]) -> [f64; 9] {
    let mut out = [0.0_f64; 9];
    for col in 0..3usize {
        let base = col * 3;
        for row in 0..3usize {
            out[base + row] =
                a[row] * b[base] + a[3 + row] * b[base + 1] + a[6 + row] * b[base + 2];
        }
    }
    out
}

fn axis_angle_mat3(axis: [f64; 3], angle: f64) -> [f64; 9] {
    let [x, y, z] = axis;
    let c = angle.cos();
    let s = angle.sin();
    let t = 1.0 - c;
    [
        t * x * x + c,
        t * x * y + s * z,
        t * x * z - s * y,
        t * x * y - s * z,
        t * y * y + c,
        t * y * z + s * x,
        t * x * z + s * y,
        t * y * z - s * x,
        t * z * z + c,
    ]
}

/// Blender vec_roll_to_mat3 rest matrix: columns are the bone local axes, +Y along the bone.
fn rest_matrix(head: [f64; 3], tail: [f64; 3], roll: f64) -> DMat4 {
    let dir = DVec3::from_array(tail) - DVec3::from_array(head);
    let len = dir.length();
    if len <= 1e-9 {
        return DMat4::from_translation(DVec3::from_array(head));
    }
    let x = dir.x / len;
    let y = dir.y / len;
    let z = dir.z / len;
    const SAFE_THRESHOLD: f64 = 6.1e-3;
    const CRITICAL_THRESHOLD: f64 = 2.5e-4;
    let theta_alt = x * x + z * z;
    let mut theta = 1.0 + y;
    let mut b = [0.0_f64; 9];
    if theta > SAFE_THRESHOLD || theta_alt > CRITICAL_THRESHOLD * CRITICAL_THRESHOLD {
        b[1] = -x;
        b[3] = x;
        b[4] = y;
        b[5] = z;
        b[7] = -z;
        if theta <= SAFE_THRESHOLD {
            theta = theta_alt * 0.5 + theta_alt * theta_alt * 0.125;
        }
        b[0] = 1.0 - x * x / theta;
        b[8] = 1.0 - z * z / theta;
        b[6] = -x * z / theta;
        b[2] = b[6];
    } else {
        b = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
        b[0] = -1.0;
        b[4] = -1.0;
    }
    let r = axis_angle_mat3([x, y, z], roll);
    let o = mat3_mul(&r, &b);
    DMat4::from_cols_array(&[
        o[0], o[1], o[2], 0.0, o[3], o[4], o[5], 0.0, o[6], o[7], o[8], 0.0, head[0], head[1],
        head[2], 1.0,
    ])
}

fn quat_from_xyzw(q: [f64; 4]) -> DQuat {
    let len_sq = q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3];
    if !len_sq.is_finite() || len_sq <= 1e-24 {
        return DQuat::IDENTITY;
    }
    DQuat::from_xyzw(q[0], q[1], q[2], q[3]).normalize()
}

fn local_from_quat(quat: DQuat, loc: [f64; 3]) -> DMat4 {
    DMat4::from_translation(DVec3::from_array(loc)) * DMat4::from_quat(quat)
}

fn local_from(quat: [f64; 4], loc: [f64; 3]) -> DMat4 {
    local_from_quat(quat_from_xyzw(quat), loc)
}

fn plus_y_rests(heads: &[[f64; 3]]) -> Vec<DMat4> {
    heads
        .iter()
        .map(|h| DMat4::from_translation(DVec3::from_array(*h)))
        .collect()
}

fn solve_fk(
    parents: &[i32],
    rests: &[DMat4],
    locals: &[DMat4],
    root_world: DMat4,
) -> Vec<DMat4> {
    let mut poses = Vec::with_capacity(rests.len());
    for (i, local) in locals.iter().enumerate() {
        let pose = if parents[i] < 0 {
            root_world * rests[i] * *local
        } else {
            let pi = parents[i] as usize;
            poses[pi] * rests[pi].inverse() * rests[i] * *local
        };
        poses.push(pose);
    }
    poses
}

fn assert_pose_bone(
    prop: &str,
    rig_row: &Value,
    name: &str,
    pose: &DMat4,
    length: f64,
    tol: f64,
) {
    let bone = find_bone(rig_row, name);
    let got_head = json_vec3(&bone["head"]);
    let got_tail = json_vec3(&bone["tail"]);
    let want_head = pose.w_axis.truncate();
    let want_tail = pose.transform_point3(DVec3::new(0.0, length, 0.0));
    vec3_near(
        prop,
        &format!("{name}.head"),
        got_head,
        [want_head.x, want_head.y, want_head.z],
        tol,
    );
    vec3_near(
        prop,
        &format!("{name}.tail"),
        got_tail,
        [want_tail.x, want_tail.y, want_tail.z],
        tol,
    );
    let got_mat = json_mat4_row_major(prop, &format!("{name}.matrix_world"), &bone["matrix_world"]);
    dmat4_near(prop, &format!("{name}.matrix_world"), &got_mat, pose, tol);
}

fn object_matrix(prop: &str, objects: &Value, name: &str) -> DMat4 {
    let row = find_object(objects, name);
    json_mat4_row_major(prop, &format!("{name}.matrix_world"), &row["matrix_world"])
}

fn armature_bone_names(overview: &Value, name: &str) -> Vec<String> {
    let Some(armatures) = overview.get("armatures").and_then(Value::as_array) else {
        return Vec::new();
    };
    for arm in armatures {
        if arm.get("name").and_then(Value::as_str) != Some(name) {
            continue;
        }
        return arm
            .get("bone_names")
            .and_then(Value::as_array)
            .map(|items| {
                items
                    .iter()
                    .filter_map(Value::as_str)
                    .map(str::to_owned)
                    .collect()
            })
            .unwrap_or_default();
    }
    Vec::new()
}

fn assert_bone_names(prop: &str, got: &[String], want: &[&str], what: &str) {
    let got: Vec<&str> = got.iter().map(String::as_str).collect();
    assert_eq!(got.as_slice(), want, "{prop}: {what}");
}

fn bone_parent_forest(overview: &Value, parent: &str) -> BTreeMap<String, Vec<String>> {
    let mut out = BTreeMap::new();
    let Some(entries) = overview.get("parents").and_then(Value::as_array) else {
        return out;
    };
    for entry in entries {
        if entry.get("name").and_then(Value::as_str) != Some(parent) {
            continue;
        }
        if let Some(bones) = entry.get("bones").and_then(Value::as_object) {
            for (bone, kids) in bones {
                let names: Vec<String> = kids
                    .as_array()
                    .map(|items| {
                        items
                            .iter()
                            .filter_map(Value::as_str)
                            .map(str::to_owned)
                            .collect()
                    })
                    .unwrap_or_default();
                out.insert(bone.clone(), names);
            }
        }
    }
    out
}

fn push_num(args: &mut Vec<(String, String)>, key: &str, value: f64) -> f64 {
    let (_, formatted) = arg_f(key, value);
    let parsed = formatted
        .parse::<f32>()
        .expect("formatted argument parses as f32");
    args.push((key.to_owned(), formatted));
    f64::from(parsed)
}

fn push_quat(args: &mut Vec<(String, String)>, prefix: &str, rot: (f32, f32, f32)) -> DQuat {
    let rv = DVec3::new(f64::from(rot.0), f64::from(rot.1), f64::from(rot.2));
    let angle = rv.length();
    let q = if angle > 1e-9 {
        DQuat::from_axis_angle(rv / angle, angle)
    } else {
        DQuat::IDENTITY
    };
    let vals = [
        push_num(args, &format!("{prefix}x"), q.x),
        push_num(args, &format!("{prefix}y"), q.y),
        push_num(args, &format!("{prefix}z"), q.z),
        push_num(args, &format!("{prefix}w"), q.w),
    ];
    quat_from_xyzw(vals)
}

#[test]
fn t08d_s05_branching_disconnected_chain_fk_oracle() {
    const PROP: &str = "P-BB-08D-S05-1";
    let sb = Sandbox::new("t08-s05-1").expect("sandbox");
    let session = "s";
    let _ = write_rig_seed_glb(&sb, "rig_seed.glb");
    let seed = sb.path("rig_seed.glb").to_string_lossy().into_owned();
    let args = vec![arg_s("seed", &seed)];
    let _ = run_blood(&sb, session, FK_BRANCH_SCRIPT, true, &args, PROP);
    let rows = rpc_ok(
        &sb,
        session,
        "scene.object_inspect",
        json!({"objects": ["Rig", "BoneMark", "BoneMarkY"], "frames": [1, 5], "bones": true}),
        PROP,
    );

    let names = ["Root", "Spine", "Left", "Right", "LeftTip", "RightTip"];
    let parents = [-1_i32, 0, 1, 1, 2, 3];
    let heads = [
        [0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [-0.6, 2.1, 0.0],
        [0.7, 1.9, 0.2],
        [-0.6, 3.1, 0.0],
        [0.7, 2.9, 0.2],
    ];
    let lengths = [1.0, 1.0, 1.0, 1.0, 0.5, 0.5];
    let rests = plus_y_rests(&heads);
    let q_root = [0.0, 0.0, 0.2588190, 0.9659258];
    let q_spine = [0.1736482, 0.0, 0.0, 0.9848078];
    let q_left = [0.0, 0.0, 0.3007058, 0.9537169];
    let q_right = [-0.2164396, 0.0, 0.0, 0.9762960];
    let q_left_tip = [0.1305262, 0.0, 0.0, 0.9914449];
    let q_right_tip = [0.0, 0.0, 0.3420201, 0.9396926];
    let rest_locals = vec![DMat4::IDENTITY; 6];
    let pose_locals = vec![
        local_from(q_root, [0.0, 0.0, 0.0]),
        local_from(q_spine, [0.0, 0.0, 0.0]),
        local_from(q_left, [0.15, -0.1, 0.2]),
        local_from(q_right, [0.0, 0.0, 0.0]),
        local_from(q_left_tip, [0.0, 0.0, 0.0]),
        local_from(q_right_tip, [0.0, 0.0, 0.0]),
    ];
    let poses_rest = solve_fk(&parents, &rests, &rest_locals, DMat4::IDENTITY);
    let poses_pose = solve_fk(&parents, &rests, &pose_locals, DMat4::IDENTITY);
    for (frame, poses) in [(1_i64, &poses_rest), (5_i64, &poses_pose)] {
        let f = frame_row(&rows, frame);
        let rig_row = find_object(&f["objects"], "Rig");
        for (i, name) in names.iter().enumerate() {
            assert_pose_bone(PROP, rig_row, name, &poses[i], lengths[i], 1.5e-3);
        }
        let spine_tail = json_vec3(&find_bone(rig_row, "Spine")["tail"]);
        let left_head = json_vec3(&find_bone(rig_row, "Left")["head"]);
        assert!(
            dist3(left_head, spine_tail) > 0.4,
            "{PROP}: frame {frame}: disconnected Left head {left_head:?} stayed glued to Spine tail {spine_tail:?}"
        );
    }

    let f5 = frame_row(&rows, 5);
    let left_pose = poses_pose[2];
    let want_head = left_pose.w_axis.truncate();
    let want_y = left_pose.transform_point3(DVec3::new(0.0, 0.25, 0.0));
    let got_head = object_matrix(PROP, &f5["objects"], "BoneMark");
    let got_y = object_matrix(PROP, &f5["objects"], "BoneMarkY");
    dmat4_near(
        PROP,
        "BoneMark head marker",
        &got_head,
        &DMat4::from_translation(want_head),
        1.5e-3,
    );
    dmat4_near(
        PROP,
        "BoneMarkY y-axis marker",
        &got_y,
        &DMat4::from_translation(want_y),
        1.5e-3,
    );

    let overview = rpc_ok(&sb, session, "scene.inspect", json!({}), PROP);
    assert_bone_names(
        PROP,
        &armature_bone_names(&overview, "Rig"),
        &["Root", "Spine", "Left", "LeftTip", "Right", "RightTip"],
        "bone_names depth-first order",
    );
}

#[test]
fn t08d_s05_fk_branching_object_trs_and_bone_child_pbt() {
    const PROP: &str = "P-BB-08D-S05-2";
    let sb = Sandbox::new("t08-s05-2").expect("sandbox");
    let session = "s";
    let _ = write_rig_seed_glb(&sb, "rig_seed.glb");
    let seed = sb.path("rig_seed.glb").to_string_lossy().into_owned();
    let g = gens::tuple((
        gens::tuple((
            gens::f32_range(-1.0..=1.0),
            gens::f32_range(-1.0..=1.0),
            gens::f32_range(-1.0..=1.0),
        )),
        gens::tuple((
            gens::f32_range(-0.5..=0.5),
            gens::f32_range(-0.5..=0.5),
            gens::f32_range(-0.5..=0.5),
            gens::f32_range(-0.5..=0.5),
            gens::f32_range(-0.5..=0.5),
            gens::f32_range(-0.5..=0.5),
        )),
        gens::tuple((
            gens::tuple((
                gens::f32_range(-0.8..=0.8),
                gens::f32_range(-0.8..=0.8),
                gens::f32_range(-0.8..=0.8),
            )),
            gens::tuple((
                gens::f32_range(-0.8..=0.8),
                gens::f32_range(-0.8..=0.8),
                gens::f32_range(-0.8..=0.8),
            )),
            gens::tuple((
                gens::f32_range(-0.8..=0.8),
                gens::f32_range(-0.8..=0.8),
                gens::f32_range(-0.8..=0.8),
            )),
            gens::tuple((
                gens::f32_range(-0.8..=0.8),
                gens::f32_range(-0.8..=0.8),
                gens::f32_range(-0.8..=0.8),
            )),
            gens::tuple((
                gens::f32_range(-0.8..=0.8),
                gens::f32_range(-0.8..=0.8),
                gens::f32_range(-0.8..=0.8),
            )),
            gens::tuple((
                gens::f32_range(-0.8..=0.8),
                gens::f32_range(-0.8..=0.8),
                gens::f32_range(-0.8..=0.8),
            )),
        )),
        gens::tuple((
            gens::f32_range(-0.4..=0.4),
            gens::f32_range(-0.4..=0.4),
            gens::f32_range(-0.4..=0.4),
        )),
        gens::tuple((
            gens::tuple((
                gens::f32_range(-1.0..=1.0),
                gens::f32_range(-1.0..=1.0),
                gens::f32_range(-1.0..=1.0),
            )),
            gens::tuple((
                gens::f32_range(-0.6..=0.6),
                gens::f32_range(-0.6..=0.6),
                gens::f32_range(-0.6..=0.6),
            )),
            gens::tuple((
                gens::f32_range(0.6..=1.5),
                gens::f32_range(0.6..=1.5),
                gens::f32_range(0.6..=1.5),
            )),
        )),
        gens::tuple((
            gens::f32_range(-1.0..=1.0),
            gens::f32_range(-1.0..=1.0),
            gens::f32_range(-1.0..=1.0),
        )),
    ));

    bb_property(PROP, 8, g, |_cx, val| {
        let (root_h, offsets, rots, loc, obj, child) = val;
        let mut args: Vec<(String, String)> = Vec::new();
        args.push(arg_s("seed", &seed));

        let (hx0, hy0, hz0) = root_h;
        let hx = push_num(&mut args, "hx", f64::from(hx0));
        let hy = push_num(&mut args, "hy", f64::from(hy0));
        let hz = push_num(&mut args, "hz", f64::from(hz0));

        let (ox1_0, oz1_0, oxl_0, ozl_0, oxr_0, ozr_0) = offsets;
        let ox1 = push_num(&mut args, "ox1", f64::from(ox1_0));
        let oz1 = push_num(&mut args, "oz1", f64::from(oz1_0));
        let oxl = push_num(&mut args, "oxl", f64::from(oxl_0));
        let ozl = push_num(&mut args, "ozl", f64::from(ozl_0));
        let oxr = push_num(&mut args, "oxr", f64::from(oxr_0));
        let ozr = push_num(&mut args, "ozr", f64::from(ozr_0));

        let q0 = push_quat(&mut args, "q0", rots.0);
        let q1 = push_quat(&mut args, "q1", rots.1);
        let q2 = push_quat(&mut args, "q2", rots.2);
        let q3 = push_quat(&mut args, "q3", rots.3);
        let q4 = push_quat(&mut args, "q4", rots.4);
        let q5 = push_quat(&mut args, "q5", rots.5);

        let (lx0, ly0, lz0) = loc;
        let lx = push_num(&mut args, "lx", f64::from(lx0));
        let ly = push_num(&mut args, "ly", f64::from(ly0));
        let lz = push_num(&mut args, "lz", f64::from(lz0));

        let (obj_t, obj_r, obj_s) = obj;
        let (tx0, ty0, tz0) = obj_t;
        let tx = push_num(&mut args, "tx", f64::from(tx0));
        let ty = push_num(&mut args, "ty", f64::from(ty0));
        let tz = push_num(&mut args, "tz", f64::from(tz0));
        let (rx0, ry0, rz0) = obj_r;
        let rx = push_num(&mut args, "rx", f64::from(rx0));
        let ry = push_num(&mut args, "ry", f64::from(ry0));
        let rz = push_num(&mut args, "rz", f64::from(rz0));
        let (sx0, sy0, sz0) = obj_s;
        let sx = push_num(&mut args, "sx", f64::from(sx0));
        let sy = push_num(&mut args, "sy", f64::from(sy0));
        let sz = push_num(&mut args, "sz", f64::from(sz0));

        let (cx0, cy0, cz0) = child;
        let cx = push_num(&mut args, "cx", f64::from(cx0));
        let cy = push_num(&mut args, "cy", f64::from(cy0));
        let cz = push_num(&mut args, "cz", f64::from(cz0));

        let _ = run_blood(&sb, session, FK_PBT_SCRIPT, true, &args, PROP);
        let rows = rpc_ok(
            &sb,
            session,
            "scene.object_inspect",
            json!({"objects": ["Rig", "Child"], "frames": [1], "bones": true}),
            PROP,
        );
        let f = frame_row(&rows, 1);
        let rig_row = find_object(&f["objects"], "Rig");

        let names = ["Root", "Spine", "Left", "Right", "LeftTip", "RightTip"];
        let parents = [-1_i32, 0, 1, 1, 2, 3];
        let spine_head = [hx + ox1, hy + 1.0, hz + oz1];
        let left_head = [
            spine_head[0] + oxl,
            spine_head[1] + 0.8,
            spine_head[2] + ozl,
        ];
        let right_head = [
            spine_head[0] + oxr,
            spine_head[1] + 0.8,
            spine_head[2] + ozr,
        ];
        let heads = [
            [hx, hy, hz],
            spine_head,
            left_head,
            right_head,
            [left_head[0], left_head[1] + 0.6, left_head[2]],
            [right_head[0], right_head[1] + 0.7, right_head[2]],
        ];
        let lengths = [1.0, 0.8, 0.6, 0.7, 0.5, 0.5];
        let rests = plus_y_rests(&heads);
        let zero = [0.0, 0.0, 0.0];
        let locals = vec![
            local_from_quat(q0, zero),
            local_from_quat(q1, zero),
            local_from_quat(q2, [lx, ly, lz]),
            local_from_quat(q3, zero),
            local_from_quat(q4, zero),
            local_from_quat(q5, zero),
        ];
        let root_world = local_trs_dmat4([tx, ty, tz], [rx, ry, rz], [sx, sy, sz]);
        let poses = solve_fk(&parents, &rests, &locals, root_world);
        for (i, name) in names.iter().enumerate() {
            assert_pose_bone(PROP, rig_row, name, &poses[i], lengths[i], 3e-3);
        }

        let child_expected = poses[2] * DMat4::from_translation(DVec3::new(cx, cy, cz));
        let got_child = object_matrix(PROP, &f["objects"], "Child");
        dmat4_near(PROP, "Child matrix_world", &got_child, &child_expected, 3e-3);
        let want_child = child_expected.w_axis.truncate();
        let got_child_loc = json_vec3(&find_object(&f["objects"], "Child")["location"]);
        vec3_near(
            PROP,
            "Child location",
            got_child_loc,
            [want_child.x, want_child.y, want_child.z],
            3e-3,
        );

        let left_bone = find_bone(rig_row, "Left");
        let got_left_head = json_vec3(&left_bone["head"]);
        let got_left_tail = json_vec3(&left_bone["tail"]);
        let want_len = poses[2]
            .transform_vector3(DVec3::new(0.0, 0.6, 0.0))
            .length();
        near(
            PROP,
            "Left scaled world tail length",
            dist3(got_left_head, got_left_tail),
            want_len,
            3e-3,
        );

        let authored = [cx, cy, cz];
        let shift = dist3(
            [want_child.x, want_child.y, want_child.z],
            authored,
        );
        if shift > 0.05 {
            assert!(
                dist3(got_child_loc, authored) > 0.01,
                "{PROP}: bone-parented child stayed at authored translation {authored:?}"
            );
        }
    })
    .check();
}

#[test]
fn t08d_s05_armature_object_trs_bone_parented_mesh_camera_light() {
    const PROP: &str = "P-BB-08D-S05-3";
    let sb = Sandbox::new("t08-s05-3").expect("sandbox");
    let session = "s";
    let _ = write_rig_seed_glb(&sb, "rig_seed.glb");
    let seed = sb.path("rig_seed.glb").to_string_lossy().into_owned();
    let args = vec![arg_s("seed", &seed)];
    let _ = run_blood(&sb, session, FK_OBJ_SCRIPT, true, &args, PROP);
    let rows = rpc_ok(
        &sb,
        session,
        "scene.object_inspect",
        json!({
            "objects": ["Rig", "MeshChild", "CamChild", "Light", "FreeChild"],
            "frames": [1, 5],
            "bones": true
        }),
        PROP,
    );

    let m_obj = local_trs_dmat4([1.2, -0.8, 0.4], [0.35, -0.5, 0.9], [1.25, 0.85, 1.4]);
    let names = ["Root", "Spine", "Left", "Right"];
    let parents = [-1_i32, 0, 1, 1];
    let heads = [
        [0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [-0.6, 2.1, 0.0],
        [0.7, 1.9, 0.2],
    ];
    let lengths = [1.0; 4];
    let rests = plus_y_rests(&heads);
    let q_spine = [0.0, 0.0, 0.2164396, 0.9762960];
    let q_left = [0.2588190, 0.0, 0.0, 0.9659258];
    let q_right = [0.0, 0.0, -0.3420201, 0.9396926];
    let rest_locals = vec![DMat4::IDENTITY; 4];
    let pose_locals = vec![
        DMat4::IDENTITY,
        local_from(q_spine, [0.0, 0.0, 0.0]),
        local_from(q_left, [0.0, 0.0, 0.0]),
        local_from(q_right, [0.0, 0.0, 0.0]),
    ];
    let poses_rest = solve_fk(&parents, &rests, &rest_locals, m_obj);
    let poses_pose = solve_fk(&parents, &rests, &pose_locals, m_obj);

    for (frame, poses) in [(1_i64, &poses_rest), (5_i64, &poses_pose)] {
        let f = frame_row(&rows, frame);
        let rig_row = find_object(&f["objects"], "Rig");
        for (i, name) in names.iter().enumerate() {
            assert_pose_bone(PROP, rig_row, name, &poses[i], lengths[i], 2e-3);
        }
        let got_rig = object_matrix(PROP, &f["objects"], "Rig");
        dmat4_near(PROP, &format!("frame {frame} Rig world"), &got_rig, &m_obj, 2e-3);

        let mesh_expected = poses[2] * DMat4::from_translation(DVec3::new(0.15, -0.2, 0.3));
        let got_mesh = object_matrix(PROP, &f["objects"], "MeshChild");
        dmat4_near(
            PROP,
            &format!("frame {frame} MeshChild world"),
            &got_mesh,
            &mesh_expected,
            2e-3,
        );

        let light_expected = (poses[1] * DMat4::from_translation(DVec3::new(-0.3, 0.2, 0.1)))
            .w_axis
            .truncate();
        let got_light = object_matrix(PROP, &f["objects"], "Light");
        let got_light_t = got_light.w_axis.truncate();
        vec3_near(
            PROP,
            &format!("frame {frame} Light matrix translation"),
            [got_light_t.x, got_light_t.y, got_light_t.z],
            [light_expected.x, light_expected.y, light_expected.z],
            2e-3,
        );
        let light_loc = json_vec3(&find_object(&f["objects"], "Light")["location"]);
        vec3_near(
            PROP,
            &format!("frame {frame} Light location"),
            light_loc,
            [light_expected.x, light_expected.y, light_expected.z],
            2e-3,
        );

        let free_expected = DMat4::from_translation(DVec3::new(0.15, -0.2, 0.3));
        let got_free = object_matrix(PROP, &f["objects"], "FreeChild");
        dmat4_near(
            PROP,
            &format!("frame {frame} FreeChild unparented world"),
            &got_free,
            &free_expected,
            2e-3,
        );

        if frame == 5 {
            let got_mesh_loc = json_vec3(&find_object(&f["objects"], "MeshChild")["location"]);
            assert!(
                dist3(got_mesh_loc, light_loc) > 0.05,
                "{PROP}: bone-parented anchors too close: mesh {got_mesh_loc:?}, light {light_loc:?}"
            );
        }
    }

    let overview = rpc_ok(&sb, session, "scene.inspect", json!({}), PROP);
    let forest = bone_parent_forest(&overview, "Rig");
    assert_eq!(forest.len(), 3, "{PROP}: bone parent forest {forest:?}");
    for (bone, want) in [
        ("Left", "MeshChild"),
        ("Right", "CamChild"),
        ("Spine", "Light"),
    ] {
        let kids = forest.get(bone).cloned().unwrap_or_default();
        assert_eq!(kids.len(), 1, "{PROP}: bone {bone} children {kids:?}");
        assert_eq!(kids[0], want, "{PROP}: bone {bone} child");
    }
    if let Some(entries) = overview.get("parents").and_then(Value::as_array) {
        for entry in entries {
            if let Some(kids) = entry.get("children").and_then(Value::as_array) {
                assert!(
                    !kids.iter().any(|k| k.as_str() == Some("FreeChild")),
                    "{PROP}: unparented FreeChild still under object parent: {entry}"
                );
            }
        }
    }
}

#[test]
#[ignore = "known-bug: crates/ba-core/src/blend_bridge/constraints.rs:84 — camera objects are skipped by constraint evaluation, so a bone-parented camera does not follow its bone"]
fn t08d_s05_camera_bone_parent_follows_bone() {
    const PROP: &str = "P-BB-08D-S05-3";
    let sb = Sandbox::new("t08-s05-3-cam").expect("sandbox");
    let session = "s";
    let _ = write_rig_seed_glb(&sb, "rig_seed.glb");
    let seed = sb.path("rig_seed.glb").to_string_lossy().into_owned();
    let args = vec![arg_s("seed", &seed)];
    let _ = run_blood(&sb, session, FK_OBJ_SCRIPT, true, &args, PROP);
    let rows = rpc_ok(
        &sb,
        session,
        "scene.object_inspect",
        json!({"objects": ["Rig", "CamChild"], "frames": [1, 5], "bones": true}),
        PROP,
    );

    let m_obj = local_trs_dmat4([1.2, -0.8, 0.4], [0.35, -0.5, 0.9], [1.25, 0.85, 1.4]);
    let parents = [-1_i32, 0, 1, 1];
    let heads = [
        [0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [-0.6, 2.1, 0.0],
        [0.7, 1.9, 0.2],
    ];
    let rests = plus_y_rests(&heads);
    let q_spine = [0.0, 0.0, 0.2164396, 0.9762960];
    let q_left = [0.2588190, 0.0, 0.0, 0.9659258];
    let q_right = [0.0, 0.0, -0.3420201, 0.9396926];
    let rest_locals = vec![DMat4::IDENTITY; 4];
    let pose_locals = vec![
        DMat4::IDENTITY,
        local_from(q_spine, [0.0, 0.0, 0.0]),
        local_from(q_left, [0.0, 0.0, 0.0]),
        local_from(q_right, [0.0, 0.0, 0.0]),
    ];
    let poses_rest = solve_fk(&parents, &rests, &rest_locals, m_obj);
    let poses_pose = solve_fk(&parents, &rests, &pose_locals, m_obj);
    for (frame, poses) in [(1_i64, &poses_rest), (5_i64, &poses_pose)] {
        let f = frame_row(&rows, frame);
        let cam_expected = (poses[3] * DMat4::from_translation(DVec3::new(0.2, 0.1, 0.4)))
            .w_axis
            .truncate();
        let got_cam = object_matrix(PROP, &f["objects"], "CamChild");
        let got_cam_t = got_cam.w_axis.truncate();
        vec3_near(
            PROP,
            &format!("frame {frame} CamChild matrix translation"),
            [got_cam_t.x, got_cam_t.y, got_cam_t.z],
            [cam_expected.x, cam_expected.y, cam_expected.z],
            2e-3,
        );
        let cam_loc = json_vec3(&find_object(&f["objects"], "CamChild")["location"]);
        vec3_near(
            PROP,
            &format!("frame {frame} CamChild location"),
            cam_loc,
            [cam_expected.x, cam_expected.y, cam_expected.z],
            2e-3,
        );
    }
}

#[test]
fn t08d_s05_roll_non_axis_rest_orientation_oracle() {
    const PROP: &str = "P-BB-08D-S05-4";
    let sb = Sandbox::new("t08-s05-4").expect("sandbox");
    let session = "s";
    let _ = write_rig_seed_glb(&sb, "rig_seed.glb");
    let seed = sb.path("rig_seed.glb").to_string_lossy().into_owned();
    let args = vec![arg_s("seed", &seed)];
    let _ = run_blood(&sb, session, FK_ROLL_SCRIPT, true, &args, PROP);
    let rows = rpc_ok(
        &sb,
        session,
        "scene.object_inspect",
        json!({"objects": ["Rig", "RigZero"], "frames": [1, 7], "bones": true}),
        PROP,
    );

    let names = ["Root", "Mid", "Up", "Side"];
    let parents = [-1_i32, 0, 1, 2];
    let heads = [
        [0.2, -0.1, 0.3],
        [0.6, 0.5, 0.9],
        [1.4, 0.5, 0.9],
        [1.8, 0.8, 1.0],
    ];
    let tails = [
        [0.5, 0.4, 0.8],
        [1.4, 0.5, 0.9],
        [1.4, 0.5, 1.7],
        [1.8, 1.8, 1.0],
    ];
    let lengths: Vec<f64> = heads
        .iter()
        .zip(tails.iter())
        .map(|(h, t)| dist3(*h, *t))
        .collect();
    let q_root = [0.1736482, 0.0, 0.0, 0.9848078];
    let q_mid = [0.0, 0.0, 0.3007058, 0.9537169];
    let q_up = [0.2164396, 0.0, 0.0, 0.9762960];
    let q_side = [0.3420201, 0.0, 0.0, 0.9396926];
    let rest_locals = vec![DMat4::IDENTITY; 4];
    let pose_locals = vec![
        local_from(q_root, [0.0, 0.0, 0.0]),
        local_from(q_mid, [0.1, 0.2, -0.15]),
        local_from(q_up, [0.0, 0.0, 0.0]),
        local_from(q_side, [0.0, 0.0, 0.0]),
    ];

    let rigs: [(&str, [f64; 4]); 2] = [
        ("Rig", [0.7, -0.4, 1.1, FRAC_PI_2]),
        ("RigZero", [0.7, -0.4, 1.1, 0.0]),
    ];
    for (rig_name, rolls) in rigs {
        let rests: Vec<DMat4> = (0..4)
            .map(|i| rest_matrix(heads[i], tails[i], rolls[i]))
            .collect();
        let poses_rest = solve_fk(&parents, &rests, &rest_locals, DMat4::IDENTITY);
        let poses_pose = solve_fk(&parents, &rests, &pose_locals, DMat4::IDENTITY);

        let f1 = frame_row(&rows, 1);
        let rig1 = find_object(&f1["objects"], rig_name);
        for (i, name) in names.iter().enumerate() {
            assert_pose_bone(PROP, rig1, name, &poses_rest[i], lengths[i], 3e-3);
            let bone = find_bone(rig1, name);
            vec3_near(
                PROP,
                &format!("{rig_name}.{name} rest head"),
                json_vec3(&bone["head"]),
                heads[i],
                1.5e-3,
            );
            vec3_near(
                PROP,
                &format!("{rig_name}.{name} rest tail"),
                json_vec3(&bone["tail"]),
                tails[i],
                1.5e-3,
            );
        }

        let f7 = frame_row(&rows, 7);
        let rig7 = find_object(&f7["objects"], rig_name);
        for (i, name) in names.iter().enumerate() {
            assert_pose_bone(PROP, rig7, name, &poses_pose[i], lengths[i], 3e-3);
        }
        if rig_name == "Rig" {
            let mut locals_no_up = pose_locals.clone();
            locals_no_up[2] = DMat4::IDENTITY;
            let poses_no_up = solve_fk(&parents, &rests, &locals_no_up, DMat4::IDENTITY);
            let no_up_tail = poses_no_up[2].transform_point3(DVec3::new(0.0, lengths[2], 0.0));
            let got_up_tail = json_vec3(&find_bone(rig7, "Up")["tail"]);
            assert!(
                dist3(
                    got_up_tail,
                    [no_up_tail.x, no_up_tail.y, no_up_tail.z]
                ) > 0.2,
                "{PROP}: Up local-X rotation did not move its +Z bone tail: {got_up_tail:?} vs {no_up_tail:?}"
            );
        }
    }

    let f7 = frame_row(&rows, 7);
    let side_a = json_vec3(&find_bone(find_object(&f7["objects"], "Rig"), "Side")["tail"]);
    let side_b = json_vec3(&find_bone(find_object(&f7["objects"], "RigZero"), "Side")["tail"]);
    assert!(
        dist3(side_a, side_b) > 0.1,
        "{PROP}: roll did not change posed Side tail: {side_a:?} vs {side_b:?}"
    );

    let overview = rpc_ok(&sb, session, "scene.inspect", json!({}), PROP);
    for rig_name in ["Rig", "RigZero"] {
        assert_bone_names(
            PROP,
            &armature_bone_names(&overview, rig_name),
            &names,
            "bone_names hierarchy order",
        );
    }
}

#[test]
fn t08d_s05_armature_put_out_of_order_replace_and_error_matrix() {
    const PROP: &str = "P-BB-08D-S05-5";
    let sb = Sandbox::new("t08-s05-5").expect("sandbox");
    let session = "s";
    let _ = write_rig_seed_glb(&sb, "rig_seed.glb");
    let seed = sb.path("rig_seed.glb").to_string_lossy().into_owned();
    let args = vec![arg_s("seed", &seed)];
    let _ = run_blood(&sb, session, FK_PUT_FIRST_SCRIPT, true, &args, PROP);

    let overview = rpc_ok(&sb, session, "scene.inspect", json!({}), PROP);
    assert_bone_names(
        PROP,
        &armature_bone_names(&overview, "Rig"),
        &["Root", "Mid", "Tip", "Extra"],
        "depth-first order after out-of-order put",
    );

    let rows = rpc_ok(
        &sb,
        session,
        "scene.object_inspect",
        json!({"objects": ["Rig", "PutMark"], "frames": [1, 5], "bones": true}),
        PROP,
    );
    let names4 = ["Root", "Mid", "Tip", "Extra"];
    let parents4 = [-1_i32, 0, 1, 2];
    let heads4 = [
        [0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 2.0, 0.0],
        [0.0, 3.0, 0.0],
    ];
    let lengths4 = [1.0; 4];
    let rests4 = plus_y_rests(&heads4);
    let q_root60 = [0.0, 0.0, 0.5, 0.8660254];
    let rest_locals4 = vec![DMat4::IDENTITY; 4];
    let mut pose_locals4 = vec![DMat4::IDENTITY; 4];
    pose_locals4[0] = local_from(q_root60, [0.0, 0.0, 0.0]);
    let poses_rest4 = solve_fk(&parents4, &rests4, &rest_locals4, DMat4::IDENTITY);
    let poses_pose4 = solve_fk(&parents4, &rests4, &pose_locals4, DMat4::IDENTITY);
    for (frame, poses) in [(1_i64, &poses_rest4), (5_i64, &poses_pose4)] {
        let f = frame_row(&rows, frame);
        let rig_row = find_object(&f["objects"], "Rig");
        for (i, name) in names4.iter().enumerate() {
            assert_pose_bone(PROP, rig_row, name, &poses[i], lengths4[i], 1.5e-3);
        }
        let row_names: Vec<&str> = rig_row["bones"]
            .as_array()
            .map(|items| {
                items
                    .iter()
                    .filter_map(|b| b.get("name").and_then(Value::as_str))
                    .collect()
            })
            .unwrap_or_default();
        assert_eq!(
            row_names.as_slice(),
            names4.as_slice(),
            "{PROP}: frame {frame} bone row order"
        );
    }
    let f1 = frame_row(&rows, 1);
    let tip_head = poses_rest4[2].w_axis.truncate();
    let marker = object_matrix(PROP, &f1["objects"], "PutMark");
    dmat4_near(
        PROP,
        "PutMark Obj.bone Tip translation",
        &marker,
        &DMat4::from_translation(tip_head),
        1.5e-3,
    );

    let _ = run_blood(&sb, session, FK_PUT_REPLACE_SCRIPT, false, &[], PROP);
    let overview2 = rpc_ok(&sb, session, "scene.inspect", json!({}), PROP);
    assert_bone_names(
        PROP,
        &armature_bone_names(&overview2, "Rig"),
        &["Root", "Mid", "Tip"],
        "bone_names after replacement dropping Extra",
    );
    let rows2 = rpc_ok(
        &sb,
        session,
        "scene.object_inspect",
        json!({"objects": ["Rig"], "frames": [1, 5], "bones": true}),
        PROP,
    );
    let names3 = ["Root", "Mid", "Tip"];
    let parents3 = [-1_i32, 0, 1];
    let heads3 = [[0.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 2.0, 0.0]];
    let lengths3 = [1.0; 3];
    let rests3 = plus_y_rests(&heads3);
    let rest_locals3 = vec![DMat4::IDENTITY; 3];
    let mut pose_locals3 = vec![DMat4::IDENTITY; 3];
    pose_locals3[0] = local_from(q_root60, [0.0, 0.0, 0.0]);
    let poses_rest3 = solve_fk(&parents3, &rests3, &rest_locals3, DMat4::IDENTITY);
    let poses_pose3 = solve_fk(&parents3, &rests3, &pose_locals3, DMat4::IDENTITY);
    for (frame, poses) in [(1_i64, &poses_rest3), (5_i64, &poses_pose3)] {
        let f = frame_row(&rows2, frame);
        let rig_row = find_object(&f["objects"], "Rig");
        for (i, name) in names3.iter().enumerate() {
            assert_pose_bone(PROP, rig_row, name, &poses[i], lengths3[i], 1.5e-3);
        }
        let row_names: Vec<&str> = rig_row["bones"]
            .as_array()
            .map(|items| {
                items
                    .iter()
                    .filter_map(|b| b.get("name").and_then(Value::as_str))
                    .collect()
            })
            .unwrap_or_default();
        assert_eq!(
            row_names.as_slice(),
            names3.as_slice(),
            "{PROP}: frame {frame} bone row order after replacement"
        );
    }

    let _ = run_blood_err(&sb, session, FK_PUT_EXTRA_SCRIPT, false, &[], PROP);
    assert_daemon_alive(&sb, session, PROP);

    // Baseline run proves the shared negative-case script compiles and only
    // fails inside branches that select a failing case.
    let baseline_args = vec![arg_s("seed", &seed), arg_u("case", 99)];
    let _ = run_blood(&sb, session, FK_PUT_NEG_SCRIPT, true, &baseline_args, PROP);
    let baseline = rpc_ok(&sb, session, "scene.inspect", json!({}), PROP);
    assert_bone_names(
        PROP,
        &armature_bone_names(&baseline, "Rig"),
        &["Root"],
        "negative-case script baseline armature",
    );

    let cases: [(u32, &str); 12] = [
        (0, "duplicate bone names"),
        (1, "zero-length bone"),
        (2, "parent index out of range"),
        (3, "self-parent"),
        (4, "two-bone parent cycle"),
        (5, "armature_put on mesh target"),
        (6, "parent_bone to missing bone"),
        (7, "Obj.bone on missing bone"),
        (8, "key_bones frames not rising"),
        (9, "key_bones duplicate bone names"),
        (10, "key_bones missing bone name"),
        (11, "key_bones wrong quat count"),
    ];
    for (case, label) in cases {
        let case_args = vec![arg_s("seed", &seed), arg_u("case", case)];
        let _ = run_blood_err(&sb, session, FK_PUT_NEG_SCRIPT, true, &case_args, PROP);
        let after = rpc_ok(&sb, session, "scene.inspect", json!({}), PROP);
        if let Some(arms) = after.get("armatures").and_then(Value::as_array) {
            assert!(arms.len() <= 1, "{PROP}: {label}: armature count {arms:?}");
            for arm in arms {
                let bone_names: Vec<&str> = arm
                    .get("bone_names")
                    .and_then(Value::as_array)
                    .map(|items| items.iter().filter_map(Value::as_str).collect())
                    .unwrap_or_default();
                assert_eq!(
                    bone_names.as_slice(),
                    ["Root"].as_slice(),
                    "{PROP}: {label}: failed put left partial or corrupt armature {arm}"
                );
            }
        }
        reset_scene(&sb, session, PROP);
        let clean = rpc_ok(&sb, session, "scene.inspect", json!({}), PROP);
        let remaining = clean
            .get("armatures")
            .and_then(Value::as_array)
            .map_or(0, Vec::len);
        assert_eq!(remaining, 0, "{PROP}: {label}: reset left armatures");
    }
    assert_daemon_alive(&sb, session, PROP);
}
