use crate::common::{
    arg_f, arg_s, arg_u, dist3, find_bone, find_object, frame_row, json_num, json_vec3, near,
    rpc_err_code, rpc_ok, run_blood, run_blood_err, vec3_near, write_rig_seed_glb,
};
use ba_tear_bb::{Sandbox, bb_property};
use serde_json::{Value, json};
use std::f64::consts::{FRAC_PI_2, PI};
use tear_pbt::prelude::*;

// ---------------------------------------------------------------------------
// Local math helpers (black-box, no internal crates)
// ---------------------------------------------------------------------------

fn sub3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn cross3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn norm3(a: [f64; 3]) -> f64 {
    dot3(a, a).sqrt()
}

fn unit3(a: [f64; 3]) -> [f64; 3] {
    let n = norm3(a).max(1e-12);
    [a[0] / n, a[1] / n, a[2] / n]
}

fn finite3(a: [f64; 3]) -> bool {
    a.iter().all(|v| v.is_finite())
}

fn finite4(a: [f64; 4]) -> bool {
    a.iter().all(|v| v.is_finite())
}

fn dot4(a: [f64; 4], b: [f64; 4]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3]
}

fn quat4(value: &Value) -> [f64; 4] {
    let get = |i: usize| value.get(i).map_or(f64::NAN, json_num);
    [get(0), get(1), get(2), get(3)]
}

fn qnorm(q: [f64; 4]) -> [f64; 4] {
    let n = dot4(q, q).sqrt();
    let n = if n > 1e-12 { n } else { 1.0 };
    [q[0] / n, q[1] / n, q[2] / n, q[3] / n]
}

fn qmul(a: [f64; 4], b: [f64; 4]) -> [f64; 4] {
    let [ax, ay, az, aw] = a;
    let [bx, by, bz, bw] = b;
    [
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
        aw * bw - ax * bx - ay * by - az * bz,
    ]
}

fn qrot(q: [f64; 4], v: [f64; 3]) -> [f64; 3] {
    let q = qnorm(q);
    let qv = [q[0], q[1], q[2]];
    let w = q[3];
    let t = cross3(qv, v);
    let t = [2.0 * t[0], 2.0 * t[1], 2.0 * t[2]];
    let qv_x_t = cross3(qv, t);
    [
        v[0] + w * t[0] + qv_x_t[0],
        v[1] + w * t[1] + qv_x_t[1],
        v[2] + w * t[2] + qv_x_t[2],
    ]
}

fn bone_ht(rig: &Value, bone: &str) -> ([f64; 3], [f64; 3]) {
    let row = find_bone(rig, bone);
    (json_vec3(&row["head"]), json_vec3(&row["tail"]))
}

fn assert_bone_lengths(prop: &str, rig: &Value, bones: &[(&str, f64)], tol: f64) {
    for &(name, want) in bones {
        let (head, tail) = bone_ht(rig, name);
        assert!(
            finite3(head) && finite3(tail),
            "{prop}: bone {name} has non-finite endpoints: head={head:?} tail={tail:?}"
        );
        near(
            prop,
            &format!("bone length {name}"),
            dist3(head, tail),
            want,
            tol,
        );
    }
}

/// Projection of the intermediate-joint offset onto the pole-defined bend
/// direction rotated about the chain axis by the angle (radians). Returns
/// (alignment, |mid_perp|) where mid_perp is the component of the
/// intermediate joint offset perpendicular to root->target.
fn pole_bend_alignment(
    target_from_root: [f64; 3],
    pole_from_root: [f64; 3],
    mid_from_root: [f64; 3],
    angle: f64,
) -> (f64, f64) {
    let th = unit3(target_from_root);
    let proj = dot3(pole_from_root, th);
    let e0 = sub3(
        pole_from_root,
        [th[0] * proj, th[1] * proj, th[2] * proj],
    );
    let e0n = unit3(e0);
    let rot_axis = cross3(th, e0n);
    let c = angle.cos();
    let s = angle.sin();
    let e = [
        e0n[0] * c + rot_axis[0] * s,
        e0n[1] * c + rot_axis[1] * s,
        e0n[2] * c + rot_axis[2] * s,
    ];
    let mid_proj = dot3(mid_from_root, th);
    let mid_perp = sub3(
        mid_from_root,
        [th[0] * mid_proj, th[1] * mid_proj, th[2] * mid_proj],
    );
    (dot3(mid_perp, e), norm3(mid_perp))
}

// ---------------------------------------------------------------------------
// Full-body IK fixture and shared invariant checker
// ---------------------------------------------------------------------------

fn humanoid_joints() -> Vec<Value> {
    let rows: [(&str, Option<&str>, [f64; 3]); 19] = [
        ("pelvis", None, [0.0, 0.0, 0.9]),
        ("spine", Some("pelvis"), [0.0, 0.0, 0.15]),
        ("chest", Some("spine"), [0.0, 0.0, 0.18]),
        ("neck", Some("chest"), [0.0, 0.0, 0.12]),
        ("head", Some("neck"), [0.0, 0.0, 0.10]),
        ("l_upper_arm", Some("chest"), [0.18, 0.0, 0.12]),
        ("l_forearm", Some("l_upper_arm"), [0.25, 0.0, 0.0]),
        ("l_hand", Some("l_forearm"), [0.23, 0.0, 0.0]),
        ("r_upper_arm", Some("chest"), [-0.18, 0.0, 0.12]),
        ("r_forearm", Some("r_upper_arm"), [-0.25, 0.0, 0.0]),
        ("r_hand", Some("r_forearm"), [-0.23, 0.0, 0.0]),
        ("l_thigh", Some("pelvis"), [0.10, 0.0, 0.0]),
        ("l_shin", Some("l_thigh"), [0.0, 0.0, -0.42]),
        ("l_foot", Some("l_shin"), [0.0, 0.0, -0.40]),
        ("l_toe", Some("l_foot"), [0.0, 0.08, -0.03]),
        ("r_thigh", Some("pelvis"), [-0.10, 0.0, 0.0]),
        ("r_shin", Some("r_thigh"), [0.0, 0.0, -0.42]),
        ("r_foot", Some("r_shin"), [0.0, 0.0, -0.40]),
        ("r_toe", Some("r_foot"), [0.0, -0.08, -0.03]),
    ];
    rows.into_iter()
        .map(|(id, parent, pos)| {
            json!({
                "id": id,
                "parent": parent,
                "role": id,
                "local_pos": pos,
                "local_rot": [0.0, 0.0, 0.0, 1.0],
            })
        })
        .collect()
}

fn solved_joint<'a>(result: &'a Value, id: &str) -> &'a Value {
    result["joints"]
        .as_array()
        .and_then(|rows| rows.iter().find(|j| j["id"].as_str() == Some(id)))
        .unwrap_or_else(|| panic!("solved joint '{id}' missing"))
}

struct FullbodyCheck<'a> {
    prop: &'a str,
    joints_in: &'a [Value],
    result: &'a Value,
    pin_targets: &'a [(&'a str, [f64; 3])],
    floor_z: f64,
    pin_tol: f64,
    fk_tol: f64,
    support_tol: f64,
    check_floor: bool,
}

fn check_fullbody(c: &FullbodyCheck<'_>) {
    let prop = c.prop;
    let max_pin = json_num(&c.result["max_pin_error"]);
    assert!(
        max_pin.is_finite() && max_pin <= c.pin_tol,
        "{prop}: max_pin_error {max_pin} exceeds tolerance {}",
        c.pin_tol
    );
    let support = json_num(&c.result["support_distance"]);
    assert!(
        support.is_finite() && support <= c.support_tol,
        "{prop}: support_distance {support} exceeds tolerance {}",
        c.support_tol
    );
    assert!(
        c.result["solve_us"].as_u64().is_some(),
        "{prop}: solve_us missing from fullbody_ik result"
    );
    let com = json_vec3(&c.result["com"]);
    assert!(finite3(com), "{prop}: non-finite com {com:?}");
    let Some(out) = c.result["joints"].as_array() else {
        panic!("{prop}: joints array missing from fullbody_ik result");
    };
    assert_eq!(out.len(), c.joints_in.len(), "{prop}: joint count mismatch");

    let mut world_pos: Vec<[f64; 3]> = Vec::with_capacity(out.len());
    let mut world_rot: Vec<[f64; 4]> = Vec::with_capacity(out.len());
    for (i, (row_in, row_out)) in c.joints_in.iter().zip(out.iter()).enumerate() {
        assert_eq!(
            row_out["id"].as_str(),
            row_in["id"].as_str(),
            "{prop}: joint id order mismatch at {i}"
        );
        let local_pos = json_vec3(&row_out["local_pos"]);
        let local_rot_raw = quat4(&row_out["local_rot"]);
        let wp = json_vec3(&row_out["world_pos"]);
        let world_rot_raw = quat4(&row_out["world_rot"]);
        assert!(
            finite3(local_pos)
                && finite4(local_rot_raw)
                && finite3(wp)
                && finite4(world_rot_raw),
            "{prop}: non-finite transform at joint {i}"
        );
        let lr = qnorm(local_rot_raw);
        let wr = qnorm(world_rot_raw);
        near(
            prop,
            &format!("joint {i} local_rot unit norm"),
            dot4(local_rot_raw, local_rot_raw).sqrt(),
            1.0,
            1e-3,
        );
        near(
            prop,
            &format!("joint {i} world_rot unit norm"),
            dot4(world_rot_raw, world_rot_raw).sqrt(),
            1.0,
            1e-3,
        );

        match row_in["parent"].as_str() {
            None => {
                for axis in 0..3 {
                    near(
                        prop,
                        &format!("root joint {i} pos[{axis}]"),
                        wp[axis],
                        local_pos[axis],
                        c.fk_tol,
                    );
                }
                let mut q = lr;
                if dot4(q, wr) < 0.0 {
                    q = [-q[0], -q[1], -q[2], -q[3]];
                }
                for axis in 0..4 {
                    near(
                        prop,
                        &format!("root joint {i} rot[{axis}]"),
                        wr[axis],
                        q[axis],
                        c.fk_tol,
                    );
                }
            }
            Some(parent_id) => {
                let Some(pi) = c.joints_in[..i]
                    .iter()
                    .position(|j| j["id"].as_str() == Some(parent_id))
                else {
                    panic!("{prop}: parent '{parent_id}' of joint {i} not found before child");
                };
                let off = qrot(world_rot[pi], local_pos);
                let want_pos = [
                    world_pos[pi][0] + off[0],
                    world_pos[pi][1] + off[1],
                    world_pos[pi][2] + off[2],
                ];
                for axis in 0..3 {
                    near(
                        prop,
                        &format!("joint {i} FK pos[{axis}]"),
                        wp[axis],
                        want_pos[axis],
                        c.fk_tol,
                    );
                }
                let want_q = qnorm(qmul(world_rot[pi], lr));
                let mut q = want_q;
                if dot4(q, wr) < 0.0 {
                    q = [-q[0], -q[1], -q[2], -q[3]];
                }
                for axis in 0..4 {
                    near(
                        prop,
                        &format!("joint {i} FK rot[{axis}]"),
                        wr[axis],
                        q[axis],
                        c.fk_tol,
                    );
                }
            }
        }
        if c.check_floor {
            assert!(
                wp[2] >= c.floor_z - 2e-3,
                "{prop}: joint {i} penetrates floor: z={} < floor_z={}",
                wp[2],
                c.floor_z
            );
        }
        world_pos.push(wp);
        world_rot.push(wr);
    }

    for &(joint_id, target) in c.pin_targets {
        let Some(idx) = c
            .joints_in
            .iter()
            .position(|j| j["id"].as_str() == Some(joint_id))
        else {
            panic!("{prop}: pinned joint '{joint_id}' not found");
        };
        let wp = world_pos[idx];
        near(prop, &format!("pin {joint_id} x"), wp[0], target[0], c.pin_tol);
        near(prop, &format!("pin {joint_id} y"), wp[1], target[1], c.pin_tol);
        near(prop, &format!("pin {joint_id} z"), wp[2], c.floor_z, c.pin_tol);
    }
}

// ---------------------------------------------------------------------------
// Constant Blood scripts (compiled once per test)
// ---------------------------------------------------------------------------

const POLE_SCRIPT: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku, baku.BakuExt } fails { baku.BaError } {
    let seed = baku.arg_str("seed", "rig_seed.glb")
    let tx = baku.arg_f32("tx", 0.5)
    let ty = baku.arg_f32("ty", 1.5)
    let tz = baku.arg_f32("tz", 0.0)
    let px = baku.arg_f32("px", 2.0)
    let py = baku.arg_f32("py", 1.0)
    let pz = baku.arg_f32("pz", 0.0)
    let pa = baku.arg_f32("pa", 0.0)
    let it = baku.arg_u32("it", 160u32)
    let _ = s.import_glb(seed)?
    let rig = s.object("Rig")?
    // Pre-bent unit-length 3-bone chain (0.28^2 + 0.96^2 = 1.0); a strictly
    // collinear rest chain is a singularity in Blender 5.3's SDLS pole IK.
    s.armature_put(rig, [
        baku.BoneDef { name: "Root", parent: baku.BONE_ROOT, head: [0.0, 0.0, 0.0], tail: [0.28, 0.96, 0.0], roll: 0.0 },
        baku.BoneDef { name: "Mid", parent: 0i32, head: [0.28, 0.96, 0.0], tail: [0.28, 1.96, 0.0], roll: 0.0 },
        baku.BoneDef { name: "Tip", parent: 1i32, head: [0.28, 1.96, 0.0], tail: [0.0, 2.92, 0.0], roll: 0.0 }
    ])?
    let target = s.box("Target", 0.1, 0.1, 0.1)?.at(tx, ty, tz)?
    let pole = s.box("Pole", 0.1, 0.1, 0.1)?.at(px, py, pz)?
    rig.add_ik_pole("Tip", target, pole, pa, 3u32, it)?
}
"#;

const PREBENT_POLE_SCRIPT: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku, baku.BakuExt } fails { baku.BaError } {
    let seed = baku.arg_str("seed", "rig_seed.glb")
    let tx = baku.arg_f32("tx", 0.0)
    let ty = baku.arg_f32("ty", 1.5)
    let tz = baku.arg_f32("tz", 0.0)
    let px = baku.arg_f32("px", 2.0)
    let py = baku.arg_f32("py", 0.75)
    let pz = baku.arg_f32("pz", 0.0)
    let pa = baku.arg_f32("pa", 0.0)
    let it = baku.arg_u32("it", 160u32)
    let _ = s.import_glb(seed)?
    let rig = s.object("Rig")?
    s.armature_put(rig, [
        baku.BoneDef { name: "Root", parent: baku.BONE_ROOT, head: [0.0, 0.0, 0.0], tail: [0.28, 0.96, 0.0], roll: 0.0 },
        baku.BoneDef { name: "Tip", parent: 0i32, head: [0.28, 0.96, 0.0], tail: [0.0, 1.92, 0.0], roll: 0.0 }
    ])?
    let target = s.box("Target", 0.1, 0.1, 0.1)?.at(tx, ty, tz)?
    let pole = s.box("Pole", 0.1, 0.1, 0.1)?.at(px, py, pz)?
    rig.add_ik_pole("Tip", target, pole, pa, 2u32, it)?
}
"#;

const CHAIN_CLAMP_SCRIPT: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku, baku.BakuExt } fails { baku.BaError } {
    let seed = baku.arg_str("seed", "rig_seed.glb")
    let tx = baku.arg_f32("tx", 1.0)
    let ty = baku.arg_f32("ty", 3.2)
    let tz = baku.arg_f32("tz", 0.5)
    let bx = baku.arg_f32("bx", 0.05)
    let by = baku.arg_f32("by", 0.02)
    let bz = baku.arg_f32("bz", 0.0)
    let _ = s.import_glb(seed)?
    let rig = s.object("Rig")?
    let rig_b = rig.duplicate("RigB")?
    let rig_c = rig.duplicate("RigC")?
    s.armature_put(rig, [
        baku.BoneDef { name: "Root", parent: baku.BONE_ROOT, head: [0.0, 0.0, 0.0], tail: [0.0, 1.0, 0.0], roll: 0.0 },
        baku.BoneDef { name: "A1", parent: 0i32, head: [0.0, 1.0, 0.0], tail: [0.0, 2.0, 0.0], roll: 0.0 },
        baku.BoneDef { name: "A2", parent: 1i32, head: [0.0, 2.0, 0.0], tail: [0.0, 3.0, 0.0], roll: 0.0 },
        baku.BoneDef { name: "A3", parent: 2i32, head: [0.0, 3.0, 0.0], tail: [0.0, 4.0, 0.0], roll: 0.0 }
    ])?
    let target = s.box("TargetA", 0.1, 0.1, 0.1)?.at(tx, ty, tz)?
    rig.add_ik("A3", target, 2u32, 160u32)?
    s.armature_put(rig_b, [
        baku.BoneDef { name: "R", parent: baku.BONE_ROOT, head: [0.0, 0.0, 0.0], tail: [0.0, 2.0, 0.0], roll: 0.0 },
        baku.BoneDef { name: "E", parent: 0i32, head: [0.0, 2.0, 0.0], tail: [0.0, 2.5, 0.0], roll: 0.0 }
    ])?
    s.armature_put(rig_c, [
        baku.BoneDef { name: "R", parent: baku.BONE_ROOT, head: [0.0, 0.0, 0.0], tail: [0.0, 2.0, 0.0], roll: 0.0 },
        baku.BoneDef { name: "E", parent: 0i32, head: [0.0, 2.0, 0.0], tail: [0.0, 2.5, 0.0], roll: 0.0 }
    ])?
    s.solve_fullbody_ik(rig_b, 5u32, "E", 2u32, [bx, by, bz], 200u32)?
    s.solve_fullbody_ik(rig_c, 5u32, "E", 2u32, [10.0, 1.0, 0.0], 200u32)?
}
"#;

const PBT_POLE_SCRIPT: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku, baku.BakuExt } fails { baku.BaError } {
    let seed = baku.arg_str("seed", "rig_seed.glb")
    let tx = baku.arg_f32("tx", 0.0)
    let ty = baku.arg_f32("ty", 2.5)
    let tz = baku.arg_f32("tz", 0.0)
    let px = baku.arg_f32("px", 2.0)
    let py = baku.arg_f32("py", 0.5)
    let pz = baku.arg_f32("pz", 0.0)
    let ch = baku.arg_u32("ch", 2u32)
    let it = baku.arg_u32("it", 120u32)
    let _ = s.import_glb(seed)?
    let rig = s.object("Rig")?
    // Pre-bend A2/A3 (unit length: 0.28^2 + 0.96^2 = 1.0) so both ch=2 and ch=3
    // start off the Blender 5.3 collinear SDLS pole singularity while keeping
    // Root and A1 strictly along +Y for ancestor-isolation checks.
    s.armature_put(rig, [
        baku.BoneDef { name: "Root", parent: baku.BONE_ROOT, head: [0.0, 0.0, 0.0], tail: [0.0, 1.0, 0.0], roll: 0.0 },
        baku.BoneDef { name: "A1", parent: 0i32, head: [0.0, 1.0, 0.0], tail: [0.0, 2.0, 0.0], roll: 0.0 },
        baku.BoneDef { name: "A2", parent: 1i32, head: [0.0, 2.0, 0.0], tail: [0.28, 2.96, 0.0], roll: 0.0 },
        baku.BoneDef { name: "A3", parent: 2i32, head: [0.28, 2.96, 0.0], tail: [0.0, 3.92, 0.0], roll: 0.0 }
    ])?
    let target = s.box("Target", 0.1, 0.1, 0.1)?.at(tx, ty, tz)?
    let pole = s.box("Pole", 0.1, 0.1, 0.1)?.at(px, py, pz)?
    rig.add_ik_pole("A3", target, pole, 0.0, ch, it)?
}
"#;

const PBT_CHAIN_SCRIPT: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku, baku.BakuExt } fails { baku.BaError } {
    let seed = baku.arg_str("seed", "rig_seed.glb")
    let tx = baku.arg_f32("tx", 0.0)
    let ty = baku.arg_f32("ty", 2.5)
    let tz = baku.arg_f32("tz", 0.0)
    let ch = baku.arg_u32("ch", 2u32)
    let it = baku.arg_u32("it", 120u32)
    let _ = s.import_glb(seed)?
    let rig = s.object("Rig")?
    s.armature_put(rig, [
        baku.BoneDef { name: "Root", parent: baku.BONE_ROOT, head: [0.0, 0.0, 0.0], tail: [0.0, 1.0, 0.0], roll: 0.0 },
        baku.BoneDef { name: "A1", parent: 0i32, head: [0.0, 1.0, 0.0], tail: [0.0, 2.0, 0.0], roll: 0.0 },
        baku.BoneDef { name: "A2", parent: 1i32, head: [0.0, 2.0, 0.0], tail: [0.0, 3.0, 0.0], roll: 0.0 },
        baku.BoneDef { name: "A3", parent: 2i32, head: [0.0, 3.0, 0.0], tail: [0.0, 4.0, 0.0], roll: 0.0 }
    ])?
    let target = s.box("Target", 0.1, 0.1, 0.1)?.at(tx, ty, tz)?
    rig.add_ik("A3", target, ch, it)?
}
"#;

const VALIDATION_SETUP_SCRIPT: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku, baku.BakuExt } fails { baku.BaError } {
    let seed = baku.arg_str("seed", "rig_seed.glb")
    let _ = s.import_glb(seed)?
    let rig = s.object("Rig")?
    s.armature_put(rig, [
        baku.BoneDef { name: "Root", parent: baku.BONE_ROOT, head: [0.0, 0.0, 0.0], tail: [0.0, 1.0, 0.0], roll: 0.0 },
        baku.BoneDef { name: "Mid", parent: 0i32, head: [0.0, 1.0, 0.0], tail: [0.0, 2.0, 0.0], roll: 0.0 },
        baku.BoneDef { name: "Tip", parent: 1i32, head: [0.0, 2.0, 0.0], tail: [0.0, 3.0, 0.0], roll: 0.0 }
    ])?
    let _ = s.box("Target", 0.1, 0.1, 0.1)?.at(0.5, 1.5, 0.0)?
    let _ = s.box("Pole", 0.1, 0.1, 0.1)?.at(2.0, 1.0, 0.0)?
}
"#;

const VALIDATION_SCRIPT: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku, baku.BakuExt } fails { baku.BaError } {
    let case = baku.arg_u32("case", 0u32)
    let rig = s.object("Rig")?
    let target = s.object("Target")?
    let pole = s.object("Pole")?
    if case == 0u32 {
        rig.add_ik("Tip", target, 256u32, 150u32)?
    }
    if case == 1u32 {
        rig.add_ik("Tip", target, 3u32, 10001u32)?
    }
    if case == 2u32 {
        rig.add_ik("Nope", target, 3u32, 150u32)?
    }
    if case == 3u32 {
        rig.add_ik_pole("Tip", target, pole, 0.0, 256u32, 150u32)?
    }
    if case == 4u32 {
        s.solve_fullbody_ik(rig, 5u32, "Tip", 0u32, [0.5, 1.5, 0.0], 100u32)?
    }
}
"#;

// ---------------------------------------------------------------------------
// P-BB-08D-S08-1: pole plane alignment, pole flip, pole_angle rotation
// ---------------------------------------------------------------------------

#[test]
fn t08d_s08_ik_pole_plane_flip_and_angle() {
    const PROP: &str = "P-BB-08D-S08-1";
    let sb = Sandbox::new("t08-s08-1").expect("sandbox");
    let session = "s";
    let seed = write_rig_seed_glb(&sb, "rig_seed.glb");
    let seed_s = seed.to_string_lossy().into_owned();
    let target = [0.5, 1.5, 0.0];
    let lengths = [("Root", 1.0), ("Mid", 1.0), ("Tip", 1.0)];

    let evaluate = |px: f64, pa: f64| -> Value {
        let args = [
            arg_s("seed", &seed_s),
            arg_f("tx", target[0]),
            arg_f("ty", target[1]),
            arg_f("tz", target[2]),
            arg_f("px", px),
            arg_f("py", 1.0),
            arg_f("pz", 0.0),
            arg_f("pa", pa),
            arg_u("it", 160),
        ];
        let _ = run_blood(&sb, session, POLE_SCRIPT, true, &args, PROP);
        let res = rpc_ok(
            &sb,
            session,
            "scene.object_inspect",
            json!({"objects": ["Rig"], "frames": [1], "bones": true}),
            PROP,
        );
        find_object(&frame_row(&res, 1)["objects"], "Rig").clone()
    };

    // Pole +X, angle 0: bends toward the pole.
    let rig_plus = evaluate(2.0, 0.0);
    assert_bone_lengths(PROP, &rig_plus, &lengths, 2e-3);
    let (root_head, root_tail) = bone_ht(&rig_plus, "Root");
    let (mid_head_plus, mid_tail_plus) = bone_ht(&rig_plus, "Mid");
    let (_, tip_tail_plus) = bone_ht(&rig_plus, "Tip");
    vec3_near(PROP, "Root head fixed", root_head, [0.0, 0.0, 0.0], 2e-3);
    near(
        PROP,
        "Root/Mid connected joint",
        dist3(root_tail, mid_head_plus),
        0.0,
        2e-3,
    );
    near(
        PROP,
        "pole +X target reach",
        dist3(tip_tail_plus, target),
        0.0,
        0.07,
    );
    let pole_plus = [2.0, 1.0, 0.0];
    let target_vec = sub3(target, root_head);
    let (align_plus, perp_plus) = pole_bend_alignment(
        target_vec,
        sub3(pole_plus, root_head),
        sub3(mid_tail_plus, root_head),
        0.0,
    );
    assert!(
        perp_plus > 0.1,
        "{PROP}: pole +X chain barely bent: perp={perp_plus}"
    );
    assert!(
        align_plus > 0.5 * perp_plus,
        "{PROP}: pole +X mid joint not on pole side: align={align_plus}, perp={perp_plus}"
    );
    assert!(
        mid_tail_plus[0] > 0.1,
        "{PROP}: pole +X mid joint x={} not positive",
        mid_tail_plus[0]
    );

    // Pole -X, angle 0: mid joint flips to the opposite side.
    let rig_minus = evaluate(-2.0, 0.0);
    assert_bone_lengths(PROP, &rig_minus, &lengths, 2e-3);
    let (_, mid_tail_minus) = bone_ht(&rig_minus, "Mid");
    let (_, tip_tail_minus) = bone_ht(&rig_minus, "Tip");
    near(
        PROP,
        "pole -X target reach",
        dist3(tip_tail_minus, target),
        0.0,
        0.07,
    );
    let pole_minus = [-2.0, 1.0, 0.0];
    let (align_minus, perp_minus) = pole_bend_alignment(
        target_vec,
        sub3(pole_minus, root_head),
        sub3(mid_tail_minus, root_head),
        0.0,
    );
    assert!(
        perp_minus > 0.1 && align_minus > 0.5 * perp_minus,
        "{PROP}: pole -X mid joint not on -X pole side: align={align_minus}, perp={perp_minus}"
    );
    assert!(
        mid_tail_minus[0] < -0.1,
        "{PROP}: pole -X mid joint x={} not negative",
        mid_tail_minus[0]
    );
    assert!(
        mid_tail_plus[0] - mid_tail_minus[0] > 0.3,
        "{PROP}: flipping pole did not flip mid joint: +X {mid_tail_plus:?}, -X {mid_tail_minus:?}"
    );

    // pole_angle = PI bends away from the +X pole.
    let rig_pi = evaluate(2.0, PI);
    assert_bone_lengths(PROP, &rig_pi, &lengths, 2e-3);
    let (_, mid_tail_pi) = bone_ht(&rig_pi, "Mid");
    let (_, tip_tail_pi) = bone_ht(&rig_pi, "Tip");
    near(
        PROP,
        "pole angle PI target reach",
        dist3(tip_tail_pi, target),
        0.0,
        0.07,
    );
    let (align_pi, perp_pi) = pole_bend_alignment(
        target_vec,
        sub3(pole_plus, root_head),
        sub3(mid_tail_pi, root_head),
        0.0,
    );
    assert!(
        perp_pi > 0.1 && align_pi < -0.5 * perp_pi,
        "{PROP}: pole angle PI should bend opposite +X pole: align={align_pi}, perp={perp_pi}"
    );
    assert!(
        mid_tail_pi[0] < -0.05,
        "{PROP}: pole angle PI mid joint x={} should be negative",
        mid_tail_pi[0]
    );

    // pole_angle = +PI/2 rotates the bend plane out of XY into Z.
    let rig_p90 = evaluate(2.0, FRAC_PI_2);
    assert_bone_lengths(PROP, &rig_p90, &lengths, 2e-3);
    let (_, mid_tail_p90) = bone_ht(&rig_p90, "Mid");
    let (_, tip_tail_p90) = bone_ht(&rig_p90, "Tip");
    near(
        PROP,
        "pole angle +PI/2 target reach",
        dist3(tip_tail_p90, target),
        0.0,
        0.07,
    );
    let (align0_p90, perp_p90) = pole_bend_alignment(
        target_vec,
        sub3(pole_plus, root_head),
        sub3(mid_tail_p90, root_head),
        0.0,
    );
    let (rot_p90, _) = pole_bend_alignment(
        target_vec,
        sub3(pole_plus, root_head),
        sub3(mid_tail_p90, root_head),
        FRAC_PI_2,
    );
    assert!(
        perp_p90 > 0.1,
        "{PROP}: pole angle +PI/2 chain barely bent: perp={perp_p90}"
    );
    assert!(
        align0_p90.abs() < 0.25 * perp_p90,
        "{PROP}: +PI/2 bend still along original pole direction: {align0_p90} vs {perp_p90}"
    );
    assert!(
        rot_p90.abs() > 0.7 * perp_p90,
        "{PROP}: +PI/2 bend not rotated 90 degrees: {rot_p90} vs {perp_p90}"
    );
    assert!(
        mid_tail_p90[2].abs() > 0.15,
        "{PROP}: +PI/2 mid joint z={} not displaced",
        mid_tail_p90[2]
    );

    // pole_angle = -PI/2 bends to the opposite Z side of +PI/2.
    let rig_m90 = evaluate(2.0, -FRAC_PI_2);
    assert_bone_lengths(PROP, &rig_m90, &lengths, 2e-3);
    let (_, mid_tail_m90) = bone_ht(&rig_m90, "Mid");
    let (_, tip_tail_m90) = bone_ht(&rig_m90, "Tip");
    near(
        PROP,
        "pole angle -PI/2 target reach",
        dist3(tip_tail_m90, target),
        0.0,
        0.07,
    );
    assert!(
        mid_tail_m90[2].abs() > 0.15,
        "{PROP}: -PI/2 mid joint z={} not displaced",
        mid_tail_m90[2]
    );
    assert!(
        mid_tail_p90[2] * mid_tail_m90[2] < 0.0,
        "{PROP}: +PI/2 and -PI/2 should bend to opposite Z: {} vs {}",
        mid_tail_p90[2],
        mid_tail_m90[2]
    );
}

// ---------------------------------------------------------------------------
// P-BB-08D-S08-1B: pole on a genuinely pre-bent 2-bone chain
// ---------------------------------------------------------------------------

#[test]
fn t08d_s08_ik_pole_prebent_plane_flip_and_angle() {
    const PROP: &str = "P-BB-08D-S08-1B";
    let sb = Sandbox::new("t08-s08-prebent").expect("sandbox");
    let session = "s";
    let seed = write_rig_seed_glb(&sb, "rig_seed.glb");
    let seed_s = seed.to_string_lossy().into_owned();
    let target = [0.0, 1.5, 0.0];
    let lengths = [("Root", 1.0), ("Tip", 1.0)];

    let evaluate = |px: f64, pa: f64| -> Value {
        let args = [
            arg_s("seed", &seed_s),
            arg_f("tx", target[0]),
            arg_f("ty", target[1]),
            arg_f("tz", target[2]),
            arg_f("px", px),
            arg_f("py", 0.75),
            arg_f("pz", 0.0),
            arg_f("pa", pa),
            arg_u("it", 160),
        ];
        let _ = run_blood(&sb, session, PREBENT_POLE_SCRIPT, true, &args, PROP);
        let res = rpc_ok(
            &sb,
            session,
            "scene.object_inspect",
            json!({"objects": ["Rig"], "frames": [1], "bones": true}),
            PROP,
        );
        find_object(&frame_row(&res, 1)["objects"], "Rig").clone()
    };

    let pole_plus = [2.0, 0.75, 0.0];
    let pole_minus = [-2.0, 0.75, 0.0];

    // Pole +X, angle 0: pre-bent chain bends toward +X and reaches the target.
    let rig_plus = evaluate(2.0, 0.0);
    assert_bone_lengths(PROP, &rig_plus, &lengths, 2e-3);
    let (root_head, root_tail_plus) = bone_ht(&rig_plus, "Root");
    let (tip_head_plus, tip_tail_plus) = bone_ht(&rig_plus, "Tip");
    vec3_near(PROP, "Root head fixed", root_head, [0.0, 0.0, 0.0], 2e-3);
    near(
        PROP,
        "Root/Tip connected joint",
        dist3(root_tail_plus, tip_head_plus),
        0.0,
        2e-3,
    );
    assert!(
        finite3(root_tail_plus) && finite3(tip_tail_plus),
        "{PROP}: non-finite solved endpoints"
    );
    near(
        PROP,
        "pole +X target reach",
        dist3(tip_tail_plus, target),
        0.0,
        0.07,
    );
    let target_vec = sub3(target, root_head);
    let (align_plus, perp_plus) = pole_bend_alignment(
        target_vec,
        sub3(pole_plus, root_head),
        sub3(root_tail_plus, root_head),
        0.0,
    );
    assert!(
        perp_plus > 0.1,
        "{PROP}: pole +X chain barely bent: perp={perp_plus}"
    );
    assert!(
        align_plus > 0.5 * perp_plus,
        "{PROP}: pole +X mid joint not on pole side: align={align_plus}, perp={perp_plus}"
    );
    assert!(
        root_tail_plus[0] > 0.2,
        "{PROP}: pole +X mid joint x={} not positive",
        root_tail_plus[0]
    );

    // Pole -X, angle 0: mid joint flips to the opposite side.
    let rig_minus = evaluate(-2.0, 0.0);
    assert_bone_lengths(PROP, &rig_minus, &lengths, 2e-3);
    let (root_head_minus, root_tail_minus) = bone_ht(&rig_minus, "Root");
    let (tip_head_minus, tip_tail_minus) = bone_ht(&rig_minus, "Tip");
    vec3_near(
        PROP,
        "Root head fixed (-X)",
        root_head_minus,
        [0.0, 0.0, 0.0],
        2e-3,
    );
    near(
        PROP,
        "Root/Tip connected joint (-X)",
        dist3(root_tail_minus, tip_head_minus),
        0.0,
        2e-3,
    );
    near(
        PROP,
        "pole -X target reach",
        dist3(tip_tail_minus, target),
        0.0,
        0.07,
    );
    let (align_minus, perp_minus) = pole_bend_alignment(
        target_vec,
        sub3(pole_minus, root_head),
        sub3(root_tail_minus, root_head),
        0.0,
    );
    assert!(
        perp_minus > 0.1 && align_minus > 0.5 * perp_minus,
        "{PROP}: pole -X mid joint not on -X pole side: align={align_minus}, perp={perp_minus}"
    );
    assert!(
        root_tail_minus[0] < -0.2,
        "{PROP}: pole -X mid joint x={} not negative",
        root_tail_minus[0]
    );
    assert!(
        root_tail_plus[0] - root_tail_minus[0] > 0.3,
        "{PROP}: flipping pole did not flip mid joint: +X {root_tail_plus:?}, -X {root_tail_minus:?}"
    );

    // pole_angle = PI bends away from the +X pole.
    let rig_pi = evaluate(2.0, PI);
    assert_bone_lengths(PROP, &rig_pi, &lengths, 2e-3);
    let (root_head_pi, root_tail_pi) = bone_ht(&rig_pi, "Root");
    let (_, tip_tail_pi) = bone_ht(&rig_pi, "Tip");
    near(
        PROP,
        "pole angle PI target reach",
        dist3(tip_tail_pi, target),
        0.0,
        0.07,
    );
    let (align_pi, perp_pi) = pole_bend_alignment(
        sub3(target, root_head_pi),
        sub3(pole_plus, root_head_pi),
        sub3(root_tail_pi, root_head_pi),
        0.0,
    );
    assert!(
        perp_pi > 0.1 && align_pi < -0.5 * perp_pi,
        "{PROP}: pole angle PI should bend opposite +X pole: align={align_pi}, perp={perp_pi}"
    );
    assert!(
        root_tail_pi[0] < -0.2,
        "{PROP}: pole angle PI mid joint x={} should be negative",
        root_tail_pi[0]
    );

    // pole_angle = +PI/2 rotates the bend plane out of XY into Z.
    let rig_p90 = evaluate(2.0, FRAC_PI_2);
    assert_bone_lengths(PROP, &rig_p90, &lengths, 2e-3);
    let (root_head_p90, root_tail_p90) = bone_ht(&rig_p90, "Root");
    let (_, tip_tail_p90) = bone_ht(&rig_p90, "Tip");
    near(
        PROP,
        "pole angle +PI/2 target reach",
        dist3(tip_tail_p90, target),
        0.0,
        0.07,
    );
    let (align0_p90, perp_p90) = pole_bend_alignment(
        sub3(target, root_head_p90),
        sub3(pole_plus, root_head_p90),
        sub3(root_tail_p90, root_head_p90),
        0.0,
    );
    let (rot_p90, _) = pole_bend_alignment(
        sub3(target, root_head_p90),
        sub3(pole_plus, root_head_p90),
        sub3(root_tail_p90, root_head_p90),
        FRAC_PI_2,
    );
    assert!(
        perp_p90 > 0.1,
        "{PROP}: pole angle +PI/2 chain barely bent: perp={perp_p90}"
    );
    assert!(
        align0_p90.abs() < 0.25 * perp_p90,
        "{PROP}: +PI/2 bend still along original pole direction: {align0_p90} vs {perp_p90}"
    );
    assert!(
        rot_p90.abs() > 0.7 * perp_p90,
        "{PROP}: +PI/2 bend not rotated 90 degrees: {rot_p90} vs {perp_p90}"
    );
    assert!(
        root_tail_p90[2].abs() > 0.2,
        "{PROP}: +PI/2 mid joint z={} not displaced",
        root_tail_p90[2]
    );

    // pole_angle = -PI/2 bends to the opposite Z side of +PI/2.
    let rig_m90 = evaluate(2.0, -FRAC_PI_2);
    assert_bone_lengths(PROP, &rig_m90, &lengths, 2e-3);
    let (_, root_tail_m90) = bone_ht(&rig_m90, "Root");
    let (_, tip_tail_m90) = bone_ht(&rig_m90, "Tip");
    near(
        PROP,
        "pole angle -PI/2 target reach",
        dist3(tip_tail_m90, target),
        0.0,
        0.07,
    );
    assert!(
        root_tail_m90[2].abs() > 0.2,
        "{PROP}: -PI/2 mid joint z={} not displaced",
        root_tail_m90[2]
    );
    assert!(
        root_tail_p90[2] * root_tail_m90[2] < 0.0,
        "{PROP}: +PI/2 and -PI/2 should bend to opposite Z: {} vs {}",
        root_tail_p90[2],
        root_tail_m90[2]
    );
}

// ---------------------------------------------------------------------------
// P-BB-08D-S08-2: chain_count ancestor isolation and reach clamping
// ---------------------------------------------------------------------------

#[test]
fn t08d_s08_ik_chain_count_isolation_and_reach_clamps() {
    const PROP: &str = "P-BB-08D-S08-2";
    let sb = Sandbox::new("t08-s08-2").expect("sandbox");
    let session = "s";
    let seed = write_rig_seed_glb(&sb, "rig_seed.glb");
    let seed_s = seed.to_string_lossy().into_owned();
    let args = [
        arg_s("seed", &seed_s),
        arg_f("tx", 1.0),
        arg_f("ty", 3.2),
        arg_f("tz", 0.5),
        arg_f("bx", 0.05),
        arg_f("by", 0.02),
        arg_f("bz", 0.0),
    ];
    let _ = run_blood(&sb, session, CHAIN_CLAMP_SCRIPT, true, &args, PROP);
    let res = rpc_ok(
        &sb,
        session,
        "scene.object_inspect",
        json!({"objects": ["Rig", "RigB", "RigC"], "frames": [1, 5], "bones": true}),
        PROP,
    );

    // Rig: 4-bone chain, IK only on the last two bones (chain_len = 2).
    let f1 = frame_row(&res, 1);
    let rig = find_object(&f1["objects"], "Rig");
    assert_bone_lengths(
        PROP,
        rig,
        &[("Root", 1.0), ("A1", 1.0), ("A2", 1.0), ("A3", 1.0)],
        2e-3,
    );
    let (root_head, root_tail) = bone_ht(rig, "Root");
    let (a1_head, a1_tail) = bone_ht(rig, "A1");
    let (a2_head, a2_tail) = bone_ht(rig, "A2");
    let (_, a3_tail) = bone_ht(rig, "A3");
    vec3_near(PROP, "Root head rest", root_head, [0.0, 0.0, 0.0], 2e-3);
    vec3_near(PROP, "Root tail rest", root_tail, [0.0, 1.0, 0.0], 2e-3);
    vec3_near(PROP, "A1 head rest (above chain)", a1_head, [0.0, 1.0, 0.0], 2e-3);
    vec3_near(PROP, "A1 tail rest (above chain)", a1_tail, [0.0, 2.0, 0.0], 2e-3);
    vec3_near(PROP, "A2 head fixed at chain root", a2_head, [0.0, 2.0, 0.0], 2e-3);
    assert!(finite3(a2_tail) && finite3(a3_tail), "{PROP}: non-finite Rig tip");
    let target_a = [1.0, 3.2, 0.5];
    near(
        PROP,
        "RigA reach error",
        dist3(a3_tail, target_a),
        0.0,
        0.07,
    );

    // RigB: asymmetric 2-bone chain (L1=2.0, L2=0.5), target inside |L1-L2|.
    let f5 = frame_row(&res, 5);
    let rig_b = find_object(&f5["objects"], "RigB");
    assert_bone_lengths(PROP, rig_b, &[("R", 2.0), ("E", 0.5)], 3e-3);
    let (rb_head, rb_tail) = bone_ht(rig_b, "R");
    let (eb_head, eb_tail) = bone_ht(rig_b, "E");
    vec3_near(PROP, "RigB R head fixed", rb_head, [0.0, 0.0, 0.0], 2e-3);
    near(PROP, "RigB connected elbow", dist3(rb_tail, eb_head), 0.0, 2e-3);
    assert!(finite3(eb_tail), "{PROP}: non-finite RigB tip");
    let reach_b = dist3(rb_head, eb_tail);
    assert!(
        (1.47..=1.57).contains(&reach_b),
        "{PROP}: min-reach clamp expected ~1.51, got {reach_b} (tip={eb_tail:?})"
    );

    // RigC: same asymmetric chain, target far beyond sum(L) = 2.5.
    let rig_c = find_object(&f5["objects"], "RigC");
    assert_bone_lengths(PROP, rig_c, &[("R", 2.0), ("E", 0.5)], 3e-3);
    let (rc_head, rc_tail) = bone_ht(rig_c, "R");
    let (ec_head, ec_tail) = bone_ht(rig_c, "E");
    vec3_near(PROP, "RigC R head fixed", rc_head, [0.0, 0.0, 0.0], 2e-3);
    near(PROP, "RigC connected elbow", dist3(rc_tail, ec_head), 0.0, 2e-3);
    assert!(finite3(ec_tail), "{PROP}: non-finite RigC tip");
    let reach_c = dist3(rc_head, ec_tail);
    assert!(
        (2.47..=2.51).contains(&reach_c),
        "{PROP}: max-reach clamp expected ~2.499, got {reach_c} (tip={ec_tail:?})"
    );
    let dir_c = unit3(sub3(ec_tail, rc_head));
    let dir_t = unit3([10.0, 1.0, 0.0]);
    let align = dot3(dir_c, dir_t);
    assert!(
        align > 0.999,
        "{PROP}: unreachable chain should extend toward target: dot={align}, dir={dir_c:?}"
    );
}

// ---------------------------------------------------------------------------
// P-BB-08D-S08-3: anim.fullbody_ik multi-effector, pinned feet, balance
// ---------------------------------------------------------------------------

#[test]
fn t08d_s08_fullbody_ik_pins_balance_multi_effector() {
    const PROP: &str = "P-BB-08D-S08-3";
    let sb = Sandbox::new("t08-s08-3").expect("sandbox");
    let session = "s";
    let joints = humanoid_joints();
    let pin_targets: [(&str, [f64; 3]); 2] = [
        ("l_foot", [0.10, 0.0, 0.0]),
        ("r_foot", [-0.10, 0.0, 0.0]),
    ];
    let params = json!({
        "joints": joints.clone(),
        "drag": {"joint_id": "l_hand", "mode": "pull", "target_pos": [0.45, 0.25, 1.15]},
        "pins": [
            {"joint_id": "l_foot", "mode": "floor", "target_pos": pin_targets[0].1},
            {"joint_id": "r_foot", "mode": "floor", "target_pos": pin_targets[1].1}
        ],
        "balance": true,
        "floor_z": 0.0,
        "iterations": 24
    });
    let result = rpc_ok(&sb, session, "anim.fullbody_ik", params.clone(), PROP);
    let again = rpc_ok(&sb, session, "anim.fullbody_ik", params, PROP);
    assert_eq!(
        result["joints"], again["joints"],
        "{PROP}: anim.fullbody_ik joints must be deterministic"
    );
    assert_eq!(
        result["com"], again["com"],
        "{PROP}: anim.fullbody_ik com must be deterministic"
    );
    check_fullbody(&FullbodyCheck {
        prop: PROP,
        joints_in: &joints,
        result: &result,
        pin_targets: &pin_targets,
        floor_z: 0.0,
        pin_tol: 2e-3,
        fk_tol: 2e-3,
        support_tol: 2e-3,
        check_floor: false,
    });

    let drag_target = [0.45, 0.25, 1.15];
    let rest_hand = [0.66, 0.0, 1.35];
    let hand = json_vec3(&solved_joint(&result, "l_hand")["world_pos"]);
    let dist_rest = dist3(rest_hand, drag_target);
    let dist_solved = dist3(hand, drag_target);
    assert!(
        dist_solved < dist_rest - 0.02,
        "{PROP}: drag did not pull hand toward target: rest={dist_rest}, solved={dist_solved}, hand={hand:?}"
    );
}

#[test]
#[ignore = "known-bug: crates/ba-anim/src/fullbody_ik.rs:1491 — floor-pinned ankle passes toe=None to flat_foot_rot, so the 3cm toe offset is not levelled and l_toe penetrates floor_z"]
fn t08d_s08_fullbody_ik_floor_pin_toe_penetration() {
    const PROP: &str = "P-BB-08D-S08-3";
    let sb = Sandbox::new("t08-s08-floor-bug").expect("sandbox");
    let session = "s";
    let joints = humanoid_joints();
    let pin_targets: [(&str, [f64; 3]); 2] = [
        ("l_foot", [0.10, 0.0, 0.0]),
        ("r_foot", [-0.10, 0.0, 0.0]),
    ];
    let params = json!({
        "joints": joints,
        "pins": [
            {"joint_id": "l_foot", "mode": "floor", "target_pos": pin_targets[0].1},
            {"joint_id": "r_foot", "mode": "floor", "target_pos": pin_targets[1].1}
        ],
        "balance": false,
        "floor_z": 0.0,
        "iterations": 8
    });
    let result = rpc_ok(&sb, session, "anim.fullbody_ik", params, PROP);
    for (i, row) in result["joints"]
        .as_array()
        .expect("joints array")
        .iter()
        .enumerate()
    {
        let wp = json_vec3(&row["world_pos"]);
        assert!(
            wp[2] >= -2e-3,
            "{PROP}: joint {i} penetrates floor: z={}",
            wp[2]
        );
    }
}

// ---------------------------------------------------------------------------
// P-BB-08D-S08-4: PBT add_ik_pole reach, lengths, pole side, chain_len isolation
// ---------------------------------------------------------------------------

#[test]
fn t08d_s08_pbt_ik_pole_chain_lengths() {
    const PROP: &str = "P-BB-08D-S08-4";
    let sb = Sandbox::new("t08-s08-4").expect("sandbox");
    let session = "s";
    let seed = write_rig_seed_glb(&sb, "rig_seed.glb");
    let seed_s = seed.to_string_lossy().into_owned();
    bb_property(
        PROP,
        8,
        gens::tuple((
            gens::i32_range(-4..=4),
            gens::i32_range(0..=3),
            gens::i32_range(-4..=4),
            gens::i32_range(0..=1),
            gens::i32_range(0..=1),
            gens::u32_range(100..=160),
        )),
        |_cx, (ix, iy, iz, pole_sel, chain_sel, iters)| {
            let ch: u32 = if chain_sel == 0 { 2 } else { 3 };
            let chain_root = if ch == 2 {
                [0.0, 2.0, 0.0]
            } else {
                [0.0, 1.0, 0.0]
            };
            let radius = if ch == 2 { 1.45 } else { 2.0 };
            let dir = unit3([f64::from(ix), 3.0 + f64::from(iy), f64::from(iz)]);
            let target = [
                chain_root[0] + dir[0] * radius,
                chain_root[1] + dir[1] * radius,
                chain_root[2] + dir[2] * radius,
            ];
            let pole = [if pole_sel == 0 { 2.0 } else { -2.0 }, 0.5, 0.0];
            let args = [
                arg_s("seed", &seed_s),
                arg_f("tx", target[0]),
                arg_f("ty", target[1]),
                arg_f("tz", target[2]),
                arg_f("px", pole[0]),
                arg_f("py", pole[1]),
                arg_f("pz", pole[2]),
                arg_u("ch", ch),
                arg_u("it", iters),
            ];
            let _ = run_blood(&sb, session, PBT_POLE_SCRIPT, true, &args, PROP);
            let res = rpc_ok(
                &sb,
                session,
                "scene.object_inspect",
                json!({"objects": ["Rig"], "frames": [1], "bones": true}),
                PROP,
            );
            let rig = find_object(&frame_row(&res, 1)["objects"], "Rig");
            assert_bone_lengths(
                PROP,
                rig,
                &[("Root", 1.0), ("A1", 1.0), ("A2", 1.0), ("A3", 1.0)],
                3e-3,
            );
            let (root_head, root_tail) = bone_ht(rig, "Root");
            vec3_near(PROP, "Root head rest", root_head, [0.0, 0.0, 0.0], 2e-3);
            vec3_near(PROP, "Root tail rest", root_tail, [0.0, 1.0, 0.0], 2e-3);
            let (a1_head, a1_tail) = bone_ht(rig, "A1");
            let (a2_head, a2_tail) = bone_ht(rig, "A2");
            if ch == 2 {
                vec3_near(PROP, "A1 head rest (ch=2)", a1_head, [0.0, 1.0, 0.0], 2e-3);
                vec3_near(PROP, "A1 tail rest (ch=2)", a1_tail, [0.0, 2.0, 0.0], 2e-3);
                vec3_near(PROP, "A2 head fixed (ch=2)", a2_head, [0.0, 2.0, 0.0], 2e-3);
            } else {
                vec3_near(PROP, "A1 head fixed (ch=3)", a1_head, [0.0, 1.0, 0.0], 2e-3);
            }
            let (_, a3_tail) = bone_ht(rig, "A3");
            assert!(
                finite3(a2_tail) && finite3(a3_tail),
                "{PROP}: non-finite solved bones for ch={ch}"
            );
            let reach_err = dist3(a3_tail, target);
            assert!(
                reach_err < 0.07,
                "{PROP}: ch={ch} iters={iters} target={target:?} tip={a3_tail:?} err={reach_err}"
            );
            let mid = if ch == 2 { a2_tail } else { a2_head };
            let (align, perp_norm) = pole_bend_alignment(
                sub3(target, chain_root),
                sub3(pole, chain_root),
                sub3(mid, chain_root),
                0.0,
            );
            assert!(
                perp_norm > 0.1,
                "{PROP}: ch={ch} chain barely bent: perp={perp_norm}"
            );
            assert!(
                align > 0.4 * perp_norm,
                "{PROP}: ch={ch} pole={pole:?} target={target:?} mid={mid:?} not on pole side: align={align}, perp={perp_norm}"
            );
        },
    )
    .check();
}

#[test]
fn t08d_s08_pbt_ik_chain_lengths_isolation() {
    const PROP: &str = "P-BB-08D-S08-4";
    let sb = Sandbox::new("t08-s08-4-chain").expect("sandbox");
    let session = "s";
    let seed = write_rig_seed_glb(&sb, "rig_seed.glb");
    let seed_s = seed.to_string_lossy().into_owned();
    bb_property(
        PROP,
        8,
        gens::tuple((
            gens::i32_range(-4..=4),
            gens::i32_range(0..=3),
            gens::i32_range(-4..=4),
            gens::i32_range(0..=1),
            gens::u32_range(100..=160),
        )),
        |_cx, (ix, iy, iz, chain_sel, iters)| {
            let ch: u32 = if chain_sel == 0 { 2 } else { 3 };
            let chain_root = if ch == 2 {
                [0.0, 2.0, 0.0]
            } else {
                [0.0, 1.0, 0.0]
            };
            let radius = if ch == 2 { 1.45 } else { 2.0 };
            let ix = if ix == 0 && iz == 0 { 1 } else { ix };
            let dir = unit3([f64::from(ix), 3.0 + f64::from(iy), f64::from(iz)]);
            let target = [
                chain_root[0] + dir[0] * radius,
                chain_root[1] + dir[1] * radius,
                chain_root[2] + dir[2] * radius,
            ];
            let args = [
                arg_s("seed", &seed_s),
                arg_f("tx", target[0]),
                arg_f("ty", target[1]),
                arg_f("tz", target[2]),
                arg_u("ch", ch),
                arg_u("it", iters),
            ];
            let _ = run_blood(&sb, session, PBT_CHAIN_SCRIPT, true, &args, PROP);
            let res = rpc_ok(
                &sb,
                session,
                "scene.object_inspect",
                json!({"objects": ["Rig"], "frames": [1], "bones": true}),
                PROP,
            );
            let rig = find_object(&frame_row(&res, 1)["objects"], "Rig");
            assert_bone_lengths(
                PROP,
                rig,
                &[("Root", 1.0), ("A1", 1.0), ("A2", 1.0), ("A3", 1.0)],
                3e-3,
            );
            let (root_head, root_tail) = bone_ht(rig, "Root");
            vec3_near(PROP, "Root head rest", root_head, [0.0, 0.0, 0.0], 2e-3);
            vec3_near(PROP, "Root tail rest", root_tail, [0.0, 1.0, 0.0], 2e-3);
            let (a1_head, a1_tail) = bone_ht(rig, "A1");
            let (a2_head, a2_tail) = bone_ht(rig, "A2");
            if ch == 2 {
                vec3_near(PROP, "A1 head rest (ch=2)", a1_head, [0.0, 1.0, 0.0], 2e-3);
                vec3_near(PROP, "A1 tail rest (ch=2)", a1_tail, [0.0, 2.0, 0.0], 2e-3);
                vec3_near(PROP, "A2 head fixed (ch=2)", a2_head, [0.0, 2.0, 0.0], 2e-3);
            } else {
                vec3_near(PROP, "A1 head fixed (ch=3)", a1_head, [0.0, 1.0, 0.0], 2e-3);
            }
            let (_, a3_tail) = bone_ht(rig, "A3");
            assert!(
                finite3(a2_tail) && finite3(a3_tail),
                "{PROP}: non-finite solved bones for ch={ch}"
            );
            let reach_err = dist3(a3_tail, target);
            assert!(
                reach_err < 0.07,
                "{PROP}: ch={ch} iters={iters} target={target:?} tip={a3_tail:?} err={reach_err}"
            );
        },
    )
    .check();
}

// ---------------------------------------------------------------------------
// P-BB-08D-S08-5: PBT fullbody_ik pinned humanoid FK/balance/pin property
// ---------------------------------------------------------------------------

#[test]
fn t08d_s08_pbt_fullbody_ik_pin_balance_fk() {
    const PROP: &str = "P-BB-08D-S08-5";
    let sb = Sandbox::new("t08-s08-5").expect("sandbox");
    let session = "s";
    let joints = humanoid_joints();
    let pin_targets: [(&str, [f64; 3]); 2] = [
        ("l_foot", [0.10, 0.0, 0.0]),
        ("r_foot", [-0.10, 0.0, 0.0]),
    ];
    bb_property(
        PROP,
        6,
        gens::tuple((
            gens::i32_range(-20..=20),
            gens::i32_range(-20..=20),
            gens::i32_range(-30..=10),
            gens::u32_range(8..=24),
        )),
        |_cx, (dx, dy, dz, iters)| {
            let target = [
                f64::from(dx) * 0.01,
                f64::from(dy) * 0.01,
                0.9 + f64::from(dz) * 0.01,
            ];
            let params = json!({
                "joints": joints.clone(),
                "drag": {"joint_id": "pelvis", "mode": "pull", "target_pos": target},
                "pins": [
                    {"joint_id": "l_foot", "mode": "floor", "target_pos": pin_targets[0].1},
                    {"joint_id": "r_foot", "mode": "floor", "target_pos": pin_targets[1].1}
                ],
                "balance": true,
                "floor_z": 0.0,
                "iterations": iters
            });
            let result = rpc_ok(&sb, session, "anim.fullbody_ik", params.clone(), PROP);
            let again = rpc_ok(&sb, session, "anim.fullbody_ik", params, PROP);
            prop_assert_eq!(
                &result["joints"],
                &again["joints"],
                "{PROP}: anim.fullbody_ik joints must be deterministic"
            );
            prop_assert_eq!(
                &result["com"],
                &again["com"],
                "{PROP}: anim.fullbody_ik com must be deterministic"
            );
            check_fullbody(&FullbodyCheck {
                prop: PROP,
                joints_in: &joints,
                result: &result,
                pin_targets: &pin_targets,
                floor_z: 0.0,
                pin_tol: 3e-3,
                fk_tol: 3e-3,
                support_tol: 2e-3,
                check_floor: false,
            });
        },
    )
    .check();
}

// ---------------------------------------------------------------------------
// P-BB-08D-S08-6: IK API validation fails closed and leaves rig at rest
// ---------------------------------------------------------------------------

#[test]
fn t08d_s08_ik_api_validation_fail_closed() {
    const PROP: &str = "P-BB-08D-S08-6";
    let sb = Sandbox::new("t08-s08-6").expect("sandbox");
    let session = "s";
    let seed = write_rig_seed_glb(&sb, "rig_seed.glb");
    let seed_s = seed.to_string_lossy().into_owned();
    let cases: [(u32, &str); 5] = [
        (0, "chain_len must be <= 255"),
        (1, "iterations must be <= 10000"),
        (2, "armature has no bone 'Nope'"),
        (3, "chain_len must be <= 255"),
        (4, "chain_len must be >= 1"),
    ];
    let setup_args = [arg_s("seed", &seed_s)];
    let _ = run_blood(&sb, session, VALIDATION_SETUP_SCRIPT, true, &setup_args, PROP);
    for &(case, needle) in &cases {
        let args = [arg_u("case", case)];
        let out = run_blood_err(&sb, session, VALIDATION_SCRIPT, false, &args, PROP);
        let text = format!("{}\n{}", out.stdout, out.stderr);
        assert!(
            text.contains(needle),
            "{PROP}: case {case}: expected error containing '{needle}', got:\n{text}"
        );
        if case == 2 {
            assert!(
                text.contains("Root, Mid, Tip"),
                "{PROP}: missing-bone error should list available bones:\n{text}"
            );
        }
        let res = rpc_ok(
            &sb,
            session,
            "scene.object_inspect",
            json!({"objects": ["Rig"], "frames": [1], "bones": true}),
            PROP,
        );
        let rig = find_object(&frame_row(&res, 1)["objects"], "Rig");
        let (rh, rt) = bone_ht(rig, "Root");
        let (mh, mt) = bone_ht(rig, "Mid");
        let (th, tt) = bone_ht(rig, "Tip");
        vec3_near(PROP, "Root head rest after error", rh, [0.0, 0.0, 0.0], 2e-3);
        vec3_near(PROP, "Root tail rest after error", rt, [0.0, 1.0, 0.0], 2e-3);
        vec3_near(PROP, "Mid head rest after error", mh, [0.0, 1.0, 0.0], 2e-3);
        vec3_near(PROP, "Mid tail rest after error", mt, [0.0, 2.0, 0.0], 2e-3);
        vec3_near(PROP, "Tip head rest after error", th, [0.0, 2.0, 0.0], 2e-3);
        vec3_near(PROP, "Tip tail rest after error", tt, [0.0, 3.0, 0.0], 2e-3);
    }

    // RPC-level anim.fullbody_ik validation: valid baseline then invalid calls.
    let joints = humanoid_joints();
    let valid = json!({
        "joints": joints.clone(),
        "drag": {"joint_id": "l_hand", "mode": "pull", "target_pos": [0.4, 0.1, 1.1]},
        "pins": [],
        "balance": false,
        "floor_z": 0.0,
        "iterations": 8
    });
    let _ = rpc_ok(&sb, session, "anim.fullbody_ik", valid, PROP);
    let mut bad_role_joints = joints.clone();
    bad_role_joints[18]["role"] = json!("not_a_role");
    let bad_cases = [
        // drag missing joint_id
        json!({"joints": joints.clone(), "drag": {"mode": "pull", "target_pos": [0.4, 0.1, 1.1]}}),
        // pull without target_pos
        json!({"joints": joints.clone(), "drag": {"joint_id": "l_hand", "mode": "pull"}}),
        // rotate without target_rot
        json!({"joints": joints.clone(), "drag": {"joint_id": "l_hand", "mode": "rotate"}}),
        // pin missing joint_id
        json!({"joints": joints.clone(), "pins": [{"mode": "floor", "target_pos": [0.1, 0.0, 0.0]}]}),
        // unknown humanoid role
        json!({"joints": bad_role_joints}),
    ];
    for params in &bad_cases {
        let _ = rpc_err_code(
            &sb,
            session,
            "anim.fullbody_ik",
            params.clone(),
            "VALIDATION_ERROR",
            PROP,
        );
    }
}
