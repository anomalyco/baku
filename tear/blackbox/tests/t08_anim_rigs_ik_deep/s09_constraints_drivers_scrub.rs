//! T08 deep, slice s09 — animated object constraints, influence blending,
//! TrackTo default axis PBT, animated bone IK, LinksRod chains, frame scrub
//! determinism (matrices/bones/mesh/pixels), multi-actor timeline metadata,
//! the isolated clip actor-scope probe, and driver fixture inspection.

use crate::common::{
    arg_f, arg_s, arg_u, dmat4_near, dist3, exr_rgb_mean, exr_rgb_pixel, find_bone, find_object,
    frame_row, inspect_object, json_mat4_row_major, json_num, json_vec3, local_trs_dmat4, near,
    render_cycles_exr, render_workbench_png, reset_scene, rpc_err_code, rpc_ok, run_blood,
    run_blood_err, vec3_near, write_rig_seed_glb,
};
use ba_tear_bb::oracles::{ExrInfo, ImageStats, image_diff};
use ba_tear_bb::{Sandbox, bb_property, require_cycles};
use glam::{DMat4, DVec3};
use serde_json::{Value, json};
use tear_pbt::prelude::*;

const DRIVER_BLEND: &[u8] = include_bytes!("../../../../crates/ba-anim/tests/driver_parity.blend");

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

fn norm3(v: [f64; 3]) -> [f64; 3] {
    let len = dot3(v, v).sqrt();
    if len > 1e-12 {
        [v[0] / len, v[1] / len, v[2] / len]
    } else {
        [0.0; 3]
    }
}

fn dvec3_to_arr(v: DVec3) -> [f64; 3] {
    [v.x, v.y, v.z]
}

fn mat_columns(m: &DMat4) -> [[f64; 3]; 3] {
    [
        dvec3_to_arr(m.x_axis.truncate()),
        dvec3_to_arr(m.y_axis.truncate()),
        dvec3_to_arr(m.z_axis.truncate()),
    ]
}

fn find_track<'a>(list: &'a Value, actor: &str, clip: &str) -> &'a Value {
    let tracks = list["tracks"]
        .as_array()
        .unwrap_or_else(|| panic!("anim.keys.list missing tracks: {list}"));
    tracks
        .iter()
        .find(|t| t["actor"].as_str() == Some(actor) && t["clip"].as_str() == Some(clip))
        .unwrap_or_else(|| panic!("track {actor}/{clip} missing in {list}"))
}

fn get_key(track: &Value, frame: i64) -> Option<&Value> {
    track["keys"]
        .as_array()
        .and_then(|keys| keys.iter().find(|k| k["frame"].as_i64() == Some(frame)))
}

fn assert_timeline_shape(prop: &str, list: &Value) {
    assert_eq!(
        list["schema"].as_str(),
        Some("baku.anim-timeline/1"),
        "{prop}: schema {list}"
    );
    let tracks = list["tracks"]
        .as_array()
        .unwrap_or_else(|| panic!("{prop}: tracks not array: {list}"));
    for track in tracks {
        let length = track["length"]
            .as_i64()
            .unwrap_or_else(|| panic!("{prop}: track length missing: {track}"));
        let keys = track["keys"]
            .as_array()
            .unwrap_or_else(|| panic!("{prop}: track keys missing: {track}"));
        let mut prev = i64::MIN;
        for key in keys {
            let frame = key["frame"]
                .as_i64()
                .unwrap_or_else(|| panic!("{prop}: key frame missing: {key}"));
            assert!(frame > prev, "{prop}: keys not sorted ascending: {keys:?}");
            prev = frame;
            let author = key["author"].as_str().unwrap_or("");
            assert!(
                matches!(author, "animator" | "agent"),
                "{prop}: key author {author:?} invalid"
            );
            for field in ["ease_in", "ease_out"] {
                let ease = key[field].as_str().unwrap_or("");
                assert!(
                    matches!(ease, "auto" | "linear" | "step" | "ease"),
                    "{prop}: {field} {ease:?} invalid in {key}"
                );
            }
        }
        let sparkline = track["sparkline"]
            .as_array()
            .unwrap_or_else(|| panic!("{prop}: sparkline missing: {track}"));
        let want_len = length.clamp(1, 512) as usize;
        assert_eq!(
            sparkline.len(),
            want_len,
            "{prop}: sparkline length for length {length}"
        );
        for value in sparkline {
            let v = json_num(value);
            assert!(
                v.is_finite() && (0.0..=1.0).contains(&v),
                "{prop}: sparkline value {v} out of [0,1]"
            );
        }
    }
}

fn assert_constraint_detail(
    prop: &str,
    detail: &Value,
    want_type: &str,
    target: &str,
    influence: f64,
) {
    let name = detail["name"].as_str().unwrap_or("?");
    let constraints = detail["constraints"]
        .as_array()
        .unwrap_or_else(|| panic!("{prop}: {name} constraints missing: {detail}"));
    assert_eq!(
        constraints.len(),
        1,
        "{prop}: {name} expected one constraint: {constraints:?}"
    );
    assert_eq!(
        constraints[0]["type"].as_str(),
        Some(want_type),
        "{prop}: {name} constraint type"
    );
    assert_eq!(
        constraints[0]["target"].as_str(),
        Some(target),
        "{prop}: {name} constraint target"
    );
    near(
        prop,
        &format!("{name} influence"),
        json_num(&constraints[0]["influence"]),
        influence,
        2e-5,
    );
    assert_eq!(
        constraints[0]["mute"].as_bool(),
        Some(false),
        "{prop}: {name} mute"
    );
}

fn compare_positions_near(prop: &str, what: &str, a: &Value, b: &Value, tol: f64) {
    let pa = a
        .as_array()
        .unwrap_or_else(|| panic!("{prop}: {what}: positions not array"));
    let pb = b
        .as_array()
        .unwrap_or_else(|| panic!("{prop}: {what}: positions not array"));
    assert_eq!(pa.len(), pb.len(), "{prop}: {what}: vertex count mismatch");
    for (idx, (va, vb)) in pa.iter().zip(pb).enumerate() {
        vec3_near(
            prop,
            &format!("{what} vertex {idx}"),
            json_vec3(va),
            json_vec3(vb),
            tol,
        );
    }
}

fn images_equal(a: &ImageStats, b: &ImageStats) -> bool {
    if (a.width, a.height) != (b.width, b.height) {
        return false;
    }
    for y in 0..a.height {
        for x in 0..a.width {
            if a.pixel(x, y) != b.pixel(x, y) {
                return false;
            }
        }
    }
    true
}

fn exr_pixels_equal(a: &ExrInfo, b: &ExrInfo) -> bool {
    if (a.width, a.height) != (b.width, b.height) {
        return false;
    }
    for y in 0..a.height {
        for x in 0..a.width {
            if exr_rgb_pixel(a, x, y) != exr_rgb_pixel(b, x, y) {
                return false;
            }
        }
    }
    true
}

fn exr_differs(a: &ExrInfo, b: &ExrInfo) -> bool {
    if (a.width, a.height) != (b.width, b.height) {
        return true;
    }
    for y in 0..a.height {
        for x in 0..a.width {
            let pa = exr_rgb_pixel(a, x, y);
            let pb = exr_rgb_pixel(b, x, y);
            if pa
                .iter()
                .zip(pb.iter())
                .any(|(u, v)| (u - v).abs() > 1e-4)
            {
                return true;
            }
        }
    }
    false
}

// ---------------------------------------------------------------------------
// P-BB-08D-S09-1: animated object constraints across frames + stack/clear/validation
// ---------------------------------------------------------------------------

const ANIM_CONSTRAINT_SCRIPT: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let f0 = baku.arg_u32("f0", 1u32)
    let f1 = baku.arg_u32("f1", 9u32)
    let ax = baku.arg_f32("ax", 3.0)
    let ay = baku.arg_f32("ay", 0.0)
    let az = baku.arg_f32("az", 0.0)
    let bx = baku.arg_f32("bx", 3.0)
    let by = baku.arg_f32("by", 6.0)
    let bz = baku.arg_f32("bz", 0.0)
    let target = s.box("Target", 0.5, 0.5, 0.5)?
    let _ = target.at(ax, ay, az)?.key_loc(f0, ax, ay, az)?.key_loc(f1, bx, by, bz)?.interp(0u32, baku.Interp.Linear)?
    let _ = s.box("Tracker", 0.2, 0.2, 0.2)?.constraint(.TrackTo, target, 1.0)?
    let _ = s.box("Copier", 0.2, 0.2, 0.2)?.at(5.0, 1.0, 2.0)?.constraint(.CopyTransforms, target, 1.0)?
    let _ = s.box("Child", 0.2, 0.2, 0.2)?.at(1.0, 0.0, 0.0)?.constraint(.ChildOf, target, 1.0)?
}
"#;

const STACK_SCRIPT: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let order = baku.arg_u32("order", 0u32)
    let clear = baku.arg_u32("clear", 0u32)
    let target = s.box("Target", 0.5, 0.5, 0.5)?.at(3.0, 0.0, 0.0)?
    let looker = s.box("Looker", 0.5, 0.5, 0.5)?.at(0.0, 4.0, 0.0)?
    let owner = s.box("Owner", 0.5, 0.5, 0.5)?.at(1.0, 1.0, 1.0)?
    if order == 0u32 {
        let _ = owner.constraint(.CopyTransforms, target, 1.0)?.constraint(.TrackTo, looker, 1.0)?
    } else {
        let _ = owner.constraint(.TrackTo, looker, 1.0)?.constraint(.CopyTransforms, target, 1.0)?
    }
    if clear != 0u32 {
        let _ = owner.clear_constraints()?
    }
}
"#;

const CONSTRAINT_BASE_SCRIPT: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let _ = s.box("Target", 0.5, 0.5, 0.5)?.at(3.0, 0.0, 0.0)?
    let _ = s.box("Owner", 0.5, 0.5, 0.5)?.at(1.0, 1.0, 1.0)?
}
"#;

const BAD_CONSTRAINT_SCRIPT: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let inf = baku.arg_f32("inf", 1.0)
    let m = baku.arg_i32("m", 0i32)
    let target = s.object("Target")?
    let owner = s.object("Owner")?
    if m == 0i32 {
        let _ = owner.constraint(.CopyTransforms, owner, 1.0)?
    } else {
        let _ = owner.constraint(.CopyTransforms, target, inf)?
    }
}
"#;

#[test]
fn t08d_s09_animated_object_constraints_across_frames() {
    const PROP: &str = "P-BB-08D-S09-1";
    let sb = Sandbox::new("t08-s09-1").expect("sandbox");
    let session = "s";

    let kv = vec![
        arg_u("f0", 1),
        arg_u("f1", 9),
        arg_f("ax", 3.0),
        arg_f("ay", 0.0),
        arg_f("az", 0.0),
        arg_f("bx", 3.0),
        arg_f("by", 6.0),
        arg_f("bz", 0.0),
    ];
    run_blood(&sb, session, ANIM_CONSTRAINT_SCRIPT, true, &kv, PROP);
    let frames = json!([1, 5, 9]);
    let result = rpc_ok(
        &sb,
        session,
        "scene.object_inspect",
        json!({"objects": ["Target", "Tracker", "Copier", "Child"], "frames": frames}),
        PROP,
    );

    let points = [
        (1i64, [3.0, 0.0, 0.0]),
        (5, [3.0, 3.0, 0.0]),
        (9, [3.0, 6.0, 0.0]),
    ];
    for (frame, target_want) in points {
        let row = frame_row(&result, frame);
        let objects = &row["objects"];
        let target = find_object(objects, "Target");
        let tracker = find_object(objects, "Tracker");
        let copier = find_object(objects, "Copier");
        let child = find_object(objects, "Child");

        let target_loc = json_vec3(&target["location"]);
        vec3_near(PROP, "Target location", target_loc, target_want, 3e-3);

        let tracker_m =
            json_mat4_row_major(PROP, "Tracker world", &tracker["matrix_world"]);
        let tracker_t = dvec3_to_arr(tracker_m.w_axis.truncate());
        vec3_near(PROP, "Tracker world translation", tracker_t, [0.0, 0.0, 0.0], 2e-3);
        let tcols = mat_columns(&tracker_m);
        let dir = norm3(target_want);
        let neg_z = norm3([-tcols[2][0], -tcols[2][1], -tcols[2][2]]);
        near(
            PROP,
            "Tracker -Z aims at Target",
            dot3(neg_z, dir),
            1.0,
            2e-3,
        );
        let y_axis = norm3(tcols[1]);
        near(PROP, "Tracker Y orthogonal to view", dot3(y_axis, dir), 0.0, 3e-3);
        assert!(
            y_axis[2] > 0.05,
            "{PROP}: Tracker local +Y must stay toward world up at frame {frame}: {y_axis:?}"
        );
        let det = dot3(cross3(norm3(tcols[0]), y_axis), norm3(tcols[2]));
        assert!(det > 0.99, "{PROP}: Tracker basis det {det} at frame {frame}");

        let copier_m = json_mat4_row_major(PROP, "Copier world", &copier["matrix_world"]);
        let target_m =
            json_mat4_row_major(PROP, "Target world", &target["matrix_world"]);
        dmat4_near(PROP, "CopyTransforms equals target", &copier_m, &target_m, 2e-3);

        let child_loc = json_vec3(&child["location"]);
        let child_want = [
            target_want[0] - 2.0,
            target_want[1],
            target_want[2],
        ];
        vec3_near(PROP, "ChildOf tracked child", child_loc, child_want, 2e-3);
    }

    assert_constraint_detail(
        PROP,
        &inspect_object(&sb, session, "Tracker", PROP),
        "TRACK_TO",
        "Target",
        1.0,
    );
    assert_constraint_detail(
        PROP,
        &inspect_object(&sb, session, "Copier", PROP),
        "COPY_TRANSFORMS",
        "Target",
        1.0,
    );
    assert_constraint_detail(
        PROP,
        &inspect_object(&sb, session, "Child", PROP),
        "CHILD_OF",
        "Target",
        1.0,
    );
    let child_detail = inspect_object(&sb, session, "Child", PROP);
    vec3_near(
        PROP,
        "Child local transform unchanged",
        json_vec3(&child_detail["transform"]["location"]),
        [1.0, 0.0, 0.0],
        1e-3,
    );

    // Stack order: CopyTransforms then TrackTo keeps target location with looker rotation.
    run_blood(
        &sb,
        session,
        STACK_SCRIPT,
        true,
        &[arg_u("order", 0), arg_u("clear", 0)],
        PROP,
    );
    let owner_a = inspect_object(&sb, session, "Owner", PROP);
    let m_a = json_mat4_row_major(PROP, "Owner stack A", &owner_a["world_matrix"]);
    let t_a = dvec3_to_arr(m_a.w_axis.truncate());
    vec3_near(PROP, "Stack A translation", t_a, [3.0, 0.0, 0.0], 2e-3);
    let cols_a = mat_columns(&m_a);
    let look_dir = norm3([0.0 - 3.0, 4.0, 0.0]);
    let neg_z_a = norm3([-cols_a[2][0], -cols_a[2][1], -cols_a[2][2]]);
    near(PROP, "Stack A TrackTo look direction", dot3(neg_z_a, look_dir), 1.0, 2e-3);

    // Reverse order: TrackTo then CopyTransforms overwrites rotation with target identity.
    run_blood(
        &sb,
        session,
        STACK_SCRIPT,
        true,
        &[arg_u("order", 1), arg_u("clear", 0)],
        PROP,
    );
    let owner_b = inspect_object(&sb, session, "Owner", PROP);
    let m_b = json_mat4_row_major(PROP, "Owner stack B", &owner_b["world_matrix"]);
    let target_want =
        local_trs_dmat4([3.0, 0.0, 0.0], [0.0, 0.0, 0.0], [1.0, 1.0, 1.0]);
    dmat4_near(PROP, "Stack B equals target matrix", &m_b, &target_want, 2e-3);
    let cols_b = mat_columns(&m_b);
    let neg_z_b = norm3([-cols_b[2][0], -cols_b[2][1], -cols_b[2][2]]);
    let cos_ab = dot3(neg_z_a, neg_z_b).clamp(-1.0, 1.0);
    assert!(
        cos_ab.acos() > 0.3,
        "{PROP}: stack orders must differ in rotation (angle {} rad)",
        cos_ab.acos()
    );

    // clear_constraints removes both constraints and restores local transform.
    run_blood(
        &sb,
        session,
        STACK_SCRIPT,
        true,
        &[arg_u("order", 0), arg_u("clear", 1)],
        PROP,
    );
    let cleared = inspect_object(&sb, session, "Owner", PROP);
    assert!(
        cleared["constraints"]
            .as_array()
            .is_some_and(|c| c.is_empty()),
        "{PROP}: clear_constraints left constraints: {}",
        cleared["constraints"]
    );
    let m_clear = json_mat4_row_major(PROP, "Owner cleared", &cleared["world_matrix"]);
    let local_want = local_trs_dmat4([1.0, 1.0, 1.0], [0.0, 0.0, 0.0], [1.0, 1.0, 1.0]);
    dmat4_near(PROP, "Cleared owner local transform", &m_clear, &local_want, 2e-3);

    // Validation: self target and out-of-range influence fail closed and roll back.
    run_blood(&sb, session, CONSTRAINT_BASE_SCRIPT, true, &[], PROP);
    for (mode, inf) in [(0i32, 1.0f64), (1, 1.5), (1, -0.25)] {
        let out = run_blood_err(
            &sb,
            session,
            BAD_CONSTRAINT_SCRIPT,
            false,
            &[arg_i_or_u(mode), arg_f("inf", inf)],
            PROP,
        );
        assert_eq!(
            out.err_code().as_deref(),
            Some("SCRIPT_ERROR"),
            "{PROP}: invalid constraint (mode {mode}, influence {inf}) must fail with SCRIPT_ERROR\n{}",
            out.summary()
        );
        let owner = inspect_object(&sb, session, "Owner", PROP);
        assert!(
            owner["constraints"]
                .as_array()
                .is_some_and(|c| c.is_empty()),
            "{PROP}: invalid constraint must not persist: {}",
            owner["constraints"]
        );
        vec3_near(
            PROP,
            "Owner transform after rejected constraint",
            json_vec3(&owner["transform"]["location"]),
            [1.0, 1.0, 1.0],
            1e-3,
        );
    }
}

fn arg_i_or_u(mode: i32) -> (String, String) {
    ("m".to_owned(), mode.to_string())
}

// ---------------------------------------------------------------------------
// P-BB-08D-S09-2: CopyTransforms influence blend PBT
// ---------------------------------------------------------------------------

const COPY_INF_SCRIPT: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let inf = baku.arg_f32("inf", 0.5)
    let tx = baku.arg_f32("tx", 2.0)
    let ty = baku.arg_f32("ty", 0.0)
    let tz = baku.arg_f32("tz", 0.0)
    let sx = baku.arg_f32("sx", 1.5)
    let yaw = baku.arg_f32("yaw", 0.5)
    let target = s.box("Target", 0.5, 0.5, 0.5)?.at(tx, ty, tz)?.rot(0.0, 0.0, yaw)?.scale(sx, 1.0, 1.0)?
    let _ = s.box("Owner", 0.5, 0.5, 0.5)?.at(1.0, -2.0, 0.5)?.scale(2.0, 1.0, 0.5)?.constraint(.CopyTransforms, target, inf)?
}
"#;

#[test]
fn t08d_s09_constraint_influence_copy_blend_pbt() {
    const PROP: &str = "P-BB-08D-S09-2";
    let sb = Sandbox::new("t08-s09-2").expect("sandbox");
    let session = "s";
    bb_property(
        PROP,
        6,
        gens::tuple((
            gens::f32_range(0.0..=1.0),
            gens::f32_range(-3.0..=3.0),
            gens::f32_range(-3.0..=3.0),
            gens::f32_range(0.5..=2.0),
            gens::f32_range(-1.5..=1.5),
        )),
        |_cx, (k, tx, ty, tz, yaw)| {
            let kf = f64::from(k);
            let kv = vec![
                arg_f("inf", kf),
                arg_f("tx", f64::from(tx)),
                arg_f("ty", f64::from(ty)),
                arg_f("tz", f64::from(tz)),
                arg_f("sx", 1.5),
                arg_f("yaw", f64::from(yaw)),
            ];
            run_blood(&sb, session, COPY_INF_SCRIPT, true, &kv, PROP);
            let owner = inspect_object(&sb, session, "Owner", PROP);
            assert_constraint_detail(PROP, &owner, "COPY_TRANSFORMS", "Target", kf);
            let m = json_mat4_row_major(PROP, "Owner world", &owner["world_matrix"]);
            let owner_local = [1.0, -2.0, 0.5];
            let target_loc = [f64::from(tx), f64::from(ty), f64::from(tz)];
            if kf == 0.0 {
                let want = local_trs_dmat4(owner_local, [0.0, 0.0, 0.0], [2.0, 1.0, 0.5]);
                dmat4_near(PROP, "influence 0 leaves local transform", &m, &want, 2e-3);
            } else if kf == 1.0 {
                let want = local_trs_dmat4(
                    target_loc,
                    [0.0, 0.0, f64::from(yaw)],
                    [1.5, 1.0, 1.0],
                );
                dmat4_near(PROP, "influence 1 copies target", &m, &want, 3e-3);
            } else {
                let got = dvec3_to_arr(m.w_axis.truncate());
                let want = [
                    owner_local[0] + (target_loc[0] - owner_local[0]) * kf,
                    owner_local[1] + (target_loc[1] - owner_local[1]) * kf,
                    owner_local[2] + (target_loc[2] - owner_local[2]) * kf,
                ];
                vec3_near(PROP, "influence translation lerp", got, want, 3e-3);
                let seg = [
                    target_loc[0] - owner_local[0],
                    target_loc[1] - owner_local[1],
                    target_loc[2] - owner_local[2],
                ];
                let seg_sq = dot3(seg, seg);
                if seg_sq > 1e-6 {
                    let rel = [
                        got[0] - owner_local[0],
                        got[1] - owner_local[1],
                        got[2] - owner_local[2],
                    ];
                    let s = dot3(rel, seg) / seg_sq;
                    let residual = [
                        rel[0] - s * seg[0],
                        rel[1] - s * seg[1],
                        rel[2] - s * seg[2],
                    ];
                    assert!(
                        (-1e-3..=1.0 + 1e-3).contains(&s),
                        "{PROP}: influence {kf} blend parameter {s} off segment"
                    );
                    assert!(
                        dot3(residual, residual).sqrt() <= 3e-3,
                        "{PROP}: influence {kf} translation off segment by {:?}",
                        dot3(residual, residual).sqrt()
                    );
                }
            }
        },
    )
    .check();
}

// ---------------------------------------------------------------------------
// P-BB-08D-S09-3: TrackTo default -Z / +Y axis invariant PBT
// ---------------------------------------------------------------------------

const TRACK_PBT_SCRIPT: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let tx = baku.arg_f32("tx", 1.0)
    let ty = baku.arg_f32("ty", 2.0)
    let tz = baku.arg_f32("tz", 1.5)
    let ox = baku.arg_f32("ox", -1.0)
    let oy = baku.arg_f32("oy", -1.0)
    let oz = baku.arg_f32("oz", -1.0)
    let sx = baku.arg_f32("sx", 1.0)
    let sy = baku.arg_f32("sy", 1.0)
    let sz = baku.arg_f32("sz", 1.0)
    let target = s.box("Target", 0.2, 0.2, 0.2)?.at(tx, ty, tz)?
    let _ = s.box("Owner", 0.2, 0.2, 0.2)?.at(ox, oy, oz)?.scale(sx, sy, sz)?.constraint(.TrackTo, target, 1.0)?
}
"#;

#[test]
fn t08d_s09_track_to_default_axis_invariant_pbt() {
    const PROP: &str = "P-BB-08D-S09-3";
    let sb = Sandbox::new("t08-s09-3").expect("sandbox");
    let session = "s";
    bb_property(
        PROP,
        7,
        gens::tuple((
            gens::tuple((
                gens::f32_range(-4.0..=4.0),
                gens::f32_range(-4.0..=4.0),
                gens::f32_range(0.5..=3.5),
            )),
            gens::tuple((
                gens::f32_range(-4.0..=4.0),
                gens::f32_range(-4.0..=4.0),
                gens::f32_range(-2.0..=-0.5),
            )),
            gens::tuple((
                gens::f32_range(0.3..=2.5),
                gens::f32_range(0.3..=2.5),
                gens::f32_range(0.3..=2.5),
            )),
        )),
        |_cx, ((tx, ty, tz), (ox, oy, oz), (sx, sy, sz))| {
            let t = [f64::from(tx), f64::from(ty), f64::from(tz)];
            let o = [f64::from(ox), f64::from(oy), f64::from(oz)];
            let s = [f64::from(sx), f64::from(sy), f64::from(sz)];
            let kv = vec![
                arg_f("tx", t[0]),
                arg_f("ty", t[1]),
                arg_f("tz", t[2]),
                arg_f("ox", o[0]),
                arg_f("oy", o[1]),
                arg_f("oz", o[2]),
                arg_f("sx", s[0]),
                arg_f("sy", s[1]),
                arg_f("sz", s[2]),
            ];
            run_blood(&sb, session, TRACK_PBT_SCRIPT, true, &kv, PROP);
            let owner = inspect_object(&sb, session, "Owner", PROP);
            assert_constraint_detail(PROP, &owner, "TRACK_TO", "Target", 1.0);
            let m = json_mat4_row_major(PROP, "Owner world", &owner["world_matrix"]);
            let pos = dvec3_to_arr(m.w_axis.truncate());
            vec3_near(PROP, "TrackTo keeps owner position", pos, o, 2e-3);
            let cols = mat_columns(&m);
            let norms = [
                dot3(cols[0], cols[0]).sqrt(),
                dot3(cols[1], cols[1]).sqrt(),
                dot3(cols[2], cols[2]).sqrt(),
            ];
            vec3_near(PROP, "TrackTo keeps owner scale", norms, s, 3e-3);

            let d = norm3([t[0] - o[0], t[1] - o[1], t[2] - o[2]]);
            assert!(dot3(d, d) > 0.5, "{PROP}: degenerate direction");
            let xc = norm3(cols[0]);
            let yc = norm3(cols[1]);
            let zc = norm3(cols[2]);
            let neg_z = [-zc[0], -zc[1], -zc[2]];
            near(PROP, "TrackTo local -Z aims at target", dot3(neg_z, d), 1.0, 2e-3);
            near(PROP, "TrackTo local +Y orthogonal to view", dot3(yc, d), 0.0, 3e-3);
            let up = [0.0, 0.0, 1.0];
            let proj = [
                up[0] - dot3(up, d) * d[0],
                up[1] - dot3(up, d) * d[1],
                up[2] - dot3(up, d) * d[2],
            ];
            let proj_len = dot3(proj, proj).sqrt();
            if proj_len > 1e-2 {
                let yp = norm3(proj);
                near(
                    PROP,
                    "TrackTo local +Y follows world up projection",
                    dot3(yc, yp),
                    1.0,
                    4e-3,
                );
            }
            near(PROP, "TrackTo X/Y orthogonal", dot3(xc, yc), 0.0, 4e-3);
            near(PROP, "TrackTo X/Z orthogonal", dot3(xc, zc), 0.0, 4e-3);
            near(PROP, "TrackTo Y/Z orthogonal", dot3(yc, zc), 0.0, 4e-3);
            let det = dot3(cross3(xc, yc), zc);
            assert!(det > 0.99, "{PROP}: TrackTo basis not right-handed: det {det}");
        },
    )
    .check();
}

// ---------------------------------------------------------------------------
// P-BB-08D-S09-4: animated bone IK tracks keyed target across frames
// ---------------------------------------------------------------------------

const IK_ANIM_SCRIPT: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku, baku.BakuExt } fails { baku.BaError } {
    let seed = baku.arg_str("seed", "rig_seed.glb")
    let _ = s.import_glb(seed)?
    let rig = s.object("Rig")?
    s.armature_put(rig, [
        baku.BoneDef { name: "Root", parent: baku.BONE_ROOT, head: [0.0, 0.0, 0.0], tail: [0.0, 1.0, 0.0], roll: 0.0 },
        baku.BoneDef { name: "Mid", parent: 0, head: [0.0, 1.0, 0.0], tail: [0.0, 2.0, 0.0], roll: 0.0 },
        baku.BoneDef { name: "Tip", parent: 1, head: [0.0, 2.0, 0.0], tail: [0.0, 3.0, 0.0], roll: 0.0 }
    ])?
    let target = s.box("Target", 0.1, 0.1, 0.1)?
    let _ = target.at(0.6, 1.8, 0.0)?.key_loc(1u32, 0.6, 1.8, 0.0)?.key_loc(9u32, 1.4, 1.6, 0.0)?.interp(0u32, baku.Interp.Linear)?
    rig.add_ik("Tip", target, 3u32, 150u32)?
}
"#;

const IK_ANIM_POLE_SCRIPT: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku, baku.BakuExt } fails { baku.BaError } {
    let seed = baku.arg_str("seed", "rig_seed.glb")
    let _ = s.import_glb(seed)?
    let rig = s.object("Rig")?
    // Pre-bent unit-length 3-bone chain (0.28^2 + 0.96^2 = 1.0) matching
    // Blender 5.3's SDLS pole IK (a strictly collinear chain stays extended).
    s.armature_put(rig, [
        baku.BoneDef { name: "Root", parent: baku.BONE_ROOT, head: [0.0, 0.0, 0.0], tail: [0.28, 0.96, 0.0], roll: 0.0 },
        baku.BoneDef { name: "Mid", parent: 0, head: [0.28, 0.96, 0.0], tail: [0.28, 1.96, 0.0], roll: 0.0 },
        baku.BoneDef { name: "Tip", parent: 1, head: [0.28, 1.96, 0.0], tail: [0.0, 2.92, 0.0], roll: 0.0 }
    ])?
    let target = s.box("Target", 0.1, 0.1, 0.1)?
    let _ = target.at(0.6, 1.8, 0.0)?.key_loc(1u32, 0.6, 1.8, 0.0)?.key_loc(9u32, 1.4, 1.6, 0.0)?.interp(0u32, baku.Interp.Linear)?
    let pole = s.box("Pole", 0.1, 0.1, 0.1)?.at(2.0, 1.0, 0.0)?
    rig.add_ik_pole("Tip", target, pole, 0.0, 3u32, 200u32)?
}
"#;

#[test]
fn t08d_s09_animated_bone_ik_tracks_target_frames() {
    const PROP: &str = "P-BB-08D-S09-4";
    let sb = Sandbox::new("t08-s09-4").expect("sandbox");
    let session = "s";
    let seed = write_rig_seed_glb(&sb, "rig_seed.glb");
    run_blood(
        &sb,
        session,
        IK_ANIM_SCRIPT,
        true,
        &[arg_s("seed", &seed.to_string_lossy())],
        PROP,
    );
    let result = rpc_ok(
        &sb,
        session,
        "scene.object_inspect",
        json!({"objects": ["Rig", "Target"], "frames": [1, 3, 5, 7, 9], "bones": true}),
        PROP,
    );
    let t1 = [0.6, 1.8, 0.0];
    let t9 = [1.4, 1.6, 0.0];
    let mut first_tip = [0.0; 3];
    let mut last_tip = [0.0; 3];
    for frame in [1i64, 3, 5, 7, 9] {
        let row = frame_row(&result, frame);
        let objects = &row["objects"];
        let rig = find_object(objects, "Rig");
        let target_row = find_object(objects, "Target");
        let alpha = (frame - 1) as f64 / 8.0;
        let target_want = [
            t1[0] + (t9[0] - t1[0]) * alpha,
            t1[1] + (t9[1] - t1[1]) * alpha,
            t1[2] + (t9[2] - t1[2]) * alpha,
        ];
        let target_got = json_vec3(&target_row["location"]);
        let target_tol = if frame == 1 || frame == 9 { 1e-3 } else { 3e-3 };
        vec3_near(
            PROP,
            &format!("Target keyed location frame {frame}"),
            target_got,
            target_want,
            target_tol,
        );

        let root = find_bone(rig, "Root");
        let mid = find_bone(rig, "Mid");
        let tip = find_bone(rig, "Tip");
        let root_head = json_vec3(&root["head"]);
        let root_tail = json_vec3(&root["tail"]);
        let mid_head = json_vec3(&mid["head"]);
        let mid_tail = json_vec3(&mid["tail"]);
        let tip_head = json_vec3(&tip["head"]);
        let tip_tail = json_vec3(&tip["tail"]);
        vec3_near(
            PROP,
            &format!("Mid head on Root tail frame {frame}"),
            mid_head,
            root_tail,
            2e-3,
        );
        vec3_near(
            PROP,
            &format!("Tip head on Mid tail frame {frame}"),
            tip_head,
            mid_tail,
            2e-3,
        );
        for (bone, head, tail) in [
            ("Root", root_head, root_tail),
            ("Mid", mid_head, mid_tail),
            ("Tip", tip_head, tip_tail),
        ] {
            near(
                PROP,
                &format!("{bone} rest length frame {frame}"),
                dist3(head, tail),
                1.0,
                2e-3,
            );
        }
        let reach_err = dist3(tip_tail, target_want);
        assert!(
            reach_err <= 0.05,
            "{PROP}: IK Tip tail {tip_tail:?} missed target {target_want:?} by {reach_err} at frame {frame}"
        );
        if frame == 1 {
            first_tip = tip_tail;
        }
        if frame == 9 {
            last_tip = tip_tail;
        }
    }
    let travel = dist3(first_tip, last_tip);
    assert!(
        travel > 0.3,
        "{PROP}: IK chain did not move with animated target (Tip tail travel {travel})"
    );
}

#[test]
fn t08d_s09_animated_bone_ik_pole_prebent_tracks_target() {
    const PROP: &str = "P-BB-08D-S09-4";
    let sb = Sandbox::new("t08-s09-4-pole").expect("sandbox");
    let session = "s";
    let seed = write_rig_seed_glb(&sb, "rig_seed.glb");
    run_blood(
        &sb,
        session,
        IK_ANIM_POLE_SCRIPT,
        true,
        &[arg_s("seed", &seed.to_string_lossy())],
        PROP,
    );
    let result = rpc_ok(
        &sb,
        session,
        "scene.object_inspect",
        json!({"objects": ["Rig", "Target"], "frames": [1], "bones": true}),
        PROP,
    );
    let row = frame_row(&result, 1);
    let rig = find_object(&row["objects"], "Rig");
    let tip_tail = json_vec3(&find_bone(rig, "Tip")["tail"]);
    let reach_err = dist3(tip_tail, [0.6, 1.8, 0.0]);
    assert!(
        reach_err <= 0.05,
        "{PROP}: pole IK Tip tail {tip_tail:?} missed target [0.6, 1.8, 0.0] by {reach_err}"
    );
}

// ---------------------------------------------------------------------------
// P-BB-08D-S09-5: LinksRod chain length preservation + determinism PBT
// ---------------------------------------------------------------------------

const LINKS_ROD_SCRIPT: &str = r#"namespace ba_script // use baku;

pub fn run(s: baku.Scene) needs { baku.Baku, std.sys.Fs } fails { baku.BaError } {
    let out_path = baku.arg_str("out", "")
    let seg = baku.arg_f32("seg", 0.3)
    let gravity = baku.arg_f32("gravity", 9.81)
    let frames = baku.arg_u32("frames", 24u32)
    let substeps = baku.arg_u32("substeps", 10u32)
    let nodes: [f32] = [
        0.0, 0.0, 2.0,
        seg, 0.0, 2.0,
        seg * 2.0, 0.0, 2.0,
        seg * 3.0, 0.0, 2.0,
        seg * 4.0, 0.0, 2.0,
        seg * 5.0, 0.0, 2.0,
    ]
    let rods: [baku.LinksRod; 1] = [baku.LinksRod {
        first: 0u32,
        count: 6u32,
        closed: 0u32,
        collide: 0u32,
        radius: 0.01,
        half_width: 0.0,
        bridge: 0.0,
        kg_m: 0.05,
        stretch_n: 50000.0,
        bend: 0.0,
        bend_flat: 0.0,
        twist: 0.0,
        friction: [0.3, 0.3],
        damping: 0.2,
        layer: 0i32,
    }]
    let joints: [baku.LinksJoint; 1] = [baku.LinksJoint {
        kind: baku.BA_JOINT_POINT,
        a_kind: baku.BA_LINK_WORLD,
        a: 4294967295u32,
        b_kind: baku.BA_LINK_NODE,
        b: 0u32,
        a_at: [0.0, 0.0, 2.0],
        b_at: [0.0, 0.0, 0.0],
        a_axis: [0.0, 0.0, 1.0],
        b_axis: [0.0, 0.0, 1.0],
        limit: [0.0, 0.0],
        compliance: 0.0,
        damping: 0.0,
    }]
    let empty_f: [f32] = []
    let empty_body: [baku.LinksBody] = []
    let empty_col: [baku.LinksCollider] = []
    let empty_u32: [u32] = []
    let sim = baku.Links.new(nodes, rods, empty_body, empty_f, joints, empty_col, empty_u32, empty_u32)?
    let out_nodes: Vec<f32> = Vec.filled(18u64, 0.0)
    let no_quats: Vec<f32> = Vec.new<f32>()
    let no_poses: Vec<f32> = Vec.new<f32>()
    let cfg = baku.LinksStep { substeps: substeps, dt: 0.041666668, gravity: [0.0, 0.0, 0.0 - gravity] }
    let text = ""
    let i = 0u32
    while i < frames {
        let st = sim.step(cfg, empty_f, empty_f)?
        sim.read(mut std.Vec.view_of_mut(mut out_nodes), mut std.Vec.view_of_mut(mut no_quats), mut std.Vec.view_of_mut(mut no_poses))?
        text.push("${st.stretch} ${st.speed}")
        let k = 0u64
        while k < 18u64 {
            text.push(" ${out_nodes[k]}")
            k = k + 1u64
        }
        text.push("\n")
        i = i + 1u32
    }
    let _ = s
    sim.free()?
    let wrote: bool = try {
        std.sys.Fs.write(out_path, std.bytes.of_str(text))?
        true
    } catch {
        std.sys.IoError { .. } => false
    }
    if !wrote {
        fail baku.BaError { status: baku.BA_IO, said: "cannot write output" }
    }
}
"#;

#[test]
fn t08d_s09_links_rod_chain_length_determinism_pbt() {
    const PROP: &str = "P-BB-08D-S09-5";
    let sb = Sandbox::new("t08-s09-5").expect("sandbox");
    let session = "s";
    let frames = 24u32;
    bb_property(
        PROP,
        6,
        gens::tuple((
            gens::f32_range(0.2..=0.45),
            gens::f32_range(5.0..=12.0),
            gens::u32_range(6..=12),
        )),
        |_cx, (seg, gravity, substeps)| {
            let seg_f = f64::from(seg);
            let out1 = sb.path("rod_a.txt");
            let out2 = sb.path("rod_b.txt");
            let base = vec![
                arg_f("seg", seg_f),
                arg_f("gravity", f64::from(gravity)),
                arg_u("frames", frames),
                arg_u("substeps", substeps),
            ];
            let mut kv1 = base.clone();
            kv1.push(arg_s("out", &out1.to_string_lossy()));
            let mut kv2 = base;
            kv2.push(arg_s("out", &out2.to_string_lossy()));
            run_blood(&sb, session, LINKS_ROD_SCRIPT, true, &kv1, PROP);
            run_blood(&sb, session, LINKS_ROD_SCRIPT, true, &kv2, PROP);
            let text1 = std::fs::read_to_string(&out1)
                .unwrap_or_else(|e| panic!("{PROP}: read {}: {e}", out1.display()));
            let text2 = std::fs::read_to_string(&out2)
                .unwrap_or_else(|e| panic!("{PROP}: read {}: {e}", out2.display()));
            assert!(
                text1 == text2,
                "{PROP}: LinksRod solver not deterministic for seg={seg} gravity={gravity} substeps={substeps}"
            );
            let lines: Vec<&str> = text1.lines().collect();
            assert_eq!(lines.len(), frames as usize, "{PROP}: frame count");
            let mut last_min_z = f64::INFINITY;
            let mut final_speed = f64::INFINITY;
            for (idx, line) in lines.iter().enumerate() {
                let vals: Vec<f64> = line
                    .split_whitespace()
                    .map(|tok| {
                        tok.parse::<f64>()
                            .unwrap_or_else(|e| panic!("{PROP}: bad token {tok:?}: {e}"))
                    })
                    .collect();
                assert_eq!(vals.len(), 20, "{PROP}: expected stretch/speed + 18 coords");
                let stretch = vals[0];
                let speed = vals[1];
                assert!(
                    stretch.is_finite() && speed.is_finite(),
                    "{PROP}: non-finite stats at step {idx}: {stretch} {speed}"
                );
                assert!(
                    stretch <= 0.05 + 1e-6,
                    "{PROP}: rod stretch {stretch} exceeds 0.05 at step {idx}"
                );
                let coords: Vec<[f64; 3]> = vals[2..]
                    .as_chunks::<3>().0.iter()
                    .map(|c| [c[0], c[1], c[2]])
                    .collect();
                assert_eq!(coords.len(), 6, "{PROP}: node count");
                for (node, c) in coords.iter().enumerate() {
                    assert!(
                        c.iter().all(|v| v.is_finite()),
                        "{PROP}: non-finite node {node} at step {idx}: {c:?}"
                    );
                }
                let pinned = coords[0];
                near(PROP, "pinned node x", pinned[0], 0.0, 5e-3);
                near(PROP, "pinned node y", pinned[1], 0.0, 5e-3);
                near(PROP, "pinned node z", pinned[2], 2.0, 5e-3);
                for (edge, pair) in coords.windows(2).enumerate() {
                    let len = dist3(pair[0], pair[1]);
                    assert!(
                        (len - seg_f).abs() <= 0.05 * seg_f + 1e-4,
                        "{PROP}: rod segment {edge} length {len} != rest {seg_f} (step {idx})"
                    );
                }
                if idx + 1 == lines.len() {
                    final_speed = speed;
                    last_min_z = coords
                        .iter()
                        .map(|c| c[2])
                        .fold(f64::INFINITY, f64::min);
                }
            }
            assert!(
                final_speed < 5.0,
                "{PROP}: chain speed exploded to {final_speed}"
            );
            assert!(
                last_min_z < 1.8,
                "{PROP}: chain failed to sag below pin (min z {last_min_z}, seg {seg})"
            );
        },
    )
    .check();
}

// ---------------------------------------------------------------------------
// P-BB-08D-S09-6: frame scrub determinism PBT (matrices, bones, mesh, reopen)
// ---------------------------------------------------------------------------

const SCRUB_SCRIPT: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku, baku.BakuExt } fails { baku.BaError } {
    let seed = baku.arg_str("seed", "rig_seed.glb")
    let blend = baku.arg_str("blend", "")
    let f0 = baku.arg_u32("f0", 1u32)
    let f1 = baku.arg_u32("f1", 6u32)
    let f2 = baku.arg_u32("f2", 12u32)
    let g0 = baku.arg_f32("g0", 1.0)
    let g1 = baku.arg_f32("g1", 6.0)
    let g2 = baku.arg_f32("g2", 12.0)
    let v0 = baku.arg_f32("v0", 0.0)
    let v1 = baku.arg_f32("v1", 2.0)
    let v2 = baku.arg_f32("v2", -1.0)
    let qz = baku.arg_f32("qz", 0.5)
    let qw = baku.arg_f32("qw", 0.8660254)
    let sw = baku.arg_f32("sw", 0.5)
    let animated = s.box("Animated", 1.0, 1.0, 1.0)?
    let _ = animated.key_loc(f0, v0, 0.0, 0.0)?.key_loc(f1, v1, 0.0, 0.0)?.key_loc(f2, v2, 0.0, 0.0)?
    let _ = animated.key_scale(f0, 1.0, 1.0, 1.0)?.key_scale(f1, 1.5, 1.0, 1.0)?.key_scale(f2, 0.75, 1.0, 1.0)?
    let _ = animated.interp(0u32, baku.Interp.Linear)?
    let _ = s.import_glb(seed)?
    let rig = s.object("Rig")?
    s.armature_put(rig, [
        baku.BoneDef { name: "Root", parent: baku.BONE_ROOT, head: [0.0, 0.0, 0.0], tail: [0.0, 1.0, 0.0], roll: 0.0 },
        baku.BoneDef { name: "Mid", parent: 0, head: [0.0, 1.0, 0.0], tail: [0.0, 2.0, 0.0], roll: 0.0 },
        baku.BoneDef { name: "Tip", parent: 1, head: [0.0, 2.0, 0.0], tail: [0.0, 3.0, 0.0], roll: 0.0 }
    ])?
    let _ = rig.key_bones("", baku.BONE_LAYER_REPLACE, [g0, g1, g2], ["Root"], [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, qz, qw, 0.0, 0.0, 0.0, 1.0], [])?
    let morph = s.mesh("Morph", [0.0f32, 0.0f32, 0.0f32, 1.0f32, 0.0f32, 0.0f32, 0.0f32, 1.0f32, 0.0f32], [0u32, 1u32, 2u32])?
    let sk = morph.shape_key("Smile", [0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 1.0f32])?
    let _ = sk.key(f0, 0.0)?.key(f1, sw)?.key(f2, 1.0)?
    let _ = morph.interp(4u32, baku.Interp.Linear)?
    s.save_blend(blend, f0)?
}
"#;

#[test]
fn t08d_s09_frame_scrub_matrix_bone_mesh_roundtrip_pbt() {
    const PROP: &str = "P-BB-08D-S09-6";
    let sb = Sandbox::new("t08-s09-6").expect("sandbox");
    let session = "s";
    bb_property(
        PROP,
        4,
        gens::tuple((
            gens::u32_range(1..=4),
            gens::u32_range(6..=10),
            gens::u32_range(11..=16),
            gens::f32_range(-4.0..=4.0),
            gens::f32_range(-4.0..=4.0),
            gens::f32_range(-4.0..=4.0),
            gens::f32_range(0.0..=180.0),
            gens::f32_range(0.0..=1.0),
        )),
        |_cx, (f0, f1, f2, v0, v1, v2, deg, sw)| {
            assert!(f0 < f1 && f1 < f2, "{PROP}: generated frames not ordered");
            let seed = write_rig_seed_glb(&sb, "rig_seed.glb");
            let blend = sb.path("scrub.blend");
            let half = f64::from(deg).to_radians() * 0.5;
            let kv = vec![
                arg_s("seed", &seed.to_string_lossy()),
                arg_s("blend", &blend.to_string_lossy()),
                arg_u("f0", f0),
                arg_u("f1", f1),
                arg_u("f2", f2),
                arg_f("g0", f64::from(f0)),
                arg_f("g1", f64::from(f1)),
                arg_f("g2", f64::from(f2)),
                arg_f("v0", f64::from(v0)),
                arg_f("v1", f64::from(v1)),
                arg_f("v2", f64::from(v2)),
                arg_f("qz", half.sin()),
                arg_f("qw", half.cos()),
                arg_f("sw", f64::from(sw)),
            ];
            run_blood(&sb, session, SCRUB_SCRIPT, true, &kv, PROP);

            let forward = rpc_ok(
                &sb,
                session,
                "scene.object_inspect",
                json!({
                    "objects": ["Animated", "Morph", "Rig"],
                    "frames": [f0, f1, f2, f0],
                    "bones": true
                }),
                PROP,
            );
            let frows = forward["frames"].as_array().expect("forward frames");
            assert_eq!(frows.len(), 4, "{PROP}: frame row count");
            assert!(
                frows[0]["objects"] == frows[3]["objects"],
                "{PROP}: duplicate frame {f0} rows differ after scrubbing"
            );

            let reversed = rpc_ok(
                &sb,
                session,
                "scene.object_inspect",
                json!({
                    "objects": ["Animated", "Morph", "Rig"],
                    "frames": [f2, f1, f0],
                    "bones": true
                }),
                PROP,
            );
            for frame in [f0, f1, f2] {
                let f = i64::from(frame);
                let a = frame_row(&forward, f)["objects"].clone();
                let b = frame_row(&reversed, f)["objects"].clone();
                assert_eq!(a, b, "{PROP}: forward vs reverse row differ at frame {f}");
            }

            let key_vals = [(f0, v0), (f1, v1), (f2, v2)];
            for (frame, want) in key_vals {
                let row = frame_row(&forward, i64::from(frame));
                let objects = &row["objects"];
                let anim = find_object(objects, "Animated");
                let loc = json_vec3(&anim["location"]);
                near(
                    PROP,
                    &format!("Animated loc.x at frame {frame}"),
                    loc[0],
                    f64::from(want),
                    2e-3,
                );
                let rig = find_object(objects, "Rig");
                let root = find_bone(rig, "Root");
                let mid = find_bone(rig, "Mid");
                let tip = find_bone(rig, "Tip");
                let root_tail = json_vec3(&root["tail"]);
                let mid_head = json_vec3(&mid["head"]);
                let mid_tail = json_vec3(&mid["tail"]);
                let tip_head = json_vec3(&tip["head"]);
                let tip_tail = json_vec3(&tip["tail"]);
                vec3_near(PROP, "Mid head on Root tail", mid_head, root_tail, 2e-3);
                vec3_near(PROP, "Tip head on Mid tail", tip_head, mid_tail, 2e-3);
                let root_head = json_vec3(&root["head"]);
                for (bone, h, t) in [
                    ("Root", root_head, root_tail),
                    ("Mid", mid_head, mid_tail),
                    ("Tip", tip_head, tip_tail),
                ] {
                    near(
                        PROP,
                        &format!("{bone} rest length at frame {frame}"),
                        dist3(h, t),
                        1.0,
                        2e-3,
                    );
                }
                let rig_m = json_mat4_row_major(PROP, "Rig world", &rig["matrix_world"]);
                for entry in rig_m.to_cols_array_2d() {
                    for value in entry {
                        assert!(value.is_finite(), "{PROP}: non-finite Rig matrix");
                    }
                }
            }

            let mesh_forward = rpc_ok(
                &sb,
                session,
                "mesh.evaluate",
                json!({
                    "objects": ["Morph"],
                    "frames": [f0, f1, f2, f0],
                    "solver": "BLENDER"
                }),
                PROP,
            );
            let mres = mesh_forward["results"]
                .as_array()
                .expect("mesh.evaluate results");
            assert_eq!(mres.len(), 4, "{PROP}: mesh result count");
            assert!(
                mres[0]["positions"] == mres[3]["positions"],
                "{PROP}: duplicate frame {f0} mesh positions differ"
            );
            let mesh_rev = rpc_ok(
                &sb,
                session,
                "mesh.evaluate",
                json!({
                    "objects": ["Morph"],
                    "frames": [f2, f1, f0],
                    "solver": "BLENDER"
                }),
                PROP,
            );
            let mrev = mesh_rev["results"]
                .as_array()
                .expect("mesh.evaluate reversed results");
            assert_eq!(mrev.len(), 3, "{PROP}: reversed mesh result count");
            for (idx, row) in mrev.iter().enumerate() {
                let frame_idx = 2 - idx;
                assert!(
                    row["positions"] == mres[frame_idx]["positions"],
                    "{PROP}: reversed mesh positions differ for result {idx}"
                );
            }
            for (frame, want_w) in [(f0, 0.0f64), (f1, f64::from(sw)), (f2, 1.0)] {
                let row = mres
                    .iter()
                    .find(|r| r["frame"].as_i64() == Some(i64::from(frame)))
                    .unwrap_or_else(|| panic!("{PROP}: mesh frame {frame} missing"));
                let positions = row["positions"].as_array().expect("positions");
                assert_eq!(positions.len(), 3, "{PROP}: Morph vertex count");
                let v2 = json_vec3(&positions[2]);
                near(
                    PROP,
                    &format!("shape key weight at frame {frame}"),
                    v2[2],
                    want_w,
                    3e-3,
                );
                near(PROP, "Morph x", v2[0], 0.0, 2e-3);
                near(
                    PROP,
                    &format!("Morph shape y at frame {frame}"),
                    v2[1],
                    1.0 - want_w,
                    3e-3,
                );
            }

            // Save/reopen parity at the saved current frame.
            reset_scene(&sb, session, PROP);
            rpc_ok(
                &sb,
                session,
                "session.open",
                json!({"path": blend.to_string_lossy().into_owned()}),
                PROP,
            );
            let inspect = rpc_ok(&sb, session, "scene.inspect", json!({}), PROP);
            assert_eq!(
                inspect["frame_current"].as_i64(),
                Some(i64::from(f0)),
                "{PROP}: reopened frame_current"
            );
            let reopened = rpc_ok(
                &sb,
                session,
                "scene.object_inspect",
                json!({
                    "objects": ["Animated", "Morph", "Rig"],
                    "frames": [f0, f1, f2],
                    "bones": true
                }),
                PROP,
            );
            for frame in [f0, f1, f2] {
                let f = i64::from(frame);
                let pre_objs = &frame_row(&forward, f)["objects"];
                let post_objs = &frame_row(&reopened, f)["objects"];
                for name in ["Animated", "Morph", "Rig"] {
                    let pre_m = json_mat4_row_major(
                        PROP,
                        &format!("pre {name} {f}"),
                        &find_object(pre_objs, name)["matrix_world"],
                    );
                    let post_m = json_mat4_row_major(
                        PROP,
                        &format!("post {name} {f}"),
                        &find_object(post_objs, name)["matrix_world"],
                    );
                    dmat4_near(
                        PROP,
                        &format!("reopen {name} matrix frame {f}"),
                        &post_m,
                        &pre_m,
                        1e-5,
                    );
                }
                let pre_rig = find_object(pre_objs, "Rig");
                let post_rig = find_object(post_objs, "Rig");
                for bone in ["Root", "Mid", "Tip"] {
                    for end in ["head", "tail"] {
                        vec3_near(
                            PROP,
                            &format!("reopen {bone}.{end} frame {f}"),
                            json_vec3(&find_bone(post_rig, bone)[end]),
                            json_vec3(&find_bone(pre_rig, bone)[end]),
                            1e-5,
                        );
                    }
                }
            }
            let mesh_reopen = rpc_ok(
                &sb,
                session,
                "mesh.evaluate",
                json!({
                    "objects": ["Morph"],
                    "frames": [f0, f1, f2],
                    "solver": "BLENDER"
                }),
                PROP,
            );
            let mre = mesh_reopen["results"]
                .as_array()
                .expect("reopened mesh results");
            for frame in [f0, f1, f2] {
                let f = i64::from(frame);
                let pre_row = mres
                    .iter()
                    .find(|r| r["frame"].as_i64() == Some(f))
                    .expect("pre mesh row");
                let post_row = mre
                    .iter()
                    .find(|r| r["frame"].as_i64() == Some(f))
                    .expect("post mesh row");
                compare_positions_near(
                    PROP,
                    &format!("reopen mesh frame {f}"),
                    &post_row["positions"],
                    &pre_row["positions"],
                    1e-5,
                );
            }
        },
    )
    .check();
}

// ---------------------------------------------------------------------------
// P-BB-08D-S09-7: multi-actor clips, locks, override, delete, persistence
// ---------------------------------------------------------------------------

const TWO_ACTOR_SCRIPT: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let hero = s.box("Hero", 1.0, 1.0, 1.0)?
    let _ = hero.key_loc(1u32, 0.0, 0.0, 0.0)?.key_loc(10u32, 4.0, 0.0, 0.0)?.interp(0u32, baku.Interp.Linear)?
    let villain = s.box("Villain", 1.0, 1.0, 1.0)?
    let _ = villain.key_loc(1u32, 0.0, 2.0, 0.0)?.key_loc(10u32, -4.0, 2.0, 0.0)?.interp(0u32, baku.Interp.Linear)?
}
"#;

const SAVE_SCENE_SCRIPT: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let out = baku.arg_str("out", "")
    s.save_blend_current(out)?
}
"#;

#[test]
fn t08d_s09_multi_actor_clips_locks_override_delete_persist() {
    const PROP: &str = "P-BB-08D-S09-7";
    let sb = Sandbox::new("t08-s09-7").expect("sandbox");
    let session = "s";
    run_blood(&sb, session, TWO_ACTOR_SCRIPT, true, &[], PROP);

    rpc_ok(
        &sb,
        session,
        "anim.track.add",
        json!({"actor": "Hero", "clip": "walk", "length": 10, "fps": 24, "loop": true}),
        PROP,
    );
    rpc_ok(
        &sb,
        session,
        "anim.track.add",
        json!({"actor": "Villain", "clip": "walk", "length": 20, "fps": 30, "loop": false}),
        PROP,
    );
    rpc_ok(
        &sb,
        session,
        "anim.track.add",
        json!({"actor": "Villain", "clip": "run", "length": 15, "fps": 30, "loop": false}),
        PROP,
    );

    let r = rpc_ok(
        &sb,
        session,
        "anim.keys.set",
        json!({"actor": "Hero", "clip": "walk", "frame": 3, "author": "animator", "ease_in": "step", "ease_out": "ease"}),
        PROP,
    );
    assert_eq!(r["author"].as_str(), Some("animator"), "{PROP}: set animator");
    assert_eq!(r["ease_in"].as_str(), Some("step"), "{PROP}: ease_in");
    assert_eq!(r["ease_out"].as_str(), Some("ease"), "{PROP}: ease_out");
    rpc_ok(
        &sb,
        session,
        "anim.keys.set",
        json!({"actor": "Villain", "clip": "walk", "frame": 3, "author": "animator"}),
        PROP,
    );
    let r = rpc_ok(
        &sb,
        session,
        "anim.keys.set",
        json!({"actor": "Hero", "clip": "walk", "frame": 5, "author": "agent"}),
        PROP,
    );
    assert_eq!(r["author"].as_str(), Some("agent"), "{PROP}: agent insert");

    // Locked overwrite refused; Villain's same-named clip key is unaffected.
    rpc_err_code(
        &sb,
        session,
        "anim.keys.set",
        json!({"actor": "Hero", "clip": "walk", "frame": 3, "author": "agent", "ease_in": "auto"}),
        "INVALID_STATE",
        PROP,
    );
    let list = rpc_ok(&sb, session, "anim.keys.list", json!({}), PROP);
    assert_timeline_shape(PROP, &list);
    let hero_walk = find_track(&list, "Hero", "walk");
    let k3 = get_key(hero_walk, 3).expect("Hero/walk key 3");
    assert_eq!(k3["author"].as_str(), Some("animator"), "{PROP}: key 3 still locked");
    assert_eq!(k3["ease_in"].as_str(), Some("step"), "{PROP}: locked ease_in");
    assert_eq!(k3["ease_out"].as_str(), Some("ease"), "{PROP}: locked ease_out");
    let villain_k3 = get_key(find_track(&list, "Villain", "walk"), 3)
        .expect("Villain/walk key 3");
    assert_eq!(
        villain_k3["author"].as_str(),
        Some("animator"),
        "{PROP}: Villain key unaffected by Hero refusal"
    );

    // Forced overwrite preserves omitted ease_out.
    let r = rpc_ok(
        &sb,
        session,
        "anim.keys.set",
        json!({"actor": "Hero", "clip": "walk", "frame": 3, "author": "agent", "ease_in": "linear", "respect_animator_locks": false}),
        PROP,
    );
    assert_eq!(r["author"].as_str(), Some("agent"), "{PROP}: forced author");
    assert_eq!(r["ease_in"].as_str(), Some("linear"), "{PROP}: forced ease_in");
    assert_eq!(
        r["ease_out"].as_str(),
        Some("ease"),
        "{PROP}: omitted ease_out must be preserved on overwrite"
    );
    let list = rpc_ok(&sb, session, "anim.keys.list", json!({}), PROP);
    let k3 = get_key(find_track(&list, "Hero", "walk"), 3).expect("Hero/walk key 3");
    assert_eq!(k3["author"].as_str(), Some("agent"), "{PROP}: overwritten author");
    assert_eq!(k3["ease_out"].as_str(), Some("ease"), "{PROP}: overwritten ease_out");

    // Now that key 3 is agent-authored, direct delete succeeds.
    let r = rpc_ok(
        &sb,
        session,
        "anim.keys.delete",
        json!({"actor": "Hero", "clip": "walk", "frame": 3, "author": "agent"}),
        PROP,
    );
    assert_eq!(r["removed"].as_bool(), Some(true), "{PROP}: delete agent key");

    // Animator-locked delete refused, forced delete removes, missing key removed false.
    rpc_ok(
        &sb,
        session,
        "anim.keys.set",
        json!({"actor": "Hero", "clip": "walk", "frame": 7, "author": "animator"}),
        PROP,
    );
    rpc_err_code(
        &sb,
        session,
        "anim.keys.delete",
        json!({"actor": "Hero", "clip": "walk", "frame": 7, "author": "agent"}),
        "INVALID_STATE",
        PROP,
    );
    let r = rpc_ok(
        &sb,
        session,
        "anim.keys.delete",
        json!({"actor": "Hero", "clip": "walk", "frame": 7, "author": "agent", "respect_animator_locks": false}),
        PROP,
    );
    assert_eq!(r["removed"].as_bool(), Some(true), "{PROP}: forced delete");
    let r = rpc_ok(
        &sb,
        session,
        "anim.keys.delete",
        json!({"actor": "Hero", "clip": "walk", "frame": 99}),
        PROP,
    );
    assert_eq!(r["removed"].as_bool(), Some(false), "{PROP}: missing delete");
    let list = rpc_ok(&sb, session, "anim.keys.list", json!({}), PROP);
    let hero_walk = find_track(&list, "Hero", "walk");
    assert!(get_key(hero_walk, 3).is_none(), "{PROP}: deleted key 3 absent");
    assert!(get_key(hero_walk, 7).is_none(), "{PROP}: deleted key 7 absent");
    let k5 = get_key(hero_walk, 5).expect("Hero/walk key 5");
    assert_eq!(k5["author"].as_str(), Some("agent"), "{PROP}: key 5 kept");
    assert_eq!(
        get_key(find_track(&list, "Villain", "walk"), 3)
            .expect("Villain key 3")
            ["author"]
            .as_str(),
        Some("animator"),
        "{PROP}: Villain key still animator"
    );

    // Clip length/loop on a clip owned by a single actor plus scene frame_end sync.
    let r = rpc_ok(
        &sb,
        session,
        "anim.clip.set_length",
        json!({"actor": "Villain", "clip": "run", "length": 18, "sync_scene": true}),
        PROP,
    );
    assert_eq!(r["length"].as_i64(), Some(18), "{PROP}: run length 18");
    assert_eq!(r["scene_synced"].as_bool(), Some(true), "{PROP}: sync true");
    let insp = rpc_ok(&sb, session, "scene.inspect", json!({}), PROP);
    assert_eq!(insp["frame_end"].as_i64(), Some(18), "{PROP}: frame_end synced");
    let r = rpc_ok(
        &sb,
        session,
        "anim.clip.set_length",
        json!({"actor": "Villain", "clip": "run", "length": 12, "sync_scene": false}),
        PROP,
    );
    assert_eq!(r["length"].as_i64(), Some(12), "{PROP}: run length 12");
    assert_eq!(r["scene_synced"].as_bool(), Some(false), "{PROP}: sync false");
    let insp = rpc_ok(&sb, session, "scene.inspect", json!({}), PROP);
    assert_eq!(
        insp["frame_end"].as_i64(),
        Some(18),
        "{PROP}: unsynced length change leaves frame_end"
    );
    let r = rpc_ok(
        &sb,
        session,
        "anim.clip.set_loop",
        json!({"actor": "Villain", "clip": "run", "loop": true}),
        PROP,
    );
    assert_eq!(r["loop"].as_bool(), Some(true), "{PROP}: set_loop run true");
    let list = rpc_ok(&sb, session, "anim.keys.list", json!({}), PROP);
    assert_timeline_shape(PROP, &list);
    assert_eq!(find_track(&list, "Villain", "run")["length"].as_i64(), Some(12));
    assert_eq!(find_track(&list, "Villain", "run")["loop"].as_bool(), Some(true));
    assert_eq!(find_track(&list, "Hero", "walk")["length"].as_i64(), Some(10));
    assert_eq!(find_track(&list, "Villain", "walk")["length"].as_i64(), Some(20));

    // Save/reopen preserves timeline metadata and scene frame_end.
    let blend = sb.path("timeline.blend");
    run_blood(
        &sb,
        session,
        SAVE_SCENE_SCRIPT,
        false,
        &[arg_s("out", &blend.to_string_lossy())],
        PROP,
    );
    let pre_tracks = list["tracks"].clone();
    let pre_frame_end = insp["frame_end"].as_i64();
    reset_scene(&sb, session, PROP);
    rpc_ok(
        &sb,
        session,
        "session.open",
        json!({"path": blend.to_string_lossy().into_owned()}),
        PROP,
    );
    let post = rpc_ok(&sb, session, "anim.keys.list", json!({}), PROP);
    assert_timeline_shape(PROP, &post);
    assert_eq!(post["tracks"], pre_tracks, "{PROP}: tracks differ after reopen");
    assert_eq!(post["schema"], list["schema"], "{PROP}: schema after reopen");
    let insp_post = rpc_ok(&sb, session, "scene.inspect", json!({}), PROP);
    assert_eq!(
        insp_post["frame_end"].as_i64(),
        pre_frame_end,
        "{PROP}: frame_end after reopen"
    );
}

// ---------------------------------------------------------------------------
// P-BB-08D-S09-8: isolated suspected bug — clip length/loop ignore actor
// ---------------------------------------------------------------------------

#[test]
#[ignore = "known-bug: crates/ba-anim/src/key_author.rs:333-364 — set_clip_length and set_clip_loop ignore the actor and mutate every track with the same clip name"]
fn t08d_s09_clip_actor_scope_bug() {
    const PROP: &str = "P-BB-08D-S09-8";
    let sb = Sandbox::new("t08-s09-8").expect("sandbox");
    let session = "s";
    reset_scene(&sb, session, PROP);
    rpc_ok(
        &sb,
        session,
        "anim.track.add",
        json!({"actor": "Hero", "clip": "walk", "length": 10, "fps": 24, "loop": true}),
        PROP,
    );
    rpc_ok(
        &sb,
        session,
        "anim.track.add",
        json!({"actor": "Villain", "clip": "walk", "length": 20, "fps": 30, "loop": false}),
        PROP,
    );

    rpc_ok(
        &sb,
        session,
        "anim.clip.set_length",
        json!({"actor": "Hero", "clip": "walk", "length": 14, "sync_scene": false}),
        PROP,
    );
    let list = rpc_ok(&sb, session, "anim.keys.list", json!({}), PROP);
    let hero_len = find_track(&list, "Hero", "walk")["length"].as_i64();
    let villain_len = find_track(&list, "Villain", "walk")["length"].as_i64();
    assert_eq!(hero_len, Some(14), "{PROP}: Hero/walk length should update to 14");
    assert_eq!(
        villain_len,
        Some(20),
        "{PROP}: set_length actor=Hero must not mutate Villain/walk length (got {villain_len:?}); suspected actor-ignored bug"
    );

    rpc_ok(
        &sb,
        session,
        "anim.clip.set_loop",
        json!({"actor": "Hero", "clip": "walk", "loop": true}),
        PROP,
    );
    let list = rpc_ok(&sb, session, "anim.keys.list", json!({}), PROP);
    let hero_loop = find_track(&list, "Hero", "walk")["loop"].as_bool();
    let villain_loop = find_track(&list, "Villain", "walk")["loop"].as_bool();
    assert_eq!(hero_loop, Some(true), "{PROP}: Hero/walk loop true");
    assert_eq!(
        villain_loop,
        Some(false),
        "{PROP}: set_loop actor=Hero must not mutate Villain/walk loop (got {villain_loop:?}); suspected actor-ignored bug"
    );
}

// ---------------------------------------------------------------------------
// P-BB-08D-S09-9: driver fixture inspect / validate / evaluation / scrub
// ---------------------------------------------------------------------------

#[test]
fn t08d_s09_driver_fixture_inspect_validate_scrub() {
    const PROP: &str = "P-BB-08D-S09-9";
    let sb = Sandbox::new("t08-s09-9").expect("sandbox");
    let session = "s";
    sb.write_file("driver.blend", DRIVER_BLEND)
        .expect("write driver fixture");
    reset_scene(&sb, session, PROP);
    rpc_ok(
        &sb,
        session,
        "session.open",
        json!({"path": sb.path("driver.blend").to_string_lossy().into_owned()}),
        PROP,
    );

    let probe12 = rpc_ok(
        &sb,
        session,
        "scene.object_inspect",
        json!({"name": "Probe", "frame": 12}),
        PROP,
    );
    let probe_drivers = probe12["drivers"]
        .as_array()
        .unwrap_or_else(|| panic!("{PROP}: Probe drivers missing: {probe12}"));
    assert_eq!(probe_drivers.len(), 71, "{PROP}: Probe driver count");
    for (idx, driver) in probe_drivers.iter().enumerate() {
        let rna = driver["rna_path"].as_str().unwrap_or("");
        assert!(
            rna.starts_with("objects[\"Probe\"].animation_data.drivers["),
            "{PROP}: Probe driver {idx} rna_path {rna:?}"
        );
        assert!(
            driver["expression"].as_str().is_some_and(|e| !e.is_empty()),
            "{PROP}: Probe driver {idx} has empty expression"
        );
    }
    let simple = probe_drivers
        .iter()
        .find(|d| d["expression"].as_str() == Some("x + y * z - 0.5"))
        .unwrap_or_else(|| panic!("{PROP}: known simple expression driver missing"));
    assert_eq!(
        simple["is_simple_expression"].as_bool(),
        Some(true),
        "{PROP}: arithmetic driver must be simple: {simple}"
    );
    assert_eq!(
        simple["is_valid"].as_bool(),
        Some(true),
        "{PROP}: arithmetic driver must be valid: {simple}"
    );
    let variables = simple["variables"].as_array().expect("variables");
    assert_eq!(variables.len(), 4, "{PROP}: arithmetic driver variable count");
    for var in variables {
        assert_eq!(var["is_valid"].as_bool(), Some(true), "{PROP}: var {var}");
        let targets = var["targets"].as_array().expect("targets");
        assert!(!targets.is_empty(), "{PROP}: var targets empty: {var}");
        for target in targets {
            assert_eq!(
                target["is_valid"].as_bool(),
                Some(true),
                "{PROP}: target {target} invalid"
            );
        }
    }
    let py_driver = probe_drivers
        .iter()
        .find(|d| d["expression"].as_str() == Some("len((x, y, z, w))"))
        .unwrap_or_else(|| panic!("{PROP}: python-like driver len((x,y,z,w)) missing"));
    assert_eq!(
        py_driver["is_simple_expression"].as_bool(),
        Some(false),
        "{PROP}: tuple/len expression must not be simple"
    );
    assert_eq!(
        py_driver["is_valid"].as_bool(),
        Some(false),
        "{PROP}: tuple/len expression must be invalid"
    );

    let varhost = inspect_object(&sb, session, "VarHost", PROP);
    let vh_drivers = varhost["drivers"]
        .as_array()
        .unwrap_or_else(|| panic!("{PROP}: VarHost drivers missing"));
    assert_eq!(vh_drivers.len(), 43, "{PROP}: VarHost driver count");

    let validated_out = sb
        .ba_json(session, "scene.validate", &json!({}))
        .expect("spawn scene.validate");
    validated_out.assert_exit(PROP, 6);
    validated_out.assert_no_panic(PROP);
    validated_out.assert_no_legacy_error_codes(PROP);
    let validated = validated_out.result().expect("scene.validate result JSON");
    let issues = validated["issues"]
        .as_array()
        .unwrap_or_else(|| panic!("{PROP}: validate issues missing: {validated}"));
    let vh_issue = issues
        .iter()
        .find(|issue| issue["code"].as_str() == Some("invalid_driver") && issue["object"].as_str() == Some("VarHost"))
        .unwrap_or_else(|| panic!("{PROP}: missing VarHost invalid_driver issue: {issues:?}"));
    assert_eq!(
        vh_issue["driver_blocked"]["reason"].as_str(),
        Some("python_blocked"),
        "{PROP}: driver_blocked reason: {vh_issue}"
    );
    near(
        PROP,
        "driver_blocked evaluates_to",
        json_num(&vh_issue["driver_blocked"]["evaluates_to"]),
        0.0,
        1e-9,
    );
    assert!(
        vh_issue["message"]
            .as_str()
            .is_some_and(|m| m.contains("python_blocked")),
        "{PROP}: issue message lacks python_blocked: {vh_issue}"
    );
    assert!(
        vh_issue["fix_hint"].as_str().is_some_and(|h| !h.is_empty()),
        "{PROP}: issue lacks fix_hint: {vh_issue}"
    );

    // Driver evaluation values at frame 12.
    let props = &probe12["custom_props"];
    near(
        PROP,
        "Probe.p0 value at frame 12",
        json_num(&props["p0"]["value"]),
        -3.900_000_095_367_432,
        1e-5,
    );
    near(PROP, "Probe.p5 value at frame 12", json_num(&props["p5"]["value"]), 1.0, 1e-5);
    near(PROP, "Probe.p6 value at frame 12", json_num(&props["p6"]["value"]), 2.0, 1e-5);
    near(PROP, "Probe.p7 value at frame 12", json_num(&props["p7"]["value"]), -2.0, 1e-5);
    near(
        PROP,
        "Probe.p59 value at frame 12",
        json_num(&props["p59"]["value"]),
        0.570_559_978_485_107,
        1e-5,
    );
    // Scrub order determinism on evaluated rows and driver metadata unchanged.
    let forward = rpc_ok(
        &sb,
        session,
        "scene.object_inspect",
        json!({"objects": ["Probe"], "frames": [3, 9, 12, 3]}),
        PROP,
    );
    let frows = forward["frames"].as_array().expect("forward frames");
    assert_eq!(frows.len(), 4, "{PROP}: driver scrub row count");
    assert!(
        frows[0]["objects"] == frows[3]["objects"],
        "{PROP}: duplicate frame 3 objects differ after driver scrub"
    );
    let reversed = rpc_ok(
        &sb,
        session,
        "scene.object_inspect",
        json!({"objects": ["Probe"], "frames": [12, 9, 3]}),
        PROP,
    );
    for frame in [3i64, 9, 12] {
        let a = frame_row(&forward, frame)["objects"].clone();
        let b = frame_row(&reversed, frame)["objects"].clone();
        assert_eq!(a, b, "{PROP}: driver row differs forward vs reverse at frame {frame}");
    }
    let probe_after = inspect_object(&sb, session, "Probe", PROP);
    assert_eq!(
        probe_after["drivers"], probe12["drivers"],
        "{PROP}: driver metadata changed after scrubbing"
    );
}

#[test]
#[ignore = "known-bug: crates/ba-core/src/dom/inspect.rs:1521-1522 — custom_props are read from the authored object (and eval.rs:937 channel_field has no IDProperty path), so a sin(frame * 0.25) driver keeps its saved frame-12 value when inspected at frame 9"]
fn t08d_s09_driver_frame_dependent_custom_prop_bug() {
    const PROP: &str = "P-BB-08D-S09-9";
    let sb = Sandbox::new("t08-s09-9-driven-prop").expect("sandbox");
    let session = "s";
    sb.write_file("driver.blend", DRIVER_BLEND)
        .expect("write driver fixture");
    reset_scene(&sb, session, PROP);
    rpc_ok(
        &sb,
        session,
        "session.open",
        json!({"path": sb.path("driver.blend").to_string_lossy().into_owned()}),
        PROP,
    );

    let probe12 = rpc_ok(
        &sb,
        session,
        "scene.object_inspect",
        json!({"name": "Probe", "frame": 12}),
        PROP,
    );
    near(
        PROP,
        "Probe.p59 driven value at frame 12",
        json_num(&probe12["custom_props"]["p59"]["value"]),
        0.570_559_978_485_107,
        1e-5,
    );
    let probe9 = rpc_ok(
        &sb,
        session,
        "scene.object_inspect",
        json!({"name": "Probe", "frame": 9}),
        PROP,
    );
    let p59_9 = json_num(&probe9["custom_props"]["p59"]["value"]);
    let p59_12 = json_num(&probe12["custom_props"]["p59"]["value"]);
    near(
        PROP,
        "Probe.p59 driven value at frame 9",
        p59_9,
        0.889_036_598_443_961,
        1e-5,
    );
    assert!(
        (p59_9 - p59_12).abs() > 1e-3,
        "{PROP}: frame-dependent driver must differ between frames 9 and 12 ({p59_9} vs {p59_12})"
    );
}

#[test]
#[ignore = "known-bug: crates/ba-commands/src/native_core_ops/scene/inspect/drivers.rs:630-637 — needs_interpreter uses driver_expression_is_simple which lacks use_self handling, so valid self.location/self[...] drivers are reported invalid/python_blocked instead of only bpy_fallback"]
fn t08d_s09_driver_fixture_self_use_validity_bug() {
    const PROP: &str = "P-BB-08D-S09-9";
    let sb = Sandbox::new("t08-s09-9-selfuse").expect("sandbox");
    let session = "s";
    sb.write_file("driver.blend", DRIVER_BLEND)
        .expect("write driver fixture");
    reset_scene(&sb, session, PROP);
    rpc_ok(
        &sb,
        session,
        "session.open",
        json!({"path": sb.path("driver.blend").to_string_lossy().into_owned()}),
        PROP,
    );
    let varhost = inspect_object(&sb, session, "VarHost", PROP);
    let vh_drivers = varhost["drivers"]
        .as_array()
        .unwrap_or_else(|| panic!("{PROP}: VarHost drivers missing"));
    let invalid: Vec<&Value> = vh_drivers
        .iter()
        .filter(|d| d["is_valid"].as_bool() == Some(false))
        .collect();
    assert_eq!(
        invalid.len(),
        1,
        "{PROP}: VarHost must have exactly one invalid driver: {invalid:?}"
    );
    let bad_expr = invalid[0]["expression"].as_str().unwrap_or("");
    assert!(
        bad_expr.contains("bpy") || bad_expr.contains("context"),
        "{PROP}: expected bpy/context fallback driver, got {bad_expr:?}"
    );
}

// ---------------------------------------------------------------------------
// P-BB-08D-S09-10: scrub render pixel determinism (Workbench + CPU Cycles)
// ---------------------------------------------------------------------------

const SCRUB_RENDER_SCRIPT: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let blend = baku.arg_str("blend", "")
    let mover = s.box("Mover", 1.0, 1.0, 1.0)?
    let _ = mover.key_loc(1u32, -1.0, 0.0, 0.0)?.key_loc(5u32, 1.0, 0.0, 0.0)?.interp(0u32, baku.Interp.Linear)?
    let _ = s.light(baku.point(500.0, 0.2).at(2.0, -3.0, 3.0))?
    let _ = s.shot(baku.Shot { frame: 1u32, name: "Cam", camera: baku.camera(35.0).at(0.0, -6.0, 2.0).look_at(0.0, 0.0, 0.0) })?
    s.save_blend(blend, 1u32)?
}
"#;

#[test]
fn t08d_s09_scrub_render_pixel_determinism() {
    const PROP: &str = "P-BB-08D-S09-10";
    let sb = Sandbox::new("t08-s09-10").expect("sandbox");
    let session = "s";
    let blend = sb.path("render_scrub.blend");
    run_blood(
        &sb,
        session,
        SCRUB_RENDER_SCRIPT,
        true,
        &[arg_s("blend", &blend.to_string_lossy())],
        PROP,
    );

    let (_, wb_a) = render_workbench_png(&sb, session, "wb_a.png", 1, 32, 32, PROP);
    let (_, wb_b) = render_workbench_png(&sb, session, "wb_b.png", 5, 32, 32, PROP);
    let (_, wb_a2) = render_workbench_png(&sb, session, "wb_a2.png", 1, 32, 32, PROP);
    assert_eq!((wb_a.width, wb_a.height), (32, 32), "{PROP}: workbench dims");
    assert!(
        wb_a.non_black_frac > 0.002,
        "{PROP}: workbench frame 1 is blank ({})",
        wb_a.non_black_frac
    );
    assert!(
        images_equal(&wb_a, &wb_a2),
        "{PROP}: workbench repeated frame 1 pixels differ after scrub"
    );
    let wb_diff = image_diff(&wb_a, &wb_b).expect("workbench image diff");
    assert!(
        wb_diff.changed_frac > 0.005,
        "{PROP}: workbench frame 5 did not change ({})",
        wb_diff.changed_frac
    );

    let Some(_w) = require_cycles(PROP) else {
        return;
    };
    let (_, exr_a) = render_cycles_exr(&sb, session, "cyc_a.exr", 1, 16, 16, 1, PROP);
    let (_, exr_b) = render_cycles_exr(&sb, session, "cyc_b.exr", 5, 16, 16, 1, PROP);
    let (_, exr_a2) = render_cycles_exr(&sb, session, "cyc_a2.exr", 1, 16, 16, 1, PROP);
    assert_eq!((exr_a.width, exr_a.height), (16, 16), "{PROP}: cycles dims");
    let mean = exr_rgb_mean(&exr_a);
    assert!(
        mean[0] + mean[1] + mean[2] > 1e-4,
        "{PROP}: cycles frame is black: {mean:?}"
    );
    assert!(
        exr_pixels_equal(&exr_a, &exr_a2),
        "{PROP}: cycles repeated frame 1 pixels differ after scrub"
    );
    assert!(
        exr_differs(&exr_a, &exr_b),
        "{PROP}: cycles frame 5 identical to frame 1"
    );

    // Save/reopen reproduces identical rendered pixels at frame 1.
    reset_scene(&sb, session, PROP);
    rpc_ok(
        &sb,
        session,
        "session.open",
        json!({"path": blend.to_string_lossy().into_owned()}),
        PROP,
    );
    let insp = rpc_ok(&sb, session, "scene.inspect", json!({}), PROP);
    assert_eq!(
        insp["frame_current"].as_i64(),
        Some(1),
        "{PROP}: reopened frame_current"
    );
    let (_, wb_reopen) = render_workbench_png(&sb, session, "wb_reopen.png", 1, 32, 32, PROP);
    assert!(
        images_equal(&wb_a, &wb_reopen),
        "{PROP}: workbench frame 1 pixels differ after reopen"
    );
    let (_, exr_reopen) = render_cycles_exr(&sb, session, "cyc_reopen.exr", 1, 16, 16, 1, PROP);
    assert!(
        exr_pixels_equal(&exr_a, &exr_reopen),
        "{PROP}: cycles frame 1 pixels differ after reopen"
    );
}