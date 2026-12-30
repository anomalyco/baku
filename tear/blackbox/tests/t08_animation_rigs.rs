#![cfg(unix)]
//! T08: animation, keyframes, easing, armatures, rigs, mocap, playback and
//! timeline provenance. Every test drives only \`BA_TEAR_BIN_DIR\` \`ba\` and
//! \`ba-daemon\` across external boundaries and checks independent oracles.

use ba_tear_bb::oracles::{GlbInfo, image_diff, read_glb, read_image};
use ba_tear_bb::wire::{Bku1Frame, Bku1Reader, Bku1Writer};
use ba_tear_bb::{Daemon, DaemonOpts, Sandbox, bb_property, require_gpu};
use serde_json::{Value, json};
use std::collections::BTreeSet;
use std::fs;
use tear_pbt::prelude::*;

fn farg(v: f32) -> String {
    let mut s = format!("{v:.6}");
    while s.ends_with('0') {
        s.pop();
    }
    if s.ends_with('.') {
        s.push('0');
    }
    if s == "-0.0" { "0.0".to_owned() } else { s }
}

fn num(v: &Value) -> f64 {
    v.as_f64()
        .unwrap_or_else(|| panic!("expected number, got {v}"))
}

fn vec3(v: &Value) -> [f64; 3] {
    let arr = v
        .as_array()
        .unwrap_or_else(|| panic!("expected array of 3 numbers, got {v}"));
    assert!(arr.len() >= 3, "expected 3 numbers, got {v}");
    [num(&arr[0]), num(&arr[1]), num(&arr[2])]
}

fn quat4(v: &Value) -> [f64; 4] {
    let arr = v
        .as_array()
        .unwrap_or_else(|| panic!("expected array of 4 numbers, got {v}"));
    assert!(arr.len() >= 4, "expected 4 numbers, got {v}");
    [num(&arr[0]), num(&arr[1]), num(&arr[2]), num(&arr[3])]
}

fn qrot(q: [f64; 4], v: [f64; 3]) -> [f64; 3] {
    let [x, y, z, w] = q;
    let tx = 2.0 * (y * v[2] - z * v[1]);
    let ty = 2.0 * (z * v[0] - x * v[2]);
    let tz = 2.0 * (x * v[1] - y * v[0]);
    [
        v[0] + w * tx + (y * tz - z * ty),
        v[1] + w * ty + (z * tx - x * tz),
        v[2] + w * tz + (x * ty - y * tx),
    ]
}

fn qmul(a: [f64; 4], b: [f64; 4]) -> [f64; 4] {
    [
        a[3] * b[0] + a[0] * b[3] + a[1] * b[2] - a[2] * b[1],
        a[3] * b[1] - a[0] * b[2] + a[1] * b[3] + a[2] * b[0],
        a[3] * b[2] + a[0] * b[1] - a[1] * b[0] + a[2] * b[3],
        a[3] * b[3] - a[0] * b[0] - a[1] * b[1] - a[2] * b[2],
    ]
}

fn qnorm(q: [f64; 4]) -> [f64; 4] {
    let len = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]).sqrt();
    if len <= 1e-12 {
        [0.0, 0.0, 0.0, 1.0]
    } else {
        [q[0] / len, q[1] / len, q[2] / len, q[3] / len]
    }
}

fn add3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

fn dist3(a: [f64; 3], b: [f64; 3]) -> f64 {
    ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)).sqrt()
}

fn reset(sb: &Sandbox, session: &str, prop: &str) {
    let out = sb.ba_json(session, "session.reset", &json!({})).unwrap();
    out.assert_ok(prop);
}

fn rpc(sb: &Sandbox, session: &str, cmd: &str, params: &Value, prop: &str) -> Value {
    let out = sb.ba_json(session, cmd, params).unwrap();
    out.assert_ok(prop);
    out.result().unwrap()
}

fn rpc_err(
    sb: &Sandbox,
    session: &str,
    cmd: &str,
    params: &Value,
    prop: &str,
    code: &str,
    exit: i32,
) -> Value {
    let out = sb.ba_json(session, cmd, params).unwrap();
    out.assert_exit(prop, exit);
    let got = out.err_code();
    assert_eq!(
        got.as_deref(),
        Some(code),
        "{prop}: expected error code {code}, got {got:?}\n{}",
        out.summary()
    );
    out.err_json().unwrap()
}

fn blood_ok(sb: &Sandbox, session: &str, script: &str, extra: &[&str], prop: &str) -> Value {
    let out = sb.run_blood(session, script, extra).unwrap();
    out.assert_ok(prop);
    out.result().unwrap()
}

fn blood_args(
    sb: &Sandbox,
    session: &str,
    script: &str,
    kv: &[(&str, String)],
    prop: &str,
) -> Value {
    let refs: Vec<(&str, &str)> = kv.iter().map(|(k, v)| (*k, v.as_str())).collect();
    let out = sb
        .run_blood_args(session, script, &["--reset"], &refs)
        .unwrap();
    out.assert_ok(prop);
    out.result().unwrap()
}

fn find_object<'a>(objects: &'a Value, name: &str) -> &'a Value {
    objects
        .as_array()
        .and_then(|rows| rows.iter().find(|r| r["name"].as_str() == Some(name)))
        .unwrap_or_else(|| panic!("object row '{name}' missing in {objects}"))
}

fn frame_row(result: &Value, frame: i64) -> &Value {
    result["frames"]
        .as_array()
        .and_then(|rows| rows.iter().find(|r| r["frame"].as_i64() == Some(frame)))
        .unwrap_or_else(|| panic!("frame row {frame} missing in {result}"))
}

fn find_bone<'a>(rig_row: &'a Value, name: &str) -> &'a Value {
    rig_row["bones"]
        .as_array()
        .and_then(|bones| bones.iter().find(|b| b["name"].as_str() == Some(name)))
        .unwrap_or_else(|| panic!("bone '{name}' missing in {rig_row}"))
}

fn find_track<'a>(list: &'a Value, actor: &str, clip: &str) -> &'a Value {
    list["tracks"]
        .as_array()
        .and_then(|tracks| {
            tracks
                .iter()
                .find(|t| t["actor"].as_str() == Some(actor) && t["clip"].as_str() == Some(clip))
        })
        .unwrap_or_else(|| panic!("track {actor}/{clip} missing in {list}"))
}

fn key_at(track: &Value, frame: i32) -> &Value {
    track["keys"]
        .as_array()
        .and_then(|keys| {
            keys.iter()
                .find(|k| k["frame"].as_i64() == Some(i64::from(frame)))
        })
        .unwrap_or_else(|| panic!("key {frame} missing in {track}"))
}

// ---------------------------------------------------------------------------
// P-BB-08-1: keyframe interpolation modes & endpoint holding
// ---------------------------------------------------------------------------

const KEYFRAME_SCRIPT: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let f0 = baku.arg_u32("f0", 2u32)
    let f1 = baku.arg_u32("f1", 12u32)
    let v0 = baku.arg_f32("v0", 0.0)
    let v1 = baku.arg_f32("v1", 4.0)
    let m = baku.arg_i32("m", 0i32)
    let mode = if m == 2i32 { baku.Interp.Step } else if m == 1i32 { baku.Interp.Bezier } else { baku.Interp.Linear }
    let o = s.box("Animated", 1.0, 1.0, 1.0)?
    let _ = o.key_loc(f0, v0, 0.0, 0.0)?.key_loc(f1, v1, 0.0, 0.0)?
    let _ = o.key_scale(f0, 1.0, 1.0, 1.0)?.key_scale(f1, 2.0, 1.0, 1.0)?
    let _ = o.interp(0u32, mode)?
}
"#;

#[test]
fn p_bb_08_keyframe_interp_linear_bezier_step_oracle() {
    const PROP: &str = "P-BB-08-1";
    let sb = Sandbox::new("t08-key").expect("sandbox");
    let session = "t08key";
    bb_property(
        PROP,
        6,
        gens::tuple((
            gens::i32_range(1..=5),
            gens::f32_range(-3.0..=3.0),
            gens::f32_range(-3.0..=3.0),
            gens::i32_range(0..=2),
        )),
        |_cx, (half_gap, v0, v1, mode)| {
            let f0 = 2u32;
            let f1 = f0 + (half_gap as u32) * 2;
            let mid = (f0 + f1) / 2;
            let after = f1 + 3;
            let kv = [
                ("f0", f0.to_string()),
                ("f1", f1.to_string()),
                ("v0", farg(v0)),
                ("v1", farg(v1)),
                ("m", mode.to_string()),
            ];
            let _ = blood_args(&sb, session, KEYFRAME_SCRIPT, &kv, PROP);
            let frames = json!([1, f0, mid, f1, after]);
            let result = rpc(
                &sb,
                session,
                "scene.object_inspect",
                &json!({"objects": ["Animated"], "frames": frames}),
                PROP,
            );
            let span = f64::from(v1) - f64::from(v0);
            for frame in [
                1i64,
                i64::from(f0),
                i64::from(mid),
                i64::from(f1),
                i64::from(after),
            ] {
                let row = frame_row(&result, frame);
                let obj = find_object(&row["objects"], "Animated");
                let loc = vec3(&obj["location"]);
                let scl = vec3(&obj["scale"]);
                let f = frame as f64;
                let (exp_x, tol) = if f <= f64::from(f0) {
                    (f64::from(v0), 2e-3)
                } else if f >= f64::from(f1) {
                    (f64::from(v1), 2e-3)
                } else {
                    match mode {
                        2 => (f64::from(v0), 2e-3),
                        0 => {
                            let t = (f - f64::from(f0)) / (f64::from(f1) - f64::from(f0));
                            (f64::from(v0) + t * span, 3e-3)
                        }
                        _ => (
                            0.5 * (f64::from(v0) + f64::from(v1)),
                            0.06 * span.abs() + 3e-3,
                        ),
                    }
                };
                prop_assert!(
                    (loc[0] - exp_x).abs() <= tol,
                    "{PROP}: loc.x at frame {frame} mode {mode} = {} expected {exp_x} (tol {tol})",
                    loc[0]
                );
                if mode == 1 && f > f64::from(f0) && f < f64::from(f1) {
                    let lo = f64::from(v0).min(f64::from(v1)) - 1e-3;
                    let hi = f64::from(v0).max(f64::from(v1)) + 1e-3;
                    prop_assert!(
                        loc[0] >= lo && loc[0] <= hi,
                        "{PROP}: Bezier overshoot at frame {frame}: {} outside [{lo}, {hi}]",
                        loc[0]
                    );
                }
                let exp_s = if f <= f64::from(f0) {
                    1.0
                } else if f >= f64::from(f1) {
                    2.0
                } else {
                    match mode {
                        2 => 1.0,
                        0 => {
                            let t = (f - f64::from(f0)) / (f64::from(f1) - f64::from(f0));
                            1.0 + t
                        }
                        _ => 1.5,
                    }
                };
                let s_tol = if mode == 1 && f > f64::from(f0) && f < f64::from(f1) {
                    0.08
                } else {
                    3e-3
                };
                prop_assert!(
                    (scl[0] - exp_s).abs() <= s_tol,
                    "{PROP}: scale.x at frame {frame} mode {mode} = {} expected {exp_s}",
                    scl[0]
                );
                prop_assert!(
                    loc[1].abs() < 2e-3 && loc[2].abs() < 2e-3,
                    "{PROP}: unexpected Y/Z translation at frame {frame}: {loc:?}"
                );
            }
        },
    )
    .check();
}

// ---------------------------------------------------------------------------
// P-BB-08-7: Anim Studio timeline provenance, locks, clips, persistence
// ---------------------------------------------------------------------------

#[test]
fn p_bb_08_timeline_keys_locks_clips_persist() {
    const PROP: &str = "P-BB-08-7";
    let sb = Sandbox::new("t08-timeline").expect("sandbox");
    let session = "t08tl";
    let easings = ["auto", "linear", "step", "ease"];
    bb_property(
        PROP,
        3,
        gens::tuple((
            gens::u32_range(8..=48),
            gens::u32_range(12..=120),
            gens::i32_range(3..=9),
            gens::i32_range(11..=19),
            gens::usize_range(0..=easings.len() - 1),
        )),
        |_cx, (length, fps, k1, k2, ease_idx)| {
            let ease = easings[ease_idx];
            let actor = "Hero";
            let clip = "walk";
            reset(&sb, session, PROP);
            let base_frame_end = rpc(&sb, session, "scene.inspect", &json!({}), PROP)["frame_end"]
                .as_i64()
                .expect("scene frame_end");
            let l2 = length + 3;

            let r = rpc(
                &sb,
                session,
                "anim.track.add",
                &json!({"actor": actor, "clip": clip, "length": l2, "fps": fps, "loop": true}),
                PROP,
            );
            prop_assert_eq!(r["ok"].as_bool(), Some(true), "{PROP}: track.add {r}");
            prop_assert_eq!(r["actor"].as_str(), Some(actor), "{PROP}: actor");
            prop_assert_eq!(r["clip"].as_str(), Some(clip), "{PROP}: clip");
            prop_assert_eq!(r["length"].as_i64(), Some(i64::from(l2)), "{PROP}: length");
            prop_assert_eq!(r["loop"].as_bool(), Some(true), "{PROP}: default loop");
            prop_assert!(
                (num(&r["fps"]) - f64::from(fps)).abs() < 1e-3,
                "{PROP}: fps {} expected {fps}",
                r["fps"]
            );

            // set_length with sync_scene=false leaves frame_end, then sync_scene=true updates it.
            let r = rpc(
                &sb,
                session,
                "anim.clip.set_length",
                &json!({"actor": actor, "clip": clip, "length": l2, "sync_scene": false}),
                PROP,
            );
            prop_assert_eq!(r["scene_synced"].as_bool(), Some(false), "{PROP}: sync false");
            let fe = rpc(&sb, session, "scene.inspect", &json!({}), PROP)["frame_end"]
                .as_i64()
                .expect("frame_end");
            prop_assert_eq!(fe, base_frame_end, "{PROP}: unsynced frame_end changed");
            let r = rpc(
                &sb,
                session,
                "anim.clip.set_length",
                &json!({"actor": actor, "clip": clip, "length": length, "sync_scene": true}),
                PROP,
            );
            prop_assert_eq!(r["scene_synced"].as_bool(), Some(true), "{PROP}: sync true");
            prop_assert_eq!(r["length"].as_i64(), Some(i64::from(length)), "{PROP}: length2");
            let fe = rpc(&sb, session, "scene.inspect", &json!({}), PROP)["frame_end"]
                .as_i64()
                .expect("frame_end");
            prop_assert_eq!(fe, i64::from(length), "{PROP}: synced frame_end");

            let r = rpc(
                &sb,
                session,
                "anim.clip.set_loop",
                &json!({"actor": actor, "clip": clip, "loop": false}),
                PROP,
            );
            prop_assert_eq!(r["loop"].as_bool(), Some(false), "{PROP}: set_loop false");

            // Animator key locks an agent overwrite by default.
            let r = rpc(
                &sb,
                session,
                "anim.keys.set",
                &json!({"actor": actor, "clip": clip, "frame": k1, "author": "animator", "ease_in": ease, "ease_out": ease}),
                PROP,
            );
            prop_assert_eq!(r["author"].as_str(), Some("animator"), "{PROP}: author");
            prop_assert_eq!(r["ease_in"].as_str(), Some(ease), "{PROP}: ease_in");
            prop_assert_eq!(r["ease_out"].as_str(), Some(ease), "{PROP}: ease_out");
            let err = rpc_err(
                &sb,
                session,
                "anim.keys.set",
                &json!({"actor": actor, "clip": clip, "frame": k1, "author": "agent"}),
                PROP,
                "INVALID_STATE",
                5,
            );
            prop_assert!(
                err["error"]["fix_hint"].as_str().is_some_and(|h| !h.is_empty()),
                "{PROP}: lock refusal must carry a fix_hint: {err}"
            );
            let list = rpc(&sb, session, "anim.keys.list", &json!({}), PROP);
            let track = find_track(&list, actor, clip);
            prop_assert_eq!(key_at(track, k1)["author"].as_str(), Some("animator"), "{PROP}: lock kept");

            let r = rpc(
                &sb,
                session,
                "anim.keys.set",
                &json!({"actor": actor, "clip": clip, "frame": k1, "author": "agent", "ease_in": "linear", "ease_out": "step", "respect_animator_locks": false}),
                PROP,
            );
            prop_assert_eq!(r["author"].as_str(), Some("agent"), "{PROP}: forced overwrite");
            prop_assert_eq!(r["ease_in"].as_str(), Some("linear"), "{PROP}: forced ease_in");
            prop_assert_eq!(r["ease_out"].as_str(), Some("step"), "{PROP}: forced ease_out");

            let r = rpc(
                &sb,
                session,
                "anim.keys.delete",
                &json!({"actor": actor, "clip": clip, "frame": k1, "author": "agent"}),
                PROP,
            );
            prop_assert_eq!(r["removed"].as_bool(), Some(true), "{PROP}: delete agent key");
            let r = rpc(
                &sb,
                session,
                "anim.keys.delete",
                &json!({"actor": actor, "clip": clip, "frame": k1}),
                PROP,
            );
            prop_assert_eq!(r["removed"].as_bool(), Some(false), "{PROP}: delete missing key");

            let r = rpc(
                &sb,
                session,
                "anim.keys.set",
                &json!({"actor": actor, "clip": clip, "frame": k2, "author": "animator"}),
                PROP,
            );
            prop_assert_eq!(r["author"].as_str(), Some("animator"), "{PROP}: animator k2");
            rpc_err(
                &sb,
                session,
                "anim.keys.delete",
                &json!({"actor": actor, "clip": clip, "frame": k2}),
                PROP,
                "INVALID_STATE",
                5,
            );
            let r = rpc(
                &sb,
                session,
                "anim.keys.delete",
                &json!({"actor": actor, "clip": clip, "frame": k2, "author": "animator"}),
                PROP,
            );
            prop_assert_eq!(r["removed"].as_bool(), Some(true), "{PROP}: animator delete");

            // Leave one animator key and verify list + persistence across save/reopen.
            let k3 = k2 + 1;
            rpc(
                &sb,
                session,
                "anim.keys.set",
                &json!({"actor": actor, "clip": clip, "frame": k3, "author": "animator", "ease_in": ease, "ease_out": ease}),
                PROP,
            );
            let list = rpc(&sb, session, "anim.keys.list", &json!({}), PROP);
            prop_assert_eq!(list["schema"].as_str(), Some("baku.anim-timeline/1"), "{PROP}: schema");
            let track = find_track(&list, actor, clip);
            prop_assert_eq!(track["length"].as_i64(), Some(i64::from(length)), "{PROP}: list length");
            prop_assert!(
                (num(&track["fps"]) - f64::from(fps)).abs() < 1e-3,
                "{PROP}: list fps {} expected {fps}",
                track["fps"]
            );
            prop_assert_eq!(track["loop"].as_bool(), Some(false), "{PROP}: list loop");
            prop_assert_eq!(key_at(track, k3)["author"].as_str(), Some("animator"), "{PROP}: list key");
            let spark = track["sparkline"].as_array().expect("sparkline");
            prop_assert_eq!(
                spark.len() as i64,
                i64::from(length).clamp(1, 512),
                "{PROP}: sparkline length"
            );
            for value in spark {
                let v = num(value);
                prop_assert!(
                    v.is_finite() && (0.0..=1.0).contains(&v),
                    "{PROP}: sparkline value {v} outside [0,1]"
                );
            }

            let blend = sb.path("timeline.blend");
            let saved = rpc(
                &sb,
                session,
                "session.save",
                &json!({"path": blend.to_string_lossy()}),
                PROP,
            );
            prop_assert!(
                saved["bytes"].as_u64().is_some_and(|b| b > 0),
                "{PROP}: saved blend bytes {saved}"
            );
            reset(&sb, session, PROP);
            let opened = rpc(
                &sb,
                session,
                "session.open",
                &json!({"path": blend.to_string_lossy()}),
                PROP,
            );
            prop_assert!(
                opened["object_count"].as_u64().is_some(),
                "{PROP}: open result {opened}"
            );
            let list = rpc(&sb, session, "anim.keys.list", &json!({}), PROP);
            let track = find_track(&list, actor, clip);
            prop_assert_eq!(track["length"].as_i64(), Some(i64::from(length)), "{PROP}: reopened length");
            prop_assert_eq!(track["loop"].as_bool(), Some(false), "{PROP}: reopened loop");
            prop_assert_eq!(key_at(track, k3)["author"].as_str(), Some("animator"), "{PROP}: reopened key");
            prop_assert_eq!(key_at(track, k3)["ease_in"].as_str(), Some(ease), "{PROP}: reopened ease");
            rpc_err(
                &sb,
                session,
                "anim.keys.delete",
                &json!({"actor": actor, "clip": clip, "frame": k3}),
                PROP,
                "INVALID_STATE",
                5,
            );
            let fe = rpc(&sb, session, "scene.inspect", &json!({}), PROP)["frame_end"]
                .as_i64()
                .expect("frame_end");
            prop_assert_eq!(fe, i64::from(length), "{PROP}: reopened frame_end");
        },
    )
    .check();
}

// ---------------------------------------------------------------------------
// P-BB-08-5: anim.fullbody_ik contract, FK/COM oracle, determinism
// ---------------------------------------------------------------------------

#[test]
fn p_bb_08_fullbody_ik_contract_and_oracle() {
    const PROP: &str = "P-BB-08-5";
    let sb = Sandbox::new("t08-fbik").expect("sandbox");
    let session = "t08ik";
    let roles = [
        ("pelvis", None, [0.0, 0.0, 0.9], 0.16),
        ("spine", Some("pelvis"), [0.0, 0.0, 0.15], 0.11),
        ("l_upper_arm", Some("spine"), [0.18, 0.0, 0.12], 0.03),
        ("l_forearm", Some("l_upper_arm"), [0.25, 0.0, 0.0], 0.025),
        ("l_hand", Some("l_forearm"), [0.23, 0.0, 0.0], 0.025),
    ];
    let parents = [None, Some(0usize), Some(1), Some(2), Some(3)];
    bb_property(
        PROP,
        8,
        gens::tuple((
            gens::i32_range(4..=20),
            gens::i32_range(-8..=8),
            gens::i32_range(-8..=8),
            gens::u32_range(4..=16),
        )),
        |_cx, (dx, dy, dz, iters)| {
            let joints: Vec<Value> = roles
                .iter()
                .map(|(id, parent, local_pos, _)| {
                    json!({
                        "id": id,
                        "parent": parent,
                        "role": id,
                        "local_pos": local_pos,
                        "local_rot": [0.0, 0.0, 0.0, 1.0]
                    })
                })
                .collect();
            let target = [
                0.66 + f64::from(dx) * 0.01,
                f64::from(dy) * 0.01,
                1.17 + f64::from(dz) * 0.01,
            ];
            let params = json!({
                "joints": joints,
                "drag": {"joint_id": "l_hand", "mode": "pull", "target_pos": target},
                "pins": [],
                "balance": false,
                "floor_z": 0.0,
                "iterations": iters
            });
            let result = rpc(&sb, session, "anim.fullbody_ik", &params, PROP);
            let again = rpc(&sb, session, "anim.fullbody_ik", &params, PROP);
            prop_assert_eq!(
                &result["joints"],
                &again["joints"],
                "{PROP}: solver must be deterministic"
            );
            prop_assert_eq!(
                &result["com"],
                &again["com"],
                "{PROP}: COM must be deterministic"
            );
            prop_assert_eq!(result["support_distance"].as_f64(), Some(0.0), "{PROP}: support_distance");
            prop_assert_eq!(result["max_pin_error"].as_f64(), Some(0.0), "{PROP}: max_pin_error");
            prop_assert!(result["solve_us"].as_u64().is_some(), "{PROP}: solve_us missing");

            let out_joints = result["joints"].as_array().expect("joints array");
            prop_assert_eq!(out_joints.len(), roles.len(), "{PROP}: joint count");
            let mut world_pos: Vec<[f64; 3]> = Vec::new();
            let mut world_rot: Vec<[f64; 4]> = Vec::new();
            let mut weighted = [0.0f64; 3];
            let mut total_w = 0.0f64;
            for (i, (id, _, _, mass)) in roles.iter().enumerate() {
                let mass = *mass;
                let j = &out_joints[i];
                prop_assert_eq!(j["id"].as_str(), Some(*id), "{PROP}: joint id order at {i}");
                let lp = vec3(&j["local_pos"]);
                let lr = qnorm(quat4(&j["local_rot"]));
                let rp = vec3(&j["world_pos"]);
                prop_assert!(
                    rp.iter().all(|v| v.is_finite()),
                    "{PROP}: non-finite world_pos for {id}: {rp:?}"
                );
                let (wp, wr) = match parents[i] {
                    Some(pi) => (
                        add3(world_pos[pi], qrot(world_rot[pi], lp)),
                        qnorm(qmul(world_rot[pi], lr)),
                    ),
                    None => (lp, lr),
                };
                world_pos.push(wp);
                world_rot.push(wr);
                prop_assert!(
                    dist3(wp, rp) <= 2e-3,
                    "{PROP}: FK mismatch for {id}: world_pos {rp:?} vs oracle {wp:?}"
                );
                for (dst, value) in weighted.iter_mut().zip(wp) {
                    *dst += value * mass;
                }
                total_w += mass;
            }
            let com = vec3(&result["com"]);
            let com_oracle = [
                weighted[0] / total_w,
                weighted[1] / total_w,
                weighted[2] / total_w,
            ];
            prop_assert!(
                dist3(com, com_oracle) <= 2e-3,
                "{PROP}: COM {com:?} != weighted oracle {com_oracle:?}"
            );

            let hand = vec3(&out_joints[4]["world_pos"]);
            let initial_hand = [0.66, 0.0, 1.17];
            let d_new = dist3(hand, target);
            let d_old = dist3(initial_hand, target);
            prop_assert!(
                d_new < d_old,
                "{PROP}: drag must pull hand toward {target:?}: before {d_old}, after {d_new} ({hand:?})"
            );
        },
    )
    .check();
}

// ---------------------------------------------------------------------------
// P-BB-08-4: armature FK, keyed bone layers, bone parenting, IK, save/reopen
// ---------------------------------------------------------------------------

fn write_rig_seed_glb(sb: &Sandbox) {
    let mut bin: Vec<u8> = [0f32, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0]
        .into_iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    bin.extend([0u8; 12]);
    for _ in 0..3 {
        bin.extend([1f32, 0.0, 0.0, 0.0].into_iter().flat_map(|v| v.to_le_bytes()));
    }
    bin.extend([0f32, 0.0, 1.0, 0.0, 0.0, 1.0].into_iter().flat_map(|v| v.to_le_bytes()));
    let mut doc = serde_json::to_vec(&json!({
        "asset": {"version": "2.0"},
        "scene": 0,
        "scenes": [{"nodes": [0, 1]}],
        "nodes": [
            {"name": "Joint"},
            {"name": "RigSeedMesh", "mesh": 0, "skin": 0}
        ],
        "skins": [{"name": "Rig", "joints": [0]}],
        "buffers": [{"byteLength": bin.len()}],
        "bufferViews": [
            {"buffer": 0, "byteLength": 36},
            {"buffer": 0, "byteOffset": 36, "byteLength": 12},
            {"buffer": 0, "byteOffset": 48, "byteLength": 48},
            {"buffer": 0, "byteOffset": 96, "byteLength": 24}
        ],
        "accessors": [
            {"bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3", "min": [0, 0, 0], "max": [1, 1, 0]},
            {"bufferView": 1, "componentType": 5121, "count": 3, "type": "VEC4"},
            {"bufferView": 2, "componentType": 5126, "count": 3, "type": "VEC4"},
            {"bufferView": 3, "componentType": 5126, "count": 3, "type": "VEC2"}
        ],
        "meshes": [{
            "primitives": [{
                "attributes": {"POSITION": 0, "JOINTS_0": 1, "WEIGHTS_0": 2, "TEXCOORD_0": 3}
            }]
        }]
    }))
    .expect("encode rig seed glb json");
    doc.resize(doc.len().next_multiple_of(4), b' ');
    let mut bytes = b"glTF".to_vec();
    bytes.extend(2u32.to_le_bytes());
    bytes.extend(((28 + doc.len() + bin.len()) as u32).to_le_bytes());
    for (tag, chunk) in [(b"JSON", doc), (b"BIN\0", bin)] {
        bytes.extend((chunk.len() as u32).to_le_bytes());
        bytes.extend(tag);
        bytes.extend(chunk);
    }
    fs::write(sb.path("rig_seed.glb"), bytes).expect("write rig seed glb");
}

fn armature_script(save_path: Option<&str>) -> String {
    let save = save_path
        .map(|p| format!("    s.save_blend_current(\"{p}\")?\n"))
        .unwrap_or_default();
    format!(
        r#"use baku;
pub fn run(s: baku.Scene) needs {{ baku.Baku, baku.BakuExt }} fails {{ baku.BaError }} {{
    let seed = baku.arg_str("seed", "rig_seed.glb")
    let _ = s.import_glb(seed)?
    let rig = s.object("Rig")?
    s.armature_put(rig, [
        baku.BoneDef {{ name: "Root", parent: baku.BONE_ROOT, head: [0.0, 0.0, 0.0], tail: [0.0, 1.0, 0.0], roll: 0.0 }},
        baku.BoneDef {{ name: "Mid", parent: 0, head: [0.0, 1.0, 0.0], tail: [0.0, 2.0, 0.0], roll: 0.0 }},
        baku.BoneDef {{ name: "Tip", parent: 1, head: [0.0, 2.0, 0.0], tail: [0.0, 3.0, 0.0], roll: 0.0 }}
    ])?
    let _ = rig.key_bones("", baku.BONE_LAYER_REPLACE, [1.0, 5.0], ["Root"], [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.70710678, 0.70710678], [])?
    let prop = s.box("Prop", 0.2, 0.2, 0.2)?
    prop.parent_bone(rig, "Tip")?
{save}}}
"#
    )
}

fn assert_bone_point(
    rig_row: &Value,
    bone: &str,
    end: &str,
    expected: [f64; 3],
    tol: f64,
    prop: &str,
) {
    let b = find_bone(rig_row, bone);
    let got = vec3(&b[end]);
    assert!(
        dist3(got, expected) <= tol,
        "{prop}: bone {bone}.{end} = {got:?}, expected {expected:?} (tol {tol})"
    );
}

#[test]
fn p_bb_08_armature_fk_keyed_bones_parent_and_reopen() {
    const PROP: &str = "P-BB-08-4";
    let sb = Sandbox::new("t08-arm").expect("sandbox");
    let session = "t08arm";
    let blend = sb.path("rig.blend");
    let blend_s = blend.to_string_lossy().into_owned();
    write_rig_seed_glb(&sb);
    let script = armature_script(Some(&blend_s));
    let seed = sb.path("rig_seed.glb").to_string_lossy().into_owned();
    let _ = blood_args(&sb, session, &script, &[("seed", seed)], PROP);
    let result = rpc(
        &sb,
        session,
        "scene.object_inspect",
        &json!({"objects": ["Rig", "Prop"], "frames": [1, 3, 5], "bones": true}),
        PROP,
    );

    // Frame 1: rest pose along +Y.
    let f1 = frame_row(&result, 1);
    let rig1 = find_object(&f1["objects"], "Rig");
    let chain = |k: f64| [0.0, k, 0.0];
    assert_bone_point(rig1, "Root", "head", chain(0.0), 2e-3, PROP);
    assert_bone_point(rig1, "Root", "tail", chain(1.0), 2e-3, PROP);
    assert_bone_point(rig1, "Mid", "head", chain(1.0), 2e-3, PROP);
    assert_bone_point(rig1, "Mid", "tail", chain(2.0), 2e-3, PROP);
    assert_bone_point(rig1, "Tip", "head", chain(2.0), 2e-3, PROP);
    assert_bone_point(rig1, "Tip", "tail", chain(3.0), 2e-3, PROP);

    // Frame 5: 90 degrees about Z maps (0,k,0) -> (-k,0,0).
    let f5 = frame_row(&result, 5);
    let rig5 = find_object(&f5["objects"], "Rig");
    let rot90 = |k: f64| [-k, 0.0, 0.0];
    assert_bone_point(rig5, "Root", "head", rot90(0.0), 2e-3, PROP);
    assert_bone_point(rig5, "Root", "tail", rot90(1.0), 2e-3, PROP);
    assert_bone_point(rig5, "Mid", "head", rot90(1.0), 2e-3, PROP);
    assert_bone_point(rig5, "Mid", "tail", rot90(2.0), 2e-3, PROP);
    assert_bone_point(rig5, "Tip", "head", rot90(2.0), 2e-3, PROP);
    assert_bone_point(rig5, "Tip", "tail", rot90(3.0), 2e-3, PROP);

    // Frame 3: halfway (45 degrees) between the two keys.
    let f3 = frame_row(&result, 3);
    let rig3 = find_object(&f3["objects"], "Rig");
    let r = std::f64::consts::FRAC_1_SQRT_2;
    let rot45 = |k: f64| [-k * r, k * r, 0.0];
    assert_bone_point(rig3, "Root", "tail", rot45(1.0), 2e-2, PROP);
    assert_bone_point(rig3, "Mid", "tail", rot45(2.0), 2e-2, PROP);
    assert_bone_point(rig3, "Tip", "tail", rot45(3.0), 2e-2, PROP);

    // Prop follows the Tip bone head delta between frames 1 and 5.
    let prop1 = vec3(&find_object(&f1["objects"], "Prop")["location"]);
    let prop5 = vec3(&find_object(&f5["objects"], "Prop")["location"]);
    let prop_delta = [
        prop5[0] - prop1[0],
        prop5[1] - prop1[1],
        prop5[2] - prop1[2],
    ];
    let expected_delta = [-2.0, -2.0, 0.0];
    assert!(
        dist3(prop_delta, expected_delta) <= 2e-2,
        "{PROP}: bone-parented Prop delta {prop_delta:?}, expected {expected_delta:?}"
    );

    // Save/reopen preserves bones, keys and parented object.
    reset(&sb, session, PROP);
    let opened = rpc(
        &sb,
        session,
        "session.open",
        &json!({"path": blend.to_string_lossy()}),
        PROP,
    );
    assert!(
        opened["object_count"].as_u64().is_some(),
        "{PROP}: open {opened}"
    );
    let reopened = rpc(
        &sb,
        session,
        "scene.object_inspect",
        &json!({"objects": ["Rig"], "frames": [5], "bones": true}),
        PROP,
    );
    let rig_re = find_object(&frame_row(&reopened, 5)["objects"], "Rig");
    assert_bone_point(rig_re, "Mid", "tail", rot90(2.0), 2e-3, PROP);
    assert_bone_point(rig_re, "Tip", "tail", rot90(3.0), 2e-3, PROP);
}

#[test]
fn p_bb_08_armature_ik_pole_and_fullbody_solver() {
    const PROP: &str = "P-BB-08-4";
    let sb = Sandbox::new("t08-ik").expect("sandbox");
    let session = "t08arik";
    let script = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku, baku.BakuExt } fails { baku.BaError } {
    let seed = baku.arg_str("seed", "rig_seed.glb")
    let _ = s.import_glb(seed)?
    let rig = s.object("Rig")?
    let rig2 = rig.duplicate("Rig2")?
    let rig3 = rig.duplicate("Rig3")?
    s.armature_put(rig, [
        baku.BoneDef { name: "Root", parent: baku.BONE_ROOT, head: [0.0, 0.0, 0.0], tail: [0.0, 1.0, 0.0], roll: 0.0 },
        baku.BoneDef { name: "Mid", parent: 0, head: [0.0, 1.0, 0.0], tail: [0.0, 2.0, 0.0], roll: 0.0 },
        baku.BoneDef { name: "Tip", parent: 1, head: [0.0, 2.0, 0.0], tail: [0.0, 3.0, 0.0], roll: 0.0 }
    ])?
    let target = s.box("Target", 0.1, 0.1, 0.1)?.at(0.6, 2.0, 0.0)?
    let pole = s.box("Pole", 0.1, 0.1, 0.1)?.at(1.0, 1.0, 0.0)?
    rig.add_ik_pole("Tip", target, pole, 0.0, 3u32, 150u32)?
    s.armature_put(rig2, [
        baku.BoneDef { name: "Root", parent: baku.BONE_ROOT, head: [0.0, 0.0, 0.0], tail: [0.0, 1.0, 0.0], roll: 0.0 },
        baku.BoneDef { name: "Mid", parent: 0, head: [0.0, 1.0, 0.0], tail: [0.0, 2.0, 0.0], roll: 0.0 },
        baku.BoneDef { name: "Tip", parent: 1, head: [0.0, 2.0, 0.0], tail: [0.0, 3.0, 0.0], roll: 0.0 }
    ])?
    s.solve_fullbody_ik(rig2, 5u32, "Mid", 2u32, [1.2, 1.0, 0.0], 100u32)?
    s.armature_put(rig3, [
        baku.BoneDef { name: "Root", parent: baku.BONE_ROOT, head: [0.0, 0.0, 0.0], tail: [0.0, 1.0, 0.0], roll: 0.0 },
        baku.BoneDef { name: "Mid", parent: 0, head: [0.0, 1.0, 0.0], tail: [0.0, 2.0, 0.0], roll: 0.0 },
        baku.BoneDef { name: "Tip", parent: 1, head: [0.0, 2.0, 0.0], tail: [0.0, 3.0, 0.0], roll: 0.0 }
    ])?
    s.solve_fullbody_ik(rig3, 5u32, "Mid", 2u32, [10.0, 1.0, 0.0], 100u32)?
}
"#;
    write_rig_seed_glb(&sb);
    let seed = sb.path("rig_seed.glb").to_string_lossy().into_owned();
    let _ = blood_args(&sb, session, script, &[("seed", seed)], PROP);
    let result = rpc(
        &sb,
        session,
        "scene.object_inspect",
        &json!({"objects": ["Rig", "Rig2", "Rig3"], "frames": [1, 5], "bones": true}),
        PROP,
    );

    // Rig: pole IK reaches target with bone lengths preserved.
    let f1 = frame_row(&result, 1);
    let rig = find_object(&f1["objects"], "Rig");
    let tip = find_bone(rig, "Tip");
    let tip_tail = vec3(&tip["tail"]);
    let target = [0.6, 2.0, 0.0];
    assert!(
        dist3(tip_tail, target) < 0.05,
        "{PROP}: pole IK Tip tail {tip_tail:?} did not reach {target:?}"
    );
    for (bone, rest_len) in [("Root", 1.0), ("Mid", 1.0), ("Tip", 1.0)] {
        let b = find_bone(rig, bone);
        let len = dist3(vec3(&b["head"]), vec3(&b["tail"]));
        assert!(
            (len - rest_len).abs() < 2e-3,
            "{PROP}: bone {bone} length {len} != {rest_len}"
        );
    }

    // Rig2: solve_fullbody_ik two-bone chain reaches target.
    let f5 = frame_row(&result, 5);
    let rig2 = find_object(&f5["objects"], "Rig2");
    let mid2 = find_bone(rig2, "Mid");
    let mid2_tail = vec3(&mid2["tail"]);
    let target2 = [1.2, 1.0, 0.0];
    assert!(
        dist3(mid2_tail, target2) < 0.05,
        "{PROP}: fullbody IK Mid tail {mid2_tail:?} did not reach {target2:?}"
    );
    let mid2_len = dist3(vec3(&mid2["head"]), mid2_tail);
    assert!(
        (mid2_len - 1.0).abs() < 2e-3,
        "{PROP}: Rig2 Mid length {mid2_len}"
    );

    // Rig3: unreachable target extends the chain straight to its maximum reach.
    let rig3 = find_object(&f5["objects"], "Rig3");
    let root3 = find_bone(rig3, "Root");
    let mid3 = find_bone(rig3, "Mid");
    let root_head = vec3(&root3["head"]);
    let mid3_tail = vec3(&mid3["tail"]);
    let reach = dist3(root_head, mid3_tail);
    assert!(
        (1.95..=2.05).contains(&reach),
        "{PROP}: unreachable IK must extend to max reach 2.0, got {reach}"
    );
    let dir = [
        mid3_tail[0] - root_head[0],
        mid3_tail[1] - root_head[1],
        mid3_tail[2] - root_head[2],
    ];
    let dir_len = (dir[0] * dir[0] + dir[1] * dir[1] + dir[2] * dir[2]).sqrt();
    let target_dir = [10.0f64, 1.0, 0.0];
    let target_len = (target_dir[0] * target_dir[0] + target_dir[1] * target_dir[1]).sqrt();
    let dot = (dir[0] * target_dir[0] + dir[1] * target_dir[1]) / (dir_len * target_len);
    assert!(
        dot > 0.95,
        "{PROP}: unreachable chain direction {dir:?} not aligned with target {target_dir:?} (dot {dot})"
    );
}

// ---------------------------------------------------------------------------
// P-BB-08-8: weight transfer, game-rig reduction and poke-through audit
// ---------------------------------------------------------------------------

#[test]
fn p_bb_08_weight_transfer_reduce_and_rigid_skin_deformation() {
    const PROP: &str = "P-BB-08-8";
    let sb = Sandbox::new("t08-weights").expect("sandbox");
    let session = "t08w";
    let script = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku, baku.BakuExt } fails { baku.BaError } {
    let seed = baku.arg_str("seed", "rig_seed.glb")
    let _ = s.import_glb(seed)?
    let rig = s.object("Rig")?
    s.armature_put(rig, [
        baku.BoneDef { name: "pelvis", parent: baku.BONE_ROOT, head: [0.0, 0.0, 0.0], tail: [0.0, 1.0, 0.0], roll: 0.0 },
        baku.BoneDef { name: "upperarm_l", parent: 0, head: [0.0, 1.0, 0.0], tail: [0.0, 2.0, 0.0], roll: 0.0 },
        baku.BoneDef { name: "upperarm_twist_l", parent: 1, head: [0.0, 2.0, 0.0], tail: [0.0, 3.0, 0.0], roll: 0.0 }
    ])?
    let body = s.mesh("Body",
        [-0.5f32, 0.0f32, 0.0f32,  0.5f32, 0.0f32, 0.0f32,  0.5f32, 2.0f32, 0.0f32,  -0.5f32, 2.0f32, 0.0f32],
        [0u32, 1u32, 2u32, 0u32, 2u32, 3u32])?
    let _ = body.vertex_group("pelvis", [1.0f32, 1.0f32, 0.0f32, 0.0f32])?
    let _ = body.vertex_group("upperarm_l", [0.0f32, 0.0f32, 0.7f32, 0.7f32])?
    let _ = body.vertex_group("upperarm_twist_l", [0.0f32, 0.0f32, 0.3f32, 0.3f32])?
    let _ = s.mesh("Garment",
        [-0.5f32, 0.0f32, 0.01f32,  0.5f32, 0.0f32, 0.01f32,  0.5f32, 2.0f32, 0.01f32,  -0.5f32, 2.0f32, 0.01f32],
        [0u32, 1u32, 2u32, 0u32, 2u32, 3u32])?
    let _ = s.mesh("Shell",
        [-0.5f32, 0.0f32, 0.02f32,  0.5f32, 0.0f32, 0.02f32,  0.5f32, 2.0f32, 0.02f32,  -0.5f32, 2.0f32, 0.02f32],
        [0u32, 1u32, 2u32, 0u32, 2u32, 3u32])?
}
"#;
    write_rig_seed_glb(&sb);
    let seed = sb.path("rig_seed.glb").to_string_lossy().into_owned();
    let _ = blood_args(&sb, session, script, &[("seed", seed)], PROP);

    let smooth = rpc(
        &sb,
        session,
        "rig.transfer_weights",
        &json!({
            "source": "Body",
            "target": "Garment",
            "armature": "Rig",
            "mode": "smooth",
            "max_influences": 4,
            "min_normal_dot": -1.0,
            "smooth_iters": 0,
            "bind_armature": true,
            "check_poke_through": true
        }),
        PROP,
    );
    assert_eq!(
        smooth["ok"].as_bool(),
        Some(true),
        "{PROP}: smooth {smooth}"
    );
    assert_eq!(smooth["vertices"].as_u64(), Some(4), "{PROP}: vertices");
    assert_eq!(smooth["armature"].as_str(), Some("Rig"), "{PROP}: armature");
    assert_eq!(
        smooth["fallback_vertices"].as_u64(),
        Some(0),
        "{PROP}: fallbacks"
    );
    let groups = smooth["groups_assigned"].as_u64().expect("groups_assigned");
    assert!(
        (1..=3).contains(&groups),
        "{PROP}: groups_assigned {groups}"
    );
    let proj = smooth["max_projection_distance_m"]
        .as_f64()
        .expect("projection distance");
    assert!(
        (0.0..=0.05).contains(&proj),
        "{PROP}: projection distance {proj}"
    );
    assert!(
        smooth["modifier"].as_str().is_some_and(|s| !s.is_empty()),
        "{PROP}: modifier name missing {smooth}"
    );
    assert_eq!(
        smooth["poke_through"]["penetrating_triangles"].as_u64(),
        Some(0),
        "{PROP}: parallel open garment must not report poke-through {smooth}"
    );

    let reduced = rpc(
        &sb,
        session,
        "rig.reduce_game_rig",
        &json!({"object": "Garment", "preset": "ue_mannequin", "armature": "Rig", "max_influences": 2}),
        PROP,
    );
    assert_eq!(
        reduced["ok"].as_bool(),
        Some(true),
        "{PROP}: reduce {reduced}"
    );
    assert_eq!(
        reduced["vertices"].as_u64(),
        Some(4),
        "{PROP}: reduce vertices"
    );
    let before = reduced["groups_before"].as_u64().expect("groups_before");
    let after = reduced["groups_after"].as_u64().expect("groups_after");
    assert!(
        before >= 1 && after >= 1 && (1..=2).contains(&after) && after <= before,
        "{PROP}: groups {before}->{after}"
    );
    let bones = reduced["bones"].as_array().expect("bones array");
    assert_eq!(
        bones.len() as u64,
        after,
        "{PROP}: bones length {bones:?} vs groups_after {after}"
    );
    assert!(
        bones.iter().any(|b| b.as_str() == Some("upperarm_l")),
        "{PROP}: reduced bones must contain upperarm_l: {bones:?}"
    );

    let single = rpc(
        &sb,
        session,
        "rig.transfer_weights",
        &json!({
            "source": "Body",
            "target": "Shell",
            "armature": "Rig",
            "mode": "single_bone",
            "single_bone": "upperarm_l",
            "max_influences": 1,
            "bind_armature": true
        }),
        PROP,
    );
    assert_eq!(
        single["mode"].as_str(),
        Some("single_bone"),
        "{PROP}: single mode"
    );
    assert_eq!(
        single["groups_assigned"].as_u64(),
        Some(1),
        "{PROP}: single group {single}"
    );
    assert_eq!(
        single["fallback_vertices"].as_u64(),
        Some(0),
        "{PROP}: single fallback"
    );

    let pose_script = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku, baku.BakuExt } fails { baku.BaError } {
    let rig = s.object("Rig")?
    s.armature_set_bone_pose(rig, "upperarm_l", 1u32, [0.0, 0.0, 0.0, 1.0])?
    s.armature_set_bone_pose(rig, "upperarm_l", 2u32, [0.0, 0.0, 0.7071068, 0.7071068])?
}
"#;
    blood_ok(&sb, session, pose_script, &[], PROP);
    let ev = rpc(
        &sb,
        session,
        "mesh.evaluate",
        &json!({"objects": ["Shell"], "frames": [1, 2], "solver": "BLENDER"}),
        PROP,
    );
    let results = ev["results"].as_array().expect("mesh.evaluate results");
    assert_eq!(results.len(), 2, "{PROP}: two evaluated frames");
    let row_for = |frame: i64| -> &Value {
        results
            .iter()
            .find(|r| r["frame"].as_i64() == Some(frame))
            .unwrap_or_else(|| panic!("{PROP}: frame {frame} missing in {ev}"))
    };
    let pos_of = |row: &Value| -> Vec<[f64; 3]> {
        row["positions"]
            .as_array()
            .expect("positions")
            .iter()
            .map(vec3)
            .collect()
    };
    let p1 = pos_of(row_for(1));
    let p2 = pos_of(row_for(2));
    assert_eq!(p1.len(), 4, "{PROP}: evaluated vertex count");
    assert_eq!(p2.len(), 4, "{PROP}: evaluated vertex count");
    for p in &p1 {
        assert!(
            (p[2] - 0.02).abs() < 2e-3,
            "{PROP}: rest evaluated vertex {p:?} not at Shell z=0.02"
        );
    }
    let max_move = p1
        .iter()
        .zip(&p2)
        .map(|(a, b)| dist3(*a, *b))
        .fold(0.0f64, f64::max);
    assert!(
        max_move > 0.1,
        "{PROP}: single-bone skin must deform Shell, max move {max_move}"
    );
    for (i, a) in p1.iter().enumerate() {
        for (j, b) in p1.iter().enumerate().skip(i + 1) {
            let d1 = dist3(*a, *b);
            let d2 = dist3(p2[i], p2[j]);
            assert!(
                (d1 - d2).abs() < 2e-3,
                "{PROP}: single-bone deformation must be rigid: edge {i}-{j} {d1} -> {d2}"
            );
        }
    }
}

#[test]
fn p_bb_08_poke_through_shell_penetration_oracle() {
    const PROP: &str = "P-BB-08-8";
    let sb = Sandbox::new("t08-poke").expect("sandbox");
    let session = "t08poke";
    let script = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let gsize = baku.arg_f32("gsize", 1.0)
    let _ = s.box("Body", 1.0, 1.0, 1.0)?
    let _ = s.box("Garment", gsize, gsize, gsize)?
}
"#;
    bb_property(PROP, 6, gens::i32_range(-12..=12), |_cx, raw| {
        let signed = if raw.abs() < 4 {
            if raw >= 0 { 4 } else { -4 }
        } else {
            raw
        };
        let gsize = 1.0f32 - 2.0 * (signed as f32) / 1000.0;
        let kv = [("gsize", farg(gsize))];
        let _ = blood_args(&sb, session, script, &kv, PROP);
        let info = rpc(
            &sb,
            session,
            "scene.object_inspect",
            &json!({"objects": ["Body", "Garment"], "frames": [1]}),
            PROP,
        );
        let row = frame_row(&info, 1);
        let body = find_object(&row["objects"], "Body");
        let garment = find_object(&row["objects"], "Garment");
        let body_min = vec3(&body["world_bbox"]["min"]);
        let body_max = vec3(&body["world_bbox"]["max"]);
        let garment_min = vec3(&garment["world_bbox"]["min"]);
        let garment_max = vec3(&garment["world_bbox"]["max"]);
        let separation = ((body_max[0] - body_min[0]) - (garment_max[0] - garment_min[0])) / 2.0;
        let out = sb
            .ba_json(
                session,
                "rig.check_poke_through",
                &json!({
                    "body": "Body",
                    "garment": "Garment",
                    "evaluated": true,
                    "shell_thickness_m": 0.05,
                    "tolerance_m": 0.0005
                }),
            )
            .expect("rig.check_poke_through");
        let report = out.result().expect("poke-through report");
        let expected_exit = if report["ok"].as_bool() == Some(true) { 0 } else { 6 };
        out.assert_exit(PROP, expected_exit);
        let triangles = report["penetrating_triangles"]
            .as_u64()
            .expect("penetrating_triangles");
        let max_mm = num(&report["max_penetration_mm"]);
        let samples = report["samples"].as_array().expect("samples");
        prop_assert!(
            samples.len() <= 16,
            "{PROP}: too many samples {}",
            samples.len()
        );
        prop_assert!(
            report["check_us"].as_u64().is_some(),
            "{PROP}: check_us missing"
        );
        prop_assert_eq!(
            report["ok"].as_bool(),
            Some(triangles == 0),
            "{PROP}: ok flag"
        );
        if separation > 0.0015 {
            prop_assert!(
                triangles > 0,
                "{PROP}: body protruding {:.2} mm must report poke-through: {report}",
                separation * 1000.0
            );
            let expected_mm = separation * 1000.0;
            prop_assert!(
                (max_mm - expected_mm).abs() <= 2.5,
                "{PROP}: max_penetration_mm {max_mm} != geometric separation {expected_mm}"
            );
        } else {
            prop_assert!(
                separation < 0.0,
                "{PROP}: generator produced near-zero separation {separation}"
            );
            prop_assert_eq!(
                triangles,
                0,
                "{PROP}: enclosed body must not poke through: {report}"
            );
            prop_assert_eq!(max_mm, 0.0, "{PROP}: clean max_penetration_mm");
        }
    })
    .check();
}

// ---------------------------------------------------------------------------
// P-BB-08-6: mocap BVH -> bmot v1 roundtrip, info, corruption rejection
// ---------------------------------------------------------------------------

const BVH_HIERARCHY: &str = "HIERARCHY
ROOT Hips
{
  OFFSET 0 1 0
  CHANNELS 6 Xposition Yposition Zposition Zrotation Xrotation Yrotation
  JOINT Spine
  {
    OFFSET 0 0.5 0
    CHANNELS 3 Zrotation Xrotation Yrotation
    JOINT Head
    {
      OFFSET 0 0.5 0
      CHANNELS 3 Zrotation Xrotation Yrotation
      End Site
      {
        OFFSET 0 0.2 0
      }
    }
  }
}
MOTION
";

fn build_bvh(frames: u32, yaw_deg: i32, shift_x: i32) -> String {
    let mut text = String::from(BVH_HIERARCHY);
    text.push_str(&format!("Frames: {frames}\nFrame Time: 0.0333333\n"));
    for f in 0..frames {
        let x = f64::from(shift_x) * 0.01 + f64::from(f) * 0.1;
        let zrot = f64::from(yaw_deg) + f64::from(f) * 15.0;
        let spine = f64::from(f) * 5.0;
        text.push_str(&format!(
            "{x:.5} 1.0 0.0 {zrot:.5} 0.0 0.0  {spine:.5} 0.0 0.0  0.0 10.0 0.0\n"
        ));
    }
    text
}

fn u32_at(bytes: &[u8], off: usize) -> u32 {
    u32::from_le_bytes(bytes[off..off + 4].try_into().expect("u32 slice"))
}

fn f32_at(bytes: &[u8], off: usize) -> f32 {
    f32::from_le_bytes(bytes[off..off + 4].try_into().expect("f32 slice"))
}

#[test]
fn p_bb_08_mocap_bvh_to_bmot_v1_oracle() {
    const PROP: &str = "P-BB-08-6";
    let sb = Sandbox::new("t08-mocap").expect("sandbox");
    let session = "t08mocap";
    bb_property(
        PROP,
        4,
        gens::tuple((
            gens::u32_range(2..=8),
            gens::bool(),
            gens::i32_range(0..=90),
            gens::i32_range(0..=20),
        )),
        |_cx, (frames, looping, yaw, shift)| {
            let bvh = build_bvh(frames, yaw, shift);
            let out_path = sb.path("clip.bmot");
            let out_s = out_path.to_string_lossy().into_owned();
            let imported = rpc(
                &sb,
                session,
                "mocap.import_bvh",
                &json!({
                    "bvh_text": bvh,
                    "out_path": out_s,
                    "unit_scale": 1.0,
                    "looping": looping
                }),
                PROP,
            );
            prop_assert_eq!(
                imported["ok"].as_bool(),
                Some(true),
                "{PROP}: import {imported}"
            );
            prop_assert_eq!(
                imported["rig_kind"].as_str(),
                Some("bvh"),
                "{PROP}: rig_kind"
            );
            prop_assert_eq!(
                imported["frame_count"].as_u64(),
                Some(u64::from(frames)),
                "{PROP}: frames"
            );
            prop_assert_eq!(imported["joint_count"].as_u64(), Some(3), "{PROP}: joints");
            prop_assert_eq!(
                imported["out_path"].as_str(),
                Some(out_s.as_str()),
                "{PROP}: out_path"
            );
            prop_assert!(
                imported["applied"].is_null(),
                "{PROP}: applied must be null"
            );

            let bytes = fs::read(&out_path).expect("read bmot");
            prop_assert!(bytes.len() >= 128, "{PROP}: short bmot {}", bytes.len());
            prop_assert_eq!(
                imported["bytes"].as_u64(),
                Some(bytes.len() as u64),
                "{PROP}: bytes"
            );
            prop_assert_eq!(&bytes[0..4], &b"BMOT"[..], "{PROP}: magic");
            prop_assert_eq!(u32_at(&bytes, 4), 1, "{PROP}: version");
            let flags = u32_at(&bytes, 8);
            prop_assert_eq!(flags & !0x7, 0, "{PROP}: unknown flag bits {flags:#x}");
            prop_assert_eq!(flags & 4 != 0, looping, "{PROP}: looping flag {flags:#x}");
            let fps = f64::from(f32_at(&bytes, 12));
            prop_assert!(
                fps.is_finite() && (fps - 30.0).abs() < 0.05,
                "{PROP}: header fps {fps}"
            );
            prop_assert_eq!(u32_at(&bytes, 16), frames, "{PROP}: header frame_count");
            prop_assert_eq!(u32_at(&bytes, 20), 3, "{PROP}: header joint_count");
            prop_assert_eq!(u32_at(&bytes, 24), 0, "{PROP}: blendshape_count");
            prop_assert_eq!(u32_at(&bytes, 28), 4, "{PROP}: rig_kind BVH");
            prop_assert!(
                bytes[32..96].iter().all(|&b| b == 0),
                "{PROP}: reserved header bytes must be zero"
            );
            let digest = blake3::hash(&bytes[128..]);
            prop_assert_eq!(
                &bytes[96..128],
                digest.as_bytes().as_slice(),
                "{PROP}: payload digest mismatch"
            );
            let file_hash = blake3::hash(&bytes).to_hex().to_string();
            prop_assert_eq!(
                imported["blake3"].as_str(),
                Some(file_hash.as_str()),
                "{PROP}: blake3"
            );
            prop_assert!(
                (num(&imported["fps"]) - fps).abs() < 1e-3,
                "{PROP}: result fps vs header fps"
            );

            let info = rpc(&sb, session, "mocap.info", &json!({"path": out_s}), PROP);
            prop_assert_eq!(info["ok"].as_bool(), Some(true), "{PROP}: info {info}");
            prop_assert_eq!(info["version"].as_u64(), Some(1), "{PROP}: info version");
            prop_assert_eq!(
                info["rig_kind"].as_str(),
                Some("bvh"),
                "{PROP}: info rig_kind"
            );
            prop_assert_eq!(
                info["frame_count"].as_u64(),
                Some(u64::from(frames)),
                "{PROP}: info frames"
            );
            prop_assert_eq!(info["joint_count"].as_u64(), Some(3), "{PROP}: info joints");
            prop_assert_eq!(
                info["looping"].as_bool(),
                Some(looping),
                "{PROP}: info looping"
            );
            prop_assert_eq!(
                info["bytes"].as_u64(),
                Some(bytes.len() as u64),
                "{PROP}: info bytes"
            );
            prop_assert_eq!(
                info["blake3"].as_str(),
                Some(file_hash.as_str()),
                "{PROP}: info blake3"
            );
            let payload_hex = digest.to_hex().to_string();
            prop_assert_eq!(
                info["payload_blake3"].as_str(),
                Some(payload_hex.as_str()),
                "{PROP}: info payload_blake3"
            );
            let names: Vec<&str> = info["joint_names"]
                .as_array()
                .expect("joint_names")
                .iter()
                .map(|v| v.as_str().unwrap_or(""))
                .collect();
            prop_assert_eq!(
                names,
                vec!["Hips", "Spine", "Head"],
                "{PROP}: joint names {names:?}"
            );
            let duration = (f64::from(frames) - 1.0) / fps;
            prop_assert!(
                (num(&info["duration_s"]) - duration).abs() <= 2e-3,
                "{PROP}: duration {} expected {duration}",
                info["duration_s"]
            );
        },
    )
    .check();
}

// ---------------------------------------------------------------------------
// P-BB-08-12: animation persistence across .blend save/reopen and GLB export
// ---------------------------------------------------------------------------

const PERSIST_SCRIPT: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let f0 = baku.arg_u32("f0", 2u32)
    let f1 = baku.arg_u32("f1", 12u32)
    let v0 = baku.arg_f32("v0", 0.0)
    let v1 = baku.arg_f32("v1", 4.0)
    let s0 = baku.arg_f32("s0", 1.0)
    let o = s.box("Animated", 1.0, 1.0, 1.0)?
    let _ = o.key_loc(f0, v0, 0.0, 0.0)?.key_loc(f1, v1, 0.0, 0.0)?
    let _ = o.key_scale(f0, s0, 1.0, 1.0)?.key_scale(f1, 1.5, 1.0, 1.0)?
    let _ = o.key_rot(f0, 0.0, 0.0, 0.0)?.key_rot(f1, 0.0, 0.0, 1.5707963)?
    let _ = o.interp(0u32, baku.Interp.Linear)?
    s.fps(24u32)?
}
"#;

fn glb_f32_values(glb: &GlbInfo, accessor: usize) -> Vec<f32> {
    let acc = &glb.json["accessors"][accessor];
    let count = acc["count"].as_u64().expect("accessor count") as usize;
    let comps = match acc["type"].as_str().expect("accessor type") {
        "SCALAR" => 1usize,
        "VEC2" => 2,
        "VEC3" => 3,
        "VEC4" => 4,
        other => panic!("unsupported accessor type {other}"),
    };
    let bv_idx = acc["bufferView"].as_u64().expect("bufferView") as usize;
    let bv = &glb.json["bufferViews"][bv_idx];
    let start = bv["byteOffset"].as_u64().unwrap_or(0) as usize
        + acc["byteOffset"].as_u64().unwrap_or(0) as usize;
    let stride = bv["byteStride"]
        .as_u64()
        .map(|v| v as usize)
        .unwrap_or(comps * 4);
    let mut out = Vec::with_capacity(count * comps);
    for i in 0..count {
        for c in 0..comps {
            let off = start + i * stride + c * 4;
            out.push(f32::from_le_bytes(
                glb.bin[off..off + 4].try_into().expect("glb float slice"),
            ));
        }
    }
    out
}

#[test]
fn p_bb_08_animation_persists_blend_and_glb_export() {
    const PROP: &str = "P-BB-08-12";
    let sb = Sandbox::new("t08-persist").expect("sandbox");
    let session = "t08persist";
    bb_property(
        PROP,
        4,
        gens::tuple((
            gens::u32_range(2..=4),
            gens::u32_range(1..=4),
            gens::f32_range(-2.0..=2.0),
            gens::f32_range(-2.0..=2.0),
            gens::f32_range(0.5..=1.2),
        )),
        |_cx, (f0, half_gap, v0, v1, s0)| {
            let f1 = f0 + half_gap * 2;
            let mid = (f0 + f1) / 2;
            let kv = [
                ("f0", f0.to_string()),
                ("f1", f1.to_string()),
                ("v0", farg(v0)),
                ("v1", farg(v1)),
                ("s0", farg(s0)),
            ];
            let _ = blood_args(&sb, session, PERSIST_SCRIPT, &kv, PROP);
            let blend = sb.path("persist.blend");
            let saved = rpc(
                &sb,
                session,
                "session.save",
                &json!({"path": blend.to_string_lossy()}),
                PROP,
            );
            prop_assert!(
                saved["bytes"].as_u64().is_some_and(|b| b > 0),
                "{PROP}: save {saved}"
            );
            reset(&sb, session, PROP);
            let opened = rpc(
                &sb,
                session,
                "session.open",
                &json!({"path": blend.to_string_lossy()}),
                PROP,
            );
            prop_assert!(
                opened["object_count"].as_u64().is_some(),
                "{PROP}: open {opened}"
            );
            let inspected = rpc(
                &sb,
                session,
                "scene.object_inspect",
                &json!({"objects": ["Animated"], "frames": [f0, mid, f1]}),
                PROP,
            );
            let expected_x = |f: u32| -> f64 {
                if f >= f1 {
                    f64::from(v1)
                } else if f <= f0 {
                    f64::from(v0)
                } else {
                    let t = f64::from(f - f0) / f64::from(f1 - f0);
                    f64::from(v0) + t * (f64::from(v1) - f64::from(v0))
                }
            };
            let expected_s = |f: u32| -> f64 {
                if f >= f1 {
                    1.5
                } else if f <= f0 {
                    f64::from(s0)
                } else {
                    let t = f64::from(f - f0) / f64::from(f1 - f0);
                    f64::from(s0) + t * (1.5 - f64::from(s0))
                }
            };
            for f in [f0, mid, f1] {
                let row = frame_row(&inspected, i64::from(f));
                let obj = find_object(&row["objects"], "Animated");
                let loc = vec3(&obj["location"]);
                let scl = vec3(&obj["scale"]);
                prop_assert!(
                    (loc[0] - expected_x(f)).abs() < 3e-3,
                    "{PROP}: reopened loc.x at frame {f} = {} expected {}",
                    loc[0],
                    expected_x(f)
                );
                prop_assert!(
                    (scl[0] - expected_s(f)).abs() < 3e-3,
                    "{PROP}: reopened scale.x at frame {f} = {} expected {}",
                    scl[0],
                    expected_s(f)
                );
            }

            let glb_path = sb.path("animated.glb");
            let exported = rpc(
                &sb,
                session,
                "asset.export",
                &json!({
                    "path": glb_path.to_string_lossy(),
                    "format": "GLB",
                    "objects": ["Animated"],
                    "export_animations": true,
                    "export_animation_mode": "ACTIONS"
                }),
                PROP,
            );
            prop_assert_eq!(
                exported["format"].as_str(),
                Some("glb"),
                "{PROP}: export format"
            );
            prop_assert!(
                exported["bytes"].as_u64().is_some_and(|b| b > 0),
                "{PROP}: export bytes"
            );
            let glb = read_glb(&glb_path).expect("parse GLB");
            prop_assert_eq!(glb.version, 2, "{PROP}: glTF version");
            prop_assert!(
                glb.animation_count() >= 1,
                "{PROP}: animation_count {}",
                glb.animation_count()
            );
            let nodes = glb.json["nodes"].as_array().expect("glTF nodes");
            let node_idx = nodes
                .iter()
                .position(|n| n["name"].as_str() == Some("Animated"))
                .expect("Animated node");
            let animations = glb.json["animations"].as_array().expect("glTF animations");
            let mut paths = BTreeSet::new();
            let mut translation: Option<Vec<f32>> = None;
            let mut scale: Option<Vec<f32>> = None;
            let mut rotation: Option<Vec<f32>> = None;
            let t0 = f0 as f32 / 24.0;
            let t1 = f1 as f32 / 24.0;
            for anim in animations {
                let samplers = anim["samplers"].as_array().expect("samplers");
                for ch in anim["channels"].as_array().expect("channels") {
                    if ch["target"]["node"].as_u64() != Some(node_idx as u64) {
                        continue;
                    }
                    let path = ch["target"]["path"].as_str().expect("target path");
                    paths.insert(path.to_owned());
                    let sampler =
                        &samplers[ch["sampler"].as_u64().expect("sampler index") as usize];
                    let times = glb_f32_values(
                        &glb,
                        sampler["input"].as_u64().expect("input accessor") as usize,
                    );
                    let expected_samples = if path == "rotation" {
                        (f1 - f0 + 1) as usize
                    } else {
                        2
                    };
                    prop_assert_eq!(
                        times.len(),
                        expected_samples,
                        "{PROP}: {path} sampler times {times:?}"
                    );
                    prop_assert!(
                        (times[0] - t0).abs() < 1e-5
                            && (times.last().copied().unwrap_or(f32::NAN) - t1).abs() < 1e-5,
                        "{PROP}: {path} times {times:?} expected [{t0}..{t1}]"
                    );
                    let values = glb_f32_values(
                        &glb,
                        sampler["output"].as_u64().expect("output accessor") as usize,
                    );
                    let comps = if path == "rotation" { 4 } else { 3 };
                    prop_assert_eq!(
                        values.len(),
                        comps * expected_samples,
                        "{PROP}: {path} output length"
                    );
                    prop_assert!(
                        values.iter().all(|v| v.is_finite()),
                        "{PROP}: {path} non-finite output"
                    );
                    match path {
                        "translation" => translation = Some(values),
                        "scale" => scale = Some(values),
                        "rotation" => rotation = Some(values),
                        _ => {}
                    }
                }
            }
            prop_assert!(
                paths.contains("translation"),
                "{PROP}: missing translation channel: {paths:?}"
            );
            prop_assert!(
                paths.contains("scale"),
                "{PROP}: missing scale channel: {paths:?}"
            );
            prop_assert!(
                paths.contains("rotation"),
                "{PROP}: missing rotation channel: {paths:?}"
            );
            let tr = translation.expect("translation values");
            let sc = scale.expect("scale values");
            let rot_ref = rotation.as_ref().expect("rotation values");
            let mesh_idx = nodes[node_idx]["mesh"].as_u64().expect("node mesh") as usize;
            let glb_mesh = glb.extract_mesh(mesh_idx).expect("extract Animated GLB mesh");
            let eval_bounds = |t: &[f32], r: &[f32], s: &[f32]| -> ([f64; 3], [f64; 3]) {
                let mat = glam::DMat4::from_scale_rotation_translation(
                    glam::DVec3::new(f64::from(s[0]), f64::from(s[1]), f64::from(s[2])),
                    glam::DQuat::from_xyzw(
                        f64::from(r[0]),
                        f64::from(r[1]),
                        f64::from(r[2]),
                        f64::from(r[3]),
                    )
                    .normalize(),
                    glam::DVec3::new(f64::from(t[0]), f64::from(t[1]), f64::from(t[2])),
                );
                let mut mn = [f64::INFINITY; 3];
                let mut mx = [f64::NEG_INFINITY; 3];
                for p in &glb_mesh.positions {
                    let wp = mat.transform_point3(glam::DVec3::from_array(*p)).to_array();
                    for i in 0..3 {
                        mn[i] = mn[i].min(wp[i]);
                        mx[i] = mx[i].max(wp[i]);
                    }
                }
                (mn, mx)
            };
            let (mn0, mx0) = eval_bounds(&tr[..3], &rot_ref[..4], &sc[..3]);
            let want_mn0 = [f64::from(v0) - 0.5 * f64::from(s0), -0.5, -0.5];
            let want_mx0 = [f64::from(v0) + 0.5 * f64::from(s0), 0.5, 0.5];
            for i in 0..3 {
                prop_assert!(
                    (mn0[i] - want_mn0[i]).abs() < 1e-3 && (mx0[i] - want_mx0[i]).abs() < 1e-3,
                    "{PROP}: GLB f0 bounds ({mn0:?}, {mx0:?}) vs ({want_mn0:?}, {want_mx0:?})"
                );
            }
            let rlast = rot_ref.len() - 4;
            let (mn1, mx1) = eval_bounds(&tr[3..6], &rot_ref[rlast..rlast + 4], &sc[3..6]);
            // At f1: scaled (1.5,1,1), rotated +90 deg about Blender Z (glTF Y), translated (v1,0,0).
            let want_mn1 = [f64::from(v1) - 0.5, -0.5, -0.75];
            let want_mx1 = [f64::from(v1) + 0.5, 0.5, 0.75];
            for i in 0..3 {
                prop_assert!(
                    (mn1[i] - want_mn1[i]).abs() < 1e-3 && (mx1[i] - want_mx1[i]).abs() < 1e-3,
                    "{PROP}: GLB f1 bounds ({mn1:?}, {mx1:?}) vs ({want_mn1:?}, {want_mx1:?})"
                );
            }
            let rot = rotation.expect("rotation values");
            let q0len = rot[0] * rot[0] + rot[1] * rot[1] + rot[2] * rot[2] + rot[3] * rot[3];
            prop_assert!(
                (q0len - 1.0).abs() < 1e-3,
                "{PROP}: first rotation not unit: {q0len}"
            );
            prop_assert!(
                rot[0].abs() < 1e-4
                    && rot[1].abs() < 1e-4
                    && rot[2].abs() < 1e-4
                    && (rot[3].abs() - 1.0).abs() < 1e-3,
                "{PROP}: first keyed rotation {rot:?}"
            );
            let last = rot.len() - 4;
            let q = std::f32::consts::FRAC_1_SQRT_2;
            let q1len = rot[last] * rot[last]
                + rot[last + 1] * rot[last + 1]
                + rot[last + 2] * rot[last + 2]
                + rot[last + 3] * rot[last + 3];
            prop_assert!(
                (q1len - 1.0).abs() < 1e-3,
                "{PROP}: last rotation not unit: {q1len}"
            );
            prop_assert!(
                rot[last].abs() < 1e-4
                    && (rot[last + 1].abs() - q).abs() < 1e-3
                    && rot[last + 2].abs() < 1e-4
                    && (rot[last + 3].abs() - q).abs() < 1e-3,
                "{PROP}: last rotation {rot:?}"
            );
        },
    )
    .check();
}

// ---------------------------------------------------------------------------
// P-BB-08-11 / P-BB-08-7: BKU1 ops 0x05, 0x06, 0x0d, 0x0e
// ---------------------------------------------------------------------------

fn bku1_call(daemon: &Daemon, op: u8, id: u32, payload: &[u8]) -> Bku1Frame {
    let mut client = daemon.bku1_client().expect("connect BKU1");
    client
        .send(op, id, daemon.token(), payload)
        .expect("send BKU1 request");
    client
        .recv()
        .expect("recv BKU1 reply")
        .expect("BKU1 connection closed early")
}

fn read_binval(reader: &mut Bku1Reader<'_>) -> Value {
    match reader.u8().expect("binval tag") {
        0 => Value::Null,
        1 => json!(reader.bool().expect("binval bool")),
        2 => json!(reader.i64().expect("binval i64")),
        3 => json!(reader.f64().expect("binval f64")),
        4 => json!(reader.str().expect("binval str")),
        5 => json!(reader.bytes().expect("binval bytes").to_vec()),
        6 => {
            let n = reader.u32().expect("binval array count");
            let mut out = Vec::with_capacity(n as usize);
            for _ in 0..n {
                out.push(read_binval(reader));
            }
            json!(out)
        }
        7 => {
            let n = reader.u32().expect("binval map count");
            let mut map = serde_json::Map::new();
            for _ in 0..n {
                let key = reader.str().expect("binval map key");
                let value = read_binval(reader);
                map.insert(key, value);
            }
            Value::Object(map)
        }
        tag => panic!("unknown BinVal tag {tag}"),
    }
}

fn push_binval_str(w: &mut Bku1Writer, s: &str) {
    w.u8(4);
    w.str(s);
}

fn push_binval_i64(w: &mut Bku1Writer, v: i64) {
    w.u8(2);
    w.i64(v);
}

#[test]
fn p_bb_08_bku1_set_frame_playback_pack_and_timeline_ops() {
    const PROP: &str = "P-BB-08-11";
    let sb = Sandbox::new("t08-bku1").expect("sandbox");
    let session = "t08";
    let daemon = Daemon::start_in(&sb, DaemonOpts::supervised(session)).expect("start daemon");
    let script = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let o = s.box("Animated", 1.0, 1.0, 1.0)?
    let _ = o.key_loc(1u32, 0.0, 0.0, 0.0)?.key_loc(3u32, 4.0, 0.0, 0.0)?
    let _ = o.interp(0u32, baku.Interp.Linear)?
    s.frame_range(1i32, 3i32)?
}
"#;
    blood_ok(&sb, session, script, &["--reset"], PROP);

    rpc(
        &sb,
        session,
        "anim.track.add",
        &json!({"actor": "Hero", "clip": "walk", "length": 8, "fps": 24.0, "loop": true}),
        PROP,
    );
    rpc(
        &sb,
        session,
        "anim.keys.set",
        &json!({"actor": "Hero", "clip": "walk", "frame": 2, "author": "animator", "ease_in": "step", "ease_out": "linear"}),
        PROP,
    );

    // Connection A: op 0x0d AnimKeysList binary matches JSON semantics.
    let mut body = Bku1Writer::new();
    body.str(session);
    let frame = bku1_call(&daemon, 0x0d, 1, &body.finish());
    assert_eq!(frame.op, 0x8d, "{PROP}: AnimKeysList reply op");
    let mut r = Bku1Reader::new(&frame.body);
    let active_clip = r.str().expect("active_clip");
    assert_eq!(active_clip, "", "{PROP}: active_clip");
    let track_count = r.u32().expect("track count");
    assert_eq!(track_count, 1, "{PROP}: track count");
    assert_eq!(r.str().expect("actor"), "Hero", "{PROP}: actor");
    assert_eq!(r.str().expect("clip"), "walk", "{PROP}: clip");
    assert_eq!(r.i32().expect("length"), 8, "{PROP}: length");
    let fps = r.f32().expect("fps");
    assert!((fps - 24.0).abs() < 1e-3, "{PROP}: fps {fps}");
    assert!(r.bool().expect("looping"), "{PROP}: looping");
    let key_count = r.u32().expect("key count");
    assert_eq!(key_count, 1, "{PROP}: key count");
    assert_eq!(r.i32().expect("key.frame"), 2, "{PROP}: key.frame");
    assert_eq!(
        r.u8().expect("key.author"),
        0,
        "{PROP}: animator author code"
    );
    assert_eq!(r.u8().expect("key.ease_in"), 2, "{PROP}: step ease code");
    assert_eq!(r.u8().expect("key.ease_out"), 1, "{PROP}: linear ease code");
    let spark_len = r.u32().expect("sparkline count");
    assert_eq!(spark_len, 8, "{PROP}: sparkline length");
    for _ in 0..spark_len {
        let v = r.f32().expect("sparkline value");
        assert!(
            v.is_finite() && (0.0..=1.0).contains(&v),
            "{PROP}: sparkline {v}"
        );
    }
    assert_eq!(r.remaining(), 0, "{PROP}: trailing AnimKeysList bytes");

    // Connection B: op 0x0e AnimKeysEdit anim.keys.set.
    let mut input = Bku1Writer::new();
    input.u8(7).u32(6);
    input.str("actor");
    push_binval_str(&mut input, "Hero");
    input.str("clip");
    push_binval_str(&mut input, "walk");
    input.str("frame");
    push_binval_i64(&mut input, 3);
    input.str("author");
    push_binval_str(&mut input, "agent");
    input.str("ease_in");
    push_binval_str(&mut input, "ease");
    input.str("ease_out");
    push_binval_str(&mut input, "auto");
    let mut edit = Bku1Writer::new();
    edit.str(session);
    edit.str("anim.keys.set");
    edit.raw(&input.finish());
    let frame = bku1_call(&daemon, 0x0e, 2, &edit.finish());
    assert_eq!(frame.op, 0x8e, "{PROP}: AnimKeysEdit reply op");
    let mut r = Bku1Reader::new(&frame.body);
    assert!(r.bool().expect("ok"), "{PROP}: edit ok");
    let revision = r.u64().expect("revision");
    assert!(revision > 0, "{PROP}: revision {revision}");
    let output = read_binval(&mut r);
    assert_eq!(r.remaining(), 0, "{PROP}: trailing AnimKeysEdit bytes");
    assert_eq!(
        output["actor"].as_str(),
        Some("Hero"),
        "{PROP}: edit actor {output}"
    );
    assert_eq!(
        output["clip"].as_str(),
        Some("walk"),
        "{PROP}: edit clip {output}"
    );
    assert_eq!(
        output["frame"].as_i64(),
        Some(3),
        "{PROP}: edit frame {output}"
    );
    assert_eq!(
        output["author"].as_str(),
        Some("agent"),
        "{PROP}: edit author {output}"
    );
    assert_eq!(
        output["ease_in"].as_str(),
        Some("ease"),
        "{PROP}: edit ease_in {output}"
    );
    assert_eq!(
        output["key"]["frame"].as_i64(),
        Some(3),
        "{PROP}: edit key {output}"
    );
    let listed = rpc(&sb, session, "anim.keys.list", &json!({}), PROP);
    let track = find_track(&listed, "Hero", "walk");
    assert_eq!(
        key_at(track, 2)["author"].as_str(),
        Some("animator"),
        "{PROP}: key 2 kept"
    );
    assert_eq!(
        key_at(track, 3)["author"].as_str(),
        Some("agent"),
        "{PROP}: key 3 added"
    );
    assert_eq!(
        key_at(track, 3)["ease_in"].as_str(),
        Some("ease"),
        "{PROP}: key 3 ease_in"
    );

    // Connection C: op 0x05 SceneSetFrame = frame 2.
    let mut body = Bku1Writer::new();
    body.str(session);
    body.i32(2);
    let frame = bku1_call(&daemon, 0x05, 3, &body.finish());
    assert_eq!(frame.op, 0x85, "{PROP}: SetFrame reply op");
    let mut r = Bku1Reader::new(&frame.body);
    assert_eq!(r.i32().expect("frame"), 2, "{PROP}: SetFrame frame");
    assert!(r.u64().expect("revision") > 0, "{PROP}: SetFrame revision");
    assert_eq!(r.remaining(), 0, "{PROP}: trailing SetFrame bytes");
    let pre = rpc(&sb, session, "scene.inspect", &json!({}), PROP);
    assert_eq!(
        pre["frame_current"].as_i64(),
        Some(2),
        "{PROP}: frame after BKU1 set"
    );

    // Connection D: op 0x06 ScenePlaybackPack range 1..=3, include_skin=false.
    let mut body = Bku1Writer::new();
    body.str(session);
    body.bool(true).i32(1);
    body.bool(true).i32(3);
    body.bool(true).bool(false);
    let frame = bku1_call(&daemon, 0x06, 4, &body.finish());
    assert_eq!(frame.op, 0x86, "{PROP}: PlaybackPack reply op");
    let total = frame.body.len();
    let mut r = Bku1Reader::new(&frame.body);
    let _revision = r.u64().expect("pack revision");
    let start = r.i32().expect("pack start");
    let end = r.i32().expect("pack end");
    let fps = r.f32().expect("pack fps");
    let frames = r.u32().expect("pack frames");
    assert_eq!((start, end, frames), (1, 3, 3), "{PROP}: pack range");
    assert!((fps - 24.0).abs() < 1e-3, "{PROP}: pack fps {fps}");
    let string_count = r.u32().expect("pack strings count");
    let mut strings = Vec::with_capacity(string_count as usize);
    for _ in 0..string_count {
        strings.push(r.str().expect("pack string"));
    }
    let object_count = r.u32().expect("pack objects count");
    let mut objects = Vec::with_capacity(object_count as usize);
    for _ in 0..object_count {
        objects.push(r.u32().expect("pack object sid"));
    }
    let camera_count = r.u32().expect("pack cameras count");
    for _ in 0..camera_count {
        let _ = r.u32().expect("pack camera sid");
    }
    let rig_count = r.u32().expect("pack rigs count");
    let mut bone_total = 0usize;
    for _ in 0..rig_count {
        let _ = r.u32().expect("rig name sid");
        let bone_count = r.u32().expect("rig bone count");
        bone_total += bone_count as usize;
        for _ in 0..bone_count {
            let _ = r.u32().expect("rig bone sid");
        }
    }
    let skin_count = r.u32().expect("pack skins count");
    let mut vertex_total = 0usize;
    for _ in 0..skin_count {
        let _ = r.u32().expect("skin object sid");
        let _ = r.take(32).expect("skin hash");
        let _ = r.u32().expect("skin rig index");
        let vertices = r.u32().expect("skin vertices");
        vertex_total += vertices as usize;
        for _ in 0..16 {
            let _ = r.f32().expect("skin bind matrix");
        }
        for _ in 0..16 {
            let _ = r.f32().expect("skin mesh_to_rig matrix");
        }
        let _ = r.bool().expect("skin preserve_volume");
    }
    let _include_skin = r.bool().expect("pack include_skin");
    let consumed = total - r.remaining();
    let binary_start = consumed.next_multiple_of(4);
    let binary = &frame.body[binary_start..];
    let frame_count = (end - start + 1) as usize;
    let rows = frame_count * objects.len();
    let visibility = rows * 64;
    let camera_lenses = (visibility + rows).next_multiple_of(4);
    let bone_palettes = camera_lenses + frame_count * camera_count as usize * 8;
    let skin_joints = bone_palettes + frame_count * bone_total * 64;
    let skin_weights = skin_joints + vertex_total * 8;
    let rest_positions = skin_weights + vertex_total * 16;
    let rest_normals = rest_positions + vertex_total * 12;
    let expected_bytes = rest_normals + vertex_total * 12;
    assert_eq!(
        binary.len(),
        expected_bytes,
        "{PROP}: pack binary bytes {} != layout {expected_bytes}",
        binary.len()
    );
    let animated_sid = strings
        .iter()
        .position(|s| s == "Animated")
        .expect("Animated in pack strings");
    let obj_index = objects
        .iter()
        .position(|&sid| sid as usize == animated_sid)
        .expect("Animated in pack objects");
    for (f_idx, expected_x) in [0.0f64, 2.0, 4.0].into_iter().enumerate() {
        let offset = (f_idx * objects.len() + obj_index) * 64 + 12 * 4;
        let x = f64::from(f32::from_le_bytes(
            binary[offset..offset + 4]
                .try_into()
                .expect("pack transform x"),
        ));
        assert!(
            (x - expected_x).abs() < 1e-3,
            "{PROP}: pack frame {} Animated.x = {x}, expected {expected_x}",
            start + f_idx as i32
        );
        let vis = binary[visibility + f_idx * objects.len() + obj_index];
        assert_eq!(
            vis,
            1,
            "{PROP}: visibility at frame {}",
            start + f_idx as i32
        );
    }
    let post = rpc(&sb, session, "scene.inspect", &json!({}), PROP);
    assert_eq!(
        post["frame_current"].as_i64(),
        Some(2),
        "{PROP}: playback pack must restore frame_current"
    );
}

// ---------------------------------------------------------------------------
// P-BB-08-14: error taxonomy / fail-closed boundary matrix
// ---------------------------------------------------------------------------

#[test]
fn p_bb_08_error_taxonomy_and_corrupt_files_fail_closed() {
    const PROP: &str = "P-BB-08-14";
    let sb = Sandbox::new("t08-errors").expect("sandbox");
    let session = "t08err";
    reset(&sb, session, PROP);
    let prep = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let _ = s.box("Box", 1.0, 1.0, 1.0)?
}
"#;
    blood_ok(&sb, session, prep, &[], PROP);

    // Removed script.run must be UNKNOWN_COMMAND.
    rpc_err(
        &sb,
        session,
        "script.run",
        &json!({"code": "1 + 1"}),
        PROP,
        "UNKNOWN_COMMAND",
        2,
    );

    rpc_err(
        &sb,
        session,
        "anim.keys.set",
        &json!({}),
        PROP,
        "VALIDATION_ERROR",
        2,
    );
    rpc_err(
        &sb,
        session,
        "anim.keys.set",
        &json!({"actor": "Hero", "frame": 1, "author": "robot"}),
        PROP,
        "VALIDATION_ERROR",
        2,
    );
    rpc_err(
        &sb,
        session,
        "anim.keys.set",
        &json!({"actor": "Hero", "frame": 1, "author": "agent", "ease_in": "bounce"}),
        PROP,
        "VALIDATION_ERROR",
        2,
    );
    rpc_err(
        &sb,
        session,
        "anim.keys.set",
        &json!({"actor": "Hero", "frame": 1, "author": "agent", "bogus": 1}),
        PROP,
        "VALIDATION_ERROR",
        2,
    );
    rpc_err(
        &sb,
        session,
        "anim.keys.list",
        &json!({"x": 1}),
        PROP,
        "VALIDATION_ERROR",
        2,
    );
    rpc_err(
        &sb,
        session,
        "anim.track.add",
        &json!({"actor": "Hero", "length": 0}),
        PROP,
        "VALIDATION_ERROR",
        2,
    );
    rpc_err(
        &sb,
        session,
        "anim.track.add",
        &json!({"actor": "Hero", "fps": 0}),
        PROP,
        "VALIDATION_ERROR",
        2,
    );
    rpc_err(
        &sb,
        session,
        "anim.clip.set_length",
        &json!({"length": 0}),
        PROP,
        "VALIDATION_ERROR",
        2,
    );
    rpc_err(
        &sb,
        session,
        "anim.fullbody_ik",
        &json!({}),
        PROP,
        "VALIDATION_ERROR",
        2,
    );
    rpc_err(
        &sb,
        session,
        "anim.fullbody_ik",
        &json!({"joints": [
            {"id": "A", "parent": "B", "local_pos": [0.0, 0.0, 0.0], "local_rot": [0.0, 0.0, 0.0, 1.0]},
            {"id": "B", "parent": "A", "local_pos": [0.0, 0.0, 0.0], "local_rot": [0.0, 0.0, 0.0, 1.0]}
        ]}),
        PROP,
        "VALIDATION_ERROR",
        2,
    );
    rpc_err(
        &sb,
        session,
        "rig.transfer_weights",
        &json!({}),
        PROP,
        "VALIDATION_ERROR",
        2,
    );
    rpc_err(
        &sb,
        session,
        "rig.transfer_weights",
        &json!({"source": "Nope", "target": "Box"}),
        PROP,
        "NOT_FOUND",
        3,
    );
    rpc_err(
        &sb,
        session,
        "rig.transfer_weights",
        &json!({"source": "Box", "target": "Box"}),
        PROP,
        "VALIDATION_ERROR",
        2,
    );
    rpc_err(
        &sb,
        session,
        "rig.reduce_game_rig",
        &json!({"object": "Nope"}),
        PROP,
        "NOT_FOUND",
        3,
    );
    rpc_err(
        &sb,
        session,
        "rig.check_poke_through",
        &json!({"garment": "Box"}),
        PROP,
        "VALIDATION_ERROR",
        2,
    );
    rpc_err(
        &sb,
        session,
        "mocap.import_bvh",
        &json!({}),
        PROP,
        "VALIDATION_ERROR",
        2,
    );
    rpc_err(
        &sb,
        session,
        "mocap.import_bvh",
        &json!({"bvh_text": "HIERARCHY\nROOT Hips\n{\nOFFSET 0 1 0\n}"}),
        PROP,
        "VALIDATION_ERROR",
        2,
    );
    let bad_out = sb.path("bad.bmot");
    rpc_err(
        &sb,
        session,
        "mocap.import_bvh",
        &json!({
            "bvh_text": "HIERARCHY\nROOT Hips\n{\nOFFSET 0 1 0\n}\nMOTION\nFrames: 0\n",
            "out_path": bad_out.to_string_lossy()
        }),
        PROP,
        "VALIDATION_ERROR",
        2,
    );
    rpc_err(
        &sb,
        session,
        "mocap.import_bvh",
        &json!({
            "bvh_path": sb.path("missing.bvh").to_string_lossy(),
            "out_path": sb.path("missing.bmot").to_string_lossy()
        }),
        PROP,
        "NOT_FOUND",
        3,
    );
    rpc_err(
        &sb,
        session,
        "mocap.info",
        &json!({}),
        PROP,
        "VALIDATION_ERROR",
        2,
    );
    rpc_err(
        &sb,
        session,
        "mocap.info",
        &json!({"path": sb.path("missing.bmot").to_string_lossy()}),
        PROP,
        "NOT_FOUND",
        3,
    );
    rpc_err(
        &sb,
        session,
        "mocap.apply_bmot",
        &json!({"path": sb.path("missing.bmot").to_string_lossy()}),
        PROP,
        "NOT_FOUND",
        3,
    );

    // Generate a valid tiny bmot, then corrupt header fields and payload.
    let good_path = sb.path("good.bmot");
    let good_s = good_path.to_string_lossy().into_owned();
    let imported = rpc(
        &sb,
        session,
        "mocap.import_bvh",
        &json!({
            "bvh_text": build_bvh(2, 10, 1),
            "out_path": good_s,
            "unit_scale": 1.0
        }),
        PROP,
    );
    assert_eq!(
        imported["ok"].as_bool(),
        Some(true),
        "{PROP}: import {imported}"
    );
    rpc_err(
        &sb,
        session,
        "mocap.apply_bmot",
        &json!({"path": good_s}),
        PROP,
        "INVALID_STATE",
        5,
    );
    rpc_err(
        &sb,
        session,
        "mocap.export_bmot",
        &json!({"path": sb.path("export.bmot").to_string_lossy()}),
        PROP,
        "INVALID_STATE",
        5,
    );

    let good = fs::read(&good_path).expect("read good bmot");
    assert!(good.len() > 200, "{PROP}: tiny bmot {}", good.len());
    let mut variants: Vec<(&str, Vec<u8>)> = Vec::new();
    let mut v = good.clone();
    v[0] = b'X';
    variants.push(("magic", v));
    let mut v = good.clone();
    v[4..8].copy_from_slice(&2u32.to_le_bytes());
    variants.push(("version", v));
    let mut v = good.clone();
    v[32] = 1;
    variants.push(("reserved", v));
    let mut v = good.clone();
    v[12..16].copy_from_slice(&f32::NAN.to_le_bytes());
    variants.push(("fps", v));
    let mut v = good.clone();
    v[96] ^= 1;
    variants.push(("digest", v));
    let mut v = good.clone();
    let last = v.len() - 1;
    v[last] ^= 1;
    variants.push(("payload", v));
    for (name, bytes) in variants {
        let path = sb
            .write_file(format!("corrupt-{name}.bmot"), &bytes)
            .unwrap();
        let p = path.to_string_lossy().into_owned();
        rpc_err(
            &sb,
            session,
            "mocap.info",
            &json!({"path": p}),
            PROP,
            "VALIDATION_ERROR",
            2,
        );
        rpc_err(
            &sb,
            session,
            "mocap.apply_bmot",
            &json!({"path": p}),
            PROP,
            "VALIDATION_ERROR",
            2,
        );
    }

    // Scene content must still contain the single Box and nothing else.
    let detail = rpc(
        &sb,
        session,
        "scene.inspect",
        &json!({"detail": true}),
        PROP,
    );
    let objects = detail["objects"].as_array().expect("objects rows");
    let names: Vec<&str> = objects.iter().filter_map(|r| r["name"].as_str()).collect();
    assert_eq!(
        names,
        vec!["Box"],
        "{PROP}: failed commands mutated scene: {names:?}"
    );
}

// ---------------------------------------------------------------------------
// P-BB-08-12 / P-BB-08-10: shape keys, camera keys, markers, light keys
// ---------------------------------------------------------------------------

#[test]
fn p_bb_08_shape_camera_marker_and_light_keys() {
    const PROP: &str = "P-BB-08-10";
    let sb = Sandbox::new("t08-shape-cam").expect("sandbox");
    let session = "t08cam";
    let blend = sb.path("animation.blend");
    let blend_s = blend.to_string_lossy().into_owned();
    let script = format!(
        r#"use baku;
pub fn run(s: baku.Scene) needs {{ baku.Baku }} fails {{ baku.BaError }} {{
    let tri = s.mesh("Tri", [0.0f32, 0.0f32, 0.0f32, 1.0f32, 0.0f32, 0.0f32, 0.0f32, 1.0f32, 0.0f32], [0u32, 1u32, 2u32])?
    let sk = tri.shape_key("Smile", [0.0f32, 0.0f32, 0.0f32, 1.0f32, 0.0f32, 0.0f32, 0.0f32, 1.0f32, 1.0f32])?
    let _ = sk.key(1u32, 0.0)?.key(11u32, 1.0)?
    let _ = tri.interp(4u32, baku.Interp.Linear)?
    s.shot(baku.Shot {{ frame: 1u32, name: "Wide", camera: baku.camera(35.0).at(0.0, -5.0, 1.5).look_at(0.0, 0.0, 0.0) }})?
    s.beat(baku.Beat {{ frame: 6u32, name: "Half" }})?
    s.camera_key_loc(1u32, 0.0, -5.0, 1.5)?
    s.camera_key_loc(11u32, 2.0, -4.0, 2.0)?
    s.camera_key_target(1u32, 0.0, 0.0, 0.0)?
    s.camera_key_target(11u32, 2.0, 0.0, 1.0)?
    s.camera_key_lens(1u32, 35.0)?
    s.camera_key_lens(11u32, 85.0)?
    s.camera_interp(baku.Interp.Linear)?
    let lamp = s.light(baku.point(100.0, 0.1).at(2.0, -2.0, 3.0))?
    let _ = lamp.key_energy(1u32, 50.0)?.key_energy(11u32, 500.0)?
    let _ = lamp.key_color(1u32, 1.0, 0.5, 0.0)?.key_color(11u32, 0.0, 0.5, 1.0)?
    let _ = lamp.interp(baku.Interp.Linear)?
    s.save_blend_current("{blend_s}")?
}}
"#
    );
    blood_ok(&sb, session, &script, &["--reset"], PROP);

    // Shape key linear blend verified through evaluated mesh positions.
    let ev = rpc(
        &sb,
        session,
        "mesh.evaluate",
        &json!({"objects": ["Tri"], "frames": [1, 6, 11], "solver": "BLENDER"}),
        PROP,
    );
    let results = ev["results"].as_array().expect("mesh.evaluate results");
    assert_eq!(results.len(), 3, "{PROP}: evaluated frames");
    for (frame, expected_z) in [(1i64, 0.0f64), (6, 0.5), (11, 1.0)] {
        let row = results
            .iter()
            .find(|r| r["frame"].as_i64() == Some(frame))
            .expect("shape frame row");
        let positions = row["positions"].as_array().expect("positions");
        assert_eq!(positions.len(), 3, "{PROP}: Tri vertex count");
        let v2 = vec3(&positions[2]);
        assert!(
            (v2[2] - expected_z).abs() < 3e-3,
            "{PROP}: shape key vertex z at frame {frame} = {}, expected {expected_z}",
            v2[2]
        );
        assert!(
            (v2[0]).abs() < 2e-3 && (v2[1] - 1.0).abs() < 2e-3,
            "{PROP}: base coords moved {v2:?}"
        );
    }

    // Camera location and lens interpolation (linear, exact at key and midpoint).
    let camera_samples = [
        (1i64, [0.0, -5.0, 1.5], 35.0),
        (3, [0.4, -4.8, 1.6], 45.0),
        (6, [1.0, -4.5, 1.75], 60.0),
        (11, [2.0, -4.0, 2.0], 85.0),
    ];
    for (frame, expected_loc, expected_lens) in camera_samples {
        let detail = rpc(
            &sb,
            session,
            "scene.object_inspect",
            &json!({"name": "Camera", "frame": frame}),
            PROP,
        );
        let loc = vec3(&detail["transform"]["location"]);
        assert!(
            dist3(loc, expected_loc) < 5e-3,
            "{PROP}: camera location at frame {frame} = {loc:?}, expected {expected_loc:?}"
        );
        let lens = num(&detail["data"]["lens"]);
        assert!(
            (lens - expected_lens).abs() < 2e-2,
            "{PROP}: camera lens at frame {frame} = {lens}, expected {expected_lens}"
        );
    }

    // Markers and shots.
    let overview = rpc(&sb, session, "scene.inspect", &json!({}), PROP);
    let markers = overview["markers"].as_array().expect("markers");
    let half = markers
        .iter()
        .find(|m| m["name"].as_str() == Some("Half"))
        .expect("Half marker");
    assert_eq!(half["frame"].as_i64(), Some(6), "{PROP}: Half marker frame");
    let wide = markers
        .iter()
        .find(|m| m["name"].as_str() == Some("Wide"))
        .expect("Wide marker");
    assert_eq!(wide["frame"].as_i64(), Some(1), "{PROP}: Wide marker frame");
    assert_eq!(
        wide["camera"].as_str(),
        Some("Camera"),
        "{PROP}: Wide marker camera"
    );
    let shots = overview["shots"].as_array().expect("shots");
    let shot = shots
        .iter()
        .find(|s| s["name"].as_str() == Some("Wide"))
        .expect("Wide shot");
    assert_eq!(
        shot["camera"].as_str(),
        Some("Camera"),
        "{PROP}: shot camera"
    );
    let lights = overview["lights"].as_array().expect("lights");
    assert_eq!(lights.len(), 1, "{PROP}: light count");
    assert_eq!(
        lights[0]["type"].as_str(),
        Some("POINT"),
        "{PROP}: light type"
    );
    assert!(num(&lights[0]["energy"]) >= 0.0, "{PROP}: light energy");

    // Save/reopen keeps shape keys, camera keys, markers and light.
    reset(&sb, session, PROP);
    let opened = rpc(
        &sb,
        session,
        "session.open",
        &json!({"path": blend_s}),
        PROP,
    );
    assert!(
        opened["object_count"].as_u64().is_some(),
        "{PROP}: open {opened}"
    );
    let detail = rpc(
        &sb,
        session,
        "scene.object_inspect",
        &json!({"name": "Camera", "frame": 6}),
        PROP,
    );
    let loc = vec3(&detail["transform"]["location"]);
    assert!(
        dist3(loc, [1.0, -4.5, 1.75]) < 5e-3,
        "{PROP}: reopened camera loc {loc:?}"
    );
    assert!(
        (num(&detail["data"]["lens"]) - 60.0).abs() < 2e-2,
        "{PROP}: reopened camera lens {}",
        detail["data"]["lens"]
    );
    let overview = rpc(&sb, session, "scene.inspect", &json!({}), PROP);
    let markers = overview["markers"].as_array().expect("reopened markers");
    assert!(
        markers
            .iter()
            .any(|m| m["name"].as_str() == Some("Half") && m["frame"].as_i64() == Some(6)),
        "{PROP}: Half marker lost on reopen: {markers:?}"
    );
    let ev = rpc(
        &sb,
        session,
        "mesh.evaluate",
        &json!({"objects": ["Tri"], "frames": [6], "solver": "BLENDER"}),
        PROP,
    );
    let positions = ev["results"][0]["positions"]
        .as_array()
        .expect("reopened positions");
    let v2 = vec3(&positions[2]);
    assert!(
        (v2[2] - 0.5).abs() < 3e-3,
        "{PROP}: reopened shape key value vertex z {} at frame 6",
        v2[2]
    );
}

// ---------------------------------------------------------------------------
// P-BB-08-16 (GPU): tiny animated sequence render proves end-to-end playback
// ---------------------------------------------------------------------------

#[ignore = "gpu"]
#[test]
fn gpu_bb_08_16_animated_frame_render() {
    const PROP: &str = "P-BB-08-16";
    require_gpu(PROP);
    let sb = Sandbox::new_gpu("t08-gpu").expect("gpu sandbox");
    let session = "t08gpu";
    let script = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let o = s.box("Mover", 1.0, 1.0, 1.0)?
    let _ = o.key_loc(1u32, -1.0, 0.0, 0.0)?.key_loc(5u32, 1.0, 0.0, 0.0)?
    let _ = o.interp(0u32, baku.Interp.Linear)?
    s.shot(baku.Shot { frame: 1u32, name: "Cam", camera: baku.camera(35.0).at(0.0, -6.0, 2.0).look_at(0.0, 0.0, 0.0) })?
}
"#;
    blood_ok(&sb, session, script, &["--reset"], PROP);
    let p1 = sb.path("f1.png");
    let p5 = sb.path("f5.png");
    for (frame, path) in [(1i64, &p1), (5i64, &p5)] {
        let r = rpc(
            &sb,
            session,
            "render.frame",
            &json!({
                "frame": frame,
                "preset": "workbench",
                "width": 64,
                "height": 48,
                "path": path.to_string_lossy()
            }),
            PROP,
        );
        assert!(
            r["bytes"].as_u64().is_some_and(|b| b > 0),
            "{PROP}: render frame {frame} returned no bytes: {r}"
        );
    }
    let i1 = read_image(&p1).expect("read frame 1");
    let i5 = read_image(&p5).expect("read frame 5");
    assert_eq!((i1.width, i1.height), (64, 48), "{PROP}: frame 1 size");
    assert_eq!((i5.width, i5.height), (64, 48), "{PROP}: frame 5 size");
    assert!(
        i1.non_black_frac > 0.005 && i5.non_black_frac > 0.005,
        "{PROP}: rendered frames are blank: {} / {}",
        i1.non_black_frac,
        i5.non_black_frac
    );
    let diff = image_diff(&i1, &i5).expect("image diff");
    assert!(
        diff.changed_frac > 0.005,
        "{PROP}: moving object did not change rendered frames: changed_frac {}",
        diff.changed_frac
    );
}
