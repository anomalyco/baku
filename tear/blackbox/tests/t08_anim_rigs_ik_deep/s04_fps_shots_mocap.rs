use crate::common::{
    arg_b, arg_f, arg_i, arg_s, arg_u, blood_stdout, json_num, json_vec3, near,
    render_cycles_png, render_workbench_png, reset_scene, rpc_err_code, rpc_ok, run_blood,
    run_blood_err,
    vec3_near, write_rig_seed_glb,
};
use ba_tear_bb::oracles::{image_diff, read_image};
use ba_tear_bb::wire::{Bku1Frame, Bku1Reader, Bku1Writer};
use ba_tear_bb::{Daemon, DaemonOpts, Sandbox, bb_property, require_cycles};
use serde_json::{Value, json};
use std::fs;
use std::path::Path;
use tear_pbt::prelude::*;

fn u16_at(bytes: &[u8], off: usize) -> u16 {
    u16::from_le_bytes(bytes[off..off + 2].try_into().expect("u16 slice"))
}

fn u32_at(bytes: &[u8], off: usize) -> u32 {
    u32::from_le_bytes(bytes[off..off + 4].try_into().expect("u32 slice"))
}

fn f32_at(bytes: &[u8], off: usize) -> f32 {
    f32::from_le_bytes(bytes[off..off + 4].try_into().expect("f32 slice"))
}

struct BmotLayout {
    flags: u32,
    fps: f32,
    frames: u32,
    joints: u32,
    shapes: u32,
    rig_kind: u32,
    joint_names: Vec<String>,
    shape_names: Vec<String>,
    root_off: usize,
    rot_off: usize,
    contacts_off: Option<usize>,
    shapes_off: Option<usize>,
    author_off: Option<usize>,
}

fn read_bmot_names(bytes: &[u8], off: &mut usize, count: usize) -> Vec<String> {
    let mut out = Vec::with_capacity(count);
    for _ in 0..count {
        let len = usize::from(u16_at(bytes, *off));
        *off += 2;
        let name = std::str::from_utf8(&bytes[*off..*off + len])
            .expect("bmot utf8 name")
            .to_owned();
        *off += len;
        out.push(name);
    }
    out
}

fn parse_bmot_layout(bytes: &[u8]) -> BmotLayout {
    assert!(bytes.len() >= 128, "bmot too short: {}", bytes.len());
    assert_eq!(&bytes[0..4], b"BMOT", "bmot magic");
    let flags = u32_at(bytes, 8);
    let fps = f32_at(bytes, 12);
    let frames = u32_at(bytes, 16);
    let joints = u32_at(bytes, 20);
    let shapes = u32_at(bytes, 24);
    let rig_kind = u32_at(bytes, 28);
    let j = joints as usize;
    let f = frames as usize;
    let s = shapes as usize;
    let mut off = 128 + ((2 * j + 3) & !3) + 12 * j;
    let joint_names = read_bmot_names(bytes, &mut off, j);
    let shape_names = read_bmot_names(bytes, &mut off, s);
    let root_off = off.next_multiple_of(16);
    let rot_off = root_off + 12 * f;
    let mut cursor = rot_off + 16 * f * j;
    let contacts_off = if flags & 1 != 0 {
        let at = Some(cursor);
        cursor += 16 * f;
        at
    } else {
        None
    };
    let shapes_off = if s > 0 {
        let at = Some(cursor);
        cursor += 4 * f * s;
        at
    } else {
        None
    };
    let author_off = if flags & 2 != 0 {
        let at = Some(cursor);
        cursor += f;
        at
    } else {
        None
    };
    assert_eq!(bytes.len(), cursor, "bmot payload length mismatch");
    BmotLayout {
        flags,
        fps,
        frames,
        joints,
        shapes,
        rig_kind,
        joint_names,
        shape_names,
        root_off,
        rot_off,
        contacts_off,
        shapes_off,
        author_off,
    }
}

fn assert_unit_quats(bytes: &[u8], off: usize, count: usize, prop: &str) {
    for (idx, chunk) in bytes[off..off + count * 16].as_chunks::<16>().0.iter().enumerate() {
        let q = [
            f64::from(f32_at(chunk, 0)),
            f64::from(f32_at(chunk, 4)),
            f64::from(f32_at(chunk, 8)),
            f64::from(f32_at(chunk, 12)),
        ];
        let norm_sq = q.iter().map(|v| v * v).sum::<f64>();
        assert!(
            (0.975..=1.025).contains(&norm_sq),
            "{prop}: quat {idx} norm_sq {norm_sq} out of tolerance"
        );
    }
}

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

fn bku1_set_frame(daemon: &Daemon, session: &str, frame: i32, id: u32) -> Bku1Frame {
    let mut body = Bku1Writer::new();
    body.str(session);
    body.i32(frame);
    bku1_call(daemon, 0x05, id, &body.finish())
}

fn assert_reply_frame(frame: &Bku1Frame, expected: i32, id: u32, prop: &str) {
    assert_eq!(frame.op, 0x85, "{prop}: SetFrame reply op");
    assert_eq!(frame.id, id, "{prop}: SetFrame reply id");
    let mut reader = Bku1Reader::new(&frame.body);
    assert_eq!(
        reader.i32().expect("SetFrame frame"),
        expected,
        "{prop}: SetFrame frame echo"
    );
    assert!(
        reader.u64().expect("SetFrame revision") > 0,
        "{prop}: SetFrame revision must be positive"
    );
    assert_eq!(
        reader.remaining(),
        0,
        "{prop}: trailing SetFrame reply bytes"
    );
}

fn dir_names(dir: &Path) -> Vec<String> {
    let mut names = Vec::new();
    if let Ok(entries) = fs::read_dir(dir) {
        for entry in entries.flatten() {
            names.push(entry.file_name().to_string_lossy().into_owned());
        }
    }
    names.sort();
    names
}

fn bvh_hierarchy(root: &str, child: &str) -> String {
    format!(
        "HIERARCHY\nROOT {root}\n{{\n  OFFSET 0 1 0\n  CHANNELS 6 Xposition Yposition Zposition Zrotation Xrotation Yrotation\n  JOINT {child}\n  {{\n    OFFSET 0 0.5 0\n    CHANNELS 3 Zrotation Xrotation Yrotation\n    End Site\n    {{\n      OFFSET 0 0.2 0\n    }}\n  }}\n}}\n"
    )
}

fn build_bvh(root: &str, child: &str, frames: usize, frame_time: f64, yaw: bool) -> String {
    let mut text = bvh_hierarchy(root, child);
    text.push_str(&format!("MOTION\nFrames: {frames}\nFrame Time: {frame_time}\n"));
    for f in 0..frames {
        let x = f as f64 * 0.2;
        let yrot = if yaw { f as f64 * 15.0 } else { 0.0 };
        text.push_str(&format!(
            "{x:.5} 1.0 0.0 0.0 0.0 {yrot:.5}  0.0 0.0 0.0\n"
        ));
    }
    text
}

fn build_smpl_v1(fps: f32, frames: u32, joints: u32, flags: u32) -> Vec<u8> {
    let mut out = b"SMPL".to_vec();
    out.extend(1u32.to_le_bytes());
    out.extend(fps.to_le_bytes());
    out.extend(frames.to_le_bytes());
    out.extend(joints.to_le_bytes());
    out.extend(flags.to_le_bytes());
    let has_trans = flags & 1 != 0;
    for _ in 0..frames {
        if has_trans {
            for v in [1.0f32, 0.0, 2.0] {
                out.extend(v.to_le_bytes());
            }
        }
        for _ in 0..joints * 3 {
            out.extend(0.0f32.to_le_bytes());
        }
    }
    out
}

#[test]
fn t08d_s04_fps_range_and_frame_state_contract() {
    const PROP: &str = "P-BB-08D-S04-1";
    let sb = Sandbox::new("t08-s04-fps").expect("sandbox");
    let session = "s";
    let daemon = Daemon::start_in(&sb, DaemonOpts::supervised(session)).expect("start daemon");
    let _ = rpc_ok(&sb, session, "session.reset", json!({}), PROP);

    let fresh = rpc_ok(&sb, session, "scene.inspect", json!({}), PROP);
    assert_eq!(fresh["frame_current"].as_i64(), Some(1), "{PROP}: default current");
    assert_eq!(fresh["frame_start"].as_i64(), Some(1), "{PROP}: default start");
    assert_eq!(fresh["frame_end"].as_i64(), Some(250), "{PROP}: default end");
    assert_eq!(fresh["fps"].as_i64(), Some(24), "{PROP}: default fps");
    assert!(fresh.get("fps_base").is_none(), "{PROP}: default fps_base must be absent: {fresh}");

    let prep = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let _ = s.box("Box", 1.0, 1.0, 1.0)?
}
"#;
    let _ = run_blood(&sb, session, prep, false, &[], PROP);

    let fps_script = r#"use baku;
priv fn say(line: str) needs { std.sys.Stdio } {
    std.sys.Stdio.write_out(std.bytes.of_str("${line}\n")) ?? ()
}
pub fn run(s: baku.Scene) needs { baku.Baku, std.sys.Stdio } fails { baku.BaError } {
    let fps = baku.arg_u32("fps", 24u32)
    let base = baku.arg_f32("base", 1.0)
    let start = baku.arg_i32("start", 1i32)
    let end = baku.arg_i32("end", 250i32)
    let cur = baku.arg_u32("cur", 1u32)
    s.fps_ex(fps, base)?
    s.frame_range(start, end)?
    s.frame(cur)?
    let info = s.scene_info()?
    let cf = s.current_frame()?
    say("${info.fps}|${info.fps_base}|${info.frame_start}|${info.frame_end}|${info.frame_current}|${cf}")
}
"#;

    let cases = [
        (24000u32, 1.001f64, 7i32, 9i32, 3u32),
        (32767, 0.5, 0, 1_048_574, 0),
        (25, 1.0, 2, 5, 5),
    ];
    for (fps, base, start, end, cur) in cases {
        let args = vec![
            arg_u("fps", fps),
            arg_f("base", base),
            arg_i("start", start),
            arg_i("end", end),
            arg_u("cur", cur),
        ];
        let out = run_blood(&sb, session, fps_script, false, &args, PROP);
        let line = blood_stdout(&out).trim().to_owned();
        let fields: Vec<&str> = line.split('|').collect();
        assert_eq!(fields.len(), 6, "{PROP}: script output {line:?}");
        assert_eq!(fields[0].parse::<u32>().expect("info fps"), fps, "{PROP}: SceneInfo.fps");
        near(
            PROP,
            "SceneInfo.fps_base",
            fields[1].parse::<f64>().expect("info fps_base"),
            base,
            1e-5,
        );
        assert_eq!(fields[2].parse::<i32>().expect("info start"), start, "{PROP}: SceneInfo.frame_start");
        assert_eq!(fields[3].parse::<i32>().expect("info end"), end, "{PROP}: SceneInfo.frame_end");
        assert_eq!(
            fields[4].parse::<i32>().expect("info current"),
            cur as i32,
            "{PROP}: SceneInfo.frame_current"
        );
        assert_eq!(
            fields[5].parse::<i32>().expect("current_frame"),
            cur as i32,
            "{PROP}: current_frame"
        );

        let inspect = rpc_ok(&sb, session, "scene.inspect", json!({}), PROP);
        assert_eq!(inspect["fps"].as_i64(), Some(i64::from(fps)), "{PROP}: inspect fps");
        assert_eq!(inspect["frame_start"].as_i64(), Some(i64::from(start)), "{PROP}: inspect start");
        assert_eq!(inspect["frame_end"].as_i64(), Some(i64::from(end)), "{PROP}: inspect end");
        assert_eq!(inspect["frame_current"].as_i64(), Some(i64::from(cur)), "{PROP}: inspect current");
        if (base - 1.0).abs() <= 1e-6 {
            assert!(
                inspect.get("fps_base").is_none(),
                "{PROP}: fps_base should be omitted: {inspect}"
            );
        } else {
            near(PROP, "inspect fps_base", json_num(&inspect["fps_base"]), base, 1e-5);
        }
    }

    let seed_args = vec![
        arg_u("fps", 25),
        arg_f("base", 2.0),
        arg_i("start", 2),
        arg_i("end", 5),
        arg_u("cur", 3),
    ];
    let _ = run_blood(&sb, session, fps_script, false, &seed_args, PROP);
    let baseline = rpc_ok(&sb, session, "scene.inspect", json!({}), PROP);

    let bad_script = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let what = baku.arg_i32("what", 0i32)
    if what == 0i32 { s.frame_range(-1i32, 10i32)? }
    else if what == 1i32 { s.frame_range(5i32, 4i32)? }
    else if what == 2i32 { s.frame_range(0i32, 1048575i32)? }
    else if what == 3i32 { s.fps(0u32)? }
    else if what == 4i32 { s.fps_ex(32768u32, 1.0)? }
    else if what == 5i32 { s.fps_ex(24u32, 0.0)? }
    else if what == 6i32 { s.fps_ex(24u32, -1.0)? }
    else if what == 7i32 { s.frame(1048575u32)? }
    else if what == 8i32 { s.fps_ex(24u32, 0.000001)? }
    else { s.fps_ex(24u32, 1000001.0)? }
}
"#;
    for what in 0..=9 {
        let args = vec![arg_i("what", what)];
        let _ = run_blood_err(&sb, session, bad_script, false, &args, PROP);
        let now = rpc_ok(&sb, session, "scene.inspect", json!({}), PROP);
        for key in ["frame_start", "frame_end", "frame_current", "fps", "fps_base"] {
            assert_eq!(now[key], baseline[key], "{PROP}: invalid call {what} mutated {key}");
        }
    }

    let reply = bku1_set_frame(&daemon, session, -7, 10);
    assert_reply_frame(&reply, -7, 10, PROP);
    let neg = rpc_ok(&sb, session, "scene.inspect", json!({}), PROP);
    assert_eq!(neg["frame_current"].as_i64(), Some(-7), "{PROP}: negative current frame");

    let bad_lo = bku1_set_frame(&daemon, session, -1_048_575, 11);
    assert_ne!(bad_lo.op, 0x85, "{PROP}: out-of-range low BKU1 frame must fail");
    let unchanged = rpc_ok(&sb, session, "scene.inspect", json!({}), PROP);
    assert_eq!(unchanged["frame_current"].as_i64(), Some(-7), "{PROP}: low reject preserved frame");

    let reply = bku1_set_frame(&daemon, session, -1_048_574, 12);
    assert_reply_frame(&reply, -1_048_574, 12, PROP);
    let bad_hi = bku1_set_frame(&daemon, session, 1_048_575, 13);
    assert_ne!(bad_hi.op, 0x85, "{PROP}: out-of-range high BKU1 frame must fail");
    let unchanged = rpc_ok(&sb, session, "scene.inspect", json!({}), PROP);
    assert_eq!(
        unchanged["frame_current"].as_i64(),
        Some(-1_048_574),
        "{PROP}: high reject preserved frame"
    );

    let reply = bku1_set_frame(&daemon, session, 1_048_574, 14);
    assert_reply_frame(&reply, 1_048_574, 14, PROP);
    let hi = rpc_ok(&sb, session, "scene.inspect", json!({}), PROP);
    assert_eq!(hi["frame_current"].as_i64(), Some(1_048_574), "{PROP}: max current frame");

    let inspected = rpc_ok(
        &sb,
        session,
        "scene.object_inspect",
        json!({"name": "Box", "frames": [-1_048_574, -7, 0, 1_048_574]}),
        PROP,
    );
    let rows = inspected["frames"].as_array().expect("object_inspect frames");
    let got_frames: Vec<i64> = rows.iter().filter_map(|r| r["frame"].as_i64()).collect();
    assert_eq!(
        got_frames,
        vec![-1_048_574, -7, 0, 1_048_574],
        "{PROP}: object_inspect frame echo"
    );
    for row in rows {
        assert!(
            row["objects"].as_array().is_some_and(|o| !o.is_empty()),
            "{PROP}: object_inspect row has no objects: {row}"
        );
    }
    let after_inspect = rpc_ok(&sb, session, "scene.inspect", json!({}), PROP);
    assert_eq!(
        after_inspect["frame_current"].as_i64(),
        Some(1_048_574),
        "{PROP}: object_inspect restored current frame"
    );
    let _ = rpc_err_code(
        &sb,
        session,
        "scene.object_inspect",
        json!({"name": "Box", "frames": [1_048_575]}),
        "VALIDATION_ERROR",
        PROP,
    );
}

const BMOT_SCRIPT: &str = r#"use baku;
priv fn say(line: str) needs { std.sys.Stdio } {
    std.sys.Stdio.write_out(std.bytes.of_str("${line}\n")) ?? ()
}
priv fn encode_ok(c: baku.BmotClipV1) -> bool {
    let .Some(bytes) = baku.encode_bmot_v1(c) else { return false }
    let _ = bytes
    true
}
pub fn run(s: baku.Scene) needs { baku.Baku, std.sys.Fs, std.sys.Stdio } fails { baku.BaError } {
    let frames_in = baku.arg_u32("frames", 2u32).to_u64()
    let joints_in = baku.arg_u32("joints", 2u32).to_u64()
    let shapes_in = baku.arg_u32("shapes", 0u32).to_u64()
    let rig_kind = baku.arg_u32("rig_kind", 0u32)
    let fps_in = baku.arg_f32("fps", 24.0)
    let contacts = baku.arg_bool("contacts", false)
    let author = baku.arg_bool("author", false)
    let looping = baku.arg_bool("looping", false)
    let badmode = baku.arg_i32("badmode", 0i32)
    let badcase = baku.arg_i32("badcase", 0i32)
    let use_encode = baku.arg_bool("use_encode", false)
    let path = baku.arg_str("path", "clip.bmot")
    let frames = if badcase == 1i32 { 0u64 } else { frames_in }
    let joints = if badcase == 2i32 { 0u64 } else { joints_in }
    let shapes = shapes_in
    let fps = if badcase == 3i32 { 0.0 } else if badcase == 4i32 { -1.0 } else { fps_in }

    let names = std.Vec.with_capacity<str>(joints)
    let parents = std.Vec.with_capacity<i32>(joints)
    let rest = std.Vec.with_capacity<f32>(joints * 3u64)
    for j in 0..joints {
        if badcase == 9i32 && j == 0u64 {
            names.push("")
        } else if badmode == 1i32 {
            names.push("J0")
        } else {
            names.push("J${j}")
        }
        if badcase != 5i32 || j == 0u64 {
            parents.push(if j == 0u64 { -1i32 } else { (j - 1u64).to_i32() })
        }
        rest.push(j.to_f32() * 0.5)
        if badcase == 6i32 && j == 0u64 {
            rest.push(0.0)
        } else {
            rest.push(0.0)
            rest.push(0.0)
        }
    }
    let snames = std.Vec.with_capacity<str>(shapes)
    for k in 0..shapes { snames.push("S${k}") }
    let root = std.Vec.with_capacity<f32>(frames * 3u64)
    let rot = std.Vec.with_capacity<f32>(frames * joints * 4u64)
    for f in 0..frames {
        root.push(f.to_f32() * 0.25)
        if badcase == 7i32 && f == 0u64 {
            root.push(1.0)
        } else {
            root.push(1.0)
            root.push(f.to_f32() * -0.5)
        }
        for j in 0..joints {
            rot.push(0.0)
            rot.push(0.0)
            if badcase == 8i32 && f == 0u64 && j == 0u64 {
                rot.push(0.0)
            } else if badmode == 2i32 && j == 0u64 {
                rot.push(0.0)
                rot.push(2.0)
            } else {
                rot.push(0.0)
                rot.push(1.0)
            }
        }
    }
    let fc = std.Vec.with_capacity<f32>(frames * 4u64)
    if contacts {
        for f in 0..frames {
            let v = if (f % 2u64) == 0u64 { 0.0 } else { 1.0 }
            fc.push(v)
            fc.push(v)
            fc.push(v)
            fc.push(v)
        }
    }
    let bs = std.Vec.with_capacity<f32>(frames * shapes)
    if shapes > 0u64 {
        for f in 0..frames {
            for k in 0..shapes {
                if badcase != 10i32 || f != 0u64 || k != 0u64 {
                    bs.push(f.to_f32() + k.to_f32() * 0.25)
                }
            }
        }
    }
    let ka = std.Vec.with_capacity<u8>(frames)
    if author {
        for f in 0..frames {
            if (f % 2u64) == 0u64 { ka.push(0u8) } else { ka.push(1u8) }
        }
    }
    let clip = baku.BmotClipV1 {
        fps: fps,
        rig_kind: rig_kind,
        looping: looping,
        frame_count: frames,
        joint_names: names,
        parent_indices: parents,
        rest_offsets: rest,
        blendshape_names: snames,
        root_pos: root,
        joint_rot: rot,
        foot_contacts: fc,
        blendshapes: bs,
        key_author: ka,
    }
    if use_encode {
        let ok = encode_ok(clip)
        say("enc=${ok}")
    } else {
        let ok = baku.write_bmot_v1(path, clip)
        say("wrote=${ok}")
    }
}
"#;

#[test]
fn t08d_s04_bmot_blood_codec_roundtrip_and_rejection() {
    const PROP: &str = "P-BB-08D-S04-2";
    let sb = Sandbox::new("t08-s04-bmot").expect("sandbox");
    let session = "s";
    let fps_choices = [24.0f32, 25.0, 30.0, 59.94, 120.0];
    let kind_names = ["canonical", "mhr", "smpl", "mixamo", "bvh"];

    bb_property(
        PROP,
        8,
        gens::tuple((
            gens::tuple((
                gens::u32_range(1..=4),
                gens::u32_range(1..=3),
                gens::u32_range(0..=2),
            )),
            gens::tuple((
                gens::usize_range(0..=fps_choices.len() - 1),
                gens::u32_range(0..=4),
            )),
            gens::tuple((gens::bool(), gens::bool(), gens::bool())),
        )),
        |_cx, (t1, t2, t3)| {
            let ((frames, joints, shapes), (fps_idx, rig_kind), (contacts, author, looping)) = (t1, t2, t3);
            let fps_v = fps_choices[fps_idx];
            let path = sb.path("pbt_clip.bmot");
            let path_s = path.to_string_lossy().into_owned();
            let _ = fs::remove_file(&path);
            let fps_arg = arg_f("fps", f64::from(fps_v));
            let expected_fps = fps_arg.1.parse::<f32>().expect("parse fps arg");
            let args = vec![
                arg_u("frames", frames),
                arg_u("joints", joints),
                arg_u("shapes", shapes),
                arg_u("rig_kind", rig_kind),
                fps_arg,
                arg_b("contacts", contacts),
                arg_b("author", author),
                arg_b("looping", looping),
                arg_i("badmode", 0),
                arg_i("badcase", 0),
                arg_b("use_encode", false),
                arg_s("path", &path_s),
            ];
            let out = run_blood(&sb, session, BMOT_SCRIPT, false, &args, PROP);
            prop_assert_eq!(blood_stdout(&out).trim(), "wrote=true", "{}: writer result", PROP);
            let bytes = fs::read(&path).expect("read written bmot");
            prop_assert!(bytes.len() >= 128, "{}: short bmot {}", PROP, bytes.len());
            prop_assert_eq!(&bytes[0..4], b"BMOT", "{}: magic", PROP);
            let expected_flags = (if contacts { 1u32 } else { 0 })
                | (if author { 2u32 } else { 0 })
                | (if looping { 4u32 } else { 0 });
            prop_assert_eq!(u32_at(&bytes, 8), expected_flags, "{}: flags", PROP);
            prop_assert_eq!(u32_at(&bytes, 4), 1, "{}: version", PROP);
            prop_assert!(
                bytes[32..96].iter().all(|&b| b == 0),
                "{}: reserved header bytes not zero",
                PROP
            );
            let payload_digest = blake3::hash(&bytes[128..]);
            prop_assert_eq!(
                &bytes[96..128],
                payload_digest.as_bytes().as_slice(),
                "{}: payload digest",
                PROP
            );
            let layout = parse_bmot_layout(&bytes);
            prop_assert_eq!(layout.flags, expected_flags, "{}: parsed flags", PROP);
            prop_assert_eq!(layout.fps.to_bits(), expected_fps.to_bits(), "{}: fps bits", PROP);
            prop_assert_eq!(layout.frames, frames, "{}: frames", PROP);
            prop_assert_eq!(layout.joints, joints, "{}: joints", PROP);
            prop_assert_eq!(layout.shapes, shapes, "{}: shapes", PROP);
            prop_assert_eq!(layout.rig_kind, rig_kind, "{}: rig_kind", PROP);

            let expected_joint_names: Vec<String> = (0..joints).map(|j| format!("J{j}")).collect();
            let expected_shape_names: Vec<String> = (0..shapes).map(|k| format!("S{k}")).collect();
            prop_assert_eq!(&layout.joint_names, &expected_joint_names, "{}: joint names", PROP);
            prop_assert_eq!(&layout.shape_names, &expected_shape_names, "{}: shape names", PROP);

            let j = joints as usize;
            let f = frames as usize;
            let s = shapes as usize;
            let mut pre_pad = 128 + ((2 * j + 3) & !3) + 12 * j;
            for name in layout.joint_names.iter().chain(layout.shape_names.iter()) {
                pre_pad += 2 + name.len();
            }
            let expected_root_off = pre_pad.next_multiple_of(16);
            prop_assert_eq!(layout.root_off, expected_root_off, "{}: root offset", PROP);
            let expected_len = expected_root_off
                + 12 * f
                + 16 * f * j
                + if contacts { 16 * f } else { 0 }
                + 4 * f * s
                + if author { f } else { 0 };
            prop_assert_eq!(bytes.len(), expected_len, "{}: total length", PROP);

            let root = &bytes[layout.root_off..layout.root_off + 12 * f];
            for (fi, chunk) in root.as_chunks::<12>().0.iter().enumerate() {
                let got = [f32_at(chunk, 0), f32_at(chunk, 4), f32_at(chunk, 8)];
                let ff = fi as f32;
                let want = [ff * 0.25, 1.0, -0.5 * ff];
                for c in 0..3 {
                    prop_assert!(
                        (got[c] - want[c]).abs() < 1e-6,
                        "{}: root_pos frame {} comp {} = {} want {}",
                        PROP, fi, c, got[c], want[c]
                    );
                }
            }
            let rot = &bytes[layout.rot_off..layout.rot_off + 16 * f * j];
            for (qi, chunk) in rot.as_chunks::<16>().0.iter().enumerate() {
                let q = [f32_at(chunk, 0), f32_at(chunk, 4), f32_at(chunk, 8), f32_at(chunk, 12)];
                prop_assert_eq!(
                    q,
                    [0.0f32, 0.0, 0.0, 1.0],
                    "{}: joint_rot quat {}",
                    PROP, qi
                );
            }
            if contacts {
                let off = layout.contacts_off.expect("contacts offset");
                let fc = &bytes[off..off + 16 * f];
                for (fi, chunk) in fc.as_chunks::<16>().0.iter().enumerate() {
                    let want = if fi.is_multiple_of(2) { 0.0f32 } else { 1.0f32 };
                    let got = [
                        f32_at(chunk, 0),
                        f32_at(chunk, 4),
                        f32_at(chunk, 8),
                        f32_at(chunk, 12),
                    ];
                    prop_assert_eq!(got, [want, want, want, want], "{}: contacts frame {}", PROP, fi);
                }
            } else {
                prop_assert!(layout.contacts_off.is_none(), "{}: unexpected contacts", PROP);
            }
            if shapes > 0 {
                let off = layout.shapes_off.expect("shapes offset");
                let bs = &bytes[off..off + 4 * f * s];
                for (idx, chunk) in bs.as_chunks::<4>().0.iter().enumerate() {
                    let fi = idx / s;
                    let ki = idx % s;
                    let want = fi as f32 + ki as f32 * 0.25;
                    prop_assert!(
                        (f32_at(chunk, 0) - want).abs() < 1e-6,
                        "{}: blendshape {} = {} want {}",
                        PROP, idx, f32_at(chunk, 0), want
                    );
                }
            } else {
                prop_assert!(layout.shapes_off.is_none(), "{}: unexpected blendshapes", PROP);
            }
            if author {
                let off = layout.author_off.expect("author offset");
                for (fi, &byte) in bytes[off..off + f].iter().enumerate() {
                    let want = u8::from(!fi.is_multiple_of(2));
                    prop_assert_eq!(byte, want, "{}: key_author frame {}", PROP, fi);
                }
            } else {
                prop_assert!(layout.author_off.is_none(), "{}: unexpected key_author", PROP);
            }

            let info = rpc_ok(&sb, session, "mocap.info", json!({"path": path_s}), PROP);
            prop_assert_eq!(info["ok"].as_bool(), Some(true), "{}: info ok", PROP);
            prop_assert_eq!(info["version"].as_u64(), Some(1), "{}: info version", PROP);
            prop_assert_eq!(
                info["rig_kind"].as_str(),
                Some(kind_names[rig_kind as usize]),
                "{}: info rig_kind",
                PROP
            );
            prop_assert!(
                (json_num(&info["fps"]) - f64::from(expected_fps)).abs() < 1e-5,
                "{}: info fps {}",
                PROP, info["fps"]
            );
            prop_assert_eq!(info["frame_count"].as_u64(), Some(u64::from(frames)), "{}: info frames", PROP);
            prop_assert_eq!(info["joint_count"].as_u64(), Some(u64::from(joints)), "{}: info joints", PROP);
            prop_assert_eq!(info["blendshape_count"].as_u64(), Some(u64::from(shapes)), "{}: info shapes", PROP);
            prop_assert_eq!(info["has_contacts"].as_bool(), Some(contacts), "{}: info contacts", PROP);
            prop_assert_eq!(info["has_author"].as_bool(), Some(author), "{}: info author", PROP);
            prop_assert_eq!(info["looping"].as_bool(), Some(looping), "{}: info looping", PROP);
            prop_assert_eq!(info["bytes"].as_u64(), Some(bytes.len() as u64), "{}: info bytes", PROP);
            let file_hex = blake3::hash(&bytes).to_hex().to_string();
            prop_assert_eq!(info["blake3"].as_str(), Some(file_hex.as_str()), "{}: info blake3", PROP);
            let payload_hex = payload_digest.to_hex().to_string();
            prop_assert_eq!(
                info["payload_blake3"].as_str(),
                Some(payload_hex.as_str()),
                "{}: info payload_blake3",
                PROP
            );
            let info_names: Vec<&str> = info["joint_names"]
                .as_array()
                .expect("info joint_names")
                .iter()
                .filter_map(Value::as_str)
                .collect();
            let expected_name_refs: Vec<&str> = expected_joint_names.iter().map(String::as_str).collect();
            prop_assert_eq!(info_names, expected_name_refs, "{}: info joint names", PROP);
            let raw_duration = (f64::from(frames) - 1.0) / f64::from(expected_fps);
            let expected_duration = (raw_duration * 10000.0).round() / 10000.0;
            prop_assert!(
                (json_num(&info["duration_s"]) - expected_duration).abs() < 1e-6,
                "{}: info duration {} want {}",
                PROP, info["duration_s"], expected_duration
            );
            let agent_frames = if author { u64::from(frames) / 2 } else { u64::from(frames) };
            let animator_frames = if author { u64::from(frames) - agent_frames } else { 0 };
            prop_assert_eq!(info["agent_frames"].as_u64(), Some(agent_frames), "{}: agent frames", PROP);
            prop_assert_eq!(info["animator_frames"].as_u64(), Some(animator_frames), "{}: animator frames", PROP);
        },
    )
    .check();

    for badmode in [1i32, 2i32] {
        let path = sb.path(format!("cross_{badmode}.bmot"));
        let _ = fs::remove_file(&path);
        let path_s = path.to_string_lossy().into_owned();
        let args = vec![
            arg_u("frames", 2),
            arg_u("joints", 2),
            arg_u("shapes", 0),
            arg_u("rig_kind", 0),
            arg_f("fps", 24.0),
            arg_b("contacts", false),
            arg_b("author", false),
            arg_b("looping", false),
            arg_i("badmode", badmode),
            arg_i("badcase", 0),
            arg_b("use_encode", false),
            arg_s("path", &path_s),
        ];
        let out = run_blood(&sb, session, BMOT_SCRIPT, false, &args, PROP);
        assert_eq!(blood_stdout(&out).trim(), "wrote=true", "{PROP}: cross-codec write {badmode}");
        assert!(path.exists(), "{PROP}: cross-codec file must exist for {badmode}");
        let _ = rpc_err_code(
            &sb,
            session,
            "mocap.info",
            json!({"path": path_s}),
            "VALIDATION_ERROR",
            PROP,
        );
    }

    for badcase in [1i32, 2, 3, 4, 5, 6, 7, 8, 9, 10] {
        let shapes = if badcase == 10 { 1 } else { 0 };
        let base_args = |use_encode: bool, path: &str| {
            vec![
                arg_u("frames", 2),
                arg_u("joints", 2),
                arg_u("shapes", shapes),
                arg_u("rig_kind", 0),
                arg_f("fps", 24.0),
                arg_b("contacts", false),
                arg_b("author", false),
                arg_b("looping", false),
                arg_i("badmode", 0),
                arg_i("badcase", badcase),
                arg_b("use_encode", use_encode),
                arg_s("path", path),
            ]
        };
        let enc_out = run_blood(&sb, session, BMOT_SCRIPT, false, &base_args(true, "unused.bmot"), PROP);
        assert_eq!(
            blood_stdout(&enc_out).trim(),
            "enc=false",
            "{PROP}: encode_bmot_v1 must reject badcase {badcase}"
        );
        let bad_path = sb.path("bad_invalid.bmot");
        let _ = fs::remove_file(&bad_path);
        let bad_s = bad_path.to_string_lossy().into_owned();
        let write_out = run_blood(&sb, session, BMOT_SCRIPT, false, &base_args(false, &bad_s), PROP);
        assert_eq!(
            blood_stdout(&write_out).trim(),
            "wrote=false",
            "{PROP}: write_bmot_v1 must reject badcase {badcase}"
        );
        assert!(
            !bad_path.exists(),
            "{PROP}: rejected write_bmot_v1 left a file for badcase {badcase}"
        );
    }
}

#[test]
#[ignore = "known-bug: crates/ba-ffi/src/engine/mod.rs:1382 — Scene.render WORKBENCH preview ignores camera-bound timeline markers and renders with the scene active camera"]
fn t08d_s04_workbench_render_honors_marker_cameras() {
    const PROP: &str = "P-BB-08D-S04-4";
    let sb = Sandbox::new("t08-s04-wb-markers").expect("sandbox");
    let session = "s";
    let script = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let _ = s.box("BugBox", 2.0, 2.0, 2.0)?
    s.frame_range(0i32, 6i32)?
    let _ = s.shot(baku.Shot { frame: 0u32, name: "Wide", camera: baku.camera(35.0).at(0.0, -6.0, 2.0).look_at(0.0, 0.0, 0.0) })?
    let _ = s.shot(baku.Shot { frame: 3u32, name: "Tight", camera: baku.camera(85.0).at(2.5, -2.0, 0.5).look_at(0.0, 0.0, 0.0) })?
    s.frame(0u32)?
}
"#;
    let _ = run_blood(&sb, session, script, true, &[], PROP);
    let (_, img0) = render_workbench_png(&sb, session, "wb_0.png", 0, 64, 48, PROP);
    let (_, img3) = render_workbench_png(&sb, session, "wb_3.png", 3, 64, 48, PROP);
    let d = image_diff(&img0, &img3).expect("diff marker cut 0-3");
    assert!(
        d.changed_frac > 0.05 || d.mae > 3.0,
        "{PROP}: camera-bound marker at frame 3 must change Workbench pixels: {d:?}"
    );
}

#[test]
fn t08d_s04_mocap_bvh_smpl_timing_and_scale_invariants() {
    const PROP: &str = "P-BB-08D-S04-3";
    let sb = Sandbox::new("t08-s04-mocap").expect("sandbox");
    let session = "s";

    let bvh_a = build_bvh("Hips", "Spine", 4, 0.04, true);
    let path_a = sb.path("bvh_a.bmot");
    let path_a_s = path_a.to_string_lossy().into_owned();
    let res_a = rpc_ok(
        &sb,
        session,
        "mocap.import_bvh",
        json!({"bvh_text": bvh_a, "out_path": path_a_s, "unit_scale": 1.0, "looping": false}),
        PROP,
    );
    assert_eq!(res_a["ok"].as_bool(), Some(true), "{PROP}: import_bvh A {res_a}");
    assert_eq!(res_a["rig_kind"].as_str(), Some("bvh"), "{PROP}: BVH rig_kind");
    assert_eq!(res_a["frame_count"].as_u64(), Some(4), "{PROP}: BVH frames");
    assert_eq!(res_a["joint_count"].as_u64(), Some(2), "{PROP}: BVH joints");
    let bytes_a = fs::read(&path_a).expect("read bvh_a.bmot");
    let layout_a = parse_bmot_layout(&bytes_a);
    assert_eq!(layout_a.fps.to_bits(), 25.0f32.to_bits(), "{PROP}: Frame Time 0.04 -> 25 fps");
    assert_eq!(layout_a.frames, 4, "{PROP}: header frames");
    assert_eq!(layout_a.joints, 2, "{PROP}: header joints");
    assert_eq!(layout_a.rig_kind, 4, "{PROP}: BVH rig_kind code");
    assert_eq!(layout_a.flags & 4, 0, "{PROP}: looping must be off");
    let info_a = rpc_ok(&sb, session, "mocap.info", json!({"path": path_a_s}), PROP);
    near(PROP, "bvh duration", json_num(&info_a["duration_s"]), 0.12, 1e-6);

    let bvh_b = build_bvh("Hips", "Spine", 4, 0.04, true);
    let path_b = sb.path("bvh_b.bmot");
    let path_b_s = path_b.to_string_lossy().into_owned();
    let res_b = rpc_ok(
        &sb,
        session,
        "mocap.import_bvh",
        json!({"bvh_text": bvh_b, "out_path": path_b_s, "unit_scale": 0.5, "looping": false}),
        PROP,
    );
    assert_eq!(res_b["ok"].as_bool(), Some(true), "{PROP}: import_bvh B {res_b}");
    let bytes_b = fs::read(&path_b).expect("read bvh_b.bmot");
    let layout_b = parse_bmot_layout(&bytes_b);
    let root_a: Vec<f32> = bytes_a[layout_a.root_off..layout_a.root_off + 4 * 12]
        .as_chunks::<4>().0.iter()
        .map(|c| f32_at(c, 0))
        .collect();
    let root_b: Vec<f32> = bytes_b[layout_b.root_off..layout_b.root_off + 4 * 12]
        .as_chunks::<4>().0.iter()
        .map(|c| f32_at(c, 0))
        .collect();
    assert_eq!(root_a.len(), root_b.len(), "{PROP}: root_pos length");
    assert!(
        root_a.iter().any(|v| v.abs() > 0.25),
        "{PROP}: root translation must be non-trivial: {root_a:?}"
    );
    for (idx, (a, b)) in root_a.iter().zip(root_b.iter()).enumerate() {
        assert!(
            (f64::from(*b) - 0.5 * f64::from(*a)).abs() < 2e-5,
            "{PROP}: unit_scale linearity at root[{idx}]: a={a} b={b}"
        );
    }
    assert_unit_quats(&bytes_a, layout_a.rot_off, 4 * 2, PROP);

    let bvh_zero = build_bvh("Hips", "Spine", 2, 0.04, false);
    let path_zero = sb.path("bvh_zero.bmot");
    let path_zero_s = path_zero.to_string_lossy().into_owned();
    let _ = rpc_ok(
        &sb,
        session,
        "mocap.import_bvh",
        json!({"bvh_text": bvh_zero, "out_path": path_zero_s, "unit_scale": 1.0}),
        PROP,
    );
    let bytes_zero = fs::read(&path_zero).expect("read bvh_zero.bmot");
    let layout_zero = parse_bmot_layout(&bytes_zero);
    for (idx, chunk) in bytes_zero[layout_zero.rot_off..layout_zero.rot_off + 2 * 2 * 16]
        .as_chunks::<16>().0.iter()
        .enumerate()
    {
        let w = f32_at(chunk, 12).abs();
        assert!(w >= 0.999_999, "{PROP}: zero rotation quat {idx} w={w}");
        for off in [0, 4, 8] {
            assert!(f32_at(chunk, off).abs() < 1e-5, "{PROP}: identity quat {idx} xyz");
        }
    }

    let mixamo = build_bvh("mixamorig:Hips", "Spine", 2, 0.04, true);
    let path_mix = sb.path("mixamo.bmot");
    let path_mix_s = path_mix.to_string_lossy().into_owned();
    let res_mix = rpc_ok(
        &sb,
        session,
        "mocap.import_bvh",
        json!({"bvh_text": mixamo, "out_path": path_mix_s, "unit_scale": 1.0}),
        PROP,
    );
    assert_eq!(res_mix["rig_kind"].as_str(), Some("mixamo"), "{PROP}: mixamo rig_kind");
    let bytes_mix = fs::read(&path_mix).expect("read mixamo.bmot");
    assert_eq!(parse_bmot_layout(&bytes_mix).rig_kind, 3, "{PROP}: mixamo header code");
    let dup = build_bvh("Bone", "Bone", 2, 0.04, true);
    let path_dup = sb.path("dup.bmot");
    let path_dup_s = path_dup.to_string_lossy().into_owned();
    let res_dup = rpc_ok(
        &sb,
        session,
        "mocap.import_bvh",
        json!({"bvh_text": dup, "out_path": path_dup_s, "unit_scale": 1.0}),
        PROP,
    );
    assert_eq!(res_dup["ok"].as_bool(), Some(true), "{PROP}: duplicate import {res_dup}");
    let info_dup = rpc_ok(&sb, session, "mocap.info", json!({"path": path_dup_s}), PROP);
    let dup_names: Vec<&str> = info_dup["joint_names"]
        .as_array()
        .expect("dup joint_names")
        .iter()
        .filter_map(Value::as_str)
        .collect();
    assert_eq!(dup_names, vec!["Bone", "Bone_2"], "{PROP}: duplicate joint rename");

    let hierarchy = bvh_hierarchy("Hips", "Spine");
    let bad_cases = [
        ("ft0", build_bvh("Hips", "Spine", 1, 0.0, true)),
        ("ftneg", build_bvh("Hips", "Spine", 1, -0.1, true)),
        ("nomotion", hierarchy.clone()),
        ("zerorows", build_bvh("Hips", "Spine", 0, 0.04, true)),
        (
            "shortrow",
            format!(
                "{hierarchy}MOTION\nFrames: 1\nFrame Time: 0.04\n0.0 1.0 0.0 0.0 0.0 0.0 0.0 0.0\n"
            ),
        ),
    ];
    for (name, text) in bad_cases {
        let out = sb.path(format!("bad_bvh_{name}.bmot"));
        let _ = fs::remove_file(&out);
        let out_s = out.to_string_lossy().into_owned();
        let _ = rpc_err_code(
            &sb,
            session,
            "mocap.import_bvh",
            json!({"bvh_text": text, "out_path": out_s}),
            "VALIDATION_ERROR",
            PROP,
        );
        assert!(!out.exists(), "{PROP}: bad BVH {name} left output file");
    }

    for (flags, expected_root) in [(1u32, [1.0f64, -2.0, 0.0]), (3u32, [1.0, 0.0, 2.0])] {
        let bytes = build_smpl_v1(50.0, 3, 24, flags);
        let smpl_path = sb.write_file(format!("smpl_{flags}.bin"), &bytes).expect("write smpl");
        let out = sb.path(format!("smpl_{flags}.bmot"));
        let out_s = out.to_string_lossy().into_owned();
        let res = rpc_ok(
            &sb,
            session,
            "mocap.import_smpl",
            json!({
                "smpl_path": smpl_path.to_string_lossy(),
                "out_path": out_s,
                "source_fps": 30.0
            }),
            PROP,
        );
        assert_eq!(res["ok"].as_bool(), Some(true), "{PROP}: import_smpl {flags} {res}");
        assert_eq!(res["rig_kind"].as_str(), Some("smpl"), "{PROP}: smpl rig_kind");
        assert_eq!(res["frame_count"].as_u64(), Some(3), "{PROP}: smpl frames");
        assert_eq!(res["joint_count"].as_u64(), Some(24), "{PROP}: smpl joints");
        near(PROP, "smpl fps", json_num(&res["fps"]), 50.0, 1e-5);
        let out_bytes = fs::read(&out).expect("read smpl bmot");
        let layout = parse_bmot_layout(&out_bytes);
        assert_eq!(layout.fps.to_bits(), 50.0f32.to_bits(), "{PROP}: smpl header fps");
        assert_eq!(layout.frames, 3, "{PROP}: smpl header frames");
        assert_eq!(layout.joints, 24, "{PROP}: smpl header joints");
        assert_eq!(layout.rig_kind, 2, "{PROP}: smpl rig_kind code");
        let info = rpc_ok(&sb, session, "mocap.info", json!({"path": out_s}), PROP);
        near(PROP, "smpl duration", json_num(&info["duration_s"]), 0.04, 1e-6);
        let root0 = [
            f64::from(f32_at(&out_bytes, layout.root_off)),
            f64::from(f32_at(&out_bytes, layout.root_off + 4)),
            f64::from(f32_at(&out_bytes, layout.root_off + 8)),
        ];
        vec3_near(PROP, "smpl root_pos frame0", root0, expected_root, 1e-4);
        assert_unit_quats(&out_bytes, layout.rot_off, 3 * 24, PROP);
    }
    let valid = build_smpl_v1(50.0, 3, 24, 1);
    let valid_path = sb.write_file("smpl_valid_invalid.bin", &valid).expect("write valid smpl");
    let valid_s = valid_path.to_string_lossy().into_owned();
    let mut version2 = valid.clone();
    version2[4..8].copy_from_slice(&2u32.to_le_bytes());
    let ver_path = sb.write_file("smpl_version2.bin", &version2).expect("write v2 smpl");
    let empty_path = sb.write_file("smpl_empty.bin", []).expect("write empty smpl");
    let trunc_path = sb
        .write_file("smpl_trunc.bin", &valid[..valid.len() - 1])
        .expect("write trunc smpl");
    let invalids: Vec<Value> = vec![
        json!({"smpl_path": ver_path.to_string_lossy(), "out_path": sb.path("bad_sv.bmot").to_string_lossy()}),
        json!({"smpl_path": empty_path.to_string_lossy(), "out_path": sb.path("bad_se.bmot").to_string_lossy()}),
        json!({"smpl_path": trunc_path.to_string_lossy(), "out_path": sb.path("bad_st.bmot").to_string_lossy()}),
        json!({"smpl_path": valid_s.clone(), "out_path": sb.path("bad_sf.bmot").to_string_lossy(), "source_fps": 0.0}),
        json!({"smpl_path": valid_s}),
    ];
    for (idx, params) in invalids.into_iter().enumerate() {
        let out_path = params
            .get("out_path")
            .and_then(Value::as_str)
            .map(|p| sb.path(p));
        let _ = rpc_err_code(&sb, session, "mocap.import_smpl", params, "VALIDATION_ERROR", PROP);
        if let Some(path) = out_path {
            assert!(!path.exists(), "{PROP}: invalid smpl {idx} left output file");
        }
    }
}

#[test]
fn t08d_s04_markers_shots_replacement_naming_and_partition() {
    const PROP: &str = "P-BB-08D-S04-4";
    let sb = Sandbox::new("t08-s04-shots").expect("sandbox");
    let session = "s";
    let shots_script = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let long = baku.arg_str("long", "Beat")
    let _ = s.box("Collide", 2.0, 2.0, 2.0)?
    let _ = s.box("MarkerBox", 4.0, 4.0, 4.0)?
    s.frame_range(0i32, 12i32)?
    let _ = s.shot(baku.Shot { frame: 9u32, name: "Late", camera: baku.camera(70.0).at(2.0, -4.5, 2.0).look_at(0.0, 0.0, 0.0) })?
    let _ = s.shot(baku.Shot { frame: 0u32, name: "Wide", camera: baku.camera(35.0).at(0.0, -6.0, 2.0).look_at(0.0, 0.0, 0.0) })?
    let _ = s.shot(baku.Shot { frame: 5u32, name: "Close", camera: baku.camera(85.0).at(0.0, -2.2, 0.8).look_at(0.0, 0.0, 0.0) })?
    let _ = s.shot(baku.Shot { frame: 7u32, name: "Mid", camera: baku.camera(50.0).at(-2.0, -5.0, 1.5).look_at(0.0, 0.0, 0.0) })?
    let _ = s.shot(baku.Shot { frame: 3u32, name: "Collide", camera: baku.camera(60.0).at(2.5, -3.0, 1.0).look_at(0.0, 0.0, 0.0) })?
    let _ = s.beat(baku.Beat { frame: 2u32, name: "BeatA" })?
    let _ = s.beat(baku.Beat { frame: 2u32, name: "BeatB" })?
    let _ = s.beat(baku.Beat { frame: 4u32, name: long })?
    s.frame(0u32)?
}
"#;
    let long_name = "Z".repeat(80);
    let long_arg = arg_s("long", &long_name);
    let _ = run_blood(&sb, session, shots_script, true, &[long_arg], PROP);

    let inspect = rpc_ok(&sb, session, "scene.inspect", json!({}), PROP);
    let markers = inspect["markers"].as_array().expect("markers array");
    assert_eq!(
        markers.len(),
        7,
        "{PROP}: marker count after same-frame replacements: {markers:?}"
    );
    let marker_expect = [
        (0i64, "Wide".to_owned(), Some("Wide")),
        (2, "BeatB".to_owned(), None),
        (3, "Collide".to_owned(), Some("Camera_Collide")),
        (4, "Z".repeat(63), None),
        (5, "Close".to_owned(), Some("Close")),
        (7, "Mid".to_owned(), Some("Mid")),
        (9, "Late".to_owned(), Some("Camera")),
    ];
    for (frame, name, camera) in marker_expect {
        let rows: Vec<&Value> = markers
            .iter()
            .filter(|m| m["frame"].as_i64() == Some(frame))
            .collect();
        assert_eq!(rows.len(), 1, "{PROP}: marker frame {frame} count in {markers:?}");
        assert_eq!(rows[0]["name"].as_str(), Some(name.as_str()), "{PROP}: marker {frame} name");
        match camera {
            Some(cam) => assert_eq!(
                rows[0]["camera"].as_str(),
                Some(cam),
                "{PROP}: marker {frame} camera"
            ),
            None => assert!(
                rows[0]["camera"].is_null(),
                "{PROP}: beat marker {frame} camera must be null"
            ),
        }
    }

    let shots = inspect["shots"].as_array().expect("shots array");
    let shot_expect = [
        (0i64, 2i64, 0i64, "Wide", "Wide", 35.0f64, [0.0, -6.0, 2.0]),
        (3, 4, 3, "Collide", "Camera_Collide", 60.0, [2.5, -3.0, 1.0]),
        (5, 6, 5, "Close", "Close", 85.0, [0.0, -2.2, 0.8]),
        (7, 8, 7, "Mid", "Mid", 50.0, [-2.0, -5.0, 1.5]),
        (9, 12, 9, "Late", "Camera", 70.0, [2.0, -4.5, 2.0]),
    ];
    assert_eq!(shots.len(), shot_expect.len(), "{PROP}: shot count {shots:?}");
    for (idx, (start, end, marker_frame, name, camera, lens, eye)) in shot_expect.into_iter().enumerate() {
        let row = &shots[idx];
        assert_eq!(row["frame_start"].as_i64(), Some(start), "{PROP}: shot {idx} start");
        assert_eq!(row["frame_end"].as_i64(), Some(end), "{PROP}: shot {idx} end");
        assert_eq!(row["frame_count"].as_i64(), Some(end - start + 1), "{PROP}: shot {idx} count");
        assert_eq!(
            row["marker_frame"].as_i64(),
            Some(marker_frame),
            "{PROP}: shot {idx} marker_frame"
        );
        assert_eq!(row["name"].as_str(), Some(name), "{PROP}: shot {idx} name");
        assert_eq!(row["camera"].as_str(), Some(camera), "{PROP}: shot {idx} camera");

        let cam_detail = rpc_ok(
            &sb,
            session,
            "scene.object_inspect",
            json!({"name": camera, "frame": marker_frame}),
            PROP,
        );
        near(PROP, "camera lens", json_num(&cam_detail["data"]["lens"]), lens, 1e-4);
        let got_eye = json_vec3(&cam_detail["transform"]["location"]);
        vec3_near(PROP, "camera eye", got_eye, eye, 2e-3);
    }

    let projected = rpc_ok(
        &sb,
        session,
        "camera.project",
        json!({"objects": ["MarkerBox"], "frame_start": 0, "frame_end": 12, "per_frame": true}),
        PROP,
    );
    let cams = projected["cameras"].as_array().expect("camera.project cameras");
    assert_eq!(cams.len(), shot_expect.len(), "{PROP}: camera.project segments {cams:?}");
    for (idx, (start, end, _, _, camera, _, _)) in shot_expect.into_iter().enumerate() {
        let seg = &cams[idx];
        assert_eq!(seg["frame_start"].as_i64(), Some(start), "{PROP}: segment {idx} start");
        assert_eq!(seg["frame_end"].as_i64(), Some(end), "{PROP}: segment {idx} end");
        assert_eq!(seg["camera"].as_str(), Some(camera), "{PROP}: segment {idx} camera");
    }
    let per_frame = projected["per_frame"].as_array().expect("camera.project per_frame");
    assert_eq!(per_frame.len(), 13, "{PROP}: per_frame count");
    for (frame, row) in per_frame.iter().enumerate() {
        let frame_i = frame as i64;
        let expected_cam = shot_expect
            .iter()
            .find(|(s, e, _, _, _, _, _)| frame_i >= *s && frame_i <= *e)
            .map(|(_, _, _, _, cam, _, _)| *cam)
            .unwrap_or_else(|| panic!("{PROP}: no shot covers frame {frame_i}"));
        assert_eq!(row["frame"].as_i64(), Some(frame_i), "{PROP}: per_frame frame");
        assert_eq!(
            row["camera"].as_str(),
            Some(expected_cam),
            "{PROP}: per_frame camera at {frame_i}"
        );
    }

    // Cycles render.frame resolves camera-bound timeline markers (via
    // snapshot_for_render), unlike the Workbench preview path.
    if require_cycles(PROP).is_some() {
        let render_names = [
            "cut_0.png",
            "cut_1.png",
            "cut_2.png",
            "cut_3.png",
            "cut_4.png",
            "cut_5.png",
            "cut_6.png",
            "cut_8.png",
            "cut_9.png",
            "cut_10.png",
        ];
        let render_frames = [0i64, 1, 2, 3, 4, 5, 6, 8, 9, 10];
        let mut images = Vec::new();
        for (name, frame) in render_names.iter().zip(render_frames) {
            let (_res, img) = render_cycles_png(&sb, session, name, frame, 64, 48, 1, PROP);
            images.push(img);
        }
        let d01 = image_diff(&images[0], &images[1]).expect("diff 0-1");
        assert!(d01.mae < 1.0 && d01.changed_frac < 0.005, "{PROP}: Wide stable 0->1: {d01:?}");
        let d23 = image_diff(&images[2], &images[3]).expect("diff 2-3");
        assert!(
            d23.changed_frac > 0.05 || d23.mae > 3.0,
            "{PROP}: cut at frame 3 must change pixels: {d23:?}"
        );
        let d34 = image_diff(&images[3], &images[4]).expect("diff 3-4");
        assert!(d34.mae < 1.0 && d34.changed_frac < 0.005, "{PROP}: Collide stable 3->4: {d34:?}");
        let d45 = image_diff(&images[4], &images[5]).expect("diff 4-5");
        assert!(
            d45.changed_frac > 0.05 || d45.mae > 3.0,
            "{PROP}: cut at frame 5 must change pixels: {d45:?}"
        );
        let d56 = image_diff(&images[5], &images[6]).expect("diff 5-6");
        assert!(d56.mae < 1.0 && d56.changed_frac < 0.005, "{PROP}: Close stable 5->6: {d56:?}");
        let d89 = image_diff(&images[7], &images[8]).expect("diff 8-9");
        assert!(
            d89.changed_frac > 0.05 || d89.mae > 3.0,
            "{PROP}: cut at frame 9 must change pixels: {d89:?}"
        );
        let d910 = image_diff(&images[8], &images[9]).expect("diff 9-10");
        assert!(d910.mae < 1.0 && d910.changed_frac < 0.005, "{PROP}: Late stable 9->10: {d910:?}");
    }

    let rollback_script = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let mode = baku.arg_i32("mode", 0i32)
    if mode == 0i32 {
        s.beat(baku.Beat { frame: 2u32, name: "" })?
    } else {
        s.shot(baku.Shot { frame: 4294967295u32, name: "Overflow", camera: baku.camera(50.0) })?
    }
}
"#;
    let before_err = rpc_ok(&sb, session, "scene.inspect", json!({}), PROP);
    for mode in [0i32, 1i32] {
        let args = vec![arg_i("mode", mode)];
        let _ = run_blood_err(&sb, session, rollback_script, false, &args, PROP);
        let after_err = rpc_ok(&sb, session, "scene.inspect", json!({}), PROP);
        assert_eq!(after_err["markers"], before_err["markers"], "{PROP}: rejection {mode} changed markers");
        assert_eq!(after_err["shots"], before_err["shots"], "{PROP}: rejection {mode} changed shots");
    }

    let tail_script = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let mode = baku.arg_i32("mode", 0i32)
    let _ = s.box("MarkerBox", 2.0, 2.0, 2.0)?
    s.frame_range(0i32, 12i32)?
    if mode == 0i32 {
        let _ = s.shot(baku.Shot { frame: 200u32, name: "Only", camera: baku.camera(55.0).at(0.0, -5.0, 2.0).look_at(0.0, 0.0, 0.0) })?
    } else {
        let _ = s.shot(baku.Shot { frame: 5u32, name: "Head", camera: baku.camera(45.0).at(0.0, -5.0, 2.0).look_at(0.0, 0.0, 0.0) })?
        let _ = s.shot(baku.Shot { frame: 200u32, name: "Tail", camera: baku.camera(75.0).at(1.0, -4.0, 2.0).look_at(0.0, 0.0, 0.0) })?
    }
    s.frame(0u32)?
}
"#;
    let _ = run_blood(&sb, session, tail_script, true, &[arg_i("mode", 0)], PROP);
    let inspect0 = rpc_ok(&sb, session, "scene.inspect", json!({}), PROP);
    let shots0 = inspect0["shots"].as_array().expect("shots0");
    assert_eq!(shots0.len(), 1, "{PROP}: single tail shot count {shots0:?}");
    assert_eq!(shots0[0]["frame_start"].as_i64(), Some(0), "{PROP}: tail shot starts at range start");
    assert_eq!(shots0[0]["frame_end"].as_i64(), Some(12), "{PROP}: tail shot ends at range end");
    assert_eq!(shots0[0]["name"].as_str(), Some("Only"), "{PROP}: tail shot name");
    assert_eq!(shots0[0]["camera"].as_str(), Some("Camera"), "{PROP}: sole tail shot camera");

    let _ = run_blood(&sb, session, tail_script, true, &[arg_i("mode", 1)], PROP);
    let inspect1 = rpc_ok(&sb, session, "scene.inspect", json!({}), PROP);
    let shots1 = inspect1["shots"].as_array().expect("shots1");
    assert_eq!(shots1.len(), 1, "{PROP}: early+tail shot partition {shots1:?}");
    assert_eq!(shots1[0]["frame_start"].as_i64(), Some(0), "{PROP}: early+tail start");
    assert_eq!(shots1[0]["frame_end"].as_i64(), Some(12), "{PROP}: early+tail end");
    assert_eq!(shots1[0]["marker_frame"].as_i64(), Some(5), "{PROP}: early+tail marker");
    assert_eq!(shots1[0]["camera"].as_str(), Some("Camera"), "{PROP}: early+tail camera");
    let proj1 = rpc_ok(
        &sb,
        session,
        "camera.project",
        json!({"objects": ["MarkerBox"], "frame_start": 0, "frame_end": 4, "per_frame": true}),
        PROP,
    );
    for row in proj1["per_frame"].as_array().expect("proj1 per_frame") {
        assert_eq!(
            row["camera"].as_str(),
            Some("Camera"),
            "{PROP}: before first marker uses earliest camera"
        );
    }
}

const ARMATURE_SCRIPT: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku, baku.BakuExt } fails { baku.BaError } {
    let seed = baku.arg_str("seed", "rig_seed.glb")
    let _ = s.import_glb(seed)?
    let rig = s.object("Rig")?
    s.armature_put(rig, [
        baku.BoneDef { name: "root", parent: baku.BONE_ROOT, head: [0.0, 0.0, 0.0], tail: [0.0, 0.0, 0.1], roll: 0.0 },
        baku.BoneDef { name: "c_spine0", parent: 0, head: [0.0, 0.0, 0.1], tail: [0.0, 0.0, 0.3], roll: 0.0 },
        baku.BoneDef { name: "c_spine1", parent: 1, head: [0.0, 0.0, 0.3], tail: [0.0, 0.0, 0.5], roll: 0.0 },
        baku.BoneDef { name: "c_head", parent: 2, head: [0.0, 0.0, 0.5], tail: [0.0, 0.0, 0.7], roll: 0.0 },
        baku.BoneDef { name: "l_clavicle", parent: 2, head: [0.05, 0.0, 0.45], tail: [0.2, 0.0, 0.45], roll: 0.0 },
        baku.BoneDef { name: "l_uparm", parent: 4, head: [0.2, 0.0, 0.45], tail: [0.45, 0.0, 0.45], roll: 0.0 },
        baku.BoneDef { name: "l_lowarm", parent: 5, head: [0.45, 0.0, 0.45], tail: [0.7, 0.0, 0.45], roll: 0.0 },
        baku.BoneDef { name: "l_wrist", parent: 6, head: [0.7, 0.0, 0.45], tail: [0.8, 0.0, 0.45], roll: 0.0 },
        baku.BoneDef { name: "r_clavicle", parent: 2, head: [-0.05, 0.0, 0.45], tail: [-0.2, 0.0, 0.45], roll: 0.0 },
        baku.BoneDef { name: "r_uparm", parent: 8, head: [-0.2, 0.0, 0.45], tail: [-0.45, 0.0, 0.45], roll: 0.0 },
        baku.BoneDef { name: "r_lowarm", parent: 9, head: [-0.45, 0.0, 0.45], tail: [-0.7, 0.0, 0.45], roll: 0.0 },
        baku.BoneDef { name: "r_wrist", parent: 10, head: [-0.7, 0.0, 0.45], tail: [-0.8, 0.0, 0.45], roll: 0.0 },
        baku.BoneDef { name: "l_upleg", parent: 0, head: [0.1, 0.0, 0.0], tail: [0.1, 0.0, -0.3], roll: 0.0 },
        baku.BoneDef { name: "l_lowleg", parent: 12, head: [0.1, 0.0, -0.3], tail: [0.1, 0.0, -0.6], roll: 0.0 },
        baku.BoneDef { name: "l_foot", parent: 13, head: [0.1, 0.0, -0.6], tail: [0.1, 0.15, -0.6], roll: 0.0 },
        baku.BoneDef { name: "r_upleg", parent: 0, head: [-0.1, 0.0, 0.0], tail: [-0.1, 0.0, -0.3], roll: 0.0 },
        baku.BoneDef { name: "r_lowleg", parent: 15, head: [-0.1, 0.0, -0.3], tail: [-0.1, 0.0, -0.6], roll: 0.0 },
        baku.BoneDef { name: "r_foot", parent: 16, head: [-0.1, 0.0, -0.6], tail: [-0.1, 0.15, -0.6], roll: 0.0 }
    ])?
}
"#;

#[test]
fn t08d_s04_apply_export_bmot_armature_timing_roundtrip() {
    const PROP: &str = "P-BB-08D-S04-5";
    let sb = Sandbox::new("t08-s04-apply").expect("sandbox");
    let session = "s";
    let _seed = write_rig_seed_glb(&sb, "rig_seed.glb");
    let _ = run_blood(&sb, session, ARMATURE_SCRIPT, true, &[], PROP);

    let src = sb.path("src.bmot");
    let src_s = src.to_string_lossy().into_owned();
    let bvh = build_bvh("Hips", "Spine", 4, 0.05, true);
    let imported = rpc_ok(
        &sb,
        session,
        "mocap.import_bvh",
        json!({"bvh_text": bvh, "out_path": src_s, "unit_scale": 1.0}),
        PROP,
    );
    assert_eq!(imported["ok"].as_bool(), Some(true), "{PROP}: source BVH {imported}");

    let app = rpc_ok(
        &sb,
        session,
        "mocap.apply_bmot",
        json!({
            "path": src_s,
            "actor": "Rig",
            "action_name": "BMOT_Rig_take",
            "clip": "take",
            "start_frame": 10,
            "fps": 40.0,
            "smooth": false,
            "pin_contacts": false,
            "preserve_animator_keys": true
        }),
        PROP,
    );
    assert_eq!(app["actor"].as_str(), Some("Rig"), "{PROP}: apply actor");
    assert_eq!(app["armature"].as_str(), Some("Rig"), "{PROP}: apply armature");
    assert_eq!(app["clip"].as_str(), Some("take"), "{PROP}: apply clip");
    assert_eq!(app["action_name"].as_str(), Some("BMOT_Rig_take"), "{PROP}: apply action name");
    assert_eq!(app["frame_start"].as_i64(), Some(10), "{PROP}: apply start");
    assert_eq!(app["frame_end"].as_i64(), Some(16), "{PROP}: apply end");
    assert_eq!(app["frame_count"].as_i64(), Some(7), "{PROP}: apply count");
    near(PROP, "apply fps", json_num(&app["fps"]), 40.0, 1e-4);
    assert!(
        app["curves_written"].as_u64().is_some_and(|v| v > 0),
        "{PROP}: curves_written must be positive: {app}"
    );
    assert_eq!(app["agent_frames"].as_i64(), Some(7), "{PROP}: apply agent frames");
    assert_eq!(app["preserved_animator_frames"].as_i64(), Some(0), "{PROP}: apply preserved");
    let root_scale = json_num(&app["root_scale"]);
    assert!(root_scale.is_finite() && root_scale > 0.0, "{PROP}: root_scale {root_scale}");
    assert!(json_num(&app["global_shift_z"]).is_finite(), "{PROP}: global_shift_z finite");

    let cqa = &app["contact_qa"];
    let contact_keys = [
        "floor_z",
        "stance_frames",
        "min_foot_z",
        "max_penetration_mm",
        "mean_stance_slip_mm",
        "max_stance_slip_mm",
        "pass",
    ];
    assert_eq!(
        cqa.as_object().map_or(0, serde_json::Map::len),
        contact_keys.len(),
        "{PROP}: contact_qa keys {cqa}"
    );
    for key in contact_keys {
        assert!(cqa.get(key).is_some(), "{PROP}: missing contact_qa.{key}: {cqa}");
        if key != "pass" {
            assert!(json_num(&cqa[key]).is_finite(), "{PROP}: contact_qa.{key} must be finite");
        }
    }
    assert!(cqa["pass"].is_boolean(), "{PROP}: contact_qa.pass bool");

    let aqa = &app["anatomy_qa"];
    let anatomy_keys = [
        "checked_frames",
        "backward_elbow_frames",
        "backward_knee_frames",
        "wrist_violation_frames",
        "min_elbow_flex_deg",
        "max_elbow_flex_deg",
        "min_knee_flex_deg",
        "max_knee_flex_deg",
        "max_wrist_flex_deg",
        "max_wrist_dev_deg",
        "max_forearm_twist_deg",
        "forearm_twist_bones_driven",
        "pass",
    ];
    assert_eq!(
        aqa.as_object().map_or(0, serde_json::Map::len),
        anatomy_keys.len(),
        "{PROP}: anatomy_qa keys {aqa}"
    );
    for key in anatomy_keys {
        assert!(aqa.get(key).is_some(), "{PROP}: missing anatomy_qa.{key}: {aqa}");
        if key != "pass" {
            assert!(json_num(&aqa[key]).is_finite(), "{PROP}: anatomy_qa.{key} must be finite");
        }
    }
    assert_eq!(aqa["checked_frames"].as_i64(), Some(7), "{PROP}: anatomy checked_frames");
    assert!(aqa["pass"].is_boolean(), "{PROP}: anatomy pass bool");

    let out = sb.path("out.bmot");
    let out_s = out.to_string_lossy().into_owned();
    let exp = rpc_ok(
        &sb,
        session,
        "mocap.export_bmot",
        json!({
            "path": out_s,
            "actor": "Rig",
            "frame_start": 10,
            "frame_end": 16,
            "fps": 40.0,
            "looping": true
        }),
        PROP,
    );
    assert_eq!(exp["ok"].as_bool(), Some(true), "{PROP}: export {exp}");
    assert_eq!(exp["actor"].as_str(), Some("Rig"), "{PROP}: export actor");
    assert_eq!(exp["armature"].as_str(), Some("Rig"), "{PROP}: export armature");
    assert_eq!(exp["version"].as_u64(), Some(1), "{PROP}: export version");
    assert_eq!(exp["rig_kind"].as_str(), Some("mhr"), "{PROP}: export rig_kind");
    assert_eq!(exp["frame_start"].as_i64(), Some(10), "{PROP}: export start");
    assert_eq!(exp["frame_end"].as_i64(), Some(16), "{PROP}: export end");
    assert_eq!(exp["frame_count"].as_i64(), Some(7), "{PROP}: export count");
    assert_eq!(exp["joint_count"].as_u64(), Some(18), "{PROP}: export joint_count");
    assert_eq!(exp["agent_frames"].as_i64(), Some(7), "{PROP}: export agent_frames");
    assert_eq!(exp["animator_frames"].as_i64(), Some(0), "{PROP}: export animator_frames");
    assert!(exp["action_name"].as_str().is_some(), "{PROP}: export action_name present");
    let bytes = fs::read(&out).expect("read exported bmot");
    assert_eq!(exp["bytes"].as_u64(), Some(bytes.len() as u64), "{PROP}: export bytes");
    let hex = blake3::hash(&bytes).to_hex().to_string();
    assert_eq!(exp["blake3"].as_str(), Some(hex.as_str()), "{PROP}: export blake3");
    let layout = parse_bmot_layout(&bytes);
    assert_eq!(layout.flags, 7, "{PROP}: export flags CONTACTS|AUTHOR|LOOPING");
    assert_eq!(layout.fps.to_bits(), 40.0f32.to_bits(), "{PROP}: export fps bits");
    assert_eq!(layout.frames, 7, "{PROP}: export header frames");
    assert_eq!(layout.joints, 18, "{PROP}: export header joints");
    assert_eq!(layout.shapes, 0, "{PROP}: export header shapes");
    assert_eq!(layout.rig_kind, 1, "{PROP}: export header rig_kind mhr");
    let root_len = 7 * 3;
    for (idx, chunk) in bytes[layout.root_off..layout.root_off + root_len * 4]
        .as_chunks::<4>().0.iter()
        .enumerate()
    {
        assert!(f32_at(chunk, 0).is_finite(), "{PROP}: export root_pos[{idx}] not finite");
    }
    assert_unit_quats(&bytes, layout.rot_off, 7 * 18, PROP);
    let author_off = layout.author_off.expect("export key_author present");
    assert_eq!(&bytes[author_off..author_off + 7], &[1u8; 7], "{PROP}: all frames agent-authored");

    let info = rpc_ok(&sb, session, "mocap.info", json!({"path": out_s}), PROP);
    assert_eq!(info["ok"].as_bool(), Some(true), "{PROP}: info ok");
    assert_eq!(info["version"].as_u64(), Some(1), "{PROP}: info version");
    assert_eq!(info["rig_kind"].as_str(), Some("mhr"), "{PROP}: info rig_kind");
    assert_eq!(info["frame_count"].as_u64(), Some(7), "{PROP}: info frames");
    assert_eq!(info["joint_count"].as_u64(), Some(18), "{PROP}: info joints");
    assert_eq!(info["has_contacts"].as_bool(), Some(true), "{PROP}: info contacts");
    assert_eq!(info["has_author"].as_bool(), Some(true), "{PROP}: info author");
    assert_eq!(info["looping"].as_bool(), Some(true), "{PROP}: info looping");
    assert_eq!(info["bytes"].as_u64(), Some(bytes.len() as u64), "{PROP}: info bytes");
    assert_eq!(info["blake3"].as_str(), Some(hex.as_str()), "{PROP}: info blake3");
    assert_eq!(info["agent_frames"].as_u64(), Some(7), "{PROP}: info agent_frames");
    assert_eq!(info["animator_frames"].as_u64(), Some(0), "{PROP}: info animator_frames");
    near(PROP, "export duration", json_num(&info["duration_s"]), 0.15, 1e-6);

    let _ = rpc_ok(
        &sb,
        session,
        "anim.track.add",
        json!({"actor": "Rig", "clip": "take", "length": 20, "fps": 40.0, "loop": false}),
        PROP,
    );
    let _ = rpc_ok(
        &sb,
        session,
        "anim.keys.set",
        json!({
            "actor": "Rig",
            "clip": "take",
            "frame": 12,
            "author": "animator",
            "ease_in": "linear",
            "ease_out": "linear"
        }),
        PROP,
    );
    let apply_pres = rpc_ok(
        &sb,
        session,
        "mocap.apply_bmot",
        json!({
            "path": src_s,
            "actor": "Rig",
            "action_name": "BMOT_Rig_take",
            "clip": "take",
            "start_frame": 10,
            "fps": 40.0,
            "smooth": false,
            "pin_contacts": false,
            "preserve_animator_keys": true
        }),
        PROP,
    );
    let preserved = apply_pres["preserved_animator_frames"].as_u64().unwrap_or(0);
    let agent = apply_pres["agent_frames"].as_u64().unwrap_or(0);
    assert!(preserved >= 1, "{PROP}: preserve=true must retain animator key: {apply_pres}");
    assert_eq!(preserved + agent, 7, "{PROP}: preserve provenance partition");

    let out_prov = sb.path("out_prov.bmot");
    let out_prov_s = out_prov.to_string_lossy().into_owned();
    let exp_prov = rpc_ok(
        &sb,
        session,
        "mocap.export_bmot",
        json!({
            "path": out_prov_s,
            "actor": "Rig",
            "clip": "take",
            "frame_start": 10,
            "frame_end": 16,
            "fps": 40.0,
            "looping": true
        }),
        PROP,
    );
    assert_eq!(exp_prov["ok"].as_bool(), Some(true), "{PROP}: export preserved {exp_prov}");
    let prov_bytes = fs::read(&out_prov).expect("read out_prov.bmot");
    let prov_layout = parse_bmot_layout(&prov_bytes);
    let prov_author = prov_layout.author_off.expect("prov key_author present");
    assert_eq!(prov_bytes[prov_author + 2], 0, "{PROP}: frame 12 preserved as animator");
    let prov_info = rpc_ok(&sb, session, "mocap.info", json!({"path": out_prov_s}), PROP);
    let prov_animator = prov_info["animator_frames"].as_u64().unwrap_or(0);
    let prov_agent = prov_info["agent_frames"].as_u64().unwrap_or(0);
    assert!(prov_animator >= 1, "{PROP}: info animator frames after preserve");
    assert_eq!(prov_animator + prov_agent, 7, "{PROP}: info provenance partition");

    let apply_nopres = rpc_ok(
        &sb,
        session,
        "mocap.apply_bmot",
        json!({
            "path": src_s,
            "actor": "Rig",
            "action_name": "BMOT_Rig_take",
            "clip": "take",
            "start_frame": 10,
            "fps": 40.0,
            "smooth": false,
            "pin_contacts": false,
            "preserve_animator_keys": false
        }),
        PROP,
    );
    assert_eq!(
        apply_nopres["preserved_animator_frames"].as_i64(),
        Some(0),
        "{PROP}: preserve=false must not retain animator keys"
    );
    assert_eq!(apply_nopres["agent_frames"].as_i64(), Some(7), "{PROP}: preserve=false agent frames");
    let out_nopres = sb.path("out_nopres.bmot");
    let out_nopres_s = out_nopres.to_string_lossy().into_owned();
    let exp_nopres = rpc_ok(
        &sb,
        session,
        "mocap.export_bmot",
        json!({
            "path": out_nopres_s,
            "actor": "Rig",
            "clip": "take",
            "frame_start": 10,
            "frame_end": 16,
            "fps": 40.0
        }),
        PROP,
    );
    assert_eq!(exp_nopres["ok"].as_bool(), Some(true), "{PROP}: export nopres");
    let nopres_bytes = fs::read(&out_nopres).expect("read out_nopres.bmot");
    let nopres_layout = parse_bmot_layout(&nopres_bytes);
    let nopres_author = nopres_layout.author_off.expect("nopres key_author present");
    assert_eq!(
        &nopres_bytes[nopres_author..nopres_author + 7],
        &[1u8; 7],
        "{PROP}: preserve=false exports all agent frames"
    );
    let nopres_info = rpc_ok(&sb, session, "mocap.info", json!({"path": out_nopres_s}), PROP);
    assert_eq!(nopres_info["animator_frames"].as_u64(), Some(0), "{PROP}: nopres info animator_frames");

    let out_ext = sb.path("out_ext.bmot");
    let out_ext_s = out_ext.to_string_lossy().into_owned();
    let exp_ext = rpc_ok(
        &sb,
        session,
        "mocap.export_bmot",
        json!({"path": out_ext_s, "actor": "Rig", "clip": "take", "fps": 40.0}),
        PROP,
    );
    assert_eq!(exp_ext["ok"].as_bool(), Some(true), "{PROP}: export default range {exp_ext}");
    assert_eq!(exp_ext["frame_start"].as_i64(), Some(10), "{PROP}: default range start");
    assert_eq!(exp_ext["frame_end"].as_i64(), Some(16), "{PROP}: default range end");
    assert_eq!(exp_ext["frame_count"].as_i64(), Some(7), "{PROP}: default range count");

    let _ = rpc_err_code(
        &sb,
        session,
        "mocap.export_bmot",
        json!({
            "path": sb.path("bad_range.bmot").to_string_lossy(),
            "actor": "Rig",
            "frame_start": 16,
            "frame_end": 10
        }),
        "VALIDATION_ERROR",
        PROP,
    );
    let _ = rpc_err_code(
        &sb,
        session,
        "mocap.apply_bmot",
        json!({"path": sb.path("missing.bmot").to_string_lossy()}),
        "NOT_FOUND",
        PROP,
    );
    reset_scene(&sb, session, PROP);
    let _ = rpc_err_code(
        &sb,
        session,
        "mocap.export_bmot",
        json!({"path": sb.path("no_rig.bmot").to_string_lossy(), "actor": "Rig"}),
        "INVALID_STATE",
        PROP,
    );
}

#[test]
fn t08d_s04_sequence_negative_large_frames_and_scene_defaults() {
    const PROP: &str = "P-BB-08D-S04-6";
    let Some(_w) = require_cycles(PROP) else {
        return;
    };
    let sb = Sandbox::new("t08-s04-seq").expect("sandbox");
    let session = "s";
    let scene_script = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    s.frame_range(2i32, 4i32)?
    s.fps_ex(25u32, 1.0)?
    let _ = s.box("Cube", 4.0, 4.0, 4.0)?
    let _ = s.light(baku.point(1500.0, 0.5).at(3.0, -3.0, 4.0))?
    let _ = s.shot(baku.Shot { frame: 2u32, name: "Cam", camera: baku.camera(35.0).at(0.0, -4.0, 1.5).look_at(0.0, 0.0, 0.0) })?
}
"#;
    let _ = run_blood(&sb, session, scene_script, true, &[], PROP);
    let pre = rpc_ok(&sb, session, "scene.inspect", json!({}), PROP);
    assert_eq!(pre["frame_start"].as_i64(), Some(2), "{PROP}: scene start");
    assert_eq!(pre["frame_end"].as_i64(), Some(4), "{PROP}: scene end");
    assert_eq!(pre["fps"].as_i64(), Some(25), "{PROP}: scene fps");
    assert!(pre.get("fps_base").is_none(), "{PROP}: scene fps_base absent");

    let make_params = |out_dir: &str| {
        json!({
            "out_dir": out_dir,
            "width": 16,
            "height": 16,
            "samples": 1,
            "engine": "CYCLES",
            "device": "CPU",
            "file_format": "PNG",
            "denoise": false,
            "detail": true
        })
    };
    let check_png = |path: &Path, what: &str| {
        let img = read_image(path).unwrap_or_else(|e| panic!("{PROP}: read {what} {}: {e:#}", path.display()));
        assert_eq!((img.width, img.height), (16, 16), "{PROP}: {what} dimensions");
        assert!(img.mean_luma > 0.05, "{PROP}: {what} is blank: mean_luma={}", img.mean_luma);
    };

    let dir_a = sb.path("seq_a");
    let dir_a_s = dir_a.to_string_lossy().into_owned();
    let res_a = rpc_ok(&sb, session, "render.sequence", make_params(&dir_a_s), PROP);
    assert_eq!(res_a["frames_rendered"].as_u64(), Some(3), "{PROP}: A frames_rendered");
    assert_eq!(res_a["frame_count"].as_u64(), Some(3), "{PROP}: A frame_count");
    assert_eq!(res_a["resolution"], json!([16, 16, 100]), "{PROP}: A resolution");
    let rows_a = res_a["frames"].as_array().expect("A frames");
    let frames_a: Vec<i64> = rows_a.iter().filter_map(|r| r["frame"].as_i64()).collect();
    assert_eq!(frames_a, vec![2, 3, 4], "{PROP}: A frame rows");
    for row in rows_a {
        let frame = row["frame"].as_i64().expect("A row frame");
        let expected_name = format!("frame_{frame:04}.png");
        let path = row["path"].as_str().expect("A row path").to_owned();
        assert_eq!(
            Path::new(&path).file_name().and_then(|n| n.to_str()),
            Some(expected_name.as_str()),
            "{PROP}: A row path {path}"
        );
        check_png(Path::new(&path), &format!("A frame {frame}"));
    }
    assert_eq!(
        dir_names(&dir_a),
        vec![
            "frame_0002.png".to_owned(),
            "frame_0003.png".to_owned(),
            "frame_0004.png".to_owned()
        ],
        "{PROP}: A files on disk"
    );

    let dir_b = sb.path("seq_b");
    let dir_b_s = dir_b.to_string_lossy().into_owned();
    let mut params_b = make_params(&dir_b_s);
    params_b["frames"] = json!([12345, 0, -2, 0, -2]);
    let res_b = rpc_ok(&sb, session, "render.sequence", params_b, PROP);
    assert_eq!(res_b["frames_rendered"].as_u64(), Some(3), "{PROP}: B frames_rendered");
    assert_eq!(res_b["frame_count"].as_u64(), Some(3), "{PROP}: B frame_count");
    let rows_b = res_b["frames"].as_array().expect("B frames");
    let frames_b: Vec<i64> = rows_b.iter().filter_map(|r| r["frame"].as_i64()).collect();
    assert_eq!(frames_b, vec![-2, 0, 12345], "{PROP}: B sorted dedup frames");
    let expected_b_names = [
        "frame_-002.png",
        "frame_0000.png",
        "frame_12345.png",
    ];
    for (row, expected_name) in rows_b.iter().zip(expected_b_names) {
        let frame = row["frame"].as_i64().expect("B row frame");
        let path = row["path"].as_str().expect("B row path").to_owned();
        assert_eq!(
            Path::new(&path).file_name().and_then(|n| n.to_str()),
            Some(expected_name),
            "{PROP}: B row path {path}"
        );
        check_png(Path::new(&path), &format!("B frame {frame}"));
    }
    assert_eq!(
        dir_names(&dir_b),
        expected_b_names.iter().map(|s| (*s).to_owned()).collect::<Vec<_>>(),
        "{PROP}: B files on disk"
    );

    type BadSpec = (&'static str, Box<dyn Fn(&str) -> Value>);
    let bad_specs: Vec<BadSpec> = vec![
        (
            "huge",
            Box::new(move |out| {
                let mut p = make_params(out);
                p["frames"] = json!([1_048_575]);
                p
            }),
        ),
        (
            "empty",
            Box::new(move |out| {
                let mut p = make_params(out);
                p["frames"] = json!([]);
                p
            }),
        ),
        (
            "frames_plus_start",
            Box::new(move |out| {
                let mut p = make_params(out);
                p["frames"] = json!([2]);
                p["frame_start"] = json!(2);
                p
            }),
        ),
        (
            "end_before_start",
            Box::new(move |out| {
                let mut p = make_params(out);
                p["frame_start"] = json!(5);
                p["frame_end"] = json!(2);
                p
            }),
        ),
        (
            "step_zero",
            Box::new(move |out| {
                let mut p = make_params(out);
                p["frame_start"] = json!(2);
                p["frame_end"] = json!(4);
                p["frame_step"] = json!(0);
                p
            }),
        ),
    ];
    for (idx, (name, build)) in bad_specs.iter().enumerate() {
        let dir = sb.path(format!("seq_bad_{idx}"));
        let dir_s = dir.to_string_lossy().into_owned();
        let params = build(&dir_s);
        let _ = rpc_err_code(&sb, session, "render.sequence", params, "VALIDATION_ERROR", PROP);
        assert!(!dir.exists(), "{PROP}: invalid sequence {name} created out_dir");
    }

    let dir_r = sb.path("seq_range");
    let dir_r_s = dir_r.to_string_lossy().into_owned();
    let mut params_r = make_params(&dir_r_s);
    params_r["frame_start"] = json!(2);
    params_r["frame_end"] = json!(4);
    params_r["frame_step"] = json!(2);
    let res_r = rpc_ok(&sb, session, "render.sequence", params_r, PROP);
    let rows_r = res_r["frames"].as_array().expect("range frames");
    let frames_r: Vec<i64> = rows_r.iter().filter_map(|r| r["frame"].as_i64()).collect();
    assert_eq!(frames_r, vec![2, 4], "{PROP}: range step frames");

    let dir_s = sb.path("seq_sparse");
    let dir_s_s = dir_s.to_string_lossy().into_owned();
    let mut params_s = make_params(&dir_s_s);
    params_s["frames"] = json!([4, 2]);
    let res_s = rpc_ok(&sb, session, "render.sequence", params_s, PROP);
    let rows_s = res_s["frames"].as_array().expect("sparse frames");
    let frames_s: Vec<i64> = rows_s.iter().filter_map(|r| r["frame"].as_i64()).collect();
    assert_eq!(frames_s, vec![2, 4], "{PROP}: sparse frames");

    for frame in [2i64, 4] {
        let name = format!("frame_{frame:04}.png");
        let img_r = read_image(&dir_r.join(&name)).expect("read range png");
        let img_s = read_image(&dir_s.join(&name)).expect("read sparse png");
        let d = image_diff(&img_r, &img_s).expect("diff range vs sparse");
        assert!(
            d.mae <= 1.5,
            "{PROP}: range vs sparse frame {frame} mae {} changed_frac {}",
            d.mae, d.changed_frac
        );
    }

    let post = rpc_ok(&sb, session, "scene.inspect", json!({}), PROP);
    for key in ["frame_current", "frame_start", "frame_end", "fps", "fps_base", "camera"] {
        assert_eq!(
            post.get(key),
            pre.get(key),
            "{PROP}: render.sequence mutated scene.{key}: pre={pre} post={post}"
        );
    }
}
