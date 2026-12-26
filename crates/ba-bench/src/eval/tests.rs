//! Offline unit tests for `ba-bench eval` (CLI, oracles, TOML scorecard,
//! compare diff, BKU1 framing, and deterministic fixture generation).
//! Never invokes `ba` or `ba-daemon`.

use super::bku1;
use super::oracle;
use super::scorecard::{
    DaemonLeakSummary, OracleCheck, Scorecard, TaskDeltaKind, TaskResult, VisualRubricItem,
    compare_scorecards,
};
use super::tasks;
use super::{EvalMode, parse};
use exr::prelude::*;
use image::{Rgb, RgbImage};
use std::fs;
use tempfile::tempdir;

fn argv(xs: &[&str]) -> Vec<String> {
    xs.iter().map(|s| (*s).to_string()).collect()
}

#[test]
fn cli_parses_modes_list_and_compare() {
    assert!(parse(&argv(&["--list"])).unwrap().list);
    let smoke = parse(&argv(&["--all", "--mode", "oracle-smoke", "--device", "gpu"])).unwrap();
    assert!(smoke.all);
    assert_eq!(smoke.mode, Some(EvalMode::OracleSmoke));
    assert_eq!(smoke.device, "GPU");

    let agent = parse(&argv(&[
        "--task",
        "lookdev-matgraph",
        "--mode=agent",
        "--agent-cmd=echo hi",
    ]))
    .unwrap();
    assert_eq!(agent.tasks, vec!["lookdev-matgraph"]);
    assert_eq!(agent.mode, Some(EvalMode::Agent));
    assert_eq!(agent.agent_cmd.as_deref(), Some("echo hi"));

    let cmp = parse(&argv(&["--compare", "a.toml", "b.toml"])).unwrap();
    assert!(cmp.compare.is_some());

    assert!(parse(&argv(&["--all", "--mode", "agent"])).is_err());
    assert!(parse(&argv(&["--task", "no-such-task", "--mode", "oracle-smoke"])).is_err());
    assert!(
        parse(&argv(&[
            "--all",
            "--task",
            "lookdev-matgraph",
            "--mode",
            "oracle-smoke"
        ]))
        .is_err()
    );
    assert!(parse(&argv(&["--all"])).is_err());
    assert!(parse(&argv(&["--compare", "only-one.toml"])).is_err());
}

#[test]
fn all_six_tasks_have_clean_prompts_and_rubrics() {
    assert_eq!(tasks::ALL_TASKS.len(), 6);
    let dir = tempdir().unwrap();
    for spec in tasks::ALL_TASKS {
        let p = tasks::prompt(spec.id, "CPU");
        assert!(p.contains("SKILL.md"), "{}: missing SKILL.md ref", spec.id);
        assert!(p.contains("ba guide"), "{}: missing ba guide ref", spec.id);
        assert!(p.contains(spec.id), "{}: missing task id", spec.id);
        let (arts, rubric) = tasks::artifacts_and_rubric(spec.id, dir.path());
        assert!(!arts.is_empty(), "{}: empty artifacts", spec.id);
        assert!(!rubric.is_empty(), "{}: empty rubric", spec.id);
    }
}

#[test]
fn deterministic_blend_fixture_opens_cleanly() {
    let a = tasks::deterministic_factory_blend().unwrap();
    let b = tasks::deterministic_factory_blend().unwrap();
    assert_eq!(a, b, "fixture bytes must be deterministic");
    assert!(a.starts_with(b"BLENDER"));

    let dir = tempdir().unwrap();
    let path = dir.path().join("fixture.blend");
    fs::write(&path, &a).unwrap();
    let chk = oracle::check_blend_opens("open", &path, &[], &["PoisonObj"]);
    assert!(chk.passed, "{}", chk.detail);
}

#[test]
fn png_oracle_distinguishes_blank_grey_and_colorful() {
    let dir = tempdir().unwrap();
    let blank = dir.path().join("blank.png");
    let grey = dir.path().join("grey.png");
    let color = dir.path().join("color.png");

    RgbImage::from_pixel(16, 16, Rgb([0, 0, 0]))
        .save(&blank)
        .unwrap();
    let mut g_img = RgbImage::new(16, 16);
    let mut c_img = RgbImage::new(16, 16);
    for y in 0..16 {
        for x in 0..16 {
            let v = if x < 8 { 40 } else { 220 };
            g_img.put_pixel(x, y, Rgb([v, v, v]));
            let px = if x < 8 {
                Rgb([230, 50, 30])
            } else {
                Rgb([20, 120, 240])
            };
            c_img.put_pixel(x, y, px);
        }
    }
    g_img.save(&grey).unwrap();
    c_img.save(&color).unwrap();

    assert!(!oracle::check_png_non_blank("b", &blank, 8, 0.03, 0.03).passed);
    let gs = oracle::inspect_png(&grey).unwrap();
    assert!(gs.luma_stddev > 0.2);
    assert!(gs.color_stddev < 1e-6);

    let cs = oracle::inspect_png(&color).unwrap();
    assert!(cs.color_stddev > 0.2);
    assert!(oracle::check_png_non_blank("c", &color, 8, 0.03, 0.03).passed);
    assert!(oracle::png_mae(&grey, &color).unwrap() > 0.1);
    assert_eq!(oracle::png_mae(&color, &color).unwrap(), 0.0);
}

#[test]
fn glb_and_mp4_binary_oracles_validate_headers() {
    let dir = tempdir().unwrap();

    let mut glb = Vec::new();
    let payload = vec![b' '; 64];
    let total = 12 + 8 + payload.len() as u32;
    glb.extend_from_slice(b"glTF");
    glb.extend_from_slice(&2u32.to_le_bytes());
    glb.extend_from_slice(&total.to_le_bytes());
    glb.extend_from_slice(&(payload.len() as u32).to_le_bytes());
    glb.extend_from_slice(b"JSON");
    glb.extend_from_slice(&payload);
    let glb_p = dir.path().join("ok.glb");
    fs::write(&glb_p, &glb).unwrap();
    assert!(oracle::check_glb_v2("glb", &glb_p).passed);

    glb[4] = 1;
    let bad_glb = dir.path().join("bad.glb");
    fs::write(&bad_glb, &glb).unwrap();
    assert!(!oracle::check_glb_v2("glb", &bad_glb).passed);

    let mut mp4 = Vec::new();
    let push_box = |buf: &mut Vec<u8>, kind: &[u8; 4], body: &[u8]| {
        buf.extend_from_slice(&((8 + body.len()) as u32).to_be_bytes());
        buf.extend_from_slice(kind);
        buf.extend_from_slice(body);
    };
    push_box(&mut mp4, b"ftyp", b"isom\0\0\x02\0isom");
    push_box(&mut mp4, b"moov", &[1, 2, 3, 4]);
    push_box(&mut mp4, b"mdat", &[9; 32]);
    let mp4_p = dir.path().join("ok.mp4");
    fs::write(&mp4_p, &mp4).unwrap();
    let chk = oracle::check_mp4_ftyp("mp4", &mp4_p);
    assert!(chk.passed, "{}", chk.detail);

    let mut bad_mp4 = Vec::new();
    push_box(&mut bad_mp4, b"moov", &[1, 2, 3, 4]);
    push_box(&mut bad_mp4, b"mdat", &[9; 16]);
    let bad_mp4_p = dir.path().join("bad.mp4");
    fs::write(&bad_mp4_p, &bad_mp4).unwrap();
    assert!(!oracle::check_mp4_ftyp("mp4", &bad_mp4_p).passed);
}

#[test]
fn exr_oracle_checks_zip16_scanline_hdr_and_diff() {
    let dir = tempdir().unwrap();
    let write_exr = |name: &str, r_val: f32| {
        let p = dir.path().join(name);
        let w = 8usize;
        let h = 8usize;
        let n = w * h;
        let channels = AnyChannels::sort(SmallVec::from_vec(vec![
            AnyChannel::new("beauty.R", FlatSamples::F32(vec![r_val; n])),
            AnyChannel::new("beauty.G", FlatSamples::F32(vec![0.5; n])),
            AnyChannel::new("beauty.B", FlatSamples::F32(vec![0.25; n])),
            AnyChannel::new("beauty.A", FlatSamples::F32(vec![1.0; n])),
        ]));
        let layer = Layer::new(
            (w, h),
            LayerAttributes::named("beauty"),
            Encoding::SMALL_LOSSLESS,
            channels,
        );
        Image::from_layer(layer).write().to_file(&p).unwrap();
        p
    };
    let p0 = write_exr("f0.exr", 3.5);
    let p1 = write_exr("f1.exr", 1.5);
    let f0 = oracle::inspect_exr(&p0).unwrap();
    let f1 = oracle::inspect_exr(&p1).unwrap();
    assert!(f0.is_single_part && f0.is_zip16 && f0.is_scanline);
    assert!(f0.all_finite && f0.alpha_in_unit);
    assert!((f0.max_rgb - 3.5).abs() < 1e-5);
    assert!(oracle::exr_rgb_mae(&f0, &f1).unwrap() > 0.5);
}

#[test]
fn worker_pid_and_transcript_metrics_parse() {
    let log = r#"
$ ba run shot.blood --session hdr
{"ok":false,"error":{"code":"BLOOD_COMPILE_ERROR"}}
$ ba run shot.blood --session hdr
{"ok":true,"schema":"baku.run/1","blood":{"worker_pid":4242}}
$ ba run shot_step.blood --session hdr
{"ok":true,"schema":"baku.run/1","blood":{"worker_pid":4242}}
"#;
    let pids = oracle::extract_worker_pids(log);
    assert_eq!(pids, vec![4242, 4242]);
    assert!(oracle::check_worker_pid_reuse("pid", &pids).passed);
    assert!(!oracle::check_worker_pid_reuse("pid", &[4242, 9999]).passed);
    assert!(!oracle::check_worker_pid_reuse("pid", &[4242]).passed);

    let m = oracle::parse_transcript_metrics(log);
    assert_eq!(m.compile_errors, 1);
    assert!(m.retries >= 1);
    assert!(m.ba_runs >= 3);
}

#[test]
fn bku1_request_validation_rejects_json_and_wrong_opcode() {
    let call = bku1::session_info_call("s0", true);
    let wire = call.request(7, Some("tok"), None).unwrap();
    assert!(bku1::validate_request_bytes(&wire, bku1::OP_SESSION_INFO_REQ).is_ok());
    assert!(bku1::validate_request_bytes(&wire, bku1::OP_PROGRAM_RUN_REQ).is_err());
    assert!(
        bku1::validate_request_bytes(b"{\"cmd\":\"session.info\"}", bku1::OP_SESSION_INFO_REQ)
            .is_err()
    );
    assert!(
        bku1::decode_response_bytes(b"{\"ok\":true}     ", bku1::OP_SESSION_INFO_RESP).is_err()
    );
}

#[test]
fn scorecard_toml_roundtrip_markdown_and_compare() {
    let mk_task = |id: &str, passed: bool, wall_ms: u64, ce: u32, o2: bool| TaskResult {
        id: id.to_string(),
        title: format!("Title {id}"),
        passed,
        exit_code: Some(if passed { 0 } else { 1 }),
        timed_out: false,
        wall_ms,
        compile_errors: ce,
        retries: ce,
        ba_runs: 1 + ce,
        workspace: format!("/tmp/{id}/work"),
        transcript: format!("/tmp/{id}/transcript.log"),
        daemon_leak: DaemonLeakSummary {
            clean: true,
            leaked_pids: vec![],
            leaked_sockets: vec![],
        },
        artifacts: vec![format!("/tmp/{id}/work/render.png")],
        oracles: vec![
            OracleCheck::pass("o1", "ok"),
            if o2 {
                OracleCheck::pass("o2", "ok")
            } else {
                OracleCheck::fail("o2", "nope")
            },
        ],
        visual_rubric: vec![VisualRubricItem {
            criterion: "Looks good".into(),
            artifact: format!("/tmp/{id}/work/render.png"),
        }],
    };

    let base = Scorecard::new(
        "base".into(),
        "oracle-smoke".into(),
        "CPU".into(),
        "/usr/bin/ba".into(),
        "ba 0.0.0-dev-109".into(),
        None,
        vec![
            mk_task("lookdev-matgraph", true, 2000, 0, true),
            mk_task("physics-sim-render", false, 4000, 2, false),
        ],
    );
    let toml_s = base.to_toml().unwrap();
    assert!(!toml_s.trim_start().starts_with('{'));
    let parsed = Scorecard::from_toml(&toml_s).unwrap();
    assert_eq!(parsed, base);

    let md = base.to_markdown();
    assert!(md.contains("1/2 PASS"));
    assert!(md.contains("- [ ] Looks good"));

    let cand = Scorecard::new(
        "cand".into(),
        "oracle-smoke".into(),
        "CPU".into(),
        "/usr/bin/ba".into(),
        "ba 0.0.0-dev-110".into(),
        None,
        vec![
            mk_task("lookdev-matgraph", false, 1500, 1, false),
            mk_task("physics-sim-render", true, 3000, 0, true),
        ],
    );
    let cmp = compare_scorecards(&base, &cand);
    assert_eq!(cmp.regressions, 1);
    assert_eq!(cmp.fixes, 1);
    assert_eq!(cmp.tasks[0].kind, TaskDeltaKind::Regressed);
    assert_eq!(cmp.tasks[0].lost_oracles, vec!["o2"]);
    assert_eq!(cmp.tasks[1].kind, TaskDeltaKind::Fixed);
    assert_eq!(cmp.tasks[1].gained_oracles, vec!["o2"]);
    let cmp_md = cmp.to_markdown();
    assert!(cmp_md.contains("REGRESSED"));
    assert!(cmp_md.contains("FIXED"));
}
