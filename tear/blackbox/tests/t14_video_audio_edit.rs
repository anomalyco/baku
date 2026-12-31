#![cfg(unix)]

//! T14 black-box Tear suite: `ba edit` conform, contact sheets, project timeline
//! editing (revision/history/undo/redo/snapshots), multi-stem audio mixing and
//! metering, EXR frame ingest, corruption rejection, and GPU compositor parity.
//!
//! Every test drives only the external `ba` CLI and verifies outputs with the
//! independent oracles in `ba_tear_bb::oracles`.

use ba_tear_bb::oracles::{
    file_sha256, read_exr, read_image, read_mp4, read_wav, write_sine_wav, write_solid_png,
};
use ba_tear_bb::{Sandbox, bb_property, require_edit_lib, require_gpu, run_command};
use serde_json::{Value, json};
use std::fs;
use std::path::Path;
use std::sync::Barrier;
use std::time::Duration;
use tear_pbt::prelude::*;

const AUDIO_TIMEOUT: Duration = Duration::from_secs(90);

fn ok(sb: &Sandbox, args: &[&str], prop: &str) -> Value {
    let out = sb
        .ba(args)
        .unwrap_or_else(|e| panic!("{prop}: spawn failed: {e:#}"));
    out.assert_ok(prop);
    out.assert_no_legacy_error_codes(prop);
    out.result()
        .unwrap_or_else(|e| panic!("{prop}: stdout JSON: {e:#}"))
}

fn ok_owned(sb: &Sandbox, args: &[String], prop: &str) -> Value {
    let refs: Vec<&str> = args.iter().map(String::as_str).collect();
    ok(sb, &refs, prop)
}

fn fail(sb: &Sandbox, args: &[&str], prop: &str, exit: i32, code: &str) -> Value {
    let out = sb
        .ba(args)
        .unwrap_or_else(|e| panic!("{prop}: spawn failed: {e:#}"));
    out.assert_no_panic(prop);
    out.assert_no_legacy_error_codes(prop);
    assert_eq!(
        out.code,
        Some(exit),
        "{prop}: expected exit {exit}\n{}",
        out.summary()
    );
    assert!(
        out.stdout.trim().is_empty(),
        "{prop}: errors must not print stdout\n{}",
        out.summary()
    );
    let err = out
        .err_json()
        .unwrap_or_else(|e| panic!("{prop}: error envelope: {e:#}"));
    assert_eq!(err["ok"], json!(false), "{prop}: error ok flag");
    assert_eq!(
        err["error"]["code"].as_str(),
        Some(code),
        "{prop}: error code\n{}",
        out.summary()
    );
    assert!(
        err["error"]["message"]
            .as_str()
            .is_some_and(|m| !m.is_empty()),
        "{prop}: error message must be non-empty"
    );
    assert!(
        err["error"]["fix_hint"]
            .as_str()
            .is_some_and(|h| !h.is_empty()),
        "{prop}: error fix_hint must be non-empty"
    );
    err
}

fn fail_owned(sb: &Sandbox, args: &[String], prop: &str, exit: i32, code: &str) -> Value {
    let refs: Vec<&str> = args.iter().map(String::as_str).collect();
    fail(sb, &refs, prop, exit, code)
}

fn timeline_24() -> Value {
    json!({
        "schema": "baku.edit/1",
        "rate": [24, 1],
        "canvas": [16, 12],
        "shots": {
            "s": {
                "pick": "a",
                "takes": {
                    "a": {"available": [0, 24], "source": {"kind": "solid", "rgb": [20, 40, 60]}},
                    "b": {"available": [0, 24], "source": {"kind": "solid", "rgb": [200, 180, 140]}}
                }
            }
        },
        "clips": [{"id": "c1", "shot": "s", "at": [0, 24]}]
    })
}

fn init_project(sb: &Sandbox, rel: &str, timeline: &Value, prop: &str) -> Value {
    let text = timeline.to_string();
    ok(
        sb,
        &[
            "edit",
            "init",
            "--project",
            rel,
            "--timeline",
            text.as_str(),
        ],
        prop,
    )
}

fn write_test_png(path: &Path, width: u32, height: u32, rgba: [u8; 4]) {
    write_solid_png(path, width, height, rgba)
        .unwrap_or_else(|e| panic!("write PNG {}: {e:#}", path.display()));
}

fn write_test_wav(path: &Path, freq: f64, amp: f64) {
    write_sine_wav(path, freq, 48_000, 1, 1.0, amp)
        .unwrap_or_else(|e| panic!("write WAV {}: {e:#}", path.display()));
}

fn read_wav_pcm24_stereo(path: &Path) -> (u32, Vec<f64>) {
    let mut reader =
        hound::WavReader::open(path).unwrap_or_else(|e| panic!("open WAV {}: {e}", path.display()));
    let spec = reader.spec();
    assert_eq!(spec.channels, 2, "P-BB-14-4: stereo WAV");
    assert_eq!(spec.bits_per_sample, 24, "P-BB-14-4: PCM24 WAV");
    let samples: Vec<f64> = reader
        .samples::<i32>()
        .map(|s| f64::from(s.unwrap_or_else(|e| panic!("WAV sample: {e}"))) / 8_388_608.0)
        .collect();
    (spec.sample_rate, samples)
}

fn window_peak_rms(pcm: &[f64], from: usize, to: usize) -> (f64, f64) {
    let pairs = pcm.as_chunks::<2>().0;
    let mut peak = 0.0f64;
    let mut sq = 0.0f64;
    let mut count = 0usize;
    for pair in pairs.iter().skip(from).take(to.saturating_sub(from)) {
        for &v in pair {
            peak = peak.max(v.abs());
            sq += v * v;
            count += 1;
        }
    }
    let rms = if count > 0 {
        (sq / count as f64).sqrt()
    } else {
        0.0
    };
    (peak, rms)
}

fn write_plate_exr(path: &Path, width: usize, height: usize, rgb: [f32; 3]) {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).unwrap();
    }
    exr::prelude::write_rgba_file(path, width, height, |_x, _y| {
        (rgb[0], rgb[1], rgb[2], 1.0f32)
    })
    .unwrap_or_else(|e| panic!("write EXR {}: {e:?}", path.display()));
}

fn exr_channel_mean(path: &Path, name: &str) -> f64 {
    let info = read_exr(path).unwrap_or_else(|e| panic!("read EXR {}: {e:#}", path.display()));
    let stats = info
        .channels
        .iter()
        .find(|(k, _)| k.as_str() == name || k.ends_with(&format!(".{name}")))
        .map(|(_, v)| v)
        .unwrap_or_else(|| {
            panic!(
                "P-BB-14-9: EXR {} missing channel {name}; have {:?}",
                path.display(),
                info.channels.keys().collect::<Vec<_>>()
            )
        });
    assert_eq!(stats.nan_count, 0, "P-BB-14-9: NaN in EXR");
    assert_eq!(stats.inf_count, 0, "P-BB-14-9: Inf in EXR");
    stats.mean
}

fn opt_f64(value: &Value, key: &str) -> Option<f64> {
    value.get(key).and_then(Value::as_f64)
}

// ---------------------------------------------------------------------------
// P-BB-14-1: CLI grammar, parse-error envelope, and help contracts.
// ---------------------------------------------------------------------------

fn invalid_edit_command(case: u32, value: u32) -> Vec<String> {
    let v = value.to_string();
    let v2 = (value + 1).to_string();
    match case % 22 {
        0 => vec!["edit".into(), format!("frobnicate{value}")],
        1 => vec![
            "edit".into(),
            "conform".into(),
            "--project".into(),
            "reel".into(),
            "--images".into(),
            "frames/*.png".into(),
            "--fade-out-ms".into(),
            v,
        ],
        2 => vec![
            "edit".into(),
            "conform".into(),
            "--project".into(),
            "reel".into(),
            "--hold".into(),
            v,
        ],
        3 => vec![
            "edit".into(),
            "conform".into(),
            "--project".into(),
            "reel".into(),
            "--images".into(),
            "frames/*.png".into(),
            "--fps".into(),
            "24".into(),
            "--rate".into(),
            "24/1".into(),
        ],
        4 => vec![
            "edit".into(),
            "conform".into(),
            "--project".into(),
            "reel".into(),
            "--images".into(),
            "frames/*.png".into(),
            "--lufs".into(),
            "NaN".into(),
        ],
        5 => vec![
            "edit".into(),
            "conform".into(),
            "--project".into(),
            "reel".into(),
            "--images".into(),
            "frames/*.png".into(),
            "--gpu".into(),
            "maybe".into(),
        ],
        6 => vec![
            "edit".into(),
            "conform".into(),
            "--project".into(),
            "reel".into(),
            "--args".into(),
            "{}".into(),
        ],
        7 => vec![
            "edit".into(),
            "inspect".into(),
            "--project".into(),
            "reel".into(),
            "--gpu".into(),
            "false".into(),
        ],
        8 => vec![
            "edit".into(),
            "master".into(),
            "--project".into(),
            "reel".into(),
        ],
        9 => vec![
            "edit".into(),
            "verify".into(),
            "--stems=false".into(),
            "--project".into(),
            "reel".into(),
        ],
        10 => vec![
            "edit".into(),
            "export".into(),
            "--project".into(),
            "reel".into(),
            "--out".into(),
            "out".into(),
            "--id".into(),
            "x".into(),
        ],
        11 => vec![
            "edit".into(),
            "export".into(),
            "--project".into(),
            "reel".into(),
            "--out".into(),
            "out".into(),
            "--audio-only".into(),
            "--stem".into(),
            "a".into(),
            "--stems".into(),
            "b".into(),
        ],
        12 => vec![
            "edit".into(),
            "export".into(),
            "--project".into(),
            "reel".into(),
            "--out".into(),
            "out".into(),
            "--stem".into(),
            "a".into(),
        ],
        13 => vec![
            "edit".into(),
            "export".into(),
            "--project".into(),
            "reel".into(),
            "--out".into(),
            "out".into(),
            "--audio-only".into(),
            "--format".into(),
            "take".into(),
        ],
        14 => vec![
            "edit".into(),
            "export".into(),
            "--project".into(),
            "reel".into(),
        ],
        15 => vec![
            "edit".into(),
            "stem".into(),
            "set".into(),
            "--project".into(),
            "reel".into(),
            "--id".into(),
            "x".into(),
            "--role".into(),
            "music".into(),
            "--source".into(),
            "a.wav".into(),
            "--duck-db".into(),
            "-3".into(),
        ],
        16 => vec![
            "edit".into(),
            "stem".into(),
            "set".into(),
            "--project".into(),
            "reel".into(),
            "--role".into(),
            "music".into(),
            "--source".into(),
            "a.wav".into(),
        ],
        17 => vec![
            "edit".into(),
            "overlay".into(),
            "set".into(),
            "--project".into(),
            "reel".into(),
            "--id".into(),
            "o".into(),
            "--path".into(),
            "c.png".into(),
            "--start".into(),
            "0".into(),
        ],
        18 => vec!["edit".into(), "snapshot".into()],
        19 => vec![
            "edit".into(),
            "apply".into(),
            "--project".into(),
            "reel".into(),
            "--rev".into(),
            v,
            "--rev".into(),
            v2,
            "--ops".into(),
            "[]".into(),
        ],
        20 => vec![
            "edit".into(),
            "conform".into(),
            "--project".into(),
            "reel".into(),
            "--images".into(),
            "frames/*.png".into(),
            "--size".into(),
            v,
        ],
        _ => vec![
            "edit".into(),
            "conform".into(),
            "extra".into(),
            "--project".into(),
            "reel".into(),
        ],
    }
}

/// P-BB-14-1: invalid `ba edit` invocations always fail with exit 2, a structured
/// `PARSE_ERROR` envelope (message + fix_hint), no stdout, and no project side effects.
#[test]
fn p_bb_14_1_cli_parse_error_grammar() {
    bb_property(
        "P-BB-14-1",
        24,
        gens::tuple((gens::u32_range(0..=21), gens::u32_range(0..=999))),
        |cx, (case, value)| {
            let sb = Sandbox::new("t14-cli").unwrap();
            let args = invalid_edit_command(case, value);
            let err = fail_owned(&sb, &args, "P-BB-14-1", 2, "PARSE_ERROR");
            prop_assert_eq!(err["error"]["retryable"], json!(false));
            prop_assert!(
                !sb.path("reel").exists(),
                "P-BB-14-1: parse error must not create the project directory"
            );
            cx.collect(format!("case-{}", case % 22));
        },
    )
    .check();
}

/// P-BB-14-1: usage and operation help exit cleanly without a session; the
/// documented `stem.set` operation example is accepted by the real
/// `ba edit apply`; unknown help ops fail as a runtime `INVALID_STATE` error,
/// not a parse error.
#[test]
fn p_bb_14_1_help_contracts() {
    let sb = Sandbox::new("t14-help").unwrap();
    for args in [
        &["edit"][..],
        &["edit", "--help"][..],
        &["edit", "-h"][..],
        &["edit", "help"][..],
    ] {
        let out = sb.ba(args).unwrap();
        out.assert_no_panic("P-BB-14-1");
        out.assert_exit("P-BB-14-1", 0);
        assert!(!out.stdout.trim().is_empty(), "P-BB-14-1: usage text");
        assert!(
            out.stderr.trim().is_empty(),
            "P-BB-14-1: usage must not write stderr\n{}",
            out.summary()
        );
    }

    let conform = ok(&sb, &["edit", "help", "conform"], "P-BB-14-1");
    assert_eq!(
        conform["example"]["clips"][0]["images"].as_str(),
        Some("frames/*.png")
    );
    assert_eq!(
        conform["example"]["clips"][0]["frames_per_image"].as_u64(),
        Some(2)
    );
    assert_eq!(
        conform["example"]["audio"]["pad_to_video"].as_bool(),
        Some(true)
    );
    assert!(conform["build"].as_str().is_some_and(|s| !s.is_empty()));

    let apply = ok(&sb, &["edit", "help", "apply"], "P-BB-14-1");
    assert_eq!(apply["action"].as_str(), Some("apply"));
    assert!(
        apply["example"]
            .as_str()
            .is_some_and(|s| s.starts_with("ba edit apply --project "))
    );

    let stem = ok(&sb, &["edit", "help", "stem.set"], "P-BB-14-1");
    assert_eq!(stem["example"]["op"].as_str(), Some("stem.set"));
    assert_eq!(stem["example"]["stem"]["id"].as_str(), Some("bed"));
    assert!(stem["mix"].as_str().is_some_and(|s| !s.is_empty()));

    // The documented stem.set example (a music bed ducked by dialogue key
    // "vo") must be accepted by the real CLI and materialize the exact stem it
    // advertises once that key exists.
    let init = init_project(&sb, "help-proj", &timeline_24(), "P-BB-14-1");
    assert_eq!(init["revision"].as_u64(), Some(0));
    write_sine_wav(&sb.path("help-proj/music.wav"), 440.0, 48_000, 1, 2.5, 0.25)
        .unwrap_or_else(|e| panic!("P-BB-14-1: write music.wav: {e:#}"));
    write_sine_wav(&sb.path("help-proj/vo.wav"), 1000.0, 48_000, 1, 1.0, 0.25)
        .unwrap_or_else(|e| panic!("P-BB-14-1: write vo.wav: {e:#}"));
    let vo = ok(
        &sb,
        &[
            "edit",
            "stem",
            "set",
            "--project",
            "help-proj",
            "--id",
            "vo",
            "--role",
            "dialogue",
            "--source",
            "vo.wav",
        ],
        "P-BB-14-1",
    );
    assert_eq!(vo["revision"].as_u64(), Some(1));
    let ops = json!([stem["example"].clone()]).to_string();
    let applied = ok(
        &sb,
        &[
            "edit",
            "apply",
            "--project",
            "help-proj",
            "--rev",
            "1",
            "--id",
            "help-example",
            "--ops",
            ops.as_str(),
        ],
        "P-BB-14-1",
    );
    assert_eq!(applied["revision"].as_u64(), Some(2));
    let mix = ok(
        &sb,
        &["edit", "inspect", "--project", "help-proj", "--mix"],
        "P-BB-14-1",
    );
    let stems = mix["stems"].as_array().expect("help-proj mix stems");
    assert_eq!(stems.len(), 2, "P-BB-14-1: help example stem count");
    let bed = stems
        .iter()
        .find(|s| s["id"].as_str() == Some("bed"))
        .expect("P-BB-14-1: help example created bed stem");
    assert_eq!(bed["role"].as_str(), Some("music"));
    assert_eq!(bed["samples"].as_u64(), Some(96_000));
    assert!(
        opt_f64(bed, "gain_db").is_some_and(|g| (g - (-3.0)).abs() < 1e-4),
        "P-BB-14-1: help example gain_db"
    );

    let export: &[&str] = &["edit", "help", "export"];
    let mix_help: &[&str] = &["edit", "help", "mix"];
    for args in [export, mix_help] {
        let out = sb.ba(args).unwrap();
        out.assert_exit("P-BB-14-1", 0);
        assert!(!out.stdout.trim().is_empty());
        assert!(out.stderr.trim().is_empty());
    }
    fail(
        &sb,
        &["edit", "help", "not-an-op"],
        "P-BB-14-1",
        5,
        "INVALID_STATE",
    );
}

// ---------------------------------------------------------------------------
// P-BB-14-2: Project timeline operations, revision journal and model parity.
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, PartialEq)]
struct OverlayExpect {
    at: [u32; 2],
    z: i64,
}

#[derive(Clone, Debug, PartialEq)]
struct ProjectModel {
    revision: u64,
    pick: String,
    overlay: Option<OverlayExpect>,
    stem_gain: Option<f64>,
    mastering: Option<(f64, f64)>,
}

fn assert_project_state(sb: &Sandbox, model: &ProjectModel, prop: &str) {
    let view = ok(
        sb,
        &["edit", "get", "--project", "p", "--limit", "64"],
        prop,
    );
    prop_assert_eq!(
        view["revision"].as_u64(),
        Some(model.revision),
        "{prop}: viewport revision"
    );
    prop_assert_eq!(view["end"].as_u64(), Some(24), "{prop}: viewport end");
    let items = view["items"]
        .as_array()
        .unwrap_or_else(|| panic!("{prop}: viewport items array"));
    let clips: Vec<&Value> = items.iter().filter(|i| i["type"] == "clip").collect();
    prop_assert_eq!(clips.len(), 1, "{prop}: clip count");
    prop_assert_eq!(
        clips[0]["pick"].as_str(),
        Some(model.pick.as_str()),
        "{prop}: selected take"
    );
    prop_assert!(
        clips[0]["take_hash"]
            .as_str()
            .is_some_and(|h| h.len() == 64),
        "{prop}: clip take hash digest"
    );
    let overlays: Vec<&Value> = items.iter().filter(|i| i["type"] == "overlay").collect();
    match &model.overlay {
        Some(expected) => {
            prop_assert_eq!(overlays.len(), 1, "{prop}: overlay count");
            let got = &overlays[0]["overlay"];
            prop_assert_eq!(got["id"].as_str(), Some("ov"), "{prop}: overlay id");
            prop_assert_eq!(got["at"], json!(expected.at), "{prop}: overlay range");
            prop_assert_eq!(got["z"].as_i64(), Some(expected.z), "{prop}: overlay z");
        }
        None => prop_assert_eq!(overlays.len(), 0, "{prop}: overlay absent"),
    }
    let stems: Vec<&Value> = items.iter().filter(|i| i["type"] == "stem").collect();
    match model.stem_gain {
        Some(_) => {
            prop_assert_eq!(stems.len(), 1, "{prop}: stem item count");
            prop_assert_eq!(stems[0]["id"].as_str(), Some("vox"), "{prop}: stem id");
            prop_assert_eq!(stems[0]["at"].as_i64(), Some(0), "{prop}: stem at");
            prop_assert_eq!(
                stems[0]["samples"].as_u64(),
                Some(48_000),
                "{prop}: stem samples"
            );
        }
        None => prop_assert_eq!(stems.len(), 0, "{prop}: stem item absent"),
    }

    let mix = ok(sb, &["edit", "inspect", "--project", "p", "--mix"], prop);
    prop_assert_eq!(
        mix["revision"].as_u64(),
        Some(model.revision),
        "{prop}: mix revision"
    );
    let mix_stems = mix["stems"]
        .as_array()
        .unwrap_or_else(|| panic!("{prop}: mix stems array"));
    match model.stem_gain {
        Some(gain) => {
            prop_assert_eq!(mix_stems.len(), 1, "{prop}: mix stem count");
            prop_assert_eq!(mix_stems[0]["id"].as_str(), Some("vox"));
            prop_assert_eq!(mix_stems[0]["role"].as_str(), Some("dialogue"));
            let got = opt_f64(&mix_stems[0], "gain_db").unwrap_or(0.0);
            prop_assert!(
                (got - gain).abs() < 1e-4,
                "{prop}: stem gain_db {got} != {gain}"
            );
            prop_assert_eq!(mix_stems[0]["samples"].as_u64(), Some(48_000));
        }
        None => prop_assert_eq!(mix_stems.len(), 0, "{prop}: mix stem absent"),
    }
    let mastering = &mix["mastering"];
    let lufs = opt_f64(mastering, "loudness_lufs");
    let tp = opt_f64(mastering, "true_peak_dbtp");
    match model.mastering {
        Some((want_lufs, want_tp)) => {
            prop_assert!(
                lufs.is_some_and(|v| (v - want_lufs).abs() < 1e-6),
                "{prop}: mastering lufs {lufs:?} != {want_lufs}"
            );
            prop_assert!(
                tp.is_some_and(|v| (v - want_tp).abs() < 1e-6),
                "{prop}: mastering true peak {tp:?} != {want_tp}"
            );
        }
        None => {
            prop_assert!(lufs.is_none(), "{prop}: unexpected mastering lufs {lufs:?}");
            prop_assert!(
                tp.is_none(),
                "{prop}: unexpected mastering true peak {tp:?}"
            );
        }
    }
}

/// P-BB-14-2: a shrinkable batch of project mutations exactly matches an independent
/// model of picks, overlays, stems, mastering, revision pointers and delta records;
/// invalid removals fail atomically.
#[test]
fn p_bb_14_2_project_ops_model() {
    bb_property(
        "P-BB-14-2",
        6,
        gens::vec(
            gens::tuple((gens::u32_range(0..=5), gens::i32_range(-12..=12))),
            1..=4,
        ),
        |cx, steps| {
            let sb = Sandbox::new("t14-proj").unwrap();
            let root = sb.path("p");
            fs::create_dir_all(&root).unwrap();
            write_test_png(&root.join("ov.png"), 16, 12, [240, 220, 20, 255]);
            write_test_wav(&root.join("tone.wav"), 1000.0, 0.25);
            let init = init_project(&sb, "p", &timeline_24(), "P-BB-14-2");
            prop_assert_eq!(init["revision"].as_u64(), Some(0));
            prop_assert!(init["root"].as_str().is_some_and(|r| r.len() == 64));

            let mut model = ProjectModel {
                revision: 0,
                pick: "a".to_string(),
                overlay: None,
                stem_gain: None,
                mastering: None,
            };
            for (step_idx, &(kind, n)) in steps.iter().enumerate() {
                let rev = model.revision;
                let id = format!("step-{step_idx}-{rev}");
                let rev_s = rev.to_string();
                let mut next = model.clone();
                let (ops, action, expect_ok): (Value, &str, bool) = match kind % 6 {
                    0 => {
                        let take = if n % 2 == 0 { "a" } else { "b" };
                        next.pick = take.to_string();
                        (
                            json!([{"op": "take.pick", "shot": "s", "take": take}]),
                            "take.pick",
                            true,
                        )
                    }
                    1 => {
                        let end = 8 + (n.unsigned_abs() % 16);
                        let z = i64::from(n % 5);
                        next.overlay = Some(OverlayExpect { at: [0, end], z });
                        (
                            json!([{
                                "op": "overlay.set", "id": "ov", "path": "ov.png",
                                "at": [0, end], "z": z
                            }]),
                            "overlay.set",
                            true,
                        )
                    }
                    2 => {
                        let available = next.overlay.is_some();
                        if available {
                            next.overlay = None;
                        }
                        (
                            json!([{"op": "overlay.remove", "id": "ov"}]),
                            "overlay.remove",
                            available,
                        )
                    }
                    3 => {
                        let gain = (n % 7) * 2 - 6;
                        next.stem_gain = Some(f64::from(gain));
                        (
                            json!([{
                                "op": "stem.set",
                                "stem": {
                                    "id": "vox", "source": "tone.wav", "role": "dialogue",
                                    "at": 0, "gain_db": gain
                                }
                            }]),
                            "stem.set",
                            true,
                        )
                    }
                    4 => {
                        let available = next.stem_gain.is_some();
                        if available {
                            next.stem_gain = None;
                        }
                        (
                            json!([{"op": "stem.remove", "stem": "vox"}]),
                            "stem.remove",
                            available,
                        )
                    }
                    _ => {
                        let lufs = -24.0 + f64::from(n.unsigned_abs() % 12);
                        let tp = -6.0 + f64::from(n.unsigned_abs() % 5);
                        next.mastering = Some((lufs, tp));
                        (
                            json!([{
                                "op": "mastering.set",
                                "mastering": {"loudness_lufs": lufs, "true_peak_dbtp": tp}
                            }]),
                            "mastering.set",
                            true,
                        )
                    }
                };
                let ops_s = ops.to_string();
                let args = [
                    "edit",
                    "apply",
                    "--project",
                    "p",
                    "--rev",
                    rev_s.as_str(),
                    "--id",
                    id.as_str(),
                    "--ops",
                    ops_s.as_str(),
                ];
                if expect_ok {
                    let result = ok(&sb, &args, "P-BB-14-2");
                    prop_assert_eq!(
                        result["revision"].as_u64(),
                        Some(rev + 1),
                        "P-BB-14-2: apply revision"
                    );
                    prop_assert_eq!(
                        result["op_id"].as_str(),
                        Some(id.as_str()),
                        "P-BB-14-2: apply op_id"
                    );
                    prop_assert!(
                        result["root"].as_str().is_some_and(|r| r.len() == 64),
                        "P-BB-14-2: apply root digest"
                    );
                    model = next;
                    model.revision = rev + 1;
                    let summary = ok(&sb, &["edit", "summary", "--project", "p"], "P-BB-14-2");
                    prop_assert_eq!(
                        summary["revision"].as_u64(),
                        Some(model.revision),
                        "P-BB-14-2: summary revision"
                    );
                    prop_assert_eq!(
                        summary["undo"].as_u64(),
                        Some(rev),
                        "P-BB-14-2: undo pointer"
                    );
                    prop_assert!(summary["redo"].is_null(), "P-BB-14-2: redo cleared");
                    let deltas = ok(
                        &sb,
                        &[
                            "edit",
                            "deltas",
                            "--project",
                            "p",
                            "--after",
                            rev_s.as_str(),
                            "--limit",
                            "8",
                        ],
                        "P-BB-14-2",
                    );
                    let changes = deltas["changes"]
                        .as_array()
                        .unwrap_or_else(|| panic!("P-BB-14-2: deltas changes"));
                    prop_assert_eq!(changes.len(), 1, "P-BB-14-2: delta count");
                    prop_assert_eq!(
                        changes[0]["revision"].as_u64(),
                        Some(rev + 1),
                        "P-BB-14-2: delta revision"
                    );
                    prop_assert_eq!(
                        changes[0]["action"].as_str(),
                        Some("apply"),
                        "P-BB-14-2: delta action"
                    );
                    prop_assert_eq!(
                        changes[0]["ops"][0]["op"].as_str(),
                        Some(action),
                        "P-BB-14-2: delta op"
                    );
                    assert_project_state(&sb, &model, "P-BB-14-2");
                } else {
                    let before = fs::read(root.join("project.json")).unwrap();
                    fail(&sb, &args, "P-BB-14-2", 5, "INVALID_STATE");
                    prop_assert_eq!(
                        fs::read(root.join("project.json")).unwrap(),
                        before,
                        "P-BB-14-2: rejected batch must not change project head"
                    );
                    let summary = ok(&sb, &["edit", "summary", "--project", "p"], "P-BB-14-2");
                    prop_assert_eq!(
                        summary["revision"].as_u64(),
                        Some(rev),
                        "P-BB-14-2: rejected batch revision"
                    );
                    assert_project_state(&sb, &model, "P-BB-14-2");
                }
                cx.collect(format!("op-{}", kind % 6));
            }
        },
    )
    .check();
}

// ---------------------------------------------------------------------------
// P-BB-14-3: Standalone contact sheets.
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug)]
struct SheetExpect {
    tiles: usize,
    cols: usize,
    rows: usize,
    width: u32,
    height: u32,
    colors: [([u8; 3], bool); 7],
}

fn frame_color(i: usize) -> [u8; 3] {
    match i {
        0 => [200, 40, 40],
        1 => [40, 200, 40],
        2 => [40, 40, 200],
        3 => [220, 200, 40],
        4 => [200, 40, 200],
        5 => [40, 200, 200],
        _ => [230, 150, 90],
    }
}

fn sheet_expect(total: usize, cols: u32, rows: Option<u32>, labels: bool) -> SheetExpect {
    let cols_u = cols as usize;
    let mut picked: Vec<usize> = (0..total).collect();
    if let Some(r) = rows
        && cols_u > 0
    {
        let cap = (cols_u * r as usize).max(1);
        if total > cap {
            picked = (0..cap)
                .map(|idx| {
                    if cap == 1 {
                        0
                    } else {
                        idx * (total - 1) / (cap - 1)
                    }
                })
                .collect();
        }
    }
    let tiles = picked.len();
    let cols_eff = if cols_u == 0 {
        let mut c = 1usize;
        while c * c < tiles {
            c += 1;
        }
        c
    } else {
        cols_u.min(tiles).max(1)
    };
    let rows_eff = tiles.div_ceil(cols_eff);
    let band = if labels { 11u32 } else { 0 };
    let width = (cols_eff as u32) * 16 + ((cols_eff as u32) + 1) * 4;
    let height = (rows_eff as u32) * (band + 12) + ((rows_eff as u32) + 1) * 4;
    let mut colors = [([0u8; 3], false); 7];
    for (slot, &src) in picked.iter().enumerate() {
        colors[slot] = (frame_color(src), true);
    }
    SheetExpect {
        tiles,
        cols: cols_eff,
        rows: rows_eff,
        width,
        height,
        colors,
    }
}

/// P-BB-14-3: standalone contact sheet dimensions, grid, label band and sampled tile
/// pixels exactly match the independent layout oracle for generated counts/options.
#[test]
fn p_bb_14_3_sheet_layout() {
    bb_property(
        "P-BB-14-3",
        14,
        gens::tuple((
            gens::u32_range(1..=7),
            gens::u32_range(0..=4),
            gens::option(gens::u32_range(0..=3)),
            gens::bool(),
        )),
        |cx, (frames, cols, rows, labels)| {
            let sb = Sandbox::new("t14-sheet").unwrap();
            for i in 0..frames as usize {
                let c = frame_color(i);
                write_test_png(
                    &sb.path(format!("f_{i:03}.png")),
                    16,
                    12,
                    [c[0], c[1], c[2], 255],
                );
            }
            let cols_s = cols.to_string();
            let rows_s = rows.map(|r| r.to_string());
            let mut args: Vec<String> = vec![
                "edit".into(),
                "sheet".into(),
                "--images".into(),
                "f_*.png".into(),
                "--cols".into(),
                cols_s.clone(),
                "--out".into(),
                "sheet.png".into(),
            ];
            if let Some(r) = &rows_s {
                args.push("--rows".into());
                args.push(r.clone());
            }
            if labels {
                args.push("--labels".into());
            }
            let result = ok_owned(&sb, &args, "P-BB-14-3");
            let expect = sheet_expect(frames as usize, cols, rows, labels);
            prop_assert_eq!(result["tiles"].as_u64(), Some(expect.tiles as u64));
            prop_assert_eq!(result["cols"].as_u64(), Some(expect.cols as u64));
            prop_assert_eq!(result["rows"].as_u64(), Some(expect.rows as u64));
            prop_assert_eq!(result["width"].as_u64(), Some(u64::from(expect.width)));
            prop_assert_eq!(result["height"].as_u64(), Some(u64::from(expect.height)));
            let sheet_path = sb.path("sheet.png");
            prop_assert_eq!(
                result["bytes"].as_u64(),
                Some(fs::metadata(&sheet_path).unwrap().len())
            );
            let stats = read_image(&sheet_path).unwrap();
            prop_assert_eq!(stats.width, expect.width, "P-BB-14-3: width");
            prop_assert_eq!(stats.height, expect.height, "P-BB-14-3: height");
            prop_assert!(stats.non_black_frac > 0.0, "P-BB-14-3: non-blank sheet");
            let bg = stats.pixel(0, 0);
            let band = if labels { 11u32 } else { 0 };
            if labels {
                let mut label_pixels = 0usize;
                for y in 4..(4 + band) {
                    for x in 4..(4 + 16) {
                        if stats.pixel(x, y) != bg {
                            label_pixels += 1;
                        }
                    }
                }
                prop_assert!(
                    label_pixels > 0,
                    "P-BB-14-3: label band must contain drawn glyph pixels"
                );
            }
            for (i, &(rgb, present)) in expect.colors.iter().enumerate() {
                if !present {
                    continue;
                }
                let row = i / expect.cols;
                let col = i % expect.cols;
                let cell_x = 4 + (col as u32) * 20;
                let cell_y = 4 + (row as u32) * (band + 12 + 4) + band;
                let got = stats.pixel(cell_x + 8, cell_y + 6);
                prop_assert_eq!(
                    [got[0], got[1], got[2]],
                    rgb,
                    "P-BB-14-3: tile {i} center pixel"
                );
            }
            let out_at = args
                .iter()
                .position(|a| a == "sheet.png")
                .expect("sheet.png argument");
            let mut repeat_args = args.clone();
            repeat_args[out_at] = "again.png".into();
            let repeat = ok_owned(&sb, &repeat_args, "P-BB-14-3");
            prop_assert_eq!(repeat["width"], result["width"]);
            prop_assert_eq!(repeat["height"], result["height"]);
            prop_assert_eq!(
                fs::read(sb.path("again.png")).unwrap(),
                fs::read(&sheet_path).unwrap(),
                "P-BB-14-3: repeated sheet must be byte-identical"
            );
            cx.collect(format!("tiles-{}", expect.tiles));
        },
    )
    .check();
}

/// P-BB-14-3: standalone sheet rejects missing matches and unknown flags with the
/// correct error classes, and --labels=false removes the label band.
#[test]
fn p_bb_14_3_sheet_edges() {
    let sb = Sandbox::new("t14-sheet-edge").unwrap();
    write_test_png(&sb.path("one.png"), 16, 12, [10, 20, 30, 255]);
    fail(
        &sb,
        &[
            "edit",
            "sheet",
            "--images",
            "missing_*.png",
            "--out",
            "x.png",
        ],
        "P-BB-14-3",
        5,
        "INVALID_STATE",
    );
    assert!(!sb.path("x.png").exists());
    fail(
        &sb,
        &[
            "edit", "sheet", "--images", "one.png", "--bogus", "1", "--out", "x.png",
        ],
        "P-BB-14-3",
        2,
        "PARSE_ERROR",
    );
    let plain = ok(
        &sb,
        &[
            "edit",
            "sheet",
            "--images",
            "one.png",
            "--labels=false",
            "--out",
            "plain.png",
        ],
        "P-BB-14-3",
    );
    assert_eq!(plain["tiles"].as_u64(), Some(1));
    assert_eq!(plain["width"].as_u64(), Some(24));
    assert_eq!(plain["height"].as_u64(), Some(20));
    let labeled = ok(
        &sb,
        &[
            "edit",
            "sheet",
            "--images",
            "one.png",
            "--labels",
            "--out",
            "labeled.png",
        ],
        "P-BB-14-3",
    );
    assert_eq!(labeled["width"].as_u64(), Some(24));
    assert_eq!(labeled["height"].as_u64(), Some(31));
    let stats = read_image(&sb.path("labeled.png")).unwrap();
    assert_eq!((stats.width, stats.height), (24, 31));
}

// ---------------------------------------------------------------------------
// P-BB-14-4: Single-stem gain/fade WAV export and metering consistency.
// ---------------------------------------------------------------------------

/// P-BB-14-4: generated stem gain and fade settings export to 48 kHz stereo PCM24
/// WAV with exact peak/RMS/fade envelope, matching manifest hash and mix metering.
#[test]
fn p_bb_14_4_stem_gain_export() {
    bb_property(
        "P-BB-14-4",
        5,
        gens::tuple((gens::i32_range(-18..=6), gens::u32_range(0..=20))),
        |cx, (gain_db, fade_ms)| {
            let sb = Sandbox::new("t14-audio").unwrap();
            let root = sb.path("p");
            fs::create_dir_all(&root).unwrap();
            write_test_wav(&root.join("tone.wav"), 1000.0, 0.25);
            let timeline = json!({
                "schema": "baku.edit/1",
                "rate": [24, 1],
                "canvas": [16, 12],
                "shots": {
                    "s": {
                        "pick": "a",
                        "takes": {"a": {"available": [0, 24], "source": {"kind": "solid", "rgb": [30, 60, 90]}}}
                    }
                },
                "clips": [{"id": "c1", "shot": "s", "at": [0, 24]}],
                "stems": [{
                    "id": "v",
                    "source": "tone.wav",
                    "role": "dialogue",
                    "at": 0,
                    "gain_db": f64::from(gain_db),
                    "fade_in_ms": fade_ms,
                    "fade_out_ms": fade_ms
                }]
            });
            init_project(&sb, "p", &timeline, "P-BB-14-4");
            let receipt = ok(
                &sb,
                &[
                    "edit",
                    "export",
                    "--project",
                    "p",
                    "--out",
                    "out",
                    "--audio-only",
                ],
                "P-BB-14-4",
            );
            prop_assert_eq!(receipt["schema"].as_str(), Some("baku.audio/1"));
            prop_assert_eq!(receipt["frames"].as_u64(), Some(24));
            let audio = receipt["audio"]
                .as_array()
                .unwrap_or_else(|| panic!("P-BB-14-4: audio array"));
            prop_assert_eq!(audio.len(), 1);
            prop_assert_eq!(audio[0]["id"].as_str(), Some("v"));
            prop_assert_eq!(audio[0]["path"].as_str(), Some("stem-0.wav"));
            prop_assert_eq!(audio[0]["role"].as_str(), Some("dialogue"));
            prop_assert_eq!(audio[0]["sample_rate"].as_u64(), Some(48_000));
            prop_assert_eq!(audio[0]["channels"].as_u64(), Some(2));
            prop_assert_eq!(audio[0]["codec"].as_str(), Some("pcm_s24le"));
            prop_assert_eq!(audio[0]["samples"].as_u64(), Some(48_000));
            prop_assert_eq!(audio[0]["start_offset_samples"].as_u64(), Some(0));
            let wav_path = sb.path("out/stem-0.wav");
            let sha = file_sha256(&wav_path).unwrap();
            prop_assert_eq!(
                audio[0]["sha256"].as_str(),
                Some(sha.as_str()),
                "P-BB-14-4: manifest sha256"
            );
            let info = read_wav(&wav_path).unwrap();
            prop_assert_eq!(info.sample_rate, 48_000);
            prop_assert_eq!(info.channels, 2);
            prop_assert_eq!(info.bits_per_sample, 24);
            prop_assert_eq!(info.frames, 48_000);
            prop_assert_eq!(info.nan_count, 0);
            let (rate, pcm) = read_wav_pcm24_stereo(&wav_path);
            prop_assert_eq!(rate, 48_000);
            prop_assert_eq!(pcm.len(), 96_000);
            let expected_peak = 0.25 * 10f64.powf(f64::from(gain_db) / 20.0);
            let (peak, rms) = window_peak_rms(&pcm, 12_000, 36_000);
            prop_assert!(
                (peak - expected_peak).abs() < 0.004,
                "P-BB-14-4: peak {peak} != {expected_peak}"
            );
            let expected_rms = expected_peak / std::f64::consts::SQRT_2;
            prop_assert!(
                (rms - expected_rms).abs() < expected_rms * 0.06 + 0.002,
                "P-BB-14-4: rms {rms} != {expected_rms}"
            );
            if fade_ms > 0 {
                let pairs = pcm.as_chunks::<2>().0;
                prop_assert!(
                    pairs[0][0].abs() < 2.0 / 8_388_608.0,
                    "P-BB-14-4: fade-in start"
                );
                prop_assert!(
                    pairs[pairs.len() - 1][0].abs() < 2.0 / 8_388_608.0,
                    "P-BB-14-4: fade-out end"
                );
            }
            let mix = ok(
                &sb,
                &["edit", "inspect", "--project", "p", "--mix", "--meter"],
                "P-BB-14-4",
            );
            let again = ok(
                &sb,
                &[
                    "edit", "inspect", "--project", "out", "--audio", "stem-0.wav",
                ],
                "P-BB-14-4",
            );
            prop_assert_eq!(again["samples"].as_u64(), Some(48_000));
            prop_assert_eq!(again["sample_rate"].as_u64(), Some(48_000));
            let loud = opt_f64(&again["meter"], "lufs").expect("P-BB-14-4: lufs");
            let row = &mix["stems"][0];
            let row_lufs = opt_f64(row, "lufs").expect("P-BB-14-4: stem lufs");
            prop_assert!(
                (loud - row_lufs).abs() < 0.05,
                "P-BB-14-4: mix meter lufs {row_lufs} != file {loud}"
            );
            let peak_db = 20.0 * expected_peak.log10();
            let row_peak = opt_f64(row, "peak_dbfs").expect("P-BB-14-4: peak_dbfs");
            prop_assert!(
                (row_peak - peak_db).abs() < 0.2,
                "P-BB-14-4: meter peak {row_peak} != {peak_db}"
            );
            cx.collect(format!("gain-{gain_db}"));
        },
    )
    .check();
}

// ---------------------------------------------------------------------------
// P-BB-14-5: Revision authority, idempotency, concurrency, crash recovery.
// ---------------------------------------------------------------------------

/// P-BB-14-5: competing CLI writers commit exactly one revision; replay returns the
/// original receipt; changed payloads and stale revisions are rejected; head
/// rollback and interrupted commits recover from the contiguous journal.
#[test]
fn p_bb_14_5_project_history_concurrency_recovery() {
    let prop = "P-BB-14-5";
    let sb = Sandbox::new("t14-history").unwrap();
    let root = sb.path("proj");
    fs::create_dir_all(&root).unwrap();
    init_project(&sb, "proj", &timeline_24(), prop);
    let ops = json!([{"op": "take.pick", "shot": "s", "take": "b"}]).to_string();
    let barrier = Barrier::new(4);
    let results: Vec<(usize, ba_tear_bb::CmdOut)> = std::thread::scope(|scope| {
        let mut handles = Vec::new();
        for i in 0..4usize {
            let mut cmd = sb.ba_cmd();
            let id = format!("w{i}");
            cmd.args([
                "edit",
                "apply",
                "--project",
                "proj",
                "--rev",
                "0",
                "--id",
                id.as_str(),
                "--ops",
                ops.as_str(),
            ]);
            let barrier = &barrier;
            handles.push(scope.spawn(move || {
                barrier.wait();
                let out = run_command(cmd, None, AUDIO_TIMEOUT)
                    .unwrap_or_else(|e| panic!("{prop}: spawn: {e:#}"));
                (i, out)
            }));
        }
        handles
            .into_iter()
            .map(|h| {
                h.join()
                    .unwrap_or_else(|_| panic!("{prop}: writer panicked"))
            })
            .collect()
    });
    let mut winner = None;
    for (i, out) in &results {
        out.assert_no_panic(prop);
        out.assert_no_legacy_error_codes(prop);
        if out.code == Some(0) {
            assert!(winner.is_none(), "{prop}: more than one writer won");
            let v = out.result().unwrap();
            assert_eq!(v["revision"].as_u64(), Some(1));
            let win_id = format!("w{i}");
            assert_eq!(v["op_id"].as_str(), Some(win_id.as_str()));
            winner = Some(*i);
        } else {
            out.assert_exit(prop, 5);
            assert_eq!(out.err_code().as_deref(), Some("INVALID_STATE"));
            let err = out.err_json().unwrap();
            assert!(
                err["error"]["message"]
                    .as_str()
                    .is_some_and(|m| m.contains("REV_CONFLICT")),
                "{prop}: loser must report revision conflict: {}",
                out.stderr.trim()
            );
        }
    }
    let w = winner.expect("P-BB-14-5: exactly one concurrent writer must win");
    let winner_id = format!("w{w}");
    let summary = ok(&sb, &["edit", "summary", "--project", "proj"], prop);
    assert_eq!(summary["revision"].as_u64(), Some(1));
    let root1 = summary["root"].as_str().unwrap().to_string();
    let view = ok(&sb, &["edit", "get", "--project", "proj"], prop);
    let clip = view["items"]
        .as_array()
        .unwrap()
        .iter()
        .find(|i| i["type"] == "clip")
        .unwrap();
    assert_eq!(clip["pick"].as_str(), Some("b"));
    assert_eq!(
        fs::read_dir(root.join("history/revisions"))
            .unwrap()
            .count(),
        2
    );
    let doc1 = fs::read(root.join("project.json")).unwrap();

    let replay_args = [
        "edit",
        "apply",
        "--project",
        "proj",
        "--rev",
        "0",
        "--id",
        winner_id.as_str(),
        "--ops",
        ops.as_str(),
    ];
    let replay = ok(&sb, &replay_args, prop);
    assert_eq!(replay["revision"].as_u64(), Some(1));
    assert_eq!(replay["root"].as_str(), Some(root1.as_str()));
    let other_ops = json!([{"op": "take.pick", "shot": "s", "take": "a"}]).to_string();
    fail(
        &sb,
        &[
            "edit",
            "apply",
            "--project",
            "proj",
            "--rev",
            "0",
            "--id",
            winner_id.as_str(),
            "--ops",
            other_ops.as_str(),
        ],
        prop,
        5,
        "INVALID_STATE",
    );
    let next = ok(
        &sb,
        &[
            "edit",
            "apply",
            "--project",
            "proj",
            "--rev",
            "1",
            "--id",
            "next",
            "--ops",
            other_ops.as_str(),
        ],
        prop,
    );
    assert_eq!(next["revision"].as_u64(), Some(2));
    let replay_old = ok(&sb, &replay_args, prop);
    assert_eq!(replay_old["revision"].as_u64(), Some(1));
    let summary = ok(&sb, &["edit", "summary", "--project", "proj"], prop);
    assert_eq!(summary["revision"].as_u64(), Some(2));
    let root2 = summary["root"].as_str().unwrap().to_string();
    let doc2 = fs::read(root.join("project.json")).unwrap();
    fs::write(root.join("project.json"), &doc1).unwrap();
    let repaired = ok(&sb, &["edit", "summary", "--project", "proj"], prop);
    assert_eq!(repaired["revision"].as_u64(), Some(2));
    assert_eq!(repaired["root"].as_str(), Some(root2.as_str()));
    let fixed: Value =
        serde_json::from_slice(&fs::read(root.join("project.json")).unwrap()).unwrap();
    assert_eq!(fixed["revision"].as_u64(), Some(2));
    assert_ne!(fs::read(root.join("project.json")).unwrap(), doc1);
    assert_eq!(fs::read(root.join("project.json")).unwrap(), doc2);

    let crash = ok(
        &sb,
        &[
            "edit",
            "apply",
            "--project",
            "proj",
            "--rev",
            "2",
            "--id",
            "crash",
            "--ops",
            ops.as_str(),
        ],
        prop,
    );
    assert_eq!(crash["revision"].as_u64(), Some(3));
    let history = root.join("history");
    fs::rename(
        history.join("revisions/3.json"),
        history.join("prepared.json"),
    )
    .unwrap();
    let replay_path = history
        .join("operations")
        .join(blake3::hash(b"crash").to_hex().as_str());
    fs::remove_file(&replay_path).unwrap();
    let recovered = ok(&sb, &["edit", "summary", "--project", "proj"], prop);
    assert_eq!(recovered["revision"].as_u64(), Some(3));
    assert!(!history.join("prepared.json").exists());
    assert!(history.join("revisions/3.json").is_file());
    assert!(replay_path.is_file());
    let crash_replay = ok(
        &sb,
        &[
            "edit",
            "apply",
            "--project",
            "proj",
            "--rev",
            "2",
            "--id",
            "crash",
            "--ops",
            ops.as_str(),
        ],
        prop,
    );
    assert_eq!(crash_replay["revision"].as_u64(), Some(3));

    let deltas = ok(
        &sb,
        &[
            "edit",
            "deltas",
            "--project",
            "proj",
            "--after",
            "0",
            "--limit",
            "32",
        ],
        prop,
    );
    let changes = deltas["changes"].as_array().unwrap();
    assert_eq!(changes.len(), 3);
    for (i, change) in changes.iter().enumerate() {
        assert_eq!(change["revision"].as_u64(), Some(i as u64 + 1));
        assert!(change["root"].as_str().is_some_and(|r| r.len() == 64));
    }
    assert_eq!(
        changes.last().unwrap()["root"].as_str(),
        recovered["root"].as_str()
    );
    assert_eq!(
        fs::read_dir(root.join("history/revisions"))
            .unwrap()
            .count(),
        4
    );

    let before = fs::read(root.join("project.json")).unwrap();
    let bad_ops = json!([
        {"op": "take.pick", "shot": "s", "take": "a"},
        {"op": "take.pick", "shot": "s", "take": "missing"}
    ])
    .to_string();
    fail(
        &sb,
        &[
            "edit",
            "apply",
            "--project",
            "proj",
            "--rev",
            "3",
            "--id",
            "bad",
            "--ops",
            bad_ops.as_str(),
        ],
        prop,
        5,
        "INVALID_STATE",
    );
    assert_eq!(fs::read(root.join("project.json")).unwrap(), before);
    assert_eq!(
        fs::read_dir(root.join("history/revisions"))
            .unwrap()
            .count(),
        4
    );
    fail(
        &sb,
        &[
            "edit",
            "apply",
            "--project",
            "proj",
            "--rev",
            "0",
            "--id",
            "stale",
            "--ops",
            other_ops.as_str(),
        ],
        prop,
        5,
        "INVALID_STATE",
    );
    assert_eq!(fs::read(root.join("project.json")).unwrap(), before);
    let summary = ok(&sb, &["edit", "summary", "--project", "proj"], prop);
    assert_eq!(summary["revision"].as_u64(), Some(3));
}

// ---------------------------------------------------------------------------
// P-BB-14-6: Undo/redo stacks, named snapshots, diff and delta actions.
// ---------------------------------------------------------------------------

/// P-BB-14-6: snapshots and undo/redo are new undoable revisions with exact stack
/// pointers, diff fields, delta actions/targets and preserved snapshot bindings.
#[test]
fn p_bb_14_6_snapshots_undo_redo_deltas() {
    let prop = "P-BB-14-6";
    let sb = Sandbox::new("t14-snap").unwrap();
    let root = sb.path("proj");
    fs::create_dir_all(&root).unwrap();
    init_project(&sb, "proj", &timeline_24(), prop);
    let pick_b = json!([{"op": "take.pick", "shot": "s", "take": "b"}]).to_string();
    let pick_a = json!([{"op": "take.pick", "shot": "s", "take": "a"}]).to_string();
    let r = ok(
        &sb,
        &[
            "edit",
            "apply",
            "--project",
            "proj",
            "--rev",
            "0",
            "--id",
            "a1",
            "--ops",
            pick_b.as_str(),
        ],
        prop,
    );
    assert_eq!(r["revision"].as_u64(), Some(1));
    let saved = ok(
        &sb,
        &[
            "edit",
            "snapshot",
            "save",
            "base",
            "--project",
            "proj",
            "--rev",
            "1",
            "--id",
            "s1",
        ],
        prop,
    );
    assert_eq!(saved["revision"].as_u64(), Some(2));
    assert_eq!(saved["op_id"].as_str(), Some("s1"));
    let summary = ok(&sb, &["edit", "summary", "--project", "proj"], prop);
    assert_eq!(summary["snapshots"], json!({"base": 1}));
    assert_eq!(summary["undo"].as_u64(), Some(0));
    assert!(summary["redo"].is_null());
    fail(
        &sb,
        &[
            "edit",
            "snapshot",
            "save",
            "base",
            "--project",
            "proj",
            "--rev",
            "2",
            "--id",
            "sdup",
        ],
        prop,
        5,
        "INVALID_STATE",
    );
    let r3 = ok(
        &sb,
        &[
            "edit",
            "apply",
            "--project",
            "proj",
            "--rev",
            "2",
            "--id",
            "p2",
            "--ops",
            pick_a.as_str(),
        ],
        prop,
    );
    assert_eq!(r3["revision"].as_u64(), Some(3));
    let diff = ok(
        &sb,
        &["edit", "snapshot", "diff", "base", "--project", "proj"],
        prop,
    );
    assert_eq!(diff["from"].as_u64(), Some(1));
    assert_eq!(diff["to"].as_u64(), Some(3));
    assert_eq!(diff["active"], json!(["main", "main"]));
    assert_eq!(diff["timelines"], json!(["main"]));
    assert_eq!(diff["shots"], json!(["s"]));
    let same = ok(
        &sb,
        &[
            "edit",
            "snapshot",
            "diff",
            "base",
            "--other",
            "base",
            "--project",
            "proj",
        ],
        prop,
    );
    assert_eq!(same["from"].as_u64(), Some(1));
    assert_eq!(same["to"].as_u64(), Some(1));
    assert_eq!(same["timelines"], json!([]));
    assert_eq!(same["shots"], json!([]));
    let saved2 = ok(
        &sb,
        &[
            "edit",
            "snapshot",
            "save",
            "later",
            "--project",
            "proj",
            "--rev",
            "3",
            "--id",
            "s2",
        ],
        prop,
    );
    assert_eq!(saved2["revision"].as_u64(), Some(4));
    let diff2 = ok(
        &sb,
        &[
            "edit",
            "snapshot",
            "diff",
            "base",
            "--other",
            "later",
            "--project",
            "proj",
        ],
        prop,
    );
    assert_eq!(diff2["from"].as_u64(), Some(1));
    assert_eq!(diff2["to"].as_u64(), Some(3));
    let restored = ok(
        &sb,
        &[
            "edit",
            "snapshot",
            "restore",
            "base",
            "--project",
            "proj",
            "--rev",
            "4",
            "--id",
            "r1",
        ],
        prop,
    );
    assert_eq!(restored["revision"].as_u64(), Some(5));
    let summary = ok(&sb, &["edit", "summary", "--project", "proj"], prop);
    assert_eq!(summary["snapshots"], json!({"base": 1, "later": 3}));
    assert_eq!(summary["undo"].as_u64(), Some(4));
    assert!(summary["redo"].is_null());
    let view = ok(&sb, &["edit", "get", "--project", "proj"], prop);
    let clip = view["items"]
        .as_array()
        .unwrap()
        .iter()
        .find(|i| i["type"] == "clip")
        .unwrap();
    assert_eq!(clip["pick"].as_str(), Some("b"));
    fail(
        &sb,
        &[
            "edit",
            "redo",
            "--project",
            "proj",
            "--rev",
            "5",
            "--id",
            "r-noop",
        ],
        prop,
        5,
        "INVALID_STATE",
    );
    let undone = ok(
        &sb,
        &[
            "edit",
            "undo",
            "--project",
            "proj",
            "--rev",
            "5",
            "--id",
            "u1",
        ],
        prop,
    );
    assert_eq!(undone["revision"].as_u64(), Some(6));
    let summary = ok(&sb, &["edit", "summary", "--project", "proj"], prop);
    assert_eq!(summary["undo"].as_u64(), Some(2));
    assert_eq!(summary["redo"].as_u64(), Some(5));
    let view = ok(&sb, &["edit", "get", "--project", "proj"], prop);
    let clip = view["items"]
        .as_array()
        .unwrap()
        .iter()
        .find(|i| i["type"] == "clip")
        .unwrap();
    assert_eq!(clip["pick"].as_str(), Some("a"));
    let redone = ok(
        &sb,
        &[
            "edit",
            "redo",
            "--project",
            "proj",
            "--rev",
            "6",
            "--id",
            "r2",
        ],
        prop,
    );
    assert_eq!(redone["revision"].as_u64(), Some(7));
    let view = ok(&sb, &["edit", "get", "--project", "proj"], prop);
    let clip = view["items"]
        .as_array()
        .unwrap()
        .iter()
        .find(|i| i["type"] == "clip")
        .unwrap();
    assert_eq!(clip["pick"].as_str(), Some("b"));
    let deltas = ok(
        &sb,
        &[
            "edit",
            "deltas",
            "--project",
            "proj",
            "--after",
            "0",
            "--limit",
            "32",
        ],
        prop,
    );
    let changes = deltas["changes"].as_array().unwrap();
    let expected = [
        ("apply", None),
        ("snapshot.save", Some(1)),
        ("apply", None),
        ("snapshot.save", Some(3)),
        ("snapshot.restore", Some(1)),
        ("undo", Some(4)),
        ("redo", Some(5)),
    ];
    assert_eq!(changes.len(), expected.len());
    for (change, (action, target)) in changes.iter().zip(expected) {
        assert_eq!(change["action"].as_str(), Some(action));
        match target {
            Some(t) => assert_eq!(change["target"].as_u64(), Some(t)),
            None => assert!(change["target"].is_null()),
        }
    }
    fail(
        &sb,
        &[
            "edit",
            "snapshot",
            "restore",
            "missing",
            "--project",
            "proj",
            "--rev",
            "7",
            "--id",
            "x1",
        ],
        prop,
        5,
        "INVALID_STATE",
    );
    fail(
        &sb,
        &["edit", "snapshot", "diff", "missing", "--project", "proj"],
        prop,
        5,
        "INVALID_STATE",
    );
    let summary = ok(&sb, &["edit", "summary", "--project", "proj"], prop);
    assert_eq!(summary["revision"].as_u64(), Some(7));
    assert_eq!(summary["snapshots"], json!({"base": 1, "later": 3}));
}

// ---------------------------------------------------------------------------
// P-BB-14-7 / P-BB-14-8: Conform -> MP4, verify, inspect, sheet, rev/hold/rate.
// ---------------------------------------------------------------------------

fn assert_mp4_layout(path: &Path, width: u32, height: u32, frames: u32, num: u32, den: u32) {
    let mp4 = read_mp4(path).unwrap_or_else(|e| panic!("read MP4 {}: {e:#}", path.display()));
    assert!(mp4.has_ftyp, "P-BB-14-7: ftyp missing");
    assert!(mp4.has_moov, "P-BB-14-7: moov missing");
    assert!(mp4.has_mdat, "P-BB-14-7: mdat missing");
    assert!(
        mp4.moov_before_mdat,
        "P-BB-14-7: moov must precede mdat (faststart)"
    );
    assert!(mp4.mdat_bytes > 0, "P-BB-14-7: empty mdat");
    assert_eq!(mp4.major_brand.len(), 4, "P-BB-14-7: major brand");
    assert!(mp4.file_len > mp4.mdat_bytes, "P-BB-14-7: moov bytes");
    let video = mp4.video_track().expect("P-BB-14-7: video track");
    assert_eq!(video.handler, "vide");
    assert_eq!(video.codec, "avc1");
    assert_eq!(video.sample_count, frames, "P-BB-14-7: video sample count");
    assert_eq!((video.width, video.height), (width, height));
    let want_video = f64::from(frames) * f64::from(den) / f64::from(num);
    assert!(
        (video.duration_secs - want_video).abs() < 0.02,
        "P-BB-14-7: video duration {} != {want_video}",
        video.duration_secs
    );
    let audio = mp4.audio_track().expect("P-BB-14-7: audio track");
    assert_eq!(audio.handler, "soun");
    assert_eq!(audio.codec, "mp4a");
    assert_eq!(audio.audio_channels, 2);
    assert_eq!(audio.audio_sample_rate, 48_000);
    assert!(
        audio.duration_secs >= want_video - 0.01 && audio.duration_secs < want_video + 0.15,
        "P-BB-14-7: audio track duration {}",
        audio.duration_secs
    );
    assert!(
        mp4.duration_secs >= want_video - 0.01 && mp4.duration_secs < want_video + 0.2,
        "P-BB-14-7: movie duration {}",
        mp4.duration_secs
    );
}

/// P-BB-14-7: conform PNG sequence to faststart MP4 with and without WAV audio,
/// mastering targets, inspect/verify JSON, and project contact sheet.
#[test]
fn p_bb_14_7_conform_audio_video_verify_sheet() {
    let prop = "P-BB-14-7";
    if require_edit_lib(prop).is_none() {
        return;
    }
    let sb = Sandbox::new("t14-conform").unwrap();
    fs::create_dir_all(sb.path("frames")).unwrap();
    let palette = [
        [220, 30, 40, 255],
        [30, 220, 40, 255],
        [30, 40, 220, 255],
        [220, 220, 40, 255],
    ];
    for i in 0..12usize {
        write_test_png(
            &sb.path(format!("frames/f_{i:03}.png")),
            32,
            24,
            palette[i % palette.len()],
        );
    }
    write_sine_wav(&sb.path("tone.wav"), 1000.0, 48_000, 1, 1.0, 0.1).unwrap();

    let silent = ok(
        &sb,
        &[
            "edit",
            "conform",
            "--project",
            "reel",
            "--images",
            "frames/*.png",
            "--fps",
            "24",
            "--size",
            "32x24",
            "--gpu",
            "false",
            "--out",
            "reel/shot.mp4",
        ],
        prop,
    );
    assert_eq!(silent["revision"].as_u64(), Some(0));
    assert!(silent["root"].as_str().is_some_and(|r| r.len() == 64));
    assert_eq!(silent["movies"][0]["file"].as_str(), Some("sdr.mp4"));
    assert_eq!(silent["movies"][0]["frames"].as_u64(), Some(12));
    assert_eq!(silent["movies"][0]["samples"].as_u64(), Some(24_000));
    assert_eq!(silent["movies"][0]["black_frames"].as_u64(), Some(0));
    assert_eq!(silent["out"].as_str(), Some("reel/shot.mp4"));
    assert!(Path::new(silent["proof"].as_str().unwrap()).is_file());
    let movie = Path::new(silent["directory"].as_str().unwrap()).join("sdr.mp4");
    assert_mp4_layout(&movie, 32, 24, 12, 24, 1);
    let copy = sb.path("reel/shot.mp4");
    assert_eq!(fs::read(&copy).unwrap(), fs::read(&movie).unwrap());
    let inspect_silent = ok(
        &sb,
        &[
            "edit",
            "inspect",
            "--project",
            "reel",
            "--audio",
            "shot.mp4",
        ],
        prop,
    );
    assert_eq!(inspect_silent["samples"].as_u64(), Some(24_000));
    assert_eq!(inspect_silent["sample_rate"].as_u64(), Some(48_000));
    assert_eq!(inspect_silent["channels"].as_u64(), Some(2));
    assert_eq!(inspect_silent["meter"]["frames"].as_u64(), Some(24_000));
    assert!(
        inspect_silent["meter"]["sample_peak"]
            .as_f64()
            .is_some_and(|p| p <= 1e-4),
        "P-BB-14-7: video-only track must be silent"
    );
    assert!(
        inspect_silent["meter"]["lufs"]
            .as_f64()
            .is_none_or(|l| l < -60.0),
        "P-BB-14-7: silence has no loudness target"
    );
    let verify_silent = ok(&sb, &["edit", "verify", "--project", "reel"], prop);
    assert_eq!(verify_silent["revision"].as_u64(), Some(0));
    assert_eq!(verify_silent["movies"][0]["frames"].as_u64(), Some(12));
    assert_eq!(verify_silent["movies"][0]["samples"].as_u64(), Some(24_000));
    assert_eq!(verify_silent["movies"][0]["black_frames"].as_u64(), Some(0));
    assert_eq!(verify_silent["cuts"].as_u64(), Some(0));

    fail(
        &sb,
        &[
            "edit",
            "conform",
            "--project",
            "reel",
            "--images",
            "frames/*.png",
            "--fps",
            "24",
            "--size",
            "32x24",
            "--audio",
            "tone.wav",
            "--gpu",
            "false",
        ],
        prop,
        5,
        "INVALID_STATE",
    );
    let summary = ok(&sb, &["edit", "summary", "--project", "reel"], prop);
    assert_eq!(summary["revision"].as_u64(), Some(0));

    let mastered = ok(
        &sb,
        &[
            "edit",
            "conform",
            "--project",
            "reel",
            "--images",
            "frames/*.png",
            "--fps",
            "24",
            "--size",
            "32x24",
            "--audio",
            "tone.wav",
            "--fade-out-ms",
            "25",
            "--lufs",
            "-16",
            "--true-peak",
            "-1.5",
            "--rev",
            "0",
            "--gpu",
            "false",
            "--out",
            "reel/audio.mp4",
        ],
        prop,
    );
    assert_eq!(mastered["revision"].as_u64(), Some(1));
    assert_eq!(mastered["movies"][0]["frames"].as_u64(), Some(12));
    assert_eq!(mastered["movies"][0]["samples"].as_u64(), Some(24_000));
    assert_eq!(mastered["movies"][0]["black_frames"].as_u64(), Some(0));
    let lag = &mastered["movies"][0]["lag_samples"];
    assert!(
        lag.is_null() || lag.as_i64() == Some(0),
        "{prop}: lag {lag}"
    );
    let lufs = mastered["movies"][0]["integrated_lufs"]
        .as_f64()
        .expect("integrated lufs");
    assert!(
        (lufs - (-16.0)).abs() <= 1.0,
        "P-BB-14-7: integrated lufs {lufs}"
    );
    let tp = mastered["movies"][0]["true_peak_dbtp"]
        .as_f64()
        .expect("true peak");
    assert!((-25.0..=-1.0).contains(&tp), "P-BB-14-7: true peak {tp}");
    let gain = opt_f64(&mastered["movies"][0], "master_gain_db").unwrap_or(0.0);
    assert!((1.0..=7.0).contains(&gain), "P-BB-14-7: master gain {gain}");
    let movie_audio = Path::new(mastered["directory"].as_str().unwrap()).join("sdr.mp4");
    assert_mp4_layout(&movie_audio, 32, 24, 12, 24, 1);
    assert_eq!(
        fs::read(sb.path("reel/audio.mp4")).unwrap(),
        fs::read(&movie_audio).unwrap()
    );
    let inspect_audio = ok(
        &sb,
        &[
            "edit",
            "inspect",
            "--project",
            "reel",
            "--audio",
            "audio.mp4",
        ],
        prop,
    );
    assert_eq!(inspect_audio["samples"].as_u64(), Some(24_000));
    assert_eq!(inspect_audio["source_channels"].as_u64(), Some(2));
    let file_lufs = opt_f64(&inspect_audio["meter"], "lufs").expect("file lufs");
    assert!(
        (file_lufs - (-16.0)).abs() <= 1.5,
        "P-BB-14-7: inspected lufs {file_lufs}"
    );
    let file_tp = opt_f64(&inspect_audio["meter"], "true_peak_dbtp").expect("file true peak");
    assert!((-25.0..=-1.0).contains(&file_tp));
    let verify = ok(
        &sb,
        &["edit", "verify", "--project", "reel", "--stems"],
        prop,
    );
    assert_eq!(verify["revision"].as_u64(), Some(1));
    assert_eq!(verify["movies"][0]["frames"].as_u64(), Some(12));
    assert_eq!(verify["movies"][0]["samples"].as_u64(), Some(24_000));
    let verify_lag = &verify["movies"][0]["lag_samples"];
    assert!(
        verify_lag.is_null() || verify_lag.as_i64() == Some(0),
        "{prop}: verify lag {verify_lag}"
    );
    let stems = verify["stems"].as_array().expect("verify stems");
    assert_eq!(stems.len(), 1);
    assert_eq!(stems[0]["id"].as_str(), Some("track"));
    assert_eq!(stems[0]["role"].as_str(), Some("music"));
    let stem_lufs = opt_f64(&stems[0], "lufs").expect("stem lufs");
    assert!(
        (stem_lufs - (-20.0)).abs() <= 1.5,
        "P-BB-14-7: pre-master stem lufs {stem_lufs}"
    );
    let mix = ok(
        &sb,
        &["edit", "inspect", "--project", "reel", "--mix"],
        prop,
    );
    assert_eq!(mix["stems"].as_array().map(Vec::len), Some(1));
    assert_eq!(mix["stems"][0]["id"].as_str(), Some("track"));
    assert_eq!(opt_f64(&mix["mastering"], "loudness_lufs"), Some(-16.0));
    assert_eq!(opt_f64(&mix["mastering"], "true_peak_dbtp"), Some(-1.5));

    let sheet = ok(
        &sb,
        &[
            "edit",
            "sheet",
            "--project",
            "reel",
            "--out",
            "reel/sheet.png",
        ],
        prop,
    );
    assert_eq!(sheet["revision"].as_u64(), Some(1));
    assert_eq!(sheet["out"].as_str(), Some("reel/sheet.png"));
    assert_eq!(sheet["seam_strips"], verify["cuts"]);
    let contact = Path::new(sheet["contact"].as_str().unwrap());
    assert!(contact.is_file());
    let evidence = Path::new(sheet["evidence"].as_str().unwrap());
    let sheets_doc: Value = serde_json::from_slice(&fs::read(evidence).unwrap()).unwrap();
    assert_eq!(sheets_doc["frames"].as_u64(), Some(12));
    assert_eq!(sheets_doc["contact"]["file"].as_str(), Some("contact.png"));
    let out_sheet = sb.path("reel/sheet.png");
    let original = read_image(contact).unwrap();
    let copied = read_image(&out_sheet).unwrap();
    assert_eq!(
        (copied.width, copied.height),
        (original.width, original.height)
    );
    assert_eq!(fs::read(contact).unwrap(), fs::read(&out_sheet).unwrap());
    assert!(copied.non_black_frac > 0.0);
}

/// P-BB-14-8: rational rate and hold frame arithmetic survive into the MP4 sample
/// tables, and conform replacement is revision-gated and undoable.
#[test]
fn p_bb_14_8_conform_hold_rate_rev() {
    let prop = "P-BB-14-8";
    if require_edit_lib(prop).is_none() {
        return;
    }
    let sb = Sandbox::new("t14-hold").unwrap();
    let root = sb.path("reel");
    fs::create_dir_all(root.join("frames")).unwrap();
    write_test_png(&root.join("frames/f_000.png"), 32, 24, [200, 100, 60, 255]);
    write_test_png(&root.join("frames/f_001.png"), 32, 24, [60, 100, 200, 255]);
    write_test_png(&root.join("frames/f_002.png"), 32, 24, [100, 200, 60, 255]);
    let first = ok(
        &sb,
        &[
            "edit",
            "conform",
            "--project",
            "reel",
            "--images",
            "frames/*.png",
            "--fps",
            "24",
            "--size",
            "32x24",
            "--gpu",
            "false",
        ],
        prop,
    );
    assert_eq!(first["revision"].as_u64(), Some(0));
    let held = ok(
        &sb,
        &[
            "edit",
            "conform",
            "--project",
            "reel",
            "--images",
            "frames/*.png",
            "--rate",
            "30000/1001",
            "--hold",
            "1",
            "--size",
            "32x24",
            "--rev",
            "0",
            "--gpu",
            "false",
            "--out",
            "reel/hold.mp4",
        ],
        prop,
    );
    assert_eq!(held["revision"].as_u64(), Some(1));
    assert_eq!(held["movies"][0]["frames"].as_u64(), Some(4));
    assert_eq!(held["movies"][0]["samples"].as_u64(), Some(6406));
    let movie = Path::new(held["directory"].as_str().unwrap()).join("sdr.mp4");
    assert_mp4_layout(&movie, 32, 24, 4, 30_000, 1001);
    let summary = ok(&sb, &["edit", "summary", "--project", "reel"], prop);
    assert_eq!(summary["revision"].as_u64(), Some(1));
    assert_eq!(summary["undo"].as_u64(), Some(0));
    let undo = ok(
        &sb,
        &[
            "edit",
            "undo",
            "--project",
            "reel",
            "--rev",
            "1",
            "--id",
            "undo-conform",
        ],
        prop,
    );
    assert_eq!(undo["revision"].as_u64(), Some(2));
    let view = ok(&sb, &["edit", "get", "--project", "reel"], prop);
    assert_eq!(view["end"].as_u64(), Some(3));
    assert_eq!(view["rate"], json!([24, 1]));
    fail(
        &sb,
        &[
            "edit",
            "conform",
            "--project",
            "reel",
            "--images",
            "frames/*.png",
            "--rate",
            "30000/1001",
            "--hold",
            "2",
            "--size",
            "32x24",
            "--rev",
            "0",
            "--gpu",
            "false",
        ],
        prop,
        5,
        "INVALID_STATE",
    );
}

// ---------------------------------------------------------------------------
// P-BB-14-9: EXR frame ingest, lossless plate export and conform.
// ---------------------------------------------------------------------------

/// P-BB-14-9: EXR raster frames are sealed at init, exported as linear HALF plates
/// with exact channel values even after the originals change, and conform to MP4.
#[test]
fn p_bb_14_9_exr_ingest_export_conform() {
    let prop = "P-BB-14-9";
    let edit_lib = require_edit_lib(prop);
    let sb = Sandbox::new("t14-exr").unwrap();
    let root = sb.path("p");
    write_plate_exr(&root.join("exr/e0.exr"), 16, 12, [0.25, 0.5, 0.75]);
    write_plate_exr(&root.join("exr/e1.exr"), 16, 12, [0.5, 0.25, 0.125]);
    let timeline = json!({
        "schema": "baku.edit/1",
        "rate": [24, 1],
        "canvas": [16, 12],
        "shots": {
            "exr": {
                "pick": "a",
                "takes": {
                    "a": {
                        "available": [0, 2],
                        "source": {"kind": "raster", "path": ["exr/e0.exr", "exr/e1.exr"], "first": 0},
                        "events": [{"id": "hit", "kind": "contact", "source_frame": 0, "sample_offset": 12}]
                    }
                }
            }
        },
        "clips": [{"id": "c", "shot": "exr", "at": [0, 2]}]
    });
    let init = init_project(&sb, "p", &timeline, prop);
    assert_eq!(init["revision"].as_u64(), Some(0));
    let take = ok(
        &sb,
        &[
            "edit",
            "export",
            "--project",
            "p",
            "--out",
            "take",
            "--rev",
            "0",
        ],
        prop,
    );
    assert_eq!(take["frames"].as_u64(), Some(2));
    assert_eq!(take["clips"].as_u64(), Some(1));
    assert_eq!(take["rate"], json!([24, 1]));
    let take_dir = sb.path("take");
    let take_doc: Value =
        serde_json::from_slice(&fs::read(take_dir.join("take.json")).unwrap()).unwrap();
    assert_eq!(take_doc["schema"].as_str(), Some("baku.take/1"));
    assert_eq!(take_doc["size"], json!([16, 12]));
    assert_eq!(take_doc["available"], json!([0, 2]));
    assert_eq!(take_doc["frame_origin"].as_i64(), Some(0));
    assert_eq!(
        take_doc["passes"]["plate"]["files"],
        json!(["shot-0/0.exr", "shot-0/1.exr"])
    );
    assert_eq!(take_doc["events"].as_array().map(Vec::len), Some(1));
    assert_eq!(take_doc["events"][0]["id"].as_str(), Some("hit"));
    assert_eq!(take_doc["events"][0]["kind"].as_str(), Some("contact"));
    assert_eq!(take_doc["events"][0]["source_frame"].as_i64(), Some(0));
    assert_eq!(take_doc["events"][0]["sample_offset"].as_i64(), Some(12));
    assert_eq!(take_doc["events"][0]["meta"]["event"].as_str(), Some("hit"));
    assert_eq!(take_doc["events"][0]["meta"]["clip"].as_str(), Some("c"));
    assert_eq!(
        take_doc["events"][0]["meta"]["source_frame"].as_i64(),
        Some(0)
    );
    let sources: Value =
        serde_json::from_slice(&fs::read(take_dir.join("sources.json")).unwrap()).unwrap();
    assert_eq!(sources["shots"]["shot-0"]["shot"].as_str(), Some("exr"));
    assert_eq!(
        sources["shots"]["shot-0"]["manifest"].as_str(),
        Some("shot-0/take.json")
    );
    for (idx, want) in [(0usize, [0.25f64, 0.5, 0.75]), (1usize, [0.5, 0.25, 0.125])] {
        let plate = take_dir.join(format!("shot-0/{idx}.exr"));
        let info = read_exr(&plate).unwrap();
        assert_eq!((info.width, info.height), (16, 12));
        assert!(info.layer_count >= 1);
        for (ch, value) in ["R", "G", "B"].iter().zip(want) {
            let got = exr_channel_mean(&plate, ch);
            assert!(
                (got - value).abs() < 0.01,
                "P-BB-14-9: plate {idx} {ch} mean {got} != {value}"
            );
        }
    }
    write_plate_exr(&root.join("exr/e0.exr"), 16, 12, [0.0, 0.0, 0.0]);
    ok(
        &sb,
        &[
            "edit",
            "export",
            "--project",
            "p",
            "--out",
            "take2",
            "--rev",
            "0",
        ],
        prop,
    );
    let again = sb.path("take2/shot-0/0.exr");
    assert!(
        (exr_channel_mean(&again, "R") - 0.25).abs() < 0.01,
        "P-BB-14-9: sealed EXR bytes changed after source edit"
    );

    if edit_lib.is_some() {
        let pe = sb.path("pe");
        write_plate_exr(&pe.join("exr/0.exr"), 16, 12, [0.5, 0.25, 0.1]);
        write_plate_exr(&pe.join("exr/1.exr"), 16, 12, [0.2, 0.4, 0.6]);
        let conformed = ok(
            &sb,
            &[
                "edit",
                "conform",
                "--project",
                "pe",
                "--images",
                "exr/*.exr",
                "--fps",
                "24",
                "--size",
                "16x12",
                "--gpu",
                "false",
                "--out",
                "pe/exr.mp4",
            ],
            prop,
        );
        assert_eq!(conformed["revision"].as_u64(), Some(0));
        assert_eq!(conformed["movies"][0]["frames"].as_u64(), Some(2));
        assert_eq!(conformed["movies"][0]["samples"].as_u64(), Some(4000));
        assert_eq!(conformed["movies"][0]["black_frames"].as_u64(), Some(0));
        let movie = Path::new(conformed["directory"].as_str().unwrap()).join("sdr.mp4");
        assert_mp4_layout(&movie, 16, 12, 2, 24, 1);
        let verify = ok(&sb, &["edit", "verify", "--project", "pe"], prop);
        assert_eq!(verify["movies"][0]["frames"].as_u64(), Some(2));
        assert_eq!(verify["movies"][0]["black_frames"].as_u64(), Some(0));
    }
}

// ---------------------------------------------------------------------------
// P-BB-14-10: Missing media, traversal/symlinks, corrupt inputs, relative lib.
// ---------------------------------------------------------------------------

/// P-BB-14-10: conform rejects missing globs, traversal, symlink escapes, corrupt
/// raster inputs and bad BAKU_EDIT_LIB_DIR values without publishing a master.
#[test]
fn p_bb_14_10_edit_rejects_corrupt_missing_and_relative_lib() {
    let prop = "P-BB-14-10";
    let sb = Sandbox::new("t14-bad").unwrap();
    fail(
        &sb,
        &[
            "edit",
            "conform",
            "--project",
            "miss",
            "--images",
            "nope/*.png",
            "--size",
            "16x16",
            "--gpu",
            "false",
        ],
        prop,
        5,
        "INVALID_STATE",
    );
    assert!(!sb.path("miss/project.json").exists());
    let err = fail(
        &sb,
        &[
            "edit",
            "conform",
            "--project",
            "trav",
            "--images",
            "../secret/*.png",
            "--size",
            "16x16",
            "--gpu",
            "false",
        ],
        prop,
        5,
        "INVALID_STATE",
    );
    assert!(
        err["error"]["message"]
            .as_str()
            .is_some_and(|m| m.contains("project-relative")),
        "{prop}: traversal error must name project-relative paths"
    );
    assert!(!sb.path("trav/project.json").exists());

    fs::create_dir_all(sb.path("outside")).unwrap();
    write_test_png(&sb.path("outside/leak.png"), 16, 12, [200, 10, 10, 255]);
    fs::create_dir_all(sb.path("sym")).unwrap();
    std::os::unix::fs::symlink(sb.path("outside"), sb.path("sym/frames")).unwrap();
    let err = fail(
        &sb,
        &[
            "edit",
            "conform",
            "--project",
            "sym",
            "--images",
            "frames/*.png",
            "--size",
            "16x12",
            "--gpu",
            "false",
        ],
        prop,
        5,
        "INVALID_STATE",
    );
    assert!(
        err["error"]["message"]
            .as_str()
            .is_some_and(|m| m.contains("outside project")),
        "{prop}: symlink escape must fail outside project"
    );
    assert!(!sb.path("sym/masters/current.json").exists());

    let bad_png = sb.path("badpng");
    fs::create_dir_all(&bad_png).unwrap();
    fs::write(bad_png.join("bad.png"), b"this is not a PNG").unwrap();
    let bad_timeline = json!({
        "schema": "baku.edit/1", "rate": [24, 1], "canvas": [16, 12],
        "shots": {"s": {"pick": "a", "takes": {"a": {
            "available": [0, 1],
            "source": {"kind": "raster", "path": "bad.png", "first": 0}
        }}}},
        "clips": [{"id": "c", "shot": "s", "at": [0, 1]}]
    });
    let text = bad_timeline.to_string();
    fail(
        &sb,
        &[
            "edit",
            "init",
            "--project",
            "badpng",
            "--timeline",
            text.as_str(),
        ],
        prop,
        5,
        "INVALID_STATE",
    );
    assert!(!bad_png.join("project.json").exists());

    let bad_exr = sb.path("badexr");
    fs::create_dir_all(bad_exr.join("exr")).unwrap();
    fs::write(bad_exr.join("exr/bad.exr"), b"\x76\x2f\x31\x01truncated").unwrap();
    let exr_timeline = json!({
        "schema": "baku.edit/1", "rate": [24, 1], "canvas": [16, 12],
        "shots": {"s": {"pick": "a", "takes": {"a": {
            "available": [0, 1],
            "source": {"kind": "raster", "path": "exr/bad.exr", "first": 0}
        }}}},
        "clips": [{"id": "c", "shot": "s", "at": [0, 1]}]
    });
    let text = exr_timeline.to_string();
    fail(
        &sb,
        &[
            "edit",
            "init",
            "--project",
            "badexr",
            "--timeline",
            text.as_str(),
        ],
        prop,
        5,
        "INVALID_STATE",
    );
    assert!(!bad_exr.join("project.json").exists());

    let proj = sb.path("corrupt");
    fs::create_dir_all(&proj).unwrap();
    init_project(&sb, "corrupt", &timeline_24(), prop);
    let pick_b = json!([{"op": "take.pick", "shot": "s", "take": "b"}]).to_string();
    ok(
        &sb,
        &[
            "edit",
            "apply",
            "--project",
            "corrupt",
            "--rev",
            "0",
            "--id",
            "a1",
            "--ops",
            pick_b.as_str(),
        ],
        prop,
    );
    let good_head = fs::read(proj.join("project.json")).unwrap();
    fs::write(proj.join("project.json"), b"{not json").unwrap();
    fail(
        &sb,
        &["edit", "summary", "--project", "corrupt"],
        prop,
        5,
        "INVALID_STATE",
    );
    fs::write(proj.join("project.json"), &good_head).unwrap();
    let repaired = ok(&sb, &["edit", "summary", "--project", "corrupt"], prop);
    assert_eq!(repaired["revision"].as_u64(), Some(1));
    fs::write(proj.join("history/revisions/1.json"), b"{}").unwrap();
    fail(
        &sb,
        &["edit", "summary", "--project", "corrupt"],
        prop,
        5,
        "INVALID_STATE",
    );

    let librel = sb.path("librel");
    fs::create_dir_all(librel.join("frames")).unwrap();
    write_test_png(&librel.join("frames/f.png"), 16, 12, [100, 50, 150, 255]);
    let conform_args = [
        "edit",
        "conform",
        "--project",
        "librel",
        "--images",
        "frames/*.png",
        "--size",
        "16x12",
        "--gpu",
        "false",
    ];
    let rel = sb
        .ba_env(
            &conform_args,
            &[("BAKU_EDIT_LIB_DIR", Some("relative/lib"))],
        )
        .unwrap();
    rel.assert_exit(prop, 5);
    rel.assert_no_panic(prop);
    let rel_err = rel.err_json().unwrap();
    assert_eq!(rel_err["error"]["code"].as_str(), Some("INVALID_STATE"));
    assert!(
        rel_err["error"]["message"]
            .as_str()
            .is_some_and(|m| m.contains("BAKU_EDIT_LIB_DIR must be absolute")),
        "{prop}: relative edit lib error: {}",
        rel.stderr.trim()
    );
    assert!(!librel.join("masters/current.json").exists());
    let abs_missing = sb
        .ba_env(
            &conform_args,
            &[("BAKU_EDIT_LIB_DIR", Some("/nonexistent/ba-tear-edit-lib"))],
        )
        .unwrap();
    abs_missing.assert_exit(prop, 5);
    let abs_err = abs_missing.err_json().unwrap();
    assert_eq!(abs_err["error"]["code"].as_str(), Some("INVALID_STATE"));
    assert!(
        abs_err["error"]["message"]
            .as_str()
            .is_some_and(|m| m.contains("Cannot load Baku Edit movie codecs")),
        "{prop}: missing edit lib error: {}",
        abs_missing.stderr.trim()
    );
    assert!(!librel.join("masters/current.json").exists());
}

// ---------------------------------------------------------------------------
// P-BB-14-11: Multi-stem roles, fades, ducking, mastering and WAV exports.
// ---------------------------------------------------------------------------

/// P-BB-14-11: multi-stem project with dialogue/music roles, fades, voice ducking,
/// mastering targets, mix meters and aligned PCM24 stem exports.
#[test]
fn p_bb_14_11_multistem_audio_mix_export() {
    let prop = "P-BB-14-11";
    let sb = Sandbox::new("t14-mix").unwrap();
    let root = sb.path("mix");
    fs::create_dir_all(&root).unwrap();
    write_test_wav(&root.join("vo.wav"), 1000.0, 0.1);
    write_test_wav(&root.join("bed.wav"), 220.0, 0.3);
    init_project(&sb, "mix", &timeline_24(), prop);
    let r1 = ok(
        &sb,
        &[
            "edit",
            "stem",
            "set",
            "--project",
            "mix",
            "--id",
            "vo",
            "--role",
            "dialogue",
            "--source",
            "vo.wav",
            "--at",
            "0",
            "--gain-db",
            "0",
            "--fade-in-ms",
            "10",
            "--fade-out-ms",
            "10",
        ],
        prop,
    );
    assert_eq!(r1["revision"].as_u64(), Some(1));
    let r2 = ok(
        &sb,
        &[
            "edit",
            "stem",
            "set",
            "--project",
            "mix",
            "--id",
            "bed",
            "--role",
            "music",
            "--source",
            "bed.wav",
            "--gain-db",
            "-6",
            "--fade-in-ms",
            "5",
            "--fade-out-ms",
            "5",
            "--duck-by",
            "vo",
            "--duck-db",
            "-12",
        ],
        prop,
    );
    assert_eq!(r2["revision"].as_u64(), Some(2));
    let r3 = ok(
        &sb,
        &[
            "edit",
            "master",
            "--project",
            "mix",
            "--lufs",
            "-16",
            "--true-peak",
            "-1.5",
        ],
        prop,
    );
    assert_eq!(r3["revision"].as_u64(), Some(3));
    let mix = ok(&sb, &["edit", "inspect", "--project", "mix", "--mix"], prop);
    assert_eq!(mix["revision"].as_u64(), Some(3));
    assert_eq!(opt_f64(&mix["mastering"], "loudness_lufs"), Some(-16.0));
    assert_eq!(opt_f64(&mix["mastering"], "true_peak_dbtp"), Some(-1.5));
    let stems = mix["stems"].as_array().expect("mix stems");
    assert_eq!(stems.len(), 2);
    assert_eq!(stems[0]["id"].as_str(), Some("bed"));
    assert_eq!(stems[0]["role"].as_str(), Some("music"));
    assert_eq!(opt_f64(&stems[0], "gain_db"), Some(-6.0));
    assert_eq!(stems[0]["fade_in_ms"].as_u64(), Some(5));
    assert_eq!(stems[0]["duck"]["key"].as_str(), Some("vo"));
    assert_eq!(opt_f64(&stems[0]["duck"], "duck_db"), Some(-12.0));
    assert_eq!(stems[1]["id"].as_str(), Some("vo"));
    assert_eq!(stems[1]["role"].as_str(), Some("dialogue"));
    assert_eq!(stems[1]["fade_in_ms"].as_u64(), Some(10));
    assert_eq!(stems[1]["fade_out_ms"].as_u64(), Some(10));

    let meter = ok(
        &sb,
        &["edit", "inspect", "--project", "mix", "--mix", "--meter"],
        prop,
    );
    assert_eq!(meter["revision"].as_u64(), Some(3));
    assert_eq!(meter["sample_rate"].as_u64(), Some(48_000));
    let rows = meter["stems"].as_array().expect("meter stems");
    assert_eq!(rows.len(), 2);
    assert_eq!(rows[0]["id"].as_str(), Some("bed"));
    assert_eq!(rows[1]["id"].as_str(), Some("vo"));
    assert_eq!(rows[1]["start_sample"].as_u64(), Some(0));
    assert_eq!(rows[1]["end_sample"].as_u64(), Some(48_000));
    assert_eq!(rows[1]["active_samples"].as_u64(), Some(48_000));
    assert_eq!(rows[1]["clipped_samples"].as_u64(), Some(0));
    let vo_peak = opt_f64(&rows[1], "peak_dbfs").expect("vo peak");
    assert!((vo_peak - (-20.0)).abs() < 0.2, "vo peak {vo_peak}");
    let vo_rms = opt_f64(&rows[1], "rms_dbfs").expect("vo rms");
    assert!((vo_rms - (-23.01)).abs() < 0.25, "vo rms {vo_rms}");
    let vo_lufs = opt_f64(&rows[1], "lufs").expect("vo lufs");
    assert!((-21.0..=-19.0).contains(&vo_lufs), "vo lufs {vo_lufs}");
    let bed_lufs = opt_f64(&rows[0], "lufs").expect("bed lufs");
    assert!(bed_lufs < vo_lufs - 5.0, "bed must sit below dialogue");

    let audio = ok(
        &sb,
        &[
            "edit",
            "export",
            "--project",
            "mix",
            "--out",
            "audio",
            "--audio-only",
        ],
        prop,
    );
    assert_eq!(audio["schema"].as_str(), Some("baku.audio/1"));
    assert_eq!(audio["revision"].as_u64(), Some(3));
    assert_eq!(audio["rate"], json!([24, 1]));
    assert_eq!(audio["frames"].as_u64(), Some(24));
    assert_eq!(audio["path"].as_str(), Some("audio"));
    assert_eq!(audio["manifest"].as_str(), Some("audio/audio.json"));
    let entries = audio["audio"].as_array().expect("audio entries");
    assert_eq!(entries.len(), 2);
    let expectations = [
        ("bed", "music", "stem-0.wav"),
        ("vo", "dialogue", "stem-1.wav"),
    ];
    for (i, (id, role, file)) in expectations.iter().enumerate() {
        let e = &entries[i];
        assert_eq!(e["id"].as_str(), Some(*id));
        assert_eq!(e["path"].as_str(), Some(*file));
        assert_eq!(e["role"].as_str(), Some(*role));
        assert_eq!(e["sample_rate"].as_u64(), Some(48_000));
        assert_eq!(e["channels"].as_u64(), Some(2));
        assert_eq!(e["codec"].as_str(), Some("pcm_s24le"));
        assert_eq!(e["samples"].as_u64(), Some(48_000));
        assert_eq!(e["start_offset_samples"].as_u64(), Some(0));
        let path = sb.path(format!("audio/{file}"));
        let sha = file_sha256(&path).unwrap();
        assert_eq!(e["sha256"].as_str(), Some(sha.as_str()));
        let info = read_wav(&path).unwrap();
        assert_eq!(info.sample_rate, 48_000);
        assert_eq!(info.channels, 2);
        assert_eq!(info.bits_per_sample, 24);
        assert_eq!(info.frames, 48_000);
        assert_eq!(info.nan_count, 0);
    }
    let manifest: Value =
        serde_json::from_slice(&fs::read(sb.path("audio/audio.json")).unwrap()).unwrap();
    assert_eq!(manifest["schema"].as_str(), Some("baku.audio/1"));
    assert_eq!(manifest["audio"], audio["audio"]);

    let (rate_vo, pcm_vo) = read_wav_pcm24_stereo(&sb.path("audio/stem-1.wav"));
    assert_eq!(rate_vo, 48_000);
    assert_eq!(pcm_vo.len(), 96_000);
    let (vo_steady, _) = window_peak_rms(&pcm_vo, 12_000, 36_000);
    assert!(
        (vo_steady - 0.1).abs() < 0.004,
        "vo steady peak {vo_steady}"
    );
    let (rate_bed, pcm_bed) = read_wav_pcm24_stereo(&sb.path("audio/stem-0.wav"));
    assert_eq!(rate_bed, 48_000);
    let bed_expected = 0.3 * 10f64.powf(-6.0 / 20.0) * 10f64.powf(-12.0 / 20.0);
    let (bed_steady, _) = window_peak_rms(&pcm_bed, 12_000, 36_000);
    assert!(
        (bed_steady - bed_expected).abs() < 0.005,
        "bed ducked steady peak {bed_steady} != {bed_expected}"
    );
    let (bed_whole, _) = window_peak_rms(&pcm_bed, 0, 48_000);
    assert!(
        bed_whole > bed_steady * 1.5,
        "duck attack transient should leave a visible pre-duck peak"
    );
    let pairs_vo = pcm_vo.as_chunks::<2>().0;
    assert!(pairs_vo[0][0].abs() < 2.0 / 8_388_608.0);
    assert!(pairs_vo[pairs_vo.len() - 1][0].abs() < 2.0 / 8_388_608.0);

    let full = ok(
        &sb,
        &["edit", "export", "--project", "mix", "--out", "full"],
        prop,
    );
    let take: Value =
        serde_json::from_slice(&fs::read(sb.path("full/take.json")).unwrap()).unwrap();
    assert_eq!(take["audio"], audio["audio"]);
    assert_eq!(full["frames"].as_u64(), Some(24));
    for file in ["stem-0.wav", "stem-1.wav"] {
        assert_eq!(
            fs::read(sb.path(format!("full/{file}"))).unwrap(),
            fs::read(sb.path(format!("audio/{file}"))).unwrap(),
            "P-BB-14-11: take stem {file} must equal audio-only export"
        );
    }
    let only_vo = ok(
        &sb,
        &[
            "edit",
            "export",
            "--project",
            "mix",
            "--out",
            "onlyvo",
            "--audio-only",
            "--stem",
            "vo",
        ],
        prop,
    );
    let only_entries = only_vo["audio"].as_array().unwrap();
    assert_eq!(only_entries.len(), 1);
    assert_eq!(only_entries[0]["id"].as_str(), Some("vo"));
    assert_eq!(only_entries[0]["path"].as_str(), Some("stem-1.wav"));
    let mut names: Vec<String> = fs::read_dir(sb.path("onlyvo"))
        .unwrap()
        .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
        .collect();
    names.sort();
    assert_eq!(names, ["audio.json", "stem-1.wav"]);
    assert_eq!(
        fs::read(sb.path("onlyvo/stem-1.wav")).unwrap(),
        fs::read(sb.path("audio/stem-1.wav")).unwrap()
    );
    fail(
        &sb,
        &[
            "edit",
            "export",
            "--project",
            "mix",
            "--out",
            "ghost",
            "--audio-only",
            "--stem",
            "nope",
        ],
        prop,
        5,
        "INVALID_STATE",
    );
    assert!(!sb.path("ghost").exists());
    fail(
        &sb,
        &[
            "edit",
            "export",
            "--project",
            "mix",
            "--out",
            "dup",
            "--audio-only",
            "--stems",
            "vo,vo",
        ],
        prop,
        5,
        "INVALID_STATE",
    );
    assert!(!sb.path("dup").exists());
    let inspect_vo = ok(
        &sb,
        &[
            "edit",
            "inspect",
            "--project",
            "onlyvo",
            "--audio",
            "stem-1.wav",
        ],
        prop,
    );
    assert_eq!(inspect_vo["wav"].as_str(), Some("stem-1.wav"));
    assert_eq!(inspect_vo["samples"].as_u64(), Some(48_000));
    let file_lufs = opt_f64(&inspect_vo["meter"], "lufs").expect("vo file lufs");
    assert!(
        (file_lufs - vo_lufs).abs() < 0.05,
        "P-BB-14-11: exported stem lufs {file_lufs} != meter {vo_lufs}"
    );
    let removed = ok(
        &sb,
        &["edit", "stem", "remove", "--project", "mix", "--id", "bed"],
        prop,
    );
    assert_eq!(removed["revision"].as_u64(), Some(4));
    let mix = ok(&sb, &["edit", "inspect", "--project", "mix", "--mix"], prop);
    assert_eq!(mix["revision"].as_u64(), Some(4));
    assert_eq!(mix["stems"].as_array().map(Vec::len), Some(1));
    assert_eq!(mix["stems"][0]["id"].as_str(), Some("vo"));
}

// ---------------------------------------------------------------------------
// P-BB-14-12 / P-BB-14-13: GPU compositor and encode parity (ignored, GPU only).
// ---------------------------------------------------------------------------

/// P-BB-14-12: GPU-composited export plates match the CPU compositor across grade,
/// transition and overlay on tiny canvases.
#[test]
#[ignore = "gpu"]
fn gpu_p_bb_14_12_compositor_export_parity() {
    let prop = "P-BB-14-12";
    require_gpu(prop);
    let sb = Sandbox::new_gpu("t14-gpu-export").unwrap();
    let root = sb.path("p");
    fs::create_dir_all(&root).unwrap();
    write_test_png(&root.join("card.png"), 12, 12, [255, 240, 200, 255]);
    let timeline = json!({
        "schema": "baku.edit/1",
        "rate": [24, 1],
        "canvas": [34, 26],
        "grade": {"exposure_milli_ev": 300},
        "shots": {
            "a": {"pick": "v", "takes": {"v": {"available": [0, 8], "source": {"kind": "solid", "rgb": [180, 40, 30]}}}},
            "b": {"pick": "v", "takes": {"v": {"available": [0, 8], "source": {"kind": "solid", "rgb": [20, 160, 90]}}}}
        },
        "clips": [
            {"id": "c1", "shot": "a", "at": [0, 4]},
            {"id": "c2", "shot": "b", "at": [4, 8], "source_in": 1, "transition": {"kind": "dissolve", "left": 1, "right": 1}}
        ],
        "overlays": [
            {"id": "ov", "path": "card.png", "at": [2, 6], "fade_in": 1, "fade_out": 1, "z": 1}
        ]
    });
    init_project(&sb, "p", &timeline, prop);
    ok(
        &sb,
        &[
            "edit",
            "export",
            "--project",
            "p",
            "--out",
            "cpu",
            "--gpu",
            "false",
        ],
        prop,
    );
    ok(
        &sb,
        &[
            "edit",
            "export",
            "--project",
            "p",
            "--out",
            "gpu",
            "--gpu",
            "true",
        ],
        prop,
    );
    let cpu_doc: Value =
        serde_json::from_slice(&fs::read(sb.path("cpu/take.json")).unwrap()).unwrap();
    let gpu_doc: Value =
        serde_json::from_slice(&fs::read(sb.path("gpu/take.json")).unwrap()).unwrap();
    assert_eq!(cpu_doc["passes"], gpu_doc["passes"]);
    let files = cpu_doc["passes"]["plate"]["files"]
        .as_array()
        .expect("plate files");
    assert_eq!(files.len(), 8);
    for file in files {
        let name = file.as_str().unwrap();
        let a = read_exr(&sb.path(format!("cpu/{name}"))).unwrap();
        let b = read_exr(&sb.path(format!("gpu/{name}"))).unwrap();
        assert_eq!((a.width, a.height), (b.width, b.height));
        assert_eq!(a.channels.len(), b.channels.len());
        for (ch, stats_a) in &a.channels {
            let stats_b = b
                .channels
                .get(ch)
                .unwrap_or_else(|| panic!("{prop}: GPU plate missing channel {ch}"));
            assert_eq!(stats_a.samples.len(), stats_b.samples.len());
            let mut max_diff = 0.0f32;
            for (x, y) in stats_a.samples.iter().zip(&stats_b.samples) {
                max_diff = max_diff.max((x - y).abs());
            }
            assert!(
                max_diff <= 0.01,
                "{prop}: {name} channel {ch} max diff {max_diff}"
            );
        }
    }
}

/// P-BB-14-13: GPU-enabled conform produces the same MP4 layout, sample clock,
/// loudness target and true-peak ceiling as the CPU path.
#[test]
#[ignore = "gpu"]
fn gpu_p_bb_14_13_conform_encode_parity() {
    let prop = "P-BB-14-13";
    require_gpu(prop);
    if require_edit_lib(prop).is_none() {
        return;
    }
    let sb = Sandbox::new_gpu("t14-gpu-conform").unwrap();
    fs::create_dir_all(sb.path("frames")).unwrap();
    let palette = [[210, 80, 40, 255], [40, 180, 90, 255], [50, 90, 210, 255]];
    for i in 0..12usize {
        write_test_png(
            &sb.path(format!("frames/f{i:02}.png")),
            32,
            24,
            palette[i % palette.len()],
        );
    }
    write_sine_wav(&sb.path("tone.wav"), 1000.0, 48_000, 1, 1.0, 0.1).unwrap();
    let mut outcomes = Vec::new();
    for (project, gpu) in [("cpu", "false"), ("gpu", "true")] {
        let result = ok(
            &sb,
            &[
                "edit",
                "conform",
                "--project",
                project,
                "--images",
                "frames/*.png",
                "--fps",
                "24",
                "--size",
                "32x24",
                "--audio",
                "tone.wav",
                "--lufs",
                "-16",
                "--true-peak",
                "-1.5",
                "--gpu",
                gpu,
            ],
            prop,
        );
        let movie = Path::new(result["directory"].as_str().unwrap()).join("sdr.mp4");
        assert_mp4_layout(&movie, 32, 24, 12, 24, 1);
        assert_eq!(result["movies"][0]["frames"].as_u64(), Some(12));
        assert_eq!(result["movies"][0]["samples"].as_u64(), Some(24_000));
        let lufs = result["movies"][0]["integrated_lufs"]
            .as_f64()
            .expect("lufs");
        assert!((lufs - (-16.0)).abs() <= 1.0);
        outcomes.push((
            result["movies"][0]["frames"].clone(),
            result["movies"][0]["samples"].clone(),
        ));
    }
    assert_eq!(outcomes[0], outcomes[1]);
}
