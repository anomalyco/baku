//! M-BB-14-1: black-box model-based test for `ba edit` project editing.
//!
//! The model tracks revision numbers, the undo/redo revision pointers, named
//! snapshot bindings, the selected take, overlay geometry, stem gain/role,
//! mastering targets and the ordered delta log. Every action drives the real
//! `ba` CLI; `check` compares the CLI's summary/view/mix JSON against the model.

use ba_tear_bb::oracles::{file_sha256, read_wav, write_sine_wav, write_solid_png};
use ba_tear_bb::{AppTest, Choice, Ctx, Sandbox, gpu_enabled, test};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::fs;
use tear_host::{ErasedTest, Failure, TestInfo, g};

const PROJECT: &str = "reel";
const BUG: &str = "bb14-drop-mutation";

pub fn tests() -> Vec<Box<dyn ErasedTest>> {
    if gpu_enabled() {
        return Vec::new();
    }
    vec![test(EditModel)]
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
struct OverlayState {
    start: u32,
    end: u32,
    z: i64,
    fade_in: u32,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
struct StemState {
    role: String,
    gain_db: f32,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
struct MasterState {
    lufs: f64,
    tp: f64,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
struct Content {
    pick: String,
    overlay: Option<OverlayState>,
    stem: Option<StemState>,
    mastering: Option<MasterState>,
}

impl Default for Content {
    fn default() -> Self {
        Self {
            pick: "a".to_string(),
            overlay: None,
            stem: None,
            mastering: None,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
struct RevisionState {
    content: Content,
    undo: Option<u64>,
    redo: Option<u64>,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
struct State {
    revision: u64,
    history: Vec<RevisionState>,
    snapshots: BTreeMap<String, u64>,
}

impl Default for State {
    fn default() -> Self {
        Self {
            revision: 0,
            history: vec![RevisionState {
                content: Content::default(),
                undo: None,
                redo: None,
            }],
            snapshots: BTreeMap::new(),
        }
    }
}

impl State {
    fn current(&self) -> &RevisionState {
        &self.history[self.revision as usize]
    }

    fn push(&mut self, content: Content, undo: Option<u64>, redo: Option<u64>) {
        self.history.push(RevisionState {
            content,
            undo,
            redo,
        });
        self.revision += 1;
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "op")]
enum Op {
    Pick {
        take: String,
    },
    Overlay {
        start: i64,
        len: i64,
        z: i64,
        fade: i64,
    },
    Stem {
        role: String,
        gain: i64,
    },
    Master {
        lufs: i64,
        tp: i64,
    },
    Undo,
    Redo,
    SnapshotSave {
        name: String,
    },
    SnapshotRestore {
        name: String,
    },
    SnapshotDiff {
        name: String,
    },
    OverlayRemove,
    StalePick,
    ExportAudio {
        stem: String,
    },
}

struct App {
    sb: Sandbox,
}

struct EditModel;

fn words(parts: &[&str]) -> Vec<String> {
    parts.iter().map(|s| (*s).to_string()).collect()
}

fn run_ok(app: &App, args: &[String], label: &str) -> Result<Value, Failure> {
    let refs: Vec<&str> = args.iter().map(String::as_str).collect();
    let out = app
        .sb
        .ba(&refs)
        .map_err(|e| Failure::assert(format!("M-BB-14-1@{label}-spawn"), format!("{e:#}")))?;
    out.expect_ok(&format!("M-BB-14-1@{label}"))?;
    out.result()
        .map_err(|e| Failure::assert(format!("M-BB-14-1@{label}-json"), format!("{e:#}")))
}

fn run_invalid(app: &App, args: &[String], label: &str, needle: &str) -> Result<(), Failure> {
    let refs: Vec<&str> = args.iter().map(String::as_str).collect();
    let out = app
        .sb
        .ba(&refs)
        .map_err(|e| Failure::assert(format!("M-BB-14-1@{label}-spawn"), format!("{e:#}")))?;
    out.expect_err(&format!("M-BB-14-1@{label}"))?;
    if out.code != Some(5) {
        return Err(Failure::mismatch(
            format!("M-BB-14-1@{label}-exit"),
            5,
            out.code,
        ));
    }
    let code = out.err_code();
    if code.as_deref() != Some("INVALID_STATE") {
        return Err(Failure::mismatch(
            format!("M-BB-14-1@{label}-code"),
            "INVALID_STATE",
            code,
        ));
    }
    let message = out
        .err_json()
        .ok()
        .and_then(|v| v["error"]["message"].as_str().map(str::to_string))
        .unwrap_or_default();
    if !message.contains(needle) {
        return Err(Failure::assert(
            format!("M-BB-14-1@{label}-message"),
            format!("expected {needle:?} in error: {message}"),
        ));
    }
    Ok(())
}

fn expect_revision(result: &Value, want: u64, label: &str) -> Result<(), Failure> {
    if result["revision"].as_u64() != Some(want) {
        return Err(Failure::mismatch(
            format!("M-BB-14-1@{label}"),
            want,
            result["revision"].clone(),
        ));
    }
    Ok(())
}

fn check_mix(app: &App, content: &Content, rev: u64) -> Result<(), Failure> {
    let mix = run_ok(
        app,
        &words(&["edit", "inspect", "--project", PROJECT, "--mix"]),
        "mix",
    )?;
    if mix["revision"].as_u64() != Some(rev) {
        return Err(Failure::mismatch(
            "M-BB-14-1@mix-revision",
            rev,
            mix["revision"].clone(),
        ));
    }
    let mix_stems = mix["stems"].as_array().ok_or_else(|| {
        Failure::assert("M-BB-14-1@mix-stems", "mix response missing stems array")
    })?;
    match &content.stem {
        Some(stem) => {
            if mix_stems.len() != 1 {
                return Err(Failure::mismatch(
                    "M-BB-14-1@mix-stem-count",
                    1,
                    mix_stems.len(),
                ));
            }
            if mix_stems[0]["id"].as_str() != Some("vox") {
                return Err(Failure::mismatch(
                    "M-BB-14-1@mix-stem-id",
                    "vox",
                    mix_stems[0]["id"].clone(),
                ));
            }
            if mix_stems[0]["role"].as_str() != Some(stem.role.as_str()) {
                return Err(Failure::mismatch(
                    "M-BB-14-1@mix-stem-role",
                    stem.role.clone(),
                    mix_stems[0]["role"].clone(),
                ));
            }
            let got_gain = mix_stems[0]
                .get("gain_db")
                .and_then(Value::as_f64)
                .unwrap_or(0.0);
            if (got_gain - f64::from(stem.gain_db)).abs() > 1e-4 {
                return Err(Failure::mismatch(
                    "M-BB-14-1@stem-gain",
                    f64::from(stem.gain_db),
                    got_gain,
                ));
            }
        }
        None => {
            if !mix_stems.is_empty() {
                return Err(Failure::mismatch(
                    "M-BB-14-1@mix-stem-absent",
                    0,
                    mix_stems.len(),
                ));
            }
        }
    }
    let mastering = &mix["mastering"];
    let got_lufs = mastering.get("loudness_lufs").and_then(Value::as_f64);
    let got_tp = mastering.get("true_peak_dbtp").and_then(Value::as_f64);
    match &content.mastering {
        Some(master) => {
            if got_lufs.is_none_or(|v| (v - master.lufs).abs() > 1e-6) {
                return Err(Failure::mismatch(
                    "M-BB-14-1@mastering-lufs",
                    master.lufs,
                    json!(got_lufs),
                ));
            }
            if got_tp.is_none_or(|v| (v - master.tp).abs() > 1e-6) {
                return Err(Failure::mismatch(
                    "M-BB-14-1@mastering-tp",
                    master.tp,
                    json!(got_tp),
                ));
            }
        }
        None => {
            if got_lufs.is_some() {
                return Err(Failure::mismatch(
                    "M-BB-14-1@mastering-lufs-absent",
                    Value::Null,
                    json!(got_lufs),
                ));
            }
            if got_tp.is_some() {
                return Err(Failure::mismatch(
                    "M-BB-14-1@mastering-tp-absent",
                    Value::Null,
                    json!(got_tp),
                ));
            }
        }
    }
    Ok(())
}

fn check_view(app: &App, content: &Content, rev: u64) -> Result<(), Failure> {
    let view = run_ok(
        app,
        &words(&["edit", "get", "--project", PROJECT, "--limit", "64"]),
        "get",
    )?;
    if view["revision"].as_u64() != Some(rev) {
        return Err(Failure::mismatch(
            "M-BB-14-1@get-revision",
            rev,
            view["revision"].clone(),
        ));
    }
    if view["end"].as_u64() != Some(24) {
        return Err(Failure::mismatch(
            "M-BB-14-1@get-end",
            24,
            view["end"].clone(),
        ));
    }
    let items = view["items"]
        .as_array()
        .ok_or_else(|| Failure::assert("M-BB-14-1@get-items", "missing items array"))?;
    let clips: Vec<&Value> = items.iter().filter(|i| i["type"] == "clip").collect();
    if clips.len() != 1 {
        return Err(Failure::mismatch("M-BB-14-1@clip-count", 1, clips.len()));
    }
    if clips[0]["pick"].as_str() != Some(content.pick.as_str()) {
        return Err(Failure::mismatch(
            "M-BB-14-1@pick",
            content.pick.clone(),
            clips[0]["pick"].clone(),
        ));
    }
    let overlays: Vec<&Value> = items.iter().filter(|i| i["type"] == "overlay").collect();
    match &content.overlay {
        Some(ov) => {
            if overlays.len() != 1 {
                return Err(Failure::mismatch(
                    "M-BB-14-1@overlay-count",
                    1,
                    overlays.len(),
                ));
            }
            let got = &overlays[0]["overlay"];
            if got["id"].as_str() != Some("ov") {
                return Err(Failure::mismatch(
                    "M-BB-14-1@overlay-id",
                    "ov",
                    got["id"].clone(),
                ));
            }
            if got["at"] != json!([ov.start, ov.end]) {
                return Err(Failure::mismatch(
                    "M-BB-14-1@overlay-range",
                    json!([ov.start, ov.end]),
                    got["at"].clone(),
                ));
            }
            if got["z"].as_i64() != Some(ov.z) {
                return Err(Failure::mismatch(
                    "M-BB-14-1@overlay-z",
                    ov.z,
                    got["z"].clone(),
                ));
            }
            if got["fade_in"].as_u64() != Some(u64::from(ov.fade_in)) {
                return Err(Failure::mismatch(
                    "M-BB-14-1@overlay-fade",
                    ov.fade_in,
                    got["fade_in"].clone(),
                ));
            }
        }
        None => {
            if !overlays.is_empty() {
                return Err(Failure::mismatch(
                    "M-BB-14-1@overlay-absent",
                    0,
                    overlays.len(),
                ));
            }
        }
    }
    let stems: Vec<&Value> = items.iter().filter(|i| i["type"] == "stem").collect();
    match &content.stem {
        Some(stem) => {
            if stems.len() != 1 {
                return Err(Failure::mismatch("M-BB-14-1@stem-count", 1, stems.len()));
            }
            if stems[0]["id"].as_str() != Some("vox") {
                return Err(Failure::mismatch(
                    "M-BB-14-1@stem-id",
                    "vox",
                    stems[0]["id"].clone(),
                ));
            }
            if stems[0]["role"].as_str() != Some(stem.role.as_str()) {
                return Err(Failure::mismatch(
                    "M-BB-14-1@stem-role",
                    stem.role.clone(),
                    stems[0]["role"].clone(),
                ));
            }
            if stems[0]["samples"].as_u64() != Some(48_000) {
                return Err(Failure::mismatch(
                    "M-BB-14-1@stem-samples",
                    48_000,
                    stems[0]["samples"].clone(),
                ));
            }
        }
        None => {
            if !stems.is_empty() {
                return Err(Failure::mismatch("M-BB-14-1@stem-absent", 0, stems.len()));
            }
        }
    }
    Ok(())
}

fn check_export(app: &App, args: &[String], rev: u64, has_stem: bool) -> Result<(), Failure> {
    let out = args
        .iter()
        .position(|a| a == "--out")
        .and_then(|i| args.get(i + 1))
        .ok_or_else(|| Failure::assert("M-BB-14-1@export", "export without --out"))?
        .clone();
    let result = run_ok(app, args, "export")?;
    if result["schema"].as_str() != Some("baku.audio/1") {
        return Err(Failure::mismatch(
            "M-BB-14-1@export-schema",
            "baku.audio/1",
            result["schema"].clone(),
        ));
    }
    if result["revision"].as_u64() != Some(rev) {
        return Err(Failure::mismatch(
            "M-BB-14-1@export-revision",
            rev,
            result["revision"].clone(),
        ));
    }
    if result["frames"].as_u64() != Some(24) {
        return Err(Failure::mismatch(
            "M-BB-14-1@export-frames",
            24,
            result["frames"].clone(),
        ));
    }
    let empty = Vec::new();
    let audio = result["audio"].as_array().unwrap_or(&empty);
    let want = usize::from(has_stem);
    if audio.len() != want {
        return Err(Failure::mismatch(
            "M-BB-14-1@export-stems",
            want,
            audio.len(),
        ));
    }
    if has_stem {
        if audio[0]["id"].as_str() != Some("vox") {
            return Err(Failure::mismatch(
                "M-BB-14-1@export-stem-id",
                "vox",
                audio[0]["id"].clone(),
            ));
        }
        if audio[0]["path"].as_str() != Some("stem-0.wav") {
            return Err(Failure::mismatch(
                "M-BB-14-1@export-stem-file",
                "stem-0.wav",
                audio[0]["path"].clone(),
            ));
        }
        let file = app.sb.path(format!("{out}/stem-0.wav"));
        let info = read_wav(&file)
            .map_err(|e| Failure::assert("M-BB-14-1@export-wav", format!("{e:#}")))?;
        if info.sample_rate != 48_000 || info.channels != 2 || info.frames != 48_000 {
            return Err(Failure::assert(
                "M-BB-14-1@export-wav-format",
                format!(
                    "WAV {} Hz {} ch {} frames",
                    info.sample_rate, info.channels, info.frames
                ),
            ));
        }
        if info.peak <= 0.0 || info.nan_count != 0 {
            return Err(Failure::assert(
                "M-BB-14-1@export-wav-samples",
                format!("peak {} nan {}", info.peak, info.nan_count),
            ));
        }
        let sha = file_sha256(&file)
            .map_err(|e| Failure::assert("M-BB-14-1@export-sha", format!("{e:#}")))?;
        if audio[0]["sha256"].as_str() != Some(sha.as_str()) {
            return Err(Failure::mismatch(
                "M-BB-14-1@export-sha",
                sha,
                audio[0]["sha256"].clone(),
            ));
        }
    } else {
        let mut names: Vec<String> = fs::read_dir(app.sb.path(&out))
            .map_err(|e| Failure::assert("M-BB-14-1@export-files", format!("{e}")))?
            .map(|e| {
                e.map(|x| x.file_name().to_string_lossy().into_owned())
                    .map_err(|err| Failure::assert("M-BB-14-1@export-files", format!("{err}")))
            })
            .collect::<Result<Vec<_>, _>>()?;
        names.sort();
        if names != ["audio.json"] {
            return Err(Failure::mismatch(
                "M-BB-14-1@export-files",
                json!(["audio.json"]),
                json!(names),
            ));
        }
    }
    Ok(())
}

impl AppTest for EditModel {
    type App = App;
    type Action = Op;
    type Reply = Value;
    type State = State;

    fn info(&self) -> TestInfo {
        TestInfo {
            id: "bb_t14_video_audio_edit".into(),
            description: Some(
                "M-BB-14-1: ba edit project revisions, undo/redo, snapshots, overlays, stems, mastering and audio exports".into(),
            ),
            max_steps: Some(8),
            bug: Some(BUG.into()),
            ..Default::default()
        }
    }

    fn open(&self, _ctx: &mut Ctx<Self::State>) -> Result<Self::App, Failure> {
        let sb = Sandbox::new("t14-mbt")
            .map_err(|e| Failure::assert("M-BB-14-1@open", format!("{e:#}")))?;
        let root = sb.path(PROJECT);
        fs::create_dir_all(&root).map_err(|e| Failure::assert("M-BB-14-1@open", format!("{e}")))?;
        write_solid_png(&root.join("card.png"), 16, 12, [250, 240, 230, 255])
            .map_err(|e| Failure::assert("M-BB-14-1@open", format!("{e:#}")))?;
        write_sine_wav(&root.join("tone.wav"), 1000.0, 48_000, 1, 1.0, 0.25)
            .map_err(|e| Failure::assert("M-BB-14-1@open", format!("{e:#}")))?;
        let timeline = json!({
            "schema": "baku.edit/1",
            "rate": [24, 1],
            "canvas": [16, 12],
            "shots": {
                "s": {
                    "pick": "a",
                    "takes": {
                        "a": {"available": [0, 24], "source": {"kind": "solid", "rgb": [10, 20, 30]}},
                        "b": {"available": [0, 24], "source": {"kind": "solid", "rgb": [200, 180, 160]}}
                    }
                }
            },
            "clips": [{"id": "c1", "shot": "s", "at": [0, 24]}]
        });
        let text = timeline.to_string();
        let app = App { sb };
        let init = run_ok(
            &app,
            &words(&[
                "edit",
                "init",
                "--project",
                PROJECT,
                "--timeline",
                text.as_str(),
            ]),
            "open",
        )?;
        expect_revision(&init, 0, "open")?;
        Ok(app)
    }

    fn choices(&self, _app: &Self::App, _ctx: &Ctx<Self::State>) -> Vec<Choice<Self::Action>> {
        vec![
            Choice::generated(
                "Pick",
                g::object([
                    ("op", g::constant("Pick")),
                    ("take", g::element(["a", "b"])),
                ]),
            )
            .weight(7),
            Choice::generated(
                "Overlay",
                g::object([
                    ("op", g::constant("Overlay")),
                    ("start", g::int(0, 12)),
                    ("len", g::int(1, 12)),
                    ("z", g::int(-2, 2)),
                    ("fade", g::int(0, 3)),
                ]),
            )
            .weight(5),
            Choice::generated(
                "Stem",
                g::object([
                    ("op", g::constant("Stem")),
                    ("role", g::element(["dialogue", "music", "sfx", "ambience"])),
                    ("gain", g::int(-12, 6)),
                ]),
            )
            .weight(5),
            Choice::generated(
                "Master",
                g::object([
                    ("op", g::constant("Master")),
                    ("lufs", g::int(-24, -12)),
                    ("tp", g::int(-6, -1)),
                ]),
            )
            .weight(4),
            Choice::exact(Op::Undo).weight(3),
            Choice::exact(Op::Redo).weight(3),
            Choice::generated(
                "SnapshotSave",
                g::object([
                    ("op", g::constant("SnapshotSave")),
                    ("name", g::element(["s0", "s1"])),
                ]),
            )
            .weight(3),
            Choice::generated(
                "SnapshotRestore",
                g::object([
                    ("op", g::constant("SnapshotRestore")),
                    ("name", g::element(["s0", "s1"])),
                ]),
            )
            .weight(3),
            Choice::generated(
                "SnapshotDiff",
                g::object([
                    ("op", g::constant("SnapshotDiff")),
                    ("name", g::element(["s0", "s1"])),
                ]),
            )
            .weight(1),
            Choice::exact(Op::OverlayRemove).weight(2),
            Choice::exact(Op::StalePick).weight(2),
            Choice::generated(
                "ExportAudio",
                g::object([
                    ("op", g::constant("ExportAudio")),
                    ("stem", g::element(["all", "vox"])),
                ]),
            )
            .weight(2),
        ]
    }

    fn act(
        &self,
        app: &mut Self::App,
        action: Self::Action,
        ctx: &mut Ctx<Self::State>,
    ) -> Result<Self::Reply, Failure> {
        let planted = ctx.bug(BUG);
        let rev = ctx.state.revision;
        let current = ctx.state.current().clone();
        let opid = format!("op-{}-{}", rev + 1, ctx.step);
        let rev_s = rev.to_string();
        match action {
            Op::Pick { take } => {
                let ops =
                    json!([{"op": "take.pick", "shot": "s", "take": take.as_str()}]).to_string();
                let args = words(&[
                    "edit",
                    "apply",
                    "--project",
                    PROJECT,
                    "--rev",
                    rev_s.as_str(),
                    "--id",
                    opid.as_str(),
                    "--ops",
                    ops.as_str(),
                ]);
                if !planted {
                    let result = run_ok(app, &args, "apply")?;
                    expect_revision(&result, rev + 1, "apply")?;
                }
                let mut next = current.content.clone();
                next.pick = take;
                ctx.state.push(next, Some(rev), None);
            }
            Op::Overlay {
                start,
                len,
                z,
                fade,
            } => {
                let start_u = start.clamp(0, 12) as u32;
                let len_u = len.clamp(1, 12) as u32;
                let end_u = start_u + len_u;
                let fade_in = (fade.clamp(0, i64::from(len_u))) as u32;
                let start_s = start_u.to_string();
                let end_s = end_u.to_string();
                let z_s = z.to_string();
                let fade_s = fade_in.to_string();
                let args = words(&[
                    "edit",
                    "overlay",
                    "set",
                    "--project",
                    PROJECT,
                    "--id",
                    "ov",
                    "--path",
                    "card.png",
                    "--start",
                    start_s.as_str(),
                    "--end",
                    end_s.as_str(),
                    "--z",
                    z_s.as_str(),
                    "--fade-in",
                    fade_s.as_str(),
                    "--rev",
                    rev_s.as_str(),
                    "--op-id",
                    opid.as_str(),
                ]);
                if !planted {
                    let result = run_ok(app, &args, "overlay")?;
                    expect_revision(&result, rev + 1, "overlay")?;
                }
                let mut next = current.content.clone();
                next.overlay = Some(OverlayState {
                    start: start_u,
                    end: end_u,
                    z,
                    fade_in,
                });
                ctx.state.push(next, Some(rev), None);
            }
            Op::Stem { role, gain } => {
                let gain_s = (gain as f64).to_string();
                let args = words(&[
                    "edit",
                    "stem",
                    "set",
                    "--project",
                    PROJECT,
                    "--id",
                    "vox",
                    "--role",
                    role.as_str(),
                    "--source",
                    "tone.wav",
                    "--gain-db",
                    gain_s.as_str(),
                    "--rev",
                    rev_s.as_str(),
                    "--op-id",
                    opid.as_str(),
                ]);
                if !planted {
                    let result = run_ok(app, &args, "stem")?;
                    expect_revision(&result, rev + 1, "stem")?;
                }
                let mut next = current.content.clone();
                next.stem = Some(StemState {
                    role,
                    gain_db: gain as f32,
                });
                ctx.state.push(next, Some(rev), None);
            }
            Op::Master { lufs, tp } => {
                let lufs_s = lufs.to_string();
                let tp_s = tp.to_string();
                let args = words(&[
                    "edit",
                    "master",
                    "--project",
                    PROJECT,
                    "--lufs",
                    lufs_s.as_str(),
                    "--true-peak",
                    tp_s.as_str(),
                    "--rev",
                    rev_s.as_str(),
                    "--op-id",
                    opid.as_str(),
                ]);
                if !planted {
                    let result = run_ok(app, &args, "master")?;
                    expect_revision(&result, rev + 1, "master")?;
                }
                let mut next = current.content.clone();
                next.mastering = Some(MasterState {
                    lufs: lufs as f64,
                    tp: tp as f64,
                });
                ctx.state.push(next, Some(rev), None);
            }
            Op::Undo => {
                let args = words(&[
                    "edit",
                    "undo",
                    "--project",
                    PROJECT,
                    "--rev",
                    rev_s.as_str(),
                    "--id",
                    opid.as_str(),
                ]);
                if let Some(prev) = current.undo {
                    if !planted {
                        let result = run_ok(app, &args, "undo")?;
                        expect_revision(&result, rev + 1, "undo")?;
                    }
                    let dest = ctx.state.history[prev as usize].clone();
                    ctx.state.push(dest.content, dest.undo, Some(rev));
                } else {
                    run_invalid(app, &args, "undo", "nothing to undo")?;
                }
            }
            Op::Redo => {
                let args = words(&[
                    "edit",
                    "redo",
                    "--project",
                    PROJECT,
                    "--rev",
                    rev_s.as_str(),
                    "--id",
                    opid.as_str(),
                ]);
                if let Some(next_rev) = current.redo {
                    if !planted {
                        let result = run_ok(app, &args, "redo")?;
                        expect_revision(&result, rev + 1, "redo")?;
                    }
                    let dest = ctx.state.history[next_rev as usize].clone();
                    ctx.state.push(dest.content, Some(rev), dest.redo);
                } else {
                    run_invalid(app, &args, "redo", "nothing to redo")?;
                }
            }
            Op::SnapshotSave { name } => {
                let args = words(&[
                    "edit",
                    "snapshot",
                    "save",
                    name.as_str(),
                    "--project",
                    PROJECT,
                    "--rev",
                    rev_s.as_str(),
                    "--id",
                    opid.as_str(),
                ]);
                if let std::collections::btree_map::Entry::Vacant(entry) =
                    ctx.state.snapshots.entry(name)
                {
                    if !planted {
                        let result = run_ok(app, &args, "snapshot-save")?;
                        expect_revision(&result, rev + 1, "snapshot-save")?;
                    }
                    entry.insert(rev);
                    ctx.state
                        .push(current.content.clone(), current.undo, current.redo);
                } else {
                    run_invalid(app, &args, "snapshot-save", "snapshot already exists")?;
                }
            }
            Op::SnapshotRestore { name } => {
                let args = words(&[
                    "edit",
                    "snapshot",
                    "restore",
                    name.as_str(),
                    "--project",
                    PROJECT,
                    "--rev",
                    rev_s.as_str(),
                    "--id",
                    opid.as_str(),
                ]);
                if let Some(&saved) = ctx.state.snapshots.get(&name) {
                    if !planted {
                        let result = run_ok(app, &args, "snapshot-restore")?;
                        expect_revision(&result, rev + 1, "snapshot-restore")?;
                    }
                    let content = ctx.state.history[saved as usize].content.clone();
                    ctx.state.push(content, Some(rev), None);
                } else {
                    run_invalid(app, &args, "snapshot-restore", "unknown snapshot")?;
                }
            }
            Op::SnapshotDiff { name } => {
                let args = words(&[
                    "edit",
                    "snapshot",
                    "diff",
                    name.as_str(),
                    "--project",
                    PROJECT,
                ]);
                if let Some(&saved) = ctx.state.snapshots.get(&name) {
                    let result = run_ok(app, &args, "diff")?;
                    if result["from"].as_u64() != Some(saved) {
                        return Err(Failure::mismatch(
                            "M-BB-14-1@diff-from",
                            saved,
                            result["from"].clone(),
                        ));
                    }
                    if result["to"].as_u64() != Some(rev) {
                        return Err(Failure::mismatch(
                            "M-BB-14-1@diff-to",
                            rev,
                            result["to"].clone(),
                        ));
                    }
                    if result["active"] != json!(["main", "main"]) {
                        return Err(Failure::mismatch(
                            "M-BB-14-1@diff-active",
                            json!(["main", "main"]),
                            result["active"].clone(),
                        ));
                    }
                } else {
                    run_invalid(app, &args, "diff", "unknown snapshot")?;
                }
            }
            Op::OverlayRemove => {
                let ops = json!([{"op": "overlay.remove", "id": "ov"}]).to_string();
                let args = words(&[
                    "edit",
                    "apply",
                    "--project",
                    PROJECT,
                    "--rev",
                    rev_s.as_str(),
                    "--id",
                    opid.as_str(),
                    "--ops",
                    ops.as_str(),
                ]);
                if current.content.overlay.is_some() {
                    if !planted {
                        let result = run_ok(app, &args, "overlay-remove")?;
                        expect_revision(&result, rev + 1, "overlay-remove")?;
                    }
                    let mut next = current.content.clone();
                    next.overlay = None;
                    ctx.state.push(next, Some(rev), None);
                } else {
                    run_invalid(app, &args, "overlay-remove", "unknown overlay")?;
                }
            }
            Op::StalePick => {
                let stale = if rev == 0 { 1 } else { rev - 1 };
                let take = if current.content.pick == "a" {
                    "b"
                } else {
                    "a"
                };
                let ops = json!([{"op": "take.pick", "shot": "s", "take": take}]).to_string();
                let stale_s = stale.to_string();
                let stale_id = format!("stale-{rev}-{step}", step = ctx.step);
                let args = words(&[
                    "edit",
                    "apply",
                    "--project",
                    PROJECT,
                    "--rev",
                    stale_s.as_str(),
                    "--id",
                    stale_id.as_str(),
                    "--ops",
                    ops.as_str(),
                ]);
                run_invalid(app, &args, "stale", "REV_CONFLICT")?;
                if ctx.state.revision != rev {
                    return Err(Failure::assert(
                        "M-BB-14-1@revision-gate-state",
                        "stale apply changed model state",
                    ));
                }
            }
            Op::ExportAudio { stem } => {
                let out = format!("exp-{}", ctx.step);
                let mut args = words(&[
                    "edit",
                    "export",
                    "--project",
                    PROJECT,
                    "--out",
                    out.as_str(),
                    "--audio-only",
                    "--rev",
                    rev_s.as_str(),
                ]);
                let has_stem = current.content.stem.is_some();
                if stem == "vox" {
                    args.push("--stem".into());
                    args.push("vox".into());
                }
                if stem == "vox" && !has_stem {
                    run_invalid(app, &args, "export", "unknown or inactive stem")?;
                    if app.sb.path(&out).exists() {
                        return Err(Failure::assert(
                            "M-BB-14-1@export-partial",
                            "failed export left an output directory",
                        ));
                    }
                } else {
                    check_export(app, &args, rev, has_stem)?;
                }
            }
        }
        Ok(json!({"revision": ctx.state.revision}))
    }

    fn check(&self, app: &Self::App, ctx: &Ctx<Self::State>) -> Result<(), Failure> {
        let state = &ctx.state;
        let rev = state.revision;
        let current = state.history.get(rev as usize).ok_or_else(|| {
            Failure::assert("M-BB-14-1@state", "model history missing current revision")
        })?;
        let summary = run_ok(
            app,
            &words(&["edit", "summary", "--project", PROJECT]),
            "summary",
        )?;
        if summary["revision"].as_u64() != Some(rev) {
            return Err(Failure::mismatch(
                "M-BB-14-1@revision",
                rev,
                summary["revision"].clone(),
            ));
        }
        let want_undo = current.undo.map_or(Value::Null, Value::from);
        let got_undo = summary.get("undo").cloned().unwrap_or(Value::Null);
        if got_undo != want_undo {
            return Err(Failure::mismatch("M-BB-14-1@undo", want_undo, got_undo));
        }
        let want_redo = current.redo.map_or(Value::Null, Value::from);
        let got_redo = summary.get("redo").cloned().unwrap_or(Value::Null);
        if got_redo != want_redo {
            return Err(Failure::mismatch("M-BB-14-1@redo", want_redo, got_redo));
        }
        let want_snapshots = serde_json::to_value(&state.snapshots)
            .map_err(|e| Failure::assert("M-BB-14-1@snapshots-json", format!("{e}")))?;
        let got_snapshots = summary.get("snapshots").cloned().unwrap_or(Value::Null);
        if got_snapshots != want_snapshots {
            return Err(Failure::mismatch(
                "M-BB-14-1@snapshots",
                want_snapshots,
                got_snapshots,
            ));
        }
        let root = summary["root"].as_str().unwrap_or("");
        if root.len() != 64 || !root.bytes().all(|b| b.is_ascii_hexdigit()) {
            return Err(Failure::mismatch(
                "M-BB-14-1@root",
                "64 hex digest",
                summary["root"].clone(),
            ));
        }
        check_view(app, &current.content, rev)?;
        check_mix(app, &current.content, rev)?;
        Ok(())
    }

    fn finish(&self, app: &mut Self::App, ctx: &mut Ctx<Self::State>) -> Result<(), Failure> {
        self.check(app, ctx)?;
        let rev = ctx.state.revision;
        let deltas = run_ok(
            app,
            &words(&[
                "edit",
                "deltas",
                "--project",
                PROJECT,
                "--after",
                "0",
                "--limit",
                "256",
            ]),
            "deltas",
        )?;
        let changes = deltas["changes"]
            .as_array()
            .ok_or_else(|| Failure::assert("M-BB-14-1@deltas", "missing changes array"))?;
        if changes.len() as u64 != rev {
            return Err(Failure::mismatch("M-BB-14-1@deltas", rev, changes.len()));
        }
        for (i, change) in changes.iter().enumerate() {
            if change["revision"].as_u64() != Some(i as u64 + 1) {
                return Err(Failure::mismatch(
                    "M-BB-14-1@deltas-order",
                    i + 1,
                    change["revision"].clone(),
                ));
            }
        }
        let proj = app.sb.path(PROJECT);
        let bytes = fs::read(proj.join("project.json"))
            .map_err(|e| Failure::assert("M-BB-14-1@doc", format!("{e}")))?;
        let doc: Value = serde_json::from_slice(&bytes)
            .map_err(|e| Failure::assert("M-BB-14-1@doc-json", format!("{e}")))?;
        if doc["schema"].as_str() != Some("baku.project/1") {
            return Err(Failure::mismatch(
                "M-BB-14-1@doc-schema",
                "baku.project/1",
                doc["schema"].clone(),
            ));
        }
        if doc["revision"].as_u64() != Some(rev) {
            return Err(Failure::mismatch(
                "M-BB-14-1@doc-revision",
                rev,
                doc["revision"].clone(),
            ));
        }
        let count = fs::read_dir(proj.join("history/revisions"))
            .map_err(|e| Failure::assert("M-BB-14-1@history", format!("{e}")))?
            .count();
        if count as u64 != rev + 1 {
            return Err(Failure::mismatch("M-BB-14-1@history", rev + 1, count));
        }
        Ok(())
    }
}
