//! M-BB-08-2: keyframe / clip / frame-eval state machine (black-box, GPU-free).
//!
//! Drives Anim Studio timeline metadata and a linear-keyed Hero object through a
//! real daemon session and compares every step against an independent model:
//! track/clip length/fps/loop, per-frame key provenance and easing, animator
//! lock precedence, scene frame_end synchronization and evaluated object
//! transforms at the requested frame.
//!
//! Planted bug \`anim-key-lock-bypass\`: an agent key edit that should be refused
//! for an animator-locked key is instead sent with respect_animator_locks=false,
//! overwriting the locked key while the model keeps the animator value; check()
//! detects the mismatch at M-BB-08-2@keys.

use ba_tear_bb::{AppTest, Choice, Ctx, Daemon, DaemonOpts, Sandbox, test};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::BTreeMap;
use tear_host::{ErasedTest, Failure, TestInfo, g};

const PROP: &str = "M-BB-08-2";
const BUG: &str = "anim-key-lock-bypass";
const SESSION: &str = "t08-mbt";
const CLIPS: [&str; 2] = ["walk", "run"];
const AUTHORS: [&str; 2] = ["animator", "agent"];
const EASES: [&str; 4] = ["auto", "linear", "step", "ease"];

const INIT_SCRIPT: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let o = s.box("Hero", 1.0, 1.0, 1.0)?
    let _ = o.key_loc(1u32, 0.0, 0.0, 0.0)?.key_loc(10u32, 9.0, 0.0, 0.0)?
    let _ = o.interp(0u32, baku.Interp.Linear)?
    s.frame_range(1i32, 12i32)?
}
"#;

pub fn tests() -> Vec<Box<dyn ErasedTest>> {
    if ba_tear_bb::gpu_enabled() {
        return Vec::new();
    }
    vec![test(TimelineModel)]
}

type ClipSettings = (i32, i32, bool);
type ClipKeys = BTreeMap<i32, (String, String, String)>;

#[derive(Clone, Debug, Serialize, Deserialize)]
struct Key {
    author: String,
    ease_in: String,
    ease_out: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct Track {
    length: i32,
    fps: f32,
    looping: bool,
    keys: BTreeMap<i32, Key>,
}

impl Default for Track {
    fn default() -> Self {
        Self {
            length: 120,
            fps: 60.0,
            looping: true,
            keys: BTreeMap::new(),
        }
    }
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
struct Model {
    clips: BTreeMap<String, Track>,
    frame: i32,
    scene_frame_end: i64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "op")]
enum Op {
    AddTrack {
        clip: String,
        length: i32,
        fps: i32,
        looping: bool,
    },
    SetKey {
        clip: String,
        frame: i32,
        author: String,
        ease: String,
    },
    DeleteKey {
        clip: String,
        frame: i32,
        author: String,
    },
    SetLength {
        clip: String,
        length: i32,
        sync_scene: bool,
    },
    SetLoop {
        clip: String,
        looping: bool,
    },
    SetFrame {
        frame: i32,
    },
}

struct App {
    // Declared before sb so the daemon handle drops before its sandbox.
    daemon: Daemon,
    sb: Sandbox,
    session: String,
}

struct TimelineModel;

fn call_json(
    sb: &Sandbox,
    session: &str,
    cmd: &str,
    params: &Value,
    fail: &str,
) -> Result<Value, Failure> {
    let out = sb
        .ba_json(session, cmd, params)
        .map_err(|e| Failure::assert(fail.to_owned(), format!("{e:#}")))?;
    out.expect_ok(fail)?;
    out.result()
        .map_err(|e| Failure::assert(fail.to_owned(), format!("{e:#}")))
}

impl AppTest for TimelineModel {
    type App = App;
    type Action = Op;
    type Reply = Value;
    type State = Model;

    fn info(&self) -> TestInfo {
        TestInfo {
            id: "bb_t08_animation_rigs".into(),
            description: Some(
                "M-BB-08-2: timeline track/clip/key state machine with animator locks, \
                 clip length/loop sync, scene frame_end and evaluated frame transforms"
                    .into(),
            ),
            max_steps: Some(12),
            bug: Some(BUG.into()),
            ..Default::default()
        }
    }

    fn open(&self, ctx: &mut Ctx<Self::State>) -> Result<Self::App, Failure> {
        let sb = Sandbox::new("bb-t08")
            .map_err(|e| Failure::assert(format!("{PROP}@open"), format!("{e:#}")))?;
        let daemon = Daemon::start_in(&sb, DaemonOpts::supervised(SESSION))?;
        let mut client = daemon.client()?;
        client.call("session.reset", json!({}))?.expect_ok(PROP)?;
        let out = sb
            .run_blood(SESSION, INIT_SCRIPT, &[])
            .map_err(|e| Failure::assert(format!("{PROP}@init"), format!("{e:#}")))?;
        out.expect_ok(PROP)?;
        let inspect = call_json(
            &sb,
            SESSION,
            "scene.inspect",
            &json!({}),
            &format!("{PROP}@init-inspect"),
        )?;
        ctx.state.frame = inspect["frame_current"]
            .as_i64()
            .and_then(|v| i32::try_from(v).ok())
            .unwrap_or(1);
        ctx.state.scene_frame_end = inspect["frame_end"].as_i64().unwrap_or(12);
        let initial = call_json(
            &sb,
            SESSION,
            "anim.keys.list",
            &json!({}),
            &format!("{PROP}@init-list"),
        )?;
        for observed in initial["tracks"].as_array().into_iter().flatten() {
            if observed["actor"].as_str() != Some("Hero") {
                continue;
            }
            let clip = observed["clip"].as_str().unwrap_or("").to_owned();
            let length = observed["length"].as_i64().unwrap_or(120) as i32;
            let fps = observed["fps"].as_f64().unwrap_or(60.0) as f32;
            let looping = observed["loop"]
                .as_bool()
                .or_else(|| observed["looping"].as_bool())
                .unwrap_or(false);
            let mut keys = BTreeMap::new();
            for key in observed["keys"].as_array().into_iter().flatten() {
                let frame = key["frame"].as_i64().unwrap_or(0) as i32;
                keys.insert(
                    frame,
                    Key {
                        author: key["author"].as_str().unwrap_or("animator").to_owned(),
                        ease_in: key["ease_in"].as_str().unwrap_or("auto").to_owned(),
                        ease_out: key["ease_out"].as_str().unwrap_or("auto").to_owned(),
                    },
                );
            }
            call_json(
                &sb,
                SESSION,
                "anim.track.add",
                &json!({
                    "actor": "Hero",
                    "clip": clip,
                    "length": length,
                    "fps": f64::from(fps),
                    "loop": looping
                }),
                &format!("{PROP}@init-track"),
            )?;
            for (frame, key) in &keys {
                call_json(
                    &sb,
                    SESSION,
                    "anim.keys.set",
                    &json!({
                        "actor": "Hero",
                        "clip": clip,
                        "frame": frame,
                        "author": key.author,
                        "ease_in": key.ease_in,
                        "ease_out": key.ease_out
                    }),
                    &format!("{PROP}@init-key"),
                )?;
            }
            ctx.state.clips.insert(
                clip,
                Track {
                    length,
                    fps,
                    looping,
                    keys,
                },
            );
        }
        Ok(App {
            daemon,
            sb,
            session: SESSION.to_owned(),
        })
    }

    fn choices(&self, _app: &Self::App, _ctx: &Ctx<Self::State>) -> Vec<Choice<Self::Action>> {
        vec![
            Choice::generated(
                "AddTrack",
                g::object([
                    ("op", g::constant("AddTrack")),
                    ("clip", g::element(CLIPS)),
                    ("length", g::int(4, 40)),
                    ("fps", g::int(12, 120)),
                    ("looping", g::boolean()),
                ]),
            )
            .weight(4),
            Choice::generated(
                "SetKey",
                g::object([
                    ("op", g::constant("SetKey")),
                    ("clip", g::element(CLIPS)),
                    ("frame", g::int(1, 6)),
                    ("author", g::element(AUTHORS)),
                    ("ease", g::element(EASES)),
                ]),
            )
            .weight(8),
            Choice::generated(
                "DeleteKey",
                g::object([
                    ("op", g::constant("DeleteKey")),
                    ("clip", g::element(CLIPS)),
                    ("frame", g::int(1, 6)),
                    ("author", g::element(AUTHORS)),
                ]),
            )
            .weight(4),
            Choice::generated(
                "SetLength",
                g::object([
                    ("op", g::constant("SetLength")),
                    ("clip", g::element(CLIPS)),
                    ("length", g::int(4, 40)),
                    ("sync_scene", g::boolean()),
                ]),
            )
            .weight(3),
            Choice::generated(
                "SetLoop",
                g::object([
                    ("op", g::constant("SetLoop")),
                    ("clip", g::element(CLIPS)),
                    ("looping", g::boolean()),
                ]),
            )
            .weight(2),
            Choice::generated(
                "SetFrame",
                g::object([("op", g::constant("SetFrame")), ("frame", g::int(1, 12))]),
            )
            .weight(3),
        ]
    }

    fn act(
        &self,
        app: &mut Self::App,
        action: Self::Action,
        ctx: &mut Ctx<Self::State>,
    ) -> Result<Self::Reply, Failure> {
        match action {
            Op::AddTrack {
                clip,
                length,
                fps,
                looping,
            } => {
                let r = call_json(
                    &app.sb,
                    &app.session,
                    "anim.track.add",
                    &json!({
                        "actor": "Hero",
                        "clip": clip,
                        "length": length,
                        "fps": f64::from(fps),
                        "loop": looping
                    }),
                    &format!("{PROP}@add-track"),
                )?;
                let track = ctx.state.clips.entry(clip.clone()).or_default();
                track.length = length;
                track.fps = fps as f32;
                track.looping = looping;
                Ok(json!({"op": "AddTrack", "clip": clip, "result": r["length"]}))
            }
            Op::SetKey {
                clip,
                frame,
                author,
                ease,
            } => {
                let existing = ctx
                    .state
                    .clips
                    .get(&clip)
                    .and_then(|t| t.keys.get(&frame))
                    .cloned();
                let locked =
                    author == "agent" && existing.as_ref().is_some_and(|k| k.author == "animator");
                let params = if locked && ctx.bug(BUG) {
                    // Planted fault: bypass the animator lock instead of refusing.
                    json!({
                        "actor": "Hero",
                        "clip": clip,
                        "frame": frame,
                        "author": author,
                        "ease_in": ease,
                        "ease_out": ease,
                        "respect_animator_locks": false
                    })
                } else {
                    json!({
                        "actor": "Hero",
                        "clip": clip,
                        "frame": frame,
                        "author": author,
                        "ease_in": ease,
                        "ease_out": ease
                    })
                };
                if locked && !ctx.bug(BUG) {
                    let out = app
                        .sb
                        .ba_json(&app.session, "anim.keys.set", &params)
                        .map_err(|e| {
                            Failure::assert(format!("{PROP}@set-key"), format!("{e:#}"))
                        })?;
                    out.expect_err(PROP)?;
                    let code = out.err_code();
                    if code.as_deref() != Some("INVALID_STATE") {
                        return Err(Failure::mismatch(
                            format!("{PROP}@set-key-lock-code"),
                            "INVALID_STATE",
                            &code,
                        ));
                    }
                    return Ok(json!({"op": "SetKey", "refused": true}));
                }
                let r = call_json(
                    &app.sb,
                    &app.session,
                    "anim.keys.set",
                    &params,
                    &format!("{PROP}@set-key"),
                )?;
                if locked {
                    // Under the planted bug the server accepted an edit the model
                    // considers refused; model deliberately keeps the animator key.
                    return Ok(json!({"op": "SetKey", "refused": true, "planted": true}));
                }
                let track = ctx.state.clips.entry(clip).or_default();
                track.keys.insert(
                    frame,
                    Key {
                        author: author.clone(),
                        ease_in: ease.clone(),
                        ease_out: ease,
                    },
                );
                Ok(json!({"op": "SetKey", "refused": false, "author": r["author"]}))
            }
            Op::DeleteKey {
                clip,
                frame,
                author,
            } => {
                let existing = ctx
                    .state
                    .clips
                    .get(&clip)
                    .and_then(|t| t.keys.get(&frame))
                    .cloned();
                let locked =
                    author == "agent" && existing.as_ref().is_some_and(|k| k.author == "animator");
                if locked && ctx.bug(BUG) {
                    let out = app.sb.ba_json(
                        &app.session,
                        "anim.keys.delete",
                        &json!({
                            "actor": "Hero",
                            "clip": clip,
                            "frame": frame,
                            "author": author,
                            "respect_animator_locks": false
                        }),
                    );
                    out.map_err(|e| {
                        Failure::assert(format!("{PROP}@delete-key"), format!("{e:#}"))
                    })?
                    .expect_ok(PROP)?;
                    return Ok(json!({"op": "DeleteKey", "refused": true, "planted": true}));
                }
                if locked {
                    let out = app
                        .sb
                        .ba_json(
                            &app.session,
                            "anim.keys.delete",
                            &json!({
                                "actor": "Hero",
                                "clip": clip,
                                "frame": frame,
                                "author": author
                            }),
                        )
                        .map_err(|e| {
                            Failure::assert(format!("{PROP}@delete-key"), format!("{e:#}"))
                        })?;
                    out.expect_err(PROP)?;
                    let code = out.err_code();
                    if code.as_deref() != Some("INVALID_STATE") {
                        return Err(Failure::mismatch(
                            format!("{PROP}@delete-key-lock-code"),
                            "INVALID_STATE",
                            &code,
                        ));
                    }
                    return Ok(json!({"op": "DeleteKey", "refused": true}));
                }
                let r = call_json(
                    &app.sb,
                    &app.session,
                    "anim.keys.delete",
                    &json!({
                        "actor": "Hero",
                        "clip": clip,
                        "frame": frame,
                        "author": author
                    }),
                    &format!("{PROP}@delete-key"),
                )?;
                let removed_model = ctx
                    .state
                    .clips
                    .get_mut(&clip)
                    .is_some_and(|t| t.keys.remove(&frame).is_some());
                if r["removed"].as_bool() != Some(removed_model) {
                    return Err(Failure::mismatch(
                        format!("{PROP}@delete-removed"),
                        removed_model,
                        &r["removed"],
                    ));
                }
                Ok(json!({"op": "DeleteKey", "removed": removed_model}))
            }
            Op::SetLength {
                clip,
                length,
                sync_scene,
            } => {
                let r = call_json(
                    &app.sb,
                    &app.session,
                    "anim.clip.set_length",
                    &json!({
                        "actor": "Hero",
                        "clip": clip,
                        "length": length,
                        "sync_scene": sync_scene
                    }),
                    &format!("{PROP}@set-length"),
                )?;
                if let Some(track) = ctx.state.clips.get_mut(&clip) {
                    track.length = length;
                }
                if sync_scene {
                    ctx.state.scene_frame_end = i64::from(length);
                }
                if r["scene_synced"].as_bool() != Some(sync_scene) {
                    return Err(Failure::mismatch(
                        format!("{PROP}@set-length-synced"),
                        sync_scene,
                        &r["scene_synced"],
                    ));
                }
                Ok(json!({"op": "SetLength", "scene_synced": sync_scene}))
            }
            Op::SetLoop { clip, looping } => {
                let r = call_json(
                    &app.sb,
                    &app.session,
                    "anim.clip.set_loop",
                    &json!({
                        "actor": "Hero",
                        "clip": clip,
                        "loop": looping
                    }),
                    &format!("{PROP}@set-loop"),
                )?;
                if let Some(track) = ctx.state.clips.get_mut(&clip) {
                    track.looping = looping;
                }
                if r["loop"].as_bool() != Some(looping) {
                    return Err(Failure::mismatch(
                        format!("{PROP}@set-loop-result"),
                        looping,
                        &r["loop"],
                    ));
                }
                Ok(json!({"op": "SetLoop", "looping": looping}))
            }
            Op::SetFrame { frame } => {
                let source = format!(
                    "use baku;\npub fn run(s: baku.Scene) needs {{ baku.Baku }} fails {{ baku.BaError }} {{\n    s.frame({frame}u32)?\n}}\n"
                );
                let out = app
                    .sb
                    .run_blood(&app.session, &source, &[])
                    .map_err(|e| Failure::assert(format!("{PROP}@set-frame"), format!("{e:#}")))?;
                out.expect_ok(PROP)?;
                ctx.state.frame = frame;
                Ok(json!({"op": "SetFrame", "frame": frame}))
            }
        }
    }

    fn check(&self, app: &Self::App, ctx: &Ctx<Self::State>) -> Result<(), Failure> {
        let list = call_json(
            &app.sb,
            &app.session,
            "anim.keys.list",
            &json!({}),
            &format!("{PROP}@list"),
        )?;
        if list["schema"].as_str() != Some("baku.anim-timeline/1") {
            return Err(Failure::assert(
                format!("{PROP}@schema"),
                format!("unexpected timeline schema: {list}"),
            ));
        }
        let mut observed_settings: BTreeMap<String, ClipSettings> = BTreeMap::new();
        let mut observed_keys: BTreeMap<String, ClipKeys> = BTreeMap::new();
        for track in list["tracks"].as_array().into_iter().flatten() {
            let actor = track["actor"].as_str().unwrap_or("");
            if actor != "Hero" {
                continue;
            }
            let clip = track["clip"].as_str().unwrap_or("").to_owned();
            let length = track["length"].as_i64().unwrap_or(-1) as i32;
            let fps = track["fps"].as_f64().unwrap_or(-1.0);
            let looping = track["loop"].as_bool().unwrap_or(false);
            let sparkline = track["sparkline"].as_array().ok_or_else(|| {
                Failure::assert(
                    format!("{PROP}@sparkline"),
                    format!("track '{clip}' missing sparkline: {track}"),
                )
            })?;
            let want_spark = length.clamp(1, 512) as usize;
            if sparkline.len() != want_spark {
                return Err(Failure::assert(
                    format!("{PROP}@sparkline"),
                    format!(
                        "track '{clip}' sparkline length {} expected {want_spark} (length {length})",
                        sparkline.len()
                    ),
                ));
            }
            if sparkline.iter().any(|v| {
                v.as_f64()
                    .is_none_or(|x| !x.is_finite() || !(0.0..=1.0).contains(&x))
            }) {
                return Err(Failure::assert(
                    format!("{PROP}@sparkline"),
                    format!("track '{clip}' sparkline has out-of-range value: {sparkline:?}"),
                ));
            }
            observed_settings.insert(
                clip.clone(),
                (length, (fps * 1000.0).round() as i32, looping),
            );
            let mut keys = BTreeMap::new();
            for key in track["keys"].as_array().into_iter().flatten() {
                let frame = key["frame"].as_i64().unwrap_or(i64::MIN) as i32;
                keys.insert(
                    frame,
                    (
                        key["author"].as_str().unwrap_or("").to_owned(),
                        key["ease_in"].as_str().unwrap_or("").to_owned(),
                        key["ease_out"].as_str().unwrap_or("").to_owned(),
                    ),
                );
            }
            observed_keys.insert(clip, keys);
        }
        let mut expected_settings: BTreeMap<String, ClipSettings> = BTreeMap::new();
        let mut expected_keys: BTreeMap<String, ClipKeys> = BTreeMap::new();
        for (clip, track) in &ctx.state.clips {
            expected_settings.insert(
                clip.clone(),
                (
                    track.length,
                    (track.fps * 1000.0).round() as i32,
                    track.looping,
                ),
            );
            let mut keys = BTreeMap::new();
            for (frame, key) in &track.keys {
                keys.insert(
                    *frame,
                    (
                        key.author.clone(),
                        key.ease_in.clone(),
                        key.ease_out.clone(),
                    ),
                );
            }
            expected_keys.insert(clip.clone(), keys);
        }
        if observed_settings != expected_settings {
            return Err(Failure::mismatch(
                format!("{PROP}@clips"),
                &expected_settings,
                &observed_settings,
            ));
        }
        if observed_keys != expected_keys {
            return Err(Failure::mismatch(
                format!("{PROP}@keys"),
                &expected_keys,
                &observed_keys,
            ));
        }

        let scene = call_json(
            &app.sb,
            &app.session,
            "scene.inspect",
            &json!({}),
            &format!("{PROP}@scene"),
        )?;
        let frame_end = scene["frame_end"].as_i64().unwrap_or(-1);
        if frame_end != ctx.state.scene_frame_end {
            return Err(Failure::mismatch(
                format!("{PROP}@frame-end"),
                ctx.state.scene_frame_end,
                frame_end,
            ));
        }
        let frame_current = scene["frame_current"].as_i64().unwrap_or(i64::MIN);
        if frame_current != i64::from(ctx.state.frame) {
            return Err(Failure::mismatch(
                format!("{PROP}@frame"),
                ctx.state.frame,
                frame_current,
            ));
        }
        let hero = call_json(
            &app.sb,
            &app.session,
            "scene.object_inspect",
            &json!({"name": "Hero"}),
            &format!("{PROP}@hero"),
        )?;
        let x = hero["transform"]["location"][0].as_f64().ok_or_else(|| {
            Failure::assert(
                format!("{PROP}@frame-eval"),
                format!("Hero location missing: {hero}"),
            )
        })?;
        let f = f64::from(ctx.state.frame);
        let expected_x = if f <= 1.0 {
            0.0
        } else if f >= 10.0 {
            9.0
        } else {
            f - 1.0
        };
        if (x - expected_x).abs() > 1e-2 {
            return Err(Failure::assert(
                format!("{PROP}@frame-eval"),
                format!(
                    "Hero x={x} at frame {} expected {expected_x} (linear keys 1:0 -> 10:9)",
                    ctx.state.frame
                ),
            ));
        }
        Ok(())
    }

    fn daemons<'a>(&self, app: &'a mut Self::App) -> Vec<&'a mut Daemon> {
        vec![&mut app.daemon]
    }
}
