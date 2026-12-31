//! M-BB-10-1: Stateful linked-master / shot lifecycle model.
//!
//! Drives a real isolated daemon: authors two valid master .blend variants with
//! Blood, links an override into a shot, edits the override and the master on
//! disk, saves/reopens the shot and renders Workbench. The model verifies:
//! - linked edits never rewrite the master bytes;
//! - the override transform survives save/reopen;
//! - a render after the master changed on disk fails closed with INVALID_STATE
//!   in the same session, while a reopen picks up the new master.
//!
//! Planted bugs: `stale-receipt-blessed` (re-blesses the changed master before
//! rendering) and `override-writes-master` (writes the override edit through to
//! the master file).

use ba_tear_bb::{AppTest, Choice, Ctx, Daemon, DaemonOpts, gpu_enabled, test};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use tear_host::{ErasedTest, Failure, TestInfo, g};

const BUG: &str = "stale-receipt-blessed";

const MASTER_BLOOD: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let size = baku.arg_f32("size", 1.0)
    let r = baku.arg_f32("r", 0.8)
    let g = baku.arg_f32("g", 0.1)
    let b = baku.arg_f32("b", 0.1)
    let m = s.material("MasterMat", baku.pbr(r, g, b, 0.0, 0.5))?
    let _ = s.box("Root", size, size, size)?.at(0.0, 0.0, size * 0.5)?.mat(m)?
    s.sky(0.02, 0.02, 0.02)?
}
"#;

const SHOT_LINK_BLOOD: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let master = baku.arg_str("master", "")
    let parts = s.link_asset(master, "Root", true)?
    let _ = parts[0].at(0.0, 0.0, 0.5)?
    s.sky(0.25, 0.25, 0.25)?
    s.light(baku.point(900.0, 0.5).at(2.0, -3.0, 3.0))?
    s.shot(baku.Shot { frame: 0u32, name: "Main", camera: baku.camera(50.0).at(0.0, -4.0, 1.5).look_at(0.0, 0.0, 0.5) })?
}
"#;

const MOVE_BLOOD: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let x = baku.arg_f32("x", 0.0)
    let o = s.object("Root")?
    let _ = o.at(x, 0.0, 0.5)?
}
"#;

fn hash_file(path: &Path) -> String {
    blake3::hash(&fs::read(path).unwrap_or_default())
        .to_hex()
        .to_string()
}

pub fn tests() -> Vec<Box<dyn ErasedTest>> {
    if gpu_enabled() {
        return Vec::new();
    }
    vec![test(LinkedLibraryModel)]
}

struct LinkedLibraryModel;

struct App {
    // Daemon before the temp project so the daemon and its sandbox drop first.
    daemon: Daemon,
    project: tempfile::TempDir,
    master: PathBuf,
    variant0: PathBuf,
    variant1: PathBuf,
    shot: PathBuf,
    blessed: PathBuf,
    png: PathBuf,
}

#[derive(Clone, Debug, Default, Serialize)]
struct Model {
    master_version: i32,
    master_hash: String,
    linked_version: Option<i32>,
    override_x: Option<i32>,
    saved_x: Option<i32>,
    saved: bool,
    saved_hash: String,
    dirty: bool,
    last_render_ok: Option<bool>,
    last_render_code: Option<String>,
    last_render_stale: bool,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "op")]
enum Op {
    LinkOverride { relative: bool },
    EditMaster { version: i32 },
    MoveOverride { x: i32 },
    SaveShot,
    ReopenShot,
    Render,
}

impl AppTest for LinkedLibraryModel {
    type App = App;
    type Action = Op;
    type Reply = Value;
    type State = Model;

    fn info(&self) -> TestInfo {
        TestInfo {
            id: "bb_t10_linked_libraries".into(),
            description: Some(
                "Linked master .blend lifecycle: link override, master edit fail-closed render, reopen propagation and master immutability (M-BB-10-1)".into(),
            ),
            max_steps: Some(9),
            bug: Some(BUG.into()),
            ..Default::default()
        }
    }

    fn open(&self, ctx: &mut Ctx<Self::State>) -> Result<App, Failure> {
        let project = tempfile::tempdir().map_err(|error| {
            Failure::assert("M-BB-10-1@open", format!("create project tempdir: {error}"))
        })?;
        let daemon = Daemon::start_isolated(DaemonOpts::direct("bbt10"))?;
        let base = project.path().to_path_buf();
        let master = base.join("master.blend");
        let variant0 = base.join("variant0.blend");
        let variant1 = base.join("variant1.blend");
        let shot = base.join("shot.blend");
        let blessed = base.join("blessed.blend");
        let png = base.join("render.png");
        let cwd = base.to_string_lossy().into_owned();
        let mut client = daemon.client()?;
        let variants: [(&Path, [&str; 4]); 2] = [
            (&variant0, ["size=1.0", "r=0.9", "g=0.1", "b=0.1"]),
            (&variant1, ["size=1.6", "r=0.1", "g=0.8", "b=0.1"]),
        ];
        for (path, args) in variants {
            let _ = client.ok("session.reset", json!({}))?;
            let _ = client.ok(
                "program.run",
                json!({
                    "code": MASTER_BLOOD,
                    "args": args,
                    "cwd": cwd.as_str(),
                    "include_qa": false,
                }),
            )?;
            let _ = client.ok("session.save", json!({"path": path, "copy": false}))?;
        }
        fs::copy(&variant0, &master).map_err(|error| {
            Failure::assert("M-BB-10-1@open", format!("copy initial master: {error}"))
        })?;
        let _ = client.ok("session.reset", json!({}))?;
        ctx.state.master_version = 0;
        ctx.state.master_hash = hash_file(&master);
        Ok(App {
            daemon,
            project,
            master,
            variant0,
            variant1,
            shot,
            blessed,
            png,
        })
    }

    fn choices(&self, _app: &Self::App, ctx: &Ctx<Self::State>) -> Vec<Choice<Self::Action>> {
        let state = &ctx.state;
        let edit_master = Choice::generated(
            "EditMaster",
            g::object([("op", g::constant("EditMaster")), ("version", g::int(0, 1))]),
        );
        let mut out = Vec::new();
        if state.linked_version.is_none() {
            out.push(
                Choice::generated(
                    "LinkOverride",
                    g::object([
                        ("op", g::constant("LinkOverride")),
                        ("relative", g::boolean()),
                    ]),
                )
                .weight(8),
            );
            out.push(edit_master.weight(2));
            return out;
        }
        out.push(
            Choice::generated(
                "MoveOverride",
                g::object([("op", g::constant("MoveOverride")), ("x", g::int(-3, 3))]),
            )
            .weight(6),
        );
        out.push(edit_master.weight(6));
        out.push(Choice::exact(Op::Render).weight(8));
        out.push(Choice::exact(Op::SaveShot).weight(4));
        if state.saved {
            out.push(Choice::exact(Op::ReopenShot).weight(4));
        }
        out
    }

    fn act(
        &self,
        app: &mut App,
        action: Self::Action,
        ctx: &mut Ctx<Self::State>,
    ) -> Result<Self::Reply, Failure> {
        ctx.state.last_render_ok = None;
        ctx.state.last_render_code = None;
        ctx.state.last_render_stale = false;
        let mut client = app.daemon.client()?;
        match action {
            Op::LinkOverride { relative } => {
                let result = client.ok(
                    "asset.load",
                    json!({
                        "path": app.master,
                        "datablocks": {"objects": ["Root"]},
                        "link": true,
                        "override": true,
                        "relative": relative,
                    }),
                )?;
                let cwd = app.project.path().to_string_lossy().into_owned();
                let _ = client.ok(
                    "program.run",
                    json!({
                        "code": SHOT_LINK_BLOOD,
                        "args": [format!("master={}", app.master.display())],
                        "cwd": cwd,
                        "include_qa": false,
                    }),
                )?;
                ctx.state.linked_version = Some(ctx.state.master_version);
                ctx.state.override_x = Some(0);
                ctx.state.dirty = true;
                Ok(json!({"loaded": result["datablocks"]["objects"]}))
            }
            Op::EditMaster { version } => {
                let version = if version == 0 { 0 } else { 1 };
                let source = if version == 0 {
                    &app.variant0
                } else {
                    &app.variant1
                };
                fs::copy(source, &app.master).map_err(|error| {
                    Failure::assert(
                        "M-BB-10-1@edit-master",
                        format!("copy master variant: {error}"),
                    )
                })?;
                ctx.state.master_version = version;
                ctx.state.master_hash = hash_file(&app.master);
                Ok(json!({"master_version": version}))
            }
            Op::MoveOverride { x } => {
                let cwd = app.project.path().to_string_lossy().into_owned();
                let _ = client.ok(
                    "program.run",
                    json!({
                        "code": MOVE_BLOOD,
                        "args": [format!("x={x}")],
                        "cwd": cwd,
                        "include_qa": false,
                    }),
                )?;
                if ctx.bug("override-writes-master") {
                    let mut file = fs::OpenOptions::new()
                        .append(true)
                        .open(&app.master)
                        .map_err(|error| {
                            Failure::assert("M-BB-10-1@bug", format!("open master: {error}"))
                        })?;
                    file.write_all(b"BUG").map_err(|error| {
                        Failure::assert("M-BB-10-1@bug", format!("write master: {error}"))
                    })?;
                }
                ctx.state.override_x = Some(x);
                ctx.state.dirty = true;
                Ok(json!({"x": x}))
            }
            Op::SaveShot => {
                let _ = client.ok("session.save", json!({"path": app.shot}))?;
                ctx.state.saved = true;
                ctx.state.dirty = false;
                ctx.state.saved_x = ctx.state.override_x;
                ctx.state.saved_hash = hash_file(&app.shot);
                Ok(json!({"saved": true}))
            }
            Op::ReopenShot => {
                let _ = client.ok("session.reset", json!({}))?;
                let _ = client.ok("session.open", json!({"path": app.shot}))?;
                ctx.state.linked_version = Some(ctx.state.master_version);
                ctx.state.override_x = ctx.state.saved_x;
                ctx.state.dirty = false;
                ctx.state.saved = true;
                Ok(json!({"reopened": true}))
            }
            Op::Render => {
                let stale = ctx.state.linked_version != Some(ctx.state.master_version);
                if stale && ctx.bug("stale-receipt-blessed") {
                    let _ = client.ok("session.save", json!({"path": app.blessed}))?;
                    let _ = client.ok("session.reset", json!({}))?;
                    let _ = client.ok("session.open", json!({"path": app.blessed}))?;
                }
                let reply = client.call(
                    "render.frame",
                    json!({
                        "path": app.png,
                        "preset": "workbench",
                        "width": 64,
                        "height": 48,
                        "frame": 0,
                        "film_transparent": true,
                        "attach": "none",
                    }),
                )?;
                ctx.state.last_render_stale = stale;
                if reply.is_ok() {
                    ctx.state.last_render_ok = Some(true);
                    ctx.state.last_render_code = Some("OK".into());
                    Ok(json!({"ok": true}))
                } else {
                    let code = reply
                        .code()
                        .map_or_else(|| "UNKNOWN".to_owned(), |code| code.as_str().to_owned());
                    ctx.state.last_render_ok = Some(false);
                    ctx.state.last_render_code = Some(code.clone());
                    Ok(json!({"ok": false, "code": code}))
                }
            }
        }
    }

    fn check(&self, app: &App, ctx: &Ctx<Self::State>) -> Result<(), Failure> {
        let state = &ctx.state;
        let current_master = hash_file(&app.master);
        if current_master != state.master_hash {
            return Err(Failure::mismatch(
                "M-BB-10-1@master-immutable",
                state.master_hash.clone(),
                current_master,
            ));
        }
        if let Some(expected_x) = state.override_x {
            let mut client = app.daemon.client()?;
            let reply = client.call("scene.object_inspect", json!({"name": "Root"}))?;
            let root = reply.expect_ok("M-BB-10-1@inspect")?;
            let observed_x = root["transform"]["location"][0]
                .as_f64()
                .unwrap_or(f64::NAN);
            if (observed_x - f64::from(expected_x)).abs() > 0.05 {
                return Err(Failure::mismatch(
                    "M-BB-10-1@override-transform",
                    expected_x,
                    observed_x,
                ));
            }
        }
        if let Some(observed_ok) = state.last_render_ok {
            let expected_ok = !state.last_render_stale;
            let observed = if observed_ok {
                "OK".to_owned()
            } else {
                state
                    .last_render_code
                    .clone()
                    .unwrap_or_else(|| "UNKNOWN".to_owned())
            };
            let expected = if expected_ok { "OK" } else { "INVALID_STATE" };
            if observed_ok != expected_ok {
                return Err(Failure::mismatch(
                    "M-BB-10-1@render-receipt",
                    expected,
                    observed,
                ));
            }
            if !expected_ok && observed != "INVALID_STATE" {
                return Err(Failure::mismatch(
                    "M-BB-10-1@render-receipt-code",
                    "INVALID_STATE",
                    observed,
                ));
            }
        }
        if state.saved && !state.dirty {
            let current_shot = hash_file(&app.shot);
            if current_shot != state.saved_hash {
                return Err(Failure::mismatch(
                    "M-BB-10-1@shot-file",
                    state.saved_hash.clone(),
                    current_shot,
                ));
            }
        }
        Ok(())
    }

    fn daemons<'a>(&self, app: &'a mut App) -> Vec<&'a mut Daemon> {
        vec![&mut app.daemon]
    }

    fn finish(&self, app: &mut App, ctx: &mut Ctx<Self::State>) -> Result<(), Failure> {
        self.check(app, ctx)
    }
}
