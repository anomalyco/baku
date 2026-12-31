//! Two actual daemons, independent runtimes, one project. Only the model's
//! writer may change the source or the index. A crash must not need a timeout.
use crate::harness::{
    AppTest, Choice, Ctx, Daemon, DaemonOpts,
    daemon::{SIGKILL, TrialDir, bin_tool, trial_dir},
};
use ba_core::engine_abi::ErrorCode;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::{
    fs,
    process::Command,
    time::{Duration, Instant},
};
use tear_host::{Failure, TestInfo};

pub struct Leases;
pub struct App {
    workers: [Daemon; 2],
    dir: TrialDir,
}
#[derive(Default, Serialize)]
pub struct Model {
    owner: Option<usize>,
    comparison: [bool; 2],
    sibling: bool,
}
#[derive(Serialize, Deserialize)]
pub enum Op {
    Open(usize),
    ReadOnly(usize),
    Stale(usize),
    Save(usize),
    Close(usize),
    Crash(usize),
    Race,
}

fn fail(e: impl ToString) -> Failure {
    Failure::assert("scene_leases", e.to_string())
}

const FILE: &str = "shots/s09b/current.blend";
const OLD: &str = "shots/s09b/old.blend";

impl AppTest for Leases {
    type App = App;
    type Action = Op;
    type Reply = Value;
    type State = Model;

    fn info(&self) -> TestInfo {
        TestInfo {
            id: "scene_leases".into(),
            description: Some("Live shot ownership, stale/read-only comparisons, crash and concurrent acquisition".into()),
            max_steps: Some(21),
            ..Default::default()
        }
    }

    fn open(&self, ctx: &mut Ctx<Model>) -> Result<App, Failure> {
        let dir = trial_dir(&ctx.host, "shots")?;
        ctx.state.sibling = ctx.seed & 1 != 0;
        let project = if ctx.state.sibling {
            dir.path().join("edit")
        } else {
            dir.path().to_owned()
        };
        let init = Command::new(bin_tool("ba")?)
            .args(["edit", "init", "--project"])
            .arg(project)
            .output()
            .map_err(fail)?;
        if !init.status.success() {
            return Err(fail(String::from_utf8_lossy(&init.stderr)));
        }
        let workers = [
            Daemon::start(&ctx.host, DaemonOpts::direct("shot-a"))?,
            Daemon::start(&ctx.host, DaemonOpts::direct("shot-b"))?,
        ];
        let mut c = workers[0].client()?;
        c.ok("session.reset", json!({}))?;
        for name in [OLD, FILE] {
            c.ok("session.save", json!({"path":dir.path().join(name)}))?;
        }
        ctx.state.owner = Some(0);
        Ok(App { workers, dir })
    }

    fn choices(&self, _: &App, ctx: &Ctx<Model>) -> Vec<Choice<Op>> {
        let mut choices = vec![Choice::exact(Op::Race)];
        for i in 0..2 {
            choices.extend([
                Choice::exact(Op::Open(i)).weight(3),
                Choice::exact(Op::ReadOnly(i)),
                Choice::exact(Op::Stale(i)),
                Choice::exact(Op::Close(i)),
            ]);
            if ctx.state.comparison[i] || ctx.state.owner == Some(i) {
                choices.push(Choice::exact(Op::Save(i)).weight(3));
            }
        }
        if let Some(i) = ctx.state.owner {
            choices.push(Choice::exact(Op::Crash(i)).weight(2));
        }
        choices
    }

    fn act(&self, app: &mut App, op: Op, ctx: &mut Ctx<Model>) -> Result<Value, Failure> {
        let root = app.dir.path();
        let file = root.join(FILE);
        let id = root.join("s09b");
        let snapshot = || -> Result<_, Failure> {
            Ok((
                fs::read(&file).map_err(fail)?,
                fs::read(root.join(".baku-edit/lineage.json")).map_err(fail)?,
            ))
        };
        let before = snapshot()?;
        let m = &mut ctx.state;
        let author_save = matches!(op, Op::Save(i) if m.owner == Some(i));
        match op {
            Op::Open(i) => {
                let reply = app.workers[i]
                    .client()?
                    .call("session.open", json!({"path":id}))?;
                if m.owner.is_some_and(|other| other != i) {
                    let error = reply.expect_err("collision", ErrorCode::InvalidState)?;
                    if !error.message.contains("SCENE_CHECKED_OUT") {
                        return Err(fail(error.message));
                    }
                } else {
                    reply.ok()?;
                    m.owner = Some(i);
                    m.comparison[i] = false;
                }
            }
            Op::ReadOnly(i) | Op::Stale(i) | Op::Close(i) => {
                let mut c = app.workers[i].client()?;
                let close = matches!(op, Op::Close(_));
                if close {
                    c.ok("session.reset", json!({}))?;
                } else {
                    let old = matches!(op, Op::Stale(_));
                    let params = if old {
                        json!({"path":root.join(OLD)})
                    } else {
                        json!({"path":id,"read_only":true})
                    };
                    let report = c.ok("session.open", params)?;
                    if report["read_only"] != true || old != report.get("stale_scene").is_some() {
                        return Err(fail(report));
                    }
                }
                m.comparison[i] = !close;
                if m.owner == Some(i) {
                    m.owner = None;
                }
            }
            Op::Save(i) => {
                let mut c = app.workers[i].client()?;
                let reply = c.call("session.save", json!({"path":file}))?;
                if author_save {
                    reply.ok()?;
                } else {
                    reply.expect_err("read only", ErrorCode::InvalidState)?;
                }
            }
            Op::Crash(i) => {
                let d = &mut app.workers[i];
                if !d.signal(SIGKILL)
                    || !crate::harness::sup_shim::wait_gone(
                        d.life_lock(),
                        Instant::now() + Duration::from_secs(5),
                    )
                {
                    return Err(fail("failed to kill worker"));
                }
                // Claim before restarting the dead worker or cleaning its files.
                app.workers[1 - i]
                    .client()?
                    .ok("session.open", json!({"path":id}))?;
                app.workers[i] = Daemon::start(
                    &ctx.host,
                    DaemonOpts::direct(&format!("replacement{}", ctx.step)),
                )?;
                m.owner = Some(1 - i);
                m.comparison = [false; 2];
            }
            Op::Race => {
                for d in &app.workers {
                    d.client()?.ok("session.reset", json!({}))?;
                }
                let mut a = app.workers[0].client()?;
                let mut b = app.workers[1].client()?;
                let (left, right) = std::thread::scope(|s| {
                    let other = s.spawn(|| a.call("session.open", json!({"path":id})));
                    let right = b.call("session.open", json!({"path":file}));
                    (other.join().unwrap(), right)
                });
                let (left, right) = (left?, right?);
                if left.is_ok() == right.is_ok() {
                    return Err(fail(format!("{left:?} {right:?}")));
                }
                m.owner = Some(usize::from(right.is_ok()));
                m.comparison = [false; 2];
                if left.is_ok() { right } else { left }
                    .expect_err("race", ErrorCode::InvalidState)?;
            }
        }
        if !author_save && snapshot()? != before {
            return Err(fail("unexpected source or lineage write"));
        }
        Ok(json!(m))
    }

    fn daemons<'a>(&self, app: &'a mut App) -> Vec<&'a mut Daemon> {
        app.workers.iter_mut().collect()
    }
}
