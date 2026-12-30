//! M-BB-02-1: daemon lifecycle model-based test (black-box, GPU-free).
//!
//! The model tracks whether a direct `ba-daemon` session is running, its PID, the life-lock
//! holder, the socket ownership, and the set of trial-created mesh objects. Actions start,
//! mutate, reset, ping, hard-crash (SIGKILL) and cleanly shut down the daemon. After every
//! action `check` verifies the physical world against the model: life lock held iff running
//! with the model's PID, process liveness, socket existence rules (gone after clean stop,
//! allowed to remain after a crash), ping contract, and the exact scene object set.
//!
//! Planted bug `drop-scene-mutation`: `Mutate` updates the model but skips the real
//! `mesh.from_buffers` call, so `check` catches the mismatch at `M-BB-02-1@scene`.

use ba_tear_bb::locks::{
    is_flock_held, life_lock_path, lock_holder_pid, process_alive, socket_path_for,
};
use ba_tear_bb::{AppTest, Choice, Ctx, Daemon, DaemonOpts, Sandbox, test};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::fs;
use tear_host::{ErasedTest, Failure, TestInfo, g};

const BUG: &str = "drop-scene-mutation";
const SESSION: &str = "mbt-t02";

pub fn tests() -> Vec<Box<dyn ErasedTest>> {
    if ba_tear_bb::gpu_enabled() {
        return Vec::new();
    }
    vec![test(DaemonLifecycle)]
}

struct DaemonLifecycle;

#[derive(Debug, Serialize)]
struct LifecycleState {
    running: bool,
    pid: Option<u32>,
    last_pid: Option<u32>,
    scene_objects: Vec<String>,
    /// True after a clean stop (socket must be gone); after a crash the socket file may
    /// legitimately remain until the next start replaces it.
    socket_should_be_gone: bool,
}

impl Default for LifecycleState {
    fn default() -> Self {
        Self {
            running: false,
            pid: None,
            last_pid: None,
            scene_objects: Vec::new(),
            socket_should_be_gone: true,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "op")]
enum Op {
    Start,
    Mutate { name: String },
    Reset,
    Ping,
    Crash,
    Shutdown,
}

struct LifecycleApp {
    // Field order matters for drop order: the daemon handle must be dropped before its sandbox.
    daemon: Option<Daemon>,
    sb: Sandbox,
}

const MESH_OBJECTS: [&str; 3] = ["T02M0", "T02M1", "T02M2"];
const TRIANGLE: [f64; 9] = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0];

impl AppTest for DaemonLifecycle {
    type App = LifecycleApp;
    type Action = Op;
    type Reply = Value;
    type State = LifecycleState;

    fn info(&self) -> TestInfo {
        TestInfo {
            id: "bb_t02_daemon_lifecycle".into(),
            description: Some(
                "M-BB-02-1: direct daemon start/mutate/reset/ping/SIGKILL/clean shutdown \
                 against lock, process, socket and scene models"
                    .into(),
            ),
            max_steps: Some(10),
            bug: Some(BUG.into()),
            ..Default::default()
        }
    }

    fn open(&self, _ctx: &mut Ctx<Self::State>) -> Result<Self::App, Failure> {
        let sb = Sandbox::new("bb-t02")
            .map_err(|e| Failure::assert("M-BB-02-1@open", format!("{e:#}")))?;
        Ok(LifecycleApp { daemon: None, sb })
    }

    fn choices(&self, _app: &Self::App, ctx: &Ctx<Self::State>) -> Vec<Choice<Self::Action>> {
        let mut out = Vec::new();
        if ctx.state.running {
            let available: Vec<&str> = MESH_OBJECTS
                .into_iter()
                .filter(|name| !ctx.state.scene_objects.iter().any(|o| o == name))
                .collect();
            if !available.is_empty() {
                out.push(
                    Choice::generated(
                        "Mutate",
                        g::object([
                            ("op", g::constant("Mutate")),
                            ("name", g::element(available)),
                        ]),
                    )
                    .weight(6),
                );
            }
            out.push(Choice::exact(Op::Reset).weight(3));
            out.push(Choice::exact(Op::Ping).weight(3));
            out.push(Choice::exact(Op::Crash).weight(2));
            out.push(Choice::exact(Op::Shutdown).weight(4));
        } else {
            out.push(Choice::exact(Op::Start).weight(6));
        }
        out
    }

    fn act(
        &self,
        app: &mut Self::App,
        action: Self::Action,
        ctx: &mut Ctx<Self::State>,
    ) -> Result<Self::Reply, Failure> {
        match action {
            Op::Start => {
                if ctx.state.running {
                    return Ok(json!({"already_running": true}));
                }
                if app.daemon.is_some() {
                    return Err(Failure::assert(
                        "M-BB-02-1@state",
                        "daemon handle present while the model says stopped",
                    ));
                }
                let daemon = Daemon::start_in(
                    &app.sb,
                    DaemonOpts::direct(SESSION).idle_shutdown(0),
                )
                .map_err(|e| Failure::assert("M-BB-02-1@start", format!("{e}")))?;
                let pid = daemon.pid();
                let mut client = daemon.client()?;
                let pong = client
                    .call("session.ping", json!({}))?
                    .expect_ok("M-BB-02-1")?;
                if pong["pong"] != json!(true)
                    || pong["session_id"] != json!(SESSION)
                    || pong["protocol"] != json!(6)
                {
                    return Err(Failure::assert(
                        "M-BB-02-1@start",
                        format!("unexpected start ping: {pong}"),
                    ));
                }
                ctx.state.running = true;
                ctx.state.pid = Some(pid);
                ctx.state.last_pid = Some(pid);
                ctx.state.scene_objects.clear();
                ctx.state.socket_should_be_gone = false;
                app.daemon = Some(daemon);
                Ok(json!({"pid": pid}))
            }
            Op::Mutate { name } => {
                if !ctx.state.running {
                    return Err(Failure::assert(
                        "M-BB-02-1@state",
                        "Mutate sent while the model says stopped",
                    ));
                }
                if !ctx.state.scene_objects.iter().any(|o| o == &name) {
                    if !ctx.bug(BUG) {
                        let daemon = app.daemon.as_ref().ok_or_else(|| {
                            Failure::assert("M-BB-02-1@state", "no daemon handle for Mutate")
                        })?;
                        let mut client = daemon.client()?;
                        client
                            .call(
                                "mesh.from_buffers",
                                json!({"name": name, "positions": TRIANGLE}),
                            )?
                            .expect_ok("M-BB-02-1")?;
                    }
                    ctx.state.scene_objects.push(name.clone());
                    ctx.state.scene_objects.sort();
                }
                Ok(json!({"objects": ctx.state.scene_objects.clone()}))
            }
            Op::Reset => {
                if !ctx.state.running {
                    return Err(Failure::assert(
                        "M-BB-02-1@state",
                        "Reset sent while the model says stopped",
                    ));
                }
                let daemon = app.daemon.as_ref().ok_or_else(|| {
                    Failure::assert("M-BB-02-1@state", "no daemon handle for Reset")
                })?;
                let mut client = daemon.client()?;
                client
                    .call(
                        "session.reset",
                        json!({"width": 64, "height": 64, "samples": 1}),
                    )?
                    .expect_ok("M-BB-02-1")?;
                ctx.state.scene_objects.clear();
                Ok(json!({"reset": true}))
            }
            Op::Ping => {
                if !ctx.state.running {
                    return Err(Failure::assert(
                        "M-BB-02-1@state",
                        "Ping sent while the model says stopped",
                    ));
                }
                let daemon = app.daemon.as_ref().ok_or_else(|| {
                    Failure::assert("M-BB-02-1@state", "no daemon handle for Ping")
                })?;
                let mut client = daemon.client()?;
                let pong = client
                    .call("session.ping", json!({}))?
                    .expect_ok("M-BB-02-1")?;
                Ok(json!({"pong": pong["pong"], "pid": pong["pid"]}))
            }
            Op::Crash => {
                if !ctx.state.running {
                    return Err(Failure::assert(
                        "M-BB-02-1@state",
                        "Crash sent while the model says stopped",
                    ));
                }
                let mut daemon = app.daemon.take().ok_or_else(|| {
                    Failure::assert("M-BB-02-1@state", "no daemon handle for Crash")
                })?;
                daemon.kill_hard();
                drop(daemon);
                ctx.state.last_pid = ctx.state.pid.take();
                ctx.state.running = false;
                ctx.state.scene_objects.clear();
                ctx.state.socket_should_be_gone = false;
                Ok(json!({"crashed": true}))
            }
            Op::Shutdown => {
                if !ctx.state.running {
                    return Err(Failure::assert(
                        "M-BB-02-1@state",
                        "Shutdown sent while the model says stopped",
                    ));
                }
                let mut daemon = app.daemon.take().ok_or_else(|| {
                    Failure::assert("M-BB-02-1@state", "no daemon handle for Shutdown")
                })?;
                daemon
                    .finish()
                    .map_err(|e| Failure::assert("M-ALL-3@shutdown", format!("{e}")))?;
                drop(daemon);
                ctx.state.last_pid = ctx.state.pid.take();
                ctx.state.running = false;
                ctx.state.scene_objects.clear();
                ctx.state.socket_should_be_gone = true;
                Ok(json!({"shutdown": true}))
            }
        }
    }

    fn check(&self, app: &Self::App, ctx: &Ctx<Self::State>) -> Result<(), Failure> {
        let lock = life_lock_path(&app.sb.runtime_dir, SESSION);
        let socket = socket_path_for(&app.sb.runtime_dir, SESSION);
        if ctx.state.running {
            let pid = ctx.state.pid.ok_or_else(|| {
                Failure::assert("M-BB-02-1@state", "model says running without a pid")
            })?;
            let daemon = app.daemon.as_ref().ok_or_else(|| {
                Failure::assert("M-BB-02-1@state", "model says running without a daemon handle")
            })?;
            if !is_flock_held(&lock) {
                return Err(Failure::assert(
                    "M-BB-02-1@lock",
                    format!("life lock {} is not held while pid {pid} runs", lock.display()),
                ));
            }
            if lock_holder_pid(&lock) != Some(pid) {
                return Err(Failure::mismatch(
                    "M-BB-02-1@lock",
                    pid,
                    lock_holder_pid(&lock),
                ));
            }
            if !process_alive(pid) {
                return Err(Failure::assert(
                    "M-BB-02-1@process",
                    format!("daemon pid {pid} is not alive"),
                ));
            }
            if daemon.pid() != pid {
                return Err(Failure::mismatch("M-BB-02-1@pid", pid, daemon.pid()));
            }
            if fs::symlink_metadata(&socket).is_err() {
                return Err(Failure::assert(
                    "M-BB-02-1@socket",
                    format!("socket {} missing while daemon runs", socket.display()),
                ));
            }
            let mut client = daemon.client()?;
            let pong = client
                .call("session.ping", json!({}))?
                .expect_ok("M-BB-02-1")?;
            if pong["pong"] != json!(true)
                || pong["session_id"] != json!(SESSION)
                || pong["protocol"] != json!(6)
                || pong["pid"].as_u64() != Some(u64::from(pid))
            {
                return Err(Failure::assert(
                    "M-BB-02-1@ping",
                    format!("ping does not match model: {pong}"),
                ));
            }
            let inspect = client
                .call(
                    "scene.inspect",
                    json!({"type_filter": "MESH", "name_prefix": "T02M", "limit": 100}),
                )?
                .expect_ok("M-BB-02-1")?;
            let mut observed: Vec<String> = inspect["objects"]
                .as_array()
                .map(|rows| {
                    rows.iter()
                        .filter_map(|row| row["name"].as_str().map(str::to_owned))
                        .collect()
                })
                .unwrap_or_default();
            observed.sort();
            let mut expected = ctx.state.scene_objects.clone();
            expected.sort();
            if observed != expected {
                return Err(Failure::mismatch("M-BB-02-1@scene", expected, observed));
            }
        } else {
            if app.daemon.is_some() {
                return Err(Failure::assert(
                    "M-BB-02-1@state",
                    "model says stopped but a daemon handle is still present",
                ));
            }
            if ctx.state.pid.is_some() {
                return Err(Failure::assert(
                    "M-BB-02-1@state",
                    "model says stopped but pid is still set",
                ));
            }
            if is_flock_held(&lock) {
                return Err(Failure::assert(
                    "M-BB-02-1@lock",
                    format!("life lock {} held while model says stopped", lock.display()),
                ));
            }
            if let Some(last) = ctx.state.last_pid
                && process_alive(last)
            {
                return Err(Failure::assert(
                    "M-BB-02-1@process",
                    format!("stopped daemon pid {last} is still alive"),
                ));
            }
            if ctx.state.socket_should_be_gone && fs::symlink_metadata(&socket).is_ok() {
                return Err(Failure::assert(
                    "M-BB-02-1@socket",
                    format!("socket {} survives a clean stop", socket.display()),
                ));
            }
        }
        Ok(())
    }

    fn daemons<'a>(&self, app: &'a mut Self::App) -> Vec<&'a mut Daemon> {
        app.daemon.iter_mut().collect()
    }
}

