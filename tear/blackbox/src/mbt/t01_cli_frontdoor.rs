//! T01 `cli_frontdoor` model-based tests (`ba-tear-bb`).
//!
//! - **M-BB-01-1** (`bb_t01_cli_config`): the CLI config front door
//!   (`config.set` typed flags + `config.get`) against an independent model of
//!   `log_level`, `gpu_slots` and `default_timeout_ms`. The planted bug
//!   `mbb01_config_skip_set` drops the CLI mutation while the model records it.
//! - **M-BB-01-2** (`bb_t01_cli_routing`): the config-enabled task store CLI
//!   (`task add`, `task set`, `task ready`) against an independent ready-frontier
//!   model. The planted bug `mbb01_tasks_skip_needs` drops `--needs` from
//!   `task add` while the model records the dependency.

use ba_tear_bb::{
    AppTest, Choice, CmdOut, Ctx, Daemon, DaemonOpts, Sandbox, gpu_enabled, has_legacy_ba_code,
    test,
};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::BTreeSet;
use std::fs;
use tear_host::{ErasedTest, Failure, TestInfo, g};

const BUG_CONFIG: &str = "mbb01_config_skip_set";
const BUG_ROUTING: &str = "mbb01_tasks_skip_needs";
const CFG_TOKEN: &str = "mbt01-config-token";

pub fn tests() -> Vec<Box<dyn ErasedTest>> {
    if gpu_enabled() {
        return Vec::new();
    }
    vec![test(CliConfigModel), test(CliRoutingModel)]
}

fn parse_out(out: &CmdOut, prop: &str) -> Result<Value, Failure> {
    out.expect_ok(prop)?;
    if let Some(code) = has_legacy_ba_code(&out.stdout).or_else(|| has_legacy_ba_code(&out.stderr)) {
        return Err(Failure::assert(
            prop.to_owned(),
            format!("unexpected legacy diagnostic code {code}"),
        ));
    }
    out.json()
        .map_err(|e| Failure::assert(prop.to_owned(), e.to_string()))
}

// ---------------------------------------------------------------------------
// M-BB-01-1: CLI config state machine
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, Default, Serialize)]
struct ConfigState {
    log_level: Option<String>,
    gpu_slots: Option<u32>,
    timeout_ms: Option<u32>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "op")]
enum ConfigOp {
    SetLog { level: String },
    SetSlots { slots: u32 },
    SetTimeout { ms: u32 },
    Read,
}

struct ConfigApp {
    daemon: Daemon,
    sb: Sandbox,
    socket: String,
}

fn config_cli(app: &ConfigApp, args: &[&str]) -> Result<CmdOut, Failure> {
    let mut full = vec!["--socket", app.socket.as_str(), "--token", CFG_TOKEN];
    full.extend_from_slice(args);
    app.sb
        .ba(&full)
        .map_err(|e| Failure::assert("M-BB-01-1@spawn", format!("{e:#}")))
}

struct CliConfigModel;

impl AppTest for CliConfigModel {
    type App = ConfigApp;
    type Action = ConfigOp;
    type Reply = Value;
    type State = ConfigState;

    fn info(&self) -> TestInfo {
        TestInfo {
            id: "bb_t01_cli_config".into(),
            description: Some(
                "M-BB-01-1: CLI config.set/config.get state machine for log_level, gpu_slots and default_timeout_ms against the independent model".into(),
            ),
            max_steps: Some(10),
            bug: Some(BUG_CONFIG.into()),
            ..Default::default()
        }
    }

    fn open(&self, _ctx: &mut Ctx<ConfigState>) -> Result<ConfigApp, Failure> {
        let sb = Sandbox::new("mbt01cfg")
            .map_err(|e| Failure::assert("M-BB-01-1@open", format!("{e:#}")))?;
        let daemon = Daemon::start_in(&sb, DaemonOpts::direct("mbtcfg").token(CFG_TOKEN))?;
        let socket = daemon.socket().to_string_lossy().into_owned();
        Ok(ConfigApp { daemon, sb, socket })
    }

    fn choices(&self, _app: &ConfigApp, _ctx: &Ctx<ConfigState>) -> Vec<Choice<ConfigOp>> {
        vec![
            Choice::generated(
                "set-log-level",
                g::object([
                    ("op", g::constant("SetLog")),
                    ("level", g::element(["trace", "debug", "info", "warn", "error"])),
                ]),
            )
            .weight(5),
            Choice::generated(
                "set-gpu-slots",
                g::object([
                    ("op", g::constant("SetSlots")),
                    ("slots", g::int(1, 8)),
                ]),
            )
            .weight(5),
            Choice::generated(
                "set-timeout",
                g::object([
                    ("op", g::constant("SetTimeout")),
                    ("ms", g::int(1000, 9000)),
                ]),
            )
            .weight(4),
            Choice::exact(ConfigOp::Read).weight(2),
        ]
    }

    fn act(
        &self,
        app: &mut ConfigApp,
        action: ConfigOp,
        ctx: &mut Ctx<ConfigState>,
    ) -> Result<Value, Failure> {
        match action {
            ConfigOp::SetLog { level } => {
                if !ctx.bug(BUG_CONFIG) {
                    let out = config_cli(app, &["config.set", "--log_level", &level])?;
                    parse_out(&out, "M-BB-01-1@set-log")?;
                }
                ctx.state.log_level = Some(level);
                Ok(json!({"op": "SetLog"}))
            }
            ConfigOp::SetSlots { slots } => {
                if !ctx.bug(BUG_CONFIG) {
                    let slots_s = slots.to_string();
                    let out = config_cli(app, &["config.set", "--gpu_slots", &slots_s])?;
                    parse_out(&out, "M-BB-01-1@set-slots")?;
                }
                ctx.state.gpu_slots = Some(slots);
                Ok(json!({"op": "SetSlots"}))
            }
            ConfigOp::SetTimeout { ms } => {
                if !ctx.bug(BUG_CONFIG) {
                    let ms_s = ms.to_string();
                    let out =
                        config_cli(app, &["config.set", "--default_timeout_ms", &ms_s])?;
                    parse_out(&out, "M-BB-01-1@set-timeout")?;
                }
                ctx.state.timeout_ms = Some(ms);
                Ok(json!({"op": "SetTimeout"}))
            }
            ConfigOp::Read => {
                let out = config_cli(app, &["config.get"])?;
                parse_out(&out, "M-BB-01-1@read")
            }
        }
    }

    fn check(&self, app: &ConfigApp, ctx: &Ctx<ConfigState>) -> Result<(), Failure> {
        let out = config_cli(app, &["config.get"])?;
        let got = parse_out(&out, "M-BB-01-1@check")?;
        let cfg = &got["config"];
        if let Some(level) = &ctx.state.log_level {
            let observed = cfg["log_level"].clone();
            if observed != json!(level) {
                return Err(Failure::mismatch(
                    "M-BB-01-1@log_level",
                    json!(level),
                    observed,
                ));
            }
        }
        if let Some(slots) = ctx.state.gpu_slots {
            let observed = cfg["gpu_slots"].clone();
            if observed != json!(slots) {
                return Err(Failure::mismatch(
                    "M-BB-01-1@gpu_slots",
                    json!(slots),
                    observed,
                ));
            }
        }
        if let Some(ms) = ctx.state.timeout_ms {
            let observed = cfg["default_timeout_ms"].clone();
            if observed != json!(ms) {
                return Err(Failure::mismatch(
                    "M-BB-01-1@default_timeout_ms",
                    json!(ms),
                    observed,
                ));
            }
        }
        Ok(())
    }

    fn observe(&self, app: &ConfigApp) -> Value {
        json!({"session": app.daemon.session()})
    }

    fn daemons<'a>(&self, app: &'a mut ConfigApp) -> Vec<&'a mut Daemon> {
        vec![&mut app.daemon]
    }
}

// ---------------------------------------------------------------------------
// M-BB-01-2: task store CLI routing and ready frontier
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, Serialize)]
struct TaskModel {
    id: String,
    needs: Vec<String>,
    state: String,
}

#[derive(Clone, Debug, Default, Serialize)]
struct RoutingState {
    tasks: Vec<TaskModel>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "op")]
enum RouteOp {
    Add { needs_prev: bool, title: String },
    SetDone { index: u32 },
    SetOpen { index: u32 },
    Check,
}

struct RouteApp {
    sb: Sandbox,
}

fn route_cli(app: &RouteApp, args: &[&str]) -> Result<CmdOut, Failure> {
    app.sb
        .ba_env(args, &[("BAKU_TASKS", None)])
        .map_err(|e| Failure::assert("M-BB-01-2@spawn", format!("{e:#}")))
}

struct CliRoutingModel;

impl AppTest for CliRoutingModel {
    type App = RouteApp;
    type Action = RouteOp;
    type Reply = Value;
    type State = RoutingState;

    fn info(&self) -> TestInfo {
        TestInfo {
            id: "bb_t01_cli_routing".into(),
            description: Some(
                "M-BB-01-2: config-enabled task CLI state machine (add/set/ready) checked against an independent ready-frontier model".into(),
            ),
            max_steps: Some(12),
            bug: Some(BUG_ROUTING.into()),
            ..Default::default()
        }
    }

    fn open(&self, _ctx: &mut Ctx<RoutingState>) -> Result<RouteApp, Failure> {
        let sb = Sandbox::new("mbt01route")
            .map_err(|e| Failure::assert("M-BB-01-2@open", format!("{e:#}")))?;
        let cfg = sb.config_home.join("baku/config.json");
        fs::create_dir_all(cfg.parent().expect("config parent"))
            .map_err(|e| Failure::assert("M-BB-01-2@open", format!("mkdir config: {e}")))?;
        fs::write(&cfg, b"{\"tasks\":true}\n")
            .map_err(|e| Failure::assert("M-BB-01-2@open", format!("write config: {e}")))?;
        Ok(RouteApp { sb })
    }

    fn choices(&self, _app: &RouteApp, ctx: &Ctx<RoutingState>) -> Vec<Choice<RouteOp>> {
        let mut out = vec![
            Choice::generated(
                "add-task",
                g::object([
                    ("op", g::constant("Add")),
                    ("needs_prev", g::boolean()),
                    ("title", g::alphanumeric().min_len(1).max_len(6)),
                ]),
            )
            .weight(6),
            Choice::exact(RouteOp::Check).weight(1),
        ];
        for (index, task) in ctx.state.tasks.iter().enumerate().take(4) {
            if task.state == "done" {
                out.push(Choice::exact(RouteOp::SetOpen { index: index as u32 }).weight(1));
            } else {
                out.push(Choice::exact(RouteOp::SetDone { index: index as u32 }).weight(2));
            }
        }
        out
    }

    fn act(
        &self,
        app: &mut RouteApp,
        action: RouteOp,
        ctx: &mut Ctx<RoutingState>,
    ) -> Result<Value, Failure> {
        match action {
            RouteOp::Add { needs_prev, title } => {
                let prev = if needs_prev {
                    ctx.state.tasks.last().map(|t| t.id.clone())
                } else {
                    None
                };
                let mut args: Vec<String> = vec![
                    "task".into(),
                    "add".into(),
                    title.clone(),
                    "--as".into(),
                    "worker".into(),
                ];
                let model_needs = match &prev {
                    Some(id) => {
                        if !ctx.bug(BUG_ROUTING) {
                            args.push("--needs".into());
                            args.push(id.clone());
                        }
                        vec![id.clone()]
                    }
                    None => Vec::new(),
                };
                let refs: Vec<&str> = args.iter().map(String::as_str).collect();
                let out = route_cli(app, &refs)?;
                let v = parse_out(&out, "M-BB-01-2@add")?;
                let id = v["id"]
                    .as_str()
                    .ok_or_else(|| Failure::assert("M-BB-01-2@add", format!("missing id: {v}")))?;
                let expected_id = format!("t{}", ctx.state.tasks.len() + 1);
                if id != expected_id {
                    return Err(Failure::mismatch(
                        "M-BB-01-2@id",
                        json!(expected_id),
                        json!(id),
                    ));
                }
                if v["state"] != json!("open") {
                    return Err(Failure::mismatch(
                        "M-BB-01-2@add-state",
                        json!("open"),
                        v["state"].clone(),
                    ));
                }
                if v["title"] != json!(title) {
                    return Err(Failure::mismatch(
                        "M-BB-01-2@title",
                        json!(title),
                        v["title"].clone(),
                    ));
                }
                ctx.state.tasks.push(TaskModel {
                    id: id.to_owned(),
                    needs: model_needs,
                    state: "open".into(),
                });
                Ok(v)
            }
            RouteOp::SetDone { index } => set_route_state(app, ctx, index, "done"),
            RouteOp::SetOpen { index } => set_route_state(app, ctx, index, "open"),
            RouteOp::Check => Ok(json!({"op": "Check"})),
        }
    }

    fn check(&self, app: &RouteApp, ctx: &Ctx<RoutingState>) -> Result<(), Failure> {
        let out = route_cli(app, &["task", "ready"])?;
        let v = parse_out(&out, "M-BB-01-2@ready")?;
        let mut observed: Vec<String> = v["ready"]
            .as_array()
            .map(|items| {
                items
                    .iter()
                    .filter_map(Value::as_str)
                    .map(str::to_owned)
                    .collect()
            })
            .unwrap_or_default();
        observed.sort();
        let done: BTreeSet<String> = ctx
            .state
            .tasks
            .iter()
            .filter(|t| t.state == "done")
            .map(|t| t.id.clone())
            .collect();
        let mut expected: Vec<String> = ctx
            .state
            .tasks
            .iter()
            .filter(|t| {
                t.state == "open" && t.needs.iter().all(|need| done.contains(need.as_str()))
            })
            .map(|t| t.id.clone())
            .collect();
        expected.sort();
        if expected != observed {
            return Err(Failure::mismatch("M-BB-01-2@ready", expected, observed));
        }
        Ok(())
    }

    fn observe(&self, app: &RouteApp) -> Value {
        json!({"runtime": app.sb.runtime_dir.to_string_lossy().into_owned()})
    }
}

fn set_route_state(
    app: &RouteApp,
    ctx: &mut Ctx<RoutingState>,
    index: u32,
    state: &str,
) -> Result<Value, Failure> {
    let id = ctx
        .state
        .tasks
        .get(index as usize)
        .map(|t| t.id.clone())
        .ok_or_else(|| {
            Failure::assert("M-BB-01-2@index", format!("task index {index} out of range"))
        })?;
    let out = route_cli(app, &["task", "set", &id, "--as", "worker", "--state", state])?;
    let v = parse_out(&out, "M-BB-01-2@set")?;
    if v["state"] != json!(state) {
        return Err(Failure::mismatch(
            "M-BB-01-2@set-state",
            json!(state),
            v["state"].clone(),
        ));
    }
    if let Some(task) = ctx.state.tasks.get_mut(index as usize) {
        task.state = state.to_owned();
    }
    Ok(v)
}
