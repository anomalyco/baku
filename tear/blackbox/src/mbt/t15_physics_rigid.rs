//! M-BB-15-1 — rigid.presets / rigid.solve validation and document-atomicity
//! state machine (GPU-free black-box model).

use ba_tear_bb::oracles::file_sha256;
use ba_tear_bb::{AppTest, Choice, Ctx, Daemon, DaemonOpts, Sandbox, test};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::path::Path;
use tear_host::{ErasedTest, Failure, TestInfo, g};

const PID: &str = "M-BB-15-1";
const BUG: &str = "rigid_request_arg_corrupt";
const SESSION: &str = "t15mbt";

pub fn tests() -> Vec<Box<dyn ErasedTest>> {
    if ba_tear_bb::gpu_enabled() {
        return Vec::new();
    }
    vec![test(RigidValidationModel)]
}

#[derive(Default, Serialize, Deserialize)]
struct State {
    doc_sha: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "op")]
enum Op {
    Presets,
    Solve {
        frame_start: i64,
        frame_end: i64,
        frame_step: i64,
        preset: i64,
        solver: i64,
        to_keyframes: bool,
        objects_floor: bool,
    },
    SaveCheck,
}

struct App {
    daemon: Daemon,
    sb: Sandbox,
    session: String,
}

fn hash_file(path: &Path) -> Result<String, Failure> {
    file_sha256(path).map_err(|e| Failure::assert(format!("{PID}@sha"), format!("{e:#}")))
}

fn doc_hash(app: &App, tag: &str) -> Result<String, Failure> {
    let path = app.sb.path(format!("mbt-{tag}.blend"));
    let ps = path.to_string_lossy().into_owned();
    let mut client = app
        .daemon
        .client()
        .map_err(|e| Failure::assert(format!("{PID}@client"), e.to_string()))?;
    client
        .ok("session.save", json!({"path": ps, "copy": true}))
        .map_err(|e| Failure::assert(format!("{PID}@save"), e.to_string()))?;
    hash_file(&path)
}

fn expected_solve_code(start: i64, end: i64, step: i64, preset: i64, solver: i64) -> &'static str {
    if end < start || !(1..=1000).contains(&step) || preset >= 3 || solver >= 3 {
        "VALIDATION_ERROR"
    } else {
        "INVALID_STATE"
    }
}

struct RigidValidationModel;

impl AppTest for RigidValidationModel {
    type App = App;
    type Action = Op;
    type Reply = Value;
    type State = State;

    fn info(&self) -> TestInfo {
        TestInfo {
            id: "bb_t15_physics_rigid".into(),
            description: Some(
                "M-BB-15-1: rigid.presets and rigid.solve fail-closed validation preserve the document"
                    .into(),
            ),
            max_steps: Some(8),
            bug: Some(BUG.into()),
            ..Default::default()
        }
    }

    fn open(&self, ctx: &mut Ctx<Self::State>) -> Result<Self::App, Failure> {
        let sb = Sandbox::new("t15-mbt")
            .map_err(|e| Failure::assert(format!("{PID}@sandbox"), format!("{e:#}")))?;
        let daemon = Daemon::start_in(&sb, DaemonOpts::supervised(SESSION))
            .map_err(|e| Failure::assert(format!("{PID}@daemon"), e.to_string()))?;
        let app = App {
            daemon,
            sb,
            session: SESSION.to_owned(),
        };
        ctx.state.doc_sha = doc_hash(&app, "open")?;
        Ok(app)
    }

    fn choices(&self, _app: &Self::App, _ctx: &Ctx<Self::State>) -> Vec<Choice<Self::Action>> {
        vec![
            Choice::generated(
                "Solve",
                g::object([
                    ("op", g::constant("Solve")),
                    ("frame_start", g::int(-2, 12)),
                    ("frame_end", g::int(-2, 12)),
                    ("frame_step", g::element([0i64, 1, 2, 4, 1000, 1001])),
                    ("preset", g::int(0, 3)),
                    ("solver", g::int(0, 3)),
                    ("to_keyframes", g::boolean()),
                    ("objects_floor", g::boolean()),
                ]),
            )
            .weight(8),
            Choice::exact(Op::Presets).weight(3),
            Choice::exact(Op::SaveCheck).weight(2),
        ]
    }

    fn act(
        &self,
        app: &mut Self::App,
        action: Self::Action,
        ctx: &mut Ctx<Self::State>,
    ) -> Result<Self::Reply, Failure> {
        match action {
            Op::Presets => {
                let out = app
                    .sb
                    .ba_json(&app.session, "rigid.presets", &json!({}))
                    .map_err(|e| Failure::assert(format!("{PID}@presets-run"), format!("{e:#}")))?;
                out.expect_ok(PID)?;
                let result = out.result().map_err(|e| {
                    Failure::assert(format!("{PID}@presets-json"), format!("{e:#}"))
                })?;
                let expected = json!({"presets": ["preview", "balanced", "quality"]});
                if result != expected {
                    return Err(Failure::mismatch(
                        format!("{PID}@presets-result"),
                        expected,
                        result,
                    ));
                }
                Ok(result)
            }
            Op::Solve {
                frame_start,
                frame_end,
                frame_step,
                preset,
                solver,
                to_keyframes,
                objects_floor,
            } => {
                let preset_names = ["preview", "balanced", "quality", "ultra"];
                let solver_names = ["AUTO", "GPU", "BULLET", "CPU"];
                let p_idx = usize::try_from(preset)
                    .ok()
                    .filter(|i| *i < preset_names.len())
                    .unwrap_or(3);
                let s_idx = usize::try_from(solver)
                    .ok()
                    .filter(|i| *i < solver_names.len())
                    .unwrap_or(3);
                let mut preset_name = preset_names[p_idx];
                let solver_name = solver_names[s_idx];
                let expected =
                    expected_solve_code(frame_start, frame_end, frame_step, preset, solver);
                if ctx.bug(BUG) && expected == "INVALID_STATE" {
                    preset_name = "ultra";
                }
                let mut params = json!({
                    "frame_start": frame_start,
                    "frame_end": frame_end,
                    "frame_step": frame_step,
                    "rigid_preset": preset_name,
                    "solver": solver_name,
                    "to_keyframes": to_keyframes,
                });
                if objects_floor {
                    params["objects"] = json!(["Floor"]);
                }
                let out = app
                    .sb
                    .ba_json(&app.session, "rigid.solve", &params)
                    .map_err(|e| Failure::assert(format!("{PID}@solve-run"), format!("{e:#}")))?;
                out.expect_err(PID)?;
                let envelope = out
                    .err_json()
                    .map_err(|e| Failure::assert(format!("{PID}@solve-json"), format!("{e:#}")))?;
                let err = envelope.get("error").unwrap_or(&envelope);
                let code = err
                    .get("code")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_owned();
                let exit = out.code.unwrap_or(-1);
                let want_exit = if expected == "VALIDATION_ERROR" { 2 } else { 5 };
                if code != expected {
                    return Err(Failure::mismatch(
                        format!("{PID}@solve-code"),
                        expected,
                        code,
                    ));
                }
                if exit != want_exit {
                    return Err(Failure::mismatch(
                        format!("{PID}@solve-exit"),
                        want_exit,
                        exit,
                    ));
                }
                Ok(json!({"code": code, "exit": exit}))
            }
            Op::SaveCheck => {
                let actual = doc_hash(app, "action")?;
                if actual != ctx.state.doc_sha {
                    return Err(Failure::mismatch(
                        format!("{PID}@save-hash"),
                        ctx.state.doc_sha.clone(),
                        actual,
                    ));
                }
                Ok(json!({"sha256": actual}))
            }
        }
    }

    fn check(&self, app: &Self::App, ctx: &Ctx<Self::State>) -> Result<(), Failure> {
        let actual = doc_hash(app, "check")?;
        if actual != ctx.state.doc_sha {
            return Err(Failure::mismatch(
                format!("{PID}@doc-hash"),
                ctx.state.doc_sha.clone(),
                actual,
            ));
        }
        Ok(())
    }

    fn daemons<'a>(&self, app: &'a mut Self::App) -> Vec<&'a mut Daemon> {
        vec![&mut app.daemon]
    }
}
