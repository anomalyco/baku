//! M-BB-11-1: Look-dev lint, camera fit and spatial query state machine.
//!
//! Drives a real isolated daemon through Blood scene edits, analytic clearance
//! and section probes, camera.fit framing and scene.lint baseline/policy
//! checks. The model recomputes box gaps, cross-section area/perimeter, fitted
//! fill and lint error/warning counts from first principles and verifies them
//! through live daemon replies.
//!
//! Planted bug: `lint-baseline-ignored` calls scene.lint without the saved
//! baseline, so a known overlapping pair is reported as a fresh finding.

use ba_tear_bb::{AppTest, Choice, Ctx, Daemon, DaemonOpts, Sandbox, test};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::path::PathBuf;
use tear_host::{ErasedTest, Failure, TestInfo, g};

const BUG: &str = "lint-baseline-ignored";

const INIT_BLOOD: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let bx = baku.arg_f32("bx", 0.9)
    let _ = s.box("A", 1.0, 1.0, 1.0)?
    let _ = s.box("B", 1.0, 1.0, 1.0)?.at(bx, 0.0, 0.0)?
    s.shot(baku.Shot { frame: 0u32, name: "Main", camera: baku.camera(50.0).at(0.0, -5.0, 1.2).look_at(0.0, 0.0, 0.0) })?
    s.frame(0u32)?
}
"#;

const MOVE_BLOOD: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let bx = baku.arg_f32("bx", 0.9)
    let b = s.object("B")?
    let _ = b.at(bx, 0.0, 0.0)?
}
"#;

pub fn tests() -> Vec<Box<dyn ErasedTest>> {
    if ba_tear_bb::gpu_enabled() {
        return Vec::new();
    }
    vec![test(LookdevModel)]
}

struct App {
    // Daemon must drop before the sandbox that owns its runtime directory.
    daemon: Daemon,
    sb: Sandbox,
    baseline: PathBuf,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
struct Model {
    b_mm: i64,
    baseline_saved: bool,
    last_baseline_findings: Option<i64>,
    last_baseline_errors: Option<i64>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "op")]
enum Op {
    MoveB { b_mm: u32 },
    Clearance,
    Section { cut_mm: i32 },
    FitCamera { fill_pct: u32 },
    LintCurrent,
    SaveBaseline,
    LintBaseline,
    BadClearance,
    Reset,
}

struct LookdevModel;

fn expected_clearance(b_mm: i64) -> (f64, f64, &'static str) {
    let signed = if b_mm < 1000 {
        -(1000 - b_mm) as f64
    } else {
        (b_mm - 1000) as f64
    };
    let gap = signed.max(0.0);
    let state = if b_mm < 1000 {
        "INTERSECTING"
    } else if b_mm <= 1001 {
        "CONTACT"
    } else if b_mm <= 1010 {
        "NEAR_GAP"
    } else {
        "DISJOINT"
    };
    (gap, signed, state)
}

fn expected_lint(b_mm: i64) -> (i64, i64) {
    let errors = if b_mm < 1000 { 1 } else { 0 };
    let warnings = if b_mm > 1000 && b_mm <= 1010 { 1 } else { 0 };
    (errors, warnings)
}

fn check_clearance(out: &Value, gap: f64, signed: f64, state: &str, at: &str) -> Result<(), Failure> {
    let got_state = out["state"].as_str().unwrap_or("");
    if got_state != state {
        return Err(Failure::mismatch(at, state, got_state));
    }
    let got_gap = out["gap_mm"].as_f64().unwrap_or(f64::NAN);
    if (got_gap - gap).abs() > 1e-3 {
        return Err(Failure::mismatch(at, gap, got_gap));
    }
    let got_signed = out["signed_distance_mm"].as_f64().unwrap_or(f64::NAN);
    if (got_signed - signed).abs() > 1e-3 {
        return Err(Failure::mismatch(at, signed, got_signed));
    }
    Ok(())
}

fn check_lint_counts(out: &Value, errors: i64, warnings: i64, at: &str) -> Result<(), Failure> {
    let got_errors = out["errors"].as_i64().unwrap_or(-1);
    let got_warnings = out["warnings"].as_i64().unwrap_or(-1);
    if got_errors != errors || got_warnings != warnings {
        return Err(Failure::mismatch(
            at,
            format!("errors={errors} warnings={warnings}"),
            format!("errors={got_errors} warnings={got_warnings}"),
        ));
    }
    Ok(())
}

impl AppTest for LookdevModel {
    type App = App;
    type Action = Op;
    type Reply = Value;
    type State = Model;

    fn info(&self) -> TestInfo {
        TestInfo {
            id: "bb_t11_lookdev_cameras".into(),
            description: Some(
                "M-BB-11-1: lint baseline, camera fit and spatial clearance/section state machine".into(),
            ),
            max_steps: Some(9),
            bug: Some(BUG.into()),
            ..Default::default()
        }
    }

    fn open(&self, ctx: &mut Ctx<Self::State>) -> Result<App, Failure> {
        let sb = Sandbox::new("bb-t11-mbt").map_err(|e| {
            Failure::assert("M-BB-11-1@open", format!("create sandbox: {e:#}"))
        })?;
        let daemon = Daemon::start_in(&sb, DaemonOpts::direct("bbt11")).map_err(|f| {
            Failure::assert("M-BB-11-1@open", format!("start daemon: {f:?}"))
        })?;
        let baseline = sb.path("lint-baseline.json");
        let app = App { daemon, sb, baseline };
        let cwd = app.sb.work_dir.to_string_lossy().into_owned();
        let mut client = app.daemon.client()?;
        let _ = client.ok("session.reset", json!({}))?;
        let _ = client.ok(
            "program.run",
            json!({
                "code": INIT_BLOOD,
                "args": ["bx=0.9"],
                "cwd": cwd,
                "include_qa": false,
            }),
        )?;
        ctx.state.b_mm = 900;
        Ok(app)
    }

    fn choices(&self, _app: &Self::App, ctx: &Ctx<Self::State>) -> Vec<Choice<Self::Action>> {
        let state = &ctx.state;
        let mut out = vec![
            Choice::exact(Op::Clearance).weight(4),
            Choice::generated(
                "Section",
                g::object([
                    ("op", g::constant("Section")),
                    ("cut_mm", g::int(-400, 400)),
                ]),
            )
            .weight(3),
            Choice::generated(
                "FitCamera",
                g::object([
                    ("op", g::constant("FitCamera")),
                    ("fill_pct", g::int(25, 75)),
                ]),
            )
            .weight(4),
            Choice::exact(Op::LintCurrent).weight(4),
            Choice::exact(Op::BadClearance).weight(2),
        ];
        if state.baseline_saved {
            out.push(Choice::exact(Op::LintBaseline).weight(8));
            out.push(Choice::exact(Op::Reset).weight(3));
        } else {
            out.push(
                Choice::generated(
                    "MoveB",
                    g::object([
                        ("op", g::constant("MoveB")),
                        ("b_mm", g::int(0, 1500)),
                    ]),
                )
                .weight(6),
            );
            out.push(Choice::exact(Op::SaveBaseline).weight(4));
            out.push(Choice::exact(Op::Reset).weight(1));
        }
        out
    }

    fn act(
        &self,
        app: &mut App,
        action: Self::Action,
        ctx: &mut Ctx<Self::State>,
    ) -> Result<Self::Reply, Failure> {
        ctx.state.last_baseline_findings = None;
        ctx.state.last_baseline_errors = None;
        let cwd = app.sb.work_dir.to_string_lossy().into_owned();
        let mut client = app.daemon.client()?;
        match action {
            Op::MoveB { b_mm } => {
                let bx = f64::from(b_mm) / 1000.0;
                let _ = client.ok(
                    "program.run",
                    json!({
                        "code": MOVE_BLOOD,
                        "args": [format!("bx={bx:.6}")],
                        "cwd": cwd,
                        "include_qa": false,
                    }),
                )?;
                ctx.state.b_mm = i64::from(b_mm);
                Ok(json!({"b_mm": b_mm}))
            }
            Op::Reset => {
                let _ = client.ok("session.reset", json!({}))?;
                let _ = client.ok(
                    "program.run",
                    json!({
                        "code": INIT_BLOOD,
                        "args": ["bx=0.9"],
                        "cwd": cwd,
                        "include_qa": false,
                    }),
                )?;
                ctx.state.b_mm = 900;
                ctx.state.baseline_saved = false;
                Ok(json!({"reset": true}))
            }
            Op::Clearance => {
                let out = client.ok(
                    "spatial.clearance",
                    json!({
                        "a": "A",
                        "b": "B",
                        "contact_mm": 1.0,
                        "near_gap_mm": 10.0,
                        "frame": 0,
                    }),
                )?;
                let (gap, signed, state) = expected_clearance(ctx.state.b_mm);
                check_clearance(&out, gap, signed, state, "M-BB-11-1@clearance")?;
                Ok(out)
            }
            Op::Section { cut_mm } => {
                let value = f64::from(cut_mm) / 1000.0;
                let out = client.ok(
                    "spatial.section",
                    json!({
                        "object": "A",
                        "axis": "z",
                        "value": value,
                        "frame": 0,
                    }),
                )?;
                let area = out["area"].as_f64().unwrap_or(f64::NAN);
                let perimeter = out["perimeter"].as_f64().unwrap_or(f64::NAN);
                if (area - 1.0).abs() > 1e-4 || (perimeter - 4.0).abs() > 1e-4 {
                    return Err(Failure::mismatch(
                        "M-BB-11-1@section",
                        "area=1 perimeter=4",
                        format!("area={area} perimeter={perimeter}"),
                    ));
                }
                let loops = out["loops"].as_array().map_or(0, Vec::len);
                if loops != 1
                    || out["loops"][0]["kind"] != json!("outer")
                    || out["open_chains"] != json!(0)
                {
                    return Err(Failure::mismatch(
                        "M-BB-11-1@section-loop",
                        "one closed outer loop",
                        out["loops"].clone(),
                    ));
                }
                Ok(out)
            }
            Op::FitCamera { fill_pct } => {
                let fill = f64::from(fill_pct) / 100.0;
                let out = client.ok(
                    "camera.fit",
                    json!({
                        "objects": ["A"],
                        "fill": fill,
                        "fill_axis": "max",
                        "mode": "distance",
                        "fill_mode": "union",
                        "apply": false,
                    }),
                )?;
                let after_fill = out["after"]["fill"].as_f64().unwrap_or(f64::NAN);
                if out["applied"] != json!(false)
                    || out["converged"] != json!(true)
                    || (after_fill - fill).abs() > 2e-3
                {
                    return Err(Failure::mismatch(
                        "M-BB-11-1@fit",
                        format!("applied=false converged=true fill={fill}"),
                        out.clone(),
                    ));
                }
                Ok(out)
            }
            Op::LintCurrent => {
                let out = client.ok("scene.lint", json!({"include_static": true}))?;
                let (errors, warnings) = expected_lint(ctx.state.b_mm);
                check_lint_counts(&out, errors, warnings, "M-BB-11-1@lint")?;
                Ok(out)
            }
            Op::SaveBaseline => {
                let path = app.baseline.to_string_lossy().into_owned();
                let out = client.ok(
                    "scene.lint",
                    json!({"include_static": true, "save_baseline": path}),
                )?;
                let (errors, warnings) = expected_lint(ctx.state.b_mm);
                check_lint_counts(&out, errors, warnings, "M-BB-11-1@save-baseline")?;
                if !app.baseline.is_file() {
                    return Err(Failure::assert(
                        "M-BB-11-1@save-baseline",
                        "baseline file was not written",
                    ));
                }
                ctx.state.baseline_saved = true;
                Ok(json!({"saved": path}))
            }
            Op::LintBaseline => {
                let path = app.baseline.to_string_lossy().into_owned();
                let params = if ctx.bug(BUG) {
                    json!({"include_static": true})
                } else {
                    json!({"include_static": true, "baseline": path})
                };
                let out = client.ok("scene.lint", params)?;
                let findings = out["findings"].as_array().map_or(0, Vec::len) as i64;
                let errors = out["errors"].as_i64().unwrap_or(-1);
                ctx.state.last_baseline_findings = Some(findings);
                ctx.state.last_baseline_errors = Some(errors);
                Ok(out)
            }
            Op::BadClearance => {
                let reply = client.call(
                    "spatial.clearance",
                    json!({
                        "a": "A",
                        "b": "B",
                        "contact_mm": 5.0,
                        "near_gap_mm": 1.0,
                    }),
                )?;
                if reply.is_ok() {
                    return Err(Failure::assert(
                        "M-BB-11-1@bad-clearance",
                        "near_gap_mm below contact_mm must fail validation",
                    ));
                }
                let code = reply
                    .code()
                    .map_or_else(|| "UNKNOWN".to_owned(), |c| c.as_str().to_owned());
                if code != "VALIDATION_ERROR" {
                    return Err(Failure::mismatch(
                        "M-BB-11-1@bad-clearance",
                        "VALIDATION_ERROR",
                        code,
                    ));
                }
                Ok(json!({"code": code}))
            }
        }
    }

    fn check(&self, app: &App, ctx: &Ctx<Self::State>) -> Result<(), Failure> {
        let mut client = app.daemon.client()?;
        let clearance = client.ok(
            "spatial.clearance",
            json!({
                "a": "A",
                "b": "B",
                "contact_mm": 1.0,
                "near_gap_mm": 10.0,
                "frame": 0,
            }),
        )?;
        let (gap, signed, state) = expected_clearance(ctx.state.b_mm);
        check_clearance(&clearance, gap, signed, state, "M-BB-11-1@check-clearance")?;
        let lint = client.ok("scene.lint", json!({"include_static": true}))?;
        let (errors, warnings) = expected_lint(ctx.state.b_mm);
        check_lint_counts(&lint, errors, warnings, "M-BB-11-1@check-lint")?;
        if ctx.state.baseline_saved
            && let Some(findings) = ctx.state.last_baseline_findings
            && findings != 0
        {
            return Err(Failure::mismatch("M-BB-11-1@baseline", 0, findings));
        }
        if ctx.state.baseline_saved
            && let Some(errors) = ctx.state.last_baseline_errors
            && errors != 0
        {
            return Err(Failure::mismatch(
                "M-BB-11-1@baseline-errors",
                0,
                errors,
            ));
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
