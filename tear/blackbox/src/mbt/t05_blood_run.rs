//! M-BB-05-1: model-based test for warm `ba run` incremental editing,
//! atomic rollback on compile/runtime failures, `--reset`, and arg-driven cache
//! reuse on a real `ba-daemon` session.

use ba_tear_bb::{AppTest, Choice, Ctx, Daemon, DaemonOpts, Sandbox, test};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet};
use tear_host::{ErasedTest, Failure, TestInfo, g};

const BUG: &str = "rollback-and-reset-skip";
const OBJECT_SLOTS: u8 = 4;

const RESET_SCRIPT: &str = r#"use baku;

pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    s.sky(0.05, 0.06, 0.08)?
    let mat = s.material("BaseMat", baku.pbr(0.3, 0.4, 0.5, 0.1, 0.4))?
    let _ = s.box("Anchor", 1.0, 1.0, 1.0)?.at(0.0, 0.0, 0.5)?.mat(mat)?
    let _ = s.light(baku.point(200.0, 0.4).at(1.5, -2.5, 3.0))?
    s.shot(baku.Shot { frame: 0u32, name: "Cam", camera: baku.camera(35.0).at(0.0, -5.0, 2.0).look_at(0.0, 0.0, 0.5) })?
}
"#;

const ARGS_SCRIPT: &str = r#"use baku;

pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    s.sky(0.05, 0.06, 0.08)?
    let base = s.material("BaseMat", baku.pbr(0.3, 0.4, 0.5, 0.1, 0.4))?
    let _ = s.box("Anchor", 1.0, 1.0, 1.0)?.at(0.0, 0.0, 0.5)?.mat(base)?
    let arg = s.material("ArgMat", baku.pbr(0.7, 0.2, 0.1, 0.2, 0.3))?
    let v = baku.arg_f32("v", 0.0)
    let _ = s.box("ArgBox", 0.5, 0.5, 0.5)?.at(v, 0.0, 0.5)?.mat(arg)?
    let _ = s.light(baku.point(200.0, 0.4).at(1.5, -2.5, 3.0))?
    s.shot(baku.Shot { frame: 0u32, name: "Cam", camera: baku.camera(35.0).at(0.0, -5.0, 2.0).look_at(0.0, 0.0, 0.5) })?
}
"#;

fn fnum(value: f64) -> String {
    let mut s = format!("{value:.4}");
    while s.ends_with('0') {
        s.pop();
    }
    if s.ends_with('.') {
        s.push('0');
    }
    if s == "-0.0" { "0.0".to_owned() } else { s }
}

fn pos(x: i64, y: i64) -> [f64; 3] {
    [x as f64 * 0.5, y as f64 * 0.5, 0.5]
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
struct Model {
    objects: BTreeMap<String, [f64; 3]>,
    materials: BTreeSet<String>,
    lights: u32,
    cameras: u32,
    arg_hash: Option<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "op")]
enum Op {
    Add { slot: u8, x: i8, y: i8, mat: bool },
    Move { slot: u8, x: i8, y: i8 },
    FailRuntime { slot: u8, x: i8 },
    FailCompile,
    Reset,
    ArgsProbe { v: i8 },
}

struct App {
    // Declared before `sb` so Rust drops the daemon handle before its sandbox.
    daemon: Daemon,
    sb: Sandbox,
    session: String,
}

struct BloodRunModel;

pub fn tests() -> Vec<Box<dyn ErasedTest>> {
    if ba_tear_bb::gpu_enabled() {
        return Vec::new();
    }
    vec![test(BloodRunModel)]
}

fn run_json(out: &ba_tear_bb::CmdOut, prop: &str) -> Result<Value, Failure> {
    out.expect_ok(prop)?;
    out.result()
        .map_err(|e| Failure::assert(format!("{prop}@json"), format!("{e:#}")))
}

impl AppTest for BloodRunModel {
    type App = App;
    type Action = Op;
    type Reply = Value;
    type State = Model;

    fn info(&self) -> TestInfo {
        TestInfo {
            id: "bb_t05_blood_run".into(),
            description: Some(
                "M-BB-05-1..4: warm `ba run` incremental add/move preserves the model, \
                 compile/runtime failures roll back atomically, `--reset` replaces the scene, \
                 and arg-driven runs share one compiled artifact hash"
                    .into(),
            ),
            max_steps: Some(10),
            bug: Some(BUG.into()),
            ..Default::default()
        }
    }

    fn open(&self, _ctx: &mut Ctx<Self::State>) -> Result<Self::App, Failure> {
        let sb = Sandbox::new("mbt05")
            .map_err(|e| Failure::assert("M-BB-05-1@open", format!("create sandbox: {e:#}")))?;
        let daemon = Daemon::start_in(&sb, DaemonOpts::supervised("warm"))?;
        let mut client = daemon.client()?;
        client
            .call("session.reset", json!({}))?
            .expect_ok("M-BB-05-1@open")?;
        Ok(App {
            daemon,
            sb,
            session: "warm".to_owned(),
        })
    }

    fn choices(&self, _app: &Self::App, ctx: &Ctx<Self::State>) -> Vec<Choice<Self::Action>> {
        let mut out = Vec::new();
        for slot in 0..OBJECT_SLOTS {
            let name = format!("Obj{slot}");
            if ctx.state.objects.contains_key(&name) {
                out.push(
                    Choice::generated(
                        format!("move{slot}"),
                        g::object([
                            ("op", g::constant("Move")),
                            ("slot", g::constant(slot)),
                            ("x", g::int(-4, 4)),
                            ("y", g::int(-3, 3)),
                        ]),
                    )
                    .weight(4),
                );
            } else {
                out.push(
                    Choice::generated(
                        format!("add{slot}"),
                        g::object([
                            ("op", g::constant("Add")),
                            ("slot", g::constant(slot)),
                            ("x", g::int(-4, 4)),
                            ("y", g::int(-3, 3)),
                            ("mat", g::boolean()),
                        ]),
                    )
                    .weight(4),
                );
            }
        }
        out.push(
            Choice::generated(
                "fail-runtime",
                g::object([
                    ("op", g::constant("FailRuntime")),
                    ("slot", g::int(0, 3)),
                    ("x", g::int(-3, 3)),
                ]),
            )
            .weight(8),
        );
        out.push(Choice::exact(Op::FailCompile).weight(2));
        out.push(Choice::exact(Op::Reset).weight(6));
        out.push(
            Choice::generated(
                "args",
                g::object([("op", g::constant("ArgsProbe")), ("v", g::int(-5, 5))]),
            )
            .weight(5),
        );
        out
    }

    fn act(
        &self,
        app: &mut Self::App,
        action: Self::Action,
        ctx: &mut Ctx<Self::State>,
    ) -> Result<Self::Reply, Failure> {
        const PROP: &str = "M-BB-05-1";
        match action {
            Op::Add { slot, x, y, mat } => {
                let name = format!("Obj{slot}");
                let body = if mat {
                    format!(
                        "    let m = s.material(\"Mat{slot}\", baku.pbr(0.4, 0.3, 0.2, 0.2, 0.4))?\n    let _ = s.box(\"{name}\", 1.0, 1.0, 1.0)?.at({}, {}, 0.5)?.mat(m)?\n",
                        fnum(f64::from(x) * 0.5),
                        fnum(f64::from(y) * 0.5)
                    )
                } else {
                    format!(
                        "    let _ = s.box(\"{name}\", 1.0, 1.0, 1.0)?.at({}, {}, 0.5)?\n",
                        fnum(f64::from(x) * 0.5),
                        fnum(f64::from(y) * 0.5)
                    )
                };
                let source = format!(
                    "use baku;\npub fn run(s: baku.Scene) needs {{ baku.Baku }} fails {{ baku.BaError }} {{\n{body}}}\n"
                );
                let out = app
                    .sb
                    .run_blood(&app.session, &source, &[])
                    .map_err(|e| Failure::assert(format!("{PROP}@run"), format!("{e:#}")))?;
                let _ = run_json(&out, PROP)?;
                ctx.state
                    .objects
                    .insert(name, pos(i64::from(x), i64::from(y)));
                if mat {
                    ctx.state.materials.insert(format!("Mat{slot}"));
                }
                Ok(json!({"op": "Add", "slot": slot, "mat": mat}))
            }
            Op::Move { slot, x, y } => {
                let name = format!("Obj{slot}");
                let source = format!(
                    "use baku;\npub fn run(s: baku.Scene) needs {{ baku.Baku }} fails {{ baku.BaError }} {{\n    let _ = s.object(\"{name}\")?.at({}, {}, 0.5)?\n}}\n",
                    fnum(f64::from(x) * 0.5),
                    fnum(f64::from(y) * 0.5)
                );
                let out = app
                    .sb
                    .run_blood(&app.session, &source, &[])
                    .map_err(|e| Failure::assert(format!("{PROP}@run"), format!("{e:#}")))?;
                let _ = run_json(&out, PROP)?;
                ctx.state
                    .objects
                    .insert(name, pos(i64::from(x), i64::from(y)));
                Ok(json!({"op": "Move", "slot": slot}))
            }
            Op::FailRuntime { slot, x } => {
                let name = format!("Obj{slot}");
                let mut body = String::new();
                if ctx.state.objects.contains_key(&name) {
                    body.push_str(&format!(
                        "    let _ = s.object(\"{name}\")?.at({}, 0.0, 0.5)?\n",
                        fnum(f64::from(x) * 0.5)
                    ));
                }
                body.push_str(
                    "    let ghost = s.material(\"PhantomMat\", baku.pbr(0.2, 0.8, 0.2, 0.5, 0.5))?\n    let _ = s.box(\"PhantomBox\", 0.5, 0.5, 0.5)?.at(-2.0, 0.0, 0.5)?.mat(ghost)?\n    let _ = s.light(baku.point(999.0, 0.5).at(2.0, 2.0, 3.0))?\n",
                );
                if !ctx.bug(BUG) {
                    body.push_str(
                        "    fail baku.BaError { status: baku.BA_INVALID_ARGUMENT, said: \"planned rollback\" }\n",
                    );
                }
                let source = format!(
                    "use baku;\npub fn run(s: baku.Scene) needs {{ baku.Baku }} fails {{ baku.BaError }} {{\n{body}}}\n"
                );
                let out = app
                    .sb
                    .run_blood(&app.session, &source, &[])
                    .map_err(|e| Failure::assert(format!("{PROP}@run"), format!("{e:#}")))?;
                if out.success() {
                    if ctx.bug(BUG) {
                        // The planted fault dropped the failing statement; `check()` must
                        // detect the leaked PhantomBox/PhantomMat/light against the model.
                        return Ok(json!({"op": "FailRuntime", "outcome": "leaked"}));
                    }
                    return Err(Failure::assert(
                        format!("{PROP}@rollback-unexpected-ok"),
                        out.summary(),
                    ));
                }
                out.expect_err(PROP)?;
                let envelope = out
                    .err_json()
                    .map_err(|e| Failure::assert(format!("{PROP}@error-json"), format!("{e:#}")))?;
                if envelope["error"]["code"] != "SCRIPT_ERROR" {
                    return Err(Failure::mismatch(
                        format!("{PROP}@error-code"),
                        "SCRIPT_ERROR",
                        &envelope["error"]["code"],
                    ));
                }
                if envelope["error"]["details"]["rolled_back"] != true {
                    return Err(Failure::assert(
                        format!("{PROP}@rolled-back"),
                        format!("expected rolled_back=true: {envelope}"),
                    ));
                }
                Ok(json!({"op": "FailRuntime", "outcome": "error"}))
            }
            Op::FailCompile => {
                let source = "use baku;\npub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {\n    this_is_not_valid_blood(((\n}\n";
                let out = app
                    .sb
                    .run_blood(&app.session, source, &[])
                    .map_err(|e| Failure::assert(format!("{PROP}@run"), format!("{e:#}")))?;
                out.expect_err(PROP)?;
                let envelope = out
                    .err_json()
                    .map_err(|e| Failure::assert(format!("{PROP}@error-json"), format!("{e:#}")))?;
                if envelope["error"]["code"] != "BLOOD_COMPILE_ERROR" {
                    return Err(Failure::mismatch(
                        format!("{PROP}@error-code"),
                        "BLOOD_COMPILE_ERROR",
                        &envelope["error"]["code"],
                    ));
                }
                Ok(json!({"op": "FailCompile", "outcome": "error"}))
            }
            Op::Reset => {
                let args: &[&str] = if ctx.bug(BUG) { &[] } else { &["--reset"] };
                let out = app
                    .sb
                    .run_blood(&app.session, RESET_SCRIPT, args)
                    .map_err(|e| Failure::assert(format!("{PROP}@run"), format!("{e:#}")))?;
                let _ = run_json(&out, PROP)?;
                ctx.state.objects.clear();
                ctx.state.materials.clear();
                ctx.state.objects.insert("Anchor".into(), [0.0, 0.0, 0.5]);
                ctx.state.materials.insert("BaseMat".into());
                ctx.state.lights = 1;
                ctx.state.cameras = 1;
                Ok(json!({"op": "Reset"}))
            }
            Op::ArgsProbe { v } => {
                let x = f64::from(v) * 0.5;
                let v_arg = fnum(x);
                let out = app
                    .sb
                    .run_blood_args(
                        &app.session,
                        ARGS_SCRIPT,
                        &["--reset"],
                        &[("v", v_arg.as_str())],
                    )
                    .map_err(|e| Failure::assert(format!("{PROP}@run"), format!("{e:#}")))?;
                let env = run_json(&out, PROP)?;
                let blood = &env["blood"];
                let cache_hit = blood["cache_hit"].as_bool().unwrap_or(false);
                let hash = blood["artifact_hash"].as_str().unwrap_or("").to_owned();
                match &ctx.state.arg_hash {
                    Some(prev) => {
                        if !cache_hit {
                            return Err(Failure::assert(
                                format!("{PROP}@arg-cache-hit"),
                                format!("expected cache_hit=true for repeated args source: {env}"),
                            ));
                        }
                        if prev != &hash {
                            return Err(Failure::mismatch(format!("{PROP}@arg-hash"), prev, &hash));
                        }
                    }
                    None => {
                        if cache_hit {
                            return Err(Failure::assert(
                                format!("{PROP}@arg-cache-miss"),
                                format!("first args source run should miss cache: {env}"),
                            ));
                        }
                        ctx.state.arg_hash = Some(hash);
                    }
                }
                ctx.state.objects.clear();
                ctx.state.materials.clear();
                ctx.state.objects.insert("Anchor".into(), [0.0, 0.0, 0.5]);
                ctx.state.objects.insert("ArgBox".into(), [x, 0.0, 0.5]);
                ctx.state.materials.insert("BaseMat".into());
                ctx.state.materials.insert("ArgMat".into());
                ctx.state.lights = 1;
                ctx.state.cameras = 1;
                Ok(json!({"op": "ArgsProbe", "v": v, "cache_hit": cache_hit}))
            }
        }
    }

    fn check(&self, app: &Self::App, ctx: &Ctx<Self::State>) -> Result<(), Failure> {
        const PROP: &str = "M-BB-05-1";
        let out = app
            .sb
            .ba_json(&app.session, "scene.inspect", &json!({"detail": true}))
            .map_err(|e| Failure::assert(format!("{PROP}@inspect"), format!("{e:#}")))?;
        let detail = run_json(&out, PROP)?;
        let rows = detail["objects"].as_array().ok_or_else(|| {
            Failure::assert(
                format!("{PROP}@objects"),
                format!("scene.inspect missing objects: {detail}"),
            )
        })?;
        let mut observed_objects: BTreeMap<String, [f64; 3]> = BTreeMap::new();
        let mut observed_materials: BTreeSet<String> = BTreeSet::new();
        let mut lights = 0u32;
        let mut cameras = 0u32;
        for row in rows {
            let kind = row["type"].as_str().unwrap_or("");
            let name = row["name"].as_str().unwrap_or("").to_owned();
            match kind {
                "MESH" => {
                    if observed_objects.contains_key(&name) {
                        return Err(Failure::assert(
                            format!("{PROP}@duplicate"),
                            format!("duplicate mesh name '{name}'"),
                        ));
                    }
                    let location = row["location"].as_array().ok_or_else(|| {
                        Failure::assert(
                            format!("{PROP}@location"),
                            format!("row missing location: {row}"),
                        )
                    })?;
                    let mut value = [0.0f64; 3];
                    for (index, item) in location.iter().enumerate().take(3) {
                        value[index] = item.as_f64().unwrap_or(0.0);
                    }
                    observed_objects.insert(name, value);
                }
                "LIGHT" => lights += 1,
                "CAMERA" => cameras += 1,
                _ => {}
            }
        }
        let entries = detail["materials"].as_array().ok_or_else(|| {
            Failure::assert(
                format!("{PROP}@materials"),
                format!("scene.inspect missing materials: {detail}"),
            )
        })?;
        for entry in entries {
            let name = entry
                .as_str()
                .or_else(|| entry["name"].as_str())
                .unwrap_or("");
            if !name.is_empty() {
                observed_materials.insert(name.to_owned());
            }
        }
        if observed_objects.len() != ctx.state.objects.len() {
            return Err(Failure::mismatch(
                format!("{PROP}@objects"),
                &ctx.state.objects,
                &observed_objects,
            ));
        }
        for (name, want) in &ctx.state.objects {
            let Some(got) = observed_objects.get(name) else {
                return Err(Failure::mismatch(
                    format!("{PROP}@objects"),
                    &ctx.state.objects,
                    &observed_objects,
                ));
            };
            for index in 0..3 {
                if (got[index] - want[index]).abs() > 1e-3 {
                    return Err(Failure::assert(
                        format!("{PROP}@location"),
                        format!(
                            "{name}[{index}] got {}, expected {}",
                            got[index], want[index]
                        ),
                    ));
                }
            }
        }
        if observed_materials != ctx.state.materials {
            return Err(Failure::mismatch(
                format!("{PROP}@materials"),
                &ctx.state.materials,
                &observed_materials,
            ));
        }
        if lights != ctx.state.lights {
            return Err(Failure::mismatch(
                format!("{PROP}@lights"),
                ctx.state.lights,
                lights,
            ));
        }
        if cameras != ctx.state.cameras {
            return Err(Failure::mismatch(
                format!("{PROP}@cameras"),
                ctx.state.cameras,
                cameras,
            ));
        }
        Ok(())
    }

    fn daemons<'a>(&self, app: &'a mut Self::App) -> Vec<&'a mut Daemon> {
        vec![&mut app.daemon]
    }
}
