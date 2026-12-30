//! T23: model-based farm scheduling test (`bb_t23_farm_scheduling`).
//!
//! Models a real Home+worker pair through external boundaries only: status
//! snapshot, pinned `render.frame --worker --no-wait`, shared `farm/foreground`
//! flock, and public `chunk_size` validation. The planted fault
//! `ignore-foreground-lock` skips acquiring the foreground lock while updating
//! the model, so `check()` observes the worker staying idle instead of yielding.

use ba_tear_bb::oracles::read_image;
use ba_tear_bb::sync::wait_until_some;
use ba_tear_bb::{AppTest, Choice, Ctx, FarmCluster, gpu_enabled, test};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::fs::{self, File};
use std::path::{Path, PathBuf};
use std::time::Duration;
use tear_host::{ErasedTest, Failure, TestInfo, g};

const BUG: &str = "ignore-foreground-lock";
const SESSION: &str = "mbt23";

const SCENE_SCRIPT: &str = r#"use baku;

pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    s.render_engine("CYCLES")?
    s.sky(0.08, 0.12, 0.18)?
    let mat = s.material("Mat", baku.pbr(0.8, 0.25, 0.2, 0.1, 0.4))?
    let b = s.box("Cube", 1.2, 1.2, 1.2)?.at(0.0, 0.0, 0.6)?.mat(mat)?
    let _ = b.key_loc(0u32, -0.8, 0.0, 0.6)?
    let _ = b.key_loc(11u32, 0.8, 0.0, 0.6)?
    let _ = s.light(baku.point(500.0, 0.1).at(2.0, -2.0, 3.0))?
    s.shot(baku.Shot {
        frame: 0u32,
        name: "Cam",
        camera: baku.camera(42.0).at(0.0, -4.5, 1.8).look_at(0.0, 0.0, 0.6),
    })?
}
"#;

pub fn tests() -> Vec<Box<dyn ErasedTest>> {
    if gpu_enabled() {
        return Vec::new();
    }
    vec![test(FarmSchedulingModel)]
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "op")]
enum Op {
    HoldForeground,
    ReleaseForeground,
    PinnedRender { frame: i32 },
    ChunkSizeRejected { chunk_size: i32 },
    ObserveStatus,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
struct State {
    held: bool,
    renders_ok: u32,
    renders_denied: u32,
    chunk_rejected: u32,
    holds: u32,
    releases: u32,
}

struct App {
    /// Declared before `cluster` so the lock file drops first.
    lock: Option<File>,
    cluster: FarmCluster,
    worker_id: String,
    out_dir: PathBuf,
    rejects_dir: PathBuf,
    rendered: Vec<(PathBuf, i32)>,
    denied: Vec<PathBuf>,
    rejected_dirs: Vec<PathBuf>,
    last_worker: Value,
}

struct FarmSchedulingModel;

fn path_str(path: &Path) -> String {
    path.to_string_lossy().into_owned()
}

fn current_worker<'a>(status: &'a Value, worker_id: &str) -> Option<&'a Value> {
    status
        .pointer("/farm/workers")
        .and_then(Value::as_array)?
        .iter()
        .find(|worker| worker.get("id").and_then(Value::as_str) == Some(worker_id))
}

fn wait_worker(
    cluster: &FarmCluster,
    worker_id: &str,
    timeout: Duration,
    pred: impl Fn(&Value) -> bool,
) -> Value {
    wait_until_some(timeout, Duration::from_millis(30), "worker state", || {
        let status = cluster.home.status().ok()?;
        let worker = current_worker(&status, worker_id)?;
        pred(worker).then(|| worker.clone())
    })
    .unwrap_or(Value::Null)
}

impl AppTest for FarmSchedulingModel {
    type App = App;
    type Action = Op;
    type Reply = Value;
    type State = State;

    fn info(&self) -> TestInfo {
        TestInfo {
            id: "bb_t23_farm_scheduling".into(),
            description: Some(
                "Farm worker foreground yield, pinned --no-wait refusal, output validity and chunk_size rejection"
                    .into(),
            ),
            max_steps: Some(8),
            bug: Some(BUG.into()),
            ..Default::default()
        }
    }

    fn open(&self, _ctx: &mut Ctx<Self::State>) -> Result<Self::App, Failure> {
        let Some(_) = ba_tear_bb::require_cycles("M-BB-23-1") else {
            return Err(Failure::assert(
                "M-BB-23-1@cycles-worker",
                "requires ba-cycles-worker; set BA_CYCLES_WORKER",
            ));
        };
        let cluster = FarmCluster::new("mbt23", 1)
            .map_err(|error| Failure::assert("M-BB-23-1@cluster", format!("{error:#}")))?;
        cluster
            .pair_all(SESSION, Duration::from_secs(90))
            .map_err(|error| {
                Failure::assert(
                    "M-BB-23-1@pair",
                    format!("{error:#}\n{}", cluster.home.dump_logs()),
                )
            })?;
        let out = cluster
            .home
            .sb
            .run_blood(SESSION, SCENE_SCRIPT, &["--no-qa"])
            .map_err(|error| Failure::assert("M-BB-23-1@scene", format!("{error:#}")))?;
        out.expect_ok("M-BB-23-1@scene")?;
        let worker_id = cluster
            .worker_ids
            .first()
            .cloned()
            .ok_or_else(|| Failure::assert("M-BB-23-1@worker", "no paired worker ready"))?;
        let out_dir = cluster.home.sb.path("mbt-out");
        let rejects_dir = cluster.home.sb.path("mbt-rejects");
        Ok(App {
            lock: None,
            cluster,
            worker_id,
            out_dir,
            rejects_dir,
            rendered: Vec::new(),
            denied: Vec::new(),
            rejected_dirs: Vec::new(),
            last_worker: Value::Null,
        })
    }

    fn choices(&self, _app: &Self::App, ctx: &Ctx<Self::State>) -> Vec<Choice<Self::Action>> {
        let mut choices = Vec::new();
        if ctx.state.held {
            choices.push(Choice::exact(Op::ReleaseForeground).weight(8));
        } else {
            choices.push(Choice::exact(Op::HoldForeground).weight(8));
        }
        choices.push(
            Choice::generated(
                "PinnedRender",
                g::object([
                    ("op", g::constant("PinnedRender")),
                    ("frame", g::int(0, 3)),
                ]),
            )
            .weight(if ctx.state.held { 4 } else { 6 }),
        );
        choices.push(
            Choice::generated(
                "ChunkSizeRejected",
                g::object([
                    ("op", g::constant("ChunkSizeRejected")),
                    ("chunk_size", g::int(1, 8)),
                ]),
            )
            .weight(2),
        );
        choices.push(Choice::exact(Op::ObserveStatus).weight(1));
        choices
    }

    fn act(
        &self,
        app: &mut Self::App,
        action: Self::Action,
        ctx: &mut Ctx<Self::State>,
    ) -> Result<Self::Reply, Failure> {
        match action {
            Op::HoldForeground => {
                if ctx.state.held {
                    return Err(Failure::assert(
                        "M-BB-23-1@hold-held",
                        "HoldForeground while already held",
                    ));
                }
                if !ctx.bug(BUG) {
                    let lock = app.cluster.workers[0]
                        .hold_foreground_lock()
                        .map_err(|error| {
                            Failure::assert("M-BB-23-1@hold-lock", format!("{error:#}"))
                        })?;
                    app.lock = Some(lock);
                }
                ctx.state.held = true;
                ctx.state.holds += 1;
                app.last_worker = wait_worker(
                    &app.cluster,
                    &app.worker_id,
                    Duration::from_millis(2000),
                    |worker| {
                        worker["state"] == json!("yielded")
                            && worker["reason"] == json!("local_priority")
                    },
                );
                Ok(json!({"held": true, "yielded": !app.last_worker.is_null()}))
            }
            Op::ReleaseForeground => {
                if !ctx.state.held {
                    return Err(Failure::assert(
                        "M-BB-23-1@release-not-held",
                        "ReleaseForeground while not held",
                    ));
                }
                app.lock = None;
                ctx.state.held = false;
                ctx.state.releases += 1;
                app.last_worker = wait_worker(
                    &app.cluster,
                    &app.worker_id,
                    Duration::from_millis(2000),
                    |worker| {
                        worker["state"] == json!("idle")
                            && worker["leased"].as_array().is_some_and(Vec::is_empty)
                    },
                );
                Ok(json!({"held": false, "idle": !app.last_worker.is_null()}))
            }
            Op::PinnedRender { frame } => {
                let index = app.rendered.len() + app.denied.len();
                let path = app.out_dir.join(format!("frame-{index}-{frame}.png"));
                let out = app
                    .cluster
                    .home
                    .sb
                    .ba_json(
                        SESSION,
                        "render.frame",
                        &json!({
                            "path": path_str(&path),
                            "frame": frame,
                            "width": 64u32,
                            "height": 48u32,
                            "samples": 1u32,
                            "engine": "CYCLES",
                            "device": "CPU",
                            "worker": app.worker_id,
                            "attach": "none",
                            "no_wait": true
                        }),
                    )
                    .map_err(|error| {
                        Failure::assert("M-BB-23-1@frame-call", format!("{error:#}"))
                    })?;
                if ctx.state.held {
                    match out.err_json() {
                        Ok(envelope) => {
                            let code = envelope
                                .pointer("/error/code")
                                .and_then(Value::as_str)
                                .unwrap_or("");
                            let reason = envelope
                                .pointer("/error/details/reason")
                                .and_then(Value::as_str)
                                .unwrap_or("");
                            if code != "INVALID_STATE"
                                || !matches!(reason, "worker_busy" | "local_priority")
                            {
                                return Err(Failure::assert(
                                    "M-BB-23-1@pinned-while-held",
                                    format!(
                                        "expected INVALID_STATE worker_busy/local_priority while yielded, got code={code} reason={reason}: {}",
                                        out.summary()
                                    ),
                                ));
                            }
                        }
                        Err(error) => {
                            return Err(Failure::assert(
                                "M-BB-23-1@pinned-while-held",
                                format!(
                                    "missing error envelope while yielded (exit={:?}): {error:#}\n{}",
                                    out.code,
                                    out.summary()
                                ),
                            ));
                        }
                    }
                    let sidecar_path = PathBuf::from(format!("{}.cam.json", path.display()));
                    if path.exists() || sidecar_path.exists() {
                        return Err(Failure::assert(
                            "M-BB-23-1@denied-output",
                            format!(
                                "pinned --no-wait wrote {} or its camera sidecar while foreground yielded",
                                path.display()
                            ),
                        ));
                    }
                    app.denied.push(path);
                    ctx.state.renders_denied += 1;
                    Ok(json!({"rendered": false, "denied": true}))
                } else {
                    out.expect_ok("M-BB-23-1@pinned-render")?;
                    if !path.is_file() {
                        return Err(Failure::assert(
                            "M-BB-23-1@render-output",
                            format!(
                                "pinned render succeeded without writing {}",
                                path.display()
                            ),
                        ));
                    }
                    let _ = wait_worker(
                        &app.cluster,
                        &app.worker_id,
                        Duration::from_millis(2000),
                        |worker| {
                            worker["state"] == json!("idle")
                                && worker["leased"].as_array().is_some_and(Vec::is_empty)
                        },
                    );
                    app.rendered.push((path, frame));
                    ctx.state.renders_ok += 1;
                    Ok(json!({"rendered": true, "frame": frame}))
                }
            }
            Op::ChunkSizeRejected { chunk_size } => {
                let dir = app
                    .rejects_dir
                    .join(format!("reject-{}", ctx.state.chunk_rejected));
                let out = app
                    .cluster
                    .home
                    .sb
                    .ba_json(
                        SESSION,
                        "render.sequence",
                        &json!({
                            "out_dir": path_str(&dir),
                            "frames": [0],
                            "width": 16u32,
                            "height": 16u32,
                            "samples": 1u32,
                            "engine": "CYCLES",
                            "device": "CPU",
                            "chunk_size": chunk_size
                        }),
                    )
                    .map_err(|error| {
                        Failure::assert("M-BB-23-1@chunk-call", format!("{error:#}"))
                    })?;
                out.expect_err("M-BB-23-1@chunk-rejected")?;
                if out.code != Some(2) {
                    return Err(Failure::assert(
                        "M-BB-23-1@chunk-code",
                        format!(
                            "chunk_size rejection must exit 2, got {:?}\n{}",
                            out.code,
                            out.summary()
                        ),
                    ));
                }
                match out.err_json() {
                    Ok(envelope) => {
                        let code = envelope
                            .pointer("/error/code")
                            .and_then(Value::as_str)
                            .unwrap_or("");
                        if code != "VALIDATION_ERROR" || !envelope.to_string().contains("chunk_size")
                        {
                            return Err(Failure::assert(
                                "M-BB-23-1@chunk-error",
                                format!(
                                    "chunk_size must fail VALIDATION_ERROR naming chunk_size: {envelope}"
                                ),
                            ));
                        }
                    }
                    Err(error) => {
                        return Err(Failure::assert(
                            "M-BB-23-1@chunk-envelope",
                            format!("{error:#}\n{}", out.summary()),
                        ));
                    }
                }
                let entries = fs::read_dir(&dir).map(|rd| rd.flatten().count()).unwrap_or(0);
                if entries != 0 {
                    return Err(Failure::assert(
                        "M-BB-23-1@chunk-output",
                        format!(
                            "rejected chunk_size wrote {entries} entries in {}",
                            dir.display()
                        ),
                    ));
                }
                app.rejected_dirs.push(dir);
                ctx.state.chunk_rejected += 1;
                Ok(json!({"chunk_size": chunk_size, "rejected": true}))
            }
            Op::ObserveStatus => {
                let status = app.cluster.home.status().map_err(|error| {
                    Failure::assert("M-BB-23-1@status", format!("{error:#}"))
                })?;
                let worker = current_worker(&status, &app.worker_id)
                    .cloned()
                    .unwrap_or(Value::Null);
                app.last_worker = worker.clone();
                Ok(worker)
            }
        }
    }

    fn check(&self, app: &Self::App, ctx: &Ctx<Self::State>) -> Result<(), Failure> {
        let status = app
            .cluster
            .home
            .status()
            .map_err(|error| Failure::assert("M-BB-23-1@status", format!("{error:#}")))?;
        let worker = current_worker(&status, &app.worker_id).ok_or_else(|| {
            Failure::assert(
                "M-BB-23-1@worker-missing",
                format!("worker {} missing from status: {status}", app.worker_id),
            )
        })?;
        if worker["cycles"] != json!("CPU") {
            return Err(Failure::assert(
                "M-BB-23-1@backend",
                format!("worker backend must stay CPU: {worker}"),
            ));
        }
        if ctx.state.held {
            if worker["state"] != json!("yielded") || worker["reason"] != json!("local_priority") {
                return Err(Failure::assert(
                    "M-BB-23-1@foreground-yield",
                    format!(
                        "worker must be yielded with reason local_priority while foreground lock is held: {worker}"
                    ),
                ));
            }
        } else if worker["state"] != json!("idle")
            || !worker["leased"].as_array().is_some_and(Vec::is_empty)
        {
            return Err(Failure::assert(
                "M-BB-23-1@foreground-release",
                format!("worker must be idle with no lease after foreground release: {worker}"),
            ));
        }
        if app.rendered.len() != ctx.state.renders_ok as usize {
            return Err(Failure::assert(
                "M-BB-23-1@render-model",
                format!(
                    "model expected {} rendered frames, observed {}",
                    ctx.state.renders_ok,
                    app.rendered.len()
                ),
            ));
        }
        if app.denied.len() != ctx.state.renders_denied as usize {
            return Err(Failure::assert(
                "M-BB-23-1@denied-model",
                format!(
                    "model expected {} denied frames, observed {}",
                    ctx.state.renders_denied,
                    app.denied.len()
                ),
            ));
        }
        let mut actual: Vec<String> = fs::read_dir(&app.out_dir)
            .map(|entries| {
                entries
                    .flatten()
                    .map(|entry| entry.file_name().to_string_lossy().into_owned())
                    .collect()
            })
            .unwrap_or_default();
        actual.sort();
        let mut expected: Vec<String> = Vec::new();
        for (path, _) in &app.rendered {
            let name = path
                .file_name()
                .map(|name| name.to_string_lossy().into_owned())
                .unwrap_or_default();
            expected.push(name.clone());
            expected.push(format!("{name}.cam.json"));
        }
        expected.sort();
        if actual != expected {
            return Err(Failure::assert(
                "M-BB-23-1@output-set",
                format!("output directory {actual:?} != expected {expected:?}"),
            ));
        }
        for (path, frame) in &app.rendered {
            let stats = read_image(path).map_err(|error| {
                Failure::assert(
                    "M-BB-23-1@output-valid",
                    format!("{}: {error:#}", path.display()),
                )
            })?;
            if (stats.width, stats.height) != (64, 48)
                || stats.mean_luma <= 0.1
                || stats.luma_stddev <= 1.0
            {
                return Err(Failure::assert(
                    "M-BB-23-1@output-valid",
                    format!(
                        "{} invalid image: {}x{} mean_luma={} stddev={}",
                        path.display(),
                        stats.width,
                        stats.height,
                        stats.mean_luma,
                        stats.luma_stddev
                    ),
                ));
            }
            let sidecar_path = PathBuf::from(format!("{}.cam.json", path.display()));
            let sidecar_bytes = fs::read(&sidecar_path).map_err(|error| {
                Failure::assert(
                    "M-BB-23-1@sidecar-valid",
                    format!("{}: {error:#}", sidecar_path.display()),
                )
            })?;
            let sidecar: Value = serde_json::from_slice(&sidecar_bytes).map_err(|error| {
                Failure::assert(
                    "M-BB-23-1@sidecar-valid",
                    format!("{} is not valid JSON: {error:#}", sidecar_path.display()),
                )
            })?;
            if sidecar["version"] != json!(1)
                || sidecar["width"] != json!(64)
                || sidecar["height"] != json!(48)
                || sidecar["frame"] != json!(*frame)
                || sidecar["panels"]
                    .as_array()
                    .is_none_or(|panels| panels.len() != 1)
                || sidecar["panels"][0]["rect_px"] != json!([0, 0, 64, 48])
            {
                return Err(Failure::assert(
                    "M-BB-23-1@sidecar-valid",
                    format!(
                        "{} does not describe the rendered 64x48 frame {frame}: {sidecar}",
                        sidecar_path.display()
                    ),
                ));
            }
        }
        for path in &app.denied {
            let sidecar_path = PathBuf::from(format!("{}.cam.json", path.display()));
            if path.exists() || sidecar_path.exists() {
                return Err(Failure::assert(
                    "M-BB-23-1@denied-output",
                    format!(
                        "denied render wrote {} or its camera sidecar",
                        path.display()
                    ),
                ));
            }
        }
        for dir in &app.rejected_dirs {
            let entries = fs::read_dir(dir).map(|rd| rd.flatten().count()).unwrap_or(0);
            if entries != 0 {
                return Err(Failure::assert(
                    "M-BB-23-1@chunk-output",
                    format!(
                        "rejected chunk_size left {entries} entries in {}",
                        dir.display()
                    ),
                ));
            }
        }
        Ok(())
    }

    fn finish(&self, app: &mut Self::App, _ctx: &mut Ctx<Self::State>) -> Result<(), Failure> {
        app.lock = None;
        Ok(())
    }
}