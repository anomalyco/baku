//! Actor-side render dispatch. The author owns the public job, session and
//! scratch. The lane owns device initialization, admission and rendering.
//! Local lanes use private exact-save files; a remote executor seals these into
//! an immutable bundle and materializes its results before returning.
use crate::CommandContext;
use ba_core::dom::NativeEngine;
use ba_core::engine_abi::{BaConfig, CommandError, ErrorCode};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::{cell::RefCell, path::PathBuf, time::Instant};

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub enum Operation {
    Frame,
    Preview,
    Sequence,
    Sheet,
    Bake,
    BakeImage,
}

/// Frame-only incremental sync delta for a warm render replica whose authored
/// scene revision matches the author engine. Falls back to `Scene::Exact` via
/// `Outcome::NeedBase` on any base-revision or routing mismatch.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Delta {
    pub base_revision: u64,
    pub revision: u64,
    pub frame: i32,
    pub subframe: f32,
    pub routing: Vec<Option<String>>,
}

/// Author-side record of the last scene base confirmed on the warm replica.
#[derive(Clone, Debug)]
pub(crate) struct ReplicaSync {
    pub revision: u64,
    pub authored_rev: u64,
    pub document_generation: u64,
}

#[derive(Serialize, Deserialize)]
pub enum Scene {
    Exact {
        revision: u64,
        digest: u64,
        routing: Vec<Option<String>>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        document_path: Option<PathBuf>,
    },
    Patch(Delta),
}

/// Integrity of the private transport file, distinct from the canonical
/// datablock digests used for persistent caches and recovery.
pub fn staged_digest(path: &std::path::Path) -> std::io::Result<u64> {
    let mut hash = blake3::Hasher::new();
    hash.update_reader(std::fs::File::open(path)?)?;
    Ok(u64::from_le_bytes(
        hash.finalize().as_bytes()[..8].try_into().unwrap(),
    ))
}

/// Also check the live scene after reopening on a replica. The byte digest
/// alone does not check which active scene, frame or camera was selected.
pub const ROUTING: &[&str] = &[
    "scene.name",
    "scene.frame_current",
    "scene.frame_subframe",
    "scene.camera.name",
    "scene.render.engine",
    "scene.render.resolution_x",
    "scene.render.resolution_y",
    "scene.render.resolution_percentage",
];

pub fn routing(engine: &NativeEngine) -> Vec<Option<String>> {
    ROUTING
        .iter()
        .map(|path| engine.rna_get_json(path).ok())
        .collect()
}

#[derive(Serialize, Deserialize)]
pub struct Task {
    #[cfg(feature = "farm")]
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub farm_job: Option<String>,
    pub op: Operation,
    pub params: Value,
    pub scene: Scene,
    pub scratch: PathBuf,
    pub config: BaConfig,
    /// The first frame and stride when the operation renders a regular range, so a stalled
    /// render can name the frame it stopped on.
    pub frames: Option<(i32, i32)>,
    /// Extensions the author has loaded, for scenes whose actors they evaluate.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub extensions: Vec<PathBuf>,
    /// Reactive macOS Metal Cycles tile-size cap applied only after an actual
    /// `ImpactingInteractivity` / `InnocentVictim` reset. `None` on normal renders.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub metal_tile_cap: Option<i32>,
}

pub enum Outcome {
    Rendered(Value),
    /// Sync succeeded but the handler rejected the parameters before rendering.
    Rejected(CommandError),
    /// The replica did not match before rendering started. Never retry
    /// after dispatching pixels or losing the renderer's reply.
    NeedBase,
}

impl Outcome {
    /// None is the only retryable outcome: no render has been submitted.
    /// A handler rejection still acknowledges the delivered revision.
    fn reply(self) -> Option<Result<Value, CommandError>> {
        match self {
            Self::Rendered(value) => Some(Ok(value)),
            Self::Rejected(err) => Some(Err(err)),
            Self::NeedBase => None,
        }
    }
}

/// The local implementation leases a process through the owning actor.
/// A remote backend maps the same revision and operation to a sealed
/// bundle; Task and its host paths are deliberately not a network protocol.
pub trait RenderExecutor {
    /// Discard the warm replica when its document is closed.
    fn reset(&mut self) {}
    /// Reserve a lane. True if it is warm for this connection.
    fn reserve(&mut self, config: &BaConfig) -> Result<bool, CommandError>;
    fn configure(&mut self, device: &str) -> Result<(), CommandError>;
    fn execute(&mut self, task: Task) -> Result<Outcome, CommandError>;
    fn tick(&mut self);
    /// Like [`Self::tick`], with access to the author's `NativeEngine` so an
    /// evicted direct Cycles lane can stop its idle `ba-cycles-worker` child.
    fn tick_with_engine(&mut self, _engine: &mut NativeEngine) {
        self.tick();
    }
    /// Whether local `CYCLES` renders should execute directly against the
    /// author's `NativeEngine` (driving the already-isolated `ba-cycles-worker`
    /// child process) instead of saving `.render.blend` into a second
    /// `ba-daemon --render-worker` `NativeEngine` replica.
    fn supports_direct_cycles(&self) -> bool {
        false
    }
    /// Acquire residency, probe/select the Cycles GPU backend, and update
    /// `gpu::renderer_state` before a direct local Cycles render. Called with
    /// `engine.gpu_enabled() == true`.
    fn prepare_direct_cycles(
        &mut self,
        _engine: &mut NativeEngine,
        _config: &BaConfig,
    ) -> Result<String, CommandError> {
        Err(CommandError::new(
            ErrorCode::InternalError,
            "executor does not support direct Cycles rendering",
        ))
    }
    /// Record completion (or Metal watchdog failure) of a direct local Cycles
    /// render, updating `identity` and `gpu::renderer_state`.
    fn finish_direct_cycles(&mut self, _engine: &mut NativeEngine, _metal_watchdog: bool) {}
    /// The identity of the renderer that last ran a task for this session (GPU, driver, compute
    /// runtimes, Cycles devices), as that renderer reported it; None before the first. Never
    /// reserves or starts a renderer.
    fn identity(&self) -> Option<Value>;
}

thread_local! {
    static EXECUTOR: RefCell<Option<Box<dyn RenderExecutor>>> = const { RefCell::new(None) };
}

pub fn install(executor: Option<Box<dyn RenderExecutor>>) {
    EXECUTOR.with_borrow_mut(|slot| *slot = executor);
}

pub fn enabled() -> bool {
    EXECUTOR.with_borrow(Option::is_some)
}

pub fn tick() {
    EXECUTOR.with_borrow_mut(|e| {
        if let Some(e) = e {
            e.tick();
        }
    });
}

pub fn tick_with_engine(engine: &mut NativeEngine) {
    EXECUTOR.with_borrow_mut(|e| {
        if let Some(e) = e {
            e.tick_with_engine(engine);
        }
    });
}

pub fn supports_direct_cycles() -> bool {
    EXECUTOR.with_borrow(|e| e.as_ref().is_some_and(|e| e.supports_direct_cycles()))
}

/// Execute a local `CYCLES` render directly from the author's `NativeEngine`
/// through its isolated `ba-cycles-worker` child process, without staging
/// `.render.blend` or spawning a duplicate `ba-daemon --render-worker`
/// `NativeEngine` replica. Preserves `gpu_slot` admission, cancellation,
/// Metal watchdog retry, renderer identity, and warm `ba-cycles-worker` reuse.
pub fn dispatch_direct_cycles(
    ctx: &mut CommandContext<'_>,
    op: Operation,
    params: &Value,
    run_local: impl Fn(&mut CommandContext<'_>, &Value) -> Result<Value, CommandError>,
) -> Result<Value, CommandError> {
    let started = Instant::now();
    crate::render_flush::prepare(ctx.engine)?;
    ctx.state.inputs.refresh(ctx.engine)?;
    ctx.state.inputs.verify_render()?;
    let inputs_ms = since(started);

    let renderer_before = identity().flatten();
    let initial_tile_cap = ctx.state.metal_tile_cap;
    let mut active_tile_cap = initial_tile_cap;
    let scratch_for_cleanup = ctx.state.scratch_dir.clone();
    crate::handlers::render::metal_watchdog::cleanup_resume(&scratch_for_cleanup);

    let mut reserve_ms = 0.0f64;
    let mut worker_ms = 0.0f64;
    let mut retry_index = 0usize;
    let prev_gpu = ctx.engine.gpu_enabled();
    let result = loop {
        ctx.engine.set_gpu_enabled(true);
        let prep_started = Instant::now();
        let prep = EXECUTOR.with_borrow_mut(|slot| {
            let executor = slot.as_deref_mut().ok_or_else(|| {
                CommandError::new(ErrorCode::InternalError, "renderer not installed")
            })?;
            executor.prepare_direct_cycles(ctx.engine, ctx.config)
        });
        reserve_ms += since(prep_started);
        if let Err(err) = prep {
            ctx.engine.set_gpu_enabled(prev_gpu);
            break Err(err);
        }

        let run_started = Instant::now();
        let gpu_settings = crate::handlers::gpu::settings(ctx.config, true);
        let outcome = crate::handlers::render::metal_watchdog::with_tile_cap(active_tile_cap, || {
            crate::handlers::gpu::run_with_gpu_settings(gpu_settings, || run_local(ctx, params))
        });
        worker_ms += since(run_started);

        let is_watchdog = outcome
            .as_ref()
            .err()
            .is_some_and(crate::handlers::render::metal_watchdog::is_metal_watchdog_error);
        EXECUTOR.with_borrow_mut(|slot| {
            if let Some(executor) = slot.as_deref_mut() {
                executor.finish_direct_cycles(ctx.engine, is_watchdog);
            }
        });
        ctx.engine.set_gpu_enabled(prev_gpu);

        match outcome {
            Ok(value) => break Ok(value),
            Err(err) => {
                if is_watchdog
                    && !crate::handlers::jobs::is_cancelled()
                    && let Some(cap) = crate::handlers::render::metal_watchdog::retry_tile_cap(
                        initial_tile_cap,
                        retry_index,
                    )
                {
                    eprintln!(
                        "[baku] macOS Metal watchdog reset detected; respawning fresh \
                         Cycles worker with tile_size={cap} (retry {})",
                        retry_index + 1
                    );
                    active_tile_cap = Some(cap);
                    retry_index += 1;
                    continue;
                }
                break Err(err);
            }
        }
    };

    crate::handlers::render::metal_watchdog::cleanup_resume(&scratch_for_cleanup);
    if renderer_before.is_some() && identity().flatten() != renderer_before {
        ctx.state.producer_generation = ctx.state.producer_generation.wrapping_add(1);
    }
    eprintln!(
        "[baku] render {op:?} {}: inputs {inputs_ms:.2} reserve {reserve_ms:.2} stage - worker {worker_ms:.2} ms",
        if result.is_ok() { "direct" } else { "failed" },
    );
    match result {
        Ok(value) => {
            ctx.state.metal_tile_cap = active_tile_cap;
            Ok(value)
        }
        Err(err) => {
            if matches!(op, Operation::Sequence) {
                if let Some(dir) = params["out_dir"].as_str().filter(|s| !s.is_empty()) {
                    ba_data_abi::frames::sweep(std::path::Path::new(dir));
                }
                if let Some(store) = ba_data_abi::frames::Store::from_env() {
                    store.sweep();
                }
            }
            Err(err)
        }
    }
}

pub(crate) fn reset() {
    EXECUTOR.with_borrow_mut(|executor| {
        if let Some(executor) = executor {
            executor.reset();
        }
    });
}

fn using<T>(
    f: impl FnOnce(&mut dyn RenderExecutor) -> Result<T, CommandError>,
) -> Result<T, CommandError> {
    EXECUTOR.with_borrow_mut(|slot| {
        let executor = slot
            .as_deref_mut()
            .ok_or_else(|| CommandError::new(ErrorCode::InternalError, "renderer not installed"))?;
        let result = f(executor);
        // Also runs for a nested render, before the rest of a script.
        executor.tick();
        result
    })
}

/// [`RenderExecutor::identity`] of the installed executor; None in a session without one.
pub fn identity() -> Option<Option<Value>> {
    EXECUTOR.with_borrow(|e| e.as_ref().map(|e| e.identity()))
}

/// Resolve the same preference that the next render task will apply.
#[cfg(feature = "farm")]
pub(crate) fn farm_device(config: &BaConfig, force_gpu: bool) -> Result<Value, CommandError> {
    using(|e| {
        e.reserve(config)?;
        e.configure(&config.cycles_device)?;
        let override_device = force_gpu && config.cycles_device != "AUTO";
        if override_device {
            e.configure("AUTO")?;
        }
        let state = crate::handlers::gpu::state(false, true);
        if override_device {
            e.configure(&config.cycles_device)?;
        }
        Ok(state)
    })
}

pub fn probe(config: &BaConfig) -> Result<(), CommandError> {
    using(|e| e.reserve(config).map(|_| ()))
}

pub fn configure(config: &BaConfig) -> Result<(), CommandError> {
    using(|e| e.configure(&config.cycles_device))
}

fn cleanup(result: std::io::Result<()>) {
    if let Err(err) = result
        && err.kind() != std::io::ErrorKind::NotFound
    {
        eprintln!("[baku] renderer scratch cleanup: {err}");
    }
}

#[derive(Default)]
struct Phases {
    inputs: f64,
    reserve: f64,
    patch: Option<f64>,
    stage: Option<f64>,
    worker: Option<f64>,
}

fn since(start: Instant) -> f64 {
    start.elapsed().as_secs_f64() * 1000.0
}

pub fn dispatch(
    ctx: &mut CommandContext<'_>,
    op: Operation,
    params: &Value,
) -> Result<Value, CommandError> {
    let mut phases = Phases::default();
    let result = dispatch_timed(ctx, op, params, &mut phases);
    let fmt = |ms: Option<f64>| ms.map_or_else(|| "-".to_owned(), |ms| format!("{ms:.2}"));
    eprintln!(
        "[baku] render {op:?} {}: inputs {:.2} reserve {:.2} patch {} stage {} worker {} ms",
        match (&result, phases.stage) {
            (Err(_), _) => "failed",
            (Ok(_), Some(_)) => "exact",
            (Ok(_), None) => "patch",
        },
        phases.inputs,
        phases.reserve,
        fmt(phases.patch),
        fmt(phases.stage),
        fmt(phases.worker),
    );
    result
}

fn dispatch_timed(
    ctx: &mut CommandContext<'_>,
    op: Operation,
    params: &Value,
    phases: &mut Phases,
) -> Result<Value, CommandError> {
    if matches!(op, Operation::Preview) {
        let frame = ctx.engine.frame();
        crate::handlers::render::ensure_live_sim_frames(ctx, &[frame])?;
    }
    let started = Instant::now();
    ctx.state.inputs.refresh(ctx.engine)?;
    let bake = matches!(op, Operation::Bake | Operation::BakeImage);
    let verify = |inputs: &crate::render_inputs::Inputs, engine: &NativeEngine| {
        if bake {
            inputs.verify_bake(engine, &params["targets"])
        } else {
            inputs.verify_render()
        }
    };
    verify(&ctx.state.inputs, ctx.engine)?;
    phases.inputs = since(started);

    let renderer = identity().flatten();
    let initial_tile_cap = ctx.state.metal_tile_cap;
    let mut active_tile_cap = initial_tile_cap;
    let scratch_for_cleanup = ctx.state.scratch_dir.clone();
    crate::handlers::render::metal_watchdog::cleanup_resume(&scratch_for_cleanup);

    let mut synced_next: Option<ReplicaSync> = None;
    let prev_sync = ctx.state.replica_sync.clone();
    let result = using(|executor| {
        let started = Instant::now();
        let same = executor.reserve(ctx.config)?;
        phases.reserve = since(started);
        let scratch = ctx.state.scratch_dir.clone();
        let frames = crate::handlers::render::frame_range(ctx.engine, op, params);
        let task = |scene, metal_tile_cap| Task {
            #[cfg(feature = "farm")]
            farm_job: if ctx.config.farm {
                crate::handlers::jobs::current_job_id()
            } else {
                None
            },
            op,
            params: params.clone(),
            scene,
            scratch: scratch.clone(),
            config: ctx.config.clone(),
            frames,
            extensions: ba_ffi::loaded_extension_paths(),
            metal_tile_cap,
        };
        let next_retry_cap = |err: &CommandError, retry_index: usize| -> Option<i32> {
            if bake
                || crate::handlers::jobs::is_cancelled()
                || !crate::handlers::render::metal_watchdog::is_metal_watchdog_error(err)
            {
                return None;
            }
            crate::handlers::render::metal_watchdog::retry_tile_cap(initial_tile_cap, retry_index)
        };
        let mut retry_index = 0usize;

        // Incremental frame-only patch path: when the warm replica already holds
        // this exact authored document revision and no painted images are dirty,
        // send a tiny frame-seek delta instead of staging & reloading .render.blend.
        let cur_authored_rev = ctx.engine.authored_rev();
        let cur_generation = ctx.engine.file_generation();
        if same
            && !bake
            && !ctx.engine.has_dirty_images()
            && let Some(prev) = &prev_sync
            && prev.authored_rev == cur_authored_rev
            && prev.document_generation == cur_generation
        {
            let revision = ctx.engine.snapshot().revision();
            let delta = Delta {
                base_revision: prev.revision,
                revision,
                frame: ctx.engine.frame(),
                subframe: ctx.engine.subframe(),
                routing: routing(ctx.engine),
            };
            let started = Instant::now();
            let outcome = executor.execute(task(Scene::Patch(delta), active_tile_cap));
            phases.patch = Some(since(started));
            match outcome {
                Ok(outcome) => {
                    if let Some(reply) = outcome.reply() {
                        if reply.is_ok() {
                            synced_next = Some(ReplicaSync {
                                revision,
                                authored_rev: cur_authored_rev,
                                document_generation: cur_generation,
                            });
                        }
                        return Ok(reply);
                    }
                    // Outcome::NeedBase -> fall through cleanly to Scene::Exact.
                }
                Err(err) => {
                    if let Some(cap) = next_retry_cap(&err, retry_index) {
                        eprintln!(
                            "[baku] macOS Metal watchdog reset detected; respawning fresh \
                             worker with tile_size={cap} (retry {})",
                            retry_index + 1
                        );
                        active_tile_cap = Some(cap);
                        retry_index += 1;
                    } else {
                        return Err(err);
                    }
                }
            }
        }

        let started = Instant::now();
        let path = scratch.join(".render.blend");
        let pixels = scratch.join(".render-pixels");
        let staged = (|| {
            std::fs::create_dir_all(&scratch).map_err(|e| {
                CommandError::new(
                    ErrorCode::InternalError,
                    format!("create render scratch: {e}"),
                )
            })?;
            crate::render_flush::prepare(ctx.engine)?;
            ctx.state.inputs.refresh(ctx.engine)?;
            ctx.engine
                .file_save_exact(&path)
                .map_err(crate::handlers::session::map_shim_err)?;
            let digest = staged_digest(&path).map_err(|e| {
                CommandError::new(ErrorCode::InternalError, format!("stage render scene: {e}"))
            })?;
            if bake {
                crate::render_bake::capture_bake_inputs(ctx.engine, &pixels, &params["targets"])?;
            } else {
                crate::render_bake::capture_scoped(ctx.engine, &pixels)?;
            }
            verify(&ctx.state.inputs, ctx.engine)?;
            phases.stage = Some(since(started));
            let routing = routing(ctx.engine);
            let revision = ctx.engine.snapshot().revision();
            let doc_path_str = ctx.engine.file_path();
            let document_path = (!doc_path_str.is_empty()).then(|| PathBuf::from(doc_path_str));
            let exact_authored_rev = ctx.engine.authored_rev();
            let exact_generation = ctx.engine.file_generation();
            loop {
                if retry_index > 0 {
                    executor.reserve(ctx.config)?;
                }
                let started = Instant::now();
                let outcome = executor.execute(task(
                    Scene::Exact {
                        revision,
                        digest,
                        routing: routing.clone(),
                        document_path: document_path.clone(),
                    },
                    active_tile_cap,
                ));
                phases.worker = Some(phases.worker.unwrap_or(0.0) + since(started));
                match outcome {
                    Ok(outcome) => {
                        let reply = outcome.reply().ok_or_else(|| {
                            CommandError::new(
                                ErrorCode::InternalError,
                                "Renderer refused exact scene",
                            )
                        })?;
                        if !bake && reply.is_ok() {
                            synced_next = Some(ReplicaSync {
                                revision,
                                authored_rev: exact_authored_rev,
                                document_generation: exact_generation,
                            });
                        }
                        return Ok(reply);
                    }
                    Err(err) => {
                        if let Some(cap) = next_retry_cap(&err, retry_index) {
                            eprintln!(
                                "[baku] macOS Metal watchdog reset detected; respawning fresh \
                                 worker with tile_size={cap} (retry {})",
                                retry_index + 1
                            );
                            active_tile_cap = Some(cap);
                            retry_index += 1;
                            continue;
                        }
                        return Err(err);
                    }
                }
            }
        })();
        cleanup(std::fs::remove_file(&path));
        cleanup(std::fs::remove_dir_all(&pixels));
        staged
    });
    crate::handlers::render::metal_watchdog::cleanup_resume(&scratch_for_cleanup);
    if renderer.is_some() && identity().flatten() != renderer {
        ctx.state.producer_generation = ctx.state.producer_generation.wrapping_add(1);
    }
    ctx.state.replica_sync = if bake { None } else { synced_next };
    match result {
        Ok(reply) => {
            if reply.is_ok() {
                ctx.state.metal_tile_cap = active_tile_cap;
            }
            reply
        }
        Err(err) => {
            if matches!(op, Operation::Sequence) {
                if let Some(dir) = params["out_dir"].as_str().filter(|s| !s.is_empty()) {
                    ba_data_abi::frames::sweep(std::path::Path::new(dir));
                }
                if let Some(store) = ba_data_abi::frames::Store::from_env() {
                    store.sweep();
                }
            }
            Err(err)
        }
    }
}

pub fn bake(
    ctx: &mut CommandContext<'_>,
    name: &str,
    args: &Value,
    overrides: &Value,
) -> Result<Value, CommandError> {
    let op = match name {
        "object.bake" => Operation::Bake,
        "object.bake_image" => Operation::BakeImage,
        _ => {
            return Err(CommandError::new(
                ErrorCode::ValidationError,
                "Unknown bake operation",
            ));
        }
    };
    let targets = crate::render_bake::plan(ctx.engine, name, args, overrides, true)?;
    let dir = ctx.state.scratch_dir.join(".baked-pixels");
    if dir.exists() {
        std::fs::remove_dir_all(&dir)
            .map_err(|e| CommandError::new(ErrorCode::InternalError, e.to_string()))?;
    }
    let raw = dispatch(
        ctx,
        op,
        &serde_json::json!({"args": args, "overrides": overrides, "targets": targets}),
    );
    let result = raw.and_then(|raw| {
        if crate::render_bake::finished(&raw) {
            crate::render_bake::restore_baked(ctx.engine, &dir, &targets)?;
        }
        Ok(raw)
    });
    if dir.exists() {
        cleanup(std::fs::remove_dir_all(&dir));
    }
    result
}

#[cfg(test)]
mod metal_watchdog_tests {
    use super::*;
    use std::sync::{Arc, Mutex};

    struct ClearExecutor;
    impl Drop for ClearExecutor {
        fn drop(&mut self) {
            install(None);
        }
    }

    struct ScriptedExecutor {
        events: Arc<Mutex<Vec<String>>>,
        outcomes: std::collections::VecDeque<Result<Outcome, CommandError>>,
        reserves: usize,
    }

    impl RenderExecutor for ScriptedExecutor {
        fn reserve(&mut self, _config: &BaConfig) -> Result<bool, CommandError> {
            self.reserves += 1;
            self.events
                .lock()
                .unwrap()
                .push(format!("reserve#{}", self.reserves));
            Ok(false)
        }
        fn configure(&mut self, _device: &str) -> Result<(), CommandError> {
            Ok(())
        }
        fn execute(&mut self, task: Task) -> Result<Outcome, CommandError> {
            self.events
                .lock()
                .unwrap()
                .push(format!("exec:{:?}", task.metal_tile_cap));
            self.outcomes
                .pop_front()
                .unwrap_or_else(|| Ok(Outcome::Rendered(serde_json::json!({"ok": true}))))
        }
        fn tick(&mut self) {}
        fn identity(&self) -> Option<Value> {
            None
        }
    }

    const IMPACTING: &str = "Command buffer not completed. status = 5. \
        (PSO_GENERIC.integrator_queued_shadow_paths_array): Error Domain=MTLCommandBufferErrorDomain \
        Code=1 \"Impacting Interactivity (0000000e:kIOGPUCommandBufferCallbackErrorImpactingInteractivity)\"";
    const VICTIM: &str = "Command buffer not completed. status = 5. \
        (PSO_GENERIC.integrator_intersect_shadow): Error Domain=MTLCommandBufferErrorDomain \
        Code=1 \"Discarded (victim of GPU error/recovery) (00000005:kIOGPUCommandBufferCallbackErrorInnocentVictim)\"";

    #[test]
    fn metal_watchdog_retries_with_fresh_worker_ladder_and_remembers_tile_cap() {
        let mut eng = NativeEngine::new().unwrap();
        eng.file_reset(64, 64, 1, 24).unwrap();
        let mut state = crate::SessionState::new("metal-watchdog-ladder");
        let mut config = BaConfig::default();
        let specs = crate::spec_abi::SpecRegistry::load_all();
        let registered: Vec<String> = Vec::new();
        let events = Arc::new(Mutex::new(Vec::new()));
        let _clear = ClearExecutor;
        install(Some(Box::new(ScriptedExecutor {
            events: events.clone(),
            outcomes: [
                Err(CommandError::new(ErrorCode::BlenderError, IMPACTING)),
                Err(CommandError::new(ErrorCode::BlenderError, VICTIM)),
                Ok(Outcome::Rendered(serde_json::json!({"ok": true}))),
                Ok(Outcome::Rendered(serde_json::json!({"ok": true}))),
            ]
            .into_iter()
            .collect(),
            reserves: 0,
        })));
        let mut ctx = CommandContext {
            engine: &mut eng,
            state: &mut state,
            config: &mut config,
            registry: &specs,
            registered_commands: &registered,
        };
        let first = dispatch(&mut ctx, Operation::Frame, &serde_json::json!({})).unwrap();
        assert_eq!(first["ok"], true);
        assert_eq!(ctx.state.metal_tile_cap, Some(256));
        let second = dispatch(&mut ctx, Operation::Frame, &serde_json::json!({})).unwrap();
        assert_eq!(second["ok"], true);
        install(None);
        assert_eq!(
            *events.lock().unwrap(),
            vec![
                "reserve#1",
                "exec:None",
                "reserve#2",
                "exec:Some(512)",
                "reserve#3",
                "exec:Some(256)",
                "reserve#4",
                "exec:Some(256)",
            ]
        );
    }

    #[test]
    fn metal_watchdog_retries_are_strictly_bounded_and_ignore_non_watchdog_errors() {
        let mut eng = NativeEngine::new().unwrap();
        eng.file_reset(64, 64, 1, 24).unwrap();
        let mut state = crate::SessionState::new("metal-watchdog-bound");
        let mut config = BaConfig::default();
        let specs = crate::spec_abi::SpecRegistry::load_all();
        let registered: Vec<String> = Vec::new();

        let events = Arc::new(Mutex::new(Vec::new()));
        let _clear = ClearExecutor;
        install(Some(Box::new(ScriptedExecutor {
            events: events.clone(),
            outcomes: [
                Err(CommandError::new(ErrorCode::BlenderError, IMPACTING)),
                Err(CommandError::new(ErrorCode::BlenderError, IMPACTING)),
                Err(CommandError::new(ErrorCode::BlenderError, IMPACTING)),
                Ok(Outcome::Rendered(serde_json::json!({"unreachable": true}))),
            ]
            .into_iter()
            .collect(),
            reserves: 0,
        })));
        {
            let mut ctx = CommandContext {
                engine: &mut eng,
                state: &mut state,
                config: &mut config,
                registry: &specs,
                registered_commands: &registered,
            };
            let err = dispatch(&mut ctx, Operation::Frame, &serde_json::json!({})).unwrap_err();
            assert_eq!(err.code, ErrorCode::BlenderError);
            assert_eq!(ctx.state.metal_tile_cap, None);
        }
        install(None);
        assert_eq!(
            *events.lock().unwrap(),
            vec![
                "reserve#1",
                "exec:None",
                "reserve#2",
                "exec:Some(512)",
                "reserve#3",
                "exec:Some(256)",
            ]
        );

        let events = Arc::new(Mutex::new(Vec::new()));
        let _clear = ClearExecutor;
        install(Some(Box::new(ScriptedExecutor {
            events: events.clone(),
            outcomes: [Err(CommandError::new(
                ErrorCode::BlenderError,
                "Error Domain=MTLCommandBufferErrorDomain Code=8 \"Out of memory\"",
            ))]
            .into_iter()
            .collect(),
            reserves: 0,
        })));
        {
            let mut ctx = CommandContext {
                engine: &mut eng,
                state: &mut state,
                config: &mut config,
                registry: &specs,
                registered_commands: &registered,
            };
            assert!(dispatch(&mut ctx, Operation::Frame, &serde_json::json!({})).is_err());
        }
        install(None);
        assert_eq!(*events.lock().unwrap(), vec!["reserve#1", "exec:None"]);
    }

    #[test]
    fn direct_cycles_skips_render_blend_acquires_gpu_slot_and_retries_watchdog() {
        struct DirectMock {
            events: Arc<Mutex<Vec<String>>>,
        }
        impl RenderExecutor for DirectMock {
            fn supports_direct_cycles(&self) -> bool {
                true
            }
            fn prepare_direct_cycles(
                &mut self,
                engine: &mut NativeEngine,
                _config: &BaConfig,
            ) -> Result<String, CommandError> {
                assert!(engine.gpu_enabled(), "engine must have gpu enabled in prepare");
                self.events.lock().unwrap().push("prepare".into());
                Ok("OPTIX".into())
            }
            fn finish_direct_cycles(&mut self, _engine: &mut NativeEngine, watchdog: bool) {
                self.events
                    .lock()
                    .unwrap()
                    .push(format!("finish:{watchdog}"));
            }
            fn reserve(&mut self, _config: &BaConfig) -> Result<bool, CommandError> {
                panic!("direct Cycles must never spawn/reserve a --render-worker replica");
            }
            fn configure(&mut self, _device: &str) -> Result<(), CommandError> {
                Ok(())
            }
            fn execute(&mut self, _task: Task) -> Result<Outcome, CommandError> {
                panic!("direct Cycles must never execute a staged .render.blend task");
            }
            fn tick(&mut self) {}
            fn identity(&self) -> Option<Value> {
                Some(serde_json::json!({"backend": "OPTIX"}))
            }
        }

        let tmp = tempfile::tempdir().unwrap();
        let mut eng = NativeEngine::init_default(false).unwrap();
        let mut state = crate::SessionState::new("direct-cycles-test");
        state.scratch_dir = tmp.path().join("scratch");
        let mut config = BaConfig {
            gpu_slots: 1,
            gpu_min_free_mib: 0,
            gpu_slot_prefix: Some(tmp.path().join("slot")),
            ..Default::default()
        };
        let specs = crate::spec_abi::SpecRegistry::load_all();
        let registered: Vec<String> = Vec::new();
        let events = Arc::new(Mutex::new(Vec::new()));
        let _clear = ClearExecutor;
        install(Some(Box::new(DirectMock {
            events: events.clone(),
        })));
        assert!(supports_direct_cycles());

        let attempts = std::cell::Cell::new(0usize);
        // Wrap in an outer CPU-author run_command(None, ...) just like HandlerRegistry::dispatch.
        let out = crate::handlers::gpu::run_command(None, || {
            let mut ctx = CommandContext {
                engine: &mut eng,
                state: &mut state,
                config: &mut config,
                registry: &specs,
                registered_commands: &registered,
            };
            dispatch_direct_cycles(&mut ctx, Operation::Frame, &serde_json::json!({}), |ctx, _| {
                assert!(ctx.engine.gpu_enabled());
                assert!(enabled(), "EXECUTOR RefCell must not be borrowed during render");
                crate::handlers::gpu::acquire()?;
                let n = attempts.get();
                attempts.set(n + 1);
                if n == 0 {
                    Err(CommandError::new(ErrorCode::BlenderError, IMPACTING))
                } else {
                    Ok(serde_json::json!({"ok": true}))
                }
            })
        })
        .unwrap();
        assert_eq!(out["ok"], true);
        assert!(out.get("gpu_slot").is_some(), "gpu_slot must be reported: {out}");
        assert!(out.get("gpu_wait_ms").is_some(), "gpu_wait_ms must be reported: {out}");
        assert!(!eng.gpu_enabled(), "author engine must remain CPU-only after render");
        assert!(!state.scratch_dir.join(".render.blend").exists());
        assert_eq!(state.metal_tile_cap, Some(512));
        assert_eq!(
            *events.lock().unwrap(),
            vec!["prepare", "finish:true", "prepare", "finish:false"]
        );

        // Cancellation stops immediately without retrying.
        let cancel_flag = Arc::new(std::sync::atomic::AtomicBool::new(true));
        let cancel_attempts = std::cell::Cell::new(0usize);
        let err = crate::handlers::jobs::with_request_cancel(cancel_flag, || {
            let mut ctx = CommandContext {
                engine: &mut eng,
                state: &mut state,
                config: &mut config,
                registry: &specs,
                registered_commands: &registered,
            };
            dispatch_direct_cycles(&mut ctx, Operation::Frame, &serde_json::json!({}), |_, _| {
                cancel_attempts.set(cancel_attempts.get() + 1);
                Err(CommandError::new(ErrorCode::BlenderError, IMPACTING))
            })
        })
        .unwrap_err();
        assert_eq!(err.code, ErrorCode::BlenderError);
        assert_eq!(cancel_attempts.get(), 1);
        assert!(!eng.gpu_enabled());
        install(None);
    }

    #[test]
    fn incremental_frame_patch_need_base_fallback_and_mutation_invalidation() {
        struct RecordingExecutor {
            warm: bool,
            kinds: Arc<Mutex<Vec<String>>>,
            outcomes: std::collections::VecDeque<Result<Outcome, CommandError>>,
        }
        impl RenderExecutor for RecordingExecutor {
            fn reserve(&mut self, _config: &BaConfig) -> Result<bool, CommandError> {
                let was_warm = self.warm;
                self.warm = true;
                Ok(was_warm)
            }
            fn configure(&mut self, _device: &str) -> Result<(), CommandError> {
                Ok(())
            }
            fn execute(&mut self, task: Task) -> Result<Outcome, CommandError> {
                let tag = match &task.scene {
                    Scene::Exact { .. } => "exact".to_owned(),
                    Scene::Patch(d) => format!("patch:f{}", d.frame),
                };
                self.kinds.lock().unwrap().push(tag);
                self.outcomes
                    .pop_front()
                    .unwrap_or_else(|| Ok(Outcome::Rendered(serde_json::json!({"ok": true}))))
            }
            fn tick(&mut self) {}
            fn identity(&self) -> Option<Value> {
                None
            }
        }

        let mut eng = NativeEngine::new().unwrap();
        eng.file_reset(64, 64, 1, 24).unwrap();
        let mut state = crate::SessionState::new("patch-delta-test");
        let mut config = BaConfig::default();
        let specs = crate::spec_abi::SpecRegistry::load_all();
        let registered: Vec<String> = Vec::new();
        let kinds = Arc::new(Mutex::new(Vec::new()));
        let _clear = ClearExecutor;
        install(Some(Box::new(RecordingExecutor {
            warm: false,
            kinds: kinds.clone(),
            outcomes: [
                // 1) Frame 1 -> Exact -> Rendered
                Ok(Outcome::Rendered(serde_json::json!({"ok": true}))),
                // 2) Frame 2 -> Patch -> Rendered
                Ok(Outcome::Rendered(serde_json::json!({"ok": true}))),
                // 3) Frame 3 -> Patch -> NeedBase -> Exact -> Rendered
                Ok(Outcome::NeedBase),
                Ok(Outcome::Rendered(serde_json::json!({"ok": true}))),
                // 4) After scene mutation -> Exact -> Rendered
                Ok(Outcome::Rendered(serde_json::json!({"ok": true}))),
            ]
            .into_iter()
            .collect(),
        })));

        {
            let mut ctx = CommandContext {
                engine: &mut eng,
                state: &mut state,
                config: &mut config,
                registry: &specs,
                registered_commands: &registered,
            };
            dispatch(&mut ctx, Operation::Frame, &serde_json::json!({})).unwrap();
            ctx.engine.frame_set(2).unwrap();
            dispatch(&mut ctx, Operation::Frame, &serde_json::json!({})).unwrap();
            ctx.engine.frame_set(3).unwrap();
            dispatch(&mut ctx, Operation::Frame, &serde_json::json!({})).unwrap();
            // Mutate scene -> authored_rev changes -> must send Exact
            let scene = ctx.engine.active_scene().unwrap();
            ctx.engine
                .set_json(scene, "cycles.samples", serde_json::json!(8))
                .unwrap();
            dispatch(&mut ctx, Operation::Frame, &serde_json::json!({})).unwrap();
        }
        install(None);
        assert_eq!(
            *kinds.lock().unwrap(),
            vec!["exact", "patch:f2", "patch:f3", "exact", "exact"]
        );
    }
}