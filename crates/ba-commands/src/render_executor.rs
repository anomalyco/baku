//! Actor-side render dispatch. The author owns the public job, session and
//! scratch. The lane owns device initialization, admission and rendering.
//! Local lanes use private files, a future remote executor must seal these into
//! an immutable bundle and materialize its results before returning.
use crate::{CommandContext, mirror::Delta};
use ba_protocol::{BaConfig, CommandError, ErrorCode};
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

#[derive(Serialize, Deserialize)]
pub enum Scene {
    Exact {
        revision: u64,
        digest: u64,
        routing: Vec<Option<String>>,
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

/// Also check the live scene after WM_file_read. The byte digest alone can't
/// detect Blender choosing a different active scene, frame or camera.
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

pub fn routing(engine: &blender_sys::BlenderEngine) -> Vec<Option<String>> {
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
    /// Whether the scene's Freestyle style scripts may run, from the author's session state. The
    /// trust belongs to the scene: the lane applies it for this task alone and drops it straight
    /// after, so a warm worker never keeps one document's grant for the next.
    pub freestyle_scripts_trusted: bool,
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
    /// Reserve a lane. True only if it still holds this connection's mirror.
    fn reserve(&mut self, config: &BaConfig) -> Result<bool, CommandError>;
    fn configure(&mut self, device: &str) -> Result<(), CommandError>;
    fn execute(&mut self, task: Task) -> Result<Outcome, CommandError>;
    fn tick(&mut self);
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
            e.tick()
        }
    })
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
/// Resolve the same preference that the next render task will apply. Keep
/// the reservation through any temporary override and status read: using()
/// otherwise returns the lane to the idle eviction pool between operations.
#[cfg(feature = "farm")]
pub(crate) fn farm_device(config: &BaConfig, force_gpu: bool) -> Result<Value, CommandError> {
    using(|e| {
        e.reserve(config)?;
        // A warm replica can predate config.set(apply_engine=false).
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
        eprintln!("[baku] renderer scratch cleanup: {err}")
    }
}

/// Milliseconds of each dispatch phase, for the daemon log; the result's elapsed_ms is the
/// whole call (HandlerRegistry::run).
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
    let started = Instant::now();
    // Every operation that can introduce a cache fences the journal.
    // Re-inspect cache-bearing scenes before each dispatch: a formerly
    // baked simulation can become outdated after a parameter change.
    let state = &mut ctx.state;
    if !state.mirror.active() || state.inputs.has_cache() {
        state.mirror.invalidate();
        state.inputs.refresh(ctx.engine)?;
    }
    let bake = matches!(op, Operation::Bake | Operation::BakeImage);
    let verify = |inputs: &crate::render_inputs::Inputs| {
        if bake {
            inputs.verify_bake(ctx.engine, &params["targets"])
        } else {
            inputs.verify_render()
        }
    };
    let verified = verify(&state.inputs);
    phases.inputs = since(started);
    if let Err(error) = verified {
        state.mirror.invalidate();
        return Err(error);
    }
    let renderer = identity().flatten();
    let initial_tile_cap = ctx.state.metal_tile_cap;
    let mut active_tile_cap = initial_tile_cap;
    let scratch_for_cleanup = ctx.state.scratch_dir.clone();
    crate::handlers::render::metal_watchdog::cleanup_resume(&scratch_for_cleanup);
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
            freestyle_scripts_trusted: ctx.state.freestyle_scripts_trusted,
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
        if same
            && !bake
            && let Some(delta) = ctx.state.mirror.delta()
        {
            let started = Instant::now();
            let outcome = executor.execute(task(Scene::Patch(delta), active_tile_cap));
            phases.patch = Some(since(started));
            match outcome {
                Ok(outcome) => {
                    if let Some(reply) = outcome.reply() {
                        return Ok(reply);
                    }
                }
                Err(err) => {
                    if let Some(cap) = next_retry_cap(&err, retry_index) {
                        eprintln!(
                            "[baku] macOS Metal watchdog reset detected; respawning fresh worker with tile_size={cap} (retry {})",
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
        ctx.state.mirror.invalidate();
        let started = Instant::now();
        let path = scratch.join(".render.blend");
        let pixels = scratch.join(".render-pixels");
        let staged = (|| {
            crate::render_flush::prepare(ctx.engine)?;
            ctx.state.inputs.refresh(ctx.engine)?;
            // Blender's native file writer already streams in bounded chunks.
            ctx.engine
                .file_save_exact(&path)
                .map_err(crate::handlers::session::map_shim_err)?;
            let digest = staged_digest(&path).map_err(|e| {
                CommandError::new(ErrorCode::InternalError, format!("stage render scene: {e}"))
            })?;
            if bake {
                crate::render_bake::capture_bake_inputs(&pixels, &params["targets"])?;
            } else {
                crate::render_bake::capture_scoped(&pixels)?;
            }
            verify(&ctx.state.inputs)?;
            phases.stage = Some(since(started));
            let routing = routing(ctx.engine);
            let revision = ctx.state.mirror.revision();
            loop {
                if retry_index > 0 {
                    // The wedged worker was retired by the executor; spawn a fresh one.
                    executor.reserve(ctx.config)?;
                }
                let started = Instant::now();
                let outcome = executor.execute(task(
                    Scene::Exact {
                        revision,
                        digest,
                        routing: routing.clone(),
                    },
                    active_tile_cap,
                ));
                phases.worker = Some(phases.worker.unwrap_or(0.0) + since(started));
                match outcome {
                    Ok(outcome) => {
                        return outcome.reply().ok_or_else(|| {
                            CommandError::new(
                                ErrorCode::InternalError,
                                "Renderer refused exact scene",
                            )
                        });
                    }
                    Err(err) => {
                        if let Some(cap) = next_retry_cap(&err, retry_index) {
                            eprintln!(
                                "[baku] macOS Metal watchdog reset detected; respawning fresh worker with tile_size={cap} (retry {})",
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
    // A different renderer took over (another GPU, driver or runtime): a recipe probed before
    // this render may not record what the new one produced.
    if renderer.is_some() && identity().flatten() != renderer {
        ctx.state.producer_generation = ctx.state.producer_generation.wrapping_add(1);
    }
    match result {
        Ok(reply) => {
            if reply.is_ok() {
                ctx.state.metal_tile_cap = active_tile_cap;
            }
            ctx.state.mirror.acknowledge();
            reply
        }
        Err(err) => {
            ctx.state.mirror.invalidate();
            if matches!(op, Operation::Sequence) {
                // The failed worker has been reaped. Its OS stage leases
                // have dropped even if a kill bypassed Rust destructors.
                if let Some(dir) = params["out_dir"].as_str().filter(|s| !s.is_empty()) {
                    ba_frames::sweep(std::path::Path::new(dir));
                }
                if let Some(store) = ba_frames::Store::from_env() {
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
    ctx.state.mirror.invalidate();
    let raw = dispatch(
        ctx,
        op,
        &serde_json::json!({"args":args,"overrides":overrides,"targets":targets}),
    );
    ctx.state.mirror.invalidate();
    let result = raw.and_then(|raw| {
        if crate::render_bake::finished(&raw) {
            crate::render_bake::restore_baked(&dir, &targets)?;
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
        same_on_first_reserve: bool,
        reserves: usize,
    }

    impl RenderExecutor for ScriptedExecutor {
        fn reserve(&mut self, _config: &BaConfig) -> Result<bool, CommandError> {
            self.reserves += 1;
            self.events
                .lock()
                .unwrap()
                .push(format!("reserve#{}", self.reserves));
            Ok(self.reserves == 1 && self.same_on_first_reserve)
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
        blender_sys::shared_engine(|eng| {
            eng.file_reset(64, 64, 1, 24).unwrap();
            let mut state = crate::SessionState::new("metal-watchdog-ladder");
            let mut config = BaConfig::default();
            let specs = ba_spec::SpecRegistry::load_all();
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
                same_on_first_reserve: false,
                reserves: 0,
            })));
            let mut ctx = CommandContext {
                engine: eng,
                state: &mut state,
                config: &mut config,
                registry: &specs,
                registered_commands: &registered,
            };
            let first = dispatch(&mut ctx, Operation::Frame, &serde_json::json!({})).unwrap();
            assert_eq!(first["ok"], true);
            assert_eq!(ctx.state.metal_tile_cap, Some(256));
            // Subsequent render in the same heavy session inherits the learned 256 cap.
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
        });
    }

    #[test]
    fn metal_watchdog_retries_are_strictly_bounded_and_ignore_non_watchdog_errors() {
        blender_sys::shared_engine(|eng| {
            eng.file_reset(64, 64, 1, 24).unwrap();
            let mut state = crate::SessionState::new("metal-watchdog-bound");
            let mut config = BaConfig::default();
            let specs = ba_spec::SpecRegistry::load_all();
            let registered: Vec<String> = Vec::new();

            // 1. Exhausted ladder stops after exactly 2 retries (3 total attempts).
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
                same_on_first_reserve: false,
                reserves: 0,
            })));
            {
                let mut ctx = CommandContext {
                    engine: eng,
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

            // 2. Non-watchdog OOM error must NOT retry.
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
                same_on_first_reserve: false,
                reserves: 0,
            })));
            {
                let mut ctx = CommandContext {
                    engine: eng,
                    state: &mut state,
                    config: &mut config,
                    registry: &specs,
                registered_commands: &registered,
                };
                assert!(dispatch(&mut ctx, Operation::Frame, &serde_json::json!({})).is_err());
            }
            install(None);
            assert_eq!(*events.lock().unwrap(), vec!["reserve#1", "exec:None"]);
        });
    }
}
