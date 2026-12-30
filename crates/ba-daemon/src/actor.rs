//! Main-thread actor: the only thread allowed to touch Blender (RS-15).
//!
//! Blender may be initialised and used from exactly one OS thread, so the daemon
//! initialises it on its main thread and this loop is the only caller of command
//! handlers. Client threads deliver `ActorMsg::Dispatch` and wait for a reply.
//!
//! Jobs: the actor drains the queue, running each queued job (in submission
//! order) to completion with a `JobScope` installed. The scope fans progress events
//! out to `job.wait` subscribers and lets cancel requests interrupt a render.
//! Before each synchronous (scene-plane) request the queue is drained, so the
//! request runs after every job queued before it, even when that job's `Wake` is
//! still behind it in the channel. Control-plane commands never get here; the
//! connection threads answer them (see `server.rs`).
//!
//! Idle: `idle_shutdown_secs` after the last work (a command on this thread or a
//! job), with no request in flight and no job queued or running, the loop returns,
//! the engine is dropped (`ba_shutdown`) and VRAM is released; the socket file is
//! removed by `serve_session_with`. Liveness and monitoring calls answered on the
//! control plane (`session.ping`, `config.get`, `job.*`) are not
//! work and an open but silent connection is not either, so neither `ba daemon
//! status`/`ba daemon list` polling nor a connected-but-unused client keeps a
//! session (and its VRAM) alive.

use crate::ServerOptions;
use crate::jobs::{JobKind, JobOutcome, JobQueue, JobRecord};
use crate::server::{ActorMsg, Shared, Work};
use ba_commands::handlers::{self, jobs as cmd_jobs};
use ba_commands::{Admitted, CommandContext, HandlerRegistry, NativeEngine, SessionState};
use ba_protocol::{BaConfig, CommandError, ErrorCode, Request, Response};
use ba_spec::SpecRegistry;
use serde_json::{Value, json};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{Receiver, RecvTimeoutError};
use std::time::{Duration, Instant};

/// Opaque handle to a single operation authorized by the local broker. It is
/// never a scene parameter, session setting, job property or public tool.
#[cfg(feature = "farm")]
#[derive(Clone, serde::Serialize, serde::Deserialize)]
#[serde(try_from = "String", into = "String")]
pub(crate) struct CloudPermit {
    id: String,
    skip_home: bool,
    forward: bool,
}

impl From<CloudPermit> for String {
    fn from(p: CloudPermit) -> Self {
        if p.forward {
            format!("cloud-forward:{}", p.id)
        } else if p.skip_home {
            format!("cloud-only:{}", p.id)
        } else {
            p.id
        }
    }
}

#[cfg(feature = "farm")]
impl TryFrom<String> for CloudPermit {
    type Error = &'static str;

    fn try_from(raw: String) -> Result<Self, Self::Error> {
        let (skip_home, forward, id) = if let Some(id) = raw.strip_prefix("cloud-forward:") {
            (true, true, id)
        } else if let Some(id) = raw.strip_prefix("cloud-only:") {
            (true, false, id)
        } else {
            (false, false, raw.as_str())
        };
        if id.len() == 32 && id.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f')) {
            Ok(Self {
                id: id.to_owned(),
                skip_home,
                forward,
            })
        } else {
            Err("invalid cloud operation ID")
        }
    }
}

#[cfg(feature = "farm")]
impl CloudPermit {
    pub(crate) fn for_request(req: &Request, work: &Work) -> Option<Self> {
        let Work::Command(admitted) = work else {
            return None;
        };
        let allowed_cmd = req.cmd == "render.sequence"
            || (req.cmd == "render.frame" && admitted.params()["farm"] == true);
        if !allowed_cmd
            || admitted.cmd() != req.cmd
            || !admitted.params()["worker"].is_null()
        {
            return None;
        }
        let req_id = req.id.as_deref()?;
        if let Some(id) = req_id.strip_prefix("cloud-forward:") {
            let mut p = Self::try_from(id.to_owned()).ok()?;
            p.skip_home = true;
            p.forward = true;
            Some(p)
        } else if let Some(id) = req_id.strip_prefix("cloud-only:") {
            let mut p = Self::try_from(id.to_owned()).ok()?;
            p.skip_home = true;
            Some(p)
        } else {
            let id = req_id.strip_prefix("cloud:")?;
            Self::try_from(id.to_owned()).ok()
        }
    }

    pub(crate) fn id(&self) -> &str {
        &self.id
    }

    pub(crate) fn skip_home(&self) -> bool {
        self.skip_home
    }

    pub(crate) fn is_forward(&self) -> bool {
        self.forward
    }
}

#[cfg(feature = "farm")]
pub(crate) fn parse_bku1_cloud_permit(raw: &str) -> Result<Option<CloudPermit>, CommandError> {
    if raw.is_empty() {
        return Ok(None);
    }
    CloudPermit::try_from(raw.to_owned())
        .map(Some)
        .map_err(|_| {
            CommandError::new(
                ErrorCode::ValidationError,
                "Invalid cloud permit on binary remote-run request",
            )
        })
}

#[cfg(feature = "farm")]
pub(crate) fn exec_remote_bin_rpc(
    engine: &ba_core::dom::NativeEngine,
    state: &mut ba_commands::SessionState,
    config: &ba_protocol::BaConfig,
    call: ba_ui_rpc::binary::Call,
) -> Result<ba_ui_rpc::binary::Response, CommandError> {
    use ba_protocol::farm::remote_run::{RemoteRunResult, hex_lower, read_input_bundle_spec};
    use ba_ui_rpc::binary::{Call, Response as BinResp};
    use std::path::Path;

    match call {
        Call::RemoteRun {
            permit,
            worker,
            bundle_path,
            result_path,
            ..
        } => {
            if !config.farm {
                return Err(CommandError::new(
                    ErrorCode::InvalidState,
                    "Remote Blood execution requires farm support enabled in host config (farm: true).",
                ));
            }
            let cloud_permit = parse_bku1_cloud_permit(&permit)?;
            if cloud_permit.is_some() && !worker.is_empty() {
                return Err(CommandError::new(
                    ErrorCode::ValidationError,
                    "Cannot combine --worker with a cloud permit.",
                ));
            }
            let _cloud = CloudPermit::enter(cloud_permit);
            let bpath = Path::new(&bundle_path);
            let spec = read_input_bundle_spec(bpath).map_err(|e| {
                CommandError::new(
                    ErrorCode::InternalError,
                    format!("Cannot read BRRB0001 input bundle {}: {e}", bpath.display()),
                )
            })?;
            let worker_opt = (!worker.is_empty()).then_some(worker.as_str());
            let result = ba_commands::render_plan::run_remote_program(
                &state.session_id,
                worker_opt,
                &spec,
                bpath,
            )?;
            let is_ok = match &result {
                RemoteRunResult::Ok(ok) => {
                    state.set_remote_scene(engine, ok.pin.clone());
                    state.command_count += 1;
                    true
                }
                RemoteRunResult::Err(_) => false,
            };
            let encoded = result.encode_le().map_err(|e| {
                CommandError::new(
                    ErrorCode::InternalError,
                    format!("Failed to encode BRRR0001 result: {e}"),
                )
            })?;
            std::fs::write(&result_path, &encoded).map_err(|e| {
                CommandError::new(
                    ErrorCode::InternalError,
                    format!("Failed to write BRRR0001 result to {result_path}: {e}"),
                )
            })?;
            Ok(BinResp::RemoteRun {
                ok: is_ok,
                result_bytes: encoded.len() as u64,
            })
        }
        Call::PullScene {
            permit, dest_path, ..
        } => {
            if !config.farm {
                return Err(CommandError::new(
                    ErrorCode::InvalidState,
                    "Remote scene pull requires farm support enabled in host config (farm: true).",
                ));
            }
            let pin = state
                .active_remote_scene(engine)
                .cloned()
                .ok_or_else(|| {
                    CommandError::new(
                        ErrorCode::InvalidState,
                        format!(
                            "Session '{}' has no active pinned remote scene to pull.",
                            state.session_id
                        ),
                    )
                })?;
            let cloud_permit = parse_bku1_cloud_permit(&permit)?;
            let _cloud = CloudPermit::enter(cloud_permit);
            let (bytes, sha) = ba_commands::render_plan::pull_remote_scene(
                &state.session_id,
                &pin,
                Path::new(&dest_path),
            )?;
            Ok(BinResp::PullScene {
                bytes,
                sha256_hex: hex_lower(&sha),
            })
        }
        Call::RemoteSceneInfo { .. } => match state.active_remote_scene(engine) {
            Some(pin) => Ok(BinResp::RemoteSceneInfo {
                pinned: true,
                provider: pin.provider.clone(),
                preset: pin.preset.clone(),
                volume_id: pin.volume_id.clone(),
                seeder_hex: pin.seeder_hex(),
                manifest_hex: pin.manifest_hex(),
                logical_bytes: pin.logical_bytes,
            }),
            None => Ok(BinResp::RemoteSceneInfo {
                pinned: false,
                provider: String::new(),
                preset: String::new(),
                volume_id: String::new(),
                seeder_hex: String::new(),
                manifest_hex: String::new(),
                logical_bytes: 0,
            }),
        },
        _ => Err(CommandError::new(
            ErrorCode::ValidationError,
            "Unsupported remote binary RPC opcode",
        )),
    }
}

struct Upgrade {
    epoch: u64,
    target: String,
    reply: std::sync::mpsc::Sender<bool>,
}

struct Actor {
    upgrade: Option<Upgrade>,
    playback: handlers::watch::Playback,
    bku2_cache: crate::server::bku2_session::ActorBku2Cache,
    engine: NativeEngine,
    handlers: HandlerRegistry,
    specs: SpecRegistry,
    state: SessionState,
    config: BaConfig,
    /// The live config generation `config` reflects (handlers::config::live_config).
    config_generation: u64,
    cached_entities: Option<(u64, u64)>,
    registered_names: Vec<String>,
    queue: Arc<JobQueue>,
    opts: ServerOptions,
}

static LOG_QUIET: AtomicBool = AtomicBool::new(false);

pub(crate) fn set_log_quiet(quiet: bool) {
    LOG_QUIET.store(quiet, Ordering::Relaxed);
}

/// RFC 3339 UTC timestamp with millisecond precision for daemon and worker logs.
pub(crate) fn utc_timestamp() -> String {
    let since_epoch = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default();
    format_utc(since_epoch)
}

fn format_utc(since_epoch: Duration) -> String {
    let secs = since_epoch.as_secs() as i64;
    let millis = since_epoch.subsec_millis();
    let days = secs.div_euclid(86_400);
    let sod = secs.rem_euclid(86_400);
    // Howard Hinnant's civil_from_days (days since 1970-01-01 -> Y/M/D).
    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = mp + if mp < 10 { 3 } else { -9 };
    let year = yoe + era * 400 + i64::from(month <= 2);
    format!(
        "{year:04}-{month:02}-{day:02}T{:02}:{:02}:{:02}.{millis:03}Z",
        sod / 3_600,
        (sod % 3_600) / 60,
        sod % 60,
    )
}

pub(crate) fn log(label: &str) {
    if !LOG_QUIET.load(Ordering::Relaxed) {
        eprintln!("{} [ba-daemon] {}", utc_timestamp(), label);
    }
}

fn round3(value: f64) -> f64 {
    (value * 1000.0).round() / 1000.0
}

impl Actor {
    /// Take up a changed config file: every running daemon uses the file as it is now, under
    /// the keys this session set without persist.
    fn refresh_config(&mut self, shared: &Shared) {
        let Some((generation, next)) = handlers::config::live_config() else {
            return;
        };
        if generation == self.config_generation {
            return;
        }
        self.config_generation = generation;
        #[cfg(feature = "farm")]
        if next.farm != self.config.farm {
            if next.farm {
                crate::farm::install(&self.opts.runtime_root, &self.opts.session_id);
            } else {
                ba_commands::render_plan::install(None);
            }
        }
        if next.cycles_device != self.config.cycles_device
            && self.engine.gpu_enabled()
            && let Err(error) =
                handlers::render::activate_cycles_device(&mut self.engine, &next.cycles_device)
        {
            log(&format!(
                "config: Cycles device '{}' rejected ({}); keeping '{}'",
                next.cycles_device, error.message, self.config.cycles_device
            ));
        }
        LOG_QUIET.store(next.log_level == "error", Ordering::Relaxed);
        log(&format!(
            "config: {} changed; applied",
            handlers::config::config_path().display()
        ));
        self.config = next;
        shared.publish_config(&self.config);
    }

    fn publish_status(&mut self, shared: &Shared) {
        let generation = self.state.producer_generation();
        let cached = self
            .cached_entities
            .and_then(|(g, count)| (g == generation).then_some(count));
        let (snapshot, count) = handlers::session::capture_status_snapshot(
            &self.engine,
            &self.state,
            &self.config,
            &self.registered_names,
            cached,
        );
        self.cached_entities = Some((generation, count));
        shared.publish_status(snapshot);
    }

    fn idle_limit(&self) -> Duration {
        match self.opts.idle_shutdown {
            Some(limit) => limit,
            None => Duration::from_secs(self.config.idle_shutdown_secs),
        }
    }

    /// Idle: no request in flight on any connection (a `program.run` counts from its arrival to
    /// its reply, every render and wait inside it included), no job queued or running, and no
    /// thread at work.
    fn is_idle(&self, shared: &Shared) -> bool {
        shared.in_flight.load(Ordering::SeqCst) == 0
            && shared.ui_subscribers.load(Ordering::SeqCst) == 0
            && self.queue.pending() == 0
            && self.queue.running() == 0
            && !handlers::session::working()
    }

    fn should_idle_shutdown(&self, shared: &Shared) -> bool {
        let limit = self.idle_limit();
        !limit.is_zero() && self.is_idle(shared) && shared.idle_for() >= limit
    }

    /// A session started eagerly for a caller that has not used it (`BAKU_UNCLAIMED`) is not
    /// kept: the lease promises to start work at once, not to warm a worker nobody asked for.
    /// Any real operation claims it (`Shared::claim`), so an unclaimed session that expires here
    /// never had one; no job is ever expired, since a queued or running job keeps the daemon
    /// through [`Self::is_idle`]. A caller that leaves does not end a session either (EOF only
    /// closes its connection): that ownership decision is the client's.
    fn unclaimed_exit(&self, shared: &Shared) -> Option<&'static str> {
        if Instant::now() < shared.unclaimed()?
            || !self.is_idle(shared)
            || shared.idle_for() < shared.lease?
        {
            return None;
        }
        Some("unclaimed: its start lease ended before its first operation")
    }

    /// `admitted` was validated as the request arrived (`server::admit`); nothing here checks it
    /// again.
    fn dispatch(&mut self, req: &Request, admitted: &Admitted) -> Response {
        let started = Instant::now();
        let prev_ext = std::mem::replace(
            &mut self.state.extensions_project,
            req.extensions
                .as_ref()
                .filter(|s| !s.is_empty())
                .map(std::path::PathBuf::from),
        );
        let mut result = if handlers::config::is_control(admitted.cmd()) {
            // config.set verifies a changed device on the renderer, applies, persists and
            // publishes to the live config in its handler.
            let names = self.handlers.names();
            let gpu = handlers::gpu::settings(&self.config, self.engine.gpu_enabled());
            let mut ctx = CommandContext {
                engine: &mut self.engine,
                state: &mut self.state,
                config: &mut self.config,
                registry: &self.specs,
                registered_commands: &names,
            };
            handlers::gpu::run_command(gpu, || {
                handlers::config::control(admitted, &mut ctx).unwrap_or_else(|| {
                    Err(CommandError::new(
                        ErrorCode::InternalError,
                        format!("No control handler for '{}'", req.cmd),
                    ))
                })
            })
        } else {
            self.handlers.run(
                admitted,
                &mut self.engine,
                &mut self.state,
                &mut self.config,
                &self.specs,
            )
        };
        self.state.extensions_project = prev_ext;
        if matches!(
            admitted.cmd(),
            "session.reset"
                | "session.open"
                | "session.save"
                | "snapshot.save"
                | "snapshot.restore"
                | "program.run"
                | "camera.fit"
                | "render.frame"
                | "render.sequence"
                | "render.contact_sheet"
        ) {
            trim_heap();
        }
        if admitted.cmd() == "session.info"
            && let Ok(Value::Object(ref mut info)) = result
        {
            if let Some(cache) = handlers::session::cache_fallback()
                && let Some(Value::Object(gpu)) = info.get_mut("gpu")
                && !gpu.contains_key("cache_fallback")
            {
                gpu.insert("cache_fallback".to_string(), cache.clone());
            }
            if let Some(fs) = handlers::session::runtime_fs()
                && !info.contains_key("runtime_fs")
            {
                info.insert("runtime_fs".to_string(), json!(fs));
            }
        }
        let elapsed = started.elapsed().as_secs_f64() * 1000.0;
        match result {
            Ok(value) => Response::ok(req.id.clone(), value, elapsed),
            Err(error) => Response::err(req.id.clone(), error.to_body(), elapsed),
        }
    }

    fn execute_kind(&mut self, job: &JobRecord) -> Result<Value, CommandError> {
        let prev_ext = self.state.extensions_project.clone();
        if let Some(ref ext_dir) = job.extensions {
            self.state.extensions_project = Some(ext_dir.clone());
        }
        let outcome = match &job.kind {
            JobKind::Command(admitted) => self.handlers.run(
                admitted,
                &mut self.engine,
                &mut self.state,
                &mut self.config,
                &self.specs,
            ),
            JobKind::SelfTest { steps, step_ms } => self.selftest(*steps, *step_ms),
        };
        self.state.extensions_project = prev_ext;
        outcome
    }

    /// GPU-free job used by diagnostics/tests to exercise progress and cancel.
    fn selftest(&mut self, steps: i32, step_ms: u64) -> Result<Value, CommandError> {
        let total = steps.max(1);
        let step_sleep = Duration::from_millis(step_ms.min(2000));
        let started = Instant::now();
        for step in 1..=total {
            if cmd_jobs::is_cancelled() {
                return Err(CommandError::new(
                    ErrorCode::JobCancelled,
                    "daemon.selftest cancelled",
                ));
            }
            std::thread::sleep(step_sleep);
            if let Some(scope) = cmd_jobs::current_scope() {
                scope.record_frame_stage(step, step, total, step as f32 / total as f32, "step");
            }
        }
        Ok(json!({
            "steps": total,
            "step_ms": step_ms,
            "elapsed_ms": round3(started.elapsed().as_secs_f64() * 1000.0),
            "gpu": false,
        }))
    }

    fn run_job(&mut self, job: JobRecord) {
        self.playback.invalidate();
        let job_id = job.id.clone();
        let cancel = self
            .queue
            .cancel_flag(&job_id)
            .unwrap_or_else(|| Arc::new(AtomicBool::new(false)));
        let queue = Arc::clone(&self.queue);
        let scope = Arc::new(
            cmd_jobs::JobScope::new(job_id.clone(), Arc::clone(&cancel), move |event| {
                queue.progress_event(event)
            })
            .with_total_frames(job.total_frames),
        );
        log(&format!("job {} started: {}", job_id, job.cmd));
        let started = Instant::now();
        handlers::session::work_started();
        let outcome = cmd_jobs::with_job_scope(Arc::clone(&scope), || self.execute_kind(&job));
        let elapsed = started.elapsed().as_secs_f64() * 1000.0;
        let cancelled = cancel.load(Ordering::Relaxed) || self.queue.is_cancel_requested(&job_id);
        // A cancel that loses the race against a command that already finished is
        // reported honestly: the work succeeded, and cancel_requested stays true
        // on the record. Cancelled renders/scripts return an error instead.
        let outcome = match outcome {
            Ok(value) => JobOutcome::Succeeded(value),
            Err(error) => {
                if cancelled || error.code == ErrorCode::JobCancelled {
                    JobOutcome::Cancelled(error.message)
                } else {
                    JobOutcome::Failed(error.to_body())
                }
            }
        };
        let label = match &outcome {
            JobOutcome::Succeeded(_) => "succeeded",
            JobOutcome::Failed(_) => "failed",
            JobOutcome::Cancelled(_) => "cancelled",
        };
        self.queue.finish(&job_id, outcome);
        // The job is work until here: a client asking meanwhile saw 0, and the idle
        // window restarts when it finished (see `handlers::session::work_started`).
        handlers::session::work_finished();
        log(&format!("job {} {} in {:.1} ms", job_id, label, elapsed));
    }
}

/// The answer to a request the actor will not run because the daemon is stopping.
fn refused(req: &Request) -> Response {
    Response::err(
        req.id.clone(),
        crate::server::stopping_error().to_body(),
        0.0,
    )
    .with_build(crate::server::build())
}

fn stopping(actor: &Actor, shared: &Shared) -> bool {
    actor.state.shutdown_requested
        || shared.stop_requested.load(Ordering::SeqCst)
        || shared.shutdown.load(Ordering::SeqCst)
}

pub(crate) fn trim_heap() {
    // SAFETY: glibc releases only unused pages from its own arenas.
    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    unsafe {
        libc::malloc_trim(0);
    }
}

/// Run queued jobs back to back until the queue is empty or shutdown is requested.
fn drain_jobs(actor: &mut Actor, shared: &Shared) {
    while !stopping(actor, shared) {
        let Some(job) = actor.queue.take_next() else {
            break;
        };
        actor.refresh_config(shared);
        let before = actor.state.producer_generation();
        actor.run_job(job);
        trim_heap();
        if actor.state.producer_generation() != before {
            scene_changed(shared);
        }
        shared.publish_config(&actor.config);
        actor.publish_status(shared);
    }
}

fn scene_changed(shared: &Shared) {
    *shared.scene_revision.lock().unwrap() += 1;
    shared.changed.notify_all();
}

fn handle_msg(actor: &mut Actor, shared: &Shared, msg: ActorMsg) {
    match msg {
        // A wake is only a nudge to look at the queue: it changes nothing, so it is not activity.
        ActorMsg::Wake => {}
        ActorMsg::BinRpc { call, reply, gone } => {
            use ba_ui_rpc::binary::{Call, RenderedFrame, Response as BinResp};
            let is_program_run = matches!(*call, Call::ProgramRun { .. });
            let is_work = is_program_run
                || matches!(*call, Call::RenderFrame { .. } | Call::RenderSequence { .. });
            if is_work {
                handlers::session::work_started();
            }
            let before_gen = actor.state.producer_generation();
            let _ = actor.engine.flush_deferred_eval();
            let res = if gone.load(Ordering::SeqCst) {
                Err(CommandError::new(
                    ErrorCode::JobCancelled,
                    "Cancelled before it ran: the client disconnected",
                ))
            } else {
                cmd_jobs::with_request_cancel(gone, || match *call {
                    Call::SessionInfo {
                        want_digest,
                        camera,
                        ..
                    } => handlers::session::session_info_binary(
                        &actor.engine,
                        &mut actor.state,
                        want_digest,
                        camera.as_deref(),
                    )
                    .map(|info| BinResp::SessionInfo {
                        session_id: info.session_id,
                        pid: info.pid,
                        producer_generation: info.producer_generation,
                        scene: info.scene,
                        filepath: info.filepath,
                        dirty: info.dirty,
                        sequence_digest: info.sequence_digest,
                    }),
                    Call::RenderFrame {
                        frame,
                        width,
                        height,
                        percentage,
                        samples,
                        engine,
                        device,
                        file_format,
                        film_transparent,
                        camera,
                        scene,
                        passes,
                        path,
                        use_cache,
                        ..
                    } => {
                        let names = actor.handlers.names();
                        let mut ctx = CommandContext {
                            engine: &mut actor.engine,
                            state: &mut actor.state,
                            config: &mut actor.config,
                            registry: &actor.specs,
                            registered_commands: &names,
                        };
                        handlers::render::render_frame_binary(
                            &mut ctx,
                            &handlers::render::BinaryRenderFrameReq {
                                frame,
                                width,
                                height,
                                percentage,
                                samples,
                                engine,
                                device,
                                file_format,
                                film_transparent,
                                camera,
                                scene,
                                passes,
                                path,
                                use_cache,
                            },
                        )
                        .map(|r| BinResp::RenderFrame {
                            path: r.path,
                            frame: r.frame,
                            width: r.width,
                            height: r.height,
                            file_format: r.file_format,
                            bytes: r.bytes,
                            producer_generation: r.producer_generation,
                            cached: r.cached,
                        })
                    }
                    Call::RenderSequence {
                        start,
                        end,
                        step,
                        frames,
                        width,
                        height,
                        percentage,
                        samples,
                        engine,
                        device,
                        file_format,
                        film_transparent,
                        camera,
                        scene,
                        passes,
                        output_dir,
                        use_cache,
                        ..
                    } => {
                        let names = actor.handlers.names();
                        let mut ctx = CommandContext {
                            engine: &mut actor.engine,
                            state: &mut actor.state,
                            config: &mut actor.config,
                            registry: &actor.specs,
                            registered_commands: &names,
                        };
                        handlers::render::render_sequence_binary(
                            &mut ctx,
                            &handlers::render::BinaryRenderSequenceReq {
                                start,
                                end,
                                step,
                                frames,
                                width,
                                height,
                                percentage,
                                samples,
                                engine,
                                device,
                                file_format,
                                film_transparent,
                                camera,
                                scene,
                                passes,
                                output_dir,
                                use_cache,
                            },
                        )
                        .map(|r| BinResp::RenderSequence {
                            sequence_digest: r.sequence_digest,
                            producer_generation: r.producer_generation,
                            cached_count: r.cached_count,
                            rendered_count: r.rendered_count,
                            frames: r
                                .frames
                                .into_iter()
                                .map(|f| RenderedFrame {
                                    frame: f.frame,
                                    path: f.path,
                                    cached: f.cached,
                                })
                                .collect(),
                        })
                    }
                    Call::ProgramRun {
                        mode,
                        program,
                        cwd,
                        inputs,
                        args,
                        denoise,
                        include_qa,
                        ..
                    } => {
                        let names = actor.handlers.names();
                        let runtime_root = actor.opts.runtime_root.clone();
                        let mut ctx = CommandContext {
                            engine: &mut actor.engine,
                            state: &mut actor.state,
                            config: &mut actor.config,
                            registry: &actor.specs,
                            registered_commands: &names,
                        };
                        let req = handlers::blood::BinaryProgramRunReq {
                            mode,
                            program,
                            cwd,
                            inputs,
                            args: args.into_iter().map(|a| (a.key, a.value)).collect(),
                            denoise,
                            include_qa,
                        };
                        let out = handlers::blood::program_run_binary(
                            &mut ctx,
                            &req,
                            Some(&runtime_root),
                        );
                        if out.is_ok() {
                            ctx.state.command_count += 1;
                        }
                        out.map(|r| BinResp::ProgramRun {
                            cache_hit: r.cache_hit,
                            compile_ms: r.compile_ms,
                            dlopen_exec_ms: r.dlopen_exec_ms,
                            sync_ms: r.sync_ms,
                            flush_ms: r.flush_ms,
                            worker_render_ms: r.worker_render_ms,
                            worker_pid: r.worker_pid,
                            artifact_hash: r.artifact_hash,
                        })
                    }
                    #[cfg(feature = "farm")]
                    call @ (Call::RemoteRun { .. }
                    | Call::PullScene { .. }
                    | Call::RemoteSceneInfo { .. }) => {
                        exec_remote_bin_rpc(&actor.engine, &mut actor.state, &actor.config, call)
                    }
                    _ => Err(CommandError::new(
                        ErrorCode::ValidationError,
                        "Unsupported binary RPC opcode",
                    )),
                })
            };
            if is_program_run {
                if actor.state.producer_generation() != before_gen {
                    shared.last_actor_role.store(1, Ordering::Release);
                    scene_changed(shared);
                }
                actor.publish_status(shared);
            }
            let _ = reply.send(res);
            if is_work {
                handlers::session::work_finished();
            }
        }
        ActorMsg::ExtV2 { op, reply } => {
            handlers::session::work_started();
            let res = crate::server::bku2_ext::execute_on_actor(
                &mut actor.engine,
                &mut actor.state,
                op,
            );
            let _ = reply.send(res);
            handlers::session::work_finished();
        }
        // State polling is observation. It cannot renew the session idle lease.
        msg @ ActorMsg::Dispatch {
            work: Work::Panel(_),
            ..
        } => handle_dispatch(actor, shared, msg),
        ActorMsg::ParkClean {
            epoch,
            target,
            reply,
        } => {
            if actor.upgrade.is_none() {
                actor.upgrade = Some(Upgrade {
                    epoch,
                    target,
                    reply,
                });
            }
        }
        ActorMsg::Bku2(req) => {
            crate::server::bku2_session::handle_actor_req(
                req,
                &mut actor.bku2_cache,
                &mut actor.playback,
                &mut actor.engine,
                &actor.handlers,
                &actor.specs,
                &mut actor.state,
                &mut actor.config,
                shared,
            );
            actor.publish_status(shared);
        }
        msg @ ActorMsg::Dispatch { .. } => {
            // A real message ends the session's idle advertisement before any of its work runs,
            // whether it arrived first or was drained after a Wake. A dispatch can queue and run
            // jobs for minutes, and nothing may still tell a supervisor (and a waiting peer
            // choosing a parking victim) that this session is idle.
            handlers::session::work_started();
            handle_dispatch(actor, shared, msg);
            handlers::session::work_finished();
        }
    }
}

fn handle_dispatch(actor: &mut Actor, shared: &Shared, msg: ActorMsg) {
    let ActorMsg::Dispatch {
        req,
        work,
        reply,
        gone,
        scene_replace,
    } = msg
    else {
        return;
    };
    actor.refresh_config(shared);
    // It has started: a job submitted from here is queued after it (server::submit_job
    // refuses jobs while it waits in the channel).
    if scene_replace {
        shared.end_scene_replace();
    }
    // Jobs queued before this request was accepted run first (documented order),
    // even when their Wake is still behind other messages in the channel. A
    // scene-replacing open/reset is the exception: it was admitted while no job was
    // queued, so every job queued since belongs after it, never before it.
    if !scene_replace {
        drain_jobs(actor, shared);
    }
    // A stopping daemon runs nothing more; the client starts a fresh one for it.
    if stopping(actor, shared) {
        let _ = reply.send(refused(&req));
        return;
    }
    *shared.running.lock().unwrap_or_else(|e| e.into_inner()) = Some(crate::server::Running {
        gone: Arc::clone(&gone),
        command: req.cmd.clone(),
        since: Instant::now(),
    });
    let _ = actor.engine.flush_deferred_eval();
    let before = actor.state.producer_generation();
    let mut resp = if gone.load(Ordering::SeqCst) {
        let error = CommandError::new(
            ErrorCode::JobCancelled,
            "Cancelled before it ran: the client disconnected",
        );
        Response::err(req.id.clone(), error.to_body(), 0.0)
    } else {
        cmd_jobs::with_request_cancel(gone, || match &work {
            Work::Command(admitted) | Work::Invoke(admitted) => {
                let before_gen = actor.engine.doc_generation();
                let before_rev = actor.engine.snapshot().revision();
                let before_touch = actor.state.script_touch_epoch;
                // Only after draining earlier jobs. In particular a script
                // invoking render.sequence never inherits a request ID.
                #[cfg(feature = "farm")]
                let _cloud = CloudPermit::enter(CloudPermit::for_request(&req, &work));
                let response = actor.dispatch(&req, admitted);
                if actor.engine.doc_generation() != before_gen
                    || actor.engine.snapshot().revision() != before_rev
                    || actor.state.script_touch_epoch != before_touch
                {
                    actor.playback.invalidate();
                }
                response
            }
            Work::Panel(admitted) => {
                let before_gen = actor.engine.doc_generation();
                let before_rev = actor.engine.snapshot().revision();
                let before_touch = actor.state.script_touch_epoch;
                let response = actor.dispatch(&req, admitted);
                if actor.engine.doc_generation() != before_gen
                    || actor.engine.snapshot().revision() != before_rev
                    || actor.state.script_touch_epoch != before_touch
                {
                    actor.playback.invalidate();
                }
                response
            }
            Work::SetFrame(frame) => {
                match handlers::watch::set_frame(&mut actor.engine, &mut actor.state, *frame) {
                    Ok(()) => {
                        actor.playback.frame_changed();
                        Response::ok(None, json!({"frame":frame}), 0.0)
                    }
                    Err(e) => {
                        actor.playback.invalidate();
                        Response::err(None, e.to_body(), 0.0)
                    }
                }
            }
            #[cfg(feature = "farm")]
            Work::FarmPreflight(admitted, require_gpu, cloud_only, cloud_targets) => {
                let started = Instant::now();
                let names = actor.handlers.names();
                let mut ctx = CommandContext {
                    engine: &mut actor.engine,
                    state: &mut actor.state,
                    config: &mut actor.config,
                    registry: &actor.specs,
                    registered_commands: &names,
                };
                let res = handlers::render::preflight_farm_sequence_with_targets(
                    &mut ctx,
                    admitted.params(),
                    *require_gpu,
                    *cloud_only,
                    cloud_targets,
                );
                let elapsed = started.elapsed().as_secs_f64() * 1000.0;
                match res {
                    Ok(value) => Response::ok(req.id.clone(), value, elapsed),
                    Err(e) => Response::err(req.id.clone(), e.to_body(), elapsed),
                }
            }
        })
    };
    *shared.running.lock().unwrap_or_else(|e| e.into_inner()) = None;
    if (resp.ok && matches!(work, Work::Invoke(_) | Work::SetFrame(_)))
        || (matches!(work, Work::Command(_)) && before != actor.state.producer_generation())
    {
        if matches!(work, Work::Command(_)) {
            shared.last_actor_role.store(1, Ordering::Release);
        }
        scene_changed(shared);
        if matches!(work, Work::Invoke(_) | Work::SetFrame(_))
            && let Some(result) = resp.result.as_mut()
        {
            result["scene_revision"] = (*shared.scene_revision.lock().unwrap()).into();
        }
    }
    shared.publish_config(&actor.config);
    actor.publish_status(shared);
    let _ = reply.send(resp);
}

/// The session's config, read once at start (with the --log-level override), and Cycles'
/// compute device resolved from it, so scene.cycles.device decides every Cycles render from the
/// first call. It takes no GPU slot. Runs before the socket is bound: every answer, the control
/// plane's session.ping included, then reports the resolved device.
pub(crate) fn start(
    engine: &mut NativeEngine,
    opts: &ServerOptions,
) -> (BaConfig, handlers::config::ConfigStatus) {
    // --log-level is this session's own setting, kept over config file changes.
    let mut overrides = std::collections::BTreeMap::new();
    if let Some(level) = &opts.log_level
        && let Ok(value) = serde_json::to_value(level)
    {
        overrides.insert("log_level".to_string(), value);
    }
    let (config, status) = handlers::config::live_start(overrides);
    #[cfg(feature = "farm")]
    if config.farm {
        crate::farm::install(&opts.runtime_root, &opts.session_id);
    }
    LOG_QUIET.store(config.log_level == "error", Ordering::Relaxed);
    for line in handlers::config::status_warnings(&status) {
        log(&line);
    }
    handlers::render::init_cycles_device(engine, &config);
    (config, status)
}

/// Run the actor loop until shutdown, idle timeout or channel close.
pub(crate) fn run(
    engine: NativeEngine,
    opts: ServerOptions,
    (config, status): (BaConfig, handlers::config::ConfigStatus),
    state: SessionState,
    shared: Arc<Shared>,
    rx: Receiver<ActorMsg>,
    park_on_idle: bool,
) -> Result<Option<ba_supervisor::FileLock>, String> {
    cmd_jobs::set_engine_ready(true);

    let handlers = HandlerRegistry::new();
    let registered_names = handlers.names();
    let mut actor = Actor {
        upgrade: None,
        playback: Default::default(),
        bku2_cache: Default::default(),
        engine,
        handlers,
        specs: SpecRegistry::load_all(),
        state,
        config,
        config_generation: 0,
        cached_entities: None,
        registered_names,
        queue: Arc::clone(&shared.queue),
        opts: opts.clone(),
    };
    log(&format!(
        "session '{}' ready (gpu={}, idle_shutdown={:?}, config={})",
        opts.session_id,
        opts.gpu,
        actor.idle_limit(),
        status.path.display()
    ));
    shared.publish_config(&actor.config);
    actor.publish_status(&shared);

    let mut handoff = None;
    let reason: &str = loop {
        // Re-check writers between samples, even when multiple observers'
        // Wake messages were coalesced by the preceding drain.
        let wait = if shared.observers.lock().unwrap().is_empty() {
            Duration::from_millis(200)
        } else {
            Duration::ZERO
        };
        match rx.recv_timeout(wait) {
            Ok(msg) => handle_msg(&mut actor, &shared, msg),
            Err(RecvTimeoutError::Timeout) => actor.refresh_config(&shared),
            Err(RecvTimeoutError::Disconnected) => break "all clients closed",
        }
        while let Ok(msg) = rx.try_recv() {
            handle_msg(&mut actor, &shared, msg);
        }
        if actor.state.shutdown_requested || shared.stop_requested.load(Ordering::SeqCst) {
            break "session.shutdown";
        }
        if shared.shutdown.load(Ordering::SeqCst) {
            break "server shutdown";
        }

        drain_jobs(&mut actor, &shared);
        if actor.state.shutdown_requested || shared.stop_requested.load(Ordering::SeqCst) {
            break "session.shutdown";
        }
        ba_commands::render_executor::tick_with_engine(&mut actor.engine);
        let pending = shared.observers.lock().unwrap().pop_front();
        if let Some(request) = pending
            && !request.gone.load(Ordering::Acquire)
        {
            let revision = *shared.scene_revision.lock().unwrap();
            let result = cmd_jobs::with_request_cancel(request.gone, || {
                actor.observe(request.read, revision)
            });
            let _ = request.reply.send(result);
        }
        if let Some(reason) = actor.unclaimed_exit(&shared) {
            break reason;
        }
        // Dropping an upgrade reply without sending means "declined".
        // Never turn a failed upgrade into the idle shutdown path.
        let upgrade = actor.upgrade.take();
        if upgrade.is_some() || actor.should_idle_shutdown(&shared) {
            if upgrade.is_none() && (!(park_on_idle || opts.gpu) || shared.unclaimed().is_some()) {
                if shared.begin_idle_exit() {
                    break "idle timeout";
                }
                continue;
            }
            let epoch = upgrade
                .as_ref()
                .map_or_else(|| shared.work_sequence(), |request| request.epoch);
            if upgrade.is_some()
                && (!actor.is_idle(&shared) || actor.state.dirty || shared.unclaimed().is_some())
            {
                continue;
            }
            let transition =
                match ba_supervisor::parking::transition(&opts.runtime_root, &opts.session_id) {
                    Ok(lock) => lock,
                    Err(e) => {
                        log(&format!("parking refused: {e}"));
                        if upgrade.is_none() && shared.begin_idle_exit() {
                            break "idle timeout";
                        }
                        continue;
                    }
                };
            if !shared.begin_park() {
                continue;
            }

            if shared.work_sequence() != epoch
                || stopping(&actor, &shared)
                || (upgrade.is_some() && (actor.state.dirty || !actor.is_idle(&shared)))
            {
                shared.abort_park();
                continue;
            }
            let result = ba_supervisor::parking::commit(
                &opts.runtime_root,
                &opts.session_id,
                &actor.config,
                actor.state.dirty || !actor.state.snapshots.is_empty(),
                |dir| {
                    let mut history = actor.queue.checkpoint()?;
                    ba_supervisor::parking::stage_previews(
                        &mut history,
                        &actor.state.scratch_dir,
                        dir,
                    )?;
                    // Returned scratch paths would expire on exit; leave their
                    // owner resident until a durable equivalent exists.
                    for entry in
                        std::fs::read_dir(&actor.state.scratch_dir).map_err(|e| e.to_string())?
                    {
                        let entry = entry.map_err(|e| e.to_string())?;
                        if entry.path().is_file()
                            && !entry.file_name().to_string_lossy().starts_with('.')
                            && !ba_supervisor::parking::preview_cache(&entry.file_name())
                            && !actor
                                .state
                                .snapshots
                                .values()
                                .any(|s| s.path == entry.path())
                        {
                            return Err("live session scratch output cannot be relocated".into());
                        }
                    }
                    let _ = actor.engine.flush_deferred_eval();
                    let mut meta =
                        ba_commands::checkpoint::save(dir, &mut actor.engine, &mut actor.state)?;
                    // Only this clean checkpoint may cross builds, and
                    // only to the exact requested target. Ordinary parked
                    // scenes remain pinned to their writer.
                    if let Some(request) = &upgrade {
                        meta["upgrade_to"] = json!(request.target);
                    }
                    meta["gpu_capable"] = json!(opts.gpu);
                    meta["overrides"] = json!(handlers::config::session_overrides());
                    meta["job_history"] = history;
                    let file =
                        std::fs::File::create(dir.join("state.json")).map_err(|e| e.to_string())?;
                    serde_json::to_writer(file, &meta).map_err(|e| e.to_string())?;
                    Ok(
                        json!({"file":meta["file"],"dirty":meta["dirty"],"gpu_capable":meta["gpu_capable"]}),
                    )
                },
            );
            match result {
                Ok(()) => {
                    // A shutdown acknowledged during checkpointing ends
                    // this document instead of leaving a parked copy.
                    let mut committed = shared
                        .upgrade_committed
                        .lock()
                        .unwrap_or_else(|e| e.into_inner());
                    handoff = Some(transition);
                    if shared.stop_requested.load(Ordering::SeqCst) {
                        ba_supervisor::parking::close(&opts.runtime_root, &opts.session_id)?;
                        if let Some(request) = upgrade {
                            let _ = request.reply.send(false);
                        }
                        break "closed during parking";
                    }
                    if let Some(request) = upgrade {
                        *committed = true;
                        let _ = request.reply.send(true);
                        break "clean upgrade";
                    }
                    break "parked on idle timeout";
                }
                Err(reason) => {
                    log(&format!("parking refused: {reason}"));
                    if upgrade.is_some() {
                        shared.abort_park();
                        continue;
                    }
                    shared.stop_requested.store(true, Ordering::SeqCst);
                    break "idle timeout";
                }
            }
        }
    };
    // Whatever comes in from here on is refused unrun, and so is every request still queued.
    shared.stop_requested.store(true, Ordering::SeqCst);
    while let Ok(msg) = rx.try_recv() {
        match msg {
            ActorMsg::Dispatch { req, reply, .. } => {
                let _ = reply.send(refused(&req));
            }
            ActorMsg::BinRpc { reply, .. } => {
                let _ = reply.send(Err(CommandError::new(
                    ErrorCode::SessionStopping,
                    "Daemon shut down before the request could run",
                )));
            }
            _ => {}
        }
    }
    while let Some(job) = actor.queue.take_next() {
        actor.queue.finish(
            &job.id,
            JobOutcome::Cancelled("Daemon shut down before the job could run".to_string()),
        );
    }
    // Stop honouring cross-thread cancel before the engine is dropped below.
    cmd_jobs::set_engine_ready(false);
    let _ = ba_core::perf_ring::global().flush(ba_core::perf_ring::FlushTrigger::Shutdown);
    log(&format!(
        "shutting down ({}) - dropping Blender to release VRAM",
        reason
    ));
    Ok(handoff)
}

impl Actor {
    fn observe(
        &mut self,
        read: crate::observe::Read,
        revision: u64,
    ) -> Result<crate::observe::Sample, String> {
        use crate::observe::Sample;
        self.engine
            .flush_deferred_eval()
            .map_err(|e| e.to_string())?;
        use ba_commands::render_executor::{self, Operation};
        if let crate::observe::Read::Pack(range) = read {
            let (header, bytes) = handlers::playback::capture(&mut self.engine, range, revision)?;
            return Ok(Sample::Pack(header, bytes));
        }
        if let crate::observe::Read::Lint(params) = read {
            return self
                .handlers
                .dispatch(
                    "scene.lint",
                    &params,
                    &mut self.engine,
                    &mut self.state,
                    &mut self.config,
                    &self.specs,
                )
                .map(Sample::Lint)
                .map_err(|e| e.to_string());
        }
        if let crate::observe::Read::Preview(params) = read {
            if self.engine.gpu_enabled() && !render_executor::enabled() {
                let samples = params["samples"]
                    .as_u64()
                    .and_then(|n| u8::try_from(n).ok())
                    .unwrap_or_default();
                return handlers::render::watch_preview_options(
                    &mut self.engine,
                    &self.config,
                    samples,
                    &params,
                )
                .map(Sample::Png)
                .map_err(|e| e.to_string());
            }
            let names = self.handlers.names();
            let mut ctx = CommandContext {
                engine: &mut self.engine,
                state: &mut self.state,
                config: &mut self.config,
                registry: &self.specs,
                registered_commands: &names,
            };
            let result = render_executor::dispatch(&mut ctx, Operation::Preview, &params)
                .map_err(|e| e.to_string())?;
            let png = base64::Engine::decode(
                &base64::engine::general_purpose::STANDARD,
                result["png"].as_str().ok_or("no preview")?,
            )
            .map_err(|e| e.to_string())?;
            return Ok(Sample::Png(png));
        }
        Ok(Sample::Scene(self.playback.sample(&self.engine)?, revision))
    }
}

#[cfg(feature = "farm")]
#[test]
fn only_an_unpinned_top_level_sequence_accepts_a_cloud_id() {
    let handlers = HandlerRegistry::new();
    let specs = SpecRegistry::load_all();
    let admit = |req: &Request| handlers.admit(&req.cmd, &req.params, &specs).unwrap();
    let id = "0123456789abcdef".repeat(2);
    let req =
        Request::new("render.sequence", json!({"out_dir":"frames"})).with_id(format!("cloud:{id}"));
    let work = Work::Command(admit(&req));
    assert!(CloudPermit::for_request(&req, &work).is_some());
    for other in [Work::Invoke(admit(&req)), Work::Panel(admit(&req))] {
        assert!(CloudPermit::for_request(&req, &other).is_none());
    }
    let mut pinned = req.clone();
    pinned.params["worker"] = json!("home");
    assert!(CloudPermit::for_request(&pinned, &Work::Command(admit(&pinned))).is_none());
    let still = Request::new("render.frame", json!({"path": "out.png"}))
        .with_id(format!("cloud:{id}"));
    assert!(CloudPermit::for_request(&still, &Work::Command(admit(&still))).is_none());
    for invalid in [
        "mcp-1".into(),
        format!("cloud:{id}0"),
        format!("cloud:{}", &id[..31]),
        format!("cloud:{}", id.to_uppercase()),
        format!("cloud:z{}", &id[1..]),
        id,
    ] {
        assert!(CloudPermit::for_request(&req.clone().with_id(invalid), &work).is_none());
    }
}

#[test]
fn format_utc_emits_rfc3339_milliseconds() {
    assert_eq!(format_utc(Duration::ZERO), "1970-01-01T00:00:00.000Z");
    // 2026-12-26T22:15:09.042Z
    assert_eq!(
        format_utc(Duration::new(1_798_323_309, 42_000_000)),
        "2026-12-26T22:15:09.042Z"
    );
}
