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
use crate::server::{ActorMsg, Shared};
use ba_commands::handlers::{self, jobs as cmd_jobs};
use ba_commands::{Admitted, CommandContext, HandlerRegistry, SessionState};
use ba_protocol::{BaConfig, CommandError, ErrorCode, Request, Response};
use ba_spec::SpecRegistry;
use blender_sys::BlenderEngine;
use serde_json::{Value, json};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{Receiver, RecvTimeoutError};
use std::time::{Duration, Instant};

struct Actor {
    engine: BlenderEngine,
    handlers: HandlerRegistry,
    specs: SpecRegistry,
    state: SessionState,
    config: BaConfig,
    /// The live config generation `config` reflects (handlers::config::live_config).
    config_generation: u64,
    queue: Arc<JobQueue>,
    opts: ServerOptions,
}

static LOG_QUIET: AtomicBool = AtomicBool::new(false);

pub(crate) fn log(label: &str) {
    if !LOG_QUIET.load(Ordering::Relaxed) {
        eprintln!("[ba-daemon] {}", label);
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
        if next.cycles_device != self.config.cycles_device
            && self.engine.gpu_enabled()
            && let Err(error) =
                handlers::render::activate_cycles_device(&self.engine, &next.cycles_device)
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

    fn idle_limit(&self) -> Duration {
        match self.opts.idle_shutdown {
            Some(limit) => limit,
            None => Duration::from_secs(self.config.idle_shutdown_secs),
        }
    }

    fn should_idle_shutdown(&self, shared: &Shared) -> bool {
        let limit = self.idle_limit();
        if limit.is_zero() {
            return false;
        }
        if shared.in_flight.load(Ordering::SeqCst) > 0 {
            return false;
        }
        if self.queue.pending() > 0 || self.queue.running() > 0 {
            return false;
        }
        shared.idle_for() >= limit
    }

    /// `admitted` was validated as the request arrived (`server::admit`); nothing here checks it
    /// again.
    fn dispatch(&mut self, req: &Request, admitted: &Admitted) -> Response {
        let started = Instant::now();
        let result = if handlers::config::is_control(admitted.cmd()) {
            // Config commands may consult scene state: evaluate what is pending first.
            if let Err(error) = ba_commands::eval::flush(&self.engine, &mut self.state) {
                let elapsed = started.elapsed().as_secs_f64() * 1000.0;
                return Response::err(req.id.clone(), error.to_body(), elapsed);
            }
            let names = self.handlers.names();
            let gpu = handlers::gpu::settings(&self.config, self.engine.gpu_enabled());
            let mut ctx = CommandContext {
                engine: &self.engine,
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
                &self.engine,
                &mut self.state,
                &mut self.config,
                &self.specs,
            )
        };
        let elapsed = started.elapsed().as_secs_f64() * 1000.0;
        match result {
            Ok(value) => Response::ok(req.id.clone(), value, elapsed),
            Err(error) => Response::err(req.id.clone(), error.to_body(), elapsed),
        }
    }

    fn execute_kind(&mut self, job: &JobRecord) -> Result<Value, CommandError> {
        match &job.kind {
            JobKind::Command(admitted) => self.handlers.run(
                admitted,
                &self.engine,
                &mut self.state,
                &mut self.config,
                &self.specs,
            ),
            JobKind::SelfTest { steps, step_ms } => self.selftest(*steps, *step_ms),
        }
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
                scope.record_progress(step, total, step as f32 / total as f32, "step");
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

/// Run queued jobs back to back until the queue is empty or shutdown is requested.
fn drain_jobs(actor: &mut Actor, shared: &Shared) {
    while !stopping(actor, shared) {
        let Some(job) = actor.queue.take_next() else {
            break;
        };
        actor.refresh_config(shared);
        actor.run_job(job);
        shared.publish_config(&actor.config);
    }
}

fn handle_msg(actor: &mut Actor, shared: &Shared, msg: ActorMsg) {
    match msg {
        ActorMsg::Dispatch {
            req,
            admitted,
            reply,
            gone,
        } => {
            actor.refresh_config(shared);
            // Jobs queued before this request was accepted run first (documented order),
            // even when their Wake is still behind other messages in the channel.
            drain_jobs(actor, shared);
            // A stopping daemon runs nothing more; the client starts a fresh one for it.
            if stopping(actor, shared) {
                let _ = reply.send(refused(&req));
                return;
            }
            *shared.running.lock().unwrap_or_else(|e| e.into_inner()) =
                Some(crate::server::Running {
                    gone: Arc::clone(&gone),
                    command: req.cmd.clone(),
                    since: Instant::now(),
                });
            // A command is work from here to its answer: `idle_seconds` reads 0 meanwhile
            // and the idle window starts when it ends.
            handlers::session::work_started();
            let resp = if gone.load(Ordering::SeqCst) {
                let error = CommandError::new(
                    ErrorCode::JobCancelled,
                    "Cancelled before it ran: the client disconnected",
                );
                Response::err(req.id.clone(), error.to_body(), 0.0)
            } else {
                cmd_jobs::with_request_cancel(gone, || actor.dispatch(&req, &admitted))
            };
            handlers::session::work_finished();
            *shared.running.lock().unwrap_or_else(|e| e.into_inner()) = None;
            shared.publish_config(&actor.config);
            let _ = reply.send(resp);
        }
        ActorMsg::Wake => {}
    }
}

/// The session's config, read once at start (with the --log-level override), and Cycles'
/// compute device resolved from it, so scene.cycles.device decides every Cycles render from the
/// first call. It takes no GPU slot. Runs before the socket is bound: every answer, the control
/// plane's session.ping included, then reports the resolved device.
pub(crate) fn start(
    engine: &BlenderEngine,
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
    LOG_QUIET.store(config.log_level == "error", Ordering::Relaxed);
    for line in handlers::config::status_warnings(&status) {
        log(&line);
    }
    handlers::render::init_cycles_device(engine, &config);
    (config, status)
}

/// Run the actor loop until shutdown, idle timeout or channel close.
pub(crate) fn run(
    engine: BlenderEngine,
    opts: ServerOptions,
    (config, status): (BaConfig, handlers::config::ConfigStatus),
    scratch: ba_supervisor::OwnedDir,
    shared: Arc<Shared>,
    rx: Receiver<ActorMsg>,
) -> Result<(), String> {
    cmd_jobs::set_engine_ready(true);

    let mut actor = Actor {
        engine,
        handlers: HandlerRegistry::new(),
        specs: SpecRegistry::load_all(),
        state: SessionState::in_dir(&opts.session_id, scratch),
        config,
        config_generation: 0,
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

    let reason: &str = loop {
        match rx.recv_timeout(Duration::from_millis(200)) {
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
        if actor.should_idle_shutdown(&shared) {
            break "idle timeout";
        }
    };
    // Whatever comes in from here on is refused unrun, and so is every request still queued.
    shared.stop_requested.store(true, Ordering::SeqCst);
    while let Ok(msg) = rx.try_recv() {
        if let ActorMsg::Dispatch { req, reply, .. } = msg {
            let _ = reply.send(refused(&req));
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
    log(&format!(
        "shutting down ({}) - dropping Blender to release VRAM",
        reason
    ));
    Ok(())
}
