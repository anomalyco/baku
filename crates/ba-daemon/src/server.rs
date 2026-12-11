//! Unix-socket server: multi-client connections, auth, job control fast-path and
//! `job.wait` progress streaming (RS-15).
//!
//! Each connection runs on its own thread; it can only *ask* the main-thread actor
//! to execute Blender work. Control-plane commands (`CommandPlane::Control` in the
//! spec: job control, `session.ping`, `session.shutdown`, `config.get`,
//! `config.get`) are answered here from shared state, so they stay responsive
//! while a long render occupies the actor or jobs are queued. They are liveness and
//! monitoring calls, not work: they leave the idle clock alone (`session::work_finished`
//! runs when a command or job has finished), so polling them cannot keep an unused
//! session alive (see `actor`'s idle shutdown).

use crate::ServerOptions;
use crate::jobs::{JobKind, NewJob};
use ba_commands::handlers::{self, jobs as cmd_jobs};
use ba_commands::{Admitted, HandlerRegistry};
use ba_protocol::transport::{Listener, Stream};
use ba_protocol::{BaConfig, CommandError, ErrorCode, Request, Response, read_frame, write_frame};
use ba_spec::{CommandPlane, SpecRegistry};
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::io;
use std::net::Shutdown;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::mpsc::{self, RecvTimeoutError, Sender};
use std::sync::{Arc, Mutex, OnceLock};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

/// Messages the main-thread actor understands.
pub(crate) enum ActorMsg {
    /// Run an admitted command on the actor thread and answer on `reply`.
    Dispatch {
        req: Request,
        admitted: Admitted,
        reply: Sender<Response>,
        /// Set when the request's client disconnects before the reply.
        gone: Arc<AtomicBool>,
    },
    /// A job was queued (or a worker woke up); re-check the queue.
    Wake,
}

/// State shared between the accept loop, connection threads and the actor.
pub(crate) struct Shared {
    pub queue: Arc<crate::jobs::JobQueue>,
    pub shutdown: AtomicBool,
    pub connections: AtomicUsize,
    /// Requests being handled on connection threads. An open but silent connection
    /// does not hold the session up; one waiting for a reply does.
    pub in_flight: AtomicUsize,
    pub streams: Mutex<BTreeMap<u64, Stream>>,
    pub next_conn: AtomicU64,
    pub session_id: String,
    /// session.shutdown was answered on the control plane; the actor stops at its
    /// next check.
    pub stop_requested: AtomicBool,
    pub started: Instant,
    pub blender_version: String,
    /// Whether this daemon was started with the GPU backend.
    pub gpu: bool,
    /// The actor's config, published for control-plane reads. `None` until the
    /// actor has loaded it; those reads then go through the actor.
    pub config: Mutex<Option<BaConfig>>,
}

impl Shared {
    pub fn new(
        session_id: String,
        queue: Arc<crate::jobs::JobQueue>,
        blender_version: String,
        gpu: bool,
    ) -> Self {
        // The idle window of a daemon that is never used starts at its start.
        handlers::session::mark_work();
        Self {
            queue,
            shutdown: AtomicBool::new(false),
            connections: AtomicUsize::new(0),
            in_flight: AtomicUsize::new(0),
            streams: Mutex::new(BTreeMap::new()),
            next_conn: AtomicU64::new(0),
            session_id,
            stop_requested: AtomicBool::new(false),
            started: Instant::now(),
            blender_version,
            gpu,
            config: Mutex::new(None),
        }
    }

    pub fn publish_config(&self, config: &BaConfig) {
        *self.config.lock().unwrap_or_else(|e| e.into_inner()) = Some(config.clone());
    }

    fn config_snapshot(&self) -> Option<BaConfig> {
        self.config
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }

    pub fn idle_for(&self) -> Duration {
        handlers::session::idle_for()
    }
}

fn ms(started: Instant) -> f64 {
    started.elapsed().as_secs_f64() * 1000.0
}

fn normalized(params: &Value) -> Value {
    if params.is_null() {
        json!({})
    } else {
        params.clone()
    }
}

/// The request's params with unambiguous strings read as their schema types
/// (`ba_spec::coerce_params`), as dispatch does for scene commands.
fn request_params(req: &Request) -> Value {
    let mut params = normalized(&req.params);
    if let Some(spec) = specs().get(&req.cmd) {
        ba_spec::coerce_params(&mut params, &spec.params_schema);
    }
    params
}

/// Add the deprecated-parameter warnings of the request to a successful result.
fn with_deprecations(mut resp: Response, warnings: &[String]) -> Response {
    if let Some(result) = resp.result.as_mut() {
        ba_spec::deprecated::attach_warnings(result, warnings);
    }
    resp
}

/// The build id stamped on every outgoing response (clients report a mismatch, never block).
fn build() -> &'static str {
    env!("BA_BUILD_COMMIT")
}

fn respond(id: Option<String>, result: Result<Value, CommandError>, started: Instant) -> Response {
    match result {
        Ok(value) => Response::ok(id, value, ms(started)).with_build(build()),
        Err(error) => Response::err(id, error.to_body(), ms(started)).with_build(build()),
    }
}

/// Accept connections until shutdown using blocking `accept()` (zero poll latency),
/// then join every connection thread. Shutdown wakes `accept()` via a self-connect.
pub(crate) fn accept_loop(
    listener: Listener,
    shared: Arc<Shared>,
    tx: Sender<ActorMsg>,
    opts: Arc<ServerOptions>,
) {
    let mut handles: Vec<JoinHandle<()>> = Vec::new();
    while !shared.shutdown.load(Ordering::SeqCst) {
        match listener.accept() {
            Ok((stream, _addr)) => {
                if shared.shutdown.load(Ordering::SeqCst) {
                    drop(stream);
                    break;
                }
                handles.retain(|handle| !handle.is_finished());
                let shared = Arc::clone(&shared);
                let tx = tx.clone();
                let opts = Arc::clone(&opts);
                handles.push(thread::spawn(move || {
                    connection_loop(stream, shared, tx, opts)
                }));
            }
            Err(ref e) if e.kind() == io::ErrorKind::Interrupted => continue,
            Err(_) => {
                if shared.shutdown.load(Ordering::SeqCst) {
                    break;
                }
                thread::sleep(Duration::from_millis(5));
            }
        }
    }
    for handle in handles {
        let _ = handle.join();
    }
}

/// Whether the client end of `stream` hung up (a read would return end of file); a pipelined
/// next request (data waiting) is not a hangup.
#[cfg(unix)]
fn peer_closed(stream: &Stream) -> bool {
    use std::os::fd::AsRawFd;
    let mut byte = 0u8;
    let n = unsafe {
        libc::recv(
            stream.as_raw_fd(),
            (&mut byte as *mut u8).cast(),
            1,
            libc::MSG_PEEK | libc::MSG_DONTWAIT,
        )
    };
    n == 0
}

#[cfg(not(unix))]
fn peer_closed(stream: &Stream) -> bool {
    stream.set_nonblocking(true).is_ok() && {
        let mut byte = [0u8; 1];
        let closed = matches!(stream.peek(&mut byte), Ok(0));
        let _ = stream.set_nonblocking(false);
        closed
    }
}

fn connection_loop(
    mut writer: Stream,
    shared: Arc<Shared>,
    tx: Sender<ActorMsg>,
    opts: Arc<ServerOptions>,
) {
    shared.connections.fetch_add(1, Ordering::SeqCst);
    let _ = writer.set_write_timeout(Some(Duration::from_secs(30)));

    let mut reader = match writer.try_clone() {
        Ok(reader) => reader,
        Err(_) => {
            shared.connections.fetch_sub(1, Ordering::SeqCst);
            return;
        }
    };
    let conn_id = shared.next_conn.fetch_add(1, Ordering::SeqCst);
    if let Ok(registry_clone) = writer.try_clone() {
        shared
            .streams
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(conn_id, registry_clone);
    }

    while !shared.shutdown.load(Ordering::SeqCst) {
        let mut req: Request = match read_frame(&mut reader) {
            Ok(Some(req)) => req,
            Ok(None) => break,
            // A frame that is not a valid request envelope (malformed JSON,
            // non-object body, bad length prefix) gets PARSE_ERROR so the
            // caller sees why instead of a silent close. The stream may no
            // longer be frame-aligned, so this connection ends afterwards; the
            // daemon keeps serving other clients.
            Err(error)
                if matches!(
                    error.kind(),
                    io::ErrorKind::InvalidData | io::ErrorKind::UnexpectedEof
                ) =>
            {
                let error =
                    CommandError::new(ErrorCode::ParseError, format!("Invalid request: {error}"));
                let resp = Response::err(None, error.to_body(), 0.0).with_build(build());
                let _ = write_frame(&mut writer, &resp);
                break;
            }
            Err(_) => break,
        };
        // Held until this request has been answered, so the actor cannot idle-shut
        // down under a client that is waiting for a reply.
        let _in_flight = InFlight::new(&shared);
        let started = Instant::now();
        let request_id = req.id.clone();

        if let Some(expected) = opts.token.as_deref()
            && req.token.as_deref() != Some(expected)
        {
            let error = CommandError::new(ErrorCode::AuthError, "Invalid or missing session token")
                .with_hint(
                    "Pass the token the daemon was started with (--token or BLENDER_AGENT_TOKEN).",
                );
            let resp =
                Response::err(request_id.clone(), error.to_body(), ms(started)).with_build(build());
            if write_frame(&mut writer, &resp).is_err() {
                break;
            }
            continue;
        }

        // Old parameter names become canonical before anything reads them; each one used is
        // reported in the warnings.
        let deprecations = match ba_spec::deprecated::canonicalize(&req.cmd, &mut req.params) {
            Ok(warnings) => warnings,
            Err(message) => {
                let error = CommandError::new(
                    ErrorCode::ValidationError,
                    format!("Invalid parameters for '{}': {message}", req.cmd),
                )
                .with_hint(format!(
                    "Run `ba describe {}` to see the parameter names.",
                    req.cmd
                ));
                let resp = Response::err(request_id.clone(), error.to_body(), ms(started))
                    .with_build(build());
                if write_frame(&mut writer, &resp).is_err() {
                    break;
                }
                continue;
            }
        };

        if req.cmd == "job.wait" {
            if handle_job_wait(&mut writer, &req, &deprecations, started).is_err() {
                break;
            }
            continue;
        }

        if req.cmd.starts_with("job.") {
            let resp = with_deprecations(job_control(&req, started), &deprecations);
            if write_frame(&mut writer, &resp).is_err() {
                break;
            }
            continue;
        }

        let (job_options, cleaned_params) = cmd_jobs::extract_job_options(&req.params);
        if !job_options.background
            && let Some(resp) = control_plane(&shared, &tx, &req, started)
        {
            let resp = with_deprecations(resp, &deprecations);
            if write_frame(&mut writer, &resp).is_err() {
                break;
            }
            continue;
        }
        if job_options.background {
            let resp = submit_job(&shared, &tx, &req, &job_options, cleaned_params, started);
            let resp = with_deprecations(resp, &deprecations);
            if write_frame(&mut writer, &resp).is_err() {
                break;
            }
            continue;
        }

        let admitted = match admit(&req) {
            Ok(admitted) => admitted,
            Err(error) => {
                let resp = Response::err(request_id, error.to_body(), ms(started));
                let resp = with_deprecations(resp, &deprecations).with_build(build());
                if write_frame(&mut writer, &resp).is_err() {
                    break;
                }
                continue;
            }
        };
        let (reply_tx, reply_rx) = mpsc::channel();
        let gone = Arc::new(AtomicBool::new(false));
        if tx
            .send(ActorMsg::Dispatch {
                req,
                admitted,
                reply: reply_tx,
                gone: Arc::clone(&gone),
            })
            .is_err()
        {
            let error = CommandError::new(ErrorCode::InternalError, "daemon actor is not running");
            let resp = Response::err(request_id, error.to_body(), ms(started)).with_build(build());
            let _ = write_frame(&mut writer, &resp);
            break;
        }
        // Watch the socket while the actor works: a client that hangs up cancels a GPU wait.
        let reply = loop {
            match reply_rx.recv_timeout(Duration::from_millis(100)) {
                Err(RecvTimeoutError::Timeout) => {
                    if !gone.load(Ordering::SeqCst) && peer_closed(&reader) {
                        gone.store(true, Ordering::SeqCst);
                    }
                }
                other => break other.map_err(|_| ()),
            }
        };
        match reply {
            Ok(resp) => {
                let resp = with_deprecations(resp, &deprecations).with_build(build());
                if write_frame(&mut writer, &resp).is_err() {
                    break;
                }
            }
            Err(_) => {
                let error = CommandError::new(
                    ErrorCode::InternalError,
                    "daemon actor stopped before replying",
                )
                .with_hint(
                    "The session may have shut down; start it again with 'ba daemon start'.",
                );
                let resp =
                    Response::err(request_id, error.to_body(), ms(started)).with_build(build());
                let _ = write_frame(&mut writer, &resp);
                break;
            }
        }
    }

    shared
        .streams
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .remove(&conn_id);
    shared.connections.fetch_sub(1, Ordering::SeqCst);
}

/// One request being handled on a connection thread (see [`Shared::in_flight`]).
struct InFlight<'a>(&'a Shared);

impl<'a> InFlight<'a> {
    fn new(shared: &'a Shared) -> Self {
        shared.in_flight.fetch_add(1, Ordering::SeqCst);
        Self(shared)
    }
}

impl Drop for InFlight<'_> {
    fn drop(&mut self) {
        self.0.in_flight.fetch_sub(1, Ordering::SeqCst);
    }
}

fn specs() -> &'static SpecRegistry {
    static SPECS: OnceLock<SpecRegistry> = OnceLock::new();
    SPECS.get_or_init(SpecRegistry::load_all)
}

/// The command validation of every request that goes to the actor, done as it arrives: a request
/// that can't run is answered at once, not after the jobs and commands queued before it.
fn admit(req: &Request) -> Result<Admitted, CommandError> {
    static HANDLERS: OnceLock<HandlerRegistry> = OnceLock::new();
    HANDLERS
        .get_or_init(HandlerRegistry::new)
        .admit(&req.cmd, &req.params, specs())
}

/// Validate control-plane params against the command's spec. These commands never
/// reach `HandlerRegistry::dispatch`, so they are checked here the same way.
fn validate_job_params(cmd: &str, params: &Value) -> Result<(), CommandError> {
    let Some(spec) = specs().get(cmd) else {
        return Ok(());
    };
    ba_spec::check(cmd, params, &spec.params_schema).map_err(|invalid| {
        CommandError::new(ErrorCode::ValidationError, invalid.message)
            .with_hint(invalid.hint)
            .with_details(invalid.details)
    })
}

fn job_control(req: &Request, started: Instant) -> Response {
    let params = request_params(req);
    if let Err(error) = validate_job_params(&req.cmd, &params) {
        return Response::err(req.id.clone(), error.to_body(), ms(started)).with_build(build());
    }
    let result = match req.cmd.as_str() {
        "job.list" => cmd_jobs::list_jobs(&params),
        "job.status" => cmd_jobs::status_job(&params),
        "job.cancel" => cmd_jobs::cancel_job(&params),
        "job.wait" => cmd_jobs::wait_job(&params, cmd_jobs::DEFAULT_WAIT_MS),
        other => Err(CommandError::new(
            ErrorCode::UnknownCommand,
            format!("Unknown job command '{}'", other),
        )
        .with_hint("Available job commands: job.list, job.status, job.wait, job.cancel.")),
    };
    respond(req.id.clone(), result, started)
}

/// Answer a control-plane command without the actor, or `None` when it has to run
/// on the actor (scene plane, `session.ping` with `init_gpu`, config not loaded yet).
fn control_plane(
    shared: &Shared,
    tx: &Sender<ActorMsg>,
    req: &Request,
    started: Instant,
) -> Option<Response> {
    if specs().get(&req.cmd)?.plane != CommandPlane::Control {
        return None;
    }
    let params = request_params(req);
    let wants_gpu = params.get("init_gpu").and_then(Value::as_bool) == Some(true);
    if req.cmd == "session.ping" && wants_gpu {
        return None;
    }
    let config = match req.cmd.as_str() {
        "config.get" => Some(shared.config_snapshot()?),
        _ => None,
    };
    if let Err(error) = validate_job_params(&req.cmd, &params) {
        return Some(
            Response::err(req.id.clone(), error.to_body(), ms(started)).with_build(build()),
        );
    }
    let result = match (req.cmd.as_str(), config) {
        ("session.ping", _) => Ok(json!({
            "pong": true,
            "session_id": shared.session_id,
            "blender_version": shared.blender_version,
            "uptime_s": (shared.started.elapsed().as_secs_f64() * 1000.0).round() / 1000.0,
            "idle_seconds": handlers::session::idle_seconds(),
            "gpu": handlers::gpu::state(shared.gpu, false),
            "gpu_queue": handlers::gpu::waiting(),
        })),
        ("session.shutdown", _) => {
            // Queued jobs are cancelled when the actor exits; the running one is
            // asked to stop so the daemon does not wait for a long render.
            shared.stop_requested.store(true, Ordering::SeqCst);
            shared.queue.cancel_running();
            handlers::gpu::interrupt_waits();
            let _ = tx.send(ActorMsg::Wake);
            Ok(json!({"bye": true, "session_id": shared.session_id, "pid": std::process::id()}))
        }
        ("config.get", Some(config)) => Ok(handlers::config::get_result(&config)),
        _ => return None,
    };
    Some(respond(req.id.clone(), result, started))
}

/// Submit a background job from any command's params.
fn submit_job(
    shared: &Shared,
    tx: &Sender<ActorMsg>,
    req: &Request,
    options: &cmd_jobs::JobOptions,
    params: Value,
    started: Instant,
) -> Response {
    let cmd = req.cmd.clone();
    let checked = match cmd.as_str() {
        // The selftest job has no handler: its spec is all there is to check.
        "daemon.selftest" => validate_job_params(&cmd, &request_params(req)).map(|()| None),
        _ => admit(req).map(Some),
    };
    let admitted = match checked {
        Ok(admitted) => admitted,
        Err(error) => {
            return Response::err(req.id.clone(), error.to_body(), ms(started)).with_build(build());
        }
    };
    let kind = match admitted {
        Some(admitted) => JobKind::Command(admitted),
        None => {
            let steps = params
                .get("steps")
                .and_then(|v| v.as_i64())
                .unwrap_or(20)
                .clamp(1, 5000) as i32;
            let step_ms = params
                .get("step_ms")
                .and_then(|v| v.as_u64())
                .unwrap_or(25)
                .min(2000);
            JobKind::SelfTest { steps, step_ms }
        }
    };
    let total_frames = match &kind {
        JobKind::SelfTest { steps, .. } => *steps,
        JobKind::Command(_) => 0,
    };
    let record = shared.queue.submit(NewJob {
        cmd: cmd.clone(),
        name: options.name.clone(),
        params,
        kind,
        session_id: shared.session_id.clone(),
        total_frames,
        gpu_admitted: req.gpu_admitted,
    });
    let wake_failed = tx.send(ActorMsg::Wake).is_err();
    if wake_failed {
        return Response::err(
            req.id.clone(),
            CommandError::new(
                ErrorCode::InternalError,
                "daemon actor is not running; job was queued but cannot start",
            )
            .with_details(json!({"job_id": record.id}))
            .to_body(),
            ms(started),
        )
        .with_build(build());
    }
    Response::ok(
        req.id.clone(),
        json!({
            "accepted": true,
            "background": true,
            "job_id": record.id,
            "cmd": record.cmd,
            "state": record.state.as_str(),
            "session": shared.session_id,
            "hint": format!("Call job.wait {{\"job_id\": \"{}\"}} when you need the result (stream_progress: true adds per-frame ProgressEvent frames); job.status only for a one-off peek. Jobs run on this session's actor: its later scene commands wait until the job is done (job.*, session.ping and config.get still answer), so do other scene work in another session meanwhile; job calls for this job go to this session.", record.id),
            // CLI-only form (ba-mcp drops it and names its own session switch).
            "cli": format!("ba --session <other> <command> works in another session meanwhile; ba --session {} job.wait --job_id {} waits for this job.", shared.session_id, record.id),
        }),
        ms(started),
    )
    .with_build(build())
}

/// `job.wait`: optionally stream ProgressEvent frames, then the final response.
fn handle_job_wait(
    stream: &mut Stream,
    req: &Request,
    deprecations: &[String],
    started: Instant,
) -> io::Result<()> {
    let params = request_params(req);
    if let Err(error) = validate_job_params(&req.cmd, &params) {
        return write_frame(
            stream,
            &Response::err(req.id.clone(), error.to_body(), ms(started)).with_build(build()),
        );
    }
    let job_id = match cmd_jobs::job_id_param(&params) {
        Ok(job_id) => job_id,
        Err(error) => {
            return write_frame(
                stream,
                &Response::err(req.id.clone(), error.to_body(), ms(started)).with_build(build()),
            );
        }
    };
    let timeout = cmd_jobs::wait_timeout_from_params(&params, cmd_jobs::DEFAULT_WAIT_MS);
    let stream_progress = params
        .get("stream_progress")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    let Some(backend) = cmd_jobs::backend() else {
        let error = CommandError::new(ErrorCode::NotFound, "No job backend is running")
            .with_hint("Jobs only exist inside ba-daemon.");
        return write_frame(
            stream,
            &Response::err(req.id.clone(), error.to_body(), ms(started)).with_build(build()),
        );
    };
    if let Err(error) = backend.status(&job_id) {
        return write_frame(
            stream,
            &Response::err(req.id.clone(), error.to_body(), ms(started)).with_build(build()),
        );
    }
    if !stream_progress {
        let result = backend.wait(&job_id, timeout);
        let resp = with_deprecations(respond(req.id.clone(), result, started), deprecations);
        return write_frame(stream, &resp);
    }

    let Some((backlog, rx)) = backend.subscribe(&job_id) else {
        let result = backend.wait(&job_id, timeout);
        let resp = with_deprecations(respond(req.id.clone(), result, started), deprecations);
        return write_frame(stream, &resp);
    };
    for event in backlog {
        write_frame(stream, &event)?;
    }
    let deadline = Instant::now()
        .checked_add(timeout)
        .unwrap_or_else(|| Instant::now() + Duration::from_secs(3600));
    let mut timed_out = false;
    loop {
        let state = backend.status(&job_id).ok().and_then(|view| {
            view.get("state")
                .and_then(|s| s.as_str())
                .map(str::to_string)
        });
        if state
            .as_deref()
            .map(cmd_jobs::is_terminal_state)
            .unwrap_or(true)
        {
            break;
        }
        let now = Instant::now();
        if now >= deadline {
            timed_out = true;
            break;
        }
        match rx.recv_timeout(
            deadline
                .saturating_duration_since(now)
                .min(Duration::from_millis(100)),
        ) {
            Ok(event) => {
                write_frame(stream, &event)?;
            }
            Err(RecvTimeoutError::Timeout) => {}
            Err(RecvTimeoutError::Disconnected) => break,
        }
    }
    while let Ok(event) = rx.try_recv() {
        write_frame(stream, &event)?;
    }
    let mut view = backend
        .status(&job_id)
        .unwrap_or_else(|_| json!({"job_id": job_id.clone()}));
    if let Some(object) = view.as_object_mut() {
        object.insert("timed_out".to_string(), json!(timed_out));
        if timed_out {
            object.insert(
                "hint".to_string(),
                json!(
                    "Job still running; call job.wait again (job.status only for a one-off peek)."
                ),
            );
        }
    }
    let resp = Response::ok(req.id.clone(), view, ms(started)).with_build(build());
    write_frame(stream, &with_deprecations(resp, deprecations))
}

/// Force every client stream closed so reader threads unblock during shutdown.
pub(crate) fn shutdown_streams(shared: &Shared) {
    let streams = shared.streams.lock().unwrap_or_else(|e| e.into_inner());
    for stream in streams.values() {
        let _ = stream.shutdown(Shutdown::Both);
    }
}
