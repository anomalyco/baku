//! Local, disposable GPU lanes. Affinity is the author's private socket;
//! the machine-wide Permit bounds the number of warm replicas and retires
//! the LRU one when another document needs a lane. No public worker server.
#[cfg(feature = "farm")]
use crate::actor_support::CloudPermit;
use ba_commands::{
    HandlerRegistry, NativeEngine, SessionState,
    handlers::{config, gpu, jobs, render},
    render_executor::{
        Operation, Outcome, ROUTING, RenderExecutor, Scene, Task, routing, staged_digest,
    },
};
use ba_protocol::{
    BaConfig, CommandError, ErrorBody, ErrorCode, ProgressEvent, read_frame, write_frame,
};
use ba_spec::SpecRegistry;
use ba_supervisor::residency::memory;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::{
    collections::BTreeMap,
    process::{Child, Command, Stdio},
    sync::{Arc, atomic::Ordering},
    time::{Duration, Instant},
};

use ba_protocol::transport::Stream;
mod output;
mod parent;
mod stall;
#[cfg(any(target_os = "linux", target_os = "macos"))]
mod stream;
#[cfg(feature = "test-hooks")]
pub use stall::Watch as RenderWatch;
mod worker_log;
use output::Output;
use stall::{Clock, Watch};
static STOP_REQUESTED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Record whether `session.shutdown` has asked this daemon to stop, so
/// cancelled GPU renders distinguish shutdown from an explicit job cancel.
pub(crate) fn set_stop_requested(stopped: bool) {
    STOP_REQUESTED.store(stopped, Ordering::SeqCst);
}

fn cancelled_error_for(stop_requested: bool) -> CommandError {
    let message = if stop_requested {
        "GPU render cancelled (session.shutdown)"
    } else {
        "GPU render cancelled"
    };
    CommandError::new(ErrorCode::JobCancelled, message)
}

fn cancelled_error() -> CommandError {
    cancelled_error_for(STOP_REQUESTED.load(Ordering::SeqCst))
}

const CANCEL_POLL_MS: i32 = 20;
const IDLE_POLL_MS: i32 = 100;
const REAP_GRACE: Duration = Duration::from_secs(4);
const REAP_POLL: Duration = Duration::from_millis(5);

#[derive(Clone, Serialize, Deserialize)]
struct Owner {
    session: String,
    lock: std::path::PathBuf,
    idle: Option<Duration>,
}

#[cfg(unix)]
use std::io;
#[cfg(windows)]
mod windows;
#[cfg(unix)]
use std::os::fd::{AsFd, AsRawFd, OwnedFd};
#[cfg(target_os = "linux")]
use std::os::unix::process::CommandExt;
#[cfg(windows)]
use windows::readable;

#[derive(Serialize, Deserialize)]
#[cfg_attr(not(feature = "farm"), serde(transparent))]
struct ExecuteContext {
    overrides: BTreeMap<String, Value>,
    // Per execution, never installed as a persistent session override.
    #[cfg(feature = "farm")]
    #[serde(default, skip_serializing_if = "Option::is_none")]
    permit: Option<CloudPermit>,
}

#[cfg(feature = "farm")]
fn cloud_task(task: &Task) -> bool {
    task.config.farm
        && (matches!(task.op, Operation::Sequence)
            || (matches!(task.op, Operation::Frame) && task.params["farm"] == true))
        && task.farm_job.is_none()
        && task.params["worker"].is_null()
}

#[derive(Serialize, Deserialize)]
enum Request {
    Start(Owner, String, u64),
    Reserve,
    Device(String),
    Execute(Box<Task>, ExecuteContext),
    #[cfg(any(target_os = "linux", target_os = "macos"))]
    External(Box<Task>, ExecuteContext, Box<stream::Transfer>),
    Idle,
}

impl Request {
    fn execute(task: Task) -> Self {
        let context = ExecuteContext {
            overrides: config::session_overrides(),
            // NeedBase retries the same execution before any pixels were
            // requested. The replica takes the permit only at broker start.
            #[cfg(feature = "farm")]
            permit: CloudPermit::current().filter(|_| cloud_task(&task)),
        };
        Self::Execute(Box::new(task), context)
    }
}

#[derive(Serialize, Deserialize)]
enum Message {
    Heartbeat,
    Ready(Value),
    Status(Value),
    Progress(ProgressEvent, Option<Value>),
    /// Authoritative cache misses, replaced before a retry. Private wire;
    /// this can be sparse even when the public request has unit stride.
    FramePlan(Vec<i32>),
    NeedBase,
    Done(Value, Value),
    Rejected(ErrorBody, Value),
    Failed(ErrorBody),
}
fn failure(e: impl std::fmt::Display) -> CommandError {
    CommandError::new(ErrorCode::BlenderError, format!("GPU render worker: {e}"))
        .with_hint("The authoring scene is intact. Retry the render to start a fresh worker.")
}
fn remote(e: ErrorBody) -> CommandError {
    CommandError {
        code: e.code,
        message: e.message,
        details: e.details,
        fix_hint: e.fix_hint,
    }
}
#[cfg(unix)]
fn readable(s: &Stream, ms: i32) -> io::Result<bool> {
    let mut fd = libc::pollfd {
        fd: s.as_raw_fd(),
        events: libc::POLLIN,
        revents: 0,
    };
    // SAFETY: the stream outlives poll and the array has one element.
    let n = unsafe { libc::poll(&mut fd, 1, ms) };
    if n < 0 && io::Error::last_os_error().kind() != io::ErrorKind::Interrupted {
        return Err(io::Error::last_os_error());
    }
    Ok(n > 0)
}

struct Lane {
    child: Child,
    socket: Stream,
    #[cfg(windows)]
    _job: windows::Job,
    timeout: Duration,
    clock: Clock,
    /// Where this renderer's stderr goes ([`worker_log`]).
    log: Option<worker_log::Destination>,
}
impl Lane {
    fn start(logs: &Logs, runtime: &std::path::Path) -> Result<Self, CommandError> {
        let mut cmd = Command::new(std::env::current_exe().map_err(failure)?);
        cmd.env("BAKU_CONFIG", config::config_path())
            .env("BAKU_RUNTIME_DIR", runtime);
        cmd.arg("--render-worker")
            .env_remove("BAKU_TOKEN")
            .env_remove("BAKU_REQUIRE_CHECKPOINT")
            .stdout(Stdio::null());
        Self::spawn(cmd, Some(logs))
    }
    /// Spawn a renderer; with `logs` its stderr goes to a log of its own.
    fn spawn(mut cmd: Command, logs: Option<&Logs>) -> Result<Self, CommandError> {
        if logs.is_some() {
            cmd.stderr(Stdio::piped());
        }
        #[cfg(target_os = "linux")]
        {
            let parent = std::process::id();
            // SAFETY: the post-fork closure only makes async-signal-safe system calls.
            unsafe {
                cmd.pre_exec(move || {
                    if libc::prctl(libc::PR_SET_PDEATHSIG, libc::SIGKILL) != 0 {
                        return Err(io::Error::last_os_error());
                    }
                    if libc::getppid() as u32 != parent {
                        return Err(io::ErrorKind::Interrupted.into());
                    }
                    Ok(())
                });
            }
        }
        #[cfg(unix)]
        let (mut child, socket) = {
            let (socket, peer) = ba_protocol::transport::pair().map_err(failure)?;
            let child = cmd
                .stdin(Stdio::from(OwnedFd::from(peer)))
                .spawn()
                .map_err(failure)?;
            (child, socket)
        };
        #[cfg(windows)]
        let (mut child, socket, job) = windows::spawn(&mut cmd).map_err(failure)?;
        let log = logs.and_then(|logs| {
            let pipe = child.stderr.take()?;
            Some(worker_log::capture(
                pipe,
                &logs.dir,
                &logs.session,
                child.id(),
            ))
        });
        Ok(Self {
            child,
            socket,
            #[cfg(windows)]
            _job: job,
            timeout: ba_protocol::silence_limit(),
            clock: Clock::wall(),
            log,
        })
    }
    /// The next answer. Heartbeats prove the process lives; with `watch` (a render) written
    /// frames must also keep coming, or the render is stalled and the renderer is stopped.
    fn receive(&mut self, mut watch: Option<&mut Watch>) -> Result<Message, CommandError> {
        let mut admission = gpu::RendererWait::default();
        let mut activity = Instant::now();
        loop {
            if jobs::is_cancelled() {
                self.terminate();
                return Err(cancelled_error());
            }
            if let Some(watch) = watch.as_deref()
                && watch.expired(self.clock.now())
            {
                let error = watch.stalled(self.clock.now(), self.child.id(), self.log.as_ref());
                crate::actor_support::log(&error.message);
                self.terminate();
                return Err(error);
            }
            if !readable(&self.socket, CANCEL_POLL_MS).map_err(failure)? {
                if activity.elapsed() < self.timeout {
                    continue;
                }
                self.terminate();
                let mut error =
                    CommandError::new(ErrorCode::Timeout, "GPU renderer stopped responding");
                if let Some(frame) = watch.as_deref().and_then(Watch::frame) {
                    error.message.push_str(&format!(" on frame {frame}"));
                    error = error.with_details(json!({"frame":frame}));
                }
                return Err(error);
            }
            let msg = read_frame(&mut self.socket)
                .map_err(failure)?
                .ok_or_else(|| failure("process exited before replying"))?;
            activity = Instant::now();
            match msg {
                Message::Heartbeat => self.clock.beat(),
                Message::Status(status) => gpu::renderer_state(status, Some(self.child.id())),
                Message::FramePlan(frames) => {
                    if let Some(watch) = watch.as_deref_mut() {
                        watch.plan(frames);
                    }
                }
                Message::Progress(e, queue) => {
                    if let Some(watch) = watch.as_deref_mut() {
                        watch.progress(
                            self.clock.now(),
                            &e,
                            queue.is_some() || e.stage == gpu::KERNEL_COMPILE,
                        );
                    }
                    admission.progress(&e.stage, queue);
                    if let Some(scope) = jobs::current_scope() {
                        if e.stage == "render" || e.stage == render::CACHE_HIT_STAGE {
                            scope.record_frame_stage(
                                e.frame,
                                e.frames_done,
                                e.total_frames,
                                e.progress,
                                &e.stage,
                            )
                        } else {
                            scope.record_progress(
                                e.frames_done,
                                e.total_frames,
                                e.progress,
                                &e.stage,
                            )
                        }
                    }
                }
                other => return Ok(other),
            }
        }
    }
    fn terminate(&mut self) {
        if let Err(e) = self.child.kill()
            && !matches!(self.child.try_wait(), Ok(Some(_)))
        {
            crate::actor_support::log(&format!("terminate renderer: {e}"));
        }
        if let Err(e) = self.child.wait() {
            crate::actor_support::log(&format!("reap renderer: {e}"))
        }
    }
    fn call(
        &mut self,
        req: Request,
        mut watch: Option<&mut Watch>,
    ) -> Result<Message, CommandError> {
        if let Some(watch) = watch.as_deref_mut() {
            watch.begin(self.clock.now());
        }
        #[cfg(any(target_os = "linux", target_os = "macos"))]
        if let Request::External(_, _, transfer) = &req {
            let result = (|| {
                write_frame(&mut self.socket, &req).map_err(failure)?;
                transfer.send(&self.socket).map_err(failure)?;
                self.receive(watch)
            })();
            if result.is_err() {
                self.terminate();
            }
            return result;
        }
        write_frame(&mut self.socket, &req).map_err(failure)?;
        self.receive(watch)
    }
}
fn shutdown(s: &Stream, how: std::net::Shutdown) {
    if let Err(e) = s.shutdown(how)
        && e.kind() != std::io::ErrorKind::NotConnected
    {
        crate::actor_support::log(&format!("renderer shutdown: {e}"))
    }
}
impl Drop for Lane {
    fn drop(&mut self) {
        shutdown(&self.socket, std::net::Shutdown::Both);
        let deadline = Instant::now() + REAP_GRACE;
        loop {
            match self.child.try_wait() {
                Ok(Some(_)) => return,
                Ok(None) if Instant::now() < deadline => std::thread::sleep(REAP_POLL),
                Err(e) => {
                    crate::actor_support::log(&format!("renderer exit check: {e}"));
                    break;
                }
                _ => break,
            }
        }
        self.terminate()
    }
}

/// Where renderers' stderr logs go: the session's log directory.
struct Logs {
    dir: std::path::PathBuf,
    session: String,
}

/// Residency permit and cached `ba-cycles-worker` probe for direct local
/// `CYCLES` renders driven straight from the author's `NativeEngine` without
/// spawning a redundant `ba-daemon --render-worker` `NativeEngine` replica.
struct DirectCycles {
    permit: ba_supervisor::Permit,
    worker: std::path::PathBuf,
    probe: WorkerProbe,
    info: Value,
    requested_device: String,
    active_device: String,
    max_gpu_sessions: usize,
    idle_shutdown_secs: u64,
    last_work: Instant,
    advertised: bool,
    working: bool,
}

impl DirectCycles {
    fn status(&self) -> Value {
        let mut map = serde_json::Map::new();
        map.insert("enabled".into(), json!(true));
        map.insert("cycles_device".into(), json!(self.active_device));
        let kernels = render::cycles_kernels_state();
        if kernels != "none" {
            map.insert("cycles_kernels".into(), json!(kernels));
        }
        if let Value::Object(info) = &self.info {
            for (k, v) in info {
                map.insert(k.clone(), v.clone());
            }
        }
        Value::Object(map)
    }

    fn prepare(
        slot: &mut Option<Self>,
        cycles: &mut String,
        engine: &mut NativeEngine,
        config: &BaConfig,
    ) -> Result<String, CommandError> {
        *cycles = config.cycles_device.clone();
        if let Some(d) = slot.as_ref()
            && d.advertised
            && d.permit.requested()
        {
            engine.stop_renderer();
            *slot = None;
        }
        let result: Result<(), CommandError> = (|| {
            if slot.is_none() {
                // No second NativeEngine replica is allocated for direct Cycles,
                // so pass 0 for duplicate author RSS.
                let permit = ba_supervisor::Permit::acquire_renderer(
                    config.max_gpu_sessions,
                    &ba_supervisor::gpu_slot_prefix(config),
                    0,
                )
                .map_err(admission_error)?;
                let runtime = crate::cycles_runtime().map_err(gpu_unavailable)?;
                let worker = runtime.worker;
                let probe = probe_worker_for_device(&worker, &config.cycles_device)?;
                let active_device = if config.cycles_device.trim().eq_ignore_ascii_case("CPU") {
                    "CPU".to_owned()
                } else {
                    probe.device.clone()
                };
                render::activate_cycles_device(engine, &active_device).map_err(|err| {
                    gpu_unavailable(format!(
                        "Cycles device '{active_device}' was rejected: {err}"
                    ))
                })?;
                let info = build_gpu_info(engine, &probe)?;
                gpu::remember_info(&info);
                *slot = Some(Self {
                    permit,
                    worker,
                    probe,
                    info,
                    requested_device: config.cycles_device.clone(),
                    active_device,
                    max_gpu_sessions: config.max_gpu_sessions,
                    idle_shutdown_secs: config.idle_shutdown_secs,
                    last_work: Instant::now(),
                    advertised: false,
                    working: true,
                });
                return Ok(());
            }
            let d = slot.as_mut().unwrap();
            if d.advertised {
                d.permit.idle(false);
                d.advertised = false;
            }
            if d.requested_device != config.cycles_device {
                let target = if config.cycles_device.trim().eq_ignore_ascii_case("CPU") {
                    "CPU".to_owned()
                } else {
                    let probe = probe_worker_for_device(&d.worker, &config.cycles_device)?;
                    let dev = probe.device.clone();
                    d.probe = probe;
                    dev
                };
                render::activate_cycles_device(engine, &target).map_err(|err| {
                    gpu_unavailable(format!(
                        "Cycles device '{}' was rejected: {err}",
                        config.cycles_device
                    ))
                })?;
                d.info = build_gpu_info(engine, &d.probe)?;
                d.requested_device = config.cycles_device.clone();
                d.active_device = target;
            } else {
                render::activate_cycles_device(engine, &d.active_device).map_err(|err| {
                    gpu_unavailable(format!(
                        "Cycles device '{}' was rejected: {err}",
                        d.active_device
                    ))
                })?;
            }
            d.max_gpu_sessions = config.max_gpu_sessions;
            d.idle_shutdown_secs = config.idle_shutdown_secs;
            d.working = true;
            Ok(())
        })();
        if let Err(err) = result {
            if err.code == ErrorCode::InvalidState {
                gpu::renderer_state(
                    json!({"enabled":false,"backend":"NONE","cycles_device":"CPU","reason":err.message}),
                    None,
                );
            }
            return Err(err);
        }
        let d = slot.as_ref().unwrap();
        gpu::renderer_state(d.status(), engine.renderer_pid());
        Ok(d.active_device.clone())
    }

    fn finish(
        slot: &mut Option<Self>,
        identity: &mut Option<Value>,
        cycles: &str,
        engine: &mut NativeEngine,
        metal_watchdog: bool,
    ) {
        if metal_watchdog {
            engine.stop_renderer();
            *slot = None;
            gpu::renderer_state(
                json!({"enabled":true,"backend":"lazy","cycles_device":cycles}),
                None,
            );
            return;
        }
        if let Some(d) = slot.as_mut() {
            d.working = false;
            d.last_work = Instant::now();
            *identity = Some(identity_of(engine));
            gpu::renderer_state(d.status(), engine.renderer_pid());
        }
        crate::actor_support::trim_heap();
    }

    fn configure(&mut self, device: &str) -> Result<(), CommandError> {
        let target = if device.trim().eq_ignore_ascii_case("CPU") {
            "CPU".to_owned()
        } else {
            let probe = probe_worker_for_device(&self.worker, device)?;
            let dev = probe.device.clone();
            if let Some(map) = self.info.as_object_mut() {
                map.insert("backend".into(), json!(probe.device));
                map.insert("device".into(), json!(probe.device));
                map.insert("version".into(), json!(probe.version));
                if let Some(renderer) = &probe.renderer {
                    map.insert("renderer".into(), json!(renderer));
                }
                if let Some(vendor) = &probe.vendor {
                    map.insert("vendor".into(), json!(vendor));
                }
            }
            self.probe = probe;
            dev
        };
        self.requested_device = device.to_owned();
        self.active_device = target;
        let pid = gpu::state(true, true)["worker_pid"]
            .as_u64()
            .and_then(|p| u32::try_from(p).ok());
        gpu::renderer_state(self.status(), pid);
        Ok(())
    }

    fn tick(
        slot: &mut Option<Self>,
        needs_stop: &mut bool,
        owner_idle: Option<Duration>,
        cycles: &str,
        engine: &mut NativeEngine,
    ) {
        if std::mem::take(needs_stop) {
            engine.stop_renderer();
        }
        let Some(d) = slot.as_mut() else {
            return;
        };
        if d.working {
            return;
        }
        let elapsed = d.last_work.elapsed();
        if !d.advertised
            && (elapsed >= Duration::from_millis(IDLE_POLL_MS as u64) || d.permit.contended())
        {
            d.permit.idle(true);
            d.advertised = true;
        }
        let idle = owner_idle.unwrap_or_else(|| Duration::from_secs(d.idle_shutdown_secs));
        let max_sessions = d.max_gpu_sessions;
        if d.permit.requested()
            || (!idle.is_zero() && elapsed >= idle)
            || memory::retire(|| {
                if !d.advertised {
                    d.permit.idle(true);
                    d.advertised = true;
                }
                d.permit.oldest_idle(max_sessions)
            })
        {
            engine.stop_renderer();
            *slot = None;
            gpu::renderer_state(
                json!({"enabled":true,"backend":"lazy","cycles_device":cycles}),
                None,
            );
        }
    }
}

pub struct Local {
    runtime: std::path::PathBuf,
    owner: Owner,
    lane: Option<Lane>,
    direct: Option<DirectCycles>,
    direct_needs_stop: bool,
    cycles: String,
    working: bool,
    /// The identity the last renderer that ran a task reported; kept when its lane retires.
    identity: Option<Value>,
    logs: Logs,
    #[cfg(any(target_os = "linux", target_os = "macos"))]
    pending: Option<stream::Transfer>,
}

impl Local {
    pub fn new(opts: &crate::ServerOptions) -> Self {
        set_stop_requested(false);
        Self {
            runtime: opts.runtime_root.clone(),
            owner: Owner {
                session: opts.session_id.clone(),
                lock: ba_supervisor::life_lock_path(&opts.runtime_root, &opts.session_id),
                idle: opts.idle_shutdown,
            },
            lane: None,
            direct: None,
            direct_needs_stop: false,
            cycles: String::new(),
            working: false,
            identity: None,
            #[cfg(any(target_os = "linux", target_os = "macos"))]
            pending: None,
            logs: Logs {
                dir: ba_supervisor::logs_dir(&opts.runtime_root),
                session: opts.session_id.clone(),
            },
        }
    }
    fn retire(&mut self) {
        self.lane = None;
        self.working = false;
        gpu::renderer_state(
            json!({"enabled":true,"backend":"lazy","cycles_device":self.cycles}),
            None,
        );
    }
    fn broken(&mut self, why: &str) -> CommandError {
        self.retire();
        failure(why)
    }
    fn send(
        &mut self,
        request: Request,
        watch: Option<&mut Watch>,
    ) -> Result<Message, CommandError> {
        let Some(lane) = self.lane.as_mut() else {
            return Err(failure("lane not reserved"));
        };
        match lane.call(request, watch) {
            // An answered error is not a broken connection, unless macOS Metal
            // reset the GPU command buffer (ImpactingInteractivity / InnocentVictim)
            // and left this worker's Cycles Metal device wedged.
            Ok(Message::Failed(e)) => {
                if render::metal_watchdog::is_metal_watchdog_body(&e) {
                    if let Some(lane) = self.lane.as_mut() {
                        lane.terminate();
                    }
                    self.retire();
                }
                Err(remote(e))
            }
            Ok(msg) => Ok(msg),
            Err(e) => {
                self.retire();
                Err(e)
            }
        }
    }
    fn status(&self, state: Value) {
        gpu::renderer_state(state, self.lane.as_ref().map(|l| l.child.id()))
    }
}

impl RenderExecutor for Local {
    fn reset(&mut self) {
        if self.direct.take().is_some() {
            self.direct_needs_stop = true;
            gpu::renderer_state(
                json!({"enabled":true,"backend":"lazy","cycles_device":self.cycles}),
                None,
            );
        }
        if self.lane.is_some() {
            self.retire();
        }
    }

    fn supports_direct_cycles(&self) -> bool {
        true
    }

    fn prepare_direct_cycles(
        &mut self,
        engine: &mut NativeEngine,
        config: &BaConfig,
    ) -> Result<String, CommandError> {
        if self.lane.is_some() {
            self.retire();
        }
        if std::mem::take(&mut self.direct_needs_stop) {
            engine.stop_renderer();
        }
        DirectCycles::prepare(&mut self.direct, &mut self.cycles, engine, config)
    }

    fn finish_direct_cycles(&mut self, engine: &mut NativeEngine, metal_watchdog: bool) {
        DirectCycles::finish(
            &mut self.direct,
            &mut self.identity,
            &self.cycles,
            engine,
            metal_watchdog,
        );
    }

    fn tick_with_engine(&mut self, engine: &mut NativeEngine) {
        self.tick();
        DirectCycles::tick(
            &mut self.direct,
            &mut self.direct_needs_stop,
            self.owner.idle,
            &self.cycles,
            engine,
        );
    }

    fn reserve(&mut self, config: &BaConfig) -> Result<bool, CommandError> {
        if self.direct.take().is_some() {
            self.direct_needs_stop = true;
        }
        self.cycles = config.cycles_device.clone();
        if !self.working {
            self.tick()
        }
        if let Some(lane) = &mut self.lane {
            // Idle eviction can race the handshake. No render has been
            // submitted; only a lost reservation may reconnect.
            match lane.call(Request::Reserve, None) {
                Ok(Message::Ready(status)) => {
                    self.working = true;
                    self.status(status);
                    return Ok(true);
                }
                Ok(Message::Failed(err)) => return Err(remote(err)),
                Ok(_) => return Err(self.broken("unexpected reservation reply")),
                Err(e) if matches!(e.code, ErrorCode::JobCancelled | ErrorCode::Timeout) => {
                    self.retire();
                    return Err(e);
                }
                Err(_) => self.retire(),
            }
        }
        let mut lane = Lane::start(&self.logs, &self.runtime)?;
        match lane.call(
            Request::Start(
                self.owner.clone(),
                config.cycles_device.clone(),
                memory::rss().unwrap_or(0),
            ),
            None,
        )? {
            Message::Ready(status) => {
                self.lane = Some(lane);
                self.working = true;
                self.status(status);
                Ok(false)
            }
            Message::Failed(err) => {
                if err.code == ErrorCode::InvalidState {
                    gpu::renderer_state(
                        json!({"enabled":false,"backend":"NONE","cycles_device":"CPU","reason":err.message}),
                        None,
                    );
                }
                Err(remote(err))
            }
            _ => Err(failure("unexpected renderer greeting")),
        }
    }
    fn configure(&mut self, device: &str) -> Result<(), CommandError> {
        // Configuration never leases a renderer. Validate on the running
        // device if there is one, otherwise resolve the preference at boot.
        // A reserved lane must stay reserved across a preflight override.
        if !self.working {
            self.tick();
        }
        if self.lane.is_none() {
            if let Some(direct) = self.direct.as_mut() {
                direct.configure(device)?;
                self.cycles = device.to_owned();
                return Ok(());
            }
            if !matches!(device, "AUTO" | "CPU") {
                return Err(CommandError::new(ErrorCode::InvalidState,format!("No running renderer to verify Cycles backend '{device}'"))
                    .with_hint("Warm it with session.ping init_gpu:true first, or use apply_engine:false without persist to store only a session preference."));
            }
            self.cycles = device.to_owned();
            gpu::renderer_state(
                json!({"enabled":true,"backend":"lazy","cycles_device":device}),
                None,
            );
            return Ok(());
        }
        self.working = true;
        match self.send(Request::Device(device.into()), None)? {
            Message::Ready(status) => {
                self.status(status);
                self.cycles = device.into();
                Ok(())
            }
            _ => Err(self.broken("unexpected device reply")),
        }
    }
    fn execute(&mut self, task: Task) -> Result<Outcome, CommandError> {
        let mut watch = matches!(
            task.op,
            Operation::Frame | Operation::Preview | Operation::Sequence | Operation::Sheet
        )
        .then(|| {
            Watch::new(
                Duration::from_secs(task.config.render_stall_secs),
                task.frames,
            )
        });
        #[cfg(feature = "farm")]
        let publishing = task.config.farm && matches!(task.op, Operation::Sequence);
        let request = Request::execute(task);
        #[cfg(any(target_os = "linux", target_os = "macos"))]
        let request = match (request, self.pending.take()) {
            (Request::Execute(task, overrides), Some(frame)) => {
                Request::External(task, overrides, Box::new(frame))
            }
            (request, _) => request,
        };
        let result = self.send(request, watch.as_mut());
        // send retires and reaps a broken child before returning. Finish
        // its transaction before the caller observes failure/cancellation.
        #[cfg(feature = "farm")]
        if publishing && result.is_err() && self.lane.is_none() {
            ba_supervisor::farm::publication::recover(&ba_protocol::platform::runtime_dir())
                .map_err(|e| failure(format!("recovering farm publication: {e}")))?;
        }
        match result? {
            Message::Done(value, status) => {
                self.identity = Some(status["identity"].clone());
                self.status(status);
                Ok(Outcome::Rendered(value))
            }
            Message::Rejected(e, status) => {
                self.status(status);
                Ok(Outcome::Rejected(remote(e)))
            }
            Message::NeedBase => Ok(Outcome::NeedBase),
            _ => Err(self.broken("unexpected render reply")),
        }
    }
    fn identity(&self) -> Option<Value> {
        self.identity.clone()
    }
    fn tick(&mut self) {
        let Some(lane) = self.lane.as_mut() else {
            return;
        };
        if std::mem::take(&mut self.working)
            && write_frame(&mut lane.socket, &Request::Idle).is_err()
        {
            return self.retire();
        }
        if !matches!(lane.child.try_wait(), Ok(None)) {
            return self.retire();
        }
        loop {
            match readable(&lane.socket, 0) {
                Ok(false) => break,
                Err(e) => {
                    crate::actor_support::log(&format!("renderer poll: {e}"));
                    return self.retire();
                }
                Ok(true) => match read_frame(&mut lane.socket) {
                    Ok(Some(Message::Status(state))) => {
                        gpu::renderer_state(state, Some(lane.child.id()))
                    }
                    _ => return self.retire(),
                },
            }
        }
    }
}

/// Render-worker callback opcodes matching `ba_eng_install_hooks`.
const RENDER_CB_CALL: u32 = 1;
const RENDER_CB_TICK: u32 = 2;
const RENDER_CB_SHUTDOWN: u32 = 3;

/// Sub-modes for `RENDER_CB_CALL` (`op = 1`).
const RENDER_MODE_ENSURE_SEND: u8 = 0;
const RENDER_MODE_SEND_ONLY: u8 = 1;
const RENDER_MODE_RECV_ONE: u8 = 2;
const RENDER_MODE_KILL_REAP: u8 = 3;
const RENDER_MODE_IS_ALIVE: u8 = 4;

fn encode_be_frame<T: Serialize>(value: &T) -> Result<Vec<u8>, CommandError> {
    let mut buf = Vec::new();
    write_frame(&mut buf, value).map_err(failure)?;
    Ok(buf)
}

fn push_lp_u32(out: &mut Vec<u8>, bytes: &[u8]) {
    let len = u32::try_from(bytes.len()).unwrap_or(u32::MAX);
    out.extend_from_slice(&len.to_le_bytes());
    out.extend_from_slice(&bytes[..len as usize]);
}

/// Stateless-process `RenderExecutor` that delegates `--render-worker` child
/// spawn, socketpair IPC, polling, idle-release, and reaping to the Blood-owned
/// `render_cb` installed via `ba_eng_install_hooks`.
///
/// Blood never parses any frame payload: all `Request` and `Message` frames are
/// opaque 4-byte-big-endian-length-prefixed byte blobs.
pub(crate) struct CallbackExecutor {
    cb: crate::engine_ops::HookCb,
    ctx: u64,
    runtime: std::path::PathBuf,
    owner: Owner,
    direct: Option<DirectCycles>,
    direct_needs_stop: bool,
    cycles: String,
    working: bool,
    alive_pid: Option<u32>,
    identity: Option<Value>,
    timeout: Duration,
    clock: Clock,
}

impl CallbackExecutor {
    pub(crate) fn new(
        opts: &crate::ServerOptions,
        cb: crate::engine_ops::HookCb,
        ctx: u64,
    ) -> Self {
        set_stop_requested(false);
        Self {
            cb,
            ctx,
            runtime: opts.runtime_root.clone(),
            owner: Owner {
                session: opts.session_id.clone(),
                lock: ba_supervisor::life_lock_path(&opts.runtime_root, &opts.session_id),
                idle: opts.idle_shutdown,
            },
            direct: None,
            direct_needs_stop: false,
            cycles: String::new(),
            working: false,
            alive_pid: None,
            identity: None,
            timeout: ba_protocol::silence_limit(),
            clock: Clock::wall(),
        }
    }

    fn invoke(&self, op: u32, payload: &[u8]) -> (i32, Vec<u8>) {
        crate::engine_ops::invoke_hook(self.cb, self.ctx, op, payload)
    }

    fn kill_reap(&mut self) {
        let _ = self.invoke(RENDER_CB_CALL, &[RENDER_MODE_KILL_REAP]);
        self.alive_pid = None;
        self.working = false;
    }

    fn retire(&mut self) {
        let _ = self.invoke(RENDER_CB_SHUTDOWN, &[]);
        self.alive_pid = None;
        self.working = false;
        gpu::renderer_state(
            json!({"enabled":true,"backend":"lazy","cycles_device":self.cycles}),
            None,
        );
    }

    fn broken(&mut self, why: &str) -> CommandError {
        self.retire();
        failure(why)
    }

    fn is_alive(&mut self) -> bool {
        let (rc, out) = self.invoke(RENDER_CB_CALL, &[RENDER_MODE_IS_ALIVE]);
        if rc == 1 {
            if out.len() >= 4 {
                self.alive_pid = Some(u32::from_le_bytes(out[0..4].try_into().unwrap()));
            }
            true
        } else {
            self.alive_pid = None;
            false
        }
    }

    /// Returns `Ok(None)` when `rc == 2` (write to a previously-live idle worker
    /// failed and Blood already shut down/reaped it; caller may retry once).
    fn ensure_send(
        &mut self,
        start_frame: &[u8],
        req_frame: &[u8],
    ) -> Result<Option<(bool, u32)>, CommandError> {
        let cfg_path = config::config_path();
        let cfg_s = cfg_path.to_string_lossy();
        let rt_s = self.runtime.to_string_lossy();
        let mut buf = Vec::with_capacity(
            1 + 16 + cfg_s.len() + rt_s.len() + start_frame.len() + req_frame.len(),
        );
        buf.push(RENDER_MODE_ENSURE_SEND);
        push_lp_u32(&mut buf, cfg_s.as_bytes());
        push_lp_u32(&mut buf, rt_s.as_bytes());
        push_lp_u32(&mut buf, start_frame);
        push_lp_u32(&mut buf, req_frame);
        let (rc, out) = self.invoke(RENDER_CB_CALL, &buf);
        if rc == 2 {
            self.alive_pid = None;
            self.working = false;
            return Ok(None);
        }
        if rc != 0 {
            let msg = String::from_utf8_lossy(&out);
            return Err(failure(if msg.is_empty() {
                format!("render_cb ensure_send failed (rc={rc})")
            } else {
                msg.into_owned()
            }));
        }
        let spawned = out.first().copied().unwrap_or(0) != 0;
        let pid = if out.len() >= 5 {
            u32::from_le_bytes(out[1..5].try_into().unwrap())
        } else {
            0
        };
        self.alive_pid = (pid != 0).then_some(pid);
        Ok(Some((spawned, pid)))
    }

    fn send_only(&mut self, req_frame: &[u8]) -> Result<u32, CommandError> {
        let mut buf = Vec::with_capacity(1 + 4 + req_frame.len());
        buf.push(RENDER_MODE_SEND_ONLY);
        push_lp_u32(&mut buf, req_frame);
        let (rc, out) = self.invoke(RENDER_CB_CALL, &buf);
        if rc == 2 {
            self.alive_pid = None;
            return Err(failure("lane not reserved"));
        }
        if rc != 0 {
            let msg = String::from_utf8_lossy(&out);
            return Err(failure(if msg.is_empty() {
                format!("render_cb send_only failed (rc={rc})")
            } else {
                msg.into_owned()
            }));
        }
        let pid = if out.len() >= 5 {
            u32::from_le_bytes(out[1..5].try_into().unwrap())
        } else {
            self.alive_pid.unwrap_or(0)
        };
        self.alive_pid = (pid != 0).then_some(pid);
        Ok(pid)
    }

    fn recv_one(&mut self, poll_ms: u32) -> Result<Option<(u32, Message)>, CommandError> {
        let mut buf = [0u8; 5];
        buf[0] = RENDER_MODE_RECV_ONE;
        buf[1..5].copy_from_slice(&poll_ms.to_le_bytes());
        let (rc, out) = self.invoke(RENDER_CB_CALL, &buf);
        match rc {
            0 => {
                if out.len() < 4 {
                    return Err(failure("truncated render_cb recv_one reply"));
                }
                let pid = u32::from_le_bytes(out[0..4].try_into().unwrap());
                if pid != 0 {
                    self.alive_pid = Some(pid);
                }
                let msg: Message = serde_json::from_slice(&out[4..]).map_err(failure)?;
                Ok(Some((pid, msg)))
            }
            1 => Ok(None),
            2 => {
                self.alive_pid = None;
                Err(failure("process exited before replying"))
            }
            _ => {
                let msg = String::from_utf8_lossy(&out);
                Err(failure(if msg.is_empty() {
                    format!("render_cb recv_one failed (rc={rc})")
                } else {
                    msg.into_owned()
                }))
            }
        }
    }

    fn receive(&mut self, mut watch: Option<&mut Watch>) -> Result<Message, CommandError> {
        let mut admission = gpu::RendererWait::default();
        let mut activity = Instant::now();
        loop {
            if jobs::is_cancelled() {
                self.kill_reap();
                return Err(cancelled_error());
            }
            if let Some(watch) = watch.as_deref()
                && watch.expired(self.clock.now())
            {
                let pid = self.alive_pid.unwrap_or(0);
                let error = watch.stalled(self.clock.now(), pid, None);
                crate::actor_support::log(&error.message);
                self.kill_reap();
                return Err(error);
            }
            let Some((pid, msg)) = self.recv_one(CANCEL_POLL_MS as u32)? else {
                if activity.elapsed() < self.timeout {
                    continue;
                }
                self.kill_reap();
                let mut error =
                    CommandError::new(ErrorCode::Timeout, "GPU renderer stopped responding");
                if let Some(frame) = watch.as_deref().and_then(Watch::frame) {
                    error.message.push_str(&format!(" on frame {frame}"));
                    error = error.with_details(json!({"frame":frame}));
                }
                return Err(error);
            };
            activity = Instant::now();
            match msg {
                Message::Heartbeat => self.clock.beat(),
                Message::Status(status) => {
                    gpu::renderer_state(status, (pid != 0).then_some(pid));
                }
                Message::FramePlan(frames) => {
                    if let Some(watch) = watch.as_deref_mut() {
                        watch.plan(frames);
                    }
                }
                Message::Progress(e, queue) => {
                    if let Some(watch) = watch.as_deref_mut() {
                        watch.progress(
                            self.clock.now(),
                            &e,
                            queue.is_some() || e.stage == gpu::KERNEL_COMPILE,
                        );
                    }
                    admission.progress(&e.stage, queue);
                    if let Some(scope) = jobs::current_scope() {
                        if e.stage == "render" || e.stage == render::CACHE_HIT_STAGE {
                            scope.record_frame_stage(
                                e.frame,
                                e.frames_done,
                                e.total_frames,
                                e.progress,
                                &e.stage,
                            );
                        } else {
                            scope.record_progress(
                                e.frames_done,
                                e.total_frames,
                                e.progress,
                                &e.stage,
                            );
                        }
                    }
                }
                other => return Ok(other),
            }
        }
    }

    fn send(
        &mut self,
        request: Request,
        mut watch: Option<&mut Watch>,
    ) -> Result<Message, CommandError> {
        if let Some(watch) = watch.as_deref_mut() {
            watch.begin(self.clock.now());
        }
        let frame = encode_be_frame(&request)?;
        let res = self.send_only(&frame).and_then(|_| self.receive(watch));
        match res {
            Ok(Message::Failed(e)) => {
                if render::metal_watchdog::is_metal_watchdog_body(&e) {
                    self.kill_reap();
                    self.retire();
                }
                Err(remote(e))
            }
            Ok(msg) => Ok(msg),
            Err(e) => {
                self.retire();
                Err(e)
            }
        }
    }

    fn status(&self, state: Value) {
        gpu::renderer_state(state, self.alive_pid);
    }
}

impl Drop for CallbackExecutor {
    fn drop(&mut self) {
        let _ = self.invoke(RENDER_CB_SHUTDOWN, &[]);
    }
}

impl RenderExecutor for CallbackExecutor {
    fn reset(&mut self) {
        if self.direct.take().is_some() {
            self.direct_needs_stop = true;
            gpu::renderer_state(
                json!({"enabled":true,"backend":"lazy","cycles_device":self.cycles}),
                None,
            );
        }
        if self.alive_pid.is_some() || self.is_alive() {
            self.retire();
        }
    }

    fn supports_direct_cycles(&self) -> bool {
        true
    }

    fn prepare_direct_cycles(
        &mut self,
        engine: &mut NativeEngine,
        config: &BaConfig,
    ) -> Result<String, CommandError> {
        if self.alive_pid.is_some() || self.is_alive() {
            self.retire();
        }
        if std::mem::take(&mut self.direct_needs_stop) {
            engine.stop_renderer();
        }
        DirectCycles::prepare(&mut self.direct, &mut self.cycles, engine, config)
    }

    fn finish_direct_cycles(&mut self, engine: &mut NativeEngine, metal_watchdog: bool) {
        DirectCycles::finish(
            &mut self.direct,
            &mut self.identity,
            &self.cycles,
            engine,
            metal_watchdog,
        );
    }

    fn tick_with_engine(&mut self, engine: &mut NativeEngine) {
        self.tick();
        DirectCycles::tick(
            &mut self.direct,
            &mut self.direct_needs_stop,
            self.owner.idle,
            &self.cycles,
            engine,
        );
    }

    fn reserve(&mut self, config: &BaConfig) -> Result<bool, CommandError> {
        if self.direct.take().is_some() {
            self.direct_needs_stop = true;
        }
        self.cycles = config.cycles_device.clone();
        if !self.working {
            self.tick();
        }
        let start_frame = encode_be_frame(&Request::Start(
            self.owner.clone(),
            config.cycles_device.clone(),
            memory::rss().unwrap_or(0),
        ))?;
        let reserve_frame = encode_be_frame(&Request::Reserve)?;
        let (spawned, _pid) = match self.ensure_send(&start_frame, &reserve_frame)? {
            Some(pair) => pair,
            None => {
                // Previously-live worker exited while idle; spawn a fresh worker once.
                self.ensure_send(&start_frame, &[])?
                    .ok_or_else(|| failure("process exited while idle"))?
            }
        };
        if !spawned {
            match self.receive(None) {
                Ok(Message::Ready(status)) => {
                    self.working = true;
                    self.status(status);
                    return Ok(true);
                }
                Ok(Message::Failed(err)) => return Err(remote(err)),
                Ok(_) => return Err(self.broken("unexpected reservation reply")),
                Err(e) if matches!(e.code, ErrorCode::JobCancelled | ErrorCode::Timeout) => {
                    self.retire();
                    return Err(e);
                }
                Err(_) => {
                    // Idle eviction raced the handshake; spawn a fresh worker once.
                    self.retire();
                    self.ensure_send(&start_frame, &[])?
                        .ok_or_else(|| failure("process exited while idle"))?;
                }
            }
        }
        let greeting = match self.receive(None) {
            Ok(msg) => msg,
            Err(e) => {
                self.retire();
                return Err(e);
            }
        };
        match greeting {
            Message::Ready(status) => {
                self.working = true;
                self.status(status);
                Ok(false)
            }
            Message::Failed(err) => {
                if err.code == ErrorCode::InvalidState {
                    gpu::renderer_state(
                        json!({"enabled":false,"backend":"NONE","cycles_device":"CPU","reason":err.message}),
                        None,
                    );
                    let _ = self.invoke(RENDER_CB_SHUTDOWN, &[]);
                    self.alive_pid = None;
                    self.working = false;
                } else {
                    self.retire();
                }
                Err(remote(err))
            }
            _ => Err(self.broken("unexpected renderer greeting")),
        }
    }

    fn configure(&mut self, device: &str) -> Result<(), CommandError> {
        if !self.working {
            self.tick();
        }
        if !self.is_alive() {
            if let Some(direct) = self.direct.as_mut() {
                direct.configure(device)?;
                self.cycles = device.to_owned();
                return Ok(());
            }
            if !matches!(device, "AUTO" | "CPU") {
                return Err(CommandError::new(
                    ErrorCode::InvalidState,
                    format!("No running renderer to verify Cycles backend '{device}'"),
                )
                .with_hint("Warm it with session.ping init_gpu:true first, or use apply_engine:false without persist to store only a session preference."));
            }
            self.cycles = device.to_owned();
            gpu::renderer_state(
                json!({"enabled":true,"backend":"lazy","cycles_device":device}),
                None,
            );
            return Ok(());
        }
        self.working = true;
        match self.send(Request::Device(device.into()), None)? {
            Message::Ready(status) => {
                self.status(status);
                self.cycles = device.into();
                Ok(())
            }
            _ => Err(self.broken("unexpected device reply")),
        }
    }

    fn execute(&mut self, task: Task) -> Result<Outcome, CommandError> {
        let mut watch = matches!(
            task.op,
            Operation::Frame | Operation::Preview | Operation::Sequence | Operation::Sheet
        )
        .then(|| {
            Watch::new(
                Duration::from_secs(task.config.render_stall_secs),
                task.frames,
            )
        });
        #[cfg(feature = "farm")]
        let publishing = task.config.farm && matches!(task.op, Operation::Sequence);
        let request = Request::execute(task);
        let result = self.send(request, watch.as_mut());
        #[cfg(feature = "farm")]
        if publishing && result.is_err() && self.alive_pid.is_none() {
            ba_supervisor::farm::publication::recover(&ba_protocol::platform::runtime_dir())
                .map_err(|e| failure(format!("recovering farm publication: {e}")))?;
        }
        match result? {
            Message::Done(value, status) => {
                self.identity = Some(status["identity"].clone());
                self.status(status);
                Ok(Outcome::Rendered(value))
            }
            Message::Rejected(e, status) => {
                self.status(status);
                Ok(Outcome::Rejected(remote(e)))
            }
            Message::NeedBase => Ok(Outcome::NeedBase),
            _ => Err(self.broken("unexpected render reply")),
        }
    }

    fn identity(&self) -> Option<Value> {
        self.identity.clone()
    }

    fn tick(&mut self) {
        let mut payload = Vec::new();
        if std::mem::take(&mut self.working) {
            match encode_be_frame(&Request::Idle) {
                Ok(frame) => push_lp_u32(&mut payload, &frame),
                Err(_) => return self.retire(),
            }
        } else {
            push_lp_u32(&mut payload, &[]);
        }
        let (rc, _) = self.invoke(RENDER_CB_TICK, &payload);
        if rc != 1 {
            if self.alive_pid.is_some() {
                self.alive_pid = None;
                gpu::renderer_state(
                    json!({"enabled":true,"backend":"lazy","cycles_device":self.cycles}),
                    None,
                );
            }
            return;
        }
        loop {
            match self.recv_one(0) {
                Ok(None) => break,
                Ok(Some((pid, Message::Status(state)))) => {
                    gpu::renderer_state(state, (pid != 0).then_some(pid));
                }
                _ => return self.retire(),
            }
        }
    }
}

struct Replica {
    #[cfg(any(target_os = "linux", target_os = "macos"))]
    external: Option<Box<stream::Transfer>>,
    worker: std::path::PathBuf,
    engine: NativeEngine,
    commands: HandlerRegistry,
    specs: SpecRegistry,
    state: SessionState,
    config: BaConfig,
    revision: Option<u64>,
    changed: Option<usize>,
    render_data: Option<ba_supervisor::gpu_slot::IdleHolder>,
    pressure_read: Instant,
    /// [`render::renderer_identity`], refreshed when the Cycles device changes; an error is
    /// carried as {"error"} so a recipe refuses to key on it.
    identity: Value,
}
fn identity_of(engine: &NativeEngine) -> Value {
    render::renderer_identity(engine).unwrap_or_else(|error| {
        crate::actor_support::log(&format!("renderer identity: {error}"));
        json!({ "error": error })
    })
}
impl Replica {
    fn status(&self) -> Value {
        let mut info = gpu::state(true, false);
        info["identity"] = self.identity.clone();
        if let Some(revision) = self.revision {
            info["mirror"] = json!({"revision":revision,"changed_ids":self.changed});
        }
        info
    }

    /// After the author sends Idle, the oldest replica surrenders caches for
    /// a blocked GPU request, or after three quiet seconds near the system
    /// RAM floor. Back-to-back stills keep their data.
    fn release_under_pressure(&mut self, idle: Duration) {
        if !gpu::holds_render_data() {
            self.render_data = None;
            return;
        }
        let now_ms = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_millis() as u64);
        let last_work_ms = now_ms.saturating_sub(idle.as_millis() as u64);
        match &self.render_data {
            Some(holder) => holder.set_last_work(last_work_ms),
            None => {
                let prefix = ba_supervisor::gpu_slot_prefix(&self.config);
                match ba_supervisor::gpu_slot::IdleHolder::register(&prefix, last_work_ms) {
                    Ok(holder) => self.render_data = Some(holder),
                    Err(error) => {
                        crate::actor_support::log(&format!(
                            "cannot register as keeping GPU render data: {error}"
                        ));
                        return;
                    }
                }
            }
        }
        if self.pressure_read.elapsed() < ba_supervisor::gpu_slot::VRAM_POLL {
            return;
        }
        self.pressure_read = Instant::now();
        let vram = gpu::vram_pressure(&self.config);
        let Some(missing) = vram.or_else(|| {
            (idle >= Duration::from_secs(3))
                .then(ba_supervisor::vram::host_pressure_mib)
                .flatten()
        }) else {
            return;
        };
        let longest = self.render_data.as_ref().is_some_and(|holder| {
            holder.longest_idle().unwrap_or_else(|e| {
                crate::actor_support::log(&format!("inspect idle renderers: {e}"));
                false
            })
        });
        if !longest {
            return;
        }
        let before = gpu::process_vram_mib();
        let started = Instant::now();
        match self.engine.gpu_release() {
            Ok(()) => {
                let ms = started.elapsed().as_secs_f64() * 1000.0;
                let freed = before
                    .zip(gpu::process_vram_mib())
                    .map(|(before, after)| before.saturating_sub(after));
                gpu::note_release(freed, ms, missing);
                self.render_data = None;
                crate::actor_support::log(&format!(
                    "released GPU render data: {missing} MiB {} shortfall; freed {} MiB in {ms:.0} ms (the next render here rebuilds it)",
                    if vram.is_some() {
                        "VRAM"
                    } else {
                        "host memory"
                    },
                    freed.map_or_else(|| "unmeasured".to_string(), |mib| mib.to_string()),
                ));
            }
            Err(error) => crate::actor_support::log(&format!("could not release GPU render data: {error}")),
        }
    }

    fn set_device(&mut self, device: &str) -> Result<(), CommandError> {
        let target = if device.trim().eq_ignore_ascii_case("CPU") {
            "CPU".to_owned()
        } else {
            probe_worker_for_device(&self.worker, device)?.device
        };
        render::activate_cycles_device(&mut self.engine, &target).map_err(|e| {
            gpu_unavailable(format!("Cycles device '{device}' was rejected: {e}")).with_hint(
                "Use AUTO or CPU, or apply_engine: false to store the preference without activating it.",
            )
        })?;
        self.config.cycles_device = device.to_owned();
        self.identity = identity_of(&self.engine);
        Ok(())
    }

    fn render(&mut self, task: Task) -> Result<Message, CommandError> {
        #[cfg(feature = "farm")]
        if task.config.farm
            && let Some(session) = gpu::owner_session()
        {
            if let Err(error) =
                crate::farm_client::install(&ba_protocol::platform::runtime_dir(), session)
            {
                crate::actor_support::log(&format!("renderer farm install failed: {error}"));
            }
        }
        ba_ffi::load_extension_paths(&task.extensions).map_err(failure)?;
        self.state.scratch_dir = task.scratch;
        let dir = self.state.scratch_dir.clone();
        let (rev, changes) = match task.scene {
            Scene::Exact {
                revision,
                digest,
                routing: expected,
                document_path,
            } => {
                self.revision = None;
                let path = dir.join(".render.blend");
                let got = staged_digest(&path).map_err(failure)?;
                if got != digest {
                    return Err(reload_mismatch(
                        ".render.blend",
                        json!(format!("{digest:016x}")),
                        json!(format!("{got:016x}")),
                    ));
                }
                self.engine
                    .file_open_copy_with_home(&path, document_path.as_deref())
                    .map_err(failure)?;
                verify_routing(&expected, &routing(&self.engine))?;
                crate::actor_support::trim_heap();
                self.state.shot_tiles = Default::default();
                ba_commands::render_bake::restore_worker(
                    &mut self.engine,
                    &dir.join(".render-pixels"),
                )?;
                (revision, None)
            }
            Scene::Patch(delta) => {
                if self.revision != Some(delta.base_revision) {
                    self.revision = None;
                    return Ok(Message::NeedBase);
                }
                self.engine
                    .frame_set_subframe(delta.frame, delta.subframe)
                    .map_err(failure)?;
                if verify_routing(&delta.routing, &routing(&self.engine)).is_err() {
                    self.revision = None;
                    return Ok(Message::NeedBase);
                }
                (delta.revision, Some(1))
            }
        };
        self.revision = Some(rev);
        self.changed = changes;
        if self.config.cycles_device != task.config.cycles_device {
            self.set_device(&task.config.cycles_device)?;
        }
        self.config = task.config;
        let cmd = match task.op {
            Operation::Preview => None,
            Operation::Frame => Some("render.frame"),
            Operation::Sequence => Some("render.sequence"),
            Operation::Sheet => Some("render.contact_sheet"),
            Operation::Bake | Operation::BakeImage => {
                self.revision = None;
                let op = if matches!(task.op, Operation::Bake) {
                    "object.bake"
                } else {
                    "object.bake_image"
                };
                let raw = gpu::run_command(gpu::settings(&self.config, true), || {
                    gpu::acquire()?;
                    ba_commands::render_bake::execute_worker(
                        &mut self.engine,
                        op,
                        &task.params["args"],
                        &task.params["overrides"],
                        &dir.join(".baked-pixels"),
                    )
                })?;
                return Ok(Message::Done(raw, self.status()));
            }
        };
        // Only this closed operation set can reach the engine. The worker
        // itself takes the fair render slot and measures its actual VRAM.
        let before_revision = self.engine.snapshot().revision();
        let result = render::metal_watchdog::with_tile_cap(task.metal_tile_cap, || {
            if let Some(cmd) = cmd {
                #[cfg(any(target_os = "linux", target_os = "macos"))]
                if let Some(mut transfer) = self.external.take() {
                    let export = transfer
                        .export
                        .take()
                        .ok_or_else(|| failure("missing GPU export"))?;
                    let commands = &self.commands;
                    let params = &task.params;
                    let state = &mut self.state;
                    let config = &mut self.config;
                    let specs = &self.specs;
                    // SAFETY: the author prepares only one immutable, exact proxy
                    // frame via execute_external. The private socket owns the FDs
                    // through the synchronous render; no command data names them.
                    unsafe {
                        ba_commands::external::with_surface(
                            &mut self.engine,
                            transfer.surface(),
                            export,
                            |engine| {
                                Ok(commands.dispatch(cmd, params, engine, state, config, specs))
                            },
                        )
                    }
                    .map_err(failure)?
                    .ok_or_else(|| failure("external surface unsupported"))?
                } else {
                    self.commands.dispatch(
                        cmd,
                        &task.params,
                        &mut self.engine,
                        &mut self.state,
                        &mut self.config,
                        &self.specs,
                    )
                }
                #[cfg(not(any(target_os = "linux", target_os = "macos")))]
                self.commands.dispatch(
                    cmd,
                    &task.params,
                    &mut self.engine,
                    &mut self.state,
                    &mut self.config,
                    &self.specs,
                )
            } else {
                // Keep previews inside the same revision fence, even on error.
                let samples = task.params["samples"]
                    .as_u64()
                    .and_then(|n| u8::try_from(n).ok())
                    .unwrap_or_default();
                render::watch_preview_options(
                    &mut self.engine,
                    &self.config,
                    samples,
                    &task.params,
                )
                    .map(|png| {
                        json!({
                            "png":base64::Engine::encode(&base64::engine::general_purpose::STANDARD,png)
                        })
                    })
            }
        });
        if self.engine.snapshot().revision() != before_revision {
            // A handler failed to put back a render override. The pixels
            // already produced cannot be retried; fence the next revision.
            self.revision = None;
            crate::actor_support::log("render settings changed during rendering; requiring a fresh base");
        }
        let reply = match result {
            Ok(value) => Ok(Message::Done(value, self.status())),
            Err(e) if e.code == ErrorCode::ValidationError => {
                Ok(Message::Rejected(e.to_body(), self.status()))
            }
            Err(e) => {
                self.revision = None;
                Err(e)
            }
        };
        crate::actor_support::trim_heap();
        reply
    }
}

fn verify_routing(
    expected: &[Option<String>],
    actual: &[Option<String>],
) -> Result<(), CommandError> {
    for (i, field) in ROUTING.iter().enumerate() {
        if expected.get(i) != actual.get(i) {
            return Err(reload_mismatch(
                field,
                json!(expected.get(i)),
                json!(actual.get(i)),
            ));
        }
    }
    Ok(())
}

fn reload_mismatch(field: &str, expected: Value, actual: Value) -> CommandError {
    CommandError::new(ErrorCode::InvalidState, format!("render base differs after load: {field} changed"))
        .with_details(json!({"reason":"reload_digest_mismatch","first_difference":{"section":field},
                             "expected":expected,"actual":actual}))
        .with_hint("Inspect details.first_difference and run scene.validate. Check the field after save/reopen.")
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct WorkerProbe {
    device: String,
    version: String,
    renderer: Option<String>,
    vendor: Option<String>,
}

fn gpu_unavailable(message: impl Into<String>) -> CommandError {
    CommandError::new(ErrorCode::InvalidState, message)
        .with_hint("Use a host with a supported GPU and Cycles worker, or render on CPU.")
}

fn infer_vendor(renderer: &str) -> Option<&'static str> {
    if renderer.contains("Apple") {
        Some("Apple")
    } else if renderer.contains("NVIDIA") {
        Some("NVIDIA")
    } else if renderer.contains("AMD") || renderer.contains("Radeon") {
        Some("AMD")
    } else if renderer.contains("Intel") {
        Some("Intel")
    } else {
        None
    }
}

fn parse_device_line(output: &str) -> Option<String> {
    output.lines().rev().find_map(|line| {
        let rest = line.trim().strip_prefix("device=")?;
        let desc = rest.split_once(" id=").map_or(rest, |(d, _)| d).trim();
        (!desc.is_empty()).then(|| desc.to_owned())
    })
}

/// Backends accepted by `ba_commands::handlers::render::activate_cycles_device`
/// on this platform. `"CPU"` at render-worker startup still probes a real GPU
/// backend so a GPU-less host cannot boot the GPU replica.
fn probe_candidates(requested: &str) -> Vec<&'static str> {
    match requested.trim().to_ascii_uppercase().as_str() {
        "AUTO" | "CPU" | "" => ba_protocol::CYCLES_AUTO_ORDER
            .iter()
            .copied()
            .filter(|&d| match d {
                "METAL" => cfg!(target_os = "macos"),
                "OPTIX" | "CUDA" | "HIP" => cfg!(not(target_os = "macos")),
                _ => false,
            })
            .collect(),
        "METAL" if cfg!(target_os = "macos") => vec!["METAL"],
        "OPTIX" if cfg!(not(target_os = "macos")) => vec!["OPTIX"],
        "CUDA" if cfg!(not(target_os = "macos")) => vec!["CUDA"],
        "HIP" if cfg!(not(target_os = "macos")) => vec!["HIP"],
        _ => Vec::new(),
    }
}

fn probe_worker_for_device(
    worker: &std::path::Path,
    requested: &str,
) -> Result<WorkerProbe, CommandError> {
    let candidates = probe_candidates(requested);
    if candidates.is_empty() {
        return Err(gpu_unavailable(format!(
            "Unsupported Cycles compute device '{requested}'"
        )));
    }
    let version_out = Command::new(worker)
        .args(["--version", "--features"])
        .env_remove("LD_LIBRARY_PATH")
        .env_remove("DYLD_LIBRARY_PATH")
        .stdin(Stdio::null())
        .output()
        .map_err(|e| {
            gpu_unavailable(format!(
                "Cycles worker '{}' failed to start: {e}",
                worker.display()
            ))
        })?;
    if !version_out.status.success() {
        let stderr = String::from_utf8_lossy(&version_out.stderr);
        return Err(gpu_unavailable(format!(
            "Cycles worker '{}' exited with {}: {}",
            worker.display(),
            version_out.status,
            stderr.trim()
        )));
    }
    let stdout = String::from_utf8_lossy(&version_out.stdout);
    let version = stdout
        .lines()
        .map(str::trim)
        .find(|l| !l.is_empty() && !l.starts_with("features="))
        .unwrap_or("")
        .to_owned();
    let has_serve = stdout.lines().any(|line| {
        line.trim()
            .strip_prefix("features=")
            .is_some_and(|list| list.split(',').any(|f| f.trim() == "serve"))
    });
    if version.is_empty() || !has_serve {
        return Err(gpu_unavailable(format!(
            "Cycles worker '{}' does not report a valid version with 'serve' feature",
            worker.display()
        )));
    }
    let mut errors = Vec::new();
    for device in candidates {
        let out = Command::new(worker)
            .args(["--serve", "stdio", "--device", device])
            .env_remove("LD_LIBRARY_PATH")
            .env_remove("DYLD_LIBRARY_PATH")
            .stdin(Stdio::null())
            .output()
            .map_err(|e| {
                gpu_unavailable(format!(
                    "Cycles worker '{}' failed during {device} probe: {e}",
                    worker.display()
                ))
            })?;
        let stderr = String::from_utf8_lossy(&out.stderr);
        let stdout = String::from_utf8_lossy(&out.stdout);
        if out.status.success() {
            let renderer = parse_device_line(&stderr).or_else(|| parse_device_line(&stdout));
            let vendor = renderer
                .as_deref()
                .and_then(infer_vendor)
                .map(str::to_owned);
            return Ok(WorkerProbe {
                device: device.to_owned(),
                version,
                renderer,
                vendor,
            });
        }
        let detail = if stderr.trim().is_empty() {
            stdout.trim()
        } else {
            stderr.trim()
        };
        errors.push(if detail.is_empty() {
            format!("{device}: exited with {}", out.status)
        } else {
            format!("{device}: {detail}")
        });
    }
    Err(gpu_unavailable(format!(
        "No usable GPU backend for Cycles device '{requested}': {}",
        errors.join("; ")
    )))
}

fn build_gpu_info(engine: &NativeEngine, probe: &WorkerProbe) -> Result<Value, CommandError> {
    let mut info: Value =
        serde_json::from_str(&engine.gpu_info_json().map_err(failure)?).map_err(failure)?;
    if let Some(map) = info.as_object_mut() {
        map.insert("backend".into(), json!(probe.device));
        map.insert("device".into(), json!(probe.device));
        map.insert("version".into(), json!(probe.version));
        if let Some(renderer) = &probe.renderer {
            map.insert("renderer".into(), json!(renderer));
        }
        if let Some(vendor) = &probe.vendor {
            map.insert("vendor".into(), json!(vendor));
        }
    }
    Ok(info)
}

fn admission_error(message: String) -> CommandError {
    if let Some(reason) = message.strip_prefix("SESSION_CAPACITY:") {
        CommandError::new(ErrorCode::SessionCapacity, reason.trim())
            .with_details(json!({"retryable":true}))
    } else {
        CommandError::new(ErrorCode::InternalError, message)
    }
}

fn inherited() -> Result<Stream, String> {
    #[cfg(windows)]
    let input = windows::inherited().map_err(|e| e.to_string())?;
    #[cfg(unix)]
    let input = Stream::from(
        std::io::stdin()
            .as_fd()
            .try_clone_to_owned()
            .map_err(|e| e.to_string())?,
    );
    Ok(input)
}
pub fn serve() -> Result<(), String> {
    crate::install_build_identity();
    let mut input = inherited()?;
    // No listener or user-facing command mode: the parent must own the inherited
    // duplex socket and reserve a lane before Blender is initialized.
    let Some(Request::Start(owner, device, author_rss)) =
        read_frame(&mut input).map_err(|e| e.to_string())?
    else {
        return Err("missing renderer reservation".into());
    };
    let watcher = parent::watch(&input).map_err(|e| e.to_string())?;
    let (output, _writer) = Output::start(
        &input,
        watcher.cancel_flag(),
        ba_protocol::KEEPALIVE_INTERVAL,
    )?;
    let (mut cfg, _) = config::live_start(Default::default());
    cfg.cycles_device = device;
    gpu::remember_session(owner.session, owner.lock);
    let startup = (|| {
        let permit = ba_supervisor::Permit::acquire_renderer(
            cfg.max_gpu_sessions,
            &ba_supervisor::gpu_slot_prefix(&cfg),
            author_rss,
        )
        .map_err(admission_error)?;
        if watcher.lost() {
            return Err(failure("author exited during admission"));
        }
        let runtime = crate::cycles_runtime().map_err(gpu_unavailable)?;
        let worker = runtime.worker;
        let probe = probe_worker_for_device(&worker, &cfg.cycles_device)?;
        let mut engine = NativeEngine::init_default(true).map_err(failure)?;
        let active_device = if cfg.cycles_device.trim().eq_ignore_ascii_case("CPU") {
            "CPU"
        } else {
            probe.device.as_str()
        };
        render::activate_cycles_device(&mut engine, active_device).map_err(|err| {
            gpu_unavailable(format!(
                "Cycles device '{active_device}' was rejected: {err}"
            ))
        })?;
        let info = build_gpu_info(&engine, &probe)?;
        gpu::remember_info(&info);
        Ok((permit, engine, worker))
    })();
    let (permit, engine, worker) = match startup {
        Ok(ok) => ok,
        Err(err) => {
            return output.send(Message::Failed(err.to_body()));
        }
    };
    let mut replica = Replica {
        #[cfg(any(target_os = "linux", target_os = "macos"))]
        external: None,
        worker,
        identity: identity_of(&engine),
        engine,
        config: cfg,
        commands: HandlerRegistry::new(),
        specs: SpecRegistry::load_all(),
        state: {
            let mut state = SessionState::new("render");
            state.render_replica = true;
            state
        },
        revision: None,
        changed: None,
        render_data: None,
        pressure_read: Instant::now(),
    };
    // Enable the orphan watcher's in-frame cancellation only during the
    // lifetime of this engine.
    struct Ready;
    impl Drop for Ready {
        fn drop(&mut self) {
            jobs::set_engine_ready(false)
        }
    }
    jobs::set_engine_ready(true);
    let _ready = Ready;
    output.send(Message::Ready(gpu::state(true, false)))?;
    let mut last = Instant::now();
    let mut ram_check: Option<Instant> = None;
    let mut working = true;
    let mut advertised = false;
    let mut last_status = replica.status();
    loop {
        if watcher.lost() {
            break;
        }
        if !readable(&input, IDLE_POLL_MS).map_err(|e| e.to_string())? {
            if !working {
                // Do not churn durable LRU records for every frame of
                // a warm preview burst. Only an idle lane is a victim.
                if !advertised {
                    permit.idle(true);
                    advertised = true
                }
                let idle = owner
                    .idle
                    .unwrap_or_else(|| Duration::from_secs(replica.config.idle_shutdown_secs));
                if permit.requested()
                    || (!idle.is_zero() && last.elapsed() >= idle)
                    || memory::retire(|| permit.oldest_idle(replica.config.max_gpu_sessions))
                {
                    break;
                }
                replica.release_under_pressure(last.elapsed());
                // No periodic writes: an author doing CPU work cannot drain
                // this socket. Only a pressure release or kernel transition
                // can change the idle state.
                let kernels = render::cycles_kernels_state();
                if (last_status["cycles_kernels"].as_str().unwrap_or("none") != kernels)
                    || (replica.render_data.is_none()
                        && last_status["released"] != gpu::last_release())
                {
                    last_status = replica.status();
                    output.send(Message::Status(last_status.clone()))?;
                }
            }
            continue;
        }
        let Some(request) = read_frame::<_, Request>(&mut input).map_err(|e| e.to_string())? else {
            break;
        };
        #[cfg(any(target_os = "linux", target_os = "macos"))]
        let mut request = request;
        if matches!(request, Request::Idle) {
            last = Instant::now();
            working = false;
            // Back-to-back warm frames don't need a probe per frame.
            if ram_check.is_none_or(|t| t.elapsed() >= Duration::from_millis(IDLE_POLL_MS as u64)) {
                ram_check = Some(last);
                if memory::retire(|| {
                    permit.idle(true);
                    advertised = true;
                    permit.oldest_idle(replica.config.max_gpu_sessions)
                }) {
                    break;
                }
            }
            if !advertised && permit.contended() {
                permit.idle(true);
                advertised = true;
            }
            continue;
        }
        if advertised {
            // An already queued producer wins over a new burst from
            // this lane. The parent can reconnect before it sends work.
            if permit.requested() {
                break;
            }
            permit.idle(false);
            advertised = false;
        }
        working = true;
        output.working()?;
        #[cfg(any(target_os = "linux", target_os = "macos"))]
        {
            replica.external = None;
            if let Request::External(task, overrides, mut transfer) = request {
                if !matches!(task.op, Operation::Frame)
                    || !matches!(task.scene, Scene::Exact { .. })
                {
                    return Err("external request needs an exact frame".into());
                }
                transfer.receive(&input).map_err(|e| e.to_string())?;
                replica.external = Some(transfer);
                request = Request::Execute(task, overrides);
            }
        }
        let result = match request {
            #[cfg(any(target_os = "linux", target_os = "macos"))]
            Request::External(..) => unreachable!(),
            Request::Start(..) | Request::Idle => return Err("unexpected renderer request".into()),
            Request::Device(device) => replica
                .set_device(&device)
                .map(|_| Message::Ready(replica.status())),
            Request::Reserve => Ok(Message::Ready(replica.status())),
            Request::Execute(task, context) => (|| {
                // Admission refreshes the file while queued. Preserve the
                // author's non-persisted settings above those live values,
                // including removal of an override after a persisted write.
                if context.overrides != config::session_overrides() {
                    config::restore_session_overrides(context.overrides)
                        .map_err(|e| CommandError::new(ErrorCode::ValidationError, e))?;
                }
                let sender = output.clone();
                let cancelled = watcher.cancel_flag();
                let schedule = output.clone();
                let disconnected = watcher.cancel_flag();
                #[cfg(feature = "farm")]
                let job = task.farm_job.as_deref().unwrap_or("render");
                #[cfg(not(feature = "farm"))]
                let job = "render";
                let scope = jobs::JobScope::new(job, watcher.cancel_flag(), move |e| {
                    if sender.send(Message::Progress(e, gpu::waiting())).is_err() {
                        cancelled.store(true, Ordering::SeqCst)
                    }
                })
                .with_frame_plan(move |pending| {
                    if schedule.send(Message::FramePlan(pending.to_vec())).is_err() {
                        disconnected.store(true, Ordering::SeqCst)
                    }
                });
                #[cfg(feature = "farm")]
                let _cloud = CloudPermit::enter(context.permit.filter(|_| cloud_task(&task)));
                jobs::with_job_scope(Arc::new(scope), || replica.render(*task))
            })(),
        };
        #[cfg(any(target_os = "linux", target_os = "macos"))]
        drop(replica.external.take());
        let reply = result.unwrap_or_else(|e| Message::Failed(e.to_body()));
        if let Message::Done(_, state) | Message::Rejected(_, state) | Message::Ready(state) =
            &reply
        {
            last_status = state.clone()
        }
        if watcher.lost() {
            break;
        }
        output.send(reply)?;
    }
    Ok(())
}

#[cfg(feature = "farm")]
#[test]
fn private_execution_carries_the_permit_only_for_its_sequence() {
    fn transfer(op: Operation, farm_job: Option<String>) -> Option<CloudPermit> {
        let request = Request::execute(Task {
            op,
            farm_job,
            params: json!({}),
            scene: Scene::Exact {
                revision: 1,
                digest: 0,
                routing: vec![],
                document_path: None,
            },
            scratch: "scratch".into(),
            config: BaConfig {
                farm: true,
                ..Default::default()
            },
            frames: None,
            extensions: Vec::new(),
            metal_tile_cap: None,
        });
        let mut wire = Vec::new();
        write_frame(&mut wire, &request).unwrap();
        let Some(Request::Execute(_, context)) = read_frame(&mut wire.as_slice()).unwrap() else {
            panic!("expected renderer execution");
        };
        context.permit
    }

    let id = "0123456789abcdef".repeat(2);
    {
        let _cloud = CloudPermit::enter(Some(CloudPermit::try_from(id.clone()).unwrap()));
        assert!(transfer(Operation::Sheet, None).is_none());
        assert!(transfer(Operation::Sequence, Some("job".into())).is_none());
        // An unanswered patch that needs a base may be submitted again.
        for _ in 0..2 {
            let permit = transfer(Operation::Sequence, None).unwrap();
            assert!(permit.id_hex() == id.as_str());
        }
    }
    assert!(transfer(Operation::Sequence, None).is_none());
}
