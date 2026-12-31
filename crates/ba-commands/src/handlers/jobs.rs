//! Job control plane shared by the daemon and in-process callers (RS-15).
//!
//! Long-running work (animation renders, bakes, agent scripts) is executed by the
//! `ba-daemon` actor, which owns the session's scene engine. This module is the process-wide bridge to that actor:
//!
//! * the daemon installs a [`JobBackend`] implementation (backed by its FIFO
//!   queue) at startup via [`install_backend`];
//! * `job.list`, `job.status`, `job.wait` and `job.cancel` handlers read through
//!   that backend, so they stay responsive while a render is in flight;
//! * async jobs get live per-frame `ProgressEvent`s and cooperative cancellation
//!   through a thread-local [`JobScope`] that the daemon installs around the job's
//!   command execution;
//! * a synchronous request is cancelled the same way when its client disconnects
//!   ([`with_request_cancel`]), and everything running when the daemon shuts down
//!   ([`stop_all`]).
//!
//! Command handlers that do long work should report each rendered frame with
//! [`render_frame_done`] and poll [`is_cancelled`] at natural checkpoints. Jobs that emit no progress events still report queued / running /
//! succeeded|failed|cancelled transitions.

use crate::{CommandContext, HandlerRegistry};
use ba_core::engine_abi::{CommandError, ErrorCode, KEEPALIVE_INTERVAL, ProgressEvent};
use crate::spec_abi::JOB_OPTION_KEYS;
use serde_json::{Map, Value, json};
use std::cell::RefCell;
use std::sync::atomic::{AtomicBool, AtomicI32, AtomicU32, Ordering};
use std::sync::mpsc::Receiver;
use std::sync::{Arc, Mutex, RwLock};
use std::time::{Duration, Instant};

/// Cap on an explicit `job.wait` `timeout_ms`, the spec's maximum (24 h).
pub const MAX_WAIT_MS: u64 = 86_400_000;

/// Filtering for `job.list`.
///
/// `state` accepts one state or a list of states.
#[derive(Debug, Clone, Default)]
pub struct JobFilter {
    /// Normalised states a job must be in; `None` means any state.
    pub states: Option<Vec<String>>,
    pub cmd: Option<String>,
    pub limit: Option<usize>,
}

impl JobFilter {
    pub fn from_params(params: &Value) -> Self {
        let states = parse_state_filter(params.get("state"));
        let cmd = params
            .get("cmd")
            .and_then(|v| v.as_str())
            .map(str::to_string)
            .filter(|s| !s.is_empty());
        let limit = Some(
            params
                .get("limit")
                .and_then(|v| v.as_u64())
                .map(|n| (n as usize).min(1000))
                .unwrap_or(50), // spec default
        );
        Self { states, cmd, limit }
    }
}

/// Parse a `status`/`state` filter value: one status string or an array of
/// them. Returns `None` when the value is absent, `all`/`any`, or empty.
fn parse_state_filter(value: Option<&Value>) -> Option<Vec<String>> {
    fn push(out: &mut Vec<String>, raw: &str) {
        let state = normalize_state(raw);
        if !state.is_empty() && state != "all" && state != "any" && !out.contains(&state) {
            out.push(state);
        }
    }
    let mut states = Vec::new();
    match value? {
        Value::String(raw) => push(&mut states, raw),
        Value::Array(items) => {
            for item in items {
                if let Some(raw) = item.as_str() {
                    push(&mut states, raw);
                }
            }
        }
        _ => {}
    }
    (!states.is_empty()).then_some(states)
}

/// Thread-safe read/cancel side of the daemon's job queue.
///
/// The daemon installs exactly one backend per process; without one (plain
/// in-process library use) `job.*` degrades to an empty list / NOT_FOUND with a
/// hint instead of panicking.
pub trait JobBackend: Send + Sync {
    fn list(&self, filter: &JobFilter) -> Result<Value, CommandError>;
    fn status(&self, job_id: &str) -> Result<Value, CommandError>;
    fn wait(&self, job_id: &str, timeout: Duration) -> Result<Value, CommandError>;
    fn cancel(&self, job_id: &str) -> Result<Value, CommandError>;

    /// Live progress subscription used by `job.wait` streaming. Returns the
    /// events already recorded for the job plus a receiver for new ones.
    fn subscribe(&self, _job_id: &str) -> Option<(Vec<ProgressEvent>, Receiver<ProgressEvent>)> {
        None
    }
}

static BACKEND: RwLock<Option<Arc<dyn JobBackend>>> = RwLock::new(None);

/// Install (or replace) the process-wide job backend. Called by `ba-daemon`.
pub fn install_backend(backend: Arc<dyn JobBackend>) {
    *BACKEND.write().unwrap_or_else(|e| e.into_inner()) = Some(backend);
}

/// Remove any installed process-wide job backend.
pub fn clear_backend() {
    *BACKEND.write().unwrap_or_else(|e| e.into_inner()) = None;
}

/// The currently installed backend, if any.
pub fn backend() -> Option<Arc<dyn JobBackend>> {
    BACKEND
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()
        .map(Arc::clone)
}

/// Normalise a job state string; `done`/`error` are accepted as agent-friendly
/// aliases for `succeeded`/`failed`.
pub fn normalize_state(state: &str) -> String {
    match state.trim().to_ascii_lowercase().as_str() {
        "done" | "complete" | "completed" | "ok" | "success" | "succeeded" => "succeeded".into(),
        "error" | "errored" | "failed" | "failure" => "failed".into(),
        other => other.to_string(),
    }
}

/// True for the three terminal job states.
pub fn is_terminal_state(state: &str) -> bool {
    matches!(state, "succeeded" | "failed" | "cancelled")
}

/// Extract and validate the `job_id` parameter (also accepts `id`).
///
/// Spec-validated callers already reject a missing id with the same
/// `params.job_id` path; this keeps the message consistent on paths that reach
/// the handler without going through `crate::spec_abi::validate_params`.
pub fn job_id_param(params: &Value) -> Result<String, CommandError> {
    let id = params
        .get("job_id")
        .or_else(|| params.get("id"))
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .trim();
    if id.is_empty() {
        return Err(CommandError::new(
            ErrorCode::ValidationError,
            "params.job_id: missing required parameter",
        )
        .with_hint(
            "Use the job_id returned when the background job was submitted (see job.list).",
        ));
    }
    Ok(id.to_string())
}

/// `job.wait`'s deadline from `timeout_ms`, clamped to the spec's 0..=86400000 ms range; zero
/// returns at once (a non-blocking poll). None without `timeout_ms`: the wait lasts until the
/// job ends, which its own budget bounds.
pub fn wait_timeout_from_params(params: &Value) -> Option<Duration> {
    params
        .get("timeout_ms")
        .and_then(Value::as_f64)
        .filter(|ms| ms.is_finite())
        .map(|ms| Duration::from_millis(ms.clamp(0.0, MAX_WAIT_MS as f64).round() as u64))
}

fn no_backend_error(job_id: &str) -> CommandError {
    CommandError::new(
        ErrorCode::NotFound,
        format!("Job '{}' does not exist in this process", job_id),
    )
    .with_hint(
        "Start a daemon ('ba daemon start'), submit with \"background\": true, then 'ba job list'.",
    )
}

/// `job.list` implementation (backend-agnostic).
pub fn list_jobs(params: &Value) -> Result<Value, CommandError> {
    match backend() {
        Some(b) => b.list(&JobFilter::from_params(params)),
        None => Ok(json!({
            "jobs": [],
            "count": 0,
            "backend": "none",
            "hint": "No ba-daemon job backend is active in this process; background jobs require a running ba-daemon.",
        })),
    }
}

/// `job.status` implementation.
pub fn status_job(params: &Value) -> Result<Value, CommandError> {
    let id = job_id_param(params)?;
    match backend() {
        Some(b) => b.status(&id),
        None => Err(no_backend_error(&id)),
    }
}

/// `job.wait` in process (a registry dispatch; scripts have no job.* commands): until the job
/// ends, or `timeout_ms`. Waited in [`KEEPALIVE_INTERVAL`] slices, so the calling command still
/// stops when it is cancelled. (A socket's job.wait is the daemon's own loop, which talks to its
/// client meanwhile.)
pub fn wait_job(params: &Value) -> Result<Value, CommandError> {
    let id = job_id_param(params)?;
    let Some(backend) = backend() else {
        return Err(no_backend_error(&id));
    };
    let deadline = wait_timeout_from_params(params).and_then(|t| Instant::now().checked_add(t));
    loop {
        let left = deadline.map_or(KEEPALIVE_INTERVAL, |d| {
            d.saturating_duration_since(Instant::now())
        });
        let view = backend.wait(&id, left.min(KEEPALIVE_INTERVAL))?;
        let waiting = deadline.is_none_or(|d| Instant::now() < d);
        if view["timed_out"] != true || !waiting || is_cancelled() {
            return Ok(view);
        }
    }
}

/// `job.cancel` implementation. Cancelling a finished job is a no-op success.
pub fn cancel_job(params: &Value) -> Result<Value, CommandError> {
    let id = job_id_param(params)?;
    match backend() {
        Some(b) => b.cancel(&id),
        None => Err(no_backend_error(&id)),
    }
}

/// Job-control keys an agent may add to any command's params to run it in the
/// background. They are stripped before the command's own handler sees them.
#[derive(Debug, Clone, Default)]
pub struct JobOptions {
    pub background: bool,
    pub name: Option<String>,
}

/// Split job-control keys out of a command's params.
///
/// Recognised keys (all optional):
///
/// ```json
/// {"background": true, "job_name": "shot03"}
/// ```
///
/// The returned params never contain the control keys (also for synchronous
/// calls, e.g. `"background": false`), so handlers only see their own params.
pub fn extract_job_options(params: &Value) -> (JobOptions, Value) {
    let Some(obj) = params.as_object() else {
        return (JobOptions::default(), params.clone());
    };
    let background = obj
        .get("background")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    let name = obj
        .get("job_name")
        .and_then(|v| v.as_str())
        .map(str::to_string);

    let opts = JobOptions { background, name };
    let mut stripped: Map<String, Value> = obj.clone();
    for key in JOB_OPTION_KEYS {
        stripped.remove(*key);
    }
    (opts, Value::Object(stripped))
}

// ---------------------------------------------------------------------------
// Job scope: progress + cancellation context installed around a running job
// ---------------------------------------------------------------------------

/// Per-job context visible to the handler running inside a background job.
pub struct JobScope {
    pub job_id: String,
    pub cancel: Arc<AtomicBool>,
    emit: Arc<dyn Fn(ProgressEvent) + Send + Sync>,
    frame_plan: Option<FramePlan>,
    frames_done: AtomicI32,
    total_frames: AtomicI32,
    last_frame: AtomicI32,
    progress_pct: AtomicU32,
    stage: Mutex<String>,
}
type FramePlan = Box<dyn Fn(&[i32]) + Send + Sync>;

impl JobScope {
    pub fn new(
        job_id: impl Into<String>,
        cancel: Arc<AtomicBool>,
        emit: impl Fn(ProgressEvent) + Send + Sync + 'static,
    ) -> Self {
        Self {
            job_id: job_id.into(),
            cancel,
            emit: Arc::new(emit),
            frame_plan: None,
            frames_done: AtomicI32::new(0),
            total_frames: AtomicI32::new(0),
            last_frame: AtomicI32::new(0),
            progress_pct: AtomicU32::new(0),
            stage: Mutex::new("running".to_string()),
        }
    }

    pub fn with_total_frames(self, total: i32) -> Self {
        self.total_frames.store(total.max(0), Ordering::Relaxed);
        self
    }

    /// Private renderer link only: the author cannot derive the cache
    /// misses from the public request. No frame list in public events.
    pub fn with_frame_plan(mut self, send: impl Fn(&[i32]) + Send + Sync + 'static) -> Self {
        self.frame_plan = Some(Box::new(send));
        self
    }

    pub(crate) fn pending_frames(&self, frames: &[i32]) {
        if let Some(send) = &self.frame_plan {
            send(frames);
        }
    }

    pub fn set_total_frames(&self, total: i32) {
        self.total_frames.store(total.max(0), Ordering::Relaxed);
    }

    pub fn cancel_flag(&self) -> bool {
        self.cancel.load(Ordering::Relaxed)
    }

    /// Record one rendered frame and publish it.
    pub fn record_frame(&self, frame: i32, frames_done: i32, total_frames: i32, progress: f32) {
        self.record_frame_stage(frame, frames_done, total_frames, progress, "render");
    }

    pub fn record_frame_stage(
        &self,
        frame: i32,
        frames_done: i32,
        total_frames: i32,
        progress: f32,
        stage: &str,
    ) {
        self.last_frame.store(frame, Ordering::Relaxed);
        self.record_progress(frames_done, total_frames, progress, stage);
    }

    /// Record arbitrary unit-of-work progress (render frames, bake steps, ...).
    ///
    /// `frames_done`/`total_frames` are reused as a generic done/total counter so
    /// non-render jobs (bakes, scripts, diagnostics) publish the same event shape.
    pub fn record_progress(&self, done: i32, total: i32, progress: f32, stage: &str) {
        self.frames_done.store(done.max(0), Ordering::Relaxed);
        if total > 0 {
            self.total_frames.store(total, Ordering::Relaxed);
        }
        self.progress_pct.store(
            (progress.clamp(0.0, 1.0) * 10_000.0) as u32,
            Ordering::Relaxed,
        );
        self.emit_now(stage);
    }

    /// Publish a coarse lifecycle stage (`running`, `warming`, `cancelling`, ...).
    pub fn emit_stage(&self, stage: &str) {
        *self.stage.lock().unwrap_or_else(|e| e.into_inner()) = stage.to_string();
        self.emit_now(stage);
    }

    pub fn progress(&self) -> f32 {
        self.progress_pct.load(Ordering::Relaxed) as f32 / 10_000.0
    }

    fn emit_now(&self, stage: &str) {
        let event = ProgressEvent {
            job_id: self.job_id.clone(),
            frame: self.last_frame.load(Ordering::Relaxed),
            frames_done: self.frames_done.load(Ordering::Relaxed),
            total_frames: self.total_frames.load(Ordering::Relaxed),
            progress: self.progress(),
            stage: stage.to_string(),
        };
        (self.emit)(event);
    }
}

thread_local! {
    static SCOPES: RefCell<Vec<Arc<JobScope>>> = const { RefCell::new(Vec::new()) };
}

struct ScopePop;

impl Drop for ScopePop {
    fn drop(&mut self) {
        SCOPES.with(|s| {
            s.borrow_mut().pop();
        });
    }
}

/// Run `f` with `scope` installed as the active job context on this thread.
///
/// The scope is popped even if `f` panics, so a failed job cannot leak progress
/// events into the next one.
pub fn with_job_scope<T>(scope: Arc<JobScope>, f: impl FnOnce() -> T) -> T {
    SCOPES.with(|s| s.borrow_mut().push(scope));
    let _pop = ScopePop;
    f()
}

/// The active job scope, if this thread is currently executing a job.
pub fn current_scope() -> Option<Arc<JobScope>> {
    SCOPES.with(|s| s.borrow().last().cloned())
}

/// Id of the job running on this thread, if any.
pub fn current_job_id() -> Option<String> {
    current_scope().map(|s| s.job_id.clone())
}

thread_local! {
    /// Set while a synchronous request runs: true once its client disconnected.
    static REQUEST_GONE: RefCell<Option<Arc<AtomicBool>>> = const { RefCell::new(None) };
    /// Optional caller-owned C11 `_Atomic uint32_t` pointer (guarded by `RwLock` so
    /// a `cancel_check()` closure that outlives the scope sees `0` instead of a
    /// dangling pointer). Zero background polling threads.
    static EXTERNAL_CANCEL: RefCell<Option<Arc<RwLock<usize>>>> = const { RefCell::new(None) };
}

fn read_external_cancel(slot: &RwLock<usize>) -> bool {
    let guard = slot.read().unwrap_or_else(|e| e.into_inner());
    let addr = *guard;
    if addr == 0 {
        return false;
    }
    // SAFETY: `with_external_cancel_ptr` clears `addr` to `0` under the write lock
    // before returning, so while we hold the read lock `addr` points to a live,
    // properly aligned `AtomicU32` (C11 `_Atomic uint32_t`).
    unsafe { (*(addr as *const AtomicU32)).load(Ordering::Acquire) != 0 }
}

/// Run `f` while mirroring cancellation from a caller-owned C11 `_Atomic uint32_t`
/// (`ptr == 0` is a no-op).
///
/// # Safety
/// When `ptr != 0`, it must be a valid, 4-byte-aligned pointer to a C11
/// `_Atomic uint32_t` that remains alive for the entire duration of `f`.
pub unsafe fn with_external_cancel_ptr<T>(ptr: usize, f: impl FnOnce() -> T) -> T {
    if ptr == 0 {
        return f();
    }
    struct Restore {
        active: Arc<RwLock<usize>>,
        prev: Option<Arc<RwLock<usize>>>,
    }
    impl Drop for Restore {
        fn drop(&mut self) {
            *self.active.write().unwrap_or_else(|e| e.into_inner()) = 0;
            EXTERNAL_CANCEL.with(|g| *g.borrow_mut() = self.prev.take());
        }
    }
    let active = Arc::new(RwLock::new(ptr));
    let prev = EXTERNAL_CANCEL.with(|g| g.borrow_mut().replace(Arc::clone(&active)));
    let _restore = Restore { active, prev };
    f()
}

/// Set when the daemon shuts down: whatever runs from then on is cancelled.
static STOPPING: AtomicBool = AtomicBool::new(false);

/// Run `f` (one synchronous request) with `gone`, which the daemon sets when the request's
/// client disconnects: the request is then cancelled as job.cancel cancels a job.
pub fn with_request_cancel<T>(gone: Arc<AtomicBool>, f: impl FnOnce() -> T) -> T {
    struct Restore(Option<Arc<AtomicBool>>);
    impl Drop for Restore {
        fn drop(&mut self) {
            REQUEST_GONE.with(|g| *g.borrow_mut() = self.0.take());
        }
    }
    let _restore = Restore(REQUEST_GONE.with(|g| g.borrow_mut().replace(gone)));
    f()
}

/// True once the client of the synchronous request running on this thread disconnected.
pub fn request_gone() -> bool {
    REQUEST_GONE.with(|g| {
        g.borrow()
            .as_ref()
            .is_some_and(|f| f.load(Ordering::SeqCst))
    }) || EXTERNAL_CANCEL.with(|g| {
        g.borrow()
            .as_ref()
            .is_some_and(|slot| read_external_cancel(slot))
    })
}

/// Cancel whatever runs in this process, now and from now on (session.shutdown).
pub fn stop_all() {
    STOPPING.store(true, Ordering::SeqCst);
    render_cancel_if_ready();
}

/// Clear the process-wide stop flag before starting a fresh in-process daemon session.
pub fn reset_stopping() {
    STOPPING.store(false, Ordering::SeqCst);
}

/// True once [`stop_all`] was called.
pub fn stopping() -> bool {
    STOPPING.load(Ordering::SeqCst)
}

/// True once the command running on this thread is to stop: job.cancel of its job, its
/// client disconnecting, or the daemon shutting down.
pub fn is_cancelled() -> bool {
    (cancellable() && stopping())
        || current_scope().is_some_and(|s| s.cancel_flag())
        || request_gone()
}

/// True when the command running on this thread can be cancelled: a job, or a daemon request.
pub fn cancellable() -> bool {
    current_scope().is_some()
        || REQUEST_GONE.with(|g| g.borrow().is_some())
        || EXTERNAL_CANCEL.with(|g| g.borrow().is_some())
}

/// [`is_cancelled`] of the command running on this thread, for a thread watching it.
pub fn cancel_check() -> impl Fn() -> bool + Send + 'static {
    let job = current_scope().map(|s| Arc::clone(&s.cancel));
    let gone = REQUEST_GONE.with(|g| g.borrow().clone());
    let ext = EXTERNAL_CANCEL.with(|g| g.borrow().clone());
    let in_server = job.is_some() || gone.is_some() || ext.is_some();
    move || {
        (in_server && stopping())
            || job.as_ref().is_some_and(|f| f.load(Ordering::Relaxed))
            || gone.as_ref().is_some_and(|f| f.load(Ordering::SeqCst))
            || ext.as_ref().is_some_and(|slot| read_external_cancel(slot))
    }
}

/// Publish an extra lifecycle stage for the current job (no-op outside a job).
pub fn stage(name: &str) {
    if let Some(scope) = current_scope() {
        scope.emit_stage(name);
    }
}

static ENGINE_READY: AtomicBool = AtomicBool::new(false);

/// The daemon flips this on once its engine is up and off just before it goes down, so a
/// cancel request that arrives after shutdown reaches no renderer.
pub fn set_engine_ready(ready: bool) {
    ENGINE_READY.store(ready, Ordering::SeqCst);
}

pub fn engine_ready() -> bool {
    ENGINE_READY.load(Ordering::SeqCst)
}

type RenderCancel = Arc<dyn Fn() + Send + Sync>;

static RENDER_CANCEL: RwLock<Option<RenderCancel>> = RwLock::new(None);

/// Install what stops the render in flight: the owner of the render worker's connection sets
/// it once. It is called from a cancelling client thread, so it must not block.
pub fn install_render_cancel(cancel: impl Fn() + Send + Sync + 'static) {
    *RENDER_CANCEL.write().unwrap_or_else(|e| e.into_inner()) = Some(Arc::new(cancel));
}

/// Ask the render in flight to stop at its next break check (safe to call from a
/// cancelling client thread). Nothing happens before the engine is ready or without a
/// renderer.
pub fn render_cancel_if_ready() {
    if !engine_ready() {
        return;
    }
    let cancel = RENDER_CANCEL
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .clone();
    if let Some(cancel) = cancel {
        cancel();
    }
}

/// One frame of a render was written: forwards it to the active job, and re-arms
/// cancellation from the thread that reports it. Nothing happens outside a background job
/// or a daemon request.
pub fn render_frame_done(frame: i32, frames_done: i32, total_frames: i32, progress: f32) {
    if !cancellable() {
        return;
    }
    let scope = current_scope();
    if let Some(scope) = &scope {
        scope.record_frame(frame, frames_done, total_frames, progress);
    }
    if is_cancelled() {
        render_cancel_if_ready();
        if let Some(scope) = &scope {
            scope.emit_stage("cancelling");
        }
    }
}
// ---------------------------------------------------------------------------
// Handlers
// ---------------------------------------------------------------------------

fn handle_list(_ctx: &mut CommandContext<'_>, params: &Value) -> Result<Value, CommandError> {
    list_jobs(params)
}

fn handle_status(_ctx: &mut CommandContext<'_>, params: &Value) -> Result<Value, CommandError> {
    status_job(params)
}

fn handle_wait(_ctx: &mut CommandContext<'_>, params: &Value) -> Result<Value, CommandError> {
    wait_job(params)
}

fn handle_cancel(_ctx: &mut CommandContext<'_>, params: &Value) -> Result<Value, CommandError> {
    cancel_job(params)
}

pub fn register(reg: &mut HandlerRegistry) {
    reg.register("job.list", handle_list);
    reg.register("job.status", handle_status);
    reg.register("job.wait", handle_wait);
    reg.register("job.cancel", handle_cancel);
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn job_options_are_split_and_stripped() {
        let (opts, cleaned) = extract_job_options(&json!({
            "frames": [1, 4],
            "background": true,
            "job_name": "shot03"
        }));
        assert!(opts.background);
        assert_eq!(opts.name.as_deref(), Some("shot03"));
        assert_eq!(cleaned, json!({"frames": [1, 4]}));

        let (opts, cleaned) = extract_job_options(&json!({"job_name": "a", "x": 1}));
        assert!(!opts.background);
        // Synchronous calls drop the job keys too, so handlers never see them.
        assert_eq!(cleaned, json!({"x": 1}));
        let (opts, cleaned) = extract_job_options(&json!({"background": false, "x": 1}));
        assert!(!opts.background);
        assert_eq!(cleaned, json!({"x": 1}));
    }

    #[test]
    fn job_scope_publishes_frames_and_cancellation() {
        let events = Arc::new(Mutex::new(Vec::new()));
        let sink = Arc::clone(&events);
        let scope = Arc::new(JobScope::new(
            "job-000001",
            Arc::new(AtomicBool::new(false)),
            move |ev| sink.lock().unwrap().push(ev),
        ));
        with_job_scope(Arc::clone(&scope), || {
            assert_eq!(current_job_id().as_deref(), Some("job-000001"));
            render_frame_done(7, 3, 8, 3.0 / 8.0);
            assert!(!is_cancelled());
            scope.cancel.store(true, Ordering::Relaxed);
            render_frame_done(8, 4, 8, 0.5);
            assert!(is_cancelled());
        });
        assert!(current_scope().is_none());
        assert!(!cancellable());

        let events = events.lock().unwrap();
        assert_eq!(events.len(), 3, "one render event per frame + cancelling");
        assert_eq!(events[0].job_id, "job-000001");
        assert_eq!(events[0].frame, 7);
        assert_eq!(events[0].frames_done, 3);
        assert_eq!(events[0].total_frames, 8);
        assert!((events[0].progress - 0.375).abs() < 1e-4);
        assert_eq!(events[1].stage, "render");
        assert_eq!(events[2].stage, "cancelling");
    }

    #[test]
    fn scope_is_popped_after_a_panic() {
        let scope = Arc::new(JobScope::new(
            "job-000009",
            Arc::new(AtomicBool::new(false)),
            |_| {},
        ));
        let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            with_job_scope(scope, || panic!("job exploded"));
        }));
        assert!(res.is_err());
        assert!(current_scope().is_none());
    }

    #[test]
    fn no_backend_degrades_gracefully() {
        // Unit tests for this crate never install a backend.
        let list = list_jobs(&json!({})).unwrap();
        assert_eq!(list["count"], 0);
        assert_eq!(list["backend"], "none");

        let err = status_job(&json!({})).unwrap_err();
        assert_eq!(err.code, ErrorCode::ValidationError);
        let err = status_job(&json!({"job_id": "job-000001"})).unwrap_err();
        assert_eq!(err.code, ErrorCode::NotFound);
        assert!(err.fix_hint.is_some_and(|hint| !hint.is_empty()));
    }

    #[test]
    fn filter_and_state_helpers() {
        let f = JobFilter::from_params(
            &json!({"state": ["queued", "Failed"], "cmd": "render.sequence", "limit": 5}),
        );
        assert_eq!(
            f.states.as_deref(),
            Some(&["queued".to_string(), "failed".to_string()][..])
        );
        assert_eq!(f.cmd.as_deref(), Some("render.sequence"));
        assert_eq!(f.limit, Some(5));

        let single = JobFilter::from_params(&json!({"state": "queued"}));
        assert_eq!(single.states.as_deref(), Some(&["queued".to_string()][..]));
        // State value aliases normalise.
        let alias = JobFilter::from_params(&json!({"state": "Done"}));
        assert_eq!(
            alias.states.as_deref(),
            Some(&["succeeded".to_string()][..])
        );
        // No filter matches everything; the spec default limit is 50.
        let all = JobFilter::from_params(&json!({}));
        assert!(all.states.is_none());
        assert_eq!(all.limit, Some(50));
        assert_eq!(normalize_state("Done"), "succeeded");
        assert!(is_terminal_state("cancelled"));
        assert!(!is_terminal_state("queued"));
        let d = wait_timeout_from_params(&json!({"timeout_ms": 999_999_999_999u64}));
        assert_eq!(d, Some(Duration::from_millis(MAX_WAIT_MS)));
        assert!(job_id_param(&json!({"id": "job-1"})).is_ok());
        let missing = job_id_param(&json!({})).unwrap_err();
        assert_eq!(missing.code, ErrorCode::ValidationError);
        assert!(
            missing.message.contains("params.job_id"),
            "a missing job id must name its params path: {}",
            missing.message
        );
    }

    #[test]
    fn wait_timeout_honours_timeout_ms() {
        // Without timeout_ms there is no deadline: the wait lasts until the job ends.
        assert_eq!(wait_timeout_from_params(&json!({})), None);
        // timeout_ms is milliseconds, and zero means "poll now".
        assert_eq!(
            wait_timeout_from_params(&json!({"timeout_ms": 120_000})),
            Some(Duration::from_secs(120))
        );
        assert_eq!(
            wait_timeout_from_params(&json!({"timeout_ms": 0})),
            Some(Duration::ZERO)
        );
        // Values are clamped to the spec range (0..=86400000 ms).
        assert_eq!(
            wait_timeout_from_params(&json!({"timeout_ms": 90_000_000})),
            Some(Duration::from_millis(MAX_WAIT_MS))
        );
        assert_eq!(
            wait_timeout_from_params(&json!({"timeout_ms": -5})),
            Some(Duration::ZERO)
        );
    }
}
