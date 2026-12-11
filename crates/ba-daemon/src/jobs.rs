//! FIFO job queue, live progress fan-out and cancellation (RS-15).
//!
//! The daemon's main-thread actor executes exactly one Blender command at a time;
//! this queue decides *which* command runs next and gives clients a thread-safe
//! view of everything queued, running and finished.
//!
//! * `submit` creates a record (state `queued`) and appends it to the queue; jobs run in
//!   submission order.
//! * `take_next` is called only by the actor: it marks the winner
//!   `running` and hands back the record.
//! * `progress_event` updates the record and fans the event out to every
//!   `job.wait` subscriber, so live progress survives a busy actor.
//! * `cancel` is safe from any thread: queued jobs are cancelled in place,
//!   running jobs get a flag the render callback re-checks each frame (plus
//!   `ba_render_cancel` via `render_cancel_if_ready`).
//!
//! `daemon.selftest` exists only as a GPU-free job-pipeline exercise (diagnostics
//! and tests): it sleeps in small steps, publishes progress and honours cancel,
//! exactly like a render would, without touching Blender or the GPU.

use ba_commands::handlers::jobs as cmd_jobs;
use ba_protocol::error::ErrorBody;
use ba_protocol::{CommandError, ErrorCode, ProgressEvent};
use serde_json::{Value, json};
use std::collections::{BTreeMap, VecDeque};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

/// How many progress events are retained per job for `job.wait` backlog replay.
const MAX_EVENTS_PER_JOB: usize = 2048;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum JobState {
    Queued,
    Running,
    Succeeded,
    Failed,
    Cancelled,
}

impl JobState {
    pub fn as_str(self) -> &'static str {
        match self {
            JobState::Queued => "queued",
            JobState::Running => "running",
            JobState::Succeeded => "succeeded",
            JobState::Failed => "failed",
            JobState::Cancelled => "cancelled",
        }
    }

    pub fn is_terminal(self) -> bool {
        matches!(
            self,
            JobState::Succeeded | JobState::Failed | JobState::Cancelled
        )
    }

    pub fn parse(raw: &str) -> Option<Self> {
        match cmd_jobs::normalize_state(raw).as_str() {
            "queued" => Some(JobState::Queued),
            "running" => Some(JobState::Running),
            "succeeded" => Some(JobState::Succeeded),
            "failed" => Some(JobState::Failed),
            "cancelled" | "canceled" => Some(JobState::Cancelled),
            _ => None,
        }
    }
}

/// What a job will execute once the actor picks it up.
#[derive(Debug, Clone)]
pub enum JobKind {
    /// Any registered command, admitted as it was submitted and run exactly like a synchronous
    /// request.
    Command(ba_commands::Admitted),
    /// `daemon.selftest`: CPU-only, stepwise job used to exercise the queue.
    SelfTest { steps: i32, step_ms: u64 },
}

impl JobKind {
    pub fn label(&self) -> &'static str {
        match self {
            JobKind::Command(_) => "command",
            JobKind::SelfTest { .. } => "selftest",
        }
    }
}

/// A queued job as submitted by a client.
#[derive(Debug, Clone)]
pub struct NewJob {
    pub cmd: String,
    pub name: Option<String>,
    pub params: Value,
    pub kind: JobKind,
    pub session_id: String,
    /// Optional total for progress views before the first event arrives.
    pub total_frames: i32,
}

#[derive(Debug, Clone)]
pub struct JobRecord {
    pub id: String,
    pub seq: u64,
    pub name: String,
    pub cmd: String,
    pub session_id: String,
    pub state: JobState,
    pub params: Value,
    pub kind: JobKind,
    pub created_at: f64,
    pub started_at: Option<f64>,
    pub finished_at: Option<f64>,
    pub progress: f32,
    pub frames_done: i32,
    pub total_frames: i32,
    pub last_frame: i32,
    pub stage: String,
    pub cancel_requested: bool,
    pub total_ms: Option<f64>,
    pub result: Option<Value>,
    pub error: Option<ErrorBody>,
    pub events: Vec<ProgressEvent>,
}

impl JobRecord {
    pub fn is_terminal(&self) -> bool {
        self.state.is_terminal()
    }
}

/// Terminal transition applied by the actor when a job ends.
#[derive(Debug, Clone)]
pub enum JobOutcome {
    Succeeded(Value),
    Failed(ErrorBody),
    Cancelled(String),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CancelInfo {
    pub was_queued: bool,
    pub was_running: bool,
    pub already_terminal: bool,
}

struct Subscriber {
    job_id: Option<String>,
    tx: Sender<ProgressEvent>,
}

struct Inner {
    jobs: BTreeMap<String, JobRecord>,
    order: Vec<String>,
    /// Queued job ids in submission order.
    pending: VecDeque<String>,
    next_id: u64,
    next_seq: u64,
    cancel_flags: BTreeMap<String, Arc<AtomicBool>>,
    subscribers: Vec<Subscriber>,
}

pub struct JobQueue {
    inner: Mutex<Inner>,
    changed: Condvar,
    cap: usize,
}

fn now_secs() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs_f64())
        .unwrap_or(0.0)
}

fn round3(value: f64) -> f64 {
    (value * 1000.0).round() / 1000.0
}

fn not_found(job_id: &str) -> CommandError {
    CommandError::new(ErrorCode::NotFound, format!("Unknown job '{}'", job_id))
        .with_hint("Call job.list to see queued, running and finished jobs.")
        .with_details(json!({ "job_id": job_id }))
}

impl JobQueue {
    pub fn new(cap: usize) -> Self {
        Self {
            inner: Mutex::new(Inner {
                jobs: BTreeMap::new(),
                order: Vec::new(),
                pending: VecDeque::new(),
                next_id: 0,
                next_seq: 0,
                cancel_flags: BTreeMap::new(),
                subscribers: Vec::new(),
            }),
            changed: Condvar::new(),
            cap: cap.max(8),
        }
    }

    fn lock(&self) -> MutexGuard<'_, Inner> {
        self.inner.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Queue a job and return its record. Wakes the actor through the returned
    /// id; the caller sends `ActorMsg::Wake`.
    pub fn submit(&self, job: NewJob) -> JobRecord {
        let mut g = self.lock();
        g.next_id += 1;
        g.next_seq += 1;
        let id = format!("job-{:06}", g.next_id);
        let seq = g.next_seq;
        let record = JobRecord {
            id: id.clone(),
            seq,
            name: job.name.unwrap_or_else(|| job.cmd.clone()),
            cmd: job.cmd.clone(),
            session_id: job.session_id,
            state: JobState::Queued,
            params: job.params,
            kind: job.kind,
            created_at: now_secs(),
            started_at: None,
            finished_at: None,
            progress: 0.0,
            frames_done: 0,
            total_frames: job.total_frames.max(0),
            last_frame: 0,
            stage: "queued".to_string(),
            cancel_requested: false,
            total_ms: None,
            result: None,
            error: None,
            events: Vec::new(),
        };
        g.jobs.insert(id.clone(), record.clone());
        g.order.push(id.clone());
        g.pending.push_back(id.clone());
        g.cancel_flags
            .insert(id.clone(), Arc::new(AtomicBool::new(false)));
        let event = ProgressEvent {
            job_id: id.clone(),
            frame: 0,
            frames_done: 0,
            total_frames: record.total_frames,
            progress: 0.0,
            stage: "queued".to_string(),
        };
        Self::push_locked(&mut g, &event);
        self.trim(&mut g);
        drop(g);
        self.changed.notify_all();
        record
    }

    fn push_locked(g: &mut Inner, event: &ProgressEvent) {
        if let Some(job) = g.jobs.get_mut(&event.job_id) {
            job.progress = event.progress.clamp(0.0, 1.0);
            job.frames_done = event.frames_done;
            if event.total_frames > 0 {
                job.total_frames = event.total_frames;
            }
            job.last_frame = event.frame;
            job.stage = event.stage.clone();
            job.events.push(event.clone());
            if job.events.len() > MAX_EVENTS_PER_JOB {
                let excess = job.events.len() - MAX_EVENTS_PER_JOB;
                job.events.drain(0..excess);
            }
        }
        g.subscribers.retain_mut(|sub| {
            let interested = sub
                .job_id
                .as_deref()
                .map(|id| id == event.job_id)
                .unwrap_or(true);
            !interested || sub.tx.send(event.clone()).is_ok()
        });
    }

    /// Next job for the actor, or `None` when the queue is empty. Cancelled queued
    /// jobs are skipped.
    pub fn take_next(&self) -> Option<JobRecord> {
        loop {
            let job_id = {
                let mut g = self.lock();
                g.pending.pop_front()?
            };
            let mut g = self.lock();
            let Some(job) = g.jobs.get_mut(&job_id) else {
                continue;
            };
            if job.state != JobState::Queued {
                continue;
            }
            job.state = JobState::Running;
            job.started_at = Some(now_secs());
            job.stage = "running".to_string();
            let record = job.clone();
            let event = ProgressEvent {
                job_id: job_id.clone(),
                frame: 0,
                frames_done: 0,
                total_frames: record.total_frames,
                progress: 0.0,
                stage: "running".to_string(),
            };
            Self::push_locked(&mut g, &event);
            drop(g);
            self.changed.notify_all();
            return Some(record);
        }
    }

    /// Publish a progress event for a job (called from the job's execution scope).
    pub fn progress_event(&self, event: ProgressEvent) {
        let mut g = self.lock();
        Self::push_locked(&mut g, &event);
        drop(g);
        self.changed.notify_all();
    }

    pub fn cancel_flag(&self, job_id: &str) -> Option<Arc<AtomicBool>> {
        self.lock().cancel_flags.get(job_id).cloned()
    }

    pub fn is_cancel_requested(&self, job_id: &str) -> bool {
        let g = self.lock();
        let in_record = g
            .jobs
            .get(job_id)
            .map(|job| job.cancel_requested)
            .unwrap_or(false);
        in_record
            || g.cancel_flags
                .get(job_id)
                .map(|flag| flag.load(Ordering::SeqCst))
                .unwrap_or(false)
    }

    /// Cancel a queued or running job. Idempotent for finished jobs.
    pub fn cancel(&self, job_id: &str) -> Result<(Value, CancelInfo), CommandError> {
        let mut g = self.lock();
        let Some(job) = g.jobs.get_mut(job_id) else {
            return Err(not_found(job_id));
        };
        let mut info = CancelInfo {
            was_queued: false,
            was_running: false,
            already_terminal: false,
        };
        match job.state {
            JobState::Queued => {
                job.state = JobState::Cancelled;
                job.cancel_requested = true;
                job.stage = "cancelled".to_string();
                job.finished_at = Some(now_secs());
                job.total_ms = Some(round3(
                    (job.finished_at.unwrap_or(0.0) - job.created_at) * 1000.0,
                ));
                job.error = Some(ErrorBody {
                    code: ErrorCode::JobCancelled,
                    message: "Cancelled before it started running".to_string(),
                    fix_hint: Some("Submit it again if the work is still needed.".to_string()),
                    details: Some(json!({"job_id": job_id})),
                });
                info.was_queued = true;
            }
            JobState::Running => {
                job.cancel_requested = true;
                job.stage = "cancelling".to_string();
                info.was_running = true;
            }
            _ => info.already_terminal = true,
        }
        if let Some(flag) = g.cancel_flags.get(job_id) {
            flag.store(true, Ordering::SeqCst);
        }
        let terminal_event = info.was_queued.then(|| {
            let job = g.jobs.get(job_id).expect("job exists");
            ProgressEvent {
                job_id: job_id.to_string(),
                frame: job.last_frame,
                frames_done: job.frames_done,
                total_frames: job.total_frames,
                progress: job.progress,
                stage: "cancelled".to_string(),
            }
        });
        if let Some(event) = terminal_event {
            Self::push_locked(&mut g, &event);
        }
        let view = g
            .jobs
            .get(job_id)
            .map(|job| job_view(job, true, queue_position(&g, job)))
            .unwrap_or(Value::Null);
        if info.was_queued {
            // A queued cancel is terminal, so retention applies here too
            // (submit and finish trim; cancelling must not leak finished records).
            self.trim(&mut g);
        }
        drop(g);
        self.changed.notify_all();
        Ok((view, info))
    }

    /// Apply the actor's terminal outcome.
    pub fn finish(&self, job_id: &str, outcome: JobOutcome) {
        let mut g = self.lock();
        let Some(job) = g.jobs.get_mut(job_id) else {
            return;
        };
        if job.state.is_terminal() {
            return;
        }
        job.finished_at = Some(now_secs());
        job.total_ms = Some(round3(
            (job.finished_at.unwrap_or(0.0) - job.started_at.unwrap_or(job.created_at)) * 1000.0,
        ));
        let (stage, progress) = match &outcome {
            JobOutcome::Succeeded(value) => {
                job.state = JobState::Succeeded;
                job.stage = "succeeded".to_string();
                job.progress = 1.0;
                job.result = Some(value.clone());
                ("succeeded", 1.0_f32)
            }
            JobOutcome::Failed(error) => {
                job.state = JobState::Failed;
                job.stage = "failed".to_string();
                job.progress = job.progress.clamp(0.0, 0.99);
                job.error = Some(error.clone());
                ("failed", job.progress)
            }
            JobOutcome::Cancelled(message) => {
                job.state = JobState::Cancelled;
                job.stage = "cancelled".to_string();
                job.cancel_requested = true;
                job.progress = job.progress.clamp(0.0, 0.99);
                job.error = Some(ErrorBody {
                    code: ErrorCode::JobCancelled,
                    message: message.clone(),
                    fix_hint: Some("Submit the job again if the work is still needed.".to_string()),
                    details: Some(json!({"job_id": job_id})),
                });
                ("cancelled", job.progress)
            }
        };
        let event = ProgressEvent {
            job_id: job_id.to_string(),
            frame: job.last_frame,
            frames_done: job.frames_done,
            total_frames: job.total_frames,
            progress,
            stage: stage.to_string(),
        };
        g.cancel_flags.remove(job_id);
        Self::push_locked(&mut g, &event);
        self.trim(&mut g);
        drop(g);
        self.changed.notify_all();
    }

    pub fn status(&self, job_id: &str) -> Result<Value, CommandError> {
        let g = self.lock();
        let job = g.jobs.get(job_id).ok_or_else(|| not_found(job_id))?;
        Ok(job_view(job, true, queue_position(&g, job)))
    }

    pub fn list(&self, filter: &cmd_jobs::JobFilter) -> Result<Value, CommandError> {
        let g = self.lock();
        let wanted_states = filter.states.as_ref().map(|states| {
            states
                .iter()
                .map(|state| cmd_jobs::normalize_state(state))
                .collect::<Vec<_>>()
        });
        let mut jobs: Vec<Value> = Vec::new();
        let mut matched = 0usize;
        for id in g.order.iter().rev() {
            let Some(job) = g.jobs.get(id) else {
                continue;
            };
            if let Some(states) = wanted_states.as_deref()
                && !states.iter().any(|state| state == job.state.as_str())
            {
                continue;
            }
            if let Some(cmd) = filter.cmd.as_deref()
                && job.cmd != cmd
            {
                continue;
            }
            matched += 1;
            if let Some(limit) = filter.limit
                && jobs.len() >= limit
            {
                continue;
            }
            jobs.push(job_view(job, false, queue_position(&g, job)));
        }
        let queued = g
            .jobs
            .values()
            .filter(|job| job.state == JobState::Queued)
            .count();
        let running = g
            .jobs
            .values()
            .filter(|job| job.state == JobState::Running)
            .count();
        Ok(json!({
            "jobs": jobs,
            "count": jobs.len(),
            "matched": matched,
            "total": g.jobs.len(),
            "queued": queued,
            "running": running,
            "backend": "ba-daemon",
        }))
    }

    /// Block until the job is terminal or `timeout` elapses (condvar, no polling).
    pub fn wait(&self, job_id: &str, timeout: Duration) -> Result<Value, CommandError> {
        let started = Instant::now();
        let deadline = started.checked_add(timeout).unwrap_or(started);
        let mut g = self.lock();
        loop {
            let Some(job) = g.jobs.get(job_id) else {
                return Err(not_found(job_id));
            };
            if job.state.is_terminal() {
                let mut view = job_view(job, true, None);
                if let Some(obj) = view.as_object_mut() {
                    obj.insert("timed_out".to_string(), json!(false));
                }
                return Ok(view);
            }
            let now = Instant::now();
            if now >= deadline {
                let mut view = job_view(job, true, queue_position(&g, job));
                if let Some(obj) = view.as_object_mut() {
                    obj.insert("timed_out".to_string(), json!(true));
                    obj.insert(
                        "hint".to_string(),
                        json!("Job still running; call job.wait again (job.status only for a one-off peek)."),
                    );
                }
                return Ok(view);
            }
            let (guard, _) = self
                .changed
                .wait_timeout(g, deadline.saturating_duration_since(now))
                .unwrap_or_else(|e| e.into_inner());
            g = guard;
        }
    }

    pub fn subscribe(&self, job_id: &str) -> Option<(Vec<ProgressEvent>, Receiver<ProgressEvent>)> {
        let mut g = self.lock();
        let backlog = g.jobs.get(job_id)?.events.clone();
        let (tx, rx) = mpsc::channel();
        g.subscribers.push(Subscriber {
            job_id: Some(job_id.to_string()),
            tx,
        });
        Some((backlog, rx))
    }

    /// Request cancellation of every running job (session.shutdown).
    pub fn cancel_running(&self) {
        let running: Vec<String> = self
            .lock()
            .jobs
            .values()
            .filter(|job| job.state == JobState::Running)
            .map(|job| job.id.clone())
            .collect();
        for job_id in running {
            let _ = self.cancel(&job_id);
        }
    }

    pub fn pending(&self) -> usize {
        self.lock()
            .jobs
            .values()
            .filter(|job| job.state == JobState::Queued)
            .count()
    }

    /// The running job as session.ping reports it: {command, job_id, stage}.
    pub fn running_job(&self) -> Option<Value> {
        self.lock()
            .jobs
            .values()
            .find(|job| job.state == JobState::Running)
            .map(|job| json!({"command": job.cmd, "job_id": job.id, "stage": job.stage}))
    }

    pub fn running(&self) -> usize {
        self.lock()
            .jobs
            .values()
            .filter(|job| job.state == JobState::Running)
            .count()
    }

    fn trim(&self, g: &mut Inner) {
        while g.jobs.len() > self.cap {
            let victim = g
                .order
                .iter()
                .find(|id| {
                    g.jobs
                        .get(*id)
                        .map(|job| job.state.is_terminal())
                        .unwrap_or(false)
                })
                .cloned();
            let Some(id) = victim else {
                break;
            };
            g.order.retain(|existing| existing != &id);
            g.jobs.remove(&id);
            g.cancel_flags.remove(&id);
        }
    }
}

fn queue_position(g: &Inner, job: &JobRecord) -> Option<usize> {
    if job.state != JobState::Queued {
        return None;
    }
    let ahead = g
        .jobs
        .values()
        .filter(|other| other.state == JobState::Queued && other.seq < job.seq)
        .count();
    Some(ahead)
}

fn job_view(job: &JobRecord, detailed: bool, position: Option<usize>) -> Value {
    let duration_ms = job.total_ms.unwrap_or_else(|| match job.started_at {
        Some(started) => round3((now_secs() - started) * 1000.0),
        None => 0.0,
    });
    let queued_ms = match (job.started_at, job.created_at) {
        (Some(started), created) => round3((started - created) * 1000.0),
        (None, created) => round3((now_secs() - created) * 1000.0),
    };
    let mut view = json!({
        "job_id": job.id,
        "name": job.name,
        "cmd": job.cmd,
        "kind": job.kind.label(),
        "state": job.state.as_str(),
        "queue_position": position,
        "progress": round3(job.progress as f64),
        "frames_done": job.frames_done,
        "total_frames": job.total_frames,
        "frame": job.last_frame,
        "stage": job.stage,
        "cancel_requested": job.cancel_requested,
        "session_id": job.session_id,
        "created_at": round3(job.created_at),
        "started_at": job.started_at.map(round3),
        "finished_at": job.finished_at.map(round3),
        "elapsed_ms": duration_ms,
        "queued_ms": queued_ms,
    });
    // The running job's GPU wait (only one runs per daemon): its place in the queue and holders.
    if job.state == JobState::Running
        && job.stage == "gpu_wait"
        && let (Some(queue), Some(obj)) =
            (ba_commands::handlers::gpu::waiting(), view.as_object_mut())
    {
        obj.insert("gpu_queue".to_string(), queue);
    }
    if detailed && let Some(obj) = view.as_object_mut() {
        obj.insert("params".to_string(), job.params.clone());
        obj.insert(
            "result".to_string(),
            job.result.clone().unwrap_or(Value::Null),
        );
        obj.insert(
            "error".to_string(),
            match &job.error {
                Some(error) => json!(error),
                None => Value::Null,
            },
        );
    }
    view
}

/// `JobBackend` implementation backed by this daemon's queue.
pub struct DaemonBackend {
    queue: Arc<JobQueue>,
}

impl DaemonBackend {
    pub fn new(queue: Arc<JobQueue>) -> Self {
        Self { queue }
    }
}

impl cmd_jobs::JobBackend for DaemonBackend {
    fn list(&self, filter: &cmd_jobs::JobFilter) -> Result<Value, CommandError> {
        self.queue.list(filter)
    }

    fn status(&self, job_id: &str) -> Result<Value, CommandError> {
        self.queue.status(job_id)
    }

    fn wait(&self, job_id: &str, timeout: Duration) -> Result<Value, CommandError> {
        self.queue.wait(job_id, timeout)
    }

    fn cancel(&self, job_id: &str) -> Result<Value, CommandError> {
        let (view, info) = self.queue.cancel(job_id)?;
        if info.was_running {
            // Cross-thread break flag; the render callback re-arms it each frame.
            cmd_jobs::render_cancel_if_ready();
        }
        // The documented job.cancel result: whether a stop was requested now and
        // the state immediately after the request. Terminal jobs report
        // cancelled=false and keep their existing state.
        Ok(json!({
            "job_id": job_id,
            "cancelled": info.was_queued || info.was_running,
            "state": view.get("state").cloned().unwrap_or(Value::Null),
        }))
    }

    fn subscribe(&self, job_id: &str) -> Option<(Vec<ProgressEvent>, Receiver<ProgressEvent>)> {
        self.queue.subscribe(job_id)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn new_job(cmd: &str) -> NewJob {
        NewJob {
            cmd: cmd.to_string(),
            name: None,
            params: json!({}),
            kind: JobKind::SelfTest {
                steps: 3,
                step_ms: 1,
            },
            session_id: "test".to_string(),
            total_frames: 3,
        }
    }

    #[test]
    fn submission_order() {
        let queue = JobQueue::new(32);
        let jobs: Vec<JobRecord> = ["a", "b", "c"].map(|c| queue.submit(new_job(c))).into();
        for job in &jobs {
            assert_eq!(queue.take_next().unwrap().id, job.id);
        }
        assert!(queue.take_next().is_none());
        assert_eq!(queue.pending(), 0);
    }

    #[test]
    fn cancel_queued_job_never_runs() {
        let queue = JobQueue::new(32);
        let first = queue.submit(new_job("first"));
        let second = queue.submit(new_job("second"));

        let (view, info) = queue.cancel(&second.id).unwrap();
        assert!(info.was_queued);
        assert_eq!(view["state"], "cancelled");
        assert_eq!(view["progress"], 0.0);

        assert_eq!(queue.take_next().unwrap().id, first.id);
        assert!(
            queue.take_next().is_none(),
            "cancelled job must not be taken"
        );
        let status = queue.status(&second.id).unwrap();
        assert_eq!(status["state"], "cancelled");
        assert_eq!(queue.pending(), 0);
    }

    #[test]
    fn cancel_running_sets_flag_and_finishes_cancelled() {
        let queue = JobQueue::new(32);
        let job = queue.submit(new_job("running"));
        let running = queue.take_next().unwrap();
        assert_eq!(running.state, JobState::Running);
        assert_eq!(queue.running(), 1);

        let flag = queue.cancel_flag(&job.id).unwrap();
        assert!(!flag.load(Ordering::SeqCst));
        let (view, info) = queue.cancel(&job.id).unwrap();
        assert!(info.was_running);
        assert!(flag.load(Ordering::SeqCst));
        assert_eq!(view["state"], "running");
        assert_eq!(view["stage"], "cancelling");
        assert!(queue.is_cancel_requested(&job.id));

        queue.finish(&job.id, JobOutcome::Cancelled("client cancel".into()));
        let status = queue.status(&job.id).unwrap();
        assert_eq!(status["state"], "cancelled");
        assert_eq!(status["error"]["code"], "JOB_CANCELLED");
        assert_eq!(queue.running(), 0);

        // Cancelling again is a harmless no-op.
        let (_, info) = queue.cancel(&job.id).unwrap();
        assert!(info.already_terminal);
    }

    #[test]
    fn progress_updates_record_and_streams_to_waiters() {
        let queue = Arc::new(JobQueue::new(32));
        let job = queue.submit(new_job("render.sequence"));
        let (backlog, rx) = queue.subscribe(&job.id).unwrap();
        assert_eq!(backlog.len(), 1, "queued event is replayed");

        queue.take_next().unwrap();
        queue.progress_event(ProgressEvent {
            job_id: job.id.clone(),
            frame: 12,
            frames_done: 5,
            total_frames: 10,
            progress: 0.5,
            stage: "render".to_string(),
        });

        let status = queue.status(&job.id).unwrap();
        assert_eq!(status["frames_done"], 5);
        assert_eq!(status["total_frames"], 10);
        assert_eq!(status["frame"], 12);
        assert!((status["progress"].as_f64().unwrap() - 0.5).abs() < 1e-3);

        let first = rx.recv_timeout(Duration::from_secs(1)).unwrap();
        assert_eq!(first.stage, "running");
        let second = rx.recv_timeout(Duration::from_secs(1)).unwrap();
        assert_eq!(second.stage, "render");
        assert_eq!(second.frames_done, 5);
    }

    #[test]
    fn wait_wakes_on_terminal_and_times_out() {
        let queue = Arc::new(JobQueue::new(32));
        let job = queue.submit(new_job("render.frame"));
        let timed = queue.wait(&job.id, Duration::from_millis(20)).unwrap();
        assert_eq!(timed["timed_out"], true);
        assert_eq!(timed["state"], "queued");

        queue.take_next().unwrap();
        let queue_for_thread = Arc::clone(&queue);
        let id = job.id.clone();
        let worker = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(20));
            queue_for_thread.finish(&id, JobOutcome::Succeeded(json!({"frames_rendered": 2})));
        });
        let done = queue.wait(&job.id, Duration::from_secs(2)).unwrap();
        worker.join().unwrap();
        assert_eq!(done["state"], "succeeded");
        assert_eq!(done["progress"], 1.0);
        assert_eq!(done["result"]["frames_rendered"], 2);
        assert!(queue.wait("job-nope", Duration::from_millis(1)).is_err());
    }

    #[test]
    fn list_filters_limits_and_orders_newest_first() {
        let queue = JobQueue::new(64);
        let a = queue.submit(new_job("render.sequence"));
        let b = queue.submit(NewJob {
            cmd: "bake.physics".to_string(),
            ..new_job("bake.physics")
        });
        let finished = queue.submit(new_job("render.frame"));
        for _ in 0..3 {
            let job = queue.take_next().expect("queued job");
            queue.finish(&job.id, JobOutcome::Succeeded(json!({})));
        }

        let all = queue.list(&cmd_jobs::JobFilter::default()).unwrap();
        assert_eq!(all["total"], 3);
        assert_eq!(all["jobs"][0]["job_id"], finished.id, "newest first");

        let only_render = queue
            .list(&cmd_jobs::JobFilter {
                cmd: Some("render.sequence".to_string()),
                ..Default::default()
            })
            .unwrap();
        assert_eq!(only_render["count"], 1);
        assert_eq!(only_render["jobs"][0]["job_id"], a.id);

        let done = queue
            .list(&cmd_jobs::JobFilter {
                states: Some(vec!["done".to_string()]),
                ..Default::default()
            })
            .unwrap();
        assert_eq!(done["count"], 3);

        let limited = queue
            .list(&cmd_jobs::JobFilter {
                limit: Some(1),
                ..Default::default()
            })
            .unwrap();
        assert_eq!(limited["count"], 1);
        assert_eq!(limited["matched"], 3);
        assert_eq!(b.cmd, "bake.physics");
    }

    #[test]
    fn list_honours_status_and_state_filters_string_and_array() {
        let queue = JobQueue::new(64);
        let running = queue.submit(new_job("render.frame"));
        queue.take_next().expect("take running job");
        let succeeded = queue.submit(new_job("render.frame"));
        let taken = queue.take_next().expect("take succeeded job");
        assert_eq!(taken.id, succeeded.id);
        queue.finish(&succeeded.id, JobOutcome::Succeeded(json!({})));
        let cancelled = queue.submit(new_job("render.frame"));
        queue.cancel(&cancelled.id).unwrap();
        let queued = queue.submit(new_job("render.frame"));

        // String form, as in the spec's "state": "running" example.
        let filter = cmd_jobs::JobFilter::from_params(&json!({"state": "queued"}));
        let list = queue.list(&filter).unwrap();
        assert_eq!(list["count"], 1, "status string must filter: {list}");
        assert_eq!(list["jobs"][0]["job_id"], queued.id);

        // Array form, as in the spec's own {"state": ["queued", "failed"]} example.
        let filter = cmd_jobs::JobFilter::from_params(&json!({"state": ["queued", "cancelled"]}));
        let list = queue.list(&filter).unwrap();
        assert_eq!(list["count"], 2, "status array must filter: {list}");
        let ids: Vec<&str> = list["jobs"]
            .as_array()
            .unwrap()
            .iter()
            .map(|job| job["job_id"].as_str().unwrap())
            .collect();
        assert!(ids.contains(&queued.id.as_str()));
        assert!(ids.contains(&cancelled.id.as_str()));
        assert!(!ids.contains(&running.id.as_str()));
        assert_eq!(list["total"], 4, "filtering must not hide the total");

        // Value aliases normalise, array form included.
        let filter = cmd_jobs::JobFilter::from_params(&json!({"state": ["running", "Succeeded"]}));
        let list = queue.list(&filter).unwrap();
        assert_eq!(list["count"], 2, "state list must filter: {list}");
        let ids: Vec<&str> = list["jobs"]
            .as_array()
            .unwrap()
            .iter()
            .map(|job| job["job_id"].as_str().unwrap())
            .collect();
        assert!(ids.contains(&running.id.as_str()));
        assert!(ids.contains(&succeeded.id.as_str()));

        // No matching status -> empty list, not the whole queue.
        let filter = cmd_jobs::JobFilter::from_params(&json!({"state": "failed"}));
        let list = queue.list(&filter).unwrap();
        assert_eq!(list["count"], 0, "no match must be empty: {list}");
        assert_eq!(list["matched"], 0);
        assert!(list["jobs"].as_array().unwrap().is_empty());
    }

    #[test]
    fn finished_jobs_are_trimmed_to_capacity() {
        let queue = JobQueue::new(8);
        for _ in 0..20 {
            let job = queue.submit(new_job("render.frame"));
            queue.take_next();
            queue.finish(&job.id, JobOutcome::Succeeded(json!({})));
        }
        let list = queue.list(&cmd_jobs::JobFilter::default()).unwrap();
        assert!(list["total"].as_u64().unwrap() <= 8);
        assert_eq!(list["running"], 0);
        assert_eq!(list["queued"], 0);
    }

    #[test]
    fn cancelling_queued_jobs_keeps_finished_records_within_capacity() {
        let queue = JobQueue::new(8);
        let jobs: Vec<_> = (0..14)
            .map(|_| queue.submit(new_job("render.frame")))
            .collect();

        // Every record is still queued (active), so submit alone cannot trim.
        for job in jobs.iter().take(9) {
            let (view, info) = queue.cancel(&job.id).unwrap();
            assert!(info.was_queued);
            assert_eq!(view["state"], "cancelled");
        }

        let list = queue.list(&cmd_jobs::JobFilter::default()).unwrap();
        assert!(
            list["total"].as_u64().unwrap() <= 8,
            "cancelling queued jobs must keep finished records within the cap, total is {}",
            list["total"]
        );
        let cancelled = queue
            .list(&cmd_jobs::JobFilter {
                states: Some(vec!["cancelled".to_string()]),
                ..Default::default()
            })
            .unwrap();
        assert!(cancelled["count"].as_u64().unwrap() <= 8);
        // Trimming never evicts an active job.
        assert_eq!(list["queued"], 5);
    }

    #[test]
    fn failed_jobs_keep_the_error_and_do_not_reach_full_progress() {
        let queue = JobQueue::new(32);
        let job = queue.submit(new_job("render.frame"));
        queue.take_next();
        queue.progress_event(ProgressEvent {
            job_id: job.id.clone(),
            frame: 1,
            frames_done: 1,
            total_frames: 4,
            progress: 0.25,
            stage: "render".to_string(),
        });
        queue.finish(
            &job.id,
            JobOutcome::Failed(ErrorBody {
                code: ErrorCode::BlenderError,
                message: "boom".to_string(),
                fix_hint: None,
                details: None,
            }),
        );
        let view = queue.status(&job.id).unwrap();
        assert_eq!(view["state"], "failed");
        assert_eq!(view["error"]["message"], "boom");
        assert!(view["progress"].as_f64().unwrap() < 1.0);
        assert!(queue.status("job-999999").is_err());
    }
}
