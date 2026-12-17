//! P-JOB: the daemon's FIFO job queue (`ba_daemon::JobQueue`) under a generated sequence
//! of queue operations, checked after every operation against a small independent reference.
//!
//! Covered properties (see tear/PROPERTIES.md):
//!
//! * **P-JOB-1** `take_next` order is submission order (FIFO) for any interleaving of submits
//!   and takes (and `status.queue_position` is that same rank).
//! * **P-JOB-2** Cancel: a queued job becomes terminal `cancelled`, is never taken, and reports
//!   `was_queued`; a running job only gets its cancel flag (`was_running`, state stays running,
//!   stage "cancelling") and a later `finish` applies the actor's own outcome (a job that
//!   ignored the flag can still succeed); a terminal job is left untouched (`already_terminal`,
//!   the existing status returned — the job.cancel spec: "Terminal jobs are left untouched");
//!   an unknown id is a structured NOT_FOUND and changes nothing.
//! * **P-JOB-3** States move only queued->running->{succeeded,failed,cancelled} and
//!   queued->cancelled; terminal states are sticky (a later cancel or finish changes nothing);
//!   `pending()`/`running()` agree with the records and the timestamps match the phase.
//! * **P-JOB-4** Retention keeps at most the effective cap (`JobQueue::new(cap)` floors the cap
//!   at 8, as the daemon's --max-jobs does) records, always keeps every active job, drops only
//!   terminal jobs, and drops the oldest terminal (submission order — the order job.list
//!   truncates) first.
//!
//! The reference is a submission-ordered list with a state per job. The queue's ordering
//! (sequence, insertion order) is the thing under test, so the reference recomputes
//! it from the operations instead of copying any queue-internal structure. After every
//! operation the test also compares the queue's observed states with the previous observation,
//! so an illegal transition is caught even if the reference happened to predict the same wrong
//! end state.
//!
//! Two properties: `p_job_queue_model` (P-JOB-1..4, small caps so retention is exercised) and
//! `p_job_queue_order_cancel_transitions` (P-JOB-1..3 with a cap no scenario reaches, so those
//! stay checked on their own while a retention failure is open).
//!
//! No threads: `take_next` is called directly (the actor is not involved) and `finish` is
//! called only for jobs this test took, exactly as the actor would.

use ba_commands::handlers::jobs::JobFilter;
use ba_daemon::{JobKind, JobOutcome, JobQueue, JobState, NewJob};
use ba_protocol::{ErrorBody, ErrorCode};
use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet};
use std::sync::atomic::Ordering;
use tear_pbt::prelude::*;

// --- reference model ---------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum MState {
    Queued,
    Running,
    Succeeded,
    Failed,
    Cancelled,
}

impl MState {
    fn of(state: JobState) -> Self {
        match state {
            JobState::Queued => Self::Queued,
            JobState::Running => Self::Running,
            JobState::Succeeded => Self::Succeeded,
            JobState::Failed => Self::Failed,
            JobState::Cancelled => Self::Cancelled,
        }
    }

    fn is_terminal(self) -> bool {
        matches!(self, Self::Succeeded | Self::Failed | Self::Cancelled)
    }

    fn as_str(self) -> &'static str {
        match self {
            Self::Queued => "queued",
            Self::Running => "running",
            Self::Succeeded => "succeeded",
            Self::Failed => "failed",
            Self::Cancelled => "cancelled",
        }
    }

    /// P-JOB-3: the only state changes the queue may ever make.
    fn allowed_next(self, next: Self) -> bool {
        matches!(
            (self, next),
            (Self::Queued, Self::Running)
                | (Self::Queued, Self::Cancelled)
                | (Self::Running, Self::Succeeded)
                | (Self::Running, Self::Failed)
                | (Self::Running, Self::Cancelled)
        )
    }
}

#[derive(Clone, Debug)]
struct MJob {
    id: String,
    seq: u64,
    cmd: &'static str,
    params: Value,
    state: MState,
    /// Whether the actor ever took it (a queued cancel never starts the job).
    started: bool,
    cancel_requested: bool,
}

struct Model {
    /// Effective retention cap (`JobQueue::new` floors it at 8).
    cap: usize,
    /// Every record the queue is expected to still hold, in submission order.
    jobs: Vec<MJob>,
    /// Ids retention dropped, which the queue must no longer resolve.
    dropped: Vec<String>,
    next_seq: u64,
}

impl Model {
    fn new(cap: usize) -> Self {
        Self {
            cap: cap.max(8),
            jobs: Vec::new(),
            dropped: Vec::new(),
            next_seq: 0,
        }
    }

    fn queued_count(&self) -> usize {
        self.jobs
            .iter()
            .filter(|j| j.state == MState::Queued)
            .count()
    }

    fn running_count(&self) -> usize {
        self.jobs
            .iter()
            .filter(|j| j.state == MState::Running)
            .count()
    }

    /// P-JOB-1: lowest submission sequence first.
    fn next_queued(&self) -> Option<&MJob> {
        self.jobs
            .iter()
            .filter(|j| j.state == MState::Queued)
            .min_by_key(|j| j.seq)
    }

    /// P-JOB-1: how many queued jobs rank ahead of this one.
    fn position(&self, id: &str) -> Option<usize> {
        let job = self.jobs.iter().find(|j| j.id == id)?;
        if job.state != MState::Queued {
            return None;
        }
        Some(
            self.jobs
                .iter()
                .filter(|other| other.state == MState::Queued && other.seq < job.seq)
                .count(),
        )
    }

    /// P-JOB-4: drop the oldest terminal record (submission order) while over the cap.
    fn trim(&mut self) {
        while self.jobs.len() > self.cap {
            match self.jobs.iter().position(|j| j.state.is_terminal()) {
                Some(index) => {
                    let job = self.jobs.remove(index);
                    self.dropped.push(job.id);
                }
                None => break,
            }
        }
    }

    fn index_of(&self, id: &str) -> Option<usize> {
        self.jobs.iter().position(|j| j.id == id)
    }
}

// --- generated operations ----------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum KindTag {
    SelfTest,
    RenderFrame,
}

impl KindTag {
    fn job(self) -> (&'static str, JobKind, i32) {
        match self {
            Self::SelfTest => (
                "daemon.selftest",
                JobKind::SelfTest {
                    steps: 2,
                    step_ms: 0,
                },
                2,
            ),
            Self::RenderFrame => {
                static ADMITTED: std::sync::OnceLock<ba_commands::Admitted> =
                    std::sync::OnceLock::new();
                let admitted = ADMITTED.get_or_init(|| {
                    ba_commands::HandlerRegistry::new()
                        .admit(
                            "render.frame",
                            &json!({}),
                            &ba_spec::SpecRegistry::load_all(),
                        )
                        .expect("render.frame with no params is admitted")
                });
                ("render.frame", JobKind::Command(admitted.clone()), 1)
            }
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum FinishTag {
    Succeeded,
    Failed,
    Cancelled,
}

impl FinishTag {
    fn state(self) -> MState {
        match self {
            Self::Succeeded => MState::Succeeded,
            Self::Failed => MState::Failed,
            Self::Cancelled => MState::Cancelled,
        }
    }
}

#[derive(Clone, Debug)]
enum Op {
    Submit {
        /// A burst of back-to-back submits, so retention pressure is reachable.
        count: usize,
        kind: KindTag,
        named: bool,
    },
    Take,
    /// `slot` indexes the running and terminal jobs; the modulus keeps it valid as jobs move.
    Finish {
        slot: usize,
        tag: FinishTag,
    },
    /// `slot` indexes all live jobs; `unknown` cancels an id that never existed instead.
    Cancel {
        slot: usize,
        unknown: bool,
    },
    Status {
        slot: usize,
    },
    List {
        state: Option<&'static str>,
        cmd: Option<&'static str>,
        limit: Option<usize>,
    },
}

fn submit_op(kind: KindTag, named: bool) -> Op {
    Op::Submit {
        count: 1,
        kind,
        named,
    }
}

fn op_gen() -> Gen<Op> {
    let count = r#gen::frequency([
        (5, r#gen::constant(1usize)),
        (3, r#gen::usize_range(2..=4)),
        (1, r#gen::usize_range(5..=7)),
    ]);
    let submit = r#gen::tuple((
        count,
        r#gen::constant_from([KindTag::SelfTest, KindTag::RenderFrame]),
        r#gen::bool(),
    ))
    .map(|(count, kind, named)| Op::Submit { count, kind, named });

    let finish = r#gen::tuple((
        r#gen::usize_range(0..=7),
        r#gen::constant_from([
            FinishTag::Succeeded,
            FinishTag::Failed,
            FinishTag::Cancelled,
        ]),
    ))
    .map(|(slot, tag)| Op::Finish { slot, tag });

    let cancel = r#gen::tuple((r#gen::usize_range(0..=7), r#gen::bool_with_prob(0.15)))
        .map(|(slot, unknown)| Op::Cancel { slot, unknown });

    let status = r#gen::usize_range(0..=7).map(|slot| Op::Status { slot });

    let state = r#gen::frequency([
        (3, r#gen::constant(None)),
        (
            6,
            r#gen::constant_from([
                Some("queued"),
                Some("running"),
                Some("succeeded"),
                Some("failed"),
                Some("cancelled"),
                Some("done"),
            ]),
        ),
    ]);
    let cmd = r#gen::frequency([
        (3, r#gen::constant(None)),
        (
            5,
            r#gen::constant_from([
                Some("daemon.selftest"),
                Some("render.frame"),
                Some("bake.physics"),
                Some("not-a-command"),
            ]),
        ),
    ]);
    let limit = r#gen::frequency([
        (2, r#gen::constant(None)),
        (3, r#gen::usize_range(1..=5).map(Some)),
    ]);
    let list =
        r#gen::tuple((state, cmd, limit)).map(|(state, cmd, limit)| Op::List { state, cmd, limit });

    r#gen::frequency([
        (5, submit),
        (3, r#gen::constant(Op::Take)),
        (3, finish),
        (3, cancel),
        (1, status),
        (2, list),
    ])
}

fn scenario_gen() -> Gen<(usize, Vec<Op>)> {
    r#gen::tuple((r#gen::usize_range(1..=12), r#gen::vec(op_gen(), 0..=28)))
}

// --- checks ------------------------------------------------------------------------------

fn finite(value: &Value) -> Option<usize> {
    value.as_u64().map(|n| n as usize)
}

fn position_json(position: Option<usize>) -> Value {
    match position {
        Some(p) => json!(p),
        None => Value::Null,
    }
}

/// The fields of a detailed job view that must not change for a terminal job whose
/// cancel/finish is a no-op. Timing offsets that job_view recomputes from the wall clock are
/// left out: only the stored timestamps, which are part of the contract, are compared.
fn stable_view(view: &Value) -> Value {
    json!({
        "state": view["state"],
        "stage": view["stage"],
        "progress": view["progress"],
        "frames_done": view["frames_done"],
        "frame": view["frame"],
        "result": view["result"],
        "error": view["error"],
        "cancel_requested": view["cancel_requested"],
        "started_at": view["started_at"],
        "finished_at": view["finished_at"],
    })
}

fn norm_state(state: &str) -> &str {
    // job.list accepts the agent-friendly aliases; only "done" is generated here.
    match state {
        "done" => "succeeded",
        other => other,
    }
}

/// P-JOB-1..4 after every operation: counts, every record's state/position/flags/timestamps,
/// the transitions the queue itself made since the previous operation, dropped records, the
/// retention cap, and the list totals.
fn check_all(q: &JobQueue, model: &Model, observed: &mut BTreeMap<String, MState>) {
    assert_eq!(
        q.can_park(),
        model.queued_count() == 0 && model.running_count() == 0
    );
    assert_eq!(
        q.pending(),
        model.queued_count(),
        "P-JOB-3 pending() disagrees with the queued records"
    );
    assert_eq!(
        q.running(),
        model.running_count(),
        "P-JOB-3 running() disagrees with the running records"
    );

    let listed = q.list(&JobFilter::default()).expect("list never fails");
    let queue_total = finite(&listed["total"]).expect("total is a number");
    let queue_queued = finite(&listed["queued"]).expect("queued is a number");
    let queue_running = finite(&listed["running"]).expect("running is a number");
    assert_eq!(
        queue_queued,
        model.queued_count(),
        "P-JOB-3 list queued count disagrees with the reference"
    );
    assert_eq!(
        queue_running,
        model.running_count(),
        "P-JOB-3 list running count disagrees with the reference"
    );
    let finished_kept = queue_total - queue_queued - queue_running;
    assert!(
        finished_kept <= model.cap,
        "P-JOB-4 the queue keeps {} finished records, above the effective cap {}",
        finished_kept,
        model.cap
    );

    for job in &model.jobs {
        let status = q.status(&job.id).unwrap_or_else(|error| {
            panic!(
                "P-JOB-4 live job {} disappeared from the queue ({:?}: {})",
                job.id, error.code, error.message
            )
        });
        assert_eq!(
            status["state"],
            job.state.as_str(),
            "P-JOB-3 {} state disagrees with the reference",
            job.id
        );
        assert_eq!(
            status["queue_position"],
            position_json(model.position(&job.id)),
            "P-JOB-1 {} queue_position is not its FIFO rank",
            job.id
        );
        assert_eq!(
            status["cancel_requested"], job.cancel_requested,
            "P-JOB-2 {} cancel_requested disagrees with the reference",
            job.id
        );

        match job.state {
            MState::Queued => {
                assert!(
                    status["started_at"].is_null(),
                    "P-JOB-3 {} is queued but has a started_at",
                    job.id
                );
                assert!(
                    status["finished_at"].is_null(),
                    "P-JOB-3 {} is queued but has a finished_at",
                    job.id
                );
            }
            MState::Running => {
                assert!(
                    !status["started_at"].is_null(),
                    "P-JOB-3 {} is running without a started_at",
                    job.id
                );
                assert!(
                    status["finished_at"].is_null(),
                    "P-JOB-3 {} is running but has a finished_at",
                    job.id
                );
            }
            _ => {
                assert_eq!(
                    !status["started_at"].is_null(),
                    job.started,
                    "P-JOB-3 {} started_at does not match whether the actor took it",
                    job.id
                );
                assert!(
                    !status["finished_at"].is_null(),
                    "P-JOB-3 {} is terminal without a finished_at",
                    job.id
                );
            }
        }

        if let Some(previous) = observed.get(&job.id) {
            assert!(
                *previous == job.state || previous.allowed_next(job.state),
                "P-JOB-3 illegal transition {} -> {} for {}",
                previous.as_str(),
                job.state.as_str(),
                job.id
            );
            if previous.is_terminal() {
                assert_eq!(
                    *previous, job.state,
                    "P-JOB-3 terminal state of {} is not sticky",
                    job.id
                );
            }
        }
    }

    assert_eq!(
        queue_total,
        model.jobs.len(),
        "P-JOB-4 queue holds a different number of records than the reference"
    );
    let retained: Vec<&str> = listed["jobs"]
        .as_array()
        .expect("jobs is an array")
        .iter()
        .map(|view| view["job_id"].as_str().expect("job_id is a string"))
        .collect();
    let expected: Vec<&str> = model.jobs.iter().rev().map(|job| job.id.as_str()).collect();
    assert_eq!(
        retained, expected,
        "P-JOB-4 retained records (newest submitted first) disagree with the reference"
    );
    // A record the reference trimmed must really be gone; a record the reference still holds
    // is checked above, so a queue that dropped an active job fails there.
    for id in &model.dropped {
        assert_eq!(
            q.status(id).unwrap_err().code,
            ErrorCode::NotFound,
            "P-JOB-4 trimmed job {} is still resolvable",
            id
        );
    }

    *observed = model
        .jobs
        .iter()
        .map(|job| (job.id.clone(), job.state))
        .collect();
}

// --- operations --------------------------------------------------------------------------

fn do_submit(q: &JobQueue, model: &mut Model, kind: KindTag, named: bool) {
    let (cmd, job_kind, total_frames) = kind.job();
    let params = json!({ "submit": model.next_seq + 1 });
    let record = q.submit(NewJob {
        cmd: cmd.to_string(),
        name: named.then(|| format!("named-{}", model.next_seq + 1)),
        params: params.clone(),
        kind: job_kind,
        session_id: "tear-pbt-jobs".to_string(),
        total_frames,
        extensions: None,
    });

    model.next_seq += 1;
    assert_eq!(
        record.seq, model.next_seq,
        "P-JOB-1 submission sequence is not the submit order"
    );
    assert_eq!(
        record.state,
        JobState::Queued,
        "P-JOB-3 a fresh job is not queued"
    );
    assert_eq!(MState::of(record.state), MState::Queued);
    assert!(
        record.started_at.is_none() && record.finished_at.is_none(),
        "P-JOB-3 a fresh job already has started_at/finished_at"
    );
    assert!(
        !record.cancel_requested,
        "P-JOB-2 a fresh job is flagged cancelled"
    );
    assert_eq!(record.total_frames, total_frames, "P-JOB-3 total_frames");
    assert!(
        model.jobs.iter().all(|job| job.id != record.id),
        "P-JOB-3 duplicate job id {}",
        record.id
    );

    model.jobs.push(MJob {
        id: record.id,
        seq: record.seq,
        cmd,
        params,
        state: MState::Queued,
        started: false,
        cancel_requested: false,
    });
    model.trim();
}

fn do_take(q: &JobQueue, model: &mut Model) {
    let expected = model.next_queued().map(|job| job.id.clone());
    let taken = q.take_next();
    match expected {
        Some(id) => {
            let record = taken
                .unwrap_or_else(|| panic!("P-JOB-1 take_next returned None while {id} is queued"));
            assert_eq!(record.id, id, "P-JOB-1 take_next order");
            assert_eq!(
                record.state,
                JobState::Running,
                "P-JOB-3 a taken job is not running"
            );
            assert!(
                record.started_at.is_some(),
                "P-JOB-3 a taken job has no started_at"
            );
            let index = model.index_of(&id).expect("model job exists");
            model.jobs[index].state = MState::Running;
            model.jobs[index].started = true;
        }
        None => {
            assert!(
                taken.is_none(),
                "P-JOB-1 take_next returned {:?} with nothing queued (cancelled jobs must never be taken)",
                taken.map(|record| record.id)
            );
        }
    }
}

fn do_finish(q: &JobQueue, model: &mut Model, slot: usize, tag: FinishTag) {
    // The actor only finishes jobs it took; terminal jobs are included to check stickiness.
    let candidates: Vec<usize> = model
        .jobs
        .iter()
        .enumerate()
        .filter(|(_, job)| job.state == MState::Running || job.state.is_terminal())
        .map(|(index, _)| index)
        .collect();
    if candidates.is_empty() {
        return;
    }
    let index = candidates[slot % candidates.len()];
    let id = model.jobs[index].id.clone();
    let previous = model.jobs[index].state;

    let outcome = match tag {
        FinishTag::Succeeded => JobOutcome::Succeeded(json!({ "finished": id })),
        FinishTag::Failed => JobOutcome::Failed(ErrorBody::new(
            ErrorCode::BlenderError,
            format!("render failed for {id}"),
        )),
        FinishTag::Cancelled => JobOutcome::Cancelled(format!("cancel requested for {id}")),
    };

    if previous.is_terminal() {
        let before = q.status(&id).expect("live job");
        q.finish(&id, outcome);
        // finish() returns before touching the record, so it is still there.
        let after = q.status(&id).expect("terminal finish keeps the job");
        assert_eq!(
            stable_view(&after),
            stable_view(&before),
            "P-JOB-3 finish() changed terminal job {} ({})",
            id,
            previous.as_str()
        );
        return;
    }

    assert_eq!(previous, MState::Running, "only a running job is finished");
    q.finish(&id, outcome);
    model.jobs[index].state = tag.state();
    if tag == FinishTag::Cancelled {
        model.jobs[index].cancel_requested = true;
    }
    model.trim();

    // When active jobs already fill the cap, the job that just finished is the oldest
    // terminal record and is dropped by the same finish (P-JOB-4); then only absence is
    // observable.
    if model.index_of(&id).is_none() {
        assert_eq!(
            q.status(&id).unwrap_err().code,
            ErrorCode::NotFound,
            "P-JOB-4 dropped job {} is still resolvable",
            id
        );
        return;
    }
    let after = q.status(&id).expect("a retained job is resolvable");
    match tag {
        FinishTag::Succeeded => {
            assert_eq!(after["state"], "succeeded", "P-JOB-3 finish outcome");
            assert_eq!(after["progress"], 1.0, "P-JOB-3 succeeded is complete");
            assert_eq!(
                after["result"],
                json!({ "finished": id }),
                "P-JOB-2/3 the succeeded result is not the outcome's"
            );
            assert!(after["error"].is_null(), "P-JOB-3 succeeded has an error");
        }
        FinishTag::Failed => {
            assert_eq!(after["state"], "failed", "P-JOB-3 finish outcome");
            assert_eq!(
                after["error"]["code"], "BLENDER_ERROR",
                "P-JOB-3 failed error"
            );
            assert!(
                after["progress"].as_f64().unwrap_or(1.0) < 1.0,
                "P-JOB-3 a failed job must not report full progress"
            );
            assert!(after["result"].is_null(), "P-JOB-3 failed has a result");
        }
        FinishTag::Cancelled => {
            assert_eq!(after["state"], "cancelled", "P-JOB-3 finish outcome");
            assert_eq!(
                after["error"]["code"], "JOB_CANCELLED",
                "P-JOB-2 a cancelled finish carries JOB_CANCELLED"
            );
            assert_eq!(
                after["cancel_requested"], true,
                "P-JOB-2 a cancelled job reports cancel_requested"
            );
            assert!(after["result"].is_null(), "P-JOB-2 cancelled has a result");
        }
    }
}

fn do_cancel(q: &JobQueue, model: &mut Model, slot: usize, unknown: bool) {
    if unknown || model.jobs.is_empty() {
        let id = format!("job-{:06}", 999_999 - (slot % 3));
        let error = q.cancel(&id).unwrap_err();
        assert_eq!(
            error.code,
            ErrorCode::NotFound,
            "P-JOB-2 cancelling an unknown job is not NOT_FOUND"
        );
        assert!(
            !error.message.is_empty() && error.fix_hint.is_some(),
            "P-JOB-2 the unknown-cancel error is not structured"
        );
        assert!(
            q.status(&id).is_err(),
            "P-JOB-2 cancelling an unknown id created a record"
        );
        return;
    }

    let index = slot % model.jobs.len();
    let id = model.jobs[index].id.clone();
    let previous = model.jobs[index].state;
    let before = q.status(&id).expect("live job");
    let (view, info) = q.cancel(&id).expect("cancelling a live job");

    match previous {
        MState::Queued => {
            assert!(
                info.was_queued && !info.was_running && !info.already_terminal,
                "P-JOB-2 cancel({}) of a queued job reported the wrong CancelInfo",
                id
            );
            assert_eq!(view["state"], "cancelled", "P-JOB-2 queued cancel state");
            assert_eq!(view["stage"], "cancelled", "P-JOB-2 queued cancel stage");
            assert_eq!(view["cancel_requested"], true, "P-JOB-2 queued cancel flag");
            assert!(
                !view["finished_at"].is_null(),
                "P-JOB-2 queued cancel leaves finished_at unset"
            );
            assert_eq!(
                view["error"]["code"], "JOB_CANCELLED",
                "P-JOB-2 queued cancel error code"
            );
            model.jobs[index].state = MState::Cancelled;
            model.jobs[index].cancel_requested = true;
            // A queued cancel makes the record terminal, so retention applies here too: when
            // active jobs alone already fill the cap, the queue trims the oldest finished
            // record, which can be the job just cancelled (P-JOB-4).
            model.trim();
            if model.index_of(&id).is_none() {
                assert_eq!(
                    q.status(&id).unwrap_err().code,
                    ErrorCode::NotFound,
                    "P-JOB-4 dropped job {} is still resolvable",
                    id
                );
                return;
            }
            assert!(
                q.is_cancel_requested(&id),
                "P-JOB-2 queued cancel did not set the cancel flag"
            );
            assert_eq!(
                q.cancel_flag(&id).map(|flag| flag.load(Ordering::SeqCst)),
                Some(true),
                "P-JOB-2 queued cancel left the shared flag clear"
            );
        }
        MState::Running => {
            assert!(
                info.was_running && !info.was_queued && !info.already_terminal,
                "P-JOB-2 cancel({}) of a running job reported the wrong CancelInfo",
                id
            );
            assert_eq!(
                view["state"], "running",
                "P-JOB-2 a running job stays running after a cancel request"
            );
            assert_eq!(
                view["stage"], "cancelling",
                "P-JOB-2 a running job does not move to stage cancelling"
            );
            assert_eq!(
                view["cancel_requested"], true,
                "P-JOB-2 running cancel flag"
            );
            assert!(
                view["finished_at"].is_null(),
                "P-JOB-2 cancelling a running job set finished_at"
            );
            assert!(
                q.is_cancel_requested(&id),
                "P-JOB-2 running cancel is not visible to the actor"
            );
            assert!(
                q.cancel_flag(&id)
                    .expect("running job keeps its flag")
                    .load(Ordering::SeqCst),
                "P-JOB-2 running cancel left the shared flag clear"
            );
            model.jobs[index].cancel_requested = true;
        }
        _ => {
            assert!(
                info.already_terminal && !info.was_queued && !info.was_running,
                "P-JOB-2 cancel({}) of a terminal job reported the wrong CancelInfo",
                id
            );
            assert_eq!(
                stable_view(&view),
                stable_view(&before),
                "P-JOB-2 cancelling terminal job {} changed it",
                id
            );
        }
    }
}

fn do_status(q: &JobQueue, model: &Model, slot: usize) {
    let id = match model.jobs.get(slot % model.jobs.len().max(1)) {
        Some(job) => job.id.clone(),
        None => "job-000000".to_string(),
    };
    match model.jobs.iter().find(|job| job.id == id) {
        Some(job) => {
            let view = q.status(&id).expect("live job status");
            assert_eq!(
                view["state"],
                job.state.as_str(),
                "P-JOB-3 status state disagrees with the reference"
            );
            assert_eq!(
                view["params"], job.params,
                "P-JOB-3 status lost the submitted params"
            );
            assert_eq!(
                view["queue_position"],
                position_json(model.position(&id)),
                "P-JOB-1 status queue_position"
            );
        }
        None => {
            let error = q.status(&id).unwrap_err();
            assert_eq!(
                error.code,
                ErrorCode::NotFound,
                "P-JOB-2/P-JOB-4 status of an absent job is not NOT_FOUND"
            );
            assert!(
                !error.message.is_empty() && error.fix_hint.is_some(),
                "the missing-job status error is not structured"
            );
        }
    }
}

fn do_list(
    q: &JobQueue,
    model: &Model,
    state: Option<&'static str>,
    cmd: Option<&'static str>,
    limit: Option<usize>,
) {
    let wanted_state = state.map(norm_state);
    let mut matched = 0usize;
    let mut expected: Vec<String> = Vec::new();
    for job in model.jobs.iter().rev() {
        if let Some(wanted) = wanted_state
            && job.state.as_str() != wanted
        {
            continue;
        }
        if let Some(wanted) = cmd
            && job.cmd != wanted
        {
            continue;
        }
        matched += 1;
        if let Some(limit) = limit
            && expected.len() >= limit
        {
            continue;
        }
        expected.push(job.id.clone());
    }

    let listed = q
        .list(&JobFilter {
            states: state.map(|s| vec![s.to_string()]),
            cmd: cmd.map(str::to_string),
            limit,
        })
        .expect("list never fails");

    assert_eq!(
        finite(&listed["count"]),
        Some(expected.len()),
        "job.list count for state={state:?} cmd={cmd:?} limit={limit:?}"
    );
    assert_eq!(
        finite(&listed["matched"]),
        Some(matched),
        "job.list matched for state={state:?} cmd={cmd:?} limit={limit:?}"
    );
    assert_eq!(
        finite(&listed["total"]),
        Some(model.jobs.len()),
        "P-JOB-4 job.list total disagrees with the reference"
    );
    assert_eq!(
        finite(&listed["queued"]),
        Some(model.queued_count()),
        "P-JOB-3 job.list queued count"
    );
    assert_eq!(
        finite(&listed["running"]),
        Some(model.running_count()),
        "P-JOB-3 job.list running count"
    );

    let views = listed["jobs"].as_array().expect("jobs is an array");
    let actual: Vec<String> = views
        .iter()
        .map(|view| {
            view["job_id"]
                .as_str()
                .expect("job_id is a string")
                .to_string()
        })
        .collect();
    assert_eq!(
        actual, expected,
        "job.list order/filter/limit for state={state:?} cmd={cmd:?} limit={limit:?}"
    );

    for view in views {
        let id = view["job_id"].as_str().expect("job_id");
        let job = model
            .jobs
            .iter()
            .find(|job| job.id == id)
            .expect("listed job is in the reference");
        assert_eq!(
            view["state"],
            job.state.as_str(),
            "job.list state disagrees for {id}"
        );
        assert_eq!(
            view["queue_position"],
            position_json(model.position(id)),
            "P-JOB-1 job.list queue_position for {id}"
        );
    }
}

// --- the property ------------------------------------------------------------------------

fn run_scenario(q: &JobQueue, model: &mut Model, ops: &[Op], cx: &mut PropCx<'_>) {
    let mut observed: BTreeMap<String, MState> = BTreeMap::new();
    for op in ops {
        let before: BTreeSet<String> = model.jobs.iter().map(|job| job.id.clone()).collect();
        match op {
            Op::Submit { count, kind, named } => {
                cx.collect("op:submit");
                for _ in 0..(*count).max(1) {
                    do_submit(q, model, *kind, *named);
                }
            }
            Op::Take => {
                cx.collect("op:take");
                do_take(q, model);
            }
            Op::Finish { slot, tag } => {
                cx.collect("op:finish");
                do_finish(q, model, *slot, *tag);
            }
            Op::Cancel { slot, unknown } => {
                cx.collect(if *unknown {
                    "op:cancel unknown"
                } else {
                    "op:cancel known"
                });
                do_cancel(q, model, *slot, *unknown);
            }
            Op::Status { slot } => {
                cx.collect("op:status");
                do_status(q, model, *slot);
            }
            Op::List { state, cmd, limit } => {
                cx.collect("op:list");
                do_list(q, model, *state, *cmd, *limit);
            }
        }
        check_all(q, model, &mut observed);
        let dropped = before
            .iter()
            .any(|id| !model.jobs.iter().any(|job| &job.id == id));
        cx.collect(if dropped {
            "retention: dropped old terminal"
        } else {
            "retention: nothing dropped"
        });
        cx.collect(match model.jobs.len() {
            0 => "retained: empty",
            n if n < model.cap => "retained: below cap",
            _ => "retained: at cap",
        });
    }
}

fn run_property(cx: &mut PropCx<'_>, (cap, ops): (usize, Vec<Op>)) {
    let queue = JobQueue::new(cap);
    let mut model = Model::new(cap);
    run_scenario(&queue, &mut model, &ops, cx);
    cx.target(ops.len() as f64, "ops");
}

/// P-JOB-1..3 with a cap no generated scenario can reach (at most 28 ops x 7 submits), so
/// retention never interferes and these stay checked on their own.
#[tear_pbt::test]
fn p_job_queue_order_cancel_transitions() {
    property(r#gen::vec(op_gen(), 0..=28), |cx, ops| {
        run_property(cx, (256, ops))
    })
    .property_id("P-JOB-1..3")
    .title(
        "job queue take order, cancel semantics and transitions match the reference (no retention)",
    )
    .id("p_job_queue_order_cancel_transitions")
    .check();
}

#[tear_pbt::test]
fn p_job_queue_model() {
    use FinishTag::{Cancelled, Succeeded};

    // P-JOB-1: submission order.
    let fifo: Vec<Op> = vec![
        submit_op(KindTag::SelfTest, false),
        submit_op(KindTag::RenderFrame, true),
        submit_op(KindTag::RenderFrame, false),
        submit_op(KindTag::SelfTest, false),
        Op::Take,
        Op::Take,
        Op::Take,
        Op::Take,
        Op::Take,
    ];

    // P-JOB-2: a queued cancel never runs; a running cancel only flags, and a later finish
    // still applies the actor's outcome (here: the job honoured the flag).
    let cancel_semantics: Vec<Op> = vec![
        submit_op(KindTag::SelfTest, false),
        submit_op(KindTag::RenderFrame, false),
        Op::Cancel {
            slot: 1,
            unknown: false,
        },
        Op::Take,
        Op::Take,
        submit_op(KindTag::RenderFrame, false),
        Op::Take,
        Op::Cancel {
            slot: 2,
            unknown: false,
        },
        Op::Finish {
            slot: 0,
            tag: Cancelled,
        },
        Op::Cancel {
            slot: 2,
            unknown: false,
        },
        Op::Status { slot: 2 },
        Op::Status { slot: 0 },
        Op::Cancel {
            slot: 0,
            unknown: true,
        },
    ];

    // P-JOB-4: fill the cap with finished jobs, then push two more; the oldest two records go
    // and the newest submissions stay.
    let mut retention: Vec<Op> = Vec::new();
    for _ in 0..8 {
        retention.push(submit_op(KindTag::RenderFrame, false));
    }
    for _ in 0..8 {
        retention.push(Op::Take);
        retention.push(Op::Finish {
            slot: 0,
            tag: Succeeded,
        });
    }
    retention.push(submit_op(KindTag::SelfTest, false));
    retention.push(submit_op(KindTag::SelfTest, false));

    // P-JOB-3: every finish outcome on a running job; a failed job keeps progress below 1.
    let outcomes: Vec<Op> = vec![
        submit_op(KindTag::RenderFrame, false),
        Op::Take,
        Op::Finish {
            slot: 0,
            tag: FinishTag::Failed,
        },
        submit_op(KindTag::RenderFrame, false),
        Op::Take,
        Op::Finish {
            slot: 0,
            tag: Succeeded,
        },
    ];

    // P-JOB-2: a running job that ignores the cancel flag still finishes with its own outcome.
    let ignored_flag: Vec<Op> = vec![
        submit_op(KindTag::SelfTest, false),
        Op::Take,
        Op::Cancel {
            slot: 0,
            unknown: false,
        },
        Op::Status { slot: 0 },
        Op::Finish {
            slot: 0,
            tag: Succeeded,
        },
    ];

    // P-JOB-4: active jobs already fill the cap, so the job that just finished is itself the
    // oldest terminal record and is dropped by that finish; the active queued jobs stay.
    let overfull_active: Vec<Op> = vec![
        Op::Submit {
            count: 6,
            kind: KindTag::SelfTest,
            named: false,
        },
        Op::Take,
        Op::Submit {
            count: 3,
            kind: KindTag::RenderFrame,
            named: false,
        },
        Op::Finish {
            slot: 0,
            tag: Succeeded,
        },
    ];

    // P-JOB-4: active jobs alone exceed the cap, then more queued jobs are cancelled than the
    // cap allows finished records.
    let mut overcap_cancel: Vec<Op> = vec![
        Op::Submit {
            count: 7,
            kind: KindTag::SelfTest,
            named: false,
        },
        Op::Submit {
            count: 7,
            kind: KindTag::SelfTest,
            named: false,
        },
    ];
    for slot in 0..9 {
        overcap_cancel.push(Op::Cancel {
            slot,
            unknown: false,
        });
    }

    property(scenario_gen(), run_property)
        .example((12, fifo))
        .example((12, cancel_semantics))
        .example((8, retention))
        .example((12, outcomes))
        .example((12, ignored_flag))
        .example((8, overfull_active))
        .example((8, overcap_cancel))
        .property_id("P-JOB-1..4")
        .title(
            "job queue take order, cancel semantics, transitions and retention match the reference",
        )
        .id("p_job_queue_model")
        .check();
}

/// Model progress using synthetic timestamps, so neither scheduler latency nor
/// the speed of a particular renderer can decide the verdict.
#[tear_pbt::test(profile = "pr")]
fn sparse_watchdog() {
    use ba_daemon::renderer::RenderWatch;
    use ba_protocol::ProgressEvent;
    use std::time::Duration;
    property(r#gen::vec(r#gen::i32_range(2..=12), 1..=8), |_, steps| {
        let ms = Duration::from_millis;
        let mut watch = RenderWatch::new(ms(30), Some((1, 1)));
        let mut plan = vec![1];
        for delta in steps {
            plan.push(plan.last().unwrap() + delta);
        }
        watch.begin(ms(0));
        watch.plan(plan.clone());
        prop_assert!(!watch.expired(ms(1000)));
        let mut event = ProgressEvent {
            job_id: "sequence".into(),
            frame: 1,
            frames_done: 1,
            total_frames: *plan.last().unwrap(),
            progress: 0.,
            stage: "render".into(),
        };
        for (i, frame) in plan.iter().enumerate() {
            let now = ms(i as u64 + 1);
            event.frame = *frame;
            event.frames_done = *frame;
            watch.progress(now, &event, false);
            prop_assert_eq!(watch.frame(), plan.get(i + 1).copied());
            prop_assert!(!watch.expired(now + ms(30)));
            prop_assert!(watch.expired(now + ms(31)));
            watch.progress(now, &event, true);
            prop_assert!(!watch.expired(now + ms(1000)));
        }
        let mut cached = RenderWatch::new(ms(30), Some((1, 1)));
        cached.begin(ms(0));
        cached.plan(vec![]);
        event.stage = "cache_hit".into();
        cached.progress(ms(10), &event, false);
        prop_assert_eq!(cached.frame(), None);
        prop_assert!(cached.expired(ms(41)));
        event.stage = "encode".into();
        cached.progress(ms(20), &event, false);
        prop_assert!(!cached.expired(ms(1000)));
    })
    .property_id("P-RENDER-STALL")
    .seed(0x0510_0195)
    .check();
}
