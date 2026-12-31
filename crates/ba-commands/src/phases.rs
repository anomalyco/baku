//! Where a command's wall time went, on the receipts of spatial.clearance and render.*
//! ([`crate::spec_abi::PHASE_COMMANDS`]):
//!
//! - `queue_wait_ms`: waiting behind other work, first for the session (the commands and jobs
//!   ahead of it), then for a GPU slot (`gpu_wait_ms`).
//! - `exec_ms`: the work itself, from the first admitted render to the end of the command
//!   (Blender's own render sync, the encode and the output included), or the BVH measurement
//!   of a clearance.
//! - `eval_ms`: the rest: flushing edits, sync and staging to the renderer, frame seeks and
//!   mesh evaluation.
//!
//! One clock per command, split once at its end, so no time is counted twice: after the
//! session queue the GPU and kernel waits plus eval and exec span the call. Compact
//! sequences and sheets omit `gpu_wait_ms` below 1 ms, but keep it in `queue_wait_ms`.

use serde_json::{Map, Value, json};
use std::cell::Cell;
use std::time::{Duration, Instant};

/// A command's waits and execution so far. Every time is passed in, so a test can drive it.
#[derive(Clone, Copy, Debug, Default)]
pub struct Clock {
    /// GPU admission.
    waited: Duration,
    /// Cycles kernel compilation (`kernel_compile_ms`), in no phase.
    compiled: Duration,
    exec: Duration,
    /// Since when the execution runs. A wait inside it moves this forward.
    running: Option<Instant>,
}

impl Clock {
    pub const fn new() -> Self {
        Self {
            waited: Duration::ZERO,
            compiled: Duration::ZERO,
            exec: Duration::ZERO,
            running: None,
        }
    }

    /// A wait that took `wait` ended: for a GPU slot, or (`kernels`) for Cycles kernels.
    pub fn wait(&mut self, wait: Duration, kernels: bool) {
        let total = if kernels {
            &mut self.compiled
        } else {
            &mut self.waited
        };
        *total = total.saturating_add(wait);
        self.running = self
            .running
            .map(|since| since.checked_add(wait).unwrap_or(since));
    }

    /// The execution starts, unless it runs.
    pub fn start(&mut self, now: Instant) {
        self.running.get_or_insert(now);
    }

    /// The execution stops; a later [`start`](Self::start) resumes it.
    pub fn stop(&mut self, now: Instant) {
        if let Some(since) = self.running.take() {
            self.exec = self
                .exec
                .saturating_add(now.saturating_duration_since(since));
        }
    }

    /// queue_wait_ms, eval_ms and exec_ms of a command that queued `queued` for its session and
    /// then ran for `total`, until `now`. Never more than `queued + total` together.
    pub fn split(mut self, queued: Duration, total: Duration, now: Instant) -> [Duration; 3] {
        self.stop(now);
        let waited = self.waited.min(total);
        let compiled = self.compiled.min(total - waited);
        let exec = self.exec.min(total - waited - compiled);
        [
            queued.saturating_add(waited),
            total - waited - compiled - exec,
            exec,
        ]
    }

    /// The clock of the render worker that ran the command, from the result it returned.
    fn reported(result: &Map<String, Value>) -> Option<Self> {
        let ms = |key: &str| Duration::try_from_secs_f64(result.get(key)?.as_f64()? / 1000.0).ok();
        Some(Self {
            exec: ms("exec_ms")?,
            waited: ms("queue_wait_ms").unwrap_or_default(),
            compiled: ms("kernel_compile_ms").unwrap_or_default(),
            running: None,
        })
    }

    /// Write the phases of [`split`](Self::split) into the command's result. A render worker's
    /// result already has its own: its waits and execution happened inside this call, which
    /// adds the session's queue and the sync and staging around them.
    pub fn report(self, result: &mut Value, queued: Duration, total: Duration, now: Instant) {
        let Value::Object(result) = result else {
            return;
        };
        let mut clock = self;
        if let Some(worker) = Self::reported(result) {
            // The author may already have waited for a GPU auto-bake before dispatch.
            clock = worker;
            clock.waited = clock.waited.saturating_add(self.waited);
            clock.compiled = clock.compiled.saturating_add(self.compiled);
        } else if result.contains_key("elapsed_ms") {
            // Nested local renders share the outer script's GPU scope. Its aggregate report
            // belongs to the script; expose only this render's own waits here.
            for (key, wait) in [
                ("gpu_wait_ms", self.waited),
                ("kernel_compile_ms", self.compiled),
            ] {
                if !wait.is_zero() && !result.contains_key(key) {
                    result.insert(key.into(), ms(wait));
                }
            }
        }
        let phases = clock.split(queued, total, now);
        for (key, phase) in ["queue_wait_ms", "eval_ms", "exec_ms"]
            .into_iter()
            .zip(phases)
        {
            if let Some(field) = result.get_mut(key) {
                *field = ms(phase);
            } else {
                result.insert(key.into(), ms(phase));
            }
        }
    }
}

fn ms(phase: Duration) -> Value {
    json!((phase.as_secs_f64() * 1e6).round() / 1000.0)
}

thread_local! {
    static CLOCK: Cell<Option<Clock>> = const { Cell::new(None) };
}

fn update(f: impl FnOnce(&mut Clock)) {
    if let Some(mut clock) = CLOCK.get() {
        f(&mut clock);
        CLOCK.set(Some(clock));
    }
}

/// [`Clock::wait`], from where the wait is measured (`handlers::gpu`).
pub(crate) fn wait(wait: Duration, kernels: bool) {
    update(|clock| clock.wait(wait, kernels));
}

/// [`Clock::start`]: a render was admitted, or a measurement begins.
pub(crate) fn start() {
    start_at(Instant::now());
}

pub(crate) fn start_at(now: Instant) {
    update(|clock| clock.start(now));
}

/// [`Clock::stop`].
pub(crate) fn stop() {
    update(|clock| clock.stop(Instant::now()));
}

/// A nested handler can unwind into a script that catches the panic.
pub(crate) struct Scope(Option<Clock>);

impl Scope {
    pub(crate) fn begin() -> Self {
        Self(CLOCK.replace(Some(Clock::new())))
    }

    pub(crate) fn finish(self) -> Clock {
        CLOCK.get().expect("active command clock")
    }
}

impl Drop for Scope {
    fn drop(&mut self) {
        CLOCK.set(self.0);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const MS: Duration = Duration::from_millis(1);

    #[test]
    fn waits_inside_the_execution_are_queue_not_execution() {
        let t0 = Instant::now();
        let mut clock = Clock::new();
        // 40 ms of scene work, 300 ms for a slot, then the render; a later chunk queues 100 ms
        // and compiles kernels for 50 ms before it ends at 1 s.
        clock.wait(300 * MS, false);
        clock.start(t0 + 340 * MS);
        clock.wait(100 * MS, false);
        clock.wait(50 * MS, true);
        clock.start(t0 + 900 * MS);
        let phases = clock.split(2000 * MS, 1000 * MS, t0 + 1000 * MS);
        assert_eq!(phases, [2400 * MS, 40 * MS, 510 * MS]);
    }

    #[test]
    fn a_stopped_measurement_leaves_the_rest_to_evaluation() {
        let t0 = Instant::now();
        let mut clock = Clock::new();
        clock.start(t0 + 10 * MS);
        clock.stop(t0 + 15 * MS);
        clock.start(t0 + 30 * MS);
        clock.stop(t0 + 32 * MS);
        assert_eq!(
            clock.split(Duration::ZERO, 40 * MS, t0 + 40 * MS),
            [Duration::ZERO, 33 * MS, 7 * MS]
        );
    }

    #[test]
    fn a_worker_result_keeps_its_execution_and_gains_the_author_queue_and_staging() {
        let now = Instant::now();
        let mut result = json!({
            "queue_wait_ms": 250.0, "eval_ms": 5.0, "exec_ms": 600.0, "kernel_compile_ms": 20.0
        });
        let mut author = Clock::new();
        author.wait(10 * MS, false);
        author.report(&mut result, 3000 * MS, 900 * MS, now);
        assert_eq!(result["queue_wait_ms"], 3260.0);
        assert_eq!(result["eval_ms"], 20.0);
        assert_eq!(result["exec_ms"], 600.0);

        // A worker cannot have worked longer than the call that waited for it.
        let mut result = json!({"queue_wait_ms": 1e9, "exec_ms": 1e12});
        Clock::new().report(&mut result, Duration::ZERO, 10 * MS, now);
        assert_eq!(result["queue_wait_ms"], 10.0);
        assert_eq!(result["eval_ms"], 0.0);
        assert_eq!(result["exec_ms"], 0.0);
    }

    #[test]
    fn a_nested_command_has_its_own_clock() {
        let outer = Scope::begin();
        start();
        let inner = Scope::begin();
        wait(5 * MS, false);
        let inner = inner.finish();
        let mine = outer.finish();
        assert_eq!(inner.waited, 5 * MS);
        assert!(inner.running.is_none());
        assert_eq!(mine.waited, Duration::ZERO);
        assert!(mine.running.is_some());
    }
}
