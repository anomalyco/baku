//! The program's budget: its own work, wall time less what the host excluded (a render, a wait
//! for a GPU slot). Kept by the host, not the VM, whose clock cannot leave waits out.

use ba_protocol::{CommandError, ErrorCode};
use serde_json::json;
use std::cell::RefCell;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::{Duration, Instant};

pub(super) fn round3(value: f64) -> f64 {
    (value * 1000.0).round() / 1000.0
}

pub(super) struct Budget {
    pub(super) ms: u64,
    pub(super) from: &'static str,
    pub(super) started: Instant,
    /// Nanoseconds excluded from the run's own work.
    waited: AtomicU64,
    spent: AtomicBool,
}

impl Budget {
    pub(super) fn new(ms: u64, from: &'static str, started: Instant) -> Self {
        Self {
            ms,
            from,
            started,
            waited: AtomicU64::new(0),
            spent: AtomicBool::new(false),
        }
    }

    pub(super) fn waited(&self) -> Duration {
        Duration::from_nanos(self.waited.load(Ordering::SeqCst))
    }

    fn work(&self) -> Duration {
        self.started.elapsed().saturating_sub(self.waited())
    }

    /// The budget left of the run's own work, None once it is spent.
    pub(super) fn remaining(&self) -> Option<Duration> {
        if self.spent() {
            return None;
        }
        Some(Duration::from_millis(self.ms).saturating_sub(self.work()))
    }

    /// True once the run's own work reached the budget, and from then on.
    pub(super) fn spent(&self) -> bool {
        if !self.spent.load(Ordering::SeqCst) && self.work() >= Duration::from_millis(self.ms) {
            self.spent.store(true, Ordering::SeqCst);
        }
        self.spent.load(Ordering::SeqCst)
    }

    /// The TIMEOUT of a run stopped by its budget.
    pub(super) fn timed_out(&self, program: &str, calls: u64, errors: u64) -> CommandError {
        let elapsed = self.started.elapsed();
        let waited = self.waited().min(elapsed);
        let ms = |d: Duration| round3(d.as_secs_f64() * 1000.0);
        let (budget, from) = (self.ms, self.from);
        let raise = match from {
            "timeout_ms" => "pass a larger timeout_ms",
            _ => "pass timeout_ms, or raise config.default_timeout_ms (config.set)",
        };
        CommandError::new(
            ErrorCode::Timeout,
            format!(
                "{program}: its own work reached its budget, {from} = {budget} ms: {} ms elapsed, of which {} ms rendering or waiting for GPU admission or kernel compilation (not counted).",
                ms(elapsed),
                ms(waited),
            ),
        )
        .with_hint(format!(
            "{raise}. Rendering and waiting for GPU admission or kernel compilation do not count; only this budget stops a run: the client waits as long as it works."
        ))
        .with_details(json!({
            "kind": "TimeoutExceeded",
            "timeout_ms": budget,
            "timeout_from": from,
            "elapsed_ms": ms(elapsed),
            "gpu_wait_ms": ms(waited),
            "work_ms": ms(elapsed - waited),
            "summary": {"calls": calls, "errors": errors},
        }))
    }
}

thread_local! {
    static BUDGET: RefCell<Option<Arc<Budget>>> = const { RefCell::new(None) };
}

pub(super) fn with_budget<T>(budget: Arc<Budget>, f: impl FnOnce() -> T) -> T {
    struct Restore(Option<Arc<Budget>>);
    impl Drop for Restore {
        fn drop(&mut self) {
            BUDGET.with(|slot| *slot.borrow_mut() = self.0.take());
        }
    }
    let _restore = Restore(BUDGET.with(|slot| slot.borrow_mut().replace(budget)));
    f()
}

/// Whether the program running on this thread has used its budget. A command a program calls
/// waits on this same clock instead of imposing a second limit.
pub fn budget_expired() -> bool {
    BUDGET.with(|slot| slot.borrow().as_ref().is_some_and(|budget| budget.spent()))
}

/// Run `f` without charging its wall time to the program running on this thread: a render, or a
/// wait for a GPU slot, inside a command the program called.
pub fn outside_budget<T>(f: impl FnOnce() -> T) -> T {
    let started = Instant::now();
    let out = f();
    BUDGET.with(|slot| {
        if let Some(budget) = slot.borrow().as_ref() {
            budget
                .waited
                .fetch_add(started.elapsed().as_nanos() as u64, Ordering::SeqCst);
        }
    });
    out
}
