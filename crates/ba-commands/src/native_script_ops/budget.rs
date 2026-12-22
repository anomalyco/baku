//! The program's budget: its own work, wall time less what the host excluded (a render, a wait
//! for a GPU slot). Kept by the host, not the VM, whose clock cannot leave waits out.

use crate::handlers::gpu::AdmissionWait;
use ba_protocol::{CommandError, ErrorCode};
use serde_json::json;
use std::cell::RefCell;
use std::sync::Arc;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

pub(super) fn round3(value: f64) -> f64 {
    (value * 1000.0).round() / 1000.0
}

/// The time left out of the run's own work outside an [`AdmissionWait`] meter: what finished
/// waits took, and the wait in progress.
#[derive(Default)]
struct Waits {
    done: Duration,
    /// When the outermost wait in progress started, how many are nested in it, and whether
    /// [`AdmissionWait`] was already active when it entered (so it is not counted twice).
    active: Option<(Instant, u32, bool)>,
}

pub(super) struct Budget {
    pub(super) ms: u64,
    pub(super) from: &'static str,
    pub(super) started: Instant,
    waits: Mutex<Waits>,
    admission: Arc<AdmissionWait>,
    spent: AtomicBool,
}

impl Budget {
    pub(super) fn new(ms: u64, from: &'static str, started: Instant) -> Self {
        Self::resumed(ms, from, started, Duration::ZERO)
    }

    /// A budget whose clock started at `started` and has `waited` left out of it already.
    pub(super) fn resumed(ms: u64, from: &'static str, started: Instant, waited: Duration) -> Self {
        Self {
            ms,
            from,
            started,
            waits: Mutex::new(Waits {
                done: waited,
                active: None,
            }),
            admission: Arc::new(AdmissionWait::default()),
            spent: AtomicBool::new(false),
        }
    }

    pub(super) fn admission(&self) -> Arc<AdmissionWait> {
        Arc::clone(&self.admission)
    }

    fn waits(&self) -> std::sync::MutexGuard<'_, Waits> {
        self.waits.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn unmetered(&self) -> Duration {
        let waits = self.waits();
        waits.done
            + match waits.active {
                Some((since, _, false)) => since.elapsed(),
                _ => Duration::ZERO,
            }
    }

    /// GPU queue and kernel compilation wait excluded so far.
    pub(super) fn gpu_wait(&self) -> Duration {
        self.unmetered() + self.admission.slot_wait() + self.admission.kernel_compile()
    }

    /// Render execution time excluded so far (excluding queue wait and kernel compilation).
    pub(super) fn render_time(&self) -> Duration {
        self.admission.render_time()
    }

    /// The time left out so far, a wait still in progress included: the watcher never counts
    /// a render under way as the program's work.
    pub(super) fn waited(&self) -> Duration {
        self.unmetered() + self.admission.total()
    }

    fn enter_wait(&self) {
        let covered = self.admission.is_active();
        let mut waits = self.waits();
        match &mut waits.active {
            Some((_, depth, _)) => *depth += 1,
            None => waits.active = Some((Instant::now(), 1, covered)),
        }
    }

    fn leave_wait(&self) {
        let mut waits = self.waits();
        if let Some((since, depth, covered)) = waits.active {
            if depth > 1 {
                waits.active = Some((since, depth - 1, covered));
            } else {
                if !covered {
                    waits.done += since.elapsed();
                }
                waits.active = None;
            }
        }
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
        if !self.spent.load(Ordering::SeqCst) {
            let work = self.work();
            if work >= Duration::from_millis(self.ms)
                && round3(work.as_secs_f64() * 1000.0) >= self.ms as f64
            {
                self.spent.store(true, Ordering::SeqCst);
            }
        }
        self.spent.load(Ordering::SeqCst)
    }

    /// The TIMEOUT of a run stopped by its budget.
    pub(super) fn timed_out(&self, program: &str, calls: u64, errors: u64) -> CommandError {
        let elapsed = self.started.elapsed();
        let gpu_wait = self.gpu_wait().min(elapsed);
        let render = self.render_time().min(elapsed.saturating_sub(gpu_wait));
        let waited = (gpu_wait + render).min(elapsed);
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
            "gpu_wait_ms": ms(gpu_wait),
            "render_ms": ms(render),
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
/// wait for a GPU slot, inside a command the program called. Nested calls count once.
pub fn outside_budget<T>(f: impl FnOnce() -> T) -> T {
    struct Leave(Option<Arc<Budget>>);
    impl Drop for Leave {
        fn drop(&mut self) {
            if let Some(budget) = &self.0 {
                budget.leave_wait();
            }
        }
    }
    let budget = BUDGET.with(|slot| slot.borrow().clone());
    if let Some(budget) = &budget {
        budget.enter_wait();
    }
    let _leave = Leave(budget);
    f()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_wait_in_progress_is_not_the_program_s_work() {
        let budget = Arc::new(Budget::new(40, "timeout_ms", Instant::now()));
        let watcher = Arc::clone(&budget);
        with_budget(Arc::clone(&budget), || {
            outside_budget(|| {
                // Nested waits are one wait.
                outside_budget(|| std::thread::sleep(Duration::from_millis(60)));
                // Another thread asks while the wait is under way, as the run's watcher does.
                let seen = std::thread::spawn(move || watcher.spent()).join().unwrap();
                assert!(!seen && !budget_expired());
                std::thread::sleep(Duration::from_millis(60));
            });
            assert!(!budget_expired());
            assert!(budget.waited() >= Duration::from_millis(120));
            // Counted once: a nested wait does not make the time left out exceed the time passed.
            assert!(budget.waited() <= budget.started.elapsed());
            std::thread::sleep(Duration::from_millis(50));
            assert!(budget_expired());
        });
        assert!(!budget_expired());
        let error = budget.timed_out("<program>", 2, 1);
        assert_eq!(error.code, ErrorCode::Timeout);
        assert_eq!(error.details.unwrap()["timeout_from"], "timeout_ms");
    }
}