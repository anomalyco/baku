//! Machine GPU admission for solvers that run inside a host process.
//!
//! The process that hosts a solver knows how the machine queues GPU work; the solver does
//! not. The host installs a gate once, and every solve enters it before touching the GPU and
//! holds what it gets until it is done. Without a gate a solve runs at once.
use std::{any::Any, sync::OnceLock};

/// What a solve holds while it uses the GPU. Dropping it gives the slot back.
pub type Guard = Box<dyn Any>;

type Gate = Box<dyn Fn(&str) -> anyhow::Result<Option<Guard>> + Send + Sync>;

static GATE: OnceLock<Gate> = OnceLock::new();

/// Installs the gate of this process. The first one stays.
pub fn install(gate: impl Fn(&str) -> anyhow::Result<Option<Guard>> + Send + Sync + 'static) {
    let _ = GATE.set(Box::new(gate));
}

/// Waits for the GPU on behalf of `workload`. None when nothing has to be held.
pub fn enter(workload: &str) -> anyhow::Result<Option<Guard>> {
    GATE.get().map_or(Ok(None), |gate| gate(workload))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    };

    struct Held(Arc<AtomicUsize>);

    impl Drop for Held {
        fn drop(&mut self) {
            self.0.fetch_sub(1, Ordering::SeqCst);
        }
    }

    #[test]
    fn a_solve_holds_what_the_gate_gives_until_it_is_done() {
        let held = Arc::new(AtomicUsize::new(0));
        let counter = Arc::clone(&held);
        install(move |workload| {
            anyhow::ensure!(workload != "refused", "no slot");
            if workload == "unlimited" {
                return Ok(None);
            }
            counter.fetch_add(1, Ordering::SeqCst);
            Ok(Some(Box::new(Held(Arc::clone(&counter)))))
        });
        // A later gate does not replace the host's.
        install(|_| anyhow::bail!("replaced"));
        let guard = enter("cloth.solve").unwrap();
        assert!(guard.is_some());
        assert_eq!(held.load(Ordering::SeqCst), 1);
        drop(guard);
        assert_eq!(held.load(Ordering::SeqCst), 0);
        assert!(enter("unlimited").unwrap().is_none());
        assert!(enter("refused").is_err());
    }
}