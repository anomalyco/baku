//! The backend owns the external compiler process. It stages results
//! privately: returning an output is never permission to replace a live
//! document. Apply an edit through Session::commit with its original base.
use crate::{
    Session,
    route::{self, Capabilities, Requirement, Route, UnknownCommand},
};
use ba_protocol::Request;
use ba_scene_graph::Snapshot;
use std::sync::Arc;

/// Staged resources must clean up on drop, including on stale completion.
/// Only a transient failure of a side-effect-free render can be retried.
pub trait CompilerBackend {
    type Output;
    type Error;
    fn stage(
        &self,
        snapshot: &Arc<Snapshot>,
        request: &Request,
        reason: Requirement,
    ) -> Result<Self::Output, Self::Error>;
    fn retryable(&self, _: &Self::Error) -> bool {
        false
    }
}

#[derive(Debug, thiserror::Error)]
pub enum CompilerError<E> {
    #[error(transparent)]
    Unknown(#[from] UnknownCommand),
    #[error("stale revision {base} (head {head})")]
    Stale { base: u64, head: u64 },
    #[error("compiler failed: {0}")]
    Backend(E),
}

#[derive(Debug)]
pub enum Dispatch<T> {
    NativeCore(Arc<Snapshot>),
    Staged { snapshot: Arc<Snapshot>, output: T },
}

impl Session {
    /// Preflight runs on the exact immutable root used by the backend.
    /// Non-render operations get one attempt, even on transport failure.
    pub fn dispatch<B: CompilerBackend>(
        &self,
        base: u64,
        request: &Request,
        capabilities: &Capabilities,
        backend: &B,
    ) -> Result<Dispatch<B::Output>, CompilerError<B::Error>> {
        let route = route::classify(request, capabilities)?;
        let current = || {
            let snapshot = self.head();
            let head = snapshot.revision();
            if head == base {
                Ok(snapshot)
            } else {
                Err(CompilerError::Stale { base, head })
            }
        };
        let snapshot = current()?;
        let Route::CompilerFallback { reason } = route else {
            return Ok(Dispatch::NativeCore(snapshot));
        };
        let attempt = || backend.stage(&snapshot, request, reason);
        let output = match attempt() {
            Err(e) if route::render(&request.cmd) && backend.retryable(&e) => {
                current()?;
                attempt()
            }
            result => result,
        }
        .map_err(CompilerError::Backend)?;
        current()?;
        Ok(Dispatch::Staged { snapshot, output })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{CommitRequest, Edit};
    use ba_scene_graph::{IDENTITY, Scene};
    use std::cell::RefCell;

    #[derive(Default)]
    struct Probe<'a> {
        pins: RefCell<Vec<Arc<Snapshot>>>,
        fail: usize,
        advance: Option<&'a Session>,
    }
    impl CompilerBackend for Probe<'_> {
        type Output = ();
        type Error = &'static str;
        fn stage(&self, s: &Arc<Snapshot>, _: &Request, _: Requirement) -> Result<(), Self::Error> {
            let mut pins = self.pins.borrow_mut();
            pins.push(s.clone());
            if let Some(session) = self.advance {
                session
                    .commit(CommitRequest {
                        base_revision: s.revision(),
                        actor_id: "other".into(),
                        ops: vec![Edit::AddEntity {
                            id: [4; 16],
                            geometry: [0; 16],
                            transform: IDENTITY,
                        }],
                    })
                    .unwrap();
            }
            if pins.len() <= self.fail {
                Err("transient")
            } else {
                Ok(())
            }
        }
        fn retryable(&self, _: &&'static str) -> bool {
            true
        }
    }

    fn req(name: &str) -> Request {
        Request::new(name, serde_json::json!({}))
    }

    #[test]
    fn retry_only_one_render_on_same_root() {
        let session = Session::new(Scene::default().build().unwrap());
        for (name, fail, attempts, success) in [
            ("script.run", 1, 1, false),
            ("session.open", 1, 1, false),
            ("render.frame", 1, 2, true),
            ("render.sequence", 2, 2, false),
        ] {
            let backend = Probe {
                fail,
                ..Default::default()
            };
            let result = session.dispatch(0, &req(name), &Capabilities::default(), &backend);
            assert_eq!(result.is_ok(), success);
            let pins = backend.pins.borrow();
            assert_eq!(pins.len(), attempts);
            assert!(pins.iter().all(|s| Arc::ptr_eq(s, &pins[0])));
        }
    }

    #[test]
    fn guard_before_effects_and_after_completion() {
        for fail in [0, 1] {
            let session = Session::new(Scene::default().build().unwrap());
            let backend = Probe {
                fail,
                advance: Some(&session),
                ..Default::default()
            };
            let call = |name| session.dispatch(0, &req(name), &Capabilities::default(), &backend);
            assert!(matches!(call("unknown"), Err(CompilerError::Unknown(_))));
            assert!(matches!(call("config.get"), Ok(Dispatch::NativeCore(_))));
            assert!(backend.pins.borrow().is_empty());
            assert!(matches!(
                call("render.frame"),
                Err(CompilerError::Stale { .. })
            ));
            assert!(matches!(
                call("script.run"),
                Err(CompilerError::Stale { .. })
            ));
            assert!(matches!(
                call("config.get"),
                Err(CompilerError::Stale { .. })
            ));
            assert_eq!(backend.pins.borrow().len(), 1);
        }
    }
}
