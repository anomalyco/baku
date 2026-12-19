//! Resolve partial edits against the *base*, not a possibly newer head.
//! SceneStore owns entity stamps, tombstones, validation and the publication CAS.
use crate::{
    SceneStore, Subscription,
    cycles_live::{LiveConfig, LiveRenderer},
    projection::Projection,
};
use ba_scene_graph::{self as graph, Affine, Entity, H, Id, Snapshot, lease::Epoch};
use serde::{Deserialize, Serialize};
use std::sync::{
    Arc, Mutex,
    atomic::{AtomicBool, Ordering},
};

#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CommitRequest {
    pub base_revision: u64,
    pub actor_id: String,
    pub ops: Vec<Edit>,
}

/// Geometry IDs refer to immutable meshes in this document's BSG1 directory.
/// A replacement rebinds just this instance; shared geometry is never mutated.
#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub enum Edit {
    AddEntity {
        id: Id,
        geometry: Id,
        transform: Affine,
    },
    UpdateTransform {
        id: Id,
        transform: Affine,
    },
    ReplaceMesh {
        id: Id,
        geometry: Id,
    },
    RemoveEntity {
        id: Id,
    },
}

#[derive(Debug, Serialize, Deserialize, PartialEq, Eq)]
pub enum Cause {
    StaleBase,
    DeletedIdReuse,
    Invalid(String),
    RevisionExhausted,
}

#[derive(Debug, Serialize, Deserialize, thiserror::Error)]
#[error("{cause:?} at revision {head_revision} (base {base_revision})")]
pub struct ConflictError {
    pub base_revision: u64,
    pub head_revision: u64,
    pub conflicting_entities: Vec<Id>,
    pub cause: Cause,
}

impl From<graph::ConflictError> for ConflictError {
    fn from(e: graph::ConflictError) -> Self {
        use graph::ConflictCause::*;
        Self {
            base_revision: e.base_revision,
            head_revision: e.head_revision,
            conflicting_entities: e.conflicting_entities,
            cause: match e.cause {
                StaleBase => Cause::StaleBase,
                DeletedIdReuse => Cause::DeletedIdReuse,
                Invalid(msg) => Cause::Invalid(msg.into()),
                RevisionExhausted => Cause::RevisionExhausted,
            },
        }
    }
}

#[derive(Debug, Serialize, Deserialize)]
pub struct Receipt {
    pub revision: u64,
    pub root: H,
}

pub struct Session {
    store: SceneStore,
    pub(crate) epoch: Epoch,
    pub(crate) projection: Projection,
    stopped: AtomicBool,
    cycles: Mutex<Option<Arc<LiveRenderer>>>,
    timeline: Mutex<Vec<(u64, i32)>>,
}

impl Session {
    pub fn new(snapshot: Snapshot) -> Self {
        Self::from_store(SceneStore::new(snapshot))
    }
    pub fn store(&self) -> &SceneStore {
        &self.store
    }

    /// Start the session's warm renderer once. Configuration is supplied by
    /// the trusted host; subsequent callers share the same progressive stream.
    pub fn start_cycles(&self, config: LiveConfig) -> anyhow::Result<Arc<LiveRenderer>> {
        let mut slot = self.cycles.lock().unwrap();
        anyhow::ensure!(!self.stopped.load(Ordering::Acquire), "session stopped");
        if let Some(active) = slot.as_ref() {
            if active.config() == &config && !active.is_closed() {
                return Ok(active.clone());
            }
            // Sampling length is fixed for a worker lifetime. A different
            // configuration always gets a newly configured integrator.
            active.stop();
        }
        let live = Arc::new(LiveRenderer::start(&self.store, config)?);
        *slot = Some(live.clone());
        Ok(live)
    }

    pub fn from_store(store: SceneStore) -> Self {
        let snapshot = store.head();
        Self {
            timeline: Mutex::default(),
            projection: Projection::new(&snapshot),
            store,
            epoch: Epoch::default(),
            cycles: Mutex::default(),
            stopped: AtomicBool::new(false),
        }
    }
    pub fn head(&self) -> Arc<Snapshot> {
        self.store.head()
    }
    pub fn pin(&self, revision: u64) -> Option<Arc<Snapshot>> {
        self.store.pin(revision)
    }
    pub fn live_allocations(&self) -> (usize, usize) {
        (self.epoch.live_leases(), self.epoch.live_regions())
    }
    pub fn commit(&self, request: CommitRequest) -> Result<Receipt, ConflictError> {
        let CommitRequest {
            base_revision,
            actor_id,
            ops,
        } = request;
        let reject = |cause, conflicting_entities| ConflictError {
            base_revision,
            head_revision: self.head().revision(),
            cause,
            conflicting_entities,
        };
        if actor_id.trim().is_empty() || actor_id.len() > 128 || ops.is_empty() || ops.len() > 4096
        {
            return Err(reject(
                Cause::Invalid("actor or operation count".into()),
                vec![],
            ));
        }
        let base = self
            .pin(base_revision)
            .ok_or_else(|| reject(Cause::StaleBase, vec![]))?;
        let mut edits = Vec::with_capacity(ops.len());
        for op in ops {
            let invalid = |id, msg: &str| reject(Cause::Invalid(msg.into()), vec![id]);
            let existing = |id| base.entity(id).ok_or_else(|| invalid(id, "unknown entity"));
            let edit = match op {
                Edit::AddEntity {
                    id,
                    geometry,
                    transform,
                } => {
                    if base.entity(id).is_some() {
                        return Err(invalid(id, "entity already exists"));
                    }
                    let mut e = Entity::new(id);
                    e.geometry = geometry;
                    e.transform = transform;
                    e.into()
                }
                Edit::UpdateTransform { id, transform } => {
                    let mut e = existing(id)?;
                    e.transform = transform;
                    e.into()
                }
                Edit::ReplaceMesh { id, geometry } => {
                    let mut e = existing(id)?;
                    if base.mesh(geometry).is_none() {
                        return Err(invalid(id, "unknown mesh"));
                    }
                    e.geometry = geometry;
                    e.into()
                }
                Edit::RemoveEntity { id } => graph::SceneOp::Delete(id),
            };
            edits.push(edit);
        }
        let receipt = self.store.commit(graph::CommitRequest {
            base_revision,
            actor_id,
            ops: edits,
        })?;
        Ok(Receipt {
            revision: receipt.revision,
            root: receipt.root,
        })
    }

    pub(crate) fn subscribe(&self) -> Subscription {
        self.store.subscribe("ui")
    }
    pub(crate) fn stop(&self) {
        self.stopped.store(true, Ordering::Release);
        self.store.notify();
        if let Some(live) = self.cycles.lock().unwrap().take() {
            live.stop();
        }
    }
    pub(crate) fn wait(&self, cursor: u64) -> bool {
        self.store.wait(cursor, &self.stopped)
    }
}

impl Session {
    // For a static graph the UI playhead is presentation state. It gets a
    // revision for ordering but does not change evaluated geometry or time.
    pub(crate) fn set_frame(&self, frame: i32) -> std::io::Result<u64> {
        let mut timeline = self.timeline.lock().unwrap();
        let receipt = self.store.touch("ui.frame").map_err(crate::ipc::invalid)?;
        timeline.push((receipt.revision, frame));
        drop(timeline);
        Ok(receipt.revision)
    }

    pub(crate) fn snapshot(
        &self,
        out: &mut impl std::io::Write,
        id: u32,
        scene: &Snapshot,
        delta: Option<&graph::RevisionDelta>,
        previous: Option<&Snapshot>,
        prelude: Option<Vec<u8>>,
    ) -> std::io::Result<()> {
        let frame = {
            let timeline = self.timeline.lock().unwrap();
            let idx = timeline.partition_point(|(revision, _)| *revision <= scene.revision());
            let start = self.store.timing(scene.revision());
            let (revision, frame) = timeline[..idx]
                .last()
                .copied()
                .filter(|(r, _)| *r > start.0)
                .unwrap_or(start);
            (delta.is_none() || revision == scene.revision()).then_some(frame)
        };
        self.projection
            .snapshot_at(out, id, scene, delta, previous, (frame, prelude))
    }
}

impl Drop for Session {
    fn drop(&mut self) {
        if let Some(live) = self.cycles.get_mut().unwrap().take() {
            live.stop();
        }
    }
}
