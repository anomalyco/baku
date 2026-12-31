//! BSG1's entity editor deliberately has a fixed resource directory. Each
//! evaluated directory starts a new editor epoch. Pins, tombstones and the
//! ordered delta cursor span epochs, including for already connected clients.
use crate::scene;
use anyhow::{Result, ensure};
use ba_data_abi::scene_graph::{
    self as graph, CommitReceipt, CommitRequest, ConflictCause, ConflictError, Id, RevisionDelta,
    SceneOp, Snapshot,
};
use std::{
    collections::{BTreeMap, HashSet},
    sync::{
        Arc, Condvar, Mutex, RwLock, Weak,
        atomic::{AtomicBool, AtomicU64, Ordering},
    },
    time::Duration,
};

struct History {
    editor: graph::SceneStore,
    start: u64,
    timing: BTreeMap<u64, i32>,
    previous: BTreeMap<u64, Arc<Snapshot>>,
    deleted: HashSet<Id>,
    log: Mutex<Log>,
}

// Only Arc handles are copied. Writers still use the graph's multi-writer
// commit CAS; consumers share one cursor that indexes each delta once.
struct Log {
    source: graph::Subscription,
    entries: BTreeMap<u64, Arc<RevisionDelta>>,
}

impl Log {
    fn advance(&mut self, through: u64) {
        while self.source.cursor() < through {
            let Some(delta) = self.source.try_recv() else {
                break;
            };
            self.entries.insert(delta.revision, delta);
        }
    }
}

type Listener = Weak<Mutex<Option<std::task::Waker>>>;

struct Inner {
    history: RwLock<History>,
    wake: Condvar,
    sleep: Mutex<()>,
    listeners: Mutex<Vec<Listener>>,
    cursors: Mutex<Vec<Weak<AtomicU64>>>,
}

impl Inner {
    fn register_cursor(&self, cursor: &Arc<AtomicU64>) {
        let mut cursors = self.cursors.lock().unwrap();
        cursors.retain(|weak| weak.strong_count() > 0);
        cursors.push(Arc::downgrade(cursor));
    }

    fn min_live_cursor(&self) -> Option<u64> {
        let mut cursors = self.cursors.lock().unwrap();
        let mut min = None;
        cursors.retain(|weak| {
            let Some(cursor) = weak.upgrade() else {
                return false;
            };
            let value = cursor.load(Ordering::Acquire);
            if value != u64::MAX {
                min = Some(min.map_or(value, |current: u64| current.min(value)));
            }
            true
        });
        min
    }

    fn prune_superseded_epochs(&self, state: &mut History) {
        let keep_from = self
            .min_live_cursor()
            .map_or(state.start, |cursor| cursor.saturating_sub(1).min(state.start));
        state.previous.retain(|&revision, _| revision >= keep_from);
        {
            let log = state
                .log
                .get_mut()
                .unwrap_or_else(|error| error.into_inner());
            let delta_floor = self.min_live_cursor().unwrap_or(state.start);
            log.entries.retain(|&revision, _| revision > delta_floor);
        }
        let timing_floor = state
            .timing
            .range(..=keep_from)
            .next_back()
            .map(|(&revision, _)| revision);
        state
            .timing
            .retain(|&revision, _| revision > keep_from || Some(revision) == timing_floor);
    }
}

#[derive(Clone)]
pub struct SceneStore(Arc<Inner>);

impl SceneStore {
    pub fn new(snapshot: Snapshot) -> Self {
        let start = snapshot.revision();
        let frame = snapshot.root_record().frame;
        let editor = graph::SceneStore::new(snapshot);
        let source = editor.subscribe("core");
        Self(Arc::new(Inner {
            history: RwLock::new(History {
                editor,
                start,
                timing: BTreeMap::from([(start, frame)]),
                previous: BTreeMap::new(),
                deleted: HashSet::new(),
                log: Mutex::new(Log {
                    source,
                    entries: BTreeMap::new(),
                }),
            }),
            wake: Condvar::new(),
            sleep: Mutex::new(()),
            listeners: Mutex::default(),
            cursors: Mutex::default(),
        }))
    }

    pub fn head(&self) -> Arc<Snapshot> {
        self.0.history.read().unwrap().editor.head()
    }

    pub fn pin(&self, revision: u64) -> Option<Arc<Snapshot>> {
        let state = self.0.history.read().unwrap();
        if revision < state.start {
            state.previous.get(&revision).cloned()
        } else {
            state.editor.pin(revision)
        }
    }

    pub(crate) fn hold_cursor(&self, initial: u64) -> Arc<AtomicU64> {
        let cursor = Arc::new(AtomicU64::new(initial));
        self.0.register_cursor(&cursor);
        cursor
    }

    #[allow(dead_code)]
    pub(crate) fn oldest_retained_revision(&self) -> u64 {
        let state = self.0.history.read().unwrap();
        state
            .previous
            .keys()
            .next()
            .copied()
            .unwrap_or(state.start)
            .min(state.start)
    }

    pub(crate) fn since(&self, cursor: u64) -> Subscription {
        let _state = self.0.history.read().unwrap();
        let cursor = self.hold_cursor(cursor);
        Subscription {
            store: self.clone(),
            cursor,
        }
    }

    pub fn subscribe(&self, _name: &str) -> Subscription {
        let state = self.0.history.read().unwrap();
        let cursor = self.hold_cursor(state.editor.head().revision());
        drop(state);
        Subscription {
            store: self.clone(),
            cursor,
        }
    }

    pub(crate) fn touch(&self, actor: &str) -> Result<CommitReceipt, ConflictError> {
        let state = self.0.history.read().unwrap();
        let receipt = state.editor.commit(CommitRequest {
            base_revision: state.editor.head().revision(),
            actor_id: actor.into(),
            ops: vec![],
        })?;
        drop(state);
        self.notify();
        Ok(receipt)
    }

    #[allow(dead_code)]
    pub(crate) fn timing(&self, revision: u64) -> (u64, i32) {
        let state = self.0.history.read().unwrap();
        let (&start, &frame) = state.timing.range(..=revision).next_back().unwrap();
        (start, frame)
    }

    pub fn commit(&self, request: CommitRequest) -> Result<CommitReceipt, ConflictError> {
        self.commit_as(request, graph::ActorRole::Other, vec![])
    }

    pub fn commit_as(
        &self,
        request: CommitRequest,
        role: graph::ActorRole,
        fields: Vec<graph::FieldEdit>,
    ) -> Result<CommitReceipt, ConflictError> {
        let state = self.0.history.read().unwrap();
        let stale = request.base_revision < state.start;
        let conflicts: Vec<_> = request
            .ops
            .iter()
            .filter(|op| stale || matches!(op, SceneOp::Put(e) if state.deleted.contains(&e.id)))
            .map(SceneOp::id)
            .chain(fields.iter().filter(|_| stale).map(graph::FieldEdit::id))
            .collect();
        if stale || !conflicts.is_empty() {
            return Err(ConflictError {
                base_revision: request.base_revision,
                head_revision: state.editor.head().revision(),
                conflicting_entities: conflicts,
                cause: if stale {
                    ConflictCause::StaleBase
                } else {
                    ConflictCause::DeletedIdReuse
                },
            });
        }
        let receipt = state.editor.commit_as(request, role, fields)?;
        drop(state);
        self.notify();
        Ok(receipt)
    }

    /// Stage expensive evaluation and validation outside the publication lock.
    /// A resource edit reads the whole snapshot; never rebase it across a writer.
    pub fn publish(&self, base: u64, actor: &str, snapshot: Snapshot) -> Result<CommitReceipt> {
        let before = self.head();
        ensure!(before.revision() == base, "stale evaluation base {base}");
        let revision = base
            .checked_add(1)
            .ok_or_else(|| anyhow::anyhow!("revision exhausted"))?;
        let next = retag(snapshot, revision)?;
        let mut delta = RevisionDelta {
            revision,
            parent_revision: base,
            actor_id: actor.into(),
            root: next.root(),
            checkout_from: None,
            actor_role: graph::ActorRole::Other,
            changed_fields: vec![],
            superseded: vec![],
            added_entities: vec![],
            modified_entities: vec![],
            removed_entities: vec![],
            changed_slabs: next.diff(&before).collect(),
        };
        let old_root = before.root_record();
        let new_root = next.root_record();
        let materials_changed = old_root.materials != new_root.materials;
        let bindings_changed = old_root.cameras != new_root.cameras
            || old_root.lights != new_root.lights
            || old_root.render != new_root.render;
        for entity in scene::entities(&next) {
            match before.entity(entity.id) {
                None => delta.added_entities.push(entity.id),
                Some(old)
                    if bindings_changed
                        || old != entity
                        || (entity.geometry != [0; 16]
                            && (materials_changed
                                || before.mesh(entity.geometry) != next.mesh(entity.geometry))) =>
                {
                    delta.modified_entities.push(entity.id)
                }
                _ => (),
            }
        }
        for old in scene::entities(&before) {
            if next.entity(old.id).is_none() {
                delta.removed_entities.push(old.id);
            }
        }
        let receipt = CommitReceipt {
            revision,
            root: next.root(),
            bytes_written: delta
                .changed_slabs
                .iter()
                .map(|h| next.bytes(*h).unwrap().len())
                .sum(),
            changed_slabs: delta.changed_slabs.clone(),
        };
        let editor = graph::SceneStore::new(next);
        let mut state = self.0.history.write().unwrap();
        ensure!(
            state.editor.head().revision() == base,
            "commit raced evaluation at {base}"
        );
        let History {
            start,
            editor: old,
            timing,
            previous,
            deleted,
            log,
        } = &mut *state;
        let log = log.get_mut().unwrap();
        log.advance(base);
        for (_, change) in log.entries.range((
            std::ops::Bound::Excluded(*start),
            std::ops::Bound::Included(base),
        )) {
            deleted.extend(&change.removed_entities);
        }
        ensure!(
            !delta.added_entities.iter().any(|id| deleted.contains(id)),
            "deleted entity ID reuse"
        );
        deleted.extend(&delta.removed_entities);
        for rev in *start..=base {
            previous.insert(rev, old.pin(rev).unwrap());
        }
        log.entries.insert(revision, Arc::new(delta));
        log.source = editor.subscribe("core");
        if old_root.document_id != new_root.document_id
            || old_root.scene_id != new_root.scene_id
            || old_root.frame != new_root.frame
            || actor == "blend.load"
        {
            timing.insert(revision, new_root.frame);
        }
        *old = editor;
        *start = revision;
        self.0.prune_superseded_epochs(&mut state);
        drop(state);
        self.notify();
        Ok(receipt)
    }

    pub(crate) fn notify(&self) {
        let _guard = self.0.sleep.lock().unwrap();
        self.0.wake.notify_all();
        drop(_guard);
        let listeners = std::mem::take(&mut *self.0.listeners.lock().unwrap());
        for listener in listeners {
            if let Some(listener) = listener.upgrade() {
                let wake = listener.lock().unwrap().take();
                if let Some(waker) = wake {
                    waker.wake();
                }
            }
        }
    }

    #[allow(dead_code)]
    pub(crate) fn wait(&self, cursor: u64, stop: &AtomicBool) -> bool {
        let _guard = self
            .0
            .wake
            .wait_timeout_while(self.0.sleep.lock().unwrap(), Duration::from_secs(1), |_| {
                !stop.load(Ordering::Acquire) && self.head().revision() == cursor
            })
            .unwrap();
        !stop.load(Ordering::Acquire)
    }
}

// Retag a validated snapshot in O(1), including its lease descriptor,
// without replaying scene edits or advancing transient history.
pub(crate) fn retag(snapshot: Snapshot, revision: u64) -> Result<Snapshot> {
    if snapshot.revision() == revision {
        return Ok(snapshot);
    }
    ensure!(
        snapshot.revision() <= revision,
        "snapshot is ahead of target revision"
    );
    snapshot.with_revision(revision).map_err(Into::into)
}

pub struct Subscription {
    store: SceneStore,
    cursor: Arc<AtomicU64>,
}

impl Subscription {
    pub fn cursor(&self) -> u64 {
        self.cursor.load(Ordering::Acquire)
    }
    /// Single outstanding waiter per cursor. Register before the final check
    /// to avoid missing a publication; dropping the future releases its waker.
    pub async fn recv(&mut self) -> Arc<RevisionDelta> {
        let slot = Arc::new(Mutex::new(None));
        std::future::poll_fn(|cx| {
            if let Some(delta) = self.try_recv() {
                return std::task::Poll::Ready(delta);
            }
            {
                let mut listeners = self.store.0.listeners.lock().unwrap();
                let mut wake = slot.lock().unwrap();
                if wake.is_none() {
                    listeners.retain(|l| l.strong_count() > 0);
                    listeners.push(Arc::downgrade(&slot));
                }
                *wake = Some(cx.waker().clone());
            }
            self.try_recv()
                .map_or(std::task::Poll::Pending, std::task::Poll::Ready)
        })
        .await
    }

    pub fn try_recv(&mut self) -> Option<Arc<RevisionDelta>> {
        let next = self.cursor().checked_add(1)?;
        let state = self.store.0.history.read().unwrap();
        let mut log = state.log.lock().unwrap();
        log.advance(next);
        let change = log.entries.get(&next)?.clone();
        self.cursor.store(next, Ordering::Release);
        Some(change)
    }
}