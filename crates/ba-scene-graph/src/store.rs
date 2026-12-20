//! Lock-free MVCC scene store with persistent history, optimistic multi-writer
//! commits and ordered, loss-free delta subscriptions.
//!
//! # Design and tradeoffs
//!
//! All mutable coordinates live in one immutable `VersionState` published
//! through an `ArcSwap`. Readers (`head`, `pin`, `subscribe`, `try_recv`) load an
//! `Arc` with no locks. Writers optimistically build a new state with
//! persistent `im` maps and publish it with a whole-state compare-and-swap.
//! Losing writers retry against the new head. The algorithm is lock-free
//! (some writer always makes progress), not wait-free: a repeatedly losing
//! writer can retry indefinitely.
//!
//! `Snapshot::apply` owns incremental validation and persistent entity
//! storage, so commits never copy the full scene. History snapshots and
//! deltas are retained for every revision to provide O(1) undo/redo checkout
//! and loss-free slow subscribers. Memory therefore grows with commit count;
//! external slab regions and any future history compaction are outside this
//! module.
//!
//! Stale writes merge on their field-level write sets. Deletes, reuse of
//! tombstoned IDs and checkout transitions retain their stronger barriers.
//!
//! Checkout swaps in a historical snapshot's root at a fresh monotonic
//! revision in O(1) via an empty `Snapshot::apply` retag. Its delta carries the
//! new root and empty entity/slab lists; consumers detect the root change and
//! resync from a pinned snapshot. Commits whose base predates the most recent
//! checkout check each intervening checkout transition for the touched IDs
//! as well as their last write stamps. This catches edit/undo and undo/redo ABA. `Snapshot::apply` errors are reported as
//! `ConflictCause::Invalid` because `commit` returns only `ConflictError`.

use std::result::Result;
use std::sync::Arc;

use arc_swap::{ArcSwap, Guard};
use im::HashMap;

use crate::{Entity, Error, FieldEdit, H, Id, Snapshot};
#[path = "merge.rs"]
mod merge;
pub use merge::ActorRole;

/// A single scene mutation accepted by `Snapshot::apply` and the store.
#[derive(Debug, Clone)]
pub enum SceneOp {
    Put(Box<Entity>),
    Delete(Id),
}

impl From<Entity> for SceneOp {
    fn from(entity: Entity) -> Self {
        Self::Put(Box::new(entity))
    }
}

impl SceneOp {
    /// The entity ID addressed by this operation.
    pub fn id(&self) -> Id {
        match self {
            Self::Put(entity) => entity.id,
            Self::Delete(id) => *id,
        }
    }
}

/// Request passed to `SceneStore::commit`.
#[derive(Debug, Clone)]
pub struct CommitRequest {
    pub base_revision: u64,
    pub actor_id: String,
    pub ops: Vec<SceneOp>,
}

/// Successful commit result.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CommitReceipt {
    pub revision: u64,
    pub root: H,
    pub changed_slabs: Vec<H>,
    pub bytes_written: usize,
}

/// Why a commit was rejected.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ConflictCause {
    /// The base revision is unknown, ahead of head, or stale for a touched ID.
    StaleBase,
    /// A `Put` would create an ID that was already seen and is absent from head.
    DeletedIdReuse,
    /// Incremental validation rejected the operations.
    Invalid(&'static str),
    /// The monotonic revision counter cannot advance.
    RevisionExhausted,
}

impl std::fmt::Display for ConflictCause {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::StaleBase => formatter.write_str("stale base revision"),
            Self::DeletedIdReuse => formatter.write_str("deleted ID reuse"),
            Self::Invalid(reason) => write!(formatter, "invalid operation: {reason}"),
            Self::RevisionExhausted => formatter.write_str("revision counter exhausted"),
        }
    }
}

/// Rejected commit with the conflicting entity IDs.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ConflictError {
    pub base_revision: u64,
    pub head_revision: u64,
    pub conflicting_entities: Vec<Id>,
    pub cause: ConflictCause,
}

impl ConflictError {
    fn new(
        base_revision: u64,
        head_revision: u64,
        conflicting_entities: Vec<Id>,
        cause: ConflictCause,
    ) -> Self {
        Self {
            base_revision,
            head_revision,
            conflicting_entities,
            cause,
        }
    }
}

impl std::fmt::Display for ConflictError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            formatter,
            "{} (base revision {}, head revision {}, {} conflicting entities)",
            self.cause,
            self.base_revision,
            self.head_revision,
            self.conflicting_entities.len()
        )
    }
}

impl std::error::Error for ConflictError {}

/// Ordered notification for one published revision.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RevisionDelta {
    pub actor_role: ActorRole,
    pub changed_fields: Vec<(Id, String)>,
    pub superseded: Vec<(Id, String)>,
    pub revision: u64,
    pub parent_revision: u64,
    pub actor_id: String,
    /// On checkout, reload this root instead of replaying per-entity lists.
    pub checkout_from: Option<u64>,
    pub root: H,
    pub added_entities: Vec<Id>,
    pub modified_entities: Vec<Id>,
    pub removed_entities: Vec<Id>,
    pub changed_slabs: Vec<H>,
}

struct VersionState {
    head: u64,
    checkouts: im::Vector<u64>,
    snapshots: HashMap<u64, Arc<Snapshot>>,
    deltas: HashMap<u64, Arc<RevisionDelta>>,
    /// Last revision that wrote each ID, including delete tombstones.
    last_modified: HashMap<Id, u64>,
    fields: merge::Stamps,
}

struct StoreInner {
    state: ArcSwap<VersionState>,
}

/// Multi-writer MVCC store. Cloning shares the same store.
#[derive(Clone)]
pub struct SceneStore {
    inner: Arc<StoreInner>,
}

impl SceneStore {
    /// Creates a store whose initial snapshot is the starting revision
    /// (normally revision 0 from an empty scene).
    pub fn new(initial: Snapshot) -> Self {
        let revision = initial.revision();
        let initial = Arc::new(initial);
        let mut snapshots = HashMap::new();
        snapshots.insert(revision, initial);
        let state = VersionState {
            head: revision,
            checkouts: im::Vector::new(),
            snapshots,
            deltas: HashMap::new(),
            last_modified: HashMap::new(),
            fields: HashMap::new(),
        };
        Self {
            inner: Arc::new(StoreInner {
                state: ArcSwap::from_pointee(state),
            }),
        }
    }

    /// Current head snapshot.
    pub fn head(&self) -> Arc<Snapshot> {
        let state = self.inner.state.load_full();
        state
            .snapshots
            .get(&state.head)
            .cloned()
            .expect("head snapshot is always retained")
    }

    /// Pins a retained historical revision.
    pub fn pin(&self, revision: u64) -> Option<Arc<Snapshot>> {
        let state = self.inner.state.load_full();
        state.snapshots.get(&revision).cloned()
    }

    /// Commits operations against `base_revision`, rebasing disjoint stale
    /// commits onto the current head.
    pub fn commit(&self, request: CommitRequest) -> Result<CommitReceipt, ConflictError> {
        self.commit_as(request, ActorRole::Other, vec![])
    }

    pub fn commit_as(
        &self,
        request: CommitRequest,
        role: ActorRole,
        fields: Vec<FieldEdit>,
    ) -> Result<CommitReceipt, ConflictError> {
        let CommitRequest {
            base_revision,
            actor_id,
            ops,
        } = request;
        let mut current = self.inner.state.load_full();
        loop {
            let head = current.head;
            let head_snapshot = current.snapshots.get(&head).cloned().ok_or_else(|| {
                ConflictError::new(
                    base_revision,
                    head,
                    Vec::new(),
                    ConflictCause::Invalid("head snapshot missing"),
                )
            })?;

            let plan = current.plan(base_revision, role, &ops, &fields)?;

            let new_revision = head.checked_add(1).ok_or_else(|| {
                ConflictError::new(
                    base_revision,
                    head,
                    Vec::new(),
                    ConflictCause::RevisionExhausted,
                )
            })?;
            let (added_entities, mut modified_entities, removed_entities) =
                collect_changes(&head_snapshot, &plan.ops);
            for edit in &plan.fields {
                if !matches!(edit, FieldEdit::AddMaterial(..))
                    && head_snapshot.entity(edit.id()).is_some()
                {
                    modified_entities.push(edit.id());
                }
            }
            modified_entities.sort_unstable();
            modified_entities.dedup();
            let stamps = current.stamped(&plan, new_revision, role);

            let (snapshot, changed_slabs, bytes_written) =
                match head_snapshot.apply_fields(new_revision, &plan.ops, &plan.fields) {
                    Ok(applied) => applied,
                    Err(error) => {
                        return Err(ConflictError::new(
                            base_revision,
                            head,
                            Vec::new(),
                            cause_from_error(error),
                        ));
                    }
                };
            let root = snapshot.root();
            let snapshot = Arc::new(snapshot);
            let delta = Arc::new(RevisionDelta {
                revision: new_revision,
                parent_revision: head,
                actor_id: actor_id.clone(),
                actor_role: role,
                checkout_from: None,
                changed_fields: plan.changes,
                superseded: plan.superseded,
                root,
                added_entities,
                modified_entities,
                removed_entities,
                changed_slabs: changed_slabs.clone(),
            });

            let mut snapshots = current.snapshots.clone();
            snapshots.insert(new_revision, snapshot);
            let mut deltas = current.deltas.clone();
            deltas.insert(new_revision, delta);
            let mut last_modified = current.last_modified.clone();
            for id in plan.ops.iter().map(SceneOp::id).chain(
                plan.fields
                    .iter()
                    .filter(|edit| !matches!(edit, FieldEdit::AddMaterial(..)))
                    .map(FieldEdit::id),
            ) {
                last_modified.insert(id, new_revision);
            }
            let next = Arc::new(VersionState {
                head: new_revision,
                checkouts: current.checkouts.clone(),
                snapshots,
                deltas,
                last_modified,
                fields: stamps,
            });
            let previous = Guard::into_inner(self.inner.state.compare_and_swap(&current, next));
            if Arc::ptr_eq(&previous, &current) {
                return Ok(CommitReceipt {
                    revision: new_revision,
                    root,
                    changed_slabs,
                    bytes_written,
                });
            }
            current = previous;
        }
    }

    /// Swaps the head root to a historical revision at a fresh monotonic
    /// revision. Returns the retagged snapshot for the new head revision.
    pub fn checkout_revision(&self, revision: u64) -> Result<Arc<Snapshot>, Error> {
        let mut current = self.inner.state.load_full();
        loop {
            let head = current.head;
            let Some(target) = current.snapshots.get(&revision).cloned() else {
                return Err(Error::Invalid("unknown revision"));
            };
            if revision == head {
                return Ok(target);
            }
            let new_revision = head
                .checked_add(1)
                .ok_or(Error::Invalid("revision counter exhausted"))?;
            let (snapshot, _, _) = target.apply(new_revision, &[])?;
            let snapshot = Arc::new(snapshot);
            let delta = Arc::new(RevisionDelta {
                revision: new_revision,
                parent_revision: head,
                actor_id: "checkout".to_owned(),
                actor_role: ActorRole::Other,
                checkout_from: Some(revision),
                changed_fields: vec![],
                superseded: vec![],
                root: snapshot.root(),
                added_entities: Vec::new(),
                modified_entities: Vec::new(),
                removed_entities: Vec::new(),
                changed_slabs: Vec::new(),
            });
            let mut snapshots = current.snapshots.clone();
            snapshots.insert(new_revision, snapshot.clone());
            let mut deltas = current.deltas.clone();
            deltas.insert(new_revision, delta);
            let next = Arc::new(VersionState {
                head: new_revision,
                checkouts: {
                    let mut v = current.checkouts.clone();
                    v.push_back(new_revision);
                    v
                },
                snapshots,
                deltas,
                last_modified: current.last_modified.clone(),
                fields: current.fields.clone(),
            });
            let previous = Guard::into_inner(self.inner.state.compare_and_swap(&current, next));
            if Arc::ptr_eq(&previous, &current) {
                return Ok(snapshot);
            }
            current = previous;
        }
    }

    /// Creates an independent delta cursor starting after the current head.
    pub fn subscribe(&self, subscriber_id: impl Into<String>) -> Subscription {
        let state = self.inner.state.load_full();
        Subscription {
            store: Arc::clone(&self.inner),
            subscriber_id: subscriber_id.into(),
            cursor: state.head,
        }
    }
}

/// Independent non-blocking cursor over the ordered revision delta log.
pub struct Subscription {
    store: Arc<StoreInner>,
    subscriber_id: String,
    cursor: u64,
}

impl Subscription {
    /// Subscriber identifier supplied at subscription time.
    pub fn subscriber_id(&self) -> &str {
        &self.subscriber_id
    }

    /// Revision of the last delivered delta (or the head at subscribe time).
    pub fn cursor(&self) -> u64 {
        self.cursor
    }

    /// Returns the next delta in revision order without blocking, or `None`
    /// when caught up.
    pub fn try_recv(&mut self) -> Option<Arc<RevisionDelta>> {
        let state = self.store.state.load_full();
        let next = self.cursor.checked_add(1)?;
        if next > state.head {
            return None;
        }
        let delta = state.deltas.get(&next).cloned()?;
        self.cursor = next;
        Some(delta)
    }
}

fn collect_changes(head: &Snapshot, ops: &[SceneOp]) -> (Vec<Id>, Vec<Id>, Vec<Id>) {
    let mut added = Vec::new();
    let mut modified = Vec::new();
    let mut removed = Vec::new();
    for op in ops {
        match op {
            SceneOp::Put(entity) => {
                if head.entity(entity.id).is_some() {
                    modified.push(entity.id);
                } else {
                    added.push(entity.id);
                }
            }
            SceneOp::Delete(id) => {
                if head.entity(*id).is_some() {
                    removed.push(*id);
                }
            }
        }
    }
    (added, modified, removed)
}

fn cause_from_error(error: Error) -> ConflictCause {
    match error {
        Error::Invalid(reason) => ConflictCause::Invalid(reason),
        Error::Size => ConflictCause::Invalid("snapshot size limit exceeded"),
        _ => ConflictCause::Invalid("snapshot rejected operations"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Scene;
    use std::thread;

    const A: Id = [1; 16];
    const B: Id = [2; 16];
    const C: Id = [3; 16];
    const D: Id = [4; 16];

    fn empty_store() -> SceneStore {
        SceneStore::new(Scene::default().build().expect("empty snapshot"))
    }

    fn put(id: Id, x: f32) -> SceneOp {
        let mut entity = Entity::new(id);
        entity.transform[0] = x;
        SceneOp::from(entity)
    }

    fn commit(
        store: &SceneStore,
        base_revision: u64,
        ops: Vec<SceneOp>,
    ) -> Result<CommitReceipt, ConflictError> {
        store.commit(CommitRequest {
            base_revision,
            actor_id: "test".to_owned(),
            ops,
        })
    }

    #[test]
    fn stale_disjoint_rebase_and_conflict() {
        let store = empty_store();
        let mut sub = store.subscribe("cursor");

        let first = commit(&store, 0, vec![put(A, 1.0)]).expect("first commit");
        assert_eq!(first.revision, 1);
        assert!(first.bytes_written > 0);

        let second = commit(&store, 0, vec![put(B, 2.0)]).expect("disjoint stale rebase");
        assert_eq!(second.revision, 2);
        assert_eq!(store.head().revision(), 2);
        assert!(store.head().entity(A).is_some());
        assert!(store.head().entity(B).is_some());

        let third = commit(&store, 2, vec![put(A, 9.0)]).expect("update A");
        assert_eq!(third.revision, 3);

        let conflict = commit(&store, 1, vec![put(A, 4.0), put(C, 3.0)])
            .expect_err("stale overlapping commit");
        assert_eq!(conflict.base_revision, 1);
        assert_eq!(conflict.head_revision, 3);
        assert_eq!(conflict.cause, ConflictCause::StaleBase);
        assert_eq!(conflict.conflicting_entities, vec![A]);

        let fourth = commit(&store, 1, vec![put(C, 3.0)]).expect("stale disjoint C");
        assert_eq!(fourth.revision, 4);

        let first_delta = sub.try_recv().expect("delta 1");
        assert_eq!(first_delta.revision, 1);
        assert_eq!(first_delta.parent_revision, 0);
        assert_eq!(first_delta.root, first.root);
        assert_eq!(first_delta.actor_id, "test");
        assert_eq!(first_delta.added_entities, vec![A]);
        assert!(first_delta.modified_entities.is_empty());
        assert!(first_delta.removed_entities.is_empty());
        assert_eq!(first_delta.changed_slabs, first.changed_slabs);

        let second_delta = sub.try_recv().expect("delta 2");
        assert_eq!(second_delta.revision, 2);
        assert_eq!(second_delta.parent_revision, 1);
        assert_eq!(second_delta.added_entities, vec![B]);

        let third_delta = sub.try_recv().expect("delta 3");
        assert_eq!(third_delta.revision, 3);
        assert_eq!(third_delta.parent_revision, 2);
        assert_eq!(third_delta.modified_entities, vec![A]);

        let fourth_delta = sub.try_recv().expect("delta 4");
        assert_eq!(fourth_delta.revision, 4);
        assert_eq!(fourth_delta.parent_revision, 3);
        assert_eq!(fourth_delta.added_entities, vec![C]);
        assert!(sub.try_recv().is_none());
    }

    #[test]
    fn aba_checkout_and_stale_base() {
        let store = empty_store();
        let revision_zero = store.pin(0).expect("initial revision");
        let mut sub = store.subscribe("cursor");

        let first = commit(&store, 0, vec![put(A, 1.0)]).expect("put A");
        let second = commit(&store, 1, vec![put(B, 2.0)]).expect("put B");

        let checked_out = store.checkout_revision(0).expect("checkout rev 0");
        assert_eq!(checked_out.revision(), 3);
        assert_eq!(checked_out.root(), revision_zero.root());
        assert!(checked_out.entity(A).is_none());
        assert_eq!(store.head().revision(), 3);
        assert_eq!(store.head().root(), revision_zero.root());
        assert_eq!(store.pin(1).expect("pin 1").root(), first.root);
        assert_eq!(store.pin(2).expect("pin 2").root(), second.root);

        let d1 = sub.try_recv().expect("delta 1");
        assert_eq!((d1.revision, d1.parent_revision), (1, 0));
        let d2 = sub.try_recv().expect("delta 2");
        assert_eq!((d2.revision, d2.parent_revision), (2, 1));
        let d3 = sub.try_recv().expect("checkout delta");
        assert_eq!((d3.revision, d3.parent_revision), (3, 2));
        assert_eq!(d3.root, revision_zero.root());
        assert_eq!(d3.checkout_from, Some(0));
        assert!(d3.added_entities.is_empty());
        assert!(d3.modified_entities.is_empty());
        assert!(d3.removed_entities.is_empty());
        assert!(d3.changed_slabs.is_empty());
        assert!(sub.try_recv().is_none());

        let conflict =
            commit(&store, 2, vec![SceneOp::Delete(A)]).expect_err("stale delete after checkout");
        assert_eq!(conflict.cause, ConflictCause::StaleBase);
        assert_eq!(conflict.conflicting_entities, vec![A]);

        let rebased = commit(&store, 2, vec![put(C, 3.0)]).expect("disjoint after checkout");
        assert_eq!(rebased.revision, 4);

        let undo = store.checkout_revision(1).expect("undo to rev 1");
        assert_eq!(undo.revision(), 5);
        assert_eq!(undo.root(), first.root);
        assert!(undo.entity(A).is_some());
        assert!(undo.entity(C).is_none());

        let redo = store.checkout_revision(3).expect("redo to rev 3");
        assert_eq!(redo.revision(), 6);
        assert_eq!(redo.root(), revision_zero.root());
        assert!(redo.entity(A).is_none());

        assert!(store.checkout_revision(99).is_err());
    }

    #[test]
    fn deleted_ids_are_not_reused() {
        let store = empty_store();
        let first = commit(&store, 0, vec![put(D, 1.0)]).expect("put D");
        assert_eq!(first.revision, 1);
        let second = commit(&store, 1, vec![SceneOp::Delete(D)]).expect("delete D");
        assert_eq!(second.revision, 2);
        assert!(store.head().entity(D).is_none());

        let conflict = commit(&store, 2, vec![put(D, 2.0)]).expect_err("reuse deleted ID");
        assert_eq!(conflict.cause, ConflictCause::DeletedIdReuse);
        assert_eq!(conflict.conflicting_entities, vec![D]);

        let restored = store.checkout_revision(1).expect("undo delete");
        assert_eq!(restored.revision(), 3);
        assert!(restored.entity(D).is_some());
        let edited = commit(&store, 3, vec![put(D, 4.0)]).expect("edit restored entity");
        assert_eq!(edited.revision, 4);
        assert_eq!(
            store.head().entity(D).expect("restored entity").transform[0],
            4.0
        );
    }

    #[test]
    fn concurrent_disjoint_commits_keep_order() {
        let store = Arc::new(empty_store());
        let mut sub = store.subscribe("cursor");
        let mut handles = Vec::new();
        for tag in 1..=8u8 {
            let store = Arc::clone(&store);
            handles.push(thread::spawn(move || {
                let id = [tag; 16];
                store
                    .commit(CommitRequest {
                        base_revision: 0,
                        actor_id: format!("writer-{tag}"),
                        ops: vec![put(id, f32::from(tag))],
                    })
                    .expect("disjoint writer succeeds")
                    .revision
            }));
        }
        let mut revisions: Vec<u64> = handles
            .into_iter()
            .map(|handle| handle.join().expect("writer joined"))
            .collect();
        revisions.sort_unstable();
        assert_eq!(revisions, (1u64..=8).collect::<Vec<_>>());
        assert_eq!(store.head().revision(), 8);
        for tag in 1..=8u8 {
            assert!(store.head().entity([tag; 16]).is_some());
        }

        let mut seen = Vec::new();
        while let Some(delta) = sub.try_recv() {
            seen.push((delta.revision, delta.parent_revision));
        }
        assert_eq!(
            seen.iter()
                .map(|(revision, _)| *revision)
                .collect::<Vec<_>>(),
            (1u64..=8).collect::<Vec<_>>()
        );
        for pair in seen.windows(2) {
            assert_eq!(pair[0].0, pair[1].1);
        }
        assert!(sub.try_recv().is_none());
    }

    #[test]
    fn put_rebases_only_the_fields_changed_from_base() {
        let store = empty_store();
        commit(&store, 0, vec![put(A, 1.)]).unwrap();
        let mut first = store.head().entity(A).unwrap();
        let mut second = first.clone();
        first.transform[3] = 8.;
        second.visibility = 2;
        commit(&store, 1, vec![first.into()]).unwrap();
        commit(&store, 1, vec![second.into()]).unwrap();
        let result = store.head().entity(A).unwrap();
        assert_eq!(result.transform[3], 8.);
        assert_eq!(result.visibility, 2);
        let mut back = result.clone();
        back.transform[3] = 0.;
        commit(&store, 3, vec![back.into()]).unwrap();
        // Even though the value is back at the original, the writer stamp
        // still rejects a concurrent agent-agent overwrite.
        let mut stale = store.pin(1).unwrap().entity(A).unwrap();
        stale.transform[3] = 99.;
        assert_eq!(
            commit(&store, 1, vec![stale.into()])
                .unwrap_err()
                .conflicting_entities,
            [A]
        );
    }

    #[test]
    fn convergent_writes_cannot_transfer_precedence() {
        let store = empty_store();
        commit(&store, 0, vec![put(A, 1.)]).unwrap();
        let edit = |base_revision, role, x| {
            let mut t = crate::IDENTITY;
            t[3] = x;
            store.commit_as(
                CommitRequest {
                    base_revision,
                    actor_id: format!("{role:?}"),
                    ops: vec![],
                },
                role,
                vec![FieldEdit::Transform(A, t)],
            )
        };
        let mut sub = store.subscribe("w");
        edit(1, ActorRole::Agent, 2.).unwrap();
        edit(1, ActorRole::Ui, 2.).unwrap();
        assert!(edit(1, ActorRole::Agent, 3.).is_err());
        assert!(sub.try_recv().unwrap().superseded.is_empty());
        let converged = sub.try_recv().unwrap();
        assert!(converged.changed_fields.is_empty());
        assert!(converged.superseded.is_empty());
        assert!(sub.try_recv().is_none());
    }

    #[test]
    fn checkout_of_an_unrelated_material_and_noop_put_are_not_entity_writes() {
        let store = empty_store();
        commit(&store, 0, vec![put(A, 1.)]).unwrap();
        store
            .commit_as(
                CommitRequest {
                    base_revision: 1,
                    actor_id: "artist".into(),
                    ops: vec![],
                },
                ActorRole::Ui,
                vec![FieldEdit::AddMaterial(B, [0.25; 3])],
            )
            .unwrap();
        store.checkout_revision(1).unwrap();
        commit(&store, 2, vec![put(A, 2.)]).expect("unrelated checkout");
        let mut sub = store.subscribe("viewer");
        commit(&store, 4, vec![put(A, 2.)]).unwrap();
        assert!(sub.try_recv().unwrap().modified_entities.is_empty());
        commit(&store, 4, vec![SceneOp::Delete(A)]).unwrap();
    }
}
