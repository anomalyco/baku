//! Lock-free MVCC scene store client backed by the pure-Blood
//! `ba_scene_graph.SceneStoreState` tables in `blood/ba-data`.

use std::collections::HashMap;
use std::fmt;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, PoisonError};

use crate::hook;
use crate::wire::{R, W};

use super::{
    Entity, Error, FieldEdit, H, Id, Snapshot, decode_err, read_snapshot, write_entity,
    write_snapshot,
};

const OP_STORE_NEW: u32 = 0x0500;
const OP_STORE_HEAD: u32 = 0x0501;
const OP_STORE_PIN: u32 = 0x0502;
const OP_STORE_COMMIT: u32 = 0x0503;
const OP_STORE_CHECKOUT: u32 = 0x0504;
const OP_STORE_SUBSCRIBE: u32 = 0x0505;
const OP_STORE_DELTA_AFTER: u32 = 0x0506;
const OP_STORE_DROP: u32 = 0x0507;

/// Who authored a committed edit; governs merge/protection semantics.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum ActorRole {
    Agent,
    Ui,
    Extension,
    Other,
}

impl ActorRole {
    fn code(self) -> u8 {
        match self {
            Self::Agent => 0,
            Self::Ui => 1,
            Self::Extension => 2,
            Self::Other => 3,
        }
    }

    fn from_code(code: u8) -> Result<Self, String> {
        match code {
            0 => Ok(Self::Agent),
            1 => Ok(Self::Ui),
            2 => Ok(Self::Extension),
            3 => Ok(Self::Other),
            v => Err(format!("invalid actor role code {v}")),
        }
    }
}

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
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ConflictCause {
    /// The base revision is unknown, ahead of head, or stale for a touched ID.
    StaleBase,
    /// A `Put` would create an ID that was already seen and is absent from head.
    DeletedIdReuse,
    /// Incremental validation rejected the operations.
    Invalid(String),
    /// The monotonic revision counter cannot advance.
    RevisionExhausted,
}

impl fmt::Display for ConflictCause {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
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

impl fmt::Display for ConflictError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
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

fn message_of(rc: i32, out: &[u8]) -> String {
    if rc == 1 && !out.is_empty() {
        String::from_utf8_lossy(&out[1..]).into_owned()
    } else {
        String::from_utf8_lossy(out).into_owned()
    }
}

fn encode_field_edit(w: &mut W, edit: &FieldEdit) {
    match edit {
        FieldEdit::Transform(id, tr) => {
            w.u8(0);
            w.b16(*id);
            for x in tr {
                w.f32(*x);
            }
        }
        FieldEdit::Mesh(id, mesh) => {
            w.u8(1);
            w.b16(*id);
            w.b16(*mesh);
        }
        FieldEdit::Visibility(id, visibility) => {
            w.u8(2);
            w.b16(*id);
            w.u32(*visibility);
        }
        FieldEdit::Material(id, material) => {
            w.u8(3);
            w.b16(*id);
            w.b16(*material);
        }
        FieldEdit::Lens(id, lens) => {
            w.u8(4);
            w.b16(*id);
            w.f32(*lens);
        }
        FieldEdit::Energy(id, energy) => {
            w.u8(5);
            w.b16(*id);
            w.f32(*energy);
        }
        FieldEdit::Attribute(id, name, value) => {
            w.u8(6);
            w.b16(*id);
            w.str(name.as_str());
            w.f32(*value);
        }
        FieldEdit::Keyframe(id, frame, tr) => {
            w.u8(7);
            w.b16(*id);
            w.i32(*frame);
            for x in tr {
                w.f32(*x);
            }
        }
        FieldEdit::AddMaterial(id, color) => {
            w.u8(8);
            w.b16(*id);
            w.f32_3(*color);
        }
        FieldEdit::Name(id, name) => {
            w.u8(9);
            w.b16(*id);
            w.str(name.as_str());
        }
    }
}

fn decode_conflict(out: &[u8]) -> Result<ConflictError, String> {
    let mut r = R::new(out);
    let tag = r.u8()?;
    if tag != 6 {
        return Err(format!("unexpected conflict tag {tag}"));
    }
    let base_revision = r.u64()?;
    let head_revision = r.u64()?;
    let n = r.count(16)?;
    let mut conflicting_entities = Vec::with_capacity(n);
    for _ in 0..n {
        conflicting_entities.push(r.b16()?);
    }
    let cause = match r.u8()? {
        0 => ConflictCause::StaleBase,
        1 => ConflictCause::DeletedIdReuse,
        2 => ConflictCause::Invalid(r.str()?),
        3 => ConflictCause::RevisionExhausted,
        v => return Err(format!("invalid conflict cause code {v}")),
    };
    Ok(ConflictError {
        base_revision,
        head_revision,
        conflicting_entities,
        cause,
    })
}

fn read_ids(r: &mut R<'_>) -> Result<Vec<Id>, String> {
    let n = r.count(16)?;
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        out.push(r.b16()?);
    }
    Ok(out)
}

fn read_hashes(r: &mut R<'_>) -> Result<Vec<H>, String> {
    let n = r.count(32)?;
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        out.push(r.b32()?);
    }
    Ok(out)
}

fn read_pairs(r: &mut R<'_>) -> Result<Vec<(Id, String)>, String> {
    let n = r.count(24)?;
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        let id = r.b16()?;
        let field = r.str()?;
        out.push((id, field));
    }
    Ok(out)
}

fn read_delta(r: &mut R<'_>) -> Result<RevisionDelta, String> {
    let actor_role = ActorRole::from_code(r.u8()?)?;
    let changed_fields = read_pairs(r)?;
    let superseded = read_pairs(r)?;
    let revision = r.u64()?;
    let parent_revision = r.u64()?;
    let actor_id = r.str()?;
    let checkout_from = r.opt_u64()?;
    let root = r.b32()?;
    let added_entities = read_ids(r)?;
    let modified_entities = read_ids(r)?;
    let removed_entities = read_ids(r)?;
    let changed_slabs = read_hashes(r)?;
    Ok(RevisionDelta {
        actor_role,
        changed_fields,
        superseded,
        revision,
        parent_revision,
        actor_id,
        checkout_from,
        root,
        added_entities,
        modified_entities,
        removed_entities,
        changed_slabs,
    })
}

struct StoreHandle {
    handle: u64,
    head_rev: AtomicU64,
    cache: Mutex<HashMap<u64, Arc<Snapshot>>>,
}

impl StoreHandle {
    fn cached(&self, revision: u64) -> Option<Arc<Snapshot>> {
        self.cache
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .get(&revision)
            .cloned()
    }

    fn cache_snapshot(&self, snapshot: Snapshot) -> Arc<Snapshot> {
        let revision = snapshot.revision();
        let arc = Arc::new(snapshot);
        let mut cache = self.cache.lock().unwrap_or_else(PoisonError::into_inner);
        cache
            .entry(revision)
            .or_insert_with(|| Arc::clone(&arc))
            .clone()
    }
}

impl Drop for StoreHandle {
    fn drop(&mut self) {
        if self.handle != 0 && hook::is_installed() {
            let _ = hook::call(OP_STORE_DROP, &self.handle.to_le_bytes(), &[], &[]);
        }
    }
}

/// Multi-writer MVCC store. Cloning shares the same store.
#[derive(Clone)]
pub struct SceneStore {
    inner: Arc<StoreHandle>,
}

impl SceneStore {
    /// Creates a store whose initial snapshot is the starting revision
    /// (normally revision 0 from an empty scene).
    pub fn new(initial: Snapshot) -> Self {
        let revision = initial.revision();
        let mut w = W::new();
        write_snapshot(&mut w, &initial);
        let (rc, out) = hook::call(OP_STORE_NEW, &w.buf, &[], &[]);
        if rc != 0 {
            panic!("bsg store new failed: {}", message_of(rc, &out));
        }
        let mut r = R::new(&out);
        let handle = r
            .u64()
            .unwrap_or_else(|e| panic!("bsg store new decode failed: {e}"));
        let mut cache = HashMap::new();
        cache.insert(revision, Arc::new(initial));
        Self {
            inner: Arc::new(StoreHandle {
                handle,
                head_rev: AtomicU64::new(revision),
                cache: Mutex::new(cache),
            }),
        }
    }

    /// Current head snapshot.
    pub fn head(&self) -> Arc<Snapshot> {
        let revision = self.inner.head_rev.load(Ordering::Acquire);
        if let Some(snapshot) = self.inner.cached(revision) {
            return snapshot;
        }
        let input = self.inner.handle.to_le_bytes();
        let (rc, out) = hook::call(OP_STORE_HEAD, &input, &[], &[]);
        if rc != 0 {
            panic!("bsg store head failed: {}", message_of(rc, &out));
        }
        let mut r = R::new(&out);
        let snapshot = read_snapshot(&mut r)
            .unwrap_or_else(|e| panic!("bsg store head snapshot decode failed: {e}"));
        let head_rev = snapshot.revision();
        self.inner.head_rev.fetch_max(head_rev, Ordering::AcqRel);
        self.inner.cache_snapshot(snapshot)
    }

    /// Pins a retained historical revision.
    pub fn pin(&self, revision: u64) -> Option<Arc<Snapshot>> {
        if let Some(snapshot) = self.inner.cached(revision) {
            return Some(snapshot);
        }
        let mut w = W::new();
        w.u64(self.inner.handle);
        w.u64(revision);
        let (rc, out) = hook::call(OP_STORE_PIN, &w.buf, &[], &[]);
        if rc != 0 {
            panic!("bsg store pin failed: {}", message_of(rc, &out));
        }
        let mut r = R::new(&out);
        if !r.bool().unwrap_or(false) {
            return None;
        }
        let snapshot = read_snapshot(&mut r)
            .unwrap_or_else(|e| panic!("bsg store pin snapshot decode failed: {e}"));
        Some(self.inner.cache_snapshot(snapshot))
    }

    /// Commits operations against `base_revision`, rebasing disjoint stale
    /// commits onto the current head.
    pub fn commit(&self, request: CommitRequest) -> Result<CommitReceipt, ConflictError> {
        self.commit_as(request, ActorRole::Other, Vec::new())
    }

    pub fn commit_as(
        &self,
        request: CommitRequest,
        role: ActorRole,
        fields: Vec<FieldEdit>,
    ) -> Result<CommitReceipt, ConflictError> {
        let base_revision = request.base_revision;
        let mut w = W::new();
        w.u64(self.inner.handle);
        w.u64(request.base_revision);
        w.str(request.actor_id.as_str());
        w.u64(request.ops.len() as u64);
        for op in &request.ops {
            match op {
                SceneOp::Put(entity) => {
                    w.u8(0);
                    write_entity(&mut w, entity);
                }
                SceneOp::Delete(id) => {
                    w.u8(1);
                    w.b16(*id);
                }
            }
        }
        w.u8(role.code());
        w.u64(fields.len() as u64);
        for edit in &fields {
            encode_field_edit(&mut w, edit);
        }
        let (rc, out) = hook::call(OP_STORE_COMMIT, &w.buf, &[], &[]);
        if rc == 0 {
            let parsed = (|| -> Result<CommitReceipt, String> {
                let mut r = R::new(&out);
                let revision = r.u64()?;
                let root = r.b32()?;
                let changed_slabs = read_hashes(&mut r)?;
                let bytes_u64 = r.u64()?;
                let bytes_written = usize::try_from(bytes_u64)
                    .map_err(|_| "bytes_written exceeds usize".to_owned())?;
                Ok(CommitReceipt {
                    revision,
                    root,
                    changed_slabs,
                    bytes_written,
                })
            })();
            match parsed {
                Ok(receipt) => {
                    self.inner
                        .head_rev
                        .fetch_max(receipt.revision, Ordering::AcqRel);
                    Ok(receipt)
                }
                Err(msg) => Err(ConflictError {
                    base_revision,
                    head_revision: base_revision,
                    conflicting_entities: Vec::new(),
                    cause: ConflictCause::Invalid(msg),
                }),
            }
        } else if rc == 1 {
            match decode_conflict(&out) {
                Ok(conflict) => Err(conflict),
                Err(msg) => Err(ConflictError {
                    base_revision,
                    head_revision: base_revision,
                    conflicting_entities: Vec::new(),
                    cause: ConflictCause::Invalid(msg),
                }),
            }
        } else {
            Err(ConflictError {
                base_revision,
                head_revision: base_revision,
                conflicting_entities: Vec::new(),
                cause: ConflictCause::Invalid(message_of(rc, &out)),
            })
        }
    }

    /// Swaps the head root to a historical revision at a fresh monotonic
    /// revision. Returns the retagged snapshot for the new head revision.
    pub fn checkout_revision(&self, revision: u64) -> Result<Arc<Snapshot>, Error> {
        let mut w = W::new();
        w.u64(self.inner.handle);
        w.u64(revision);
        let (rc, out) = hook::call(OP_STORE_CHECKOUT, &w.buf, &[], &[]);
        if rc != 0 {
            return Err(decode_err(rc, &out));
        }
        let mut r = R::new(&out);
        let snapshot = read_snapshot(&mut r).map_err(Error::Invalid)?;
        let head_rev = snapshot.revision();
        self.inner.head_rev.fetch_max(head_rev, Ordering::AcqRel);
        Ok(self.inner.cache_snapshot(snapshot))
    }

    /// Creates an independent delta cursor starting after the current head.
    pub fn subscribe(&self, subscriber_id: impl Into<String>) -> Subscription {
        let subscriber_id = subscriber_id.into();
        let mut w = W::new();
        w.u64(self.inner.handle);
        w.str(subscriber_id.as_str());
        let (rc, out) = hook::call(OP_STORE_SUBSCRIBE, &w.buf, &[], &[]);
        if rc != 0 {
            panic!("bsg store subscribe failed: {}", message_of(rc, &out));
        }
        let mut r = R::new(&out);
        let cursor = r
            .u64()
            .unwrap_or_else(|e| panic!("bsg store subscribe decode failed: {e}"));
        Subscription {
            store: Arc::clone(&self.inner),
            subscriber_id,
            cursor,
        }
    }
}

/// Independent non-blocking cursor over the ordered revision delta log.
pub struct Subscription {
    store: Arc<StoreHandle>,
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
        let next = self.cursor.checked_add(1)?;
        let mut w = W::new();
        w.u64(self.store.handle);
        w.u64(self.cursor);
        let (rc, out) = hook::call(OP_STORE_DELTA_AFTER, &w.buf, &[], &[]);
        if rc != 0 {
            return None;
        }
        let mut r = R::new(&out);
        if !r.bool().ok()? {
            return None;
        }
        let delta = read_delta(&mut r).ok()?;
        if delta.revision != next {
            return None;
        }
        self.cursor = next;
        Some(Arc::new(delta))
    }
}
