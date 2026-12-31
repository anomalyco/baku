//! Resolve partial edits against the *base*, not a possibly newer head.
//! SceneStore owns entity stamps, tombstones, validation and the publication CAS.
use crate::{
    ActorRole, SceneStore, Subscription,
    cycles_live::{LiveConfig, LiveRenderer},
};
use ba_data_abi::scene_graph::{self as graph, Affine, Entity, H, Id, Snapshot, lease::Epoch};
use serde::{Deserialize, Serialize};
use std::{
    collections::{BTreeMap, BTreeSet},
    sync::{
        Arc, Mutex, RwLock,
        atomic::{AtomicBool, Ordering},
    },
    time::{Duration, Instant},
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
    SetVisibility {
        id: Id,
        visibility: u32,
    },
    SetMaterial {
        id: Id,
        material: Id,
    },
    SetLens {
        id: Id,
        lens: f32,
    },
    SetEnergy {
        id: Id,
        energy: f32,
    },
    SetAttribute {
        id: Id,
        name: String,
        value: f32,
    },
    SetKeyframe {
        id: Id,
        frame: i32,
        transform: Affine,
    },
    AddMaterial {
        id: Id,
        color: [f32; 3],
    },
    SetName {
        id: Id,
        name: String,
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
                Invalid(msg) => Cause::Invalid(msg),
                RevisionExhausted => Cause::RevisionExhausted,
            },
        }
    }
}

#[derive(Debug, Serialize, Deserialize)]
pub struct Receipt {
    pub revision: u64,
    pub root: H,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub external_edits: Vec<ExternalEdit>,
}

pub struct Session {
    store: SceneStore,
    tandem: Tandem,
    viewport: crate::viewport::Viewport,
    pub(crate) epoch: Epoch,
    stopped: AtomicBool,
    cycles: Mutex<Option<Arc<LiveRenderer>>>,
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
        let live = Arc::new(LiveRenderer::start_with_viewport(
            &self.store,
            config,
            self.viewport.clone(),
        )?);
        *slot = Some(live.clone());
        Ok(live)
    }

    pub fn from_store(store: SceneStore) -> Self {
        Self {
            store,
            tandem: Tandem::default(),
            viewport: crate::viewport::Viewport::default(),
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
        self.commit_as(request, ActorRole::Other)
    }

    // BCO1 promised atomic rejection of multiple legacy operations per
    // entity. BKU1's explicit field batches have a finer write set.
    #[allow(dead_code)]
    pub(crate) fn commit_legacy(
        &self,
        request: CommitRequest,
        role: ActorRole,
    ) -> Result<Receipt, ConflictError> {
        let mut targets = std::collections::HashSet::new();
        for op in &request.ops {
            if let Edit::UpdateTransform { id, .. }
            | Edit::ReplaceMesh { id, .. }
            | Edit::AddEntity { id, .. }
            | Edit::RemoveEntity { id } = op
                && !targets.insert(*id)
            {
                return Err(ConflictError {
                    base_revision: request.base_revision,
                    head_revision: self.head().revision(),
                    cause: Cause::Invalid("multiple operations on one ID".into()),
                    conflicting_entities: vec![*id],
                });
            }
        }
        self.commit_as(request, role)
    }

    /// The trusted host selects the role. Neither actor names nor the edit
    /// JSON grant precedence.
    pub fn commit_as(
        &self,
        request: CommitRequest,
        role: ActorRole,
    ) -> Result<Receipt, ConflictError> {
        use graph::FieldEdit as F;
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
        if actor_id.trim().is_empty() || ops.is_empty() {
            return Err(reject(
                Cause::Invalid("actor or operation count".into()),
                vec![],
            ));
        }
        let base = self
            .pin(base_revision)
            .ok_or_else(|| reject(Cause::StaleBase, vec![]))?;
        let mut edits = Vec::new();
        let mut fields = Vec::new();
        for op in ops {
            let field = match op {
                Edit::AddEntity {
                    id,
                    geometry,
                    transform,
                } => {
                    if base.entity(id).is_some() {
                        return Err(reject(
                            Cause::Invalid("entity already exists".into()),
                            vec![id],
                        ));
                    }
                    let mut e = Entity::new(id);
                    e.geometry = geometry;
                    e.transform = transform;
                    edits.push(e.into());
                    continue;
                }
                Edit::RemoveEntity { id } => {
                    edits.push(graph::SceneOp::Delete(id));
                    continue;
                }
                Edit::UpdateTransform { id, transform } => F::Transform(id, transform),
                Edit::ReplaceMesh { id, geometry } => {
                    if base.mesh(geometry).is_none() {
                        return Err(reject(Cause::Invalid("unknown mesh".into()), vec![id]));
                    }
                    F::Mesh(id, geometry)
                }
                Edit::SetVisibility { id, visibility } => F::Visibility(id, visibility),
                Edit::SetMaterial { id, material } => F::Material(id, material),
                Edit::SetLens { id, lens } => F::Lens(id, lens),
                Edit::SetEnergy { id, energy } => F::Energy(id, energy),
                Edit::SetAttribute { id, name, value } => F::Attribute(id, name, value),
                Edit::SetKeyframe {
                    id,
                    frame,
                    transform,
                } => F::Keyframe(id, frame, transform),
                Edit::AddMaterial { id, color } => F::AddMaterial(id, color),
                Edit::SetName { id, name } => F::Name(id, name),
            };
            fields.push(field);
        }
        let cursor = self.tandem.cursor(&actor_id, role);
        let mut seen = cursor.lock().unwrap();
        let reservations = matches!(role, ActorRole::Ui | ActorRole::Extension)
            .then(|| self.tandem.reserved.read().unwrap());
        if let Some(active) = &reservations {
            let blocked: std::collections::BTreeSet<_> = fields
                .iter()
                .filter(|f| {
                    active.contains_key(&(f.id(), f.field()))
                        || (!matches!(f, F::AddMaterial(..))
                            && active.contains_key(&(f.id(), "removed".into())))
                })
                .map(F::id)
                .chain(edits.iter().map(graph::SceneOp::id).filter(|id| {
                    active
                        .keys()
                        .any(|(key, field)| key == id && field != "material_add")
                }))
                .collect();
            if !blocked.is_empty() {
                return Err(reject(Cause::StaleBase, blocked.into_iter().collect()));
            }
        }
        let receipt = self.store.commit_as(
            graph::CommitRequest {
                base_revision,
                actor_id: actor_id.clone(),
                ops: edits,
            },
            role,
            fields,
        )?;
        drop(reservations);
        let external_edits = self.external_edits(
            &actor_id,
            role,
            seen.unwrap_or(base_revision),
            receipt.revision,
        );
        *seen = Some(receipt.revision);
        self.tandem.mark_active(&actor_id, role);
        Ok(Receipt {
            revision: receipt.revision,
            root: receipt.root,
            external_edits,
        })
    }

    pub fn cycles_active(&self) -> bool {
        self.cycles
            .lock()
            .unwrap()
            .as_ref()
            .is_some_and(|live| !live.is_closed())
    }

    /// Publish an external worker frame without registering a reader.
    pub fn publish_frame(
        &self,
        frame: &crate::cycles_live::LiveFrame,
        converged: bool,
    ) -> anyhow::Result<()> {
        self.viewport.publish(frame, converged)
    }

    /// Subscribe to the latest progressive frame.
    pub fn viewport(&self) -> crate::viewport::Viewport {
        self.viewport.attach()
    }

    #[allow(dead_code)]
    pub(crate) fn subscribe(&self) -> Subscription {
        self.store.subscribe("ui")
    }
    #[allow(dead_code)]
    pub(crate) fn stop(&self) {
        self.stopped.store(true, Ordering::Release);
        self.store.notify();
        if let Some(live) = self.cycles.lock().unwrap().take() {
            live.stop();
        }
    }
    #[allow(dead_code)]
    pub(crate) fn wait(&self, cursor: u64) -> bool {
        self.store.wait(cursor, &self.stopped)
    }
}


type Field = (Id, String);
type Cursor = Arc<Mutex<Option<u64>>>;
type Actor = (String, ActorRole);
type Actors = BTreeMap<Actor, (Option<Instant>, Cursor)>;
const ACTIVE: Duration = Duration::from_secs(300);

#[derive(Default)]
struct Tandem {
    actors: Mutex<Actors>,
    pub reserved: RwLock<BTreeMap<Field, usize>>,
}
impl Tandem {
    pub fn cursor(&self, actor: &str, role: ActorRole) -> Cursor {
        let mut actors = self.actors.lock().unwrap();
        actors.retain(|_, (at, cursor)| {
            Arc::strong_count(cursor) > 1 || at.is_some_and(|t| t.elapsed() < ACTIVE)
        });
        actors.entry((actor.into(), role)).or_default().1.clone()
    }

    pub fn mark_active(&self, actor: &str, role: ActorRole) {
        self.actors
            .lock()
            .unwrap()
            .get_mut(&(actor.into(), role))
            .unwrap()
            .0 = Some(Instant::now());
    }
}

/// A trusted producer may declare its write set while preparing a batch.
/// Reservations only affect overlapping interactive writes, and are scoped
/// to this guard (including cancellation or an early error).
#[must_use]
pub struct AgentBatch<'a> {
    session: &'a Session,
    fields: Vec<Field>,
}
impl Drop for AgentBatch<'_> {
    fn drop(&mut self) {
        let mut active = self.session.tandem.reserved.write().unwrap();
        for field in &self.fields {
            let count = active.get_mut(field).unwrap();
            *count -= 1;
            if *count == 0 {
                active.remove(field);
            }
        }
    }
}

#[derive(Debug, Serialize, Deserialize)]
pub struct ExternalEdit {
    pub rev: u64,
    pub actor: String,
    pub changed: BTreeSet<String>,
}

fn name(scene: &Snapshot, id: Id) -> Option<&str> {
    let bytes = scene.bytes(scene.entity(id)?.name)?;
    std::str::from_utf8(bytes.get(8..)?)
        .ok()
        .filter(|s| !s.is_empty())
}

impl Session {
    pub fn agent_batch(&self, fields: impl IntoIterator<Item = Field>) -> AgentBatch<'_> {
        let fields: Vec<_> = fields.into_iter().collect();
        let mut active = self.tandem.reserved.write().unwrap();
        for field in &fields {
            *active.entry(field.clone()).or_default() += 1;
        }
        AgentBatch {
            session: self,
            fields,
        }
    }

    pub(crate) fn external_edits(
        &self,
        actor: &str,
        role: ActorRole,
        since: u64,
        through: u64,
    ) -> Vec<ExternalEdit> {
        if since.saturating_add(1) >= through {
            return vec![];
        }
        let mut changes = BTreeMap::new();
        let snapshot = self.pin(through - 1).unwrap();
        let mut deleted = BTreeMap::new();
        let mut sub = self.store().since(since);
        while sub.cursor() < through - 1 {
            let Some(d) = sub.try_recv() else { break };
            for id in &d.removed_entities {
                deleted.insert(*id, d.parent_revision);
            }
            if d.actor_id == actor && role == d.actor_role {
                continue;
            }
            let fields = d
                .changed_fields
                .iter()
                .map(|(id, field)| (*id, field.as_str()));
            let fallback = d
                .added_entities
                .iter()
                .map(|id| (*id, "added"))
                .chain(d.removed_entities.iter().map(|id| (*id, "removed")))
                .chain(d.modified_entities.iter().map(|id| (*id, "updated")))
                .filter(|_| d.changed_fields.is_empty());
            for (id, field) in fields.chain(fallback) {
                let entry = changes
                    .entry((d.actor_id.clone(), d.actor_role))
                    .or_insert_with(|| (0, BTreeSet::new()));
                entry.0 = d.revision;
                entry.1.insert((id, field.to_owned()));
            }
        }
        // Collapse by stable ID first. Resolve only the final spelling of
        // each label, falling back to the last live name for tombstones.
        changes
            .into_iter()
            .map(|((actor, _), (rev, fields))| {
                let changed = fields
                    .into_iter()
                    .map(|(id, field)| {
                        let label = if field == "material_add" {
                            None
                        } else {
                            name(&snapshot, id).map(str::to_owned).or_else(|| {
                                deleted
                                    .get(&id)
                                    .and_then(|r| self.pin(*r))
                                    .and_then(|s| name(&s, id).map(str::to_owned))
                            })
                        }
                        .unwrap_or_else(|| format!("{:032x}", u128::from_be_bytes(id)));
                        format!("{label}.{field}")
                    })
                    .collect();
                ExternalEdit {
                    actor,
                    rev,
                    changed,
                }
            })
            .collect()
    }
}

impl Drop for Session {
    fn drop(&mut self) {
        if let Some(live) = self.cycles.get_mut().unwrap().take() {
            live.stop();
        }
    }
}
