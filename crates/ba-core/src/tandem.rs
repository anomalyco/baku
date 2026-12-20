//! Role-aware edits, actor-local receipt cursors and the shared live projection.
//! All values in a notice come from pinned revisions, never a newer HEAD.
use crate::{ActorRole, CommitRequest, Session, session::Cause};
use ba_scene_graph::{Id, RevisionDelta, Snapshot};
use ba_ui_rpc::live::{Event, SessionInfo};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::{
    collections::{BTreeMap, BTreeSet},
    sync::{Arc, Mutex, RwLock},
    time::{Duration, Instant},
};

type Field = (Id, String);
type Cursor = Arc<Mutex<Option<u64>>>;
type Actor = (String, ActorRole);
type Actors = BTreeMap<Actor, (Option<Instant>, Cursor)>;
const ACTIVE: Duration = Duration::from_secs(300);

#[derive(Default)]
pub(crate) struct Tandem {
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

fn previous(scene: &Snapshot, id: Id, field: &str) -> Value {
    let Some(entity) = scene.entity(id) else {
        return Value::Null;
    };
    match field {
        "transform" => json!(entity.transform),
        "mesh" => json!(entity.geometry),
        "material" => json!(scene.material_binding(id)),
        "visibility" => json!(entity.visibility),
        "name" => json!(name(scene, id)),
        "lens" => json!(scene.lens(id)),
        "energy" => json!(scene.energy(id)),
        _ if field.starts_with("attributes.") => json!(scene.attribute_value(id, &field[11..])),
        _ if field.starts_with("keyframe.") => {
            json!(field[9..].parse().ok().and_then(|f| scene.keyframe(id, f)))
        }
        "parent" => json!(entity.parent),
        "flags" => json!(entity.flags),
        "motion" => json!(entity.motion),
        "attributes" => json!(entity.attrs),
        _ => Value::Null,
    }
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

    pub fn info(&self, session: &str) -> SessionInfo {
        let head = self.head();
        let active_actors = self
            .tandem
            .actors
            .lock()
            .unwrap()
            .iter()
            .filter(|(_, (at, _))| at.is_some_and(|t| t.elapsed() < ACTIVE))
            .map(|((actor, _), _)| actor.clone())
            .collect();
        SessionInfo {
            name: session.into(),
            revision: head.revision(),
            active_actors,
            entity_count: crate::scene::entities(&head).count() as u64,
            cycles_active: self.cycles_active(),
        }
    }

    /// The host binds the actor/role to a verified credential before dispatch.
    pub fn live_commit(&self, actor: Option<&str>, role: ActorRole, value: Value) -> Event {
        let mut request = match serde_json::from_value::<CommitRequest>(value) {
            Ok(r) => r,
            Err(_) => return Event::Error("invalid commit".into()),
        };
        if let Some(actor) = actor {
            request.actor_id = actor.into()
        }
        match self.commit_as(request, role) {
            Ok(receipt) => Event::Committed(json!(receipt)),
            Err(e) if matches!(e.cause, Cause::Invalid(_)) => Event::Error(e.to_string()),
            Err(e) => Event::Conflict(json!(e)),
        }
    }

    /// Deliver notices immediately after the corresponding delta, in the
    /// same ordered subscription; no side channel or second cursor.
    pub fn events(&self, d: &RevisionDelta) -> Vec<Event> {
        let mut out = vec![Event::RevisionDelta(json!({
            "revision":d.revision,"parent":d.parent_revision,"actor":d.actor_id,"role":format!("{:?}",d.actor_role),
            "root":d.root,"added":d.added_entities,"modified":d.modified_entities,
            "removed":d.removed_entities,"changed":d.changed_fields,"slabs":d.changed_slabs
        }))];
        if !d.superseded.is_empty() {
            let before = self.pin(d.parent_revision).unwrap();
            for (id, field) in &d.superseded {
                out.push(Event::UiFieldSuperseded {
                    revision: d.revision,
                    entity: *id,
                    field: field.clone(),
                    by_actor: d.actor_id.clone(),
                    previous_value: previous(&before, *id, field),
                });
            }
        }
        out
    }
}
