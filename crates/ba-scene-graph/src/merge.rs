//! Every retry derives the write set from the original base and applies it
//! to the winning HEAD. The per-field stamps live in the same CAS as HEAD.
use super::*;
use crate::FieldEdit;
use std::collections::BTreeSet;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum ActorRole {
    Agent,
    Ui,
    Extension,
    Other,
}

#[derive(Clone, Copy)]
pub(super) struct Stamp {
    revision: u64,
    // A subsequent interactive write must not remove the barrier against
    // writers still working from before a protected edit.
    protected: u64,
}
pub(super) type Stamps = HashMap<Id, HashMap<String, Stamp>>;

pub(super) struct Plan {
    pub created: BTreeSet<Id>,
    pub ops: Vec<SceneOp>,
    pub fields: Vec<FieldEdit>,
    pub changes: Vec<(Id, String)>,
    pub confirmed: Vec<(Id, String)>,
    pub superseded: Vec<(Id, String)>,
}

fn keyed(s: &str) -> bool {
    s.starts_with("attributes.") || s.starts_with("keyframe.")
}

enum Overlap {
    Protected,
    Interactive,
}

impl VersionState {
    fn overlap(&self, id: Id, field: &str, base: u64) -> Option<Overlap> {
        let stamps = self.fields.get(&id)?;
        let recent = |key: &str| stamps.get(key).filter(|s| s.revision > base);
        if field == "attributes" && stamps.iter().any(|(k, s)| keyed(k) && s.revision > base) {
            // An opaque replacement cannot safely cover individual authoring keys.
            return Some(Overlap::Protected);
        }
        if keyed(field) && recent("attributes").is_some() {
            return Some(Overlap::Protected);
        }
        recent(field).map(|s| {
            if s.protected > base {
                Overlap::Protected
            } else {
                Overlap::Interactive
            }
        })
    }

    pub(super) fn plan(
        &self,
        base: u64,
        role: ActorRole,
        ops: &[SceneOp],
        fields: &[FieldEdit],
    ) -> Result<Plan, ConflictError> {
        let fail = |cause, ids| ConflictError::new(base, self.head, ids, cause);
        let invalid = |why, id| fail(ConflictCause::Invalid(why), vec![id]);
        let Some(old) = self.snapshots.get(&base) else {
            return Err(fail(
                ConflictCause::StaleBase,
                ops.iter()
                    .map(SceneOp::id)
                    .chain(fields.iter().map(FieldEdit::id))
                    .collect(),
            ));
        };
        let head = &self.snapshots[&self.head];
        let mut conflicts = BTreeSet::new();
        let mut cause = ConflictCause::StaleBase;
        let mut plan = Plan {
            created: BTreeSet::new(),
            ops: vec![],
            fields: vec![],
            changes: vec![],
            confirmed: vec![],
            superseded: vec![],
        };
        let mut seen = BTreeSet::new();
        // Checkout is a whole-root change, not an interactive field write.
        // Keep its ABA barrier, even for an intervening delete + restore.
        let barrier = |id, field: Option<&FieldEdit>| {
            self.checkouts
                .iter()
                .rev()
                .take_while(|&&r| r > base)
                .any(|&r| {
                    let a = &self.snapshots[&(r - 1)];
                    let b = &self.snapshots[&r];
                    a.entity(id) != b.entity(id)
                        || match field {
                            Some(FieldEdit::Lens(..)) => a.lens(id) != b.lens(id),
                            Some(FieldEdit::Energy(..)) => a.energy(id) != b.energy(id),
                            Some(FieldEdit::Material(_, m)) => {
                                a.material(*m).is_some() != b.material(*m).is_some()
                            }
                            _ => false,
                        }
                })
        };
        // A protected writer can ratify an interactive value without
        // generating a change or undo notice. Preserve that CAS ordering.
        let mut confirm = |id, field: &str| {
            if matches!(role, ActorRole::Agent | ActorRole::Other)
                && matches!(self.overlap(id, field, base), Some(Overlap::Interactive))
            {
                plan.confirmed.push((id, field.to_owned()));
            }
        };
        let mut supersede = |id, field: &str| match self.overlap(id, field, base) {
            None => true,
            Some(Overlap::Interactive) if role == ActorRole::Agent => {
                plan.superseded.push((id, field.to_owned()));
                true
            }
            Some(_) => false,
        };
        for op in ops {
            let id = op.id();
            if !seen.insert(id) {
                return Err(invalid("multiple operations on one ID", id));
            }
            let stamp = self.last_modified.get(&id);
            let after = head.entity(id);
            if matches!(op, SceneOp::Put(_))
                && stamp.is_some()
                && after.is_none()
                && old.entity(id).is_none()
            {
                cause = ConflictCause::DeletedIdReuse;
                conflicts.insert(id);
                continue;
            }
            if barrier(id, None) {
                conflicts.insert(id);
                continue;
            }
            let before = if base == self.head {
                after.clone()
            } else {
                old.entity(id)
            };
            match (op, before, after) {
                (SceneOp::Put(want), Some(before), Some(mut current)) => {
                    let start = plan.changes.len();
                    macro_rules! merge {
                        ($($field:ident=>$label:literal),*)=>{$(
                            if want.$field!=before.$field {
                                if want.$field==current.$field {
                                    confirm(id,$label);
                                } else if supersede(id,$label) {
                                    current.$field=want.$field;
                                    plan.changes.push((id,$label.into()));
                                }else{conflicts.insert(id);}
                            }
                        )*}
                    }
                    merge!(parent=>"parent",geometry=>"mesh",override_slots=>"material",visibility=>"visibility",
                        flags=>"flags",transform=>"transform",motion=>"motion",attrs=>"attributes",name=>"name");
                    if plan.changes.len() > start {
                        plan.ops.push(current.into());
                    }
                }
                (SceneOp::Put(_), None, None) => {
                    plan.created.insert(id);
                    plan.ops.push(op.clone());
                    plan.changes.push((id, "added".into()));
                }
                (SceneOp::Delete(_), Some(_), Some(_)) if stamp.is_none_or(|r| *r <= base) => {
                    plan.ops.push(op.clone());
                    plan.changes.push((id, "removed".into()));
                }
                (SceneOp::Delete(_), None, None) => {
                    return Err(invalid("delete missing entity", id));
                }
                _ => {
                    conflicts.insert(id);
                }
            }
        }
        let rebound: BTreeSet<_> = fields
            .iter()
            .filter_map(|edit| match edit {
                FieldEdit::Mesh(id, _) => Some(*id),
                _ => None,
            })
            .collect();
        let mut unique = BTreeSet::new();
        for edit in fields {
            let id = edit.id();
            let field = edit.field();
            if !unique.insert((id, field.clone())) {
                return Err(invalid("duplicate field", id));
            }
            if matches!(edit, FieldEdit::AddMaterial(..)) {
                if old.material(id).is_some() {
                    return Err(invalid("material already exists", id));
                }
                if let Some(stamp) = self.fields.get(&id).and_then(|f| f.get("material_add")) {
                    if stamp.revision <= base && head.material(id).is_none() {
                        cause = ConflictCause::DeletedIdReuse;
                    }
                    conflicts.insert(id);
                    continue;
                }
            } else {
                if conflicts.contains(&id) {
                    continue;
                }
                if seen.contains(&id) && !plan.created.contains(&id) {
                    return Err(invalid("ambiguous entity edit", id));
                }
                if !plan.created.contains(&id) {
                    if old.entity(id).is_none() {
                        return Err(invalid("unknown entity", id));
                    }
                    if head.entity(id).is_none() || barrier(id, Some(edit)) {
                        conflicts.insert(id);
                        continue;
                    }
                    if head.matches_edit(edit) {
                        confirm(id, &field);
                        // A repeated assignment is not a new writer. Rebind
                        // only if a new mesh may have a different slot count.
                        if matches!(edit, FieldEdit::Material(..)) && rebound.contains(&id) {
                            plan.fields.push(edit.clone());
                        }
                        continue;
                    }
                    if !supersede(id, &field) {
                        conflicts.insert(id);
                        continue;
                    }
                }
            }
            plan.fields.push(edit.clone());
            plan.changes.push((id, field));
        }
        if !conflicts.is_empty() {
            return Err(fail(cause, conflicts.into_iter().collect()));
        }
        // A uniform instance override is independent of the number of
        // slots in its mesh. Resize it on rebind without attributing a
        // material write to the mesh editor. Applies to both Put and Mesh.
        let assigned: BTreeSet<_> = plan
            .fields
            .iter()
            .filter_map(|edit| match edit {
                FieldEdit::Material(id, _) => Some(*id),
                _ => None,
            })
            .chain(
                plan.changes
                    .iter()
                    .filter(|(_, f)| f == "material")
                    .map(|(id, _)| *id),
            )
            .collect();
        for (id, field) in &plan.changes {
            if field == "mesh"
                && !assigned.contains(id)
                && let Some(previous) = head.entity(*id)
                && previous.override_slots != crate::NULL
                && let Some(mat) = head.material_binding(*id)
            {
                plan.fields.push(FieldEdit::Material(*id, mat));
            }
        }
        Ok(plan)
    }

    pub(super) fn stamped(&self, plan: &Plan, revision: u64, role: ActorRole) -> Stamps {
        let mut fields = self.fields.clone();
        for (id, field) in plan.changes.iter().chain(&plan.confirmed) {
            let stamps = fields.entry(*id).or_default();
            let protected = match role {
                ActorRole::Agent | ActorRole::Other => revision,
                ActorRole::Ui | ActorRole::Extension => {
                    stamps.get(field).map_or(0, |stamp| stamp.protected)
                }
            };
            stamps.insert(
                field.clone(),
                Stamp {
                    revision,
                    protected,
                },
            );
        }
        fields
    }
}
