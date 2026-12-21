//! Removing vertex groups from a mesh.

use super::{
    Placement, draw_i16, dvert_cleanup_and_layer, extracted_mesh, group_names, mesh_counts,
    put_i16, rebuild_weights,
};
use crate::dom::edit::Key;
use crate::dom::{Handle, NativeEngine, Result, ShimError};

/// A group number after the groups `removed` (ascending) are gone: None for one of them.
fn renumbered(removed: &[usize], group: usize) -> Option<usize> {
    match removed.binary_search(&group) {
        Ok(_) => None,
        Err(before) => Some(group - before),
    }
}

/// A one-based group reference (the active group, a particle system's group) after the groups
/// `removed` are gone, one at a time from the last: a reference to a removed group steps to
/// the one before it, or to none.
fn stepped(removed: &[usize], reference: i64, to_none: bool) -> i64 {
    let mut reference = reference;
    for &group in removed.iter().rev() {
        let id = group as i64 + 1;
        if reference == id && to_none {
            reference = 0;
        } else if reference >= id && reference > 0 {
            reference -= 1;
        }
    }
    reference
}

impl NativeEngine {
    /// Removes the vertex groups `names` from a mesh (a Mesh, or an Object using one), or
    /// every group when `all`. Their weights go with them, and the groups after them are
    /// renumbered as Blender renumbers them: in the weights, in the active group and in the
    /// object's particle systems. A name the mesh has no group of is an error, and nothing is
    /// removed. Returns the names removed, in group order.
    pub fn vertex_groups_remove(
        &mut self,
        h: Handle,
        names: &[String],
        all: bool,
    ) -> Result<Vec<String>> {
        let mesh_old;
        let owner;
        let list;
        let object_old;
        let removed: Vec<usize>;
        let removed_names: Vec<String>;
        let items: Vec<u64>;
        let remaining;
        let mut weights;
        let cleanup;
        let layer;
        let active;
        let systems: Vec<u64>;
        {
            let (mesh, object) = self.mesh_and_object(h)?;
            mesh_old = mesh.old();
            object_old = object.map(|object| object.old());
            let (existing, placement, placed) = group_names(mesh, object);
            let mut picked: Vec<usize> = if all {
                (0..existing.len()).collect()
            } else {
                names
                    .iter()
                    .map(|name| {
                        existing
                            .iter()
                            .position(|group| group == name)
                            .ok_or_else(|| ShimError::missing(format!("vertex group {name:?}")))
                    })
                    .collect::<Result<_>>()?
            };
            picked.sort_unstable();
            picked.dedup();
            if picked.is_empty() {
                return Ok(Vec::new());
            }
            (owner, list) = match placement {
                Placement::MeshNames => (mesh_old, "vertex_group_names"),
                Placement::MeshDefbase => (mesh_old, "defbase"),
                Placement::ObjectDefbase => (
                    placed.ok_or_else(|| {
                        ShimError::invalid("object vertex group list requires an object handle")
                    })?,
                    "defbase",
                ),
            };
            let listed: Vec<u64> = match placement {
                Placement::ObjectDefbase => object
                    .map(|object| object.list(list).map(|group| group.old()).collect())
                    .unwrap_or_default(),
                _ => mesh.list(list).map(|group| group.old()).collect(),
            };
            if listed.len() != existing.len() {
                return Err(ShimError::invalid("vertex group list changed while read"));
            }
            items = picked.iter().map(|&group| listed[group]).collect();
            removed_names = picked
                .iter()
                .map(|&group| existing[group].clone())
                .collect();
            remaining = existing.len() - picked.len();
            let verts = mesh_counts(mesh)?.verts;
            weights = extracted_mesh(mesh)?.weights;
            weights.resize_with(verts, Vec::new);
            for entries in &mut weights {
                entries.retain_mut(|(group, _)| match renumbered(&picked, *group as usize) {
                    Some(group_now) => {
                        *group = group_now as u32;
                        true
                    }
                    None => false,
                });
            }
            (cleanup, layer) = dvert_cleanup_and_layer(mesh, verts)?;
            // The active group is one-based; it stays on a group while the mesh has one.
            active = match placement {
                Placement::ObjectDefbase => object
                    .filter(|object| object.field("actdef").is_some())
                    .map(|object| (owner, "actdef", object.int("actdef"))),
                _ => mesh.field("vertex_group_active_index").map(|_| {
                    (
                        mesh_old,
                        "vertex_group_active_index",
                        mesh.int("vertex_group_active_index"),
                    )
                }),
            }
            .map(|(owner, field, index)| {
                let stepped = stepped(&picked, index, false);
                let index = match remaining {
                    0 => 0,
                    _ => stepped.max(1),
                };
                (owner, field, index)
            });
            systems = object
                .filter(|object| object.field("particlesystem").is_some())
                .map(|object| {
                    object
                        .list("particlesystem")
                        .map(|system| system.old())
                        .collect()
                })
                .unwrap_or_default();
            removed = picked;
        }
        self.writable(h)?;
        let mesh_handle = self.handle(Key::id(mesh_old))?;
        self.writable(mesh_handle)?;
        self.edit(|e| {
            let parent = Key::id(owner);
            for &item in &items {
                let key = Key::data(owner, item);
                e.unlink(parent, list, key)?;
                e.delete(key)?;
            }
            // With no group left the mesh keeps no weight layer.
            let kept: &[Vec<(u32, f32)>] = if remaining == 0 { &[] } else { &weights };
            rebuild_weights(e, mesh_old, kept, &cleanup, layer)?;
            if let Some((owner, field, index)) = active {
                e.int(Key::id(owner), field, index)?;
            }
            let endian = e.file.header().endian;
            for &system in &systems {
                let Some(object) = object_old else { break };
                let Ok(groups) = e.field(Key::data(object, system), "vgroup") else {
                    continue;
                };
                for slot in groups.as_chunks_mut::<2>().0 {
                    let reference = i64::from(draw_i16(endian, slot, 0));
                    let now = stepped(&removed, reference, true);
                    put_i16(endian, slot, now as i16);
                }
            }
            Ok(())
        })?;
        Ok(removed_names)
    }
}
