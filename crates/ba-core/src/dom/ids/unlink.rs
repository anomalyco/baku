//! Removing an object with what points at it.

use super::{
    all_collection_keys, clear_removed_active_collections, coll_info_objects, collect_coll_info,
    collect_lc_removals, collection_child_links, collection_object_links, lc_tree_from_list,
    remove_bases_from_scene, remove_lc_removals, scene_infos, scene_reachable,
};
use crate::dom::{Edit, Handle, Key, Kind, NativeEngine, Result, ShimError};
use std::collections::HashSet;

/// The offsets in one struct of the pointers that hold `target`. An ID's place in its list
/// (`ID.next`, `ID.prev`) is not a use of its neighbour.
#[allow(clippy::too_many_arguments)]
fn pointer_offsets(
    dna: &ba_data_abi::blend::Dna,
    endian: ba_data_abi::blend::Endian,
    pointer_size: usize,
    bytes: &[u8],
    sdna: usize,
    base: usize,
    target: u64,
    depth: usize,
    out: &mut Vec<usize>,
) {
    if depth > 24 {
        return;
    }
    let Some(structure) = dna.structure(sdna) else {
        return;
    };
    let in_id = structure.name == "ID";
    for field in &structure.fields {
        if field.pointer {
            if in_id && matches!(dna.member_name(field.name), "*next" | "*prev") {
                continue;
            }
            for index in 0..field.count {
                let at = field.offset + index * pointer_size;
                let Some(raw) = bytes.get(at..at + pointer_size) else {
                    break;
                };
                let pointer = match raw.try_into() {
                    Ok(raw) if pointer_size == 4 => u64::from(endian.u32(raw)),
                    _ => match raw.try_into() {
                        Ok(raw) => endian.u64(raw),
                        Err(_) => break,
                    },
                };
                if pointer == target {
                    out.push(base + at);
                }
            }
            continue;
        }
        let Some(child) = dna.find(dna.type_name(field.ty)) else {
            continue;
        };
        let size = dna.structure(child).map_or(0, |child| child.size);
        if size == 0 {
            continue;
        }
        for index in 0..field.count {
            let at = field.offset + index * size;
            let Some(slice) = bytes.get(at..at + size) else {
                break;
            };
            pointer_offsets(
                dna,
                endian,
                pointer_size,
                slice,
                child,
                base + at,
                target,
                depth + 1,
                out,
            );
        }
    }
}

/// Clears every pointer to the data-block at `target` outside that data-block and the
/// records in `skip`, which are already gone. Returns how many were cleared.
pub(in crate::dom) fn clear_pointers(e: &mut Edit<'_>, target: u64, skip: &HashSet<(u64, u64)>) -> Result<usize> {
    let file = e.file;
    let dna = file.dna();
    let header = file.header();
    let mut found: Vec<(Key, Vec<usize>)> = Vec::new();
    let mut owner = 0u64;
    for block in file.blocks() {
        let key = if block.code == *b"DATA" {
            Key::data(owner, block.old)
        } else {
            owner = block.old;
            Key::id(block.old)
        };
        if owner == target || skip.contains(&(owner, block.old)) || block.sdna == 0 {
            continue;
        }
        let Some(structure) = dna.structure(block.sdna) else {
            continue;
        };
        if structure.size == 0 {
            continue;
        }
        let payload = file.payload(block);
        let mut offsets = Vec::new();
        for index in 0..block.count {
            let start = index * structure.size;
            let Some(element) = payload.get(start..start + structure.size) else {
                break;
            };
            pointer_offsets(
                dna,
                header.endian,
                header.pointer_size,
                element,
                block.sdna,
                start,
                target,
                0,
                &mut offsets,
            );
        }
        // A record of this owner at the same address is what its pointers mean.
        if !offsets.is_empty() && e.bytes(Key::data(owner, target)).is_err() {
            found.push((key, offsets));
        }
    }
    let mut cleared = 0;
    for (key, offsets) in found {
        let bytes = e.bytes_mut(key)?;
        for at in offsets {
            bytes
                .get_mut(at..at + header.pointer_size)
                .ok_or_else(|| ShimError::range("pointer outside its block"))?
                .fill(0);
            cleared += 1;
        }
    }
    Ok(cleared)
}

/// Clears raw `Material **mat` pointer slots on Objects and Meshes pointing at `target`.
fn clear_material_slots(e: &mut Edit<'_>, target: u64) -> Result<usize> {
    let header = e.file.header();
    let pointer_size = header.pointer_size;
    let mut hits: Vec<(Key, Vec<usize>)> = Vec::new();
    for code in ["OB", "ME", "CU", "CV", "VO", "MB"] {
        for value in e.file.ids(code) {
            let count = value.int("totcol");
            if count <= 0 {
                continue;
            }
            let mat_old = value.ptr("mat");
            if mat_old == 0 {
                continue;
            }
            let Some(bytes) = value.data("mat") else {
                continue;
            };
            let slots = (count as usize).min(bytes.len() / pointer_size);
            let mut offsets = Vec::new();
            for index in 0..slots {
                let at = index * pointer_size;
                let pointer = if pointer_size == 4 {
                    let Ok(raw) = bytes.get(at..at + 4).unwrap_or(&[]).try_into() else {
                        continue;
                    };
                    u64::from(header.endian.u32(raw))
                } else {
                    let Ok(raw) = bytes.get(at..at + 8).unwrap_or(&[]).try_into() else {
                        continue;
                    };
                    header.endian.u64(raw)
                };
                if pointer == target {
                    offsets.push(at);
                }
            }
            if !offsets.is_empty() {
                hits.push((Key::data(value.old(), mat_old), offsets));
            }
        }
    }
    let mut cleared = 0;
    for (key, offsets) in hits {
        let bytes = e.bytes_mut(key)?;
        for at in offsets {
            if let Some(slot) = bytes.get_mut(at..at + pointer_size) {
                slot.fill(0);
                cleared += 1;
            }
        }
    }
    Ok(cleared)
}

impl NativeEngine {
    /// Removes an object as Blender deletes one. It leaves every collection and scene, and
    /// what still points at it lets go: a child's parent, a constraint's target, a modifier's
    /// object, a camera slot, a driver variable and any other pointer to it is cleared, as
    /// unlinking a data-block clears its users. Returns how many pointers were cleared.
    pub fn remove_object_unlinking(&mut self, handle: Handle) -> Result<usize> {
        self.writable(handle)?;
        if self.kind(handle)? != Kind::Object {
            return Err(ShimError::value("expected an object"));
        }
        self.remove_unlinking(handle)
    }

    /// Removes any removable ID data-block with Blender's `do_unlink=True` semantics
    /// (`BKE_id_delete`): clears all references to it across the document (e.g., `bNode.id`
    /// pointing to a removed Image, material slots, object data pointers, collection links,
    /// camera/world slots, constraints, modifiers) before deleting the data-block.
    /// Returns how many pointers were cleared.
    pub fn remove_unlinking(&mut self, handle: Handle) -> Result<usize> {
        self.writable(handle)?;
        let kind = {
            let value = self.value(handle)?;
            Kind::from_type(value.ty())
        };
        if handle.key.owner != handle.key.old {
            return Err(ShimError::unsupported(format!(
                "cannot remove embedded {} data",
                kind.sdna()
            )));
        }
        let supported = matches!(
            kind,
            Kind::Scene
                | Kind::Object
                | Kind::Mesh
                | Kind::Material
                | Kind::ShaderNodeTree
                | Kind::Camera
                | Kind::Light
                | Kind::Collection
                | Kind::Armature
                | Kind::Action
                | Kind::Image
                | Kind::World
                | Kind::Text
                | Kind::Font
                | Kind::Volume
                | Kind::CacheFile
                | Kind::Curves
                | Kind::PointCloud
                | Kind::Library
        );
        if !supported {
            return Err(ShimError::unsupported(format!(
                "cannot remove {}",
                kind.sdna()
            )));
        }
        let key = handle.key;
        let old = handle.old();
        let mut replacement_scene = 0u64;
        if matches!(kind, Kind::Scene) {
            let other = self
                .document()
                .ids("SC")
                .map(|sc| sc.old())
                .find(|&sc_old| sc_old != old);
            if let Some(next_sc) = other {
                if self.active_scene().is_ok_and(|a| a.old() == old) {
                    replacement_scene = next_sc;
                }
            } else {
                return Err(ShimError::invalid("cannot remove the last scene"));
            }
        }
        // In Blender 5.3, removing an object-data ID with do_unlink=True also
        // removes every Object whose data points to it (non-Empty objects
        // cannot exist with data = NULL).
        let mut removed_owner_refs = 0usize;
        if matches!(
            kind,
            Kind::Mesh
                | Kind::Camera
                | Kind::Light
                | Kind::Armature
                | Kind::Volume
                | Kind::Curves
                | Kind::PointCloud
        ) {
            let owners: Vec<u64> = self
                .document()
                .ids("OB")
                .filter(|ob| ob.ptr("data") == old)
                .map(|ob| ob.old())
                .collect();
            for ob_old in owners {
                if let Ok(ob_h) = self.handle(Key::id(ob_old)) {
                    removed_owner_refs += self.remove_unlinking(ob_h)?;
                }
            }
        }
        if matches!(kind, Kind::Collection) {
            let is_master = self
                .document()
                .ids("SC")
                .any(|scene| scene.ptr("master_collection") == old);
            if is_master {
                return Err(ShimError::unsupported(
                    "cannot remove a scene master collection",
                ));
            }
        }
        self.edit(move |e: &mut Edit<'_>| -> Result<usize> {
            let mut gone: HashSet<(u64, u64)> = HashSet::new();
            let mut cleared = 0usize;
            match kind {
                Kind::Mesh => {
                    if let Ok(mesh_val) = e.value(key) {
                        let key_ptr = mesh_val.ptr("key");
                        if key_ptr != 0 {
                            gone.insert((key_ptr, key_ptr));
                        }
                    }
                }
                Kind::Object => {
                    if let Ok(obj_val) = e.value(key) {
                        let data_ptr = obj_val.ptr("data");
                        if data_ptr != 0 {
                            let data_key = Key::id(data_ptr);
                            if let Ok(data_val) = e.value(data_key)
                                && data_val.field("id.us").is_some()
                            {
                                let min_us = i64::from(data_val.int("id.flag") & 512 != 0);
                                let next_us = data_val.int("id.us").saturating_sub(1).max(min_us);
                                e.int(data_key, "id.us", next_us)?;
                            }
                        }
                    }
                    let mut links = Vec::new();
                    for collection in all_collection_keys(e)? {
                        for link in collection_object_links(e, collection, old)? {
                            links.push((collection, link));
                        }
                    }
                    for (collection, link) in links {
                        e.unlink(collection, "gobject", link)?;
                        e.delete(link)?;
                        e.note_collection_link_removed(collection, link.old(), old);
                        gone.insert((link.owner, link.old));
                    }
                    let objects = HashSet::from([old]);
                    for scene in scene_infos(e)? {
                        for base in remove_bases_from_scene(e, &scene, &objects)? {
                            gone.insert((base.owner, base.old));
                        }
                    }
                    e.note_object_deleted(old);
                }
                Kind::Collection => {
                    let collections = all_collection_keys(e)?;
                    let mut parent_links = Vec::new();
                    for parent in collections {
                        if parent == key {
                            continue;
                        }
                        for link in collection_child_links(e, parent, old)? {
                            parent_links.push((parent, link));
                        }
                    }
                    let scenes = scene_infos(e)?;
                    let mut lc_removals = Vec::new();
                    for scene in &scenes {
                        if let Some(master) = scene.master {
                            let empty_links: HashSet<Key> = HashSet::new();
                            let empty_removed: HashSet<u64> = HashSet::new();
                            let (reachable, _) =
                                scene_reachable(e, master, &empty_links, &empty_removed)?;
                            if reachable.contains(&old) {
                                let info = collect_coll_info(e, key, &mut Vec::new())?;
                                let mut objects = HashSet::new();
                                coll_info_objects(&info, &mut objects);
                                let removed = HashSet::from([old]);
                                let (_, remaining) =
                                    scene_reachable(e, master, &empty_links, &removed)?;
                                let drop: HashSet<u64> = objects
                                    .into_iter()
                                    .filter(|object| !remaining.contains(object))
                                    .collect();
                                if !drop.is_empty() {
                                    let _ = remove_bases_from_scene(e, scene, &drop)?;
                                }
                            }
                        }
                        for &view_layer in &scene.view_layers {
                            let mut seen = HashSet::new();
                            let roots =
                                lc_tree_from_list(e, view_layer, "layer_collections", &mut seen)?;
                            collect_lc_removals(&roots, old, view_layer, &mut lc_removals);
                        }
                    }
                    for (parent, link) in parent_links {
                        e.unlink(parent, "children", link)?;
                        e.delete(link)?;
                        e.note_collection_child_removed(parent, link.old(), old);
                        gone.insert((link.owner, link.old));
                    }
                    let mut removed_lcs = HashSet::new();
                    remove_lc_removals(e, &lc_removals, &mut removed_lcs)?;
                    clear_removed_active_collections(e, &scenes, &removed_lcs)?;
                    for lc in &removed_lcs {
                        gone.insert((lc.owner, lc.old));
                    }
                }
                Kind::Material => {
                    cleared += clear_material_slots(e, old)?;
                }
                _ => {}
            }
            if replacement_scene != 0 {
                let glob_old = e.file.ids("GLOB").next().map(|g| g.old());
                if let Some(g_old) = glob_old {
                    e.ptr(Key::id(g_old), "curscene", replacement_scene)?;
                    let next_vl = e
                        .file
                        .get(replacement_scene)
                        .and_then(|s| s.list("view_layers").next())
                        .map_or(0, |vl| vl.old());
                    if e.value(Key::id(g_old))
                        .is_ok_and(|g| g.field("cur_view_layer").is_some())
                    {
                        e.ptr(Key::id(g_old), "cur_view_layer", next_vl)?;
                    }
                    gone.insert((g_old, g_old));
                }
            }
            cleared += clear_pointers(e, old, &gone)?;
            cleared += removed_owner_refs;
            if matches!(kind, Kind::Mesh)
                && let Ok(mesh_val) = e.value(key)
            {
                let key_ptr = mesh_val.ptr("key");
                if key_ptr != 0 {
                    let shape_key = Key::id(key_ptr);
                    if e.value(shape_key).is_ok() {
                        e.delete(shape_key)?;
                    }
                }
            }
            if matches!(kind, Kind::Collection) {
                e.note_collection_deleted(key);
            }
            e.delete(key)?;
            Ok(cleared)
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_object_goes_with_the_pointers_to_it() {
        let mut engine = NativeEngine::new().unwrap();
        let scene = engine.active_scene().unwrap();
        let camera = engine.create_object("Cam", None).unwrap();
        let child = engine.create_object("Child", None).unwrap();
        let other = engine.create_object("Other", None).unwrap();
        engine.set_ptr(scene, "camera", Some(camera)).unwrap();
        engine.set_ptr(child, "parent", Some(camera)).unwrap();
        engine.set_ptr(other, "parent", Some(child)).unwrap();
        // The plain removal refuses while something points at the object.
        assert!(engine.remove(camera).is_err());

        let cleared = engine.remove_object_unlinking(camera).unwrap();
        assert_eq!(cleared, 2);
        assert_eq!(engine.ptr(scene, "camera").unwrap(), None);
        assert_eq!(engine.ptr(child, "parent").unwrap(), None);
        // A pointer to another object stays.
        assert_eq!(engine.ptr(other, "parent").unwrap(), Some(child));
        assert!(engine.value(camera).is_err());
        assert_eq!(engine.collection_items(scene, "objects").unwrap().len(), 2);
        assert!(engine.remove_object_unlinking(scene).is_err());

        let reopened = NativeEngine::from_bytes(engine.exact_save()).unwrap();
        assert_eq!(reopened.items(Kind::Object).len(), 2);
    }
}
