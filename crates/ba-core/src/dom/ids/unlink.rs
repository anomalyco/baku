//! Removing an object with what points at it.

use super::{all_collection_keys, collection_object_links, remove_bases_from_scene, scene_infos};
use crate::dom::{Edit, Handle, Key, Kind, NativeEngine, Result, ShimError};
use std::collections::HashSet;

/// The offsets in one struct of the pointers that hold `target`. An ID's place in its list
/// (`ID.next`, `ID.prev`) is not a use of its neighbour.
#[allow(clippy::too_many_arguments)]
fn pointer_offsets(
    dna: &ba_blend::Dna,
    endian: ba_blend::Endian,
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
fn clear_pointers(e: &mut Edit<'_>, target: u64, skip: &HashSet<(u64, u64)>) -> Result<usize> {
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
        let key = handle.key;
        let old = handle.old();
        self.edit(move |e: &mut Edit<'_>| -> Result<usize> {
            let mut gone: HashSet<(u64, u64)> = HashSet::new();
            let mut links = Vec::new();
            for collection in all_collection_keys(e)? {
                for link in collection_object_links(e, collection, old)? {
                    links.push((collection, link));
                }
            }
            for (collection, link) in links {
                e.unlink(collection, "gobject", link)?;
                e.delete(link)?;
                gone.insert((link.owner, link.old));
            }
            let objects = HashSet::from([old]);
            for scene in scene_infos(e)? {
                for base in remove_bases_from_scene(e, &scene, &objects)? {
                    gone.insert((base.owner, base.old));
                }
            }
            let cleared = clear_pointers(e, old, &gone)?;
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
