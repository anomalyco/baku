//! Resolve a Boolean modifier's Collection operand into typed mesh cutters.
//!
//! Blender stores direct members as `CollectionObject` links and nested
//! collections as `CollectionChild` links. The same object or collection can
//! appear more than once, and malformed files can contain cycles or dangling
//! links, so traversal is bounded and deduplicates by block address.

use anyhow::{Context, Result, anyhow, ensure};
use ba_blend::{
    Blend,
    scene::{Object, ObjectType},
};
use std::collections::{HashMap, HashSet};

/// Resolve a Collection pointer to distinct mesh cutter objects.
///
/// Direct objects are returned before nested child collections, each in
/// Blender list order; repeated objects and collections are visited once,
/// and `skip` (the modifier target) is omitted as in Blender's collection
/// cache. At most `limit` cutters are materialized. Transforms come from the
/// typed `Object` records, including evaluated parent matrices.
pub(super) fn collection(
    file: &Blend<'_>,
    old: u64,
    skip: u64,
    limit: usize,
) -> Result<Vec<Object>> {
    ensure!(old != 0, "missing boolean collection");
    ensure!(limit > 0, "invalid boolean operand limit");
    let root = file
        .get(old)
        .with_context(|| format!("missing boolean collection {old:#x}"))?;

    let mut objects = file
        .objects()
        .map(|object| (object.old, object))
        .collect::<HashMap<_, _>>();
    let mut seen_collections = HashSet::new();
    let mut seen_objects = HashSet::new();
    let mut pending = vec![root];
    let mut cutters = Vec::new();
    // Every real CollectionObject / CollectionChild link owns a block. A valid
    // file cannot have more links than blocks, which bounds malformed graphs.
    let mut budget = file.blocks().len();

    while let Some(collection) = pending.pop() {
        if !seen_collections.insert(collection.old()) {
            continue;
        }
        ensure!(
            collection.ty() == "Collection",
            "boolean collection {:#x} is an unsupported {} placeholder",
            collection.old(),
            collection.ty()
        );
        ensure!(
            collection.ptr("id.lib") == 0,
            "linked boolean collection '{}' is unsupported",
            collection.id_name()
        );
        ensure!(
            collection
                .field("gobject")
                .is_some_and(|value| value.ty() == "ListBase")
                && collection
                    .field("children")
                    .is_some_and(|value| value.ty() == "ListBase"),
            "boolean collection '{}' has an unsupported layout",
            collection.id_name()
        );

        for link in collection.list("gobject") {
            budget = budget
                .checked_sub(1)
                .ok_or_else(|| anyhow!("boolean collection traversal limit exceeded"))?;
            ensure!(
                link.ty() == "CollectionObject",
                "boolean collection '{}' has an unsupported object link",
                collection.id_name()
            );
            let object_old = link.ptr("ob");
            ensure!(
                object_old != 0,
                "boolean collection '{}' has a null object link",
                collection.id_name()
            );
            if object_old == skip || !seen_objects.insert(object_old) {
                continue;
            }
            ensure!(cutters.len() < limit, "too many boolean operands");
            let value = file.get(object_old).with_context(|| {
                format!(
                    "boolean collection '{}' references missing object {object_old:#x}",
                    collection.id_name()
                )
            })?;
            ensure!(
                value.ty() == "Object",
                "boolean collection '{}' references unsupported object type {}",
                collection.id_name(),
                value.ty()
            );
            ensure!(
                value.ptr("id.lib") == 0,
                "boolean collection '{}' references linked object '{}'",
                collection.id_name(),
                value.id_name()
            );
            let object = objects.remove(&object_old).with_context(|| {
                format!(
                    "boolean collection '{}' references unsupported object {object_old:#x}",
                    collection.id_name()
                )
            })?;
            ensure!(
                object.ty == ObjectType::Mesh,
                "unsupported non-mesh boolean cutter '{}' ({})",
                object.name,
                object.kind
            );
            cutters.push(object);
        }

        let mut children = Vec::new();
        for link in collection.list("children") {
            budget = budget
                .checked_sub(1)
                .ok_or_else(|| anyhow!("boolean collection traversal limit exceeded"))?;
            ensure!(
                link.ty() == "CollectionChild",
                "boolean collection '{}' has an unsupported child link",
                collection.id_name()
            );
            let child = link.follow("collection").with_context(|| {
                format!(
                    "boolean collection '{}' has a missing child collection",
                    collection.id_name()
                )
            })?;
            children.push(child);
        }
        // LIFO pending preserves pre-order traversal of Blender's child list.
        pending.extend(children.into_iter().rev());
    }
    Ok(cutters)
}
