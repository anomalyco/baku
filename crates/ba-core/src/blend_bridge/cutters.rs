//! Resolve a Boolean modifier's Collection operand into typed mesh cutters.
//!
//! Blender stores direct members as `CollectionObject` links and nested
//! collections as `CollectionChild` links. The same object or collection can
//! appear more than once, and malformed files can contain cycles or dangling
//! links, so traversal is bounded and deduplicates by `(file, block)` address.
//! Linked collections/objects are resolved through `LinkedFiles` when a base
//! directory is available, and collection-instancing empties expand their
//! referenced collection with the instance transform and `instance_offset`.

use anyhow::{Context, Result, ensure};
use ba_data_abi::blend::{
    Blend,
    scene::{LinkedFiles, Object, ObjectType},
};
use glam::{Mat4, Vec3};
use std::collections::HashSet;

const OB_DUPLICOLLECTION: i16 = 1 << 8;

/// A resolved mesh cutter object, possibly residing in a linked library file
/// or expanded through a collection-instancing Empty.
pub(super) struct ResolvedCutter {
    /// `0` for the root `.blend`, otherwise an index into `LinkedFiles`.
    pub file_idx: usize,
    pub object: Object,
    /// Optional prefix transform (`empty_world * translate(-instance_offset)`)
    /// accumulated from enclosing collection instances.
    pub instance_xform: Option<Mat4>,
}

/// Resolve a local Collection pointer to distinct mesh cutter objects.
///
/// Direct objects are returned before nested child collections, each in
/// Blender list order; repeated objects and collections are visited once,
/// and `skip` (the modifier target) is omitted as in Blender's collection
/// cache. Transforms come from the typed `Object` records, including
/// evaluated parent matrices.
#[allow(dead_code)]
pub(super) fn collection(file: &Blend<'_>, old: u64, skip: u64) -> Result<Vec<Object>> {
    let resolved = collection_resolved(file, None, old, skip, &|_, obj| {
        Mat4::from_cols_array_2d(&obj.matrix_world)
    })?;
    Ok(resolved.into_iter().map(|c| c.object).collect())
}

fn doc_for<'a>(
    root: &'a Blend<'a>,
    linked: Option<&'a LinkedFiles<'a>>,
    file_idx: usize,
) -> Result<&'a Blend<'a>> {
    if file_idx == 0 {
        return Ok(root);
    }
    linked
        .and_then(|l| l.blend(file_idx))
        .with_context(|| format!("missing linked boolean library file #{file_idx}"))
}

fn resolve_id<'a>(
    root: &'a Blend<'a>,
    linked: Option<&'a LinkedFiles<'a>>,
    file_idx: usize,
    old: u64,
    kind: &str,
) -> Result<(usize, u64, &'a Blend<'a>, ba_data_abi::blend::Value<'a>)> {
    let doc = doc_for(root, linked, file_idx)?;
    let value = doc
        .get(old)
        .with_context(|| format!("missing boolean {kind} {old:#x}"))?;
    if value.ptr("id.lib") != 0 || value.ty() == "ID" {
        let linked = linked.with_context(|| {
            format!(
                "linked boolean {kind} '{}' requires a library base directory",
                value.id_name()
            )
        })?;
        let (def_file, def_old) = linked.resolve(file_idx, old).with_context(|| {
            format!(
                "unresolved linked boolean {kind} '{}' ({old:#x})",
                value.id_name()
            )
        })?;
        let def_doc = doc_for(root, Some(linked), def_file)?;
        let def_val = def_doc
            .get(def_old)
            .with_context(|| format!("missing linked boolean {kind} {def_old:#x}"))?;
        return Ok((def_file, def_old, def_doc, def_val));
    }
    Ok((file_idx, old, doc, value))
}

/// Resolve a Collection pointer (local or linked) to mesh cutter objects,
/// recursively traversing nested child collections and expanding
/// collection-instancing empties (`OB_DUPLICOLLECTION`).
pub(super) fn collection_resolved<'a>(
    root: &'a Blend<'a>,
    linked: Option<&'a LinkedFiles<'a>>,
    old: u64,
    skip: u64,
    world_of: &dyn Fn(usize, &Object) -> Mat4,
) -> Result<Vec<ResolvedCutter>> {
    ensure!(old != 0, "missing boolean collection");
    let mut cutters = Vec::new();
    let mut seen_direct_objects = HashSet::new();
    let mut seen_direct_collections = HashSet::new();
    let mut instance_stack = Vec::new();
    collect_recursive(
        root,
        linked,
        0,
        old,
        skip,
        None,
        world_of,
        &mut seen_direct_collections,
        &mut seen_direct_objects,
        &mut instance_stack,
        &mut cutters,
    )?;
    Ok(cutters)
}

#[allow(clippy::too_many_arguments)]
fn collect_recursive<'a>(
    root: &'a Blend<'a>,
    linked: Option<&'a LinkedFiles<'a>>,
    start_file: usize,
    start_old: u64,
    skip: u64,
    instance_xform: Option<Mat4>,
    world_of: &dyn Fn(usize, &Object) -> Mat4,
    seen_collections: &mut HashSet<(usize, u64)>,
    seen_objects: &mut HashSet<(usize, u64)>,
    instance_stack: &mut Vec<(usize, u64)>,
    cutters: &mut Vec<ResolvedCutter>,
) -> Result<()> {
    let mut pending = vec![(start_file, start_old)];
    while let Some((cur_file, cur_old)) = pending.pop() {
        let (col_file, col_old, _col_doc, collection) =
            resolve_id(root, linked, cur_file, cur_old, "collection")?;
        if !seen_collections.insert((col_file, col_old)) {
            continue;
        }
        ensure!(
            collection.ty() == "Collection",
            "boolean collection {col_old:#x} is a {} placeholder, not a Collection",
            collection.ty()
        );
        ensure!(
            collection
                .field("gobject")
                .is_some_and(|value| value.ty() == "ListBase")
                && collection
                    .field("children")
                    .is_some_and(|value| value.ty() == "ListBase"),
            "boolean collection '{}' has an invalid layout",
            collection.id_name()
        );

        for link in collection.list("gobject") {
            ensure!(
                link.ty() == "CollectionObject",
                "boolean collection '{}' has an invalid object link",
                collection.id_name()
            );
            let object_old = link.ptr("ob");
            ensure!(
                object_old != 0,
                "boolean collection '{}' has a null object link",
                collection.id_name()
            );
            let (obj_file, obj_old, obj_doc, value) =
                resolve_id(root, linked, col_file, object_old, "object")?;
            if instance_xform.is_none() && obj_file == 0 && obj_old == skip {
                continue;
            }
            if !seen_objects.insert((obj_file, obj_old)) {
                continue;
            }
            ensure!(
                value.ty() == "Object",
                "boolean collection '{}' references non-object type {}",
                collection.id_name(),
                value.ty()
            );
            let object = obj_doc.object(obj_old).with_context(|| {
                format!(
                    "boolean collection '{}' references unreadable object {obj_old:#x}",
                    collection.id_name()
                )
            })?;
            if object.ty == ObjectType::Empty
                && object.transflag & OB_DUPLICOLLECTION != 0
                && object.instance_collection != 0
            {
                let (inst_file, inst_old, _, inst_col) = resolve_id(
                    root,
                    linked,
                    obj_file,
                    object.instance_collection,
                    "collection",
                )?;
                ensure!(
                    !instance_stack.contains(&(inst_file, inst_old)),
                    "cyclic boolean collection instance '{}'",
                    object.name
                );
                let offset = if inst_col.field("instance_offset").is_some() {
                    Vec3::from_array(inst_col.floats::<3>("instance_offset"))
                } else {
                    Vec3::ZERO
                };
                ensure!(offset.is_finite(), "non-finite collection instance offset");
                let empty_world = world_of(obj_file, &object);
                let local_xform = empty_world * Mat4::from_translation(-offset);
                let next_xform = match instance_xform {
                    Some(prefix) => prefix * local_xform,
                    None => local_xform,
                };
                instance_stack.push((inst_file, inst_old));
                let mut inst_seen_cols = HashSet::new();
                let mut inst_seen_objs = HashSet::new();
                let res = collect_recursive(
                    root,
                    linked,
                    inst_file,
                    inst_old,
                    skip,
                    Some(next_xform),
                    world_of,
                    &mut inst_seen_cols,
                    &mut inst_seen_objs,
                    instance_stack,
                    cutters,
                );
                instance_stack.pop();
                res?;
                continue;
            }
            ensure!(
                object.ty == ObjectType::Mesh,
                "non-mesh boolean cutter '{}' ({})",
                object.name,
                object.kind
            );
            cutters.push(ResolvedCutter {
                file_idx: obj_file,
                object,
                instance_xform,
            });
        }

        let mut children = Vec::new();
        for link in collection.list("children") {
            ensure!(
                link.ty() == "CollectionChild",
                "boolean collection '{}' has an invalid child link",
                collection.id_name()
            );
            let child_old = link.ptr("collection");
            ensure!(
                child_old != 0,
                "boolean collection '{}' has a missing child collection",
                collection.id_name()
            );
            children.push((col_file, child_old));
        }
        // LIFO pending preserves pre-order traversal of Blender's child list.
        pending.extend(children.into_iter().rev());
    }
    Ok(())
}