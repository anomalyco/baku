use super::{Edit, Handle, Key, Kind, NativeEngine, Result, ShimError, edit::CacheOp};
use std::collections::HashSet;

mod unlink;
pub(super) use unlink::clear_pointers;

const BASE_FLAG: i64 = 726;
const BASE_FLAG_FROM_COLLECTION: i64 = 214;

fn has_field(e: &Edit<'_>, ty: &str, path: &str) -> bool {
    let dna = e.file.dna();
    let Some(mut sdna) = dna.find(ty) else {
        return false;
    };
    let mut parts = path.split('.').peekable();
    while let Some(name) = parts.next() {
        let Some(field) = dna.field(sdna, name) else {
            return false;
        };
        if parts.peek().is_none() {
            return true;
        }
        if field.pointer {
            return false;
        }
        let Some(next) = dna.find(dna.type_name(field.ty)) else {
            return false;
        };
        sdna = next;
    }
    false
}

fn int_if(e: &mut Edit<'_>, key: Key, ty: &str, field: &str, value: i64) -> Result<()> {
    if has_field(e, ty, field) {
        e.int(key, field, value)?;
    }
    Ok(())
}

fn floats_if(e: &mut Edit<'_>, key: Key, ty: &str, field: &str, values: &[f32]) -> Result<()> {
    if has_field(e, ty, field) {
        e.floats(key, field, values)?;
    }
    Ok(())
}

fn ptr_if(e: &mut Edit<'_>, key: Key, ty: &str, field: &str, value: u64) -> Result<()> {
    if has_field(e, ty, field) {
        e.ptr(key, field, value)?;
    }
    Ok(())
}

fn fail(message: impl Into<String>) -> ShimError {
    ShimError::invalid(message.into())
}

fn collection_target(engine: &NativeEngine, handle: Handle) -> Result<Handle> {
    let ty = {
        let value = engine.value(handle)?;
        value.ty()
    };
    match ty {
        "Collection" => Ok(handle),
        "Scene" => engine
            .ptr(handle, "master_collection")?
            .ok_or_else(|| ShimError::missing("scene has no master collection")),
        other => Err(fail(format!("expected Collection or Scene, got {other}"))),
    }
}

fn object_target(engine: &NativeEngine, handle: Handle) -> Result<u64> {
    let value = engine.value(handle)?;
    if value.ty() != "Object" {
        return Err(fail(format!("expected Object, got {}", value.ty())));
    }
    Ok(handle.old())
}

#[derive(Clone)]
struct SceneInfo {
    scene: Key,
    master: Option<Key>,
    view_layers: Vec<Key>,
}

fn scene_infos(e: &Edit<'_>) -> Result<Vec<SceneInfo>> {
    let mut out = Vec::new();
    for value in e.file.ids("SC") {
        let scene = Key::id(value.old());
        let master_old = value.ptr("master_collection");
        let master = (master_old != 0).then(|| Key::data(scene.owner, master_old));
        let mut view_layers = Vec::new();
        for layer in value.list("view_layers") {
            view_layers.push(Key::data(scene.owner, layer.old()));
        }
        out.push(SceneInfo {
            scene,
            master,
            view_layers,
        });
    }
    Ok(out)
}

fn scene_view_layers(e: &Edit<'_>, scene: Key) -> Result<Vec<Key>> {
    let value = e.value(scene)?;
    let mut out = Vec::new();
    for layer in value.list("view_layers") {
        out.push(Key::data(scene.owner, layer.old()));
    }
    Ok(out)
}

fn all_collection_keys(e: &Edit<'_>) -> Result<Vec<Key>> {
    let mut seen = HashSet::new();
    let mut out = Vec::new();
    for value in e.file.ids("GR") {
        let key = Key::id(value.old());
        if seen.insert(key) {
            out.push(key);
        }
    }
    for value in e.file.ids("SC") {
        let master = value.ptr("master_collection");
        if master != 0 {
            let key = Key::data(value.old(), master);
            if seen.insert(key) {
                out.push(key);
            }
        }
    }
    Ok(out)
}

fn collection_child_links(e: &Edit<'_>, parent: Key, child: u64) -> Result<Vec<Key>> {
    let data = e.collection_data(parent)?;
    let mut out = Vec::new();
    for &(link, target) in &data.children {
        if target == child {
            out.push(Key::data(parent.owner, link));
        }
    }
    Ok(out)
}

fn collection_object_links(e: &Edit<'_>, collection: Key, object: u64) -> Result<Vec<Key>> {
    let data = e.collection_data(collection)?;
    Ok(data
        .object_links(object)
        .iter()
        .map(|&link| Key::data(collection.owner, link))
        .collect())
}

#[derive(Clone)]
struct LcInfo {
    key: Key,
    collection: u64,
    children: Vec<LcInfo>,
}

fn lc_tree_from_list(
    e: &Edit<'_>,
    owner: Key,
    list: &str,
    seen: &mut HashSet<Key>,
) -> Result<Vec<LcInfo>> {
    let value = e.value(owner)?;
    let mut out = Vec::new();
    for item in value.list(list) {
        let key = Key::data(owner.owner, item.old());
        let collection = item.ptr("collection");
        let mut children = Vec::new();
        if seen.insert(key) {
            children = lc_tree_from_list(e, key, "layer_collections", seen)?;
        }
        out.push(LcInfo {
            key,
            collection,
            children,
        });
    }
    Ok(out)
}

fn find_lc_keys(nodes: &[LcInfo], collection: u64, out: &mut Vec<Key>) {
    for node in nodes {
        if node.collection == collection {
            out.push(node.key);
        }
        find_lc_keys(&node.children, collection, out);
    }
}

fn collect_lc_removals(nodes: &[LcInfo], target: u64, parent: Key, out: &mut Vec<(Key, LcInfo)>) {
    for node in nodes {
        if node.collection == target {
            out.push((parent, node.clone()));
        } else {
            collect_lc_removals(&node.children, target, node.key, out);
        }
    }
}

fn collect_child_lc_removals(
    nodes: &[LcInfo],
    parent_collection: u64,
    child_collection: u64,
    out: &mut Vec<(Key, LcInfo)>,
) {
    for node in nodes {
        if node.collection == parent_collection {
            for child in &node.children {
                if child.collection == child_collection {
                    out.push((node.key, child.clone()));
                }
            }
        }
        collect_child_lc_removals(&node.children, parent_collection, child_collection, out);
    }
}

fn collect_lc_keys(node: &LcInfo, out: &mut HashSet<Key>) {
    out.insert(node.key);
    for child in &node.children {
        collect_lc_keys(child, out);
    }
}

fn delete_lc_node(e: &mut Edit<'_>, node: &LcInfo) -> Result<()> {
    for child in &node.children {
        e.unlink(node.key, "layer_collections", child.key)?;
        delete_lc_node(e, child)?;
    }
    e.delete(node.key)?;
    Ok(())
}

fn remove_lc_removals(
    e: &mut Edit<'_>,
    removals: &[(Key, LcInfo)],
    removed_keys: &mut HashSet<Key>,
) -> Result<()> {
    for (parent, node) in removals {
        e.unlink(*parent, "layer_collections", node.key)?;
        collect_lc_keys(node, removed_keys);
        delete_lc_node(e, node)?;
    }
    Ok(())
}

fn clear_removed_active_collections(
    e: &mut Edit<'_>,
    scenes: &[SceneInfo],
    removed_keys: &HashSet<Key>,
) -> Result<()> {
    for scene in scenes {
        for view_layer in &scene.view_layers {
            let vl = e.value(*view_layer)?;
            let active = vl.ptr("active_collection");
            if active != 0 && removed_keys.contains(&Key::data(view_layer.owner, active)) {
                let root = vl.list("layer_collections").next().map_or(0, |lc| lc.old());
                let fallback = if root != 0 && !removed_keys.contains(&Key::data(view_layer.owner, root)) {
                    root
                } else {
                    0
                };
                e.ptr(*view_layer, "active_collection", fallback)?;
            }
        }
    }
    Ok(())
}

fn scene_collections(
    e: &Edit<'_>,
    master: Key,
    removed_collections: &HashSet<u64>,
) -> Result<HashSet<u64>> {
    let mut collections = HashSet::new();
    let mut stack = vec![master];
    let mut seen = HashSet::new();
    while let Some(key) = stack.pop() {
        if !seen.insert(key) || removed_collections.contains(&key.old) {
            continue;
        }
        let Ok(value) = e.value(key) else {
            continue;
        };
        if value.ty() != "Collection" {
            continue;
        }
        collections.insert(key.old);
        let data = e.collection_data(key)?;
        for &(_, child) in &data.children {
            if child != 0 && !removed_collections.contains(&child) {
                stack.push(Key::id(child));
            }
        }
    }
    Ok(collections)
}

fn scene_reachable(
    e: &Edit<'_>,
    master: Key,
    skip_links: &HashSet<Key>,
    removed_collections: &HashSet<u64>,
) -> Result<(HashSet<u64>, HashSet<u64>)> {
    let mut collections = HashSet::new();
    let mut objects = HashSet::new();
    let mut stack = vec![master];
    let mut seen = HashSet::new();
    while let Some(key) = stack.pop() {
        if !seen.insert(key) || removed_collections.contains(&key.old) {
            continue;
        }
        let Ok(value) = e.value(key) else {
            continue;
        };
        if value.ty() != "Collection" {
            continue;
        }
        collections.insert(key.old);
        let data = e.collection_data(key)?;
        for &(link, object) in &data.links {
            let link_key = Key::data(key.owner, link);
            if skip_links.contains(&link_key) {
                continue;
            }
            if object != 0 {
                objects.insert(object);
            }
        }
        for &(link, child) in &data.children {
            let link_key = Key::data(key.owner, link);
            if skip_links.contains(&link_key) {
                continue;
            }
            if child != 0 && !removed_collections.contains(&child) {
                stack.push(Key::id(child));
            }
        }
    }
    Ok((collections, objects))
}

fn collection_reaches(e: &Edit<'_>, start: Key, target: u64) -> Result<bool> {
    let mut stack = vec![start];
    let mut seen = HashSet::new();
    while let Some(key) = stack.pop() {
        if !seen.insert(key) {
            continue;
        }
        if key.old == target {
            return Ok(true);
        }
        let Ok(value) = e.value(key) else {
            continue;
        };
        for link in value.list("children") {
            let child = link.ptr("collection");
            if child != 0 {
                stack.push(Key::id(child));
            }
        }
    }
    Ok(false)
}

#[derive(Clone)]
struct CollInfo {
    old: u64,
    objects: Vec<u64>,
    children: Vec<CollInfo>,
}

fn collect_coll_info(e: &Edit<'_>, key: Key, path: &mut Vec<Key>) -> Result<CollInfo> {
    if path.len() >= 64 {
        return Err(fail("collection nesting limit exceeded"));
    }
    let value = e.value(key)?;
    let mut objects = Vec::new();
    for link in value.list("gobject") {
        let object = link.ptr("ob");
        if object != 0 {
            objects.push(object);
        }
    }
    path.push(key);
    let mut children = Vec::new();
    for link in value.list("children") {
        let child = link.ptr("collection");
        if child == 0 {
            continue;
        }
        let child_key = Key::id(child);
        if path.contains(&child_key) {
            continue;
        }
        children.push(collect_coll_info(e, child_key, path)?);
    }
    path.pop();
    Ok(CollInfo {
        old: key.old,
        objects,
        children,
    })
}

fn coll_info_objects(info: &CollInfo, out: &mut HashSet<u64>) {
    for &object in &info.objects {
        out.insert(object);
    }
    for child in &info.children {
        coll_info_objects(child, out);
    }
}

fn create_lc_tree(e: &mut Edit<'_>, scene_owner: u64, parent: Key, info: &CollInfo) -> Result<()> {
    let lc = e.add(scene_owner, "LayerCollection", 1)?;
    e.ptr(lc, "collection", info.old)?;
    e.int(lc, "local_collections_bits", -1)?;
    e.push(parent, "layer_collections", lc)?;
    for child in &info.children {
        create_lc_tree(e, scene_owner, lc, child)?;
    }
    Ok(())
}

fn add_bases_to_views(
    e: &mut Edit<'_>,
    scene_owner: u64,
    view_layers: &[Key],
    objects: &HashSet<u64>,
) -> Result<()> {
    for &view_layer in view_layers {
        let existing = e.view_data(view_layer)?;
        let mut ordered: Vec<u64> = objects.iter().copied().collect();
        ordered.sort_unstable();
        for object in ordered {
            if existing.contains_object(object) {
                continue;
            }
            let base = e.add(scene_owner, "Base", 1)?;
            e.ptr(base, "object", object)?;
            e.int(base, "flag", BASE_FLAG)?;
            e.int(base, "flag_from_collection", BASE_FLAG_FROM_COLLECTION)?;
            e.push(view_layer, "object_bases", base)?;
            e.note_view_base_added(view_layer, base.old(), object);
        }
    }
    Ok(())
}

fn remove_bases_from_scene(
    e: &mut Edit<'_>,
    scene: &SceneInfo,
    objects: &HashSet<u64>,
) -> Result<Vec<Key>> {
    let mut removed = Vec::new();
    let mut removed_olds = HashSet::new();
    for &view_layer in &scene.view_layers {
        let view = e.view_data(view_layer)?;
        let mut bases = Vec::new();
        for &object in objects {
            for &base_old in view.bases_for(object) {
                bases.push((base_old, object));
            }
        }
        bases.sort_unstable();
        bases.dedup();
        let active = e.value(view_layer)?.ptr("basact");
        let mut clear_active = false;
        for (base_old, object) in bases {
            let base_key = Key::data(view_layer.owner, base_old);
            if active == base_old {
                clear_active = true;
            }
            e.unlink(view_layer, "object_bases", base_key)?;
            e.delete(base_key)?;
            e.note_view_base_removed(view_layer, base_old, object);
            removed.push(base_key);
            removed_olds.insert(base_old);
        }
        if clear_active {
            e.ptr(view_layer, "basact", 0)?;
        }
    }
    let scene_basact = e.value(scene.scene)?.ptr("basact");
    if !removed_olds.is_empty() && removed_olds.contains(&scene_basact) {
        e.ptr(scene.scene, "basact", 0)?;
    }
    Ok(removed)
}

#[allow(clippy::too_many_arguments)]
fn scan_pointer_struct(
    dna: &ba_blend::Dna,
    endian: ba_blend::Endian,
    pointer_size: usize,
    bytes: &[u8],
    sdna: usize,
    struct_name: &str,
    target: u64,
    depth: usize,
) -> Option<String> {
    if depth > 24 {
        return None;
    }
    let structure = dna.structure(sdna)?;
    let in_id = structure.name == "ID";
    for field in &structure.fields {
        let full_name = dna.member_name(field.name);
        if field.pointer {
            if in_id && matches!(full_name, "*next" | "*prev") {
                continue;
            }
            for index in 0..field.count {
                let at = field.offset.checked_add(index.checked_mul(pointer_size)?)?;
                let raw = bytes.get(at..at + pointer_size)?;
                let pointer = match pointer_size {
                    4 => endian.u32(raw.try_into().ok()?) as u64,
                    _ => endian.u64(raw.try_into().ok()?),
                };
                if pointer == target {
                    return Some(format!("{struct_name}.{full_name}"));
                }
            }
        } else {
            let type_name = dna.type_name(field.ty);
            if let Some(child) = dna.find(type_name) {
                let child_size = dna.structure(child)?.size;
                if child_size == 0 {
                    continue;
                }
                for index in 0..field.count {
                    let at = field.offset.checked_add(index.checked_mul(child_size)?)?;
                    let Some(slice) = bytes.get(at..at + child_size) else {
                        continue;
                    };
                    if let Some(found) = scan_pointer_struct(
                        dna,
                        endian,
                        pointer_size,
                        slice,
                        child,
                        type_name,
                        target,
                        depth + 1,
                    ) {
                        return Some(format!("{struct_name}.{full_name}->{found}"));
                    }
                }
            }
        }
    }
    None
}

fn find_pointer_reference(
    file: &ba_blend::Blend<'_>,
    target: u64,
    skip_owner: u64,
    skip_entries: &HashSet<(u64, u64)>,
) -> Result<Option<String>> {
    let dna = file.dna();
    let header = file.header();
    let mut owner = 0u64;
    for block in file.blocks() {
        if block.code == *b"DATA" {
            if owner == skip_owner || skip_entries.contains(&(owner, block.old)) {
                continue;
            }
        } else {
            owner = block.old;
            if owner == skip_owner || skip_entries.contains(&(block.old, block.old)) {
                continue;
            }
        }
        if block.sdna == 0 {
            continue;
        }
        let Some(structure) = dna.structure(block.sdna) else {
            continue;
        };
        if structure.size == 0 || block.count == 0 {
            continue;
        }
        let payload = file.payload(block);
        for index in 0..block.count {
            let Some(start) = index.checked_mul(structure.size) else {
                break;
            };
            let Some(element) = payload.get(start..start + structure.size) else {
                break;
            };
            if let Some(path) = scan_pointer_struct(
                dna,
                header.endian,
                header.pointer_size,
                element,
                block.sdna,
                &structure.name,
                target,
                0,
            ) {
                return Ok(Some(path));
            }
        }
    }
    Ok(None)
}

fn material_slot_reference(file: &ba_blend::Blend<'_>, target: u64) -> Option<String> {
    let header = file.header();
    let pointer_size = header.pointer_size;
    for code in ["OB", "ME", "CU", "CV", "VO", "MB"] {
        for value in file.ids(code) {
            let count = value.int("totcol");
            if count <= 0 {
                continue;
            }
            let Some(bytes) = value.data("mat") else {
                continue;
            };
            let slots = (count as usize).min(bytes.len() / pointer_size);
            for index in 0..slots {
                let at = index * pointer_size;
                let pointer = if pointer_size == 4 {
                    let raw: [u8; 4] = bytes.get(at..at + 4)?.try_into().ok()?;
                    header.endian.u32(raw) as u64
                } else {
                    let raw: [u8; 8] = bytes.get(at..at + 8)?.try_into().ok()?;
                    header.endian.u64(raw)
                };
                if pointer == target {
                    return Some(format!(
                        "{} '{}' material slot",
                        value.ty(),
                        value.id_name()
                    ));
                }
            }
        }
    }
    None
}

fn set_object_defaults(e: &mut Edit<'_>, key: Key) -> Result<()> {
    const IDENT4: [f32; 16] = [
        1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
    ];
    if has_field(e, "Object", "scale") {
        e.floats(key, "scale", &[1.0, 1.0, 1.0])?;
    } else if has_field(e, "Object", "size") {
        e.floats(key, "size", &[1.0, 1.0, 1.0])?;
    }
    floats_if(e, key, "Object", "dsize", &[0.0, 0.0, 0.0])?;
    floats_if(e, key, "Object", "dscale", &[1.0, 1.0, 1.0])?;
    floats_if(e, key, "Object", "ima_ofs", &[-0.5, -0.5])?;
    floats_if(e, key, "Object", "dupfacesca", &[1.0])?;
    floats_if(e, key, "Object", "parent_bone_head_tail_factor", &[1.0])?;
    floats_if(e, key, "Object", "shadow_terminator_geometry_offset", &[0.1])?;
    e.floats(key, "quat", &[1.0, 0.0, 0.0, 0.0])?;
    e.floats(key, "dquat", &[1.0, 0.0, 0.0, 0.0])?;
    e.floats(key, "rotAxis", &[0.0, 1.0, 0.0])?;
    e.floats(key, "drotAxis", &[0.0, 1.0, 0.0])?;
    e.floats(key, "parentinv", &IDENT4)?;
    e.floats(key, "constinv", &IDENT4)?;
    e.int(key, "rotmode", 1)?;
    e.floats(key, "col", &[1.0, 1.0, 1.0, 1.0])?;
    e.floats(key, "empty_drawsize", &[1.0])?;
    e.int(key, "empty_drawtype", 1)?;
    int_if(e, key, "Object", "dt", 5)?;
    int_if(e, key, "Object", "duplicator_visibility_flag", 3)?;
    e.int(key, "trackflag", 1)?;
    e.int(key, "upflag", 2)?;
    e.int(key, "lay", 1)?;
    Ok(())
}

fn init_scene(e: &mut Edit<'_>, scene: Key) -> Result<()> {
    let owner = scene.owner;
    let master = e.add(owner, "Collection", 1)?;
    e.string(master, "id.name", "GRScene Collection")?;
    e.int(master, "id.flag", 1024)?;
    e.int(master, "id.us", 1)?;
    ptr_if(e, master, "Collection", "owner_id", scene.old())?;
    e.int(master, "flag", 32)?;
    e.int(master, "color_tag", -1)?;
    e.ptr(scene, "master_collection", master.old())?;

    let view_layer = e.add(owner, "ViewLayer", 1)?;
    e.string(view_layer, "name", "ViewLayer")?;
    e.int(view_layer, "flag", 5)?;
    e.int(view_layer, "layflag", 32767)?;
    e.int(view_layer, "passflag", 1)?;
    e.floats(view_layer, "pass_alpha_threshold", &[0.5])?;
    e.int(view_layer, "cryptomatte_flag", 8)?;
    e.int(view_layer, "cryptomatte_levels", 6)?;

    let layer_collection = e.add(owner, "LayerCollection", 1)?;
    e.ptr(layer_collection, "collection", master.old())?;
    e.int(layer_collection, "local_collections_bits", -1)?;
    e.push(view_layer, "layer_collections", layer_collection)?;
    e.ptr(view_layer, "active_collection", layer_collection.old())?;
    e.push(scene, "view_layers", view_layer)?;

    let tools = e.add(owner, "ToolSettings", 1)?;
    e.ptr(scene, "toolsettings", tools.old())?;
    Ok(())
}

fn set_defaults(e: &mut Edit<'_>, kind: Kind, key: Key, name: &str) -> Result<()> {
    match kind {
        Kind::Object => set_object_defaults(e, key)?,
        Kind::Mesh => {
            e.int(key, "act_face", -1)?;
            e.int(key, "flag", 16640)?;
            e.int(key, "texflag", 1)?;
            e.floats(key, "size", &[1.0, 1.0, 1.0])?;
            e.floats(key, "smoothresh", &[std::f32::consts::FRAC_PI_6])?;
            e.floats(key, "remesh_voxel_size", &[0.1])?;
            e.int(key, "face_sets_color_default", 1)?;
            e.int(key, "subdiv", 1)?;
            e.int(key, "subdivr", 1)?;
        }
        Kind::Material => {
            e.floats(key, "r", &[0.8])?;
            e.floats(key, "g", &[0.8])?;
            e.floats(key, "b", &[0.8])?;
            e.floats(key, "a", &[1.0])?;
            e.floats(key, "alpha", &[1.0])?;
            e.floats(key, "specr", &[1.0])?;
            e.floats(key, "specg", &[1.0])?;
            e.floats(key, "specb", &[1.0])?;
            e.floats(key, "spec", &[0.5])?;
            e.floats(key, "gloss_mir", &[1.0])?;
            e.floats(key, "roughness", &[0.4])?;
            e.floats(key, "metallic", &[0.0])?;
            floats_if(e, key, "Material", "alpha_threshold", &[0.5])?;
            e.floats(key, "line_col", &[0.0, 0.0, 0.0, 1.0])?;
            e.int(key, "pr_type", 1)?;
            e.int(key, "blend_method", 0)?;
            e.int(key, "blend_shadow", 1)?;
            // Transparent shadows, as in Blender's own new materials: clear surfaces let light through.
            int_if(e, key, "Material", "blend_flag", 1 << 6)?;
            e.int(key, "flag", 0)?;
            if e.file.dna().find("bNodeTree").is_some() {
                let tree = super::shader_slots::write_shader_tree(
                    e,
                    key.old(),
                    [0.8, 0.8, 0.8, 1.0],
                    0.5,
                    0.0,
                )?;
                e.ptr(key, "nodetree", tree.old)?;
                int_if(e, key, "Material", "use_nodes", 1)?;
            }
        }
        Kind::ShaderNodeTree => {
            e.string(key, "idname", "ShaderNodeTree")?;
            int_if(e, key, "bNodeTree", "next_node_identifier_seed", 1)?;
            int_if(e, key, "bNodeTree", "default_group_node_width", 140)?;
        }
        Kind::Camera => {
            e.int(key, "flag", 4)?;
            e.floats(key, "passepartalpha", &[0.5])?;
            e.floats(key, "clipsta", &[0.1])?;
            e.floats(key, "clipend", &[1000.0])?;
            e.floats(key, "lens", &[50.0])?;
            e.floats(key, "ortho_scale", &[6.0])?;
            e.floats(key, "drawsize", &[1.0])?;
            e.floats(key, "sensor_x", &[36.0])?;
            e.floats(key, "sensor_y", &[24.0])?;
            floats_if(e, key, "Camera", "dof.focus_distance", &[10.0])?;
            floats_if(e, key, "Camera", "dof.aperture_fstop", &[2.8])?;
            floats_if(e, key, "Camera", "dof.aperture_ratio", &[1.0])?;
            if e.file
                .dna()
                .field(e.file.dna().find("Camera").unwrap(), "panorama_type")
                .is_some()
            {
                e.int(key, "panorama_type", 2)?;
                e.floats(key, "fisheye_fov", &[std::f32::consts::PI])?;
                e.floats(key, "fisheye_lens", &[10.5])?;
            }
            if e.file
                .dna()
                .field(
                    e.file.dna().find("Camera").unwrap(),
                    "composition_guide_color",
                )
                .is_some()
            {
                e.floats(key, "composition_guide_color", &[0.5, 0.5, 0.5, 1.])?;
            }
        }
        Kind::Light => {
            e.int(key, "type", 0)?;
            e.floats(key, "r", &[1.0])?;
            e.floats(key, "g", &[1.0])?;
            e.floats(key, "b", &[1.0])?;
            floats_if(e, key, "Lamp", "temperature", &[6500.0])?;
            floats_if(e, key, "Lamp", "energy_new", &[10.0])?;
            e.floats(key, "energy", &[10.0])?;
            e.int(key, "mode", 2_097_153)?;
            floats_if(e, key, "Lamp", "radius", &[0.0])?;
            e.floats(key, "spotsize", &[std::f32::consts::FRAC_PI_4])?;
            e.floats(key, "spotblend", &[0.15])?;
            e.int(key, "area_shape", 0)?;
            e.floats(key, "area_size", &[0.25])?;
            e.floats(key, "area_sizey", &[0.25])?;
            e.floats(key, "area_sizez", &[0.25])?;
            e.floats(key, "area_spread", &[std::f32::consts::PI])?;
            e.floats(key, "sun_angle", &[0.009_180_433])?;
            e.floats(key, "clipsta", &[0.05])?;
            e.floats(key, "clipend", &[30.002])?;
            e.floats(key, "att_dist", &[40.0])?;
            floats_if(e, key, "Lamp", "diff_fac", &[1.0])?;
            floats_if(e, key, "Lamp", "spec_fac", &[1.0])?;
            floats_if(e, key, "Lamp", "transmission_fac", &[1.0])?;
            floats_if(e, key, "Lamp", "volume_fac", &[1.0])?;
            floats_if(e, key, "Lamp", "shadow_jitter_overblur", &[10.0])?;
            floats_if(e, key, "Lamp", "shadow_filter_radius", &[1.0])?;
            floats_if(e, key, "Lamp", "shadow_maximum_resolution", &[0.001])?;
        }
        Kind::Collection => {
            e.int(key, "flag", 0)?;
            e.int(key, "color_tag", -1)?;
        }
        Kind::Armature => {
            e.floats(key, "axes_position", &[0.0])?;
        }
        Kind::Action => {}
        Kind::Image => {
            e.int(key, "source", 4)?;
            e.int(key, "gen_x", 1024)?;
            e.int(key, "gen_y", 1024)?;
            e.int(key, "gen_depth", 32)?;
            e.floats(key, "gen_color", &[0.0, 0.0, 0.0, 1.0])?;
            e.floats(key, "aspx", &[1.0])?;
            e.floats(key, "aspy", &[1.0])?;
            e.string(key, "colorspace_settings.name", "sRGB")?;
            // Blender reads the first tile of every image without checking for one.
            if e.file.dna().find("ImageTile").is_some() {
                let tile = e.add(key.old, "ImageTile", 1)?;
                e.int(tile, "tile_number", 1001)?;
                e.push(key, "tiles", tile)?;
            }
        }
        Kind::World => {
            e.floats(key, "horr", &[0.05])?;
            e.floats(key, "horg", &[0.05])?;
            e.floats(key, "horb", &[0.05])?;
            e.floats(key, "exposure", &[1.0])?;
            e.floats(key, "range", &[1.0])?;
            e.int(key, "mode", 32)?;
            e.int(key, "flag", 16)?;
            e.floats(key, "miststa", &[5.0])?;
            e.floats(key, "mistdist", &[25.0])?;
            e.floats(key, "aodist", &[10.0])?;
            e.floats(key, "aoenergy", &[1.0])?;
            int_if(e, key, "World", "probe_resolution", 10)?;
            floats_if(e, key, "World", "sun_threshold", &[10.0])?;
            floats_if(e, key, "World", "sun_angle", &[0.009_180_433])?;
            floats_if(e, key, "World", "sun_shadow_maximum_resolution", &[0.001])?;
            floats_if(e, key, "World", "sun_shadow_filter_radius", &[1.0])?;
        }
        Kind::Text | Kind::Font => {}
        Kind::Volume => {
            int_if(e, key, "Volume", "frame_start", 1)?;
            int_if(e, key, "Volume", "frame_duration", 1)?;
            floats_if(e, key, "Volume", "velocity_scale", &[1.0])?;
        }
        Kind::CacheFile => {
            floats_if(e, key, "CacheFile", "scale", &[1.0])?;
            int_if(e, key, "CacheFile", "velocity_unit", 1)?;
            if e.file
                .dna()
                .find("CacheFile")
                .and_then(|s| e.file.dna().field(s, "velocity_name"))
                .is_some()
            {
                e.string(key, "velocity_name", ".velocities")?;
            }
        }
        Kind::Library => {
            e.string(key, "name", name)?;
        }
        Kind::Scene => {
            e.int(key, "r.cfra", 1)?;
            e.int(key, "r.sfra", 1)?;
            e.int(key, "r.efra", 250)?;
            e.int(key, "r.psfra", 1)?;
            e.int(key, "r.pefra", 250)?;
            e.int(key, "r.xsch", 1920)?;
            e.int(key, "r.ysch", 1080)?;
            e.int(key, "r.size", 100)?;
            e.int(key, "r.frs_sec", 24)?;
            e.floats(key, "r.frs_sec_base", &[1.0])?;
            e.floats(key, "r.xasp", &[1.0])?;
            e.floats(key, "r.yasp", &[1.0])?;
            e.string(key, "r.engine", "BLENDER_EEVEE")?;
            e.int(key, "r.frame_step", 1)?;
            e.int(key, "r.framapto", 100)?;
            e.int(key, "r.images", 100)?;
            e.int(key, "r.scemode", 4_194_385)?;
            e.int(key, "r.mode", 268_435_456)?;
            e.floats(key, "r.gauss", &[1.5])?;
            e.floats(key, "r.dither_intensity", &[1.0])?;
            e.floats(key, "r.blurfac", &[0.5])?;
            e.floats(key, "r.border.xmin", &[0.0])?;
            e.floats(key, "r.border.ymin", &[0.0])?;
            e.floats(key, "r.border.xmax", &[1.0])?;
            e.floats(key, "r.border.ymax", &[1.0])?;
            e.int(key, "r.im_format.imtype", 17)?;
            e.int(key, "r.im_format.planes", 32)?;
            e.int(key, "r.im_format.depth", 2)?;
            e.int(key, "r.im_format.quality", 90)?;
            e.int(key, "r.im_format.compress", 15)?;
            if has_field(e, "Scene", "r.mblur_shutter_curve.flag")
                && let Some(pt_sdna) = e.file.dna().find("CurveMapPoint")
                && let Some(pt_st) = e.file.dna().structure(pt_sdna)
            {
                let pt_size = pt_st.size;
                e.int(key, "r.mblur_shutter_curve.flag", 17)?;
                e.floats(key, "r.mblur_shutter_curve.curr.xmax", &[1.0])?;
                e.floats(key, "r.mblur_shutter_curve.curr.ymax", &[1.0])?;
                e.floats(key, "r.mblur_shutter_curve.clipr.xmax", &[1.0])?;
                e.floats(key, "r.mblur_shutter_curve.clipr.ymax", &[1.0])?;
                e.floats(key, "r.mblur_shutter_curve.white", &[1.0, 1.0, 1.0])?;
                e.floats(key, "r.mblur_shutter_curve.bwmul", &[1.0, 1.0, 1.0])?;
                let pts = e.add(key.owner, "CurveMapPoint", 3)?;
                let raw = e.bytes_mut(pts)?;
                for (i, x) in [0.0_f32, 0.5, 1.0].into_iter().enumerate() {
                    let off = i * pt_size;
                    if off + 8 <= raw.len() {
                        raw[off..off + 4].copy_from_slice(&x.to_le_bytes());
                        raw[off + 4..off + 8].copy_from_slice(&1.0_f32.to_le_bytes());
                    }
                }
                e.int(key, "r.mblur_shutter_curve.cm.totpoint", 3)?;
                e.ptr(key, "r.mblur_shutter_curve.cm.curve", pts.old)?;
            }
            int_if(e, key, "Scene", "simulation_frame_start", 1)?;
            int_if(e, key, "Scene", "simulation_frame_end", 250)?;
            e.int(key, "lay", 1)?;
            e.int(key, "unit.system", 1)?;
            e.floats(key, "unit.scale_length", &[1.0])?;
            int_if(e, key, "Scene", "eevee.taa_samples", 16)?;
            int_if(e, key, "Scene", "eevee.taa_render_samples", 64)?;
            // The view Blender gives a new scene.
            e.string(key, "display_settings.display_device", "sRGB")?;
            e.string(key, "view_settings.view_transform", "AgX")?;
            e.string(key, "view_settings.look", "None")?;
            e.floats(key, "view_settings.exposure", &[0.0])?;
            e.floats(key, "view_settings.gamma", &[1.0])?;
            floats_if(e, key, "Scene", "view_settings.temperature", &[6500.0])?;
            floats_if(e, key, "Scene", "view_settings.tint", &[10.0])?;
            if e.file.dna().find("BakeData").is_some() {
                e.int(key, "r.bake.margin", 16)?;
                e.int(key, "r.bake.width", 512)?;
                e.int(key, "r.bake.height", 512)?;
                e.int(key, "r.bake.flag", 1)?;
                e.int(key, "r.bake.pass_filter", 478)?;
                e.int(key, "r.bake.normal_space", 3)?;
                e.int(key, "r.bake.displacement_space", 2)?;
                if let Ok(bytes) = e.field(key, "r.bake.normal_swizzle")
                    && bytes.len() >= 3
                {
                    bytes[..3].copy_from_slice(&[0, 1, 2]);
                }
                e.string(key, "r.bake.filepath", "//")?;
            }
            init_scene(e, key)?;
        }
        _ => {}
    }
    Ok(())
}

fn creatable(kind: Kind) -> bool {
    matches!(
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
    )
}

fn object_type_for_value(value: ba_blend::Value<'_>) -> Option<i64> {
    match value.ty() {
        "Curve" => match value.int("type") {
            3 => Some(3),
            4 => Some(4),
            _ => Some(2),
        },
        ty => object_type_for_ty(ty),
    }
}

fn init_object_material_slots(e: &mut Edit<'_>, object: Key, data_old: u64) -> Result<()> {
    let Ok(data_val) = e.value(Key::id(data_old)) else {
        return Ok(());
    };
    if data_val.field("totcol").is_none() {
        return Ok(());
    }
    let count = usize::try_from(data_val.int("totcol").max(0)).unwrap_or(0);
    if count == 0 {
        return Ok(());
    }
    let ptr_size = e.file.header().pointer_size;
    let mat = e.raw(object.old(), &vec![0u8; count * ptr_size])?;
    let bits = e.raw(object.old(), &vec![0u8; count])?;
    e.ptr(object, "mat", mat.old)?;
    e.ptr(object, "matbits", bits.old)?;
    e.int(object, "totcol", count as i64)?;
    e.int(object, "actcol", 1)?;
    Ok(())
}

fn object_type_for_ty(ty: &str) -> Option<i64> {
    match ty {
        "Mesh" => Some(1),
        "Curve" => Some(2),
        "Surface" => Some(3),
        "Font" => Some(4),
        "MetaBall" | "Metaball" => Some(5),
        "Lamp" => Some(10),
        "Camera" => Some(11),
        "Speaker" => Some(12),
        "LightProbe" => Some(13),
        "Lattice" => Some(22),
        "bArmature" => Some(25),
        "Curves" => Some(27),
        "PointCloud" => Some(28),
        "Volume" => Some(29),
        _ => None,
    }
}

impl NativeEngine {
    pub fn create(&mut self, kind: Kind, name: &str) -> Result<Handle> {
        if !creatable(kind) {
            return Err(ShimError::unsupported(format!(
                "cannot create {}",
                kind.sdna()
            )));
        }
        let key = self.edit(move |e: &mut Edit<'_>| -> Result<Key> {
            let unique = super::unique_name(e.file, kind, name)?;
            let key = e.add_id(kind, &unique)?;
            set_defaults(e, kind, key, &unique)?;
            Ok(key)
        })?;
        let handle = self.handle(key)?;
        if kind == Kind::World && self.document().dna().find("bNodeTree").is_some() {
            self.enable_world_nodes(handle)?;
        }
        Ok(handle)
    }

    pub fn create_unlinked_object(&mut self, name: &str, data: Option<Handle>) -> Result<Handle> {
        let scene = self.active_scene()?;
        self.writable(scene)?;
        let (object_type, data_old) = if let Some(data) = data {
            let value = self.value(data)?;
            let ty = value.ty();
            let object_type = object_type_for_value(value)
                .ok_or_else(|| fail(format!("cannot use {ty} as object data")))?;
            (object_type, data.old())
        } else {
            (0, 0)
        };
        let key = self.edit(move |e: &mut Edit<'_>| -> Result<Key> {
            let unique = super::unique_name(e.file, Kind::Object, name)?;
            let object = e.add_id(Kind::Object, &unique)?;
            e.note_object_created(object.old());
            set_object_defaults(e, object)?;
            e.int(object, "type", object_type)?;
            if data_old != 0 {
                e.ptr(object, "data", data_old)?;
                let data_key = Key::id(data_old);
                if let Ok(data_val) = e.value(data_key)
                    && data_val.field("id.us").is_some()
                {
                    let next_us = data_val.int("id.us").saturating_add(1);
                    e.int(data_key, "id.us", next_us)?;
                }
                init_object_material_slots(e, object, data_old)?;
            }
            Ok(object)
        })?;
        self.handle(key)
    }

    pub fn create_object(&mut self, name: &str, data: Option<Handle>) -> Result<Handle> {
        let scene = self.active_scene()?;
        let master = self
            .ptr(scene, "master_collection")?
            .ok_or_else(|| ShimError::missing("active scene has no master collection"))?;
        self.writable(scene)?;
        self.writable(master)?;
        let (object_type, data_old) = if let Some(data) = data {
            let value = self.value(data)?;
            let ty = value.ty();
            let object_type = object_type_for_value(value)
                .ok_or_else(|| fail(format!("cannot use {ty} as object data")))?;
            (object_type, data.old())
        } else {
            (0, 0)
        };
        let master_key = master.key;
        let scene_key = scene.key;
        let deferred = self.in_transaction && self.transaction_base.is_some();
        let key = self.edit(move |e: &mut Edit<'_>| -> Result<Key> {
            let unique = super::unique_name(e.file, Kind::Object, name)?;
            let object = e.add_id(Kind::Object, &unique)?;
            e.note_object_created(object.old());
            set_object_defaults(e, object)?;
            e.int(object, "type", object_type)?;
            if data_old != 0 {
                e.ptr(object, "data", data_old)?;
                let data_key = Key::id(data_old);
                if let Ok(data_val) = e.value(data_key)
                    && data_val.field("id.us").is_some()
                {
                    let next_us = data_val.int("id.us").saturating_add(1);
                    e.int(data_key, "id.us", next_us)?;
                }
                init_object_material_slots(e, object, data_old)?;
            }
            if !deferred {
                let view_layers = scene_view_layers(e, scene_key)?;
                let link = e.add(master_key.owner, "CollectionObject", 1)?;
                e.ptr(link, "ob", object.old())?;
                int_if(e, link, "CollectionObject", "sort_index", -1)?;
                int_if(e, link, "CollectionObject", "parented_sort_index", -1)?;
                e.push(master_key, "gobject", link)?;
                e.note_collection_link_added(master_key, link.old(), object.old());
                add_bases_to_views(
                    e,
                    scene_key.owner,
                    &view_layers,
                    &HashSet::from([object.old()]),
                )?;
            }
            Ok(object)
        })?;
        if deferred {
            self.transaction_pending_link = Some(super::PendingLink {
                collection: master_key,
                scene: scene_key,
                object: key.old(),
            });
        } else if self.in_transaction {
            self.transaction_created = Some(key.old());
        }
        self.handle(key)
    }

    pub(super) fn materialize_pending_link(&mut self) -> Result<()> {
        let Some(pending) = self.transaction_pending_link.take() else {
            return Ok(());
        };
        let super::PendingLink {
            collection,
            scene,
            object,
        } = pending;
        let result = self.edit(move |e: &mut Edit<'_>| -> Result<()> {
            let view_layers = scene_view_layers(e, scene)?;
            let link = e.add(collection.owner, "CollectionObject", 1)?;
            e.ptr(link, "ob", object)?;
            int_if(e, link, "CollectionObject", "sort_index", -1)?;
            int_if(e, link, "CollectionObject", "parented_sort_index", -1)?;
            e.push(collection, "gobject", link)?;
            e.note_collection_link_added(collection, link.old(), object);
            add_bases_to_views(
                e,
                scene.owner,
                &view_layers,
                &HashSet::from([object]),
            )?;
            Ok(())
        });
        if result.is_err() {
            self.transaction_pending_link = Some(pending);
        }
        result
    }

    fn try_unlink_created_in_transaction(
        &mut self,
        collection_key: Key,
        object_old: u64,
    ) -> Result<bool> {
        if !self.in_transaction
            || self.transaction_edits != 1
            || self.transaction_created != Some(object_old)
        {
            return Ok(false);
        }
        let Some(base_doc) = self.transaction_base.clone() else {
            return Ok(false);
        };
        if base_doc.next_addr != object_old {
            return Ok(false);
        }
        let block = match self.document().id_block_meta(object_old) {
            Some(block) if block.code == *b"OB\0\0" && block.old == object_old => block,
            _ => return Ok(false),
        };
        let data = {
            let file = self.document();
            let Ok(value) = collection_key.value(file) else {
                return Ok(false);
            };
            super::collection_data(Some(&self.doc.cache), collection_key, value)
        };
        let links = data.object_links(object_old);
        if links.len() != 1 {
            return Ok(false);
        }
        let link_old = links[0];
        let scenes: Vec<(Key, Option<Key>, Vec<Key>)> = self
            .document()
            .ids("SC")
            .map(|value| {
                let scene = Key::id(value.old());
                let master_old = value.ptr("master_collection");
                let master = (master_old != 0).then(|| Key::data(scene.owner, master_old));
                let layers = value
                    .list("view_layers")
                    .map(|layer| Key::data(scene.owner, layer.old()))
                    .collect();
                (scene, master, layers)
            })
            .collect();
        if !scenes.iter().any(|(_, master, _)| *master == Some(collection_key)) {
            return Ok(false);
        }
        let mut ops = vec![CacheOp::CollectionLinkRemoved {
            collection: collection_key,
            link: link_old,
            object: object_old,
        }];
        for (_, _, layers) in &scenes {
            for &view_layer in layers {
                let view = {
                    let file = self.document();
                    let Ok(value) = view_layer.value(file) else {
                        continue;
                    };
                    super::view_data(Some(&self.doc.cache), view_layer, value)
                };
                for &base_old in view.bases_for(object_old) {
                    ops.push(CacheOp::ViewBaseRemoved {
                        view_layer,
                        base: base_old,
                        object: object_old,
                    });
                }
            }
        }
        let generation = self.doc.lifetimes.get(&Key::id(object_old)).copied();
        let Some(payload) = self.document().id_payload(object_old).map(<[u8]>::to_vec) else {
            return Ok(false);
        };
        let mut editor = Edit::with_cache(
            base_doc.file.blend(),
            std::sync::Arc::clone(&base_doc.cache),
            base_doc.next_addr,
        );
        let key = editor.add_raw_id(block.code, block.sdna, block.count, block.len, &payload)?;
        if key.old() != object_old {
            return Ok(false);
        }
        let finished = editor.finish_meta()?;
        let old_file = self.document();
        base_doc
            .cache
            .apply_edit(&ops, &[], &[], old_file, old_file);
        let mut doc = super::Document::parse_edit(finished, &base_doc, false, false)?;
        if let Some(generation) = generation {
            std::sync::Arc::make_mut(&mut doc.lifetimes).insert(Key::id(object_old), generation);
        }
        self.doc = doc;
        self.transaction_edits = self.transaction_edits.saturating_add(1);
        self.transaction_created = None;
        Ok(true)
    }

    pub fn link_object(&mut self, collection: Handle, object: Handle) -> Result<()> {
        let collection = collection_target(self, collection)?;
        self.writable(collection)?;
        let object_old = object_target(self, object)?;
        let collection_key = collection.key;
        self.edit(move |e: &mut Edit<'_>| -> Result<()> {
            if !collection_object_links(e, collection_key, object_old)?.is_empty() {
                return Err(fail("object is already linked to the collection"));
            }
            let link = e.add(collection_key.owner, "CollectionObject", 1)?;
            e.ptr(link, "ob", object_old)?;
            int_if(e, link, "CollectionObject", "sort_index", -1)?;
            int_if(e, link, "CollectionObject", "parented_sort_index", -1)?;
            e.push(collection_key, "gobject", link)?;
            e.note_collection_link_added(collection_key, link.old(), object_old);

            let empty_removed: HashSet<u64> = HashSet::new();
            let objects = HashSet::from([object_old]);
            for scene in scene_infos(e)? {
                let Some(master) = scene.master else {
                    continue;
                };
                let collections = scene_collections(e, master, &empty_removed)?;
                if collections.contains(&collection_key.old) {
                    add_bases_to_views(e, scene.scene.owner, &scene.view_layers, &objects)?;
                }
            }
            Ok(())
        })
    }

    pub fn unlink_object(&mut self, collection: Handle, object: Handle) -> Result<()> {
        let collection = collection_target(self, collection)?;
        self.writable(collection)?;
        let object_old = object_target(self, object)?;
        let collection_key = collection.key;
        if let Some(pending) = self.transaction_pending_link
            && pending.object == object_old
            && pending.collection == collection_key
        {
            self.transaction_pending_link = None;
            return Ok(());
        }
        if self.try_unlink_created_in_transaction(collection_key, object_old)? {
            return Ok(());
        }
        self.edit(move |e: &mut Edit<'_>| -> Result<()> {
            let links = collection_object_links(e, collection_key, object_old)?;
            if links.is_empty() {
                return Err(fail("object is not linked to the collection"));
            }
            let skip_links: HashSet<Key> = links.iter().copied().collect();
            for link in &links {
                e.unlink(collection_key, "gobject", *link)?;
                e.delete(*link)?;
                e.note_collection_link_removed(collection_key, link.old(), object_old);
            }
            let empty_removed: HashSet<u64> = HashSet::new();
            let objects = HashSet::from([object_old]);
            for scene in scene_infos(e)? {
                let Some(master) = scene.master else {
                    continue;
                };
                let still_reachable = match e.object_collections(object_old) {
                    Some(collections) => {
                        if collections
                            .iter()
                            .all(|collection| *collection == collection_key.old)
                        {
                            false
                        } else {
                            let reachable = scene_collections(e, master, &empty_removed)?;
                            collections.iter().any(|collection| {
                                *collection != collection_key.old
                                    && reachable.contains(collection)
                            })
                        }
                    }
                    None => {
                        let (_, reachable) =
                            scene_reachable(e, master, &skip_links, &empty_removed)?;
                        reachable.contains(&object_old)
                    }
                };
                if !still_reachable {
                    let _ = remove_bases_from_scene(e, &scene, &objects)?;
                }
            }
            Ok(())
        })
    }

    pub fn link_child(&mut self, parent: Handle, child: Handle) -> Result<()> {
        let parent = collection_target(self, parent)?;
        let child = collection_target(self, child)?;
        self.writable(parent)?;
        if child.key.owner != child.key.old {
            return Err(ShimError::unsupported(
                "cannot link an embedded collection as a child",
            ));
        }
        if parent.old() == child.old() {
            return Err(fail("a collection cannot be its own child"));
        }
        let parent_key = parent.key;
        let child_key = child.key;
        self.edit(move |e: &mut Edit<'_>| -> Result<()> {
            if !collection_child_links(e, parent_key, child.old())?.is_empty() {
                return Err(fail("collection is already a child of parent"));
            }
            if collection_reaches(e, child_key, parent.old())? {
                return Err(fail("collection link would create a cycle"));
            }
            let link = e.add(parent_key.owner, "CollectionChild", 1)?;
            e.ptr(link, "collection", child.old())?;
            e.push(parent_key, "children", link)?;
            e.note_collection_child_added(parent_key, link.old(), child.old());

            let child_info = collect_coll_info(e, child_key, &mut Vec::new())?;
            let mut child_objects = HashSet::new();
            coll_info_objects(&child_info, &mut child_objects);

            let empty_removed: HashSet<u64> = HashSet::new();
            for scene in scene_infos(e)? {
                let Some(master) = scene.master else {
                    continue;
                };
                let collections = scene_collections(e, master, &empty_removed)?;
                if !collections.contains(&parent_key.old) {
                    continue;
                }
                for &view_layer in &scene.view_layers {
                    let mut seen = HashSet::new();
                    let roots = lc_tree_from_list(e, view_layer, "layer_collections", &mut seen)?;
                    let mut parents = Vec::new();
                    find_lc_keys(&roots, parent_key.old, &mut parents);
                    for parent_lc in parents {
                        create_lc_tree(e, scene.scene.owner, parent_lc, &child_info)?;
                    }
                }
                add_bases_to_views(e, scene.scene.owner, &scene.view_layers, &child_objects)?;
            }
            Ok(())
        })
    }

    pub fn unlink_child(&mut self, parent: Handle, child: Handle) -> Result<()> {
        let parent = collection_target(self, parent)?;
        let child = collection_target(self, child)?;
        self.writable(parent)?;
        if child.key.owner != child.key.old {
            return Err(ShimError::unsupported(
                "cannot unlink an embedded collection as a child",
            ));
        }
        let parent_key = parent.key;
        let child_key = child.key;
        self.edit(move |e: &mut Edit<'_>| -> Result<()> {
            let links = collection_child_links(e, parent_key, child.old())?;
            if links.is_empty() {
                return Err(fail("collection is not a child of parent"));
            }
            let skip_links: HashSet<Key> = links.iter().copied().collect();
            let child_info = collect_coll_info(e, child_key, &mut Vec::new())?;
            let mut child_objects = HashSet::new();
            coll_info_objects(&child_info, &mut child_objects);

            let scenes = scene_infos(e)?;
            let mut lc_removals = Vec::new();
            for scene in &scenes {
                for &view_layer in &scene.view_layers {
                    let mut seen = HashSet::new();
                    let roots = lc_tree_from_list(e, view_layer, "layer_collections", &mut seen)?;
                    collect_child_lc_removals(
                        &roots,
                        parent_key.old,
                        child.old(),
                        &mut lc_removals,
                    );
                }
            }

            let empty_removed: HashSet<u64> = HashSet::new();
            for scene in &scenes {
                let Some(master) = scene.master else {
                    continue;
                };
                let (_, reachable) = scene_reachable(e, master, &skip_links, &empty_removed)?;
                let drop: HashSet<u64> = child_objects
                    .iter()
                    .copied()
                    .filter(|object| !reachable.contains(object))
                    .collect();
                if !drop.is_empty() {
                    let _ = remove_bases_from_scene(e, scene, &drop)?;
                }
            }

            let mut removed_lcs = HashSet::new();
            remove_lc_removals(e, &lc_removals, &mut removed_lcs)?;
            clear_removed_active_collections(e, &scenes, &removed_lcs)?;
            for link in links {
                e.unlink(parent_key, "children", link)?;
                e.delete(link)?;
                e.note_collection_child_removed(parent_key, link.old(), child.old());
            }
            Ok(())
        })
    }

    pub fn remove(&mut self, handle: Handle) -> Result<()> {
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
        let old = handle.old();
        let key = handle.key;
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
                return Err(fail("cannot remove the last scene"));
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
        self.edit(move |e: &mut Edit<'_>| -> Result<()> {
            let mut skip_entries: HashSet<(u64, u64)> = HashSet::new();
            if replacement_scene != 0
                && let Some(g_old) = e.file.ids("GLOB").next().map(|g| g.old())
            {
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
                skip_entries.insert((g_old, g_old));
            }
            match kind {
                Kind::Mesh => {
                    if let Ok(mesh_val) = e.value(key) {
                        let key_ptr = mesh_val.ptr("key");
                        if key_ptr != 0 {
                            skip_entries.insert((key_ptr, key_ptr));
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
                    let collections = all_collection_keys(e)?;
                    let mut links = Vec::new();
                    for collection in collections {
                        for link in collection_object_links(e, collection, old)? {
                            links.push((collection, link));
                        }
                    }
                    for (collection, link) in links {
                        e.unlink(collection, "gobject", link)?;
                        e.delete(link)?;
                        e.note_collection_link_removed(collection, link.old(), old);
                        skip_entries.insert((link.owner, link.old));
                    }
                    let objects = HashSet::from([old]);
                    for scene in scene_infos(e)? {
                        for base in remove_bases_from_scene(e, &scene, &objects)? {
                            skip_entries.insert((base.owner, base.old));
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
                        skip_entries.insert((link.owner, link.old));
                    }
                    let mut removed_lcs = HashSet::new();
                    remove_lc_removals(e, &lc_removals, &mut removed_lcs)?;
                    clear_removed_active_collections(e, &scenes, &removed_lcs)?;
                    for lc in &removed_lcs {
                        skip_entries.insert((lc.owner, lc.old));
                    }
                }
                _ => {}
            }

            if matches!(kind, Kind::Material)
                && let Some(slot) = material_slot_reference(e.file, old)
            {
                return Err(fail(format!(
                    "cannot remove material: still used by {slot}"
                )));
            }
            if let Some(reference) = find_pointer_reference(e.file, old, key.owner, &skip_entries)?
            {
                return Err(fail(format!(
                    "cannot remove {}: still referenced by {reference}",
                    kind.sdna()
                )));
            }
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
            Ok(())
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn base_count(engine: &NativeEngine, master: Handle) -> usize {
        engine.value(master).unwrap().list("gobject").count()
    }

    fn master_handle(engine: &NativeEngine) -> Handle {
        let scene = engine.active_scene().unwrap();
        engine.ptr(scene, "master_collection").unwrap().unwrap()
    }

    #[test]
    fn creates_ids_with_type_defaults_and_unique_names() {
        let mut engine = NativeEngine::new().unwrap();

        let mesh = engine.create(Kind::Mesh, "Cube").unwrap();
        let mesh_value = engine.value(mesh).unwrap();
        assert_eq!(mesh_value.ty(), "Mesh");
        assert_eq!(mesh_value.id_name(), "Cube");
        assert_eq!(mesh_value.floats::<3>("size"), [1.0, 1.0, 1.0]);
        assert_eq!(mesh_value.int("act_face"), -1);

        let second = engine.create(Kind::Mesh, "Cube").unwrap();
        assert_ne!(
            engine.value(mesh).unwrap().id_name(),
            engine.value(second).unwrap().id_name()
        );
        assert!(engine.value(second).unwrap().id_name().starts_with("Cube"));

        let material = engine.create(Kind::Material, "Paint").unwrap();
        let value = engine.value(material).unwrap();
        assert_eq!(value.ty(), "Material");
        assert!((value.float("roughness") - 0.4).abs() < 1e-6);
        assert!((value.float("r") - 0.8).abs() < 1e-6);
        assert!((value.float("g") - 0.8).abs() < 1e-6);
        assert!((value.float("b") - 0.8).abs() < 1e-6);

        let camera = engine.create(Kind::Camera, "Lens").unwrap();
        let value = engine.value(camera).unwrap();
        assert_eq!(value.ty(), "Camera");
        assert!((value.float("lens") - 50.0).abs() < 1e-6);
        assert!((value.float("sensor_x") - 36.0).abs() < 1e-6);

        let light = engine.create(Kind::Light, "Key").unwrap();
        let value = engine.value(light).unwrap();
        assert_eq!(value.ty(), "Lamp");
        assert!((value.float("energy_new") - 10.0).abs() < 1e-6);
        assert!((value.float("r") - 1.0).abs() < 1e-6);

        let world = engine.create(Kind::World, "Backdrop").unwrap();
        assert_eq!(engine.value(world).unwrap().ty(), "World");

        let tree = engine.create(Kind::ShaderNodeTree, "Nodes").unwrap();
        assert_eq!(engine.value(tree).unwrap().ty(), "bNodeTree");

        let collection = engine.create(Kind::Collection, "Props").unwrap();
        assert_eq!(engine.value(collection).unwrap().ty(), "Collection");

        let image = engine.create(Kind::Image, "Texture").unwrap();
        let value = engine.value(image).unwrap();
        assert_eq!(value.ty(), "Image");
        assert_eq!(value.int("gen_x"), 1024);

        let text = engine.create(Kind::Text, "Notes").unwrap();
        assert_eq!(engine.value(text).unwrap().ty(), "Text");

        assert!(engine.create(Kind::Node, "Nope").is_err());
        assert!(engine.create(Kind::FCurve, "Curve").is_err());
    }

    #[test]
    fn create_object_assigns_data_type_and_links_to_scene() {
        let mut engine = NativeEngine::new().unwrap();
        let master = master_handle(&engine);
        let before = base_count(&engine, master);
        let mesh = engine.create(Kind::Mesh, "Body").unwrap();
        let object = engine.create_object("Body Object", Some(mesh)).unwrap();

        let value = engine.value(object).unwrap();
        assert_eq!(value.ty(), "Object");
        assert_eq!(value.id_name(), "Body Object");
        assert_eq!(value.int("type"), 1);
        assert_eq!(value.ptr("data"), mesh.old());
        assert_eq!(value.floats::<3>("size"), [1.0, 1.0, 1.0]);

        let collection = engine.value(master).unwrap();
        let links: Vec<_> = collection
            .list("gobject")
            .filter(|link| link.ptr("ob") == object.old())
            .collect();
        assert_eq!(links.len(), 1);
        assert_eq!(base_count(&engine, master), before + 1);

        let scene = engine.value(engine.active_scene().unwrap()).unwrap();
        let layer = scene.list("view_layers").next().unwrap();
        assert!(
            layer
                .list("object_bases")
                .any(|base| base.ptr("object") == object.old())
        );

        assert!(engine.remove(mesh).is_err());
        engine.unlink_object(master, object).unwrap();
        assert!(
            !engine
                .value(master)
                .unwrap()
                .list("gobject")
                .any(|link| link.ptr("ob") == object.old())
        );
        assert!(engine.remove(object).is_ok());
        assert!(engine.remove(mesh).is_ok());
        assert!(engine.find(Kind::Mesh, "Body").is_err());
    }

    #[test]
    fn create_object_without_data_is_empty_and_remove_unlinks_membership() {
        let mut engine = NativeEngine::new().unwrap();
        let master = master_handle(&engine);
        let object = engine.create_object("Empty", None).unwrap();
        let value = engine.value(object).unwrap();
        assert_eq!(value.int("type"), 0);
        assert_eq!(value.ptr("data"), 0);

        let scene = engine.active_scene().unwrap();
        let layer = engine
            .value(scene)
            .unwrap()
            .list("view_layers")
            .next()
            .unwrap();
        assert!(
            layer
                .list("object_bases")
                .any(|base| base.ptr("object") == object.old())
        );

        engine.remove(object).unwrap();
        let layer = engine
            .value(scene)
            .unwrap()
            .list("view_layers")
            .next()
            .unwrap();
        assert!(
            !layer
                .list("object_bases")
                .any(|base| base.ptr("object") == object.old())
        );
        assert!(
            !engine
                .value(master)
                .unwrap()
                .list("gobject")
                .any(|link| link.ptr("ob") == object.old())
        );
    }

    #[test]
    fn collection_tree_links_children_and_rejects_cycles() {
        let mut engine = NativeEngine::new().unwrap();
        let master = master_handle(&engine);
        let parent = engine.create(Kind::Collection, "Parent").unwrap();
        let child = engine.create(Kind::Collection, "Child").unwrap();
        let leaf = engine.create(Kind::Collection, "Leaf").unwrap();

        engine.link_child(master, parent).unwrap();
        engine.link_child(parent, child).unwrap();
        engine.link_child(child, leaf).unwrap();

        assert!(
            engine
                .value(master)
                .unwrap()
                .list("children")
                .any(|link| link.ptr("collection") == parent.old())
        );
        assert!(
            engine
                .value(parent)
                .unwrap()
                .list("children")
                .any(|link| link.ptr("collection") == child.old())
        );
        let scene = engine.value(engine.active_scene().unwrap()).unwrap();
        let view_layer = scene.list("view_layers").next().unwrap();
        let root = view_layer.list("layer_collections").next().unwrap();
        let parent_lc = root
            .list("layer_collections")
            .find(|lc| lc.ptr("collection") == parent.old())
            .unwrap();
        let child_lc = parent_lc
            .list("layer_collections")
            .find(|lc| lc.ptr("collection") == child.old())
            .unwrap();
        assert!(
            child_lc
                .list("layer_collections")
                .any(|lc| lc.ptr("collection") == leaf.old())
        );

        assert!(engine.link_child(master, parent).is_err());
        assert!(engine.link_child(child, parent).is_err());
        assert!(engine.link_child(leaf, master).is_err());
        assert!(engine.link_child(parent, parent).is_err());

        engine.unlink_child(parent, child).unwrap();
        assert!(
            !engine
                .value(parent)
                .unwrap()
                .list("children")
                .any(|link| link.ptr("collection") == child.old())
        );
        assert!(engine.unlink_child(parent, child).is_err());

        engine.link_child(parent, child).unwrap();
        engine.remove(parent).unwrap();
        assert!(
            !engine
                .value(master)
                .unwrap()
                .list("children")
                .any(|link| link.ptr("collection") == parent.old())
        );
        assert!(engine.value(child).is_ok());
    }

    #[test]
    fn linked_objects_gain_bases_and_lose_them_when_collection_unlinks() {
        let mut engine = NativeEngine::new().unwrap();
        let master = master_handle(&engine);
        let collection = engine.create(Kind::Collection, "Props").unwrap();
        engine.link_child(master, collection).unwrap();
        let object = engine.create(Kind::Object, "Prop").unwrap();

        engine.link_object(collection, object).unwrap();
        let scene = engine.active_scene().unwrap();
        let layer = engine
            .value(scene)
            .unwrap()
            .list("view_layers")
            .next()
            .unwrap();
        assert!(
            layer
                .list("object_bases")
                .any(|base| base.ptr("object") == object.old())
        );

        engine.unlink_child(master, collection).unwrap();
        let layer = engine
            .value(scene)
            .unwrap()
            .list("view_layers")
            .next()
            .unwrap();
        assert!(
            !layer
                .list("object_bases")
                .any(|base| base.ptr("object") == object.old())
        );
        assert!(
            engine
                .value(collection)
                .unwrap()
                .list("gobject")
                .any(|link| link.ptr("ob") == object.old())
        );

        engine.remove(collection).unwrap();
        engine.remove(object).unwrap();
    }

    #[test]
    fn image_creation_uses_generated_source_enum() {
        let mut engine = NativeEngine::new().unwrap();
        let image = engine.create(Kind::Image, "Texture").unwrap();
        let value = engine.value(image).unwrap();
        assert_eq!(value.ty(), "Image");
        assert_eq!(value.int("source"), 4);
        let tiles: Vec<_> = value.list("tiles").map(|t| t.int("tile_number")).collect();
        assert_eq!(tiles, [1001]);
    }

    #[test]
    fn scene_creation_has_runtime_defaults_and_master_collection() {
        let mut engine = NativeEngine::new().unwrap();
        let scene = engine.create(Kind::Scene, "Second").unwrap();
        let value = engine.value(scene).unwrap();
        assert_eq!(value.ty(), "Scene");
        assert_eq!(value.field("r.sfra").unwrap().int(""), 1);
        assert_eq!(value.field("r.efra").unwrap().int(""), 250);
        assert_eq!(value.field("r.cfra").unwrap().int(""), 1);
        assert_eq!(value.int("simulation_frame_start"), 1);
        assert_eq!(value.int("simulation_frame_end"), 250);

        let master = engine.ptr(scene, "master_collection").unwrap().unwrap();
        assert_eq!(engine.value(master).unwrap().ty(), "Collection");
        assert_eq!(engine.value(scene).unwrap().list("view_layers").count(), 1);

        let active = engine.active_scene().unwrap();
        assert!(engine.remove(active).is_err());
        assert!(engine.remove(scene).is_ok());
        assert!(engine.find(Kind::Scene, "Second").is_err());
    }
}
