//! Collection instance expansion and EXT_mesh_gpu_instancing post-processing.
//!
//! Mirrors the add-on's `tree.py` instantiation walk and `exporter.py`
//! `manage_gpu_instancing_nodes`: an instanced collection's members become ordinary nodes
//! under the instance empty, and sibling nodes sharing a mesh are folded into one holder node
//! when gpu instancing is enabled.

use super::{Doc, Object, R, Result, attach, camera, local, mesh, trs, with_mesh};
use serde_json::{Value, json};
use std::collections::{HashMap, HashSet};

/// Expand collection instances, then apply `EXT_mesh_gpu_instancing` to the node tree.
pub(super) fn expand(doc: &mut Doc, scene: R, objects: &[Object]) -> Result<()> {
    for object in objects {
        if object.ob.string("instance_type")? != "COLLECTION" {
            continue;
        }
        let Some(collection) = object.ob.opt("instance_collection")? else {
            continue;
        };
        let mut memo = HashMap::new();
        walk(doc, scene, collection, object.node, &mut memo, 0)?;
    }
    if doc.opt("export_gpu_instances", false) {
        instancing(doc)?;
    }
    Ok(())
}

fn sorted(mut items: Vec<R>) -> Vec<R> {
    items.sort_by(|a, b| {
        super::skin::natural(
            &a.string("name").unwrap_or_default(),
            &b.string("name").unwrap_or_default(),
        )
    });
    items
}

/// One collection of an instance: its objects, then its child collections as empty nodes.
fn walk(
    doc: &mut Doc,
    scene: R,
    collection: R,
    root: usize,
    memo: &mut HashMap<String, usize>,
    depth: usize,
) -> Result<()> {
    if depth > 32 || (doc.opt("use_renderable", false) && collection.boolean("hide_render")?) {
        return Ok(());
    }
    let all: HashSet<String> = collection
        .ptr("all_objects")?
        .items()?
        .iter()
        .map(|ob| ob.string("name"))
        .collect::<Result<_>>()?;
    for ob in sorted(collection.ptr("objects")?.items()?) {
        place(doc, scene, ob, root, memo, &all, depth)?;
    }
    for child in sorted(collection.ptr("children")?.items()?) {
        if doc.opt("use_renderable", false) && child.boolean("hide_render")? {
            continue;
        }
        if !doc.opt("export_hierarchy_full_collections", false) {
            walk(doc, scene, child, root, memo, depth + 1)?;
            continue;
        }
        let node = doc.push("nodes", json!({"name": child.string("name")?}));
        attach(doc, Some(root), node);
        let mut nested = HashMap::new();
        walk(doc, scene, child, node, &mut nested, depth + 1)?;
    }
    Ok(())
}

/// Create the node for an instanced object, after any parent inside the same collection.
fn place(
    doc: &mut Doc,
    scene: R,
    ob: R,
    root: usize,
    memo: &mut HashMap<String, usize>,
    all: &HashSet<String>,
    depth: usize,
) -> Result<usize> {
    let name = ob.string("name")?;
    let kind = ob.string("type")?;
    if (doc.opt("use_renderable", false) && ob.boolean("hide_render")?)
        || (kind == "CAMERA" && !doc.opt("export_cameras", false))
        || (kind == "LIGHT" && !doc.opt("export_lights", false))
    {
        return Ok(root);
    }
    if let Some(&node) = memo.get(&name) {
        return Ok(node);
    }
    let parent = match ob.opt("parent")? {
        Some(parent) if all.contains(&parent.string("name")?) => Some(parent),
        _ => None,
    };
    let parent_node = parent
        .map(|parent| place(doc, scene, parent, root, memo, all, depth))
        .transpose()?;
    let node = doc.push("nodes", json!({"name": name}));
    memo.insert(name, node);

    geometry(doc, scene, ob, node, doc.opt("export_apply", false))?;
    trs(&mut doc.root["nodes"][node], local(ob, parent)?);
    attach(doc, Some(parent_node.unwrap_or(root)), node);

    if ob.string("instance_type")? == "COLLECTION"
        && let Some(collection) = ob.opt("instance_collection")?
    {
        let mut nested = HashMap::new();
        walk(doc, scene, collection, node, &mut nested, depth + 1)?;
    }
    Ok(node)
}

/// Write the mesh or light of an instance object without skinning or shape keys.
fn geometry(doc: &mut Doc, scene: R, ob: R, node: usize, apply: bool) -> Result<()> {
    match ob.string("type")?.as_str() {
        "MESH" | "CURVE" | "SURFACE" | "FONT" | "META" => {
            let mut write = |evaluated: R| -> Result<()> {
                if let Some(index) = mesh::write(doc, ob, evaluated, None, &[])? {
                    doc.root["nodes"][node]["mesh"] = json!(index);
                }
                Ok(())
            };
            if !apply && ob.string("type")? == "MESH" {
                write(ob.ptr("data")?)?
            } else {
                with_mesh(ob, &ob.ptr("modifiers")?.items()?, apply, write)?
            }
        }
        "CAMERA" | "LIGHT" => camera::write(doc, ob, node, scene)?,
        _ => {}
    }
    Ok(())
}

fn node_children(doc: &Doc, node: usize) -> Vec<usize> {
    doc.root["nodes"][node]
        .get("children")
        .and_then(Value::as_array)
        .map(|children| {
            children
                .iter()
                .filter_map(|child| child.as_u64().map(|index| index as usize))
                .collect()
        })
        .unwrap_or_default()
}

fn append_child(doc: &mut Doc, node: usize, child: usize) {
    if doc.root["nodes"][node]["children"].is_null() {
        doc.root["nodes"][node]["children"] = json!([]);
    }
    doc.root["nodes"][node]["children"]
        .as_array_mut()
        .expect("node children is an array")
        .push(json!(child));
}

fn instancing(doc: &mut Doc) -> Result<()> {
    let roots: Vec<usize> = doc.root["scenes"][0]["nodes"]
        .as_array()
        .map(|nodes| {
            nodes
                .iter()
                .filter_map(|node| node.as_u64().map(|index| index as usize))
                .collect()
        })
        .unwrap_or_default();
    let mut removed = HashSet::new();
    for root in roots {
        let also_mesh = doc.root["nodes"][root]
            .get("mesh")
            .is_some_and(|mesh| !mesh.is_null());
        manage(doc, root, also_mesh, &mut removed)?;
    }
    prune(doc, removed)
}

/// Fold the children of `node` that share a mesh into EXT_mesh_gpu_instancing holders.
fn manage(doc: &mut Doc, node: usize, also_mesh: bool, removed: &mut HashSet<usize>) -> Result<()> {
    let children = node_children(doc, node);
    let mut groups: Vec<(usize, Vec<usize>)> = Vec::new();
    for &child in &children {
        if !node_children(doc, child).is_empty() {
            continue;
        }
        let Some(mesh) = doc.root["nodes"][child].get("mesh").and_then(Value::as_u64) else {
            continue;
        };
        match groups.iter_mut().find(|(index, _)| *index == mesh as usize) {
            Some((_, instances)) => instances.push(child),
            None => groups.push((mesh as usize, vec![child])),
        }
    }
    groups.retain(|(_, instances)| instances.len() > 1);

    let mut holders = Vec::new();
    if groups.len() == 1 && !also_mesh {
        holders.push(node);
    } else {
        let name = doc.root["nodes"][node]["name"]
            .as_str()
            .unwrap_or("Node")
            .to_owned();
        for index in 0..groups.len() {
            let holder = doc.push("nodes", json!({"name": format!("{name}.{index}")}));
            append_child(doc, node, holder);
            holders.push(holder);
        }
    }

    let mut instanced = HashSet::new();
    for (index, (mesh_index, instances)) in groups.iter().enumerate() {
        let holder = holders[index];
        let (mut translation, mut rotation, mut scale) = (vec![], vec![], vec![]);
        for &instance in instances {
            let data = &doc.root["nodes"][instance];
            translation.extend(trs_of(data, "translation", &[0.0, 0.0, 0.0]));
            rotation.extend(trs_of(data, "rotation", &[0.0, 0.0, 0.0, 1.0]));
            scale.extend(trs_of(data, "scale", &[1.0, 1.0, 1.0]));
        }
        let translation = doc.floats("VEC3", &translation, false, false)?;
        let rotation = doc.floats("VEC4", &rotation, false, false)?;
        let scale = doc.floats("VEC3", &scale, false, false)?;
        doc.extension("EXT_mesh_gpu_instancing");
        doc.root["nodes"][holder]["extensions"]["EXT_mesh_gpu_instancing"] = json!({
            "attributes": {
                "TRANSLATION": translation,
                "ROTATION": rotation,
                "SCALE": scale
            }
        });
        doc.root["nodes"][holder]["mesh"] = json!(mesh_index);
        instanced.extend(instances.iter().copied());
    }
    removed.extend(instanced.iter().copied());

    let remaining: Vec<usize> = node_children(doc, node)
        .iter()
        .copied()
        .filter(|child| !instanced.contains(child))
        .collect();
    match doc.root["nodes"][node].as_object_mut() {
        Some(object) if remaining.is_empty() => {
            object.remove("children");
        }
        Some(object) => {
            object.insert("children".into(), json!(remaining));
        }
        None => {}
    }
    for child in remaining {
        let also_mesh = doc.root["nodes"][child]
            .get("mesh")
            .is_some_and(|mesh| !mesh.is_null());
        manage(doc, child, also_mesh, removed)?;
    }
    Ok(())
}

fn trs_of(node: &Value, key: &str, default: &[f32]) -> Vec<f32> {
    node.get(key)
        .and_then(Value::as_array)
        .filter(|values| !values.is_empty())
        .map(|values| {
            values
                .iter()
                .filter_map(|value| value.as_f64().map(|value| value as f32))
                .collect()
        })
        .unwrap_or_else(|| default.to_vec())
}

/// Remove the folded nodes and slide every remaining node reference.
fn prune(doc: &mut Doc, removed: HashSet<usize>) -> Result<()> {
    if removed.is_empty() {
        return Ok(());
    }
    let count = doc.root["nodes"]
        .as_array()
        .map(|nodes| nodes.len())
        .unwrap_or(0);
    let mut map = HashMap::new();
    let mut nodes = Vec::new();
    for index in 0..count {
        if removed.contains(&index) {
            continue;
        }
        map.insert(index, nodes.len());
        nodes.push(doc.root["nodes"][index].clone());
    }
    let slide = |value: &Value| -> Option<Value> {
        value
            .as_u64()
            .and_then(|index| map.get(&(index as usize)).copied())
            .map(|index| json!(index))
    };
    for node in &mut nodes {
        if let Some(children) = node.get("children").and_then(Value::as_array) {
            let children: Vec<Value> = children.iter().filter_map(slide).collect();
            node["children"] = json!(children);
        }
    }
    if let Some(scenes) = doc.root["scenes"].as_array_mut() {
        for scene in scenes {
            if let Some(roots) = scene.get("nodes").and_then(Value::as_array) {
                let roots: Vec<Value> = roots.iter().filter_map(slide).collect();
                scene["nodes"] = json!(roots);
            }
        }
    }
    if let Some(skins) = doc.root.get_mut("skins").and_then(Value::as_array_mut) {
        for skin in skins {
            if let Some(joints) = skin.get("joints").and_then(Value::as_array) {
                let joints: Vec<Value> = joints.iter().filter_map(slide).collect();
                skin["joints"] = json!(joints);
            }
            if skin.get("skeleton").is_some() {
                skin["skeleton"] = slide(&skin["skeleton"]).unwrap_or(Value::Null);
            }
        }
    }
    doc.root["nodes"] = json!(nodes);
    Ok(())
}

/// Stock traversal allocates a node when returning from its last child.
/// Reindex once, after animation channels and skins have been built.
pub(super) fn postorder(doc: &mut Doc) -> Result<()> {
    let Some(nodes) = doc.root["nodes"].as_array() else {
        return Ok(());
    };
    let mut order = Vec::new();
    let mut stack: Vec<_> = doc.root["scenes"][0]["nodes"]
        .as_array()
        .into_iter()
        .flatten()
        .rev()
        .map(|id| (id.as_u64().unwrap() as usize, false))
        .collect();
    let mut visited = HashSet::new();
    while let Some((id, done)) = stack.pop() {
        if done {
            order.push(id);
            continue;
        }
        if !visited.insert(id) {
            continue;
        }
        stack.push((id, true));
        // The skin's joint references are serialized before the mesh node.
        if let Some(skin) = nodes[id]["skin"].as_u64() {
            stack.extend(
                doc.root["skins"][skin as usize]["joints"]
                    .as_array()
                    .into_iter()
                    .flatten()
                    .rev()
                    .filter_map(|j| Some((j.as_u64()? as usize, false))),
            );
        }
        stack.extend(
            node_children(doc, id)
                .into_iter()
                .rev()
                .map(|child| (child, false)),
        );
    }
    if order.len() != nodes.len() {
        return Err("unreachable node in exported scene".into());
    }
    let mut new = vec![0; order.len()];
    for (n, &old) in order.iter().enumerate() {
        new[old] = n;
    }
    let replace = |id: &mut Value| {
        if let Some(i) = id.as_u64() {
            *id = json!(new[i as usize]);
        }
    };
    let list = |ids: &mut Value| {
        if let Some(ids) = ids.as_array_mut() {
            ids.iter_mut().for_each(replace)
        }
    };
    let mut nodes = std::mem::take(doc.root["nodes"].as_array_mut().unwrap());
    doc.root["nodes"] = Value::Array(
        order
            .into_iter()
            .map(|i| {
                let mut node = nodes[i].take();
                if let Some(c) = node.get_mut("children") {
                    list(c);
                }
                node
            })
            .collect(),
    );
    list(&mut doc.root["scenes"][0]["nodes"]);
    if let Some(skins) = doc.root.get_mut("skins").and_then(Value::as_array_mut) {
        for skin in skins {
            list(&mut skin["joints"]);
            if let Some(id) = skin.get_mut("skeleton") {
                replace(id);
            }
        }
    }
    if let Some(animations) = doc.root.get_mut("animations").and_then(Value::as_array_mut) {
        for clip in animations {
            for channel in clip["channels"].as_array_mut().unwrap() {
                if let Some(pointer) =
                    channel.pointer_mut("/target/extensions/KHR_animation_pointer/pointer")
                    && let Some(rest) = pointer.as_str().and_then(|p| p.strip_prefix("/nodes/"))
                    && let Some((idx, tail)) = rest.split_once('/')
                    && let Ok(idx) = idx.parse::<usize>()
                    && let Some(id) = new.get(idx)
                {
                    *pointer = json!(format!("/nodes/{id}/{tail}"));
                }
                if let Some(n) = channel["target"].get_mut("node") {
                    replace(n);
                }
            }
        }
    }
    Ok(())
}

/// Objects linked into at least one renderable collection.
pub(super) fn renderable(collection: R, names: &mut HashSet<String>) -> Result<()> {
    if collection.boolean("hide_render")? {
        return Ok(());
    }
    for item in collection.ptr("objects")?.items()? {
        names.insert(item.string("name")?);
    }
    for c in collection.ptr("children")?.items()? {
        renderable(c, names)?;
    }
    Ok(())
}

/// Preserve the full collection hierarchy when explicitly requested.
pub(super) fn collections(doc: &mut Doc, scene: R, objects: &[Object]) -> Result<()> {
    fn visit(doc: &mut Doc, c: R, roots: &mut HashMap<String, usize>) -> Result<Option<usize>> {
        let mut ids = vec![];
        for child in sorted(c.ptr("children")?.items()?) {
            if let Some(id) = visit(doc, child, roots)? {
                ids.push(id);
            }
        }
        for ob in sorted(c.ptr("objects")?.items()?) {
            if let Some(id) = roots.remove(&ob.string("name")?) {
                ids.push(id);
            }
        }
        if ids.is_empty() {
            return Ok(None);
        }
        Ok(Some(doc.push(
            "nodes",
            json!({"name":c.string("name")?,"children":ids}),
        )))
    }
    let mut roots = objects
        .iter()
        .filter(|o| o.parent.is_none())
        .map(|o| (o.name.clone(), o.node))
        .collect();
    if let Some(root) = visit(doc, scene.ptr("collection")?, &mut roots)? {
        doc.root["scenes"][0]["nodes"] = json!([root]);
    }
    Ok(())
}
