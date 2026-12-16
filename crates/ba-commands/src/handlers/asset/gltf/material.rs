//! glTF materials: trace a shader graph from Material Output to Principled BSDF.
//!
//! Mirrors the parts of Blender's glTF exporter that drive a Principled surface:
//! PBR factors and packed textures, normal/occlusion, emission, alpha mode,
//! double sided, and the common KHR material extensions. Node groups and
//! reroutes are followed. Shared socket bindings drive material animation in both directions.

use std::collections::HashSet;

use serde_json::{Map, Value, json};

use super::texture;
use super::{Doc, R, Result};

const MAX_STEPS: usize = 64;
const MAX_DEPTH: usize = 16;

/// Material names are unique only within one library. Include the
/// datablock handle in the per-document cache, not in the emitted name.
pub(super) fn write(doc: &mut Doc, mat: R) -> Result<usize> {
    let name = mat.string("name")?;
    let name = if let Some(tile) = doc.tile {
        format!("{name}.{tile}")
    } else {
        name
    };
    let has_images = mat.opt("node_tree")?.is_some_and(|tree| {
        sockets(tree, "nodes").iter().any(|n| {
            matches!(
                node_kind(*n).as_str(),
                "ShaderNodeTexImage" | "ShaderNodeGroup"
            )
        })
    });
    let id = format!("{name}|{}", mat.0.to_bits());
    let key = if has_images {
        format!("{id}|{:?}|{}", doc.uv_names, doc.active_uv)
    } else {
        id.clone()
    };
    if let Some(&index) = doc.materials.get(&key) {
        return Ok(index);
    }
    doc.material_start = *doc
        .material_offsets
        .entry(id)
        .or_insert_with(|| doc.root["textures"].as_array().map_or(0, Vec::len));
    doc.material_tree = mat.opt("node_tree")?;
    let mut value = gather(doc, mat, &name)?;
    doc.material_tree = None;
    if doc.opt("export_extras", false)
        && let Some(extras) = super::extras::extras(doc, mat)?
    {
        value["extras"] = extras;
    }
    let index = doc.push("materials", value);
    doc.materials.insert(key, index);
    Ok(index)
}

fn gather(doc: &mut Doc, mat: R, name: &str) -> Result<Value> {
    if doc.setting("export_materials", "EXPORT") == "VIEWPORT" {
        let rgba = mat.array("diffuse_color")?;
        let mut material = json!({"name":name,"pbrMetallicRoughness":{"baseColorFactor":rgba,"metallicFactor":mat.num("metallic")?,"roughnessFactor":mat.num("roughness")?}});
        if rgba[3] < 1. {
            material["alphaMode"] = json!("BLEND");
        }
        if !mat.boolean("use_backface_culling")? {
            material["doubleSided"] = json!(true);
        }
        return Ok(material);
    }
    let tree = mat.opt("node_tree")?;
    if let Some(tree) = tree
        && let Some(surface) = unlit_surface(tree)
    {
        return unlit(doc, mat, name, surface);
    }
    let (principled, emission) = match tree {
        Some(tree) => surface_shaders(tree),
        None => (None, None),
    };

    // A group input is supplied by the instance socket, including its
    // default when there is no upstream link on the instance.
    let group = tree
        .and_then(active_output)
        .and_then(|o| input(o, "Surface"))
        .and_then(|socket| socket.links().ok())
        .and_then(|links| links.first()?.ptr("from_node").ok())
        .filter(|g| node_kind(*g) == "ShaderNodeGroup");
    let socket = |key: &str| -> Option<R> {
        let inner = principled.and_then(|p| input(p, key))?;
        if is_linked(inner)
            && inner
                .links()
                .ok()?
                .first()?
                .ptr("from_node")
                .ok()?
                .string("type")
                .ok()?
                == "GROUP_INPUT"
        {
            return group.and_then(|g| input(g, key)).or(Some(inner));
        }
        Some(inner)
    };
    let alpha = alpha_info(socket("Alpha"));
    let mut out = Map::new();
    if !name.is_empty() {
        out.insert("name".into(), json!(name));
    }

    let mut pbr = Map::new();
    let metallic_roughness = match principled {
        Some(p) => {
            base_color(doc, p, tree, &alpha, &mut pbr)?;
            let mr = metal_rough(doc, p, tree, &mut pbr)?;
            for (field, key) in [
                ("metallicFactor", "Metallic"),
                ("roughnessFactor", "Roughness"),
            ] {
                if !pbr.contains_key(field)
                    && let Some(f) = socket(key).and_then(unlinked_num)
                    && f != 1.
                {
                    pbr.insert(field.into(), json!(f));
                }
            }
            mr
        }
        None => {
            if emission.is_some() {
                // An emission-only material has no diffuse component.
                pbr.insert("baseColorFactor".into(), json!([0.0, 0.0, 0.0, 1.0]));
            }
            None
        }
    };
    if !pbr.is_empty() {
        out.insert("pbrMetallicRoughness".into(), Value::Object(pbr));
    }

    if let Some(p) = principled {
        normal_texture(doc, p, name, &mut out)?;
        if let Some(tree) = tree {
            occlusion_texture(doc, tree, metallic_roughness.as_ref(), &mut out)?;
        }
    }

    let mut extensions = Map::new();
    if let Some(strength) = emission_factor(doc, principled, emission, &mut out)? {
        add_extension(
            doc,
            &mut extensions,
            "KHR_materials_emissive_strength",
            json!({ "emissiveStrength": strength }),
        );
    }
    if let Some(group) = group
        && input(group, "Specular").is_some()
    {
        // The converted legacy specular socket registers the extension
        // before Blender removes an all-default payload.
        doc.extension("KHR_materials_specular");
    }
    material_extensions(doc, principled, tree, name, &mut extensions)?;
    if !extensions.is_empty() {
        out.insert("extensions".into(), Value::Object(extensions));
    }

    if alpha.mode != AlphaMode::Opaque {
        out.insert("alphaMode".into(), json!(alpha.mode.as_str()));
        if alpha.mode == AlphaMode::Mask && (alpha.cutoff - 0.5).abs() > 1e-6 {
            out.insert("alphaCutoff".into(), json!(alpha.cutoff));
        }
    }
    // Sidedness is determined before the final removal of inactive
    // extensions. An authored volume is single-sided even when the
    // transmission factor is zero in the exported frame.
    if tree
        .and_then(|tree| gltf_socket(tree, "Thickness"))
        .is_some_and(|socket| is_linked(socket) || scalar_of(socket).unwrap_or_default() > 0.)
    {
        out.insert("doubleSided".into(), json!(false));
    } else if !mat.boolean("use_backface_culling").unwrap_or(false) {
        out.insert("doubleSided".into(), json!(true));
    }

    Ok(Value::Object(out))
}

fn active_output(tree: R) -> Option<R> {
    let nodes = sockets(tree, "nodes");
    let mut first = None;
    for node in nodes {
        if node_kind(node) != "ShaderNodeOutputMaterial" {
            continue;
        }
        if node.boolean("is_active_output").unwrap_or(false) {
            return Some(node);
        }
        first.get_or_insert(node);
    }
    first
}

pub(super) fn surface_shaders(tree: R) -> (Option<R>, Option<R>) {
    let nodes = sockets(tree, "nodes");
    let surface = active_output(tree).and_then(|node| input(node, "Surface"));
    let principled = surface.and_then(|socket| find_shader(socket, "ShaderNodeBsdfPrincipled"));
    let emission = surface.and_then(|socket| find_shader(socket, "ShaderNodeEmission"));
    if principled.is_some() || emission.is_some() || surface.is_some() {
        return (principled, emission);
    }

    // An unlinked output still has usable shader nodes; exporting the first one
    // is more useful than a blank material.
    let principled = nodes
        .iter()
        .copied()
        .find(|node| node_kind(*node) == "ShaderNodeBsdfPrincipled");
    let emission = nodes
        .iter()
        .copied()
        .find(|node| node_kind(*node) == "ShaderNodeEmission");
    (principled, emission)
}

fn find_shader(socket: R, want: &str) -> Option<R> {
    let mut pending = vec![socket];
    let mut seen = HashSet::new();
    for _ in 0..MAX_STEPS {
        let Some(socket) = pending.pop() else { break };
        let Some(feed) = trace_back(socket) else {
            continue;
        };
        if !seen.insert(feed.node.0.to_bits()) {
            continue;
        }
        if node_kind(feed.node) == want {
            return Some(feed.node);
        }
        for input in sockets(feed.node, "inputs") {
            if sock_type(input) == "SHADER" && is_linked(input) {
                pending.push(input);
            }
        }
    }
    None
}

/// The output socket feeding a socket, following reroutes and node groups.
struct Feed {
    node: R,
    socket: R,
}

fn trace_back(socket: R) -> Option<Feed> {
    trace_in(socket, &mut vec![])
}

fn trace_in(mut socket: R, groups: &mut Vec<R>) -> Option<Feed> {
    for _ in 0..MAX_STEPS {
        if !is_linked(socket) {
            return None;
        }
        let link = socket.links().ok()?.into_iter().next()?;
        let node = link.ptr("from_node").ok()?;
        let from_socket = link.ptr("from_socket").ok()?;

        match node_kind(node).as_str() {
            "NodeReroute" => {
                socket = input_at(node, 0)?;
            }
            "ShaderNodeGroup" => {
                let index = sockets(node, "outputs")
                    .iter()
                    .position(|output| output.0 == from_socket.0)?;
                let tree = node.opt("node_tree").ok()??;
                let output = sockets(tree, "nodes")
                    .into_iter()
                    .find(|candidate| node_kind(*candidate) == "NodeGroupOutput")?;
                socket = input_at(output, index)?;
                groups.push(node);
            }
            "NodeGroupInput" => {
                let index = sockets(node, "outputs")
                    .iter()
                    .position(|output| output.0 == from_socket.0)?;
                let group = groups.pop()?;
                socket = input_at(group, index)?;
            }
            _ => {
                return Some(Feed {
                    node,
                    socket: from_socket,
                });
            }
        }
    }
    None
}

fn find_texture(socket: R) -> Option<R> {
    let mut pending = vec![(socket, vec![])];
    let mut seen = HashSet::new();
    for _ in 0..MAX_STEPS {
        let Some((socket, mut groups)) = pending.pop() else {
            break;
        };
        let Some(feed) = trace_in(socket, &mut groups) else {
            continue;
        };
        if !seen.insert(feed.node.0.to_bits()) {
            continue;
        }
        if node_kind(feed.node) == "ShaderNodeTexImage"
            && feed.node.opt("image").ok().flatten().is_some()
        {
            return Some(feed.node);
        }
        for input in sockets(feed.node, "inputs") {
            if sock_type(input) != "SHADER" && is_linked(input) {
                pending.push((input, groups.clone()));
            }
        }
    }
    None
}

pub(super) fn mapping(node: R, tree: Option<R>) -> Option<R> {
    let vector = input(node, "Vector")?;
    if let Some(feed) = trace_back(vector) {
        return (node_kind(feed.node) == "ShaderNodeMapping").then_some(feed.node);
    }
    if !is_linked(vector) {
        return None;
    }
    // Recover the path through the owning group instances. A node's
    // Vector socket can be fed by a Mapping outside the image's tree.
    let mut pending = vec![(tree?, vec![])];
    let mut seen = HashSet::new();
    while let Some((tree, mut groups)) = pending.pop() {
        if !seen.insert(tree.0.to_bits()) {
            continue;
        }
        for candidate in sockets(tree, "nodes") {
            if candidate.0 == node.0 {
                let feed = trace_in(vector, &mut groups)?;
                return (node_kind(feed.node) == "ShaderNodeMapping").then_some(feed.node);
            }
            if node_kind(candidate) == "ShaderNodeGroup"
                && let Ok(Some(child)) = candidate.opt("node_tree")
            {
                let mut path = groups.clone();
                path.push(candidate);
                pending.push((child, path));
            }
        }
    }
    None
}

pub(super) fn color_nodes(tree: R) -> Vec<R> {
    let mut stack = vec![tree];
    let mut seen = HashSet::new();
    let mut result = vec![];
    while let Some(tree) = stack.pop() {
        if !seen.insert(tree.0.to_bits()) {
            continue;
        }
        for node in sockets(tree, "nodes") {
            match node_kind(node).as_str() {
                "ShaderNodeGroup" => {
                    if let Ok(Some(child)) = node.opt("node_tree") {
                        stack.push(child);
                    }
                }
                "ShaderNodeVertexColor" | "ShaderNodeAttribute" => result.push(node),
                _ => (),
            }
        }
    }
    result
}

fn find_back(socket: R, want: &str) -> Option<R> {
    let mut pending = vec![socket];
    let mut seen = HashSet::new();
    for _ in 0..MAX_STEPS {
        let Some(socket) = pending.pop() else { break };
        let Some(feed) = trace_back(socket) else {
            continue;
        };
        if !seen.insert(feed.node.0.to_bits()) {
            continue;
        }
        if node_kind(feed.node) == want {
            return Some(feed.node);
        }
        for input in sockets(feed.node, "inputs") {
            if sock_type(input) != "SHADER" && is_linked(input) {
                pending.push(input);
            }
        }
    }
    None
}

fn node_kind(node: R) -> String {
    node.string("bl_idname").unwrap_or_default()
}

fn sock_type(socket: R) -> String {
    socket.string("type").unwrap_or_default()
}

fn is_linked(socket: R) -> bool {
    socket.boolean("is_linked").unwrap_or(false)
}

fn sockets(node: R, property: &str) -> Vec<R> {
    node.ptr(property)
        .ok()
        .and_then(|collection| collection.items().ok())
        .unwrap_or_default()
}

fn input(node: R, name: &str) -> Option<R> {
    node.ptr("inputs").ok()?.named(name).ok()?
}

fn input_id(node: R, identifier: &str) -> Option<R> {
    sockets(node, "inputs").into_iter().find(|socket| {
        socket
            .string("identifier")
            .is_ok_and(|value| value == identifier)
    })
}

fn input_at(node: R, index: usize) -> Option<R> {
    node.ptr("inputs").ok()?.at(index).ok()
}

fn unlinked_num(socket: R) -> Option<f32> {
    if is_linked(socket) {
        None
    } else {
        socket.num("default_value").ok()
    }
}

fn const_input(node: R, index: usize) -> Option<f32> {
    unlinked_num(input_at(node, index)?)
}

/// A constant value, or the constant of a value-times-factor math node.
fn scalar_of(socket: R) -> Option<f32> {
    if !is_linked(socket) {
        return socket.num("default_value").ok();
    }
    let feed = trace_back(socket)?;
    match node_kind(feed.node).as_str() {
        "ShaderNodeValue" => feed.socket.num("default_value").ok(),
        "ShaderNodeMath" => {
            if feed.node.string("operation").ok().as_deref() != Some("MULTIPLY") {
                return None;
            }
            match (const_input(feed.node, 0), const_input(feed.node, 1)) {
                (Some(a), Some(b)) => Some(a * b),
                (Some(value), None) | (None, Some(value)) => Some(value),
                (None, None) => None,
            }
        }
        _ => None,
    }
}

fn default_color(socket: R) -> Option<[f32; 3]> {
    let value = socket.array("default_value").ok()?;
    Some([
        *value.first().unwrap_or(&0.0),
        *value.get(1).unwrap_or(&0.0),
        *value.get(2).unwrap_or(&0.0),
    ])
}

/// A constant color, or the constant color multiplied into a texture.
fn color_of(socket: R) -> Option<[f32; 3]> {
    color_at(socket, 0)
}

fn color_at(socket: R, depth: usize) -> Option<[f32; 3]> {
    if depth > MAX_DEPTH {
        return None;
    }
    if !is_linked(socket) {
        return default_color(socket);
    }
    let feed = trace_back(socket)?;
    match node_kind(feed.node).as_str() {
        "ShaderNodeRGB" => default_color(feed.socket),
        "ShaderNodeAmbientOcclusion" => color_at(input(feed.node, "Color")?, depth + 1),
        "ShaderNodeValue" => feed
            .socket
            .num("default_value")
            .ok()
            .map(|value| [value, value, value]),
        "ShaderNodeMix" => {
            if feed.node.string("data_type").ok().as_deref() != Some("RGBA")
                || feed.node.string("blend_type").ok().as_deref() != Some("MULTIPLY")
            {
                return None;
            }
            let a = input_id(feed.node, "A_Color").or_else(|| input_at(feed.node, 6))?;
            let b = input_id(feed.node, "B_Color").or_else(|| input_at(feed.node, 7))?;
            color_at(a, depth + 1).or_else(|| color_at(b, depth + 1))
        }
        "ShaderNodeMixRGB" => {
            if feed.node.string("blend_type").ok().as_deref() != Some("MULTIPLY") {
                return None;
            }
            let a = input(feed.node, "Color1")?;
            let b = input(feed.node, "Color2")?;
            color_at(a, depth + 1).or_else(|| color_at(b, depth + 1))
        }
        _ => None,
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum AlphaMode {
    Opaque,
    Mask,
    Blend,
}

impl AlphaMode {
    fn as_str(self) -> &'static str {
        match self {
            AlphaMode::Opaque => "OPAQUE",
            AlphaMode::Mask => "MASK",
            AlphaMode::Blend => "BLEND",
        }
    }
}

struct Alpha {
    mode: AlphaMode,
    cutoff: f32,
    factor: f32,
}

fn alpha_info(socket: Option<R>) -> Alpha {
    let Some(socket) = socket else {
        return Alpha {
            mode: AlphaMode::Opaque,
            cutoff: 0.5,
            factor: 1.0,
        };
    };
    if !is_linked(socket) {
        let value = socket.num("default_value").unwrap_or(1.0);
        let mode = if value >= 1.0 {
            AlphaMode::Opaque
        } else if value <= 0.0 {
            AlphaMode::Mask
        } else {
            AlphaMode::Blend
        };
        return Alpha {
            mode,
            cutoff: 0.5,
            factor: value,
        };
    }
    if let Some(cutoff) = alpha_cutoff(socket) {
        return Alpha {
            mode: AlphaMode::Mask,
            cutoff,
            factor: scalar_of(socket)
                .or_else(|| {
                    let compare = trace_back(input_at(trace_back(socket)?.node, 1)?)?.node;
                    scalar_of(input_at(compare, 0)?)
                })
                .unwrap_or(1.0),
        };
    }
    let factor = scalar_of(socket);
    let mode = match factor {
        Some(0.) => AlphaMode::Mask,
        Some(1.)
            if find_texture(socket).is_some()
                && trace_back(socket).is_some_and(|f| node_kind(f.node) == "ShaderNodeMath") =>
        {
            AlphaMode::Opaque
        }
        _ => AlphaMode::Blend,
    };
    Alpha {
        mode,
        cutoff: 0.5,
        factor: factor.unwrap_or(1.),
    }
}

/// Detects the alpha greater-than-cutoff node idioms: round, greater/less than,
/// and one minus a less-than comparison.
fn alpha_cutoff(socket: R) -> Option<f32> {
    let feed = trace_back(socket)?;
    if node_kind(feed.node) != "ShaderNodeMath" {
        return None;
    }
    let operation = feed.node.string("operation").ok()?;
    match operation.as_str() {
        "ROUND" => Some(0.5),
        "GREATER_THAN" => const_input(feed.node, 1),
        "LESS_THAN" => const_input(feed.node, 0),
        "SUBTRACT" => {
            if const_input(feed.node, 0)? != 1.0 {
                return None;
            }
            let inner = trace_back(input_at(feed.node, 1)?)?;
            if node_kind(inner.node) != "ShaderNodeMath" {
                return None;
            }
            match inner.node.string("operation").ok()?.as_str() {
                "LESS_THAN" => const_input(inner.node, 1),
                "GREATER_THAN" => const_input(inner.node, 0),
                _ => None,
            }
        }
        _ => None,
    }
}

fn base_color(
    doc: &mut Doc,
    principled: R,
    tree: Option<R>,
    alpha: &Alpha,
    pbr: &mut Map<String, Value>,
) -> Result<()> {
    let base = input(principled, "Base Color").or_else(|| input(principled, "BaseColor"));
    let alpha_socket = input(principled, "Alpha");
    // A shader inside a node group can take its color from the group's
    // outside input, not from the Group Input node's output default.
    let base = base.map(|s| {
        let Some(tree) = tree else { return s };
        let mut pending = vec![s];
        let mut external = false;
        let mut seen = HashSet::new();
        while let Some(socket) = pending.pop() {
            if !seen.insert(socket.0.to_bits()) {
                continue;
            }
            let Some(node) = socket
                .links()
                .ok()
                .and_then(|links| links.first()?.ptr("from_node").ok())
            else {
                continue;
            };
            if node_kind(node) == "NodeGroupInput" {
                external = socket
                    .links()
                    .ok()
                    .and_then(|links| links.first()?.ptr("from_socket").ok()?.string("name").ok())
                    .as_deref()
                    == Some("Base Color");
                if external {
                    break;
                }
            } else {
                pending.extend(
                    sockets(node, "inputs")
                        .into_iter()
                        .filter(|s| is_linked(*s)),
                );
            }
        }
        if !external {
            return s;
        }
        active_output(tree)
            .and_then(|out| input(out, "Surface"))
            .and_then(|surface| surface.links().ok())
            .and_then(|links| links.first()?.ptr("from_node").ok())
            .and_then(|group| input(group, "Base Color"))
            .unwrap_or(s)
    });
    let base_texture = base.and_then(find_texture);
    let alpha_texture = alpha_socket.and_then(find_texture);
    let texture = match (base_texture, alpha_texture) {
        (Some(base), Some(alpha)) if !same_image(base, alpha) => {
            texture::combine(doc, base, alpha, true)?
        }
        (Some(base), None) => texture::write(doc, base, "rgb")?,
        (_, Some(node)) => texture::write(doc, node, "rgba")?,
        _ => Value::Null,
    };
    if !texture.is_null() {
        pbr.insert("baseColorTexture".into(), texture);
    }

    let color = base
        .and_then(color_of)
        .unwrap_or([1.0, 1.0, 1.0])
        .map(|channel| channel.clamp(0.0, 1.0));
    let factor = alpha.factor.clamp(0.0, 1.0);
    if color != [1.0, 1.0, 1.0] || factor != 1.0 {
        pbr.insert(
            "baseColorFactor".into(),
            json!([color[0], color[1], color[2], factor]),
        );
    }
    Ok(())
}

fn metal_rough(
    doc: &mut Doc,
    principled: R,
    tree: Option<R>,
    pbr: &mut Map<String, Value>,
) -> Result<Option<(R, Value)>> {
    let metallic_socket = input(principled, "Metallic");
    let roughness_socket = input(principled, "Roughness");
    let metallic = metallic_socket.and_then(scalar_of);
    let roughness = roughness_socket.and_then(scalar_of);
    let metallic_texture = metallic_socket.and_then(find_texture);
    let roughness_texture = roughness_socket.and_then(find_texture);

    let occlusion = tree
        .and_then(|tree| gltf_socket(tree, "Occlusion"))
        .and_then(find_texture);
    let mut combined = None;
    if let Some(occlusion) = occlusion
        && (metallic_texture.is_some() || roughness_texture.is_some())
        && [metallic_texture, roughness_texture]
            .into_iter()
            .flatten()
            .all(|t| !same_image(t, occlusion))
    {
        let mut slots = vec![(occlusion, 0, 0)];
        if let Some(rough) = roughness_texture {
            slots.push((rough, 1, 1));
        }
        if let Some(metal) = metallic_texture {
            slots.push((metal, 0, 2));
        }
        let value = texture::maps(doc, &slots)?;
        if !value.is_null() {
            combined = Some((occlusion, value));
        }
    }
    let texture = if combined.is_some() {
        combined
    } else {
        match (metallic_texture, roughness_texture) {
            (Some(metal), Some(rough)) if !same_image(metal, rough) => {
                Some((rough, texture::combine(doc, rough, metal, false)?))
            }
            (Some(metal), Some(_)) => Some((metal, texture::write(doc, metal, "orm")?)),
            (Some(metal), None) => Some((metal, texture::write(doc, metal, "metallic")?)),
            (None, Some(rough)) => Some((rough, texture::write(doc, rough, "roughness")?)),
            _ => None,
        }
        .filter(|(_, info)| !info.is_null())
    };
    if let Some((_, value)) = &texture {
        pbr.insert("metallicRoughnessTexture".into(), value.clone());
    }
    if let Some(value) = metallic
        && (value - 1.0).abs() > 1e-6
    {
        pbr.insert("metallicFactor".into(), json!(value));
    }
    if let Some(value) = roughness
        && (value - 1.0).abs() > 1e-6
    {
        pbr.insert("roughnessFactor".into(), json!(value));
    }
    Ok(texture)
}

fn same_image(a: R, b: R) -> bool {
    if a.0 == b.0 {
        return true;
    }
    match (a.opt("image").ok().flatten(), b.opt("image").ok().flatten()) {
        (Some(a), Some(b)) => a.0 == b.0,
        _ => false,
    }
}

fn normal_texture(
    doc: &mut Doc,
    principled: R,
    name: &str,
    out: &mut Map<String, Value>,
) -> Result<()> {
    let Some(socket) = input(principled, "Normal") else {
        return Ok(());
    };
    if !is_linked(socket) {
        return Ok(());
    }
    let (texture, scale, bump) = normal_of(socket);
    if bump {
        doc.warnings.push(format!(
            "material {name}: bump mapping is not exported as a normal texture"
        ));
        return Ok(());
    }
    let Some(node) = texture else {
        return Ok(());
    };
    let mut info = texture::write(doc, node, "normal")?;
    if info.is_null() {
        return Ok(());
    }
    if let Some(scale) = scale
        && (scale - 1.0).abs() > 1e-6
    {
        info["scale"] = json!(scale);
    }
    out.insert("normalTexture".into(), info);
    Ok(())
}

fn normal_of(socket: R) -> (Option<R>, Option<f32>, bool) {
    if let Some(map) = find_back(socket, "ShaderNodeNormalMap") {
        let texture = input(map, "Color").and_then(find_texture);
        let scale = input(map, "Strength").and_then(scalar_of);
        return (texture, scale, false);
    }
    if find_back(socket, "ShaderNodeBump").is_some() {
        return (None, None, true);
    }
    (find_texture(socket), None, false)
}

fn occlusion_texture(
    doc: &mut Doc,
    tree: R,
    metallic_roughness: Option<&(R, Value)>,
    out: &mut Map<String, Value>,
) -> Result<()> {
    let Some(socket) = gltf_socket(tree, "Occlusion") else {
        return Ok(());
    };
    let Some(node) = find_texture(socket) else {
        return Ok(());
    };
    let mut info = match metallic_roughness {
        Some((used, info)) if used.0 == node.0 && doc.tile.is_none() => info.clone(),
        _ => texture::write(doc, node, "orm")?,
    };
    if !info.is_null() {
        if let Some(feed) = trace_back(socket)
            && node_kind(feed.node) == "ShaderNodeMix"
            && let Some(factor) = input_at(feed.node, 0).and_then(scalar_of)
            && (factor != 1. || doc.opt("export_pointer_animation", false))
        {
            let color_a = input_at(feed.node, 6).is_some_and(is_linked);
            info["strength"] = json!(if color_a { 1. - factor } else { factor });
        }
        out.insert("occlusionTexture".into(), info);
    }
    Ok(())
}

/// An input of the glTF Material Output settings node group (Occlusion, Thickness,
/// Dispersion, iridescence sockets).
fn gltf_socket(tree: R, socket: &str) -> Option<R> {
    for node in sockets(tree, "nodes") {
        if node_kind(node) != "ShaderNodeGroup" {
            continue;
        }
        let Some(subtree) = node.opt("node_tree").ok().flatten() else {
            continue;
        };
        let name = subtree.string("name").unwrap_or_default();
        if (name == "glTF Settings" || name.starts_with("glTF Material Output"))
            && let Some(found) = input(node, socket)
        {
            return Some(found);
        }
    }
    None
}

fn emission_factor(
    doc: &mut Doc,
    principled: Option<R>,
    emission: Option<R>,
    out: &mut Map<String, Value>,
) -> Result<Option<f32>> {
    let (color, strength) = if let Some(node) = emission {
        (input(node, "Color"), input(node, "Strength"))
    } else if let Some(node) = principled {
        (
            input(node, "Emission Color").or_else(|| input(node, "Emission")),
            input(node, "Emission Strength"),
        )
    } else {
        (None, None)
    };
    let Some(socket) = color else {
        return Ok(None);
    };

    let texture = find_texture(socket);
    let strength = strength.and_then(scalar_of).unwrap_or(1.0).max(0.0);
    let base = color_of(socket).unwrap_or(if texture.is_some() {
        [1.0, 1.0, 1.0]
    } else {
        [0.0, 0.0, 0.0]
    });
    let mut factor = base.map(|value| (value * strength).max(0.0));
    let peak = factor.iter().copied().fold(0.0_f32, f32::max);
    let mut extension = None;
    if peak > 1.0 {
        extension = Some(peak);
        factor = factor.map(|value| value / peak);
    }
    if factor.iter().any(|value| *value > 0.0) {
        out.insert(
            "emissiveFactor".into(),
            json!([factor[0], factor[1], factor[2]]),
        );
    }
    if let Some(node) = texture {
        let info = texture::write(doc, node, "rgb")?;
        if !info.is_null() {
            out.insert("emissiveTexture".into(), info);
            if factor.iter().all(|value| *value <= 0.0)
                && !doc.opt("export_pointer_animation", false)
            {
                out.insert("emissiveFactor".into(), json!([1.0, 1.0, 1.0]));
            }
        }
    }
    Ok(extension)
}

fn material_extensions(
    doc: &mut Doc,
    principled: Option<R>,
    tree: Option<R>,
    name: &str,
    extensions: &mut Map<String, Value>,
) -> Result<()> {
    let Some(principled) = principled else {
        return Ok(());
    };
    transmission(doc, principled, extensions)?;
    if extensions.contains_key("KHR_materials_transmission") {
        volume(doc, tree, extensions)?;
    }
    clearcoat(doc, principled, extensions)?;
    sheen(doc, principled, extensions)?;
    specular(doc, principled, extensions)?;
    anisotropy(doc, principled, extensions)?;
    iridescence(doc, principled, tree, extensions)?;
    dispersion(doc, tree, extensions);
    ior(doc, principled, name, extensions);
    Ok(())
}

/// KHR_materials_unlit: a background shader, or a color fed straight to the output.
fn unlit_surface(tree: R) -> Option<R> {
    let surface = active_output(tree).and_then(|node| input(node, "Surface"))?;
    let feed = trace_back(surface)?;
    if node_kind(feed.node) == "ShaderNodeBackground" {
        return input(feed.node, "Color");
    }
    if node_kind(feed.node) == "ShaderNodeMixShader"
        && sockets(tree, "nodes")
            .iter()
            .any(|n| node_kind(*n) == "ShaderNodeLightPath")
        && let Some(emission) = find_shader(surface, "ShaderNodeEmission")
    {
        return input(emission, "Color");
    }
    (sock_type(feed.socket) == "RGBA").then_some(feed.socket)
}

fn unlit(doc: &mut Doc, mat: R, name: &str, surface: R) -> Result<Value> {
    let mut out = Map::new();
    if !name.is_empty() {
        out.insert("name".into(), json!(name));
    }
    let mut pbr = Map::new();
    if let Some(node) = find_texture(surface) {
        let info = texture::write(doc, node, "rgb")?;
        if !info.is_null() {
            pbr.insert("baseColorTexture".into(), info);
        }
    }
    let color = color_of(surface)
        .unwrap_or([1.0, 1.0, 1.0])
        .map(|channel| channel.clamp(0.0, 1.0));
    let alpha = mat
        .opt("node_tree")?
        .and_then(active_output)
        .and_then(|n| input(n, "Surface"))
        .and_then(trace_back)
        .and_then(|f| {
            (node_kind(f.node) == "ShaderNodeMixShader")
                .then(|| const_input(f.node, 0))
                .flatten()
        })
        .unwrap_or(1.);
    if alpha < 1. || mat.string("surface_render_method")?.as_str() == "BLENDED" {
        out.insert("alphaMode".into(), json!("BLEND"));
    }
    if color != [1., 1., 1.] || alpha != 1. {
        pbr.insert(
            "baseColorFactor".into(),
            json!([color[0], color[1], color[2], alpha]),
        );
    }
    out.insert("pbrMetallicRoughness".into(), Value::Object(pbr));
    let mut extensions = Map::new();
    out["pbrMetallicRoughness"]["metallicFactor"] = json!(0);
    out["pbrMetallicRoughness"]["roughnessFactor"] = json!(0.9);
    add_extension(doc, &mut extensions, "KHR_materials_unlit", json!({}));
    out.insert("extensions".into(), Value::Object(extensions));
    if !mat.boolean("use_backface_culling").unwrap_or(false) {
        out.insert("doubleSided".into(), json!(true));
    }
    Ok(Value::Object(out))
}

/// KHR_materials_volume, driven by the glTF settings Thickness socket and a Volume
/// Absorption node for density and attenuation color.
fn volume(doc: &mut Doc, tree: Option<R>, extensions: &mut Map<String, Value>) -> Result<()> {
    let Some(tree) = tree else { return Ok(()) };
    let Some(thickness) = gltf_socket(tree, "Thickness") else {
        return Ok(());
    };
    let linked = is_linked(thickness);
    let factor = scalar_of(thickness);
    let texture = find_texture(thickness);
    if !linked && factor.unwrap_or(0.0) == 0.0 {
        return Ok(());
    }
    let mut extension = Map::new();
    extension.insert(
        "thicknessFactor".into(),
        json!(factor.unwrap_or(if texture.is_some() { 1.0 } else { 0.0 })),
    );
    if let Some(node) = texture {
        let info = texture::write(doc, node, "orm")?;
        if !info.is_null() {
            extension.insert("thicknessTexture".into(), info);
        }
    }
    if let Some(node) = sockets(tree, "nodes")
        .into_iter()
        .find(|node| node_kind(*node) == "ShaderNodeVolumeAbsorption")
    {
        if let Some(color) = input(node, "Color").and_then(color_of) {
            extension.insert(
                "attenuationColor".into(),
                json!([color[0], color[1], color[2]]),
            );
        }
        if let Some(density) = input(node, "Density").and_then(scalar_of)
            && density != 0.0
        {
            extension.insert(
                "attenuationDistance".into(),
                json!(1.0f64 / f64::from(density)),
            );
        }
    }
    add_extension(
        doc,
        extensions,
        "KHR_materials_volume",
        Value::Object(extension),
    );
    Ok(())
}

/// KHR_materials_dispersion exists only alongside volume, and keeps its empty object.
fn dispersion(doc: &mut Doc, tree: Option<R>, extensions: &mut Map<String, Value>) {
    if !extensions.contains_key("KHR_materials_volume") {
        return;
    }
    let Some(tree) = tree else { return };
    let Some(socket) = gltf_socket(tree, "Dispersion") else {
        return;
    };
    let mut extension = Map::new();
    if let Some(value) = scalar_of(socket)
        && value != 0.0
    {
        extension.insert("dispersion".into(), json!(value));
    }
    if !extension.is_empty() || doc.opt("export_pointer_animation", false) {
        add_extension(
            doc,
            extensions,
            "KHR_materials_dispersion",
            Value::Object(extension),
        );
    }
}

/// KHR_materials_anisotropy. Blender's rotation turn is glTF radians.
fn anisotropy(doc: &mut Doc, principled: R, extensions: &mut Map<String, Value>) -> Result<()> {
    let (Some(strength), Some(rotation), Some(_tangent)) = (
        input(principled, "Anisotropic"),
        input(principled, "Anisotropic Rotation"),
        input(principled, "Tangent"),
    ) else {
        return Ok(());
    };
    if !is_linked(strength) && !is_linked(rotation) {
        let value = unlinked_num(strength).unwrap_or(0.0);
        if value == 0.0 {
            return Ok(());
        }
        let mut extension = Map::new();
        extension.insert("anisotropyStrength".into(), json!(value));
        let angle = unlinked_num(rotation).unwrap_or(0.0) * std::f32::consts::TAU;
        if angle != 0.0 {
            extension.insert("anisotropyRotation".into(), json!(angle));
        }
        add_extension(
            doc,
            extensions,
            "KHR_materials_anisotropy",
            Value::Object(extension),
        );
        return Ok(());
    }

    let Some(texture) = find_texture(strength).or_else(|| find_texture(rotation)) else {
        return Ok(());
    };
    let mut extension = Map::new();
    if let Some(value) = scalar_of(strength)
        && value != 0.0
    {
        extension.insert("anisotropyStrength".into(), json!(value));
    }
    let turns = scalar_of(rotation).or_else(|| {
        let divide = trace_back(rotation)?.node;
        if divide.string("operation").ok()? != "DIVIDE" {
            return None;
        }
        let divisor = const_input(divide, 1)?;
        if divisor == 0. {
            return None;
        }
        let add = trace_back(input_at(divide, 0)?)?.node;
        if add.string("operation").ok()? != "ADD" {
            return None;
        }
        Some(const_input(add, 0).or_else(|| const_input(add, 1))? / divisor)
    });
    if let Some(value) = turns {
        let angle = value * std::f32::consts::TAU;
        if angle != 0.0 {
            extension.insert("anisotropyRotation".into(), json!(angle));
        }
    }
    let info = texture::write(doc, texture, "orm")?;
    if !info.is_null() {
        extension.insert("anisotropyTexture".into(), info);
    }
    add_extension(
        doc,
        extensions,
        "KHR_materials_anisotropy",
        Value::Object(extension),
    );
    Ok(())
}

/// KHR_materials_iridescence from the Principled thin film sockets and the glTF
/// settings factor and minimum-thickness sockets.
fn iridescence(
    doc: &mut Doc,
    principled: R,
    tree: Option<R>,
    extensions: &mut Map<String, Value>,
) -> Result<()> {
    let Some(tree) = tree else { return Ok(()) };
    let (Some(factor), Some(minimum)) = (
        gltf_socket(tree, "Iridescence Factor"),
        gltf_socket(tree, "Iridescence Thickness Minimum"),
    ) else {
        return Ok(());
    };
    let Some(thickness) = input(principled, "Thin Film Thickness") else {
        return Ok(());
    };

    if !is_linked(thickness) && unlinked_num(thickness).unwrap_or_default() <= 0. {
        return Ok(());
    }
    let mut extension = Map::new();
    if let Some(socket) = input(principled, "Thin Film IOR") {
        let ior = unlinked_num(socket).unwrap_or(1.3);
        if (ior - 1.3).abs() > 0.0001 {
            extension.insert("iridescenceIor".into(), json!(ior));
        }
    }
    if let Some(value) = scalar_of(factor)
        && value != 0.0
    {
        extension.insert("iridescenceFactor".into(), json!(value));
    }
    if let Some(node) = find_texture(factor) {
        let info = texture::write(doc, node, "orm")?;
        if !info.is_null() {
            extension.insert("iridescenceTexture".into(), info);
        }
    }
    let maximum = scalar_of(thickness)
        .or_else(|| {
            let mix = trace_back(thickness)?.node;
            if node_kind(mix) != "ShaderNodeMix" {
                return None;
            }
            input_id(mix, "B_Float")
                .or_else(|| input_at(mix, 3))
                .and_then(scalar_of)
        })
        .unwrap_or(400.0);
    if (maximum - 400.0).abs() > 0.0001 {
        extension.insert("iridescenceThicknessMaximum".into(), json!(maximum));
    }
    if let Some(node) = find_texture(thickness) {
        if let Some(value) = scalar_of(minimum)
            && (value - 100.0).abs() > 0.0001
        {
            extension.insert("iridescenceThicknessMinimum".into(), json!(value));
        }
        let info = texture::write(doc, node, "orm")?;
        if !info.is_null() {
            extension.insert("iridescenceThicknessTexture".into(), info);
        }
    }
    add_extension(
        doc,
        extensions,
        "KHR_materials_iridescence",
        Value::Object(extension),
    );
    Ok(())
}

fn transmission(doc: &mut Doc, principled: R, extensions: &mut Map<String, Value>) -> Result<()> {
    let Some(socket) = input(principled, "Transmission Weight") else {
        return Ok(());
    };
    let linked = is_linked(socket);
    let factor = scalar_of(socket);
    if !linked && !factor.is_some_and(|value| value != 0.0) {
        return Ok(());
    }

    let texture = find_texture(socket);
    let mut extension = Map::new();
    let value = if texture.is_some() {
        factor.unwrap_or(1.0)
    } else {
        factor.unwrap_or(0.0)
    };
    if value != 0.0 || texture.is_some() {
        extension.insert("transmissionFactor".into(), json!(value));
    }
    if let Some(node) = texture {
        let info = texture::write(doc, node, "orm")?;
        if !info.is_null() {
            extension.insert("transmissionTexture".into(), info);
        }
    }
    if !extension.is_empty() {
        add_extension(
            doc,
            extensions,
            "KHR_materials_transmission",
            Value::Object(extension),
        );
    }
    Ok(())
}

fn clearcoat(doc: &mut Doc, principled: R, extensions: &mut Map<String, Value>) -> Result<()> {
    let Some(socket) = input(principled, "Coat Weight") else {
        return Ok(());
    };
    let linked = is_linked(socket);
    let factor = scalar_of(socket);
    if !linked && !factor.is_some_and(|value| value != 0.0) {
        return Ok(());
    }

    let texture = find_texture(socket);
    let mut extension = Map::new();
    let value = if texture.is_some() {
        factor.unwrap_or(1.0)
    } else {
        factor.unwrap_or(0.0)
    };
    if value != 0.0 || texture.is_some() {
        extension.insert("clearcoatFactor".into(), json!(value));
    }
    let roughness = input(principled, "Coat Roughness");
    let rough_tex = roughness.and_then(find_texture);
    let packed = match (texture, rough_tex) {
        (Some(a), Some(b)) if same_image(a, b) => {
            Some(texture::write(doc, a, "orm")?).filter(|v| !v.is_null())
        }
        (Some(a), Some(b)) if !same_image(a, b) => {
            Some(texture::maps(doc, &[(a, 0, 0), (b, 1, 1)])?).filter(|v| !v.is_null())
        }
        _ => None,
    };
    if let Some(node) = texture {
        let info = if let Some(info) = &packed {
            info.clone()
        } else {
            texture::write(doc, node, "orm")?
        };
        if !info.is_null() {
            extension.insert("clearcoatTexture".into(), info);
        }
    }
    if let Some(node) = rough_tex {
        let info = if let Some(info) = packed {
            info
        } else {
            texture::write(doc, node, "orm")?
        };
        if !info.is_null() {
            extension.insert("clearcoatRoughnessTexture".into(), info);
        }
    }
    let rough = roughness
        .and_then(scalar_of)
        .unwrap_or(if rough_tex.is_some() { 1.0 } else { 0. });
    if rough != 0. {
        extension.insert("clearcoatRoughnessFactor".into(), json!(rough));
    }
    if let Some(normal) = input(principled, "Coat Normal") {
        let (texture, scale, bump) = normal_of(normal);
        if !bump && let Some(node) = texture {
            let old = doc.material_start;
            doc.material_start = doc.root["textures"].as_array().map_or(0, Vec::len);
            let mut info = texture::write(doc, node, "normal")?;
            doc.material_start = old;
            if !info.is_null() {
                if let Some(scale) = scale
                    && (scale - 1.0).abs() > 1e-6
                {
                    info["scale"] = json!(scale);
                }
                extension.insert("clearcoatNormalTexture".into(), info);
            }
        }
    }
    if !extension.is_empty() {
        add_extension(
            doc,
            extensions,
            "KHR_materials_clearcoat",
            Value::Object(extension),
        );
    }
    Ok(())
}

fn sheen(doc: &mut Doc, principled: R, extensions: &mut Map<String, Value>) -> Result<()> {
    let Some(weight) = input(principled, "Sheen Weight") else {
        return Ok(());
    };
    let linked = is_linked(weight);
    if !linked && !scalar_of(weight).is_some_and(|value| value != 0.0) {
        return Ok(());
    }

    let mut extension = Map::new();
    if let Some(tint) = input(principled, "Sheen Tint") {
        let color = color_of(tint).unwrap_or([1.0, 1.0, 1.0]);
        if color != [0.0; 3] {
            extension.insert(
                "sheenColorFactor".into(),
                json!([color[0], color[1], color[2]]),
            );
        }
        if let Some(node) = find_texture(tint) {
            let info = texture::write(doc, node, "rgba")?;
            if !info.is_null() {
                extension.insert("sheenColorTexture".into(), info);
            }
        }
    }
    if let Some(roughness) = input(principled, "Sheen Roughness") {
        if let Some(value) = scalar_of(roughness)
            && value != 0.0
        {
            extension.insert("sheenRoughnessFactor".into(), json!(value));
        }
        if scalar_of(roughness) != Some(0.)
            && let Some(node) = find_texture(roughness)
        {
            let old = doc.material_start;
            doc.material_start = doc.root["textures"].as_array().map_or(0, Vec::len);
            let info = texture::write(doc, node, "rgba")?;
            doc.material_start = old;
            if !info.is_null() {
                extension.insert("sheenRoughnessTexture".into(), info);
            }
        }
    }
    if !extension.is_empty() {
        add_extension(
            doc,
            extensions,
            "KHR_materials_sheen",
            Value::Object(extension),
        );
    }
    Ok(())
}

/// Specular level 0.5 in Blender is the glTF default of 1.0.
fn specular(doc: &mut Doc, principled: R, extensions: &mut Map<String, Value>) -> Result<()> {
    let (Some(level), Some(tint)) = (
        input(principled, "Specular IOR Level"),
        input(principled, "Specular Tint"),
    ) else {
        return Ok(());
    };
    let factor = scalar_of(level).unwrap_or(0.5) * 2.0;
    let mut color = color_of(tint).unwrap_or([1.0, 1.0, 1.0]);
    let mut extension = Map::new();
    if !is_linked(level) || find_texture(level).is_some() {
        if factor < 1.0 {
            extension.insert("specularFactor".into(), json!(factor.max(0.0)));
        } else if factor > 1.0 {
            color = color.map(|channel| channel * factor);
        }
    }
    if let Some(node) = find_texture(level) {
        let info = texture::write(doc, node, "orm")?;
        if !info.is_null() {
            extension.insert("specularTexture".into(), info);
        }
    }
    if color != [1.0, 1.0, 1.0] {
        extension.insert(
            "specularColorFactor".into(),
            json!([color[0], color[1], color[2]]),
        );
    }
    if let Some(node) = find_texture(tint) {
        let info = texture::write(doc, node, "rgb")?;
        if !info.is_null() {
            extension.insert("specularColorTexture".into(), info);
        }
    }
    if !extension.is_empty() {
        add_extension(
            doc,
            extensions,
            "KHR_materials_specular",
            Value::Object(extension),
        );
    }
    Ok(())
}

fn ior(doc: &mut Doc, principled: R, name: &str, extensions: &mut Map<String, Value>) {
    let needed = extensions.contains_key("KHR_materials_transmission")
        || extensions.contains_key("KHR_materials_specular")
        || extensions.contains_key("KHR_materials_volume");
    if !needed {
        return;
    }
    let Some(socket) = input(principled, "IOR") else {
        return;
    };
    if is_linked(socket) {
        doc.warnings
            .push(format!("material {name}: a linked IOR is not exported"));
        return;
    }
    let value = scalar_of(socket).unwrap_or(1.5);
    if (value - 1.5).abs() <= 1e-6 {
        return;
    }
    add_extension(
        doc,
        extensions,
        "KHR_materials_ior",
        json!({ "ior": value }),
    );
}

fn add_extension(doc: &mut Doc, extensions: &mut Map<String, Value>, name: &str, value: Value) {
    doc.extension(name);
    extensions.insert(name.to_string(), value);
}

pub(super) mod tracks;
pub(super) use tracks::animate;
