//! Shared shader-graph traversal and image pixel/path extraction for glTF and FBX.

use std::collections::HashSet;
use std::path::{Path, PathBuf};

use image::ImageEncoder;
use image::codecs::png::{CompressionType, FilterType, PngEncoder};

use super::{Result, rna::R};

const MAX_STEPS: usize = 64;
const MAX_DEPTH: usize = 16;

/// The output socket feeding a socket, following reroutes and node groups.
pub struct Feed {
    pub node: R,
    pub socket: R,
}

pub fn surface_shaders(tree: R) -> (Option<R>, Option<R>) {
    let nodes = sockets(tree, "nodes");
    let mut output = None;
    let mut first_output = None;
    for node in &nodes {
        if node_kind(*node) != "ShaderNodeOutputMaterial" {
            continue;
        }
        if node.boolean("is_active_output").unwrap_or(false) {
            output = Some(*node);
            break;
        }
        if first_output.is_none() {
            first_output = Some(*node);
        }
    }

    let surface = output
        .or(first_output)
        .and_then(|node| input(node, "Surface"));
    let principled = surface.and_then(|socket| find_shader(socket, "ShaderNodeBsdfPrincipled"));
    let emission = surface.and_then(|socket| find_shader(socket, "ShaderNodeEmission"));
    if principled.is_some() || emission.is_some() || surface.is_some() {
        return (principled, emission);
    }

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

pub fn find_shader(socket: R, want: &str) -> Option<R> {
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

pub fn trace_back(socket: R) -> Option<Feed> {
    trace_in(socket, &mut Vec::new())
}

/// Carry the group instance path across successive input walks. A Group
/// Input belongs to the instance that led to this socket, not just its tree.
pub(crate) fn trace_in(mut socket: R, groups: &mut Vec<R>) -> Option<Feed> {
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
                let output = sockets(tree, "nodes").into_iter().find(|candidate| {
                    node_kind(*candidate) == "NodeGroupOutput"
                        && candidate.boolean("is_active_output").unwrap_or(true)
                })?;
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

pub fn find_texture(socket: R) -> Option<R> {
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
        if node_kind(feed.node) == "ShaderNodeTexImage"
            && feed.node.opt("image").ok().flatten().is_some()
        {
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

pub fn find_back(socket: R, want: &str) -> Option<R> {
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

pub fn node_kind(node: R) -> String {
    node.string("bl_idname").unwrap_or_default()
}

pub fn sock_type(socket: R) -> String {
    socket.string("type").unwrap_or_default()
}

pub fn is_linked(socket: R) -> bool {
    socket.boolean("is_linked").unwrap_or(false)
}

pub fn sockets(node: R, property: &str) -> Vec<R> {
    node.ptr(property)
        .ok()
        .and_then(|collection| collection.items().ok())
        .unwrap_or_default()
}

pub fn input(node: R, name: &str) -> Option<R> {
    node.ptr("inputs").ok()?.named(name).ok()?
}

pub fn input_id(node: R, identifier: &str) -> Option<R> {
    sockets(node, "inputs").into_iter().find(|socket| {
        socket
            .string("identifier")
            .is_ok_and(|value| value == identifier)
    })
}

pub fn input_at(node: R, index: usize) -> Option<R> {
    node.ptr("inputs").ok()?.at(index).ok()
}

pub fn unlinked_num(socket: R) -> Option<f32> {
    if is_linked(socket) {
        None
    } else {
        socket.num("default_value").ok()
    }
}

pub fn const_input(node: R, index: usize) -> Option<f32> {
    unlinked_num(input_at(node, index)?)
}

pub fn scalar_of(socket: R) -> Option<f32> {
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

pub fn default_color(socket: R) -> Option<[f32; 3]> {
    let value = socket.array("default_value").ok()?;
    Some([
        *value.first().unwrap_or(&0.0),
        *value.get(1).unwrap_or(&0.0),
        *value.get(2).unwrap_or(&0.0),
    ])
}

pub fn color_of(socket: R) -> Option<[f32; 3]> {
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
            let a = input_id(feed.node, "A_Color")?;
            let b = input_id(feed.node, "B_Color")?;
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

pub fn normal_of(socket: R) -> (Option<R>, Option<f32>, bool) {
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

pub fn colorspace_name(image: &R) -> Result<String> {
    image.ptr("colorspace_settings")?.string("name")
}

/// `bpy.path.abspath` for `//...`, absolute, and relative paths against the .blend.
pub fn resolve_image_path(blend: &str, filepath: &str) -> PathBuf {
    if let Some(relative) = filepath.strip_prefix("//") {
        let base = Path::new(blend).parent().unwrap_or(Path::new(""));
        return base.join(relative);
    }
    let path = Path::new(filepath);
    if path.is_absolute() {
        return path.to_path_buf();
    }
    Path::new(blend)
        .parent()
        .map(|base| base.join(path))
        .unwrap_or_else(|| path.to_path_buf())
}

pub fn resolved_image_disk_path(filepath: &str) -> Option<PathBuf> {
    if filepath.is_empty() {
        return None;
    }
    let blend = R::data()
        .ok()
        .and_then(|data| data.string("filepath").ok())
        .unwrap_or_default();
    Some(resolve_image_path(&blend, filepath))
}

/// Pixels of a packed, generated or dirty image, as RGBA8 top-down.
pub fn pixel_rgba(image: &R, is_data: bool) -> Result<(u32, u32, Vec<u8>)> {
    let name = image.string("name")?;
    let pixels = image.pixels()?;
    let size = image.array("size")?;
    let width = size.first().copied().unwrap_or(0.0).max(0.0) as u32;
    let height = size.get(1).copied().unwrap_or(0.0).max(0.0) as u32;
    if width == 0 || height == 0 {
        return Err(format!("image '{name}' has no size"));
    }
    let source_channels = image.int("channels")?.max(0) as usize;
    if !matches!(source_channels, 1..=4) {
        return Err(format!(
            "image '{name}' has {source_channels} channels; expected 1 to 4"
        ));
    }
    let count = width as usize * height as usize * source_channels;
    if pixels.len() < count {
        return Err(format!(
            "image '{name}': expected {count} pixel values, got {}",
            pixels.len()
        ));
    }
    let to_srgb =
        !is_data && needs_srgb_encode(image.boolean("is_float")?, &colorspace_name(image)?);
    let transfer = |value: f32| {
        if to_srgb {
            linear_to_srgb(value)
        } else {
            value
        }
    };
    let mut rgba = vec![0_u8; width as usize * height as usize * 4];
    for (index, pixel) in pixels[..count].chunks_exact(source_channels).enumerate() {
        let (red, green, blue, alpha) = match source_channels {
            1 => (pixel[0], pixel[0], pixel[0], 1.0),
            2 => (pixel[0], pixel[0], pixel[0], pixel[1]),
            3 => (pixel[0], pixel[1], pixel[2], 1.0),
            _ => (pixel[0], pixel[1], pixel[2], pixel[3]),
        };
        let x = index % width as usize;
        let y = height as usize - 1 - index / width as usize;
        let index = y * width as usize + x;
        rgba[index * 4] = quantize(transfer(red));
        rgba[index * 4 + 1] = quantize(transfer(green));
        rgba[index * 4 + 2] = quantize(transfer(blue));
        rgba[index * 4 + 3] = quantize(alpha);
    }
    Ok((width, height, rgba))
}

fn needs_srgb_encode(is_float: bool, colorspace: &str) -> bool {
    match colorspace {
        "Non-Color" | "Raw" | "Utility - Raw" => false,
        name if !is_float && name.starts_with("sRGB") => false,
        _ => true,
    }
}

fn linear_to_srgb(value: f32) -> f32 {
    let value = value.clamp(0.0, 1.0);
    if value <= 0.003_130_8 {
        12.92 * value
    } else {
        1.055 * value.powf(1.0 / 2.4) - 0.055
    }
}

fn quantize(value: f32) -> u8 {
    (value.clamp(0.0, 1.0) * 255.0 + 0.5) as u8
}

pub fn encode_png(width: u32, height: u32, rgba: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::new();
    PngEncoder::new_with_quality(&mut out, CompressionType::Default, FilterType::Adaptive)
        .write_image(rgba, width, height, image::ExtendedColorType::Rgba8)
        .map_err(|error| format!("PNG encoding failed: {error}"))?;
    Ok(out)
}

/// Raw `ShaderNodeMapping` inputs directly feeding an image texture's `Vector` socket.
#[derive(Clone, Debug)]
pub struct MappingNode {
    pub location: [f32; 3],
    pub rotation: [f32; 3],
    pub scale: [f32; 3],
}

pub fn read_mapping(node: &R) -> Result<Option<MappingNode>> {
    let inputs = node.ptr("inputs")?;
    let Some(vector) = inputs.named("Vector")? else {
        return Ok(None);
    };
    let links = vector.links()?;
    let Some(link) = links.first().copied() else {
        return Ok(None);
    };
    let mapping = link.ptr("from_socket")?.ptr("node")?;
    if mapping.string("bl_idname")? != "ShaderNodeMapping" {
        return Ok(None);
    }
    let mapping_inputs = mapping.ptr("inputs")?;
    let read3 = |name: &str, default: [f32; 3]| -> Result<[f32; 3]> {
        match mapping_inputs.named(name)? {
            Some(socket) => {
                let v = socket.array("default_value")?;
                if v.len() >= 3 {
                    Ok([v[0], v[1], v[2]])
                } else {
                    Ok(default)
                }
            }
            None => Ok(default),
        }
    };
    Ok(Some(MappingNode {
        location: read3("Location", [0.0, 0.0, 0.0])?,
        rotation: read3("Rotation", [0.0, 0.0, 0.0])?,
        scale: read3("Scale", [1.0, 1.0, 1.0])?,
    }))
}
