//! Principled BSDF materials and direct image textures for glTF.
use super::Document;
use crate::{
    Blend,
    library::Image,
    material::{Link, Material, Node, NodeTree, Socket},
};
use serde_json::{Map, Value, json};
use std::{
    borrow::Cow,
    collections::HashMap,
    io::Read,
    path::{Component, Path},
};

const MAX_IMAGE: usize = 64 << 20;

#[derive(Default)]
struct Cache {
    images: HashMap<u64, Option<usize>>,
}

fn unit(value: f32, fallback: f32) -> f32 {
    if value.is_finite() {
        value.clamp(0.0, 1.0)
    } else {
        fallback
    }
}

fn image_format(bytes: &[u8]) -> Option<&'static str> {
    if bytes.len() >= 33 && bytes.starts_with(b"\x89PNG\r\n\x1a\n") {
        Some("image/png")
    } else if bytes.len() >= 4 && bytes.starts_with(&[0xff, 0xd8, 0xff]) {
        Some("image/jpeg")
    } else {
        None
    }
}

fn image_bytes<'a>(
    blend: &'a Blend<'_>,
    base: Option<&Path>,
    image: &Image,
) -> Option<Cow<'a, [u8]>> {
    if let Some(packed) = image.packed_bytes(blend) {
        return (packed.len() <= MAX_IMAGE).then_some(Cow::Borrowed(packed));
    }
    let base = base?;
    let relative = Path::new(image.path.strip_prefix("//").unwrap_or(&image.path));
    if relative.as_os_str().is_empty()
        || !relative
            .components()
            .all(|c| matches!(c, Component::Normal(_) | Component::CurDir))
    {
        return None;
    }
    let root = base.canonicalize().ok()?;
    let path = root.join(relative).canonicalize().ok()?;
    if !path.starts_with(&root) || !path.is_file() {
        return None;
    }
    let limit = u64::try_from(MAX_IMAGE).ok()?.saturating_add(1);
    let mut bytes = Vec::new();
    std::fs::File::open(path)
        .ok()?
        .take(limit)
        .read_to_end(&mut bytes)
        .ok()?;
    (bytes.len() <= MAX_IMAGE).then_some(Cow::Owned(bytes))
}

fn texture_for(
    doc: &mut Document,
    blend: &Blend<'_>,
    base: Option<&Path>,
    images: &HashMap<u64, Image>,
    cache: &mut Cache,
    old: u64,
) -> crate::Result<Option<usize>> {
    if let Some(&cached) = cache.images.get(&old) {
        return Ok(cached);
    }
    let Some(image) = images.get(&old) else {
        cache.images.insert(old, None);
        return Ok(None);
    };
    let Some(bytes) = image_bytes(blend, base, image) else {
        cache.images.insert(old, None);
        return Ok(None);
    };
    let Some(mime) = image_format(&bytes) else {
        cache.images.insert(old, None);
        return Ok(None);
    };
    let buffer_view = doc.view(&bytes, None)?;
    let mut value = json!({"bufferView": buffer_view, "mimeType": mime});
    if !image.name.is_empty() {
        value["name"] = json!(image.name);
    }
    doc.images.push(value);
    let image_index = doc.images.len() - 1;
    let texture = doc.textures.len();
    doc.textures.push(json!({"source":image_index}));
    cache.images.insert(old, Some(texture));
    Ok(Some(texture))
}

fn incoming<'a>(tree: &'a NodeTree, node: &Node, socket: &Socket) -> Option<&'a Link> {
    tree.links
        .iter()
        .rev()
        .find(|link| !link.muted && link.to_node == node.old && link.to_socket == socket.old)
}

fn link_image(tree: &NodeTree, link: &Link) -> Option<u64> {
    let source = tree.nodes.iter().find(|node| node.old == link.from_node)?;
    if source.idname != "ShaderNodeTexImage" {
        return None;
    }
    let output = source
        .outputs
        .iter()
        .find(|output| output.old == link.from_socket)?;
    if output.identifier != "Color" && output.name != "Color" {
        return None;
    }
    let image = source.image()?.image_old;
    (image != 0).then_some(image)
}

fn linked_image(tree: &NodeTree, node: &Node, socket: &Socket) -> Option<u64> {
    let link = incoming(tree, node, socket)?;
    link_image(tree, link)
}

fn normal_image(tree: &NodeTree, node: &Node) -> Option<(u64, f32)> {
    let socket = node.input("Normal")?;
    let link = incoming(tree, node, socket)?;
    let source = tree
        .nodes
        .iter()
        .find(|candidate| candidate.old == link.from_node)?;
    match source.idname.as_str() {
        "ShaderNodeTexImage" => Some((link_image(tree, link)?, 1.0)),
        "ShaderNodeNormalMap" => {
            let color = source.input("Color")?;
            let image = linked_image(tree, source, color)?;
            let strength = source.input("Strength").map_or(1.0, Socket::float);
            let scale = if strength.is_finite() {
                strength.max(0.0)
            } else {
                1.0
            };
            Some((image, scale))
        }
        _ => None,
    }
}

fn material_value(
    doc: &mut Document,
    blend: &Blend<'_>,
    base: Option<&Path>,
    images: &HashMap<u64, Image>,
    cache: &mut Cache,
    material: &Material,
) -> crate::Result<Value> {
    let tree = material.node_tree();
    let node = tree.and_then(NodeTree::principled);
    let bsdf = node.and_then(Node::principled);
    let (base_color, metallic, roughness, alpha) = match bsdf {
        Some(bsdf) => (bsdf.base_color, bsdf.metallic, bsdf.roughness, bsdf.alpha),
        None => (
            material.base_color,
            material.metallic,
            material.roughness,
            material.base_color[3],
        ),
    };
    let mut color = [
        unit(base_color[0], 0.0),
        unit(base_color[1], 0.0),
        unit(base_color[2], 0.0),
    ];
    let metallic = unit(metallic, 0.0);
    let roughness = unit(roughness, 0.0);
    let alpha_factor = unit(alpha, 1.0);

    let mut pbr = Map::new();
    if let (Some(tree), Some(node)) = (tree, node)
        && let Some(socket) = node.input("Base Color")
        && let Some(old) = linked_image(tree, node, socket)
        && let Some(texture) = texture_for(doc, blend, base, images, cache, old)?
    {
        pbr.insert("baseColorTexture".into(), json!({"index": texture}));
        color = [1.0, 1.0, 1.0];
    }
    pbr.insert(
        "baseColorFactor".into(),
        json!([color[0], color[1], color[2], alpha_factor]),
    );
    pbr.insert("metallicFactor".into(), json!(metallic));
    pbr.insert("roughnessFactor".into(), json!(roughness));

    let mut value = Map::new();
    value.insert("name".into(), json!(material.name));
    value.insert("pbrMetallicRoughness".into(), Value::Object(pbr));

    if let (Some(tree), Some(node)) = (tree, node) {
        if let Some((old, scale)) = normal_image(tree, node)
            && let Some(texture) = texture_for(doc, blend, base, images, cache, old)?
        {
            let mut info = Map::new();
            info.insert("index".into(), json!(texture));
            if (scale - 1.0).abs() > 1e-6 {
                info.insert("scale".into(), json!(scale));
            }
            value.insert("normalTexture".into(), Value::Object(info));
        }
        let alpha_linked = node
            .input("Alpha")
            .is_some_and(|socket| incoming(tree, node, socket).is_some());
        if alpha_factor < 1.0 || alpha_linked {
            value.insert("alphaMode".into(), json!("BLEND"));
        }
    } else if alpha_factor < 1.0 {
        value.insert("alphaMode".into(), json!("BLEND"));
    }
    Ok(Value::Object(value))
}

/// Emit one glTF material per Blender material and return its index by block address.
pub(super) fn materials(
    blend: &Blend<'_>,
    base: Option<&Path>,
    doc: &mut Document,
) -> crate::Result<HashMap<u64, usize>> {
    let images: HashMap<u64, Image> = blend.images().map(|image| (image.old, image)).collect();
    let mut cache = Cache::default();
    let mut out = HashMap::new();
    for material in blend.materials() {
        let index = doc.materials.len();
        let value = material_value(doc, blend, base, &images, &mut cache, &material)?;
        doc.materials.push(value);
        out.insert(material.old, index);
    }
    Ok(out)
}
