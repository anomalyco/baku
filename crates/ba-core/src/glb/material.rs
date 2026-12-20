//! Core glTF metallic-roughness mapping. Only a direct, active-UV image link
//! is representable here. Never export an arbitrary node from a mixed DAG.
use super::Document;
use anyhow::{Context, Result, ensure};
use ba_scene_graph::{
    H, Id, MaterialGraph, Scene,
    shader::{Node, Value},
};
use serde_json::json;
use std::io::Write;

fn input<'a>(
    graph: &'a MaterialGraph,
    dst: u32,
    inlet: &str,
) -> Option<(u32, &'a Node, &'static str)> {
    let link = graph
        .links
        .iter()
        .find(|l| l.dst == dst && l.inlet == inlet)?;
    Some((link.src, graph.nodes.get(&link.src)?, link.out))
}

fn base_image(graph: &MaterialGraph, id: u32) -> Option<H> {
    let (src, node, "color") = input(graph, id, "base_color")? else {
        return None;
    };
    if node.ty != "image_texture"
        || matches!(node.params.get("projection"),Some(Value::Enum(s)) if s!="flat")
        || matches!(node.params.get("colorspace"),Some(Value::Enum(s)) if s!="sRGB")
        || matches!(node.params.get("extension"),Some(Value::Enum(s)) if s!="periodic")
    {
        return None;
    }
    if let Some((_, coords, output)) = input(graph, src, "vector")
        && (coords.ty != "texture_coordinate" || output != "UV")
    {
        return None;
    }
    match node.params.get("filename")? {
        Value::Asset(hash) => Some(*hash),
        _ => None,
    }
}

impl Document {
    fn image(&mut self, scene: &Scene, hash: H) -> Result<Option<usize>> {
        let id: Id = hash[..16].try_into()?;
        if let Some(&i) = self.image_ids.get(&id) {
            return Ok(Some(i));
        }
        let Some(bytes) = scene.assets.0.get(&id) else {
            return Ok(None);
        };
        let mime = if bytes.starts_with(b"\x89PNG\r\n\x1a\n") {
            "image/png"
        } else if bytes.starts_with(b"\xff\xd8\xff") {
            "image/jpeg"
        } else {
            return Ok(None);
        };
        let view = self.view(bytes.len(), None)?;
        self.bin.write_all(bytes)?;
        self.bin
            .write_all(&[0; 3][..bytes.len().next_multiple_of(4) - bytes.len()])?;
        let index = self.images.len();
        self.images.push(json!({"bufferView":view,"mimeType":mime}));
        self.image_ids.insert(id, index);
        Ok(Some(index))
    }

    pub(super) fn material(&mut self, scene: &Scene, id: Id, uv: bool) -> Result<usize> {
        let graph = scene.materials.get(&id).context("missing GLB material")?;
        let surface = input(graph, 0, "surface");
        let image = surface.and_then(|(src, _, _)| base_image(graph, src));
        let binding = (id, uv && image.is_some());
        if let Some(&i) = self.bindings.get(&binding) {
            return Ok(i);
        }
        let param = |key: &str| surface.and_then(|(_, n, _)| n.params.get(key));
        let scalar = |key: &str, default: f32| match param(key) {
            Some(Value::F32(v)) => *v,
            _ => default,
        };
        let mut color = match param("base_color").or_else(|| param("color")) {
            Some(Value::F3(rgb)) => *rgb,
            _ => [0.8; 3],
        };
        let alpha = scalar("alpha", 1.);
        let metallic = scalar("metallic", 0.);
        let roughness = scalar("roughness", 0.5);
        ensure!(
            color
                .into_iter()
                .chain([alpha, metallic, roughness])
                .all(f32::is_finite),
            "non-finite PBR parameter"
        );
        let unit = |v: f32| v.clamp(0., 1.);
        let mut pbr = json!({"metallicFactor":unit(metallic),"roughnessFactor":unit(roughness)});
        if uv
            && let Some(hash) = image
            && let Some(index) = self.image(scene, hash)?
        {
            pbr["baseColorTexture"] = json!({"index":index});
            color = [1.; 3];
        }
        let [r, g, b] = color.map(unit);
        pbr["baseColorFactor"] = json!([r, g, b, unit(alpha)]);
        let mut material = json!({"pbrMetallicRoughness":pbr,"doubleSided":true});
        if alpha < 1. {
            material["alphaMode"] = json!("BLEND");
        }
        if let Some(Value::F3(rgb)) = param("emission_color") {
            let strength = scalar("emission_strength", 0.);
            ensure!(
                strength.is_finite() && rgb.iter().all(|v| v.is_finite()),
                "non-finite emission"
            );
            if strength > 0. {
                material["emissiveFactor"] = json!(rgb.map(|v| unit(v * strength)));
            }
        }
        let index = self.materials.len();
        self.materials.push(material);
        self.bindings.insert(binding, index);
        Ok(index)
    }
}
