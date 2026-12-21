//! Core glTF metallic-roughness mapping. Only a direct, active-UV image link
//! is representable here. Never export an arbitrary node from a mixed DAG.
use super::Document;
use anyhow::{Context, Result, ensure};
use ba_scene_graph::{
    H, Id, MaterialGraph, Scene,
    shader::{Node, Value},
};
use serde_json::json;
use std::{collections::BTreeMap, io::Write, sync::Arc};

/// What the authored document knows of a material that the frame does not
/// carry: its name, and the images of the inputs a glTF material samples.
/// Images are encoded PNG or JPEG files.
#[derive(Clone, Debug, Default)]
pub struct MaterialNote {
    pub name: String,
    /// Roughness in green, metallic in blue.
    pub metallic_roughness: Option<Arc<[u8]>>,
    /// The tangent-space normal map and its scale.
    pub normal: Option<(Arc<[u8]>, f32)>,
    pub emissive: Option<Arc<[u8]>>,
}

impl MaterialNote {
    fn textured(&self) -> bool {
        self.metallic_roughness.is_some() || self.normal.is_some() || self.emissive.is_some()
    }
}

/// Notes by the material's id in the frame.
pub type MaterialNotes = BTreeMap<Id, MaterialNote>;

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

fn base_image(graph: &MaterialGraph, id: u32) -> Option<(H, bool)> {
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
        Value::Asset(hash) => Some((
            *hash,
            matches!(input(graph,id,"alpha"),Some((other,_,"alpha")) if other==src),
        )),
        _ => None,
    }
}

impl Document {
    fn image(&mut self, scene: &Scene, hash: H) -> Result<Option<usize>> {
        if let Some(&i) = self.image_ids.get(&hash) {
            return Ok(Some(i));
        }
        // Asset IDs need not be derived from their slab hashes. A rebuilt
        // scene already has bytes by hash; index a raw Scene just once.
        let bytes = if let Some(bytes) = scene.resources.bytes(hash) {
            bytes
        } else {
            let index = self.assets.get_or_insert_with(|| {
                scene
                    .assets
                    .0
                    .iter()
                    .map(|(&id, bytes)| {
                        (
                            ba_scene_graph::wire::slab_hash(13, 1, 1, bytes.len() as u64, bytes),
                            id,
                        )
                    })
                    .collect()
            });
            let id = index.get(&hash).context("missing GLB image asset")?;
            &scene.assets.0[id]
        };
        let mime = if bytes.starts_with(b"\x89PNG\r\n\x1a\n") {
            "image/png"
        } else if bytes.starts_with(b"\xff\xd8\xff") {
            "image/jpeg"
        } else {
            return Ok(None);
        };
        let index = self.embed(bytes, mime)?;
        self.image_ids.insert(hash, index);
        Ok(Some(index))
    }

    fn embed(&mut self, bytes: &[u8], mime: &str) -> Result<usize> {
        let view = self.view(bytes.len(), None)?;
        self.bin.write_all(bytes)?;
        self.bin
            .write_all(&[0; 3][..bytes.len().next_multiple_of(4) - bytes.len()])?;
        self.images.push(json!({"bufferView":view,"mimeType":mime}));
        Ok(self.images.len() - 1)
    }

    /// A noted image, written once however many materials sample it.
    fn noted_image(&mut self, bytes: &[u8]) -> Result<Option<usize>> {
        let hash = *blake3::hash(bytes).as_bytes();
        if let Some(&i) = self.image_ids.get(&hash) {
            return Ok(Some(i));
        }
        let mime = if bytes.starts_with(b"\x89PNG\r\n\x1a\n") {
            "image/png"
        } else if bytes.starts_with(b"\xff\xd8\xff") {
            "image/jpeg"
        } else {
            return Ok(None);
        };
        let index = self.embed(bytes, mime)?;
        self.image_ids.insert(hash, index);
        Ok(Some(index))
    }

    pub(super) fn material(&mut self, scene: &Scene, id: Id, uv: bool) -> Result<usize> {
        let graph = scene.materials.get(&id).context("missing GLB material")?;
        let surface = input(graph, 0, "surface");
        let image = surface.and_then(|(src, _, _)| base_image(graph, src));
        let note = self.notes.get(&id).cloned().unwrap_or_default();
        let binding = (id, uv && (image.is_some() || note.textured()));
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
        let pure_emission = surface.is_some_and(|(_, n, _)| n.ty == "emission");
        if pure_emission {
            color = [0.; 3];
        }
        let alpha = scalar("alpha", 1.);
        let mut linked_alpha = false;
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
            && let Some((hash, uses_alpha)) = image
            && let Some(index) = self.image(scene, hash)?
        {
            pbr["baseColorTexture"] = json!({"index":index});
            color = [1.; 3];
            linked_alpha = uses_alpha;
        }
        let [r, g, b] = color.map(unit);
        pbr["baseColorFactor"] = json!([r, g, b, unit(alpha)]);
        let mut material = json!({"pbrMetallicRoughness":pbr,"doubleSided":true});
        if alpha < 1. || linked_alpha {
            material["alphaMode"] = json!("BLEND");
        }
        let (emission, strength) = if pure_emission {
            (param("color"), scalar("strength", 1.))
        } else {
            (param("emission_color"), scalar("emission_strength", 0.))
        };
        if let Some(Value::F3(rgb)) = emission {
            ensure!(
                strength.is_finite() && rgb.iter().all(|v| v.is_finite()),
                "non-finite emission"
            );
            if strength > 0. {
                let radiance = rgb.map(|v| f64::from(v.max(0.)) * f64::from(strength));
                let peak = radiance.into_iter().fold(1., f64::max);
                material["emissiveFactor"] = json!(radiance.map(|v| v / peak));
                if peak > 1. {
                    material["extensions"] =
                        json!({"KHR_materials_emissive_strength":{"emissiveStrength":peak}});
                }
            }
        }
        if !note.name.is_empty() {
            material["name"] = json!(note.name);
        }
        if uv {
            if let Some(bytes) = &note.metallic_roughness
                && let Some(index) = self.noted_image(bytes)?
            {
                // The image holds the values: the factors only scale it.
                let pbr = &mut material["pbrMetallicRoughness"];
                pbr["metallicRoughnessTexture"] = json!({"index":index});
                pbr["metallicFactor"] = json!(1.0);
                pbr["roughnessFactor"] = json!(1.0);
            }
            if let Some((bytes, scale)) = &note.normal
                && let Some(index) = self.noted_image(bytes)?
            {
                ensure!(scale.is_finite(), "non-finite normal scale");
                material["normalTexture"] = json!({"index":index,"scale":scale});
            }
            if let Some(bytes) = &note.emissive
                && strength > 0.
                && let Some(index) = self.noted_image(bytes)?
            {
                material["emissiveTexture"] = json!({"index":index});
                material["emissiveFactor"] = json!(vec![strength.min(1.); 3]);
                if strength > 1. {
                    material["extensions"] =
                        json!({"KHR_materials_emissive_strength":{"emissiveStrength":strength}});
                } else if let Some(object) = material.as_object_mut() {
                    object.remove("extensions");
                }
            }
        }
        let index = self.materials.len();
        self.materials.push(material);
        self.bindings.insert(binding, index);
        Ok(index)
    }
}
