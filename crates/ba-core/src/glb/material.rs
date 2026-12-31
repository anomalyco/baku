//! Core glTF metallic-roughness mapping. Only a direct, active-UV image link
//! is representable here. Never export an arbitrary node from a mixed DAG.
use super::Document;
use anyhow::{Context, Result, ensure};
use ba_data_abi::scene_graph::{
    H, Id, MaterialGraph, Scene,
    shader::{Node, Value},
};
use serde_json::{Map, Value as Json, json};
use std::{collections::BTreeMap, io::Write, sync::Arc};

/// A KHR_texture_transform payload: only fields differing from identity are set.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct TextureTransform {
    pub offset: Option<[f32; 2]>,
    pub rotation: Option<f32>,
    pub scale: Option<[f32; 2]>,
}

impl TextureTransform {
    pub fn is_empty(&self) -> bool {
        self.offset.is_none() && self.rotation.is_none() && self.scale.is_none()
    }

    fn to_json(&self) -> Result<Json> {
        ensure!(
            self.offset.is_none_or(|o| o.iter().all(|v| v.is_finite()))
                && self.rotation.is_none_or(f32::is_finite)
                && self.scale.is_none_or(|s| s.iter().all(|v| v.is_finite())),
            "non-finite texture transform"
        );
        let mut map = Map::new();
        if let Some(offset) = self.offset {
            map.insert("offset".into(), json!(offset));
        }
        if let Some(rotation) = self.rotation {
            map.insert("rotation".into(), json!(rotation));
        }
        if let Some(scale) = self.scale {
            map.insert("scale".into(), json!(scale));
        }
        Ok(Json::Object(map))
    }
}

/// glTF 2.0 texture sampler parameters (filter & wrap modes).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct SamplerNote {
    pub mag_filter: Option<u32>,
    pub min_filter: Option<u32>,
    pub wrap_s: u32,
    pub wrap_t: u32,
}

impl Default for SamplerNote {
    fn default() -> Self {
        Self {
            mag_filter: Some(9729), // LINEAR
            min_filter: Some(9987), // LINEAR_MIPMAP_LINEAR
            wrap_s: 10497,          // REPEAT
            wrap_t: 10497,          // REPEAT
        }
    }
}

/// What the authored document knows of one glTF texture: encoded PNG, JPEG, WebP or KTX2
/// bytes, the UV set it reads, optional sampler and optional KHR_texture_transform.
#[derive(Clone, Debug, Default)]
pub struct TextureNote {
    pub bytes: Option<Arc<[u8]>>,
    /// Index of the mesh's TEXCOORD_n set (0 when omitted).
    pub tex_coord: u32,
    pub transform: Option<TextureTransform>,
    pub sampler: Option<SamplerNote>,
    /// Normal map strength/scale.
    pub scale: Option<f32>,
    /// Occlusion strength.
    pub strength: Option<f32>,
}

/// What the authored document knows of a material that the frame does not
/// carry: its name, the images of the inputs a glTF material samples, and the
/// factors and extensions the node graph held.
#[derive(Clone, Debug, Default)]
pub struct MaterialNote {
    pub name: String,
    pub base_color: Option<TextureNote>,
    /// Roughness in green, metallic in blue.
    pub metallic_roughness: Option<TextureNote>,
    /// The tangent-space normal map and its scale/UV set.
    pub normal: Option<TextureNote>,
    /// Ambient occlusion in red.
    pub occlusion: Option<TextureNote>,
    pub emissive: Option<TextureNote>,
    pub base_color_factor: Option<[f32; 4]>,
    pub metallic_factor: Option<f32>,
    pub roughness_factor: Option<f32>,
    pub emissive_factor: Option<[f32; 3]>,
    /// KHR_materials_emissive_strength when greater than 1.
    pub emissive_strength: Option<f32>,
    /// KHR_materials_clearcoat parameters.
    pub clearcoat_factor: Option<f32>,
    pub clearcoat_roughness_factor: Option<f32>,
    pub clearcoat_texture: Option<TextureNote>,
    pub clearcoat_roughness_texture: Option<TextureNote>,
    pub clearcoat_normal_texture: Option<TextureNote>,
    /// KHR_materials_transmission parameters.
    pub transmission_factor: Option<f32>,
    pub transmission_texture: Option<TextureNote>,
    /// KHR_materials_sheen parameters.
    pub sheen_color_factor: Option<[f32; 3]>,
    pub sheen_roughness_factor: Option<f32>,
    pub sheen_color_texture: Option<TextureNote>,
    pub sheen_roughness_texture: Option<TextureNote>,
    /// KHR_materials_unlit
    pub unlit: bool,
    /// KHR_materials_ior
    pub ior: Option<f32>,
    /// KHR_materials_specular
    pub specular_factor: Option<f32>,
    pub specular_color_factor: Option<[f32; 3]>,
    pub specular_texture: Option<TextureNote>,
    pub specular_color_texture: Option<TextureNote>,
    /// KHR_materials_volume
    pub volume_thickness_factor: Option<f32>,
    pub volume_thickness_texture: Option<TextureNote>,
    pub volume_attenuation_distance: Option<f32>,
    pub volume_attenuation_color: Option<[f32; 3]>,
    /// KHR_materials_anisotropy
    pub anisotropy_strength: Option<f32>,
    pub anisotropy_rotation: Option<f32>,
    pub anisotropy_texture: Option<TextureNote>,
    /// KHR_materials_iridescence
    pub iridescence_factor: Option<f32>,
    pub iridescence_ior: Option<f32>,
    pub iridescence_thickness_min: Option<f32>,
    pub iridescence_thickness_max: Option<f32>,
    pub iridescence_texture: Option<TextureNote>,
    pub iridescence_thickness_texture: Option<TextureNote>,
    /// KHR_materials_dispersion
    pub dispersion: Option<f32>,
    pub alpha_mode: Option<String>,
    pub alpha_cutoff: Option<f32>,
    pub double_sided: Option<bool>,
    pub extras: Option<Json>,
}

impl MaterialNote {
    pub fn textured(&self) -> bool {
        [
            &self.base_color,
            &self.metallic_roughness,
            &self.normal,
            &self.occlusion,
            &self.emissive,
            &self.clearcoat_texture,
            &self.clearcoat_roughness_texture,
            &self.clearcoat_normal_texture,
            &self.transmission_texture,
            &self.sheen_color_texture,
            &self.sheen_roughness_texture,
            &self.specular_texture,
            &self.specular_color_texture,
            &self.volume_thickness_texture,
            &self.anisotropy_texture,
            &self.iridescence_texture,
            &self.iridescence_thickness_texture,
        ]
        .into_iter()
        .flatten()
        .any(|texture| texture.bytes.is_some())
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
        || matches!(node.params.get("colorspace"),Some(Value::Str(s) | Value::Enum(s)) if s!="sRGB")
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
                            ba_data_abi::scene_graph::wire::slab_hash(13, 1, 1, bytes.len() as u64, bytes),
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

    fn detect_mime(bytes: &[u8]) -> Option<&'static str> {
        if bytes.starts_with(b"\x89PNG\r\n\x1a\n") {
            Some("image/png")
        } else if bytes.starts_with(b"\xff\xd8\xff") {
            Some("image/jpeg")
        } else if bytes.len() >= 12 && &bytes[0..4] == b"RIFF" && &bytes[8..12] == b"WEBP" {
            Some("image/webp")
        } else if bytes.starts_with(b"\xABKTX 20\xBB\r\n\x1A\n") {
            Some("image/ktx2")
        } else {
            None
        }
    }

    /// A noted image, written once however many materials sample it.
    fn noted_image(&mut self, bytes: &[u8]) -> Result<Option<(usize, &'static str)>> {
        let Some(mime) = Self::detect_mime(bytes) else {
            return Ok(None);
        };
        let hash = *blake3::hash(bytes).as_bytes();
        if let Some(&i) = self.image_ids.get(&hash) {
            return Ok(Some((i, mime)));
        }
        let index = self.embed(bytes, mime)?;
        self.image_ids.insert(hash, index);
        Ok(Some((index, mime)))
    }

    fn sampler_index(&mut self, sampler: SamplerNote) -> usize {
        if let Some(&idx) = self.sampler_ids.get(&sampler) {
            return idx;
        }
        let mut obj = Map::new();
        if let Some(mag) = sampler.mag_filter {
            obj.insert("magFilter".into(), json!(mag));
        }
        if let Some(min) = sampler.min_filter {
            obj.insert("minFilter".into(), json!(min));
        }
        obj.insert("wrapS".into(), json!(sampler.wrap_s));
        obj.insert("wrapT".into(), json!(sampler.wrap_t));
        let idx = self.samplers.len();
        self.samplers.push(Json::Object(obj));
        self.sampler_ids.insert(sampler, idx);
        idx
    }

    pub(super) fn texture_for(&mut self, image_idx: usize, mime: &str, sampler: Option<SamplerNote>) -> usize {
        let sampler_idx = sampler.map(|s| self.sampler_index(s));
        let key = (image_idx, sampler_idx);
        if let Some(&tex_idx) = self.texture_ids.get(&key) {
            return tex_idx;
        }
        let mut tex = Map::new();
        match mime {
            "image/webp" => {
                tex.insert(
                    "extensions".into(),
                    json!({"EXT_texture_webp": {"source": image_idx}}),
                );
                self.extensions_used.insert("EXT_texture_webp".into());
            }
            "image/ktx2" => {
                tex.insert(
                    "extensions".into(),
                    json!({"KHR_texture_basisu": {"source": image_idx}}),
                );
                self.extensions_used.insert("KHR_texture_basisu".into());
            }
            _ => {
                tex.insert("source".into(), json!(image_idx));
            }
        }
        if let Some(s) = sampler_idx {
            tex.insert("sampler".into(), json!(s));
        }
        let tex_idx = self.textures.len();
        self.textures.push(Json::Object(tex));
        self.texture_ids.insert(key, tex_idx);
        tex_idx
    }

    fn texture_info(&mut self, note: &TextureNote) -> Result<Option<Json>> {
        let Some(bytes) = &note.bytes else {
            return Ok(None);
        };
        let Some((image_idx, mime)) = self.noted_image(bytes)? else {
            return Ok(None);
        };
        let index = self.texture_for(image_idx, mime, note.sampler);
        let mut info = json!({"index": index});
        if note.tex_coord != 0 {
            info["texCoord"] = json!(note.tex_coord);
        }
        if let Some(transform) = &note.transform
            && !transform.is_empty()
        {
            info["extensions"] = json!({
                "KHR_texture_transform": transform.to_json()?
            });
            self.extensions_used.insert("KHR_texture_transform".into());
        }
        Ok(Some(info))
    }

    pub(super) fn material(&mut self, scene: &Scene, id: Id, uv: bool) -> Result<usize> {
        let graph = scene.materials.get(&id).context("missing GLB material")?;
        let surface = input(graph, 0, "surface");
        let graph_image = surface.and_then(|(src, _, _)| base_image(graph, src));
        let note = self.notes.get(&id).cloned().unwrap_or_default();
        let has_texture = graph_image.is_some() || note.textured();
        let binding = (id, uv && has_texture);
        if let Some(&i) = self.bindings.get(&binding) {
            return Ok(i);
        }
        let param = |key: &str| surface.and_then(|(_, n, _)| n.params.get(key));
        let scalar = |key: &str, default: f32| match param(key) {
            Some(Value::F32(v)) => *v,
            _ => default,
        };
        let mut color = match note.base_color_factor {
            Some(factor) => [factor[0], factor[1], factor[2]],
            None => match param("base_color").or_else(|| param("color")) {
                Some(Value::F3(rgb)) => *rgb,
                _ => [0.8; 3],
            },
        };
        let alpha = note
            .base_color_factor
            .map(|factor| factor[3])
            .unwrap_or_else(|| scalar("alpha", 1.));
        let pure_emission = surface.is_some_and(|(_, n, _)| n.ty == "emission");
        if pure_emission && note.base_color_factor.is_none() {
            color = [0.; 3];
        }
        let metallic = note
            .metallic_factor
            .unwrap_or_else(|| scalar("metallic", 0.));
        let roughness = note
            .roughness_factor
            .unwrap_or_else(|| scalar("roughness", 0.5));
        ensure!(
            color
                .into_iter()
                .chain([alpha, metallic, roughness])
                .all(f32::is_finite),
            "non-finite PBR parameter"
        );
        let unit = |v: f32| v.clamp(0., 1.);
        let mut pbr = json!({
            "metallicFactor": unit(metallic),
            "roughnessFactor": unit(roughness),
        });
        let mut linked_alpha = false;
        if uv {
            let mut wrote_base = false;
            if let Some(texture) = &note.base_color
                && texture.bytes.is_some()
                && let Some(info) = self.texture_info(texture)?
            {
                pbr["baseColorTexture"] = info;
                if note.base_color_factor.is_none() {
                    color = [1.; 3];
                }
                wrote_base = true;
            }
            if !wrote_base
                && let Some((hash, uses_alpha)) = graph_image
                && let Some(index) = self.image(scene, hash)?
            {
                let tex_idx = self.texture_for(index, "image/png", None);
                pbr["baseColorTexture"] = json!({"index": tex_idx});
                color = [1.; 3];
                linked_alpha = uses_alpha;
            }
        }
        let [r, g, b] = color.map(unit);
        pbr["baseColorFactor"] = json!([r, g, b, unit(alpha)]);
        let mut material = json!({
            "pbrMetallicRoughness": pbr,
            "doubleSided": note.double_sided.unwrap_or(true),
        });
        if let Some(mode) = &note.alpha_mode {
            material["alphaMode"] = json!(mode);
            if let Some(cutoff) = note.alpha_cutoff {
                ensure!(cutoff.is_finite(), "non-finite alpha cutoff");
                material["alphaCutoff"] = json!(cutoff);
            }
        } else if alpha < 1. || linked_alpha {
            material["alphaMode"] = json!("BLEND");
        }

        // Emissive radiance: authored notes carry the final factor and strength;
        // a standalone graph is read from its BSG1 parameters.
        let mut extension_strength: Option<f32> = None;
        let mut emissive_factor: Option<[f32; 3]> = None;
        if note.emissive_factor.is_some()
            || note.emissive_strength.is_some()
            || note.emissive.is_some()
        {
            let factor = note.emissive_factor.unwrap_or([0.; 3]);
            let strength = note.emissive_strength.unwrap_or(1.0);
            ensure!(
                factor.iter().all(|v| v.is_finite()) && strength.is_finite(),
                "non-finite emission"
            );
            if factor.iter().any(|v| *v > 0.) {
                emissive_factor = Some(factor.map(unit));
            }
            if strength > 1.0 {
                extension_strength = Some(strength);
            }
            if uv
                && let Some(texture) = &note.emissive
                && texture.bytes.is_some()
                && let Some(info) = self.texture_info(texture)?
            {
                material["emissiveTexture"] = info;
                if emissive_factor.is_none() {
                    emissive_factor = Some([1.; 3]);
                }
            }
        } else {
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
                    emissive_factor = Some(radiance.map(|v| (v / peak) as f32));
                    if peak > 1. {
                        extension_strength = Some(peak as f32);
                    }
                }
            }
        }
        if let Some(factor) = emissive_factor {
            material["emissiveFactor"] = json!(factor);
        }
        if let Some(strength) = extension_strength {
            let extensions = material
                .as_object_mut()
                .expect("material object")
                .entry("extensions")
                .or_insert_with(|| json!({}));
            extensions["KHR_materials_emissive_strength"] =
                json!({"emissiveStrength": strength});
            self.extensions_used
                .insert("KHR_materials_emissive_strength".into());
        }
        // KHR_materials_clearcoat
        let clearcoat_factor = note.clearcoat_factor.or_else(|| {
            let w = scalar("coat_weight", 0.0);
            (w > 0.0).then_some(w)
        });
        let clearcoat_roughness = note
            .clearcoat_roughness_factor
            .unwrap_or_else(|| scalar("coat_roughness", 0.03));
        let clearcoat_tex = if uv {
            note.clearcoat_texture
                .as_ref()
                .filter(|t| t.bytes.is_some())
                .map(|t| self.texture_info(t))
                .transpose()?
                .flatten()
        } else {
            None
        };
        let clearcoat_rough_tex = if uv {
            note.clearcoat_roughness_texture
                .as_ref()
                .filter(|t| t.bytes.is_some())
                .map(|t| self.texture_info(t))
                .transpose()?
                .flatten()
        } else {
            None
        };
        let clearcoat_norm_tex = if uv {
            note.clearcoat_normal_texture
                .as_ref()
                .filter(|t| t.bytes.is_some())
                .map(|t| -> Result<Option<Json>> {
                    let Some(mut info) = self.texture_info(t)? else {
                        return Ok(None);
                    };
                    if let Some(scale) = t.scale {
                        ensure!(scale.is_finite(), "non-finite clearcoat normal scale");
                        info["scale"] = json!(scale);
                    }
                    Ok(Some(info))
                })
                .transpose()?
                .flatten()
        } else {
            None
        };
        if clearcoat_factor.is_some_and(|v| v > 0.0) || clearcoat_tex.is_some() {
            let factor = clearcoat_factor.unwrap_or(1.0);
            ensure!(
                factor.is_finite() && clearcoat_roughness.is_finite(),
                "non-finite clearcoat parameter"
            );
            let mut ext = json!({
                "clearcoatFactor": unit(factor),
                "clearcoatRoughnessFactor": unit(clearcoat_roughness),
            });
            if let Some(info) = clearcoat_tex {
                ext["clearcoatTexture"] = info;
            }
            if let Some(info) = clearcoat_rough_tex {
                ext["clearcoatRoughnessTexture"] = info;
            }
            if let Some(info) = clearcoat_norm_tex {
                ext["clearcoatNormalTexture"] = info;
            }
            let extensions = material
                .as_object_mut()
                .expect("material object")
                .entry("extensions")
                .or_insert_with(|| json!({}));
            extensions["KHR_materials_clearcoat"] = ext;
            self.extensions_used.insert("KHR_materials_clearcoat".into());
        }

        // KHR_materials_transmission
        let transmission_factor = note.transmission_factor.or_else(|| {
            let t = scalar("transmission", 0.0);
            (t > 0.0).then_some(t)
        });
        let transmission_tex = if uv {
            note.transmission_texture
                .as_ref()
                .filter(|t| t.bytes.is_some())
                .map(|t| self.texture_info(t))
                .transpose()?
                .flatten()
        } else {
            None
        };
        if transmission_factor.is_some_and(|v| v > 0.0) || transmission_tex.is_some() {
            let factor = transmission_factor.unwrap_or(1.0);
            ensure!(factor.is_finite(), "non-finite transmission parameter");
            let mut ext = json!({
                "transmissionFactor": unit(factor),
            });
            if let Some(info) = transmission_tex {
                ext["transmissionTexture"] = info;
            }
            let extensions = material
                .as_object_mut()
                .expect("material object")
                .entry("extensions")
                .or_insert_with(|| json!({}));
            extensions["KHR_materials_transmission"] = ext;
            self.extensions_used
                .insert("KHR_materials_transmission".into());
        }

        // KHR_materials_sheen
        let sheen_color = note.sheen_color_factor.or_else(|| {
            let w = scalar("sheen_weight", 0.0);
            if w > 0.0 {
                let tint = match param("sheen_tint") {
                    Some(Value::F3(rgb)) => *rgb,
                    _ => [1.0, 1.0, 1.0],
                };
                Some([tint[0] * w, tint[1] * w, tint[2] * w])
            } else {
                None
            }
        });
        let sheen_roughness = note
            .sheen_roughness_factor
            .unwrap_or_else(|| scalar("sheen_roughness", 0.5));
        let sheen_color_tex = if uv {
            note.sheen_color_texture
                .as_ref()
                .filter(|t| t.bytes.is_some())
                .map(|t| self.texture_info(t))
                .transpose()?
                .flatten()
        } else {
            None
        };
        let sheen_rough_tex = if uv {
            note.sheen_roughness_texture
                .as_ref()
                .filter(|t| t.bytes.is_some())
                .map(|t| self.texture_info(t))
                .transpose()?
                .flatten()
        } else {
            None
        };
        if sheen_color.is_some_and(|c| c.iter().any(|&v| v > 0.0)) || sheen_color_tex.is_some() {
            let color = sheen_color.unwrap_or([1.0, 1.0, 1.0]);
            ensure!(
                color.iter().all(|v| v.is_finite()) && sheen_roughness.is_finite(),
                "non-finite sheen parameter"
            );
            let mut ext = json!({
                "sheenColorFactor": color.map(unit),
                "sheenRoughnessFactor": unit(sheen_roughness),
            });
            if let Some(info) = sheen_color_tex {
                ext["sheenColorTexture"] = info;
            }
            if let Some(info) = sheen_rough_tex {
                ext["sheenRoughnessTexture"] = info;
            }
            let extensions = material
                .as_object_mut()
                .expect("material object")
                .entry("extensions")
                .or_insert_with(|| json!({}));
            extensions["KHR_materials_sheen"] = ext;
            self.extensions_used.insert("KHR_materials_sheen".into());
        }

        // KHR_materials_unlit
        if note.unlit {
            let extensions = material
                .as_object_mut()
                .expect("material object")
                .entry("extensions")
                .or_insert_with(|| json!({}));
            extensions["KHR_materials_unlit"] = json!({});
            self.extensions_used.insert("KHR_materials_unlit".into());
        }

        // KHR_materials_ior
        if let Some(ior) = note.ior
            && ior.is_finite()
            && (ior - 1.5).abs() > 1e-4
        {
            let extensions = material
                .as_object_mut()
                .expect("material object")
                .entry("extensions")
                .or_insert_with(|| json!({}));
            extensions["KHR_materials_ior"] = json!({"ior": ior.max(1.0)});
            self.extensions_used.insert("KHR_materials_ior".into());
        }

        // KHR_materials_specular
        let spec_tex = if uv {
            note.specular_texture
                .as_ref()
                .filter(|t| t.bytes.is_some())
                .map(|t| self.texture_info(t))
                .transpose()?
                .flatten()
        } else {
            None
        };
        let spec_col_tex = if uv {
            note.specular_color_texture
                .as_ref()
                .filter(|t| t.bytes.is_some())
                .map(|t| self.texture_info(t))
                .transpose()?
                .flatten()
        } else {
            None
        };
        let has_specular = note
            .specular_factor
            .is_some_and(|v| v.is_finite() && (v - 1.0).abs() > 1e-4)
            || note
                .specular_color_factor
                .is_some_and(|c| c.iter().any(|&v| (v - 1.0).abs() > 1e-4))
            || spec_tex.is_some()
            || spec_col_tex.is_some();
        if has_specular {
            let mut ext = Map::new();
            if let Some(f) = note.specular_factor
                && f.is_finite()
                && (f - 1.0).abs() > 1e-4
            {
                ext.insert("specularFactor".into(), json!(unit(f)));
            }
            if let Some(c) = note.specular_color_factor
                && c.iter().all(|v| v.is_finite())
                && c.iter().any(|&v| (v - 1.0).abs() > 1e-4)
            {
                ext.insert("specularColorFactor".into(), json!(c.map(|v| v.max(0.0))));
            }
            if let Some(info) = spec_tex {
                ext.insert("specularTexture".into(), info);
            }
            if let Some(info) = spec_col_tex {
                ext.insert("specularColorTexture".into(), info);
            }
            if !ext.is_empty() {
                let extensions = material
                    .as_object_mut()
                    .expect("material object")
                    .entry("extensions")
                    .or_insert_with(|| json!({}));
                extensions["KHR_materials_specular"] = Json::Object(ext);
                self.extensions_used.insert("KHR_materials_specular".into());
            }
        }

        // KHR_materials_volume
        let vol_thick_tex = if uv {
            note.volume_thickness_texture
                .as_ref()
                .filter(|t| t.bytes.is_some())
                .map(|t| self.texture_info(t))
                .transpose()?
                .flatten()
        } else {
            None
        };
        let has_volume = note.volume_thickness_factor.is_some_and(|v| v > 0.0)
            || vol_thick_tex.is_some()
            || note.volume_attenuation_distance.is_some_and(|v| v.is_finite() && v > 0.0)
            || note
                .volume_attenuation_color
                .is_some_and(|c| c.iter().any(|&v| (v - 1.0).abs() > 1e-4));
        if has_volume {
            let mut ext = Map::new();
            if let Some(t) = note.volume_thickness_factor
                && t.is_finite()
                && t > 0.0
            {
                ext.insert("thicknessFactor".into(), json!(t));
            }
            if let Some(info) = vol_thick_tex {
                ext.insert("thicknessTexture".into(), info);
            }
            if let Some(d) = note.volume_attenuation_distance
                && d.is_finite()
                && d > 0.0
            {
                ext.insert("attenuationDistance".into(), json!(d));
            }
            if let Some(c) = note.volume_attenuation_color
                && c.iter().all(|v| v.is_finite())
                && c.iter().any(|&v| (v - 1.0).abs() > 1e-4)
            {
                ext.insert("attenuationColor".into(), json!(c.map(unit)));
            }
            if !ext.is_empty() {
                let extensions = material
                    .as_object_mut()
                    .expect("material object")
                    .entry("extensions")
                    .or_insert_with(|| json!({}));
                extensions["KHR_materials_volume"] = Json::Object(ext);
                self.extensions_used.insert("KHR_materials_volume".into());
            }
        }

        // KHR_materials_anisotropy
        let aniso_tex = if uv {
            note.anisotropy_texture
                .as_ref()
                .filter(|t| t.bytes.is_some())
                .map(|t| self.texture_info(t))
                .transpose()?
                .flatten()
        } else {
            None
        };
        if note.anisotropy_strength.is_some_and(|v| v > 0.0) || aniso_tex.is_some() {
            let mut ext = Map::new();
            if let Some(s) = note.anisotropy_strength
                && s.is_finite()
            {
                ext.insert("anisotropyStrength".into(), json!(unit(s)));
            }
            if let Some(r) = note.anisotropy_rotation
                && r.is_finite()
                && r != 0.0
            {
                ext.insert("anisotropyRotation".into(), json!(r));
            }
            if let Some(info) = aniso_tex {
                ext.insert("anisotropyTexture".into(), info);
            }
            let extensions = material
                .as_object_mut()
                .expect("material object")
                .entry("extensions")
                .or_insert_with(|| json!({}));
            extensions["KHR_materials_anisotropy"] = Json::Object(ext);
            self.extensions_used
                .insert("KHR_materials_anisotropy".into());
        }

        // KHR_materials_iridescence
        let irid_tex = if uv {
            note.iridescence_texture
                .as_ref()
                .filter(|t| t.bytes.is_some())
                .map(|t| self.texture_info(t))
                .transpose()?
                .flatten()
        } else {
            None
        };
        let irid_thick_tex = if uv {
            note.iridescence_thickness_texture
                .as_ref()
                .filter(|t| t.bytes.is_some())
                .map(|t| self.texture_info(t))
                .transpose()?
                .flatten()
        } else {
            None
        };
        if note.iridescence_factor.is_some_and(|v| v > 0.0) || irid_tex.is_some() {
            let mut ext = Map::new();
            if let Some(f) = note.iridescence_factor
                && f.is_finite()
            {
                ext.insert("iridescenceFactor".into(), json!(unit(f)));
            }
            if let Some(ior) = note.iridescence_ior
                && ior.is_finite()
            {
                ext.insert("iridescenceIor".into(), json!(ior.max(1.0)));
            }
            if let Some(min) = note.iridescence_thickness_min
                && min.is_finite()
            {
                ext.insert("iridescenceThicknessMinimum".into(), json!(min.max(0.0)));
            }
            if let Some(max) = note.iridescence_thickness_max
                && max.is_finite()
            {
                ext.insert("iridescenceThicknessMaximum".into(), json!(max.max(0.0)));
            }
            if let Some(info) = irid_tex {
                ext.insert("iridescenceTexture".into(), info);
            }
            if let Some(info) = irid_thick_tex {
                ext.insert("iridescenceThicknessTexture".into(), info);
            }
            let extensions = material
                .as_object_mut()
                .expect("material object")
                .entry("extensions")
                .or_insert_with(|| json!({}));
            extensions["KHR_materials_iridescence"] = Json::Object(ext);
            self.extensions_used
                .insert("KHR_materials_iridescence".into());
        }

        // KHR_materials_dispersion
        if let Some(disp) = note.dispersion
            && disp.is_finite()
            && disp > 0.0
        {
            let extensions = material
                .as_object_mut()
                .expect("material object")
                .entry("extensions")
                .or_insert_with(|| json!({}));
            extensions["KHR_materials_dispersion"] = json!({"dispersion": disp});
            self.extensions_used
                .insert("KHR_materials_dispersion".into());
        }

        if !note.name.is_empty() {
            material["name"] = json!(note.name);
        }
        if let Some(extras) = &note.extras {
            material["extras"] = extras.clone();
        }
        if uv {
            if let Some(texture) = &note.metallic_roughness
                && texture.bytes.is_some()
                && let Some(info) = self.texture_info(texture)?
            {
                let pbr = &mut material["pbrMetallicRoughness"];
                pbr["metallicRoughnessTexture"] = info;
                if note.metallic_factor.is_none() {
                    pbr["metallicFactor"] = json!(1.0);
                }
                if note.roughness_factor.is_none() {
                    pbr["roughnessFactor"] = json!(1.0);
                }
            }
            if let Some(texture) = &note.normal
                && texture.bytes.is_some()
                && let Some(mut info) = self.texture_info(texture)?
            {
                let scale = texture.scale.unwrap_or(1.0);
                ensure!(scale.is_finite(), "non-finite normal scale");
                info["scale"] = json!(scale);
                material["normalTexture"] = info;
            }
            if let Some(texture) = &note.occlusion
                && texture.bytes.is_some()
                && let Some(mut info) = self.texture_info(texture)?
            {
                if let Some(strength) = texture.strength {
                    ensure!(strength.is_finite(), "non-finite occlusion strength");
                    info["strength"] = json!(strength);
                }
                material["occlusionTexture"] = info;
            }
        }
        let index = self.materials.len();
        self.materials.push(material);
        self.bindings.insert(binding, index);
        Ok(index)
    }
}
