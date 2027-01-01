//! glTF 2.0: read a .glb or .gltf into a [`Model`], measure a written file,
//! resize its textures, and split a GLB into .gltf + .bin.
use super::{
    ktx2,
    model::{
        BoneMotion, Camera, Empty, Joint, Light, LightKind, Material, Mesh, Model, MorphMotion,
        MorphTarget, Motion, Projection, Skin, Target, Texture, UvTransform, rows, y_up_to_z_up,
    },
};
use ba_imaging::texture_cap::{TextureUse, cap_texture};
use base64::Engine;
use glam::Mat4;
use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet};

use super::gltf_decode::{self, SUPPORTED_REQUIRED_EXTENSIONS};

pub struct Container {
    pub json: Value,
    pub bin: Option<Vec<u8>>,
}

fn le32(bytes: &[u8], at: usize) -> Option<usize> {
    Some(u32::from_le_bytes(bytes.get(at..at + 4)?.try_into().ok()?) as usize)
}

/// A .glb's JSON and binary chunks, or a .gltf's JSON.
pub fn container(bytes: &[u8]) -> Result<Container, String> {
    if !bytes.starts_with(b"glTF") {
        let json = serde_json::from_slice(bytes).map_err(|e| format!("invalid glTF JSON: {e}"))?;
        return Ok(Container { json, bin: None });
    }
    let truncated = || "truncated GLB".to_string();
    if le32(bytes, 4) != Some(2) {
        return Err("unsupported GLB version".into());
    }
    // The length a reader trusts is the header's: it must be the file's.
    let total = le32(bytes, 8).ok_or_else(truncated)?;
    if total != bytes.len() {
        return Err("the GLB header's length is not the file's".into());
    }
    let (mut at, mut json, mut bin) = (12, None, None);
    while at + 8 <= total {
        let len = le32(bytes, at).ok_or_else(truncated)?;
        let kind = &bytes[at + 4..at + 8];
        let data = bytes
            .get(at + 8..(at + 8).checked_add(len).ok_or_else(truncated)?)
            .ok_or_else(truncated)?;
        match kind {
            b"JSON" if json.is_none() => {
                json = Some(
                    serde_json::from_slice(data).map_err(|e| format!("invalid GLB JSON: {e}"))?,
                );
            }
            b"BIN\0" if bin.is_none() => bin = Some(data.to_vec()),
            _ => {}
        }
        at += 8 + len;
    }
    Ok(Container {
        json: json.ok_or("GLB has no JSON chunk")?,
        bin,
    })
}

fn percent_decode(uri: &str) -> String {
    let bytes = uri.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        let hex = (bytes[i] == b'%')
            .then(|| uri.get(i + 1..i + 3))
            .flatten()
            .and_then(|pair| u8::from_str_radix(pair, 16).ok());
        match hex {
            Some(byte) => {
                out.push(byte);
                i += 3;
            }
            None => {
                out.push(bytes[i]);
                i += 1;
            }
        }
    }
    String::from_utf8_lossy(&out).into_owned()
}

fn resource(uri: &str, load: &dyn Fn(&str) -> Result<Vec<u8>, String>) -> Result<Vec<u8>, String> {
    if let Some(rest) = uri.strip_prefix("data:") {
        let (_, data) = rest
            .split_once(";base64,")
            .ok_or("only base64 data URIs are supported")?;
        return base64::engine::general_purpose::STANDARD
            .decode(data)
            .map_err(|e| format!("invalid base64 data URI: {e}"));
    }
    if uri.contains("://") {
        return Err(format!("'{uri}' is not a local file"));
    }
    load(&percent_decode(uri))
}

/// The attribute accessors this reader decodes must have the types glTF gives
/// them: the accessor iterators assume it.
fn check_primitives(json: &Value) -> Result<(), String> {
    let accessors = json["accessors"].as_array().cloned().unwrap_or_default();
    let shape = |index: &Value, kinds: &[&str], components: &[u64], what: &str| {
        let Some(index) = index.as_u64() else {
            return Ok(());
        };
        let accessor = accessors
            .get(index as usize)
            .ok_or_else(|| format!("{what} names a missing accessor"))?;
        let kind = accessor["type"].as_str().unwrap_or("");
        let component = accessor["componentType"].as_u64().unwrap_or(0);
        if !kinds.contains(&kind) || !components.contains(&component) {
            return Err(format!("{what} accessor {index} has an invalid type"));
        }
        Ok(())
    };
    for mesh in json["meshes"].as_array().into_iter().flatten() {
        for primitive in mesh["primitives"].as_array().into_iter().flatten() {
            let attributes = &primitive["attributes"];
            shape(
                &primitive["indices"],
                &["SCALAR"],
                &[5121, 5123, 5125],
                "indices",
            )?;
            // Every spelling a reader takes for an attribute: it parses the
            // number after TEXCOORD_, so TEXCOORD_00 is set 0 too.
            for (key, accessor) in attributes.as_object().into_iter().flatten() {
                match key.as_str() {
                    "POSITION" | "NORMAL" => shape(accessor, &["VEC3"], &[5126], key)?,
                    key if key.starts_with("TEXCOORD_") => {
                        shape(accessor, &["VEC2"], &[5121, 5123, 5126], key)?
                    }
                    _ => {}
                }
            }
        }
    }
    Ok(())
}

/// Every accessor must lie inside its view, and every view inside its buffer:
/// the document validator checks indices, not byte ranges.
fn check_ranges(json: &Value, buffers: &[&[u8]]) -> Result<(), String> {
    let list = |key: &str| json[key].as_array().cloned().unwrap_or_default();
    let number = |value: &Value| value.as_u64().unwrap_or(0);
    let views = list("bufferViews");
    for (index, view) in views.iter().enumerate() {
        let buffer = buffers
            .get(number(&view["buffer"]) as usize)
            .ok_or_else(|| format!("bufferView {index} names a missing buffer"))?;
        let end = number(&view["byteOffset"]).checked_add(number(&view["byteLength"]));
        if end.is_none_or(|end| end > buffer.len() as u64) {
            return Err(format!("bufferView {index} lies outside its buffer"));
        }
    }
    let fits = |view: &Value, offset: u64, count: u64, size: u64, what: String| {
        let view = view
            .as_u64()
            .and_then(|v| views.get(v as usize))
            .ok_or_else(|| format!("{what} names a missing bufferView"))?;
        // The accessor iterators assume at least one element, each a whole stride.
        if count == 0 {
            return Err(format!("{what} has no elements"));
        }
        let stride = match number(&view["byteStride"]) {
            0 => size,
            stride if stride < size => {
                return Err(format!("{what} has a byteStride smaller than its elements"));
            }
            stride => stride,
        };
        let needed = stride
            .checked_mul(count - 1)
            .and_then(|span| span.checked_add(size))
            .and_then(|span| span.checked_add(offset));
        if needed.is_none_or(|needed| needed > number(&view["byteLength"])) {
            return Err(format!("{what} lies outside its bufferView"));
        }
        Ok(())
    };
    let component = |code: u64| match code {
        5120 | 5121 => 1,
        5122 | 5123 => 2,
        _ => 4,
    };
    for (index, accessor) in list("accessors").iter().enumerate() {
        let width = match accessor["type"].as_str().unwrap_or("") {
            "SCALAR" => 1,
            "VEC2" => 2,
            "VEC3" => 3,
            "VEC4" | "MAT2" => 4,
            "MAT3" => 9,
            _ => 16,
        };
        let size = width * component(number(&accessor["componentType"]));
        let count = number(&accessor["count"]);
        if !accessor["bufferView"].is_null() {
            fits(
                &accessor["bufferView"],
                number(&accessor["byteOffset"]),
                count,
                size,
                format!("accessor {index}"),
            )?;
        }
        if count == 0 {
            return Err(format!("accessor {index} has no elements"));
        }
        let sparse = &accessor["sparse"];
        if sparse.is_object() {
            let n = number(&sparse["count"]);
            if n == 0 || n > count {
                return Err(format!(
                    "accessor {index} has more sparse items than elements"
                ));
            }
            fits(
                &sparse["indices"]["bufferView"],
                number(&sparse["indices"]["byteOffset"]),
                n,
                component(number(&sparse["indices"]["componentType"])),
                format!("accessor {index} sparse indices"),
            )?;
            fits(
                &sparse["values"]["bufferView"],
                number(&sparse["values"]["byteOffset"]),
                n,
                size,
                format!("accessor {index} sparse values"),
            )?;
        }
    }
    Ok(())
}

/// The checks a reader needs before it iterates accessors: byte ranges
/// against the binary chunk, attribute types, and mesh indices in range.
pub fn precheck(bytes: &[u8]) -> Result<(), String> {
    let Container { json, bin } = container(bytes)?;
    // A loader hands the binary chunk to whatever the file calls a buffer.
    if let Some(bin) = &bin {
        let buffers = json["buffers"].as_array().map_or(0, Vec::len);
        check_ranges(&json, &vec![bin.as_slice(); buffers])?;
    }
    check_primitives(&json)?;
    // An index a reader would truncate into range is no index.
    let meshes = json["meshes"].as_array().map_or(0, Vec::len) as u64;
    for node in json["nodes"].as_array().into_iter().flatten() {
        if node["mesh"].as_u64().is_some_and(|mesh| mesh >= meshes) {
            return Err("a node names a missing mesh".into());
        }
    }
    Ok(())
}

fn total(counts: &mut dyn Iterator<Item = u64>) -> u64 {
    counts.fold(0, u64::saturating_add)
}

fn image_name(image: &Value, index: usize) -> String {
    image["name"]
        .as_str()
        .or_else(|| {
            image["uri"]
                .as_str()
                .filter(|uri| !uri.starts_with("data:"))
                .and_then(|uri| uri.rsplit('/').next())
        })
        .filter(|name| !name.is_empty())
        .map(percent_decode)
        .unwrap_or_else(|| format!("Image_{index}"))
}

/// Read a glTF scene. `load` returns a resource by its path relative to the file.
pub fn read(bytes: &[u8], load: &dyn Fn(&str) -> Result<Vec<u8>, String>) -> Result<Model, String> {
    read_at(bytes, load, 24.)
}

/// [`read`], with the frame rate the file's animation is baked at.
pub fn read_at(
    bytes: &[u8],
    load: &dyn Fn(&str) -> Result<Vec<u8>, String>,
    fps: f32,
) -> Result<Model, String> {
    // The accessor iterators assert on what the checks below are there to
    // rule out; whatever they still find wrong is an error like any other.
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| decode(bytes, load, fps)))
        .unwrap_or_else(|_| Err("the glTF file is malformed".into()))
}

/// True when this node or a descendant carries a mesh, camera or light.
fn carries_drawable(node: gltf::Node<'_>) -> bool {
    let mut stack = vec![node];
    let mut seen = BTreeSet::new();
    while let Some(node) = stack.pop() {
        if !seen.insert(node.index()) {
            continue;
        }
        if node.mesh().is_some() || node.camera().is_some() || node.light().is_some() {
            return true;
        }
        stack.extend(node.children());
    }
    false
}

fn decode(
    bytes: &[u8],
    load: &dyn Fn(&str) -> Result<Vec<u8>, String>,
    fps: f32,
) -> Result<Model, String> {
    let Container { mut json, bin } = container(bytes)?;
    let mut model = Model::default();
    let used: Vec<String> = json["extensionsUsed"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|name| name.as_str().map(str::to_owned))
        .collect();
    let required: Vec<String> = json["extensionsRequired"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|name| name.as_str().map(str::to_owned))
        .collect();
    for name in &required {
        if !used.iter().any(|u| u == name) {
            return Err(format!(
                "required extension {name} is not listed in extensionsUsed"
            ));
        }
        if !SUPPORTED_REQUIRED_EXTENSIONS.contains(&name.as_str()) {
            return Err(format!(
                "the file requires {name}, which the native reader does not decode; re-export it without that extension"
            ));
        }
    }
    // Expand Draco, Meshopt, KHR_mesh_quantization and strip KHR_animation_pointer channels
    // before handing the document to `gltf::Document::from_json`.
    let (buffers, _pointer_channels) = gltf_decode::expand(&mut json, bin, load)?;
    // The validator refuses required extensions it does not know by name.
    if let Some(root) = json.as_object_mut() {
        root.remove("extensionsRequired");
    }
    // The validator indexes what a primitive names before it has checked it.
    check_primitives(&json)?;
    check_ranges(
        &json,
        &buffers.iter().map(Vec::as_slice).collect::<Vec<_>>(),
    )?;
    let root: gltf::json::Root =
        serde_json::from_value(json.clone()).map_err(|e| format!("invalid glTF: {e}"))?;
    let validated = std::panic::catch_unwind(|| gltf::Document::from_json(root));
    let document = validated
        .map_err(|_| "invalid glTF: the document does not validate".to_string())?
        .map_err(|e| format!("invalid glTF: {e}"))?;

    // Images, by file index; None when the image could not be decoded.
    let mut images: Vec<Option<usize>> = Vec::new();
    for (index, image) in json["images"].as_array().into_iter().flatten().enumerate() {
        let name = image_name(image, index);
        let data = match image["bufferView"].as_u64() {
            Some(view) => {
                let view = &json["bufferViews"][view as usize];
                let start = view["byteOffset"].as_u64().unwrap_or(0) as usize;
                let len = view["byteLength"].as_u64().unwrap_or(0) as usize;
                buffers
                    .get(view["buffer"].as_u64().unwrap_or(0) as usize)
                    .and_then(|buffer| buffer.get(start..start + len))
                    .map(<[u8]>::to_vec)
                    .ok_or_else(|| "image data lies outside its buffer".to_string())
            }
            None => match image["uri"].as_str() {
                Some(uri) => resource(uri, load),
                None => Err("image has neither a bufferView nor a uri".into()),
            },
        };
        let decoded = data.and_then(|data| {
            if ktx2::is_ktx2(&data) {
                ktx2::to_png(&data).map_err(|e| format!("KTX2: {e}"))
            } else if super::image::is_tiff(&data) {
                super::image::tiff_to_png(&data)
            } else if matches!(
                image::guess_format(&data),
                Ok(image::ImageFormat::Png | image::ImageFormat::Jpeg | image::ImageFormat::WebP)
            ) {
                Ok(data)
            } else {
                Err("not a PNG, JPEG, WebP, TIFF or KTX2 image".into())
            }
        });
        images.push(match decoded {
            Ok(bytes) => {
                model.textures.push(Texture { name, bytes });
                Some(model.textures.len() - 1)
            }
            Err(reason) => {
                model
                    .warnings
                    .push(format!("image '{name}' not imported: {reason}"));
                None
            }
        });
    }
    // A texture prefers its KTX2 source and falls back to the plain one.
    let texture_image = |texture: usize| -> Option<usize> {
        let texture = &json["textures"][texture];
        let basis = texture["extensions"]["KHR_texture_basisu"]["source"].as_u64();
        let webp = texture["extensions"]["EXT_texture_webp"]["source"].as_u64();
        [basis, webp, texture["source"].as_u64()]
            .into_iter()
            .flatten()
            .find_map(|image| images.get(image as usize).copied().flatten())
    };

    // Parse KHR_materials_variants root variant names if present.
    if let Some(vars) = json["extensions"]["KHR_materials_variants"]["variants"].as_array() {
        for (vi, v) in vars.iter().enumerate() {
            let name = v["name"]
                .as_str()
                .filter(|s| !s.is_empty())
                .map(str::to_owned)
                .unwrap_or_else(|| format!("Variant_{vi}"));
            model.variants.push(name);
        }
    }

    let parse_tex_info = |info_val: &Value,
                          slot_key: &str,
                          uv_transforms: &mut BTreeMap<String, UvTransform>,
                          tex_coords: &mut BTreeMap<String, u32>|
     -> Option<usize> {
        let tex_idx = info_val["index"].as_u64()? as usize;
        let tc = info_val["texCoord"].as_u64().unwrap_or(0) as u32;
        if tc > 0 {
            tex_coords.insert(slot_key.to_owned(), tc);
        }
        if let Some(xt) = info_val["extensions"]["KHR_texture_transform"].as_object() {
            let mut tr = UvTransform::default();
            if let Some(off) = xt.get("offset").and_then(Value::as_array)
                && off.len() >= 2
            {
                tr.offset = [
                    off[0].as_f64().unwrap_or(0.0) as f32,
                    off[1].as_f64().unwrap_or(0.0) as f32,
                ];
            }
            if let Some(rot) = xt.get("rotation").and_then(Value::as_f64) {
                tr.rotation = rot as f32;
            }
            if let Some(sc) = xt.get("scale").and_then(Value::as_array)
                && sc.len() >= 2
            {
                tr.scale = [
                    sc[0].as_f64().unwrap_or(1.0) as f32,
                    sc[1].as_f64().unwrap_or(1.0) as f32,
                ];
            }
            if let Some(ov_tc) = xt.get("texCoord").and_then(Value::as_u64) {
                tex_coords.insert(slot_key.to_owned(), ov_tc as u32);
            }
            uv_transforms.insert(slot_key.to_owned(), tr);
        }
        texture_image(tex_idx)
    };

    for (index, material) in document.materials().enumerate() {
        let Some(material_index) = material.index() else {
            continue;
        };
        let mat_json = &json["materials"][material_index];
        let exts = &mat_json["extensions"];
        let pbr = material.pbr_metallic_roughness();
        let mut out = Material::named(
            material
                .name()
                .map(str::to_owned)
                .unwrap_or_else(|| format!("Material_{index}")),
        );
        out.base_color = pbr.base_color_factor();
        out.metallic = pbr.metallic_factor();
        out.roughness = pbr.roughness_factor();
        out.double_sided = material.double_sided();
        out.alpha_mode = match material.alpha_mode() {
            gltf::material::AlphaMode::Opaque => "OPAQUE".into(),
            gltf::material::AlphaMode::Mask => "MASK".into(),
            gltf::material::AlphaMode::Blend => "BLEND".into(),
        };
        out.alpha_cutoff = material.alpha_cutoff().unwrap_or(0.5);
        out.alpha_texture = material.alpha_mode() != gltf::material::AlphaMode::Opaque;

        let strength = exts["KHR_materials_emissive_strength"]["emissiveStrength"]
            .as_f64()
            .unwrap_or(1.0) as f32;
        out.emissive = material.emissive_factor().map(|c| c * strength);

        out.texture = parse_tex_info(
            &mat_json["pbrMetallicRoughness"]["baseColorTexture"],
            "base_color",
            &mut out.uv_transforms,
            &mut out.tex_coords,
        );
        out.metallic_roughness_texture = parse_tex_info(
            &mat_json["pbrMetallicRoughness"]["metallicRoughnessTexture"],
            "metallic_roughness",
            &mut out.uv_transforms,
            &mut out.tex_coords,
        );
        if let Some(normal) = material.normal_texture() {
            out.normal_texture = parse_tex_info(
                &mat_json["normalTexture"],
                "normal",
                &mut out.uv_transforms,
                &mut out.tex_coords,
            );
            out.normal_scale = normal.scale();
        }
        if let Some(occ) = material.occlusion_texture() {
            out.occlusion_texture = parse_tex_info(
                &mat_json["occlusionTexture"],
                "occlusion",
                &mut out.uv_transforms,
                &mut out.tex_coords,
            );
            out.occlusion_strength = occ.strength();
        }
        out.emissive_texture = parse_tex_info(
            &mat_json["emissiveTexture"],
            "emissive",
            &mut out.uv_transforms,
            &mut out.tex_coords,
        );

        // KHR_materials_unlit
        if exts["KHR_materials_unlit"].is_object() {
            out.unlit = true;
        }
        // KHR_materials_pbrSpecularGlossiness (map diffuse/glossiness to metallic-roughness)
        if let Some(sg) = exts["KHR_materials_pbrSpecularGlossiness"].as_object() {
            if let Some(df) = sg.get("diffuseFactor").and_then(Value::as_array)
                && df.len() == 4
            {
                out.base_color = [
                    df[0].as_f64().unwrap_or(1.0) as f32,
                    df[1].as_f64().unwrap_or(1.0) as f32,
                    df[2].as_f64().unwrap_or(1.0) as f32,
                    df[3].as_f64().unwrap_or(1.0) as f32,
                ];
            }
            if let Some(dt) = sg.get("diffuseTexture") {
                out.texture = parse_tex_info(dt, "base_color", &mut out.uv_transforms, &mut out.tex_coords);
            }
            if let Some(gloss) = sg.get("glossinessFactor").and_then(Value::as_f64) {
                out.roughness = (1.0 - gloss as f32).clamp(0.0, 1.0);
            }
            if let Some(sf) = sg.get("specularFactor").and_then(Value::as_array)
                && sf.len() >= 3
            {
                out.specular_color = Some([
                    sf[0].as_f64().unwrap_or(1.0) as f32,
                    sf[1].as_f64().unwrap_or(1.0) as f32,
                    sf[2].as_f64().unwrap_or(1.0) as f32,
                ]);
            }
        }
        // KHR_materials_ior
        if let Some(ior) = exts["KHR_materials_ior"]["ior"].as_f64() {
            out.ior = Some(ior as f32);
        }
        // KHR_materials_clearcoat
        if let Some(cc) = exts["KHR_materials_clearcoat"].as_object() {
            out.clearcoat_factor = Some(
                cc.get("clearcoatFactor")
                    .and_then(Value::as_f64)
                    .unwrap_or(0.0) as f32,
            );
            out.clearcoat_roughness = Some(
                cc.get("clearcoatRoughnessFactor")
                    .and_then(Value::as_f64)
                    .unwrap_or(0.0) as f32,
            );
            if let Some(t) = cc.get("clearcoatTexture") {
                out.clearcoat_texture =
                    parse_tex_info(t, "clearcoat", &mut out.uv_transforms, &mut out.tex_coords);
            }
            if let Some(t) = cc.get("clearcoatRoughnessTexture") {
                out.clearcoat_roughness_texture = parse_tex_info(
                    t,
                    "clearcoat_roughness",
                    &mut out.uv_transforms,
                    &mut out.tex_coords,
                );
            }
            if let Some(t) = cc.get("clearcoatNormalTexture") {
                out.clearcoat_normal_texture = parse_tex_info(
                    t,
                    "clearcoat_normal",
                    &mut out.uv_transforms,
                    &mut out.tex_coords,
                );
            }
        }
        // KHR_materials_transmission
        if let Some(tr) = exts["KHR_materials_transmission"].as_object() {
            out.transmission_factor = Some(
                tr.get("transmissionFactor")
                    .and_then(Value::as_f64)
                    .unwrap_or(0.0) as f32,
            );
            if let Some(t) = tr.get("transmissionTexture") {
                out.transmission_texture =
                    parse_tex_info(t, "transmission", &mut out.uv_transforms, &mut out.tex_coords);
            }
        }
        // KHR_materials_sheen
        if let Some(sh) = exts["KHR_materials_sheen"].as_object() {
            if let Some(sc) = sh.get("sheenColorFactor").and_then(Value::as_array)
                && sc.len() >= 3
            {
                out.sheen_color = Some([
                    sc[0].as_f64().unwrap_or(0.0) as f32,
                    sc[1].as_f64().unwrap_or(0.0) as f32,
                    sc[2].as_f64().unwrap_or(0.0) as f32,
                ]);
            }
            out.sheen_roughness = Some(
                sh.get("sheenRoughnessFactor")
                    .and_then(Value::as_f64)
                    .unwrap_or(0.0) as f32,
            );
            if let Some(t) = sh.get("sheenColorTexture") {
                out.sheen_color_texture =
                    parse_tex_info(t, "sheen_color", &mut out.uv_transforms, &mut out.tex_coords);
            }
            if let Some(t) = sh.get("sheenRoughnessTexture") {
                out.sheen_roughness_texture = parse_tex_info(
                    t,
                    "sheen_roughness",
                    &mut out.uv_transforms,
                    &mut out.tex_coords,
                );
            }
        }
        // KHR_materials_specular
        if let Some(sp) = exts["KHR_materials_specular"].as_object() {
            if let Some(f) = sp.get("specularFactor").and_then(Value::as_f64) {
                out.specular_factor = Some(f as f32);
            }
            if let Some(sc) = sp.get("specularColorFactor").and_then(Value::as_array)
                && sc.len() >= 3
            {
                out.specular_color = Some([
                    sc[0].as_f64().unwrap_or(1.0) as f32,
                    sc[1].as_f64().unwrap_or(1.0) as f32,
                    sc[2].as_f64().unwrap_or(1.0) as f32,
                ]);
            }
            if let Some(t) = sp.get("specularTexture") {
                out.specular_texture =
                    parse_tex_info(t, "specular", &mut out.uv_transforms, &mut out.tex_coords);
            }
            if let Some(t) = sp.get("specularColorTexture") {
                out.specular_color_texture = parse_tex_info(
                    t,
                    "specular_color",
                    &mut out.uv_transforms,
                    &mut out.tex_coords,
                );
            }
        }
        // KHR_materials_volume
        if let Some(vol) = exts["KHR_materials_volume"].as_object() {
            if let Some(t) = vol.get("thicknessFactor").and_then(Value::as_f64) {
                out.volume_thickness = Some(t as f32);
            }
            if let Some(d) = vol.get("attenuationDistance").and_then(Value::as_f64) {
                out.volume_attenuation_distance = Some(d as f32);
            }
            if let Some(c) = vol.get("attenuationColor").and_then(Value::as_array)
                && c.len() >= 3
            {
                out.volume_attenuation_color = Some([
                    c[0].as_f64().unwrap_or(1.0) as f32,
                    c[1].as_f64().unwrap_or(1.0) as f32,
                    c[2].as_f64().unwrap_or(1.0) as f32,
                ]);
            }
        }
        // KHR_materials_anisotropy
        if let Some(an) = exts["KHR_materials_anisotropy"].as_object() {
            if let Some(s) = an.get("anisotropyStrength").and_then(Value::as_f64) {
                out.anisotropy_strength = Some(s as f32);
            }
            if let Some(r) = an.get("anisotropyRotation").and_then(Value::as_f64) {
                out.anisotropy_rotation = Some(r as f32);
            }
        }
        // KHR_materials_iridescence
        if let Some(ir) = exts["KHR_materials_iridescence"].as_object() {
            if let Some(f) = ir.get("iridescenceFactor").and_then(Value::as_f64) {
                out.iridescence_factor = Some(f as f32);
            }
            if let Some(ior) = ir.get("iridescenceIor").and_then(Value::as_f64) {
                out.iridescence_ior = Some(ior as f32);
            }
            if let Some(min) = ir.get("iridescenceThicknessMinimum").and_then(Value::as_f64) {
                out.iridescence_thickness_min = Some(min as f32);
            }
            if let Some(max) = ir.get("iridescenceThicknessMaximum").and_then(Value::as_f64) {
                out.iridescence_thickness_max = Some(max as f32);
            }
        }
        // KHR_materials_dispersion
        if let Some(d) = exts["KHR_materials_dispersion"]["dispersion"].as_f64() {
            out.dispersion = Some(d as f32);
        }

        model.materials.push(out);
    }

    let scene = document
        .default_scene()
        .or_else(|| document.scenes().next());
    let mut stack: Vec<(gltf::Node<'_>, Mat4)> = match &scene {
        Some(scene) => scene.nodes().map(|node| (node, Mat4::IDENTITY)).collect(),
        // A file without scenes draws its root nodes.
        None => {
            let children: BTreeSet<usize> = document
                .nodes()
                .flat_map(|node| node.children().map(|child| child.index()))
                .collect();
            document
                .nodes()
                .filter(|node| !children.contains(&node.index()))
                .map(|node| (node, Mat4::IDENTITY))
                .collect()
        }
    };
    let roots: Vec<usize> = stack.iter().map(|(node, _)| node.index()).collect();
    // Joints of every skin, including a skin no mesh uses, become bones rather
    // than empties.
    let mut joint_nodes = BTreeSet::new();
    for skin in document.skins() {
        for joint in skin.joints() {
            joint_nodes.insert(joint.index());
        }
    }
    // Every node's parent and world transform at rest, for the skins.
    let node_count = document.nodes().count();
    let mut parents: Vec<Option<usize>> = vec![None; node_count];
    let mut rest = vec![Mat4::IDENTITY; node_count];
    {
        let mut pending = stack.clone();
        let mut seen = BTreeSet::new();
        while let Some((node, parent)) = pending.pop() {
            if !seen.insert(node.index()) {
                return Err("a node is reachable more than once".into());
            }
            let world = parent * Mat4::from_cols_array_2d(&node.transform().matrix());
            rest[node.index()] = world;
            for child in node.children() {
                parents[child.index()] = Some(node.index());
                pending.push((child, world));
            }
        }
    }
    // The model's skin of each glTF skin read so far, with its bound matrices.
    let mut skins_read: Vec<(usize, usize, Vec<Mat4>)> = Vec::new();
    // (node_idx, model_skin_idx, joint_idx) for skeletal bone animation import.
    let mut skin_joints: Vec<(usize, usize, usize)> = Vec::new();
    // (node_idx, model_mesh_idx) for morph target weight animation import.
    let mut morphed_nodes: Vec<(usize, usize)> = Vec::new();
    // The node each object came from, for the animation to find it by.
    let mut placed: Vec<(usize, Target)> = Vec::new();
    let up = y_up_to_z_up();
    let mut visited = BTreeSet::new();
    let (mut skins, mut loose) = (0usize, 0usize);
    while let Some((node, parent)) = stack.pop() {
        if !visited.insert(node.index()) {
            return Err("a node is reachable more than once".into());
        }
        let world = parent * Mat4::from_cols_array_2d(&node.transform().matrix());
        if !world.is_finite() {
            return Err(format!("node {} has a non-finite transform", node.index()));
        }
        stack.extend(node.children().map(|child| (child, world)));
        // A camera or light keeps its own axes: only the world turns Z up.
        let named = |own: Option<&str>, fallback: &str| {
            node.name()
                .or(own)
                .map(str::to_owned)
                .unwrap_or_else(|| format!("{fallback}_{}", node.index()))
        };
        if let Some(camera) = node.camera() {
            use gltf::camera::Projection as Source;
            let (projection, near, far) = match camera.projection() {
                Source::Perspective(p) => (
                    Projection::Perspective { yfov: p.yfov() },
                    p.znear(),
                    p.zfar(),
                ),
                Source::Orthographic(o) => (
                    Projection::Orthographic {
                        xmag: o.xmag(),
                        ymag: o.ymag(),
                    },
                    o.znear(),
                    Some(o.zfar()),
                ),
            };
            placed.push((node.index(), Target::Camera(model.cameras.len())));
            model.cameras.push(Camera {
                name: named(camera.name(), "Camera"),
                transform: rows(up * world),
                projection,
                near,
                far,
            });
        }
        if let Some(light) = node.light() {
            use gltf::khr_lights_punctual::Kind;
            placed.push((node.index(), Target::Light(model.lights.len())));
            model.lights.push(Light {
                name: named(light.name(), "Light"),
                transform: rows(up * world),
                kind: match light.kind() {
                    Kind::Directional => LightKind::Sun,
                    Kind::Point => LightKind::Point,
                    Kind::Spot {
                        inner_cone_angle,
                        outer_cone_angle,
                    } => LightKind::Spot {
                        inner: inner_cone_angle,
                        outer: outer_cone_angle,
                    },
                },
                color: light.color(),
                intensity: light.intensity(),
                range: light.range(),
            });
        }
        let Some(source) = node.mesh() else {
            if node.camera().is_none()
                && node.light().is_none()
                && !joint_nodes.contains(&node.index())
                && !node.children().any(carries_drawable)
            {
                // A node that only groups meshes, cameras or lights stays a
                // transform in the flattened world. A skeleton or helper with
                // no drawable descendants is kept as an empty.
                placed.push((node.index(), Target::Empty(model.empties.len())));
                model.empties.push(Empty {
                    name: named(None, "Empty"),
                    transform: rows(up * world * up.transpose()),
                });
            }
            continue;
        };
        let weighted = source.primitives().all(|primitive| {
            primitive.get(&gltf::Semantic::Joints(0)).is_some()
                && primitive.get(&gltf::Semantic::Weights(0)).is_some()
        });
        let skin = match node.skin() {
            Some(skin) if weighted => {
                let known = skins_read
                    .iter()
                    .position(|(index, _, _)| *index == skin.index());
                Some(match known {
                    Some(known) => known,
                    None => {
                        let (read, bound) = read_skin(&skin, &buffers, &rest, &parents)?;
                        let model_skin_idx = model.skins.len();
                        for (j_idx, joint) in skin.joints().enumerate() {
                            skin_joints.push((joint.index(), model_skin_idx, j_idx));
                        }
                        model.skins.push(read);
                        skins_read.push((skin.index(), model_skin_idx, bound));
                        skins_read.len() - 1
                    }
                })
            }
            Some(_) => {
                skins += 1;
                None
            }
            None => None,
        };
        let mut mesh = Mesh::named(
            node.name()
                .or(source.name())
                .map(str::to_owned)
                .unwrap_or_else(|| format!("Mesh_{}", source.index())),
        );
        // Faces whose primitive carried no normals, and whether any carried UVs.
        let mut unlit = Vec::new();
        let mut any_uvs = false;
        // Discover max extra UV sets, color sets, morph target counts across primitives of this mesh.
        let max_uv_sets = source
            .primitives()
            .flat_map(|p| p.attributes())
            .filter_map(|(sem, _)| match sem {
                gltf::Semantic::TexCoords(set) => Some(set as usize),
                _ => None,
            })
            .max()
            .unwrap_or(0);
        let color_sets: BTreeSet<u32> = source
            .primitives()
            .flat_map(|p| p.attributes())
            .filter_map(|(sem, _)| match sem {
                gltf::Semantic::Colors(set) => Some(set),
                _ => None,
            })
            .collect();
        let color_set_list: Vec<u32> = color_sets.into_iter().collect();
        let custom_attr_names: BTreeSet<String> = source
            .primitives()
            .flat_map(|p| p.attributes())
            .filter_map(|(sem, _)| match sem {
                gltf::Semantic::Extras(name) if name.starts_with('_') => Some(name),
                _ => None,
            })
            .collect();
        let custom_attr_list: Vec<String> = custom_attr_names.into_iter().collect();
        let mut extra_uv_bufs: Vec<Vec<[f32; 2]>> = vec![Vec::new(); max_uv_sets];
        let mut color_bufs: Vec<Vec<[f32; 4]>> = vec![Vec::new(); color_set_list.len()];
        let mut custom_bufs: Vec<(String, usize, Vec<f32>)> = Vec::new();
        for cname in &custom_attr_list {
            let width = source
                .primitives()
                .find_map(|p| {
                    p.get(&gltf::Semantic::Extras(cname.clone())).map(|acc| {
                        match acc.dimensions() {
                            gltf::accessor::Dimensions::Scalar => 1,
                            gltf::accessor::Dimensions::Vec2 => 2,
                            gltf::accessor::Dimensions::Vec3 => 3,
                            gltf::accessor::Dimensions::Vec4 => 4,
                            _ => 1,
                        }
                    })
                })
                .unwrap_or(1);
            custom_bufs.push((cname.clone(), width, Vec::new()));
        }

        // Discover morph target count & names from mesh.extras.targetNames + mesh/node weights.
        let morph_count = source
            .primitives()
            .map(|p| p.morph_targets().len())
            .max()
            .unwrap_or(0);
        let mesh_json = &json["meshes"][source.index()];
        let target_names: Vec<String> = mesh_json["extras"]["targetNames"]
            .as_array()
            .map(|arr| {
                arr.iter()
                    .enumerate()
                    .map(|(i, v)| {
                        v.as_str()
                            .filter(|s| !s.is_empty())
                            .map(str::to_owned)
                            .unwrap_or_else(|| format!("Key_{i}"))
                    })
                    .collect()
            })
            .unwrap_or_default();
        let default_weights: Vec<f32> = node
            .weights()
            .or_else(|| source.weights())
            .map(|w| w.to_vec())
            .unwrap_or_default();
        let mut morph_deltas: Vec<Vec<[f32; 3]>> = vec![Vec::new(); morph_count];
        // Per-variant slot mapping for KHR_materials_variants.
        let mut variant_slots: BTreeMap<usize, Vec<Option<usize>>> = BTreeMap::new();

        for (prim_idx, primitive) in source.primitives().enumerate() {
            let reader = primitive.reader(|buffer| buffers.get(buffer.index()).map(Vec::as_slice));
            let Some(positions) = reader.read_positions() else {
                continue;
            };
            // A mesh indexes its vertices in 32 bits.
            let too_many = || format!("mesh '{}' has more vertices than it can index", mesh.name);
            let base = u32::try_from(mesh.positions.len()).map_err(|_| too_many())?;
            let mut positions: Vec<[f32; 3]> = positions.collect();
            let vert_count = positions.len();
            let mut normals: Option<Vec<[f32; 3]>> = reader.read_normals().map(Iterator::collect);
            let mut vertex_blends: Vec<Mat4> = Vec::new();
            if let Some(skin) = skin {
                // Read ALL JOINTS_n / WEIGHTS_n sets (0, 1, 2, ...), not only set 0!
                let bound = &skins_read[skin].2;
                type WeightSet = (Vec<[u16; 4]>, Vec<[f32; 4]>);
                let mut sets: Vec<WeightSet> = Vec::new();
                for set in 0u32.. {
                    let Some(j_iter) = reader.read_joints(set) else {
                        break;
                    };
                    let Some(w_iter) = reader.read_weights(set) else {
                        break;
                    };
                    let j: Vec<[u16; 4]> = j_iter.into_u16().collect();
                    let w: Vec<[f32; 4]> = w_iter.into_f32().collect();
                    if j.len() != vert_count || w.len() != vert_count {
                        return Err(format!(
                            "mesh '{}' has a vertex without joints or weights in set {set}",
                            mesh.name
                        ));
                    }
                    sets.push((j, w));
                }
                if sets.is_empty() {
                    return Err(format!(
                        "mesh '{}' has a vertex without joints or weights",
                        mesh.name
                    ));
                }
                vertex_blends.reserve(vert_count);
                for vertex in 0..vert_count {
                    let mut held: Vec<(u32, f32)> = Vec::new();
                    let mut blend = Mat4::ZERO;
                    let mut total = 0.0_f32;
                    for (joints_set, weights_set) in &sets {
                        for (&joint, &weight) in
                            joints_set[vertex].iter().zip(&weights_set[vertex])
                        {
                            if !(weight.is_finite() && weight > 0.) {
                                continue;
                            }
                            let matrix = bound.get(joint as usize).ok_or_else(|| {
                                format!(
                                    "mesh '{}' names joint {joint}, which its skin has not got",
                                    mesh.name
                                )
                            })?;
                            blend += *matrix * weight;
                            total += weight;
                            if let Some((_, existing)) =
                                held.iter_mut().find(|(j, _)| *j == u32::from(joint))
                            {
                                *existing += weight;
                            } else {
                                held.push((u32::from(joint), weight));
                            }
                        }
                    }
                    let blend = if total > 0. {
                        for (_, weight) in &mut held {
                            *weight = (*weight / total).min(1.);
                        }
                        blend * (1. / total)
                    } else {
                        world
                    };
                    positions[vertex] = blend.transform_point3(positions[vertex].into()).to_array();
                    if let Some(normals) = &mut normals
                        && let Some(normal) = normals.get_mut(vertex)
                    {
                        *normal = blend
                            .transform_vector3((*normal).into())
                            .normalize_or_zero()
                            .to_array();
                    }
                    vertex_blends.push(blend);
                    mesh.weights.push(held);
                }
            }
            // Read morph target position deltas for this primitive (transformed into bind pose if skinned).
            if morph_count > 0 {
                let mut prim_targets: Vec<Option<Vec<[f32; 3]>>> = reader
                    .read_morph_targets()
                    .map(|(pos, _, _)| pos.map(Iterator::collect))
                    .collect();
                prim_targets.resize(morph_count, None);
                for (t_idx, deltas) in prim_targets.into_iter().enumerate() {
                    if let Some(mut d) = deltas {
                        if d.len() == vert_count {
                            if !vertex_blends.is_empty() {
                                for (v, delta) in d.iter_mut().enumerate() {
                                    *delta = vertex_blends[v]
                                        .transform_vector3((*delta).into())
                                        .to_array();
                                }
                            }
                            morph_deltas[t_idx].extend(d);
                        } else {
                            morph_deltas[t_idx].extend(std::iter::repeat_n([0.0; 3], vert_count));
                        }
                    } else {
                        morph_deltas[t_idx].extend(std::iter::repeat_n([0.0; 3], vert_count));
                    }
                }
            }

            mesh.positions.extend(positions);
            let count = u32::try_from(mesh.positions.len()).map_err(|_| too_many())? - base;
            let uvs: Option<Vec<[f32; 2]>> = reader
                .read_tex_coords(0)
                .map(|uvs| uvs.into_f32().collect());
            let prim_extra_uvs: Vec<Option<Vec<[f32; 2]>>> = (1..=max_uv_sets)
                .map(|set| {
                    reader
                        .read_tex_coords(set as u32)
                        .map(|u| u.into_f32().collect())
                })
                .collect();
            let prim_colors: Vec<Option<Vec<[f32; 4]>>> = color_set_list
                .iter()
                .map(|&set| reader.read_colors(set).map(|c| c.into_rgba_f32().collect()))
                .collect();
            // Read custom _... float attributes directly from buffers using accessor layout.
            let prim_customs: Vec<Option<Vec<f32>>> = custom_bufs
                .iter()
                .map(|(cname, width, _)| {
                    let acc = primitive.get(&gltf::Semantic::Extras(cname.clone()))?;
                    read_accessor_floats(&acc, &buffers, *width)
                })
                .collect();

            let indices: Vec<u32> = match reader.read_indices() {
                Some(indices) => indices.into_u32().collect(),
                None => (0..count).collect(),
            };
            if indices.iter().any(|&i| i >= count) {
                return Err(format!(
                    "mesh '{}' indexes a vertex it has not got",
                    mesh.name
                ));
            }
            let triangles: Vec<[u32; 3]> = match primitive.mode() {
                gltf::mesh::Mode::Triangles => indices.as_chunks::<3>().0.to_vec(),
                gltf::mesh::Mode::TriangleStrip => indices
                    .windows(3)
                    .enumerate()
                    .map(|(i, t)| {
                        if i % 2 == 0 {
                            [t[0], t[1], t[2]]
                        } else {
                            [t[1], t[0], t[2]]
                        }
                    })
                    .collect(),
                gltf::mesh::Mode::TriangleFan => indices
                    .windows(2)
                    .skip(1)
                    .map(|t| [indices[0], t[0], t[1]])
                    .collect(),
                gltf::mesh::Mode::Lines => {
                    for pair in indices.as_chunks::<2>().0 {
                        if pair[0] != pair[1] {
                            mesh.edges.push([pair[0] + base, pair[1] + base]);
                        }
                    }
                    Vec::new()
                }
                gltf::mesh::Mode::LineStrip => {
                    for pair in indices.windows(2) {
                        if pair[0] != pair[1] {
                            mesh.edges.push([pair[0] + base, pair[1] + base]);
                        }
                    }
                    Vec::new()
                }
                gltf::mesh::Mode::LineLoop => {
                    for pair in indices.windows(2) {
                        if pair[0] != pair[1] {
                            mesh.edges.push([pair[0] + base, pair[1] + base]);
                        }
                    }
                    if indices.len() >= 2 && indices[0] != indices[indices.len() - 1] {
                        mesh.edges
                            .push([indices[indices.len() - 1] + base, indices[0] + base]);
                    }
                    Vec::new()
                }
                gltf::mesh::Mode::Points => {
                    loose += 1;
                    Vec::new()
                }
            };
            let slot = mesh.slots.len() as u32;
            mesh.slots.push(primitive.material().index());
            // Parse KHR_materials_variants per-primitive mappings
            if let Some(mappings) = mesh_json["primitives"][prim_idx]["extensions"]
                ["KHR_materials_variants"]["mappings"]
                .as_array()
            {
                for mapping in mappings {
                    let mat_opt = mapping["material"].as_u64().map(|m| m as usize);
                    for v_val in mapping["variants"].as_array().into_iter().flatten() {
                        if let Some(vi) = v_val.as_u64() {
                            let entry = variant_slots.entry(vi as usize).or_default();
                            if entry.len() <= slot as usize {
                                entry.resize(slot as usize + 1, None);
                            }
                            entry[slot as usize] = mat_opt;
                        }
                    }
                }
            }
            any_uvs |= uvs.is_some();
            for triangle in triangles {
                if normals.is_none() {
                    unlit.push(mesh.face_count());
                }
                mesh.push_face(&triangle.map(|i| i + base));
                mesh.face_slots.push(slot);
                for i in triangle {
                    let n = normals.as_ref().and_then(|n| n.get(i as usize));
                    mesh.normals.push(n.copied().unwrap_or_default());
                    let uv = uvs.as_ref().and_then(|uv| uv.get(i as usize));
                    // glTF's v axis points down.
                    mesh.uvs
                        .push(uv.map(|uv| [uv[0], 1.0 - uv[1]]).unwrap_or_default());
                    for (ei, e_uv) in prim_extra_uvs.iter().enumerate() {
                        let v = e_uv
                            .as_ref()
                            .and_then(|u| u.get(i as usize))
                            .map(|u| [u[0], 1.0 - u[1]])
                            .unwrap_or_default();
                        extra_uv_bufs[ei].push(v);
                    }
                    for (ci, c_arr) in prim_colors.iter().enumerate() {
                        let c = c_arr
                            .as_ref()
                            .and_then(|arr| arr.get(i as usize))
                            .copied()
                            .unwrap_or([1.0, 1.0, 1.0, 1.0]);
                        color_bufs[ci].push(c);
                    }
                    for (ai, c_vals) in prim_customs.iter().enumerate() {
                        let w = custom_bufs[ai].1;
                        if let Some(vals) = c_vals
                            && let Some(slice) = vals.get(i as usize * w..(i as usize + 1) * w)
                        {
                            custom_bufs[ai].2.extend_from_slice(slice);
                        } else {
                            custom_bufs[ai].2.extend(std::iter::repeat_n(0.0, w));
                        }
                    }
                }
            }
        }
        // Attach secondary UVs, vertex colors, custom attributes, morph targets, and variants.
        for (ei, buf) in extra_uv_bufs.into_iter().enumerate() {
            if !buf.is_empty() && buf.len() == mesh.corners.len() {
                mesh.extra_uvs
                    .push((format!("UVMap.{:03}", ei + 1), buf));
            }
        }
        for (ci, buf) in color_bufs.into_iter().enumerate() {
            if !buf.is_empty() && buf.len() == mesh.corners.len() {
                let name = if ci == 0 {
                    "Color".to_owned()
                } else {
                    format!("Color.{ci:03}")
                };
                mesh.colors.push((name, buf));
            }
        }
        for (cname, width, buf) in custom_bufs {
            if !buf.is_empty() && buf.len() == mesh.corners.len() * width {
                mesh.custom_attrs.push((cname, width, buf));
            }
        }
        for (ti, deltas) in morph_deltas.into_iter().enumerate() {
            if deltas.len() == mesh.positions.len() {
                let tname = target_names
                    .get(ti)
                    .cloned()
                    .unwrap_or_else(|| format!("Key_{ti}"));
                let w = default_weights.get(ti).copied().unwrap_or(0.0);
                mesh.morph_targets.push(MorphTarget {
                    name: tname,
                    deltas,
                    default_weight: w,
                });
            }
        }
        for (vi, mut slots) in variant_slots {
            slots.resize(mesh.slots.len(), None);
            for (si, slot_mat) in slots.iter_mut().enumerate() {
                if slot_mat.is_none() {
                    *slot_mat = mesh.slots[si];
                }
            }
            let vname = model
                .variants
                .get(vi)
                .cloned()
                .unwrap_or_else(|| format!("Variant_{vi}"));
            mesh.variant_materials.push((vname, slots));
        }

        // A primitive without normals is flat; one without UVs maps to the origin.
        if unlit.len() == mesh.face_count() {
            mesh.normals.clear();
        } else {
            for face in unlit {
                let corners = face * 3..face * 3 + 3;
                let normal = mesh.face_normal(corners.clone()).to_array();
                mesh.normals[corners].fill(normal);
            }
        }
        if !any_uvs {
            mesh.uvs.clear();
        }
        if mesh.slots.iter().all(Option::is_none) {
            mesh.slots.clear();
            mesh.face_slots.clear();
        }
        if mesh.positions.is_empty() {
            continue;
        }
        mesh.apply(up);

        // Handle EXT_mesh_gpu_instancing: emit one mesh instance per GPU instance TRS!
        let gpu_instances = read_gpu_instances(&json["nodes"][node.index()], &json, &buffers)?;
        if !gpu_instances.is_empty() {
            let base_name = mesh.name.clone();
            for (inst_idx, inst_local) in gpu_instances.into_iter().enumerate() {
                let mut copy = mesh.clone();
                copy.name = format!("{base_name}_{inst_idx}");
                let inst_world = world * inst_local;
                copy.set_matrix(up * inst_world * up.transpose());
                model.meshes.push(copy);
            }
        } else {
            let model_mesh_idx = model.meshes.len();
            if !mesh.morph_targets.is_empty() {
                morphed_nodes.push((node.index(), model_mesh_idx));
            }
            match skin {
                // Its vertices are already in the world: the joints place it, not its node.
                Some(skin) => mesh.skin = Some(skins_read[skin].1),
                None => {
                    mesh.set_matrix(up * world * up.transpose());
                    placed.push((node.index(), Target::Mesh(model_mesh_idx)));
                }
            }
            model.meshes.push(mesh);
        }
    }
    for skin in document.skins() {
        if skins_read
            .iter()
            .any(|(index, _, _)| *index == skin.index())
        {
            continue;
        }
        let (read, bound) = read_skin(&skin, &buffers, &rest, &parents)?;
        let model_skin_idx = model.skins.len();
        for (j_idx, joint) in skin.joints().enumerate() {
            skin_joints.push((joint.index(), model_skin_idx, j_idx));
        }
        model.skins.push(read);
        skins_read.push((skin.index(), model_skin_idx, bound));
    }
    for animation in document.animations() {
        if !(fps.is_finite() && fps > 0.) {
            return Err("the frame rate to bake the animation at is not positive".into());
        }
        bake(
            &document,
            &animation,
            &buffers,
            &placed,
            &skin_joints,
            &morphed_nodes,
            &roots,
            fps,
            &mut model,
        )?;
    }
    for (count, what) in [
        (skins, "skinned mesh(es) imported in their rest pose"),
        (
            loose,
            "point or line primitive(s) imported as loose vertices",
        ),
    ] {
        if count > 0 {
            model.warnings.push(format!("{count} {what}"));
        }
    }
    if model.meshes.is_empty()
        && model.cameras.is_empty()
        && model.lights.is_empty()
        && model.empties.is_empty()
        && model.skins.is_empty()
    {
        return Err("the glTF scene has no mesh, camera, light, empty or armature".into());
    }
    // COLOR_0 multiplies the base colour. A material that is also on a mesh without colours
    // is left alone: it would turn black there.
    for (index, material) in model.materials.iter_mut().enumerate() {
        let mut wearers = (model.meshes.iter()).filter(|mesh| mesh.slots.contains(&Some(index)));
        let first = |mesh: &Mesh| mesh.colors.first().map(|(name, _)| name.clone());
        material.vertex_color = wearers.next().and_then(first);
        if wearers.any(|mesh| first(mesh) != material.vertex_color) {
            material.vertex_color = None;
        }
    }
    model.sanitize()?;
    Ok(model)
}

/// What the written file makes a renderer draw and hold: `asset.export`'s
/// `gltf` receipt. `total_bytes` is every file a loader fetches.
pub fn measure(json: &Value, bin: &[u8], total_bytes: u64) -> Result<Value, String> {
    let count = |accessor: &Value| -> u64 {
        accessor
            .as_u64()
            .and_then(|i| json["accessors"][i as usize]["count"].as_u64())
            .unwrap_or(0)
    };
    let meshes = json["meshes"].as_array().cloned().unwrap_or_default();
    let per_mesh: Vec<(u64, u64)> = meshes
        .iter()
        .map(|mesh| {
            let primitives = mesh["primitives"].as_array().cloned().unwrap_or_default();
            let triangles = primitives
                .iter()
                .map(|p| {
                    let n = if p["indices"].is_null() {
                        count(&p["attributes"]["POSITION"])
                    } else {
                        count(&p["indices"])
                    };
                    match p["mode"].as_u64().unwrap_or(4) {
                        4 => n / 3,
                        5 | 6 => n.saturating_sub(2),
                        _ => 0,
                    }
                })
                .fold(0u64, u64::saturating_add);
            (triangles, primitives.len() as u64)
        })
        .collect();
    let mut instances = vec![0u64; meshes.len()];
    let mut stack: Vec<u64> = match json["scenes"].as_array() {
        Some(scenes) if !scenes.is_empty() => scenes
            .get(json["scene"].as_u64().unwrap_or(0) as usize)
            .and_then(|scene| scene["nodes"].as_array())
            .into_iter()
            .flatten()
            .filter_map(Value::as_u64)
            .collect(),
        _ => (0..json["nodes"].as_array().map_or(0, Vec::len) as u64).collect(),
    };
    let mut seen = BTreeSet::new();
    while let Some(index) = stack.pop() {
        if !seen.insert(index) {
            continue;
        }
        let node = &json["nodes"][index as usize];
        if let Some(slot) = node["mesh"]
            .as_u64()
            .and_then(|m| instances.get_mut(m as usize))
        {
            let inst_count = node["extensions"]["EXT_mesh_gpu_instancing"]["attributes"]
                .as_object()
                .and_then(|attrs| attrs.values().next())
                .map(count)
                .filter(|&n| n > 0)
                .unwrap_or(1);
            *slot += inst_count;
        }
        stack.extend(
            node["children"]
                .as_array()
                .into_iter()
                .flatten()
                .filter_map(Value::as_u64),
        );
    }
    // The images materials sample, each once.
    let mut sampled = BTreeSet::new();
    fn texture_indices(value: &Value, out: &mut BTreeSet<u64>) {
        match value {
            Value::Object(map) => {
                for (key, item) in map {
                    match item["index"].as_u64() {
                        Some(index) if key.ends_with("Texture") => {
                            out.insert(index);
                        }
                        _ => texture_indices(item, out),
                    }
                }
            }
            Value::Array(items) => items.iter().for_each(|item| texture_indices(item, out)),
            _ => {}
        }
    }
    let mut textures = BTreeSet::new();
    texture_indices(&json["materials"], &mut textures);
    for texture in textures {
        let texture = &json["textures"][texture as usize];
        // An extension's image is what a renderer holds, over its fallback.
        let extensions = &texture["extensions"];
        if let Some(image) = extensions["KHR_texture_basisu"]["source"]
            .as_u64()
            .or(extensions["EXT_texture_webp"]["source"].as_u64())
            .or(texture["source"].as_u64())
        {
            sampled.insert(image);
        }
    }
    let (mut texture_bytes, mut max_edge) = (0u64, 0u32);
    for &image in &sampled {
        let view = &json["bufferViews"][json["images"][image as usize]["bufferView"]
            .as_u64()
            .ok_or_else(|| format!("image {image} is not embedded"))?
            as usize];
        let start = view["byteOffset"].as_u64().unwrap_or(0) as usize;
        let len = view["byteLength"].as_u64().unwrap_or(0) as usize;
        let data = start
            .checked_add(len)
            .and_then(|end| bin.get(start..end))
            .ok_or_else(|| format!("image {image} lies outside the binary chunk"))?;
        // PNG, JPEG and WebP decode to RGBA8 with a full mip chain; a KTX2
        // image is held as its format and level count say.
        let (width, height, resident) = if ktx2::is_ktx2(data) {
            let header = ktx2::header(data)?;
            (header.width, header.height.max(1), header.resident_bytes())
        } else {
            let (width, height) = ba_imaging::texture_cap::encoded_dimensions(data)
                .map_err(|e| format!("image {image}: {e}"))?;
            (
                width,
                height,
                ktx2::level_bytes(width, height, 0, (1, 1), 1, 4),
            )
        };
        texture_bytes = texture_bytes.saturating_add(resident);
        max_edge = max_edge.max(width.max(height));
    }
    Ok(json!({
        "triangles": total(&mut per_mesh.iter().zip(&instances).map(|((t, _), n)| t.saturating_mul(*n))),
        "unique_triangles": total(&mut per_mesh.iter().map(|m| m.0)),
        "primitives": total(&mut per_mesh.iter().zip(&instances).map(|((_, p), n)| p.saturating_mul(*n))),
        "materials": json["materials"].as_array().map_or(0, Vec::len),
        "textures": sampled.len(),
        "max_texture_edge": max_edge,
        "texture_bytes": texture_bytes,
        "extensions_required": json["extensionsRequired"].as_array().cloned().unwrap_or_default(),
        "total_bytes": total_bytes,
    }))
}

/// A GLB as separate files: the .gltf text naming `bin_name`, and the buffer.
pub fn split(glb: &[u8], bin_name: &str) -> Result<(Vec<u8>, Vec<u8>), String> {
    let Container { mut json, bin } = container(glb)?;
    let bin = bin.unwrap_or_default();
    match json["buffers"].as_array_mut().and_then(|b| b.first_mut()) {
        Some(buffer) => {
            // A URI reference: everything outside the unreserved set is escaped.
            let uri: String = bin_name
                .bytes()
                .map(|byte| match byte {
                    b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'~' => {
                        char::from(byte).to_string()
                    }
                    _ => format!("%{byte:02X}"),
                })
                .collect();
            buffer["uri"] = json!(uri);
            buffer["byteLength"] = json!(bin.len());
        }
        None if bin.is_empty() => {}
        None => return Err("the GLB has a binary chunk but no buffer".into()),
    }
    let text = serde_json::to_vec(&json).map_err(|e| e.to_string())?;
    Ok((text, bin))
}

/// The glTF skin as a [`Skin`] at the file's rest pose, with the matrix that
/// carries a bound vertex to where each joint holds it.
fn read_skin(
    skin: &gltf::Skin<'_>,
    buffers: &[Vec<u8>],
    rest: &[Mat4],
    parents: &[Option<usize>],
) -> Result<(Skin, Vec<Mat4>), String> {
    let up = y_up_to_z_up();
    let nodes: Vec<gltf::Node<'_>> = skin.joints().collect();
    let reader = skin.reader(|buffer| buffers.get(buffer.index()).map(Vec::as_slice));
    let inverse: Vec<Mat4> = match reader.read_inverse_bind_matrices() {
        Some(matrices) => matrices.map(|m| Mat4::from_cols_array_2d(&m)).collect(),
        None => vec![Mat4::IDENTITY; nodes.len()],
    };
    if inverse.len() != nodes.len() {
        return Err(format!(
            "skin {} has {} joint(s) and {} inverse bind matrices",
            skin.index(),
            nodes.len(),
            inverse.len()
        ));
    }
    let slot_of = |node: usize| nodes.iter().position(|joint| joint.index() == node);
    let world = |joint: &gltf::Node<'_>| up * rest[joint.index()];
    let head = |joint: &gltf::Node<'_>| world(joint).w_axis.truncate();
    let mut joints = Vec::with_capacity(nodes.len());
    for joint in &nodes {
        // The nearest ancestor that is a joint of this skin.
        let mut parent = parents[joint.index()];
        let mut steps = 0;
        let parent = loop {
            match parent {
                Some(node) if steps <= parents.len() => match slot_of(node) {
                    Some(slot) => break Some(slot),
                    None => {
                        parent = parents[node];
                        steps += 1;
                    }
                },
                _ => break None,
            }
        };
        let start = head(joint);
        let children: Vec<glam::Vec3> = joint
            .children()
            .filter(|child| slot_of(child.index()).is_some())
            .map(|child| head(&child))
            .collect();
        // A bone reaches its only child; otherwise it runs along the joint's
        // own Y for as far as its parent is away.
        let tail = match children[..] {
            [child] if child.distance(start) > 1e-4 => child,
            _ => {
                let reach = parent
                    .map(|slot| head(&nodes[slot]).distance(start))
                    .filter(|reach| *reach > 1e-4)
                    .unwrap_or(0.1);
                let along = world(joint).y_axis.truncate().normalize_or_zero();
                let along = if along == glam::Vec3::ZERO {
                    glam::Vec3::Z
                } else {
                    along
                };
                start + along * reach
            }
        };
        if !(start.is_finite() && tail.is_finite()) {
            return Err(format!("skin {} has a non-finite joint", skin.index()));
        }
        joints.push(Joint {
            name: joint
                .name()
                .filter(|name| !name.is_empty())
                .map(str::to_owned)
                .unwrap_or_else(|| format!("Bone_{}", joint.index())),
            head: start.to_array(),
            tail: tail.to_array(),
            parent,
            axes: Some(world(joint).to_scale_rotation_translation().1.normalize().to_array()),
        });
    }
    let bound = nodes
        .iter()
        .zip(&inverse)
        .map(|(joint, inverse)| rest[joint.index()] * *inverse)
        .collect();
    let name = skin
        .name()
        .filter(|name| !name.is_empty())
        .map(str::to_owned)
        .unwrap_or_else(|| format!("Armature_{}", skin.index()));
    Ok((Skin { name, joints }, bound))
}
/// One animated property of a node.
struct Curve {
    node: usize,
    property: gltf::animation::Property,
    interpolation: gltf::animation::Interpolation,
    times: Vec<f32>,
    /// Vectors are padded to four components; a cubic spline holds its
    /// in-tangent, value and out-tangent per key.
    values: Vec<[f32; 4]>,
}

impl Curve {
    fn sample(&self, time: f32) -> [f32; 4] {
        use gltf::animation::{Interpolation, Property};
        let cubic = self.interpolation == Interpolation::CubicSpline;
        let value = |key: usize| self.values[if cubic { key * 3 + 1 } else { key }];
        let last = self.times.len() - 1;
        let rotation = self.property == Property::Rotation;
        let unit = |v: [f32; 4]| {
            if rotation {
                glam::Quat::from_array(v).normalize().to_array()
            } else {
                v
            }
        };
        if time <= self.times[0] {
            return unit(value(0));
        }
        if time >= self.times[last] {
            return unit(value(last));
        }
        let next = self.times.partition_point(|at| *at <= time).clamp(1, last);
        let (t0, t1) = (self.times[next - 1], self.times[next]);
        let span = t1 - t0;
        let s = if span > 0. { (time - t0) / span } else { 0. };
        let (a, b) = (value(next - 1), value(next));
        match self.interpolation {
            Interpolation::Step => unit(a),
            Interpolation::Linear if rotation => glam::Quat::from_array(a)
                .normalize()
                .slerp(glam::Quat::from_array(b).normalize(), s)
                .to_array(),
            Interpolation::Linear => std::array::from_fn(|i| a[i] + (b[i] - a[i]) * s),
            Interpolation::CubicSpline => {
                let out = self.values[(next - 1) * 3 + 2];
                let into = self.values[next * 3];
                let (s2, s3) = (s * s, s * s * s);
                unit(std::array::from_fn(|i| {
                    (2. * s3 - 3. * s2 + 1.) * a[i]
                        + (s3 - 2. * s2 + s) * span * out[i]
                        + (-2. * s3 + 3. * s2) * b[i]
                        + (s3 - s2) * span * into[i]
                }))
            }
        }
    }
}

fn read_accessor_floats(
    acc: &gltf::Accessor<'_>,
    buffers: &[Vec<u8>],
    width: usize,
) -> Option<Vec<f32>> {
    let view = acc.view()?;
    let buf = buffers.get(view.buffer().index())?;
    let start = view.offset() + acc.offset();
    let comp_sz = acc.data_type().size();
    let elem_sz = comp_sz * width;
    let stride = view.stride().unwrap_or(elem_sz);
    let count = acc.count();
    let normalized = acc.normalized();
    let mut out = Vec::with_capacity(count * width);
    for i in 0..count {
        let base = start + i * stride;
        if base + elem_sz > buf.len() {
            return None;
        }
        for c in 0..width {
            let s = base + c * comp_sz;
            let raw = match acc.data_type() {
                gltf::accessor::DataType::I8 => f32::from(buf[s] as i8),
                gltf::accessor::DataType::U8 => f32::from(buf[s]),
                gltf::accessor::DataType::I16 => {
                    f32::from(i16::from_le_bytes([buf[s], buf[s + 1]]))
                }
                gltf::accessor::DataType::U16 => {
                    f32::from(u16::from_le_bytes([buf[s], buf[s + 1]]))
                }
                gltf::accessor::DataType::U32 => {
                    u32::from_le_bytes([buf[s], buf[s + 1], buf[s + 2], buf[s + 3]]) as f32
                }
                gltf::accessor::DataType::F32 => {
                    f32::from_le_bytes([buf[s], buf[s + 1], buf[s + 2], buf[s + 3]])
                }
            };
            let v = if normalized {
                match acc.data_type() {
                    gltf::accessor::DataType::I8 => (raw / 127.0).max(-1.0),
                    gltf::accessor::DataType::U8 => raw / 255.0,
                    gltf::accessor::DataType::I16 => (raw / 32767.0).max(-1.0),
                    gltf::accessor::DataType::U16 => raw / 65535.0,
                    _ => raw,
                }
            } else {
                raw
            };
            out.push(v);
        }
    }
    Some(out)
}

/// Read EXT_mesh_gpu_instancing TRS transforms for a node, if present.
fn read_gpu_instances(
    node_json: &Value,
    root: &Value,
    buffers: &[Vec<u8>],
) -> Result<Vec<Mat4>, String> {
    let Some(attrs) = node_json["extensions"]["EXT_mesh_gpu_instancing"]["attributes"].as_object()
    else {
        return Ok(Vec::new());
    };
    let read_acc = |key: &str, width: usize| -> Result<Option<Vec<f32>>, String> {
        let Some(idx) = attrs.get(key).and_then(Value::as_u64) else {
            return Ok(None);
        };
        let acc = &root["accessors"][idx as usize];
        let count = acc["count"].as_u64().unwrap_or(0) as usize;
        let view_idx = acc["bufferView"]
            .as_u64()
            .ok_or_else(|| format!("EXT_mesh_gpu_instancing {key} missing bufferView"))?
            as usize;
        let view = &root["bufferViews"][view_idx];
        let buf = buffers
            .get(view["buffer"].as_u64().unwrap_or(0) as usize)
            .ok_or("EXT_mesh_gpu_instancing missing buffer")?;
        let base = view["byteOffset"].as_u64().unwrap_or(0) as usize
            + acc["byteOffset"].as_u64().unwrap_or(0) as usize;
        let comp = acc["componentType"].as_u64().unwrap_or(5126);
        let csz = match comp {
            5120 | 5121 => 1,
            5122 | 5123 => 2,
            _ => 4,
        };
        let esz = width * csz;
        let stride = view["byteStride"].as_u64().unwrap_or(esz as u64) as usize;
        let norm = acc["normalized"].as_bool().unwrap_or(false);
        let mut out = Vec::with_capacity(count * width);
        for i in 0..count {
            let off = base + i * stride;
            if off + esz > buf.len() {
                return Err("EXT_mesh_gpu_instancing accessor out of bounds".into());
            }
            for c in 0..width {
                let s = off + c * csz;
                let raw = match comp {
                    5120 => f32::from(buf[s] as i8),
                    5121 => f32::from(buf[s]),
                    5122 => f32::from(i16::from_le_bytes([buf[s], buf[s + 1]])),
                    5123 => f32::from(u16::from_le_bytes([buf[s], buf[s + 1]])),
                    _ => f32::from_le_bytes([buf[s], buf[s + 1], buf[s + 2], buf[s + 3]]),
                };
                let val = if norm {
                    match comp {
                        5120 => (raw / 127.0).max(-1.0),
                        5121 => raw / 255.0,
                        5122 => (raw / 32767.0).max(-1.0),
                        5123 => raw / 65535.0,
                        _ => raw,
                    }
                } else {
                    raw
                };
                out.push(val);
            }
        }
        Ok(Some(out))
    };
    let trans = read_acc("TRANSLATION", 3)?;
    let rots = read_acc("ROTATION", 4)?;
    let scales = read_acc("SCALE", 3)?;
    let count = trans
        .as_ref()
        .map(|v| v.len() / 3)
        .or_else(|| rots.as_ref().map(|v| v.len() / 4))
        .or_else(|| scales.as_ref().map(|v| v.len() / 3))
        .unwrap_or(0);
    let mut mats = Vec::with_capacity(count);
    for i in 0..count {
        let t = trans
            .as_ref()
            .map(|v| glam::Vec3::new(v[i * 3], v[i * 3 + 1], v[i * 3 + 2]))
            .unwrap_or(glam::Vec3::ZERO);
        let r = rots
            .as_ref()
            .map(|v| {
                glam::Quat::from_xyzw(v[i * 4], v[i * 4 + 1], v[i * 4 + 2], v[i * 4 + 3])
                    .normalize()
            })
            .unwrap_or(glam::Quat::IDENTITY);
        let s = scales
            .as_ref()
            .map(|v| glam::Vec3::new(v[i * 3], v[i * 3 + 1], v[i * 3 + 2]))
            .unwrap_or(glam::Vec3::ONE);
        mats.push(Mat4::from_scale_rotation_translation(s, r, t));
    }
    Ok(mats)
}

/// One morph weight animation curve for a node.
struct MorphCurve {
    node: usize,
    target_count: usize,
    interpolation: gltf::animation::Interpolation,
    times: Vec<f32>,
    values: Vec<f32>,
}

impl MorphCurve {
    fn sample(&self, time: f32, target: usize) -> f32 {
        use gltf::animation::Interpolation;
        let k = self.target_count;
        let cubic = self.interpolation == Interpolation::CubicSpline;
        let value = |key: usize| {
            let stride = if cubic { 3 * k } else { k };
            let off = if cubic {
                key * stride + k + target
            } else {
                key * stride + target
            };
            self.values.get(off).copied().unwrap_or(0.0)
        };
        let last = self.times.len() - 1;
        if time <= self.times[0] {
            return value(0);
        }
        if time >= self.times[last] {
            return value(last);
        }
        let next = self.times.partition_point(|at| *at <= time).clamp(1, last);
        let (t0, t1) = (self.times[next - 1], self.times[next]);
        let span = t1 - t0;
        let s = if span > 0. { (time - t0) / span } else { 0. };
        let (a, b) = (value(next - 1), value(next));
        match self.interpolation {
            Interpolation::Step => a,
            Interpolation::Linear => a + (b - a) * s,
            Interpolation::CubicSpline => {
                let out = self
                    .values
                    .get((next - 1) * 3 * k + 2 * k + target)
                    .copied()
                    .unwrap_or(0.0);
                let into = self
                    .values
                    .get(next * 3 * k + target)
                    .copied()
                    .unwrap_or(0.0);
                let (s2, s3) = (s * s, s * s * s);
                (2. * s3 - 3. * s2 + 1.) * a
                    + (s3 - 2. * s2 + s) * span * out
                    + (-2. * s3 + 3. * s2) * b
                    + (s3 - s2) * span * into
            }
        }
    }
}

/// Bake the animation into each placed object's world transform, skin joint poses,
/// and morph target weights at whole frames. A frame is its number of frame times after time zero.
#[allow(clippy::too_many_arguments)]
fn bake(
    document: &gltf::Document,
    animation: &gltf::Animation<'_>,
    buffers: &[Vec<u8>],
    placed: &[(usize, Target)],
    skin_joints: &[(usize, usize, usize)],
    morphed_nodes: &[(usize, usize)],
    roots: &[usize],
    fps: f32,
    model: &mut Model,
) -> Result<(), String> {
    use gltf::animation::{Property, util::ReadOutputs};
    let label = animation
        .name()
        .filter(|name| !name.is_empty())
        .map(str::to_owned)
        .unwrap_or_else(|| format!("Animation_{}", animation.index()));
    let index = model.animations.len();
    model.animations.push(label.clone());
    let mut curves = Vec::new();
    let mut morph_curves = Vec::new();
    for channel in animation.channels() {
        let reader = channel.reader(|buffer| buffers.get(buffer.index()).map(Vec::as_slice));
        let bad = || format!("{label}: channel {} has no readable keys", channel.index());
        let times: Vec<f32> = reader.read_inputs().ok_or_else(bad)?.collect();
        let interpolation = channel.sampler().interpolation();
        let per_key = if interpolation == gltf::animation::Interpolation::CubicSpline {
            3
        } else {
            1
        };
        let rising = times.windows(2).all(|pair| pair[0] <= pair[1]);
        if times.is_empty() || !rising || times.iter().any(|t| !t.is_finite()) {
            return Err(bad());
        }
        let pad = |v: [f32; 3]| [v[0], v[1], v[2], 0.];
        match reader.read_outputs().ok_or_else(bad)? {
            ReadOutputs::Translations(values) | ReadOutputs::Scales(values) => {
                let values: Vec<[f32; 4]> = values.map(pad).collect();
                if values.len() != times.len() * per_key
                    || values.iter().flatten().any(|v| !v.is_finite())
                {
                    return Err(bad());
                }
                curves.push(Curve {
                    node: channel.target().node().index(),
                    property: channel.target().property(),
                    interpolation,
                    times,
                    values,
                });
            }
            ReadOutputs::Rotations(values) => {
                let values: Vec<[f32; 4]> = values.into_f32().collect();
                if values.len() != times.len() * per_key
                    || values.iter().flatten().any(|v| !v.is_finite())
                {
                    return Err(bad());
                }
                curves.push(Curve {
                    node: channel.target().node().index(),
                    property: channel.target().property(),
                    interpolation,
                    times,
                    values,
                });
            }
            ReadOutputs::MorphTargetWeights(values) => {
                let values: Vec<f32> = values.into_f32().collect();
                let denom = times.len() * per_key;
                if denom == 0 || !values.len().is_multiple_of(denom) || values.is_empty() {
                    return Err(bad());
                }
                let target_count = values.len() / denom;
                if values.iter().any(|v| !v.is_finite()) {
                    return Err(bad());
                }
                morph_curves.push(MorphCurve {
                    node: channel.target().node().index(),
                    target_count,
                    interpolation,
                    times,
                    values,
                });
            }
        }
    }
    if curves.is_empty() && morph_curves.is_empty() {
        return Ok(());
    }
    let start = curves
        .iter()
        .map(|t| t.times[0])
        .chain(morph_curves.iter().map(|m| m.times[0]))
        .fold(f32::INFINITY, f32::min);
    let end = curves
        .iter()
        .map(|t| t.times[t.times.len() - 1])
        .chain(morph_curves.iter().map(|m| m.times[m.times.len() - 1]))
        .fold(f32::NEG_INFINITY, f32::max);
    let first = (f64::from(start) * f64::from(fps) + 1e-3).floor() as i64;
    let last = ((f64::from(end) * f64::from(fps) - 1e-3).ceil() as i64).max(first);
    let first_frame =
        i32::try_from(first).map_err(|_| format!("{label}: it starts outside the frame range"))?;
    i32::try_from(last).map_err(|_| format!("{label}: it ends outside the frame range"))?;

    if !curves.is_empty() {
        // Parents before children, from the scene's roots.
        let nodes: Vec<gltf::Node<'_>> = document.nodes().collect();
        let mut order = Vec::new();
        let mut stack: Vec<(usize, Option<usize>)> =
            roots.iter().map(|&root| (root, None)).collect();
        while let Some((node, parent)) = stack.pop() {
            order.push((node, parent));
            stack.extend(
                nodes[node]
                    .children()
                    .map(|child| (child.index(), Some(node))),
            );
        }
        let mut moving = vec![false; nodes.len()];
        for curve in &curves {
            moving[curve.node] = true;
        }
        for &(node, parent) in &order {
            moving[node] |= parent.is_some_and(|parent| moving[parent]);
        }
        let rest: Vec<_> = nodes
            .iter()
            .map(|node| node.transform().decomposed())
            .collect();
        let up = y_up_to_z_up();
        let mut motions: Vec<Motion> = placed
            .iter()
            .filter(|(node, _)| moving[*node])
            .map(|(_, target)| Motion {
                animation: index,
                target: *target,
                first_frame,
                transforms: Vec::new(),
            })
            .collect();
        let moving_joints: Vec<(usize, usize, usize)> = skin_joints
            .iter()
            .copied()
            .filter(|(node, _, _)| moving[*node])
            .collect();
        let mut bone_motions: Vec<BoneMotion> = moving_joints
            .iter()
            .map(|&(_, skin, joint)| BoneMotion {
                animation: index,
                skin,
                joint,
                first_frame,
                transforms: Vec::new(),
            })
            .collect();
        let mut world = vec![Mat4::IDENTITY; nodes.len()];
        for frame in first..=last {
            let time = (frame as f64 / f64::from(fps)) as f32;
            let mut local = rest.clone();
            for curve in &curves {
                let value = curve.sample(time);
                let (translation, rotation, scale) = &mut local[curve.node];
                match curve.property {
                    Property::Translation => translation.copy_from_slice(&value[..3]),
                    Property::Rotation => *rotation = value,
                    Property::Scale => scale.copy_from_slice(&value[..3]),
                    Property::MorphTargetWeights => {}
                }
            }
            for &(node, parent) in &order {
                let (translation, rotation, scale) = local[node];
                let matrix = Mat4::from_scale_rotation_translation(
                    scale.into(),
                    glam::Quat::from_array(rotation),
                    translation.into(),
                );
                world[node] = parent.map_or(matrix, |parent| world[parent] * matrix);
            }
            let mut motion = motions.iter_mut();
            for (node, target) in placed.iter().filter(|(node, _)| moving[*node]) {
                let world = world[*node];
                if !world.is_finite() {
                    return Err(format!("{label}: node {node} has a non-finite transform"));
                }
                let transform = match target {
                    Target::Mesh(_) | Target::Empty(_) => up * world * up.transpose(),
                    Target::Camera(_) | Target::Light(_) => up * world,
                };
                if let Some(motion) = motion.next() {
                    motion.transforms.push(rows(transform));
                }
            }
            for (bm, &(node, _, _)) in bone_motions.iter_mut().zip(&moving_joints) {
                let w = world[node];
                if !w.is_finite() {
                    return Err(format!(
                        "{label}: joint node {node} has a non-finite transform"
                    ));
                }
                bm.transforms.push(rows(up * w));
            }
        }
        model.motions.extend(motions);
        model.bone_motions.extend(bone_motions);
    }

    for mc in &morph_curves {
        for &(node_idx, mesh_idx) in morphed_nodes {
            if node_idx != mc.node {
                continue;
            }
            let max_targets = model
                .meshes
                .get(mesh_idx)
                .map_or(0, |m| m.morph_targets.len())
                .min(mc.target_count);
            for target_idx in 0..max_targets {
                let mut weights = Vec::with_capacity((last - first + 1) as usize);
                for frame in first..=last {
                    let time = (frame as f64 / f64::from(fps)) as f32;
                    weights.push(mc.sample(time, target_idx));
                }
                model.morph_motions.push(MorphMotion {
                    animation: index,
                    mesh: mesh_idx,
                    target: target_idx,
                    first_frame,
                    weights,
                });
            }
        }
    }
    Ok(())
}
/// A GLB file of the document and its binary chunk.
pub fn pack(json: &Value, bin: &[u8]) -> Result<Vec<u8>, String> {
    let mut text = serde_json::to_vec(json).map_err(|e| e.to_string())?;
    text.resize(text.len().next_multiple_of(4), b' ');
    let bin_len = bin.len().next_multiple_of(4);
    let chunk = if bin.is_empty() { 0 } else { 8 + bin_len };
    let total = u32::try_from(12 + 8 + text.len() + chunk)
        .map_err(|_| "the GLB would exceed 4 GiB".to_string())?;
    let mut out = Vec::with_capacity(total as usize);
    out.extend(b"glTF");
    out.extend(2u32.to_le_bytes());
    out.extend(total.to_le_bytes());
    out.extend((text.len() as u32).to_le_bytes());
    out.extend(b"JSON");
    out.extend(&text);
    if !bin.is_empty() {
        out.extend((bin_len as u32).to_le_bytes());
        out.extend(b"BIN\0");
        out.extend(bin);
        out.resize(total as usize, 0);
    }
    Ok(out)
}

/// How a material slot (`baseColorTexture`, `normalTexture`, ...) reads its image.
fn slot_use(key: &str) -> TextureUse {
    let key = key.to_ascii_lowercase();
    if key.contains("normal") {
        TextureUse::Normal
    } else if ["color", "emissive", "diffuse", "specularglossiness"]
        .iter()
        .any(|k| key.contains(k))
    {
        TextureUse::Colour
    } else {
        TextureUse::Data
    }
}

/// Every texture the materials sample, with how: any `...Texture` object
/// holding an index, core and extension slots alike.
fn texture_slots(value: &Value, key: Option<&str>, out: &mut Vec<(usize, TextureUse)>) {
    match value {
        Value::Object(map) => {
            if let (Some(key), Some(index)) = (key, map.get("index").and_then(Value::as_u64))
                && key.ends_with("Texture")
            {
                out.push((index as usize, slot_use(key)));
            }
            for (k, v) in map {
                texture_slots(v, Some(k), out);
            }
        }
        Value::Array(items) => items.iter().for_each(|v| texture_slots(v, None, out)),
        _ => {}
    }
}

/// JPEG quality of a resized texture.
const IMAGE_QUALITY: u8 = 75;

/// Bring every embedded image's longest side down to `max_edge` and pack the
/// binary chunk again, every view 4-byte aligned in its original order.
/// Returns the number of images resized.
pub fn cap_textures(json: &mut Value, bin: &mut Vec<u8>, max_edge: u32) -> Result<usize, String> {
    let mut slots = Vec::new();
    texture_slots(&json["materials"], None, &mut slots);
    // An image read two ways is resized as data: no transfer, no renormalising.
    let mut uses: BTreeMap<usize, TextureUse> = BTreeMap::new();
    for (texture, usage) in slots {
        let texture = &json["textures"][texture];
        let sources = ["KHR_texture_basisu", "EXT_texture_webp", "EXT_texture_avif"]
            .iter()
            .filter_map(|name| texture["extensions"][name]["source"].as_u64())
            .chain(texture["source"].as_u64());
        for image in sources {
            uses.entry(image as usize)
                .and_modify(|previous| {
                    if *previous != usage {
                        *previous = TextureUse::Data;
                    }
                })
                .or_insert(usage);
        }
    }
    let view_bytes = |json: &Value, bin: &[u8], view: usize| -> Result<Vec<u8>, String> {
        let view = &json["bufferViews"][view];
        let start = view["byteOffset"].as_u64().unwrap_or(0) as usize;
        let len = view["byteLength"].as_u64().unwrap_or(0) as usize;
        if view["buffer"].as_u64().unwrap_or(0) != 0 {
            return Err("a view lies outside the binary chunk".into());
        }
        start
            .checked_add(len)
            .and_then(|end| bin.get(start..end))
            .map(<[u8]>::to_vec)
            .ok_or_else(|| "a view lies outside the binary chunk".to_string())
    };
    let mut replaced: BTreeMap<usize, Vec<u8>> = BTreeMap::new();
    for (index, image) in json["images"].as_array().into_iter().flatten().enumerate() {
        let name = image_name(image, index);
        let Some(view) = image["bufferView"].as_u64() else {
            return Err(format!("image '{name}' is not embedded in the file"));
        };
        let bytes = view_bytes(json, bin, view as usize)?;
        if ktx2::is_ktx2(&bytes) {
            let header = ktx2::header(&bytes).map_err(|e| format!("image '{name}': {e}"))?;
            if header.width.max(header.height.max(1)) <= max_edge {
                continue;
            }
            return Err(format!(
                "image '{name}' is KTX2 ({}x{}), which max_texture_edge ({max_edge}) cannot resize after encoding",
                header.width, header.height
            ));
        }
        let usage = uses.get(&index).copied().unwrap_or(TextureUse::Data);
        if let Some(smaller) = cap_texture(&bytes, max_edge, usage, IMAGE_QUALITY)
            .map_err(|e| format!("image '{name}': {e}"))?
        {
            replaced.insert(view as usize, smaller);
        }
    }
    if replaced.is_empty() {
        return Ok(0);
    }
    // Its extension addresses buffer ranges of its own, which moving views would break.
    let used = |name: &str| {
        json["extensionsUsed"]
            .as_array()
            .is_some_and(|list| list.iter().any(|entry| entry == name))
    };
    if used("EXT_meshopt_compression") {
        return Err(
            "max_texture_edge cannot repack a file that uses EXT_meshopt_compression".into(),
        );
    }
    let resized = replaced.len();
    let count = json["bufferViews"].as_array().map_or(0, Vec::len);
    let mut order: Vec<usize> = (0..count)
        .filter(|&view| json["bufferViews"][view]["buffer"].as_u64().unwrap_or(0) == 0)
        .collect();
    order.sort_by_key(|&view| {
        json["bufferViews"][view]["byteOffset"]
            .as_u64()
            .unwrap_or(0)
    });
    let mut packed = Vec::new();
    for view in order {
        let bytes = match replaced.remove(&view) {
            Some(bytes) => bytes,
            None => view_bytes(json, bin, view)?,
        };
        packed.resize(packed.len().next_multiple_of(4), 0);
        json["bufferViews"][view]["byteOffset"] = json!(packed.len());
        json["bufferViews"][view]["byteLength"] = json!(bytes.len());
        packed.extend_from_slice(&bytes);
    }
    packed.resize(packed.len().next_multiple_of(4), 0);
    json["buffers"][0]["byteLength"] = json!(packed.len());
    *bin = packed;
    Ok(resized)
}
