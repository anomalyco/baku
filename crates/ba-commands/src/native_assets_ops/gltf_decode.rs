//! Pre-decoding for glTF 2.0 geometry compression, quantization, and pointer channels:
//! - `EXT_meshopt_compression` & `KHR_meshopt_compression` (ATTRIBUTES, TRIANGLES, INDICES + filters)
//! - `KHR_draco_mesh_compression` (via `draco_gltf`)
//! - `KHR_mesh_quantization` (dequantizing integer POSITION/NORMAL/TANGENT/TEXCOORD/COLOR/WEIGHTS/morph targets)
//! - `KHR_animation_pointer` channel extraction (so `gltf::Document::from_json` never rejects `"path": "pointer"`)

use base64::Engine;
use draco_gltf::{
    ComponentType as DracoType, DecodeLimits, DracoPrimitiveContract, DracoPrimitiveExtension,
    JsonValue, PrimitiveMode,
};
use meshoptimizer as meshopt;
use serde_json::{Value, json};
use std::collections::HashSet;

const KHR_DRACO: &str = "KHR_draco_mesh_compression";
const EXT_MESHOPT: &str = "EXT_meshopt_compression";
const KHR_MESHOPT: &str = "KHR_meshopt_compression";
const KHR_QUANT: &str = "KHR_mesh_quantization";

/// A `KHR_animation_pointer` channel stripped before `gltf::json::Root` deserialization.
#[allow(dead_code)]
#[derive(Clone, Debug)]
pub struct PointerChannel {
    pub animation: usize,
    pub sampler: usize,
    pub pointer: String,
}

/// Extensions that our native glTF reader genuinely decodes or handles without silent data loss.
pub const SUPPORTED_REQUIRED_EXTENSIONS: &[&str] = &[
    "KHR_draco_mesh_compression",
    "EXT_meshopt_compression",
    "KHR_meshopt_compression",
    "KHR_mesh_quantization",
    "KHR_texture_transform",
    "KHR_lights_punctual",
    "EXT_texture_webp",
    "KHR_texture_basisu",
    "KHR_materials_unlit",
    "KHR_materials_emissive_strength",
    "KHR_materials_clearcoat",
    "KHR_materials_transmission",
    "KHR_materials_volume",
    "KHR_materials_sheen",
    "KHR_materials_specular",
    "KHR_materials_ior",
    "KHR_materials_anisotropy",
    "KHR_materials_iridescence",
    "KHR_materials_dispersion",
    "KHR_materials_pbrSpecularGlossiness",
    "KHR_materials_variants",
    "EXT_mesh_gpu_instancing",
    "KHR_animation_pointer",
    "KHR_gaussian_splatting",
];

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

fn load_uri(uri: &str, load: &dyn Fn(&str) -> Result<Vec<u8>, String>) -> Result<Vec<u8>, String> {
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

fn decode_meshopt_indices(
    out: &mut [u8],
    count: usize,
    stride: usize,
    source: &[u8],
    triangles: bool,
) -> Result<(), String> {
    match stride {
        2 => {
            let mut dst = vec![0u16; count];
            let res = if triangles {
                meshopt::decode_index_buffer(&mut dst, count, source, source.len())
            } else {
                meshopt::decode_index_sequence(&mut dst, count, source, source.len())
            };
            res.map_err(|e| format!("{e}"))?;
            for (chunk, val) in out.as_chunks_mut::<2>().0.iter_mut().zip(dst) {
                chunk.copy_from_slice(&val.to_le_bytes());
            }
            Ok(())
        }
        4 => {
            let mut dst = vec![0u32; count];
            let res = if triangles {
                meshopt::decode_index_buffer(&mut dst, count, source, source.len())
            } else {
                meshopt::decode_index_sequence(&mut dst, count, source, source.len())
            };
            res.map_err(|e| format!("{e}"))?;
            for (chunk, val) in out.as_chunks_mut::<4>().0.iter_mut().zip(dst) {
                chunk.copy_from_slice(&val.to_le_bytes());
            }
            Ok(())
        }
        _ => Err(format!("unsupported meshopt index stride {stride}")),
    }
}

fn component_size(code: u64) -> Option<usize> {
    match code {
        5120 | 5121 => Some(1),
        5122 | 5123 => Some(2),
        5125 | 5126 => Some(4),
        _ => None,
    }
}

fn type_width(kind: &str) -> Option<usize> {
    match kind {
        "SCALAR" => Some(1),
        "VEC2" => Some(2),
        "VEC3" => Some(3),
        "VEC4" | "MAT2" => Some(4),
        "MAT3" => Some(9),
        "MAT4" => Some(16),
        _ => None,
    }
}

fn read_component_as_f32(code: u64, bytes: &[u8], normalized: bool) -> f32 {
    let raw = match code {
        5120 => f32::from(bytes[0] as i8),
        5121 => f32::from(bytes[0]),
        5122 => f32::from(i16::from_le_bytes([bytes[0], bytes[1]])),
        5123 => f32::from(u16::from_le_bytes([bytes[0], bytes[1]])),
        5125 => u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]) as f32,
        5126 => f32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]),
        _ => 0.0,
    };
    if !normalized {
        return raw;
    }
    match code {
        5120 => (raw / 127.0).max(-1.0),
        5121 => raw / 255.0,
        5122 => (raw / 32767.0).max(-1.0),
        5123 => raw / 65535.0,
        _ => raw,
    }
}

fn draco_component_to_gltf(kind: DracoType) -> Result<u64, String> {
    match kind {
        DracoType::I8 => Ok(5120),
        DracoType::U8 => Ok(5121),
        DracoType::I16 => Ok(5122),
        DracoType::U16 => Ok(5123),
        DracoType::U32 => Ok(5125),
        DracoType::F32 => Ok(5126),
        other => Err(format!("unsupported Draco component type {other:?}")),
    }
}

fn append_aligned(buf: &mut Vec<u8>, bytes: &[u8]) -> usize {
    let aligned = buf.len().next_multiple_of(4);
    buf.resize(aligned, 0);
    let offset = buf.len();
    buf.extend_from_slice(bytes);
    offset
}

/// Load all buffers referenced by `json` (respecting meshopt fallback buffers),
/// expand `EXT_meshopt_compression`/`KHR_meshopt_compression`, `KHR_draco_mesh_compression`,
/// and `KHR_mesh_quantization` into standard uncompressed glTF buffers/views/accessors,
/// and extract any `KHR_animation_pointer` channels so `gltf::Document::from_json` succeeds.
pub fn expand(
    json: &mut Value,
    mut bin: Option<Vec<u8>>,
    load: &dyn Fn(&str) -> Result<Vec<u8>, String>,
) -> Result<(Vec<Vec<u8>>, Vec<PointerChannel>), String> {
    // 1. Load raw buffers; meshopt fallback buffers have no uri/bin and hold no raw data.
    let mut buffers: Vec<Vec<u8>> = Vec::new();
    let buffer_defs = json["buffers"].as_array().cloned().unwrap_or_default();
    for (index, bdef) in buffer_defs.iter().enumerate() {
        let declared = bdef["byteLength"].as_u64().unwrap_or(0) as usize;
        let is_fallback = bdef["extensions"][EXT_MESHOPT]["fallback"]
            .as_bool()
            .unwrap_or(false)
            || bdef["extensions"][KHR_MESHOPT]["fallback"]
                .as_bool()
                .unwrap_or(false);
        let data = match bdef["uri"].as_str() {
            Some(uri) => load_uri(uri, load).map_err(|e| format!("buffer {index}: {e}"))?,
            None => {
                if index == 0 && bin.is_some() {
                    bin.take().unwrap()
                } else if is_fallback {
                    Vec::new()
                } else {
                    return Err(format!("buffer {index} has no data"));
                }
            }
        };
        if !is_fallback && data.len() < declared {
            return Err(format!("buffer {index} is shorter than it declares"));
        }
        buffers.push(data);
    }

    // Extra buffer for decoded meshopt / draco / dequantized bytes.
    let mut decoded_buf: Vec<u8> = Vec::new();
    let decoded_buf_idx = buffers.len();
    let mut used_decoded_buf = false;

    // 2. Decode EXT_meshopt_compression / KHR_meshopt_compression bufferViews.
    if let Some(views) = json.get_mut("bufferViews").and_then(Value::as_array_mut) {
        for (index, view) in views.iter_mut().enumerate() {
            let ext = view["extensions"]
                .get(EXT_MESHOPT)
                .or_else(|| view["extensions"].get(KHR_MESHOPT))
                .cloned();
            let Some(ext) = ext else { continue };
            let src_buf_idx = ext["buffer"]
                .as_u64()
                .ok_or_else(|| format!("bufferView {index} meshopt missing buffer"))?
                as usize;
            let src_offset = ext["byteOffset"].as_u64().unwrap_or(0) as usize;
            let src_len = ext["byteLength"]
                .as_u64()
                .ok_or_else(|| format!("bufferView {index} meshopt missing byteLength"))?
                as usize;
            let stride = ext["byteStride"]
                .as_u64()
                .ok_or_else(|| format!("bufferView {index} meshopt missing byteStride"))?
                as usize;
            let count = ext["count"]
                .as_u64()
                .ok_or_else(|| format!("bufferView {index} meshopt missing count"))?
                as usize;
            let mode = ext["mode"]
                .as_str()
                .ok_or_else(|| format!("bufferView {index} meshopt missing mode"))?;
            let src_buf = buffers
                .get(src_buf_idx)
                .ok_or_else(|| format!("bufferView {index} meshopt names missing buffer"))?;
            let end = src_offset
                .checked_add(src_len)
                .ok_or_else(|| format!("bufferView {index} meshopt offset overflow"))?;
            let stream = src_buf
                .get(src_offset..end)
                .ok_or_else(|| format!("bufferView {index} meshopt stream outside buffer"))?;
            let size = count
                .checked_mul(stride)
                .ok_or_else(|| format!("bufferView {index} meshopt size overflow"))?;
            let mut out = vec![0u8; size];
            match mode {
                "ATTRIBUTES" => {
                    if !(4..=256).contains(&stride) || !stride.is_multiple_of(4) {
                        return Err(format!(
                            "bufferView {index} has invalid meshopt attribute stride {stride}"
                        ));
                    }
                    meshopt::decode_vertex_buffer(&mut out, count, stride, stream, stream.len())
                        .map_err(|e| format!("bufferView {index} meshopt: {e}"))?;
                    let filter = ext["filter"].as_str().unwrap_or("NONE");
                    match filter {
                        "NONE" => {}
                        "OCTAHEDRAL" => meshopt::decode_filter_oct(&mut out, count, stride)
                            .map_err(|e| format!("bufferView {index} meshopt filter: {e}"))?,
                        "QUATERNION" => meshopt::decode_filter_quat(&mut out, count, stride)
                            .map_err(|e| format!("bufferView {index} meshopt filter: {e}"))?,
                        "EXPONENTIAL" => meshopt::decode_filter_exp(&mut out, count, stride)
                            .map_err(|e| format!("bufferView {index} meshopt filter: {e}"))?,
                        "COLOR" => meshopt::decode_filter_color(&mut out, count, stride)
                            .map_err(|e| format!("bufferView {index} meshopt filter: {e}"))?,
                        other => {
                            return Err(format!(
                                "bufferView {index} has unknown meshopt filter '{other}'"
                            ));
                        }
                    }
                }
                "TRIANGLES" | "INDICES" => {
                    if stride != 2 && stride != 4 {
                        return Err(format!(
                            "bufferView {index} has invalid meshopt index stride {stride}"
                        ));
                    }
                    if mode == "TRIANGLES" && !count.is_multiple_of(3) {
                        return Err(format!(
                            "bufferView {index} has {count} triangle indices, not a multiple of 3"
                        ));
                    }
                    decode_meshopt_indices(&mut out, count, stride, stream, mode == "TRIANGLES")?;
                }
                other => {
                    return Err(format!(
                        "bufferView {index} has unknown meshopt mode '{other}'"
                    ));
                }
            }
            let offset = append_aligned(&mut decoded_buf, &out);
            used_decoded_buf = true;
            view["buffer"] = json!(decoded_buf_idx);
            view["byteOffset"] = json!(offset);
            view["byteLength"] = json!(out.len());
            if let Some(exts) = view.get_mut("extensions").and_then(Value::as_object_mut) {
                exts.remove(EXT_MESHOPT);
                exts.remove(KHR_MESHOPT);
                if exts.is_empty()
                    && let Some(obj) = view.as_object_mut()
                {
                    obj.remove("extensions");
                }
            }
        }
    }

    // Helper to look up a bufferView slice across both original buffers and decoded_buf.
    let get_view_slice = |json: &Value,
                          buffers: &[Vec<u8>],
                          decoded_buf: &[u8],
                          view_idx: usize|
     -> Result<Vec<u8>, String> {
        let view = json["bufferViews"]
            .get(view_idx)
            .ok_or_else(|| format!("missing bufferView {view_idx}"))?;
        let b_idx = view["buffer"].as_u64().unwrap_or(0) as usize;
        let offset = view["byteOffset"].as_u64().unwrap_or(0) as usize;
        let len = view["byteLength"].as_u64().unwrap_or(0) as usize;
        let buf = if b_idx == decoded_buf_idx {
            decoded_buf
        } else {
            buffers
                .get(b_idx)
                .map(Vec::as_slice)
                .ok_or_else(|| format!("bufferView {view_idx} names missing buffer {b_idx}"))?
        };
        let end = offset
            .checked_add(len)
            .ok_or_else(|| format!("bufferView {view_idx} offset overflow"))?;
        buf.get(offset..end)
            .map(<[u8]>::to_vec)
            .ok_or_else(|| format!("bufferView {view_idx} lies outside its buffer"))
    };

    // 3. Decode KHR_draco_mesh_compression primitives.
    let mesh_count = json["meshes"].as_array().map_or(0, Vec::len);
    for m_idx in 0..mesh_count {
        let prim_count = json["meshes"][m_idx]["primitives"]
            .as_array()
            .map_or(0, Vec::len);
        for p_idx in 0..prim_count {
            let ext_val = json["meshes"][m_idx]["primitives"][p_idx]["extensions"][KHR_DRACO].clone();
            if !ext_val.is_object() {
                continue;
            }
            let text = serde_json::to_vec(&ext_val)
                .map_err(|e| format!("mesh {m_idx} primitive {p_idx} Draco JSON: {e}"))?;
            let parsed = JsonValue::parse(&text)
                .map_err(|e| format!("mesh {m_idx} primitive {p_idx} Draco parse: {e}"))?;
            let extension = DracoPrimitiveExtension::from_json(&parsed)
                .map_err(|e| format!("mesh {m_idx} primitive {p_idx} Draco ext: {e}"))?;
            let payload = get_view_slice(json, &buffers, &decoded_buf, extension.buffer_view())?;
            let mut limits = DecodeLimits::default();
            limits.max_points = 1 << 28;
            limits.max_faces = 1 << 28;
            limits.max_decoded_bytes = 1 << 30;
            let mut contract = DracoPrimitiveContract::new()
                .with_limits(limits)
                .with_mesh_quantization(true);
            let prim_val = json["meshes"][m_idx]["primitives"][p_idx].clone();
            if let Some(mode) = prim_val["mode"].as_u64() {
                let mode = PrimitiveMode::from_gltf(
                    u32::try_from(mode)
                        .map_err(|_| format!("mesh {m_idx} primitive {p_idx}: invalid mode"))?,
                )
                .ok_or_else(|| format!("mesh {m_idx} primitive {p_idx}: invalid mode {mode}"))?;
                contract = contract.with_mode(mode);
            }
            if let Some(attrs) = prim_val["attributes"].as_object() {
                for (semantic, acc_val) in attrs {
                    let acc_idx = acc_val.as_u64().ok_or_else(|| {
                        format!("mesh {m_idx} primitive {p_idx}: invalid attribute accessor")
                    })? as usize;
                    let acc = &json["accessors"][acc_idx];
                    let count = acc["count"].as_u64().unwrap_or(0);
                    let normalized = acc["normalized"].as_bool().unwrap_or(false);
                    contract = contract.with_attribute(semantic.clone(), count, normalized);
                }
            }
            if let Some(idx_acc) = prim_val["indices"].as_u64() {
                let count = json["accessors"][idx_acc as usize]["count"]
                    .as_u64()
                    .unwrap_or(0);
                contract = contract.with_indices(count);
            }
            let geometry = extension
                .decode(&payload, &contract)
                .map_err(|e| format!("mesh {m_idx} primitive {p_idx} Draco decode: {e}"))?;

            // Write decoded indices into decoded_buf and create a fresh bufferView + accessor.
            if let Some(indices) = geometry.indices() {
                let comp = draco_component_to_gltf(indices.component_type())?;
                let bytes = indices.bytes();
                let offset = append_aligned(&mut decoded_buf, bytes);
                used_decoded_buf = true;
                let view_idx = push_array(
                    json,
                    "bufferViews",
                    json!({
                        "buffer": decoded_buf_idx,
                        "byteOffset": offset,
                        "byteLength": bytes.len(),
                        "target": 34963
                    }),
                );
                let new_acc = json!({
                    "bufferView": view_idx,
                    "componentType": comp,
                    "count": indices.count(),
                    "type": "SCALAR"
                });
                let acc_idx = if let Some(orig) = prim_val["indices"].as_u64() {
                    let orig = orig as usize;
                    if json["accessors"][orig]["bufferView"].is_null() {
                        json["accessors"][orig] = new_acc;
                        orig
                    } else {
                        push_array(json, "accessors", new_acc)
                    }
                } else {
                    push_array(json, "accessors", new_acc)
                };
                json["meshes"][m_idx]["primitives"][p_idx]["indices"] = json!(acc_idx);
            }

            // Write each decoded attribute into decoded_buf and create a fresh bufferView + accessor.
            for attr in geometry.attributes() {
                let semantic = attr.semantic();
                let comp = draco_component_to_gltf(attr.component_type())?;
                let kind = match attr.components() {
                    1 => "SCALAR",
                    2 => "VEC2",
                    3 => "VEC3",
                    4 => "VEC4",
                    other => {
                        return Err(format!(
                            "mesh {m_idx} primitive {p_idx} Draco attribute '{semantic}' has {other} components"
                        ));
                    }
                };
                // Check if the original accessor declared `normalized: true`.
                let orig_normalized = prim_val["attributes"][semantic]
                    .as_u64()
                    .and_then(|i| json["accessors"][i as usize]["normalized"].as_bool())
                    .unwrap_or(false);
                let bytes = attr.bytes();
                let offset = append_aligned(&mut decoded_buf, bytes);
                used_decoded_buf = true;
                let view_idx = push_array(
                    json,
                    "bufferViews",
                    json!({
                        "buffer": decoded_buf_idx,
                        "byteOffset": offset,
                        "byteLength": bytes.len(),
                        "target": 34962
                    }),
                );
                let mut acc = json!({
                    "bufferView": view_idx,
                    "componentType": comp,
                    "count": attr.count(),
                    "type": kind
                });
                if orig_normalized {
                    acc["normalized"] = json!(true);
                }
                // Compute min/max for POSITION so glTF validation passes.
                if semantic == "POSITION" && comp == 5126 && attr.components() == 3 {
                    compute_vec3_minmax(bytes, &mut acc);
                }
                let acc_idx = if let Some(orig) = prim_val["attributes"][semantic].as_u64() {
                    let orig = orig as usize;
                    if json["accessors"][orig]["bufferView"].is_null() {
                        json["accessors"][orig] = acc;
                        orig
                    } else {
                        push_array(json, "accessors", acc)
                    }
                } else {
                    push_array(json, "accessors", acc)
                };
                json["meshes"][m_idx]["primitives"][p_idx]["attributes"][semantic] = json!(acc_idx);
            }

            // Remove KHR_draco_mesh_compression from primitive extensions.
            if let Some(exts) = json["meshes"][m_idx]["primitives"][p_idx]
                .get_mut("extensions")
                .and_then(Value::as_object_mut)
            {
                exts.remove(KHR_DRACO);
                if exts.is_empty()
                    && let Some(prim_obj) = json["meshes"][m_idx]["primitives"][p_idx].as_object_mut()
                {
                    prim_obj.remove("extensions");
                }
            }
        }
    }

    // 4. Dequantize KHR_mesh_quantization (or quantized Draco) accessors to F32 so
    // `gltf::Document` validation and every downstream accessor reader accept them cleanly.
    // Collect all (accessor_idx, needs_minmax) for attributes/morph targets needing float conversion.
    let mut dequant_map: std::collections::HashMap<usize, usize> = std::collections::HashMap::new();
    let mesh_count = json["meshes"].as_array().map_or(0, Vec::len);
    for m_idx in 0..mesh_count {
        let prim_count = json["meshes"][m_idx]["primitives"]
            .as_array()
            .map_or(0, Vec::len);
        for p_idx in 0..prim_count {
            // Primitive attributes
            let attrs: Vec<(String, usize)> = json["meshes"][m_idx]["primitives"][p_idx]
                ["attributes"]
                .as_object()
                .into_iter()
                .flatten()
                .filter_map(|(k, v)| v.as_u64().map(|i| (k.clone(), i as usize)))
                .collect();
            for (semantic, acc_idx) in attrs {
                let comp = json["accessors"][acc_idx]["componentType"]
                    .as_u64()
                    .unwrap_or(5126);
                let needs_f32 = match semantic.as_str() {
                    "POSITION" | "NORMAL" | "TANGENT" => comp != 5126,
                    k if k.starts_with("TEXCOORD_") => !matches!(comp, 5121 | 5123 | 5126),
                    k if k.starts_with("COLOR_") => !matches!(comp, 5121 | 5123 | 5126),
                    k if k.starts_with("WEIGHTS_") => !matches!(comp, 5121 | 5123 | 5126),
                    _ => false,
                };
                if needs_f32 {
                    let new_idx = dequantize_accessor(
                        json,
                        &buffers,
                        &mut decoded_buf,
                        decoded_buf_idx,
                        acc_idx,
                        semantic == "POSITION",
                        &mut dequant_map,
                    )?;
                    used_decoded_buf = true;
                    json["meshes"][m_idx]["primitives"][p_idx]["attributes"][&semantic] =
                        json!(new_idx);
                }
            }
            // Morph targets
            let target_count = json["meshes"][m_idx]["primitives"][p_idx]["targets"]
                .as_array()
                .map_or(0, Vec::len);
            for t_idx in 0..target_count {
                let t_attrs: Vec<(String, usize)> = json["meshes"][m_idx]["primitives"][p_idx]
                    ["targets"][t_idx]
                    .as_object()
                    .into_iter()
                    .flatten()
                    .filter_map(|(k, v)| v.as_u64().map(|i| (k.clone(), i as usize)))
                    .collect();
                for (semantic, acc_idx) in t_attrs {
                    let comp = json["accessors"][acc_idx]["componentType"]
                        .as_u64()
                        .unwrap_or(5126);
                    if matches!(semantic.as_str(), "POSITION" | "NORMAL" | "TANGENT") && comp != 5126
                    {
                        let new_idx = dequantize_accessor(
                            json,
                            &buffers,
                            &mut decoded_buf,
                            decoded_buf_idx,
                            acc_idx,
                            semantic == "POSITION",
                            &mut dequant_map,
                        )?;
                        used_decoded_buf = true;
                        json["meshes"][m_idx]["primitives"][p_idx]["targets"][t_idx][&semantic] =
                            json!(new_idx);
                    }
                }
            }
        }
    }

    // 5. Ensure POSITION accessors always have min/max (some Draco/quantized files omit them).
    let mut pos_accessors = HashSet::new();
    for mesh in json["meshes"].as_array().into_iter().flatten() {
        for prim in mesh["primitives"].as_array().into_iter().flatten() {
            if let Some(idx) = prim["attributes"]["POSITION"].as_u64() {
                pos_accessors.insert(idx as usize);
            }
        }
    }
    for acc_idx in pos_accessors {
        let missing = json["accessors"][acc_idx]["min"].is_null()
            || json["accessors"][acc_idx]["max"].is_null();
        if missing
            && json["accessors"][acc_idx]["componentType"].as_u64() == Some(5126)
            && json["accessors"][acc_idx]["type"].as_str() == Some("VEC3")
            && let Some(view_idx) = json["accessors"][acc_idx]["bufferView"].as_u64()
            && let Ok(slice) = get_view_slice(json, &buffers, &decoded_buf, view_idx as usize)
        {
            let count = json["accessors"][acc_idx]["count"].as_u64().unwrap_or(0) as usize;
            let byte_offset = json["accessors"][acc_idx]["byteOffset"].as_u64().unwrap_or(0) as usize;
            let stride = json["bufferViews"][view_idx as usize]["byteStride"]
                .as_u64()
                .unwrap_or(12) as usize;
            let stride = stride.max(12);
            let mut min = [f32::INFINITY; 3];
            let mut max = [f32::NEG_INFINITY; 3];
            let mut valid = count > 0;
            for i in 0..count {
                let start = byte_offset + i * stride;
                if start + 12 > slice.len() {
                    valid = false;
                    break;
                }
                for c in 0..3 {
                    let v = f32::from_le_bytes(
                        slice[start + c * 4..start + (c + 1) * 4]
                            .try_into()
                            .unwrap(),
                    );
                    if v.is_finite() {
                        min[c] = min[c].min(v);
                        max[c] = max[c].max(v);
                    }
                }
            }
            if valid && min[0].is_finite() {
                json["accessors"][acc_idx]["min"] = json!(min);
                json["accessors"][acc_idx]["max"] = json!(max);
            }
        }
    }

    // 6. Finalize buffers list and update json["buffers"] if decoded_buf was used.
    if used_decoded_buf {
        decoded_buf.resize(decoded_buf.len().next_multiple_of(4), 0);
        let len = decoded_buf.len();
        buffers.push(decoded_buf);
        push_array(json, "buffers", json!({"byteLength": len}));
    }
    // Strip meshopt fallback flags & ensure any empty fallback buffer still validates if unreferenced.
    let referenced_bufs: HashSet<usize> = json["bufferViews"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|v| v["buffer"].as_u64().map(|b| b as usize))
        .collect();
    if let Some(bufs) = json.get_mut("buffers").and_then(Value::as_array_mut) {
        for (i, bdef) in bufs.iter_mut().enumerate() {
            if let Some(exts) = bdef.get_mut("extensions").and_then(Value::as_object_mut) {
                exts.remove(EXT_MESHOPT);
                exts.remove(KHR_MESHOPT);
                if exts.is_empty()
                    && let Some(obj) = bdef.as_object_mut()
                {
                    obj.remove("extensions");
                }
            }
            if buffers[i].is_empty() {
                let declared = bdef["byteLength"].as_u64().unwrap_or(0) as usize;
                if referenced_bufs.contains(&i) {
                    buffers[i].resize(declared, 0);
                } else {
                    buffers[i].resize(4, 0);
                    bdef["byteLength"] = json!(4);
                }
            }
        }
    }

    // 7. Extract KHR_animation_pointer channels before `gltf::json::Root` deserialization.
    let mut pointer_channels = Vec::new();
    if let Some(anims) = json.get_mut("animations").and_then(Value::as_array_mut) {
        for (anim_idx, anim) in anims.iter_mut().enumerate() {
            if let Some(channels) = anim.get_mut("channels").and_then(Value::as_array_mut) {
                let mut kept = Vec::with_capacity(channels.len());
                for ch in channels.drain(..) {
                    if ch["target"]["path"].as_str() == Some("pointer") {
                        if let (Some(sampler), Some(ptr)) = (
                            ch["sampler"].as_u64(),
                            ch["target"]["extensions"]["KHR_animation_pointer"]["pointer"].as_str(),
                        ) {
                            pointer_channels.push(PointerChannel {
                                animation: anim_idx,
                                sampler: sampler as usize,
                                pointer: ptr.to_owned(),
                            });
                        }
                    } else {
                        kept.push(ch);
                    }
                }
                *channels = kept;
            }
        }
    }

    // 8. Clean up decoded geometry extensions from extensionsUsed so gltf::Document validates.
    if let Some(used) = json.get_mut("extensionsUsed").and_then(Value::as_array_mut) {
        used.retain(|v| {
            !matches!(
                v.as_str(),
                Some(KHR_DRACO | EXT_MESHOPT | KHR_MESHOPT | KHR_QUANT)
            )
        });
    }

    Ok((buffers, pointer_channels))
}

fn push_array(root: &mut Value, key: &str, item: Value) -> usize {
    if !root[key].is_array() {
        root[key] = json!([]);
    }
    let list = root[key].as_array_mut().expect("array ensured");
    list.push(item);
    list.len() - 1
}

fn compute_vec3_minmax(bytes: &[u8], acc: &mut Value) {
    let mut min = [f32::INFINITY; 3];
    let mut max = [f32::NEG_INFINITY; 3];
    let mut any = false;
    for chunk in bytes.as_chunks::<12>().0 {
        for c in 0..3 {
            let v = f32::from_le_bytes(chunk[c * 4..(c + 1) * 4].try_into().unwrap());
            if v.is_finite() {
                min[c] = min[c].min(v);
                max[c] = max[c].max(v);
                any = true;
            }
        }
    }
    if any {
        acc["min"] = json!(min);
        acc["max"] = json!(max);
    }
}

fn dequantize_accessor(
    json: &mut Value,
    buffers: &[Vec<u8>],
    decoded_buf: &mut Vec<u8>,
    decoded_buf_idx: usize,
    acc_idx: usize,
    with_minmax: bool,
    cache: &mut std::collections::HashMap<usize, usize>,
) -> Result<usize, String> {
    if let Some(&mapped) = cache.get(&acc_idx) {
        return Ok(mapped);
    }
    let acc = json["accessors"]
        .get(acc_idx)
        .ok_or_else(|| format!("missing accessor {acc_idx}"))?
        .clone();
    let count = acc["count"].as_u64().unwrap_or(0) as usize;
    let kind = acc["type"].as_str().unwrap_or("");
    let width = type_width(kind).ok_or_else(|| format!("accessor {acc_idx} invalid type '{kind}'"))?;
    let comp = acc["componentType"].as_u64().unwrap_or(0);
    let comp_sz = component_size(comp)
        .ok_or_else(|| format!("accessor {acc_idx} invalid componentType {comp}"))?;
    let normalized = acc["normalized"].as_bool().unwrap_or(false);
    let mut floats = vec![0.0f32; count * width];

    if let Some(view_idx) = acc["bufferView"].as_u64() {
        let view = json["bufferViews"]
            .get(view_idx as usize)
            .ok_or_else(|| format!("accessor {acc_idx} missing bufferView {view_idx}"))?;
        let b_idx = view["buffer"].as_u64().unwrap_or(0) as usize;
        let v_off = view["byteOffset"].as_u64().unwrap_or(0) as usize;
        let v_len = view["byteLength"].as_u64().unwrap_or(0) as usize;
        let elem_sz = width * comp_sz;
        let stride = match view["byteStride"].as_u64().unwrap_or(0) as usize {
            0 => elem_sz,
            s if s < elem_sz => {
                return Err(format!("accessor {acc_idx} byteStride {s} < element size {elem_sz}"));
            }
            s => s,
        };
        let a_off = acc["byteOffset"].as_u64().unwrap_or(0) as usize;
        let buf = if b_idx == decoded_buf_idx {
            decoded_buf.as_slice()
        } else {
            buffers
                .get(b_idx)
                .map(Vec::as_slice)
                .ok_or_else(|| format!("accessor {acc_idx} missing buffer {b_idx}"))?
        };
        let view_slice = buf
            .get(v_off..v_off + v_len)
            .ok_or_else(|| format!("accessor {acc_idx} bufferView outside buffer"))?;
        for i in 0..count {
            let base = a_off + i * stride;
            if base + elem_sz > view_slice.len() {
                return Err(format!("accessor {acc_idx} lies outside its bufferView"));
            }
            for c in 0..width {
                let s = base + c * comp_sz;
                floats[i * width + c] =
                    read_component_as_f32(comp, &view_slice[s..s + comp_sz], normalized);
            }
        }
    }

    // Apply sparse overrides if present.
    if let Some(sparse) = acc["sparse"].as_object() {
        let scount = sparse.get("count").and_then(Value::as_u64).unwrap_or(0) as usize;
        if scount > 0 {
            let idx_obj = &sparse["indices"];
            let val_obj = &sparse["values"];
            let idx_view = idx_obj["bufferView"].as_u64().unwrap_or(0) as usize;
            let idx_off = idx_obj["byteOffset"].as_u64().unwrap_or(0) as usize;
            let idx_comp = idx_obj["componentType"].as_u64().unwrap_or(5123);
            let idx_sz = component_size(idx_comp).unwrap_or(2);
            let val_view = val_obj["bufferView"].as_u64().unwrap_or(0) as usize;
            let val_off = val_obj["byteOffset"].as_u64().unwrap_or(0) as usize;
            let read_slice = |v_idx: usize| -> Result<&[u8], String> {
                let v = &json["bufferViews"][v_idx];
                let bi = v["buffer"].as_u64().unwrap_or(0) as usize;
                let vo = v["byteOffset"].as_u64().unwrap_or(0) as usize;
                let vl = v["byteLength"].as_u64().unwrap_or(0) as usize;
                let b = if bi == decoded_buf_idx {
                    decoded_buf.as_slice()
                } else {
                    buffers
                        .get(bi)
                        .map(Vec::as_slice)
                        .ok_or_else(|| format!("sparse buffer {bi} missing"))?
                };
                b.get(vo..vo + vl)
                    .ok_or_else(|| format!("sparse bufferView {v_idx} outside buffer"))
            };
            let iv = read_slice(idx_view)?;
            let vv = read_slice(val_view)?;
            for s in 0..scount {
                let ib = idx_off + s * idx_sz;
                if ib + idx_sz > iv.len() {
                    break;
                }
                let target = match idx_comp {
                    5121 => iv[ib] as usize,
                    5123 => u16::from_le_bytes([iv[ib], iv[ib + 1]]) as usize,
                    5125 => u32::from_le_bytes([iv[ib], iv[ib + 1], iv[ib + 2], iv[ib + 3]]) as usize,
                    _ => continue,
                };
                if target >= count {
                    continue;
                }
                let vb = val_off + s * width * comp_sz;
                if vb + width * comp_sz > vv.len() {
                    break;
                }
                for c in 0..width {
                    let cs = vb + c * comp_sz;
                    floats[target * width + c] =
                        read_component_as_f32(comp, &vv[cs..cs + comp_sz], normalized);
                }
            }
        }
    }

    let mut out_bytes = Vec::with_capacity(floats.len() * 4);
    for v in &floats {
        out_bytes.extend_from_slice(&v.to_le_bytes());
    }
    let offset = append_aligned(decoded_buf, &out_bytes);
    let view_idx = push_array(
        json,
        "bufferViews",
        json!({
            "buffer": decoded_buf_idx,
            "byteOffset": offset,
            "byteLength": out_bytes.len(),
            "target": 34962
        }),
    );
    let mut new_acc = json!({
        "bufferView": view_idx,
        "componentType": 5126,
        "count": count,
        "type": kind
    });
    if with_minmax && width == 3 {
        compute_vec3_minmax(&out_bytes, &mut new_acc);
    }
    let new_idx = push_array(json, "accessors", new_acc);
    cache.insert(acc_idx, new_idx);
    Ok(new_idx)
}