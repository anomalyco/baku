//! `EXT_meshopt_compression`: meshopt v0 streams for vertex and triangle index views in
//! buffer 0, with the uncompressed layout kept on a URI-less placeholder buffer. Decoded
//! attributes are byte-identical, triangle winding is kept, and non-shrinking views stay raw.

use std::collections::{HashMap, HashSet};

use meshoptimizer as meshopt;
use serde_json::{Value, json};

use super::Result;

const ARRAY_BUFFER: usize = 34_962;
const ELEMENT_ARRAY_BUFFER: usize = 34_963;
const UNSIGNED_SHORT: u64 = 5_123;
const UNSIGNED_INT: u64 = 5_125;
const EXTENSION: &str = "EXT_meshopt_compression";

/// Encoded stream with its extension mode, byte stride and element count.
type Encoded = (Vec<u8>, &'static str, usize, usize);

fn number(value: &Value, key: &str) -> Option<usize> {
    Some(value.get(key)?.as_u64()? as usize)
}

fn array<'a>(value: &'a Value, key: &str) -> &'a [Value] {
    value[key].as_array().map_or(&[], Vec::as_slice)
}

fn vertex_stream(raw: &[u8], count: usize, stride: usize, version: i32) -> Result<Vec<u8>> {
    let bound = meshopt::encode_vertex_buffer_bound(count, stride).map_err(|e| e.to_string())?;
    let mut stream = vec![0u8; bound];
    let length =
        meshopt::encode_vertex_buffer_level(&mut stream, bound, raw, count, stride, 2, version)
            .map_err(|e| e.to_string())?;
    stream.truncate(length);
    Ok(stream)
}

fn index_stream(raw: &[u8], count: usize, wide: bool) -> Result<Vec<u8>> {
    let mut values = Vec::with_capacity(count);
    for chunk in raw.chunks_exact(if wide { 4 } else { 2 }) {
        values.push(if wide {
            u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]])
        } else {
            u32::from(u16::from_le_bytes([chunk[0], chunk[1]]))
        });
    }
    let vertices = values.iter().max().map_or(1, |top| *top as usize + 1);
    let bound = meshopt::encode_index_buffer_bound(count, vertices).map_err(|e| e.to_string())?;
    let mut stream = vec![0u8; bound];
    let length = meshopt::encode_index_buffer(&mut stream, bound, &values, count)
        .map_err(|e| e.to_string())?;
    stream.truncate(length);
    Ok(stream)
}

/// Replace compressible vertex and triangle index views with meshopt streams.
///
/// `root.buffers[0]` holds `bin`; the uncompressed layout is described by a placeholder
/// buffer appended after the last buffer when at least one view compresses.
pub(super) fn compress(root: &mut Value, bin: &mut Vec<u8>, khr: bool) -> Result<()> {
    let extension = if khr {
        "KHR_meshopt_compression"
    } else {
        EXTENSION
    };
    let used = root.get("extensionsUsed").and_then(Value::as_array);
    if used.is_some_and(|used| used.iter().any(|name| name.as_str() == Some(extension))) {
        return Ok(());
    }
    let views = array(root, "bufferViews");
    let accessors = array(root, "accessors");
    let mut owner = HashMap::new();
    let mut shared = HashSet::new();
    for (id, accessor) in accessors.iter().enumerate() {
        if let Some(view) = number(accessor, "bufferView")
            && owner.insert(view, id).is_some()
        {
            shared.insert(view);
        }
    }

    let mut encoded: Vec<Option<Encoded>> = views.iter().map(|_| None).collect();
    for (index, view) in views.iter().enumerate() {
        if shared.contains(&index) || number(view, "buffer").unwrap_or(0) != 0 {
            continue;
        }
        let Some(&id) = owner.get(&index) else {
            continue;
        };
        let accessor = &accessors[id];
        let components = match accessor["type"].as_str() {
            Some("SCALAR") => 1,
            Some("VEC2") => 2,
            Some("VEC3") => 3,
            Some("VEC4") => 4,
            _ => continue,
        };
        let width = match accessor["componentType"].as_u64() {
            Some(5120 | 5121) => 1,
            Some(5122 | 5123) => 2,
            Some(5125 | 5126) => 4,
            _ => continue,
        };
        let count = number(accessor, "count").unwrap_or(0);
        let length = number(view, "byteLength").unwrap_or(0);
        let stride: usize = components * width;
        if count == 0
            || number(accessor, "byteOffset").unwrap_or(0) != 0
            || accessor.get("sparse").is_some()
            || stride.checked_mul(count) != Some(length)
        {
            continue;
        }
        let offset = number(view, "byteOffset").unwrap_or(0);
        let Some(raw) = bin.get(offset..offset + length) else {
            continue;
        };
        let scalar = accessor["type"].as_str() == Some("SCALAR");
        let component = accessor["componentType"].as_u64();
        let (mode, vertex) = match number(view, "target") {
            Some(ARRAY_BUFFER) if (4..=256).contains(&stride) && stride.is_multiple_of(4) => {
                ("ATTRIBUTES", true)
            }
            Some(ELEMENT_ARRAY_BUFFER)
                if scalar
                    && matches!(component, Some(UNSIGNED_SHORT | UNSIGNED_INT))
                    && count.is_multiple_of(3) =>
            {
                ("TRIANGLES", false)
            }
            _ => continue,
        };
        let stream = if vertex {
            vertex_stream(raw, count, stride, i32::from(khr))?
        } else {
            index_stream(raw, count, stride == 4)?
        };
        encoded[index] = Some((stream, mode, stride, count));
    }
    if encoded.iter().all(Option::is_none) {
        return Ok(());
    }

    let original = bin.len();
    let mut packed = Vec::with_capacity(bin.len());
    let mut positions = vec![0usize; views.len()];
    for (index, view) in views.iter().enumerate() {
        let offset = number(view, "byteOffset").unwrap_or(0);
        let length = number(view, "byteLength").unwrap_or(0);
        packed.resize(packed.len() + (4 - packed.len() % 4) % 4, 0);
        positions[index] = packed.len();
        match &encoded[index] {
            Some((stream, _, _, _)) => packed.extend_from_slice(stream),
            None => packed.extend_from_slice(bin.get(offset..offset + length).unwrap_or_default()),
        }
    }
    let length = packed.len();
    let placeholder = array(root, "buffers").len().max(1);
    let Some(list) = root.get_mut("bufferViews").and_then(Value::as_array_mut) else {
        return Ok(());
    };
    for (index, view) in list.iter_mut().enumerate() {
        match &encoded[index] {
            Some((stream, mode, stride, count)) => {
                view["extensions"][extension] = json!({
                    "buffer": 0,
                    "byteOffset": positions[index],
                    "byteLength": stream.len(),
                    "byteStride": stride,
                    "count": count,
                    "mode": mode,
                    "filter": "NONE",
                });
                view["buffer"] = json!(placeholder);
                if *mode == "ATTRIBUTES" {
                    view["byteStride"] = json!(stride);
                }
            }
            None => view["byteOffset"] = json!(positions[index]),
        }
    }
    let buffers = root["buffers"]
        .as_array_mut()
        .ok_or("glTF buffers is not an array")?;
    if buffers.is_empty() {
        buffers.push(json!({"byteLength": length}));
    }
    buffers[0]["byteLength"] = json!(length);
    buffers.push(json!({"byteLength": original}));
    buffers.last_mut().unwrap()["extensions"][extension] = json!({"fallback": true});
    for key in ["extensionsUsed", "extensionsRequired"] {
        if !root[key].is_array() {
            root[key] = json!([]);
        }
        root[key].as_array_mut().unwrap().push(json!(extension));
    }
    *bin = packed;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{EXTENSION, compress};
    use serde_json::{Value, json};

    /// The compressed bytes and their length for `bufferViews[view]`.
    fn stream<'a>(root: &'a Value, view: usize, bin: &'a [u8]) -> (&'a [u8], usize) {
        let codec = &root["bufferViews"][view]["extensions"][EXTENSION];
        let start = codec["byteOffset"].as_u64().unwrap() as usize;
        let length = codec["byteLength"].as_u64().unwrap() as usize;
        (&bin[start..start + length], length)
    }

    #[test]
    fn compresses_and_decodes_vertices_and_indices() {
        let side = 8usize;
        let positions: Vec<f32> = (0..side * side)
            .flat_map(|i| {
                [
                    (i % side) as f32,
                    (i / side) as f32,
                    ((i % side) ^ (i / side)) as f32,
                ]
            })
            .collect();
        let indices: Vec<u16> = (0..side * side / 3)
            .flat_map(|first| [first as u16 * 3, first as u16 * 3 + 1, first as u16 * 3 + 2])
            .collect();
        let mut bin: Vec<u8> = positions.iter().flat_map(|v| v.to_le_bytes()).collect();
        let index_offset = bin.len();
        bin.extend(indices.iter().flat_map(|v| v.to_le_bytes()));
        let original = bin.clone();
        let mut root = json!({
            "buffers": [{"byteLength": bin.len()}],
            "bufferViews": [{"buffer": 0, "byteLength": positions.len() * 4, "target": 34962}, {"buffer": 0, "byteOffset": index_offset, "byteLength": indices.len() * 2, "target": 34963}],
            "accessors": [{"bufferView": 0, "componentType": 5126, "count": positions.len() / 3, "type": "VEC3"}, {"bufferView": 1, "componentType": 5123, "count": indices.len(), "type": "SCALAR"}],
            "meshes": [{"primitives": [{"attributes": {"POSITION": 0}, "indices": 1}]}]
        });
        compress(&mut root, &mut bin, false).unwrap();
        assert!(bin.len() < original.len());
        assert_eq!(root["extensionsRequired"][0].as_str(), Some(EXTENSION));
        let mut decoded = vec![0u8; positions.len() * 4];
        let (data, length) = stream(&root, 0, &bin);
        let count = positions.len() / 3;
        meshoptimizer::decode_vertex_buffer(&mut decoded, count, 12, data, length).unwrap();
        assert!(decoded[..] == original[..positions.len() * 4]);
        let mut decoded = vec![0u16; indices.len()];
        let (data, length) = stream(&root, 1, &bin);
        meshoptimizer::decode_index_buffer(&mut decoded, indices.len(), data, length).unwrap();
        assert_eq!(decoded, indices);
    }
}
