//! `EXT_meshopt_compression`: meshopt v0 streams for vertex data and for index views whose
//! topology allows it.
//!
//! A view is compressed only when the primitive topology of every accessor that reads it is
//! known: attribute views use the vertex codec, triangle index views (mode 4 with a multiple of
//! three indices) use the triangle codec, and every other index stream (lines, line strips, line
//! loops, points, triangle strips and fans) uses the order-preserving index codec, because the
//! triangle codec is allowed to rotate index triples. A view whose stream would not be smaller
//! than its bytes stays raw, an encoding failure is reported instead of replaced by an empty
//! range, and the uncompressed layout stays described by a URI-less fallback buffer.

use std::collections::{HashMap, HashSet};

use meshoptimizer as meshopt;
use serde_json::{Value, json};

type Result<T> = std::result::Result<T, String>;

const ARRAY_BUFFER: usize = 34_962;
const ELEMENT_ARRAY_BUFFER: usize = 34_963;
const UNSIGNED_SHORT: u64 = 5_123;
const UNSIGNED_INT: u64 = 5_125;
const TRIANGLES: u64 = 4;
pub(super) const EXTENSION: &str = "EXT_meshopt_compression";

/// Encoded stream with its extension mode, byte stride and element count.
type Encoded = (Vec<u8>, &'static str, usize, usize);

/// How the document's primitives use one accessor.
#[derive(Default)]
struct Usage {
    /// The accessor is an attribute of some primitive.
    attribute: bool,
    /// The accessor is the index accessor of some primitive.
    indices: bool,
    /// Every primitive that indexes through this accessor draws plain triangles.
    triangles: bool,
}

fn number(value: &Value, key: &str) -> Option<usize> {
    Some(value.get(key)?.as_u64()? as usize)
}

fn array<'a>(value: &'a Value, key: &str) -> &'a [Value] {
    value[key].as_array().map_or(&[], Vec::as_slice)
}

/// Every accessor a mesh primitive references, with the role it plays there.
fn usage(root: &Value) -> HashMap<usize, Usage> {
    let mut uses: HashMap<usize, Usage> = HashMap::new();
    for mesh in array(root, "meshes") {
        for primitive in array(mesh, "primitives") {
            let triangles = primitive["mode"].as_u64().unwrap_or(TRIANGLES) == TRIANGLES;
            for accessor in primitive["attributes"]
                .as_object()
                .into_iter()
                .flat_map(|attributes| attributes.values())
            {
                if let Some(id) = accessor.as_u64().and_then(|id| usize::try_from(id).ok()) {
                    uses.entry(id).or_default().attribute = true;
                }
            }
            if let Some(id) = primitive["indices"]
                .as_u64()
                .and_then(|id| usize::try_from(id).ok())
            {
                let entry = uses.entry(id).or_default();
                entry.triangles = if entry.indices {
                    entry.triangles && triangles
                } else {
                    triangles
                };
                entry.indices = true;
            }
        }
    }
    uses
}

fn vertex_stream(raw: &[u8], count: usize, stride: usize) -> Result<Vec<u8>> {
    let bound = meshopt::encode_vertex_buffer_bound(count, stride).map_err(|e| e.to_string())?;
    let mut stream = vec![0u8; bound];
    let length = meshopt::encode_vertex_buffer_level(&mut stream, bound, raw, count, stride, 2, 0)
        .map_err(|e| e.to_string())?;
    stream.truncate(length);
    Ok(stream)
}

/// Index values of a little-endian index view, as the codec's 32-bit elements.
fn index_values(raw: &[u8], wide: bool) -> Vec<u32> {
    let mut values = Vec::with_capacity(raw.len() / if wide { 4 } else { 2 });
    for chunk in raw.chunks_exact(if wide { 4 } else { 2 }) {
        values.push(if wide {
            u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]])
        } else {
            u32::from(u16::from_le_bytes([chunk[0], chunk[1]]))
        });
    }
    values
}

/// Encode an index stream, keeping element order unless it is a triangle list.
fn index_stream(raw: &[u8], count: usize, wide: bool, triangles: bool) -> Result<Vec<u8>> {
    let values = index_values(raw, wide);
    if values.len() != count {
        return Err(format!(
            "index view holds {} values, not the accessor's {count}",
            values.len()
        ));
    }
    let vertices = values.iter().max().map_or(1, |top| *top as usize + 1);
    let bound = if triangles {
        meshopt::encode_index_buffer_bound(count, vertices).map_err(|e| e.to_string())?
    } else {
        meshopt::encode_index_sequence_bound(count, vertices)
    };
    let mut stream = vec![0u8; bound];
    let length = if triangles {
        meshopt::encode_index_buffer(&mut stream, bound, &values, count)
    } else {
        meshopt::encode_index_sequence(&mut stream, bound, &values, count)
    }
    .map_err(|e| e.to_string())?;
    stream.truncate(length);
    Ok(stream)
}

/// Replace compressible vertex and index views with meshopt streams.
///
/// `root.buffers[0]` holds `bin`; the uncompressed layout is described by a placeholder buffer
/// appended after the last buffer when at least one view compresses.
pub fn compress(root: &mut Value, bin: &mut Vec<u8>) -> Result<()> {
    let used = root.get("extensionsUsed").and_then(Value::as_array);
    if used.is_some_and(|used| used.iter().any(|name| name.as_str() == Some(EXTENSION))) {
        return Ok(());
    }
    let views = array(root, "bufferViews");
    let accessors = array(root, "accessors");
    let uses = usage(root);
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
        let Some(use_) = uses.get(&id) else {
            continue;
        };
        // An accessor cannot be both vertex data and indices, and one no primitive
        // references has no known topology: leave it raw instead of guessing.
        if use_.attribute == use_.indices {
            continue;
        }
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
        let scalar = accessor["type"].as_str() == Some("SCALAR");
        let component = accessor["componentType"].as_u64();
        let mode = match number(view, "target") {
            Some(ARRAY_BUFFER) if (4..=256).contains(&stride) && stride.is_multiple_of(4) => {
                "ATTRIBUTES"
            }
            Some(ELEMENT_ARRAY_BUFFER)
                if scalar && matches!(component, Some(UNSIGNED_SHORT | UNSIGNED_INT)) =>
            {
                if use_.triangles {
                    if !count.is_multiple_of(3) {
                        continue;
                    }
                    "TRIANGLES"
                } else {
                    "INDICES"
                }
            }
            _ => continue,
        };
        let offset = number(view, "byteOffset").unwrap_or(0);
        let Some(raw) = bin.get(offset..offset + length) else {
            continue;
        };
        let stream = if mode == "ATTRIBUTES" {
            vertex_stream(raw, count, stride)?
        } else {
            index_stream(raw, count, stride == 4, mode == "TRIANGLES")?
        };
        // Never pay for a stream that does not shrink the view.
        if stream.len() >= length {
            continue;
        }
        encoded[index] = Some((stream, mode, stride, count));
    }
    if encoded.iter().all(Option::is_none) {
        return Ok(());
    }

    // Re-pack the buffer. Both the old and the new bytes are live while this runs, so peak
    // memory is at most twice the buffer.
    let original = bin.len();
    let mut packed = Vec::with_capacity(original);
    let mut positions = vec![0usize; views.len()];
    for (index, view) in views.iter().enumerate() {
        let offset = number(view, "byteOffset").unwrap_or(0);
        let length = number(view, "byteLength").unwrap_or(0);
        packed.resize(packed.len() + (4 - packed.len() % 4) % 4, 0);
        positions[index] = packed.len();
        match &encoded[index] {
            Some((stream, _, _, _)) => packed.extend_from_slice(stream),
            None => {
                let end = offset + length;
                let range = bin.get(offset..end).ok_or_else(|| {
                    format!("bufferView {index} range {offset}..{end} exceeds the buffer")
                })?;
                packed.extend_from_slice(range);
            }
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
                view["extensions"][EXTENSION] = json!({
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
    buffers.last_mut().unwrap()["extensions"][EXTENSION] = json!({"fallback": true});
    for key in ["extensionsUsed", "extensionsRequired"] {
        if !root[key].is_array() {
            root[key] = json!([]);
        }
        let list = root[key].as_array_mut().unwrap();
        if !list.iter().any(|name| name.as_str() == Some(EXTENSION)) {
            list.push(json!(EXTENSION));
        }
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
        compress(&mut root, &mut bin).unwrap();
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

    /// Loose-edge line lists keep their exact element order through the shared index view.
    #[test]
    fn line_indices_keep_their_order() {
        let positions: Vec<f32> = (0..8).flat_map(|i| [i as f32, 0., 0.]).collect();
        let lines: Vec<u16> = vec![1, 2, 0, 3, 4, 5, 7, 6];
        let mut bin: Vec<u8> = positions.iter().flat_map(|v| v.to_le_bytes()).collect();
        let offset = bin.len();
        bin.extend(lines.iter().flat_map(|v| v.to_le_bytes()));
        let mut root = json!({
            "buffers": [{"byteLength": bin.len()}],
            "bufferViews": [{"buffer": 0, "byteLength": positions.len() * 4, "target": 34962}, {"buffer": 0, "byteOffset": offset, "byteLength": lines.len() * 2, "target": 34963}],
            "accessors": [{"bufferView": 0, "componentType": 5126, "count": 8, "type": "VEC3"}, {"bufferView": 1, "componentType": 5123, "count": lines.len(), "type": "SCALAR"}],
            "meshes": [{"primitives": [{"attributes": {"POSITION": 0}, "indices": 1, "mode": 1}]}]
        });
        compress(&mut root, &mut bin).unwrap();
        assert_eq!(
            root["bufferViews"][1]["extensions"][EXTENSION]["mode"].as_str(),
            Some("INDICES")
        );
        let (data, length) = stream(&root, 1, &bin);
        let mut decoded = vec![0u16; lines.len()];
        meshoptimizer::decode_index_sequence(&mut decoded, lines.len(), data, length).unwrap();
        assert_eq!(decoded, lines);
    }

    /// One index accessor shared by a triangle and a line primitive is order-preserved.
    #[test]
    fn mixed_topology_accessors_use_the_order_preserving_codec() {
        let positions: Vec<f32> = (0..9).flat_map(|i| [i as f32, 0., 0.]).collect();
        let indices: Vec<u16> = vec![1, 2, 0, 3, 4, 5];
        let mut bin: Vec<u8> = positions.iter().flat_map(|v| v.to_le_bytes()).collect();
        let offset = bin.len();
        bin.extend(indices.iter().flat_map(|v| v.to_le_bytes()));
        let mut root = json!({
            "buffers": [{"byteLength": bin.len()}],
            "bufferViews": [{"buffer": 0, "byteLength": positions.len() * 4, "target": 34962}, {"buffer": 0, "byteOffset": offset, "byteLength": indices.len() * 2, "target": 34963}],
            "accessors": [{"bufferView": 0, "componentType": 5126, "count": 9, "type": "VEC3"}, {"bufferView": 1, "componentType": 5123, "count": indices.len(), "type": "SCALAR"}],
            "meshes": [{"primitives": [
                {"attributes": {"POSITION": 0}, "indices": 1},
                {"attributes": {"POSITION": 0}, "indices": 1, "mode": 1}
            ]}]
        });
        compress(&mut root, &mut bin).unwrap();
        let mode = root["bufferViews"][1]["extensions"][EXTENSION]["mode"].as_str();
        assert!(
            mode.is_none() || mode == Some("INDICES"),
            "unexpected mode {mode:?}"
        );
        if mode == Some("INDICES") {
            let (data, length) = stream(&root, 1, &bin);
            let mut decoded = vec![0u16; indices.len()];
            meshoptimizer::decode_index_sequence(&mut decoded, indices.len(), data, length)
                .unwrap();
            assert_eq!(decoded, indices);
        }
    }

    /// An incompressible view keeps its raw bytes and no extension object.
    #[test]
    fn incompressible_views_stay_raw() {
        let positions: Vec<f32> = vec![1.5, -2.25, 3.125, 4.0625, 5.5, -6.75];
        let mut bin: Vec<u8> = positions.iter().flat_map(|v| v.to_le_bytes()).collect();
        let original = bin.clone();
        let mut root = json!({
            "buffers": [{"byteLength": bin.len()}],
            "bufferViews": [{"buffer": 0, "byteLength": bin.len(), "target": 34962}],
            "accessors": [{"bufferView": 0, "componentType": 5126, "count": 2, "type": "VEC3"}],
            "meshes": [{"primitives": [{"attributes": {"POSITION": 0}}]}]
        });
        compress(&mut root, &mut bin).unwrap();
        assert!(root["bufferViews"][0]["extensions"][EXTENSION].is_null());
        assert_eq!(bin, original);
    }
}
