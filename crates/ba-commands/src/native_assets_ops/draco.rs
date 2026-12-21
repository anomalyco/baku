//! KHR_draco_mesh_compression: compress exclusively owned triangle meshes.
type Result<T> = std::result::Result<T, String>;
use draco_gltf::{
    ComponentType, CompressionOptions, DracoAccessor, DracoPrimitiveEncoding, PackedAttribute,
    PackedGeometry, PackedIndices, PrimitiveMode, QuantizationBits,
};
use serde_json::{Value, json};
use std::collections::{BTreeMap, HashSet};
const EXTENSION: &str = "KHR_draco_mesh_compression";
const TYPES: [&str; 4] = ["SCALAR", "VEC2", "VEC3", "VEC4"];
type Read = (usize, usize, ComponentType, bool, Vec<u8>);
/// The Draco bit depths and encoder level the export settings ask for.
fn compression_options(settings: &Value) -> CompressionOptions {
    let bits = |key: &str, default: u8| -> Option<u8> {
        match settings.get(key) {
            None | Some(Value::Null) => Some(default),
            Some(value) => value
                .as_u64()
                .map(|bits| bits.min(30) as u8)
                .filter(|bits| *bits > 0),
        }
    };
    let level = settings["export_draco_mesh_compression_level"]
        .as_u64()
        .unwrap_or(6)
        .min(10) as u8;
    let mut options = CompressionOptions::default();
    options.quantization = QuantizationBits {
        position: bits("export_draco_position_quantization", 14),
        normal: bits("export_draco_normal_quantization", 10),
        tex_coord: bits("export_draco_texcoord_quantization", 12),
        color: bits("export_draco_color_quantization", 10),
        generic: bits("export_draco_generic_quantization", 12),
    };
    // Blender's level 0 is fastest and 10 compresses hardest; Draco's speed is the inverse.
    options.encoding_speed = 10 - level;
    options.decoding_speed = 5;
    options
}

/// Compresses every exclusively owned triangle primitive, without fallback.
pub fn compress(root: &mut Value, bin: &mut Vec<u8>, settings: &Value) -> Result<()> {
    let options = compression_options(settings);
    let mut dropped = HashSet::new();
    for mesh in 0..len(&root["meshes"]) {
        for primitive in 0..len(&root["meshes"][mesh]["primitives"]) {
            let value = root["meshes"][mesh]["primitives"][primitive].clone();
            if value["mode"].as_u64().unwrap_or(4) != 4 {
                continue;
            }
            let encoded = encode(&value, root, bin, &options)
                .map_err(|e| format!("Draco mesh {mesh}, primitive {primitive}: {e}"))?;
            let bytes = encoded.bytes();
            let index_count = encoded.index_count();
            for (semantic, accessor) in attrs(&value).unwrap_or_default() {
                dropped.extend(u64_at(&root["accessors"][accessor], "bufferView"));
                if let Some(encoded) = encoded
                    .accessors()
                    .iter()
                    .find(|a| a.semantic() == semantic)
                {
                    root["accessors"][accessor] = layout(encoded);
                }
            }
            let index = u64_at(&value, "indices").unwrap_or(0);
            dropped.extend(u64_at(&root["accessors"][index], "bufferView"));
            root["accessors"][index] = json!({
                "count": index_count, "componentType": 5125, "type": "SCALAR"
            });
            bin.resize(bin.len().div_ceil(4) * 4, 0);
            let offset = bin.len();
            bin.extend_from_slice(bytes);
            let views = root["bufferViews"].as_array_mut().ok_or("no bufferViews")?;
            let view = views.len();
            views.push(json!({"buffer": 0, "byteLength": bytes.len(), "byteOffset": offset}));
            let attributes = encoded
                .extension(view)
                .attributes()
                .map(|(k, v)| (k.to_owned(), v))
                .collect::<BTreeMap<_, _>>();
            let target = &mut root["meshes"][mesh]["primitives"][primitive];
            target["extensions"][EXTENSION] = json!({"bufferView": view, "attributes": attributes});
            target["mode"] = Value::from(4);
        }
    }
    if dropped.is_empty() {
        return Ok(());
    }
    compact(root, bin, &dropped)?;
    let object = root.as_object_mut().expect("glTF root is an object");
    for key in ["extensionsUsed", "extensionsRequired"] {
        let list = object.entry(key).or_insert_with(|| json!([]));
        let list = list.as_array_mut().expect("extensions list is an array");
        if !list.iter().any(|name| name.as_str() == Some(EXTENSION)) {
            list.push(Value::from(EXTENSION));
        }
    }
    Ok(())
}

// Mesh gathering emits tightly packed, exclusively owned accessors for each
// triangle primitive. Keep morph target accessors raw and preserve their point
// order by forcing the sequential codec when there are targets.
fn encode(
    prim: &Value,
    doc: &Value,
    bin: &[u8],
    options: &CompressionOptions,
) -> Result<DracoPrimitiveEncoding> {
    let mut packed = Vec::new();
    for (semantic, accessor) in attrs(prim).ok_or("invalid attributes")? {
        let (n, c, k, norm, data) = read(doc, bin, accessor).ok_or("invalid attribute view")?;
        packed.push(
            PackedAttribute::new(semantic, n, c as u8, k, norm, data).map_err(|e| e.to_string())?,
        );
    }
    let index = u64_at(prim, "indices").ok_or("missing indices")?;
    let (count, _, kind, _, bytes) = read(doc, bin, index).ok_or("invalid index view")?;
    let indices = PackedIndices::new(count, kind, bytes).map_err(|e| e.to_string())?;
    let geometry = PackedGeometry::new(PrimitiveMode::Triangles, packed, Some(indices))
        .map_err(|e| e.to_string())?;
    let mut opts = *options;
    if prim["targets"].is_array() {
        opts.encoding_method = 1;
    }
    let result = DracoPrimitiveEncoding::encode(&geometry, &opts).map_err(|e| e.to_string())?;
    if prim["targets"].is_array()
        && result
            .accessors()
            .iter()
            .any(|a| a.count() != geometry.vertex_count())
    {
        return Err("Draco changed the morph point count".into());
    }
    Ok(result)
}

fn read(doc: &Value, bin: &[u8], index: usize) -> Option<Read> {
    let accessor = doc["accessors"].as_array()?.get(index)?;
    let count = accessor["count"].as_u64()? as usize;
    let components = TYPES
        .iter()
        .position(|kind| Some(*kind) == accessor["type"].as_str())?
        + 1;
    let kind = ComponentType::from_gltf(accessor["componentType"].as_u64()?)?;
    let view = doc["bufferViews"]
        .as_array()?
        .get(u64_at(accessor, "bufferView")?)?;
    let element = components * kind.byte_width();
    if accessor.get("sparse").is_some()
        || view["buffer"].as_u64().unwrap_or(0) != 0
        || view["byteStride"]
            .as_u64()
            .is_some_and(|s| s as usize != element)
    {
        return None;
    }
    let start =
        u64_at(view, "byteOffset").unwrap_or(0) + u64_at(accessor, "byteOffset").unwrap_or(0);
    let end = start.checked_add(count.checked_mul(element)?)?;
    let normalized = accessor["normalized"].as_bool().unwrap_or(false);
    Some((
        count,
        components,
        kind,
        normalized,
        bin.get(start..end)?.to_vec(),
    ))
}
/// Drops the removed views and re-packs the surviving ranges at the front of `bin`.
fn compact(root: &mut Value, bin: &mut Vec<u8>, drop: &HashSet<usize>) -> Result<()> {
    let views = root["bufferViews"].as_array_mut().ok_or("no bufferViews")?;
    let mut packed = Vec::with_capacity(bin.len());
    let mut remap = vec![None; views.len()];
    let mut next = 0;
    for (index, view) in views.iter_mut().enumerate() {
        if drop.contains(&index) {
            continue;
        }
        remap[index] = Some(next);
        next += 1;
        let start = u64_at(view, "byteOffset").unwrap_or(0);
        let length = view["byteLength"].as_u64().ok_or("no byteLength")? as usize;
        let end = start
            .checked_add(length)
            .filter(|end| *end <= bin.len())
            .ok_or("view range")?;
        packed.resize(packed.len().div_ceil(4) * 4, 0);
        view["byteOffset"] = Value::from(packed.len() as u64);
        packed.extend_from_slice(&bin[start..end]);
    }
    let mut index = 0;
    views.retain(|_| {
        let keep = remap[index].is_some();
        index += 1;
        keep
    });
    remap_views(root, &remap)?;
    *bin = packed;
    Ok(())
}
fn layout(accessor: &DracoAccessor) -> Value {
    let mut value = json!({
        "count": accessor.count() as u64,
        "componentType": accessor.component_type().to_gltf(),
        "type": TYPES[accessor.components() as usize - 1],
    });
    if accessor.normalized() {
        value["normalized"] = Value::Bool(true);
    }
    if let Some((min, max)) = accessor.bounds() {
        value["min"] = json!(min);
        value["max"] = json!(max);
    }
    value
}
fn attrs(primitive: &Value) -> Option<Vec<(String, usize)>> {
    let attributes = primitive["attributes"].as_object()?;
    let mut values = Vec::with_capacity(attributes.len());
    for (semantic, accessor) in attributes {
        values.push((semantic.clone(), usize::try_from(accessor.as_u64()?).ok()?));
    }
    Some(values)
}
fn len(value: &Value) -> usize {
    value.as_array().map_or(0, Vec::len)
}
// Update every defined glTF reference to a buffer view, and nothing else.
//
// Walking the whole document for a `"bufferView"` key would also rewrite `extras` payloads a
// user property happens to name `bufferView` with the same spelling. Only the fields glTF
// defines as view references are remapped, each range-checked, and an unknown reference is an
// error rather than an unchecked index.
fn remap_views(root: &mut Value, remap: &[Option<usize>]) -> Result<()> {
    fn remap_one(value: &mut Value, remap: &[Option<usize>]) -> Result<()> {
        if value.is_null() {
            return Ok(());
        }
        let view = value
            .as_u64()
            .and_then(|view| usize::try_from(view).ok())
            .ok_or("invalid bufferView reference")?;
        let mapped = remap
            .get(view)
            .copied()
            .flatten()
            .ok_or("reference to a discarded Draco buffer view")?;
        *value = json!(mapped);
        Ok(())
    }

    if let Some(accessors) = root.get_mut("accessors").and_then(Value::as_array_mut) {
        for accessor in accessors {
            if let Some(view) = accessor.get_mut("bufferView") {
                remap_one(view, remap)?;
            }
            let Some(sparse) = accessor.get_mut("sparse").filter(|s| s.is_object()) else {
                continue;
            };
            for key in ["indices", "values"] {
                if let Some(view) = sparse.get_mut(key).and_then(|v| v.get_mut("bufferView")) {
                    remap_one(view, remap)?;
                }
            }
        }
    }
    if let Some(images) = root.get_mut("images").and_then(Value::as_array_mut) {
        for image in images {
            if let Some(view) = image.get_mut("bufferView") {
                remap_one(view, remap)?;
            }
        }
    }
    if let Some(meshes) = root.get_mut("meshes").and_then(Value::as_array_mut) {
        for mesh in meshes {
            let Some(primitives) = mesh.get_mut("primitives").and_then(Value::as_array_mut) else {
                continue;
            };
            for primitive in primitives {
                let Some(extensions) = primitive
                    .get_mut("extensions")
                    .and_then(Value::as_object_mut)
                else {
                    continue;
                };
                for name in ["KHR_draco_mesh_compression", "EXT_meshopt_compression"] {
                    if let Some(view) = extensions
                        .get_mut(name)
                        .and_then(|e| e.get_mut("bufferView"))
                    {
                        remap_one(view, remap)?;
                    }
                }
            }
        }
    }
    if let Some(views) = root.get_mut("bufferViews").and_then(Value::as_array_mut) {
        for view in views {
            let Some(extensions) = view.get_mut("extensions").and_then(Value::as_object_mut) else {
                continue;
            };
            for name in ["EXT_meshopt_compression", "KHR_meshopt_compression"] {
                if let Some(buffer) = extensions.get_mut(name).and_then(|e| e.get_mut("buffer")) {
                    // `buffer` here names a buffer, not a view: keep it, but never let an
                    // unknown key shape pass silently.
                    if buffer.as_u64().is_none() {
                        return Err("invalid meshopt buffer reference".into());
                    }
                }
            }
        }
    }
    Ok(())
}
fn u64_at(value: &Value, key: &str) -> Option<usize> {
    value[key].as_u64().map(|value| value as usize)
}
