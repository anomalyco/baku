//! glTF document assembly: accessors, binary buffer packing and container output.
//!
//! [`Doc`] owns the JSON tree, the single binary buffer and the encoded images. Accessors and
//! buffer views are appended in call order, so gatherers can reference indices without knowing
//! the final layout. [`Doc::write`] emits either a GLB or a `.gltf` file with a `.bin` and image
//! sidecars, keeping filenames filesystem safe and URIs percent-escaped.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;

use serde_json::{Map, Value, json};

use super::ordered::Ordered;
use super::{Compression, Result};

const TARGET_ARRAY_BUFFER: u32 = 34_962;
const TARGET_ELEMENT_ARRAY_BUFFER: u32 = 34_963;
const COMPONENT_FLOAT: u32 = 5_126;
const COMPONENT_UNSIGNED_SHORT: u32 = 5_123;
const COMPONENT_UNSIGNED_INT: u32 = 5_125;

const MAX_STEM: usize = 96;
const IMAGE_EXTENSIONS: [&str; 6] = ["png", "jpg", "jpeg", "webp", "ktx2", "tif"];

/// A glTF 2.0 document under construction.
pub struct Doc {
    pub material_start: usize,
    pub material_offsets: HashMap<String, usize>,
    pub animation_times: HashMap<Vec<u32>, usize>,
    pub material_tree: Option<super::R>,
    pub tile: Option<i32>,
    pub uv_names: Vec<String>,
    pub active_uv: usize,
    pub meshes: HashMap<(u64, Vec<u64>), usize>,
    pub settings: Value,
    /// The glTF JSON tree. `asset`, `scene` and the default scene exist from [`Doc::new`].
    pub root: Value,
    /// Human-readable problems collected by the gatherers.
    pub warnings: Vec<String>,
    /// Material name to `materials` index.
    pub materials: HashMap<String, usize>,
    /// Image key to `images` index.
    pub images: HashMap<String, usize>,
    index_cache: HashMap<Vec<u32>, usize>,
    bin: Vec<u8>,
    image_data: BTreeMap<usize, (String, Vec<u8>)>,
}

impl Doc {
    pub fn opt(&self, key: &str, default: bool) -> bool {
        self.settings[key]
            .as_bool()
            .or_else(|| self.settings[key].as_i64().map(|i| i != 0))
            .unwrap_or(default)
    }
    pub fn setting(&self, key: &str, default: &str) -> String {
        match &self.settings[key] {
            Value::String(s) => s.clone(),
            Value::Number(n) => n.to_string(),
            _ => default.into(),
        }
    }
    pub fn new() -> Self {
        Self {
            material_start: 0,
            animation_times: HashMap::new(),
            material_offsets: HashMap::new(),
            material_tree: None,
            tile: None,
            uv_names: vec![],
            active_uv: 0,
            settings: json!({}),
            root: json!({
                "asset": {"version": "2.0", "generator": "Baku native glTF exporter"},
                "scene": 0,
                "scenes": [{"nodes": []}]
            }),
            warnings: Vec::new(),
            meshes: HashMap::new(),
            materials: HashMap::new(),
            images: HashMap::new(),
            index_cache: HashMap::new(),
            bin: Vec::new(),
            image_data: BTreeMap::new(),
        }
    }

    /// Append `item` to the root array `key` and return its index.
    pub fn push(&mut self, key: &str, item: Value) -> usize {
        append(&mut self.root, key, item)
    }

    /// Register an extension in `extensionsUsed`, once.
    pub fn extension(&mut self, name: &str) {
        let root = self.root.as_object_mut().expect("glTF root is an object");
        let used = root
            .entry("extensionsUsed")
            .or_insert_with(|| Value::Array(Vec::new()));
        if !used.is_array() {
            *used = Value::Array(Vec::new());
        }
        let used = used.as_array_mut().expect("extensionsUsed is an array");
        if !used.iter().any(|value| value.as_str() == Some(name)) {
            used.push(Value::from(name));
        }
    }

    /// Pack a tightly packed float accessor and return its accessor index.
    ///
    /// `kind` is `SCALAR`, `VEC2`, `VEC3`, `VEC4` or `MAT4`. `bounds` writes the `min`/`max`
    /// pair required for `POSITION`; `vertex` marks the view as `ARRAY_BUFFER` data.
    pub fn floats(
        &mut self,
        kind: &str,
        values: &[f32],
        bounds: bool,
        vertex: bool,
    ) -> Result<usize> {
        let width = match kind {
            "SCALAR" => 1,
            "VEC2" => 2,
            "VEC3" => 3,
            "VEC4" => 4,
            "MAT4" => 16,
            other => return Err(format!("unsupported accessor type '{other}'")),
        };
        if values.is_empty() {
            return Err(format!("{kind} accessor has no elements"));
        }
        if !values.len().is_multiple_of(width) {
            return Err(format!(
                "{kind} accessor has {} values, not a multiple of {width}",
                values.len()
            ));
        }
        let count = values.len() / width;
        u32::try_from(count).map_err(|_| "accessor count exceeds 2^32-1".to_string())?;
        let bytes = values
            .len()
            .checked_mul(4)
            .ok_or_else(|| "accessor byte length overflows".to_string())?;
        u32::try_from(bytes).map_err(|_| "accessor exceeds 4 GiB".to_string())?;

        align4(&mut self.bin);
        let offset = self.bin.len();
        self.bin.reserve(bytes);

        let mut min = [f32::INFINITY; 16];
        let mut max = [f32::NEG_INFINITY; 16];
        for (element, chunk) in values.chunks_exact(width).enumerate() {
            for (component, &value) in chunk.iter().enumerate() {
                if !value.is_finite() {
                    self.bin.truncate(offset);
                    return Err(format!(
                        "{kind} accessor element {element} component {component} is not finite"
                    ));
                }
                if bounds {
                    min[component] = min[component].min(value);
                    max[component] = max[component].max(value);
                }
                self.bin.extend_from_slice(&value.to_le_bytes());
            }
        }

        let target = vertex.then_some(TARGET_ARRAY_BUFFER);
        let view = append_view(&mut self.root, offset, bytes, target)?;
        let extrema = bounds.then(|| {
            (
                min[..width]
                    .iter()
                    .map(|&value| value as f64)
                    .collect::<Vec<_>>(),
                max[..width]
                    .iter()
                    .map(|&value| value as f64)
                    .collect::<Vec<_>>(),
            )
        });
        self.accessor(view, COMPONENT_FLOAT, count, kind, extrema)
    }

    // Match the stock shape-key writer's size decision: 170 bytes of extra
    // JSON and a 64-byte margin. Some readers need an explicit zero sample.
    pub fn deltas(&mut self, values: &[f32], position: bool) -> Result<usize> {
        if !self.opt("export_try_sparse_sk", true) {
            return self.floats("VEC3", values, position, true);
        }
        let rows = values.as_chunks::<3>().0;
        let mut indices: Vec<_> = rows
            .iter()
            .enumerate()
            .filter_map(|(i, v)| (*v != [0.; 3]).then_some(i))
            .collect();
        let zero = indices.is_empty();
        if zero {
            indices.push(0);
        }
        let (component, width) = match *indices.last().unwrap() {
            0..=255 => (5121, 1),
            256..=65535 => (5123, 2),
            _ => (5125, 4),
        };
        let omit = zero && self.opt("export_try_omit_sparse_sk", false);
        let sparse = indices.len() * (width + 12) + 234 < values.len() * 4;
        if !sparse && !zero {
            return self.floats("VEC3", values, position, true);
        }
        let mut accessor = json!({"componentType":5126,"count":rows.len(),"type":"VEC3"});
        if position {
            let mut min = [f32::INFINITY; 3];
            let mut max = [f32::NEG_INFINITY; 3];
            for v in rows {
                for i in 0..3 {
                    min[i] = min[i].min(v[i]);
                    max[i] = max[i].max(v[i]);
                }
            }
            accessor["min"] = json!(min);
            accessor["max"] = json!(max);
        }
        if sparse && !omit {
            align4(&mut self.bin);
            let start = self.bin.len();
            for &i in &indices {
                self.bin
                    .extend_from_slice(&(i as u32).to_le_bytes()[..width]);
            }
            let iv = append_view(&mut self.root, start, indices.len() * width, None)?;
            align4(&mut self.bin);
            let start = self.bin.len();
            for &i in &indices {
                for v in rows[i] {
                    self.bin.extend_from_slice(&v.to_le_bytes());
                }
            }
            let vv = append_view(&mut self.root, start, indices.len() * 12, None)?;
            accessor["sparse"] = json!({"count":indices.len(),"indices":{"bufferView":iv,"componentType":component},"values":{"bufferView":vv}});
        }
        Ok(self.push("accessors", accessor))
    }

    /// Pack triangle indices, narrowing to `UNSIGNED_SHORT` when every value fits.
    pub fn indices(&mut self, values: &[u32]) -> Result<usize> {
        if values.is_empty() {
            return Err("index accessor has no elements".to_string());
        }
        u32::try_from(values.len()).map_err(|_| "index count exceeds 2^32-1".to_string())?;
        if let Some(&accessor) = self.index_cache.get(values) {
            return Ok(accessor);
        }
        let wide = values.iter().any(|&value| value >= u16::MAX as u32);
        let stride = if wide { 4 } else { 2 };
        let bytes = values
            .len()
            .checked_mul(stride)
            .ok_or_else(|| "index byte length overflows".to_string())?;
        u32::try_from(bytes).map_err(|_| "index accessor exceeds 4 GiB".to_string())?;

        align4(&mut self.bin);
        let offset = self.bin.len();
        self.bin.reserve(bytes);
        if wide {
            for &value in values {
                self.bin.extend_from_slice(&value.to_le_bytes());
            }
        } else {
            for &value in values {
                self.bin.extend_from_slice(&(value as u16).to_le_bytes());
            }
        }

        let view = append_view(
            &mut self.root,
            offset,
            bytes,
            Some(TARGET_ELEMENT_ARRAY_BUFFER),
        )?;
        let component = if wide {
            COMPONENT_UNSIGNED_INT
        } else {
            COMPONENT_UNSIGNED_SHORT
        };
        let index = self.accessor(view, component, values.len(), "SCALAR", None)?;
        if !self.opt("export_draco_mesh_compression_enable", false) {
            self.index_cache.insert(values.to_vec(), index);
        }
        Ok(index)
    }

    pub fn joint_indices(&mut self, values: &[u16]) -> Result<usize> {
        if values.iter().any(|&i| i > 255) {
            return self.joints(values);
        }
        align4(&mut self.bin);
        let offset = self.bin.len();
        self.bin.extend(values.iter().map(|&v| v as u8));
        let view = append_view(
            &mut self.root,
            offset,
            values.len(),
            Some(TARGET_ARRAY_BUFFER),
        )?;
        self.accessor(view, 5121, values.len() / 4, "VEC4", None)
    }

    /// Pack four joint indices per vertex as an unsigned-short `VEC4`.
    pub fn joints(&mut self, values: &[u16]) -> Result<usize> {
        if values.is_empty() {
            return Err("joints accessor has no elements".to_string());
        }
        if !values.len().is_multiple_of(4) {
            return Err(format!(
                "joints accessor has {} values, not a multiple of 4",
                values.len()
            ));
        }
        let count = values.len() / 4;
        u32::try_from(count).map_err(|_| "joints count exceeds 2^32-1".to_string())?;
        let bytes = values
            .len()
            .checked_mul(2)
            .ok_or_else(|| "joints byte length overflows".to_string())?;
        u32::try_from(bytes).map_err(|_| "joints accessor exceeds 4 GiB".to_string())?;

        align4(&mut self.bin);
        let offset = self.bin.len();
        self.bin.reserve(bytes);
        for &value in values {
            self.bin.extend_from_slice(&value.to_le_bytes());
        }

        let view = append_view(&mut self.root, offset, bytes, Some(TARGET_ARRAY_BUFFER))?;
        self.accessor(view, COMPONENT_UNSIGNED_SHORT, count, "VEC4", None)
    }

    /// Register an encoded image under `key` and return its `images` index.
    ///
    /// Images are cached by key. GLB output embeds them as buffer views; separate glTF output
    /// writes deduplicated, filesystem-safe sidecar files at [`Doc::write`] time.
    pub fn image(&mut self, key: &str, mime: &str, bytes: Vec<u8>) -> Result<usize> {
        if let Some(&index) = self.images.get(key) {
            return Ok(index);
        }
        if bytes.is_empty() {
            return Err(format!("image '{key}' has no data"));
        }
        image_extension(mime)?;

        let mut image = Map::new();
        image.insert("mimeType".into(), Value::from(mime));
        image.insert("name".into(), Value::from(safe_stem(key)));
        let index = self.push("images", Value::Object(image));
        self.images.insert(key.to_owned(), index);
        self.image_data.insert(index, (mime.to_owned(), bytes));
        Ok(index)
    }

    /// Encode WebP alternatives and declare them required only if there is no fallback.
    fn webp(&mut self) -> Result<()> {
        let force = self.setting("export_image_format", "AUTO") == "WEBP";
        let add = self.opt("export_image_add_compressed_images", false)
            && self.setting("export_compressed_images_type", "WEBP") == "WEBP";
        let fallback = self.opt("export_compressed_images_fallback", false);
        let mut replacements = HashMap::new();
        let mut inputs: Vec<_> = self.images.iter().map(|(k, &i)| (i, k.clone())).collect();
        inputs.sort_by_key(|(id, _)| *id);
        for (id, key) in inputs {
            let original = key
                .split('|')
                .nth(1)
                .is_some_and(|p| p.to_lowercase().ends_with(".webp"));
            if !force && !original && !add {
                continue;
            }
            let rgba = image::load_from_memory(&self.image_data[&id].1)
                .map_err(|e| e.to_string())?
                .to_rgba8();
            let mut data = vec![];
            image::codecs::webp::WebPEncoder::new_lossless(&mut data)
                .encode(
                    &rgba,
                    rgba.width(),
                    rgba.height(),
                    image::ExtendedColorType::Rgba8,
                )
                .map_err(|e| e.to_string())?;
            let exclusive = force || (original && !fallback);
            let target = if exclusive {
                self.image_data.insert(id, ("image/webp".into(), data));
                self.root["images"][id]["mimeType"] = json!("image/webp");
                id
            } else {
                self.image(&format!("{key}|webp"), "image/webp", data)?
            };
            replacements.insert(id, (target, exclusive));
        }
        if replacements.is_empty() {
            return Ok(());
        }
        self.extension("EXT_texture_webp");
        if replacements.values().any(|v| v.1) {
            self.push("extensionsRequired", json!("EXT_texture_webp"));
        }
        if let Some(textures) = self.root.get_mut("textures").and_then(Value::as_array_mut) {
            for texture in textures {
                if let Some(source) = texture["source"].as_u64()
                    && let Some(&(target, exclusive)) = replacements.get(&(source as usize))
                {
                    texture["extensions"]["EXT_texture_webp"] = json!({"source":target});
                    if exclusive {
                        texture.as_object_mut().unwrap().remove("source");
                    }
                }
            }
        }
        Ok(())
    }

    fn ktx(&mut self) -> Result<()> {
        let exclusive = self.setting("export_image_format", "AUTO") == "KTX2";
        if !exclusive
            && (!self.opt("export_image_add_compressed_images", false)
                || self.setting("export_compressed_images_type", "WEBP") != "KTX2")
        {
            return Ok(());
        }
        let level = if self.opt("export_use_ktx_compression", false) {
            self.setting("export_ktx_zstd_level", "1")
                .parse()
                .unwrap_or(1)
        } else {
            0
        };
        let quality = self
            .setting("export_image_quality", "75")
            .parse()
            .unwrap_or(75);
        let mut ids = self
            .images
            .iter()
            .map(|(key, &id)| (id, key.clone()))
            .collect::<Vec<_>>();
        ids.sort_by_key(|e| e.0);
        let mut compressed = HashMap::new();
        for (id, key) in ids {
            let data =
                key.contains("Non-Color") || key.contains("|normal|") || key.contains("|orm|");
            let bytes = super::ktx::encode(&self.image_data[&id].1, data, quality, level)?;
            let new = if exclusive {
                self.image_data.insert(id, ("image/ktx2".into(), bytes));
                self.root["images"][id]["mimeType"] = json!("image/ktx2");
                id
            } else {
                self.image(&format!("{key}|ktx2"), "image/ktx2", bytes)?
            };
            compressed.insert(id, new);
        }
        if let Some(textures) = self.root.get_mut("textures").and_then(Value::as_array_mut) {
            for texture in textures {
                let Some(src) = texture["source"].as_u64() else {
                    continue;
                };
                texture["extensions"]["KHR_texture_basisu"]["source"] =
                    json!(compressed[&(src as usize)]);
                if exclusive {
                    texture.as_object_mut().unwrap().remove("source");
                }
            }
            self.extension("KHR_texture_basisu");
            if exclusive {
                self.push("extensionsRequired", json!("KHR_texture_basisu"));
            }
        }
        Ok(())
    }

    pub fn write(mut self, path: &Path, glb: bool, compression: Compression) -> Result<u64> {
        self.webp()?;
        self.ktx()?;
        order_resources(&mut self.root, &mut self.image_data);
        let khr = !glb
            && self.setting("export_meshopt_extension", "EXT_meshopt_compression")
                == "KHR_meshopt_compression";
        let Self {
            mut root,
            image_data,
            mut bin,
            ..
        } = self;

        if glb {
            for (index, (_, bytes)) in image_data {
                align4(&mut bin);
                let offset = bin.len();
                let length = bytes.len();
                bin.extend_from_slice(&bytes);
                let view = append_view(&mut root, offset, length, None)?;
                root["images"][index]["bufferView"] = Value::from(view as u64);
            }
        } else {
            let mut used = HashSet::new();
            for (index, (mime, bytes)) in image_data {
                let base = root["images"][index]["name"]
                    .as_str()
                    .unwrap_or("Image")
                    .to_owned();
                let file = unique_name(&base, image_extension(&mime)?, &mut used);
                let target = path.with_file_name(&file);
                std::fs::write(&target, &bytes)
                    .map_err(|error| format!("write {}: {error}", target.display()))?;
                root["images"][index]["uri"] = Value::from(uri_escape(&file));
            }
        }

        align4(&mut bin);
        if !bin.is_empty() {
            root["buffers"] = json!([{"byteLength":bin.len()}]);
            match compression {
                Compression::None => {}
                Compression::Draco => super::draco::compress(&mut root, &mut bin)?,
                Compression::Meshopt => super::meshopt::compress(&mut root, &mut bin, khr)?,
            }
            root["buffers"][0]["byteLength"] =
                json!(u32::try_from(bin.len()).map_err(|_| "glTF buffer exceeds 4 GiB")?);
            if !glb {
                root["buffers"][0]["uri"] = json!(uri_escape(&bin_name(path)));
                if khr && compression == Compression::Meshopt && root["buffers"][1].is_object() {
                    root["buffers"].as_array_mut().unwrap().swap(0, 1);
                    for view in root["bufferViews"].as_array_mut().unwrap() {
                        view["buffer"] = json!(1 - view["buffer"].as_u64().unwrap());
                        if let Some(ext) = view
                            .get_mut("extensions")
                            .and_then(|v| v.get_mut("KHR_meshopt_compression"))
                        {
                            ext["buffer"] = json!(1);
                        }
                    }
                }
            }
        }
        let bin_len = bin.len();
        if glb {
            write_glb(path, &root, &bin)
        } else {
            if bin_len > 0 {
                let target = path.with_file_name(bin_name(path));
                std::fs::write(&target, &bin)
                    .map_err(|error| format!("write {}: {error}", target.display()))?;
            }
            let mut json = serde_json::to_vec_pretty(&Ordered(&root, ""))
                .map_err(|error| format!("encode glTF JSON: {error}"))?;
            json.push(b'\n');
            std::fs::write(path, &json)
                .map_err(|error| format!("write {}: {error}", path.display()))?;
            Ok(json.len() as u64)
        }
    }

    fn accessor(
        &mut self,
        view: usize,
        component: u32,
        count: usize,
        kind: &str,
        extrema: Option<(Vec<f64>, Vec<f64>)>,
    ) -> Result<usize> {
        let count =
            u32::try_from(count).map_err(|_| "accessor count exceeds 2^32-1".to_string())?;
        let mut accessor = Map::new();
        accessor.insert("bufferView".into(), Value::from(view as u64));
        accessor.insert("componentType".into(), Value::from(component));
        accessor.insert("count".into(), Value::from(count));
        accessor.insert("type".into(), Value::from(kind));
        if let Some((min, max)) = extrema {
            accessor.insert(
                "min".into(),
                Value::Array(min.into_iter().map(Value::from).collect()),
            );
            accessor.insert(
                "max".into(),
                Value::Array(max.into_iter().map(Value::from).collect()),
            );
        }
        Ok(append(&mut self.root, "accessors", Value::Object(accessor)))
    }
}

impl Default for Doc {
    fn default() -> Self {
        Self::new()
    }
}

fn append(root: &mut Value, key: &str, item: Value) -> usize {
    let object = root.as_object_mut().expect("glTF root is an object");
    let field = object
        .entry(key)
        .or_insert_with(|| Value::Array(Vec::new()));
    if !field.is_array() {
        *field = Value::Array(Vec::new());
    }
    let field = field.as_array_mut().expect("glTF field is an array");
    field.push(item);
    field.len() - 1
}

fn append_view(
    root: &mut Value,
    offset: usize,
    length: usize,
    target: Option<u32>,
) -> Result<usize> {
    if !offset.is_multiple_of(4) {
        return Err(format!("buffer view offset {offset} is not 4-byte aligned"));
    }
    let offset =
        u32::try_from(offset).map_err(|_| "buffer view offset exceeds 4 GiB".to_string())?;
    let length = u32::try_from(length).map_err(|_| "buffer view exceeds 4 GiB".to_string())?;
    let mut view = Map::new();
    view.insert("buffer".into(), Value::from(0u32));
    view.insert("byteLength".into(), Value::from(length));
    view.insert("byteOffset".into(), Value::from(offset));
    if let Some(target) = target {
        view.insert("target".into(), Value::from(target));
    }
    Ok(append(root, "bufferViews", Value::Object(view)))
}

fn align4(bin: &mut Vec<u8>) {
    let padding = (4 - bin.len() % 4) % 4;
    if padding > 0 {
        bin.resize(bin.len() + padding, 0);
    }
}

fn pad4(length: usize) -> usize {
    (4 - length % 4) % 4
}

fn write_glb(path: &Path, root: &Value, bin: &[u8]) -> Result<u64> {
    const SPACES: [u8; 3] = [b' '; 3];
    const ZEROS: [u8; 3] = [0; 3];

    let json = serde_json::to_vec(&Ordered(root, ""))
        .map_err(|error| format!("encode glTF JSON: {error}"))?;
    let json_padding = pad4(json.len());
    let bin_padding = pad4(bin.len());
    let json_length = json.len() + json_padding;
    let bin_length = if bin.is_empty() {
        0
    } else {
        bin.len() + bin_padding
    };

    let mut total = 12 + 8 + json_length;
    if bin_length > 0 {
        total += 8 + bin_length;
    }
    let total = u32::try_from(total).map_err(|_| "GLB exceeds 4 GiB".to_string())?;
    let json_length =
        u32::try_from(json_length).map_err(|_| "GLB JSON chunk exceeds 4 GiB".to_string())?;
    let bin_length =
        u32::try_from(bin_length).map_err(|_| "GLB BIN chunk exceeds 4 GiB".to_string())?;

    let file = File::create(path).map_err(|error| format!("write {}: {error}", path.display()))?;
    let mut out = BufWriter::new(file);
    let result = (|| -> std::io::Result<()> {
        out.write_all(b"glTF")?;
        out.write_all(&2u32.to_le_bytes())?;
        out.write_all(&total.to_le_bytes())?;
        out.write_all(&json_length.to_le_bytes())?;
        out.write_all(b"JSON")?;
        out.write_all(&json)?;
        out.write_all(&SPACES[..json_padding])?;
        if bin_length > 0 {
            out.write_all(&bin_length.to_le_bytes())?;
            out.write_all(b"BIN\0")?;
            out.write_all(bin)?;
            out.write_all(&ZEROS[..bin_padding])?;
        }
        out.flush()
    })();
    result.map_err(|error| format!("write {}: {error}", path.display()))?;
    Ok(total as u64)
}

fn bin_name(path: &Path) -> String {
    match path.file_stem().and_then(|stem| stem.to_str()) {
        Some(stem) if !stem.is_empty() => format!("{stem}.bin"),
        _ => "buffer.bin".to_owned(),
    }
}

fn image_extension(mime: &str) -> Result<&'static str> {
    match mime {
        "image/png" => Ok(".png"),
        "image/jpeg" => Ok(".jpg"),
        "image/webp" => Ok(".webp"),
        "image/ktx2" => Ok(".ktx2"),
        other => Err(format!("unsupported image MIME type '{other}'")),
    }
}

/// Blender's `ImageData.adjusted_name`: drop directories and the image extension, preserve datablock suffixes,
/// strip reserved URL and path characters and cap the length so a suffix still fits.
fn safe_stem(key: &str) -> String {
    // Image keys may carry a channel/colour-space suffix (`path|channels|space`); name the file
    // after the image itself so channels of one image differ only by the deduplication suffix.
    let source = key.split('|').next().unwrap_or(key);
    let file = source.rsplit(['/', '\\']).next().unwrap_or(source);
    let file = match Path::new(file).extension().and_then(|value| value.to_str()) {
        Some(extension)
            if IMAGE_EXTENSIONS
                .iter()
                .any(|known| extension.eq_ignore_ascii_case(known)) =>
        {
            &file[..file.len() - extension.len() - 1]
        }
        _ => file,
    };

    let mut name = String::with_capacity(file.len().min(MAX_STEM));
    for character in file.chars() {
        if name.len() + character.len_utf8() > MAX_STEM {
            break;
        }

        if character.is_control()
            || matches!(
                character,
                '!' | '#'
                    | '$'
                    | '&'
                    | '\''
                    | '('
                    | ')'
                    | '*'
                    | '+'
                    | ','
                    | '/'
                    | ':'
                    | ';'
                    | '<'
                    | '>'
                    | '?'
                    | '@'
                    | '['
                    | '\\'
                    | ']'
                    | '^'
                    | '`'
                    | '{'
                    | '|'
                    | '}'
                    | '~'
            )
        {
            continue;
        }
        name.push(character);
    }

    let name = name.trim_matches(|character| character == ' ' || character == '.');
    if name.is_empty() {
        return "Image".to_owned();
    }
    if is_reserved(name) {
        return format!("_{name}");
    }
    name.to_owned()
}

fn is_reserved(name: &str) -> bool {
    let upper = name.to_ascii_uppercase();
    matches!(
        upper.as_str(),
        "CON"
            | "PRN"
            | "AUX"
            | "NUL"
            | "COM1"
            | "COM2"
            | "COM3"
            | "COM4"
            | "COM5"
            | "COM6"
            | "COM7"
            | "COM8"
            | "COM9"
            | "LPT1"
            | "LPT2"
            | "LPT3"
            | "LPT4"
            | "LPT5"
            | "LPT6"
            | "LPT7"
            | "LPT8"
            | "LPT9"
    )
}

fn unique_name(base: &str, extension: &str, used: &mut HashSet<String>) -> String {
    let mut name = String::with_capacity(base.len() + extension.len() + 4);
    name.push_str(base);
    name.push_str(extension);
    let mut suffix = 1;
    while used.contains(&name) {
        name.truncate(base.len());
        name.push('-');
        name.push_str(&suffix.to_string());
        name.push_str(extension);
        suffix += 1;
    }
    used.insert(name.clone());
    name
}

/// Percent-encode everything outside the RFC 3986 unreserved set.
fn uri_escape(value: &str) -> String {
    const HEX: [u8; 16] = *b"0123456789ABCDEF";
    let mut escaped = String::with_capacity(value.len());
    for &byte in value.as_bytes() {
        if byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_' | b'.' | b'~') {
            escaped.push(byte as char);
        } else {
            escaped.push('%');
            escaped.push(HEX[(byte >> 4) as usize] as char);
            escaped.push(HEX[(byte & 0x0f) as usize] as char);
        }
    }
    escaped
}

/// Blender serializes texture and image references on first use during
/// material traversal. Gatherers discover sockets in shader order instead.
fn order_resources(root: &mut Value, images: &mut BTreeMap<usize, (String, Vec<u8>)>) {
    fn remap(target: &mut Value, order: &mut Vec<usize>) {
        if let Some(old) = target.as_u64().map(|v| v as usize) {
            let index = order.iter().position(|&i| i == old).unwrap_or_else(|| {
                order.push(old);
                order.len() - 1
            });
            *target = json!(index);
        }
    }
    fn reorder(list: &mut [Value], order: &mut Vec<usize>) {
        let mut rest = vec![true; list.len()];
        for &old in order.iter() {
            rest[old] = false;
        }
        order.extend(
            rest.into_iter()
                .enumerate()
                .filter_map(|(i, b)| b.then_some(i)),
        );
        let mut copy = order
            .iter()
            .map(|&old| list[old].take())
            .collect::<Vec<_>>();
        list.swap_with_slice(&mut copy);
    }
    // The add-on visits extensions before PBR fields. Some candidates
    // are registered for every Principled material, then pruned globally.
    let mut order = vec![];
    for m in root["materials"].as_array().into_iter().flatten() {
        if m["extensions"].get("KHR_materials_unlit").is_some() {
            order.push("KHR_materials_unlit");
            if m.pointer("/pbrMetallicRoughness/baseColorTexture/extensions/KHR_texture_transform")
                .is_some()
            {
                order.push("KHR_texture_transform");
            }
            continue;
        }
        for ext in [
            "KHR_materials_clearcoat",
            "KHR_materials_transmission",
            "KHR_materials_emissive_strength",
            "KHR_materials_volume",
            "KHR_materials_specular",
            "KHR_materials_sheen",
            "KHR_materials_anisotropy",
            "KHR_materials_iridescence",
            "KHR_materials_dispersion",
            "KHR_materials_ior",
        ] {
            let fields = &m["extensions"][ext];
            if fields
                .as_object()
                .into_iter()
                .flatten()
                .any(|(_, v)| v.pointer("/extensions/KHR_texture_transform").is_some())
            {
                order.push("KHR_texture_transform");
            }
            if ext == "KHR_materials_iridescence"
                && m["extensions"]["KHR_materials_dispersion"].is_object()
                || !fields.is_null()
                || matches!(
                    ext,
                    "KHR_materials_clearcoat"
                        | "KHR_materials_transmission"
                        | "KHR_materials_emissive_strength"
                        | "KHR_materials_specular"
                        | "KHR_materials_anisotropy"
                        | "KHR_materials_ior"
                )
            {
                order.push(ext);
            }
        }
        if [
            "/normalTexture",
            "/occlusionTexture",
            "/emissiveTexture",
            "/pbrMetallicRoughness/baseColorTexture",
            "/pbrMetallicRoughness/metallicRoughnessTexture",
        ]
        .iter()
        .any(|path| {
            m.pointer(path)
                .is_some_and(|v| v["extensions"]["KHR_texture_transform"].is_object())
        }) {
            order.push("KHR_texture_transform");
        }
    }
    if let Some(used) = root.get_mut("extensionsUsed").and_then(Value::as_array_mut) {
        used.sort_by_key(|ext| ext == "KHR_animation_pointer");
        let mut found: Vec<_> = used
            .iter()
            .filter(|v| order.iter().any(|&s| s == *v))
            .cloned()
            .collect();
        found.sort_by_key(|v| order.iter().position(|&s| s == v));
        let mut values = found.into_iter();
        for v in used.iter_mut().filter(|v| order.iter().any(|&s| s == *v)) {
            *v = values.next().unwrap();
        }
    }
    let mut textures = vec![];
    if let Some(materials) = root.get_mut("materials").and_then(Value::as_array_mut) {
        for mat in materials {
            for pointer in [
                "/emissiveTexture",
                "/extensions/KHR_materials_clearcoat/clearcoatTexture",
                "/extensions/KHR_materials_clearcoat/clearcoatRoughnessTexture",
                "/extensions/KHR_materials_clearcoat/clearcoatNormalTexture",
                "/extensions/KHR_materials_transmission/transmissionTexture",
                "/extensions/KHR_materials_volume/thicknessTexture",
                "/extensions/KHR_materials_specular/specularTexture",
                "/extensions/KHR_materials_specular/specularColorTexture",
                "/extensions/KHR_materials_sheen/sheenColorTexture",
                "/extensions/KHR_materials_sheen/sheenRoughnessTexture",
                "/extensions/KHR_materials_anisotropy/anisotropyTexture",
                "/extensions/KHR_materials_iridescence/iridescenceTexture",
                "/extensions/KHR_materials_iridescence/iridescenceThicknessTexture",
                "/normalTexture",
                "/occlusionTexture",
                "/pbrMetallicRoughness/baseColorTexture",
                "/pbrMetallicRoughness/metallicRoughnessTexture",
            ] {
                if let Some(id) = mat
                    .pointer_mut(pointer)
                    .and_then(|info| info.get_mut("index"))
                {
                    remap(id, &mut textures);
                }
            }
        }
    }
    let Some(list) = root.get_mut("textures").and_then(Value::as_array_mut) else {
        return;
    };
    reorder(list, &mut textures);
    let mut image_order = vec![];
    for t in list {
        for pointer in [
            "/extensions/KHR_texture_basisu/source",
            "/extensions/EXT_texture_webp/source",
            "/source",
        ] {
            if let Some(id) = t.pointer_mut(pointer) {
                remap(id, &mut image_order);
            }
        }
    }
    if let Some(list) = root.get_mut("images").and_then(Value::as_array_mut) {
        reorder(list, &mut image_order);
        let mut old = std::mem::take(images);
        for (i, j) in image_order.into_iter().enumerate() {
            images.insert(i, old.remove(&j).unwrap());
        }
    }
}
