//! "asset.export" and "export.glb": the scene written for another tool.
//!
//! GLB and .gltf come from the evaluated frame through `ba_core::glb`, with
//! the document's material names and PBR images, then have their textures
//! resized and their geometry compressed as asked, and with the objects'
//! motion over a frame range as an animation; OBJ, STL and FBX come from the
//! polygon model, FBX with its images embedded. USD and Alembic have no native writer and are refused
//! by name, as is anything else this writer would silently drop.
use super::{
    NativeContext, animation, draco, elapsed_ms, failed, fbx,
    files::{Output, Payload, same_file, stage_beside},
    flag, gltf, invalid, meshopt,
    names, obj, required_text,
    scene::{self, Selection},
    stl, text,
};
use ba_core::{
    dom::{
        Handle, Kind, NativeEngine,
        media::{ImagePixels, decode_image_pixels},
    },
    glb::{
        CustomAttributeNote, EntityNote, EntityNotes, ExportOptions, MaterialNote, MaterialNotes,
        MeshNote, TextureNote, TextureTransform,
    },
};
use ba_protocol::{CommandError, ErrorCode};
use rayon::prelude::*;
use serde_json::{Map, Value, json};
use std::collections::{HashMap, HashSet};
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

const EXTENSIONS: &str = ".glb, .gltf, .usd, .usda, .usdc, .usdz, .abc, .obj, .stl, .fbx";
const LIMITS: &[&str] = &[
    "triangles",
    "primitives",
    "materials",
    "textures",
    "max_texture_edge",
    "texture_bytes",
    "total_bytes",
];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Format {
    Glb,
    Gltf,
    Usd,
    Abc,
    Obj,
    Stl,
    Fbx,
}

impl Format {
    /// The result's lower-case format name.
    pub fn name(self) -> &'static str {
        match self {
            Self::Glb => "glb",
            Self::Gltf => "gltf",
            Self::Usd => "usd",
            Self::Abc => "abc",
            Self::Obj => "obj",
            Self::Stl => "stl",
            Self::Fbx => "fbx",
        }
    }

    fn spec_name(self) -> &'static str {
        match self {
            Self::Glb => "GLB",
            Self::Gltf => "GLTF",
            Self::Usd => "USD",
            Self::Abc => "ALEMBIC",
            Self::Obj => "OBJ",
            Self::Stl => "STL",
            Self::Fbx => "FBX",
        }
    }

    fn what(self) -> &'static str {
        match self {
            Self::Glb => "binary glTF",
            Self::Gltf => "separate files (.gltf + .bin)",
            Self::Usd => "USD",
            Self::Abc => "Alembic",
            Self::Obj => "OBJ",
            Self::Stl => "STL",
            Self::Fbx => "FBX",
        }
    }

    fn extensions(self) -> &'static str {
        match self {
            Self::Glb => ".glb",
            Self::Gltf => ".gltf",
            Self::Usd => ".usd, .usda, .usdc or .usdz",
            Self::Abc => ".abc",
            Self::Obj => ".obj",
            Self::Stl => ".stl",
            Self::Fbx => ".fbx",
        }
    }

    pub fn from_path(path: &Path) -> Option<Self> {
        match path.extension()?.to_str()?.to_ascii_lowercase().as_str() {
            "glb" => Some(Self::Glb),
            "gltf" => Some(Self::Gltf),
            "usd" | "usda" | "usdc" | "usdz" => Some(Self::Usd),
            "abc" => Some(Self::Abc),
            "obj" => Some(Self::Obj),
            "stl" => Some(Self::Stl),
            "fbx" => Some(Self::Fbx),
            _ => None,
        }
    }

    fn from_spec_name(name: &str) -> Option<Self> {
        [
            Self::Glb,
            Self::Gltf,
            Self::Usd,
            Self::Abc,
            Self::Obj,
            Self::Stl,
            Self::Fbx,
        ]
        .into_iter()
        .find(|format| format.spec_name().eq_ignore_ascii_case(name.trim()))
    }
}

/// The format the path's extension sets; an explicit format must be that one.
fn resolve_format(params: &Value, path: &Path) -> Result<Format, CommandError> {
    let from_path = Format::from_path(path);
    let Some(requested) = text(params, "format")? else {
        return from_path.ok_or_else(|| {
            invalid(
                format!(
                    "Cannot tell the export format from '{}': the path must end in one of {EXTENSIONS}",
                    path.display()
                ),
                "Use one of those extensions; the format follows from it.",
            )
        });
    };
    let requested = Format::from_spec_name(requested).ok_or_else(|| {
        invalid(
            format!("Unsupported asset format '{requested}'"),
            "Omit format: the path's extension sets it.",
        )
    })?;
    match from_path {
        Some(format) if format == requested => Ok(format),
        Some(format) => Err(invalid(
            format!(
                "path ends in .{}; use format: '{}' for {} or a {} path for {}",
                path.extension()
                    .and_then(|ext| ext.to_str())
                    .unwrap_or_default()
                    .to_ascii_lowercase(),
                format.spec_name(),
                format.what(),
                requested.extensions(),
                requested.what()
            ),
            "Omit format: the path's extension sets it.",
        )),
        None => Err(invalid(
            format!(
                "path '{}' does not end in {}, which format '{}' writes",
                path.display(),
                requested.extensions(),
                requested.spec_name()
            ),
            format!(
                "Use a {} path, or omit format and let the extension set it.",
                requested.extensions()
            ),
        )),
    }
}

/// A request the native writers cannot honour is refused, never approximated.
fn unsupported(message: impl Into<String>, hint: impl Into<String>) -> CommandError {
    CommandError::new(ErrorCode::InvalidState, message).with_hint(hint)
}

struct Policy {
    max_texture_edge: Option<u64>,
    budget: Option<Map<String, Value>>,
}

fn policy(params: &Value, gltf: bool) -> Result<Policy, CommandError> {
    let max_texture_edge = match params.get("max_texture_edge") {
        None | Some(Value::Null) => None,
        Some(value) => Some(
            value
                .as_u64()
                .filter(|v| (1..=16384).contains(v))
                .ok_or_else(|| {
                    invalid(
                        "max_texture_edge must be an integer from 1 to 16384",
                        "Pass the longest texture side in pixels, e.g. 1024.",
                    )
                })?,
        ),
    };
    let budget = match params.get("budget") {
        None | Some(Value::Null) => None,
        Some(Value::Object(limits)) => {
            for (key, value) in limits {
                if !LIMITS.contains(&key.as_str()) {
                    return Err(invalid(
                        format!("Unknown budget limit '{key}'"),
                        format!("Limits: {}.", LIMITS.join(", ")),
                    ));
                }
                if value.as_u64().is_none_or(|v| v < 1) {
                    return Err(invalid(
                        format!("budget.{key} must be a positive integer"),
                        "Pass the most the export may have, e.g. {\"triangles\": 100000}.",
                    ));
                }
            }
            Some(limits.clone())
        }
        Some(_) => {
            return Err(invalid(
                "budget must be an object of limits",
                "e.g. {\"triangles\": 100000, \"texture_bytes\": 67108864}.",
            ));
        }
    };
    if !gltf && (max_texture_edge.is_some() || budget.is_some()) {
        return Err(invalid(
            "max_texture_edge and budget need a glTF export",
            "Export to a .glb or .gltf path, or omit them.",
        ));
    }
    Ok(Policy {
        max_texture_edge,
        budget,
    })
}

fn frame(params: &Value, key: &str) -> Result<Option<i64>, CommandError> {
    match params.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(value) => value.as_i64().map(Some).ok_or_else(|| {
            invalid(
                format!("'{key}' must be an integer frame"),
                "Example: {\"frame_start\": 1, \"frame_end\": 48}.",
            )
        }),
    }
}

/// Whether bytes are a PNG file.
fn is_png(bytes: &[u8]) -> bool {
    bytes.starts_with(b"\x89PNG\r\n\x1a\n")
}

/// Whether bytes are a JPEG file.
fn is_jpeg(bytes: &[u8]) -> bool {
    bytes.starts_with(b"\xff\xd8\xff")
}

#[derive(Clone, Debug)]
struct Rgba8 {
    width: u32,
    height: u32,
    data: Arc<[u8]>,
}

#[derive(Clone)]
enum RawImage {
    Encoded(Arc<[u8]>),
    Bytes(Arc<[u8]>),
    Pixels(Arc<Rgba8>),
}

fn channel_u8(value: f32) -> u8 {
    if !value.is_finite() {
        0
    } else {
        (value.clamp(0., 1.) * 255.).round() as u8
    }
}

fn pixels_to_rgba8(pixels: &ImagePixels) -> Rgba8 {
    let width = pixels.width;
    let height = pixels.height;
    let row = width as usize * 4;
    let mut data = Vec::with_capacity(pixels.rgba.len());
    for y in (0..height as usize).rev() {
        for pixel in pixels.rgba[y * row..(y + 1) * row].as_chunks::<4>().0 {
            for &value in pixel {
                data.push(channel_u8(value));
            }
        }
    }
    Rgba8 {
        width,
        height,
        data: data.into(),
    }
}

fn decode_rgba8(bytes: &[u8]) -> Result<Rgba8, String> {
    if let Ok(image) = image::load_from_memory(bytes) {
        let rgba = image.to_rgba8();
        let (width, height) = rgba.dimensions();
        return Ok(Rgba8 {
            width,
            height,
            data: rgba.into_raw().into(),
        });
    }
    let pixels = decode_image_pixels(bytes).map_err(|error| error.message)?;
    Ok(pixels_to_rgba8(&pixels))
}

/// Read one authored Image once: packed or external bytes when there are any,
/// otherwise its pixels. The live document is never touched.
fn read_raw_image(
    engine: &NativeEngine,
    files: &dyn super::files::FileHost,
    handle: Handle,
    doc_path: &str,
) -> Result<RawImage, CommandError> {
    let value = engine
        .value(handle)
        .map_err(|error| failed(format!("glTF export image: {}", error.message)))?;
    let name = value.id_name().to_owned();
    let packed = engine.image_packed_bytes(handle).ok().flatten();
    let ephemeral = engine.image_is_ephemeral_packed(handle);
    if let Some(bytes) = packed {
        if !ephemeral {
            if bytes.starts_with(b"v/1\x01") {
                let pixels = engine
                    .image_pixels(handle)
                    .map_err(|error| failed(format!("glTF export image '{name}': {}", error.message)))?;
                return Ok(RawImage::Pixels(Arc::new(pixels_to_rgba8(&pixels))));
            }
            return Ok(classify_image_bytes(bytes));
        }
        if is_png(&bytes) || is_jpeg(&bytes) {
            return Ok(RawImage::Encoded(bytes.into()));
        }
        let pixels = engine
            .image_pixels(handle)
            .map_err(|error| failed(format!("glTF export image '{name}': {}", error.message)))?;
        return Ok(RawImage::Pixels(Arc::new(pixels_to_rgba8(&pixels))));
    }
    let raw_fp = engine.image_filepath(handle).unwrap_or_default();
    if !raw_fp.is_empty() {
        let lib_path = value.follow("id.lib").map(|lib| {
            let fp = if lib.field("filepath").is_some() && !lib.string("filepath").is_empty() {
                lib.string("filepath")
            } else {
                lib.string("name")
            };
            fp.to_owned()
        });
        let base_blend = if let Some(ref lfp) = lib_path {
            let lexp = crate::expand_path(lfp, doc_path)
                .map_err(|e| failed(format!("glTF export library '{lfp}': {}", e.message)))?;
            let lres = files
                .source(Path::new(&lexp))
                .map_err(|e| failed(format!("glTF export library '{lfp}': {}", e.message)))?;
            lres.to_string_lossy().into_owned()
        } else {
            doc_path.to_owned()
        };
        let expanded = crate::expand_path(&raw_fp, &base_blend)
            .map_err(|e| failed(format!("glTF export texture '{raw_fp}': {}", e.message)))?;
        let resolved = files
            .source(Path::new(&expanded))
            .map_err(|e| failed(format!("glTF export texture '{raw_fp}': {}", e.message)))?;
        let bytes = files
            .read(&resolved)
            .map_err(|e| failed(format!("glTF export texture '{raw_fp}': {}", e.message)))?;
        if bytes.is_empty() {
            return Err(failed(format!(
                "glTF export texture '{raw_fp}': the file is empty"
            )));
        }
        return Ok(classify_image_bytes(bytes));
    }
    let source = value.int("source");
    let gen_x = value.int("gen_x");
    let gen_y = value.int("gen_y");
    if source == 4 && gen_x > 0 && gen_y > 0 {
        let width = u32::try_from(gen_x)
            .ok()
            .filter(|w| *w > 0 && *w <= 32768)
            .ok_or_else(|| failed(format!("glTF export image '{name}': invalid width")))?;
        let height = u32::try_from(gen_y)
            .ok()
            .filter(|h| *h > 0 && *h <= 32768)
            .ok_or_else(|| failed(format!("glTF export image '{name}': invalid height")))?;
        if u64::from(width) * u64::from(height) > 268_435_456 {
            return Err(failed(format!(
                "glTF export image '{name}': generated image is too large"
            )));
        }
        let color = value.floats::<4>("gen_color");
        let pixel = color.map(channel_u8);
        let mut data = Vec::with_capacity(width as usize * height as usize * 4);
        for _ in 0..width as usize * height as usize {
            data.extend_from_slice(&pixel);
        }
        return Ok(RawImage::Pixels(Arc::new(Rgba8 {
            width,
            height,
            data: data.into(),
        })));
    }
    let pixels = engine
        .image_pixels(handle)
        .map_err(|error| failed(format!("glTF export image '{name}': {}", error.message)))?;
    Ok(RawImage::Pixels(Arc::new(pixels_to_rgba8(&pixels))))
}

fn classify_image_bytes(bytes: Vec<u8>) -> RawImage {
    if is_png(&bytes) || is_jpeg(&bytes) {
        RawImage::Encoded(bytes.into())
    } else {
        RawImage::Bytes(bytes.into())
    }
}

fn encode_png_rgba8(width: u32, height: u32, data: &[u8], rgb: bool) -> Result<Vec<u8>, String> {
    let mut out = Vec::new();
    let mut encoder = png::Encoder::new(&mut out, width, height);
    encoder.set_color(if rgb {
        png::ColorType::Rgb
    } else {
        png::ColorType::Rgba
    });
    encoder.set_depth(png::BitDepth::Eight);
    encoder.set_compression(png::Compression::Fast);
    encoder.set_filter(png::Filter::Sub);
    let mut writer = encoder.write_header().map_err(|e| e.to_string())?;
    if rgb {
        let mut bytes = Vec::with_capacity(data.len() / 4 * 3);
        for pixel in data.as_chunks::<4>().0 {
            bytes.extend_from_slice(&pixel[..3]);
        }
        writer.write_image_data(&bytes).map_err(|e| e.to_string())?;
    } else {
        writer.write_image_data(data).map_err(|e| e.to_string())?;
    }
    writer.finish().map_err(|e| e.to_string())?;
    Ok(out)
}

fn encode_jpeg_rgba8(width: u32, height: u32, data: &[u8], quality: u8) -> Result<Vec<u8>, String> {
    let rgb: Vec<u8> = data
        .as_chunks::<4>()
        .0
        .iter()
        .flat_map(|pixel| [pixel[0], pixel[1], pixel[2]])
        .collect();
    let mut out = Vec::new();
    image::codecs::jpeg::JpegEncoder::new_with_quality(&mut out, quality)
        .encode(
            &rgb,
            width,
            height,
            image::ExtendedColorType::Rgb8,
        )
        .map_err(|e| e.to_string())?;
    Ok(out)
}

fn encode_rgba8(image: &Rgba8, format: &str) -> Result<Arc<[u8]>, String> {
    if format == "JPEG" {
        return encode_jpeg_rgba8(image.width, image.height, &image.data, 75).map(Into::into);
    }
    let opaque = image
        .data
        .as_chunks::<4>()
        .0
        .iter()
        .all(|pixel| pixel[3] == 255);
    encode_png_rgba8(image.width, image.height, &image.data, opaque).map(Into::into)
}

fn passthrough(raw: &RawImage, format: &str) -> Option<Arc<[u8]>> {
    match raw {
        RawImage::Encoded(bytes) => {
            if format == "AUTO" || is_jpeg(bytes) {
                Some(bytes.clone())
            } else {
                None
            }
        }
        _ => None,
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct PackKey {
    channels: [Option<(u64, u8)>; 4],
}

fn register_pack(
    key: PackKey,
    packs: &mut Vec<PackKey>,
    indices: &mut HashMap<PackKey, usize>,
) -> usize {
    if let Some(&index) = indices.get(&key) {
        return index;
    }
    let index = packs.len();
    packs.push(key);
    indices.insert(key, index);
    index
}

fn pack_rgba8(key: &PackKey, decoded: &HashMap<u64, Arc<Rgba8>>) -> Result<Arc<[u8]>, String> {
    let mut width = 0u32;
    let mut height = 0u32;
    for channel in key.channels.iter().flatten() {
        let source = decoded
            .get(&channel.0)
            .ok_or_else(|| "packed image source was not decoded".to_string())?;
        width = width.max(source.width);
        height = height.max(source.height);
    }
    let width = width.max(1);
    let height = height.max(1);
    let mut data = vec![255u8; width as usize * height as usize * 4];
    for (out_channel, slot) in key.channels.iter().enumerate() {
        let Some((handle, channel)) = slot else {
            continue;
        };
        let source = &decoded[handle];
        for y in 0..height as usize {
            let sy = if source.height == height {
                y
            } else {
                (y * source.height as usize / height as usize)
                    .min(source.height as usize - 1)
            };
            for x in 0..width as usize {
                let sx = if source.width == width {
                    x
                } else {
                    (x * source.width as usize / width as usize)
                        .min(source.width as usize - 1)
                };
                let src = (sy * source.width as usize + sx) * 4 + *channel as usize;
                let dst = (y * width as usize + x) * 4 + out_channel;
                data[dst] = source.data[src];
            }
        }
    }
    encode_png_rgba8(width, height, &data, false).map(Into::into)
}

fn node_kind(engine: &NativeEngine, node: Handle) -> String {
    engine
        .value(node)
        .map(|value| value.string("idname").to_owned())
        .unwrap_or_default()
}

fn socket_value(engine: &NativeEngine, socket: Handle) -> Option<Value> {
    engine.get_json(socket, "default_value").ok()
}

fn socket_float(engine: &NativeEngine, socket: Handle) -> Option<f32> {
    let value = socket_value(engine, socket)?;
    value
        .as_f64()
        .or_else(|| value.as_array().and_then(|list| list.first()).and_then(Value::as_f64))
        .map(|value| value as f32)
}

fn socket_floats<const N: usize>(engine: &NativeEngine, socket: Handle) -> Option<[f32; N]> {
    scene::floats::<N>(socket_value(engine, socket))
}

/// The source node, source output socket and output identifier feeding a socket.
fn linked_socket(
    engine: &NativeEngine,
    tree: Handle,
    socket: Handle,
) -> Option<(Handle, Handle, String)> {
    let links = engine.links(tree).ok()?;
    let nodes = engine.nodes(tree).ok()?;
    for link in links {
        let value = engine.value(link).ok()?;
        let flag = value.int("flag");
        if value.ptr("tosock") != socket.old() || flag & 16 != 0 {
            continue;
        }
        let from_node_old = value.ptr("fromnode");
        let from_sock_old = value.ptr("fromsock");
        let source = nodes.iter().copied().find(|node| node.old() == from_node_old)?;
        let output = engine
            .outputs(source)
            .ok()?
            .into_iter()
            .find(|output| output.old() == from_sock_old)?;
        let identifier = engine.value(output).ok()?.string("identifier").to_owned();
        return Some((source, output, identifier));
    }
    None
}

fn socket_by_names(engine: &NativeEngine, node: Handle, names: &[&str]) -> Option<Handle> {
    for name in names {
        if let Ok(socket) = engine.find_socket(node, name) {
            return Some(socket);
        }
    }
    None
}

fn input_socket(engine: &NativeEngine, node: Handle, names: &[&str]) -> Option<Handle> {
    socket_by_names(engine, node, names)
}

fn node_string_property(engine: &NativeEngine, node: Handle, key: &str) -> Option<String> {
    if let Ok(value) = engine.get_json(node, key)
        && let Some(text) = value.as_str()
        && !text.is_empty()
    {
        return Some(text.to_owned());
    }
    let value = engine.value(node).ok()?;
    if value.field(key).is_some() {
        let text = value.string(key);
        if !text.is_empty() {
            return Some(text.to_owned());
        }
    }
    if let Some(storage) = value.follow("storage")
        && storage.field(key).is_some()
    {
        let text = storage.string(key);
        if !text.is_empty() {
            return Some(text.to_owned());
        }
    }
    None
}

fn socket_default_f32(engine: &NativeEngine, socket: Handle) -> Option<f32> {
    socket_float(engine, socket)
}

/// A scalar read through a linked Value/Math(MULTIPLY) node or an unlinked socket default.
fn scalar_input(engine: &NativeEngine, tree: Handle, node: Handle, names: &[&str]) -> Option<f32> {
    let socket = input_socket(engine, node, names)?;
    let Some((source, output, _)) = linked_socket(engine, tree, socket) else {
        return socket_default_f32(engine, socket);
    };
    match node_kind(engine, source).as_str() {
        "ShaderNodeValue" => socket_default_f32(engine, output)
            .or_else(|| input_socket(engine, source, &["Value"]).and_then(|s| socket_default_f32(engine, s))),
        "ShaderNodeMath" => {
            if engine.value(source).ok()?.string("operation") != "MULTIPLY" {
                return None;
            }
            let a = input_socket(engine, source, &["Value"]).and_then(|s| {
                if linked_socket(engine, tree, s).is_none() {
                    socket_default_f32(engine, s)
                } else {
                    None
                }
            });
            let inputs = engine.inputs(source).ok()?;
            let second = inputs.get(1).copied().and_then(|s| {
                if linked_socket(engine, tree, s).is_none() {
                    socket_default_f32(engine, s)
                } else {
                    None
                }
            });
            match (a, second) {
                (Some(a), Some(b)) => Some(a * b),
                (Some(value), None) | (None, Some(value)) => Some(value),
                _ => None,
            }
        }
        _ => socket_default_f32(engine, socket),
    }
}

fn mapping_transform(
    engine: &NativeEngine,
    mapping: Handle,
    warnings: &mut Vec<String>,
    material_name: &str,
) -> Option<TextureTransform> {
    let vector_type = engine.value(mapping).ok()?.int("custom1") as i32;
    let location = input_socket(engine, mapping, &["Location"])
        .and_then(|s| socket_floats::<3>(engine, s))
        .unwrap_or([0.; 3]);
    let rotation = input_socket(engine, mapping, &["Rotation"])
        .and_then(|s| socket_floats::<3>(engine, s))
        .unwrap_or([0.; 3]);
    let scale = input_socket(engine, mapping, &["Scale"])
        .and_then(|s| socket_floats::<3>(engine, s))
        .unwrap_or([1.; 3]);
    if rotation[0] != 0.0 || rotation[1] != 0.0 {
        warnings.push(format!(
            "material '{material_name}': only Z rotation can be exported as a texture transform"
        ));
        return None;
    }
    if vector_type == 3 {
        warnings.push(format!(
            "material '{material_name}': Mapping type NORMAL cannot be exported, texture transform skipped"
        ));
        return None;
    }
    let mut offset = [location[0], location[1]];
    let mut angle = rotation[2];
    let mut factors = [scale[0], scale[1]];
    match vector_type {
        1 => {
            if (angle.abs() > 1e-5 && (factors[0] - factors[1]).abs() > 1e-5)
                || factors[0].abs() < 1e-5
                || factors[1].abs() < 1e-5
            {
                warnings.push(format!(
                    "material '{material_name}': Mapping type TEXTURE cannot be inverted, texture transform skipped"
                ));
                return None;
            }
            let (sin, cos) = (-angle).sin_cos();
            let (x, y) = (-offset[0], -offset[1]);
            offset = [
                (cos * x - sin * y) / factors[0],
                (sin * x + cos * y) / factors[1],
            ];
            angle = -angle;
            factors = [1.0 / factors[0], 1.0 / factors[1]];
        }
        2 => offset = [0.0, 0.0],
        _ => {}
    }
    let (sin, cos) = angle.sin_cos();
    let gltf_offset = [
        offset[0] - factors[1] * sin,
        1.0 - offset[1] - factors[1] * cos,
    ];
    let transform = TextureTransform {
        offset: (gltf_offset[0] != 0.0 || gltf_offset[1] != 0.0).then_some(gltf_offset),
        rotation: (angle != 0.0).then_some(angle),
        scale: (factors[0] != 1.0 || factors[1] != 1.0).then_some(factors),
    };
    (!transform.is_empty()).then_some(transform)
}

#[derive(Clone, Default)]
struct Binding {
    tex_coord: u32,
    transform: Option<TextureTransform>,
}

#[derive(Clone)]
struct ImageRef {
    handle: Handle,
    binding: Binding,
}

#[derive(Clone)]
struct ChannelRef {
    handle: Handle,
    channel: usize,
    binding: Binding,
}

fn texture_binding(
    engine: &NativeEngine,
    tree: Handle,
    texture: Handle,
    uv_names: &[String],
    active_uv: usize,
    warnings: &mut Vec<String>,
    material_name: &str,
) -> Binding {
    let mut binding = Binding::default();
    let mut node = texture;
    for _ in 0..16 {
        let Some(vector) = input_socket(engine, node, &["Vector"]) else {
            break;
        };
        let Some((source, _, output)) = linked_socket(engine, tree, vector) else {
            break;
        };
        match node_kind(engine, source).as_str() {
            "ShaderNodeMapping" => {
                if binding.transform.is_none() {
                    binding.transform =
                        mapping_transform(engine, source, warnings, material_name);
                }
                node = source;
            }
            "ShaderNodeUVMap" => {
                if let Some(name) = node_string_property(engine, source, "uv_map")
                    && let Some(index) = uv_names.iter().position(|candidate| candidate == &name)
                {
                    binding.tex_coord = index as u32;
                }
                break;
            }
            "ShaderNodeTexCoord" => {
                if output == "UV" {
                    binding.tex_coord = active_uv as u32;
                }
                break;
            }
            "ShaderNodeAttribute" => {
                if let Some(name) = node_string_property(engine, source, "attribute_name")
                    && let Some(index) = uv_names.iter().position(|candidate| candidate == &name)
                {
                    binding.tex_coord = index as u32;
                }
                break;
            }
            _ => break,
        }
    }
    binding
}

#[allow(clippy::too_many_arguments)]
fn image_from_source(
    engine: &NativeEngine,
    tree: Handle,
    source: Handle,
    output: &str,
    uv_names: &[String],
    active_uv: usize,
    warnings: &mut Vec<String>,
    material_name: &str,
    depth: usize,
) -> Option<ImageRef> {
    if depth > 24 {
        return None;
    }
    match node_kind(engine, source).as_str() {
        "ShaderNodeTexImage" => {
            let handle = engine.ptr(source, "image").ok().flatten()?;
            let binding =
                texture_binding(engine, tree, source, uv_names, active_uv, warnings, material_name);
            Some(ImageRef { handle, binding })
        }
        "ShaderNodeNormalMap" | "ShaderNodeBump" => {
            let socket = input_socket(engine, source, &["Color", "Height"])?;
            image_from_socket(
                engine,
                tree,
                socket,
                uv_names,
                active_uv,
                warnings,
                material_name,
                depth + 1,
            )
        }
        "ShaderNodeSeparateColor" | "ShaderNodeSeparateRGB" | "ShaderNodeSeparateXYZ" => {
            let socket = input_socket(engine, source, &["Color", "Image"])?;
            image_from_socket(
                engine,
                tree,
                socket,
                uv_names,
                active_uv,
                warnings,
                material_name,
                depth + 1,
            )
        }
        _ => {
            let _ = output;
            for input in engine.inputs(source).ok()? {
                if linked_socket(engine, tree, input).is_some()
                    && let Some(found) = image_from_socket(
                        engine,
                        tree,
                        input,
                        uv_names,
                        active_uv,
                        warnings,
                        material_name,
                        depth + 1,
                    )
                {
                    return Some(found);
                }
            }
            None
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn image_from_socket(
    engine: &NativeEngine,
    tree: Handle,
    socket: Handle,
    uv_names: &[String],
    active_uv: usize,
    warnings: &mut Vec<String>,
    material_name: &str,
    depth: usize,
) -> Option<ImageRef> {
    if depth > 24 {
        return None;
    }
    let (source, _, output) = linked_socket(engine, tree, socket)?;
    image_from_source(
        engine,
        tree,
        source,
        &output,
        uv_names,
        active_uv,
        warnings,
        material_name,
        depth + 1,
    )
}

#[allow(clippy::too_many_arguments)]
fn channel_from_source(
    engine: &NativeEngine,
    tree: Handle,
    source: Handle,
    output: &str,
    uv_names: &[String],
    active_uv: usize,
    warnings: &mut Vec<String>,
    material_name: &str,
    depth: usize,
) -> Option<ChannelRef> {
    if depth > 24 {
        return None;
    }
    match node_kind(engine, source).as_str() {
        "ShaderNodeTexImage" => {
            let handle = engine.ptr(source, "image").ok().flatten()?;
            let binding =
                texture_binding(engine, tree, source, uv_names, active_uv, warnings, material_name);
            Some(ChannelRef {
                handle,
                channel: 0,
                binding,
            })
        }
        "ShaderNodeSeparateColor" | "ShaderNodeSeparateRGB" | "ShaderNodeSeparateXYZ" => {
            let channel = match output {
                "Red" | "X" => 0,
                "Green" | "Y" => 1,
                "Blue" | "Z" => 2,
                "Alpha" | "W" => 3,
                _ => 0,
            };
            let socket = input_socket(engine, source, &["Color", "Image"])?;
            let mut inner = channel_from_socket(
                engine,
                tree,
                socket,
                uv_names,
                active_uv,
                warnings,
                material_name,
                depth + 1,
            )?;
            inner.channel = channel;
            Some(inner)
        }
        _ => {
            let _ = output;
            for input in engine.inputs(source).ok()? {
                if linked_socket(engine, tree, input).is_some()
                    && let Some(found) = channel_from_socket(
                        engine,
                        tree,
                        input,
                        uv_names,
                        active_uv,
                        warnings,
                        material_name,
                        depth + 1,
                    )
                {
                    return Some(found);
                }
            }
            None
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn channel_from_socket(
    engine: &NativeEngine,
    tree: Handle,
    socket: Handle,
    uv_names: &[String],
    active_uv: usize,
    warnings: &mut Vec<String>,
    material_name: &str,
    depth: usize,
) -> Option<ChannelRef> {
    if depth > 24 {
        return None;
    }
    let (source, _, output) = linked_socket(engine, tree, socket)?;
    channel_from_source(
        engine,
        tree,
        source,
        &output,
        uv_names,
        active_uv,
        warnings,
        material_name,
        depth + 1,
    )
}

fn group_tree_name(engine: &NativeEngine, group: Handle) -> Option<String> {
    let old = engine.value(group).ok()?.ptr("id");
    if old == 0 {
        return None;
    }
    let tree = engine
        .items(Kind::ShaderNodeTree)
        .into_iter()
        .find(|handle| handle.old() == old)?;
    Some(engine.value(tree).ok()?.id_name().to_owned())
}

fn occlusion_from_groups(
    engine: &NativeEngine,
    tree: Handle,
    uv_names: &[String],
    active_uv: usize,
    warnings: &mut Vec<String>,
    material_name: &str,
) -> Option<ChannelRef> {
    for node in engine.nodes(tree).ok()? {
        if node_kind(engine, node) != "ShaderNodeGroup" {
            continue;
        }
        let is_gltf = group_tree_name(engine, node).is_some_and(|name| {
            name == "glTF Settings" || name.starts_with("glTF Material Output")
        });
        let socket = input_socket(engine, node, &["Occlusion"]);
        if !is_gltf && socket.is_none() {
            continue;
        }
        if let Some(socket) = socket
            && linked_socket(engine, tree, socket).is_some()
            && let Some(found) = channel_from_socket(
                engine,
                tree,
                socket,
                uv_names,
                active_uv,
                warnings,
                material_name,
                0,
            )
        {
            return Some(found);
        }
    }
    None
}

fn base_color_from_socket(
    engine: &NativeEngine,
    tree: Handle,
    socket: Handle,
    uv_names: &[String],
    active_uv: usize,
    warnings: &mut Vec<String>,
    material_name: &str,
) -> (Option<ImageRef>, Option<ChannelRef>) {
    let Some((source, _, output)) = linked_socket(engine, tree, socket) else {
        return (None, None);
    };
    if matches!(
        node_kind(engine, source).as_str(),
        "ShaderNodeMix" | "ShaderNodeMixRGB"
    ) && engine
        .value(source)
        .ok()
        .is_some_and(|value| value.string("blend_type") == "MULTIPLY")
    {
        let Some(inputs) = engine.inputs(source).ok() else {
            return (None, None);
        };
        let mut images = Vec::new();
        for input in inputs {
            if linked_socket(engine, tree, input).is_some()
                && let Some(image) = image_from_socket(
                    engine,
                    tree,
                    input,
                    uv_names,
                    active_uv,
                    warnings,
                    material_name,
                    0,
                )
            {
                images.push((input, image));
            }
        }
        if let Some((_, base)) = images.first().cloned() {
            let occlusion = images.iter().skip(1).find_map(|(input, _)| {
                channel_from_socket(
                    engine,
                    tree,
                    *input,
                    uv_names,
                    active_uv,
                    warnings,
                    material_name,
                    0,
                )
            });
            return (Some(base), occlusion);
        }
        let _ = output;
    }
    (
        image_from_source(
            engine,
            tree,
            source,
            &output,
            uv_names,
            active_uv,
            warnings,
            material_name,
            0,
        ),
        None,
    )
}

#[derive(Clone)]
struct PlannedMaterial {
    id: ba_scene_graph::Id,
    name: String,
    base_color: Option<(ImageRef, Binding)>,
    base_color_factor: [f32; 4],
    alpha_mode: Option<String>,
    alpha_cutoff: Option<f32>,
    rough: Option<ChannelRef>,
    metal: Option<ChannelRef>,
    roughness_factor: f32,
    metallic_factor: f32,
    normal: Option<(ImageRef, f32)>,
    occlusion: Option<ChannelRef>,
    emissive: Option<ImageRef>,
    emissive_factor: Option<[f32; 3]>,
    emissive_strength: Option<f32>,
    clearcoat_factor: Option<f32>,
    clearcoat_roughness_factor: Option<f32>,
    clearcoat_texture: Option<ImageRef>,
    clearcoat_roughness_texture: Option<ImageRef>,
    clearcoat_normal_texture: Option<(ImageRef, f32)>,
    transmission_factor: Option<f32>,
    transmission_texture: Option<ImageRef>,
    sheen_color_factor: Option<[f32; 3]>,
    sheen_roughness_factor: Option<f32>,
    sheen_color_texture: Option<ImageRef>,
    sheen_roughness_texture: Option<ImageRef>,
    extras: Option<Value>,
}

struct PreparedRoles {
    base: Option<(ImageRef, Binding)>,
    metallic_roughness: Option<(OutRef, Binding)>,
    normal: Option<(OutRef, Binding, f32)>,
    occlusion: Option<(OutRef, Binding)>,
    emissive: Option<(OutRef, Binding)>,
    clearcoat: Option<(OutRef, Binding)>,
    clearcoat_roughness: Option<(OutRef, Binding)>,
    clearcoat_normal: Option<(OutRef, Binding, f32)>,
    transmission: Option<(OutRef, Binding)>,
    sheen_color: Option<(OutRef, Binding)>,
    sheen_roughness: Option<(OutRef, Binding)>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum OutRef {
    Source(u64),
    Pack(usize),
}

fn collect_extras(engine: &NativeEngine, handle: Handle) -> Option<Value> {
    let keys = engine.idprop_keys(handle).ok()?;
    let mut map = Map::new();
    for key in keys {
        if matches!(
            key.as_str(),
            "cycles" | "cycles_visibility" | "cycles_curves" | "glTF2ExportSettings"
        ) || key.starts_with("gltf")
        {
            continue;
        }
        if let Ok(value) = engine.idprop_get(handle, &key)
            && !value.is_null()
        {
            map.insert(key, value);
        }
    }
    (!map.is_empty()).then_some(Value::Object(map))
}

fn analyze_material(
    engine: &NativeEngine,
    handle: Handle,
    uv_names: &[String],
    active_uv: usize,
    export_extras: bool,
    warnings: &mut Vec<String>,
) -> Option<PlannedMaterial> {
    let id = engine.material_frame_id(handle).ok().flatten()?;
    let value = engine.value(handle).ok()?;
    let name = value.id_name().to_owned();
    let extras = if export_extras {
        collect_extras(engine, handle)
    } else {
        None
    };
    let Some(tree) = engine.node_tree(handle).ok().flatten() else {
        return Some(PlannedMaterial {
            id,
            name,
            base_color: None,
            base_color_factor: [0.8, 0.8, 0.8, 1.0],
            alpha_mode: None,
            alpha_cutoff: None,
            rough: None,
            metal: None,
            roughness_factor: 0.5,
            metallic_factor: 0.0,
            normal: None,
            occlusion: None,
            emissive: None,
            emissive_factor: None,
            emissive_strength: None,
            clearcoat_factor: None,
            clearcoat_roughness_factor: None,
            clearcoat_texture: None,
            clearcoat_roughness_texture: None,
            clearcoat_normal_texture: None,
            transmission_factor: None,
            transmission_texture: None,
            sheen_color_factor: None,
            sheen_roughness_factor: None,
            sheen_color_texture: None,
            sheen_roughness_texture: None,
            extras,
        });
    };
    let nodes = engine.nodes(tree).ok()?;
    let principled = nodes
        .iter()
        .copied()
        .find(|node| node_kind(engine, *node) == "ShaderNodeBsdfPrincipled");
    let emission_node = nodes
        .iter()
        .copied()
        .find(|node| node_kind(engine, *node) == "ShaderNodeEmission");
    let surface = principled.or(emission_node);
    let Some(surface) = surface else {
        return Some(PlannedMaterial {
            id,
            name,
            base_color: None,
            base_color_factor: [0.8, 0.8, 0.8, 1.0],
            alpha_mode: None,
            alpha_cutoff: None,
            rough: None,
            metal: None,
            roughness_factor: 0.5,
            metallic_factor: 0.0,
            normal: None,
            occlusion: None,
            emissive: None,
            emissive_factor: None,
            emissive_strength: None,
            clearcoat_factor: None,
            clearcoat_roughness_factor: None,
            clearcoat_texture: None,
            clearcoat_roughness_texture: None,
            clearcoat_normal_texture: None,
            transmission_factor: None,
            transmission_texture: None,
            sheen_color_factor: None,
            sheen_roughness_factor: None,
            sheen_color_texture: None,
            sheen_roughness_texture: None,
            extras,
        });
    };
    let is_principled = principled == Some(surface);
    let _ = &value;
    let base_socket = if is_principled {
        input_socket(engine, surface, &["Base Color", "BaseColor"])
    } else {
        None
    };
    let base_default = base_socket
        .and_then(|socket| socket_floats::<4>(engine, socket))
        .unwrap_or([0.8, 0.8, 0.8, 1.0]);
    let (base_image, mix_occlusion) = if let Some(socket) = base_socket {
        base_color_from_socket(
            engine,
            tree,
            socket,
            uv_names,
            active_uv,
            warnings,
            &name,
        )
    } else {
        (None, None)
    };
    let alpha_socket = if is_principled {
        input_socket(engine, surface, &["Alpha"])
    } else {
        None
    };
    let alpha_value = alpha_socket
        .and_then(|socket| socket_default_f32(engine, socket))
        .unwrap_or(1.0)
        .clamp(0., 1.);
    let alpha_linked = alpha_socket.is_some_and(|socket| linked_socket(engine, tree, socket).is_some());
    let base_color_factor = if !is_principled {
        [0., 0., 0., 1.]
    } else if base_image.is_some() {
        [1., 1., 1., alpha_value]
    } else {
        [
            base_default[0].clamp(0., 1.),
            base_default[1].clamp(0., 1.),
            base_default[2].clamp(0., 1.),
            alpha_value,
        ]
    };
    let rough_socket = is_principled
        .then(|| input_socket(engine, surface, &["Roughness"]))
        .flatten();
    let metal_socket = is_principled
        .then(|| input_socket(engine, surface, &["Metallic"]))
        .flatten();
    let rough = rough_socket.and_then(|socket| {
        channel_from_socket(engine, tree, socket, uv_names, active_uv, warnings, &name, 0)
    });
    let metal = metal_socket.and_then(|socket| {
        channel_from_socket(engine, tree, socket, uv_names, active_uv, warnings, &name, 0)
    });
    let roughness_factor = if rough.is_some() {
        1.0
    } else {
        rough_socket
            .and_then(|socket| socket_default_f32(engine, socket))
            .unwrap_or(0.5)
    };
    let metallic_factor = if metal.is_some() {
        1.0
    } else {
        metal_socket
            .and_then(|socket| socket_default_f32(engine, socket))
            .unwrap_or(0.0)
    };
    let mut occlusion = occlusion_from_groups(
        engine,
        tree,
        uv_names,
        active_uv,
        warnings,
        &name,
    )
    .or(mix_occlusion);
    // An ORM image packed as R=AO, G=roughness, B=metallic already carries
    // occlusion in its red channel; expose that channel when no other
    // occlusion link names one.
    if occlusion.is_none()
        && let (Some(rough), Some(metal)) = (&rough, &metal)
        && rough.handle.old() == metal.handle.old()
        && rough.channel == 1
        && metal.channel == 2
    {
        occlusion = Some(ChannelRef {
            handle: rough.handle,
            channel: 0,
            binding: rough.binding.clone(),
        });
    }
    if occlusion.is_none()
        && let Some(socket) = base_socket
    {
        let (_, mix_occ) =
            base_color_from_socket(engine, tree, socket, uv_names, active_uv, warnings, &name);
        occlusion = mix_occ;
    }
    if is_principled
        && occlusion.is_none()
        && let Ok(group_nodes) = engine.nodes(tree)
    {
        for node in group_nodes {
            if node_kind(engine, node) != "ShaderNodeGroup" {
                continue;
            }
            if group_tree_name(engine, node).is_some_and(|group_name| {
                group_name == "glTF Settings"
                    || group_name.starts_with("glTF Material Output")
            }) && let Some(socket) = input_socket(engine, node, &["Occlusion"])
                && linked_socket(engine, tree, socket).is_some()
            {
                occlusion = channel_from_socket(
                    engine,
                    tree,
                    socket,
                    uv_names,
                    active_uv,
                    warnings,
                    &name,
                    0,
                );
                if occlusion.is_some() {
                    break;
                }
            }
        }
    }
    let normal = if is_principled {
        input_socket(engine, surface, &["Normal"]).and_then(|socket| {
            let (source, _, _) = linked_socket(engine, tree, socket)?;
            let kind = node_kind(engine, source);
            if kind == "ShaderNodeNormalMap" {
                let tangent = engine
                    .value(source)
                    .ok()
                    .and_then(|value| value.follow("storage"))
                    .is_none_or(|storage| storage.int("space") == 0);
                if !tangent {
                    return None;
                }
                let strength = scalar_input(engine, tree, source, &["Strength"]).unwrap_or(1.0);
                let color = input_socket(engine, source, &["Color"])?;
                let mut image = image_from_socket(
                    engine,
                    tree,
                    color,
                    uv_names,
                    active_uv,
                    warnings,
                    &name,
                    0,
                )?;
                if let Some(uv_name) = node_string_property(engine, source, "uv_map")
                    && let Some(index) = uv_names.iter().position(|candidate| candidate == &uv_name)
                {
                    image.binding.tex_coord = index as u32;
                }
                Some((image, strength))
            } else {
                image_from_socket(
                    engine,
                    tree,
                    socket,
                    uv_names,
                    active_uv,
                    warnings,
                    &name,
                    0,
                )
                .map(|image| (image, 1.0))
            }
        })
    } else {
        None
    };
    let (emission_color_socket, emission_strength_socket, default_strength) = if is_principled {
        (
            input_socket(engine, surface, &["Emission Color", "Emission"]),
            input_socket(engine, surface, &["Emission Strength"]),
            0.0,
        )
    } else {
        (
            input_socket(engine, surface, &["Color"]),
            input_socket(engine, surface, &["Strength"]),
            1.0,
        )
    };
    let emission_raw_strength = emission_strength_socket
        .and_then(|socket| scalar_input(engine, tree, surface, &[engine.value(socket).ok()?.string("name").to_owned()].iter().map(String::as_str).collect::<Vec<_>>()))
        .or_else(|| {
            emission_strength_socket
                .and_then(|socket| {
                    let name = engine.value(socket).ok()?.string("name").to_owned();
                    if linked_socket(engine, tree, socket).is_none() {
                        socket_default_f32(engine, socket)
                    } else if name == "Emission Strength" || name == "Strength" {
                        scalar_input(engine, tree, surface, &[name.as_str()])
                    } else {
                        None
                    }
                })
        })
        .unwrap_or(default_strength);
    let emission_raw_strength = if emission_raw_strength.is_finite() {
        emission_raw_strength.max(0.0)
    } else {
        0.0
    };
    let emissive_image = if emission_raw_strength > 0.0 {
        emission_color_socket.and_then(|socket| {
            image_from_socket(
                engine,
                tree,
                socket,
                uv_names,
                active_uv,
                warnings,
                &name,
                0,
            )
        })
    } else {
        None
    };
    let emission_color_default = emission_color_socket
        .and_then(|socket| {
            socket_floats::<3>(engine, socket).or_else(|| {
                socket_floats::<4>(engine, socket).map(|c| [c[0], c[1], c[2]])
            })
        })
        .unwrap_or([0.; 3]);
    let mut emission_color = emission_color_default.map(|v| v.max(0.0));
    if emissive_image.is_some()
        && emission_color.iter().all(|&value| value <= 0.0)
    {
        emission_color = [1.; 3];
    }
    let mut emission_radiance = emission_color.map(|value| value * emission_raw_strength);
    let peak = emission_radiance
        .iter()
        .copied()
        .fold(0.0_f32, f32::max);
    let mut emissive_strength = None;
    if peak > 1.0 {
        emissive_strength = Some(peak);
        emission_radiance = emission_radiance.map(|value| value / peak);
    }
    let emissive_factor = (emissive_image.is_some()
        || emission_radiance.iter().any(|&value| value > 0.0))
        .then_some(emission_radiance);
    let emissive_image = if emission_raw_strength > 0.0 {
        emissive_image
    } else {
        None
    };
    let clearcoat_factor = if is_principled {
        scalar_input(engine, tree, surface, &["Coat Weight", "Clearcoat"])
            .filter(|v| v.is_finite() && *v > 0.0)
    } else {
        None
    };
    let clearcoat_roughness_factor = if is_principled {
        scalar_input(
            engine,
            tree,
            surface,
            &["Coat Roughness", "Clearcoat Roughness"],
        )
        .filter(|v| v.is_finite())
    } else {
        None
    };
    let clearcoat_texture = if is_principled {
        input_socket(engine, surface, &["Coat Weight", "Clearcoat"]).and_then(|socket| {
            image_from_socket(
                engine,
                tree,
                socket,
                uv_names,
                active_uv,
                warnings,
                &name,
                0,
            )
        })
    } else {
        None
    };
    let clearcoat_roughness_texture = if is_principled {
        input_socket(engine, surface, &["Coat Roughness", "Clearcoat Roughness"]).and_then(
            |socket| {
                image_from_socket(
                    engine,
                    tree,
                    socket,
                    uv_names,
                    active_uv,
                    warnings,
                    &name,
                    0,
                )
            },
        )
    } else {
        None
    };
    let clearcoat_normal_texture = if is_principled {
        input_socket(engine, surface, &["Coat Normal", "Clearcoat Normal"]).and_then(|socket| {
            let (source, _, _) = linked_socket(engine, tree, socket)?;
            let kind = node_kind(engine, source);
            if kind == "ShaderNodeNormalMap" {
                let strength = scalar_input(engine, tree, source, &["Strength"]).unwrap_or(1.0);
                let color = input_socket(engine, source, &["Color"])?;
                let image = image_from_socket(
                    engine,
                    tree,
                    color,
                    uv_names,
                    active_uv,
                    warnings,
                    &name,
                    0,
                )?;
                Some((image, strength))
            } else {
                image_from_socket(
                    engine,
                    tree,
                    socket,
                    uv_names,
                    active_uv,
                    warnings,
                    &name,
                    0,
                )
                .map(|image| (image, 1.0))
            }
        })
    } else {
        None
    };
    let transmission_factor = if is_principled {
        scalar_input(engine, tree, surface, &["Transmission Weight", "Transmission"])
            .filter(|v| v.is_finite() && *v > 0.0)
    } else {
        None
    };
    let transmission_texture = if is_principled {
        input_socket(engine, surface, &["Transmission Weight", "Transmission"]).and_then(|socket| {
            image_from_socket(
                engine,
                tree,
                socket,
                uv_names,
                active_uv,
                warnings,
                &name,
                0,
            )
        })
    } else {
        None
    };
    let sheen_weight = if is_principled {
        scalar_input(engine, tree, surface, &["Sheen Weight", "Sheen"])
            .filter(|v| v.is_finite() && *v > 0.0)
    } else {
        None
    };
    let sheen_roughness_factor = if is_principled {
        scalar_input(engine, tree, surface, &["Sheen Roughness"]).filter(|v| v.is_finite())
    } else {
        None
    };
    let sheen_color_texture = if is_principled {
        input_socket(engine, surface, &["Sheen Tint"]).and_then(|socket| {
            image_from_socket(
                engine,
                tree,
                socket,
                uv_names,
                active_uv,
                warnings,
                &name,
                0,
            )
        })
    } else {
        None
    };
    let sheen_roughness_texture = if is_principled {
        input_socket(engine, surface, &["Sheen Roughness"]).and_then(|socket| {
            image_from_socket(
                engine,
                tree,
                socket,
                uv_names,
                active_uv,
                warnings,
                &name,
                0,
            )
        })
    } else {
        None
    };
    let sheen_color_factor = if let Some(weight) = sheen_weight {
        let tint = input_socket(engine, surface, &["Sheen Tint"])
            .and_then(|socket| {
                socket_floats::<3>(engine, socket)
                    .or_else(|| socket_floats::<4>(engine, socket).map(|c| [c[0], c[1], c[2]]))
            })
            .unwrap_or([1.0, 1.0, 1.0]);
        Some([
            (tint[0].max(0.0) * weight).clamp(0.0, 1.0),
            (tint[1].max(0.0) * weight).clamp(0.0, 1.0),
            (tint[2].max(0.0) * weight).clamp(0.0, 1.0),
        ])
    } else {
        None
    };
    let alpha_mode = if alpha_linked || alpha_value < 1.0 {
        Some("BLEND".into())
    } else {
        None
    };
    Some(PlannedMaterial {
        id,
        name,
        base_color: base_image.map(|image| {
            let binding = image.binding.clone();
            (image, binding)
        }),
        base_color_factor,
        alpha_mode,
        alpha_cutoff: None,
        rough,
        metal,
        roughness_factor,
        metallic_factor,
        normal,
        occlusion,
        emissive: emissive_image,
        emissive_factor,
        emissive_strength,
        clearcoat_factor,
        clearcoat_roughness_factor,
        clearcoat_texture,
        clearcoat_roughness_texture,
        clearcoat_normal_texture,
        transmission_factor,
        transmission_texture,
        sheen_color_factor,
        sheen_roughness_factor,
        sheen_color_texture,
        sheen_roughness_texture,
        extras,
    })
}

fn prepare_images(
    engine: &NativeEngine,
    files: &dyn super::files::FileHost,
    plans: &mut [PlannedMaterial],
    image_format: &str,
    doc_path: &str,
    warnings: &mut Vec<String>,
) -> Result<PreparedImages, CommandError> {
    let mut handles: HashMap<u64, Handle> = HashMap::new();
    let mut add = |handle: Handle| {
        handles.entry(handle.old()).or_insert(handle);
    };
    for plan in plans.iter() {
        if let Some((image, _)) = &plan.base_color {
            add(image.handle);
        }
        if let Some((image, _)) = &plan.normal {
            add(image.handle);
        }
        if let Some(image) = &plan.emissive {
            add(image.handle);
        }
        if let Some(channel) = &plan.rough {
            add(channel.handle);
        }
        if let Some(channel) = &plan.metal {
            add(channel.handle);
        }
        if let Some(channel) = &plan.occlusion {
            add(channel.handle);
        }
        if let Some(image) = &plan.clearcoat_texture {
            add(image.handle);
        }
        if let Some(image) = &plan.clearcoat_roughness_texture {
            add(image.handle);
        }
        if let Some((image, _)) = &plan.clearcoat_normal_texture {
            add(image.handle);
        }
        if let Some(image) = &plan.transmission_texture {
            add(image.handle);
        }
        if let Some(image) = &plan.sheen_color_texture {
            add(image.handle);
        }
        if let Some(image) = &plan.sheen_roughness_texture {
            add(image.handle);
        }
    }
    let mut raw: HashMap<u64, RawImage> = HashMap::new();
    for (&old, &handle) in &handles {
        raw.insert(
            old,
            read_raw_image(engine, files, handle, doc_path)?,
        );
    }
    let mut source_needed: HashSet<u64> = HashSet::new();
    let mut decode_needed: HashSet<u64> = HashSet::new();
    let mut packs: Vec<PackKey> = Vec::new();
    let mut pack_indices: HashMap<PackKey, usize> = HashMap::new();
    let mut roles: Vec<PreparedRoles> = Vec::with_capacity(plans.len());
    for plan in plans.iter() {
        let base = plan
            .base_color
            .as_ref()
            .map(|(image, binding)| {
                source_needed.insert(image.handle.old());
                (image.clone(), binding.clone())
            });
        let normal = plan.normal.as_ref().map(|(image, scale)| {
            source_needed.insert(image.handle.old());
            (
                OutRef::Source(image.handle.old()),
                image.binding.clone(),
                *scale,
            )
        });
        let emissive = plan.emissive.as_ref().map(|image| {
            source_needed.insert(image.handle.old());
            (OutRef::Source(image.handle.old()), image.binding.clone())
        });
        let clearcoat = plan.clearcoat_texture.as_ref().map(|image| {
            source_needed.insert(image.handle.old());
            (OutRef::Source(image.handle.old()), image.binding.clone())
        });
        let clearcoat_roughness = plan.clearcoat_roughness_texture.as_ref().map(|image| {
            source_needed.insert(image.handle.old());
            (OutRef::Source(image.handle.old()), image.binding.clone())
        });
        let clearcoat_normal = plan.clearcoat_normal_texture.as_ref().map(|(image, scale)| {
            source_needed.insert(image.handle.old());
            (OutRef::Source(image.handle.old()), image.binding.clone(), *scale)
        });
        let transmission = plan.transmission_texture.as_ref().map(|image| {
            source_needed.insert(image.handle.old());
            (OutRef::Source(image.handle.old()), image.binding.clone())
        });
        let sheen_color = plan.sheen_color_texture.as_ref().map(|image| {
            source_needed.insert(image.handle.old());
            (OutRef::Source(image.handle.old()), image.binding.clone())
        });
        let sheen_roughness = plan.sheen_roughness_texture.as_ref().map(|image| {
            source_needed.insert(image.handle.old());
            (OutRef::Source(image.handle.old()), image.binding.clone())
        });
        let mut metallic_roughness = None;
        let mut occlusion_ref = None;
        let mut occlusion_binding = plan.occlusion.as_ref().map(|c| c.binding.clone());
        let is_passthrough_mr = match (&plan.rough, &plan.metal) {
            (Some(rough), Some(metal)) => {
                rough.handle.old() == metal.handle.old()
                    && rough.channel == 1
                    && metal.channel == 2
            }
            _ => false,
        };
        if is_passthrough_mr {
            let handle = plan
                .rough
                .as_ref()
                .map(|c| c.handle)
                .or_else(|| plan.metal.as_ref().map(|c| c.handle))
                .unwrap();
            source_needed.insert(handle.old());
            let binding = plan
                .rough
                .as_ref()
                .map(|c| c.binding.clone())
                .or_else(|| plan.metal.as_ref().map(|c| c.binding.clone()))
                .unwrap_or_default();
            metallic_roughness = Some((OutRef::Source(handle.old()), binding));
            if let Some(occlusion) = &plan.occlusion {
                if occlusion.handle.old() == handle.old() && occlusion.channel == 0 {
                    occlusion_ref = Some(OutRef::Source(handle.old()));
                } else if occlusion.channel == 0 {
                    source_needed.insert(occlusion.handle.old());
                    occlusion_ref = Some(OutRef::Source(occlusion.handle.old()));
                } else {
                    let mut channels = [None; 4];
                    channels[0] = Some((occlusion.handle.old(), occlusion.channel as u8));
                    decode_needed.insert(occlusion.handle.old());
                    occlusion_ref = Some(OutRef::Pack(register_pack(
                        PackKey { channels },
                        &mut packs,
                        &mut pack_indices,
                    )));
                }
            }
        } else if plan.rough.is_some() || plan.metal.is_some() {
            let mut channels = [None; 4];
            if let Some(occlusion) = &plan.occlusion {
                channels[0] = Some((occlusion.handle.old(), occlusion.channel as u8));
                decode_needed.insert(occlusion.handle.old());
            }
            if let Some(rough) = &plan.rough {
                channels[1] = Some((rough.handle.old(), rough.channel as u8));
                decode_needed.insert(rough.handle.old());
            }
            if let Some(metal) = &plan.metal {
                channels[2] = Some((metal.handle.old(), metal.channel as u8));
                decode_needed.insert(metal.handle.old());
            }
            let key = PackKey { channels };
            let index = register_pack(key, &mut packs, &mut pack_indices);
            let binding = plan
                .rough
                .as_ref()
                .map(|c| c.binding.clone())
                .or_else(|| plan.metal.as_ref().map(|c| c.binding.clone()))
                .unwrap_or_default();
            metallic_roughness = Some((OutRef::Pack(index), binding));
            if plan.occlusion.is_some() {
                occlusion_ref = Some(OutRef::Pack(index));
            }
        } else if let Some(occlusion) = &plan.occlusion {
            if occlusion.channel == 0 {
                source_needed.insert(occlusion.handle.old());
                occlusion_ref = Some(OutRef::Source(occlusion.handle.old()));
            } else {
                let mut channels = [None; 4];
                channels[0] = Some((occlusion.handle.old(), occlusion.channel as u8));
                decode_needed.insert(occlusion.handle.old());
                let index = register_pack(PackKey { channels }, &mut packs, &mut pack_indices);
                occlusion_ref = Some(OutRef::Pack(index));
            }
        }
        if occlusion_ref.is_none() {
            occlusion_binding = None;
        }
        roles.push(PreparedRoles {
            base,
            metallic_roughness,
            normal,
            occlusion: occlusion_ref.zip(occlusion_binding),
            emissive,
            clearcoat,
            clearcoat_roughness,
            clearcoat_normal,
            transmission,
            sheen_color,
            sheen_roughness,
        });
    }
    for &handle in &source_needed {
        if passthrough(&raw[&handle], image_format).is_none() {
            decode_needed.insert(handle);
        }
    }
    let mut decoded: HashMap<u64, Arc<Rgba8>> = HashMap::new();
    let decode_jobs: Vec<_> = decode_needed
        .iter()
        .map(|&handle| match &raw[&handle] {
            RawImage::Pixels(pixels) => (handle, Some(pixels.clone()), None),
            RawImage::Encoded(bytes) | RawImage::Bytes(bytes) => {
                (handle, None, Some(bytes.clone()))
            }
        })
        .collect();
    let decoded_results: Vec<(u64, Result<Arc<Rgba8>, String>)> = decode_jobs
        .into_par_iter()
        .map(|(handle, pixels, bytes)| {
            let result = match pixels {
                Some(pixels) => Ok(pixels),
                None => decode_rgba8(&bytes.unwrap_or_default()).map(Arc::new),
            };
            (handle, result)
        })
        .collect();
    for (handle, result) in decoded_results {
        match result {
            Ok(pixels) => {
                decoded.insert(handle, pixels);
            }
            Err(error) => warnings.push(format!(
                "glTF export: an image could not be decoded: {error}"
            )),
        }
    }
    let mut source_outputs: HashMap<u64, Arc<[u8]>> = HashMap::new();
    let mut encode_jobs: Vec<(u64, Arc<Rgba8>, String)> = Vec::new();
    for &handle in &source_needed {
        if let Some(bytes) = passthrough(&raw[&handle], image_format) {
            source_outputs.insert(handle, bytes);
        } else if let Some(pixels) = decoded.get(&handle) {
            encode_jobs.push((handle, pixels.clone(), image_format.to_owned()));
        }
    }
    let encoded_results: Vec<_> = encode_jobs
        .into_par_iter()
        .map(|(handle, pixels, format)| (handle, encode_rgba8(&pixels, &format)))
        .collect();
    for (handle, result) in encoded_results {
        match result {
            Ok(bytes) => {
                source_outputs.insert(handle, bytes);
            }
            Err(error) => warnings.push(format!(
                "glTF export: an image could not be encoded: {error}"
            )),
        }
    }
    for (index, pack) in packs.iter().enumerate() {
        let _ = index;
        if !pack
            .channels
            .iter()
            .flatten()
            .all(|(handle, _)| decoded.contains_key(handle))
        {
            warnings.push("glTF export: a packed texture source could not be decoded".into());
        }
    }
    let pack_results: Vec<_> = packs
        .iter()
        .enumerate()
        .collect::<Vec<_>>()
        .into_par_iter()
        .map(|(index, key)| (index, pack_rgba8(key, &decoded)))
        .collect();
    let mut pack_outputs: Vec<Arc<[u8]>> = vec![Arc::from([]); packs.len()];
    let mut pack_valid = vec![true; packs.len()];
    for (index, result) in pack_results {
        match result {
            Ok(bytes) => pack_outputs[index] = bytes,
            Err(error) => {
                warnings.push(format!("glTF export: packed texture: {error}"));
                pack_valid[index] = false;
            }
        }
    }
    let _ = pack_valid;
    Ok((source_outputs, pack_outputs, roles))
}

fn to_material_notes(
    plans: &[PlannedMaterial],
    roles: &[PreparedRoles],
    source_outputs: &HashMap<u64, Arc<[u8]>>,
    pack_outputs: &[Arc<[u8]>],
) -> MaterialNotes {
    let resolve = |reference: OutRef| -> Option<Arc<[u8]>> {
        match reference {
            OutRef::Source(handle) => source_outputs.get(&handle).cloned(),
            OutRef::Pack(index) => pack_outputs.get(index).cloned().filter(|bytes| !bytes.is_empty()),
        }
    };
    let mut notes = MaterialNotes::new();
    for (plan, role) in plans.iter().zip(roles) {
        let base_color = role.base.as_ref().and_then(|(image, binding)| {
            let bytes = source_outputs.get(&image.handle.old())?.clone();
            Some(TextureNote {
                bytes: Some(bytes),
                tex_coord: binding.tex_coord,
                transform: binding.transform.clone(),
                scale: None,
                strength: None,
            })
        });
        let metallic_roughness = role
            .metallic_roughness
            .as_ref()
            .and_then(|(reference, binding)| {
                let bytes = resolve(*reference)?;
                Some(TextureNote {
                    bytes: Some(bytes),
                    tex_coord: binding.tex_coord,
                    transform: binding.transform.clone(),
                    scale: None,
                    strength: None,
                })
            });
        let normal = role.normal.as_ref().and_then(|(reference, binding, scale)| {
            let bytes = resolve(*reference)?;
            Some(TextureNote {
                bytes: Some(bytes),
                tex_coord: binding.tex_coord,
                transform: binding.transform.clone(),
                scale: Some(*scale),
                strength: None,
            })
        });
        let occlusion = role.occlusion.as_ref().and_then(|(reference, binding)| {
            let bytes = resolve(*reference)?;
            Some(TextureNote {
                bytes: Some(bytes),
                tex_coord: binding.tex_coord,
                transform: binding.transform.clone(),
                scale: None,
                strength: None,
            })
        });
        let emissive = role.emissive.as_ref().and_then(|(reference, binding)| {
            let bytes = resolve(*reference)?;
            Some(TextureNote {
                bytes: Some(bytes),
                tex_coord: binding.tex_coord,
                transform: binding.transform.clone(),
                scale: None,
                strength: None,
            })
        });
        let simple_tex = |slot: &Option<(OutRef, Binding)>| {
            slot.as_ref().and_then(|(reference, binding)| {
                let bytes = resolve(*reference)?;
                Some(TextureNote {
                    bytes: Some(bytes),
                    tex_coord: binding.tex_coord,
                    transform: binding.transform.clone(),
                    scale: None,
                    strength: None,
                })
            })
        };
        let clearcoat_texture = simple_tex(&role.clearcoat);
        let clearcoat_roughness_texture = simple_tex(&role.clearcoat_roughness);
        let clearcoat_normal_texture =
            role.clearcoat_normal
                .as_ref()
                .and_then(|(reference, binding, scale)| {
                    let bytes = resolve(*reference)?;
                    Some(TextureNote {
                        bytes: Some(bytes),
                        tex_coord: binding.tex_coord,
                        transform: binding.transform.clone(),
                        scale: Some(*scale),
                        strength: None,
                    })
                });
        let transmission_texture = simple_tex(&role.transmission);
        let sheen_color_texture = simple_tex(&role.sheen_color);
        let sheen_roughness_texture = simple_tex(&role.sheen_roughness);
        notes.insert(
            plan.id,
            MaterialNote {
                name: plan.name.clone(),
                base_color,
                metallic_roughness,
                normal,
                occlusion,
                emissive,
                base_color_factor: Some(plan.base_color_factor),
                metallic_factor: Some(plan.metallic_factor),
                roughness_factor: Some(plan.roughness_factor),
                emissive_factor: plan.emissive_factor,
                emissive_strength: plan.emissive_strength,
                clearcoat_factor: plan.clearcoat_factor,
                clearcoat_roughness_factor: plan.clearcoat_roughness_factor,
                clearcoat_texture,
                clearcoat_roughness_texture,
                clearcoat_normal_texture,
                transmission_factor: plan.transmission_factor,
                transmission_texture,
                sheen_color_factor: plan.sheen_color_factor,
                sheen_roughness_factor: plan.sheen_roughness_factor,
                sheen_color_texture,
                sheen_roughness_texture,
                alpha_mode: plan.alpha_mode.clone(),
                alpha_cutoff: plan.alpha_cutoff,
                double_sided: Some(true),
                extras: plan.extras.clone(),
            },
        );
    }
    notes
}

type PreparedImages = (HashMap<u64, Arc<[u8]>>, Vec<Arc<[u8]>>, Vec<PreparedRoles>);

#[allow(clippy::too_many_arguments)]
fn material_notes(
    engine: &NativeEngine,
    files: &dyn super::files::FileHost,
    uv_names: &[String],
    active_uv: usize,
    export_extras: bool,
    image_format: &str,
    doc_path: &str,
    warnings: &mut Vec<String>,
) -> Result<MaterialNotes, CommandError> {
    let mut plans = Vec::new();
    for handle in engine.items(Kind::Material) {
        if let Some(plan) = analyze_material(
            engine,
            handle,
            uv_names,
            active_uv,
            export_extras,
            warnings,
        ) {
            plans.push(plan);
        }
    }
    let (source_outputs, pack_outputs, roles) =
        prepare_images(engine, files, &mut plans, image_format, doc_path, warnings)?;
    Ok(to_material_notes(
        &plans,
        &roles,
        &source_outputs,
        &pack_outputs,
    ))
}

fn authored_corner_map(
    authored: &ba_blend::mesh::Mesh,
    mesh: &ba_scene_graph::Mesh,
) -> Option<Vec<(usize, usize, usize)>> {
    let offsets = &authored.face_offsets;
    if offsets.len() < 2 {
        return mesh.indices.is_empty().then(Vec::new);
    }
    if offsets.iter().any(|&value| value < 0) || offsets[0] != 0 {
        return None;
    }
    let expected: usize = offsets
        .windows(2)
        .map(|pair| (pair[1] - pair[0]) as usize)
        .map(|count| count.saturating_sub(2))
        .sum();
    if expected != mesh.indices.len() {
        return None;
    }
    let faces = offsets.len() - 1;
    let mut map = Vec::with_capacity(mesh.indices.len() * 3);
    let mut triangle = 0usize;
    for face in 0..faces {
        let start = offsets[face] as usize;
        let end = offsets[face + 1] as usize;
        let count = end.saturating_sub(start).saturating_sub(2);
        for _ in 0..count {
            let tri = *mesh.indices.get(triangle)?;
            triangle += 1;
            for vertex in tri {
                let corner = (start..end)
                    .find(|&corner| authored.corner_verts.get(corner).copied() == Some(vertex as i32))?;
                map.push((corner, face, vertex as usize));
            }
        }
    }
    (triangle == mesh.indices.len()).then_some(map)
}

fn expand_floats(
    data: &[f32],
    width: usize,
    domain: ba_blend::mesh::MeshDomain,
    map: &[(usize, usize, usize)],
) -> Option<Vec<f32>> {
    let mut out = Vec::with_capacity(map.len() * width);
    for &(corner, face, vertex) in map {
        let element = match domain {
            ba_blend::mesh::MeshDomain::Point => vertex,
            ba_blend::mesh::MeshDomain::Face => face,
            ba_blend::mesh::MeshDomain::Corner => corner,
            _ => return None,
        };
        let start = element.checked_mul(width)?;
        let slice = data.get(start..start + width)?;
        out.extend(slice.iter().map(|value| if value.is_finite() { *value } else { 0.0 }));
    }
    Some(out)
}

fn expand_pairs<T: Copy + Default>(
    data: &[T],
    domain: ba_blend::mesh::MeshDomain,
    map: &[(usize, usize, usize)],
) -> Option<Vec<T>> {
    let mut out = Vec::with_capacity(map.len());
    for &(corner, face, vertex) in map {
        let element = match domain {
            ba_blend::mesh::MeshDomain::Point => vertex,
            ba_blend::mesh::MeshDomain::Face => face,
            ba_blend::mesh::MeshDomain::Corner => corner,
            _ => return None,
        };
        out.push(*data.get(element)?);
    }
    Some(out)
}

fn custom_attribute_name(name: &str) -> String {
    let upper = name.to_ascii_uppercase();
    if upper.starts_with('_') || upper.starts_with("KHR_") {
        upper
    } else {
        format!("_{upper}")
    }
}

fn build_entity_notes(
    engine: &NativeEngine,
    scene: &ba_scene_graph::Scene,
    name_of: &impl Fn(ba_scene_graph::H) -> String,
    params: &GltfParams,
    warnings: &mut Vec<String>,
) -> Result<(EntityNotes, Vec<String>, usize), CommandError> {
    let mut notes = EntityNotes::new();
    let mut uv_names: Vec<String> = Vec::new();
    let mut active_uv_name: Option<String> = None;
    for entity in scene.entities.values() {
        let name = name_of(entity.name);
        if name.is_empty() {
            continue;
        }
        let object = engine.find(Kind::Object, &name).ok();
        let mut note = EntityNote::default();
        let data_handle = object.and_then(|object| engine.ptr(object, "data").ok().flatten());
        if params.extras {
            if let Some(object) = object {
                note.node_extras = collect_extras(engine, object);
            }
            if let Some(data) = data_handle {
                let ty = engine.value(data).map(|value| value.ty().to_owned()).unwrap_or_default();
                match ty.as_str() {
                    "Camera" => note.camera_extras = collect_extras(engine, data),
                    "Lamp" | "Light" => note.light_extras = collect_extras(engine, data),
                    _ => {}
                }
            }
        }
        if entity.geometry != [0; 16]
            && let Some(object) = object
            && let Ok(authored) = engine.mesh_read(object)
            && let Some(bsg_mesh) = scene.meshes.get(&entity.geometry)
        {
            let map = authored_corner_map(&authored, bsg_mesh);
            for layer in &authored.uv_maps {
                if !uv_names.contains(&layer.name) {
                    uv_names.push(layer.name.clone());
                }
            }
            if active_uv_name.is_none()
                && let Some(data) = data_handle
                && let Ok(value) = engine.value(data)
            {
                let active = value.string("active_uv_map_attribute").to_owned();
                if !active.is_empty() {
                    active_uv_name = Some(active);
                }
            }
            let mut mesh_note = MeshNote::default();
            if let Some(map) = &map {
                if !authored.uv_maps.is_empty() {
                    for layer in &authored.uv_maps {
                        if layer.domain != ba_blend::mesh::MeshDomain::Corner
                            || layer.values.len() != authored.corner_verts.len()
                        {
                            continue;
                        }
                        if let Some(values) = expand_pairs(&layer.values, layer.domain, map) {
                            mesh_note.uv_layers.push(values);
                        }
                    }
                } else if !authored.uvs.is_empty()
                    && authored.uvs.len() == authored.corner_verts.len()
                    && let Some(values) = expand_pairs(authored.uvs.as_ref(), ba_blend::mesh::MeshDomain::Corner, map)
                {
                    mesh_note.uv_layers.push(values);
                }
                let choose: Vec<usize> = match params.vertex_color.as_str() {
                    "NONE" => Vec::new(),
                    "ACTIVE" if !params.all_vertex_colors => {
                        let mut chosen = None;
                        if let Some(data) = data_handle
                            && let Ok(value) = engine.value(data)
                        {
                            let active = value.string("active_color_attribute").to_owned();
                            let default = value.string("default_color_attribute").to_owned();
                            for candidate in [active, default] {
                                if !candidate.is_empty()
                                    && let Some(index) = authored
                                        .colors
                                        .iter()
                                        .position(|layer| layer.name == candidate)
                                {
                                    chosen = Some(index);
                                    break;
                                }
                            }
                        }
                        chosen
                            .or_else(|| (!authored.colors.is_empty()).then_some(0))
                            .into_iter()
                            .collect()
                    }
                    _ => {
                        // Place active/default color attribute first as COLOR_0,
                        // followed by all remaining color attributes as COLOR_1, COLOR_2, ...
                        let mut order = Vec::with_capacity(authored.colors.len());
                        if let Some(data) = data_handle
                            && let Ok(value) = engine.value(data)
                        {
                            let active = value.string("active_color_attribute").to_owned();
                            let default = value.string("default_color_attribute").to_owned();
                            for candidate in [active, default] {
                                if !candidate.is_empty()
                                    && let Some(index) = authored
                                        .colors
                                        .iter()
                                        .position(|layer| layer.name == candidate)
                                    && !order.contains(&index)
                                {
                                    order.push(index);
                                    break;
                                }
                            }
                        }
                        for index in 0..authored.colors.len() {
                            if !order.contains(&index) {
                                order.push(index);
                            }
                        }
                        order
                    }
                };
                for index in choose {
                    if let Some(layer) = authored.colors.get(index)
                        && matches!(
                            layer.domain,
                            ba_blend::mesh::MeshDomain::Point
                                | ba_blend::mesh::MeshDomain::Corner
                                | ba_blend::mesh::MeshDomain::Face
                        )
                        && let Some(values) = expand_pairs(&layer.values, layer.domain, map)
                    {
                        mesh_note.colors.push(values);
                    }
                }
                if params.attributes {
                    let uv_set: HashSet<&str> = authored.uv_maps.iter().map(|layer| layer.name.as_str()).collect();
                    let color_set: HashSet<&str> = authored.colors.iter().map(|layer| layer.name.as_str()).collect();
                    let skip = |name: &str| {
                        name.starts_with('.')
                            || matches!(
                                name,
                                "position" | "sharp_face" | "sharp_edge" | "material_index"
                            )
                            || uv_set.contains(name)
                            || color_set.contains(name)
                    };
                    if let Ok((generic, _)) = engine.document().generic_attributes(&authored) {
                        for attr in generic {
                            if skip(&attr.name) || attr.domain == ba_blend::mesh::MeshDomain::Edge {
                                continue;
                            }
                            let (values, width) = match &attr.values {
                                ba_blend::mesh::AttributeValues::Bool(values) => (
                                    values.iter().map(|v| if *v { 1.0 } else { 0.0 }).collect::<Vec<f32>>(),
                                    1,
                                ),
                                ba_blend::mesh::AttributeValues::Int(values) => (
                                    values.iter().map(|v| *v as f32).collect::<Vec<f32>>(),
                                    1,
                                ),
                                ba_blend::mesh::AttributeValues::Float(values) => (values.clone(), 1),
                                ba_blend::mesh::AttributeValues::Vector(values) => (
                                    values.iter().flat_map(|v| *v).collect::<Vec<f32>>(),
                                    3,
                                ),
                            };
                            let values = if attr.single && values.len() == width {
                                let count = match attr.domain {
                                    ba_blend::mesh::MeshDomain::Point => authored.positions.len(),
                                    ba_blend::mesh::MeshDomain::Face => authored.face_count(),
                                    ba_blend::mesh::MeshDomain::Corner => authored.corner_verts.len(),
                                    _ => 0,
                                };
                                values.iter().copied().cycle().take(count * width).collect()
                            } else {
                                values
                            };
                            if let Some(expanded) = expand_floats(&values, width, attr.domain, map) {
                                mesh_note.custom.push(CustomAttributeNote {
                                    name: custom_attribute_name(&attr.name),
                                    width,
                                    values: expanded,
                                });
                            }
                        }
                    }
                    for layer in &authored.float2_attributes {
                        if skip(&layer.name)
                            || matches!(layer.domain, ba_blend::mesh::MeshDomain::Edge | ba_blend::mesh::MeshDomain::Other)
                        {
                            continue;
                        }
                        let flat: Vec<f32> = layer.values.iter().flat_map(|uv| *uv).collect();
                        if let Some(expanded) = expand_floats(&flat, 2, layer.domain, map) {
                            mesh_note.custom.push(CustomAttributeNote {
                                name: custom_attribute_name(&layer.name),
                                width: 2,
                                values: expanded,
                            });
                        }
                    }
                }
                if params.extras
                    && let Some(data) = data_handle
                {
                    mesh_note.extras = collect_extras(engine, data);
                }
            }
            note.mesh = Some(mesh_note);
        }
        if note.node_extras.is_some()
            || note.mesh.is_some()
            || note.camera_extras.is_some()
            || note.light_extras.is_some()
        {
            notes.insert(entity.id, note);
        }
    }
    let _ = warnings;
    let active_uv = active_uv_name
        .as_deref()
        .and_then(|name| uv_names.iter().position(|candidate| candidate == name))
        .unwrap_or(0);
    Ok((notes, uv_names, active_uv))
}

#[derive(Clone, Debug)]
struct GltfParams {
    y_up: bool,
    cameras: bool,
    lights: bool,
    extras: bool,
    attributes: bool,
    vertex_color: String,
    all_vertex_colors: bool,
    image_format: String,
    tangents: bool,
    texcoords: bool,
    normals: bool,
    materials: bool,
    copyright: Option<String>,
}

fn parse_gltf_params(params: &Value) -> Result<GltfParams, CommandError> {
    let vertex_color = text(params, "export_vertex_color")?
        .unwrap_or("MATERIAL")
        .to_ascii_uppercase();
    if !matches!(
        vertex_color.as_str(),
        "NONE" | "ACTIVE" | "ALL" | "MATERIAL" | "NAME"
    ) {
        return Err(invalid(
            format!("Invalid export_vertex_color '{vertex_color}'"),
            "Use NONE, ACTIVE, ALL or MATERIAL.",
        ));
    }
    let image_format = text(params, "export_image_format")?
        .unwrap_or("AUTO")
        .to_ascii_uppercase();
    match image_format.as_str() {
        "AUTO" | "JPEG" => {}
        "KTX2" => {
            return Err(unsupported(
                "export_image_format 'KTX2' is not supported by the native glTF writer",
                "Use AUTO or JPEG.",
            ));
        }
        other => {
            return Err(invalid(
                format!("Unsupported export_image_format '{other}'"),
                "Use AUTO or JPEG.",
            ));
        }
    }
    let materials = match params.get("export_materials") {
        None | Some(Value::Null) => true,
        Some(Value::Bool(value)) => *value,
        Some(Value::String(value)) => match value.to_ascii_uppercase().as_str() {
            "NONE" => false,
            "EXPORT" | "PLACEHOLDER" | "" => true,
            other => {
                return Err(invalid(
                    format!("Invalid export_materials '{other}'"),
                    "Use EXPORT, PLACEHOLDER or NONE.",
                ));
            }
        },
        Some(_) => {
            return Err(invalid(
                "export_materials must be a string or boolean",
                "Use EXPORT, PLACEHOLDER or NONE.",
            ));
        }
    };
    let copyright = text(params, "export_copyright")?
        .map(str::to_owned)
        .filter(|value| !value.is_empty());
    Ok(GltfParams {
        y_up: flag(params, "export_yup", true)?,
        cameras: flag(params, "export_cameras", true)?,
        lights: flag(params, "export_lights", true)?,
        extras: flag(params, "export_extras", false)?,
        attributes: flag(params, "export_attributes", false)?,
        vertex_color,
        all_vertex_colors: flag(params, "export_all_vertex_colors", true)?,
        image_format,
        tangents: flag(params, "export_tangents", false)?,
        texcoords: flag(params, "export_texcoords", true)?,
        normals: flag(params, "export_normals", true)?,
        materials,
        copyright,
    })
}

fn apply_linked_staging(scene: &mut ba_scene_graph::Scene) {
    use std::collections::HashMap;
    let mut link_bindings: HashMap<String, Vec<(usize, ba_scene_graph::Id)>> = HashMap::new();
    let mut uv_bindings: HashMap<String, ([u8; 32], Vec<[f32; 2]>)> = HashMap::new();
    let mut neutral_hash: Option<ba_scene_graph::H> = None;

    for blob in scene.assets.0.values() {
        if blob.starts_with(b"BALINK01") && blob.len() >= 40 {
            if let Ok(nh) = blob[8..40].try_into() {
                neutral_hash = Some(nh);
            }
            let mut pos = 40usize;
            while pos + 4 <= blob.len() {
                let nlen = u32::from_le_bytes(blob[pos..pos + 4].try_into().unwrap()) as usize;
                pos += 4;
                if pos + nlen + 20 > blob.len() {
                    break;
                }
                if let Ok(nm) = std::str::from_utf8(&blob[pos..pos + nlen]) {
                    let sidx = u32::from_le_bytes(
                        blob[pos + nlen..pos + nlen + 4].try_into().unwrap(),
                    ) as usize;
                    let mid: ba_scene_graph::Id =
                        blob[pos + nlen + 4..pos + nlen + 20].try_into().unwrap();
                    link_bindings
                        .entry(nm.to_owned())
                        .or_default()
                        .push((sidx, mid));
                }
                pos += nlen + 20;
            }
        } else if blob.starts_with(b"BALUV001") && blob.len() >= 44 {
            let topo: [u8; 32] = blob[8..40].try_into().unwrap();
            let nlen = u32::from_le_bytes(blob[40..44].try_into().unwrap()) as usize;
            if 44 + nlen <= blob.len()
                && let Ok(nm) = std::str::from_utf8(&blob[44..44 + nlen])
            {
                let raw = &blob[44 + nlen..];
                if raw.len().is_multiple_of(8) {
                    let mut uvs = Vec::with_capacity(raw.len() / 8);
                    for chunk in raw.as_chunks::<8>().0 {
                        let u = f32::from_le_bytes(chunk[0..4].try_into().unwrap());
                        let v = f32::from_le_bytes(chunk[4..8].try_into().unwrap());
                        uvs.push([u, v]);
                    }
                    uv_bindings.insert(nm.to_owned(), (topo, uvs));
                }
            }
        }
    }

    if link_bindings.is_empty() && uv_bindings.is_empty() {
        return;
    }

    let entity_ids: Vec<ba_scene_graph::Id> = scene.entities.keys().copied().collect();
    for eid in entity_ids {
        let (ename, geom_id, cur_override) = {
            let ent = &scene.entities[&eid];
            if ent.geometry == [0; 16] || ent.name == ba_scene_graph::NULL {
                continue;
            }
            let Some(nb) = scene.resources.bytes(ent.name) else {
                continue;
            };
            let Some(nm) = scene::resource_name(Some(nb)) else {
                continue;
            };
            (nm, ent.geometry, ent.override_slots)
        };

        if let Some((topo, uvs)) = uv_bindings.get(&ename)
            && let Some(mesh) = scene.meshes.get(&geom_id)
            && mesh.uv.is_empty()
            && uvs.len() == mesh.indices.len() * 3
        {
            let idx_bytes: Vec<u8> = mesh
                .indices
                .iter()
                .flatten()
                .copied()
                .flat_map(u32::to_le_bytes)
                .collect();
            let actual = ba_scene_graph::wire::slab_hash(
                13,
                9,
                12,
                mesh.indices.len() as u64,
                &idx_bytes,
            );
            if &actual == topo {
                let mut cloned = mesh.clone();
                cloned.uv = uvs.clone();
                let mut new_gid = eid;
                new_gid[0] ^= 0xA5;
                new_gid[15] ^= 0x5A;
                scene.meshes.insert(new_gid, cloned);
                if let Some(ent) = scene.entities.get_mut(&eid) {
                    ent.geometry = new_gid;
                }
            }
        }

        let geom_id = scene.entities[&eid].geometry;
        if let Some(binds) = link_bindings.get(&ename)
            && let Some(mesh) = scene.meshes.get(&geom_id)
        {
            let max_slot = binds.iter().map(|(i, _)| *i).max().unwrap_or(0);
            let mut slots: Vec<ba_scene_graph::Id> = if cur_override != ba_scene_graph::NULL
                && let Some(bytes) = scene.resources.bytes(cur_override)
            {
                bytes.as_chunks::<16>().0.to_vec()
            } else {
                mesh.slots.clone()
            };
            if slots.len() <= max_slot {
                slots.resize(max_slot + 1, [0; 16]);
                let mut cloned = mesh.clone();
                cloned.slots.resize(max_slot + 1, [0; 16]);
                let mut new_gid = geom_id;
                new_gid[1] ^= 0x3C;
                scene.meshes.insert(new_gid, cloned);
                if let Some(ent) = scene.entities.get_mut(&eid) {
                    ent.geometry = new_gid;
                }
            }
            for &(sidx, mid) in binds {
                let cur = slots[sidx];
                let is_neutral = cur == [0; 16]
                    || scene.materials.get(&cur).is_some_and(|g| {
                        if let Some(nh) = neutral_hash
                            && let Ok(gh) = scene.resources.material(g)
                        {
                            gh == nh
                        } else {
                            g.links.is_empty() && g.nodes.len() <= 2
                        }
                    });
                if is_neutral {
                    slots[sidx] = mid;
                }
            }
            let flat: Vec<u8> = slots.into_iter().flatten().collect();
            if let Ok(ov_h) = scene.resources.raw(1, flat)
                && let Some(ent) = scene.entities.get_mut(&eid)
            {
                ent.override_slots = ov_h;
            }
        }
    }
}

/// Write the evaluated frame as a GLB beside `destination`; returns the staged
/// file, `ba_core::glb`'s measurements and the names of the entities written.
fn stage_glb(
    engine: &NativeEngine,
    files: &dyn super::files::FileHost,
    wanted: Option<&HashSet<String>>,
    destination: &Path,
    warnings: &mut Vec<String>,
    params: &GltfParams,
) -> Result<(tempfile::TempPath, Value, Vec<String>), CommandError> {
    let error = |e: anyhow::Error| failed(format!("glTF export failed: {e:#}"));
    let snapshot = engine.snapshot();
    let name_of = |name| {
        (name != ba_scene_graph::NULL)
            .then(|| scene::resource_name(snapshot.bytes(name)))
            .flatten()
            .unwrap_or_default()
    };
    let mut scene = ba_core::scene::rebuild(&snapshot).map_err(error)?;
    apply_linked_staging(&mut scene);
    if let Some(wanted) = wanted {
        scene
            .entities
            .retain(|_, entity| wanted.contains(&name_of(entity.name)));
        let kept = &scene.entities;
        scene
            .cameras
            .retain(|_, camera| kept.contains_key(&camera.entity));
        scene
            .lights
            .retain(|_, light| kept.contains_key(&light.entity));
    }
    // The evaluated frame carries a mesh's material slot table; a script that
    // appends a material to the mesh data leaves the object's slot table alone,
    // so keep the written mesh's slots in step with the authored datablocks.
    let entity_ids: Vec<ba_scene_graph::Id> = scene.entities.keys().copied().collect();
    for eid in entity_ids {
        let (geom, ename) = {
            let entity = &scene.entities[&eid];
            (entity.geometry, name_of(entity.name))
        };
        if geom == [0; 16] || ename.is_empty() {
            continue;
        }
        let Ok(object) = engine.find(Kind::Object, &ename) else {
            continue;
        };
        let Ok(slots) = engine.material_slots(object) else {
            continue;
        };
        if slots.is_empty() {
            continue;
        }
        let Some(mesh) = scene.meshes.get_mut(&geom) else {
            continue;
        };
        let existing = mesh.slots.clone();
        let mut resolved = Vec::with_capacity(slots.len());
        for (index, slot) in slots.into_iter().enumerate() {
            let fallback = existing.get(index).copied().unwrap_or([0; 16]);
            let id = slot
                .and_then(|material| engine.material_frame_id(material).ok().flatten())
                .filter(|id| scene.materials.contains_key(id))
                .unwrap_or(fallback);
            resolved.push(id);
        }
        mesh.slots = resolved;
    }
    // What the writer makes a node of: a triangle mesh, a camera or a light.
    let mut written = Vec::new();
    for entity in scene.entities.values() {
        let drawn = entity.geometry != [0; 16]
            && scene
                .meshes
                .get(&entity.geometry)
                .is_some_and(|mesh| !mesh.indices.is_empty());
        let camera = params.cameras && scene.cameras.values().any(|c| c.entity == entity.id);
        let light = params.lights && scene.lights.values().any(|l| l.entity == entity.id);
        let name = name_of(entity.name);
        if (entity.visibility != 0 || entity.flags & 1 != 0)
            && (drawn || camera || light)
            && !name.is_empty()
        {
            written.push(name);
        }
    }
    if params.lights {
        for light in scene.lights.values() {
            if light.kind == 4
                && let Some(ent) = scene.entities.get(&light.entity)
                && (ent.visibility != 0 || ent.flags & 1 != 0)
            {
                let lname = name_of(ent.name);
                warnings.push(format!(
                    "light '{lname}': AREA lights have no KHR_lights_punctual equivalent; exported transform node only"
                ));
            }
        }
    }
    let (entities, uv_names, active_uv) =
        build_entity_notes(engine, &scene, &name_of, params, warnings)?;
    let notes = if params.materials {
        material_notes(
            engine,
            files,
            &uv_names,
            active_uv,
            params.extras,
            &params.image_format,
            engine.file_path().as_str(),
            warnings,
        )?
    } else {
        MaterialNotes::new()
    };
    let scene_extras = params
        .extras
        .then(|| engine.active_scene().ok().and_then(|scene| collect_extras(engine, scene)))
        .flatten();
    let options = ExportOptions {
        y_up: params.y_up,
        cameras: params.cameras,
        lights: params.lights,
        extras: params.extras,
        texcoords: params.texcoords,
        normals: params.normals,
        tangents: params.tangents,
        materials: params.materials,
        copyright: params.copyright.clone(),
        scene_extras,
    };
    let staged = stage_beside(destination)?;
    let report = ba_core::glb::export_with(&scene, &staged, true, notes, entities, options)
        .map_err(error)?;
    Ok((staged, report, written))
}

fn violations(receipt: &Value, budget: &Map<String, Value>) -> Vec<Value> {
    budget
        .iter()
        .filter_map(|(limit, max)| {
            let (max, actual) = (max.as_u64()?, receipt[limit].as_u64()?);
            (actual > max).then(|| json!({"limit": limit, "max": max, "actual": actual}))
        })
        .collect()
}

/// Follow an existing chain of links, never create what a dangling one names.
fn dangling(ctx: &NativeContext<'_>, path: &Path) -> Result<(), CommandError> {
    let given = ctx.files.locate(path)?;
    if given.is_symlink() && !given.exists() {
        return Err(failed(format!(
            "'{}' is a symbolic link to nothing; export to its target or remove it",
            given.display()
        )));
    }
    Ok(())
}

/// Where a sidecar of `path` goes. It must be a file of its own.
fn sidecar(
    ctx: &NativeContext<'_>,
    path: &Path,
    extension: &str,
) -> Result<(std::path::PathBuf, String), CommandError> {
    let beside = path.with_extension(extension);
    let name = beside
        .file_name()
        .map(|name| name.to_string_lossy().into_owned())
        .unwrap_or_default();
    dangling(ctx, &beside)?;
    let destination = ctx.files.destination(&beside)?;
    if same_file(&destination, path) {
        return Err(invalid(
            format!("'{}' is a link to the export's own file", beside.display()),
            "Remove the link, or export under another name.",
        ));
    }
    Ok((destination, name))
}

pub fn asset_export(ctx: &mut NativeContext<'_>, params: &Value) -> Result<Value, CommandError> {
    export(ctx, params, false)
}

pub fn export_glb(ctx: &mut NativeContext<'_>, params: &Value) -> Result<Value, CommandError> {
    export(ctx, params, true)
}

fn export(ctx: &mut NativeContext<'_>, params: &Value, qa: bool) -> Result<Value, CommandError> {
    let started = Instant::now();
    let path_text = required_text(
        params,
        "path",
        "Pass the absolute file path, e.g. {\"path\": \"/tmp/hero.glb\"}.",
    )?;
    if !qa {
        dangling(ctx, Path::new(path_text))?;
    }
    let path = ctx.files.destination(Path::new(path_text))?;
    if qa && Format::from_path(&path) != Some(Format::Glb) {
        return Err(invalid(
            "export.glb needs a .glb destination",
            "Pass path ending in .glb.",
        ));
    }
    let format = resolve_format(params, &path)?;
    let is_gltf = matches!(format, Format::Glb | Format::Gltf);
    let policy = policy(params, is_gltf)?;
    let selection = Selection {
        objects: names(params, "objects")?,
        selected_only: flag(params, "selected_only", false)?,
        apply_modifiers: flag(params, "apply_modifiers", true)?,
    };
    let animations = match params.get("export_animations") {
        None | Some(Value::Null) => None,
        Some(_) => Some(flag(params, "export_animations", true)?),
    };
    let range = (frame(params, "frame_start")?, frame(params, "frame_end")?);
    let ranged = range.0.is_some() || range.1.is_some();
    // A bound left out is the scene's.
    let span = {
        let scene = ctx.engine.active_scene()?;
        let of = |key: &str, fallback: i64| {
            let stored = ctx.engine.get_json(scene, key).ok();
            stored.and_then(|v| v.as_i64()).unwrap_or(fallback)
        };
        let start = range.0.unwrap_or_else(|| of("frame_start", 1));
        let end = range.1.unwrap_or_else(|| of("frame_end", 250));
        (start, end)
    };
    if ranged && span.0 > span.1 {
        return Err(invalid(
            format!("frame_start {} is after frame_end {}", span.0, span.1),
            "Pass frame_start <= frame_end.",
        ));
    }
    if !selection.objects.is_empty() && selection.selected_only {
        return Err(invalid(
            "Pass either objects or selected_only, not both",
            "objects exports exactly the listed objects; selected_only exports the current selection.",
        ));
    }
    if ranged && animations == Some(false) {
        return Err(invalid(
            "frame_start/frame_end need export_animations",
            "Omit export_animations (a frame range turns it on) or drop the frame range for a static export.",
        ));
    }
    let animate = !qa && (animations == Some(true) || ranged);
    let compression = text(params, "gltf_compression")?.unwrap_or("none");
    if !matches!(compression, "none" | "meshopt" | "draco") {
        return Err(invalid(
            "Invalid gltf_compression",
            "Use none, meshopt or draco.",
        ));
    }
    if compression != "none" && !is_gltf {
        return Err(invalid(
            "gltf_compression needs a glTF file",
            "Export to .glb or .gltf, or omit gltf_compression.",
        ));
    }
    if animate && format == Format::Stl {
        return Err(invalid(
            "stl files hold no animation",
            "Omit export_animations and frame_start/frame_end, or export to glb/gltf, fbx, usd, abc or obj.",
        ));
    }
    if matches!(format, Format::Usd | Format::Abc) && !selection.apply_modifiers {
        return Err(invalid(
            format!(
                "The {} exporter always writes modifier results",
                format.name()
            ),
            "Omit apply_modifiers, or export to glb/gltf, fbx, obj or stl to keep modifiers unapplied.",
        ));
    }
    let wanted = scene::wanted(ctx.engine, &selection)?;

    // Everything below this line is a limit of the native writers.
    if matches!(format, Format::Usd | Format::Abc) {
        return Err(unsupported(
            format!(
                "{} export is not available: this build has no native {} writer",
                format.what(),
                format.what()
            ),
            "Export to .glb, .gltf, .fbx, .obj or .stl instead.",
        ));
    }
    if animate && !is_gltf && format != Format::Fbx {
        return Err(unsupported(
            format!(
                "The native {} writer exports the current frame only",
                format.name()
            ),
            "Omit export_animations and frame_start/frame_end to export the current frame, or export to .glb, .gltf or .fbx.",
        ));
    }
    if animate && span.0 > span.1 {
        return Err(invalid(
            format!("The scene's frame range {} to {} is empty", span.0, span.1),
            "Pass frame_start and frame_end.",
        ));
    }
    let mut warnings = Vec::new();
    // No native writer carries a skin: what an armature deforms is written as it stands.
    for name in scene::object_names(ctx.engine) {
        let chosen = wanted.as_ref().is_none_or(|wanted| wanted.contains(&name));
        let rigged = chosen
            && ctx.engine.find(Kind::Object, &name).is_ok_and(|object| {
                ctx.engine.modifiers(object).is_ok_and(|modifiers| {
                    modifiers.iter().any(|&modifier| {
                        ctx.engine
                            .modifier_kind(modifier)
                            .is_ok_and(|kind| kind == "ARMATURE")
                    })
                })
            });
        if rigged {
            warnings.push(format!(
                "'{name}': its skin is not exported; the mesh is written in its current pose"
            ));
        }
    }
    if !qa && animations.is_none() && !animate && !ctx.engine.items(Kind::Action).is_empty() {
        warnings.push(
            "animation is not exported: the native writers write the current frame".to_owned(),
        );
    }

    let mut result = Map::new();
    let mut outputs = Vec::new();
    let bytes;
    let objects;
    if is_gltf {
        if !selection.apply_modifiers {
            // The frame is evaluated: an object it changes cannot be left
            // unapplied, also when the change leaves nothing of it to write.
            let members = scene::object_names(ctx.engine);
            let evaluated = members.iter().find(|name| {
                let chosen = wanted.as_ref().is_none_or(|wanted| wanted.contains(*name));
                chosen
                    && ctx.engine.find(Kind::Object, name).is_ok_and(|object| {
                        let keyed = ctx.engine.value(object).is_ok_and(|v| {
                            v.follow("data")
                                .is_some_and(|data| data.ty() == "Mesh" && data.ptr("key") != 0)
                        });
                        keyed || ctx.engine.modifiers(object).is_ok_and(|m| !m.is_empty())
                    })
            });
            if let Some(name) = evaluated {
                return Err(unsupported(
                    format!(
                        "The native glTF writer exports evaluated geometry: it cannot leave the modifiers and shape keys of '{name}' unapplied"
                    ),
                    "Omit apply_modifiers, or export to .fbx, .obj or .stl to keep the base meshes.",
                ));
            }
        }
        let gltf_params = parse_gltf_params(params)?;
        let (staged, report, written) = stage_glb(
            ctx.engine,
            &*ctx.files,
            wanted.as_ref(),
            &path,
            &mut warnings,
            &gltf_params,
        )?;
        objects = written;
        if qa {
            if report["triangles"].as_u64() == Some(0) {
                return Err(failed("GLB export: no triangles in exported scene"));
            }
            let mut report = report;
            report["path"] = json!(path);
            if !warnings.is_empty() {
                report["warnings"] = json!(warnings);
            }
            ctx.files.publish(vec![Output {
                path,
                data: Payload::Staged(staged),
            }])?;
            return Ok(report);
        }
        let mut glb = std::fs::read(&staged)
            .map_err(|e| failed(format!("Could not read back the exported glTF: {e}")))?;
        let read_back = |e: String| failed(format!("Could not read back the exported glTF: {e}"));
        let mut container = gltf::container(&glb).map_err(read_back)?;
        let mut bin = container.bin.take().unwrap_or_default();
        // Textures are resized before the geometry is compressed: a
        // compressed file's views cannot be moved.
        let mut rewritten = false;
        if animate {
            match animation::write(ctx.engine, &mut container.json, &mut bin, span)? {
                Some(notes) => {
                    warnings.extend(notes);
                    rewritten = true;
                }
                None => warnings.push(format!(
                    "no object moves between frames {} and {}: no animation was written",
                    span.0, span.1
                )),
            }
        }
        if let Some(edge) = policy.max_texture_edge {
            let resized =
                gltf::cap_textures(&mut container.json, &mut bin, edge as u32).map_err(|e| {
                    failed(format!("max_texture_edge: {e}"))
                        .with_hint("Nothing was written. Omit max_texture_edge for this file.")
                })?;
            rewritten |= resized > 0;
        }
        if compression != "none" && !bin.is_empty() {
            match compression {
                "draco" => draco::compress(&mut container.json, &mut bin, &json!({})),
                _ => meshopt::compress(&mut container.json, &mut bin),
            }
            .map_err(|e| failed(format!("glTF {compression} compression failed: {e}")))?;
            bin.resize(bin.len().next_multiple_of(4), 0);
            container.json["buffers"][0]["byteLength"] = json!(bin.len());
            rewritten = true;
        }
        if rewritten {
            glb = gltf::pack(&container.json, &bin).map_err(read_back)?;
        }
        let bin = bin.as_slice();
        let (file_bytes, total) = if format == Format::Glb {
            let len = glb.len() as u64;
            outputs.push(if rewritten {
                Output::bytes(path.clone(), glb)
            } else {
                Output {
                    path: path.clone(),
                    data: Payload::Staged(staged),
                }
            });
            (len, len)
        } else {
            let (bin_path, bin_name) = sidecar(ctx, &path, "bin")?;
            let (gltf_text, bin) = gltf::split(&glb, &bin_name).map_err(read_back)?;
            let sizes = (gltf_text.len() as u64, bin.len() as u64);
            outputs.push(Output::bytes(path.clone(), gltf_text));
            if sizes.1 > 0 {
                outputs.push(Output::bytes(bin_path, bin));
            }
            (sizes.0, sizes.0 + sizes.1)
        };
        let receipt = gltf::measure(&container.json, bin, total).map_err(read_back)?;
        if let Some(budget) = &policy.budget {
            let over = violations(&receipt, budget);
            if !over.is_empty() {
                let summary: Vec<String> = over
                    .iter()
                    .map(|v| {
                        format!(
                            "{} {} > {}",
                            v["limit"].as_str().unwrap_or(""),
                            v["actual"],
                            v["max"]
                        )
                    })
                    .collect();
                return Err(invalid(
                    format!("Export over budget: {}", summary.join("; ")),
                    "Nothing was written. Reduce what details.violations lists, or raise the limits.",
                )
                .with_details(json!({"violations": over, "gltf": receipt})));
            }
        }
        bytes = file_bytes;
        result.insert("gltf".into(), receipt);
    } else {
        let (mut model, mut written) = scene::collect(ctx.engine, &selection)?;
        let mesh_names = written.clone();
        if format == Format::Fbx {
            scene::collect_optics(ctx.engine, &selection, &mut model, &mut written)?;
        }
        if model.meshes.is_empty() && model.cameras.is_empty() && model.lights.is_empty() {
            return Err(invalid(
                "Nothing to export: the selection has no mesh geometry",
                "Name mesh objects in 'objects', or omit it to export the whole scene.",
            ));
        }
        objects = written;
        match format {
            Format::Obj => {
                let (mtl_path, mtl_name) = sidecar(ctx, &path, "mtl")?;
                let written = obj::write(&model, &mtl_name);
                if written.mtl.is_some() && !obj::representable(&mtl_name) {
                    warnings.push(format!(
                        "an OBJ line cannot name '{mtl_name}': readers will not find the material library"
                    ));
                }
                bytes = written.obj.len() as u64;
                outputs.push(Output::bytes(path.clone(), written.obj));
                if let Some(mtl) = written.mtl {
                    outputs.push(Output::bytes(mtl_path, mtl));
                }
                if !model.textures.is_empty() {
                    warnings.push("textures are not written to OBJ material libraries".into());
                }
            }
            Format::Stl => {
                let data = stl::write(&model).map_err(failed)?;
                bytes = data.len() as u64;
                outputs.push(Output::bytes(path.clone(), data));
            }
            _ => {
                if animate && !scene::collect_motions(ctx.engine, &mut model, &mesh_names, span)? {
                    warnings.push(format!(
                        "no object moves between frames {} and {}: no animation was written",
                        span.0, span.1
                    ));
                }
                let fps = {
                    let scene = ctx.engine.active_scene()?;
                    let number = |key: &str, fallback: f64| {
                        let stored = ctx.engine.get_json(scene, key).ok();
                        stored.and_then(|v| v.as_f64()).unwrap_or(fallback)
                    };
                    number("render.fps", 24.) / number("render.fps_base", 1.)
                };
                let staged = stage_beside(&path)?;
                bytes = fbx::write_at(&model, &staged, fps)
                    .map_err(|e| failed(format!("FBX export failed: {e}")))?;
                outputs.push(Output {
                    path: path.clone(),
                    data: Payload::Staged(staged),
                });
                if model
                    .materials
                    .iter()
                    .any(|material| material.metallic_roughness_texture.is_some())
                {
                    warnings.push(
                        "metallic-roughness textures are not written: an FBX Phong material has no slot for them"
                            .into(),
                    );
                }
            }
        }
    }
    ctx.files.publish(outputs)?;
    result.insert("path".into(), json!(path_text));
    result.insert("format".into(), json!(format.name()));
    result.insert("bytes".into(), json!(bytes));
    result.insert("objects".into(), json!(objects));
    result.insert("apply_modifiers".into(), json!(selection.apply_modifiers));
    if !warnings.is_empty() {
        result.insert("warnings".into(), json!(warnings));
    }
    result.insert("elapsed_ms".into(), elapsed_ms(started));
    Ok(Value::Object(result))
}
