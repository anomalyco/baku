//! Images and textures for glTF: a ShaderNodeTexImage node becomes image bytes, a sampler, a
//! texture and a textureInfo.
//!
//! Bytes come from the image's file when it exists (resolved like `bpy.path.abspath`, so `//...`
//! is relative to the .blend), or from packed/generated pixels re-encoded as PNG. A file is used
//! untouched when no channel rewrite is needed; otherwise its pixels are decoded, packed into the
//! channels glTF expects, and written as PNG. The channel sets are:
//!
//! - rgb: base color, opaque
//! - rgba: base color with alpha (always PNG)
//! - normal: tangent-space normal data, non-color
//! - roughness: source red -> green, blue = 1
//! - metallic: source red -> blue, green = 1
//! - orm: packed occlusion/roughness/metallic, non-color
//!
//! Texture objects (sampler + source) are shared between materials that reference the same image.

use super::{Doc, R, Result};
use image::ImageEncoder;
use image::codecs::png::{CompressionType, FilterType, PngEncoder};
use serde_json::{Map, Value, json};
use std::path::{Path, PathBuf};

/// How a glTF texture consumes the channels of its source image.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Channels {
    Rgb,
    Rgba,
    Normal,
    Roughness,
    Metallic,
    Orm,
}

impl Channels {
    fn parse(name: &str) -> Result<Self> {
        match name {
            "rgb" => Ok(Self::Rgb),
            "rgba" => Ok(Self::Rgba),
            "normal" => Ok(Self::Normal),
            "roughness" => Ok(Self::Roughness),
            "metallic" => Ok(Self::Metallic),
            "orm" => Ok(Self::Orm),
            other => Err(format!(
                "unknown texture channel set '{other}' (expected rgb, rgba, normal, roughness, metallic or orm)"
            )),
        }
    }

    fn label(self) -> &'static str {
        match self {
            Self::Rgb => "rgb",
            Self::Rgba => "rgba",
            Self::Normal => "normal",
            Self::Roughness => "roughness",
            Self::Metallic => "metallic",
            Self::Orm => "orm",
        }
    }

    /// Whether the layout differs from the source's R, G, B, A order.
    fn rewrite(self) -> bool {
        matches!(self, Self::Roughness | Self::Metallic)
    }

    /// Data textures are linear values, not color, and are written without an sRGB transfer.
    fn is_data(self) -> bool {
        matches!(
            self,
            Self::Normal | Self::Roughness | Self::Metallic | Self::Orm
        )
    }
}

/// Write the image, texture and sampler for an image texture node and return its `textureInfo`.
/// A node without an image has no texture, reported as JSON null.
pub(super) fn write(doc: &mut Doc, node: R, channels: &str) -> Result<Value> {
    let channels = Channels::parse(channels)?;
    let idname = node.string("bl_idname")?;
    if idname != "ShaderNodeTexImage" {
        return Err(format!(
            "texture::write expects a ShaderNodeTexImage node, got '{idname}'"
        ));
    }
    let name = node.string("name")?;
    let projection = node.string("projection")?;
    if projection != "FLAT" {
        doc.warnings.push(format!(
            "image texture node '{name}': {projection} projection is exported as UV mapping"
        ));
    }
    let Some(image) = node.opt("image")? else {
        return Ok(Value::Null);
    };

    let source = match image_index(doc, &image, channels) {
        Ok(index) => index,
        Err(error) if doc.opt("confine_sources", false) => return Err(error),
        Err(error) => {
            doc.warnings
                .push(format!("image texture '{name}': {error}"));
            return Ok(Value::Null);
        }
    };
    info(doc, node, source)
}

fn info(doc: &mut Doc, node: R, source: usize) -> Result<Value> {
    let sampler = sampler(doc, &node)?;
    let transform = transform(doc, &node)?;
    // Different texture sockets can share a source image and sampler
    // while retaining separate animation targets.
    let texture = if doc.tile.is_some() || doc.opt("export_pointer_animation", false) {
        let mut value = json!({"source":source});
        if let Some(sampler) = sampler {
            value["sampler"] = json!(sampler);
        }
        doc.push("textures", value)
    } else {
        texture_index(doc, source, sampler)
    };

    let mut info = json!({ "index": texture });
    let mut uv = doc.active_uv;
    let mut upstream = node;
    for _ in 0..8 {
        let Some(socket) = upstream.ptr("inputs")?.named("Vector")? else {
            break;
        };
        let Some(link) = socket.links()?.first().copied() else {
            break;
        };
        upstream = link.ptr("from_node")?;
        let name = match upstream.string("type")?.as_str() {
            "UVMAP" => upstream.string("uv_map")?,
            "ATTRIBUTE" => upstream.string("attribute_name")?,
            "MAPPING" => continue,
            _ => break,
        };
        uv = doc.uv_names.iter().position(|v| *v == name).unwrap_or(uv);
        break;
    }
    if uv != 0 {
        info["texCoord"] = json!(uv);
    }
    if let Some(transform) = transform {
        info["extensions"] = json!({ "KHR_texture_transform": transform });
    }
    Ok(info)
}

/// glTF shares a texture between base color and alpha, and between roughness
/// and metallic. When the inputs are separate images, match their resolutions
/// before copying the scalar map into its destination channel.
pub(super) fn combine(doc: &mut Doc, first: R, second: R, alpha: bool) -> Result<Value> {
    let left = first.ptr("image")?;
    let right = second.ptr("image")?;
    // Stock names a combined image after its sources in socket order, joined by a hyphen:
    // metallic before roughness, base color before alpha.
    let (first_name, second_name) = (left.string("name")?, right.string("name")?);
    let mut key = if alpha {
        format!("{first_name}-{second_name}|{alpha}")
    } else {
        format!("{second_name}-{first_name}|{alpha}")
    };
    for image in [&left, &right] {
        key.push_str(&source_identity(image, &image.string("filepath")?)?);
    }
    if let Some(&index) = doc.images.get(&key) {
        return info(doc, first, index);
    }
    let channels = if alpha {
        Channels::Rgb
    } else {
        Channels::Roughness
    };
    let (w, h, data) = pixel_rgba(doc, &left, channels)?;
    let (w2, h2, data2) = pixel_rgba(doc, &right, Channels::Metallic)?;
    let width = w.max(w2);
    let height = h.max(h2);
    let resize = |w, h, data| -> Result<image::RgbaImage> {
        let image = image::RgbaImage::from_raw(w, h, data).ok_or("invalid image dimensions")?;
        if (w, h) == (width, height) {
            return Ok(image);
        }
        Ok(image::imageops::resize(
            &image,
            width,
            height,
            image::imageops::FilterType::Triangle,
        ))
    };
    let mut output = resize(w, h, data)?;
    let other = resize(w2, h2, data2)?;
    for (dst, src) in output.pixels_mut().zip(other.pixels()) {
        if alpha {
            dst[3] = src[0];
        } else {
            *dst = image::Rgba([255, dst[1], src[0], 255]);
        }
    }
    let index = doc.image(&key, "image/png", encode_png(width, height, &output)?)?;
    info(doc, first, index)
}

/// Pack maps in destination channel order. Blender takes red for a plain
/// Color output, or the selected component for Separate Color/RGB outputs.
pub(super) fn maps(doc: &mut Doc, slots: &[(R, usize, usize)]) -> Result<Value> {
    let mut images = vec![];
    let mut names = vec![];
    let mut sources = String::new();
    let mut size = (0, 0);
    for &(node, src, dst) in slots {
        let image = node.ptr("image")?;
        let name = image.string("name")?;
        if !names.contains(&name) {
            names.push(name);
        }
        sources.push_str(&source_identity(&image, &image.string("filepath")?)?);
        let (w, h, data) = pixel_rgba(doc, &image, Channels::Orm)?;
        if size != (0, 0) && size != (w, h) {
            return Ok(Value::Null);
        }
        size = (w, h);
        images.push((data, src, dst));
    }
    let key = format!(
        "{}|{:?}{sources}",
        names.join("-"),
        slots.iter().map(|v| (v.1, v.2)).collect::<Vec<_>>()
    );
    let mut pixels = vec![255; size.0 as usize * size.1 as usize * 4];
    for (data, src, dst) in images {
        for (out, input) in pixels
            .as_chunks_mut::<4>()
            .0
            .iter_mut()
            .zip(data.as_chunks::<4>().0)
        {
            out[dst] = input[src];
        }
    }
    let source = doc.image(&key, "image/png", encode_png(size.0, size.1, &pixels)?)?;
    info(doc, slots[0].0, source)
}

/// The image index for these channels, encoded at most once per image and channel set.
fn image_index(doc: &mut Doc, image: &R, channels: Channels) -> Result<usize> {
    // The datablock name comes first: it becomes the glTF image name and the sidecar's stem.
    let name = image.string("name")?;
    let filepath = image.string("filepath")?;
    if let Some(tile) = doc.tile
        && image.string("source")? == "TILED"
    {
        let filename = filepath.replace("<UDIM>", &tile.to_string());
        let key = format!("{filename}|{tile}{}", source_identity(image, &filename)?);
        if let Some(&index) = doc.images.get(&key) {
            return Ok(index);
        }
        let bytes =
            read_file(doc, image, &filename)?.ok_or_else(|| format!("missing tile {filename}"))?;
        let mime = sniff(&bytes).ok_or_else(|| format!("unsupported image tile {filename}"))?;
        return doc.image(&key, mime, bytes);
    }
    let colorspace = colorspace_name(image)?;
    let source = Path::new(&filepath);
    let name = if source
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| matches!(e.to_lowercase().as_str(), "png" | "jpg" | "jpeg"))
    {
        source.file_name().and_then(|e| e.to_str()).unwrap_or(&name)
    } else {
        &name
    };
    let key = format!(
        "{name}|{filepath}|{}|{colorspace}{}",
        channels.label(),
        source_identity(image, &filepath)?
    );
    if let Some(&index) = doc.images.get(&key) {
        return Ok(index);
    }
    let (mime, bytes) = gather(doc, image, channels)?;
    doc.image(&key, mime, bytes)
}

fn packed_source_jpeg(image: &R) -> Result<bool> {
    Ok(image.opt("packed_file")?.is_some()
        && image
            .string("filepath")?
            .to_ascii_lowercase()
            .ends_with(".jpg"))
}

fn gather(doc: &Doc, image: &R, channels: Channels) -> Result<(&'static str, Vec<u8>)> {
    let name = image.string("name")?;
    let source = image.string("source")?;
    if source == "TILED" {
        return Err(format!(
            "image '{name}' is a UDIM tile set; export its tiles as separate files first"
        ));
    }
    // A packed file is authoritative over a possibly stale file on disk, and its bytes are not
    // reachable through RNA, so those images go through pixels below. Generated and movie images
    // have no file of their own.
    let packed = image.opt("packed_file")?.is_some();
    let from_file = source == "FILE" || source == "SEQUENCE";
    let file = if !from_file || image.boolean("is_dirty")? || packed {
        None
    } else {
        read_file(doc, image, &image.string("filepath")?)?
    };

    if let Some(bytes) = &file {
        let mime = sniff(bytes);
        let passthrough = match mime {
            Some("image/png") => !channels.rewrite(),
            Some("image/jpeg") => {
                matches!(channels, Channels::Rgb | Channels::Normal | Channels::Orm)
            }
            _ => false,
        };
        // export_keep_originals ships the source bytes untouched, even where a channel
        // rewrite would otherwise repack them.
        if passthrough || doc.opt("export_keep_originals", false) {
            return Ok((mime.unwrap(), bytes.clone()));
        }
    }

    let decoded = file.as_deref().and_then(decode_rgba);
    let (width, height, rgba) = match decoded {
        Some(decoded) => decoded,
        None => pixel_rgba(doc, image, channels)?,
    };
    let packed = pack(&rgba, channels);
    if (image.string("file_format")? == "JPEG" || packed_source_jpeg(image)?) && !channels.rewrite()
    {
        let rgb = packed
            .as_chunks::<4>()
            .0
            .iter()
            .flat_map(|p| [p[0], p[1], p[2]])
            .collect::<Vec<_>>();
        let quality = doc
            .setting("export_jpeg_quality", "75")
            .parse::<u8>()
            .unwrap_or(75)
            .clamp(0, 100);
        let mut jpeg = vec![];
        image::codecs::jpeg::JpegEncoder::new_with_quality(&mut jpeg, quality)
            .encode(&rgb, width, height, image::ExtendedColorType::Rgb8)
            .map_err(|e| e.to_string())?;
        return Ok(("image/jpeg", jpeg));
    }
    Ok(("image/png", encode_png(width, height, &packed)?))
}

fn colorspace_name(image: &R) -> Result<String> {
    image.ptr("colorspace_settings")?.string("name")
}

/// `bpy.path.abspath` for the cases an image filepath uses: `//` against the .blend's folder,
/// absolute paths as they are, and a plain relative path against the .blend as well.
fn resolve(blend: &str, filepath: &str) -> PathBuf {
    if let Some(relative) = filepath.strip_prefix("//") {
        let base = Path::new(blend).parent().unwrap_or(Path::new(""));
        return base.join(relative);
    }
    let path = Path::new(filepath);
    if path.is_absolute() {
        return path.to_path_buf();
    }
    Path::new(blend)
        .parent()
        .map(|base| base.join(path))
        .unwrap_or_else(|| path.to_path_buf())
}

/// A linked image belongs to its library, possibly linked through
/// another library. Resolve each // relative to that file's owner.
fn source_owner(image: &R) -> Result<PathBuf> {
    let mut owner = image.opt("library")?;
    let mut chain = Vec::new();
    while let Some(library) = owner {
        if chain.len() >= 64 {
            return Err("library chain too deep".into());
        }
        chain.push(library.string("filepath")?);
        owner = library.opt("parent")?;
    }
    let mut base = PathBuf::from(R::data()?.string("filepath")?);
    for name in chain.iter().rev().map(String::as_str) {
        base = resolve(&base.to_string_lossy(), name);
    }
    Ok(base)
}

fn source_path(image: &R, filepath: &str) -> Result<PathBuf> {
    Ok(resolve(&source_owner(image)?.to_string_lossy(), filepath))
}

// Keep the leading name for sidecar naming. The same // path in two
// different owning files must not share an encoded image or UDIM tile.
fn source_identity(image: &R, filepath: &str) -> Result<String> {
    let owner = source_owner(image)?;
    let resolved = resolve(&owner.to_string_lossy(), filepath);
    Ok(format!("|source:{owner:?}:{resolved:?}"))
}

fn read_file(doc: &Doc, image: &R, filepath: &str) -> Result<Option<Vec<u8>>> {
    if filepath.is_empty() {
        return Ok(None);
    }
    let path = source_path(image, filepath)?;
    let bytes = if doc.opt("confine_sources", false) {
        let files = crate::handlers::command_files::Files::current();
        let path = files.path(&path, false).map_err(|e| e.message)?;
        Some(files.read(&path).map_err(|e| e.to_string())?)
    } else {
        std::fs::read(path).ok()
    };
    Ok(bytes.filter(|b| !b.is_empty()))
}

fn sniff(bytes: &[u8]) -> Option<&'static str> {
    if bytes.starts_with(b"\x89PNG\r\n\x1a\n") {
        Some("image/png")
    } else if bytes.starts_with(&[0xFF, 0xD8, 0xFF]) {
        Some("image/jpeg")
    } else {
        None
    }
}

fn decode_rgba(bytes: &[u8]) -> Option<(u32, u32, Vec<u8>)> {
    let decoded = image::load_from_memory(bytes).ok()?.to_rgba8();
    Some((decoded.width(), decoded.height(), decoded.into_raw()))
}

/// Pixels of a packed, generated or dirty image, as RGBA8 in the image file's encoding.
fn pixel_rgba(doc: &Doc, image: &R, channels: Channels) -> Result<(u32, u32, Vec<u8>)> {
    let name = image.string("name")?;
    // Blender can load an external buffer on first pixel access, including
    // when channel packing bypasses read_file. Check the actual disk path first.
    if doc.opt("confine_sources", false)
        && image.opt("packed_file")?.is_none()
        && !matches!(image.string("source")?.as_str(), "GENERATED" | "VIEWER")
    {
        let path = std::path::absolute(source_path(image, &image.string("filepath")?)?)
            .map_err(|e| e.to_string())?;
        crate::handlers::command_files::Files::current()
            .path(&path, false)
            .map_err(|e| e.message)?;
    }
    // Reading the pixels loads the buffer, which the size and channel count describe.
    let pixels = image.pixels()?;
    let size = image.array("size")?;
    let width = size.first().copied().unwrap_or(0.0).max(0.0) as u32;
    let height = size.get(1).copied().unwrap_or(0.0).max(0.0) as u32;
    if width == 0 || height == 0 {
        return Err(format!("image '{name}' has no size"));
    }
    let source_channels = image.int("channels")?.max(0) as usize;
    if !matches!(source_channels, 1..=4) {
        return Err(format!(
            "image '{name}' has {source_channels} channels; expected 1 to 4"
        ));
    }
    let count = width as usize * height as usize * source_channels;
    if pixels.len() < count {
        return Err(format!(
            "image '{name}': expected {count} pixel values, got {}",
            pixels.len()
        ));
    }
    // Byte buffers already hold file-encoded values; float buffers are scene linear except for
    // data images, which stay raw.
    let to_srgb = !channels.is_data()
        && needs_srgb_encode(image.boolean("is_float")?, &colorspace_name(image)?);
    let transfer = |value: f32| {
        if to_srgb {
            linear_to_srgb(value)
        } else {
            value
        }
    };
    let mut rgba = vec![0_u8; width as usize * height as usize * 4];
    for (index, pixel) in pixels[..count].chunks_exact(source_channels).enumerate() {
        let (red, green, blue, alpha) = match source_channels {
            1 => (pixel[0], pixel[0], pixel[0], 1.0),
            2 => (pixel[0], pixel[0], pixel[0], pixel[1]),
            3 => (pixel[0], pixel[1], pixel[2], 1.0),
            _ => (pixel[0], pixel[1], pixel[2], pixel[3]),
        };
        // Blender's pixel array starts at the bottom left; PNG rows start at the top.
        let x = index % width as usize;
        let y = height as usize - 1 - index / width as usize;
        let index = y * width as usize + x;
        rgba[index * 4] = quantize(transfer(red));
        rgba[index * 4 + 1] = quantize(transfer(green));
        rgba[index * 4 + 2] = quantize(transfer(blue));
        rgba[index * 4 + 3] = quantize(alpha);
    }
    Ok((width, height, rgba))
}

fn needs_srgb_encode(is_float: bool, colorspace: &str) -> bool {
    match colorspace {
        "Non-Color" | "Raw" | "Utility - Raw" => false,
        name if !is_float && name.starts_with("sRGB") => false,
        _ => true,
    }
}

fn linear_to_srgb(value: f32) -> f32 {
    let value = value.clamp(0.0, 1.0);
    if value <= 0.003_130_8 {
        12.92 * value
    } else {
        1.055 * value.powf(1.0 / 2.4) - 0.055
    }
}

fn quantize(value: f32) -> u8 {
    (value.clamp(0.0, 1.0) * 255.0 + 0.5) as u8
}

/// Rearrange RGBA source channels into the layout the glTF texture expects.
fn pack(src: &[u8], channels: Channels) -> Vec<u8> {
    let count = src.len() / 4;
    let mut out = vec![255_u8; count * 4];
    match channels {
        Channels::Rgb | Channels::Normal | Channels::Orm => {
            for index in 0..count {
                out[index * 4..index * 4 + 3].copy_from_slice(&src[index * 4..index * 4 + 3]);
            }
        }
        Channels::Rgba => out.copy_from_slice(&src[..count * 4]),
        Channels::Roughness => {
            for index in 0..count {
                out[index * 4 + 1] = src[index * 4 + 1];
            }
        }
        Channels::Metallic => {
            for index in 0..count {
                out[index * 4 + 2] = src[index * 4];
            }
        }
    }
    out
}

fn encode_png(width: u32, height: u32, rgba: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::new();
    PngEncoder::new_with_quality(&mut out, CompressionType::Default, FilterType::Adaptive)
        .write_image(rgba, width, height, image::ExtendedColorType::Rgba8)
        .map_err(|error| format!("PNG encoding failed: {error}"))?;
    Ok(out)
}

/// The sampler for this node's image sampling settings, shared by identical settings. The glTF
/// repeat wrap defaults need no explicit wrapS or wrapT.
fn sampler(doc: &mut Doc, node: &R) -> Result<Option<usize>> {
    let name = node.string("name")?;
    let interpolation = node.string("interpolation")?;
    if interpolation == "Cubic" {
        doc.warnings.push(format!(
            "image texture node '{name}': Cubic interpolation is exported as Linear"
        ));
    }
    let nearest = interpolation == "Closest";
    let mag_filter = if nearest { 9728 } else { 9729 };
    let min_filter = if nearest { 9984 } else { 9987 };
    let wrap = match node.string("extension")?.as_str() {
        "EXTEND" | "CLIP" => 33071,
        "MIRROR" => 33648,
        _ => 10497,
    };
    let mut axes = [wrap; 2];
    if let Some(vector) = node.ptr("inputs")?.named("Vector")?
        && let Some(link) = vector.links()?.first()
        && let Ok(combine) = link.ptr("from_node")
        && combine.string("type")? == "COMBXYZ"
    {
        for (axis, socket) in axes.iter_mut().zip(combine.ptr("inputs")?.items()?) {
            if let Some(link) = socket.links()?.first()
                && let Ok(op) = link.ptr("from_node")?.string("operation")
            {
                match op.as_str() {
                    "PINGPONG" => *axis = 33648,
                    "WRAP" => *axis = 10497,
                    _ => {}
                }
            }
        }
    }
    let mut value = json!({"magFilter":mag_filter,"minFilter":min_filter});
    if axes[0] != 10497 {
        value["wrapS"] = json!(axes[0]);
    }
    if axes[1] != 10497 {
        value["wrapT"] = json!(axes[1]);
    }
    if let Some(samplers) = doc.root.get("samplers").and_then(Value::as_array) {
        for (index, sampler) in samplers.iter().enumerate() {
            if sampler == &value {
                return Ok(Some(index));
            }
        }
    }
    Ok(Some(doc.push("samplers", value)))
}

/// The texture object for this image and sampler, shared when both already exist.
fn texture_index(doc: &mut Doc, source: usize, sampler: Option<usize>) -> usize {
    if let Some(textures) = doc.root.get("textures").and_then(Value::as_array) {
        for (index, texture) in textures.iter().enumerate().skip(doc.material_start) {
            let same_source = texture.get("source").and_then(Value::as_u64) == Some(source as u64);
            let same_sampler = texture
                .get("sampler")
                .and_then(Value::as_u64)
                .map(|value| value as usize)
                == sampler;
            if same_source && same_sampler {
                return index;
            }
        }
    }
    let mut texture = json!({ "source": source });
    if let Some(sampler) = sampler {
        texture["sampler"] = json!(sampler);
    }
    doc.push("textures", texture)
}

/// `KHR_texture_transform` from a Mapping node directly feeding the texture's Vector input.
fn transform(doc: &mut Doc, node: &R) -> Result<Option<Value>> {
    let Some(mapping) = super::material::mapping(*node, doc.material_tree) else {
        return Ok(None);
    };
    let name = node.string("name")?;
    let vector_type = mapping.string("vector_type")?;
    if !matches!(vector_type.as_str(), "POINT" | "TEXTURE" | "VECTOR") {
        doc.warnings.push(format!(
            "image texture node '{name}': Mapping type '{vector_type}' cannot be exported, texture transform skipped"
        ));
        return Ok(None);
    }

    let mapping_inputs = mapping.ptr("inputs")?;
    let location = if vector_type == "VECTOR" {
        vec![0., 0., 0.]
    } else {
        socket_defaults(&mapping_inputs, "Location")?
    };
    let rotation = socket_defaults(&mapping_inputs, "Rotation")?;
    let scale = socket_defaults(&mapping_inputs, "Scale")?;
    if location.len() < 2 || rotation.len() < 3 || scale.len() < 2 {
        return Ok(None);
    }
    if rotation[0] != 0.0 || rotation[1] != 0.0 {
        doc.warnings.push(format!(
            "image texture node '{name}': only Z rotation can be exported as a texture transform"
        ));
        return Ok(None);
    }

    let mut offset = [location[0], location[1]];
    let mut angle = rotation[2];
    let mut factors = [scale[0], scale[1]];
    match vector_type.as_str() {
        "TEXTURE" => {
            // Invert the TRS mapping, which is only expressible for a Z rotation and uniform scale.
            if (angle.abs() > 1e-5 && (factors[0] - factors[1]).abs() > 1e-5)
                || factors[0].abs() < 1e-5
                || factors[1].abs() < 1e-5
            {
                doc.warnings.push(format!(
                    "image texture node '{name}': Mapping type TEXTURE cannot be inverted, texture transform skipped"
                ));
                return Ok(None);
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
        "VECTOR" => offset = [0.0, 0.0],
        _ => {}
    }

    // Blender's UV space to glTF's.
    let (sin, cos) = angle.sin_cos();
    let gltf_offset = [
        offset[0] - factors[1] * sin,
        1.0 - offset[1] - factors[1] * cos,
    ];
    let mut transform = Map::new();
    // Stock omits a component only when it is exactly its identity value.
    if gltf_offset.iter().any(|&value| value != 0.0) {
        transform.insert("offset".into(), json!(gltf_offset));
    }
    if angle != 0.0 {
        transform.insert("rotation".into(), json!(angle));
    }
    if factors.iter().any(|&value| value != 1.0) {
        transform.insert("scale".into(), json!(factors));
    }
    if transform.is_empty() && !doc.opt("export_pointer_animation", false) {
        return Ok(None);
    }
    doc.extension("KHR_texture_transform");
    if !doc.root["extensionsRequired"]
        .as_array()
        .is_some_and(|v| v.contains(&json!("KHR_texture_transform")))
    {
        doc.push("extensionsRequired", json!("KHR_texture_transform"));
    }
    Ok(Some(Value::Object(transform)))
}

fn socket_defaults(inputs: &R, name: &str) -> Result<Vec<f32>> {
    match inputs.named(name)? {
        Some(socket) => socket.array("default_value"),
        None => Ok(Vec::new()),
    }
}

pub(super) fn unused_images(doc: &mut Doc) -> Result<()> {
    for image in R::data()?.ptr("images")?.items()? {
        if !matches!(image.string("source")?.as_str(), "FILE" | "GENERATED") {
            continue;
        }
        let filepath = image.string("filepath")?;
        let name = image.string("name")?;
        let identity = source_identity(&image, &filepath)?;
        if doc.images.keys().any(|k| {
            k.ends_with(&identity)
                && (k.split('|').next() == Some(&name)
                    || (!filepath.is_empty() && k.split('|').nth(1) == Some(&filepath)))
        }) {
            continue;
        }
        if let Err(error) = image_index(doc, &image, Channels::Rgb) {
            doc.warnings.push(error);
        }
    }
    Ok(())
}
