//! Text and image media: text lines, packed image bytes, pixel codecs and the
//! native image_save adapter. Fields are located through the document SDNA so
//! both older filepath fields and the 5.3 name fields work.

use super::{Edit, Handle, Key, Kind, NativeEngine, Result, ShimError};
use ba_data_abi::blend::{Blend, Value};
use std::{
    collections::BTreeSet,
    io::Cursor,
    path::{Component, Path, PathBuf},
};

/// Decoded RGBA pixels in Blender order: four f32 channels per pixel, bottom
/// row first. Byte images are normalized to 0..=1 without colour conversion.
#[derive(Debug, Clone, PartialEq)]
pub struct ImagePixels {
    pub width: u32,
    pub height: u32,
    pub rgba: Vec<f32>,
}

impl ImagePixels {
    pub fn new(width: u32, height: u32, rgba: Vec<f32>) -> Result<Self> {
        if width == 0 || height == 0 {
            return Err(ShimError::invalid("image dimensions must be non-zero"));
        }
        let expected = usize::try_from(width)
            .ok()
            .and_then(|w| usize::try_from(height).ok().and_then(|h| w.checked_mul(h)))
            .and_then(|n| n.checked_mul(4))
            .ok_or_else(|| ShimError::range("image dimensions overflow"))?;
        if rgba.len() != expected {
            return Err(ShimError::range(format!(
                "expected {expected} RGBA components, got {}",
                rgba.len()
            )));
        }
        Ok(Self {
            width,
            height,
            rgba,
        })
    }

    pub fn from_encoded(bytes: &[u8]) -> Result<Self> {
        decode_image_pixels(bytes)
    }

    pub fn encoded(&self, format: &str) -> Result<Vec<u8>> {
        encode_image_pixels(format, self)
    }

    pub fn save(&self, format: &str, path: &Path) -> Result<()> {
        save_image_pixels(format, self, path)
    }

    /// Top-down RGBA8 bytes, quantized the way the raw image.save path does.
    pub fn rgba8_top_down(&self) -> Vec<u8> {
        let width = self.width as usize;
        let row = width * 4;
        let mut out = Vec::with_capacity(self.rgba.len());
        for y in (0..self.height as usize).rev() {
            for pixel in self.rgba[y * row..(y + 1) * row].as_chunks::<4>().0 {
                for &v in pixel {
                    out.push(channel_to_u8(v));
                }
            }
        }
        out
    }
}

fn channel_to_u8(value: f32) -> u8 {
    if !value.is_finite() {
        0
    } else {
        (value.clamp(0., 1.) * 255.).round() as u8
    }
}

fn parse_output_format(format: &str) -> Result<image::ImageFormat> {
    let normalized = format.trim().to_ascii_uppercase();
    match normalized.as_str() {
        "PNG" => Ok(image::ImageFormat::Png),
        "JPEG" | "JPG" => Ok(image::ImageFormat::Jpeg),
        "WEBP" => Ok(image::ImageFormat::WebP),
        "OPEN_EXR" | "EXR" => Ok(image::ImageFormat::OpenExr),
        "TIFF" | "TIF" => Err(ShimError::unsupported(
            "TIFF encoding is not available in this build",
        )),
        _ => Err(ShimError::unsupported(format!(
            "unsupported image format '{format}'"
        ))),
    }
}

fn rgba_len(width: u32, height: u32) -> Result<usize> {
    if width == 0 || height == 0 {
        return Err(ShimError::range(format!(
            "invalid image dimensions {width}x{height}"
        )));
    }
    u64::from(width)
        .checked_mul(u64::from(height))
        .and_then(|pixels| pixels.checked_mul(4))
        .and_then(|components| usize::try_from(components).ok())
        .ok_or_else(|| ShimError::range(format!("image dimensions overflow {width}x{height}")))
}

/// Decode PNG, JPEG, WebP or EXR bytes into bottom-row-first RGBA f32 pixels.
pub fn decode_image_pixels(bytes: &[u8]) -> Result<ImagePixels> {
    if bytes.is_empty() {
        return Err(ShimError::invalid("image data is empty"));
    }
    let format = image::guess_format(bytes)
        .map_err(|error| ShimError::invalid(format!("cannot detect image format: {error}")))?;
    if !matches!(
        format,
        image::ImageFormat::Png
            | image::ImageFormat::Jpeg
            | image::ImageFormat::WebP
            | image::ImageFormat::OpenExr
            | image::ImageFormat::Pnm
            | image::ImageFormat::Tiff
            | image::ImageFormat::Hdr
            | image::ImageFormat::Bmp
            | image::ImageFormat::Tga
    ) {
        return Err(ShimError::unsupported(format!(
            "unsupported image format {format:?}"
        )));
    }
    let mut reader = image::ImageReader::with_format(Cursor::new(bytes), format);
    reader.limits(image::Limits::no_limits());
    let image = reader
        .decode()
        .map_err(|error| ShimError::invalid(format!("cannot decode image: {error}")))?;
    let rgba = image.to_rgba32f();
    let (width, height) = rgba.dimensions();
    let components = rgba_len(width, height)?;
    let raw = rgba.into_raw();
    let row = width as usize * 4;
    let mut bottom_up = Vec::with_capacity(components);
    for y in (0..height as usize).rev() {
        bottom_up.extend_from_slice(&raw[y * row..(y + 1) * row]);
    }
    ImagePixels::new(width, height, bottom_up)
}

/// Encode bottom-row-first RGBA f32 pixels with the image crate.
pub fn encode_image_pixels(format: &str, pixels: &ImagePixels) -> Result<Vec<u8>> {
    let format_id = parse_output_format(format)?;
    let width = pixels.width;
    let height = pixels.height;
    let dynamic = match format_id {
        image::ImageFormat::OpenExr => {
            let row = width as usize * 4;
            let mut top_down = Vec::with_capacity(pixels.rgba.len());
            for y in (0..height as usize).rev() {
                top_down.extend_from_slice(&pixels.rgba[y * row..(y + 1) * row]);
            }
            let buffer = image::Rgba32FImage::from_raw(width, height, top_down)
                .ok_or_else(|| ShimError::invalid("invalid EXR pixel buffer"))?;
            image::DynamicImage::ImageRgba32F(buffer)
        }
        image::ImageFormat::Jpeg => {
            let rgba = pixels.rgba8_top_down();
            let mut rgb = Vec::with_capacity((width as usize) * (height as usize) * 3);
            for pixel in rgba.as_chunks::<4>().0 {
                rgb.extend_from_slice(&pixel[..3]);
            }
            let buffer = image::RgbImage::from_raw(width, height, rgb)
                .ok_or_else(|| ShimError::invalid("invalid JPEG pixel buffer"))?;
            image::DynamicImage::ImageRgb8(buffer)
        }
        image::ImageFormat::Png | image::ImageFormat::WebP => {
            let rgba = pixels.rgba8_top_down();
            let buffer = image::RgbaImage::from_raw(width, height, rgba)
                .ok_or_else(|| ShimError::invalid("invalid image pixel buffer"))?;
            image::DynamicImage::ImageRgba8(buffer)
        }
        _ => return Err(ShimError::unsupported("unsupported output image format")),
    };
    let mut out = Cursor::new(Vec::new());
    dynamic
        .write_to(&mut out, format_id)
        .map_err(|error| ShimError::invalid(format!("cannot encode image: {error}")))?;
    Ok(out.into_inner())
}

pub fn save_image_pixels(format: &str, pixels: &ImagePixels, path: &Path) -> Result<()> {
    let bytes = encode_image_pixels(format, pixels)?;
    std::fs::write(path, bytes)?;
    Ok(())
}

/// The Blender file_format string selected by an image.save path extension.
pub fn image_save_format_from_path(path: &Path) -> Option<&'static str> {
    let ext = path.extension()?.to_str()?.to_ascii_lowercase();
    match ext.as_str() {
        "png" => Some("PNG"),
        "exr" => Some("OPEN_EXR"),
        "jpg" | "jpeg" => Some("JPEG"),
        "webp" => Some("WEBP"),
        "tif" | "tiff" => Some("TIFF"),
        _ => None,
    }
}

fn field_info(
    blend: &Blend<'static>,
    ty: &str,
    candidates: &[&'static str],
) -> Option<(&'static str, usize, bool)> {
    let dna = blend.dna();
    let sdna = dna.find(ty)?;
    for &name in candidates {
        if let Some(field) = dna.field(sdna, name) {
            return Some((name, field.size, field.pointer));
        }
    }
    None
}

fn has_field(blend: &Blend<'static>, ty: &str, name: &str) -> bool {
    let dna = blend.dna();
    dna.find(ty)
        .and_then(|sdna| dna.field(sdna, name))
        .is_some()
}

fn fit_path(path: &str, max_bytes: usize) -> &str {
    if path.len() <= max_bytes {
        return path;
    }
    let mut end = max_bytes;
    while end > 0 && !path.is_char_boundary(end) {
        end -= 1;
    }
    &path[..end]
}

fn read_path(value: Value<'_>, blend: &Blend<'static>, ty: &str) -> Result<String> {
    let (field, _, _) = field_info(blend, ty, &["filepath", "name"])
        .ok_or_else(|| ShimError::unsupported(format!("{ty} has no filepath field")))?;
    Ok(value.string(field).to_owned())
}

fn write_path_in_edit(e: &mut Edit<'_>, key: Key, owner: u64, ty: &str, path: &str) -> Result<()> {
    if path.as_bytes().contains(&0) {
        return Err(ShimError::invalid("path contains NUL"));
    }
    let (field, size, pointer) = field_info(e.file, ty, &["filepath", "name"])
        .ok_or_else(|| ShimError::unsupported(format!("{ty} has no filepath field")))?;
    if pointer {
        let old = e.value(key).map(|v| v.ptr(field)).unwrap_or(0);
        if path.is_empty() {
            e.ptr(key, field, 0)?;
        } else {
            let mut bytes = Vec::with_capacity(path.len() + 1);
            bytes.extend_from_slice(path.as_bytes());
            bytes.push(0);
            let raw = e.raw(owner, &bytes)?;
            e.ptr(key, field, raw.old)?;
        }
        if old != 0 {
            e.delete(Key::data(owner, old))?;
        }
    } else {
        let fitted = fit_path(path, size.saturating_sub(1));
        e.string(key, field, fitted)?;
    }
    Ok(())
}

fn read_packed_file(owner: Value<'_>, packed_old: u64) -> Result<Option<Vec<u8>>> {
    if packed_old == 0 {
        return Ok(None);
    }
    let packed = owner
        .get(packed_old)
        .ok_or_else(|| ShimError::missing("packed image points at a missing PackedFile"))?;
    if packed.ty() != "PackedFile" {
        return Err(ShimError::invalid(format!(
            "expected PackedFile, found {}",
            packed.ty()
        )));
    }
    let size = packed.int("size");
    if size < 0 {
        return Err(ShimError::invalid("PackedFile has a negative size"));
    }
    let size =
        usize::try_from(size).map_err(|_| ShimError::range("PackedFile size out of range"))?;
    if size == 0 {
        return Ok(Some(Vec::new()));
    }
    let data = packed
        .data("data")
        .ok_or_else(|| ShimError::missing("PackedFile data block"))?;
    let bytes = data
        .get(..size)
        .ok_or_else(|| ShimError::invalid("PackedFile data is shorter than its size"))?;
    Ok(Some(bytes.to_vec()))
}

fn set_text_lines_in(e: &mut Edit<'_>, key: Key, lines: &[Vec<u8>]) -> Result<()> {
    let owner = key.old;
    let mut old_lines = Vec::new();
    let mut old_flags = 0i64;
    if let Ok(value) = e.value(key) {
        old_flags = value.int("flags");
        for line in value.list("lines") {
            old_lines.push((line.old(), line.ptr("line"), line.ptr("format")));
        }
    }
    for &(line_old, _, _) in &old_lines {
        e.unlink(key, "lines", Key::data(owner, line_old))?;
    }
    let mut delete = BTreeSet::new();
    for &(line_old, line_ptr, format_ptr) in &old_lines {
        delete.insert(line_old);
        if line_ptr != 0 {
            delete.insert(line_ptr);
        }
        if format_ptr != 0 {
            delete.insert(format_ptr);
        }
    }
    for old in delete {
        e.delete(Key::data(owner, old))?;
    }

    let mut first = 0u64;
    for line in lines {
        if line.len() > i32::MAX as usize {
            return Err(ShimError::range("text line is too long"));
        }
        let line_key = e.add(owner, "TextLine", 1)?;
        e.int(line_key, "len", line.len() as i64)?;
        let mut bytes = Vec::with_capacity(line.len() + 1);
        bytes.extend_from_slice(line);
        bytes.push(0);
        let raw = e.raw(owner, &bytes)?;
        e.ptr(line_key, "line", raw.old)?;
        if has_field(e.file, "TextLine", "format") {
            e.ptr(line_key, "format", 0)?;
        }
        e.push(key, "lines", line_key)?;
        if first == 0 {
            first = line_key.old;
        }
    }
    if has_field(e.file, "Text", "flags") {
        e.int(key, "flags", old_flags | 1)?;
    }
    if has_field(e.file, "Text", "curl") {
        e.ptr(key, "curl", first)?;
    }
    if has_field(e.file, "Text", "sell") {
        e.ptr(key, "sell", first)?;
    }
    if has_field(e.file, "Text", "curc") {
        e.int(key, "curc", 0)?;
    }
    if has_field(e.file, "Text", "selc") {
        e.int(key, "selc", 0)?;
    }
    Ok(())
}

fn set_image_packed_bytes_in(e: &mut Edit<'_>, key: Key, bytes: &[u8], path: &str) -> Result<()> {
    if path.as_bytes().contains(&0) {
        return Err(ShimError::invalid("path contains NUL"));
    }
    let owner = key.old;
    let mut old_items = Vec::new();
    let mut old_direct = Vec::new();
    let mut old_packed = Vec::new();
    let mut old_raw = Vec::new();
    if let Ok(value) = e.value(key) {
        let direct = value.ptr("packedfile");
        if direct != 0 {
            old_direct.push(direct);
            if let Some(packed) = value.get(direct) {
                let raw = packed.ptr("data");
                if raw != 0 {
                    old_raw.push(raw);
                }
            }
        }
        for item in value.list("packedfiles") {
            old_items.push(item.old());
            let packed_old = item.ptr("packedfile");
            if packed_old != 0 {
                old_packed.push(packed_old);
                if let Some(packed) = item.get(packed_old) {
                    let raw = packed.ptr("data");
                    if raw != 0 {
                        old_raw.push(raw);
                    }
                }
            }
        }
    }
    for &item_old in &old_items {
        e.unlink(key, "packedfiles", Key::data(owner, item_old))?;
    }
    if !old_direct.is_empty() && has_field(e.file, "Image", "packedfile") {
        e.ptr(key, "packedfile", 0)?;
    }
    let mut delete = BTreeSet::new();
    delete.extend(old_raw);
    delete.extend(old_packed);
    delete.extend(old_direct);
    delete.extend(old_items);
    for old in delete {
        if old != 0 {
            e.delete(Key::data(owner, old))?;
        }
    }

    let size =
        i64::try_from(bytes.len()).map_err(|_| ShimError::range("packed image is too large"))?;
    if size > i64::from(i32::MAX) {
        return Err(ShimError::range(
            "packed image exceeds the 32-bit PackedFile size",
        ));
    }
    let raw_old = if bytes.is_empty() {
        0
    } else {
        e.raw(owner, bytes)?.old
    };
    let packed = e.add(owner, "PackedFile", 1)?;
    e.int(packed, "size", size)?;
    e.int(packed, "seek", 0)?;
    e.ptr(packed, "data", raw_old)?;
    if has_field(e.file, "Image", "packedfiles") {
        let item = e.add(owner, "ImagePackedFile", 1)?;
        e.ptr(item, "packedfile", packed.old)?;
        e.int(item, "view", 0)?;
        e.int(item, "tile_number", 1001)?;
        if let Some((_, size, pointer)) = field_info(e.file, "ImagePackedFile", &["filepath"]) {
            let fitted = if pointer {
                path
            } else {
                fit_path(path, size.saturating_sub(1))
            };
            e.string(item, "filepath", fitted)?;
        }
        e.push(key, "packedfiles", item)?;
    } else if has_field(e.file, "Image", "packedfile") {
        e.ptr(key, "packedfile", packed.old)?;
    } else {
        return Err(ShimError::unsupported(
            "Image has neither packedfiles nor packedfile",
        ));
    }
    if has_field(e.file, "Image", "source") {
        e.int(key, "source", 1)?;
    }
    Ok(())
}

fn resolve_document_image(doc_path: &Path, name: &str) -> Result<Option<PathBuf>> {
    let blender_relative = name.starts_with("//");
    let relative = Path::new(name.strip_prefix("//").unwrap_or(name));
    let absolute = !blender_relative && relative.is_absolute();
    if !absolute
        && !relative
            .components()
            .all(|component| matches!(component, Component::Normal(_) | Component::CurDir))
    {
        return Err(ShimError::invalid(
            "expected a document-relative image path",
        ));
    }
    if doc_path.as_os_str().is_empty() {
        // No document folder to confine against: an absolute external file
        // can still be read; relative/Blender-relative paths cannot.
        if !absolute {
            return Ok(None);
        }
        let Ok(target) = relative.canonicalize() else {
            return Ok(None);
        };
        return Ok(if target.is_file() { Some(target) } else { None });
    }
    let base = doc_path
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    let root = base.canonicalize()?;
    let joined = if absolute {
        relative.to_path_buf()
    } else {
        root.join(relative)
    };
    let Ok(target) = joined.canonicalize() else {
        return Ok(None);
    };
    if !target.starts_with(&root) || !target.is_file() {
        return Err(ShimError::invalid("image outside document"));
    }
    Ok(Some(target))
}

impl NativeEngine {
    pub fn text_line_bytes(&self, text: Handle) -> Result<Vec<Vec<u8>>> {
        let value = self.value(text)?;
        if value.ty() != "Text" {
            return Err(ShimError::invalid(format!(
                "'{}' is {}, not Text",
                value.id_name(),
                value.ty()
            )));
        }
        let mut lines = Vec::new();
        for line in value.list("lines") {
            let len = line.int("len");
            if len < 0 {
                return Err(ShimError::invalid("TextLine has a negative length"));
            }
            let len =
                usize::try_from(len).map_err(|_| ShimError::range("TextLine length overflow"))?;
            if len == 0 {
                lines.push(Vec::new());
                continue;
            }
            let data = line
                .data("line")
                .ok_or_else(|| ShimError::missing("TextLine line buffer"))?;
            let bytes = data
                .get(..len)
                .ok_or_else(|| ShimError::invalid("TextLine line buffer is shorter than len"))?;
            lines.push(bytes.to_vec());
        }
        Ok(lines)
    }

    pub fn text_lines(&self, text: Handle) -> Result<Vec<String>> {
        self.text_line_bytes(text)?
            .into_iter()
            .map(|bytes| {
                String::from_utf8(bytes)
                    .map_err(|error| ShimError::invalid(format!("Text line is not UTF-8: {error}")))
            })
            .collect()
    }

    pub fn text_string(&self, text: Handle) -> Result<String> {
        Ok(self.text_lines(text)?.join("\n"))
    }

    pub fn set_text_lines<S: AsRef<str>>(&mut self, text: Handle, lines: &[S]) -> Result<()> {
        let mut encoded = Vec::with_capacity(lines.len().max(1));
        for line in lines {
            let bytes = line.as_ref().as_bytes();
            if bytes.contains(&0) || bytes.contains(&b'\n') {
                return Err(ShimError::invalid(
                    "a text line cannot contain NUL or newline",
                ));
            }
            if bytes.len() > i32::MAX as usize {
                return Err(ShimError::range("text line is too long"));
            }
            encoded.push(bytes.to_vec());
        }
        if encoded.is_empty() {
            encoded.push(Vec::new());
        }
        let value = self.value(text)?;
        if value.ty() != "Text" {
            return Err(ShimError::invalid(format!(
                "'{}' is {}, not Text",
                value.id_name(),
                value.ty()
            )));
        }
        self.writable(text)?;
        let key = text.key;
        self.edit(move |e| set_text_lines_in(e, key, &encoded))
    }

    pub fn set_text_string(&mut self, text: Handle, body: &str) -> Result<()> {
        if body.as_bytes().contains(&0) {
            return Err(ShimError::invalid("text contains NUL"));
        }
        let lines: Vec<&str> = body.split('\n').collect();
        self.set_text_lines(text, &lines)
    }

    pub fn text_filepath(&self, text: Handle) -> Result<String> {
        let value = self.value(text)?;
        if value.ty() != "Text" {
            return Err(ShimError::invalid(format!(
                "'{}' is {}, not Text",
                value.id_name(),
                value.ty()
            )));
        }
        read_path(value, self.document(), "Text")
    }

    pub fn set_text_filepath(&mut self, text: Handle, path: &str) -> Result<()> {
        let value = self.value(text)?;
        if value.ty() != "Text" {
            return Err(ShimError::invalid(format!(
                "'{}' is {}, not Text",
                value.id_name(),
                value.ty()
            )));
        }
        self.writable(text)?;
        let key = text.key;
        let path = path.to_string();
        self.edit(move |e| write_path_in_edit(e, key, key.old, "Text", &path))
    }

    pub fn create_text(&mut self, name: &str, body: &str) -> Result<Handle> {
        self.transaction(|engine| {
            let handle = engine.create(Kind::Text, name)?;
            engine.set_text_string(handle, body)?;
            Ok(handle)
        })
    }

    pub fn font_filepath(&self, font: Handle) -> Result<String> {
        let value = self.value(font)?;
        if value.ty() != "VFont" {
            return Err(ShimError::invalid(format!(
                "'{}' is {}, not VFont",
                value.id_name(),
                value.ty()
            )));
        }
        read_path(value, self.document(), "VFont")
    }

    pub fn set_font_filepath(&mut self, font: Handle, path: &str) -> Result<()> {
        let value = self.value(font)?;
        if value.ty() != "VFont" {
            return Err(ShimError::invalid(format!(
                "'{}' is {}, not VFont",
                value.id_name(),
                value.ty()
            )));
        }
        self.writable(font)?;
        let key = font.key;
        let path = path.to_string();
        self.edit(move |e| write_path_in_edit(e, key, key.old, "VFont", &path))
    }

    pub fn volume_filepath(&self, volume: Handle) -> Result<String> {
        let value = self.value(volume)?;
        if value.ty() != "Volume" {
            return Err(ShimError::invalid(format!(
                "'{}' is {}, not Volume",
                value.id_name(),
                value.ty()
            )));
        }
        read_path(value, self.document(), "Volume")
    }

    pub fn set_volume_filepath(&mut self, volume: Handle, path: &str) -> Result<()> {
        let value = self.value(volume)?;
        if value.ty() != "Volume" {
            return Err(ShimError::invalid(format!(
                "'{}' is {}, not Volume",
                value.id_name(),
                value.ty()
            )));
        }
        self.writable(volume)?;
        let key = volume.key;
        let path = path.to_string();
        self.edit(move |e| write_path_in_edit(e, key, key.old, "Volume", &path))
    }

    fn is_linear_float_image(path: &str, bytes: &[u8]) -> bool {
        if bytes.starts_with(&[0x76, 0x2f, 0x31, 1])
            || bytes.starts_with(b"#?RADIANCE\n")
            || bytes.starts_with(b"#?RGBE\n")
        {
            return true;
        }
        let lower = path.to_ascii_lowercase();
        lower.ends_with(".exr") || lower.ends_with(".hdr")
    }

    pub fn set_image_external_meta(
        &mut self,
        image: Handle,
        path: &str,
        width: u32,
        height: u32,
    ) -> Result<()> {
        let value = self.value(image)?;
        if value.ty() != "Image" {
            return Err(ShimError::invalid(format!(
                "'{}' is {}, not Image",
                value.id_name(),
                value.ty()
            )));
        }
        self.writable(image)?;
        let key = image.key;
        let path = path.to_string();
        self.edit(move |e| {
            write_path_in_edit(e, key, key.old, "Image", &path)?;
            if has_field(e.file, "Image", "source") {
                e.int(key, "source", 1)?;
            }
            if has_field(e.file, "Image", "gen_x") {
                e.int(key, "gen_x", i64::from(width))?;
            }
            if has_field(e.file, "Image", "gen_y") {
                e.int(key, "gen_y", i64::from(height))?;
            }
            if Self::is_linear_float_image(&path, &[]) {
                e.string(key, "colorspace_settings.name", "Linear Rec.709")?;
                if has_field(e.file, "Image", "alpha_mode") {
                    e.int(key, "alpha_mode", 1)?;
                }
            }
            Ok(())
        })
    }

    pub fn set_image_generated_meta(
        &mut self,
        image: Handle,
        width: u32,
        height: u32,
        color: [f32; 4],
        float_buffer: bool,
        alpha: bool,
    ) -> Result<()> {
        let value = self.value(image)?;
        if value.ty() != "Image" {
            return Err(ShimError::invalid(format!(
                "'{}' is {}, not Image",
                value.id_name(),
                value.ty()
            )));
        }
        self.writable(image)?;
        let key = image.key;
        let gen_flag = i64::from(float_buffer);
        let gen_depth = match (float_buffer, alpha) {
            (true, true) => 128,
            (true, false) => 96,
            (false, true) => 32,
            (false, false) => 24,
        };
        self.edit(move |e| {
            if has_field(e.file, "Image", "gen_x") {
                e.int(key, "gen_x", i64::from(width))?;
            }
            if has_field(e.file, "Image", "gen_y") {
                e.int(key, "gen_y", i64::from(height))?;
            }
            if has_field(e.file, "Image", "gen_flag") {
                e.int(key, "gen_flag", gen_flag)?;
            }
            if has_field(e.file, "Image", "gen_depth") {
                e.int(key, "gen_depth", gen_depth)?;
            }
            if has_field(e.file, "Image", "gen_color") {
                e.floats(key, "gen_color", &color)?;
            }
            if float_buffer {
                e.string(key, "colorspace_settings.name", "Linear Rec.709")?;
            }
            if let Ok(img_val) = e.value(key)
                && let Some(tile) = img_val.list("tiles").next()
            {
                let tile_key = Key::data(key.owner, tile.old());
                if has_field(e.file, "ImageTile", "gen_x") {
                    e.int(tile_key, "gen_x", i64::from(width))?;
                }
                if has_field(e.file, "ImageTile", "gen_y") {
                    e.int(tile_key, "gen_y", i64::from(height))?;
                }
                if has_field(e.file, "ImageTile", "gen_flag") {
                    e.int(tile_key, "gen_flag", gen_flag)?;
                }
                if has_field(e.file, "ImageTile", "gen_depth") {
                    e.int(tile_key, "gen_depth", gen_depth)?;
                }
                if has_field(e.file, "ImageTile", "gen_color") {
                    e.floats(tile_key, "gen_color", &color)?;
                }
            }
            Ok(())
        })
    }

    /// Whether `image` stores HDR / floating-point pixel data (generated float
    /// buffer, packed OpenEXR/HDR bytes, or an external `.exr`/`.hdr` file).
    pub fn image_is_float(&self, image: Handle) -> bool {
        let Ok(value) = self.value(image) else {
            return false;
        };
        if value.ty() != "Image" {
            return false;
        }
        if value.int("gen_flag") & 1 != 0 || value.int("gen_depth") >= 96 {
            return true;
        }
        if let Some(tile) = value.list("tiles").next()
            && (tile.int("gen_flag") & 1 != 0 || tile.int("gen_depth") >= 96)
        {
            return true;
        }
        if let Ok(Some(bytes)) = self.image_packed_bytes(image)
            && (bytes.starts_with(&[0x76, 0x2f, 0x31, 0x01])
                || bytes.starts_with(b"#?RADIANCE")
                || bytes.starts_with(b"#?RGBE"))
        {
            return true;
        }
        if let Ok(path) = read_path(value, self.document(), "Image") {
            let lower = path.to_ascii_lowercase();
            if lower.ends_with(".exr") || lower.ends_with(".hdr") {
                return true;
            }
        }
        false
    }

    pub fn image_filepath(&self, image: Handle) -> Result<String> {
        let value = self.value(image)?;
        if value.ty() != "Image" {
            return Err(ShimError::invalid(format!(
                "'{}' is {}, not Image",
                value.id_name(),
                value.ty()
            )));
        }
        read_path(value, self.document(), "Image")
    }

    pub fn set_image_filepath(&mut self, image: Handle, path: &str) -> Result<()> {
        let value = self.value(image)?;
        if value.ty() != "Image" {
            return Err(ShimError::invalid(format!(
                "'{}' is {}, not Image",
                value.id_name(),
                value.ty()
            )));
        }
        self.writable(image)?;
        // A generated image that is given a file becomes a file image;
        // otherwise its path would never be read.
        let generated = value.int("source") == 4;
        let key = image.key;
        let path = path.to_string();
        self.edit(move |e| {
            write_path_in_edit(e, key, key.old, "Image", &path)?;
            if generated && !path.is_empty() {
                e.int(key, "source", 1)?;
            }
            Ok(())
        })
    }

    pub fn image_packed_bytes(&self, image: Handle) -> Result<Option<Vec<u8>>> {
        let value = self.value(image)?;
        if value.ty() != "Image" {
            return Err(ShimError::invalid(format!(
                "'{}' is {}, not Image",
                value.id_name(),
                value.ty()
            )));
        }
        let direct = value.ptr("packedfile");
        if direct != 0
            && let Some(bytes) = read_packed_file(value, direct)?
        {
            return Ok(Some(bytes));
        }
        let mut fallback = None;
        for item in value.list("packedfiles") {
            if item.ty() != "ImagePackedFile" {
                continue;
            }
            let packed_old = item.ptr("packedfile");
            let Some(bytes) = read_packed_file(item, packed_old)? else {
                continue;
            };
            if item.int("view") == 0 && item.int("tile_number") == 1001 {
                return Ok(Some(bytes));
            }
            if fallback.is_none() {
                fallback = Some(bytes);
            }
        }
        Ok(fallback)
    }

    pub fn set_image_packed_bytes(&mut self, image: Handle, bytes: &[u8]) -> Result<()> {
        let value = self.value(image)?;
        if value.ty() != "Image" {
            return Err(ShimError::invalid(format!(
                "'{}' is {}, not Image",
                value.id_name(),
                value.ty()
            )));
        }
        let path_field = field_info(self.document(), "Image", &["filepath", "name"])
            .ok_or_else(|| ShimError::unsupported("Image has no filepath field"))?
            .0;
        let path = value.string(path_field).to_owned();
        self.writable(image)?;
        let key = image.key;
        let bytes = bytes.to_vec();
        self.edit(move |e| set_image_packed_bytes_in(e, key, &bytes, &path))
    }

    pub fn set_image_packed_bytes_for_export(&mut self, image: Handle, bytes: &[u8]) -> Result<()> {
        let value = self.value(image)?;
        if value.ty() != "Image" {
            return Err(ShimError::invalid(format!(
                "'{}' is {}, not Image",
                value.id_name(),
                value.ty()
            )));
        }
        let path_field = field_info(self.document(), "Image", &["filepath", "name"])
            .ok_or_else(|| ShimError::unsupported("Image has no filepath field"))?
            .0;
        let path = value.string(path_field).to_owned();
        let key = image.key;
        let bytes = bytes.to_vec();
        self.edit(move |e| set_image_packed_bytes_in(e, key, &bytes, &path))
    }

    pub fn image_pixels(&self, image: Handle) -> Result<ImagePixels> {
        let value = self.value(image)?;
        if value.ty() != "Image" {
            return Err(ShimError::invalid(format!(
                "'{}' is {}, not Image",
                value.id_name(),
                value.ty()
            )));
        }
        let source = value.int("source");
        let first_tile = value.list("tiles").next();
        let tile_x = first_tile.map_or(0, |t| t.int("gen_x"));
        let tile_y = first_tile.map_or(0, |t| t.int("gen_y"));
        let use_tile = tile_x > 0 && tile_y > 0;
        let gen_x = if use_tile { tile_x } else { value.int("gen_x") };
        let gen_y = if use_tile { tile_y } else { value.int("gen_y") };
        let gen_color = if use_tile {
            first_tile
                .and_then(|t| t.field("gen_color").map(|_| t.floats::<4>("gen_color")))
                .unwrap_or_else(|| value.floats::<4>("gen_color"))
        } else {
            value.floats::<4>("gen_color")
        };
        let path = field_info(self.document(), "Image", &["filepath", "name"])
            .map(|(field, _, _)| value.string(field).to_owned())
            .unwrap_or_default();
        let name = value.id_name().to_owned();
        if let Some(bytes) = self.image_packed_bytes(image)? {
            return decode_image_pixels(&bytes);
        }
        if source == 4 && gen_x > 0 && gen_y > 0 {
            let width = u32::try_from(gen_x)
                .map_err(|_| ShimError::range("generated image width out of range"))?;
            let height = u32::try_from(gen_y)
                .map_err(|_| ShimError::range("generated image height out of range"))?;
            let components = rgba_len(width, height)?;
            let mut rgba = vec![0f32; components];
            for pixel in rgba.as_chunks_mut::<4>().0 {
                pixel.copy_from_slice(&gen_color);
            }
            return ImagePixels::new(width, height, rgba);
        }
        if !path.is_empty()
            && let Some(file) = resolve_document_image(&self.doc.path, &path)?
        {
            let bytes = std::fs::read(file)?;
            return decode_image_pixels(&bytes);
        }
        Err(ShimError::missing(format!(
            "Image '{name}' has no packed or readable pixels"
        )))
    }

    pub fn set_image_pixels(&mut self, image: Handle, pixels: &ImagePixels) -> Result<()> {
        self.set_image_pixels_as(image, pixels, "PNG")
    }

    pub fn set_image_pixels_as(
        &mut self,
        image: Handle,
        pixels: &ImagePixels,
        format: &str,
    ) -> Result<()> {
        let bytes = encode_image_pixels(format, pixels)?;
        self.set_image_packed_bytes(image, &bytes)
    }

    pub fn create_packed_image(
        &mut self,
        name: &str,
        filepath: &str,
        bytes: &[u8],
    ) -> Result<Handle> {
        self.transaction(|engine| {
            let handle = engine.create(Kind::Image, name)?;
            if !filepath.is_empty() {
                engine.set_image_filepath(handle, filepath)?;
            }
            engine.set_image_packed_bytes(handle, bytes)?;
            if Self::is_linear_float_image(filepath, bytes)
                || Self::is_linear_float_image(name, bytes)
            {
                let key = handle.key;
                engine.edit(move |e| {
                    e.string(key, "colorspace_settings.name", "Linear Rec.709")?;
                    if has_field(e.file, "Image", "alpha_mode") {
                        e.int(key, "alpha_mode", 1)?;
                    }
                    Ok(())
                })?;
            }
            Ok(handle)
        })
    }

    /// Native image.save adapter: find the Image by name, decode its pixels and
    /// write them in the requested Blender file_format. The Image is unchanged.
    pub fn image_save(&self, image: &str, path: &Path, file_format: &str) -> Result<()> {
        if path.as_os_str().is_empty() {
            return Err(ShimError::invalid("image save path is empty"));
        }
        if path.is_dir() {
            return Err(ShimError::invalid(format!(
                "image save path is a directory: {}",
                path.display()
            )));
        }
        let format = if file_format.trim().is_empty() {
            image_save_format_from_path(path).ok_or_else(|| {
                ShimError::invalid(format!(
                    "cannot tell image format from '{}'",
                    path.display()
                ))
            })?
        } else {
            file_format
        };
        let handle = self
            .find(Kind::Image, image)
            .map_err(|_| ShimError::missing(format!("Image '{image}' not found")))?;
        let pixels = self.image_pixels(handle)?;
        let bytes = encode_image_pixels(format, &pixels)?;
        std::fs::write(path, bytes)?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::super::ResetSpec;
    use super::*;
    use image::{ImageFormat, Rgba, RgbaImage};

    fn png_bytes(image: &RgbaImage) -> Vec<u8> {
        let mut out = Cursor::new(Vec::new());
        image.write_to(&mut out, ImageFormat::Png).unwrap();
        out.into_inner()
    }

    fn assert_pixels_close(a: &ImagePixels, b: &ImagePixels, tolerance: f32) {
        assert_eq!((a.width, a.height), (b.width, b.height));
        assert_eq!(a.rgba.len(), b.rgba.len());
        for (left, right) in a.rgba.iter().zip(&b.rgba) {
            assert!(
                (left - right).abs() <= tolerance,
                "pixel mismatch: {left} vs {right}"
            );
        }
    }

    #[test]
    fn text_lines_roundtrip_and_filepath_on_real_sdna() -> Result<()> {
        let mut engine = NativeEngine::new()?;
        let dna = engine.document().dna();
        let text_sdna = dna
            .find("Text")
            .ok_or_else(|| ShimError::missing("real SDNA has no Text struct"))?;
        assert!(dna.find("TextLine").is_some());
        assert!(dna.field(text_sdna, "lines").is_some());

        let text = engine.create(Kind::Text, "Script")?;
        engine.set_text_lines(text, &["first", "second", ""])?;
        assert_eq!(engine.text_lines(text)?, vec!["first", "second", ""]);
        assert_eq!(engine.text_string(text)?, "first\nsecond\n");

        // Replacing with fewer lines must unlink and delete the old TextLines.
        engine.set_text_lines(text, &["one"])?;
        assert_eq!(engine.text_lines(text)?, vec!["one"]);

        engine.set_text_string(text, "alpha\nbeta")?;
        assert_eq!(engine.text_lines(text)?, vec!["alpha", "beta"]);
        engine.set_text_string(text, "")?;
        assert_eq!(engine.text_lines(text)?, vec![""]);

        engine.set_text_filepath(text, "//scripts/note.py")?;
        assert_eq!(engine.text_filepath(text)?, "//scripts/note.py");
        engine.set_text_filepath(text, "")?;
        assert_eq!(engine.text_filepath(text)?, "");
        assert!(engine.set_text_lines(text, &["bad\nline"]).is_err());
        Ok(())
    }

    #[test]
    fn packed_image_bytes_and_filepath_roundtrip() -> Result<()> {
        let mut engine = NativeEngine::new()?;
        let dna = engine.document().dna();
        let image_sdna = dna
            .find("Image")
            .ok_or_else(|| ShimError::missing("real SDNA has no Image struct"))?;
        assert!(dna.field(image_sdna, "packedfiles").is_some());
        assert!(dna.find("ImagePackedFile").is_some());
        assert!(dna.find("PackedFile").is_some());

        let image = engine.create(Kind::Image, "Packed")?;
        engine.set_image_filepath(image, "//tex/packed.png")?;
        assert_eq!(engine.image_filepath(image)?, "//tex/packed.png");
        assert!(engine.image_packed_bytes(image)?.is_none());

        let first =
            RgbaImage::from_fn(3, 2, |x, y| Rgba([(x * 40) as u8, (y * 70) as u8, 33, 255]));
        let bytes = png_bytes(&first);
        engine.set_image_packed_bytes(image, &bytes)?;
        assert_eq!(
            engine.image_packed_bytes(image)?.as_deref(),
            Some(bytes.as_slice())
        );

        let parsed: Vec<_> = engine.document().images().collect();
        let parsed_image = parsed
            .iter()
            .find(|item| item.name == "Packed")
            .ok_or_else(|| ShimError::missing("packed image not indexed"))?;
        assert_eq!(parsed_image.filepath(), "//tex/packed.png");
        assert_eq!(
            parsed_image.packed_bytes(engine.document()),
            Some(bytes.as_slice())
        );
        assert_eq!(parsed_image.packed_files.len(), 1);
        assert_eq!(parsed_image.packed_files[0].tile_number, 1001);
        assert_eq!(parsed_image.packed_files[0].filepath(), "//tex/packed.png");

        let second = RgbaImage::from_pixel(2, 2, Rgba([9, 18, 27, 255]));
        let bytes2 = png_bytes(&second);
        engine.set_image_packed_bytes(image, &bytes2)?;
        assert_eq!(
            engine.image_packed_bytes(image)?.as_deref(),
            Some(bytes2.as_slice())
        );
        let parsed: Vec<_> = engine.document().images().collect();
        let parsed_image = parsed
            .iter()
            .find(|item| item.name == "Packed")
            .ok_or_else(|| ShimError::missing("replaced image not indexed"))?;
        assert_eq!(parsed_image.packed_files.len(), 1);
        assert_eq!(
            parsed_image.packed_bytes(engine.document()),
            Some(bytes2.as_slice())
        );
        Ok(())
    }

    #[test]
    fn pixel_decode_encode_and_image_save_roundtrip() -> Result<()> {
        let mut engine = NativeEngine::new()?;
        let image = engine.create(Kind::Image, "Pixels")?;
        engine.set_image_filepath(image, "//pixels.png")?;
        let source = ImagePixels::new(
            2,
            2,
            vec![
                1., 0., 0., 1., 0., 1., 0., 1., 0., 0., 1., 1., 1., 1., 1., 1.,
            ],
        )?;
        engine.set_image_pixels(image, &source)?;
        let packed = engine
            .image_packed_bytes(image)?
            .ok_or_else(|| ShimError::missing("packed pixels"))?;
        let decoded = decode_image_pixels(&packed)?;
        assert_pixels_close(&decoded, &source, 1. / 255.);

        let saved_png = encode_image_pixels("PNG", &decoded)?;
        let decoded_png = decode_image_pixels(&saved_png)?;
        assert_pixels_close(&decoded_png, &decoded, 1e-6);

        let saved_exr = encode_image_pixels("OPEN_EXR", &decoded)?;
        let decoded_exr = decode_image_pixels(&saved_exr)?;
        assert_pixels_close(&decoded_exr, &decoded, 1e-3);

        let dir = tempfile::tempdir()?;
        let out = dir.path().join("out.png");
        engine.image_save("Pixels", &out, "PNG")?;
        let saved = decode_image_pixels(&std::fs::read(&out)?)?;
        assert_pixels_close(&saved, &decoded, 1e-6);
        assert_eq!(image_save_format_from_path(&out), Some("PNG"));
        assert!(engine.image_save("Missing", &out, "PNG").is_err());
        Ok(())
    }

    #[test]
    fn packed_image_sets_file_source_and_generated_source_is_four() -> Result<()> {
        let mut engine = NativeEngine::new()?;
        let rgb = RgbaImage::from_pixel(2, 2, Rgba([10, 20, 30, 255]));
        let image = engine.create_packed_image("Tex", "//tex.png", &png_bytes(&rgb))?;
        assert_eq!(engine.value(image)?.int("source"), 1);

        let generated = engine.create(Kind::Image, "Gen")?;
        let key = generated.key;
        engine.edit(|e| {
            e.int(key, "source", 4)?;
            e.int(key, "gen_x", 2)?;
            e.int(key, "gen_y", 2)?;
            e.floats(key, "gen_color", &[1.0, 0.0, 0.0, 1.0])?;
            Ok(())
        })?;
        let pixels = engine.image_pixels(generated)?;
        assert_eq!((pixels.width, pixels.height), (2, 2));
        assert_eq!(&pixels.rgba[..4], &[1.0, 0.0, 0.0, 1.0]);

        let movie = engine.create(Kind::Image, "Movie")?;
        engine.set_image_filepath(movie, "//movie.mov")?;
        assert!(engine.image_pixels(movie).is_err());
        Ok(())
    }

    #[test]
    fn image_pixels_resolves_document_relative_paths_and_confines_them() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let tex = dir.path().join("tex");
        std::fs::create_dir_all(&tex)?;
        let rgb = RgbaImage::from_pixel(2, 3, Rgba([7, 8, 9, 255]));
        let png = png_bytes(&rgb);
        std::fs::write(tex.join("albedo.png"), &png)?;

        let mut engine = NativeEngine::from_bytes(
            &ResetSpec {
                factory: true,
                ..Default::default()
            }
            .encode()?,
        )?;
        let relative = engine.create(Kind::Image, "Albedo")?;
        engine.set_image_filepath(relative, "//tex/albedo.png")?;
        let blend = dir.path().join("scene.blend");
        engine.file_save(&blend, false, false)?;

        let opened = NativeEngine::open(&blend)?;
        let relative = opened.find(Kind::Image, "Albedo")?;
        let pixels = opened.image_pixels(relative)?;
        assert_eq!((pixels.width, pixels.height), (2, 3));

        let outside_dir = tempfile::tempdir()?;
        let outside_png = outside_dir.path().join("albedo.png");
        std::fs::write(&outside_png, &png)?;
        let mut engine = NativeEngine::from_bytes(
            &ResetSpec {
                factory: true,
                ..Default::default()
            }
            .encode()?,
        )?;
        let outside = engine.create(Kind::Image, "Outside")?;
        engine.set_image_filepath(outside, outside_png.to_str().unwrap())?;
        let blend = dir.path().join("outside.blend");
        engine.file_save(&blend, false, false)?;
        let opened = NativeEngine::open(&blend)?;
        let outside = opened.find(Kind::Image, "Outside")?;
        assert!(opened.image_pixels(outside).is_err());
        Ok(())
    }

    #[test]
    fn create_text_and_packed_image_roll_back_on_error() -> Result<()> {
        let mut engine = NativeEngine::new()?;
        let before = engine.checkpoint();
        assert!(engine.create_text("BadText", "a\0b").is_err());
        assert!(!engine.diff(&before).authored_changed);
        assert!(engine.find(Kind::Text, "BadText").is_err());

        let before = engine.checkpoint();
        let rgb = RgbaImage::from_pixel(1, 1, Rgba([1, 2, 3, 255]));
        assert!(
            engine
                .create_packed_image("BadImage", "a\0b", &png_bytes(&rgb))
                .is_err()
        );
        assert!(!engine.diff(&before).authored_changed);
        assert!(engine.find(Kind::Image, "BadImage").is_err());
        Ok(())
    }
}
