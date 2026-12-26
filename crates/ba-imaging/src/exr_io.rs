//! OpenEXR encoding with full Blender 5.3 parity: 16-bit half (`HALF`) and
//! 32-bit float (`FLOAT`), `BW`/`RGB`/`RGBA` channel modes, OpenEXR compression
//! codecs (`NONE`, `RLE`, `ZIPS`, `ZIP`, `PIZ`, `PXR24`, `B44`, `B44A`, `DWAA`,
//! `DWAB`), uncropped render-border `dataWindow` within full-canvas
//! `displayWindow`, and multilayer AOV passes.
use crate::{ImageStats, PngChannels, compute_image_stats_from_pixels, compute_image_stats_from_rgb8};
use exr::meta::attribute::Chromaticities;
use exr::prelude::{
    AnyChannel, AnyChannels, AttributeValue, Compression, Encoding, FlatSamples,
    Image, ImageAttributes, IntegerBounds, Layer, LayerAttributes, MetaData, ReadChannels,
    ReadLayers, SampleType, SmallVec, Text, Vec2, WritableImage, f16,
};
use std::io::Cursor;

/// OpenEXR file magic bytes (`0x76, 0x2f, 0x31, 0x01`).
pub const EXR_MAGIC: [u8; 4] = [0x76, 0x2f, 0x31, 0x01];

/// Standard OpenEXR / Color Interop Forum attribute identifying the color space.
pub const COLOR_INTEROP_ID_ATTR: &str = "colorInteropID";

/// Color Interop Forum identifier for scene-linear ITU-R BT.709 / D65.
pub const LIN_REC709_SCENE: &str = "lin_rec709_scene";

/// Standard ITU-R BT.709 primaries with D65 white point.
pub fn rec709_chromaticities() -> Chromaticities {
    Chromaticities {
        red: Vec2(0.64, 0.33),
        green: Vec2(0.30, 0.60),
        blue: Vec2(0.15, 0.06),
        white: Vec2(0.3127, 0.3290),
    }
}

fn scene_linear_image_attributes(disp_w: u32, disp_h: u32) -> ImageAttributes {
    let mut img_attrs = ImageAttributes::new(IntegerBounds::from_dimensions((
        disp_w as usize,
        disp_h as usize,
    )));
    img_attrs.pixel_aspect = 1.0;
    img_attrs.chromaticities = Some(rec709_chromaticities());
    img_attrs
}

fn tag_scene_linear_layer(attrs: &mut LayerAttributes) {
    attrs.other.insert(
        Text::from(COLOR_INTEROP_ID_ATTR),
        AttributeValue::Text(Text::from(LIN_REC709_SCENE)),
    );
}

/// True when a multilayer pass represents scene-linear color rather than a
/// non-color utility/data AOV (depth, normal, alpha, matte, cryptomatte, etc.).
fn is_scene_linear_color_pass(pass: &ExrPass<'_>) -> bool {
    let has_color_channel = pass
        .channels
        .iter()
        .any(|(name, _)| matches!(*name, "R" | "G" | "B" | "Y"));
    if !has_color_channel {
        return false;
    }
    let leaf = pass
        .name
        .rsplit('.')
        .next()
        .unwrap_or(pass.name)
        .to_ascii_lowercase();
    !(matches!(
        leaf.as_str(),
        "depth"
            | "z"
            | "normal"
            | "position"
            | "uv"
            | "vector"
            | "motion"
            | "mist"
            | "alpha"
            | "transmittance"
            | "holdout"
            | "matte"
            | "indexob"
            | "indexma"
            | "object_index"
            | "material_index"
    ) || leaf.starts_with("crypto"))
}

/// Sample precision written to an OpenEXR file.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExrDepth {
    /// 16-bit IEEE 754 half-precision float (`HALF`).
    Half,
    /// 32-bit IEEE 754 single-precision float (`FLOAT`).
    Float,
}

impl ExrDepth {
    pub fn from_color_depth(depth: &str) -> Self {
        if depth == "16" {
            Self::Half
        } else {
            Self::Float
        }
    }
}

/// Channel layout for single-layer `OPEN_EXR` output.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExrChannels {
    /// Single luminance channel (`Y`).
    Grey,
    /// Three colour channels (`R`, `G`, `B`).
    Rgb,
    /// Four channels (`R`, `G`, `B`, `A`).
    Rgba,
}

impl ExrChannels {
    pub fn from_color_mode(mode: &str) -> Self {
        match mode {
            "BW" => Self::Grey,
            "RGB" => Self::Rgb,
            _ => Self::Rgba,
        }
    }
}

/// OpenEXR compression codec matching Blender 5.3's `image_settings.exr_codec`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExrCodec {
    None,
    Rle,
    Zips,
    Zip,
    Piz,
    Pxr24,
    B44,
    B44a,
    Dwaa,
    Dwab,
}

impl ExrCodec {
    pub fn parse(name: &str) -> Result<Self, String> {
        match name.trim().to_ascii_uppercase().as_str() {
            "" | "ZIP" => Ok(Self::Zip),
            "NONE" => Ok(Self::None),
            "RLE" => Ok(Self::Rle),
            "ZIPS" => Ok(Self::Zips),
            "PIZ" => Ok(Self::Piz),
            "PXR24" => Ok(Self::Pxr24),
            "B44" => Ok(Self::B44),
            "B44A" => Ok(Self::B44a),
            "DWAA" => Ok(Self::Dwaa),
            "DWAB" => Ok(Self::Dwab),
            other => Err(format!("Unsupported OpenEXR codec '{other}'")),
        }
    }

    pub fn to_exr_compression(self) -> Compression {
        match self {
            Self::None => Compression::Uncompressed,
            Self::Rle => Compression::RLE,
            Self::Zips => Compression::ZIP1,
            Self::Zip => Compression::ZIP16,
            Self::Piz => Compression::PIZ,
            Self::Pxr24 => Compression::PXR24,
            Self::B44 => Compression::B44,
            Self::B44a => Compression::B44A,
            Self::Dwaa => Compression::DWAA(None),
            Self::Dwab => Compression::DWAB(None),
        }
    }
}

/// Display and data window geometry in top-left file pixel coordinates.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ExrWindow {
    /// Full canvas `[width, height]` (`displayWindow` is `[0, 0]..[w-1, h-1]`).
    pub display_size: [u32; 2],
    /// Top-left origin `[x, y]` of the stored pixel rectangle (`dataWindow.min`).
    pub data_origin: [i32; 2],
    /// Dimensions `[width, height]` of the stored pixel rectangle.
    pub data_size: [u32; 2],
}

impl ExrWindow {
    /// Full-frame window where `displayWindow == dataWindow`.
    pub fn full(width: u32, height: u32) -> Self {
        Self {
            display_size: [width, height],
            data_origin: [0, 0],
            data_size: [width, height],
        }
    }
}

/// Encoding options for single-layer or multilayer OpenEXR output.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ExrOptions {
    pub depth: ExrDepth,
    pub channels: ExrChannels,
    pub codec: ExrCodec,
    pub window: ExrWindow,
}

/// One named AOV/render pass for multilayer OpenEXR output.
#[derive(Debug, Clone)]
pub struct ExrPass<'a> {
    /// Layer/pass name (e.g. `"ViewLayer.Combined"`, `"ViewLayer.Depth"`, `"Normal"`).
    pub name: &'a str,
    /// Named scalar channel slices `(channel_name, values)` where each slice
    /// has length `data_size[0] * data_size[1]` in row-major top-down order.
    pub channels: Vec<(&'a str, Vec<f32>)>,
}

fn make_channel(name: &str, values: Vec<f32>, depth: ExrDepth) -> AnyChannel<FlatSamples> {
    let samples = match depth {
        ExrDepth::Half => FlatSamples::F16(values.into_iter().map(f16::from_f32).collect()),
        ExrDepth::Float => FlatSamples::F32(values),
    };
    AnyChannel::new(Text::from(name), samples)
}

fn encoding_for(codec: ExrCodec) -> Encoding {
    Encoding {
        compression: codec.to_exr_compression(),
        ..Encoding::FAST_LOSSLESS
    }
}

fn validate_linear_rgba(linear_rgba: &[[f32; 4]], window: ExrWindow) -> Result<(), String> {
    let [dw, dh] = window.data_size;
    let [disp_w, disp_h] = window.display_size;
    if dw == 0 || dh == 0 || disp_w == 0 || disp_h == 0 {
        return Err("EXR dimensions must be non-zero".to_owned());
    }
    let expected = (dw as usize)
        .checked_mul(dh as usize)
        .ok_or_else(|| "EXR pixel count overflow".to_owned())?;
    if linear_rgba.len() != expected {
        return Err(format!(
            "EXR linear buffer has {} pixels for a {dw}x{dh} dataWindow",
            linear_rgba.len()
        ));
    }
    Ok(())
}

fn write_single_layer_exr(
    chans: SmallVec<[AnyChannel<FlatSamples>; 4]>,
    codec: ExrCodec,
    window: ExrWindow,
) -> Result<Vec<u8>, String> {
    let [dw, dh] = window.data_size;
    let [disp_w, disp_h] = window.display_size;
    let mut layer_attrs = LayerAttributes {
        layer_position: Vec2(window.data_origin[0], window.data_origin[1]),
        ..LayerAttributes::default()
    };
    tag_scene_linear_layer(&mut layer_attrs);
    let layer = Layer::new(
        (dw as usize, dh as usize),
        layer_attrs,
        encoding_for(codec),
        AnyChannels::sort(chans),
    );
    let img_attrs = scene_linear_image_attributes(disp_w, disp_h);
    let image = Image {
        attributes: img_attrs,
        layer_data: layer,
    };
    let mut buf = Cursor::new(Vec::new());
    image
        .write()
        .to_buffered(&mut buf)
        .map_err(|e| format!("EXR encode failed: {e}"))?;
    Ok(buf.into_inner())
}

/// Encode a single-layer OpenEXR from row-major top-down scene-linear RGBA
/// pixels covering `options.window.data_size`.
pub fn encode_exr_single(
    linear_rgba: &[[f32; 4]],
    options: ExrOptions,
) -> Result<Vec<u8>, String> {
    validate_linear_rgba(linear_rgba, options.window)?;
    let mut chans: SmallVec<[AnyChannel<FlatSamples>; 4]> = SmallVec::new();
    match options.channels {
        ExrChannels::Grey => {
            let y: Vec<f32> = linear_rgba
                .iter()
                .map(|p| 0.2126 * p[0] + 0.7152 * p[1] + 0.0722 * p[2])
                .collect();
            chans.push(make_channel("Y", y, options.depth));
        }
        ExrChannels::Rgb => {
            // OpenEXR stores channels sorted alphabetically by name (B, G, R).
            let b: Vec<f32> = linear_rgba.iter().map(|p| p[2]).collect();
            let g: Vec<f32> = linear_rgba.iter().map(|p| p[1]).collect();
            let r: Vec<f32> = linear_rgba.iter().map(|p| p[0]).collect();
            chans.push(make_channel("B", b, options.depth));
            chans.push(make_channel("G", g, options.depth));
            chans.push(make_channel("R", r, options.depth));
        }
        ExrChannels::Rgba => {
            // OpenEXR stores channels sorted alphabetically by name (A, B, G, R).
            let a: Vec<f32> = linear_rgba.iter().map(|p| p[3]).collect();
            let b: Vec<f32> = linear_rgba.iter().map(|p| p[2]).collect();
            let g: Vec<f32> = linear_rgba.iter().map(|p| p[1]).collect();
            let r: Vec<f32> = linear_rgba.iter().map(|p| p[0]).collect();
            chans.push(make_channel("A", a, options.depth));
            chans.push(make_channel("B", b, options.depth));
            chans.push(make_channel("G", g, options.depth));
            chans.push(make_channel("R", r, options.depth));
        }
    }
    write_single_layer_exr(chans, options.codec, options.window)
}

/// Encode a single-layer OpenEXR with `beauty.{A,B,G,R}` channels from
/// row-major top-down scene-linear RGBA pixels covering `window.data_size`.
pub fn encode_exr_beauty(
    linear_rgba: &[[f32; 4]],
    depth: ExrDepth,
    codec: ExrCodec,
    window: ExrWindow,
) -> Result<Vec<u8>, String> {
    validate_linear_rgba(linear_rgba, window)?;
    let mut chans: SmallVec<[AnyChannel<FlatSamples>; 4]> = SmallVec::new();
    let a: Vec<f32> = linear_rgba.iter().map(|p| p[3]).collect();
    let b: Vec<f32> = linear_rgba.iter().map(|p| p[2]).collect();
    let g: Vec<f32> = linear_rgba.iter().map(|p| p[1]).collect();
    let r: Vec<f32> = linear_rgba.iter().map(|p| p[0]).collect();
    chans.push(make_channel("beauty.A", a, depth));
    chans.push(make_channel("beauty.B", b, depth));
    chans.push(make_channel("beauty.G", g, depth));
    chans.push(make_channel("beauty.R", r, depth));
    write_single_layer_exr(chans, codec, window)
}

/// Encode a multilayer OpenEXR containing one or more named AOV / render pass
/// layers (e.g. `ViewLayer.Combined`, `ViewLayer.Depth`, `ViewLayer.Normal`).
pub fn encode_exr_multilayer(
    passes: &[ExrPass<'_>],
    depth: ExrDepth,
    codec: ExrCodec,
    window: ExrWindow,
) -> Result<Vec<u8>, String> {
    let [dw, dh] = window.data_size;
    let [disp_w, disp_h] = window.display_size;
    if dw == 0 || dh == 0 || disp_w == 0 || disp_h == 0 {
        return Err("EXR dimensions must be non-zero".to_owned());
    }
    if passes.is_empty() {
        return Err("Multilayer EXR requires at least one pass".to_owned());
    }
    let expected = (dw as usize)
        .checked_mul(dh as usize)
        .ok_or_else(|| "EXR pixel count overflow".to_owned())?;
    let mut layers: Vec<Layer<AnyChannels<FlatSamples>>> = Vec::new();
    for pass in passes {
        if pass.channels.is_empty() {
            return Err(format!("EXR pass '{}' has no channels", pass.name));
        }
        let mut chans: SmallVec<[AnyChannel<FlatSamples>; 4]> = SmallVec::new();
        for (ch_name, values) in &pass.channels {
            if values.len() != expected {
                return Err(format!(
                    "EXR pass '{}.{}' has {} samples for {dw}x{dh}",
                    pass.name,
                    ch_name,
                    values.len()
                ));
            }
            chans.push(make_channel(ch_name, values.clone(), depth));
        }
        let mut attrs = LayerAttributes::named(Text::from(pass.name));
        attrs.layer_position = Vec2(window.data_origin[0], window.data_origin[1]);
        if is_scene_linear_color_pass(pass) {
            tag_scene_linear_layer(&mut attrs);
        }
        layers.push(Layer::new(
            (dw as usize, dh as usize),
            attrs,
            encoding_for(codec),
            AnyChannels::sort(chans),
        ));
    }
    let img_attrs = scene_linear_image_attributes(disp_w, disp_h);
    let image = Image::from_layers(img_attrs, layers);
    let mut buf = Cursor::new(Vec::new());
    image
        .write()
        .to_buffered(&mut buf)
        .map_err(|e| format!("Multilayer EXR encode failed: {e}"))?;
    Ok(buf.into_inner())
}

/// Summary produced after fully validating and decoding an OpenEXR buffer.
#[derive(Debug, Clone, PartialEq)]
pub struct VerifiedExr {
    pub display_size: [u32; 2],
    /// 16 when every channel is `HALF`, 32 when any channel is `FLOAT` or `UINT`.
    pub depth: u8,
    /// True when the primary (Combined/first) layer carries an `A` channel.
    pub alpha: bool,
    /// Layer names in header order (empty string for an unnamed single-part layer).
    pub layers: Vec<String>,
    /// True when the file is multi-part, has a named layer, or contains dotted `layer.channel` names.
    pub has_named_layers: bool,
    /// Total channel count across all layers.
    pub channel_count: usize,
    /// Luminance statistics computed from the primary layer's color channels.
    pub stats: ImageStats,
}

fn linear_to_srgb_u8(v: f32) -> u8 {
    if !v.is_finite() || v <= 0.0 {
        return 0;
    }
    let c = v.min(1.0);
    let s = if c <= 0.003_130_8 {
        12.92 * c
    } else {
        1.055 * c.powf(1.0 / 2.4) - 0.055
    };
    (s.clamp(0.0, 1.0) * 255.0).round() as u8
}

/// Strictly validate and fully decode an OpenEXR image from memory.
///
/// Checks the OpenEXR magic and version, parses every header (rejecting deep
/// data, empty channel lists, zero dimensions, and mismatched `displayWindow`),
/// decodes every scanline/tile of every layer and channel (so any truncated or
/// corrupted chunk fails), streams canonical metadata and decoded sample bits
/// into `on_pixel_bytes`, and returns summary metadata and `ImageStats`.
pub fn verify_exr(
    data: &[u8],
    expected_size: Option<[u32; 2]>,
    mut on_pixel_bytes: impl FnMut(&[u8]),
) -> Result<VerifiedExr, String> {
    if data.len() < 8 || !data.starts_with(&EXR_MAGIC) {
        return Err("empty or invalid EXR".to_owned());
    }
    if data[4] != 2 {
        return Err(format!("unsupported EXR version {}", data[4]));
    }
    let meta = MetaData::read_from_buffered(Cursor::new(data), true)
        .map_err(|e| format!("invalid EXR header: {e}"))?;
    if meta.headers.is_empty() {
        return Err("EXR contains no headers".to_owned());
    }
    let first_disp = meta.headers[0].shared_attributes.display_window;
    let disp_w = u32::try_from(first_disp.size.x())
        .map_err(|_| "EXR display width overflow".to_owned())?;
    let disp_h = u32::try_from(first_disp.size.y())
        .map_err(|_| "EXR display height overflow".to_owned())?;
    if disp_w == 0 || disp_h == 0 {
        return Err("EXR display dimensions must be non-zero".to_owned());
    }
    if let Some([ew, eh]) = expected_size
        && (disp_w != ew || disp_h != eh)
    {
        return Err(format!(
            "expected EXR dimensions {ew}x{eh}, got {disp_w}x{disp_h}"
        ));
    }
    let mut depth = 16u8;
    let mut channel_count = 0usize;
    let mut has_named_layers = meta.headers.len() > 1;
    let mut total_uncompressed: usize = 0;
    for (idx, hdr) in meta.headers.iter().enumerate() {
        if hdr.deep {
            return Err(format!("deep EXR layer {idx} is not supported"));
        }
        let disp = hdr.shared_attributes.display_window;
        if disp.size != first_disp.size || disp.position != first_disp.position {
            return Err(format!("EXR layer {idx} displayWindow mismatch"));
        }
        let dw = hdr.data_window();
        if dw.size.x() == 0 || dw.size.y() == 0 {
            return Err(format!("EXR layer {idx} has empty dataWindow"));
        }
        if hdr.channels.list.is_empty() {
            return Err(format!("EXR layer {idx} has no channels"));
        }
        if hdr
            .own_attributes
            .layer_name
            .as_ref()
            .is_some_and(|n| !n.as_slice().is_empty())
        {
            has_named_layers = true;
        }
        let px = dw
            .size
            .x()
            .checked_mul(dw.size.y())
            .ok_or_else(|| format!("EXR layer {idx} pixel count overflow"))?;
        for ch in &hdr.channels.list {
            if ch.name.to_string().contains('.') {
                has_named_layers = true;
            }
            let bpp = match ch.sample_type {
                SampleType::F16 => 2usize,
                SampleType::F32 | SampleType::U32 => {
                    depth = 32;
                    4usize
                }
            };
            let ch_bytes = px
                .checked_mul(bpp)
                .ok_or_else(|| format!("EXR layer {idx} channel size overflow"))?;
            total_uncompressed = total_uncompressed
                .checked_add(ch_bytes)
                .ok_or_else(|| "EXR total uncompressed size overflow".to_owned())?;
            channel_count += 1;
        }
    }
    let _ = total_uncompressed;

    // Decode every layer and every channel in pedantic mode so truncated or
    // corrupted chunks are always rejected.
    let image = exr::prelude::read()
        .no_deep_data()
        .largest_resolution_level()
        .all_channels()
        .all_layers()
        .all_attributes()
        .pedantic()
        .from_buffered(Cursor::new(data))
        .map_err(|e| format!("EXR decode failed: {e}"))?;

    if image.layer_data.len() != meta.headers.len() {
        return Err("EXR decoded layer count mismatch".to_owned());
    }

    // Stream canonical header color provenance + decoded samples for pixel hashing.
    on_pixel_bytes(&disp_w.to_le_bytes());
    on_pixel_bytes(&disp_h.to_le_bytes());
    if let Some(c) = &image.attributes.chromaticities {
        on_pixel_bytes(&[1]);
        for v in [
            c.red.x(),
            c.red.y(),
            c.green.x(),
            c.green.y(),
            c.blue.x(),
            c.blue.y(),
            c.white.x(),
            c.white.y(),
        ] {
            on_pixel_bytes(&v.to_le_bytes());
        }
    } else {
        on_pixel_bytes(&[0]);
    }
    on_pixel_bytes(&(image.layer_data.len() as u32).to_le_bytes());
    let mut layers = Vec::with_capacity(image.layer_data.len());
    for layer in &image.layer_data {
        let name = layer
            .attributes
            .layer_name
            .as_ref()
            .map(ToString::to_string)
            .unwrap_or_default();
        on_pixel_bytes(&(name.len() as u32).to_le_bytes());
        on_pixel_bytes(name.as_bytes());
        let pos = layer.attributes.layer_position;
        on_pixel_bytes(&pos.x().to_le_bytes());
        on_pixel_bytes(&pos.y().to_le_bytes());
        on_pixel_bytes(&(layer.size.x() as u32).to_le_bytes());
        on_pixel_bytes(&(layer.size.y() as u32).to_le_bytes());
        if let Some(AttributeValue::Text(cid)) =
            layer.attributes.other.get(&Text::from(COLOR_INTEROP_ID_ATTR))
        {
            let s = cid.as_slice();
            on_pixel_bytes(&[1]);
            on_pixel_bytes(&(s.len() as u32).to_le_bytes());
            on_pixel_bytes(s);
        } else {
            on_pixel_bytes(&[0]);
        }
        let expected_px = layer.size.x() * layer.size.y();
        on_pixel_bytes(&(layer.channel_data.list.len() as u32).to_le_bytes());
        for ch in &layer.channel_data.list {
            let cname = ch.name.as_slice();
            on_pixel_bytes(&(cname.len() as u32).to_le_bytes());
            on_pixel_bytes(cname);
            match &ch.sample_data {
                FlatSamples::F16(vals) => {
                    if vals.len() != expected_px {
                        return Err(format!("EXR channel '{}' sample count mismatch", ch.name));
                    }
                    on_pixel_bytes(&[0]);
                    let mut chunk = Vec::with_capacity(vals.len().min(4096) * 2);
                    for slice in vals.chunks(4096) {
                        chunk.clear();
                        for v in slice {
                            chunk.extend_from_slice(&v.to_le_bytes());
                        }
                        on_pixel_bytes(&chunk);
                    }
                }
                FlatSamples::F32(vals) => {
                    if vals.len() != expected_px {
                        return Err(format!("EXR channel '{}' sample count mismatch", ch.name));
                    }
                    on_pixel_bytes(&[1]);
                    let mut chunk = Vec::with_capacity(vals.len().min(4096) * 4);
                    for slice in vals.chunks(4096) {
                        chunk.clear();
                        for v in slice {
                            chunk.extend_from_slice(&v.to_le_bytes());
                        }
                        on_pixel_bytes(&chunk);
                    }
                }
                FlatSamples::U32(vals) => {
                    if vals.len() != expected_px {
                        return Err(format!("EXR channel '{}' sample count mismatch", ch.name));
                    }
                    on_pixel_bytes(&[2]);
                    let mut chunk = Vec::with_capacity(vals.len().min(4096) * 4);
                    for slice in vals.chunks(4096) {
                        chunk.clear();
                        for v in slice {
                            chunk.extend_from_slice(&v.to_le_bytes());
                        }
                        on_pixel_bytes(&chunk);
                    }
                }
            }
        }
        layers.push(name);
    }

    // Compute ImageStats from the primary (Combined or first) layer.
    let primary = image
        .layer_data
        .iter()
        .find(|l| {
            l.attributes.layer_name.as_ref().is_some_and(|n| {
                let s = n.to_string();
                s == "Combined" || s.ends_with(".Combined") || s.eq_ignore_ascii_case("beauty")
            })
        })
        .unwrap_or(&image.layer_data[0]);
    let find_ch = |want: &[&str]| -> Option<Vec<f32>> {
        for &target in want {
            if let Some(ch) = primary
                .channel_data
                .list
                .iter()
                .find(|c| c.name.as_slice() == target.as_bytes())
            {
                return Some(ch.sample_data.values_as_f32().collect());
            }
        }
        None
    };
    let pw = primary.size.x() as u32;
    let ph = primary.size.y() as u32;
    let pcount = primary.size.x() * primary.size.y();
    let r = find_ch(&["R", "beauty.R", "Combined.R", "ViewLayer.Combined.R"]);
    let g = find_ch(&["G", "beauty.G", "Combined.G", "ViewLayer.Combined.G"]);
    let b = find_ch(&["B", "beauty.B", "Combined.B", "ViewLayer.Combined.B"]);
    let a = find_ch(&["A", "beauty.A", "Combined.A", "ViewLayer.Combined.A"]);
    let y = if r.is_none() && g.is_none() && b.is_none() {
        find_ch(&["Y", "Z", "V"]).or_else(|| {
            primary
                .channel_data
                .list
                .first()
                .map(|c| c.sample_data.values_as_f32().collect())
        })
    } else {
        None
    };
    let alpha = a.is_some();
    let sample = |ch: &Option<Vec<f32>>, i: usize| ch.as_ref().map_or(0.0, |v| v[i]);
    let stats = if let Some(a_vals) = &a {
        let mut rgba = Vec::with_capacity(pcount * 4);
        for (i, &av) in a_vals.iter().enumerate().take(pcount) {
            let (rv, gv, bv) = if let Some(yv) = &y {
                (yv[i], yv[i], yv[i])
            } else {
                (sample(&r, i), sample(&g, i), sample(&b, i))
            };
            rgba.push(linear_to_srgb_u8(rv));
            rgba.push(linear_to_srgb_u8(gv));
            rgba.push(linear_to_srgb_u8(bv));
            rgba.push(if av.is_finite() {
                (av.clamp(0.0, 1.0) * 255.0).round() as u8
            } else {
                0
            });
        }
        compute_image_stats_from_pixels(pw, ph, &rgba, PngChannels::Rgba)?
    } else {
        let mut rgb = Vec::with_capacity(pcount * 3);
        for i in 0..pcount {
            let (rv, gv, bv) = if let Some(yv) = &y {
                (yv[i], yv[i], yv[i])
            } else {
                (sample(&r, i), sample(&g, i), sample(&b, i))
            };
            rgb.push(linear_to_srgb_u8(rv));
            rgb.push(linear_to_srgb_u8(gv));
            rgb.push(linear_to_srgb_u8(bv));
        }
        let img = image::RgbImage::from_raw(pw, ph, rgb)
            .ok_or_else(|| "EXR stats buffer size mismatch".to_owned())?;
        compute_image_stats_from_rgb8(&img)
    };

    Ok(VerifiedExr {
        display_size: [disp_w, disp_h],
        depth,
        alpha,
        layers,
        has_named_layers,
        channel_count,
        stats,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn gradient(w: u32, h: u32) -> Vec<[f32; 4]> {
        (0..h)
            .flat_map(|y| {
                (0..w).map(move |x| {
                    [
                        x as f32 / w as f32 * 4.0,
                        y as f32 / h as f32 * 2.0,
                        0.25,
                        0.75,
                    ]
                })
            })
            .collect()
    }

    #[test]
    fn half_rgb_and_float_rgba_and_bw_encode_exact_channels_and_types() {
        let px = gradient(8, 6);
        let half_rgb = encode_exr_single(
            &px,
            ExrOptions {
                depth: ExrDepth::Half,
                channels: ExrChannels::Rgb,
                codec: ExrCodec::Zip,
                window: ExrWindow::full(8, 6),
            },
        )
        .unwrap();
        let meta = MetaData::read_from_buffered(Cursor::new(&half_rgb), false).unwrap();
        let hdr = &meta.headers[0];
        let names: Vec<_> = hdr
            .channels
            .list
            .iter()
            .map(|c| c.name.to_string())
            .collect();
        assert_eq!(names, vec!["B", "G", "R"]);
        assert!(hdr.channels.list.iter().all(|c| c.sample_type == SampleType::F16));
        assert_eq!(hdr.compression, Compression::ZIP16);

        let float_bw = encode_exr_single(
            &px,
            ExrOptions {
                depth: ExrDepth::Float,
                channels: ExrChannels::Grey,
                codec: ExrCodec::Piz,
                window: ExrWindow::full(8, 6),
            },
        )
        .unwrap();
        let meta_bw = MetaData::read_from_buffered(Cursor::new(&float_bw), false).unwrap();
        let hdr_bw = &meta_bw.headers[0];
        assert_eq!(hdr_bw.channels.list.len(), 1);
        assert_eq!(hdr_bw.channels.list[0].name.to_string(), "Y");
        assert_eq!(hdr_bw.channels.list[0].sample_type, SampleType::F32);
        assert_eq!(hdr_bw.compression, Compression::PIZ);
    }

    #[test]
    fn all_supported_codecs_roundtrip_header() {
        let px = gradient(16, 16);
        for (name, expected) in [
            ("NONE", Compression::Uncompressed),
            ("RLE", Compression::RLE),
            ("ZIPS", Compression::ZIP1),
            ("ZIP", Compression::ZIP16),
            ("PIZ", Compression::PIZ),
            ("PXR24", Compression::PXR24),
            ("B44", Compression::B44),
            ("B44A", Compression::B44A),
            ("DWAA", Compression::DWAA(None)),
            ("DWAB", Compression::DWAB(None)),
        ] {
            let codec = ExrCodec::parse(name).unwrap();
            let bytes = encode_exr_single(
                &px,
                ExrOptions {
                    depth: ExrDepth::Half,
                    channels: ExrChannels::Rgba,
                    codec,
                    window: ExrWindow::full(16, 16),
                },
            )
            .unwrap();
            let meta = MetaData::read_from_buffered(Cursor::new(&bytes), false).unwrap();
            assert_eq!(
                std::mem::discriminant(&meta.headers[0].compression),
                std::mem::discriminant(&expected),
                "codec {name}"
            );
        }
        assert!(ExrCodec::parse("HTJ2K").is_err());
    }

    #[test]
    fn uncropped_border_sets_distinct_data_window_and_display_window() {
        let px = gradient(8, 6);
        let bytes = encode_exr_single(
            &px,
            ExrOptions {
                depth: ExrDepth::Float,
                channels: ExrChannels::Rgba,
                codec: ExrCodec::Zip,
                window: ExrWindow {
                    display_size: [32, 24],
                    data_origin: [4, 6],
                    data_size: [8, 6],
                },
            },
        )
        .unwrap();
        let meta = MetaData::read_from_buffered(Cursor::new(&bytes), false).unwrap();
        let hdr = &meta.headers[0];
        let disp = hdr.shared_attributes.display_window;
        let data = hdr.data_window();
        assert_eq!(
            [disp.position.x(), disp.position.y(), disp.max().x(), disp.max().y()],
            [0, 0, 31, 23]
        );
        assert_eq!(
            [data.position.x(), data.position.y(), data.max().x(), data.max().y()],
            [4, 6, 11, 11]
        );
    }

    #[test]
    fn multilayer_aov_passes_write_named_layers() {
        let n = 4 * 4;
        let passes = vec![
            ExrPass {
                name: "ViewLayer.Combined",
                channels: vec![
                    ("R", vec![1.0; n]),
                    ("G", vec![0.5; n]),
                    ("B", vec![0.25; n]),
                    ("A", vec![1.0; n]),
                ],
            },
            ExrPass {
                name: "ViewLayer.Depth",
                channels: vec![("Z", vec![5.5; n])],
            },
            ExrPass {
                name: "ViewLayer.Normal",
                channels: vec![
                    ("X", vec![0.0; n]),
                    ("Y", vec![0.0; n]),
                    ("Z", vec![1.0; n]),
                ],
            },
        ];
        let bytes =
            encode_exr_multilayer(&passes, ExrDepth::Half, ExrCodec::Zip, ExrWindow::full(4, 4))
                .unwrap();
        let meta = MetaData::read_from_buffered(Cursor::new(&bytes), false).unwrap();
        assert_eq!(meta.headers.len(), 3);
        let names: Vec<_> = meta
            .headers
            .iter()
            .map(|h| h.own_attributes.layer_name.as_ref().unwrap().to_string())
            .collect();
        assert_eq!(
            names,
            vec!["ViewLayer.Combined", "ViewLayer.Depth", "ViewLayer.Normal"]
        );
    }

    #[test]
    fn scene_linear_exr_writes_color_interop_id_and_rec709_chromaticities() {
        let px = gradient(8, 6);
        let single = encode_exr_single(
            &px,
            ExrOptions {
                depth: ExrDepth::Half,
                channels: ExrChannels::Rgba,
                codec: ExrCodec::Zip,
                window: ExrWindow::full(8, 6),
            },
        )
        .unwrap();
        let meta = MetaData::read_from_buffered(Cursor::new(&single), true).unwrap();
        let hdr = &meta.headers[0];
        assert_eq!(
            hdr.shared_attributes.chromaticities,
            Some(rec709_chromaticities())
        );
        assert_eq!(
            hdr.own_attributes
                .other
                .get(&Text::from(COLOR_INTEROP_ID_ATTR)),
            Some(&AttributeValue::Text(Text::from(LIN_REC709_SCENE)))
        );

        let n = 4 * 4;
        let passes = vec![
            ExrPass {
                name: "ViewLayer.Combined",
                channels: vec![
                    ("R", vec![1.0; n]),
                    ("G", vec![0.5; n]),
                    ("B", vec![0.25; n]),
                    ("A", vec![1.0; n]),
                ],
            },
            ExrPass {
                name: "ViewLayer.DiffDir",
                channels: vec![
                    ("R", vec![0.2; n]),
                    ("G", vec![0.2; n]),
                    ("B", vec![0.2; n]),
                ],
            },
            ExrPass {
                name: "ViewLayer.Depth",
                channels: vec![("Z", vec![5.5; n])],
            },
            ExrPass {
                name: "ViewLayer.Normal",
                channels: vec![
                    ("R", vec![0.0; n]),
                    ("G", vec![0.0; n]),
                    ("B", vec![1.0; n]),
                ],
            },
        ];
        let multi =
            encode_exr_multilayer(&passes, ExrDepth::Float, ExrCodec::Zip, ExrWindow::full(4, 4))
                .unwrap();
        let mmeta = MetaData::read_from_buffered(Cursor::new(&multi), true).unwrap();
        for hdr in &mmeta.headers {
            assert_eq!(
                hdr.shared_attributes.chromaticities,
                Some(rec709_chromaticities())
            );
        }
        let cid_key = Text::from(COLOR_INTEROP_ID_ATTR);
        let expected_cid = Some(&AttributeValue::Text(Text::from(LIN_REC709_SCENE)));
        assert_eq!(mmeta.headers[0].own_attributes.other.get(&cid_key), expected_cid);
        assert_eq!(mmeta.headers[1].own_attributes.other.get(&cid_key), expected_cid);
        // Utility/non-color passes must not be tagged as scene-linear color.
        assert_eq!(mmeta.headers[2].own_attributes.other.get(&cid_key), None);
        assert_eq!(mmeta.headers[3].own_attributes.other.get(&cid_key), None);
    }

    #[test]
    fn verify_exr_accepts_valid_and_rejects_truncated_or_mismatched() {
        let px = gradient(16, 12);
        let bytes = encode_exr_single(
            &px,
            ExrOptions {
                depth: ExrDepth::Half,
                channels: ExrChannels::Rgba,
                codec: ExrCodec::Zip,
                window: ExrWindow::full(16, 12),
            },
        )
        .unwrap();
        let mut seen = 0usize;
        let info = verify_exr(&bytes, Some([16, 12]), |b| seen += b.len()).unwrap();
        assert_eq!(info.display_size, [16, 12]);
        assert_eq!(info.depth, 16);
        assert!(info.alpha);
        assert_eq!(info.channel_count, 4);
        assert!(!info.stats.is_blank);
        assert!(seen > 0);

        // Wrong dimensions rejected.
        assert!(verify_exr(&bytes, Some([16, 11]), |_| {}).is_err());
        // Truncations at every boundary rejected.
        for cut in [0, 1, 4, 8, 32, bytes.len() / 2, bytes.len() - 4, bytes.len() - 1] {
            assert!(
                verify_exr(&bytes[..cut], Some([16, 12]), |_| {}).is_err(),
                "truncation at {cut}/{} must fail",
                bytes.len()
            );
        }
        // Corrupted payload rejected.
        let mut bad = bytes.clone();
        let last = bad.len() - 2;
        bad[last] ^= 0xff;
        assert!(verify_exr(&bad, Some([16, 12]), |_| {}).is_err());
        // Non-EXR rejected.
        assert!(verify_exr(b"\x89PNG\r\n\x1a\n1234", Some([16, 12]), |_| {}).is_err());
    }
}
