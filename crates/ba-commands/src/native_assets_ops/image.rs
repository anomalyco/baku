//! "image.save", "image.stats" and "image.diff".
//!
//! A raw save writes the image's stored pixels: 8- or 16-bit PNG, half or float
//! EXR. A colour-managed save applies the scene's view settings for an sRGB
//! display: the view transform, its look, exposure and gamma. What the writer
//! has no transform for is refused by name. The scene's output settings pick
//! 8 or 16 bits, RGB or RGBA and the JPEG quality. A TIFF source is read.
use super::{
    NativeContext, elapsed_ms, failed, files::Output, invalid, required_name, required_text,
};
use ba_core::dom::{
    Kind, NativeEngine,
    media::{ImagePixels, decode_image_pixels},
};
use ba_imaging::{
    stats::{DiffFrame, StatsOptions, stats_bytes},
    view::DisplayView,
};
use ba_core::engine_abi::{CommandError, ErrorCode};
use serde_json::{Value, json};
use std::path::Path;
use std::time::Instant;

const EXTENSIONS: &str = ".png, .exr, .jpg, .jpeg, .webp, .tif, .tiff";

/// The file format (scene.render.image_settings.file_format) an extension names.
pub fn format_from_path(path: &Path) -> Option<&'static str> {
    match path.extension()?.to_str()?.to_ascii_lowercase().as_str() {
        "png" => Some("PNG"),
        "exr" => Some("OPEN_EXR"),
        "jpg" | "jpeg" => Some("JPEG"),
        "webp" => Some("WEBP"),
        "tif" | "tiff" => Some("TIFF"),
        _ => None,
    }
}

/// `None` is the colour-managed path.
fn raw_depth(params: &Value, format: &str) -> Result<Option<u32>, CommandError> {
    let depth = params.get("bit_depth").filter(|value| !value.is_null());
    if params["raw"] != true {
        return match depth {
            Some(_) => Err(invalid(
                "bit_depth requires raw: true",
                "Omit bit_depth for scene output settings.",
            )),
            None => Ok(None),
        };
    }
    let bits = match depth {
        None if format == "PNG" => 8,
        None => 32,
        Some(value) => value.as_u64().unwrap_or_default(),
    };
    match (format, bits) {
        ("PNG", 8 | 16) | ("OPEN_EXR", 16 | 32) => Ok(Some(bits as u32)),
        _ => Err(invalid(
            "Unsupported raw image format or bit_depth",
            "Use .png with bit_depth 8 or 16, or .exr with 16 (half) or 32 (float).",
        )),
    }
}

/// Whether the bytes are a TIFF file.
pub fn is_tiff(bytes: &[u8]) -> bool {
    matches!(image::guess_format(bytes), Ok(image::ImageFormat::Tiff))
}

/// A TIFF file's first image as a PNG of the same channels, 8 or 16 bits a
/// sample; float samples become 16-bit.
pub fn tiff_to_png(bytes: &[u8]) -> Result<Vec<u8>, String> {
    use image::DynamicImage;
    let decoded = image::load_from_memory_with_format(bytes, image::ImageFormat::Tiff)
        .map_err(|e| format!("cannot decode the TIFF image: {e}"))?;
    let decoded = match decoded {
        DynamicImage::ImageRgb32F(_) => DynamicImage::ImageRgb16(decoded.to_rgb16()),
        DynamicImage::ImageRgba32F(_) => DynamicImage::ImageRgba16(decoded.to_rgba16()),
        other => other,
    };
    let mut out = std::io::Cursor::new(Vec::new());
    decoded
        .write_to(&mut out, image::ImageFormat::Png)
        .map_err(|e| format!("cannot encode the TIFF image as PNG: {e}"))?;
    Ok(out.into_inner())
}

/// Decode an image file; a TIFF is read through its PNG form.
fn decode(bytes: &[u8]) -> Result<ImagePixels, CommandError> {
    if is_tiff(bytes) {
        return Ok(decode_image_pixels(&tiff_to_png(bytes).map_err(failed)?)?);
    }
    Ok(decode_image_pixels(bytes)?)
}

/// Stored pixels as a PNG, clamped and rounded to nearest. PNG keeps 16-bit
/// samples in network order; rows are written top first.
pub fn encode_png(pixels: &ImagePixels, depth: u32) -> Result<Vec<u8>, String> {
    encode_png_as(pixels, depth, true)
}

/// [`encode_png`], with or without the alpha channel.
pub fn encode_png_as(pixels: &ImagePixels, depth: u32, alpha: bool) -> Result<Vec<u8>, String> {
    let mut out = Vec::new();
    let mut encoder = png::Encoder::new(&mut out, pixels.width, pixels.height);
    encoder.set_color(if alpha {
        png::ColorType::Rgba
    } else {
        png::ColorType::Rgb
    });
    encoder.set_depth(if depth == 8 {
        png::BitDepth::Eight
    } else {
        png::BitDepth::Sixteen
    });
    let mut writer = encoder.write_header().map_err(|e| e.to_string())?;
    let samples = pixels
        .rgba
        .chunks_exact(pixels.width as usize * 4)
        .rev()
        .flatten()
        .enumerate()
        .filter(|(index, _)| alpha || index % 4 != 3)
        .map(|(_, x)| f64::from(x.clamp(0., 1.)));
    let bytes: Vec<u8> = if depth == 8 {
        samples.map(|v| (v * 255.).round() as u8).collect()
    } else {
        samples
            .flat_map(|v| ((v * 65535.).round() as u16).to_be_bytes())
            .collect()
    };
    writer.write_image_data(&bytes).map_err(|e| e.to_string())?;
    writer.finish().map_err(|e| e.to_string())?;
    Ok(out)
}

/// Stored pixels as a half (16) or float (32) RGBA EXR; HDR values are kept.
pub fn encode_exr(pixels: &ImagePixels, depth: u32) -> Result<Vec<u8>, String> {
    use exr::prelude::{Image, SpecificChannels, Vec2, WritableImage, f16};
    let size = (pixels.width as usize, pixels.height as usize);
    let rgba = |Vec2(x, y): Vec2<usize>| {
        let i = ((size.1 - 1 - y) * size.0 + x) * 4;
        let p = &pixels.rgba;
        (p[i], p[i + 1], p[i + 2], p[i + 3])
    };
    let mut out = std::io::Cursor::new(Vec::new());
    if depth == 16 {
        let channels = SpecificChannels::rgba(|at| {
            let (r, g, b, a) = rgba(at);
            (
                f16::from_f32(r),
                f16::from_f32(g),
                f16::from_f32(b),
                f16::from_f32(a),
            )
        });
        Image::from_channels(size, channels)
            .write()
            .to_buffered(&mut out)
    } else {
        Image::from_channels(size, SpecificChannels::rgba(rgba))
            .write()
            .to_buffered(&mut out)
    }
    .map_err(|e| e.to_string())?;
    Ok(out.into_inner())
}

/// Baseline TIFF: one uncompressed RGBA strip, top row first, unassociated alpha.
pub fn encode_tiff(pixels: &ImagePixels, depth: u32) -> Result<Vec<u8>, String> {
    encode_tiff_as(pixels, depth, true)
}

/// [`encode_tiff`], with or without the alpha channel.
pub fn encode_tiff_as(pixels: &ImagePixels, depth: u32, alpha: bool) -> Result<Vec<u8>, String> {
    // The alpha channel is an extra sample, named by one more entry.
    let entries: u32 = if alpha { 11 } else { 10 };
    let channels: u32 = if alpha { 4 } else { 3 };
    let sample = depth as usize / 8;
    let data_len = (pixels.rgba.len() / 4)
        .checked_mul(channels as usize * sample)
        .and_then(|len| u32::try_from(len).ok())
        .ok_or("the image is too large for a TIFF file")?;
    // Header, the directory with its end mark, then the sample sizes.
    let bits_at = 8 + 2 + entries * 12 + 4;
    let data_at = bits_at + channels * 2;
    data_at
        .checked_add(data_len)
        .ok_or("the image is too large for a TIFF file")?;
    let mut out = Vec::with_capacity((data_at + data_len) as usize);
    out.extend(b"II*\0");
    out.extend(8u32.to_le_bytes());
    out.extend((entries as u16).to_le_bytes());
    let mut entry = |tag: u16, kind: u16, count: u32, value: u32| {
        out.extend(tag.to_le_bytes());
        out.extend(kind.to_le_bytes());
        out.extend(count.to_le_bytes());
        out.extend(value.to_le_bytes());
    };
    const SHORT: u16 = 3;
    const LONG: u16 = 4;
    entry(256, LONG, 1, pixels.width);
    entry(257, LONG, 1, pixels.height);
    entry(258, SHORT, channels, bits_at);
    entry(259, SHORT, 1, 1);
    entry(262, SHORT, 1, 2);
    entry(273, LONG, 1, data_at);
    entry(277, SHORT, 1, channels);
    entry(278, LONG, 1, pixels.height);
    entry(279, LONG, 1, data_len);
    entry(284, SHORT, 1, 1);
    if alpha {
        entry(338, SHORT, 1, 2);
    }
    out.extend(0u32.to_le_bytes());
    for _ in 0..channels {
        out.extend((depth as u16).to_le_bytes());
    }
    let samples = pixels
        .rgba
        .chunks_exact(pixels.width as usize * 4)
        .rev()
        .flatten()
        .enumerate()
        .filter(|(index, _)| alpha || index % 4 != 3)
        .map(|(_, x)| {
            if x.is_nan() {
                0.
            } else {
                f64::from(x.clamp(0., 1.))
            }
        });
    if depth == 8 {
        out.extend(samples.map(|v| (v * 255.).round() as u8));
    } else {
        out.extend(samples.flat_map(|v| ((v * 65535.).round() as u16).to_le_bytes()));
    }
    Ok(out)
}

/// A JPEG of the pixels' colour at a quality from 1 to 100.
pub fn encode_jpeg(pixels: &ImagePixels, quality: u8) -> Result<Vec<u8>, String> {
    let rgb: Vec<u8> = pixels
        .rgba8_top_down()
        .as_chunks::<4>()
        .0
        .iter()
        .flat_map(|pixel| [pixel[0], pixel[1], pixel[2]])
        .collect();
    let mut out = Vec::new();
    image::codecs::jpeg::JpegEncoder::new_with_quality(&mut out, quality)
        .encode(
            &rgb,
            pixels.width,
            pixels.height,
            image::ExtendedColorType::Rgb8,
        )
        .map_err(|e| e.to_string())?;
    Ok(out)
}

/// How the scene's output settings write a colour-managed file.
struct Output8 {
    /// 8 or 16 bits a channel, where the format has both.
    depth: u32,
    alpha: bool,
    /// JPEG quality.
    quality: u8,
}

fn output_settings(engine: &NativeEngine, name: &str) -> Result<Output8, CommandError> {
    let scene = engine.value(engine.active_scene()?)?;
    // R_IMF_CHAN_DEPTH_16 and R_IMF_PLANES_*; a document that sets neither
    // writes 8-bit RGBA.
    let depth = if scene.int("r.im_format.depth") == 16 {
        16
    } else {
        8
    };
    let alpha = match scene.int("r.im_format.planes") {
        8 => {
            return Err(CommandError::new(
                ErrorCode::InvalidState,
                format!(
                    "Cannot save '{name}' in black and white: the native writer writes RGB or RGBA"
                ),
            )
            .with_hint(
                "Set the scene's image_settings.color_mode to RGB or RGBA, or pass raw: true.",
            ));
        }
        24 => false,
        _ => true,
    };
    let quality = match scene.int("r.im_format.quality") {
        quality @ 1..=100 => quality as u8,
        _ => 90,
    };
    Ok(Output8 {
        depth,
        alpha,
        quality,
    })
}

fn srgb_decode(v: f32) -> f32 {
    if v <= 0.040_45 {
        v / 12.92
    } else {
        ((v + 0.055) / 1.055).powf(2.4)
    }
}

/// The scene's view as its view settings name it.
fn display_view(engine: &NativeEngine, name: &str) -> Result<DisplayView, CommandError> {
    let scene = engine.value(engine.active_scene()?)?;
    let refuse = |what: String, hint: &str| {
        Err(CommandError::new(
            ErrorCode::InvalidState,
            format!("Cannot save '{name}' through {what}"),
        )
        .with_hint(format!(
            "{hint}, or pass raw: true to write the stored pixels."
        )))
    };
    let display = scene.string("display_settings.display_device");
    if !matches!(display, "" | "sRGB") {
        return refuse(
            format!("the '{display}' display: the native writer encodes for sRGB only"),
            "Set the scene's display device to sRGB",
        );
    }
    // COLORMANAGE_VIEW_USE_CURVES and COLORMANAGE_VIEW_USE_WHITE_BALANCE.
    let flag = scene.int("view_settings.flag");
    for (bit, what, off) in [
        (1, "the view's curve mapping", "use_curve_mapping"),
        (4, "the view's white balance", "use_white_balance"),
    ] {
        if flag & bit != 0 {
            return refuse(
                format!("{what}: the native writer does not apply it"),
                &format!("Turn off the scene's view_settings.{off}"),
            );
        }
    }
    let view = scene.string("view_settings.view_transform");
    let view = if view.is_empty() { "Standard" } else { view };
    DisplayView::new(
        view,
        scene.string("view_settings.look"),
        scene.float("view_settings.exposure"),
        scene.float("view_settings.gamma"),
    )
    .or_else(|error| {
        refuse(
            format!("the scene's view settings: {error}"),
            &format!(
                "Set the scene's view transform to one of {}",
                DisplayView::VIEWS.join(", ")
            ),
        )
    })
}

/// The image's pixels as the destination's colour space wants them.
/// `associated` colour is divided by its alpha before the view, as Blender
/// treats a float buffer.
fn colour_managed(
    engine: &NativeEngine,
    name: &str,
    mut pixels: ImagePixels,
    linear_source: bool,
    associated: bool,
    data: bool,
    format: &str,
) -> Result<ImagePixels, CommandError> {
    if data {
        return Ok(pixels);
    }
    // Scene-linear first: that is what an EXR holds and what a view starts from.
    if !linear_source {
        for pixel in pixels.rgba.as_chunks_mut::<4>().0 {
            for channel in &mut pixel[..3] {
                *channel = srgb_decode(*channel);
            }
        }
    }
    if format == "OPEN_EXR" {
        return Ok(pixels);
    }
    display_view(engine, name)?.apply_rgba(&mut pixels.rgba, associated);
    for pixel in pixels.rgba.as_chunks_mut::<4>().0 {
        for channel in &mut pixel[..3] {
            // An overflowing highlight is white, not a hole.
            *channel = if channel.is_nan() {
                0.
            } else {
                channel.clamp(0., 1.)
            };
        }
    }
    Ok(pixels)
}
/// The image's stored pixels and whether they are scene-linear. A file the
/// image only names is read through the host.
fn stored_pixels(
    ctx: &NativeContext<'_>,
    image: ba_core::dom::Handle,
) -> Result<(ImagePixels, bool), CommandError> {
    let linear =
        |bytes: &[u8]| matches!(image::guess_format(bytes), Ok(image::ImageFormat::OpenExr));
    if let Some(bytes) = ctx.engine.image_packed_bytes(image)? {
        return Ok((decode(&bytes)?, linear(&bytes)));
    }
    let stored = ctx.engine.image_filepath(image)?;
    let value = ctx.engine.value(image)?;
    // IMA_SRC_GENERATED with a size is a fill colour; without a path there is
    // no file either. Everything else is a file, and files are the host's.
    let filled = value.int("source") == 4 && value.int("gen_x") > 0 && value.int("gen_y") > 0;
    if stored.is_empty() || filled {
        return Ok((ctx.engine.image_pixels(image)?, false));
    }
    // IMA_SRC_SEQUENCE and IMA_SRC_MOVIE name a frame the scene picks.
    if matches!(value.int("source"), 2 | 3) {
        return Err(CommandError::new(
            ErrorCode::InvalidState,
            "an image sequence or movie has no single frame to save",
        ));
    }
    // `//` is relative to the file that owns the image: its library when it
    // is linked, the document otherwise.
    let document = ctx.engine.file_path();
    let owner = match value.follow("id.lib") {
        Some(library) => {
            let path = if library.field("filepath").is_some() {
                library.string("filepath")
            } else {
                library.string("name")
            };
            ba_data_abi::blend::linked::resolve_library_path(Some(&document), path)
        }
        None => document,
    };
    // Any other path is the host's to place.
    let file = if stored.starts_with("//") {
        if owner.is_empty() || owner.starts_with("//") {
            return Err(CommandError::new(
                ErrorCode::InvalidState,
                format!("'{stored}' is relative to a document that has no path"),
            ));
        }
        ba_data_abi::blend::linked::resolve_library_path(Some(&owner), &stored)
    } else {
        stored
    };
    let bytes = ctx.files.read(&ctx.files.source(Path::new(&file))?)?;
    Ok((decode(&bytes)?, linear(&bytes)))
}

/// image.save: an Image's pixels written to a file.
pub fn save(ctx: &mut NativeContext<'_>, params: &Value) -> Result<Value, CommandError> {
    let started = Instant::now();
    let hint = "Pass the image's name and the file to write, e.g. {\"image\": \"AtlasBake\", \"path\": \"/tmp/atlas.png\"}.";
    let name = required_name(params, "image", hint)?;
    let raw_path = required_text(params, "path", hint)?;
    let given = ctx.files.locate(Path::new(raw_path))?;
    if given.is_dir() {
        return Err(invalid(
            format!("Image save path is a directory: '{}'", given.display()),
            "Pass a file path including a supported extension, e.g. /tmp/atlas.png.",
        ));
    }
    let format = format_from_path(&given).ok_or_else(|| {
        invalid(
            format!(
                "Cannot tell the image format from '{}': the path must end in one of {EXTENSIONS}",
                given.display()
            ),
            "Use one of those extensions; the format follows from it.",
        )
    })?;
    let depth = raw_depth(params, format)?;
    let path = ctx.files.destination(Path::new(raw_path))?;
    let image = ctx.engine.find(Kind::Image, name).map_err(|_| {
        CommandError::new(ErrorCode::NotFound, format!("Image '{name}' not found"))
            .with_hint("Pass the exact name of an image in bpy.data.images (D.images in a script).")
    })?;
    let value = ctx.engine.value(image)?;
    // IMA_SRC_TILED: a UDIM set has one buffer per tile.
    if depth.is_some() && value.int("source") == 6 {
        return Err(failed(format!(
            "Cannot save raw image '{name}': Image.pixels exposes only one UDIM tile"
        )));
    }
    let space = value.string("colorspace_settings.name");
    let data = matches!(space, "Non-Color" | "Raw");
    let linear_space = space.starts_with("Linear");
    let (pixels, linear_file) = stored_pixels(ctx, image).map_err(|e| {
        CommandError::new(
            ErrorCode::InvalidState,
            format!("Image '{name}' has no pixels to save: {}", e.message),
        )
        .with_hint("The image has no pixels yet: bake into it, set Image.pixels, or load a file into it first.")
    })?;
    let linear_source = linear_space || linear_file;
    let fail = |e: String| failed(format!("Cannot save image '{name}': {e}"));
    let bytes = match depth {
        Some(depth) if format == "PNG" => encode_png(&pixels, depth).map_err(fail)?,
        Some(depth) => encode_exr(&pixels, depth).map_err(fail)?,
        None => {
            let pixels = colour_managed(
                ctx.engine,
                name,
                pixels,
                linear_source,
                linear_file,
                data,
                format,
            )?;
            let settings = output_settings(ctx.engine, name)?;
            let mut pixels = pixels;
            // A file without alpha shows the image over black, and is opaque
            // whatever channels its format writes.
            let opaque = format != "OPEN_EXR" && (format == "JPEG" || !settings.alpha);
            if opaque {
                for pixel in pixels.rgba.as_chunks_mut::<4>().0 {
                    let alpha = pixel[3].clamp(0., 1.);
                    if !data {
                        for channel in &mut pixel[..3] {
                            *channel *= alpha;
                        }
                    }
                    pixel[3] = 1.;
                }
            }
            match format {
                "OPEN_EXR" => encode_exr(&pixels, 32).map_err(fail)?,
                "TIFF" => encode_tiff_as(&pixels, settings.depth, settings.alpha).map_err(fail)?,
                "PNG" => encode_png_as(&pixels, settings.depth, settings.alpha).map_err(fail)?,
                "JPEG" => encode_jpeg(&pixels, settings.quality).map_err(fail)?,
                _ => pixels.encoded(format).map_err(|e| fail(e.message))?,
            }
        }
    };
    let len = bytes.len();
    ctx.files
        .publish(vec![Output::bytes(path.clone(), bytes)])?;
    Ok(json!({
        "path": path.to_string_lossy(),
        "format": format,
        "bytes": len,
        "elapsed_ms": elapsed_ms(started),
    }))
}

pub fn stats(ctx: &mut NativeContext<'_>, params: &Value) -> Result<Value, CommandError> {
    measure(ctx, params, false)
}

pub fn diff(ctx: &mut NativeContext<'_>, params: &Value) -> Result<Value, CommandError> {
    measure(ctx, params, true)
}

pub fn resize(ctx: &mut NativeContext<'_>, p: &Value) -> Result<Value, CommandError> {
    let fail = |s: String| invalid(s, "See ba describe image.resize.");
    let raw_in = p["path"]
        .as_str()
        .ok_or_else(|| fail("Expected input path".into()))?;
    let raw_out = p["out"]
        .as_str()
        .ok_or_else(|| fail("Expected output path 'out'".into()))?;
    let layer = match &p["layer"] {
        Value::Null => None,
        Value::String(s) if !s.is_empty() => Some(s.as_str()),
        _ => return Err(fail("layer expects a non-empty string".into())),
    };
    let u32_opt = |key: &str| -> Result<Option<u32>, CommandError> {
        match &p[key] {
            Value::Null => Ok(None),
            v => v
                .as_u64()
                .and_then(|n| u32::try_from(n).ok())
                .map(Some)
                .ok_or_else(|| fail(format!("{key} expects a positive integer"))),
        }
    };
    let model = p["model"].as_bool().unwrap_or(false);
    let max_edge = u32_opt("max_edge")?;
    let width = u32_opt("width")?;
    let height = u32_opt("height")?;
    let modes = usize::from(model)
        + usize::from(max_edge.is_some())
        + usize::from(width.is_some() || height.is_some());
    if modes != 1 {
        return Err(fail(
            "Pass exactly one of model:true, max_edge, or width + height".into(),
        ));
    }
    let target = if model {
        ba_imaging::ResizeTarget::Model
    } else if let Some(edge) = max_edge {
        ba_imaging::ResizeTarget::MaxEdge(edge)
    } else {
        match (width, height) {
            (Some(w), Some(h)) => ba_imaging::ResizeTarget::Exact { width: w, height: h },
            _ => return Err(fail("Pass both width and height together".into())),
        }
    };
    let src = ctx.files.source(Path::new(raw_in))?;
    let dst = ctx.files.destination(Path::new(raw_out))?;
    let input_bytes = ctx.files.read(&src)?;
    let resized = ba_imaging::resize_image_bytes(&src, &input_bytes, &dst, target, layer)
        .map_err(fail)?;
    let len = resized.bytes.len();
    ctx.files
        .publish(vec![Output::bytes(dst.clone(), resized.bytes)])?;
    Ok(json!({
        "path": dst.to_string_lossy(),
        "width": resized.width,
        "height": resized.height,
        "source_width": resized.source_width,
        "source_height": resized.source_height,
        "mime": resized.mime,
        "bytes": len,
        "quality": resized.quality,
    }))
}

/// Every directory is resolved before a glob expands, and each match is read
/// through the host's file authority.
fn measure(ctx: &mut NativeContext<'_>, p: &Value, diff: bool) -> Result<Value, CommandError> {
    let fail = |s: String| invalid(s, "See ba describe image.stats or image.diff.");
    let files = &*ctx.files;
    let crop = match &p["box"] {
        Value::Null => Default::default(),
        Value::String(s) => s.parse().map_err(fail)?,
        Value::Array(v) => v
            .iter()
            .map(|n| n.as_f64().unwrap_or(f64::NAN).to_string())
            .collect::<Vec<_>>()
            .join(",")
            .parse()
            .map_err(fail)?,
        _ => return Err(fail("Invalid box".into())),
    };
    let layer = match &p["layer"] {
        Value::Null => None,
        Value::String(s) if !s.is_empty() => Some(s.clone()),
        _ => return Err(fail("layer expects a non-empty string".into())),
    };
    let options = StatsOptions {
        crop,
        luma_above: p["luma_above"].as_f64(),
        luma_below: p["luma_below"].as_f64(),
        mask: p["mask"]
            .as_str()
            .map(str::parse)
            .transpose()
            .map_err(fail)?,
        layer,
    };
    let threshold = p["threshold"].as_f64().unwrap_or_default() as u8;
    let batch = p.get("sequence").is_some() || p.get("paths").is_some();
    let mut paths = Vec::new();
    let mut add = |raw: &Value| -> Result<(), CommandError> {
        let raw = raw
            .as_str()
            .ok_or_else(|| fail("Expected image path".into()))?;
        let path = files.source(Path::new(raw))?;
        if batch {
            let matches = ba_imaging::sequence::expand_checked(
                path.to_str().ok_or_else(|| fail("Invalid path".into()))?,
                |dir| files.source(dir).map(|_| ()).map_err(|e| e.message),
            )
            .map_err(fail)?;
            paths.extend(matches);
        } else {
            paths.push(path);
        }
        Ok(())
    };
    if diff {
        if batch {
            if p.get("a").is_some() || p.get("b").is_some() {
                return Err(fail("Pass either a and b, or sequence".into()));
            }
            add(&p["sequence"])?;
        } else {
            add(&p["a"])?;
            add(&p["b"])?;
        }
        if paths.len() < 2 {
            return Err(fail("sequence needs at least two images".into()));
        }
    } else if let Some(list) = p["paths"].as_array() {
        for path in list {
            add(path)?;
        }
    } else {
        add(&p["path"])?;
    }
    let mut out = Vec::new();
    let mut previous: Option<DiffFrame> = None;
    for (i, path) in paths.iter().enumerate() {
        let data = files.read(path).map_err(|e| fail(e.message))?;
        let mut row = if diff {
            let frame = DiffFrame::from_bytes_layer(path, &data, options.layer.as_deref())
                .map_err(fail)?;
            let Some(last) = previous.replace(frame) else {
                continue;
            };
            let result = last
                .compare(previous.as_ref().unwrap(), crop, threshold)
                .map_err(fail)?;
            let mut row = json!(result);
            row["a"] = json!(paths[i - 1].to_string_lossy());
            row["b"] = json!(path.to_string_lossy());
            row
        } else {
            let mut row = json!(stats_bytes(path, &data, &options).map_err(fail)?);
            row["path"] = json!(path.to_string_lossy());
            row
        };
        row["space"] = json!("srgb8");
        out.push(row);
    }
    if batch {
        Ok(json!({"results": out}))
    } else {
        out.pop().ok_or_else(|| fail("No image".into()))
    }
}
