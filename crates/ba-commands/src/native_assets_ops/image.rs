//! "image.save", "image.stats" and "image.diff".
//!
//! A raw save writes the image's stored pixels: 8- or 16-bit PNG, half or float
//! EXR. A colour-managed save applies the Standard view (the sRGB transfer with
//! the scene's exposure and gamma); another view transform is refused by name.
use super::{
    NativeContext, elapsed_ms, failed, files::Output, invalid, required_name, required_text,
};
use ba_core::dom::{
    Kind, NativeEngine,
    media::{ImagePixels, decode_image_pixels},
};
use ba_imaging::stats::{DiffFrame, StatsOptions, stats_bytes};
use ba_protocol::{CommandError, ErrorCode};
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

/// Stored pixels as a PNG, clamped and rounded to nearest. PNG keeps 16-bit
/// samples in network order; rows are written top first.
pub fn encode_png(pixels: &ImagePixels, depth: u32) -> Result<Vec<u8>, String> {
    let mut out = Vec::new();
    let mut encoder = png::Encoder::new(&mut out, pixels.width, pixels.height);
    encoder.set_color(png::ColorType::Rgba);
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
        .map(|x| f64::from(x.clamp(0., 1.)));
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

fn srgb_encode(v: f32) -> f32 {
    if v <= 0.003_130_8 {
        12.92 * v
    } else {
        1.055 * v.powf(1.0 / 2.4) - 0.055
    }
}

fn srgb_decode(v: f32) -> f32 {
    if v <= 0.040_45 {
        v / 12.92
    } else {
        ((v + 0.055) / 1.055).powf(2.4)
    }
}

/// The image's pixels as the destination's colour space wants them.
fn colour_managed(
    engine: &NativeEngine,
    name: &str,
    mut pixels: ImagePixels,
    linear_source: bool,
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
    let scene = engine.active_scene()?;
    let view = engine
        .get_json(scene, "view_settings.view_transform")?
        .as_str()
        .unwrap_or("Standard")
        .to_owned();
    if !matches!(view.as_str(), "Standard" | "Raw") {
        return Err(CommandError::new(
            ErrorCode::InvalidState,
            format!(
                "Cannot save '{name}' through the '{view}' view transform: the native writer applies Standard and Raw only"
            ),
        )
        .with_hint("Pass raw: true to write the stored pixels, or set the scene's view transform to Standard."));
    }
    let number = |key: &str, fallback: f64| {
        engine
            .get_json(scene, key)
            .ok()
            .and_then(|v| v.as_f64())
            .unwrap_or(fallback) as f32
    };
    let gain = 2f32.powf(number("view_settings.exposure", 0.0));
    let gamma = number("view_settings.gamma", 1.0);
    let power = if gamma > 0. { 1.0 / gamma } else { 1.0 };
    for pixel in pixels.rgba.as_chunks_mut::<4>().0 {
        for channel in &mut pixel[..3] {
            // An overflowing highlight is white, not a hole.
            let exposed = (*channel * gain).clamp(0., 1.);
            let shown = if view == "Standard" {
                srgb_encode(exposed)
            } else {
                exposed
            };
            let out = shown.powf(power);
            *channel = if out.is_nan() { 0. } else { out.clamp(0., 1.) };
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
        return Ok((decode_image_pixels(&bytes)?, linear(&bytes)));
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
            ba_blend::linked::resolve_library_path(Some(&document), path)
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
        ba_blend::linked::resolve_library_path(Some(&owner), &stored)
    } else {
        stored
    };
    let bytes = ctx.files.read(&ctx.files.source(Path::new(&file))?)?;
    Ok((decode_image_pixels(&bytes)?, linear(&bytes)))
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
        None if format == "TIFF" => {
            return Err(
                CommandError::new(ErrorCode::InvalidState, "TIFF is not written natively")
                    .with_hint("Save to .png, .exr, .jpg or .webp instead."),
            );
        }
        None => {
            let pixels = colour_managed(ctx.engine, name, pixels, linear_source, data, format)?;
            if format == "OPEN_EXR" {
                encode_exr(&pixels, 32).map_err(fail)?
            } else {
                pixels.encoded(format).map_err(|e| fail(e.message))?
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
    let options = StatsOptions {
        crop,
        luma_above: p["luma_above"].as_f64(),
        luma_below: p["luma_below"].as_f64(),
        mask: p["mask"]
            .as_str()
            .map(str::parse)
            .transpose()
            .map_err(fail)?,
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
            let frame = DiffFrame::from_bytes(path, &data).map_err(fail)?;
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
