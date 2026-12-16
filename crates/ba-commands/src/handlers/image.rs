//! Image files ("image.save"): an Image from bpy.data.images written as stock
//! Image.save_render writes it, through Blender's own save path (ba_image_save), the format the
//! path's extension names. Raw saves encode the live RNA pixel buffer instead.

use crate::handlers::session::map_shim_err;
use crate::{CommandContext, HandlerRegistry};
use ba_protocol::{CommandError, ErrorCode};
use serde_json::{Value, json};
use std::path::Path;
use std::time::Instant;

/// The extensions image.save writes; each sets its format, as asset.export's do.
const EXTENSIONS: &str = ".png, .exr, .jpg, .jpeg, .webp, .tif, .tiff";

/// The file format (scene.render.image_settings.file_format) the path's extension names.
fn format_from_path(path: &Path) -> Option<&'static str> {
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

fn invalid(message: impl Into<String>, hint: impl Into<String>) -> CommandError {
    CommandError::new(ErrorCode::ValidationError, message).with_hint(hint)
}

fn required_string<'a>(params: &'a Value, key: &str) -> Result<&'a str, CommandError> {
    params
        .get(key)
        .and_then(Value::as_str)
        .filter(|s| !s.trim().is_empty())
        .ok_or_else(|| {
            invalid(
                format!("Missing required field '{key}'"),
                "Pass the image's name and the file to write, e.g. {\"image\": \"AtlasBake\", \"path\": \"/tmp/atlas.png\"}.",
            )
        })
}

/// `None` keeps Blender's stock colour-managed path and its scene settings.
fn raw_depth(params: &Value, format: &str) -> Result<Option<u32>, CommandError> {
    let depth = params.get("bit_depth");
    if params["raw"] != true {
        return if depth.is_some() {
            Err(invalid(
                "bit_depth requires raw: true",
                "Omit bit_depth for scene output settings.",
            ))
        } else {
            Ok(None)
        };
    }
    let bits = match depth {
        None if format == "PNG" => 8,
        None => 32,
        Some(v) => v.as_u64().unwrap_or_default(),
    };
    match (format, bits) {
        ("PNG", 8 | 16) | ("OPEN_EXR", 16 | 32) => Ok(Some(bits as u32)),
        _ => Err(invalid(
            "Unsupported raw image format or bit_depth",
            "Use .png with bit_depth 8 or 16, or .exr with 16 (half) or 32 (float).",
        )),
    }
}

fn save_raw(name: &str, path: &Path, format: &str, depth: u32) -> Result<(), CommandError> {
    use crate::handlers::asset::rna::R;
    use image::{ExtendedColorType, ImageEncoder, codecs::png::PngEncoder};
    let fail = |message: String| {
        CommandError::new(
            ErrorCode::BlenderError,
            format!("Cannot save raw image '{name}': {message}"),
        )
    };
    let (width, height, pixels) = crate::mirror::with_scope(|| {
        let im = R::data()
            .and_then(|d| d.ptr("images"))
            .and_then(|images| images.named(name))
            .map_err(fail)?
            .ok_or_else(|| {
                CommandError::new(ErrorCode::NotFound, format!("Image '{name}' not found"))
            })?;
        if im.string("source").map_err(fail)? == "TILED" {
            return Err(fail("Image.pixels exposes only one UDIM tile".into()));
        }
        let size = im.array("size").map_err(fail)?;
        let pixels = im.pixels().map_err(fail)?;
        let [w, h] = size[..] else {
            return Err(fail("missing dimensions".into()));
        };
        let (w, h) = (w as u32, h as u32);
        if pixels.is_empty()
            || w.checked_mul(h).and_then(|n| n.checked_mul(4)) != Some(pixels.len() as u32)
        {
            return Err(fail("expected a nonempty RGBA pixel buffer".into()));
        }
        Ok((w, h, pixels))
    })?;
    // Blender stores the bottom row first. Flip once without colour conversion
    // or unpremultiplication, even for a transparent data channel.
    let rows = pixels.chunks_exact(width as usize * 4).rev();
    let mut tmp =
        tempfile::NamedTempFile::new_in(path.parent().unwrap()).map_err(|e| fail(e.to_string()))?;
    let file = tmp.as_file_mut();
    if format == "PNG" {
        let samples = rows.flatten().map(|x| f64::from(x.clamp(0., 1.)));
        if depth == 8 {
            let bytes: Vec<u8> = samples.map(|v| (v * 255.).round() as u8).collect();
            PngEncoder::new(file).write_image(&bytes, width, height, ExtendedColorType::Rgba8)
        } else {
            let words: Vec<u16> = samples.map(|v| (v * 65535.).round() as u16).collect();
            PngEncoder::new(file).write_image(
                bytemuck::cast_slice(&words),
                width,
                height,
                ExtendedColorType::Rgba16,
            )
        }
        .map_err(|e| fail(e.to_string()))?;
    } else {
        use exr::prelude::{Image, SpecificChannels, Vec2, WritableImage, f16};
        let size = (width as usize, height as usize);
        let rgba = |Vec2(x, y): Vec2<usize>| {
            let i = ((size.1 - 1 - y) * size.0 + x) * 4;
            (pixels[i], pixels[i + 1], pixels[i + 2], pixels[i + 3])
        };
        if depth == 16 {
            let channels = SpecificChannels::rgba(|p| {
                let (r, g, b, a) = rgba(p);
                (
                    f16::from_f32(r),
                    f16::from_f32(g),
                    f16::from_f32(b),
                    f16::from_f32(a),
                )
            });
            Image::from_channels(size, channels)
                .write()
                .to_unbuffered(file)
        } else {
            Image::from_channels(size, SpecificChannels::rgba(rgba))
                .write()
                .to_unbuffered(file)
        }
        .map_err(|e| fail(e.to_string()))?;
    }
    tmp.persist(path).map_err(|e| fail(e.to_string()))?;
    Ok(())
}

/// Write through Blender's save_render by default or encode raw data on request.
pub fn handle_save(ctx: &mut CommandContext<'_>, params: &Value) -> Result<Value, CommandError> {
    let started = Instant::now();
    let image = required_string(params, "image")?;
    // Already home-expanded by HandlerRegistry::dispatch.
    let path = std::path::absolute(required_string(params, "path")?.trim())
        .map_err(|e| invalid(format!("Invalid path: {e}"), "Pass an absolute file path."))?;
    if path.is_dir() {
        return Err(invalid(
            format!("Image save path is a directory: '{}'", path.display()),
            "Pass a file path including a supported extension, e.g. /tmp/atlas.png.",
        ));
    }
    let format = format_from_path(&path).ok_or_else(|| {
        invalid(
            format!(
                "Cannot tell the image format from '{}': the path must end in one of {EXTENSIONS}",
                path.display()
            ),
            "Use one of those extensions; the format follows from it.",
        )
    })?;
    let depth = raw_depth(params, format)?;
    // A write through a symbolic link goes to its target: the link itself is never replaced.
    let path = crate::file_rollback::resolve_link(&path).map_err(|e| {
        invalid(
            format!("Cannot write '{}': {e}", path.display()),
            "Pass a path whose links resolve.",
        )
    })?;
    // The file's previous state is kept first when a restore point needs it; an atomic run that
    // cannot keep it refuses the write before anything is touched.
    let tracked = ctx
        .state
        .before_file_write(&path, ctx.config.file_rollback_max_bytes)?;
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent).map_err(|e| {
            CommandError::new(
                ErrorCode::BlenderError,
                format!(
                    "Could not create output directory '{}': {e}",
                    parent.display()
                ),
            )
            .with_hint("Check that the destination is writable, or save to an existing directory.")
        })?;
    }
    let saved = if let Some(depth) = depth {
        save_raw(image, &path, format, depth)
    } else {
        ctx.engine.image_save(image,&path,format).map_err(|e| match e.code {
            blender_sys::BA_ERR_NOT_FOUND => map_shim_err(e)
                .with_hint("Pass the exact name of an image in bpy.data.images (D.images in a script)."),
            blender_sys::BA_ERR_INVALID_STATE => map_shim_err(e).with_hint(
                "The image has no pixels yet: bake into it, set Image.pixels, or load a file into it first.",
            ),
            _ => map_shim_err(e).with_hint("Check that the destination is writable and has free space."),
        })
    };
    if let Some(key) = &tracked {
        ctx.state.after_file_write(key);
    }
    saved?;
    let bytes = std::fs::metadata(&path).map(|m| m.len()).unwrap_or(0);
    Ok(json!({
        "path": path.to_string_lossy(),
        "format": format,
        "bytes": bytes,
        "elapsed_ms": (started.elapsed().as_secs_f64() * 1000.0 * 1000.0).round() / 1000.0,
    }))
}

pub fn register(reg: &mut HandlerRegistry) {
    reg.register("image.save", handle_save);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extension_picks_the_format() {
        for (path, format) in [
            ("/t/a.png", Some("PNG")),
            ("/t/a.PNG", Some("PNG")),
            ("/t/a.exr", Some("OPEN_EXR")),
            ("/t/a.jpg", Some("JPEG")),
            ("/t/a.jpeg", Some("JPEG")),
            ("/t/a.webp", Some("WEBP")),
            ("/t/a.tif", Some("TIFF")),
            ("/t/a.tiff", Some("TIFF")),
            ("/t/a.tga", None),
            ("/t/a", None),
        ] {
            assert_eq!(format_from_path(Path::new(path)), format, "{path}");
        }
    }
}
