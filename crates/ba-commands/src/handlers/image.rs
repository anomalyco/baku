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

/// PNG stores 16-bit samples in network order. Explicit finish is part
/// of the transaction: Drop would discard a failed IEND or flush.
fn write_png(
    file: impl std::io::Write,
    width: u32,
    height: u32,
    depth: u32,
    pixels: &[f32],
) -> Result<(), png::EncodingError> {
    let mut encoder = png::Encoder::new(file, width, height);
    encoder.set_color(png::ColorType::Rgba);
    encoder.set_depth(if depth == 8 {
        png::BitDepth::Eight
    } else {
        png::BitDepth::Sixteen
    });
    let mut writer = encoder.write_header()?;
    let samples = pixels
        .chunks_exact(width as usize * 4)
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
    writer.write_image_data(&bytes)?;
    writer.finish()
}

fn save_raw(name: &str, path: &Path, format: &str, depth: u32) -> Result<(), CommandError> {
    use crate::handlers::asset::rna::R;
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
    let (tmp, file) = crate::file_rollback::new_sibling(path).map_err(|e| fail(e.to_string()))?;
    let result = (|| {
        use std::io::Write;
        let mut file = std::io::BufWriter::new(file);
        if format == "PNG" {
            write_png(&mut file, width, height, depth, &pixels).map_err(|e| fail(e.to_string()))?;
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
                    .to_buffered(&mut file)
            } else {
                Image::from_channels(size, SpecificChannels::rgba(rgba))
                    .write()
                    .to_buffered(&mut file)
            }
            .map_err(|e| fail(e.to_string()))?;
        }
        file.flush().map_err(|e| fail(e.to_string()))?;
        drop(file);
        if crate::file_rollback::in_place(path) {
            let mut src = std::fs::File::open(&tmp).map_err(|e| fail(e.to_string()))?;
            crate::file_rollback::copy_in_place(path, &mut src).map_err(|(e, staged)| {
                if let Some(file) = staged {
                    let _ = std::fs::remove_file(file);
                }
                fail(e)
            })?;
            drop(src);
            std::fs::remove_file(&tmp).map_err(|e| fail(e.to_string()))
        } else {
            ba_protocol::platform::replace_file(&tmp, path).map_err(|e| fail(e.to_string()))
        }
    })();
    if result.is_err() {
        let _ = std::fs::remove_file(tmp);
    }
    result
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

// Resolve every directory before glob expansion, including a wildcard
// directory, and read each match through the same authority as texture.*.
fn measure(p: &Value, diff: bool) -> Result<Value, CommandError> {
    use super::command_files::Files;
    use ba_imaging::stats::{DiffFrame, StatsOptions, stats_bytes};
    let fail = |s: String| invalid(s, "See ba describe image.stats or image.diff.");
    let files = Files::current();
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
        let path = files.path(
            Path::new(
                raw.as_str()
                    .ok_or_else(|| fail("Expected image path".into()))?,
            ),
            false,
        )?;
        if batch {
            let matches = ba_imaging::sequence::expand_checked(
                path.to_str().ok_or_else(|| fail("Invalid path".into()))?,
                |p| files.path(p, false).map(|_| ()).map_err(|e| e.message),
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
        let data = files.read(path).map_err(|e| fail(e.to_string()))?;
        let mut row = if diff {
            let frame = DiffFrame::from_bytes(path, &data).map_err(fail)?;
            let Some(last) = previous.replace(frame) else {
                continue;
            };
            let result = last
                .compare(previous.as_ref().unwrap(), crop, threshold)
                .map_err(fail)?;
            let mut row = json!(result);
            row["a"] = json!(paths[i - 1]);
            row["b"] = json!(path);
            row
        } else {
            let mut row = json!(stats_bytes(path, &data, &options).map_err(fail)?);
            row["path"] = json!(path);
            row
        };
        row["space"] = json!("srgb8");
        out.push(row);
    }
    if batch {
        Ok(json!({"results":out}))
    } else {
        out.pop().ok_or_else(|| fail("No image".into()))
    }
}

/// The float probes read and publish through the same authority as measure.
struct ProbeFiles<'a, 'b> {
    ctx: &'a mut CommandContext<'b>,
    files: super::command_files::Files,
    op: &'static str,
}

impl ba_imaging::probe::command::Files for ProbeFiles<'_, '_> {
    fn read(&mut self, path: &str) -> Result<(std::path::PathBuf, Vec<u8>), String> {
        let full = self
            .files
            .path(Path::new(path), false)
            .map_err(|e| e.message)?;
        let bytes = self
            .files
            .read(&full)
            .map_err(|e| format!("{}: {e}", full.display()))?;
        Ok((full, bytes))
    }

    fn write(&mut self, path: &str, bytes: Vec<u8>) -> Result<std::path::PathBuf, String> {
        let target = self
            .files
            .destination(Path::new(path))
            .map_err(|e| e.message)?;
        self.files
            .publish(self.ctx, self.op, &target, &bytes)
            .map_err(|e| e.message)
    }
}

fn probe(ctx: &mut CommandContext<'_>, p: &Value, diff: bool) -> Result<Value, CommandError> {
    use ba_imaging::probe::command::{run_diff, run_stats};
    let mut files = ProbeFiles {
        ctx,
        files: super::command_files::Files::current(),
        op: if diff { "image.diff" } else { "image.stats" },
    };
    if diff {
        run_diff(p, &mut files)
    } else {
        run_stats(p, &mut files)
    }
    .map_err(|e| invalid(e, "See ba describe image.stats or image.diff."))
}

pub fn register(reg: &mut HandlerRegistry) {
    use ba_imaging::probe::command::{wants_diff, wants_stats};
    reg.register("image.stats", |ctx, p| {
        if wants_stats(p) {
            probe(ctx, p, false)
        } else {
            measure(p, false)
        }
    });
    reg.register("image.diff", |ctx, p| {
        if wants_diff(p) {
            probe(ctx, p, true)
        } else {
            measure(p, true)
        }
    });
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

    #[test]
    fn raw_png_flush_failure_is_not_success() {
        struct Broken;
        impl std::io::Write for Broken {
            fn write(&mut self, b: &[u8]) -> std::io::Result<usize> {
                Ok(b.len())
            }
            fn flush(&mut self) -> std::io::Result<()> {
                Err(std::io::Error::other("disk full"))
            }
        }
        assert!(
            write_png(Broken, 1, 1, 8, &[0.; 4])
                .unwrap_err()
                .to_string()
                .contains("disk full")
        );
    }
}
