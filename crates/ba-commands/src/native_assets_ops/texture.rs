//! "texture.extract", "texture.delight" and "texture.project": the CPU texture
//! tools of `ba_imaging::texture`, fed bytes through the host's file authority.
use super::{
    NativeContext,
    files::{FileHost, Output},
};
use ba_imaging::texture::{self, Lighting, Mesh, PeriodHint, Region};
use ba_protocol::{CommandError, ErrorCode};
use serde_json::{Value, json};
use std::{collections::HashSet, path::Path, time::Instant};

pub fn project(ctx: &mut NativeContext<'_>, p: &Value) -> Result<Value, CommandError> {
    run(ctx.files, p, "project")
}

pub fn delight(ctx: &mut NativeContext<'_>, p: &Value) -> Result<Value, CommandError> {
    run(ctx.files, p, "delight")
}

pub fn extract(ctx: &mut NativeContext<'_>, p: &Value) -> Result<Value, CommandError> {
    run(ctx.files, p, "extract")
}

fn invalid(message: impl ToString) -> CommandError {
    CommandError::new(ErrorCode::ValidationError, message.to_string()).with_hint(
        "Check ba describe texture.project, texture.extract or texture.delight. In a script, set root and keep output paths inside it.",
    )
}

fn parse_u32(value: &Value, key: &str) -> Result<u32, CommandError> {
    let n = value
        .as_f64()
        .filter(|n| (0.0..=u32::MAX as f64).contains(n) && n.fract() == 0.)
        .ok_or_else(|| invalid(format!("expected an integer for {key}")))?;
    Ok(n as u32)
}

// The validator accepts integral JSON floats as well as integer literals.
fn integer(p: &Value, key: &str, default: u32) -> Result<u32, CommandError> {
    match p.get(key) {
        Some(value) => parse_u32(value, key),
        None => Ok(default),
    }
}

/// `size` as N (square, or the longer side with keep_aspect) or [w, h].
fn extract_size(p: &Value) -> Result<((u32, u32), bool), CommandError> {
    let Some(value) = p.get("size") else {
        return Ok(((1024, 1024), false));
    };
    if let Some(pair) = value.as_array() {
        let [w, h] = pair.as_slice() else {
            return Err(invalid("expected size as integer or [w, h]"));
        };
        return Ok(((parse_u32(w, "size[0]")?, parse_u32(h, "size[1]")?), true));
    }
    let n = parse_u32(value, "size")?;
    Ok(((n, n), false))
}

fn period(p: &Value, tileable: bool) -> Result<PeriodHint, CommandError> {
    let Some(value) = p.get("period") else {
        return Ok(PeriodHint::Auto);
    };
    if !tileable {
        return Err(invalid("period requires tileable: true"));
    }
    if value.as_str() == Some("auto") {
        return Ok(PeriodHint::Auto);
    }
    let in_range = |v: &Value, what: &str| {
        v.as_f64()
            .filter(|v| v.is_finite() && (2.0..=4096.0).contains(v))
            .ok_or_else(|| invalid(format!("expected {what} in 2..=4096")))
    };
    if value.is_number() {
        let n = in_range(value, "period")?;
        return Ok(PeriodHint::Fixed([n, n]));
    }
    let pair = value
        .as_array()
        .filter(|pair| pair.len() == 2)
        .ok_or_else(|| invalid("expected period as \"auto\", N, or [px_x, px_y]"))?;
    Ok(PeriodHint::Fixed([
        in_range(&pair[0], "period[0]")?,
        in_range(&pair[1], "period[1]")?,
    ]))
}

/// Metres per oriented source pixel, given directly or by two measured points.
fn meters_per_px(p: &Value) -> Result<Option<f64>, CommandError> {
    match (p.get("meters_per_px"), p.get("scale_points")) {
        (Some(_), Some(_)) => Err(invalid(
            "supply at most one of meters_per_px or scale_points",
        )),
        (Some(v), None) => v
            .as_f64()
            .filter(|v| v.is_finite() && *v > 0.0)
            .map(Some)
            .ok_or_else(|| invalid("expected positive finite meters_per_px")),
        (None, Some(v)) => {
            let a: [f64; 2] = serde_json::from_value(v["a"].clone()).map_err(invalid)?;
            let b: [f64; 2] = serde_json::from_value(v["b"].clone()).map_err(invalid)?;
            let meters = v["meters"]
                .as_f64()
                .filter(|m| m.is_finite() && *m > 0.0)
                .ok_or_else(|| invalid("expected positive finite scale_points.meters"))?;
            if !a.iter().chain(&b).all(|c| c.is_finite()) {
                return Err(invalid("scale_points coordinates must be finite"));
            }
            let dist = (b[0] - a[0]).hypot(b[1] - a[1]);
            if !dist.is_finite() || dist <= 1e-6 {
                return Err(invalid(
                    "scale_points a and b must be distinct finite points",
                ));
            }
            let scale = meters / dist;
            if !scale.is_finite() || scale <= 0.0 {
                return Err(invalid("scale_points physical scale out of finite range"));
            }
            Ok(Some(scale))
        }
        (None, None) => Ok(None),
    }
}

fn run(files: &mut dyn FileHost, p: &Value, op: &str) -> Result<Value, CommandError> {
    let start = Instant::now();
    let raw = |key: &str| {
        p[key]
            .as_str()
            .map(Path::new)
            .ok_or_else(|| invalid(format!("missing {key}")))
    };
    // The output directory; each map in it is a destination of its own.
    let out = files.locate(raw("out")?)?;
    if out.exists() && !out.is_dir() {
        return Err(invalid(format!("'{}' is not a directory", out.display())));
    }
    let source = |files: &dyn FileHost, key: &str| files.source(raw(key)?);
    let input = source(files, if op == "project" { "mesh" } else { "image" })?;
    let lighting = (op == "delight" || p["delight"] == true).then(|| Lighting {
        strength: p["strength"].as_f64().unwrap_or(0.85) as f32,
        specular_suppress: p["specular_suppress"].as_f64().unwrap_or(0.6) as f32,
    });
    let tile = p["tileable"] == true;
    let mut result = json!({"operation": op, "output": out});
    let mut coverage = None;
    let img = {
        // The engine receives bytes, never filesystem authority.
        let reader: &dyn FileHost = files;
        let read = |path: &Path| -> anyhow::Result<Vec<u8>> {
            let path = reader
                .source(path)
                .map_err(|e| anyhow::anyhow!(e.message))?;
            reader.read(&path).map_err(|e| anyhow::anyhow!(e.message))
        };
        if op == "project" {
            // The mesh loader trusts a glTF's accessors: check them first.
            let gltf = input
                .extension()
                .and_then(|ext| ext.to_str())
                .is_some_and(|ext| {
                    ext.eq_ignore_ascii_case("glb") || ext.eq_ignore_ascii_case("gltf")
                });
            if gltf {
                // Sixteen million vertices and indices: the loader keeps a
                // material name per triangle.
                super::gltf::precheck(&read(&input).map_err(invalid)?, 1 << 24).map_err(invalid)?;
            }
            // The loaders it hands the file to assert on what they parse: a
            // malformed mesh is a refusal here, not the end of the process.
            let loaded = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                Mesh::load_with(&input, p["material"].as_str(), &read)
            }));
            let mesh = loaded
                .map_err(|_| invalid("the mesh file is malformed"))?
                .map_err(invalid)?;
            let mask = p.get("mask").map(|_| source(reader, "mask")).transpose()?;
            let bake = texture::project_with(
                &mesh,
                &source(reader, "views")?,
                integer(p, "size", 2048)?,
                mask.as_deref(),
                lighting,
                integer(p, "gutter", 12)?,
                &read,
            )
            .map_err(|e| invalid(format!("{e:#}")))?;
            result["coverage_pct"] = json!(bake.coverage_pct);
            result["seam_mae"] = json!(bake.seam_mae);
            coverage = Some(bake.coverage);
            bake.albedo
        } else {
            let decoded =
                texture::decode_oriented(&read(&input).map_err(invalid)?).map_err(invalid)?;
            result["source_size"] = json!(decoded.image.dimensions());
            result["exif_orientation"] = json!(decoded.exif_orientation);
            let mut img = decoded.image;
            if op == "extract" {
                let region = match (p.get("box"), p.get("quad")) {
                    (Some(coords), None) => {
                        Region::Box(serde_json::from_value(coords.clone()).map_err(invalid)?)
                    }
                    (None, Some(coords)) => {
                        let [a, b, c, d, e, f, g, h]: [f64; 8] =
                            serde_json::from_value(coords.clone()).map_err(invalid)?;
                        Region::Quad([[a, b], [c, d], [e, f], [g, h]])
                    }
                    _ => return Err(invalid("supply exactly one box or quad")),
                };
                let (size, explicit) = extract_size(p)?;
                let keep_aspect = p["keep_aspect"] == true;
                if keep_aspect && explicit {
                    return Err(invalid(
                        "keep_aspect cannot be combined with explicit [w, h] size",
                    ));
                }
                let period = period(p, tile)?;
                let scale = meters_per_px(p)?;
                let (extracted, metrics) =
                    texture::extract_region(&img, region, size, keep_aspect).map_err(invalid)?;
                if tile {
                    texture::validate_period(period, extracted.dimensions()).map_err(invalid)?;
                }
                img = extracted;
                if let Some(settings) = lighting {
                    texture::delight(&mut img, settings);
                }
                let span = if tile {
                    let quilt = texture::tile_with(&mut img, period);
                    result["seam_mae"] = json!(quilt.seam_mae);
                    quilt.span_scale
                } else {
                    [1.0, 1.0]
                };
                result["mean_srgb"] = json!(texture::mean_srgb(&img));
                result["source_px_per_texel"] = json!([
                    metrics.source_px_per_texel[0] * span[0],
                    metrics.source_px_per_texel[1] * span[1]
                ]);
                if let Some(scale) = scale {
                    let size_m = [
                        metrics.source_span[0] * span[0] * scale,
                        metrics.source_span[1] * span[1] * scale,
                    ];
                    if !size_m.iter().all(|v| v.is_finite() && *v > 0.0) {
                        return Err(invalid("tile_size_m out of finite positive range"));
                    }
                    result["tile_size_m"] = json!(size_m);
                }
            } else if let Some(settings) = lighting {
                texture::delight(&mut img, settings);
            }
            img
        }
    };
    let maps =
        texture::png_maps(&img, coverage.as_ref(), p["pbr"] == true, tile).map_err(invalid)?;
    // Every leaf is checked before the first map is written, and the pack is
    // published whole or not at all.
    let mut seen = HashSet::new();
    let mut outputs = Vec::with_capacity(maps.len());
    let mut written = Vec::with_capacity(maps.len());
    let names: Vec<&str> = maps.iter().map(|(name, _)| *name).collect();
    for (name, bytes) in maps {
        let destination = files.destination(&out.join(name))?;
        // Case folding also catches aliases on case-insensitive filesystems.
        if !seen.insert(destination.to_string_lossy().to_lowercase()) {
            return Err(invalid("aliased texture outputs"));
        }
        written.push(destination.clone());
        outputs.push(Output::bytes(destination, bytes));
    }
    files.publish(outputs)?;
    result["files"] = json!(written);
    result["maps"] = json!(names);
    result["size"] = json!(img.dimensions());
    result["elapsed_ms"] = json!(start.elapsed().as_secs_f64() * 1000.);
    Ok(result)
}
