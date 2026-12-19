//! CPU texture tools. The engine only receives bytes, never filesystem authority.
//! Capture the active script roots on the actor thread before doing any work.
use super::command_files::Files;
use crate::{CommandContext, HandlerRegistry, file_rollback};
use ba_imaging::texture::{self, Lighting, Mesh, PeriodHint, Region};
use ba_protocol::{CommandError, ErrorCode};
use serde_json::{Value, json};
use std::{
    path::{Path, PathBuf},
    time::Instant,
};

pub fn register(reg: &mut HandlerRegistry) {
    reg.register("texture.project", |ctx, p| run(ctx, p, "project"));
    reg.register("texture.delight", |ctx, p| run(ctx, p, "delight"));
    reg.register("texture.extract", |ctx, p| run(ctx, p, "extract"));
}

fn invalid(message: impl ToString) -> CommandError {
    CommandError::new(ErrorCode::ValidationError, message.to_string()).with_hint(
        "Check ba describe texture.project, texture.extract or texture.delight. In a script, set root and keep output paths inside it.",
    )
}

impl Files {
    fn destinations(
        &self,
        dir: &Path,
        maps: &[(&str, Vec<u8>)],
    ) -> Result<Vec<PathBuf>, CommandError> {
        let mut paths = std::collections::HashSet::new();
        let mut out = Vec::with_capacity(maps.len());
        for (name, _data) in maps {
            #[cfg(feature = "script")]
            if let Some(roots) = &self.roots
                && _data.len() as u64 > roots.max_bytes
            {
                return Err(invalid(format!(
                    "{name} exceeds config.script_max_source_bytes"
                )));
            }
            let dest = self.destination(&dir.join(name))?;
            let key = file_rollback::file_key(&dest).map_err(invalid)?;
            // Conservative case folding also catches absent aliases on
            // case-insensitive filesystems.
            if !paths.insert(key.to_string_lossy().to_lowercase()) {
                return Err(invalid("aliased texture outputs"));
            }
            out.push(dest);
        }
        Ok(out)
    }
}

fn parse_extract_size(p: &Value) -> Result<((u32, u32), bool), CommandError> {
    let Some(value) = p.get("size") else {
        return Ok(((1024, 1024), false));
    };
    if let Some(arr) = value.as_array() {
        if arr.len() != 2 {
            return Err(invalid("expected size as integer or [w, h]"));
        }
        let w = parse_u32(&arr[0], "size[0]")?;
        let h = parse_u32(&arr[1], "size[1]")?;
        return Ok(((w, h), true));
    }
    let n = parse_u32(value, "size")?;
    Ok(((n, n), false))
}

fn parse_period(p: &Value, tileable: bool) -> Result<PeriodHint, CommandError> {
    let Some(value) = p.get("period") else {
        return Ok(PeriodHint::Auto);
    };
    if !tileable {
        return Err(invalid("period requires tileable: true"));
    }
    if value.as_str() == Some("auto") {
        return Ok(PeriodHint::Auto);
    }
    if let Some(n) = value.as_f64() {
        if !n.is_finite() || !(2.0..=4096.0).contains(&n) {
            return Err(invalid("expected period in 2..=4096"));
        }
        return Ok(PeriodHint::Fixed([n, n]));
    }
    let arr = value
        .as_array()
        .filter(|a| a.len() == 2)
        .ok_or_else(|| invalid("expected period as \"auto\", N, or [px_x, px_y]"))?;
    let px = arr[0]
        .as_f64()
        .filter(|v| v.is_finite() && (2.0..=4096.0).contains(v))
        .ok_or_else(|| invalid("expected period[0] in 2..=4096"))?;
    let py = arr[1]
        .as_f64()
        .filter(|v| v.is_finite() && (2.0..=4096.0).contains(v))
        .ok_or_else(|| invalid("expected period[1] in 2..=4096"))?;
    Ok(PeriodHint::Fixed([px, py]))
}

fn parse_meters_per_px(p: &Value) -> Result<Option<f64>, CommandError> {
    match (p.get("meters_per_px"), p.get("scale_points")) {
        (Some(_), Some(_)) => Err(invalid("supply at most one of meters_per_px or scale_points")),
        (Some(v), None) => {
            let m = v
                .as_f64()
                .filter(|v| v.is_finite() && *v > 0.0)
                .ok_or_else(|| invalid("expected positive finite meters_per_px"))?;
            Ok(Some(m))
        }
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
                return Err(invalid("scale_points a and b must be distinct finite points"));
            }
            let mpp = meters / dist;
            if !mpp.is_finite() || mpp <= 0.0 {
                return Err(invalid("scale_points physical scale out of finite range"));
            }
            Ok(Some(mpp))
        }
        (None, None) => Ok(None),
    }
}

fn run(ctx: &mut CommandContext<'_>, p: &Value, op: &str) -> Result<Value, CommandError> {
    let start = Instant::now();
    let files = Files::current();
    let path = |key: &str, write| {
        files.path(
            Path::new(
                p[key]
                    .as_str()
                    .ok_or_else(|| invalid(format!("missing {key}")))?,
            ),
            write,
        )
    };
    let out = path("out", true)?;
    let input = path(if op == "project" { "mesh" } else { "image" }, false)?;
    let read = |path: &Path| files.read(path);
    let lighting = (op == "delight" || p["delight"] == true).then(|| Lighting {
        strength: p["strength"].as_f64().unwrap_or(0.85) as f32,
        specular_suppress: p["specular_suppress"].as_f64().unwrap_or(0.6) as f32,
    });
    let tile = p["tileable"] == true;
    let mut result = json!({"operation":op,"output":out});
    let mut coverage = None;
    let img = if op == "project" {
        let mesh = Mesh::load_with(&input, p["material"].as_str(), &read).map_err(invalid)?;
        let mask = p.get("mask").map(|_| path("mask", false)).transpose()?;
        let bake = texture::project_with(
            &mesh,
            &path("views", false)?,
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
        let decoded = texture::decode_oriented(&read(&input).map_err(invalid)?).map_err(invalid)?;
        let source_size = decoded.image.dimensions();
        result["source_size"] = json!(source_size);
        result["exif_orientation"] = json!(decoded.exif_orientation);
        let mut img = decoded.image;
        if op == "extract" {
            let region = match (p.get("box"), p.get("quad")) {
                (Some(coords), None) => {
                    let b: [f64; 4] =
                        serde_json::from_value(coords.clone()).map_err(invalid)?;
                    Region::Box(b)
                }
                (None, Some(coords)) => {
                    let [a, b, c, d, e, f, g, h]: [f64; 8] =
                        serde_json::from_value(coords.clone()).map_err(invalid)?;
                    Region::Quad([[a, b], [c, d], [e, f], [g, h]])
                }
                _ => return Err(invalid("supply exactly one box or quad")),
            };
            let (size, explicit_rect) = parse_extract_size(p)?;
            let keep_aspect = p["keep_aspect"] == true;
            if keep_aspect && explicit_rect {
                return Err(invalid("keep_aspect cannot be combined with explicit [w, h] size"));
            }
            let period = parse_period(p, tile)?;
            let meters_per_px = parse_meters_per_px(p)?;
            let (extracted, metrics) =
                texture::extract_region(&img, region, size, keep_aspect).map_err(invalid)?;
            if tile {
                texture::validate_period(period, extracted.dimensions()).map_err(invalid)?;
            }
            img = extracted;
            if let Some(settings) = lighting {
                texture::delight(&mut img, settings);
            }
            let span_scale = if tile {
                let tm = texture::tile_with(&mut img, period);
                result["seam_mae"] = json!(tm.seam_mae);
                tm.span_scale
            } else {
                [1.0, 1.0]
            };
            result["mean_srgb"] = json!(texture::mean_srgb(&img));
            result["source_px_per_texel"] = json!([
                metrics.source_px_per_texel[0] * span_scale[0],
                metrics.source_px_per_texel[1] * span_scale[1]
            ]);
            if let Some(mpp) = meters_per_px {
                let w_m = metrics.source_span[0] * span_scale[0] * mpp;
                let h_m = metrics.source_span[1] * span_scale[1] * mpp;
                if !w_m.is_finite() || w_m <= 0.0 || !h_m.is_finite() || h_m <= 0.0 {
                    return Err(invalid("tile_size_m out of finite positive range"));
                }
                result["tile_size_m"] = json!([w_m, h_m]);
            }
        } else if let Some(settings) = lighting {
            texture::delight(&mut img, settings);
        }
        img
    };
    let maps =
        texture::png_maps(&img, coverage.as_ref(), p["pbr"] == true, tile).map_err(invalid)?;
    // Check every leaf before writing the first map, including existing links.
    let destinations = files.destinations(&out, &maps)?;
    let written = transaction(ctx, |ctx| {
        destinations
            .iter()
            .zip(&maps)
            .map(|(dest, (_, bytes))| files.publish(ctx, "texture", dest, bytes))
            .collect::<Result<Vec<_>, _>>()
    })?;
    result["files"] = json!(written);
    result["maps"] = json!(maps.iter().map(|(name, _)| name).collect::<Vec<_>>());
    result["size"] = json!(img.dimensions());
    result["elapsed_ms"] = json!(start.elapsed().as_secs_f64() * 1000.);
    Ok(result)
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
    let Some(value) = p.get(key) else {
        return Ok(default);
    };
    parse_u32(value, key)
}

// Even a caught exception or an atomic:false script must leave a coherent pack.
// A nested point preserves the outer script's original preimages.
fn transaction<T>(
    ctx: &mut CommandContext<'_>,
    write: impl FnOnce(&mut CommandContext<'_>) -> Result<T, CommandError>,
) -> Result<T, CommandError> {
    let point = ctx.state.files.next_seq();
    let outer = ctx.state.file_run.replace(point);
    let result = write(ctx).map_err(|error| {
        match ctx
            .state
            .plan_files(point, ctx.config.file_rollback_max_bytes, true, false)
        {
            Ok(plan) => {
                let report = ctx.state.apply_files(plan);
                if report.not_restored.is_empty() && report.changed_outside.is_empty() {
                    error
                } else {
                    CommandError::new(
                        ErrorCode::InvalidState,
                        format!("{}; pack rollback incomplete", error.message),
                    )
                    .with_details(report.to_json())
                }
            }
            Err(e) => e,
        }
    });
    ctx.state.file_run = outer;
    ctx.state.forget_files();
    result
}