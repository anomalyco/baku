//! The image.diff and image.stats look-dev requests as JSON, shared by the
//! daemon and the local CLI. File access stays with the caller.

use super::{
    DiffOptions, Frame, Region, Space, SpaceChoice, StatsOptions, crop_sheet, diff, grid_regions,
    heatmap, load_bytes, mask_from, stats,
};
use crate::stats::Mask;
use serde_json::{Value, json};
use std::path::{Path, PathBuf};
use std::time::Instant;

/// The caller's file authority: a script's root, or the plain filesystem.
pub trait Files {
    /// The resolved path and its bytes.
    fn read(&mut self, path: &str) -> Result<(PathBuf, Vec<u8>), String>;
    /// Publish `bytes` at `path`; the path written.
    fn write(&mut self, path: &str, bytes: Vec<u8>) -> Result<PathBuf, String>;
}

/// Parameters that only the look-dev statistics take.
const STATS_KEYS: [&str; 8] = [
    "grid",
    "patches",
    "highpass_radius",
    "profile_x",
    "profile_y",
    "profile_bins",
    "id_value",
    "space",
];

/// Whether an image.diff request is the float comparison (actual, reference).
pub fn wants_diff(params: &Value) -> bool {
    params.get("actual").is_some() || params.get("reference").is_some()
}

/// Whether an image.stats request asks for regions, high-pass or profiles.
pub fn wants_stats(params: &Value) -> bool {
    STATS_KEYS.iter().any(|k| params.get(*k).is_some())
        || params["mask"]
            .as_str()
            .is_some_and(|m| m.parse::<Mask>().is_err())
}

fn text<'a>(params: &'a Value, key: &str) -> Result<Option<&'a str>, String> {
    match params.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(s)) if !s.is_empty() => Ok(Some(s)),
        Some(_) => Err(format!("{key} expects a non-empty string")),
    }
}

fn number(
    params: &Value,
    key: &str,
    range: std::ops::RangeInclusive<f64>,
) -> Result<Option<f64>, String> {
    match params.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(v) => v
            .as_f64()
            .filter(|n| range.contains(n))
            .map(Some)
            .ok_or_else(|| {
                format!(
                    "{key} expects a number in {}..{}",
                    range.start(),
                    range.end()
                )
            }),
    }
}

fn grid(params: &Value) -> Result<Option<[u32; 2]>, String> {
    match params.get("grid") {
        None | Some(Value::Null) => Ok(None),
        Some(Value::Array(v)) if v.len() == 2 => {
            let cell = |v: &Value| {
                v.as_u64()
                    .filter(|n| (1..=4096).contains(n))
                    .map(|n| n as u32)
            };
            match (cell(&v[0]), cell(&v[1])) {
                (Some(c), Some(r)) => Ok(Some([c, r])),
                _ => Err("grid expects [cols, rows] of positive integers".into()),
            }
        }
        Some(_) => Err("grid expects [cols, rows]".into()),
    }
}

fn space(params: &Value) -> Result<SpaceChoice, String> {
    text(params, "space")?.map_or(Ok(SpaceChoice::Auto), str::parse)
}

fn open(files: &mut dyn Files, path: &str) -> Result<(PathBuf, Vec<u8>), String> {
    files.read(path)
}

fn png(image: &image::RgbImage) -> Result<Vec<u8>, String> {
    crate::encode_png_rgb8(image)
}

/// Run on a few workers of its own: a probe is short, and waking every core
/// of a busy machine costs more than it returns.
fn pooled<T: Send>(work: impl FnOnce() -> T + Send) -> T {
    let threads = std::thread::available_parallelism()
        .map_or(1, usize::from)
        .min(8);
    match rayon::ThreadPoolBuilder::new().num_threads(threads).build() {
        Ok(pool) => pool.install(work),
        Err(_) => work(),
    }
}

fn ms(start: Instant) -> f64 {
    (start.elapsed().as_secs_f64() * 1e5).round() / 100.
}

/// image.diff {actual, reference, ...}.
pub fn run_diff(params: &Value, files: &mut dyn Files) -> Result<Value, String> {
    let start = Instant::now();
    let need = |key: &str| text(params, key)?.ok_or_else(|| format!("{key} is required"));
    let (actual_raw, reference_raw) = (need("actual")?, need("reference")?);
    let mut options = DiffOptions::default();
    if let Some(g) = grid(params)? {
        options.grid = g;
    }
    if let Some(n) = number(params, "worst_tiles", 0.0..=64.)? {
        options.worst_tiles = n as usize;
    }
    if let Some(t) = number(params, "threshold", 0.0..=1e6)? {
        options.threshold = t as f32;
    }
    let gain = number(params, "gain", 0.01..=1e4)?.unwrap_or(3.) as f32;
    let id = number(params, "id_value", -16777216.0..=16777216.)?;
    let choice = space(params)?;
    // Read through the caller's authority in order, then decode side by side.
    let (actual_path, actual_bytes) = open(files, actual_raw)?;
    let (reference_path, reference_bytes) = open(files, reference_raw)?;
    let mut masks = Vec::new();
    for key in ["mask", "reference_mask"] {
        if let Some(raw) = text(params, key)? {
            masks.push((key, open(files, raw)?));
        }
    }
    if masks
        .first()
        .is_some_and(|(key, _)| *key == "reference_mask")
    {
        return Err(
            "reference_mask needs mask: the two are the silhouettes of actual and reference".into(),
        );
    }
    if id.is_some() && masks.is_empty() {
        return Err("id_value selects a value of mask: pass mask too (an id AOV)".into());
    }
    let (crop_out, heatmap_out) = (text(params, "crop_out")?, text(params, "heatmap_out")?);
    // Decode, measure and draw on the probe's own workers; files stay with the caller.
    let (result, sheet, map) = pooled(|| -> Result<_, String> {
        let (actual, reference) = rayon::join(
            || load_bytes(&actual_path, &actual_bytes),
            || load_bytes(&reference_path, &reference_bytes),
        );
        let (mut actual, mut reference) = (actual?, reference?);
        Frame::unify(&mut actual, &mut reference, choice);
        let size = (actual.width, actual.height);
        let masks = masks
            .iter()
            .map(|(_, (path, bytes))| mask_from(&load_bytes(path, bytes)?, id, size))
            .collect::<Result<Vec<_>, String>>()?;
        // Two masks are a silhouette pair; the errors cover their union.
        let union: Option<Vec<bool>> = match &masks[..] {
            [a, r] => Some(a.iter().zip(r).map(|(a, r)| *a || *r).collect()),
            _ => None,
        };
        let roi = union.as_deref().or(masks.first().map(Vec::as_slice));
        let shapes = match &masks[..] {
            [a, r] => Some((a.as_slice(), r.as_slice())),
            _ => None,
        };
        let result = diff(&actual, &reference, roi, shapes, &options)?;
        let sheet = match crop_out {
            Some(_) if !result.tiles.is_empty() => {
                Some(png(&crop_sheet(&actual, &reference, &result.tiles, gain))?)
            }
            _ => None,
        };
        let map = match heatmap_out {
            Some(_) => Some(png(&heatmap(&actual, &reference, roi, gain))?),
            None => None,
        };
        Ok((result, sheet, map))
    })?;
    let mut out = serde_json::to_value(&result).map_err(|e| e.to_string())?;
    out["actual"] = json!(actual_raw);
    out["reference"] = json!(reference_raw);
    if let Some(path) = crop_out {
        out["crop_out"] = match sheet {
            Some(bytes) => json!(files.write(path, bytes)?),
            None => Value::Null,
        };
    }
    if let (Some(path), Some(bytes)) = (heatmap_out, map) {
        out["heatmap_out"] = json!(files.write(path, bytes)?);
    }
    out["elapsed_ms"] = json!(ms(start));
    Ok(out)
}

/// image.stats {path, grid | patches, ...}.
pub fn run_stats(params: &Value, files: &mut dyn Files) -> Result<Value, String> {
    let start = Instant::now();
    for key in ["paths", "box", "luma_above", "luma_below"] {
        if params.get(key).is_some() {
            return Err(format!(
                "{key} belongs to the sRGB8 statistics; with grid, patches, highpass_radius or profiles pass one path and patches instead"
            ));
        }
    }
    let raw = text(params, "path")?.ok_or("path is required")?;
    let mut options = StatsOptions::default();
    if let Some(r) = number(params, "highpass_radius", 1.0..=256.)? {
        options.highpass_radius = r as u32;
    }
    options.profile_y = number(params, "profile_y", 0.0..=1e6)?;
    options.profile_x = number(params, "profile_x", 0.0..=1e6)?;
    if let Some(bins) = number(params, "profile_bins", 1.0..=64.)? {
        options.profile_bins = bins as usize;
    }
    let id = number(params, "id_value", -16777216.0..=16777216.)?;
    let (path, bytes) = open(files, raw)?;
    let mask_text = text(params, "mask")?;
    let predicate = mask_text.and_then(|m| m.parse::<Mask>().ok());
    let mask_file = match (mask_text, &predicate) {
        (Some(m), None) => Some(open(files, m)?),
        _ => None,
    };
    if id.is_some() && mask_file.is_none() {
        return Err("id_value selects a value of mask: pass mask too (an id AOV)".into());
    }
    let choice = space(params)?;
    let grid = grid(params)?;
    let result = pooled(|| -> Result<_, String> {
        let mut frame = load_bytes(&path, &bytes)?;
        match choice {
            SpaceChoice::Auto => {}
            SpaceChoice::Display => frame.convert(Space::Display),
            SpaceChoice::Linear => frame.convert(Space::Linear),
        }
        let patches = match params.get("patches") {
            None | Some(Value::Null) => None,
            Some(v) => Some(
                serde_json::from_value::<Vec<Region>>(v.clone())
                    .map_err(|e| format!("patches expects [{{name,x,y,w,h}}]: {e}"))?,
            ),
        };
        options.regions = match (patches, grid) {
            (Some(_), Some(_)) => return Err("pass patches or grid, not both".into()),
            (Some(patches), None) => patches,
            (None, Some(grid)) => grid_regions(frame.width, frame.height, grid)?,
            (None, None) => Vec::new(),
        };
        let size = (frame.width, frame.height);
        let mask = match (mask_file, predicate) {
            (Some((path, bytes)), _) => Some(mask_from(&load_bytes(&path, &bytes)?, id, size)?),
            (None, Some(predicate)) => {
                // The predicate's 0..255 thresholds apply to display bytes.
                let mut shown = frame.clone();
                shown.convert(Space::Display);
                let byte = |v: f32| (v.clamp(0., 1.) * 255.).round() as u8;
                Some(
                    shown
                        .rgb
                        .iter()
                        .map(|p| predicate.matches(p.map(byte)))
                        .collect(),
                )
            }
            (None, None) => None,
        };
        stats(&frame, mask.as_deref(), &options)
    })?;
    let mut out = serde_json::to_value(&result).map_err(|e| e.to_string())?;
    out["path"] = json!(raw);
    out["elapsed_ms"] = json!(ms(start));
    Ok(out)
}

/// Direct filesystem access for the local CLI.
pub struct Disk;

impl Files for Disk {
    fn read(&mut self, path: &str) -> Result<(PathBuf, Vec<u8>), String> {
        let bytes = std::fs::read(path).map_err(|e| format!("{path}: {e}"))?;
        Ok((PathBuf::from(path), bytes))
    }

    fn write(&mut self, path: &str, bytes: Vec<u8>) -> Result<PathBuf, String> {
        let target = Path::new(path);
        let fail = |e: std::io::Error| format!("{path}: {e}");
        // Never write through a link or over a directory.
        if let Ok(meta) = std::fs::symlink_metadata(target)
            && !meta.is_file()
        {
            return Err(format!("{path} exists and is not a regular file"));
        }
        if let Some(parent) = target.parent().filter(|p| !p.as_os_str().is_empty()) {
            std::fs::create_dir_all(parent).map_err(fail)?;
        }
        // A private new file beside the target: never through a link left in its place.
        let stamp = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.subsec_nanos());
        let temp = target.with_extension(format!("tmp-{}-{stamp}", std::process::id()));
        let mut file = std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&temp)
            .map_err(fail)?;
        std::io::Write::write_all(&mut file, &bytes).map_err(|e| {
            let _ = std::fs::remove_file(&temp);
            fail(e)
        })?;
        drop(file);
        std::fs::rename(&temp, target).map_err(|e| {
            let _ = std::fs::remove_file(&temp);
            fail(e)
        })?;
        Ok(target.to_owned())
    }
}
