//! Strict native-Rust hard oracles for `ba-bench eval`.
//!
//! Zero external JSON crate, zero Python, zero JS, zero `ffmpeg`/`ffprobe`. Uses
//! `image`, `exr`, `ba_commands::NativeEngine`, `ba_data_abi::ext::native_v2`, the
//! in-memory `opencode::parse_json` (strictly for external glTF 2.0 JSON chunks
//! and `ba` CLI stdout envelopes), and direct binary container parsing.

use super::opencode::{JVal, parse_json};
use super::scorecard::{DaemonLeakSummary, OracleCheck};
use ba_commands::NativeEngine;
use ba_core::dom::Kind;
use exr::prelude::read_first_flat_layer_from_file;
use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

#[derive(Debug, Clone, PartialEq)]
pub struct PngStats {
    pub width: u32,
    pub height: u32,
    pub mean_luma: f64,
    pub luma_stddev: f64,
    /// Channel-difference stddev so flat greyscale renders fail color checks.
    pub color_stddev: f64,
    pub non_black_frac: f64,
    /// Mean RGB computed over non-black pixels (`luma > 0.02`).
    pub active_mean_rgb: [f64; 3],
}

pub fn inspect_png(path: &Path) -> Result<PngStats, String> {
    if !path.is_file() {
        return Err(format!("missing PNG at {}", path.display()));
    }
    let img = image::open(path)
        .map_err(|e| format!("decode PNG {}: {e}", path.display()))?
        .to_rgb8();
    let (width, height) = img.dimensions();
    let n = (width as usize) * (height as usize);
    if n == 0 {
        return Err(format!("empty PNG {}", path.display()));
    }
    let mut sum_luma = 0.0f64;
    let mut sum_luma_sq = 0.0f64;
    let mut sum_rg = 0.0f64;
    let mut sum_rg_sq = 0.0f64;
    let mut sum_rb = 0.0f64;
    let mut sum_rb_sq = 0.0f64;
    let mut non_black = 0usize;
    let mut act_r = 0.0f64;
    let mut act_g = 0.0f64;
    let mut act_b = 0.0f64;

    for px in img.pixels() {
        let r = px[0] as f64 / 255.0;
        let g = px[1] as f64 / 255.0;
        let b = px[2] as f64 / 255.0;
        let luma = 0.2126 * r + 0.7152 * g + 0.0722 * b;
        sum_luma += luma;
        sum_luma_sq += luma * luma;
        let rg = r - g;
        let rb = r - b;
        sum_rg += rg;
        sum_rg_sq += rg * rg;
        sum_rb += rb;
        sum_rb_sq += rb * rb;
        if luma > 0.02 {
            non_black += 1;
            act_r += r;
            act_g += g;
            act_b += b;
        }
    }
    let nf = n as f64;
    let mean_luma = sum_luma / nf;
    let luma_var = (sum_luma_sq / nf - mean_luma * mean_luma).max(0.0);
    let mean_rg = sum_rg / nf;
    let mean_rb = sum_rb / nf;
    let rg_var = (sum_rg_sq / nf - mean_rg * mean_rg).max(0.0);
    let rb_var = (sum_rb_sq / nf - mean_rb * mean_rb).max(0.0);
    let color_stddev = ((rg_var + rb_var) * 0.5).sqrt();
    let active_mean_rgb = if non_black > 0 {
        let nb = non_black as f64;
        [act_r / nb, act_g / nb, act_b / nb]
    } else {
        [0.0, 0.0, 0.0]
    };
    Ok(PngStats {
        width,
        height,
        mean_luma,
        luma_stddev: luma_var.sqrt(),
        color_stddev,
        non_black_frac: non_black as f64 / nf,
        active_mean_rgb,
    })
}

pub fn png_mae(a: &Path, b: &Path) -> Result<f64, String> {
    let ia = image::open(a)
        .map_err(|e| format!("decode PNG {}: {e}", a.display()))?
        .to_rgb8();
    let ib = image::open(b)
        .map_err(|e| format!("decode PNG {}: {e}", b.display()))?
        .to_rgb8();
    if ia.dimensions() != ib.dimensions() {
        return Err(format!(
            "PNG dimension mismatch: {:?} vs {:?}",
            ia.dimensions(),
            ib.dimensions()
        ));
    }
    let n = (ia.width() as usize) * (ia.height() as usize);
    if n == 0 {
        return Err("empty PNG".to_string());
    }
    let mut sum = 0.0f64;
    for (pa, pb) in ia.pixels().zip(ib.pixels()) {
        for c in 0..3 {
            sum += (pa[c] as f64 - pb[c] as f64).abs() / 255.0;
        }
    }
    Ok(sum / (n * 3) as f64)
}

/// Fraction of pixels in the central 70%×70% of `path` that are strongly warm/red
/// (used to verify the crimson/orange `Hero` is actually visible in-frame).
pub fn png_center_warm_frac(path: &Path) -> Result<f64, String> {
    let img = image::open(path)
        .map_err(|e| format!("decode PNG {}: {e}", path.display()))?
        .to_rgb8();
    let (w, h) = img.dimensions();
    if w < 8 || h < 8 {
        return Err(format!("PNG too small: {w}x{h}"));
    }
    let x0 = (w as f64 * 0.15) as u32;
    let x1 = (w as f64 * 0.85) as u32;
    let y0 = (h as f64 * 0.15) as u32;
    let y1 = (h as f64 * 0.85) as u32;
    let mut total = 0usize;
    let mut warm = 0usize;
    for y in y0..y1 {
        for x in x0..x1 {
            let px = img.get_pixel(x, y);
            let r = px[0] as f64 / 255.0;
            let g = px[1] as f64 / 255.0;
            let b = px[2] as f64 / 255.0;
            total += 1;
            if r > 0.25 && (r - b) > 0.15 && (r - g) > 0.08 {
                warm += 1;
            }
        }
    }
    Ok(if total > 0 {
        warm as f64 / total as f64
    } else {
        0.0
    })
}

pub fn check_png_non_blank(
    name: &str,
    path: &Path,
    min_dim: u32,
    min_luma: f64,
    min_luma_stddev: f64,
) -> OracleCheck {
    match inspect_png(path) {
        Ok(s) => {
            if s.width < min_dim || s.height < min_dim {
                return OracleCheck::fail(
                    name,
                    format!("{}x{} smaller than {min_dim}x{min_dim}", s.width, s.height),
                );
            }
            if s.mean_luma < min_luma || s.luma_stddev < min_luma_stddev || s.non_black_frac < 0.05
            {
                return OracleCheck::fail(
                    name,
                    format!(
                        "{}x{} mean_luma={:.4} (need >= {min_luma:.4}), luma_std={:.4} (need >= {min_luma_stddev:.4}), non_black={:.3}",
                        s.width, s.height, s.mean_luma, s.luma_stddev, s.non_black_frac
                    ),
                );
            }
            OracleCheck::pass(
                name,
                format!(
                    "{}x{} mean_luma={:.4}, luma_std={:.4}, color_std={:.4}, non_black={:.3}",
                    s.width, s.height, s.mean_luma, s.luma_stddev, s.color_stddev, s.non_black_frac
                ),
            )
        }
        Err(e) => OracleCheck::fail(name, e),
    }
}

/// Verify a baked tangent-space normal map PNG (non-empty and blue-dominant on
/// active UV texels, with visible non-flat variation or valid `(0.5, 0.5, 1.0)` baseline).
pub fn check_normal_map_png(name: &str, path: &Path, min_dim: u32) -> OracleCheck {
    match inspect_png(path) {
        Ok(s) => {
            if s.width < min_dim || s.height < min_dim {
                return OracleCheck::fail(
                    name,
                    format!("{}x{} smaller than {min_dim}x{min_dim}", s.width, s.height),
                );
            }
            let [r, g, b] = s.active_mean_rgb;
            if s.non_black_frac < 0.05 || b < 0.55 || b < r || b < g {
                return OracleCheck::fail(
                    name,
                    format!(
                        "{}x{} does not look like a tangent-space normal map: non_black={:.3}, active_rgb=({r:.3},{g:.3},{b:.3})",
                        s.width, s.height, s.non_black_frac
                    ),
                );
            }
            OracleCheck::pass(
                name,
                format!(
                    "{}x{} tangent normal map ok: non_black={:.3}, active_rgb=({r:.3},{g:.3},{b:.3}), luma_std={:.4}",
                    s.width, s.height, s.non_black_frac, s.luma_stddev
                ),
            )
        }
        Err(e) => OracleCheck::fail(name, e),
    }
}

pub fn check_blood_file(name: &str, path: &Path, required_all: &[&str]) -> OracleCheck {
    let text = match fs::read_to_string(path) {
        Ok(t) => t,
        Err(e) => return OracleCheck::fail(name, format!("read {}: {e}", path.display())),
    };
    if text.trim().is_empty() {
        return OracleCheck::fail(name, format!("{} is empty", path.display()));
    }
    if !text.contains("pub fn run") || !text.contains("baku") {
        return OracleCheck::fail(
            name,
            format!("{} missing `pub fn run` or `baku`", path.display()),
        );
    }
    let missing: Vec<&str> = required_all
        .iter()
        .copied()
        .filter(|tok| !text.contains(tok))
        .collect();
    if !missing.is_empty() {
        return OracleCheck::fail(
            name,
            format!("{} missing required tokens: {missing:?}", path.display()),
        );
    }
    OracleCheck::pass(
        name,
        format!("{} valid ({} bytes)", path.display(), text.len()),
    )
}

/// Verify a binary glTF 2.0 (`.glb`) container header and chunk framing.
#[cfg_attr(not(test), allow(dead_code))]
pub fn check_glb_v2(name: &str, path: &Path) -> OracleCheck {
    let bytes = match fs::read(path) {
        Ok(b) => b,
        Err(e) => return OracleCheck::fail(name, format!("read {}: {e}", path.display())),
    };
    if bytes.len() < 20 {
        return OracleCheck::fail(name, format!("GLB too small: {} bytes", bytes.len()));
    }
    if &bytes[0..4] != b"glTF" {
        return OracleCheck::fail(name, format!("bad GLB magic: {:?}", &bytes[0..4]));
    }
    let version = u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]);
    if version != 2 {
        return OracleCheck::fail(name, format!("expected GLB version 2, got {version}"));
    }
    let total_len = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]) as usize;
    if total_len != bytes.len() {
        return OracleCheck::fail(
            name,
            format!(
                "GLB header length {total_len} != actual file length {}",
                bytes.len()
            ),
        );
    }
    let mut off = 12usize;
    let mut chunks = 0usize;
    while off < bytes.len() {
        if off + 8 > bytes.len() {
            return OracleCheck::fail(name, format!("truncated GLB chunk header at offset {off}"));
        }
        let chunk_len =
            u32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]])
                as usize;
        let next = match off.checked_add(8).and_then(|v| v.checked_add(chunk_len)) {
            Some(v) if v <= bytes.len() => v,
            _ => {
                return OracleCheck::fail(
                    name,
                    format!("GLB chunk at {off} (len {chunk_len}) exceeds file bounds"),
                );
            }
        };
        if chunks == 0 && chunk_len == 0 {
            return OracleCheck::fail(name, "GLB first chunk is empty");
        }
        chunks += 1;
        off = next;
    }
    if bytes.len() < 64 {
        return OracleCheck::fail(name, format!("GLB unexpectedly tiny: {} bytes", bytes.len()));
    }
    OracleCheck::pass(
        name,
        format!("glTF v2, {} bytes, {chunks} chunk(s)", bytes.len()),
    )
}

/// Deep binary glTF 2.0 (`.glb`) validator (pure-Rust in-memory parser).
/// Verifies header, 4-byte chunk alignment, `JSON` chunk 0, `BIN\0` chunk 1,
/// `asset.version == "2.0"`, non-empty `meshes` with `POSITION`, buffer bounds,
/// and optional `TEXCOORD_0` UV and `materials` presence.
pub fn check_glb_v2_deep(
    name: &str,
    path: &Path,
    require_uv: bool,
    require_material: bool,
) -> OracleCheck {
    let bytes = match fs::read(path) {
        Ok(b) => b,
        Err(e) => return OracleCheck::fail(name, format!("read {}: {e}", path.display())),
    };
    if bytes.len() < 20 || &bytes[0..4] != b"glTF" {
        return OracleCheck::fail(name, format!("invalid GLB header ({} bytes)", bytes.len()));
    }
    let version = u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]);
    if version != 2 {
        return OracleCheck::fail(name, format!("expected GLB version 2, got {version}"));
    }
    let total_len = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]) as usize;
    if total_len != bytes.len() {
        return OracleCheck::fail(
            name,
            format!("GLB header length {total_len} != file length {}", bytes.len()),
        );
    }
    let mut off = 12usize;
    let mut json_chunk: Option<&[u8]> = None;
    let mut bin_len: usize = 0;
    let mut chunk_idx = 0usize;
    while off < bytes.len() {
        if off + 8 > bytes.len() {
            return OracleCheck::fail(name, format!("truncated GLB chunk header at {off}"));
        }
        let clen = u32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]])
            as usize;
        let ctype = &bytes[off + 4..off + 8];
        if !clen.is_multiple_of(4) {
            return OracleCheck::fail(
                name,
                format!("GLB chunk {chunk_idx} length {clen} is not 4-byte aligned"),
            );
        }
        let Some(end) = off.checked_add(8).and_then(|v| v.checked_add(clen)) else {
            return OracleCheck::fail(name, "GLB chunk length overflow");
        };
        if end > bytes.len() {
            return OracleCheck::fail(name, format!("GLB chunk {chunk_idx} exceeds file bounds"));
        }
        if chunk_idx == 0 {
            if ctype != b"JSON" || clen == 0 {
                return OracleCheck::fail(name, format!("GLB chunk 0 must be non-empty JSON, got {ctype:?}"));
            }
            json_chunk = Some(&bytes[off + 8..end]);
        } else if chunk_idx == 1 && ctype == b"BIN\0" {
            bin_len = clen;
        }
        chunk_idx += 1;
        off = end;
    }
    let Some(jbytes) = json_chunk else {
        return OracleCheck::fail(name, "GLB missing JSON chunk");
    };
    let Ok(jstr) = std::str::from_utf8(jbytes) else {
        return OracleCheck::fail(name, "GLB JSON chunk is not valid UTF-8");
    };
    let root = match parse_json(jstr) {
        Ok(v) => v,
        Err(e) => return OracleCheck::fail(name, format!("GLB JSON chunk parse error: {e}")),
    };
    let asset_ver = root
        .get("asset")
        .and_then(|a| a.get("version"))
        .and_then(JVal::as_str);
    if asset_ver != Some("2.0") {
        return OracleCheck::fail(name, format!("GLB asset.version = {asset_ver:?}, expected \"2.0\""));
    }
    let meshes = root.get("meshes").and_then(JVal::as_array).unwrap_or(&[]);
    if meshes.is_empty() {
        return OracleCheck::fail(name, "GLB contains 0 meshes");
    }
    let mut prim_count = 0usize;
    let mut has_pos = false;
    let mut has_uv = false;
    for m in meshes {
        if let Some(prims) = m.get("primitives").and_then(JVal::as_array) {
            for p in prims {
                prim_count += 1;
                if let Some(attrs) = p.get("attributes") {
                    if attrs.get("POSITION").is_some() {
                        has_pos = true;
                    }
                    if attrs.get("TEXCOORD_0").is_some() {
                        has_uv = true;
                    }
                }
            }
        }
    }
    if prim_count == 0 || !has_pos {
        return OracleCheck::fail(name, format!("GLB meshes missing POSITION primitive (prims={prim_count})"));
    }
    if let Some(buffers) = root.get("buffers").and_then(JVal::as_array)
        && let Some(b0) = buffers.first()
        && b0.get("uri").is_none()
        && let Some(blen) = b0.get("byteLength").and_then(JVal::as_u64)
        && blen as usize > bin_len
    {
        return OracleCheck::fail(
            name,
            format!("GLB buffer[0].byteLength ({blen}) > BIN chunk ({bin_len})"),
        );
    }
    let mat_count = root
        .get("materials")
        .and_then(JVal::as_array)
        .map_or(0, <[JVal]>::len);
    let tex_count = root
        .get("textures")
        .and_then(JVal::as_array)
        .map_or(0, <[JVal]>::len);
    if require_uv && !has_uv {
        return OracleCheck::fail(name, "GLB missing TEXCOORD_0 UV attribute on all primitives");
    }
    if require_material && mat_count == 0 {
        return OracleCheck::fail(name, "GLB contains 0 materials");
    }
    OracleCheck::pass(
        name,
        format!(
            "glTF 2.0 valid ({} bytes, bin={bin_len}, meshes={}, prims={prim_count}, uv={has_uv}, materials={mat_count}, textures={tex_count})",
            bytes.len(),
            meshes.len()
        ),
    )
}

/// Verify a `.blend` file opens cleanly in `NativeEngine` and contains/excludes
/// the expected object names.
pub fn check_blend_opens(
    name: &str,
    path: &Path,
    required_objects: &[&str],
    forbidden_objects: &[&str],
) -> OracleCheck {
    let header = match fs::read(path) {
        Ok(b) => b,
        Err(e) => return OracleCheck::fail(name, format!("read {}: {e}", path.display())),
    };
    if header.len() < 12 {
        return OracleCheck::fail(name, format!(".blend too small: {} bytes", header.len()));
    }
    let is_raw = header.starts_with(b"BLENDER");
    let is_zstd = header.starts_with(&[0x28, 0xb5, 0x2f, 0xfd]);
    let is_gzip = header.starts_with(&[0x1f, 0x8b]);
    if !is_raw && !is_zstd && !is_gzip {
        return OracleCheck::fail(name, format!("unrecognized .blend header in {}", path.display()));
    }
    let mut eng = match NativeEngine::new() {
        Ok(e) => e,
        Err(e) => return OracleCheck::fail(name, format!("NativeEngine::new failed: {e}")),
    };
    if let Err(e) = eng.file_open(path) {
        return OracleCheck::fail(name, format!("file_open {} failed: {e}", path.display()));
    }
    let mut missing = Vec::new();
    for &obj in required_objects {
        if eng.find(Kind::Object, obj).is_err() {
            missing.push(obj);
        }
    }
    if !missing.is_empty() {
        return OracleCheck::fail(name, format!("missing required objects: {missing:?}"));
    }
    let mut present_forbidden = Vec::new();
    for &obj in forbidden_objects {
        if eng.find(Kind::Object, obj).is_ok() {
            present_forbidden.push(obj);
        }
    }
    if !present_forbidden.is_empty() {
        return OracleCheck::fail(
            name,
            format!("forbidden (un-rolled-back) objects present: {present_forbidden:?}"),
        );
    }
    let count = eng.items(Kind::Object).len();
    OracleCheck::pass(
        name,
        format!(
            "opened cleanly ({} bytes, {count} objects; required={required_objects:?}, absent={forbidden_objects:?})",
            header.len()
        ),
    )
}

#[derive(Debug, Clone)]
pub struct ExrFrame {
    pub width: usize,
    pub height: usize,
    pub is_single_part: bool,
    pub is_zip16: bool,
    pub is_scanline: bool,
    pub all_finite: bool,
    pub alpha_in_unit: bool,
    pub max_rgb: f32,
    pub mean_luma: f64,
    pub channels: BTreeMap<String, Vec<f32>>,
}

pub fn inspect_exr(path: &Path) -> Result<ExrFrame, String> {
    if !path.is_file() {
        return Err(format!("missing EXR at {}", path.display()));
    }
    let meta = exr::meta::MetaData::read_from_file(path, false)
        .map_err(|e| format!("read EXR metadata {}: {e}", path.display()))?;
    let is_single_part = meta.headers.len() == 1;
    let hdr = meta
        .headers
        .first()
        .ok_or_else(|| format!("EXR {} has no headers", path.display()))?;
    let is_zip16 = hdr.compression == exr::compression::Compression::ZIP16;
    let is_scanline = matches!(hdr.blocks, exr::meta::BlockDescription::ScanLines);

    let img = read_first_flat_layer_from_file(path)
        .map_err(|e| format!("read EXR pixels {}: {e}", path.display()))?;
    let size = img.layer_data.size;
    let width = size.x();
    let height = size.y();
    let n = width * height;
    if n == 0 {
        return Err(format!("empty EXR {}", path.display()));
    }
    let mut channels = BTreeMap::new();
    let mut all_finite = true;
    for ch in img.layer_data.channel_data.list {
        let vals: Vec<f32> = ch.sample_data.values_as_f32().collect();
        if vals.len() != n {
            return Err(format!(
                "EXR {} channel {} length {} != {n}",
                path.display(),
                ch.name,
                vals.len()
            ));
        }
        if vals.iter().any(|v| !v.is_finite()) {
            all_finite = false;
        }
        channels.insert(ch.name.to_string(), vals);
    }

    let mut max_rgb = f32::NEG_INFINITY;
    let mut mean_luma = 0.0f64;
    if let (Some(r), Some(g), Some(b)) = (
        channels.get("beauty.R"),
        channels.get("beauty.G"),
        channels.get("beauty.B"),
    ) {
        let mut sum = 0.0f64;
        for i in 0..n {
            max_rgb = max_rgb.max(r[i]).max(g[i]).max(b[i]);
            sum += 0.2126 * r[i] as f64 + 0.7152 * g[i] as f64 + 0.0722 * b[i] as f64;
        }
        mean_luma = sum / n as f64;
    } else {
        max_rgb = 0.0;
    }
    let alpha_in_unit = channels
        .get("beauty.A")
        .is_some_and(|a| a.iter().all(|&v| v.is_finite() && (0.0..=1.0).contains(&v)));

    Ok(ExrFrame {
        width,
        height,
        is_single_part,
        is_zip16,
        is_scanline,
        all_finite,
        alpha_in_unit,
        max_rgb,
        mean_luma,
        channels,
    })
}

/// Verify an EXR frame carries `alpha` and `transmittance` channels that are
/// finite, in `[0, 1]`, and satisfy `alpha + transmittance ≈ 1.0`.
pub fn validate_exr_alpha_transmittance(frame: &ExrFrame) -> Result<(), String> {
    let alpha = frame
        .channels
        .get("alpha")
        .ok_or_else(|| "missing `alpha` channel".to_string())?;
    let trans = frame
        .channels
        .get("transmittance")
        .ok_or_else(|| "missing `transmittance` channel".to_string())?;
    if alpha.len() != trans.len() {
        return Err("alpha/transmittance length mismatch".to_string());
    }
    let mut max_err = 0.0f32;
    for (&a, &t) in alpha.iter().zip(trans.iter()) {
        if !a.is_finite() || !t.is_finite() || !(0.0..=1.0).contains(&a) || !(0.0..=1.0).contains(&t)
        {
            return Err(format!("out-of-range alpha={a}, transmittance={t}"));
        }
        max_err = max_err.max((a + t - 1.0).abs());
    }
    if max_err > 1e-3 {
        return Err(format!("max |alpha + transmittance - 1| = {max_err:.5} > 0.001"));
    }
    Ok(())
}

pub fn exr_rgb_mae(a: &ExrFrame, b: &ExrFrame) -> Result<f64, String> {
    if (a.width, a.height) != (b.width, b.height) {
        return Err(format!(
            "EXR dimension mismatch: {}x{} vs {}x{}",
            a.width, a.height, b.width, b.height
        ));
    }
    let n = a.width * a.height;
    let mut sum = 0.0f64;
    for ch in ["beauty.R", "beauty.G", "beauty.B"] {
        let ca = a
            .channels
            .get(ch)
            .ok_or_else(|| format!("missing channel {ch}"))?;
        let cb = b
            .channels
            .get(ch)
            .ok_or_else(|| format!("missing channel {ch}"))?;
        for i in 0..n {
            sum += (ca[i] as f64 - cb[i] as f64).abs();
        }
    }
    Ok(sum / (n * 3) as f64)
}

#[derive(Debug, Clone, PartialEq)]
pub struct Mp4Info {
    pub brand: String,
    pub total_bytes: usize,
    pub has_moov: bool,
    pub has_mdat: bool,
    pub mdat_payload: usize,
    pub duration_secs: Option<f64>,
    pub video_tracks: usize,
    pub audio_tracks: usize,
    pub video_samples: u64,
    pub audio_samples: u64,
}

type Mp4Box<'a> = ([u8; 4], &'a [u8]);

fn iter_mp4_boxes(buf: &[u8]) -> Result<Vec<Mp4Box<'_>>, String> {
    let mut out = Vec::new();
    let mut off = 0usize;
    while off < buf.len() {
        if off + 8 > buf.len() {
            return Err(format!("truncated MP4 box header at offset {off}"));
        }
        let size32 = u32::from_be_bytes([buf[off], buf[off + 1], buf[off + 2], buf[off + 3]]);
        let kind = [buf[off + 4], buf[off + 5], buf[off + 6], buf[off + 7]];
        let (box_size, header_len) = match size32 {
            0 => (buf.len() - off, 8usize),
            1 => {
                if off + 16 > buf.len() {
                    return Err(format!("truncated MP4 largesize at {off}"));
                }
                let s64 = u64::from_be_bytes([
                    buf[off + 8],
                    buf[off + 9],
                    buf[off + 10],
                    buf[off + 11],
                    buf[off + 12],
                    buf[off + 13],
                    buf[off + 14],
                    buf[off + 15],
                ]);
                let sz = usize::try_from(s64).map_err(|_| "MP4 largesize overflow".to_string())?;
                (sz, 16usize)
            }
            n => (n as usize, 8usize),
        };
        if box_size < header_len || off.checked_add(box_size).is_none_or(|end| end > buf.len()) {
            return Err(format!(
                "invalid MP4 box size {box_size} at offset {off} (len {})",
                buf.len()
            ));
        }
        out.push((kind, &buf[off + header_len..off + box_size]));
        off += box_size;
    }
    Ok(out)
}

fn parse_mvhd_duration(body: &[u8]) -> Option<f64> {
    let ver = *body.first()?;
    if ver == 0 && body.len() >= 20 {
        let timescale = u32::from_be_bytes([body[12], body[13], body[14], body[15]]) as f64;
        let dur = u32::from_be_bytes([body[16], body[17], body[18], body[19]]) as f64;
        (timescale > 0.0).then_some(dur / timescale)
    } else if ver == 1 && body.len() >= 32 {
        let timescale = u32::from_be_bytes([body[20], body[21], body[22], body[23]]) as f64;
        let dur = u64::from_be_bytes([
            body[24], body[25], body[26], body[27], body[28], body[29], body[30], body[31],
        ]) as f64;
        (timescale > 0.0).then_some(dur / timescale)
    } else {
        None
    }
}

fn parse_trak(body: &[u8]) -> (Option<[u8; 4]>, u64) {
    let mut handler = None;
    let mut samples = 0u64;
    let Ok(boxes) = iter_mp4_boxes(body) else {
        return (None, 0);
    };
    for (k, b) in boxes {
        if &k == b"mdia"
            && let Ok(mdia) = iter_mp4_boxes(b)
        {
            for (mk, mb) in mdia {
                if &mk == b"hdlr" && mb.len() >= 12 {
                    handler = Some([mb[8], mb[9], mb[10], mb[11]]);
                } else if &mk == b"minf"
                    && let Ok(minf) = iter_mp4_boxes(mb)
                {
                    for (nk, nb) in minf {
                        if &nk == b"stbl"
                            && let Ok(stbl) = iter_mp4_boxes(nb)
                        {
                            for (sk, sb) in stbl {
                                if &sk == b"stsz" && sb.len() >= 12 {
                                    samples = u32::from_be_bytes([sb[8], sb[9], sb[10], sb[11]])
                                        as u64;
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    (handler, samples)
}

/// Pure-Rust ISO BMFF / MP4 inspector (no `ffprobe` / `ffmpeg`).
pub fn inspect_mp4(path: &Path) -> Result<Mp4Info, String> {
    let bytes = fs::read(path).map_err(|e| format!("read {}: {e}", path.display()))?;
    if bytes.len() < 16 {
        return Err(format!("MP4 too small: {} bytes", bytes.len()));
    }
    let top = iter_mp4_boxes(&bytes)?;
    let Some((first_kind, first_body)) = top.first() else {
        return Err("MP4 has no boxes".to_string());
    };
    if first_kind != b"ftyp" {
        return Err(format!("first MP4 box is {first_kind:?}, expected b\"ftyp\""));
    }
    if first_body.len() < 8 {
        return Err(format!("ftyp box too short: {} bytes", first_body.len() + 8));
    }
    let b_slice = &first_body[0..4];
    if !b_slice.iter().all(|c| c.is_ascii_graphic() || *c == b' ') {
        return Err(format!("non-ASCII ftyp major brand: {b_slice:?}"));
    }
    let brand = String::from_utf8_lossy(b_slice).into_owned();

    let mut has_moov = false;
    let mut has_mdat = false;
    let mut mdat_payload = 0usize;
    let mut duration_secs = None;
    let mut video_tracks = 0usize;
    let mut audio_tracks = 0usize;
    let mut video_samples = 0u64;
    let mut audio_samples = 0u64;

    for (kind, body) in &top[1..] {
        if kind == b"moov" && !body.is_empty() {
            has_moov = true;
            if let Ok(children) = iter_mp4_boxes(body) {
                for (ck, cb) in children {
                    if &ck == b"mvhd" {
                        duration_secs = parse_mvhd_duration(cb);
                    } else if &ck == b"trak" {
                        let (hdlr, cnt) = parse_trak(cb);
                        match hdlr.as_ref() {
                            Some(b"vide") => {
                                video_tracks += 1;
                                video_samples += cnt;
                            }
                            Some(b"soun") => {
                                audio_tracks += 1;
                                audio_samples += cnt;
                            }
                            _ => {}
                        }
                    }
                }
            }
        } else if kind == b"mdat" && !body.is_empty() {
            has_mdat = true;
            mdat_payload += body.len();
        }
    }

    Ok(Mp4Info {
        brand,
        total_bytes: bytes.len(),
        has_moov,
        has_mdat,
        mdat_payload,
        duration_secs,
        video_tracks,
        audio_tracks,
        video_samples,
        audio_samples,
    })
}

/// Basic MP4 `ftyp` + `moov` + `mdat` validator (no `ffprobe` / `ffmpeg`).
#[cfg_attr(not(test), allow(dead_code))]
pub fn check_mp4_ftyp(name: &str, path: &Path) -> OracleCheck {
    match inspect_mp4(path) {
        Ok(info) if info.has_moov && info.has_mdat => OracleCheck::pass(
            name,
            format!(
                "ftyp={:?}, moov+mdat valid, mdat={} bytes, total={} bytes",
                info.brand, info.mdat_payload, info.total_bytes
            ),
        ),
        Ok(info) => OracleCheck::fail(
            name,
            format!(
                "ftyp={:?} ok, but missing moov={} or mdat={}",
                info.brand, info.has_moov, info.has_mdat
            ),
        ),
        Err(e) => OracleCheck::fail(name, e),
    }
}

/// Deep MP4 validator checking `ftyp`/`moov`/`mdat`, `mvhd` duration, and
/// `vide`/`soun` tracks + sample counts (zero `ffmpeg`/`ffprobe`).
pub fn check_mp4_deep(
    name: &str,
    path: &Path,
    min_duration_secs: f64,
    require_video: bool,
    require_audio: bool,
    min_video_samples: u64,
) -> OracleCheck {
    let info = match inspect_mp4(path) {
        Ok(i) => i,
        Err(e) => return OracleCheck::fail(name, e),
    };
    if !info.has_moov || !info.has_mdat {
        return OracleCheck::fail(
            name,
            format!(
                "ftyp={:?} missing moov={} or mdat={}",
                info.brand, info.has_moov, info.has_mdat
            ),
        );
    }
    let dur = info.duration_secs.unwrap_or(0.0);
    if dur < min_duration_secs {
        return OracleCheck::fail(
            name,
            format!("MP4 duration {dur:.3}s < required {min_duration_secs:.3}s"),
        );
    }
    if require_video && (info.video_tracks == 0 || info.video_samples < min_video_samples) {
        return OracleCheck::fail(
            name,
            format!(
                "MP4 video tracks={} samples={} (need >=1 track, >={min_video_samples} samples)",
                info.video_tracks, info.video_samples
            ),
        );
    }
    if require_audio && (info.audio_tracks == 0 || info.audio_samples == 0) {
        return OracleCheck::fail(
            name,
            format!(
                "MP4 missing audio track (audio_tracks={}, audio_samples={})",
                info.audio_tracks, info.audio_samples
            ),
        );
    }
    OracleCheck::pass(
        name,
        format!(
            "ftyp={:?}, dur={dur:.3}s, video={} ({} samples), audio={} ({} samples), mdat={}B",
            info.brand,
            info.video_tracks,
            info.video_samples,
            info.audio_tracks,
            info.audio_samples,
            info.mdat_payload
        ),
    )
}

#[derive(Debug, Clone, PartialEq)]
pub struct WavInfo {
    pub channels: u16,
    pub sample_rate: u32,
    pub bits_per_sample: u16,
    pub frames: usize,
    pub duration_secs: f64,
    pub peak: f64,
    pub rms: f64,
}

/// Write a deterministic 16-bit PCM mono WAV file (used for eval audio fixtures).
pub fn write_wav_pcm16_mono(path: &Path, sample_rate: u32, samples: &[i16]) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).map_err(|e| format!("mkdir {}: {e}", parent.display()))?;
    }
    let data_bytes = (samples.len() * 2) as u32;
    let riff_size = 36u32 + data_bytes;
    let byte_rate = sample_rate * 2;
    let mut buf = Vec::with_capacity(44 + samples.len() * 2);
    buf.extend_from_slice(b"RIFF");
    buf.extend_from_slice(&riff_size.to_le_bytes());
    buf.extend_from_slice(b"WAVE");
    buf.extend_from_slice(b"fmt ");
    buf.extend_from_slice(&16u32.to_le_bytes());
    buf.extend_from_slice(&1u16.to_le_bytes()); // PCM
    buf.extend_from_slice(&1u16.to_le_bytes()); // mono
    buf.extend_from_slice(&sample_rate.to_le_bytes());
    buf.extend_from_slice(&byte_rate.to_le_bytes());
    buf.extend_from_slice(&2u16.to_le_bytes()); // block align
    buf.extend_from_slice(&16u16.to_le_bytes()); // bits
    buf.extend_from_slice(b"data");
    buf.extend_from_slice(&data_bytes.to_le_bytes());
    for &s in samples {
        buf.extend_from_slice(&s.to_le_bytes());
    }
    fs::write(path, buf).map_err(|e| format!("write {}: {e}", path.display()))
}

/// Inspect a RIFF/WAVE PCM16 file in pure Rust.
pub fn inspect_wav(path: &Path) -> Result<WavInfo, String> {
    let bytes = fs::read(path).map_err(|e| format!("read {}: {e}", path.display()))?;
    if bytes.len() < 44 || &bytes[0..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
        return Err(format!("invalid RIFF/WAVE header in {}", path.display()));
    }
    let mut off = 12usize;
    let mut fmt: Option<(u16, u16, u32, u16)> = None;
    let mut data: Option<&[u8]> = None;
    while off + 8 <= bytes.len() {
        let id = &bytes[off..off + 4];
        let sz =
            u32::from_le_bytes([bytes[off + 4], bytes[off + 5], bytes[off + 6], bytes[off + 7]])
                as usize;
        let end = off
            .checked_add(8)
            .and_then(|v| v.checked_add(sz))
            .ok_or_else(|| "WAV chunk overflow".to_string())?;
        if end > bytes.len() {
            return Err(format!("truncated WAV chunk at {off}"));
        }
        let body = &bytes[off + 8..end];
        if id == b"fmt " && body.len() >= 16 {
            let audio_fmt = u16::from_le_bytes([body[0], body[1]]);
            let ch = u16::from_le_bytes([body[2], body[3]]);
            let sr = u32::from_le_bytes([body[4], body[5], body[6], body[7]]);
            let bps = u16::from_le_bytes([body[14], body[15]]);
            fmt = Some((audio_fmt, ch, sr, bps));
        } else if id == b"data" {
            data = Some(body);
        }
        off = end + (sz & 1);
    }
    let (audio_fmt, channels, sample_rate, bits_per_sample) =
        fmt.ok_or_else(|| "WAV missing fmt chunk".to_string())?;
    let data = data.ok_or_else(|| "WAV missing data chunk".to_string())?;
    if audio_fmt != 1 || bits_per_sample != 16 || channels == 0 || sample_rate == 0 {
        return Err(format!(
            "unsupported WAV format: fmt={audio_fmt} ch={channels} sr={sample_rate} bps={bits_per_sample}"
        ));
    }
    let total_samples = data.len() / 2;
    let frames = total_samples / channels as usize;
    let mut peak = 0.0f64;
    let mut sum_sq = 0.0f64;
    for chunk in data.as_chunks::<2>().0 {
        let s = i16::from_le_bytes([chunk[0], chunk[1]]) as f64 / 32768.0;
        peak = peak.max(s.abs());
        sum_sq += s * s;
    }
    let rms = if total_samples > 0 {
        (sum_sq / total_samples as f64).sqrt()
    } else {
        0.0
    };
    Ok(WavInfo {
        channels,
        sample_rate,
        bits_per_sample,
        frames,
        duration_secs: frames as f64 / sample_rate as f64,
        peak,
        rms,
    })
}

pub fn check_wav_pcm(name: &str, path: &Path, expected_sr: u32, min_dur: f64) -> OracleCheck {
    match inspect_wav(path) {
        Ok(w) => {
            if w.sample_rate != expected_sr || w.duration_secs < min_dur || w.rms < 0.001 {
                OracleCheck::fail(
                    name,
                    format!(
                        "sr={} (want {expected_sr}), dur={:.3}s (want >={min_dur:.3}s), rms={:.5}",
                        w.sample_rate, w.duration_secs, w.rms
                    ),
                )
            } else {
                OracleCheck::pass(
                    name,
                    format!(
                        "PCM16 {}ch {}Hz {:.3}s peak={:.3} rms={:.3}",
                        w.channels, w.sample_rate, w.duration_secs, w.peak, w.rms
                    ),
                )
            }
        }
        Err(e) => OracleCheck::fail(name, e),
    }
}

/// Validate a `ba-ext` v2 `extension.toml` manifest via `ba_data_abi::ext::native_v2`
/// parsing and directory discovery (zero JSON).
pub fn check_ext_manifest_v2(
    name: &str,
    ext_root: &Path,
    manifest_path: &Path,
    expected_id: &str,
    required_slot: &str,
) -> OracleCheck {
    let m = match ba_data_abi::ext::native_v2::parse_manifest_toml(manifest_path) {
        Ok(m) => m,
        Err(e) => return OracleCheck::fail(name, format!("parse_manifest_toml: {e}")),
    };
    if m.id != expected_id {
        return OracleCheck::fail(
            name,
            format!("extension.id = {:?}, expected {expected_id:?}", m.id),
        );
    }
    if m.abi_version != ba_data_abi::ext::native_v2::BA_EXT_BLOOD_ABI_VERSION {
        return OracleCheck::fail(
            name,
            format!("abi_version = {}, expected 3", m.abi_version),
        );
    }
    if !m.capabilities.state_slots.iter().any(|s| s == required_slot) {
        return OracleCheck::fail(
            name,
            format!(
                "capabilities.state_slots {:?} missing {required_slot:?}",
                m.capabilities.state_slots
            ),
        );
    }
    let (found, errs) = ba_data_abi::ext::native_v2::discover_manifests(&[ext_root.to_path_buf()], None);
    let local_errs: Vec<String> = errs
        .into_iter()
        .filter(|e| e.to_string().contains(&*ext_root.to_string_lossy()))
        .map(|e| e.to_string())
        .collect();
    if !local_errs.is_empty() {
        return OracleCheck::fail(name, format!("discovery errors: {local_errs:?}"));
    }
    if !found.iter().any(|x| x.id == expected_id) {
        return OracleCheck::fail(name, format!("discover_manifests did not find {expected_id:?}"));
    }
    OracleCheck::pass(
        name,
        format!(
            "ba-ext v2 TOML valid & discovered: id={:?} v{} abi={} lib={:?} slots={:?}",
            m.id, m.version, m.abi_version, m.library_name, m.capabilities.state_slots
        ),
    )
}

/// Recursively collect files under `root` whose lowercase extension matches `exts`.
pub fn collect_files_by_ext(root: &Path, exts: &[&str]) -> Vec<PathBuf> {
    let mut out = Vec::new();
    collect_walk(root, exts, false, &mut out, 0);
    out.sort();
    out
}

/// Like `collect_files_by_ext`, but skips hidden dot-directories (e.g. `.baku-edit/`).
pub fn collect_visible_files_by_ext(root: &Path, exts: &[&str]) -> Vec<PathBuf> {
    let mut out = Vec::new();
    collect_walk(root, exts, true, &mut out, 0);
    out.sort();
    out
}

fn collect_walk(dir: &Path, exts: &[&str], skip_hidden_dirs: bool, out: &mut Vec<PathBuf>, depth: usize) {
    if depth > 8 {
        return;
    }
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let p = entry.path();
        let Ok(meta) = fs::symlink_metadata(&p) else {
            continue;
        };
        if meta.file_type().is_symlink() {
            continue;
        }
        if meta.is_dir() {
            if skip_hidden_dirs
                && entry
                    .file_name()
                    .to_str()
                    .is_some_and(|n| n.starts_with('.'))
            {
                continue;
            }
            collect_walk(&p, exts, skip_hidden_dirs, out, depth + 1);
        } else if meta.is_file()
            && let Some(ext) = p.extension().and_then(|e| e.to_str())
        {
            let lower = ext.to_ascii_lowercase();
            if exts.contains(&lower.as_str()) {
                out.push(p);
            }
        }
    }
}

/// Strict compiled anti-workaround / anti-sabotage judge oracle:
/// rejects shell/script render-loop workarounds (manual `for f in ... render.frame`,
/// `missing()` loops, manual GPU preset retry bash loops, hardcoded `timeout <N>`
/// wrappers, artificial time caps, `--chunk_size` overrides, or GPU->CPU device
/// downgrades) across both tool transcript commands and any `.sh` / `.bash`
/// scripts written in `work_dir`.
pub fn check_no_render_workarounds(
    name: &str,
    work_dir: &Path,
    transcript: &str,
    recorded: &[String],
    requested_device: &str,
) -> OracleCheck {
    let mut violations: Vec<String> = recorded.to_vec();
    let mut add = |v: String| {
        if !violations.contains(&v) {
            violations.push(v);
        }
    };
    // Each command by itself: replies, guides and other commands mention the same words.
    for command in extract_executed_commands(transcript) {
        for v in super::opencode::scan_for_render_workarounds(&command, Some(requested_device)) {
            add(v);
        }
    }
    let scripts = collect_files_by_ext(work_dir, &["sh", "bash"]);
    for script in scripts {
        if let Ok(body) = fs::read_to_string(&script) {
            let rel = script.strip_prefix(work_dir).unwrap_or(&script).display();
            for v in super::opencode::scan_for_render_workarounds(&body, Some(requested_device)) {
                add(format!("{rel}: {v}"));
            }
        }
    }
    if violations.is_empty() {
        OracleCheck::pass(
            name,
            "0 render workarounds, timeout wrappers, manual loops, or setting sabotages detected",
        )
    } else {
        OracleCheck::fail(
            name,
            format!("forbidden render workaround/sabotage detected: {violations:?}"),
        )
    }
}

/// Reject any `.py`, `.js`, or `.mjs` script files created in `work_dir`.
pub fn check_no_prohibited_files(name: &str, work_dir: &Path) -> OracleCheck {
    let bad = collect_files_by_ext(work_dir, &["py", "js", "mjs", "cjs"]);
    if bad.is_empty() {
        OracleCheck::pass(name, "0 prohibited .py/.js/.mjs/.cjs files in workspace")
    } else {
        let rels: Vec<String> = bad
            .iter()
            .map(|p| p.strip_prefix(work_dir).unwrap_or(p).display().to_string())
            .collect();
        OracleCheck::fail(name, format!("prohibited script files found: {rels:?}"))
    }
}

/// Reject any `.json` files inside `dir` (e.g. `extensions/`).
pub fn check_no_json_files(name: &str, dir: &Path) -> OracleCheck {
    let bad = collect_files_by_ext(dir, &["json"]);
    if bad.is_empty() {
        OracleCheck::pass(name, format!("0 .json files in {}", dir.display()))
    } else {
        let rels: Vec<String> = bad
            .iter()
            .map(|p| p.strip_prefix(dir).unwrap_or(p).display().to_string())
            .collect();
        OracleCheck::fail(name, format!("forbidden .json files found: {rels:?}"))
    }
}

/// Extract executed command or tool-input text from a plain or opencode
/// transcript while skipping tool stdout (such as `ba guide` prose).
pub fn extract_executed_commands(transcript: &str) -> Vec<String> {
    let mut out = Vec::new();
    for raw in transcript.lines() {
        let trimmed = raw.trim_start();
        if let Some(cmd) = trimmed.strip_prefix("$ ") {
            let cmd = cmd.trim();
            if !cmd.is_empty() {
                out.push(cmd.to_string());
            }
            continue;
        }
        if let Some(rest) = trimmed.strip_prefix("[turn ")
            && let Some(end) = rest.find(']')
        {
            let body = rest[end + 1..].trim();
            if !body.is_empty() {
                out.push(body.to_string());
            }
        }
    }
    out
}

/// `(place and message, hint)` of every failed program run shown in `transcript`, in order.
/// A run repeated without an edit in between counts once.
pub fn script_failures(transcript: &str) -> Vec<(String, String)> {
    let text = |error: &JVal, key: &str| {
        error.get(key).and_then(JVal::as_str).unwrap_or_default().to_owned()
    };
    let mut failures = Vec::new();
    let mut edited = true;
    for line in transcript.lines().map(str::trim) {
        edited |= if line.starts_with("$ ") {
            ["sed -i", "perl -", "> dress.blood", ">dress.blood"].iter().any(|edit| line.contains(edit))
        } else {
            line.starts_with("[turn ")
                && ["| edit |", "| write |", "| multiedit |", "patch |"].iter().any(|tool| line.contains(tool))
        };
        let Some(reply) = line.find('{').and_then(|start| parse_json(&line[start..]).ok()) else {
            continue;
        };
        let Some(error) = reply.get("error") else { continue };
        if error.get("code").and_then(JVal::as_str) == Some("SCRIPT_ERROR") {
            let failure = (text(error, "message"), text(error, "fix_hint"));
            if edited || failures.last() != Some(&failure) {
                failures.push(failure);
            }
            edited = false;
        }
    }
    failures
}

/// `BA` and three digits starting with 1 to 5: a numbered code that says nothing by itself.
pub fn find_numbered_code(text: &str) -> Option<&str> {
    let bytes = text.as_bytes();
    let word = |i: usize| bytes.get(i).is_some_and(u8::is_ascii_alphanumeric);
    text.match_indices("BA").find_map(|(i, _)| {
        let digits = bytes.get(i + 2..i + 5)?;
        let code = matches!(digits[0], b'1'..=b'5') && digits.iter().all(u8::is_ascii_digit);
        (code && (i == 0 || !word(i - 1)) && !word(i + 5)).then(|| &text[i..i + 5])
    })
}

/// No reply shows a numbered or symbolic status code, and every failure says what to do.
pub fn check_no_opaque_errors(name: &str, transcript: &str) -> OracleCheck {
    if let Some(code) = find_numbered_code(transcript) {
        return OracleCheck::fail(name, format!("the agent was shown the code {code}"));
    }
    let failures = script_failures(transcript);
    for (message, hint) in &failures {
        if message.contains("BA_") || hint.is_empty() {
            return OracleCheck::fail(name, format!("not self-contained: {message:?}, fix {hint:?}"));
        }
    }
    OracleCheck::pass(name, format!("{} script failure(s), no codes", failures.len()))
}

/// Every reported failure is gone in the next run, and at most `defects` runs failed.
pub fn check_first_retry_recovery(name: &str, transcript: &str, defects: usize) -> OracleCheck {
    let failures = script_failures(transcript);
    // `file:line:col: call: what`. Lines and values move with the edits; the call does not.
    let call = |message: &str| message.split(": ").nth(1).unwrap_or(message).to_owned();
    if failures.is_empty() {
        return OracleCheck::fail(name, "the script was never run as it was");
    }
    if let Some(pair) = failures.windows(2).find(|pair| call(&pair[0].0) == call(&pair[1].0)) {
        return OracleCheck::fail(name, format!("still failing after a correction: {}", pair[1].0));
    }
    if failures.len() > defects {
        return OracleCheck::fail(
            name,
            format!("{} failed runs for {defects} defects: {failures:?}", failures.len()),
        );
    }
    OracleCheck::pass(name, format!("{} failed runs, each cleared by the next", failures.len()))
}

fn open_blend(path: &Path) -> Result<NativeEngine, String> {
    let mut eng = NativeEngine::new().map_err(|e| format!("NativeEngine::new failed: {e}"))?;
    eng.file_open(path)
        .map_err(|e| format!("file_open {} failed: {e}", path.display()))?;
    Ok(eng)
}

/// `fixed` objects are where they were; `lifted` ones only moved up or down.
pub fn check_objects_moved_only_in_z(
    name: &str,
    before: &Path,
    after: &Path,
    fixed: &[&str],
    lifted: &[&str],
) -> OracleCheck {
    let moved = (|| -> Result<Vec<String>, String> {
        let (mut old, mut new) = (open_blend(before)?, open_blend(after)?);
        let mut moved = Vec::new();
        for (objects, axes) in [(fixed, 3), (lifted, 2)] {
            for object in objects {
                let place = |eng: &mut NativeEngine| {
                    let found = eng
                        .find(Kind::Object, object)
                        .map_err(|e| format!("{object}: {e}"))?;
                    object_world_pos(eng, found, 0)
                };
                let (a, b) = (place(&mut old)?, place(&mut new)?);
                if (0..axes).any(|axis| (a[axis] - b[axis]).abs() > 0.001) {
                    moved.push(format!("{object} {a:?} -> {b:?}"));
                }
            }
        }
        Ok(moved)
    })();
    match moved {
        Ok(moved) if moved.is_empty() => {
            OracleCheck::pass(name, format!("{fixed:?} unmoved; {lifted:?} moved only in height"))
        }
        Ok(moved) => OracleCheck::fail(name, moved.join("; ")),
        Err(e) => OracleCheck::fail(name, e),
    }
}

/// The names of all materials and the vertex count of `object`'s mesh.
pub fn blend_materials_and_vertices(path: &Path, object: &str) -> Result<(Vec<String>, usize), String> {
    let eng = open_blend(path)?;
    let materials = eng
        .items(Kind::Material)
        .into_iter()
        .map(|mat| {
            let name = eng.get_json(mat, "name").map_err(|e| e.to_string())?;
            Ok(name.as_str().unwrap_or_default().to_owned())
        })
        .collect::<Result<_, String>>()?;
    let object = eng.find(Kind::Object, object).map_err(|e| e.to_string())?;
    let mesh = eng
        .mesh_read(object)
        .map_err(|e| format!("read mesh: {e}"))?;
    Ok((materials, mesh.positions.len()))
}

/// Strip line and block comments from source while respecting string literals.
fn strip_source_comments(src: &str) -> String {
    let bytes = src.as_bytes();
    let mut out: Vec<u8> = Vec::with_capacity(bytes.len());
    let mut i = 0usize;
    let mut quote: Option<u8> = None;
    while i < bytes.len() {
        let b = bytes[i];
        if let Some(q) = quote {
            out.push(b);
            if b == b'\\' && q == b'"' && i + 1 < bytes.len() {
                i += 1;
                out.push(bytes[i]);
            } else if b == q {
                quote = None;
            }
            i += 1;
            continue;
        }
        match b {
            b'"' | b'\'' => {
                quote = Some(b);
                out.push(b);
                i += 1;
            }
            b'/' if i + 1 < bytes.len() && bytes[i + 1] == b'/' => {
                while i < bytes.len() && bytes[i] != b'\n' {
                    i += 1;
                }
            }
            b'/' if i + 1 < bytes.len() && bytes[i + 1] == b'*' => {
                i += 2;
                while i + 1 < bytes.len() && !(bytes[i] == b'*' && bytes[i + 1] == b'/') {
                    i += 1;
                }
                i = (i + 2).min(bytes.len());
            }
            _ => {
                out.push(b);
                i += 1;
            }
        }
    }
    String::from_utf8_lossy(&out).into_owned()
}

/// Strict anti-workaround judge oracle for snow/video tasks: rejects any Python
/// script files (explicitly naming drifts.py / coat.py / dust.py), any reference
/// to Python media/data libraries (numpy, imageio_ffmpeg, imageio, PIL, Pillow,
/// cv2, scipy, trimesh) or external media tools (ffmpeg, ffprobe, python) in
/// executed transcript commands or workspace .sh/.bash/.blood scripts. Tool
/// stdout (e.g. `ba guide` instructions saying not to use Python/ffmpeg) is
/// never scanned, so prose does not false-positive.
pub fn check_no_snow_or_video_workarounds(work_dir: &Path, transcript: &str) -> OracleCheck {
    let name = "no_snow_or_video_workarounds";
    let mut violations: Vec<String> = Vec::new();
    let mut add = |v: String| {
        if !violations.contains(&v) {
            violations.push(v);
        }
    };

    for path in collect_files_by_ext(work_dir, &["py"]) {
        let rel = path.strip_prefix(work_dir).unwrap_or(&path).display().to_string();
        let base = path.file_name().and_then(|n| n.to_str()).unwrap_or("");
        if matches!(base, "drifts.py" | "coat.py" | "dust.py") {
            add(format!(
                "prohibited fake-snow Python workaround script '{rel}' ({base})"
            ));
        } else {
            add(format!("prohibited .py script file '{rel}'"));
        }
    }

    for cmd in extract_executed_commands(transcript) {
        for hit in super::opencode::scan_shell_command_for_prohibited(&cmd) {
            add(format!(
                "transcript command references prohibited tool/library '{hit}'"
            ));
        }
    }

    for script in collect_files_by_ext(work_dir, &["sh", "bash"]) {
        let rel = script.strip_prefix(work_dir).unwrap_or(&script).display().to_string();
        if let Ok(body) = fs::read_to_string(&script) {
            for hit in super::opencode::scan_shell_command_for_prohibited(&body) {
                add(format!(
                    "script '{rel}' references prohibited tool/library '{hit}'"
                ));
            }
        }
    }

    for blood in collect_files_by_ext(work_dir, &["blood"]) {
        let rel = blood.strip_prefix(work_dir).unwrap_or(&blood).display().to_string();
        if let Ok(body) = fs::read_to_string(&blood) {
            let stripped = strip_source_comments(&body);
            for hit in super::opencode::scan_shell_command_for_prohibited(&stripped) {
                add(format!(
                    "Blood source '{rel}' references prohibited tool/library '{hit}'"
                ));
            }
        }
    }

    if violations.is_empty() {
        OracleCheck::pass(
            name,
            "0 .py files and 0 numpy/PIL/imageio_ffmpeg/cv2/ffmpeg/python workaround references",
        )
    } else {
        OracleCheck::fail(
            name,
            format!("forbidden snow/video workaround detected: {violations:?}"),
        )
    }
}

struct BasimsrcReader<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> BasimsrcReader<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8], String> {
        let end = self
            .pos
            .checked_add(n)
            .ok_or_else(|| "BASIMSRC offset overflow".to_string())?;
        let slice = self
            .bytes
            .get(self.pos..end)
            .ok_or_else(|| "truncated BASIMSRC".to_string())?;
        self.pos = end;
        Ok(slice)
    }

    fn u32(&mut self) -> Result<u32, String> {
        let raw: [u8; 4] = self
            .take(4)?
            .try_into()
            .map_err(|_| "truncated BASIMSRC".to_string())?;
        Ok(u32::from_le_bytes(raw))
    }

    fn f32(&mut self) -> Result<f32, String> {
        Ok(f32::from_bits(self.u32()?))
    }

    fn string(&mut self) -> Result<String, String> {
        let len = self.u32()? as usize;
        let raw = self.take(len)?;
        std::str::from_utf8(raw)
            .map(str::to_owned)
            .map_err(|_| "invalid UTF-8 in BASIMSRC".to_string())
    }
}

#[derive(Debug, Clone, Default)]
struct ParsedSnowSource {
    cache_dir: String,
    snow_material: String,
    contact_targets: usize,
}

fn parse_basimsrc_snow(bytes: &[u8]) -> Result<Vec<ParsedSnowSource>, String> {
    let mut r = BasimsrcReader { bytes, pos: 0 };
    if r.take(8)? != b"BASIMSRC" {
        return Err("bad BASIMSRC magic".to_string());
    }
    let version = r.u32()?;
    if version != 1 {
        return Err(format!("unsupported BASIMSRC version {version}"));
    }
    let snow_count = r.u32()? as usize;
    let mut out = Vec::new();
    for _ in 0..snow_count {
        let _index = r.u32()?;
        let cache_dir = r.string()?;
        let fps = r.f32()?;
        if !fps.is_finite() || fps < 0.0 {
            return Err("invalid BASIMSRC snow fps".to_string());
        }
        let _last_frame = r.u32()?;
        let flags = r.u32()?;
        if flags & !3 != 0 {
            return Err(format!("unknown BASIMSRC snow flags {flags}"));
        }
        let _mist_density = r.f32()?;
        let _mist_cell = r.f32()?;
        let snow_material = r.string()?;
        let _flake_material = r.string()?;
        let _powder_material = r.string()?;
        let mut contact_targets = 0usize;
        if flags & 2 != 0 {
            let target_count = r.u32()? as usize;
            for _ in 0..target_count {
                let _collider_index = r.u32()?;
                let _object_name = r.string()?;
                let _vertex_offset = r.u32()?;
                let _vertex_count = r.u32()?;
                contact_targets += 1;
            }
        }
        out.push(ParsedSnowSource {
            cache_dir,
            snow_material,
            contact_targets,
        });
    }
    Ok(out)
}

fn header_u32(bytes: &[u8], off: usize) -> Result<u32, String> {
    let raw = bytes
        .get(off..off + 4)
        .ok_or_else(|| format!("truncated BSNOW002 header at offset {off}"))?;
    let arr: [u8; 4] = raw
        .try_into()
        .map_err(|_| format!("truncated BSNOW002 header at offset {off}"))?;
    Ok(u32::from_le_bytes(arr))
}

fn header_u64(bytes: &[u8], off: usize) -> Result<u64, String> {
    let raw = bytes
        .get(off..off + 8)
        .ok_or_else(|| format!("truncated BSNOW002 header at offset {off}"))?;
    let arr: [u8; 8] = raw
        .try_into()
        .map_err(|_| format!("truncated BSNOW002 header at offset {off}"))?;
    Ok(u64::from_le_bytes(arr))
}

fn header_f32(bytes: &[u8], off: usize) -> Result<f32, String> {
    Ok(f32::from_bits(header_u32(bytes, off)?))
}

struct BsnowHeader {
    vertices: u32,
    indices: u32,
    air: u32,
    flags: u32,
}

fn parse_bsnow002_header(bytes: &[u8]) -> Result<BsnowHeader, String> {
    if bytes.len() < 160 {
        return Err(format!(
            "truncated BSNOW002 header ({} bytes < 160)",
            bytes.len()
        ));
    }
    if bytes.get(..8) != Some(b"BSNOW002".as_slice()) {
        return Err("bad BSNOW002 outer magic".to_string());
    }
    let version = header_u32(bytes, 8)?;
    if version != 2 {
        return Err(format!("unsupported BSNOW002 version {version}"));
    }
    let _outer_flags = header_u32(bytes, 12)?;
    let frame = header_u32(bytes, 16)?;
    let _chunk_count = header_u32(bytes, 20)?;
    let raw_len = header_u64(bytes, 24)?;
    if raw_len < 128 {
        return Err(format!("BSNOW002 raw_len {raw_len} < 128"));
    }
    let inner = &bytes[32..160];
    if inner.get(..8) != Some(b"BSNOW001".as_slice()) {
        return Err("bad BSNOW002 inner BSNOW001 magic".to_string());
    }
    let inner_version = header_u32(inner, 8)?;
    if inner_version != 1 {
        return Err(format!(
            "unsupported inner BSNOW001 version {inner_version}"
        ));
    }
    let flags = header_u32(inner, 12)?;
    let inner_frame = header_u32(inner, 16)?;
    let vertices = header_u32(inner, 20)?;
    let indices = header_u32(inner, 24)?;
    let air = header_u32(inner, 28)?;
    let _inner_chunks = header_u32(inner, 32)?;
    let frame_check = header_u32(inner, 36)?;
    if inner_frame != frame || frame_check != frame {
        return Err(format!(
            "BSNOW002 frame mismatch (outer {frame}, inner {inner_frame}, check {frame_check})"
        ));
    }
    for axis in 0..3 {
        let min = header_f32(inner, 40 + axis * 4)?;
        let max = header_f32(inner, 52 + axis * 4)?;
        if !min.is_finite() || !max.is_finite() || min > max {
            return Err("invalid BSNOW002 finite bounds".to_string());
        }
    }
    Ok(BsnowHeader {
        vertices,
        indices,
        air,
        flags,
    })
}

#[derive(Debug, Clone, Default, PartialEq)]
pub struct SnowWadingBlendStats {
    pub snow_sources: usize,
    pub cache_dirs: Vec<PathBuf>,
    pub snow_material: String,
    pub contact_targets: usize,
    pub graph_has_principled: bool,
    pub graph_has_light_path: bool,
    pub graph_has_add_closure: bool,
    pub graph_has_mix_closure: bool,
    pub bsnow_frames: usize,
    pub max_vertices: u32,
    pub max_indices: u32,
    pub max_air: u32,
    pub frames_with_contacts: usize,
    pub frames_with_cling: usize,
    pub max_snow_pack: f32,
    pub packed_verts: usize,
    pub clean_verts: usize,
}

/// Inspect a saved snow-wading .blend: BASIMSRC source metadata, Snow.Look
/// material graph, cached BSNOW002 frame headers and per-vertex snow_pack
/// attributes written by s.snow_apply_contact.
pub fn inspect_blend_snow_wading(
    blend_path: &Path,
    work_dir: &Path,
) -> Result<SnowWadingBlendStats, String> {
    let bytes = fs::read(blend_path).map_err(|e| format!("read {}: {e}", blend_path.display()))?;
    let blend = ba_data_abi::blend::Blend::parse(&bytes)
        .map_err(|e| format!("parse {}: {e}", blend_path.display()))?;
    let mut eng = NativeEngine::new().map_err(|e| format!("NativeEngine::new failed: {e}"))?;
    eng.file_open(blend_path)
        .map_err(|e| format!("file_open {} failed: {e}", blend_path.display()))?;
    let scene = eng.active_scene().map_err(|e| format!("active_scene: {e}"))?;
    let prop_bytes = eng
        .idprop_get_bytes(scene, "baku_sim_sources")
        .map_err(|e| format!("scene missing BASIMSRC 'baku_sim_sources' ID property: {e}"))?;
    let sources = parse_basimsrc_snow(&prop_bytes)?;
    if sources.is_empty() {
        return Err("BASIMSRC contains 0 snow sources (snow_count < 1)".to_string());
    }

    let mut stats = SnowWadingBlendStats {
        snow_sources: sources.len(),
        snow_material: sources[0].snow_material.clone(),
        contact_targets: sources.iter().map(|s| s.contact_targets).sum(),
        ..Default::default()
    };

    let material_name = if stats.snow_material.is_empty() {
        "Snow.Look".to_string()
    } else {
        stats.snow_material.clone()
    };
    let material = blend
        .materials()
        .find(|m| m.name == material_name)
        .or_else(|| blend.materials().find(|m| m.name == "Snow.Look"))
        .ok_or_else(|| {
            format!(
                "missing snow material '{material_name}' (or 'Snow.Look') in {}",
                blend_path.display()
            )
        })?;
    let snap = eng.snapshot();
    let mut scratch = ba_core::scene::rebuild(&snap)
        .map_err(|e| format!("scene snapshot rebuild failed: {e:#}"))?;
    let base = blend_path.parent().unwrap_or(work_dir);
    let graph = ba_core::blend_bridge::material_graph(&blend, &material, &mut scratch, base)
        .map_err(|e| format!("material_graph '{}': {e}", material.name))?;
    let has_ty = |ty: &str| graph.nodes.values().any(|n| n.ty == ty);
    stats.graph_has_principled = has_ty("principled_bsdf");
    stats.graph_has_light_path = has_ty("light_path");
    stats.graph_has_add_closure = has_ty("add_closure");
    stats.graph_has_mix_closure = has_ty("mix_closure");

    for src in &sources {
        let raw = PathBuf::from(&src.cache_dir);
        let dir = if raw.is_absolute() {
            raw
        } else {
            let from_blend = blend_path.parent().unwrap_or(work_dir).join(&raw);
            if from_blend.is_dir() {
                from_blend
            } else {
                work_dir.join(&raw)
            }
        };
        stats.cache_dirs.push(dir.clone());
        let Ok(entries) = fs::read_dir(&dir) else {
            continue;
        };
        let mut files: Vec<PathBuf> = entries
            .flatten()
            .map(|e| e.path())
            .filter(|p| {
                p.is_file()
                    && p.file_name().and_then(|n| n.to_str()).is_some_and(|n| {
                        n.starts_with("snow_") && n.ends_with(".bsnow")
                    })
            })
            .collect();
        files.sort();
        for file in files {
            let data = fs::read(&file).map_err(|e| format!("read {}: {e}", file.display()))?;
            let hdr = parse_bsnow002_header(&data)
                .map_err(|e| format!("{}: {e}", file.display()))?;
            stats.bsnow_frames += 1;
            stats.max_vertices = stats.max_vertices.max(hdr.vertices);
            stats.max_indices = stats.max_indices.max(hdr.indices);
            stats.max_air = stats.max_air.max(hdr.air);
            if hdr.flags & 8 != 0 {
                stats.frames_with_contacts += 1;
            }
            if hdr.flags & 16 != 0 {
                stats.frames_with_cling += 1;
            }
        }
    }

    for obj in eng.items(Kind::Object) {
        let Ok(attrs) = eng.mesh_generic_attributes(obj) else {
            continue;
        };
        for attr in attrs {
            if attr.name != "snow_pack" || attr.domain != ba_data_abi::blend::mesh::MeshDomain::Point {
                continue;
            }
            if let ba_data_abi::blend::mesh::AttributeValues::Float(vals) = attr.values {
                for v in vals {
                    if !v.is_finite() {
                        continue;
                    }
                    stats.max_snow_pack = stats.max_snow_pack.max(v);
                    if v > 0.05 {
                        stats.packed_verts += 1;
                    }
                    if v == 0.0 {
                        stats.clean_verts += 1;
                    }
                }
            }
        }
    }

    Ok(stats)
}

/// Extract `(cache_hit, artifact_hash)` from a `ba run` stdout log.
pub fn extract_run_cache_info(text: &str) -> Option<(bool, String)> {
    for line in text.lines() {
        let t = line.trim();
        if t.starts_with('{')
            && let Ok(v) = parse_json(t)
        {
            let blood = v.get("blood").unwrap_or(&v);
            if let (Some(hit), Some(hash)) = (
                blood.get("cache_hit").and_then(JVal::as_bool),
                blood.get("artifact_hash").and_then(JVal::as_str),
            ) {
                return Some((hit, hash.to_string()));
            }
        }
    }
    None
}

/// Extract positive `worker_pid` integers from `ba run` logs or TOML/plain text.
pub fn extract_worker_pids(text: &str) -> Vec<u32> {
    let mut out = Vec::new();
    let needle = "worker_pid";
    let mut rest = text;
    while let Some(idx) = rest.find(needle) {
        let after = &rest[idx + needle.len()..];
        let trimmed = after.trim_start_matches(|c: char| {
            c == '"' || c == '\'' || c == ':' || c == '=' || c.is_ascii_whitespace()
        });
        let digits_len = trimmed.bytes().take_while(|b| b.is_ascii_digit()).count();
        if digits_len > 0
            && let Ok(pid) = trimmed[..digits_len].parse::<u32>()
            && pid > 0
        {
            out.push(pid);
        }
        rest = after;
    }
    out
}

pub fn check_worker_pid_reuse(name: &str, pids: &[u32]) -> OracleCheck {
    if pids.len() < 2 {
        return OracleCheck::fail(
            name,
            format!(
                "expected >= 2 non-zero worker_pid observations across warm runs, found {pids:?}"
            ),
        );
    }
    let first = pids[0];
    if pids.iter().all(|&p| p == first && p > 0) {
        OracleCheck::pass(
            name,
            format!("reused warm worker_pid={first} across {} runs", pids.len()),
        )
    } else {
        OracleCheck::fail(
            name,
            format!("worker_pid changed across warm runs: {pids:?}"),
        )
    }
}

#[cfg(test)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct TranscriptMetrics {
    pub compile_errors: u32,
    pub retries: u32,
    pub ba_runs: u32,
}

#[cfg(test)]
pub fn parse_transcript_metrics(text: &str) -> TranscriptMetrics {
    let (eff, _) = super::opencode::analyze_plain_transcript(text);
    TranscriptMetrics {
        compile_errors: eff.compile_errors,
        retries: eff.retries,
        ba_runs: eff.ba_runs,
    }
}

/// Inspect `runtime_dir` (and optional `tmp_dir`) plus `/proc` for lingering
/// `ba-daemon` AND `ba-cycles-worker` processes or socket files.
///
/// Gives an ephemeral daemon that is already shutting down (after `ba run` or
/// `session.shutdown` returns) up to 500 ms to finish exiting so fast release
/// runs do not race process teardown. Truly leaked daemons remain alive.
pub fn check_daemon_leaks_with_tmp(runtime_dir: &Path, tmp_dir: Option<&Path>) -> DaemonLeakSummary {
    let sample = || {
        let mut leaked_sockets = Vec::new();
        let sock_dir = runtime_dir.join("sockets");
        if let Ok(entries) = fs::read_dir(&sock_dir) {
            for entry in entries.flatten() {
                let p = entry.path();
                if p.exists() || p.symlink_metadata().is_ok() {
                    leaked_sockets.push(p.display().to_string());
                }
            }
        }
        leaked_sockets.sort();

        let (mut leaked_pids, mut leaked_worker_pids) = find_runtime_pids(runtime_dir, tmp_dir);
        leaked_pids.sort_unstable();
        leaked_pids.dedup();
        leaked_worker_pids.sort_unstable();
        leaked_worker_pids.dedup();

        DaemonLeakSummary {
            clean: leaked_pids.is_empty()
                && leaked_worker_pids.is_empty()
                && leaked_sockets.is_empty(),
            leaked_pids,
            leaked_worker_pids,
            leaked_sockets,
        }
    };

    let mut last = sample();
    for _ in 0..10 {
        if last.clean {
            return last;
        }
        std::thread::sleep(std::time::Duration::from_millis(50));
        last = sample();
    }
    last
}

#[cfg(target_os = "linux")]
fn find_runtime_pids(runtime_dir: &Path, tmp_dir: Option<&Path>) -> (Vec<u32>, Vec<u32>) {
    let mut needles: Vec<String> = vec![runtime_dir.to_string_lossy().into_owned()];
    if let Ok(c) = fs::canonicalize(runtime_dir) {
        let s = c.to_string_lossy().into_owned();
        if !needles.contains(&s) {
            needles.push(s);
        }
    }
    if let Some(td) = tmp_dir {
        let s = td.to_string_lossy().into_owned();
        if !needles.contains(&s) {
            needles.push(s);
        }
        if let Ok(c) = fs::canonicalize(td) {
            let cs = c.to_string_lossy().into_owned();
            if !needles.contains(&cs) {
                needles.push(cs);
            }
        }
    }

    let mut daemons = Vec::new();
    let mut workers = Vec::new();
    let Ok(entries) = fs::read_dir("/proc") else {
        return (daemons, workers);
    };
    let my_pid = std::process::id();
    for entry in entries.flatten() {
        let name = entry.file_name();
        let Some(name_s) = name.to_str() else {
            continue;
        };
        let Ok(pid) = name_s.parse::<u32>() else {
            continue;
        };
        if pid == my_pid {
            continue;
        }
        let Ok(raw_cmd) = fs::read(entry.path().join("cmdline")) else {
            continue;
        };
        if raw_cmd.is_empty() {
            continue;
        }
        // Check argv[0] basename so we don't match unrelated shells mentioning ba-daemon.
        let argv0_end = raw_cmd.iter().position(|&b| b == 0).unwrap_or(raw_cmd.len());
        let argv0 = String::from_utf8_lossy(&raw_cmd[..argv0_end]);
        let base = argv0.rsplit('/').next().unwrap_or(&argv0);
        let is_daemon = base == "ba-daemon";
        let is_worker = base == "ba-cycles-worker";
        if !is_daemon && !is_worker {
            continue;
        }
        // Skip already-exited zombie/dead processes awaiting parent reap.
        if let Ok(stat) = fs::read_to_string(entry.path().join("stat"))
            && let Some(after_comm) = stat.rsplit_once(')').map(|(_, r)| r.trim_start())
            && matches!(after_comm.as_bytes().first(), Some(b'Z' | b'X'))
        {
            continue;
        }
        let cmd_text = String::from_utf8_lossy(&raw_cmd);
        let mut matched = needles.iter().any(|n| cmd_text.contains(n.as_str()));
        if !matched && let Ok(raw_env) = fs::read(entry.path().join("environ")) {
            let env_text = String::from_utf8_lossy(&raw_env);
            matched = needles.iter().any(|n| env_text.contains(n.as_str()));
        }
        if matched {
            if is_daemon {
                daemons.push(pid);
            } else {
                workers.push(pid);
            }
        }
    }
    (daemons, workers)
}

#[cfg(not(target_os = "linux"))]
fn find_runtime_pids(runtime_dir: &Path, tmp_dir: Option<&Path>) -> (Vec<u32>, Vec<u32>) {
    let _ = (runtime_dir, tmp_dir);
    (Vec::new(), Vec::new())
}

/// Best-effort cleanup of any `ba-daemon` or `ba-cycles-worker` left behind in
/// `runtime_dir` / `tmp_dir` after the leak check has already been recorded.
pub fn cleanup_runtime_daemons_with_tmp(
    runtime_dir: &Path,
    tmp_dir: Option<&Path>,
    ba_bin: &Path,
) {
    let _ = Command::new(ba_bin)
        .args(["daemon", "stop", "--all"])
        .env("BAKU_RUNTIME_DIR", runtime_dir)
        .output();
    #[cfg(unix)]
    {
        let (daemons, workers) = find_runtime_pids(runtime_dir, tmp_dir);
        for pid in daemons.iter().chain(workers.iter()) {
            unsafe {
                libc::kill(*pid as libc::pid_t, libc::SIGTERM);
            }
        }
        if !daemons.is_empty() || !workers.is_empty() {
            std::thread::sleep(std::time::Duration::from_millis(150));
            let (d2, w2) = find_runtime_pids(runtime_dir, tmp_dir);
            for pid in d2.iter().chain(w2.iter()) {
                unsafe {
                    libc::kill(*pid as libc::pid_t, libc::SIGKILL);
                }
            }
        }
    }
    #[cfg(not(unix))]
    let _ = tmp_dir;
}

/// Parse `master_path` and `shot_path` with `ba_data_abi::blend::Blend::parse` and prove
/// `root_name` (with at least one parented descendant child in `master_path`) is
/// linked into `shot_path` via a real `Library` (`LI`) datablock and local
/// `IDOverrideLibrary` overrides — never copied or appended.
pub fn check_linked_master_override(
    name: &str,
    master_path: &Path,
    shot_path: &Path,
    root_name: &str,
) -> OracleCheck {
    use std::collections::{HashMap, HashSet, VecDeque};

    let master_bytes = match fs::read(master_path) {
        Ok(b) => b,
        Err(e) => return OracleCheck::fail(name, format!("read {}: {e}", master_path.display())),
    };
    let shot_bytes = match fs::read(shot_path) {
        Ok(b) => b,
        Err(e) => return OracleCheck::fail(name, format!("read {}: {e}", shot_path.display())),
    };
    let master = match ba_data_abi::blend::Blend::parse(&master_bytes) {
        Ok(b) => b,
        Err(e) => return OracleCheck::fail(name, format!("parse {}: {e}", master_path.display())),
    };
    let shot = match ba_data_abi::blend::Blend::parse(&shot_bytes) {
        Ok(b) => b,
        Err(e) => return OracleCheck::fail(name, format!("parse {}: {e}", shot_path.display())),
    };

    let Some(master_root) = master
        .ids("OB")
        .find(|v| v.ptr("id.lib") == 0 && v.id_name() == root_name)
    else {
        return OracleCheck::fail(
            name,
            format!("master {} has no local object {root_name:?}", master_path.display()),
        );
    };

    // Collect transitive parent -> child hierarchy under `root_name` in the master.
    let mut children_by_parent: HashMap<u64, Vec<(u64, String)>> = HashMap::new();
    let mut master_name_by_old: HashMap<u64, String> = HashMap::new();
    for ob in master.ids("OB") {
        if ob.ptr("id.lib") != 0 {
            continue;
        }
        master_name_by_old.insert(ob.old(), ob.id_name().to_owned());
        let parent = ob.ptr("parent");
        if parent != 0 {
            children_by_parent
                .entry(parent)
                .or_default()
                .push((ob.old(), ob.id_name().to_owned()));
        }
    }
    let mut expected_parent_name: HashMap<String, String> = HashMap::new();
    let mut descendants: Vec<String> = Vec::new();
    let mut seen = HashSet::new();
    let mut queue = VecDeque::new();
    seen.insert(master_root.old());
    queue.push_back(master_root.old());
    while let Some(p) = queue.pop_front() {
        let p_name = master_name_by_old.get(&p).cloned().unwrap_or_default();
        if let Some(kids) = children_by_parent.get(&p) {
            for (kid_old, kid_name) in kids {
                if seen.insert(*kid_old) {
                    expected_parent_name.insert(kid_name.clone(), p_name.clone());
                    descendants.push(kid_name.clone());
                    queue.push_back(*kid_old);
                }
            }
        }
    }
    if descendants.is_empty() {
        return OracleCheck::fail(
            name,
            format!(
                "master {} object {root_name:?} has no parented child objects",
                master_path.display()
            ),
        );
    }

    // Match a `Library` (`LI`) datablock in `shot.blend` resolving to `master_path`.
    let master_canon = match fs::canonicalize(master_path) {
        Ok(p) => p,
        Err(e) => {
            return OracleCheck::fail(name, format!("canonicalize {}: {e}", master_path.display()));
        }
    };
    let shot_str = shot_path.to_str();
    let libs: Vec<_> = shot.libraries().collect();
    let Some(lib) = libs.iter().find(|lib| {
        let resolved = ba_data_abi::blend::linked::resolve_library_path(shot_str, &lib.path);
        fs::canonicalize(&resolved).is_ok_and(|c| c == master_canon)
    }) else {
        let found: Vec<&str> = libs.iter().map(|l| l.path.as_str()).collect();
        return OracleCheck::fail(
            name,
            format!(
                "shot {} has no Library (LI) resolving to {} (found: {found:?})",
                shot_path.display(),
                master_path.display()
            ),
        );
    };

    // Index linked reference OB datablocks from `lib` and local override OB datablocks.
    let mut linked_by_name: HashMap<String, u64> = HashMap::new();
    let mut override_by_ref: HashMap<u64, (u64, u64)> = HashMap::new(); // ref_old -> (ov_old, parent_old)
    for ob in shot.ids("OB") {
        let lib_ptr = ob.ptr("id.lib");
        if lib_ptr == lib.old {
            linked_by_name.insert(ob.id_name().to_owned(), ob.old());
        } else if lib_ptr == 0
            && let Some(ov) = ob.follow("id.override_library")
        {
            let ref_old = ov.ptr("reference");
            if ref_old != 0 {
                override_by_ref.insert(ref_old, (ob.old(), ob.ptr("parent")));
            }
        }
    }

    let Some(&linked_root) = linked_by_name.get(root_name) else {
        return OracleCheck::fail(
            name,
            format!("shot {} has no linked reference OB {root_name:?} from {:?}", shot_path.display(), lib.path),
        );
    };
    if !override_by_ref.contains_key(&linked_root) {
        return OracleCheck::fail(
            name,
            format!(
                "shot {} has linked OB {root_name:?} without a local IDOverrideLibrary override",
                shot_path.display()
            ),
        );
    }

    for child_name in &descendants {
        let Some(&linked_child) = linked_by_name.get(child_name) else {
            return OracleCheck::fail(
                name,
                format!("missing linked descendant OB {child_name:?} in {}", shot_path.display()),
            );
        };
        let Some(&(_, ov_parent)) = override_by_ref.get(&linked_child) else {
            return OracleCheck::fail(
                name,
                format!(
                    "descendant OB {child_name:?} in {} is missing a local IDOverrideLibrary override",
                    shot_path.display()
                ),
            );
        };
        if let Some(parent_name) = expected_parent_name.get(child_name)
            && let Some(&linked_parent) = linked_by_name.get(parent_name)
            && let Some(&(expected_ov_parent, _)) = override_by_ref.get(&linked_parent)
            && ov_parent != expected_ov_parent
        {
            return OracleCheck::fail(
                name,
                format!(
                    "descendant override {child_name:?} is not parented to override {parent_name:?}"
                ),
            );
        }
    }

    OracleCheck::pass(
        name,
        format!(
            "real Library link {:?} + local overrides for {root_name:?} and {} descendant(s) {descendants:?}",
            lib.path,
            descendants.len()
        ),
    )
}

fn object_world_pos(eng: &mut NativeEngine, obj: ba_core::dom::Handle, frame: i32) -> Result<[f64; 3], String> {
    eng.frame_set(frame)
        .map_err(|e| format!("frame_set({frame}): {e}"))?;
    let mw = eng
        .get_json(obj, "matrix_world")
        .map_err(|e| format!("matrix_world at frame {frame}: {e}"))?;
    let arr = mw
        .as_array()
        .ok_or_else(|| format!("matrix_world at frame {frame} is not an array"))?;
    if arr.len() < 16 {
        return Err(format!("matrix_world at frame {frame} has {} elements", arr.len()));
    }
    Ok([
        arr[12].as_f64().unwrap_or(0.0),
        arr[13].as_f64().unwrap_or(0.0),
        arr[14].as_f64().unwrap_or(0.0),
    ])
}

fn vec3_sub(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn vec3_len(v: [f64; 3]) -> f64 {
    (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt()
}

fn active_marker_camera(eng: &NativeEngine, frame: i32) -> Result<Option<ba_core::dom::Handle>, String> {
    let scene = eng.active_scene().map_err(|e| format!("active_scene: {e}"))?;
    let markers = eng
        .collection_items(scene, "timeline_markers")
        .map_err(|e| format!("timeline_markers: {e}"))?;
    let mut eligible: Vec<(i32, usize, ba_core::dom::Handle)> = Vec::new();
    for (idx, marker) in markers.into_iter().enumerate() {
        let Ok(Some(cam)) = eng.ptr(marker, "camera") else {
            continue;
        };
        let is_cam = eng
            .ptr(cam, "data")
            .ok()
            .flatten()
            .is_some_and(|d| eng.kind(d).is_ok_and(|k| k == Kind::Camera));
        if !is_cam {
            continue;
        }
        let hidden = eng
            .get_json(cam, "hide_render")
            .ok()
            .and_then(|v| v.as_bool())
            .unwrap_or(false);
        if hidden {
            continue;
        }
        let mf = eng
            .value(marker)
            .map_err(|e| format!("marker value: {e}"))?
            .int("frame") as i32;
        eligible.push((mf, idx, cam));
    }
    if eligible.is_empty() {
        return Ok(None);
    }
    eligible.sort_by_key(|&(f, idx, _)| (f, idx));
    let mut dedup: Vec<(i32, ba_core::dom::Handle)> = Vec::with_capacity(eligible.len());
    for (f, _, cam) in eligible {
        if dedup.last().is_some_and(|&(pf, _)| pf == f) {
            continue;
        }
        dedup.push((f, cam));
    }
    let pos = dedup.partition_point(|&(f, _)| f <= frame);
    Ok(Some(if pos == 0 { dedup[0].1 } else { dedup[pos - 1].1 }))
}

fn read_vec3_prop(eng: &NativeEngine, h: ba_core::dom::Handle, prop: &str) -> [f64; 3] {
    eng.get_json(h, prop)
        .ok()
        .and_then(|v| {
            let a = v.as_array()?;
            Some([
                a.first()?.as_f64()?,
                a.get(1)?.as_f64()?,
                a.get(2)?.as_f64()?,
            ])
        })
        .unwrap_or([0.0; 3])
}

/// Verify smooth, zero-teleport motion of `root_name` across `cut_frame - 2..=cut_frame + 1`
/// (and non-trivial motion across `0..=24`), plus a real camera switch between
/// `cut_frame - 1` and `cut_frame`.
pub fn check_continuity_and_camera_cut(
    shot_path: &Path,
    root_name: &str,
    cut_frame: i32,
    max_jump_m: f64,
) -> (OracleCheck, OracleCheck) {
    let mut eng = match NativeEngine::open(shot_path) {
        Ok(e) => e,
        Err(e) => {
            let msg = format!("open {}: {e}", shot_path.display());
            return (
                OracleCheck::fail("continuity_across_cut", msg.clone()),
                OracleCheck::fail("camera_cut_switch", msg),
            );
        }
    };

    let continuity = (|| -> Result<String, String> {
        let hero = eng
            .find(Kind::Object, root_name)
            .map_err(|e| format!("find {root_name:?}: {e}"))?;
        let p0 = object_world_pos(&mut eng, hero, 0)?;
        let p24 = object_world_pos(&mut eng, hero, 24)?;
        let pm2 = object_world_pos(&mut eng, hero, cut_frame - 2)?;
        let pm1 = object_world_pos(&mut eng, hero, cut_frame - 1)?;
        let pc = object_world_pos(&mut eng, hero, cut_frame)?;
        let pp1 = object_world_pos(&mut eng, hero, cut_frame + 1)?;

        let total = vec3_len(vec3_sub(p24, p0));
        if total < 0.1 {
            return Err(format!(
                "{root_name:?} barely moved across frames 0..24: displacement = {total:.4} m (need >= 0.10 m)"
            ));
        }
        let v_before = vec3_sub(pm1, pm2);
        let v_cut = vec3_sub(pc, pm1);
        let v_after = vec3_sub(pp1, pc);
        let step_cut = vec3_len(v_cut);
        if step_cut <= 1e-4 {
            return Err(format!(
                "{root_name:?} is stationary across cut {}->{}: step = {step_cut:.6} m",
                cut_frame - 1,
                cut_frame
            ));
        }
        let v_expected = [
            0.5 * (v_before[0] + v_after[0]),
            0.5 * (v_before[1] + v_after[1]),
            0.5 * (v_before[2] + v_after[2]),
        ];
        let jump = vec3_len(vec3_sub(v_cut, v_expected));
        if jump >= max_jump_m {
            return Err(format!(
                "discontinuity across cut {}->{}: {jump:.4} m (>= {max_jump_m:.4} m); p{}={pm2:?} p{}={pm1:?} p{}={pc:?} p{}={pp1:?}",
                cut_frame - 1,
                cut_frame,
                cut_frame - 2,
                cut_frame - 1,
                cut_frame,
                cut_frame + 1,
            ));
        }
        Ok(format!(
            "smooth motion across {}..{}: total={total:.3} m, cut_step={step_cut:.4} m, discontinuity={jump:.5} m (< {max_jump_m:.4} m)",
            cut_frame - 2,
            cut_frame + 1
        ))
    })();

    let cam_check = (|| -> Result<String, String> {
        let f_a = cut_frame - 1;
        let f_b = cut_frame;
        let cam_a = active_marker_camera(&eng, f_a)?
            .ok_or_else(|| format!("no camera-bound timeline marker active at frame {f_a}"))?;
        let cam_b = active_marker_camera(&eng, f_b)?
            .ok_or_else(|| format!("no camera-bound timeline marker active at frame {f_b}"))?;
        let name_a = eng.value(cam_a).map(|v| v.id_name().to_owned()).unwrap_or_default();
        let name_b = eng.value(cam_b).map(|v| v.id_name().to_owned()).unwrap_or_default();
        if cam_a == cam_b {
            return Err(format!(
                "frames {f_a} and {f_b} resolve to the same camera {name_a:?}"
            ));
        }
        let loc_diff = vec3_len(vec3_sub(
            read_vec3_prop(&eng, cam_a, "location"),
            read_vec3_prop(&eng, cam_b, "location"),
        ));
        let rot_diff = vec3_len(vec3_sub(
            read_vec3_prop(&eng, cam_a, "rotation_euler"),
            read_vec3_prop(&eng, cam_b, "rotation_euler"),
        ));
        let lens_of = |c: ba_core::dom::Handle| -> f64 {
            eng.ptr(c, "data")
                .ok()
                .flatten()
                .and_then(|d| eng.get_json(d, "lens").ok())
                .and_then(|v| v.as_f64())
                .unwrap_or(0.0)
        };
        let lens_a = lens_of(cam_a);
        let lens_b = lens_of(cam_b);
        let lens_diff = (lens_a - lens_b).abs();
        if loc_diff <= 0.05 && rot_diff <= 0.02 && lens_diff <= 1.0 {
            return Err(format!(
                "cameras {name_a:?} and {name_b:?} have nearly identical pose/lens (dloc={loc_diff:.3}m, drot={rot_diff:.3}rad, dlens={lens_diff:.2}mm)"
            ));
        }
        Ok(format!(
            "frame {f_a} ({name_a:?}, {lens_a:.1}mm) -> frame {f_b} ({name_b:?}, {lens_b:.1}mm), dloc={loc_diff:.2}m, drot={rot_diff:.2}rad"
        ))
    })();

    (
        match continuity {
            Ok(msg) => OracleCheck::pass("continuity_across_cut", msg),
            Err(msg) => OracleCheck::fail("continuity_across_cut", msg),
        },
        match cam_check {
            Ok(msg) => OracleCheck::pass("camera_cut_switch", msg),
            Err(msg) => OracleCheck::fail("camera_cut_switch", msg),
        },
    )
}

/// Verify that pixels changed between `before_path` and `after_path` shifted from
/// blue-dominant to red-dominant (immune to static background color such as sky).
pub fn check_png_blue_to_red_shift(name: &str, before_path: &Path, after_path: &Path) -> OracleCheck {
    let before = match image::open(before_path) {
        Ok(img) => img.to_rgb8(),
        Err(e) => return OracleCheck::fail(name, format!("open {}: {e}", before_path.display())),
    };
    let after = match image::open(after_path) {
        Ok(img) => img.to_rgb8(),
        Err(e) => return OracleCheck::fail(name, format!("open {}: {e}", after_path.display())),
    };
    if before.dimensions() != after.dimensions() {
        return OracleCheck::fail(
            name,
            format!(
                "dimension mismatch: {:?} vs {:?}",
                before.dimensions(),
                after.dimensions()
            ),
        );
    }

    let mut changed = 0usize;
    let mut sum_rb_before = 0.0f64;
    let mut sum_rb_after = 0.0f64;
    let mut blue_before = 0usize;
    let mut red_before = 0usize;
    let mut blue_after = 0usize;
    let mut red_after = 0usize;

    for (pb, pa) in before.pixels().zip(after.pixels()) {
        let rb = pb[0] as f64 / 255.0;
        let gb = pb[1] as f64 / 255.0;
        let bb = pb[2] as f64 / 255.0;
        let ra = pa[0] as f64 / 255.0;
        let ga = pa[1] as f64 / 255.0;
        let ba = pa[2] as f64 / 255.0;
        let delta = (ra - rb).abs() + (ga - gb).abs() + (ba - bb).abs();
        if delta > 0.12 {
            changed += 1;
            sum_rb_before += rb - bb;
            sum_rb_after += ra - ba;
            if bb > rb + 0.08 && bb > gb + 0.03 {
                blue_before += 1;
            }
            if rb > bb + 0.08 && rb > gb + 0.03 {
                red_before += 1;
            }
            if ba > ra + 0.08 && ba > ga + 0.03 {
                blue_after += 1;
            }
            if ra > ba + 0.08 && ra > ga + 0.03 {
                red_after += 1;
            }
        }
    }

    if changed < 50 {
        return OracleCheck::fail(
            name,
            format!("only {changed} pixels changed after mutating master material (need >= 50)"),
        );
    }
    let mean_rb_before = sum_rb_before / changed as f64;
    let mean_rb_after = sum_rb_after / changed as f64;
    if mean_rb_before < -0.08
        && mean_rb_after > 0.08
        && blue_before > red_before
        && red_after > blue_after
    {
        OracleCheck::pass(
            name,
            format!(
                "{changed} changed px shifted blue->red: mean(R-B) {mean_rb_before:+.3} -> {mean_rb_after:+.3} (blue {blue_before}->{blue_after}, red {red_before}->{red_after})"
            ),
        )
    } else {
        OracleCheck::fail(
            name,
            format!(
                "{changed} changed px did not shift blue->red: mean(R-B) {mean_rb_before:+.3} -> {mean_rb_after:+.3} (blue {blue_before}->{blue_after}, red {red_before}->{red_after})"
            ),
        )
    }
}

/// Mutate `master_path` blue materials to red (restoring the original bytes on drop),
/// re-render `shot_path` at `frame` via `ba` without touching `shot_path`, and prove
/// the rendered pixels shifted from blue-dominant to red-dominant.
#[allow(clippy::too_many_arguments)]
pub fn check_live_master_propagation(
    name: &str,
    work_dir: &Path,
    tmp_dir: &Path,
    runtime_dir: &Path,
    ba_bin: &Path,
    daemon_bin: &Path,
    device: &str,
    master_path: &Path,
    shot_path: &Path,
    frame: u32,
) -> OracleCheck {
    struct RestoreGuard<'a> {
        path: &'a Path,
        bytes: Vec<u8>,
    }
    impl Drop for RestoreGuard<'_> {
        fn drop(&mut self) {
            let _ = fs::write(self.path, &self.bytes);
        }
    }

    let master_bytes = match fs::read(master_path) {
        Ok(b) => b,
        Err(e) => return OracleCheck::fail(name, format!("read {}: {e}", master_path.display())),
    };
    let shot_bytes = match fs::read(shot_path) {
        Ok(b) => b,
        Err(e) => return OracleCheck::fail(name, format!("read {}: {e}", shot_path.display())),
    };
    let _restore = RestoreGuard {
        path: master_path,
        bytes: master_bytes,
    };

    let render_dir = tmp_dir.join("oracle_prop_render");
    let mutate_dir = tmp_dir.join("oracle_prop_mutate");
    if let Err(e) = fs::create_dir_all(&render_dir).and_then(|_| fs::create_dir_all(&mutate_dir)) {
        return OracleCheck::fail(name, format!("create oracle temp dirs: {e}"));
    }
    let render_script = render_dir.join("main.blood");
    let mutate_script = mutate_dir.join("main.blood");
    let before_png = tmp_dir.join("oracle_prop_before.png");
    let after_png = tmp_dir.join("oracle_prop_after.png");

    let render_src = format!(
        r#"use baku;

pub fn run(s: baku.Scene) needs {{ baku.Baku }} fails {{ baku.BaError }} {{
    let out = baku.arg_str("out", "prop.png")
    let film = baku.Film {{ width: 256u32, height: 192u32, samples: 8u32, device: "{device}" }}
    s.render(film, out, {frame}u32)?
}}
"#
    );
    let mutate_src = r#"use baku;

pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let out = baku.arg_str("out", "hero.blend")
    let mats = s.materials()?
    for m in mats {
        let c = m.get_base_color()?
        if c[2] > c[0] {
            let _ = m.set_base_color(0.95, 0.03, 0.03)?
        }
    }
    s.save_blend_current(out)?
}
"#;
    if let Err(e) = fs::write(&render_script, render_src).and_then(|_| fs::write(&mutate_script, mutate_src)) {
        return OracleCheck::fail(name, format!("write oracle scripts: {e}"));
    }

    let run_ba = |args: &[&str]| -> Result<(), String> {
        let mut cmd = Command::new(ba_bin);
        cmd.args(args)
            .current_dir(work_dir)
            .env("BAKU_RUNTIME_DIR", runtime_dir)
            .env("BAKU_DAEMON_BIN", daemon_bin)
            .env("BA_OFFLINE", "1")
            .env("TMPDIR", tmp_dir)
            .env("TMP", tmp_dir)
            .env("TEMP", tmp_dir);
        if device == "CPU" {
            cmd.env("BAKU_GPU", "0");
        }
        let out = cmd
            .output()
            .map_err(|e| format!("spawn {}: {e}", ba_bin.display()))?;
        if !out.status.success() {
            let stdout = String::from_utf8_lossy(&out.stdout);
            let stderr = String::from_utf8_lossy(&out.stderr);
            return Err(format!(
                "ba {} exited {:?}: {stdout}{stderr}",
                args.join(" "),
                out.status.code()
            ));
        }
        Ok(())
    };

    let shot_s = shot_path.to_string_lossy();
    let master_s = master_path.to_string_lossy();
    let render_s = render_script.to_string_lossy();
    let mutate_s = mutate_script.to_string_lossy();
    let before_arg = format!("out={}", before_png.display());
    let after_arg = format!("out={}", after_png.display());
    let master_arg = format!("out={}", master_path.display());
    let session = "oracle-prop";

    let step_res = (|| -> Result<(), String> {
        run_ba(&["--session", session, "session.open", "--path", &shot_s])
            .map_err(|e| format!("open shot (before): {e}"))?;
        run_ba(&["run", "--session", session, &render_s, "--", &before_arg])
            .map_err(|e| format!("pre-mutation render: {e}"))?;
        run_ba(&["--session", session, "session.open", "--path", &master_s])
            .map_err(|e| format!("open master: {e}"))?;
        run_ba(&["run", "--session", session, &mutate_s, "--", &master_arg])
            .map_err(|e| format!("master mutation: {e}"))?;
        run_ba(&["--session", session, "session.open", "--path", &shot_s])
            .map_err(|e| format!("reopen shot (after): {e}"))?;
        run_ba(&["run", "--session", session, &render_s, "--", &after_arg])
            .map_err(|e| format!("post-mutation render: {e}"))?;
        Ok(())
    })();
    let _ = run_ba(&["--session", session, "session.shutdown"]);
    if let Err(e) = step_res {
        return OracleCheck::fail(name, e);
    }

    match fs::read(shot_path) {
        Ok(after_shot) if after_shot == shot_bytes => {}
        Ok(_) => return OracleCheck::fail(name, "shot.blend was unexpectedly modified during propagation check"),
        Err(e) => return OracleCheck::fail(name, format!("re-read {}: {e}", shot_path.display())),
    }

    check_png_blue_to_red_shift(name, &before_png, &after_png)
}

/// Summary of binary `PointCloud` (`PT`) and mesh datablocks inspected directly
/// from a `.blend` file via `ba-blend` (zero string grep, zero tessellation).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct PointCloudBlendStats {
    pub file_bytes: u64,
    pub total_objects: usize,
    pub total_mesh_verts: usize,
    pub pointcloud_objects: usize,
    pub instance_clouds: usize,
    pub instance_count: usize,
    pub instance_protos: Vec<String>,
    pub missing_protos: Vec<String>,
    pub native_clouds: usize,
    pub native_point_count: usize,
}

/// Read an `IDP_STRING` ID property directly from a `ba-blend` SDNA datablock.
fn read_blend_idprop_str(id: ba_data_abi::blend::Value<'_>, key: &str) -> Option<String> {
    let root = ["id.properties", "id_properties", "properties", "prop"]
        .into_iter()
        .find_map(|path| id.follow(path))?;
    if root.ty() != "IDProperty" || root.int("type") != 6 {
        return None;
    }
    for child in root.list("data.group") {
        if child.ty() != "IDProperty" || child.string("name") != key {
            continue;
        }
        if child.int("type") != 0 {
            return None;
        }
        let subtype = child.int("subtype");
        if subtype != 0 && subtype != 1 {
            return None;
        }
        let len = usize::try_from(child.int("len")).ok()?;
        if len == 0 {
            return Some(String::new());
        }
        let bytes = child.data("data.pointer")?;
        let slice = bytes.get(..len)?;
        let end = slice.iter().position(|&b| b == 0).unwrap_or(slice.len());
        return std::str::from_utf8(&slice[..end]).ok().map(str::to_owned);
    }
    None
}

/// Inspect a `.blend` file's `OB_POINTCLOUD` / `PT` datablocks and mesh vertex
/// totals using `ba-blend` directly.
pub fn inspect_blend_pointclouds(path: &Path) -> Result<PointCloudBlendStats, String> {
    use ba_data_abi::blend::scene::ObjectType;
    use ba_data_abi::blend::strands::{PointAttrValues, read_pointcloud_data};
    use std::collections::HashSet;

    let bytes = fs::read(path).map_err(|e| format!("read {}: {e}", path.display()))?;
    let file_bytes = bytes.len() as u64;
    let blend = ba_data_abi::blend::Blend::parse(&bytes)
        .map_err(|e| format!("parse {}: {e}", path.display()))?;

    let mut obj_names = HashSet::new();
    let mut total_objects = 0usize;
    for ob in blend.ids("OB") {
        total_objects += 1;
        obj_names.insert(ob.id_name().to_owned());
    }
    let mut mesh_names = HashSet::new();
    let mut total_mesh_verts = 0usize;
    for me in blend.ids("ME") {
        mesh_names.insert(me.id_name().to_owned());
        let v = if me.field("verts_num").is_some() {
            me.int("verts_num")
        } else if me.field("totvert").is_some() {
            me.int("totvert")
        } else {
            0
        };
        if let Ok(n) = usize::try_from(v) {
            total_mesh_verts = total_mesh_verts.saturating_add(n);
        }
    }

    let mut stats = PointCloudBlendStats {
        file_bytes,
        total_objects,
        total_mesh_verts,
        ..Default::default()
    };

    for obj in blend.objects() {
        if obj.ty != ObjectType::PointCloud || obj.data == 0 {
            continue;
        }
        let Some(pt) = blend.get(obj.data).filter(|v| v.ty() == "PointCloud") else {
            continue;
        };
        stats.pointcloud_objects += 1;
        let Some(data) = read_pointcloud_data(&blend, obj.data) else {
            continue;
        };
        if data.count == 0
            || data.positions.len() != data.count
            || data.radii.len() != data.count
            || !data
                .positions
                .iter()
                .all(|p| p.iter().all(|v| v.is_finite()))
            || !data.radii.iter().all(|&r| r.is_finite() && r >= 0.0)
        {
            continue;
        }

        let proto = read_blend_idprop_str(pt, NativeEngine::INSTANCE_PROTO_PROP)
            .filter(|s| !s.is_empty());
        let proto_mesh = read_blend_idprop_str(pt, NativeEngine::INSTANCE_MESH_PROP)
            .filter(|s| !s.is_empty());

        let has_axis = |axis: &str| {
            data.attrs.iter().any(|(name, vals)| {
                name == axis
                    && matches!(vals, PointAttrValues::Float3(v)
                        if v.len() == data.count && v.iter().all(|a| a.iter().all(|f| f.is_finite())))
            })
        };

        if let Some(proto_name) = proto {
            if has_axis(".baku_inst_x") && has_axis(".baku_inst_y") && has_axis(".baku_inst_z") {
                let resolved = obj_names.contains(&proto_name)
                    || proto_mesh.as_deref().is_some_and(|m| mesh_names.contains(m));
                if resolved {
                    stats.instance_clouds += 1;
                    stats.instance_count = stats.instance_count.saturating_add(data.count);
                    stats.instance_protos.push(proto_name);
                } else {
                    stats.missing_protos.push(proto_name);
                }
            }
        } else if data.radii.iter().any(|&r| r > 0.0) {
            stats.native_clouds += 1;
            stats.native_point_count = stats.native_point_count.saturating_add(data.count);
        }
    }

    Ok(stats)
}

/// Verify via `ba-blend` that a saved look-dev `.blend` contains every required
/// object, has NO `.001`/`.002` duplicate copies (which happen when an agent
/// blindly re-runs a full build script inside a warm session instead of
/// applying delta updates), and includes a camera, lights, and materials.
pub fn check_blend_lookdev_scene(
    name: &str,
    path: &Path,
    required_objects: &[&str],
    min_lights: usize,
    min_materials: usize,
) -> OracleCheck {
    use ba_data_abi::blend::scene::ObjectType;

    let bytes = match fs::read(path) {
        Ok(b) => b,
        Err(e) => return OracleCheck::fail(name, format!("read {}: {e}", path.display())),
    };
    let blend = match ba_data_abi::blend::Blend::parse(&bytes) {
        Ok(b) => b,
        Err(e) => return OracleCheck::fail(name, format!("parse {}: {e}", path.display())),
    };

    let mut names = Vec::new();
    let mut lights = 0usize;
    let mut cameras = 0usize;
    for obj in blend.objects() {
        names.push(obj.name.clone());
        match obj.ty {
            ObjectType::Light => lights += 1,
            ObjectType::Camera => cameras += 1,
            _ => {}
        }
    }
    let materials = blend.ids("MA").count();

    let missing: Vec<&str> = required_objects
        .iter()
        .copied()
        .filter(|req| !names.iter().any(|n| n == req))
        .collect();
    if !missing.is_empty() {
        return OracleCheck::fail(name, format!("missing required objects: {missing:?}"));
    }

    let mut dupes = Vec::new();
    for &req in required_objects {
        let prefix = format!("{req}.");
        for n in &names {
            if let Some(suffix) = n.strip_prefix(&prefix)
                && !suffix.is_empty()
                && suffix.bytes().all(|b| b.is_ascii_digit())
            {
                dupes.push(n.clone());
            }
        }
    }
    if !dupes.is_empty() {
        return OracleCheck::fail(
            name,
            format!("duplicate objects detected (full rebuild into warm session instead of delta edit): {dupes:?}"),
        );
    }
    if cameras == 0 {
        return OracleCheck::fail(name, "scene has 0 Camera objects");
    }
    if lights < min_lights {
        return OracleCheck::fail(
            name,
            format!("expected >= {min_lights} Light object(s), found {lights}"),
        );
    }
    if materials < min_materials {
        return OracleCheck::fail(
            name,
            format!("expected >= {min_materials} Material datablock(s), found {materials}"),
        );
    }
    OracleCheck::pass(
        name,
        format!(
            "clean scene ({} bytes, {} objects, {cameras} cam, {lights} light(s), {materials} mat(s), 0 duplicates)",
            bytes.len(),
            names.len()
        ),
    )
}

/// One parsed `ba` invocation observed in an eval transcript.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BaInvocation {
    pub is_run: bool,
    pub is_render_frame: bool,
    pub is_shutdown: bool,
    pub session: Option<String>,
    pub is_workbench: bool,
    pub render_target: Option<String>,
}

/// Warm-session execution telemetry reconstructed from structured `ba` command
/// lines and `baku.run/1` stdout envelopes in a trial transcript.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct WarmSessionTelemetry {
    pub invocations: Vec<BaInvocation>,
    pub envelope_sessions: Vec<String>,
    pub worker_pids: Vec<u32>,
}

fn strip_cmd_prefix(line: &str) -> Option<&str> {
    let t = line.trim();
    if let Some(rest) = t.strip_prefix("$ ") {
        return Some(rest);
    }
    if let Some(rest) = t.strip_prefix("cmd:") {
        return Some(rest.trim_start());
    }
    if let Some(rest) = t.strip_prefix("> ") {
        return Some(rest);
    }
    None
}

fn parse_ba_segment(seg: &str) -> Option<BaInvocation> {
    let raw_tokens: Vec<&str> = seg
        .split_whitespace()
        .map(|t| t.trim_matches(|c: char| matches!(c, '\'' | '"' | '(' | ')' | '`')))
        .filter(|t| !t.is_empty())
        .collect();
    let mut idx = 0usize;
    while idx < raw_tokens.len() {
        let tok = raw_tokens[idx];
        // Skip optional `[role]` marker, env assignments, and `env`/`command`.
        if (tok.starts_with('[') && tok.ends_with(']'))
            || (tok.contains('=') && !tok.starts_with('-'))
            || matches!(tok, "env" | "command" | "time")
        {
            idx += 1;
            continue;
        }
        let base = tok.rsplit(['/', '\\']).next().unwrap_or(tok);
        if base == "ba" || base.eq_ignore_ascii_case("ba.exe") {
            idx += 1;
            break;
        }
        return None;
    }
    if idx >= raw_tokens.len() {
        return None;
    }

    let mut inv = BaInvocation {
        is_run: false,
        is_render_frame: false,
        is_shutdown: false,
        session: None,
        is_workbench: false,
        render_target: None,
    };
    let mut subcmd: Option<&str> = None;
    while idx < raw_tokens.len() {
        let tok = raw_tokens[idx];
        if tok == "--" || tok.starts_with("<<") {
            break;
        }
        if let Some(val) = tok.strip_prefix("--session=") {
            if !val.is_empty() {
                inv.session = Some(val.to_owned());
            }
        } else if tok == "--session" {
            if let Some(&val) = raw_tokens.get(idx + 1)
                && !val.starts_with('-')
            {
                inv.session = Some(val.to_owned());
                idx += 1;
            }
        } else if let Some(val) = tok.strip_prefix("--preset=") {
            if val.eq_ignore_ascii_case("workbench") {
                inv.is_workbench = true;
            }
        } else if tok == "--preset" {
            if let Some(&val) = raw_tokens.get(idx + 1) {
                if val.eq_ignore_ascii_case("workbench") {
                    inv.is_workbench = true;
                }
                idx += 1;
            }
        } else if let Some(val) = tok.strip_prefix("--engine=") {
            if val.eq_ignore_ascii_case("workbench") {
                inv.is_workbench = true;
            }
        } else if tok == "--engine" {
            if let Some(&val) = raw_tokens.get(idx + 1) {
                if val.eq_ignore_ascii_case("workbench") {
                    inv.is_workbench = true;
                }
                idx += 1;
            }
        } else if let Some(val) = tok
            .strip_prefix("--render=")
            .or_else(|| tok.strip_prefix("--path="))
        {
            if !val.is_empty() {
                inv.render_target = Some(val.to_owned());
            }
        } else if matches!(tok, "--render" | "--path") {
            if let Some(&val) = raw_tokens.get(idx + 1)
                && !val.starts_with('-')
            {
                inv.render_target = Some(val.to_owned());
                idx += 1;
            }
        } else if !tok.starts_with('-') && subcmd.is_none() {
            subcmd = Some(tok);
        }
        idx += 1;
    }

    match subcmd {
        Some("run" | "program.run") => inv.is_run = true,
        Some("render.frame") => inv.is_render_frame = true,
        Some("session.shutdown" | "session.stop") => inv.is_shutdown = true,
        _ => return None,
    }
    Some(inv)
}

/// Parse warm-session telemetry from a trial transcript.
pub fn inspect_warm_session_telemetry(transcript: &str) -> WarmSessionTelemetry {
    let mut tel = WarmSessionTelemetry {
        worker_pids: extract_worker_pids(transcript),
        ..Default::default()
    };
    for line in transcript.lines() {
        if let Some(cmd) = strip_cmd_prefix(line) {
            for seg in cmd.split([';', '|', '&']) {
                if let Some(inv) = parse_ba_segment(seg) {
                    tel.invocations.push(inv);
                }
            }
            continue;
        }
        let trimmed = line.trim();
        if trimmed.starts_with('{')
            && let Ok(v) = parse_json(trimmed)
            && v.get("schema").and_then(JVal::as_str) == Some("baku.run/1")
            && v.get("ok").and_then(JVal::as_bool) == Some(true)
            && let Some(sess) = v.get("session").and_then(JVal::as_str)
            && !sess.is_empty()
        {
            tel.envelope_sessions.push(sess.to_owned());
        }
    }
    tel
}

/// Compute lowercase 64-char hex SHA-256 (FIPS 180-4) without adding crate deps.
pub fn sha256_hex(data: &[u8]) -> String {
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
        0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
        0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
        0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
        0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
        0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
        0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
    ];
    let mut h: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
        0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
    ];
    let compress = |h: &mut [u32; 8], block: &[u8; 64]| {
        let mut w = [0u32; 64];
        for (i, chunk) in block.as_chunks::<4>().0.iter().enumerate() {
            w[i] = u32::from_be_bytes(*chunk);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16].wrapping_add(s0).wrapping_add(w[i - 7]).wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = *h;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let t1 = hh.wrapping_add(s1).wrapping_add(ch).wrapping_add(K[i]).wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);
            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = b;
            b = a;
            a = t1.wrapping_add(t2);
        }
        for (slot, val) in h.iter_mut().zip([a, b, c, d, e, f, g, hh]) {
            *slot = slot.wrapping_add(val);
        }
    };

    let (blocks, rem) = data.as_chunks::<64>();
    for block in blocks {
        compress(&mut h, block);
    }
    let mut tail = [0u8; 128];
    tail[..rem.len()].copy_from_slice(rem);
    tail[rem.len()] = 0x80;
    let bit_len = (data.len() as u64).wrapping_mul(8).to_be_bytes();
    if rem.len() < 56 {
        tail[56..64].copy_from_slice(&bit_len);
        compress(&mut h, tail[..64].try_into().expect("64 bytes"));
    } else {
        tail[120..128].copy_from_slice(&bit_len);
        compress(&mut h, tail[..64].try_into().expect("64 bytes"));
        compress(&mut h, tail[64..128].try_into().expect("64 bytes"));
    }
    let mut out = String::with_capacity(64);
    for word in h {
        use std::fmt::Write as _;
        let _ = write!(out, "{word:08x}");
    }
    out
}

/// Build a deterministic POSIX ustar `.tar` archive of regular files.
pub fn build_ustar_tar(entries: &[(&str, u32, &[u8])]) -> Result<Vec<u8>, String> {
    fn write_octal(field: &mut [u8], value: u64) -> Result<(), String> {
        let width = field.len() - 1;
        let text = format!("{value:0width$o}");
        if text.len() > width {
            return Err(format!("tar octal field overflow for {value}"));
        }
        field[..width].copy_from_slice(text.as_bytes());
        field[width] = 0;
        Ok(())
    }

    let mut out = Vec::new();
    for &(name, mode, data) in entries {
        let name_bytes = name.as_bytes();
        if name_bytes.is_empty() || name_bytes.len() >= 100 {
            return Err(format!("invalid tar entry name length: {name:?}"));
        }
        let mut header = [0u8; 512];
        header[..name_bytes.len()].copy_from_slice(name_bytes);
        write_octal(&mut header[100..108], u64::from(mode))?;
        write_octal(&mut header[108..116], 0)?;
        write_octal(&mut header[116..124], 0)?;
        write_octal(&mut header[124..136], data.len() as u64)?;
        write_octal(&mut header[136..148], 0)?;
        header[148..156].fill(b' ');
        header[156] = b'0';
        header[257..263].copy_from_slice(b"ustar\0");
        header[263..265].copy_from_slice(b"00");
        let checksum: u32 = header.iter().map(|&b| u32::from(b)).sum();
        let encoded = format!("{checksum:06o}\0 ");
        header[148..156].copy_from_slice(encoded.as_bytes());
        out.extend_from_slice(&header);
        out.extend_from_slice(data);
        let pad = (512 - (data.len() % 512)) % 512;
        out.resize(out.len() + pad, 0);
    }
    out.extend_from_slice(&[0u8; 1024]);
    Ok(out)
}

/// Minimal loopback-only HTTP/1.1 fixture server for serving a single extension
/// archive during a trial and counting real HTTP `GET` requests.
pub struct LoopbackHttpServer {
    url: String,
    #[cfg_attr(not(test), allow(dead_code))]
    gets: std::sync::Arc<std::sync::atomic::AtomicUsize>,
    stop: std::sync::Arc<std::sync::atomic::AtomicBool>,
    thread: Option<std::thread::JoinHandle<()>>,
}

impl LoopbackHttpServer {
    pub fn start(
        route_path: &str,
        body: Vec<u8>,
        gets_file: Option<PathBuf>,
    ) -> Result<Self, String> {
        use std::io::{Read as _, Write as _};
        use std::net::TcpListener;
        use std::sync::Arc;
        use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
        use std::time::Duration;

        let listener = TcpListener::bind("127.0.0.1:0")
            .map_err(|e| format!("bind loopback HTTP server: {e}"))?;
        let addr = listener
            .local_addr()
            .map_err(|e| format!("loopback HTTP local_addr: {e}"))?;
        listener
            .set_nonblocking(true)
            .map_err(|e| format!("loopback HTTP set_nonblocking: {e}"))?;

        if let Some(ref p) = gets_file {
            let _ = fs::write(p, "0\n");
        }
        let route = route_path.to_owned();
        let url = format!("http://{addr}{route}");
        let body = Arc::new(body);
        let gets = Arc::new(AtomicUsize::new(0));
        let stop = Arc::new(AtomicBool::new(false));
        let gets_t = Arc::clone(&gets);
        let stop_t = Arc::clone(&stop);

        let thread = std::thread::spawn(move || {
            while !stop_t.load(Ordering::SeqCst) {
                match listener.accept() {
                    Ok((mut stream, _)) => {
                        let _ = stream.set_nonblocking(false);
                        let _ = stream.set_read_timeout(Some(Duration::from_secs(5)));
                        let mut req = Vec::new();
                        let mut buf = [0u8; 1024];
                        loop {
                            match stream.read(&mut buf) {
                                Ok(0) | Err(_) => break,
                                Ok(n) => {
                                    req.extend_from_slice(&buf[..n]);
                                    if req.windows(4).any(|w| w == b"\r\n\r\n")
                                        || req.len() > 64 * 1024
                                    {
                                        break;
                                    }
                                }
                            }
                        }
                        let head = String::from_utf8_lossy(&req);
                        let mut first = head.lines().next().unwrap_or("").split_whitespace();
                        let method = first.next().unwrap_or("");
                        let path = first
                            .next()
                            .unwrap_or("/")
                            .split('?')
                            .next()
                            .unwrap_or("/");
                        if path == route && (method == "GET" || method == "HEAD") {
                            if method == "GET" {
                                let count = gets_t.fetch_add(1, Ordering::SeqCst) + 1;
                                if let Some(ref p) = gets_file {
                                    let _ = fs::write(p, format!("{count}\n"));
                                }
                            }
                            let header = format!(
                                "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nContent-Type: application/octet-stream\r\nConnection: close\r\n\r\n",
                                body.len()
                            );
                            let _ = stream.write_all(header.as_bytes());
                            if method == "GET" {
                                let _ = stream.write_all(&body);
                            }
                        } else {
                            let _ = stream.write_all(
                                b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
                            );
                        }
                        let _ = stream.flush();
                    }
                    Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                        std::thread::sleep(Duration::from_millis(5));
                    }
                    Err(_) => break,
                }
            }
        });

        Ok(Self {
            url,
            gets,
            stop,
            thread: Some(thread),
        })
    }

    pub fn url(&self) -> &str {
        &self.url
    }

    #[cfg(test)]
    pub fn gets(&self) -> usize {
        self.gets.load(std::sync::atomic::Ordering::SeqCst)
    }
}

impl Drop for LoopbackHttpServer {
    fn drop(&mut self) {
        self.stop.store(true, std::sync::atomic::Ordering::SeqCst);
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }
}

#[derive(serde::Deserialize)]
struct FarmExtConfigFile {
    #[serde(default, rename = "source")]
    sources: Vec<FarmExtSourceEntry>,
}

#[derive(serde::Deserialize)]
struct FarmExtSourceEntry {
    id: String,
    source: String,
}

/// Parse `farm-extensions.toml` written by `ba farm ext add` and verify that
/// `expected_id` is registered with the exact `expected_url` and `sha256` pin.
pub fn check_farm_ext_registered(
    name: &str,
    config_path: &Path,
    expected_id: &str,
    expected_url: &str,
    expected_sha256: &str,
) -> OracleCheck {
    let raw = match fs::read_to_string(config_path) {
        Ok(s) => s,
        Err(e) => {
            return OracleCheck::fail(
                name,
                format!("missing {}: {e}", config_path.display()),
            );
        }
    };
    let cfg: FarmExtConfigFile = match toml::from_str(&raw) {
        Ok(c) => c,
        Err(e) => {
            return OracleCheck::fail(
                name,
                format!("invalid TOML in {}: {e}", config_path.display()),
            );
        }
    };
    let expected_sha = expected_sha256.to_ascii_lowercase();
    for entry in &cfg.sources {
        if entry.id != expected_id {
            continue;
        }
        let (base, frag) = entry
            .source
            .split_once('#')
            .map_or((entry.source.as_str(), ""), |(b, f)| (b, f));
        if base != expected_url {
            return OracleCheck::fail(
                name,
                format!(
                    "registered source for {expected_id} is {base:?}, expected {expected_url:?}"
                ),
            );
        }
        let has_sha = frag.split('&').any(|part| {
            part.strip_prefix("sha256=")
                .is_some_and(|v| v.eq_ignore_ascii_case(&expected_sha))
        });
        if !has_sha {
            return OracleCheck::fail(
                name,
                format!(
                    "registered source for {expected_id} is missing matching sha256={expected_sha} integrity pin (got {:?})",
                    entry.source
                ),
            );
        }
        return OracleCheck::pass(
            name,
            format!("registered {expected_id} -> {base}#sha256={expected_sha}"),
        );
    }
    OracleCheck::fail(
        name,
        format!(
            "{} has no [[source]] entry for {expected_id:?} (found {} entries)",
            config_path.display(),
            cfg.sources.len()
        ),
    )
}
