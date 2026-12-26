//! Strict native-Rust hard oracles for `ba-bench eval`.
//!
//! Zero JSON, zero Python, zero JS, zero `ffmpeg`/`ffprobe`. Uses `image`,
//! `exr`, `ba_commands::NativeEngine`, and direct binary header parsing.

use super::scorecard::{DaemonLeakSummary, OracleCheck};
use ba_commands::NativeEngine;
use ba_core::dom::Kind;
use exr::prelude::read_first_flat_layer_from_file;
use std::collections::BTreeMap;
use std::fs;
use std::path::Path;
use std::process::Command;

#[derive(Debug, Clone, PartialEq)]
pub struct PngStats {
    pub width: u32,
    pub height: u32,
    pub mean_luma: f64,
    pub luma_stddev: f64,
    /// Mean per-pixel chromatic spread (`max(r,g,b) - min(r,g,b)`) plus
    /// channel-difference stddev so flat greyscale renders fail color checks.
    pub color_stddev: f64,
    pub non_black_frac: f64,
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
    Ok(PngStats {
        width,
        height,
        mean_luma,
        luma_stddev: luma_var.sqrt(),
        color_stddev,
        non_black_frac: non_black as f64 / nf,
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

/// Pure-Rust ISO BMFF / MP4 box validator (no `ffprobe` / `ffmpeg`).
/// Verifies `ftyp` is the first box with a valid major brand and that both
/// `moov` and `mdat` top-level boxes are present and non-empty.
pub fn check_mp4_ftyp(name: &str, path: &Path) -> OracleCheck {
    let bytes = match fs::read(path) {
        Ok(b) => b,
        Err(e) => return OracleCheck::fail(name, format!("read {}: {e}", path.display())),
    };
    if bytes.len() < 16 {
        return OracleCheck::fail(name, format!("MP4 too small: {} bytes", bytes.len()));
    }
    let mut off = 0usize;
    let mut first = true;
    let mut brand = String::new();
    let mut has_moov = false;
    let mut has_mdat = false;
    let mut mdat_payload = 0usize;

    while off < bytes.len() {
        if off + 8 > bytes.len() {
            return OracleCheck::fail(name, format!("truncated MP4 box header at offset {off}"));
        }
        let size32 =
            u32::from_be_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]]);
        let kind = &bytes[off + 4..off + 8];
        let (box_size, header_len) = match size32 {
            0 => (bytes.len() - off, 8usize),
            1 => {
                if off + 16 > bytes.len() {
                    return OracleCheck::fail(name, format!("truncated MP4 largesize at {off}"));
                }
                let s64 = u64::from_be_bytes([
                    bytes[off + 8],
                    bytes[off + 9],
                    bytes[off + 10],
                    bytes[off + 11],
                    bytes[off + 12],
                    bytes[off + 13],
                    bytes[off + 14],
                    bytes[off + 15],
                ]);
                let Ok(sz) = usize::try_from(s64) else {
                    return OracleCheck::fail(name, "MP4 largesize overflow");
                };
                (sz, 16usize)
            }
            n => (n as usize, 8usize),
        };
        if box_size < header_len || off.checked_add(box_size).is_none_or(|end| end > bytes.len()) {
            return OracleCheck::fail(
                name,
                format!("invalid MP4 box size {box_size} at offset {off} (file {})", bytes.len()),
            );
        }
        if first {
            if kind != b"ftyp" {
                return OracleCheck::fail(
                    name,
                    format!("first MP4 box is {:?}, expected b\"ftyp\"", kind),
                );
            }
            if box_size < header_len + 8 {
                return OracleCheck::fail(name, format!("ftyp box too short: {box_size} bytes"));
            }
            let b_slice = &bytes[off + header_len..off + header_len + 4];
            if !b_slice.iter().all(|c| c.is_ascii_graphic() || *c == b' ') {
                return OracleCheck::fail(name, format!("non-ASCII ftyp major brand: {b_slice:?}"));
            }
            brand = String::from_utf8_lossy(b_slice).into_owned();
            first = false;
        } else if kind == b"moov" && box_size > header_len {
            has_moov = true;
        } else if kind == b"mdat" && box_size > header_len {
            has_mdat = true;
            mdat_payload += box_size - header_len;
        }
        off += box_size;
    }
    if !has_moov || !has_mdat {
        return OracleCheck::fail(
            name,
            format!("ftyp={brand:?} ok, but missing moov={has_moov} or mdat={has_mdat}"),
        );
    }
    OracleCheck::pass(
        name,
        format!(
            "ftyp={brand:?}, moov+mdat valid, mdat={mdat_payload} bytes, total={} bytes",
            bytes.len()
        ),
    )
}

/// Extract positive `worker_pid` integers from `ba run` logs or TOML/plain text
/// without pulling in a JSON parser.
pub fn extract_worker_pids(text: &str) -> Vec<u32> {
    let mut out = Vec::new();
    let needle = "worker_pid";
    let mut rest = text;
    while let Some(idx) = rest.find(needle) {
        let after = &rest[idx + needle.len()..];
        let trimmed = after.trim_start_matches(|c: char| {
            c == '"' || c == '\'' || c == ':' || c == '=' || c.is_ascii_whitespace()
        });
        let digits_len = trimmed
            .bytes()
            .take_while(|b| b.is_ascii_digit())
            .count();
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

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct TranscriptMetrics {
    pub compile_errors: u32,
    pub retries: u32,
    pub ba_runs: u32,
}

/// Parse compile error, retry, and `ba run` counts from an agent or smoke transcript.
pub fn parse_transcript_metrics(text: &str) -> TranscriptMetrics {
    let mut compile_errors = 0u32;
    let mut ba_run_cmds = 0u32;
    let mut ba_run_envelopes = 0u32;
    let mut ok_false_lines = 0u32;
    let mut nonzero_exit_lines = 0u32;
    let mut explicit_retries = 0u32;

    for line in text.lines() {
        if line.contains("BLOOD_COMPILE_ERROR")
            || line.contains("compile failed")
            || line.contains("blood compile error")
        {
            compile_errors += 1;
        }
        if line.contains("ba run ") {
            ba_run_cmds += 1;
        }
        if line.contains("baku.run/1") {
            ba_run_envelopes += 1;
        }
        if line.contains("\"ok\":false") {
            ok_false_lines += 1;
        }
        if line.contains("exit_code=") && !line.contains("exit_code=0") {
            nonzero_exit_lines += 1;
        }
        let lower = line.to_ascii_lowercase();
        if lower.contains("retrying") || lower.contains("retry #") || lower.contains("attempt 2") {
            explicit_retries += 1;
        }
    }
    let ba_runs = ba_run_cmds.max(ba_run_envelopes);
    let failed_runs = ok_false_lines.max(nonzero_exit_lines);
    let retries = explicit_retries.max(failed_runs.min(ba_runs.saturating_sub(1)));
    TranscriptMetrics {
        compile_errors,
        retries,
        ba_runs,
    }
}

/// Inspect `runtime_dir` and the OS process table for lingering `ba-daemon`
/// processes or socket files tied to this isolated eval runtime directory.
pub fn check_daemon_leaks(runtime_dir: &Path) -> DaemonLeakSummary {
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

    let mut leaked_pids = find_runtime_daemon_pids(runtime_dir);
    leaked_pids.sort_unstable();
    leaked_pids.dedup();

    DaemonLeakSummary {
        clean: leaked_pids.is_empty() && leaked_sockets.is_empty(),
        leaked_pids,
        leaked_sockets,
    }
}

#[cfg(target_os = "linux")]
fn find_runtime_daemon_pids(runtime_dir: &Path) -> Vec<u32> {
    let needle = runtime_dir.to_string_lossy();
    let canon = fs::canonicalize(runtime_dir)
        .ok()
        .map(|p| p.to_string_lossy().into_owned());
    let mut pids = Vec::new();
    let Ok(entries) = fs::read_dir("/proc") else {
        return pids;
    };
    for entry in entries.flatten() {
        let name = entry.file_name();
        let Some(name_s) = name.to_str() else {
            continue;
        };
        let Ok(pid) = name_s.parse::<u32>() else {
            continue;
        };
        let cmdline_path = entry.path().join("cmdline");
        let Ok(raw) = fs::read(&cmdline_path) else {
            continue;
        };
        if raw.is_empty() {
            continue;
        }
        let text = String::from_utf8_lossy(&raw);
        if !text.contains("ba-daemon") {
            continue;
        }
        let matches_rt = text.contains(needle.as_ref())
            || canon.as_deref().is_some_and(|c| text.contains(c));
        if matches_rt {
            pids.push(pid);
        }
    }
    pids
}

#[cfg(not(target_os = "linux"))]
fn find_runtime_daemon_pids(runtime_dir: &Path) -> Vec<u32> {
    let _ = runtime_dir;
    Vec::new()
}

/// Best-effort cleanup of any daemons left behind in `runtime_dir` after the
/// leak check has already been recorded.
pub fn cleanup_runtime_daemons(runtime_dir: &Path, ba_bin: &Path) {
    let _ = Command::new(ba_bin)
        .args(["daemon", "stop", "--all"])
        .env("BAKU_RUNTIME_DIR", runtime_dir)
        .output();
    #[cfg(unix)]
    {
        for pid in find_runtime_daemon_pids(runtime_dir) {
            unsafe {
                libc::kill(pid as libc::pid_t, libc::SIGTERM);
            }
        }
    }
}
