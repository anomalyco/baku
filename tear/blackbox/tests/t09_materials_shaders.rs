//! T09: PBR materials, MatGraph procedural nodes, material slots, image and
//! texture datablocks, EXR bounds, Cycles shader-limit diagnostics, Cycles
//! baking, bake.clear and GPU bake.maps (`P-BB-09-1` .. `P-BB-09-21`).
#![cfg(unix)]

use ba_tear_bb::locks::process_alive;
use ba_tear_bb::oracles::{read_exr, read_image};
use ba_tear_bb::{
    CmdOut, Sandbox, SandboxOpts, bb_property, require_cycles, require_gpu, wait_until,
    wait_until_some,
};
use flate2::Compression;
use flate2::write::ZlibEncoder;
use image::RgbaImage;
use serde_json::{Value, json};
use std::fs;
use std::io::Write;
use std::path::Path;
use std::time::Duration;
use tear_pbt::prelude::*;

// ---------------------------------------------------------------------------
// Shared helpers
// ---------------------------------------------------------------------------

fn run_blood(
    sb: &Sandbox,
    session: &str,
    script: &str,
    extra: &[&str],
    args: &[(&str, &str)],
) -> CmdOut {
    sb.run_blood_args(session, script, extra, args)
        .unwrap_or_else(|e| panic!("spawn ba run: {e:#}"))
}

fn blood_stdout(out: &CmdOut, prop: &str) -> String {
    let value = out
        .result()
        .unwrap_or_else(|e| panic!("{prop}: invalid ba run JSON: {e:#}\n{}", out.summary()));
    value
        .get("stdout")
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_owned()
}

fn blood_ok(
    sb: &Sandbox,
    prop: &str,
    session: &str,
    script: &str,
    extra: &[&str],
    args: &[(&str, &str)],
) -> Value {
    let out = run_blood(sb, session, script, extra, args);
    out.assert_ok(prop);
    out.result()
        .unwrap_or_else(|e| panic!("{prop}: invalid ba run JSON: {e:#}\n{}", out.summary()))
}

fn daemon_json(
    sb: &Sandbox,
    prop: &str,
    session: &str,
    command: &str,
    params: &Value,
) -> Value {
    let out = sb
        .ba_json(session, command, params)
        .unwrap_or_else(|e| panic!("{prop}: spawn {command}: {e:#}"));
    out.assert_ok(prop);
    out.result()
        .unwrap_or_else(|e| panic!("{prop}: {command} JSON: {e:#}\n{}", out.summary()))
}

fn daemon_err(
    sb: &Sandbox,
    prop: &str,
    session: &str,
    command: &str,
    params: &Value,
) -> CmdOut {
    let out = sb
        .ba_json(session, command, params)
        .unwrap_or_else(|e| panic!("{prop}: spawn {command}: {e:#}"));
    out.assert_err(prop);
    out.assert_no_legacy_error_codes(prop);
    out
}

fn cli_json(sb: &Sandbox, prop: &str, args: &[&str]) -> Value {
    let out = sb
        .ba(args)
        .unwrap_or_else(|e| panic!("{prop}: spawn ba: {e:#}"));
    out.assert_ok(prop);
    out.result()
        .unwrap_or_else(|e| panic!("{prop}: invalid JSON: {e:#}\n{}", out.summary()))
}

fn write_rgba_png(path: &Path, w: u32, h: u32, pixels: &[[u8; 4]]) {
    let raw: Vec<u8> = pixels.iter().flatten().copied().collect();
    let img = RgbaImage::from_raw(w, h, raw).expect("pixel buffer");
    img.save(path).expect("save png");
}

fn png_chunk(kind: &[u8; 4], data: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(12 + data.len());
    out.extend_from_slice(&(data.len() as u32).to_be_bytes());
    out.extend_from_slice(kind);
    out.extend_from_slice(data);
    let mut hasher = crc32fast::Hasher::new();
    hasher.update(kind);
    hasher.update(data);
    out.extend_from_slice(&hasher.finalize().to_be_bytes());
    out
}

/// Minimal RGBA16 PNG writer used as the mock Cycles worker's valid output.
fn write_png16(path: &Path, w: u32, h: u32, pixels: &[[u16; 4]]) {
    let mut ihdr = Vec::with_capacity(13);
    ihdr.extend_from_slice(&w.to_be_bytes());
    ihdr.extend_from_slice(&h.to_be_bytes());
    ihdr.extend_from_slice(&[16, 6, 0, 0, 0]);
    let mut raw = Vec::with_capacity((w * h * 8 + h) as usize);
    for y in 0..h {
        raw.push(0);
        for x in 0..w {
            let p = pixels[(y * w + x) as usize];
            for c in p {
                raw.extend_from_slice(&c.to_be_bytes());
            }
        }
    }
    let mut encoder = ZlibEncoder::new(Vec::new(), Compression::default());
    encoder.write_all(&raw).expect("zlib write");
    let idat = encoder.finish().expect("zlib finish");
    let mut bytes = b"\x89PNG\r\n\x1a\n".to_vec();
    bytes.extend_from_slice(&png_chunk(b"IHDR", &ihdr));
    bytes.extend_from_slice(&png_chunk(b"IDAT", &idat));
    bytes.extend_from_slice(&png_chunk(b"IEND", &[]));
    fs::write(path, bytes).expect("write png16");
}

fn png_bit_depth(path: &Path) -> u8 {
    let bytes = fs::read(path).expect("read png");
    assert!(
        bytes.starts_with(b"\x89PNG\r\n\x1a\n"),
        "P-BB-09-6: {} is not a PNG",
        path.display()
    );
    assert_eq!(&bytes[12..16], &b"IHDR"[..]);
    bytes[24]
}

fn linear(v: u8) -> f64 {
    let s = f64::from(v) / 255.0;
    if s <= 0.04045 {
        s / 12.92
    } else {
        ((s + 0.055) / 1.055).powf(2.4)
    }
}

fn srgb(v: f64) -> u8 {
    ((1.055 * v.clamp(0.0, 1.0).powf(1.0 / 2.4) - 0.055) * 255.0).round() as u8
}

fn luma_f64(p: [u8; 4]) -> f64 {
    0.2126 * f64::from(p[0]) + 0.7152 * f64::from(p[1]) + 0.0722 * f64::from(p[2])
}

fn close(actual: f64, expected: f64, eps: f64, what: &str) {
    assert!(
        (actual - expected).abs() <= eps,
        "{what}: expected {expected} +- {eps}, got {actual}"
    );
}

fn exr_mean(info: &ba_tear_bb::oracles::ExrInfo, channel: &str) -> f64 {
    let key = info
        .channels
        .keys()
        .find(|k| k.as_str() == channel || k.ends_with(&format!(".{channel}")))
        .unwrap_or_else(|| panic!("EXR has no channel {channel}: {:?}", info.channels.keys()));
    let stats = &info.channels[key];
    assert_eq!(stats.nan_count, 0, "channel {channel} has NaN");
    assert_eq!(stats.inf_count, 0, "channel {channel} has Inf");
    stats.mean
}

fn exr_stats<'a>(
    info: &'a ba_tear_bb::oracles::ExrInfo,
    channel: &str,
) -> &'a ba_tear_bb::oracles::ExrChannelStats {
    let key = info
        .channels
        .keys()
        .find(|k| k.as_str() == channel || k.ends_with(&format!(".{channel}")))
        .unwrap_or_else(|| panic!("EXR has no channel {channel}: {:?}", info.channels.keys()));
    &info.channels[key]
}

fn write_exr32(path: &Path, w: usize, h: usize, pixel: impl Fn(usize, usize) -> (f32, f32, f32, f32) + Sync) {
    exr::prelude::write_rgba_file(path, w, h, pixel)
        .unwrap_or_else(|e| panic!("write EXR {}: {e:?}", path.display()));
}

fn patch_exr_window(bytes: &mut [u8], attribute: &str, bounds: [i32; 4]) -> bool {
    let needle = format!("{attribute}\0box2i\0");
    let needle = needle.as_bytes();
    let Some(pos) = bytes.windows(needle.len()).position(|w| w == needle) else {
        return false;
    };
    let start = pos + needle.len() + 4;
    if start + 16 > bytes.len() {
        return false;
    }
    for (i, value) in bounds.iter().enumerate() {
        bytes[start + i * 4..start + i * 4 + 4].copy_from_slice(&value.to_le_bytes());
    }
    true
}

fn patch_exr_compression(bytes: &mut [u8], value: u8) -> bool {
    let needle = b"compression\0compression\0";
    let Some(pos) = bytes.windows(needle.len()).position(|w| w == needle) else {
        return false;
    };
    let start = pos + needle.len() + 4;
    if start >= bytes.len() {
        return false;
    }
    bytes[start] = value;
    true
}

// --- stats/diff oracle helpers ---------------------------------------------

#[derive(Debug, Clone)]
struct Dist {
    values: Vec<u8>,
}

impl Dist {
    fn new(values: Vec<u8>) -> Self {
        Self { values }
    }

    fn rank(&self, p: u64) -> u8 {
        let n = self.values.len() as u64;
        let target = ((n * p).div_ceil(100)).max(1);
        let mut hist = [0u64; 256];
        for &v in &self.values {
            hist[v as usize] += 1;
        }
        let mut seen = 0u64;
        for (i, &count) in hist.iter().enumerate() {
            seen += count;
            if seen >= target {
                return i as u8;
            }
        }
        255
    }

    fn stats(&self) -> Value {
        let sum: u64 = self.values.iter().map(|&v| u64::from(v)).sum();
        let n = self.values.len() as u64;
        json!({
            "min": self.rank(0),
            "p10": self.rank(10),
            "p50": self.rank(50),
            "p90": self.rank(90),
            "p99": self.rank(99),
            "max": self.rank(100),
            "mean": sum as f64 / n as f64,
        })
    }
}

fn assert_dist(row: &Value, key: &str, expected: &Dist, prop: &str) {
    let got = &row[key];
    let want = expected.stats();
    for field in ["min", "p10", "p50", "p90", "p99", "max"] {
        assert_eq!(
            got[field].as_u64().unwrap(),
            want[field].as_u64().unwrap(),
            "{prop}: {key}.{field} mismatch in {row}"
        );
    }
    let exp_mean = want["mean"].as_f64().unwrap();
    close(
        got["mean"].as_f64().unwrap(),
        exp_mean,
        1e-9,
        &format!("{prop}: {key}.mean"),
    );
}

fn oracle_coverage(hits: &[(u32, u32)], n: u64) -> Value {
    let count = hits.len() as u64;
    if count == 0 {
        return json!({"pixels": 0u64, "pct": 0.0, "centroid": null, "bbox": null});
    }
    let sx: u64 = hits.iter().map(|&(x, _)| u64::from(x)).sum();
    let sy: u64 = hits.iter().map(|&(_, y)| u64::from(y)).sum();
    let x0 = hits.iter().map(|&(x, _)| x).min().unwrap();
    let y0 = hits.iter().map(|&(_, y)| y).min().unwrap();
    let x1 = hits.iter().map(|&(x, _)| x).max().unwrap();
    let y1 = hits.iter().map(|&(_, y)| y).max().unwrap();
    json!({
        "pixels": count,
        "pct": 100.0 * count as f64 / n as f64,
        "centroid": [sx as f64 / count as f64, sy as f64 / count as f64],
        "bbox": [x0, y0, x1, y1],
    })
}

fn assert_coverage(actual: &Value, expected: &Value, prop: &str, what: &str) {
    assert_eq!(
        actual["pixels"].as_u64().unwrap(),
        expected["pixels"].as_u64().unwrap(),
        "{prop}: {what}.pixels in {actual}"
    );
    close(
        actual["pct"].as_f64().unwrap(),
        expected["pct"].as_f64().unwrap(),
        1e-9,
        &format!("{prop}: {what}.pct"),
    );
    assert_eq!(
        actual["bbox"], expected["bbox"],
        "{prop}: {what}.bbox in {actual}"
    );
    match (expected["centroid"].as_array(), actual["centroid"].as_array()) {
        (None, None) => {}
        (Some(_), Some(got)) => {
            let want = expected["centroid"].as_array().unwrap();
            for i in 0..2 {
                close(
                    got[i].as_f64().unwrap(),
                    want[i].as_f64().unwrap(),
                    1e-9,
                    &format!("{prop}: {what}.centroid[{i}]"),
                );
            }
        }
        (want, got) => panic!("{prop}: {what}.centroid mismatch expected {want:?} got {got:?}"),
    }
}

#[derive(Clone)]
struct OraclePixels {
    w: u32,
    h: u32,
    px: Vec<[u8; 4]>,
}

impl OraclePixels {
    fn from_vec(w: u32, h: u32, px: Vec<[u8; 4]>) -> Self {
        assert_eq!(px.len() as u32, w * h);
        Self { w, h, px }
    }

    fn at(&self, x: u32, y: u32) -> [u8; 4] {
        self.px[(y * self.w + x) as usize]
    }

    fn crop(&self, [x0, y0, x1, y1]: [u32; 4]) -> Vec<[u8; 4]> {
        let mut out = Vec::new();
        for y in y0..=y1 {
            for x in x0..=x1 {
                out.push(self.at(x, y));
            }
        }
        out
    }
}

fn pattern_pixels(w: u32, h: u32, seed: u32) -> Vec<[u8; 4]> {
    let mut state = seed.wrapping_mul(0x9E37_79B1).wrapping_add(1);
    let mut out = Vec::with_capacity((w * h) as usize);
    for y in 0..h {
        for x in 0..w {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            let r = ((x * 13 + y * 7 + (state >> 24)) & 0xFF) as u8;
            let g = ((x * 5 + y * 17 + (state >> 16)) & 0xFF) as u8;
            let b = ((x * 3 + y * 11 + (state >> 8)) & 0xFF) as u8;
            let a = if (x + y).is_multiple_of(4) { 0 } else { 255 };
            out.push([r, g, b, a]);
        }
    }
    out
}

fn stats_oracle(img: &OraclePixels, bounds: [u32; 4], luma_above: f64, luma_below: f64) -> Value {
    let crop = img.crop(bounds);
    let n = crop.len() as u64;
    let luma: Vec<u8> = crop
        .iter()
        .map(|p| {
            ((2126 * u32::from(p[0]) + 7152 * u32::from(p[1]) + 722 * u32::from(p[2]) + 5000)
                / 10000) as u8
        })
        .collect();
    let r: Vec<u8> = crop.iter().map(|p| p[0]).collect();
    let g: Vec<u8> = crop.iter().map(|p| p[1]).collect();
    let b: Vec<u8> = crop.iter().map(|p| p[2]).collect();
    let above_u8 = luma_above as u8;
    let below_u8 = luma_below.ceil() as u8;
    let mut light = Vec::new();
    let mut dark = Vec::new();
    let mut masked = Vec::new();
    for y in bounds[1]..=bounds[3] {
        for x in bounds[0]..=bounds[2] {
            let p = img.at(x, y);
            let l = ((2126 * u32::from(p[0]) + 7152 * u32::from(p[1]) + 722 * u32::from(p[2]) + 5000)
                / 10000) as u8;
            if l > above_u8 {
                light.push((x, y));
            }
            if l < below_u8 {
                dark.push((x, y));
            }
            if p[0] > 80 && p[1] < 160 {
                masked.push((x, y));
            }
        }
    }
    json!({
        "width": img.w,
        "height": img.h,
        "box": bounds,
        "luma": Dist::new(luma).stats(),
        "r": Dist::new(r).stats(),
        "g": Dist::new(g).stats(),
        "b": Dist::new(b).stats(),
        "luma_above": oracle_coverage(&light, n),
        "luma_below": oracle_coverage(&dark, n),
        "mask": oracle_coverage(&masked, n),
    })
}

fn diff_oracle(a: &OraclePixels, b: &OraclePixels, threshold: u8) -> Value {
    assert_eq!((a.w, a.h), (b.w, b.h));
    let n = (a.w * a.h) as u64;
    let (mut sum, mut squared, mut max_abs) = (0u64, 0u64, 0u8);
    let mut hits = Vec::new();
    for y in 0..a.h {
        for x in 0..a.w {
            let pa = a.at(x, y);
            let pb = b.at(x, y);
            let d = [
                pa[0].abs_diff(pb[0]),
                pa[1].abs_diff(pb[1]),
                pa[2].abs_diff(pb[2]),
            ];
            let m = d[0].max(d[1]).max(d[2]);
            for v in d {
                sum += u64::from(v);
                squared += u64::from(v) * u64::from(v);
            }
            max_abs = max_abs.max(m);
            if m > threshold {
                hits.push((x, y));
            }
        }
    }
    let samples = 3.0 * n as f64;
    let mae = sum as f64 / samples;
    let rmse = (squared as f64 / samples).sqrt();
    let psnr = (rmse != 0.0).then(|| 20.0 * (255.0 / rmse).log10());
    json!({
        "width": a.w,
        "height": a.h,
        "mae": mae,
        "rmse": rmse,
        "psnr_db": psnr,
        "max_abs_diff": max_abs,
        "changed_pixels": hits.len() as u64,
        "changed_pct": 100.0 * hits.len() as f64 / n as f64,
        "changed_bbox": oracle_coverage(&hits, n)["bbox"].clone(),
        "identical": max_abs == 0,
    })
}

// ---------------------------------------------------------------------------
// P-BB-09-1: texture extract geometry, metrics and errors
// ---------------------------------------------------------------------------

/// P-BB-09-1: black-box p bb 09 1 texture extract property.
#[test]
fn p_bb_09_1_texture_extract_property() {
    let sb = Sandbox::new("t09-extract").unwrap();
    let mut case = 0u32;
    bb_property(
        "P-BB-09-1",
        8,
        gens::tuple((
            gens::u32_range(10..=32),
            gens::u32_range(10..=32),
            gens::u32_range(0..=100),
            gens::u32_range(0..=100),
            gens::u32_range(0..=100),
            gens::u32_range(0..=100),
            gens::u32_range(4..=24),
            gens::u32_range(0..=99),
        )),
        |_cx, (w, h, fx0, fy0, fx1, fy1, out_s, seed)| {
            case += 1;
            let x0 = fx0 % (w - 1);
            let y0 = fy0 % (h - 1);
            let x1 = x0 + 1 + (fx1 % (w - 1 - x0));
            let y1 = y0 + 1 + (fy1 % (h - 1 - y0));
            let b_const = 80u8.wrapping_add((seed % 60) as u8);
            let mut px = Vec::new();
            for y in 0..h {
                for x in 0..w {
                    let r = (50.0 + 150.0 * f64::from(x) / f64::from(w - 1)).round() as u8;
                    let g = (40.0 + 160.0 * f64::from(y) / f64::from(h - 1)).round() as u8;
                    px.push([r, g, b_const, 255]);
                }
            }
            let src = sb.path(format!("ext_src_{case}.png"));
            write_rgba_png(&src, w, h, &px);
            let dir = sb.path(format!("ext_out_{case}"));
            let box_s = format!("{x0},{y0},{x1},{y1}");
            let size_s = out_s.to_string();
            let receipt = cli_json(
                &sb,
                "P-BB-09-1",
                &[
                    "texture",
                    "extract",
                    src.to_str().unwrap(),
                    "--box",
                    &box_s,
                    "--out",
                    dir.to_str().unwrap(),
                    "--size",
                    &size_s,
                ],
            );
            assert_eq!(receipt["operation"], "extract", "P-BB-09-1");
            assert_eq!(receipt["size"], json!([out_s, out_s]), "P-BB-09-1");
            assert_eq!(receipt["source_size"], json!([w, h]), "P-BB-09-1");
            assert_eq!(receipt["exif_orientation"], 1, "P-BB-09-1");
            assert_eq!(receipt["maps"], json!(["albedo.png"]), "P-BB-09-1");
            let pxt = receipt["source_px_per_texel"].as_array().unwrap();
            close(
                pxt[0].as_f64().unwrap(),
                f64::from(x1 - x0) / f64::from(out_s - 1),
                1e-6,
                "P-BB-09-1 px/texel x",
            );
            close(
                pxt[1].as_f64().unwrap(),
                f64::from(y1 - y0) / f64::from(out_s - 1),
                1e-6,
                "P-BB-09-1 px/texel y",
            );
            let albedo = read_image(&dir.join("albedo.png")).unwrap();
            assert_eq!(albedo.width, out_s, "P-BB-09-1");
            assert_eq!(albedo.height, out_s, "P-BB-09-1");
            let expected = |ox: u32, oy: u32| -> [f64; 3] {
                let sx = f64::from(x0)
                    + f64::from(x1 - x0) * f64::from(ox) / f64::from(out_s - 1);
                let sy = f64::from(y0)
                    + f64::from(y1 - y0) * f64::from(oy) / f64::from(out_s - 1);
                [
                    50.0 + 150.0 * sx / f64::from(w - 1),
                    40.0 + 160.0 * sy / f64::from(h - 1),
                    f64::from(b_const),
                ]
            };
            for (ox, oy) in [(0, 0), (out_s / 2, out_s / 2), (out_s - 1, out_s - 1)] {
                let p = albedo.pixel(ox, oy);
                let want = expected(ox, oy);
                for c in 0..3 {
                    close(
                        f64::from(p[c]),
                        want[c],
                        16.0,
                        &format!("P-BB-09-1 pixel ({ox},{oy})[{c}]"),
                    );
                }
                assert_eq!(p[3], 255, "P-BB-09-1 alpha");
            }
            let mean = receipt["mean_srgb"].as_array().unwrap();
            for c in 0..3 {
                close(
                    mean[c].as_f64().unwrap(),
                    albedo.mean_rgb[c] / 255.0,
                    0.02,
                    &format!("P-BB-09-1 mean_srgb[{c}]"),
                );
            }
            assert!(
                receipt["wall_ms"].as_f64().is_some_and(|v| v.is_finite() && v >= 0.0),
                "P-BB-09-1: wall_ms missing"
            );
        },
    )
    .check();
}

/// P-BB-09-1: black-box p bb 09 1 texture extract edges.
#[test]
fn p_bb_09_1_texture_extract_edges() {
    let sb = Sandbox::new("t09-extract-edge").unwrap();
    let w = 120u32;
    let h = 60u32;
    let mut px = Vec::new();
    for y in 0..h {
        for x in 0..w {
            px.push([
                (80 + (x % 20) * 6) as u8,
                (90 + (y % 15) * 5) as u8,
                100,
                255,
            ]);
        }
    }
    let src = sb.path("edge_src.png");
    write_rgba_png(&src, w, h, &px);
    let src_s = src.to_str().unwrap();

    // Out-of-range box names the source dimensions and offending coordinate.
    let bad = sb
        .ba(&[
            "texture",
            "extract",
            src_s,
            "--box",
            "0,0,120,30",
            "--out",
            sb.path("bad_box").to_str().unwrap(),
            "--size",
            "32",
        ])
        .unwrap();
    bad.assert_exit("P-BB-09-1", 2);
    let err = bad.err_json().unwrap();
    let msg = err["error"]["message"].as_str().unwrap();
    assert!(
        msg.contains("box outside source (120x60, valid x: 0..119, y: 0..59): x1=120"),
        "P-BB-09-1: unexpected message: {msg}"
    );
    assert_eq!(err["error"]["code"], "VALIDATION_ERROR", "P-BB-09-1");

    // Explicit WxH with --keep-aspect is rejected.
    let bad = sb
        .ba(&[
            "texture",
            "extract",
            src_s,
            "--box",
            "10,10,110,35",
            "--out",
            sb.path("bad_ka").to_str().unwrap(),
            "--size",
            "64x16",
            "--keep-aspect",
        ])
        .unwrap();
    bad.assert_exit("P-BB-09-1", 2);
    assert!(bad.err_code().as_deref() == Some("VALIDATION_ERROR"));

    // Keep-aspect computes the natural aspect (100x25 -> 64x16).
    let keep = cli_json(
        &sb,
        "P-BB-09-1",
        &[
            "texture",
            "extract",
            src_s,
            "--box",
            "10,10,110,35",
            "--out",
            sb.path("keep").to_str().unwrap(),
            "--size",
            "64",
            "--keep-aspect",
            "--meters-per-px",
            "0.05",
        ],
    );
    assert_eq!(keep["size"], json!([64, 16]), "P-BB-09-1");
    let span_px = keep["source_px_per_texel"].as_array().unwrap();
    close(
        span_px[0].as_f64().unwrap(),
        100.0 / 63.0,
        1e-9,
        "P-BB-09-1 keep px/texel x",
    );
    close(
        span_px[1].as_f64().unwrap(),
        25.0 / 15.0,
        1e-9,
        "P-BB-09-1 keep px/texel y",
    );
    let tile_m = keep["tile_size_m"].as_array().unwrap();
    close(tile_m[0].as_f64().unwrap(), 100.0 * 0.05, 1e-9, "P-BB-09-1 tile_m x");
    close(tile_m[1].as_f64().unwrap(), 25.0 * 0.05, 1e-9, "P-BB-09-1 tile_m y");

    // scale_points: 2 m across 100 px -> 0.02 m/px -> 2.0 x 0.5 m.
    let scaled = cli_json(
        &sb,
        "P-BB-09-1",
        &[
            "texture",
            "extract",
            src_s,
            "--box",
            "10,10,110,35",
            "--out",
            sb.path("scaled").to_str().unwrap(),
            "--size",
            "20",
            "--keep-aspect",
            "--scale-points",
            "0,0,100,0,2.0",
        ],
    );
    let scaled_m = scaled["tile_size_m"].as_array().unwrap();
    close(scaled_m[0].as_f64().unwrap(), 2.0, 1e-9, "P-BB-09-1 scale_points x");
    close(scaled_m[1].as_f64().unwrap(), 0.5, 1e-9, "P-BB-09-1 scale_points y");
}

// ---------------------------------------------------------------------------
// P-BB-09-2: texture delight and PBR micro maps
// ---------------------------------------------------------------------------

/// P-BB-09-2: black-box p bb 09 2 texture delight property.
#[test]
fn p_bb_09_2_texture_delight_property() {
    let sb = Sandbox::new("t09-delight").unwrap();
    let mut case = 0u32;
    bb_property("P-BB-09-2", 6, gens::u32_range(50..=124), |_cx, slope| {
        case += 1;
        let (w, h) = (128u32, 32u32);
        let mut px = Vec::new();
        for _ in 0..h {
            for x in 0..w {
                let r = 0.12 + f64::from(x * slope) / (127.0 * 200.0);
                px.push([srgb(r), srgb(0.58 * r), srgb(0.28 * r), 255]);
            }
        }
        let src = sb.path(format!("delight_src_{case}.png"));
        write_rgba_png(&src, w, h, &px);
        let dir = sb.path(format!("delight_out_{case}"));
        let receipt = cli_json(
            &sb,
            "P-BB-09-2",
            &[
                "texture",
                "delight",
                src.to_str().unwrap(),
                "--out",
                dir.to_str().unwrap(),
                "--pbr",
            ],
        );
        assert_eq!(receipt["operation"], "delight", "P-BB-09-2");
        assert_eq!(receipt["size"], json!([w, h]), "P-BB-09-2");
        assert_eq!(receipt["source_size"], json!([w, h]), "P-BB-09-2");
        assert_eq!(receipt["exif_orientation"], 1, "P-BB-09-2");
        let maps: Vec<&str> = receipt["maps"]
            .as_array()
            .unwrap()
            .iter()
            .map(|m| m.as_str().unwrap())
            .collect();
        for name in ["albedo.png", "normal.png", "roughness.png", "height.png", "cavity.png"] {
            assert!(maps.contains(&name), "P-BB-09-2: missing map {name} in {maps:?}");
            assert!(dir.join(name).is_file(), "P-BB-09-2: {} missing", name);
        }
        let albedo = read_image(&dir.join("albedo.png")).unwrap();
        assert_eq!((albedo.width, albedo.height), (w, h), "P-BB-09-2");
        let left = linear(albedo.pixel(0, h / 2)[0]);
        let right = linear(albedo.pixel(w - 1, h / 2)[0]);
        let before = linear(srgb(0.12 + f64::from((w - 1) * slope) / (127.0 * 200.0)))
            - linear(srgb(0.12));
        assert!(
            (right - left).abs() < 0.5 * before,
            "P-BB-09-2: gradient was not flattened: {left}..{right} vs {before}"
        );
        for p in albedo.rgba.as_chunks::<4>().0 {
            assert_eq!(p[3], 255, "P-BB-09-2: alpha changed");
            let r = linear(p[0]);
            let g = linear(p[1]);
            let b = linear(p[2]);
            if r > 0.01 {
                assert!(
                    (g / r - 0.58).abs() < 0.05,
                    "P-BB-09-2: green ratio {}",
                    g / r
                );
                assert!(
                    (b / r - 0.28).abs() < 0.04,
                    "P-BB-09-2: blue ratio {}",
                    b / r
                );
            }
        }
        let normal = read_image(&dir.join("normal.png")).unwrap();
        assert_eq!((normal.width, normal.height), (w, h), "P-BB-09-2");
        for p in normal.rgba.as_chunks::<4>().0 {
            let nx = f64::from(p[0]) / 127.5 - 1.0;
            let ny = f64::from(p[1]) / 127.5 - 1.0;
            let nz = f64::from(p[2]) / 127.5 - 1.0;
            let len = (nx * nx + ny * ny + nz * nz).sqrt();
            close(len, 1.0, 0.03, "P-BB-09-2 normal length");
            assert!(p[2] > 128, "P-BB-09-2: normal blue must point +Z");
        }
        for name in ["roughness.png", "height.png", "cavity.png"] {
            let img = read_image(&dir.join(name)).unwrap();
            assert_eq!((img.width, img.height), (w, h), "P-BB-09-2 {name}");
        }
    })
    .check();
}

// ---------------------------------------------------------------------------
// P-BB-09-3: texture project calibration/occlusion/mask
// ---------------------------------------------------------------------------

/// P-BB-09-3: black-box p bb 09 3 texture project property.
#[test]
fn p_bb_09_3_texture_project_property() {
    let sb = Sandbox::new("t09-project").unwrap();
    let mut case = 0u32;
    bb_property("P-BB-09-3", 4, gens::u32_range(30..=60), |_cx, hidden| {
        case += 1;
        let frac = f64::from(hidden) / 100.0;
        let root = sb.path(format!("proj_{case}"));
        fs::create_dir_all(&root).unwrap();
        let right = -1.0 + 2.0 * frac;
        let mesh = root.join("mesh.json");
        let views = root.join("views.json");
        let refpng = root.join("ref.png");
        let positions = vec![
            [-1.0, -1.0, 0.0],
            [1.0, -1.0, 0.0],
            [1.0, 1.0, 0.0],
            [-1.0, 1.0, 0.0],
            [-1.0, -1.0, 0.5],
            [right, -1.0, 0.5],
            [right, 1.0, 0.5],
            [-1.0, 1.0, 0.5],
        ];
        let uvs = vec![
            [0.0, 0.0],
            [1.0, 0.0],
            [1.0, 1.0],
            [0.0, 1.0],
            [0.0, 0.0],
            [1.0, 0.0],
            [1.0, 1.0],
            [0.0, 1.0],
        ];
        fs::write(
            &mesh,
            json!({
                "positions": positions,
                "uvs": uvs,
                "triangles": [[0,1,2],[0,2,3],[4,5,6],[4,6,7]],
                "materials": ["card","card","block","block"]
            })
            .to_string(),
        )
        .unwrap();
        fs::write(
            &views,
            json!([{"image":"ref.png","eye":[0,0,2],"target":[0,0,0],"up":[0,1,0],"ortho_width":2}]).to_string(),
        )
        .unwrap();
        let mut refpx = Vec::new();
        for _ in 0..512 {
            for x in 0..512 {
                if x < 256 {
                    refpx.push([0, 255, 0, 255]);
                } else {
                    refpx.push([220, 20, 30, 255]);
                }
            }
        }
        write_rgba_png(&refpng, 512, 512, &refpx);
        let out = root.join("atlas");
        let receipt = cli_json(
            &sb,
            "P-BB-09-3",
            &[
                "texture",
                "project",
                mesh.to_str().unwrap(),
                "--views",
                views.to_str().unwrap(),
                "--material",
                "card",
                "--size",
                "512",
                "--gutter",
                "4",
                "--out",
                out.to_str().unwrap(),
            ],
        );
        assert_eq!(receipt["operation"], "project", "P-BB-09-3");
        let cov = receipt["coverage_pct"].as_f64().unwrap();
        close(
            cov,
            (1.0 - frac) * 100.0,
            2.5,
            "P-BB-09-3 coverage_pct",
        );
        assert!(receipt["seam_mae"].is_null() || receipt["seam_mae"].is_number());
        let confidence = image::open(out.join("coverage.png")).unwrap().into_luma8();
        let painted = image::open(out.join("albedo.png")).unwrap().into_rgba8();
        assert_eq!(confidence.get_pixel(128, 256).0[0], 0, "P-BB-09-3 occluded left");
        assert_eq!(confidence.get_pixel(384, 256).0[0], 255, "P-BB-09-3 visible right");
        let p = painted.get_pixel(384, 256).0;
        assert_eq!(p, [220, 20, 30, 255], "P-BB-09-3 painted right color");
    })
    .check();
}

// ---------------------------------------------------------------------------
// P-BB-09-4: tileable seam wrap, period validation and physical scale
// ---------------------------------------------------------------------------

/// P-BB-09-4: black-box p bb 09 4 texture tileable property.
#[test]
fn p_bb_09_4_texture_tileable_property() {
    let sb = Sandbox::new("t09-tile").unwrap();
    let mut case = 0u32;
    bb_property(
        "P-BB-09-4",
        6,
        gens::tuple((gens::u32_range(16..=28), gens::u32_range(4..=10))),
        |_cx, (out_s, period)| {
            case += 1;
            let src_w = 48u32;
            let src_h = 48u32;
            let mut px = Vec::new();
            for y in 0..src_h {
                for x in 0..src_w {
                    let r = (64 + 128 * x / src_w) as u8;
                    let g = (64 + 128 * y / src_h) as u8;
                    px.push([r, g, 90, 255]);
                }
            }
            let src = sb.path(format!("tile_src_{case}.png"));
            write_rgba_png(&src, src_w, src_h, &px);
            let dir = sb.path(format!("tile_out_{case}"));
            let box_s = format!("0,0,{},{}", src_w - 1, src_h - 1);
            let size_s = out_s.to_string();
            let period_s = period.to_string();
            let receipt = cli_json(
                &sb,
                "P-BB-09-4",
                &[
                    "texture",
                    "extract",
                    src.to_str().unwrap(),
                    "--box",
                    &box_s,
                    "--out",
                    dir.to_str().unwrap(),
                    "--size",
                    &size_s,
                    "--tileable",
                    "--period",
                    &period_s,
                    "--meters-per-px",
                    "0.01",
                ],
            );
            assert_eq!(receipt["size"], json!([out_s, out_s]), "P-BB-09-4");
            let seam = receipt["seam_mae"].as_f64().unwrap();
            assert!(
                (0.0..=1.0).contains(&seam),
                "P-BB-09-4: seam_mae {seam} outside 0..1"
            );
            let pxt = receipt["source_px_per_texel"].as_array().unwrap();
            let tile_m = receipt["tile_size_m"].as_array().unwrap();
            for i in 0..2 {
                let p = pxt[i].as_f64().unwrap();
                assert!(p > 0.0 && p.is_finite(), "P-BB-09-4: px/texel {p}");
                close(
                    tile_m[i].as_f64().unwrap(),
                    p * f64::from(out_s - 1) * 0.01,
                    1e-9,
                    "P-BB-09-4 tile_size_m",
                );
            }
            let albedo = read_image(&dir.join("albedo.png")).unwrap();
            assert_eq!((albedo.width, albedo.height), (out_s, out_s), "P-BB-09-4");
            for i in 0..out_s {
                let first_col = albedo.pixel(0, i);
                let last_col = albedo.pixel(out_s - 1, i);
                for c in 0..4 {
                    assert!(
                        first_col[c].abs_diff(last_col[c]) <= 2,
                        "P-BB-09-4: column wrap mismatch at y={i}: {first_col:?} vs {last_col:?}"
                    );
                }
                let first_row = albedo.pixel(i, 0);
                let last_row = albedo.pixel(i, out_s - 1);
                for c in 0..4 {
                    assert!(
                        first_row[c].abs_diff(last_row[c]) <= 2,
                        "P-BB-09-4: row wrap mismatch at x={i}: {first_row:?} vs {last_row:?}"
                    );
                }
            }
            for y in 0..out_s {
                for x in 0..out_s {
                    if x + 1 < out_s {
                        let a = albedo.pixel(x, y);
                        let b = albedo.pixel(x + 1, y);
                        assert!(
                            a[0].abs_diff(b[0]) < 70 && a[1].abs_diff(b[1]) < 70,
                            "P-BB-09-4: interior step at ({x},{y}): {a:?} vs {b:?}"
                        );
                    }
                }
            }
        },
    )
    .check();
}

/// P-BB-09-4: black-box p bb 09 4 texture period errors.
#[test]
fn p_bb_09_4_texture_period_errors() {
    let sb = Sandbox::new("t09-tile-err").unwrap();
    let src = sb.path("period_src.png");
    write_rgba_png(&src, 32, 32, &vec![[120, 130, 140, 255]; 32 * 32]);
    let src_s = src.to_str().unwrap();
    // --period requires --tileable.
    let out = sb
        .ba(&[
            "texture", "extract", src_s, "--box", "0,0,31,31", "--out",
            sb.path("p1").to_str().unwrap(), "--size", "16", "--period", "8",
        ])
        .unwrap();
    out.assert_exit("P-BB-09-4", 2);
    assert_eq!(out.err_code().as_deref(), Some("VALIDATION_ERROR"));
    // Period >= output dimension is rejected.
    let out = sb
        .ba(&[
            "texture", "extract", src_s, "--box", "0,0,31,31", "--out",
            sb.path("p2").to_str().unwrap(), "--size", "16", "--tileable", "--period", "16",
        ])
        .unwrap();
    out.assert_exit("P-BB-09-4", 2);
    assert_eq!(out.err_code().as_deref(), Some("VALIDATION_ERROR"));
    // Duplicate physical-scale flags and degenerate scale points are rejected.
    let out = sb
        .ba(&[
            "texture", "extract", src_s, "--box", "0,0,31,31", "--out",
            sb.path("p3").to_str().unwrap(), "--size", "16", "--meters-per-px", "0.1",
            "--scale-points", "0,0,10,0,1.0",
        ])
        .unwrap();
    out.assert_exit("P-BB-09-4", 2);
    let out = sb
        .ba(&[
            "texture", "extract", src_s, "--box", "0,0,31,31", "--out",
            sb.path("p4").to_str().unwrap(), "--size", "16", "--scale-points", "5,5,5,5,1.0",
        ])
        .unwrap();
    out.assert_exit("P-BB-09-4", 2);
}

// ---------------------------------------------------------------------------
// P-BB-09-5: ba image stats/diff oracle and dotted parity
// ---------------------------------------------------------------------------

/// P-BB-09-5: black-box p bb 09 5 image stats diff property.
#[test]
fn p_bb_09_5_image_stats_diff_property() {
    let sb = Sandbox::new("t09-stats").unwrap();
    let mut case = 0u32;
    bb_property(
        "P-BB-09-5",
        10,
        gens::tuple((
            gens::u32_range(4..=20),
            gens::u32_range(4..=20),
            gens::u32_range(0..=9999),
            gens::u32_range(0..=20),
            gens::u32_range(0..=20),
            gens::u32_range(0..=20),
            gens::u32_range(0..=20),
            gens::u32_range(0..=40),
        )),
        |_cx, (w, h, seed, gx0, gy0, gx1, gy1, threshold)| {
            case += 1;
            let px = pattern_pixels(w, h, seed);
            let img = OraclePixels::from_vec(w, h, px.clone());
            let x0 = gx0 % w;
            let y0 = gy0 % h;
            let x1 = x0 + (gx1 % (w - x0));
            let y1 = y0 + (gy1 % (h - y0));
            let bounds = [x0, y0, x1, y1];
            let a_path = sb.path(format!("stats_a_{case}.png"));
            write_rgba_png(&a_path, w, h, &px);
            let box_s = format!("{x0},{y0},{x1},{y1}");
            let t_s = threshold.to_string();
            let row = cli_json(
                &sb,
                "P-BB-09-5",
                &[
                    "image",
                    "stats",
                    a_path.to_str().unwrap(),
                    "--box",
                    &box_s,
                    "--luma-above",
                    "100",
                    "--luma-below",
                    "60",
                    "--mask",
                    "r>80,g<160",
                ],
            );
            assert_eq!(row["width"].as_u64().unwrap(), u64::from(w), "P-BB-09-5");
            assert_eq!(row["height"].as_u64().unwrap(), u64::from(h), "P-BB-09-5");
            assert_eq!(row["box"], json!(bounds), "P-BB-09-5");
            assert_eq!(row["space"], "srgb8", "P-BB-09-5");
            let want = stats_oracle(&img, bounds, 100.0, 60.0);
            assert_dist(&row, "luma", &Dist::new(
                img.crop(bounds)
                    .iter()
                    .map(|p| ((2126 * u32::from(p[0]) + 7152 * u32::from(p[1]) + 722 * u32::from(p[2]) + 5000) / 10000) as u8)
                    .collect(),
            ), "P-BB-09-5");
            assert_dist(&row, "r", &Dist::new(img.crop(bounds).iter().map(|p| p[0]).collect()), "P-BB-09-5");
            assert_dist(&row, "g", &Dist::new(img.crop(bounds).iter().map(|p| p[1]).collect()), "P-BB-09-5");
            assert_dist(&row, "b", &Dist::new(img.crop(bounds).iter().map(|p| p[2]).collect()), "P-BB-09-5");
            assert_coverage(&row["luma_above"], &want["luma_above"], "P-BB-09-5", "luma_above");
            assert_coverage(&row["luma_below"], &want["luma_below"], "P-BB-09-5", "luma_below");
            assert_coverage(&row["mask"], &want["mask"], "P-BB-09-5", "mask");

            let mut px_b = px.clone();
            let delta = 10u8 + (threshold as u8 % 30);
            for y in y0..=y1 {
                for x in x0..=x1 {
                    let p = &mut px_b[(y * w + x) as usize];
                    p[0] = p[0].saturating_add(delta);
                    p[1] = p[1].saturating_sub(delta / 2);
                }
            }
            let b_path = sb.path(format!("stats_b_{case}.png"));
            write_rgba_png(&b_path, w, h, &px_b);
            let diff = cli_json(
                &sb,
                "P-BB-09-5",
                &[
                    "image",
                    "diff",
                    a_path.to_str().unwrap(),
                    b_path.to_str().unwrap(),
                    "--threshold",
                    &t_s,
                ],
            );
            let want_diff = diff_oracle(&img, &OraclePixels::from_vec(w, h, px_b), threshold as u8);
            for field in ["mae", "rmse"] {
                close(
                    diff[field].as_f64().unwrap(),
                    want_diff[field].as_f64().unwrap(),
                    1e-9,
                    &format!("P-BB-09-5 diff.{field}"),
                );
            }
            assert_eq!(diff["max_abs_diff"], want_diff["max_abs_diff"], "P-BB-09-5");
            assert_eq!(diff["changed_pixels"], want_diff["changed_pixels"], "P-BB-09-5");
            close(
                diff["changed_pct"].as_f64().unwrap(),
                want_diff["changed_pct"].as_f64().unwrap(),
                1e-9,
                "P-BB-09-5 changed_pct",
            );
            assert_eq!(diff["changed_bbox"], want_diff["changed_bbox"], "P-BB-09-5");
            assert_eq!(diff["identical"], want_diff["identical"], "P-BB-09-5");
            match (diff["psnr_db"].as_f64(), want_diff["psnr_db"].as_f64()) {
                (None, None) => {}
                (Some(got), Some(want)) => close(got, want, 1e-9, "P-BB-09-5 psnr_db"),
                (got, want) => panic!("P-BB-09-5 psnr mismatch {got:?} vs {want:?}"),
            }
            assert_eq!(diff["width"].as_u64().unwrap(), u64::from(w), "P-BB-09-5");
            assert_eq!(diff["height"].as_u64().unwrap(), u64::from(h), "P-BB-09-5");
        },
    )
    .check();
}

/// P-BB-09-5: black-box p bb 09 5 image cli and dotted edges.
#[test]
fn p_bb_09_5_image_cli_and_dotted_edges() {
    let sb = Sandbox::new("t09-stats-edge").unwrap();
    let w = 6u32;
    let h = 4u32;
    let base: Vec<[u8; 4]> = (0..w * h)
        .map(|i| {
            let x = i % w;
            let y = i / w;
            [
                (x * 40 + 10) as u8,
                (y * 50 + 20) as u8,
                ((x + y) * 25) as u8,
                if (x + y).is_multiple_of(2) { 0 } else { 255 },
            ]
        })
        .collect();
    let p1 = sb.path("img_a.png");
    write_rgba_png(&p1, w, h, &base);
    // Alpha-only difference must be invisible to stats and diff.
    let alpha_changed: Vec<[u8; 4]> = base
        .iter()
        .map(|p| [p[0], p[1], p[2], 255 - p[3]])
        .collect();
    let p2 = sb.path("img_b.png");
    write_rgba_png(&p2, w, h, &alpha_changed);
    let diff = cli_json(
        &sb,
        "P-BB-09-5",
        &["image", "diff", p1.to_str().unwrap(), p2.to_str().unwrap()],
    );
    assert_eq!(diff["identical"], true, "P-BB-09-5 alpha ignored");
    assert_eq!(diff["changed_pixels"], 0, "P-BB-09-5 alpha ignored");
    assert!(diff["psnr_db"].is_null(), "P-BB-09-5 psnr null identical");
    let row_a = cli_json(&sb, "P-BB-09-5", &["image", "stats", p1.to_str().unwrap()]);
    let row_b = cli_json(&sb, "P-BB-09-5", &["image", "stats", p2.to_str().unwrap()]);
    assert_eq!(row_a["luma"], row_b["luma"], "P-BB-09-5 alpha ignored stats");
    assert_eq!(row_a["r"], row_b["r"], "P-BB-09-5 alpha ignored stats");

    // Sequence ordering uses frame numbers (frame_2 before frame_10).
    for (frame, color) in [(1u32, [10, 20, 30, 255]), (2, [40, 50, 60, 255]), (10, [70, 80, 90, 255])] {
        let p = sb.path(format!("seq/frame_{frame}.png"));
        fs::create_dir_all(p.parent().unwrap()).unwrap();
        write_rgba_png(&p, 4, 4, &[color; 16]);
    }
    let glob = format!("{}/*.png", sb.path("seq").to_str().unwrap());
    let seq_out = sb
        .ba(&["image", "diff", "--sequence", &glob])
        .expect("spawn image diff sequence");
    seq_out.assert_ok("P-BB-09-5");
    let results: Vec<Value> = seq_out
        .stdout
        .lines()
        .filter(|l| l.trim_start().starts_with('{'))
        .map(|l| serde_json::from_str(l).unwrap_or_else(|_| panic!("bad image diff line {l:?}")))
        .collect();
    assert_eq!(results.len(), 2, "P-BB-09-5 sequence pairs");
    assert!(results[0]["a"].as_str().unwrap().ends_with("frame_1.png"), "P-BB-09-5 order");
    assert!(results[0]["b"].as_str().unwrap().ends_with("frame_2.png"), "P-BB-09-5 order");
    assert!(results[1]["a"].as_str().unwrap().ends_with("frame_2.png"), "P-BB-09-5 order");
    assert!(results[1]["b"].as_str().unwrap().ends_with("frame_10.png"), "P-BB-09-5 order");

    // Local CLI and daemon dotted image.stats/image.diff return the same numbers.
    let local = cli_json(
        &sb,
        "P-BB-09-5",
        &["image", "stats", p1.to_str().unwrap(), "--box", "0,0,5,3", "--luma-above", "80"],
    );
    let dotted = daemon_json(
        &sb,
        "P-BB-09-5",
        "t09",
        "image.stats",
        &json!({"path": p1, "box": "0,0,5,3", "luma_above": 80}),
    );
    assert_eq!(dotted["width"], local["width"], "P-BB-09-5 dotted");
    assert_eq!(dotted["height"], local["height"], "P-BB-09-5 dotted");
    assert_eq!(dotted["luma"], local["luma"], "P-BB-09-5 dotted");
    assert_eq!(dotted["luma_above"]["pixels"], local["luma_above"]["pixels"], "P-BB-09-5 dotted");
    let local_diff = cli_json(
        &sb,
        "P-BB-09-5",
        &["image", "diff", p1.to_str().unwrap(), p2.to_str().unwrap(), "--threshold", "5"],
    );
    let dotted_diff = daemon_json(
        &sb,
        "P-BB-09-5",
        "t09",
        "image.diff",
        &json!({"a": p1, "b": p2, "threshold": 5}),
    );
    assert_eq!(dotted_diff["mae"], local_diff["mae"], "P-BB-09-5 dotted diff");
    assert_eq!(dotted_diff["identical"], local_diff["identical"], "P-BB-09-5 dotted diff");
    // Bad arguments are validation errors.
    let out = sb
        .ba(&["image", "stats", p1.to_str().unwrap(), "--box", "9,9,1,1"])
        .unwrap();
    out.assert_exit("P-BB-09-5", 2);
    let out = sb
        .ba(&["image", "diff", p1.to_str().unwrap(), p2.to_str().unwrap(), "--threshold", "999"])
        .unwrap();
    out.assert_exit("P-BB-09-5", 2);
}

// ---------------------------------------------------------------------------
// P-BB-09-6: image resize and image.save formats
// ---------------------------------------------------------------------------

/// P-BB-09-6: black-box p bb 09 6 image resize property.
#[test]
fn p_bb_09_6_image_resize_property() {
    let sb = Sandbox::new("t09-resize").unwrap();
    let mut case = 0u32;
    bb_property(
        "P-BB-09-6",
        8,
        gens::tuple((
            gens::u32_range(4..=40),
            gens::u32_range(4..=40),
            gens::u32_range(1..=64),
            gens::u32_range(0..=255),
        )),
        |_cx, (w, h, edge, tint)| {
            case += 1;
            let mut px = Vec::new();
            for y in 0..h {
                for x in 0..w {
                    px.push([
                        (x * 17) as u8,
                        tint as u8,
                        (y * 23 + 7) as u8,
                        255,
                    ]);
                }
            }
            let src = sb.path(format!("resize_in_{case}.png"));
            write_rgba_png(&src, w, h, &px);
            let out_path = sb.path(format!("resize_out_{case}.png"));
            let edge_s = edge.to_string();
            let receipt = cli_json(
                &sb,
                "P-BB-09-6",
                &[
                    "image",
                    "resize",
                    src.to_str().unwrap(),
                    out_path.to_str().unwrap(),
                    "--max-edge",
                    &edge_s,
                ],
            );
            let longest = w.max(h);
            let (want_w, want_h) = if longest <= edge {
                (w, h)
            } else {
                let scale = f64::from(edge) / f64::from(longest);
                (
                    ((f64::from(w) * scale).round() as u32).max(1),
                    ((f64::from(h) * scale).round() as u32).max(1),
                )
            };
            assert_eq!(receipt["width"].as_u64().unwrap(), u64::from(want_w), "P-BB-09-6");
            assert_eq!(receipt["height"].as_u64().unwrap(), u64::from(want_h), "P-BB-09-6");
            assert_eq!(receipt["source_width"].as_u64().unwrap(), u64::from(w), "P-BB-09-6");
            assert_eq!(receipt["source_height"].as_u64().unwrap(), u64::from(h), "P-BB-09-6");
            assert_eq!(receipt["mime"], "image/png", "P-BB-09-6");
            assert!(receipt["quality"].is_null(), "P-BB-09-6 png quality null");
            assert_eq!(
                receipt["bytes"].as_u64().unwrap(),
                fs::metadata(&out_path).unwrap().len(),
                "P-BB-09-6 bytes"
            );
            let img = image::open(&out_path).unwrap();
            assert_eq!((img.width(), img.height()), (want_w, want_h), "P-BB-09-6 decoded");
        },
    )
    .check();
}

const SCRIPT_IMAGES: &str = r#"use baku;

pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let flat = s.image_from_rgba8("Flat", 2u32, 2u32, [255u8, 0u8, 0u8, 255u8, 0u8, 255u8, 0u8, 255u8, 0u8, 0u8, 255u8, 255u8, 128u8, 64u8, 32u8, 255u8], baku.ColorSpace {})?
    let _ = flat
    let data = s.image_from_rgba8("Data", 2u32, 1u32, [10u8, 20u8, 30u8, 255u8, 200u8, 150u8, 100u8, 128u8], baku.ColorSpace { space: "Non-Color", alpha: "straight" })?
    let _ = data
    let hdr = s.image_from_rgba32f("Hdr", 1u32, 1u32, [2.5f32, 0.5f32, 0.25f32, 1.0f32], baku.ColorSpace { space: "Linear Rec.709", alpha: "straight" })?
    let _ = hdr
}
"#;

/// P-BB-09-6: black-box p bb 09 6 image save raw formats.
#[test]
fn p_bb_09_6_image_save_raw_formats() {
    let sb = Sandbox::new("t09-image-save").unwrap();
    blood_ok(&sb, "P-BB-09-6", "t09", SCRIPT_IMAGES, &["--reset"], &[]);

    // raw 8-bit PNG keeps stored pixels exactly.
    let flat8 = sb.path("flat8.png");
    let result = daemon_json(
        &sb,
        "P-BB-09-6",
        "t09",
        "image.save",
        &json!({"image": "Flat", "path": flat8, "raw": true, "bit_depth": 8}),
    );
    assert_eq!(result["format"], "PNG", "P-BB-09-6");
    assert_eq!(result["bytes"].as_u64().unwrap(), fs::metadata(&flat8).unwrap().len());
    assert_eq!(png_bit_depth(&flat8), 8, "P-BB-09-6");
    let decoded = image::open(&flat8).unwrap().to_rgba8();
    let expected = [
        [255, 0, 0, 255],
        [0, 255, 0, 255],
        [0, 0, 255, 255],
        [128, 64, 32, 255],
    ];
    for (i, px) in decoded.pixels().enumerate() {
        assert_eq!(px.0, expected[i], "P-BB-09-6 png8 pixel {i}");
    }

    // raw 16-bit PNG keeps 16-bit precision and samples.
    let flat16 = sb.path("flat16.png");
    daemon_json(
        &sb,
        "P-BB-09-6",
        "t09",
        "image.save",
        &json!({"image": "Flat", "path": flat16, "raw": true, "bit_depth": 16}),
    );
    assert_eq!(png_bit_depth(&flat16), 16, "P-BB-09-6");
    let decoded16 = image::open(&flat16).unwrap().to_rgba16();
    for (i, px) in decoded16.pixels().enumerate() {
        for c in 0..4 {
            let want = u16::from(expected[i][c]) * 257;
            assert_eq!(px.0[c], want, "P-BB-09-6 png16 pixel {i} channel {c}");
        }
    }

    // raw EXR float32 retains HDR values.
    let hdr32 = sb.path("hdr32.exr");
    daemon_json(
        &sb,
        "P-BB-09-6",
        "t09",
        "image.save",
        &json!({"image": "Hdr", "path": hdr32, "raw": true, "bit_depth": 32}),
    );
    let info = read_exr(&hdr32).unwrap();    assert_eq!((info.width, info.height), (1, 1), "P-BB-09-6 exr32");
    close(exr_mean(&info, "R"), 2.5, 1e-5, "P-BB-09-6 exr32 R");
    close(exr_mean(&info, "G"), 0.5, 1e-5, "P-BB-09-6 exr32 G");
    close(exr_mean(&info, "B"), 0.25, 1e-5, "P-BB-09-6 exr32 B");
    // raw EXR half retains values within f16 precision.
    let hdr16 = sb.path("hdr16.exr");
    daemon_json(
        &sb,
        "P-BB-09-6",
        "t09",
        "image.save",
        &json!({"image": "Hdr", "path": hdr16, "raw": true, "bit_depth": 16}),
    );
    let info16 = read_exr(&hdr16).unwrap();
    close(exr_mean(&info16, "R"), 2.5, 0.01, "P-BB-09-6 exr16 R");
    close(exr_mean(&info16, "G"), 0.5, 0.01, "P-BB-09-6 exr16 G");
    close(exr_mean(&info16, "B"), 0.25, 0.01, "P-BB-09-6 exr16 B");

    // Non-Color images save as data without view transform.
    let data_png = sb.path("data.png");
    daemon_json(
        &sb,
        "P-BB-09-6",
        "t09",
        "image.save",
        &json!({"image": "Data", "path": data_png}),
    );
    let data_img = image::open(&data_png).unwrap().to_rgba8();
    assert_eq!((data_img.width(), data_img.height()), (2, 1), "P-BB-09-6 data");
    assert_eq!(data_img.get_pixel(0, 0).0[..3], [10, 20, 30], "P-BB-09-6 data as-is");
    assert_eq!(data_img.get_pixel(1, 0).0[..3], [200, 150, 100], "P-BB-09-6 data as-is");

    // Error contracts: no files created.
    let bad_ext = sb.path("flat.bmp");
    let err = daemon_err(
        &sb,
        "P-BB-09-6",
        "t09",
        "image.save",
        &json!({"image": "Flat", "path": bad_ext}),
    );
    assert_eq!(err.err_code().as_deref(), Some("VALIDATION_ERROR"));
    assert!(err.summary().contains("Cannot tell the image format"), "{}", err.summary());
    assert!(!bad_ext.exists());
    let bad_depth = sb.path("flat_bad.png");
    let err = daemon_err(
        &sb,
        "P-BB-09-6",
        "t09",
        "image.save",
        &json!({"image": "Flat", "path": bad_depth, "bit_depth": 16}),
    );
    assert_eq!(err.err_code().as_deref(), Some("VALIDATION_ERROR"));
    assert!(err.summary().contains("bit_depth requires raw"), "{}", err.summary());
    assert!(!bad_depth.exists());
    let bad_depth2 = sb.path("flat_bad7.png");
    let err = daemon_err(
        &sb,
        "P-BB-09-6",
        "t09",
        "image.save",
        &json!({"image": "Flat", "path": bad_depth2, "raw": true, "bit_depth": 7}),
    );
    assert_eq!(err.err_code().as_deref(), Some("VALIDATION_ERROR"));
    assert!(!bad_depth2.exists());
    let missing = sb.path("missing.png");
    let err = daemon_err(
        &sb,
        "P-BB-09-6",
        "t09",
        "image.save",
        &json!({"image": "NoSuchImage", "path": missing}),
    );
    assert_eq!(err.err_code().as_deref(), Some("NOT_FOUND"));
    assert!(!missing.exists());
}

// ---------------------------------------------------------------------------
// P-BB-09-7: image datablocks, pack, save/reload and validation
// ---------------------------------------------------------------------------

const SCRIPT_LOAD_PACK: &str = r#"use baku;

pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let path = baku.arg_str("path", "src.png")
    let im = s.image_load(path, baku.ColorSpace {})?
    im.pack()?
    let m = s.material("PackedMat", baku.pbr(0.8, 0.8, 0.8, 0.0, 0.5))?
    let _ = m.map_image(0u32, im, 1.0)?
    let _ = s.plane("PackedPlane", 1.0, 1.0)?.mat(m)?
}
"#;

/// P-BB-09-7: black-box p bb 09 7 image datablocks pack reopen property.
#[test]
fn p_bb_09_7_image_datablocks_pack_reopen_property() {
    let sb = Sandbox::new("t09-image-pack").unwrap();
    let mut case = 0u32;
    bb_property(
        "P-BB-09-7",
        6,
        gens::tuple((
            gens::u32_range(1..=8),
            gens::u32_range(1..=8),
            gens::u32_range(0..=255),
        )),
        |_cx, (w, h, seed)| {
            case += 1;
            let px: Vec<[u8; 4]> = pattern_pixels(w, h, seed)
                .into_iter()
                .map(|p| [p[0], p[1], p[2], 255])
                .collect();
            let name = format!("packed_src_{case}.png");
            let src = sb.path(&name);
            write_rgba_png(&src, w, h, &px);
            blood_ok(
                &sb,
                "P-BB-09-7",
                "t09",
                SCRIPT_LOAD_PACK,
                &["--reset"],
                &[("path", src.to_str().unwrap())],
            );
            let blend = sb.path(format!("packed_{case}.blend"));
            daemon_json(
                &sb,
                "P-BB-09-7",
                "t09",
                "session.save",
                &json!({"path": blend, "copy": true}),
            );
            fs::remove_file(&src).unwrap();
            daemon_json(&sb, "P-BB-09-7", "t09", "session.reset", &json!({}));
            daemon_json(
                &sb,
                "P-BB-09-7",
                "t09",
                "session.open",
                &json!({"path": blend}),
            );
            let out = sb.path(format!("packed_out_{case}.png"));
            let saved = daemon_json(
                &sb,
                "P-BB-09-7",
                "t09",
                "image.save",
                &json!({"image": name, "path": out, "raw": true, "bit_depth": 8}),
            );
            assert_eq!(saved["format"], "PNG", "P-BB-09-7");
            let reloaded = read_image(&out).unwrap();
            assert_eq!((reloaded.width, reloaded.height), (w, h), "P-BB-09-7");
            for y in 0..h {
                for x in 0..w {
                    let want = px[(y * w + x) as usize];
                    let got = reloaded.pixel(x, y);
                    assert_eq!(
                        [got[0], got[1], got[2]],
                        [want[0], want[1], want[2]],
                        "P-BB-09-7 packed pixel ({x},{y})"
                    );
                }
            }
            assert!(
                reloaded.mean_alpha > 254.0,
                "P-BB-09-7: alpha not preserved"
            );
        },
    )
    .check();
}

const SCRIPT_IMAGE_VALIDATION: &str = r#"use baku;

priv fn say(line: str) needs { std.sys.Stdio } {
    std.sys.Stdio.write_out(std.bytes.of_str("${line}\n")) ?? ()
}

pub fn run(s: baku.Scene) needs { baku.Baku, std.sys.Stdio } fails { baku.BaError } {
    let bad_len = try { s.image_from_rgba8("short", 1u32, 2u32, [1u8, 2u8, 3u8, 4u8], baku.ColorSpace {})?; 0u32 } catch { baku.BaError { status } => status.to_u32() }
    let bad_zero = try { s.image_from_rgba8("zero", 0u32, 1u32, [1u8, 2u8, 3u8, 4u8], baku.ColorSpace {})?; 0u32 } catch { baku.BaError { status } => status.to_u32() }
    let bad_alpha = try { s.image_from_rgba8("badalpha", 1u32, 1u32, [1u8, 2u8, 3u8, 4u8], baku.ColorSpace { alpha: "bogus" })?; 0u32 } catch { baku.BaError { status } => status.to_u32() }
    let found = s.find_image("missing")?
    let none_flag = match found {
        .Some { value } => 0u32,
        .None => 1u32,
    }
    let img = s.image_from_rgba8("Generated", 2u32, 1u32, [255u8, 0u8, 0u8, 255u8, 0u8, 255u8, 0u8, 128u8], baku.ColorSpace { space: "Non-Color", alpha: "straight" })?
    img.pack()?
    let m = s.material("GenMat", baku.pbr(0.8, 0.8, 0.8, 0.0, 0.5))?
    let _ = m.map_image(0u32, img, 1.0)?
    let _ = s.plane("GenPlane", 1.0, 1.0)?.mat(m)?
    say("LEN ${bad_len}")
    say("ZERO ${bad_zero}")
    say("ALPHA ${bad_alpha}")
    say("NONE ${none_flag}")
}
"#;

fn parse_stdout_f64(stdout: &str, key: &str) -> f64 {
    for line in stdout.lines() {
        let mut parts = line.split_whitespace();
        if parts.next() == Some(key) {
            return parts
                .next()
                .unwrap_or_else(|| panic!("{key} missing value in {line:?}"))
                .parse()
                .unwrap_or_else(|_| panic!("{key} not numeric in {line:?}"));
        }
    }
    panic!("no line starting with {key} in stdout:\n{stdout}");
}

fn parse_stdout_status(stdout: &str, key: &str) -> u32 {
    parse_stdout_f64(stdout, key) as u32
}

/// P-BB-09-7: black-box p bb 09 7 image datablock validation errors.
#[test]
fn p_bb_09_7_image_datablock_validation_errors() {
    let sb = Sandbox::new("t09-image-val").unwrap();
    let out = run_blood(&sb, "t09", SCRIPT_IMAGE_VALIDATION, &["--reset"], &[]);
    out.assert_ok("P-BB-09-7");
    let stdout = blood_stdout(&out, "P-BB-09-7");
    assert_ne!(parse_stdout_status(&stdout, "LEN"), 0, "P-BB-09-7 wrong length rejected");
    assert_eq!(parse_stdout_status(&stdout, "ZERO"), 1, "P-BB-09-7 zero dims rejected");
    assert_ne!(parse_stdout_status(&stdout, "ALPHA"), 0, "P-BB-09-7 bad alpha rejected");
    assert_eq!(parse_stdout_status(&stdout, "NONE"), 1, "P-BB-09-7 missing image is None");
    let blend = sb.path("generated_scene.blend");
    daemon_json(
        &sb,
        "P-BB-09-7",
        "t09",
        "session.save",
        &json!({"path": blend, "copy": true}),
    );
    daemon_json(&sb, "P-BB-09-7", "t09", "session.reset", &json!({}));
    daemon_json(
        &sb,
        "P-BB-09-7",
        "t09",
        "session.open",
        &json!({"path": blend}),
    );
    let out_png = sb.path("generated.png");
    daemon_json(
        &sb,
        "P-BB-09-7",
        "t09",
        "image.save",
        &json!({"image": "Generated", "path": out_png, "raw": true, "bit_depth": 8}),
    );
    let img = image::open(&out_png).unwrap().to_rgba8();
    assert_eq!((img.width(), img.height()), (2, 1), "P-BB-09-7 generated");
    assert_eq!(img.get_pixel(0, 0).0, [255, 0, 0, 255], "P-BB-09-7 generated pixel 0");
    assert_eq!(img.get_pixel(1, 0).0, [0, 255, 0, 128], "P-BB-09-7 generated pixel 1");
    // Missing image load error is clean and leaves the session responsive.
    let missing = sb.path("does_not_exist.png");
    let bad = run_blood(
        &sb,
        "t09",
        SCRIPT_LOAD_PACK,
        &[],
        &[("path", missing.to_str().unwrap())],
    );
    bad.assert_err("P-BB-09-7");
    assert_no_panic(bad.stderr.as_str(), "P-BB-09-7");
    daemon_json(&sb, "P-BB-09-7", "t09", "session.ping", &json!({}));
}

fn assert_no_panic(text: &str, prop: &str) {
    assert!(
        !text.contains("panicked at ") && !text.contains("RUST_BACKTRACE"),
        "{prop}: process panicked:\n{text}"
    );
}

// ---------------------------------------------------------------------------
// P-BB-09-8: MatGraph nodes, material slots, linked mesh, save/reload
// ---------------------------------------------------------------------------

const SCRIPT_GRAPH_AND_SLOTS: &str = r#"use baku;

priv fn say(line: str) needs { std.sys.Stdio } {
    std.sys.Stdio.write_out(std.bytes.of_str("${line}\n")) ?? ()
}

pub fn run(s: baku.Scene) needs { baku.Baku, std.sys.Stdio } fails { baku.BaError } {
    let g = s.graph("Procedural")?
    let img = s.image_from_rgba8("Tex", 2u32, 2u32, [255u8, 128u8, 64u8, 255u8, 32u8, 64u8, 128u8, 255u8, 16u8, 32u8, 64u8, 255u8, 200u8, 100u8, 50u8, 255u8], baku.ColorSpace {})?
    let noise = g.noise(4.0, 3.0, 0.6)?
    let ramp = g.color_ramp([
        baku.RampStop { pos: 0.0, color: [0.1, 0.05, 0.02, 1.0] },
        baku.RampStop { pos: 1.0, color: [0.7, 0.65, 0.6, 1.0] },
    ])?.input("fac", noise, "fac")?
    let scaled = g.math("MULTIPLY")?.input("value1", noise, "fac")?.float("value2", 0.5)?
    let mapped = g.map_range(0.0, 1.0, 0.2, 0.8, true)?.input("value", scaled, "value")?
    let bump = g.bump(0.4, 0.02)?.input("height", noise, "fac")?
    let tex = g.node("image_texture")?.image_id(img)?.uv_map("UVMap")?
    let tint = g.mix_color("MULTIPLY", 0.5)?.input("a", ramp, "color")?.input("b", tex, "color")?
    let bsdf = g.bsdf().input("base_color", tint, "result")?.input("roughness", mapped, "result")?.input("normal", bump, "normal")?
    let glow = g.emission([1.0, 0.5, 0.25], 2.0)?
    let mix = g.mix_shader(0.25)?.input("closure1", bsdf, "BSDF")?.input("closure2", glow, "emission")?
    let _ = g.surface(mix, "closure")?
    let other = s.graph("Other")?
    let other_bsdf = other.bsdf()
    let cross = try { other_bsdf.input("base_color", noise, "fac")?; 0u32 } catch { baku.BaError { status } => status.to_u32() }
    let empty: [baku.RampStop; 0] = []
    let empty_status = try { g.color_ramp(empty)?; 0u32 } catch { baku.BaError { status } => status.to_u32() }
    let bad_kind = try { g.node("no_such_node")?; 0u32 } catch { baku.BaError { status } => status.to_u32() }
    let steel = s.material("Steel", baku.pbr(0.4, 0.5, 0.6, 0.9, 0.2))?
    let paint = s.material("Paint", baku.pbr(0.8, 0.1, 0.1, 0.0, 0.4))?
    let glass = s.material("Glass", baku.pbr(0.9, 0.95, 1.0, 0.0, 0.05))?
    let proc = s.find_material("Procedural")?
    let _ = s.box("Block", 1.0, 1.0, 1.0)?.mat(proc)?
    let block = s.object("Block")?
    let _ = block.set_material_slot(0u32, steel)?
    let _ = block.set_material_slot(1u32, paint)?
    let shared = block.instance("Shared")?
    let _ = block.set_material_slot(2u32, glass)?
    let copy = block.duplicate("Copy")?
    let _ = copy.set_material_slot(0u32, glass)?
    let range = try { block.set_material_slot(9u32, glass)?; 0u32 } catch { baku.BaError { status } => status.to_u32() }
    let clear_range = try { block.clear_material_slot(7u32)?; 0u32 } catch { baku.BaError { status } => status.to_u32() }
    let _ = block.clear_material_slot(1u32)?
    let _ = copy.clear_materials()?
    let steel_c = steel.get_base_color()?
    let sr = steel_c[0]
    let sg = steel_c[1]
    let sb = steel_c[2]
    let steel_r = steel.get_roughness()?
    let steel_m = steel.get_metallic()?
    let missing = s.try_material("NoSuch")?
    let missing_none = match missing {
        .Some { value } => 0u32,
        .None => 1u32,
    }
    let mats = s.materials()?
    let mat_count = mats.len()
    say("CROSS ${cross}")
    say("EMPTY ${empty_status}")
    say("BADKIND ${bad_kind}")
    say("RANGE ${range}")
    say("CLEAR_RANGE ${clear_range}")
    say("STEEL ${sr} ${sg} ${sb} ${steel_r} ${steel_m}")
    say("MISSING ${missing_none}")
    say("MATCOUNT ${mat_count}")
    let bs = block.material_slots()?
    let block_n = bs.len().to_u32()
    say("BLOCK ${block_n}")
    let ss = shared.material_slots()?
    let shared_n = ss.len().to_u32()
    say("SHARED ${shared_n}")
    let cs = copy.material_slots()?
    let copy_n = cs.len().to_u32()
    say("COPY ${copy_n}")
    let bm = block.read_mesh()?
    let face_count = bm.face_materials.len()
    let face0 = bm.face_materials[0]
    say("FACES ${face_count} ${face0}")
    let i = 0u64
    while i < bs.len() {
        let slot = bs[i]
        match slot {
            .Some { value } => {
                let sn = value.name()?
                say("BSLOT ${i} ${sn}")
            }
            .None => say("BSLOT ${i} NONE")
        }
        i = i + 1u64
    }
    let j = 0u64
    while j < ss.len() {
        let slot = ss[j]
        match slot {
            .Some { value } => {
                let sn = value.name()?
                say("SSLOT ${j} ${sn}")
            }
            .None => say("SSLOT ${j} NONE")
        }
        j = j + 1u64
    }
    say("END")
}
"#;

const SCRIPT_OBSERVE_SLOTS: &str = r#"use baku;

priv fn say(line: str) needs { std.sys.Stdio } {
    std.sys.Stdio.write_out(std.bytes.of_str("${line}\n")) ?? ()
}

pub fn run(s: baku.Scene) needs { baku.Baku, std.sys.Stdio } fails { baku.BaError } {
    let block = s.object("Block")?
    let shared = s.object("Shared")?
    let copy = s.object("Copy")?
    let steel = s.find_material("Steel")?
    let c = steel.get_base_color()?
    let cr = c[0]
    let cg = c[1]
    let cb = c[2]
    let sr = steel.get_roughness()?
    let sm = steel.get_metallic()?
    say("STEEL ${cr} ${cg} ${cb} ${sr} ${sm}")
    let bs = block.material_slots()?
    let ss = shared.material_slots()?
    let cs = copy.material_slots()?
    let bn = bs.len().to_u32()
    let sn = ss.len().to_u32()
    let cn = cs.len().to_u32()
    say("COUNTS ${bn} ${sn} ${cn}")
    let i = 0u64
    while i < ss.len() {
        let slot = ss[i]
        match slot {
            .Some { value } => {
                let sn = value.name()?
                say("SSLOT ${i} ${sn}")
            }
            .None => say("SSLOT ${i} NONE")
        }
        i = i + 1u64
    }
    let mats = s.materials()?
    let mat_count = mats.len()
    say("MATCOUNT ${mat_count}")
    say("END")
}
"#;

/// P-BB-09-8: black-box p bb 09 8 material graph nodes and slot rules.
#[test]
fn p_bb_09_8_material_graph_nodes_and_slot_rules() {
    let sb = Sandbox::new("t09-graph").unwrap();
    let out = run_blood(&sb, "t09", SCRIPT_GRAPH_AND_SLOTS, &["--reset"], &[]);
    out.assert_ok("P-BB-09-8");
    let stdout = blood_stdout(&out, "P-BB-09-8");
    assert_eq!(parse_stdout_status(&stdout, "CROSS"), 2, "P-BB-09-8 cross-material link rejected with BA_INVALID_HANDLE");
    assert_eq!(parse_stdout_status(&stdout, "EMPTY"), 1, "P-BB-09-8 empty ramp rejected");
    assert_ne!(parse_stdout_status(&stdout, "BADKIND"), 0, "P-BB-09-8 bad node kind rejected");
    assert_ne!(parse_stdout_status(&stdout, "RANGE"), 0, "P-BB-09-8 slot index out of range rejected");
    assert_ne!(parse_stdout_status(&stdout, "CLEAR_RANGE"), 0, "P-BB-09-8 clear out of range rejected");
    assert_eq!(parse_stdout_status(&stdout, "MISSING"), 1, "P-BB-09-8 try_material None");
    assert_eq!(parse_stdout_status(&stdout, "MATCOUNT"), 5, "P-BB-09-8 materials count");
    assert_eq!(parse_stdout_status(&stdout, "BLOCK"), 3, "P-BB-09-8 block slots");
    assert_eq!(parse_stdout_status(&stdout, "SHARED"), 3, "P-BB-09-8 shared slots");
    assert_eq!(parse_stdout_status(&stdout, "COPY"), 0, "P-BB-09-8 copy cleared");
    let vals: Vec<f64> = stdout
        .lines()
        .find(|l| l.starts_with("STEEL "))
        .unwrap()
        .split_whitespace()
        .skip(1)
        .map(|s| s.parse().unwrap())
        .collect();
    close(vals[0], 0.4, 1e-4, "P-BB-09-8 steel r");
    close(vals[1], 0.5, 1e-4, "P-BB-09-8 steel g");
    close(vals[2], 0.6, 1e-4, "P-BB-09-8 steel b");
    close(vals[3], 0.2, 1e-4, "P-BB-09-8 steel roughness");
    close(vals[4], 0.9, 1e-4, "P-BB-09-8 steel metallic");
    assert!(stdout.contains("BSLOT 0 Steel"), "{stdout}");
    assert!(stdout.contains("BSLOT 1 NONE"), "{stdout}");
    assert!(stdout.contains("BSLOT 2 Glass"), "{stdout}");
    assert!(stdout.contains("SSLOT 0 Steel"), "{stdout}");
    assert!(stdout.contains("SSLOT 1 NONE"), "{stdout}");
    assert!(stdout.contains("SSLOT 2 Glass"), "{stdout}");
    assert!(stdout.lines().any(|l| l == "FACES 12 0"), "{stdout}");

    // Save and reopen preserves material slots, linked mesh slots and PBR values.
    let blend = sb.path("graph.blend");
    daemon_json(&sb, "P-BB-09-8", "t09", "session.save", &json!({"path": blend, "copy": true}));
    daemon_json(&sb, "P-BB-09-8", "t09", "session.reset", &json!({}));
    daemon_json(&sb, "P-BB-09-8", "t09", "session.open", &json!({"path": blend}));
    let reopened = run_blood(&sb, "t09", SCRIPT_OBSERVE_SLOTS, &[], &[]);
    reopened.assert_ok("P-BB-09-8");
    let reopened_stdout = blood_stdout(&reopened, "P-BB-09-8");
    assert!(reopened_stdout.lines().any(|l| l == "COUNTS 3 3 0"), "{reopened_stdout}");
    assert!(reopened_stdout.contains("SSLOT 0 Steel"), "{reopened_stdout}");
    assert!(reopened_stdout.contains("SSLOT 1 NONE"), "{reopened_stdout}");
    assert!(reopened_stdout.contains("SSLOT 2 Glass"), "{reopened_stdout}");
    // session.save omits zero-user datablocks (Procedural, Other, and cleared Paint),
    // retaining exactly the two referenced materials (Steel and Glass).
    assert_eq!(
        parse_stdout_status(&reopened_stdout, "MATCOUNT"),
        2,
        "P-BB-09-8 material count after reload: {reopened_stdout}"
    );
    let rvals: Vec<f64> = reopened_stdout
        .lines()
        .find(|l| l.starts_with("STEEL "))
        .unwrap()
        .split_whitespace()
        .skip(1)
        .map(|s| s.parse().unwrap())
        .collect();
    close(rvals[0], 0.4, 1e-4, "P-BB-09-8 reload steel r");
    close(rvals[4], 0.9, 1e-4, "P-BB-09-8 reload steel metallic");
}

const SCRIPT_PBR_SLOTS: &str = r#"use baku;

priv fn say(line: str) needs { std.sys.Stdio } {
    std.sys.Stdio.write_out(std.bytes.of_str("${line}\n")) ?? ()
}

pub fn run(s: baku.Scene) needs { baku.Baku, std.sys.Stdio } fails { baku.BaError } {
    let r = baku.arg_f32("r", 0.5)
    let g = baku.arg_f32("g", 0.5)
    let b = baku.arg_f32("b", 0.5)
    let rough = baku.arg_f32("rough", 0.5)
    let metal = baku.arg_f32("metal", 0.0)
    let count = baku.arg_u32("count", 1u32)
    let main = s.material("Main", baku.pbr(r, g, b, metal, rough))?
    let _ = s.box("Box", 1.0, 1.0, 1.0)?
    let box_obj = s.object("Box")?
    let i = 0u32
    while i < count {
        let name = "Fill${i}"
        let m = s.material(name, baku.pbr(0.2, 0.3, 0.4, 0.0, 0.5))?
        let target = if i == 0u32 { main } else { m }
        let _ = box_obj.set_material_slot(i, target)?
        i = i + 1u32
    }
    let range = try { box_obj.set_material_slot(count + 1u32, main)?; 0u32 } catch { baku.BaError { status } => status.to_u32() }
    let slots = box_obj.material_slots()?
    let slot_count = slots.len().to_u32()
    let mc = main.get_base_color()?
    let mcr = mc[0]
    let mcg = mc[1]
    let mcb = mc[2]
    let mrough = main.get_roughness()?
    let mmetal = main.get_metallic()?
    say("COUNT ${slot_count}")
    say("MAIN ${mcr} ${mcg} ${mcb} ${mrough} ${mmetal}")
    say("RANGE ${range}")
    let k = 0u64
    while k < slots.len() {
        let slot = slots[k]
        match slot {
            .Some { value } => {
                let sn = value.name()?
                say("SLOT ${k} ${sn}")
            }
            .None => say("SLOT ${k} NONE")
        }
        k = k + 1u64
    }
    say("END")
}
"#;

/// P-BB-09-8: black-box p bb 09 8 material pbr slots property.
#[test]
fn p_bb_09_8_material_pbr_slots_property() {
    let sb = Sandbox::new("t09-pbr-slots").unwrap();
    bb_property(
        "P-BB-09-8",
        6,
        gens::tuple((
            gens::u32_range(0..=4),
            gens::u32_range(0..=4),
            gens::u32_range(0..=4),
            gens::u32_range(0..=4),
            gens::u32_range(0..=4),
            gens::u32_range(1..=3),
        )),
        |_cx, (ri, gi, bi, roughi, metali, count)| {
            let shades = [0.0f32, 0.25, 0.5, 0.75, 1.0];
            let r = shades[ri as usize];
            let g = shades[gi as usize];
            let b = shades[bi as usize];
            let rough = shades[roughi as usize];
            let metal = shades[metali as usize];
            let rs = format!("{r:.2}");
            let gs = format!("{g:.2}");
            let bs = format!("{b:.2}");
            let rous = format!("{rough:.2}");
            let mets = format!("{metal:.2}");
            let count_s = count.to_string();
            let out = run_blood(
                &sb,
                "t09",
                SCRIPT_PBR_SLOTS,
                &["--reset"],
                &[
                    ("r", &rs),
                    ("g", &gs),
                    ("b", &bs),
                    ("rough", &rous),
                    ("metal", &mets),
                    ("count", &count_s),
                ],
            );
            out.assert_ok("P-BB-09-8");
            let stdout = blood_stdout(&out, "P-BB-09-8");
            assert_eq!(
                parse_stdout_status(&stdout, "COUNT"),
                count,
                "P-BB-09-8 slot count"
            );
            assert_ne!(
                parse_stdout_status(&stdout, "RANGE"),
                0,
                "P-BB-09-8 out-of-range slot rejection"
            );
            let vals: Vec<f64> = stdout
                .lines()
                .find(|l| l.starts_with("MAIN "))
                .unwrap()
                .split_whitespace()
                .skip(1)
                .map(|s| s.parse().unwrap())
                .collect();
            close(vals[0], f64::from(r), 1e-3, "P-BB-09-8 main r");
            close(vals[1], f64::from(g), 1e-3, "P-BB-09-8 main g");
            close(vals[2], f64::from(b), 1e-3, "P-BB-09-8 main b");
            close(vals[3], f64::from(rough), 1e-3, "P-BB-09-8 main roughness");
            close(vals[4], f64::from(metal), 1e-3, "P-BB-09-8 main metallic");
            assert!(
                stdout.lines().any(|l| l == "SLOT 0 Main"),
                "P-BB-09-8: slot 0 Main in\n{stdout}"
            );
            for i in 1..count {
                let want = format!("SLOT {i} Fill{i}");
                assert!(
                    stdout.lines().any(|l| l == want),
                    "P-BB-09-8: {want} in\n{stdout}"
                );
            }
        },
    )
    .check();
}

// ---------------------------------------------------------------------------
// P-BB-09-9: EXR header storage bounds and malformed EXR rejection
// ---------------------------------------------------------------------------

const SCRIPT_IMAGE_LOAD_PNG: &str = r#"use baku;

pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let path = baku.arg_str("path", "in.exr")
    let out = baku.arg_str("out", "out.png")
    let im = s.image_load(path, baku.ColorSpace { space: "Linear Rec.709", alpha: "straight" })?
    im.save_png(out)?
}
"#;

const SCRIPT_IMAGE_LOAD_ONLY: &str = r#"use baku;

pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let path = baku.arg_str("path", "in.exr")
    let im = s.image_load(path, baku.ColorSpace {})?
    let _ = im
}
"#;

/// P-BB-09-9: black-box p bb 09 9 exr truncation property.
#[test]
fn p_bb_09_9_exr_truncation_property() {
    let sb = Sandbox::new("t09-exr-trunc").unwrap();
    let valid = sb.path("valid.exr");
    write_exr32(&valid, 4, 3, |x, y| {
        (
            0.25 * x as f32 + 0.1,
            0.5 * y as f32 + 0.2,
            0.3,
            1.0,
        )
    });
    let bytes = fs::read(&valid).unwrap();
    assert!(bytes.len() > 40, "P-BB-09-9: fixture too small");
    let mut case = 0u32;
    bb_property(
        "P-BB-09-9",
        8,
        gens::usize_range(0..=(bytes.len() - 1)),
        |_cx, cut| {
            case += 1;
            let bad = sb.path(format!("trunc_{case}.exr"));
            fs::write(&bad, &bytes[..cut]).unwrap();
            let out = run_blood(
                &sb,
                "t09",
                SCRIPT_IMAGE_LOAD_ONLY,
                &[],
                &[("path", bad.to_str().unwrap())],
            );
            out.assert_err("P-BB-09-9");
            assert_no_panic(&out.stderr, "P-BB-09-9");
        },
    )
    .check();
}

/// P-BB-09-9: black-box p bb 09 9 exr storage bounds and errors.
#[test]
fn p_bb_09_9_exr_storage_bounds_and_errors() {
    let sb = Sandbox::new("t09-exr-bounds").unwrap();
    let valid = sb.path("base.exr");
    write_exr32(&valid, 4, 3, |x, y| {
        (
            0.1 * x as f32,
            0.2 * y as f32,
            0.5,
            1.0,
        )
    });
    let base = fs::read(&valid).unwrap();
    let load_to_png = |name: &str, data: &[u8], out_w: Option<u32>, out_h: Option<u32>| {
        let exr = sb.path(format!("{name}.exr"));
        fs::write(&exr, data).unwrap();
        if let (Some(w), Some(h)) = (out_w, out_h) {
            let out = sb.path(format!("{name}.png"));
            blood_ok(
                &sb,
                "P-BB-09-9",
                "t09",
                SCRIPT_IMAGE_LOAD_PNG,
                &[],
                &[
                    ("path", exr.to_str().unwrap()),
                    ("out", out.to_str().unwrap()),
                ],
            );
            let img = read_image(&out).unwrap();
            assert_eq!((img.width, img.height), (w, h), "P-BB-09-9 {name} storage dims");
        } else {
            let out = run_blood(
                &sb,
                "t09",
                SCRIPT_IMAGE_LOAD_PNG,
                &[],
                &[
                    ("path", exr.to_str().unwrap()),
                    ("out", sb.path(format!("{name}.png")).to_str().unwrap()),
                ],
            );
            out.assert_err("P-BB-09-9");
            assert_no_panic(&out.stderr, "P-BB-09-9");
            assert!(
                !sb.path(format!("{name}.png")).exists(),
                "P-BB-09-9 {name}: failed load wrote a PNG"
            );
        }
    };

    // s.image_load uses decode_image_pixels (image crate OpenEXR decoder), which
    // decodes to the EXR displayWindow (see crates/ba-core/src/blend_bridge/texture_exr.rs:2):
    // [-7,-5,40,30] -> 48x36, [0,0,0,0] -> 1x1. (Note: OIIO/Cycles uses dataWindow 4x3.)
    let mut larger = base.clone();
    assert!(patch_exr_window(&mut larger, "displayWindow", [-7, -5, 40, 30]));
    load_to_png("display_larger", &larger, Some(48), Some(36));
    let mut smaller = base.clone();
    assert!(patch_exr_window(&mut smaller, "displayWindow", [0, 0, 0, 0]));
    load_to_png("display_smaller", &smaller, Some(1), Some(1));
    // Malformed headers are rejected cleanly and the daemon remains responsive.
    let mut inverted = base.clone();
    assert!(patch_exr_window(&mut inverted, "dataWindow", [5, 5, 2, 2]));
    load_to_png("inverted", &inverted, None, None);
    let mut compression = base.clone();
    assert!(patch_exr_compression(&mut compression, 99));
    load_to_png("compression", &compression, None, None);
    for cut in [0usize, 4, 17, base.len() / 2, base.len() - 3] {
        let mut trunc = base.clone();
        trunc.truncate(cut);
        load_to_png(&format!("trunc_{cut}"), &trunc, None, None);
    }
    daemon_json(&sb, "P-BB-09-9", "t09", "session.ping", &json!({}));
}

// ---------------------------------------------------------------------------
// P-BB-09-10: rollback budget, path policy, program.run rollback and MCP tools
// ---------------------------------------------------------------------------

fn mcp_reply<'a>(values: &'a [Value], stdout: &str, id: i64) -> &'a Value {
    values
        .iter()
        .find(|v| v["id"] == id)
        .unwrap_or_else(|| panic!("P-BB-09-10: missing MCP reply {id} in {stdout}"))
}

const SCRIPT_LEAK_AND_FAIL: &str = r#"use baku;

pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let _ = s.material("Leaked", baku.pbr(0.5, 0.5, 0.5, 0.0, 0.5))?
    fail baku.BaError { status: baku.BA_ENGINE }
}
"#;

/// P-BB-09-10: black-box p bb 09 10 rollback path policy and mcp.
#[test]
fn p_bb_09_10_rollback_path_policy_and_mcp() {
    let sb = Sandbox::new("t09-code-mode").unwrap();
    let root = sb.path("project");
    fs::create_dir_all(&root).unwrap();
    let photo_px = vec![[150u8, 90, 50, 255]; 12 * 12];
    let photo = root.join("photo.png");
    write_rgba_png(&photo, 12, 12, &photo_px);
    let private = sb.path("private.png");
    let private_bytes: &[u8] = b"private-bytes-outside-root";
    fs::write(&private, private_bytes).unwrap();

    // texture.delight: destination leaf links are refused without writing through.
    {
        use std::os::unix::fs::symlink;
        let outdir = root.join("linked-out");
        fs::create_dir_all(&outdir).unwrap();
        let leaf = outdir.join("normal.png");
        symlink(&private, &leaf).unwrap();
        let failed = sb
            .ba(&[
                "texture",
                "delight",
                photo.to_str().unwrap(),
                "--out",
                outdir.to_str().unwrap(),
                "--pbr",
            ])
            .unwrap();
        failed.assert_err("P-BB-09-10");
        assert!(!outdir.join("albedo.png").exists(), "P-BB-09-10 link leaf wrote albedo");
        assert_eq!(fs::read(&private).unwrap().as_slice(), private_bytes, "P-BB-09-10 link leaf modified target");
        let dirl = root.join("dir-leaf");
        fs::create_dir_all(dirl.join("normal.png")).unwrap();
        let failed = sb
            .ba(&[
                "texture",
                "delight",
                photo.to_str().unwrap(),
                "--out",
                dirl.to_str().unwrap(),
                "--pbr",
            ])
            .unwrap();
        failed.assert_err("P-BB-09-10");
        assert!(!dirl.join("albedo.png").exists(), "P-BB-09-10 dir leaf wrote albedo");
    }

    // Session image.save rollback budget: a write replacing more bytes than the
    // rollback store may keep is journaled as unkept, so snapshot.restore reports
    // it instead of restoring the old bytes.
    daemon_json(&sb, "P-BB-09-10", "t09", "session.reset", &json!({}));
    blood_ok(&sb, "P-BB-09-10", "t09", SCRIPT_IMAGES, &[], &[]);
    let target = sb.path("rollback_budget.png");
    let old_bytes: &[u8] = b"original-bytes-that-exceed-four";
    fs::write(&target, old_bytes).unwrap();
    daemon_json(
        &sb,
        "P-BB-09-10",
        "t09",
        "snapshot.save",
        &json!({"name": "rollback_budget"}),
    );
    sb.ba_session("t09", &["config.set", "--file_rollback_max_bytes", "4"])
        .unwrap()
        .assert_ok("P-BB-09-10");
    daemon_json(
        &sb,
        "P-BB-09-10",
        "t09",
        "image.save",
        &json!({"image": "Flat", "path": target, "raw": true, "bit_depth": 8}),
    );
    assert_eq!(png_bit_depth(&target), 8, "P-BB-09-10 rollback budget wrote PNG");
    let restored = daemon_json(
        &sb,
        "P-BB-09-10",
        "t09",
        "snapshot.restore",
        &json!({"name": "rollback_budget"}),
    );
    let target_s = target.to_string_lossy().into_owned();
    let not_restored = restored["files"]["not_restored"]
        .as_array()
        .unwrap_or_else(|| panic!("P-BB-09-10 rollback budget report: {restored}"));
    let row = not_restored
        .iter()
        .find(|row| row["path"].as_str() == Some(target_s.as_str()))
        .unwrap_or_else(|| panic!("P-BB-09-10 not_restored missing target: {restored}"));
    let reason = row["reason"].as_str().unwrap_or("");
    assert!(
        reason.contains("file_rollback_max_bytes"),
        "P-BB-09-10 rollback budget reason: {restored}"
    );
    assert_eq!(
        png_bit_depth(&target),
        8,
        "P-BB-09-10 rollback budget restore changed target"
    );
    sb.ba_session("t09", &["config.set", "--file_rollback_max_bytes", "67108864"])
        .unwrap()
        .assert_ok("P-BB-09-10");
    daemon_json(
        &sb,
        "P-BB-09-10",
        "t09",
        "image.save",
        &json!({"image": "Flat", "path": target, "raw": true, "bit_depth": 8}),
    );
    assert_eq!(png_bit_depth(&target), 8, "P-BB-09-10 rollback budget retry");

    // program.run rolls back scene edits when the Blood program fails.
    blood_ok(&sb, "P-BB-09-10", "t09", SCRIPT_SHEET, &["--reset"], &[]);
    let before = daemon_json(
        &sb,
        "P-BB-09-10",
        "t09",
        "scene.inspect",
        &json!({"detail": true}),
    );
    let failed = run_blood(&sb, "t09", SCRIPT_LEAK_AND_FAIL, &[], &[]);
    failed.assert_err("P-BB-09-10");
    assert_no_panic(&failed.stderr, "P-BB-09-10");
    let after = daemon_json(
        &sb,
        "P-BB-09-10",
        "t09",
        "scene.inspect",
        &json!({"detail": true}),
    );
    assert_eq!(after, before, "P-BB-09-10 program.run did not roll back scene edits");

    // MCP compact 4-tool surface: list, describe, call texture.delight, confine read, run Blood.
    let mcp_code = "use baku;\npub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {\n    let _ = s.box(\"McpBox\", 1.0, 1.0, 1.0)?\n}\n";
    let lines = [
        json!({"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-06-18","capabilities":{},"clientInfo":{"name":"t09-test","version":"1"}}}),
        json!({"jsonrpc":"2.0","method":"notifications/initialized"}),
        json!({"jsonrpc":"2.0","id":2,"method":"tools/list","params":{}}),
        json!({"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"ba_guide","arguments":{"describe":"texture.project","full":true}}}),
        json!({"jsonrpc":"2.0","id":4,"method":"tools/call","params":{"name":"ba_call","arguments":{"command":"texture.delight","params":{"image":photo,"out":root.join("via-mcp")},"root":root}}}),
        json!({"jsonrpc":"2.0","id":5,"method":"tools/call","params":{"name":"ba_status","arguments":{"action":"image","root":root,"path":"../private.png"}}}),
        json!({"jsonrpc":"2.0","id":6,"method":"tools/call","params":{"name":"ba_run","arguments":{"blood":true,"session":"t09","code":mcp_code}}}),
    ];
    let input: String = lines.iter().map(|v| format!("{v}\n")).collect();
    let out = sb
        .ba_stdin(&["--session", "t09", "mcp"], input.as_bytes())
        .expect("spawn ba mcp");
    out.assert_ok("P-BB-09-10");
    let values: Vec<Value> = out
        .stdout
        .lines()
        .filter_map(|line| {
            let t = line.trim();
            if t.starts_with('{') {
                serde_json::from_str::<Value>(t).ok()
            } else {
                None
            }
        })
        .collect();
    let tools = mcp_reply(&values, &out.stdout, 2)["result"]["tools"]
        .as_array()
        .expect("tools list");
    let names: Vec<&str> = tools.iter().filter_map(|t| t["name"].as_str()).collect();
    for want in ["ba_run", "ba_call", "ba_guide", "ba_status"] {
        assert!(
            names.contains(&want),
            "P-BB-09-10: MCP tools {names:?} missing {want}"
        );
    }
    let guide_text = mcp_reply(&values, &out.stdout, 3)["result"]["content"][0]["text"]
        .as_str()
        .unwrap_or("");
    assert!(
        guide_text.contains("coverage.png") || guide_text.contains("ortho_width"),
        "P-BB-09-10 ba_guide describe: {guide_text}"
    );
    assert_ne!(
        mcp_reply(&values, &out.stdout, 4)["result"]["isError"],
        true,
        "P-BB-09-10 ba_call texture.delight: {}",
        mcp_reply(&values, &out.stdout, 4)
    );
    assert!(
        root.join("via-mcp/albedo.png").is_file(),
        "P-BB-09-10 MCP texture.delight output missing"
    );
    let confined = mcp_reply(&values, &out.stdout, 5);
    assert_eq!(
        confined["result"]["isError"], true,
        "P-BB-09-10 ba_status confinement: {confined}"
    );
    let confined_text = confined["result"]["content"][0]["text"]
        .as_str()
        .unwrap_or("");
    assert!(
        confined_text.contains("PERMISSION_DENIED")
            || confined_text.to_lowercase().contains("escape"),
        "P-BB-09-10 confinement text: {confined_text}"
    );
    assert_ne!(
        mcp_reply(&values, &out.stdout, 6)["result"]["isError"],
        true,
        "P-BB-09-10 ba_run Blood: {}",
        mcp_reply(&values, &out.stdout, 6)
    );
    daemon_json(
        &sb,
        "P-BB-09-10",
        "t09",
        "scene.object_inspect",
        &json!({"name": "McpBox"}),
    );
}
// ---------------------------------------------------------------------------
// P-BB-09-11 and P-BB-09-12: Cycles shader limit warnings (real worker)
// ---------------------------------------------------------------------------

fn shader_warnings(result: &Value) -> Vec<String> {
    result["warnings"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(Value::as_str)
        .filter(|w| w.contains("Cycles' shader"))
        .map(str::to_owned)
        .collect()
}

const SCRIPT_CLOSURE_MODES: &str = r#"use baku;

pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let mode = baku.arg_str("mode", "main")
    s.sky(1.0, 1.0, 1.0)?
    let _ = s.shot(baku.Shot { frame: 0u32, name: "Main", camera: baku.camera(50.0).at(0.0, 0.0, 8.0).look_at(0.0, 0.0, 0.0) })?
    s.frame(0u32)?
    if mode == "main" || mode == "fixed" {
        let clay = s.material("Plain Clay", baku.pbr(0.8, 0.8, 0.8, 0.0, 0.5))?
        let _ = s.mesh("Clay Tile", [-2.9, -1.0, 0.0, -0.9, -1.0, 0.0, -0.9, 1.0, 0.0, -2.9, 1.0, 0.0], [0u32, 1u32, 2u32, 0u32, 2u32, 3u32])?.mat(clay)?
        let g = s.graph("Layered Rust")?
        let first = g.bsdf()
        let shader = first
        let i = 1u32
        while i < 8u32 {
            let layer = g.principled()?
            let mix = g.mix_shader(0.5)?.input("closure1", shader, "BSDF")?.input("closure2", layer, "BSDF")?
            shader = mix
            i = i + 1u32
        }
        if mode == "fixed" {
            let _ = g.surface(first, "BSDF")?
        } else {
            let _ = g.surface(shader, "closure")?
        }
        let _ = s.mesh("Rust Tile", [-1.0, -1.0, 0.0, 1.0, -1.0, 0.0, 1.0, 1.0, 0.0, -1.0, 1.0, 0.0], [0u32, 1u32, 2u32, 0u32, 2u32, 3u32])?.mat(g.mat)?
        let g2 = s.graph("Two Layers")?
        let first2 = g2.bsdf()
        let shader2 = first2
        let j = 1u32
        while j < 2u32 {
            let layer = g2.principled()?
            let mix = g2.mix_shader(0.5)?.input("closure1", shader2, "BSDF")?.input("closure2", layer, "BSDF")?
            shader2 = mix
            j = j + 1u32
        }
        let _ = g2.surface(shader2, "closure")?
        let _ = s.mesh("Two Tile", [0.9, -1.0, 0.0, 2.9, -1.0, 0.0, 2.9, 1.0, 0.0, 0.9, 1.0, 0.0], [0u32, 1u32, 2u32, 0u32, 2u32, 3u32])?.mat(g2.mat)?
    } else {
        let layers = if mode == "five" { 5u32 } else { 6u32 }
        let name = if mode == "five" { "Five Layers" } else { "Six Layers" }
        let g = s.graph(name)?
        let first = g.bsdf()
        let shader = first
        let i = 1u32
        while i < layers {
            let layer = g.principled()?
            let mix = g.mix_shader(0.5)?.input("closure1", shader, "BSDF")?.input("closure2", layer, "BSDF")?
            shader = mix
            i = i + 1u32
        }
        let _ = g.surface(shader, "closure")?
        let _ = s.mesh("Limit Tile", [-1.0, -1.0, 0.0, 1.0, -1.0, 0.0, 1.0, 1.0, 0.0, -1.0, 1.0, 0.0], [0u32, 1u32, 2u32, 0u32, 2u32, 3u32])?.mat(g.mat)?
    }
}
"#;

/// P-BB-09-11: black-box p bb 09 11 shader closure limit diagnostics.
#[test]
fn p_bb_09_11_shader_closure_limit_diagnostics() {
    let Some(_worker) = require_cycles("P-BB-09-11") else {
        return;
    };
    let sb = Sandbox::new("t09-closure-limit").unwrap();
    let fix = "Fix: mix base color, roughness, and normal inputs before a single Principled BSDF instead of chaining Mix Shader / Add Shader across multiple Principled BSDF nodes.";
    let layered = format!(
        "Material 'Layered Rust' exceeds Cycles' shader closure limit (96 > 64 closures): Cycles keeps at most 64 closures at each shading point and drops the rest, so shading layers can be missing from the image. The limit is compiled into upstream Cycles' render kernels; no scene or Baku setting raises it. {fix}"
    );
    blood_ok(
        &sb,
        "P-BB-09-11",
        "t09",
        SCRIPT_CLOSURE_MODES,
        &["--reset"],
        &[("mode", "main")],
    );
    let cold_path = sb.path("closure_cold.png");
    let cold = daemon_json(
        &sb,
        "P-BB-09-11",
        "t09",
        "render.frame",
        &json!({
            "frame": 0, "path": cold_path, "width": 48, "height": 16, "samples": 1,
            "denoise": false, "engine": "CYCLES", "device": "CPU", "strict_warnings": false
        }),
    );
    let cold_warnings = shader_warnings(&cold);
    assert_eq!(cold_warnings, vec![layered.clone()], "P-BB-09-11 cold warning");
    let img = read_image(&cold_path).unwrap();
    assert_eq!((img.width, img.height), (48, 16), "P-BB-09-11 image produced");
    assert!(img.non_black_frac > 0.05, "P-BB-09-11 rendered pixels");

    // Warm worker still reports the same warning for the cached shader graph.
    let warm_path = sb.path("closure_warm.png");
    let warm = daemon_json(
        &sb,
        "P-BB-09-11",
        "t09",
        "render.frame",
        &json!({
            "frame": 0, "path": warm_path, "width": 48, "height": 16, "samples": 1,
            "denoise": false, "engine": "CYCLES", "device": "CPU", "strict_warnings": false
        }),
    );
    assert_eq!(shader_warnings(&warm), vec![layered.clone()], "P-BB-09-11 warm warning");

    // Sequence frames report the same warning once.
    let seq_dir = sb.path("closure_seq");
    fs::create_dir_all(&seq_dir).unwrap();
    let seq = daemon_json(
        &sb,
        "P-BB-09-11",
        "t09",
        "render.sequence",
        &json!({
            "out_dir": seq_dir, "frame_start": 1, "frame_end": 3, "samples": 1,
            "width": 24, "height": 8, "denoise": true, "engine": "CYCLES", "device": "CPU",
            "strict_warnings": false
        }),
    );
    assert_eq!(shader_warnings(&seq), vec![layered], "P-BB-09-11 sequence warning");

    // Fixing the graph output link prunes the chain and clears the warning.
    blood_ok(
        &sb,
        "P-BB-09-11",
        "t09",
        SCRIPT_CLOSURE_MODES,
        &["--reset"],
        &[("mode", "fixed")],
    );
    let fixed = daemon_json(
        &sb,
        "P-BB-09-11",
        "t09",
        "render.frame",
        &json!({
            "frame": 0, "path": sb.path("closure_fixed.png"), "width": 48, "height": 16,
            "samples": 1, "denoise": false, "engine": "CYCLES", "device": "CPU",
            "strict_warnings": false
        }),
    );
    assert!(shader_warnings(&fixed).is_empty(), "P-BB-09-11 fixed graph warning: {:?}", shader_warnings(&fixed));

    // Boundary: 5 layered Principled BSDFs (60 closures) fits; 6 (72 > 64) warns.
    blood_ok(
        &sb,
        "P-BB-09-11",
        "t09",
        SCRIPT_CLOSURE_MODES,
        &["--reset"],
        &[("mode", "five")],
    );
    let five = daemon_json(
        &sb,
        "P-BB-09-11",
        "t09",
        "render.frame",
        &json!({
            "frame": 0, "path": sb.path("closure_five.png"), "width": 16, "height": 8,
            "samples": 1, "denoise": false, "engine": "CYCLES", "device": "CPU",
            "strict_warnings": false
        }),
    );
    assert!(shader_warnings(&five).is_empty(), "P-BB-09-11 5 layers should fit: {:?}", shader_warnings(&five));
    blood_ok(
        &sb,
        "P-BB-09-11",
        "t09",
        SCRIPT_CLOSURE_MODES,
        &["--reset"],
        &[("mode", "six")],
    );
    let six = daemon_json(
        &sb,
        "P-BB-09-11",
        "t09",
        "render.frame",
        &json!({
            "frame": 0, "path": sb.path("closure_six.png"), "width": 16, "height": 8,
            "samples": 1, "denoise": false, "engine": "CYCLES", "device": "CPU",
            "strict_warnings": false
        }),
    );
    let six_warnings = shader_warnings(&six);
    assert_eq!(six_warnings.len(), 1, "P-BB-09-11 six layers warning: {six_warnings:?}");
    assert!(
        six_warnings[0].starts_with("Material 'Six Layers' exceeds Cycles' shader closure limit (72 > 64 closures):"),
        "P-BB-09-11 six layers exact prefix: {}",
        six_warnings[0]
    );
    assert!(six_warnings[0].contains(fix), "P-BB-09-11 six layers fix text");
}

const SCRIPT_STACK_LIMIT: &str = r#"use baku;

pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    s.sky(1.0, 1.0, 1.0)?
    let _ = s.shot(baku.Shot { frame: 0u32, name: "Main", camera: baku.camera(50.0).at(0.0, 0.0, 8.0).look_at(0.0, 0.0, 0.0) })?
    s.frame(0u32)?
    let clay = s.material("Plain Clay", baku.pbr(0.8, 0.8, 0.8, 0.0, 0.5))?
    let _ = s.mesh("Clay Tile", [-2.9, -1.0, 0.0, -0.9, -1.0, 0.0, -0.9, 1.0, 0.0, -2.9, 1.0, 0.0], [0u32, 1u32, 2u32, 0u32, 2u32, 3u32])?.mat(clay)?

    let g = s.graph("Blended Masks")?
    let src = g.node("light_falloff")?
    let values: Vec<baku.ShaderNode> = []
    let i = 0u64
    while i < 300u64 {
        let v = g.math("MULTIPLY")?.input("value1", src, "quadratic")?.float("value2", 0.001f32 + i.to_f32() * 0.00001f32)?
        values.push(v)
        i = i + 1u64
    }
    let sum = values[0]
    let i2 = 1u64
    while i2 < 300u64 {
        let next = g.math("ADD")?.input("value1", sum, "value")?.input("value2", values[i2], "value")?
        sum = next
        i2 = i2 + 1u64
    }
    let peak = values[0]
    let i3 = 1u64
    while i3 < 300u64 {
        let next = g.math("MAXIMUM")?.input("value1", peak, "value")?.input("value2", values[i3], "value")?
        peak = next
        i3 = i3 + 1u64
    }
    let bsdf_sum = g.bsdf().input("base_color", sum, "value")?
    let bsdf_peak = g.principled()?.input("base_color", peak, "value")?
    let mix = g.mix_shader(0.5)?.input("closure1", bsdf_sum, "BSDF")?.input("closure2", bsdf_peak, "BSDF")?
    let _ = g.surface(mix, "closure")?
    let _ = s.mesh("Mask Tile", [-1.0, -1.0, 0.0, 1.0, -1.0, 0.0, 1.0, 1.0, 0.0, -1.0, 1.0, 0.0], [0u32, 1u32, 2u32, 0u32, 2u32, 3u32])?.mat(g.mat)?

    let h = s.graph("Long Sum")?
    let hsrc = h.node("light_falloff")?
    let vals2: Vec<baku.ShaderNode> = []
    let j = 0u64
    while j < 300u64 {
        let v = h.math("MULTIPLY")?.input("value1", hsrc, "quadratic")?.float("value2", 0.001f32 + j.to_f32() * 0.00001f32)?
        vals2.push(v)
        j = j + 1u64
    }
    let total = vals2[0]
    let j2 = 1u64
    while j2 < 300u64 {
        let next = h.math("ADD")?.input("value1", total, "value")?.input("value2", vals2[j2], "value")?
        total = next
        j2 = j2 + 1u64
    }
    let bsdf = h.bsdf().input("base_color", total, "value")?
    let _ = h.surface(bsdf, "BSDF")?
    let _ = s.mesh("Sum Tile", [0.9, -1.0, 0.0, 2.9, -1.0, 0.0, 2.9, 1.0, 0.0, 0.9, 1.0, 0.0], [0u32, 1u32, 2u32, 0u32, 2u32, 3u32])?.mat(h.mat)?
}
"#;

/// P-BB-09-12: black-box p bb 09 12 shader stack limit diagnostics.
#[test]
fn p_bb_09_12_shader_stack_limit_diagnostics() {
    let Some(_worker) = require_cycles("P-BB-09-12") else {
        return;
    };
    let sb = Sandbox::new("t09-stack-limit").unwrap();
    blood_ok(&sb, "P-BB-09-12", "t09", SCRIPT_STACK_LIMIT, &["--reset"], &[]);
    let path = sb.path("stack_limit.png");
    let result = daemon_json(
        &sb,
        "P-BB-09-12",
        "t09",
        "render.frame",
        &json!({
            "frame": 0, "path": path, "width": 96, "height": 32, "samples": 1,
            "denoise": false, "engine": "CYCLES", "device": "CPU", "strict_warnings": false
        }),
    );
    let warnings = shader_warnings(&result);
    assert_eq!(warnings.len(), 1, "P-BB-09-12 warnings: {warnings:?}");
    let warning = &warnings[0];
    assert!(
        warning.starts_with(
            "Material 'Blended Masks' exceeds Cycles' shader stack (SVM stack > 255 slots):"
        ),
        "P-BB-09-12 exact prefix: {warning}"
    );
    assert!(warning.contains("renders the surface black"), "P-BB-09-12 explanation");
    assert!(
        warning.contains("Fix: simplify or share intermediate texture/math nodes so fewer values stay live at once (keep per-material live values under 255)."),
        "P-BB-09-12 fix text: {warning}"    );
    assert!(!warning.contains("Long Sum"), "P-BB-09-12 Long Sum must not be blamed");
    let img = read_image(&path).unwrap();
    assert_eq!((img.width, img.height), (96, 32), "P-BB-09-12 image");
    let luma_at = |x: u32| luma_f64(img.pixel(x, 16));
    let center = luma_at(48);
    let left = luma_at(16);
    let right = luma_at(80);
    assert!(center < 4.0, "P-BB-09-12 center tile must render black (luma {center})");
    assert!(left > 20.0, "P-BB-09-12 Plain Clay tile must be lit (luma {left})");
    assert!(right > 0.0, "P-BB-09-12 Long Sum tile must be lit (luma {right})");
}
// ---------------------------------------------------------------------------
// P-BB-09-14: bake.cycles mock-worker protocol, validation, publishing, cancel
// ---------------------------------------------------------------------------

const SCRIPT_BAKE_PLANE: &str = r#"use baku;

pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let m = s.material("MockMat", baku.pbr(0.8, 0.8, 0.8, 0.0, 0.5))?
    let _ = s.plane("BakePlane", 1.0, 1.0)?.mat(m)?
}
"#;

const MOCK_WORKER_SCRIPT: &str = r#"#!/bin/sh
mode="ok"
if [ -n "${BA_MOCK_MODE_FILE:-}" ] && [ -f "$BA_MOCK_MODE_FILE" ]; then
  mode=$(cat "$BA_MOCK_MODE_FILE")
fi
out=""
prev=""
for a in "$@"; do
  if [ -n "${BA_MOCK_ARGV_LOG:-}" ]; then
    printf '%s\n' "$a" >> "$BA_MOCK_ARGV_LOG"
  fi
  if [ "$prev" = "--out-exr" ] || [ "$prev" = "--out-png" ]; then
    out="$a"
  fi
  prev="$a"
done
if [ "$mode" = "fail" ]; then
  echo "mock worker exploded" >&2
  exit 3
fi
if [ "$mode" = "hang" ]; then
  if [ -n "${BA_MOCK_PID_FILE:-}" ]; then
    printf '%s' "$$" > "$BA_MOCK_PID_FILE"
  fi
  exec sleep 30
fi
src="$BA_MOCK_PNG"
case "$out" in
  *.exr) src="$BA_MOCK_EXR" ;;
esac
if [ "$mode" = "nan" ]; then
  src="$BA_MOCK_EXR_NAN"
fi
if [ -z "$out" ]; then
  echo "mock worker got no output path" >&2
  exit 4
fi
cp "$src" "$out" || exit 5
printf '{"texels":16}\n'
exit 0
"#;

fn read_argv_log(path: &Path) -> Vec<String> {
    fs::read_to_string(path)
        .unwrap_or_default()
        .lines()
        .map(str::trim)
        .filter(|line| !line.is_empty())
        .map(str::to_owned)
        .collect()
}

fn flag_value<'a>(args: &'a [String], flag: &str) -> Option<&'a str> {
    let pos = args.iter().position(|arg| arg == flag)?;
    args.get(pos + 1).map(String::as_str)
}

fn hex32(value: &str) -> bool {
    value.len() == 32 && value.chars().all(|c| c.is_ascii_hexdigit())
}

/// P-BB-09-14: black-box p bb 09 14 bake cycles mock worker and cancel.
#[test]
fn p_bb_09_14_bake_cycles_mock_worker_and_cancel() {
    let fixture = tempfile::tempdir().unwrap();
    let froot = fixture.path();
    let png = froot.join("template16.png");
    let mut p16 = Vec::new();    for y in 0..4u32 {
        for x in 0..4u32 {
            let r = (x * 65535 / 3) as u16;
            let g = (y * 65535 / 3) as u16;
            let b = ((x + y) * 65535 / 6) as u16;
            p16.push([r, g, b, 65535]);
        }
    }
    write_png16(&png, 4, 4, &p16);
    let exr = froot.join("template.exr");
    write_exr32(&exr, 4, 4, |_, _| (1.25f32, 0.5f32, 0.25f32, 1.0f32));
    let nan = froot.join("nan.exr");
    write_exr32(&nan, 4, 4, |x, _| {
        (
            if x == 0 { f32::NAN } else { 1.0f32 },
            0.5f32,
            0.25f32,
            1.0f32,
        )
    });
    let worker = froot.join("mock-worker.sh");
    fs::write(&worker, MOCK_WORKER_SCRIPT).unwrap();
    {
        use std::os::unix::fs::PermissionsExt;
        fs::set_permissions(&worker, fs::Permissions::from_mode(0o755)).unwrap();
    }
    let log = froot.join("argv.log");
    let mode_file = froot.join("mode");
    let pid_file = froot.join("worker.pid");
    fs::write(&mode_file, "ok").unwrap();
    let env = vec![
        (
            "BA_CYCLES_WORKER".to_owned(),
            worker.to_string_lossy().into_owned(),
        ),
        ("BA_MOCK_PNG".to_owned(), png.to_string_lossy().into_owned()),
        ("BA_MOCK_EXR".to_owned(), exr.to_string_lossy().into_owned()),
        (
            "BA_MOCK_EXR_NAN".to_owned(),
            nan.to_string_lossy().into_owned(),
        ),
        (
            "BA_MOCK_ARGV_LOG".to_owned(),
            log.to_string_lossy().into_owned(),
        ),
        (
            "BA_MOCK_MODE_FILE".to_owned(),
            mode_file.to_string_lossy().into_owned(),
        ),
        (
            "BA_MOCK_PID_FILE".to_owned(),
            pid_file.to_string_lossy().into_owned(),
        ),
    ];
    let sb = Sandbox::with_opts(
        "t09-bake-mock",
        SandboxOpts {
            extra_env: env,
            ..Default::default()
        },
    )
    .unwrap();
    blood_ok(&sb, "P-BB-09-14", "t09", SCRIPT_BAKE_PLANE, &["--reset"], &[]);
    let set_mode = |m: &str| fs::write(&mode_file, m).unwrap();
    let clear_log = || {
        let _ = fs::remove_file(&log);
    };
    let expected_png8 = |x: u32, y: u32, c: usize| -> u8 {
        let v = u32::from(p16[(y * 4 + x) as usize][c]);
        ((v * 255 + 32767) / 65535) as u8
    };

    // PNG8 bake: exact argv contract, rounded conversion and result schema.
    set_mode("ok");
    clear_log();
    let out_png = sb.path("mock_bake.png");
    let res = daemon_json(
        &sb,
        "P-BB-09-14",
        "t09",
        "bake.cycles",
        &json!({
            "object": "BakePlane", "path": out_png, "width": 4, "height": 4,
            "samples": 1, "margin": 2, "type": "EMIT", "format": "png8"
        }),
    );
    let args = read_argv_log(&log);
    assert_eq!(args.len(), 16, "P-BB-09-14 base argv: {args:?}");
    assert_eq!(args[0], "--scene", "P-BB-09-14 argv");
    assert!(args[1].ends_with(".bsg"), "P-BB-09-14 argv scene: {}", args[1]);
    assert_eq!(args[2], "--arena", "P-BB-09-14 argv");
    assert!(args[3].ends_with(".bin"), "P-BB-09-14 argv arena: {}", args[3]);
    assert_eq!(args[4], "--device");
    assert_eq!(args[5], "CPU");
    assert_eq!(args[6], "--bake-object");
    assert!(hex32(&args[7]), "P-BB-09-14 object hex: {}", args[7]);
    assert_eq!(args[8], "--bake-type");
    assert_eq!(args[9], "EMIT");
    assert_eq!(args[10], "--bake-margin");
    assert_eq!(args[11], "2");
    assert_eq!(args[12], "--bake-margin-type");
    assert_eq!(args[13], "ADJACENT_FACES");
    assert_eq!(args[14], "--out-png");
    assert!(args[15].ends_with(".png"), "P-BB-09-14 out arg: {}", args[15]);
    assert_eq!(res["object"], "BakePlane", "P-BB-09-14 result");
    assert_eq!(res["type"], "EMIT", "P-BB-09-14 result");
    assert_eq!(res["texels"], 16, "P-BB-09-14 result");
    assert_eq!(res["width"], 4, "P-BB-09-14 result");
    assert_eq!(res["height"], 4, "P-BB-09-14 result");
    assert_eq!(res["samples"], 1, "P-BB-09-14 result");
    assert_eq!(res["margin"], 2, "P-BB-09-14 result");
    assert_eq!(res["device"], "CPU", "P-BB-09-14 result");
    assert_eq!(res["uv"], "mesh", "P-BB-09-14 result");
    assert_eq!(
        res["bytes"].as_u64().unwrap(),
        fs::metadata(&out_png).unwrap().len(),
        "P-BB-09-14 result bytes"
    );
    let png8_img = image::open(&out_png).unwrap().to_rgba8();
    for y in 0..4 {
        for x in 0..4 {
            let got = png8_img.get_pixel(x, y).0;
            for (c, &val) in got.iter().enumerate() {
                assert_eq!(
                    val,
                    expected_png8(x, y, c),
                    "P-BB-09-14 png8 rounding ({x},{y})[{c}]"
                );
            }
        }
    }

    // NORMAL EXR bake: option ordering, EXTEND omits margin-type, swizzle, slots.
    clear_log();
    let out_exr = sb.path("mock_normal.exr");
    let res2 = daemon_json(
        &sb,
        "P-BB-09-14",
        "t09",
        "bake.cycles",
        &json!({
            "object": "BakePlane", "path": out_exr, "width": 4, "height": 4,
            "samples": 1, "margin": 1, "type": "NORMAL", "format": "exr32",
            "margin_type": "EXTEND", "pass_filter": "DIRECT,INDIRECT",
            "material_slots": [0, 1], "normal_space": "OBJECT",
            "normal_r": "POS_X", "normal_g": "NEG_Y", "normal_b": "NEG_Z"
        }),
    );
    let args2 = read_argv_log(&log);
    assert_eq!(flag_value(&args2, "--bake-type"), Some("NORMAL"), "P-BB-09-14 argv2: {args2:?}");
    assert_eq!(flag_value(&args2, "--bake-margin"), Some("1"), "P-BB-09-14 argv2");
    assert!(!args2.iter().any(|a| a == "--bake-margin-type"), "P-BB-09-14 EXTEND omits margin-type: {args2:?}");
    assert_eq!(flag_value(&args2, "--bake-pass-filter"), Some("DIRECT,INDIRECT"), "P-BB-09-14 argv2");
    assert_eq!(flag_value(&args2, "--bake-material-slots"), Some("0,1"), "P-BB-09-14 argv2");
    assert_eq!(flag_value(&args2, "--bake-normal-space"), Some("OBJECT"), "P-BB-09-14 argv2");
    assert_eq!(flag_value(&args2, "--bake-normal-swizzle"), Some("POS_X,NEG_Y,NEG_Z"), "P-BB-09-14 argv2");
    assert!(args2.iter().any(|a| a == "--out-exr"), "P-BB-09-14 argv2: {args2:?}");
    assert_eq!(res2["type"], "NORMAL", "P-BB-09-14 result2");
    let exr_info = read_exr(&out_exr).unwrap();
    assert_eq!((exr_info.width, exr_info.height), (4, 4), "P-BB-09-14 exr dims");
    close(exr_mean(&exr_info, "R"), 1.25, 1e-5, "P-BB-09-14 exr R");
    close(exr_mean(&exr_info, "G"), 0.5, 1e-5, "P-BB-09-14 exr G");
    close(exr_mean(&exr_info, "B"), 0.25, 1e-5, "P-BB-09-14 exr B");

    // image_name-only bake publishes a packed scene Image without writing a file.
    clear_log();
    let res3 = daemon_json(
        &sb,
        "P-BB-09-14",
        "t09",
        "bake.cycles",
        &json!({
            "object": "BakePlane", "image_name": "MockBaked", "width": 4, "height": 4,
            "samples": 1, "type": "COMBINED", "format": "png8"
        }),
    );
    assert_eq!(res3["image_name"], "MockBaked", "P-BB-09-14 image result");
    assert!(res3["path"].is_null() || res3.get("path").is_none(), "P-BB-09-14 no path: {res3}");
    let img_out = sb.path("mock_image.png");
    daemon_json(
        &sb,
        "P-BB-09-14",
        "t09",
        "image.save",
        &json!({"image": "MockBaked", "path": img_out, "raw": true, "bit_depth": 8}),
    );
    let image_baked = image::open(&img_out).unwrap().to_rgba8();
    for y in 0..4 {
        for x in 0..4 {
            assert_eq!(
                image_baked.get_pixel(x, y).0,
                [
                    expected_png8(x, y, 0),
                    expected_png8(x, y, 1),
                    expected_png8(x, y, 2),
                    expected_png8(x, y, 3),
                ],
                "P-BB-09-14 baked image pixel ({x},{y})"
            );
        }
    }

    // Validation errors never invoke the worker or write files.
    clear_log();
    for bad in [
        json!({"object": "BakePlane", "path": sb.path("v1.png"), "type": "BOGUS"}),
        json!({"object": "BakePlane", "path": sb.path("v2.png"), "resolution": 0}),
        json!({"object": "BakePlane"}),
        json!({"object": "BakePlane", "path": sb.path("v4.png"), "bogus": 1}),
    ] {
        let err = daemon_err(&sb, "P-BB-09-14", "t09", "bake.cycles", &bad);
        assert_eq!(err.err_code().as_deref(), Some("VALIDATION_ERROR"), "P-BB-09-14 validation: {}", err.summary());
        assert_eq!(err.code, Some(2), "P-BB-09-14 exit code");
    }
    assert!(read_argv_log(&log).is_empty(), "P-BB-09-14 worker invoked on invalid params");
    for name in ["v1.png", "v2.png", "v4.png"] {
        assert!(!sb.path(name).exists(), "P-BB-09-14 {name} written on validation error");
    }
    let gpu_path = sb.path("v_gpu.png");
    let err = daemon_err(
        &sb,
        "P-BB-09-14",
        "t09",
        "bake.cycles",
        &json!({"object": "BakePlane", "path": gpu_path, "width": 4, "height": 4, "device": "CUDA"}),
    );
    assert_eq!(err.err_code().as_deref(), Some("INVALID_STATE"), "P-BB-09-14 GPU device gate: {}", err.summary());
    assert!(err.summary().contains("needs a GPU") || err.summary().contains("GPU"), "P-BB-09-14 GPU message: {}", err.summary());
    assert!(!gpu_path.exists(), "P-BB-09-14 GPU-gated path written");
    assert!(read_argv_log(&log).is_empty(), "P-BB-09-14 GPU-gated worker invoked");

    // Worker failure modes leave no published file; a later success recovers.
    set_mode("fail");
    clear_log();
    let fail_path = sb.path("mock_fail.png");
    let err = daemon_err(
        &sb,
        "P-BB-09-14",
        "t09",
        "bake.cycles",
        &json!({"object": "BakePlane", "path": fail_path, "width": 4, "height": 4, "samples": 1}),
    );
    assert_eq!(err.err_code().as_deref(), Some("BLENDER_ERROR"), "P-BB-09-14 worker fail code");
    assert!(err.summary().contains("mock worker exploded"), "P-BB-09-14 fail tail: {}", err.summary());
    assert!(!fail_path.exists(), "P-BB-09-14 failed bake published file");
    assert!(!read_argv_log(&log).is_empty(), "P-BB-09-14 fail worker not invoked");

    set_mode("nan");
    clear_log();
    let nan_path = sb.path("mock_nan.exr");
    let err = daemon_err(
        &sb,
        "P-BB-09-14",
        "t09",
        "bake.cycles",
        &json!({"object": "BakePlane", "path": nan_path, "width": 4, "height": 4, "samples": 1, "format": "exr32"}),
    );
    assert_eq!(err.err_code().as_deref(), Some("BLENDER_ERROR"), "P-BB-09-14 NaN EXR rejected");
    assert!(!nan_path.exists(), "P-BB-09-14 NaN EXR published");

    set_mode("ok");
    clear_log();
    let wrong_path = sb.path("mock_wrong.png");
    let err = daemon_err(
        &sb,
        "P-BB-09-14",
        "t09",
        "bake.cycles",
        &json!({"object": "BakePlane", "path": wrong_path, "width": 5, "height": 4, "samples": 1, "format": "png8"}),
    );
    assert_eq!(err.err_code().as_deref(), Some("BLENDER_ERROR"), "P-BB-09-14 wrong size rejected");
    assert!(!wrong_path.exists(), "P-BB-09-14 wrong-size output published");

    clear_log();
    let recover_path = sb.path("mock_recover.png");
    daemon_json(
        &sb,
        "P-BB-09-14",
        "t09",
        "bake.cycles",
        &json!({"object": "BakePlane", "path": recover_path, "width": 4, "height": 4, "samples": 1, "format": "png8"}),
    );
    assert!(recover_path.is_file(), "P-BB-09-14 worker recovers after failures");

    // Cancellation kills the worker and leaves no output.
    set_mode("hang");
    let _ = fs::remove_file(&pid_file);
    clear_log();
    let cancel_path = sb.path("mock_cancel.png");
    let bg = sb
        .ba_json(
            "t09",
            "bake.cycles",
            &json!({
                "object": "BakePlane", "path": cancel_path, "width": 4, "height": 4,
                "samples": 1, "background": true
            }),
        )
        .unwrap();
    bg.assert_ok("P-BB-09-14");
    let bg_result = bg.result().unwrap();
    let job_id = bg_result["job_id"]
        .as_str()
        .unwrap_or_else(|| panic!("P-BB-09-14: no job_id in {bg_result}"))
        .to_owned();
    let worker_pid = wait_until_some(
        Duration::from_secs(10),
        Duration::from_millis(20),
        "mock worker pid file",
        || {
            fs::read_to_string(&pid_file)
                .ok()
                .and_then(|s| s.trim().parse::<u32>().ok())
        },
    )
    .unwrap();
    assert!(process_alive(worker_pid), "P-BB-09-14: mock worker not running");
    let cancel = sb
        .ba_json("t09", "job.cancel", &json!({"job_id": job_id}))
        .unwrap();
    cancel.assert_ok("P-BB-09-14");
    let status = wait_until_some(
        Duration::from_secs(10),
        Duration::from_millis(25),
        "cancelled bake job",
        || {
            let out = sb.ba_json("t09", "job.status", &json!({"job_id": job_id})).ok()?;
            if !out.success() {
                return None;
            }
            let value = out.result().ok()?;
            let state = value["state"].as_str()?;
            if matches!(state, "cancelled" | "failed" | "succeeded") {
                Some(value)
            } else {
                None
            }
        },
    )
    .unwrap();
    assert_eq!(status["state"], "cancelled", "P-BB-09-14 cancel state: {status}");
    let message = status["error"]["message"].as_str().unwrap_or("");
    assert!(
        message.to_lowercase().contains("cancel"),
        "P-BB-09-14 cancel error message: {status}"
    );
    wait_until(
        Duration::from_secs(5),
        Duration::from_millis(20),
        "mock worker exit after cancel",
        || !process_alive(worker_pid),
    )
    .unwrap();
    assert!(!cancel_path.exists(), "P-BB-09-14 cancelled bake wrote output");

}

// ---------------------------------------------------------------------------
// P-BB-09-15: bake.cycles real worker analytic output (CPU)
// ---------------------------------------------------------------------------

const SCRIPT_BAKE_REAL: &str = r#"use baku;

pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let emit_path = baku.arg_str("emit", "emit.exr")
    let normal_path = baku.arg_str("normal", "normal.exr")
    let glow = s.material("Glow", baku.pbr(0.1, 0.1, 0.1, 0.0, 0.5).emit(1.0, 0.5, 0.25, 1.0))?
    let emitter = s.plane("EmitPlane", 1.0, 1.0)?.mat(glow)?
    emitter.bake(baku.BakeOptions {
        kind: .Emit, width: 8u32, height: 8u32, samples: 1u32, margin: 1u32,
        format: .Exr32, path: emit_path,
    })?
    let clay = s.material("Clay", baku.pbr(0.8, 0.8, 0.8, 0.0, 0.5))?
    let normal_plane = s.plane("NormalPlane", 1.0, 1.0)?.mat(clay)?
    normal_plane.bake(baku.BakeOptions {
        kind: .Normal, width: 8u32, height: 8u32, samples: 1u32, margin: 1u32,
        format: .Exr32, path: normal_path, image_name: "FlatNormal",
    })?
}
"#;

/// P-BB-09-15: black-box p bb 09 15 bake cycles real worker analytic.
#[test]
fn p_bb_09_15_bake_cycles_real_worker_analytic() {
    let Some(_worker) = require_cycles("P-BB-09-15") else {
        return;
    };
    let sb = Sandbox::new("t09-bake-real").unwrap();
    let emit_path = sb.path("real_emit.exr");
    let normal_path = sb.path("real_normal.exr");
    blood_ok(
        &sb,
        "P-BB-09-15",
        "t09",
        SCRIPT_BAKE_REAL,
        &["--reset"],
        &[
            ("emit", emit_path.to_str().unwrap()),
            ("normal", normal_path.to_str().unwrap()),
        ],
    );
    let emit = read_exr(&emit_path).unwrap();
    assert_eq!((emit.width, emit.height), (8, 8), "P-BB-09-15 emit dims");
    close(exr_mean(&emit, "R"), 1.0, 0.1, "P-BB-09-15 emit R");
    close(exr_mean(&emit, "G"), 0.5, 0.1, "P-BB-09-15 emit G");
    close(exr_mean(&emit, "B"), 0.25, 0.1, "P-BB-09-15 emit B");
    let normal = read_exr(&normal_path).unwrap();
    assert_eq!((normal.width, normal.height), (8, 8), "P-BB-09-15 normal dims");
    close(exr_mean(&normal, "R"), 0.5, 0.1, "P-BB-09-15 normal R");
    close(exr_mean(&normal, "G"), 0.5, 0.1, "P-BB-09-15 normal G");
    close(exr_mean(&normal, "B"), 1.0, 0.1, "P-BB-09-15 normal B");
    for (name, info) in [("emit", &emit), ("normal", &normal)] {
        for (channel, stats) in &info.channels {
            assert_eq!(stats.nan_count, 0, "P-BB-09-15 {name}.{channel} NaN");
            assert_eq!(stats.inf_count, 0, "P-BB-09-15 {name}.{channel} Inf");
        }
    }
    // The named image matches the file written by the same bake.
    let copy_path = sb.path("real_normal_copy.exr");
    let saved = daemon_json(
        &sb,
        "P-BB-09-15",
        "t09",
        "image.save",
        &json!({"image": "FlatNormal", "path": copy_path, "raw": true, "bit_depth": 32}),
    );
    assert_eq!(saved["format"], "OPEN_EXR", "P-BB-09-15 image save format");
    let copy = read_exr(&copy_path).unwrap();
    assert_eq!((copy.width, copy.height), (8, 8), "P-BB-09-15 copy dims");
    for channel in ["R", "G", "B"] {
        close(
            exr_mean(&copy, channel),
            exr_mean(&normal, channel),
            1e-4,
            &format!("P-BB-09-15 copy {channel}"),
        );
        let a = exr_stats(&copy, channel);
        let b = exr_stats(&normal, channel);
        assert_eq!(a.samples.len(), b.samples.len(), "P-BB-09-15 sample count {channel}");
        for (x, y) in a.samples.iter().zip(&b.samples) {
            close(f64::from(*x), f64::from(*y), 1e-4, "P-BB-09-15 sample parity");
        }
    }
}

// ---------------------------------------------------------------------------
// P-BB-09-16: bake.clear contract, idempotence and malformed requests
// ---------------------------------------------------------------------------

const SCRIPT_SHEET: &str = r#"use baku;

pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let _ = s.box("Sheet", 1.0, 1.0, 1.0)?
}
"#;

/// P-BB-09-16: black-box p bb 09 16 bake clear contract.
#[test]
fn p_bb_09_16_bake_clear_contract() {
    let sb = Sandbox::new("t09-bake-clear").unwrap();
    blood_ok(&sb, "P-BB-09-16", "t09", SCRIPT_SHEET, &["--reset"], &[]);
    let before = daemon_json(
        &sb,
        "P-BB-09-16",
        "t09",
        "scene.inspect",
        &json!({"detail": true}),
    );
    let cleared = daemon_json(&sb, "P-BB-09-16", "t09", "bake.clear", &json!({}));
    assert_eq!(cleared["cleared_count"], 0, "P-BB-09-16 empty cleared_count");
    assert_eq!(cleared["remaining_baked_point_caches"], 0, "P-BB-09-16 remaining");
    assert_eq!(cleared["error_count"], 0, "P-BB-09-16 errors");
    assert!(cleared["caches"].as_array().unwrap().is_empty(), "P-BB-09-16 caches: {cleared}");
    assert!(cleared["errors"].as_array().unwrap().is_empty(), "P-BB-09-16 error rows");
    assert_eq!(
        cleared["types"],
        json!(["point_cache", "cloth", "softbody", "rigidbody", "particle", "geometry_nodes"]),
        "P-BB-09-16 default types"
    );
    assert!(cleared["requested_objects"].as_array().unwrap().is_empty(), "P-BB-09-16 requested");
    assert!(
        cleared["elapsed_ms"].as_f64().is_some_and(|v| v.is_finite() && v >= 0.0),
        "P-BB-09-16 elapsed_ms: {cleared}"
    );
    let again = daemon_json(
        &sb,
        "P-BB-09-16",
        "t09",
        "bake.clear",
        &json!({"all": true}),
    );
    assert_eq!(again["cleared_count"], 0, "P-BB-09-16 idempotent");
    assert!(again["caches"].as_array().unwrap().is_empty());
    let selected = daemon_json(
        &sb,
        "P-BB-09-16",
        "t09",
        "bake.clear",
        &json!({"objects": ["Sheet"], "kind": "CLOTH"}),
    );
    assert_eq!(selected["requested_objects"], json!(["Sheet"]), "P-BB-09-16 selected object");
    assert_eq!(selected["types"], json!(["cloth"]), "P-BB-09-16 selected type");
    assert_eq!(selected["cleared_count"], 0, "P-BB-09-16 selected cleared");

    let err = daemon_err(
        &sb,
        "P-BB-09-16",
        "t09",
        "bake.clear",
        &json!({"objects": ["Missing"]}),
    );
    assert_eq!(err.err_code().as_deref(), Some("NOT_FOUND"), "P-BB-09-16 missing object: {}", err.summary());
    assert_eq!(err.code, Some(3), "P-BB-09-16 NOT_FOUND exit");
    let err = daemon_err(
        &sb,
        "P-BB-09-16",
        "t09",
        "bake.clear",
        &json!({"kind": "FLUID"}),
    );
    assert_eq!(err.err_code().as_deref(), Some("INVALID_STATE"), "P-BB-09-16 fluid: {}", err.summary());
    assert_eq!(err.code, Some(5), "P-BB-09-16 INVALID_STATE exit");
    let msg = err.err_json().unwrap()["error"]["message"]
        .as_str()
        .unwrap_or("")
        .to_owned();
    assert!(msg.contains("GPU fluid sequences"), "P-BB-09-16 fluid message: {msg}");
    for bad in [
        json!({"object": "Sheet"}),
        json!({"all": "maybe"}),
        json!({"kind": "BOGUS"}),
        json!(["Sheet"]),
    ] {
        let err = daemon_err(&sb, "P-BB-09-16", "t09", "bake.clear", &bad);
        assert_eq!(
            err.err_code().as_deref(),
            Some("VALIDATION_ERROR"),
            "P-BB-09-16 malformed {bad}: {}",
            err.summary()
        );
        assert_eq!(err.code, Some(2), "P-BB-09-16 validation exit");
    }
    let after = daemon_json(
        &sb,
        "P-BB-09-16",
        "t09",
        "scene.inspect",
        &json!({"detail": true}),
    );
    assert_eq!(after, before, "P-BB-09-16 malformed bake.clear changed the scene");
}

// ---------------------------------------------------------------------------
// P-BB-09-19 and P-BB-09-21: GPU bake.maps analytic / pack / save-reload
// ---------------------------------------------------------------------------

const SCRIPT_MAP_PLANE: &str = r#"use baku;

pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let m = s.material("MapMat", baku.pbr(0.8, 0.8, 0.8, 0.0, 0.5))?
    let _ = s.plane("Low", 2.0, 2.0)?.mat(m)?
}
"#;

const SCRIPT_MAP_PACK_USE: &str = r#"use baku;

pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let m = s.find_material("MapMat")?
    let normal = match s.find_image("normal.png")? {
        .Some { value } => value,
        .None => fail baku.BaError { status: baku.BA_INVALID_HANDLE },
    }
    let curvature = match s.find_image("curvature.png")? {
        .Some { value } => value,
        .None => fail baku.BaError { status: baku.BA_INVALID_HANDLE },
    }
    let _ = m.map_image(0u32, normal, 1.0)?.map_image(2u32, curvature, 1.0)?
}
"#;

/// P-BB-09-19: black-box gpu p bb 09 19 bake maps analytic.
#[test]
#[ignore = "gpu"]
fn gpu_p_bb_09_19_bake_maps_analytic() {
    require_gpu("P-BB-09-19");
    let sb = Sandbox::new_gpu("t09-gpu-maps").unwrap();
    blood_ok(
        &sb,
        "P-BB-09-19",
        "t09",
        SCRIPT_MAP_PLANE,
        &["--reset"],
        &[],
    );
    let dir = sb.path("maps_flat");
    let dir_s = dir.to_string_lossy().into_owned();
    let params = json!({
        "low": "Low", "directory": dir_s, "resolution": 16,
        "maps": ["normal", "curvature", "ao"], "format": "png8",
        "margin_px": 2, "aa": 1, "ao_samples": 4, "ao_distance": 1.0
    });
    let result = daemon_json(&sb, "P-BB-09-19", "t09", "bake.maps", &params);
    let paths = result["paths"].as_array().unwrap();
    assert_eq!(paths.len(), 3, "P-BB-09-19 paths order: {result}");
    let names = ["normal.png", "curvature.png", "ao.png"];
    for (i, name) in names.iter().enumerate() {
        assert!(
            paths[i].as_str().unwrap().ends_with(*name),
            "P-BB-09-19 path {i}: {:?}",
            paths[i]
        );
        let img = read_image(&dir.join(*name)).unwrap();
        assert_eq!((img.width, img.height), (16, 16), "P-BB-09-19 {name} dims");
    }
    let normal = read_image(&dir.join("normal.png")).unwrap();
    let np = normal.pixel(8, 8);
    assert!(
        (i32::from(np[0]) - 128).abs() <= 8
            && (i32::from(np[1]) - 128).abs() <= 8
            && np[2] >= 240,
        "P-BB-09-19 flat tangent normal: {np:?}"
    );
    let curvature = read_image(&dir.join("curvature.png")).unwrap();
    let cp = curvature.pixel(8, 8);
    assert!(
        (i32::from(cp[0]) - 128).abs() <= 6,
        "P-BB-09-19 flat curvature: {cp:?}"
    );
    let ao = read_image(&dir.join("ao.png")).unwrap();
    let ap = ao.pixel(8, 8);
    assert!(ap[0] >= 200, "P-BB-09-19 flat AO should be bright: {ap:?}");
    let metrics = &result["metrics"];
    assert!(
        !metrics["adapter"].as_str().unwrap_or("").is_empty(),
        "P-BB-09-19 adapter: {metrics}"
    );
    let covered = metrics["covered"].as_u64().unwrap();
    assert!(covered > 0 && covered <= 256, "P-BB-09-19 covered={covered}");
    for key in ["build_ms", "gpu_ms", "padding_ms", "readback_ms"] {
        match &metrics[key] {
            Value::Number(n) => {
                let v = n.as_f64().unwrap();
                assert!(v.is_finite() && v >= 0.0, "P-BB-09-19 metrics.{key}={v}");
            }
            Value::Null => {}
            other => panic!("P-BB-09-19 metrics.{key} unexpected {other}"),
        }
    }
    let first: Vec<Vec<u8>> = names.iter().map(|n| fs::read(dir.join(*n)).unwrap()).collect();
    let second = daemon_json(&sb, "P-BB-09-19", "t09", "bake.maps", &params);
    assert_eq!(second["paths"], result["paths"], "P-BB-09-19 repeat paths");
    for (i, name) in names.iter().enumerate() {
        let bytes = fs::read(dir.join(*name)).unwrap();
        assert_eq!(bytes, first[i], "P-BB-09-19 repeat bytes {name} not deterministic");
    }
}

/// P-BB-09-21: black-box gpu p bb 09 21 bake maps pack save reload.
#[test]
#[ignore = "gpu"]
fn gpu_p_bb_09_21_bake_maps_pack_save_reload() {
    require_gpu("P-BB-09-21");
    let sb = Sandbox::new_gpu("t09-gpu-pack").unwrap();
    blood_ok(
        &sb,
        "P-BB-09-21",
        "t09",
        SCRIPT_MAP_PLANE,
        &["--reset"],
        &[],
    );
    let dir = sb.path("maps_packed");
    let dir_s = dir.to_string_lossy().into_owned();
    let result = daemon_json(
        &sb,
        "P-BB-09-21",
        "t09",
        "bake.maps",
        &json!({
            "low": "Low", "directory": dir_s, "resolution": 16,
            "maps": ["normal", "curvature"], "format": "png8",
            "margin_px": 2, "pack": true
        }),
    );
    assert_eq!(result["paths"].as_array().unwrap().len(), 2, "P-BB-09-21 paths");
    let normal_file = read_image(&dir.join("normal.png")).unwrap();
    let packed_out = sb.path("packed_normal_1.png");
    daemon_json(
        &sb,
        "P-BB-09-21",
        "t09",
        "image.save",
        &json!({"image": "normal.png", "path": packed_out, "raw": true, "bit_depth": 8}),
    );
    let packed = read_image(&packed_out).unwrap();
    assert_eq!(packed.rgba, normal_file.rgba, "P-BB-09-21 packed image matches file");

    // session.save writes only data-blocks a user or fake user holds; bind the
    // packed maps to the material so they (and their packed bytes) are saved.
    blood_ok(&sb, "P-BB-09-21", "t09", SCRIPT_MAP_PACK_USE, &[], &[]);

    let blend = sb.path("packed_maps.blend");
    daemon_json(
        &sb,
        "P-BB-09-21",
        "t09",
        "session.save",
        &json!({"path": blend, "copy": true}),
    );
    daemon_json(&sb, "P-BB-09-21", "t09", "session.reset", &json!({}));
    daemon_json(
        &sb,
        "P-BB-09-21",
        "t09",
        "session.open",
        &json!({"path": blend}),
    );
    let reloaded_out = sb.path("packed_normal_2.png");
    daemon_json(
        &sb,
        "P-BB-09-21",
        "t09",
        "image.save",
        &json!({"image": "normal.png", "path": reloaded_out, "raw": true, "bit_depth": 8}),
    );
    let reloaded = read_image(&reloaded_out).unwrap();
    assert_eq!(
        reloaded.rgba, normal_file.rgba,
        "P-BB-09-21 packed image survives save/reload"
    );

    // Invalid request fails before GPU and leaves existing map bytes untouched.
    let before = fs::read(dir.join("normal.png")).unwrap();
    let err = daemon_err(
        &sb,
        "P-BB-09-21",
        "t09",
        "bake.maps",
        &json!({
            "low": "Low", "directory": dir_s, "resolution": 16,
            "maps": ["normal", "normal"], "format": "png8"
        }),
    );
    assert_eq!(err.err_code().as_deref(), Some("VALIDATION_ERROR"), "P-BB-09-21 duplicate maps: {}", err.summary());
    assert_eq!(
        fs::read(dir.join("normal.png")).unwrap(),
        before,
        "P-BB-09-21 validation error modified existing map"
    );
    let repeat = daemon_json(
        &sb,
        "P-BB-09-21",
        "t09",
        "bake.maps",
        &json!({
            "low": "Low", "directory": dir_s, "resolution": 16,
            "maps": ["normal", "curvature"], "format": "png8",
            "margin_px": 2, "pack": false
        }),
    );
    assert_eq!(repeat["paths"].as_array().unwrap().len(), 2, "P-BB-09-21 repeat paths");
    assert_eq!(
        fs::read(dir.join("normal.png")).unwrap(),
        before,
        "P-BB-09-21 repeat bake not byte-identical"
    );
}