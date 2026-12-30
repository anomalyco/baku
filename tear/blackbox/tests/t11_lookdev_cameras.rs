#![cfg(unix)]
//! T11: look-dev, cameras, framing, spatial queries, scene.lint, image stats,
//! multi-camera shots and lighting invariants. Every test drives only the
//! external ba/ba-daemon boundary and checks results against independent
//! analytic, pixel or geometry oracles.

use ba_tear_bb::oracles::{
    ImageStats as OracleImage, image_diff as oracle_image_diff, read_blend, read_image,
    write_solid_png,
};
use ba_tear_bb::{Sandbox, bb_property, require_cycles, require_gpu};
use glam::DVec3;
use image::{Rgba, RgbaImage};
use serde_json::{Value, json};
use std::fs;
use std::path::{Path, PathBuf};
use tear_pbt::prelude::*;

// ---------------------------------------------------------------------------
// Shared helpers
// ---------------------------------------------------------------------------

fn farg(v: f32) -> String {
    format!("{v:.9}")
}

fn write_rgba_png(path: &Path, w: u32, h: u32, pixels: &[[u8; 4]]) -> PathBuf {
    assert_eq!(pixels.len(), (w * h) as usize, "pixel count");
    let mut img = RgbaImage::new(w, h);
    for (idx, px) in pixels.iter().enumerate() {
        let x = idx as u32 % w;
        let y = idx as u32 / w;
        img.put_pixel(x, y, Rgba(*px));
    }
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).unwrap();
    }
    img.save(path).unwrap();
    path.to_path_buf()
}

fn write_png(path: &Path, w: u32, h: u32, pixels: &[[u8; 4]]) -> PathBuf {
    write_rgba_png(path, w, h, pixels)
}

fn reset_scene(sb: &Sandbox, session: &str, width: u32, height: u32, prop: &str) {
    let out = sb
        .ba_json(
            session,
            "session.reset",
            &json!({"width": width, "height": height}),
        )
        .unwrap();
    out.assert_ok(prop);
}

fn blood_run(
    sb: &Sandbox,
    session: &str,
    script: &str,
    extra: &[&str],
    prop: &str,
) -> Value {
    let out = sb.run_blood(session, script, extra).unwrap();
    out.assert_ok(prop);
    out.result().unwrap()
}

fn blood_f32_args(
    sb: &Sandbox,
    session: &str,
    script: &str,
    args: &[(&str, f32)],
    prop: &str,
) -> Value {
    let owned: Vec<(&str, String)> = args.iter().map(|&(k, v)| (k, farg(v))).collect();
    let refs: Vec<(&str, &str)> = owned.iter().map(|(k, v)| (*k, v.as_str())).collect();
    let out = sb.run_blood_args(session, script, &[], &refs).unwrap();
    out.assert_ok(prop);
    out.result().unwrap()
}

fn blood_kv(
    sb: &Sandbox,
    session: &str,
    script: &str,
    args: &[(&str, String)],
    prop: &str,
) -> Value {
    let refs: Vec<(&str, &str)> = args.iter().map(|(k, v)| (*k, v.as_str())).collect();
    let out = sb.run_blood_args(session, script, &[], &refs).unwrap();
    out.assert_ok(prop);
    out.result().unwrap()
}

fn rpc(sb: &Sandbox, session: &str, cmd: &str, params: &Value, prop: &str) -> Value {
    let out = sb.ba_json(session, cmd, params).unwrap();
    out.assert_ok(prop);
    out.result().unwrap()
}

fn rpc_err(
    sb: &Sandbox,
    session: &str,
    cmd: &str,
    params: &Value,
    prop: &str,
    code: &str,
    exit: i32,
) -> Value {
    let out = sb.ba_json(session, cmd, params).unwrap();
    out.assert_exit(prop, exit);
    let got = out.err_code();
    assert_eq!(
        got.as_deref(),
        Some(code),
        "{prop}: expected error code {code}, got {got:?}\n{}",
        out.summary()
    );
    out.err_json().unwrap()
}

fn num(v: &Value) -> f64 {
    v.as_f64()
        .unwrap_or_else(|| panic!("expected a JSON number, got {v}"))
}

fn floats(v: &Value) -> Vec<f64> {
    v.as_array()
        .unwrap_or_else(|| panic!("expected a JSON array, got {v}"))
        .iter()
        .map(num)
        .collect()
}

#[track_caller]
fn assert_close(prop: &str, what: &str, actual: f64, expected: f64, tol: f64) {
    assert!(
        (actual - expected).abs() <= tol,
        "{prop}: {what} = {actual}, expected {expected} within {tol}"
    );
}

fn row<'a>(result: &'a Value, name: &str) -> &'a Value {
    result["objects"]
        .as_array()
        .unwrap_or_else(|| panic!("objects row missing in {result}"))
        .iter()
        .find(|r| r["name"] == name)
        .unwrap_or_else(|| panic!("object row '{name}' missing in {result}"))
}

// ---------------------------------------------------------------------------
// Independent pinhole projection oracle (glam look-to-rh view matrix)
// ---------------------------------------------------------------------------

struct Pinhole {
    view: glam::DMat4,
    half_x: f64,
    half_y: f64,
}

struct Projected {
    bounds: [f64; 4],
    depth: [f64; 2],
    visible_fraction: f64,
    frame_coverage: f64,
}

impl Pinhole {
    fn new(eye: [f64; 3], target: [f64; 3], lens: f64, sensor_w: f64, res: [u32; 2]) -> Self {
        let eye = DVec3::from_array(eye);
        let target = DVec3::from_array(target);
        let forward = (target - eye).normalize();
        let up = if forward.z.abs() > 0.99999 {
            DVec3::Y
        } else {
            DVec3::Z
        };
        let view = glam::DMat4::look_to_rh(eye, forward, up);
        let half_x = 0.5 * sensor_w / lens;
        let aspect = f64::from(res[1]) / f64::from(res[0]);
        let half_y = half_x * aspect;
        Self {
            view,
            half_x,
            half_y,
        }
    }

    fn frame(&self, p: DVec3) -> Option<(f64, f64, f64)> {
        let c = self.view.transform_point3(p);
        let depth = -c.z;
        if depth <= 1e-9 {
            return None;
        }
        let u = (c.x / depth + self.half_x) / (2.0 * self.half_x);
        let v = (c.y / depth + self.half_y) / (2.0 * self.half_y);
        Some((u, v, depth))
    }

    fn project(&self, corners: &[DVec3]) -> Option<Projected> {
        let mut us = Vec::new();
        let mut vs = Vec::new();
        let mut depths = Vec::new();
        for &corner in corners {
            if let Some((u, v, d)) = self.frame(corner) {
                us.push(u);
                vs.push(v);
                depths.push(d);
            }
        }
        if us.is_empty() {
            return None;
        }
        let u0 = us.iter().copied().fold(f64::INFINITY, f64::min);
        let u1 = us.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let v0 = vs.iter().copied().fold(f64::INFINITY, f64::min);
        let v1 = vs.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let d0 = depths.iter().copied().fold(f64::INFINITY, f64::min);
        let d1 = depths.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let eps = 1e-9;
        let iu = (u1.min(1.0) - u0.max(0.0)).max(0.0);
        let iv = (v1.min(1.0) - v0.max(0.0)).max(0.0);
        let w = u1 - u0;
        let h = v1 - v0;
        let visible_fraction = if w > eps && h > eps {
            iu * iv / (w * h)
        } else if w > eps {
            if v0 <= 1.0 && v1 >= 0.0 { iu / w } else { 0.0 }
        } else if h > eps {
            if u0 <= 1.0 && u1 >= 0.0 { iv / h } else { 0.0 }
        } else if u0 <= 1.0 && u1 >= 0.0 && v0 <= 1.0 && v1 >= 0.0 {
            1.0
        } else {
            0.0
        };
        let frame_coverage = iu * iv;
        Some(Projected {
            bounds: [u0, v0, u1, v1],
            depth: [d0, d1],
            visible_fraction,
            frame_coverage,
        })
    }
}

fn box_corners(center: [f64; 3], size: [f64; 3]) -> Vec<DVec3> {
    let mut out = Vec::with_capacity(8);
    for sx in [-0.5f64, 0.5] {
        for sy in [-0.5f64, 0.5] {
            for sz in [-0.5f64, 0.5] {
                out.push(DVec3::new(
                    center[0] + sx * size[0],
                    center[1] + sy * size[1],
                    center[2] + sz * size[2],
                ));
            }
        }
    }
    out
}

const CAMERA_PROJECT_SCRIPT: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let cx = baku.arg_f32("cx", 0.0)
    let cy = baku.arg_f32("cy", 0.0)
    let cz = baku.arg_f32("cz", 0.0)
    let sx = baku.arg_f32("sx", 1.0)
    let sy = baku.arg_f32("sy", 1.0)
    let sz = baku.arg_f32("sz", 1.0)
    let ex = baku.arg_f32("ex", 3.0)
    let ey = baku.arg_f32("ey", -6.0)
    let ez = baku.arg_f32("ez", 2.0)
    let tx = baku.arg_f32("tx", 0.0)
    let ty = baku.arg_f32("ty", 0.0)
    let tz = baku.arg_f32("tz", 0.0)
    let lens = baku.arg_f32("lens", 50.0)
    let _ = s.box("Box", sx, sy, sz)?.at(cx, cy, cz)?
    s.shot(baku.Shot { frame: 0u32, name: "Main", camera: baku.camera(lens).at(ex, ey, ez).look_at(tx, ty, tz) })?
    s.frame(0u32)?
}
"#;

// ---------------------------------------------------------------------------
// P-BB-11-1: image stats / diff CLI against an independent pixel oracle
// ---------------------------------------------------------------------------

struct Dist {
    min: u8,
    p10: u8,
    p50: u8,
    p90: u8,
    p99: u8,
    max: u8,
    mean: f64,
}

fn luma8(p: [u8; 4]) -> u8 {
    let v = (2126u32 * u32::from(p[0])
        + 7152u32 * u32::from(p[1])
        + 722u32 * u32::from(p[2])
        + 5000)
        / 10000;
    v as u8
}

fn distribution(values: &[u8]) -> Dist {
    let mut hist = [0u64; 256];
    let mut sum = 0u64;
    for &v in values {
        hist[v as usize] += 1;
        sum += u64::from(v);
    }
    let n = values.len() as u64;
    let mut cumulative = [0u64; 256];
    let mut seen = 0u64;
    for (i, &count) in hist.iter().enumerate() {
        seen += count;
        cumulative[i] = seen;
    }
    let rank = |p: u64| -> u8 {
        let threshold = (n * p).div_ceil(100).max(1);
        cumulative.partition_point(|&v| v < threshold) as u8
    };
    Dist {
        min: rank(0),
        p10: rank(10),
        p50: rank(50),
        p90: rank(90),
        p99: rank(99),
        max: rank(100),
        mean: sum as f64 / n as f64,
    }
}

#[derive(Default)]
struct Cov {
    pixels: u64,
    pct: f64,
    centroid: Option<[f64; 2]>,
    bbox: Option<[u32; 4]>,
}

fn coverage(points: &[(u32, u32)], total: u64) -> Cov {
    if points.is_empty() {
        return Cov::default();
    }
    let mut sx = 0u64;
    let mut sy = 0u64;
    let mut bbox = [u32::MAX, u32::MAX, 0, 0];
    for &(x, y) in points {
        sx += u64::from(x);
        sy += u64::from(y);
        bbox[0] = bbox[0].min(x);
        bbox[1] = bbox[1].min(y);
        bbox[2] = bbox[2].max(x);
        bbox[3] = bbox[3].max(y);
    }
    let k = points.len() as f64;
    Cov {
        pixels: points.len() as u64,
        pct: 100.0 * k / total as f64,
        centroid: Some([sx as f64 / k, sy as f64 / k]),
        bbox: Some(bbox),
    }
}

struct StatsOracle {
    luma: Dist,
    r: Dist,
    g: Dist,
    b: Dist,
    above: Cov,
    below: Cov,
    mask: Cov,
}

fn stats_oracle(
    pixels: &[[u8; 4]],
    w: u32,
    bounds: [u32; 4],
    above: u8,
    below: u8,
) -> StatsOracle {
    let [x0, y0, x1, y1] = bounds;
    let mut luma = Vec::new();
    let mut rs = Vec::new();
    let mut gs = Vec::new();
    let mut bs = Vec::new();
    let mut above_pts = Vec::new();
    let mut below_pts = Vec::new();
    let mut mask_pts = Vec::new();
    for y in y0..=y1 {
        for x in x0..=x1 {
            let p = pixels[(y * w + x) as usize];
            let l = luma8(p);
            luma.push(l);
            rs.push(p[0]);
            gs.push(p[1]);
            bs.push(p[2]);
            if l > above {
                above_pts.push((x, y));
            }
            if l < below {
                below_pts.push((x, y));
            }
            if p[0] >= 64 && p[1] <= 200 && p[2] >= 32 {
                mask_pts.push((x, y));
            }
        }
    }
    let total = u64::from(x1 - x0 + 1) * u64::from(y1 - y0 + 1);
    StatsOracle {
        luma: distribution(&luma),
        r: distribution(&rs),
        g: distribution(&gs),
        b: distribution(&bs),
        above: coverage(&above_pts, total),
        below: coverage(&below_pts, total),
        mask: coverage(&mask_pts, total),
    }
}

fn check_dist(prop: &str, what: &str, v: &Value, d: &Dist) {
    assert_eq!(v["min"], json!(d.min), "{prop}: {what}.min");
    assert_eq!(v["p10"], json!(d.p10), "{prop}: {what}.p10");
    assert_eq!(v["p50"], json!(d.p50), "{prop}: {what}.p50");
    assert_eq!(v["p90"], json!(d.p90), "{prop}: {what}.p90");
    assert_eq!(v["p99"], json!(d.p99), "{prop}: {what}.p99");
    assert_eq!(v["max"], json!(d.max), "{prop}: {what}.max");
    assert_close(prop, &format!("{what}.mean"), num(&v["mean"]), d.mean, 1e-9);
}

fn check_cov(prop: &str, what: &str, v: &Value, c: &Cov) {
    assert_eq!(v["pixels"], json!(c.pixels), "{prop}: {what}.pixels");
    assert_close(prop, &format!("{what}.pct"), num(&v["pct"]), c.pct, 1e-9);
    match c.centroid {
        Some([cx, cy]) => {
            let got = floats(&v["centroid"]);
            assert_eq!(got.len(), 2, "{prop}: {what}.centroid");
            assert_close(prop, &format!("{what}.centroid[0]"), got[0], cx, 1e-9);
            assert_close(prop, &format!("{what}.centroid[1]"), got[1], cy, 1e-9);
        }
        None => assert!(v["centroid"].is_null(), "{prop}: {what}.centroid null"),
    }
    match c.bbox {
        Some(b) => assert_eq!(v["bbox"], json!(b), "{prop}: {what}.bbox"),
        None => assert!(v["bbox"].is_null(), "{prop}: {what}.bbox null"),
    }
}

struct DiffOracle {
    mae: f64,
    rmse: f64,
    psnr: Option<f64>,
    max_abs: u8,
    changed: u64,
    changed_pct: f64,
    bbox: Option<[u32; 4]>,
    identical: bool,
}

fn diff_oracle(a: &[[u8; 4]], b: &[[u8; 4]], w: u32, threshold: u8) -> DiffOracle {
    let n = a.len() as u64;
    let mut sum = 0u64;
    let mut sq = 0u64;
    let mut max_abs = 0u8;
    let mut changed = 0u64;
    let mut bbox: Option<[u32; 4]> = None;
    for (idx, (pa, pb)) in a.iter().zip(b.iter()).enumerate() {
        let mut dmax = 0u8;
        for c in 0..3 {
            let d = pa[c].abs_diff(pb[c]);
            sum += u64::from(d);
            sq += u64::from(d) * u64::from(d);
            dmax = dmax.max(d);
        }
        max_abs = max_abs.max(dmax);
        if dmax > threshold {
            changed += 1;
            let x = idx as u32 % w;
            let y = idx as u32 / w;
            let entry = bbox.get_or_insert([x, y, x, y]);
            entry[0] = entry[0].min(x);
            entry[1] = entry[1].min(y);
            entry[2] = entry[2].max(x);
            entry[3] = entry[3].max(y);
        }
    }
    let samples = 3.0 * n as f64;
    let rmse = ((sq as f64) / samples).sqrt();
    DiffOracle {
        mae: sum as f64 / samples,
        rmse,
        psnr: (rmse != 0.0).then(|| 20.0 * (255.0 / rmse).log10()),
        max_abs,
        changed,
        changed_pct: 100.0 * changed as f64 / n as f64,
        bbox,
        identical: max_abs == 0,
    }
}

#[test]
fn p_bb_11_1_image_stats_and_diff_oracle() {
    let sb = Sandbox::new("t11-img").unwrap();
    bb_property(
        "P-BB-11-1",
        8,
        gens::tuple((
            gens::u32_range(4..=10),
            gens::u32_range(4..=10),
            gens::u8_range(0..=255),
            gens::u8_range(1..=120),
            gens::bool(),
            gens::u8_range(0..=250),
            gens::u32_range(0..=2),
        )),
        |_cx, (w, h, base, delta, use_box, thr, pat)| {
            let n = (w * h) as usize;
            let mut a_px = Vec::with_capacity(n);
            for idx in 0..n {
                let x = idx as u32 % w;
                let y = idx as u32 / w;
                let px = match pat {
                    0 => [
                        base.wrapping_add((x * 37 + y * 17) as u8),
                        base.wrapping_mul(3).wrapping_add((x * 11) as u8),
                        base ^ ((x * 23 + y * 5) as u8),
                        255,
                    ],
                    1 => {
                        let c = if ((x / 2) + (y / 2)).is_multiple_of(2) {
                            base
                        } else {
                            base.wrapping_add(delta)
                        };
                        [
                            c,
                            base.wrapping_add((x + y) as u8),
                            c.wrapping_sub(delta / 2),
                            ((x * 31 + y * 7) % 256) as u8,
                        ]
                    }
                    _ => [
                        base,
                        base.wrapping_add(delta),
                        base.wrapping_mul(2),
                        200,
                    ],
                };
                a_px.push(px);
            }
            let mut b_px = a_px.clone();
            for (idx, px) in b_px.iter_mut().enumerate() {
                let mixed = (idx as u32).wrapping_add(u32::from(base));
                if mixed.is_multiple_of(5) {
                    px[0] = px[0].wrapping_add(delta);
                    px[1] = px[1].wrapping_add(delta / 2);
                    px[2] = px[2].wrapping_add(delta / 3);
                }
            }
            let pa = sb.path("a.png");
            let pb = sb.path("b.png");
            write_png(&pa, w, h, &a_px);
            write_png(&pb, w, h, &b_px);
            let bounds = if use_box {
                [
                    0,
                    0,
                    (w * 3 / 4).max(1) - 1,
                    (h * 3 / 4).max(1) - 1,
                ]
            } else {
                [0, 0, w - 1, h - 1]
            };
            let below = 255 - thr;
            let expected = stats_oracle(&a_px, w, bounds, thr, below);

            let pa_s = pa.to_string_lossy().into_owned();
            let box_s = format!("{},{},{},{}", bounds[0], bounds[1], bounds[2], bounds[3]);
            let thr_s = thr.to_string();
            let below_s = below.to_string();
            let out = sb
                .ba(&[
                    "image",
                    "stats",
                    &pa_s,
                    "--box",
                    &box_s,
                    "--luma-above",
                    &thr_s,
                    "--luma-below",
                    &below_s,
                    "--mask",
                    "r>=64,g<=200,b>=32",
                ])
                .unwrap();
            out.assert_ok("P-BB-11-1");
            let v = out.result().unwrap();
            assert_eq!(v["width"], json!(w), "P-BB-11-1: width");
            assert_eq!(v["height"], json!(h), "P-BB-11-1: height");
            assert_eq!(v["space"], json!("srgb8"), "P-BB-11-1: space");
            assert_eq!(v["box"], json!(bounds), "P-BB-11-1: box");
            check_dist("P-BB-11-1", "luma", &v["luma"], &expected.luma);
            check_dist("P-BB-11-1", "r", &v["r"], &expected.r);
            check_dist("P-BB-11-1", "g", &v["g"], &expected.g);
            check_dist("P-BB-11-1", "b", &v["b"], &expected.b);
            check_cov("P-BB-11-1", "luma_above", &v["luma_above"], &expected.above);
            check_cov("P-BB-11-1", "luma_below", &v["luma_below"], &expected.below);
            check_cov("P-BB-11-1", "mask", &v["mask"], &expected.mask);

            let od = diff_oracle(&a_px, &b_px, w, thr);
            let thr_s = thr.to_string();
            let pb_s = pb.to_string_lossy().into_owned();
            let out = sb
                .ba(&["image", "diff", &pa_s, &pb_s, "--threshold", &thr_s])
                .unwrap();
            out.assert_ok("P-BB-11-1");
            let d = out.result().unwrap();
            assert_eq!(d["space"], json!("srgb8"), "P-BB-11-1: diff space");
            assert_eq!(d["a"], json!(pa_s), "P-BB-11-1: diff a");
            assert_eq!(d["b"], json!(pb_s), "P-BB-11-1: diff b");
            assert_close("P-BB-11-1", "diff mae", num(&d["mae"]), od.mae, 1e-9);
            assert_close("P-BB-11-1", "diff rmse", num(&d["rmse"]), od.rmse, 1e-9);
            assert_close(
                "P-BB-11-1",
                "diff changed_pct",
                num(&d["changed_pct"]),
                od.changed_pct,
                1e-9,
            );
            assert_eq!(d["max_abs_diff"], json!(od.max_abs), "P-BB-11-1: max_abs_diff");
            assert_eq!(d["changed_pixels"], json!(od.changed), "P-BB-11-1: changed_pixels");
            assert_eq!(d["identical"], json!(od.identical), "P-BB-11-1: identical");
            match od.bbox {
                Some(b) => assert_eq!(d["changed_bbox"], json!(b), "P-BB-11-1: changed_bbox"),
                None => assert!(d["changed_bbox"].is_null(), "P-BB-11-1: changed_bbox null"),
            }
            match od.psnr {
                Some(p) => assert_close("P-BB-11-1", "psnr_db", num(&d["psnr_db"]), p, 1e-9),
                None => assert!(d["psnr_db"].is_null(), "P-BB-11-1: psnr_db null"),
            }

            let out = sb
                .ba(&["image", "diff", &pb_s, &pa_s, "--threshold", &thr_s])
                .unwrap();
            out.assert_ok("P-BB-11-1");
            let r = out.result().unwrap();
            assert_eq!(r["a"], json!(pb_s), "P-BB-11-1: reversed a");
            assert_eq!(r["b"], json!(pa_s), "P-BB-11-1: reversed b");
            assert_eq!(r["max_abs_diff"], json!(od.max_abs), "P-BB-11-1: reversed max");
            assert_close("P-BB-11-1", "reversed mae", num(&r["mae"]), od.mae, 1e-9);
            assert_close("P-BB-11-1", "reversed rmse", num(&r["rmse"]), od.rmse, 1e-9);
        },
    )
    .check();
}

// ---------------------------------------------------------------------------
// P-BB-11-2: Blood vision helpers vs oracles::read_image / image_diff
// ---------------------------------------------------------------------------

fn blood_diff_expected(a: &OracleImage, b: &OracleImage) -> (f64, f64, f64, f64, f64, [u32; 4]) {
    let mut sum = 0u64;
    let mut sq = 0u64;
    let mut max_d = 0u8;
    let mut changed = 0u64;
    let mut bounds = [a.width, a.height, 0, 0];
    for (idx, (pa, pb)) in a
        .rgba
        .as_chunks::<4>()
        .0
        .iter()
        .zip(b.rgba.as_chunks::<4>().0.iter())
        .enumerate()
    {
        let mut dmax = 0u8;
        for c in 0..3 {
            let d = pa[c].abs_diff(pb[c]);
            sum += u64::from(d);
            sq += u64::from(d) * u64::from(d);
            dmax = dmax.max(d);
        }
        if dmax > 0 {
            changed += 1;
            let x = idx as u32 % a.width;
            let y = idx as u32 / a.width;
            bounds = [
                bounds[0].min(x),
                bounds[1].min(y),
                bounds[2].max(x),
                bounds[3].max(y),
            ];
        }
        max_d = max_d.max(dmax);
    }
    let pixels = f64::from(a.width) * f64::from(a.height);
    let n = pixels * 3.0;
    let mse = sq as f64 / (n * 255.0 * 255.0);
    let psnr = -10.0 * mse.log10();
    (
        100.0 * changed as f64 / pixels,
        sum as f64 / (n * 255.0),
        f64::from(max_d) / 255.0,
        mse,
        psnr,
        bounds,
    )
}

#[test]
fn p_bb_11_2_blood_vision_helpers_against_oracles() {
    let sb = Sandbox::new("t11-vision").unwrap();
    let w = 16u32;
    let h = 12u32;
    let mut a_px = Vec::with_capacity((w * h) as usize);
    for y in 0..h {
        for x in 0..w {
            let c = if ((x / 4) + (y / 4)).is_multiple_of(2) {
                [200, 30, 40, 255]
            } else {
                [20, 180, 220, 255]
            };
            a_px.push(c);
        }
    }
    let mut b_px = a_px.clone();
    let changes: [(u32, u32, [u8; 4]); 3] = [
        (2, 1, [240, 60, 80, 255]),
        (7, 5, [30, 190, 250, 255]),
        (13, 10, [220, 30, 190, 255]),
    ];
    for (x, y, px) in changes {
        b_px[(y * w + x) as usize] = px;
    }
    let pa = write_png(&sb.path("a.png"), w, h, &a_px);
    let pb = write_png(&sb.path("b.png"), w, h, &b_px);
    let solid = write_png(&sb.path("solid.png"), 8, 6, &[[50, 60, 70, 255]; 48]);
    let clear = write_solid_png(&sb.path("clear.png"), 4, 4, [255, 0, 0, 0])
        .map(|()| sb.path("clear.png"))
        .unwrap();

    let oa = read_image(&pa).unwrap();
    let ob = read_image(&pb).unwrap();
    let od = oracle_image_diff(&oa, &ob).unwrap();
    assert_eq!(od.max_err, 210, "P-BB-11-2: oracle max_err");
    assert_eq!(od.changed_frac, 3.0 / 192.0, "P-BB-11-2: oracle changed_frac");

    let mut luma_vals = Vec::new();
    for p in oa.rgba.as_chunks::<4>().0 {
        luma_vals.push(0.2126 * f64::from(p[0]) + 0.7152 * f64::from(p[1]) + 0.0722 * f64::from(p[2]));
    }
    let mean = luma_vals.iter().sum::<f64>() / luma_vals.len() as f64;
    let var = luma_vals.iter().map(|l| l * l).sum::<f64>() / luma_vals.len() as f64 - mean * mean;
    let std = var.sqrt();
    let min_l = luma_vals.iter().copied().fold(f64::INFINITY, f64::min);
    let max_l = luma_vals.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let (pct, mae, max_abs, mse, psnr, bbox) = blood_diff_expected(&oa, &ob);

    let heat = sb.path("heat.png");
    let heat2 = sb.path("heat2.png");
    let template = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let st = baku.image_stats("__A__")?
    assert st.width == 16u32 && st.height == 12u32
    assert st.mean_luma > __MEAN_LO__ && st.mean_luma < __MEAN_HI__
    assert st.min_luma > __MIN_LO__ && st.min_luma < __MIN_HI__
    assert st.max_luma > __MAX_LO__ && st.max_luma < __MAX_HI__
    assert st.std_luma > __STD_LO__ && st.std_luma < __STD_HI__
    assert st.clipped_pct == 0.0
    assert st.is_blank == 0u32
    let flat = baku.image_stats("__SOLID__")?
    assert flat.is_blank == 1u32
    assert flat.mean_luma > __FLAT_LO__ && flat.mean_luma < __FLAT_HI__
    let clear = baku.image_stats("__CLEAR__")?
    assert clear.is_blank == 1u32 && clear.mean_luma == 0.0
    let d = baku.image_diff("__A__", "__B__", "__HEAT__")?
    assert d.changed_pct > __PCT_LO__ && d.changed_pct < __PCT_HI__
    assert d.mean_abs_diff > __MAE_LO__ && d.mean_abs_diff < __MAE_HI__
    assert d.max_abs_diff > __MAXD_LO__ && d.max_abs_diff < __MAXD_HI__
    assert d.mse > __MSE_LO__ && d.mse < __MSE_HI__
    assert d.psnr_db > __PSNR_LO__ && d.psnr_db < __PSNR_HI__
    assert d.bbox_2d[0] == __BX0__u32 && d.bbox_2d[1] == __BY0__u32 && d.bbox_2d[2] == __BX1__u32 && d.bbox_2d[3] == __BY3__u32
    assert d.has_2d == 1u32 && d.has_3d == 0u32
    assert d.ssim > -1.0 && d.ssim < 1.0
    let same = baku.image_diff("__A__", "__A__", "__HEAT2__")?
    assert same.has_2d == 0u32 && same.changed_pct == 0.0 && same.mse == 0.0 && same.ssim > 0.9999
    let cam = baku.camera(50.0).at(0.0, -6.0, 0.0).look_at(0.0, 0.0, 0.0)
    let f = baku.Film { width: 640u32, height: 360u32 }
    let p0 = cam.project(f, [0.0, 0.0, 0.0])?
    assert p0[0] > 319.9 && p0[0] < 320.1 && p0[1] > 179.9 && p0[1] < 180.1
    let p = cam.project(f, [1.0, 0.0, 0.0])?
    assert p[0] > 467.9 && p[0] < 468.4 && p[1] > 179.5 && p[1] < 180.5
    assert p[2] > 5.99 && p[2] < 6.01
    let q = cam.unproject(f, [p[0], p[1], p[2]])?
    assert q[0] > 0.95 && q[0] < 1.05 && q[1] > -0.05 && q[1] < 0.05 && q[2] > -0.05 && q[2] < 0.05
}
"#;
    let mut script = template.to_owned();
    let mean_b = mean / 255.0;
    let std_b = std / 255.0;
    let min_b = min_l / 255.0;
    let max_b = max_l / 255.0;
    let flat_b = (0.2126 * 50.0 + 0.7152 * 60.0 + 0.0722 * 70.0) / 255.0;
    let replace = [
        ("__A__", pa.to_string_lossy().into_owned()),
        ("__B__", pb.to_string_lossy().into_owned()),
        ("__SOLID__", solid.to_string_lossy().into_owned()),
        ("__CLEAR__", clear.to_string_lossy().into_owned()),
        ("__HEAT__", heat.to_string_lossy().into_owned()),
        ("__HEAT2__", heat2.to_string_lossy().into_owned()),
        ("__MEAN_LO__", format!("{:.7}", mean_b - 0.0005)),
        ("__MEAN_HI__", format!("{:.7}", mean_b + 0.0005)),
        ("__MIN_LO__", format!("{:.7}", min_b - 0.0005)),
        ("__MIN_HI__", format!("{:.7}", min_b + 0.0005)),
        ("__MAX_LO__", format!("{:.7}", max_b - 0.0005)),
        ("__MAX_HI__", format!("{:.7}", max_b + 0.0005)),
        ("__STD_LO__", format!("{:.7}", std_b - 0.0005)),
        ("__STD_HI__", format!("{:.7}", std_b + 0.0005)),
        ("__FLAT_LO__", format!("{:.7}", flat_b - 0.0005)),
        ("__FLAT_HI__", format!("{:.7}", flat_b + 0.0005)),
        ("__PCT_LO__", format!("{:.7}", pct - 0.0001)),
        ("__PCT_HI__", format!("{:.7}", pct + 0.0001)),
        ("__MAE_LO__", format!("{:.9}", mae - 0.00001)),
        ("__MAE_HI__", format!("{:.9}", mae + 0.00001)),
        ("__MAXD_LO__", format!("{:.9}", max_abs - 0.00001)),
        ("__MAXD_HI__", format!("{:.9}", max_abs + 0.00001)),
        ("__MSE_LO__", format!("{:.9}", mse - 0.00001)),
        ("__MSE_HI__", format!("{:.9}", mse + 0.00001)),
        ("__PSNR_LO__", format!("{:.6}", psnr - 0.01)),
        ("__PSNR_HI__", format!("{:.6}", psnr + 0.01)),
        ("__BX0__", bbox[0].to_string()),
        ("__BY0__", bbox[1].to_string()),
        ("__BX1__", bbox[2].to_string()),
        ("__BY3__", bbox[3].to_string()),
    ];
    for (key, value) in replace {
        script = script.replace(key, &value);
    }
    blood_run(&sb, "t11-vision", &script, &[], "P-BB-11-2");
    let hi = read_image(&heat).unwrap();
    assert_eq!((hi.width, hi.height), (w, h), "P-BB-11-2: heatmap dims");
    assert!(hi.distinct_colors > 1, "P-BB-11-2: heatmap has gradient");
    assert_eq!(hi.mean_alpha, 255.0, "P-BB-11-2: heatmap opaque");
    let same_heat = read_image(&heat2).unwrap();
    assert_eq!((same_heat.width, same_heat.height), (w, h));
}

// ---------------------------------------------------------------------------
// P-BB-11-3: camera.project pinhole projection vs independent glam oracle
// ---------------------------------------------------------------------------

#[test]
fn p_bb_11_3_camera_project_pinhole_oracle() {
    let sb = Sandbox::new("t11-proj").unwrap();
    let session = "t11-proj";
    bb_property(
        "P-BB-11-3",
        8,
        gens::tuple((
            gens::f32_range(-4.0..=4.0),
            gens::f32_range(-8.0..=-5.0),
            gens::f32_range(0.5..=3.0),
            gens::f32_range(25.0..=75.0),
            gens::f32_range(0.5..=2.5),
            gens::f32_range(-1.2..=1.2),
            gens::bool(),
        )),
        |_cx, (ex_raw, ey_raw, ez_raw, lens_raw, size_raw, cx_raw, behind)| {
            let ex = ex_raw;
            let ey = ey_raw;
            let ez = ez_raw;
            let lens = lens_raw;
            let size = size_raw;
            let (cx, cy, cz) = if behind {
                let eye = DVec3::new(f64::from(ex), f64::from(ey), f64::from(ez));
                let fwd = (-eye).normalize();
                let center = eye - fwd * 4.0;
                (center.x as f32, center.y as f32, center.z as f32)
            } else {
                (cx_raw, 0.0f32, 0.0f32)
            };
            reset_scene(&sb, session, 640, 360, "P-BB-11-3");
            blood_f32_args(
                &sb,
                session,
                CAMERA_PROJECT_SCRIPT,
                &[
                    ("cx", cx),
                    ("cy", cy),
                    ("cz", cz),
                    ("sx", size),
                    ("sy", size),
                    ("sz", size),
                    ("ex", ex),
                    ("ey", ey),
                    ("ez", ez),
                    ("tx", 0.0),
                    ("ty", 0.0),
                    ("tz", 0.0),
                    ("lens", lens),
                ],
                "P-BB-11-3",
            );
            let out = rpc(
                &sb,
                session,
                "camera.project",
                &json!({"objects": ["Box"]}),
                "P-BB-11-3",
            );
            assert_eq!(out["resolution"], json!([640, 360]), "P-BB-11-3: resolution");
            assert_eq!(out["frame_count"], json!(1), "P-BB-11-3: frame_count");
            let r = row(&out, "Box");
            assert_eq!(r["source"], json!("bounds"), "P-BB-11-3: source");
            assert_eq!(r["type"], json!("MESH"), "P-BB-11-3: type");
            let eye = [f64::from(ex), f64::from(ey), f64::from(ez)];
            let center = [f64::from(cx), f64::from(cy), f64::from(cz)];
            let sz = [f64::from(size); 3];
            let corners = box_corners(center, sz);
            let cam = Pinhole::new(eye, [0.0, 0.0, 0.0], f64::from(lens), 36.0, [640, 360]);
            let expected = cam.project(&corners);
            match expected {
                None => {
                    assert_eq!(r["behind_camera"], json!(true), "P-BB-11-3: behind_camera");
                    assert!(r["bounds"].is_null(), "P-BB-11-3: behind bounds null");
                    assert!(r["pixels"].is_null(), "P-BB-11-3: behind pixels null");
                    assert!(r["depth"].is_null(), "P-BB-11-3: behind depth null");
                    assert_eq!(r["in_frame"], json!(false), "P-BB-11-3: behind in_frame");
                    assert_eq!(r["visible_fraction"], json!(0.0));
                    assert_eq!(r["frame_coverage"], json!(0.0));
                    assert_eq!(r["cropped"], json!([]));
                    assert_eq!(r["clipped"], json!([]));
                }
                Some(p) => {
                    assert_eq!(r["behind_camera"], json!(false), "P-BB-11-3: in front");
                    let b = floats(&r["bounds"]);
                    assert_eq!(b.len(), 4);
                    for (i, expected_b) in p.bounds.iter().enumerate() {
                        assert_close("P-BB-11-3", &format!("bounds[{i}]"), b[i], *expected_b, 2e-3);
                    }
                    let px = floats(&r["pixels"]);
                    assert_close("P-BB-11-3", "pixels[0]", px[0], p.bounds[0] * 640.0, 0.05);
                    assert_close("P-BB-11-3", "pixels[1]", px[1], (1.0 - p.bounds[3]) * 360.0, 0.05);
                    assert_close("P-BB-11-3", "pixels[2]", px[2], p.bounds[2] * 640.0, 0.05);
                    assert_close("P-BB-11-3", "pixels[3]", px[3], (1.0 - p.bounds[1]) * 360.0, 0.05);
                    let depth = floats(&r["depth"]);
                    assert_close("P-BB-11-3", "depth[0]", depth[0], p.depth[0], 2e-3);
                    assert_close("P-BB-11-3", "depth[1]", depth[1], p.depth[1], 2e-3);
                    let dist_expected =
                        (DVec3::from_array(center) - DVec3::from_array(eye)).length();
                    assert_close("P-BB-11-3", "distance", num(&r["distance"]), dist_expected, 2e-3);
                    assert_close(
                        "P-BB-11-3",
                        "visible_fraction",
                        num(&r["visible_fraction"]),
                        p.visible_fraction,
                        2e-3,
                    );
                    assert_close(
                        "P-BB-11-3",
                        "frame_coverage",
                        num(&r["frame_coverage"]),
                        p.frame_coverage,
                        2e-3,
                    );
                    let in_frame = p.visible_fraction > 0.0;
                    assert_eq!(r["in_frame"], json!(in_frame), "P-BB-11-3: in_frame");
                    let cropped: Vec<&str> = r["cropped"]
                        .as_array()
                        .unwrap()
                        .iter()
                        .filter_map(Value::as_str)
                        .collect();
                    let [u0, v0, u1, v1] = p.bounds;
                    if u0 < -1e-3 {
                        assert!(cropped.contains(&"left"), "P-BB-11-3: left crop");
                    }
                    if u0 > 1e-3 {
                        assert!(!cropped.contains(&"left"), "P-BB-11-3: no left crop");
                    }
                    if u1 > 1.0 + 1e-3 {
                        assert!(cropped.contains(&"right"), "P-BB-11-3: right crop");
                    }
                    if u1 < 1.0 - 1e-3 {
                        assert!(!cropped.contains(&"right"), "P-BB-11-3: no right crop");
                    }
                    if v0 < -1e-3 {
                        assert!(cropped.contains(&"bottom"), "P-BB-11-3: bottom crop");
                    }
                    if v0 > 1e-3 {
                        assert!(!cropped.contains(&"bottom"), "P-BB-11-3: no bottom crop");
                    }
                    if v1 > 1.0 + 1e-3 {
                        assert!(cropped.contains(&"top"), "P-BB-11-3: top crop");
                    }
                    if v1 < 1.0 - 1e-3 {
                        assert!(!cropped.contains(&"top"), "P-BB-11-3: no top crop");
                    }
                }
            }
        },
    )
    .check();
}

// ---------------------------------------------------------------------------
// P-BB-11-4: camera.project occlusion, markers, active camera, near plane, errors
// ---------------------------------------------------------------------------

#[test]
fn p_bb_11_4_camera_project_occlusion_markers_and_errors() {
    let sb = Sandbox::new("t11-proj-det").unwrap();
    let session = "t11-proj-det";
    reset_scene(&sb, session, 320, 180, "P-BB-11-4");
    let script = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let _ = s.box("Front", 2.0, 2.0, 2.0)?.at(0.0, 0.0, 0.0)?
    let _ = s.box("Back", 2.0, 2.0, 2.0)?.at(0.0, 2.0, 0.0)?
    let _ = s.box("Side", 2.0, 2.0, 2.0)?.at(5.0, 0.0, 0.0)?
    s.shot(baku.Shot { frame: 0u32, name: "Main", camera: baku.camera(50.0).at(0.0, -6.0, 0.0).look_at(0.0, 0.0, 0.0) })?
    s.frame(0u32)?
}
"#;
    blood_run(&sb, session, script, &[], "P-BB-11-4");

    // CPU occlusion buffer: Front completely hides Back; Side is off-frame.
    let occ = rpc(
        &sb,
        session,
        "camera.project",
        &json!({"objects": ["Front", "Back"], "occlusion": true, "occlusion_resolution": 128}),
        "P-BB-11-4",
    );
    assert_eq!(
        occ["occlusion_buffer"],
        json!([128, 72]),
        "P-BB-11-4: occlusion buffer size"
    );
    let front = row(&occ, "Front");
    let back = row(&occ, "Back");
    let front_occ = &front["occlusion"];
    let back_occ = &back["occlusion"];
    assert_close(
        "P-BB-11-4",
        "front unoccluded_fraction",
        num(&front_occ["unoccluded_fraction"]),
        1.0,
        0.05,
    );
    assert!(
        front_occ["occluders"].as_array().unwrap().is_empty(),
        "P-BB-11-4: nothing occludes Front: {front_occ}"
    );
    let back_unocc = num(&back_occ["unoccluded_fraction"]);
    assert!(
        back_unocc < 0.1,
        "P-BB-11-4: Front must occlude Back, unoccluded_fraction={back_unocc}"
    );
    let occluders = back_occ["occluders"].as_array().unwrap();
    assert!(!occluders.is_empty(), "P-BB-11-4: Back occluders missing");
    assert_eq!(
        occluders[0]["name"],
        json!("Front"),
        "P-BB-11-4: first occluder"
    );
    assert!(
        num(&occluders[0]["fraction"]) > 0.8,
        "P-BB-11-4: Front occlusion fraction {occluders:?}"
    );
    assert!(
        num(&back_occ["pixels"]) > 0.0,
        "P-BB-11-4: Back covers occlusion pixels"
    );

    let no_occ = rpc(
        &sb,
        session,
        "camera.project",
        &json!({"objects": ["Back"]}),
        "P-BB-11-4",
    );
    assert!(row(&no_occ, "Back").get("occlusion").is_none());

    // Listing: candidates/visible_count/limit/min_coverage.
    let listed = rpc(&sb, session, "camera.project", &json!({}), "P-BB-11-4");
    assert_eq!(listed["candidates"], json!(3), "P-BB-11-4: candidates");
    assert_eq!(listed["visible_count"], json!(2), "P-BB-11-4: visible_count");
    let names: Vec<&str> = listed["objects"]
        .as_array()
        .unwrap()
        .iter()
        .map(|r| r["name"].as_str().unwrap())
        .collect();
    assert_eq!(names, vec!["Front", "Back"], "P-BB-11-4: coverage order");
    let limited = rpc(
        &sb,
        session,
        "camera.project",
        &json!({"limit": 1}),
        "P-BB-11-4",
    );
    assert_eq!(limited["objects"].as_array().unwrap().len(), 1);
    assert_eq!(limited["visible_count"], json!(2));
    let filtered = rpc(
        &sb,
        session,
        "camera.project",
        &json!({"min_coverage": 0.3}),
        "P-BB-11-4",
    );
    let kept: Vec<&str> = filtered["objects"]
        .as_array()
        .unwrap()
        .iter()
        .map(|r| r["name"].as_str().unwrap())
        .collect();
    assert_eq!(kept, vec!["Front"], "P-BB-11-4: min_coverage filter");

    // Near-plane crossing, behind camera, marker camera range.
    reset_scene(&sb, session, 320, 180, "P-BB-11-4");
    let script = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let _ = s.box("Straddle", 2.0, 2.0, 2.0)?.at(0.0, -7.7, 0.0)?
    let _ = s.box("Behind", 2.0, 2.0, 2.0)?.at(0.0, -10.0, 0.0)?
    let _ = s.box("Target", 1.0, 1.0, 1.0)?.at(0.0, 0.0, 0.0)?
    s.shot(baku.Shot { frame: 1u32, name: "Wide", camera: baku.camera(35.0).at(0.0, -8.0, 0.0).look_at(0.0, 0.0, 0.0) })?
    s.shot(baku.Shot { frame: 5u32, name: "Close", camera: baku.camera(55.0).at(0.0, -4.0, 0.0).look_at(0.0, 0.0, 0.0) })?
    s.frame(1u32)?
}
"#;
    blood_run(&sb, session, script, &[], "P-BB-11-4");
    let straddle = rpc(
        &sb,
        session,
        "camera.project",
        &json!({"objects": ["Straddle"], "frame": 1}),
        "P-BB-11-4",
    );
    let sr = row(&straddle, "Straddle");
    assert_eq!(sr["clipped"], json!(["near"]), "P-BB-11-4: near clip");
    assert!(sr.get("note").is_some(), "P-BB-11-4: near-plane note");
    assert_eq!(sr["behind_camera"], json!(false), "P-BB-11-4: straddle not behind");
    let sb_bounds = floats(&sr["bounds"]);
    assert!(
        sb_bounds.iter().all(|x| x.is_finite()) && sb_bounds[0] < -1.0 && sb_bounds[2] > 2.0,
        "P-BB-11-4: finite unbounded straddle bounds {sb_bounds:?}"
    );
    let sb_px = floats(&sr["pixels"]);
    assert!(sb_px.iter().all(|x| x.is_finite()), "P-BB-11-4: finite pixels");
    let vis = num(&sr["visible_fraction"]);
    assert!(vis > 0.0 && vis < 0.5, "P-BB-11-4: angular visible_fraction {vis}");
    let sr_depth = floats(&sr["depth"]);
    assert_close("P-BB-11-4", "straddle near depth", sr_depth[0], 0.1, 0.02);

    let behind = rpc(
        &sb,
        session,
        "camera.project",
        &json!({"objects": ["Behind"], "frame": 1}),
        "P-BB-11-4",
    );
    let br = row(&behind, "Behind");
    assert_eq!(br["behind_camera"], json!(true), "P-BB-11-4: behind");
    assert!(br["bounds"].is_null());
    assert!(br["pixels"].is_null());
    assert!(br["depth"].is_null());
    assert_eq!(br["in_frame"], json!(false));
    assert_eq!(br["visible_fraction"], json!(0.0));
    assert_eq!(br["frame_coverage"], json!(0.0));
    assert_close("P-BB-11-4", "behind distance", num(&br["distance"]), 2.0, 1e-4);

    let range = rpc(
        &sb,
        session,
        "camera.project",
        &json!({"objects": ["Target"], "frame_start": 1, "frame_end": 8, "per_frame": true}),
        "P-BB-11-4",
    );
    assert_eq!(range["frame_count"], json!(8), "P-BB-11-4: range count");
    let cameras = range["cameras"].as_array().unwrap();
    assert_eq!(cameras.len(), 2, "P-BB-11-4: marker camera segments");
    assert_eq!(cameras[0]["camera"], json!("Camera"));
    assert_eq!(cameras[0]["frame_start"], json!(1));
    assert_eq!(cameras[0]["frame_end"], json!(4));
    assert_eq!(cameras[1]["camera"], json!("Close"));
    assert_eq!(cameras[1]["frame_start"], json!(5));
    assert_eq!(cameras[1]["frame_end"], json!(8));
    let per_frame = range["per_frame"].as_array().unwrap();
    assert_eq!(per_frame.len(), 8, "P-BB-11-4: per_frame length");
    assert_eq!(per_frame[0]["frame"], json!(1));
    assert_eq!(per_frame[0]["camera"], json!("Camera"));
    assert_eq!(per_frame[3]["camera"], json!("Camera"));
    assert_eq!(per_frame[4]["camera"], json!("Close"));
    assert_eq!(per_frame[7]["camera"], json!("Close"));
    let cov_wide = num(&per_frame[0]["objects"][0]["frame_coverage"]);
    let cov_close = num(&per_frame[4]["objects"][0]["frame_coverage"]);
    assert!(
        cov_close > cov_wide * 2.0,
        "P-BB-11-4: Close coverage {cov_close} vs Wide {cov_wide}"
    );
    let summary = row(&range, "Target");
    assert_eq!(summary["frames_in_frame"], json!(8));
    assert_eq!(summary["frames_behind"], json!(0));
    let vf = &summary["visible_fraction"];
    assert_close("P-BB-11-4", "range visible min", num(&vf["min"]), 1.0, 1e-3);
    assert_close("P-BB-11-4", "range visible max", num(&vf["max"]), 1.0, 1e-3);

    let inspect = rpc(&sb, session, "scene.inspect", &json!({}), "P-BB-11-4");
    let markers = inspect["markers"].as_array().unwrap();
    assert_eq!(markers.len(), 2, "P-BB-11-4: markers");
    assert_eq!(markers[0]["frame"], json!(1));
    assert_eq!(markers[1]["frame"], json!(5));
    let shots = inspect["shots"].as_array().unwrap();
    assert!(shots.len() >= 2, "P-BB-11-4: shots {shots:?}");
    assert_eq!(shots[0]["name"], json!("Wide"));
    assert_eq!(shots[0]["frame_start"], json!(1));
    assert_eq!(shots[0]["frame_end"], json!(4));
    assert_eq!(shots[1]["name"], json!("Close"));
    assert_eq!(shots[1]["frame_start"], json!(5));

    // Active camera switching.
    reset_scene(&sb, session, 320, 180, "P-BB-11-4");
    let script = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let _ = s.box("Box", 1.0, 1.0, 1.0)?
    let _ = s.add_camera("CamA", baku.camera(35.0).at(0.0, -8.0, 0.0).look_at(0.0, 0.0, 0.0))?
    let _ = s.add_camera("CamB", baku.camera(80.0).at(0.0, -3.0, 0.0).look_at(0.0, 0.0, 0.0))?
    let b = s.camera("CamB")?
    let _ = b.activate()?
}
"#;
    blood_run(&sb, session, script, &[], "P-BB-11-4");
    let inspect = rpc(&sb, session, "scene.inspect", &json!({}), "P-BB-11-4");
    assert_eq!(inspect["camera"], json!("CamB"), "P-BB-11-4: active camera B");
    let project_b = rpc(
        &sb,
        session,
        "camera.project",
        &json!({"objects": ["Box"]}),
        "P-BB-11-4",
    );
    assert_eq!(project_b["camera"], json!("CamB"));
    let cov_b = num(&row(&project_b, "Box")["frame_coverage"]);
    let edit = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let a = s.camera("CamA")?
    let _ = a.activate()?
}
"#;
    blood_run(&sb, session, edit, &[], "P-BB-11-4");
    let inspect = rpc(&sb, session, "scene.inspect", &json!({}), "P-BB-11-4");
    assert_eq!(inspect["camera"], json!("CamA"), "P-BB-11-4: active camera A");
    let project_a = rpc(
        &sb,
        session,
        "camera.project",
        &json!({"objects": ["Box"]}),
        "P-BB-11-4",
    );
    assert_eq!(project_a["camera"], json!("CamA"));
    let cov_a = num(&row(&project_a, "Box")["frame_coverage"]);
    assert!(
        cov_b > cov_a * 2.0,
        "P-BB-11-4: CamB coverage {cov_b} vs CamA {cov_a}"
    );
    let explicit = rpc(
        &sb,
        session,
        "camera.project",
        &json!({"camera": "CamB", "objects": ["Box"]}),
        "P-BB-11-4",
    );
    assert_eq!(explicit["camera"], json!("CamB"));
    assert_close(
        "P-BB-11-4",
        "explicit camera coverage",
        num(&row(&explicit, "Box")["frame_coverage"]),
        cov_b,
        1e-4,
    );

    // Validation and not-found errors.
    rpc_err(
        &sb,
        session,
        "camera.project",
        &json!({"camera": "Nope", "objects": ["Box"]}),
        "P-BB-11-4",
        "NOT_FOUND",
        3,
    );
    rpc_err(
        &sb,
        session,
        "camera.project",
        &json!({"objects": ["Box", "Ghost"]}),
        "P-BB-11-4",
        "NOT_FOUND",
        3,
    );
    rpc_err(
        &sb,
        session,
        "camera.project",
        &json!({"camera": "Box"}),
        "P-BB-11-4",
        "VALIDATION_ERROR",
        2,
    );
    rpc_err(
        &sb,
        session,
        "camera.project",
        &json!({"objects": ["Box"], "frame_start": 9, "frame_end": 3}),
        "P-BB-11-4",
        "VALIDATION_ERROR",
        2,
    );
    rpc_err(
        &sb,
        session,
        "camera.project",
        &json!({"objects": ["Box"], "occlusion_resolution": 8}),
        "P-BB-11-4",
        "VALIDATION_ERROR",
        2,
    );
    rpc_err(
        &sb,
        session,
        "camera.project",
        &json!({"objects": ["Box"], "frame": 2, "frame_start": 1}),
        "P-BB-11-4",
        "VALIDATION_ERROR",
        2,
    );
}

// ---------------------------------------------------------------------------
// P-BB-11-5: camera.fit framing (distance/lens, fill/axis/center, apply)
// ---------------------------------------------------------------------------

#[test]
fn p_bb_11_5_camera_fit_framing_pbt() {
    let sb = Sandbox::new("t11-fit").unwrap();
    let session = "t11-fit";
    bb_property(
        "P-BB-11-5",
        6,
        gens::tuple((
            gens::tuple((
                gens::f32_range(0.5..=2.0),
                gens::f32_range(-0.6..=0.6),
                gens::f32_range(-0.6..=0.6),
                gens::f32_range(-3.0..=3.0),
                gens::f32_range(-8.0..=-5.0),
            )),
            gens::tuple((
                gens::f32_range(0.5..=3.0),
                gens::f32_range(25.0..=70.0),
                gens::f32_range(0.25..=0.85),
                gens::bool(),
            )),
        )),
        |_cx,
         (
            (size_raw, cx_raw, cy_raw, ex_raw, ey_raw),
            (ez_raw, lens_raw, fill_raw, center),
        )| {
            let size = size_raw;
            let cx = cx_raw;
            let cy = cy_raw;
            let ex = ex_raw;
            let ey = ey_raw;
            let ez = ez_raw;
            let lens = lens_raw;
            let fill = fill_raw;
            let mode = if ex > 0.0 { "lens" } else { "distance" };
            let axis = if cy_raw < -0.2 {
                "width"
            } else if cy_raw > 0.2 {
                "height"
            } else {
                "max"
            };
            reset_scene(&sb, session, 640, 360, "P-BB-11-5");
            blood_f32_args(
                &sb,
                session,
                CAMERA_PROJECT_SCRIPT,
                &[
                    ("cx", cx),
                    ("cy", cy),
                    ("cz", 0.0),
                    ("sx", size),
                    ("sy", size),
                    ("sz", size),
                    ("ex", ex),
                    ("ey", ey),
                    ("ez", ez),
                    ("tx", 0.0),
                    ("ty", 0.0),
                    ("tz", 0.0),
                    ("lens", lens),
                ],
                "P-BB-11-5",
            );
            let params = json!({
                "objects": ["Box"],
                "fill": fill,
                "fill_axis": axis,
                "mode": mode,
                "fill_mode": "union",
                "center": center,
            });
            let dry = rpc(&sb, session, "camera.fit", &params, "P-BB-11-5");
            assert_eq!(dry["applied"], json!(false), "P-BB-11-5: dry run applied");
            assert_eq!(dry["mode"], json!(mode), "P-BB-11-5: mode");
            assert_eq!(dry["fill_axis"], json!(axis), "P-BB-11-5: fill axis");
            assert_eq!(dry["fill_mode"], json!("union"), "P-BB-11-5: fill mode");
            assert_eq!(dry["frame_count"], json!(1), "P-BB-11-5: frame count");
            assert_eq!(dry["source"], json!("bounds"), "P-BB-11-5: source");
            let after_fill = num(&dry["after"]["fill"]);
            assert_close(
                "P-BB-11-5",
                "after fill",
                after_fill,
                f64::from(fill),
                2e-3,
            );
            let before_fill = num(&dry["before"]["fill"]);
            let before_loc = floats(&dry["before"]["location"]);
            let after_loc = floats(&dry["after"]["location"]);
            let before_lens = num(&dry["before"]["lens"]);
            let after_lens = num(&dry["after"]["lens"]);
            let delta = (before_fill - f64::from(fill)).abs();
            if mode == "distance" {
                assert_close(
                    "P-BB-11-5",
                    "distance keeps lens",
                    after_lens,
                    before_lens,
                    1e-4,
                );
                if delta > 0.01 {
                    let moved = ((after_loc[0] - before_loc[0]).powi(2)
                        + (after_loc[1] - before_loc[1]).powi(2)
                        + (after_loc[2] - before_loc[2]).powi(2))
                    .sqrt();
                    assert!(
                        moved > 1e-4,
                        "P-BB-11-5: distance fit did not move camera ({moved})"
                    );
                }
            } else {
                for (i, &expected) in before_loc.iter().enumerate() {
                    assert_close(
                        "P-BB-11-5",
                        &format!("lens keeps location[{i}]"),
                        after_loc[i],
                        expected,
                        1e-3,
                    );
                }
                if delta > 0.01 {
                    assert!(
                        (after_lens - before_lens).abs() > 1e-3,
                        "P-BB-11-5: lens fit did not zoom ({before_lens} -> {after_lens})"
                    );
                }
            }
            let mut applied_params = params;
            applied_params["apply"] = json!(true);
            let applied = rpc(&sb, session, "camera.fit", &applied_params, "P-BB-11-5");
            assert_eq!(applied["applied"], json!(true), "P-BB-11-5: applied flag");
            assert_eq!(
                applied["after"], dry["after"],
                "P-BB-11-5: applied after matches dry run"
            );
            let projected = rpc(
                &sb,
                session,
                "camera.project",
                &json!({"objects": ["Box"]}),
                "P-BB-11-5",
            );
            let r = row(&projected, "Box");
            let b = floats(&r["bounds"]);
            let width = b[2] - b[0];
            let height = b[3] - b[1];
            let measured = match axis {
                "width" => width,
                "height" => height,
                _ => width.max(height),
            };
            assert_close(
                "P-BB-11-5",
                &format!("applied {axis} fill"),
                measured,
                f64::from(fill),
                0.01_f64.max(0.01 * f64::from(fill)),
            );
            if center && mode == "distance" {
                assert_close("P-BB-11-5", "centre u", (b[0] + b[2]) * 0.5, 0.5, 0.02);
                assert_close("P-BB-11-5", "centre v", (b[1] + b[3]) * 0.5, 0.5, 0.02);
            }
        },
    )
    .check();
    rpc_err(
        &sb,
        session,
        "camera.fit",
        &json!({"objects": ["Ghost"]}),
        "P-BB-11-5",
        "NOT_FOUND",
        3,
    );
    rpc_err(
        &sb,
        session,
        "camera.fit",
        &json!({"objects": ["Box"], "fill": 0.0}),
        "P-BB-11-5",
        "VALIDATION_ERROR",
        2,
    );
}
// ---------------------------------------------------------------------------
// P-BB-11-11: spatial.lasso inside/outside/multi-panel/crop/scene/errors
// ---------------------------------------------------------------------------

fn write_sidecar(image: &Path, value: &Value) {
    let mut name = image.as_os_str().to_os_string();
    name.push(".cam.json");
    fs::write(PathBuf::from(name), serde_json::to_vec_pretty(value).unwrap()).unwrap();
}

fn panel(name: &str, rect: [u32; 4], pos: [f64; 3], forward: [f64; 3], right: [f64; 3]) -> Value {
    json!({
        "name": name,
        "rect_px": rect,
        "projection": "perspective",
        "camera_pos": pos,
        "forward": forward,
        "right": right,
        "up": [0.0, 1.0, 0.0],
        "fov_y_rad": std::f64::consts::FRAC_PI_2,
        "near": 0.1,
        "far": 100.0
    })
}

#[test]
fn p_bb_11_11_spatial_lasso_region_and_crop() {
    let sb = Sandbox::new("t11-lasso").unwrap();
    let session = "t11-lasso";
    reset_scene(&sb, session, 320, 180, "P-BB-11-11");
    let blend = sb.path("lasso-scene.blend");
    let blend_s = blend.to_string_lossy().into_owned();
    let script = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let _ = s.box("Box", 2.0, 2.0, 2.0)?
    let _ = s.box("Other", 2.0, 2.0, 2.0)?.at(10.0, 0.0, 0.0)?
    s.frame(0u32)?
}
"#;
    blood_run(&sb, session, script, &["--save", &blend_s], "P-BB-11-11");
    let info = read_blend(&blend).unwrap();
    assert!(info.has_endb, "P-BB-11-11: saved blend trailer");

    let view = write_solid_png(&sb.path("view.png"), 64, 64, [60, 120, 180, 255])
        .map(|()| sb.path("view.png"))
        .unwrap();
    let view_s = view.to_string_lossy().into_owned();
    let front_meta = json!({
        "version": 1,
        "width": 64,
        "height": 64,
        "frame": 0,
        "panels": [panel("Front", [0, 0, 64, 64], [0.0, 0.0, 5.0], [0.0, 0.0, -1.0], [1.0, 0.0, 0.0])]
    });
    write_sidecar(&view, &front_meta);

    let hit = rpc(
        &sb,
        session,
        "spatial.lasso",
        &json!({"image": view_s, "rect": [0.45, 0.45, 0.55, 0.55]}),
        "P-BB-11-11",
    );
    assert_eq!(hit["hit"], json!(true), "P-BB-11-11: centre hit {hit}");
    let rays = hit["rays_cast"].as_u64().unwrap();
    assert!(rays > 0, "P-BB-11-11: rays cast");
    assert_eq!(hit["hit_count"].as_u64().unwrap(), rays, "P-BB-11-11: all rays hit");
    let objs = hit["hit_objects"].as_array().unwrap();
    assert_eq!(objs.len(), 1);
    assert_eq!(objs[0]["name"], json!("Box"));
    assert_eq!(objs[0]["hit_count"].as_u64().unwrap(), rays);
    assert_close("P-BB-11-11", "coverage_pct", num(&objs[0]["coverage_pct"]), 100.0, 0.01);
    assert_close("P-BB-11-11", "hit_share_pct", num(&objs[0]["hit_share_pct"]), 100.0, 0.01);
    let center = floats(&hit["center"]);
    for (i, expected) in [0.0, 0.0, 1.0].iter().enumerate() {
        assert_close("P-BB-11-11", &format!("center[{i}]"), center[i], *expected, 0.02);
    }
    let nearest = floats(&hit["nearest"]);
    for (i, expected) in [0.0, 0.0, 1.0].iter().enumerate() {
        assert_close("P-BB-11-11", &format!("nearest[{i}]"), nearest[i], *expected, 0.02);
    }
    let normal = floats(&hit["normal"]);
    assert_close("P-BB-11-11", "normal x", normal[0], 0.0, 1e-3);
    assert_close("P-BB-11-11", "normal y", normal[1], 0.0, 1e-3);
    assert_close("P-BB-11-11", "normal z", normal[2], 1.0, 1e-3);
    let bbox = &hit["bbox"];
    let bmin = floats(&bbox["min"]);
    let bmax = floats(&bbox["max"]);
    assert_close("P-BB-11-11", "bbox min z", bmin[2], 1.0, 1e-3);
    assert_close("P-BB-11-11", "bbox max z", bmax[2], 1.0, 1e-3);
    assert_close("P-BB-11-11", "bbox min x", bmin[0], -0.4, 0.02);
    assert_close("P-BB-11-11", "bbox max x", bmax[0], 0.4, 0.02);
    assert_close("P-BB-11-11", "bbox min y", bmin[1], -0.4, 0.02);
    assert_close("P-BB-11-11", "bbox max y", bmax[1], 0.4, 0.02);
    // Radius is measured to the farthest sampled hit point; the 16x16 ray grid
    // is inset half a cell from the lasso edges, so its corners sit 0.375 m out
    // on each axis of the 0.4 m half-extent patch.
    assert_close(
        "P-BB-11-11",
        "radius",
        num(&hit["radius"]),
        0.375 * std::f64::consts::SQRT_2,
        0.005,
    );
    assert_eq!(hit["panel"], json!("Front"));
    assert_eq!(hit["panels_hit"], json!(["Front"]));
    assert_eq!(hit["frame"], json!(0));
    assert_eq!(hit["image_size"], json!([64, 64]));
    let bpx = floats(&hit["lasso_bbox_px"]);
    for (i, expected) in [28.8, 28.8, 35.2, 35.2].iter().enumerate() {
        assert_close("P-BB-11-11", &format!("bbox_px[{i}]"), bpx[i], *expected, 0.02);
    }
    let bn = floats(&hit["lasso_bbox_norm"]);
    for (i, expected) in [0.45, 0.45, 0.55, 0.55].iter().enumerate() {
        assert_close("P-BB-11-11", &format!("bbox_norm[{i}]"), bn[i], *expected, 1e-4);
    }
    assert!(hit["crop"].is_null(), "P-BB-11-11: no crop without out_crop");
    assert!(
        num(&hit["elapsed_ms"]) >= 0.0,
        "P-BB-11-11: elapsed_ms"
    );
    let prompt = hit["agent_prompt"].as_str().unwrap();
    assert!(!prompt.is_empty() && prompt.contains("Box"), "P-BB-11-11: agent_prompt names hit object");

    // A polygon away from the box misses everything.
    let miss = rpc(
        &sb,
        session,
        "spatial.lasso",
        &json!({"image": view_s, "polygon": [[0.02, 0.02], [0.18, 0.02], [0.18, 0.18], [0.02, 0.18]]}),
        "P-BB-11-11",
    );
    assert_eq!(miss["hit"], json!(false), "P-BB-11-11: sky miss");
    assert_eq!(miss["hit_count"], json!(0));
    assert_eq!(miss["hit_objects"], json!([]));
    assert!(miss["center"].is_null());
    assert!(miss["nearest"].is_null());
    assert!(miss["normal"].is_null());
    assert!(miss["bbox"].is_null());
    assert_eq!(miss["radius"], json!(0.0));
    assert_eq!(miss["panels_hit"], json!([]));
    assert!(miss["rays_cast"].as_u64().unwrap() > 0);
    assert_eq!(miss["panel"], json!("Front"));

    // polygon_px matches the normalized rect; object filters exclude Box.
    let poly_px = rpc(
        &sb,
        session,
        "spatial.lasso",
        &json!({"image": view_s, "polygon_px": [[28.8, 28.8], [35.2, 28.8], [35.2, 35.2], [28.8, 35.2]]}),
        "P-BB-11-11",
    );
    assert_eq!(poly_px["hit"], json!(true));
    let c2 = floats(&poly_px["center"]);
    for (i, expected) in [0.0, 0.0, 1.0].iter().enumerate() {
        assert_close("P-BB-11-11", &format!("polygon_px center[{i}]"), c2[i], *expected, 0.02);
    }
    let other_only = rpc(
        &sb,
        session,
        "spatial.lasso",
        &json!({"image": view_s, "rect": [0.45, 0.45, 0.55, 0.55], "objects": ["Other"]}),
        "P-BB-11-11",
    );
    assert_eq!(other_only["hit"], json!(false), "P-BB-11-11: objects filter");
    let excluded = rpc(
        &sb,
        session,
        "spatial.lasso",
        &json!({"image": view_s, "rect": [0.45, 0.45, 0.55, 0.55], "exclude": ["Box"]}),
        "P-BB-11-11",
    );
    assert_eq!(excluded["hit"], json!(false), "P-BB-11-11: exclude filter");
    let named = rpc(
        &sb,
        session,
        "spatial.lasso",
        &json!({"image": view_s, "rect": [0.45, 0.45, 0.55, 0.55], "objects": ["Box", "Other"]}),
        "P-BB-11-11",
    );
    assert_eq!(named["hit"], json!(true));
    assert_eq!(named["hit_objects"][0]["name"], json!("Box"));

    // Annotated crop PNG and margin growth.
    let crop1 = sb.path("crop-default.png");
    let crop1_s = crop1.to_string_lossy().into_owned();
    let with_crop = rpc(
        &sb,
        session,
        "spatial.lasso",
        &json!({"image": view_s, "rect": [0.45, 0.45, 0.55, 0.55], "out_crop": crop1_s, "note": "inspect front"}),
        "P-BB-11-11",
    );
    assert_eq!(with_crop["hit"], json!(true));
    assert_eq!(with_crop["note"], json!("inspect front"));
    let crop = &with_crop["crop"];
    let crop_path = PathBuf::from(crop["path"].as_str().unwrap());
    assert_eq!(crop_path, crop1, "P-BB-11-11: crop path");
    assert_eq!(with_crop["out_path"], json!(crop1_s));
    let crop_img = read_image(&crop_path).unwrap();
    assert_eq!(
        (crop_img.width, crop_img.height),
        (
            crop["width"].as_u64().unwrap() as u32,
            crop["height"].as_u64().unwrap() as u32
        ),
        "P-BB-11-11: crop image dims"
    );
    assert_eq!(
        crop["bytes"].as_u64().unwrap(),
        fs::metadata(&crop_path).unwrap().len(),
        "P-BB-11-11: crop byte count"
    );
    assert!(crop_img.distinct_colors > 1, "P-BB-11-11: crop outline drawn");
    assert_eq!(crop_img.mean_alpha, 255.0);
    let crect = crop["rect_px"].as_array().unwrap();
    let (cx0, cy0, cw, ch) = (
        crect[0].as_u64().unwrap() as u32,
        crect[1].as_u64().unwrap() as u32,
        crect[2].as_u64().unwrap() as u32,
        crect[3].as_u64().unwrap() as u32,
    );
    assert!(cx0 <= 28 && cy0 <= 28 && cx0 + cw >= 36 && cy0 + ch >= 36, "P-BB-11-11: crop covers lasso");
    assert!(cx0 + cw <= 64 && cy0 + ch <= 64);

    let crop0 = sb.path("crop-tight.png");
    let crop0_s = crop0.to_string_lossy().into_owned();
    let tight = rpc(
        &sb,
        session,
        "spatial.lasso",
        &json!({"image": view_s, "rect": [0.45, 0.45, 0.55, 0.55], "out_crop": crop0_s, "margin": 0.0}),
        "P-BB-11-11",
    );
    let wide_margin = rpc(
        &sb,
        session,
        "spatial.lasso",
        &json!({"image": view_s, "rect": [0.45, 0.45, 0.55, 0.55], "out_crop": crop0_s, "margin": 2.0}),
        "P-BB-11-11",
    );
    assert!(
        tight["crop"]["width"].as_u64().unwrap() <= u64::from(cw)
            && wide_margin["crop"]["width"].as_u64().unwrap() >= u64::from(cw),
        "P-BB-11-11: margin scales crop ({} <= {cw} <= {})",
        tight["crop"]["width"],
        wide_margin["crop"]["width"]
    );

    // Two-panel contact-sheet sidecar: Front and Back panels see opposite faces.
    let sheet_png = write_solid_png(&sb.path("sheet.png"), 64, 64, [30, 30, 30, 255])
        .map(|()| sb.path("sheet.png"))
        .unwrap();
    let sheet_s = sheet_png.to_string_lossy().into_owned();
    let sheet_meta = json!({
        "version": 1,
        "width": 64,
        "height": 64,
        "frame": 0,
        "panels": [
            panel("Front", [0, 0, 32, 64], [0.0, 0.0, 5.0], [0.0, 0.0, -1.0], [1.0, 0.0, 0.0]),
            panel("Back", [32, 0, 32, 64], [0.0, 0.0, -5.0], [0.0, 0.0, 1.0], [-1.0, 0.0, 0.0])
        ]
    });
    write_sidecar(&sheet_png, &sheet_meta);
    let sheet_front = rpc(
        &sb,
        session,
        "spatial.lasso",
        &json!({"image": sheet_s, "rect": [0.2, 0.45, 0.3, 0.55]}),
        "P-BB-11-11",
    );
    assert_eq!(sheet_front["hit"], json!(true), "P-BB-11-11: sheet front hit");
    assert_eq!(sheet_front["panel"], json!("Front"));
    assert_eq!(sheet_front["panels_hit"], json!(["Front"]));
    let fc = floats(&sheet_front["center"]);
    for (i, expected) in [0.0, 0.0, 1.0].iter().enumerate() {
        assert_close("P-BB-11-11", &format!("sheet front center[{i}]"), fc[i], *expected, 0.02);
    }
    let fnorm = floats(&sheet_front["normal"]);
    assert_close("P-BB-11-11", "sheet front normal z", fnorm[2], 1.0, 1e-3);
    let sheet_back = rpc(
        &sb,
        session,
        "spatial.lasso",
        &json!({"image": sheet_s, "rect": [0.7, 0.45, 0.8, 0.55]}),
        "P-BB-11-11",
    );
    assert_eq!(sheet_back["hit"], json!(true), "P-BB-11-11: sheet back hit");
    assert_eq!(sheet_back["panel"], json!("Back"));
    assert_eq!(sheet_back["panels_hit"], json!(["Back"]));
    let bc = floats(&sheet_back["center"]);
    for (i, expected) in [0.0, 0.0, -1.0].iter().enumerate() {
        assert_close("P-BB-11-11", &format!("sheet back center[{i}]"), bc[i], *expected, 0.02);
    }
    let bnorm = floats(&sheet_back["normal"]);
    assert_close("P-BB-11-11", "sheet back normal z", bnorm[2], -1.0, 1e-3);

    // Explicit cam_meta path and <stem>.cam.json fallback discovery.
    let cam_file = PathBuf::from(format!("{view_s}.cam.json"));
    let explicit = rpc(
        &sb,
        session,
        "spatial.lasso",
        &json!({"image": view_s, "rect": [0.45, 0.45, 0.55, 0.55], "cam_meta": cam_file.to_string_lossy()}),
        "P-BB-11-11",
    );
    assert_eq!(explicit["hit"], json!(true));
    let fallback_png = write_solid_png(&sb.path("fallback.png"), 64, 64, [10, 20, 30, 255])
        .map(|()| sb.path("fallback.png"))
        .unwrap();
    fs::write(sb.path("fallback.cam.json"), serde_json::to_vec_pretty(&front_meta).unwrap())
        .unwrap();
    let fallback = rpc(
        &sb,
        session,
        "spatial.lasso",
        &json!({"image": fallback_png.to_string_lossy(), "rect": [0.45, 0.45, 0.55, 0.55]}),
        "P-BB-11-11",
    );
    assert_eq!(fallback["hit"], json!(true), "P-BB-11-11: stem fallback sidecar");

    // Standalone scene file evaluation after clearing the active session.
    reset_scene(&sb, session, 320, 180, "P-BB-11-11");
    let standalone = rpc(
        &sb,
        session,
        "spatial.lasso",
        &json!({"image": view_s, "rect": [0.45, 0.45, 0.55, 0.55], "scene": blend_s}),
        "P-BB-11-11",
    );
    assert_eq!(standalone["hit"], json!(true), "P-BB-11-11: blend scene hit");
    let sc = floats(&standalone["center"]);
    for (i, expected) in [0.0, 0.0, 1.0].iter().enumerate() {
        assert_close("P-BB-11-11", &format!("blend center[{i}]"), sc[i], *expected, 0.02);
    }

    rpc_err(
        &sb,
        session,
        "spatial.lasso",
        &json!({"image": sb.path("absent.png").to_string_lossy(), "rect": [0.4, 0.4, 0.6, 0.6]}),
        "P-BB-11-11",
        "NOT_FOUND",
        3,
    );
    rpc_err(
        &sb,
        session,
        "spatial.lasso",
        &json!({"image": view_s, "polygon": [[0.4, 0.4], [0.6, 0.6]]}),
        "P-BB-11-11",
        "VALIDATION_ERROR",
        2,
    );
    rpc_err(
        &sb,
        session,
        "spatial.lasso",
        &json!({"image": view_s, "polygon": [[0.1, 0.1], [0.2, 0.2], [0.3, 0.3]]}),
        "P-BB-11-11",
        "VALIDATION_ERROR",
        2,
    );
    rpc_err(
        &sb,
        session,
        "spatial.lasso",
        &json!({"image": view_s, "rect": [0.5, 0.5, 0.5, 0.6]}),
        "P-BB-11-11",
        "VALIDATION_ERROR",
        2,
    );
    rpc_err(
        &sb,
        session,
        "spatial.lasso",
        &json!({"image": view_s, "rect": [0.45, 0.45, 0.55, 0.55], "cam_meta": {"projection": "fisheye", "camera_pos": [0.0, 0.0, 5.0], "forward": [0.0, 0.0, -1.0], "right": [1.0, 0.0, 0.0], "up": [0.0, 1.0, 0.0], "fov_y_rad": 1.5}}),
        "P-BB-11-11",
        "VALIDATION_ERROR",
        2,
    );
    rpc_err(
        &sb,
        session,
        "spatial.lasso",
        &json!({"image": view_s, "rect": [0.45, 0.45, 0.55, 0.55], "scene": sb.path("missing.blend").to_string_lossy()}),
        "P-BB-11-11",
        "NOT_FOUND",
        3,
    );
}

// ---------------------------------------------------------------------------
// P-BB-11-12: scene.lint geometry findings PBT
// ---------------------------------------------------------------------------

const LINT_BOXES_SCRIPT: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let size = baku.arg_f32("size", 1.0)
    let x = baku.arg_f32("x", 0.0)
    let y = baku.arg_f32("y", 0.0)
    let z = baku.arg_f32("z", 0.0)
    let _ = s.box("A", size, size, size)?
    let _ = s.box("B", size, size, size)?.at(x, y, z)?
}
"#;

#[test]
fn p_bb_11_12_scene_lint_geometry_pbt() {
    let sb = Sandbox::new("t11-lint-pbt").unwrap();
    let session = "t11-lint-pbt";
    bb_property(
        "P-BB-11-12",
        8,
        gens::tuple((
            gens::i32_range(500..=1200),
            gens::constant_from(vec![-150i32, -40, -5, -1, 1, 2, 4, 9, 10, 11, 25, 80, 150]),
            gens::i32_range(0..=2),
            gens::i32_range(-200..=200),
            gens::i32_range(-200..=200),
        )),
        |_cx, (s_mm, gap_mm, axis, lat1, lat2)| {
            let size = s_mm as f32 / 1000.0;
            let mut off = [lat1 as f32 / 1000.0, lat2 as f32 / 1000.0, 0.0f32];
            off[axis as usize] = (s_mm + gap_mm) as f32 / 1000.0;
            reset_scene(&sb, session, 320, 180, "P-BB-11-12");
            blood_f32_args(
                &sb,
                session,
                LINT_BOXES_SCRIPT,
                &[("size", size), ("x", off[0]), ("y", off[1]), ("z", off[2])],
                "P-BB-11-12",
            );
            let out = rpc(
                &sb,
                session,
                "scene.lint",
                &json!({"include_static": true}),
                "P-BB-11-12",
            );
            let findings = out["findings"].as_array().unwrap();
            if gap_mm < 0 {
                assert_eq!(out["errors"], json!(1), "P-BB-11-12: clipping errors {out}");
                assert_eq!(out["warnings"], json!(0), "P-BB-11-12: clipping warnings");
                assert_eq!(findings.len(), 1, "P-BB-11-12: one finding {out}");
                let f = &findings[0];
                assert_eq!(f["kind"], json!("clipping"));
                assert_eq!(f["severity"], json!("error"));
                assert_eq!(f["objects"], json!(["A", "B"]));
                assert_close(
                    "P-BB-11-12",
                    "clipping depth",
                    num(&f["depth_mm"]["max"]),
                    f64::from(-gap_mm),
                    0.05,
                );
                assert!(f["intersecting_tris"].as_u64().unwrap() >= 1);
            } else if gap_mm <= 10 {
                assert_eq!(out["errors"], json!(0), "P-BB-11-12: near gap errors");
                assert_eq!(out["warnings"], json!(1), "P-BB-11-12: near gap warnings {out}");
                assert_eq!(findings.len(), 1, "P-BB-11-12: near gap finding {out}");
                let f = &findings[0];
                assert_eq!(f["kind"], json!("near_gap"));
                assert_eq!(f["severity"], json!("warning"));
                assert_eq!(f["objects"], json!(["A", "B"]));
                assert_close(
                    "P-BB-11-12",
                    "near gap value",
                    num(&f["gap_mm"]),
                    f64::from(gap_mm),
                    0.05,
                );
                assert!(!f["message"].as_str().unwrap().is_empty());
                assert!(!f["fix_hint"].as_str().unwrap().is_empty());
            } else {
                assert_eq!(out["errors"], json!(0), "P-BB-11-12: clear errors {out}");
                assert_eq!(out["warnings"], json!(0), "P-BB-11-12: clear warnings {out}");
                assert!(findings.is_empty(), "P-BB-11-12: clear findings {out}");
            }
            assert_eq!(out["ok"], json!(true));
        },
    )
    .check();
}

// ---------------------------------------------------------------------------
// P-BB-11-13: scene.lint UV defects, policy/profile/suppress, playhead
// ---------------------------------------------------------------------------

fn uv_quad_script(
    name: &str,
    count: usize,
    u_last: f64,
    v_last: f64,
    mirror_last: bool,
    collapse: bool,
) -> String {
    use std::fmt::Write as _;
    let corners = [(0.0f64, 0.0f64), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)];
    let mut pos = Vec::new();
    let mut idx = Vec::new();
    let mut uv = Vec::new();
    for i in 0..count {
        let base = (i * 4) as u32;
        for &(cx, cy) in &corners {
            pos.push((cx + 2.0 * i as f64, cy, 0.0));
        }
        for tri in [[0usize, 1, 2], [0, 2, 3]] {
            for &c in &tri {
                idx.push(base + c as u32);
            }
        }
        let us = if i + 1 == count { u_last } else { 1.0 };
        let vs = if i + 1 == count { v_last } else { 1.0 };
        let mut uvs = [(0.0f64, 0.0f64); 4];
        for (c, &(u, v)) in corners.iter().enumerate() {
            uvs[c] = if collapse {
                (0.5, 0.5)
            } else {
                let uu = u * us;
                let vv = v * vs;
                if i + 1 == count && mirror_last {
                    (1.0 - uu, vv)
                } else {
                    (uu, vv)
                }
            };
        }
        for tri in [[0usize, 1, 2], [0, 2, 3]] {
            for &c in &tri {
                uv.push(uvs[c]);
            }
        }
    }
    let mut script = format!(
        "use baku;\npub fn run(s: baku.Scene) needs {{ baku.Baku }} fails {{ baku.BaError }} {{\n    let banner = s.mesh(\"{name}\", ["
    );
    for (i, p) in pos.iter().enumerate() {
        if i > 0 {
            script.push_str(", ");
        }
        write!(script, "{:.4}, {:.4}, {:.4}", p.0, p.1, p.2).unwrap();
    }
    script.push_str("], [");
    for (i, v) in idx.iter().enumerate() {
        if i > 0 {
            script.push_str(", ");
        }
        write!(script, "{v}u32").unwrap();
    }
    script.push_str("])?\n    let _ = banner.uv([");
    for (i, p) in uv.iter().enumerate() {
        if i > 0 {
            script.push_str(", ");
        }
        write!(script, "{:.4}, {:.4}", p.0, p.1).unwrap();
    }
    script.push_str("])?\n}\n");
    script
}

fn kind_rows<'a>(result: &'a Value, kind: &str) -> Vec<&'a Value> {
    result["findings"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|r| r["kind"] == kind)
        .collect()
}

#[test]
fn p_bb_11_13_scene_lint_uv_policy_and_playhead() {
    let sb = Sandbox::new("t11-lint-uv").unwrap();
    let session = "t11-lint-uv";

    // Clean single box: no findings.
    reset_scene(&sb, session, 640, 360, "P-BB-11-13");
    let clean_script = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let _ = s.box("Cube", 1.0, 1.0, 1.0)?
}
"#;
    blood_run(&sb, session, clean_script, &[], "P-BB-11-13");
    let clean = rpc(
        &sb,
        session,
        "scene.lint",
        &json!({"include_static": true}),
        "P-BB-11-13",
    );
    assert_eq!(clean["ok"], json!(true));
    assert_eq!(clean["errors"], json!(0));
    assert_eq!(clean["warnings"], json!(0));
    assert_eq!(clean["findings"], json!([]), "P-BB-11-13: clean scene");

    // Anisotropic UV scale: hard error at ratio 10, warning at ratio 2.
    reset_scene(&sb, session, 640, 360, "P-BB-11-13");
    blood_run(
        &sb,
        session,
        &uv_quad_script("Banner", 1, 10.0, 1.0, false, false),
        &[],
        "P-BB-11-13",
    );
    let aniso = rpc(&sb, session, "scene.lint", &json!({}), "P-BB-11-13");
    assert_eq!(aniso["errors"], json!(1), "P-BB-11-13: aniso errors {aniso}");
    assert_eq!(aniso["warnings"], json!(0));
    let rows = kind_rows(&aniso, "uv_anisotropy");
    assert_eq!(rows.len(), 1, "P-BB-11-13: aniso row");
    let row = rows[0];
    assert_eq!(row["objects"], json!(["Banner"]));
    assert_eq!(row["severity"], json!("error"));
    assert_close("P-BB-11-13", "aniso ratio", num(&row["ratio"]), 10.0, 1e-3);
    assert_eq!(row["triangle_samples"], json!(2));
    let geometry_only = rpc(
        &sb,
        session,
        "scene.lint",
        &json!({"profile": "geometry_only"}),
        "P-BB-11-13",
    );
    assert_eq!(geometry_only["findings"], json!([]));
    assert_eq!(geometry_only["suppressed_count"], json!(2));
    let mut codes: Vec<&str> = geometry_only["suppressed_codes"]
        .as_array()
        .unwrap()
        .iter()
        .map(|c| c.as_str().unwrap())
        .collect();
    codes.sort_unstable();
    assert_eq!(codes, vec!["no_material", "uv_anisotropy"]);
    let suppressed = rpc(
        &sb,
        session,
        "scene.lint",
        &json!({"suppress": ["uv_anisotropy"]}),
        "P-BB-11-13",
    );
    assert_eq!(suppressed["findings"], json!([]));
    assert_eq!(suppressed["suppressed_count"], json!(1));
    assert_eq!(suppressed["suppressed_codes"], json!(["uv_anisotropy"]));

    reset_scene(&sb, session, 640, 360, "P-BB-11-13");
    blood_run(
        &sb,
        session,
        &uv_quad_script("Banner", 1, 2.0, 1.0, false, false),
        &[],
        "P-BB-11-13",
    );
    let mild = rpc(&sb, session, "scene.lint", &json!({}), "P-BB-11-13");
    assert_eq!(mild["errors"], json!(0));
    assert_eq!(mild["warnings"], json!(1));
    let rows = kind_rows(&mild, "uv_anisotropy");
    assert_eq!(rows.len(), 1);
    assert_eq!(rows[0]["severity"], json!("warning"));
    assert_close("P-BB-11-13", "mild ratio", num(&rows[0]["ratio"]), 2.0, 1e-3);
    let strict_out = sb
        .ba_json(session, "scene.lint", &json!({"fail_on": "warning"}))
        .unwrap();
    strict_out.assert_exit("P-BB-11-13", 6);
    let strict = strict_out.json().unwrap();
    assert_eq!(strict["ok"], json!(false), "P-BB-11-13: fail_on warning");
    assert_eq!(strict["warnings"], json!(1));
    let strict_rows = kind_rows(&strict, "uv_anisotropy");
    assert_eq!(strict_rows.len(), 1);
    assert_eq!(strict_rows[0]["severity"], json!("warning"));

    // Texel density deviation against the mesh median.
    reset_scene(&sb, session, 640, 360, "P-BB-11-13");
    blood_run(
        &sb,
        session,
        &uv_quad_script("Banner", 4, 3.0, 3.0, false, false),
        &[],
        "P-BB-11-13",
    );
    let density = rpc(&sb, session, "scene.lint", &json!({}), "P-BB-11-13");
    assert_eq!(density["errors"], json!(1), "P-BB-11-13: density {density}");
    assert_eq!(density["warnings"], json!(0));
    let rows = kind_rows(&density, "uv_density");
    assert_eq!(rows.len(), 1);
    let row = rows[0];
    assert_eq!(row["objects"], json!(["Banner"]));
    assert_eq!(row["severity"], json!("error"));
    assert_close("P-BB-11-13", "density ratio", num(&row["ratio"]), 3.0, 1e-3);
    let tri = row["triangle"].as_u64().unwrap();
    assert!((6..8).contains(&tri), "P-BB-11-13: density triangle {tri}");
    assert_eq!(row["triangle_samples"], json!(2));

    // Mirrored UV winding and collapsed UVs.
    reset_scene(&sb, session, 640, 360, "P-BB-11-13");
    blood_run(
        &sb,
        session,
        &uv_quad_script("Banner", 2, 1.0, 1.0, true, false),
        &[],
        "P-BB-11-13",
    );
    let flipped = rpc(&sb, session, "scene.lint", &json!({}), "P-BB-11-13");
    assert_eq!(flipped["errors"], json!(0), "P-BB-11-13: flipped {flipped}");
    assert_eq!(flipped["warnings"], json!(1));
    let rows = kind_rows(&flipped, "uv_flipped");
    assert_eq!(rows.len(), 1);
    assert_eq!(rows[0]["objects"], json!(["Banner"]));
    assert_eq!(rows[0]["severity"], json!("warning"));
    let tri = rows[0]["triangle"].as_u64().unwrap();
    assert!((2..4).contains(&tri), "P-BB-11-13: flipped triangle {tri}");
    assert_eq!(rows[0]["triangle_samples"], json!(2));

    reset_scene(&sb, session, 640, 360, "P-BB-11-13");
    blood_run(
        &sb,
        session,
        &uv_quad_script("Banner", 1, 1.0, 1.0, false, true),
        &[],
        "P-BB-11-13",
    );
    let collapsed = rpc(&sb, session, "scene.lint", &json!({}), "P-BB-11-13");
    assert_eq!(collapsed["errors"], json!(1), "P-BB-11-13: collapsed {collapsed}");
    assert_eq!(collapsed["warnings"], json!(0));
    let rows = kind_rows(&collapsed, "uv_collapsed");
    assert_eq!(rows.len(), 1);
    assert_eq!(rows[0]["severity"], json!("error"));

    // Playhead restore across a frame sweep and frame parsing.
    reset_scene(&sb, session, 640, 360, "P-BB-11-13");
    let play_script = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let _ = s.box("A", 1.0, 1.0, 1.0)?
    let _ = s.box("B", 1.0, 1.0, 1.0)?.at(0.75, 0.0, 0.0)?
    s.frame(7u32)?
}
"#;
    blood_run(&sb, session, play_script, &[], "P-BB-11-13");
    let play = rpc(
        &sb,
        session,
        "scene.lint",
        &json!({"frames": [1, 2, 3], "include_static": true}),
        "P-BB-11-13",
    );
    assert_eq!(play["frames"], json!([1, 2, 3]));
    assert_eq!(play["errors"], json!(1));
    assert_eq!(play["warnings"], json!(0));
    let rows = kind_rows(&play, "clipping");
    assert_eq!(rows.len(), 1);
    let row = rows[0];
    assert_eq!(row["objects"], json!(["A", "B"]));
    assert_eq!(row["motion"], json!("static"));
    assert_eq!(row["first_frame"], json!(1));
    assert_eq!(row["last_frame"], json!(3));
    assert_eq!(row["frames_affected"], json!(3));
    assert_close("P-BB-11-13", "clipping depth", num(&row["depth_mm"]["max"]), 250.0, 0.01);
    let inspect = rpc(&sb, session, "scene.inspect", &json!({}), "P-BB-11-13");
    assert_eq!(inspect["frame_current"], json!(7), "P-BB-11-13: playhead restored");
    rpc_err(
        &sb,
        session,
        "scene.lint",
        &json!({"frames": "6:2"}),
        "P-BB-11-13",
        "VALIDATION_ERROR",
        2,
    );
    rpc_err(
        &sb,
        session,
        "scene.lint",
        &json!({"objects": ["Ghost"]}),
        "P-BB-11-13",
        "NOT_FOUND",
        3,
    );
}

// ---------------------------------------------------------------------------
// P-BB-11-6: spatial.clearance analytic box and sphere gaps
// ---------------------------------------------------------------------------

const CLEARANCE_SCRIPT: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let ox = baku.arg_f32("ox", 1.1)
    let oy = baku.arg_f32("oy", 0.0)
    let oz = baku.arg_f32("oz", 0.0)
    let sphere = baku.arg_f32("sphere", 0.0)
    if sphere > 0.5 {
        let _ = s.sphere("A", 0.5, 96u32)?
        let _ = s.sphere("B", 0.5, 96u32)?.at(ox, oy, oz)?
    } else {
        let _ = s.box("A", 1.0, 1.0, 1.0)?
        let _ = s.box("B", 1.0, 1.0, 1.0)?.at(ox, oy, oz)?
    }
    s.frame(0u32)?
}
"#;

fn clearance_case(sb: &Sandbox, session: &str, sphere: bool, gap_mm: f64, axis: usize) {
    let prop = "P-BB-11-6";
    let sep = 1.0 + gap_mm / 1000.0;
    let mut off = [0.0f32; 3];
    off[axis] = sep as f32;
    reset_scene(sb, session, 320, 180, prop);
    blood_f32_args(
        sb,
        session,
        CLEARANCE_SCRIPT,
        &[
            ("ox", off[0]),
            ("oy", off[1]),
            ("oz", off[2]),
            ("sphere", if sphere { 1.0 } else { 0.0 }),
        ],
        prop,
    );
    let out = rpc(
        sb,
        session,
        "spatial.clearance",
        &json!({
            "a": "A",
            "b": "B",
            "contact_mm": 1.5,
            "near_gap_mm": 12.5,
            "frame": 0,
        }),
        prop,
    );
    assert_eq!(out["a"], json!("A"), "{prop}: a name");
    assert_eq!(out["b"], json!("B"), "{prop}: b name");
    let expected_state = if gap_mm < 0.0 {
        "INTERSECTING"
    } else if gap_mm <= 1.5 {
        "CONTACT"
    } else if gap_mm <= 12.5 {
        "NEAR_GAP"
    } else {
        "DISJOINT"
    };
    let tol = if sphere { 1.5 } else { 0.02 };
    assert_eq!(
        out["state"],
        json!(expected_state),
        "{prop}: sphere={sphere} gap={gap_mm} axis={axis} -> {out}"
    );
    let gap = num(&out["gap_mm"]);
    let signed = num(&out["signed_distance_mm"]);
    assert_close(prop, "gap_mm", gap, gap_mm.max(0.0), tol);
    if gap_mm < 0.0 && sphere {
        // spatial.clearance reports a witnessed interior depth, not minimum
        // translation, for complex (densely tessellated) solids.
        assert!(signed < 0.0, "{prop}: penetration sign {signed} for {gap_mm}");
        assert!(
            signed >= gap_mm * 0.5 - tol,
            "{prop}: witnessed depth {signed} deeper than overlap {gap_mm}"
        );
    } else {
        assert_close(prop, "signed_distance_mm", signed, gap_mm, tol);
    }
    if gap_mm < 0.0 {
        assert!(signed < 0.0, "{prop}: penetration sign {signed} for {gap_mm}");
    }
    let ca = floats(&out["closest_a"]);
    let cb = floats(&out["closest_b"]);
    assert_eq!(ca.len(), 3, "{prop}: closest_a length");
    assert_eq!(cb.len(), 3, "{prop}: closest_b length");
    assert!(ca.iter().chain(cb.iter()).all(|v| v.is_finite()), "{prop}: witnesses finite");
    if gap_mm >= 0.0 {
        let d = ((ca[0] - cb[0]).powi(2)
            + (ca[1] - cb[1]).powi(2)
            + (ca[2] - cb[2]).powi(2))
        .sqrt()
            * 1000.0;
        assert_close(prop, "closest witness distance mm", d, gap, tol);
    }
}

#[test]
fn p_bb_11_6_spatial_clearance_boxes_and_spheres_pbt() {
    let sb = Sandbox::new("t11-clear").unwrap();
    let session = "t11-clear";
    bb_property(
        "P-BB-11-6",
        6,
        gens::tuple((
            gens::bool(),
            gens::constant_from(vec![-150i32, -40, 0, 4, 9, 30, 200]),
            gens::u32_range(0..=2),
        )),
        |_cx, (sphere, gap_mm, axis)| {
            clearance_case(&sb, session, sphere, f64::from(gap_mm), axis as usize);
        },
    )
    .check();
    for sphere in [false, true] {
        for gap_mm in [-100.0, 0.0, 50.0] {
            clearance_case(&sb, session, sphere, gap_mm, 0);
        }
    }
}

// ---------------------------------------------------------------------------
// P-BB-11-7: spatial.section analytic box cuts, diagonal plane, miss, errors
// ---------------------------------------------------------------------------

const SECTION_SCRIPT: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let _ = s.box("Box", 2.0, 2.0, 2.0)?
    s.frame(0u32)?
}
"#;

#[test]
fn p_bb_11_7_spatial_section_box_plane_and_errors() {
    let sb = Sandbox::new("t11-section").unwrap();
    let session = "t11-section";
    let prop = "P-BB-11-7";
    reset_scene(&sb, session, 320, 180, prop);
    blood_run(&sb, session, SECTION_SCRIPT, &[], prop);
    bb_property(
        prop,
        8,
        gens::tuple((gens::u32_range(0..=2), gens::i32_range(-450..=450))),
        |_cx, (axis_idx, cut_mm)| {
            let axis = ["x", "y", "z"][axis_idx as usize];
            let value = f64::from(cut_mm) / 1000.0;
            let out = rpc(
                &sb,
                session,
                "spatial.section",
                &json!({"object": "Box", "axis": axis, "value": value, "frame": 0}),
                prop,
            );
            assert_eq!(out["object"], json!("Box"), "{prop}: object name");
            let normal = floats(&out["plane"]["normal"]);
            assert_eq!(normal.len(), 3, "{prop}: plane normal");
            for (i, &n) in normal.iter().enumerate() {
                if i == axis_idx as usize {
                    assert_close(prop, "plane normal component", n.abs(), 1.0, 1e-6);
                } else {
                    assert_close(prop, "plane normal off-axis", n, 0.0, 1e-6);
                }
            }
            assert_close(prop, "box section area", num(&out["area"]), 4.0, 1e-4);
            assert_close(prop, "box section perimeter", num(&out["perimeter"]), 8.0, 1e-4);
            assert_eq!(out["open_chains"], json!(0), "{prop}: open chains");
            let loops = out["loops"].as_array().expect("loops");
            assert_eq!(loops.len(), 1, "{prop}: one loop");
            let lp = &loops[0];
            assert_eq!(lp["kind"], json!("outer"), "{prop}: outer loop");
            assert_eq!(lp["closed"], json!(true), "{prop}: closed loop");
            assert_close(prop, "loop area", num(&lp["area"]), 4.0, 1e-4);
            assert_close(prop, "loop perimeter", num(&lp["perimeter"]), 8.0, 1e-4);
            assert!(lp["vertices"].as_array().unwrap().len() >= 4, "{prop}: vertices");
            let b = floats(&out["bounds_2d"]);
            assert_eq!(b.len(), 4, "{prop}: bounds_2d");
            let e0 = b[2] - b[0];
            let e1 = b[3] - b[1];
            assert!(
                (e0 - 2.0).abs() < 1e-4 && (e1 - 2.0).abs() < 1e-4,
                "{prop}: cut square extents {e0} x {e1}"
            );
        },
    )
    .check();

    let diag = rpc(
        &sb,
        session,
        "spatial.section",
        &json!({
            "object": "Box",
            "frame": 0,
            "plane": {"origin": [0.0, 0.0, 0.0], "normal": [1.0, 1.0, 0.0]},
        }),
        prop,
    );
    let sqrt2 = std::f64::consts::SQRT_2;
    assert_close(prop, "diagonal section area", num(&diag["area"]), 4.0 * sqrt2, 1e-4);
    assert_close(
        prop,
        "diagonal section perimeter",
        num(&diag["perimeter"]),
        2.0 * (2.0 * sqrt2 + 2.0),
        1e-4,
    );
    let loops = diag["loops"].as_array().expect("diagonal loops");
    assert_eq!(loops.len(), 1, "{prop}: diagonal one loop");
    assert_eq!(loops[0]["kind"], json!("outer"));
    assert_eq!(loops[0]["closed"], json!(true));
    let db = floats(&diag["bounds_2d"]);
    let mut dims = [db[2] - db[0], db[3] - db[1]];
    dims.sort_by(|a, b| a.total_cmp(b));
    assert_close(prop, "diagonal extent short", dims[0], 2.0, 1e-4);
    assert_close(prop, "diagonal extent long", dims[1], 2.0 * sqrt2, 1e-4);

    let miss = rpc(
        &sb,
        session,
        "spatial.section",
        &json!({"object": "Box", "axis": "z", "value": 5.0, "frame": 0}),
        prop,
    );
    assert_eq!(miss["area"], json!(0.0), "{prop}: miss area");
    assert_eq!(miss["perimeter"], json!(0.0), "{prop}: miss perimeter");
    assert_eq!(miss["open_chains"], json!(0), "{prop}: miss chains");
    assert_eq!(miss["loops"], json!([]), "{prop}: miss loops");
    assert!(miss["bounds_2d"].is_null(), "{prop}: miss bounds null");

    rpc_err(
        &sb,
        session,
        "spatial.section",
        &json!({"object": "Box", "axis": "w"}),
        prop,
        "VALIDATION_ERROR",
        2,
    );
    rpc_err(
        &sb,
        session,
        "spatial.section",
        &json!({"object": "Ghost", "axis": "z"}),
        prop,
        "VALIDATION_ERROR",
        2,
    );
    rpc_err(
        &sb,
        session,
        "spatial.section",
        &json!({"object": "Box", "plane": {"origin": [0.0, 0.0, 0.0], "normal": [0.0, 0.0, 0.0]}}),
        prop,
        "VALIDATION_ERROR",
        2,
    );
}

// ---------------------------------------------------------------------------
// P-BB-11-8: scene.lint clean/defect injection, baseline, allowlist, errors
// ---------------------------------------------------------------------------

const LINT_BASELINE_SCRIPT: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let bx = baku.arg_f32("bx", 1.5)
    let extra = baku.arg_u32("extra", 0u32)
    let _ = s.box("A", 2.0, 2.0, 2.0)?
    let _ = s.box("B", 2.0, 2.0, 2.0)?.at(bx, 0.0, 0.0)?
    if extra != 0u32 {
        let _ = s.box("C", 2.0, 2.0, 2.0)?.at(0.75, 1.75, 0.0)?
    }
    s.frame(0u32)?
}
"#;

fn build_lint_scene(sb: &Sandbox, session: &str, bx: f32, extra: u32, prop: &str) {
    reset_scene(sb, session, 640, 360, prop);
    blood_kv(
        sb,
        session,
        LINT_BASELINE_SCRIPT,
        &[("bx", format!("{bx:.6}")), ("extra", extra.to_string())],
        prop,
    );
}

#[test]
fn p_bb_11_8_scene_lint_baseline_allowlist_and_errors() {
    let sb = Sandbox::new("t11-baseline").unwrap();
    let session = "t11-baseline";
    let prop = "P-BB-11-8";

    // Clean separated boxes: no findings.
    build_lint_scene(&sb, session, 2.1, 0, prop);
    let clean = rpc(
        &sb,
        session,
        "scene.lint",
        &json!({"include_static": true}),
        prop,
    );
    assert_eq!(clean["ok"], json!(true));
    assert_eq!(clean["errors"], json!(0), "{prop}: clean errors");
    assert_eq!(clean["warnings"], json!(0), "{prop}: clean warnings");
    assert_eq!(clean["findings"], json!([]), "{prop}: clean findings");

    // Inject a 500 mm crossing.
    build_lint_scene(&sb, session, 1.5, 0, prop);
    let clipped = rpc(
        &sb,
        session,
        "scene.lint",
        &json!({"include_static": true}),
        prop,
    );
    assert_eq!(clipped["errors"], json!(1), "{prop}: clipping error");
    let rows = kind_rows(&clipped, "clipping");
    assert_eq!(rows.len(), 1);
    assert_eq!(rows[0]["objects"], json!(["A", "B"]));
    assert_close(prop, "clipping depth", num(&rows[0]["depth_mm"]["max"]), 500.0, 0.01);

    // Save a baseline snapshot and verify its on-disk format.
    let baseline = sb.path("lint-baseline.json");
    let baseline_s = baseline.to_string_lossy().into_owned();
    let saved = rpc(
        &sb,
        session,
        "scene.lint",
        &json!({"include_static": true, "save_baseline": baseline_s}),
        prop,
    );
    assert_eq!(saved["errors"], json!(1), "{prop}: save baseline errors");
    let file: Value = serde_json::from_slice(&fs::read(&baseline).unwrap()).unwrap();
    assert_eq!(file["version"], json!(2), "{prop}: baseline version");
    let entries = file["entries"].as_array().expect("baseline entries");
    assert!(!entries.is_empty(), "{prop}: baseline entries");
    let known = entries
        .iter()
        .find(|entry| {
            entry[0]["kind"] == json!("clipping") && entry[0]["objects"] == json!(["A", "B"])
        })
        .expect("baseline clipping A-B entry");
    assert_close(prop, "baseline clipping value", num(&known[1]), 500.0, 0.01);
    assert_eq!(known[2], json!(true), "{prop}: baseline error flag");

    // Unchanged scene against the baseline: nothing new.
    let unchanged = rpc(
        &sb,
        session,
        "scene.lint",
        &json!({"include_static": true, "baseline": baseline_s}),
        prop,
    );
    assert_eq!(unchanged["ok"], json!(true), "{prop}: unchanged ok");
    assert_eq!(unchanged["errors"], json!(0), "{prop}: unchanged errors");
    assert_eq!(unchanged["warnings"], json!(0), "{prop}: unchanged warnings");
    assert_eq!(unchanged["findings"], json!([]), "{prop}: unchanged findings");

    // Add C, crossing A and B by 250 mm each: two new findings, B-C allowlisted.
    build_lint_scene(&sb, session, 1.5, 1, prop);
    let grown = rpc(
        &sb,
        session,
        "scene.lint",
        &json!({"include_static": true, "baseline": baseline_s}),
        prop,
    );
    let grown_rows = grown["findings"].as_array().unwrap();
    assert_eq!(grown_rows.len(), 2, "{prop}: two new crossings {grown}");
    for pair in [["A", "C"], ["B", "C"]] {
        let row = grown_rows
            .iter()
            .find(|r| r["objects"] == json!(pair))
            .unwrap_or_else(|| panic!("{prop}: missing pair {pair:?} in {grown}"));
        assert_eq!(row["kind"], json!("clipping"));
        assert_eq!(row["change"], json!("new"), "{prop}: pair {pair:?} is new");
        assert_close(prop, "new pair depth", num(&row["depth_mm"]["max"]), 250.0, 0.01);
    }
    let allowed = rpc(
        &sb,
        session,
        "scene.lint",
        &json!({
            "include_static": true,
            "baseline": baseline_s,
            "allowlist": [{"a": "C", "b": "B", "reason": "bolted"}],
        }),
        prop,
    );
    let allowed_rows = allowed["findings"].as_array().unwrap();
    assert_eq!(allowed_rows.len(), 1, "{prop}: allowlist removes B-C {allowed}");
    assert_eq!(allowed_rows[0]["objects"], json!(["A", "C"]));

    // Move B deeper (750 mm): the known pair is reported as increased.
    build_lint_scene(&sb, session, 1.25, 0, prop);
    let worse = rpc(
        &sb,
        session,
        "scene.lint",
        &json!({"include_static": true, "baseline": baseline_s, "objects": ["A", "B"]}),
        prop,
    );
    let worse_rows = kind_rows(&worse, "clipping");
    assert_eq!(worse_rows.len(), 1, "{prop}: one worse finding {worse}");
    assert_eq!(worse_rows[0]["change"], json!("increased"));
    assert_close(prop, "previous depth", num(&worse_rows[0]["previous_value"]), 500.0, 0.01);
    assert_close(prop, "worse depth", num(&worse_rows[0]["depth_mm"]["max"]), 750.0, 0.01);

    rpc_err(
        &sb,
        session,
        "scene.lint",
        &json!({"baseline": sb.path("missing-baseline.json").to_string_lossy()}),
        prop,
        "VALIDATION_ERROR",
        2,
    );
    let old = sb.path("old-baseline.json");
    fs::write(&old, r#"{"version":9,"entries":[]}"#).unwrap();
    rpc_err(
        &sb,
        session,
        "scene.lint",
        &json!({"baseline": old.to_string_lossy()}),
        prop,
        "VALIDATION_ERROR",
        2,
    );
}

// ---------------------------------------------------------------------------
// P-BB-11-9: multi-camera shot cuts vs .glide() interpolation in Workbench
// ---------------------------------------------------------------------------

const CUT_SCRIPT: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let _ = s.box("Box", 1.5, 1.5, 1.5)?
    let _ = s.sphere("Ball", 0.5, 24u32)?.at(1.4, 0.0, 0.5)?
    s.frame_range(1i32, 8i32)?
    s.shot(baku.Shot { frame: 1u32, name: "Wide", camera: baku.camera(35.0).at(0.0, -7.0, 1.0).look_at(0.0, 0.0, 0.0) })?
    s.shot(baku.Shot { frame: 5u32, name: "Close", camera: baku.camera(85.0).at(0.0, -2.4, 0.5).look_at(0.0, 0.0, 0.0) })?
    s.frame(1u32)?
}
"#;

const GLIDE_SCRIPT: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let _ = s.box("Box", 1.5, 1.5, 1.5)?
    let _ = s.sphere("Ball", 0.5, 24u32)?.at(1.2, 0.0, 0.5)?
    s.frame_range(1i32, 8i32)?
    s.shot(baku.Shot { frame: 1u32, name: "Start", camera: baku.camera(50.0).at(-2.0, -6.0, 1.0).look_at(0.0, 0.0, 0.0) })?
    s.shot(baku.Shot { frame: 5u32, name: "Drift", camera: baku.camera(50.0).at(2.0, -6.0, 1.0).look_at(0.0, 0.0, 0.0).glide() })?
    s.frame(1u32)?
}
"#;

fn workbench_png(
    sb: &Sandbox,
    session: &str,
    rel: &str,
    frame: u32,
    prop: &str,
) -> OracleImage {
    let path = sb.path(rel);
    let out = sb
        .ba_json(
            session,
            "render.frame",
            &json!({
                "path": path.to_string_lossy(),
                "preset": "workbench",
                "width": 64,
                "height": 48,
                "frame": frame,
                "attach": "none",
            }),
        )
        .unwrap();
    out.assert_ok(prop);
    let img = read_image(&path).unwrap();
    assert_eq!((img.width, img.height), (64, 48), "{prop}: workbench dims");
    img
}

#[test]
fn p_bb_11_9_multi_camera_shot_cut_and_glide_renders() {
    let sb = Sandbox::new("t11-shots").unwrap();
    let session = "t11-shots";
    let prop = "P-BB-11-9";

    reset_scene(&sb, session, 64, 48, prop);
    blood_run(&sb, session, CUT_SCRIPT, &[], prop);
    let inspect = rpc(&sb, session, "scene.inspect", &json!({}), prop);
    let shots = inspect["shots"].as_array().expect("shots");
    assert!(shots.len() >= 2, "{prop}: shot list {shots:?}");
    assert_eq!(shots[0]["name"], json!("Wide"));
    assert_eq!(shots[0]["frame_start"], json!(1));
    assert_eq!(shots[1]["name"], json!("Close"));
    assert_eq!(shots[1]["frame_start"], json!(5));
    let cut_f1 = workbench_png(&sb, session, "cut_f1.png", 1, prop);
    let cut_f4 = workbench_png(&sb, session, "cut_f4.png", 4, prop);
    let cut_f5 = workbench_png(&sb, session, "cut_f5.png", 5, prop);
    let cut_f6 = workbench_png(&sb, session, "cut_f6.png", 6, prop);
    let same_before = oracle_image_diff(&cut_f1, &cut_f4).unwrap();
    assert!(
        same_before.mae < 1.0 && same_before.changed_frac < 0.005,
        "{prop}: hard cut must keep Wide before marker 5: {same_before:?}"
    );
    let across_cut = oracle_image_diff(&cut_f4, &cut_f5).unwrap();
    assert!(
        across_cut.changed_frac > 0.05 || across_cut.mae > 3.0,
        "{prop}: cut boundary must change pixels: {across_cut:?}"
    );
    let after_cut = oracle_image_diff(&cut_f5, &cut_f6).unwrap();
    assert!(
        after_cut.mae < 1.0 && after_cut.changed_frac < 0.005,
        "{prop}: Close shot persists after cut: {after_cut:?}"
    );

    // Glide interpolates from Start to Drift across frames 1..=5.
    reset_scene(&sb, session, 64, 48, prop);
    blood_run(&sb, session, GLIDE_SCRIPT, &[], prop);
    let g1 = workbench_png(&sb, session, "glide_f1.png", 1, prop);
    let g4 = workbench_png(&sb, session, "glide_f4.png", 4, prop);
    let g5 = workbench_png(&sb, session, "glide_f5.png", 5, prop);
    let start_end = oracle_image_diff(&g1, &g5).unwrap();
    assert!(
        start_end.changed_frac > 0.05 || start_end.mae > 3.0,
        "{prop}: glide endpoints must differ: {start_end:?}"
    );
    let moved = oracle_image_diff(&g1, &g4).unwrap();
    assert!(
        moved.changed_frac > 0.005 || moved.mae > 0.5,
        "{prop}: glide must move camera before frame 5: {moved:?}"
    );
    let tail = oracle_image_diff(&g4, &g5).unwrap();
    assert!(
        tail.mae < start_end.mae * 0.7,
        "{prop}: glide frame 4 should be near end frame: tail={tail:?} full={start_end:?}"
    );
}

// ---------------------------------------------------------------------------
// P-BB-11-10: Cycles lighting brightness, color, temperature, sky, visibility
// ---------------------------------------------------------------------------

const LIGHT_SCRIPT: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let energy = baku.arg_f32("energy", 120.0)
    let r = baku.arg_f32("r", 1.0)
    let g = baku.arg_f32("g", 1.0)
    let b = baku.arg_f32("b", 1.0)
    let temp = baku.arg_f32("temp", 0.0)
    let _ = s.sky(0.0, 0.0, 0.0)?
    let mat = s.material("M", baku.pbr(0.78, 0.78, 0.78, 0.0, 0.6))?
    let _ = s.box("Box", 1.4, 1.4, 1.4)?.at(0.0, 0.0, 0.0)?.mat(mat)?
    s.shot(baku.Shot { frame: 0u32, name: "Main", camera: baku.camera(50.0).at(0.0, -4.5, 1.0).look_at(0.0, 0.0, 0.0) })?
    if temp > 0.0 {
        let lamp = s.light(baku.area(energy, 1.2).at(2.0, -2.5, 2.8).look_at(0.0, 0.0, 0.0).temperature(temp))?
        let _ = lamp.hide_from_camera()?
    } else {
        let lamp = s.light(baku.area(energy, 1.2).at(2.0, -2.5, 2.8).look_at(0.0, 0.0, 0.0).color(r, g, b))?
        let _ = lamp.hide_from_camera()?
    }
    s.frame(0u32)?
}
"#;

const SKY_SCRIPT: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let mode = baku.arg_u32("mode", 0u32)
    let r = baku.arg_f32("r", 0.05)
    let g = baku.arg_f32("g", 0.10)
    let b = baku.arg_f32("b", 0.35)
    let mat = s.material("M", baku.pbr(0.78, 0.78, 0.78, 0.0, 0.6))?
    let _ = s.box("Box", 1.4, 1.4, 1.4)?.at(0.0, 0.0, 0.0)?.mat(mat)?
    s.shot(baku.Shot { frame: 0u32, name: "Main", camera: baku.camera(50.0).at(0.0, -4.5, 1.0).look_at(0.0, 0.0, 0.0) })?
    if mode == 0u32 {
        let _ = s.sky(0.0, 0.0, 0.0)?
    }
    if mode == 1u32 {
        let _ = s.sky(r, g, b)?
    }
    if mode == 2u32 {
        let _ = s.atmosphere(0.35, 0.0, 1.0, 1.0)?
    }
    s.frame(0u32)?
}
"#;

const VIS_SCRIPT: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let visible = baku.arg_u32("visible", 1u32)
    let _ = s.sky(0.0, 0.0, 0.0)?
    let mat = s.material("M", baku.pbr(0.78, 0.78, 0.78, 0.0, 0.6))?
    let _ = s.box("Box", 1.4, 1.4, 1.4)?.at(0.0, 0.0, 0.0)?.mat(mat)?
    s.shot(baku.Shot { frame: 0u32, name: "Main", camera: baku.camera(50.0).at(0.0, -6.0, 1.0).look_at(0.0, 0.0, 0.2) })?
    let key = s.light(baku.area(140.0, 1.4).at(1.5, -3.0, 2.5).look_at(0.0, 0.0, 0.0))?
    let _ = key.hide_from_camera()?
    if visible != 0u32 {
        let beacon = s.light(baku.area(80.0, 4.0).at(0.0, 3.5, 1.0).look_at(0.0, 0.0, 0.5))?
        let _ = beacon.show_in_camera()?
    } else {
        let beacon = s.light(baku.area(80.0, 4.0).at(0.0, 3.5, 1.0).look_at(0.0, 0.0, 0.5))?
        let _ = beacon.hide_from_camera()?
    }
    s.frame(0u32)?
}
"#;

fn light_args(energy: f32, color: [f32; 3], temp: f32) -> Vec<(&'static str, String)> {
    vec![
        ("energy", format!("{energy:.4}")),
        ("r", format!("{:.4}", color[0])),
        ("g", format!("{:.4}", color[1])),
        ("b", format!("{:.4}", color[2])),
        ("temp", format!("{temp:.4}")),
    ]
}

fn cycles_png(sb: &Sandbox, session: &str, rel: &str, prop: &str) -> OracleImage {
    let path = sb.path(rel);
    let out = sb
        .ba_json(
            session,
            "render.frame",
            &json!({
                "path": path.to_string_lossy(),
                "engine": "CYCLES",
                "device": "CPU",
                "width": 64,
                "height": 48,
                "samples": 8,
                "denoise": false,
                "frame": 0,
                "attach": "none",
            }),
        )
        .unwrap();
    out.assert_ok(prop);
    let img = read_image(&path).unwrap();
    assert_eq!((img.width, img.height), (64, 48), "{prop}: cycles dims");
    img
}

fn cycles_light_png(
    sb: &Sandbox,
    session: &str,
    args: &[(&str, String)],
    rel: &str,
    prop: &str,
) -> OracleImage {
    reset_scene(sb, session, 64, 48, prop);
    blood_kv(sb, session, LIGHT_SCRIPT, args, prop);
    cycles_png(sb, session, rel, prop)
}

#[test]
fn p_bb_11_10_lighting_brightness_color_sky_and_visibility() {
    if require_cycles("P-BB-11-10").is_none() {
        return;
    }
    let sb = Sandbox::new("t11-light").unwrap();
    let session = "t11-light";
    let prop = "P-BB-11-10";
    let white = [1.0f32, 1.0, 1.0];

    let low = cycles_light_png(&sb, session, &light_args(60.0, white, 0.0), "low.png", prop);
    let high = cycles_light_png(&sb, session, &light_args(480.0, white, 0.0), "high.png", prop);
    assert!(
        low.non_black_frac > 0.02 && low.mean_luma > 0.05,
        "{prop}: low light image should be lit (non_black={}, mean_luma={})",
        low.non_black_frac,
        low.mean_luma
    );
    assert!(
        high.mean_luma > low.mean_luma * 1.25 + 1.0,
        "{prop}: higher wattage must brighten: low={} high={}",
        low.mean_luma,
        high.mean_luma
    );

    let red = cycles_light_png(
        &sb,
        session,
        &light_args(240.0, [1.0, 0.0, 0.0], 0.0),
        "red.png",
        prop,
    );
    assert!(
        red.mean_rgb[0] > red.mean_rgb[2] * 1.5 + 1.0
            && red.mean_rgb[0] > red.mean_rgb[1] * 1.5 + 1.0,
        "{prop}: red light must be red-dominant: rgb={:?}",
        red.mean_rgb
    );

    let warm = cycles_light_png(&sb, session, &light_args(240.0, white, 2000.0), "warm.png", prop);
    let cool = cycles_light_png(
        &sb,
        session,
        &light_args(240.0, white, 12000.0),
        "cool.png",
        prop,
    );
    assert!(
        warm.mean_rgb[0] > warm.mean_rgb[2] * 1.15 + 0.5,
        "{prop}: 2000K should be warm: rgb={:?}",
        warm.mean_rgb
    );
    assert!(
        cool.mean_rgb[2] > cool.mean_rgb[0] * 1.05 + 0.5,
        "{prop}: 12000K should be cool: rgb={:?}",
        cool.mean_rgb
    );

    // Sky and atmosphere worlds.
    reset_scene(&sb, session, 64, 48, prop);
    blood_kv(
        &sb,
        session,
        SKY_SCRIPT,
        &[("mode", "0".into())],
        prop,
    );
    let black = cycles_png(&sb, session, "sky_black.png", prop);
    assert!(
        black.mean_luma < 2.0,
        "{prop}: black sky with no lights must stay dark: {}",
        black.mean_luma
    );
    reset_scene(&sb, session, 64, 48, prop);
    blood_kv(
        &sb,
        session,
        SKY_SCRIPT,
        &[
            ("mode", "1".into()),
            ("r", "0.05".into()),
            ("g", "0.10".into()),
            ("b", "0.35".into()),
        ],
        prop,
    );
    let sky = cycles_png(&sb, session, "sky_blue.png", prop);
    assert!(
        sky.mean_rgb[2] > sky.mean_rgb[0] * 1.4 + 1.0,
        "{prop}: blue sky must be blue-dominant: rgb={:?}",
        sky.mean_rgb
    );
    assert!(
        sky.mean_luma > black.mean_luma + 1.0,
        "{prop}: sky must brighten over black world: black={} sky={}",
        black.mean_luma,
        sky.mean_luma
    );
    reset_scene(&sb, session, 64, 48, prop);
    blood_kv(&sb, session, SKY_SCRIPT, &[("mode", "2".into())], prop);
    let atmo = cycles_png(&sb, session, "sky_atmo.png", prop);
    assert!(
        atmo.mean_luma > black.mean_luma + 0.5 && atmo.non_black_frac > 0.3,
        "{prop}: atmosphere sky must render: mean={} non_black={}",
        atmo.mean_luma,
        atmo.non_black_frac
    );

    // Area light visibility to camera rays.
    reset_scene(&sb, session, 64, 48, prop);
    blood_kv(&sb, session, VIS_SCRIPT, &[("visible", "0".into())], prop);
    let hidden = cycles_png(&sb, session, "vis_hidden.png", prop);
    reset_scene(&sb, session, 64, 48, prop);
    blood_kv(&sb, session, VIS_SCRIPT, &[("visible", "1".into())], prop);
    let shown = cycles_png(&sb, session, "vis_shown.png", prop);
    assert!(
        hidden.non_black_frac > 0.02 && hidden.mean_luma > 0.05,
        "{prop}: hidden light must still light the box: mean={} non_black={}",
        hidden.mean_luma,
        hidden.non_black_frac
    );
    assert!(
        shown.mean_luma > hidden.mean_luma * 1.2 + 1.0,
        "{prop}: visible area light must add camera brightness: hidden={} shown={}",
        hidden.mean_luma,
        shown.mean_luma
    );
}

// ---------------------------------------------------------------------------
// GPU-required property (only runs with --gpu)
// ---------------------------------------------------------------------------

#[test]
#[ignore = "gpu"]
fn gpu_bb_11_14_cycles_gpu_red_light_order() {
    require_gpu("P-BB-11-14");
    if require_cycles("P-BB-11-14").is_none() {
        return;
    }
    let sb = Sandbox::new_gpu("t11-gpu").unwrap();
    let session = "t11-gpu";
    let prop = "P-BB-11-14";
    reset_scene(&sb, session, 64, 48, prop);
    blood_kv(
        &sb,
        session,
        LIGHT_SCRIPT,
        &light_args(250.0, [1.0, 0.0, 0.0], 0.0),
        prop,
    );
    let path = sb.path("gpu_red.png");
    let out = sb
        .ba_json(
            session,
            "render.frame",
            &json!({
                "path": path.to_string_lossy(),
                "engine": "CYCLES",
                "device": "GPU",
                "width": 64,
                "height": 48,
                "samples": 2,
                "denoise": false,
                "frame": 0,
                "attach": "none",
            }),
        )
        .unwrap();
    out.assert_ok(prop);
    let img = read_image(&path).unwrap();
    assert_eq!((img.width, img.height), (64, 48));
    assert!(
        img.mean_rgb[0] > img.mean_rgb[2] * 1.5 + 1.0,
        "{prop}: GPU red light must be red-dominant: rgb={:?}",
        img.mean_rgb
    );
    assert!(
        img.non_black_frac > 0.02,
        "{prop}: GPU render must not be blank: non_black={}",
        img.non_black_frac
    );
}
