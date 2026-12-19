//! Native properties over ba-imaging's float look-dev probes (image.diff and image.stats).
//!
//!   P-PRB-1  diff identity: diff(x, x) has zero mae/rmse/max_delta, no PSNR (infinite), SSIM
//!            exactly 1, IoU 1 and no worst tile, with or without non-finite pixels.
//!   P-PRB-2  diff symmetry and triangle inequality: mae, rmse, ssim and max_delta are
//!            symmetric, the signed biases flip, and mae/rmse obey the triangle inequality.
//!   P-PRB-3  diff against an independent reference: mae, rmse, bias, over-threshold share and
//!            the worst tile equal a direct f64 evaluation; a mask limits every one of them.
//!   P-PRB-4  silhouette IoU is exact for rectangle pairs given as masks, as alpha and as an
//!            id AOV value.
//!   P-PRB-5  SSIM equals a direct evaluation of Wang et al.'s windowed formula.
//!   P-PRB-6  stats invariants: a flat image has zero std and zero high-pass RMS; a checkerboard
//!            has high-pass RMS above zero; y = a*x + b moves the mean, scales std and high-pass
//!            RMS by a and leaves the high-pass RMS untouched by b.
//!   P-PRB-7  stats percentiles are nearest-rank order statistics; regions tile the whole.
//!   P-PRB-8  EXR HALF and FLOAT round-trips are bit-exact for representable values, a single
//!            channel loads as grey, and NaN/Inf pixels are counted and never reach a statistic.

use ba_imaging::probe::{
    DiffOptions, Frame, Region, Space, StatsOptions, diff, grid_regions, load, mask_from, stats,
    write_exr,
};
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use tear_pbt::prelude::*;

static NEXT_TEMP: AtomicU64 = AtomicU64::new(0);

struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> Self {
        let seq = NEXT_TEMP.fetch_add(1, Ordering::Relaxed);
        let dir =
            std::env::temp_dir().join(format!("ba-tear-probe-{tag}-{}-{seq}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("create per-case temp dir");
        Self(dir)
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// SplitMix64: the cases' own pixel source, independent of the crate under test.
fn mix(mut z: u64) -> u64 {
    z = z.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// A value in 0..1 on a 1/1024 grid: exact in HALF and in f32 sums.
fn unit(seed: u64, i: u64) -> f32 {
    (mix(seed ^ i.wrapping_mul(0x1000_0000_01B3)) % 1025) as f32 / 1024.
}

fn image(w: u32, h: u32, seed: u64, space: Space) -> Frame {
    let rgb = (0..u64::from(w * h))
        .map(|i| {
            [
                unit(seed, 3 * i),
                unit(seed, 3 * i + 1),
                unit(seed, 3 * i + 2),
            ]
        })
        .collect();
    Frame::new(w, h, space, rgb).expect("frame")
}

fn luma(p: [f32; 3]) -> f64 {
    f64::from(0.2126f32 * p[0] + 0.7152f32 * p[1] + 0.0722f32 * p[2])
}

fn close(a: f64, b: f64, tolerance: f64) -> bool {
    (a - b).abs() <= tolerance
}

fn size_gen() -> Gen<(u32, u32, u64)> {
    r#gen::tuple((
        r#gen::u32_range(12..=48),
        r#gen::u32_range(12..=40),
        r#gen::u64_range(0..=u64::MAX),
    ))
}

#[tear_pbt::test(profile = "pr")]
fn p_prb_1_identity() {
    property(
        r#gen::tuple((size_gen(), r#gen::usize_range(0..=3))),
        |cx, ((w, h, seed), bad)| {
            cx.collect(if bad == 0 { "finite" } else { "nonfinite" });
            let mut x = image(
                w,
                h,
                seed,
                if seed % 2 == 0 {
                    Space::Display
                } else {
                    Space::Linear
                },
            );
            for k in 0..bad {
                let i = (mix(seed ^ k as u64) % u64::from(w * h)) as usize;
                x.rgb[i] = [
                    [f32::NAN, 0., 0.],
                    [0., f32::INFINITY, 0.],
                    [0., 0., f32::NEG_INFINITY],
                ][k % 3];
            }
            let x = Frame::new(w, h, x.space, x.rgb).unwrap();
            let d = diff(&x, &x, None, None, &DiffOptions::default()).unwrap();
            assert_eq!(
                (d.mae, d.rmse, d.max_delta, d.over_threshold_pct),
                (0., 0., 0., 0.)
            );
            assert_eq!(d.psnr_db, None, "P-PRB-1: infinite PSNR is null");
            assert_eq!(d.ssim, 1., "P-PRB-1: SSIM of an image with itself");
            assert_eq!(d.iou.value, 1.);
            assert_eq!(d.bias_rgb, [0.; 3]);
            assert!(d.tiles.is_empty());
            assert_eq!(d.pixels + x.nonfinite, u64::from(w * h));
            assert_eq!(d.identical, x.nonfinite == 0);
        },
    )
    .property_id("P-PRB-1")
    .title("image.diff of an image with itself")
    .check();
}

#[tear_pbt::test(profile = "pr")]
fn p_prb_2_symmetry_and_triangle() {
    property(size_gen(), |_, (w, h, seed)| {
        let [a, b, c] = [1, 2, 3].map(|k| image(w, h, mix(seed ^ k), Space::Display));
        let o = DiffOptions::default();
        let (ab, ba) = (
            diff(&a, &b, None, None, &o).unwrap(),
            diff(&b, &a, None, None, &o).unwrap(),
        );
        assert_eq!(
            (ab.mae, ab.rmse, ab.max_delta, ab.ssim, ab.psnr_db),
            (ba.mae, ba.rmse, ba.max_delta, ba.ssim, ba.psnr_db),
            "P-PRB-2: symmetry"
        );
        assert_eq!(ab.over_threshold_pct, ba.over_threshold_pct);
        for ch in 0..3 {
            assert_eq!(ab.bias_rgb[ch], -ba.bias_rgb[ch], "P-PRB-2: bias flips");
        }
        assert_eq!(ab.bias_luma, -ba.bias_luma);
        let (bc, ac) = (
            diff(&b, &c, None, None, &o).unwrap(),
            diff(&a, &c, None, None, &o).unwrap(),
        );
        // Each figure is rounded to 1e-6.
        assert!(ac.mae <= ab.mae + bc.mae + 3e-6, "P-PRB-2: mae triangle");
        assert!(
            ac.rmse <= ab.rmse + bc.rmse + 3e-6,
            "P-PRB-2: rmse triangle"
        );
        assert!(ab.ssim < 1. && ab.ssim > -1.);
    })
    .property_id("P-PRB-2")
    .title("image.diff symmetry and triangle inequality")
    .check();
}

#[tear_pbt::test(profile = "pr")]
fn p_prb_3_reference_evaluation_and_mask() {
    let case = r#gen::tuple((
        size_gen(),
        r#gen::u32_range(1..=6),
        r#gen::u32_range(1..=6),
        r#gen::u32_range(0..=3),
    ));
    property(case, |cx, ((w, h, seed), cols, rows, masked)| {
        cx.collect(if masked == 0 { "unmasked" } else { "masked" });
        let (a, b) = (
            image(w, h, seed, Space::Linear),
            image(w, h, mix(seed), Space::Linear),
        );
        let roi: Option<Vec<bool>> = (masked != 0).then(|| {
            (0..u64::from(w * h))
                .map(|i| mix(seed ^ i) % 4 < u64::from(masked))
                .collect()
        });
        let options = DiffOptions {
            threshold: 0.25,
            grid: [cols, rows],
            worst_tiles: 1,
            ..Default::default()
        };
        let d = diff(&a, &b, roi.as_deref(), None, &options).unwrap();
        let edge = |i: u32, count: u32, size: u32| {
            (u64::from(i) * u64::from(size) / u64::from(count)) as u32
        };
        let (mut n, mut abs, mut sq, mut over, mut max) = (0u64, 0f64, 0f64, 0u64, 0f64);
        let (mut bias, mut bias_luma) = ([0f64; 3], 0f64);
        let mut tiles = vec![(0f64, 0u64); (cols * rows) as usize];
        for y in 0..h {
            for x in 0..w {
                let i = (y * w + x) as usize;
                if roi.as_ref().is_some_and(|m| !m[i]) {
                    continue;
                }
                let col = (0..cols).find(|c| edge(c + 1, cols, w) > x).unwrap();
                let row = (0..rows).find(|r| edge(r + 1, rows, h) > y).unwrap();
                let mut worst = 0f64;
                for (ch, bias) in bias.iter_mut().enumerate() {
                    let delta = f64::from(a.rgb[i][ch]) - f64::from(b.rgb[i][ch]);
                    abs += delta.abs();
                    sq += delta * delta;
                    *bias += delta;
                    worst = worst.max(delta.abs());
                    tiles[(row * cols + col) as usize].0 += delta.abs();
                }
                tiles[(row * cols + col) as usize].1 += 1;
                bias_luma += luma(a.rgb[i]) - luma(b.rgb[i]);
                over += u64::from(worst > 0.25);
                max = max.max(worst);
                n += 1;
            }
        }
        assert_eq!(d.pixels, n);
        if n == 0 {
            assert_eq!((d.mae, d.rmse), (0., 0.));
            return;
        }
        let count = n as f64;
        assert!(
            close(d.mae, abs / (3. * count), 1e-6),
            "P-PRB-3: mae {} vs {}",
            d.mae,
            abs / (3. * count)
        );
        assert!(close(d.rmse, (sq / (3. * count)).sqrt(), 1e-6));
        assert!(close(
            d.psnr_db.unwrap(),
            -10. * (sq / (3. * count)).log10(),
            1e-4
        ));
        assert!(close(d.max_delta, max, 1e-6));
        assert!(close(
            d.over_threshold_pct,
            100. * over as f64 / count,
            1e-6
        ));
        for (got, sum) in d.bias_rgb.iter().zip(bias) {
            assert!(close(*got, sum / count, 1e-6));
        }
        assert!(close(d.bias_luma, bias_luma / count, 1e-5));
        let best = tiles
            .iter()
            .filter(|t| t.1 > 0)
            .map(|t| t.0 / (3 * t.1) as f64)
            .fold(0., f64::max);
        assert!(
            close(d.tiles[0].mae, best, 1e-6),
            "P-PRB-3: the worst tile is the grid's largest mae"
        );
    })
    .property_id("P-PRB-3")
    .title("image.diff norms, bias and worst tile against a direct evaluation")
    .check();
}

#[tear_pbt::test(profile = "pr")]
fn p_prb_4_silhouette_iou() {
    let rect = || {
        r#gen::tuple((
            r#gen::u32_range(1..=20),
            r#gen::u32_range(1..=20),
            r#gen::u32_range(1..=19),
            r#gen::u32_range(1..=19),
        ))
    };
    property(
        r#gen::tuple((rect(), rect(), r#gen::u32_range(0..=2))),
        |cx, (p, q, mode)| {
            cx.collect(["masks", "alpha", "id"][mode as usize]);
            let (w, h) = (42u32, 42u32);
            let inside = |(x0, y0, rw, rh): (u32, u32, u32, u32), i: u32| {
                let (x, y) = (i % w, i / w);
                (x0..x0 + rw).contains(&x) && (y0..y0 + rh).contains(&y)
            };
            let (a, r): (Vec<bool>, Vec<bool>) =
                (0..w * h).map(|i| (inside(p, i), inside(q, i))).unzip();
            let both = a.iter().zip(&r).filter(|(a, r)| **a && **r).count() as f64;
            let either = a.iter().zip(&r).filter(|(a, r)| **a || **r).count() as f64;
            let flat = Frame::new(w, h, Space::Display, vec![[0.5; 3]; (w * h) as usize]).unwrap();
            let options = DiffOptions::default();
            let got = match mode {
                0 => {
                    diff(&flat, &flat, None, Some((&a, &r)), &options)
                        .unwrap()
                        .iou
                }
                1 => {
                    let with = |m: &[bool]| Frame {
                        alpha: Some(m.iter().map(|v| f32::from(u8::from(*v))).collect()),
                        ..flat.clone()
                    };
                    diff(&with(&a), &with(&r), None, None, &options)
                        .unwrap()
                        .iou
                }
                _ => {
                    // An id AOV: the shape holds 7, everything else another object's 3.
                    let ids = |m: &[bool]| {
                        Frame::new(
                            w,
                            h,
                            Space::Linear,
                            m.iter().map(|v| [if *v { 7. } else { 3. }; 3]).collect(),
                        )
                        .unwrap()
                    };
                    let (ma, mr) = (
                        mask_from(&ids(&a), Some(7.), (w, h)).unwrap(),
                        mask_from(&ids(&r), Some(7.), (w, h)).unwrap(),
                    );
                    assert_eq!(
                        (&ma, &mr),
                        (&a, &r),
                        "P-PRB-4: id_value selects exactly its pixels"
                    );
                    diff(&flat, &flat, None, Some((&ma, &mr)), &options)
                        .unwrap()
                        .iou
                }
            };
            assert_eq!(got.value, both / either, "P-PRB-4: IoU");
            assert_eq!(got.source, ["mask", "alpha", "mask"][mode as usize]);
            assert!(close(
                got.actual_pct,
                100. * a.iter().filter(|v| **v).count() as f64 / f64::from(w * h),
                1e-9
            ));
        },
    )
    .property_id("P-PRB-4")
    .title("silhouette IoU from masks, alpha and an id AOV")
    .check();
}

#[tear_pbt::test(profile = "pr")]
fn p_prb_5_ssim_reference() {
    property(
        r#gen::tuple((
            r#gen::u32_range(12..=28),
            r#gen::u32_range(12..=24),
            r#gen::u64_range(0..=u64::MAX),
        )),
        |_, (w, h, seed)| {
            let a = image(w, h, seed, Space::Display);
            // A blurred, shifted copy: correlated, so the covariance term matters.
            let mut b = a.clone();
            for i in 1..b.rgb.len() {
                for ch in 0..3 {
                    b.rgb[i][ch] = 0.5 * a.rgb[i][ch] + 0.4 * a.rgb[i - 1][ch] + 0.05;
                }
            }
            let got = diff(&a, &b, None, None, &DiffOptions::default())
                .unwrap()
                .ssim;
            let taps: Vec<f64> = {
                let raw: Vec<f64> = (-5..=5)
                    .map(|k| (-f64::from(k * k) / (2. * 1.5 * 1.5)).exp())
                    .collect();
                let sum: f64 = raw.iter().sum();
                raw.iter().map(|v| v / sum).collect()
            };
            let (la, lb): (Vec<f64>, Vec<f64>) = a
                .rgb
                .iter()
                .zip(&b.rgb)
                .map(|(p, q)| (luma(*p), luma(*q)))
                .unzip();
            let at = |plane: &[f64], x: i64, y: i64| {
                plane[(y.clamp(0, i64::from(h) - 1) * i64::from(w) + x.clamp(0, i64::from(w) - 1))
                    as usize]
            };
            let (c1, c2) = (0.01f64.powi(2), 0.03f64.powi(2));
            let mut total = 0.;
            for y in 0..i64::from(h) {
                for x in 0..i64::from(w) {
                    let (mut ma, mut mb, mut aa, mut bb, mut ab) = (0., 0., 0., 0., 0.);
                    for (j, tj) in taps.iter().enumerate() {
                        for (i, ti) in taps.iter().enumerate() {
                            let (p, q) = (
                                at(&la, x + i as i64 - 5, y + j as i64 - 5),
                                at(&lb, x + i as i64 - 5, y + j as i64 - 5),
                            );
                            let t = ti * tj;
                            ma += t * p;
                            mb += t * q;
                            aa += t * p * p;
                            bb += t * q * q;
                            ab += t * p * q;
                        }
                    }
                    total += ((2. * ma * mb + c1) * (2. * (ab - ma * mb) + c2))
                        / ((ma * ma + mb * mb + c1) * ((aa - ma * ma) + (bb - mb * mb) + c2));
                }
            }
            let want = total / f64::from(w * h);
            assert!(
                close(got, want, 2e-4),
                "P-PRB-5: ssim {got} vs reference {want}"
            );
        },
    )
    .property_id("P-PRB-5")
    .title("SSIM against a direct windowed evaluation")
    .check();
}

#[tear_pbt::test(profile = "pr")]
fn p_prb_6_stats_shift_scale_and_highpass() {
    let case = r#gen::tuple((
        size_gen(),
        r#gen::u32_range(1..=4),
        r#gen::u32_range(1..=8),
        r#gen::u32_range(0..=16),
    ));
    property(case, |_, ((w, h, seed), radius, scale, shift)| {
        let options = StatsOptions {
            highpass_radius: radius,
            ..Default::default()
        };
        let colour = [unit(seed, 1), unit(seed, 2), unit(seed, 3)];
        let flat = Frame::new(w, h, Space::Linear, vec![colour; (w * h) as usize]).unwrap();
        let s = stats(&flat, None, &options).unwrap().whole;
        assert_eq!(
            s.highpass_rms, 0.,
            "P-PRB-6: a flat image has no micro-detail"
        );
        assert_eq!(s.std, [0.; 3]);
        assert_eq!(
            (s.luma.min, s.luma.p5, s.luma.p50, s.luma.p95),
            (s.luma.max, s.luma.max, s.luma.max, s.luma.max)
        );
        let checker = Frame::new(
            w,
            h,
            Space::Linear,
            (0..w * h)
                .map(|i| [((i % w + i / w) % 2) as f32; 3])
                .collect(),
        )
        .unwrap();
        assert!(
            stats(&checker, None, &options).unwrap().whole.highpass_rms > 0.3,
            "P-PRB-6: a checkerboard has micro-detail"
        );
        // Powers of two keep y = a*x + b exact in f32.
        let (a, b) = (scale as f32 * 0.25, shift as f32 * 0.125);
        let x = image(w, h, seed, Space::Linear);
        let y = Frame::new(
            w,
            h,
            Space::Linear,
            x.rgb.iter().map(|p| p.map(|v| a * v + b)).collect(),
        )
        .unwrap();
        let (sx, sy) = (
            stats(&x, None, &options).unwrap().whole,
            stats(&y, None, &options).unwrap().whole,
        );
        let (a, b) = (f64::from(a), f64::from(b));
        for ch in 0..3 {
            assert!(
                close(sy.mean[ch], a * sx.mean[ch] + b, 2e-5),
                "P-PRB-6: mean follows the map"
            );
            assert!(
                close(sy.std[ch], a * sx.std[ch], 2e-5),
                "P-PRB-6: std scales"
            );
        }
        assert!(
            close(sy.highpass_rms, a * sx.highpass_rms, 2e-5),
            "P-PRB-6: high-pass ignores the shift"
        );
        assert!(close(sy.luma.p50, a * sx.luma.p50 + b, 2e-5));
    })
    .property_id("P-PRB-6")
    .title("image.stats flat, checkerboard, shift and scale")
    .check();
}

#[tear_pbt::test(profile = "pr")]
fn p_prb_7_percentiles_and_regions() {
    let case = r#gen::tuple((size_gen(), r#gen::u32_range(1..=4), r#gen::u32_range(1..=4)));
    property(case, |_, ((w, h, seed), cols, rows)| {
        let x = image(w, h, seed, Space::Display);
        let regions = grid_regions(w, h, [cols, rows]).unwrap();
        let named = Region {
            name: "corner".into(),
            x: w / 3,
            y: h / 3,
            w: w / 2,
            h: h / 2,
        };
        let options = StatsOptions {
            regions: regions.iter().cloned().chain([named.clone()]).collect(),
            ..Default::default()
        };
        let s = stats(&x, None, &options).unwrap();
        assert_eq!(
            s.regions
                .iter()
                .take(regions.len())
                .map(|r| r.pixels)
                .sum::<u64>(),
            u64::from(w * h),
            "P-PRB-7: grid cells tile the image"
        );
        let check = |r: &Region, got: &ba_imaging::probe::RegionStats| {
            let mut values: Vec<f64> = (r.y..r.y + r.h)
                .flat_map(|y| (r.x..r.x + r.w).map(move |x| (y * w + x) as usize))
                .map(|i| luma(x.rgb[i]))
                .collect();
            values.sort_by(f64::total_cmp);
            let n = values.len();
            let rank = |p: usize| values[(n * p).div_ceil(100).max(1) - 1];
            assert_eq!(got.pixels, n as u64);
            for (value, want) in [
                (got.luma.min, values[0]),
                (got.luma.p5, rank(5)),
                (got.luma.p50, rank(50)),
                (got.luma.p95, rank(95)),
                (got.luma.max, values[n - 1]),
            ] {
                assert!(
                    close(value, want, 1e-6),
                    "P-PRB-7: nearest-rank order statistic"
                );
            }
            assert!(close(
                got.luma.mean,
                values.iter().sum::<f64>() / n as f64,
                1e-5
            ));
        };
        check(
            &Region {
                name: "whole".into(),
                x: 0,
                y: 0,
                w,
                h,
            },
            &s.whole,
        );
        check(&named, s.regions.last().unwrap());
        check(&regions[0], &s.regions[0]);
    })
    .property_id("P-PRB-7")
    .title("image.stats percentiles and regions")
    .check();
}

#[tear_pbt::test(profile = "pr")]
fn p_prb_8_exr_round_trip_and_nonfinite() {
    let case = r#gen::tuple((size_gen(), r#gen::bool(), r#gen::usize_range(0..=4)));
    property(case, |cx, ((w, h, seed), half, bad)| {
        cx.collect(if half { "half" } else { "float" });
        let dir = TempDir::new("exr");
        let mut x = image(w, h, seed, Space::Linear);
        // Beyond 0..1: negative, bright and (FLOAT only) the sky depth sentinel.
        x.rgb[0] = [-0.5, 4., if half { 1024. } else { 1e10 }];
        let path = dir.0.join("x.exr");
        write_exr(&path, &x, half).unwrap();
        let back = load(&path).unwrap();
        assert_eq!(
            (back.width, back.height, back.space, back.nonfinite),
            (w, h, Space::Linear, 0)
        );
        assert_eq!(back.rgb, x.rgb, "P-PRB-8: EXR round-trip is exact");
        // A grey frame is one channel on disk and grey in memory.
        let mut grey = Frame::new(
            w,
            h,
            Space::Linear,
            x.rgb.iter().map(|p| [p[0]; 3]).collect(),
        )
        .unwrap();
        grey.channels = 1;
        let mut finite = grey.rgb.len() as u64;
        for k in 0..bad {
            let i = 1 + (mix(seed ^ k as u64) as usize % (grey.rgb.len() - 1));
            if grey.rgb[i][0].is_finite() {
                finite -= 1;
            }
            grey.rgb[i] = [[f32::NAN; 3], [f32::INFINITY; 3]][k % 2];
        }
        let path = dir.0.join("y.exr");
        write_exr(&path, &grey, half).unwrap();
        let back = load(&path).unwrap();
        assert_eq!(back.channels, 1);
        assert_eq!(
            back.nonfinite,
            grey.rgb.len() as u64 - finite,
            "P-PRB-8: non-finite pixels are counted"
        );
        let s = stats(&back, None, &StatsOptions::default()).unwrap().whole;
        assert_eq!((s.pixels, s.nonfinite), (finite, back.nonfinite));
        for value in [
            s.mean[0],
            s.std[0],
            s.luma.min,
            s.luma.max,
            s.luma.p50,
            s.highpass_rms,
            s.saturation_mean,
            s.dynamic_range_stops,
        ] {
            assert!(value.is_finite(), "P-PRB-8: a statistic stays finite");
        }
        let d = diff(&back, &back, None, None, &DiffOptions::default()).unwrap();
        assert_eq!((d.pixels, d.mae, d.ssim), (finite, 0., 1.));
        assert_eq!(d.nonfinite, [back.nonfinite; 2]);
    })
    .property_id("P-PRB-8")
    .title("EXR HALF/FLOAT round-trip and non-finite safety")
    .check();
}
