use super::*;
use super::{decode, luma};
use image::{Rgb, RgbImage};

fn frame(w: u32, h: u32, space: Space, f: impl Fn(u32, u32) -> [f32; 3]) -> Frame {
    let rgb = (0..h)
        .flat_map(|y| (0..w).map(move |x| (x, y)))
        .map(|(x, y)| f(x, y))
        .collect();
    Frame::new(w, h, space, rgb).unwrap()
}

fn noise(x: u32, y: u32, seed: u32) -> f32 {
    let mut v =
        x.wrapping_mul(0x9E37_79B1) ^ y.wrapping_mul(0x85EB_CA77) ^ seed.wrapping_mul(0xC2B2_AE3D);
    v ^= v >> 15;
    v = v.wrapping_mul(0x2C1B_3C6D);
    v ^= v >> 12;
    (v & 0xFFFF) as f32 / 65535.
}

#[test]
fn identity_is_exact_and_bias_is_signed() {
    let a = frame(64, 48, Space::Display, |x, y| {
        [noise(x, y, 1), noise(x, y, 2), noise(x, y, 3)]
    });
    let d = diff(&a, &a, None, None, &DiffOptions::default()).unwrap();
    assert!(d.identical);
    assert_eq!((d.mae, d.rmse, d.max_delta, d.psnr_db), (0., 0., 0., None));
    assert_eq!(d.ssim, 1.);
    assert_eq!(d.iou.value, 1.);
    let mut b = a.clone();
    for p in &mut b.rgb {
        *p = [p[0] * 0.5 + 0.08, p[1] * 0.5 + 0.04, p[2] * 0.5];
    }
    let a2 = Frame::new(
        64,
        48,
        Space::Display,
        a.rgb.iter().map(|p| p.map(|v| v * 0.5)).collect(),
    )
    .unwrap();
    let d = diff(&b, &a2, None, None, &DiffOptions::default()).unwrap();
    assert!((d.bias_rgb[0] - 0.08).abs() < 1e-6 && (d.bias_rgb[1] - 0.04).abs() < 1e-6);
    assert_eq!(d.bias_rgb[2], 0.);
    assert!((d.mae - 0.04).abs() < 1e-6);
    assert!(
        d.hint.contains("brighter") && d.hint.contains("warmer"),
        "{}",
        d.hint
    );
    let back = diff(&a2, &b, None, None, &DiffOptions::default()).unwrap();
    assert_eq!((back.mae, back.rmse, back.ssim), (d.mae, d.rmse, d.ssim));
    assert_eq!(back.bias_rgb[0], -d.bias_rgb[0]);
    // Light scales: a pass at 0.8x the reference says so.
    let scale = |k: f32| {
        let rgb = a.rgb.iter().map(|p| p.map(|v| v * k)).collect();
        Frame::new(64, 48, Space::Linear, rgb).unwrap()
    };
    let scaled = diff(&scale(0.8), &scale(1.), None, None, &DiffOptions::default()).unwrap();
    assert!(
        (scaled.ratio_luma.unwrap() - 0.8).abs() < 1e-5,
        "{scaled:?}"
    );
    assert!(
        scaled
            .ratio_rgb
            .iter()
            .all(|r| (r.unwrap() - 0.8).abs() < 1e-5)
    );
    assert!(scaled.hint.contains("0.800x"), "{}", scaled.hint);
    let dark = diff(&scale(1.), &scale(0.), None, None, &DiffOptions::default()).unwrap();
    assert_eq!(dark.ratio_luma, None);
    // A black reference has no ratio, whatever the actual image rounds to.
    for rgb in [[0.8, 0.6, 0.4], [35. / 255.; 3], [53. / 255.; 3]] {
        let flat = frame(64, 48, Space::Linear, move |_, _| rgb);
        let none = diff(&flat, &scale(0.), None, None, &DiffOptions::default()).unwrap();
        assert_eq!(
            (none.ratio_luma, none.ratio_rgb),
            (None, [None; 3]),
            "{rgb:?}"
        );
        assert!(!none.hint.contains("x the reference"), "{}", none.hint);
    }
    // One firefly in the actual image does not hide the reference's level.
    let mut hot = scale(1.);
    hot.rgb[0] = [1e16; 3];
    let fired = diff(&hot, &scale(1.), None, None, &DiffOptions::default()).unwrap();
    assert!(fired.ratio_luma.unwrap() > 1e12, "{fired:?}");
}

#[test]
fn worst_tile_mask_and_nonfinite_pixels() {
    let a = frame(80, 40, Space::Linear, |_, _| [0.25; 3]);
    let mut b = a.clone();
    for y in 10..20 {
        for x in 60..70 {
            b.rgb[y * 80 + x] = [0.75, 0.25, 0.25];
        }
    }
    b.rgb[0] = [f32::NAN, 0., 0.];
    b.rgb[1] = [f32::INFINITY, 0., 0.];
    let b = Frame { nonfinite: 2, ..b };
    let options = DiffOptions {
        grid: [8, 4],
        worst_tiles: 2,
        ..Default::default()
    };
    let d = diff(&b, &a, None, None, &options).unwrap();
    assert_eq!(d.pixels, 80 * 40 - 2);
    assert_eq!(d.nonfinite, [2, 0]);
    assert_eq!(
        (d.tiles[0].x, d.tiles[0].y, d.tiles[0].w, d.tiles[0].h),
        (60, 10, 10, 10)
    );
    assert_eq!(d.tiles[0].max_delta, 0.5);
    assert!((d.tiles[0].bias_rgb[0] - 0.5).abs() < 1e-6);
    assert_eq!(
        d.tiles.len(),
        1,
        "tiles without error are not worst tiles: {:?}",
        d.tiles
    );
    assert!(d.mae.is_finite() && d.ssim.is_finite());
    // A mask that excludes the patch leaves nothing to report.
    let roi: Vec<bool> = (0..80 * 40)
        .map(|i| !(60..70).contains(&(i % 80)))
        .collect();
    let quiet = diff(&b, &a, Some(&roi), None, &options).unwrap();
    assert_eq!((quiet.mae, quiet.max_delta), (0., 0.));
    assert!(!quiet.identical);
    // Exact silhouettes: 100 px against 100 px shifted by half.
    let shape = |x0: usize| {
        (0..80 * 40)
            .map(|i| (10..20).contains(&(i / 80)) && (x0..x0 + 10).contains(&(i % 80)))
            .collect::<Vec<_>>()
    };
    let pair = diff(&a, &a, None, Some((&shape(60), &shape(65))), &options).unwrap();
    assert_eq!(pair.iou.value, 50. / 150.);
    let sheet = crop_sheet(&b, &a, &d.tiles, 3.);
    assert_eq!(sheet.dimensions(), (3 * 40 + 8, 40));
    assert_eq!(sheet.get_pixel(100, 5), &Rgb([255, 0, 0]));
    assert_eq!(
        heatmap(&b, &a, None, 3.).get_pixel(0, 0),
        &Rgb([255, 0, 255])
    );
}

#[test]
fn stats_highpass_separates_flat_from_detailed() {
    let flat = frame(96, 64, Space::Display, |_, _| [0.2, 0.4, 0.6]);
    let s = stats(&flat, None, &StatsOptions::default()).unwrap();
    assert_eq!(s.whole.highpass_rms, 0.);
    assert_eq!(s.whole.std, [0.; 3]);
    assert_eq!(s.whole.luma.p50, s.whole.luma.max);
    let checker = frame(96, 64, Space::Display, |x, y| [((x + y) % 2) as f32; 3]);
    let options = StatsOptions {
        regions: grid_regions(96, 64, [2, 2]).unwrap(),
        profile_y: Some(0.5),
        profile_x: Some(3.),
        ..Default::default()
    };
    let s = stats(&checker, None, &options).unwrap();
    assert!(s.whole.highpass_rms > 0.45, "{}", s.whole.highpass_rms);
    assert_eq!(s.whole.mean, [0.5; 3]);
    assert_eq!(
        (s.whole.clipped_white_pct, s.whole.crushed_black_pct),
        (50., 50.)
    );
    assert_eq!(s.whole.dynamic_range_stops, 12.);
    assert_eq!(s.regions.len(), 4);
    assert_eq!(
        (s.regions[3].name.as_str(), s.regions[3].x, s.regions[3].y),
        ("r1c1", 48, 32)
    );
    assert_eq!(s.profile_y.as_ref().unwrap().at, 32);
    assert_eq!(s.profile_y.unwrap().luma.len(), 48);
    assert_eq!(s.profile_x.unwrap().at, 3);
    // Shift and scale: mean follows, high-pass scales and ignores the shift.
    let base = frame(96, 64, Space::Linear, |x, y| [noise(x, y, 7) * 0.5; 3]);
    let moved = frame(96, 64, Space::Linear, |x, y| {
        [noise(x, y, 7) * 0.5 * 2. + 0.25; 3]
    });
    let (p, q) = (
        stats(&base, None, &StatsOptions::default()).unwrap(),
        stats(&moved, None, &StatsOptions::default()).unwrap(),
    );
    assert!((q.whole.mean[0] - (2. * p.whole.mean[0] + 0.25)).abs() < 1e-5);
    assert!((q.whole.highpass_rms - 2. * p.whole.highpass_rms).abs() < 1e-5);
    assert!((q.whole.std[1] - 2. * p.whole.std[1]).abs() < 1e-5);
}

#[test]
fn exr_half_float_and_single_channel_round_trip() {
    let dir = tempfile_dir("exr");
    let mut f = frame(17, 9, Space::Linear, |x, y| {
        [x as f32 * 0.125, y as f32 * -0.5, 3.5]
    });
    for (half, name) in [(true, "h.exr"), (false, "f.exr")] {
        let path = dir.join(name);
        write_exr(&path, &f, half).unwrap();
        let back = load(&path).unwrap();
        assert_eq!(
            (back.width, back.height, back.space, back.channels),
            (17, 9, Space::Linear, 3)
        );
        assert_eq!(back.rgb, f.rgb);
    }
    f.rgb[5] = [1e10, 1e10, 1e10];
    f.rgb[6] = [f32::NAN; 3];
    f.channels = 1;
    let path = dir.join("y.exr");
    write_exr(&path, &f, false).unwrap();
    let back = load(&path).unwrap();
    assert_eq!((back.channels, back.nonfinite), (1, 1));
    assert_eq!(back.rgb[5], [1e10; 3]);
    assert_eq!(back.rgb[0], [0.; 3]);
    let mask = mask_from(
        &frame(17, 9, Space::Linear, |x, _| [(x % 3) as f32; 3]),
        Some(2.),
        (17, 9),
    )
    .unwrap();
    assert_eq!(mask.iter().filter(|m| **m).count(), 5 * 9);
    let s = stats(&back, None, &StatsOptions::default()).unwrap();
    assert_eq!((s.whole.nonfinite, s.whole.pixels), (1, 17 * 9 - 1));
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn integer_formats_load_as_display_values() {
    let dir = tempfile_dir("int");
    let img = RgbImage::from_fn(8, 4, |x, y| Rgb([x as u8 * 30, y as u8 * 60, 255]));
    for name in ["a.png", "a.webp"] {
        let path = dir.join(name);
        img.save(&path).unwrap();
        let f = load(&path).unwrap();
        assert_eq!((f.space, f.channels, f.nonfinite), (Space::Display, 3, 0));
        assert_eq!(f.rgb[8 + 2], [60. / 255., 60. / 255., 1.]);
    }
    let path = dir.join("a.jpg");
    img.save(&path).unwrap();
    assert_eq!(load(&path).unwrap().len(), 32);
    let grey = image::GrayImage::from_fn(8, 4, |x, _| image::Luma([x as u8]));
    let path = dir.join("g.png");
    grey.save(&path).unwrap();
    let f = load(&path).unwrap();
    assert_eq!((f.channels, f.rgb[3]), (1, [3. / 255.; 3]));
    let mut pair = (
        load(&dir.join("a.png")).unwrap(),
        frame(8, 4, Space::Linear, |_, _| [2., 0.5, 0.]),
    );
    assert_eq!(
        Frame::unify(&mut pair.0, &mut pair.1, SpaceChoice::Auto),
        Space::Display
    );
    assert_eq!(pair.1.rgb[0][0], 1.);
    assert!((pair.1.rgb[0][1] - 0.735_357).abs() < 1e-5);
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn sky_depth_and_huge_values_stay_finite_and_local() {
    // A depth pass: a flat floor at 5.123 m under a sky of 1e10.
    let depth = |shift: f32| {
        frame(160, 120, Space::Linear, move |x, y| {
            [if y < 40 + x / 4 { 1e10 } else { 5.123 + shift }; 3]
        })
    };
    let (a, b) = (depth(0.), depth(0.25));
    let same = diff(&a, &a, None, None, &DiffOptions::default()).unwrap();
    assert_eq!((same.ssim, same.mae, same.identical), (1., 0., true));
    let moved = diff(&b, &a, None, None, &DiffOptions::default()).unwrap();
    assert!(
        moved.ssim.is_finite() && moved.bias_luma.is_finite(),
        "{moved:?}"
    );
    // Masked to the floor, the sky no longer sets the scale: the shift shows.
    let floor: Vec<bool> = a.rgb.iter().map(|p| p[0] < 1e9).collect();
    let masked = diff(&b, &a, Some(&floor), None, &DiffOptions::default()).unwrap();
    assert!((masked.bias_luma - 0.25).abs() < 1e-5);
    assert!(masked.ssim < 0.9999 && masked.ssim > 0.9, "{}", masked.ssim);
    assert_eq!(
        masked.ssim,
        diff(&a, &b, Some(&floor), None, &DiffOptions::default())
            .unwrap()
            .ssim
    );
    // The floor is flat: no high-pass energy there, however large the sky is.
    let options = StatsOptions {
        regions: vec![Region {
            name: "floor".into(),
            x: 0,
            y: 90,
            w: 160,
            h: 30,
        }],
        ..Default::default()
    };
    let s = stats(&a, None, &options).unwrap();
    assert_eq!(s.regions[0].highpass_rms, 0.);
    assert_eq!(
        stats(&a, Some(&floor), &StatsOptions::default())
            .unwrap()
            .whole
            .highpass_rms,
        0.
    );
    // Values near the float range do not turn into NaN.
    let big = frame(8, 8, Space::Linear, |x, _| {
        [if x < 4 { 2e38 } else { -2e38 }; 3]
    });
    let d = diff(
        &big,
        &frame(8, 8, Space::Linear, |_, _| [-2e38; 3]),
        None,
        None,
        &DiffOptions::default(),
    )
    .unwrap();
    for value in [
        d.mae,
        d.rmse,
        d.ssim,
        d.bias_rgb[0],
        d.bias_luma,
        d.max_delta,
    ] {
        assert!(value.is_finite(), "{d:?}");
    }
}

#[test]
fn ssim_is_one_for_equal_images_and_never_above() {
    let options = DiffOptions::default();
    for level in 0..=255u8 {
        let grey = |v: u8| frame(24, 16, Space::Display, move |_, _| [f32::from(v) / 255.; 3]);
        let same = diff(&grey(level), &grey(level), None, None, &options).unwrap();
        assert_eq!(same.ssim, 1., "level {level}");
        let next = grey(level.saturating_add(1));
        let near = diff(&grey(level), &next, None, None, &options).unwrap();
        assert!(near.ssim <= 1., "level {level}: {}", near.ssim);
    }
    let textured = frame(40, 30, Space::Linear, |x, y| {
        [noise(x, y, 3) * 7.5, noise(x, y, 4), 0.2]
    });
    let same = diff(&textured, &textured, None, None, &options).unwrap();
    assert_eq!(same.ssim, 1.);
}

#[test]
fn high_pass_box_matches_a_direct_sum() {
    let (w, h, radius) = (37u32, 23u32, 3i64);
    let f = frame(w, h, Space::Linear, |x, y| [noise(x, y, 5) * 3.; 3]);
    let got = stats(&f, None, &StatsOptions::default())
        .unwrap()
        .whole
        .highpass_rms;
    let l = |x: i64, y: i64| f64::from(luma(f.rgb[(y * i64::from(w) + x) as usize]));
    let mut energy = 0.;
    for y in 0..i64::from(h) {
        for x in 0..i64::from(w) {
            let (mut sum, mut n) = (0., 0.);
            for v in (y - radius).max(0)..=(y + radius).min(i64::from(h) - 1) {
                for u in (x - radius).max(0)..=(x + radius).min(i64::from(w) - 1) {
                    sum += l(u, v);
                    n += 1.;
                }
            }
            energy += (l(x, y) - sum / n).powi(2);
        }
    }
    let want = (energy / f64::from(w * h)).sqrt();
    assert!((got - want).abs() < 2e-6, "{got} vs {want}");
}

fn tempfile_dir(tag: &str) -> std::path::PathBuf {
    let dir = std::env::temp_dir().join(format!("ba-probe-{tag}-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

/// cargo test -p ba-imaging --release probe::tests::speed -- --ignored --nocapture
#[test]
#[ignore = "timing report"]
fn speed() {
    use std::time::Instant;
    let dir = tempfile_dir("speed");
    let (w, h) = (1920, 1080);
    let img = RgbImage::from_fn(w, h, |x, y| {
        let v = (noise(x / 3, y / 3, 1) * 40.) as u8;
        Rgb([
            (x / 8) as u8 ^ v,
            (y / 5) as u8,
            v.wrapping_add((x + y) as u8 / 2),
        ])
    });
    let other = RgbImage::from_fn(w, h, |x, y| {
        let p = img.get_pixel(x, y).0;
        Rgb([
            p[0].saturating_add(5),
            p[1],
            p[2].saturating_sub((noise(x, y, 9) * 6.) as u8),
        ])
    });
    img.save(dir.join("a.png")).unwrap();
    other.save(dir.join("b.png")).unwrap();
    let lin = |i: &RgbImage| {
        frame(w, h, Space::Linear, |x, y| {
            i.get_pixel(x, y).0.map(|v| decode(f32::from(v) / 255.))
        })
    };
    write_exr(&dir.join("a.exr"), &lin(&img), true).unwrap();
    write_exr(&dir.join("b.exr"), &lin(&other), true).unwrap();
    let ms = |t: Instant| t.elapsed().as_secs_f64() * 1e3;
    for ext in ["png", "exr"] {
        let mut best = [f64::MAX; 5];
        for _ in 0..7 {
            let t = Instant::now();
            let a = load(&dir.join(format!("a.{ext}"))).unwrap();
            best[0] = best[0].min(ms(t));
            let b = load(&dir.join(format!("b.{ext}"))).unwrap();
            let t1 = Instant::now();
            let d = diff(&a, &b, None, None, &DiffOptions::default()).unwrap();
            best[1] = best[1].min(ms(t1));
            best[2] = best[2].min(ms(t));
            let t2 = Instant::now();
            let options = StatsOptions {
                regions: grid_regions(w, h, [4, 4]).unwrap(),
                profile_y: Some(540.),
                ..Default::default()
            };
            let s = stats(&a, None, &options).unwrap();
            best[3] = best[3].min(ms(t2));
            let t3 = Instant::now();
            let a2 = load(&dir.join(format!("a.{ext}"))).unwrap();
            stats(&a2, None, &options).unwrap();
            best[4] = best[4].min(ms(t3));
            assert!(d.mae > 0. && s.whole.pixels == u64::from(w * h));
        }
        println!(
            "{ext} 1920x1080: load {:.1} ms, diff {:.1} ms, load2+diff {:.1} ms, stats {:.1} ms, load+stats {:.1} ms",
            best[0], best[1], best[2], best[3], best[4]
        );
    }
    std::fs::remove_dir_all(dir).unwrap();
}
