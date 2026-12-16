//! Luminance statistics for rendered images (RS-02).
//!
//! The original render checks operate on 8-bit sRGB values normalised to 0..1, matching
//! the pure-Rust skeleton contract. Grayscale images are expanded to RGB first.
//! RGBA images are measured over black: each pixel's luma is premultiplied by its
//! alpha, so a transparent film reads as dark, and alpha itself counts towards
//! "not blank" (an opaque black silhouette on transparent film is content).

use crate::PngChannels;
use image::RgbImage;
use serde::{Deserialize, Serialize};
use std::path::Path;

/// Luminance statistics for one image.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ImageStats {
    pub width: u32,
    pub height: u32,
    /// Mean relative luminance in 0..1 (rounded to 4 decimals).
    pub mean_luma: f32,
    pub min_luma: f32,
    pub max_luma: f32,
    pub std_luma: f32,
    /// Percentage of pixels with luminance >= 0.995 (rounded to 2 decimals).
    pub clipped_pct: f32,
    /// True when the image is essentially uniform black or has no variance.
    pub is_blank: bool,
}

fn round4_f64(value: f64) -> f64 {
    (value * 10_000.0).round() / 10_000.0
}

fn round4(value: f64) -> f32 {
    (value * 10_000.0).round() as f32 / 10_000.0
}

/// Compute luminance statistics for an image file (PNG/JPEG supported by the
/// workspace's image features).
pub fn compute_image_stats(path: &Path) -> Result<ImageStats, String> {
    let img = image::ImageReader::open(path)
        .map_err(|e| format!("failed to open image {}: {e}", path.display()))?
        .with_guessed_format()
        .map_err(|e| format!("failed to open image {}: {e}", path.display()))?
        .decode()
        .map_err(|e| format!("failed to open image {}: {e}", path.display()))?;
    // Decide before converting: to_rgb8() would composite the alpha away (transparent
    // film becomes black RGB), losing both the visibility and the silhouette.
    if img.color().has_alpha() {
        let rgba = img.to_rgba8();
        return Ok(compute_image_stats_from_rgba8(
            rgba.width(),
            rgba.height(),
            rgba.as_raw(),
        ));
    }
    Ok(compute_image_stats_from_rgb8(&img.to_rgb8()))
}

/// Measure top-down RGBA8 pixels as written to a PNG of the requested color mode.
pub fn compute_image_stats_from_pixels(
    width: u32,
    height: u32,
    rgba: &[u8],
    channels: PngChannels,
) -> Result<ImageStats, String> {
    if rgba.len() != width as usize * height as usize * 4 {
        return Err(format!(
            "RGBA buffer has {} bytes for a {width}x{height} image",
            rgba.len()
        ));
    }
    if channels == PngChannels::Rgba {
        return Ok(compute_image_stats_from_rgba8(width, height, rgba));
    }
    let pixels = rgba.as_chunks::<4>().0.iter().map(|p| {
        if channels == PngChannels::Grey {
            [p[0]; 3]
        } else {
            [p[0], p[1], p[2]]
        }
    });
    Ok(rgb_stats(width, height, pixels))
}

/// Luma of one contact-sheet tile, on its 8-bit pixels (luma = 0.2126 R + 0.7152 G + 0.0722 B).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct TileLuma {
    /// Mean luma in 0..1 (4 decimals).
    pub mean_luma: f64,
    /// Share of pixels with luma >= 250/255, near white (4 decimals).
    pub clipped: f64,
    /// Share of pixels with luma <= 5/255, near black (4 decimals).
    pub near_black: f64,
    /// Essentially uniform black or without variance, as ImageStats::is_blank.
    pub blank: bool,
}

/// Luma of a tile in one pass over its pixels.
pub fn tile_luma(img: &RgbImage) -> TileLuma {
    let n = img.width() as f64 * img.height() as f64;
    if n == 0.0 {
        return TileLuma {
            mean_luma: 0.0,
            clipped: 0.0,
            near_black: 0.0,
            blank: true,
        };
    }
    let (mut sum, mut sum_sq, mut max) = (0.0f64, 0.0f64, 0.0f64);
    let (mut clipped, mut black) = (0u64, 0u64);
    for px in img.pixels() {
        let l = 0.2126 * px[0] as f64 + 0.7152 * px[1] as f64 + 0.0722 * px[2] as f64;
        sum += l;
        sum_sq += l * l;
        max = max.max(l);
        clipped += (l >= 250.0) as u64;
        black += (l <= 5.0) as u64;
    }
    let mean = sum / n / 255.0;
    let std = ((sum_sq / n) / (255.0 * 255.0) - mean * mean)
        .max(0.0)
        .sqrt();
    TileLuma {
        mean_luma: round4_f64(mean),
        clipped: round4_f64(clipped as f64 / n),
        near_black: round4_f64(black as f64 / n),
        blank: max / 255.0 < 0.002 || std < 1e-5,
    }
}

/// Compute luminance statistics from an already decoded RGB image. Useful for
/// render handlers that keep pixels in memory.
pub fn compute_image_stats_from_rgb8(img: &RgbImage) -> ImageStats {
    rgb_stats(img.width(), img.height(), img.pixels().map(|p| p.0))
}

fn rgb_stats(width: u32, height: u32, pixels: impl Iterator<Item = [u8; 3]>) -> ImageStats {
    let n = width as f64 * height as f64;
    if n == 0.0 {
        return ImageStats {
            width,
            height,
            mean_luma: 0.0,
            min_luma: 0.0,
            max_luma: 0.0,
            std_luma: 0.0,
            clipped_pct: 0.0,
            is_blank: true,
        };
    }

    let mut sum = 0.0f64;
    let mut sum_sq = 0.0f64;
    let mut min_l = 1.0f64;
    let mut max_l = 0.0f64;
    let mut clipped: u64 = 0;

    for px in pixels {
        let l = (0.2126 * px[0] as f64 + 0.7152 * px[1] as f64 + 0.0722 * px[2] as f64) / 255.0;
        sum += l;
        sum_sq += l * l;
        if l < min_l {
            min_l = l;
        }
        if l > max_l {
            max_l = l;
        }
        if l >= 0.995 {
            clipped += 1;
        }
    }

    let mean = sum / n;
    let variance = (sum_sq / n - mean * mean).max(0.0);
    let std = variance.sqrt();

    ImageStats {
        width,
        height,
        mean_luma: round4(mean),
        min_luma: round4(min_l),
        max_luma: round4(max_l),
        std_luma: round4(std),
        clipped_pct: ((clipped as f64 / n * 100.0) * 100.0).round() as f32 / 100.0,
        is_blank: max_l < 0.002 || std < 1e-5,
    }
}
/// Alpha is below this, after normalising to 0..1, when an image is effectively invisible.
const MIN_VISIBLE_ALPHA: f64 = 0.002;

/// Compute luminance statistics from an already decoded RGBA image, premultiplied over black.
///
/// A pixel's luma is its sRGB luma times its alpha, so transparent pixels are black. Blank
/// means nothing visible: fully transparent (`max_alpha == 0`), no light at all
/// (`max_l < 0.002`), or an opaque image without variance; an opaque black silhouette on
/// transparent film is content, not blank, because its alpha varies.
pub fn compute_image_stats_from_rgba8(width: u32, height: u32, rgba: &[u8]) -> ImageStats {
    let n = width as f64 * height as f64;
    if n == 0.0 || rgba.len() < 4 {
        return ImageStats {
            width,
            height,
            mean_luma: 0.0,
            min_luma: 0.0,
            max_luma: 0.0,
            std_luma: 0.0,
            clipped_pct: 0.0,
            is_blank: true,
        };
    }

    let (mut sum, mut sum_sq) = (0.0f64, 0.0f64);
    let (mut min_l, mut max_l) = (1.0f64, 0.0f64);
    let (mut alpha_sum, mut alpha_sum_sq) = (0.0f64, 0.0f64);
    let mut max_alpha = 0u8;
    let mut clipped: u64 = 0;

    for px in rgba.as_chunks::<4>().0 {
        let (r, g, b, a) = (px[0], px[1], px[2], px[3]);
        let af = a as f64 / 255.0;
        let l = (0.2126 * r as f64 + 0.7152 * g as f64 + 0.0722 * b as f64) / 255.0 * af;
        sum += l;
        sum_sq += l * l;
        alpha_sum += af;
        alpha_sum_sq += af * af;
        if l < min_l {
            min_l = l;
        }
        if l > max_l {
            max_l = l;
        }
        if l >= 0.995 {
            clipped += 1;
        }
        max_alpha = max_alpha.max(a);
    }

    let mean = sum / n;
    let std = (sum_sq / n - mean * mean).max(0.0).sqrt();
    let alpha_mean = alpha_sum / n;
    let alpha_std = (alpha_sum_sq / n - alpha_mean * alpha_mean).max(0.0).sqrt();
    let max_alpha = max_alpha as f64 / 255.0;
    let visible_alpha = max_alpha >= MIN_VISIBLE_ALPHA;
    let visible_colour = max_l >= MIN_VISIBLE_ALPHA && std >= 1e-5;
    let varied_alpha = visible_alpha && alpha_std >= 1e-5;
    ImageStats {
        width,
        height,
        mean_luma: round4(mean),
        min_luma: round4(min_l),
        max_luma: round4(max_l),
        std_luma: round4(std),
        clipped_pct: ((clipped as f64 / n * 100.0) * 100.0).round() as f32 / 100.0,
        is_blank: max_alpha == 0.0 || !(visible_colour || varied_alpha),
    }
}

mod input;
pub use input::{Crop, Mask, load_rgb8};

/// Display-referred RGB8 statistics. Unlike render blank detection these
/// measure stored color, ignoring alpha. Luma is Rec.709 rounded to a byte.
#[derive(Default, Debug)]
pub struct StatsOptions {
    pub crop: Crop,
    pub luma_above: Option<f64>,
    pub luma_below: Option<f64>,
    pub mask: Option<Mask>,
}

#[derive(Debug, PartialEq, Serialize)]
pub struct Distribution {
    pub min: u8,
    pub p10: u8,
    pub p50: u8,
    pub p90: u8,
    pub p99: u8,
    pub max: u8,
    pub mean: f64,
}

#[derive(Debug, PartialEq, Serialize)]
pub struct Coverage {
    pub pixels: u64,
    pub pct: f64,
    /// Absolute pixel coordinates, null (like bbox) if there are no hits.
    pub centroid: Option<[f64; 2]>,
    pub bbox: Option<[u32; 4]>,
}

#[derive(Debug, PartialEq, Serialize)]
pub struct Stats {
    pub width: u32,
    pub height: u32,
    #[serde(rename = "box")]
    pub bounds: [u32; 4],
    pub luma: Distribution,
    pub r: Distribution,
    pub g: Distribution,
    pub b: Distribution,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub luma_above: Option<Coverage>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub luma_below: Option<Coverage>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub mask: Option<Coverage>,
}

#[derive(Debug, PartialEq, Serialize)]
pub struct Diff {
    pub width: u32,
    pub height: u32,
    #[serde(rename = "box")]
    pub bounds: [u32; 4],
    pub mae: f64,
    pub rmse: f64,
    /// Peak 255; infinity (exact match) is null in JSON.
    pub psnr_db: Option<f64>,
    pub max_abs_diff: u8,
    pub changed_pixels: u64,
    pub changed_pct: f64,
    pub changed_bbox: Option<[u32; 4]>,
    pub identical: bool,
}

#[derive(Default)]
struct Hits {
    count: u64,
    sum_x: u64,
    sum_y: u64,
    bbox: Option<[u32; 4]>,
}

impl Hits {
    fn add(&mut self, x: u32, y: u32) {
        self.count += 1;
        self.sum_x += u64::from(x);
        self.sum_y += u64::from(y);
        let [x0, y0, x1, y1] = self.bbox.get_or_insert([x, y, x, y]);
        *x0 = (*x0).min(x);
        *y0 = (*y0).min(y);
        *x1 = (*x1).max(x);
        *y1 = (*y1).max(y);
    }

    fn finish(self, n: u64) -> Coverage {
        let k = self.count as f64;
        Coverage {
            pixels: self.count,
            pct: 100. * k / n as f64,
            centroid: self
                .bbox
                .map(|_| [self.sum_x as f64 / k, self.sum_y as f64 / k]),
            bbox: self.bbox,
        }
    }
}

fn area([x0, y0, x1, y1]: [u32; 4]) -> u64 {
    u64::from(x1 - x0 + 1) * u64::from(y1 - y0 + 1)
}

fn rows<const C: usize>(
    data: &[u8],
    width: u32,
    [x0, y0, x1, y1]: [u32; 4],
) -> impl Iterator<Item = &[[u8; C]]> {
    let width = width as usize;
    let pixels = data.as_chunks::<C>().0;
    (y0..=y1).map(move |y| {
        let offset = y as usize * width;
        &pixels[offset + x0 as usize..=offset + x1 as usize]
    })
}

fn distribution(hist: &[u64; 256], n: u64) -> Distribution {
    let mut sum = 0;
    let mut cumulative = [0; 256];
    let mut seen = 0;
    for (i, &count) in hist.iter().enumerate() {
        sum += count * i as u64;
        seen += count;
        cumulative[i] = seen;
    }
    // Nearest rank: the first sample covering at least p percent of the crop.
    let rank = |p: u64| cumulative.partition_point(|&v| v < (n * p).div_ceil(100).max(1)) as u8;
    Distribution {
        min: rank(0),
        p10: rank(10),
        p50: rank(50),
        p90: rank(90),
        p99: rank(99),
        max: rank(100),
        mean: sum as f64 / n as f64,
    }
}

/// Measure an image file. Scan RGBA renders in place to avoid a full-frame RGB copy.
pub fn stats_file(path: &Path, options: &StatsOptions) -> Result<Stats, String> {
    match input::decode(path)? {
        image::DynamicImage::ImageRgba8(img) => measure::<4>(&img, img.dimensions(), options),
        other => stats(&other.into_rgb8(), options),
    }
}

/// Four histograms and all requested spatial measurements in one pass.
pub fn stats(img: &RgbImage, options: &StatsOptions) -> Result<Stats, String> {
    measure::<3>(img, img.dimensions(), options)
}

fn measure<const C: usize>(
    data: &[u8],
    (width, height): (u32, u32),
    options: &StatsOptions,
) -> Result<Stats, String> {
    let bounds = options.crop.resolve(width, height)?;
    let n = area(bounds);
    for t in [options.luma_above, options.luma_below]
        .into_iter()
        .flatten()
    {
        if !(0.0..=255.0).contains(&t) {
            return Err("luma threshold must be in 0..255".into());
        }
    }
    let above = options.luma_above.unwrap_or(255.) as u8;
    let below = options.luma_below.unwrap_or(0.).ceil() as u8;
    let [mut light, mut dark, mut masked] = [Hits::default(), Hits::default(), Hits::default()];
    let mut hist = [[0u64; 256]; 4];
    for (dy, row) in rows::<C>(data, width, bounds).enumerate() {
        let y = bounds[1] + dy as u32;
        for (dx, p) in row.iter().enumerate() {
            let [r, g, b] = [p[0], p[1], p[2]];
            let x = bounds[0] + dx as u32;
            let l = ((2126 * r as u32 + 7152 * g as u32 + 722 * b as u32 + 5000) / 10000) as u8;
            hist[0][l as usize] += 1;
            hist[1][r as usize] += 1;
            hist[2][g as usize] += 1;
            hist[3][b as usize] += 1;
            if l > above {
                light.add(x, y);
            }
            if l < below {
                dark.add(x, y);
            }
            if options.mask.as_ref().is_some_and(|m| m.matches([r, g, b])) {
                masked.add(x, y);
            }
        }
    }
    let [luma, r, g, b] = hist.each_ref().map(|h| distribution(h, n));
    Ok(Stats {
        width,
        height,
        bounds,
        luma,
        r,
        g,
        b,
        luma_above: options.luma_above.map(|_| light.finish(n)),
        luma_below: options.luma_below.map(|_| dark.finish(n)),
        mask: options.mask.as_ref().map(|_| masked.finish(n)),
    })
}

/// Errors use all RGB samples. Only the changed region uses the threshold:
/// a pixel changes if any absolute channel delta strictly exceeds it.
pub fn diff(a: &RgbImage, b: &RgbImage, crop: Crop, threshold: u8) -> Result<Diff, String> {
    let (width, height) = a.dimensions();
    if a.dimensions() != b.dimensions() {
        return Err(format!(
            "image dimensions differ: {width}x{height} vs {}x{}",
            b.width(),
            b.height()
        ));
    }
    let bounds = crop.resolve(width, height)?;
    let n = area(bounds);
    let mut hits = Hits::default();
    let (mut sum, mut squared, mut max_abs_diff) = (0u64, 0u64, 0u8);
    for (dy, (left, right)) in rows::<3>(a, width, bounds)
        .zip(rows::<3>(b, width, bounds))
        .enumerate()
    {
        for (dx, (p, q)) in left.iter().zip(right).enumerate() {
            let mut peak = 0;
            for c in 0..3 {
                let d = p[c].abs_diff(q[c]);
                peak = peak.max(d);
                sum += u64::from(d);
                squared += u64::from(d).pow(2);
            }
            max_abs_diff = max_abs_diff.max(peak);
            if peak > threshold {
                hits.add(bounds[0] + dx as u32, bounds[1] + dy as u32);
            }
        }
    }
    let changed = hits.finish(n);
    let samples = 3. * n as f64;
    let rmse = (squared as f64 / samples).sqrt();
    Ok(Diff {
        width,
        height,
        bounds,
        mae: sum as f64 / samples,
        rmse,
        psnr_db: (rmse != 0.).then(|| 20. * (255. / rmse).log10()),
        max_abs_diff,
        changed_pixels: changed.pixels,
        changed_pct: changed.pct,
        changed_bbox: changed.bbox,
        identical: max_abs_diff == 0,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::RgbaImage;

    fn stats(pixels: &[[u8; 4]]) -> ImageStats {
        let raw: Vec<u8> = pixels.iter().flatten().copied().collect();
        let img = RgbaImage::from_raw(pixels.len() as u32, 1, raw).expect("pixel buffer");
        compute_image_stats_from_rgba8(img.width(), img.height(), img.as_raw())
    }

    #[test]
    fn transparent_film_is_blank_whatever_its_rgb() {
        let s = stats(&[
            [255, 0, 0, 0],
            [0, 255, 0, 0],
            [0, 0, 255, 0],
            [255, 255, 255, 0],
        ]);
        assert!(s.is_blank, "fully transparent RGBA: {s:?}");
        assert_eq!(s.max_luma, 0.0);
    }

    #[test]
    fn sprite_on_transparent_film_is_content() {
        let s = stats(&[[0, 0, 0, 0], [255, 80, 0, 255], [0, 0, 0, 0], [0, 0, 0, 0]]);
        assert!(!s.is_blank, "bright sprite on transparent film: {s:?}");
    }

    #[test]
    fn opaque_uniform_image_is_blank() {
        let s = stats(&[
            [128, 128, 128, 255],
            [128, 128, 128, 255],
            [128, 128, 128, 255],
            [128, 128, 128, 255],
        ]);
        assert!(s.is_blank, "opaque uniform: {s:?}");
    }

    #[test]
    fn black_silhouette_on_transparent_film_is_content() {
        let s = stats(&[[0, 0, 0, 0], [0, 0, 0, 255], [0, 0, 0, 255], [0, 0, 0, 0]]);
        assert!(
            !s.is_blank,
            "opaque black silhouette on transparent film: {s:?}"
        );
    }

    #[test]
    fn opaque_varied_image_is_content() {
        let s = stats(&[
            [255, 0, 0, 255],
            [0, 255, 0, 255],
            [0, 0, 255, 255],
            [255, 255, 255, 255],
        ]);
        assert!(!s.is_blank, "opaque varied RGB: {s:?}");
    }
}

#[cfg(test)]
mod review_tests {
    use super::*;
    use image::Rgb;

    #[test]
    fn inclusive_crop_tracks_glints_and_subject_in_absolute_coordinates() {
        let mut img = RgbImage::new(6, 4);
        for (x, y) in [(0, 0), (2, 1), (5, 3)] {
            img.put_pixel(x, y, Rgb([255; 3]));
        }
        img.put_pixel(3, 2, Rgb([81, 24, 39]));
        img.put_pixel(4, 2, Rgb([80, 24, 39]));
        img.put_pixel(4, 3, Rgb([200; 3]));
        let result = stats(
            &img,
            &StatsOptions {
                crop: "2,1,100,99".parse().unwrap(),
                luma_above: Some(200.),
                luma_below: Some(0.5),
                mask: Some("r>80,g<25,b<40".parse().unwrap()),
            },
        )
        .unwrap();
        assert_eq!(result.bounds, [2, 1, 5, 3]);
        assert_eq!(
            result.luma_above.unwrap(),
            Coverage {
                pixels: 2,
                pct: 200. / 12.,
                centroid: Some([3.5, 2.]),
                bbox: Some([2, 1, 5, 3]),
            }
        );
        assert_eq!(result.luma_below.unwrap().pixels, 7);
        assert_eq!(
            result.mask.unwrap(),
            Coverage {
                pixels: 1,
                pct: 100. / 12.,
                centroid: Some([3., 2.]),
                bbox: Some([3, 2, 3, 2]),
            }
        );
        assert_eq!(
            (result.r.min, result.r.p50, result.r.p90, result.r.max),
            (0, 0, 255, 255)
        );
    }

    #[test]
    fn crop_units_empty_masks_and_invalid_inputs() {
        for (s, bounds) in [
            ("0,0,1,1", [0, 0, 1, 1]),
            ("norm:0,0,1,1", [0, 0, 4, 2]),
            ("0.5,0,1,0.5", [2, 0, 4, 1]),
            ("px:-4,-5,0,0", [0; 4]),
        ] {
            assert_eq!(s.parse::<Crop>().unwrap().resolve(5, 3).unwrap(), bounds);
        }
        for s in ["0,0,1", "2,0,1,2", "norm:0,0,2,1", "0,0,NaN,1", "0,0,1,1,1"] {
            assert!(s.parse::<Crop>().is_err());
        }
        for s in ["", "r>80,", "a>1", "r>>0", "r>256", "b<NaN", "g=-1"] {
            assert!(s.parse::<Mask>().is_err());
        }
        let img = RgbImage::new(2, 1);
        let mut opt = StatsOptions {
            mask: Some("r>=0,r<0".parse().unwrap()),
            ..Default::default()
        };
        let hit = stats(&img, &opt).unwrap().mask.unwrap();
        assert_eq!(
            hit,
            Coverage {
                pixels: 0,
                pct: 0.,
                centroid: None,
                bbox: None
            }
        );
        opt.luma_below = Some(f64::NAN);
        assert!(stats(&img, &opt).is_err());
        assert!(stats(&RgbImage::new(0, 0), &StatsOptions::default()).is_err());
    }

    #[test]
    fn threshold_only_affects_changed_region() {
        let a = RgbImage::new(3, 1);
        let mut b = a.clone();
        b.put_pixel(0, 0, Rgb([255; 3]));
        b.put_pixel(1, 0, Rgb([3, 4, 0]));
        b.put_pixel(2, 0, Rgb([0, 0, 4]));
        let crop = "1,0,2,0".parse().unwrap();
        let d = diff(&a, &b, crop, 3).unwrap();
        assert_eq!(d.mae, 11. / 6.);
        assert_eq!(d.rmse, (41_f64 / 6.).sqrt());
        assert!((d.psnr_db.unwrap() - 10. * (255_f64.powi(2) * 6. / 41.).log10()).abs() < 1e-12);
        assert_eq!((d.changed_pixels, d.changed_bbox), (2, Some([1, 0, 2, 0])));
        let quiet = diff(&a, &b, crop, 4).unwrap();
        assert_eq!((quiet.changed_pixels, quiet.changed_bbox), (0, None));
        assert!(!quiet.identical);
        assert_eq!(quiet.rmse, d.rmse);
        assert!(diff(&a, &RgbImage::new(1, 1), crop, 0).is_err());
    }

    #[test]
    fn exr_linear_rgb_is_transferred_and_clipped_before_comparison() {
        let path =
            std::env::temp_dir().join(format!("ba-imaging-review-{}.exr", std::process::id()));
        exr::prelude::write_rgb_file(&path, 2, 1, |x, _| {
            if x == 0 {
                (-0.5f32, 0.5f32, 1.5f32)
            } else {
                (0.003, 0., 1.)
            }
        })
        .unwrap();
        let decoded = load_rgb8(&path);
        std::fs::remove_file(&path).unwrap();
        let img = decoded.unwrap();
        assert_eq!(img.as_raw(), &[0, 188, 255, 10, 0, 255]);
        assert_eq!(stats(&img, &StatsOptions::default()).unwrap().g.mean, 94.);
        assert!(diff(&img, &img, Crop::default(), 0).unwrap().identical);
    }
}
