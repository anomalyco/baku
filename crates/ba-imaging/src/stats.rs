//! Luminance statistics for rendered images (RS-02).
//!
//! Statistics are computed over 8-bit sRGB values normalised to 0..1, matching
//! the pure-Rust skeleton contract. Grayscale images are expanded to RGB first.
//! RGBA images are measured over black: each pixel's luma is premultiplied by its
//! alpha, so a transparent film reads as dark, and alpha itself counts towards
//! "not blank" (an opaque black silhouette on transparent film is content).

use image::RgbImage;
use serde::{Deserialize, Serialize};
use std::path::Path;

/// Luminance statistics for one image.
#[derive(Debug, Clone, Serialize, Deserialize)]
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

/// Statistics of top-down RGBA8 pixels as they read back from the PNG
/// `encode_png_rgba8(.., with_alpha)` writes of them: without alpha, the alpha channel is dropped.
pub fn compute_image_stats_from_pixels(
    width: u32,
    height: u32,
    rgba: &[u8],
    with_alpha: bool,
) -> Result<ImageStats, String> {
    if rgba.len() != width as usize * height as usize * 4 {
        return Err(format!(
            "RGBA buffer has {} bytes for a {width}x{height} image",
            rgba.len()
        ));
    }
    if with_alpha {
        return Ok(compute_image_stats_from_rgba8(width, height, rgba));
    }
    let rgb = rgba
        .as_chunks::<4>()
        .0
        .iter()
        .flat_map(|px| [px[0], px[1], px[2]])
        .collect();
    let rgb = RgbImage::from_raw(width, height, rgb).ok_or("RGB buffer size mismatch")?;
    Ok(compute_image_stats_from_rgb8(&rgb))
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
    let (width, height) = img.dimensions();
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

    for px in img.pixels() {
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
