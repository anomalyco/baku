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
    let reader = image::ImageReader::open(path)
        .map_err(|e| format!("failed to open image {}: {e}", path.display()))?
        .with_guessed_format()
        .map_err(|e| format!("failed to open image {}: {e}", path.display()))?;
    if reader.format() == Some(image::ImageFormat::OpenExr) {
        let decoded = crate::exr_io::read_exr_rgba_from_reader(reader.into_inner(), None)
            .map_err(|e| format!("failed to open image {}: {e}", path.display()))?;
        if decoded.has_alpha {
            let rgba = decoded.to_srgb8_rgba();
            return Ok(compute_image_stats_from_rgba8(
                rgba.width(),
                rgba.height(),
                rgba.as_raw(),
            ));
        }
        return Ok(compute_image_stats_from_rgb8(&decoded.to_srgb8_rgb()));
    }
    let img = reader
        .decode()
        .map_err(|e| format!("failed to open image {}: {e}", path.display()))?;
    // Decide before converting: to_rgb8() would composite the alpha away (transparent
    // film becomes black RGB), losing both the visibility and the silhouette.
    if img.color().has_alpha() {
        let rgba = img.into_rgba8();
        return Ok(compute_image_stats_from_rgba8(
            rgba.width(),
            rgba.height(),
            rgba.as_raw(),
        ));
    }
    Ok(compute_image_stats_from_rgb8(&img.into_rgb8()))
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

pub(crate) mod input;
pub use input::{Crop, Mask, load_rgb8, load_rgb8_layer};

/// Display-referred RGB8 statistics. Unlike render blank detection these
/// measure stored color, ignoring alpha. Luma is Rec.709 rounded to a byte.
#[derive(Default, Debug)]
pub struct StatsOptions {
    pub crop: Crop,
    pub luma_above: Option<f64>,
    pub luma_below: Option<f64>,
    pub mask: Option<Mask>,
    /// Optional OpenEXR layer name or dotted channel prefix (e.g. `beauty`, `normal`).
    pub layer: Option<String>,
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

    fn merge(&mut self, other: Self) {
        self.count += other.count;
        self.sum_x += other.sum_x;
        self.sum_y += other.sum_y;
        if let Some([x0, y0, x1, y1]) = other.bbox {
            let b = self.bbox.get_or_insert([x0, y0, x1, y1]);
            *b = [b[0].min(x0), b[1].min(y0), b[2].max(x1), b[3].max(y1)];
        }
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

// Split large standalone measurements into horizontal strips. The CLI
// already schedules independent files for a batch; avoid nested workers.
fn strips<T: Send>(bounds: [u32; 4], parallel: bool, f: impl Fn([u32; 4]) -> T + Sync) -> Vec<T> {
    let [x0, y0, x1, y1] = bounds;
    let jobs = if parallel && area(bounds) >= 512 * 1024 {
        std::thread::available_parallelism()
            .map_or(1, usize::from)
            .min(8)
            .min((y1 - y0 + 1) as usize)
    } else {
        1
    };
    if jobs == 1 {
        return vec![f(bounds)];
    }
    std::thread::scope(|scope| {
        let row = |i: usize| y0 + ((y1 - y0 + 1) as u64 * i as u64 / jobs as u64) as u32;
        let mut handles = Vec::new();
        let work = &f;
        for i in 1..jobs {
            let strip = [x0, row(i), x1, row(i + 1) - 1];
            handles.push(scope.spawn(move || work(strip)));
        }
        let mut parts = vec![f([x0, y0, x1, row(1) - 1])];
        parts.extend(handles.into_iter().map(|h| h.join().unwrap()));
        parts
    })
}

/// Measure an image file. Scan RGBA renders in place to avoid a full-frame RGB copy.
pub fn stats_file(path: &Path, options: &StatsOptions) -> Result<Stats, String> {
    measure_file(path, options, true)
}

/// Like stats_file, with strip workers disabled for file-parallel batches.
pub fn stats_file_serial(path: &Path, options: &StatsOptions) -> Result<Stats, String> {
    measure_file(path, options, false)
}

fn measure_file(path: &Path, options: &StatsOptions, parallel: bool) -> Result<Stats, String> {
    measure_image(
        input::decode(path, options.layer.as_deref())?,
        options,
        parallel,
    )
}

pub fn stats_bytes(path: &Path, bytes: &[u8], options: &StatsOptions) -> Result<Stats, String> {
    measure_image(
        input::decode_bytes(path, bytes, options.layer.as_deref())?,
        options,
        true,
    )
}

fn measure_image(
    image: image::DynamicImage,
    options: &StatsOptions,
    parallel: bool,
) -> Result<Stats, String> {
    match image {
        image::DynamicImage::ImageRgba8(img) => {
            measure::<4>(&img, img.dimensions(), options, parallel)
        }
        other => {
            let img = other.into_rgb8();
            measure::<3>(&img, img.dimensions(), options, parallel)
        }
    }
}

/// Four histograms and all requested spatial measurements in one pass.
pub fn stats(img: &RgbImage, options: &StatsOptions) -> Result<Stats, String> {
    measure::<3>(img, img.dimensions(), options, true)
}

fn measure<const C: usize>(
    data: &[u8],
    (width, height): (u32, u32),
    options: &StatsOptions,
    parallel: bool,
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
    let parts = strips(bounds, parallel, |bounds| {
        let [mut light, mut dark, mut masked] = [Hits::default(), Hits::default(), Hits::default()];
        let mut hist = [[0u64; 256]; 4];
        let mut odd = [[0u64; 256]; 4];
        let spatial = above < 255 || below > 0 || options.mask.is_some();
        let luma = |p: [u8; C]| {
            ((2126 * u32::from(p[0]) + 7152 * u32::from(p[1]) + 722 * u32::from(p[2]) + 5000)
                / 10000) as u8
        };
        let add = |bins: &mut [[u64; 256]; 4], p: [u8; C], l: u8| {
            bins[0][l as usize] += 1;
            bins[1][p[0] as usize] += 1;
            bins[2][p[1] as usize] += 1;
            bins[3][p[2] as usize] += 1;
        };
        for (dy, row) in rows::<C>(data, width, bounds).enumerate() {
            let y = bounds[1] + dy as u32;
            // Four independent lumas per group and two histogram banks
            // break the increment dependency on long flat runs.
            let tail = if spatial {
                row
            } else {
                let (groups, tail) = row.as_chunks::<4>();
                for group in groups {
                    let levels = group.map(luma);
                    add(&mut hist, group[0], levels[0]);
                    add(&mut odd, group[1], levels[1]);
                    add(&mut hist, group[2], levels[2]);
                    add(&mut odd, group[3], levels[3]);
                }
                tail
            };
            for (dx, p) in tail.iter().enumerate() {
                let [r, g, b] = [p[0], p[1], p[2]];
                let x = bounds[0] + dx as u32;
                let l = luma(*p);
                add(&mut hist, *p, l);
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
        if !spatial {
            for (x, y) in hist.as_flattened_mut().iter_mut().zip(odd.as_flattened()) {
                *x += y;
            }
        }
        (hist, light, dark, masked)
    });
    let [mut light, mut dark, mut masked] = [Hits::default(), Hits::default(), Hits::default()];
    let mut hist = [[0u64; 256]; 4];
    for (h, a, b, c) in parts {
        light.merge(a);
        dark.merge(b);
        masked.merge(c);
        for (dst, src) in hist.iter_mut().zip(h) {
            for (x, y) in dst.iter_mut().zip(src) {
                *x += y;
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

/// An owned frame for consecutive comparisons. Keep RGBA8 in its
/// native layout: comparisons ignore alpha without stripping it.
pub struct DiffFrame(image::DynamicImage);

impl DiffFrame {
    pub fn load(path: &Path) -> Result<Self, String> {
        Self::load_layer(path, None)
    }

    pub fn load_layer(path: &Path, layer: Option<&str>) -> Result<Self, String> {
        Ok(Self::decoded(input::decode(path, layer)?))
    }

    pub fn from_bytes(path: &Path, bytes: &[u8]) -> Result<Self, String> {
        Self::from_bytes_layer(path, bytes, None)
    }

    pub fn from_bytes_layer(
        path: &Path,
        bytes: &[u8],
        layer: Option<&str>,
    ) -> Result<Self, String> {
        Ok(Self::decoded(input::decode_bytes(path, bytes, layer)?))
    }

    fn decoded(image: image::DynamicImage) -> Self {
        let img = match image {
            rgba @ image::DynamicImage::ImageRgba8(_) => rgba,
            other => image::DynamicImage::ImageRgb8(other.into_rgb8()),
        };
        Self(img)
    }

    pub fn compare(&self, other: &Self, crop: Crop, threshold: u8) -> Result<Diff, String> {
        use image::DynamicImage::{ImageRgb8 as Rgb, ImageRgba8 as Rgba};
        match (&self.0, &other.0) {
            (Rgb(a), Rgb(b)) => diff(a, b, crop, threshold),
            (Rgb(a), Rgba(b)) => {
                delta::<3, 4>(a, a.dimensions(), b, b.dimensions(), crop, threshold)
            }
            (Rgba(a), Rgb(b)) => {
                delta::<4, 3>(a, a.dimensions(), b, b.dimensions(), crop, threshold)
            }
            (Rgba(a), Rgba(b)) => {
                delta::<4, 4>(a, a.dimensions(), b, b.dimensions(), crop, threshold)
            }
            _ => unreachable!(),
        }
    }
}

/// Errors use all RGB samples. Only the changed region uses the threshold:
/// a pixel changes if any absolute channel delta strictly exceeds it.
pub fn diff(a: &RgbImage, b: &RgbImage, crop: Crop, threshold: u8) -> Result<Diff, String> {
    delta::<3, 3>(a, a.dimensions(), b, b.dimensions(), crop, threshold)
}

fn delta<const A: usize, const B: usize>(
    a: &[u8],
    (width, height): (u32, u32),
    b: &[u8],
    (w, h): (u32, u32),
    crop: Crop,
    threshold: u8,
) -> Result<Diff, String> {
    if (width, height) != (w, h) {
        return Err(format!(
            "image dimensions differ: {width}x{height} vs {w}x{h}"
        ));
    }
    let bounds = crop.resolve(width, height)?;
    let n = area(bounds);
    let mut hits = Hits::default();
    let (mut sum, mut squared, mut max_abs_diff) = (0u64, 0u64, 0u8);
    for (abs, sq, max, changes) in strips(bounds, true, |bounds| {
        let mut hits = Hits::default();
        let (mut sum, mut squared, mut max_abs_diff) = (0u64, 0u64, 0u8);
        for (dy, (left, right)) in rows::<A>(a, width, bounds)
            .zip(rows::<B>(b, width, bounds))
            .enumerate()
        {
            // Independent lane reductions let LLVM vectorize absolute
            // deltas and squares. Bound every u32 partial below overflow.
            let mut first = usize::MAX;
            let mut last = 0;
            for (j, (p, q)) in left.chunks(4096).zip(right.chunks(4096)).enumerate() {
                let (mut subtotal, mut energy, mut count) = (0u32, 0u32, 0u32);
                let mut peak = 0;
                for (i, (p, q)) in p.iter().zip(q).enumerate() {
                    let d = [
                        p[0].abs_diff(q[0]),
                        p[1].abs_diff(q[1]),
                        p[2].abs_diff(q[2]),
                    ];
                    let m = d[0].max(d[1]).max(d[2]);
                    for x in d {
                        subtotal += u32::from(x);
                        energy += u32::from(x).pow(2);
                    }
                    peak = peak.max(m);
                    if m > threshold {
                        count += 1;
                        first = first.min(j * 4096 + i);
                        last = j * 4096 + i;
                    }
                }
                sum += u64::from(subtotal);
                squared += u64::from(energy);
                max_abs_diff = max_abs_diff.max(peak);
                hits.count += u64::from(count);
            }
            if first != usize::MAX {
                let y = bounds[1] + dy as u32;
                hits.merge(Hits {
                    bbox: Some([bounds[0] + first as u32, y, bounds[0] + last as u32, y]),
                    ..Default::default()
                });
            }
        }
        (sum, squared, max_abs_diff, hits)
    }) {
        sum += abs;
        squared += sq;
        max_abs_diff = max_abs_diff.max(max);
        hits.merge(changes);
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
                layer: None,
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

    #[test]
    fn exr_beauty_and_named_layer_stats_and_diff() {
        use exr::prelude::{
            AnyChannel, AnyChannels, Compression, Encoding, FlatSamples, Image, Layer,
            LayerAttributes, SmallVec, WritableImage,
        };
        let write_multi = |path: &Path, beauty_r: f32, normal_b: f32| {
            let mut list: SmallVec<[AnyChannel<FlatSamples>; 4]> = SmallVec::new();
            for (name, vals) in [
                ("beauty.R", vec![beauty_r, 0.0]),
                ("beauty.G", vec![0.5, 0.0]),
                ("beauty.B", vec![0.0, 0.0]),
                ("beauty.A", vec![1.0, 1.0]),
                ("normal.R", vec![0.0, 0.0]),
                ("normal.G", vec![0.0, 0.0]),
                ("normal.B", vec![normal_b, normal_b]),
                ("depth", vec![3.0, 4.0]),
            ] {
                list.push(AnyChannel::new(name, FlatSamples::F32(vals)));
            }
            let encoding = Encoding {
                compression: Compression::ZIP16,
                ..Encoding::FAST_LOSSLESS
            };
            let layer = Layer::new((2, 1), LayerAttributes::default(), encoding, AnyChannels::sort(list));
            Image::from_layer(layer).write().to_file(path).unwrap();
        };

        let pid = std::process::id();
        let a = std::env::temp_dir().join(format!("ba-imaging-beauty-a-{pid}.exr"));
        let b = std::env::temp_dir().join(format!("ba-imaging-beauty-b-{pid}.exr"));
        write_multi(&a, 1.5, 1.0);
        write_multi(&b, 0.0, 1.0);

        let st = stats_file(&a, &StatsOptions::default()).unwrap();
        assert_eq!(st.r.max, 255);
        assert_eq!(st.g.max, 188);
        assert_eq!(st.b.max, 0);

        let summary = compute_image_stats(&a).unwrap();
        assert!(!summary.is_blank);
        assert!(summary.mean_luma > 0.1);

        let normal_st = stats_file(
            &a,
            &StatsOptions {
                layer: Some("normal".into()),
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!((normal_st.r.max, normal_st.g.max, normal_st.b.min), (0, 0, 255));

        let err = stats_file(
            &a,
            &StatsOptions {
                layer: Some("bogus".into()),
                ..Default::default()
            },
        )
        .unwrap_err();
        assert!(err.contains("beauty") && err.contains("normal") && err.contains("depth"), "{err}");

        let fa = DiffFrame::load(&a).unwrap();
        let fb = DiffFrame::load(&b).unwrap();
        let d = fa.compare(&fb, Crop::default(), 0).unwrap();
        assert!(!d.identical && d.changed_pixels == 1);

        let na = DiffFrame::load_layer(&a, Some("normal")).unwrap();
        let nb = DiffFrame::load_layer(&b, Some("normal")).unwrap();
        assert!(na.compare(&nb, Crop::default(), 0).unwrap().identical);

        let _ = std::fs::remove_file(&a);
        let _ = std::fs::remove_file(&b);
    }
}

#[test]
fn mixed_alpha_strips_preserve_rgb_histograms_and_threshold_boundaries() {
    let rgb = RgbImage::from_fn(4103, 137, |x, y| {
        image::Rgb([x as u8, y as u8, (x * y) as u8])
    });
    let mut rgba = image::RgbaImage::from_fn(4103, 137, |x, y| {
        let [r, g, b] = rgb.get_pixel(x, y).0;
        image::Rgba([r, g, b, (x + y) as u8])
    });
    let opt = StatsOptions {
        luma_above: Some(120.3),
        luma_below: Some(90.),
        mask: Some("r>=14,b<120".parse().unwrap()),
        ..Default::default()
    };
    assert_eq!(
        measure::<4>(&rgba, rgba.dimensions(), &opt, true).unwrap(),
        measure::<3>(&rgb, rgb.dimensions(), &opt, false).unwrap()
    );
    for (x, y) in [(1, 2), (4096, 127), (4102, 136)] {
        rgba.get_pixel_mut(x, y).0[1] += 3;
    }
    let a = DiffFrame(rgb.into());
    let b = DiffFrame(rgba.into());
    let d = a.compare(&b, Crop::default(), 2).unwrap();
    assert_eq!(d.changed_pixels, 3);
    assert_eq!(d.changed_bbox, Some([1, 2, 4102, 136]));
    assert_eq!(d.max_abs_diff, 3);
    let quiet = b.compare(&a, Crop::default(), 3).unwrap();
    assert_eq!(quiet.changed_pixels, 0);
    assert_eq!(quiet.rmse, d.rmse);
    assert_eq!(quiet.mae, d.mae);
}
