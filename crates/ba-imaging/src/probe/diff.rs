//! Pair comparison in floats: error norms, signed bias, SSIM, silhouette
//! overlap and the worst grid tiles.

use super::{Frame, Space, finite, luma, round6};
use rayon::prelude::*;
use serde::Serialize;

#[derive(Clone, Debug)]
pub struct DiffOptions {
    /// A pixel is over when any channel differs by more than this.
    pub threshold: f32,
    /// Columns and rows of the tile grid.
    pub grid: [u32; 2],
    pub worst_tiles: usize,
    /// Distance from the border colour that makes a pixel foreground.
    pub foreground: f32,
}

impl Default for DiffOptions {
    fn default() -> Self {
        Self {
            threshold: 0.02,
            grid: [8, 8],
            worst_tiles: 4,
            foreground: 0.08,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Tile {
    pub x: u32,
    pub y: u32,
    pub w: u32,
    pub h: u32,
    pub pixels: u64,
    pub mae: f64,
    pub rmse: f64,
    pub max_delta: f64,
    /// Mean of actual minus reference per channel.
    pub bias_rgb: [f64; 3],
}

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Iou {
    pub value: f64,
    /// alpha, background or mask.
    pub source: &'static str,
    pub actual_pct: f64,
    pub reference_pct: f64,
}

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Diff {
    pub width: u32,
    pub height: u32,
    pub space: &'static str,
    /// Pixels measured: inside the mask and finite in both images.
    pub pixels: u64,
    pub nonfinite: [u64; 2],
    pub identical: bool,
    pub mae: f64,
    pub rmse: f64,
    /// Peak 1; null when the images match exactly.
    pub psnr_db: Option<f64>,
    pub ssim: f64,
    pub max_delta: f64,
    pub over_threshold_pct: f64,
    pub bias_rgb: [f64; 3],
    pub bias_luma: f64,
    /// Mean of actual over mean of reference; null where the reference mean is zero.
    /// For a light pass this is how much too strong or too weak the light is.
    pub ratio_rgb: [Option<f64>; 3],
    pub ratio_luma: Option<f64>,
    pub iou: Iou,
    pub tiles: Vec<Tile>,
    pub hint: String,
}

#[derive(Clone, Copy, Default)]
struct Acc {
    n: u64,
    abs: [f64; 3],
    sq: [f64; 3],
    sum: [f64; 3],
    /// Sums of the actual and of the reference image's samples.
    level: [f64; 3],
    ref_level: [f64; 3],
    max: f64,
    over: u64,
}

impl Acc {
    fn merge(&mut self, o: &Self) {
        self.n += o.n;
        for c in 0..3 {
            self.abs[c] += o.abs[c];
            self.sq[c] += o.sq[c];
            self.sum[c] += o.sum[c];
            self.level[c] += o.level[c];
            self.ref_level[c] += o.ref_level[c];
        }
        self.max = self.max.max(o.max);
        self.over += o.over;
    }

    fn mae(&self) -> f64 {
        if self.n == 0 {
            0.
        } else {
            self.abs.iter().sum::<f64>() / (3 * self.n) as f64
        }
    }

    fn rmse(&self) -> f64 {
        if self.n == 0 {
            0.
        } else {
            (self.sq.iter().sum::<f64>() / (3 * self.n) as f64).sqrt()
        }
    }

    fn bias(&self) -> [f64; 3] {
        self.sum
            .map(|s| if self.n == 0 { 0. } else { s / self.n as f64 })
    }
}

/// Tile `i` of `count` over `size` pixels: its first pixel.
fn edge(i: u32, count: u32, size: u32) -> u32 {
    (u64::from(i) * u64::from(size) / u64::from(count)) as u32
}

/// Foreground of one frame: its alpha when asked for and present, otherwise
/// the distance from the median colour of its outer ring.
pub fn silhouette(frame: &Frame, foreground: f32, alpha: bool) -> Vec<bool> {
    if let Some(alpha) = frame.alpha.as_ref().filter(|_| alpha) {
        return alpha.par_iter().map(|a| *a > 0.5).collect();
    }
    let (w, h) = (frame.width as usize, frame.height as usize);
    let mut ring: [Vec<f32>; 3] = Default::default();
    let mut push = |x: usize, y: usize| {
        let p = frame.rgb[y * w + x];
        if finite(p) {
            for c in 0..3 {
                ring[c].push(p[c]);
            }
        }
    };
    for x in 0..w {
        push(x, 0);
        push(x, h - 1);
    }
    for y in 1..h.saturating_sub(1) {
        push(0, y);
        push(w - 1, y);
    }
    let background = ring.map(|mut v| {
        if v.is_empty() {
            return 0.;
        }
        let mid = v.len() / 2;
        *v.select_nth_unstable_by(mid, f32::total_cmp).1
    });
    frame
        .rgb
        .par_iter()
        .map(|p| {
            finite(*p)
                && (0..3)
                    .map(|c| (p[c] - background[c]).abs())
                    .fold(0., f32::max)
                    > foreground
        })
        .collect()
}

fn iou(a: &[bool], r: &[bool], source: &'static str) -> Iou {
    let (mut both, mut either, mut na, mut nr) = (0u64, 0u64, 0u64, 0u64);
    for (a, r) in a.iter().zip(r) {
        both += u64::from(*a && *r);
        either += u64::from(*a || *r);
        na += u64::from(*a);
        nr += u64::from(*r);
    }
    let n = a.len().max(1) as f64;
    Iou {
        value: if either == 0 {
            1.
        } else {
            both as f64 / either as f64
        },
        source,
        actual_pct: 100. * na as f64 / n,
        reference_pct: 100. * nr as f64 / n,
    }
}

const TAPS: [f32; 11] = {
    // Gaussian, sigma 1.5, normalised: the window of Wang et al. (2004).
    [
        0.001_028_380_1,
        0.007_598_758,
        0.036_000_773,
        0.109_360_69,
        0.213_005_53,
        0.266_011_72,
        0.213_005_53,
        0.109_360_69,
        0.036_000_773,
        0.007_598_758,
        0.001_028_380_1,
    ]
};

/// Mean structural similarity of two luma planes over the counted pixels.
/// Edges repeat the border sample. The planes are scaled to a dynamic range of 1.
fn ssim(a: &[f32], r: &[f32], w: usize, h: usize, counted: &[bool]) -> f64 {
    let (c1, c2) = (0.01f32.powi(2), 0.03f32.powi(2));
    // Moments are taken about the common mean level: variances of nearly
    // flat images then come from small numbers, not from the difference of
    // two large ones. Pixels that are not measured sit at that level.
    let (mut sum, mut n) = (0f64, 0u64);
    for i in 0..w * h {
        if counted[i] {
            sum += f64::from(a[i]) + f64::from(r[i]);
            n += 2;
        }
    }
    let level = if n == 0 { 0. } else { (sum / n as f64) as f32 };
    // Horizontal pass of the five moments: each row holds five planes of
    // w samples. Padded rows keep every tap loop branch-free.
    let mut rows = vec![0f32; 5 * w * h];
    rows.par_chunks_mut(5 * w).enumerate().for_each(|(y, out)| {
        let pad = |src: &[f32]| -> Vec<f32> {
            let at = |x: usize| {
                if counted[y * w + x] {
                    src[x] - level
                } else {
                    0.
                }
            };
            let mut row = Vec::with_capacity(w + 10);
            row.extend(std::iter::repeat_n(at(0), 5));
            row.extend((0..w).map(at));
            row.extend(std::iter::repeat_n(at(w - 1), 5));
            row
        };
        let (a, r) = (pad(&a[y * w..(y + 1) * w]), pad(&r[y * w..(y + 1) * w]));
        let (ma, rest) = out.split_at_mut(w);
        let (mr, rest) = rest.split_at_mut(w);
        let (aa, rest) = rest.split_at_mut(w);
        let (rr, ar) = rest.split_at_mut(w);
        for (k, tap) in TAPS.iter().enumerate() {
            let (a, r) = (&a[k..k + w], &r[k..k + w]);
            for x in 0..w {
                let (p, q) = (a[x], r[x]);
                ma[x] += tap * p;
                mr[x] += tap * q;
                aa[x] += tap * (p * p);
                rr[x] += tap * (q * q);
                // p * q first: the measure must not depend on which image is which.
                ar[x] += tap * (p * q);
            }
        }
    });
    // Row sums are added in row order: the result does not depend on scheduling.
    let sums: Vec<(f64, u64)> = (0..h)
        .into_par_iter()
        .map(|y| {
            let mut m = vec![0f32; 5 * w];
            for (k, tap) in TAPS.iter().enumerate() {
                let row = (y + k).saturating_sub(5).min(h - 1) * 5 * w;
                for (m, v) in m.iter_mut().zip(&rows[row..row + 5 * w]) {
                    *m += tap * v;
                }
            }
            let (mut sum, mut n) = (0f64, 0u64);
            for x in 0..w {
                if !counted[y * w + x] {
                    continue;
                }
                let (da, dr) = (m[x], m[w + x]);
                let (aa, rr, ar) = (m[2 * w + x], m[3 * w + x], m[4 * w + x]);
                let (va, vr, cov) = (aa - da * da, rr - dr * dr, ar - da * dr);
                let (ma, mr) = (da + level, dr + level);
                // Two bounded ratios: their numerators' product could overflow.
                let value = ((2. * (ma * mr) + c1) / (ma * ma + mr * mr + c1))
                    * ((2. * cov + c2) / (va + vr + c2));
                // Rounding may not push a pixel past the measure's own bounds.
                sum += f64::from(value.clamp(-1., 1.));
                n += 1;
            }
            (sum, n)
        })
        .collect();
    let (sum, n) = sums.iter().fold((0., 0), |a, b| (a.0 + b.0, a.1 + b.1));
    if n == 0 { 1. } else { sum / n as f64 }
}

fn hint(bias: [f64; 3], bias_luma: f64, ratio: Option<f64>, space: Space) -> String {
    let t = 0.01;
    let mut parts = Vec::new();
    if bias_luma.abs() >= t {
        // Scene-linear light scales: say by how much, not only by how far.
        let times = match ratio {
            Some(r) if space == Space::Linear && r > 0. => format!(", {r:.3}x the reference"),
            _ => String::new(),
        };
        parts.push(format!(
            "{:+.3} {} ({} luma{times})",
            bias_luma,
            if bias_luma > 0. { "brighter" } else { "darker" },
            space.name()
        ));
    }
    let warm = bias[0] - bias[2];
    if warm.abs() >= t {
        parts.push(format!(
            "{} (R{:+.3} B{:+.3})",
            if warm > 0. { "warmer" } else { "cooler" },
            bias[0],
            bias[2]
        ));
    }
    let green = bias[1] - (bias[0] + bias[2]) / 2.;
    if green.abs() >= t {
        parts.push(format!(
            "{} (G{:+.3})",
            if green > 0. {
                "greener"
            } else {
                "more magenta"
            },
            bias[1]
        ));
    }
    if parts.is_empty() {
        "no global colour or brightness bias above 0.01; check tiles and highpass_rms".into()
    } else {
        format!("actual is {} than reference", parts.join(", "))
    }
}

/// Compare two frames of one size and space. `roi` limits every error norm;
/// `shapes` replaces the automatic silhouettes (actual, reference).
pub fn diff(
    actual: &Frame,
    reference: &Frame,
    roi: Option<&[bool]>,
    shapes: Option<(&[bool], &[bool])>,
    options: &DiffOptions,
) -> Result<Diff, String> {
    let (w, h) = (actual.width as usize, actual.height as usize);
    if (actual.width, actual.height) != (reference.width, reference.height) {
        return Err(format!(
            "image dimensions differ: {}x{} vs {}x{}",
            actual.width, actual.height, reference.width, reference.height
        ));
    }
    if actual.space != reference.space {
        return Err("the images are in different spaces".into());
    }
    let n = w * h;
    if roi.is_some_and(|m| m.len() != n)
        || shapes.is_some_and(|(a, r)| a.len() != n || r.len() != n)
    {
        return Err("mask size differs from the image".into());
    }
    let [cols, rows] = options.grid;
    if cols == 0 || rows == 0 || cols as usize > w || rows as usize > h || cols * rows > 4096 {
        return Err(format!(
            "grid {cols}x{rows} does not fit a {w}x{h} image (1..4096 tiles, at most one per pixel)"
        ));
    }
    let threshold = options.threshold;
    let mut column = vec![0u32; w];
    for t in 0..cols {
        column[edge(t, cols, w as u32) as usize..edge(t + 1, cols, w as u32) as usize].fill(t);
    }
    let counted: Vec<bool> = (0..n)
        .into_par_iter()
        .map(|i| roi.is_none_or(|m| m[i]) && finite(actual.rgb[i]) && finite(reference.rgb[i]))
        .collect();
    let bands: Vec<(Vec<Acc>, f64)> = (0..h)
        .into_par_iter()
        .map(|y| {
            let mut tiles = vec![Acc::default(); cols as usize];
            let mut luma_sum = 0f64;
            for x in 0..w {
                let i = y * w + x;
                if !counted[i] {
                    continue;
                }
                let (p, q) = (actual.rgb[i], reference.rgb[i]);
                let acc = &mut tiles[column[x] as usize];
                let mut worst = 0f64;
                for c in 0..3 {
                    // In f64: two finite floats can be further apart than f32 holds.
                    let d = f64::from(p[c]) - f64::from(q[c]);
                    acc.abs[c] += d.abs();
                    acc.sq[c] += d * d;
                    acc.sum[c] += d;
                    acc.level[c] += f64::from(p[c]);
                    acc.ref_level[c] += f64::from(q[c]);
                    worst = worst.max(d.abs());
                }
                acc.n += 1;
                acc.max = acc.max.max(worst);
                acc.over += u64::from(worst > f64::from(threshold));
                luma_sum += f64::from(luma(p)) - f64::from(luma(q));
            }
            (tiles, luma_sum)
        })
        .collect();
    let mut grid = vec![Acc::default(); (cols * rows) as usize];
    let mut total = Acc::default();
    let mut luma_sum = 0f64;
    let mut row = 0u32;
    for (y, (tiles, luma)) in bands.iter().enumerate() {
        while row + 1 < rows && edge(row + 1, rows, h as u32) <= y as u32 {
            row += 1;
        }
        for (col, acc) in tiles.iter().enumerate() {
            grid[row as usize * cols as usize + col].merge(acc);
            total.merge(acc);
        }
        luma_sum += luma;
    }
    let mut tiles: Vec<(usize, &Acc)> = grid
        .iter()
        .enumerate()
        .filter(|(_, a)| a.max > 0.)
        .collect();
    tiles.sort_by(|a, b| b.1.mae().total_cmp(&a.1.mae()).then(a.0.cmp(&b.0)));
    let tiles = tiles
        .into_iter()
        .take(options.worst_tiles)
        .map(|(i, acc)| {
            let (col, row) = (i as u32 % cols, i as u32 / cols);
            let (x, y) = (edge(col, cols, w as u32), edge(row, rows, h as u32));
            Tile {
                x,
                y,
                w: edge(col + 1, cols, w as u32) - x,
                h: edge(row + 1, rows, h as u32) - y,
                pixels: acc.n,
                mae: round6(acc.mae()),
                rmse: round6(acc.rmse()),
                max_delta: round6(acc.max),
                bias_rgb: acc.bias().map(round6),
            }
        })
        .collect();
    // SSIM's constants assume a known range: 1 for display values, the
    // largest measured magnitude of either image for scene-linear ones.
    // Both planes are divided by it and are zero where nothing is measured,
    // so a sky depth outside the mask cannot swamp the object inside it.
    let measured = |f: &Frame, i: usize| {
        let l = luma(f.rgb[i]);
        if counted[i] && l.is_finite() { l } else { 0. }
    };
    let peak = match actual.space {
        Space::Display => 1.,
        Space::Linear => (0..n)
            .into_par_iter()
            .map(|i| measured(actual, i).abs().max(measured(reference, i).abs()))
            .reduce(|| 1., f32::max),
    };
    let plane = |f: &Frame| -> Vec<f32> {
        (0..n)
            .into_par_iter()
            .map(|i| measured(f, i) / peak)
            .collect()
    };
    let (la, lr) = (plane(actual), plane(reference));
    let shape = || match shapes {
        Some((a, r)) => iou(a, r, "mask"),
        None => {
            // Alpha is a silhouette pair when both frames carry it and one has a shape.
            let cut = |f: &&Frame| {
                f.alpha
                    .as_ref()
                    .is_some_and(|a| a.iter().any(|v| *v < 0.999))
            };
            let pair = [actual, reference];
            let alpha = pair.iter().all(|f| f.alpha.is_some()) && pair.iter().any(cut);
            let (a, r) = rayon::join(
                || silhouette(actual, options.foreground, alpha),
                || silhouette(reference, options.foreground, alpha),
            );
            iou(&a, &r, if alpha { "alpha" } else { "background" })
        }
    };
    let (ssim, iou) = rayon::join(|| ssim(&la, &lr, w, h, &counted), shape);
    let rmse = total.rmse();
    let bias = total.bias();
    let bias_luma = if total.n == 0 {
        0.
    } else {
        luma_sum / total.n as f64
    };
    let identical = total.n > 0 && total.max == 0. && total.n == n as u64;
    // Each image's own sum: a difference of sums would keep rounding where the reference is black.
    let ratio = |actual: f64, reference: f64| {
        let value = actual / reference;
        (reference.abs() > 1e-12 * total.n as f64 && value.is_finite()).then(|| round6(value))
    };
    let weighted = |sums: [f64; 3]| 0.2126 * sums[0] + 0.7152 * sums[1] + 0.0722 * sums[2];
    let ratio_rgb = [0, 1, 2].map(|c| ratio(total.level[c], total.ref_level[c]));
    let ratio_luma = ratio(weighted(total.level), weighted(total.ref_level));
    Ok(Diff {
        width: actual.width,
        height: actual.height,
        space: actual.space.name(),
        pixels: total.n,
        nonfinite: [actual.nonfinite, reference.nonfinite],
        identical,
        mae: round6(total.mae()),
        rmse: round6(rmse),
        psnr_db: (rmse > 0.).then(|| round6(-20. * rmse.log10())),
        ssim: round6(ssim),
        max_delta: round6(total.max),
        over_threshold_pct: round6(if total.n == 0 {
            0.
        } else {
            100. * total.over as f64 / total.n as f64
        }),
        bias_rgb: bias.map(round6),
        bias_luma: round6(bias_luma),
        ratio_rgb,
        ratio_luma,
        iou,
        tiles,
        hint: hint(bias, bias_luma, ratio_luma, actual.space),
    })
}
