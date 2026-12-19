//! Whole-image and per-region statistics in floats, plus the high-pass
//! residual that separates crisp micro-detail from a smoothed surface.

use super::{Frame, Space, decode, finite, luma, round6};
use rayon::prelude::*;
use serde::Serialize;

#[derive(Clone, Debug, PartialEq, serde::Deserialize)]
pub struct Region {
    pub name: String,
    pub x: u32,
    pub y: u32,
    pub w: u32,
    pub h: u32,
}

#[derive(Clone, Debug)]
pub struct StatsOptions {
    /// Half-width of the box blur the high-pass subtracts: window 2r+1.
    pub highpass_radius: u32,
    pub regions: Vec<Region>,
    /// Row of a horizontal scanline: a pixel index, or a fraction below 1.
    pub profile_y: Option<f64>,
    /// Column of a vertical scanline.
    pub profile_x: Option<f64>,
    pub profile_bins: usize,
}

impl Default for StatsOptions {
    fn default() -> Self {
        Self {
            highpass_radius: 3,
            regions: Vec::new(),
            profile_y: None,
            profile_x: None,
            profile_bins: 48,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Luma {
    pub min: f64,
    pub p5: f64,
    pub p50: f64,
    pub p95: f64,
    pub max: f64,
    pub mean: f64,
    pub std: f64,
}

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct RegionStats {
    pub name: String,
    pub x: u32,
    pub y: u32,
    pub w: u32,
    pub h: u32,
    /// Finite pixels inside the mask.
    pub pixels: u64,
    pub nonfinite: u64,
    pub mean: [f64; 3],
    pub std: [f64; 3],
    pub luma: Luma,
    pub saturation_mean: f64,
    /// log2 of linear p95 over linear p5 luma, with a floor of 1/4096.
    pub dynamic_range_stops: f64,
    /// Share of pixels with luma at or above 0.995.
    pub clipped_white_pct: f64,
    /// Share of pixels with luma at or below 0.005.
    pub crushed_black_pct: f64,
    /// RMS of luma minus its box blur: micro-detail contrast.
    pub highpass_rms: f64,
}

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Profile {
    /// The pixel row or column sampled.
    pub at: u32,
    pub luma: Vec<f64>,
    pub r: Vec<f64>,
    pub g: Vec<f64>,
    pub b: Vec<f64>,
}

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Stats {
    pub width: u32,
    pub height: u32,
    pub space: &'static str,
    pub channels: u8,
    pub highpass_radius: u32,
    pub whole: RegionStats,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub regions: Vec<RegionStats>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub profile_y: Option<Profile>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub profile_x: Option<Profile>,
}

/// `cols` by `rows` cells covering the image, named r0c0 from the top left.
pub fn grid_regions(
    width: u32,
    height: u32,
    [cols, rows]: [u32; 2],
) -> Result<Vec<Region>, String> {
    if cols == 0 || rows == 0 || cols > width || rows > height || cols * rows > 1024 {
        return Err(format!(
            "grid {cols}x{rows} does not fit a {width}x{height} image (1..1024 cells, at most one per pixel)"
        ));
    }
    let edge =
        |i: u32, count: u32, size: u32| (u64::from(i) * u64::from(size) / u64::from(count)) as u32;
    let mut out = Vec::with_capacity((cols * rows) as usize);
    for r in 0..rows {
        for c in 0..cols {
            let (x, y) = (edge(c, cols, width), edge(r, rows, height));
            out.push(Region {
                name: format!("r{r}c{c}"),
                x,
                y,
                w: edge(c + 1, cols, width) - x,
                h: edge(r + 1, rows, height) - y,
            });
        }
    }
    Ok(out)
}

/// Sums of `src` over the window i-radius..=i+radius, clipped to the slice.
/// Each sum only adds: a prefix and a suffix inside blocks of one window
/// (van Herk, Gil-Werman), so a huge sample elsewhere in the row cannot
/// cancel the small ones, as it would in a running or integral sum.
fn window_sums(src: &[f64], radius: usize, out: &mut [f64]) {
    let n = src.len();
    let block = 2 * radius + 1;
    let (mut prefix, mut suffix) = (vec![0f64; n], vec![0f64; n]);
    for start in (0..n).step_by(block) {
        let end = (start + block).min(n);
        let mut sum = 0.;
        for i in start..end {
            sum += src[i];
            prefix[i] = sum;
        }
        sum = 0.;
        for i in (start..end).rev() {
            sum += src[i];
            suffix[i] = sum;
        }
    }
    for (i, out) in out.iter_mut().enumerate() {
        let (first, last) = (i.saturating_sub(radius), (i + radius).min(n - 1));
        // One block: the window starts it or ends it (it is clipped by the
        // slice there). Two blocks: the tail of one and the head of the next.
        *out = if first / block != last / block {
            suffix[first] + prefix[last]
        } else if first % block == 0 {
            prefix[last]
        } else {
            suffix[first]
        };
    }
}

/// Luma minus the mean of the valid luma in its box, per pixel; zero where
/// the pixel itself is not valid. Exact for a flat image.
fn highpass(luma: &[f32], valid: &[bool], w: usize, h: usize, radius: usize) -> Vec<f32> {
    // Rows first: per pixel, the sum and the count of valid luma in its row window.
    let mut rows = vec![[0f64; 2]; w * h];
    rows.par_chunks_mut(w).enumerate().for_each(|(y, out)| {
        let at = |x: usize| y * w + x;
        let values: Vec<f64> = (0..w)
            .map(|x| {
                if valid[at(x)] {
                    f64::from(luma[at(x)])
                } else {
                    0.
                }
            })
            .collect();
        let counts: Vec<f64> = (0..w).map(|x| f64::from(u8::from(valid[at(x)]))).collect();
        let (mut sums, mut ns) = (vec![0f64; w], vec![0f64; w]);
        window_sums(&values, radius, &mut sums);
        window_sums(&counts, radius, &mut ns);
        for (out, (sum, n)) in out.iter_mut().zip(sums.into_iter().zip(ns)) {
            *out = [sum, n];
        }
    });
    // Then columns of those: the box.
    let columns: Vec<Vec<f32>> = (0..w)
        .into_par_iter()
        .map(|x| {
            let sums: Vec<f64> = (0..h).map(|y| rows[y * w + x][0]).collect();
            let counts: Vec<f64> = (0..h).map(|y| rows[y * w + x][1]).collect();
            let (mut total, mut n) = (vec![0f64; h], vec![0f64; h]);
            window_sums(&sums, radius, &mut total);
            window_sums(&counts, radius, &mut n);
            (0..h)
                .map(|y| {
                    let i = y * w + x;
                    if valid[i] {
                        (f64::from(luma[i]) - total[y] / n[y]) as f32
                    } else {
                        0.
                    }
                })
                .collect()
        })
        .collect();
    let mut out = vec![0f32; w * h];
    out.par_chunks_mut(w).enumerate().for_each(|(y, row)| {
        for (x, value) in row.iter_mut().enumerate() {
            *value = columns[x][y];
        }
    });
    out
}

/// Nearest-rank percentiles of `values`, which it reorders.
fn percentiles(values: &mut [f32], ranks: [u32; 3]) -> [f32; 3] {
    let n = values.len();
    if n == 0 {
        return [0.; 3];
    }
    let index = |p: u32| ((n as u64 * u64::from(p)).div_ceil(100).max(1) - 1) as usize;
    // Ascending ranks: each selection only has to look right of the last.
    let mut from = 0;
    ranks.map(|p| {
        let i = index(p).max(from);
        let (_, v, _) = values[from..].select_nth_unstable_by(i - from, f32::total_cmp);
        let v = *v;
        from = i;
        v
    })
}

fn measure(
    frame: &Frame,
    lumas: &[f32],
    valid: &[bool],
    high: &[f32],
    region: &Region,
) -> RegionStats {
    let w = frame.width as usize;
    let (x0, x1) = (region.x as usize, (region.x + region.w) as usize);
    #[derive(Default)]
    struct Part {
        values: Vec<f32>,
        sum: [f64; 3],
        sq: [f64; 3],
        scalars: [f64; 4],
        counts: [u64; 3],
    }
    let rows = region.y as usize..(region.y + region.h) as usize;
    // One part per row, merged in row order: sums do not depend on scheduling.
    let parts: Vec<Part> = rows
        .into_par_iter()
        .map(|y| {
            let mut part = Part::default();
            for i in y * w + x0..y * w + x1 {
                let p = frame.rgb[i];
                if !valid[i] {
                    part.counts[2] += u64::from(!finite(p));
                    continue;
                }
                for (c, v) in p.iter().enumerate() {
                    part.sum[c] += f64::from(*v);
                    part.sq[c] += f64::from(*v) * f64::from(*v);
                }
                let l = lumas[i];
                part.scalars[0] += f64::from(l);
                part.scalars[1] += f64::from(l) * f64::from(l);
                let top = p[0].max(p[1]).max(p[2]);
                if top > 1e-6 {
                    part.scalars[2] += f64::from((top - p[0].min(p[1]).min(p[2]).max(0.)) / top);
                }
                part.counts[0] += u64::from(l >= 0.995);
                part.counts[1] += u64::from(l <= 0.005);
                part.scalars[3] += f64::from(high[i]) * f64::from(high[i]);
                part.values.push(l);
            }
            part
        })
        .collect();
    let mut part = Part::default();
    for mut row in parts {
        part.values.append(&mut row.values);
        for c in 0..3 {
            part.sum[c] += row.sum[c];
            part.sq[c] += row.sq[c];
            part.counts[c] += row.counts[c];
        }
        for c in 0..4 {
            part.scalars[c] += row.scalars[c];
        }
    }
    let Part {
        mut values,
        sum,
        sq,
        scalars: [lsum, lsq, sat, hp],
        counts: [white, black, bad],
    } = part;
    let n = values.len() as f64;
    let mean = |s: f64| if n == 0. { 0. } else { s / n };
    let std = |s: f64, q: f64| (mean(q) - mean(s) * mean(s)).max(0.).sqrt();
    let (min, max) = values
        .iter()
        .fold((f32::INFINITY, f32::NEG_INFINITY), |(lo, hi), v| {
            (lo.min(*v), hi.max(*v))
        });
    let [p5, p50, p95] = percentiles(&mut values, [5, 50, 95]);
    let linear = |v: f32| match frame.space {
        Space::Display => decode(v),
        Space::Linear => v.max(0.),
    };
    let floor = 1. / 4096.;
    let stops = (f64::from(linear(p95).max(floor)) / f64::from(linear(p5).max(floor))).log2();
    RegionStats {
        name: region.name.clone(),
        x: region.x,
        y: region.y,
        w: region.w,
        h: region.h,
        pixels: values.len() as u64,
        nonfinite: bad,
        mean: [0, 1, 2].map(|c| round6(mean(sum[c]))),
        std: [0, 1, 2].map(|c| round6(std(sum[c], sq[c]))),
        luma: Luma {
            min: round6(if n == 0. { 0. } else { f64::from(min) }),
            p5: round6(f64::from(p5)),
            p50: round6(f64::from(p50)),
            p95: round6(f64::from(p95)),
            max: round6(if n == 0. { 0. } else { f64::from(max) }),
            mean: round6(mean(lsum)),
            std: round6(std(lsum, lsq)),
        },
        saturation_mean: round6(mean(sat)),
        dynamic_range_stops: round6(if n == 0. { 0. } else { stops }),
        clipped_white_pct: round6(100. * mean(white as f64)),
        crushed_black_pct: round6(100. * mean(black as f64)),
        highpass_rms: round6(mean(hp).sqrt()),
    }
}

fn profile(
    frame: &Frame,
    valid: &[bool],
    at: f64,
    horizontal: bool,
    bins: usize,
) -> Result<Profile, String> {
    let (w, h) = (frame.width as usize, frame.height as usize);
    let (across, along) = if horizontal { (h, w) } else { (w, h) };
    let name = if horizontal { "profile_y" } else { "profile_x" };
    if !at.is_finite() || at < 0. {
        return Err(format!(
            "{name} expects a pixel index or a fraction below 1"
        ));
    }
    let line = if at < 1. && at.fract() != 0. {
        (at * (across - 1) as f64).round() as usize
    } else {
        at as usize
    };
    if line >= across {
        return Err(format!("{name} {at} is outside 0..{}", across - 1));
    }
    let bins = bins.clamp(1, 64).min(along);
    let mut out = Profile {
        at: line as u32,
        luma: Vec::with_capacity(bins),
        r: Vec::with_capacity(bins),
        g: Vec::with_capacity(bins),
        b: Vec::with_capacity(bins),
    };
    for bin in 0..bins {
        let (from, to) = (bin * along / bins, (bin + 1) * along / bins);
        let (mut sum, mut n) = ([0f64; 3], 0u32);
        for t in from..to {
            let i = if horizontal {
                line * w + t
            } else {
                t * w + line
            };
            if valid[i] {
                for (sum, v) in sum.iter_mut().zip(frame.rgb[i]) {
                    *sum += f64::from(v);
                }
                n += 1;
            }
        }
        let mean = sum.map(|s| if n == 0 { 0. } else { s / f64::from(n) });
        out.r.push(round6(mean[0]));
        out.g.push(round6(mean[1]));
        out.b.push(round6(mean[2]));
        out.luma.push(round6(
            0.2126 * mean[0] + 0.7152 * mean[1] + 0.0722 * mean[2],
        ));
    }
    Ok(out)
}

/// Measure the whole frame and each region. `mask` limits every figure.
pub fn stats(
    frame: &Frame,
    mask: Option<&[bool]>,
    options: &StatsOptions,
) -> Result<Stats, String> {
    let (w, h) = (frame.width as usize, frame.height as usize);
    if mask.is_some_and(|m| m.len() != w * h) {
        return Err("mask size differs from the image".into());
    }
    if options.regions.len() > 1024 {
        return Err("at most 1024 regions".into());
    }
    for r in &options.regions {
        if r.w == 0
            || r.h == 0
            || u64::from(r.x) + u64::from(r.w) > w as u64
            || u64::from(r.y) + u64::from(r.h) > h as u64
        {
            return Err(format!(
                "patch '{}' [{},{} {}x{}] is empty or outside the {w}x{h} image",
                r.name, r.x, r.y, r.w, r.h
            ));
        }
    }
    let radius = options.highpass_radius;
    if !(1..=256).contains(&radius) {
        return Err("highpass_radius expects 1..256".into());
    }
    let valid: Vec<bool> = (0..w * h)
        .into_par_iter()
        .map(|i| mask.is_none_or(|m| m[i]) && finite(frame.rgb[i]))
        .collect();
    let lumas: Vec<f32> = frame
        .rgb
        .par_iter()
        .zip(&valid)
        .map(|(p, ok)| if *ok { luma(*p) } else { 0. })
        .collect();
    let high = highpass(&lumas, &valid, w, h, radius as usize);
    let whole = Region {
        name: "whole".into(),
        x: 0,
        y: 0,
        w: frame.width,
        h: frame.height,
    };
    let (whole, regions) = rayon::join(
        || measure(frame, &lumas, &valid, &high, &whole),
        || {
            options
                .regions
                .par_iter()
                .map(|r| measure(frame, &lumas, &valid, &high, r))
                .collect()
        },
    );
    Ok(Stats {
        width: frame.width,
        height: frame.height,
        space: frame.space.name(),
        channels: frame.channels,
        highpass_radius: radius,
        whole,
        regions,
        profile_y: options
            .profile_y
            .map(|at| profile(frame, &valid, at, true, options.profile_bins))
            .transpose()?,
        profile_x: options
            .profile_x
            .map(|at| profile(frame, &valid, at, false, options.profile_bins))
            .transpose()?,
    })
}
