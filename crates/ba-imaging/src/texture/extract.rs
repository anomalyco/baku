use super::color;
use anyhow::{Result, bail, ensure};
use glam::{DMat3, DVec2, Vec4};
use image::RgbaImage;
use rayon::prelude::*;

/// Extraction region in oriented source pixel-centre coordinates.
#[derive(Clone, Copy, Debug)]
pub enum Region {
    Box([f64; 4]),
    Quad([[f64; 2]; 4]),
}

/// Optional lattice period hint for periodic quilting (in output pixels).
#[derive(Clone, Copy, Debug, Default)]
pub enum PeriodHint {
    #[default]
    Auto,
    Fixed([f64; 2]),
}

/// Spatial resolution metrics of an extracted swatch.
#[derive(Clone, Copy, Debug)]
pub struct ExtractMetrics {
    pub source_span: [f64; 2],
    pub source_px_per_texel: [f64; 2],
}

/// Quality and retained-span metrics from periodic quilting.
#[derive(Clone, Copy, Debug)]
pub struct TileMetrics {
    pub seam_mae: f64,
    pub span_scale: [f64; 2],
}

pub fn validate_period(hint: PeriodHint, size: (u32, u32)) -> Result<()> {
    if let PeriodHint::Fixed([px, py]) = hint {
        ensure!(
            px.is_finite()
                && py.is_finite()
                && px >= 2.0
                && py >= 2.0
                && px < size.0 as f64
                && py < size.1 as f64,
            "period ({px}x{py}) must be >= 2 and smaller than output size ({}x{})",
            size.0,
            size.1
        );
    }
    Ok(())
}

impl Region {
    fn validate_and_quad(self, w: u32, h: u32) -> Result<([[f64; 2]; 4], [f64; 2])> {
        ensure!(w > 0 && h > 0, "empty source image");
        let (wf, hf) = (w as f64, h as f64);
        let in_x = |x: f64| x.is_finite() && x >= 0.0 && x < wf;
        let in_y = |y: f64| y.is_finite() && y >= 0.0 && y < hf;
        match self {
            Region::Box([x0, y0, x1, y1]) => {
                let mut bad = Vec::new();
                if !in_x(x0) {
                    bad.push(format!("x0={x0}"));
                }
                if !in_y(y0) {
                    bad.push(format!("y0={y0}"));
                }
                if !in_x(x1) {
                    bad.push(format!("x1={x1}"));
                }
                if !in_y(y1) {
                    bad.push(format!("y1={y1}"));
                }
                if !bad.is_empty() {
                    bail!(
                        "box outside source ({w}x{h}, valid x: 0..{}, y: 0..{}): {}",
                        w - 1,
                        h - 1,
                        bad.join(", ")
                    );
                }
                ensure!(
                    x1 > x0 && y1 > y0,
                    "invalid box: expected x0 < x1 and y0 < y1"
                );
                let quad = [[x0, y0], [x1, y0], [x1, y1], [x0, y1]];
                Ok((quad, [x1 - x0, y1 - y0]))
            }
            Region::Quad(quad) => {
                let mut bad = Vec::new();
                for (i, &[x, y]) in quad.iter().enumerate() {
                    if !in_x(x) || !in_y(y) {
                        bad.push(format!("p{i}=({x},{y})"));
                    }
                }
                if !bad.is_empty() {
                    bail!(
                        "quad outside source ({w}x{h}, valid x: 0..{}, y: 0..{}): {}",
                        w - 1,
                        h - 1,
                        bad.join(", ")
                    );
                }
                let q = quad.map(DVec2::from_array);
                let span_x = 0.5 * (q[0].distance(q[1]) + q[3].distance(q[2]));
                let span_y = 0.5 * (q[0].distance(q[3]) + q[1].distance(q[2]));
                Ok((quad, [span_x, span_y]))
            }
        }
    }
}

/// Unit square to pixel centres, TL TR BR BL. The third column is translation.
#[derive(Clone, Copy)]
pub struct Homography(DMat3);
impl Homography {
    pub fn new(quad: [[f64; 2]; 4]) -> Result<Self> {
        let q = quad.map(DVec2::from_array);
        for i in 0..4 {
            ensure!(
                (q[(i + 1) % 4] - q[i]).perp_dot(q[(i + 2) % 4] - q[(i + 1) % 4]) > 1e-8,
                "quad must be convex, clockwise in image coordinates"
            );
        }
        let [a, b, c, d] = q;
        let u = b - c;
        let v = d - c;
        let r = a - b + c - d;
        let g = r.perp_dot(v) / u.perp_dot(v);
        let h = u.perp_dot(r) / u.perp_dot(v);
        Ok(Self(DMat3::from_cols(
            (b - a + b * g).extend(g),
            (d - a + d * h).extend(h),
            a.extend(1.),
        )))
    }
    pub fn inverse(self) -> Self {
        Self(self.0.inverse())
    }
    pub fn map(self, p: [f64; 2]) -> [f64; 2] {
        let v = self.0 * DVec2::from_array(p).extend(1.);
        (v.truncate() / v.z).to_array()
    }
}

fn cubic(t: f32) -> [f32; 4] {
    let a = t * t;
    let b = a * t;
    [
        a - 0.5 * (b + t),
        1. - 2.5 * a + 1.5 * b,
        0.5 * t + 2. * a - 1.5 * b,
        0.5 * (b - a),
    ]
}

fn resolve_size(span: [f64; 2], size: (u32, u32), keep_aspect: bool) -> Result<(u32, u32)> {
    if keep_aspect {
        let long = size.0.max(size.1);
        ensure!(long >= 2, "size must be at least 2");
        let [sx, sy] = span;
        ensure!(sx > 0.0 && sy > 0.0, "degenerate extraction region");
        let limit = f64::from(long);
        let (w, h) = if sx >= sy {
            (
                long,
                ((long as f64) * (sy / sx)).round().clamp(2.0, limit) as u32,
            )
        } else {
            (
                ((long as f64) * (sx / sy)).round().clamp(2.0, limit) as u32,
                long,
            )
        };
        Ok((w, h))
    } else {
        ensure!(size.0 >= 2 && size.1 >= 2, "size must be at least 2");
        Ok(size)
    }
}

pub fn extract_region(
    src: &RgbaImage,
    region: Region,
    size: (u32, u32),
    keep_aspect: bool,
) -> Result<(RgbaImage, ExtractMetrics)> {
    let (_, span) = region.validate_and_quad(src.width(), src.height())?;
    extract_pixels(src, region, resolve_size(span, size, keep_aspect)?)
}

/// Rectify a region to explicit buffer dimensions without command-level size policy.
pub fn extract_pixels(
    src: &RgbaImage,
    region: Region,
    (out_w, out_h): (u32, u32),
) -> Result<(RgbaImage, ExtractMetrics)> {
    ensure!(
        out_w >= 2 && out_h >= 2 && u64::from(out_w) * u64::from(out_h) <= isize::MAX as u64 / 4,
        "invalid output dimensions"
    );
    let (w, h) = src.dimensions();
    let (quad, span) = region.validate_and_quad(w, h)?;
    let transform = Homography::new(quad)?;
    let mut out = RgbaImage::new(out_w, out_h);
    let step_x = 1. / (out_w - 1) as f64;
    let step_y = 1. / (out_h - 1) as f64;
    out.par_chunks_mut(out_w as usize * 4)
        .enumerate()
        .for_each(|(y, row)| {
            for (x, p) in row.as_chunks_mut::<4>().0.iter_mut().enumerate() {
                let [u, v] = transform
                    .map([x as f64 * step_x, y as f64 * step_y])
                    .map(|t| t.max(0.) as f32);
                let mut c = Vec4::ZERO;
                let wx = cubic(u.fract());
                for (j, wy) in cubic(v.fract()).into_iter().enumerate() {
                    let sy = (v as u32 + j as u32).saturating_sub(1).min(h - 1);
                    for (i, &weight) in wx.iter().enumerate() {
                        let sx = (u as u32 + i as u32).saturating_sub(1).min(w - 1);
                        c += color::premul(&src.get_pixel(sx, sy).0) * (weight * wy);
                    }
                }
                *p = color::straight(c);
            }
        });
    let metrics = ExtractMetrics {
        source_span: span,
        source_px_per_texel: [
            span[0] / (out_w - 1) as f64,
            span[1] / (out_h - 1) as f64,
        ],
    };
    Ok((out, metrics))
}

pub fn extract(src: &RgbaImage, quad: [[f64; 2]; 4], size: u32) -> Result<RgbaImage> {
    extract_region(src, Region::Quad(quad), (size, size), false).map(|(img, _)| img)
}

fn choose_period(
    n: u32,
    lines: u32,
    hint: Option<f64>,
    pixel: &impl Fn(u32, u32) -> Vec4,
) -> u32 {
    if n < 12 {
        return n - (n / 5).max(1);
    }
    let p_min = (n * 55 / 100).max(2);
    let p_max = (n - (n / 10).max(2)).max(p_min);
    let max_cmp = (n / 8).max(4);
    let sy = (lines / 64).max(1);

    let lag_score = |p: u32| -> f32 {
        let ov = n - p;
        let cmp_w = ov.min(max_cmp).max(1);
        let sx = (cmp_w / 24).max(1);
        let mut sum = 0.0_f32;
        let mut count = 0_u32;
        let mut y = 0;
        while y < lines {
            let mut x = 0;
            while x < cmp_w {
                sum += pixel(x, y).distance_squared(pixel(x + p, y));
                count += 1;
                x += sx;
            }
            y += sy;
        }
        sum / count.max(1) as f32
    };

    if let Some(h) = hint {
        let h = h.clamp(2.0, (n - 2) as f64);
        let k = ((n as f64 * 0.80) / h).round().max(1.0);
        let mut target_f = (k * h).round();
        if target_f > p_max as f64 {
            let k_down = ((p_max as f64) / h).floor().max(1.0);
            target_f = (k_down * h).round();
        } else if target_f < p_min as f64 {
            let k_up = ((p_min as f64) / h).ceil().max(1.0);
            let up = (k_up * h).round();
            if up <= (n - 2) as f64 {
                target_f = up;
            }
        }
        let target = target_f.clamp(2.0, (n - 2) as f64) as u32;
        let win = (h * 0.10).clamp(0.0, 6.0).round() as u32;
        let lo = target.saturating_sub(win).max(2);
        let hi = (target + win).min(n - 2);
        let mut best_p = target;
        let mut best_cost = f32::INFINITY;
        for p in lo..=hi {
            let dist_bias = 1.0 + 0.01 * p.abs_diff(target) as f32;
            let cost = lag_score(p) * dist_bias;
            if cost < best_cost {
                best_cost = cost;
                best_p = p;
            }
        }
        return best_p;
    }

    // Auto period detection via 2D overlap self-similarity with mild preference
    // for larger periods on non-periodic surfaces so genuine lattice periods win
    // cleanly without cropping away half an irregular texture.
    let step = (n / 256).max(1);
    let span = (p_max - p_min).max(1) as f32;
    let reg_score = |p: u32| -> f32 {
        let bias = 1.0 + 0.08 * (p_max - p) as f32 / span;
        lag_score(p) * bias
    };

    let mut top = [(p_max, f32::INFINITY); 2];
    let mut p = p_min;
    while p <= p_max {
        let s = reg_score(p);
        if s < top[0].1 {
            top[1] = top[0];
            top[0] = (p, s);
        } else if s < top[1].1 {
            top[1] = (p, s);
        }
        p += step;
    }
    let mut best_p = top[0].0;
    let mut best_s = top[0].1;
    if step > 1 {
        for &(center, _) in &top {
            if !best_s.is_finite() {
                continue;
            }
            let lo = center.saturating_sub(step).max(p_min);
            let hi = (center + step).min(p_max);
            for cand in lo..=hi {
                let s = reg_score(cand);
                if s < best_s {
                    best_s = s;
                    best_p = cand;
                }
            }
        }
    }
    best_p
}

fn find_periodic_seam(
    lines: u32,
    overlap: u32,
    period: u32,
    pixel: &impl Fn(u32, u32) -> Vec4,
) -> Vec<u32> {
    let ov = overlap as usize;
    let mut err = vec![0.0_f32; lines as usize * ov];
    let mut col_err = vec![0.0_f32; ov];
    for y in 0..lines as usize {
        let row = &mut err[y * ov..(y + 1) * ov];
        for x in 0..ov {
            let e = pixel(x as u32, y as u32).distance_squared(pixel(x as u32 + period, y as u32));
            row[x] = e;
            col_err[x] += e;
        }
    }

    // Pick up to 5 well-spaced low-error anchors (plus the centre) so periodic
    // seams follow natural troughs/joints rather than cutting mid-feature.
    let mut order: Vec<usize> = (0..ov).collect();
    order.sort_by(|&a, &b| col_err[a].total_cmp(&col_err[b]));
    let sep = (ov / 6).max(1);
    let mut anchors = Vec::with_capacity(5);
    for idx in order {
        if anchors
            .iter()
            .all(|&a: &usize| a.abs_diff(idx) >= sep)
        {
            anchors.push(idx);
            if anchors.len() == 4 {
                break;
            }
        }
    }
    let mid = ov / 2;
    if !anchors.contains(&mid) {
        anchors.push(mid);
    }

    let mut best_cost = f32::INFINITY;
    let mut best_seam = vec![mid as u32; lines as usize];
    let mut cuts = vec![0_u32; lines as usize * ov];
    let mut cost = vec![0.0_f32; ov];
    let mut last = vec![0.0_f32; ov];

    for anchor in anchors {
        cost.fill(0.0);
        for y in 0..lines as usize {
            last.copy_from_slice(&cost);
            let row_err = &err[y * ov..(y + 1) * ov];
            let row_cuts = &mut cuts[y * ov..(y + 1) * ov];
            for x in 0..ov {
                let lo = x.saturating_sub(1);
                let hi = (x + 1).min(ov - 1);
                let mut prev = lo;
                for c in (lo + 1)..=hi {
                    if last[c].total_cmp(&last[prev]).is_lt() {
                        prev = c;
                    }
                }
                row_cuts[x] = prev as u32;
                cost[x] = if (y == 0 || y + 1 == lines as usize) && x != anchor {
                    f32::INFINITY
                } else {
                    last[prev] + row_err[x]
                };
            }
        }
        let total = cost[anchor];
        if total < best_cost {
            best_cost = total;
            let mut cut = anchor as u32;
            for y in (0..lines as usize).rev() {
                best_seam[y] = cut;
                cut = cuts[y * ov + cut as usize];
            }
        }
    }
    best_seam
}

/// Quilt overlapping copies with period-aligned minimum-cost connected cuts per
/// axis. Samples one full period including the duplicated endpoint so borders
/// agree exactly (matching the periodic convention in `lighting::detail` and
/// Tear `P-TEX-2`/`P-TEX-6`). Returns wrap-around seam MAE in 0..=1 sRGB and
/// the retained span fraction along X and Y.
pub fn tile_with(img: &mut RgbaImage, hint: PeriodHint) -> TileMetrics {
    let mut mae_sum = 0.0_f64;
    let mut axes = 0_u32;
    let mut span_scale = [1.0_f64; 2];

    for vertical in [false, true] {
        let (n, lines) = if vertical {
            (img.height(), img.width())
        } else {
            img.dimensions()
        };
        if n < 2 || lines == 0 {
            continue;
        }
        let before = img.clone();
        let coords = |x, y| if vertical { (y, x) } else { (x, y) };
        let pixel = |x, y| {
            let (u, v) = coords(x, y);
            color::premul(&before.get_pixel(u, v).0)
        };
        let axis_hint = match hint {
            PeriodHint::Auto => None,
            PeriodHint::Fixed([px, py]) => Some(if vertical { py } else { px }),
        };
        let period = choose_period(n, lines, axis_hint, &pixel);
        let overlap = n - period;
        span_scale[usize::from(vertical)] = period as f64 / n as f64;
        let seam = find_periodic_seam(lines, overlap, period, &pixel);

        // Measure exact sRGB wrap-around seam MAE along the chosen cut.
        let mut srgb_err = 0.0_f64;
        for y in 0..lines {
            let cut = seam[y as usize];
            let (u0, v0) = coords(cut, y);
            let (u1, v1) = coords(cut + period, y);
            let a = before.get_pixel(u0, v0).0;
            let b = before.get_pixel(u1, v1).0;
            srgb_err += (a[0].abs_diff(b[0]) as f64
                + a[1].abs_diff(b[1]) as f64
                + a[2].abs_diff(b[2]) as f64)
                / (3.0 * 255.0);
        }
        let axis_mae = srgb_err / lines as f64;
        mae_sum += axis_mae;
        axes += 1;

        // Keep sharp seams crisp on phase-aligned structured patterns while
        // widening the blend on gradual non-periodic ramps.
        let blend_t = ((axis_mae as f32 - 0.06) / 0.18).clamp(0.0, 1.0);
        let target_radius = 1.5 + blend_t * 4.5;
        let radius = (overlap as f32 * 0.45).min(target_radius).clamp(0.5, overlap as f32 * 0.5);
        let use_cubic = period >= 4;

        let width = img.width() as usize;
        let len = width * img.height() as usize * 4;
        img.as_mut()[..len]
            .par_chunks_mut(width * 4)
            .enumerate()
            .for_each(|(v, row)| {
                for (u, p) in row.as_chunks_mut::<4>().0.iter_mut().enumerate() {
                    let (x, y) = coords(u as u32, v as u32);
                    let cut = seam[y as usize];
                    let t = ((x % (n - 1)) as f32 / (n - 1) as f32 * period as f32
                        + period as f32 * 0.5)
                        % period as f32;
                    let sample = |i: u32| {
                        if i >= overlap {
                            return pixel(i, y);
                        }
                        // Never cross-fade outside the overlap. Move a cut at
                        // the boundary inwards to retain a full ramp.
                        let pivot = (cut as f32).clamp(radius, overlap as f32 - radius);
                        let blend =
                            ((i as f32 - (pivot - radius)) / (2. * radius)).clamp(0., 1.);
                        pixel(i + period, y).lerp(pixel(i, y), blend)
                    };
                    let i = t.floor() as u32 % period;
                    let color = if use_cubic {
                        let w = cubic(t.fract());
                        let i0 = (i + period - 1) % period;
                        let i1 = i;
                        let i2 = (i + 1) % period;
                        let i3 = (i + 2) % period;
                        sample(i0) * w[0]
                            + sample(i1) * w[1]
                            + sample(i2) * w[2]
                            + sample(i3) * w[3]
                    } else {
                        sample(i).lerp(sample((i + 1) % period), t.fract())
                    };
                    *p = color::straight(color);
                }
            });
    }
    TileMetrics {
        seam_mae: if axes == 0 {
            0.0
        } else {
            mae_sum / axes as f64
        },
        span_scale,
    }
}

pub fn tile(img: &mut RgbaImage) {
    let _ = tile_with(img, PeriodHint::Auto);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resolve_size_accepts_large_dimensions_and_rejects_degenerate_ones() {
        assert_eq!(
            resolve_size([2.0, 1.0], (8192, 8192), false).unwrap(),
            (8192, 8192)
        );
        assert_eq!(
            resolve_size([2.0, 1.0], (8192, 8192), true).unwrap(),
            (8192, 4096)
        );
        assert!(resolve_size([2.0, 1.0], (1, 1), false).is_err());
        assert!(resolve_size([0.0, 1.0], (8192, 8192), true).is_err());
    }
}
