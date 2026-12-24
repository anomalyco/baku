//! Filter and lens compositor nodes: Blur (all Blender 5.3 kernels + Fast
//! Gaussian IIR + Variable Size), Bokeh Blur, Bokeh Image, Glare (Bloom, Fog
//! Glow, Streaks, Ghosts, Simple Star), Defocus, Lens Distortion, Denoise,
//! 3x3 Filter, Dilate/Erode, Bilateral Blur, Directional Blur, and Pixelate.

use super::color::{hsv_to_rgb, rgb_to_hsv};
use super::image::{
    CompValue, ExtensionMode, FloatImage, Interpolation, lerp, lerp4, luminance, safe_div,
};
use rayon::prelude::*;
use std::f32::consts::PI;

// ---------------------------------------------------------------------------
// Blur (matches BLI_math_filter + COM_symmetric_separable_blur + Fast Gauss)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum BlurType {
    Box = 0,
    Tent = 1,
    Quad = 2,
    Cubic = 3,
    Catrom = 4,
    #[default]
    Gauss = 5,
    Mitch = 6,
    FastGauss = 7,
}

impl BlurType {
    pub fn from_i32(v: i32) -> Self {
        match v {
            0 => Self::Box,
            1 => Self::Tent,
            2 => Self::Quad,
            3 => Self::Cubic,
            4 => Self::Catrom,
            6 => Self::Mitch,
            7 => Self::FastGauss,
            _ => Self::Gauss,
        }
    }
}

#[inline]
fn filt_quadratic(mut x: f32) -> f32 {
    if x < 0.0 {
        x = -x;
    }
    if x < 0.5 {
        0.75 - x * x
    } else if x < 1.5 {
        let t = x - 1.5;
        0.5 * t * t
    } else {
        0.0
    }
}

#[inline]
fn filt_cubic(x: f32) -> f32 {
    let x2 = x * x;
    if x < 1.0 {
        (0.5 * x2 * x) - x2 + 2.0 / 3.0
    } else if x < 2.0 {
        let t = 2.0 - x;
        t * t * t / 6.0
    } else {
        0.0
    }
}

#[inline]
fn filt_catrom(x: f32) -> f32 {
    let x2 = x * x;
    if x < 1.0 {
        1.5 * x2 * x - 2.5 * x2 + 1.0
    } else if x < 2.0 {
        -0.5 * x2 * x + 2.5 * x2 - 4.0 * x + 2.0
    } else {
        0.0
    }
}

#[inline]
fn filt_mitchell(x: f32) -> f32 {
    let b = 1.0 / 3.0;
    let c = 1.0 / 3.0;
    let p0 = (6.0 - 2.0 * b) / 6.0;
    let p2 = (-18.0 + 12.0 * b + 6.0 * c) / 6.0;
    let p3 = (12.0 - 9.0 * b - 6.0 * c) / 6.0;
    let q0 = (8.0 * b + 24.0 * c) / 6.0;
    let q1 = (-12.0 * b - 48.0 * c) / 6.0;
    let q2 = (6.0 * b + 30.0 * c) / 6.0;
    let q3 = (-b - 6.0 * c) / 6.0;
    if x < 1.0 {
        p0 + x * x * (p2 + x * p3)
    } else if x < 2.0 {
        q0 + x * (q1 + x * (q2 + x * q3))
    } else {
        0.0
    }
}

/// Exact Blender `math::filter_kernel_value`.
#[inline]
pub fn filter_kernel_value(kind: BlurType, x: f32) -> f32 {
    const SCALE: f32 = 1.6;
    let ax = x.abs();
    match kind {
        BlurType::Box => {
            if ax > 1.0 {
                0.0
            } else {
                1.0
            }
        }
        BlurType::Tent => {
            if ax > 1.0 {
                0.0
            } else {
                1.0 - ax
            }
        }
        BlurType::Quad => filt_quadratic(ax * SCALE),
        BlurType::Cubic => filt_cubic(ax * SCALE),
        BlurType::Catrom => filt_catrom(ax * SCALE),
        BlurType::Mitch => filt_mitchell(ax * SCALE),
        BlurType::Gauss | BlurType::FastGauss => {
            const TWO_SCALE2: f32 = 2.0 * SCALE * SCALE;
            let sx = ax * 3.0 * SCALE;
            (1.0 / (PI * TWO_SCALE2).sqrt()) * (-sx * sx / TWO_SCALE2).exp()
        }
    }
}

fn symmetric_weights(kind: BlurType, radius: f32) -> Vec<f32> {
    let r = radius.max(0.0);
    let len = r.ceil() as usize + 1;
    let mut w = vec![0.0f32; len];
    w[0] = filter_kernel_value(kind, 0.0);
    let mut sum = w[0];
    let scale = if r > 0.0 { 1.0 / r } else { 0.0 };
    for (i, slot) in w.iter_mut().enumerate().skip(1) {
        let v = filter_kernel_value(kind, i as f32 * scale);
        *slot = v;
        sum += v * 2.0;
    }
    if sum > 0.0 {
        let inv = 1.0 / sum;
        for slot in &mut w {
            *slot *= inv;
        }
    } else {
        w[0] = 1.0;
    }
    w
}

/// Cache-friendly parallel transpose of a `FloatImage`.
fn transpose(src: &FloatImage) -> FloatImage {
    let (w, h) = (src.width, src.height);
    let mut dst = FloatImage::new(h, w);
    dst.pixels
        .par_chunks_mut(h.max(1))
        .enumerate()
        .for_each(|(x, dst_row)| {
            for (y, d) in dst_row.iter_mut().enumerate() {
                *d = src.pixels[y * w + x];
            }
        });
    dst
}

fn blur_horizontal_separable(src: &FloatImage, weights: &[f32], zero_border: bool) -> FloatImage {
    let (w, h) = (src.width, src.height);
    let r = weights.len().saturating_sub(1);
    if r == 0 || w == 0 || h == 0 {
        return src.clone();
    }
    let mut dst = FloatImage::new(w, h);
    let w0 = weights[0];
    let wi = w as isize;
    dst.pixels
        .par_chunks_mut(w)
        .zip(src.pixels.par_chunks(w))
        .for_each(|(drow, srow)| {
            // Fast interior loop with zero boundary branches.
            let inner_start = r.min(w);
            let inner_end = w.saturating_sub(r);
            for x in 0..inner_start {
                let c = srow[x];
                let mut acc = [c[0] * w0, c[1] * w0, c[2] * w0, c[3] * w0];
                for (k, &wk) in weights.iter().enumerate().skip(1) {
                    let lx = x as isize - k as isize;
                    let rx = x as isize + k as isize;
                    let lp = if lx < 0 {
                        if zero_border { [0.0; 4] } else { srow[0] }
                    } else {
                        srow[lx as usize]
                    };
                    let rp = if rx >= wi {
                        if zero_border { [0.0; 4] } else { srow[w - 1] }
                    } else {
                        srow[rx as usize]
                    };
                    acc[0] += (lp[0] + rp[0]) * wk;
                    acc[1] += (lp[1] + rp[1]) * wk;
                    acc[2] += (lp[2] + rp[2]) * wk;
                    acc[3] += (lp[3] + rp[3]) * wk;
                }
                drow[x] = acc;
            }
            for x in inner_start..inner_end {
                let c = srow[x];
                let mut acc = [c[0] * w0, c[1] * w0, c[2] * w0, c[3] * w0];
                for (k, &wk) in weights.iter().enumerate().skip(1) {
                    let lp = srow[x - k];
                    let rp = srow[x + k];
                    acc[0] += (lp[0] + rp[0]) * wk;
                    acc[1] += (lp[1] + rp[1]) * wk;
                    acc[2] += (lp[2] + rp[2]) * wk;
                    acc[3] += (lp[3] + rp[3]) * wk;
                }
                drow[x] = acc;
            }
            for x in inner_end.max(inner_start)..w {
                let c = srow[x];
                let mut acc = [c[0] * w0, c[1] * w0, c[2] * w0, c[3] * w0];
                for (k, &wk) in weights.iter().enumerate().skip(1) {
                    let lx = x as isize - k as isize;
                    let rx = x as isize + k as isize;
                    let lp = if lx < 0 {
                        if zero_border { [0.0; 4] } else { srow[0] }
                    } else {
                        srow[lx as usize]
                    };
                    let rp = if rx >= wi {
                        if zero_border { [0.0; 4] } else { srow[w - 1] }
                    } else {
                        srow[rx as usize]
                    };
                    acc[0] += (lp[0] + rp[0]) * wk;
                    acc[1] += (lp[1] + rp[1]) * wk;
                    acc[2] += (lp[2] + rp[2]) * wk;
                    acc[3] += (lp[3] + rp[3]) * wk;
                }
                drow[x] = acc;
            }
        });
    dst
}

/// O(1)-per-pixel 4th-order Deriche recursive Gaussian blur along rows.
fn deriche_horizontal(src: &FloatImage, sigma: f32, zero_border: bool) -> FloatImage {
    let (w, h) = (src.width, src.height);
    if w == 0 || h == 0 || sigma <= 0.0 {
        return src.clone();
    }
    // Deriche (1993) 4th-order Gaussian coefficients (matching Blender's deriche_gaussian_blur.cc).
    let s = sigma as f64;
    let a0 = 1.679_729_223_236_110_7;
    let a1 = 3.734_829_826_910_358;
    let b0 = 1.783_190_429_241_484_7;
    let b1 = 1.722_829_766_333_802_8;
    let c0 = -0.680_278_350_180_689_7;
    let c1 = -0.259_814_488_909_456_1;
    let w0 = 0.631_811_317_456_949_3;
    let w1 = 1.996_927_683_248_777;

    let eb0 = (-b0 / s).exp();
    let eb1 = (-b1 / s).exp();
    let cw0 = (w0 / s).cos();
    let sw0 = (w0 / s).sin();
    let cw1 = (w1 / s).cos();
    let sw1 = (w1 / s).sin();

    let n0 = a0 + c0;
    let n1 = eb1 * (c1 * sw1 - (c0 + 2.0 * a0) * cw1) + eb0 * (a1 * sw0 - (2.0 * c0 + a0) * cw0);
    let n2 = 2.0 * eb0 * eb1 * ((a0 + c0) * cw1 * cw0 - cw1 * a1 * sw0 - cw0 * c1 * sw1)
        + c0 * eb0 * eb0
        + a0 * eb1 * eb1;
    let n3 = eb1 * eb0 * eb0 * (c1 * sw1 - cw1 * c0) + eb0 * eb1 * eb1 * (a1 * sw0 - cw0 * a0);

    let d1 = -2.0 * eb1 * cw1 - 2.0 * eb0 * cw0;
    let d2 = 4.0 * cw1 * cw0 * eb0 * eb1 + eb1 * eb1 + eb0 * eb0;
    let d3 = -2.0 * cw0 * eb0 * eb1 * eb1 - 2.0 * cw1 * eb1 * eb0 * eb0;
    let d4 = eb0 * eb0 * eb1 * eb1;

    let m1 = n1 - d1 * n0;
    let m2 = n2 - d2 * n0;
    let m3 = n3 - d3 * n0;
    let m4 = -d4 * n0;

    // Normalize so a constant signal reproduces itself.
    let denom = 1.0 + d1 + d2 + d3 + d4;
    let sum_causal = (n0 + n1 + n2 + n3) / denom;
    let sum_anti = (m1 + m2 + m3 + m4) / denom;
    let norm = 1.0 / (sum_causal + sum_anti);

    let fc = [(n0 * norm) as f32, (n1 * norm) as f32, (n2 * norm) as f32, (n3 * norm) as f32];
    let fa = [(m1 * norm) as f32, (m2 * norm) as f32, (m3 * norm) as f32, (m4 * norm) as f32];
    let fd = [d1 as f32, d2 as f32, d3 as f32, d4 as f32];
    let bc_c = (sum_causal * norm) as f32;
    let bc_a = (sum_anti * norm) as f32;

    let mut dst = FloatImage::new(w, h);
    dst.pixels
        .par_chunks_mut(w)
        .zip(src.pixels.par_chunks(w))
        .for_each(|(drow, srow)| {
            let left = if zero_border { [0.0; 4] } else { srow[0] };
            let mut x1 = left;
            let mut x2 = left;
            let mut x3 = left;
            let init_c = left.map(|v| v * bc_c);
            let (mut y1, mut y2, mut y3, mut y4) = (init_c, init_c, init_c, init_c);
            for x in 0..w {
                let x0 = srow[x];
                let mut y0 = [0.0f32; 4];
                for c in 0..4 {
                    y0[c] = fc[0] * x0[c] + fc[1] * x1[c] + fc[2] * x2[c] + fc[3] * x3[c]
                        - (fd[0] * y1[c] + fd[1] * y2[c] + fd[2] * y3[c] + fd[3] * y4[c]);
                }
                drow[x] = y0;
                x3 = x2;
                x2 = x1;
                x1 = x0;
                y4 = y3;
                y3 = y2;
                y2 = y1;
                y1 = y0;
            }
            let right = if zero_border { [0.0; 4] } else { srow[w - 1] };
            let (mut x1, mut x2, mut x3, mut x4) = (right, right, right, right);
            let init_a = right.map(|v| v * bc_a);
            let (mut y1, mut y2, mut y3, mut y4) = (init_a, init_a, init_a, init_a);
            for x in (0..w).rev() {
                let mut y0 = [0.0f32; 4];
                for c in 0..4 {
                    y0[c] = fa[0] * x1[c] + fa[1] * x2[c] + fa[2] * x3[c] + fa[3] * x4[c]
                        - (fd[0] * y1[c] + fd[1] * y2[c] + fd[2] * y3[c] + fd[3] * y4[c]);
                    drow[x][c] += y0[c];
                }
                x4 = x3;
                x3 = x2;
                x2 = x1;
                x1 = srow[x];
                y4 = y3;
                y3 = y2;
                y2 = y1;
                y1 = y0;
            }
        });
    dst
}

/// Blur a `FloatImage` with constant `(rx, ry)` radius.
pub fn blur_image(
    src: &FloatImage,
    rx: f32,
    ry: f32,
    kind: BlurType,
    extend_bounds: bool,
    separable: bool,
) -> FloatImage {
    let rx = rx.max(0.0);
    let ry = ry.max(0.0);
    if src.is_empty() || (rx <= 0.0 && ry <= 0.0) {
        return src.clone();
    }
    if kind == BlurType::FastGauss {
        let sx = rx.max(1.0) / 3.0;
        let sy = ry.max(1.0) / 3.0;
        let tmp = if rx > 0.0 {
            if sx < 3.0 {
                blur_horizontal_separable(src, &symmetric_weights(BlurType::Gauss, rx), extend_bounds)
            } else {
                deriche_horizontal(src, sx, extend_bounds)
            }
        } else {
            src.clone()
        };
        if ry <= 0.0 {
            return tmp;
        }
        let tr = transpose(&tmp);
        let blurred = if sy < 3.0 {
            blur_horizontal_separable(&tr, &symmetric_weights(BlurType::Gauss, ry), extend_bounds)
        } else {
            deriche_horizontal(&tr, sy, extend_bounds)
        };
        return transpose(&blurred);
    }
    if separable {
        let tmp = if rx > 0.0 {
            blur_horizontal_separable(src, &symmetric_weights(kind, rx), extend_bounds)
        } else {
            src.clone()
        };
        if ry <= 0.0 {
            return tmp;
        }
        let tr = transpose(&tmp);
        let blurred = blur_horizontal_separable(&tr, &symmetric_weights(kind, ry), extend_bounds);
        return transpose(&blurred);
    }
    // Non-separable 2D symmetric blur (exact radial distance).
    let irx = rx.ceil() as isize;
    let iry = ry.ceil() as isize;
    let kw = (irx + 1) as usize;
    let kh = (iry + 1) as usize;
    let mut weights = vec![0.0f32; kw * kh];
    let sx = if rx > 0.0 { 1.0 / rx } else { 0.0 };
    let sy = if ry > 0.0 { 1.0 / ry } else { 0.0 };
    let mut sum = 0.0f32;
    for j in 0..kh {
        for i in 0..kw {
            let dx = i as f32 * sx;
            let dy = j as f32 * sy;
            let d = (dx * dx + dy * dy).sqrt();
            let v = filter_kernel_value(kind, d);
            weights[j * kw + i] = v;
            let mult = match (i == 0, j == 0) {
                (true, true) => 1.0,
                (true, false) | (false, true) => 2.0,
                (false, false) => 4.0,
            };
            sum += v * mult;
        }
    }
    if sum > 0.0 {
        for v in &mut weights {
            *v /= sum;
        }
    }
    let (w, h) = (src.width, src.height);
    let mut dst = FloatImage::new(w, h);
    dst.pixels
        .par_chunks_mut(w)
        .enumerate()
        .for_each(|(y, row)| {
            let yi = y as isize;
            for (x, d) in row.iter_mut().enumerate() {
                let xi = x as isize;
                let mut acc = [0.0f32; 4];
                for dy in -iry..=iry {
                    let ay = dy.unsigned_abs();
                    for dx in -irx..=irx {
                        let ax = dx.unsigned_abs();
                        let wt = weights[ay * kw + ax];
                        if wt == 0.0 {
                            continue;
                        }
                        let p = if extend_bounds {
                            src.load_zero(xi + dx, yi + dy)
                        } else {
                            src.load_extended(xi + dx, yi + dy)
                        };
                        acc[0] += p[0] * wt;
                        acc[1] += p[1] * wt;
                        acc[2] += p[2] * wt;
                        acc[3] += p[3] * wt;
                    }
                }
                *d = acc;
            }
        });
    dst
}

pub fn eval_blur(
    img: &CompValue,
    size: &CompValue,
    kind: BlurType,
    extend_bounds: bool,
    separable: bool,
) -> CompValue {
    let CompValue::Image(src) = img else {
        return img.clone();
    };
    if size.is_single() {
        let s = size.as_single();
        return CompValue::image(blur_image(src, s[0], s[1], kind, extend_bounds, separable));
    }
    // Variable-size separable blur.
    let (w, h) = (src.width, src.height);
    let mut tmp = FloatImage::new(w, h);
    tmp.pixels
        .par_chunks_mut(w.max(1))
        .enumerate()
        .for_each(|(y, row)| {
            let yi = y as isize;
            for (x, d) in row.iter_mut().enumerate() {
                let rx = size.at(x, y, w, h)[0].max(0.0);
                let ir = rx.ceil() as isize;
                if ir == 0 {
                    *d = src.get(x, y);
                    continue;
                }
                let inv = 1.0 / rx;
                let mut acc = [0.0f32; 4];
                let mut wsum = 0.0f32;
                let xi = x as isize;
                for dx in -ir..=ir {
                    let wt = filter_kernel_value(kind, dx.abs() as f32 * inv);
                    let p = if extend_bounds {
                        src.load_zero(xi + dx, yi)
                    } else {
                        src.load_extended(xi + dx, yi)
                    };
                    acc[0] += p[0] * wt;
                    acc[1] += p[1] * wt;
                    acc[2] += p[2] * wt;
                    acc[3] += p[3] * wt;
                    wsum += wt;
                }
                *d = if wsum > 0.0 {
                    acc.map(|v| v / wsum)
                } else {
                    src.get(x, y)
                };
            }
        });
    let mut out = FloatImage::new(w, h);
    out.pixels
        .par_chunks_mut(w.max(1))
        .enumerate()
        .for_each(|(y, row)| {
            let yi = y as isize;
            for (x, d) in row.iter_mut().enumerate() {
                let ry = size.at(x, y, w, h)[1].max(0.0);
                let ir = ry.ceil() as isize;
                if ir == 0 {
                    *d = tmp.get(x, y);
                    continue;
                }
                let inv = 1.0 / ry;
                let mut acc = [0.0f32; 4];
                let mut wsum = 0.0f32;
                let xi = x as isize;
                for dy in -ir..=ir {
                    let wt = filter_kernel_value(kind, dy.abs() as f32 * inv);
                    let p = if extend_bounds {
                        tmp.load_zero(xi, yi + dy)
                    } else {
                        tmp.load_extended(xi, yi + dy)
                    };
                    acc[0] += p[0] * wt;
                    acc[1] += p[1] * wt;
                    acc[2] += p[2] * wt;
                    acc[3] += p[3] * wt;
                    wsum += wt;
                }
                *d = if wsum > 0.0 {
                    acc.map(|v| v / wsum)
                } else {
                    tmp.get(x, y)
                };
            }
        });
    CompValue::image(out)
}

// ---------------------------------------------------------------------------
// Bokeh Image & Bokeh Blur
// ---------------------------------------------------------------------------

/// Generate a normalized circular or polygonal bokeh aperture kernel.
pub fn make_bokeh_kernel(
    size: usize,
    sides: i32,
    rotation: f32,
    roundness: f32,
    catadioptric: f32,
    color_shift: f32,
) -> FloatImage {
    let n = size.max(1);
    let mut img = FloatImage::new(n, n);
    let sides_f = sides.max(3) as f32;
    let sector = 2.0 * PI / sides_f;
    let half_sector = sector * 0.5;
    let round = roundness.clamp(0.0, 1.0);
    let cat = catadioptric.clamp(0.0, 1.0);
    let eval_shape = |nx: f32, ny: f32, scale: f32| -> f32 {
        let x = nx / scale.max(1e-4);
        let y = ny / scale.max(1e-4);
        let r = (x * x + y * y).sqrt();
        if r < cat {
            return 0.0;
        }
        let max_r = if round >= 0.9999 {
            1.0
        } else {
            let ang = y.atan2(x) - rotation;
            let local = (ang.rem_euclid(sector)) - half_sector;
            let poly_r = half_sector.cos() / local.cos().max(1e-5);
            lerp(poly_r, 1.0, round)
        };
        if r <= max_r { 1.0 } else { 0.0 }
    };
    let mut sum = [0.0f32; 4];
    let inv = 1.0 / n as f32;
    for y in 0..n {
        // Bottom-left Y convention for rotation parity.
        let by = (n - 1 - y) as f32;
        let ny = (by + 0.5) * inv * 2.0 - 1.0;
        for x in 0..n {
            let nx = (x as f32 + 0.5) * inv * 2.0 - 1.0;
            let r = eval_shape(nx, ny, 1.0 - color_shift * 0.1);
            let g = eval_shape(nx, ny, 1.0);
            let b = eval_shape(nx, ny, 1.0 + color_shift * 0.1);
            let a = (r + g + b) / 3.0;
            img.pixels[y * n + x] = [r, g, b, a];
            sum[0] += r;
            sum[1] += g;
            sum[2] += b;
            sum[3] += a;
        }
    }
    for p in &mut img.pixels {
        for c in 0..4 {
            if sum[c] > 0.0 {
                p[c] /= sum[c];
            }
        }
    }
    img
}

pub fn eval_bokeh_blur(
    img: &CompValue,
    bokeh: &CompValue,
    size: &CompValue,
    mask: &CompValue,
    extend_bounds: bool,
) -> CompValue {
    let CompValue::Image(src) = img else {
        return img.clone();
    };
    let (w, h) = (src.width, src.height);
    let default_kernel;
    let kernel: &FloatImage = match bokeh {
        CompValue::Image(k) if !k.is_empty() => k,
        _ => {
            let r = size.as_f32().max(1.0).ceil() as usize;
            default_kernel = make_bokeh_kernel(r * 2 + 1, 6, 0.0, 1.0, 0.0, 0.0);
            &default_kernel
        }
    };
    let mut out = FloatImage::new(w, h);
    out.pixels
        .par_chunks_mut(w.max(1))
        .enumerate()
        .for_each(|(y, row)| {
            let yi = y as isize;
            for (x, d) in row.iter_mut().enumerate() {
                let m = mask.at(x, y, w, h)[0];
                let rad = (size.at(x, y, w, h)[0] * m.clamp(0.0, 1.0)).max(0.0);
                if rad < 0.5 {
                    *d = src.get(x, y);
                    continue;
                }
                let ir = rad.ceil() as isize;
                let denom = rad * 2.0 + 1.0;
                let mut acc = [0.0f32; 4];
                let mut wsum = [0.0f32; 4];
                let xi = x as isize;
                for dy in -ir..=ir {
                    let v = 1.0 - (dy as f32 + rad + 0.5) / denom;
                    for dx in -ir..=ir {
                        let u = 1.0 - (dx as f32 + rad + 0.5) / denom;
                        let wt = kernel.sample_bilinear_extended(u, v);
                        let p = if extend_bounds {
                            src.load_zero(xi + dx, yi + dy)
                        } else {
                            src.load_extended(xi + dx, yi + dy)
                        };
                        for c in 0..4 {
                            acc[c] += p[c] * wt[c];
                            wsum[c] += wt[c];
                        }
                    }
                }
                *d = [
                    safe_div(acc[0], wsum[0]),
                    safe_div(acc[1], wsum[1]),
                    safe_div(acc[2], wsum[2]),
                    safe_div(acc[3], wsum[3]),
                ];
            }
        });
    CompValue::image(out)
}

// ---------------------------------------------------------------------------
// Glare (matches Blender 5.3 CompositorNodeGlare)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum GlareKind {
    SimpleStar = 0,
    FogGlow = 1,
    Streaks = 2,
    Ghosts = 3,
    #[default]
    Bloom = 4,
}

impl GlareKind {
    pub fn from_i32(v: i32) -> Self {
        match v {
            0 => Self::SimpleStar,
            1 => Self::FogGlow,
            2 => Self::Streaks,
            3 => Self::Ghosts,
            _ => Self::Bloom,
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct GlareParams {
    pub kind: GlareKind,
    /// 0 = High (1x), 1 = Medium (2x), 2 = Low (4x).
    pub quality: i32,
    pub threshold: f32,
    pub smoothness: f32,
    pub clamp_highlights: bool,
    pub max_highlights: f32,
    pub strength: f32,
    pub saturation: f32,
    pub tint: [f32; 3],
    /// Normalized [0, 1] size in Blender 5.3 (legacy 1..=9 converted in loader).
    pub size: f32,
    pub streaks: i32,
    pub streaks_angle: f32,
    pub iterations: i32,
    pub fade: f32,
    pub color_modulation: f32,
    pub diagonal: bool,
}

impl Default for GlareParams {
    fn default() -> Self {
        Self {
            kind: GlareKind::Bloom,
            quality: 1,
            threshold: 1.0,
            smoothness: 0.1,
            clamp_highlights: false,
            max_highlights: 10.0,
            strength: 1.0,
            saturation: 1.0,
            tint: [1.0, 1.0, 1.0],
            size: 0.5,
            streaks: 4,
            streaks_angle: 0.0,
            iterations: 3,
            fade: 0.9,
            color_modulation: 0.25,
            diagonal: false,
        }
    }
}

#[inline]
fn smooth_min(a: f32, b: f32, s: f32) -> f32 {
    if s == 0.0 {
        return a.min(b);
    }
    let h = (s - (a - b).abs()).max(0.0) / s;
    a.min(b) - h * h * s * 0.25
}

#[inline]
fn smooth_max(a: f32, b: f32, s: f32) -> f32 {
    -smooth_min(-a, -b, s)
}

#[inline]
fn adaptive_smooth_clamp(x: f32, min_v: f32, max_v: f32, smoothness: f32) -> f32 {
    let range = (max_v - min_v).abs();
    let min_s = smoothness.min(min_v.abs().min(range));
    let max_s = smoothness.min(max_v.abs().min(range));
    smooth_min(max_v, smooth_max(min_v, x, min_s), max_s)
}

fn compute_glare_highlights(src: &FloatImage, p: &GlareParams) -> FloatImage {
    let div = match p.quality {
        1 => 2,
        2 => 4,
        _ => 1,
    };
    let gw = (src.width / div).max(1);
    let gh = (src.height / div).max(1);
    let threshold = p.threshold.max(0.0);
    let max_b = if p.clamp_highlights {
        p.max_highlights.max(threshold)
    } else {
        f32::MAX * 0.25
    };
    let smoothness = p.smoothness.max(0.0);
    let inv_w = 1.0 / src.width as f32;
    let inv_h = 1.0 / src.height as f32;
    let mut out = FloatImage::new(gw, gh);
    out.pixels
        .par_chunks_mut(gw)
        .enumerate()
        .for_each(|(y, row)| {
            for (x, d) in row.iter_mut().enumerate() {
                let c = match div {
                    1 => src.get(x, y),
                    2 => src.sample_bilinear_extended(
                        (x as f32 * 2.0 + 1.0) * inv_w,
                        (y as f32 * 2.0 + 1.0) * inv_h,
                    ),
                    _ => {
                        let bx = x as f32 * 4.0;
                        let by = y as f32 * 4.0;
                        let c0 = src.sample_bilinear_extended((bx + 1.0) * inv_w, (by + 1.0) * inv_h);
                        let c1 = src.sample_bilinear_extended((bx + 3.0) * inv_w, (by + 1.0) * inv_h);
                        let c2 = src.sample_bilinear_extended((bx + 1.0) * inv_w, (by + 3.0) * inv_h);
                        let c3 = src.sample_bilinear_extended((bx + 3.0) * inv_w, (by + 3.0) * inv_h);
                        [
                            (c0[0] + c1[0] + c2[0] + c3[0]) * 0.25,
                            (c0[1] + c1[1] + c2[1] + c3[1]) * 0.25,
                            (c0[2] + c1[2] + c2[2] + c3[2]) * 0.25,
                            (c0[3] + c1[3] + c2[3] + c3[3]) * 0.25,
                        ]
                    }
                };
                let mut hsv = rgb_to_hsv(c[0].max(0.0), c[1].max(0.0), c[2].max(0.0));
                let clamped = adaptive_smooth_clamp(hsv[2], threshold, max_b, smoothness);
                hsv[2] = (clamped - threshold).max(0.0);
                let rgb = hsv_to_rgb(hsv[0], hsv[1], hsv[2]);
                *d = [rgb[0], rgb[1], rgb[2], 1.0];
            }
        });
    out
}

#[inline]
fn karis_sum(c0: [f32; 4], c1: [f32; 4], c2: [f32; 4], c3: [f32; 4]) -> [f32; 4] {
    let w = |c: [f32; 4]| 1.0 / (c[0].max(c[1]).max(c[2]).max(c[3]).max(0.0) + 1.0);
    let (w0, w1, w2, w3) = (w(c0), w(c1), w(c2), w(c3));
    let inv = 1.0 / (w0 + w1 + w2 + w3).max(1e-12);
    [
        (c0[0] * w0 + c1[0] * w1 + c2[0] * w2 + c3[0] * w3) * inv,
        (c0[1] * w0 + c1[1] * w1 + c2[1] * w2 + c3[1] * w3) * inv,
        (c0[2] * w0 + c1[2] * w1 + c2[2] * w2 + c3[2] * w3) * inv,
        1.0,
    ]
}

fn bloom_downsample(src: &FloatImage, karis: bool) -> FloatImage {
    let dw = (src.width / 2).max(1);
    let dh = (src.height / 2).max(1);
    let px = 1.0 / src.width as f32;
    let py = 1.0 / src.height as f32;
    let inv_dw = 1.0 / dw as f32;
    let inv_dh = 1.0 / dh as f32;
    let mut dst = FloatImage::new(dw, dh);
    dst.pixels
        .par_chunks_mut(dw)
        .enumerate()
        .for_each(|(y, row)| {
            let v = (y as f32 + 0.5) * inv_dh;
            for (x, d) in row.iter_mut().enumerate() {
                let u = (x as f32 + 0.5) * inv_dw;
                let center = src.sample_bilinear_extended(u, v);
                let uln = src.sample_bilinear_extended(u - px, v - py);
                let urn = src.sample_bilinear_extended(u + px, v - py);
                let lln = src.sample_bilinear_extended(u - px, v + py);
                let lrn = src.sample_bilinear_extended(u + px, v + py);
                let lf = src.sample_bilinear_extended(u - 2.0 * px, v);
                let rf = src.sample_bilinear_extended(u + 2.0 * px, v);
                let uf = src.sample_bilinear_extended(u, v - 2.0 * py);
                let df = src.sample_bilinear_extended(u, v + 2.0 * py);
                let ulf = src.sample_bilinear_extended(u - 2.0 * px, v - 2.0 * py);
                let urf = src.sample_bilinear_extended(u + 2.0 * px, v - 2.0 * py);
                let llf = src.sample_bilinear_extended(u - 2.0 * px, v + 2.0 * py);
                let lrf = src.sample_bilinear_extended(u + 2.0 * px, v + 2.0 * py);
                if karis {
                    let cs = karis_sum(uln, urn, lrn, lln);
                    let uls = karis_sum(ulf, uf, center, lf);
                    let urs = karis_sum(uf, urf, rf, center);
                    let lrs = karis_sum(center, rf, lrf, df);
                    let lls = karis_sum(lf, center, df, llf);
                    *d = [
                        0.5 * cs[0] + 0.125 * (uls[0] + urs[0] + lrs[0] + lls[0]),
                        0.5 * cs[1] + 0.125 * (uls[1] + urs[1] + lrs[1] + lls[1]),
                        0.5 * cs[2] + 0.125 * (uls[2] + urs[2] + lrs[2] + lls[2]),
                        1.0,
                    ];
                } else {
                    let mut out = [0.0f32; 4];
                    for c in 0..3 {
                        out[c] = (4.0 / 32.0) * center[c]
                            + (4.0 / 32.0) * (uln[c] + urn[c] + lln[c] + lrn[c])
                            + (2.0 / 32.0) * (lf[c] + rf[c] + uf[c] + df[c])
                            + (1.0 / 32.0) * (ulf[c] + urf[c] + llf[c] + lrf[c]);
                    }
                    out[3] = 1.0;
                    *d = out;
                }
            }
        });
    dst
}

fn bloom_upsample_add(src: &FloatImage, dst: &mut FloatImage) {
    let (dw, dh) = (dst.width, dst.height);
    let px = 1.0 / dw as f32;
    let py = 1.0 / dh as f32;
    dst.pixels
        .par_chunks_mut(dw)
        .enumerate()
        .for_each(|(y, row)| {
            let v = (y as f32 + 0.5) * py;
            for (x, d) in row.iter_mut().enumerate() {
                let u = (x as f32 + 0.5) * px;
                let s0 = src.sample_bilinear_extended(u, v);
                let sl = src.sample_bilinear_extended(u - px, v);
                let sr = src.sample_bilinear_extended(u + px, v);
                let su = src.sample_bilinear_extended(u, v - py);
                let sd = src.sample_bilinear_extended(u, v + py);
                let sul = src.sample_bilinear_extended(u - px, v - py);
                let sur = src.sample_bilinear_extended(u + px, v - py);
                let sdl = src.sample_bilinear_extended(u - px, v + py);
                let sdr = src.sample_bilinear_extended(u + px, v + py);
                for c in 0..3 {
                    let up = (4.0 * s0[c]
                        + 2.0 * (sl[c] + sr[c] + su[c] + sd[c])
                        + (sul[c] + sur[c] + sdl[c] + sdr[c]))
                        * (1.0 / 16.0);
                    d[c] += up;
                }
                d[3] = 1.0;
            }
        });
}

fn glare_bloom(highlights: &FloatImage, size: f32) -> (FloatImage, f32) {
    let smaller = highlights.width.min(highlights.height) as f32;
    let scaled = smaller * size.clamp(0.0, 1.0);
    let chain_len = scaled.max(1.0).log2() as usize;
    if chain_len < 2 {
        return (highlights.clone(), 1.0);
    }
    let mut chain = Vec::with_capacity(chain_len);
    chain.push(highlights.clone());
    for i in 0..(chain_len - 1) {
        let next = bloom_downsample(&chain[i], i == 0);
        chain.push(next);
    }
    for i in (1..chain_len).rev() {
        let (head, tail) = chain.split_at_mut(i);
        bloom_upsample_add(&tail[0], &mut head[i - 1]);
    }
    (chain.swap_remove(0), chain_len.max(1) as f32)
}

fn glare_fog_glow(highlights: &FloatImage, size: f32) -> FloatImage {
    // Wide multi-scale optical fog glow approximating Blender's fog glow PSF.
    let max_dim = highlights.width.max(highlights.height) as f32;
    let base_r = (max_dim * size.clamp(0.01, 1.0) * 0.25).max(1.0);
    let b1 = blur_image(highlights, base_r * 0.125, base_r * 0.125, BlurType::FastGauss, true, true);
    let b2 = blur_image(highlights, base_r * 0.35, base_r * 0.35, BlurType::FastGauss, true, true);
    let b3 = blur_image(highlights, base_r, base_r, BlurType::FastGauss, true, true);
    let mut out = FloatImage::new(highlights.width, highlights.height);
    out.pixels
        .par_iter_mut()
        .enumerate()
        .for_each(|(i, d)| {
            *d = [
                b1.pixels[i][0] * 0.25 + b2.pixels[i][0] * 0.35 + b3.pixels[i][0] * 0.40,
                b1.pixels[i][1] * 0.25 + b2.pixels[i][1] * 0.35 + b3.pixels[i][1] * 0.40,
                b1.pixels[i][2] * 0.25 + b2.pixels[i][2] * 0.35 + b3.pixels[i][2] * 0.40,
                1.0,
            ];
        });
    out
}

fn glare_streaks(highlights: &FloatImage, p: &GlareParams) -> FloatImage {
    let (w, h) = (highlights.width, highlights.height);
    let count = p.streaks.max(1) as usize;
    let iters = p.iterations.max(1) as usize;
    let fade = p.fade.clamp(0.0, 1.0);
    let cmod = p.color_modulation.clamp(0.0, 1.0);
    let mut accum = FloatImage::new(w, h);
    let inv_w = 1.0 / w as f32;
    let inv_h = 1.0 / h as f32;
    let atten_inv = 1.0 / count as f32;
    for s in 0..count {
        let angle = p.streaks_angle + (s as f32) * (2.0 * PI / count as f32);
        // Negate sin for top-left-first Y.
        let dir_x = angle.cos();
        let dir_y = -angle.sin();
        let mut cur = highlights.clone();
        let mut next = FloatImage::new(w, h);
        for it in 0..iters {
            let step = (4.0f32).powi(it as i32);
            let f_pow = fade.powf(step);
            let w0 = 1.0;
            let w1 = f_pow;
            let w2 = f_pow * f_pow;
            let w3 = w2 * f_pow;
            let ws = [w0, w1, w2, w3];
            let norm = 1.0 / (w0 + w1 + w2 + w3).max(1e-6);
            let cm = [
                1.0 - cmod * (1.0 - (s % 3 == 0) as i32 as f32) * 0.5,
                1.0 - cmod * (1.0 - (s % 3 == 1) as i32 as f32) * 0.5,
                1.0 - cmod * (1.0 - (s % 3 == 2) as i32 as f32) * 0.5,
            ];
            next.pixels
                .par_chunks_mut(w)
                .enumerate()
                .for_each(|(y, row)| {
                    let v0 = (y as f32 + 0.5) * inv_h;
                    for (x, d) in row.iter_mut().enumerate() {
                        let u0 = (x as f32 + 0.5) * inv_w;
                        let mut acc = [0.0f32; 3];
                        for (k, &wk) in ws.iter().enumerate() {
                            let dist = k as f32 * step;
                            let sp = cur.sample_bilinear_zero(
                                u0 + dir_x * dist * inv_w,
                                v0 + dir_y * dist * inv_h,
                            );
                            acc[0] += sp[0] * wk * cm[0];
                            acc[1] += sp[1] * wk * cm[1];
                            acc[2] += sp[2] * wk * cm[2];
                        }
                        *d = [acc[0] * norm, acc[1] * norm, acc[2] * norm, 1.0];
                    }
                });
            std::mem::swap(&mut cur, &mut next);
        }
        accum
            .pixels
            .par_iter_mut()
            .zip(cur.pixels.par_iter())
            .for_each(|(a, c)| {
                a[0] += c[0] * atten_inv;
                a[1] += c[1] * atten_inv;
                a[2] += c[2] * atten_inv;
                a[3] = 1.0;
            });
    }
    accum
}

fn glare_simple_star(highlights: &FloatImage, p: &GlareParams) -> FloatImage {
    let (w, h) = (highlights.width, highlights.height);
    let fade = p.fade.clamp(0.0, 0.999);
    let iters = p.iterations.max(1) as usize;
    let pass_h = |src: &FloatImage| -> FloatImage {
        let rw = src.width;
        let mut out = src.clone();
        out.pixels.par_chunks_mut(rw).for_each(|row| {
            for _ in 0..iters {
                for x in 1..rw {
                    for c in 0..3 {
                        row[x][c] = lerp(row[x][c], row[x - 1][c], fade);
                    }
                }
                for x in (0..rw.saturating_sub(1)).rev() {
                    for c in 0..3 {
                        row[x][c] = lerp(row[x][c], row[x + 1][c], fade);
                    }
                }
            }
        });
        out
    };
    if !p.diagonal {
        let hp = pass_h(highlights);
        let vp = transpose(&pass_h(&transpose(highlights)));
        let mut out = FloatImage::new(w, h);
        out.pixels.par_iter_mut().enumerate().for_each(|(i, d)| {
            *d = [
                (hp.pixels[i][0] + vp.pixels[i][0]) * 0.5,
                (hp.pixels[i][1] + vp.pixels[i][1]) * 0.5,
                (hp.pixels[i][2] + vp.pixels[i][2]) * 0.5,
                1.0,
            ];
        });
        out
    } else {
        let mut dp = *p;
        dp.streaks = 4;
        dp.streaks_angle = PI * 0.25;
        dp.color_modulation = 0.0;
        glare_streaks(highlights, &dp)
    }
}

fn glare_ghosts(highlights: &FloatImage, p: &GlareParams) -> FloatImage {
    let (w, h) = (highlights.width, highlights.height);
    let small = blur_image(highlights, 4.0, 4.0, BlurType::FastGauss, true, true);
    let big = blur_image(highlights, 16.0, 16.0, BlurType::FastGauss, true, true);
    let mut base = FloatImage::new(w, h);
    let inv_w = 1.0 / w as f32;
    let inv_h = 1.0 / h as f32;
    base.pixels
        .par_chunks_mut(w)
        .enumerate()
        .for_each(|(y, row)| {
            let v = (y as f32 + 0.5) * inv_h;
            for (x, d) in row.iter_mut().enumerate() {
                let u = (x as f32 + 0.5) * inv_w;
                let s = small.sample_bilinear_zero(1.0 - u, 1.0 - v);
                let b = big.get(x, y);
                *d = [
                    (s[0] + b[0]) * 0.5,
                    (s[1] + b[1]) * 0.5,
                    (s[2] + b[2]) * 0.5,
                    1.0,
                ];
            }
        });
    let cmod = p.color_modulation.clamp(0.0, 1.0);
    let mods = [
        [1.0, 1.0 - cmod, 1.0 - cmod],
        [1.0 - cmod, 1.0, 1.0 - cmod],
        [1.0 - cmod, 1.0 - cmod, 1.0],
        [1.0, 1.0, 1.0],
    ];
    let scales = [-0.5f32, 0.25, -0.125, 0.75];
    let mut out = FloatImage::new(w, h);
    let iters = p.iterations.max(1) as usize;
    let mut cur = base;
    for _ in 0..iters {
        let mut next = FloatImage::new(w, h);
        next.pixels
            .par_chunks_mut(w)
            .enumerate()
            .for_each(|(y, row)| {
                let v = (y as f32 + 0.5) * inv_h - 0.5;
                for (x, d) in row.iter_mut().enumerate() {
                    let u = (x as f32 + 0.5) * inv_w - 0.5;
                    let mut acc = [0.0f32; 3];
                    for k in 0..4 {
                        let sp = cur.sample_bilinear_zero(u * scales[k] + 0.5, v * scales[k] + 0.5);
                        acc[0] += sp[0] * mods[k][0] * 0.25;
                        acc[1] += sp[1] * mods[k][1] * 0.25;
                        acc[2] += sp[2] * mods[k][2] * 0.25;
                    }
                    *d = [acc[0], acc[1], acc[2], 1.0];
                }
            });
        out.pixels
            .par_iter_mut()
            .zip(next.pixels.par_iter())
            .for_each(|(o, n)| {
                o[0] += n[0] / iters as f32;
                o[1] += n[1] / iters as f32;
                o[2] += n[2] / iters as f32;
                o[3] = 1.0;
            });
        cur = next;
    }
    out
}

/// Returns `(Image, Glare, Highlights)`.
pub fn eval_glare(img: &CompValue, p: &GlareParams) -> (CompValue, CompValue, CompValue) {
    let CompValue::Image(src) = img else {
        return (img.clone(), CompValue::color([0.0, 0.0, 0.0, 1.0]), CompValue::color([0.0, 0.0, 0.0, 1.0]));
    };
    if src.is_empty() {
        return (img.clone(), img.clone(), img.clone());
    }
    let highlights = compute_glare_highlights(src, p);
    let (glare_raw, norm) = match p.kind {
        GlareKind::Bloom => glare_bloom(&highlights, p.size),
        GlareKind::FogGlow => (glare_fog_glow(&highlights, p.size), 1.0),
        GlareKind::Streaks => (glare_streaks(&highlights, p), 1.0),
        GlareKind::Ghosts => (glare_ghosts(&highlights, p), 1.0),
        GlareKind::SimpleStar => (glare_simple_star(&highlights, p), 1.0),
    };
    let (w, h) = (src.width, src.height);
    let scale = p.strength.max(0.0) / norm.max(1.0);
    let tint = [p.tint[0] * scale, p.tint[1] * scale, p.tint[2] * scale];
    let sat = p.saturation.max(0.0);
    let inv_w = 1.0 / w as f32;
    let inv_h = 1.0 / h as f32;
    let mut combined = FloatImage::new(w, h);
    let mut glare_out = FloatImage::new(w, h);
    combined
        .pixels
        .par_chunks_mut(w)
        .zip(glare_out.pixels.par_chunks_mut(w))
        .enumerate()
        .for_each(|(y, (crow, grow))| {
            let v = (y as f32 + 0.5) * inv_h;
            for x in 0..w {
                let u = (x as f32 + 0.5) * inv_w;
                let inp = src.get(x, y);
                let g = glare_raw.sample_bilinear_extended(u, v);
                let grgb = if (sat - 1.0).abs() > 1e-6 {
                    let mut hsv = rgb_to_hsv(g[0], g[1], g[2]);
                    hsv[1] = (hsv[1] * sat).clamp(0.0, 1.0);
                    hsv_to_rgb(hsv[0], hsv[1], hsv[2])
                } else {
                    [g[0], g[1], g[2]]
                };
                let gt = [grgb[0] * tint[0], grgb[1] * tint[1], grgb[2] * tint[2]];
                grow[x] = [gt[0], gt[1], gt[2], 1.0];
                crow[x] = [
                    inp[0].max(0.0) + gt[0],
                    inp[1].max(0.0) + gt[1],
                    inp[2].max(0.0) + gt[2],
                    inp[3].max(0.0),
                ];
            }
        });
    let hl_out = if highlights.width == w && highlights.height == h {
        highlights
    } else {
        highlights.resize_bilinear(w, h)
    };
    (
        CompValue::image(combined),
        CompValue::image(glare_out),
        CompValue::image(hl_out),
    )
}

// ---------------------------------------------------------------------------
// Defocus (matches Blender 5.3 CompositorNodeDefocus)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy)]
pub struct CameraParams {
    pub focal_length_m: f32,
    pub sensor_width_m: f32,
    pub sensor_height_m: f32,
    /// 0 = AUTO, 1 = HORIZONTAL, 2 = VERTICAL.
    pub sensor_fit: i32,
    pub focus_distance_m: f32,
}

impl Default for CameraParams {
    fn default() -> Self {
        Self {
            focal_length_m: 0.05,
            sensor_width_m: 0.036,
            sensor_height_m: 0.024,
            sensor_fit: 0,
            focus_distance_m: 10.0,
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct DefocusParams {
    /// 0 = circle, >= 3 = polygon sides.
    pub bokeh_type: i32,
    pub rotation: f32,
    pub f_stop: f32,
    pub max_blur: f32,
    pub use_zbuffer: bool,
    pub z_scale: f32,
}

pub fn eval_defocus(
    img: &CompValue,
    z: &CompValue,
    p: &DefocusParams,
    cam: &CameraParams,
) -> CompValue {
    let CompValue::Image(src) = img else {
        return img.clone();
    };
    if src.is_empty() || p.max_blur < 1.0 {
        return img.clone();
    }
    let (w, h) = (src.width, src.height);
    let max_r = p.max_blur.max(0.0);
    let (radii, max_defocus_r): (Vec<f32>, f32) = if !p.use_zbuffer {
        let mut r = vec![0.0f32; w * h];
        r.par_chunks_mut(w).enumerate().for_each(|(y, row)| {
            for (x, d) in row.iter_mut().enumerate() {
                *d = (z.at(x, y, w, h)[0] * p.z_scale).clamp(0.0, max_r);
            }
        });
        (r, max_r)
    } else {
        let f = cam.focal_length_m.max(1e-6);
        let f_stop = p.f_stop.max(1e-3);
        let focus = cam.focus_distance_m.max(f + 1e-6);
        let vp = (f * focus) / (focus - f);
        let ppm = match cam.sensor_fit {
            2 => h as f32 / cam.sensor_height_m.max(1e-6),
            1 => w as f32 / cam.sensor_width_m.max(1e-6),
            _ => {
                if w >= h {
                    w as f32 / cam.sensor_width_m.max(1e-6)
                } else {
                    h as f32 / cam.sensor_width_m.max(1e-6)
                }
            }
        };
        let max_diam = ((vp / (f_stop * f)) - (f / f_stop)).abs();
        let max_dr = ((max_diam * 0.5) * ppm).min(max_r);
        let mut r = vec![0.0f32; w * h];
        r.par_chunks_mut(w).enumerate().for_each(|(y, row)| {
            for (x, d) in row.iter_mut().enumerate() {
                let depth = z.at(x, y, w, h)[0];
                let denom = depth - f;
                let vu = if denom.abs() > 1e-6 {
                    (f * depth) / denom
                } else {
                    1e6
                };
                let diam = if vu.abs() > 1e-6 {
                    ((vu - vp) * (f / (f_stop * vu))).abs()
                } else {
                    0.0
                };
                let rad = (diam * 0.5) * ppm;
                *d = if rad.is_finite() {
                    rad.min(max_r).max(0.0)
                } else {
                    max_r
                };
            }
        });
        // Separable morphological min (erosion) over max_dr when Z is non-constant,
        // matching Blender's `morphological_blur` in `node_composite_defocus.cc`.
        let r = if !z.is_single() && max_dr >= 1.0 {
            morph_min_2d(&r, w, h, max_dr.ceil() as usize)
        } else {
            r
        };
        (r, max_dr)
    };
    let search_r = max_defocus_r.ceil() as usize;
    if search_r == 0 {
        return img.clone();
    }
    let is_circle = p.bokeh_type == 0;
    let sides = if is_circle { 3 } else { p.bokeh_type };
    let roundness = if is_circle { 1.0 } else { 0.0 };
    let kernel = make_bokeh_kernel(search_r * 2 + 1, sides, p.rotation, roundness, 0.0, 0.0);

    let mut out = FloatImage::new(w, h);
    let wi = w as isize;
    let hi = h as isize;
    out.pixels
        .par_chunks_mut(w)
        .enumerate()
        .for_each(|(y, row)| {
            let yi = y as isize;
            for (x, d) in row.iter_mut().enumerate() {
                let cr = radii[y * w + x].max(0.0);
                // Since min(cr, cand_r) <= cr, bounding to floor(cr) is mathematically exact.
                let lr = (cr.floor() as isize).min(search_r as isize);
                if lr <= 0 {
                    *d = src.get(x, y);
                    continue;
                }
                let xi = x as isize;
                let mut acc = [0.0f32; 4];
                let mut wsum = [0.0f32; 4];
                for dy in -lr..=lr {
                    let sy = (yi + dy).clamp(0, hi - 1) as usize;
                    let ady = dy.abs() as f32;
                    for dx in -lr..=lr {
                        let sx = (xi + dx).clamp(0, wi - 1) as usize;
                        let cand_r = radii[sy * w + sx].max(0.0);
                        let rad = cr.min(cand_r);
                        if (dx.abs() as f32).max(ady) > rad {
                            continue;
                        }
                        let denom = rad * 2.0 + 1.0;
                        let u = 1.0 - (dx as f32 + rad + 0.5) / denom;
                        let v = 1.0 - (dy as f32 + rad + 0.5) / denom;
                        let wt = kernel.sample_bilinear_extended(u, v);
                        let col = src.pixels[sy * w + sx];
                        for c in 0..4 {
                            acc[c] += col[c] * wt[c];
                            wsum[c] += wt[c];
                        }
                    }
                }
                *d = [
                    safe_div(acc[0], wsum[0]),
                    safe_div(acc[1], wsum[1]),
                    safe_div(acc[2], wsum[2]),
                    safe_div(acc[3], wsum[3]),
                ];
            }
        });
    CompValue::image(out)
}

fn morph_min_2d(src: &[f32], w: usize, h: usize, r: usize) -> Vec<f32> {
    let mut tmp = vec![0.0f32; w * h];
    tmp.par_chunks_mut(w)
        .zip(src.par_chunks(w))
        .for_each(|(dst, row)| {
            for (x, d) in dst.iter_mut().enumerate() {
                let lo = x.saturating_sub(r);
                let hi = (x + r + 1).min(w);
                let mut m = f32::INFINITY;
                for &v in &row[lo..hi] {
                    if v < m {
                        m = v;
                    }
                }
                *d = m;
            }
        });
    let mut out = vec![0.0f32; w * h];
    out.par_chunks_mut(w).enumerate().for_each(|(y, dst)| {
        let lo = y.saturating_sub(r);
        let hi = (y + r + 1).min(h);
        for (x, d) in dst.iter_mut().enumerate() {
            let mut m = f32::INFINITY;
            for yy in lo..hi {
                let v = tmp[yy * w + x];
                if v < m {
                    m = v;
                }
            }
            *d = m;
        }
    });
    out
}

// ---------------------------------------------------------------------------
// Lens Distortion
// ---------------------------------------------------------------------------

pub fn eval_lens_distortion(
    img: &CompValue,
    projector: bool,
    distortion: f32,
    dispersion: f32,
    fit: bool,
) -> CompValue {
    let CompValue::Image(src) = img else {
        return img.clone();
    };
    if src.is_empty() || (distortion == 0.0 && dispersion == 0.0) {
        return img.clone();
    }
    let (w, h) = (src.width, src.height);
    let inv_w = 1.0 / w as f32;
    let inv_h = 1.0 / h as f32;
    let mut out = FloatImage::new(w, h);
    if projector {
        // Horizontal chromatic dispersion (projector mode).
        let disp = dispersion * 0.5;
        let steps = ((disp.abs() * w as f32).ceil() as usize).max(3);
        out.pixels
            .par_chunks_mut(w)
            .enumerate()
            .for_each(|(y, row)| {
                let v = (y as f32 + 0.5) * inv_h;
                for (x, d) in row.iter_mut().enumerate() {
                    let u = (x as f32 + 0.5) * inv_w;
                    let mut r_acc = 0.0f32;
                    let mut b_acc = 0.0f32;
                    for s in 0..steps {
                        let t = (s as f32 + 0.5) / steps as f32;
                        r_acc += src.sample_bilinear_extended(u + t * disp * 0.05, v)[0];
                        b_acc += src.sample_bilinear_extended(u - t * disp * 0.05, v)[2];
                    }
                    let c = src.get(x, y);
                    *d = [r_acc / steps as f32, c[1], b_acc / steps as f32, c[3]];
                }
            });
        return CompValue::image(out);
    }
    // Radial distortion + chromatic dispersion (Blender's lensdist model).
    let k = distortion.clamp(-0.999, 1.0);
    let disp = dispersion.clamp(0.0, 1.0) * 0.25;
    let scale = if fit && k > 0.0 {
        1.0 / (1.0 + k * 0.5)
    } else {
        1.0
    };
    let distort_uv = |nx: f32, ny: f32, kk: f32| -> (f32, f32) {
        let r2 = nx * nx + ny * ny;
        let f = (1.0 - kk * r2 * 0.5).max(1e-4);
        let s = scale / f;
        (nx * s * 0.5 + 0.5, ny * s * 0.5 + 0.5)
    };
    out.pixels
        .par_chunks_mut(w)
        .enumerate()
        .for_each(|(y, row)| {
            let ny = (y as f32 + 0.5) * inv_h * 2.0 - 1.0;
            for (x, d) in row.iter_mut().enumerate() {
                let nx = (x as f32 + 0.5) * inv_w * 2.0 - 1.0;
                if disp <= 1e-6 {
                    let (u, v) = distort_uv(nx, ny, k);
                    *d = src.sample_bilinear_zero(u, v);
                } else {
                    let (ur, vr) = distort_uv(nx, ny, k + disp);
                    let (ug, vg) = distort_uv(nx, ny, k);
                    let (ub, vb) = distort_uv(nx, ny, k - disp);
                    let pr = src.sample_bilinear_zero(ur, vr);
                    let pg = src.sample_bilinear_zero(ug, vg);
                    let pb = src.sample_bilinear_zero(ub, vb);
                    *d = [pr[0], pg[1], pb[2], (pr[3] + pg[3] + pb[3]) / 3.0];
                }
            }
        });
    CompValue::image(out)
}

// ---------------------------------------------------------------------------
// Denoise (pass-through when already OIDN-denoised; else joint bilateral)
// ---------------------------------------------------------------------------

pub fn eval_denoise(
    img: &CompValue,
    albedo: &CompValue,
    normal: &CompValue,
    already_denoised: bool,
) -> CompValue {
    if already_denoised {
        return img.clone();
    }
    let CompValue::Image(src) = img else {
        return img.clone();
    };
    if src.is_empty() {
        return img.clone();
    }
    let (w, h) = (src.width, src.height);
    let has_albedo = !albedo.is_single();
    let has_normal = !normal.is_single();
    let radius = 2isize;
    let inv_2s_space = -1.0 / (2.0 * 1.5 * 1.5);
    let mut out = FloatImage::new(w, h);
    out.pixels
        .par_chunks_mut(w)
        .enumerate()
        .for_each(|(y, row)| {
            let yi = y as isize;
            for (x, d) in row.iter_mut().enumerate() {
                let xi = x as isize;
                let c0 = src.get(x, y);
                let l0 = luminance(c0).max(0.0);
                let sigma_c = (0.08 + 0.15 * l0).max(0.02);
                let inv_2s_c = -1.0 / (2.0 * sigma_c * sigma_c);
                let a0 = if has_albedo { albedo.at(x, y, w, h) } else { [0.0; 4] };
                let n0 = if has_normal { normal.at(x, y, w, h) } else { [0.0; 4] };
                let mut acc = [0.0f32; 4];
                let mut wsum = 0.0f32;
                for dy in -radius..=radius {
                    let sy = (yi + dy).clamp(0, h as isize - 1) as usize;
                    for dx in -radius..=radius {
                        let sx = (xi + dx).clamp(0, w as isize - 1) as usize;
                        let cp = src.get(sx, sy);
                        let ds2 = (dx * dx + dy * dy) as f32;
                        let dc2 = (cp[0] - c0[0]).powi(2)
                            + (cp[1] - c0[1]).powi(2)
                            + (cp[2] - c0[2]).powi(2);
                        let mut exp_arg = ds2 * inv_2s_space + dc2 * inv_2s_c;
                        if has_albedo {
                            let ap = albedo.at(sx, sy, w, h);
                            let da2 = (ap[0] - a0[0]).powi(2)
                                + (ap[1] - a0[1]).powi(2)
                                + (ap[2] - a0[2]).powi(2);
                            exp_arg -= da2 * 50.0;
                        }
                        if has_normal {
                            let np = normal.at(sx, sy, w, h);
                            let dn2 = (np[0] - n0[0]).powi(2)
                                + (np[1] - n0[1]).powi(2)
                                + (np[2] - n0[2]).powi(2);
                            exp_arg -= dn2 * 25.0;
                        }
                        let wt = exp_arg.exp();
                        acc[0] += cp[0] * wt;
                        acc[1] += cp[1] * wt;
                        acc[2] += cp[2] * wt;
                        acc[3] += cp[3] * wt;
                        wsum += wt;
                    }
                }
                *d = if wsum > 0.0 {
                    [acc[0] / wsum, acc[1] / wsum, acc[2] / wsum, c0[3]]
                } else {
                    c0
                };
            }
        });
    CompValue::image(out)
}

// ---------------------------------------------------------------------------
// 3x3 Filter (matches Blender 5.3 CompositorNodeFilter)
// ---------------------------------------------------------------------------

pub fn eval_filter(img: &CompValue, fac: &CompValue, filter_type: i32) -> CompValue {
    let CompValue::Image(src) = img else {
        return img.clone();
    };
    if src.is_empty() {
        return img.clone();
    }
    let (kernel, is_edge): ([[f32; 3]; 3], bool) = match filter_type {
        0 => (
            [
                [1.0 / 16.0, 2.0 / 16.0, 1.0 / 16.0],
                [2.0 / 16.0, 4.0 / 16.0, 2.0 / 16.0],
                [1.0 / 16.0, 2.0 / 16.0, 1.0 / 16.0],
            ],
            false,
        ),
        1 => ([[-1.0, -1.0, -1.0], [-1.0, 9.0, -1.0], [-1.0, -1.0, -1.0]], false),
        2 => (
            [
                [-1.0 / 8.0, -1.0 / 8.0, -1.0 / 8.0],
                [-1.0 / 8.0, 1.0, -1.0 / 8.0],
                [-1.0 / 8.0, -1.0 / 8.0, -1.0 / 8.0],
            ],
            true,
        ),
        3 => ([[1.0, 0.0, -1.0], [2.0, 0.0, -2.0], [1.0, 0.0, -1.0]], true),
        4 => ([[1.0, 0.0, -1.0], [1.0, 0.0, -1.0], [1.0, 0.0, -1.0]], true),
        5 => ([[5.0, -3.0, -2.0], [5.0, -3.0, -2.0], [5.0, -3.0, -2.0]], true),
        6 => ([[1.0, 2.0, 1.0], [0.0, 1.0, 0.0], [-1.0, -2.0, -1.0]], false),
        7 => ([[0.0, -1.0, 0.0], [-1.0, 5.0, -1.0], [0.0, -1.0, 0.0]], false),
        _ => ([[0.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 0.0]], false),
    };
    let (w, h) = (src.width, src.height);
    let mut out = FloatImage::new(w, h);
    out.pixels
        .par_chunks_mut(w)
        .enumerate()
        .for_each(|(y, row)| {
            let yi = y as isize;
            for (x, d) in row.iter_mut().enumerate() {
                let xi = x as isize;
                let f = fac.at(x, y, w, h)[0];
                let orig = src.get(x, y);
                if is_edge {
                    let mut cx = [0.0f32; 3];
                    let mut cy = [0.0f32; 3];
                    for (j, krow) in kernel.iter().enumerate() {
                        // Blender's j=0 is bottom (by-1), which is yi+1 in top-left coords.
                        let dy = 1 - j as isize;
                        for (i, &kji) in krow.iter().enumerate() {
                            let dx = i as isize - 1;
                            let p = src.load_extended(xi + dx, yi + dy);
                            let kij = kernel[i][j];
                            for c in 0..3 {
                                cx[c] += p[c] * kji;
                                cy[c] += p[c] * kij;
                            }
                        }
                    }
                    *d = [
                        lerp(orig[0], (cx[0] * cx[0] + cy[0] * cy[0]).sqrt(), f),
                        lerp(orig[1], (cx[1] * cx[1] + cy[1] * cy[1]).sqrt(), f),
                        lerp(orig[2], (cx[2] * cx[2] + cy[2] * cy[2]).sqrt(), f),
                        orig[3],
                    ];
                } else {
                    let mut acc = [0.0f32; 4];
                    for (j, krow) in kernel.iter().enumerate() {
                        let dy = 1 - j as isize;
                        for (i, &kji) in krow.iter().enumerate() {
                            let dx = i as isize - 1;
                            let p = src.load_extended(xi + dx, yi + dy);
                            for c in 0..4 {
                                acc[c] += p[c] * kji;
                            }
                        }
                    }
                    let mixed = lerp4(orig, acc, f);
                    *d = mixed.map(|v| v.max(0.0));
                }
            }
        });
    CompValue::image(out)
}

// ---------------------------------------------------------------------------
// Dilate / Erode (Step, Distance, Distance Threshold, Feather)
// ---------------------------------------------------------------------------

/// 1D Felzenszwalb-Huttenlocher squared Euclidean distance transform.
fn edt_1d(f: &[f32], d: &mut [f32]) {
    let n = f.len();
    if n == 0 {
        return;
    }
    let mut v = vec![0usize; n];
    let mut z = vec![0.0f32; n + 1];
    let mut k = 0usize;
    v[0] = 0;
    z[0] = f32::NEG_INFINITY;
    z[1] = f32::INFINITY;
    for q in 1..n {
        let mut s;
        loop {
            let vk = v[k];
            s = ((f[q] + (q * q) as f32) - (f[vk] + (vk * vk) as f32)) / (2.0 * (q - vk) as f32);
            if s <= z[k] && k > 0 {
                k -= 1;
            } else {
                break;
            }
        }
        if s <= z[k] {
            v[0] = q;
        } else {
            k += 1;
            v[k] = q;
            z[k] = s;
            z[k + 1] = f32::INFINITY;
        }
    }
    k = 0;
    for (q, dq) in d.iter_mut().enumerate() {
        while z[k + 1] < q as f32 {
            k += 1;
        }
        let diff = q as f32 - v[k] as f32;
        *dq = diff * diff + f[v[k]];
    }
}

fn edt_2d(mask: &[bool], w: usize, h: usize) -> Vec<f32> {
    const INF: f32 = 1e12;
    let mut tmp = vec![0.0f32; w * h];
    tmp.par_chunks_mut(w).enumerate().for_each(|(y, drow)| {
        let mut f = vec![0.0f32; w];
        for x in 0..w {
            f[x] = if mask[y * w + x] { 0.0 } else { INF };
        }
        edt_1d(&f, drow);
    });
    let mut out = vec![0.0f32; w * h];
    // Transpose-style column pass.
    let mut cols = vec![0.0f32; w * h];
    cols.par_chunks_mut(h).enumerate().for_each(|(x, col_out)| {
        let mut f = vec![0.0f32; h];
        for y in 0..h {
            f[y] = tmp[y * w + x];
        }
        edt_1d(&f, col_out);
    });
    out.par_chunks_mut(w).enumerate().for_each(|(y, row)| {
        for (x, d) in row.iter_mut().enumerate() {
            *d = cols[x * h + y].sqrt();
        }
    });
    out
}

fn apply_falloff(t: f32, falloff: i32) -> f32 {
    let x = t.clamp(0.0, 1.0);
    match falloff {
        0 => 3.0 * x * x - 2.0 * x * x * x, // Smooth
        1 => (2.0 * x - x * x).sqrt(),      // Sphere
        2 => x.sqrt(),                      // Root
        3 => x * (2.0 - x),                 // Inverse Square
        4 => x * x,                         // Sharp
        _ => x,                             // Linear
    }
}

pub fn eval_dilate_erode(
    mask: &CompValue,
    size: i32,
    mode: i32,
    falloff_size: f32,
    falloff: i32,
) -> CompValue {
    let CompValue::Image(src) = mask else {
        return mask.clone();
    };
    if src.is_empty() || (size == 0 && mode != 1) {
        return mask.clone();
    }
    let (w, h) = (src.width, src.height);
    let dilate = size >= 0;
    let r = size.unsigned_abs() as usize;
    match mode {
        0 => {
            // Step (separable 2D min/max)
            let mut tmp = vec![0.0f32; w * h];
            tmp.par_chunks_mut(w).enumerate().for_each(|(y, drow)| {
                let base = y * w;
                for (x, d) in drow.iter_mut().enumerate() {
                    let lo = x.saturating_sub(r);
                    let hi = (x + r + 1).min(w);
                    let mut best = if dilate { f32::NEG_INFINITY } else { f32::INFINITY };
                    for xx in lo..hi {
                        let v = src.pixels[base + xx][0];
                        best = if dilate { best.max(v) } else { best.min(v) };
                    }
                    *d = best;
                }
            });
            let mut out = FloatImage::new(w, h);
            out.pixels.par_chunks_mut(w).enumerate().for_each(|(y, drow)| {
                let lo = y.saturating_sub(r);
                let hi = (y + r + 1).min(h);
                for (x, d) in drow.iter_mut().enumerate() {
                    let mut best = if dilate { f32::NEG_INFINITY } else { f32::INFINITY };
                    for yy in lo..hi {
                        let v = tmp[yy * w + x];
                        best = if dilate { best.max(v) } else { best.min(v) };
                    }
                    *d = [best, best, best, 1.0];
                }
            });
            CompValue::image(out)
        }
        1..=3 => {
            // Distance Threshold (1), Distance (2), Feather (3)
            let bin: Vec<bool> = src
                .pixels
                .par_iter()
                .map(|p| if dilate { p[0] > 0.5 } else { p[0] <= 0.5 })
                .collect();
            let dist = edt_2d(&bin, w, h);
            let rf = r as f32;
            let fs = falloff_size.max(0.0);
            let mut out = FloatImage::new(w, h);
            out.pixels.par_iter_mut().enumerate().for_each(|(i, d)| {
                let dv = dist[i];
                let v = match mode {
                    1 => {
                        let edge = if fs > 0.0 {
                            ((rf - dv) / fs).clamp(0.0, 1.0)
                        } else if dv <= rf {
                            1.0
                        } else {
                            0.0
                        };
                        if dilate { edge } else { 1.0 - edge }
                    }
                    2 => {
                        let inside = if dv <= rf { 1.0 } else { 0.0 };
                        if dilate {
                            src.pixels[i][0].max(inside)
                        } else {
                            src.pixels[i][0].min(1.0 - inside)
                        }
                    }
                    _ => {
                        let t = if rf > 0.0 { (1.0 - dv / rf).clamp(0.0, 1.0) } else { 0.0 };
                        let f = apply_falloff(t, falloff);
                        if dilate {
                            src.pixels[i][0].max(f)
                        } else {
                            src.pixels[i][0].min(1.0 - f)
                        }
                    }
                };
                *d = [v, v, v, 1.0];
            });
            CompValue::image(out)
        }
        _ => mask.clone(),
    }
}

// ---------------------------------------------------------------------------
// Bilateral Blur, Directional Blur, Pixelate
// ---------------------------------------------------------------------------

pub fn eval_bilateral_blur(
    img: &CompValue,
    det: &CompValue,
    size: i32,
    threshold: f32,
) -> CompValue {
    let CompValue::Image(src) = img else {
        return img.clone();
    };
    let r = size.max(0) as isize;
    if src.is_empty() || r == 0 || threshold <= 0.0 {
        return img.clone();
    }
    let (w, h) = (src.width, src.height);
    let det_img = match det {
        CompValue::Image(d) if d.width == w && d.height == h => d.as_ref(),
        _ => src.as_ref(),
    };
    let mut out = FloatImage::new(w, h);
    out.pixels
        .par_chunks_mut(w)
        .enumerate()
        .for_each(|(y, row)| {
            let yi = y as isize;
            for (x, d) in row.iter_mut().enumerate() {
                let xi = x as isize;
                let cd = det_img.get(x, y);
                let mut acc = [0.0f32; 4];
                let mut count = 0.0f32;
                for dy in -r..=r {
                    for dx in -r..=r {
                        let pd = det_img.load_extended(xi + dx, yi + dy);
                        let diff = (pd[0] - cd[0]).abs()
                            + (pd[1] - cd[1]).abs()
                            + (pd[2] - cd[2]).abs();
                        if diff <= threshold * 3.0 {
                            let p = src.load_extended(xi + dx, yi + dy);
                            acc[0] += p[0];
                            acc[1] += p[1];
                            acc[2] += p[2];
                            acc[3] += p[3];
                            count += 1.0;
                        }
                    }
                }
                *d = if count > 0.0 {
                    acc.map(|v| v / count)
                } else {
                    src.get(x, y)
                };
            }
        });
    CompValue::image(out)
}

pub fn eval_directional_blur(
    img: &CompValue,
    samples: i32,
    center: [f32; 2],
    rotation: f32,
    scale: f32,
    amount: f32,
    direction: f32,
) -> CompValue {
    let CompValue::Image(src) = img else {
        return img.clone();
    };
    let n = samples.max(1) as usize;
    if src.is_empty() || n <= 1 || (rotation == 0.0 && scale == 0.0 && amount == 0.0) {
        return img.clone();
    }
    let (w, h) = (src.width, src.height);
    let wf = w as f32;
    let hf = h as f32;
    let diag = (wf * wf + hf * hf).sqrt();
    let cx = center[0] * wf;
    let cy = (1.0 - center[1]) * hf;
    let tx = direction.cos() * amount * diag;
    let ty = -direction.sin() * amount * diag;
    let mut out = FloatImage::new(w, h);
    let inv_n = 1.0 / n as f32;
    out.pixels
        .par_chunks_mut(w)
        .enumerate()
        .for_each(|(y, row)| {
            let py = y as f32 + 0.5;
            for (x, d) in row.iter_mut().enumerate() {
                let px = x as f32 + 0.5;
                let mut acc = [0.0f32; 4];
                for i in 0..n {
                    let t = i as f32 / (n - 1) as f32;
                    let ang = rotation * t;
                    let sc = 1.0 / (1.0 + scale * t).max(1e-4);
                    let dx = (px - cx) * sc;
                    let dy = (py - cy) * sc;
                    let (sa, ca) = ang.sin_cos();
                    let sx = cx + dx * ca - dy * sa - tx * t - 0.5;
                    let sy = cy + dx * sa + dy * ca - ty * t - 0.5;
                    let p = src.sample_pixel(
                        sx,
                        sy,
                        Interpolation::Bilinear,
                        ExtensionMode::Extend,
                        ExtensionMode::Extend,
                    );
                    acc[0] += p[0];
                    acc[1] += p[1];
                    acc[2] += p[2];
                    acc[3] += p[3];
                }
                *d = acc.map(|v| v * inv_n);
            }
        });
    CompValue::image(out)
}

pub fn eval_pixelate(img: &CompValue, size: i32) -> CompValue {
    let CompValue::Image(src) = img else {
        return img.clone();
    };
    let s = size.max(1) as usize;
    if src.is_empty() || s <= 1 {
        return img.clone();
    }
    let (w, h) = (src.width, src.height);
    let mut out = FloatImage::new(w, h);
    out.pixels
        .par_chunks_mut(w)
        .enumerate()
        .for_each(|(y, row)| {
            let by = h - 1 - y;
            let sy_b = ((by / s) * s + s / 2).min(h - 1);
            let sy = h - 1 - sy_b;
            for (x, d) in row.iter_mut().enumerate() {
                let sx = ((x / s) * s + s / 2).min(w - 1);
                *d = src.get(sx, sy);
            }
        });
    CompValue::image(out)
}