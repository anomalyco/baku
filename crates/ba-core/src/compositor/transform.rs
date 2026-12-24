//! Transform, math, vector math, mapping, and utility compositor nodes.

use super::image::{
    CompValue, ExtensionMode, FloatImage, Interpolation, common_domain, lerp, luminance, map1,
    map3, safe_div,
};
use rayon::prelude::*;

// ---------------------------------------------------------------------------
// 2D Transforms (Translate, Rotate, Scale, Transform, Crop, Flip, Map UV, Displace)
// ---------------------------------------------------------------------------

/// Apply an affine transform around the image center (in Blender bottom-left
/// pixel coordinates: +X right, +Y up, +angle counter-clockwise).
#[allow(clippy::too_many_arguments)]
pub fn eval_transform(
    img: &CompValue,
    tx: f32,
    ty: f32,
    angle: f32,
    sx: f32,
    sy: f32,
    interp: Interpolation,
    ext_x: ExtensionMode,
    ext_y: ExtensionMode,
    out_dims: Option<(usize, usize)>,
) -> CompValue {
    let CompValue::Image(src) = img else {
        return img.clone();
    };
    if src.is_empty() {
        return img.clone();
    }
    let (sw, sh) = (src.width, src.height);
    let (dw, dh) = out_dims.unwrap_or((sw, sh));
    if dw == 0 || dh == 0 {
        return CompValue::image(FloatImage::new(dw, dh));
    }
    if sx.abs() < 1e-8 || sy.abs() < 1e-8 {
        return CompValue::image(FloatImage::new(dw, dh));
    }
    let inv_sx = 1.0 / sx;
    let inv_sy = 1.0 / sy;
    let (sa, ca) = angle.sin_cos();
    let dcx = dw as f32 * 0.5;
    let dcy = dh as f32 * 0.5;
    let scx = sw as f32 * 0.5;
    let scy = sh as f32 * 0.5;
    let mut out = FloatImage::new(dw, dh);
    out.pixels
        .par_chunks_mut(dw)
        .enumerate()
        .for_each(|(y, row)| {
            // Convert top-left y to Blender bottom-left center-relative dy.
            let by = (dh - 1 - y) as f32 + 0.5;
            let oy = by - dcy - ty;
            for (x, d) in row.iter_mut().enumerate() {
                let bx = x as f32 + 0.5;
                let ox = bx - dcx - tx;
                // Inverse rotate by -angle, then inverse scale.
                let rx = (ox * ca + oy * sa) * inv_sx;
                let ry = (-ox * sa + oy * ca) * inv_sy;
                let sbx = rx + scx;
                let sby = ry + scy;
                // Convert back to top-left pixel-center coordinate.
                let px = sbx - 0.5;
                let py = (sh as f32 - sby) - 0.5;
                *d = src.sample_pixel(px, py, interp, ext_x, ext_y);
            }
        });
    CompValue::image(out)
}

#[allow(clippy::too_many_arguments)]
pub fn eval_scale(
    img: &CompValue,
    scale_type: i32,
    x: f32,
    y: f32,
    frame_type: i32,
    interp: Interpolation,
    ext_x: ExtensionMode,
    ext_y: ExtensionMode,
    render_dims: (usize, usize),
) -> CompValue {
    let CompValue::Image(src) = img else {
        return img.clone();
    };
    let (sw, sh) = (src.width.max(1) as f32, src.height.max(1) as f32);
    let (rw, rh) = (render_dims.0.max(1) as f32, render_dims.1.max(1) as f32);
    let (sx, sy, out_dims) = match scale_type {
        1 => (x / sw, y / sh, None), // Absolute
        2 => (x / 100.0, y / 100.0, None), // Render Percent
        3 => {
            // Render Size (0=Stretch, 1=Fit, 2=Crop)
            let rx = rw / sw;
            let ry = rh / sh;
            let (fx, fy) = match frame_type {
                1 => {
                    let s = rx.min(ry);
                    (s, s)
                }
                2 => {
                    let s = rx.max(ry);
                    (s, s)
                }
                _ => (rx, ry),
            };
            (fx, fy, Some(render_dims))
        }
        _ => (x, y, None), // Relative
    };
    eval_transform(img, 0.0, 0.0, 0.0, sx, sy, interp, ext_x, ext_y, out_dims)
}

pub fn eval_crop(
    img: &CompValue,
    x: i32,
    y: i32,
    width: i32,
    height: i32,
    alpha_crop: bool,
) -> CompValue {
    let CompValue::Image(src) = img else {
        return img.clone();
    };
    if src.is_empty() {
        return img.clone();
    }
    let (sw, sh) = (src.width, src.height);
    let x0 = x.max(0) as usize;
    let y0_b = y.max(0) as usize;
    let x1 = (x.saturating_add(width.max(0))).max(0) as usize;
    let y1_b = (y.saturating_add(height.max(0))).max(0) as usize;
    let x0 = x0.min(sw);
    let x1 = x1.min(sw);
    let y0_b = y0_b.min(sh);
    let y1_b = y1_b.min(sh);
    if alpha_crop {
        let mut out = FloatImage::new(sw, sh);
        out.pixels
            .par_chunks_mut(sw)
            .enumerate()
            .for_each(|(ty, row)| {
                let by = sh - 1 - ty;
                if by < y0_b || by >= y1_b {
                    return;
                }
                for (tx, d) in row.iter_mut().enumerate() {
                    if tx >= x0 && tx < x1 {
                        *d = src.get(tx, ty);
                    }
                }
            });
        return CompValue::image(out);
    }
    let cw = x1.saturating_sub(x0).max(1);
    let ch = y1_b.saturating_sub(y0_b).max(1);
    let mut out = FloatImage::new(cw, ch);
    out.pixels
        .par_chunks_mut(cw)
        .enumerate()
        .for_each(|(oy, row)| {
            let by = y0_b + (ch - 1 - oy);
            if by >= sh {
                return;
            }
            let sy = sh - 1 - by;
            for (ox, d) in row.iter_mut().enumerate() {
                let sx = x0 + ox;
                if sx < sw {
                    *d = src.get(sx, sy);
                }
            }
        });
    CompValue::image(out)
}

pub fn eval_flip(img: &CompValue, flip_x: bool, flip_y: bool) -> CompValue {
    let CompValue::Image(src) = img else {
        return img.clone();
    };
    if src.is_empty() || (!flip_x && !flip_y) {
        return img.clone();
    }
    let (w, h) = (src.width, src.height);
    let mut out = FloatImage::new(w, h);
    out.pixels
        .par_chunks_mut(w)
        .enumerate()
        .for_each(|(y, row)| {
            let sy = if flip_y { h - 1 - y } else { y };
            for (x, d) in row.iter_mut().enumerate() {
                let sx = if flip_x { w - 1 - x } else { x };
                *d = src.get(sx, sy);
            }
        });
    CompValue::image(out)
}

pub fn eval_map_uv(
    img: &CompValue,
    uv: &CompValue,
    interp: Interpolation,
    ext_x: ExtensionMode,
    ext_y: ExtensionMode,
) -> CompValue {
    let CompValue::Image(src) = img else {
        return img.clone();
    };
    let (w, h) = uv.dims().unwrap_or((src.width, src.height));
    let mut out = FloatImage::new(w, h);
    out.pixels
        .par_chunks_mut(w.max(1))
        .enumerate()
        .for_each(|(y, row)| {
            for (x, d) in row.iter_mut().enumerate() {
                let c = uv.at(x, y, w, h);
                // Blender UV v=0 is bottom, so flip to top-left v = 1 - c[1].
                *d = src.sample_uv(c[0], 1.0 - c[1], interp, ext_x, ext_y);
            }
        });
    CompValue::image(out)
}

pub fn eval_displace(
    img: &CompValue,
    disp: &CompValue,
    interp: Interpolation,
    ext_x: ExtensionMode,
    ext_y: ExtensionMode,
) -> CompValue {
    let CompValue::Image(src) = img else {
        return img.clone();
    };
    let (w, h) = (src.width, src.height);
    let mut out = FloatImage::new(w, h);
    out.pixels
        .par_chunks_mut(w.max(1))
        .enumerate()
        .for_each(|(y, row)| {
            for (x, d) in row.iter_mut().enumerate() {
                let dv = disp.at(x, y, w, h);
                // In Blender, displacement subtracts (dx, dy) in bottom-left pixel space.
                let sx = x as f32 - dv[0];
                let sy = y as f32 + dv[1];
                *d = src.sample_pixel(sx, sy, interp, ext_x, ext_y);
            }
        });
    CompValue::image(out)
}

// ---------------------------------------------------------------------------
// Math (all 41 NODE_MATH_* operations)
// ---------------------------------------------------------------------------

#[inline]
fn wrap_f32(val: f32, max: f32, min: f32) -> f32 {
    let range = max - min;
    if range != 0.0 {
        val - (range * ((val - min) / range).floor())
    } else {
        min
    }
}

#[inline]
fn pingpong(a: f32, b: f32) -> f32 {
    if b != 0.0 {
        let t = (a - b) / (b * 2.0);
        ((t - t.floor()) * b * 2.0 - b).abs()
    } else {
        0.0
    }
}

#[inline]
fn smoothmin(a: f32, b: f32, k: f32) -> f32 {
    if k != 0.0 {
        let h = (k - (a - b).abs()).max(0.0) / k;
        a.min(b) - h * h * h * k * (1.0 / 6.0)
    } else {
        a.min(b)
    }
}

#[inline]
pub fn math_op(op: i32, a: f32, b: f32, c: f32, clamp: bool) -> f32 {
    let v = match op {
        0 => a + b,
        1 => a - b,
        2 => a * b,
        3 => safe_div(a, b),
        4 => a.sin(),
        5 => a.cos(),
        6 => a.tan(),
        7 => a.clamp(-1.0, 1.0).asin(),
        8 => a.clamp(-1.0, 1.0).acos(),
        9 => a.atan(),
        10 => {
            if a >= 0.0 {
                a.powf(b)
            } else {
                let bi = b.trunc();
                if (b - bi).abs() < 1e-6 {
                    a.powf(bi)
                } else {
                    0.0
                }
            }
        }
        11 => {
            if a > 0.0 && b > 0.0 {
                safe_div(a.ln(), b.ln())
            } else {
                0.0
            }
        }
        12 => a.min(b),
        13 => a.max(b),
        14 => (a + 0.5).floor(),
        15 => if a < b { 1.0 } else { 0.0 },
        16 => if a > b { 1.0 } else { 0.0 },
        17 => if b != 0.0 { a % b } else { 0.0 },
        18 => a.abs(),
        19 => a.atan2(b),
        20 => a.floor(),
        21 => a.ceil(),
        22 => a - a.floor(),
        23 => if a > 0.0 { a.sqrt() } else { 0.0 },
        24 => if a > 0.0 { 1.0 / a.sqrt() } else { 0.0 },
        25 => {
            if a > 0.0 {
                1.0
            } else if a < 0.0 {
                -1.0
            } else {
                0.0
            }
        }
        26 => a.exp(),
        27 => a.to_radians(),
        28 => a.to_degrees(),
        29 => a.sinh(),
        30 => a.cosh(),
        31 => a.tanh(),
        32 => a.trunc(),
        33 => if b != 0.0 { (a / b).floor() * b } else { 0.0 },
        34 => wrap_f32(a, b, c),
        35 => if (a - b).abs() <= c.max(1e-5) { 1.0 } else { 0.0 },
        36 => a * b + c,
        37 => pingpong(a, b),
        38 => smoothmin(a, b, c),
        39 => -smoothmin(-a, -b, c),
        40 => if b != 0.0 { a - b * (a / b).floor() } else { 0.0 },
        _ => a,
    };
    if clamp { v.clamp(0.0, 1.0) } else { v }
}

pub fn eval_math(op: i32, a: &CompValue, b: &CompValue, c: &CompValue, clamp: bool) -> CompValue {
    map3(a, b, c, |pa, pb, pc| {
        let v = math_op(op, pa[0], pb[0], pc[0], clamp);
        [v, v, v, 1.0]
    })
}

// ---------------------------------------------------------------------------
// Vector Math (all 30 NODE_VECTOR_MATH_* operations)
// ---------------------------------------------------------------------------

#[inline]
fn dot3(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
fn len3(a: [f32; 3]) -> f32 {
    dot3(a, a).sqrt()
}

#[inline]
fn norm3(a: [f32; 3]) -> [f32; 3] {
    let l = len3(a);
    if l > 0.0 {
        [a[0] / l, a[1] / l, a[2] / l]
    } else {
        [0.0; 3]
    }
}

/// Returns `(Vector, Value)`.
pub fn eval_vector_math(
    op: i32,
    a: &CompValue,
    b: &CompValue,
    c: &CompValue,
    scale: &CompValue,
) -> (CompValue, CompValue) {
    let apply = |pa: [f32; 4], pb: [f32; 4], pc: [f32; 4], s: f32| -> ([f32; 3], f32) {
        let va = [pa[0], pa[1], pa[2]];
        let vb = [pb[0], pb[1], pb[2]];
        let vc = [pc[0], pc[1], pc[2]];
        match op {
            0 => ([va[0] + vb[0], va[1] + vb[1], va[2] + vb[2]], 0.0),
            1 => ([va[0] - vb[0], va[1] - vb[1], va[2] - vb[2]], 0.0),
            2 => ([va[0] * vb[0], va[1] * vb[1], va[2] * vb[2]], 0.0),
            3 => (
                [
                    safe_div(va[0], vb[0]),
                    safe_div(va[1], vb[1]),
                    safe_div(va[2], vb[2]),
                ],
                0.0,
            ),
            4 => (
                [
                    va[1] * vb[2] - va[2] * vb[1],
                    va[2] * vb[0] - va[0] * vb[2],
                    va[0] * vb[1] - va[1] * vb[0],
                ],
                0.0,
            ),
            5 => {
                let l2 = dot3(vb, vb);
                if l2 != 0.0 {
                    let k = dot3(va, vb) / l2;
                    ([vb[0] * k, vb[1] * k, vb[2] * k], 0.0)
                } else {
                    ([0.0; 3], 0.0)
                }
            }
            6 => {
                let n = norm3(vb);
                let k = 2.0 * dot3(va, n);
                ([va[0] - k * n[0], va[1] - k * n[1], va[2] - k * n[2]], 0.0)
            }
            7 => ([0.0; 3], dot3(va, vb)),
            8 => (
                [0.0; 3],
                len3([va[0] - vb[0], va[1] - vb[1], va[2] - vb[2]]),
            ),
            9 => ([0.0; 3], len3(va)),
            10 => ([va[0] * s, va[1] * s, va[2] * s], 0.0),
            11 => (norm3(va), 0.0),
            12 => (
                std::array::from_fn(|i| {
                    if vb[i] != 0.0 {
                        (va[i] / vb[i]).floor() * vb[i]
                    } else {
                        0.0
                    }
                }),
                0.0,
            ),
            13 => (va.map(f32::floor), 0.0),
            14 => (va.map(f32::ceil), 0.0),
            15 => (
                std::array::from_fn(|i| if vb[i] != 0.0 { va[i] % vb[i] } else { 0.0 }),
                0.0,
            ),
            16 => (va.map(|x| x - x.floor()), 0.0),
            17 => (va.map(f32::abs), 0.0),
            18 => (std::array::from_fn(|i| va[i].min(vb[i])), 0.0),
            19 => (std::array::from_fn(|i| va[i].max(vb[i])), 0.0),
            20 => (std::array::from_fn(|i| wrap_f32(va[i], vb[i], vc[i])), 0.0),
            21 => (va.map(f32::sin), 0.0),
            22 => (va.map(f32::cos), 0.0),
            23 => (va.map(f32::tan), 0.0),
            24 => {
                let n = norm3(vb);
                let eta = if s != 0.0 { 1.0 / s } else { 0.0 };
                let ndi = dot3(n, va);
                let k = 1.0 - eta * eta * (1.0 - ndi * ndi);
                if k < 0.0 {
                    ([0.0; 3], 0.0)
                } else {
                    let f = eta * ndi + k.sqrt();
                    (
                        [
                            eta * va[0] - f * n[0],
                            eta * va[1] - f * n[1],
                            eta * va[2] - f * n[2],
                        ],
                        0.0,
                    )
                }
            }
            25 => {
                if dot3(vc, vb) < 0.0 {
                    (va, 0.0)
                } else {
                    ([-va[0], -va[1], -va[2]], 0.0)
                }
            }
            26 => (std::array::from_fn(|i| va[i] * vb[i] + vc[i]), 0.0),
            27 => (std::array::from_fn(|i| math_op(10, va[i], vb[i], 0.0, false)), 0.0),
            28 => (std::array::from_fn(|i| math_op(25, va[i], 0.0, 0.0, false)), 0.0),
            29 => (va.map(|x| (x + 0.5).floor()), 0.0),
            _ => (va, 0.0),
        }
    };
    let Some((w, h)) = common_domain(&[a, b, c, scale]) else {
        let (v, f) = apply(a.as_single(), b.as_single(), c.as_single(), scale.as_f32());
        return (CompValue::vector(v), CompValue::scalar(f));
    };
    let mut out_v = FloatImage::new(w, h);
    let mut out_f = FloatImage::new(w, h);
    out_v
        .pixels
        .par_chunks_mut(w.max(1))
        .zip(out_f.pixels.par_chunks_mut(w.max(1)))
        .enumerate()
        .for_each(|(y, (vrow, frow))| {
            for x in 0..w {
                let (v, f) = apply(
                    a.at(x, y, w, h),
                    b.at(x, y, w, h),
                    c.at(x, y, w, h),
                    scale.at(x, y, w, h)[0],
                );
                vrow[x] = [v[0], v[1], v[2], 0.0];
                frow[x] = [f, f, f, 1.0];
            }
        });
    (CompValue::image(out_v), CompValue::image(out_f))
}

// ---------------------------------------------------------------------------
// Map Range & Clamp
// ---------------------------------------------------------------------------

#[inline]
#[allow(clippy::too_many_arguments)]
fn map_range_scalar(
    val: f32,
    fmin: f32,
    fmax: f32,
    tmin: f32,
    tmax: f32,
    steps: f32,
    interp: u8,
    clamp: bool,
) -> f32 {
    if fmax == fmin {
        return 0.0;
    }
    let mut factor = (val - fmin) / (fmax - fmin);
    match interp {
        1 => {
            // Stepped linear
            factor = if steps > 0.0 {
                (factor * (steps + 1.0)).floor() / steps
            } else {
                0.0
            };
        }
        2 => {
            // Smoothstep
            let t = factor.clamp(0.0, 1.0);
            factor = t * t * (3.0 - 2.0 * t);
        }
        3 => {
            // Smootherstep
            let t = factor.clamp(0.0, 1.0);
            factor = t * t * t * (t * (t * 6.0 - 15.0) + 10.0);
        }
        _ => {}
    }
    let mut out = tmin + factor * (tmax - tmin);
    if clamp && interp < 2 {
        let (lo, hi) = if tmin <= tmax { (tmin, tmax) } else { (tmax, tmin) };
        out = out.clamp(lo, hi);
    }
    out
}

#[allow(clippy::too_many_arguments)]
pub fn eval_map_range(
    val: &CompValue,
    fmin: &CompValue,
    fmax: &CompValue,
    tmin: &CompValue,
    tmax: &CompValue,
    steps: &CompValue,
    interp: u8,
    clamp: bool,
    is_vector: bool,
) -> CompValue {
    let apply = |v: [f32; 4], a: [f32; 4], b: [f32; 4], c: [f32; 4], d: [f32; 4], s: [f32; 4]| {
        if is_vector {
            [
                map_range_scalar(v[0], a[0], b[0], c[0], d[0], s[0], interp, clamp),
                map_range_scalar(v[1], a[1], b[1], c[1], d[1], s[1], interp, clamp),
                map_range_scalar(v[2], a[2], b[2], c[2], d[2], s[2], interp, clamp),
                0.0,
            ]
        } else {
            let r = map_range_scalar(v[0], a[0], b[0], c[0], d[0], s[0], interp, clamp);
            [r, r, r, 1.0]
        }
    };
    let Some((w, h)) = common_domain(&[val, fmin, fmax, tmin, tmax, steps]) else {
        return CompValue::Single(apply(
            val.as_single(),
            fmin.as_single(),
            fmax.as_single(),
            tmin.as_single(),
            tmax.as_single(),
            steps.as_single(),
        ));
    };
    let mut out = FloatImage::new(w, h);
    out.pixels
        .par_chunks_mut(w.max(1))
        .enumerate()
        .for_each(|(y, row)| {
            for (x, dst) in row.iter_mut().enumerate() {
                *dst = apply(
                    val.at(x, y, w, h),
                    fmin.at(x, y, w, h),
                    fmax.at(x, y, w, h),
                    tmin.at(x, y, w, h),
                    tmax.at(x, y, w, h),
                    steps.at(x, y, w, h),
                );
            }
        });
    CompValue::image(out)
}

pub fn eval_clamp(val: &CompValue, min_v: &CompValue, max_v: &CompValue, range_mode: bool) -> CompValue {
    map3(val, min_v, max_v, |v, mn, mx| {
        let (lo, hi) = if range_mode && mn[0] > mx[0] {
            (mx[0], mn[0])
        } else {
            (mn[0], mx[0])
        };
        let r = v[0].max(lo).min(hi);
        [r, r, r, 1.0]
    })
}

// ---------------------------------------------------------------------------
// Levels, Normalize, Image Coordinates, Z Combine, Split, Separate/Combine XYZ
// ---------------------------------------------------------------------------

/// Returns `(Mean, StdDev, Min, Max)`.
/// `channel`: 1 = Luminance (avg RGB), 2 = R, 3 = G, 4 = B, 5 = Luminance BT.709.
pub fn eval_levels(img: &CompValue, channel: i32) -> [CompValue; 4] {
    let pick = |c: [f32; 4]| -> f32 {
        match channel {
            2 => c[0],
            3 => c[1],
            4 => c[2],
            5 => luminance(c),
            _ => (c[0] + c[1] + c[2]) / 3.0,
        }
    };
    let CompValue::Image(src) = img else {
        let v = pick(img.as_single());
        return [
            CompValue::scalar(v),
            CompValue::scalar(0.0),
            CompValue::scalar(v),
            CompValue::scalar(v),
        ];
    };
    if src.is_empty() {
        return [
            CompValue::scalar(0.0),
            CompValue::scalar(0.0),
            CompValue::scalar(0.0),
            CompValue::scalar(0.0),
        ];
    }
    let n = src.pixels.len() as f64;
    let (sum, sum2, mn, mx) = src
        .pixels
        .par_iter()
        .fold(
            || (0.0f64, 0.0f64, f32::INFINITY, f32::NEG_INFINITY),
            |(s, s2, lo, hi), &c| {
                let v = pick(c);
                let vd = v as f64;
                (s + vd, s2 + vd * vd, lo.min(v), hi.max(v))
            },
        )
        .reduce(
            || (0.0, 0.0, f32::INFINITY, f32::NEG_INFINITY),
            |a, b| (a.0 + b.0, a.1 + b.1, a.2.min(b.2), a.3.max(b.3)),
        );
    let mean = sum / n;
    let var = (sum2 / n - mean * mean).max(0.0);
    [
        CompValue::scalar(mean as f32),
        CompValue::scalar(var.sqrt() as f32),
        CompValue::scalar(mn),
        CompValue::scalar(mx),
    ]
}

pub fn eval_normalize(val: &CompValue) -> CompValue {
    let CompValue::Image(src) = val else {
        return CompValue::scalar(0.0);
    };
    if src.is_empty() {
        return val.clone();
    }
    let (mn, mx) = src
        .pixels
        .par_iter()
        .fold(
            || (f32::INFINITY, f32::NEG_INFINITY),
            |(lo, hi), &c| (lo.min(c[0]), hi.max(c[0])),
        )
        .reduce(
            || (f32::INFINITY, f32::NEG_INFINITY),
            |a, b| (a.0.min(b.0), a.1.max(b.1)),
        );
    let span = mx - mn;
    let scale = if span != 0.0 && span.is_finite() {
        1.0 / span
    } else {
        0.0
    };
    map1(val, |c| {
        let v = ((c[0] - mn) * scale).clamp(0.0, 1.0);
        [v, v, v, 1.0]
    })
}

/// Returns `(Uniform, Normalized, Pixel)` in Blender bottom-left coordinates.
pub fn eval_image_coordinates(img: &CompValue) -> (CompValue, CompValue, CompValue) {
    let Some((w, h)) = img.dims() else {
        return (
            CompValue::vector([0.0; 3]),
            CompValue::vector([0.0; 3]),
            CompValue::vector([0.0; 3]),
        );
    };
    let wf = w.max(1) as f32;
    let hf = h.max(1) as f32;
    let max_d = wf.max(hf);
    let mut uni = FloatImage::new(w, h);
    let mut norm = FloatImage::new(w, h);
    let mut pix = FloatImage::new(w, h);
    uni.pixels
        .par_chunks_mut(w)
        .zip(norm.pixels.par_chunks_mut(w))
        .zip(pix.pixels.par_chunks_mut(w))
        .enumerate()
        .for_each(|(y, ((urow, nrow), prow))| {
            let by = (h - 1 - y) as f32;
            let ny = (by + 0.5) / hf;
            let uy = (by + 0.5 - hf * 0.5) / (max_d * 0.5);
            for x in 0..w {
                let xf = x as f32;
                let nx = (xf + 0.5) / wf;
                let ux = (xf + 0.5 - wf * 0.5) / (max_d * 0.5);
                urow[x] = [ux, uy, 0.0, 0.0];
                nrow[x] = [nx, ny, 0.0, 0.0];
                prow[x] = [xf, by, 0.0, 0.0];
            }
        });
    (
        CompValue::image(uni),
        CompValue::image(norm),
        CompValue::image(pix),
    )
}

pub fn eval_separate_xyz(v: &CompValue) -> [CompValue; 3] {
    [
        map1(v, |p| [p[0], p[0], p[0], 1.0]),
        map1(v, |p| [p[1], p[1], p[1], 1.0]),
        map1(v, |p| [p[2], p[2], p[2], 1.0]),
    ]
}

pub fn eval_combine_xyz(x: &CompValue, y: &CompValue, z: &CompValue) -> CompValue {
    map3(x, y, z, |px, py, pz| [px[0], py[0], pz[0], 0.0])
}

pub fn eval_z_combine(
    a: &CompValue,
    za: &CompValue,
    b: &CompValue,
    zb: &CompValue,
    use_alpha: bool,
) -> (CompValue, CompValue) {
    let apply = |ca: [f32; 4], da: f32, cb: [f32; 4], db: f32| -> ([f32; 4], f32) {
        let a_front = da <= db;
        let (fg, bg, df, dbg) = if a_front {
            (ca, cb, da, db)
        } else {
            (cb, ca, db, da)
        };
        if use_alpha {
            let fa = fg[3].clamp(0.0, 1.0);
            let inv = 1.0 - fa;
            (
                [
                    fg[0] + bg[0] * inv,
                    fg[1] + bg[1] * inv,
                    fg[2] + bg[2] * inv,
                    fg[3] + bg[3] * inv,
                ],
                lerp(dbg, df, fa),
            )
        } else {
            (fg, df)
        }
    };
    let Some((w, h)) = common_domain(&[a, za, b, zb]) else {
        let (c, d) = apply(a.as_single(), za.as_f32(), b.as_single(), zb.as_f32());
        return (CompValue::color(c), CompValue::scalar(d));
    };
    let mut out_c = FloatImage::new(w, h);
    let mut out_z = FloatImage::new(w, h);
    out_c
        .pixels
        .par_chunks_mut(w)
        .zip(out_z.pixels.par_chunks_mut(w))
        .enumerate()
        .for_each(|(y, (crow, zrow))| {
            for x in 0..w {
                let (c, d) = apply(
                    a.at(x, y, w, h),
                    za.at(x, y, w, h)[0],
                    b.at(x, y, w, h),
                    zb.at(x, y, w, h)[0],
                );
                crow[x] = c;
                zrow[x] = [d, d, d, 1.0];
            }
        });
    (CompValue::image(out_c), CompValue::image(out_z))
}

pub fn eval_split(
    a: &CompValue,
    b: &CompValue,
    pos: [f32; 2],
    rotation: f32,
    default_dims: (usize, usize),
) -> CompValue {
    let (w, h) = common_domain(&[a, b]).unwrap_or(default_dims);
    let (sa, ca) = rotation.sin_cos();
    let wf = w.max(1) as f32;
    let hf = h.max(1) as f32;
    let mut out = FloatImage::new(w, h);
    out.pixels
        .par_chunks_mut(w.max(1))
        .enumerate()
        .for_each(|(y, row)| {
            let by = ((h - 1 - y) as f32 + 0.5) / hf - pos[1];
            for (x, d) in row.iter_mut().enumerate() {
                let bx = (x as f32 + 0.5) / wf - pos[0];
                let side = bx * ca + by * sa;
                *d = if side >= 0.0 {
                    a.at(x, y, w, h)
                } else {
                    b.at(x, y, w, h)
                };
            }
        });
    CompValue::image(out)
}

pub fn eval_switch(cond: &CompValue, off: &CompValue, on: &CompValue) -> CompValue {
    if cond.is_single() {
        return if cond.as_bool() {
            on.clone()
        } else {
            off.clone()
        };
    }
    map3(cond, off, on, |c, a, b| if c[0] > 0.5 { b } else { a })
}

pub fn eval_relative_to_pixel(
    val: &CompValue,
    ref_img: &CompValue,
    ref_dim: i32,
    is_vector: bool,
    default_dims: (usize, usize),
) -> CompValue {
    let (w, h) = ref_img.dims().unwrap_or(default_dims);
    let (wf, hf) = (w as f32, h as f32);
    let (sx, sy) = match ref_dim {
        1 => (wf, wf),
        2 => (hf, hf),
        3 => (wf.max(hf), wf.max(hf)),
        4 => (wf.min(hf), wf.min(hf)),
        5 => {
            let d = (wf * wf + hf * hf).sqrt();
            (d, d)
        }
        _ => (wf, hf),
    };
    map1(val, |p| {
        if is_vector {
            [p[0] * sx, p[1] * sy, 0.0, 0.0]
        } else {
            let r = p[0] * sx;
            [r, r, r, 1.0]
        }
    })
}