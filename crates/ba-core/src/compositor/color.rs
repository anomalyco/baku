//! Color, blending, curve, ramp, tone-mapping, and color-space compositor nodes
//! matching Blender 5.3's exact CPU compositor math.

use super::image::{
    CompValue, FloatImage, common_domain, lerp, lerp4, linear_to_srgb_f32, luminance, map1, map2,
    map3, safe_div, srgb_to_linear_f32,
};
use glam::Vec2;
use rayon::prelude::*;

// ---------------------------------------------------------------------------
// RGB <-> HSV / HSL / YCbCr / YUV
// ---------------------------------------------------------------------------

#[inline]
pub fn rgb_to_hsv(r: f32, g: f32, b: f32) -> [f32; 3] {
    let cmax = r.max(g).max(b);
    let cmin = r.min(g).min(b);
    let v = cmax;
    let d = cmax - cmin;
    if cmax == 0.0 || d == 0.0 {
        return [0.0, 0.0, v];
    }
    let s = d / cmax;
    let mut h = if r == cmax {
        (g - b) / d
    } else if g == cmax {
        2.0 + (b - r) / d
    } else {
        4.0 + (r - g) / d
    };
    h /= 6.0;
    if h < 0.0 {
        h += 1.0;
    }
    [h, s, v]
}

#[inline]
pub fn hsv_to_rgb(h: f32, s: f32, v: f32) -> [f32; 3] {
    if s == 0.0 {
        return [v, v, v];
    }
    let mut hh = (h - h.floor()) * 6.0;
    if hh >= 6.0 {
        hh = 0.0;
    }
    let i = hh.floor() as i32;
    let f = hh - i as f32;
    let p = v * (1.0 - s);
    let q = v * (1.0 - s * f);
    let t = v * (1.0 - s * (1.0 - f));
    match i {
        0 => [v, t, p],
        1 => [q, v, p],
        2 => [p, v, t],
        3 => [p, q, v],
        4 => [t, p, v],
        _ => [v, p, q],
    }
}

#[inline]
pub fn rgb_to_hsl(r: f32, g: f32, b: f32) -> [f32; 3] {
    let cmax = r.max(g).max(b);
    let cmin = r.min(g).min(b);
    let l = ((cmax + cmin) * 0.5).min(1.0);
    if cmax == cmin {
        return [0.0, 0.0, l];
    }
    let d = cmax - cmin;
    let s = if l > 0.5 {
        safe_div(d, 2.0 - cmax - cmin)
    } else {
        safe_div(d, cmax + cmin)
    };
    let mut h = if cmax == r {
        (g - b) / d + if g < b { 6.0 } else { 0.0 }
    } else if cmax == g {
        (b - r) / d + 2.0
    } else {
        (r - g) / d + 4.0
    };
    h /= 6.0;
    [h, s, l]
}

#[inline]
pub fn hsl_to_rgb(h: f32, s: f32, l: f32) -> [f32; 3] {
    let hh = h - h.floor();
    let x = 6.0 * hh;
    let nr = ((x - 3.0).abs() - 1.0).clamp(0.0, 1.0);
    let ng = (2.0 - (x - 2.0).abs()).clamp(0.0, 1.0);
    let nb = (2.0 - (x - 4.0).abs()).clamp(0.0, 1.0);
    let chroma = (1.0 - (2.0 * l - 1.0).abs()) * s;
    [
        (nr - 0.5) * chroma + l,
        (ng - 0.5) * chroma + l,
        (nb - 0.5) * chroma + l,
    ]
}

/// Blender `rgb_to_ycc` (normalized 0..1 output). `mode`: 0 = ITU 601, 1 = ITU 709, 2 = JFIF.
#[inline]
pub fn rgb_to_ycc(r: f32, g: f32, b: f32, mode: u8) -> [f32; 3] {
    let (sr, sg, sb) = (r * 255.0, g * 255.0, b * 255.0);
    let (y, cb, cr) = match mode {
        0 => (
            (0.257 * sr) + (0.504 * sg) + (0.098 * sb) + 16.0,
            (-0.148 * sr) - (0.291 * sg) + (0.439 * sb) + 128.0,
            (0.439 * sr) - (0.368 * sg) - (0.071 * sb) + 128.0,
        ),
        1 => (
            (0.183 * sr) + (0.614 * sg) + (0.062 * sb) + 16.0,
            (-0.101 * sr) - (0.338 * sg) + (0.439 * sb) + 128.0,
            (0.439 * sr) - (0.399 * sg) - (0.040 * sb) + 128.0,
        ),
        _ => (
            (0.299 * sr) + (0.587 * sg) + (0.114 * sb),
            (-0.168_74 * sr) - (0.331_26 * sg) + (0.5 * sb) + 128.0,
            (0.5 * sr) - (0.418_69 * sg) - (0.081_31 * sb) + 128.0,
        ),
    };
    [y / 255.0, cb / 255.0, cr / 255.0]
}

/// Blender `ycc_to_rgb` (normalized 0..1 input).
#[inline]
pub fn ycc_to_rgb(y: f32, cb: f32, cr: f32, mode: u8) -> [f32; 3] {
    let (sy, scb, scr) = (y * 255.0, cb * 255.0 - 128.0, cr * 255.0 - 128.0);
    let (r, g, b) = match mode {
        0 => {
            let yy = 1.164 * (sy - 16.0);
            (
                yy + 1.596 * scr,
                yy - 0.813 * scr - 0.392 * scb,
                yy + 2.017 * scb,
            )
        }
        1 => {
            let yy = 1.164 * (sy - 16.0);
            (
                yy + 1.793 * scr,
                yy - 0.534 * scr - 0.213 * scb,
                yy + 2.115 * scb,
            )
        }
        _ => (
            sy + 1.402 * scr,
            sy - 0.344_14 * scb - 0.714_14 * scr,
            sy + 1.772 * scb,
        ),
    };
    [r / 255.0, g / 255.0, b / 255.0]
}

#[inline]
pub fn rgb_to_yuv(r: f32, g: f32, b: f32) -> [f32; 3] {
    [
        0.299 * r + 0.587 * g + 0.114 * b,
        -0.147 * r - 0.289 * g + 0.436 * b,
        0.615 * r - 0.515 * g - 0.100 * b,
    ]
}

#[inline]
pub fn yuv_to_rgb(y: f32, u: f32, v: f32) -> [f32; 3] {
    [
        y + 1.140 * v,
        y - 0.394 * u - 0.581 * v,
        y + 2.032 * u,
    ]
}

// ---------------------------------------------------------------------------
// Mix / Blend Modes (matches BKE `ramp_blend` + `ShaderNodeMix`)
// ---------------------------------------------------------------------------

/// Blend mode matching Blender's `MA_RAMP_*` enum values (plus `HardLight`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum BlendMode {
    #[default]
    Mix = 0,
    Add = 1,
    Multiply = 2,
    Subtract = 3,
    Screen = 4,
    Divide = 5,
    Difference = 6,
    Darken = 7,
    Lighten = 8,
    Overlay = 9,
    Dodge = 10,
    Burn = 11,
    Hue = 12,
    Saturation = 13,
    Value = 14,
    Color = 15,
    SoftLight = 16,
    LinearLight = 17,
    Exclusion = 18,
    HardLight = 19,
}

impl BlendMode {
    pub fn from_i32(v: i32) -> Self {
        match v {
            1 => Self::Add,
            2 => Self::Multiply,
            3 => Self::Subtract,
            4 => Self::Screen,
            5 => Self::Divide,
            6 => Self::Difference,
            7 => Self::Darken,
            8 => Self::Lighten,
            9 => Self::Overlay,
            10 => Self::Dodge,
            11 => Self::Burn,
            12 => Self::Hue,
            13 => Self::Saturation,
            14 => Self::Value,
            15 => Self::Color,
            16 => Self::SoftLight,
            17 => Self::LinearLight,
            18 => Self::Exclusion,
            19 => Self::HardLight,
            _ => Self::Mix,
        }
    }
}

/// Exact Blender `ramp_blend` on a single RGBA pixel.
#[inline]
pub fn blend_rgba(mode: BlendMode, a: [f32; 4], b: [f32; 4], fac: f32) -> [f32; 4] {
    let facm = 1.0 - fac;
    let mut r = a;
    match mode {
        BlendMode::Mix => {
            r[0] = facm * a[0] + fac * b[0];
            r[1] = facm * a[1] + fac * b[1];
            r[2] = facm * a[2] + fac * b[2];
            r[3] = facm * a[3] + fac * b[3];
        }
        BlendMode::Add => {
            for i in 0..3 {
                r[i] += fac * b[i];
            }
        }
        BlendMode::Multiply => {
            for i in 0..3 {
                r[i] *= facm + fac * b[i];
            }
        }
        BlendMode::Subtract => {
            for i in 0..3 {
                r[i] -= fac * b[i];
            }
        }
        BlendMode::Screen => {
            for i in 0..3 {
                r[i] = 1.0 - (facm + fac * (1.0 - b[i])) * (1.0 - a[i]);
            }
        }
        BlendMode::Divide => {
            for i in 0..3 {
                if b[i] != 0.0 {
                    r[i] = facm * a[i] + fac * (a[i] / b[i]);
                }
            }
        }
        BlendMode::Difference => {
            for i in 0..3 {
                r[i] = facm * a[i] + fac * (a[i] - b[i]).abs();
            }
        }
        BlendMode::Exclusion => {
            for i in 0..3 {
                r[i] = (facm * a[i] + fac * (a[i] + b[i] - 2.0 * a[i] * b[i])).max(0.0);
            }
        }
        BlendMode::Darken => {
            for i in 0..3 {
                r[i] = a[i].min(b[i]) * fac + a[i] * facm;
            }
        }
        BlendMode::Lighten => {
            for i in 0..3 {
                r[i] = a[i].max(b[i]) * fac + a[i] * facm;
            }
        }
        BlendMode::Overlay => {
            for i in 0..3 {
                r[i] = if a[i] < 0.5 {
                    a[i] * (facm + 2.0 * fac * b[i])
                } else {
                    1.0 - (facm + 2.0 * fac * (1.0 - b[i])) * (1.0 - a[i])
                };
            }
        }
        BlendMode::HardLight => {
            for i in 0..3 {
                let hl = if b[i] < 0.5 {
                    2.0 * a[i] * b[i]
                } else {
                    1.0 - 2.0 * (1.0 - a[i]) * (1.0 - b[i])
                };
                r[i] = facm * a[i] + fac * hl;
            }
        }
        BlendMode::Dodge => {
            for i in 0..3 {
                if a[i] != 0.0 {
                    let denom = 1.0 - fac * b[i];
                    r[i] = if denom <= 0.0 {
                        1.0
                    } else {
                        (a[i] / denom).min(1.0)
                    };
                }
            }
        }
        BlendMode::Burn => {
            for i in 0..3 {
                let denom = facm + fac * b[i];
                r[i] = if denom <= 0.0 {
                    0.0
                } else {
                    (1.0 - (1.0 - a[i]) / denom).clamp(0.0, 1.0)
                };
            }
        }
        BlendMode::Hue => {
            let [ch, cs, _] = rgb_to_hsv(b[0], b[1], b[2]);
            if cs != 0.0 {
                let [_, rs, rv] = rgb_to_hsv(a[0], a[1], a[2]);
                let tmp = hsv_to_rgb(ch, rs, rv);
                for i in 0..3 {
                    r[i] = facm * a[i] + fac * tmp[i];
                }
            }
        }
        BlendMode::Saturation => {
            let [rh, rs, rv] = rgb_to_hsv(a[0], a[1], a[2]);
            if rs != 0.0 {
                let [_, cs, _] = rgb_to_hsv(b[0], b[1], b[2]);
                let tmp = hsv_to_rgb(rh, facm * rs + fac * cs, rv);
                r[0] = tmp[0];
                r[1] = tmp[1];
                r[2] = tmp[2];
            }
        }
        BlendMode::Value => {
            let [rh, rs, rv] = rgb_to_hsv(a[0], a[1], a[2]);
            let [_, _, cv] = rgb_to_hsv(b[0], b[1], b[2]);
            let tmp = hsv_to_rgb(rh, rs, facm * rv + fac * cv);
            r[0] = tmp[0];
            r[1] = tmp[1];
            r[2] = tmp[2];
        }
        BlendMode::Color => {
            let [ch, cs, _] = rgb_to_hsv(b[0], b[1], b[2]);
            if cs != 0.0 {
                let [_, _, rv] = rgb_to_hsv(a[0], a[1], a[2]);
                let tmp = hsv_to_rgb(ch, cs, rv);
                for i in 0..3 {
                    r[i] = facm * a[i] + fac * tmp[i];
                }
            }
        }
        BlendMode::SoftLight => {
            for i in 0..3 {
                let scr = 1.0 - (1.0 - b[i]) * (1.0 - a[i]);
                r[i] = facm * a[i] + fac * ((1.0 - a[i]) * b[i] * a[i] + a[i] * scr);
            }
        }
        BlendMode::LinearLight => {
            for i in 0..3 {
                r[i] = if b[i] > 0.5 {
                    a[i] + fac * (2.0 * (b[i] - 0.5))
                } else {
                    a[i] + fac * (2.0 * b[i] - 1.0)
                };
            }
        }
    }
    r
}

#[allow(clippy::too_many_arguments)]
pub fn eval_mix_color(
    fac: &CompValue,
    a: &CompValue,
    b: &CompValue,
    mode: BlendMode,
    use_alpha: bool,
    clamp_factor: bool,
    clamp_result: bool,
    preserve_a_alpha: bool,
) -> CompValue {
    map3(a, b, fac, |pa, pb, pf| {
        let mut f = pf[0];
        if clamp_factor {
            f = f.clamp(0.0, 1.0);
        }
        if use_alpha {
            f *= pb[3];
        }
        let mut out = blend_rgba(mode, pa, pb, f);
        if preserve_a_alpha {
            out[3] = pa[3];
        }
        if clamp_result {
            out[0] = out[0].clamp(0.0, 1.0);
            out[1] = out[1].clamp(0.0, 1.0);
            out[2] = out[2].clamp(0.0, 1.0);
            out[3] = out[3].clamp(0.0, 1.0);
        }
        out
    })
}

pub fn eval_mix_float(
    fac: &CompValue,
    a: &CompValue,
    b: &CompValue,
    clamp_factor: bool,
) -> CompValue {
    map3(a, b, fac, |pa, pb, pf| {
        let f = if clamp_factor {
            pf[0].clamp(0.0, 1.0)
        } else {
            pf[0]
        };
        let v = lerp(pa[0], pb[0], f);
        [v, v, v, 1.0]
    })
}

pub fn eval_mix_vector(
    fac: &CompValue,
    a: &CompValue,
    b: &CompValue,
    non_uniform: bool,
    clamp_factor: bool,
) -> CompValue {
    map3(a, b, fac, |pa, pb, pf| {
        let fx = if clamp_factor {
            pf[0].clamp(0.0, 1.0)
        } else {
            pf[0]
        };
        let (fy, fz) = if non_uniform {
            if clamp_factor {
                (pf[1].clamp(0.0, 1.0), pf[2].clamp(0.0, 1.0))
            } else {
                (pf[1], pf[2])
            }
        } else {
            (fx, fx)
        };
        [
            lerp(pa[0], pb[0], fx),
            lerp(pa[1], pb[1], fy),
            lerp(pa[2], pb[2], fz),
            0.0,
        ]
    })
}

// ---------------------------------------------------------------------------
// Alpha Over & Alpha Convert
// ---------------------------------------------------------------------------

/// `op_type`: 0 = Over, 1 = Disjoint Over, 2 = Conjoint Over.
pub fn eval_alpha_over(
    bg: &CompValue,
    fg: &CompValue,
    fac: &CompValue,
    op_type: i32,
    straight_alpha: bool,
) -> CompValue {
    map3(bg, fg, fac, |b, f, pf| {
        let factor = pf[0];
        let fa = f[3].clamp(0.0, 1.0);
        let fc = if straight_alpha {
            [f[0] * fa, f[1] * fa, f[2] * fa, fa]
        } else {
            f
        };
        let mixed = match op_type {
            1 => {
                // Disjoint Over
                let ba = b[3].clamp(0.0, 1.0);
                if fa + ba < 1.0 {
                    [fc[0] + b[0], fc[1] + b[1], fc[2] + b[2], fc[3] + b[3]]
                } else {
                    let inv = 1.0 - fa;
                    [
                        fc[0] + safe_div(b[0], ba) * inv,
                        fc[1] + safe_div(b[1], ba) * inv,
                        fc[2] + safe_div(b[2], ba) * inv,
                        fc[3] + safe_div(b[3], ba) * inv,
                    ]
                }
            }
            2 => {
                // Conjoint Over
                let ba = b[3].clamp(0.0, 1.0);
                if fa > ba {
                    fc
                } else {
                    let inv = 1.0 - safe_div(fa, ba);
                    [
                        fc[0] + b[0] * inv,
                        fc[1] + b[1] * inv,
                        fc[2] + b[2] * inv,
                        fc[3] + b[3] * inv,
                    ]
                }
            }
            _ => {
                // Standard Porter-Duff Over
                let inv = 1.0 - fa;
                [
                    fc[0] + b[0] * inv,
                    fc[1] + b[1] * inv,
                    fc[2] + b[2] * inv,
                    fc[3] + b[3] * inv,
                ]
            }
        };
        lerp4(b, mixed, factor)
    })
}

/// `mode`: 0 = Premultiply (Straight to Premul), 1 = Unpremultiply (Premul to Straight).
pub fn eval_alpha_convert(img: &CompValue, mode: i32) -> CompValue {
    map1(img, |c| {
        if mode == 1 {
            if c[3] == 0.0 || c[3] == 1.0 {
                c
            } else {
                let inv = 1.0 / c[3];
                [c[0] * inv, c[1] * inv, c[2] * inv, c[3]]
            }
        } else {
            [c[0] * c[3], c[1] * c[3], c[2] * c[3], c[3]]
        }
    })
}

// ---------------------------------------------------------------------------
// Color Balance (LGG, ASC CDL, Whitepoint)
// ---------------------------------------------------------------------------

#[allow(clippy::too_many_arguments)]
pub fn eval_color_balance_lgg(
    img: &CompValue,
    fac: &CompValue,
    base_lift: &CompValue,
    col_lift: &CompValue,
    base_gamma: &CompValue,
    col_gamma: &CompValue,
    base_gain: &CompValue,
    col_gain: &CompValue,
) -> CompValue {
    let apply = |c: [f32; 4], f: f32, bl: f32, cl: [f32; 4], bg: f32, cg: [f32; 4], bn: f32, cn: [f32; 4]| {
        let t = f.min(1.0);
        let mut out = [0.0f32; 3];
        for i in 0..3 {
            let lift = bl + cl[i];
            let lift_b = (c[i] - 1.0) * (2.0 - lift) + 1.0;
            let gain = bn * cn[i];
            let gain_b = (lift_b * gain).max(0.0);
            let gamma = (bg * cg[i]).max(1e-6);
            let gamma_b = gain_b.powf(1.0 / gamma);
            out[i] = lerp(c[i], gamma_b, t);
        }
        [out[0], out[1], out[2], c[3]]
    };
    if fac.is_single()
        && base_lift.is_single()
        && col_lift.is_single()
        && base_gamma.is_single()
        && col_gamma.is_single()
        && base_gain.is_single()
        && col_gain.is_single()
    {
        let (f, bl, cl, bg, cg, bn, cn) = (
            fac.as_f32(),
            base_lift.as_f32(),
            col_lift.as_single(),
            base_gamma.as_f32(),
            col_gamma.as_single(),
            base_gain.as_f32(),
            col_gain.as_single(),
        );
        return map1(img, |c| apply(c, f, bl, cl, bg, cg, bn, cn));
    }
    let Some((w, h)) = common_domain(&[
        img, fac, base_lift, col_lift, base_gamma, col_gamma, base_gain, col_gain,
    ]) else {
        return CompValue::Single(apply(
            img.as_single(),
            fac.as_f32(),
            base_lift.as_f32(),
            col_lift.as_single(),
            base_gamma.as_f32(),
            col_gamma.as_single(),
            base_gain.as_f32(),
            col_gain.as_single(),
        ));
    };
    let mut out = FloatImage::new(w, h);
    out.pixels
        .par_chunks_mut(w.max(1))
        .enumerate()
        .for_each(|(y, row)| {
            for (x, d) in row.iter_mut().enumerate() {
                *d = apply(
                    img.at(x, y, w, h),
                    fac.at(x, y, w, h)[0],
                    base_lift.at(x, y, w, h)[0],
                    col_lift.at(x, y, w, h),
                    base_gamma.at(x, y, w, h)[0],
                    col_gamma.at(x, y, w, h),
                    base_gain.at(x, y, w, h)[0],
                    col_gain.at(x, y, w, h),
                );
            }
        });
    CompValue::image(out)
}

#[allow(clippy::too_many_arguments)]
pub fn eval_color_balance_cdl(
    img: &CompValue,
    fac: &CompValue,
    base_offset: &CompValue,
    col_offset: &CompValue,
    base_power: &CompValue,
    col_power: &CompValue,
    base_slope: &CompValue,
    col_slope: &CompValue,
) -> CompValue {
    let apply = |c: [f32; 4], f: f32, bo: f32, co: [f32; 4], bp: f32, cp: [f32; 4], bs: f32, cs: [f32; 4]| {
        let t = f.min(1.0);
        let mut out = [0.0f32; 3];
        for i in 0..3 {
            let slope = bs * cs[i];
            let offset = bo + co[i];
            let power = bp * cp[i];
            let v = (c[i] * slope + offset).max(0.0).powf(power);
            out[i] = lerp(c[i], v, t);
        }
        [out[0], out[1], out[2], c[3]]
    };
    if fac.is_single()
        && base_offset.is_single()
        && col_offset.is_single()
        && base_power.is_single()
        && col_power.is_single()
        && base_slope.is_single()
        && col_slope.is_single()
    {
        let (f, bo, co, bp, cp, bs, cs) = (
            fac.as_f32(),
            base_offset.as_f32(),
            col_offset.as_single(),
            base_power.as_f32(),
            col_power.as_single(),
            base_slope.as_f32(),
            col_slope.as_single(),
        );
        return map1(img, |c| apply(c, f, bo, co, bp, cp, bs, cs));
    }
    let Some((w, h)) = common_domain(&[
        img, fac, base_offset, col_offset, base_power, col_power, base_slope, col_slope,
    ]) else {
        return CompValue::Single(apply(
            img.as_single(),
            fac.as_f32(),
            base_offset.as_f32(),
            col_offset.as_single(),
            base_power.as_f32(),
            col_power.as_single(),
            base_slope.as_f32(),
            col_slope.as_single(),
        ));
    };
    let mut out = FloatImage::new(w, h);
    out.pixels
        .par_chunks_mut(w.max(1))
        .enumerate()
        .for_each(|(y, row)| {
            for (x, d) in row.iter_mut().enumerate() {
                *d = apply(
                    img.at(x, y, w, h),
                    fac.at(x, y, w, h)[0],
                    base_offset.at(x, y, w, h)[0],
                    col_offset.at(x, y, w, h),
                    base_power.at(x, y, w, h)[0],
                    col_power.at(x, y, w, h),
                    base_slope.at(x, y, w, h)[0],
                    col_slope.at(x, y, w, h),
                );
            }
        });
    CompValue::image(out)
}

pub fn eval_color_balance_whitepoint(
    img: &CompValue,
    fac: &CompValue,
    in_temp: f32,
    in_tint: f32,
    out_temp: f32,
    out_tint: f32,
) -> CompValue {
    let src = whitepoint_from_temp_tint(in_temp as f64, in_tint as f64);
    let dst = whitepoint_from_temp_tint(out_temp as f64, out_tint as f64);
    let adapt = bradford_adapt(src, dst);
    let rec709_to_xyz = mat_inv(&XYZ_TO_REC709);
    let m = mat_f32(&mat_mul(&XYZ_TO_REC709, &mat_mul(&adapt, &rec709_to_xyz)));
    map2(img, fac, |c, pf| {
        let t = pf[0].min(1.0);
        let b = mul_mat3_f32(&m, [c[0], c[1], c[2]]);
        [
            lerp(c[0], b[0], t),
            lerp(c[1], b[1], t),
            lerp(c[2], b[2], t),
            c[3],
        ]
    })
}

fn whitepoint_from_temp_tint(temp: f64, tint: f64) -> [f64; 3] {
    // Kang et al. Planckian locus approximation + CIE 1960 uv tint offset.
    let t = temp.clamp(1667.0, 25000.0);
    let x = if t <= 4000.0 {
        -0.266_123_9e9 / (t * t * t) - 0.234_358_9e6 / (t * t) + 0.877_695_6e3 / t + 0.179_910
    } else {
        -3.025_846_9e9 / (t * t * t) + 2.107_037_9e6 / (t * t) + 0.222_634_7e3 / t + 0.240_390
    };
    let y = if t <= 2222.0 {
        -1.106_381_4 * x * x * x - 1.348_110_20 * x * x + 2.185_558_32 * x - 0.202_196_83
    } else if t <= 4000.0 {
        -0.954_947_6 * x * x * x - 1.374_185_93 * x * x + 2.091_370_15 * x - 0.167_488_67
    } else {
        3.081_758_0 * x * x * x - 5.873_386_70 * x * x + 3.751_810_7 * x - 0.370_014_83
    };
    let denom = -2.0 * x + 12.0 * y + 3.0;
    let u = 4.0 * x / denom;
    let v = 6.0 * y / denom + (tint - 10.0) * 0.000_3;
    let d2 = 2.0 * u - 8.0 * v + 4.0;
    let xx = (3.0 * u / d2).clamp(1e-4, 0.99);
    let yy = (2.0 * v / d2).clamp(1e-4, 0.99);
    [xx / yy, 1.0, (1.0 - xx - yy) / yy]
}

// ---------------------------------------------------------------------------
// HSV, Bright/Contrast, Exposure, Gamma, Invert, Posterize, Set Alpha, RGB->BW
// ---------------------------------------------------------------------------

pub fn eval_hue_sat(
    img: &CompValue,
    hue: &CompValue,
    sat: &CompValue,
    val: &CompValue,
    fac: &CompValue,
) -> CompValue {
    let apply = |c: [f32; 4], h: f32, s: f32, v: f32, f: f32| {
        let mut hsv = rgb_to_hsv(c[0], c[1], c[2]);
        let nh = hsv[0] + h + 0.5;
        hsv[0] = nh - nh.floor();
        hsv[1] *= s;
        hsv[2] *= v;
        let rgb = hsv_to_rgb(hsv[0], hsv[1], hsv[2]);
        [
            lerp(c[0], rgb[0].max(0.0), f),
            lerp(c[1], rgb[1].max(0.0), f),
            lerp(c[2], rgb[2].max(0.0), f),
            c[3],
        ]
    };
    if hue.is_single() && sat.is_single() && val.is_single() && fac.is_single() {
        let (h, s, v, f) = (hue.as_f32(), sat.as_f32(), val.as_f32(), fac.as_f32());
        return map1(img, |c| apply(c, h, s, v, f));
    }
    let Some((w, h)) = common_domain(&[img, hue, sat, val, fac]) else {
        return CompValue::Single(apply(
            img.as_single(),
            hue.as_f32(),
            sat.as_f32(),
            val.as_f32(),
            fac.as_f32(),
        ));
    };
    let mut out = FloatImage::new(w, h);
    out.pixels
        .par_chunks_mut(w.max(1))
        .enumerate()
        .for_each(|(y, row)| {
            for (x, d) in row.iter_mut().enumerate() {
                *d = apply(
                    img.at(x, y, w, h),
                    hue.at(x, y, w, h)[0],
                    sat.at(x, y, w, h)[0],
                    val.at(x, y, w, h)[0],
                    fac.at(x, y, w, h)[0],
                );
            }
        });
    CompValue::image(out)
}

pub fn eval_bright_contrast(
    img: &CompValue,
    bright: &CompValue,
    contrast: &CompValue,
) -> CompValue {
    map3(img, bright, contrast, |c, pb, pc| {
        let scaled_b = pb[0] / 100.0;
        let mut delta = pc[0] / 200.0;
        let (mult, offset) = if pc[0] > 0.0 {
            let m = 1.0 / (1.0 - delta * 2.0).max(f32::EPSILON);
            (m, m * (scaled_b - delta))
        } else {
            delta = -delta;
            let m = (1.0 - delta * 2.0).max(0.0);
            (m, m * scaled_b + delta)
        };
        [
            c[0] * mult + offset,
            c[1] * mult + offset,
            c[2] * mult + offset,
            c[3],
        ]
    })
}

pub fn eval_exposure(img: &CompValue, exposure: &CompValue) -> CompValue {
    if exposure.is_single() {
        let scale = exposure.as_f32().exp2();
        return map1(img, |c| [c[0] * scale, c[1] * scale, c[2] * scale, c[3]]);
    }
    map2(img, exposure, |c, pe| {
        let scale = pe[0].exp2();
        [c[0] * scale, c[1] * scale, c[2] * scale, c[3]]
    })
}

pub fn eval_gamma(img: &CompValue, gamma: &CompValue) -> CompValue {
    map2(img, gamma, |c, pg| {
        let g = pg[0];
        let f = |v: f32| if v > 0.0 { v.powf(g) } else { v };
        [f(c[0]), f(c[1]), f(c[2]), c[3]]
    })
}

pub fn eval_invert(
    img: &CompValue,
    fac: &CompValue,
    invert_color: bool,
    invert_alpha: bool,
) -> CompValue {
    map2(img, fac, |c, pf| {
        let f = pf[0];
        let inv = [
            if invert_color { 1.0 - c[0] } else { c[0] },
            if invert_color { 1.0 - c[1] } else { c[1] },
            if invert_color { 1.0 - c[2] } else { c[2] },
            if invert_alpha { 1.0 - c[3] } else { c[3] },
        ];
        lerp4(c, inv, f)
    })
}

pub fn eval_posterize(img: &CompValue, steps: &CompValue) -> CompValue {
    map2(img, steps, |c, ps| {
        let s = ps[0].clamp(2.0, 1024.0);
        [
            (c[0] * s).floor() / s,
            (c[1] * s).floor() / s,
            (c[2] * s).floor() / s,
            c[3],
        ]
    })
}

/// `mode`: 0 = Apply Mask (multiply RGBA by alpha), 1 = Replace Alpha.
pub fn eval_set_alpha(img: &CompValue, alpha: &CompValue, mode: i32) -> CompValue {
    map2(img, alpha, |c, pa| {
        let a = pa[0];
        if mode == 1 {
            [c[0], c[1], c[2], a]
        } else {
            [c[0] * a, c[1] * a, c[2] * a, c[3] * a]
        }
    })
}

pub fn eval_rgb_to_bw(img: &CompValue) -> CompValue {
    map1(img, |c| {
        let l = luminance(c);
        [l, l, l, 1.0]
    })
}

// ---------------------------------------------------------------------------
// Separate / Combine Color
// ---------------------------------------------------------------------------

/// `mode`: 0=RGB, 1=HSV, 2=HSL, 3=YCbCr, 4=YUV.
pub fn eval_separate_color(img: &CompValue, mode: u8, ycc_mode: u8) -> [CompValue; 4] {
    let conv = move |c: [f32; 4]| -> [f32; 4] {
        let [x, y, z] = match mode {
            1 => rgb_to_hsv(c[0], c[1], c[2]),
            2 => rgb_to_hsl(c[0], c[1], c[2]),
            3 => rgb_to_ycc(c[0], c[1], c[2], ycc_mode),
            4 => rgb_to_yuv(c[0], c[1], c[2]),
            _ => [c[0], c[1], c[2]],
        };
        [x, y, z, c[3]]
    };
    let tmp = map1(img, conv);
    [
        map1(&tmp, |p| [p[0], p[0], p[0], 1.0]),
        map1(&tmp, |p| [p[1], p[1], p[1], 1.0]),
        map1(&tmp, |p| [p[2], p[2], p[2], 1.0]),
        map1(&tmp, |p| [p[3], p[3], p[3], 1.0]),
    ]
}

pub fn eval_combine_color(
    c0: &CompValue,
    c1: &CompValue,
    c2: &CompValue,
    a: &CompValue,
    mode: u8,
    ycc_mode: u8,
) -> CompValue {
    let conv = move |x: f32, y: f32, z: f32, alpha: f32| -> [f32; 4] {
        let [r, g, b] = match mode {
            1 => hsv_to_rgb(x, y, z),
            2 => hsl_to_rgb(x, y, z),
            3 => ycc_to_rgb(x, y, z, ycc_mode),
            4 => yuv_to_rgb(x, y, z),
            _ => [x, y, z],
        };
        [r, g, b, alpha]
    };
    let Some((w, h)) = common_domain(&[c0, c1, c2, a]) else {
        return CompValue::Single(conv(c0.as_f32(), c1.as_f32(), c2.as_f32(), a.as_f32()));
    };
    let mut out = FloatImage::new(w, h);
    out.pixels
        .par_chunks_mut(w.max(1))
        .enumerate()
        .for_each(|(y, row)| {
            for (x, d) in row.iter_mut().enumerate() {
                *d = conv(
                    c0.at(x, y, w, h)[0],
                    c1.at(x, y, w, h)[0],
                    c2.at(x, y, w, h)[0],
                    a.at(x, y, w, h)[0],
                );
            }
        });
    CompValue::image(out)
}

// ---------------------------------------------------------------------------
// Tone Map (Reinhard Simple 2002 & Reinhard/Devlin Photoreceptor 2005)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy)]
pub struct ToneMapParams {
    /// 0 = Rh Simple, 1 = R/D Photoreceptor.
    pub kind: i32,
    pub key: f32,
    pub balance: f32,
    pub gamma: f32,
    pub intensity: f32,
    pub contrast: f32,
    pub light_adaptation: f32,
    pub chromatic_adaptation: f32,
}

pub fn eval_tone_map(img: &CompValue, p: ToneMapParams) -> CompValue {
    let CompValue::Image(src) = img else {
        return img.clone();
    };
    if src.is_empty() {
        return img.clone();
    }
    let n = src.pixels.len() as f64;
    // Compute log-luminance sum, min/max luminance, and mean color in one parallel pass.
    let (sum_log_luma, min_luma, max_luma, sum_r, sum_g, sum_b) = src
        .pixels
        .par_iter()
        .fold(
            || (0.0f64, f32::INFINITY, f32::NEG_INFINITY, 0.0f64, 0.0f64, 0.0f64),
            |(sl, mn, mx, sr, sg, sb), &c| {
                let l = luminance(c).max(0.0);
                let ll = (l.max(1e-5) as f64).ln();
                (
                    sl + ll,
                    mn.min(l),
                    mx.max(l),
                    sr + c[0] as f64,
                    sg + c[1] as f64,
                    sb + c[2] as f64,
                )
            },
        )
        .reduce(
            || (0.0, f32::INFINITY, f32::NEG_INFINITY, 0.0, 0.0, 0.0),
            |a, b| (a.0 + b.0, a.1.min(b.1), a.2.max(b.2), a.3 + b.3, a.4 + b.4, a.5 + b.5),
        );
    let avg_log_luma = (sum_log_luma / n) as f32;

    if p.kind == 1 {
        // R/D Photoreceptor (Reinhard & Devlin 2005)
        let mean_col = [
            (sum_r / n) as f32,
            (sum_g / n) as f32,
            (sum_b / n) as f32,
            1.0,
        ];
        let mean_luma = luminance(mean_col);
        let ca = p.chromatic_adaptation.clamp(0.0, 1.0);
        let la = p.light_adaptation.clamp(0.0, 1.0);
        let global_adapt = [
            lerp(mean_luma, mean_col[0], ca),
            lerp(mean_luma, mean_col[1], ca),
            lerp(mean_luma, mean_col[2], ca),
        ];
        let intensity = (-p.intensity).exp();
        let contrast = if p.contrast > 0.0 {
            p.contrast
        } else {
            let log_max = max_luma.max(1e-5).ln();
            let log_min = min_luma.max(1e-5).ln();
            let denom = log_max - log_min;
            let k = if denom.abs() > 1e-6 {
                (log_max - avg_log_luma) / denom
            } else {
                0.5
            };
            0.3 + 0.7 * k.max(0.0).powf(1.4)
        };
        map1(img, |c| {
            let l = luminance(c);
            let mut out = [0.0f32; 3];
            for i in 0..3 {
                let local = lerp(l, c[i], ca);
                let adapt = lerp(global_adapt[i], local, la);
                let semi = (intensity * adapt).max(0.0).powf(contrast);
                out[i] = safe_div(c[i], c[i] + semi);
            }
            [out[0], out[1], out[2], c[3]]
        })
    } else {
        // Rh Simple (Reinhard 2002)
        let geom_mean = avg_log_luma.exp();
        let luma_scale = if geom_mean != 0.0 {
            p.key.max(0.0) / geom_mean
        } else {
            0.0
        };
        let blend = p.balance.max(0.0);
        let inv_gamma = if p.gamma > 0.0 { 1.0 / p.gamma } else { 0.0 };
        map1(img, |c| {
            let mut out = [0.0f32; 3];
            for i in 0..3 {
                let sc = c[i] * luma_scale;
                let mut tm = safe_div(sc, blend + sc);
                if inv_gamma != 0.0 {
                    tm = tm.max(0.0).powf(inv_gamma);
                }
                out[i] = tm;
            }
            [out[0], out[1], out[2], c[3]]
        })
    }
}

// ---------------------------------------------------------------------------
// CurveMapping (RGB Curves / Float Curve / Vector Curve)
// ---------------------------------------------------------------------------

/// One baked 1D Blender `CurveMap` channel matching `BKE_curvemapping_evaluateF`.
#[derive(Debug, Clone)]
pub struct BakedCurve {
    pub lo: f32,
    pub hi: f32,
    pub left: f32,
    pub right: f32,
    pub lut: Box<[f32; 257]>,
}

impl Default for BakedCurve {
    fn default() -> Self {
        let lut = std::array::from_fn(|i| i as f32 / 256.0);
        Self {
            lo: 0.0,
            hi: 1.0,
            left: 1.0,
            right: 1.0,
            lut: Box::new(lut),
        }
    }
}

impl BakedCurve {
    /// Bake a `CurveMap` from `(point, flag)` pairs and clip range.
    pub fn bake(points: &[(Vec2, i64)], clip: [f32; 2], extend: bool) -> Option<Self> {
        let n = points.len();
        if n < 2
            || points.iter().any(|(p, _)| !p.is_finite())
            || points.windows(2).any(|w| w[0].0.x > w[1].0.x)
        {
            return None;
        }
        let lo = clip[0].min(points[0].0.x);
        let hi = clip[1].max(points[n - 1].0.x);
        if hi <= lo || !(hi - lo).is_finite() {
            return None;
        }
        let mut handles = Vec::with_capacity(n);
        for (i, &(p, flags)) in points.iter().enumerate() {
            let a = if i > 0 {
                p - points[i - 1].0
            } else {
                points[1].0 - p
            };
            let b = if i + 1 < n { points[i + 1].0 - p } else { a };
            let dir =
                (a.normalize_or_zero() + b.normalize_or_zero()).normalize_or_zero() / 2.5614;
            let (mut left, mut right) = if flags & 2 != 0 {
                (p - a / 3.0, p + b / 3.0)
            } else {
                (p - dir * a.length(), p + dir * b.length())
            };
            if flags & 6 == 4 && i > 0 && i + 1 < n {
                if a.y * b.y <= 0.0 {
                    left.y = p.y;
                    right.y = p.y;
                } else {
                    left.y = left
                        .y
                        .clamp(p.y.min(points[i - 1].0.y), p.y.max(points[i - 1].0.y));
                    right.y = right
                        .y
                        .clamp(p.y.min(points[i + 1].0.y), p.y.max(points[i + 1].0.y));
                }
            }
            handles.push([left, p, right]);
        }
        if n > 2 {
            for (i, j, side) in [(0, 1, 2), (n - 1, n - 2, 0)] {
                if points[i].1 & 6 != 0 {
                    continue;
                }
                let p = points[i].0;
                let mut v = handles[j][2 - side] - p;
                v.x = if i == 0 { v.x.max(0.0) } else { v.x.min(0.0) };
                if v.length() > f32::EPSILON {
                    v *= handles[i][side].distance(p) / v.length();
                    handles[i][side] = p + v;
                    handles[i][2 - side] = p - v;
                }
            }
        }
        let slope = |v: Vec2| {
            if !extend || v.x == 0.0 {
                0.0
            } else {
                v.y / v.x
            }
        };
        let left = slope(handles[0][0] - points[0].0);
        let right = slope(handles[n - 1][2] - points[n - 1].0);
        let mut samples = Vec::with_capacity((n - 1) * 32);
        for pair in handles.windows(2) {
            let [_, p, mut a] = pair[0];
            let [mut b, q, _] = pair[1];
            let width = q.x - p.x;
            let extent = (a.x - p.x).abs() + (b.x - q.x).abs();
            if extent > width && extent > 0.0 {
                a = p + (a - p) * (width / extent);
                b = q + (b - q) * (width / extent);
            }
            let d1 = 3.0 * (a - p) / 31.0;
            let d2 = 3.0 * (p - 2.0 * a + b) / (31.0 * 31.0);
            let d3 = (q - p + 3.0 * (a - b)) / (31.0 * 31.0 * 31.0);
            let mut pos = p;
            let mut step = d1 + d2 + d3;
            let mut delta = 2.0 * d2 + 6.0 * d3;
            for _ in 0..32 {
                samples.push(pos);
                pos += step;
                step += delta;
                delta += 6.0 * d3;
            }
        }
        let mut j = 0;
        let lut = std::array::from_fn(|i| {
            let x = lo + (hi - lo) / 256.0 * i as f32;
            while j + 1 < samples.len() && samples[j].x <= x {
                j += 1;
            }
            let b = samples[j];
            if j == 0 || x >= b.x {
                return if (x - b.x).abs() < 1e-6 {
                    b.y
                } else {
                    b.y + (x - b.x) * if j == 0 { left } else { right }
                };
            }
            let a = samples[j - 1];
            let t = if b.x == a.x {
                0.0
            } else {
                (x - a.x) / (b.x - a.x)
            };
            a.y * (1.0 - t) + b.y * t
        });
        Some(Self {
            lo,
            hi,
            left,
            right,
            lut: Box::new(lut),
        })
    }

    #[inline]
    pub fn eval(&self, x: f32) -> f32 {
        if x <= self.lo {
            return self.lut[0] + (x - self.lo) * self.left;
        }
        if x >= self.hi {
            return self.lut[256] + (x - self.hi) * self.right;
        }
        let f = (x - self.lo) * (256.0 / (self.hi - self.lo));
        let i = (f as usize).min(255);
        self.lut[i] + (self.lut[i + 1] - self.lut[i]) * (f - i as f32)
    }
}

/// Baked 4-channel `CurveMapping` (R, G, B, Combined).
#[derive(Debug, Clone, Default)]
pub struct BakedCurveMapping {
    pub channels: [BakedCurve; 4],
    pub film_like: bool,
    pub use_clip: bool,
    pub clip_min_y: f32,
    pub clip_max_y: f32,
}

impl BakedCurveMapping {
    /// Evaluate matching `BKE_curvemapping_evaluate_premulRGBF_ex` (RGB then C).
    #[inline]
    pub fn eval_rgb(&self, rgb: [f32; 3], black: [f32; 3], white: [f32; 3]) -> [f32; 3] {
        let mut s = [0.0f32; 3];
        for i in 0..3 {
            let bw = if white[i] != black[i] {
                1.0 / (white[i] - black[i])
            } else {
                0.0
            };
            s[i] = (rgb[i] - black[i]) * bw;
        }
        if self.film_like {
            let (r, g, b) = (s[0], s[1], s[2]);
            let (i_min, i_mid, i_max) = sort3_indices(r, g, b);
            let vmin = s[i_min];
            let vmid = s[i_mid];
            let vmax = s[i_max];
            let mut out = [0.0f32; 3];
            let omax = self.channels[3].eval(vmax);
            let omin = self.channels[3].eval(vmin);
            out[i_max] = omax;
            out[i_min] = omin;
            out[i_mid] = if vmax > vmin {
                omin + (omax - omin) * (vmid - vmin) / (vmax - vmin)
            } else {
                omin
            };
            return out;
        }
        // BKE_curvemapping_premultiply composes combined(channel(x)).
        [
            self.channels[3].eval(self.channels[0].eval(s[0])),
            self.channels[3].eval(self.channels[1].eval(s[1])),
            self.channels[3].eval(self.channels[2].eval(s[2])),
        ]
    }
}

#[inline]
fn sort3_indices(a: f32, b: f32, c: f32) -> (usize, usize, usize) {
    let mut idx = [0usize, 1, 2];
    let v = [a, b, c];
    if v[idx[0]] > v[idx[1]] {
        idx.swap(0, 1);
    }
    if v[idx[1]] > v[idx[2]] {
        idx.swap(1, 2);
    }
    if v[idx[0]] > v[idx[1]] {
        idx.swap(0, 1);
    }
    (idx[0], idx[1], idx[2])
}

pub fn eval_rgb_curves(
    img: &CompValue,
    fac: &CompValue,
    black: &CompValue,
    white: &CompValue,
    curves: &BakedCurveMapping,
) -> CompValue {
    let apply = |c: [f32; 4], f: f32, bl: [f32; 4], wh: [f32; 4]| {
        let t = f.clamp(0.0, 1.0);
        let res = curves.eval_rgb([c[0], c[1], c[2]], [bl[0], bl[1], bl[2]], [wh[0], wh[1], wh[2]]);
        [
            lerp(c[0], res[0], t),
            lerp(c[1], res[1], t),
            lerp(c[2], res[2], t),
            c[3],
        ]
    };
    if fac.is_single() && black.is_single() && white.is_single() {
        let (f, bl, wh) = (fac.as_f32(), black.as_single(), white.as_single());
        return map1(img, |c| apply(c, f, bl, wh));
    }
    let Some((w, h)) = common_domain(&[img, fac, black, white]) else {
        return CompValue::Single(apply(
            img.as_single(),
            fac.as_f32(),
            black.as_single(),
            white.as_single(),
        ));
    };
    let mut out = FloatImage::new(w, h);
    out.pixels
        .par_chunks_mut(w.max(1))
        .enumerate()
        .for_each(|(y, row)| {
            for (x, d) in row.iter_mut().enumerate() {
                *d = apply(
                    img.at(x, y, w, h),
                    fac.at(x, y, w, h)[0],
                    black.at(x, y, w, h),
                    white.at(x, y, w, h),
                );
            }
        });
    CompValue::image(out)
}

pub fn eval_float_curve(val: &CompValue, fac: &CompValue, curve: &BakedCurve) -> CompValue {
    map2(val, fac, |v, f| {
        let t = f[0].clamp(0.0, 1.0);
        let out = lerp(v[0], curve.eval(v[0]), t);
        [out, out, out, 1.0]
    })
}

pub fn eval_vector_curve(
    vec: &CompValue,
    fac: &CompValue,
    curves: &BakedCurveMapping,
) -> CompValue {
    map2(vec, fac, |v, f| {
        let t = f[0].clamp(0.0, 1.0);
        [
            lerp(v[0], curves.channels[0].eval(v[0]), t),
            lerp(v[1], curves.channels[1].eval(v[1]), t),
            lerp(v[2], curves.channels[2].eval(v[2]), t),
            0.0,
        ]
    })
}

// ---------------------------------------------------------------------------
// Color Ramp (matches BKE_colorband_evaluate)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub struct ColorRampData {
    pub stops: Vec<(f32, [f32; 4])>,
    pub interpolation: u8,
    pub hue_interpolation: u8,
    pub color_mode: u8,
}

impl Default for ColorRampData {
    fn default() -> Self {
        Self {
            stops: vec![(0.0, [0.0, 0.0, 0.0, 1.0]), (1.0, [1.0, 1.0, 1.0, 1.0])],
            interpolation: 0,
            hue_interpolation: 0,
            color_mode: 0,
        }
    }
}

impl ColorRampData {
    pub fn eval(&self, x: f32) -> [f32; 4] {
        let stops = &self.stops;
        if stops.is_empty() {
            return [x, x, x, 1.0];
        }
        let tot = stops.len();
        if tot == 1 {
            return stops[0].1;
        }
        let ipotype = if self.color_mode == 0 {
            self.interpolation
        } else {
            0
        };
        let is_flat = matches!(ipotype, 0 | 1 | 4);
        if x <= stops[0].0 && is_flat {
            return stops[0].1;
        }
        let a = stops.partition_point(|s| s.0 <= x);
        let mut right = stops[a.min(tot - 1)];
        let mut left = stops[a.saturating_sub(1)];
        if a == tot {
            if is_flat {
                return left.1;
            }
            right.0 = 1.0;
        } else if a == 0 {
            left.0 = 0.0;
        }
        if ipotype == 4 {
            return left.1;
        }
        let mut fac = if left.0 != right.0 {
            (x - right.0) / (left.0 - right.0)
        } else if a != tot {
            0.0
        } else {
            1.0
        };
        if ipotype == 2 || ipotype == 3 {
            let next = if a >= tot - 1 { right } else { stops[a + 1] };
            let prev = if a < 2 { left } else { stops[a - 2] };
            fac = fac.clamp(0.0, 1.0);
            let t2 = fac * fac;
            let t3 = t2 * fac;
            let w = if ipotype == 3 {
                let fc = 0.71f32;
                [
                    -fc * t3 + 2.0 * fc * t2 - fc * fac,
                    (2.0 - fc) * t3 + (fc - 3.0) * t2 + 1.0,
                    (fc - 2.0) * t3 + (3.0 - 2.0 * fc) * t2 + fc * fac,
                    fc * t3 - fc * t2,
                ]
            } else {
                [
                    -t3 / 6.0 + 0.5 * t2 - 0.5 * fac + 1.0 / 6.0,
                    0.5 * t3 - t2 + 2.0 / 3.0,
                    -0.5 * t3 + 0.5 * t2 + 0.5 * fac + 1.0 / 6.0,
                    t3 / 6.0,
                ]
            };
            return std::array::from_fn(|i| {
                (w[3] * prev.1[i] + w[2] * left.1[i] + w[1] * right.1[i] + w[0] * next.1[i])
                    .clamp(0.0, 1.0)
            });
        }
        if ipotype == 1 {
            let fac2 = fac * fac;
            fac = 3.0 * fac2 - 2.0 * fac2 * fac;
        }
        let mfac = 1.0 - fac;
        if self.color_mode == 1 || self.color_mode == 2 {
            let c1 = if self.color_mode == 1 {
                rgb_to_hsv(right.1[0], right.1[1], right.1[2])
            } else {
                rgb_to_hsl(right.1[0], right.1[1], right.1[2])
            };
            let c2 = if self.color_mode == 1 {
                rgb_to_hsv(left.1[0], left.1[1], left.1[2])
            } else {
                rgb_to_hsl(left.1[0], left.1[1], left.1[2])
            };
            let h = hue_interp(self.hue_interpolation, mfac, fac, c1[0], c2[0]);
            let s = mfac * c1[1] + fac * c2[1];
            let v = mfac * c1[2] + fac * c2[2];
            let rgb = if self.color_mode == 1 {
                hsv_to_rgb(h, s, v)
            } else {
                hsl_to_rgb(h, s, v)
            };
            [rgb[0], rgb[1], rgb[2], mfac * right.1[3] + fac * left.1[3]]
        } else {
            std::array::from_fn(|i| mfac * right.1[i] + fac * left.1[i])
        }
    }
}

fn hue_interp(mode: u8, mfac: f32, fac: f32, h1: f32, h2: f32) -> f32 {
    let hmod = |h: f32| if h < 1.0 { h } else { h - 1.0 };
    let h1 = hmod(h1);
    let h2 = hmod(h2);
    let delta = h2 - h1;
    let wrap = match mode {
        0 => delta.abs() > 0.5,
        1 => delta.abs() < 0.5,
        2 => delta > 0.0,
        3 => delta < 0.0,
        _ => false,
    };
    if !wrap {
        mfac * h1 + fac * h2
    } else if delta >= 0.0 {
        hmod(mfac * (h1 + 1.0) + fac * h2)
    } else {
        hmod(mfac * h1 + fac * (h2 + 1.0))
    }
}

pub fn eval_color_ramp(fac: &CompValue, ramp: &ColorRampData) -> (CompValue, CompValue) {
    let col = map1(fac, |p| ramp.eval(p[0]));
    let alpha = map1(&col, |p| [p[3], p[3], p[3], 1.0]);
    (col, alpha)
}

// ---------------------------------------------------------------------------
// Convert Color Space (Blender 5.3 OCIO spaces)
// ---------------------------------------------------------------------------

type Mat3 = [[f64; 3]; 3];

const XYZ_TO_REC709: Mat3 = [
    [3.240_969_9, -1.537_383_2, -0.498_610_8],
    [-0.969_243_6, 1.875_967_5, 0.041_555_1],
    [0.055_630_1, -0.203_977_0, 1.056_971_5],
];
const XYZ_TO_REC2020: Mat3 = [
    [1.716_651_2, -0.355_670_8, -0.253_366_3],
    [-0.666_684_4, 1.616_481_2, 0.015_768_5],
    [0.017_639_9, -0.042_770_6, 0.942_103_1],
];
const XYZ_TO_P3D65: Mat3 = [
    [2.493_496_9, -0.931_383_6, -0.402_710_8],
    [-0.829_489_0, 1.762_664_1, 0.023_624_7],
    [0.035_845_8, -0.076_172_4, 0.956_884_5],
];
const XYZ_TO_EGAMUT: Mat3 = [
    [1.525_052_8, -0.315_913_5, -0.122_658_3],
    [-0.509_152_6, 1.333_327_4, 0.138_284_4],
    [0.095_715_3, 0.050_897_4, 0.787_955_8],
];
const AP0_TO_XYZ_D60: Mat3 = [
    [0.952_552_395_9, 0.0, 0.000_093_678_6],
    [0.343_966_449_8, 0.728_166_096_6, -0.072_132_546_4],
    [0.0, 0.0, 1.008_825_184_4],
];
const AP1_TO_XYZ_D60: Mat3 = [
    [0.662_454_181_1, 0.134_004_206_5, 0.156_187_687_0],
    [0.272_228_716_8, 0.674_081_765_8, 0.053_689_517_4],
    [-0.005_574_649_5, 0.004_060_733_5, 1.010_339_100_3],
];
const BRADFORD: Mat3 = [
    [0.8951, 0.2664, -0.1614],
    [-0.7502, 1.7135, 0.0367],
    [0.0389, -0.0685, 1.0296],
];
const D60_XYZ: [f64; 3] = [0.32168 / 0.33767, 1.0, (1.0 - 0.32168 - 0.33767) / 0.33767];
const D65_XYZ: [f64; 3] = [0.3127 / 0.3290, 1.0, (1.0 - 0.3127 - 0.3290) / 0.3290];
const IDENTITY: Mat3 = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];

fn mat_mul(a: &Mat3, b: &Mat3) -> Mat3 {
    let mut out = [[0.0; 3]; 3];
    for r in 0..3 {
        for c in 0..3 {
            out[r][c] = a[r][0] * b[0][c] + a[r][1] * b[1][c] + a[r][2] * b[2][c];
        }
    }
    out
}

fn mat_vec(m: &Mat3, v: [f64; 3]) -> [f64; 3] {
    [
        m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
        m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
        m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2],
    ]
}

fn mat_inv(m: &Mat3) -> Mat3 {
    let cof = |r: usize, c: usize| {
        let (r1, r2, c1, c2) = ((r + 1) % 3, (r + 2) % 3, (c + 1) % 3, (c + 2) % 3);
        m[r1][c1] * m[r2][c2] - m[r1][c2] * m[r2][c1]
    };
    let det = m[0][0] * cof(0, 0) + m[0][1] * cof(0, 1) + m[0][2] * cof(0, 2);
    let mut out = [[0.0; 3]; 3];
    for (r, row) in out.iter_mut().enumerate() {
        for (c, cell) in row.iter_mut().enumerate() {
            *cell = cof(c, r) / det;
        }
    }
    out
}

fn bradford_adapt(src_xyz: [f64; 3], dst_xyz: [f64; 3]) -> Mat3 {
    let s = mat_vec(&BRADFORD, src_xyz);
    let d = mat_vec(&BRADFORD, dst_xyz);
    let scale = [
        [d[0] / s[0], 0.0, 0.0],
        [0.0, d[1] / s[1], 0.0],
        [0.0, 0.0, d[2] / s[2]],
    ];
    mat_mul(&mat_inv(&BRADFORD), &mat_mul(&scale, &BRADFORD))
}

fn mat_f32(m: &Mat3) -> [[f32; 3]; 3] {
    m.map(|row| row.map(|v| v as f32))
}

#[inline]
fn mul_mat3_f32(m: &[[f32; 3]; 3], v: [f32; 3]) -> [f32; 3] {
    [
        m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
        m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
        m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2],
    ]
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Transfer {
    Linear,
    Srgb,
    FilmicLog,
    AgxLog,
}

fn parse_color_space(name: &str) -> (Mat3, Transfer) {
    let k = name.trim().to_ascii_lowercase();
    let d60_to_d65 = bradford_adapt(D60_XYZ, D65_XYZ);
    match k.as_str() {
        "srgb" | "srgb_rec709_display" | "srgb_texture" => (mat_inv(&XYZ_TO_REC709), Transfer::Srgb),
        "linear rec.2020" | "lin_rec2020" | "lin_rec2020_scene" => {
            (mat_inv(&XYZ_TO_REC2020), Transfer::Linear)
        }
        "display p3" | "srgb_p3d65_display" => (mat_inv(&XYZ_TO_P3D65), Transfer::Srgb),
        "linear display p3" | "lin_p3d65" | "lin_p3d65_scene" => {
            (mat_inv(&XYZ_TO_P3D65), Transfer::Linear)
        }
        "linear filmlight e-gamut" => (mat_inv(&XYZ_TO_EGAMUT), Transfer::Linear),
        "aces2065-1" | "lin_ap0_scene" => (mat_mul(&d60_to_d65, &AP0_TO_XYZ_D60), Transfer::Linear),
        "acescg" | "lin_ap1_scene" => (mat_mul(&d60_to_d65, &AP1_TO_XYZ_D60), Transfer::Linear),
        "linear cie-xyz d65" | "lin_ciexyzd65_scene" | "xyz" | "xyz d65" => {
            (IDENTITY, Transfer::Linear)
        }
        "filmic log" => (mat_inv(&XYZ_TO_REC709), Transfer::FilmicLog),
        "agx log" => (mat_inv(&XYZ_TO_REC2020), Transfer::AgxLog),
        // "Linear Rec.709", "Non-Color", "Raw", or empty.
        _ => (mat_inv(&XYZ_TO_REC709), Transfer::Linear),
    }
}

#[inline]
fn decode_transfer(v: f32, tr: Transfer) -> f32 {
    match tr {
        Transfer::Linear => v,
        Transfer::Srgb => srgb_to_linear_f32(v),
        Transfer::FilmicLog => {
            let (lo, hi) = (-12.473_931f32, 4.026_068_8f32);
            (v * (hi - lo) + lo).exp2()
        }
        Transfer::AgxLog => {
            let (lo, hi) = (-12.473_93f32, 12.526_069f32);
            (v * (hi - lo) + lo).exp2()
        }
    }
}

#[inline]
fn encode_transfer(v: f32, tr: Transfer) -> f32 {
    match tr {
        Transfer::Linear => v,
        Transfer::Srgb => linear_to_srgb_f32(v),
        Transfer::FilmicLog => {
            let (lo, hi) = (-12.473_931f32, 4.026_068_8f32);
            ((v.max(1e-10).log2() - lo) / (hi - lo)).clamp(0.0, 1.0)
        }
        Transfer::AgxLog => {
            let (lo, hi) = (-12.473_93f32, 12.526_069f32);
            ((v.max(1e-10).log2() - lo) / (hi - lo)).clamp(0.0, 1.0)
        }
    }
}

pub fn eval_convert_color_space(img: &CompValue, from: &str, to: &str) -> CompValue {
    let fl = from.trim().to_ascii_lowercase();
    let tl = to.trim().to_ascii_lowercase();
    if fl == tl || fl == "non-color" || fl == "raw" || tl == "non-color" || tl == "raw" {
        return img.clone();
    }
    let (from_to_xyz, from_tr) = parse_color_space(from);
    let (to_to_xyz, to_tr) = parse_color_space(to);
    let m = mat_f32(&mat_mul(&mat_inv(&to_to_xyz), &from_to_xyz));
    map1(img, |c| {
        let lin = [
            decode_transfer(c[0], from_tr),
            decode_transfer(c[1], from_tr),
            decode_transfer(c[2], from_tr),
        ];
        let conv = mul_mat3_f32(&m, lin);
        [
            encode_transfer(conv[0], to_tr),
            encode_transfer(conv[1], to_tr),
            encode_transfer(conv[2], to_tr),
            c[3],
        ]
    })
}