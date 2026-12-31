//! Blender ColorRamp evaluation into the baked 257-entry RGBA lookup table.
//! Mirrors `BKE_colorband_evaluate` so HSV/HSL, B-spline, cardinal, ease and
//! constant interpolation match the Cycles color-ramp node.
use anyhow::{Result, ensure};
use ba_blend::material::ColorRamp;
use ba_scene_graph::{Scene, shader::Value};

const BLEND_RGB: u8 = 0;
const BLEND_HSV: u8 = 1;
const BLEND_HSL: u8 = 2;

const INTERP_LINEAR: u8 = 0;
const INTERP_EASE: u8 = 1;
const INTERP_B_SPLINE: u8 = 2;
const INTERP_CARDINAL: u8 = 3;
const INTERP_CONSTANT: u8 = 4;

const HUE_NEAR: u8 = 0;
const HUE_FAR: u8 = 1;
const HUE_CW: u8 = 2;
const HUE_CCW: u8 = 3;

#[derive(Clone, Copy, Debug)]
struct Stop {
    pos: f32,
    color: [f32; 4],
}

pub(crate) fn rgb_to_hsv(rgb: [f32; 3]) -> [f32; 3] {
    let (mut r, mut g, mut b) = (rgb[0], rgb[1], rgb[2]);
    let mut k = 0.0f32;
    if g < b {
        std::mem::swap(&mut g, &mut b);
        k = -1.0;
    }
    let mut min_gb = b;
    if r < g {
        std::mem::swap(&mut r, &mut g);
        k = -2.0f32 / 6.0f32 - k;
        min_gb = g.min(b);
    }
    let chroma = r - min_gb;
    [
        (k + (g - b) / (6.0f32 * chroma + 1e-20f32)).abs(),
        chroma / (r + 1e-20f32),
        r,
    ]
}

fn hue_channels(h: f32) -> [f32; 3] {
    let x = 6. * h;
    [
        (x - 3.).abs() - 1.,
        2. - (x - 2.).abs(),
        2. - (x - 4.).abs(),
    ]
    .map(|c| c.clamp(0., 1.))
}
pub(crate) fn hsv_to_rgb([h, s, v]: [f32; 3]) -> [f32; 3] {
    hue_channels(h).map(|c| ((c - 1.) * s + 1.) * v)
}
pub(crate) fn hsl_to_rgb([h, s, l]: [f32; 3]) -> [f32; 3] {
    let chroma = (1. - (2. * l - 1.).abs()) * s;
    hue_channels(h).map(|c| (c - 0.5) * chroma + l)
}

pub(crate) fn rgb_to_hsl(rgb: [f32; 3]) -> [f32; 3] {
    let [r, g, b] = rgb;
    let cmax = r.max(g).max(b);
    let cmin = r.min(g).min(b);
    let l = ((cmax + cmin) / 2.).min(1.);
    let mut h;
    let s;
    if cmax == cmin {
        h = 0.0;
        s = 0.0;
    } else {
        let d = cmax - cmin;
        s = if l > 0.5 {
            d / (2.0f32 - cmax - cmin)
        } else {
            d / (cmax + cmin)
        };
        if cmax == r {
            h = (g - b) / d + if g < b { 6.0 } else { 0.0 };
        } else if cmax == g {
            h = (b - r) / d + 2.0;
        } else {
            h = (r - g) / d + 4.0;
        }
    }
    h /= 6.0;
    [h, s, l]
}

fn hue_mod(h: f32) -> f32 {
    if h < 1.0 { h } else { h - 1.0 }
}

fn hue_interp(ipotype_hue: u8, mfac: f32, fac: f32, h1: f32, h2: f32) -> f32 {
    let h1 = hue_mod(h1);
    let h2 = hue_mod(h2);
    // The weight fac belongs to the left stop (h2). Far travels
    // a full turn for identical hues.
    let delta = h2 - h1;
    let wrap = match ipotype_hue {
        HUE_NEAR => delta.abs() > 0.5,
        HUE_FAR => delta.abs() < 0.5,
        HUE_CCW => delta < 0.,
        HUE_CW => delta > 0.,
        _ => false,
    };
    if !wrap {
        mfac * h1 + fac * h2
    } else if delta >= 0. {
        hue_mod(mfac * (h1 + 1.) + fac * h2)
    } else {
        hue_mod(mfac * h1 + fac * (h2 + 1.))
    }
}

fn cubic_weights(t: f32, cardinal: bool) -> [f32; 4] {
    let t2 = t * t;
    let t3 = t2 * t;
    if cardinal {
        let fc = 0.71f32;
        [
            -fc * t3 + 2.0 * fc * t2 - fc * t,
            (2.0 - fc) * t3 + (fc - 3.0) * t2 + 1.0,
            (fc - 2.0) * t3 + (3.0 - 2.0 * fc) * t2 + fc * t,
            fc * t3 - fc * t2,
        ]
    } else {
        [
            -0.166_666_66 * t3 + 0.5f32 * t2 - 0.5f32 * t + 0.166_666_66,
            0.5f32 * t3 - t2 + 0.666_666_7,
            -0.5f32 * t3 + 0.5f32 * t2 + 0.5f32 * t + 0.166_666_66,
            0.166_666_66 * t3,
        ]
    }
}

fn sorted_stops(band: &ColorRamp) -> Vec<Stop> {
    let mut stops: Vec<Stop> = band
        .stops
        .iter()
        .map(|s| Stop {
            pos: s.position,
            color: s.color,
        })
        .collect();
    stops.sort_by(|a, b| a.pos.total_cmp(&b.pos));
    stops
}

fn eval(stops: &[Stop], interpolation: u8, ipotype_hue: u8, color_mode: u8, x: f32) -> [f32; 4] {
    debug_assert!(!stops.is_empty());
    let tot = stops.len();
    if tot == 1 {
        return stops[0].color;
    }
    // Blender forces linear interpolation for HSV/HSL color modes.
    let ipotype = if color_mode == BLEND_RGB {
        interpolation
    } else {
        INTERP_LINEAR
    };
    let is_flat = matches!(ipotype, INTERP_LINEAR | INTERP_EASE | INTERP_CONSTANT);
    if x <= stops[0].pos && is_flat {
        return stops[0].color;
    }
    let a = stops.partition_point(|s| s.pos <= x);
    let mut right = stops[a.min(tot - 1)];
    let mut left = stops[a.saturating_sub(1)];
    if a == tot {
        if is_flat {
            return left.color;
        }
        right.pos = 1.;
    } else if a == 0 {
        left.pos = 0.;
    }
    if ipotype == INTERP_CONSTANT {
        return left.color;
    }
    let mut fac = if left.pos != right.pos {
        (x - right.pos) / (left.pos - right.pos)
    } else if a != tot {
        0.0
    } else {
        1.0
    };
    if ipotype == INTERP_B_SPLINE || ipotype == INTERP_CARDINAL {
        let next = if a >= tot - 1 { right } else { stops[a + 1] };
        let prev = if a < 2 { left } else { stops[a - 2] };
        fac = fac.clamp(0., 1.);
        let t = cubic_weights(fac, ipotype == INTERP_CARDINAL);
        std::array::from_fn(|i| {
            (t[3] * prev.color[i]
                + t[2] * left.color[i]
                + t[1] * right.color[i]
                + t[0] * next.color[i])
                .clamp(0., 1.)
        })
    } else {
        if ipotype == INTERP_EASE {
            let fac2 = fac * fac;
            fac = 3.0 * fac2 - 2.0 * fac2 * fac;
        }
        let mfac = 1.0 - fac;
        let mix = |a: f32, b: f32| mfac * a + fac * b;
        if !matches!(color_mode, BLEND_HSV | BLEND_HSL) {
            return std::array::from_fn(|i| mix(right.color[i], left.color[i]));
        }
        let convert = |[r, g, b, _]: [f32; 4]| {
            if color_mode == BLEND_HSV {
                rgb_to_hsv([r, g, b])
            } else {
                rgb_to_hsl([r, g, b])
            }
        };
        let a = convert(right.color);
        let b = convert(left.color);
        let h = hue_interp(ipotype_hue, mfac, fac, a[0], b[0]);
        let color = [h, mix(a[1], b[1]), mix(a[2], b[2])];
        let [r, g, b] = if color_mode == BLEND_HSV {
            hsv_to_rgb(color)
        } else {
            hsl_to_rgb(color)
        };
        [r, g, b, mix(right.color[3], left.color[3])]
    }
}

/// Whether the baked 257-entry LUT should be sampled linearly by Cycles.
/// Cycles BlenderSync samples a constant ramp with nearest-neighbour
/// filtering even if BKE uses linear interpolation to bake HSV/HSL stops.
pub(super) fn interpolate(band: &ColorRamp) -> bool {
    band.interpolation != INTERP_CONSTANT
}

/// Evaluate a Blender `ColorRamp` at `t` in `[0, 1]`.
pub(super) fn evaluate(band: &ColorRamp, t: f32) -> [f32; 4] {
    if band.stops.is_empty() {
        return [0.0, 0.0, 0.0, 1.0];
    }
    let stops = sorted_stops(band);
    eval(
        &stops,
        band.interpolation,
        band.hue_interpolation,
        band.color_mode,
        t.clamp(0.0, 1.0),
    )
}

/// Pre-sorted ColorRamp evaluator for vectorized field evaluation (zero per-element allocation).
#[derive(Clone, Debug)]
pub(in crate::blend_bridge) struct PreparedRamp {
    stops: Vec<Stop>,
    interpolation: u8,
    hue_interpolation: u8,
    color_mode: u8,
}

impl PreparedRamp {
    pub(in crate::blend_bridge) fn new(band: &ColorRamp) -> Self {
        Self {
            stops: sorted_stops(band),
            interpolation: band.interpolation,
            hue_interpolation: band.hue_interpolation,
            color_mode: band.color_mode,
        }
    }

    pub(in crate::blend_bridge) fn eval(&self, x: f32) -> [f32; 4] {
        if self.stops.is_empty() {
            return [0.0, 0.0, 0.0, 1.0];
        }
        eval(
            &self.stops,
            self.interpolation,
            self.hue_interpolation,
            self.color_mode,
            x,
        )
    }
}

pub(super) fn ramp(scene: &mut Scene, band: &ColorRamp) -> Result<Value> {
    ensure!(!band.stops.is_empty(), "empty color ramp");
    let stops = sorted_stops(band);
    let mut bytes = Vec::with_capacity(257 * 16);
    for i in 0..=256 {
        let x = i as f32 / 256.0f32;
        let eval = eval(
            &stops,
            band.interpolation,
            band.hue_interpolation,
            band.color_mode,
            x,
        );
        for v in eval {
            let v = if v == 0.0 { 0.0 } else { v };
            bytes.extend_from_slice(&v.to_le_bytes());
        }
    }
    Ok(Value::Array(scene.resources.raw(8, bytes)?))
}

#[cfg(test)]
mod tests {
    use super::*;
    use ba_blend::material::RampStop;

    fn band(interp: u8, hue: u8, mode: u8, stops: &[(f32, [f32; 4])]) -> ColorRamp {
        ColorRamp {
            old: 0,
            name: "Ramp".into(),
            storage_old: 0,
            interpolation: interp,
            hue_interpolation: hue,
            color_mode: mode,
            active: 0,
            stops: stops
                .iter()
                .map(|&(position, color)| RampStop {
                    position,
                    pos: position,
                    color,
                })
                .collect(),
        }
    }

    fn sample(band: &ColorRamp, x: f32) -> [f32; 4] {
        let stops = sorted_stops(band);
        eval(
            &stops,
            band.interpolation,
            band.hue_interpolation,
            band.color_mode,
            x,
        )
    }

    fn close(actual: [f32; 4], expected: [f32; 4]) {
        for i in 0..4 {
            assert!(
                (actual[i] - expected[i]).abs() < 1e-5,
                "channel {i}: {actual:?} != {expected:?}"
            );
        }
    }

    #[test]
    fn lut_interpolation_respects_color_mode_and_constant() {
        let rgb_constant = band(INTERP_CONSTANT, HUE_NEAR, BLEND_RGB, &[]);
        assert!(!interpolate(&rgb_constant));
        for ipotype in [INTERP_LINEAR, INTERP_EASE, INTERP_B_SPLINE, INTERP_CARDINAL] {
            assert!(interpolate(&band(ipotype, HUE_NEAR, BLEND_RGB, &[])));
        }
        // CPU stop evaluation and GPU table filtering are separate.
        for mode in [BLEND_HSV, BLEND_HSL] {
            for ipotype in [
                INTERP_LINEAR,
                INTERP_EASE,
                INTERP_B_SPLINE,
                INTERP_CARDINAL,
                INTERP_CONSTANT,
            ] {
                assert_eq!(
                    interpolate(&band(ipotype, HUE_NEAR, mode, &[])),
                    ipotype != INTERP_CONSTANT
                );
            }
        }
    }

    #[test]
    fn far_hue_makes_a_full_turn_for_identical_stops() {
        let red = [1.0, 0.0, 0.0, 1.0];
        let far = band(INTERP_LINEAR, HUE_FAR, BLEND_HSV, &[(0.0, red), (1.0, red)]);
        close(sample(&far, 0.5), [0.0, 1.0, 1.0, 1.0]);
    }

    #[test]
    fn linear_rgb_sorts_stops_and_interpolates_alpha() {
        let b = band(
            INTERP_LINEAR,
            HUE_NEAR,
            BLEND_RGB,
            &[(1.0, [0.0, 0.0, 1.0, 0.5]), (0.0, [1.0, 0.0, 0.0, 1.0])],
        );
        close(sample(&b, 0.25), [0.75, 0.0, 0.25, 0.875]);
        close(sample(&b, -1.0), [1.0, 0.0, 0.0, 1.0]);
        close(sample(&b, 2.0), [0.0, 0.0, 1.0, 0.5]);
    }

    #[test]
    fn ease_uses_smoothstep() {
        let b = band(
            INTERP_EASE,
            HUE_NEAR,
            BLEND_RGB,
            &[(0.0, [0.0; 4]), (1.0, [1.0, 1.0, 1.0, 1.0])],
        );
        let c = sample(&b, 0.25);
        assert!((c[0] - 0.15625).abs() < 1e-5);
        assert!((c[1] - 0.15625).abs() < 1e-5);
        assert!((c[2] - 0.15625).abs() < 1e-5);
    }

    #[test]
    fn constant_holds_left_stop_until_next_position() {
        let b = band(
            INTERP_CONSTANT,
            HUE_NEAR,
            BLEND_RGB,
            &[(0.25, [1.0, 0.0, 0.0, 1.0]), (0.75, [0.0, 0.0, 1.0, 1.0])],
        );
        close(sample(&b, 0.1), [1.0, 0.0, 0.0, 1.0]);
        close(sample(&b, 0.25), [1.0, 0.0, 0.0, 1.0]);
        close(sample(&b, 0.5), [1.0, 0.0, 0.0, 1.0]);
        close(sample(&b, 0.74), [1.0, 0.0, 0.0, 1.0]);
        close(sample(&b, 0.75), [0.0, 0.0, 1.0, 1.0]);
        close(sample(&b, 0.9), [0.0, 0.0, 1.0, 1.0]);
    }

    #[test]
    fn hsv_near_and_far_hue_paths() {
        let red = [1.0, 0.0, 0.0, 1.0];
        let blue = [0.0, 0.0, 1.0, 1.0];
        let near = band(
            INTERP_LINEAR,
            HUE_NEAR,
            BLEND_HSV,
            &[(0.0, red), (1.0, blue)],
        );
        close(sample(&near, 0.5), [1.0, 0.0, 1.0, 1.0]);
        let far = band(
            INTERP_LINEAR,
            HUE_FAR,
            BLEND_HSV,
            &[(0.0, red), (1.0, blue)],
        );
        close(sample(&far, 0.5), [0.0, 1.0, 0.0, 1.0]);
    }

    #[test]
    fn hsl_cw_and_ccw_hue_paths() {
        let red = [1.0, 0.0, 0.0, 1.0];
        let blue = [0.0, 0.0, 1.0, 1.0];
        let cw = band(INTERP_LINEAR, HUE_CW, BLEND_HSL, &[(0.0, red), (1.0, blue)]);
        close(sample(&cw, 0.5), [0.0, 1.0, 0.0, 1.0]);
        let ccw = band(
            INTERP_LINEAR,
            HUE_CCW,
            BLEND_HSL,
            &[(0.0, red), (1.0, blue)],
        );
        close(sample(&ccw, 0.5), [1.0, 0.0, 1.0, 1.0]);
    }

    #[test]
    fn hsv_ignores_nonlinear_stop_interpolation_like_blender() {
        let b = band(
            INTERP_CONSTANT,
            HUE_NEAR,
            BLEND_HSV,
            &[(0.0, [1.0, 0.0, 0.0, 1.0]), (1.0, [0.0, 1.0, 0.0, 1.0])],
        );
        close(sample(&b, 0.5), [1.0, 1.0, 0.0, 1.0]);
    }

    #[test]
    fn bspline_uses_four_stop_basis() {
        let b = band(
            INTERP_B_SPLINE,
            HUE_NEAR,
            BLEND_RGB,
            &[
                (0.0, [0.0, 0.0, 0.0, 1.0]),
                (0.5, [1.0, 0.0, 0.0, 1.0]),
                (1.0, [0.0, 0.0, 1.0, 1.0]),
            ],
        );
        let c = sample(&b, 0.25);
        assert!((c[0] - 23.0 / 48.0).abs() < 1e-5, "{c:?}");
        assert!(c[1].abs() < 1e-5, "{c:?}");
        assert!((c[2] - 1.0 / 48.0).abs() < 1e-5, "{c:?}");
        assert!((c[3] - 1.0).abs() < 1e-5, "{c:?}");
    }

    #[test]
    fn cardinal_weights_and_channel_clamp() {
        let b = band(
            INTERP_CARDINAL,
            HUE_NEAR,
            BLEND_RGB,
            &[
                (0.0, [0.0, 0.0, 0.0, 1.0]),
                (0.5, [1.0, 0.0, 0.0, 1.0]),
                (1.0, [0.0, 0.0, 1.0, 1.0]),
            ],
        );
        let c = sample(&b, 0.25);
        assert!((c[0] - 0.58875).abs() < 1e-5, "{c:?}");
        assert!(c[1].abs() < 1e-5, "{c:?}");
        assert!(c[2].abs() < 1e-5, "{c:?}");
        assert!((c[3] - 1.0).abs() < 1e-5, "{c:?}");
    }

    #[test]
    fn single_stop_and_duplicate_positions() {
        let one = band(
            INTERP_B_SPLINE,
            HUE_NEAR,
            BLEND_RGB,
            &[(0.3, [0.2, 0.4, 0.6, 0.8])],
        );
        close(sample(&one, 0.0), [0.2, 0.4, 0.6, 0.8]);
        close(sample(&one, 1.0), [0.2, 0.4, 0.6, 0.8]);

        let dup = band(
            INTERP_LINEAR,
            HUE_NEAR,
            BLEND_RGB,
            &[
                (0.0, [1.0, 0.0, 0.0, 1.0]),
                (0.5, [0.0, 1.0, 0.0, 1.0]),
                (0.5, [0.0, 0.0, 1.0, 1.0]),
                (1.0, [1.0, 1.0, 1.0, 1.0]),
            ],
        );
        close(sample(&dup, 0.5), [0.0, 0.0, 1.0, 1.0]);
    }
}
