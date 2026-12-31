//! Pure-CPU linear-light glare/bloom post-process on `RenderOutput` matching
//! Blender 5.3's `CompositorNodeGlare` (`BLOOM` and `FOG_GLOW`, `LOW`/`MEDIUM`/
//! `HIGH` quality, unbounded mip-pyramid radius scaling with image resolution),
//! applied in scene-referred linear space BEFORE the scene's OCIO `DisplayView`
//! transform so AgX, Filmic, Khronos PBR Neutral, ACES, looks, exposure,
//! gamma, curves, and white balance are preserved.
use ba_core::dom::render::RenderOutput;
use ba_imaging::view::DisplayView;
use ba_core::engine_abi::{CommandError, ErrorCode};
use serde_json::Value;
use std::cell::Cell;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum GlareType {
    Bloom,
    FogGlow,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Quality {
    Low,
    Medium,
    High,
}

#[derive(Clone, Copy, Debug)]
struct Settings {
    glare_type: GlareType,
    quality: Quality,
    threshold: f32,
    strength: f32,
    size: f32,
}

thread_local! {
    static ACTIVE: Cell<Option<Settings>> = const { Cell::new(None) };
}

pub(super) struct Bloom(Option<Settings>);

impl Drop for Bloom {
    fn drop(&mut self) {
        ACTIVE.with(|slot| slot.set(self.0));
    }
}

impl Bloom {
    pub(super) fn apply(params: &Value) -> Result<Option<Self>, CommandError> {
        let settings = match params.get("bloom") {
            None | Some(Value::Null) | Some(Value::Bool(false)) => return Ok(None),
            Some(Value::Bool(true)) => Settings {
                glare_type: GlareType::Bloom,
                quality: Quality::High,
                threshold: 1.0,
                strength: 0.35,
                size: 7.0,
            },
            Some(Value::Object(opts)) => {
                let num = |key: &str, default: f64| -> Result<f32, CommandError> {
                    match opts.get(key) {
                        None | Some(Value::Null) => Ok(default as f32),
                        Some(v) => v
                            .as_f64()
                            .filter(|n| n.is_finite())
                            .map(|n| n as f32)
                            .ok_or_else(|| {
                                CommandError::new(
                                    ErrorCode::ValidationError,
                                    format!("bloom.{key} must be a finite number"),
                                )
                            }),
                    }
                };
                let glare_type = match opts.get("glare_type") {
                    None | Some(Value::Null) => GlareType::Bloom,
                    Some(Value::String(s)) => match s.as_str() {
                        "BLOOM" | "Bloom" => GlareType::Bloom,
                        "FOG_GLOW" | "Fog Glow" => GlareType::FogGlow,
                        other => {
                            return Err(CommandError::new(
                                ErrorCode::ValidationError,
                                format!(
                                    "bloom.glare_type '{other}' must be one of: BLOOM, FOG_GLOW"
                                ),
                            ));
                        }
                    },
                    Some(_) => {
                        return Err(CommandError::new(
                            ErrorCode::ValidationError,
                            "bloom.glare_type must be a string (BLOOM or FOG_GLOW)",
                        ));
                    }
                };
                let quality = match opts.get("quality") {
                    None | Some(Value::Null) => Quality::High,
                    Some(Value::String(s)) => match s.as_str() {
                        "HIGH" | "High" => Quality::High,
                        "MEDIUM" | "Medium" => Quality::Medium,
                        "LOW" | "Low" => Quality::Low,
                        other => {
                            return Err(CommandError::new(
                                ErrorCode::ValidationError,
                                format!(
                                    "bloom.quality '{other}' must be one of: LOW, MEDIUM, HIGH"
                                ),
                            ));
                        }
                    },
                    Some(_) => {
                        return Err(CommandError::new(
                            ErrorCode::ValidationError,
                            "bloom.quality must be a string (LOW, MEDIUM, or HIGH)",
                        ));
                    }
                };
                Settings {
                    glare_type,
                    quality,
                    threshold: num("threshold", 1.0)?.max(0.0),
                    strength: num("strength", 0.35)?.clamp(0.0, 10.0),
                    size: num("size", 7.0)?.clamp(1.0, 9.0),
                }
            }
            Some(_) => {
                return Err(CommandError::new(
                    ErrorCode::ValidationError,
                    "bloom must be a boolean or an options object",
                ));
            }
        };
        let prev = ACTIVE.with(|slot| slot.replace(Some(settings)));
        Ok(Some(Self(prev)))
    }
}

pub(super) fn is_active() -> bool {
    ACTIVE.with(|slot| slot.get().is_some())
}

fn srgb_to_linear(u: u8) -> f32 {
    let s = f32::from(u) / 255.0;
    if s <= 0.04045 {
        s / 12.92
    } else {
        ((s + 0.055) / 1.055).powf(2.4)
    }
}

fn f32_to_u8(v: f32) -> u8 {
    if v.is_nan() {
        0
    } else {
        (v.clamp(0.0, 1.0) * 255.0).round() as u8
    }
}

/// Bilinear sample with edge clamping.
fn sample_bilinear(buf: &[[f32; 3]], w: usize, h: usize, u: f32, v: f32) -> [f32; 3] {
    let fx = (u * w as f32 - 0.5).clamp(0.0, (w - 1) as f32);
    let fy = (v * h as f32 - 0.5).clamp(0.0, (h - 1) as f32);
    let x0 = fx.floor() as usize;
    let y0 = fy.floor() as usize;
    let x1 = (x0 + 1).min(w - 1);
    let y1 = (y0 + 1).min(h - 1);
    let tx = fx - x0 as f32;
    let ty = fy - y0 as f32;
    let p00 = buf[y0 * w + x0];
    let p10 = buf[y0 * w + x1];
    let p01 = buf[y1 * w + x0];
    let p11 = buf[y1 * w + x1];
    let w00 = (1.0 - tx) * (1.0 - ty);
    let w10 = tx * (1.0 - ty);
    let w01 = (1.0 - tx) * ty;
    let w11 = tx * ty;
    [
        p00[0] * w00 + p10[0] * w10 + p01[0] * w01 + p11[0] * w11,
        p00[1] * w00 + p10[1] * w10 + p01[1] * w01 + p11[1] * w11,
        p00[2] * w00 + p10[2] * w10 + p01[2] * w01 + p11[2] * w11,
    ]
}

/// 13-tap Jimenez / Blender Bloom downsample filter (2x reduction per level).
fn downsample_2x(src: &[[f32; 3]], sw: usize, sh: usize) -> (Vec<[f32; 3]>, usize, usize) {
    let dw = (sw / 2).max(1);
    let dh = (sh / 2).max(1);
    let mut dst = vec![[0.0_f32; 3]; dw * dh];
    let inv_w = 1.0 / sw as f32;
    let inv_h = 1.0 / sh as f32;
    for y in 0..dh {
        let v = (y as f32 + 0.5) / dh as f32;
        for x in 0..dw {
            let u = (x as f32 + 0.5) / dw as f32;
            let a = sample_bilinear(src, sw, sh, u - 2.0 * inv_w, v - 2.0 * inv_h);
            let b = sample_bilinear(src, sw, sh, u, v - 2.0 * inv_h);
            let c = sample_bilinear(src, sw, sh, u + 2.0 * inv_w, v - 2.0 * inv_h);
            let d = sample_bilinear(src, sw, sh, u - 2.0 * inv_w, v);
            let e = sample_bilinear(src, sw, sh, u, v);
            let f = sample_bilinear(src, sw, sh, u + 2.0 * inv_w, v);
            let g = sample_bilinear(src, sw, sh, u - 2.0 * inv_w, v + 2.0 * inv_h);
            let h = sample_bilinear(src, sw, sh, u, v + 2.0 * inv_h);
            let i = sample_bilinear(src, sw, sh, u + 2.0 * inv_w, v + 2.0 * inv_h);
            let j = sample_bilinear(src, sw, sh, u - inv_w, v - inv_h);
            let k = sample_bilinear(src, sw, sh, u + inv_w, v - inv_h);
            let l = sample_bilinear(src, sw, sh, u - inv_w, v + inv_h);
            let m = sample_bilinear(src, sw, sh, u + inv_w, v + inv_h);
            let mut acc = [0.0_f32; 3];
            for ch in 0..3 {
                acc[ch] = e[ch] * 0.125
                    + (a[ch] + c[ch] + g[ch] + i[ch]) * 0.03125
                    + (b[ch] + d[ch] + f[ch] + h[ch]) * 0.0625
                    + (j[ch] + k[ch] + l[ch] + m[ch]) * 0.125;
            }
            dst[y * dw + x] = acc;
        }
    }
    (dst, dw, dh)
}

/// 3x3 tent upsample filter (Blender Bloom / Dual-Kawase upsample step).
fn upsample_tent(
    src: &[[f32; 3]],
    sw: usize,
    sh: usize,
    dw: usize,
    dh: usize,
    radius: f32,
) -> Vec<[f32; 3]> {
    let mut dst = vec![[0.0_f32; 3]; dw * dh];
    let dx = radius / sw as f32;
    let dy = radius / sh as f32;
    for y in 0..dh {
        let v = (y as f32 + 0.5) / dh as f32;
        for x in 0..dw {
            let u = (x as f32 + 0.5) / dw as f32;
            let s00 = sample_bilinear(src, sw, sh, u - dx, v - dy);
            let s10 = sample_bilinear(src, sw, sh, u, v - dy);
            let s20 = sample_bilinear(src, sw, sh, u + dx, v - dy);
            let s01 = sample_bilinear(src, sw, sh, u - dx, v);
            let s11 = sample_bilinear(src, sw, sh, u, v);
            let s21 = sample_bilinear(src, sw, sh, u + dx, v);
            let s02 = sample_bilinear(src, sw, sh, u - dx, v + dy);
            let s12 = sample_bilinear(src, sw, sh, u, v + dy);
            let s22 = sample_bilinear(src, sw, sh, u + dx, v + dy);
            let mut acc = [0.0_f32; 3];
            for ch in 0..3 {
                acc[ch] = (s00[ch]
                    + s20[ch]
                    + s02[ch]
                    + s22[ch]
                    + (s10[ch] + s01[ch] + s21[ch] + s12[ch]) * 2.0
                    + s11[ch] * 4.0)
                    / 16.0;
            }
            dst[y * dw + x] = acc;
        }
    }
    dst
}

fn resample(src: &[[f32; 3]], sw: usize, sh: usize, dw: usize, dh: usize) -> Vec<[f32; 3]> {
    if sw == dw && sh == dh {
        return src.to_vec();
    }
    let mut dst = vec![[0.0_f32; 3]; dw * dh];
    for y in 0..dh {
        let v = (y as f32 + 0.5) / dh as f32;
        for x in 0..dw {
            let u = (x as f32 + 0.5) / dw as f32;
            dst[y * dw + x] = sample_bilinear(src, sw, sh, u, v);
        }
    }
    dst
}

/// Apply linear-light glare/bloom to `out`, then re-tonemap `out.rgba` using
/// the scene's OCIO `DisplayView` so color management (AgX/Filmic/Khronos/ACES,
/// look, exposure, gamma, curves, white balance) is preserved.
pub(super) fn process(out: &mut RenderOutput, display_view: &DisplayView) {
    let Some(settings) = ACTIVE.with(Cell::get) else {
        return;
    };
    process_with_settings(out, settings, display_view);
}

fn process_with_settings(out: &mut RenderOutput, settings: Settings, display_view: &DisplayView) {
    if settings.strength <= 0.0 || out.width == 0 || out.height == 0 {
        return;
    }
    let w = out.width as usize;
    let h = out.height as usize;
    let count = w.saturating_mul(h);
    if out.rgba.len() != count.saturating_mul(4) {
        return;
    }
    let has_linear = out.linear.len() == count;
    let mut base_rgb: Vec<[f32; 3]> = Vec::with_capacity(count);
    let mut bright: Vec<[f32; 3]> = Vec::with_capacity(count);
    let soft_knee = match settings.glare_type {
        GlareType::Bloom => settings.threshold * 0.1,
        GlareType::FogGlow => settings.threshold * 0.25,
    };
    for i in 0..count {
        let rgb = if has_linear {
            let p = out.linear[i];
            [p[0].max(0.0), p[1].max(0.0), p[2].max(0.0)]
        } else {
            let px = &out.rgba[i * 4..i * 4 + 4];
            [
                srgb_to_linear(px[0]),
                srgb_to_linear(px[1]),
                srgb_to_linear(px[2]),
            ]
        };
        base_rgb.push(rgb);
        let peak = rgb[0].max(rgb[1]).max(rgb[2]);
        if peak <= 1e-6 {
            bright.push([0.0; 3]);
            continue;
        }
        let excess = if soft_knee > 1e-6 {
            let rq = (peak - settings.threshold + soft_knee).clamp(0.0, 2.0 * soft_knee);
            let soft = (rq * rq) / (4.0 * soft_knee);
            soft.max(peak - settings.threshold)
        } else {
            (peak - settings.threshold).max(0.0)
        };
        if excess > 0.0 {
            let scale = excess / peak;
            bright.push([rgb[0] * scale, rgb[1] * scale, rgb[2] * scale]);
        } else {
            bright.push([0.0; 3]);
        }
    }

    // Quality scales the working buffer resolution as in Blender's CompositorNodeGlare:
    // HIGH = full res, MEDIUM = 1/2 res, LOW = 1/4 res.
    let quality_div = match settings.quality {
        Quality::High => 1usize,
        Quality::Medium => 2,
        Quality::Low => 4,
    };
    let (mut work, ww, wh) = if quality_div == 1 || w < quality_div || h < quality_div {
        (bright, w, h)
    } else {
        let mut cur = bright;
        let (mut cw, mut ch) = (w, h);
        let steps = if quality_div == 2 { 1 } else { 2 };
        for _ in 0..steps {
            let (next, nw, nh) = downsample_2x(&cur, cw, ch);
            cur = next;
            cw = nw;
            ch = nh;
        }
        (cur, cw, ch)
    };

    // Unbounded mip-pyramid depth scaled naturally with image resolution and `size` (1..=9).
    // Blender 5.3 maps size 6..9 -> 0.25..1.0 of max mip depth (size 7 = 0.5).
    let max_dim = ww.max(wh).max(2);
    let max_levels = (max_dim as f32).log2().floor().max(1.0) as usize;
    let size_fraction = if settings.size >= 6.0 {
        ((settings.size - 5.0) / 4.0).clamp(0.25, 1.0)
    } else {
        (0.05 + (settings.size - 1.0) * 0.04).clamp(0.05, 0.25)
    };
    let extra_fog = matches!(settings.glare_type, GlareType::FogGlow);
    let target_levels = ((max_levels as f32 * size_fraction).round() as usize
        + usize::from(extra_fog))
    .clamp(1, max_levels);

    let mut pyramid: Vec<(Vec<[f32; 3]>, usize, usize)> = Vec::with_capacity(target_levels + 1);
    pyramid.push((std::mem::take(&mut work), ww, wh));
    for _ in 0..target_levels {
        let (ref prev, pw, ph) = *pyramid.last().unwrap();
        if pw <= 1 && ph <= 1 {
            break;
        }
        pyramid.push(downsample_2x(prev, pw, ph));
    }

    // Upsample & accumulate from coarsest mip back to working base.
    // BLOOM uses Blender's balanced exponential pyramid (1.0 radius, uniform octave mix);
    // FOG_GLOW uses a broader optical veil (wider tent radius and stronger low-frequency octaves).
    let (tent_radius, coarse_bias, base_mix) = match settings.glare_type {
        GlareType::Bloom => (1.0_f32, 0.85_f32, 0.35_f32),
        GlareType::FogGlow => (1.6_f32, 1.25_f32, 0.15_f32),
    };
    let depth = pyramid.len();
    let mut accum = pyramid[depth - 1].0.clone();
    let (mut aw, mut ah) = (pyramid[depth - 1].1, pyramid[depth - 1].2);
    for level in (0..depth - 1).rev() {
        let (ref target, tw, th) = pyramid[level];
        let up = upsample_tent(&accum, aw, ah, tw, th, tent_radius);
        let fine_weight = if level == 0 { base_mix } else { 1.0 };
        let mut merged = Vec::with_capacity(tw * th);
        for i in 0..tw * th {
            merged.push([
                target[i][0] * fine_weight + up[i][0] * coarse_bias,
                target[i][1] * fine_weight + up[i][1] * coarse_bias,
                target[i][2] * fine_weight + up[i][2] * coarse_bias,
            ]);
        }
        accum = merged;
        aw = tw;
        ah = th;
    }

    // Normalize pyramid energy so strength=0.35 produces realistic optical bloom independent of depth.
    let norm = 1.0 / (1.0 + (depth.saturating_sub(1) as f32) * 0.55);
    let glare = if aw == w && ah == h {
        accum
    } else {
        resample(&accum, aw, ah, w, h)
    };

    // Add glare in scene-referred linear light.
    let mut linear_flat: Vec<f32> = Vec::with_capacity(count * 4);
    for i in 0..count {
        let alpha = if has_linear {
            out.linear[i][3]
        } else {
            f32::from(out.rgba[i * 4 + 3]) / 255.0
        };
        let added = [
            base_rgb[i][0] + glare[i][0] * settings.strength * norm,
            base_rgb[i][1] + glare[i][1] * settings.strength * norm,
            base_rgb[i][2] + glare[i][2] * settings.strength * norm,
        ];
        if has_linear {
            out.linear[i][0] = added[0];
            out.linear[i][1] = added[1];
            out.linear[i][2] = added[2];
        }
        linear_flat.extend_from_slice(&[added[0], added[1], added[2], alpha]);
    }

    // Apply the scene's OCIO DisplayView (AgX / Filmic / Khronos PBR Neutral /
    // ACES 1.3 / ACES 2.0 / False Color / Standard / Raw + look + exposure +
    // gamma + curves + white balance) to produce color-managed display RGBA8.
    display_view.apply_rgba(&mut linear_flat, has_linear);
    for (i, px) in linear_flat.as_chunks::<4>().0.iter().enumerate() {
        out.rgba[i * 4] = f32_to_u8(px[0]);
        out.rgba[i * 4 + 1] = f32_to_u8(px[1]);
        out.rgba[i * 4 + 2] = f32_to_u8(px[2]);
        out.rgba[i * 4 + 3] = f32_to_u8(px[3]);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_frame(w: u32, h: u32, hotspot: [f32; 3], bg: [f32; 3]) -> RenderOutput {
        let count = (w * h) as usize;
        let mut linear = vec![[bg[0], bg[1], bg[2], 1.0]; count];
        let cx = (w / 2) as usize;
        let cy = (h / 2) as usize;
        for y in cy.saturating_sub(2)..=(cy + 2).min(h as usize - 1) {
            for x in cx.saturating_sub(2)..=(cx + 2).min(w as usize - 1) {
                linear[y * w as usize + x] = [hotspot[0], hotspot[1], hotspot[2], 1.0];
            }
        }
        RenderOutput {
            width: w,
            height: h,
            rgba: vec![0; count * 4],
            depth: Vec::new(),
            linear,
            frame: 1,
            revision: 1,
            samples: 1,
            render_ms: 0.0,
            elapsed_ms: 0.0,
            engine: "CYCLES".to_owned(),
            preview_backend: None,
        }
    }

    #[test]
    fn bloom_preserves_agx_view_transform_and_look() {
        let agx_punchy = DisplayView::new("AgX", "AgX - Punchy", 0.0, 1.0).unwrap();
        let standard = DisplayView::new("Standard", "None", 0.0, 1.0).unwrap();
        let settings = Settings {
            glare_type: GlareType::Bloom,
            quality: Quality::High,
            threshold: 1.0,
            strength: 0.35,
            size: 7.0,
        };
        let mut out_agx = test_frame(64, 64, [20.0, 20.0, 20.0], [0.18, 0.18, 0.18]);
        let mut out_std = out_agx.clone();
        process_with_settings(&mut out_agx, settings, &agx_punchy);
        process_with_settings(&mut out_std, settings, &standard);

        // Background corner pixel (0, 0) must reflect AgX - Punchy (~0.35 = 89)
        // rather than raw sRGB Standard (~0.46 = 118)!
        let corner_agx = out_agx.rgba[0];
        let corner_std = out_std.rgba[0];
        assert!(
            corner_std > corner_agx + 15,
            "AgX - Punchy corner ({corner_agx}) must differ from raw sRGB Standard ({corner_std})"
        );
        // Linear buffer itself was modified in scene-referred space around the hotspot.
        assert!(out_agx.linear[32 * 64 + 38][0] > 0.25);
    }

    #[test]
    fn fog_glow_and_quality_and_large_radius_are_honored() {
        let standard = DisplayView::new("Standard", "None", 0.0, 1.0).unwrap();
        let mut bloom = test_frame(256, 256, [50.0, 50.0, 50.0], [0.0, 0.0, 0.0]);
        let mut fog = bloom.clone();
        let mut low_q = bloom.clone();

        process_with_settings(
            &mut bloom,
            Settings {
                glare_type: GlareType::Bloom,
                quality: Quality::High,
                threshold: 1.0,
                strength: 0.5,
                size: 9.0,
            },
            &standard,
        );
        process_with_settings(
            &mut fog,
            Settings {
                glare_type: GlareType::FogGlow,
                quality: Quality::High,
                threshold: 1.0,
                strength: 0.5,
                size: 9.0,
            },
            &standard,
        );
        process_with_settings(
            &mut low_q,
            Settings {
                glare_type: GlareType::Bloom,
                quality: Quality::Low,
                threshold: 1.0,
                strength: 0.5,
                size: 9.0,
            },
            &standard,
        );

        // Far from center (dx = 48px, beyond the old 32px sigma cap): bloom still glows!
        let far_idx = 128 * 256 + (128 + 48);
        assert!(
            bloom.linear[far_idx][0] > 1e-4,
            "size=9 on 256x256 must spread past 48px without <=32px cap: {}",
            bloom.linear[far_idx][0]
        );
        // FOG_GLOW spreads wider/veiler than BLOOM at far offsets.
        assert!(
            fog.linear[far_idx][0] > bloom.linear[far_idx][0] * 1.15,
            "FOG_GLOW ({}) should produce wider veil than BLOOM ({})",
            fog.linear[far_idx][0],
            bloom.linear[far_idx][0]
        );
        // LOW quality differs from HIGH quality near the core.
        assert_ne!(bloom.linear[128 * 256 + 132], low_q.linear[128 * 256 + 132]);
    }

    #[test]
    fn bloom_apply_validates_glare_type_and_quality() {
        assert!(Bloom::apply(&serde_json::json!({"bloom": {"glare_type": "FOG_GLOW", "quality": "LOW"}})).is_ok());
        assert!(Bloom::apply(&serde_json::json!({"bloom": {"glare_type": "STREAKS"}})).is_err());
        assert!(Bloom::apply(&serde_json::json!({"bloom": {"quality": "ULTRA"}})).is_err());
    }
}
