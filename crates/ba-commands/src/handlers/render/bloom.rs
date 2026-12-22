//! Pure-CPU linear-light bloom post-process on `RenderOutput`.
//!
//! Runs directly on the rendered frame buffer without mutating the scene's
//! `compositing_node_group`, `render.compositor_device` or opening a GPU device.
use ba_core::dom::render::RenderOutput;
use ba_protocol::{CommandError, ErrorCode};
use serde_json::Value;
use std::cell::Cell;

#[derive(Clone, Copy)]
struct Settings {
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
                Settings {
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

fn srgb_to_linear(u: u8) -> f32 {
    let s = f32::from(u) / 255.0;
    if s <= 0.04045 {
        s / 12.92
    } else {
        ((s + 0.055) / 1.055).powf(2.4)
    }
}

fn linear_to_srgb_u8(l: f32) -> u8 {
    let c = l.clamp(0.0, 1.0);
    let s = if c <= 0.003_130_8 {
        c * 12.92
    } else {
        1.055 * c.powf(1.0 / 2.4) - 0.055
    };
    (s.clamp(0.0, 1.0) * 255.0).round() as u8
}

pub(super) fn process(out: &mut RenderOutput) {
    let Some(settings) = ACTIVE.with(Cell::get) else {
        return;
    };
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
        if peak > settings.threshold && peak > 1e-6 {
            let scale = (peak - settings.threshold) / peak;
            bright.push([rgb[0] * scale, rgb[1] * scale, rgb[2] * scale]);
        } else {
            bright.push([0.0; 3]);
        }
    }
    let frac = ((settings.size - 5.0) / 4.0).clamp(0.15, 1.0);
    let sigma = (w.max(h) as f32 * 0.04 * frac).clamp(1.0, 32.0);
    let radius = ((sigma * 2.5).ceil() as usize).clamp(1, 64);
    let mut kernel = Vec::with_capacity(radius * 2 + 1);
    let mut ksum = 0.0_f32;
    for d in -(radius as isize)..=(radius as isize) {
        let wgt = (-(d as f32 * d as f32) / (2.0 * sigma * sigma)).exp();
        kernel.push(wgt);
        ksum += wgt;
    }
    for wgt in &mut kernel {
        *wgt /= ksum.max(1e-8);
    }
    let mut horiz = vec![[0.0_f32; 3]; count];
    for y in 0..h {
        let row = y * w;
        for x in 0..w {
            let mut acc = [0.0_f32; 3];
            for (ki, &kw) in kernel.iter().enumerate() {
                let sx = (x as isize + ki as isize - radius as isize).clamp(0, w as isize - 1) as usize;
                let src = bright[row + sx];
                acc[0] += src[0] * kw;
                acc[1] += src[1] * kw;
                acc[2] += src[2] * kw;
            }
            horiz[row + x] = acc;
        }
    }
    for y in 0..h {
        for x in 0..w {
            let mut acc = [0.0_f32; 3];
            for (ki, &kw) in kernel.iter().enumerate() {
                let sy = (y as isize + ki as isize - radius as isize).clamp(0, h as isize - 1) as usize;
                let src = horiz[sy * w + x];
                acc[0] += src[0] * kw;
                acc[1] += src[1] * kw;
                acc[2] += src[2] * kw;
            }
            let idx = y * w + x;
            let added = [
                base_rgb[idx][0] + acc[0] * settings.strength,
                base_rgb[idx][1] + acc[1] * settings.strength,
                base_rgb[idx][2] + acc[2] * settings.strength,
            ];
            if has_linear {
                out.linear[idx][0] = added[0];
                out.linear[idx][1] = added[1];
                out.linear[idx][2] = added[2];
            }
            out.rgba[idx * 4] = linear_to_srgb_u8(added[0]);
            out.rgba[idx * 4 + 1] = linear_to_srgb_u8(added[1]);
            out.rgba[idx * 4 + 2] = linear_to_srgb_u8(added[2]);
        }
    }
}