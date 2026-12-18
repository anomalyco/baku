//! Pictures of a comparison and of data passes, as 8-bit display RGB.

use super::{Frame, Space, Tile, encode, finite, luma};
use image::{Rgb, RgbImage};
use rayon::prelude::*;

fn byte(v: f32) -> u8 {
    (v.clamp(0., 1.) * 255.).round() as u8
}

/// The display value of one sample of `frame`.
fn shown(frame: &Frame, p: [f32; 3]) -> [f32; 3] {
    if !finite(p) {
        return [1., 0., 1.];
    }
    match frame.space {
        Space::Display => p.map(|v| v.clamp(0., 1.)),
        Space::Linear => p.map(encode),
    }
}

const RAMP: [[f32; 3]; 6] = [
    [0., 0., 0.],
    [0.16, 0.04, 0.42],
    [0.55, 0.13, 0.48],
    [0.90, 0.28, 0.28],
    [0.99, 0.62, 0.10],
    [0.99, 1., 0.72],
];

fn ramp(t: f32) -> [u8; 3] {
    let t = t.clamp(0., 1.) * (RAMP.len() - 1) as f32;
    let i = (t as usize).min(RAMP.len() - 2);
    let f = t - i as f32;
    [0, 1, 2].map(|c| byte(RAMP[i][c] + (RAMP[i + 1][c] - RAMP[i][c]) * f))
}

/// Full-frame error picture: mean absolute channel difference times `gain`
/// on a black to pale-yellow ramp. Pixels outside `roi` are grey, non-finite ones magenta.
pub fn heatmap(actual: &Frame, reference: &Frame, roi: Option<&[bool]>, gain: f32) -> RgbImage {
    let w = actual.width as usize;
    let mut out = RgbImage::new(actual.width, actual.height);
    out.par_chunks_mut(w * 3).enumerate().for_each(|(y, row)| {
        for (x, px) in row.as_chunks_mut::<3>().0.iter_mut().enumerate() {
            let i = y * w + x;
            let (p, q) = (actual.rgb[i], reference.rgb[i]);
            *px = if !finite(p) || !finite(q) {
                [255, 0, 255]
            } else if roi.is_some_and(|m| !m[i]) {
                [40, 40, 40]
            } else {
                let (p, q) = (shown(actual, p), shown(reference, q));
                ramp(gain * (0..3).map(|c| (p[c] - q[c]).abs()).sum::<f32>() / 3.)
            };
        }
    });
    out
}

/// One row per tile: actual, reference and their absolute difference times
/// `gain`, side by side. Small tiles are enlarged by whole factors.
pub fn crop_sheet(actual: &Frame, reference: &Frame, tiles: &[Tile], gain: f32) -> RgbImage {
    const GAP: u32 = 4;
    let scale = |t: &Tile| (192 / t.w.max(t.h).max(1)).clamp(1, 4);
    let width = tiles.iter().map(|t| 3 * t.w * scale(t) + 2 * GAP).max();
    let height: u32 = tiles.iter().map(|t| t.h * scale(t) + GAP).sum();
    let mut out = RgbImage::from_pixel(
        width.unwrap_or(1),
        height.saturating_sub(GAP).max(1),
        Rgb([24, 24, 24]),
    );
    let stride = actual.width as usize;
    let mut top = 0;
    for t in tiles {
        let s = scale(t);
        for y in 0..t.h * s {
            for x in 0..t.w * s {
                let i = (t.y + y / s) as usize * stride + (t.x + x / s) as usize;
                let (p, q) = (
                    shown(actual, actual.rgb[i]),
                    shown(reference, reference.rgb[i]),
                );
                let d = [0, 1, 2].map(|c| gain * (p[c] - q[c]).abs());
                for (panel, v) in [p, q, d].into_iter().enumerate() {
                    let left = panel as u32 * (t.w * s + GAP);
                    out.put_pixel(left + x, top + y, Rgb(v.map(byte)));
                }
            }
        }
        top += t.h * s + GAP;
    }
    out
}

/// How a data pass becomes a picture.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Preview {
    /// Scene-linear colour through the sRGB transfer, clamped.
    Color,
    /// Unbounded light, scaled so its 98th luma percentile sits at 0.8 before the transfer.
    Light,
    /// A unit vector mapped from -1..1 to 0..1 per axis.
    Normal,
    /// A 0..1 value as grey, unchanged, so a pixel reads back as value*255.
    Scalar,
    /// Distance: nearest white, farthest finite grey, sky black.
    Depth,
    /// One stable colour per integer; zero is black.
    Id,
}

/// Depth at or beyond this is sky: Cycles writes 1e10 where a ray hits nothing.
const SKY: f32 = 1e9;

pub fn preview(frame: &Frame, kind: Preview) -> RgbImage {
    let (mut near, mut far) = (f32::INFINITY, 0f32);
    if kind == Preview::Depth {
        for p in &frame.rgb {
            if p[0].is_finite() && p[0] < SKY {
                near = near.min(p[0]);
                far = far.max(p[0]);
            }
        }
    }
    let span = (far - near).max(1e-6);
    let mut exposure = 1.;
    if kind == Preview::Light {
        let mut lumas: Vec<f32> = frame
            .rgb
            .iter()
            .filter(|p| finite(**p))
            .map(|p| luma(*p))
            .collect();
        if !lumas.is_empty() {
            let rank = (lumas.len() * 98 / 100).min(lumas.len() - 1);
            let bright = *lumas.select_nth_unstable_by(rank, f32::total_cmp).1;
            if bright > 1e-6 {
                exposure = 0.8 / bright;
            }
        }
    }
    let mut out = RgbImage::new(frame.width, frame.height);
    let w = frame.width as usize;
    out.par_chunks_mut(w * 3).enumerate().for_each(|(y, row)| {
        for (x, px) in row.as_chunks_mut::<3>().0.iter_mut().enumerate() {
            let p = frame.rgb[y * w + x];
            *px = if !finite(p) {
                [255, 0, 255]
            } else {
                match kind {
                    Preview::Color => p.map(|v| byte(encode(v))),
                    Preview::Light => p.map(|v| byte(encode(v * exposure))),
                    Preview::Normal => p.map(|v| byte(v * 0.5 + 0.5)),
                    Preview::Scalar => [byte(luma(p)); 3],
                    Preview::Depth if p[0] >= SKY => [0; 3],
                    Preview::Depth => [byte(1. - 0.85 * (p[0] - near) / span); 3],
                    Preview::Id => {
                        let id = p[0].round() as i64;
                        if id == 0 {
                            [0; 3]
                        } else {
                            // Golden-ratio hue steps keep neighbouring ids apart.
                            let hue = (id as f32 * 0.618_034).fract().abs() * 6.;
                            let f = hue.fract();
                            let (a, b) = (1. - f, f);
                            let rgb = match hue as u32 {
                                0 => [1., b, 0.],
                                1 => [a, 1., 0.],
                                2 => [0., 1., b],
                                3 => [0., a, 1.],
                                4 => [b, 0., 1.],
                                _ => [1., 0., a],
                            };
                            rgb.map(|v| byte(0.25 + 0.75 * v))
                        }
                    }
                }
            };
        }
    });
    out
}
