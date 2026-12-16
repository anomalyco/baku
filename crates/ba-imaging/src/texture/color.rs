//! IEC 61966-2-1. Linear RGB throughout filtering, straight sRGB8 only at boundaries.
use glam::{Vec3, Vec4};
use std::sync::LazyLock;

fn linear(v: f64) -> f32 {
    if v <= 0.04045 {
        (v / 12.92) as f32
    } else {
        ((v + 0.055) / 1.055).powf(2.4) as f32
    }
}

struct Transfer {
    values: [f32; 256],
    // Linear-light boundaries at half-code steps. A 12-bit table gives a
    // lower bound; even at black the next candidate is at most one code away.
    split: [f32; 256],
    lower: [u8; 4097],
}
static LUT: LazyLock<Transfer> = LazyLock::new(|| {
    let split = std::array::from_fn(|i| linear((i as f64 + 0.5) / 255.));
    Transfer {
        values: std::array::from_fn(|i| linear(i as f64 / 255.)),
        lower: std::array::from_fn(|i| split.partition_point(|&v| v <= i as f32 / 4096.) as u8),
        split,
    }
});

#[inline]
pub(super) fn rgb(p: &[u8]) -> Vec3 {
    let t = &LUT.values;
    Vec3::new(t[p[0] as usize], t[p[1] as usize], t[p[2] as usize])
}
#[inline]
pub(super) fn premul(p: &[u8]) -> Vec4 {
    rgb(p).extend(1.) * (p[3] as f32 / 255.)
}
#[inline]
pub(super) fn encode(c: Vec3) -> [u8; 3] {
    let lut = &*LUT;
    c.clamp(Vec3::ZERO, Vec3::ONE).to_array().map(|v| {
        let code = lut.lower[(v * 4096.) as usize];
        code + u8::from(v >= lut.split[code as usize])
    })
}
pub(super) fn straight(c: Vec4) -> [u8; 4] {
    if c.w < 0.5 / 255. {
        return [0; 4];
    }
    // Cubic overshoot scales both RGB and alpha. Divide by the original
    // alpha before encode clamps linear RGB and we saturate output alpha.
    let [r, g, b] = encode(c.truncate() / c.w);
    let alpha = (c.w.min(1.) * 255.).round() as u8;
    [r, g, b, alpha]
}
