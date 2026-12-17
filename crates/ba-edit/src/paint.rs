//! Static slate cards and source-frame transitions.
use crate::Effect;
use anyhow::{Result, anyhow, ensure};
use font8x8::{BASIC_FONTS, UnicodeFonts};
use image::{Rgb, RgbImage};
use std::sync::OnceLock;

const LUT: usize = 4096;

pub fn card(
    size: [u32; 2],
    title: &str,
    ink: [u8; 3],
    background: [u8; 3],
    closed: Option<bool>,
) -> Result<RgbImage> {
    let [w, h] = size;
    ensure!(w > 0 && h > 0, "empty card {w}x{h}");
    ensure!(!title.is_empty() && title.len() <= 256, "title length");
    ensure!(
        title.bytes().all(|b| (32..=126).contains(&b)),
        "printable ASCII title"
    );
    let bytes = u64::from(w) * u64::from(h);
    ensure!(
        bytes.checked_mul(3).is_some_and(|n| n <= usize::MAX as u64),
        "card too large"
    );
    let mut img = RgbImage::from_pixel(w, h, Rgb(background));
    let count = title.chars().count() as u64;
    let pad = (w.min(h) / 12).max(2);
    let aw = w.saturating_sub(2 * pad) as u64;
    let ah = h.saturating_sub(2 * pad) as u64;
    let fits = |s: u64| count * 8 * s + (count - 1) * (s / 2) <= aw;
    let scale = (1..=ah / 8).take_while(|&s| fits(s)).last().unwrap_or(0);
    ensure!(scale > 0, "title {title:?} does not fit {w}x{h}");
    let text_w = count * 8 * scale + (count - 1) * (scale / 2);
    let s = scale as i64;
    let x0 = ((u64::from(w) - text_w) / 2) as i64;
    let y0 = ((u64::from(h) - 8 * scale) / 2) as i64;
    let mut pen = x0;
    for (i, ch) in title.chars().enumerate() {
        let glyph = BASIC_FONTS.get(ch).ok_or_else(|| anyhow!("glyph {ch:?}"))?;
        pen += if i > 0 { s / 2 } else { 0 };
        for (gy, row) in glyph.iter().enumerate() {
            for gx in 0..8 {
                if row & (1 << gx) != 0 {
                    rect(&mut img, pen + gx * s, y0 + gy as i64 * s, s, s, ink);
                }
            }
        }
        pen += 8 * s;
    }
    if let Some(closed) = closed {
        let top = h - h / 3;
        let band = (h - top) as i64;
        let ew = ((w / 24).max(3).min((w / 2).max(1))) as i64;
        let eh = ((ew / 3).max(2)).min(band);
        let depth = if closed { (eh / 3).max(1) } else { eh };
        for k in 1..=2 {
            let (cx, y) = ((w as i64 * k) / 3, top as i64 + (band - depth) / 2);
            rect(&mut img, cx - ew / 2, y, ew, depth, ink);
        }
    }
    Ok(img)
}

fn rect(img: &mut RgbImage, x: i64, y: i64, w: i64, h: i64, rgb: [u8; 3]) {
    for py in y.max(0)..(y + h).min(img.height() as i64) {
        for px in x.max(0)..(x + w).min(img.width() as i64) {
            img.put_pixel(px as u32, py as u32, Rgb(rgb));
        }
    }
}

/// Blend at `i` of `n`: exact `a` at 0 and `b` at `n - 1`.
pub fn transition(a: RgbImage, b: RgbImage, kind: Effect, i: u32, n: u32) -> Result<RgbImage> {
    ensure!(n >= 2, "transition length {n} < 2");
    ensure!(i < n, "frame {i} outside 0..{n}");
    ensure!(a.dimensions() == b.dimensions(), "frame size mismatch");
    if matches!(kind, Effect::Over) {
        return Ok(b);
    }
    if i == 0 || i == n - 1 {
        return Ok(if i == 0 { a } else { b });
    }
    let (w, h) = a.dimensions();
    let t = i as f32 / (n - 1) as f32;
    let mut out = RgbImage::new(w, h);
    match kind {
        Effect::Over => unreachable!(),
        Effect::Dissolve => blend(&mut out, &a, &b, 1.0 - t, t),
        Effect::Dip if t <= 0.5 => blend(&mut out, &a, &b, 1.0 - 2.0 * t, 0.0),
        Effect::Dip => blend(&mut out, &a, &b, 0.0, 2.0 * t - 1.0),
        Effect::Wipe => {
            let cut = (u64::from(i) * u64::from(w) / u64::from(n - 1) * 3) as usize;
            let row = w as usize * 3;
            for y in 0..h as usize {
                let (s, e) = (y * row, y * row + row);
                out.as_mut()[s..s + cut].copy_from_slice(&b.as_raw()[s..s + cut]);
                out.as_mut()[s + cut..e].copy_from_slice(&a.as_raw()[s + cut..e]);
            }
        }
    }
    Ok(out)
}

fn blend(out: &mut RgbImage, a: &RgbImage, b: &RgbImage, wa: f32, wb: f32) {
    let (dec, enc) = tables();
    let (raw, ra, rb) = (out.as_mut(), a.as_raw(), b.as_raw());
    for i in (0..raw.len()).step_by(3) {
        for c in 0..3 {
            let v = dec[ra[i + c] as usize] * wa + dec[rb[i + c] as usize] * wb;
            raw[i + c] = enc[((v * (LUT - 1) as f32).round() as usize).min(LUT - 1)];
        }
    }
}

pub(crate) fn tables() -> &'static ([f32; 256], [u8; LUT]) {
    static TABLES: OnceLock<([f32; 256], [u8; LUT])> = OnceLock::new();
    TABLES.get_or_init(|| {
        let mut dec = [0.0; 256];
        for (i, v) in dec.iter_mut().enumerate() {
            let c = i as f32 / 255.0;
            *v = if c <= 0.04045 {
                c / 12.92
            } else {
                ((c + 0.055) / 1.055).powf(2.4)
            };
        }
        let mut enc = [0; LUT];
        for (i, v) in enc.iter_mut().enumerate() {
            let l = i as f32 / (LUT - 1) as f32;
            let s = if l <= 0.0031308 {
                12.92 * l
            } else {
                1.055 * l.powf(1.0 / 2.4) - 0.055
            };
            *v = (s * 255.0).round().clamp(0.0, 255.0) as u8;
        }
        (dec, enc)
    })
}

/// PNG alpha is straight. Composite over black in linear light, not by
/// multiplying a display code by coverage (which darkens antialiased edges).
pub(crate) fn flatten(image: image::RgbaImage) -> RgbImage {
    let (dec, enc) = tables();
    RgbImage::from_fn(image.width(), image.height(), |x, y| {
        let [r, g, b, a] = image.get_pixel(x, y).0;
        let coverage = f32::from(a) / 255.0;
        Rgb([r, g, b]
            .map(|c| enc[(dec[c as usize] * coverage * (LUT - 1) as f32).round() as usize]))
    })
}

pub(crate) fn grade(image: &mut RgbImage, grade: crate::Grade) {
    if grade.exposure_milli_ev == 0 {
        return;
    }
    let scale = (grade.exposure_milli_ev as f32 / 1000.).exp2();
    let (dec, enc) = tables();
    let map = dec.map(|l| enc[((l * scale).min(1.) * (LUT - 1) as f32).round() as usize]);
    for c in image.as_mut() {
        *c = map[*c as usize];
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn transitions_hold_exact_endpoints() {
        let a = RgbImage::from_fn(4, 3, |x, y| Rgb([x as u8 * 20, y as u8 * 30, 7]));
        let b = RgbImage::from_fn(4, 3, |x, y| Rgb([250 - x as u8 * 10, 9, y as u8 * 40]));
        for kind in [Effect::Dissolve, Effect::Dip, Effect::Wipe] {
            assert_eq!(transition(a.clone(), b.clone(), kind, 0, 5).unwrap(), a);
            assert_eq!(transition(a.clone(), b.clone(), kind, 4, 5).unwrap(), b);
        }
        assert!(transition(a, b, Effect::Dip, 0, 1).is_err());
    }

    #[test]
    fn blink_only_touches_lower_third() {
        let size = [160, 90];
        let render = |c| card(size, "BAKU", [0; 3], [255; 3], c).unwrap();
        let (open, shut, blank) = (render(Some(false)), render(Some(true)), render(None));
        assert_ne!(open, shut);
        let top = (size[1] - size[1] / 3) as usize;
        for (x, y, p) in open.enumerate_pixels() {
            let changed = p != shut.get_pixel(x, y);
            assert!(!changed || p != blank.get_pixel(x, y));
            assert!(!changed || y as usize >= top);
        }
    }
}
