//! Matte, keying, and mask compositor nodes: Cryptomatte V2 (real MurmurHash3
//! 32-bit float-encoded IDs), ID Mask, Color Key, Chroma Key, Luminance Key,
//! Keying, Box Mask, and Ellipse Mask.

use super::color::{rgb_to_hsv, rgb_to_ycc};
use super::filter::{BlurType, blur_image, eval_dilate_erode};
use super::image::{CompValue, FloatImage, common_domain, lerp, luminance, map1, map2};
use rayon::prelude::*;

// ---------------------------------------------------------------------------
// Cryptomatte (MurmurHash3_x86_32 + Blender CryptomatteHash::float_encoded)
// ---------------------------------------------------------------------------

/// Standard `MurmurHash3_x86_32` (seed = 0) used by the Cryptomatte spec and Blender.
pub fn murmur_hash3_32(data: &[u8], seed: u32) -> u32 {
    const C1: u32 = 0xcc9e_2d51;
    const C2: u32 = 0x1b87_3593;
    let mut h1 = seed;
    let nblocks = data.len() / 4;
    for i in 0..nblocks {
        let off = i * 4;
        let mut k1 = u32::from_le_bytes([data[off], data[off + 1], data[off + 2], data[off + 3]]);
        k1 = k1.wrapping_mul(C1);
        k1 = k1.rotate_left(15);
        k1 = k1.wrapping_mul(C2);
        h1 ^= k1;
        h1 = h1.rotate_left(13);
        h1 = h1.wrapping_mul(5).wrapping_add(0xe654_6b64);
    }
    let tail = &data[nblocks * 4..];
    let mut k1 = 0u32;
    if tail.len() >= 3 {
        k1 ^= u32::from(tail[2]) << 16;
    }
    if tail.len() >= 2 {
        k1 ^= u32::from(tail[1]) << 8;
    }
    if !tail.is_empty() {
        k1 ^= u32::from(tail[0]);
        k1 = k1.wrapping_mul(C1);
        k1 = k1.rotate_left(15);
        k1 = k1.wrapping_mul(C2);
        h1 ^= k1;
    }
    h1 ^= data.len() as u32;
    h1 ^= h1 >> 16;
    h1 = h1.wrapping_mul(0x85eb_ca6b);
    h1 ^= h1 >> 13;
    h1 = h1.wrapping_mul(0xc2b2_ae35);
    h1 ^= h1 >> 16;
    h1
}

/// Convert a 32-bit Cryptomatte hash into its IEEE-754 float encoding,
/// clamping the exponent to `[1, 254]` so NaN/Inf/subnormals never occur.
#[inline]
pub fn cryptomatte_hash_to_float(hash: u32) -> f32 {
    let mantissa = hash & ((1 << 23) - 1);
    let exponent = ((hash >> 23) & 0xff).clamp(1, 254) << 23;
    let sign = (hash >> 31) << 31;
    f32::from_bits(sign | exponent | mantissa)
}

/// Hash a Cryptomatte entity name (object, material, or asset) to its encoded float.
pub fn cryptomatte_name_to_float(name: &str) -> f32 {
    cryptomatte_hash_to_float(murmur_hash3_32(name.as_bytes(), 0))
}

/// Parse a Blender `matte_id` string (comma-separated names or `<float>` tokens)
/// into encoded float bit patterns.
pub fn parse_cryptomatte_matte_id(matte_id: &str) -> Vec<u32> {
    let mut out = Vec::new();
    for raw in matte_id.split(',') {
        let tok = raw.trim();
        if tok.is_empty() {
            continue;
        }
        if let Some(inner) = tok.strip_prefix('<').and_then(|s| s.strip_suffix('>'))
            && let Ok(f) = inner.trim().parse::<f32>()
        {
            out.push(f.to_bits());
            continue;
        }
        let unquoted = tok
            .strip_prefix('"')
            .and_then(|s| s.strip_suffix('"'))
            .unwrap_or(tok);
        out.push(cryptomatte_name_to_float(unquoted).to_bits());
    }
    out
}

/// Generate a deterministic visualization color for a Cryptomatte `Pick` output.
#[inline]
fn cryptomatte_pick_color(id_float: f32) -> [f32; 4] {
    let bits = id_float.to_bits();
    if bits == 0 {
        return [0.0, 0.0, 0.0, 1.0];
    }
    let m32 = (1u64 << 32) as f32;
    let r = (bits.wrapping_shl(8)) as f32 / m32;
    let g = (bits.wrapping_shl(16)) as f32 / m32;
    [id_float, r, g, 1.0]
}

/// Evaluate Cryptomatte (V2 or legacy) across a list of rank-pair RGBA passes
/// (`[id0, cov0, id1, cov1]`). Returns `(Image, Matte, Pick)`.
pub fn eval_cryptomatte(
    img: &CompValue,
    layers: &[&FloatImage],
    target_bits: &[u32],
    default_dims: (usize, usize),
) -> (CompValue, CompValue, CompValue) {
    let (w, h) = img
        .dims()
        .or_else(|| layers.first().map(|l| (l.width, l.height)))
        .unwrap_or(default_dims);
    if w == 0 || h == 0 || layers.is_empty() {
        return (
            CompValue::image(FloatImage::new(w, h)),
            CompValue::scalar(0.0),
            CompValue::color([0.0, 0.0, 0.0, 1.0]),
        );
    }
    let mut out_img = FloatImage::new(w, h);
    let mut out_matte = FloatImage::new(w, h);
    let mut out_pick = FloatImage::new(w, h);
    out_img
        .pixels
        .par_chunks_mut(w)
        .zip(out_matte.pixels.par_chunks_mut(w))
        .zip(out_pick.pixels.par_chunks_mut(w))
        .enumerate()
        .for_each(|(y, ((irow, mrow), prow))| {
            for x in 0..w {
                let mut cov = 0.0f32;
                for layer in layers {
                    if x >= layer.width || y >= layer.height {
                        continue;
                    }
                    let p = layer.get(x, y);
                    let id0 = p[0].to_bits();
                    let id1 = p[2].to_bits();
                    if id0 != 0 && target_bits.contains(&id0) {
                        cov += p[1];
                    }
                    if id1 != 0 && target_bits.contains(&id1) {
                        cov += p[3];
                    }
                }
                let m = cov.clamp(0.0, 1.0);
                let src = img.at(x, y, w, h);
                irow[x] = [src[0] * m, src[1] * m, src[2] * m, src[3] * m];
                mrow[x] = [m, m, m, 1.0];
                let first = layers[0];
                let pick_id = if x < first.width && y < first.height {
                    first.get(x, y)[0]
                } else {
                    0.0
                };
                prow[x] = cryptomatte_pick_color(pick_id);
            }
        });
    (
        CompValue::image(out_img),
        CompValue::image(out_matte),
        CompValue::image(out_pick),
    )
}

// ---------------------------------------------------------------------------
// ID Mask
// ---------------------------------------------------------------------------

pub fn eval_id_mask(id_val: &CompValue, index: i32, anti_alias: bool) -> CompValue {
    let target = index as f32;
    let raw = map1(id_val, |p| {
        let m = if (p[0].round() - target).abs() < 0.5 {
            1.0
        } else {
            0.0
        };
        [m, m, m, 1.0]
    });
    if !anti_alias {
        return raw;
    }
    let CompValue::Image(src) = &raw else {
        return raw;
    };
    CompValue::image(blur_image(src, 0.75, 0.75, BlurType::Gauss, false, true))
}

// ---------------------------------------------------------------------------
// Color Key, Chroma Key, Luminance Key, Keying
// ---------------------------------------------------------------------------

/// Returns `(Image, Matte)`.
pub fn eval_color_key(
    img: &CompValue,
    key: &CompValue,
    hue_tol: &CompValue,
    sat_tol: &CompValue,
    val_tol: &CompValue,
) -> (CompValue, CompValue) {
    let apply = |c: [f32; 4], k: [f32; 4], ht: f32, st: f32, vt: f32| -> f32 {
        let ch = rgb_to_hsv(c[0], c[1], c[2]);
        let kh = rgb_to_hsv(k[0], k[1], k[2]);
        let mut dh = (ch[0] - kh[0]).abs();
        if dh > 0.5 {
            dh = 1.0 - dh;
        }
        let is_key = dh < ht * 0.5 && (ch[1] - kh[1]).abs() < st && (ch[2] - kh[2]).abs() < vt;
        if is_key { 0.0 } else { c[3] }
    };
    let Some((w, h)) = common_domain(&[img, key, hue_tol, sat_tol, val_tol]) else {
        let c = img.as_single();
        let m = apply(c, key.as_single(), hue_tol.as_f32(), sat_tol.as_f32(), val_tol.as_f32());
        return (
            CompValue::color([c[0] * m, c[1] * m, c[2] * m, m]),
            CompValue::scalar(m),
        );
    };
    let mut out_i = FloatImage::new(w, h);
    let mut out_m = FloatImage::new(w, h);
    out_i
        .pixels
        .par_chunks_mut(w)
        .zip(out_m.pixels.par_chunks_mut(w))
        .enumerate()
        .for_each(|(y, (irow, mrow))| {
            for x in 0..w {
                let c = img.at(x, y, w, h);
                let m = apply(
                    c,
                    key.at(x, y, w, h),
                    hue_tol.at(x, y, w, h)[0],
                    sat_tol.at(x, y, w, h)[0],
                    val_tol.at(x, y, w, h)[0],
                );
                irow[x] = [c[0] * m, c[1] * m, c[2] * m, m];
                mrow[x] = [m, m, m, 1.0];
            }
        });
    (CompValue::image(out_i), CompValue::image(out_m))
}

/// Returns `(Image, Matte)`.
pub fn eval_chroma_key(
    img: &CompValue,
    key: &CompValue,
    minimum: f32,
    maximum: f32,
    falloff: f32,
) -> (CompValue, CompValue) {
    let min_a = minimum.max(0.0);
    let max_a = maximum.max(min_a + 1e-6);
    let matte = map2(img, key, |c, k| {
        let cy = rgb_to_ycc(c[0], c[1], c[2], 2);
        let ky = rgb_to_ycc(k[0], k[1], k[2], 2);
        let (cb, cr) = (cy[1] - 0.5, cy[2] - 0.5);
        let (kcb, kcr) = (ky[1] - 0.5, ky[2] - 0.5);
        let klen = (kcb * kcb + kcr * kcr).sqrt().max(1e-6);
        let (ca, sa) = (kcb / klen, kcr / klen);
        let x = cb * ca + cr * sa;
        let z = cr * ca - cb * sa;
        let ang = (z / x.max(1e-6)).atan().abs();
        let m = if x <= 0.0 || ang > max_a {
            c[3]
        } else if ang < min_a {
            0.0
        } else {
            let t = ((ang - min_a) / (max_a - min_a)).clamp(0.0, 1.0);
            let f = if falloff > 0.0 { t.powf(falloff) } else { t };
            c[3].min(f)
        };
        [m, m, m, 1.0]
    });
    let out = map2(img, &matte, |c, m| [c[0] * m[0], c[1] * m[0], c[2] * m[0], m[0]]);
    (out, matte)
}

/// Returns `(Image, Matte)`.
pub fn eval_luma_key(img: &CompValue, minimum: f32, maximum: f32) -> (CompValue, CompValue) {
    let matte = map1(img, |c| {
        let l = luminance(c);
        let m = if l > maximum {
            c[3]
        } else if l < minimum {
            0.0
        } else {
            let t = if (maximum - minimum).abs() > 1e-6 {
                (l - minimum) / (maximum - minimum)
            } else {
                0.0
            };
            c[3].min(t.clamp(0.0, 1.0))
        };
        [m, m, m, 1.0]
    });
    let out = map2(img, &matte, |c, m| [c[0] * m[0], c[1] * m[0], c[2] * m[0], m[0]]);
    (out, matte)
}

#[derive(Debug, Clone, Copy)]
pub struct KeyingParams {
    pub pre_blur: i32,
    pub screen_balance: f32,
    pub black_level: f32,
    pub white_level: f32,
    pub edge_size: i32,
    pub edge_tolerance: f32,
    pub post_blur: i32,
    pub dilate_size: i32,
    pub feather_size: i32,
    pub feather_falloff: i32,
    pub despill_strength: f32,
    pub despill_balance: f32,
}

/// Returns `(Image, Matte, Edges)`.
pub fn eval_keying(
    img: &CompValue,
    key: &CompValue,
    garbage: &CompValue,
    core: &CompValue,
    p: &KeyingParams,
) -> (CompValue, CompValue, CompValue) {
    let pre = if p.pre_blur > 0
        && let CompValue::Image(src) = img
    {
        CompValue::image(blur_image(
            src,
            p.pre_blur as f32,
            p.pre_blur as f32,
            BlurType::Gauss,
            false,
            true,
        ))
    } else {
        img.clone()
    };
    let bal = p.screen_balance.clamp(0.0, 1.0);
    let mut matte = map2(&pre, key, |c, k| {
        let primary = if k[0] >= k[1] && k[0] >= k[2] {
            0
        } else if k[1] >= k[2] {
            1
        } else {
            2
        };
        let (o1, o2) = ((primary + 1) % 3, (primary + 2) % 3);
        let max_o = c[o1].max(c[o2]);
        let min_o = c[o1].min(c[o2]);
        let c_diff = c[primary] - lerp(min_o, max_o, bal);
        let k_max = k[o1].max(k[o2]);
        let k_min = k[o1].min(k[o2]);
        let k_diff = (k[primary] - lerp(k_min, k_max, bal)).max(1e-5);
        let mut m = (1.0 - (c_diff / k_diff).clamp(0.0, 1.0)).clamp(0.0, 1.0);
        if p.white_level > p.black_level {
            m = ((m - p.black_level) / (p.white_level - p.black_level)).clamp(0.0, 1.0);
        }
        [m, m, m, 1.0]
    });
    // Apply garbage & core mattes.
    if !garbage.is_single() || garbage.as_f32() > 0.0 {
        matte = map2(&matte, garbage, |m, g| {
            let v = m[0].min(1.0 - g[0].clamp(0.0, 1.0));
            [v, v, v, 1.0]
        });
    }
    if !core.is_single() || core.as_f32() > 0.0 {
        matte = map2(&matte, core, |m, c| {
            let v = m[0].max(c[0].clamp(0.0, 1.0));
            [v, v, v, 1.0]
        });
    }
    if p.dilate_size != 0 {
        matte = eval_dilate_erode(&matte, p.dilate_size, 0, 0.0, 0);
    }
    if p.feather_size != 0 {
        matte = eval_dilate_erode(&matte, p.feather_size, 3, 0.0, p.feather_falloff);
    }
    if p.post_blur > 0
        && let CompValue::Image(ms) = &matte
    {
        matte = CompValue::image(blur_image(
            ms,
            p.post_blur as f32,
            p.post_blur as f32,
            BlurType::Gauss,
            false,
            true,
        ));
    }
    let edges = if p.edge_size > 0
        && let CompValue::Image(ms) = &matte
    {
        let (w, h) = (ms.width, ms.height);
        let r = p.edge_size as isize;
        let mut e = FloatImage::new(w, h);
        e.pixels.par_chunks_mut(w).enumerate().for_each(|(y, row)| {
            let yi = y as isize;
            for (x, d) in row.iter_mut().enumerate() {
                let xi = x as isize;
                let mut mn = 1.0f32;
                let mut mx = 0.0f32;
                for dy in -r..=r {
                    for dx in -r..=r {
                        let v = ms.load_extended(xi + dx, yi + dy)[0];
                        mn = mn.min(v);
                        mx = mx.max(v);
                    }
                }
                let ev = if (mx - mn) > p.edge_tolerance { 1.0 } else { 0.0 };
                *d = [ev, ev, ev, 1.0];
            }
        });
        CompValue::image(e)
    } else {
        CompValue::scalar(0.0)
    };
    let ds = p.despill_strength.clamp(0.0, 1.0);
    let db = p.despill_balance.clamp(0.0, 1.0);
    let despilled = map2(img, key, |mut c, k| {
        if ds > 0.0 {
            let primary = if k[0] >= k[1] && k[0] >= k[2] {
                0
            } else if k[1] >= k[2] {
                1
            } else {
                2
            };
            let (o1, o2) = ((primary + 1) % 3, (primary + 2) % 3);
            let avg = lerp(c[o1], c[o2], db);
            let amount = (c[primary] - avg) * ds;
            if amount > 0.0 {
                c[primary] -= amount;
            }
        }
        c
    });
    let out = map2(&despilled, &matte, |c, m| {
        let a = m[0].clamp(0.0, 1.0);
        [c[0] * a, c[1] * a, c[2] * a, a]
    });
    (out, matte, edges)
}

// ---------------------------------------------------------------------------
// Box Mask & Ellipse Mask (Blender bottom-left normalized coordinates)
// ---------------------------------------------------------------------------

#[inline]
fn combine_mask_op(op: i32, base: f32, val: f32, inside: bool) -> f32 {
    match op {
        1 => {
            // Subtract
            if inside { (base - val).clamp(0.0, 1.0) } else { base }
        }
        2 => {
            // Multiply
            if inside { base * val } else { 0.0 }
        }
        3 => {
            // Not
            if inside {
                if base > 0.0 { 0.0 } else { val }
            } else {
                base
            }
        }
        _ => {
            // Add (Blender uses max(base, val))
            if inside { base.max(val) } else { base }
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub fn eval_shape_mask(
    is_ellipse: bool,
    op: i32,
    base_mask: &CompValue,
    value: &CompValue,
    pos: [f32; 2],
    size: [f32; 2],
    rotation: f32,
    default_dims: (usize, usize),
) -> CompValue {
    let (w, h) = base_mask.dims().unwrap_or(default_dims);
    if w == 0 || h == 0 {
        return CompValue::scalar(0.0);
    }
    let wf = w as f32;
    let hf = h as f32;
    let (sa, ca) = rotation.sin_cos();
    let hx = size[0] * 0.5;
    let hy = size[1] * 0.5;
    let mut out = FloatImage::new(w, h);
    out.pixels
        .par_chunks_mut(w)
        .enumerate()
        .for_each(|(y, row)| {
            // Blender uses bottom-left pixel coordinates normalized by (w - 1, h - 1).
            let by = (h - 1 - y) as f32;
            let v = by / (hf - 1.0).max(1.0) - pos[1];
            for (x, d) in row.iter_mut().enumerate() {
                let u = x as f32 / (wf - 1.0).max(1.0) - pos[0];
                // Blender scales Y by (h / w) before rotating so rotation is aspect-correct.
                let dy = v * (hf / wf);
                let rx = u * ca + dy * sa;
                let ry = -u * sa + dy * ca;
                let inside = if is_ellipse {
                    if hx <= 0.0 || hy <= 0.0 {
                        false
                    } else {
                        let ex = rx / hx;
                        let ey = ry / hy;
                        ex * ex + ey * ey < 1.0
                    }
                } else {
                    rx.abs() < hx && ry.abs() < hy
                };
                let bm = base_mask.at(x, y, w, h)[0];
                let vm = value.at(x, y, w, h)[0];
                let res = combine_mask_op(op, bm, vm, inside);
                *d = [res, res, res, 1.0];
            }
        });
    CompValue::image(out)
}