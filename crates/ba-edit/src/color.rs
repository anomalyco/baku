//! Display-referred sRGB plates to delivery YUV 4:2:0, and the inverse for QA.
//! [`to_yuv`] reads an RGB8 image as sRGB (BT.709 primaries, sRGB transfer, D65)
//! and writes planar 4:2:0 with no padding: 8-bit with the BT.709 matrix, or
//! 10-bit BT.2020 NCL PQ when `hdr` is set. [`to_rgb`] is the inverse. PQ places
//! sRGB white at [`SDR_WHITE_NITS`]; chroma is a 2x2 box filter in the encoded domain.
//!
//! SDR keeps the codes of the picture and is tagged with the sRGB transfer.
//! Browsers, FFmpeg and most players show SDR codes as they are, whatever the
//! tag. Apple players convert by the tag: they brighten BT.709, not sRGB. The
//! BT.709 camera curve is undone by none of them, so it never belongs here.

use anyhow::{Result, anyhow, bail};
use image::RgbImage;
use std::sync::OnceLock;

const KR_709: f32 = 0.2126;
const KB_709: f32 = 0.0722;
const KG_709: f32 = 1.0 - KR_709 - KB_709;
const KR_2020: f32 = 0.2627;
const KB_2020: f32 = 0.0593;
const KG_2020: f32 = 1.0 - KR_2020 - KB_2020;
const CB_SDR: f32 = 224.0 / (2.0 * (1.0 - KB_709));
const CR_SDR: f32 = 224.0 / (2.0 * (1.0 - KR_709));
const CB_HDR: f32 = 896.0 / (2.0 * (1.0 - KB_2020));
const CR_HDR: f32 = 896.0 / (2.0 * (1.0 - KR_2020));

const M_709_TO_2020: [[f32; 3]; 3] = [
    [0.627_404, 0.329_282, 0.043_313_6],
    [0.069_097, 0.919_540_4, 0.011_362_6],
    [0.016_391_6, 0.088_013_2, 0.895_595_2],
];

const M_2020_TO_709: [[f32; 3]; 3] = [
    [1.660_491, -0.587_641_1, -0.072_849_9],
    [-0.124_550_5, 1.132_899_9, -0.008_349_4],
    [-0.018_150_8, -0.100_578_9, 1.118_729_7],
];

pub const SDR_WHITE_NITS: f32 = 203.0;
const TABLE: usize = 4096;
const SRGB_TABLE: usize = 8192;

/// Encode a display-referred sRGB plate to limited-range planar 4:2:0.
pub fn to_yuv(image: &image::RgbImage, hdr: bool) -> Result<[Vec<u8>; 3]> {
    let (w, h) = (image.width() as usize, image.height() as usize);
    check_size(w, h)?;
    let rgb = image.as_raw();
    Ok(if hdr {
        encode_pq(w, h, rgb)
    } else {
        encode_sdr(w, h, rgb)
    })
}

/// Encode a display-referred sRGB plate to 10-bit limited-range planar 4:2:2, BT.709 matrix
/// (`yuv422p10le`), used by ProRes 422 HQ encoding.
pub fn to_yuv422p10(image: &image::RgbImage) -> Result<[Vec<u8>; 3]> {
    let (w, h) = (image.width() as usize, image.height() as usize);
    if w == 0 || h == 0 {
        bail!("empty frame: {w}x{h}");
    }
    if !w.is_multiple_of(2) {
        bail!("4:2:2 needs even width, got {w}x{h}");
    }
    let l = LUTS.get_or_init(Luts::new);
    let rgb = image.as_raw();
    let cw = w / 2;
    let cb_scale = 896.0 / (2.0 * (1.0 - KB_709));
    let cr_scale = 896.0 / (2.0 * (1.0 - KR_709));
    let mut y = vec![0u8; w * h * 2];
    let mut cb = vec![0u8; cw * h * 2];
    let mut cr = vec![0u8; cw * h * 2];
    for row in 0..h {
        for bx in 0..cw {
            let (mut sb, mut sr) = (0.0f32, 0.0f32);
            for dx in 0..2 {
                let col = bx * 2 + dx;
                let p = (row * w + col) * 3;
                let r = l.unit[rgb[p] as usize];
                let g = l.unit[rgb[p + 1] as usize];
                let b = l.unit[rgb[p + 2] as usize];
                let yy = KR_709 * r + KG_709 * g + KB_709 * b;
                put10(&mut y, row * w + col, q10(64.0 + 876.0 * yy, 64.0, 940.0));
                sb += b - yy;
                sr += r - yy;
            }
            let i = row * cw + bx;
            put10(&mut cb, i, q10(512.0 + 0.5 * cb_scale * sb, 64.0, 960.0));
            put10(&mut cr, i, q10(512.0 + 0.5 * cr_scale * sr, 64.0, 960.0));
        }
    }
    Ok([y, cb, cr])
}

/// Decode planar 4:2:0 back to a display-referred sRGB plate; `size` is `[w, h]`.
pub fn to_rgb(size: [u32; 2], planes: [&[u8]; 3], hdr: bool) -> Result<RgbImage> {
    let (w, h) = (size[0] as usize, size[1] as usize);
    check_size(w, h)?;
    let (cw, ch) = (w / 2, h / 2);
    let bytes = if hdr { 2 } else { 1 };
    let want = [w * h * bytes, cw * ch * bytes, cw * ch * bytes];
    for (i, plane) in planes.iter().enumerate() {
        if plane.len() != want[i] {
            bail!(
                "plane {i} holds {} bytes, expected {}",
                plane.len(),
                want[i]
            );
        }
    }
    let out = if hdr {
        decode_pq(w, h, &planes)
    } else {
        decode_sdr(w, h, &planes)
    };
    RgbImage::from_raw(size[0], size[1], out).ok_or_else(|| anyhow!("RGB buffer size mismatch"))
}

fn check_size(w: usize, h: usize) -> Result<()> {
    if w == 0 || h == 0 {
        bail!("empty frame: {w}x{h}");
    }
    if !w.is_multiple_of(2) || !h.is_multiple_of(2) {
        bail!("4:2:0 needs even dimensions, got {w}x{h}");
    }
    Ok(())
}

fn encode_sdr(w: usize, h: usize, rgb: &[u8]) -> [Vec<u8>; 3] {
    let l = LUTS.get_or_init(Luts::new);
    let (cw, ch) = (w / 2, h / 2);
    let (mut y, mut cb, mut cr) = (vec![0u8; w * h], vec![0u8; cw * ch], vec![0u8; cw * ch]);
    // Four 2x2 cells at a time. Keep both the BT.709 rounding and
    // the top-left, top-right, bottom-left, bottom-right reduction
    // order; reassociating the chroma sum can change a code value.
    use wide::f32x4 as V;
    // A runtime splat here calls memset_pattern16 inside the
    // pixel loop on Apple Silicon. Keep coefficients in registers.
    macro_rules! v {
        ($x:expr) => {
            const { V::splat($x) }
        };
    }
    let quantize = |v: V| (v + v!(0.5)).fast_trunc_int().to_array().map(|i| i as u8);
    let table = &l.unit;
    for by in 0..ch {
        let row = by * 2 * w;
        let (top, bottom) = y[row..row + 2 * w].split_at_mut(w);
        for bx in (0..cw / 4 * 4).step_by(4) {
            let mut sb = V::ZERO;
            let mut sr = V::ZERO;
            for (dy, out) in [&mut *top, &mut *bottom].into_iter().enumerate() {
                let start = 3 * (row + dy * w + 2 * bx);
                let cells = rgb[start..start + 24].as_chunks::<6>().0;
                let mut codes = [[0; 4]; 2];
                for (dx, code) in codes.iter_mut().enumerate() {
                    let load = |c: usize| {
                        V::from_array(std::array::from_fn(|i| {
                            table[cells[i][dx * 3 + c] as usize]
                        }))
                    };
                    let (r, g, b) = (load(0), load(1), load(2));
                    let yy = v!(KR_709) * r + v!(KG_709) * g + v!(KB_709) * b;
                    *code = quantize(v!(16.) + v!(219.) * yy);
                    sr += r - yy;
                    sb += b - yy;
                }
                let packed: [u8; 8] = std::array::from_fn(|i| codes[i % 2][i / 2]);
                out[2 * bx..2 * bx + 8].copy_from_slice(&packed);
            }
            let i = by * cw + bx;
            cb[i..i + 4].copy_from_slice(&quantize(v!(128.) + v!(0.25 * CB_SDR) * sb));
            cr[i..i + 4].copy_from_slice(&quantize(v!(128.) + v!(0.25 * CR_SDR) * sr));
        }
        for bx in cw / 4 * 4..cw {
            let (mut sb, mut sr) = (0.0f32, 0.0f32);
            for (dy, dx) in [(0, 0), (0, 1), (1, 0), (1, 1)] {
                let (row, col) = (by * 2 + dy, bx * 2 + dx);
                let p = (row * w + col) * 3;
                let r = l.unit[rgb[p] as usize];
                let g = l.unit[rgb[p + 1] as usize];
                let b = l.unit[rgb[p + 2] as usize];
                let yy = KR_709 * r + KG_709 * g + KB_709 * b;
                y[row * w + col] = q8(16.0 + 219.0 * yy, 16.0, 235.0);
                sb += b - yy;
                sr += r - yy;
            }
            let i = by * cw + bx;
            cb[i] = q8(128.0 + 0.25 * CB_SDR * sb, 16.0, 240.0);
            cr[i] = q8(128.0 + 0.25 * CR_SDR * sr, 16.0, 240.0);
        }
    }
    [y, cb, cr]
}

fn encode_pq(w: usize, h: usize, rgb: &[u8]) -> [Vec<u8>; 3] {
    let l = LUTS.get_or_init(Luts::new);
    let m = &M_709_TO_2020;
    let (cw, ch) = (w / 2, h / 2);
    let (mut y, mut cb, mut cr) = (
        vec![0u8; w * h * 2],
        vec![0u8; cw * ch * 2],
        vec![0u8; cw * ch * 2],
    );
    for by in 0..ch {
        for bx in 0..cw {
            let (mut sb, mut sr) = (0.0f32, 0.0f32);
            for (dy, dx) in [(0, 0), (0, 1), (1, 0), (1, 1)] {
                let (row, col) = (by * 2 + dy, bx * 2 + dx);
                let p = (row * w + col) * 3;
                let r = l.srgb_lin[rgb[p] as usize];
                let g = l.srgb_lin[rgb[p + 1] as usize];
                let b = l.srgb_lin[rgb[p + 2] as usize];
                let pr = pq_signal(&l.pq_sig, m[0][0] * r + m[0][1] * g + m[0][2] * b);
                let pg = pq_signal(&l.pq_sig, m[1][0] * r + m[1][1] * g + m[1][2] * b);
                let pb = pq_signal(&l.pq_sig, m[2][0] * r + m[2][1] * g + m[2][2] * b);
                let yy = KR_2020 * pr + KG_2020 * pg + KB_2020 * pb;
                put10(&mut y, row * w + col, q10(64.0 + 876.0 * yy, 64.0, 940.0));
                sb += pb - yy;
                sr += pr - yy;
            }
            let i = by * cw + bx;
            put10(&mut cb, i, q10(512.0 + 0.25 * CB_HDR * sb, 64.0, 960.0));
            put10(&mut cr, i, q10(512.0 + 0.25 * CR_HDR * sr, 64.0, 960.0));
        }
    }
    [y, cb, cr]
}

fn decode_sdr(w: usize, h: usize, p: &[&[u8]; 3]) -> Vec<u8> {
    let cw = w / 2;
    let mut out = vec![0u8; w * h * 3];
    for row in 0..h {
        let crow = (row / 2) * cw;
        for col in 0..w {
            let yy = ((p[0][row * w + col] as f32 - 16.0) * (1.0 / 219.0)).clamp(0.0, 1.0);
            let cb = (p[1][crow + col / 2] as f32 - 128.0) * (1.0 / 224.0);
            let cr = (p[2][crow + col / 2] as f32 - 128.0) * (1.0 / 224.0);
            let r = (yy + 2.0 * (1.0 - KR_709) * cr).clamp(0.0, 1.0);
            let b = (yy + 2.0 * (1.0 - KB_709) * cb).clamp(0.0, 1.0);
            let g = (yy - KR_709 * r - KB_709 * b) / KG_709;
            let i = (row * w + col) * 3;
            for (out, v) in out[i..i + 3].iter_mut().zip([r, g, b]) {
                *out = q8(255.0 * v, 0.0, 255.0);
            }
        }
    }
    out
}

fn decode_pq(w: usize, h: usize, p: &[&[u8]; 3]) -> Vec<u8> {
    let l = LUTS.get_or_init(Luts::new);
    let m = &M_2020_TO_709;
    let cw = w / 2;
    let mut out = vec![0u8; w * h * 3];
    for row in 0..h {
        let crow = (row / 2) * cw;
        for col in 0..w {
            let yc = get10(p[0], row * w + col) as f32;
            let cb = (get10(p[1], crow + col / 2) as f32 - 512.0) * (1.0 / 896.0);
            let cr = (get10(p[2], crow + col / 2) as f32 - 512.0) * (1.0 / 896.0);
            let yy = ((yc - 64.0) * (1.0 / 876.0)).clamp(0.0, 1.0);
            let pr = (yy + 2.0 * (1.0 - KR_2020) * cr).clamp(0.0, 1.0);
            let pb = (yy + 2.0 * (1.0 - KB_2020) * cb).clamp(0.0, 1.0);
            let pg = (yy - KR_2020 * pr - KB_2020 * pb) / KG_2020;
            let (r, g, b) = (
                lut_f(&l.pq_lin, pr),
                lut_f(&l.pq_lin, pg),
                lut_f(&l.pq_lin, pb),
            );
            let i = (row * w + col) * 3;
            out[i] = lut_u8(&l.srgb_code, m[0][0] * r + m[0][1] * g + m[0][2] * b);
            out[i + 1] = lut_u8(&l.srgb_code, m[1][0] * r + m[1][1] * g + m[1][2] * b);
            out[i + 2] = lut_u8(&l.srgb_code, m[2][0] * r + m[2][1] * g + m[2][2] * b);
        }
    }
    out
}

#[inline]
fn q8(v: f32, lo: f32, hi: f32) -> u8 {
    (v.clamp(lo, hi) + 0.5) as u8
}
#[inline]
fn q10(v: f32, lo: f32, hi: f32) -> u16 {
    (v.clamp(lo, hi) + 0.5) as u16
}
#[inline]
fn put10(p: &mut [u8], i: usize, v: u16) {
    p[2 * i] = v as u8;
    p[2 * i + 1] = (v >> 8) as u8;
}
#[inline]
fn get10(p: &[u8], i: usize) -> u16 {
    p[2 * i] as u16 | (((p[2 * i + 1] as u16) << 8) & 0x3ff)
}
#[inline]
fn lut_f(t: &[f32], v: f32) -> f32 {
    t[(v.clamp(0.0, 1.0) * (t.len() - 1) as f32).round() as usize]
}
#[inline]
fn lut_u8(t: &[u8], v: f32) -> u8 {
    t[(v.clamp(0.0, 1.0) * (t.len() - 1) as f32).round() as usize]
}
fn pq_signal(t: &[f32], v: f32) -> f32 {
    if v <= 0.0 {
        0.0
    } else {
        t[(v.min(1.0).sqrt() * (t.len() - 1) as f32).round() as usize]
    }
}

struct Luts {
    unit: [f32; 256],
    srgb_lin: [f32; 256],
    pq_sig: [f32; TABLE],
    pq_lin: [f32; TABLE],
    srgb_code: [u8; SRGB_TABLE],
}

static LUTS: OnceLock<Luts> = OnceLock::new();

fn table<const N: usize>(f: impl Fn(f64) -> f64) -> [f32; N] {
    std::array::from_fn(|i| f(i as f64 / (N - 1) as f64) as f32)
}

impl Luts {
    fn new() -> Self {
        let srgb_lin: [f32; 256] = std::array::from_fn(|i| srgb_eotf(i as u8) as f32);
        let pq_sig = table::<TABLE>(|t| pq_st2084(t * t * SDR_WHITE_NITS as f64));
        let pq_lin = table::<TABLE>(|t| pq_eotf(t) / SDR_WHITE_NITS as f64);
        let mut srgb_code = [0u8; SRGB_TABLE];
        for (i, code) in srgb_code.iter_mut().enumerate() {
            *code = (255.0 * srgb_oetf(i as f64 / (SRGB_TABLE - 1) as f64)).round() as u8;
        }
        // Pin exact decode values so an 8-bit plate keeps its own codes.
        for (code, lin) in srgb_lin.iter().enumerate() {
            let i = (lin * (SRGB_TABLE - 1) as f32).round() as usize;
            srgb_code[i.min(SRGB_TABLE - 1)] = code as u8;
        }
        Self {
            unit: std::array::from_fn(|i| i as f32 / 255.0),
            srgb_lin,
            pq_sig,
            pq_lin,
            srgb_code,
        }
    }
}

pub(crate) fn srgb_eotf(code: u8) -> f64 {
    let v = code as f64 / 255.0;
    if v <= 0.040_45 {
        v / 12.92
    } else {
        ((v + 0.055) / 1.055).powf(2.4)
    }
}

fn srgb_oetf(lin: f64) -> f64 {
    if lin <= 0.003_130_8 {
        12.92 * lin
    } else {
        1.055 * lin.powf(1.0 / 2.4) - 0.055
    }
}

const M1: f64 = 2610.0 / 16384.0;
const M2: f64 = 2523.0 / 4096.0 * 128.0;
const C1: f64 = 3424.0 / 4096.0;
const C2: f64 = 2413.0 / 4096.0 * 32.0;
const C3: f64 = 2392.0 / 4096.0 * 32.0;

fn pq_st2084(nits: f64) -> f64 {
    let x = (nits / 10000.0).max(0.0).powf(M1);
    ((C1 + C2 * x) / (1.0 + C3 * x)).powf(M2)
}

fn pq_eotf(sig: f64) -> f64 {
    let e = sig.clamp(0.0, 1.0).powf(1.0 / M2);
    let (num, den) = ((e - C1).max(0.0), C2 - C3 * e);
    if den <= 0.0 {
        10000.0
    } else {
        10000.0 * (num / den).powf(1.0 / M1)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::Rgb;

    fn flat(w: u32, h: u32, c: [u8; 3]) -> RgbImage {
        RgbImage::from_pixel(w, h, Rgb(c))
    }

    fn cells() -> RgbImage {
        let c: [u8; 36] = [
            0, 0, 0, 255, 255, 255, 128, 128, 128, 255, 0, 0, 0, 255, 0, 0, 0, 255, 255, 255, 0, 0,
            255, 255, 255, 0, 255, 203, 102, 51, 17, 34, 51, 240, 240, 240,
        ];
        let row: Vec<u8> = c
            .as_chunks::<3>()
            .0
            .iter()
            .flat_map(|p| [p[0], p[1], p[2], p[0], p[1], p[2]])
            .collect();
        RgbImage::from_raw(row.len() as u32 / 3, 4, row.repeat(4)).unwrap()
    }

    fn worst(a: &RgbImage, b: &RgbImage) -> i32 {
        a.pixels()
            .zip(b.pixels())
            .flat_map(|(a, b)| (0..3usize).map(move |c| (a.0[c] as i32 - b.0[c] as i32).abs()))
            .max()
            .unwrap_or(0)
    }

    #[test]
    fn sdr_vector_cells_match_scalar_tail() {
        let mut state = 7_u32;
        let img = RgbImage::from_fn(34, 128, |_, _| {
            image::Rgb(std::array::from_fn(|_| {
                state = state.wrapping_mul(1664525).wrapping_add(1013904223);
                (state >> 24) as u8
            }))
        });
        let [y, cb, cr] = to_yuv(&img, false).unwrap();
        for j in 0..64 {
            for i in 0..17 {
                let cell = RgbImage::from_fn(2, 2, |x, z| *img.get_pixel(2 * i + x, 2 * j + z));
                let [a, b, c] = to_yuv(&cell, false).unwrap();
                let k = (j * 17 + i) as usize;
                let p = (j * 68 + i * 2) as usize;
                assert_eq!(a, [y[p], y[p + 1], y[p + 34], y[p + 35]]);
                assert_eq!((b[0], c[0]), (cb[k], cr[k]));
            }
        }
    }

    #[test]
    fn levels_are_limited_range() {
        let p = to_yuv(&flat(2, 2, [0, 0, 0]), false).unwrap();
        assert_eq!((p[0][0], p[1][0], p[2][0]), (16, 128, 128));
        let p = to_yuv(&flat(2, 2, [255, 255, 255]), false).unwrap();
        assert_eq!((p[0][0], p[1][0]), (235, 128));
        let p = to_yuv(&flat(2, 2, [128, 128, 128]), false).unwrap();
        assert_eq!(p[0][0], 126);
        let p = to_yuv(&flat(2, 2, [255, 0, 0]), false).unwrap();
        assert_eq!(p[2][0], 240);
        assert!((100..=106).contains(&p[1][0]));
        let p = to_yuv(&flat(2, 2, [0, 0, 255]), false).unwrap();
        assert_eq!(p[1][0], 240);
        for (nits, want) in [
            (0.0, 0.0),
            (100.0, 0.5081),
            (1000.0, 0.7518),
            (10000.0, 1.0),
        ] {
            assert!((pq_st2084(nits) - want).abs() < 5e-4);
        }
        let white = pq_signal(&LUTS.get_or_init(Luts::new).pq_sig, 1.0);
        assert!((white - pq_st2084(SDR_WHITE_NITS as f64) as f32).abs() < 1e-3);
        let p = to_yuv(&flat(2, 2, [0, 0, 0]), true).unwrap();
        assert_eq!(
            (get10(&p[0], 0), get10(&p[1], 0), get10(&p[2], 0)),
            (64, 512, 512)
        );
        let p = to_yuv(&flat(2, 2, [255, 255, 255]), true).unwrap();
        let y = get10(&p[0], 0);
        assert!((570..=576).contains(&y), "SDR white Y code {y}");
        assert_eq!((get10(&p[1], 0), get10(&p[2], 0)), (512, 512));
        let p = to_yuv(&flat(4, 4, [128, 128, 128]), true).unwrap();
        assert_eq!((get10(&p[1], 0), get10(&p[2], 0)), (512, 512));
    }

    #[test]
    fn chroma_is_a_two_by_two_box_filter() {
        let mut img = RgbImage::new(2, 2);
        for x in 0..2 {
            img.put_pixel(x, 0, Rgb([255, 0, 0]));
            img.put_pixel(x, 1, Rgb([0, 0, 255]));
        }
        let p = to_yuv(&img, false).unwrap();
        let cb = p[1][0];
        assert!((160..=182).contains(&cb), "mixed Cb {cb}");
        assert_ne!(p[0][0], p[0][2]);
    }

    #[test]
    fn roundtrip_of_constant_cells() {
        let img = cells();
        let size = [img.width(), img.height()];
        let p = to_yuv(&img, false).unwrap();
        let back = to_rgb(size, [&p[0], &p[1], &p[2]], false).unwrap();
        assert!(worst(&img, &back) <= 4);
        let p = to_yuv(&img, true).unwrap();
        let back = to_rgb(size, [&p[0], &p[1], &p[2]], true).unwrap();
        assert!(worst(&img, &back) <= 16);
        let lin = img
            .pixels()
            .zip(back.pixels())
            .flat_map(|(a, b)| {
                (0..3usize).map(move |c| (srgb_eotf(a.0[c]) - srgb_eotf(b.0[c])).abs())
            })
            .fold(0.0f64, f64::max);
        assert!(lin <= 0.01, "worst HDR error {lin} of SDR white");
    }

    /// What a player shows that applies the matrix and nothing else.
    fn shown(size: [usize; 2], y: impl Fn(usize) -> f32, c: impl Fn(usize) -> [f32; 2]) -> RgbImage {
        let [w, h] = size;
        RgbImage::from_fn(w as u32, h as u32, |x, row| {
            let (y, [cb, cr]) = (y(row as usize * w + x as usize), c(row as usize * w + x as usize));
            let rgb = [y + 1.5748 * cr, y - 0.187_324 * cb - 0.468_124 * cr, y + 1.8556 * cb];
            Rgb(rgb.map(|v| (255.0 * v).round().clamp(0.0, 255.0) as u8))
        })
    }

    #[test]
    fn players_show_the_codes_of_the_picture() {
        let patches = [
            [0; 3], [16; 3], [64; 3], [128; 3], [192; 3], [235; 3], [255; 3], [196, 140, 100],
        ];
        let img = RgbImage::from_fn(patches.len() as u32 * 2, 2, |x, _| Rgb(patches[x as usize / 2]));
        let w = img.width() as usize;
        let [y, cb, cr] = to_yuv(&img, false).unwrap();
        let picture = shown(
            [w, 2],
            |i| (f32::from(y[i]) - 16.0) / 219.0,
            |i| [&cb, &cr].map(|p| (f32::from(p[i % w / 2]) - 128.0) / 224.0),
        );
        assert!(worst(&img, &picture) <= 2, "{picture:?}");
        let [y, cb, cr] = to_yuv422p10(&img).unwrap();
        let picture = shown(
            [w, 2],
            |i| (f32::from(get10(&y, i)) - 64.0) / 876.0,
            |i| [&cb, &cr].map(|p| (f32::from(get10(p, i / 2)) - 512.0) / 896.0),
        );
        assert!(worst(&img, &picture) <= 1, "{picture:?}");
    }

    #[test]
    fn sdr_grey_ramp_roundtrips_tightly() {
        let img = RgbImage::from_fn(512, 2, |x, _| Rgb([(x / 2) as u8; 3]));
        let p = to_yuv(&img, false).unwrap();
        let back = to_rgb([512, 2], [&p[0], &p[1], &p[2]], false).unwrap();
        let (w, sum) = img
            .pixels()
            .zip(back.pixels())
            .flat_map(|(a, b)| (0..3usize).map(move |c| i32::from(a[c].abs_diff(b[c]))))
            .fold((0i32, 0i32), |(w, s), d| (w.max(d), s + d));
        let mean = sum as f64 / (img.width() * img.height() * 3) as f64;
        assert!(w <= 2, "worst grey roundtrip error {w}");
        assert!(mean < 0.5, "mean grey roundtrip error {mean}");
        // The neutral axis is the accurate one in PQ too.
        let p = to_yuv(&img, true).unwrap();
        let back = to_rgb([512, 2], [&p[0], &p[1], &p[2]], true).unwrap();
        assert!(worst(&img, &back) <= 2, "worst HDR grey roundtrip error");
    }
}
