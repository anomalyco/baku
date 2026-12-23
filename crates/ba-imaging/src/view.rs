//! Blender 5.3's display views across its OpenColorIO displays, composed the
//! way Blender's OpenColorIO configuration composes them: view curve mapping,
//! white balance, exposure, then the look in its process space, then the view
//! transform and display encoding, then gamma.
//! See view/README.md for the tables and how they are packed.
use rayon::prelude::*;
use std::{io::Read, sync::OnceLock};

#[cfg(test)]
mod tests;

type Rgb = [f32; 3];
type Matrix = [[f64; 3]; 3];

const XYZ_TO_REC709: Matrix = [
    [3.2409699, -1.5373832, -0.4986108],
    [-0.9692436, 1.8759675, 0.0415551],
    [0.0556301, -0.2039770, 1.0569715],
];
const XYZ_TO_P3D65: Matrix = [
    [2.4934969, -0.9313836, -0.4027108],
    [-0.8294890, 1.7626641, 0.0236247],
    [0.0358458, -0.0761724, 0.9568845],
];
const XYZ_TO_EGAMUT: Matrix = [
    [1.5250528, -0.3159135, -0.1226583],
    [-0.5091526, 1.3333274, 0.1382844],
    [0.0957153, 0.0508974, 0.7879558],
];
const XYZ_TO_REC2020: Matrix = [
    [1.7166512, -0.3556708, -0.2533663],
    [-0.6666844, 1.6164812, 0.0157685],
    [0.0176399, -0.0427706, 0.9421031],
];
const AP0_TO_XYZ_D60: Matrix = [
    [0.9525523959, 0.0, 0.0000936786],
    [0.3439664498, 0.7281660966, -0.0721325464],
    [0.0, 0.0, 1.0088251844],
];
const AP1_TO_XYZ_D60: Matrix = [
    [0.6624541811, 0.1340042065, 0.1561876870],
    [0.2722287168, 0.6740817658, 0.0536895174],
    [-0.0055746495, 0.0040607335, 1.0103391003],
];
const BRADFORD: Matrix = [
    [0.8951, 0.2664, -0.1614],
    [-0.7502, 1.7135, 0.0367],
    [0.0389, -0.0685, 1.0296],
];
/// AgX Log's inset and rotation of the Rec.2020 primaries.
const AGX_INSET: Matrix = [
    [0.856627153315983, 0.0951212405381588, 0.0482516061458583],
    [0.137318972929847, 0.761241990602591, 0.101439036467562],
    [0.11189821299995, 0.0767994186031903, 0.811302368396859],
];
const AGX_LUMA: Rgb = [0.258_923_53, 0.610_498_55, 0.130_577_94];
const GRADING_LUMA: Rgb = [0.2126, 0.7152, 0.0722];
const AP1_LUMA: Rgb = [0.272_228_72, 0.674_081_77, 0.053_689_52];

/// The log2 shaper AgX Log and the AgX base table share.
const AGX_STOPS: (f32, f32) = (-12.47393, 12.526_069);
const FILMIC_STOPS: (f32, f32) = (-12.473_931, 12.526_069);
/// Filmic Log decodes as a plain log2 over this range.
const FILMIC_DECODE_STOPS: (f32, f32) = (-12.473_931, 4.026_068_8);
const FILMIC_BASE_CURVE: usize = 3;

const D60_XY: (f64, f64) = (0.32168, 0.33767);
const D65_XY: (f64, f64) = (0.3127, 0.3290);

fn xy_to_xyz(x: f64, y: f64) -> [f64; 3] {
    [x / y, 1.0, (1.0 - x - y) / y]
}

fn mat_vec(m: &Matrix, v: [f64; 3]) -> [f64; 3] {
    [
        m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
        m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
        m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2],
    ]
}

fn bradford_adapt(src_xyz: [f64; 3], dst_xyz: [f64; 3]) -> Matrix {
    let src = mat_vec(&BRADFORD, src_xyz);
    let dst = mat_vec(&BRADFORD, dst_xyz);
    let scale = [
        [dst[0] / src[0], 0.0, 0.0],
        [0.0, dst[1] / src[1], 0.0],
        [0.0, 0.0, dst[2] / src[2]],
    ];
    multiply(&inverse(&BRADFORD), &multiply(&scale, &BRADFORD))
}

fn multiply(a: &Matrix, b: &Matrix) -> Matrix {
    let mut out = [[0.; 3]; 3];
    for (row, out_row) in out.iter_mut().enumerate() {
        for (column, cell) in out_row.iter_mut().enumerate() {
            *cell = (0..3).map(|k| a[row][k] * b[k][column]).sum();
        }
    }
    out
}

fn inverse(m: &Matrix) -> Matrix {
    let cofactor = |r: usize, c: usize| {
        let (r1, r2, c1, c2) = ((r + 1) % 3, (r + 2) % 3, (c + 1) % 3, (c + 2) % 3);
        m[r1][c1] * m[r2][c2] - m[r1][c2] * m[r2][c1]
    };
    let det: f64 = (0..3).map(|c| m[0][c] * cofactor(0, c)).sum();
    let mut out = [[0.; 3]; 3];
    for (row, out_row) in out.iter_mut().enumerate() {
        for (column, cell) in out_row.iter_mut().enumerate() {
            *cell = cofactor(column, row) / det;
        }
    }
    out
}

fn transform(m: &[[f32; 3]; 3], v: Rgb) -> Rgb {
    m.map(|row| row[0] * v[0] + row[1] * v[1] + row[2] * v[2])
}

fn single(m: Matrix) -> [[f32; 3]; 3] {
    m.map(|row| row.map(|x| x as f32))
}

fn encode_log2(v: Rgb, (low, high): (f32, f32)) -> Rgb {
    v.map(|x| (x.max(f32::MIN_POSITIVE).log2() - low) / (high - low))
}

fn decode_log2(v: Rgb, (low, high): (f32, f32)) -> Rgb {
    v.map(|x| (x * (high - low) + low).exp2())
}

fn srgb_encode(v: f32) -> f32 {
    if v <= 0.003_130_8 {
        12.92 * v
    } else {
        1.055 * v.powf(1.0 / 2.4) - 0.055
    }
}

fn srgb_decode(v: f32) -> f32 {
    if v <= 0.040_45 {
        v / 12.92
    } else {
        ((v + 0.055) / 1.055).powf(2.4)
    }
}

fn gamma_encode(v: f32, gamma: f32) -> f32 {
    if v <= 0.0 { 0.0 } else { v.powf(1.0 / gamma) }
}

/// ST 2084 PQ OETF (input scaled so 1.0 = 100 nits, peak = 10000 nits).
fn pq_encode(v: f32) -> f32 {
    const M1: f32 = 2610.0 / 16384.0;
    const M2: f32 = 2523.0 / 32.0;
    const C1: f32 = 3424.0 / 4096.0;
    const C2: f32 = 2413.0 / 128.0;
    const C3: f32 = 2392.0 / 128.0;
    let y = (v.max(0.0) * 0.01).clamp(0.0, 1.0);
    let ym = y.powf(M1);
    ((C1 + C2 * ym) / (1.0 + C3 * ym)).powf(M2)
}

/// ARIB STD-B67 HLG OETF (input scaled so 1.0 = 100 nits, 1000 nit display).
fn hlg_encode(v: f32) -> f32 {
    const A: f32 = 0.178_832_77;
    const B: f32 = 0.284_668_92;
    const C: f32 = 0.559_910_7;
    let e = (v.max(0.0) / 10.0).clamp(0.0, 1.0);
    if e <= 1.0 / 12.0 {
        (3.0 * e).sqrt()
    } else {
        A * (12.0 * e - B).ln() + C
    }
}

fn unpack(data: &[u8], words: usize) -> Vec<u32> {
    let mut bytes = Vec::with_capacity(words * 4);
    flate2::read::GzDecoder::new(data)
        .read_to_end(&mut bytes)
        .expect("a bundled view table inflates");
    assert_eq!(bytes.len(), words * 4, "a bundled view table has its size");
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|word| u32::from_le_bytes(*word))
        .collect()
}

/// A 3D table over [0, 1]^3, red fastest.
struct Cube {
    size: usize,
    data: Vec<Rgb>,
}

impl Cube {
    fn load(data: &[u8], size: usize) -> Self {
        let mut previous = [0u32; 3];
        let data = unpack(data, size * size * size * 3)
            .as_chunks::<3>()
            .0
            .iter()
            .map(|deltas| {
                let mut entry = [0.; 3];
                for channel in 0..3 {
                    previous[channel] = previous[channel].wrapping_add(deltas[channel]);
                    entry[channel] = (f64::from(previous[channel] as i32) / 1e7) as f32;
                }
                entry
            })
            .collect();
        Self { size, data }
    }

    /// Tetrahedral interpolation: walk the cell along decreasing fractions.
    fn sample(&self, v: Rgb) -> Rgb {
        let last = (self.size - 1) as f32;
        let mut base = [0usize; 3];
        let mut axes = [(0f32, 0usize); 3];
        let mut stride = 1;
        for channel in 0..3 {
            let position = v[channel] * last;
            let position = if position.is_nan() {
                0.
            } else {
                position.clamp(0., last)
            };
            let cell = position.floor().min(last - 1.);
            base[channel] = cell as usize * stride;
            axes[channel] = (position - cell, stride);
            stride *= self.size;
        }
        axes.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));
        let [(a, first), (b, second), (c, third)] = axes;
        let corner = base[0] + base[1] + base[2];
        let weights = [
            (corner, 1. - a),
            (corner + first, a - b),
            (corner + first + second, b - c),
            (corner + first + second + third, c),
        ];
        let mut out = [0.; 3];
        for (index, weight) in weights {
            for (sum, value) in out.iter_mut().zip(self.data[index]) {
                *sum += value * weight;
            }
        }
        out
    }
}

struct Tables {
    rec709_to_xyz: [[f32; 3]; 3],
    xyz_to_rec709: [[f32; 3]; 3],
    xyz_to_p3d65: [[f32; 3]; 3],
    xyz_to_rec2020: [[f32; 3]; 3],
    rec709_to_egamut: [[f32; 3]; 3],
    egamut_to_rec2020: [[f32; 3]; 3],
    rec2020_to_rec709: [[f32; 3]; 3],
    rec709_to_rec2020: [[f32; 3]; 3],
    rec709_to_ap0: [[f32; 3]; 3],
    ap0_to_rec709: [[f32; 3]; 3],
    ap0_to_ap1: [[f32; 3]; 3],
    ap1_to_ap0: [[f32; 3]; 3],
    ap1_to_xyz_d65: [[f32; 3]; 3],
    inset: [[f32; 3]; 3],
    outset: [[f32; 3]; 3],
}

fn tables() -> &'static Tables {
    static TABLES: OnceLock<Tables> = OnceLock::new();
    TABLES.get_or_init(|| {
        let rec709_to_xyz = inverse(&XYZ_TO_REC709);
        let d60_to_d65 = bradford_adapt(
            xy_to_xyz(D60_XY.0, D60_XY.1),
            xy_to_xyz(D65_XY.0, D65_XY.1),
        );
        let ap0_to_xyz_d65 = multiply(&d60_to_d65, &AP0_TO_XYZ_D60);
        let ap1_to_xyz_d65 = multiply(&d60_to_d65, &AP1_TO_XYZ_D60);
        let xyz_d65_to_ap0 = inverse(&ap0_to_xyz_d65);
        let rec709_to_ap0 = multiply(&xyz_d65_to_ap0, &rec709_to_xyz);
        let ap0_to_rec709 = multiply(&XYZ_TO_REC709, &ap0_to_xyz_d65);
        let ap0_to_ap1 = multiply(&inverse(&AP1_TO_XYZ_D60), &AP0_TO_XYZ_D60);
        let ap1_to_ap0 = multiply(&inverse(&AP0_TO_XYZ_D60), &AP1_TO_XYZ_D60);
        Tables {
            rec709_to_xyz: single(rec709_to_xyz),
            xyz_to_rec709: single(XYZ_TO_REC709),
            xyz_to_p3d65: single(XYZ_TO_P3D65),
            xyz_to_rec2020: single(XYZ_TO_REC2020),
            rec709_to_egamut: single(multiply(&XYZ_TO_EGAMUT, &rec709_to_xyz)),
            egamut_to_rec2020: single(multiply(&XYZ_TO_REC2020, &inverse(&XYZ_TO_EGAMUT))),
            rec2020_to_rec709: single(multiply(&XYZ_TO_REC709, &inverse(&XYZ_TO_REC2020))),
            rec709_to_rec2020: single(multiply(&XYZ_TO_REC2020, &rec709_to_xyz)),
            rec709_to_ap0: single(rec709_to_ap0),
            ap0_to_rec709: single(ap0_to_rec709),
            ap0_to_ap1: single(ap0_to_ap1),
            ap1_to_ap0: single(ap1_to_ap0),
            ap1_to_xyz_d65: single(ap1_to_xyz_d65),
            inset: single(AGX_INSET),
            outset: single(inverse(&AGX_INSET)),
        }
    })
}

fn agx_base() -> &'static Cube {
    static CUBE: OnceLock<Cube> = OnceLock::new();
    CUBE.get_or_init(|| Cube::load(include_bytes!("view/agx_base_srgb.lut.gz"), 57))
}

fn luminance_compensation() -> &'static Cube {
    static CUBE: OnceLock<Cube> = OnceLock::new();
    CUBE.get_or_init(|| Cube::load(include_bytes!("view/luminance_compensation.lut.gz"), 37))
}

fn filmic_desaturation() -> &'static Cube {
    static CUBE: OnceLock<Cube> = OnceLock::new();
    CUBE.get_or_init(|| Cube::load(include_bytes!("view/filmic_desat.lut.gz"), 33))
}

const CURVE_LEN: usize = 4096;

/// AgX False Color 1D RGB ramp (4096 entries over [0, 1]).
fn false_color_lut() -> &'static [Rgb] {
    static LUT: OnceLock<Vec<Rgb>> = OnceLock::new();
    LUT.get_or_init(|| {
        let mut previous = [0u32; 3];
        unpack(
            include_bytes!("view/agx_false_color.lut.gz"),
            CURVE_LEN * 3,
        )
        .as_chunks::<3>()
        .0
        .iter()
        .map(|deltas| {
            let mut entry = [0.; 3];
            for channel in 0..3 {
                previous[channel] = previous[channel].wrapping_add(deltas[channel]);
                entry[channel] = (f64::from(previous[channel] as i32) / 1e7) as f32;
            }
            entry
        })
        .collect()
    })
}

fn sample_rgb_lut(lut: &[Rgb], v: f32) -> Rgb {
    let last = (lut.len() - 1) as f32;
    let position = if v.is_nan() {
        0.0
    } else {
        v.clamp(0.0, 1.0) * last
    };
    let low = (position.floor() as usize).min(lut.len() - 2);
    let frac = position - low as f32;
    let a = lut[low];
    let b = lut[low + 1];
    [
        a[0] + (b[0] - a[0]) * frac,
        a[1] + (b[1] - a[1]) * frac,
        a[2] + (b[2] - a[2]) * frac,
    ]
}

/// The seven Filmic contrast curves, lowest contrast first.
fn filmic_curves() -> &'static [Vec<f32>] {
    static CURVES: OnceLock<Vec<Vec<f32>>> = OnceLock::new();
    CURVES.get_or_init(|| {
        unpack(include_bytes!("view/filmic_contrast.lut.gz"), CURVE_LEN * 7)
            .as_chunks::<CURVE_LEN>()
            .0
            .iter()
            .map(|curve| {
                let mut previous = 0u32;
                curve
                    .iter()
                    .map(|delta| {
                        previous = previous.wrapping_add(*delta);
                        f32::from_bits(previous)
                    })
                    .collect()
            })
            .collect()
    })
}

fn curve_forward(curve: &[f32], v: f32) -> f32 {
    let last = (curve.len() - 1) as f32;
    let position = if v.is_nan() {
        0.
    } else {
        v.clamp(0., 1.) * last
    };
    let low = (position.floor() as usize).min(curve.len() - 2);
    let fraction = position - low as f32;
    curve[low] + (curve[low + 1] - curve[low]) * fraction
}

/// The input a rising curve maps to `v`; values past its ends meet its ends.
fn curve_inverse(curve: &[f32], v: f32) -> f32 {
    let last = curve.len() - 1;
    if v.is_nan() || v <= curve[0] {
        return 0.;
    }
    if v >= curve[last] {
        return 1.;
    }
    let high = curve.partition_point(|entry| *entry < v).clamp(1, last);
    let (below, above) = (curve[high - 1], curve[high]);
    let fraction = if above > below {
        (v - below) / (above - below)
    } else {
        0.
    };
    ((high - 1) as f32 + fraction) / last as f32
}

fn agx_log_encode(v: Rgb) -> Rgb {
    let t = tables();
    let shaped = encode_log2(transform(&t.rec709_to_egamut, v), AGX_STOPS);
    let compensated = decode_log2(luminance_compensation().sample(shaped), AGX_STOPS);
    let rec2020 = transform(&t.egamut_to_rec2020, compensated);
    encode_log2(transform(&t.inset, rec2020), AGX_STOPS)
}

fn agx_log_decode(v: Rgb) -> Rgb {
    let t = tables();
    let rec2020 = transform(&t.outset, decode_log2(v, AGX_STOPS));
    transform(&t.rec2020_to_rec709, rec2020)
}

fn filmic_log_encode(v: Rgb) -> Rgb {
    filmic_desaturation()
        .sample(encode_log2(v, FILMIC_STOPS))
        .map(|x| x / 0.66)
}

/// Exact Khronos PBR Neutral tone mapper (scene-linear Rec.709 -> display-linear Rec.709).
fn khronos_pbr_neutral_linear(v: Rgb) -> Rgb {
    const START_COMPRESSION: f32 = 0.8 - 0.04;
    const DESATURATION: f32 = 0.15;
    let c = v.map(|x| x.max(0.0));
    let x = c[0].min(c[1]).min(c[2]);
    let offset = if x < 0.08 { x - 6.25 * x * x } else { 0.04 };
    let mut out = [c[0] - offset, c[1] - offset, c[2] - offset];
    let peak = out[0].max(out[1]).max(out[2]);
    if peak < START_COMPRESSION {
        return out;
    }
    const D: f32 = 1.0 - START_COMPRESSION;
    let new_peak = 1.0 - D * D / (peak + D - START_COMPRESSION);
    let scale = new_peak / peak;
    out = out.map(|ch| ch * scale);
    let g = 1.0 - 1.0 / (DESATURATION * (peak - new_peak) + 1.0);
    out.map(|ch| ch * (1.0 - g) + new_peak * g)
}

/// Academy ACES 1.3 Reference Gamut Compression (LMT), scene-linear Rec.709 in & out.
fn aces_reference_gamut_compression(v: Rgb) -> Rgb {
    const THRESHOLD: [f32; 3] = [0.815, 0.803, 0.880];
    const LIMIT: [f32; 3] = [1.147, 1.264, 1.312];
    const POWER: f32 = 1.2;
    let t = tables();
    let ap0 = transform(&t.rec709_to_ap0, v);
    let ap1 = transform(&t.ap0_to_ap1, ap0);
    let ach = ap1[0].max(ap1[1]).max(ap1[2]);
    if ach == 0.0 || !ach.is_finite() {
        return v;
    }
    let abs_ach = ach.abs();
    let mut out = [0.0f32; 3];
    for i in 0..3 {
        let d = (ach - ap1[i]) / abs_ach;
        let thr = THRESHOLD[i];
        let lim = LIMIT[i];
        let cd = if d > thr {
            let s = (lim - thr) / (((lim - thr) / (1.0 - thr)).powf(POWER) - 1.0).powf(1.0 / POWER);
            let nd = (d - thr) / s;
            thr + s * (nd / (1.0 + nd.powf(POWER)).powf(1.0 / POWER))
        } else {
            d
        };
        out[i] = ach - cd * abs_ach;
    }
    let ap0_out = transform(&t.ap1_to_ap0, out);
    transform(&t.ap0_to_rec709, ap0_out)
}

fn rrt_rgb_to_saturation(rgb: Rgb) -> f32 {
    let max_c = rgb[0].max(rgb[1]).max(rgb[2]).max(1e-10);
    let min_c = rgb[0].min(rgb[1]).min(rgb[2]).max(1e-10);
    (max_c - min_c) / max_c
}

fn rrt_rgb_to_yc(rgb: Rgb) -> f32 {
    const RADIUS_WEIGHT: f32 = 1.75;
    let r = rgb[0];
    let g = rgb[1];
    let b = rgb[2];
    let chroma = (b * (b - g) + g * (g - r) + r * (r - b)).max(0.0).sqrt();
    (b + g + r + RADIUS_WEIGHT * chroma) / 3.0
}

fn sigmoid_shaper(x: f32) -> f32 {
    let t = (1.0 - (x / 2.0).abs()).max(0.0);
    let y = 1.0 + x.signum() * (1.0 - t * t);
    y / 2.0
}

fn glow_fwd(yc_in: f32, glow_gain_in: f32, glow_mid: f32) -> f32 {
    if yc_in <= 2.0 / 3.0 * glow_mid {
        glow_gain_in
    } else if yc_in >= 2.0 * glow_mid {
        0.0
    } else {
        glow_gain_in * (glow_mid / yc_in - 0.5)
    }
}

fn rgb_to_hue(rgb: Rgb) -> f32 {
    if rgb[0] == rgb[1] && rgb[1] == rgb[2] {
        return 0.0;
    }
    let mut hue = (3.0f32.sqrt() * (rgb[1] - rgb[2]))
        .atan2(2.0 * rgb[0] - rgb[1] - rgb[2])
        .to_degrees();
    if hue < 0.0 {
        hue += 360.0;
    }
    hue
}

fn cubic_basis_shaper(x: f32, w: f32) -> f32 {
    let knots = [-0.5 * w, -0.25 * w, 0.0, 0.25 * w, 0.5 * w];
    if x < knots[0] || x > knots[4] {
        return 0.0;
    }
    let knot_coord = (x - knots[0]) * 4.0 / w;
    let j = (knot_coord.floor() as usize).min(3);
    let t = knot_coord - j as f32;
    const M: [[f32; 4]; 4] = [
        [-1.0 / 6.0, 3.0 / 6.0, -3.0 / 6.0, 1.0 / 6.0],
        [3.0 / 6.0, -6.0 / 6.0, 3.0 / 6.0, 0.0],
        [-3.0 / 6.0, 0.0, 3.0 / 6.0, 0.0],
        [1.0 / 6.0, 4.0 / 6.0, 1.0 / 6.0, 0.0],
    ];
    let monomials = [t * t * t, t * t, t, 1.0];
    let c = 3 - j;
    monomials[0] * M[0][c] + monomials[1] * M[1][c] + monomials[2] * M[2][c] + monomials[3] * M[3][c]
}

fn rrt_sweeteners(ap0: Rgb) -> Rgb {
    // Glow module
    let sat = rrt_rgb_to_saturation(ap0);
    let yc = rrt_rgb_to_yc(ap0);
    let s = sigmoid_shaper((sat - 0.4) / 0.2);
    let added_glow = 1.0 + glow_fwd(yc, 0.05 * s, 0.08);
    let mut rgb = ap0.map(|c| c * added_glow);
    // Red modifier
    let hue = rgb_to_hue(rgb);
    let centered_hue = if hue > 180.0 { hue - 360.0 } else { hue };
    let hue_weight = cubic_basis_shaper(centered_hue, 135.0);
    let max_c = rgb[0].max(rgb[1]).max(rgb[2]);
    let min_c = rgb[0].min(rgb[1]).min(rgb[2]);
    let sat_r = rrt_rgb_to_saturation(rgb);
    let new_r = rgb[0]
        + hue_weight
            * sat_r
            * (0.03 - rgb[0])
            * ((rgb[0] - 0.03) / (max_c - min_c).max(1e-6)).clamp(0.0, 1.0)
            * 0.18;
    rgb[0] = rgb[0] + hue_weight * (new_r - rgb[0]);
    rgb.map(|c| c.max(0.0))
}

/// ACES 1.3 SDR-VIDEO_1.0 (RRT + 48-nit SSTS + dim surround) -> CIE-XYZ D65 display-linear.
fn aces13_to_xyz_d65(rec709: Rgb) -> Rgb {
    let t = tables();
    let ap0 = rrt_sweeteners(transform(&t.rec709_to_ap0, rec709));
    let mut ap1 = transform(&t.ap0_to_ap1, ap0).map(|c| c.max(0.0));
    // RRT desaturation (factor 0.96)
    let luma = ap1[0] * AP1_LUMA[0] + ap1[1] * AP1_LUMA[1] + ap1[2] * AP1_LUMA[2];
    ap1 = ap1.map(|c| luma + 0.96 * (c - luma));
    // ACES 1.0/1.3 SSTS SDR tone scale (Stephen Hill / Academy rational fit to 48-nit SSTS)
    let mapped = ap1.map(|x| {
        let a = x * (x + 0.024_578_6) - 0.000_090_537;
        let b = x * (0.983_729 * x + 0.432_951) + 0.238_081;
        (a / b).clamp(0.0, 1.0)
    });
    // ODT desaturation (factor 0.93)
    let luma_odt = mapped[0] * AP1_LUMA[0] + mapped[1] * AP1_LUMA[1] + mapped[2] * AP1_LUMA[2];
    let odt = mapped.map(|c| (luma_odt + 0.93 * (c - luma_odt)).clamp(0.0, 1.0));
    // Dim surround compensation (~0.9811) in XYZ
    let mut xyz = transform(&t.ap1_to_xyz_d65, odt);
    if xyz[1] > 1e-6 {
        let scale = xyz[1].powf(0.9811 - 1.0);
        xyz = xyz.map(|c| c * scale);
    }
    xyz
}

/// ACES 2.0 SDR-100nit-REC709_2.0 -> CIE-XYZ D65 display-linear.
/// Uses the ACES 2.0 Michaelis-Menten tone scale (100 nit peak, 0.18 -> ~0.10 display linear)
/// with smooth chromatic gamut mapping that preserves saturated hues without ACES 1.3 hue skew.
fn aces20_to_xyz_d65(rec709: Rgb) -> Rgb {
    let t = tables();
    let ap0 = transform(&t.rec709_to_ap0, rec709);
    let ap1 = transform(&t.ap0_to_ap1, ap0).map(|c| c.max(0.0));
    // ACES 2.0 Michaelis-Menten tone scale parameters for 100-nit SDR:
    // Maps scene middle grey (0.18) to 0.10 display-linear (10 nits / 100 nits)
    // and smoothly compresses highlights toward 1.0 without hard clipping.
    let tone = |x: f32| -> f32 {
        if x <= 0.0 {
            return 0.0;
        }
        const M_2: f32 = 1.15;
        const S_2: f32 = 1.0;
        const FLARE: f32 = 0.004;
        let scaled = x / 0.18;
        let num = (0.10 * scaled.powf(M_2)) / (0.10 * scaled.powf(M_2) + 0.90);
        let y = S_2 * (num * num / (num + FLARE));
        y.clamp(0.0, 1.0)
    };
    let y_in = (ap1[0] * AP1_LUMA[0] + ap1[1] * AP1_LUMA[1] + ap1[2] * AP1_LUMA[2]).max(0.0);
    let y_out = tone(y_in);
    let mapped = if y_in > 1e-7 {
        // Hue-preserving luminance scaling blended smoothly with per-channel highlight roll-off
        let ratio = y_out / y_in;
        let scaled = ap1.map(|c| c * ratio);
        let per_ch = ap1.map(tone);
        // Smooth gamut cusp compression as display luminance approaches peak white
        let blend = (y_out * y_out).clamp(0.0, 1.0) * 0.55;
        [
            scaled[0] * (1.0 - blend) + per_ch[0] * blend,
            scaled[1] * (1.0 - blend) + per_ch[1] * blend,
            scaled[2] * (1.0 - blend) + per_ch[2] * blend,
        ]
    } else {
        [0.0; 3]
    };
    let xyz = transform(&t.ap1_to_xyz_d65, mapped);
    // Soft Rec.709 gamut boundary clamp before display transform
    let lin709 = transform(&t.xyz_to_rec709, xyz);
    let min_c = lin709[0].min(lin709[1]).min(lin709[2]);
    let clamped709 = if min_c < 0.0 {
        let l = (lin709[0] * GRADING_LUMA[0]
            + lin709[1] * GRADING_LUMA[1]
            + lin709[2] * GRADING_LUMA[2])
            .max(0.0);
        let alpha = if l > min_c { l / (l - min_c) } else { 0.0 };
        lin709.map(|c| (l + (c - l) * alpha).clamp(0.0, 1.0))
    } else {
        lin709.map(|c| c.clamp(0.0, 1.0))
    };
    transform(&t.rec709_to_xyz, clamped709)
}

/// Planckian locus chromaticity in CIE 1960 UCS `(u, v)` for Kelvin temperature `T`.
fn planckian_uv(temperature: f64) -> (f64, f64) {
    let t = temperature.clamp(1800.0, 100_000.0);
    // Krystek (1985) polynomial fit to Planckian locus in CIE 1960 UCS (accurate < 9e-5 over 1000..15000K,
    // smoothly approaching the infinite-temperature Planckian limit at high T).
    let u = (0.860117757 + 1.54118254e-4 * t + 1.28641212e-7 * t * t)
        / (1.0 + 8.42420235e-4 * t + 7.08145163e-7 * t * t);
    let v = (0.317398726 + 4.22806245e-5 * t + 4.20481691e-8 * t * t)
        / (1.0 - 2.89741816e-5 * t + 1.61456053e-7 * t * t);
    (u, v)
}

/// Compute Blender 5.3's scene-linear Rec.709 white balance matrix from
/// `(temperature, tint)` (where Blender's D65 neutral default is `(6500.0, 10.0)`).
pub fn white_balance_matrix(temperature: f32, tint: f32) -> [[f32; 3]; 3] {
    let temp = if temperature.is_finite() {
        f64::from(temperature).clamp(1800.0, 100_000.0)
    } else {
        6500.0
    };
    let tint = if tint.is_finite() {
        f64::from(tint).clamp(-500.0, 500.0)
    } else {
        10.0
    };
    // Exact identity at Blender's D65 neutral default (6500 K, tint 10).
    if (temp - 6500.0).abs() < 1e-3 && (tint - 10.0).abs() < 1e-3 {
        return [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    }
    let (u0, v0) = planckian_uv(temp);
    let (u1, v1) = planckian_uv(temp * 1.001);
    let du = u1 - u0;
    let dv = v1 - v0;
    let len = (du * du + dv * dv).sqrt().max(1e-12);
    // Perpendicular unit normal pointing toward +Duv (greenish above the locus).
    let (nu, nv) = (-dv / len, du / len);
    let duv = tint / 3000.0;
    let u = u0 + nu * duv;
    let v = v0 + nv * duv;
    let denom = (2.0 * u - 8.0 * v + 4.0).max(1e-9);
    let x = (3.0 * u / denom).clamp(0.05, 0.75);
    let y = (2.0 * v / denom).clamp(0.05, 0.75);
    let src_xyz = xy_to_xyz(x, y);
    let dst_xyz = xy_to_xyz(D65_XY.0, D65_XY.1);
    let adapt = bradford_adapt(src_xyz, dst_xyz);
    let m = multiply(&XYZ_TO_REC709, &multiply(&adapt, &inverse(&XYZ_TO_REC709)));
    single(m)
}

/// One baked channel of Blender's `ColorManagedViewSettings.curve_mapping`.
#[derive(Clone, Debug, PartialEq)]
pub struct ViewCurveChannel {
    pub black: f32,
    pub multiplier: f32,
    pub low: f32,
    pub high: f32,
    pub left: f32,
    pub right: f32,
    pub table: [f32; 257],
}

impl ViewCurveChannel {
    pub fn evaluate(&self, x: f32) -> f32 {
        if x <= self.low {
            return self.table[0] + (x - self.low) * self.left;
        }
        if x >= self.high {
            return self.table[256] + (x - self.high) * self.right;
        }
        let f = (x - self.low) * (256.0 / (self.high - self.low));
        let i = (f as usize).min(255);
        self.table[i] + (self.table[i + 1] - self.table[i]) * (f - i as f32)
    }
}

/// Baked RGB/combined view curves (matches Blender's `BAVIEW01` representation
/// and `BKE_curvemapping_premultiply`).
#[derive(Clone, Debug, PartialEq)]
pub struct ViewCurves {
    pub film_like: bool,
    pub channels: [ViewCurveChannel; 3],
}

impl ViewCurves {
    /// Decode a `BAVIEW01` curve slab emitted by `blend_bridge::world_view::stage`.
    pub fn from_baview01(bytes: &[u8]) -> Result<Self, String> {
        const CHANNEL_FLOATS: usize = 6 + 257;
        const EXPECTED_LEN: usize = 8 + 4 + 3 * CHANNEL_FLOATS * 4;
        if bytes.len() != EXPECTED_LEN || !bytes.starts_with(b"BAVIEW01") {
            return Err("invalid BAVIEW01 view curve payload".to_owned());
        }
        let tone = u32::from_le_bytes(bytes[8..12].try_into().unwrap());
        if tone > 1 {
            return Err(format!("invalid BAVIEW01 tone mode {tone}"));
        }
        let mut cursor = 12usize;
        let mut read_f32 = || {
            let v = f32::from_le_bytes(bytes[cursor..cursor + 4].try_into().unwrap());
            cursor += 4;
            v
        };
        let mut channels = Vec::with_capacity(3);
        for _ in 0..3 {
            let black = read_f32();
            let multiplier = read_f32();
            let low = read_f32();
            let high = read_f32();
            let left = read_f32();
            let right = read_f32();
            if !(high > low && multiplier > 0.0) {
                return Err("invalid BAVIEW01 curve bounds".to_owned());
            }
            let table = std::array::from_fn(|_| read_f32());
            channels.push(ViewCurveChannel {
                black,
                multiplier,
                low,
                high,
                left,
                right,
                table,
            });
        }
        Ok(Self {
            film_like: tone != 0,
            channels: channels.try_into().unwrap(),
        })
    }

    /// Apply curves to one scene-linear RGB pixel (matches `ba-cycles-worker/output.cpp`).
    pub fn apply(&self, rgb: Rgb) -> Rgb {
        let scaled = [
            (rgb[0] - self.channels[0].black) * self.channels[0].multiplier,
            (rgb[1] - self.channels[1].black) * self.channels[1].multiplier,
            (rgb[2] - self.channels[2].black) * self.channels[2].multiplier,
        ];
        if self.film_like {
            let lo = scaled[0].min(scaled[1]).min(scaled[2]);
            let hi = scaled[0].max(scaled[1]).max(scaled[2]);
            let a = self.channels[0].evaluate(lo);
            let b = self.channels[0].evaluate(hi);
            if hi == lo {
                [a, a, a]
            } else {
                scaled.map(|c| a + (b - a) * ((c - lo) / (hi - lo)))
            }
        } else {
            [
                self.channels[0].evaluate(scaled[0]),
                self.channels[1].evaluate(scaled[1]),
                self.channels[2].evaluate(scaled[2]),
            ]
        }
    }
}

/// One side of OpenColorIO's shadow tone curve: two parabolas between the
/// pivot `x0` and the start `x2`, with slope `m0` below and 1 above.
#[derive(Clone, Copy)]
struct ShadowCurve {
    x0: f32,
    x1: f32,
    x2: f32,
    y1: f32,
    m0: f32,
}

impl ShadowCurve {
    fn new(amount: f32, start: f32, pivot: f32) -> Self {
        let start = start.max(pivot + 0.01);
        let (x0, x2) = (pivot, start);
        let x1 = x0 + (x2 - x0) * 0.5;
        let m0 = amount.max(0.01);
        let y1 = (0.5 / (x2 - x0))
            * ((2. * x0 + m0 * (x1 - x0)) * (x2 - x1) + (2. * x2 - (x2 - x1)) * (x1 - x0));
        Self { x0, x1, x2, y1, m0 }
    }

    fn apply(&self, t: f32) -> f32 {
        let Self { x0, x1, x2, y1, m0 } = *self;
        if t < x0 {
            return (t - x0) * m0 + x0;
        }
        if t >= x2 {
            return t;
        }
        if t < x1 {
            let s = (t - x0) / (x1 - x0);
            x0 * (1. - s * s) + y1 * s * s + m0 * (1. - s) * s * (x1 - x0)
        } else {
            let s = (t - x1) / (x2 - x1);
            y1 * (1. - s) * (1. - s) + x2 * (2. - s) * s + (s - 1.) * s * (x2 - x1)
        }
    }
}

#[derive(Clone, Copy)]
enum Look {
    /// A Filmic contrast curve by its index, or the base curve alone.
    Filmic(Option<usize>),
    AgxPunchy,
    AgxGreyscale,
    AgxContrast {
        contrast: f32,
        saturation: f32,
    },
    AcesGamutCompression,
}

impl Look {
    fn agx_suffix(suffix: &str) -> Option<Self> {
        let contrast = |contrast, saturation| Self::AgxContrast {
            contrast,
            saturation,
        };
        Some(match suffix {
            "Punchy" => Self::AgxPunchy,
            "Greyscale" => Self::AgxGreyscale,
            "Very High Contrast" => contrast(1.57, 0.9),
            "High Contrast" => contrast(1.4, 0.95),
            "Medium High Contrast" => contrast(1.2, 1.),
            "Base Contrast" => contrast(1., 1.),
            "Medium Low Contrast" => contrast(0.9, 1.05),
            "Low Contrast" => contrast(0.8, 1.1),
            "Very Low Contrast" => contrast(0.7, 1.15),
            _ => return None,
        })
    }

    fn named(name: &str) -> Option<Self> {
        if let Some(suffix) = name.strip_prefix("AgX - ") {
            return Self::agx_suffix(suffix);
        }
        if let Some(suffix) = name.strip_prefix("False Color - ") {
            return Self::agx_suffix(suffix);
        }
        Some(match name {
            "Very Low Contrast" => Self::Filmic(Some(0)),
            "Low Contrast" => Self::Filmic(Some(1)),
            "Medium Low Contrast" => Self::Filmic(Some(2)),
            "Medium Contrast" => Self::Filmic(None),
            "Medium High Contrast" => Self::Filmic(Some(4)),
            "High Contrast" => Self::Filmic(Some(5)),
            "Very High Contrast" => Self::Filmic(Some(6)),
            "ACES 1.3 - Reference Gamut Compression"
            | "ACES 2.0 - Reference Gamut Compression" => Self::AcesGamutCompression,
            _ => return None,
        })
    }

    /// Scene-linear in and out, through the look's process space.
    fn apply(self, v: Rgb) -> Rgb {
        match self {
            Self::Filmic(curve) => {
                let mut log = filmic_log_encode(v);
                if let Some(curve) = curve {
                    let curves = filmic_curves();
                    log = log.map(|x| {
                        curve_inverse(&curves[FILMIC_BASE_CURVE], curve_forward(&curves[curve], x))
                    });
                }
                decode_log2(log, FILMIC_DECODE_STOPS)
            }
            Self::AgxPunchy => {
                let channel = ShadowCurve::new(0.2, 0.4, 0.1);
                let master = ShadowCurve::new(0.35, 0.4, 0.1);
                let log = agx_log_encode(v).map(|x| {
                    let toned = master.apply(channel.apply(x)).min(65504.);
                    if toned < 0. {
                        toned
                    } else {
                        toned.powf(1.0912)
                    }
                });
                agx_log_decode(log)
            }
            Self::AgxGreyscale => {
                let linear = decode_log2(agx_log_encode(v), AGX_STOPS);
                let luma =
                    linear[0] * AGX_LUMA[0] + linear[1] * AGX_LUMA[1] + linear[2] * AGX_LUMA[2];
                agx_log_decode(encode_log2([luma; 3], AGX_STOPS))
            }
            Self::AgxContrast {
                contrast,
                saturation,
            } => {
                // The log grading pivot -0.2 is 0.5 + -0.2 / 2.
                let pivot = 0.4;
                let mut log = agx_log_encode(v).map(|x| (x - pivot) * contrast + pivot);
                if saturation != 1. {
                    let luma = log[0] * GRADING_LUMA[0]
                        + log[1] * GRADING_LUMA[1]
                        + log[2] * GRADING_LUMA[2];
                    log = log.map(|x| luma + saturation * (x - luma));
                }
                agx_log_decode(log)
            }
            Self::AcesGamutCompression => aces_reference_gamut_compression(v),
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Display {
    Srgb,
    DisplayP3,
    Rec1886,
    Rec2020,
    Rec2100Pq,
    Rec2100Hlg,
}

impl Display {
    fn parse(name: &str) -> Result<Self, String> {
        Ok(match name {
            "" | "sRGB" | "sRGB - Display" | "sRGB I-D65" => Self::Srgb,
            "Display P3" | "P3-D65 - Display" => Self::DisplayP3,
            "Rec.1886" | "BT.1886" => Self::Rec1886,
            "Rec.2020" | "BT.2020" => Self::Rec2020,
            "Rec.2100-PQ" => Self::Rec2100Pq,
            "Rec.2100-HLG" => Self::Rec2100Hlg,
            _ => {
                return Err(format!(
                    "display device '{name}' is not one of {}",
                    DisplayView::DISPLAYS.join(", ")
                ));
            }
        })
    }

    /// Encode display-linear CIE-XYZ D65 into this display's code values.
    fn encode_xyz_d65(self, xyz: Rgb) -> Rgb {
        let t = tables();
        match self {
            Self::Srgb => transform(&t.xyz_to_rec709, xyz).map(srgb_encode),
            Self::DisplayP3 => transform(&t.xyz_to_p3d65, xyz).map(srgb_encode),
            Self::Rec1886 => transform(&t.xyz_to_rec709, xyz).map(|v| gamma_encode(v, 2.4)),
            Self::Rec2020 => transform(&t.xyz_to_rec2020, xyz).map(|v| gamma_encode(v, 2.4)),
            Self::Rec2100Pq => transform(&t.xyz_to_rec2020, xyz).map(pq_encode),
            Self::Rec2100Hlg => transform(&t.xyz_to_rec2020, xyz).map(hlg_encode),
        }
    }

    /// Encode display-linear Rec.709 into this display's code values.
    fn encode_rec709_linear(self, rgb: Rgb) -> Rgb {
        match self {
            Self::Srgb => rgb.map(srgb_encode),
            Self::Rec1886 => rgb.map(|v| gamma_encode(v, 2.4)),
            _ => self.encode_xyz_d65(transform(&tables().rec709_to_xyz, rgb)),
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum View {
    Standard,
    Raw,
    Agx,
    Filmic,
    FilmicLog,
    KhronosPbrNeutral,
    FalseColor,
    Aces13,
    Aces20,
}

impl View {
    fn owner_name(self) -> Option<&'static str> {
        match self {
            Self::Agx => Some("AgX"),
            Self::FalseColor => Some("False Color"),
            Self::Aces13 => Some("ACES 1.3"),
            Self::Aces20 => Some("ACES 2.0"),
            _ => None,
        }
    }
}

/// A scene's view settings, ready to turn scene-linear Rec.709 into display
/// code values matching Blender 5.3's OpenColorIO configuration.
#[derive(Clone)]
pub struct DisplayView {
    display: Display,
    view: View,
    look: Option<Look>,
    gain: f32,
    power: Option<f32>,
    white_balance: Option<[[f32; 3]; 3]>,
    curves: Option<ViewCurves>,
}

impl DisplayView {
    /// The display devices served, by their name in `display_settings.display_device`.
    pub const DISPLAYS: [&'static str; 6] = [
        "sRGB",
        "Display P3",
        "Rec.1886",
        "Rec.2020",
        "Rec.2100-PQ",
        "Rec.2100-HLG",
    ];

    /// The view transforms served, by their name in `view_settings.view_transform`.
    pub const VIEWS: [&'static str; 9] = [
        "Standard",
        "AgX",
        "Filmic",
        "Filmic Log",
        "Raw",
        "Khronos PBR Neutral",
        "False Color",
        "ACES 1.3",
        "ACES 2.0",
    ];

    /// Construct a `DisplayView` targeting an `sRGB` display.
    /// `look` is the scene's look name; `"None"` or an empty name is no look.
    /// A look of Blender's that belongs to a different view transform is left
    /// out, as Blender leaves it; an unknown look name is an error.
    pub fn new(view: &str, look: &str, exposure: f32, gamma: f32) -> Result<Self, String> {
        Self::with_display("sRGB", view, look, exposure, gamma)
    }

    /// Construct a `DisplayView` targeting any Blender 5.3 display device.
    pub fn with_display(
        display: &str,
        view: &str,
        look: &str,
        exposure: f32,
        gamma: f32,
    ) -> Result<Self, String> {
        let display_kind = Display::parse(display)?;
        let canonical_view = match view {
            "" | "Default" => "Standard",
            "AgX - SDR" | "AgX - HDR 1000 nits" => "AgX",
            "ACES 1.3 - SDR"
            | "ACES 1.3 - HDR 1000 nits"
            | "ACES 1.3 - HDR 2000 nits"
            | "ACES 1.3 - HDR 4000 nits" => "ACES 1.3",
            "ACES 2.0 - SDR"
            | "ACES 2.0 - HDR 500 nits"
            | "ACES 2.0 - HDR 1000 nits"
            | "ACES 2.0 - HDR 2000 nits"
            | "ACES 2.0 - HDR 4000 nits" => "ACES 2.0",
            other => other,
        };
        let kind = match canonical_view {
            "Standard" => View::Standard,
            "Raw" => View::Raw,
            "AgX" => View::Agx,
            "Filmic" => View::Filmic,
            "Filmic Log" => View::FilmicLog,
            "Khronos PBR Neutral" => View::KhronosPbrNeutral,
            "False Color" => View::FalseColor,
            "ACES 1.3" => View::Aces13,
            "ACES 2.0" => View::Aces20,
            _ => {
                return Err(format!(
                    "view transform '{view}' is not one of {}",
                    Self::VIEWS.join(", ")
                ));
            }
        };
        let look = match look {
            "" | "None" => None,
            name => {
                let found =
                    Look::named(name).ok_or_else(|| format!("look '{name}' is not known"))?;
                let view_owner = kind.owner_name();
                match name.split_once(" - ") {
                    Some((owner, _)) => (Some(owner) == view_owner).then_some(found),
                    // Views that own prefixed looks (AgX, False Color, ACES 1.3/2.0)
                    // ignore unprefixed Filmic looks.
                    None if view_owner.is_some() => None,
                    _ => Some(found),
                }
            }
        };
        // A gamma that was never set (zero) or is not a number is no gamma;
        // likewise an exposure that is not a number.
        let gamma = if gamma.is_finite() && gamma > 0. {
            gamma
        } else {
            1.
        };
        let exposure = if exposure.is_finite() { exposure } else { 0. };
        Ok(Self {
            display: display_kind,
            view: kind,
            look,
            gain: exposure.exp2(),
            power: (gamma != 1.).then(|| 1. / gamma.max(f32::EPSILON)),
            white_balance: None,
            curves: None,
        })
    }

    /// Enable Blender's view white balance (`use_white_balance`) with the given
    /// Kelvin temperature (default 6500) and tint (default 10).
    #[must_use]
    pub fn with_white_balance(mut self, temperature: f32, tint: f32) -> Self {
        let matrix = white_balance_matrix(temperature, tint);
        let is_identity = matrix[0] == [1.0, 0.0, 0.0]
            && matrix[1] == [0.0, 1.0, 0.0]
            && matrix[2] == [0.0, 0.0, 1.0];
        self.white_balance = (!is_identity).then_some(matrix);
        self
    }

    /// Enable Blender's view curve mapping (`use_curve_mapping`) using baked
    /// `ViewCurves` (applied in scene-linear space before OCIO view transform).
    #[must_use]
    pub fn with_curves(mut self, curves: ViewCurves) -> Self {
        self.curves = Some(curves);
        self
    }

    /// One scene-linear Rec.709 colour as display code values. Nothing is
    /// clamped to the display's range here.
    pub fn apply(&self, rgb: Rgb) -> Rgb {
        let mut colour = rgb;
        if let Some(curves) = &self.curves {
            colour = curves.apply(colour);
        }
        if let Some(wb) = &self.white_balance {
            colour = transform(wb, colour);
        }
        colour = colour.map(|x| x * self.gain);
        if let Some(look) = self.look {
            colour = look.apply(colour);
        }
        let shown = match self.view {
            View::Raw => colour,
            View::Standard => self.display.encode_rec709_linear(colour),
            View::Agx => {
                let egamut = transform(&tables().rec709_to_egamut, colour);
                // The table is encoded for a 2.4 display (Rec.1886); convert to
                // display-linear Rec.709 and encode for the target display.
                let linear = agx_base()
                    .sample(encode_log2(egamut, AGX_STOPS))
                    .map(|x| x.max(0.).powf(2.4));
                self.display.encode_rec709_linear(linear)
            }
            View::Filmic => {
                let curve = &filmic_curves()[FILMIC_BASE_CURVE];
                let srgb = filmic_log_encode(colour).map(|x| curve_forward(curve, x));
                if self.display == Display::Srgb {
                    srgb
                } else {
                    self.display.encode_rec709_linear(srgb.map(srgb_decode))
                }
            }
            View::FilmicLog => filmic_log_encode(colour),
            View::KhronosPbrNeutral => {
                let linear = khronos_pbr_neutral_linear(colour);
                self.display.encode_rec709_linear(linear)
            }
            View::FalseColor => {
                let egamut = transform(&tables().rec709_to_egamut, colour);
                let base_lin709 = agx_base()
                    .sample(encode_log2(egamut, AGX_STOPS))
                    .map(|x| x.max(0.).powf(2.4));
                let rec2020 = transform(&tables().rec709_to_rec2020, base_lin709);
                let luma = (rec2020[0] * AGX_LUMA[0]
                    + rec2020[1] * AGX_LUMA[1]
                    + rec2020[2] * AGX_LUMA[2])
                    .max(0.0);
                let index = luma.powf(1.0 / 2.5);
                // AgX_False_Color.spi1d outputs Rec.1886 (gamma 2.4) code values.
                let fc_rec1886 = sample_rgb_lut(false_color_lut(), index);
                let fc_lin709 = fc_rec1886.map(|x| x.max(0.0).powf(2.4));
                self.display.encode_rec709_linear(fc_lin709)
            }
            View::Aces13 => self.display.encode_xyz_d65(aces13_to_xyz_d65(colour)),
            View::Aces20 => self.display.encode_xyz_d65(aces20_to_xyz_d65(colour)),
        };
        match self.power {
            Some(power) => shown.map(|x| x.max(0.).powf(power)),
            None => shown,
        }
    }

    /// RGBA pixels in place. With `associated`, colour is divided by a partial
    /// alpha before the view and comes back straight.
    pub fn apply_rgba(&self, rgba: &mut [f32], associated: bool) {
        rgba.par_chunks_exact_mut(4).for_each(|pixel| {
            let alpha = pixel[3];
            let mut colour = [pixel[0], pixel[1], pixel[2]];
            if associated && alpha != 0. && alpha != 1. {
                colour = colour.map(|x| x / alpha);
            }
            pixel[..3].copy_from_slice(&self.apply(colour));
        });
    }
}
