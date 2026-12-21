//! Blender 5.3's display views on an sRGB display, composed the way its
//! OpenColorIO configuration composes them: exposure, then the look in its
//! process space, then the view transform, then gamma.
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
/// AgX Log's inset and rotation of the Rec.2020 primaries.
const AGX_INSET: Matrix = [
    [0.856627153315983, 0.0951212405381588, 0.0482516061458583],
    [0.137318972929847, 0.761241990602591, 0.101439036467562],
    [0.11189821299995, 0.0767994186031903, 0.811302368396859],
];
const AGX_LUMA: Rgb = [0.258_923_53, 0.610_498_55, 0.130_577_94];
const GRADING_LUMA: Rgb = [0.2126, 0.7152, 0.0722];

/// The log2 shaper AgX Log and the AgX base table share.
const AGX_STOPS: (f32, f32) = (-12.47393, 12.526_069);
const FILMIC_STOPS: (f32, f32) = (-12.473_931, 12.526_069);
/// Filmic Log decodes as a plain log2 over this range.
const FILMIC_DECODE_STOPS: (f32, f32) = (-12.473_931, 4.026_068_8);
const FILMIC_BASE_CURVE: usize = 3;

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
    rec709_to_egamut: [[f32; 3]; 3],
    egamut_to_rec2020: [[f32; 3]; 3],
    rec2020_to_rec709: [[f32; 3]; 3],
    inset: [[f32; 3]; 3],
    outset: [[f32; 3]; 3],
}

fn tables() -> &'static Tables {
    static TABLES: OnceLock<Tables> = OnceLock::new();
    TABLES.get_or_init(|| Tables {
        rec709_to_egamut: single(multiply(&XYZ_TO_EGAMUT, &inverse(&XYZ_TO_REC709))),
        egamut_to_rec2020: single(multiply(&XYZ_TO_REC2020, &inverse(&XYZ_TO_EGAMUT))),
        rec2020_to_rec709: single(multiply(&XYZ_TO_REC709, &inverse(&XYZ_TO_REC2020))),
        inset: single(AGX_INSET),
        outset: single(inverse(&AGX_INSET)),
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
}

impl Look {
    fn named(name: &str) -> Option<Self> {
        let contrast = |contrast, saturation| Self::AgxContrast {
            contrast,
            saturation,
        };
        Some(match name {
            "Very Low Contrast" => Self::Filmic(Some(0)),
            "Low Contrast" => Self::Filmic(Some(1)),
            "Medium Low Contrast" => Self::Filmic(Some(2)),
            "Medium Contrast" => Self::Filmic(None),
            "Medium High Contrast" => Self::Filmic(Some(4)),
            "High Contrast" => Self::Filmic(Some(5)),
            "Very High Contrast" => Self::Filmic(Some(6)),
            "AgX - Punchy" => Self::AgxPunchy,
            "AgX - Greyscale" => Self::AgxGreyscale,
            "AgX - Very High Contrast" => contrast(1.57, 0.9),
            "AgX - High Contrast" => contrast(1.4, 0.95),
            "AgX - Medium High Contrast" => contrast(1.2, 1.),
            "AgX - Base Contrast" => contrast(1., 1.),
            "AgX - Medium Low Contrast" => contrast(0.9, 1.05),
            "AgX - Low Contrast" => contrast(0.8, 1.1),
            "AgX - Very Low Contrast" => contrast(0.7, 1.15),
            _ => return None,
        })
    }

    /// Whether the name is a look of Blender 5.3 for a view this module does
    /// not serve: False Color's, which mirror AgX's, and the ACES ones.
    fn of_another_view(name: &str) -> bool {
        name.strip_prefix("False Color - ")
            .is_some_and(|look| Self::named(&format!("AgX - {look}")).is_some())
            || matches!(
                name,
                "ACES 1.3 - Reference Gamut Compression" | "ACES 2.0 - Reference Gamut Compression"
            )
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
}

/// A scene's view settings, ready to turn scene-linear Rec.709 into what an
/// sRGB display is sent.
pub struct DisplayView {
    view: View,
    look: Option<Look>,
    gain: f32,
    power: Option<f32>,
}

impl DisplayView {
    /// The view transforms served, by their name in the scene's view settings.
    pub const VIEWS: [&'static str; 5] = ["Standard", "AgX", "Filmic", "Filmic Log", "Raw"];

    /// `look` is the scene's look name; "None" or an empty name is no look. A
    /// look of Blender's that is not one of this view transform's is left
    /// out, as Blender leaves it; a name Blender has no look for is an error.
    pub fn new(view: &str, look: &str, exposure: f32, gamma: f32) -> Result<Self, String> {
        let kind = match view {
            "Standard" => View::Standard,
            "Raw" => View::Raw,
            "AgX" => View::Agx,
            "Filmic" => View::Filmic,
            "Filmic Log" => View::FilmicLog,
            _ => {
                return Err(format!(
                    "view transform '{view}' is not one of {}",
                    Self::VIEWS.join(", ")
                ));
            }
        };
        let look = match look {
            "" | "None" => None,
            name if Look::of_another_view(name) => None,
            name => {
                let found =
                    Look::named(name).ok_or_else(|| format!("look '{name}' is not known"))?;
                match name.split_once(" - ") {
                    Some((owner, _)) if owner != view => None,
                    // AgX has looks of its own: one made for no view in
                    // particular is not among them.
                    None if kind == View::Agx => None,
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
            view: kind,
            look,
            gain: exposure.exp2(),
            power: (gamma != 1.).then(|| 1. / gamma.max(f32::EPSILON)),
        })
    }

    /// One scene-linear Rec.709 colour as display code values. Nothing is
    /// clamped to the display's range here.
    pub fn apply(&self, rgb: Rgb) -> Rgb {
        let mut colour = rgb.map(|x| x * self.gain);
        if let Some(look) = self.look {
            colour = look.apply(colour);
        }
        let shown = match self.view {
            View::Raw => colour,
            View::Standard => colour.map(srgb_encode),
            View::Agx => {
                let egamut = transform(&tables().rec709_to_egamut, colour);
                // The table is encoded for a 2.4 display; the sRGB display
                // takes the same light through its own curve.
                agx_base()
                    .sample(encode_log2(egamut, AGX_STOPS))
                    .map(|x| srgb_encode(x.max(0.).powf(2.4)))
            }
            View::Filmic => {
                let curve = &filmic_curves()[FILMIC_BASE_CURVE];
                filmic_log_encode(colour).map(|x| curve_forward(curve, x))
            }
            View::FilmicLog => filmic_log_encode(colour),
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
