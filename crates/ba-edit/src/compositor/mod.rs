//! Scene-linear Rec.709, premultiplied RGBA. One shared resampling plan and
//! display transform for the CPU and native wgpu implementations.
use crate::Grade;
use anyhow::{Context, Result, ensure};
use glam::{Vec3, Vec4};
use image::RgbImage;
use serde::{Deserialize, Serialize};

mod cpu;
mod gpu;
mod view;
pub use gpu::{Gpu, Output, Pending};

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Look {
    Agx,
    AgxPunchy,
    AgxMediumHighContrast,
    Aces,
}
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Filter {
    #[default]
    Lanczos3,
    Mitchell,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Bloom {
    pub threshold: f32,
    pub strength: f32,
    pub radius: u32,
    pub tint: [f32; 3],
}
impl Default for Bloom {
    fn default() -> Self {
        Self {
            threshold: 1.,
            strength: 0.35,
            radius: 6,
            tint: [1.; 3],
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Correction {
    pub slope: [f32; 3],
    pub offset: [f32; 3],
    pub power: [f32; 3],
    pub lift: [f32; 3],
    pub gamma: [f32; 3],
    pub gain: [f32; 3],
    pub temperature: f32,
    pub tint: f32,
    pub saturation: f32,
    pub vignette: f32,
    /// TPDF amplitude in output code values.
    pub dither: f32,
}
impl Default for Correction {
    fn default() -> Self {
        Self {
            slope: [1.; 3],
            offset: [0.; 3],
            power: [1.; 3],
            lift: [0.; 3],
            gamma: [1.; 3],
            gain: [1.; 3],
            temperature: 0.,
            tint: 0.,
            saturation: 1.,
            vignette: 0.,
            dither: 0.,
        }
    }
}

impl Grade {
    pub(crate) fn linear(self) -> bool {
        self.filter.is_some()
            || self.bloom.is_some()
            || self.look.is_some()
            || self.correction.is_some()
    }
    pub(crate) fn check(self) -> Result<()> {
        ensure!(
            (-8000..=8000).contains(&self.exposure_milli_ev),
            "grade must be within eight stops"
        );
        let c = self.correction.unwrap_or_default();
        let b = self.bloom.unwrap_or_default();
        ensure!(
            (1..=6).contains(&b.radius)
                && (0.0..=65504.).contains(&b.threshold)
                && (0.0..=8.).contains(&b.strength)
                && b.tint
                    .into_iter()
                    .chain(c.gain)
                    .chain(c.slope)
                    .chain([c.saturation])
                    .all(|x| (0.0..=8.).contains(&x))
                && c.gamma
                    .into_iter()
                    .chain(c.power)
                    .all(|x| (0.125..=8.).contains(&x))
                && c.offset
                    .into_iter()
                    .chain(c.lift)
                    .chain([c.temperature, c.tint])
                    .all(|x| (-1.0..=1.).contains(&x))
                && (0.0..=1.).contains(&c.vignette)
                && (0.0..=4.).contains(&c.dither),
            "invalid linear grade"
        );
        Ok(())
    }
}

#[derive(Clone, Copy, Debug)]
pub enum Blend {
    Single,
    Dissolve(f32),
    Dip(f32),
    Wipe(u32),
    /// Premultiplied second source over the first.
    Over,
}
impl Blend {
    fn weights(self) -> [f32; 4] {
        match self {
            Self::Single => [1., 0., 0., 0.],
            Self::Dissolve(t) => [1. - t, t, 0., 0.],
            Self::Dip(t) => [(1. - 2. * t).max(0.), (2. * t - 1.).max(0.), 0., 0.],
            Self::Wipe(x) => [1., 0., x as f32, 0.],
            Self::Over => [0., 0., 0., 1.],
        }
    }
}
pub type Size = [u32; 2];
fn area([w, h]: Size) -> usize {
    w as usize * h as usize
}
fn half([w, h]: Size) -> Size {
    [w.div_ceil(2), h.div_ceil(2)]
}

/// Input pixels are row-major linear Rec.709, with coverage already applied.
pub struct Frame<'a> {
    pub a: &'a [[f32; 4]],
    pub b: &'a [[f32; 4]],
    pub blend: Blend,
}

/// A premultiplied scene-linear Rec.709 overlay layer. `x`/`y` and `scale`
/// are in source-canvas pixels; the layer is sampled at destination centres
/// with bilinear filtering and clipped to its raster bounds.
#[derive(Clone, Debug)]
pub struct Layer {
    pub pixels: std::sync::Arc<Vec<[f32; 4]>>,
    pub size: [u32; 2],
    pub x: i32,
    pub y: i32,
    pub scale: f32,
    pub opacity: f32,
}

const LAYER_MIN_SCALE: f32 = 1e-6;
const LAYER_MAX_SCALE: f32 = 1e6;
fn validate_layers(layers: &[Layer]) -> Result<usize> {
    let mut words = 1usize;
    for layer in layers {
        ensure!(
            layer.size.iter().all(|&n| n >= 1),
            "invalid layer dimensions"
        );
        let area = (layer.size[0] as usize)
            .checked_mul(layer.size[1] as usize)
            .context("too many layer pixels")?;
        ensure!(layer.pixels.len() == area, "wrong layer raster");
        ensure!(
            layer.scale.is_finite() && (LAYER_MIN_SCALE..=LAYER_MAX_SCALE).contains(&layer.scale),
            "invalid layer scale"
        );
        ensure!(
            layer.opacity.is_finite() && (0.0..=1.0).contains(&layer.opacity),
            "invalid layer opacity"
        );
        words = words
            .checked_add(2)
            .and_then(|n| n.checked_add(area))
            .context("too many layer pixels")?;
    }
    Ok(words)
}

pub struct Plan {
    // Legacy cuts can arrive pre-resized while layers stay in canvas coordinates.
    pub(crate) canvas: Size,
    src: Size,
    dst: Size,
    grade: Grade,
    x: Axis,
    y: Axis,
    levels: Vec<Size>,
}

impl Plan {
    pub fn new(src: Size, dst: Size, grade: Grade) -> Result<Self> {
        grade.check()?;
        for size in [src, dst, [dst[0], src[1]]] {
            ensure!(
                size.iter().all(|&n| n >= 1),
                "invalid compositor dimensions"
            );
            (size[0] as usize)
                .checked_mul(size[1] as usize)
                .context("invalid compositor dimensions")?;
        }
        let filter = grade.filter.unwrap_or_default();
        let mut levels = Vec::new();
        if let Some(b) = grade.bloom.filter(|b| b.strength > 0.) {
            let mut s = dst;
            for _ in 0..b.radius {
                s = half(s);
                levels.push(s);
                if s == [1, 1] {
                    break;
                }
            }
        }
        Ok(Self {
            canvas: src,
            src,
            dst,
            grade,
            x: Axis::new(src[0], dst[0], filter),
            y: Axis::new(src[1], dst[1], filter),
            levels,
        })
    }
    fn validate(&self, f: &Frame<'_>) -> Result<()> {
        ensure!(
            f.a.len() == area(self.src)
                && (matches!(f.blend, Blend::Single) || f.b.len() == f.a.len()),
            "wrong source raster"
        );
        match f.blend {
            Blend::Dip(t) | Blend::Dissolve(t) => ensure!((0.0..=1.).contains(&t), "invalid blend"),
            Blend::Wipe(x) => ensure!(x <= self.src[0], "invalid wipe"),
            _ => {}
        }
        Ok(())
    }
    pub fn cpu(&self, frame: &Frame<'_>) -> Result<RgbImage> {
        self.validate(frame)?;
        Ok(cpu::render(self, frame, &[]))
    }
    pub fn cpu_layers(&self, frame: &Frame<'_>, layers: &[Layer]) -> Result<RgbImage> {
        self.validate(frame)?;
        validate_layers(layers)?;
        Ok(cpu::render(self, frame, layers))
    }
    fn params(&self, blend: Blend) -> Params {
        let c = self.grade.correction.unwrap_or_default();
        let b = self.grade.bloom.unwrap_or_default();
        let ev = (self.grade.exposure_milli_ev as f32 / 1000.).exp2();
        let balance = Vec3::new(c.temperature, c.tint, -c.temperature).map(f32::exp2) * ev;
        let v = |rgb: [f32; 3], w| Vec3::from(rgb).extend(w).to_array();
        Params {
            size: [self.src[0], self.src[1], self.dst[0], self.dst[1]],
            blend: blend.weights(),
            balance: balance.extend(c.saturation).to_array(),
            slope: v(c.slope, c.vignette),
            offset: v(c.offset, c.dither),
            power: v(c.power, f32::from(self.grade.correction.is_some())),
            lift: v(c.lift, b.threshold),
            gain: v(c.gain, f32::from(self.grade.look.is_some())),
            gamma: v(c.gamma, 0.),
            glow: v(
                b.tint,
                if self.levels.is_empty() {
                    0.
                } else {
                    b.strength
                },
            ),
            canvas: [self.canvas[0], self.canvas[1], 0, 0],
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Params {
    size: [u32; 4],
    blend: [f32; 4],
    balance: [f32; 4],
    slope: [f32; 4],
    offset: [f32; 4],
    power: [f32; 4],
    lift: [f32; 4],
    gain: [f32; 4],
    gamma: [f32; 4],
    glow: [f32; 4],
    canvas: [u32; 4],
}

/// One table per axis. Headers point to variable-length normalized taps.
/// Widen the kernel during minification; truncate and renormalize at edges.
struct Axis(Vec<[u32; 2]>);
impl Axis {
    fn new(src: u32, dst: u32, filter: Filter) -> Self {
        use std::f64::consts::PI;
        let ratio = src as f64 / dst as f64;
        let scale = ratio.max(1.);
        let radius = scale
            * match filter {
                Filter::Lanczos3 => 3.,
                Filter::Mitchell => 2.,
            };
        let mut table = vec![[0; 2]; dst as usize];
        for i in 0..dst {
            let start = table.len();
            if src == dst {
                table.push([i, 1f32.to_bits()]);
            } else {
                let center = (i as f64 + 0.5) * ratio - 0.5;
                let mut sum = 0.;
                for j in (center - radius).ceil() as u32
                    ..=((center + radius).floor() as u32).min(src - 1)
                {
                    let x = (center - j as f64).abs() / scale;
                    let weight = match filter {
                        Filter::Lanczos3 if x == 0. => 1.,
                        Filter::Lanczos3 => {
                            (PI * x).sin() * (PI * x / 3.).sin() * 3. / (PI * x).powi(2)
                        }
                        Filter::Mitchell if x < 1. => ((21. * x - 36.) * x * x + 16.) / 18.,
                        Filter::Mitchell => (((-7. * x + 36.) * x - 60.) * x + 32.) / 18.,
                    } as f32;
                    sum += weight;
                    table.push([j, weight.to_bits()]);
                }
                for tap in &mut table[start..] {
                    tap[1] = (f32::from_bits(tap[1]) / sum).to_bits();
                }
            }
            table[i as usize] = [start as u32, table.len() as u32];
        }
        Self(table)
    }
    fn taps(&self, i: usize) -> impl Iterator<Item = (usize, f32)> + '_ {
        let [a, b] = self.0[i];
        self.0[a as usize..b as usize]
            .iter()
            .map(|&[j, w]| (j as usize, f32::from_bits(w)))
    }
}

/// Keep source samples until mapping succeeds so device loss can replay the
/// same frame on CPU without reopening media or changing the record clock.
pub(crate) type Pixels = std::sync::Arc<Vec<[f32; 4]>>;

pub(crate) struct Prepared {
    plan: std::sync::Arc<Plan>,
    a: Pixels,
    b: Pixels,
    blend: Blend,
    layers: Vec<Layer>,
    pending: Option<Pending<'static>>,
}
fn global_gpu() -> Option<&'static Gpu> {
    static GPU: std::sync::OnceLock<Option<Gpu>> = std::sync::OnceLock::new();
    GPU.get_or_init(|| Gpu::new().ok()).as_ref()
}
impl Prepared {
    pub(crate) fn with_layers(
        plan: std::sync::Arc<Plan>,
        a: Pixels,
        b: Pixels,
        blend: Blend,
        enabled: bool,
        layers: Vec<Layer>,
    ) -> Result<Self> {
        validate_layers(&layers)?;
        let pending = if enabled {
            global_gpu().and_then(|gpu| {
                gpu.enqueue_layers(
                    &plan,
                    &Frame {
                        a: &a,
                        b: &b,
                        blend,
                    },
                    u64::MAX,
                    Some(&a),
                    &layers,
                )
                .ok()
            })
        } else {
            None
        };
        Ok(Self {
            plan,
            a,
            b,
            blend,
            layers,
            pending,
        })
    }
    pub(crate) fn new(
        plan: std::sync::Arc<Plan>,
        a: Pixels,
        b: Pixels,
        blend: Blend,
        enabled: bool,
    ) -> Self {
        Self::with_layers(plan, a, b, blend, enabled, Vec::new()).expect("empty layers are valid")
    }
    pub(crate) fn finish(self) -> Result<RgbImage> {
        if let Some(job) = self.pending
            && let Ok(output) = job.finish()
        {
            return Ok(output.image);
        }
        self.plan.cpu_layers(
            &Frame {
                a: &self.a,
                b: &self.b,
                blend: self.blend,
            },
            &self.layers,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn plans_and_layers_accept_large_dimensions_and_counts() -> Result<()> {
        let plan = Plan::new([12000, 6000], [6000, 3000], Grade::default())?;
        assert_eq!((plan.src, plan.dst), ([12000, 6000], [6000, 3000]));
        let small = Layer {
            pixels: vec![[0.; 4]; 1].into(),
            size: [1, 1],
            x: 0,
            y: 0,
            scale: 1.,
            opacity: 1.,
        };
        let layers = vec![small; 300];
        assert_eq!(validate_layers(&layers)?, 1 + 300 * 3);
        let wide = Layer {
            pixels: vec![[0.; 4]; 1].into(),
            size: [20000, 1],
            x: 0,
            y: 0,
            scale: 1.,
            opacity: 1.,
        };
        assert!(validate_layers(&[wide]).is_err());
        Ok(())
    }
}
