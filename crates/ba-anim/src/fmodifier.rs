//! Blender 5.3 value F-Modifiers (`fmodifier.cc`). Only stacks made entirely
//! of non-legacy Noise modifiers are decoded; any other stack leaves the
//! curve value as the keyframes produced it.
//!
//! Float widths follow `fcm_noise_evaluate` and `blender::noise` so the
//! result matches bit for bit.
use ba_data_abi::blend::{
    Blend,
    rig::{Action, FCurve},
};
use std::collections::HashMap;

const FMODIFIER_TYPE_NOISE: i64 = 5;
const FMODIFIER_FLAG_DISABLED: i32 = 1 << 0;
const FMODIFIER_FLAG_MUTED: i32 = 1 << 3;
const FMODIFIER_FLAG_RANGERESTRICT: i32 = 1 << 4;
const FMODIFIER_FLAG_USEINFLUENCE: i32 = 1 << 5;

/// One `FModifier` of type Noise with its `FMod_Noise` settings.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Noise {
    pub flag: i32,
    pub influence: f32,
    pub sfra: f32,
    pub efra: f32,
    pub blendin: f32,
    pub blendout: f32,
    pub size: f32,
    pub strength: f32,
    pub phase: f32,
    pub offset: f32,
    pub roughness: f32,
    pub lacunarity: f32,
    pub depth: i16,
    pub modification: i16,
}

/// Full Blender 5.3 F-Modifier stack for an F-Curve (Generator, FnGenerator,
/// Envelope, Cycles, Noise including legacy, Limits, and Stepped).
#[derive(Clone, Debug)]
pub struct ModifierStack(pub(crate) crate::driver::DriverModifiers);

impl ModifierStack {
    /// Construct a modifier stack from non-legacy Noise modifiers.
    pub fn from_noise(noise: Vec<Noise>) -> Self {
        Self(crate::driver::DriverModifiers::from_noise(noise))
    }

    /// Extract the underlying Noise list when every entry is a non-legacy Noise modifier.
    pub fn as_noise(&self) -> Option<Vec<Noise>> {
        self.0.as_noise()
    }

    /// Evaluate `curve` at `frame` with this modifier stack applied.
    pub fn evaluate(&self, curve: &FCurve, frame: f32) -> anyhow::Result<f32> {
        self.0.evaluate_fcurve(curve, frame)
    }
}

/// Read the full F-Modifier stack of `curve` from `file`.
pub fn modifier_stack(file: &Blend<'_>, curve: &FCurve) -> Option<ModifierStack> {
    let v = file.get(curve.old)?;
    if v.ty() != "FCurve" || v.int("array_index") != i64::from(curve.array_index) {
        return None;
    }
    for m in v.list("modifiers") {
        if m.ty() != "FModifier" || m.follow("data").is_none() {
            return None;
        }
    }
    crate::driver::DriverModifiers::read(v)
        .map(ModifierStack)
        .or_else(|| noise_stack(file, curve).map(ModifierStack::from_noise))
}

/// F-Modifier stacks keyed by the address of their F-Curve block.
pub type Stacks = HashMap<u64, ModifierStack>;

/// The modifier stack of `curve` when every entry is a supported Noise.
pub fn noise_stack(file: &Blend<'_>, curve: &FCurve) -> Option<Vec<Noise>> {
    let v = file.get(curve.old)?;
    if v.ty() != "FCurve" || v.int("array_index") != i64::from(curve.array_index) {
        return None;
    }
    let mut stack = Vec::new();
    for modifier in v.list("modifiers") {
        if modifier.ty() != "FModifier" {
            return None;
        }
        let data = modifier.follow("data")?;
        if modifier.int("type") == 4 && data.ty() == "FMod_Cycles" {
            // CYCLES is handled in the time/offset pass; do not discard Noise.
            continue;
        }
        if modifier.int("type") != FMODIFIER_TYPE_NOISE
            || data.ty() != "FMod_Noise"
            || data.int("legacy_noise") != 0
        {
            return None;
        }
        stack.push(Noise {
            flag: i32::try_from(modifier.int("flag")).ok()?,
            influence: modifier.float("influence"),
            sfra: modifier.float("sfra"),
            efra: modifier.float("efra"),
            blendin: modifier.float("blendin"),
            blendout: modifier.float("blendout"),
            size: data.float("size"),
            strength: data.float("strength"),
            phase: data.float("phase"),
            offset: data.float("offset"),
            roughness: data.float("roughness"),
            lacunarity: data.float("lacunarity"),
            depth: i16::try_from(data.int("depth")).ok()?,
            modification: i16::try_from(data.int("modification")).ok()?,
        });
    }
    (!stack.is_empty()).then_some(stack)
}

/// The supported stacks of every F-Curve in `actions`, all read from `file`.
pub fn stacks<'a>(file: &Blend<'_>, actions: impl IntoIterator<Item = &'a Action>) -> Stacks {
    actions
        .into_iter()
        .flat_map(Action::all_fcurves)
        .filter_map(|c| Some((c.old, modifier_stack(file, c)?)))
        .collect()
}

/// `evaluate_value_fmodifiers()` for a stack of Noise modifiers.
pub fn evaluate_value(stack: &[Noise], mut cvalue: f32, evaltime: f32) -> f32 {
    for m in stack {
        if m.flag & FMODIFIER_FLAG_RANGERESTRICT != 0 && !(m.sfra <= evaltime && m.efra >= evaltime)
        {
            continue;
        }
        if m.flag & (FMODIFIER_FLAG_DISABLED | FMODIFIER_FLAG_MUTED) != 0 {
            continue;
        }
        let nval = m.value(cvalue, evaltime);
        let influence = m.influence(evaltime);
        cvalue = influence * nval + (1.0 - influence) * cvalue;
    }
    cvalue
}

impl Noise {
    pub(crate) fn value(&self, cvalue: f32, evaltime: f32) -> f32 {
        let scale = if self.size == 0.0 {
            0.0
        } else {
            (1.0 / f64::from(self.size)) as f32
        };
        let noise = perlin_fbm(
            [(evaltime - self.offset) * scale + 0.618_034, self.phase],
            f32::from(self.depth),
            self.roughness,
            self.lacunarity,
        );
        match self.modification {
            1 => cvalue + noise * self.strength,
            2 => cvalue - noise * self.strength,
            3 => cvalue * noise * self.strength,
            _ => cvalue + (noise - 0.5) * self.strength,
        }
    }

    fn influence(&self, evaltime: f32) -> f32 {
        let influence = if self.flag & FMODIFIER_FLAG_USEINFLUENCE != 0 {
            self.influence
        } else {
            1.0
        };
        if self.flag & FMODIFIER_FLAG_RANGERESTRICT != 0 {
            if evaltime < self.sfra || evaltime > self.efra {
                return 0.0;
            }
            if self.blendin != 0.0 && evaltime >= self.sfra && evaltime <= self.sfra + self.blendin
            {
                let (a, b) = (self.sfra, self.sfra + self.blendin);
                return influence * (evaltime - a) / (b - a);
            }
            if self.blendout != 0.0
                && evaltime <= self.efra
                && evaltime >= self.efra - self.blendout
            {
                let (a, b) = (self.efra, self.efra - self.blendout);
                return influence * (evaltime - a) / (b - a);
            }
        }
        influence
    }
}

fn hash(kx: u32, ky: u32) -> u32 {
    let mut c = 0xdead_beef_u32.wrapping_add((2 << 2) + 13);
    let mut a = c.wrapping_add(kx);
    let mut b = c.wrapping_add(ky);
    for (i, k) in [14, 11, 25, 16, 4, 14, 24].into_iter().enumerate() {
        match i % 3 {
            0 => c = (c ^ b).wrapping_sub(b.rotate_left(k)),
            1 => a = (a ^ c).wrapping_sub(c.rotate_left(k)),
            _ => b = (b ^ a).wrapping_sub(a.rotate_left(k)),
        }
    }
    c
}

fn fade(t: f32) -> f32 {
    let d = f64::from(t);
    (f64::from(t * t * t) * (d * (d * 6.0 - 15.0) + 10.0)) as f32
}

fn grad(hash: u32, x: f32, y: f32) -> f32 {
    let h = hash & 7;
    let (u, v) = if h < 4 { (x, 2.0 * y) } else { (y, 2.0 * x) };
    (if h & 1 != 0 { -u } else { u }) + if h & 2 != 0 { -v } else { v }
}

fn perlin_signed(p: [f32; 2]) -> f32 {
    let [x, y] = p.map(|v| v % 100_000.0 + if v.abs() >= 1_000_000.0 { 0.5 } else { 0.0 });
    let (xf, yf) = (x.floor(), y.floor());
    let (ix, iy) = (xf as i32 as u32, yf as i32 as u32);
    let (fx, fy) = (x - xf, y - yf);
    let (u, v) = (fade(fx), fade(fy));
    let u1 = (1.0 - f64::from(u)) as f32;
    let corner = |dx: u32, dy: u32| {
        grad(
            hash(ix.wrapping_add(dx), iy.wrapping_add(dy)),
            fx - dx as f32,
            fy - dy as f32,
        )
    };
    let low = corner(0, 0) * u1 + corner(1, 0) * u;
    let high = corner(0, 1) * u1 + corner(1, 1) * u;
    ((1.0 - f64::from(v)) * f64::from(low) + f64::from(v * high)) as f32 * 0.6616
}

/// `noise::perlin_fbm<float2>` with normalization.
fn perlin_fbm(p: [f32; 2], detail: f32, roughness: f32, lacunarity: f32) -> f32 {
    let (mut fscale, mut amp, mut maxamp, mut sum) = (1.0f32, 1.0f32, 0.0f32, 0.0f32);
    for _ in 0..=detail as i32 {
        let t = perlin_signed(p.map(|v| fscale * v));
        sum += t * amp;
        maxamp += amp;
        amp *= roughness;
        fscale *= lacunarity;
    }
    // `FMod_Noise::depth` is a short, so the fractional octave never runs.
    // A negative depth runs no octave and divides zero by zero, as in Blender.
    0.5 * sum / maxamp + 0.5
}
