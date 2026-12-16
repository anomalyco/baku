//! Ordered stereo inserts, before the cue fader or the master loudness pass.
//! Coefficients are block-local; only the delay elements cross a cache boundary.
mod spectral;
pub(crate) use spectral::LOOKAHEAD;
#[cfg(test)]
mod tests;

use anyhow::{Result, ensure};
use serde::{Deserialize, Serialize};
use std::f64::consts::TAU;

const RATE: f64 = crate::mix::SAMPLE_RATE as f64;

#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Detector {
    #[default]
    Rms,
    Peak,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Mode {
    #[default]
    Spectral,
}

fn two() -> u8 {
    2
}
fn one() -> u8 {
    1
}
fn center() -> f32 {
    6500.
}
fn bandwidth() -> f32 {
    2.
}
fn strength() -> f32 {
    0.8
}
fn floor() -> f32 {
    -24.
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum Fx {
    Highpass {
        hz: f32,
        #[serde(default = "two")]
        order: u8,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        q: Option<f32>,
    },
    Lowpass {
        hz: f32,
        #[serde(default = "two")]
        order: u8,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        q: Option<f32>,
    },
    Bandpass {
        hz: f32,
        q: f32,
    },
    Notch {
        hz: f32,
        q: f32,
        #[serde(default = "one")]
        harmonics: u8,
    },
    Peaking {
        hz: f32,
        q: f32,
        gain_db: f32,
    },
    LowShelf {
        hz: f32,
        q: f32,
        gain_db: f32,
    },
    HighShelf {
        hz: f32,
        q: f32,
        gain_db: f32,
    },
    Gate {
        threshold_db: f32,
        ratio: f32,
        floor_db: f32,
        attack_ms: f32,
        hold_ms: f32,
        release_ms: f32,
        hysteresis_db: f32,
    },
    Compressor {
        threshold_db: f32,
        ratio: f32,
        #[serde(default)]
        knee_db: f32,
        attack_ms: f32,
        release_ms: f32,
        #[serde(default)]
        makeup_db: f32,
        #[serde(default)]
        detector: Detector,
    },
    Deesser {
        #[serde(default = "center")]
        hz: f32,
        #[serde(default = "bandwidth")]
        q: f32,
        threshold_db: f32,
        ratio: f32,
        max_reduction_db: f32,
        attack_ms: f32,
        release_ms: f32,
    },
    SoftClip {
        #[serde(default)]
        drive_db: f32,
        #[serde(default)]
        ceiling_db: f32,
    },
    Denoise {
        #[serde(default)]
        mode: Mode,
        #[serde(default = "strength")]
        strength: f32,
        #[serde(default = "floor")]
        floor_db: f32,
    },
}

impl Fx {
    pub(crate) fn looks_ahead(&self) -> bool {
        matches!(self, Fx::Denoise { strength, .. } if *strength > 0.)
    }
}

pub(crate) fn validate(fx: &[Fx]) -> Result<()> {
    use Fx::*;
    let frequency = |hz: f32| (1.0..=23999.).contains(&hz);
    let quality = |q: f32| (0.1..=100.).contains(&q);
    let gain = |db: f32| (-24.0..=24.).contains(&db);
    let dynamics = |t: f32, r: f32, a: f32, d: f32| {
        (-120.0..=0.).contains(&t)
            && (1.0..=100.).contains(&r)
            && (0.01..=10000.).contains(&a)
            && (0.01..=10000.).contains(&d)
    };
    ensure!(fx.len() <= 16, "at most 16 inserts per fx chain");
    let mut spectral = false;
    for (i, &effect) in fx.iter().enumerate() {
        let valid = match effect {
            Highpass { hz, order, q } | Lowpass { hz, order, q } => {
                frequency(hz)
                    && match order {
                        2 => q.is_none_or(quality),
                        4 => q.is_none(),
                        _ => false,
                    }
            }
            Bandpass { hz, q } => frequency(hz) && quality(q),
            Notch { hz, q, harmonics } => {
                frequency(hz)
                    && quality(q)
                    && (1..=6).contains(&harmonics)
                    && f64::from(hz) * f64::from(harmonics) < RATE / 2.
            }
            Peaking { hz, q, gain_db }
            | LowShelf { hz, q, gain_db }
            | HighShelf { hz, q, gain_db } => frequency(hz) && quality(q) && gain(gain_db),
            Gate {
                threshold_db,
                ratio,
                floor_db,
                attack_ms,
                hold_ms,
                release_ms,
                hysteresis_db,
            } => {
                dynamics(threshold_db, ratio, attack_ms, release_ms)
                    && (-120.0..=0.).contains(&floor_db)
                    && (0.0..=10000.).contains(&hold_ms)
                    && (0.0..=36.).contains(&hysteresis_db)
            }
            Compressor {
                threshold_db,
                ratio,
                knee_db,
                attack_ms,
                release_ms,
                makeup_db,
                ..
            } => {
                dynamics(threshold_db, ratio, attack_ms, release_ms)
                    && (0.0..=48.).contains(&knee_db)
                    && gain(makeup_db)
            }
            Deesser {
                hz,
                q,
                threshold_db,
                ratio,
                max_reduction_db,
                attack_ms,
                release_ms,
            } => {
                frequency(hz)
                    && quality(q)
                    && dynamics(threshold_db, ratio, attack_ms, release_ms)
                    && (0.0..=60.).contains(&max_reduction_db)
            }
            SoftClip {
                drive_db,
                ceiling_db,
            } => gain(drive_db) && (-60.0..=0.).contains(&ceiling_db),
            Denoise {
                strength, floor_db, ..
            } => {
                ensure!(!spectral, "only one denoise per fx chain");
                spectral = true;
                (0.0..=1.).contains(&strength) && (-80.0..=0.).contains(&floor_db)
            }
        };
        ensure!(valid, "invalid fx[{i}]: {effect:?}");
    }
    Ok(())
}

fn linear(db: f64) -> f64 {
    if db == 0. { 1. } else { 10f64.powf(db / 20.) }
}
fn pole(ms: f32) -> f64 {
    (-1000. / (RATE * f64::from(ms))).exp()
}
fn normal(x: f64) -> f64 {
    if x.abs() < 1e-30 { 0. } else { x }
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub(crate) struct Chain {
    stages: Vec<Memory>,
    spectral: spectral::Spectral,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
struct Memory {
    z: [[u64; 2]; 2],
    level: u64,
    reduction: u64,
    held: u32,
    open: bool,
}

// RBJ audio equalizer cookbook, alpha = sin(w0)/(2Q), a0 normalized.
// The transposed direct form II accumulators stay f64 down to DC.
struct Biquad {
    b: [f64; 3],
    a: [f64; 2],
}
impl Biquad {
    fn new(effect: Fx, hz: f64, q: f64) -> Self {
        use Fx::*;
        let (s, c) = (TAU * hz / RATE).sin_cos();
        let alpha = s / (2. * q);
        let a = [1. + alpha, -2. * c, 1. - alpha];
        let (b, [a0, a1, a2]) = match effect {
            Lowpass { .. } => ([(1. - c) / 2., 1. - c, (1. - c) / 2.], a),
            Highpass { .. } => ([(1. + c) / 2., -1. - c, (1. + c) / 2.], a),
            Bandpass { .. } | Deesser { .. } => ([alpha, 0., -alpha], a),
            Notch { .. } => ([1., -2. * c, 1.], a),
            Peaking { gain_db, .. } => {
                let g = linear(f64::from(gain_db) / 2.);
                (
                    [1. + alpha * g, -2. * c, 1. - alpha * g],
                    [1. + alpha / g, -2. * c, 1. - alpha / g],
                )
            }
            LowShelf { gain_db, .. } | HighShelf { gain_db, .. } => {
                let g = linear(f64::from(gain_db) / 2.);
                let sign = if matches!(effect, LowShelf { .. }) {
                    1.
                } else {
                    -1.
                };
                let (p, m, r) = (g + 1., g - 1., 2. * g.sqrt() * alpha);
                let b = p - sign * m * c;
                let a = p + sign * m * c;
                (
                    [g * (b + r), 2. * g * (sign * m - p * c), g * (b - r)],
                    [a + r, -2. * (sign * m + p * c), a - r],
                )
            }
            _ => unreachable!(),
        };
        Self {
            b: b.map(|x| x / a0),
            a: [a1 / a0, a2 / a0],
        }
    }

    fn tick(&self, mut input: [f64; 2], state: &mut Memory) -> [f64; 2] {
        for (v, z) in input.iter_mut().zip(&mut state.z) {
            let y = normal(self.b[0] * *v + f64::from_bits(z[0]));
            z[0] = normal(self.b[1] * *v - self.a[0] * y + f64::from_bits(z[1])).to_bits();
            z[1] = normal(self.b[2] * *v - self.a[1] * y).to_bits();
            *v = y;
        }
        input
    }
}

fn compression(over: f64, ratio: f32, knee: f32) -> f64 {
    let k = f64::from(knee);
    let slope = 1. - 1. / f64::from(ratio);
    if over <= -k / 2. {
        0.
    } else if over >= k / 2. {
        slope * over
    } else {
        slope * (over + k / 2.).powi(2) / (2. * k)
    }
}

struct Dynamics {
    effect: Fx,
    attack: f64,
    release: f64,
    detector: f64,
    band: Option<Biquad>,
}
impl Dynamics {
    fn tick(&self, x: [f64; 2], m: &mut Memory) -> [f64; 2] {
        use Fx::*;
        let band = self.band.as_ref().map(|b| b.tick(x, m));
        let [l, r] = band.unwrap_or(x);
        let peak = l.abs().max(r.abs());
        let previous = f64::from_bits(m.level);
        let power = if matches!(
            self.effect,
            Compressor {
                detector: Detector::Peak,
                ..
            }
        ) {
            (peak * peak).max(self.detector * previous)
        } else {
            self.detector * previous + (1. - self.detector) * peak * peak
        };
        m.level = normal(power).to_bits();
        let db = 10. * power.max(1e-24).log10();
        let (target, makeup) = match self.effect {
            Gate {
                threshold_db,
                ratio,
                hold_ms,
                hysteresis_db,
                floor_db,
                ..
            } => {
                let under = f64::from(threshold_db) - db;
                if under <= 0. || (m.open && under <= f64::from(hysteresis_db)) {
                    m.open = true;
                    m.held = (hold_ms * 48.).round() as u32;
                } else if m.held > 0 {
                    m.held -= 1;
                } else {
                    m.open = false;
                }
                (
                    if m.open {
                        0.
                    } else {
                        (under * f64::from(ratio - 1.)).min(-f64::from(floor_db))
                    },
                    0.,
                )
            }
            Compressor {
                threshold_db,
                ratio,
                knee_db,
                makeup_db,
                ..
            } => (
                compression(db - f64::from(threshold_db), ratio, knee_db),
                f64::from(makeup_db),
            ),
            Deesser {
                threshold_db,
                ratio,
                max_reduction_db,
                ..
            } => (
                compression(db - f64::from(threshold_db), ratio, 0.)
                    .min(f64::from(max_reduction_db)),
                0.,
            ),
            _ => unreachable!(),
        };
        let previous = f64::from_bits(m.reduction);
        // Branch on the reduction actually reached, not an instantaneous
        // latch ahead of the attack. For a gate, attack opens the gain.
        let attacking = if matches!(self.effect, Gate { .. }) {
            target < previous
        } else {
            target > previous
        };
        let c = if attacking { self.attack } else { self.release };
        let reduction = target + c * (previous - target);
        m.reduction = normal(reduction).to_bits();
        let gain = linear(makeup - reduction);
        if let Some([l, r]) = band {
            [x[0] + (gain - 1.) * l, x[1] + (gain - 1.) * r]
        } else {
            x.map(|v| v * gain)
        }
    }
}

enum Stage {
    Filter(Biquad),
    Dynamics(Dynamics),
    Clip { drive: f64, ceiling: f64 },
}
fn compile(fx: &[Fx]) -> Vec<Stage> {
    use Fx::*;
    let mut stages = Vec::new();
    for &effect in fx {
        let mut add = |hz, q| stages.push(Stage::Filter(Biquad::new(effect, hz, q)));
        match effect {
            Highpass { hz, order, q } | Lowpass { hz, order, q } => {
                for i in 0..order / 2 {
                    let angle =
                        std::f64::consts::PI * f64::from(2 * i + 1) / (2. * f64::from(order));
                    add(f64::from(hz), q.map_or(0.5 / angle.cos(), f64::from));
                }
            }
            Notch { hz, q, harmonics } => {
                for n in 1..=harmonics {
                    add(f64::from(hz) * f64::from(n), f64::from(q));
                }
            }
            Bandpass { hz, q }
            | Peaking { hz, q, .. }
            | LowShelf { hz, q, .. }
            | HighShelf { hz, q, .. } => add(f64::from(hz), f64::from(q)),
            Gate {
                attack_ms,
                release_ms,
                ..
            }
            | Compressor {
                attack_ms,
                release_ms,
                ..
            }
            | Deesser {
                attack_ms,
                release_ms,
                ..
            } => {
                let band = if let Deesser { hz, q, .. } = effect {
                    Some(Biquad::new(effect, f64::from(hz), f64::from(q)))
                } else {
                    None
                };
                stages.push(Stage::Dynamics(Dynamics {
                    effect,
                    attack: pole(attack_ms),
                    release: pole(release_ms),
                    detector: pole(5.),
                    band,
                }));
            }
            SoftClip {
                drive_db,
                ceiling_db,
            } => stages.push(Stage::Clip {
                drive: linear(f64::from(drive_db)),
                ceiling: linear(f64::from(ceiling_db)),
            }),
            Denoise { .. } => {}
        }
    }
    stages
}

fn tick(stages: &[Stage], memory: &mut [Memory], mut x: [f64; 2]) -> [f64; 2] {
    for (stage, m) in stages.iter().zip(memory) {
        x = match stage {
            Stage::Filter(b) => b.tick(x, m),
            Stage::Dynamics(d) => d.tick(x, m),
            Stage::Clip { drive, ceiling } => x.map(|v| ceiling * (v * drive / ceiling).tanh()),
        };
    }
    x
}

#[cfg(test)]
thread_local! {
    pub(crate) static RENDERS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

impl Chain {
    pub(crate) fn render(
        &mut self,
        fx: &[Fx],
        len: usize,
        read: impl Fn(usize) -> Option<[f64; 2]>,
    ) -> Result<Vec<[f64; 2]>> {
        #[cfg(test)]
        RENDERS.with(|n| n.set(n.get() + 1));
        validate(fx)?;
        let split = fx.iter().position(Fx::looks_ahead).unwrap_or(fx.len());
        let before = compile(&fx[..split]);
        let after = compile(&fx[split..]);
        if self.stages.is_empty() {
            self.stages = before
                .iter()
                .chain(&after)
                .map(|stage| {
                    let mut m = Memory::default();
                    if let Stage::Dynamics(Dynamics {
                        effect: Fx::Gate { floor_db, .. },
                        ..
                    }) = stage
                    {
                        m.reduction = (-f64::from(*floor_db)).to_bits();
                    }
                    m
                })
                .collect();
        }
        ensure!(
            self.stages.len() == before.len() + after.len(),
            "incompatible insert checkpoint"
        );
        let (pre, post) = self.stages.split_at_mut(before.len());
        let source = |i| {
            let Some(x) = read(i) else { return [0.; 2] };
            if before.is_empty() {
                x
            } else {
                tick(&before, pre, x)
            }
        };
        let mut output: Vec<_> = if let Some(&Fx::Denoise {
            strength, floor_db, ..
        }) = fx.get(split)
        {
            self.spectral.render(
                len,
                f64::from(strength),
                linear(f64::from(floor_db)),
                source,
            )
        } else {
            (0..len).map(source).collect()
        };
        if !after.is_empty() {
            for x in &mut output {
                *x = tick(&after, post, *x);
            }
        }
        for x in &output {
            ensure!(
                x.iter().all(|v| v.abs() <= f64::from(f32::MAX)),
                "fx overflow"
            );
        }
        Ok(output)
    }
}
