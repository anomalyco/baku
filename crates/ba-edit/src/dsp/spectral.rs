//! Stereo-linked log-spectral amplitude estimator. The input clock leads the
//! presentation clock by the overlap plus the unconsumed portion of a hop.
//! Both clocks advance only in integer samples, even for non-hop-sized reads.
use realfft::{ComplexToReal, RealFftPlanner, RealToComplex, num_complex::Complex32};
use serde::{Deserialize, Serialize};
use std::sync::Arc;
use std::{cell::RefCell, f32::consts::PI, sync::LazyLock};

use wide::f32x4 as Lanes;

// Materialize vector constants at compile time. Runtime scalar splats
// inside the bin loop otherwise lower to memset_pattern16 on Apple ARM.
macro_rules! v {
    ($n:expr) => {
        const { Lanes::splat($n) }
    };
}

const N: usize = 2048;
const HOP: usize = N / 4;
pub(crate) const LOOKAHEAD: usize = N - 1;
const OVERLAP: usize = N - HOP;
const BINS: usize = N / 2 + 1;
const GROUPS: usize = BINS.div_ceil(4);
const EPS: f32 = 1e-24;

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub(super) struct Spectral {
    input: Vec<[u32; 2]>,
    sum: Vec<[u32; 2]>,
    pending: Vec<[u32; 2]>,
    bins: Vec<Bin>,
    hops: usize,
    #[serde(default)]
    active: usize,
}

// Store IEEE bits, including the decision-directed prior, across cache hits.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
struct Bin {
    first: Minimum,
    second: Minimum,
    noise: [u32; 4],
    prior: [u32; 4],
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
struct Minimum {
    smoothed: [u32; 4],
    current: [u32; 4],
    previous: [u32; 4],
}

fn load(bits: [u32; 4]) -> Lanes {
    Lanes::from_array(bits.map(f32::from_bits))
}
fn bits(v: Lanes) -> [u32; 4] {
    v.to_array().map(f32::to_bits)
}

impl Minimum {
    fn update(&mut self, power: Lanes, age: usize) -> Lanes {
        let smooth = if age == 0 {
            power
        } else {
            v!(0.8) * load(self.smoothed) + v!(0.2) * power
        };
        self.smoothed = bits(smooth);
        if age.is_multiple_of(384) {
            self.previous = if age == 0 {
                self.smoothed
            } else {
                self.current
            };
            self.current = self.smoothed;
        }
        let current = load(self.current).fast_min(smooth);
        self.current = bits(current);
        smooth / current.fast_min(load(self.previous)).fast_max(v!(EPS))
    }
}

// exp(E1(x)/2). Factor out the singular term so the common small-x
// case needs neither a log nor an exp. The polynomial is the Taylor
// expansion of exp(sum (-1)^(k+1) x^k / (2 k k!)).
fn lsa(x: Lanes) -> Lanes {
    let small = x.simd_lt(Lanes::ONE);
    let small_gain = {
        let x = x.fast_min(Lanes::ONE);

        let tail = v!(-1. / 4800.)
            + x * (v!(-1. / 8100.) + x * (v!(0.00004586325) - x * v!(0.000007071405)));
        let p =
            Lanes::ONE + x * (v!(0.5) + x * x * (v!(-1. / 72.) + x * (v!(1. / 288.) + x * tail)));
        v!(0.749306) * p / x.sqrt()
    };
    if small.all() {
        return small_gain;
    }
    let mut out = small_gain.to_array();
    for (v, x) in out.iter_mut().zip(x.to_array()) {
        if x >= 15. {
            *v = 1.;
        } else if x >= 1. {
            // Abramowitz & Stegun 5.1.56. Beyond 15 the correction
            // rounds to zero at single precision.
            let p = (((x + 8.573329) * x + 18.059017) * x + 8.634761) * x + 0.26777375;
            let q = (((x + 9.573322) * x + 25.632956) * x + 21.099653) * x + 3.958497;
            *v = (0.5 * (-x).exp() * p / (x * q)).exp();
        }
    }
    Lanes::from_array(out)
}

impl Bin {
    fn gain(&mut self, power: Lanes, background: Lanes, age: usize, floor: f32) -> Lanes {
        // IMCRA variant: second minima exclude probable signal bins from
        // the frequency smoother. Freeze adaptation on a transient.
        let contrast = self.second.update(background, age);
        let presence = ((contrast - v!(1.6)) * v!(0.5))
            .fast_max(Lanes::ZERO)
            .fast_min(Lanes::ONE);
        let mut noise = load(self.noise);
        if age == 0 {
            noise = background;
        } else {
            let speed = if age < 20 { v!(0.2) } else { v!(0.035) };
            let weight = speed * (Lanes::ONE - presence);
            noise += weight * (power - noise);
        }
        self.noise = bits(noise.fast_max(v!(EPS)));
        let post = (power / (v!(1.7) * noise).fast_max(v!(EPS)))
            .fast_max(v!(1e-10))
            .fast_min(v!(1e10));
        let prior = (v!(0.97) * load(self.prior)
            + v!(0.03) * (post - Lanes::ONE).fast_max(Lanes::ZERO))
        .fast_max(v!(1e-5));
        let w = prior / (Lanes::ONE + prior);
        let gain = (w * lsa(w * post)).fast_min(Lanes::ONE);
        self.prior = bits(gain * gain * post);
        gain.fast_max(Lanes::splat(floor))
    }
}

struct Plans {
    forward: Arc<dyn RealToComplex<f32>>,
    inverse: Arc<dyn ComplexToReal<f32>>,
    window: [f32; N],
    scale: f32,
}
static PLANS: LazyLock<Plans> = LazyLock::new(|| {
    let window = std::array::from_fn(|i| {
        ((i as f32 + 0.5) * PI / N as f32).sin() * std::f32::consts::FRAC_1_SQRT_2
    });
    let mut planner = RealFftPlanner::new();
    Plans {
        forward: planner.plan_fft_forward(N),
        inverse: planner.plan_fft_inverse(N),
        scale: scale(&window),
        window,
    }
});
fn scale(support: &[f32]) -> f32 {
    0.5 * (N as f32 / 4.) / support.iter().map(|w| w * w).sum::<f32>()
}

struct Workspace {
    time: Vec<f32>,
    scratch: Vec<Complex32>,
    channels: [Vec<Complex32>; 2],
}
thread_local! {
    static WORK: RefCell<Workspace> = RefCell::new(Workspace::new());
}

impl Workspace {
    fn new() -> Self {
        let len = PLANS
            .forward
            .get_scratch_len()
            .max(PLANS.inverse.get_scratch_len());
        Self {
            time: vec![0.; N],
            scratch: vec![Complex32::default(); len],
            channels: std::array::from_fn(|_| vec![Complex32::default(); BINS]),
        }
    }
}

impl Spectral {
    pub(super) fn render(
        &mut self,
        len: usize,
        strength: f64,
        floor: f64,
        mut read: impl FnMut(usize) -> [f64; 2],
    ) -> Vec<[f64; 2]> {
        let mut offset = if self.hops == 0 {
            0
        } else {
            OVERLAP + self.pending.len()
        };
        let mut output = Vec::with_capacity(len);
        for x in self.pending.drain(..len.min(self.pending.len())) {
            output.push(x.map(|v| f64::from(f32::from_bits(v))));
        }
        if output.len() == len {
            return output;
        }
        self.bins.resize(GROUPS, Bin::default());
        self.input.resize(N, [0; 2]);
        self.sum.resize(N, [0; 2]);
        WORK.with_borrow_mut(|work| {
            while output.len() < len {
                self.input.copy_within(HOP.., 0);
                for x in &mut self.input[OVERLAP..] {
                    *x = read(offset).map(|v| (v as f32).to_bits());
                    offset += 1;
                }
                self.transform(work, strength as f32, floor as f32);
                self.hops += 1;
                if self.hops > OVERLAP / HOP {
                    let take = (len - output.len()).min(HOP);
                    output.extend(
                        self.sum[..take]
                            .iter()
                            .map(|x| x.map(|v| f64::from(f32::from_bits(v)))),
                    );
                    self.pending.extend_from_slice(&self.sum[take..HOP]);
                }
                self.sum.copy_within(HOP.., 0);
                self.sum[OVERLAP..].fill([0; 2]);
            }
        });
        output
    }

    fn transform(&mut self, work: &mut Workspace, strength: f32, floor: f32) {
        let Plans {
            forward,
            inverse,
            window,
            scale: full_scale,
        } = &*PLANS;

        let Workspace {
            time,
            scratch,
            channels,
        } = work;
        // Only an entirely empty analysis window is a zero transform.
        // Still drain the preceding overlap and advance both clocks.
        let input: &[[u32; 2]; N] = self.input.as_slice().try_into().unwrap();
        let time: &mut [f32; N] = time.as_mut_slice().try_into().unwrap();
        if input.iter().all(|&pair| pair == [0; 2]) {
            self.active = 0;
            return;
        }
        // Mono sources are expanded to stereo at import. A shared
        // transform is exact only when the *entire* support agrees.
        let mono = input.iter().all(|p| p[0] == p[1]);
        let count = if mono { 1 } else { 2 };
        for (c, data) in channels[..count].iter_mut().enumerate() {
            // Compile two fixed-stride deinterleaves; a variable
            // channel offset otherwise blocks vectorization on ARM.
            let mut windowed = |c: usize| {
                for i in 0..N {
                    time[i] = f32::from_bits(input[i][c]) * window[i];
                }
            };
            if c == 0 {
                windowed(0)
            } else {
                windowed(1)
            }
            forward
                .process_with_scratch(time, data, scratch)
                .expect("fixed FFT dimensions");
        }
        let lead = if self.active < 3 {
            self.input
                .iter()
                .take_while(|pair| pair.iter().all(|&x| f32::from_bits(x).abs() < 1e-15))
                .count()
        } else {
            0
        };
        // Normalize by the window support since actual signal entry,
        // not the global hop clock (which includes any digital silence).
        let scale = if lead == 0 {
            *full_scale
        } else {
            scale(&window[lead.min(OVERLAP)..])
        };
        let left: &[Complex32; BINS] = channels[0].as_slice().try_into().unwrap();
        let right: &[Complex32; BINS] = channels[count - 1].as_slice().try_into().unwrap();
        let power: [f32; BINS] =
            std::array::from_fn(|k| scale * (left[k].norm_sqr() + right[k].norm_sqr()));
        let gains = self.mask(&power, lead, floor);
        // One smoothed mask serves both channels.
        let mut mask = [0.; BINS];
        let edge = |k: usize| {
            let gain = gains[k].max(smooth(&gains, k));
            1. - strength * (1. - gain)
        };
        mask[0] = edge(0);
        mask[BINS - 1] = edge(BINS - 1);
        for i in 1..BINS - 1 {
            let smoothed = 0.25 * (gains[i - 1] + 2. * gains[i] + gains[i + 1]);
            mask[i] = 1. - strength * (1. - gains[i].max(smoothed));
        }
        let sum: &mut [[u32; 2]; N] = self.sum.as_mut_slice().try_into().unwrap();
        for (c, data) in channels[..count].iter_mut().enumerate() {
            for (v, gain) in data.iter_mut().zip(&mask) {
                *v *= *gain;
            }
            inverse
                .process_with_scratch(data, time, scratch)
                .expect("fixed FFT dimensions");
            let mut overlap_add = |ch: usize| {
                for i in 0..N {
                    let add = time[i] * window[i] / N as f32;
                    sum[i][ch] = (f32::from_bits(sum[i][ch]) + add).to_bits();
                }
            };
            if c == 0 {
                overlap_add(0);
            }
            if c == 1 || mono {
                overlap_add(1);
            }
        }
    }

    fn mask(&mut self, power: &[f32; BINS], lead: usize, floor: f32) -> [f32; BINS] {
        // Once bootstrapped, a single non-negligible bin proves the
        // nonnegative sum clears EPS. Keep the original ordered sum
        // for quiet hops and the bootstrap flatness calculation.
        let total = if self.active != 0 && power.iter().any(|&p| p >= EPS) {
            EPS
        } else {
            power.iter().sum::<f32>()
        };
        if total < EPS {
            self.active = 0;
            return [1.; BINS];
        }
        if self.active == 0 {
            // Bootstrap only on diffuse audio. A partial hop, isolated
            // transient or tonal attack is not a noise profile. Flatness is
            // geometric/arithmetical mean power; use crest for flat impulses.
            let mean = total / BINS as f32;
            let flatness =
                (power.iter().map(|&p| p.max(EPS).ln()).sum::<f32>() / BINS as f32).exp() / mean;
            let mut peak = 0f32;
            let mut energy = 0.;
            for pair in &self.input[lead..] {
                let p = pair.iter().map(|&v| f32::from_bits(v).powi(2)).sum::<f32>();
                peak = peak.max(p);
                energy += p;
            }
            if lead > OVERLAP || flatness < 0.12 || peak * (N - lead) as f32 > 64. * energy {
                return [1.; BINS];
            }
            self.bins.fill(Bin::default());
        }
        let age = self.active;
        self.active += 1;
        // Four adjacent bins share the hop clock, never their estimator
        // history. Replicate edges for smoothing; exclude padding from the
        // quiet-neighbour average, including the final partial vector.
        const LEN: usize = 4 * GROUPS + 2;
        let mut padded = [0.; LEN];
        padded[1..=BINS].copy_from_slice(power);
        padded[0] = power[0];
        padded[BINS + 1] = power[BINS - 1];
        let mut quiet = [0.; LEN];
        let mut counts = [0.; LEN];
        let four = |a: &[f32; LEN], k: usize| Lanes::from_array(a[k..k + 4].try_into().unwrap());
        let smooth = |k| {
            v!(0.25) * (four(&padded, k) + v!(2.) * four(&padded, k + 1) + four(&padded, k + 2))
        };
        for (i, b) in self.bins.iter_mut().enumerate() {
            let k = 4 * i;
            let mask = b.first.update(smooth(k), age).simd_lt(v!(3.));
            quiet[k + 1..k + 5].copy_from_slice(&(mask & four(&padded, k + 1)).to_array());
            counts[k + 1..k + 5].copy_from_slice(&(mask & Lanes::ONE).to_array());
        }
        quiet[BINS + 1] = 0.;
        counts[BINS + 1] = 0.;
        let mut gains = [0.; 4 * GROUPS];
        for (i, b) in self.bins.iter_mut().enumerate() {
            let k = 4 * i;
            let sum = |a| four(a, k) + four(a, k + 1) + four(a, k + 2);
            let count = sum(&counts);
            let background = count
                .simd_gt(Lanes::ZERO)
                .select(sum(&quiet) / count.fast_max(Lanes::ONE), smooth(k));
            let gain = b.gain(four(&padded, k + 1), background, age, floor);
            gains[k..k + 4].copy_from_slice(&gain.to_array());
        }
        gains[..BINS].try_into().unwrap()
    }
}

fn smooth(values: &[f32; BINS], k: usize) -> f32 {
    0.25 * (values[k.saturating_sub(1)] + 2. * values[k] + values[(k + 1).min(BINS - 1)])
}
