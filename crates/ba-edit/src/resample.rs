//! Offline, zero-phase conversion onto the edit clock. Absolute integer
//! positions avoid drift and make phase independent of decoder packet sizes.
use crate::time::SAMPLE_RATE;
use anyhow::{Result, ensure};
use std::f64::consts::PI;

fn gcd(mut a: u32, mut b: u32) -> u32 {
    while b != 0 {
        (a, b) = (b, a % b);
    }
    a
}

// Blackman-Harris windowed sinc. Widen the kernel in source frames when
// downsampling so the stop band starts by the destination Nyquist limit.
// Use libm rather than platform math libraries for identical coefficients.
fn kernel(radius: usize, cutoff: f64, phase: f64) -> Vec<f64> {
    let mut taps: Vec<_> = (0..2 * radius)
        .map(|i| {
            let x = PI * (i as f64 + 1. - radius as f64 - phase);
            let a = x / radius as f64;
            let w = 0.35875
                + 0.48829 * libm::cos(a)
                + 0.14128 * libm::cos(2. * a)
                + 0.01168 * libm::cos(3. * a);
            if x == 0. {
                cutoff
            } else {
                w * libm::sin(cutoff * x) / x
            }
        })
        .collect();
    let gain: f64 = taps.iter().sum();
    for tap in &mut taps {
        *tap /= gain;
    }
    taps
}

// Tile four successive stereo outputs, not four partial sums. Each lane
// consumes its taps left to right, exactly as in the scalar edge path.
// Align weights to a sliding window of four consecutive input pairs:
// near a repeated/skipped sample one column starts a tap later.
struct Tile {
    offset: usize,
    weights: Vec<[f64; 4]>,
}

impl Tile {
    fn new(i: u64, rate: u64, bank: &[Vec<f64>]) -> Self {
        let hz = u64::from(SAMPLE_RATE);
        let phases = (bank.len() - 1) as u64;
        let pos = i * rate;
        let shifts: [usize; 4] =
            std::array::from_fn(|j| (((pos % hz) + j as u64 * rate) / hz) as usize + 3 - j);
        let min = *shifts.iter().min().unwrap();
        let len = bank[0].len() + shifts.iter().max().unwrap() - min;
        let mut weights = vec![[0.; 4]; len];
        for (j, shift) in shifts.into_iter().enumerate() {
            let k = ((pos + j as u64 * rate) % hz * phases / hz) as usize;
            for (row, &tap) in weights[shift - min..].iter_mut().zip(&bank[k]) {
                row[j] = tap;
            }
        }
        Self {
            offset: 3 - min,
            weights,
        }
    }

    #[inline]
    fn dot(&self, input: &[[f32; 2]]) -> [f32; 8] {
        use wide::f64x2;
        let mut sums = [f64x2::ZERO; 4];
        for (samples, weights) in input.windows(4).zip(&self.weights) {
            for j in 0..4 {
                let pair = f64x2::from_array(samples[j].map(f64::from));
                sums[j] += pair * f64x2::splat(weights[j]);
            }
        }
        std::array::from_fn(|i| sums[i / 2].to_array()[i % 2] as f32)
    }
}

struct Bank {
    kernels: Vec<Vec<f64>>,
    tiles: Vec<Tile>,
}

impl Bank {
    fn new(rate: u32, radius: usize, scale: f64) -> Self {
        let count = SAMPLE_RATE / gcd(SAMPLE_RATE, rate);
        let phases = count.min(512);
        let kernels: Vec<_> = (0..=phases)
            .map(|i| kernel(radius, 0.92 / scale, f64::from(i) / f64::from(phases)))
            .collect();
        let tiles = if count == phases {
            (0..phases / gcd(phases, 4))
                .map(|i| Tile::new(u64::from(i) * 4, u64::from(rate), &kernels))
                .collect()
        } else {
            Vec::new()
        };
        Self { kernels, tiles }
    }
}

pub(crate) fn stereo(input: &[f32], rate: u32) -> Result<Vec<f32>> {
    let input = input.as_chunks::<2>().0;
    let hz = u64::from(SAMPLE_RATE);
    let frames = ((input.len() as u64 * hz + u64::from(rate / 2)) / u64::from(rate)).max(1);
    let scale = (f64::from(rate) / f64::from(SAMPLE_RATE)).max(1.);
    let radius = (48. * scale).ceil() as usize;
    // Common rates (e.g. 160 phases for 44.1 kHz) use exact phases.
    // Interpolate adjacent kernels for unusual ratios to bound table size.
    static CD: std::sync::OnceLock<Bank> = std::sync::OnceLock::new();
    let make = || Bank::new(rate, radius, scale);
    let owned;
    let table = if rate == 44_100 {
        CD.get_or_init(make)
    } else {
        owned = make();
        &owned
    };
    let bank = &table.kernels;
    let phases = (bank.len() - 1) as u64;
    let mut out = Vec::new();
    out.try_reserve_exact(usize::try_from(frames * 2)?)?;
    let mut i = 0;
    while i < frames {
        let pos = i * u64::from(rate);
        let center = (pos / hz) as usize;
        if !table.tiles.is_empty() && i.is_multiple_of(4) && i + 4 <= frames {
            let tile = &table.tiles[(i / 4) as usize % table.tiles.len()];
            if let Some(start) = (center + 1).checked_sub(radius + tile.offset)
                && let Some(window) = input.get(start..start + tile.weights.len() + 3)
            {
                out.extend(tile.dot(window));
                i += 4;
                continue;
            }
        }
        i += 1;
        let phase = (pos % hz) * phases;
        let k = (phase / hz) as usize;
        let frac = (phase % hz) as f64 / hz as f64;
        // Zero extension at both ends, no extra delay or filter tail.
        let start = (center + 1).saturating_sub(radius);
        let skip = radius.saturating_sub(center + 1);
        let samples = &input[start..(center + radius + 1).min(input.len())];
        let mut sum = [0.; 2];
        for (j, pair) in samples.iter().enumerate() {
            let w = bank[k][skip + j];
            let w = w + frac * (bank[k + 1][skip + j] - w);
            sum[0] += w * f64::from(pair[0]);
            sum[1] += w * f64::from(pair[1]);
        }
        out.extend(sum.map(|s| s as f32));
    }
    ensure!(out.iter().all(|s| s.is_finite()), "invalid resampled PCM");
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use rustfft::{FftPlanner, num_complex::Complex};

    #[test]
    fn tone_and_alias_rejection() -> Result<()> {
        let fft = FftPlanner::<f64>::new().plan_fft_forward(48_000);
        for rate in [44_100, 96_000] {
            // Interior 1 s of the record gives 1 Hz bins without edge
            // transients. At 96 kHz also inject a full-level 31 kHz tone:
            // an unfiltered decimator would fold this back to 17 kHz.
            let input: Vec<_> = (0..rate * 11 / 10)
                .flat_map(|i| {
                    let phase = 2. * PI * f64::from(i) / f64::from(rate);
                    let tone = (phase * 1000.).sin();
                    let high = if rate == 96000 {
                        (phase * 31000.).sin()
                    } else {
                        0.
                    };
                    [(0.45 * (tone + high)) as f32, 0.]
                })
                .collect();
            let pcm = stereo(&input, rate)?;
            assert_eq!(pcm.len(), 2 * 52_800);
            assert!(pcm.iter().skip(1).step_by(2).all(|&v| v == 0.));
            let mut bins: Vec<_> = pcm[4800..100_800]
                .iter()
                .step_by(2)
                .map(|&x| Complex::new(f64::from(x), 0.))
                .collect();
            fft.process(&mut bins);
            let power = |i: usize| bins[i].norm_sqr();
            let peak = (0..=24000)
                .max_by(|&a, &b| power(a).total_cmp(&power(b)))
                .unwrap();
            let spur = (0..=24000)
                .filter(|&i| i != peak)
                .map(power)
                .fold(0., f64::max);
            let db = 10. * (spur / power(peak)).log10();
            eprintln!("{rate} Hz → {peak} Hz; worst spur {db:.2} dBc");
            assert_eq!(peak, 1000);
            assert!((power(peak).sqrt() / 24000. - 0.45).abs() < 1e-5);
            assert!(db < -70.);
        }
        Ok(())
    }

    #[test]
    fn portable_phase_bank_fingerprint() -> Result<()> {
        // Same reference on Linux x86-64 and macOS arm64, including the
        // interpolated (coprime rate) path. Integer input avoids host libm.
        let pcm: Vec<_> = (0..8192)
            .map(|i| ((i * 7919 % 65536) - 32768) as f32 / 32768.)
            .collect();
        let mut bytes = Vec::new();
        for rate in [8000, 22050, 44100, 48001, 96000, 192000] {
            for sample in stereo(&pcm, rate)? {
                bytes.extend(sample.to_le_bytes());
            }
        }
        assert_eq!(
            ba_data_abi::frames::sha256(&bytes),
            "49d088c961be97ae6c6b2aac0d3e6874d83397b3273e37ab9b0d517eba570659"
        );
        Ok(())
    }
}
