//! 48 kHz stereo metering: BS.1770 loudness, true peak and short decoded-lag
//! alignment. `lag_samples > 0` means the decoded copy is late: `decoded[i + lag]`
//! lines up with `reference[i]`, so drop that many samples from its head.

use anyhow::{Context, Result, bail};
use ebur128::{EbuR128, Mode};
use serde::{Deserialize, Serialize};

/// Delivery rate and interleaved channel count.
pub const SAMPLE_RATE: u32 = 48_000;
pub const CHANNELS: usize = 2;

// 42.7 ms windows (hop 512, max four), lag search +/-64, rivals within 16
// samples are one peak. Floors: -60 dBFS mid silence, 0.5 correlation, 0.1 margin.
const WINDOW: usize = 2_048;
const HOP: usize = 512;
const WINDOWS: usize = 4;
const MAX_LAG: i64 = 64;
const SEPARATION: i64 = 16;
const MIN_RMS: f64 = 1e-3;
const MIN_CORRELATION: f64 = 0.5;
const MIN_MARGIN: f64 = 0.1;

/// One buffer's loudness and peaks.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Meter {
    pub sample_rate: u32,
    /// Frames measured; a frame is one left/right pair.
    pub frames: usize,
    /// BS.1770-5 integrated LUFS; `None` where BS.1770 defines none, never -inf.
    pub lufs: Option<f64>,
    /// True peak in dBTP (4x oversampled, unclamped); `None` for silence.
    pub true_peak_dbtp: Option<f64>,
    /// Largest absolute sample, linear.
    pub sample_peak: f32,
    /// Frame of the first sample reaching `sample_peak` (not an interleaved index).
    pub peak_sample: usize,
    /// Channel-summed power RMS in dBFS; `None` for silence.
    pub rms_dbfs: Option<f64>,
}

/// Measure a 48 kHz stereo interleaved buffer; bad input is an error, never a guess.
pub fn measure(pcm: &[f32]) -> Result<Meter> {
    measure_supported(pcm, 0..pcm.len() / CHANNELS)
}

// Whole 100 ms hops of digital silence outside every 400 ms BS.1770
// block touching the cue cannot pass the absolute gate. Keep a further
// 100 ms for filter decay and preserve the original gating grid.
pub(crate) fn measure_supported(pcm: &[f32], support: std::ops::Range<usize>) -> Result<Meter> {
    if pcm.is_empty() || !pcm.len().is_multiple_of(CHANNELS) {
        bail!("input must be a non-empty multiple of {CHANNELS} samples");
    }
    let lo = (support.start / 4800).saturating_sub(5) * 4800;
    let hi = ((support.end.div_ceil(4800) + 5) * 4800).min(pcm.len() / CHANNELS);
    let mut levels = Levels::new(pcm.len() / CHANNELS)?;
    levels.push(&pcm[lo * CHANNELS..hi * CHANNELS], lo, CHANNELS)?;
    levels.finish(pcm.len() / CHANNELS)
}

// Stream independent PCM24 taps on their record clock. Only the filter
// history and a single strip block need to be resident for each worker.
pub(crate) struct Levels {
    analyser: EbuR128,
    peak: f32,
    frame: usize,
    sum: f64,
    pub clipped: usize,
}

impl Levels {
    pub fn new(frames: usize) -> Result<Self> {
        // Integrated loudness is undefined before the first 400 ms gate.
        let mode = if frames < 19200 {
            Mode::TRUE_PEAK
        } else {
            Mode::I | Mode::TRUE_PEAK
        };
        Ok(Self {
            analyser: EbuR128::new(CHANNELS as u32, SAMPLE_RATE, mode)
                .context("ebur128 analyser")?,
            peak: 0.,
            frame: 0,
            sum: 0.,
            clipped: 0,
        })
    }

    // Feed only the silent hops touching a possible gated block, aligned
    // as in measure_supported. No timeline-sized zero buffers.
    pub fn silence(&mut self, frames: usize) -> Result<()> {
        static ZERO: [f32; 4800 * CHANNELS] = [0.; 4800 * CHANNELS];
        for i in (0..frames).step_by(4800) {
            self.analyser
                .add_frames_f32(&ZERO[..(frames - i).min(4800) * CHANNELS])?;
        }
        Ok(())
    }

    pub fn push(&mut self, pcm: &[f32], start: usize, channels: usize) -> Result<()> {
        for (index, &sample) in pcm.iter().enumerate() {
            if !sample.is_finite() {
                bail!("non-finite sample at interleaved index {index}");
            }
            if sample.abs() > self.peak {
                (self.peak, self.frame) = (sample.abs(), start + index / CHANNELS);
            }
            self.clipped +=
                usize::from(crate::diagnostics::clipped(sample) && index % CHANNELS < channels);
            self.sum += f64::from(sample) * f64::from(sample);
        }
        self.analyser.add_frames_f32(pcm).context("ebur128 input")?;
        Ok(())
    }

    pub fn rms(&self, frames: usize) -> Option<f64> {
        (self.sum > 0.).then(|| 10. * (self.sum / (frames * CHANNELS) as f64).log10())
    }

    pub fn finish(mut self, frames: usize) -> Result<Meter> {
        let gated = if frames < 19200 {
            None
        } else {
            let lu = self
                .analyser
                .loudness_global()
                .context("ebur128 loudness")?;
            lu.is_finite().then_some(lu)
        };
        // Drain the interpolation FIR without changing BS.1770 gating.
        self.analyser.add_frames_f32(&[0.; 32 * CHANNELS])?;
        let true_peak = self.analyser.true_peak(0)?.max(self.analyser.true_peak(1)?);
        Ok(Meter {
            sample_rate: SAMPLE_RATE,
            frames,
            lufs: gated,
            true_peak_dbtp: (true_peak > 0.0).then(|| 20.0 * true_peak.log10()),
            sample_peak: self.peak,
            peak_sample: self.frame,
            rms_dbfs: self.rms(frames),
        })
    }
}

impl Meter {
    pub(crate) fn report(&self, start: usize, end: usize, clipped: usize) -> serde_json::Value {
        let peak = f64::from(self.sample_peak);
        serde_json::json!({
            "start_sample":start,"end_sample":end,
            "start_s":start as f64 / 48000., "end_s":end as f64 / 48000.,
            "peak_dbfs":(peak > 0.).then(|| 20. * peak.log10()),
            "dbtp":self.true_peak_dbtp, "rms_dbfs":self.rms_dbfs, "lufs":self.lufs,
            "peak_sample":self.peak_sample,"clipped_samples":clipped
        })
    }
}
/// One window's decoded-vs-reference lag.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Alignment {
    /// Window start in reference frames.
    pub at: usize,
    pub frames: usize,
    /// Signed delay in samples, positive when late; `None` if silent, weak or ambiguous.
    pub lag_samples: Option<i32>,
    /// Pearson correlation at the reported lag; 0.0 when nothing was measured.
    pub confidence: f32,
}

/// Align a decoded stereo buffer: the loudest 2048-frame window of each of up to
/// four equal segments is correlated at every lag in `[-64, +64]` using one
/// common overlap. A window is measured only when its correlation reaches 0.5
/// and beats every distinct rival peak 16+ samples away by 0.1, so silence, tones, loops and
/// unrelated audio report `None` instead of a confident shift.
pub fn alignment(reference: &[f32], decoded: &[f32]) -> Result<Vec<Alignment>> {
    for (name, pcm) in [("reference", reference), ("decoded", decoded)] {
        if !pcm.len().is_multiple_of(CHANNELS) || pcm.iter().any(|sample| !sample.is_finite()) {
            bail!("{name} is not finite whole stereo frames");
        }
    }
    let frames = reference.len().min(decoded.len()) / CHANNELS;
    if frames < 256 {
        return Ok(vec![unmeasured(0, frames)]);
    }
    let mut spans = Vec::new();
    let margin = MAX_LAG as usize;
    let usable = frames - 2 * margin;
    if usable <= WINDOW {
        spans.push((margin, usable));
    } else {
        let energy = hop_energy(&reference[margin * CHANNELS..], usable);
        let count = (usable / WINDOW).min(WINDOWS);
        let segment = usable / count / HOP;
        for index in 0..count {
            let first = index * segment;
            let last = (index + 1) * segment - WINDOW / HOP;
            let (mut best, mut loudest): (usize, f64) =
                (first, energy[first..first + WINDOW / HOP].iter().sum());
            let mut sum = loudest;
            for block in first + 1..=last {
                sum += energy[block + WINDOW / HOP - 1] - energy[block - 1];
                if sum > loudest {
                    (best, loudest) = (block, sum);
                }
            }
            if loudest >= MIN_RMS * MIN_RMS * WINDOW as f64 {
                spans.push((margin + best * HOP, WINDOW));
            }
        }
    }
    if spans.is_empty() {
        return Ok(vec![unmeasured(0, frames)]);
    }
    Ok(spans
        .into_iter()
        .map(|(at, length)| analyse(reference, decoded, at, length))
        .collect())
}

fn unmeasured(at: usize, frames: usize) -> Alignment {
    Alignment {
        at,
        frames,
        lag_samples: None,
        confidence: 0.0,
    }
}

/// Mono sum of one interleaved frame.
fn mid(pcm: &[f32], frame: usize) -> f64 {
    0.5 * (f64::from(pcm[frame * CHANNELS]) + f64::from(pcm[frame * CHANNELS + 1]))
}

fn hop_energy(pcm: &[f32], frames: usize) -> Vec<f64> {
    let mut energy = vec![0.0f64; frames.div_ceil(HOP)];
    for frame in 0..frames {
        let value = mid(pcm, frame);
        energy[frame / HOP] += value * value;
    }
    energy
}

fn correlation(reference: &[f32], decoded: &[f32], at: usize, shift: usize, frames: usize) -> f64 {
    let (mut sr, mut sd, mut srr, mut sdd, mut srd) = (0.0f64, 0.0, 0.0, 0.0, 0.0);
    for offset in 0..frames {
        let r = mid(reference, at + offset);
        let d = mid(decoded, shift + offset);
        (sr, sd, srr, sdd, srd) = (sr + r, sd + d, srr + r * r, sdd + d * d, srd + r * d);
    }
    let n = frames as f64;
    let spread = ((srr - sr * sr / n) * (sdd - sd * sd / n)).sqrt();
    if spread <= 0.0 {
        return 0.0;
    }
    ((srd - sr * sd / n) / spread).clamp(-1.0, 1.0)
}

fn analyse(reference: &[f32], decoded: &[f32], at: usize, frames: usize) -> Alignment {
    let values: [f64; 2 * MAX_LAG as usize + 1] = std::array::from_fn(|i| {
        correlation(reference, decoded, at, at - MAX_LAG as usize + i, frames)
    });
    let (peak, &best) = values
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .unwrap();
    // Broad transients have a broad correlation lobe. Its shoulders are
    // not separate matches; compare other maxima and the search boundaries.
    let rival = values
        .iter()
        .enumerate()
        .filter(|(i, v)| {
            i.abs_diff(peak) >= SEPARATION as usize
                && (*i == 0
                    || *i + 1 == values.len()
                    || (**v >= values[*i - 1] && **v >= values[*i + 1]))
        })
        .map(|(_, v)| *v)
        .fold(f64::NEG_INFINITY, f64::max);
    let lag = peak as i64 - MAX_LAG;
    let measured = best >= MIN_CORRELATION
        && rival.is_finite()
        && best - rival >= MIN_MARGIN
        && values.iter().filter(|&&v| v == best).count() == 1;
    Alignment {
        at,
        frames,
        lag_samples: measured.then_some(lag as i32),
        confidence: if measured { best as f32 } else { 0.0 },
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const RATE: usize = SAMPLE_RATE as usize;

    fn tone(frames: usize, hertz: f64, amplitude: f32) -> Vec<f32> {
        let wave = |frame: usize| {
            let t = frame as f64 / RATE as f64;
            (std::f64::consts::TAU * hertz * t).sin() as f32 * amplitude
        };
        (0..frames).flat_map(|frame| [wave(frame); 2]).collect()
    }

    fn unit(state: &mut u64) -> f32 {
        *state ^= *state << 13;
        *state ^= *state >> 7;
        *state ^= *state << 17;
        (*state >> 40) as f32 / 8_388_608.0 - 1.0
    }

    fn noise(frames: usize, seed: u64) -> Vec<f32> {
        let mut state = seed;
        (0..frames * CHANNELS).map(|_| unit(&mut state)).collect()
    }

    fn delayed(pcm: &[f32], frames: usize) -> Vec<f32> {
        [vec![0.0f32; frames * CHANNELS], pcm.to_vec()].concat()
    }

    /// Zero-phase lossy stand-in for a codec: symmetric 3-tap low pass plus
    /// 16-bit quantisation, adding no delay of its own.
    fn lossy(pcm: &[f32]) -> Vec<f32> {
        let mut out = pcm.to_vec();
        for frame in 1..(pcm.len() / CHANNELS).saturating_sub(1) {
            for channel in 0..CHANNELS {
                let mixed = 0.25 * pcm[(frame - 1) * CHANNELS + channel]
                    + 0.5 * pcm[frame * CHANNELS + channel]
                    + 0.25 * pcm[(frame + 1) * CHANNELS + channel];
                out[frame * CHANNELS + channel] = (mixed * 32_767.0).round() / 32_767.0;
            }
        }
        out
    }

    #[test]
    fn a_stereo_tone_reads_minus_twenty_lufs() {
        let pcm = tone(2 * RATE, 1_000.0, 0.1);
        let meter = measure(&pcm).expect("measure");
        assert_eq!((meter.frames, meter.peak_sample), (2 * RATE, 12));
        assert!((meter.sample_peak - 0.1).abs() < 1e-6);
        // EBU Tech 3341: both channels -20 dBFS peak; K-weighting +0.698 dB at
        // 1 kHz, so -0.691 + 20 log10(0.1) + 0.698 = -19.99 LUFS.
        let lufs = meter.lufs.expect("lufs");
        assert!((lufs + 19.993).abs() < 0.05, "lufs {lufs}");
        let peak = meter.true_peak_dbtp.expect("true peak");
        assert!((peak + 20.0).abs() < 0.1, "true peak {peak}");
    }

    #[test]
    fn silence_and_pure_tones_are_inconclusive() {
        let silence = vec![0.0f32; 2 * RATE * CHANNELS];
        let quiet = alignment(&silence, &silence).expect("silence");
        assert!(quiet.iter().all(|window| window.lag_samples.is_none()));
        let pcm = tone(2 * RATE, 1_000.0, 0.5);
        let windows = alignment(&pcm, &delayed(&pcm, 100)).expect("tone");
        assert!(!windows.is_empty());
        assert!(
            windows.iter().all(|window| window.lag_samples.is_none()),
            "a periodic tone has no unique lag: {windows:?}"
        );
    }

    #[test]
    fn a_one_frame_slip_is_measured_exactly() {
        let reference = noise(RATE, 0xDEAD_BEEF);
        let windows = alignment(&reference, &delayed(&reference, 1)).expect("slip");
        let hits: Vec<&Alignment> = windows.iter().filter(|w| w.lag_samples.is_some()).collect();
        assert!(!hits.is_empty(), "{windows:?}");
        for window in hits {
            assert_eq!(window.lag_samples, Some(1), "{windows:?}");
            assert!(window.confidence > 0.9);
        }
    }

    #[test]
    fn a_lossy_copy_is_not_shifted() {
        let reference = noise(RATE, 0x5EED_1234);
        let windows = alignment(&reference, &lossy(&reference)).expect("lossy");
        let hits: Vec<&Alignment> = windows.iter().filter(|w| w.lag_samples.is_some()).collect();
        assert!(!hits.is_empty(), "{windows:?}");
        for window in hits {
            assert_eq!(window.lag_samples, Some(0), "{windows:?}");
            assert!(window.confidence > 0.7);
        }
    }
}
