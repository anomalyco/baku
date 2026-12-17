//! Advisory WAV inspection. Average channel powers, never the waveforms:
//! an anti-phase stereo tone must not disappear from the spectrum.
use realfft::{RealFftPlanner, RealToComplex};
use serde_json::{Value, json};
use std::f64::consts::TAU;
use std::{
    ops::Range,
    sync::{Arc, LazyLock},
};

const FFT: usize = 32768;
const WINDOW: usize = FFT / 2;
const HOP: usize = WINDOW / 4;
const HZ: f64 = 48000. / FFT as f64;

fn db(power: f64) -> Option<f64> {
    (power > 0.).then(|| 10. * power.log10())
}

// Full four-term Blackman-Harris windows suppress the sidelobes of
// steady tones. Taper both ends, shortening the window for short WAVs;
// distribute the starts evenly so the final window ends at the cut.
fn welch(pcm: &[f32], means: &[f64], support: &Range<usize>) -> Vec<f64> {
    let frames = pcm.len() / 2;
    let len = frames.min(WINDOW);
    static PLAN: LazyLock<Arc<dyn RealToComplex<f32>>> =
        LazyLock::new(|| RealFftPlanner::new().plan_fft_forward(FFT));
    let fft = &*PLAN;
    let mut data = fft.make_input_vec();
    let mut spectrum = fft.make_output_vec();
    let mut scratch = fft.make_scratch_vec();
    let window: Vec<_> = (0..len)
        .map(|i| {
            let phase = TAU * (i as f64 + 0.5) / len as f64;
            0.35875 - 0.48829 * phase.cos() + 0.14128 * (2. * phase).cos()
                - 0.01168 * (3. * phase).cos()
        })
        .collect();
    let mut power = vec![0.; FFT / 2 + 1];
    let span = frames - len;
    let steps = span.div_ceil(HOP);
    let norm = window.iter().map(|v| v * v).sum::<f64>() * ((steps + 1) * means.len()) as f64;
    // Aggregate all identical DC-corrected silent windows into one
    // transform per channel, retaining their weight in the full record.
    let mut padding = 0usize;
    for step in 0..=steps + 1 {
        let start = span * step.min(steps) / steps.max(1);
        let silent = step > steps;
        if !silent && (start + len <= support.start || start >= support.end) {
            padding += 1;
            continue;
        }
        if silent && padding == 0 {
            break;
        }
        for (c, &mean) in means.iter().enumerate() {
            if silent && mean == 0. {
                continue;
            }
            data[len..].fill(0.);
            for (i, &w) in window.iter().enumerate() {
                let sample = if silent {
                    0.
                } else {
                    f64::from(pcm[2 * (start + i) + c])
                };
                data[i] = ((sample - mean) * w) as f32;
            }
            fft.process_with_scratch(&mut data, &mut spectrum, &mut scratch)
                .expect("fixed FFT dimensions");
            let weight = if silent { padding as f64 } else { 1. };
            for (p, x) in power.iter_mut().zip(&spectrum) {
                *p += weight * (f64::from(x.re).powi(2) + f64::from(x.im).powi(2));
            }
        }
    }
    power[0] *= 0.5;
    power[FFT / 2] *= 0.5;
    for p in &mut power {
        *p *= 2. / (norm * FFT as f64);
    }
    power
}

fn peaks(power: &[f64], support: usize) -> Vec<Value> {
    // First null is four native bins out. Zero padding increases the
    // number of bins under the peak, not the resolving power of the WAV.
    let radius = (4 * FFT).div_ceil(support);
    let mut peaks = vec![];
    for k in 2..power.len() - 1 {
        let hz = k as f64 * HZ;
        if k + 3 * radius >= power.len()
            || !(28.0..=1002.).contains(&hz)
            || power[k] <= power[k - 1]
            || power[k] < power[k + 1]
        {
            continue;
        }
        // Relative to the local median, excluding the main lobe.
        let mut side: Vec<_> = (k.saturating_sub(3 * radius)..=k + 3 * radius)
            .filter(|j| j.abs_diff(k) > radius)
            .map(|j| power[j])
            .collect();
        side.sort_unstable_by(f64::total_cmp);
        let prominence = 10. * (power[k] / side[side.len() / 2].max(1e-24)).log10();
        // Stop at a valley before a neighbouring tone. Check the peak
        // bin as well so a weak sidelobe cannot borrow its parent's energy.
        let mut lo = k;
        let mut hi = k;
        while lo > k.saturating_sub(radius) && power[lo - 1] <= power[lo] {
            lo -= 1;
        }
        while hi < k + radius && power[hi + 1] <= power[hi] {
            hi += 1;
        }
        let level = 10. * power[lo..=hi].iter().sum::<f64>().log10();
        if prominence < 8. || level < -80. || power[k] * (radius as f64 / 2.) < 1e-8 {
            continue;
        }
        let [a, b, c] = [k - 1, k, k + 1].map(|i| power[i].max(1e-30).ln());
        let hz = hz + HZ * 0.5 * (a - c) / (a - 2. * b + c);
        // Allow sub-bin interpolation error at both inclusive endpoints.
        if (30. - 0.05 * HZ..=1000. + 0.05 * HZ).contains(&hz) {
            peaks.push((level, hz.clamp(30., 1000.), prominence));
        }
    }
    peaks.sort_by(|a, b| b.0.total_cmp(&a.0));
    let mut selected = Vec::<f64>::new();
    peaks
        .into_iter()
        .filter_map(|(level, hz, prominence)| {
            if selected.iter().any(|&f| (f - hz).abs() < 8.) {
                return None;
            }
            selected.push(hz);
            Some(json!({"hz":hz,"level_dbfs":level,"prominence_db":prominence}))
        })
        .take(5)
        .collect()
}

#[cfg(test)]
fn inspect(pcm: &[f32], channels: usize) -> Value {
    inspect_supported(pcm, channels, 0..pcm.len() / 2)
}
pub(crate) fn clipped(x: f32) -> bool {
    x.abs() >= 0.999
}

pub(crate) fn inspect_supported(pcm: &[f32], channels: usize, support: Range<usize>) -> Value {
    let mut clipped_samples = 0u64;
    let mut clipped_runs = 0u64;
    let mut dc = 0f64;
    let mut means = [0.; 2];
    for (c, channel_mean) in means[..channels].iter_mut().enumerate() {
        let mut sum = 0.;
        let mut run = false;
        for &x in pcm[2 * support.start..2 * support.end]
            .iter()
            .skip(c)
            .step_by(2)
        {
            sum += f64::from(x);
            let hot = clipped(x);
            clipped_samples += u64::from(hot);
            clipped_runs += u64::from(hot && !run);
            run = hot;
        }
        let mean = sum / (pcm.len() / 2) as f64;
        *channel_mean = mean;
        if mean.abs() > dc.abs() {
            dc = mean;
        }
    }
    let mut levels: Vec<_> = pcm
        .chunks(4800)
        .enumerate()
        .filter(|(_, chunk)| pcm.len() < 4800 || chunk.len() >= 2400)
        .map(|(i, chunk)| {
            if i * 2400 >= support.end || (i + 1) * 2400 <= support.start {
                0.
            } else {
                chunk.iter().map(|&x| f64::from(x).powi(2)).sum::<f64>() / chunk.len() as f64
            }
        })
        .collect();
    levels.sort_unstable_by(f64::total_cmp);
    let percentile = |p: usize| db(levels[(levels.len() * p).div_ceil(100) - 1]);
    let floor = percentile(10);
    let snr = percentile(90).zip(floor).map(|(high, low)| high - low);
    let power = welch(pcm, &means[..channels], &support);
    let mut bands = [0.; 6];
    for (k, p) in power.iter().enumerate() {
        let hz = k as f64 * HZ;
        let band = [40., 160., 300., 3000., 8000.].partition_point(|&edge| edge <= hz);
        bands[band] += p;
    }
    let hum = peaks(&power, WINDOW.min(pcm.len() / 2));
    let mut warnings = vec![];
    if clipped_samples > 0 {
        warnings.push("hard_clipping");
    }
    if dc.abs() > 0.01 {
        warnings.push("dc_offset");
    }
    if bands[1] > bands[3] && bands[1] > 1e-6 {
        warnings.push("low_end_boom_over_speech");
    }
    if !hum.is_empty() {
        warnings.push("tonal_hum_spike");
    }
    if floor.is_some_and(|v| v > -40.) {
        warnings.push("high_noise_floor");
    }
    json!({"clipped_samples":clipped_samples,"clipped_runs":clipped_runs,"dc_offset":dc,
        "noise_floor_p10_dbfs":floor,"estimated_snr_db":snr,
        "bands_dbfs":{"sub_lt_40hz":db(bands[0]),"low_40_160hz":db(bands[1]),"low_mid_160_300hz":db(bands[2]),"speech_300_3000hz":db(bands[3]),"presence_3_8khz":db(bands[4]),"air_gt_8khz":db(bands[5])},
        "hum_peaks":hum,"warnings":warnings})
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn opposite_phase_hum_has_calibrated_power() {
        let pcm: Vec<_> = (0..96000)
            .flat_map(|i| {
                let t = i as f64 / 48000.;
                let x = (0.2 * (TAU * 60. * t).sin() + 0.1 * (TAU * 600. * t).sin()) as f32;
                [x, -x]
            })
            .collect();
        let report = inspect(&pcm, 2);
        for (key, expected) in [("low_40_160hz", -16.99), ("speech_300_3000hz", -23.01)] {
            assert!((report["bands_dbfs"][key].as_f64().unwrap() - expected).abs() < 0.1);
        }
        for (i, hz) in [60., 600.].into_iter().enumerate() {
            assert!((report["hum_peaks"][i]["hz"].as_f64().unwrap() - hz).abs() < 0.1);
        }
        assert!(
            report["warnings"]
                .as_array()
                .unwrap()
                .contains(&json!("tonal_hum_spike"))
        );
    }

    #[test]
    fn clips_count_source_channels_and_silent_windows_are_null() {
        let mut pcm = vec![0.; 96000];
        for i in [0, 1, 2, 50] {
            pcm[i] = -0.999;
        }
        let stereo = inspect(&pcm, 2);
        assert_eq!(stereo["clipped_samples"], 4);
        assert_eq!(stereo["clipped_runs"], 3);
        assert!(stereo["noise_floor_p10_dbfs"].is_null());
        assert!(stereo["estimated_snr_db"].is_null());
        let mono = inspect(&[1., 1., 1., 1., 0., 0.], 1);
        assert_eq!(mono["clipped_samples"], 2);
        assert_eq!(mono["clipped_runs"], 1);
        assert!((mono["dc_offset"].as_f64().unwrap() - 2. / 3.).abs() < 1e-10);
        assert_eq!(inspect(&[0.; 2], 1)["warnings"], json!([]));
    }
    fn tone(frames: usize, hz: f64, phase: f64) -> Value {
        let pcm: Vec<_> = (0..frames)
            .flat_map(|i| [(0.2 * (TAU * i as f64 * hz / 48000. + phase).sin()) as f32; 2])
            .collect();
        inspect(&pcm, 1)
    }

    #[test]
    fn review_hann_sidelobes_are_not_mains_hum() {
        let result = tone(60 * 48000, 60., 0.);
        let peaks = result["hum_peaks"].as_array().unwrap();
        assert_eq!(peaks.len(), 1, "{peaks:?}");
        assert!((peaks[0]["hz"].as_f64().unwrap() - 60.).abs() < 0.05);
    }

    #[test]
    fn review_short_wav_integrates_entire_main_lobe() {
        let result = tone(1920, 50., 0.);
        let p = &result["hum_peaks"][0];
        assert!(
            (p["level_dbfs"].as_f64().unwrap() + 16.99).abs() < 0.4,
            "{p}"
        );
        assert!((p["hz"].as_f64().unwrap() - 50.).abs() < 1.);
    }

    #[test]
    fn review_hum_limits_include_both_phases() {
        for (hz, n) in [(30., 96000), (1000., 4800)] {
            for phase in [0., TAU / 4.] {
                let result = tone(n, hz, phase);
                let f = result["hum_peaks"][0]["hz"].as_f64().unwrap_or_default();
                assert!(
                    (30.0..=1000.).contains(&f) && (f - hz).abs() < 0.1,
                    "{hz}: {result}"
                );
            }
        }
    }

    #[test]
    fn review_partial_zero_crossing_does_not_set_noise_floor() {
        let result = tone(2401, 100., 0.);
        assert!(
            (result["noise_floor_p10_dbfs"].as_f64().unwrap() + 16.99).abs() < 0.01,
            "{result}"
        );
        assert_eq!(result["estimated_snr_db"], 0.);
    }

    #[test]
    fn review_dc_is_not_low_end_boom() {
        let result = inspect(&vec![0.05; 96000], 2);
        let warnings = result["warnings"].as_array().unwrap();
        assert!(warnings.contains(&json!("dc_offset")));
        assert!(
            !warnings.contains(&json!("low_end_boom_over_speech")),
            "{result}"
        );
        assert!(
            result["bands_dbfs"]["low_40_160hz"]
                .as_f64()
                .is_none_or(|p| p < -100.)
        );
    }
}
