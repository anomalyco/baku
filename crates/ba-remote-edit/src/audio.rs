//! Read-only, pre-fader waveform previews. Keep placement and gain even when a
//! source is offline, unsupported, or outside the preview budget.

use std::collections::BTreeMap;

use anyhow::{Context, Result, ensure};
use ba_edit::{Project, Timeline, mix::Stem, time::SAMPLE_RATE};
use ba_ui_rpc::binary::EditStem;
use hound::{SampleFormat, WavReader};

const MAX_BINS: usize = 512;
const MAX_TOTAL_BINS: usize = 127_999;
const MAX_DECODE_SAMPLES: usize = 64 << 20;
const MAX_FILES: usize = 256;
const MAX_FILE_BYTES: usize = 16 << 20;
const MAX_READ_BYTES: usize = 128 << 20;
const MAX_SCAN_FRAMES: usize = 32 << 20;

pub fn stems(project: &Project, t: &Timeline) -> Result<Vec<EditStem>> {
    ensure!(t.stems.len() <= 65_536, "too many stems");
    let mut id_bytes = 1_usize << 20;
    let mut out = Vec::with_capacity(t.stems.len());
    let mut sources = BTreeMap::<&str, Vec<usize>>::new();
    for (i, stem) in t.stems.iter().enumerate() {
        id_bytes = id_bytes
            .checked_sub(stem.id.len())
            .context("stem IDs too large")?;
        let [n, d] = stem.gain_ratio;
        let gain =
            (f64::from(n) / f64::from(d) * 10_f64.powf(f64::from(stem.gain_db) / 20.)) as f32;
        ensure!(gain.is_finite(), "invalid stem gain");
        out.push(EditStem {
            id: stem.id.clone(),
            start: stem.at,
            duration: i64::try_from(stem.samples)?,
            gain,
            peaks: Vec::new(),
        });
        if stem.source.len() <= 4096 {
            sources.entry(&stem.source).or_default().push(i);
        }
    }

    // One source resident at a time, under 128k bins across the reply.
    // Repeated placements can exceed the read budget many times over in CPU
    // work, so debit their scanned source frames separately.
    let bins = MAX_BINS.min(MAX_TOTAL_BINS / out.len().max(1));
    let mut bytes_left = MAX_READ_BYTES;
    let mut samples_left = MAX_DECODE_SAMPLES;
    let mut frames_left = MAX_SCAN_FRAMES;
    for (path, placements) in sources.into_iter().take(MAX_FILES) {
        if bytes_left == 0 || samples_left == 0 || frames_left == 0 {
            break;
        }
        let Ok(bytes) = project.read_scoped(path, bytes_left.min(MAX_FILE_BYTES)) else {
            continue;
        };
        bytes_left -= bytes.len();
        let Some((rate, levels)) = levels(&bytes, &mut samples_left) else {
            continue;
        };
        for i in placements {
            let Some(window) = window(&levels, rate, &t.stems[i]) else {
                continue;
            };
            if window.len() <= frames_left {
                frames_left -= window.len();
                out[i].peaks = peaks(window, bins);
            }
        }
    }
    Ok(out)
}

// Fold both channels into one unsigned magnitude per native frame. Quantizing
// before taking bin maxima gives the same result and lets all trims reuse it.
fn levels(bytes: &[u8], samples_left: &mut usize) -> Option<(u32, Vec<u8>)> {
    if bytes.starts_with(b"ID3") || bytes.first() == Some(&0xff) {
        return mp3_levels(bytes, samples_left);
    }
    let wav = WavReader::new(bytes).ok()?;
    let spec = wav.spec();
    if !(1..=2).contains(&spec.channels)
        || !(8_000..=192_000).contains(&spec.sample_rate)
        || !matches!(spec.bits_per_sample, 8 | 16 | 24 | 32)
        || wav.len() as usize > bytes.len() / usize::from(spec.bits_per_sample / 8)
    {
        return None;
    }

    *samples_left = samples_left.checked_sub(wav.len() as usize)?;
    let mut levels = vec![0; wav.duration() as usize];
    match spec.sample_format {
        SampleFormat::Int => {
            let scale = 1. / (1_u32 << (spec.bits_per_sample - 1)) as f32;
            let mut samples = wav.into_samples::<i32>();
            fold_channels(&mut levels, spec.channels, || {
                Some(samples.next()?.ok()? as f32 * scale)
            })?;
        }
        SampleFormat::Float => {
            let mut samples = wav.into_samples::<f32>();
            fold_channels(&mut levels, spec.channels, || {
                samples.next()?.ok().filter(|s| s.is_finite())
            })?;
        }
    }
    Some((spec.sample_rate, levels))
}

fn mp3_levels(mut bytes: &[u8], samples_left: &mut usize) -> Option<(u32, Vec<u8>)> {
    use std::io::Cursor;
    use symphonia::{
        core::{
            codecs::audio::{AudioDecoder, well_known::CODEC_ID_MP3},
            formats::FormatReader,
            io::MediaSourceStream,
        },
        default::{codecs::MpaDecoder, formats::MpaReader},
    };

    // Skip tags without parsing or allocating their contents (e.g. cover art).
    if bytes.starts_with(b"ID3") {
        let size = bytes.get(6..10)?.iter().try_fold(0usize, |n, &b| {
            (b < 128).then_some((n << 7) | usize::from(b))
        })?;
        bytes = bytes.get(10 + size..)?;
    }
    if bytes.len() >= 128 && bytes[bytes.len() - 128..].starts_with(b"TAG") {
        bytes = &bytes[..bytes.len() - 128];
    }
    let stream = MediaSourceStream::new(Box::new(Cursor::new(bytes)), Default::default());
    let mut reader = MpaReader::try_new(stream, Default::default()).ok()?;
    let track = reader.tracks().first()?;
    let params = track.codec_params.as_ref()?.audio()?;
    if params.codec != CODEC_ID_MP3 {
        return None;
    }
    let rate = params.sample_rate?;
    let channels = params.channels.as_ref()?.count();
    if !(1..=2).contains(&channels) || !(8_000..=48_000).contains(&rate) {
        return None;
    }
    // As in ingest, trust a gapless tag for length, never a bitrate estimate.
    let expected = track.delay.and(track.num_frames).filter(|&n| n > 0);
    let mut decoder = MpaDecoder::try_new(params, &Default::default()).ok()?;
    let mut levels = Vec::new();
    let mut last = None;
    let mut samples = [0_f32; 1152 * 2];
    while let Some(packet) = reader.next_packet().ok()? {
        // Debit the worst case before decoding, including padding, wholly
        // trimmed packets and corrupt sources that never produce a preview.
        *samples_left = samples_left.checked_sub(samples.len())?;
        let buf = decoder.decode(&packet).ok()?;
        if buf.spec().rate() != rate || buf.spec().channels().count() != channels {
            return None;
        }
        let pcm = samples.get_mut(..buf.samples_interleaved())?;
        buf.copy_to_slice_interleaved(&mut *pcm);
        let start = levels.len();
        levels.resize(start + pcm.len() / channels, 0);
        let mut iter = pcm.iter().copied();
        fold_channels(&mut levels[start..], channels as u16, || {
            iter.next().filter(|s| s.is_finite())
        })?;
        last = Some(packet.data);
    }
    // MPEG treats EOF in the middle of the last frame as normal.
    if levels.is_empty() || !bytes.ends_with(&last?) {
        return None;
    }
    if let Some(n) = expected {
        let len = usize::try_from(n).ok()?;
        if len > levels.len() {
            return None;
        }
        levels.truncate(len);
    }
    Some((rate, levels))
}

fn fold_channels(
    levels: &mut [u8],
    channels: u16,
    mut next: impl FnMut() -> Option<f32>,
) -> Option<()> {
    for level in levels {
        let mut peak = next()?.abs();
        if channels == 2 {
            peak = peak.max(next()?.abs());
        }
        *level = (peak * 255. + 0.5) as u8;
    }
    Some(())
}

fn window<'a>(levels: &'a [u8], rate: u32, stem: &Stem) -> Option<&'a [u8]> {
    // Placement is on the 48 kHz timeline, even for non-native sources.
    let frame = |sample: u64| {
        sample
            .checked_mul(u64::from(rate))
            .map(|n| n / u64::from(SAMPLE_RATE))
    };
    let start = usize::try_from(frame(stem.source_in)?).ok()?;
    let end = usize::try_from(frame(stem.source_in.checked_add(stem.samples)?)?).ok()?;
    if start >= levels.len() || stem.samples == 0 {
        return None;
    }
    levels.get(start..end.clamp(start + 1, levels.len()))
}

fn peaks(window: &[u8], bins: usize) -> Vec<u8> {
    let count = bins.min(window.len());
    let boundary = |i: usize| (i as u64 * window.len() as u64 / count as u64) as usize;
    (0..count)
        .map(|i| {
            window[boundary(i)..boundary(i + 1)]
                .iter()
                .copied()
                .max()
                .unwrap_or_default()
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use hound::{WavSpec, WavWriter};
    use std::io::Cursor;

    #[test]
    fn stereo_trims_use_the_edit_clock_and_either_channel() -> Result<()> {
        let mut bytes = Cursor::new(Vec::new());
        let mut writer = WavWriter::new(
            &mut bytes,
            WavSpec {
                channels: 2,
                sample_rate: 24_000,
                bits_per_sample: 24,
                sample_format: SampleFormat::Int,
            },
        )?;
        for sample in [0, 0, 0, -8_388_608, 4_194_304, 0, 0, 0] {
            writer.write_sample(sample)?;
        }
        writer.finalize()?;
        let mut budget = MAX_DECODE_SAMPLES;
        let (rate, levels) = levels(bytes.get_ref(), &mut budget).unwrap();
        let stem = Stem {
            source_in: 2,
            samples: 4,
            ..Default::default()
        };
        assert_eq!(window(&levels, rate, &stem).unwrap(), &[255, 128]);
        Ok(())
    }

    #[test]
    fn mp3_respects_gapless_length_and_shared_decode_budget() {
        let tone = include_bytes!("../../ba-edit/tests/tones/tone.mp3");
        let mut budget = MAX_DECODE_SAMPLES;
        let (rate, levels) = levels(tone, &mut budget).unwrap();
        assert_eq!((rate, levels.len()), (44_100, 26_460));
        assert!(peaks(&levels, MAX_BINS).iter().all(|&peak| peak > 0));
        let mut short = MAX_DECODE_SAMPLES - budget - 1;
        assert!(mp3_levels(tone, &mut short).is_none());
        assert!(mp3_levels(&tone[..tone.len() - 1], &mut budget).is_none());
    }

    #[test]
    fn uneven_bins_keep_the_last_transient() {
        let mut levels = vec![0; 1025];
        levels[1024] = 220;
        let bins = peaks(&levels, MAX_BINS);
        assert_eq!(bins.len(), MAX_BINS);
        assert_eq!(bins.last(), Some(&220));
        assert_eq!(peaks(&[], MAX_BINS), Vec::<u8>::new());
    }
}
