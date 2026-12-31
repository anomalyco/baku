//! The tiny fixtures are synthetic, not recordings. Generated once per extension:
//! ffmpeg -f lavfi -i sine=frequency=1000:sample_rate=44100:duration=0.6
//!   -ac 1 -map_metadata -1 -fflags +bitexact -flags:a +bitexact tone.EXT
use anyhow::Result;
use ba_edit::{Project, request};
use hound::{SampleFormat, WavReader, WavSpec, WavWriter};
use serde_json::json;
use std::fs;

const TONES: &[(&str, &str, &[u8])] = &[
    ("mp3", "mp3", include_bytes!("tones/tone.mp3")),
    ("flac", "flac", include_bytes!("tones/tone.flac")),
    ("ogg", "vorbis", include_bytes!("tones/tone.ogg")),
    ("m4a", "aac", include_bytes!("tones/tone.m4a")),
    ("aac", "aac", include_bytes!("tones/tone.aac")),
];

#[test]
fn inspect_encoded_tones_and_reject_truncation() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let root = dir.path();
    let get = |args| request(root, json!({"action":"get", "args":args}));
    for &(ext, codec, bytes) in TONES {
        let file = format!("voice.{ext}");
        fs::write(root.join(&file), bytes)?;
        let review = get(json!({"audio":file}))?;
        assert_eq!(get(json!({"wav":file}))?, review);
        assert_eq!(review["source_sample_rate"], 44100);
        assert_eq!(review["source_codec"], codec);
        assert_eq!(review["source_channels"], 1);
        assert_eq!(review["sample_rate"], 48000);
        assert_eq!(review["channels"], 2);
        // Raw ADTS has no container edit list or gapless metadata.
        if ext != "aac" {
            assert_eq!(review["samples"], 28800, "{ext}");
        }
        assert!((review["hum_peaks"][0]["hz"].as_f64().unwrap() - 1000.).abs() < 0.5);
        assert!(review["bands_dbfs"]["speech_300_3000hz"].as_f64().unwrap() > -30.);
        for len in [0, 8, bytes.len() / 2, bytes.len() - 1] {
            fs::write(root.join(&file), &bytes[..len])?;
            assert!(
                get(json!({"audio":file})).is_err(),
                "{ext} truncated to {len}"
            );
        }
    }
    fs::write(root.join("junk.mp3"), b"not audio")?;
    assert!(get(json!({"audio":"junk.mp3"})).is_err());
    assert!(get(json!({"wav":"junk.mp3","audio":"junk.mp3"})).is_err());
    Ok(())
}

#[test]
fn wav_rates_depths_and_native_bypass() -> Result<()> {
    for (rate, bits, format) in [
        (8000, 16, SampleFormat::Int),
        (22050, 24, SampleFormat::Int),
        (44100, 32, SampleFormat::Float),
        (48000, 32, SampleFormat::Float),
        (96000, 32, SampleFormat::Int),
        (192000, 24, SampleFormat::Int),
        (192001, 16, SampleFormat::Int),
        (7999, 16, SampleFormat::Int),
    ] {
        for channels in [1, 2, 3] {
            let dir = tempfile::tempdir()?;
            let mut w = WavWriter::create(
                dir.path().join("in.wav"),
                WavSpec {
                    sample_rate: rate,
                    channels,
                    bits_per_sample: bits,
                    sample_format: format,
                },
            )?;
            for i in 0..rate / 10 {
                let v =
                    0.25 * (std::f64::consts::TAU * 1000. * f64::from(i) / f64::from(rate)).sin();
                for c in 0..channels {
                    let x = if c == 0 { v } else { -v };
                    if format == SampleFormat::Float {
                        w.write_sample(x as f32)?;
                    } else {
                        w.write_sample((x * f64::from(1u32 << (bits - 1))) as i32)?;
                    }
                }
            }
            w.finalize()?;
            let result = request(
                dir.path(),
                json!({"action":"get","args":{"audio":"in.wav"}}),
            );
            if channels > 2 || !(8000..=192000).contains(&rate) {
                assert!(result.is_err());
                continue;
            }
            let review = result?;
            assert_eq!(review["source_channels"], channels);
            assert_eq!(review["source_sample_rate"], rate);
            assert_eq!(review["samples"], 4800);
            assert!((review["hum_peaks"][0]["hz"].as_f64().unwrap() - 1000.).abs() < 0.5);
            assert_eq!(
                dir.path().join(".baku-edit/objects").exists(),
                rate != 48000
            );
        }
    }
    Ok(())
}

#[test]
fn pinned_sources_and_media_print_identical_fx_across_blocks() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let root = dir.path();
    fs::write(root.join("cue.mp3"), TONES[0].2)?;
    let project = Project::open(root)?;
    project.init(serde_json::from_value(json!({
        "schema":"baku.edit/1","rate":[24,1],"canvas":[64,64],
        "shots":{"a":{"pick":"v","takes":{"v":{"available":[0,24],"source":{"kind":"solid","rgb":[1,2,3]}}}}},
        "clips":[{"id":"a","shot":"a","at":[0,24]}]
    }))?)?;
    let fx = json!([{"kind":"highpass","hz":80,"order":4}]);
    project.apply(
        0,
        "cues",
        serde_json::from_value(json!([
            {"op":"media.set","id":"voice","kind":"dialogue","path":"cue.mp3"},
            {"op":"stem.set","stem":{"id":"a","source":"cue.mp3","fx":fx}},
            {"op":"stem.set","stem":{"id":"b","media":"voice","fx":fx}}
        ]))?,
    )?;
    fs::remove_file(root.join("cue.mp3"))?;
    let index = project.asset_index("voice")?;
    assert_eq!(index.duration_samples, Some(28800));
    assert!(!index.peak_levels.is_empty());
    let t = project.snapshot()?;
    assert_eq!(t.stems[0].sha256, ba_data_abi::frames::sha256(TONES[0].2));
    assert_eq!(t.stems[0].sha256, t.stems[1].sha256);
    assert_eq!(t.stems[0].samples, 28800);
    let out = root.join("out");
    project.export_audio(&out, Some(1), &[])?;
    let a = out.join("stem-0.wav");
    assert_eq!(fs::read(&a)?, fs::read(out.join("stem-1.wav"))?);
    let mut wav = WavReader::open(a)?;
    assert_eq!(
        wav.spec(),
        WavSpec {
            sample_rate: 48000,
            channels: 2,
            bits_per_sample: 24,
            sample_format: SampleFormat::Int
        }
    );
    assert_eq!(wav.duration(), 48000);
    let pcm = wav.samples::<i32>().collect::<hound::Result<Vec<_>>>()?;
    assert!(pcm[47_900..48_100].iter().any(|x| x.abs() > 100_000));
    assert!(pcm[60_000..].iter().all(|x| *x == 0));
    Ok(())
}
