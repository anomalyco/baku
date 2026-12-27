//! Random splits include reads wholly inside an STFT hop's pending output.
use ba_edit::mix::{self, MixState, Stem};
use serde_json::json;
use std::collections::BTreeMap;
use tear_pbt::prelude::*;

#[tear_pbt::test(profile = "pr")]
fn checkpoint_restores_sample_clock() {
    property(
        r#gen::tuple((
            r#gen::i32_range(1..=4999),
            r#gen::i32_range(20..=20000),
            r#gen::i32_range(-500..=500),
        )),
        |_, (split, hz, at)| {
            let stem: Stem = serde_json::from_value(json!({"id":"vo","at":at,"samples":5600,"fx":[
                {"kind":"highpass","hz":hz,"order":4},
                {"kind":"denoise","strength":0.7},
                {"kind":"compressor","threshold_db":-24,"ratio":3,"attack_ms":2,"release_ms":80}
            ]}))
            .unwrap();
            // Exercise warm spectral histories as well as dry tonal starts.
            let mut seed = 42u32;
            let media = BTreeMap::from([(
                "vo".to_string(),
                (0..11200)
                    .map(|i| {
                        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                        if i < 4000 && split % 2 == 0 {
                            seed as i32 as f32 * 1e-11
                        } else {
                            (i as f32 * 0.123).sin() * 0.2
                        }
                    })
                    .collect(),
            )]);
            let render = |start: usize, len: usize, s: &mut MixState| {
                mix::mix_block(std::slice::from_ref(&stem), &media, start as u64, len, s)
                    .unwrap()
                    .pcm
            };
            let whole = render(0, 5100, &mut MixState::default());
            let mut state = MixState::default();
            let n = split as usize;
            let mut split = render(0, n, &mut state);
            for (start, len) in [(n, 1), (n + 1, 5099 - n)] {
                state = serde_json::from_slice(&serde_json::to_vec(&state).unwrap()).unwrap();
                split.extend(render(start, len, &mut state));
            }
            assert!(
                whole
                    .iter()
                    .zip(&split)
                    .all(|(a, b)| a.is_finite() && a.to_bits() == b.to_bits())
            );
            assert_eq!(split.len(), whole.len());
        },
    )
    .property_id("P-EDIT-DSP-1")
    .title("DSP resume across arbitrary clock and hop boundaries")
    .suppress_health_check(HealthCheck::TooSlow)
    .runs(24)
    .check();
}

fn constant_media(frames: usize, left: f32, right: f32) -> Vec<f32> {
    (0..frames).flat_map(|_| [left, right]).collect()
}

/// Ordered multi-stem ducking: one dialogue key drives music and SFX through
/// an independent envelope oracle, including hold and exponential release.
#[tear_pbt::test(profile = "pr")]
fn multi_stem_ducking_release_is_smooth_and_finite() {
    const N: usize = 48_000;
    property(
        r#gen::tuple((
            r#gen::i32_range(-30..=-1),
            r#gen::i32_range(1..=8),
            r#gen::i32_range(5..=30),
            r#gen::i32_range(0..=12),
            r#gen::i32_range(-40..=-12),
            r#gen::i32_range(500..=2000),
            r#gen::i32_range(3000..=5000),
        )),
        |_, (depth_db, attack_ms, release_ms, hold_ms, threshold_db, onset, speech)| {
            use ba_edit::mix::{Duck, Role};
            let (onset, speech) = (onset as usize, speech as usize);
            let key = Stem {
                id: "vo".into(),
                role: Role::Dialogue,
                source: "vo.wav".into(),
                sha256: "0".repeat(64),
                samples: N as u64,
                gain_ratio: [0, 1],
                ..Default::default()
            };
            let duck = Duck {
                key: "vo".into(),
                duck_db: Some(depth_db as f32),
                threshold_db: threshold_db as f32,
                attack_ms: Some(attack_ms as u32),
                release_ms: Some(release_ms as u32),
                hold_ms: Some(hold_ms as u32),
                ..Default::default()
            };
            let music = Stem {
                id: "music".into(),
                role: Role::Music,
                source: "music.wav".into(),
                sha256: "1".repeat(64),
                samples: N as u64,
                pan: -1.0,
                duck: Some(duck.clone()),
                ..Default::default()
            };
            let sfx = Stem {
                id: "sfx".into(),
                role: Role::Sfx,
                source: "sfx.wav".into(),
                sha256: "2".repeat(64),
                samples: N as u64,
                pan: 1.0,
                duck: Some(duck),
                ..Default::default()
            };
            let stems = [key, music, sfx];
            mix::validate(&stems).unwrap();
            let mut vo = vec![0.0f32; 2 * N];
            for frame in &mut vo[2 * onset..2 * (onset + speech)] {
                *frame = 0.5;
            }
            let media = BTreeMap::from([
                ("vo".to_string(), vo),
                ("music".to_string(), constant_media(N, 0.5, 0.5)),
                ("sfx".to_string(), constant_media(N, 0.25, 0.25)),
            ]);
            let mut state = MixState::default();
            let block = mix::mix_block(&stems, &media, 0, N, &mut state).unwrap();
            assert_eq!(block.pcm.len(), 2 * N);
            assert!(block.pcm.iter().all(|s| s.is_finite()));

            let depth = 10f64.powf(f64::from(depth_db) / 20.);
            let threshold = 10f64.powf(f64::from(threshold_db) / 20.);
            let attack = (-1.0 / (f64::from(attack_ms) * 48.0)).exp();
            let release = (-1.0 / (f64::from(release_ms) * 48.0)).exp();
            let hold = hold_ms as u64 * 48;
            let mut gain = 1.0f64;
            let mut held = 0u64;
            let mut engaged_before = false;
            let mut events = 0u64;
            let mut min_gain = 1.0f64;
            let mut max_step = 0.0f32;
            let mut prev = (0.5f32, 0.25f32);
            for (t, frame) in block.pcm.as_chunks::<2>().0.iter().enumerate() {
                let level = if (onset..onset + speech).contains(&t) {
                    0.5
                } else {
                    0.0
                };
                let hot = level > threshold;
                let engaged = hot || held > 0;
                events += u64::from(engaged && !engaged_before);
                engaged_before = engaged;
                held = if hot { hold } else { held.saturating_sub(1) };
                let target = if engaged { depth } else { 1.0 };
                let coefficient = if target < gain { attack } else { release };
                let next = target + (gain - target) * coefficient;
                gain = if target >= 1.0 && (next - 1.0).abs() <= 1e-9 {
                    1.0
                } else {
                    next
                };
                min_gain = min_gain.min(gain);
                let expected = [(0.5 * gain) as f32, (0.25 * gain) as f32];
                assert!(
                    (frame[0] - expected[0]).abs() <= 2e-6
                        && (frame[1] - expected[1]).abs() <= 2e-6,
                    "sample {t}: stem envelope {:?} vs {:?}",
                    frame,
                    expected
                );
                max_step = max_step
                    .max((frame[0] - prev.0).abs())
                    .max((frame[1] - prev.1).abs());
                prev = (frame[0], frame[1]);
            }
            assert_eq!(events, 1, "one engagement per key");
            assert_eq!(block.duck_events, 2, "both beds count the same key event");
            let expected_depth = (-20.0 * min_gain.log10()) as f32;
            assert!(
                (block.max_duck_db - expected_depth).abs() <= 1e-4,
                "{} vs {expected_depth}",
                block.max_duck_db
            );
            // Every step is bounded by the fastest attack/release coefficient:
            // no instantaneous click at speech onset or release.
            let bound = 0.5 * (1.0 - depth) * (1.0 - attack.min(release)) + 1e-5;
            assert!(max_step <= bound as f32, "click {max_step} > {bound}");
            // Long tail after hold+release returns exactly to unity.
            let tail = &block.pcm[2 * (N - 100)..];
            assert!(
                tail.as_chunks::<2>()
                    .0
                    .iter()
                    .all(|p| (p[0] - 0.5).abs() < 1e-6 && (p[1] - 0.25).abs() < 1e-6)
            );
            assert_eq!(state.duck["music"], 1.0);
            assert_eq!(state.duck["sfx"], 1.0);
        },
    )
    .property_id("P-EDIT-DSP-2")
    .title("Dialogue ducks music and SFX smoothly through hold and release")
    .suppress_health_check(HealthCheck::TooSlow)
    .runs(10)
    .example((-18, 5, 20, 10, -20, 1200, 4000))
    .example((-6, 1, 5, 0, -40, 2000, 3000))
    .example((-30, 8, 30, 12, -12, 500, 3000))
    .check();
}

/// A silent or sub-threshold key (or a key not active in this block) must
/// produce bit-identical dry audio and zero duck events.
#[tear_pbt::test(profile = "pr")]
fn silent_sidechain_never_attenuates() {
    const N: usize = 6000;
    property(
        r#gen::tuple((
            r#gen::i32_range(-45..=-6),
            r#gen::i32_range(-30..=-1),
            r#gen::u8_range(0..=90),
        )),
        |_, (threshold_db, depth_db, ratio)| {
            use ba_edit::mix::{Duck, Role};
            let key = Stem {
                id: "vo".into(),
                role: Role::Dialogue,
                source: "vo.wav".into(),
                sha256: "0".repeat(64),
                samples: N as u64,
                gain_ratio: [0, 1],
                ..Default::default()
            };
            let bed = Stem {
                id: "bed".into(),
                role: Role::Music,
                source: "bed.wav".into(),
                sha256: "1".repeat(64),
                samples: N as u64,
                duck: Some(Duck {
                    key: "vo".into(),
                    duck_db: Some(depth_db as f32),
                    threshold_db: threshold_db as f32,
                    attack_ms: Some(3),
                    release_ms: Some(20),
                    hold_ms: Some(8),
                    ..Default::default()
                }),
                ..Default::default()
            };
            let threshold = 10f64.powf(f64::from(threshold_db) / 20.);
            let amp = (threshold * f64::from(ratio) / 100.0) as f32;
            let media = BTreeMap::from([
                ("vo".to_string(), constant_media(N, amp, amp)),
                ("bed".to_string(), constant_media(N, 0.4, -0.3)),
            ]);
            let stems = [key, bed.clone()];
            mix::validate(&stems).unwrap();
            let mut state = MixState::default();
            let block = mix::mix_block(&stems, &media, 0, N, &mut state).unwrap();
            let mut dry_bed = bed;
            dry_bed.duck = None;
            let dry = mix::mix_block(&[dry_bed], &media, 0, N, &mut MixState::default()).unwrap();
            assert_eq!(block.max_duck_db, 0.0);
            assert_eq!(block.duck_events, 0);
            assert_eq!(state.duck.get("bed").copied(), Some(1.0));
            assert!(block.pcm.iter().all(|s| s.is_finite()));
            assert!(
                block
                    .pcm
                    .iter()
                    .zip(&dry.pcm)
                    .all(|(a, b)| (a - b).abs() <= 1e-7)
            );
        },
    )
    .property_id("P-EDIT-DSP-3")
    .title("Silent and sub-threshold sidechains leave beds exactly dry")
    .suppress_health_check(HealthCheck::TooSlow)
    .runs(12)
    .example((-20, -12, 0))
    .example((-20, -12, 90))
    .check();

    // Exact threshold equality is not hot (level > threshold), using an
    // exactly representable 0 dB threshold and full-scale sample.
    use ba_edit::mix::{Duck, Role};
    let key = Stem {
        id: "vo".into(),
        role: Role::Dialogue,
        source: "vo.wav".into(),
        sha256: "0".repeat(64),
        samples: N as u64,
        gain_ratio: [0, 1],
        ..Default::default()
    };
    let mut bed = Stem {
        id: "bed".into(),
        role: Role::Music,
        source: "bed.wav".into(),
        sha256: "1".repeat(64),
        samples: N as u64,
        duck: Some(Duck {
            key: "vo".into(),
            duck_db: Some(-12.0),
            threshold_db: 0.0,
            attack_ms: Some(2),
            release_ms: Some(20),
            hold_ms: Some(5),
            ..Default::default()
        }),
        ..Default::default()
    };
    let media = BTreeMap::from([
        ("vo".to_string(), constant_media(N, 1.0, 1.0)),
        ("bed".to_string(), constant_media(N, 0.25, 0.25)),
    ]);
    let block = mix::mix_block(
        &[key.clone(), bed.clone()],
        &media,
        0,
        N,
        &mut MixState::default(),
    )
    .unwrap();
    assert_eq!(block.max_duck_db, 0.0);
    assert_eq!(block.duck_events, 0);
    assert!(
        block
            .pcm
            .as_chunks::<2>()
            .0
            .iter()
            .all(|p| p[0] == 0.25 && p[1] == 0.25)
    );

    // Key stem placed after the block is not an active detector at all.
    let mut key = key;
    key.at = 20_000;
    bed.duck.as_mut().unwrap().threshold_db = -20.0;
    let block = mix::mix_block(&[key, bed], &media, 0, N, &mut MixState::default()).unwrap();
    assert_eq!(block.max_duck_db, 0.0);
    assert_eq!(block.duck_events, 0);
    assert!(
        block
            .pcm
            .as_chunks::<2>()
            .0
            .iter()
            .all(|p| p[0] == 0.25 && p[1] == 0.25)
    );
}

/// Named sidechains and the empty-name all-dialogue bus overlap independently;
/// each bed follows only its own key while the all-bus follows their union.
#[tear_pbt::test(profile = "pr")]
fn overlapping_multi_stem_sidechains() {
    const N: usize = 6000;
    property(
        r#gen::tuple((
            r#gen::i32_range(300..=1800),
            r#gen::i32_range(0..=2200),
            r#gen::i32_range(300..=1400),
            r#gen::i32_range(-30..=-3),
            r#gen::i32_range(-30..=-3),
            r#gen::i32_range(-30..=-3),
        )),
        |_, (a_len, b_start, b_len, a_db, b_db, all_db)| {
            use ba_edit::mix::{Duck, Role};
            let (a_len, b_start, b_len) = (a_len as usize, b_start as usize, b_len as usize);
            let b_end = b_start + b_len;
            let key_a = Stem {
                id: "a".into(),
                role: Role::Dialogue,
                source: "a.wav".into(),
                sha256: "0".repeat(64),
                samples: N as u64,
                gain_ratio: [0, 1],
                ..Default::default()
            };
            let key_b = Stem {
                id: "b".into(),
                role: Role::Dialogue,
                source: "b.wav".into(),
                sha256: "1".repeat(64),
                samples: N as u64,
                gain_ratio: [0, 1],
                ..Default::default()
            };
            let bed = |id: &str, sha: &str, pan: f32, key: &str, db: i32| Stem {
                id: id.into(),
                role: Role::Music,
                source: format!("{id}.wav"),
                sha256: sha.repeat(64),
                samples: N as u64,
                pan,
                duck: Some(Duck {
                    key: key.into(),
                    duck_db: Some(db as f32),
                    threshold_db: -20.0,
                    attack_ms: Some(0),
                    release_ms: Some(0),
                    hold_ms: Some(0),
                    ..Default::default()
                }),
                ..Default::default()
            };
            let stems = [
                key_a,
                key_b,
                bed("bed_a", "2", -1.0, "a", a_db),
                bed("bed_b", "3", 1.0, "b", b_db),
                bed("bed_all", "4", -1.0, "", all_db),
            ];
            mix::validate(&stems).unwrap();
            let mut media = BTreeMap::new();
            let mut ka = vec![0.0f32; 2 * N];
            for sample in &mut ka[..2 * a_len] {
                *sample = 0.4;
            }
            let mut kb = vec![0.0f32; 2 * N];
            for sample in &mut kb[2 * b_start..2 * b_end] {
                *sample = 0.4;
            }
            media.insert("a".to_string(), ka);
            media.insert("b".to_string(), kb);
            media.insert("bed_a".to_string(), constant_media(N, 0.5, 0.5));
            media.insert("bed_b".to_string(), constant_media(N, 0.25, 0.25));
            media.insert("bed_all".to_string(), constant_media(N, 0.125, 0.125));
            let block = mix::mix_block(&stems, &media, 0, N, &mut MixState::default()).unwrap();
            assert!(block.pcm.iter().all(|s| s.is_finite()));
            let g_a = 10f64.powf(f64::from(a_db) / 20.);
            let g_b = 10f64.powf(f64::from(b_db) / 20.);
            let g_all = 10f64.powf(f64::from(all_db) / 20.);
            let mut all_events = 0u64;
            let mut all_active = false;
            for (t, frame) in block.pcm.as_chunks::<2>().0.iter().enumerate() {
                let a = t < a_len;
                let b = (b_start..b_end).contains(&t);
                let ga = if a { g_a } else { 1.0 };
                let gb = if b { g_b } else { 1.0 };
                let gx = if a || b { g_all } else { 1.0 };
                if (a || b) && !all_active {
                    all_events += 1;
                }
                all_active = a || b;
                let expected = [(0.5 * ga + 0.125 * gx) as f32, (0.25 * gb) as f32];
                assert!(
                    (frame[0] - expected[0]).abs() <= 2e-6
                        && (frame[1] - expected[1]).abs() <= 2e-6,
                    "sample {t} (a={a} b={b}): {:?} vs {:?}",
                    frame,
                    expected
                );
            }
            // Each named bed fires once; all-dialogue fires once per union component.
            assert_eq!(block.duck_events, 2 + all_events);
        },
    )
    .property_id("P-EDIT-DSP-4")
    .title("Overlapping named and all-dialogue sidechains duck independently")
    .suppress_health_check(HealthCheck::TooSlow)
    .runs(12)
    .example((1200, 600, 800, -12, -18, -6))
    .example((600, 1000, 500, -9, -30, -15))
    .example((300, 0, 300, -3, -3, -3))
    .check();
}

/// Media buffer shape errors, zero-length blocks/stems and shorter sources.
#[test]
fn media_shape_and_zero_length_edges() {
    use ba_edit::mix::{Duck, Role};
    let stem = |samples: u64| Stem {
        id: "bed".into(),
        role: Role::Music,
        source: "bed.wav".into(),
        sha256: "1".repeat(64),
        samples,
        ..Default::default()
    };
    let zero = stem(0);
    assert!(mix::validate(std::slice::from_ref(&zero)).is_err());
    let mut dup = stem(64);
    dup.id = "bed".into();
    let mut other = stem(64);
    other.id = "bed".into();
    assert!(mix::validate(&[dup, other]).is_err());
    let mut bad_gain = stem(64);
    bad_gain.gain_ratio = [1, 0];
    assert!(mix::validate(&[bad_gain]).is_err());
    let mut bad_pan = stem(64);
    bad_pan.pan = 1.5;
    assert!(mix::validate(&[bad_pan]).is_err());
    let mut duck = stem(64);
    duck.duck = Some(Duck {
        key: "".into(),
        ..Default::default()
    });
    assert!(
        mix::validate(&[duck]).is_err(),
        "duck without any dialogue key"
    );

    // A zero-length request is a no-op even when media is absent.
    let empty = mix::mix_block(
        &[stem(64)],
        &BTreeMap::new(),
        0,
        0,
        &mut MixState::default(),
    )
    .unwrap();
    assert!(empty.pcm.is_empty());
    assert_eq!((empty.duck_events, empty.max_duck_db), (0, 0.0));

    // Odd interleaved buffer and missing media are rejected loudly.
    let odd = BTreeMap::from([("bed".to_string(), vec![0.1f32; 127])]);
    assert!(mix::mix_block(&[stem(64)], &odd, 0, 64, &mut MixState::default()).is_err());
    assert!(
        mix::mix_block(
            &[stem(64)],
            &BTreeMap::new(),
            0,
            64,
            &mut MixState::default()
        )
        .is_err()
    );

    // A short source zero-extends past its end instead of reading out of bounds.
    let short = stem(1000);
    let short_media = BTreeMap::from([("bed".to_string(), constant_media(500, 0.3, -0.3))]);
    let block = mix::mix_block(&[short], &short_media, 0, 1000, &mut MixState::default()).unwrap();
    let frames = block.pcm.as_chunks::<2>().0;
    assert!(block.pcm.iter().all(|s| s.is_finite()));
    assert!(
        frames[..500]
            .iter()
            .all(|p| (p[0] - 0.3).abs() < 1e-6 && (p[1] + 0.3).abs() < 1e-6)
    );
    assert!(frames[500..].iter().all(|p| p[0] == 0.0 && p[1] == 0.0));
    let mut late = stem(1000);
    late.source_in = 900;
    let block = mix::mix_block(&[late], &short_media, 0, 1000, &mut MixState::default()).unwrap();
    assert!(block.pcm.iter().all(|s| *s == 0.0));
}

fn write_float_wav(
    path: &std::path::Path,
    channels: u16,
    rate: u32,
    frames: usize,
    sample: impl Fn(usize, u16) -> f32,
) {
    let mut writer = hound::WavWriter::create(
        path,
        hound::WavSpec {
            channels,
            sample_rate: rate,
            bits_per_sample: 32,
            sample_format: hound::SampleFormat::Float,
        },
    )
    .unwrap();
    for frame in 0..frames {
        for channel in 0..channels {
            writer.write_sample(sample(frame, channel)).unwrap();
        }
    }
    writer.finalize().unwrap();
}

/// Ingest mismatched rates and mono/stereo WAVs consistently, reject
/// multi-channel, empty and non-finite files, and duck across the full
/// project clock with mixed input shapes.
#[test]
fn project_mixed_rate_channels_and_zero_length_sources() {
    use ba_edit::{Project, decode_audio_48k_stereo, request};
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();

    // Mono 24 kHz becomes stereo 48 kHz at twice the frame count and same level.
    write_float_wav(&root.join("mono24.wav"), 1, 24_000, 24_000, |_, _| 0.25);
    let mono = decode_audio_48k_stereo(&root.join("mono24.wav")).unwrap();
    assert_eq!(mono.len(), 2 * 48_000);
    assert!(mono.as_chunks::<2>().0.iter().all(|p| p[0] == p[1]));
    for frame in &mono[2 * 100..2 * 47_900] {
        assert!((frame - 0.25).abs() < 1e-4, "{frame}");
    }

    // Stereo 48 kHz is not folded or swapped.
    write_float_wav(&root.join("stereo.wav"), 2, 48_000, 1000, |_, ch| {
        if ch == 0 { 0.25 } else { -0.5 }
    });
    let stereo = decode_audio_48k_stereo(&root.join("stereo.wav")).unwrap();
    assert_eq!(stereo.len(), 2000);
    assert!(
        stereo
            .as_chunks::<2>()
            .0
            .iter()
            .all(|p| p[0] == 0.25 && p[1] == -0.5)
    );

    // Mono 96 kHz downsampled to one second of 48 kHz stereo.
    write_float_wav(&root.join("mono96.wav"), 1, 96_000, 96_000, |_, _| 0.3);
    let down = decode_audio_48k_stereo(&root.join("mono96.wav")).unwrap();
    assert_eq!(down.len(), 2 * 48_000);
    assert!(down.as_chunks::<2>().0.iter().all(|p| p[0] == p[1]));
    for frame in &down[2 * 100..2 * 47_900] {
        assert!((frame - 0.3).abs() < 1e-4, "{frame}");
    }

    // More than two channels, empty WAV and NaN float samples are rejected.
    write_float_wav(&root.join("six.wav"), 6, 48_000, 16, |_, _| 0.1);
    let err = decode_audio_48k_stereo(&root.join("six.wav")).unwrap_err();
    assert!(err.to_string().contains("mono or stereo"), "{err:#}");
    write_float_wav(&root.join("three.wav"), 3, 48_000, 16, |_, _| 0.1);
    assert!(decode_audio_48k_stereo(&root.join("three.wav")).is_err());
    write_float_wav(&root.join("empty.wav"), 2, 48_000, 0, |_, _| 0.0);
    assert!(decode_audio_48k_stereo(&root.join("empty.wav")).is_err());
    write_float_wav(&root.join("nan.wav"), 2, 48_000, 16, |frame, _| {
        if frame == 7 { f32::NAN } else { 0.1 }
    });
    assert!(decode_audio_48k_stereo(&root.join("nan.wav")).is_err());

    // Full project: mono 44.1 kHz dialogue burst, stereo 48 kHz music and
    // mono 96 kHz SFX. Export each stem and verify ducking/recovery.
    write_float_wav(&root.join("vo.wav"), 1, 44_100, 44_100, |frame, _| {
        if (11_025..22_050).contains(&frame) {
            0.5
        } else {
            0.0
        }
    });
    write_float_wav(&root.join("music.wav"), 2, 48_000, 48_000, |_, ch| {
        if ch == 0 { 0.4 } else { 0.2 }
    });
    write_float_wav(&root.join("sfx.wav"), 1, 96_000, 96_000, |_, _| 0.3);
    let p = Project::open(root).unwrap().with_gpu(false);
    let timeline = serde_json::json!({
        "schema":"baku.edit/1","canvas":[4,4],"rate":[24,1],
        "shots":{"s":{"pick":"v","takes":{"v":{"available":[0,24],"source":{"kind":"solid","rgb":[20,30,40]}}}}},
        "clips":[{"id":"c","shot":"s","at":[0,24]}],
        "stems":[
            {"id":"vo","source":"vo.wav","role":"dialogue","samples":48000},
            {"id":"music","source":"music.wav","role":"music","samples":48000,
             "duck":{"key":"vo","duck_db":-18,"threshold_db":-20,"attack_ms":5,"hold_ms":10,"release_ms":20}},
            {"id":"sfx","source":"sfx.wav","role":"sfx","samples":48000,
             "duck":{"key":"vo","duck_db":-12,"threshold_db":-20,"attack_ms":5,"hold_ms":10,"release_ms":20}}
        ]
    });
    p.init(serde_json::from_value(timeline).unwrap()).unwrap();
    let rows = request(
        root,
        serde_json::json!({"action":"get","args":{"mix":true,"meter":true}}),
    )
    .unwrap();
    assert_eq!(rows["stems"].as_array().unwrap().len(), 3);
    for row in rows["stems"].as_array().unwrap() {
        for key in ["lufs", "dbtp", "rms_dbfs", "peak_dbfs", "active_rms_dbfs"] {
            let value = &row[key];
            assert!(
                value.is_null() || value.as_f64().unwrap().is_finite(),
                "{key} {value}"
            );
        }
    }
    let out = root.join("stems-out");
    let manifest = p.export_audio(&out, None, &[]).unwrap();
    let file_for = |id: &str| -> std::path::PathBuf {
        let item = manifest["audio"]
            .as_array()
            .unwrap()
            .iter()
            .find(|item| item["id"] == id)
            .unwrap();
        out.join(item["path"].as_str().unwrap())
    };
    let read_stem = |id: &str| -> Vec<[f32; 2]> {
        let mut wav = hound::WavReader::open(file_for(id)).unwrap();
        assert_eq!(wav.duration(), 48_000);
        let pcm: Vec<f32> = wav
            .samples::<i32>()
            .map(|s| s.unwrap() as f32 / 8_388_608.)
            .collect();
        assert!(pcm.iter().all(|s| s.is_finite()));
        pcm.as_chunks::<2>()
            .0
            .iter()
            .map(|p| [p[0], p[1]])
            .collect()
    };
    let music = read_stem("music");
    let sfx = read_stem("sfx");
    let vo = read_stem("vo");
    let at = |pcm: &[[f32; 2]], frame: usize| pcm[frame];
    let music_gain = 10f32.powf(-18.0 / 20.0);
    let sfx_gain = 10f32.powf(-12.0 / 20.0);
    assert!((at(&music, 4800)[0] - 0.4).abs() < 0.002);
    assert!((at(&music, 4800)[1] - 0.2).abs() < 0.002);
    assert!((at(&music, 19_200)[0] - 0.4 * music_gain).abs() < 0.004);
    assert!((at(&music, 19_200)[1] - 0.2 * music_gain).abs() < 0.004);
    assert!((at(&sfx, 4800)[0] - 0.3).abs() < 0.004);
    assert!((at(&sfx, 19_200)[0] - 0.3 * sfx_gain).abs() < 0.004);
    // Dialogue is audible during the burst in both duplicated channels.
    assert!(at(&vo, 19_200)[0] > 0.45 && at(&vo, 19_200)[1] > 0.45);
    assert!(at(&vo, 4800)[0].abs() < 0.01);
    // Release recovers smoothly to the dry level without clicks.
    assert!((at(&music, 40_000)[0] - 0.4).abs() < 0.002);
    assert!((at(&sfx, 40_000)[0] - 0.3).abs() < 0.002);
    for pcm in [&music, &sfx] {
        let mut max_step = 0.0f32;
        for pair in pcm.windows(2).skip(500).take(46_000) {
            max_step = max_step.max((pair[1][0] - pair[0][0]).abs());
            max_step = max_step.max((pair[1][1] - pair[0][1]).abs());
        }
        assert!(max_step < 0.01, "click {max_step}");
        assert!(pcm.iter().all(|p| p[0].abs() <= 1.0 && p[1].abs() <= 1.0));
    }

    // samples: 0 in a project means "bind the full remaining source", not a
    // zero-frame stem; the catalog fills the duration and prints every frame.
    let dir2 = tempfile::tempdir().unwrap();
    write_float_wav(&dir2.path().join("bed.wav"), 2, 48_000, 48_000, |_, _| 0.2);
    let auto = Project::open(dir2.path()).unwrap().with_gpu(false);
    let auto_timeline = serde_json::json!({
        "schema":"baku.edit/1","canvas":[4,4],"rate":[24,1],
        "shots":{"s":{"pick":"v","takes":{"v":{"available":[0,24],"source":{"kind":"solid","rgb":[0,0,0]}}}}},
        "clips":[{"id":"c","shot":"s","at":[0,24]}],
        "stems":[{"id":"bed","source":"bed.wav","samples":0}]
    });
    auto.init(serde_json::from_value(auto_timeline).unwrap())
        .unwrap();
    let bound = auto.snapshot().unwrap();
    assert_eq!(bound.stems.len(), 1);
    assert_eq!(bound.stems[0].samples, 48_000);
    let out2 = dir2.path().join("auto-out");
    let manifest2 = auto.export_audio(&out2, None, &[]).unwrap();
    let path2 = out2.join(manifest2["audio"][0]["path"].as_str().unwrap());
    let mut wav2 = hound::WavReader::open(path2).unwrap();
    assert_eq!(wav2.duration(), 48_000);
    let first = wav2.samples::<i32>().next().unwrap().unwrap() as f32 / 8_388_608.;
    assert!((first - 0.2).abs() < 1e-4, "{first}");

    let dir3 = tempfile::tempdir().unwrap();
    write_float_wav(&dir3.path().join("bed.wav"), 2, 48_000, 48_000, |_, _| 0.2);
    let short = Project::open(dir3.path()).unwrap().with_gpu(false);
    let long_timeline = serde_json::json!({
        "schema":"baku.edit/1","canvas":[4,4],"rate":[24,1],
        "shots":{"s":{"pick":"v","takes":{"v":{"available":[0,24],"source":{"kind":"solid","rgb":[0,0,0]}}}}},
        "clips":[{"id":"c","shot":"s","at":[0,24]}],
        "stems":[{"id":"bed","source":"bed.wav","samples":96000}]
    });
    let err = short
        .init(serde_json::from_value(long_timeline).unwrap())
        .unwrap_err();
    assert!(
        err.to_string().contains("insufficient sound handles"),
        "{err:#}"
    );

    let dir4 = tempfile::tempdir().unwrap();
    write_float_wav(&dir4.path().join("zero.wav"), 2, 48_000, 0, |_, _| 0.0);
    let empty = Project::open(dir4.path()).unwrap().with_gpu(false);
    let empty_timeline = serde_json::json!({
        "schema":"baku.edit/1","canvas":[4,4],"rate":[24,1],
        "shots":{"s":{"pick":"v","takes":{"v":{"available":[0,24],"source":{"kind":"solid","rgb":[0,0,0]}}}}},
        "clips":[{"id":"c","shot":"s","at":[0,24]}],
        "stems":[{"id":"bed","source":"zero.wav","samples":48000}]
    });
    let err = empty
        .init(serde_json::from_value(empty_timeline).unwrap())
        .unwrap_err();
    assert!(err.to_string().contains("invalid PCM"), "{err:#}");
}
