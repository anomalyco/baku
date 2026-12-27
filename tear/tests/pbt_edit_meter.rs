//! Differential tests: independent file/exact-slice oracles on the 48 kHz clock.
use ba_edit::{Project, meter, request};
use serde_json::{Value, json};
use std::{fs, path::Path};
use tear_pbt::prelude::*;

fn wave(root: &Path, mut seed: u32, n: usize) -> Vec<f32> {
    let mut out = hound::WavWriter::create(
        root.join("test.wav"),
        hound::WavSpec {
            channels: 2,
            sample_rate: 48000,
            bits_per_sample: 32,
            sample_format: hound::SampleFormat::Float,
        },
    )
    .unwrap();
    let mut pcm = Vec::new();
    for i in 0..2 * n {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        let x = match i % 301 {
            0 | 1 => -1.,
            2 => 1.,
            _ => (seed as i32 as f32) * 1e-10,
        };
        pcm.push(x);
        out.write_sample(x).unwrap();
    }
    out.finalize().unwrap();
    pcm
}

fn get(root: &Path, args: Value) -> Value {
    request(root, json!({"action":"get","args":args})).unwrap()
}

fn files(root: &Path) -> usize {
    fs::read_dir(root)
        .unwrap()
        .map(|entry| {
            let path = entry.unwrap().path();
            if path.is_dir() { files(&path) } else { 1 }
        })
        .sum()
}

fn close(value: &Value, expected: Option<f64>) {
    match expected {
        Some(x) => assert!(
            (value.as_f64().unwrap() - x).abs() <= 0.001,
            "{value} vs {x}"
        ),
        None => assert!(value.is_null()),
    }
}

fn check(row: &Value, m: &meter::Meter, clipped: u64) {
    close(&row["rms_dbfs"], m.rms_dbfs);
    close(&row["dbtp"], m.true_peak_dbtp);
    close(&row["lufs"], m.lufs);
    close(
        &row["peak_dbfs"],
        (m.sample_peak > 0.).then(|| 20. * f64::from(m.sample_peak).log10()),
    );
    assert_eq!(row["peak_sample"], m.peak_sample);
    assert_eq!(row["clipped_samples"], clipped);
}

#[tear_pbt::test(profile = "pr")]
fn strips_equal_aligned_pcm24() {
    property(r#gen::tuple((r#gen::i32_range(1..=30000),r#gen::i32_range(0..=9499),r#gen::i32_range(2..=24))), |_, (seed,jitter,gain)| {
        let dir=tempfile::tempdir().unwrap();
        let root=dir.path();
        wave(root, seed as u32, 30000);
        let p=Project::open(root).unwrap();
        let late = 54000+jitter;
        p.init(serde_json::from_value(json!({"schema":"baku.edit/1","rate":[30000,1001],"canvas":[32,32],
            "shots":{"a":{"pick":"v","takes":{"v":{"available":[0,42],"source":{"kind":"solid","rgb":[80,90,100]}}}}},
            "clips":[{"id":"a","shot":"a","at":[0,42]}],
            "stems":[
                {"id":"key","source":"test.wav","role":"dialogue","at":late-300,"samples":1100},
                {"id":"bed","source":"test.wav","role":"music","at":late-23000,"gain_db":-gain,
                 "fade_in":jitter,"fade_out":100,"duck":{"key":"key","duck_db":-12,"attack_ms":1,"hold_ms":3,"release_ms":20},
                 "fx":[{"kind":"highpass","hz":90},{"kind":"compressor","threshold_db":-24,"ratio":3,"attack_ms":2,"release_ms":50},{"kind":"soft_clip","ceiling_db":-3}]},
                {"id":"hit","source":"test.wav","role":"sfx","at":late,"source_in":jitter,"samples":2200,"fade_out":gain}
            ]})).unwrap()).unwrap();
        let before=files(root);
        let rows=get(root,json!({"mix":true,"meter":true}));
        let selected=get(root,json!({"mix":true,"meter":true,"stem_ids":["bed"]}));
        assert_eq!(before,files(root));
        let out=root.join("proof");
        let manifest=p.export_audio(&out,None,&[]).unwrap();
        for item in manifest["audio"].as_array().unwrap() {
            let row=rows["stems"].as_array().unwrap().iter().find(|r|r["id"]==item["id"]).unwrap();
            if item["id"]=="bed" {assert_eq!(*row,selected["stems"][0]);}
            let old=get(&out,json!({"wav":item["path"]}));
            let meter:meter::Meter=serde_json::from_value(old["meter"].clone()).unwrap();
            check(row,&meter,old["clipped_samples"].as_u64().unwrap());
            assert_eq!(row["timeline_peak_sample"],meter.peak_sample);
            let active=row["active_samples"].as_u64().unwrap() as f64;
            close(&row["active_rms_dbfs"],meter.rms_dbfs.map(|x|x+10.*(meter.frames as f64/active).log10()));
        }
    }).property_id("P-EDIT-METER-1").title("Sparse post-FX strips equal printed PCM24, even without selecting the key")
      .suppress_health_check(HealthCheck::TooSlow).runs(12).check();
}

#[tear_pbt::test(profile = "pr")]
fn isolated_ranges_equal_slices() {
    property(
        r#gen::tuple((
            r#gen::i32_range(1..=30000),
            r#gen::i32_range(1..=3000),
            r#gen::i32_range(2..=45),
        )),
        |_, (seed, n, ms)| {
            let dir = tempfile::tempdir().unwrap();
            let root = dir.path();
            let pcm = wave(root, seed as u32, n as usize);
            let a = seed % n;
            for args in [
                json!({"audio":"test.wav","step_ms":ms}),
                json!({"wav":"test.wav","windows":[[a,n],[a,a+1],[0,n]]}),
            ] {
                let reply = get(root, args.clone());
                let mut pos = 0;
                for row in reply["windows"].as_array().unwrap() {
                    let start = row["start_sample"].as_u64().unwrap() as usize;
                    let end = row["end_sample"].as_u64().unwrap() as usize;
                    if args.get("step_ms").is_some() {
                        assert_eq!(start, pos);
                        assert_eq!(end, (pos + ms as usize * 48).min(n as usize));
                    }
                    pos = end;
                    let slice = &pcm[2 * start..2 * end];
                    let m = meter::measure(slice).unwrap();
                    check(
                        row,
                        &m,
                        slice.iter().filter(|x| x.abs() >= 0.999).count() as u64,
                    );
                    assert_eq!(row["timeline_peak_sample"], start + m.peak_sample);
                }
                assert_eq!(pos, n as usize);
            }
            for ranges in [
                json!([]),
                json!([[a, a]]),
                json!([[0, n + 1]]),
                json!(vec![[0, 1]; 4097]),
            ] {
                assert!(
                    request(
                        root,
                        json!({"action":"get","args":{"audio":"test.wav","windows":ranges}})
                    )
                    .is_err()
                );
            }
            assert_eq!(files(root), 1);
        },
    )
    .property_id("P-EDIT-METER-2")
    .title("Isolated windows reset filters, drain true peak and tile without gaps")
    .suppress_health_check(HealthCheck::TooSlow)
    .runs(32)
    .check();
}

fn tone_pcm(frames: usize, hz: f64, amp: f32, phase: f64) -> Vec<f32> {
    (0..frames)
        .flat_map(|frame| {
            let t = frame as f64 / 48_000.;
            let value = (std::f64::consts::TAU * hz * t + phase).sin() as f32 * amp;
            [value, value]
        })
        .collect()
}

fn write_float_wav(
    path: &Path,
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

/// BS.1770 reference tones, full-scale sine and inter-sample true peak.
#[test]
fn bs1770_tones_full_scale_and_true_peak() {
    let two_seconds = 2 * 48_000;
    for (amp, expected_lufs) in [(0.1f32, -19.993f64), (1.0f32, 0.007f64)] {
        let pcm = tone_pcm(two_seconds, 1_000., amp, 0.0);
        let m = meter::measure(&pcm).unwrap();
        assert_eq!(m.frames, two_seconds);
        assert!((m.sample_peak - amp).abs() < 1e-5);
        let lufs = m.lufs.expect("integrated loudness");
        assert!(
            (lufs - expected_lufs).abs() < 0.05,
            "amp {amp}: {lufs} vs {expected_lufs}"
        );
        let dbtp = m.true_peak_dbtp.expect("true peak");
        let peak_dbfs = 20. * f64::from(m.sample_peak).log10();
        assert!(
            (dbtp - 20. * f64::from(amp).log10()).abs() < 0.15,
            "dbtp {dbtp}"
        );
        assert!(
            dbtp >= peak_dbfs - 1e-4,
            "true peak {dbtp} < sample {peak_dbfs}"
        );
        assert!(m.rms_dbfs.is_some_and(f64::is_finite));
    }

    // 12 kHz at fs/4 samples the waveform at +/-0.707 of its peak: the
    // 4x true-peak detector must recover the ~3 dB inter-sample crest.
    let inter = tone_pcm(two_seconds, 12_000., 0.5, std::f64::consts::FRAC_PI_4);
    let m = meter::measure(&inter).unwrap();
    assert!(
        (m.sample_peak - 0.353_553_4).abs() < 1e-4,
        "{}",
        m.sample_peak
    );
    let dbtp = m.true_peak_dbtp.expect("true peak");
    let peak_dbfs = 20. * f64::from(m.sample_peak).log10();
    assert!(
        dbtp - peak_dbfs > 2.0,
        "inter-sample peak missed: {dbtp} vs {peak_dbfs}"
    );
    assert!((dbtp - -6.02).abs() < 0.4, "dbtp {dbtp}");
    assert!(m.lufs.is_some_and(f64::is_finite));
}

/// Scaling a signal by +6.02 dB shifts integrated LUFS and true peak by
/// +6.02 dB while preserving the sample-peak ratio.
#[tear_pbt::test(profile = "pr")]
fn six_db_scaling_shifts_lufs_and_true_peak() {
    property(
        r#gen::tuple((r#gen::i32_range(1..=30_000), r#gen::u8_range(5..=40))),
        |_, (seed, level)| {
            let base = 0.005 + f32::from(level) / 1000.;
            let mut state = seed as u32 | 1;
            let mut pcm = Vec::with_capacity(2 * 24_000);
            for _ in 0..24_000 {
                state = state.wrapping_mul(1664525).wrapping_add(1013904223);
                let l = (state as i32 as f32 / i32::MAX as f32) * base;
                state = state.wrapping_mul(1664525).wrapping_add(1013904223);
                let r = (state as i32 as f32 / i32::MAX as f32) * base;
                pcm.push(l);
                pcm.push(r);
            }
            let before = meter::measure(&pcm).unwrap();
            let scaled: Vec<f32> = pcm.iter().map(|s| *s * 2.0).collect();
            let after = meter::measure(&scaled).unwrap();
            let a = before.lufs.expect("before lufs");
            let b = after.lufs.expect("after lufs");
            assert!(
                (b - a - 6.0206).abs() <= 0.03,
                "LUFS shift {} vs 6.02",
                b - a
            );
            let dbta = before.true_peak_dbtp.expect("before peak");
            let dbtb = after.true_peak_dbtp.expect("after peak");
            assert!(
                (dbtb - dbta - 6.0206).abs() <= 0.02,
                "dBTP shift {} vs 6.02",
                dbtb - dbta
            );
            assert!((after.sample_peak / before.sample_peak - 2.0).abs() < 1e-5);
            assert!(pcm.iter().chain(&scaled).all(|s| s.is_finite()));
        },
    )
    .property_id("P-EDIT-METER-3")
    .title("+6.02 dB gain shifts integrated LUFS and true peak by +6.02 dB")
    .suppress_health_check(HealthCheck::TooSlow)
    .runs(10)
    .example((1234, 15))
    .example((999, 40))
    .check();
}

/// Silence, below-gate material, DC offset and sub-400 ms gating boundaries.
#[test]
fn silence_dc_and_short_clip_gating() {
    for frames in [4800usize, 24_000, 96_000] {
        let pcm = vec![0.0f32; 2 * frames];
        let m = meter::measure(&pcm).unwrap();
        assert_eq!(m.frames, frames);
        assert!(m.lufs.is_none(), "silence must not report LUFS");
        assert!(m.true_peak_dbtp.is_none());
        assert!(m.rms_dbfs.is_none());
        assert_eq!((m.sample_peak, m.peak_sample), (0.0, 0));
    }
    // Below the -70 LUFS absolute gate: loudness is still undefined, never -inf/NaN.
    let very_quiet = tone_pcm(96_000, 1_000., 1e-5, 0.0);
    let m = meter::measure(&very_quiet).unwrap();
    assert!(m.lufs.is_none(), "below-gate lufs {:?}", m.lufs);
    assert!(m.rms_dbfs.is_some_and(f64::is_finite));
    assert!(m.true_peak_dbtp.is_some_and(f64::is_finite));
    assert!(m.sample_peak > 0.0 && m.sample_peak <= 1e-5);

    // Pure DC is removed by the K-weighting high-pass; RMS and peak remain.
    // The abrupt step has a short filter transient, but integrated loudness
    // stays >20 LU below what an unfiltered 0.5 stereo DC would measure.
    let dc = vec![0.5f32; 2 * 96_000];
    let m = meter::measure(&dc).unwrap();
    let unfiltered_dc = -0.691 + 10.0 * (2.0 * 0.25f64).log10() + 0.7;
    assert!(
        m.lufs
            .is_none_or(|x| x.is_finite() && x < unfiltered_dc - 20.0),
        "DC lufs {:?}",
        m.lufs
    );
    assert!((m.rms_dbfs.unwrap() - 20. * 0.5f64.log10()).abs() < 0.01);
    assert_eq!((m.sample_peak, m.peak_sample), (0.5, 0));
    assert!(m.true_peak_dbtp.is_some_and(f64::is_finite));
    assert!(m.true_peak_dbtp.unwrap() >= 20. * 0.5f64.log10() - 0.05);

    // A ramped DC offset avoids the step transient and is even closer to silence.
    let ramp: Vec<f32> = (0..96_000)
        .flat_map(|frame| {
            let value = 0.5 * (frame as f32 / 24_000.).min(1.0);
            [value, value]
        })
        .collect();
    let m = meter::measure(&ramp).unwrap();
    assert!(
        m.lufs.is_none_or(|x| x.is_finite() && x < -35.0),
        "ramped DC lufs {:?}",
        m.lufs
    );
    assert!(m.rms_dbfs.is_some_and(f64::is_finite));
    assert!(m.true_peak_dbtp.is_some_and(f64::is_finite));

    // Quiet-only serialized silence reports nulls, not NaN strings.
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    write_float_wav(&root.join("quiet.wav"), 2, 48_000, 48_000, |_, _| 0.0);
    let reply = get(root, json!({"wav":"quiet.wav"}));
    for key in ["lufs", "dbtp", "rms_dbfs", "peak_dbfs"] {
        assert!(
            reply["meter"][key].is_null(),
            "{key}: {}",
            reply["meter"][key]
        );
    }
    assert_eq!(reply["samples"], 48_000);
    assert_eq!(reply["clipped_samples"], 0);

    // Malformed buffers are errors, not guesses or NaN meters.
    assert!(meter::measure(&[]).is_err());
    assert!(meter::measure(&[0.1, 0.2, 0.3]).is_err());
    assert!(meter::measure(&[f32::NAN, 0.0]).is_err());
    assert!(meter::measure(&[f32::INFINITY, 0.0]).is_err());
}

#[tear_pbt::test(profile = "pr")]
fn short_clip_gating_matches_400ms_boundary() {
    property(
        r#gen::tuple((r#gen::i32_range(1..=40_000), r#gen::u8_range(1..=255))),
        |_, (frames, seed)| {
            let frames = frames as usize;
            let hz = 300. + f64::from(seed % 17) * 100.;
            let pcm = tone_pcm(frames, hz, 0.1, std::f64::consts::FRAC_PI_2);
            let m = meter::measure(&pcm).unwrap();
            assert_eq!(m.frames, frames);
            assert!((m.sample_peak - 0.1).abs() < 1e-5);
            assert!(m.rms_dbfs.is_some());
            assert!(m.true_peak_dbtp.is_some());
            if frames < 19_200 {
                assert!(m.lufs.is_none(), "short {frames} must gate to None");
            } else {
                let lufs = m.lufs.expect(">=400 ms has integrated loudness");
                assert!(lufs.is_finite(), "lufs {lufs}");
                assert!((-80.0..=10.0).contains(&lufs), "lufs {lufs}");
            }
        },
    )
    .property_id("P-EDIT-METER-4")
    .title("Integrated loudness is undefined below 400 ms and finite above")
    .suppress_health_check(HealthCheck::TooSlow)
    .runs(14)
    .example((1, 3))
    .example((19_199, 3))
    .example((19_200, 3))
    .example((19_201, 3))
    .check();
}

/// Mono duplicates to both stereo channels, channel summing follows the
/// BS.1770 channel weights, sample rates normalize to 48 kHz, and >2 channels
/// are rejected instead of silently downmixed.
#[test]
fn mono_stereo_weights_and_rejected_multichannel() {
    use ba_edit::decode_audio_48k_stereo;
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    let frames = 96_000usize;
    let tone =
        |frame: usize| (std::f64::consts::TAU * 1_000. * frame as f64 / 48_000.).sin() as f32 * 0.1;
    write_float_wav(&root.join("mono.wav"), 1, 48_000, frames, |f, _| tone(f));
    write_float_wav(&root.join("both.wav"), 2, 48_000, frames, |f, _| tone(f));
    write_float_wav(&root.join("left.wav"), 2, 48_000, frames, |f, ch| {
        if ch == 0 { tone(f) } else { 0.0 }
    });
    write_float_wav(&root.join("rate44.wav"), 2, 44_100, 88_200, |f, _| {
        (std::f64::consts::TAU * 1_000. * f as f64 / 44_100.).sin() as f32 * 0.1
    });
    let mono = decode_audio_48k_stereo(&root.join("mono.wav")).unwrap();
    let both = decode_audio_48k_stereo(&root.join("both.wav")).unwrap();
    let left = decode_audio_48k_stereo(&root.join("left.wav")).unwrap();
    let rate44 = decode_audio_48k_stereo(&root.join("rate44.wav")).unwrap();
    assert_eq!(mono, both, "mono duplicates identically to stereo");
    let m_mono = meter::measure(&mono).unwrap();
    let m_both = meter::measure(&both).unwrap();
    let m_left = meter::measure(&left).unwrap();
    let lufs = m_both.lufs.expect("stereo lufs");
    assert!((lufs + 19.993).abs() < 0.05, "lufs {lufs}");
    assert!((m_mono.lufs.unwrap() - lufs).abs() < 1e-9);
    let diff = lufs - m_left.lufs.expect("left lufs");
    assert!(
        (diff - 10. * 2f64.log10()).abs() < 0.05,
        "stereo sum weight {diff}"
    );
    assert!(
        (m_left.rms_dbfs.unwrap() - m_both.rms_dbfs.unwrap() + 10. * 2f64.log10()).abs() < 1e-6
    );

    // 44.1 kHz stereo resamples to exactly 2 s at 48 kHz and measures the same tone.
    assert_eq!(rate44.len(), 2 * 96_000);
    let m44 = meter::measure(&rate44).unwrap();
    assert!((m44.lufs.unwrap() - lufs).abs() < 0.1, "{:?}", m44.lufs);
    assert!(m44.true_peak_dbtp.unwrap() >= m44.sample_peak.log10() as f64 * 20. - 0.05);

    // More than stereo channels are rejected loudly rather than downmixed.
    for channels in [3u16, 6] {
        write_float_wav(
            &root.join(format!("multi{channels}.wav")),
            channels,
            48_000,
            64,
            |_, _| 0.1,
        );
        let err = decode_audio_48k_stereo(&root.join(format!("multi{channels}.wav"))).unwrap_err();
        assert!(err.to_string().contains("mono or stereo"), "{err:#}");
        let reply = request(
            root,
            json!({"action":"get","args":{"wav":format!("multi{channels}.wav")}}),
        );
        assert!(reply.is_err(), "request must reject {channels} channels");
    }
}
