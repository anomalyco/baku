use anyhow::Result;
use ba_edit::{Project, meter, request};
use serde_json::{Value, json};
use std::fs;

#[test]
fn compressed_windows_are_read_only_and_validate_clocks() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let root = dir.path();
    fs::write(root.join("voice.m4a"), include_bytes!("tones/tone.m4a"))?;
    let get = |mut args: Value| {
        args["wav"] = json!("voice.m4a");
        request(root, json!({"action":"get","args":args}))
    };
    let frames = get(json!({"windows":[[0,1],[1,2]],"unit":"frames","rate":[30000,1001]}))?;
    assert_eq!(frames["windows"][0]["end_sample"], 1602);
    assert_eq!(frames["windows"][1]["start_sample"], 1602);
    assert_eq!(frames["windows"][1]["end_sample"], 3203);
    let seconds = get(json!({"windows":[[0,0.25],[0.25,0.5],[0.5,0.6]],"unit":"seconds"}))?;
    assert_eq!(seconds, get(json!({"step_ms":250}))?);
    assert_eq!(seconds["windows"][2]["end_sample"], 28800);
    for bad in [
        json!({"step_ms":0}),
        json!({"step_ms":1.1}),
        json!({"step_ms":u64::MAX}),
        json!({"windows":[[0,12]],"step_ms":1}),
        json!({"windows":[[0.5,1]]}),
        json!({"windows":[[-1,2]]}),
        json!({"windows":[[1,1]]}),
        json!({"windows":[[2,1]]}),
        json!({"windows":[[0,1]],"unit":"frames"}),
        json!({"windows":[[0,1]],"unit":"ms"}),
        json!({"windows":[[0,1e100]],"unit":"seconds"}),
        json!({"windows":[[0,64000000],[0,1]]}),
    ] {
        assert!(get(bad.clone()).is_err(), "{bad}");
    }
    assert!(!root.join(".baku-edit").exists());
    Ok(())
}

#[test]
fn master_windows_use_the_record_clock_and_post_sum_gain() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let root = dir.path();
    let mut wav = hound::WavWriter::create(
        root.join("in.wav"),
        hound::WavSpec {
            channels: 1,
            sample_rate: 48000,
            bits_per_sample: 16,
            sample_format: hound::SampleFormat::Int,
        },
    )?;
    for x in [i16::MIN, 0, i16::MAX, 0] {
        wav.write_sample(x)?;
    }
    wav.finalize()?;
    let p = Project::open(root)?;
    p.init(serde_json::from_value(json!({
        "schema":"baku.edit/1","rate":[30,1],"canvas":[32,32],
        "shots":{"a":{"pick":"v","takes":{"v":{"available":[0,4],"source":{"kind":"solid","rgb":[80,90,100]}}}}},
        "clips":[{"id":"a","shot":"a","at":[0,4]}],
        "stems":[{"id":"hit","source":"in.wav","at":1598}],
        "mastering":{"gain_ratio":[1,2]}
    }))?)?;
    let get = |args| request(root, json!({"action":"get","rev":0,"args":args}));
    let windows = get(json!({"mix":true,"unit":"frames","windows":[[0,1],[1,2],[2,4]]}))?;
    let rows = &windows["windows"];
    assert_eq!(rows[0]["peak_sample"], 1598);
    assert_eq!(rows[1]["peak_sample"], 0);
    assert_eq!(rows[1]["timeline_peak_sample"], 1600);
    assert_eq!(rows[1]["clipped_samples"], 0);
    assert!(rows[2]["dbtp"].is_null() && rows[2]["rms_dbfs"].is_null());
    let expected = meter::measure(&[-0.5, -0.5, 0., 0.])?;
    assert_eq!(rows[0]["dbtp"], json!(expected.true_peak_dbtp));
    let mono = request(
        root,
        json!({"action":"get","args":{"audio":"in.wav","windows":[[0,4],[1,2],[2,3]]}}),
    )?;
    assert_eq!(mono["windows"][0]["clipped_samples"], 2);
    assert!(mono["windows"][1]["dbtp"].is_null());
    assert_eq!(mono["windows"][2]["clipped_samples"], 1);
    assert!(get(json!({"mix":true,"meter":true,"stem_ids":["bad"]})).is_err());
    assert!(get(json!({"mix":true,"meter":true,"stem_ids":["hit","hit"]})).is_err());
    assert!(get(json!({"mix":true,"meter":true,"step_ms":1})).is_err());
    assert!(!root.join(".baku-edit/objects").exists());
    Ok(())
}

#[test]
fn late_short_cue_keeps_full_clock_without_printing_silence() -> Result<()> {
    let tmp = tempfile::tempdir()?;
    let root = tmp.path();
    let mut wav = hound::WavWriter::create(
        root.join("tick.wav"),
        hound::WavSpec {
            channels: 1,
            sample_rate: 48000,
            bits_per_sample: 16,
            sample_format: hound::SampleFormat::Int,
        },
    )?;
    for i in 0..14400 {
        wav.write_sample(if i == 14399 { i16::MIN } else { 0 })?;
    }
    wav.finalize()?;
    let p = Project::open(root)?;
    p.init(serde_json::from_value(json!({
        "schema":"baku.edit/1","rate":[30,1],"canvas":[32,32],
        "shots":{"a":{"pick":"v","takes":{"v":{"available":[0,3400],"source":{"kind":"solid","rgb":[80,90,100]}}}}},
        "clips":[{"id":"a","shot":"a","at":[0,3400]}],
        "stems":[{"id":"tick","role":"sfx","source":"tick.wav","at":2160000}]
    }))?)?;
    let reply = request(
        root,
        json!({"action":"get","args":{"mix":true,"meter":true}}),
    )?;
    let tick = &reply["stems"][0];
    assert_eq!(tick["start_sample"], 2160000);
    assert_eq!(tick["active_samples"], 14400);
    assert_eq!(tick["end_sample"], 2174400);
    assert_eq!(tick["peak_sample"], 2174399);
    assert_eq!(tick["clipped_samples"], 2);
    assert!((tick["rms_dbfs"].as_f64().unwrap() + 10. * 5440000f64.log10()).abs() < 1e-10);
    assert!((tick["active_rms_dbfs"].as_f64().unwrap() + 10. * 14400f64.log10()).abs() < 1e-10);
    assert!(!root.join(".baku-edit/objects").exists());
    Ok(())
}

#[test]
fn tiny_step_rejects_excessive_window_count() -> Result<()> {
    let tmp = tempfile::tempdir()?;
    let mut wav = hound::WavWriter::create(
        tmp.path().join("silence.wav"),
        hound::WavSpec {
            channels: 1,
            sample_rate: 48000,
            bits_per_sample: 16,
            sample_format: hound::SampleFormat::Int,
        },
    )?;
    for _ in 0..=4096 * 48 {
        wav.write_sample(0i16)?;
    }
    wav.finalize()?;
    let error = request(
        tmp.path(),
        json!({"action":"get","args":{"audio":"silence.wav","step_ms":1}}),
    )
    .unwrap_err();
    assert!(error.to_string().contains("4096"), "{error}");
    Ok(())
}
