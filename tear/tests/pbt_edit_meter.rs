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
