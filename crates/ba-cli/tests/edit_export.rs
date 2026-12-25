//! The standalone export goes through the CLI, no daemon or codec bundle.
use serde_json::{Value, json};
use std::{fs, process::Command};
#[test]
fn export_project_file_with_dissolve() {
    let dir = tempfile::tempdir().unwrap();
    let run = |args: &[&str]| {
        let r = Command::new(ba_bin())
            .current_dir(dir.path())
            .arg("edit")
            .args(args)
            .output()
            .unwrap();
        assert!(
            r.status.success(),
            "{} {}",
            String::from_utf8_lossy(&r.stderr),
            String::from_utf8_lossy(&r.stdout)
        );
        serde_json::from_slice::<Value>(&r.stdout).unwrap()
    };
    let solid = |rgb: [u8; 3]| json!({"pick":"v1","takes":{"v1":{"available":[-1,6],"source":{"kind":"solid","rgb":rgb}}}});
    let timeline = json!({"schema":"baku.edit/1","rate":[24000,1001],"canvas":[32,24],
        "shots":{"a":solid([255,0,0]),"b":solid([0,255,0])},
        "clips":[{"id":"out","shot":"a","at":[0,4]},{"id":"in","shot":"b","at":[4,8],"transition":{"kind":"dissolve","left":1,"right":1}}]});
    run(&["init", "--timeline", &timeline.to_string()]);
    let file = dir.path().join("project.json");
    let original = fs::read(&file).unwrap();
    let receipt = run(&[
        "export",
        "--project",
        "project.json",
        "--rev",
        "0",
        "--out",
        "out",
        "--format",
        "take",
    ]);
    let folder = dir.path().join("out");
    let doc: Value = serde_json::from_slice(&fs::read(folder.join("take.json")).unwrap()).unwrap();
    assert_eq!(doc["schema"], "baku.take/1");
    assert_eq!(doc["rate"], json!([24000, 1001]));
    for frame in [3, 4] {
        let name = doc["passes"]["plate"]["files"][frame].as_str().unwrap();
        assert!(name.ends_with(&format!("join-{frame}.exr")) && folder.join(name).is_file());
    }
    assert_eq!(receipt["frames"], 8);
    assert_eq!(fs::read(file).unwrap(), original);
}

#[test]
fn verified_adapter_lowers_handles_ties_repeats_and_stems() {
    let dir = tempfile::tempdir().unwrap();
    let mut wav = hound::WavWriter::create(
        dir.path().join("voice.wav"),
        hound::WavSpec {
            sample_rate: 48000,
            channels: 1,
            bits_per_sample: 16,
            sample_format: hound::SampleFormat::Int,
        },
    )
    .unwrap();
    for _ in 0..1000 {
        wav.write_sample(1024i16).unwrap();
    }
    wav.finalize().unwrap();
    let timeline = json!({"schema":"baku.edit/1","rate":[256,3],"canvas":[32,24],
      "shots":{"a":{"pick":"v","takes":{"v":{"available":[-2,6],"source":{"kind":"solid","rgb":[0,128,255]},
          "events":[{"id":"cue","kind":"tap","source_frame":0,"sub_frame_ppm":500000}]}}}},
      "clips":[{"id":"a","shot":"a","at":[0,1],"source_in":-1},
               {"id":"b","shot":"a","at":[1,3],"source_in":0,"ramp":[[0,0],[2,0]]}],
      "stems":[{"id":"voice","source":"voice.wav","at":12,"samples":1000}]});
    let run = |args: &[&str]| {
        let r = Command::new(ba_bin())
            .current_dir(dir.path())
            .env("BAKU_RUNTIME_DIR", dir.path().join("runtime"))
            .env("BAKU_GPU", "0")
            .env("XDG_CONFIG_HOME", dir.path())
            .env("APPDATA", dir.path())
            .env_remove("BAKU_EXTENSIONS")
            .env_remove("BAKU_EXTENSIONS_PROJECT")
            .args(["--session", "take-export"])
            .args(args)
            .output()
            .unwrap();
        assert!(r.status.success(), "{r:?}");
        serde_json::from_slice::<Value>(&r.stdout).unwrap()
    };
    run(&["edit", "init", "--timeline", &timeline.to_string()]);
    run(&["edit", "export", "--out", "bundle"]);
    let script = r#"
const bm = await ba.extensions.use("baku.blood-motion");
const doc = bm.toBloodMotionEdit("bundle", {out:"edit.json"});
const take=JSON.parse(fs.read("bundle/take.json"));
take.events[0].sample_offset=480000;
try {
    bm.toBloodMotionEdit({take,sources:JSON.parse(fs.read("bundle/sources.json")),
        shots:{"shot-0":JSON.parse(fs.read("bundle/shot-0/take.json"))}});
    throw new Error("accepted excessive offset");
} catch(e) {if (!String(e).includes("event sample offset")) throw e;}
return doc;
"#;
    let doc = run(&[
        "script.run",
        "--root",
        dir.path().to_str().unwrap(),
        "--code",
        script,
    ])["result"]
        .clone();
    run(&["session.shutdown"]);
    let saved: Value =
        serde_json::from_slice(&fs::read(dir.path().join("edit.json")).unwrap()).unwrap();
    assert_eq!(doc, saved);
    assert_eq!(doc["version"], 1);
    assert_eq!(doc["rate"], "256/3");
    assert_eq!(doc["clips"][0]["in"], 1);
    assert_eq!(doc["media"]["shot-0"]["frame_origin"], -2);
    assert_eq!(doc["media"]["shot-0"]["events"][0]["picture"], 2);
    let cut = &doc["media"]["cut-1"];
    assert_eq!(
        cut["files"],
        json!(["bundle/shot-0/0.exr", "bundle/shot-0/0.exr"])
    );
    // Baku sample 563 at frame 1; nearest-even receiver boundary is 562.
    assert_eq!(cut["events"][0]["sample_offset"], 1);
    assert_eq!(cut["events"][1]["sample_offset"], 0);
    assert_eq!(cut["events"][1]["sub_frame_ppm"], 0);
    assert_eq!(cut["events"][1]["meta"]["sub_frame_ppm"], 500000);
    assert_eq!(
        doc["clips"][2],
        json!({"id":"audio.voice","src":"audio.voice","track":10,
        "at":0,"in":0,"duration":3,"video":false,"audio":true,"audio_offset_samples":0})
    );
    assert!(
        dir.path()
            .join(doc["media"]["audio.voice"].as_str().unwrap())
            .is_file()
    );
}

#[test]
fn audio_only_export_matches_take_and_is_inspectable_without_a_project_file() -> anyhow::Result<()>
{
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
    for i in 0..48_000 {
        wav.write_sample(((i * 7919) % 12001 - 6000) as i16)?;
    }
    wav.finalize()?;
    let timeline = json!({"schema":"baku.edit/1","rate":[24,1],"canvas":[32,24],
        "shots":{"shot":{"pick":"v","takes":{"v":{"available":[0,24],"source":{"kind":"solid","rgb":[40,80,120]}}}}},
        "clips":[{"id":"c","shot":"shot","at":[0,24]}],
        "stems":[{"id":"voice","source":"in.wav","at":1300,"samples":33000},
                 {"id":"bed","source":"in.wav","role":"music","duck":{"key":"voice","duck_db":-9},
                  "fx":[{"kind":"highpass","hz":80},{"kind":"denoise"}]}]});
    let run = |args: &[&str]| -> anyhow::Result<Value> {
        let r = Command::new(ba_bin())
            .current_dir(root)
            .arg("edit")
            .args(args)
            .output()?;
        anyhow::ensure!(r.status.success(), "{r:?}");
        Ok(serde_json::from_slice(&r.stdout)?)
    };
    run(&["init", "--timeline", &timeline.to_string()])?;
    let audio = run(&["export", "--audio-only", "--out", "check"])?;
    run(&["export", "--out", "all"])?;
    let take: Value = serde_json::from_slice(&fs::read(root.join("all/take.json"))?)?;
    assert_eq!(audio["audio"], take["audio"]);
    let mut names = fs::read_dir(root.join("check"))?
        .map(|e| e.unwrap().file_name())
        .collect::<Vec<_>>();
    names.sort();
    assert_eq!(names, ["audio.json", "stem-0.wav", "stem-1.wav"]);
    for name in ["stem-0.wav", "stem-1.wav"] {
        assert_eq!(
            fs::read(root.join("check").join(name))?,
            fs::read(root.join("all").join(name))?
        );
    }
    let selected = run(&[
        "export",
        "--out",
        "one",
        "--stem",
        "bed",
        "--audio-only",
        "--rev",
        "0",
    ])?;
    assert_eq!(selected["audio"], json!([take["audio"][0]]));
    assert_eq!(fs::read_dir(root.join("one"))?.count(), 2);
    let levels = run(&[
        "get",
        "--project",
        "one",
        "--args",
        r#"{"wav":"stem-1.wav"}"#,
    ])?;
    assert_eq!(levels["samples"], 48000);
    assert_eq!(levels["meter"]["sample_rate"], 48000);
    assert!(levels["meter"]["sample_peak"].as_f64().unwrap() > 0.);
    assert_eq!(
        run(&[
            "export",
            "--out",
            "two",
            "--audio-only",
            "--stems",
            "voice,bed"
        ])?["audio"],
        take["audio"]
    );
    assert!(run(&["export", "--out", "bad", "--stem", "bed"]).is_err());
    assert!(
        run(&[
            "export",
            "--out",
            "bad",
            "--audio-only",
            "--stem",
            "missing"
        ])
        .is_err()
    );
    assert!(!root.join("bad").exists());
    Ok(())
}

#[allow(dead_code)]
fn ba_bin() -> std::path::PathBuf {
    std::env::var_os("BAKU_TEST_BA_BIN")
        .filter(|v| !v.is_empty())
        .or_else(|| std::env::var_os("BAKU_BIN").filter(|v| !v.is_empty()))
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| std::path::PathBuf::from(env!("CARGO_BIN_EXE_ba")))
}
