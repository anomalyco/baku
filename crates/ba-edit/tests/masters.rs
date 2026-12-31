//! Real build boundaries: full profile publication and failed late writers.
//! Run with tools/test-edit.sh (the normal workspace needs no native codec SDK).
use anyhow::Result;
use ba_edit::{Op, Project, Timeline};
use image::{Rgb, RgbImage};
use serde_json::{Value, json};
use std::{fs, process::Command};

#[test]
#[ignore = "requires the bundled FFmpeg SDK and ffprobe"]
fn profiles_and_publication_are_a_single_verified_generation() -> Result<()> {
    let root = tempfile::tempdir()?;
    let p = Project::open(root.path())?;
    let doc: Timeline = serde_json::from_value(json!({
        "schema":"baku.edit/1","rate":[24,1],"canvas":[160,90],
        "profiles":["sdr","hdr10","phone","web"],
        "shots":{
            "lead":{"pick":"warm","takes":{"warm":{"available":[0,12],"source":{"kind":"solid","rgb":[188,94,13]}}}},
            "tail":{"pick":"card","takes":{"card":{"available":[-2,18],"source":{"kind":"card","title":"TAKE","ink":[255,250,245],"background":[18,32,64],"blink":[1,6]}}}}
        },
        "beats":[{"id":"join","sample":20000}],
        "clips":[{"id":"a","shot":"lead","at":[0,10]},
            {"id":"b","shot":"tail","at":[10,25],"beat":"join","transition":{"kind":"dissolve","left":2,"right":2}}]
    }))?;
    p.init(doc)?;
    let b = p.build(Some(0))?;
    let masters = root.path().join("masters");
    assert_eq!(b.movies.len(), 4);
    let mut first = None;
    for m in &b.movies {
        assert_eq!(m.qa.timing.keyframes, [0, 8, 12]);
        assert_eq!(m.qa.timing.priming, 1024);
        let out = Command::new("ffprobe")
            .args([
                "-v",
                "error",
                "-select_streams",
                "a:0",
                "-show_packets",
                "-show_data_hash",
                "sha256",
                "-show_entries",
                "stream=duration_ts,time_base,start_pts:packet=data_hash",
                "-of",
                "json",
            ])
            .arg(masters.join(&b.generation).join(&m.file))
            .output()?;
        assert!(out.status.success());
        let probe: Value = serde_json::from_slice(&out.stdout)?;
        assert_eq!(probe["streams"][0]["duration_ts"], 50_000);
        assert_eq!(probe["streams"][0]["time_base"], "1/48000");
        assert_eq!(probe["streams"][0]["start_pts"], 0);
        assert_eq!(
            first.get_or_insert_with(|| probe["packets"].clone()),
            &probe["packets"]
        );
    }
    let sheet = p.sheet(Some(0))?;
    assert_eq!(sheet.sheets.seams[0].frames, [8, 9, 10, 11, 12]);
    assert_eq!(sheet.sheets.contact.frames.len(), 16);
    assert!(sheet.directory.join("contact.png").is_file());
    let media = p.media_index(Some(0), 2)?;
    assert_eq!(media.timing.keyframes, [0, 8, 12]);
    assert!(media.peak_levels.len() > 1);
    assert_eq!(media.thumbnail_pages[0].frames[1], 2);
    p.verify(Some(0))?;
    // A truncated derivative must be rebuilt, independent verified GOPs retained.
    let broken = &b.movies[0].segments[1].recipe;
    fs::write(root.path().join(".baku-edit/objects").join(broken), [])?;
    let warm = p.build(None)?;
    assert!(!warm.aac_encoded && warm.remixed.is_empty());
    let repairs: Vec<_> = warm
        .movies
        .iter()
        .flat_map(|m| &m.segments)
        .filter(|s| s.encoded)
        .map(|s| s.at)
        .collect();
    assert_eq!(repairs, [[8, 12]]);
    let current = masters.join("current.json");
    let old = fs::read(&current)?;
    let proof = ba_data_abi::frames::Frozen::new([160, 90], &"test", &"CPU")?;
    let add = serde_json::from_value(json!({"op":"take.add","shot":"lead","take":"scene",
        "media":{"available":[0,12],"source":{"kind":"scene","frozen":proof}}}))?;
    p.apply(
        0,
        "scene",
        vec![
            add,
            Op::Pick {
                shot: "lead".into(),
                take: "scene".into(),
            },
        ],
    )?;
    assert!(p.build(Some(1)).is_err());
    assert_eq!(fs::read(&current)?, old);
    let stale = p
        .build_with(Some(1), |_, run, dir| {
            p.apply(
                1,
                "switch-back",
                vec![Op::Pick {
                    shot: "lead".into(),
                    take: "warm".into(),
                }],
            )?;
            for &f in run {
                RgbImage::from_pixel(160, 90, Rgb([44, 62, 20])).save(ba_data_abi::frames::path(dir, f))?;
            }
            Ok(())
        })
        .unwrap_err();
    assert!(stale.to_string().contains("REV_CONFLICT"), "{stale:?}");
    assert_eq!(fs::read(current)?, old);
    Ok(())
}

#[test]
#[ignore = "requires the bundled FFmpeg SDK"]
fn relocated_project_recovers_picture_sound_and_grade_by_content() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let root = dir.path().join("original");
    fs::create_dir(&root)?;
    let p = Project::open(&root)?;
    p.init(Timeline {
        canvas: [96, 64],
        ..Default::default()
    })?;
    let mut wav = hound::WavWriter::create(
        root.join("sound.wav"),
        hound::WavSpec {
            channels: 1,
            sample_rate: 48000,
            bits_per_sample: 24,
            sample_format: hound::SampleFormat::Int,
        },
    )?;
    for i in 0..48000 {
        wav.write_sample(if i == 1307 { 1_800_000i32 } else { 0 })?;
    }
    wav.finalize()?;
    RgbImage::from_pixel(96, 64, Rgb([80, 142, 56])).save(root.join("title.png"))?;
    p.apply(0,"setup",serde_json::from_value(json!([
        {"op":"media.set","id":"plate","kind":"title","path":"title.png"},
        {"op":"media.set","id":"voice","kind":"dialogue","path":"sound.wav"},
        {"op":"take.add","shot":"title","take":"a","media":{"source":{"kind":"image","media":"plate"},"available":[0,24]}},
        {"op":"clip.set","clip":{"id":"a","shot":"title","at":[0,24]}},
        {"op":"stem.set","stem":{"id":"line","media":"voice","role":"dialogue"}}
    ]))?)?;
    let first = p.build(Some(1))?;
    let movie = &first.movies[0];
    let saved_path = format!("masters/{}/{}", first.generation, movie.file);
    p.snapshot_save(1, "save", "reference")?;
    p.apply(
        2,
        "look",
        serde_json::from_value(json!([
            {"op":"grade.set","grade":{"exposure_milli_ev":1000}},
            {"op":"mastering.set","mastering":{"gain_ratio":[1,2]}},
            {"op":"media.set","id":"reference","kind":"video","path":saved_path}
        ]))?,
    )?;
    let idx = p.asset_index("reference")?;
    assert_eq!(idx.keyframes, [0]);
    assert_eq!(idx.duration_samples, Some(48000));
    assert_eq!(idx.hash, movie.blake3);
    assert!(!idx.thumbnail_pages.is_empty() && !idx.peak_levels.is_empty());
    let changed = p.build(Some(3))?;
    assert_eq!(
        changed.sound.meter.sample_peak,
        first.sound.meter.sample_peak * 0.5
    );
    assert_ne!(
        changed.movies[0].segments[0].payload,
        movie.segments[0].payload
    );
    assert_ne!(changed.sound.aac, first.sound.aac);
    assert!(changed.remixed.is_empty());
    fs::remove_file(root.join("title.png"))?;
    fs::remove_file(root.join("sound.wav"))?;
    fs::remove_dir_all(root.join(".baku-edit"))?;
    let relocated = dir.path().join("new");
    fs::rename(root, &relocated)?;
    let reopened = Project::open(relocated.join("project.json"))?;
    reopened.snapshot_restore(3, "restore", "reference")?;
    let restored = reopened.build(Some(4))?;
    assert_eq!(restored.root, first.root);
    assert_eq!(restored.movies[0].blake3, movie.blake3);
    assert_eq!(restored.sound.aac, first.sound.aac);
    Ok(())
}

#[test]
#[ignore = "requires the bundled FFmpeg SDK"]
fn project_file_requests_return_the_actual_published_paths() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let project = dir.path().join("project.json");
    let init = json!({"action":"init","args":{"timeline":{
        "schema":"baku.edit/1","rate":[24,1],"canvas":[96,64],
        "shots":{"s":{"pick":"a","takes":{"a":{"available":[0,4],"source":{"kind":"solid","rgb":[22,42,64]}}}}},
        "clips":[{"id":"c","shot":"s","at":[0,4]}]
    }}});
    ba_edit::request(&project, init)?;
    for action in ["build", "verify"] {
        let result = ba_edit::request(&project, json!({"action":action}))?;
        let proof = std::path::Path::new(result["proof"].as_str().unwrap());
        let folder = std::path::Path::new(result["directory"].as_str().unwrap());
        assert!(proof.is_file(), "{action}: {proof:?}");
        assert!(folder.join("sdr.mp4").is_file());
        assert_eq!(proof, folder.join("proof.json"));
    }
    Ok(())
}

#[test]
#[ignore = "requires the bundled FFmpeg SDK and independent ffprobe"]
fn end_of_edit_crest_survives_aac_true_peak_verification() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let p = Project::open(dir.path())?;
    let mut wav = hound::WavWriter::create(
        dir.path().join("edge.wav"),
        hound::WavSpec {
            channels: 1,
            sample_rate: 48000,
            bits_per_sample: 32,
            sample_format: hound::SampleFormat::Float,
        },
    )?;
    for _ in 0..47996 {
        wav.write_sample(0f32)?;
    }
    for s in [-0.8f32, 0.8, 0.8, -0.8] {
        wav.write_sample(s)?;
    }
    wav.finalize()?;
    let t = serde_json::from_value(json!({
        "schema":"baku.edit/1","rate":[24,1],"canvas":[96,64],
        "shots":{"s":{"pick":"a","takes":{"a":{"available":[0,24],"source":{"kind":"solid","rgb":[22,42,64]}}}}},
        "clips":[{"id":"c","shot":"s","at":[0,24]}],
        "stems":[{"id":"edge","source":"edge.wav"}]
    }))?;
    p.init(t)?;
    let b = p.build(None)?;
    let proof = p.verify(Some(0))?;
    let movie = dir
        .path()
        .join("masters")
        .join(&b.generation)
        .join("sdr.mp4");
    let graph = format!(
        "amovie={}:dec_threads=1,atrim=end_sample=48000,apad=pad_len=4800,ebur128=metadata=1:peak=true",
        movie.file_name().unwrap().to_string_lossy()
    );
    let out = Command::new("ffprobe")
        .current_dir(movie.parent().unwrap())
        .args([
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            &graph,
            "-show_frames",
            "-of",
            "json",
        ])
        .output()?;
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let frames: Value = serde_json::from_slice(&out.stdout)?;
    let peak = frames["frames"].as_array().unwrap().last().unwrap()["tags"]["lavfi.r128.true_peak"]
        .as_str()
        .unwrap()
        .parse::<f64>()?;
    let db = 20. * peak.log10();
    let reported = proof.movies[0].qa.decoded_sound.true_peak_dbtp.unwrap();
    eprintln!(
        "AAC tail: native {reported:.3}, independent {db:.3} dBTP, gain reduction {:.3} dB",
        b.sound.reduction_db
    );
    assert!(peak > 0. && db <= -1. && reported <= -1. && (db - reported).abs() < 0.3);
    assert_eq!(proof.movies[0].qa.timing.audio_samples, 48000);
    Ok(())
}

#[test]
#[ignore = "requires the bundled FFmpeg SDK"]
fn two_sequences_still_and_wav_rebuild_only_the_changed_clip() -> Result<()> {
    let d = tempfile::tempdir()?;
    let root = d.path();
    fs::create_dir(root.join("shot"))?;
    let paint =
        |name: &str, grey| RgbImage::from_pixel(96, 64, Rgb([grey; 3])).save(root.join(name));
    paint("shot/f10.png", 180)?;
    paint("shot/f2.png", 30)?;
    paint("x.png", 110)?;
    paint("card.png", 220)?;
    let mut wav = hound::WavWriter::create(
        root.join("track.wav"),
        hound::WavSpec {
            channels: 1,
            sample_rate: 48000,
            bits_per_sample: 16,
            sample_format: hound::SampleFormat::Int,
        },
    )?;
    for i in 0..48000 {
        wav.write_sample(((i as f32 * 0.1).sin() * 2500.) as i16)?;
    }
    wav.finalize()?;
    let mut req = json!({"action":"build","args":{"conform":{"canvas":[96,64],
        "clips":[{"images":"shot","frames_per_image":2,"hold_frames":2},
                 {"images":["x.png","shot/f2.png","x.png"]},
                 {"still":"card.png","hold_frames":15}],
        "audio":{"path":"track.wav"}}}});
    let run = |req: &Value| -> Result<ba_edit::Build> {
        let r = ba_edit::request(root, req.clone())?;
        Ok(serde_json::from_slice(&fs::read(
            r["proof"].as_str().unwrap(),
        )?)?)
    };
    let first = run(&req)?;
    let p = Project::open(root)?;
    let timeline = p.snapshot()?;
    assert_eq!(first.cuts, [6, 9]);
    let mut luma = Vec::new();
    ba_edit::codec::decode(
        &root.join("masters").join(&first.generation).join("sdr.mp4"),
        ba_edit::Profile::Sdr.video(&timeline),
        24,
        48000,
        |_, planes| {
            luma.push(planes[0][0]);
            Ok(())
        },
    )?;
    assert_eq!(luma.len(), 24);
    assert!(
        luma[0] < luma[6] && luma[6] < luma[2] && luma[2] < luma[9],
        "{luma:?}"
    );
    for (i, expected) in [0, 0, 2, 2, 2, 2, 6, 0, 6]
        .into_iter()
        .chain([9; 15])
        .enumerate()
    {
        assert!(luma[i].abs_diff(luma[expected]) < 4, "{luma:?}");
    }
    let warm = run(&req)?;
    assert_eq!(warm.revision, 0);
    assert_eq!(first.movies[0].sha256, warm.movies[0].sha256);
    assert!(warm.movies[0].segments.iter().all(|s| !s.encoded));
    assert!(!warm.aac_encoded && warm.remixed.is_empty());
    paint("x.png", 80)?;
    assert!(run(&req).is_err());
    p.verify(Some(0))?;
    req["rev"] = json!(0);
    let changed = run(&req)?;
    assert_eq!(changed.revision, 1);
    assert!(!changed.aac_encoded && changed.remixed.is_empty());
    assert_eq!(first.sound.aac, changed.sound.aac);
    let segments = &changed.movies[0].segments;
    assert_eq!(
        segments
            .iter()
            .filter(|s| s.encoded)
            .map(|s| s.at)
            .collect::<Vec<_>>(),
        [[6, 9]]
    );
    for i in [0, 2] {
        assert_eq!(segments[i].payload, first.movies[0].segments[i].payload);
    }
    assert!(run(&req).is_err());
    assert_eq!(p.undo(1, "restore")?.root, first.root);
    Ok(())
}

#[test]
#[ignore = "requires the bundled FFmpeg SDK"]
fn dsp_cache_resume_and_master_seeks_are_sample_exact() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let p = Project::open(dir.path())?;
    let mut wav = hound::WavWriter::create(
        dir.path().join("voice.wav"),
        hound::WavSpec {
            channels: 1,
            sample_rate: 48000,
            bits_per_sample: 16,
            sample_format: hound::SampleFormat::Int,
        },
    )?;
    for i in 0..144000 {
        wav.write_sample(
            ((i as f64 * 0.057).sin() * 3000. + (i as f64 * 0.006).cos() * 1500.) as i16,
        )?;
    }
    wav.finalize()?;
    p.init(serde_json::from_value(json!({
        "schema":"baku.edit/1","rate":[24,1],"canvas":[96,64],
        "shots":{"a":{"pick":"v","takes":{"v":{"available":[0,72],"source":{"kind":"solid","rgb":[80,90,100]}}}}},
        "clips":[{"id":"a","shot":"a","at":[0,72]}],
        "stems":[{"id":"vo","source":"voice.wav","fx":[{"kind":"highpass","hz":80},{"kind":"denoise","strength":0.4},{"kind":"compressor","ratio":3,"threshold_db":-30,"attack_ms":5,"release_ms":60}]}]
    }))?)?;
    let cold = p.build(None)?;
    let dry = p.audio_source(None)?.read(0, 144000)?;
    fs::remove_file(
        dir.path()
            .join(".baku-edit/objects")
            .join(&cold.sound.pcm_keys[3]),
    )?;
    let warm = p.build(None)?;
    assert_eq!(warm.remixed, [[72000, 96000]]);
    assert_eq!(cold.sound.blocks, warm.sound.blocks);
    assert_eq!(cold.sound.aac, warm.sound.aac);
    assert_eq!(p.audio_source(None)?.read(0, 144000)?, dry);
    p.apply(
        0,
        "master",
        serde_json::from_value(
            json!([{"op":"mastering.set","mastering":{"fx":[{"kind":"soft_clip","drive_db":6}]}}]),
        )?,
    )?;
    let mastered = p.build(None)?;
    assert!(mastered.remixed.is_empty());
    let a = p.audio_source(None)?;
    let print = a.read(23900, 96001)?;
    for (&got, &v) in print.iter().zip(&dry[47800..]) {
        assert_eq!(got, (f64::from(v) * 10f64.powf(0.3)).tanh() as f32);
    }
    let missing = dir
        .path()
        .join(".baku-edit/objects")
        .join(&cold.sound.pcm_keys[3]);
    fs::remove_file(&missing)?;
    let run = |action, args| ba_edit::request(dir.path(), json!({"action":action,"args":args}));
    let windows = run("get", json!({"mix":true,"windows":[[23900,119901]]}))?;
    let reference = ba_edit::meter::measure(&print)?;
    let row = &windows["windows"][0];
    assert_eq!(row["peak_sample"], reference.peak_sample);
    assert_eq!(row["rms_dbfs"], json!(reference.rms_dbfs));
    assert_eq!(row["dbtp"], json!(reference.true_peak_dbtp));
    let verified = run("verify", json!({"stems":true}))?;
    let measured = run("get", json!({"mix":true,"meter":true}))?;
    assert_eq!(verified["stems"], measured["stems"]);
    assert!(
        !missing.exists(),
        "inspection must not republish a missing block"
    );
    p.verify(None)?;
    Ok(())
}

#[test]
#[ignore = "requires the bundled FFmpeg SDK"]
fn warm_build_rechecks_master_proof_and_sealed_png_bytes() -> Result<()> {
    let temp = tempfile::tempdir()?;
    let root = temp.path();
    RgbImage::from_pixel(96, 64, Rgb([16, 160, 56])).save(root.join("still.png"))?;
    let p = Project::open(root)?;
    p.init(serde_json::from_value(json!({
        "schema":"baku.edit/1","rate":[24,1],"canvas":[96,64],
        "shots":{"s":{"pick":"a","takes":{"a":{"available":[0,1],"source":{"kind":"png","images":"still.png"}}}}},
        "clips":[{"id":"c","shot":"s","at":[0,24],"ramp":[[0,0],[24,0]]}]
    }))?)?;
    let cold = p.build(None)?;
    let warm = p.build(None)?;
    let path = |b: &ba_edit::Build| root.join("masters").join(&b.generation).join("sdr.mp4");
    let original = fs::read(path(&cold))?;
    assert_eq!(fs::read(path(&warm))?, original);
    assert_eq!(warm.sources["s"].hit_verified, 1);
    assert!(warm.movies[0].segments.iter().all(|s| !s.encoded));
    let mut changed = original.clone();
    let middle = changed.len() / 2;
    changed[middle] ^= 1;
    fs::write(path(&warm), changed)?;
    assert!(p.verify(None).is_err());
    let repair = p.build(None)?;
    assert_eq!(fs::read(path(&repair))?, original);
    assert_eq!(fs::read(path(&cold))?, original);
    fs::write(path(&repair), &original[..middle])?;
    assert!(p.verify(None).is_err());
    let restored = p.build(None)?;
    assert_eq!(fs::read(path(&restored))?, original);
    let proof = path(&restored).with_file_name("proof.json");
    fs::write(proof, b"{}")?;
    assert!(p.verify(None).is_err());
    assert!(
        ba_edit::request(
            root,
            json!({"action":"get","args":{"mix":true,"step_ms":250}})
        )
        .is_err()
    );
    let blobs = root.join(".baku-edit/source/blobs");
    let frame = fs::read_dir(blobs)?.next().unwrap()?.path();
    let mut png = fs::read(&frame)?;
    let last = png.len() - 1;
    png[last] ^= 1;
    fs::write(&frame, png)?;
    let recovered = p.build(None)?;
    assert_eq!(recovered.sources["s"].rejected, 1);
    assert_eq!(fs::read(frame)?, fs::read(root.join("still.png"))?);
    assert_eq!(fs::read(path(&recovered))?, original);
    p.verify(None)?;
    Ok(())
}

#[test]
#[ignore = "requires the bundled FFmpeg SDK"]
fn warm_build_rejects_same_length_edits_with_restored_mtime() -> Result<()> {
    let temp = tempfile::tempdir()?;
    let root = temp.path();
    RgbImage::from_pixel(96, 64, Rgb([45, 153, 67])).save(root.join("still.png"))?;
    let p = Project::open(root)?;
    p.init(serde_json::from_value(json!({
        "schema":"baku.edit/1","rate":[24,1],"canvas":[96,64],
        "shots":{"s":{"pick":"a","takes":{"a":{"available":[0,1],"source":{"kind":"png","images":"still.png"}}}}},
        "clips":[{"id":"c","shot":"s","at":[0,24],"ramp":[[0,0],[24,0]]}]
    }))?)?;
    p.build(None)?;
    let warm = p.build(None)?;
    let change = |file: &std::path::Path| -> Result<Vec<u8>> {
        let old = fs::read(file)?;
        let stamp = file.metadata()?.modified()?;
        let mut edited = old.clone();
        edited[old.len() / 2] ^= 1;
        fs::write(file, edited)?;
        fs::File::options()
            .write(true)
            .open(file)?
            .set_modified(stamp)?;
        assert_eq!(file.metadata()?.modified()?, stamp);
        Ok(old)
    };
    let master = |b: &ba_edit::Build| root.join("masters").join(&b.generation).join("sdr.mp4");
    let old = change(&master(&warm))?;
    let rebuilt = p.build(None)?;
    assert_eq!(fs::read(master(&rebuilt))?, old);
    let obj = root
        .join(".baku-edit/objects")
        .join(&warm.movies[0].segments[0].recipe);
    let old = change(&obj)?;
    assert!(p.build(None)?.movies[0].segments[0].encoded);
    assert_eq!(fs::read(obj)?, old);
    let first =
        |dir: &str| -> Result<_> { Ok(fs::read_dir(root.join(dir))?.next().unwrap()?.path()) };
    let png = first(".baku-edit/source/blobs")?;
    let old = change(&png)?;
    assert_eq!(p.build(None)?.sources["s"].rejected, 1);
    assert_eq!(fs::read(png)?, old);
    let source = first("media/blobs")?;
    change(&source)?;
    assert!(p.build(None).is_err());
    Ok(())
}

#[test]
#[ignore = "requires the bundled FFmpeg SDK"]
fn pictures_reach_the_master_as_they_are_and_fade_in_light() -> Result<()> {
    let patches = [
        [0; 3], [16; 3], [64; 3], [128; 3], [192; 3], [235; 3], [255; 3], [196, 140, 100],
    ];
    let next = [235, 60, 20];
    let light = |c: u8| {
        let c = f64::from(c) / 255.;
        if c <= 0.04045 { c / 12.92 } else { ((c + 0.055) / 1.055).powf(2.4) }
    };
    let code = |l: f64| {
        let c = if l <= 0.003_130_8 { 12.92 * l } else { 1.055 * l.powf(1. / 2.4) - 0.055 };
        (255. * c).round() as u8
    };
    // The plain path, then the linear compositor.
    for grade in [json!({}), json!({"filter":"lanczos3"})] {
        let dir = tempfile::tempdir()?;
        let picture = RgbImage::from_fn(256, 64, |x, _| Rgb(patches[x as usize / 32]));
        for i in 0..16 {
            picture.save(dir.path().join(format!("f_{i:04}.png")))?;
        }
        let p = Project::open(dir.path())?.with_gpu(false);
        p.init(serde_json::from_value(json!({
            "schema":"baku.edit/1","rate":[24,1],"canvas":[256,64],"grade":grade,
            "shots":{
                "a":{"pick":"a","takes":{"a":{"available":[0,16],"source":{"kind":"png","images":"f_*.png"}}}},
                "b":{"pick":"b","takes":{"b":{"available":[-4,16],"source":{"kind":"solid","rgb":next}}}}},
            "clips":[{"id":"a","shot":"a","at":[0,10]},
                {"id":"b","shot":"b","at":[10,20],"transition":{"kind":"dissolve","left":2,"right":3}}]
        }))?)?;
        let b = p.build(None)?;
        let path = dir.path().join("masters").join(&b.generation).join("sdr.mp4");
        let v = ba_edit::codec::Video {
            rate: ba_edit::time::Rate::new(24, 1)?,
            size: [256, 64],
            hdr: false,
            crf: 16,
        };
        let samples = usize::try_from(v.rate.sample(20)?)?;
        ba_edit::codec::decode(&path, v, 20, samples, |i, planes| {
            // Frames 8 to 12 are the fade; frame 10 is its middle.
            let mix = [0., 0., 0., 0., 0., 0., 0., 0., 0., 0.25, 0.5, 0.75, 1.];
            let t = mix.get(i as usize).copied().unwrap_or(1.);
            for (n, patch) in patches.iter().enumerate() {
                // Apply the matrix and nothing else, as players do.
                let x = n * 32 + 16;
                let y = (f64::from(planes[0][32 * 256 + x]) - 16.) / 219.;
                let [cb, cr] = [1, 2].map(|c| (f64::from(planes[c][16 * 128 + x / 2]) - 128.) / 224.);
                let got = [y + 1.5748 * cr, y - 0.187_324 * cb - 0.468_124 * cr, y + 1.8556 * cb]
                    .map(|c| (255. * c).round().clamp(0., 255.) as u8);
                for c in 0..3 {
                    let want = code((1. - t) * light(patch[c]) + t * light(next[c]));
                    assert!(got[c].abs_diff(want) <= 2, "frame {i}, {patch:?}: {got:?}, not {want}");
                }
            }
            Ok(())
        })?;
        p.verify(None)?;
    }
    Ok(())
}
