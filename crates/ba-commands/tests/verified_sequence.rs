//! Exercise the public dispatch, not a parallel test renderer.
use ba_commands::{
    HandlerRegistry, SessionState,
    handlers::{jobs, render},
};
use ba_core::engine_abi::{BaConfig, GpuMode};
use ba_commands::spec_abi::SpecRegistry;
use crate::support::NativeEngine;
use serde_json::{Value, json};
use std::{
    fs,
    process::Command,
    sync::{Arc, Mutex, atomic::AtomicBool},
    time::Instant,
};

// Both the Rust still encoder and Blender's sequence writer must identify
// their default display output before the first compressed scanline.
fn assert_srgb(path: &std::path::Path) {
    let bytes = fs::read(path).unwrap();
    let mut chunks = &bytes[8..];
    let mut intents = Vec::new();
    while &chunks[4..8] != b"IDAT" {
        let n = u32::from_be_bytes(chunks[..4].try_into().unwrap()) as usize;
        if &chunks[4..8] == b"sRGB" {
            assert_eq!(n, 1);
            intents.push(chunks[8]);
        }
        chunks = &chunks[12 + n..];
    }
    assert!(
        matches!(intents.as_slice(), [0..=3]),
        "{path:?}: {intents:?}"
    );
}

#[test]
fn still_path_has_no_sequence_work() {
    let src = include_str!("../src/handlers/render.rs");
    let still = src
        .split_once("pub fn handle_frame(")
        .unwrap()
        .1
        .split_once("pub fn handle_contact_sheet(")
        .unwrap()
        .0;
    for forbidden in [
        "ba_frames",
        "ba_data_abi::frames",
        "sequence_digest",
        "freeze_sequence",
        "file_save_exact",
        "external_files_stamp",
        "frame_key(",
    ] {
        assert!(
            !still.contains(forbidden),
            "ordinary render.frame acquired {forbidden}"
        );
    }
}

// Supply the cache directory only to an isolated process. Never set a process
// environment variable in the multithreaded test harness.
fn run(gpu: bool) {
    if ba_core::cycles_live::discover_worker(&[]).is_err() {
        eprintln!("skipping verified_sequence: ba-cycles-worker not configured");
        return;
    }
    let dir = tempfile::tempdir().unwrap();
    let status = Command::new(std::env::current_exe().unwrap())
        .args([
            "--exact",
            "verified_sequence::sequence_child",
            "--nocapture",
        ])
        .env("BAKU_FRAME_STORE", dir.path().join("store"))
        .env("BA_SEQUENCE_TRIAL", if gpu { "gpu" } else { "cpu" })
        .status()
        .unwrap();
    assert!(status.success());
}

#[test]
fn verified_cycles_cpu() {
    run(false)
}

#[test]
#[ignore = "needs the GPU"]
fn verified_cycles_gpu() {
    run(true)
}

#[test]
#[ignore = "real CPU still microbenchmark, run in release mode"]
fn still_microbenchmark() {
    for policy in ["control", "verified"] {
        let root = tempfile::tempdir().unwrap();
        let mut command = Command::new(std::env::current_exe().unwrap());
        command
            .args([
                "--exact",
                "verified_sequence::sequence_child",
                "--nocapture",
            ])
            .env("BA_SEQUENCE_TRIAL", policy)
            .env("BA_STILL_OUTPUT", root.path())
            .env_remove("BAKU_FRAME_STORE");
        if policy == "verified" {
            command.env("BAKU_FRAME_STORE", root.path().join("store"));
        }
        assert!(command.status().unwrap().success());
    }
}

#[test]
fn sequence_child() {
    if !crate::support::in_fresh_process() {
        return;
    }
    let Ok(device) = std::env::var("BA_SEQUENCE_TRIAL") else {
        return;
    };
    let gpu = device == "gpu";
    ba_commands::BUILD
        .set(("test", "verified-sequence", "2026-12-14"))
        .unwrap();
    let mut eng = NativeEngine::init_default(gpu).unwrap();
    let mut cfg = BaConfig {
        gpu: if gpu { GpuMode::On } else { GpuMode::Off },
        cycles_device: if gpu { "AUTO" } else { "CPU" }.into(),
        ..Default::default()
    };
    assert_eq!(eng.gpu_enabled(), gpu);
    if gpu {
        render::init_cycles_device(&mut eng, &cfg);
    }
    let reg = HandlerRegistry::new();
    let specs = SpecRegistry::load_all();
    let mut state = SessionState::new("sequence-proof");
    eng.file_reset(64, 40, 1, 24).unwrap();
    let cube_verts: [f32; 24] = [
        -1.0, -1.0, -1.0, 1.0, -1.0, -1.0, 1.0, 1.0, -1.0, -1.0, 1.0, -1.0,
        -1.0, -1.0, 1.0, 1.0, -1.0, 1.0, 1.0, 1.0, 1.0, -1.0, 1.0, 1.0,
    ];
    let cube_faces: [i32; 24] = [
        0, 3, 2, 1, 4, 5, 6, 7, 0, 1, 5, 4,
        1, 2, 6, 5, 2, 3, 7, 6, 3, 0, 4, 7,
    ];
    eng.mesh_upload("Cube", &cube_verts, &cube_faces, &[4; 6], false)
        .unwrap();
    let cam_data = eng.create(ba_core::dom::Kind::Camera, "Camera").unwrap();
    let cam_obj = eng.create_object("Camera", Some(cam_data)).unwrap();
    let scene = eng.active_scene().unwrap();
    eng.set_vec(cam_obj, "location", &[0.0, 0.0, 6.0]).unwrap();
    eng.set_ptr(scene, "camera", Some(cam_obj)).unwrap();
    eng.rna_set_any_json("scene.render.engine", r#""CYCLES""#)
        .unwrap();
    eng.rna_set_any_json("scene.cycles.use_denoising", "false")
        .unwrap();
    eng.rna_set_any_json("scene.render.film_transparent", "true")
        .unwrap();
    let cube = eng.find(ba_core::dom::Kind::Object, "Cube").unwrap();
    for (f, x) in [(1., -1.25_f32), (7., 1.25_f32)] {
        eng.rna_set_f32_array(r#"objects["Cube"].location"#, &[x, 0., 0.])
            .unwrap();
        eng.keyframe_insert(cube, "location", 0, Some(f)).unwrap();
    }
    eng.scene_set_frame(1).unwrap();
    eng.depsgraph_update().unwrap();
    let saved_cube_bytes = eng.file_save_exact_bytes("cube.blend").unwrap();
    let mut call =
        |cmd: &str, params: &Value| reg.dispatch(cmd, params, &mut eng, &mut state, &mut cfg, &specs);
    if let Some(out) = std::env::var_os("BA_STILL_OUTPUT") {
        let root = std::path::PathBuf::from(out);
        let args = json!({"device":"CPU","width":16,"height":16,"samples":1,"path":root.join("still.png")});
        call("render.frame", &args).unwrap();
        let mut times = Vec::new();
        for _ in 0..1000 {
            let now = Instant::now();
            call("render.frame", &args).unwrap();
            times.push(now.elapsed().as_micros());
        }
        times.sort_unstable();
        let hashes = ba_data_abi::frames::HASH_CALLS.load(std::sync::atomic::Ordering::Relaxed);
        let freezes = render::SEQUENCE_FREEZES.load(std::sync::atomic::Ordering::Relaxed);
        assert_eq!((hashes, freezes), (0, 0));
        assert!(!root.join("store").exists());
        eprintln!(
            "{device} 1,000 Cycles CPU stills: p50={}us p95={}us hashes={hashes} freezes={freezes}",
            times[499], times[949]
        );
        return;
    }
    let cache = std::path::PathBuf::from(std::env::var_os("BAKU_FRAME_STORE").unwrap());
    let root = cache.parent().unwrap();
    let out = root.join("plates");
    let device = if gpu { "GPU" } else { "CPU" };
    let still =
        json!({"device":device,"width":64,"height":40,"samples":1,"path":root.join("one.png")});
    call("render.frame", &still).unwrap();
    assert_eq!(
        ba_data_abi::frames::HASH_CALLS.load(std::sync::atomic::Ordering::Relaxed),
        0
    );
    assert!(
        !cache.exists(),
        "render.frame must not initialize the frame store"
    );

    let req = json!({"out_dir":out,"frame_start":1,"frame_end":7,"device":device,"samples":1,"detail":true});
    let mut sequence = |req: &Value| {
        let events = Arc::new(Mutex::new(Vec::new()));
        let sink = events.clone();
        let plans = Arc::new(Mutex::new(Vec::new()));
        let plan = plans.clone();
        let scope = jobs::JobScope::new("progress", Arc::new(AtomicBool::new(false)), move |e| {
            sink.lock().unwrap().push(e)
        })
        .with_frame_plan(move |pending| plan.lock().unwrap().push(pending.to_vec()));
        let result =
            jobs::with_job_scope(Arc::new(scope), || call("render.sequence", req)).unwrap();
        let events = events.lock().unwrap();
        assert_eq!(events.iter().filter(|e| e.stage == "stats").count(), 7);
        let done: Vec<_> = events
            .iter()
            .filter(|e| matches!(e.stage.as_str(), "render" | render::CACHE_HIT_STAGE))
            .collect();
        assert!(done.iter().map(|e| e.frames_done).eq(1..=7), "{done:?}");
        assert!(done.iter().all(|e| e.total_frames == 7));
        assert_eq!(done.last().unwrap().progress, 1.);
        let hits = done
            .iter()
            .take_while(|e| e.stage == render::CACHE_HIT_STAGE)
            .count();
        assert_eq!(hits as u64 + result["frames_rendered"].as_u64().unwrap(), 7);
        if hits == 4 {
            assert_eq!(*plans.lock().unwrap(), [vec![1, 2, 5]]);
            assert!(done[4..].iter().map(|e| e.frame).eq([1, 2, 5]));
        }
        eprintln!(
            "verified {device} {}: {} rendered, warnings: {}",
            result["device"], result["frames_rendered"], result["warnings"]
        );
        if gpu {
            assert_ne!(result["device"], "CPU");
        }
        result
    };
    assert_eq!(sequence(&req)["frames_rendered"], 7);
    assert_srgb(&root.join("one.png"));
    assert_srgb(&ba_data_abi::frames::path(&out, 1));
    let frozen = || {
        serde_json::from_slice::<ba_data_abi::frames::Manifest>(&fs::read(out.join("frames.json")).unwrap())
            .unwrap()
    };
    let first = frozen();
    fs::write(ba_data_abi::frames::path(&out, 3), []).unwrap();
    assert_eq!(sequence(&req)["frames_rendered"], 0);
    assert!(ba_data_abi::frames::path(&out, 3).metadata().unwrap().len() > 0);
    assert_eq!(first.frames, frozen().frames);

    let store = ba_data_abi::frames::Store::new(&cache);
    for i in [0, 1, 4] {
        fs::write(
            store.blob(&first.frames[i]).unwrap(),
            if i == 4 { &b"truncated"[..] } else { &[] },
        )
        .unwrap();
    }
    let repair = sequence(&req);
    assert_eq!(repair["frames_rendered"], 3);
    assert_eq!(repair["chunks"][0]["frame_end"], 2);
    assert_eq!(repair["chunks"][1]["frame_start"], 5);
    for (r, expected) in frozen().frames.iter().zip(first.frames) {
        assert_eq!(r.pixels, expected.pixels);
    }
    // With the native codec bundle, prove both directions across real
    // handler/editor boundaries, including a completely cold second store.
    let native = std::env::var_os("BAKU_EDIT_LIB_DIR").is_some();
    if native {
        let edit = ba_edit::Project::open(root).unwrap();
        let blend = root.join("cube.blend");
        let bytes = saved_cube_bytes;
        fs::write(&blend, &bytes).unwrap();
        edit.init(ba_edit::Timeline {
            canvas: [64, 40],
            ..Default::default()
        })
        .unwrap();
        edit.apply(
            0,
            "register",
            serde_json::from_value(json!([
                {"op":"scene.set","id":"set","path":"cube.blend","scene":"Scene","camera":"Camera",
                    "available":[1,8],"settings":{"canvas":[64,40],"device":device,"samples":1}},
                {"op":"take.add","shot":"cube","take":"v1","media":{"scene":"set","available":[1,8],
                    "source":{"kind":"sequence","directory":"plates"}}},
                {"op":"clip.set","clip":{"id":"a","shot":"cube","at":[0,7],"source_in":1}}
            ]))
            .unwrap(),
        )
        .unwrap();
        fs::remove_file(blend).unwrap();
        let sealed = edit.scene("set").unwrap();
        let take = edit.snapshot().unwrap().selected("cube").unwrap().clone();
        assert_eq!(take.available, [1, 8]);
        let pins = edit.take_frames(&take, [2, 5]).unwrap();
        assert_eq!(pins.len(), 3);
        assert_eq!(pins[0].receipt.frame, 2);
        assert_eq!(edit.take_scene(&take).unwrap().unwrap().blend, sealed.blend);
        assert_eq!(
            fs::read(edit.check_blob(&sealed.blend).unwrap()).unwrap(),
            bytes
        );
        let forward = edit.build(Some(1)).unwrap();
        assert_eq!(forward.sources["cube"].hit_verified, 7);
        fs::rename(&cache, root.join("first-store")).unwrap();
        fs::rename(&out, root.join("original-plates")).unwrap();
        let reverse = edit.build(Some(1)).unwrap();
        assert_eq!(reverse.sources["cube"].rendered, 7);
        assert_eq!(forward.movies[0].sha256, reverse.movies[0].sha256);
        assert_eq!(sequence(&req)["frames_rendered"], 0);
        eprintln!("native sequence <-> edit: 7 hits each way");
    }
    let mut changed = req.clone();
    changed["samples"] = json!(2);
    assert_eq!(sequence(&changed)["frames_rendered"], 7);
    assert_eq!(
        render::SEQUENCE_FREEZES.load(std::sync::atomic::Ordering::Relaxed),
        4 + u64::from(native)
    );
}
