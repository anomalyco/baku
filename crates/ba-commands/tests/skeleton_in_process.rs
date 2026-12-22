use ba_commands::{HandlerRegistry, SessionState};
use ba_protocol::BaConfig;
use ba_spec::SpecRegistry;
use crate::support::NativeEngine;
use serde_json::json;

/// Optional external .blend (`BA_TEST_SCENE`) for checks on a larger scene of your own.
fn test_scene() -> Option<std::path::PathBuf> {
    let path = std::path::PathBuf::from(std::env::var_os("BA_TEST_SCENE")?);
    path.is_file().then_some(path)
}

#[test]
fn in_process_skeleton_smoke_gpu_free() {
    if !crate::support::in_fresh_process() {
        return;
    }
    let mut eng = NativeEngine::init_default(false).expect("ba_init failed");
    let specs = SpecRegistry::load_all();
    let handlers = HandlerRegistry::new();
    let mut state = SessionState::new("test-skeleton");
    let mut cfg = BaConfig::default();
    assert_eq!(cfg.gpu, ba_protocol::GpuMode::Auto);
    assert_eq!(cfg.gpu_slots, 2);

    let ping = handlers
        .dispatch(
            "session.ping",
            &json!({}),
            &mut eng,
            &mut state,
            &mut cfg,
            &specs,
        )
        .unwrap();
    assert_eq!(ping["pong"], true);
    assert!(ping["blender_version"].as_str().unwrap().starts_with("5.3"));

    let info = handlers
        .dispatch(
            "session.info",
            &json!({}),
            &mut eng,
            &mut state,
            &mut cfg,
            &specs,
        )
        .unwrap();
    assert_eq!(
        info["registered_commands"].as_u64().unwrap() as usize,
        specs.all().len()
    );

    handlers
        .dispatch(
            "session.reset",
            &json!({"width": 320, "height": 180, "samples": 4}),
            &mut eng,
            &mut state,
            &mut cfg,
            &specs,
        )
        .unwrap();
    let verts: [f32; 9] = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0];
    eng.mesh_upload("Tri", &verts, &[0, 1, 2], &[3], true)
        .unwrap();
    #[cfg(feature = "script")]
    {
        let r = handlers
            .dispatch(
                "script.run",
                &json!({"code": "const o = D.objects.get('Tri'); o['jaw_open'] = 0.75; return o['jaw_open'];"}),
                &mut eng,
                &mut state,
                &mut cfg,
                &specs,
            )
            .unwrap();
        assert!((r["result"].as_f64().unwrap() - 0.75).abs() < 1e-6);
    }

    let tmp = std::env::temp_dir().join("ba_rs_skeleton_test.blend");
    let saved = handlers
        .dispatch(
            "session.save",
            &json!({"path": tmp.to_str().unwrap(), "copy": true}),
            &mut eng,
            &mut state,
            &mut cfg,
            &specs,
        )
        .unwrap();
    assert!(saved["bytes"].as_u64().unwrap() > 1000);
    let opened = handlers
        .dispatch(
            "session.open",
            &json!({"path": tmp.to_str().unwrap()}),
            &mut eng,
            &mut state,
            &mut cfg,
            &specs,
        )
        .unwrap();
    assert_eq!(opened["object_count"], 1);
    let _ = std::fs::remove_file(&tmp);

    if let Some(scene) = test_scene() {
        let count = eng.file_open(&scene).unwrap();
        let inspected: serde_json::Value =
            serde_json::from_str(&eng.scene_inspect_json().unwrap()).unwrap();
        let objs = inspected["objects"].as_array().unwrap();
        assert_eq!(objs.len(), count as usize, "inspect covers every object");
        eprintln!("BA_TEST_SCENE: {count} objects");
    }
}

#[test]
#[ignore = "needs GPU; run after training"]
fn workbench_anim_progress_gpu() {
    if !crate::support::in_fresh_process() {
        return;
    }
    use std::sync::{
        Arc,
        atomic::{AtomicI32, AtomicBool, Ordering},
    };
    let mut eng = NativeEngine::init_default(true).expect("ba_init failed");
    if let Some(scene) = test_scene() {
        eng.file_open(&scene).unwrap();
    }
    let specs = SpecRegistry::load_all();
    let handlers = HandlerRegistry::new();
    let mut state = SessionState::new("test-skeleton-prog");
    let mut cfg = BaConfig {
        gpu: ba_protocol::GpuMode::On,
        ..BaConfig::default()
    };
    let ticks = Arc::new(AtomicI32::new(0));
    let ticks_sink = Arc::clone(&ticks);
    let scope = ba_commands::handlers::jobs::JobScope::new(
        "prog-test",
        Arc::new(AtomicBool::new(false)),
        move |ev| {
            if ev.stage == "render" {
                ticks_sink.fetch_add(1, Ordering::Relaxed);
            }
        },
    );
    let out_dir = std::env::temp_dir().join("ba_rs_prog_test");
    let _ = std::fs::create_dir_all(&out_dir);
    let anim = ba_commands::handlers::jobs::with_job_scope(Arc::new(scope), || {
        handlers.dispatch(
            "render.sequence",
            &json!({
                "out_dir": out_dir,
                "engine": "BLENDER_WORKBENCH",
                "frame_start": 1,
                "frame_end": 7,
                "frame_step": 2,
                "width": 160,
                "height": 90,
                "samples": 2,
            }),
            &mut eng,
            &mut state,
            &mut cfg,
            &specs,
        )
    })
    .unwrap();
    assert_eq!(anim["frames_rendered"], 4);
    assert_eq!(ticks.load(Ordering::Relaxed), 4);
    let _ = std::fs::remove_dir_all(&out_dir);
}
