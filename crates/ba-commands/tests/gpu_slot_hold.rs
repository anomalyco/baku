//! How long a render holds its GPU slot, for EEVEE and Cycles: the window must cover the
//! rendering and nothing else (not the session, not the result's encode, stats and files), and
//! no failure path may leak a slot.
//!
//! The probe reads the slot's holder record (`gpu_slot` writes it while the slot is held and
//! clears it on release), so watching costs no locking and cannot delay a render. The test uses
//! its own slot prefix, so it never takes the machine's slots.
//!
//! GPU-backed, so #[ignore]d like the RS-11 suite. Run with:
//!
//! cargo test -p ba-commands --test gpu_slot_hold -- --ignored --test-threads=1

#![cfg(feature = "script")]

use ba_commands::{HandlerRegistry, SessionState};
use ba_protocol::BaConfig;
use ba_spec::SpecRegistry;
use blender_sys::BlenderEngine;
use serde_json::{Value, json};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

/// One emissive plane in front of a camera, black world: any render of it is bright.
const SCENE: &str = r#"
const sc = C.scene;
for (const o of [...D.objects]) D.objects.remove(o);
if (!sc.world) sc.world = D.worlds.new('World');
sc.world.use_nodes = true;
sc.world.node_tree.nodes.get('Background').inputs.get('Strength').default_value = 0.0;
const me = D.meshes.new('Plane');
me.from_pydata([[-6, -6, 0], [6, -6, 0], [6, 6, 0], [-6, 6, 0]], [], [[0, 1, 2, 3]]);
const ob = D.objects.new('Plane', me);
sc.collection.objects.link(ob);
const mat = D.materials.new('Emit');
mat.use_nodes = true;
const nt = mat.node_tree;
nt.nodes.clear();
const emission = nt.nodes.new('ShaderNodeEmission');
emission.inputs.get('Strength').default_value = 5.0;
const out = nt.nodes.new('ShaderNodeOutputMaterial');
nt.links.new(emission.outputs.get(0), out.inputs.get(0));
me.materials.append(mat);
const cam = D.objects.new('Cam', D.cameras.new('Cam'));
sc.collection.objects.link(cam);
cam.location = [0, 0, 10];
sc.camera = cam;
sc.frame_start = 1;
sc.frame_end = 3;
return true;
"#;

/// Watches the slots' holder records without locking anything.
struct Watch {
    stop: Arc<AtomicBool>,
    handle: Option<std::thread::JoinHandle<Vec<(Duration, bool)>>>,
    started: Instant,
}

impl Watch {
    fn start(prefix: &Path, slots: usize) -> Self {
        let stop = Arc::new(AtomicBool::new(false));
        let flag = Arc::clone(&stop);
        let paths: Vec<PathBuf> = (1..=slots)
            .map(|index| ba_supervisor::gpu_slot::lock_path(prefix, index))
            .collect();
        let started = Instant::now();
        let handle = std::thread::spawn(move || {
            let mut samples = Vec::new();
            let mut last = None;
            while !flag.load(Ordering::SeqCst) {
                let held = paths.iter().any(|path| {
                    std::fs::read_to_string(path).is_ok_and(|text| !text.trim().is_empty())
                });
                if last != Some(held) {
                    samples.push((started.elapsed(), held));
                    last = Some(held);
                }
                std::thread::sleep(Duration::from_millis(1));
            }
            samples
        });
        Self {
            stop,
            handle: Some(handle),
            started,
        }
    }

    /// (hold windows, the moment the watch stopped) relative to the watch's start.
    fn finish(mut self) -> (Vec<(Duration, Duration)>, Duration) {
        self.stop.store(true, Ordering::SeqCst);
        let samples = self.handle.take().expect("watch thread").join().unwrap();
        let ended = self.started.elapsed();
        let mut windows = Vec::new();
        let mut taken_at = None;
        for (at, held) in samples {
            match (held, taken_at) {
                (true, None) => taken_at = Some(at),
                (false, Some(start)) => {
                    windows.push((start, at));
                    taken_at = None;
                }
                _ => {}
            }
        }
        if let Some(start) = taken_at {
            windows.push((start, ended));
        }
        (windows, ended)
    }
}

fn ms(d: Duration) -> f64 {
    (d.as_secs_f64() * 100_000.0).round() / 100.0
}

/// Total milliseconds the slots were held, and when the last hold ended.
fn held_ms(windows: &[(Duration, Duration)]) -> (f64, Option<Duration>) {
    let total: f64 = windows.iter().map(|(a, b)| ms(*b - *a)).sum();
    (total, windows.last().map(|(_, b)| *b))
}

#[test]
#[ignore = "needs GPU"]
fn a_render_holds_its_slot_only_while_it_renders() {
    let eng = BlenderEngine::init_default(true).expect("ba_init failed");
    let handlers = HandlerRegistry::new();
    let specs = SpecRegistry::load_all();
    let mut state = SessionState::new("teartest-r2-slot-hold");
    let dir = std::env::temp_dir().join(format!("ba_r2_slot_hold_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let prefix = dir.join("gpu-slot");
    let mut cfg = BaConfig {
        gpu: ba_protocol::GpuMode::On,
        gpu_slots: 2,
        gpu_min_free_mib: 0,
        gpu_slot_prefix: Some(prefix.clone()),
        ..BaConfig::default()
    };
    let mut call = |cmd: &str, params: Value| {
        handlers.dispatch(cmd, &params, &eng, &mut state, &mut cfg, &specs)
    };
    macro_rules! ok {
        ($cmd:expr, $params:expr) => {
            call($cmd, $params).unwrap_or_else(|e| panic!("{} failed: {e:?}", $cmd))
        };
    }

    ok!("session.reset", json!({"width": 320, "height": 180}));
    ok!("script.run", json!({"code": SCENE}));
    ok!(
        "script.run",
        json!({"code": "C.scene.render.engine = 'BLENDER_EEVEE';\n\
            C.scene.eevee.taa_render_samples = 16;\n\
            C.scene.render.resolution_x = 640;\n\
            C.scene.render.resolution_y = 360;\n\
            return true;"})
    );
    // Warm: the first render of a session compiles shaders, which is not the window we measure.
    ok!(
        "render.frame",
        json!({"path": dir.join("warm.png").to_string_lossy()})
    );

    let measure = |label: &str,
                   result: &Value,
                   windows: &[(Duration, Duration)],
                   ended: Duration| {
        let (held, last) = held_ms(windows);
        eprintln!(
            "SLOT_HOLD {label}: elapsed_ms {} render_ms {} held_ms {held} windows {} call_returned_ms {} last_release_ms {}",
            result["elapsed_ms"],
            result["render_ms"],
            windows.len(),
            ms(ended),
            last.map(ms).unwrap_or(-1.0),
        );
        (held, last)
    };

    // One still.
    let watch = Watch::start(&prefix, 2);
    let frame = ok!(
        "render.frame",
        json!({"path": dir.join("one.png").to_string_lossy()})
    );
    let (windows, ended) = watch.finish();
    let (held, last) = measure("render.frame", &frame, &windows, ended);
    assert_eq!(windows.len(), 1, "one hold per render: {windows:?}");
    assert!(held > 0.0, "the render held a slot");
    assert!(
        last.is_some_and(|at| at <= ended),
        "released before the call returned"
    );

    // A sequence of three frames, encoded to MP4 when ffmpeg is there.
    let ffmpeg = std::process::Command::new("ffmpeg")
        .arg("-version")
        .output()
        .is_ok_and(|o| o.status.success());
    let mut params = json!({
        "frame_start": 1,
        "frame_end": 3,
        "out_dir": dir.join("seq").to_string_lossy(),
    });
    if ffmpeg {
        params["encode_mp4"] = json!("seq.mp4");
    }
    let watch = Watch::start(&prefix, 2);
    let seq = ok!("render.sequence", params);
    let (windows, ended) = watch.finish();
    let (_, last) = measure("render.sequence", &seq, &windows, ended);
    assert_eq!(
        windows.len(),
        1,
        "one slot for the whole sequence, not one per frame: {windows:?}"
    );
    assert!(
        last.is_some_and(|at| at < ended),
        "the slot is back before the stats and the encode: {windows:?}"
    );

    // A contact sheet of the same frames.
    let watch = Watch::start(&prefix, 2);
    let sheet = ok!(
        "render.contact_sheet",
        json!({"frames": [1, 2, 3], "path": dir.join("sheet.png").to_string_lossy()})
    );
    let (windows, ended) = watch.finish();
    let (_, last) = measure("render.contact_sheet", &sheet, &windows, ended);
    assert_eq!(
        windows.len(),
        1,
        "one slot for the whole sheet: {windows:?}"
    );
    assert!(
        last.is_some_and(|at| at < ended),
        "the slot is back before the tiles are composed and written: {windows:?}"
    );

    // The slot is free the moment a render returns.
    assert!(
        ba_supervisor::gpu_slot::try_acquire(&prefix, 2)
            .unwrap()
            .is_some(),
        "a slot is free right after the renders"
    );
    let _ = std::fs::remove_dir_all(&dir);
}
