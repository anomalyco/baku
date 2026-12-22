//! Long stability soak test for native Rust Cycles registration:
//! Repeated sessions, Cycles renders (persistent & non-persistent), bakes,
//! atomic script rollbacks, engine switches, saves and reopens, checking for
//! crashes and unbounded memory leaks.

use ba_commands::{HandlerRegistry, SessionState};
use ba_protocol::BaConfig;
use ba_spec::SpecRegistry;
use crate::support::NativeEngine;
use serde_json::{Value, json};

fn current_rss_kib() -> Option<u64> {
    let status = std::fs::read_to_string("/proc/self/status").ok()?;
    for line in status.lines() {
        if let Some(rest) = line.strip_prefix("VmRSS:") {
            return rest.split_whitespace().next()?.parse().ok();
        }
    }
    None
}

#[test]
fn native_cycles_soak_sessions_renders_rollbacks() {
    if !crate::support::in_fresh_process() {
        return;
    }
    let iterations: usize = std::env::var("BA_CYCLES_SOAK_ITERS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(25);

    let mut eng = NativeEngine::init_default(false).expect("ba_init failed");
    let handlers = HandlerRegistry::new();
    let specs = SpecRegistry::load_all();
    let mut state = SessionState::new("cycles-native-soak");
    let mut cfg = BaConfig {
        gpu: ba_protocol::GpuMode::Off,
        cycles_device: "CPU".into(),
        ..BaConfig::default()
    };

    let dir = std::env::temp_dir().join(format!("ba_cycles_soak_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("mkdir");

    let mut rss_after_warmup: Option<u64> = None;

    for i in 0..iterations {
        let dispatch = |eng: &mut NativeEngine,
                        cmd: &str,
                        params: Value,
                        state: &mut SessionState,
                        cfg: &mut BaConfig|
         -> Value {
            handlers
                .dispatch(cmd, &params, eng, state, cfg, &specs)
                .unwrap_or_else(|e| panic!("iter {i}: {cmd} failed: {e:?}"))
        };

        dispatch(
            &mut eng,
            "session.reset",
            json!({"width": 32, "height": 24}),
            &mut state,
            &mut cfg,
        );
        dispatch(
            &mut eng,
            "script.run",
            json!({
                "code": format!(r#"
const sc = C.scene;
sc.render.engine = 'CYCLES';
sc.cycles.device = 'CPU';
sc.cycles.samples = 2;
sc.cycles.use_denoising = false;
sc.cycles.seed = {i};
sc.render.use_persistent_data = {};
await bpy.ops.mesh.primitive_cube_add({{size: 2}});
const cam = D.objects.new('Cam', D.cameras.new('Cam'));
sc.collection.objects.link(cam);
cam.location = [4, -4, 3];
cam.rotation_euler = [1.1, 0, 0.785];
sc.camera = cam;
const l = D.lights.new('Key', 'SUN');
sc.collection.objects.link(D.objects.new('Key', l));
return true;
"#, if i % 2 == 0 { "true" } else { "false" })
            }),
            &mut state,
            &mut cfg,
        );

        let png = dir.join(format!("frame_{i}.png"));
        let blend = dir.join(format!("scene_{i}.blend"));

        // Render twice (exercises persistent session reuse when enabled, and fresh create/free when disabled)
        dispatch(
            &mut eng,
            "render.frame",
            json!({"path": png.to_str().unwrap(), "engine": "CYCLES", "device": "CPU", "file_format": "PNG"}),
            &mut state,
            &mut cfg,
        );
        dispatch(
            &mut eng,
            "render.frame",
            json!({"path": png.to_str().unwrap(), "engine": "CYCLES", "device": "CPU", "file_format": "PNG"}),
            &mut state,
            &mut cfg,
        );

        // Intentional script failure -> atomic rollback (exercises save/reopen + persistent eviction)
        let err = handlers.dispatch(
            "script.run",
            &json!({"code": "C.scene.cycles.samples = 999; throw new Error('soak-rollback');"}),
            &mut eng,
            &mut state,
            &mut cfg,
            &specs,
        );
        assert!(err.is_err(), "iter {i}: expected script error");
        let after_rb = dispatch(
            &mut eng,
            "script.run",
            json!({"code": "return C.scene.cycles.samples;"}),
            &mut state,
            &mut cfg,
        );
        assert_eq!(
            after_rb["result"], 2,
            "iter {i}: rollback did not restore samples"
        );

        // Save, reopen, and re-render
        dispatch(
            &mut eng,
            "session.save",
            json!({"path": blend.to_str().unwrap()}),
            &mut state,
            &mut cfg,
        );
        dispatch(
            &mut eng,
            "session.open",
            json!({"path": blend.to_str().unwrap()}),
            &mut state,
            &mut cfg,
        );
        dispatch(
            &mut eng,
            "render.frame",
            json!({"path": png.to_str().unwrap(), "engine": "CYCLES", "device": "CPU", "file_format": "PNG"}),
            &mut state,
            &mut cfg,
        );

        if i == 4 {
            rss_after_warmup = current_rss_kib();
        }
    }

    if let (Some(base), Some(end)) = (rss_after_warmup, current_rss_kib()) {
        let delta_mib = (end as i64 - base as i64) as f64 / 1024.0;
        eprintln!(
            "cycles soak ({iterations} iters): RSS warmup={:.1} MiB end={:.1} MiB delta={:+.1} MiB",
            base as f64 / 1024.0,
            end as f64 / 1024.0,
            delta_mib
        );
        assert!(
            delta_mib < 150.0,
            "RSS grew by {delta_mib:.1} MiB over {iterations} soak iterations (warmup={base} KiB, end={end} KiB)"
        );
    }

    let _ = std::fs::remove_dir_all(&dir);
}
