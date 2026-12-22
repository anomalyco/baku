//! Eval round 3 regressions: scene.inspect reports the active engine's samples, and camera.fit
//! warns when F-curves or drivers set the channel it fits. GPU-free.
//! The scene is built through script.run's bpy binding, so this needs the crate's `script` feature.

use ba_commands::{HandlerRegistry, SessionState};
use ba_protocol::BaConfig;
use ba_spec::SpecRegistry;
use crate::support::NativeEngine;
use serde_json::{Value, json};

/// One Blender per process, so every case shares one test.
#[test]
fn samples_and_fit_warnings() {
    if !crate::support::in_fresh_process() {
        return;
    }
    let mut eng = NativeEngine::init_default(false).expect("ba_init failed");
    let handlers = HandlerRegistry::new();
    let specs = SpecRegistry::load_all();
    let mut state = SessionState::new("teartest-r2-eval3-misc");
    let mut cfg = BaConfig::default();
    let mut ok = |cmd: &str, params: Value| -> Value {
        let out = handlers
            .dispatch(cmd, &params, &mut eng, &mut state, &mut cfg, &specs)
            .unwrap_or_else(|e| panic!("{cmd} failed: {e:?}"));
        let errors = ba_spec::validate_params(&out, &specs.get(cmd).unwrap().result_schema);
        assert!(
            errors.is_empty(),
            "{cmd} result vs schema: {errors:?}\n{out}"
        );
        out
    };
    ok("session.reset", json!({}));

    // scene.inspect reports the samples of the active engine.
    ok(
        "script.run",
        json!({"code": "C.scene.render.engine = 'CYCLES'; C.scene.cycles.samples = 512; C.scene.eevee.taa_render_samples = 64; return 1"}),
    );
    for detail in [false, true] {
        let inspect = ok("scene.inspect", json!({"detail": detail}));
        assert_eq!(inspect["engine"], "CYCLES");
        assert_eq!(inspect["samples"], 512, "detail={detail}");
    }
    ok(
        "script.run",
        json!({"code": "C.scene.render.engine = 'BLENDER_EEVEE'; return 1"}),
    );
    assert_eq!(ok("scene.inspect", json!({}))["samples"], 64);

    // camera.fit warns when animation sets the channel it fits, on a dry run and when applied.
    ok(
        "script.run",
        json!({"code": r#"const me = D.meshes.new('Target');
        me.from_pydata([[-1,-1,-1],[1,-1,-1],[1,1,-1],[-1,1,-1],[-1,-1,1],[1,-1,1],[1,1,1],[-1,1,1]], [], [[0,3,2,1],[4,5,6,7],[0,1,5,4],[1,2,6,5],[2,3,7,6],[3,0,4,7]]);
        const target = D.objects.new('Target', me);
        C.scene.collection.objects.link(target);
        target.location = [0, 20, 0];
        const cam = D.objects.new('FitCam', D.cameras.new('FitCam'));
        C.scene.collection.objects.link(cam);
        cam.rotation_euler = [1.5707963267948966, 0, 0];
        return 1;"#}),
    );
    let fit = |ok: &mut dyn FnMut(&str, Value) -> Value, mode: &str, apply: bool| {
        let out = ok(
            "camera.fit",
            json!({"camera": "FitCam", "objects": ["Target"], "mode": mode, "apply": apply}),
        );
        out.get("warnings").cloned()
    };
    assert_eq!(fit(&mut ok, "distance", false), None);
    assert_eq!(fit(&mut ok, "lens", false), None);
    ok(
        "script.run",
        json!({"code": "D.objects.get('FitCam').keyframe_insert('location', {frame: 1}); return 1"}),
    );
    for apply in [false, true] {
        let warnings = fit(&mut ok, "distance", apply)
            .expect("animated location warns")
            .to_string();
        assert!(
            warnings.contains("location[0] F-curve") && warnings.contains("location[2] F-curve"),
            "{warnings}"
        );
        assert!(warnings.contains("Key the fitted value"), "{warnings}");
    }
    assert_eq!(
        fit(&mut ok, "lens", false),
        None,
        "location keys do not affect a lens fit"
    );
    ok(
        "script.run",
        json!({"code": "D.objects.get('FitCam').data.keyframe_insert('lens', {frame: 1}); return 1"}),
    );
    let warnings = fit(&mut ok, "lens", true)
        .expect("animated lens warns")
        .to_string();
    assert!(warnings.contains("lens[0] F-curve"), "{warnings}");
    ok(
        "script.run",
        json!({"code": r#"const cam = D.objects.get('FitCam');
        cam.data.animation_data.action = null;
        cam.data.driver_add('lens').driver.expression = '50';
        return 1;"#}),
    );
    let warnings = fit(&mut ok, "lens", false)
        .expect("driven lens warns")
        .to_string();
    assert!(
        warnings.contains("lens[0] driver") && !warnings.contains("F-curve"),
        "{warnings}"
    );
}
