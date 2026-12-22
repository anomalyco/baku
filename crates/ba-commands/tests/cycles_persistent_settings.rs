//! A warm (persistent-data) Cycles render after a Cycles settings change equals a cold render
//! of the same saved state: sample count (the scene's samples and the render.frame override, and
//! the restore after the override), adaptive sampling, seed, sampling pattern, bounces, denoise,
//! and with motion blur on: the shutter time, the motion blur position and the sample count (set
//! and keyed).
//! Cycles CPU, so it runs without a GPU.

use ba_commands::{HandlerRegistry, SessionState};
use ba_protocol::BaConfig;
use ba_spec::SpecRegistry;
use crate::support::NativeEngine;
use serde_json::{Value, json};
use std::path::Path;

/// The command runner the helpers take.
type OkFn<'a> = dyn FnMut(&str, Value) -> Value + 'a;

/// The scene every check starts from: deterministic Cycles CPU settings, a camera looking at the
/// origin, a monkey and a point light.
const SCENE: &str = r#"
const sc = C.scene;
sc.render.engine = 'CYCLES';
sc.cycles.samples = 4;
sc.cycles.use_denoising = false;
sc.cycles.seed = 0;
sc.cycles.use_animated_seed = false;
sc.render.dither_intensity = 0.0;
sc.view_settings.view_transform = 'Standard';
const look = (ob, at) => {
  const d = Vector(at).sub(ob.location);
  const back = d.mul(-1 / d.length);
  const right = Vector([0, 0, 1]).cross(back).normalized();
  const up = back.cross(right);
  ob.rotation_euler = Matrix([[right.x, up.x, back.x], [right.y, up.y, back.y], [right.z, up.z, back.z]]).to_euler('XYZ').toArray();
};
const cam = D.objects.new('Cam', D.cameras.new('Cam'));
sc.collection.objects.link(cam);
cam.location = [5.0, -5.0, 3.5];
look(cam, [0, 0, 0]);
sc.camera = cam;
await bpy.ops.mesh.primitive_monkey_add();
C.active_object.name = 'Base';
const key = D.lights.new('Key', 'POINT');
const keyObject = D.objects.new('Key', key);
sc.collection.objects.link(keyObject);
key.energy = 800.0;
keyObject.location = [3.0, -2.0, 4.0];
if (!sc.world) sc.world = D.worlds.new('World');
sc.world.use_nodes = true;
const background = sc.world.node_tree.nodes.get('Background');
background.inputs.get('Color').default_value = [0.05, 0.06, 0.08, 1];
background.inputs.get('Strength').default_value = 1.0;
return true;
"#;

/// Motion blur on, the monkey moving +0.75 along x per frame around frames 1 to 5, a still cube
/// below it whose `velocity` attribute (36 units/s along x) is its motion, the settings
/// the earlier checks changed back to the scene's, and the world as the only light: an object
/// Cycles re-syncs on every render (a light) would resample every object's motion and hide a
/// stale shutter interval.
const MOTION: &str = r#"
const sc = C.scene;
D.objects.remove(D.objects.get('Key'));
sc.world.node_tree.nodes.get('Background').inputs.get('Strength').default_value = 3.0;
sc.cycles.samples = 4;
sc.cycles.use_denoising = false;
sc.cycles.sampling_pattern = 'AUTOMATIC';
sc.render.use_motion_blur = true;
const base = D.objects.get('Base');
for (const [frame, x] of [[-20, -17.25], [1, -1.5], [5, 1.5], [25, 16.5]]) {
  base.location = [x, 0, 0];
  base.keyframe_insert('location', {index: 0, frame});
}
await bpy.ops.mesh.primitive_cube_add({size: 1, location: [0, 0, -1.6]});
const streak = C.active_object;
streak.name = 'Streak';
const velocity = streak.data.attributes.new('velocity', 'FLOAT_VECTOR', 'POINT');
velocity.data.foreach_set('vector', new Float32Array(streak.data.vertices.length * 3).map((_, i) => (i % 3 === 0 ? 36.0 : 0.0)));
sc.frame_set(1);
"#;

/// render.configure's samples write both engines' sample counts.
const SET_SAMPLES: &str =
    "C.scene.eevee.taa_render_samples = %samples%; C.scene.cycles.samples = %samples%;";

fn samples(n: i32) -> String {
    SET_SAMPLES.replace("%samples%", &n.to_string())
}

fn read_rgba(path: &Path) -> Vec<u8> {
    image::open(path)
        .unwrap_or_else(|e| panic!("failed to open {}: {e}", path.display()))
        .to_rgba8()
        .into_raw()
}

fn max_diff(a: &[u8], b: &[u8]) -> u8 {
    assert_eq!(a.len(), b.len(), "image sizes differ");
    a.iter()
        .zip(b)
        .map(|(x, y)| x.abs_diff(*y))
        .max()
        .unwrap_or(0)
}

fn run(ok: &mut OkFn<'_>, code: &str) {
    ok("script.run", json!({"code": code}));
}

#[test]
fn warm_cycles_render_after_settings_change_equals_cold() {
    if !crate::support::in_fresh_process() {
        return;
    }
    let mut eng = NativeEngine::init_default(false).expect("ba_init failed");
    let handlers = HandlerRegistry::new();
    let specs = SpecRegistry::load_all();
    let mut state = SessionState::new("teartest-fix-cycles-persistent-samples");
    let mut cfg = BaConfig {
        gpu: ba_protocol::GpuMode::Off,
        cycles_device: "CPU".into(),
        ..BaConfig::default()
    };
    let mut ok = |cmd: &str, params: Value| -> Value {
        handlers
            .dispatch(cmd, &params, &mut eng, &mut state, &mut cfg, &specs)
            .unwrap_or_else(|e| panic!("{cmd} {params} failed: {e:?}"))
    };
    let dir = std::env::temp_dir().join(format!("ba_cycles_persist_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("mkdir");
    let png = |name: &str| dir.join(format!("{name}.png"));

    ok("session.reset", json!({"width": 48, "height": 27}));
    ok("script.run", json!({"code": SCENE}));

    let mut failures = Vec::new();
    let check = |ok: &mut OkFn<'_>,
                 label: &str,
                 change: &dyn Fn(&mut OkFn<'_>),
                 warm_params: Value|
     -> Option<String> {
        // Warm up persistent data with the current settings, then change one.
        ok(
            "render.frame",
            json!({"frame": 1, "path": png(&format!("{label}_before")).to_string_lossy()}),
        );
        change(ok);
        let mut params = warm_params;
        params["frame"] = json!(1);
        params["path"] = json!(png(&format!("{label}_warm")).to_string_lossy());
        ok("render.frame", params);
        let blend = dir.join(format!("{label}.blend"));
        ok(
            "session.save",
            json!({"path": blend.to_string_lossy(), "copy": true}),
        );
        ok("session.open", json!({"path": blend.to_string_lossy()}));
        ok(
            "render.frame",
            json!({"frame": 1, "path": png(&format!("{label}_cold")).to_string_lossy()}),
        );
        let d = max_diff(
            &read_rgba(&png(&format!("{label}_warm"))),
            &read_rgba(&png(&format!("{label}_cold"))),
        );
        (d != 0).then(|| format!("{label}: warm differs from cold by up to {d}/255"))
    };
    let rna = |path: &'static str, value: Value| {
        move |ok: &mut OkFn<'_>| {
            run(ok, &format!("C.scene.{} = {};", path, js_value(&value)));
        }
    };

    failures.extend(check(
        &mut ok,
        "samples_configure",
        &|ok| run(ok, &samples(1)),
        json!({}),
    ));
    failures.extend(check(
        &mut ok,
        "samples_configure_up",
        &|ok| run(ok, &samples(4)),
        json!({}),
    ));
    // render.frame's samples override: the warm render uses 2 spp, the saved scene keeps 4, so the
    // cold render runs at 2 spp too via the same override.
    {
        ok(
            "render.frame",
            json!({"frame": 1, "path": png("override_before").to_string_lossy()}),
        );
        ok(
            "render.frame",
            json!({"frame": 1, "samples": 2, "path": png("override_warm").to_string_lossy()}),
        );
        // The restore after the override: the next plain render is back at 4 spp.
        ok(
            "render.frame",
            json!({"frame": 1, "path": png("override_restored_warm").to_string_lossy()}),
        );
        let blend = dir.join("override.blend");
        ok(
            "session.save",
            json!({"path": blend.to_string_lossy(), "copy": true}),
        );
        ok("session.open", json!({"path": blend.to_string_lossy()}));
        ok(
            "render.frame",
            json!({"frame": 1, "path": png("override_restored_cold").to_string_lossy()}),
        );
        ok("session.open", json!({"path": blend.to_string_lossy()}));
        ok(
            "render.frame",
            json!({"frame": 1, "samples": 2, "path": png("override_cold").to_string_lossy()}),
        );
        for (warm, cold) in [
            ("override_warm", "override_cold"),
            ("override_restored_warm", "override_restored_cold"),
        ] {
            let d = max_diff(&read_rgba(&png(warm)), &read_rgba(&png(cold)));
            if d != 0 {
                failures.push(format!("{warm}: warm differs from cold by up to {d}/255"));
            }
        }
    }
    failures.extend(check(
        &mut ok,
        "adaptive_threshold",
        &rna("cycles.adaptive_threshold", json!(0.5)),
        json!({}),
    ));
    failures.extend(check(
        &mut ok,
        "adaptive_off",
        &rna("cycles.use_adaptive_sampling", json!(false)),
        json!({}),
    ));
    failures.extend(check(
        &mut ok,
        "seed",
        &rna("cycles.seed", json!(7)),
        json!({}),
    ));
    failures.extend(check(
        &mut ok,
        "sampling_pattern",
        &rna("cycles.sampling_pattern", json!("BLUE_NOISE")),
        json!({}),
    ));
    failures.extend(check(
        &mut ok,
        "max_bounces",
        &rna("cycles.max_bounces", json!(1)),
        json!({}),
    ));
    failures.extend(check(
        &mut ok,
        "denoise_on",
        &rna("cycles.use_denoising", json!(true)),
        json!({}),
    ));
    failures.extend(check(
        &mut ok,
        "rna_set_samples",
        &|ok| run(ok, "C.scene.cycles.samples = 3;"),
        json!({}),
    ));
    // Motion blur on the moving monkey and the velocity cube: the shutter interval (shutter time, position)
    // and the sample count, which indexes the blue-noise sequence the shutter time is drawn from.
    run(&mut ok, MOTION);
    failures.extend(check(
        &mut ok,
        "motion_blur_shutter",
        &rna("render.motion_blur_shutter", json!(1.5)),
        json!({}),
    ));
    failures.extend(check(
        &mut ok,
        "motion_blur_position",
        &rna("render.motion_blur_position", json!("START")),
        json!({}),
    ));
    failures.extend(check(
        &mut ok,
        "motion_samples_down",
        &|ok| run(ok, &samples(1)),
        json!({}),
    ));
    // Keyed samples: frame 2 renders at 8 spp, then frame 1 at 1 spp warm, while the scene's
    // own value stays at frame 1's.
    {
        run(
            &mut ok,
            "const c = C.scene.cycles;\n\
             c.samples = 1; c.keyframe_insert('samples', {frame: 1});\n\
             c.samples = 8; c.keyframe_insert('samples', {frame: 2});\n\
             C.scene.frame_set(1);",
        );
        ok(
            "render.frame",
            json!({"frame": 2, "path": png("keyed_samples_before").to_string_lossy()}),
        );
        ok(
            "render.frame",
            json!({"frame": 1, "path": png("keyed_samples_warm").to_string_lossy()}),
        );
        let blend = dir.join("keyed_samples.blend");
        ok(
            "session.save",
            json!({"path": blend.to_string_lossy(), "copy": true}),
        );
        ok("session.open", json!({"path": blend.to_string_lossy()}));
        ok(
            "render.frame",
            json!({"frame": 1, "path": png("keyed_samples_cold").to_string_lossy()}),
        );
        let d = max_diff(
            &read_rgba(&png("keyed_samples_warm")),
            &read_rgba(&png("keyed_samples_cold")),
        );
        if d != 0 {
            failures.push(format!(
                "keyed_samples: warm differs from cold by up to {d}/255"
            ));
        }
    }
    let _ = std::fs::remove_dir_all(&dir);
    assert!(
        failures.is_empty(),
        "stale warm renders:\n{}",
        failures.join("\n")
    );
}

/// A JSON value as the JavaScript literal for it.
fn js_value(value: &Value) -> String {
    match value {
        Value::String(text) => format!("'{}'", text.replace('\'', "\\'")),
        other => other.to_string(),
    }
}
