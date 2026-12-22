//! GPU: a warm EEVEE/Workbench render after a sample-count change (the scene's samples, the
//! render.frame samples override and the restore after it) equals a cold render of the same saved
//! state, and a Cycles render after an EEVEE detour with changed samples is not stale either.
//!
//! Run with the GPU free: cargo test -p ba-commands --test gpu_persistent_samples -- --ignored

use ba_commands::{HandlerRegistry, SessionState};
use ba_protocol::BaConfig;
use ba_spec::SpecRegistry;
use crate::support::NativeEngine;
use serde_json::{Value, json};
use std::path::Path;

/// The command runner the helpers take.
type OkFn<'a> = dyn FnMut(&str, Value) -> Value + 'a;

/// The scene every comparison starts from: EEVEE at 8 samples with the Cycles fallback settings,
/// a camera looking at the origin, a monkey and a point light.
const SCENE: &str = r#"
const sc = C.scene;
sc.render.engine = 'BLENDER_EEVEE';
sc.eevee.taa_render_samples = 8;
sc.cycles.device = 'GPU';
sc.cycles.samples = 8;
sc.cycles.use_denoising = false;
sc.cycles.seed = 0;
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

#[test]
#[ignore = "needs GPU"]
fn gpu_warm_render_after_samples_change_equals_cold() {
    if !crate::support::in_fresh_process() {
        return;
    }
    let mut eng = NativeEngine::init_default(true).expect("ba_init(gpu) failed");
    let handlers = HandlerRegistry::new();
    let specs = SpecRegistry::load_all();
    let mut state = SessionState::new("teartest-fix-cycles-persistent-samples-gpu");
    let mut cfg = BaConfig {
        gpu: ba_protocol::GpuMode::On,
        cycles_device: "CPU".into(),
        ..BaConfig::default()
    };
    let mut ok = |cmd: &str, params: Value| -> Value {
        handlers
            .dispatch(cmd, &params, &mut eng, &mut state, &mut cfg, &specs)
            .unwrap_or_else(|e| panic!("{cmd} {params} failed: {e:?}"))
    };
    let dir = std::env::temp_dir().join(format!("ba_gpu_persist_samples_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("mkdir");
    let png = |name: &str| {
        dir.join(format!("{name}.png"))
            .to_string_lossy()
            .into_owned()
    };
    let script =
        |ok: &mut OkFn<'_>, code: &str| -> Value { ok("script.run", json!({"code": code})) };

    ok("session.reset", json!({"width": 48, "height": 27}));
    script(&mut ok, SCENE);

    let mut failures = Vec::new();
    let mut compare_cold = |ok: &mut OkFn<'_>, label: &str, engine: &str, frame_params: Value| {
        let blend = dir.join(format!("{label}.blend"));
        ok(
            "session.save",
            json!({"path": blend.to_string_lossy(), "copy": true}),
        );
        ok("session.open", json!({"path": blend.to_string_lossy()}));
        let mut p = frame_params;
        p["engine"] = json!(engine);
        p["frame"] = json!(1);
        p["path"] = json!(png(&format!("{label}_cold")));
        ok("render.frame", p);
        let a = read_rgba(Path::new(&png(&format!("{label}_warm"))));
        let b = read_rgba(Path::new(&png(&format!("{label}_cold"))));
        let d = a
            .iter()
            .zip(&b)
            .map(|(x, y)| x.abs_diff(*y))
            .max()
            .unwrap_or(0);
        if d != 0 {
            failures.push(format!("{label}: warm differs from cold by up to {d}/255"));
        }
    };

    for engine in ["BLENDER_EEVEE", "BLENDER_WORKBENCH"] {
        let frame = |ok: &mut OkFn<'_>, extra: Value, out: String| {
            let mut p = extra;
            p["engine"] = json!(engine);
            p["frame"] = json!(1);
            p["path"] = json!(out);
            ok("render.frame", p);
        };
        // samples change.
        frame(&mut ok, json!({}), png(&format!("{engine}_cfg_before")));
        script(&mut ok, &samples(1));
        frame(&mut ok, json!({}), png(&format!("{engine}_cfg_warm")));
        compare_cold(&mut ok, &format!("{engine}_cfg"), engine, json!({}));
        script(&mut ok, &samples(8));
        // Override, then the restore.
        frame(&mut ok, json!({}), png(&format!("{engine}_ovr_before")));
        frame(
            &mut ok,
            json!({"samples": 2}),
            png(&format!("{engine}_ovr_warm")),
        );
        frame(&mut ok, json!({}), png(&format!("{engine}_rst_warm")));
        compare_cold(&mut ok, &format!("{engine}_rst"), engine, json!({}));
        compare_cold(
            &mut ok,
            &format!("{engine}_ovr"),
            engine,
            json!({"samples": 2}),
        );
    }
    // Workbench anti-aliasing samples.
    ok(
        "render.frame",
        json!({"engine": "BLENDER_WORKBENCH", "frame": 1, "path": png("wb_aa_before")}),
    );
    script(&mut ok, "C.scene.display.render_aa = 'OFF'; return true;");
    ok(
        "render.frame",
        json!({"engine": "BLENDER_WORKBENCH", "frame": 1, "path": png("wb_aa_warm")}),
    );
    compare_cold(&mut ok, "wb_aa", "BLENDER_WORKBENCH", json!({}));

    // Cycles at 4 spp, an EEVEE detour while samples drop to 1, Cycles again.
    script(&mut ok, &samples(4));
    ok(
        "render.frame",
        json!({"engine": "CYCLES", "frame": 1, "path": png("mix_before")}),
    );
    ok(
        "render.frame",
        json!({"engine": "BLENDER_EEVEE", "frame": 1, "path": png("mix_eevee")}),
    );
    script(&mut ok, &samples(1));
    ok(
        "render.frame",
        json!({"engine": "BLENDER_EEVEE", "frame": 1, "path": png("mix_eevee2")}),
    );
    ok(
        "render.frame",
        json!({"engine": "CYCLES", "frame": 1, "path": png("mix_warm")}),
    );
    compare_cold(&mut ok, "mix", "CYCLES", json!({}));

    let _ = std::fs::remove_dir_all(&dir);
    assert!(
        failures.is_empty(),
        "stale warm renders:\n{}",
        failures.join("\n")
    );
}
