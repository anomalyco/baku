//! In a GPU process the session's Cycles compute device type is resolved up front (config
//! cycles_device, AUTO), so Blender's own `scene.cycles.device` decides where a Cycles render
//! runs: GPU uses that device, CPU uses the CPU. The type is a preference, not saved in the
//! .blend, so without it a file that opens on Cycles renders on the CPU. Also: the preview
//! modes still override the scene's Simplify per call (eevee_full turns it off).
//!
//! The add-on's device list (`preferences.addons["cycles"].preferences.devices`) is readable
//! from script.run but its members are read-only, as every preference is; the supported way to
//! leave the GPU out for one render is render.frame's `device` override (or the scene's own
//! `cycles.device`), which this test also covers.
//!
//! Run with the GPU free: cargo test -p ba-commands --test gpu_cycles_default_device -- --ignored

use ba_commands::{HandlerRegistry, SessionState};
use ba_protocol::BaConfig;
use ba_spec::SpecRegistry;
use crate::support::NativeEngine;
use serde_json::{Value, json};
use std::path::Path;

const SCENE: &str = r#"
const sc = C.scene;
for (const o of [...D.objects]) D.objects.remove(o);
await bpy.ops.mesh.primitive_cube_add({size: 2});
C.active_object.modifiers.new('S', 'SUBSURF').render_levels = 2;
const cam = D.objects.new('Cam', D.cameras.new('Cam'));
sc.collection.objects.link(cam);
cam.location = [4, -4, 3];
cam.rotation_euler = [1.1, 0, 0.785];
sc.camera = cam;
const light = D.lights.new('Key', 'SUN');
const lightObject = D.objects.new('Key', light);
sc.collection.objects.link(lightObject);
sc.render.engine = 'CYCLES';
sc.cycles.device = 'GPU';
sc.cycles.samples = 2;
sc.render.resolution_x = 64;
sc.render.resolution_y = 36;
sc.render.use_simplify = true;
sc.render.simplify_subdivision_render = 0;
return true;
"#;

fn device(ok: &mut dyn FnMut(&str, Value) -> Value) -> Value {
    let mut d = ba_commands::handlers::render::enabled_cycles_devices().unwrap();
    d["scene_device"] = ok("script.run", json!({"code": "return C.scene.cycles.device;"}))["result"].clone();
    d
}

fn rgb(path: &Path) -> Vec<u8> {
    image::open(path).expect("open render").to_rgb8().into_raw()
}

#[test]
#[ignore = "needs the GPU"]
fn cycles_renders_apply_the_default_device_and_previews_override_simplify() {
    if !crate::support::in_fresh_process() {
        return;
    }
    let mut eng = NativeEngine::init_default(true).expect("ba_init(gpu) failed");
    let handlers = HandlerRegistry::new();
    let specs = SpecRegistry::load_all();
    let mut state = SessionState::new("teartest-fix-cycles-default-device");
    let mut cfg = BaConfig {
        gpu: ba_protocol::GpuMode::On,
        cycles_device: "AUTO".into(),
        ..BaConfig::default()
    };
    // This process resolves the compute device type like a daemon at session start.
    ba_commands::handlers::render::init_cycles_device(&mut eng, &cfg);
    let mut ok = |cmd: &str, params: Value| -> Value {
        handlers
            .dispatch(cmd, &params, &mut eng, &mut state, &mut cfg, &specs)
            .unwrap_or_else(|e| panic!("{cmd} failed: {e:?}"))
    };
    let dir = std::env::temp_dir().join(format!("ba_cycles_default_device_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    let chosen = device(&mut ok)["compute_device_type"]
        .as_str()
        .unwrap_or_default()
        .to_string();
    assert!(
        !matches!(chosen.as_str(), "" | "NONE"),
        "AUTO should pick this machine's GPU backend: {:?}",
        device(&mut ok)
    );

    // bpy's own view tells the truth: the add-on's device list holds this machine's devices of
    // the chosen type, switched on, as it would after the add-on's UI filled it. An agent
    // reading preferences.addons["cycles"].preferences.devices sees the card, not [].
    let listed = ok(
        "script.run",
        json!({"code": "const ap = C.preferences.addons.get('cycles').preferences;\n\
            return ap.devices.map((d) => [d.name, d.type, d.use]);"}),
    );
    let rows = listed["result"].as_array().cloned().unwrap_or_default();
    assert!(
        rows.iter().any(|d| d[1] == chosen.as_str() && d[2] == true),
        "ap.devices must list an enabled {chosen} device: {listed}"
    );
    assert!(
        rows.iter().any(|d| d[1] == "CPU" && d[2] == false),
        "the CPU is listed and off, as the add-on lists it: {listed}"
    );

    // A .blend saved on Cycles with the scene asking for the GPU renders on that device.
    ok("session.reset", json!({}));
    ok("script.run", json!({"code": SCENE}));
    let blend = dir.join("cycles.blend");
    ok("session.save", json!({"path": blend}));
    ok("session.open", json!({"path": blend}));
    let opened = device(&mut ok);
    assert_eq!(opened["compute_device_type"], chosen.as_str(), "{opened}");
    assert_eq!(opened["scene_device"], "GPU", "{opened}");
    let on_gpu = ok("render.frame", json!({"path": dir.join("f1.png")}));
    assert_eq!(on_gpu["device"], chosen.as_str(), "{on_gpu}");

    // Blender's own property is the one spelling, and it is honoured: CPU renders on the CPU
    // and takes no GPU slot, without the compute device type changing.
    ok(
        "script.run",
        json!({"code": "C.scene.cycles.device = 'CPU'; return true;"}),
    );
    let on_cpu = ok("render.frame", json!({"path": dir.join("f2.png")}));
    assert_eq!(on_cpu["device"], "CPU", "{on_cpu}");
    assert!(on_cpu.get("gpu_slot").is_none(), "{on_cpu}");
    assert_eq!(device(&mut ok)["compute_device_type"], chosen.as_str());
    ok(
        "script.run",
        json!({"code": "C.scene.cycles.device = 'GPU'; return true;"}),
    );

    // The device list itself is Blender's, and a program reads it but cannot switch a card off:
    // preferences are read-only from script.run, by design. The public way to leave the GPU out
    // for one render is render.frame's device override, which takes no GPU slot either.
    let refused = ok(
        "script.run",
        json!({"code": "const ap = C.preferences.addons.get('cycles').preferences;\n\
            try { ap.devices.get(0).use = false; return 'wrote'; } catch (e) { return e.message; }"}),
    );
    let message = refused["result"].as_str().unwrap_or_default();
    assert!(
        message.contains("read-only"),
        "switching a device off in the preferences must be refused as read-only: {refused}"
    );
    let unchecked = ok(
        "render.frame",
        json!({"path": dir.join("f3.png"), "device": "CPU"}),
    );
    assert_eq!(
        unchecked["device"], "CPU",
        "with the device override on CPU, Cycles renders on the CPU: {unchecked}"
    );
    assert!(unchecked.get("gpu_slot").is_none(), "{unchecked}");
    let rechecked = ok(
        "render.frame",
        json!({"path": dir.join("f4.png"), "device": "GPU"}),
    );
    assert_eq!(rechecked["device"], chosen.as_str(), "{rechecked}");
    assert_eq!(device(&mut ok)["compute_device_type"], chosen.as_str());

    // Preview modes override the scene's Simplify (on, max subdivision 0) per call:
    // eevee_full renders as if Simplify were off, eevee_fast at subdivision 0.
    let preview = |ok: &mut dyn FnMut(&str, Value) -> Value, mode: &str, name: &str| {
        let out = dir.join(name);
        ok(
            "render.frame",
            json!({"preset": mode, "width": 64, "height": 36, "samples": 4, "path": out}),
        );
        rgb(&out)
    };
    let full_on = preview(&mut ok, "eevee_full", "full_on.png");
    let fast_on = preview(&mut ok, "eevee_fast", "fast_on.png");
    ok(
        "script.run",
        json!({"code": "C.scene.render.use_simplify = false; return true;"}),
    );
    let full_off = preview(&mut ok, "eevee_full", "full_off.png");
    assert!(full_on == full_off, "eevee_full did not turn Simplify off");
    assert!(
        full_on != fast_on,
        "eevee_fast did not simplify the subdivision"
    );
    let _ = std::fs::remove_dir_all(&dir);
}
