//! render.frame's camera param with a preview preset renders through that camera for one call and restores
//! scene.camera; the CPU-only cases (render.frame, markers) live in render_overrides.rs.
//!
//! GPU-backed, so #[ignore]d like the RS-11 suite. Run with:
//!
//! cargo test -p ba-commands --test render_overrides_gpu -- --ignored --test-threads=1

use ba_commands::{HandlerRegistry, SessionState};
use ba_protocol::BaConfig;
use ba_spec::SpecRegistry;
use crate::support::NativeEngine;
use serde_json::json;

/// Three emissive planes far apart (red, green, blue), a camera above each, black world.
const SCENE: &str = r#"
const sc = C.scene;
for (const o of [...D.objects]) D.objects.remove(o, {do_unlink: true});
sc.world = sc.world || D.worlds.new("World");
sc.world.use_nodes = true;
sc.world.node_tree.nodes["Background"].inputs["Strength"].default_value = 0;
for (const [name, x, color] of [["R", 0, [1, 0, 0, 1]], ["G", 100, [0, 1, 0, 1]], ["B", 200, [0, 0, 1, 1]]]) {
  const me = D.meshes.new(name);
  me.from_pydata([[-6, -6, 0], [6, -6, 0], [6, 6, 0], [-6, 6, 0]], [], [[0, 1, 2, 3]]);
  const ob = D.objects.new(name, me);
  sc.collection.objects.link(ob);
  ob.location.x = x;
  const mat = D.materials.new(name);
  const nt = mat.node_tree;
  nt.nodes.clear();
  const em = nt.nodes.new("ShaderNodeEmission");
  em.inputs["Color"].default_value = color;
  const out = nt.nodes.new("ShaderNodeOutputMaterial");
  nt.links.new(em.outputs[0], out.inputs[0]);
  me.materials.append(mat);
  const cam = D.objects.new("Cam" + name, D.cameras.new("Cam" + name));
  sc.collection.objects.link(cam);
  cam.location = [x, 0, 10];
}
sc.camera = D.objects.get("CamR");
"#;

/// Dominant channel (0 = red, 1 = green, 2 = blue) at the image centre.
fn centre_colour(path: &str) -> usize {
    let img = image::open(path)
        .unwrap_or_else(|e| panic!("open {path}: {e}"))
        .to_rgb8();
    let px = img.get_pixel(img.width() / 2, img.height() / 2).0;
    (0..3).max_by_key(|c| px[*c]).unwrap()
}

#[test]
#[ignore = "needs GPU"]
fn preview_camera_override_is_per_call() {
    if !crate::support::in_fresh_process() {
        return;
    }
    let mut eng = NativeEngine::init_default(true).expect("ba_init failed");
    let handlers = HandlerRegistry::new();
    let specs = SpecRegistry::load_all();
    let mut state = SessionState::new("teartest-r2-preview-camera");
    let mut cfg = BaConfig {
        gpu: ba_protocol::GpuMode::On,
        ..BaConfig::default()
    };
    let out = std::env::temp_dir()
        .join(format!("ba_r2_preview_camera_{}.png", std::process::id()))
        .to_string_lossy()
        .into_owned();
    let mut ok = |cmd: &str, params: serde_json::Value| {
        let res = handlers
            .dispatch(cmd, &params, &mut eng, &mut state, &mut cfg, &specs)
            .unwrap_or_else(|e| panic!("{cmd} failed: {e:?}"));
        let errors = ba_spec::validate_params(&res, &specs.get(cmd).unwrap().result_schema);
        assert!(
            errors.is_empty(),
            "{cmd} result vs schema: {errors:?}\n{res}"
        );
        res
    };

    ok("session.reset", json!({}));
    ok("script.run", json!({"code": SCENE}));
    let preview = ok(
        "render.frame",
        json!({"preset": "eevee_fast", "path": out, "camera": "CamB", "width": 32, "height": 18}),
    );
    assert_eq!(
        (&preview["camera"], &preview["camera_source"]),
        (&json!("CamB"), &json!("override"))
    );
    assert_eq!(centre_colour(&out), 2, "rendered through CamB");
    assert_eq!(
        ok(
            "script.run",
            json!({"code": "return C.scene.camera ? C.scene.camera.name : null"})
        )["result"],
        "CamR"
    );
    let preview = ok(
        "render.frame",
        json!({"preset": "eevee_fast", "path": out, "width": 32, "height": 18}),
    );
    assert_eq!(
        (&preview["camera"], &preview["camera_source"]),
        (&json!("CamR"), &json!("scene"))
    );
    assert_eq!(centre_colour(&out), 0, "back to the scene camera");
    let _ = std::fs::remove_file(&out);
}
