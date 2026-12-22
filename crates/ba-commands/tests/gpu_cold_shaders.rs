//! GPU regression test: final renders never use incomplete EEVEE shaders.
//!
//! Cold daemon (fresh shader disk cache), cel-shaded materials (Diffuse -> Shader to RGB ->
//! constant ramp -> Emission, one per object so the patch's parallel shader-tree prep runs).
//! The first render.contact_sheet (warmup off) must match the same frames rendered one by one
//! once everything is compiled, and render.frame (scene and preview presets) / render.sequence right after
//! a material change (new shader code to compile) must match a second, warm render.
//!
//! Run with: `cargo test -p ba-commands --test gpu_cold_shaders -- --ignored`

use ba_commands::{HandlerRegistry, SessionState};
use ba_protocol::BaConfig;
use ba_spec::SpecRegistry;
use crate::support::NativeEngine;
use image::RgbImage;
use serde_json::{Value, json};
use std::path::{Path, PathBuf};

const SCENE: &str = r#"
const sc = C.scene;
for (const o of [...D.objects]) D.objects.remove(o);
const rampMaterial = (name, base, shadow) => {
  const m = D.materials.new(name);
  m.use_nodes = true;
  const nt = m.node_tree;
  nt.nodes.clear();
  const diffuse = nt.nodes.new('ShaderNodeBsdfDiffuse');
  const toRgb = nt.nodes.new('ShaderNodeShaderToRGB');
  const ramp = nt.nodes.new('ShaderNodeValToRGB');
  ramp.color_ramp.interpolation = 'CONSTANT';
  ramp.color_ramp.elements.get(0).color = shadow;
  ramp.color_ramp.elements.get(1).position = 0.35;
  ramp.color_ramp.elements.get(1).color = base;
  const emission = nt.nodes.new('ShaderNodeEmission');
  const out = nt.nodes.new('ShaderNodeOutputMaterial');
  nt.links.new(diffuse.outputs.get(0), toRgb.inputs.get(0));
  nt.links.new(toRgb.outputs.get(0), ramp.inputs.get(0));
  nt.links.new(ramp.outputs.get(0), emission.inputs.get(0));
  nt.links.new(emission.outputs.get(0), out.inputs.get(0));
  return m;
};
const cols = [[0.9, 0.2, 0.1, 1], [0.1, 0.7, 0.2, 1], [0.2, 0.3, 0.9, 1],
              [0.9, 0.8, 0.1, 1], [0.8, 0.2, 0.8, 1], [0.1, 0.8, 0.8, 1]];
for (let i = 0; i < cols.length; i++) {
  const c = cols[i];
  await bpy.ops.mesh.primitive_uv_sphere_add({radius: 0.8,
    location: [(i % 3) * 2 - 2, 0, Math.floor(i / 3) * 2 - 1]});
  const ob = C.active_object;
  ob.name = 'S' + i;
  ob.data.materials.append(rampMaterial('ramp' + i, c, [c[0] * 0.2, c[1] * 0.2, c[2] * 0.2, 1]));
}
await bpy.ops.object.light_add({type: 'SUN'});
const sun = C.active_object;
sun.data.energy = 6.0;
for (const [frame, z] of [[1, 0.0], [2, 1.2], [3, 2.4], [4, 3.6]]) {
  sun.rotation_euler = [0.9, 0.0, z];
  sun.keyframe_insert('rotation_euler', -1, frame);
}
const fcurves = sun.animation_data.action.layers.get(0).strips.get(0).channelbags.get(0).fcurves;
for (const fc of fcurves) for (const key of fc.keyframe_points) key.interpolation = 'CONSTANT';
await bpy.ops.object.camera_add({location: [0, -9, 0], rotation: [Math.PI / 2, 0, 0]});
sc.camera = C.active_object;
if (!sc.world) sc.world = D.worlds.new('W');
sc.world.use_nodes = true;
sc.world.node_tree.nodes.get('Background').inputs.get(1).default_value = 0.2;
sc.view_settings.view_transform = 'Standard';
sc.render.engine = 'BLENDER_EEVEE';
sc.frame_start = 1;
sc.frame_end = 4;
return true;
"#;

/// New shader code for every object (a noise-tinted band), so the next render compiles again.
fn restyle(step: u32) -> String {
    let template = r#"
for (const ob of [...D.objects].filter((o) => o.type === 'MESH' && o.name.startsWith('S'))) {
  const m = ob.data.materials.get(0);
  const nt = m.node_tree;
  const tex = nt.nodes.new('ShaderNodeTexNoise');
  tex.inputs.get('Scale').default_value = %SCALE%;
  const mix = nt.nodes.new('ShaderNodeMix');
  mix.data_type = 'RGBA';
  mix.inputs.get('Factor').default_value = 0.5;
  const ramp = nt.nodes.find((n) => n.type === 'VALTORGB');
  const emission = nt.nodes.find((n) => n.type === 'EMISSION');
  nt.links.new(ramp.outputs.get(0), mix.inputs.get('A'));
  nt.links.new(tex.outputs.get('Color'), mix.inputs.get('B'));
  nt.links.new(mix.outputs.get('Result'), emission.inputs.get(0));
  for (let i = 0; i < %ITERS%; i++) {
    const gamma = nt.nodes.new('ShaderNodeGamma');
    nt.links.new(emission.inputs.get(0).links[0].from_socket, gamma.inputs.get(0));
    nt.links.new(gamma.outputs.get(0), emission.inputs.get(0));
  }
}
return true;
"#;
    template
        .replace("%SCALE%", &(3 + step).to_string())
        .replace("%ITERS%", &step.to_string())
}

fn rgb(path: &Path) -> RgbImage {
    image::open(path)
        .unwrap_or_else(|e| panic!("open {}: {e}", path.display()))
        .to_rgb8()
}

/// Largest per-channel difference between two equally sized images.
fn max_diff(a: &RgbImage, b: &RgbImage) -> u8 {
    assert_eq!(a.dimensions(), b.dimensions());
    a.pixels()
        .zip(b.pixels())
        .flat_map(|(p, q)| (0..3).map(move |c| p.0[c].abs_diff(q.0[c])))
        .max()
        .unwrap_or(0)
}

#[test]
#[ignore = "needs GPU"]
fn cold_renders_wait_for_eevee_shaders() {
    if !crate::support::in_fresh_process() {
        return;
    }
    let root = std::env::temp_dir().join(format!("ba_gpu_cold_{}", std::process::id()));
    let cache = root.join("cache");
    std::fs::create_dir_all(cache.join("nv")).unwrap();
    // A private, empty shader disk cache: every EEVEE shader compiles in this process.
    // SAFETY: single-threaded test setup before the engine (and any other thread) starts.
    unsafe {
        std::env::set_var("XDG_CACHE_HOME", &cache);
        std::env::set_var("__GL_SHADER_DISK_CACHE_PATH", cache.join("nv"));
    }
    let mut eng = NativeEngine::init_default(true).expect("ba_init(gpu=true)");
    eng.file_reset(320, 180, 1, 24).expect("file_reset");
    let handlers = HandlerRegistry::new();
    let specs = SpecRegistry::load_all();
    let mut state = SessionState::new("gpu-cold-shaders");
    let mut cfg = BaConfig {
        gpu: ba_protocol::GpuMode::On,
        ..BaConfig::default()
    };
    let (w, h, b) = (160u32, 90u32, 2u32);
    let mut run = |cmd: &str, params: Value| -> Value {
        handlers
            .dispatch(cmd, &params, &mut eng, &mut state, &mut cfg, &specs)
            .unwrap_or_else(|e| panic!("{cmd} failed: {e:?}"))
    };
    let script = |run: &mut dyn FnMut(&str, Value) -> Value, code: String| {
        run("script.run", json!({"code": code}));
    };
    script(&mut run, SCENE.to_string());
    let out = |name: &str| -> PathBuf { root.join(name) };
    let preview = |frame: i32, path: &Path| {
        json!({"frame": frame, "preset": "eevee_full", "width": w, "height": h,
               "samples": 4, "path": path.to_string_lossy()})
    };

    // 1. First render of the daemon: a contact sheet, warmup off.
    let sheet = run(
        "render.contact_sheet",
        // detail: first_render_in_session belongs to the full report, not the compact one.
        json!({"frames": [1, 2, 3, 4], "cols": 4, "tile_width": w, "tile_height": h,
               "gutter": b, "samples": 4, "preset": "eevee_full", "warmup": false, "detail": true,
               "label_position": "none", "path": out("sheet.png").to_string_lossy()}),
    );
    assert_eq!(sheet["first_render_in_session"], true);
    let sheet_img = rgb(&out("sheet.png"));
    let tile = |i: u32| image::imageops::crop_imm(&sheet_img, b + i * (w + b), b, w, h).to_image();
    // Not a trivially uniform sheet: the keyed sun moves the ramp band between tiles.
    assert!(
        max_diff(&tile(0), &tile(2)) > 40,
        "tiles 1 and 3 look identical"
    );
    for (i, frame) in (1..=4).enumerate() {
        let p = out(&format!("p{frame}.png"));
        run("render.frame", preview(frame, &p));
        let d = max_diff(&tile(i as u32), &rgb(&p));
        assert!(
            d <= 2,
            "cold contact-sheet tile {frame} differs from a warm render by {d}/255"
        );
    }

    // 2. render.frame right after a material change (new shader code), then warm again.
    script(&mut run, restyle(1));
    let frame_params = |frame: i32, path: &Path| {
        json!({"frame": frame, "width": w, "height": h, "percentage": 100, "samples": 4,
               "path": path.to_string_lossy()})
    };
    run("render.frame", frame_params(2, &out("f_cold.png")));
    run("render.frame", frame_params(2, &out("f_warm.png")));
    let d = max_diff(&rgb(&out("f_cold.png")), &rgb(&out("f_warm.png")));
    assert!(
        d <= 2,
        "render.frame after a material change differs from the warm frame by {d}/255"
    );

    // 3. a preview preset right after another change.
    script(&mut run, restyle(2));
    run("render.frame", preview(3, &out("pv_cold.png")));
    run("render.frame", preview(3, &out("pv_warm.png")));
    let d = max_diff(&rgb(&out("pv_cold.png")), &rgb(&out("pv_warm.png")));
    assert!(
        d <= 2,
        "preview preset after a material change differs by {d}/255"
    );

    // 4. render.sequence right after another change, against warm previews.
    script(&mut run, restyle(3));
    let seq_dir = out("seq");
    run(
        "render.sequence",
        json!({"out_dir": seq_dir.to_string_lossy(), "frame_start": 1, "frame_end": 2,
               "width": w, "height": h, "percentage": 100, "samples": 4}),
    );
    let mut seq_files: Vec<PathBuf> = std::fs::read_dir(&seq_dir)
        .unwrap()
        .map(|e| e.unwrap().path())
        .filter(|p| p.extension().is_some_and(|e| e == "png"))
        .collect();
    seq_files.sort();
    assert_eq!(seq_files.len(), 2, "sequence frames: {seq_files:?}");
    for (frame, file) in (1..=2).zip(&seq_files) {
        let p = out(&format!("seq_p{frame}.png"));
        run("render.frame", frame_params(frame, &p));
        let d = max_diff(&rgb(file), &rgb(&p));
        assert!(
            d <= 2,
            "render.sequence frame {frame} after a material change differs by {d}/255"
        );
    }
    if std::env::var_os("BA_KEEP_TEST_OUTPUT").is_none() {
        let _ = std::fs::remove_dir_all(&root);
    }
}
