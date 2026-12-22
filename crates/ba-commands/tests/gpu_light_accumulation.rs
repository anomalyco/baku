//! GPU regression test: Light Accumulation materials are lit on every render.
//!
//! Seven spheres under one sun, each with its own Light Accumulation material
//! (Light Evaluation -> step -> Light Accumulation "Diffuse Light"), so the patch's parallel
//! shader-tree prep runs (>= 4 new materials). Building the GPU node graphs on worker threads
//! raced on G.main's node-tree update guard and left a random 2-5 of 7 materials with an empty
//! graph (unlit, a different subset on every render). Every render path must match the same
//! scene with one shared material (a single new material never takes the parallel path).
//!
//! Run with: `cargo test -p ba-commands --test gpu_light_accumulation -- --ignored`

use ba_commands::{HandlerRegistry, SessionState};
use ba_protocol::BaConfig;
use ba_spec::SpecRegistry;
use crate::support::NativeEngine;
use image::RgbImage;
use serde_json::{Value, json};
use std::path::{Path, PathBuf};

const BALLS: u32 = 7;
const W: u32 = 560;
const H: u32 = 96;

/// Fresh scene; `distinct` gives every sphere its own (identical) material.
fn scene(distinct: bool) -> String {
    let template = r#"
const sc = C.scene;
for (const o of [...D.objects]) D.objects.remove(o);
for (const m of [...D.materials]) D.materials.remove(m);
const lightMat = (name) => {
  const m = D.materials.new(name);
  m.use_nodes = true;
  const nt = m.node_tree;
  nt.nodes.clear();
  const evaluation = nt.nodes.new('ShaderNodeLightEvaluation');
  evaluation.mode = 'DIFFUSE';
  const multiply = nt.nodes.new('ShaderNodeMath');
  multiply.operation = 'MULTIPLY';
  multiply.inputs.get(1).default_value = Math.PI;
  const greater = nt.nodes.new('ShaderNodeMath');
  greater.operation = 'GREATER_THAN';
  greater.inputs.get(1).default_value = 0.25;
  const combine = nt.nodes.new('ShaderNodeCombineColor');
  const accumulation = nt.nodes.new('ShaderNodeLightAccumulation');
  accumulation.inputs.get('Diffuse Color').default_value = [0.8, 0.2, 0.05, 1];
  const out = nt.nodes.new('ShaderNodeOutputMaterial');
  nt.links.new(evaluation.outputs.get('Factor'), multiply.inputs.get(0));
  nt.links.new(multiply.outputs.get(0), greater.inputs.get(0));
  for (let i = 0; i < 3; i++) nt.links.new(greater.outputs.get(0), combine.inputs.get(i));
  nt.links.new(combine.outputs.get(0), accumulation.inputs.get('Diffuse Light'));
  nt.links.new(accumulation.outputs.get(0), out.inputs.get(0));
  return m;
};
const shared = lightMat('la_shared');
for (let i = 0; i < %BALLS%; i++) {
  await bpy.ops.mesh.primitive_uv_sphere_add({radius: 0.5, location: [(i - 3) * 1.2, 0, 0]});
  const ob = C.active_object;
  ob.name = 'B' + i;
  ob.data.materials.append(%DISTINCT% ? lightMat('la' + i) : shared);
}
await bpy.ops.object.light_add({type: 'SUN', rotation: [0.9, 0.0, 0.7]});
const sun = C.active_object;
sun.data.energy = Math.PI;
sun.data.angle = 0.01;
await bpy.ops.object.camera_add({location: [0, -12, 0], rotation: [Math.PI / 2, 0, 0]});
sc.camera = C.active_object;
sc.camera.data.type = 'ORTHO';
sc.camera.data.ortho_scale = 8.6;
if (!sc.world) sc.world = D.worlds.new('W');
sc.world.use_nodes = true;
sc.world.node_tree.nodes.get('Background').inputs.get(1).default_value = 0.3;
sc.view_settings.view_transform = 'Standard';
sc.eevee.light_threshold = 0.0;
sc.render.engine = 'BLENDER_EEVEE';
sc.render.resolution_x = %WIDTH%;
sc.render.resolution_y = %HEIGHT%;
sc.render.resolution_percentage = 100;
sc.eevee.taa_render_samples = 4;
return true;
"#;
    template
        .replace("%BALLS%", &BALLS.to_string())
        .replace("%DISTINCT%", if distinct { "true" } else { "false" })
        .replace("%WIDTH%", &W.to_string())
        .replace("%HEIGHT%", &H.to_string())
}

fn rgb(path: &Path) -> RgbImage {
    image::open(path)
        .unwrap_or_else(|e| panic!("open {}: {e}", path.display()))
        .to_rgb8()
}

/// Largest per-channel difference inside each of the seven ball columns.
fn ball_diffs(a: &RgbImage, b: &RgbImage) -> Vec<u8> {
    assert_eq!(a.dimensions(), b.dimensions());
    let (w, h) = a.dimensions();
    (0..BALLS)
        .map(|i| {
            let (x0, x1) = (w * i / BALLS, w * (i + 1) / BALLS);
            let mut d = 0u8;
            for y in 0..h {
                for x in x0..x1 {
                    let (p, q) = (a.get_pixel(x, y), b.get_pixel(x, y));
                    for c in 0..3 {
                        d = d.max(p.0[c].abs_diff(q.0[c]));
                    }
                }
            }
            d
        })
        .collect()
}

#[test]
#[ignore = "needs GPU"]
fn light_accumulation_materials_lit_on_every_render() {
    if !crate::support::in_fresh_process() {
        return;
    }
    let root = std::env::temp_dir().join(format!("ba_gpu_light_acc_{}", std::process::id()));
    std::fs::create_dir_all(&root).unwrap();
    let mut eng = NativeEngine::init_default(true).expect("ba_init(gpu=true)");
    eng.file_reset(320, 180, 1, 24).expect("file_reset");
    let handlers = HandlerRegistry::new();
    let specs = SpecRegistry::load_all();
    let mut state = SessionState::new("gpu-light-accumulation");
    let mut cfg = BaConfig {
        gpu: ba_protocol::GpuMode::On,
        ..BaConfig::default()
    };
    let mut run = |cmd: &str, params: Value| -> Value {
        handlers
            .dispatch(cmd, &params, &mut eng, &mut state, &mut cfg, &specs)
            .unwrap_or_else(|e| panic!("{cmd} failed: {e:?}"))
    };
    let out = |name: &str| -> PathBuf { root.join(name) };
    let frame = |path: &Path| json!({"path": path.to_string_lossy()});

    // Reference: one shared material, so no parallel prep.
    run("script.run", json!({"code": scene(false)}));
    run("render.frame", frame(&out("ref.png")));
    let reference = rgb(&out("ref.png"));
    // The sun lights the balls: the lit band is brighter than the unlit base.
    let lit = reference
        .pixels()
        .filter(|p| p.0[0] > 150 && p.0[1] > 30)
        .count();
    assert!(lit > 500, "reference has only {lit} lit pixels");

    // Rebuild with seven new materials each round (fresh parallel prep), every render path.
    for round in 0..3 {
        run("script.run", json!({"code": scene(true)}));
        let ops = out(&format!("ops{round}.png"));
        run(
            "script.run",
            json!({"code": format!(
                "C.scene.render.filepath = {:?};\nawait bpy.ops.render.render({{write_still: true}});\nreturn true;",
                ops.to_string_lossy()
            )}),
        );
        let fr = out(&format!("frame{round}.png"));
        run("render.frame", frame(&fr));
        let pv = out(&format!("preview{round}.png"));
        run(
            "render.frame",
            json!({"preset": "eevee_full", "width": W, "height": H, "samples": 4,
                   "path": pv.to_string_lossy()}),
        );
        for (what, path) in [
            ("bpy.ops.render.render", &ops),
            ("render.frame", &fr),
            ("render.frame", &pv),
        ] {
            let d = ball_diffs(&rgb(path), &reference);
            assert!(
                d.iter().all(|&x| x <= 2),
                "round {round} {what}: per-ball max diff vs shared material {d:?} \
                 (unlit Light Accumulation materials)"
            );
        }
    }
    if std::env::var_os("BA_KEEP_TEST_OUTPUT").is_none() {
        let _ = std::fs::remove_dir_all(&root);
    }
}
