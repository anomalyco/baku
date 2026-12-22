//! GPU regression test: EEVEE must honour Material.use_backface_culling.
//!
//! Inverted-hull outlines (SOLIDIFY with flipped normals and a backface-culled ink material)
//! used to render as solid black silhouettes because the shim's EEVEE prepass shortcut swapped
//! in the double-sided default surface, dropping the material's culling flag.
//!
//! Run with: `cargo test -p ba-commands --test gpu_backface_culling -- --ignored`

use ba_commands::{HandlerRegistry, SessionState};
use ba_protocol::BaConfig;
use ba_spec::SpecRegistry;
use crate::support::NativeEngine;
use serde_json::json;

const SCENE: &str = r#"
for (const o of [...D.objects]) D.objects.remove(o);
await bpy.ops.mesh.primitive_uv_sphere_add({radius: 1, segments: 48, ring_count: 24});
const s = C.active_object;
const emission = (name, color) => {
  const m = D.materials.new(name);
  m.use_nodes = true;
  const nt = m.node_tree;
  nt.nodes.clear();
  const e = nt.nodes.new('ShaderNodeEmission');
  e.inputs.get('Color').default_value = color;
  const out = nt.nodes.new('ShaderNodeOutputMaterial');
  nt.links.new(e.outputs.get(0), out.inputs.get(0));
  return m;
};
s.data.materials.append(emission('body', [0.9, 0.2, 0.1, 1]));
const ink = emission('ink', [0, 0, 0, 1]);
ink.use_backface_culling = true;
s.data.materials.append(ink);
const mod = s.modifiers.new('ink', 'SOLIDIFY');
mod.thickness = 0.06;
mod.offset = 1.0;
mod.use_flip_normals = true;
mod.use_rim = false;
mod.material_offset = 1;
await bpy.ops.object.camera_add({location: [0, -6, 0], rotation: [1.5708, 0, 0]});
const sc = C.scene;
sc.camera = C.active_object;
if (!sc.world) sc.world = D.worlds.new('W');
sc.world.use_nodes = true;
sc.world.node_tree.nodes.get('Background').inputs.get(1).default_value = 0.3;
sc.render.engine = 'BLENDER_EEVEE';
return true;
"#;

/// (center RGB, darkest luma on the center row) of a rendered PNG.
fn probe(path: &str) -> ([u8; 3], u8) {
    let img = image::open(path).expect("open render").to_rgb8();
    let (w, h) = img.dimensions();
    let c = img.get_pixel(w / 2, h / 2).0;
    let row_min = (0..w)
        .map(|x| {
            let p = img.get_pixel(x, h / 2).0;
            p[0].max(p[1]).max(p[2])
        })
        .min()
        .unwrap();
    (c, row_min)
}

#[test]
#[ignore = "needs GPU; run after training"]
fn eevee_honours_backface_culling_on_inverted_hull() {
    if !crate::support::in_fresh_process() {
        return;
    }
    let mut eng = NativeEngine::init_default(true).expect("ba_init(gpu=true)");
    let handlers = HandlerRegistry::new();
    let specs = SpecRegistry::load_all();
    let mut state = SessionState::new("gpu-backface-culling");
    let mut cfg = BaConfig {
        gpu: ba_protocol::GpuMode::On,
        ..BaConfig::default()
    };
    handlers
        .dispatch(
            "script.run",
            &json!({"code": SCENE}),
            &mut eng,
            &mut state,
            &mut cfg,
            &specs,
        )
        .unwrap_or_else(|e| panic!("build scene failed: {e:?}"));
    let dir = std::env::temp_dir().join(format!("ba_gpu_bfc_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();

    let cases = [
        (
            "render.frame",
            json!({"preset": "eevee_full", "width": 160, "height": 90, "samples": 1}),
            "full",
        ),
        (
            "render.frame",
            json!({"preset": "eevee_fast", "width": 160, "height": 90, "samples": 1}),
            "fast",
        ),
        (
            "render.frame",
            json!({"width": 160, "height": 90, "samples": 1}),
            "frame",
        ),
    ];
    for (cmd, mut params, tag) in cases {
        let out = dir
            .join(format!("{tag}.png"))
            .to_string_lossy()
            .into_owned();
        params["path"] = json!(out);
        handlers
            .dispatch(cmd, &params, &mut eng, &mut state, &mut cfg, &specs)
            .unwrap_or_else(|e| panic!("{cmd} ({tag}) failed: {e:?}"));
        let (center, row_min) = probe(&out);
        assert!(
            center[0] > 100 && center[0] > center[2] + 50,
            "[{tag}] body hidden behind culled hull faces (center pixel {center:?})"
        );
        assert!(
            row_min < 20,
            "[{tag}] ink outline missing (darkest {row_min})"
        );
    }
    let _ = std::fs::remove_dir_all(&dir);
}
