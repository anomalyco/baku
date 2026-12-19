//! Production bake oracle via the real Cycles engine.
//!
//! Runs after `oracle.rs` has configured the cube fixture: mesh uploaded,
//! active UV layer `UVMap`, Principled BSDF material (0.8 grey), point light
//! at [4, 1, 6], 512x512, 4 samples, seed 0. Bakes COMBINED at margin 0 into a
//! float image and writes its linear RGBA float32 pixels as `oracle.exr`.

use super::*;
use blender_sys::BlenderEngine;
use serde_json::json;

const BAKE_SCRIPT: &str = r#"
const sc = C.scene;
const cage = D.objects.get('Cube');
if (!cage) throw new Error('bake oracle: Cube object is missing');
const me = cage.data;
const mat = cage.active_material || (me.materials.length ? me.materials[0] : null) || D.materials.get('Oracle');
if (!mat || !mat.node_tree) throw new Error('bake oracle: Cube material is missing');
const uv = me.uv_layers.get('UVMap');
if (!uv) throw new Error('bake oracle: Cube has no UVMap layer');
me.uv_layers.active = uv;

let img = D.images.get('BakeTarget');
if (!img) img = D.images.new('BakeTarget', 512, 512, {alpha: true, float_buffer: true});
const size = Array.from(img.size);
if (size[0] !== 512 || size[1] !== 512) throw new Error('bake oracle: target image is not 512x512');

const nt = mat.node_tree;
let tex = null;
for (const n of Array.from(nt.nodes)) {
  if (n.bl_idname === 'ShaderNodeTexImage' && n.image && n.image.name === img.name) {
    tex = n;
    break;
  }
}
if (!tex) {
  tex = nt.nodes.new('ShaderNodeTexImage');
  tex.image = img;
}
for (const n of Array.from(nt.nodes)) n.select = false;
tex.select = true;
nt.nodes.active = tex;

const bake = sc.render.bake;
bake.margin = 0;
bake.use_clear = true;
bake.target = 'IMAGE_TEXTURES';
bake.use_selected_to_active = false;

cage.select_set(true);
C.view_layer.objects.active = cage;

const status = await bpy.ops.object.bake({
  type: 'COMBINED',
  margin: 0,
  use_clear: true,
  uv_layer: 'UVMap',
}, {active_object: 'Cube', selected_objects: ['Cube']});
if (!String(status).includes('FINISHED')) {
  throw new Error('bake oracle: object.bake did not finish: ' + String(status));
}

const saved = await ba.image.save({
  image: img.name,
  path: __ORACLE_EXR__,
  raw: true,
  bit_depth: 32,
});
return {image: img.name, path: saved.path, bytes: saved.bytes};
"#;

pub fn render(eng: &BlenderEngine, dir: &Path, device: &str) {
    fs::create_dir_all(dir).expect("create bake oracle directory");
    let exr = dir.join("oracle.exr");
    if exr.exists() {
        fs::remove_file(&exr).unwrap();
    }
    let path_literal = serde_json::to_string(&exr.to_string_lossy()).unwrap();
    let script = BAKE_SCRIPT.replace("__ORACLE_EXR__", &path_literal);
    let handlers = ba_commands::HandlerRegistry::new();
    let specs = ba_spec::SpecRegistry::load_all();
    let mut state = ba_commands::SessionState::new("ba-cycles-bake-oracle");
    let mut config = ba_protocol::BaConfig {
        gpu: ba_protocol::GpuMode::Off,
        cycles_device: device.to_string(),
        ..Default::default()
    };
    handlers
        .dispatch(
            "script.run",
            &json!({"code": script, "atomic": false}),
            eng,
            &mut state,
            &mut config,
            &specs,
        )
        .unwrap_or_else(|e| panic!("oracle bake failed: {e:?}"));
    assert!(
        exr.is_file() && fs::metadata(&exr).unwrap().len() > 0,
        "oracle bake did not write {}",
        exr.display()
    );
}
