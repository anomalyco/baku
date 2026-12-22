//! The shot tile cache tells a linked datablock from its library override of the same name.
//! Cycles on the CPU (preset scene), so it runs without a GPU.

use ba_commands::{HandlerRegistry, SessionState};
use ba_protocol::{BaConfig, CommandError};
use ba_spec::SpecRegistry;
use crate::support::NativeEngine;
use serde_json::{Value, json};
use std::path::Path;

/// The library: an emissive white card in collection "Rig".
const LIBRARY: &str = r#"
const sc = C.scene;
for (const o of [...D.objects]) D.objects.remove(o, {do_unlink: true});
const rig = D.collections.new("Rig");
sc.collection.children.link(rig);
const me = D.meshes.new("Card");
me.from_pydata([[-6, -6, 0], [6, -6, 0], [6, 6, 0], [-6, 6, 0]], [], [[0, 1, 2, 3]]);
const card = D.objects.new("Card", me);
rig.objects.link(card);
const mat = D.materials.new("Card");
const nt = mat.node_tree;
nt.nodes.clear();
const em = nt.nodes.new("ShaderNodeEmission");
em.inputs["Color"].default_value = [1, 1, 1, 1];
const out = nt.nodes.new("ShaderNodeOutputMaterial");
nt.links.new(em.outputs[0], out.inputs[0]);
me.materials.append(mat);
"#;

/// Black world, one camera-bound marker, the overridden Rig with its card keyed hidden, and the
/// linked original Rig parked in a collection that does not render.
const SCENE: &str = r#"
const sc = C.scene;
for (const o of [...D.objects]) D.objects.remove(o, {do_unlink: true});
sc.world = sc.world || D.worlds.new("World");
sc.world.use_nodes = true;
sc.world.node_tree.nodes["Background"].inputs["Strength"].default_value = 0;
const cam = D.objects.new("Cam", D.cameras.new("Cam"));
sc.collection.objects.link(cam);
cam.location = [0, 0, 10];
sc.camera = cam;
sc.frame_start = 1;
sc.frame_end = 10;
sc.timeline_markers.new("s1", {frame: 1}).camera = cam;
sc.render.engine = "CYCLES";
sc.cycles.samples = 1;
sc.view_settings.view_transform = "Standard";
D.libraries.load(LIB, {collections: ["Rig"], link: true, override: true});
const linked = [...D.collections].find(c => c.name === "Rig" && c.library);
const spare = D.collections.new("Spare");
sc.collection.children.link(spare);
spare.hide_render = true;
spare.children.link(linked);
const card = [...D.objects].find(o => o.name === "Card" && o.override_library);
card.hide_render = true;
card.keyframe_insert("hide_render", {frame: 1});
"#;

/// Swap the override and the linked original between the scene and the spare collection,
/// keeping the scene's child order.
const SWAP: &str = r#"
const sc = C.scene;
const override = [...D.collections].find(c => c.name === "Rig" && c.override_library);
const linked = [...D.collections].find(c => c.name === "Rig" && c.library);
const spare = D.collections.get("Spare");
sc.collection.children.unlink(override);
sc.collection.children.unlink(spare);
spare.children.unlink(linked);
sc.collection.children.link(linked);
sc.collection.children.link(spare);
spare.children.link(override);
"#;

const W: u32 = 32;
const H: u32 = 18;

fn rgb(path: &Path) -> image::RgbImage {
    image::open(path)
        .unwrap_or_else(|e| panic!("open {}: {e}", path.display()))
        .to_rgb8()
}

#[test]
fn swapping_a_linked_collection_for_its_override_misses_the_tile_cache() {
    if !crate::support::in_fresh_process() {
        return;
    }
    let mut eng = NativeEngine::init_default(false).expect("ba_init failed");
    let handlers = HandlerRegistry::new();
    let specs = SpecRegistry::load_all();
    let mut state = SessionState::new("teartest-linked-cache");
    let mut cfg = BaConfig {
        gpu: ba_protocol::GpuMode::Off,
        cycles_device: "CPU".into(),
        ..BaConfig::default()
    };
    let mut call = |cmd: &str, params: Value| -> Result<Value, CommandError> {
        handlers.dispatch(cmd, &params, &mut eng, &mut state, &mut cfg, &specs)
    };
    macro_rules! ok {
        ($cmd:expr, $params:expr) => {
            call($cmd, $params).unwrap_or_else(|e| panic!("{} failed: {e:?}", $cmd))
        };
    }
    let dir = std::env::temp_dir().join(format!("ba_linked_cache_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let lib = dir.join("lib.blend");

    ok!("session.reset", json!({"width": W, "height": H}));
    ok!("script.run", json!({"code": LIBRARY}));
    ok!("session.save", json!({"path": lib}));
    ok!("session.reset", json!({"width": W, "height": H}));
    let lib_js = serde_json::to_string(&lib.to_string_lossy()).unwrap();
    ok!(
        "script.run",
        json!({"code": format!("const LIB = {lib_js};\n{SCENE}")})
    );

    let sheet_args = |name: &str, cache: bool| {
        json!({"shots": true, "tile_width": W, "tile_height": H, "preset": "scene",
               "gutter": 0, "label_position": "none", "cache": cache,
               "path": dir.join(format!("{name}.png"))})
    };
    let cold = ok!("render.contact_sheet", sheet_args("cold", true));
    assert_eq!(cold["cache"]["tiles_rendered"], 1, "{cold}");
    let warm = ok!("render.contact_sheet", sheet_args("warm", true));
    assert_eq!(warm["cache"]["tiles_reused"], 1, "{warm}");

    // The linked card renders where the hidden override card was.
    ok!("script.run", json!({"code": SWAP}));
    let swapped = ok!("render.contact_sheet", sheet_args("swapped", true));
    assert_eq!(swapped["cache"]["tiles_reused"], 0, "{swapped}");
    assert_eq!(swapped["cache"]["tiles_rendered"], 1, "{swapped}");
    ok!("render.contact_sheet", sheet_args("fresh", false));
    let (cold, swapped, fresh) = (
        rgb(&dir.join("cold.png")),
        rgb(&dir.join("swapped.png")),
        rgb(&dir.join("fresh.png")),
    );
    assert_eq!(swapped.as_raw(), fresh.as_raw());
    assert_ne!(swapped.as_raw(), cold.as_raw());

    let _ = std::fs::remove_dir_all(&dir);
}
