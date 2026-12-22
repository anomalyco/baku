//! A contact sheet without shots, frames or count shows what the scene has, and says which in
//! source: a still with one camera is one tile, an animated range is sampled frames, several
//! cameras without camera-bound markers are one tile per camera (rendered through it), and
//! markers with cameras are the shots. Unset tile sizes make a 1024-pixel-wide sheet with tiles
//! of the scene's aspect.
//!
//! GPU-backed (EEVEE), so #[ignore]d like the RS-11 suite. Run with:
//!
//! cargo test -p ba-commands --test contact_sheet_auto_gpu -- --ignored --test-threads=1

use ba_commands::{HandlerRegistry, SessionState};
use ba_protocol::BaConfig;
use ba_spec::SpecRegistry;
use crate::support::NativeEngine;
use serde_json::{Value, json};

use crate::support;
use support::key_two;

#[test]
#[ignore = "needs GPU"]
fn contact_sheet_chooses_what_the_scene_has() {
    if !crate::support::in_fresh_process() {
        return;
    }
    let mut eng = NativeEngine::init_default(true).expect("ba_init(GPU) failed");
    let handlers = HandlerRegistry::new();
    let specs = SpecRegistry::load_all();
    let mut state = SessionState::new("contact-sheet-auto-gpu");
    let mut cfg = BaConfig {
        gpu: ba_protocol::GpuMode::On,
        ..BaConfig::default()
    };
    // This test checks the sheet's full report (tile geometry and labels are left out of the
    // compact one), like the GPU-free contact-sheet tests.
    let mut ok = |cmd: &str, mut params: Value| -> Value {
        if cmd == "render.contact_sheet" && params.get("detail").is_none() {
            params["detail"] = json!(true);
        }
        handlers
            .dispatch(cmd, &params, &mut eng, &mut state, &mut cfg, &specs)
            .unwrap_or_else(|e| panic!("{cmd} {params} failed: {e:?}"))
    };
    ok("session.reset", json!({"width": 640, "height": 480}));
    ok(
        "script.run",
        json!({"code": r#"
const sc = C.scene;
bpy.ops.mesh.primitive_cube_add();
C.active_object.name = "Cube";
sc.collection.objects.link(D.objects.new("Sun", D.lights.new("Sun", "SUN")));
const camera = (name, at) => {
  const ob = D.objects.new(name, D.cameras.new(name));
  sc.collection.objects.link(ob);
  ob.location = at;
  ob.rotation_euler = Vector([0, 0, 0]).sub(Vector(ob.location)).to_track_quat("-Z", "Y").to_euler().toArray();
  return ob;
};
camera("CamA", [7, -7, 5]);
sc.camera = D.objects.get("CamA");
sc.frame_end = 48;
"#}),
    );

    let sheet = ok("render.contact_sheet", json!({}));
    assert_eq!(sheet["source"], "still", "{sheet}");
    assert_eq!(sheet["frames"], json!([1]), "{sheet}");
    assert_eq!(sheet["width"], 1024, "{sheet}");
    // 4:3 scene: 1020-pixel tile (1024 less two borders) at the scene's aspect.
    assert_eq!(
        (sheet["tile_width"].clone(), sheet["tile_height"].clone()),
        (json!(1020), json!(765))
    );

    // An animated scene samples frames; keys are written through the bpy binding.
    {
        ok(
            "script.run",
            key_two("Cube", "rotation_euler", 2, [(1.0, 0.0), (48.0, 6.0)]),
        );
        let sheet = ok("render.contact_sheet", json!({}));
        assert_eq!(sheet["source"], "frames", "{sheet}");
        assert_eq!(sheet["frames"].as_array().map(Vec::len), Some(8), "{sheet}");
    }

    ok(
        "script.run",
        json!({"code": r#"
const sc = C.scene;
const camera = (name, at) => {
  const ob = D.objects.new(name, D.cameras.new(name));
  sc.collection.objects.link(ob);
  ob.location = at;
  ob.rotation_euler = Vector([0, 0, 0]).sub(Vector(ob.location)).to_track_quat("-Z", "Y").to_euler().toArray();
  return ob;
};
camera("CamB", [-7, -7, 3]);
camera("CamC", [0, 9, 2]);
"#}),
    );
    let sheet = ok("render.contact_sheet", json!({}));
    assert_eq!(sheet["source"], "cameras", "{sheet}");
    assert_eq!(sheet["labels"], json!(["CamA", "CamB", "CamC"]), "{sheet}");
    assert_eq!(sheet["frames"], json!([1, 1, 1]), "{sheet}");
    // Each tile renders through its own camera: the tiles differ.
    let image = image::open(sheet["path"].as_str().unwrap())
        .unwrap()
        .to_rgb8();
    let (tw, th) = (
        sheet["tile_width"].as_u64().unwrap() as u32,
        sheet["tile_height"].as_u64().unwrap() as u32,
    );
    let tile = |i: u32| -> Vec<u8> {
        let x0 = 2 + i * (tw + 2);
        (th / 2..th)
            .flat_map(|y| (0..tw).flat_map(move |x| [x0 + x, 2 + y]))
            .collect::<Vec<u32>>()
            .chunks(2)
            .flat_map(|c| image.get_pixel(c[0], c[1]).0)
            .collect()
    };
    assert_ne!(tile(0), tile(1), "CamA and CamB tiles are the same picture");
    assert_eq!(
        ok(
            "script.run",
            json!({"code": "return C.scene.camera ? C.scene.camera.name : null"})
        )["result"],
        "CamA",
        "scene camera restored"
    );

    ok(
        "script.run",
        json!({"code": r#"
C.scene.timeline_markers.new("one", {frame: 1}).camera = D.objects.get("CamA");
C.scene.timeline_markers.new("two", {frame: 24}).camera = D.objects.get("CamC");
"#}),
    );
    let sheet = ok("render.contact_sheet", json!({}));
    assert_eq!(sheet["source"], "shots", "{sheet}");
    assert_eq!(
        sheet["labels"],
        json!(["one / CamA", "two / CamC"]),
        "{sheet}"
    );

    // Asked for frames, the sheet shows them.
    let sheet = ok("render.contact_sheet", json!({"frames": [5]}));
    assert_eq!(sheet["source"], "frames", "{sheet}");
}
