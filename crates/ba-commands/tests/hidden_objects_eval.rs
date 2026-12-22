//! Viewport-hidden objects (hide_viewport) are skipped by the viewport depsgraph, so their
//! evaluated transform went stale. scene.object_inspect (world_matrix, world_bbox, evaluated
//! rows) and scene.inspect include_bounds report the current state of hidden objects, of
//! children of hidden parents and of objects constrained to hidden targets, and the hidden
//! objects stay hidden. GPU-free.
//! The scene is built through script.run's bpy binding, so this needs the crate's `script` feature.

use ba_commands::{HandlerRegistry, SessionState};
use ba_protocol::BaConfig;
use ba_spec::SpecRegistry;
use crate::support::NativeEngine;
use serde_json::{Value, json};

fn close(a: &Value, b: f64, what: &str) {
    let v = a
        .as_f64()
        .unwrap_or_else(|| panic!("{what}: not a number: {a}"));
    assert!((v - b).abs() < 1e-4, "{what}: {v} != {b}");
}

const BUILD: &str = r#"function cube(name) {
  const me = D.meshes.new(name);
  me.from_pydata([[-1,-1,-1],[1,-1,-1],[1,1,-1],[-1,1,-1],[-1,-1,1],[1,-1,1],[1,1,1],[-1,1,1]], [], [[0,3,2,1],[4,5,6,7],[0,1,5,4],[1,2,6,5],[2,3,7,6],[3,0,4,7]]);
  const ob = D.objects.new(name, me);
  C.scene.collection.objects.link(ob);
  return ob;
}
// H: a hidden cube moved after hiding. P: hidden parent of a visible child K.
// T: hidden target of K2's COPY_LOCATION.
const H = cube('H');
const P = D.objects.new('P', null);
C.scene.collection.objects.link(P);
const K = cube('K');
K.parent = P;
K.location = [0, 2, 0];
const T = D.objects.new('T', null);
C.scene.collection.objects.link(T);
const K2 = cube('K2');
K2.constraints.new('COPY_LOCATION').target = T;
for (const name of ['H', 'P', 'T']) D.objects.get(name).hide_viewport = true;
return D.objects.length;"#;

#[test]
fn hidden_objects_report_current_world_state() {
    if !crate::support::in_fresh_process() {
        return;
    }
    let mut eng = NativeEngine::init_default(false).expect("ba_init failed");
    let handlers = HandlerRegistry::new();
    let specs = SpecRegistry::load_all();
    let mut state = SessionState::new("teartest-fix-shim-linked-hidden");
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
    ok("session.reset", json!({}));
    ok("script.run", json!({"code": BUILD}));

    // Inspect once while hidden so the evaluated copies exist, then move the hidden objects.
    ok("scene.inspect", json!({"include_bounds": true}));
    ok(
        "script.run",
        json!({"code": "D.objects.get('H').location = [3, 0, 0]; D.objects.get('P').location = [0, 0, 5]; D.objects.get('T').location = [-4, 1, 0]; return 1"}),
    );

    // scene.object_inspect: world matrix and bounds.
    let h = ok("scene.object_inspect", json!({"name": "H"}));
    close(&h["world_matrix"][0][3], 3.0, "H world x");
    close(&h["world_bbox"]["min"][0], 2.0, "H bbox min x");
    close(&h["world_bbox"]["max"][0], 4.0, "H bbox max x");
    let k = ok("scene.object_inspect", json!({"name": "K"}));
    close(
        &k["world_matrix"][2][3],
        5.0,
        "K (child of hidden P) world z",
    );
    close(&k["world_matrix"][1][3], 2.0, "K world y");
    let k2 = ok("scene.object_inspect", json!({"name": "K2"}));
    close(
        &k2["world_matrix"][0][3],
        -4.0,
        "K2 (copies hidden T) world x",
    );

    // scene.inspect include_bounds.
    let inspect = ok("scene.inspect", json!({"include_bounds": true}));
    let row = |n: &str| {
        inspect["objects"]
            .as_array()
            .unwrap()
            .iter()
            .find(|o| o["name"] == n)
            .unwrap_or_else(|| panic!("{n} missing from scene.inspect"))
            .clone()
    };
    // The box's centre: the mean of its min and max corners.
    let center = |name: &str, axis: usize| -> Value {
        let bbox = &row(name)["world_bbox"];
        let (lo, hi) = (bbox["min"][axis].as_f64(), bbox["max"][axis].as_f64());
        lo.zip(hi)
            .map(|(lo, hi)| json!((lo + hi) / 2.0))
            .unwrap_or(Value::Null)
    };
    close(&center("H", 0), 3.0, "inspect H bbox center x");
    close(&center("K", 2), 5.0, "inspect K bbox center z");
    close(&center("K2", 0), -4.0, "inspect K2 bbox center x");

    // scene.object_inspect evaluated rows.
    let pose = ok(
        "scene.object_inspect",
        json!({"frames": [1], "objects": ["H", "K", "K2"]}),
    );
    let row = |name: &str| {
        pose["frames"][0]["objects"]
            .as_array()
            .unwrap()
            .iter()
            .find(|row| row["name"] == name)
            .unwrap_or_else(|| panic!("{name} not evaluated: {pose}"))
            .clone()
    };
    close(&row("H")["location"][0], 3.0, "pose H x");
    close(&row("K")["location"][2], 5.0, "pose K z");
    close(&row("K2")["location"][0], -4.0, "pose K2 x");

    // Inspecting hidden objects leaves warm renders correct: render, inspect, render again.
    ok(
        "script.run",
        json!({"code": r#"const aim = D.objects.new('Aim', null);
        C.scene.collection.objects.link(aim);
        aim.location = [0, 0, 1];
        const cam = D.objects.new('Cam', D.cameras.new('Cam'));
        C.scene.collection.objects.link(cam);
        cam.location = [6, -8, 6];
        const dir = Vector([0, 0, 1]).sub(Vector([6, -8, 6]));
        cam.rotation_euler = dir.to_track_quat('-Z', 'Y').to_euler().toArray();
        C.scene.camera = cam;
        C.scene.render.engine = 'CYCLES';
        C.scene.cycles.device = 'CPU';
        C.scene.cycles.samples = 2;
        C.scene.cycles.use_denoising = false;
        return 1;"#}),
    );
    let dir = std::env::temp_dir().join(format!("ba_hidden_eval_{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("mkdir");
    let png = |n: &str| dir.join(format!("{n}.png")).to_string_lossy().into_owned();
    ok(
        "render.frame",
        json!({"engine": "CYCLES", "frame": 1, "path": png("a"), "width": 32, "height": 18}),
    );
    ok("scene.object_inspect", json!({"name": "K"}));
    ok("scene.inspect", json!({"include_bounds": true}));
    ok(
        "render.frame",
        json!({"engine": "CYCLES", "frame": 1, "path": png("b"), "width": 32, "height": 18}),
    );
    let blend = dir.join("hidden.blend");
    ok(
        "session.save",
        json!({"path": blend.to_string_lossy(), "copy": true}),
    );
    ok("session.open", json!({"path": blend.to_string_lossy()}));
    ok(
        "render.frame",
        json!({"engine": "CYCLES", "frame": 1, "path": png("cold"), "width": 32, "height": 18}),
    );
    let img = |n: &str| image::open(png(n)).unwrap().to_rgba8().into_raw();
    assert_eq!(
        img("a"),
        img("b"),
        "inspecting hidden objects changed the warm render"
    );
    assert_eq!(
        img("b"),
        img("cold"),
        "warm render after inspect differs from cold"
    );
    let _ = std::fs::remove_dir_all(&dir);

    // The hidden objects stay hidden.
    let hidden = ok(
        "script.run",
        json!({"code": "return ['H', 'P', 'T'].map((n) => D.objects.get(n).hide_viewport)"}),
    )["result"]
        .clone();
    assert_eq!(hidden, json!([true, true, true]), "{hidden}");
}
