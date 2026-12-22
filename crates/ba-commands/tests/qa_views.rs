//! CPU Cycles, real RNA and read-back of the published PNG and JSON.
use ba_commands::{HandlerRegistry, SessionState};
use ba_protocol::{BaConfig, GpuMode};
use ba_spec::SpecRegistry;
use crate::support::NativeEngine;
use serde_json::{Value, json};

fn cells(out: &Value) -> Value {
    let bytes = std::fs::read(out["cells"].as_str().unwrap()).unwrap();
    serde_json::from_slice::<Value>(&bytes).unwrap()["cells"].take()
}

fn pixels(out: &Value) -> image::RgbImage {
    image::open(out["path"].as_str().unwrap())
        .unwrap()
        .to_rgb8()
}

#[test]
fn isolate_replay_and_lint() {
    if !crate::support::in_fresh_process() {
        return;
    }
    let mut engine = NativeEngine::init_default(false).unwrap();
    let handlers = HandlerRegistry::new();
    let specs = SpecRegistry::load_all();
    let mut state = SessionState::new("qa-isolation");
    let mut config = BaConfig {
        gpu: GpuMode::Off,
        cycles_device: "CPU".into(),
        ..Default::default()
    };
    let mut call =
        |cmd: &str, p: Value| handlers.dispatch(cmd, &p, &mut engine, &mut state, &mut config, &specs);
    macro_rules! ok {
        ($cmd:expr,$p:expr) => {
            call($cmd, $p).unwrap_or_else(|e| panic!("{}: {e:?}", $cmd))
        };
    }
    let tmp = tempfile::tempdir().unwrap();
    let path = tmp.path().join("test.png");
    ok!("session.reset", json!({"width":96,"height":64,"samples":1}));
    ok!(
        "script.run",
        json!({"code":r#"
const sc=C.scene;
sc.render.engine="CYCLES";
sc.cycles.use_denoising=false;
sc.render.dither_intensity=0;
sc.view_settings.view_transform="Standard";
for(const [name,z,colour] of [["Hero",0,[1,0,0,1]],["Blocker",2,[0,1,0,1]],["Hidden",3,[0,0,1,1]]]){
  await bpy.ops.mesh.primitive_cube_add({size:2});
  const o=C.view_layer.objects.active; o.name=name; o.location.z=z;
  o.hide_render=name==="Hidden"; o.hide_viewport=name==="Hero";
  const m=D.materials.new(name);o.data.materials.append(m);
  const nt=m.node_tree;nt.nodes.clear();
  const e=nt.nodes.new("ShaderNodeEmission"); e.inputs["Color"].default_value=colour;
  nt.links.new(e.outputs[0],nt.nodes.new("ShaderNodeOutputMaterial").inputs[0]);
}
const c=D.objects.new("Eye",D.cameras.new("Eye"));sc.collection.objects.link(c);
c.location=[0,0,7];sc.camera=c;
const blocker=D.objects.get("Blocker");
blocker.keyframe_insert("hide_render",{frame:1});
blocker.hide_render=true;blocker.keyframe_insert("hide_render",{frame:3});
sc.frame_set(1);
const key=D.objects.new("Key",D.lights.new("Key","SUN"));sc.collection.objects.link(key);
"#})
    );
    let probe = json!({"code":"return [...C.scene.objects].map(o=>[o.name,o.hide_render,o.hide_viewport]).sort()"});
    let before = ok!("script.run", probe.clone())["result"].clone();
    let original = pixels(&ok!("render.frame", json!({"path":path})));
    assert!(original.get_pixel(48, 32)[1] > 200);
    let isolated = pixels(&ok!(
        "render.frame",
        json!({"path":path,"isolate":["Her?"]})
    ));
    assert!(isolated.get_pixel(48, 32)[0] > 200);
    assert_eq!(ok!("script.run", probe.clone())["result"], before);
    let out = ok!(
        "render.contact_sheet",
        json!({"path":path,"isolate":["H*"],"tile_width":64,"tile_height":64})
    );
    let rows = cells(&out);
    assert_eq!(rows.as_array().unwrap().len(), 2);
    assert!(
        rows.as_array()
            .unwrap()
            .iter()
            .all(|c| c["camera"]["matrix_world"].is_array() && c["blank"] == false),
        "{rows}"
    );
    assert_eq!(ok!("script.run", probe.clone())["result"], before);
    for p in [
        json!({"isolate":["Hero","Absent"]}),
        json!({"isolate":["Absent*"]}),
    ] {
        let error = call("render.frame", p).unwrap_err();
        assert!(error.fix_hint.unwrap().contains("Hero"));
    }
    for cmd in ["render.frame", "render.contact_sheet"] {
        let gone = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(true));
        let err = ba_commands::handlers::jobs::with_request_cancel(gone, || {
            call(cmd, json!({"path":path,"isolate":["Hidden"]})).unwrap_err()
        });
        assert_eq!(err.code, ba_protocol::ErrorCode::JobCancelled, "{err:?}");
        assert_eq!(ok!("script.run", probe.clone())["result"], before);
    }
    // Failure after the guard has changed two flags and created a view camera.
    std::fs::write(tmp.path().join("file"), "not a directory").unwrap();
    let blocked = tmp.path().join("file/out.png");
    for (cmd, p) in [
        (
            "render.frame",
            json!({"path":blocked,"isolate":["Hidden"],"view":{"location":[0,0,7],"target":[0,0,0]}}),
        ),
        (
            "render.contact_sheet",
            json!({"path":path,"isolate":["Hidden"],"targets":["Hero"]}),
        ),
    ] {
        let err = call(cmd, p).unwrap_err();
        assert!(
            err.message.contains("directory") || err.message.contains("hidden"),
            "{err:?}"
        );
        assert_eq!(ok!("script.run", probe.clone())["result"], before);
    }

    // The PNG has already rendered when publishing the sidecar fails.
    let directory = path.with_extension("cells.json");
    std::fs::remove_file(&directory).unwrap();
    std::fs::create_dir(&directory).unwrap();
    let error = call(
        "render.contact_sheet",
        json!({"path":path,"isolate":["Hidden"],"tile_width":32,"tile_height":32}),
    )
    .unwrap_err();
    assert!(error.message.contains("cells.json"), "{error:?}");
    assert_eq!(ok!("script.run", probe.clone())["result"], before);
    std::fs::remove_dir(directory).unwrap();

    let sheet = ok!(
        "render.contact_sheet",
        json!({"path":path,"isolate":["Hero"],"views":[{"location":[2,-4,5],"target":[0,0,0],"fov_v":47}],
        "tile_width":96,"tile_height":64,"label_position":"none","gutter":0})
    );
    let tile = pixels(&sheet);
    let row = &cells(&sheet)[0];
    let cam = &row["camera"];
    assert_eq!(row["rect"], json!([0, 0, 96, 64]));
    assert_eq!(cam["location"], json!([2., -4., 5.]));
    assert_eq!(cam["target"], json!([0., 0., 0.]));
    assert_eq!(cam["sensor_fit"], "VERTICAL");
    assert_eq!(cam["projection"], "PERSP");
    let tan = (47_f64.to_radians() / 2.).tan();
    assert!(
        (cam["lens_mm"].as_f64().unwrap() - 12. / tan).abs() < 1e-5,
        "{cam}"
    );
    assert!(
        (cam["fov_v_deg"].as_f64().unwrap() - 47.).abs() < 1e-5,
        "{cam}"
    );
    let matrix = |key: &str| {
        glam::DMat4::from_cols_array(&serde_json::from_value(cam[key].clone()).unwrap())
    };
    assert!(
        (matrix("view_matrix") * matrix("matrix_world")).abs_diff_eq(glam::DMat4::IDENTITY, 1e-10)
    );
    let projection = matrix("projection_matrix");
    assert!((projection.y_axis.y - 1. / tan).abs() < 1e-5);
    assert!((projection.x_axis.x - 1. / (1.5 * tan)).abs() < 1e-5);
    assert_eq!(projection.z_axis.w, -1.);
    assert!(tile.get_pixel(48, 32)[0] > 200 && tile.get_pixel(0, 0)[0] < 200);
    for key in ["view_matrix", "matrix_world"] {
        let replay = ok!(
            "render.frame",
            json!({"path":path,"isolate":["Hero"],"view":{(key):cam[key],"fov_v":cam["fov_v_deg"]}})
        );
        let actual = pixels(&replay);
        let changed = tile
            .pixels()
            .zip(actual.pixels())
            .filter(|(a, b)| a != b)
            .count();
        assert_eq!(changed, 0, "{key}: {cam}");
    }
    assert_eq!(ok!("script.run", probe)["result"], before);
    assert_eq!(pixels(&ok!("render.frame", json!({"path":path}))), original);
    ok!(
        "script.run",
        json!({"code":r#"
const c=C.scene.camera; c.data.type="ORTHO"; c.data.ortho_scale=9;
c.location.x=0;c.keyframe_insert("location",{frame:1});
c.location.x=3;c.keyframe_insert("location",{frame:3});
C.scene.frame_set(1);
"#})
    );
    let rows = cells(&ok!(
        "render.contact_sheet",
        json!({"path":path,"tile_width":48,"tile_height":32,"frames":[1,3]})
    ));
    assert_eq!(rows[0]["camera"]["projection"], "ORTHO");
    assert_eq!(rows[0]["camera"]["ortho_scale"], 9.);
    assert_eq!(rows[0]["camera"]["location"][0], 0.);
    assert_eq!(rows[1]["camera"]["location"][0], 3.);
    assert_eq!(
        ok!("script.run", json!({"code":"return C.scene.frame_current"}))["result"],
        1
    );

    ok!(
        "script.run",
        json!({"code":r#"
for (const x of [2,2.7]) {await bpy.ops.mesh.primitive_cube_add({size:2}); C.view_layer.objects.active.location=[x,x-2,x-2];}
"#})
    );
    assert_eq!(
        ok!(
            "script.run",
            json!({"code":"C.scene.frame_set(3);const hidden=D.objects.get('Blocker').hide_render;C.scene.frame_set(1);return hidden;"})
        )["result"],
        true
    );
    ok!(
        "script.run",
        json!({"code":r#"
const c=D.objects.new("Second",D.cameras.new("Second"));C.scene.collection.objects.link(c);c.location=[0,0,9];
"#})
    );
    let named = cells(&ok!(
        "render.contact_sheet",
        json!({"path":path,"tile_width":48,"tile_height":32})
    ));
    assert_eq!(named[0]["camera"], "Eye");
    assert_eq!(named[0]["camera_metadata"]["projection"], "ORTHO");
    assert_eq!(named[1]["camera"], "Second");
    assert_eq!(named[1]["camera_metadata"]["projection"], "PERSP");
    let health = ok!("scene.validate", json!({}));
    assert!(
        health["issues"]
            .as_array()
            .unwrap()
            .iter()
            .any(|i| i["code"] == "no_material")
    );
    let baseline = ok!(
        "scene.lint",
        json!({"include_static":true,"fail_on":"error"})
    );
    assert_eq!(baseline["ok"], false, "{baseline}");
    assert_eq!(
        ok!(
            "scene.lint",
            json!({"profile":"default","include_static":true,"fail_on":"error"})
        ),
        baseline
    );
    for mut policy in [
        json!({"profile":"geometry_only"}),
        json!({"suppress":["no_material"]}),
    ] {
        let health = ok!("scene.validate", policy.clone());
        assert_eq!(health["suppressed_count"], 2, "{health}");
        assert!(
            health["issues"]
                .as_array()
                .unwrap()
                .iter()
                .all(|i| i["code"] != "no_material")
        );
        policy["include_static"] = json!(true);
        policy["fail_on"] = json!("error");
        let lint = ok!("scene.lint", policy);
        assert_eq!(lint["suppressed_count"], 2, "{lint}");
        assert_eq!(lint["suppressed_codes"], json!(["no_material"]));
        assert_eq!(lint["findings"], baseline["findings"]);
        assert_eq!(lint["ok"], false);
    }
}

#[test]
fn lint_proximity_gaps_default_and_policies() {
    if !crate::support::in_fresh_process() {
        return;
    }
    let mut engine = NativeEngine::init_default(false).unwrap();
    let handlers = HandlerRegistry::new();
    let specs = SpecRegistry::load_all();
    let mut state = SessionState::new("lint-proximity");
    let mut config = BaConfig {
        gpu: GpuMode::Off,
        cycles_device: "CPU".into(),
        ..Default::default()
    };
    let mut call =
        |cmd: &str, p: Value| handlers.dispatch(cmd, &p, &mut engine, &mut state, &mut config, &specs);
    macro_rules! ok {
        ($cmd:expr, $p:expr) => {
            call($cmd, $p).unwrap_or_else(|e| panic!("{}: {e:?}", $cmd))
        };
    }
    macro_rules! gaps {
        ($out:expr) => {
            ($out)["findings"]
                .as_array()
                .unwrap()
                .iter()
                .filter(|r| r["kind"] == "near_gap")
                .cloned()
                .collect::<Vec<_>>()
        };
    }
    ok!("session.reset", json!({}));
    ok!(
        "script.run",
        json!({"code": r#"
for (const [name, x] of [["A", 0], ["B", 2.0001]]) {
    await bpy.ops.mesh.primitive_cube_add({size: 2, location: [x, 0, 0]});
    C.view_layer.objects.active.name = name;
}
"#})
    );
    let out = ok!("scene.lint", json!({}));
    let rows = gaps!(&out);
    assert_eq!(rows.len(), 1, "{out}");
    let row = &rows[0];
    assert_eq!(row["objects"], json!(["A", "B"]), "{row}");
    assert_eq!(row["severity"], "warning", "{row}");
    assert!(
        (row["gap_mm"].as_f64().unwrap() - (2.0001_f32 as f64 - 2.) * 1000.).abs() < 1e-8,
        "{row}"
    );
    let message = row["message"].as_str().unwrap_or_default();
    assert!(
        message.contains("A") && message.contains("B") && message.contains("0.1"),
        "{row}"
    );
    let hint = row["fix_hint"].as_str().unwrap_or_default();
    assert!(hint.contains("A") && hint.contains("B"), "{row}");

    let geometry = ok!("scene.lint", json!({"profile": "geometry_only"}));
    assert_eq!(gaps!(&geometry).len(), 1, "{geometry}");
    let suppressed = ok!("scene.lint", json!({"suppress": ["near_gap"]}));
    assert!(gaps!(&suppressed).is_empty(), "{suppressed}");
    assert_eq!(suppressed["suppressed_count"], 1, "{suppressed}");
    assert_eq!(
        suppressed["suppressed_codes"],
        json!(["near_gap"]),
        "{suppressed}"
    );
    let disabled = ok!("scene.lint", json!({"near_gap_mm": 0}));
    assert!(gaps!(&disabled).is_empty(), "{disabled}");
    let measured = row["gap_mm"].as_f64().unwrap();
    let inclusive = ok!("scene.lint", json!({"near_gap_mm": measured}));
    assert_eq!(gaps!(&inclusive).len(), 1, "{inclusive}");

    // A corner-to-corner gap of sqrt(3)/1024 rounds down when squared.
    ok!(
        "script.run",
        json!({"code": "D.objects['B'].location=Array(3).fill(2+1/1024);"})
    );
    let diagonal = ok!("scene.lint", json!({}));
    let measured = gaps!(&diagonal)[0]["gap_mm"].as_f64().unwrap();
    let repeat = ok!("scene.lint", json!({"near_gap_mm":measured}));
    assert_eq!(gaps!(&repeat).len(), 1, "{repeat}");
    let below = ok!("scene.lint", json!({"near_gap_mm":measured-1e-6}));
    assert!(gaps!(&below).is_empty(), "{below}");

    for (code, kind) in [
        ("D.objects['B'].location=[2,0,0];", "touch"),
        ("D.objects['B'].location=[1.9,0,0];", "crossing"),
    ] {
        ok!(
            "script.run",
            json!({"code": format!("{code} C.view_layer.update();")})
        );
        let result = ok!("scene.lint", json!({}));
        assert!(gaps!(&result).is_empty(), "{kind}: {result}");
    }
    ok!(
        "script.run",
        json!({"code": "const b=D.objects['B']; b.location=[0,0,0]; b.scale=[.25,.25,.25]; C.view_layer.update();"})
    );
    let contained = ok!(
        "scene.lint",
        json!({"near_gap_mm": 1000, "include_static": true})
    );
    assert!(gaps!(&contained).is_empty(), "{contained}");
    assert!(
        contained["findings"]
            .as_array()
            .unwrap()
            .iter()
            .any(|r| r["kind"] == "containment"),
        "{contained}"
    );
    ok!(
        "script.run",
        json!({"code": "const b=D.objects['B']; b.scale=[1,1,1]; b.location=[2.02,0,0]; C.view_layer.update();"})
    );
    let far = ok!("scene.lint", json!({}));
    assert!(gaps!(&far).is_empty(), "{far}");
    let threshold = ok!("scene.lint", json!({"near_gap_mm": 25}));
    let rows = gaps!(&threshold);
    assert_eq!(rows.len(), 1, "{threshold}");
    assert!(rows[0]["gap_mm"].as_f64().unwrap() > 19., "{:?}", rows[0]);
}
