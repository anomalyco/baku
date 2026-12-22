//! render.contact_sheet renders with the scene's own engine and settings by default: on a
//! Cycles scene with a compositor every tile equals render.frame of its frame at the tile
//! size. Render results report plain image stats only: no luminance judgement of frames that
//! are darker than an earlier render or than their neighbours. Cycles CPU, so it runs
//! without a GPU.

use ba_commands::{HandlerRegistry, SessionState};
use ba_protocol::BaConfig;
use ba_spec::SpecRegistry;
use crate::support::NativeEngine;
use serde_json::{Value, json};
use std::path::Path;

/// An emissive plane (strength 1.0 on frame 1, 0.3 from frame 2) in front of a black world,
/// with a compositor that inverts the render.
const SCENE: &str = r#"
const sc = C.scene;
for (const o of [...D.objects]) D.objects.remove(o, {do_unlink: true});
sc.world = sc.world || D.worlds.new("World");
sc.world.use_nodes = true;
sc.world.node_tree.nodes["Background"].inputs["Strength"].default_value = 0;
const me = D.meshes.new("Plane");
me.from_pydata([[-1, -1, 0], [1, -1, 0], [1, 1, 0], [-1, 1, 0]], [], [[0, 1, 2, 3]]);
const ob = D.objects.new("Plane", me);
sc.collection.objects.link(ob);
const mat = D.materials.new("Glow");
const nt = mat.node_tree;
nt.nodes.clear();
const em = nt.nodes.new("ShaderNodeEmission");
em.inputs["Color"].default_value = [0.6, 0.3, 0.1, 1];
const out = nt.nodes.new("ShaderNodeOutputMaterial");
nt.links.new(em.outputs[0], out.inputs[0]);
me.materials.append(mat);
const cam = D.objects.new("Cam", D.cameras.new("Cam"));
sc.collection.objects.link(cam);
cam.location = [0.5, 0, 4];
sc.camera = cam;
for (const [frame, strength] of [[1, 1], [2, 0.3]]) {
  em.inputs["Strength"].default_value = strength;
  em.inputs["Strength"].keyframe_insert("default_value", {frame: frame});
}
sc.frame_start = 1;
sc.frame_end = 3;
const ng = D.node_groups.new("Comp", "CompositorNodeTree");
ng.interface.new_socket({name: "Image", in_out: "OUTPUT", socket_type: "NodeSocketColor"});
const rl = ng.nodes.new("CompositorNodeRLayers");
const inv = ng.nodes.new("CompositorNodeInvert");
const go = ng.nodes.new("NodeGroupOutput");
ng.links.new(rl.outputs["Image"], inv.inputs["Color"]);
ng.links.new(inv.outputs[0], go.inputs[0]);
sc.compositing_node_group = ng;
sc.render.use_compositing = true;
"#;

const W: u32 = 32;
const H: u32 = 18;
const BORDER: u32 = 2;

fn rgb(path: &Path) -> image::RgbImage {
    image::open(path)
        .unwrap_or_else(|e| panic!("open {}: {e}", path.display()))
        .to_rgb8()
}

/// The scene's output settings, the colour space a format write re-derives included.
const OUTPUT_SETTINGS: &str = r#"const r = C.scene.render; const im = r.image_settings;
return {format: im.file_format, mode: im.color_mode, depth: im.color_depth, management: im.color_management,
  linear: im.linear_colorspace_settings.name, view: im.view_settings.view_transform,
  display: im.display_settings.display_device, extension: r.use_file_extension, filepath: r.filepath};"#;

/// Whether every count in a script run's `changed` is zero.
fn nothing_changed(v: &Value) -> bool {
    match v {
        Value::Number(n) => n.as_f64() == Some(0.0),
        Value::Array(a) => a.is_empty(),
        Value::Object(o) => o.values().all(nothing_changed),
        _ => true,
    }
}

fn no_warnings(result: &Value) {
    assert_eq!(result["warnings"], json!([]), "{result}");
}

/// One Blender per process, so every case shares one test.
#[test]
fn contact_sheet_renders_like_render_frame_and_results_carry_plain_stats() {
    if !crate::support::in_fresh_process() {
        return;
    }
    let mut eng = NativeEngine::init_default(false).expect("ba_init failed");
    let handlers = HandlerRegistry::new();
    let specs = SpecRegistry::load_all();
    let mut state = SessionState::new("teartest-fix-fable-gaps");
    let mut cfg = BaConfig {
        gpu: ba_protocol::GpuMode::Off,
        cycles_device: "CPU".into(),
        ..BaConfig::default()
    };
    // These tests check the sheet's full report.
    let mut ok = |cmd: &str, mut params: Value| -> Value {
        if cmd == "render.contact_sheet" && params.get("detail").is_none() {
            params["detail"] = json!(true);
        }
        handlers
            .dispatch(cmd, &params, &mut eng, &mut state, &mut cfg, &specs)
            .unwrap_or_else(|e| panic!("{cmd} failed: {e:?}"))
    };
    let dir = std::env::temp_dir().join(format!("ba_fable_gaps_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    ok("session.reset", json!({"width": W, "height": H}));
    ok("script.run", json!({"code": SCENE}));
    ok(
        "script.run",
        json!({"code": "const r = C.scene.render;\nr.engine = 'CYCLES';\nC.scene.cycles.samples = 2;\nC.scene.view_settings.view_transform = 'Standard'"}),
    );

    let output_settings = ok("script.run", json!({"code": OUTPUT_SETTINGS}))["result"].clone();

    // The default contact sheet uses the scene's engine, samples and compositor.
    let sheet_path = dir.join("sheet.png");
    let sheet = ok(
        "render.contact_sheet",
        json!({"frames": [1, 2], "cols": 2, "tile_width": W, "tile_height": H, "gutter": BORDER,
               "label_position": "none", "path": sheet_path}),
    );
    // Every field it returns is documented.
    let errors = ba_spec::validate_params(
        &sheet,
        &specs.get("render.contact_sheet").unwrap().result_schema,
    );
    assert!(
        errors.is_empty(),
        "result does not match its schema: {errors:?}\n{sheet}"
    );
    // A sheet a model can take as it is is its own preview: the written file's bytes.
    assert_eq!(
        std::fs::read(sheet["preview"]["path"].as_str().unwrap()).unwrap(),
        std::fs::read(&sheet_path).unwrap(),
        "{sheet}"
    );
    assert_eq!(sheet["preview"]["mime"], "image/png", "{sheet}");
    assert_eq!(sheet["preset"], "scene", "{sheet}");
    assert_eq!(sheet["engine"], "CYCLES", "{sheet}");
    // It leaves the scene as it found it: the output format, and the colour space that writing a
    // format re-derives (which no RNA write can set back), are never touched.
    assert_eq!(
        ok("script.run", json!({"code": OUTPUT_SETTINGS}))["result"],
        output_settings
    );
    let digested = ok(
        "script.run",
        json!({"code": format!(
            "C.scene.frame_current = C.scene.frame_current; await ba.render.contact_sheet({{frames: [1], tile_width: {W}, tile_height: {H}, path: {:?}}}); return 0;",
            dir.join("digested.png")
        )}),
    );
    assert!(
        nothing_changed(&digested["changed"]),
        "a contact sheet changed the scene: {}",
        digested["changed"]
    );
    let sheet_img = rgb(&sheet_path);
    for (i, frame) in [1, 2].into_iter().enumerate() {
        let path = dir.join(format!("frame_{frame}.png"));
        let single = ok(
            "render.frame",
            json!({"frame": frame, "width": W, "height": H, "path": path}),
        );
        no_warnings(&single);
        let x0 = BORDER + i as u32 * (W + BORDER);
        let tile = image::imageops::crop_imm(&sheet_img, x0, BORDER, W, H).to_image();
        assert_eq!(
            tile.as_raw(),
            rgb(&path).as_raw(),
            "tile {i} differs from render.frame of frame {frame}"
        );
    }

    // The compositor really ran: without it frame 1 is different (and darker, which is
    // reported as plain stats, not as a warning).
    ok(
        "script.run",
        json!({"code": "C.scene.render.use_compositing = false"}),
    );
    let raw_path = dir.join("frame_1_raw.png");
    let raw = ok(
        "render.frame",
        json!({"frame": 1, "width": W, "height": H, "path": raw_path}),
    );
    assert_ne!(
        rgb(&raw_path).as_raw(),
        rgb(&dir.join("frame_1.png")).as_raw()
    );
    no_warnings(&raw);
    assert!(raw["stats"]["mean_luma"].as_f64().is_some(), "{raw}");

    // A sequence that darkens from frame 2 on: per-frame stats, no verdicts.
    let seq = ok(
        "render.sequence",
        json!({"frame_start": 1, "frame_end": 3, "chunk_size": 2, "out_dir": dir.join("seq"),
               "detail": true}),
    );
    no_warnings(&seq);
    assert!(seq.get("suspect_frames").is_none(), "{seq}");
    let stats = seq["frames"].as_array().expect("frames");
    assert_eq!(stats.len(), 3, "{seq}");
    for s in stats {
        for key in ["frame", "path", "mean_luma", "clipped_pct", "is_blank"] {
            assert!(s.get(key).is_some(), "{key} missing in {s}");
        }
    }
    let luma = |i: usize| stats[i]["mean_luma"].as_f64().unwrap();
    assert!(luma(1) < 0.85 * luma(0), "frame 2 is not darker: {seq}");

    // Every frame_step-th frame.
    let stepped = ok(
        "render.sequence",
        json!({"frame_start": 1, "frame_end": 3, "frame_step": 2, "out_dir": dir.join("seq2"),
               "detail": true}),
    );
    let frames: Vec<i64> = stepped["frames"]
        .as_array()
        .expect("frames")
        .iter()
        .map(|s| s["frame"].as_i64().unwrap())
        .collect();
    assert_eq!(frames, [1, 3], "{stepped}");

    // The compact result does not grow with the range: no per-frame rows, no chunk timings,
    // and more names the call that returns them. Nothing was blank, so no blank_frames.
    let compact = ok(
        "render.sequence",
        json!({"frame_start": 1, "frame_end": 3, "out_dir": dir.join("seq3")}),
    );
    assert!(compact.get("frames").is_none(), "{compact}");
    assert!(compact.get("chunks").is_none(), "{compact}");
    assert!(compact.get("blank_frames").is_none(), "{compact}");
    assert_eq!(compact["frames_rendered"], 3, "{compact}");
    assert_eq!(compact["more"]["command"], "render.sequence", "{compact}");
    assert_eq!(compact["more"]["params"]["detail"], true, "{compact}");
    assert!(
        compact.to_string().len() < seq.to_string().len(),
        "compact is not smaller: {compact}"
    );

    // A final still is never resized: with no width, height or percentage it renders at the
    // scene's own size, however far past 1536x1300 that is, and fitted_from is not reported.
    ok(
        "script.run",
        json!({"code": "const r = C.scene.render;\nr.resolution_x = 1600;\nr.resolution_y = 900;\nr.resolution_percentage = 100;\nC.scene.cycles.samples = 1"}),
    );
    let full_path = dir.join("full.png");
    let full = ok("render.frame", json!({"path": full_path}));
    assert!(full.get("fitted_from").is_none(), "{full}");
    assert_eq!(full["width"], 1600, "{full}");
    assert_eq!(full["height"], 900, "{full}");
    assert_eq!(
        image::image_dimensions(&full_path).unwrap(),
        (1600, 900),
        "the reported size is the file's, and the file is the scene's size"
    );
    let exact_path = dir.join("exact.png");
    let exact = ok(
        "render.frame",
        json!({"width": 1920, "height": 1080, "path": exact_path}),
    );
    assert!(exact.get("fitted_from").is_none(), "{exact}");
    assert_eq!(exact["width"], 1920, "{exact}");
    assert_eq!(exact["height"], 1080, "{exact}");
    ok(
        "script.run",
        json!({"code": format!("const r = C.scene.render;\nr.resolution_x = {W};\nr.resolution_y = {H};\nr.resolution_percentage = 100")}),
    );
    let small = ok("render.frame", json!({"path": dir.join("small.png")}));
    assert!(small.get("fitted_from").is_none(), "{small}");
    assert_eq!(small["width"], W, "{small}");
    assert_eq!(small["height"], H, "{small}");

    // In-process CPU rendering: inspect the actual renderer after cleanup,
    // rather than a different author process which never had the camera.
    ok("session.reset", json!({"width":64,"height":64}));
    ok(
        "script.run",
        json!({"code":r#"
        C.scene.render.engine='CYCLES'; C.scene.cycles.samples=1;C.scene.cycles.device='CPU';
        bpy.ops.mesh.primitive_cube_add();
        const o=C.object;
        o.scale=[1,1,1]; o.keyframe_insert("scale",{frame:1});
        o.scale=[3,3,3]; o.keyframe_insert("scale",{frame:2});
        C.scene.frame_set(1,{subframe:0.5});
        const m=o.modifiers.new("Sub","SUBSURF");m.subdivision_type="SIMPLE";m.levels=0;m.render_levels=1;
        bpy.ops.mesh.primitive_cube_add({location:[10,0,0]});C.object.hide_render=true;
    "#}),
    );
    ok("session.save", json!({"path":dir.join("target.blend")}));
    let before = ok("session.info", json!({}));
    assert_eq!(before["dirty"], false);
    let report = ok(
        "render.contact_sheet",
        json!({"targets":["Cube"],"stats_overlay":true,"tile_width":128,"tile_height":128,"path":dir.join("target.png")}),
    );
    assert_eq!(report["labels"], json!(["Cube 48 tri 2x2x2"]));
    let after = ok(
        "script.run",
        json!({"code":r#"
        try {await ba.render.contact_sheet({targets:["Cube","Cube.001"]});}
        catch(e){return [e.message,D.cameras.length,D.objects.length,C.scene.frame_subframe,D.objects["Cube"].modifiers[0].levels];}
        return null;
    "#}),
    );
    let values = after["result"].as_array().unwrap();
    assert!(values[0].as_str().unwrap().contains("hidden"), "{after}");
    assert_eq!(&values[1..], &[json!(0), json!(2), json!(0.5), json!(0)]);
    assert_eq!(ok("session.info", json!({}))["dirty"], false);
    ok(
        "script.run",
        json!({"code":r#"
        C.scene.frame_set(1);
        bpy.ops.mesh.primitive_cube_add({size:0.0001,location:[5000,5000,5000]});
        C.object.name="Tiny";
    "#}),
    );
    ok(
        "render.contact_sheet",
        json!({"targets":["Tiny"],"tile_width":64,"tile_height":64,"path":dir.join("tiny.png")}),
    );
    let restored = ok(
        "script.run",
        json!({"code":"return [D.cameras.length,...D.objects['Tiny'].delta_location,...D.objects['Cube'].delta_location]"}),
    );
    assert_eq!(restored["result"], json!([0, 0, 0, 0, 0, 0, 0]));
    // Direct membership in a disabled subtree is insufficient. A second
    // enabled path restores visibility, but cannot override camera flags.
    let visibility = ok(
        "script.run",
        json!({"params":{"path":dir.join("visibility.png")},"code":r#"
        const o=D.objects["Tiny"];
        const parent=D.collections.new("Hidden"), child=D.collections.new("Child");
        C.scene.collection.children.link(parent);parent.children.link(child);
        child.objects.link(o);C.scene.collection.objects.unlink(o);parent.hide_render=true;
        const render=async()=>{
            try{await ba.render.contact_sheet({targets:["Tiny"],path:params.path,tile_width:64,tile_height:64});return true;}
            catch(e){if(!e.message.includes("hidden"))throw e;return false;}
        };
        const disabled=await render();
        C.scene.collection.objects.link(o);
        const enabled=await render();
        o.visible_camera=false;
        return [disabled,enabled,await render()];
    "#}),
    );
    assert_eq!(visibility["result"], json!([false, true, false]));
    let _ = std::fs::remove_dir_all(&dir);
}
