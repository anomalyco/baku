//! RS-12: bake + asset export in-process integration test.
//!
//! Blender is initialized exactly once for this test binary; every sub-case
//! resets the file instead of re-initializing. Run with --test-threads=1.
//! The engine is initialized without the GPU and this test never renders, so
//! it is safe to run while the RTX 5090 is busy with model training.

use ba_commands::handlers::script;
use ba_commands::{CommandContext, HandlerFn, HandlerRegistry, SessionState};
use ba_protocol::{BaConfig, CommandError, ErrorCode};
use ba_spec::SpecRegistry;
use crate::support::NativeEngine;
use serde_json::{Value, json};
use std::path::Path;

fn call(
    eng: &mut NativeEngine,
    state: &mut SessionState,
    cfg: &mut BaConfig,
    specs: &SpecRegistry,
    names: &[String],
    handler: HandlerFn,
    params: Value,
) -> Result<Value, CommandError> {
    let mut ctx = CommandContext {
        engine: eng,
        state,
        config: cfg,
        registry: specs,
        registered_commands: names,
    };
    handler(&mut ctx, &params)
}

/// Fail unless `result` matches `cmd`'s result schema.
fn assert_result_schema(specs: &SpecRegistry, cmd: &str, result: &Value) {
    let errors = ba_spec::validate_params(result, &specs.get(cmd).unwrap().result_schema);
    assert!(
        errors.is_empty(),
        "{cmd} result does not match its schema: {errors:?}\n{result}"
    );
}

/// Run a scene-setup program through script.run and return its result: the modifier,
/// rigid-body and geometry-node setup this test needs has no command of its own, so it is
/// written through the bpy binding.
fn js(
    eng: &mut NativeEngine,
    state: &mut SessionState,
    cfg: &mut BaConfig,
    specs: &SpecRegistry,
    names: &[String],
    code: &str,
) -> Value {
    let out = call(
        eng,
        state,
        cfg,
        specs,
        names,
        script::handle_run,
        json!({"code": code}),
    )
    .unwrap_or_else(|e| panic!("fixture script failed: {e:?}\n{code}"));
    out["result"].clone()
}

/// Run a scene-setup program for its effects.
fn js_ok(
    eng: &mut NativeEngine,
    state: &mut SessionState,
    cfg: &mut BaConfig,
    specs: &SpecRegistry,
    names: &[String],
    code: &str,
) {
    js(eng, state, cfg, specs, names, code);
}

/// The JSON chunk of a .glb file.
fn glb_json(path: &Path) -> Value {
    let bytes = std::fs::read(path).unwrap();
    let len = u32::from_le_bytes(bytes[12..16].try_into().unwrap()) as usize;
    serde_json::from_slice(&bytes[20..20 + len]).unwrap()
}

fn node_names(gltf: &Value) -> Vec<&str> {
    gltf["nodes"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|node| node["name"].as_str())
        .collect()
}

fn reset(eng: &mut NativeEngine) {
    eng.file_reset(320, 180, 4, 24).unwrap();
}

fn add_cube(
    eng: &mut NativeEngine,
    state: &mut SessionState,
    cfg: &mut BaConfig,
    specs: &SpecRegistry,
    names: &[String],
    name: &str,
    x: f32,
) -> String {
    js_ok(
        eng,
        state,
        cfg,
        specs,
        names,
        &format!(
            r#"
const h = 0.5;
const me = D.meshes.new("{name}");
me.from_pydata(
  [[-h, -h, -h], [h, -h, -h], [h, h, -h], [-h, h, -h],
   [-h, -h, h], [h, -h, h], [h, h, h], [-h, h, h]],
  [],
  [[0, 1, 2, 3], [4, 7, 6, 5], [0, 4, 5, 1], [1, 5, 6, 2], [2, 6, 7, 3], [3, 7, 4, 0]]);
const ob = D.objects.new("{name}", me);
C.scene.collection.objects.link(ob);
ob.location = [{x}, 0, 0];
"#
        ),
    );
    name.to_string()
}

fn add_grid(
    eng: &mut NativeEngine,
    state: &mut SessionState,
    cfg: &mut BaConfig,
    specs: &SpecRegistry,
    names: &[String],
    name: &str,
    x: f32,
) -> String {
    js_ok(
        eng,
        state,
        cfg,
        specs,
        names,
        &format!(
            r#"
const n = 4;
const verts = [], faces = [];
for (let row = 0; row <= n; row++) for (let col = 0; col <= n; col++) verts.push([col / n - 0.5, row / n - 0.5, 1]);
for (let row = 0; row < n; row++) for (let col = 0; col < n; col++) {{
  const a = row * (n + 1) + col;
  faces.push([a, a + 1, a + n + 2, a + n + 1]);
}}
const me = D.meshes.new("{name}");
me.from_pydata(verts, [], faces, false);
for (const poly of me.polygons) poly.use_smooth = true;
const ob = D.objects.new("{name}", me);
C.scene.collection.objects.link(ob);
ob.location = [{x}, 0, 0];
"#
        ),
    );
    name.to_string()
}

fn expect_err(result: Result<Value, CommandError>, code: ba_protocol::ErrorCode) -> CommandError {
    match result {
        Ok(value) => panic!("expected error {:?}, got success: {}", code, value),
        Err(err) => {
            assert_eq!(err.code, code, "unexpected error code: {:?}", err);
            err
        }
    }
}

#[test]
fn bake_and_assets_in_process() {
    if !crate::support::in_fresh_process() {
        return;
    }
    let mut eng = NativeEngine::init_default(false).expect("ba_init failed");
    let specs = SpecRegistry::load_all();
    let mut cfg = BaConfig::default();
    let mut state = SessionState::new("test-rs12");
    let names = HandlerRegistry::new().names();

    assert!(names.iter().any(|n| n == "bake.physics"));
    assert!(names.iter().any(|n| n == "bake.clear"));
    assert!(names.iter().any(|n| n == "asset.export"));

    let root = std::env::temp_dir().join(format!("ba_rs12_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&root).unwrap();
    let out = |name: &str| root.join(name);
    let out_str = |name: &str| out(name).to_string_lossy().into_owned();

    // ---------------------------------------------------------------- exports
    reset(&mut eng);
    assert_eq!(
        add_cube(&mut eng, &mut state, &mut cfg, &specs, &names, "CubeA", -1.0),
        "CubeA"
    );
    assert_eq!(
        add_cube(&mut eng, &mut state, &mut cfg, &specs, &names, "CubeB", 1.0),
        "CubeB"
    );

    // Every exchange format writes a file through its own exporter. Reading data back is
    // asset.load's job for .blend data and nobody's for exchange files.
    for (file, format) in [
        ("scene.obj", "obj"),
        ("scene.glb", "glb"),
        ("scene.gltf", "gltf"),
        ("scene.stl", "stl"),
        ("scene.usda", "usd"),
        ("scene.abc", "abc"),
        ("scene.fbx", "fbx"),
    ] {
        let path = out(file);
        let exported = call(
            &mut eng,
            &mut state,
            &mut cfg,
            &specs,
            &names,
            HandlerRegistry::shared().handler("asset.export").unwrap(),
            json!({"path": path}),
        )
        .unwrap_or_else(|e| panic!("{file} export: {e:?}"));
        assert_result_schema(&specs, "asset.export", &exported);
        assert_eq!(exported["format"], format, "{exported}");
        assert_eq!(
            exported["objects"].as_array().unwrap().len(),
            2,
            "{exported}"
        );
        assert!(exported["bytes"].as_u64().unwrap() > 0, "{exported}");
        assert!(path.is_file(), "{file} not written");
    }

    // A .blend is session.save's job, so it is not an export format any more.
    let blend_format = expect_err(
        call(
            &mut eng,
            &mut state,
            &mut cfg,
            &specs,
            &names,
            HandlerRegistry::shared().handler("asset.export").unwrap(),
            json!({"path": out("asset.blend")}),
        ),
        ba_protocol::ErrorCode::ValidationError,
    );
    assert!(
        blend_format.message.contains(".glb, .gltf, .usd"),
        "{blend_format:?}"
    );

    // Errors: unsupported extension, no extension, a filter naming nothing.
    let junk = out("junk.xyz");
    std::fs::write(&junk, b"not a model").unwrap();
    let unsupported = expect_err(
        call(
            &mut eng,
            &mut state,
            &mut cfg,
            &specs,
            &names,
            HandlerRegistry::shared().handler("asset.export").unwrap(),
            json!({"path": out_str("junk.xyz")}),
        ),
        ba_protocol::ErrorCode::ValidationError,
    );
    assert!(
        unsupported.message.contains(".glb, .gltf, .usd"),
        "{unsupported:?}"
    );

    let no_ext = expect_err(
        call(
            &mut eng,
            &mut state,
            &mut cfg,
            &specs,
            &names,
            HandlerRegistry::shared().handler("asset.export").unwrap(),
            json!({"path": out_str("model")}),
        ),
        ba_protocol::ErrorCode::ValidationError,
    );
    assert!(
        no_ext
            .fix_hint
            .as_deref()
            .unwrap_or("")
            .contains("extension")
    );

    let bad_filter = expect_err(
        call(
            &mut eng,
            &mut state,
            &mut cfg,
            &specs,
            &names,
            HandlerRegistry::shared().handler("asset.export").unwrap(),
            json!({"path": out("x.obj"), "objects": ["DoesNotExist"]}),
        ),
        ba_protocol::ErrorCode::NotFound,
    );
    assert!(bad_filter.fix_hint.is_some());

    // ------------------------------------------------- export option mapping
    // objects / selected_only / export_animations / frame_start..frame_end reach each
    // exporter as its own options; the selection and scene range are left as they were.
    reset(&mut eng);
    add_cube(&mut eng, &mut state, &mut cfg, &specs, &names, "CubeA", -1.0);
    add_cube(&mut eng, &mut state, &mut cfg, &specs, &names, "CubeB", 1.0);
    js_ok(
        &mut eng,
        &mut state,
        &mut cfg,
        &specs,
        &names,
        r#"
const a = D.objects.get("CubeA");
for (const [f, x] of [[1, -1], [10, 2]]) {
  a.location.x = x;
  a.keyframe_insert("location", {frame: f});
}
for (const o of C.view_layer.objects) o.select_set(o.name === "CubeB");
"#,
    );
    macro_rules! export {
        ($params:expr) => {
            call(
                &mut eng,
                &mut state,
                &mut cfg,
                &specs,
                &names,
                HandlerRegistry::shared().handler("asset.export").unwrap(),
                $params,
            )
        };
    }
    let only_a = out("only_a.glb");
    let exported =
        export!(json!({"path": only_a, "objects": ["CubeA"], "export_animations": false}))
            .expect("objects export");
    assert_result_schema(&specs, "asset.export", &exported);
    assert_eq!(exported["objects"], json!(["CubeA"]));
    let gltf = glb_json(&only_a);
    assert_eq!(node_names(&gltf), vec!["CubeA"], "{gltf}");
    assert!(gltf.get("animations").is_none(), "{gltf}");
    assert_eq!(
        js(
            &mut eng,
            &mut state,
            &mut cfg,
            &specs,
            &names,
            "return [...C.view_layer.objects].filter(o => o.select_get()).map(o => o.name).sort()"
        ),
        json!(["CubeB"]),
        "selection restored"
    );

    let scene_range = |eng: &mut NativeEngine, state: &mut SessionState, cfg: &mut BaConfig| -> Value {
        js(
            eng,
            state,
            cfg,
            &specs,
            &names,
            "return [C.scene.frame_start, C.scene.frame_end]",
        )
    };
    let range_before = scene_range(&mut eng, &mut state, &mut cfg);
    let animated = out("animated.glb");
    export!(json!({"path": animated, "objects": ["CubeA"], "frame_start": 1, "frame_end": 5}))
        .expect("animated export");
    assert!(
        glb_json(&animated)["animations"]
            .as_array()
            .is_some_and(|a| !a.is_empty()),
        "a frame range exports animation"
    );
    assert_eq!(
        scene_range(&mut eng, &mut state, &mut cfg),
        range_before,
        "scene range restored"
    );

    let selection = out("selection.obj");
    let exported = export!(json!({"path": selection, "selected_only": true})).expect("selection");
    assert_eq!(exported["objects"], json!(["CubeB"]));
    let text = std::fs::read_to_string(&selection).unwrap();
    assert!(
        text.contains("o CubeB") && !text.contains("CubeA"),
        "{text}"
    );

    for (params, needle) in [
        (
            json!({"path": out("x.stl"), "frame_end": 3}),
            "hold no animation",
        ),
        (
            json!({"path": out("x.usd"), "apply_modifiers": false}),
            "always writes modifier results",
        ),
        (
            json!({"path": out("x.glb"), "objects": ["CubeA"], "selected_only": true}),
            "not both",
        ),
        (
            json!({"path": out("x.glb"), "frame_end": 3, "export_animations": false}),
            "need export_animations",
        ),
    ] {
        let error = expect_err(export!(params.clone()), ErrorCode::ValidationError);
        assert!(
            error.message.contains(needle),
            "{params}: {}",
            error.message
        );
    }

    // ----------------------------------------------------------------- bakes
    // Cloth point cache, restricted to one object, tiny frame range.
    reset(&mut eng);
    add_grid(&mut eng, &mut state, &mut cfg, &specs, &names, "ClothA", -1.0);
    add_grid(&mut eng, &mut state, &mut cfg, &specs, &names, "ClothB", 1.0);
    js_ok(
        &mut eng,
        &mut state,
        &mut cfg,
        &specs,
        &names,
        r#"
for (const name of ["ClothA", "ClothB"]) D.objects.get(name).modifiers.new("Cloth", "CLOTH");
"#,
    );

    let baked = call(
        &mut eng,
        &mut state,
        &mut cfg,
        &specs,
        &names,
        HandlerRegistry::shared().handler("bake.physics").unwrap(),
        json!({"kind": "CLOTH", "objects": ["ClothA"], "frame_start": 1, "frame_end": 3}),
    )
    .expect("cloth bake");
    assert_eq!(baked["count"], 1, "cloth bake: {}", baked);
    assert_eq!(baked["errors"].as_array().unwrap().len(), 0);
    assert_eq!(baked["baked"][0]["object"], "ClothA");
    assert_eq!(baked["baked"][0]["kind"], "CLOTH");
    assert_eq!(baked["baked"][0]["frame_count"], 3);
    assert_eq!(
        (&baked["frame_start"], &baked["frame_end"]),
        (&json!(1), &json!(3))
    );

    let cleared = call(
        &mut eng,
        &mut state,
        &mut cfg,
        &specs,
        &names,
        HandlerRegistry::shared().handler("bake.clear").unwrap(),
        json!({"type": "cloth", "objects": ["ClothA"]}),
    )
    .expect("cloth clear");
    assert_eq!(cleared["cleared_count"], 1, "clear: {}", cleared);
    assert_eq!(cleared["remaining_baked_point_caches"], 0);
    assert_eq!(cleared["errors"].as_array().unwrap().len(), 0);

    let baked = call(
        &mut eng,
        &mut state,
        &mut cfg,
        &specs,
        &names,
        HandlerRegistry::shared().handler("bake.physics").unwrap(),
        json!({"kind": "CLOTH", "frame_start": 1, "frame_end": 2}),
    )
    .expect("cloth bake all");
    assert_eq!(baked["count"], 2, "cloth bake all: {}", baked);
    let cleared = call(
        &mut eng,
        &mut state,
        &mut cfg,
        &specs,
        &names,
        HandlerRegistry::shared().handler("bake.clear").unwrap(),
        json!({}),
    )
    .expect("clear all");
    assert_eq!(cleared["cleared_count"], 2, "clear all: {}", cleared);

    // Rigid body world point cache.
    reset(&mut eng);
    add_cube(&mut eng, &mut state, &mut cfg, &specs, &names, "RBCube", 0.0);
    js_ok(
        &mut eng,
        &mut state,
        &mut cfg,
        &specs,
        &names,
        r#"
const ob = D.objects.get("RBCube");
C.view_layer.objects.active = ob;
ob.select_set(true);
bpy.ops.rigidbody.world_add();
bpy.ops.rigidbody.object_add();
"#,
    );
    let baked = call(
        &mut eng,
        &mut state,
        &mut cfg,
        &specs,
        &names,
        HandlerRegistry::shared().handler("bake.physics").unwrap(),
        json!({"kind": "RIGIDBODY", "frame_start": 1, "frame_end": 2}),
    )
    .expect("rigidbody bake");
    assert_eq!(baked["count"], 1, "rigidbody bake: {}", baked);
    assert_eq!(baked["baked"][0]["kind"], "RIGIDBODY");

    // Geometry Nodes simulation cache.
    reset(&mut eng);
    add_grid(&mut eng, &mut state, &mut cfg, &specs, &names, "GNPlane", 0.0);
    js_ok(
        &mut eng,
        &mut state,
        &mut cfg,
        &specs,
        &names,
        r#"
const ng = D.node_groups.new("SimTree", "GeometryNodeTree");
ng.interface.new_socket({name: "Geometry", in_out: "INPUT", socket_type: "NodeSocketGeometry"});
ng.interface.new_socket({name: "Geometry", in_out: "OUTPUT", socket_type: "NodeSocketGeometry"});
const gi = ng.nodes.new("NodeGroupInput");
const go = ng.nodes.new("NodeGroupOutput");
const si = ng.nodes.new("GeometryNodeSimulationInput");
const so = ng.nodes.new("GeometryNodeSimulationOutput");
si.pair_with_output(so);
ng.links.new(gi.outputs[0], si.inputs[0]);
ng.links.new(si.outputs[0], so.inputs[0]);
ng.links.new(so.outputs[0], go.inputs[0]);
const mod = D.objects.get("GNPlane").modifiers.new("GN", "NODES");
mod.node_group = ng;
"#,
    );
    let baked = call(
        &mut eng,
        &mut state,
        &mut cfg,
        &specs,
        &names,
        HandlerRegistry::shared().handler("bake.physics").unwrap(),
        json!({"kind": "GEONODES", "frame_start": 1, "frame_end": 3}),
    )
    .expect("geonodes bake");
    assert_eq!(
        baked["errors"].as_array().unwrap().len(),
        0,
        "geonodes bake: {}",
        baked
    );
    assert_eq!(baked["baked"][0]["object"], "GNPlane");
    assert_eq!(baked["baked"][0]["kind"], "GEONODES");
    assert_eq!(baked["count"], 1, "geonodes bake: {}", baked);

    let cleared = call(
        &mut eng,
        &mut state,
        &mut cfg,
        &specs,
        &names,
        HandlerRegistry::shared().handler("bake.clear").unwrap(),
        json!({"type": "geometry_nodes"}),
    )
    .expect("geonodes clear");
    assert_eq!(cleared["cleared_count"], 1, "geonodes clear: {}", cleared);

    // Bake validation errors.
    let bad_type = expect_err(
        call(
            &mut eng,
            &mut state,
            &mut cfg,
            &specs,
            &names,
            HandlerRegistry::shared().handler("bake.physics").unwrap(),
            json!({"type": "teleport"}),
        ),
        ba_protocol::ErrorCode::ValidationError,
    );
    assert!(bad_type.fix_hint.is_some());

    let bad_range = expect_err(
        call(
            &mut eng,
            &mut state,
            &mut cfg,
            &specs,
            &names,
            HandlerRegistry::shared().handler("bake.physics").unwrap(),
            json!({"type": "cloth", "frame_start": 8, "frame_end": 2}),
        ),
        ba_protocol::ErrorCode::ValidationError,
    );
    assert!(bad_range.fix_hint.is_some());

    let _ = std::fs::remove_dir_all(Path::new(&root));
    reset(&mut eng);
}
