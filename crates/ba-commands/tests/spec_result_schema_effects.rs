//! Result-schema contract for the commands `spec_result_schema.rs` skips because
//! they have side effects: bake.physics and bake.clear.
//!
//! Each runs here in a way that is safe in-process: the bakes run on tiny
//! cloth/rigid-body/fluid/geometry-nodes scenes for a few frames, built through
//! script.run's bpy binding. Every result must validate against the command's
//! published `result_schema`.
//! scene.inspect's collection hierarchy (`parent`) is pinned here as well.

use ba_commands::{HandlerRegistry, SessionState};
use ba_protocol::{BaConfig, CommandError, ErrorCode};
use ba_spec::SpecRegistry;
use blender_sys::BlenderEngine;
use serde_json::{Value, json};
use std::fs;

struct Harness {
    engine: BlenderEngine,
    state: SessionState,
    cfg: BaConfig,
    handlers: HandlerRegistry,
    specs: SpecRegistry,
}

impl Harness {
    fn call(&mut self, cmd: &str, params: Value) -> Value {
        self.handlers
            .dispatch(
                cmd,
                &params,
                &self.engine,
                &mut self.state,
                &mut self.cfg,
                &self.specs,
            )
            .unwrap_or_else(|error| panic!("{cmd} {params}: {error:?}"))
    }

    /// Dispatch and check the result against the command's result_schema and its
    /// MCP structuredContent against the projected outputSchema.
    fn checked(&mut self, cmd: &str, params: Value) -> Value {
        let result = self.call(cmd, params.clone());
        let spec = self.specs.get(cmd).expect("spec");
        let errors = ba_spec::validator::validate_params(&result, &spec.result_schema);
        assert!(
            errors.is_empty(),
            "{cmd} {params} result does not match its result_schema: {}\nresult: {result}",
            errors.join("; ")
        );
        let structured = ba_mcp::result::tool_result(spec, &result)["structuredContent"].clone();
        let errors =
            ba_spec::validator::validate_params(&structured, &ba_mcp::tools::output_schema(spec));
        assert!(
            errors.is_empty(),
            "{cmd} {params} structuredContent does not match its MCP outputSchema: {}",
            errors.join("; ")
        );
        result
    }

    fn script(&mut self, code: &str) -> Value {
        self.call("script.run", json!({"code": code}))["result"].clone()
    }

    fn fails(&mut self, cmd: &str, params: Value) -> CommandError {
        match self.handlers.dispatch(
            cmd,
            &params,
            &self.engine,
            &mut self.state,
            &mut self.cfg,
            &self.specs,
        ) {
            Ok(result) => panic!("{cmd} {params} should fail, got {result}"),
            Err(error) => error,
        }
    }
}

#[test]
fn side_effecting_results_match_their_result_schema() {
    if !crate::support::in_fresh_process() {
        return;
    }
    let dir = std::env::temp_dir().join(format!(
        "ba-spec-effects-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    fs::create_dir_all(&dir).unwrap();

    let engine = BlenderEngine::init_default(false).expect("ba_init(gpu=false)");
    engine.file_reset(320, 180, 1, 24).expect("file_reset");
    let mut h = Harness {
        engine,
        state: SessionState::new("spec-effects"),
        cfg: BaConfig::default(),
        handlers: HandlerRegistry::new(),
        specs: SpecRegistry::load_all(),
    };
    assert_ne!(
        h.cfg.gpu,
        ba_protocol::GpuMode::On,
        "this test must stay GPU-free"
    );

    // ---------------------------------------------------- bake.physics/clear
    h.script(
        r#"for (const [name, x] of [["ClothA", -2.0], ["ClothB", 2.0]]) {
  await bpy.ops.mesh.primitive_grid_add({x_subdivisions: 4, y_subdivisions: 4, location: [x, 0, 1]});
  const ob = C.view_layer.objects.active;
  ob.name = name;
  ob.modifiers.new("Cloth", "CLOTH");
}
await bpy.ops.mesh.primitive_cube_add({location: [0, 0, 3]});
const cube = C.view_layer.objects.active;
cube.name = "RBCube";
await bpy.ops.rigidbody.world_add();
await bpy.ops.rigidbody.object_add({});
return true;"#,
    );

    // kind selects one family: a RIGIDBODY bake must not bake the cloth.
    let rigid = h.checked(
        "bake.physics",
        json!({"kind": "RIGIDBODY", "frame_start": 1, "frame_end": 3}),
    );
    let kinds: Vec<&str> = rigid["baked"]
        .as_array()
        .unwrap()
        .iter()
        .map(|row| row["kind"].as_str().unwrap())
        .collect();
    assert!(
        !kinds.is_empty() && kinds.iter().all(|kind| *kind == "RIGIDBODY"),
        "RIGIDBODY bake baked {kinds:?}: {rigid}"
    );

    let cloth = h.checked(
        "bake.physics",
        json!({"objects": ["ClothA"], "kind": "CLOTH", "frame_start": 1, "frame_end": 3, "frame_step": 1}),
    );
    assert_eq!(cloth["count"], 1, "{cloth}");
    assert_eq!(cloth["baked"][0]["object"], "ClothA");
    assert_eq!(cloth["baked"][0]["kind"], "CLOTH");
    assert_eq!(cloth["baked"][0]["frame_count"], 3);
    assert_eq!(
        (&cloth["frame_start"], &cloth["frame_end"]),
        (&json!(1), &json!(3))
    );
    assert_eq!(cloth["total_frames"], 3);

    // overwrite=false leaves an existing bake alone and says so.
    let kept = h.checked(
        "bake.physics",
        json!({"objects": ["ClothA"], "kind": "CLOTH", "frame_start": 1, "frame_end": 3, "overwrite": false}),
    );
    assert_eq!(kept["count"], 0, "{kept}");
    assert_eq!(kept["skipped"][0]["object"], "ClothA", "{kept}");
    assert_eq!(kept["skipped"][0]["reason"], "already_baked");

    // AUTO bakes every family (both cloths and the rigid-body world).
    let auto = h.checked("bake.physics", json!({"frame_start": 1, "frame_end": 2}));
    let objects: Vec<&str> = auto["baked"]
        .as_array()
        .unwrap()
        .iter()
        .map(|row| row["object"].as_str().unwrap())
        .collect();
    for name in ["ClothA", "ClothB", "RBCube"] {
        assert!(objects.contains(&name), "AUTO missed {name}: {auto}");
    }

    let cleared = h.checked(
        "bake.clear",
        json!({"objects": ["ClothB"], "kind": "CLOTH"}),
    );
    assert_eq!(cleared["cleared_count"], 1, "{cleared}");
    h.checked("bake.clear", json!({"all": true}));

    // ------------------------------------------------------------ FLUID bake
    // Without a domain, kind=FLUID must fail instead of reporting an empty success.
    let none = h.fails(
        "bake.physics",
        json!({"kind": "FLUID", "frame_start": 1, "frame_end": 3}),
    );
    assert_eq!(none.code, ErrorCode::InvalidState, "{none:?}");
    h.script(
        r#"await bpy.ops.mesh.primitive_cube_add({size: 2, location: [0, 10, 0]});
const dom = C.view_layer.objects.active;
dom.name = "FluidDomain";
const m = dom.modifiers.new("Fluid", "FLUID");
m.fluid_type = "DOMAIN";
m.domain_settings.resolution_max = 8;
await bpy.ops.mesh.primitive_uv_sphere_add({radius: 0.3, location: [0, 10, 0.5]});
const flow = C.view_layer.objects.active;
flow.name = "FluidFlow";
flow.modifiers.new("Fluid", "FLUID").fluid_type = "FLOW";
return true;"#,
    );
    let fluid_state = r#"const s = D.objects.get("FluidDomain").modifiers.get("Fluid").domain_settings;
return [s.has_cache_baked_any, s.cache_frame_start, s.cache_frame_end, s.cache_frame_pause_data];"#;
    // A flow object alone has nothing to bake: the domain owns the cache.
    let flow_only = h.fails(
        "bake.physics",
        json!({"objects": ["FluidFlow"], "kind": "FLUID", "frame_start": 1, "frame_end": 3}),
    );
    assert_eq!(flow_only.code, ErrorCode::InvalidState, "{flow_only:?}");
    let fluid = h.checked(
        "bake.physics",
        json!({"kind": "FLUID", "frame_start": 2, "frame_end": 4}),
    );
    assert_eq!(fluid["count"], 1, "{fluid}");
    assert_eq!(fluid["baked"][0]["object"], "FluidDomain");
    assert_eq!(fluid["baked"][0]["kind"], "FLUID");
    assert_eq!(fluid["baked"][0]["frame_start"], 2);
    assert_eq!(fluid["baked"][0]["frame_end"], 4);
    assert_eq!(fluid["baked"][0]["frame_count"], 3);
    assert_eq!(
        h.script(fluid_state),
        json!([true, 2, 4, 4]),
        "domain after bake"
    );
    let fluid_kept = h.checked(
        "bake.physics",
        json!({"kind": "FLUID", "frame_start": 2, "frame_end": 4, "overwrite": false}),
    );
    assert_eq!(fluid_kept["count"], 0, "{fluid_kept}");
    assert_eq!(fluid_kept["skipped"][0]["kind"], "FLUID", "{fluid_kept}");
    let fluid_cleared = h.checked("bake.clear", json!({"kind": "FLUID"}));
    assert_eq!(fluid_cleared["cleared_count"], 1, "{fluid_cleared}");
    assert_eq!(
        h.script(fluid_state)[0],
        false,
        "fluid cache after bake.clear"
    );
    h.script(
        r#"for (const name of ["FluidDomain", "FluidFlow"]) D.objects.remove(D.objects.get(name));
return true;"#,
    );

    // ------------------------------------------- geometry-nodes bake range
    // The requested range is baked, not the scene's, and the scene range survives.
    let gn_dir = dir.join("gn-bake");
    let gn_dir_js = serde_json::to_string(gn_dir.to_str().unwrap()).unwrap();
    h.script(&format!(
        r#"const scene = C.scene;
scene.frame_start = 1;
scene.frame_end = 40;
await bpy.ops.mesh.primitive_cube_add({{location: [0, -10, 0]}});
const ob = C.view_layer.objects.active;
ob.name = "SimObj";
const tree = D.node_groups.new("SimTree", "GeometryNodeTree");
tree.interface.new_socket("Geometry", {{in_out: "INPUT", socket_type: "NodeSocketGeometry"}});
tree.interface.new_socket("Geometry", {{in_out: "OUTPUT", socket_type: "NodeSocketGeometry"}});
const gi = tree.nodes.new("NodeGroupInput");
const go = tree.nodes.new("NodeGroupOutput");
const si = tree.nodes.new("GeometryNodeSimulationInput");
const so = tree.nodes.new("GeometryNodeSimulationOutput");
si.pair_with_output(so);
const tr = tree.nodes.new("GeometryNodeTransform");
tr.inputs.get("Translation").default_value = [0, 0, 1];
tree.links.new(gi.outputs.get(0), si.inputs.get(0));
tree.links.new(si.outputs.get("Geometry"), tr.inputs.get("Geometry"));
tree.links.new(tr.outputs.get("Geometry"), so.inputs.get("Geometry"));
tree.links.new(so.outputs.get("Geometry"), go.inputs.get(0));
const mod = ob.modifiers.new("GN", "NODES");
mod.node_group = tree;
mod.bake_target = "DISK";
mod.bake_directory = {gn_dir_js};
return true;"#
    ));
    let gn = h.checked(
        "bake.physics",
        json!({"objects": ["SimObj"], "kind": "GEONODES", "frame_start": 3, "frame_end": 6}),
    );
    assert_eq!(gn["count"], 1, "{gn}");
    assert_eq!(gn["baked"][0]["kind"], "GEONODES");
    assert_eq!(gn["baked"][0]["frame_start"], 3, "{gn}");
    assert_eq!(gn["baked"][0]["frame_end"], 6, "{gn}");
    assert_eq!(gn["baked"][0]["frame_count"], 4, "{gn}");
    let range = h.script(
        r#"const s = C.scene;
return [s.frame_start, s.frame_end];"#,
    );
    assert_eq!(range, json!([1, 40]), "scene range must be restored");
    let mut baked_frames: Vec<String> = Vec::new();
    for bake in fs::read_dir(&gn_dir).unwrap() {
        let meta = bake.unwrap().path().join("meta");
        for frame in fs::read_dir(&meta).unwrap() {
            baked_frames.push(frame.unwrap().file_name().to_string_lossy().into_owned());
        }
    }
    baked_frames.sort();
    assert_eq!(
        baked_frames.len(),
        4,
        "GEONODES bake of frames 3..6 wrote {baked_frames:?}"
    );
    h.checked(
        "bake.clear",
        json!({"objects": ["SimObj"], "kind": "GEONODES"}),
    );

    // ---------------------------------------------- scene.inspect collections
    h.script(
        r#"const outer = D.collections.new("Outer");
const inner = D.collections.new("Inner");
C.scene.collection.children.link(outer);
outer.children.link(inner);
D.collections.new("Orphan");
D.objects.get("RBCube").constraints.new("COPY_LOCATION");
return true;"#,
    );
    let scene = h.checked("scene.inspect", json!({"detail": true}));
    // The overview's collections are the scene's tree: a node's parent is its enclosing node,
    // and a collection linked to no scene is in no tree.
    fn collect_parents(
        rows: &[Value],
        parent: Option<&str>,
        out: &mut Vec<(String, Option<String>)>,
    ) {
        for row in rows {
            let name = row["name"].as_str().expect("collection name");
            out.push((name.to_string(), parent.map(str::to_string)));
            if let Some(children) = row["children"].as_array() {
                collect_parents(children, Some(name), out);
            }
        }
    }
    let mut parents = Vec::new();
    collect_parents(
        scene["collections"].as_array().expect("collections tree"),
        None,
        &mut parents,
    );
    let parent = |name: &str| -> Option<Option<String>> {
        parents
            .iter()
            .find(|(collection, _)| collection.as_str() == name)
            .map(|(_, parent)| parent.clone())
    };
    assert_eq!(parent("Scene Collection"), Some(None::<String>));
    assert_eq!(parent("Outer"), Some(Some("Scene Collection".to_string())));
    assert_eq!(parent("Inner"), Some(Some("Outer".to_string())));
    assert_eq!(
        parent("Orphan"),
        None,
        "an unlinked collection is not in the scene's tree: {}",
        scene["collections"]
    );
    let row = |name: &str| -> Value {
        scene["objects"]
            .as_array()
            .unwrap()
            .iter()
            .find(|row| row["name"] == name)
            .cloned()
            .unwrap_or_else(|| panic!("object {name} missing"))
    };
    assert_eq!(
        row("ClothA")["modifiers"],
        json!([{"name": "Cloth", "type": "CLOTH"}])
    );
    assert_eq!(
        row("RBCube")["constraints"],
        json!([{"name": "Copy Location", "type": "COPY_LOCATION"}])
    );
    h.checked("scene.object_inspect", json!({"name": "ClothA"}));
    h.checked("scene.object_inspect", json!({"name": "RBCube"}));

    let _ = fs::remove_dir_all(&dir);
}
