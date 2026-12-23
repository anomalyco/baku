//! Result-schema contract test: the real output of every GPU-free,
//! side-effect-free command must validate against its own published
//! `result_schema`.
//!
//! The companion `spec_examples_dispatch.rs` proves documented examples are
//! accepted; this test proves their real results are described.
//!
//! Commands that need the GPU, external files, the job queue, snapshots or the
//! session file are skipped: they are not reproducible in-process without side
//! effects. Every other command is dispatched with each documented example.
//! Commands whose examples reference the guide's demo scene (HeroHead, Head,
//! CameraRig, ...) are retried on a small generated fixture built through
//! script.run's bpy binding, so each safe command produces at least one real
//! result to validate.
//!
//! Each result is also wrapped as the MCP server returns it, and its
//! `structuredContent` must validate against the tool's projected outputSchema
//! (`ba_mcp::tools::output_schema`), which strict MCP clients enforce.
//!
//! The fixture is built through script.run's bpy binding, so the file needs the "script" feature.

use ba_commands::handlers::config::set_config_path_override;
use ba_commands::{HandlerRegistry, SessionState};
use ba_protocol::BaConfig;
use ba_spec::{CommandSpec, SpecRegistry};
use crate::support::NativeEngine;
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::fs;

/// Keep this list in sync with `spec_examples_dispatch.rs`; both tests answer
/// "is this example safe to run in-process, GPU-free and side-effect-free?".
const SIDE_EFFECTING: &[&str] = &[
    "asset.catalog",
    "asset.export",
    "asset.import",
    "asset.library",
    "asset.load",
    "bake.physics",
    "rigid.solve",
    "bake.maps",
    "mesh.remesh",
    "mesh.boolean",
    "texture.delight",
    "texture.extract",
    "texture.project",
    "image.save",
    "image.stats",
    "image.diff",
    "export.glb",
    "job.cancel",
    "job.list",
    "job.status",
    "job.wait",
    "render.contact_sheet",
    "render.frame",
    "render.sequence",
    "script.run_blood",
    "session.open",
    "session.save",
    "session.shutdown",
    "snapshot.diff",
    "snapshot.restore",
    "snapshot.save",
    "spatial.lasso",
];

fn example_is_safe(cmd: &str, params: &Value) -> bool {
    if SIDE_EFFECTING.contains(&cmd) {
        return false;
    }
    // session.ping{init_gpu:true} initialises the GPU; the default example does not.
    if cmd == "session.ping" && params.get("init_gpu").and_then(Value::as_bool) == Some(true) {
        return false;
    }
    true
}

fn truncate(result: &Value) -> String {
    let text = serde_json::to_string(result).unwrap_or_default();
    if text.chars().count() <= 600 {
        text
    } else {
        let prefix: String = text.chars().take(600).collect();
        format!("{prefix}... ({} bytes)", text.len())
    }
}

fn reset_scene(engine: &mut NativeEngine) {
    engine.file_reset(320, 180, 1, 24).expect("file_reset");
}

/// A small demo scene named the way the examples name things, built the only way left:
/// through script.run's bpy binding.
const FIXTURE: &str = r#"
function cube(name, loc) {
  const me = D.meshes.new(name + "Me");
  me.from_pydata(
    [[-1,-1,-1],[1,-1,-1],[1,1,-1],[-1,1,-1],[-1,-1,1],[1,-1,1],[1,1,1],[-1,1,1]], [],
    [[0,1,2,3],[4,7,6,5],[0,4,5,1],[1,5,6,2],[2,6,7,3],[3,7,4,0]]);
  const ob = D.objects.new(name, me);
  C.scene.collection.objects.link(ob);
  ob.location = loc;
  return ob;
}
const cubes = ["ArmL","ArmR","Body","Cube","Head","HeroBody","HeroCloth","HeroHead",
               "Hero_Jaw","Hero_Eye","OldCube","Statue","Suzanne","Terrain","Wing",
               "Ball","Paddle","Floor","Wall","Hero","Villain","Foot","Pipe","Base","Pose"];
for (let i = 0; i < cubes.length; i++) cube(cubes[i], [(i % 5) * 3, Math.floor(i / 5) * 3, 0]);
for (const name of ["CameraRig","Controls_Column","Controls_Hero","Empty"]) {
  const ob = D.objects.new(name, null);
  C.scene.collection.objects.link(ob);
}
for (const name of ["Camera","CamClose","CamWide"]) {
  const ob = D.objects.new(name, D.cameras.new(name));
  C.scene.collection.objects.link(ob);
}
C.scene.collection.objects.link(D.objects.new("Light", D.lights.new("Light", "SUN")));
C.scene.camera = D.objects.get("Camera");
const arm = D.armatures.new("RigData");
const rig = D.objects.new("Rig", arm);
C.scene.collection.objects.link(rig);
C.view_layer.objects.active = rig;
rig.select_set(true);
await bpy.ops.object.mode_set({mode: "EDIT"}, {object: rig});
const bone = arm.edit_bones.new("root");
bone.head = [0, 0, 0];
bone.tail = [0, 0, 1];
await bpy.ops.object.mode_set({mode: "OBJECT"}, {object: rig});
for (const name of ["BrushedCopper","RoughStone","SurfaceMat","Eyes","Mat"]) D.materials.new(name);
return "built";
"#;

fn build_fixture(
    engine: &mut NativeEngine,
    state: &mut SessionState,
    cfg: &mut BaConfig,
    handlers: &HandlerRegistry,
    specs: &SpecRegistry,
) {
    reset_scene(engine);
    let _ = handlers.dispatch(
        "script.run",
        &json!({"code": FIXTURE}),
        engine,
        state,
        cfg,
        specs,
    );
}

/// Problems of `result` against the command's result_schema, then of its MCP
/// structuredContent against the projected outputSchema.
fn schema_errors(spec: &CommandSpec, result: &Value) -> Vec<String> {
    let mut errs = ba_spec::validator::validate_params(result, &spec.result_schema);
    let structured = ba_mcp::result::tool_result(spec, result)["structuredContent"].clone();
    errs.extend(
        ba_spec::validator::validate_params(&structured, &ba_mcp::tools::output_schema(spec))
            .into_iter()
            .map(|err| format!("MCP outputSchema: {err}")),
    );
    errs
}

/// Run one example. Returns the result on success or a short error description.
fn run_example(
    spec: &CommandSpec,
    params: &Value,
    engine: &mut NativeEngine,
    state: &mut SessionState,
    cfg: &mut BaConfig,
    handlers: &HandlerRegistry,
    specs: &SpecRegistry,
) -> Result<Value, String> {
    handlers
        .dispatch(&spec.name, params, engine, state, cfg, specs)
        .map_err(|error| format!("{} ({:?})", error.message, error.code))
}

#[test]
fn every_safe_command_result_matches_its_result_schema() {
    if !crate::support::in_fresh_process() {
        return;
    }
    let dir = std::env::temp_dir().join(format!(
        "ba-spec-results-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    fs::create_dir_all(&dir).unwrap();
    // Never let config.set examples touch the user's real config.
    set_config_path_override(Some(dir.join("config.json")));

    let specs = SpecRegistry::load_all();
    let handlers = HandlerRegistry::new();

    // Blender can only be initialised once per process, GPU-free here.
    let mut engine = NativeEngine::init_default(false).expect("ba_init(gpu=false)");
    let mut state = SessionState::new("spec-results");
    let mut cfg = BaConfig::default();
    assert_ne!(
        cfg.gpu,
        ba_protocol::GpuMode::On,
        "results must be checked in a GPU-free session"
    );

    let mut checked = 0usize;
    let mut results = 0usize;
    let mut skipped = 0usize;
    let mut drift: BTreeMap<String, Vec<String>> = BTreeMap::new();
    let mut no_result = Vec::new();

    for spec in specs.all() {
        // Without the "script" feature script.run only reports that it is not built in.
        if SIDE_EFFECTING.contains(&spec.name.as_str())
            || (cfg!(not(feature = "script")) && spec.name == "script.run")
        {
            skipped += spec.examples.len();
            continue;
        }

        let mut command_results = 0usize;
        let mut command_errors = Vec::new();

        // First try the documented examples on a clean scene. If none produced a
        // result, retry on the demo fixture (many examples name guide objects).
        for attempt in 0..2 {
            if attempt == 0 {
                reset_scene(&mut engine);
            } else {
                if command_results > 0 {
                    break;
                }
                build_fixture(&mut engine, &mut state, &mut cfg, &handlers, &specs);
            }
            for (index, example) in spec.examples.iter().enumerate() {
                if !example_is_safe(&spec.name, &example.params) {
                    continue;
                }
                checked += 1;
                match run_example(
                    spec,
                    &example.params,
                    &mut engine,
                    &mut state,
                    &mut cfg,
                    &handlers,
                    &specs,
                ) {
                    Ok(result) => {
                        command_results += 1;
                        results += 1;
                        let errs = schema_errors(spec, &result);
                        if !errs.is_empty() {
                            drift.entry(spec.name.clone()).or_default().push(format!(
                                "example {index} {}: {}
  result: {}",
                                example.params,
                                errs.join("; "),
                                truncate(&result)
                            ));
                        }
                    }
                    Err(error) => command_errors
                        .push(format!("example {index} {}: {}", example.params, error)),
                }
            }
        }

        if command_results == 0 {
            no_result.push(format!("{}: {}", spec.name, command_errors.join(" | ")));
        }
    }

    // session.save and session.open are listed as side-effecting above, so their
    // documented examples are skipped; a harmless round trip must still produce
    // results that match the published schemas.
    let blend = dir.join("probe.blend").to_string_lossy().into_owned();
    for (cmd, params) in [
        ("session.save", json!({"path": blend})),
        ("session.open", json!({"path": blend})),
    ] {
        let spec = specs.get(cmd).expect("session spec");
        let result = handlers
            .dispatch(cmd, &params, &mut engine, &mut state, &mut cfg, &specs)
            .unwrap_or_else(|error| panic!("{cmd} failed: {} ({:?})", error.message, error.code));
        let errs = schema_errors(spec, &result);
        assert!(
            errs.is_empty(),
            "{cmd} result does not match its result_schema: {}
  result: {}",
            errs.join("; "),
            truncate(&result)
        );
        results += 1;
    }

    // Documented examples cover only some scene.inspect variants: the overview and the row
    // selections with their filters must all match on a scene with the detail each row shape
    // reports (parent, custom props, material use).
    reset_scene(&mut engine);
    handlers
        .dispatch(
            "script.run",
            &json!({"code": r#"
const body = D.objects.new("Body", D.meshes.new("BodyMe"));
body.data.from_pydata([[-1,-1,-1],[1,-1,-1],[1,1,-1],[-1,1,-1],[-1,-1,1],[1,-1,1],[1,1,1],[-1,1,1]], [],
                      [[0,1,2,3],[4,7,6,5],[0,4,5,1],[1,5,6,2],[2,6,7,3],[3,7,4,0]]);
C.scene.collection.objects.link(body);
body.data.materials.append(D.materials.new("Mat"));
const rig = D.objects.new("Rig", null);
C.scene.collection.objects.link(rig);
rig.parent = body;
const cam = D.objects.new("Camera", D.cameras.new("Camera"));
C.scene.collection.objects.link(cam);
C.scene.camera = cam;
body["label"] = "hero";
return "built";
"#}),
            &mut engine,
            &mut state,
            &mut cfg,
            &specs,
        )
        .expect("fixture");
    let spec = specs.get("scene.inspect").unwrap();
    for extra in [
        json!({}),
        json!({"detail": true}),
        json!({"include_bounds": true}),
        json!({"type_filter": "MESH"}),
        json!({"name_prefix": "R", "limit": 1}),
        json!({"limit": 0}),
    ] {
        let result = handlers
            .dispatch(
                "scene.inspect",
                &extra,
                &mut engine,
                &mut state,
                &mut cfg,
                &specs,
            )
            .unwrap_or_else(|error| panic!("scene.inspect {extra}: {}", error.message));
        let errs = schema_errors(spec, &result);
        assert!(
            errs.is_empty(),
            "scene.inspect {extra} does not match its result_schema: {}
  result: {}",
            errs.join("; "),
            truncate(&result)
        );
        results += 1;
    }

    // asset.import is listed as side-effecting because its documented example names an external
    // file. A real .glb must produce a result that matches both the published result_schema and
    // the MCP outputSchema, with the semantic fields the contract promises.
    let glb = dir.join("imported.glb");
    handlers
        .dispatch(
            "script.run",
            &json!({
                "code": r#"
const me = D.meshes.new("ImportTriMe");
me.from_pydata([[0,0,0],[1,0,0],[0,1,0]], [], [[0,1,2]]);
C.scene.collection.objects.link(D.objects.new("ImportTri", me));
await ba.asset.export({path: params.path, objects: ["ImportTri"], apply_modifiers: false});
return 1;
"#,
                "params": {"path": glb},
            }),
            &mut engine,
            &mut state,
            &mut cfg,
            &specs,
        )
        .expect("export the import fixture");

    // Exercise the file-based QA commands against real temporary inputs.
    let frame = dir.join("frame.png");
    image::RgbImage::new(4, 4).save(&frame).unwrap();
    for (cmd, params) in [
        ("image.stats", json!({"path":frame})),
        ("image.diff", json!({"a":frame,"b":frame})),
        (
            "export.glb",
            json!({"path":dir.join("qa.glb"),"objects":["ImportTri"]}),
        ),
    ] {
        let spec = specs.get(cmd).unwrap();
        let result = run_example(
            spec, &params, &mut engine, &mut state, &mut cfg, &handlers, &specs,
        )
        .unwrap();
        let errors = schema_errors(spec, &result);
        assert!(errors.is_empty(), "{cmd}: {errors:?}");
    }
    reset_scene(&mut engine);
    let spec = specs.get("asset.import").expect("asset.import spec");
    let imported = handlers
        .dispatch(
            "asset.import",
            &json!({"path": glb}),
            &mut engine,
            &mut state,
            &mut cfg,
            &specs,
        )
        .unwrap_or_else(|error| {
            panic!(
                "asset.import of {}: {} ({:?})",
                glb.display(),
                error.message,
                error.code
            )
        });
    let errs = schema_errors(spec, &imported);
    assert!(
        errs.is_empty(),
        "asset.import result does not match its result_schema: {}
  result: {}",
        errs.join("; "),
        truncate(&imported)
    );
    assert_eq!(
        imported["path"],
        json!(glb.canonicalize().unwrap().to_string_lossy())
    );
    assert!(
        imported["loaded_count"].as_u64().unwrap_or(0) >= 1,
        "{imported}"
    );
    assert!(
        imported["datablocks"]["objects"]
            .as_array()
            .is_some_and(|names| names.iter().any(|name| name.as_str() == Some("ImportTri"))),
        "{imported}"
    );
    assert_eq!(imported["libraries"], json!([]));
    assert!(imported["elapsed_ms"].as_f64().unwrap_or(-1.0) >= 0.0);
    results += 1;

    set_config_path_override(None);
    let _ = fs::remove_dir_all(&dir);

    let details: Vec<String> = drift
        .iter()
        .flat_map(|(name, rows)| rows.iter().map(move |row| format!("{name} {row}")))
        .collect();

    assert!(
        drift.is_empty(),
        "{checked} examples dispatched, {results} results validated, {skipped} side-effecting examples skipped; \
         these results do not match their result_schema: {:?}
{}",
        drift.keys().collect::<Vec<_>>(),
        details.join("
")
    );
    assert!(
        no_result.is_empty(),
        "no documented example produced a result for:
{}",
        no_result.join(
            "
"
        )
    );
}
