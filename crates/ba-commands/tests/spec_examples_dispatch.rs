//! Generic spec-example contract test: run every documented command example that
//! is GPU-free and side-effect-free through the real handler registry and assert
//! that none is rejected as invalid params (VALIDATION_ERROR).
//!
//! A documented example must always be accepted by the product, not just validate
//! against its own schema.

use ba_commands::handlers::config::set_config_path_override;
use ba_commands::{HandlerRegistry, SessionState};
use ba_protocol::{BaConfig, ErrorCode};
use ba_spec::SpecRegistry;
use crate::support::NativeEngine;
use serde_json::{Value, json};
use std::fs;

/// Commands whose examples need the GPU, external files, addon installation,
/// spawned workers, the job queue, arbitrary Python/operators or snapshot storage.
/// Everything else mutates only the in-process scene or the temp config file.
const SIDE_EFFECTING: &[&str] = &[
    "asset.catalog",
    "asset.export",
    "asset.import",
    "asset.library",
    "asset.load",
    "bake.physics",
    "rigid.solve",
    "snow.solve",
    "bake.maps",
    "bake.cycles",
    "bake.snow",
    "mesh.remesh",
    "mesh.boolean",
    "image.save",
    "image.stats",
    "image.diff",
    "image.resize",
    "export.glb",
    "job.cancel",
    "job.list",
    "job.status",
    "job.wait",
    "render.contact_sheet",
    "render.frame",
    "render.sequence",
    "program.run",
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

#[test]
fn documented_examples_are_not_rejected_as_invalid_params() {
    if !crate::support::in_fresh_process() {
        return;
    }
    let dir = std::env::temp_dir().join(format!(
        "ba-spec-examples-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    fs::create_dir_all(&dir).unwrap();
    // Never let config.set/config.reset examples touch the user's real config.
    set_config_path_override(Some(dir.join("config.json")));

    let specs = SpecRegistry::load_all();
    let handlers = HandlerRegistry::new();

    // Blender can only be initialised once per process, GPU-free here.
    let mut engine = NativeEngine::init_default(false).expect("ba_init(gpu=false)");
    engine.file_reset(160, 90, 2, 24).expect("file_reset");
    let mut state = SessionState::new("spec-examples");
    let mut cfg = BaConfig::default();
    assert_ne!(
        cfg.gpu,
        ba_protocol::GpuMode::On,
        "examples must run in a GPU-free session"
    );

    // Run the texture examples with real files rather than excluding the
    // entire command family because the guide's assets are not installed.
    let photo = dir.join("photo.png");
    image::RgbImage::from_pixel(512, 512, image::Rgb([120, 70, 30]))
        .save(&photo)
        .unwrap();
    let mesh = dir.join("mesh.json");
    fs::write(&mesh,json!({"positions":[[-1,-1,0],[1,-1,0],[0,1,0]],"uvs":[[0,0],[1,0],[0.5,1]],"triangles":[[0,1,2]]}).to_string()).unwrap();
    let views = dir.join("cameras.json");
    fs::write(
        &views,
        json!([{"image":"photo.png","eye":[0,0,2],"target":[0,0,0],"up":[0,1,0],"ortho_width":2}])
            .to_string(),
    )
    .unwrap();
    let mut checked = 0usize;
    let mut skipped = 0usize;
    let mut failures = Vec::new();
    for spec in specs.all() {
        for (index, example) in spec.examples.iter().enumerate() {
            if !example_is_safe(&spec.name, &example.params) {
                skipped += 1;
                continue;
            }
            checked += 1;
            // The spatial examples require named meshes even to validate.
            if matches!(
                spec.name.as_str(),
                "spatial.clearance" | "spatial.section" | "mesh.compare" | "mesh.evaluate"
            ) {
                let verts: [f32; 24] = [
                    -1.0, -1.0, -1.0, 1.0, -1.0, -1.0, 1.0, 1.0, -1.0, -1.0, 1.0, -1.0,
                    -1.0, -1.0, 1.0, 1.0, -1.0, 1.0, 1.0, 1.0, 1.0, -1.0, 1.0, 1.0,
                ];
                let faces: [i32; 24] = [
                    0, 3, 2, 1, 4, 5, 6, 7, 0, 1, 5, 4,
                    1, 2, 6, 5, 2, 3, 7, 6, 3, 0, 4, 7,
                ];
                for name in ["Floor", "Foot", "Pipe", "Base", "Pose", "Cube"] {
                    if engine.find(ba_core::dom::Kind::Object, name).is_err() {
                        engine
                            .mesh_upload(name, &verts, &faces, &[4; 6], false)
                            .expect("spatial example mesh");
                    }
                }
            }
            if spec.category == "texture" {
                let mut p = example.params.clone();
                p["out"] = json!(dir.join(&spec.name));
                if spec.name == "texture.project" {
                    p["mesh"] = json!(mesh);
                    p["views"] = json!(views);
                    p["size"] = json!(512);
                    p.as_object_mut().unwrap().remove("material");
                } else {
                    p["image"] = json!(photo);
                    if spec.name == "texture.extract" {
                        p["size"] = json!(32);
                    }
                }
                let out = handlers
                    .dispatch(&spec.name, &p, &mut engine, &mut state, &mut cfg, &specs)
                    .unwrap();
                assert!(!out["files"].as_array().unwrap().is_empty());
                continue;
            }
            let mut params = example.params.clone();
            if spec.name == "program.run" && params["post"]["preview"]["reference"] == "//target.png"
            {
                params["root"] = json!(dir);
                params["post"]["preview"]["reference"] = json!(photo);
                params["post"]["save"] = json!(dir.join("take01.blend"));
            }
            if let Err(error) =
                handlers.dispatch(&spec.name, &params, &mut engine, &mut state, &mut cfg, &specs)
                && error.code == ErrorCode::ValidationError
            {
                failures.push(format!(
                    "{} example {index} {}: {}",
                    spec.name, example.params, error.message
                ));
            }
        }
    }

    // asset.import is listed as side-effecting because its documented example names an external
    // file; a real glTF scene must still be accepted and answer with the full loaded contract,
    // not just the schema. Build a triangle, export it to a temporary .glb, import it back.
    let glb = dir.join("imported.glb");
    engine
        .mesh_upload(
            "ImportTri",
            &[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0],
            &[0, 1, 2],
            &[3],
            false,
        )
        .expect("upload ImportTri");
    handlers
        .dispatch(
            "asset.export",
            &json!({"path": glb, "objects": ["ImportTri"], "apply_modifiers": false}),
            &mut engine,
            &mut state,
            &mut cfg,
            &specs,
        )
        .expect("export the import fixture");
    engine.file_reset(160, 90, 2, 24).expect("file_reset");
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
    let spec = specs.get("asset.import").expect("asset.import spec");
    let errors = ba_spec::validate_params(&imported, &spec.result_schema);
    assert!(
        errors.is_empty(),
        "asset.import result does not match its result_schema: {errors:?}\n{imported}"
    );
    assert_eq!(
        imported["path"],
        json!(glb.canonicalize().unwrap().to_string_lossy()),
        "asset.import reports the absolute file it read"
    );
    assert!(
        imported["loaded_count"].as_u64().unwrap_or(0) >= 1,
        "asset.import loaded nothing: {imported}"
    );
    let objects = imported["datablocks"]["objects"]
        .as_array()
        .cloned()
        .unwrap_or_default();
    assert!(
        objects
            .iter()
            .any(|name| name.as_str() == Some("ImportTri")),
        "asset.import datablocks must name the imported object: {imported}"
    );
    assert_eq!(
        imported["libraries"],
        json!([]),
        "a .glb import links no .blend library: {imported}"
    );
    assert!(
        imported["shadowed"].is_array(),
        "asset.import reports shadowed names as an array: {imported}"
    );
    assert!(
        imported["elapsed_ms"].as_f64().unwrap_or(-1.0) >= 0.0,
        "asset.import times the import: {imported}"
    );

    set_config_path_override(None);
    let _ = fs::remove_dir_all(&dir);

    assert!(
        failures.is_empty(),
        "{checked} documented examples dispatched, {skipped} side-effecting examples skipped; \
         {} were rejected as invalid params:\n{}",
        failures.len(),
        failures.join("\n")
    );
}
