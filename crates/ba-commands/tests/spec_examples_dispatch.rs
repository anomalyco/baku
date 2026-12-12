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
use blender_sys::BlenderEngine;
use serde_json::Value;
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
    "job.cancel",
    "job.list",
    "job.status",
    "job.wait",
    "render.contact_sheet",
    "render.frame",
    "render.sequence",
    "session.open",
    "session.save",
    "session.shutdown",
    "snapshot.diff",
    "snapshot.restore",
    "snapshot.save",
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
    let engine = BlenderEngine::init_default(false).expect("ba_init(gpu=false)");
    engine.file_reset(160, 90, 2, 24).expect("file_reset");
    let mut state = SessionState::new("spec-examples");
    let mut cfg = BaConfig::default();
    assert_ne!(
        cfg.gpu,
        ba_protocol::GpuMode::On,
        "examples must run in a GPU-free session"
    );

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
            if let Err(error) = handlers.dispatch(
                &spec.name,
                &example.params,
                &engine,
                &mut state,
                &mut cfg,
                &specs,
            ) && error.code == ErrorCode::ValidationError
            {
                failures.push(format!(
                    "{} example {index} {}: {}",
                    spec.name, example.params, error.message
                ));
            }
        }
    }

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
