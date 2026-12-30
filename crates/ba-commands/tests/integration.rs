//! Consolidated integration test binary for `ba-commands`.
//!
//! Combining all integration test modules into a single test crate avoids linking many
//! separate executables. Tests that mutate process-wide env/cwd or once-per-process globals
//! isolate themselves via `support::in_fresh_process` under `cargo test` (and run inline
//! under `cargo nextest`).

mod support;

#[path = "config_isolation.rs"]
mod config_isolation;
#[path = "export_format.rs"]
mod export_format;
#[path = "farm_snow_and_engine.rs"]
mod farm_snow_and_engine;
#[path = "gltf_publish_rollback.rs"]
mod gltf_publish_rollback;
#[path = "recipe_producer.rs"]
mod recipe_producer;
#[path = "render_console_capture.rs"]
mod render_console_capture;
#[path = "render_degraded_warnings.rs"]
mod render_degraded_warnings;
#[path = "render_wireframe_gpu.rs"]
mod render_wireframe_gpu;
#[path = "rs11_render_fast.rs"]
mod rs11_render_fast;
#[path = "rs13_oracle_python.rs"]
mod rs13_oracle_python;
#[path = "scratch_owner.rs"]
mod scratch_owner;
#[path = "sequence_influence.rs"]
mod sequence_influence;
#[path = "shader_limits.rs"]
mod shader_limits;
#[path = "skeleton_in_process.rs"]
mod skeleton_in_process;
#[path = "spatial_lasso.rs"]
mod spatial_lasso;
#[path = "spec_contract.rs"]
mod spec_contract;
#[path = "spec_examples_dispatch.rs"]
mod spec_examples_dispatch;
#[path = "spec_params_read.rs"]
mod spec_params_read;
#[path = "tilde_expansion.rs"]
mod tilde_expansion;
#[path = "verified_sequence.rs"]
mod verified_sequence;

#[test]
fn all_test_files_are_registered_in_integration_rs() {
    let manifest_dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
    let tests_dir = manifest_dir.join("tests");
    let integration_src = std::fs::read_to_string(tests_dir.join("integration.rs"))
        .expect("read tests/integration.rs");
    let mut unregistered = Vec::new();
    for entry in std::fs::read_dir(&tests_dir).expect("read tests/") {
        let path = entry.expect("dir entry").path();
        if path.extension().and_then(|e| e.to_str()) != Some("rs") {
            continue;
        }
        let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
            continue;
        };
        // tier1_pbt.rs depends on tear_pbt and runs in the tear workspace.
        if matches!(name, "integration.rs" | "tier1_pbt.rs") {
            continue;
        }
        let needle = format!("#[path = \"{name}\"]");
        if !integration_src.contains(&needle) {
            unregistered.push(name.to_string());
        }
    }
    unregistered.sort();
    assert!(
        unregistered.is_empty(),
        "Unregistered integration test file(s) in crates/ba-commands/tests/: {:?}. \
         autotests = false is enabled to keep a single test binary (~130 MiB instead of ~19 GiB); \
         register each new file in crates/ba-commands/tests/integration.rs via `#[path = \"<file>.rs\"] mod <name>;` \
         (and guard process-global mutating tests with `if !crate::support::in_fresh_process() {{ return; }}`).",
        unregistered
    );
}
