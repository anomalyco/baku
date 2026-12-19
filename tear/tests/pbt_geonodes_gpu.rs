//! P-GN-1..P-GN-3: geometry-node GPU parity, mesh invariants and DAG validation.
//!
//! Tear's isolated workspace deliberately does not depend on `ba-geonodes-gpu`, so the
//! real crate runs in batches through the auto-discovered example:
//!
//!   cargo run -p ba-geonodes-gpu --example properties -- <mode> <seed>...
//!
//! Each property uses Tear's own generators for its seed batches and drives that example
//! from the workspace root. The example uses the CPU fallback when no hardware adapter exists.

use std::path::PathBuf;
use std::process::Command;

use tear_pbt::prelude::*;

fn workspace_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("tear lives in the repository root")
        .to_path_buf()
}

fn run_cases(mode: &str, seeds: &[u64]) {
    let cargo = std::env::var_os("CARGO").unwrap_or_else(|| "cargo".into());
    let mut command = Command::new(cargo);
    command
        .current_dir(workspace_root())
        .args([
            "run",
            "--quiet",
            "--locked",
            "-j",
            "4",
            "-p",
            "ba-geonodes-gpu",
            "--example",
            "properties",
            "--",
            mode,
        ])
        .args(seeds.iter().map(u64::to_string));
    let output = command
        .output()
        .unwrap_or_else(|error| panic!("run ba-geonodes-gpu properties example: {error}"));
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    prop_assert!(
        output.status.success(),
        "properties example failed for {mode} seeds {seeds:?}: status {}\nstdout:\n{stdout}\nstderr:\n{stderr}",
        output.status
    );
    prop_assert!(
        stdout.contains("ok"),
        "properties example did not report ok for {mode} seeds {seeds:?}\nstdout:\n{stdout}\nstderr:\n{stderr}"
    );
}

/// P-GN-1: CPU and GPU agree numerically within 1e-4 on identical topology.
#[tear_pbt::test(profile = "pr")]
fn cpu_gpu_numerical_parity() {
    let seeds_gen = r#gen::vec(r#gen::u64_range(1..=0x7FFF_FFFF_FFFF_FFFF), 25..=25);
    property(seeds_gen, |_, seeds| run_cases("parity", &seeds))
        .property_id("P-GN-1")
        .title("CPU and GPU geometry stacks match within 1e-4 on identical topology")
        .runs(4)
        .seed(0xBA_6E01)
        .failure_dir("none")
        .slow_case_ms(Some(180_000))
        .total_generation_timeout_ms(Some(360_000))
        .suppress_health_check(HealthCheck::TooSlow)
        .check();
}

/// P-GN-2: Subsurf, Solidify, Mirror and merge preserve valid closed meshes and monotonicity.
#[tear_pbt::test(profile = "pr")]
fn manifold_and_merge_properties() {
    let seeds_gen = r#gen::vec(r#gen::u64_range(1..=0x7FFF_FFFF_FFFF_FFFF), 25..=25);
    property(seeds_gen, |_, seeds| run_cases("manifold", &seeds))
        .property_id("P-GN-2")
        .title("Closed manifold topology, finite winding and monotone vertex merge")
        .runs(4)
        .seed(0xBA_6E02)
        .failure_dir("none")
        .slow_case_ms(Some(180_000))
        .total_generation_timeout_ms(Some(360_000))
        .suppress_health_check(HealthCheck::TooSlow)
        .check();
}

/// P-GN-3: Scatter seeds are deterministic and cyclic or invalid DAGs are rejected.
#[tear_pbt::test(profile = "pr")]
fn seed_determinism_and_dag_rejection() {
    let seeds_gen = r#gen::vec(r#gen::u64_range(1..=0x7FFF_FFFF_FFFF_FFFF), 25..=25);
    property(seeds_gen, |_, seeds| run_cases("dag", &seeds))
        .property_id("P-GN-3")
        .title("Seeded scatter repeats bit-identically and invalid DAGs fail closed")
        .runs(4)
        .seed(0xBA_6E03)
        .failure_dir("none")
        .slow_case_ms(Some(180_000))
        .total_generation_timeout_ms(Some(360_000))
        .suppress_health_check(HealthCheck::TooSlow)
        .check();
}
