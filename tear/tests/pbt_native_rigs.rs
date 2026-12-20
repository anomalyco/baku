//! Tear uses an isolated workspace. Run each shrinkable seed batch through
//! the real native crates, without linking the oracle executable to Blender.
use std::{path::Path, process::Command};
use tear_pbt::prelude::*;

fn batch(id: &'static str, title: &'static str, mode: &'static str, seed: u64) {
    let cases = r#gen::vec(r#gen::u64_range(1..=u64::MAX), 25..=25);
    property(cases, |_, seeds| {
        let result = Command::new(env!("CARGO"))
            .current_dir(Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap())
            .args([
                "run",
                "--locked",
                "--quiet",
                "-j",
                "4",
                "-p",
                "ba-geonodes-gpu",
                "--example",
                "rig_properties",
                "--",
                mode,
            ])
            .args(seeds.iter().map(u64::to_string))
            .output()
            .expect("start rig properties");
        let stdout = String::from_utf8_lossy(&result.stdout);
        let stderr = String::from_utf8_lossy(&result.stderr);
        if mode == "parity" && result.status.success() && stdout.starts_with("skip parity:") {
            eprintln!("{stdout}");
            return;
        }
        let prefix = format!("ok {mode}:");
        prop_assert!(
            result.status.success() && stdout.starts_with(prefix.as_str()),
            "{id} seeds {seeds:?}: {stdout}\n{stderr}"
        );
    })
    .property_id(id)
    .title(title)
    .runs(4)
    .max_shrink_trials(12)
    .seed(seed)
    .failure_dir("none")
    .slow_case_ms(Some(180_000))
    .total_generation_timeout_ms(Some(360_000))
    .suppress_health_check(HealthCheck::TooSlow)
    .check();
}

#[tear_pbt::test(profile = "pr")]
fn monotone_bezier_and_endpoints() {
    batch(
        "P-AN-1",
        "Monotone Bezier curves preserve keys and endpoints",
        "curve",
        0xBA_0A_01,
    );
}

#[tear_pbt::test(profile = "pr")]
fn constraint_invariance_and_pole_safe_ik() {
    batch(
        "P-AN-2",
        "Constraint invariants and pole-safe IK",
        "pose",
        0xBA_0A_02,
    );
}

#[tear_pbt::test(profile = "pr")]
fn gpu_cpu_shaped_mesh_parity() {
    batch(
        "P-AN-3",
        "Shaped LBS and DQS match the CPU within 1e-5",
        "parity",
        0xBA_0A_03,
    );
}

#[tear_pbt::test(profile = "pr")]
fn malformed_inputs_are_rejected() {
    batch(
        "P-AN-4",
        "Malformed curves, constraints, rigs and overrides fail closed",
        "malformed",
        0xBA_0A_04,
    );
}
