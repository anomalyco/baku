//! Use the isolated codec integration binaries, like `pbt_blend_codec`.
//! Each shrink reruns the exact oracle with a smaller input seed.
use std::{collections::HashMap, path::PathBuf, process::Command, sync::OnceLock};
use tear_pbt::prelude::*;

fn oracle(target: &str) -> &'static PathBuf {
    static EXES: OnceLock<HashMap<String, PathBuf>> = OnceLock::new();
    let exes = EXES.get_or_init(|| {
        let mut cmd = Command::new(env!("CARGO"));
        cmd.current_dir(concat!(env!("CARGO_MANIFEST_DIR"), "/.."))
            .args([
                "test",
                "--locked",
                "--release",
                "-j4",
                "-p",
                "ba-blend",
                "--no-run",
                "--message-format=json-render-diagnostics",
            ]);
        for name in ["sdna", "polygon", "glb", "shading", "stress"] {
            cmd.arg("--test").arg(format!("parity_{name}"));
        }
        let out = cmd
            .stderr(std::process::Stdio::inherit())
            .output()
            .expect("build ba-blend oracles");
        assert!(out.status.success());
        out.stdout
            .split(|&b| b == b'\n')
            .filter_map(|line| {
                let msg: serde_json::Value = serde_json::from_slice(line).ok()?;
                let name = msg["target"]["name"].as_str()?.strip_prefix("parity_")?;
                Some((name.to_owned(), PathBuf::from(msg["executable"].as_str()?)))
            })
            .collect()
    });
    &exes[target]
}

fn run(target: &str, test: &str, seed: u32) -> bool {
    let out = Command::new(oracle(target))
        .args(["--exact", test])
        .env("BLEND_CASE", seed.to_string())
        .output()
        .expect("start ba-blend oracle");
    let log = String::from_utf8_lossy(&out.stdout);
    if out.status.success() && log.contains("1 passed") {
        return true;
    }
    eprintln!(
        "BLEND_CASE={seed} parity_{target} {test}: {log}{}",
        String::from_utf8_lossy(&out.stderr)
    );
    false
}

fn check(id: &'static str, target: &'static str, test: &'static str, seed: u64) {
    oracle(target);
    property(r#gen::u32_range(0..=u32::MAX), |_, input| {
        prop_assert!(run(target, test, input));
    })
    .property_id(id)
    .runs(1024)
    .seed(seed)
    .check();
}

#[tear_pbt::test]
fn legacy_and_modern() {
    check("P-PB-1", "sdna", "layouts", 0xBA_50_01);
}

#[tear_pbt::test]
fn polygon_conservation() {
    check("P-PB-2", "polygon", "polygons", 0xBA_50_02);
}

#[tear_pbt::test]
fn material_winding() {
    check("P-PB-3", "glb", "materials", 0xBA_50_03);
}

#[tear_pbt::test]
fn glb_roundtrip() {
    check("P-PB-4", "glb", "roundtrip", 0xBA_50_04);
}

#[tear_pbt::test]
fn shading_parameters() {
    check("P-PB-5", "shading", "shading", 0xBA_50_05);
}

#[tear_pbt::test]
fn mesh_scaling() {
    assert!(run("stress", "large_mesh", 42));
    check("P-PB-6", "stress", "stress", 0xBA_50_06);
}
