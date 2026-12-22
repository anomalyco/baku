//! Keep Tear's isolated workspace and the codec's dependency graph independent.
//! Launch the real integration test executable once per shrinkable input. A
//! panic, abort or failed oracle in the child fails that exact property case.
use std::{path::PathBuf, process::Command, sync::OnceLock};
use tear_pbt::prelude::*;

fn run(case: &str, seed: u32) -> bool {
    static EXE: OnceLock<PathBuf> = OnceLock::new();
    let exe = EXE.get_or_init(|| {
        let out = Command::new(env!("CARGO"))
            .current_dir(concat!(env!("CARGO_MANIFEST_DIR"), "/.."))
            .args([
                "test",
                "--locked",
                "--release",
                "-p",
                "ba-blend",
                "--test",
                "properties",
                "--no-run",
                "--message-format=json-render-diagnostics",
            ])
            .stderr(std::process::Stdio::inherit())
            .output()
            .expect("build ba-blend oracle");
        assert!(out.status.success());
        out.stdout
            .split(|&b| b == b'\n')
            .find_map(|line| {
                let msg: serde_json::Value = serde_json::from_slice(line).ok()?;
                (msg["target"]["name"] == "properties")
                    .then(|| msg["executable"].as_str().map(PathBuf::from))?
            })
            .expect("ba-blend properties executable")
    });
    static BA: OnceLock<PathBuf> = OnceLock::new();
    let ba = BA.get_or_init(|| {
        if let Some(p) = std::env::var_os("BA_BLEND_ORACLE") {
            return PathBuf::from(p);
        }
        let root = PathBuf::from(concat!(env!("CARGO_MANIFEST_DIR"), "/.."));
        let suffix = std::env::consts::EXE_SUFFIX;
        for sub in ["target/release", "target/debug"] {
            let cand = root.join(sub).join(format!("ba{suffix}"));
            if cand.is_file() {
                return cand;
            }
        }
        let status = Command::new(env!("CARGO"))
            .current_dir(&root)
            .args(["build", "--locked", "-p", "ba-cli"])
            .status()
            .expect("build ba-cli for blend oracle");
        assert!(status.success());
        root.join("target/debug").join(format!("ba{suffix}"))
    });
    let out = Command::new(exe)
        .args(["--exact", case, "--include-ignored"])
        .env("BLEND_CASE", seed.to_string())
        .env("BA_BLEND_ORACLE", ba)
        .output()
        .expect("run codec property");
    if !out.status.success() {
        eprintln!(
            "case {seed}: {}{}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
    }
    out.status.success() && String::from_utf8_lossy(&out.stdout).contains("1 passed")
}

/// P-BL-1: corrupt container and SDNA boundaries, lengths and counts.
#[tear_pbt::test]
fn malformed() {
    property(r#gen::u32_range(0..=u32::MAX), |_, seed| {
        prop_assert!(run("malformed", seed));
    })
    .property_id("P-BL-1")
    .seed(0xBA_4A_01)
    .check();
}

/// P-BL-2: deterministic structural and opaque byte preservation.
#[tear_pbt::test]
fn preservation() {
    property(r#gen::u32_range(0..=u32::MAX), |_, seed| {
        prop_assert!(run("preservation", seed));
    })
    .property_id("P-BL-2")
    .seed(0xBA_4A_02)
    .check();
}

/// P-BL-3: Blender itself opens, queries, renders, saves and reopens each case.
#[tear_pbt::test]
fn blender() {
    property(r#gen::u32_range(0..=u32::MAX), |_, seed| {
        prop_assert!(run("blender", seed));
    })
    .property_id("P-BL-3")
    .seed(0xBA_4A_03)
    .runs(3)
    .check();
}
