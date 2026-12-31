//! P-CM: a real, isolated out-of-process quick run.
//! Build ba-chaos, ba-cli and ba-daemon first; set BA_CHAOS_BIN and PATH
//! for a non-default target directory. No cloud credentials or GPU required.
use anyhow::{Context, Result, ensure};
use serde_json::Value;
use std::{
    fs,
    path::PathBuf,
    process::Command,
    sync::OnceLock,
};

fn binary() -> PathBuf {
    std::env::var_os("BA_CHAOS_BIN")
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                .join("../target/debug")
                .join(format!("ba-chaos{}", std::env::consts::EXE_SUFFIX))
        })
}

struct Quick {
    _temp: tempfile::TempDir,
    root: PathBuf,
    report: Value,
}

fn quick() -> Result<&'static Quick> {
    static RUN: OnceLock<Result<Quick, String>> = OnceLock::new();
    RUN.get_or_init(|| {
        (|| -> Result<Quick> {
            let dir = tempfile::tempdir()?;
            let exe = binary()
                .canonicalize()
                .context("build ba-chaos or set BA_CHAOS_BIN")?;
            let output = Command::new(&exe)
                .args(["--local-only", "--profile", "quick"])
                .current_dir(dir.path())
                .output()?;
            ensure!(
                output.status.success(),
                "quick failed: {}",
                String::from_utf8_lossy(&output.stderr)
            );
            let root = fs::read_dir(dir.path().join("ba-chaos-out"))?
                .next()
                .context("missing run")??
                .path();
            let report = serde_json::from_slice(&fs::read(root.join("report.json"))?)?;
            ensure!(root.join("report.md").is_file(), "no Markdown report");
            Ok(Quick {
                _temp: dir,
                root,
                report,
            })
        })()
        .map_err(|e| format!("{e:#}"))
    })
    .as_ref()
    .map_err(|e| anyhow::anyhow!("{e}"))
}
fn check<'a>(run: &'a Quick, prefix: &str) -> Result<&'a Value> {
    let row = run.report["checks"]
        .as_array()
        .context("checks")?
        .iter()
        .find(|r| {
            r["scenario"]
                .as_str()
                .is_some_and(|id| id.starts_with(prefix))
        })
        .context("scenario absent")?;
    ensure!(row["status"] == "pass", "{row}");
    Ok(&row["measurements"])
}

#[test]
fn p_cm_2_first_complete_has_decodable_published_files() -> Result<()> {
    let run = quick()?;
    // The controller collects these hashes on the first Complete packet,
    // before waiting for CLI exit. Re-read independently after teardown.
    let m = check(run, "F10-")?;
    let frames = m["sha256"].as_array().context("completion hashes")?;
    assert!(frames.len() >= 4);
    for (i, digest) in frames.iter().enumerate() {
        let file = run
            .root
            .join("endurance-synthetic-local")
            .join(format!("frame_{:04}.png", i + 1));
        let bytes = fs::read(file)?;
        let png = image::load_from_memory_with_format(&bytes, image::ImageFormat::Png)?;
        assert_eq!(png.width(), m["width"]);
        assert_eq!(png.height(), m["height"]);
        use sha2::{Digest, Sha256};
        assert_eq!(*digest, format!("{:x}", Sha256::digest(bytes)));
    }
    Ok(())
}

#[test]
fn p_cm_5_configuration_quick_execution_and_teardown() -> Result<()> {
    let exe = binary();
    let template = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../crates/ba-chaos/examples/local-only.toml");
    let dir = tempfile::tempdir()?;
    let validate = |path: &std::path::Path| {
        Command::new(&exe)
            .arg("--config")
            .arg(path)
            .arg("--validate")
            .output()
    };
    assert!(validate(&template)?.status.success());
    let bad = dir.path().join("bad.toml");
    fs::write(
        &bad,
        fs::read_to_string(template)?.replace("transport = \"local\"", "transport = \"ssh\""),
    )?;
    assert!(!validate(&bad)?.status.success());
    let proof = check(quick()?, "F11")?;
    assert_eq!(proof["home_stopped"], true);
    assert_eq!(proof["workers_released"], 1);
    Ok(())
}
