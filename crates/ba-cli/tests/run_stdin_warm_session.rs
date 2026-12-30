//! End-to-end CLI test for `ba run - --session <name> --preset workbench`
//! mutating an open warm session in place without resetting existing objects.

use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

fn daemon_bin(ba: &Path) -> Option<PathBuf> {
    if let Some(p) = std::env::var_os("BAKU_DAEMON_BIN").filter(|v| !v.is_empty()) {
        let pb = PathBuf::from(p);
        if pb.is_file() {
            return Some(pb);
        }
    }
    let name = format!("ba-daemon{}", std::env::consts::EXE_SUFFIX);
    let sibling = ba.parent()?.join(name);
    sibling.is_file().then_some(sibling)
}

fn has_blood() -> bool {
    let bin = std::env::var("BLOOD")
        .or_else(|_| std::env::var("BA_BLOOD_BIN"))
        .unwrap_or_else(|_| "blood".to_owned());
    Command::new(bin)
        .arg("--version")
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .is_ok_and(|s| s.success())
}

#[test]
fn ba_run_reports_a_material_over_the_cycles_closure_limit() {
    let ba = PathBuf::from(env!("CARGO_BIN_EXE_ba"));
    let Some(daemon) = daemon_bin(&ba) else {
        eprintln!("skipping: ba-daemon binary not built beside ba");
        return;
    };
    if !has_blood() || ba_core::cycles_live::discover_worker(&[]).is_err() {
        eprintln!("skipping: blood compiler or ba-cycles-worker not found");
        return;
    }
    let tmp = tempfile::tempdir().expect("tempdir");
    let rt = tmp.path().join("rt");
    let work = tmp.path().join("work");
    std::fs::create_dir_all(&rt).unwrap();
    std::fs::create_dir_all(&work).unwrap();
    std::fs::write(
        work.join("layers.blood"),
        r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    s.sky(0.8, 0.8, 0.8)?
    let g = s.graph("LayeredRust")?
    let a = g.mix_shader(0.5)?.input("closure1", g.principled()?, "BSDF")?.input("closure2", g.principled()?, "BSDF")?
    let b = g.mix_shader(0.5)?.input("closure1", a, "closure")?.input("closure2", g.principled()?, "BSDF")?
    let c = g.mix_shader(0.5)?.input("closure1", b, "closure")?.input("closure2", g.principled()?, "BSDF")?
    let d = g.mix_shader(0.5)?.input("closure1", c, "closure")?.input("closure2", g.principled()?, "BSDF")?
    let e = g.mix_shader(0.5)?.input("closure1", d, "closure")?.input("closure2", g.principled()?, "BSDF")?
    let _ = g.output("surface", e, "closure")?
    let _ = s.box("Crate", 1.0, 1.0, 1.0)?.mat(g.mat)?
    s.shot(baku.Shot {
        frame: 0u32,
        name: "Main",
        camera: baku.camera(35.0).at(0.0, -4.0, 1.0).look_at(0.0, 0.0, 0.0),
    })?
}
"#,
    )
    .unwrap();
    let out = Command::new(&ba)
        .current_dir(&work)
        .env("BAKU_RUNTIME_DIR", &rt)
        .env("BAKU_DAEMON_BIN", &daemon)
        .env("BA_OFFLINE", "1")
        .args(["run", "layers.blood", "--device", "CPU", "--size", "64x64"])
        .args(["--spp", "1", "--render", "layers.png"])
        .output()
        .expect("spawn ba run");
    assert!(
        out.status.success(),
        "{}{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    let result: serde_json::Value = serde_json::from_slice(&out.stdout).unwrap();
    let warnings = result["warnings"].as_array().expect("warnings");
    assert_eq!(warnings.len(), 1, "{warnings:?}");
    let text = warnings[0].as_str().unwrap();
    assert!(
        text.starts_with("Material 'LayeredRust'") && text.contains("72 > 64 closures"),
        "{text}"
    );
    assert!(work.join("layers.png").is_file());
}

#[test]
fn ba_run_stdin_mutates_warm_session_in_place_with_workbench() {
    let ba = PathBuf::from(env!("CARGO_BIN_EXE_ba"));
    let Some(daemon) = daemon_bin(&ba) else {
        eprintln!("skipping: ba-daemon binary not built beside ba");
        return;
    };
    if !has_blood() {
        eprintln!("skipping: blood compiler not found");
        return;
    }

    let tmp = tempfile::tempdir().expect("tempdir");
    let rt = tmp.path().join("rt");
    let work = tmp.path().join("work");
    std::fs::create_dir_all(&rt).unwrap();
    std::fs::create_dir_all(&work).unwrap();

    let session = "warm-stdin-wb";
    let build_blood = work.join("build.blood");
    std::fs::write(
        &build_blood,
        r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    s.sky(0.2, 0.2, 0.2)?
    let _ = s.box("Hero", 1.0, 1.0, 1.0)?.at(-1.2, 0.0, 0.5)?
    let _ = s.box("KeepProp", 0.6, 0.6, 0.6)?.at(1.8, 1.0, 0.3)?
    s.shot(baku.Shot {
        frame: 0u32,
        name: "Main",
        camera: baku.camera(35.0).at(0.0, -5.0, 1.8).look_at(0.0, 0.0, 0.5),
    })?
}
"#,
    )
    .unwrap();

    let block_png = work.join("block.png");
    let check_png = work.join("check.png");

    let run_build = Command::new(&ba)
        .current_dir(&work)
        .env("BAKU_RUNTIME_DIR", &rt)
        .env("BAKU_DAEMON_BIN", &daemon)
        .env("BA_OFFLINE", "1")
        .args([
            "run",
            "build.blood",
            "--session",
            session,
            "--preset",
            "workbench",
            "--device",
            "CPU",
            "--size",
            "160x120",
            "--render",
            block_png.to_str().unwrap(),
        ])
        .output()
        .expect("spawn ba run build.blood");

    let tweak = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let _ = s.object("KeepProp")?
    let _ = s.object("Hero")?.at(1.0, 0.0, 0.8)?
}
"#;
    let mut child = Command::new(&ba)
        .current_dir(&work)
        .env("BAKU_RUNTIME_DIR", &rt)
        .env("BAKU_DAEMON_BIN", &daemon)
        .env("BA_OFFLINE", "1")
        .args([
            "run",
            "-",
            "--session",
            session,
            "--preset",
            "workbench",
            "--device",
            "CPU",
            "--size",
            "160x120",
            "--render",
            check_png.to_str().unwrap(),
        ])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn ba run -");
    child
        .stdin
        .take()
        .unwrap()
        .write_all(tweak.as_bytes())
        .unwrap();
    let run_tweak = child.wait_with_output().expect("wait ba run -");

    // Always shut down the warm session before asserting.
    let shutdown = Command::new(&ba)
        .current_dir(&work)
        .env("BAKU_RUNTIME_DIR", &rt)
        .env("BAKU_DAEMON_BIN", &daemon)
        .env("BA_OFFLINE", "1")
        .args(["--session", session, "session.shutdown"])
        .output()
        .expect("shutdown session");

    assert!(
        run_build.status.success(),
        "build failed: {}{}",
        String::from_utf8_lossy(&run_build.stdout),
        String::from_utf8_lossy(&run_build.stderr)
    );
    assert!(
        run_tweak.status.success(),
        "stdin tweak failed: {}{}",
        String::from_utf8_lossy(&run_tweak.stdout),
        String::from_utf8_lossy(&run_tweak.stderr)
    );
    assert!(shutdown.status.success(), "shutdown failed: {shutdown:?}");

    let before = std::fs::read(&block_png).expect("read block.png");
    let after = std::fs::read(&check_png).expect("read check.png");
    assert!(!before.is_empty() && !after.is_empty());
    assert_ne!(before, after, "stdin edit must move Hero in the rendered workbench frame");
}
