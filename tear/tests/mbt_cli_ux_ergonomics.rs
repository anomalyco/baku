//! End-to-end Tear coverage for CLI & core UX ergonomics (eval items #4–#10).
//!
//! Runs against whichever `ba` + `ba-daemon` pair is pointed to by `BA_BIN` and
//! `BAKU_DAEMON_BIN` (defaulting to `target/{debug,release}`), so the exact same
//! suite verifies both the Rust CLI/daemon and the rebuilt pure-Blood
//! `dist/blood-host/bin/{ba,ba-daemon}`.

use std::{
    env, fs,
    path::{Path, PathBuf},
    process::{Command, Output},
};

use image::{Rgb, RgbImage};
use serde_json::Value;

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("tear lives directly under repo root")
        .to_path_buf()
}

fn find_bin(env_key: &str, name: &str) -> PathBuf {
    if let Some(raw) = env::var_os(env_key).filter(|v| !v.is_empty()) {
        let p = PathBuf::from(&raw);
        assert!(p.is_file(), "{env_key} points to missing file: {}", p.display());
        return fs::canonicalize(&p).unwrap_or(p);
    }
    let exe = format!("{name}{}", env::consts::EXE_SUFFIX);
    let root = repo_root();
    let mut dirs = Vec::new();
    if let Some(td) = env::var_os("CARGO_TARGET_DIR").filter(|v| !v.is_empty()) {
        let td = PathBuf::from(td);
        dirs.push(td.join("debug"));
        dirs.push(td.join("release"));
    }
    dirs.push(root.join("target/debug"));
    dirs.push(root.join("target/release"));
    for d in dirs {
        let cand = d.join(&exe);
        if cand.is_file() {
            return fs::canonicalize(&cand).unwrap_or(cand);
        }
    }
    panic!("could not locate '{name}' binary (set {env_key})");
}

fn find_edit_lib_dir() -> Option<PathBuf> {
    if let Some(raw) = env::var_os("BAKU_EDIT_LIB_DIR").filter(|v| !v.is_empty()) {
        let p = PathBuf::from(raw);
        if p.is_dir() {
            return Some(p);
        }
    }
    let home = env::var_os("HOME").or_else(|| env::var_os("USERPROFILE"))?;
    let cand = PathBuf::from(home).join(".local/share/baku/current/lib/edit");
    cand.is_dir().then_some(cand)
}

fn run_ba(ba: &Path, daemon: &Path, rt: &Path, cwd: &Path, args: &[&str]) -> Output {
    let sdk = repo_root().join("bindings/blood");
    let mut cmd = Command::new(ba);
    cmd.current_dir(cwd)
        .args(args)
        .env("BAKU_RUNTIME_DIR", rt)
        .env("BAKU_DAEMON_BIN", daemon)
        .env("BAKU_BLOOD_SDK", &sdk)
        .env("BA_OFFLINE", "1")
        .env("BAKU_GPU", "0")
        .env_remove("BAKU_SESSION")
        .env_remove("BAKU_SOCKET")
        .env_remove("BLOOD_CACHE_DIR");
    if let Some(lib_dir) = ba.parent().and_then(Path::parent).map(|p| p.join("lib"))
        && (lib_dir.join("libba_ffi.so").is_file() || lib_dir.join("libba_ffi.dylib").is_file())
    {
        cmd.env("BAKU_LIB_DIR", &lib_dir);
        let ld = match env::var("LD_LIBRARY_PATH") {
            Ok(prev) if !prev.is_empty() => format!("{}:{prev}", lib_dir.display()),
            _ => lib_dir.display().to_string(),
        };
        cmd.env("LD_LIBRARY_PATH", ld);
    }
    if let Some(edit_dir) = find_edit_lib_dir() {
        cmd.env("BAKU_EDIT_LIB_DIR", edit_dir);
    }
    cmd.output().expect("spawn ba")
}

fn parse_json_output(out: &Output) -> Value {
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    serde_json::from_str(stdout.trim())
        .or_else(|_| serde_json::from_str(stderr.trim()))
        .unwrap_or_else(|e| panic!("expected JSON output ({e}); stdout={stdout:?} stderr={stderr:?}"))
}

fn write_wav_silence(path: &Path, samples: u32) {
    let sample_rate: u32 = 48_000;
    let channels: u16 = 1;
    let bits: u16 = 16;
    let data_bytes = samples * u32::from(channels) * u32::from(bits / 8);
    let mut buf = Vec::with_capacity(44 + data_bytes as usize);
    buf.extend_from_slice(b"RIFF");
    buf.extend_from_slice(&(36 + data_bytes).to_le_bytes());
    buf.extend_from_slice(b"WAVEfmt ");
    buf.extend_from_slice(&16u32.to_le_bytes());
    buf.extend_from_slice(&1u16.to_le_bytes());
    buf.extend_from_slice(&channels.to_le_bytes());
    buf.extend_from_slice(&sample_rate.to_le_bytes());
    buf.extend_from_slice(&(sample_rate * 2).to_le_bytes());
    buf.extend_from_slice(&2u16.to_le_bytes());
    buf.extend_from_slice(&bits.to_le_bytes());
    buf.extend_from_slice(b"data");
    buf.extend_from_slice(&data_bytes.to_le_bytes());
    buf.resize(44 + data_bytes as usize, 0);
    fs::write(path, buf).expect("write wav");
}

#[test]
fn ux4_readonly_session_queries_never_spawn_default_daemon() {
    let ba = find_bin("BA_BIN", "ba");
    let daemon = find_bin("BAKU_DAEMON_BIN", "ba-daemon");
    let rt = tempfile::tempdir().unwrap();
    let cwd = tempfile::tempdir().unwrap();

    // session.list on empty runtime dir returns empty and spawns nothing.
    let list = run_ba(&ba, &daemon, rt.path(), cwd.path(), &["session.list"]);
    assert!(list.status.success(), "{}", String::from_utf8_lossy(&list.stderr));
    let list_v = parse_json_output(&list);
    assert_eq!(list_v["sessions"], serde_json::json!([]));

    // session.info and bare `ba status` must return NOT_FOUND (running: false), never spawn.
    for args in [&["session.info"][..], &["status"][..], &["--session", "missing", "session.info"][..]] {
        let out = run_ba(&ba, &daemon, rt.path(), cwd.path(), args);
        assert!(!out.status.success(), "{args:?} unexpectedly succeeded");
        let v = parse_json_output(&out);
        assert_eq!(v["error"]["code"], "NOT_FOUND", "{args:?}: {v}");
        assert_eq!(v["error"]["details"]["running"], false, "{args:?}: {v}");
    }

    assert!(!rt.path().join("sockets/default.sock").exists(), "default.sock was created!");
    assert!(!rt.path().join("sockets/missing.sock").exists(), "missing.sock was created!");
    assert!(!rt.path().join("sessions/default.json").exists(), "default.json was created!");
}

#[test]
fn ux5_edit_conform_resolves_cwd_relative_images_and_audio() {
    let Some(_edit_dir) = find_edit_lib_dir() else {
        eprintln!("skipping MP4 encode check: BAKU_EDIT_LIB_DIR / bundled edit codecs not found");
        return;
    };
    let ba = find_bin("BA_BIN", "ba");
    let daemon = find_bin("BAKU_DAEMON_BIN", "ba-daemon");
    let rt = tempfile::tempdir().unwrap();
    let cwd = tempfile::tempdir().unwrap();

    fs::create_dir(cwd.path().join("frames")).unwrap();
    for (i, shade) in [40u8, 120, 200].into_iter().enumerate() {
        RgbImage::from_pixel(64, 64, Rgb([shade, shade, shade]))
            .save(cwd.path().join(format!("frames/frame_{i:04}.png")))
            .unwrap();
    }
    write_wav_silence(&cwd.path().join("mix.wav"), 6_000);

    let out = run_ba(
        &ba,
        &daemon,
        rt.path(),
        cwd.path(),
        &[
            "edit",
            "conform",
            "--project",
            "reel",
            "--images",
            "frames/*.png",
            "--size",
            "64x64",
            "--fps",
            "24",
            "--audio",
            "mix.wav",
            "--out",
            "shot.mp4",
        ],
    );
    assert!(
        out.status.success(),
        "stdout={} stderr={}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    let mp4 = cwd.path().join("shot.mp4");
    assert!(mp4.is_file() && fs::metadata(&mp4).unwrap().len() > 0, "missing shot.mp4");

    // Missing media reports exact searched paths (both project and cwd).
    let missing = run_ba(
        &ba,
        &daemon,
        rt.path(),
        cwd.path(),
        &[
            "edit",
            "conform",
            "--project",
            "reel_missing",
            "--images",
            "no_such_dir/*.png",
        ],
    );
    assert!(!missing.status.success());
    let err = parse_json_output(&missing);
    let msg = err["error"]["message"].as_str().unwrap_or("");
    assert!(
        msg.contains("reel_missing/no_such_dir") && msg.contains("no_such_dir"),
        "expected resolved search paths in: {msg}"
    );
}

#[test]
fn ux6_warm_session_duplicate_material_names_offender_and_reset_rebuilds_cleanly() {
    let ba = find_bin("BA_BIN", "ba");
    let daemon = find_bin("BAKU_DAEMON_BIN", "ba-daemon");
    let rt = tempfile::tempdir().unwrap();
    let cwd = tempfile::tempdir().unwrap();
    let script = cwd.path().join("scene.blood");
    fs::write(
        &script,
        r#"use baku;

pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let z = baku.arg_f32("z", 0.0)
    let clay = s.material("HeroClay", baku.pbr(0.6, 0.3, 0.2, 0.0, 0.5))?
    let _ = s.box("Crate", 1.0, 1.0, 1.0)?.at(0.0, 0.0, z)?.mat(clay)?
}
"#,
    )
    .unwrap();

    let sess = "ux6warm";
    let r1 = run_ba(&ba, &daemon, rt.path(), cwd.path(), &["run", "scene.blood", "--session", sess, "--", "z=0.0"]);
    assert!(r1.status.success(), "r1 failed: {} {}", String::from_utf8_lossy(&r1.stdout), String::from_utf8_lossy(&r1.stderr));

    // Re-running without --reset fails explicitly (never silently duplicating Crate.001 / lights),
    // naming the exact material and providing an actionable fix_hint mentioning --reset.
    let r2 = run_ba(&ba, &daemon, rt.path(), cwd.path(), &["run", "scene.blood", "--session", sess, "--", "z=1.0"]);
    assert!(!r2.status.success(), "r2 should reject duplicate material without --reset");
    let v2 = parse_json_output(&r2);
    let msg = v2["error"]["message"].as_str().unwrap_or("");
    let hint = v2["error"]["fix_hint"].as_str().unwrap_or("");
    assert!(msg.contains("duplicate material name 'HeroClay'"), "msg={msg}");
    assert!(hint.contains("--reset") && hint.contains("find_material"), "hint={hint}");

    // Re-running WITH --reset succeeds on the same warm session with exactly 1 mesh & 1 material.
    let r3 = run_ba(&ba, &daemon, rt.path(), cwd.path(), &["run", "scene.blood", "--session", sess, "--reset", "--", "z=2.0"]);
    assert!(r3.status.success(), "r3 failed: {} {}", String::from_utf8_lossy(&r3.stdout), String::from_utf8_lossy(&r3.stderr));
    let v3 = parse_json_output(&r3);
    assert_eq!(v3["qa"]["materials"], 1, "{v3}");
    assert_eq!(v3["qa"]["meshes"], 1, "{v3}");

    // #9: verify single, comma-separated, and repeatable --objects array flags on the live session.
    let single = run_ba(&ba, &daemon, rt.path(), cwd.path(), &["--session", sess, "scene.lint", "--objects", "Crate"]);
    assert!(
        single.status.code() != Some(2),
        "single --objects failed validation: {}",
        String::from_utf8_lossy(&single.stderr)
    );
    let csv = run_ba(&ba, &daemon, rt.path(), cwd.path(), &["--session", sess, "scene.lint", "--objects", "Crate,Crate"]);
    assert!(
        csv.status.code() != Some(2),
        "csv --objects failed validation: {}",
        String::from_utf8_lossy(&csv.stderr)
    );
    let rep = run_ba(&ba, &daemon, rt.path(), cwd.path(), &["--session", sess, "scene.lint", "--objects", "Crate", "--objects", "Crate"]);
    assert!(
        rep.status.code() != Some(2),
        "repeated --objects failed validation: {}",
        String::from_utf8_lossy(&rep.stderr)
    );

    // Clean shutdown, then verify session.info does NOT resurrect the stopped session (#4).
    let shut = run_ba(&ba, &daemon, rt.path(), cwd.path(), &["--session", sess, "session.shutdown"]);
    assert!(shut.status.success(), "{}", String::from_utf8_lossy(&shut.stderr));
    let after = run_ba(&ba, &daemon, rt.path(), cwd.path(), &["--session", sess, "session.info"]);
    assert!(!after.status.success(), "session.info resurrected stopped session!");
    let va = parse_json_output(&after);
    assert_eq!(va["error"]["code"], "NOT_FOUND", "{va}");
    assert!(!rt.path().join(format!("sockets/{sess}.sock")).exists());
}

#[test]
fn ux7_bevel_error_reports_object_requested_and_max_safe_width() {
    let ba = find_bin("BA_BIN", "ba");
    let daemon = find_bin("BAKU_DAEMON_BIN", "ba-daemon");
    let rt = tempfile::tempdir().unwrap();
    let cwd = tempfile::tempdir().unwrap();
    fs::write(
        cwd.path().join("bevel.blood"),
        r#"use baku;

pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let _ = s.rounded_box("ThinSlab", 2.0, 2.0, 0.2, 0.25, 2u32)?
}
"#,
    )
    .unwrap();

    let out = run_ba(&ba, &daemon, rt.path(), cwd.path(), &["run", "bevel.blood", "--no-qa"]);
    assert!(!out.status.success());
    let v = parse_json_output(&out);
    let msg = v["error"]["message"].as_str().unwrap_or("");
    assert!(msg.contains("ThinSlab"), "missing object name in: {msg}");
    assert!(msg.contains("requested width 0.25"), "missing requested width in: {msg}");
    assert!(msg.contains("max safe width 0.09"), "missing max safe width in: {msg}");
}

#[test]
fn ux8_describe_covers_run_edit_lint_and_ext_v2() {
    let ba = find_bin("BA_BIN", "ba");
    let daemon = find_bin("BAKU_DAEMON_BIN", "ba-daemon");
    let rt = tempfile::tempdir().unwrap();
    let cwd = tempfile::tempdir().unwrap();

    for (cmd, expected) in [
        ("run", "program.run"),
        ("edit", "conform"),
        ("edit.conform", "--images"),
        ("edit.sheet", "--cols"),
        ("lint", "scene.lint"),
        ("ext.v2.call", "ba ext call"),
        ("ext.v2.list", "extensions"),
    ] {
        let out = run_ba(&ba, &daemon, rt.path(), cwd.path(), &["describe", cmd]);
        let stdout = String::from_utf8_lossy(&out.stdout);
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(out.status.success(), "describe {cmd} failed: {stderr}");
        assert!(stdout.contains(expected), "describe {cmd} missing '{expected}': {stdout}");
    }
}

#[test]
fn ux10_blood_compile_error_has_no_cache_warning_spam_and_has_fix_hint() {
    let ba = find_bin("BA_BIN", "ba");
    let daemon = find_bin("BAKU_DAEMON_BIN", "ba-daemon");
    let rt = tempfile::tempdir().unwrap();
    let cwd = tempfile::tempdir().unwrap();
    fs::write(
        cwd.path().join("bad.blood"),
        r#"use baku;

pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let x = does_not_exist_symbol_xyz
    let _ = s
    let _ = x
}
"#,
    )
    .unwrap();

    let out = run_ba(&ba, &daemon, rt.path(), cwd.path(), &["run", "bad.blood", "--no-qa"]);
    assert!(!out.status.success());
    let v = parse_json_output(&out);
    assert_eq!(v["error"]["code"], "BLOOD_COMPILE_ERROR", "{v}");
    let msg = v["error"]["message"].as_str().unwrap_or("");
    let hint = v["error"]["fix_hint"].as_str().unwrap_or("");
    assert!(
        !msg.contains("ignoring cache directory") && !msg.contains("chmod go-w"),
        "cache warning leaked into BLOOD_COMPILE_ERROR: {msg}"
    );
    assert!(!hint.trim().is_empty(), "missing fix_hint in: {v}");
    assert!(hint.contains("ba guide blood"), "expected ba guide blood in hint: {hint}");

    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let cache = rt.path().join("blood-compile-cache");
        assert!(cache.is_dir(), "expected private blood-compile-cache dir");
        let mode = fs::metadata(&cache).unwrap().permissions().mode() & 0o777;
        assert_eq!(mode, 0o700, "expected 0700, got {mode:o}");
    }
}