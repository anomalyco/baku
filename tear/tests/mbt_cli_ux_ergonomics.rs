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
        assert!(
            p.is_file(),
            "{env_key} points to missing file: {}",
            p.display()
        );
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
        .unwrap_or_else(|e| {
            panic!("expected JSON output ({e}); stdout={stdout:?} stderr={stderr:?}")
        })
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
    assert!(
        list.status.success(),
        "{}",
        String::from_utf8_lossy(&list.stderr)
    );
    let list_v = parse_json_output(&list);
    assert_eq!(list_v["sessions"], serde_json::json!([]));

    // session.info and bare `ba status` must return NOT_FOUND (running: false), never spawn.
    for args in [
        &["session.info"][..],
        &["status"][..],
        &["--session", "missing", "session.info"][..],
    ] {
        let out = run_ba(&ba, &daemon, rt.path(), cwd.path(), args);
        assert!(!out.status.success(), "{args:?} unexpectedly succeeded");
        let v = parse_json_output(&out);
        assert_eq!(v["error"]["code"], "NOT_FOUND", "{args:?}: {v}");
        assert_eq!(v["error"]["details"]["running"], false, "{args:?}: {v}");
    }

    assert!(
        !rt.path().join("sockets/default.sock").exists(),
        "default.sock was created!"
    );
    assert!(
        !rt.path().join("sockets/missing.sock").exists(),
        "missing.sock was created!"
    );
    assert!(
        !rt.path().join("sessions/default.json").exists(),
        "default.json was created!"
    );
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
    assert!(
        mp4.is_file() && fs::metadata(&mp4).unwrap().len() > 0,
        "missing shot.mp4"
    );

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
    let r1 = run_ba(
        &ba,
        &daemon,
        rt.path(),
        cwd.path(),
        &["run", "scene.blood", "--session", sess, "--", "z=0.0"],
    );
    assert!(
        r1.status.success(),
        "r1 failed: {} {}",
        String::from_utf8_lossy(&r1.stdout),
        String::from_utf8_lossy(&r1.stderr)
    );

    // Re-running without --reset fails explicitly (never silently duplicating Crate.001 / lights),
    // naming the exact material and providing an actionable fix_hint mentioning --reset.
    let r2 = run_ba(
        &ba,
        &daemon,
        rt.path(),
        cwd.path(),
        &["run", "scene.blood", "--session", sess, "--", "z=1.0"],
    );
    assert!(
        !r2.status.success(),
        "r2 should reject duplicate material without --reset"
    );
    let v2 = parse_json_output(&r2);
    let msg = v2["error"]["message"].as_str().unwrap_or("");
    let hint = v2["error"]["fix_hint"].as_str().unwrap_or("");
    assert!(
        msg.contains("duplicate material name 'HeroClay'"),
        "msg={msg}"
    );
    assert!(
        hint.contains("--reset") && hint.contains("find_material"),
        "hint={hint}"
    );

    // Re-running WITH --reset succeeds on the same warm session with exactly 1 mesh & 1 material.
    let r3 = run_ba(
        &ba,
        &daemon,
        rt.path(),
        cwd.path(),
        &[
            "run",
            "scene.blood",
            "--session",
            sess,
            "--reset",
            "--",
            "z=2.0",
        ],
    );
    assert!(
        r3.status.success(),
        "r3 failed: {} {}",
        String::from_utf8_lossy(&r3.stdout),
        String::from_utf8_lossy(&r3.stderr)
    );
    let v3 = parse_json_output(&r3);
    assert_eq!(v3["qa"]["materials"], 1, "{v3}");
    assert_eq!(v3["qa"]["meshes"], 1, "{v3}");

    // #9: verify single, comma-separated, and repeatable --objects array flags on the live session.
    let single = run_ba(
        &ba,
        &daemon,
        rt.path(),
        cwd.path(),
        &["--session", sess, "scene.lint", "--objects", "Crate"],
    );
    assert!(
        single.status.code() != Some(2),
        "single --objects failed validation: {}",
        String::from_utf8_lossy(&single.stderr)
    );
    let csv = run_ba(
        &ba,
        &daemon,
        rt.path(),
        cwd.path(),
        &["--session", sess, "scene.lint", "--objects", "Crate,Crate"],
    );
    assert!(
        csv.status.code() != Some(2),
        "csv --objects failed validation: {}",
        String::from_utf8_lossy(&csv.stderr)
    );
    let rep = run_ba(
        &ba,
        &daemon,
        rt.path(),
        cwd.path(),
        &[
            "--session",
            sess,
            "scene.lint",
            "--objects",
            "Crate",
            "--objects",
            "Crate",
        ],
    );
    assert!(
        rep.status.code() != Some(2),
        "repeated --objects failed validation: {}",
        String::from_utf8_lossy(&rep.stderr)
    );

    // Clean shutdown, then verify session.info does NOT resurrect the stopped session (#4).
    let shut = run_ba(
        &ba,
        &daemon,
        rt.path(),
        cwd.path(),
        &["--session", sess, "session.shutdown"],
    );
    assert!(
        shut.status.success(),
        "{}",
        String::from_utf8_lossy(&shut.stderr)
    );
    let after = run_ba(
        &ba,
        &daemon,
        rt.path(),
        cwd.path(),
        &["--session", sess, "session.info"],
    );
    assert!(
        !after.status.success(),
        "session.info resurrected stopped session!"
    );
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

    let out = run_ba(
        &ba,
        &daemon,
        rt.path(),
        cwd.path(),
        &["run", "bevel.blood", "--no-qa"],
    );
    assert!(!out.status.success());
    let v = parse_json_output(&out);
    let msg = v["error"]["message"].as_str().unwrap_or("");
    assert!(msg.contains("ThinSlab"), "missing object name in: {msg}");
    assert!(
        msg.contains("requested width 0.25"),
        "missing requested width in: {msg}"
    );
    assert!(
        msg.contains("max safe width 0.09"),
        "missing max safe width in: {msg}"
    );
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
        assert!(
            stdout.contains(expected),
            "describe {cmd} missing '{expected}': {stdout}"
        );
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

    let out = run_ba(
        &ba,
        &daemon,
        rt.path(),
        cwd.path(),
        &["run", "bad.blood", "--no-qa"],
    );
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
    assert!(
        hint.contains("ba guide blood"),
        "expected ba guide blood in hint: {hint}"
    );

    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let cache = rt.path().join("blood-compile-cache");
        assert!(cache.is_dir(), "expected private blood-compile-cache dir");
        let mode = fs::metadata(&cache).unwrap().permissions().mode() & 0o777;
        assert_eq!(mode, 0o700, "expected 0700, got {mode:o}");
    }
}

// --- Track 14 adversarial CLI / UX coverage ---------------------------------

static ENV_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

struct EnvGuard {
    saved: Vec<(&'static str, Option<std::ffi::OsString>)>,
}

impl EnvGuard {
    fn new(pairs: &[(&'static str, Option<&std::ffi::OsStr>)]) -> Self {
        let mut saved = Vec::with_capacity(pairs.len());
        for (key, value) in pairs {
            saved.push((*key, env::var_os(key)));
            // SAFETY: every caller holds ENV_LOCK for the lifetime of this guard, which
            // restores the original values on drop.
            unsafe {
                match value {
                    Some(v) => env::set_var(key, v),
                    None => env::remove_var(key),
                }
            }
        }
        Self { saved }
    }
}

impl Drop for EnvGuard {
    fn drop(&mut self) {
        for (key, value) in self.saved.drain(..).rev() {
            // SAFETY: same serialization contract as EnvGuard::new.
            unsafe {
                match value {
                    Some(v) => env::set_var(key, v),
                    None => env::remove_var(key),
                }
            }
        }
    }
}

struct IsolatedBa {
    _root: tempfile::TempDir,
    home: PathBuf,
    config: PathBuf,
    data: PathBuf,
    ext: PathBuf,
    rt: PathBuf,
    cwd: PathBuf,
}

impl IsolatedBa {
    fn new() -> Self {
        let root = tempfile::tempdir().unwrap();
        let home = root.path().join("home");
        let config = home.join(".config");
        let data = home.join(".local/share");
        let ext = root.path().join("extensions");
        let rt = root.path().join("runtime");
        let cwd = root.path().join("project");
        for d in [&home, &config, &data, &ext, &rt, &cwd] {
            fs::create_dir_all(d).unwrap();
        }
        Self {
            _root: root,
            home,
            config,
            data,
            ext,
            rt,
            cwd,
        }
    }

    fn run(&self, ba: &Path, daemon: &Path, args: &[&str]) -> Output {
        let sdk = repo_root().join("bindings/blood");
        let mut cmd = Command::new(ba);
        cmd.current_dir(&self.cwd)
            .args(args)
            .env("BAKU_RUNTIME_DIR", &self.rt)
            .env("BAKU_DAEMON_BIN", daemon)
            .env("BAKU_BLOOD_SDK", &sdk)
            .env("BA_OFFLINE", "1")
            .env("BAKU_GPU", "0")
            .env("BA_EXTENSIONS_DIR", &self.ext)
            .env("HOME", &self.home)
            .env("XDG_DATA_HOME", &self.data)
            .env("XDG_CONFIG_HOME", &self.config)
            .env_remove("BAKU_SESSION")
            .env_remove("BAKU_SOCKET")
            .env_remove("BAKU_EXTENSIONS")
            .env_remove("BAKU_SESSION_EXTENSIONS")
            .env_remove("BLOOD_CACHE_DIR")
            .env_remove("BAKU_EDIT_LIB_DIR");
        cmd.output().expect("spawn ba")
    }
}

fn write_fixture_file(path: &Path, bytes: &[u8]) {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).unwrap();
    }
    fs::write(path, bytes).unwrap();
}

#[test]
fn ux14_bare_guide_is_compact_utf8_without_duplicate_bloat() {
    let ba = find_bin("BA_BIN", "ba");
    let daemon = find_bin("BAKU_DAEMON_BIN", "ba-daemon");
    let iso = IsolatedBa::new();
    let out = iso.run(&ba, &daemon, &["guide"]);
    assert!(
        out.status.success(),
        "bare ba guide failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(
        out.stderr.is_empty(),
        "bare ba guide wrote stderr: {:?}",
        out.stderr
    );
    let bytes = &out.stdout;
    assert!(!bytes.is_empty(), "bare ba guide produced no output");
    assert!(
        bytes.len() <= 2560,
        "bare ba guide is {} bytes (limit 2560)",
        bytes.len()
    );
    let text = std::str::from_utf8(bytes).expect("bare ba guide must be valid UTF-8");
    assert!(
        !text.contains("Installed extension guides:"),
        "empty isolated extension dirs leaked an extension section:\n{text}"
    );
    assert!(
        !text.contains("pub fn run(s: baku.Scene)"),
        "bare ba guide leaked full SDK body instead of compact quickstart"
    );
    for section in [
        "run",
        "edit",
        "shape",
        "materials",
        "shaders",
        "bake",
        "assets",
        "snow",
        "fluid",
        "rig",
        "scene",
        "qa",
        "farm",
        "all",
    ] {
        let prefix = format!("  {section} ");
        let count = text
            .lines()
            .filter(|line| line.starts_with(&prefix))
            .count();
        assert_eq!(
            count, 1,
            "section '{section}' must appear exactly once in the compact index:\n{text}"
        );
    }
    let mut seen = std::collections::BTreeSet::new();
    for line in text.lines() {
        if line.trim().is_empty() {
            continue;
        }
        assert!(
            seen.insert(line),
            "duplicate line in bare ba guide (bloat): {line:?}"
        );
    }
}

#[test]
fn ux14_extension_guide_topics_reject_traversal_and_search_safely() {
    let ba = find_bin("BA_BIN", "ba");
    let daemon = find_bin("BAKU_DAEMON_BIN", "ba-daemon");
    let iso = IsolatedBa::new();
    let ext_dir = iso.ext.join("demo.ext");
    let core = "# Demo Extension\n\nCore overview token kzvcore42.\n";
    let alpha = "# Alpha Topic\n\nUse zqv712pose for relaxed stance.\n";
    let beta = "# Beta Topic\n\nLiteral qx(a+b)*[c] marker and qzvmetatoken.\n";
    write_fixture_file(
        &ext_dir.join("extension.toml"),
        b"[extension]\nid = \"demo.ext\"\nversion = \"1.0.0\"\nsummary = \"Demo extension\"\n",
    );
    write_fixture_file(&ext_dir.join("GUIDE.md"), core.as_bytes());
    write_fixture_file(&ext_dir.join("guides/alpha.md"), alpha.as_bytes());
    write_fixture_file(&ext_dir.join("guides/beta.md"), beta.as_bytes());
    write_fixture_file(&ext_dir.join("guides/notes.txt"), b"ignored non-markdown\n");
    // Decoys both inside the extension but outside guides/, and outside the extension root.
    write_fixture_file(
        &ext_dir.join("escape.md"),
        b"# DECOY_ESCAPE_ROOT\nSECRET_ESCAPE\n",
    );
    write_fixture_file(
        &iso._root.path().join("outside.md"),
        b"# SECRET_OUTSIDE\nnever readable as a topic\n",
    );
    write_fixture_file(
        &iso.ext.join("escape-adjacent.md"),
        b"# ADJACENT_SECRET\nnever readable as a topic\n",
    );
    #[cfg(unix)]
    {
        // Symlink escaping the extension root must never become a discoverable topic.
        std::os::unix::fs::symlink(
            iso._root.path().join("outside.md"),
            ext_dir.join("guides/leak.md"),
        )
        .expect("symlink escaping subguide");
    }

    let root_out = iso.run(&ba, &daemon, &["guide", "demo.ext"]);
    assert!(
        root_out.status.success(),
        "guide demo.ext failed: {}",
        String::from_utf8_lossy(&root_out.stderr)
    );
    assert!(root_out.stderr.is_empty());
    let root_text = String::from_utf8(root_out.stdout).expect("utf8");
    assert!(
        root_text.contains(core),
        "missing core guide in {root_text}"
    );
    assert!(
        root_text.contains("Topics (run: ba guide demo.ext <topic>): alpha, beta\n"),
        "unexpected topics footer: {root_text}"
    );
    assert!(
        !root_text.contains("leak"),
        "escaping symlink listed: {root_text}"
    );
    assert!(
        !root_text.contains("notes"),
        "non-markdown listed: {root_text}"
    );

    for query in ["alpha", "ALPHA"] {
        let out = iso.run(&ba, &daemon, &["guide", "demo.ext", query]);
        assert!(
            out.status.success(),
            "valid topic {query} failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        assert!(out.stderr.is_empty());
        assert_eq!(String::from_utf8(out.stdout).unwrap(), alpha);
    }
    let beta_out = iso.run(&ba, &daemon, &["guide", "demo.ext", "beta"]);
    assert!(beta_out.status.success());
    assert_eq!(String::from_utf8(beta_out.stdout).unwrap(), beta);

    let all_out = iso.run(&ba, &daemon, &["guide", "demo.ext", "all"]);
    assert!(
        all_out.status.success(),
        "guide demo.ext all failed: {}",
        String::from_utf8_lossy(&all_out.stderr)
    );
    let all_text = String::from_utf8(all_out.stdout).expect("utf8");
    let alpha_pos = all_text.find(alpha).expect("all must include alpha");
    let beta_pos = all_text.find(beta).expect("all must include beta");
    assert!(
        alpha_pos < beta_pos,
        "topics must be sorted alpha before beta"
    );
    assert!(all_text.contains(core));
    assert!(!all_text.contains("SECRET_OUTSIDE"));
    assert!(!all_text.contains("DECOY_ESCAPE_ROOT"));
    assert!(!all_text.contains("ADJACENT_SECRET"));

    let mut bad_topics = vec![
        "../escape",
        "../../etc/passwd",
        "/etc/passwd",
        "..\\escape",
        "sub/alpha",
        "./alpha",
        "alpha/../beta",
        "escape",
        "notes",
        "LEAK",
        "SECRET",
    ];
    #[cfg(unix)]
    bad_topics.push("leak");
    for bad in bad_topics {
        let err_out = iso.run(&ba, &daemon, &["guide", "demo.ext", bad]);
        assert_eq!(
            err_out.status.code(),
            Some(2),
            "unsafe topic {bad:?} must fail with exit 2; stdout={:?} stderr={:?}",
            String::from_utf8_lossy(&err_out.stdout),
            String::from_utf8_lossy(&err_out.stderr)
        );
        assert!(
            err_out.stdout.is_empty(),
            "unsafe topic {bad:?} leaked stdout: {}",
            String::from_utf8_lossy(&err_out.stdout)
        );
        let stderr = String::from_utf8_lossy(&err_out.stderr);
        for marker in [
            "SECRET_OUTSIDE",
            "DECOY_ESCAPE_ROOT",
            "ADJACENT_SECRET",
            "never readable",
        ] {
            assert!(
                !stderr.contains(marker),
                "unsafe topic {bad:?} leaked decoy content {marker:?}: {stderr}"
            );
        }
        assert!(
            !stderr.contains("panicked"),
            "unsafe topic {bad:?} panicked: {stderr}"
        );
        let err: Value = serde_json::from_slice(&err_out.stderr)
            .unwrap_or_else(|e| panic!("expected JSON error for {bad:?} ({e}): {stderr}"));
        assert_eq!(err["ok"], false, "{err}");
        assert_eq!(err["error"]["code"], "UNKNOWN_COMMAND", "{err}");
        let msg = err["error"]["message"].as_str().unwrap_or("");
        assert!(
            msg.starts_with("error[BA401]: Unknown topic"),
            "bad={bad:?} msg={msg}"
        );
        assert!(msg.contains("demo.ext"), "bad={bad:?} msg={msg}");
        let hint = err["error"]["fix_hint"].as_str().unwrap_or("");
        assert_eq!(
            hint,
            "Valid topics for demo.ext: alpha, beta (or all). Run: ba guide demo.ext <topic>.",
            "bad={bad:?}"
        );
    }

    // --search finds sub-topic content and treats regex metacharacters literally.
    let alpha_search = iso.run(&ba, &daemon, &["guide", "--search", "zqv712pose"]);
    assert!(
        alpha_search.status.success(),
        "search failed: {}",
        String::from_utf8_lossy(&alpha_search.stderr)
    );
    assert!(alpha_search.stderr.is_empty());
    let alpha_hits = String::from_utf8(alpha_search.stdout).expect("utf8");
    assert!(
        alpha_hits.contains("ba guide demo.ext alpha\textension-guide\tdemo.ext alpha:3 [Alpha Topic] Use zqv712pose for relaxed stance."),
        "unexpected alpha hits: {alpha_hits:?}"
    );
    assert!(!alpha_hits.contains("beta"), "{alpha_hits:?}");

    let meta_search = iso.run(&ba, &daemon, &["guide", "--search", "qx(a+b)*[c]"]);
    assert!(
        meta_search.status.success(),
        "metachar literal search failed: {}",
        String::from_utf8_lossy(&meta_search.stderr)
    );
    assert!(meta_search.stderr.is_empty());
    let meta_hits = String::from_utf8(meta_search.stdout).expect("utf8");
    assert!(
        meta_hits.contains("ba guide demo.ext beta\textension-guide\tdemo.ext beta:3 [Beta Topic]"),
        "unexpected metachar hits: {meta_hits:?}"
    );
    assert!(meta_hits.contains("qx(a+b)*[c]"), "{meta_hits:?}");

    for miss_query in ["zzqx991vkp", ".*", ".+*?[](){}|^$", "(?:+*?[)^$"] {
        let miss = iso.run(&ba, &daemon, &["guide", "--search", miss_query]);
        assert_eq!(
            miss.status.code(),
            Some(3),
            "no-match query {miss_query:?} exited {:?}; stdout={:?} stderr={:?}",
            miss.status.code(),
            String::from_utf8_lossy(&miss.stdout),
            String::from_utf8_lossy(&miss.stderr)
        );
        let stdout = String::from_utf8_lossy(&miss.stdout);
        let stderr = String::from_utf8_lossy(&miss.stderr);
        assert!(stderr.is_empty(), "no-match wrote stderr: {stderr:?}");
        assert!(
            stdout.contains(&format!("no match for '{miss_query}'")),
            "missing clean no-match text for {miss_query:?}: {stdout:?}"
        );
        assert!(
            !stdout.contains("panicked") && !stdout.contains("regex"),
            "{stdout:?}"
        );
    }

    // NUL bytes cannot travel through argv, so verify the same topic resolver directly:
    // every NUL/traversal topic must be unknown and valid topics still load.
    {
        let _lock = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let _env = EnvGuard::new(&[
            ("BA_EXTENSIONS_DIR", Some(iso.ext.as_os_str())),
            ("BAKU_EXTENSIONS", None),
            ("BAKU_SESSION_EXTENSIONS", None),
            ("HOME", Some(iso.home.as_os_str())),
            ("XDG_DATA_HOME", Some(iso.data.as_os_str())),
        ]);
        let guides = ba_cli::shape_guide::discover_extension_guides();
        let guide = guides
            .iter()
            .find(|g| g.id == "demo.ext")
            .unwrap_or_else(|| {
                panic!(
                    "demo.ext guide not discovered: {:?}",
                    guides.iter().map(|g| &g.id).collect::<Vec<_>>()
                )
            });
        let topics: Vec<&str> = guide.subguides.iter().map(|s| s.topic.as_str()).collect();
        assert_eq!(topics, vec!["alpha", "beta"]);
        assert_eq!(
            ba_cli::shape_guide::render_extension_guide_topic(guide, "ALPHA")
                .ok()
                .as_deref(),
            Some(alpha)
        );
        for bad in [
            "alpha\0",
            "\0alpha",
            "alpha\0beta",
            "\0",
            "../alpha",
            "/etc/passwd",
            "..\\alpha",
            "sub/alpha",
            "",
        ] {
            match ba_cli::shape_guide::render_extension_guide_topic(guide, bad) {
                Err(ba_cli::shape_guide::ExtensionTopicError::Unknown { valid }) => {
                    assert_eq!(
                        valid,
                        vec!["alpha".to_owned(), "beta".to_owned()],
                        "bad={bad:?}"
                    );
                }
                Err(ba_cli::shape_guide::ExtensionTopicError::Io(path, err)) => {
                    panic!(
                        "unsafe topic {bad:?} tried to read {}: {err}",
                        path.display()
                    )
                }
                Ok(text) => panic!("unsafe topic {bad:?} unexpectedly loaded: {text:?}"),
            }
        }
    }
}

#[test]
fn ux14_image_resize_real_png_jpeg_exr_and_boundaries() {
    let ba = find_bin("BA_BIN", "ba");
    let daemon = find_bin("BAKU_DAEMON_BIN", "ba-daemon");
    let rt = tempfile::tempdir().unwrap();
    let cwd = tempfile::tempdir().unwrap();
    let dir = cwd.path();

    let resize = |args: &[&str]| -> (Output, Value) {
        let full: Vec<&str> = std::iter::once("image")
            .chain(std::iter::once("resize"))
            .chain(args.iter().copied())
            .collect();
        let out = run_ba(&ba, &daemon, rt.path(), dir, &full);
        let value = parse_json_output(&out);
        (out, value)
    };

    // 1. PNG 320x200 (left red / right blue) -> max-edge 160 downscale preserving 16:10.
    let png_in = dir.join("split.png");
    let split = RgbImage::from_fn(320, 200, |x, _| {
        if x < 160 {
            Rgb([220, 60, 30])
        } else {
            Rgb([30, 90, 210])
        }
    });
    split.save(&png_in).unwrap();
    let png_out = dir.join("down.png");
    let (out, meta) = resize(&[
        png_in.to_str().unwrap(),
        png_out.to_str().unwrap(),
        "--max-edge",
        "160",
    ]);
    assert!(
        out.status.success(),
        "png resize failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert_eq!(meta["width"], 160, "{meta}");
    assert_eq!(meta["height"], 100, "{meta}");
    assert_eq!(meta["source_width"], 320, "{meta}");
    assert_eq!(meta["source_height"], 200, "{meta}");
    assert_eq!(meta["mime"], "image/png", "{meta}");
    assert_eq!(
        meta["bytes"].as_u64().unwrap(),
        fs::metadata(&png_out).unwrap().len()
    );
    assert_eq!(image::image_dimensions(&png_out).unwrap(), (160, 100));
    let decoded = image::open(&png_out).unwrap().to_rgb8();
    assert_eq!(decoded.dimensions(), (160, 100));
    let left = decoded.get_pixel(20, 50);
    assert!(
        left[0] > 200 && left[1] < 80 && left[2] < 50,
        "left={left:?}"
    );
    let right = decoded.get_pixel(140, 50);
    assert!(
        right[2] > 200 && right[0] < 50 && right[1] < 120,
        "right={right:?}"
    );

    // 2. JPEG 300x100 -> exact 600x200 upscale (same 3:1 aspect), JPEG output pixels.
    let jpg_in = dir.join("split.jpg");
    let split_jpg = RgbImage::from_fn(300, 100, |x, _| {
        if x < 150 {
            Rgb([225, 40, 30])
        } else {
            Rgb([25, 80, 225])
        }
    });
    split_jpg.save(&jpg_in).unwrap();
    let jpg_out = dir.join("up.jpg");
    let (out, meta) = resize(&[
        jpg_in.to_str().unwrap(),
        jpg_out.to_str().unwrap(),
        "--width",
        "600",
        "--height",
        "200",
    ]);
    assert!(
        out.status.success(),
        "jpeg resize failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert_eq!(meta["width"], 600, "{meta}");
    assert_eq!(meta["height"], 200, "{meta}");
    assert_eq!(meta["source_width"], 300, "{meta}");
    assert_eq!(meta["source_height"], 100, "{meta}");
    assert_eq!(meta["mime"], "image/jpeg", "{meta}");
    assert_eq!(image::image_dimensions(&jpg_out).unwrap(), (600, 200));
    let decoded = image::open(&jpg_out).unwrap().to_rgb8();
    assert_eq!(decoded.dimensions(), (600, 200));
    let left = decoded.get_pixel(100, 100);
    assert!(left[0] > 170 && left[2] < 100, "left={left:?}");
    let right = decoded.get_pixel(500, 100);
    assert!(right[2] > 170 && right[0] < 120, "right={right:?}");

    // 3. EXR 16x8 scene-linear red/blue -> max-edge 4 PNG preserves aspect and transfer.
    let exr_in = dir.join("split.exr");
    let pixels: Vec<[f32; 4]> = (0..8)
        .flat_map(|_| {
            (0..16).map(|x| {
                if x < 8 {
                    [1.0, 0.0, 0.0, 1.0]
                } else {
                    [0.0, 0.0, 1.0, 1.0]
                }
            })
        })
        .collect();
    let exr_bytes = ba_imaging::encode_exr_beauty(
        &pixels,
        ba_imaging::ExrDepth::Float,
        ba_imaging::ExrCodec::Zip,
        ba_imaging::ExrWindow::full(16, 8),
    )
    .unwrap();
    fs::write(&exr_in, exr_bytes).unwrap();
    let exr_out = dir.join("exr_down.png");
    let (out, meta) = resize(&[
        exr_in.to_str().unwrap(),
        exr_out.to_str().unwrap(),
        "--max-edge",
        "4",
    ]);
    assert!(
        out.status.success(),
        "exr resize failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert_eq!(meta["width"], 4, "{meta}");
    assert_eq!(meta["height"], 2, "{meta}");
    assert_eq!(meta["source_width"], 16, "{meta}");
    assert_eq!(meta["source_height"], 8, "{meta}");
    assert_eq!(meta["mime"], "image/png", "{meta}");
    assert_eq!(image::image_dimensions(&exr_out).unwrap(), (4, 2));
    let decoded = image::open(&exr_out).unwrap().to_rgb8();
    let left = decoded.get_pixel(0, 1);
    assert!(left[0] > 230 && left[2] < 25, "exr left={left:?}");
    let right = decoded.get_pixel(3, 1);
    assert!(right[2] > 230 && right[0] < 25, "exr right={right:?}");

    // 4. 1x1 boundary: upscale 1x1 -> 4x3 and downscale 16x8 -> max-edge 1 (1x1).
    let tiny_in = dir.join("tiny.png");
    RgbImage::from_pixel(1, 1, Rgb([200, 100, 50]))
        .save(&tiny_in)
        .unwrap();
    let tiny_up = dir.join("tiny_up.png");
    let (out, meta) = resize(&[
        tiny_in.to_str().unwrap(),
        tiny_up.to_str().unwrap(),
        "--width",
        "4",
        "--height",
        "3",
    ]);
    assert!(
        out.status.success(),
        "1x1 upscale failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert_eq!(meta["width"], 4, "{meta}");
    assert_eq!(meta["height"], 3, "{meta}");
    assert_eq!(meta["source_width"], 1, "{meta}");
    assert_eq!(meta["source_height"], 1, "{meta}");
    let decoded = image::open(&tiny_up).unwrap().to_rgb8();
    assert_eq!(decoded.dimensions(), (4, 3));
    for (x, y) in [(0, 0), (3, 0), (1, 1), (0, 2), (3, 2)] {
        let p = decoded.get_pixel(x, y);
        assert!(
            p[0].abs_diff(200) <= 4 && p[1].abs_diff(100) <= 4 && p[2].abs_diff(50) <= 4,
            "1x1 upscale pixel ({x},{y})={p:?}"
        );
    }
    let one_out = dir.join("one.png");
    let (out, meta) = resize(&[
        png_in.to_str().unwrap(),
        one_out.to_str().unwrap(),
        "--max-edge",
        "1",
    ]);
    assert!(
        out.status.success(),
        "max-edge 1 failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert_eq!(meta["width"], 1, "{meta}");
    assert_eq!(meta["height"], 1, "{meta}");
    assert_eq!(image::image_dimensions(&one_out).unwrap(), (1, 1));

    // 5. Invalid requests fail loudly with structured validation errors and no output file.
    let out_zero = dir.join("zero.png");
    let zero = run_ba(
        &ba,
        &daemon,
        rt.path(),
        dir,
        &[
            "image",
            "resize",
            png_in.to_str().unwrap(),
            out_zero.to_str().unwrap(),
            "--width=0",
            "--height=0",
        ],
    );
    assert!(!zero.status.success(), "0x0 resize unexpectedly succeeded");
    assert!(String::from_utf8_lossy(&zero.stdout).trim().is_empty());
    let zero_err = parse_json_output(&zero);
    assert_eq!(zero_err["ok"], false, "{zero_err}");
    assert_eq!(zero_err["error"]["code"], "VALIDATION_ERROR", "{zero_err}");
    let zmsg = zero_err["error"]["message"].as_str().unwrap_or("");
    assert!(zmsg.contains("positive integer"), "zmsg={zmsg:?}");
    assert_eq!(
        zero_err["error"]["fix_hint"], "See ba image --help.",
        "{zero_err}"
    );
    assert!(!out_zero.exists(), "0x0 resize created an output file");

    let out_neg = dir.join("neg.png");
    let neg = run_ba(
        &ba,
        &daemon,
        rt.path(),
        dir,
        &[
            "image",
            "resize",
            png_in.to_str().unwrap(),
            out_neg.to_str().unwrap(),
            "--width=-4",
            "--height=4",
        ],
    );
    assert!(
        !neg.status.success(),
        "negative width unexpectedly succeeded"
    );
    let neg_err = parse_json_output(&neg);
    assert_eq!(neg_err["error"]["code"], "VALIDATION_ERROR", "{neg_err}");
    let nmsg = neg_err["error"]["message"].as_str().unwrap_or("");
    assert!(nmsg.contains("positive integer"), "nmsg={nmsg:?}");
    assert!(!out_neg.exists());

    let out_missing = dir.join("missing_out.png");
    let missing = run_ba(
        &ba,
        &daemon,
        rt.path(),
        dir,
        &[
            "image",
            "resize",
            "missing_input.png",
            out_missing.to_str().unwrap(),
            "--max-edge",
            "8",
        ],
    );
    assert!(
        !missing.status.success(),
        "missing input unexpectedly succeeded"
    );
    let missing_err = parse_json_output(&missing);
    assert_eq!(missing_err["ok"], false, "{missing_err}");
    assert_eq!(
        missing_err["error"]["code"], "VALIDATION_ERROR",
        "{missing_err}"
    );
    let mmsg = missing_err["error"]["message"].as_str().unwrap_or("");
    assert!(
        mmsg.contains("missing_input.png") && !mmsg.trim().is_empty(),
        "mmsg={mmsg:?}"
    );
    assert!(!mmsg.contains("panicked"), "mmsg={mmsg:?}");
    assert!(!out_missing.exists());

    let corrupt_in = dir.join("corrupt.png");
    fs::write(&corrupt_in, b"this is not a png image at all").unwrap();
    let corrupt_out = dir.join("corrupt_out.png");
    let corrupt = run_ba(
        &ba,
        &daemon,
        rt.path(),
        dir,
        &[
            "image",
            "resize",
            corrupt_in.to_str().unwrap(),
            corrupt_out.to_str().unwrap(),
            "--width",
            "8",
            "--height",
            "8",
        ],
    );
    assert!(
        !corrupt.status.success(),
        "corrupt image unexpectedly succeeded"
    );
    let corrupt_err = parse_json_output(&corrupt);
    assert_eq!(corrupt_err["ok"], false, "{corrupt_err}");
    assert_eq!(
        corrupt_err["error"]["code"], "VALIDATION_ERROR",
        "{corrupt_err}"
    );
    let cmsg = corrupt_err["error"]["message"].as_str().unwrap_or("");
    assert!(
        cmsg.contains("corrupt.png") && !cmsg.trim().is_empty(),
        "cmsg={cmsg:?}"
    );
    assert!(!cmsg.contains("panicked"), "cmsg={cmsg:?}");
    assert!(!corrupt_out.exists());

    let out_modes = dir.join("modes.png");
    let modes = run_ba(
        &ba,
        &daemon,
        rt.path(),
        dir,
        &[
            "image",
            "resize",
            png_in.to_str().unwrap(),
            out_modes.to_str().unwrap(),
            "--model",
            "--max-edge",
            "32",
        ],
    );
    assert!(
        !modes.status.success(),
        "conflicting resize modes succeeded"
    );
    let modes_err = parse_json_output(&modes);
    assert_eq!(
        modes_err["error"]["code"], "VALIDATION_ERROR",
        "{modes_err}"
    );
    assert!(!out_modes.exists());
}

#[test]
fn ux14_ba_error_said_formats_actionable_causes_without_debug_garbage() {
    let ba = find_bin("BA_BIN", "ba");
    let daemon = find_bin("BAKU_DAEMON_BIN", "ba-daemon");
    let rt = tempfile::tempdir().unwrap();
    let cwd = tempfile::tempdir().unwrap();

    // 1. BaError { said } reaches the CLI error message and details verbatim.
    fs::write(
        cwd.path().join("baerr.blood"),
        r#"use baku;

pub fn run(s: baku.Scene) fails { baku.BaError } {
    let _ = s
    fail baku.BaError { status: baku.BA_INVALID_ARGUMENT, said: "there is no light \"sotf\"; there are: soft, editorial, dark" }
}
"#,
    )
    .unwrap();
    let out = run_ba(
        &ba,
        &daemon,
        rt.path(),
        cwd.path(),
        &["run", "baerr.blood", "--no-qa"],
    );
    assert!(
        !out.status.success(),
        "BaError said script unexpectedly succeeded"
    );
    let err = parse_json_output(&out);
    let expected = "there is no light \"sotf\"; there are: soft, editorial, dark";
    assert_eq!(err["ok"], false, "{err}");
    assert_eq!(err["error"]["code"], "SCRIPT_ERROR", "{err}");
    assert_eq!(err["error"]["details"]["status"], 1, "{err}");
    assert_eq!(err["error"]["details"]["ba_last_error"], expected, "{err}");
    let msg = err["error"]["message"].as_str().unwrap_or("");
    assert_eq!(
        msg,
        format!("Blood script failed with BA_INVALID_ARGUMENT (1): {expected}")
    );
    for garbage in ["BaError {", "status:", "said:", "Some(", "Custom {", "{:?}"] {
        assert!(
            !msg.contains(garbage),
            "raw debug garbage {garbage:?} in {msg:?}"
        );
    }
    assert_eq!(err["error"]["retryable"], false, "{err}");

    // 2. Control characters are stripped and whitespace trimmed by ba_set_last_error.
    fs::write(
        cwd.path().join("ctrl.blood"),
        r#"use baku;

pub fn run(s: baku.Scene) fails { baku.BaError } {
    let _ = s
    fail baku.BaError { status: baku.BA_INVALID_ARGUMENT, said: "  bad\x1b[31m\x07value  " }
}
"#,
    )
    .unwrap();
    let ctrl = run_ba(
        &ba,
        &daemon,
        rt.path(),
        cwd.path(),
        &["run", "ctrl.blood", "--no-qa"],
    );
    assert!(!ctrl.status.success());
    let ctrl_err = parse_json_output(&ctrl);
    assert_eq!(
        ctrl_err["error"]["details"]["ba_last_error"], "bad[31mvalue",
        "{ctrl_err}"
    );
    let cmsg = ctrl_err["error"]["message"].as_str().unwrap_or("");
    assert_eq!(
        cmsg,
        "Blood script failed with BA_INVALID_ARGUMENT (1): bad[31mvalue"
    );
    assert!(
        !cmsg.contains('\u{1b}') && !cmsg.contains('\u{7}'),
        "{cmsg:?}"
    );
    assert_eq!(
        cmsg.trim(),
        cmsg,
        "message must not have stray outer whitespace"
    );

    // 3. Multiline/tabbed said survives intact (not flattened or truncated).
    fs::write(
        cwd.path().join("multiline.blood"),
        r#"use baku;

pub fn run(s: baku.Scene) fails { baku.BaError } {
    let _ = s
    fail baku.BaError { status: baku.BA_INVALID_ARGUMENT, said: "line one\n\tline two\r\nline three" }
}
"#,
    )
    .unwrap();
    let multi = run_ba(
        &ba,
        &daemon,
        rt.path(),
        cwd.path(),
        &["run", "multiline.blood", "--no-qa"],
    );
    assert!(!multi.status.success());
    let multi_err = parse_json_output(&multi);
    let expected_multi = "line one\n\tline two\r\nline three";
    assert_eq!(
        multi_err["error"]["details"]["ba_last_error"], expected_multi,
        "{multi_err}"
    );
    assert_eq!(
        multi_err["error"]["message"],
        format!("Blood script failed with BA_INVALID_ARGUMENT (1): {expected_multi}")
    );

    // 4. Empty said falls back to the status-only message with no stale cause.
    fs::write(
        cwd.path().join("status_only.blood"),
        r#"use baku;

pub fn run(s: baku.Scene) fails { baku.BaError } {
    let _ = s
    fail baku.BaError { status: baku.BA_INVALID_ARGUMENT }
}
"#,
    )
    .unwrap();
    let status_only = run_ba(
        &ba,
        &daemon,
        rt.path(),
        cwd.path(),
        &["run", "status_only.blood", "--no-qa"],
    );
    assert!(!status_only.status.success());
    let status_err = parse_json_output(&status_only);
    assert_eq!(status_err["error"]["code"], "SCRIPT_ERROR", "{status_err}");
    assert_eq!(
        status_err["error"]["details"]["ba_last_error"], "",
        "{status_err}"
    );
    assert_eq!(
        status_err["error"]["message"], "Blood script failed with BA_INVALID_ARGUMENT (1)",
        "{status_err}"
    );

    // 5. catch { BaError { status, said } } preserves both fields, default said is empty,
    //    and the happy path exits 0 without swallowing anything.
    fs::write(
        cwd.path().join("catch.blood"),
        r#"use baku;

fn boom() fails { baku.BaError } {
    fail baku.BaError { status: baku.BA_INVALID_ARGUMENT, said: "inner actionable cause" }
}

fn boom_empty() fails { baku.BaError } {
    fail baku.BaError { status: baku.BA_INVALID_ARGUMENT }
}

pub fn run(s: baku.Scene) fails { baku.BaError } {
    let _ = s
    let ok = try { boom()?; false } catch {
        baku.BaError { status, said } => status == baku.BA_INVALID_ARGUMENT && said == "inner actionable cause"
    }
    if !ok {
        fail baku.BaError { status: baku.BA_ENGINE, said: "catch lost BaError status or said" }
    }
    let ok2 = try { boom_empty()?; false } catch {
        baku.BaError { status, said } => status == baku.BA_INVALID_ARGUMENT && said == ""
    }
    if !ok2 {
        fail baku.BaError { status: baku.BA_ENGINE, said: "catch did not default said to empty" }
    }
}
"#,
    )
    .unwrap();
    let catch_out = run_ba(
        &ba,
        &daemon,
        rt.path(),
        cwd.path(),
        &["run", "catch.blood", "--no-qa"],
    );
    assert!(
        catch_out.status.success(),
        "catch probe failed: stdout={} stderr={}",
        String::from_utf8_lossy(&catch_out.stdout),
        String::from_utf8_lossy(&catch_out.stderr)
    );
}

#[cfg(unix)]
const UPDATE_SUMS: &str = include_str!("../../crates/ba-cli/src/update/dev39.sums");
#[cfg(unix)]
const UPDATE_SIG: &str = "5850a53fb436e58c1a95f8cf7ab159c2afcf6404bb2d3c89a00a0b00cd26f6128c9a6eae1551949f581eed031f31056c49e3ad3627e0922b90358f571949f60c";

#[cfg(unix)]
fn update_signature() -> Vec<u8> {
    (0..UPDATE_SIG.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(&UPDATE_SIG[i..i + 2], 16).unwrap())
        .collect()
}

#[cfg(unix)]
fn update_manifest(sig: &[u8]) -> Value {
    use sha2::{Digest, Sha256};
    let entry = |name: &str, hash: String, size: usize| {
        serde_json::json!({
            "size": size,
            "sha256": hash,
            "url": format!("/release/baku/files/{hash}/{name}")
        })
    };
    let mut targets = serde_json::json!({
        "sha256sums": entry(
            "SHA256SUMS",
            format!("{:x}", Sha256::digest(UPDATE_SUMS)),
            UPDATE_SUMS.len()
        ),
        "sha256sums-sig": entry(
            "SHA256SUMS.sig",
            format!("{:x}", Sha256::digest(sig)),
            sig.len()
        ),
    });
    for line in UPDATE_SUMS.lines().take(3) {
        let (hash, name) = line.split_once("  ").unwrap();
        let platform = name
            .strip_prefix("baku-0.0.0-dev-39-")
            .unwrap()
            .split('.')
            .next()
            .unwrap();
        targets[platform] = entry(name, hash.to_string(), 16);
    }
    serde_json::json!({
        "schema": 1,
        "app": "baku",
        "artifact": "cli",
        "channel": "dev",
        "release": {"version": "0.0.0-dev-39", "targets": targets}
    })
}

#[cfg(unix)]
fn seed_installed_release(prefix: &Path, version: &str, skill: &str) {
    let root = prefix.join("versions").join(version);
    fs::create_dir_all(root.join("bin")).unwrap();
    fs::create_dir_all(root.join("lib/cycles")).unwrap();
    fs::create_dir_all(root.join("skills/baku")).unwrap();
    fs::write(root.join("LICENSE"), "test license").unwrap();
    fs::write(root.join("skills/baku/SKILL.md"), skill).unwrap();
    for path in [
        root.join("bin/ba"),
        root.join("bin/ba-daemon"),
        root.join("lib/cycles/ba-cycles-worker"),
    ] {
        fs::write(path, b"#!/bin/sh\n").unwrap();
    }
}

#[cfg(unix)]
fn write_install_receipt(prefix: &Path, bin: &Path) {
    fs::write(
        prefix.join("install.json"),
        serde_json::to_vec(&serde_json::json!({
            "app": "baku",
            "artifact": "cli",
            "method": "direct",
            "channel": "dev",
            "root": prefix.display().to_string(),
            "install_dir": bin.display().to_string()
        }))
        .unwrap(),
    )
    .unwrap();
}

#[cfg(unix)]
#[test]
fn ux14_update_user_skill_symlinks_preserve_real_user_dirs_and_files() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    let home = root.join("home");
    let data = home.join(".local/share");
    let config = home.join(".config");
    let prefix = data.join("baku");
    let rt = root.join("runtime");
    for d in [&home, &data, &config, &rt] {
        fs::create_dir_all(d).unwrap();
    }
    seed_installed_release(&prefix, "0.0.0-dev-39", "v2 skill content");
    write_install_receipt(&prefix, &home.join(".local/bin"));
    ba_cli::update::install::point(&prefix, "0.0.0-dev-39", tempfile::tempdir().unwrap().path())
        .unwrap();

    let sig = update_signature();
    let manifest = update_manifest(&sig);
    let fetch = |url: &str| -> anyhow::Result<Box<dyn std::io::Read>> {
        let bytes: Vec<u8> = if url.ends_with("/dev.json") {
            serde_json::to_vec(&manifest)?
        } else if url.ends_with("/SHA256SUMS") {
            UPDATE_SUMS.as_bytes().to_vec()
        } else if url.ends_with("/SHA256SUMS.sig") {
            sig.clone()
        } else {
            anyhow::bail!("unexpected update fetch: {url}");
        };
        Ok(Box::new(std::io::Cursor::new(bytes)))
    };
    let parse_options = |prefix: &Path, bin: &Path| {
        ba_cli::update::Options::parse(&[
            "--prefix".to_owned(),
            prefix.display().to_string(),
            "--install-dir".to_owned(),
            bin.display().to_string(),
            "--channel".to_owned(),
            "dev".to_owned(),
        ])
        .unwrap()
    };

    let _lock = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _env = EnvGuard::new(&[
        ("HOME", Some(home.as_os_str())),
        ("XDG_DATA_HOME", Some(data.as_os_str())),
        ("XDG_CONFIG_HOME", Some(config.as_os_str())),
        ("BAKU_RUNTIME_DIR", Some(rt.as_os_str())),
        ("BAKU_PREFIX", None),
        ("BAKU_INSTALL", None),
    ]);
    let options = parse_options(&prefix, &home.join(".local/bin"));

    // 1. Fresh default-prefix check/update path links the bundled skill into opencode.
    let result = options.execute(&fetch).unwrap();
    assert_eq!(result["updated"], false, "{result}");
    assert_eq!(result["latest"], "0.0.0-dev-39", "{result}");
    assert_eq!(result["signature_verified"], true, "{result}");

    let prefix_skills = prefix.join("skills");
    let prefix_skills_meta = fs::symlink_metadata(&prefix_skills).unwrap();
    assert!(
        prefix_skills_meta.is_symlink(),
        "prefix/skills must be a symlink"
    );
    assert_eq!(
        fs::read_link(&prefix_skills).unwrap(),
        Path::new("current/skills")
    );
    assert_eq!(
        fs::read_to_string(prefix_skills.join("baku/SKILL.md")).unwrap(),
        "v2 skill content"
    );

    let expected_user_target = prefix.join("current/skills/baku");
    let oc_link = config.join("opencode/skills/baku");
    let oc_meta = fs::symlink_metadata(&oc_link).unwrap();
    assert!(oc_meta.is_symlink(), "opencode skills/baku must be symlink");
    assert_eq!(fs::read_link(&oc_link).unwrap(), expected_user_target);
    assert_eq!(
        fs::read_to_string(oc_link.join("SKILL.md")).unwrap(),
        "v2 skill content"
    );
    assert!(
        !home.join(".claude").exists(),
        "absent .claude dir must not be created"
    );

    // 2. Stale symlinks to an old release are atomically retargeted when .claude exists,
    //    while unrelated user symlinks/files stay untouched.
    let old_skill = prefix.join("versions/0.6.1/skills/baku");
    fs::create_dir_all(&old_skill).unwrap();
    fs::write(old_skill.join("SKILL.md"), "old skill content").unwrap();
    fs::remove_file(&oc_link).unwrap();
    std::os::unix::fs::symlink(&old_skill, &oc_link).unwrap();
    let alt_link = home.join(".claude/skills/baku");
    fs::create_dir_all(alt_link.parent().unwrap()).unwrap();
    std::os::unix::fs::symlink(&old_skill, &alt_link).unwrap();

    let skills_dir = config.join("opencode/skills");
    let unrelated_target = root.join("unrelated.txt");
    fs::write(&unrelated_target, "keep me").unwrap();
    let unrelated_link = skills_dir.join("other-skill");
    std::os::unix::fs::symlink(&unrelated_target, &unrelated_link).unwrap();
    let keep_file = skills_dir.join("keep.txt");
    fs::write(&keep_file, "keep file").unwrap();

    let result = options.execute(&fetch).unwrap();
    assert_eq!(result["updated"], false, "{result}");
    for link in [&oc_link, &alt_link] {
        let meta = fs::symlink_metadata(link).unwrap();
        assert!(
            meta.is_symlink(),
            "{} must remain a symlink",
            link.display()
        );
        assert_eq!(fs::read_link(link).unwrap(), expected_user_target);
        assert_eq!(
            fs::read_to_string(link.join("SKILL.md")).unwrap(),
            "v2 skill content"
        );
    }
    let unrelated_meta = fs::symlink_metadata(&unrelated_link).unwrap();
    assert!(unrelated_meta.is_symlink());
    assert_eq!(fs::read_link(&unrelated_link).unwrap(), unrelated_target);
    assert_eq!(fs::read_to_string(&unrelated_link).unwrap(), "keep me");
    assert_eq!(fs::read_to_string(&keep_file).unwrap(), "keep file");

    // 3. Real non-symlink user directory and user file are never deleted or overwritten.
    fs::remove_file(&oc_link).unwrap();
    fs::create_dir(&oc_link).unwrap();
    fs::write(oc_link.join("SKILL.md"), "user-custom").unwrap();
    fs::create_dir_all(oc_link.join("sub")).unwrap();
    fs::write(oc_link.join("sub/notes.txt"), "user notes").unwrap();
    fs::remove_file(&alt_link).unwrap();
    fs::write(&alt_link, "user file").unwrap();

    let result = options.execute(&fetch).unwrap();
    assert_eq!(result["updated"], false, "{result}");
    let oc_meta = fs::symlink_metadata(&oc_link).unwrap();
    assert!(
        oc_meta.is_dir() && !oc_meta.is_symlink(),
        "real dir was replaced"
    );
    assert_eq!(
        fs::read_to_string(oc_link.join("SKILL.md")).unwrap(),
        "user-custom"
    );
    assert_eq!(
        fs::read_to_string(oc_link.join("sub/notes.txt")).unwrap(),
        "user notes"
    );
    let alt_meta = fs::symlink_metadata(&alt_link).unwrap();
    assert!(
        alt_meta.is_file() && !alt_meta.is_symlink(),
        "user file was replaced"
    );
    assert_eq!(fs::read_to_string(&alt_link).unwrap(), "user file");
    assert_eq!(fs::read_to_string(&unrelated_link).unwrap(), "keep me");
    assert_eq!(fs::read_to_string(&keep_file).unwrap(), "keep file");

    // 4. A custom (non-default) prefix installs its own skills link but never touches $HOME.
    let other_home = root.join("other-home");
    let other_data = other_home.join(".local/share");
    let other_config = other_home.join(".config");
    let other_prefix = root.join("custom-baku");
    fs::create_dir_all(&other_home).unwrap();
    seed_installed_release(&other_prefix, "0.0.0-dev-39", "custom prefix skill");
    write_install_receipt(&other_prefix, &other_home.join(".local/bin"));
    ba_cli::update::install::point(
        &other_prefix,
        "0.0.0-dev-39",
        tempfile::tempdir().unwrap().path(),
    )
    .unwrap();
    {
        let _env2 = EnvGuard::new(&[
            ("HOME", Some(other_home.as_os_str())),
            ("XDG_DATA_HOME", Some(other_data.as_os_str())),
            ("XDG_CONFIG_HOME", Some(other_config.as_os_str())),
            ("BAKU_RUNTIME_DIR", Some(rt.as_os_str())),
        ]);
        let other_options = parse_options(&other_prefix, &other_home.join(".local/bin"));
        let result = other_options.execute(&fetch).unwrap();
        assert_eq!(result["updated"], false, "{result}");
        let meta = fs::symlink_metadata(other_prefix.join("skills")).unwrap();
        assert!(meta.is_symlink());
        assert!(
            !other_config.join("opencode").exists(),
            "custom prefix must not create user agent skill links"
        );
        assert!(
            !other_home.join(".claude").exists(),
            "custom prefix must not create .claude links"
        );
    }
    // Original real user directory survives all other-prefix activity.
    assert!(fs::symlink_metadata(&oc_link).unwrap().is_dir());
    assert_eq!(
        fs::read_to_string(oc_link.join("SKILL.md")).unwrap(),
        "user-custom"
    );
}
