//! End-to-end CLI + daemon coverage on real built binaries: macOS/Linux socket-path
//! resilience, warm stdin sessions, linked-master propagation, edit/image outputs and
//! the guide contract. Uses isolated runtime/state directories and short Unix socket roots.

use image::RgbImage;
use serde_json::Value;
use std::{
    env, fs,
    io::Write,
    path::{Path, PathBuf},
    process::{Command, Output, Stdio},
    sync::atomic::{AtomicU64, Ordering},
};

static TEMP_SEQ: AtomicU64 = AtomicU64::new(0);

struct TempRoot {
    path: PathBuf,
}

impl TempRoot {
    fn new(tag: &str) -> Self {
        let seq = TEMP_SEQ.fetch_add(1, Ordering::SeqCst);
        let path = PathBuf::from("/tmp").join(format!("baT21-{tag}-{}-{seq}", std::process::id()));
        let _ = fs::remove_dir_all(&path);
        fs::create_dir_all(&path).expect("create test root");
        Self { path }
    }

    fn exact_len(tag: &str, len: usize) -> Self {
        let seq = TEMP_SEQ.fetch_add(1, Ordering::SeqCst);
        let mut name = format!("{tag}{}-{seq}", std::process::id());
        let want = len - "/tmp/".len();
        assert!(name.len() <= want, "prefix too long for target length");
        while name.len() < want {
            name.push('x');
        }
        let path = PathBuf::from("/tmp").join(name);
        let encoded = path.as_os_str().as_encoded_bytes().len();
        assert_eq!(encoded, len, "exact root byte length");
        let _ = fs::remove_dir_all(&path);
        fs::create_dir_all(&path).expect("create exact test root");
        Self { path }
    }

    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TempRoot {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("tear lives directly under repo root")
        .to_path_buf()
}

fn find_bin(name: &str) -> PathBuf {
    let exe = format!("{name}{}", env::consts::EXE_SUFFIX);
    let mut dirs = Vec::new();
    if let Some(raw) = env::var_os("BA_TEAR_BIN_DIR").filter(|v| !v.is_empty()) {
        dirs.push(PathBuf::from(raw));
    }
    if let Some(raw) = env::var_os("CARGO_TARGET_DIR").filter(|v| !v.is_empty()) {
        dirs.push(PathBuf::from(raw).join("blood-host/bin"));
    }
    dirs.push(repo_root().join("target/blood-host/bin"));
    dirs.push(repo_root().join("dist/blood-host/bin"));
    for dir in dirs {
        let candidate = dir.join(&exe);
        if candidate.is_file() {
            return fs::canonicalize(&candidate).unwrap_or(candidate);
        }
    }
    panic!("could not locate '{name}' binary (set BA_TEAR_BIN_DIR)");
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

fn has_blood_compiler() -> bool {
    ba_commands::blood_compile::discover_blood().is_ok()
}

struct Cli {
    ba: PathBuf,
    daemon: PathBuf,
    runtime: PathBuf,
    state: PathBuf,
    cwd: PathBuf,
    lib_dir: Option<PathBuf>,
    edit_lib: Option<PathBuf>,
}

impl Cli {
    fn new(root: &Path, runtime_name: &str, work_name: &str) -> Self {
        let runtime = if runtime_name.is_empty() {
            root.to_path_buf()
        } else {
            root.join(runtime_name)
        };
        let state = root.join("state");
        let cwd = root.join(work_name);
        for d in [&runtime, &state, &cwd] {
            fs::create_dir_all(d).expect("create cli dir");
        }
        let ba = find_bin("ba");
        let daemon = find_bin("ba-daemon");
        let mut candidates = Vec::new();
        if let Some(parent) = ba.parent() {
            candidates.push(parent.join("lib"));
            if let Some(grand) = parent.parent() {
                candidates.push(grand.join("lib"));
            }
        }
        let lib_dir = candidates
            .into_iter()
            .find(|d| d.join("libba_ffi.so").is_file() || d.join("libba_ffi.dylib").is_file());
        Self {
            ba,
            daemon,
            runtime,
            state,
            cwd,
            lib_dir,
            edit_lib: find_edit_lib_dir(),
        }
    }

    fn command(&self, args: &[&str]) -> Command {
        let mut cmd = Command::new(&self.ba);
        cmd.current_dir(&self.cwd)
            .args(args)
            .env("BAKU_RUNTIME_DIR", &self.runtime)
            .env("BAKU_STATE_DIR", &self.state)
            .env("BAKU_DAEMON_BIN", &self.daemon)
            .env("BAKU_BLOOD_SDK", repo_root().join("bindings/blood"))
            .env("BA_OFFLINE", "1")
            .env("BAKU_GPU", "0")
            .env_remove("BAKU_SESSION")
            .env_remove("BAKU_SOCKET")
            .env_remove("BLOOD_CACHE_DIR")
            .env_remove("BAKU_EXTENSIONS")
            .env_remove("BAKU_SESSION_EXTENSIONS");
        if let Some(lib_dir) = &self.lib_dir {
            cmd.env("BAKU_LIB_DIR", lib_dir);
            for var in ["DYLD_LIBRARY_PATH", "LD_LIBRARY_PATH"] {
                let mut paths = env::var_os(var)
                    .map(|v| env::split_paths(&v).collect::<Vec<_>>())
                    .unwrap_or_default();
                if !paths.contains(lib_dir) {
                    paths.insert(0, lib_dir.clone());
                }
                if let Ok(joined) = env::join_paths(paths) {
                    cmd.env(var, joined);
                }
            }
        }
        if let Some(edit_lib) = &self.edit_lib {
            cmd.env("BAKU_EDIT_LIB_DIR", edit_lib);
        }
        cmd
    }

    fn run(&self, args: &[&str]) -> Output {
        self.command(args).output().expect("spawn ba")
    }

    fn run_stdin(&self, args: &[&str], input: &str) -> Output {
        let mut child = self
            .command(args)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .expect("spawn ba");
        child
            .stdin
            .take()
            .expect("stdin pipe")
            .write_all(input.as_bytes())
            .expect("write stdin");
        child.wait_with_output().expect("wait ba")
    }

    fn run_in(&self, dir: &Path, args: &[&str]) -> Output {
        let mut cmd = self.command(args);
        cmd.current_dir(dir);
        cmd.output().expect("spawn ba")
    }
}

fn assert_success(out: &Output, what: &str) {
    assert!(
        out.status.success(),
        "{what} failed: stdout={} stderr={}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
}

fn parse_json(out: &Output) -> Value {
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    serde_json::from_str(stdout.trim())
        .or_else(|_| serde_json::from_str(stderr.trim()))
        .unwrap_or_else(|e| {
            panic!("expected JSON output ({e}); stdout={stdout:?} stderr={stderr:?}")
        })
}

fn parse_stderr_json(out: &Output) -> Value {
    let stderr = String::from_utf8_lossy(&out.stderr);
    serde_json::from_str(stderr.trim())
        .unwrap_or_else(|e| panic!("expected JSON on stderr ({e}); stderr={stderr:?}"))
}

fn ok_json(out: Output, what: &str) -> Value {
    assert_success(&out, what);
    parse_json(&out)
}

struct SessionGuard<'a> {
    cli: &'a Cli,
    session: String,
    active: bool,
}

impl<'a> SessionGuard<'a> {
    fn new(cli: &'a Cli, session: &str) -> Self {
        Self {
            cli,
            session: session.to_owned(),
            active: true,
        }
    }

    fn finish(&mut self) {
        self.active = false;
    }
}

impl Drop for SessionGuard<'_> {
    fn drop(&mut self) {
        if self.active {
            let _ = self
                .cli
                .run(&["daemon", "stop", "--session", &self.session, "--kill"]);
        }
    }
}

fn guard_done(mut guard: SessionGuard<'_>) {
    guard.finish();
}

fn socket_len(path: &Path) -> usize {
    path.as_os_str().as_encoded_bytes().len()
}

fn find_sock_files(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            find_sock_files(&path, out);
        } else if path.extension().and_then(|e| e.to_str()) == Some("sock") {
            out.push(path);
        }
    }
}

fn write_png(path: &Path, rgb: [u8; 3], w: u32, h: u32) {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).expect("create png parent");
    }
    RgbImage::from_pixel(w, h, image::Rgb(rgb))
        .save(path)
        .expect("save png");
}

fn write_wav_tone(path: &Path, samples: u32) {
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
    for i in 0..samples {
        let phase = 2.0 * std::f32::consts::PI * 440.0 * i as f32 / sample_rate as f32;
        let sample = (phase.sin() * 0.25 * f32::from(i16::MAX)) as i16;
        buf.extend_from_slice(&sample.to_le_bytes());
    }
    fs::write(path, buf).expect("write wav");
}

fn png_dimensions(path: &Path) -> (u32, u32) {
    let img = image::open(path).unwrap_or_else(|e| panic!("open {}: {e}", path.display()));
    (img.width(), img.height())
}

fn mean_luma(path: &Path) -> f64 {
    let rgb = image::open(path).expect("open png").to_rgb8();
    let mut sum = 0u64;
    for px in rgb.pixels() {
        sum += u64::from(px[0]) + u64::from(px[1]) + u64::from(px[2]);
    }
    sum as f64 / (rgb.width() as f64 * rgb.height() as f64 * 3.0)
}

fn write_file(path: &Path, bytes: &[u8]) {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).expect("create parent");
    }
    fs::write(path, bytes).expect("write file");
}

#[test]
fn daemon_lifecycle_isolated_runtime_spaces_unicode_and_socket_path_limits() {
    // Isolated short runtime/work paths containing spaces and non-ASCII UTF-8.
    let root = TempRoot::new("life");
    let cli = Cli::new(root.path(), "rt space é 雪", "work space é 雪");
    let session = "s1";
    let guard = SessionGuard::new(&cli, session);
    let start = ok_json(
        cli.run(&["--session", session, "daemon", "start"]),
        "daemon start (spaces/unicode path)",
    );
    assert_eq!(start["session_id"], session);
    assert_eq!(start["running"], true);
    assert_eq!(start["healthy"], true);
    assert_eq!(start["status"], "running");
    assert!(start["pid"].as_u64().is_some_and(|pid| pid > 0), "{start}");
    assert!(
        start.get("token").is_none(),
        "status must not leak token: {start}"
    );
    let socket = PathBuf::from(start["socket_path"].as_str().expect("socket_path"));
    assert!(socket.exists(), "socket missing at {}", socket.display());
    assert!(
        socket_len(&socket) <= 100,
        "socket path {} is {} bytes",
        socket.display(),
        socket_len(&socket)
    );
    assert!(
        socket.starts_with(&cli.runtime),
        "socket outside isolated runtime: {}",
        socket.display()
    );

    let ping = ok_json(
        cli.run(&["--session", session, "session.ping"]),
        "session.ping",
    );
    assert_eq!(ping["pong"], true);
    assert_eq!(ping["session_id"], session);

    let via_socket = ok_json(
        cli.run(&["--socket", socket.to_str().unwrap(), "session.ping"]),
        "--socket session.ping",
    );
    assert_eq!(via_socket["pong"], true);

    let info = ok_json(
        cli.run(&["--session", session, "session.info"]),
        "session.info",
    );
    assert_eq!(info["session_id"], session, "{info}");
    assert_eq!(info["pid"], start["pid"], "{info}");
    let status = ok_json(
        cli.run(&["--session", session, "daemon", "status"]),
        "daemon status",
    );
    assert_eq!(status["pid"], start["pid"]);
    assert!(
        cli.runtime
            .join("sessions")
            .join(format!("{session}.json"))
            .is_file()
    );
    assert!(cli.state.is_dir(), "isolated BAKU_STATE_DIR was not used");

    let shutdown = ok_json(
        cli.run(&["--session", session, "session.shutdown"]),
        "session.shutdown",
    );
    assert_eq!(shutdown["bye"], true, "{shutdown}");
    assert_eq!(shutdown["exited"], true, "{shutdown}");
    assert_eq!(shutdown["session_id"], session, "{shutdown}");
    guard_done(guard);
    assert!(
        !socket.exists(),
        "socket not removed on shutdown: {}",
        socket.display()
    );
    let after = cli.run(&["--session", session, "status"]);
    assert!(!after.status.success(), "status succeeded after shutdown");
    let err = parse_json(&after);
    assert_eq!(err["error"]["code"], "NOT_FOUND", "{err}");
    assert_eq!(err["error"]["details"]["running"], false, "{err}");
    let list = ok_json(cli.run(&["daemon", "list"]), "daemon list");
    assert_eq!(list["count"], 0, "{list}");

    // Root long enough that sockets/<id>.sock exceeds the 100-byte limit: the hashed s/<hash>.sock
    // path must fit, bind, answer and shut down cleanly.
    let long_sid = "long-session-name";
    let long_root = TempRoot::exact_len("L", 74);
    let long_cli = Cli::new(long_root.path(), "", "w");
    assert_eq!(socket_len(&long_cli.runtime), 74);
    let plain = long_cli
        .runtime
        .join("sockets")
        .join(format!("{long_sid}.sock"));
    assert!(
        socket_len(&plain) > 100,
        "test fixture plain socket path must exceed limit"
    );
    let long_guard = SessionGuard::new(&long_cli, long_sid);
    let long_start = ok_json(
        long_cli.run(&["--session", long_sid, "daemon", "start"]),
        "daemon start long root",
    );
    let hashed_socket = PathBuf::from(long_start["socket_path"].as_str().expect("socket_path"));
    assert!(
        socket_len(&hashed_socket) <= 100,
        "hashed socket {} is {} bytes",
        hashed_socket.display(),
        socket_len(&hashed_socket)
    );
    assert_eq!(
        hashed_socket.parent().and_then(Path::file_name),
        Some(std::ffi::OsStr::new("s")),
        "expected hashed socket under s/: {}",
        hashed_socket.display()
    );
    assert!(hashed_socket.exists());
    let long_ping = ok_json(
        long_cli.run(&["--session", long_sid, "session.ping"]),
        "long-root session.ping",
    );
    assert_eq!(long_ping["pong"], true);
    let long_stop = ok_json(
        long_cli.run(&["--session", long_sid, "session.shutdown"]),
        "long-root shutdown",
    );
    assert_eq!(long_stop["exited"], true, "{long_stop}");
    guard_done(long_guard);
    assert!(
        !hashed_socket.exists(),
        "hashed socket leaked after shutdown"
    );

    // A root whose hashed socket path is itself over the limit must be refused before spawning.
    let over_root = TempRoot::exact_len("O", 77);
    let over_cli = Cli::new(over_root.path(), "", "w");
    assert_eq!(socket_len(&over_cli.runtime), 77);
    let over = over_cli.run(&["--session", long_sid, "daemon", "start"]);
    assert!(
        !over.status.success(),
        "over-long runtime root unexpectedly started"
    );
    let over_err = parse_json(&over);
    let msg = over_err["error"]["message"].as_str().unwrap_or("");
    assert!(
        msg.contains("over the 100-byte local socket path limit"),
        "expected socket limit error, got {over_err}"
    );
    assert!(
        msg.contains(&*over_cli.runtime.display().to_string()),
        "error must name the runtime root: {msg}"
    );
    assert!(
        !over_cli
            .runtime
            .join("sessions")
            .join(format!("{long_sid}.json"))
            .exists(),
        "refused start must not register a session"
    );
    let mut socks = Vec::new();
    find_sock_files(&over_cli.runtime, &mut socks);
    assert!(socks.is_empty(), "refused start left sockets: {socks:?}");
}

#[test]
fn warm_stdin_session_rounds_error_rollback_and_reset() {
    if !has_blood_compiler() {
        eprintln!("skipping warm stdin session test: blood compiler not found");
        return;
    }
    let root = TempRoot::new("warm");
    let cli = Cli::new(root.path(), "rt", "work");
    let session = "warm21";
    let guard = SessionGuard::new(&cli, session);

    let scene = r#"use baku;

pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let z = baku.arg_f32("z", 0.0)
    let mat = s.material("WarmClay", baku.pbr(0.6, 0.3, 0.2, 0.0, 0.5))?
    let _ = s.box("Hero", 1.0, 1.0, 1.0)?.at(0.0, 0.0, z)?.mat(mat)?
    s.light(baku.area(140.0, 1.4).at(-1.6, -1.5, 2.4).look_at(0.0, 0.0, 0.45))?
    s.shot(baku.Shot {
        frame: 0u32,
        name: "Main",
        camera: baku.camera(45.0).at(1.35, -2.65, 1.35).look_at(0.0, 0.0, 0.42),
    })?
    s.lint()?
}
"#;
    write_file(&cli.cwd.join("scene.blood"), scene.as_bytes());
    let r1 = ok_json(
        cli.run(&[
            "run",
            "scene.blood",
            "--session",
            session,
            "--preset",
            "workbench",
            "--device",
            "CPU",
            "--size",
            "160x120",
            "--render",
            "base.png",
            "--",
            "z=0.0",
        ]),
        "initial warm run",
    );
    assert_eq!(r1["qa"]["meshes"], 1, "{r1}");
    assert_eq!(r1["qa"]["materials"], 1, "{r1}");
    let status1 = ok_json(
        cli.run(&["--session", session, "daemon", "status"]),
        "daemon status after initial run",
    );
    let daemon_pid = status1["pid"].clone();
    assert!(daemon_pid.as_u64().is_some_and(|pid| pid > 0), "{status1}");
    let base_png = cli.cwd.join("base.png");
    assert_eq!(png_dimensions(&base_png), (160, 120));
    assert!(mean_luma(&base_png) > 5.0, "initial render was blank");

    let edit = r#"use baku;

pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let z = baku.arg_f32("z", 0.0)
    let _ = s.object("Hero")?.at(0.0, 0.0, z)?
    let mat = s.find_material("WarmClay")?
    let existing = s.find_object("Prop")?
    if existing is .None {
        let _ = s.box("Prop", 0.5, 0.5, 0.5)?.at(1.2, 0.0, 0.25)?.mat(mat)?
    }
    s.lint()?
}
"#;
    let r2 = ok_json(
        cli.run_stdin(
            &[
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
                "edit.png",
                "--",
                "z=1.5",
            ],
            edit,
        ),
        "stdin warm edit",
    );
    assert_eq!(r2["qa"]["meshes"], 2, "{r2}");
    assert_eq!(r2["qa"]["materials"], 1, "{r2}");
    let edit_png = cli.cwd.join("edit.png");
    assert_eq!(png_dimensions(&edit_png), (160, 120));
    assert_ne!(
        fs::read(&base_png).unwrap(),
        fs::read(&edit_png).unwrap(),
        "incremental stdin edit did not change the rendered frame"
    );

    // Re-running the same stdin source with a different argument reuses the compile cache.
    let r3 = ok_json(
        cli.run_stdin(
            &[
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
                "edit2.png",
                "--",
                "z=0.2",
            ],
            edit,
        ),
        "stdin warm edit second round",
    );
    assert_eq!(r3["qa"]["meshes"], 2, "{r3}");
    assert_eq!(
        r3["blood"]["cache_hit"], true,
        "expected warm compile cache hit: {r3}"
    );
    let status3 = ok_json(
        cli.run(&["--session", session, "daemon", "status"]),
        "daemon status after warm rounds",
    );
    assert_eq!(
        status3["pid"], daemon_pid,
        "warm session changed daemon pid"
    );

    // Failing edit must roll back every mutation (moved Hero, new material, new mesh).
    let failing = r#"use baku;

pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let _ = s.object("Hero")?.at(5.0, 5.0, 5.0)?
    let bad = s.material("TransientMat", baku.pbr(0.9, 0.1, 0.1, 0.0, 0.5))?
    let _ = s.box("Transient", 0.3, 0.3, 0.3)?.at(-2.0, 0.0, 0.2)?.mat(bad)?
    fail baku.BaError { status: baku.BA_INVALID_ARGUMENT, said: "intentional fixture failure" }
}
"#;
    let failed = cli.run_stdin(
        &[
            "run",
            "-",
            "--session",
            session,
            "--preset",
            "workbench",
            "--device",
            "CPU",
        ],
        failing,
    );
    assert!(
        !failed.status.success(),
        "failing edit unexpectedly succeeded"
    );
    let err = parse_json(&failed);
    assert_eq!(
        err["error"]["details"]["rolled_back"], true,
        "program.run failure must report a committed rollback: {err}"
    );
    assert!(
        err.to_string().contains("intentional fixture failure"),
        "expected script failure message, got {err}"
    );

    let verify = r#"use baku;

pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let hero = s.object("Hero")?
    let p = hero.pos()?
    if p[0] < -0.01 || p[0] > 0.01 || p[1] < -0.01 || p[1] > 0.01 || p[2] < 0.15 || p[2] > 0.25 {
        fail baku.BaError { status: baku.BA_ENGINE, said: "rollback did not restore Hero transform" }
    }
    let transient = s.find_object("Transient")?
    if transient is .Some(_) {
        fail baku.BaError { status: baku.BA_ENGINE, said: "rollback left Transient object" }
    }
    s.lint()?
}
"#;
    let checked = ok_json(
        cli.run_stdin(
            &[
                "run",
                "-",
                "--session",
                session,
                "--preset",
                "workbench",
                "--device",
                "CPU",
            ],
            verify,
        ),
        "post-rollback verification",
    );
    assert_eq!(checked["qa"]["meshes"], 2, "{checked}");
    assert_eq!(checked["qa"]["materials"], 1, "{checked}");
    let status_after_err = ok_json(
        cli.run(&["--session", session, "daemon", "status"]),
        "daemon status after rollback",
    );
    assert_eq!(status_after_err["pid"], daemon_pid);

    // --reset rebuilds the warm session from an empty scene.
    let reset_src = r#"use baku;

pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let mat = s.material("ResetClay", baku.pbr(0.2, 0.5, 0.7, 0.0, 0.4))?
    let _ = s.box("Solo", 1.0, 1.0, 1.0)?.at(0.0, 0.0, 0.5)?.mat(mat)?
    s.sky(0.12, 0.14, 0.18)?
    s.shot(baku.Shot {
        frame: 0u32,
        name: "Main",
        camera: baku.camera(45.0).at(1.35, -2.65, 1.35).look_at(0.0, 0.0, 0.42),
    })?
    s.lint()?
}
"#;
    let reset = ok_json(
        cli.run_stdin(
            &[
                "run",
                "-",
                "--session",
                session,
                "--reset",
                "--preset",
                "workbench",
                "--device",
                "CPU",
                "--render",
                "reset.png",
            ],
            reset_src,
        ),
        "--reset warm session",
    );
    assert_eq!(reset["qa"]["meshes"], 1, "{reset}");
    assert_eq!(reset["qa"]["materials"], 1, "{reset}");
    let reset_png = cli.cwd.join("reset.png");
    assert!(reset_png.is_file());
    let check_reset = r#"use baku;

pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let _ = s.object("Solo")?
    let old_hero = s.find_object("Hero")?
    if old_hero is .Some(_) {
        fail baku.BaError { status: baku.BA_ENGINE, said: "--reset kept Hero from old scene" }
    }
    let old_prop = s.find_object("Prop")?
    if old_prop is .Some(_) {
        fail baku.BaError { status: baku.BA_ENGINE, said: "--reset kept Prop from old scene" }
    }
    s.lint()?
}
"#;
    let after_reset = ok_json(
        cli.run_stdin(
            &[
                "run",
                "-",
                "--session",
                session,
                "--preset",
                "workbench",
                "--device",
                "CPU",
            ],
            check_reset,
        ),
        "post-reset verification",
    );
    assert_eq!(after_reset["qa"]["meshes"], 1, "{after_reset}");
    assert_eq!(after_reset["qa"]["materials"], 1, "{after_reset}");

    let shutdown = ok_json(
        cli.run(&["--session", session, "session.shutdown"]),
        "warm session shutdown",
    );
    assert_eq!(shutdown["exited"], true, "{shutdown}");
    guard_done(guard);
    let sock = cli.runtime.join("sockets").join(format!("{session}.sock"));
    assert!(!sock.exists(), "warm session socket leaked");
    let list = ok_json(
        cli.run(&["daemon", "list"]),
        "daemon list after warm shutdown",
    );
    assert_eq!(list["count"], 0, "{list}");
}

#[test]
fn link_asset_cli_master_override_save_mutate_reopen_propagates() {
    if !has_blood_compiler() {
        eprintln!("skipping link_asset CLI test: blood compiler not found");
        return;
    }
    let root = TempRoot::new("link");
    let cli = Cli::new(root.path(), "rt", "work");
    let assets = cli.cwd.join("assets");
    let shots = cli.cwd.join("shots");
    fs::create_dir_all(&assets).unwrap();
    fs::create_dir_all(&shots).unwrap();
    let master_blend = assets.join("master.blend");
    let shot_blend = shots.join("shot.blend");

    let build_master = r#"use baku;

pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let r = baku.arg_f32("r", 0.05)
    let g = baku.arg_f32("g", 0.15)
    let b = baku.arg_f32("b", 0.92)
    let sx = baku.arg_f32("sx", 1.0)
    let sy = baku.arg_f32("sy", 1.0)
    let sz = baku.arg_f32("sz", 1.0)
    let mat = s.material("HeroMat", baku.pbr(r, g, b, 0.0, 0.4))?
    let _ = s.box("Hero", sx, sy, sz)?.at(0.0, 0.0, 0.5)?.mat(mat)?
    s.save_blend_current("master.blend")?
}
"#;
    write_file(&assets.join("build_master.blood"), build_master.as_bytes());

    let build_shot = r#"use baku;

pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    s.sky(0.12, 0.14, 0.18)?
    let parts = s.link_asset("../assets/master.blend", "Hero", true)?
    if parts.len() == 0 {
        fail baku.BaError { status: baku.BA_ENGINE, said: "link_asset returned no linked objects" }
    }
    let _ = parts[0].at(0.4, 0.0, 0.5)?
    s.light(baku.sun(3.0, 0.05).at(2.0, -3.0, 4.0).look_at(0.4, 0.0, 0.6))?
    s.shot(baku.Shot {
        frame: 0u32,
        name: "Main",
        camera: baku.camera(40.0).at(0.4, -4.0, 1.5).look_at(0.4, 0.0, 0.6),
    })?
    s.lint()?
}
"#;
    write_file(&shots.join("build_shot.blood"), build_shot.as_bytes());

    let reopen = r#"use baku;

pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let _ = s
    let reopened = baku.Scene.open_native("shot.blend")?
    let hero = reopened.object("Hero")?
    let ex = baku.arg_f32("x", 0.4)
    let ew = baku.arg_f32("w", 1.0)
    let eh = baku.arg_f32("h", 1.0)
    let ed = baku.arg_f32("d", 1.0)
    let cr = baku.arg_f32("cr", 0.05)
    let cg = baku.arg_f32("cg", 0.15)
    let cb = baku.arg_f32("cb", 0.92)
    let p = hero.pos()?
    if p[0] < ex - 0.05 || p[0] > ex + 0.05 || p[1] < -0.05 || p[1] > 0.05 {
        fail baku.BaError { status: baku.BA_ENGINE, said: "local override position lost on reopen" }
    }
    let bounds = hero.bounds()?
    let size = bounds.size()
    if size[0] < ew - 0.05 || size[0] > ew + 0.05
        || size[1] < eh - 0.05 || size[1] > eh + 0.05
        || size[2] < ed - 0.05 || size[2] > ed + 0.05 {
        fail baku.BaError { status: baku.BA_ENGINE, said: "master mesh geometry did not propagate on reopen" }
    }
    let slots = hero.material_slots()?
    let found = false
    for slot in slots {
        if slot is .Some(mat) {
            let col = mat.get_base_color()?
            if col[0] < cr - 0.05 || col[0] > cr + 0.05
                || col[1] < cg - 0.05 || col[1] > cg + 0.05
                || col[2] < cb - 0.05 || col[2] > cb + 0.05 {
                fail baku.BaError { status: baku.BA_ENGINE, said: "master material colour did not propagate on reopen" }
            }
            found = true
        }
    }
    if !found {
        fail baku.BaError { status: baku.BA_ENGINE, said: "linked Hero has no material slot after reopen" }
    }
    let film = baku.Film {
        width: 128u32,
        height: 96u32,
        samples: 1u32,
        engine: "WORKBENCH",
        device: "CPU",
    }
    reopened.render(film, "reopen.png", 0u32)?
}
"#;
    write_file(&shots.join("reopen.blood"), reopen.as_bytes());

    // Author the initial master: blue 1x1x1 Hero.
    ok_json(
        cli.run_in(
            &assets,
            &[
                "run",
                "build_master.blood",
                "--",
                "r=0.05",
                "g=0.15",
                "b=0.92",
                "sx=1.0",
                "sy=1.0",
                "sz=1.0",
            ],
        ),
        "author initial master.blend",
    );
    assert!(master_blend.is_file(), "master.blend missing");

    // Link with override in a fresh shot and move the override.
    let built = ok_json(
        cli.run_in(&shots, &["run", "build_shot.blood", "--save", "shot.blend"]),
        "build linked shot.blend",
    );
    assert_eq!(built["ok"], true, "{built}");
    assert!(shot_blend.is_file(), "shot.blend missing");
    let shot_bytes_before = fs::read(&shot_blend).unwrap();
    assert!(!shot_bytes_before.is_empty());

    // Reopen before master mutation: blue pixels, override position and 1x1x1 geometry.
    ok_json(
        cli.run_in(
            &shots,
            &[
                "run",
                "reopen.blood",
                "--",
                "x=0.4",
                "w=1.0",
                "h=1.0",
                "d=1.0",
                "cr=0.05",
                "cg=0.15",
                "cb=0.92",
            ],
        ),
        "reopen before master edit",
    );
    let before_render = shots.join("reopen.png");
    assert_eq!(png_dimensions(&before_render), (128, 96));
    assert!(
        mean_luma(&before_render) > 5.0,
        "before master edit render was blank"
    );
    fs::copy(&before_render, shots.join("before.png")).unwrap();

    // Mutate ONLY assets/master.blend: red material and 2.2 x 1.0 x 1.6 geometry.
    ok_json(
        cli.run_in(
            &assets,
            &[
                "run",
                "build_master.blood",
                "--",
                "r=0.95",
                "g=0.05",
                "b=0.05",
                "sx=2.2",
                "sy=1.0",
                "sz=1.6",
            ],
        ),
        "mutate master.blend",
    );

    // Reopen the untouched shot.blend in a fresh CLI process; geometry, material colour and
    // the local override must all reflect/retain their owners.
    ok_json(
        cli.run_in(
            &shots,
            &[
                "run",
                "reopen.blood",
                "--",
                "x=0.4",
                "w=2.2",
                "h=1.0",
                "d=1.6",
                "cr=0.95",
                "cg=0.05",
                "cb=0.05",
            ],
        ),
        "reopen after master mutation",
    );
    let after_render = shots.join("reopen.png");
    assert_eq!(png_dimensions(&after_render), (128, 96));
    assert!(
        mean_luma(&after_render) > 5.0,
        "after master edit render was blank"
    );
    assert_ne!(
        fs::read(shots.join("before.png")).unwrap(),
        fs::read(&after_render).unwrap(),
        "master mutation did not change linked render"
    );
    assert_eq!(
        fs::read(&shot_blend).unwrap(),
        shot_bytes_before,
        "reopening must not rewrite shot.blend"
    );

    // A fresh ephemeral daemon was used for each run; nothing should remain live.
    let list = ok_json(cli.run(&["daemon", "list"]), "daemon list after link test");
    assert_eq!(list["count"], 0, "{list}");
}

#[test]
fn edit_cli_contact_sheet_video_audio_and_image_outputs() {
    let root = TempRoot::new("edit");
    let cli = Cli::new(root.path(), "rt", "work");
    let frames = cli.cwd.join("frames");
    fs::create_dir_all(&frames).unwrap();
    let colors = [
        [250u8, 20, 20],
        [20, 240, 20],
        [20, 20, 240],
        [240, 240, 20],
    ];
    for (i, rgb) in colors.iter().enumerate() {
        write_png(&frames.join(format!("frame_{i:04}.png")), *rgb, 80, 60);
    }
    let wav = cli.cwd.join("voice.wav");
    write_wav_tone(&wav, 12_000);

    // Contact sheet via image glob, 2x2 grid with labels.
    let sheet = ok_json(
        cli.run(&[
            "edit",
            "sheet",
            "--project",
            ".",
            "--images",
            "frames/*.png",
            "--cols",
            "2",
            "--rows",
            "2",
            "--labels",
            "--out",
            "contact.png",
        ]),
        "ba edit sheet",
    );
    assert_eq!(sheet["cols"], 2, "{sheet}");
    assert_eq!(sheet["rows"], 2, "{sheet}");
    assert_eq!(sheet["tiles"], 4, "{sheet}");
    let sheet_w = sheet["width"].as_u64().expect("width") as u32;
    let sheet_h = sheet["height"].as_u64().expect("height") as u32;
    assert!(
        sheet_w > 160 && sheet_h > 120,
        "unexpected sheet size {sheet_w}x{sheet_h}"
    );
    let contact_png = cli.cwd.join("contact.png");
    assert!(contact_png.is_file());
    assert!(fs::metadata(&contact_png).unwrap().len() > 0);
    assert_eq!(png_dimensions(&contact_png), (sheet_w, sheet_h));
    let contact = image::open(&contact_png).unwrap().to_rgb8();
    let count = |pred: &dyn Fn([u8; 3]) -> bool| -> usize {
        contact.pixels().filter(|p| pred(p.0)).count()
    };
    assert!(
        count(&|p| p[0] > 180 && p[1] < 80 && p[2] < 80) > 1000,
        "red tile missing"
    );
    assert!(
        count(&|p| p[1] > 180 && p[0] < 80 && p[2] < 80) > 1000,
        "green tile missing"
    );
    assert!(
        count(&|p| p[2] > 180 && p[0] < 80 && p[1] < 80) > 1000,
        "blue tile missing"
    );
    assert!(
        count(&|p| p[0] > 180 && p[1] > 180 && p[2] < 80) > 1000,
        "yellow tile missing"
    );

    // Standalone image resize via the real CLI, asserting dimensions and preserved colour.
    let resized = ok_json(
        cli.run(&[
            "image",
            "resize",
            "frames/frame_0000.png",
            "resized.png",
            "--width",
            "40",
            "--height",
            "30",
        ]),
        "ba image resize",
    );
    assert_eq!(resized["width"], 40, "{resized}");
    assert_eq!(resized["height"], 30, "{resized}");
    assert_eq!(resized["source_width"], 80, "{resized}");
    assert_eq!(resized["source_height"], 60, "{resized}");
    let resized_png = cli.cwd.join("resized.png");
    assert_eq!(png_dimensions(&resized_png), (40, 30));
    let resized_img = image::open(&resized_png).unwrap().to_rgb8();
    let [rr, rg, rb] = resized_img.get_pixel(20, 15).0;
    assert!(
        rr > 180 && rg < 80 && rb < 80,
        "resized pixel lost red fill: {rr},{rg},{rb}"
    );

    // Audio stem + mastering ops through typed ba edit subcommands (pure project state).
    ok_json(
        cli.run(&[
            "edit",
            "init",
            "--project",
            "audio_proj",
            "--fps",
            "24",
            "--size",
            "80x60",
        ]),
        "ba edit init",
    );
    fs::create_dir_all(cli.cwd.join("audio_proj")).unwrap();
    fs::copy(&wav, cli.cwd.join("audio_proj/voice.wav")).unwrap();
    ok_json(
        cli.run(&[
            "edit",
            "stem",
            "set",
            "--project",
            "audio_proj",
            "--id",
            "vo",
            "--role",
            "dialogue",
            "--source",
            "voice.wav",
            "--gain-db",
            "-3",
            "--fade-in-ms",
            "5",
        ]),
        "ba edit stem set",
    );
    ok_json(
        cli.run(&[
            "edit",
            "master",
            "--project",
            "audio_proj",
            "--lufs",
            "-16",
            "--true-peak",
            "-1.5",
        ]),
        "ba edit master",
    );
    let mix = ok_json(
        cli.run(&["edit", "get", "--project", "audio_proj", "--mix"]),
        "ba edit get --mix",
    );
    let stems = mix["stems"].as_array().expect("stems array");
    assert_eq!(stems.len(), 1, "{mix}");
    assert_eq!(stems[0]["id"], "vo", "{mix}");
    assert_eq!(stems[0]["samples"], 12_000, "{mix}");
    assert!(
        stems[0]["source"]
            .as_str()
            .is_some_and(|s| s.starts_with("media/blobs/")),
        "stem source should be an immutable media blob: {mix}"
    );
    assert_eq!(
        mix["mastering"]["loudness_lufs"], -16.0,
        "mastering did not retain -16 LUFS: {mix}"
    );
    assert_eq!(mix["mastering"]["true_peak_dbtp"], -1.5, "{mix}");

    let Some(_edit_lib) = &cli.edit_lib else {
        eprintln!("skipping MP4 encode check: BAKU_EDIT_LIB_DIR / bundled edit codecs not found");
        return;
    };

    // Conform 4 frames + real 48 kHz tone into an MP4, verify and inspect it.
    ok_json(
        cli.run(&[
            "edit",
            "conform",
            "--project",
            "reel",
            "--images",
            "frames/*.png",
            "--size",
            "80x60",
            "--fps",
            "24",
            "--audio",
            "voice.wav",
            "--out",
            "shot.mp4",
        ]),
        "ba edit conform",
    );
    let mp4 = cli.cwd.join("shot.mp4");
    assert!(
        mp4.is_file() && fs::metadata(&mp4).unwrap().len() > 0,
        "missing shot.mp4"
    );
    ok_json(
        cli.run(&["edit", "verify", "--project", "reel"]),
        "ba edit verify",
    );
    fs::copy(&mp4, cli.cwd.join("reel/shot.mp4")).expect("copy mp4 into project");
    let inspected = ok_json(
        cli.run(&[
            "edit",
            "inspect",
            "--project",
            "reel",
            "--audio",
            "shot.mp4",
        ]),
        "ba edit inspect --audio",
    );
    assert_eq!(inspected["sample_rate"], 48_000, "{inspected}");
    assert_eq!(inspected["channels"], 2, "{inspected}");
    assert_eq!(
        inspected["samples"], 8_000,
        "expected 4 frames at 24 fps = 8000 samples: {inspected}"
    );
    let seconds = inspected["seconds"].as_f64().expect("seconds");
    assert!(
        (seconds - 4.0 / 24.0).abs() < 1e-4,
        "unexpected seconds {seconds}"
    );
}

fn guide_command(ba: &Path, root: &Path, cwd: &Path, ext_dir: &Path) -> Command {
    let mut cmd = Command::new(ba);
    let home = root.join("home");
    let xdg = root.join("xdg");
    let runtime = root.join("rt");
    let state = root.join("state");
    for d in [&home, &xdg, &runtime, &state, ext_dir] {
        fs::create_dir_all(d).expect("create guide sandbox dir");
    }
    cmd.current_dir(cwd)
        .env_clear()
        .env("PATH", "/usr/bin:/bin")
        .env("HOME", &home)
        .env("XDG_DATA_HOME", &xdg)
        .env("XDG_CONFIG_HOME", root.join("xdg-config"))
        .env("BA_EXTENSIONS_DIR", ext_dir)
        .env("BAKU_RUNTIME_DIR", &runtime)
        .env("BAKU_STATE_DIR", &state)
        .env("BA_OFFLINE", "1");
    cmd
}

fn guide_run(ba: &Path, root: &Path, cwd: &Path, ext_dir: &Path, args: &[&str]) -> Output {
    guide_command(ba, root, cwd, ext_dir)
        .args(args)
        .output()
        .expect("spawn ba guide")
}

#[test]
fn guide_cli_contract_compact_sections_search_and_traversal_rejection() {
    let ba = find_bin("ba");
    let root = TempRoot::new("guide");
    let cwd = root.path().join("project");
    fs::create_dir_all(&cwd).unwrap();
    let ext_dir = root.path().join("extensions");
    fs::create_dir_all(&ext_dir).unwrap();

    // Bare guide stays a compact index (<= 2560 bytes) and lists the sections.
    let bare = guide_run(&ba, root.path(), &cwd, &ext_dir, &["guide"]);
    assert_success(&bare, "bare ba guide");
    assert!(
        bare.stderr.is_empty(),
        "bare guide wrote stderr: {:?}",
        bare.stderr
    );
    let bare_len = bare.stdout.len();
    assert!(
        (200..=2560).contains(&bare_len),
        "bare ba guide is {bare_len} bytes (limit 2560)"
    );
    let bare_text = String::from_utf8(bare.stdout).expect("utf8");
    assert!(bare_text.contains("Guide sections"), "{bare_text}");
    assert!(bare_text.contains("ba guide"), "{bare_text}");

    let list = guide_run(&ba, root.path(), &cwd, &ext_dir, &["guide", "--list"]);
    assert_success(&list, "ba guide --list");
    let list_text = String::from_utf8(list.stdout).expect("utf8");
    for section in ["run", "edit", "shape", "assets", "scene", "all"] {
        assert!(
            list_text.contains(section),
            "manifest missing {section}: {list_text}"
        );
    }

    // Section lookups and aliases return real content for the requested topic.
    let assets = guide_run(&ba, root.path(), &cwd, &ext_dir, &["guide", "assets"]);
    assert_success(&assets, "ba guide assets");
    let assets_text = String::from_utf8(assets.stdout).expect("utf8");
    assert!(assets_text.contains("s.link_asset"), "{assets_text}");
    assert!(assets_text.contains("make_override"), "{assets_text}");
    let asset_alias = guide_run(&ba, root.path(), &cwd, &ext_dir, &["guide", "asset"]);
    assert_success(&asset_alias, "ba guide asset alias");
    assert_eq!(
        assets_text,
        String::from_utf8(asset_alias.stdout).expect("utf8")
    );

    let run_sec = guide_run(&ba, root.path(), &cwd, &ext_dir, &["guide", "run"]);
    assert_success(&run_sec, "ba guide run");
    let run_text = String::from_utf8(run_sec.stdout).expect("utf8");
    assert!(
        run_text.contains("ba run -") || run_text.contains("stdin"),
        "{run_text}"
    );
    assert!(
        run_text.contains("--reset") || run_text.contains("session"),
        "{run_text}"
    );

    let edit_sec = guide_run(&ba, root.path(), &cwd, &ext_dir, &["guide", "edit"]);
    assert_success(&edit_sec, "ba guide edit");
    let edit_text = String::from_utf8(edit_sec.stdout).expect("utf8");
    assert!(
        edit_text.contains("conform") && edit_text.contains("sheet"),
        "{edit_text}"
    );

    let all = guide_run(&ba, root.path(), &cwd, &ext_dir, &["guide", "all"]);
    assert_success(&all, "ba guide all");
    let all_text = String::from_utf8(all.stdout).expect("utf8");
    assert!(
        all_text.len() > assets_text.len() * 3,
        "ba guide all too small"
    );
    assert!(
        all_text.contains("s.link_asset"),
        "all missing assets section"
    );

    // Built-in search hits the help index; unmatched queries exit 3.
    let builtin_search = guide_run(
        &ba,
        root.path(),
        &cwd,
        &ext_dir,
        &["guide", "--search", "shallow_water"],
    );
    assert_success(&builtin_search, "ba guide --search builtin");
    let builtin_text = String::from_utf8(builtin_search.stdout).expect("utf8");
    assert!(builtin_text.contains("fluid.solve"), "{builtin_text}");
    assert!(builtin_text.contains("shallow_water"), "{builtin_text}");

    let miss = guide_run(
        &ba,
        root.path(),
        &cwd,
        &ext_dir,
        &["guide", "--search", "zzqx991vkp"],
    );
    assert_eq!(
        miss.status.code(),
        Some(3),
        "unmatched --search must exit 3"
    );
    assert!(
        String::from_utf8_lossy(&miss.stdout).contains("no match"),
        "unexpected miss output: {}",
        String::from_utf8_lossy(&miss.stdout)
    );

    // Install an extension guide with a unique token and decoys outside its root.
    let ext = ext_dir.join("demo.ext");
    let core_body = "# Demo Extension\n\nLean core overview.\n";
    let poses_body = "# Poses\n\nUse `zqv712pose` for relaxed stance.\n";
    write_file(&ext.join("GUIDE.md"), core_body.as_bytes());
    write_file(&ext.join("guides/poses.md"), poses_body.as_bytes());
    write_file(&ext.join("escape.md"), b"# INSIDE_ESCAPE_DECOY\n");
    write_file(&ext_dir.join("escape.md"), b"# OUTSIDE_ESCAPE_DECOY\n");
    let secret = root.path().join("TOPSECRET_LEAK.md");
    write_file(&secret, b"# TOP_SECRET_LEAK_MARKER\n");

    let root_guide = guide_run(&ba, root.path(), &cwd, &ext_dir, &["guide", "demo.ext"]);
    assert_success(&root_guide, "ba guide extension root");
    let root_text = String::from_utf8(root_guide.stdout).expect("utf8");
    assert!(root_text.contains("Lean core overview."), "{root_text}");
    assert!(
        root_text.contains("Topics (run: ba guide demo.ext <topic>): poses"),
        "{root_text}"
    );
    assert!(
        !root_text.contains("TOPSECRET_LEAK_MARKER"),
        "traversal leaked secret"
    );
    assert!(
        !root_text.contains("INSIDE_ESCAPE_DECOY"),
        "escaped decoy was read"
    );

    let poses = guide_run(
        &ba,
        root.path(),
        &cwd,
        &ext_dir,
        &["guide", "demo.ext", "poses"],
    );
    assert_success(&poses, "ba guide extension topic");
    assert_eq!(poses.stdout, poses_body.as_bytes());

    let ext_search = guide_run(
        &ba,
        root.path(),
        &cwd,
        &ext_dir,
        &["guide", "--search", "zqv712pose"],
    );
    assert_success(&ext_search, "ba guide --search extension");
    let ext_search_text = String::from_utf8(ext_search.stdout).expect("utf8");
    assert!(
        ext_search_text.contains("ba guide demo.ext poses\textension-guide\t"),
        "{ext_search_text}"
    );
    assert!(ext_search_text.contains("zqv712pose"), "{ext_search_text}");

    // Unknown topic names what was asked for and lists available sections.
    let unknown = guide_run(
        &ba,
        root.path(),
        &cwd,
        &ext_dir,
        &["guide", "no.such.topic"],
    );
    assert_eq!(unknown.status.code(), Some(2), "unknown topic exit code");
    assert!(unknown.stdout.is_empty(), "unknown topic wrote stdout");
    let unknown_err = parse_stderr_json(&unknown);
    assert_eq!(unknown_err["ok"], false);
    assert_eq!(unknown_err["error"]["code"], "UNKNOWN_COMMAND");
    assert_eq!(
        unknown_err["error"]["message"],
        "no guide topic or command is named 'no.such.topic'"
    );
    let hint = unknown_err["error"]["fix_hint"].as_str().unwrap_or("");
    assert!(
        hint.contains("Sections: run, edit,"),
        "hint missing sections: {hint}"
    );
    assert!(
        hint.contains("ba guide --list"),
        "hint missing discovery: {hint}"
    );

    // Top-level and extension path traversal attempts must be rejected without reading files.
    for bad in [
        "../TOPSECRET_LEAK",
        "../../etc/passwd",
        "demo.ext/../escape",
    ] {
        let out = guide_run(&ba, root.path(), &cwd, &ext_dir, &["guide", bad]);
        assert_eq!(out.status.code(), Some(2), "bad query {bad} must exit 2");
        assert!(out.stdout.is_empty(), "bad query {bad} wrote stdout");
        let raw = format!(
            "{}{}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
        assert!(
            !raw.contains("TOPSECRET_LEAK_MARKER"),
            "secret leaked for {bad}"
        );
        let err = parse_stderr_json(&out);
        assert_eq!(err["error"]["code"], "UNKNOWN_COMMAND", "{bad}: {err}");
    }
    let mut bad_topics = vec!["../TOPSECRET_LEAK", "sub/poses", "..\\escape", "nope"];
    #[cfg(unix)]
    {
        std::os::unix::fs::symlink(&secret, ext.join("guides/leak.md"))
            .expect("symlink escaping subguide");
        bad_topics.push("leak");
    }
    for topic in bad_topics {
        let out = guide_run(
            &ba,
            root.path(),
            &cwd,
            &ext_dir,
            &["guide", "demo.ext", topic],
        );
        assert_eq!(out.status.code(), Some(2), "bad topic {topic} must exit 2");
        assert!(out.stdout.is_empty(), "bad topic {topic} wrote stdout");
        let raw = format!(
            "{}{}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
        assert!(
            !raw.contains("TOPSECRET_LEAK_MARKER"),
            "secret leaked for topic {topic}"
        );
        let err = parse_stderr_json(&out);
        assert_eq!(
            err["error"]["code"], "UNKNOWN_COMMAND",
            "topic {topic}: {err}"
        );
        assert_eq!(
            err["error"]["message"],
            format!("extension 'demo.ext' has no guide topic '{topic}'")
        );
        assert!(
            err["error"]["fix_hint"]
                .as_str()
                .unwrap_or("")
                .contains("Valid topics for demo.ext: poses"),
            "bad topic {topic} hint: {err}"
        );
    }
    // Also verify direct path-like extension id lookup cannot escape the extension directory.
    for bad in ["demo.ext/escape", "demo.ext\\escape", ".."] {
        let out = guide_run(&ba, root.path(), &cwd, &ext_dir, &["guide", bad]);
        assert_eq!(
            out.status.code(),
            Some(2),
            "bad ext query {bad} must exit 2"
        );
        assert!(out.stdout.is_empty(), "bad ext query {bad} wrote stdout");
    }
}
