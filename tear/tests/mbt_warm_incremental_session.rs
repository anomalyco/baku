//! Adversarial warm incremental \`ba run -\` stdin session coverage:
//! ten-round object/material/light preservation, atomic rollback on compile, runtime-op
//! and trap failures, \`--reset\` isolation, boundary stdin payloads, and concurrent or
//! interleaved isolated sessions.
#![cfg(unix)]

use serde_json::Value;
use std::{
    env, fs,
    io::Write,
    path::{Path, PathBuf},
    process::{Child, Command, Output, Stdio},
    thread,
    time::{Duration, Instant},
};

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("tear lives directly under repo root")
        .to_path_buf()
}

fn exe_name(name: &str) -> String {
    format!("{name}{}", env::consts::EXE_SUFFIX)
}

fn find_bin(name: &str, env_keys: &[&str]) -> Option<PathBuf> {
    if let Some(raw) = env::var_os("BA_TEAR_BIN_DIR").filter(|v| !v.is_empty()) {
        let dir = PathBuf::from(raw);
        let cand = dir.join(exe_name(name));
        assert!(
            cand.is_file(),
            "BA_TEAR_BIN_DIR={} has no {}",
            dir.display(),
            exe_name(name)
        );
        return Some(fs::canonicalize(&cand).unwrap_or(cand));
    }
    for key in env_keys {
        if let Some(raw) = env::var_os(key).filter(|v| !v.is_empty()) {
            let p = PathBuf::from(raw);
            assert!(p.is_file(), "{key} points to missing file: {}", p.display());
            return Some(fs::canonicalize(&p).unwrap_or(p));
        }
    }
    let exe = exe_name(name);
    let root = repo_root();
    let mut dirs = Vec::new();
    if let Some(td) = env::var_os("CARGO_TARGET_DIR").filter(|v| !v.is_empty()) {
        let td = PathBuf::from(td);
        dirs.push(td.join("debug"));
        dirs.push(td.join("release"));
    }
    dirs.push(root.join("target/debug"));
    dirs.push(root.join("target/release"));
    for dir in dirs {
        let cand = dir.join(&exe);
        if cand.is_file() {
            return Some(fs::canonicalize(&cand).unwrap_or(cand));
        }
    }
    None
}

#[derive(Clone)]
struct Paths {
    ba: PathBuf,
    daemon: PathBuf,
    blood: PathBuf,
    sdk: PathBuf,
    runtime: PathBuf,
    state: PathBuf,
    config: PathBuf,
    cwd: PathBuf,
}

impl Paths {
    fn command(&self, program: &Path) -> Command {
        let mut cmd = Command::new(program);
        cmd.current_dir(&self.cwd)
            .env("BAKU_RUNTIME_DIR", &self.runtime)
            .env("BAKU_STATE_DIR", &self.state)
            .env("XDG_CONFIG_HOME", &self.config)
            .env("BAKU_DAEMON_BIN", &self.daemon)
            .env("BAKU_BLOOD_SDK", &self.sdk)
            .env("BLOOD", &self.blood)
            .env("BA_OFFLINE", "1")
            .env("BAKU_GPU", "0")
            .env_remove("BAKU_SESSION")
            .env_remove("BAKU_SOCKET")
            .env_remove("BAKU_TOKEN")
            .env_remove("BAKU_DAEMON")
            .env_remove("BA_NATIVE")
            .env_remove("BLOOD_CACHE_DIR")
            .env_remove("BAKU_EXTENSIONS")
            .env_remove("BAKU_SESSION_EXTENSIONS")
            .env_remove("BAKU_EXTENSIONS_DIR");
        cmd
    }
}

struct TestEnv {
    paths: Paths,
    _runtime: tempfile::TempDir,
    _work: tempfile::TempDir,
}

impl TestEnv {
    fn require(label: &str) -> Option<Self> {
        let Some(ba) = find_bin("ba", &["BA_NATIVE_CLI", "BA_BIN"]) else {
            eprintln!("skip {label}: ba binary not built");
            return None;
        };
        let Some(daemon) = find_bin("ba-daemon", &["BAKU_DAEMON_BIN", "BA_DAEMON_BIN"]) else {
            eprintln!("skip {label}: ba-daemon binary not built");
            return None;
        };
        let Ok(blood) = ba_commands::blood_compile::discover_blood() else {
            eprintln!("skip {label}: blood compiler not found");
            return None;
        };
        let sdk = repo_root().join("bindings/blood");
        assert!(
            sdk.join("baku.blood").is_file(),
            "missing Blood SDK at {}",
            sdk.display()
        );
        let runtime = tempfile::Builder::new()
            .prefix("bawrt")
            .tempdir_in("/tmp")
            .expect("short runtime tempdir");
        let work = tempfile::Builder::new()
            .prefix("bawin")
            .tempdir()
            .expect("work tempdir");
        let state = work.path().join("state");
        let config = work.path().join("cfg");
        let cwd = work.path().join("cwd");
        for dir in [&state, &config, &cwd] {
            fs::create_dir_all(dir).expect("create isolated dir");
        }
        let paths = Paths {
            ba: fs::canonicalize(&ba).unwrap_or(ba),
            daemon: fs::canonicalize(&daemon).unwrap_or(daemon),
            blood: fs::canonicalize(&blood).unwrap_or(blood),
            sdk: fs::canonicalize(&sdk).unwrap_or(sdk),
            runtime: runtime.path().to_path_buf(),
            state,
            config,
            cwd,
        };
        Some(Self {
            paths,
            _runtime: runtime,
            _work: work,
        })
    }

    fn session(&self, name: &str) -> SessionHandle {
        SessionHandle {
            paths: self.paths.clone(),
            session: name.to_owned(),
            stopped: false,
        }
    }
}

struct SessionHandle {
    paths: Paths,
    session: String,
    stopped: bool,
}

impl SessionHandle {
    fn spawn_stdin(&self, script: &str, extra: &[&str]) -> Child {
        let mut cmd = self.paths.command(&self.paths.ba);
        cmd.args(["run", "-", "--session", &self.session])
            .args(extra)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        let mut child = cmd.spawn().expect("spawn ba run -");
        {
            let mut stdin = child.stdin.take().expect("ba run - stdin pipe");
            stdin
                .write_all(script.as_bytes())
                .expect("write ba run - stdin");
        }
        child
    }

    fn run_stdin(&self, script: &str, extra: &[&str]) -> Output {
        let child = self.spawn_stdin(script, extra);
        child.wait_with_output().expect("wait ba run -")
    }

    fn cli(&self, args: &[&str]) -> Output {
        let mut cmd = self.paths.command(&self.paths.ba);
        cmd.arg("--session")
            .arg(&self.session)
            .args(args)
            .stdin(Stdio::null())
            .output()
            .expect("spawn ba cli")
    }

    fn ok_json(&self, args: &[&str], label: &str) -> Value {
        let out = self.cli(args);
        assert!(
            out.status.success(),
            "{label}: ba {args:?} failed ({}): stdout={} stderr={}",
            out.status,
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
        parse_json_output(&out)
    }

    fn info(&self, label: &str) -> Value {
        self.ok_json(&["session.info", "--digest"], label)
    }

    fn inspect(&self, label: &str) -> Value {
        self.ok_json(&["scene.inspect", "--detail"], label)
    }

    fn overview(&self, label: &str) -> Value {
        self.ok_json(&["scene.inspect"], label)
    }

    fn object_inspect(&self, name: &str, label: &str) -> Value {
        self.ok_json(&["scene.object_inspect", "--name", name], label)
    }

    fn shutdown(&mut self) -> Output {
        let out = self.cli(&["session.shutdown"]);
        if out.status.success() {
            self.stopped = true;
        }
        out
    }
}

impl Drop for SessionHandle {
    fn drop(&mut self) {
        if self.stopped {
            return;
        }
        let _ = self
            .paths
            .command(&self.paths.ba)
            .args([
                "daemon",
                "stop",
                "--session",
                &self.session,
                "--runtime-dir",
            ])
            .arg(&self.paths.runtime)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status();
        let mgr = ba_supervisor::SessionManager::new(
            Some(self.paths.runtime.clone()),
            Default::default(),
        );
        let _ = mgr.stop_with(&self.session, true);
        let life = ba_supervisor::life_lock_path(&self.paths.runtime, &self.session);
        let live = ba_supervisor::probe(&life);
        if live.is_alive()
            && let Some(pid) = live.pid()
        {
            // SAFETY: pid belongs to this test session's live life-lock holder.
            unsafe {
                libc::kill(pid as libc::pid_t, libc::SIGKILL);
            }
            let deadline = Instant::now() + Duration::from_secs(2);
            while Instant::now() < deadline && ba_supervisor::probe(&life).is_alive() {
                thread::sleep(Duration::from_millis(20));
            }
        }
        let _ = fs::remove_file(&life);
        let _ = fs::remove_file(ba_supervisor::socket_path_for(
            &self.paths.runtime,
            &self.session,
        ));
    }
}

fn parse_json_output(out: &Output) -> Value {
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    serde_json::from_str(stdout.trim())
        .or_else(|_| serde_json::from_str(stderr.trim()))
        .unwrap_or_else(|e| {
            panic!("expected JSON output ({e}): stdout={stdout:?} stderr={stderr:?}")
        })
}

fn assert_run_ok(out: &Output, label: &str) -> Value {
    assert!(
        out.status.success(),
        "{label}: ba run - failed ({}): stdout={} stderr={}",
        out.status,
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    parse_json_output(out)
}

fn assert_run_failed(out: &Output, label: &str) -> Value {
    assert!(
        !out.status.success(),
        "{label}: ba run - unexpectedly succeeded: stdout={} stderr={}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    let value = parse_json_output(out);
    assert_eq!(value["ok"], false, "{label}: error envelope {value}");
    value
}

fn assert_session_clean(paths: &Paths, session: &str, label: &str) {
    let socket = ba_supervisor::socket_path_for(&paths.runtime, session);
    assert!(
        !socket.exists(),
        "{label}: socket still exists at {}",
        socket.display()
    );
    let life = ba_supervisor::life_lock_path(&paths.runtime, session);
    assert!(
        !ba_supervisor::probe(&life).is_alive(),
        "{label}: life lock still alive at {}",
        life.display()
    );
    let record = paths
        .runtime
        .join("sessions")
        .join(format!("{session}.json"));
    assert!(
        !record.exists(),
        "{label}: session record still exists at {}",
        record.display()
    );
}

fn assert_shutdown_clean(session: &mut SessionHandle, label: &str) {
    let out = session.shutdown();
    assert!(
        out.status.success(),
        "{label}: session.shutdown failed: stdout={} stderr={}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    assert_session_clean(&session.paths, &session.session, label);
    let after = session.cli(&["session.info"]);
    assert!(
        !after.status.success(),
        "{label}: session.info after shutdown unexpectedly succeeded"
    );
    let value = parse_json_output(&after);
    assert_eq!(value["error"]["code"], "NOT_FOUND", "{label}: {value}");
}

fn blood_str(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for ch in s.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            other => out.push(other),
        }
    }
    out.push('"');
    out
}

fn fnum(value: f64) -> String {
    let mut s = format!("{value:.4}");
    while s.ends_with('0') {
        s.pop();
    }
    if s.ends_with('.') {
        s.push('0');
    }
    if s == "-0.0" {
        s = "0.0".to_owned();
    }
    s
}

fn push_line(out: &mut String, line: &str) {
    out.push_str(line);
    out.push('\n');
}

fn push_component_asserts(out: &mut String, var: &str, expected: &[f64], tol: f64) {
    for (index, value) in expected.iter().enumerate() {
        push_line(
            out,
            &format!(
                "    assert {var}[{index}] > {} && {var}[{index}] < {}",
                fnum(value - tol),
                fnum(value + tol)
            ),
        );
    }
}

fn push_scalar_assert(out: &mut String, expr: &str, expected: f64, tol: f64) {
    push_line(
        out,
        &format!(
            "    assert ({expr}) > {} && ({expr}) < {}",
            fnum(expected - tol),
            fnum(expected + tol)
        ),
    );
}

fn push_material_asserts(
    out: &mut String,
    tag: u32,
    name: &str,
    base: [f64; 3],
    roughness: f64,
    metallic: f64,
) {
    push_line(
        out,
        &format!("    let m{tag} = s.find_material({})?", blood_str(name)),
    );
    push_line(out, &format!("    let c{tag} = m{tag}.get_base_color()?"));
    push_component_asserts(out, &format!("c{tag}"), &base, 0.002);
    push_line(
        out,
        &format!("    assert c{tag}[3] > 0.998 && c{tag}[3] < 1.002"),
    );
    push_line(out, &format!("    let r{tag} = m{tag}.get_roughness()?"));
    push_scalar_assert(out, &format!("r{tag}"), roughness, 0.002);
    push_line(out, &format!("    let mt{tag} = m{tag}.get_metallic()?"));
    push_scalar_assert(out, &format!("mt{tag}"), metallic, 0.002);
}

fn push_light_asserts(out: &mut String, tag: u32, name: &str, energy: f64, color: [f64; 3]) {
    push_line(
        out,
        &format!("    let l{tag} = s.find_light({})?", blood_str(name)),
    );
    push_line(out, &format!("    let le{tag} = l{tag}.get_energy()?"));
    push_scalar_assert(out, &format!("le{tag}"), energy, 0.05);
    push_line(out, &format!("    let lc{tag} = l{tag}.get_color()?"));
    push_component_asserts(out, &format!("lc{tag}"), &color, 0.01);
}

fn push_object_asserts(
    out: &mut String,
    tag: u32,
    name: &str,
    pos: [f64; 3],
    rot: [f64; 3],
    scale: [f64; 3],
) {
    push_line(
        out,
        &format!("    let o{tag} = s.object({})?", blood_str(name)),
    );
    push_line(out, &format!("    let p{tag} = o{tag}.pos()?"));
    push_component_asserts(out, &format!("p{tag}"), &pos, 0.002);
    push_line(out, &format!("    let ro{tag} = o{tag}.rotation()?"));
    push_component_asserts(out, &format!("ro{tag}"), &rot, 0.002);
    push_line(out, &format!("    let sc{tag} = o{tag}.scale_vec()?"));
    push_component_asserts(out, &format!("sc{tag}"), &scale, 0.002);
}

fn assert_vec3(value: &Value, expected: [f64; 3], tol: f64, label: &str) {
    let arr = value
        .as_array()
        .unwrap_or_else(|| panic!("{label}: expected 3-vector, got {value}"));
    assert_eq!(arr.len(), 3, "{label}: expected 3-vector, got {value}");
    for (index, (actual, want)) in arr.iter().zip(expected).enumerate() {
        let got = actual
            .as_f64()
            .unwrap_or_else(|| panic!("{label}[{index}]: non-number {actual}"));
        assert!(
            (got - want).abs() <= tol,
            "{label}[{index}]: got {got}, expected {want} (tol {tol})"
        );
    }
}

fn assert_scalar(value: &Value, expected: f64, tol: f64, label: &str) {
    let got = value
        .as_f64()
        .unwrap_or_else(|| panic!("{label}: non-number {value}"));
    assert!(
        (got - expected).abs() <= tol,
        "{label}: got {got}, expected {expected} (tol {tol})"
    );
}

fn find_object_row<'a>(detail: &'a Value, name: &str) -> &'a Value {
    let rows = detail["objects"]
        .as_array()
        .unwrap_or_else(|| panic!("scene.inspect has no objects rows: {detail}"));
    let mut matching = rows.iter().filter(|row| row["name"].as_str() == Some(name));
    let first = matching
        .next()
        .unwrap_or_else(|| panic!("object '{name}' missing from scene.inspect: {detail}"));
    assert!(
        matching.next().is_none(),
        "object '{name}' appears more than once in scene.inspect"
    );
    first
}

fn material_names(inspect: &Value) -> Vec<String> {
    let entries = inspect["materials"]
        .as_array()
        .unwrap_or_else(|| panic!("scene.inspect has no materials list: {inspect}"));
    entries
        .iter()
        .map(|entry| {
            entry
                .as_str()
                .map(str::to_owned)
                .or_else(|| entry["name"].as_str().map(str::to_owned))
                .unwrap_or_else(|| panic!("material entry without a name: {entry}"))
        })
        .collect()
}

fn assert_material_names(inspect: &Value, expected: &[String], label: &str) {
    let mut names = material_names(inspect);
    names.sort();
    let mut want = expected.to_vec();
    want.sort();
    assert_eq!(names, want, "{label}: material list mismatch");
}

fn assert_row_materials(row: &Value, expected: &[&str], label: &str) {
    let names: Vec<&str> = row["materials"]
        .as_array()
        .unwrap_or_else(|| panic!("{label}: row has no materials array: {row}"))
        .iter()
        .filter_map(Value::as_str)
        .collect();
    assert_eq!(names, expected, "{label}: material slot mismatch");
}

fn pid(info: &Value) -> u64 {
    info["pid"].as_u64().expect("session.info pid")
}

fn generation(info: &Value) -> u64 {
    info["producer_generation"]
        .as_u64()
        .expect("session.info producer_generation")
}

fn assert_png_non_black(path: &Path, label: &str) -> Vec<u8> {
    assert!(path.is_file(), "{label}: missing render {}", path.display());
    assert!(
        fs::metadata(path).expect("render metadata").len() > 0,
        "{label}: empty render {}",
        path.display()
    );
    let image = image::open(path)
        .unwrap_or_else(|e| panic!("{label}: decode {}: {e}", path.display()))
        .to_rgba8();
    assert_eq!(image.dimensions(), (160, 120), "{label}: dimensions");
    let max = image
        .pixels()
        .map(|pixel| pixel[0].max(pixel[1]).max(pixel[2]))
        .max()
        .unwrap_or(0);
    let min = image
        .pixels()
        .map(|pixel| pixel[0].min(pixel[1]).min(pixel[2]))
        .min()
        .unwrap_or(255);
    assert!(
        max > 8,
        "{label}: render is black or near-black (max channel {max})"
    );
    assert!(
        max > min,
        "{label}: render is a single flat color (all channels {max})"
    );
    image.into_raw()
}

fn diff_pixels(before: &[u8], after: &[u8], label: &str) -> usize {
    assert_eq!(before.len(), after.len(), "{label}: size mismatch");
    let (before_px, before_rest) = before.as_chunks::<4>();
    let (after_px, after_rest) = after.as_chunks::<4>();
    assert!(
        before_rest.is_empty() && after_rest.is_empty(),
        "{label}: RGBA buffers are not pixel-aligned"
    );
    before_px
        .iter()
        .zip(after_px)
        .filter(|(a, b)| a != b)
        .count()
}

fn check_render_artifact(envelope: &Value, label: &str) {
    let render = &envelope["artifacts"]["render"];
    assert_eq!(render["width"], 160, "{label}: render artifact {render}");
    assert_eq!(render["height"], 120, "{label}: render artifact {render}");
    assert_eq!(render["is_blank"], false, "{label}: blank render {render}");
    assert!(
        render["mean_luma"].as_f64().unwrap_or(0.0) > 0.0,
        "{label}: render mean_luma missing/zero: {render}"
    );
    let path = render["path"]
        .as_str()
        .unwrap_or_else(|| panic!("{label}: render artifact path missing: {render}"));
    assert!(
        Path::new(path).is_file(),
        "{label}: render artifact path does not exist: {path}"
    );
}

const ROUNDS: u32 = 10;

fn obj1_pos(n: u32) -> [f64; 3] {
    let t = f64::from(n);
    [-2.5 + 0.15 * t, -0.5 + 0.1 * t, 0.4 + 0.05 * t]
}

fn obj1_rot(n: u32) -> [f64; 3] {
    [0.0, 0.0, 0.05 * f64::from(n)]
}

fn obj1_scale(n: u32) -> [f64; 3] {
    let t = f64::from(n);
    [1.0 + 0.02 * t, 1.0, 1.0 - 0.01 * t]
}

fn obj1_dims() -> [f64; 3] {
    [1.0, 0.8, 0.6]
}

fn obj_new_pos(n: u32) -> [f64; 3] {
    let t = f64::from(n);
    [-3.0 + 0.6 * t, -1.0 + 0.15 * t, 0.3]
}

fn obj_new_dims(n: u32) -> [f64; 3] {
    [1.0 + 0.05 * f64::from(n), 0.7, 0.5]
}

fn mat1_base(n: u32) -> [f64; 3] {
    let t = f64::from(n);
    [0.05 * t, 0.5, 1.0 - 0.03 * t]
}

fn mat1_rough(n: u32) -> f64 {
    0.1 * f64::from(n)
}

fn mat1_metal(n: u32) -> f64 {
    0.02 * f64::from(n)
}

fn new_mat(n: u32) -> ([f64; 3], f64, f64) {
    let t = f64::from(n);
    ([0.02 * t, 0.04 * t, 0.06 * t], 0.03 * t, 0.01 * t)
}

fn light_energy(n: u32) -> f64 {
    110.0 + 10.0 * f64::from(n - 1)
}

fn light_pos(n: u32) -> [f64; 3] {
    let t = f64::from(n);
    [-1.5 + 0.4 * t, 2.0, 3.0 + 0.1 * t]
}

fn light_color(n: u32) -> [f64; 3] {
    let t = f64::from(n);
    [0.1 * t, 1.0 - 0.05 * t, 0.2 + 0.03 * t]
}

fn first_light_color(n: u32) -> [f64; 3] {
    let t = f64::from(n);
    [0.85 - 0.05 * t, 0.15 + 0.04 * t, 0.25 + 0.025 * t]
}

fn round_script(n: u32, first_light: &str) -> String {
    let mut src = String::from(
        "use baku;\n\npub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {\n",
    );
    if n == 1 {
        push_line(&mut src, "    s.sky(0.08, 0.09, 0.11)?");
        let base = mat1_base(1);
        push_line(
            &mut src,
            &format!(
                "    let mat = s.material(\"MatR1\", baku.pbr({}, {}, {}, {}, {}))?",
                fnum(base[0]),
                fnum(base[1]),
                fnum(base[2]),
                fnum(mat1_metal(1)),
                fnum(mat1_rough(1))
            ),
        );
        let dims = obj1_dims();
        let pos = obj1_pos(1);
        let rot = obj1_rot(1);
        let scale = obj1_scale(1);
        push_line(
            &mut src,
            &format!(
                "    let _ = s.box(\"ObjR1\", {}, {}, {})?.at({}, {}, {})?.rot({}, {}, {})?.scale({}, {}, {})?.mat(mat)?",
                fnum(dims[0]),
                fnum(dims[1]),
                fnum(dims[2]),
                fnum(pos[0]),
                fnum(pos[1]),
                fnum(pos[2]),
                fnum(rot[0]),
                fnum(rot[1]),
                fnum(rot[2]),
                fnum(scale[0]),
                fnum(scale[1]),
                fnum(scale[2])
            ),
        );
        let color = first_light_color(1);
        let pos = light_pos(1);
        push_line(
            &mut src,
            &format!(
                "    let _ = s.light(baku.point({}, {}).at({}, {}, {}).color({}, {}, {}))?",
                fnum(light_energy(1)),
                fnum(0.35),
                fnum(pos[0]),
                fnum(pos[1]),
                fnum(pos[2]),
                fnum(color[0]),
                fnum(color[1]),
                fnum(color[2])
            ),
        );
        push_line(
            &mut src,
            "    s.shot(baku.Shot { frame: 0u32, name: \"WarmCam\", camera: baku.camera(38.0).at(0.0, -6.0, 2.0).look_at(0.0, 0.0, 0.5) })?",
        );
    } else {
        let pos = obj1_pos(n);
        let rot = obj1_rot(n);
        let scale = obj1_scale(n);
        push_line(
            &mut src,
            &format!(
                "    let _ = s.object(\"ObjR1\")?.at({}, {}, {})?.rot({}, {}, {})?.scale({}, {}, {})?",
                fnum(pos[0]),
                fnum(pos[1]),
                fnum(pos[2]),
                fnum(rot[0]),
                fnum(rot[1]),
                fnum(rot[2]),
                fnum(scale[0]),
                fnum(scale[1]),
                fnum(scale[2])
            ),
        );
        let base = mat1_base(n);
        push_line(
            &mut src,
            &format!(
                "    let _ = s.find_material(\"MatR1\")?.set_base_color({}, {}, {})?.set_roughness({})?.set_metallic({})?",
                fnum(base[0]),
                fnum(base[1]),
                fnum(base[2]),
                fnum(mat1_rough(n)),
                fnum(mat1_metal(n))
            ),
        );
        let (base, rough, metal) = new_mat(n);
        push_line(
            &mut src,
            &format!(
                "    let mat = s.material(\"MatR{n}\", baku.pbr({}, {}, {}, {}, {}))?",
                fnum(base[0]),
                fnum(base[1]),
                fnum(base[2]),
                fnum(metal),
                fnum(rough)
            ),
        );
        let dims = obj_new_dims(n);
        let pos = obj_new_pos(n);
        push_line(
            &mut src,
            &format!(
                "    let _ = s.box(\"ObjR{n}\", {}, {}, {})?.at({}, {}, {})?.mat(mat)?",
                fnum(dims[0]),
                fnum(dims[1]),
                fnum(dims[2]),
                fnum(pos[0]),
                fnum(pos[1]),
                fnum(pos[2])
            ),
        );
        let color = first_light_color(n);
        push_line(
            &mut src,
            &format!(
                "    let _ = s.find_light({})?.color({}, {}, {})?",
                blood_str(first_light),
                fnum(color[0]),
                fnum(color[1]),
                fnum(color[2])
            ),
        );
        let color = light_color(n);
        let pos = light_pos(n);
        push_line(
            &mut src,
            &format!(
                "    let _ = s.light(baku.point({}, {}).at({}, {}, {}).color({}, {}, {}))?",
                fnum(light_energy(n)),
                fnum(0.35),
                fnum(pos[0]),
                fnum(pos[1]),
                fnum(pos[2]),
                fnum(color[0]),
                fnum(color[1]),
                fnum(color[2])
            ),
        );
    }
    push_line(&mut src, "    s.lint()?");
    push_line(&mut src, "}");
    src
}

fn round_bbox(k: u32, final_round: u32) -> ([f64; 3], [f64; 3]) {
    let (center, half, rot) = if k == 1 {
        let dims = obj1_dims();
        let scale = obj1_scale(final_round);
        (
            obj1_pos(final_round),
            [
                dims[0] * scale[0] * 0.5,
                dims[1] * scale[1] * 0.5,
                dims[2] * scale[2] * 0.5,
            ],
            obj1_rot(final_round)[2],
        )
    } else {
        let dims = obj_new_dims(k);
        (
            obj_new_pos(k),
            [dims[0] * 0.5, dims[1] * 0.5, dims[2] * 0.5],
            0.0,
        )
    };
    let (sin, cos) = rot.sin_cos();
    let ex = half[0] * cos.abs() + half[1] * sin.abs();
    let ey = half[0] * sin.abs() + half[1] * cos.abs();
    let ez = half[2];
    (
        [center[0] - ex, center[1] - ey, center[2] - ez],
        [center[0] + ex, center[1] + ey, center[2] + ez],
    )
}

fn assert_round_state(
    detail: &Value,
    round: u32,
    light_names: &[String],
    camera_name: &str,
    label: &str,
) {
    let rows = detail["objects"]
        .as_array()
        .unwrap_or_else(|| panic!("{label}: no objects rows: {detail}"));
    assert_eq!(
        rows.len() as u32,
        2 * round + 1,
        "{label}: expected {round} meshes, {round} lights and 1 camera; rows={rows:?}"
    );
    let expected_mats: Vec<String> = (1..=round).map(|k| format!("MatR{k}")).collect();
    assert_material_names(detail, &expected_mats, label);

    for k in 1..=round {
        let name = format!("ObjR{k}");
        let row = find_object_row(detail, &name);
        assert_eq!(row["type"], "MESH", "{label}: {name} type");
        let material = format!("MatR{k}");
        assert_row_materials(row, &[material.as_str()], &format!("{label}: {name}"));
        let (pos, rot, scale) = if k == 1 {
            (obj1_pos(round), obj1_rot(round), obj1_scale(round))
        } else {
            (obj_new_pos(k), [0.0; 3], [1.0; 3])
        };
        assert_vec3(
            &row["location"],
            pos,
            1e-3,
            &format!("{label}: {name} location"),
        );
        assert_vec3(
            &row["rotation_euler"],
            rot,
            1e-3,
            &format!("{label}: {name} rotation"),
        );
        assert_vec3(
            &row["scale"],
            scale,
            1e-3,
            &format!("{label}: {name} scale"),
        );
    }

    let light_rows: Vec<&Value> = rows.iter().filter(|row| row["type"] == "LIGHT").collect();
    assert_eq!(light_rows.len() as u32, round, "{label}: light row count");
    assert_eq!(
        light_names.len() as u32,
        round,
        "{label}: tracked light count"
    );
    for (index, light_name) in light_names.iter().enumerate() {
        let k = index as u32 + 1;
        let row = find_object_row(detail, light_name);
        assert_eq!(row["type"], "LIGHT", "{label}: {light_name}");
        assert_eq!(row["data"]["type"], "POINT", "{label}: {light_name} type");
        assert_scalar(
            &row["data"]["energy"],
            light_energy(k),
            0.05,
            &format!("{label}: {light_name} energy"),
        );
        let color = if k == 1 {
            first_light_color(round)
        } else {
            light_color(k)
        };
        assert_vec3(
            &row["data"]["color"],
            color,
            0.01,
            &format!("{label}: {light_name} color"),
        );
        assert_vec3(
            &row["location"],
            light_pos(k),
            1e-3,
            &format!("{label}: {light_name} location"),
        );
    }

    let camera_rows: Vec<&Value> = rows.iter().filter(|row| row["type"] == "CAMERA").collect();
    assert_eq!(camera_rows.len(), 1, "{label}: camera count");
    assert_eq!(
        camera_rows[0]["name"].as_str(),
        Some(camera_name),
        "{label}: camera name"
    );
    assert_eq!(
        camera_rows[0]["data"]["type"], "PERSP",
        "{label}: camera type"
    );
    assert_scalar(
        &camera_rows[0]["data"]["lens"],
        38.0,
        0.01,
        &format!("{label}: camera lens"),
    );
    assert_vec3(
        &camera_rows[0]["location"],
        [0.0, -6.0, 2.0],
        1e-3,
        &format!("{label}: camera location"),
    );
}

fn round_probe_script(light_names: &[String]) -> String {
    let mut src = String::from(
        "use baku;\n\npub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {\n",
    );
    push_line(&mut src, "    let info = s.scene_info()?");
    push_line(&mut src, "    assert info.mesh_count == 10u32");
    push_line(&mut src, "    assert info.material_count == 10u32");
    push_line(&mut src, "    assert info.light_count == 10u32");
    push_line(&mut src, "    assert info.camera_count == 1u32");
    push_line(&mut src, "    assert s.materials()?.len() == 10u64");
    push_line(&mut src, "    assert s.lights()?.len() == 10u64");
    push_line(&mut src, "    assert s.cameras()?.len() == 1u64");
    push_material_asserts(
        &mut src,
        1,
        "MatR1",
        mat1_base(ROUNDS),
        mat1_rough(ROUNDS),
        mat1_metal(ROUNDS),
    );
    for k in 2..=ROUNDS {
        let (base, rough, metal) = new_mat(k);
        push_material_asserts(&mut src, k, &format!("MatR{k}"), base, rough, metal);
    }
    for (index, name) in light_names.iter().enumerate() {
        let k = index as u32 + 1;
        let color = if k == 1 {
            first_light_color(ROUNDS)
        } else {
            light_color(k)
        };
        push_light_asserts(&mut src, k, name, light_energy(k), color);
    }
    push_line(&mut src, "    let cams = s.cameras()?");
    push_line(&mut src, "    let lens = cams[0].get_lens()?");
    push_line(&mut src, "    assert lens > 37.99 && lens < 38.01");
    push_line(&mut src, "    let cam_pos = cams[0].pos()?");
    push_component_asserts(&mut src, "cam_pos", &[0.0, -6.0, 2.0], 0.002);
    for k in 1..=ROUNDS {
        let (pos, rot, scale) = if k == 1 {
            (obj1_pos(ROUNDS), obj1_rot(ROUNDS), obj1_scale(ROUNDS))
        } else {
            (obj_new_pos(k), [0.0; 3], [1.0; 3])
        };
        push_object_asserts(&mut src, k, &format!("ObjR{k}"), pos, rot, scale);
    }
    push_line(&mut src, "    s.lint()?");
    push_line(&mut src, "}");
    src
}

#[test]
fn warm_stdin_ten_rounds_preserve_scene_and_render_updates() {
    let label = "warm_stdin_ten_rounds";
    let Some(env) = TestEnv::require(label) else {
        return;
    };
    let mut session = env.session("warm10");
    let mut light_names: Vec<String> = Vec::new();
    let mut camera_name: Option<String> = None;
    let mut baseline_pid: Option<u64> = None;
    let mut last_generation: Option<u64> = None;
    let mut renders = Vec::new();

    for round in 1..=ROUNDS {
        let render_path = format!("warm_round_{round}.png");
        let extra_storage: Vec<String> = if round == 1 || round == 5 || round == ROUNDS {
            vec![
                "--preset".into(),
                "workbench".into(),
                "--device".into(),
                "CPU".into(),
                "--size".into(),
                "160x120".into(),
                "--render".into(),
                render_path.clone(),
            ]
        } else {
            Vec::new()
        };
        let extra: Vec<&str> = extra_storage.iter().map(String::as_str).collect();
        let script = round_script(round, light_names.first().map(String::as_str).unwrap_or(""));
        let round_label = format!("{label}: round {round}");
        let out = session.run_stdin(&script, &extra);
        let envelope = assert_run_ok(&out, &round_label);
        assert_eq!(envelope["ok"], true, "{round_label}: {envelope}");
        assert_eq!(envelope["engine"], "ba-daemon", "{round_label}: {envelope}");
        assert_eq!(
            envelope["session"],
            session.session.as_str(),
            "{round_label}: session identity drifted"
        );

        let info = session.info(&format!("{round_label} info"));
        let pid_now = pid(&info);
        let generation_now = generation(&info);
        if let Some(expected_pid) = baseline_pid {
            assert_eq!(
                pid_now, expected_pid,
                "{round_label}: warm session restarted (pid changed)"
            );
            let previous = last_generation.expect("previous generation exists for round > 1");
            assert!(
                generation_now > previous,
                "{round_label}: producer_generation did not advance ({previous} -> {generation_now})"
            );
        } else {
            baseline_pid = Some(pid_now);
            assert_eq!(
                info["dirty"], true,
                "{round_label}: session should be dirty"
            );
        }
        last_generation = Some(generation_now);

        let detail = session.inspect(&format!("{round_label} inspect"));
        let rows = detail["objects"]
            .as_array()
            .unwrap_or_else(|| panic!("{round_label}: no rows: {detail}"));
        let current_light_names: Vec<String> = rows
            .iter()
            .filter(|row| row["type"] == "LIGHT")
            .map(|row| row["name"].as_str().expect("light row name").to_owned())
            .collect();
        assert_eq!(
            current_light_names.len() as u32,
            round,
            "{round_label}: light row count"
        );
        let new_lights: Vec<&String> = current_light_names
            .iter()
            .filter(|name| !light_names.contains(name))
            .collect();
        assert_eq!(
            new_lights.len(),
            1,
            "{round_label}: expected exactly one new light (tracked {light_names:?}, current {current_light_names:?})"
        );
        let new_light = new_lights[0].clone();
        assert!(
            !light_names.contains(&new_light),
            "{round_label}: duplicate light name {new_light}"
        );
        light_names.push(new_light);

        let cam_row = rows
            .iter()
            .find(|row| row["type"] == "CAMERA")
            .unwrap_or_else(|| panic!("{round_label}: missing camera row: {detail}"));
        let cam_name = cam_row["name"]
            .as_str()
            .expect("camera row name")
            .to_owned();
        match &camera_name {
            Some(existing) => assert_eq!(&cam_name, existing, "{round_label}: camera renamed"),
            None => camera_name = Some(cam_name),
        }

        assert_round_state(
            &detail,
            round,
            &light_names,
            camera_name.as_deref().expect("camera name captured"),
            &round_label,
        );

        if !extra.is_empty() {
            check_render_artifact(&envelope, &round_label);
            let png = assert_png_non_black(
                &env.paths.cwd.join(&render_path),
                &format!("{round_label} render"),
            );
            renders.push((round, png));
        }
    }

    assert_eq!(renders.len(), 3, "expected renders for rounds 1, 5 and 10");
    assert!(
        diff_pixels(&renders[0].1, &renders[1].1, "round 1 vs 5") > 100,
        "warm render did not change from round 1 to round 5"
    );
    assert!(
        diff_pixels(&renders[1].1, &renders[2].1, "round 5 vs 10") > 100,
        "warm render did not change from round 5 to round 10"
    );

    let probe = round_probe_script(&light_names);
    let probe_out = session.run_stdin(&probe, &[]);
    assert_run_ok(&probe_out, &format!("{label}: final probe"));
    let detail_after_probe = session.inspect(&format!("{label}: inspect after probe"));
    assert_round_state(
        &detail_after_probe,
        ROUNDS,
        &light_names,
        camera_name.as_deref().expect("camera name captured"),
        &format!("{label}: after probe"),
    );
    for k in 1..=ROUNDS {
        let name = format!("ObjR{k}");
        let detail = session.object_inspect(&name, &format!("{label}: final {name}"));
        assert_eq!(detail["type"], "MESH", "{label}: {name} type");
        assert_eq!(detail["mesh"]["vertices"], 8, "{label}: {name} vertices");
        assert_eq!(detail["mesh"]["edges"], 18, "{label}: {name} edges");
        assert_eq!(detail["mesh"]["polygons"], 12, "{label}: {name} polygons");
        let material = format!("MatR{k}");
        assert_row_materials(&detail, &[material.as_str()], &name);
        let (pos, rot, scale) = if k == 1 {
            (obj1_pos(ROUNDS), obj1_rot(ROUNDS), obj1_scale(ROUNDS))
        } else {
            (obj_new_pos(k), [0.0; 3], [1.0; 3])
        };
        assert_vec3(
            &detail["transform"]["location"],
            pos,
            1e-3,
            &format!("{label}: final {name} location"),
        );
        assert_vec3(
            &detail["transform"]["rotation_euler"],
            rot,
            1e-3,
            &format!("{label}: final {name} rotation"),
        );
        assert_vec3(
            &detail["transform"]["scale"],
            scale,
            1e-3,
            &format!("{label}: final {name} scale"),
        );
        let (min, max) = round_bbox(k, ROUNDS);
        assert_vec3(
            &detail["world_bbox"]["min"],
            min,
            2e-3,
            &format!("{label}: final {name} bbox min"),
        );
        assert_vec3(
            &detail["world_bbox"]["max"],
            max,
            2e-3,
            &format!("{label}: final {name} bbox max"),
        );
    }
    assert_shutdown_clean(&mut session, label);
}

const ROLLBACK_BASE: &str = r#"use baku;

pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    s.sky(0.05, 0.06, 0.08)?
    let mat = s.material("RollBase", baku.pbr(0.30, 0.40, 0.50, 0.15, 0.35))?
    let _ = s.box("AnchorBox", 1.2, 0.9, 0.7)?.at(0.5, -0.25, 0.6)?.rot(0.0, 0.0, 0.2)?.mat(mat)?
    let _ = s.light(baku.point(250.0, 0.4).at(1.5, -2.5, 3.5).color(0.9, 0.85, 0.8))?
    s.shot(baku.Shot {
        frame: 0u32,
        name: "RollCam",
        camera: baku.camera(35.0).at(0.0, -5.0, 1.8).look_at(0.0, 0.0, 0.5),
    })?
    s.lint()?
}
"#;

fn rollback_probe_script(light_name: &str) -> String {
    let mut src = String::from(
        "use baku;\n\npub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {\n",
    );
    push_line(&mut src, "    let info = s.scene_info()?");
    push_line(&mut src, "    assert info.mesh_count == 1u32");
    push_line(&mut src, "    assert info.material_count == 1u32");
    push_line(&mut src, "    assert info.light_count == 1u32");
    push_line(&mut src, "    assert info.camera_count == 1u32");
    push_object_asserts(
        &mut src,
        1,
        "AnchorBox",
        [0.5, -0.25, 0.6],
        [0.0, 0.0, 0.2],
        [1.0, 1.0, 1.0],
    );
    push_material_asserts(&mut src, 1, "RollBase", [0.30, 0.40, 0.50], 0.35, 0.15);
    push_light_asserts(&mut src, 1, light_name, 250.0, [0.9, 0.85, 0.8]);
    push_line(&mut src, "    let cams = s.cameras()?");
    push_line(&mut src, "    assert cams.len() == 1u64");
    push_line(&mut src, "    let lens = cams[0].get_lens()?");
    push_line(&mut src, "    assert lens > 34.99 && lens < 35.01");
    push_line(&mut src, "    let cam_pos = cams[0].pos()?");
    push_component_asserts(&mut src, "cam_pos", &[0.0, -5.0, 1.8], 0.002);
    push_line(
        &mut src,
        "    let phantom_mat = match s.try_material(\"PhantomMat\")? {",
    );
    push_line(&mut src, "        .Some(m) => m.id != 0u32,");
    push_line(&mut src, "        .None => false,");
    push_line(&mut src, "    }");
    push_line(&mut src, "    assert !phantom_mat");
    push_line(
        &mut src,
        "    let phantom_box = match s.find_object(\"PhantomBox\")? {",
    );
    push_line(&mut src, "        .Some(o) => o.id != 0u32,");
    push_line(&mut src, "        .None => false,");
    push_line(&mut src, "    }");
    push_line(&mut src, "    assert !phantom_box");
    push_line(
        &mut src,
        "    let trap_box = match s.find_object(\"TrapPhantom\")? {",
    );
    push_line(&mut src, "        .Some(o) => o.id != 0u32,");
    push_line(&mut src, "        .None => false,");
    push_line(&mut src, "    }");
    push_line(&mut src, "    assert !trap_box");
    push_line(&mut src, "    s.lint()?");
    push_line(&mut src, "}");
    src
}

#[test]
fn warm_stdin_rolls_back_compile_runtime_and_trap_errors_atomically() {
    let label = "warm_stdin_rollback";
    let Some(env) = TestEnv::require(label) else {
        return;
    };
    let mut session = env.session("rollback");
    let render_args = [
        "--preset",
        "workbench",
        "--device",
        "CPU",
        "--size",
        "160x120",
        "--render",
        "roll_baseline.png",
    ];
    let out = session.run_stdin(ROLLBACK_BASE, &render_args);
    let envelope = assert_run_ok(&out, &format!("{label}: base"));
    check_render_artifact(&envelope, &format!("{label}: base"));
    let baseline_render = assert_png_non_black(
        &env.paths.cwd.join("roll_baseline.png"),
        &format!("{label}: baseline render"),
    );
    let detail0 = session.inspect(&format!("{label}: baseline inspect"));
    let info0 = session.info(&format!("{label}: baseline info"));
    let light_rows: Vec<&Value> = detail0["objects"]
        .as_array()
        .expect("rows")
        .iter()
        .filter(|row| row["type"] == "LIGHT")
        .collect();
    assert_eq!(light_rows.len(), 1, "baseline light rows: {detail0}");
    let light_name = light_rows[0]["name"]
        .as_str()
        .expect("light row name")
        .to_owned();
    let baseline_pid = pid(&info0);
    let baseline_generation = generation(&info0);
    let baseline_dirty = info0["dirty"].clone();
    let baseline_digest = info0["digest"].clone();
    let probe = rollback_probe_script(&light_name);

    let check_unchanged = |expected_detail: &Value, expected_label: &str| {
        let info = session.info(&format!("{label}: {expected_label} info"));
        assert_eq!(
            pid(&info),
            baseline_pid,
            "{label}: {expected_label}: pid changed"
        );
        assert_eq!(
            generation(&info),
            baseline_generation,
            "{label}: {expected_label}: producer_generation advanced on failure"
        );
        assert_eq!(
            info["dirty"], baseline_dirty,
            "{label}: {expected_label}: dirty flag changed on failure"
        );
        assert_eq!(
            info["digest"], baseline_digest,
            "{label}: {expected_label}: scene digest changed on failure"
        );
        let detail = session.inspect(&format!("{label}: {expected_label} inspect"));
        assert_eq!(
            &detail, expected_detail,
            "{label}: {expected_label}: scene.inspect detail changed after rollback"
        );
        let probe_out = session.run_stdin(&probe, &[]);
        assert_run_ok(&probe_out, &format!("{label}: {expected_label}: probe"));
    };

    // 1. Compile error observed by the warm daemon must leave the scene byte-for-byte intact.
    let compile_error =
        "use baku;\npub fn run(s: baku.Scene) {\n    this_is_not_valid_blood(((\n}\n";
    let compile_out = session.run_stdin(compile_error, &[]);
    let compile_err = assert_run_failed(&compile_out, &format!("{label}: compile error"));
    assert_eq!(
        compile_err["error"]["code"], "BLOOD_COMPILE_ERROR",
        "{label}: compile error envelope: {compile_err}"
    );
    assert!(
        !compile_err["error"]["message"]
            .as_str()
            .unwrap_or("")
            .is_empty(),
        "{label}: empty compile error message: {compile_err}"
    );
    check_unchanged(&detail0, "compile error");

    // 2. Runtime failed operation after mutating existing and adding new entities rolls back atomically.
    let runtime_error = r#"use baku;

pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let _ = s.object("AnchorBox")?.at(4.0, 4.0, 4.0)?.rot(0.1, 0.2, 0.3)?.scale(2.0, 2.0, 2.0)?
    let _ = s.find_material("RollBase")?.set_base_color(0.9, 0.1, 0.1)?.set_roughness(0.9)?.set_metallic(0.9)?
    let ghost = s.material("PhantomMat", baku.pbr(0.1, 0.9, 0.1, 0.8, 0.8))?
    let _ = s.box("PhantomBox", 1.0, 1.0, 1.0)?.at(-4.0, 0.0, 0.0)?.mat(ghost)?
    let _ = s.light(baku.point(999.0, 0.9).at(3.0, 3.0, 3.0))?
    let _ = s.object("Missing_Trigger_Object_42")?
}
"#;
    let runtime_out = session.run_stdin(runtime_error, &[]);
    let runtime_err = assert_run_failed(&runtime_out, &format!("{label}: runtime error"));
    assert_eq!(
        runtime_err["error"]["code"], "SCRIPT_ERROR",
        "{label}: runtime error envelope: {runtime_err}"
    );
    assert_eq!(
        runtime_err["error"]["details"]["rolled_back"], true,
        "{label}: runtime failure did not report atomic rollback: {runtime_err}"
    );
    assert!(
        runtime_err["error"]["details"].get("trapped").is_none(),
        "{label}: failed operation should not be a trap: {runtime_err}"
    );
    assert!(
        runtime_err["error"]["message"]
            .as_str()
            .is_some_and(|m| m.contains("Missing_Trigger_Object_42") && m.contains("\"AnchorBox\"")),
        "{label}: failure must name the missing object and those that exist: {runtime_err}"
    );
    check_unchanged(&detail0, "runtime failed op");

    // 3. A trap after mutation rolls the document back as well.
    let trap_error = r#"use baku;

pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let _ = s.object("AnchorBox")?.at(-3.0, 1.0, 2.0)?
    let _ = s.box("TrapPhantom", 1.0, 1.0, 1.0)?.at(2.0, 2.0, 2.0)?
    let box_obj = s.object("AnchorBox")?
    let p = box_obj.pos()?
    assert p[0] > 999.0
}
"#;
    let trap_out = session.run_stdin(trap_error, &[]);
    let trap_err = assert_run_failed(&trap_out, &format!("{label}: runtime trap"));
    assert_eq!(
        trap_err["error"]["code"], "SCRIPT_ERROR",
        "{label}: trap envelope: {trap_err}"
    );
    assert_eq!(
        trap_err["error"]["details"]["rolled_back"], true,
        "{label}: trap did not report atomic rollback: {trap_err}"
    );
    assert_eq!(
        trap_err["error"]["details"]["trapped"], true,
        "{label}: assertion failure should surface as a trap: {trap_err}"
    );
    check_unchanged(&detail0, "runtime trap");

    // A render of the untouched baseline scene after the failures matches the pre-error frame.
    let render_again_args = [
        "--preset",
        "workbench",
        "--device",
        "CPU",
        "--size",
        "160x120",
        "--render",
        "roll_after_errors.png",
    ];
    let out_again = session.run_stdin(
        r#"use baku;

pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let _ = s.find_object("AnchorBox")?
}
"#,
        &render_again_args,
    );
    assert_run_ok(&out_again, &format!("{label}: render baseline again"));
    let after_errors_render = assert_png_non_black(
        &env.paths.cwd.join("roll_after_errors.png"),
        &format!("{label}: render after errors"),
    );
    assert_eq!(
        baseline_render, after_errors_render,
        "{label}: baseline render changed across rolled-back failures"
    );

    // The same warm session still commits a subsequent valid round cleanly.
    let recovery = r#"use baku;

pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let _ = s.find_material("RollBase")?.set_base_color(0.22, 0.33, 0.44)?
    let mat = s.material("RecoveryMat", baku.pbr(0.11, 0.22, 0.33, 0.44, 0.55))?
    let _ = s.box("AfterRecovery", 0.6, 0.5, 0.4)?.at(0.0, 0.0, 1.0)?.mat(mat)?
    s.lint()?
}
"#;
    let recovery_out = session.run_stdin(recovery, &[]);
    let recovery_env = assert_run_ok(&recovery_out, &format!("{label}: recovery"));
    assert_eq!(recovery_env["ok"], true, "{recovery_env}");
    let info_after = session.info(&format!("{label}: recovery info"));
    assert_eq!(
        pid(&info_after),
        baseline_pid,
        "{label}: recovery restarted session"
    );
    assert!(
        generation(&info_after) > baseline_generation,
        "{label}: recovery round did not advance producer_generation"
    );
    let detail_after = session.inspect(&format!("{label}: recovery inspect"));
    let anchor = find_object_row(&detail_after, "AnchorBox");
    assert_vec3(
        &anchor["location"],
        [0.5, -0.25, 0.6],
        1e-3,
        "recovery AnchorBox location",
    );
    assert_vec3(
        &anchor["rotation_euler"],
        [0.0, 0.0, 0.2],
        1e-3,
        "recovery AnchorBox rotation",
    );
    assert_row_materials(anchor, &["RollBase"], "recovery AnchorBox");
    let recovered = find_object_row(&detail_after, "AfterRecovery");
    assert_eq!(recovered["type"], "MESH");
    assert_vec3(
        &recovered["location"],
        [0.0, 0.0, 1.0],
        1e-3,
        "AfterRecovery location",
    );
    assert_row_materials(recovered, &["RecoveryMat"], "AfterRecovery");
    let mats = material_names(&detail_after);
    assert!(mats.contains(&"RollBase".to_owned()), "{mats:?}");
    assert!(mats.contains(&"RecoveryMat".to_owned()), "{mats:?}");
    assert!(!mats.contains(&"PhantomMat".to_owned()), "{mats:?}");
    for absent in ["PhantomBox", "TrapPhantom"] {
        let rows = detail_after["objects"].as_array().expect("rows");
        assert!(
            rows.iter().all(|row| row["name"] != absent),
            "{absent} survived rollback: {detail_after}"
        );
    }

    // A valid recovery render still works and differs from the untouched baseline.
    let recovery_render_args = [
        "--preset",
        "workbench",
        "--device",
        "CPU",
        "--size",
        "160x120",
        "--render",
        "roll_recovery.png",
    ];
    let recovery_render_out = session.run_stdin(
        r#"use baku;

pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let _ = s.find_object("AfterRecovery")?
}
"#,
        &recovery_render_args,
    );
    assert_run_ok(&recovery_render_out, &format!("{label}: recovery render"));
    let recovery_render = assert_png_non_black(
        &env.paths.cwd.join("roll_recovery.png"),
        &format!("{label}: recovery render"),
    );
    assert!(
        diff_pixels(&baseline_render, &recovery_render, "recovery render") > 50,
        "{label}: scene changes in recovery round did not reach the render"
    );
    assert_shutdown_clean(&mut session, label);
}

#[test]
fn warm_stdin_reset_replaces_scene_without_restarting_session() {
    let label = "warm_stdin_reset";
    let Some(env) = TestEnv::require(label) else {
        return;
    };
    let mut session = env.session("reset");
    let old_script = r#"use baku;

pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    s.sky(0.10, 0.07, 0.05)?
    let a = s.material("OldMatA", baku.pbr(0.4, 0.2, 0.1, 0.1, 0.3))?
    let b = s.material("OldMatB", baku.pbr(0.1, 0.2, 0.4, 0.2, 0.4))?
    let _ = s.box("OldBoxA", 1.0, 1.0, 1.0)?.at(-1.0, 0.0, 0.5)?.mat(a)?
    let _ = s.box("OldBoxB", 0.8, 0.8, 0.8)?.at(1.0, 0.0, 0.4)?.mat(b)?
    let _ = s.light(baku.point(150.0, 0.3).at(-2.0, -2.0, 3.0))?
    let _ = s.light(baku.point(200.0, 0.3).at(2.0, -2.0, 3.0))?
    s.shot(baku.Shot {
        frame: 0u32,
        name: "OldCam",
        camera: baku.camera(32.0).at(0.0, -5.0, 1.5).look_at(0.0, 0.0, 0.5),
    })?
    s.lint()?
}
"#;
    let old_args = [
        "--preset",
        "workbench",
        "--device",
        "CPU",
        "--size",
        "160x120",
        "--render",
        "before_reset.png",
    ];
    let old_out = session.run_stdin(old_script, &old_args);
    let old_env = assert_run_ok(&old_out, &format!("{label}: old scene"));
    check_render_artifact(&old_env, &format!("{label}: old scene"));
    let before_png = assert_png_non_black(
        &env.paths.cwd.join("before_reset.png"),
        &format!("{label}: before reset"),
    );
    let old_info = session.info(&format!("{label}: old info"));
    let old_pid = pid(&old_info);
    let old_detail = session.inspect(&format!("{label}: old inspect"));
    assert_eq!(material_names(&old_detail).len(), 2);
    let old_rows = old_detail["objects"].as_array().expect("rows");
    assert_eq!(old_rows.len(), 5);
    assert!(old_rows.iter().any(|row| row["name"] == "OldBoxA"));
    assert!(old_rows.iter().any(|row| row["name"] == "OldBoxB"));

    let fresh_script = r#"use baku;

pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    s.sky(0.15, 0.10, 0.05)?
    let mat = s.material("FreshMat", baku.pbr(0.55, 0.45, 0.35, 0.2, 0.3))?
    let _ = s.box("FreshBox", 0.8, 0.7, 0.6)?.at(1.6, 0.4, 0.5)?.mat(mat)?
    let _ = s.light(baku.point(321.0, 0.4).at(-1.0, -2.0, 3.0))?
    s.shot(baku.Shot {
        frame: 0u32,
        name: "FreshCam",
        camera: baku.camera(50.0).at(1.0, -5.0, 1.5).look_at(1.0, 0.0, 0.5),
    })?
    s.lint()?
}
"#;
    let fresh_args = [
        "--reset",
        "--preset",
        "workbench",
        "--device",
        "CPU",
        "--size",
        "160x120",
        "--render",
        "after_reset.png",
    ];
    let fresh_out = session.run_stdin(fresh_script, &fresh_args);
    let fresh_env = assert_run_ok(&fresh_out, &format!("{label}: fresh scene"));
    assert_eq!(fresh_env["ok"], true, "{fresh_env}");
    assert_eq!(fresh_env["session"], session.session.as_str());
    check_render_artifact(&fresh_env, &format!("{label}: fresh scene"));
    let after_png = assert_png_non_black(
        &env.paths.cwd.join("after_reset.png"),
        &format!("{label}: after reset"),
    );
    assert!(
        diff_pixels(&before_png, &after_png, "reset render") > 100,
        "render did not change after --reset"
    );

    let fresh_info = session.info(&format!("{label}: fresh info"));
    assert_eq!(
        pid(&fresh_info),
        old_pid,
        "{label}: --reset restarted the daemon"
    );
    assert_eq!(fresh_info["dirty"], true);
    let fresh_detail = session.inspect(&format!("{label}: fresh inspect"));
    assert_material_names(&fresh_detail, &["FreshMat".to_owned()], label);
    let fresh_rows = fresh_detail["objects"].as_array().expect("rows");
    assert_eq!(fresh_rows.len(), 3, "{fresh_detail}");
    let mesh_names: Vec<&str> = fresh_rows
        .iter()
        .filter(|row| row["type"] == "MESH")
        .filter_map(|row| row["name"].as_str())
        .collect();
    assert_eq!(mesh_names, vec!["FreshBox"]);
    let camera_rows: Vec<&Value> = fresh_rows
        .iter()
        .filter(|row| row["type"] == "CAMERA")
        .collect();
    assert_eq!(camera_rows.len(), 1, "{fresh_detail}");
    assert_eq!(camera_rows[0]["data"]["type"], "PERSP");
    assert_eq!(
        fresh_rows
            .iter()
            .filter(|row| row["type"] == "LIGHT")
            .count(),
        1
    );
    for old_name in ["OldBoxA", "OldBoxB", "OldMatA", "OldMatB"] {
        assert!(
            !fresh_detail.to_string().contains(old_name),
            "{label}: prior entity {old_name} survived --reset: {fresh_detail}"
        );
    }
    let old_cam_row = {
        let rows = old_detail["objects"].as_array().expect("old rows");
        let cams: Vec<&Value> = rows.iter().filter(|row| row["type"] == "CAMERA").collect();
        assert_eq!(cams.len(), 1, "{old_detail}");
        cams[0].clone()
    };
    let fresh_cam_row = camera_rows[0];
    assert_ne!(
        old_cam_row["data"]["lens"], fresh_cam_row["data"]["lens"],
        "{label}: old camera lens survived --reset"
    );
    assert_ne!(
        old_cam_row["location"], fresh_cam_row["location"],
        "{label}: old camera location survived --reset"
    );
    let fresh_box = find_object_row(&fresh_detail, "FreshBox");
    assert_vec3(
        &fresh_box["location"],
        [1.6, 0.4, 0.5],
        1e-3,
        "FreshBox location",
    );
    assert_row_materials(fresh_box, &["FreshMat"], "FreshBox");
    assert_scalar(&fresh_cam_row["data"]["lens"], 50.0, 0.01, "FreshCam lens");
    assert_vec3(
        &fresh_cam_row["location"],
        [1.0, -5.0, 1.5],
        1e-3,
        "FreshCam location",
    );

    // The resettled warm session still accepts another incremental round.
    let followup = r#"use baku;

pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let _ = s.box("PostReset", 0.5, 0.5, 0.5)?.at(-1.25, -0.5, 0.25)?
    s.lint()?
}
"#;
    let followup_out = session.run_stdin(followup, &[]);
    assert_run_ok(&followup_out, &format!("{label}: followup"));
    let followup_info = session.info(&format!("{label}: followup info"));
    assert_eq!(
        pid(&followup_info),
        old_pid,
        "{label}: followup restarted daemon"
    );
    let followup_detail = session.inspect(&format!("{label}: followup inspect"));
    let followup_rows = followup_detail["objects"].as_array().expect("rows");
    assert_eq!(followup_rows.len(), 4);
    assert!(followup_rows.iter().any(|row| row["name"] == "FreshBox"));
    assert!(followup_rows.iter().any(|row| row["name"] == "PostReset"));
    assert!(followup_rows.iter().all(|row| row["name"] != "OldBoxA"));
    assert_shutdown_clean(&mut session, label);
}

#[test]
fn warm_stdin_boundary_payloads_keep_session_healthy() {
    let label = "warm_stdin_boundary";
    let Some(env) = TestEnv::require(label) else {
        return;
    };
    let mut session = env.session("boundary");
    let base = r#"use baku;

pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    s.sky(0.06, 0.07, 0.08)?
    let mat = s.material("BaseMat", baku.pbr(0.25, 0.35, 0.45, 0.1, 0.5))?
    let _ = s.box("BaseObj", 1.0, 1.0, 1.0)?.at(0.0, 0.0, 0.5)?.mat(mat)?
    let _ = s.light(baku.point(100.0, 0.5).at(0.0, -2.0, 3.0))?
    s.shot(baku.Shot {
        frame: 0u32,
        name: "BaseCam",
        camera: baku.camera(40.0).at(0.0, -5.0, 1.8).look_at(0.0, 0.0, 0.5),
    })?
    s.lint()?
}
"#;
    let base_out = session.run_stdin(base, &[]);
    assert_run_ok(&base_out, &format!("{label}: base"));
    let base_detail = session.inspect(&format!("{label}: base inspect"));
    let base_info = session.info(&format!("{label}: base info"));
    let base_pid = pid(&base_info);
    let base_generation = generation(&base_info);
    let base_digest = base_info["digest"].clone();

    // Empty stdin is refused as a validation error and changes nothing.
    let empty_out = session.run_stdin("", &[]);
    let empty_err = assert_run_failed(&empty_out, &format!("{label}: empty stdin"));
    assert_eq!(
        empty_err["error"]["code"], "VALIDATION_ERROR",
        "{label}: empty stdin should fail validation: {empty_err}"
    );
    let after_empty_info = session.info(&format!("{label}: after empty"));
    assert_eq!(pid(&after_empty_info), base_pid);
    assert_eq!(generation(&after_empty_info), base_generation);
    assert_eq!(after_empty_info["digest"], base_digest);
    let after_empty_detail = session.inspect(&format!("{label}: after empty inspect"));
    assert_eq!(after_empty_detail, base_detail);

    // Whitespace-only stdin fails compilation and changes nothing.
    let whitespace_out = session.run_stdin(" \n\t  \n", &[]);
    let whitespace_err = assert_run_failed(&whitespace_out, &format!("{label}: whitespace stdin"));
    assert_eq!(
        whitespace_err["error"]["code"], "BLOOD_COMPILE_ERROR",
        "{label}: whitespace stdin should fail compilation: {whitespace_err}"
    );
    let after_ws_info = session.info(&format!("{label}: after whitespace"));
    assert_eq!(pid(&after_ws_info), base_pid);
    assert_eq!(generation(&after_ws_info), base_generation);
    assert_eq!(after_ws_info["digest"], base_digest);
    let after_ws_detail = session.inspect(&format!("{label}: after whitespace inspect"));
    assert_eq!(after_ws_detail, base_detail);

    // Large stdin payload with many unique objects preserves the base scene and full count.
    const GRID: usize = 288;
    let mut large = String::from(
        "use baku;\n\npub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {\n    let mat = s.material(\"GridMat\", baku.pbr(0.25, 0.35, 0.45, 0.1, 0.6))?\n",
    );
    for index in 0..GRID {
        let x = -4.5 + (index % 16) as f64 * 0.6;
        let y = -1.5 + (index / 16) as f64 * 0.25;
        push_line(
            &mut large,
            &format!(
                "    let _ = s.box(\"Grid_{index:03}\", 0.4, 0.3, 0.2)?.at({}, {}, 0.1)?.mat(mat)?",
                fnum(x),
                fnum(y)
            ),
        );
    }
    push_line(
        &mut large,
        "    let _ = s.light(baku.point(300.0, 0.5).at(0.0, -3.0, 4.0))?",
    );
    push_line(&mut large, "    let info = s.scene_info()?");
    push_line(&mut large, "    assert info.mesh_count == 289u32");
    push_line(&mut large, "    assert info.material_count == 2u32");
    push_line(&mut large, "    assert info.light_count == 2u32");
    push_line(&mut large, "    assert info.camera_count == 1u32");
    push_line(&mut large, "    s.lint()?");
    push_line(&mut large, "}");
    large.push('\n');
    assert!(
        large.len() > 20_000,
        "large script payload was only {} bytes",
        large.len()
    );
    let large_out = session.run_stdin(&large, &[]);
    assert_run_ok(&large_out, &format!("{label}: large script"));
    let large_info = session.info(&format!("{label}: large info"));
    assert_eq!(
        pid(&large_info),
        base_pid,
        "{label}: large script restarted session"
    );
    assert!(generation(&large_info) > base_generation);
    let large_overview = session.overview(&format!("{label}: large overview"));
    assert_eq!(large_overview["objects_total"], 292, "{large_overview}");
    assert_eq!(large_overview["counts"]["MESH"], 289, "{large_overview}");
    assert_eq!(large_overview["counts"]["LIGHT"], 2, "{large_overview}");
    assert_eq!(large_overview["counts"]["CAMERA"], 1, "{large_overview}");
    let large_mats = material_names(&large_overview);
    assert_eq!(large_mats.len(), 2, "{large_mats:?}");
    assert!(large_mats.contains(&"BaseMat".to_owned()));
    assert!(large_mats.contains(&"GridMat".to_owned()));
    let base_row = session.object_inspect("BaseObj", &format!("{label}: large base obj"));
    assert_vec3(
        &base_row["transform"]["location"],
        [0.0, 0.0, 0.5],
        1e-3,
        "BaseObj",
    );
    let first_grid = session.object_inspect("Grid_000", &format!("{label}: grid 0"));
    assert_vec3(
        &first_grid["transform"]["location"],
        [-4.5, -1.5, 0.1],
        1e-3,
        "Grid_000",
    );
    assert_vec3(
        &first_grid["world_bbox"]["min"],
        [-4.7, -1.65, 0.0],
        1e-3,
        "Grid_000 bbox min",
    );
    assert_vec3(
        &first_grid["world_bbox"]["max"],
        [-4.3, -1.35, 0.2],
        1e-3,
        "Grid_000 bbox max",
    );
    let last_grid = session.object_inspect("Grid_255", &format!("{label}: grid 255"));
    assert_vec3(
        &last_grid["transform"]["location"],
        [4.5, 2.25, 0.1],
        1e-3,
        "Grid_255",
    );

    // Unicode and punctuation names round-trip through stdin, the live scene and inspect.
    let unicode = r#"use baku;

pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let m1 = s.material("Mäterial_шаг_Ω", baku.pbr(0.15, 0.25, 0.35, 0.2, 0.4))?
    let m2 = s.material("Mat Space 09", baku.pbr(0.45, 0.35, 0.25, 0.3, 0.5))?
    let _ = s.box("Café 箱 ⛄", 1.1, 0.9, 0.7)?.at(1.25, -0.5, 0.6)?.mat(m1)?
    let _ = s.box("Spaced Prop-09", 0.7, 0.6, 0.5)?.at(-1.75, 0.75, 0.4)?.mat(m2)?
    let _ = s.light(baku.point(180.0, 0.3).at(1.0, 2.0, 3.0))?
    s.shot(baku.Shot {
        frame: 0u32,
        name: "镜头 Main",
        camera: baku.camera(42.0).at(0.0, -6.0, 2.0).look_at(0.0, 0.0, 0.5),
    })?
    s.lint()?
}
"#;
    let unicode_args = [
        "--preset",
        "workbench",
        "--device",
        "CPU",
        "--size",
        "160x120",
        "--render",
        "unicode_after.png",
    ];
    let unicode_out = session.run_stdin(unicode, &unicode_args);
    let unicode_env = assert_run_ok(&unicode_out, &format!("{label}: unicode"));
    check_render_artifact(&unicode_env, &format!("{label}: unicode"));
    assert_png_non_black(
        &env.paths.cwd.join("unicode_after.png"),
        &format!("{label}: unicode render"),
    );
    let unicode_info = session.info(&format!("{label}: unicode info"));
    assert_eq!(
        pid(&unicode_info),
        base_pid,
        "{label}: unicode round restarted session"
    );
    let unicode_overview = session.overview(&format!("{label}: unicode overview"));
    assert_eq!(unicode_overview["objects_total"], 295, "{unicode_overview}");
    assert_eq!(
        unicode_overview["counts"]["MESH"], 291,
        "{unicode_overview}"
    );
    assert_eq!(unicode_overview["counts"]["LIGHT"], 3, "{unicode_overview}");
    assert_eq!(
        unicode_overview["counts"]["CAMERA"], 1,
        "{unicode_overview}"
    );
    let mats = material_names(&unicode_overview);
    for expected in ["BaseMat", "GridMat", "Mäterial_шаг_Ω", "Mat Space 09"] {
        assert!(
            mats.contains(&expected.to_owned()),
            "{label}: missing material {expected:?} in {mats:?}"
        );
    }
    let cafe = session.object_inspect("Café 箱 ⛄", &format!("{label}: unicode obj"));
    assert_eq!(cafe["type"], "MESH");
    assert_vec3(
        &cafe["transform"]["location"],
        [1.25, -0.5, 0.6],
        1e-3,
        "Café box",
    );
    assert_row_materials(&cafe, &["Mäterial_шаг_Ω"], "Café box");
    let spaced = session.object_inspect("Spaced Prop-09", &format!("{label}: spaced obj"));
    assert_eq!(spaced["type"], "MESH");
    assert_vec3(
        &spaced["transform"]["location"],
        [-1.75, 0.75, 0.4],
        1e-3,
        "Spaced Prop",
    );
    assert_row_materials(&spaced, &["Mat Space 09"], "Spaced Prop");
    let unicode_cam = session.object_inspect("Camera", &format!("{label}: unicode cam"));
    assert_eq!(unicode_cam["type"], "CAMERA");
    assert_scalar(&unicode_cam["data"]["lens"], 42.0, 0.01, "镜头 Main lens");
    assert_vec3(
        &unicode_cam["transform"]["location"],
        [0.0, -6.0, 2.0],
        1e-3,
        "镜头 Main location",
    );
    let shot_names: Vec<&str> = unicode_overview["shots"]
        .as_array()
        .unwrap_or_else(|| panic!("{label}: missing shots in overview: {unicode_overview}"))
        .iter()
        .filter_map(|shot| shot["name"].as_str())
        .collect();
    assert!(
        shot_names.contains(&"镜头 Main"),
        "{label}: unicode shot name missing: {shot_names:?}"
    );
    let base_again = session.object_inspect("BaseObj", &format!("{label}: final BaseObj"));
    assert_vec3(
        &base_again["transform"]["location"],
        [0.0, 0.0, 0.5],
        1e-3,
        "BaseObj preserved",
    );
    assert_shutdown_clean(&mut session, label);
}

#[test]
fn warm_stdin_concurrent_and_interleaved_sessions_stay_isolated() {
    let label = "warm_stdin_concurrency";
    let Some(env) = TestEnv::require(label) else {
        return;
    };
    let mut alpha = env.session("isoA");
    let mut beta = env.session("isoB");
    let alpha_base = r#"use baku;

pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let mat = s.material("ABaseMat", baku.pbr(0.2, 0.2, 0.2, 0.1, 0.5))?
    let _ = s.box("ABaseObj", 1.0, 1.0, 1.0)?.at(0.0, 0.0, 0.5)?.mat(mat)?
    let _ = s.light(baku.point(100.0, 0.5).at(0.0, -2.0, 3.0))?
    s.shot(baku.Shot {
        frame: 0u32,
        name: "ABaseCam",
        camera: baku.camera(40.0).at(0.0, -5.0, 1.8).look_at(0.0, 0.0, 0.5),
    })?
    s.lint()?
}
"#;
    let beta_base = r#"use baku;

pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let mat = s.material("BBaseMat", baku.pbr(0.3, 0.2, 0.1, 0.2, 0.4))?
    let _ = s.box("BBaseObj", 1.0, 1.0, 1.0)?.at(1.0, 1.0, 0.5)?.mat(mat)?
    let _ = s.light(baku.point(120.0, 0.5).at(1.0, -2.0, 3.0))?
    s.shot(baku.Shot {
        frame: 0u32,
        name: "BBaseCam",
        camera: baku.camera(45.0).at(1.0, -5.0, 1.8).look_at(1.0, 1.0, 0.5),
    })?
    s.lint()?
}
"#;
    let alpha_out = alpha.run_stdin(alpha_base, &[]);
    assert_run_ok(&alpha_out, &format!("{label}: alpha base"));
    let beta_out = beta.run_stdin(beta_base, &[]);
    assert_run_ok(&beta_out, &format!("{label}: beta base"));
    let alpha_info0 = alpha.info(&format!("{label}: alpha base info"));
    let beta_info0 = beta.info(&format!("{label}: beta base info"));
    let alpha_pid = pid(&alpha_info0);
    let beta_pid = pid(&beta_info0);
    assert_ne!(
        alpha_pid, beta_pid,
        "{label}: sessions must be distinct daemons"
    );

    // Two concurrent stdin edits on the same warm session serialize without lost updates.
    let conc_a = r#"use baku;

pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let _ = s.object("ABaseObj")?
    let mat = s.material("ConcMatA", baku.pbr(0.8, 0.1, 0.1, 0.3, 0.4))?
    let _ = s.box("ConcBoxA", 0.6, 0.6, 0.6)?.at(-1.5, 0.0, 0.4)?.mat(mat)?
    s.lint()?
}
"#;
    let conc_b = r#"use baku;

pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let _ = s.object("ABaseObj")?
    let mat = s.material("ConcMatB", baku.pbr(0.1, 0.8, 0.1, 0.4, 0.5))?
    let _ = s.box("ConcBoxB", 0.6, 0.6, 0.6)?.at(1.5, 0.0, 0.4)?.mat(mat)?
    s.lint()?
}
"#;
    let gen_before_concurrent = generation(&alpha_info0);
    let child_a = alpha.spawn_stdin(conc_a, &[]);
    let child_b = alpha.spawn_stdin(conc_b, &[]);
    let out_a = child_a.wait_with_output().expect("wait concurrent A");
    let out_b = child_b.wait_with_output().expect("wait concurrent B");
    assert_run_ok(&out_a, &format!("{label}: concurrent A"));
    assert_run_ok(&out_b, &format!("{label}: concurrent B"));
    let alpha_info1 = alpha.info(&format!("{label}: alpha concurrent info"));
    assert_eq!(
        pid(&alpha_info1),
        alpha_pid,
        "{label}: concurrent edits restarted session"
    );
    assert_eq!(
        generation(&alpha_info1),
        gen_before_concurrent + 2,
        "{label}: concurrent edits must both commit and advance producer_generation"
    );
    let alpha_detail = alpha.inspect(&format!("{label}: alpha concurrent inspect"));
    assert_eq!(
        alpha_detail["objects"].as_array().expect("rows").len(),
        5,
        "{alpha_detail}"
    );
    for (name, mat, pos) in [
        ("ConcBoxA", "ConcMatA", [-1.5, 0.0, 0.4]),
        ("ConcBoxB", "ConcMatB", [1.5, 0.0, 0.4]),
    ] {
        let row = find_object_row(&alpha_detail, name);
        assert_eq!(row["type"], "MESH");
        assert_vec3(&row["location"], pos, 1e-3, name);
        assert_row_materials(row, &[mat], name);
    }
    assert_material_names(
        &alpha_detail,
        &[
            "ABaseMat".to_owned(),
            "ConcMatA".to_owned(),
            "ConcMatB".to_owned(),
        ],
        &format!("{label}: alpha materials"),
    );

    // Interleaved edits in separate isolated sessions never observe each other's entities.
    let a_round1 = r#"use baku;

pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let leaked_box = match s.find_object("BOnly1")? {
        .Some(o) => o.id != 0u32,
        .None => false,
    }
    assert !leaked_box
    let leaked_mat = match s.try_material("BMat1")? {
        .Some(m) => m.id != 0u32,
        .None => false,
    }
    assert !leaked_mat
    let leaked_cam = match s.find_object("BBaseCam")? {
        .Some(o) => o.id != 0u32,
        .None => false,
    }
    assert !leaked_cam
    let mat = s.material("AMat1", baku.pbr(0.7, 0.3, 0.2, 0.1, 0.6))?
    let _ = s.box("AOnly1", 0.5, 0.5, 0.5)?.at(-2.0, 0.5, 0.3)?.mat(mat)?
    s.lint()?
}
"#;
    let b_round1 = r#"use baku;

pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let leaked_box = match s.find_object("AOnly1")? {
        .Some(o) => o.id != 0u32,
        .None => false,
    }
    assert !leaked_box
    let leaked_mat = match s.try_material("AMat1")? {
        .Some(m) => m.id != 0u32,
        .None => false,
    }
    assert !leaked_mat
    let leaked_cam = match s.find_object("ABaseCam")? {
        .Some(o) => o.id != 0u32,
        .None => false,
    }
    assert !leaked_cam
    let mat = s.material("BMat1", baku.pbr(0.2, 0.3, 0.7, 0.2, 0.7))?
    let _ = s.box("BOnly1", 0.5, 0.5, 0.5)?.at(2.0, -0.5, 0.3)?.mat(mat)?
    s.lint()?
}
"#;
    let a_round2 = r#"use baku;

pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let leaked_box = match s.find_object("BOnly1")? {
        .Some(o) => o.id != 0u32,
        .None => false,
    }
    assert !leaked_box
    let leaked_mat = match s.try_material("BMat1")? {
        .Some(m) => m.id != 0u32,
        .None => false,
    }
    assert !leaked_mat
    let mat = s.material("AMat2", baku.pbr(0.4, 0.4, 0.2, 0.3, 0.8))?
    let _ = s.box("AOnly2", 0.4, 0.4, 0.4)?.at(-2.5, -0.5, 0.2)?.mat(mat)?
    s.lint()?
}
"#;
    let b_round2 = r#"use baku;

pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let leaked_box = match s.find_object("AOnly2")? {
        .Some(o) => o.id != 0u32,
        .None => false,
    }
    assert !leaked_box
    let leaked_mat = match s.try_material("AMat2")? {
        .Some(m) => m.id != 0u32,
        .None => false,
    }
    assert !leaked_mat
    let mat = s.material("BMat2", baku.pbr(0.2, 0.7, 0.4, 0.4, 0.9))?
    let _ = s.box("BOnly2", 0.4, 0.4, 0.4)?.at(2.5, 0.5, 0.2)?.mat(mat)?
    s.lint()?
}
"#;
    assert_run_ok(
        &alpha.run_stdin(a_round1, &[]),
        &format!("{label}: alpha round 1"),
    );
    assert_run_ok(
        &beta.run_stdin(b_round1, &[]),
        &format!("{label}: beta round 1"),
    );
    assert_run_ok(
        &alpha.run_stdin(a_round2, &[]),
        &format!("{label}: alpha round 2"),
    );
    assert_run_ok(
        &beta.run_stdin(b_round2, &[]),
        &format!("{label}: beta round 2"),
    );

    let alpha_detail = alpha.inspect(&format!("{label}: alpha interleaved inspect"));
    let beta_detail = beta.inspect(&format!("{label}: beta interleaved inspect"));
    assert_material_names(
        &alpha_detail,
        &[
            "ABaseMat".to_owned(),
            "ConcMatA".to_owned(),
            "ConcMatB".to_owned(),
            "AMat1".to_owned(),
            "AMat2".to_owned(),
        ],
        &format!("{label}: alpha isolated materials"),
    );
    assert_material_names(
        &beta_detail,
        &[
            "BBaseMat".to_owned(),
            "BMat1".to_owned(),
            "BMat2".to_owned(),
        ],
        &format!("{label}: beta isolated materials"),
    );
    assert_eq!(alpha_detail["objects"].as_array().expect("rows").len(), 7);
    assert_eq!(beta_detail["objects"].as_array().expect("rows").len(), 5);
    for name in ["AOnly1", "AOnly2", "ABaseObj", "ConcBoxA", "ConcBoxB"] {
        find_object_row(&alpha_detail, name);
        assert!(
            beta_detail["objects"]
                .as_array()
                .expect("rows")
                .iter()
                .all(|row| row["name"] != name),
            "{label}: beta leaked alpha object {name}: {beta_detail}"
        );
    }
    for name in ["BOnly1", "BOnly2", "BBaseObj"] {
        find_object_row(&beta_detail, name);
        assert!(
            alpha_detail["objects"]
                .as_array()
                .expect("rows")
                .iter()
                .all(|row| row["name"] != name),
            "{label}: alpha leaked beta object {name}: {alpha_detail}"
        );
    }
    assert_eq!(
        pid(&alpha.info(&format!("{label}: alpha final info"))),
        alpha_pid
    );
    assert_eq!(
        pid(&beta.info(&format!("{label}: beta final info"))),
        beta_pid
    );

    // Shutting down alpha leaves beta alive and able to commit another round.
    assert_shutdown_clean(&mut alpha, &format!("{label}: alpha shutdown"));
    let beta_info = beta.info(&format!("{label}: beta after alpha shutdown"));
    assert_eq!(
        pid(&beta_info),
        beta_pid,
        "{label}: beta restarted when alpha shut down"
    );
    let b_round3 = r#"use baku;

pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    let leaked = match s.find_object("AOnly1")? {
        .Some(o) => o.id != 0u32,
        .None => false,
    }
    assert !leaked
    let _ = s.box("BOnly3", 0.3, 0.3, 0.3)?.at(3.0, 0.0, 0.15)?
    s.lint()?
}
"#;
    assert_run_ok(
        &beta.run_stdin(b_round3, &[]),
        &format!("{label}: beta after alpha shutdown"),
    );
    let beta_after = beta.inspect(&format!("{label}: beta final inspect"));
    find_object_row(&beta_after, "BOnly3");
    find_object_row(&beta_after, "BOnly2");
    assert!(
        beta_after["objects"]
            .as_array()
            .expect("rows")
            .iter()
            .all(|row| row["name"] != "AOnly2"),
        "{label}: beta leaked AOnly2: {beta_after}"
    );
    assert_shutdown_clean(&mut beta, &format!("{label}: beta shutdown"));
}
