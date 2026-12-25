//! End-to-end properties for the pure-Blood `ba` and `ba-daemon` host (`P-BH-1`..`P-BH-14`).
//!
//! Covers idle parking, failed-bind checkpoint preservation, `LifeLock` release ordering,
//! non-blocking write deadlines, concurrent/slowloris clients and `BKU1` `0x81` heartbeat
//! streaming, probe-neutral idle shutdown, socket rebinding, `0x1b`/`0x9b` `HostCaps`
//! negotiation and direct-plugin ABI guards, `program.run` parameter parity, true
//! `producer_generation`, explicit empty `--token ""`, `.sdk-direct-hash` invalidation and
//! relative-path hashing, malformed `BKU1` `id == 0` parity, zero-JSON `bake` flags, and
//! `BaHostApi` slot 298 (`ba_scene_set_render_engine`).
//!
//! Set `REQUIRE_BLOOD_HOST=1` to forbid skipping when `dist/blood-host/` binaries are absent.
#![cfg(unix)]

use ba_protocol::{PROTOCOL_VERSION, Request, Response, read_frame, write_frame};
use serde_json::{Value, json};
use std::ffi::CString;
use std::fs;
use std::io::{self, Read, Write};
use std::os::unix::fs::FileTypeExt;
use std::os::unix::net::{UnixListener, UnixStream};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, ExitStatus, Output, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};
use tear_pbt::prelude::*;

const LIB_EXT: &str = if cfg!(target_os = "macos") {
    "dylib"
} else {
    "so"
};

const BKU1_FLAG_TOKEN: u8 = 1;
const OP_SESSION_INFO: u8 = 0x0f;
const OP_HOST_CAPS: u8 = 0x1b;
const OP_ERROR: u8 = 0x80;
const OP_HEARTBEAT: u8 = 0x81;
const OP_SESSION_INFO_REPLY: u8 = 0x8f;
const OP_HOST_CAPS_REPLY: u8 = 0x9b;

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("tear/ has repo root parent")
        .to_path_buf()
}

fn env_path(key: &str, default: PathBuf) -> PathBuf {
    std::env::var_os(key)
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
        .unwrap_or(default)
}

fn find_blood_bin() -> Option<PathBuf> {
    if let Some(p) = std::env::var_os("BLOOD_BIN").filter(|v| !v.is_empty()) {
        let pb = PathBuf::from(p);
        if pb.is_file() {
            return Some(pb);
        }
    }
    if let Some(home) = std::env::var_os("HOME").filter(|v| !v.is_empty()) {
        let cand = PathBuf::from(home).join(".local/share/blood-0.0.20/blood");
        if cand.is_file() {
            return Some(cand);
        }
    }
    if let Some(path_var) = std::env::var_os("PATH") {
        for dir in std::env::split_paths(&path_var) {
            let cand = dir.join("blood");
            if cand.is_file() {
                return Some(cand);
            }
        }
    }
    None
}

struct Bins {
    blood_ba: PathBuf,
    blood_daemon: PathBuf,
    blood_lib: PathBuf,
    rust_ba: PathBuf,
    rust_daemon: PathBuf,
    blood_bin: Option<PathBuf>,
}

impl Bins {
    fn locate() -> Self {
        let root = repo_root();
        Self {
            blood_ba: env_path("BLOOD_BA", root.join("dist/blood-host/bin/ba")),
            blood_daemon: env_path("BLOOD_DAEMON", root.join("dist/blood-host/bin/ba-daemon")),
            blood_lib: env_path(
                "BLOOD_LIB",
                root.join(format!("dist/blood-host/lib/libba_ffi.{LIB_EXT}")),
            ),
            rust_ba: env_path("RUST_BA", root.join("target/release/ba")),
            rust_daemon: env_path("RUST_DAEMON", root.join("target/release/ba-daemon")),
            blood_bin: find_blood_bin(),
        }
    }

    fn require_blood(id: &str, need_compiler: bool, need_rust: bool) -> Option<Self> {
        let bins = Self::locate();
        let required = std::env::var_os("REQUIRE_BLOOD_HOST").is_some_and(|v| !v.is_empty());
        let mut missing = Vec::new();
        if !bins.blood_ba.is_file() {
            missing.push(format!("BLOOD_BA={}", bins.blood_ba.display()));
        }
        if !bins.blood_daemon.is_file() {
            missing.push(format!("BLOOD_DAEMON={}", bins.blood_daemon.display()));
        }
        if !bins.blood_lib.is_file() {
            missing.push(format!("BLOOD_LIB={}", bins.blood_lib.display()));
        }
        if need_rust {
            if !bins.rust_ba.is_file() {
                missing.push(format!("RUST_BA={}", bins.rust_ba.display()));
            }
            if !bins.rust_daemon.is_file() {
                missing.push(format!("RUST_DAEMON={}", bins.rust_daemon.display()));
            }
        }
        if need_compiler && bins.blood_bin.is_none() {
            missing.push("BLOOD_BIN (blood 0.0.20 compiler)".to_string());
        }
        if !missing.is_empty() {
            if required {
                panic!(
                    "{id}: REQUIRE_BLOOD_HOST is set, missing required artifacts: {}",
                    missing.join(", ")
                );
            }
            eprintln!("skip {id}: missing {}", missing.join(", "));
            return None;
        }
        Some(bins)
    }

    fn path_env(&self) -> String {
        let base = std::env::var("PATH").unwrap_or_else(|_| "/usr/bin:/bin".to_string());
        if let Some(ref blood) = self.blood_bin
            && let Some(dir) = blood.parent()
        {
            return format!("{}:{base}", dir.display());
        }
        base
    }
}

/// Short `/tmp/bh-XXXXXX` directory so `AF_UNIX` `sun_path` stays under macOS's 104-byte limit.
fn short_tempdir() -> tempfile::TempDir {
    tempfile::Builder::new()
        .prefix("bh-")
        .tempdir_in("/tmp")
        .expect("create short /tmp/bh-* tempdir")
}

struct DaemonProc {
    child: Child,
    pid: u32,
    sock: PathBuf,
    out_path: PathBuf,
    err_path: PathBuf,
}

impl DaemonProc {
    fn spawn_raw(
        bin: &Path,
        rt: &Path,
        cfg_dir: &Path,
        sock: &Path,
        session: &str,
        extra_args: &[&str],
        extra_env: &[(&str, &str)],
        log_tag: &str,
    ) -> Self {
        fs::create_dir_all(rt).expect("create runtime dir");
        fs::create_dir_all(cfg_dir).expect("create cfg dir");
        let log_dir = rt.parent().unwrap_or(rt);
        let out_path = log_dir.join(format!("{log_tag}.out"));
        let err_path = log_dir.join(format!("{log_tag}.err"));
        let out_file = fs::File::create(&out_path).expect("create daemon stdout log");
        let err_file = fs::File::create(&err_path).expect("create daemon stderr log");

        let mut cmd = Command::new(bin);
        cmd.arg("--socket")
            .arg(sock)
            .arg("--session")
            .arg(session)
            .arg("--no-gpu")
            .args(extra_args)
            .env("BAKU_RUNTIME_DIR", rt)
            .env("XDG_CONFIG_HOME", cfg_dir)
            .env("BAKU_GPU", "0")
            .env_remove("BAKU_TOKEN")
            .env_remove("BAKU_SESSION")
            .env_remove("BAKU_CONFIG")
            .env_remove("BAKU_IDLE_SHUTDOWN_SECS")
            .env_remove("BA_EXTENSIONS_DIR")
            .env_remove("BAKU_EXTENSIONS")
            .env_remove("BAKU_SESSION_EXTENSIONS")
            .stdin(Stdio::null())
            .stdout(Stdio::from(out_file))
            .stderr(Stdio::from(err_file));
        for (k, v) in extra_env {
            cmd.env(k, v);
        }
        let child = cmd
            .spawn()
            .unwrap_or_else(|e| panic!("spawn {}: {e}", bin.display()));
        let pid = child.id();
        Self {
            child,
            pid,
            sock: sock.to_path_buf(),
            out_path,
            err_path,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn start(
        id: &str,
        bin: &Path,
        rt: &Path,
        cfg_dir: &Path,
        sock: &Path,
        session: &str,
        extra_args: &[&str],
        extra_env: &[(&str, &str)],
        log_tag: &str,
    ) -> Self {
        let mut proc = Self::spawn_raw(
            bin, rt, cfg_dir, sock, session, extra_args, extra_env, log_tag,
        );
        proc.wait_ready(id, Duration::from_secs(15));
        proc
    }

    fn stdout_log(&self) -> String {
        fs::read_to_string(&self.out_path).unwrap_or_default()
    }

    fn stderr_log(&self) -> String {
        fs::read_to_string(&self.err_path).unwrap_or_default()
    }

    fn wait_ready(&mut self, id: &str, timeout: Duration) {
        let want = format!("READY {}", self.sock.display());
        let deadline = Instant::now() + timeout;
        loop {
            if let Some(status) = self.child.try_wait().expect("poll daemon") {
                panic!(
                    "{id}: daemon pid={} exited before READY with {status}; stdout={:?} stderr={:?}",
                    self.pid,
                    self.stdout_log(),
                    self.stderr_log()
                );
            }
            if self.sock.exists() && self.stdout_log().contains(&want) {
                return;
            }
            if Instant::now() >= deadline {
                panic!(
                    "{id}: daemon pid={} did not become READY within {timeout:?}; stdout={:?} stderr={:?}",
                    self.pid,
                    self.stdout_log(),
                    self.stderr_log()
                );
            }
            thread::sleep(Duration::from_millis(20));
        }
    }

    fn try_wait(&mut self) -> Option<ExitStatus> {
        self.child.try_wait().expect("try_wait daemon")
    }

    fn wait_exit(&mut self, id: &str, timeout: Duration) -> ExitStatus {
        let deadline = Instant::now() + timeout;
        loop {
            if let Some(status) = self.try_wait() {
                return status;
            }
            if Instant::now() >= deadline {
                panic!(
                    "{id}: daemon pid={} did not exit within {timeout:?}; stdout={:?} stderr={:?}",
                    self.pid,
                    self.stdout_log(),
                    self.stderr_log()
                );
            }
            thread::sleep(Duration::from_millis(20));
        }
    }
}

impl Drop for DaemonProc {
    fn drop(&mut self) {
        if matches!(self.child.try_wait(), Ok(None)) {
            // SAFETY: self.pid is our live child process; send SIGTERM before SIGKILL.
            unsafe {
                libc::kill(self.pid as libc::pid_t, libc::SIGTERM);
            }
            let deadline = Instant::now() + Duration::from_secs(2);
            while Instant::now() < deadline {
                if !matches!(self.child.try_wait(), Ok(None)) {
                    return;
                }
                thread::sleep(Duration::from_millis(20));
            }
            let _ = self.child.kill();
            let _ = self.child.wait();
        }
    }
}

fn run_ba(
    bins: &Bins,
    ba_bin: &Path,
    rt: &Path,
    cfg_dir: &Path,
    sock: &Path,
    session: &str,
    token: Option<&str>,
    args: &[&str],
    extra_env: &[(&str, &str)],
) -> Output {
    let mut cmd = Command::new(ba_bin);
    cmd.arg("--runtime-dir")
        .arg(rt)
        .arg("--socket")
        .arg(sock)
        .arg("--session")
        .arg(session);
    if let Some(tok) = token {
        cmd.arg("--token").arg(tok);
    }
    cmd.arg("--no-start")
        .args(args)
        .env("PATH", bins.path_env())
        .env("BAKU_RUNTIME_DIR", rt)
        .env("XDG_CONFIG_HOME", cfg_dir)
        .env("BAKU_GPU", "0")
        .env_remove("BAKU_TOKEN")
        .env_remove("BAKU_SESSION")
        .env_remove("BAKU_CONFIG")
        .env_remove("BA_EXTENSIONS_DIR")
        .env_remove("BAKU_EXTENSIONS")
        .env_remove("BAKU_SESSION_EXTENSIONS")
        .stdin(Stdio::null());
    for (k, v) in extra_env {
        cmd.env(k, v);
    }
    cmd.output()
        .unwrap_or_else(|e| panic!("run {}: {e}", ba_bin.display()))
}

fn rpc_call(sock: &Path, token: Option<&str>, cmd: &str, params: Value) -> io::Result<Response> {
    let mut stream = UnixStream::connect(sock)?;
    stream.set_read_timeout(Some(Duration::from_secs(15)))?;
    stream.set_write_timeout(Some(Duration::from_secs(15)))?;
    let req = Request {
        id: Some("bh-1".to_string()),
        cmd: cmd.to_string(),
        params,
        token: token.map(str::to_string),
        protocol: PROTOCOL_VERSION,
        extensions: None,
    };
    write_frame(&mut stream, &req).map_err(io::Error::other)?;
    Response::read(&mut stream, &mut |_| {})
        .map_err(io::Error::other)?
        .ok_or_else(|| io::Error::new(io::ErrorKind::UnexpectedEof, "daemon closed connection"))
}

fn rpc_ok(id: &str, sock: &Path, token: Option<&str>, cmd: &str, params: Value) -> Value {
    let resp = rpc_call(sock, token, cmd, params)
        .unwrap_or_else(|e| panic!("{id}: rpc {cmd} transport error: {e}"));
    assert!(resp.ok, "{id}: rpc {cmd} failed: {:?}", resp.error);
    resp.result.unwrap_or(Value::Null)
}

fn push_wire_str(buf: &mut Vec<u8>, s: &str) {
    buf.extend_from_slice(&(s.len() as u32).to_le_bytes());
    buf.extend_from_slice(s.as_bytes());
}

fn encode_bku1_raw(op: u8, flags: u8, reserved: u16, id: u32, body: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(4 + 12 + body.len());
    out.extend_from_slice(b"BKU1");
    out.push(op);
    out.push(flags);
    out.extend_from_slice(&reserved.to_le_bytes());
    out.extend_from_slice(&id.to_le_bytes());
    out.extend_from_slice(&(body.len() as u32).to_le_bytes());
    out.extend_from_slice(body);
    out
}

fn encode_bku1_req(op: u8, id: u32, token: Option<&str>, payload: &[u8]) -> Vec<u8> {
    let mut body = Vec::new();
    let flags = if let Some(tok) = token {
        push_wire_str(&mut body, tok);
        BKU1_FLAG_TOKEN
    } else {
        0
    };
    body.extend_from_slice(payload);
    encode_bku1_raw(op, flags, 0, id, &body)
}

fn session_info_payload(session: &str) -> Vec<u8> {
    let mut p = Vec::new();
    push_wire_str(&mut p, session);
    p.push(0); // want_digest = false
    p.push(0); // camera = None
    p
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct Bku1Frame {
    op: u8,
    flags: u8,
    reserved: u16,
    id: u32,
    body: Vec<u8>,
    raw: Vec<u8>,
}

fn read_bku1_frame(r: &mut impl Read) -> io::Result<Bku1Frame> {
    let mut hdr = [0u8; 12];
    r.read_exact(&mut hdr)?;
    let op = hdr[0];
    let flags = hdr[1];
    let reserved = u16::from_le_bytes([hdr[2], hdr[3]]);
    let id = u32::from_le_bytes(hdr[4..8].try_into().unwrap());
    let len = u32::from_le_bytes(hdr[8..12].try_into().unwrap()) as usize;
    let mut body = vec![0u8; len];
    if len > 0 {
        r.read_exact(&mut body)?;
    }
    let mut raw = Vec::with_capacity(12 + len);
    raw.extend_from_slice(&hdr);
    raw.extend_from_slice(&body);
    Ok(Bku1Frame {
        op,
        flags,
        reserved,
        id,
        body,
        raw,
    })
}

fn bku1_roundtrip(sock: &Path, wire: &[u8], timeout: Duration) -> io::Result<Bku1Frame> {
    let mut stream = UnixStream::connect(sock)?;
    stream.set_read_timeout(Some(timeout))?;
    stream.set_write_timeout(Some(timeout))?;
    stream.write_all(wire)?;
    stream.flush()?;
    loop {
        let frame = read_bku1_frame(&mut stream)?;
        if frame.op == OP_HEARTBEAT {
            continue;
        }
        return Ok(frame);
    }
}

fn read_wire_str<'a>(buf: &'a [u8], pos: &mut usize) -> &'a str {
    let len = u32::from_le_bytes(buf[*pos..*pos + 4].try_into().unwrap()) as usize;
    *pos += 4;
    let s = std::str::from_utf8(&buf[*pos..*pos + len]).expect("valid utf-8 wire str");
    *pos += len;
    s
}

fn decode_bku1_error(body: &[u8]) -> (String, String, String) {
    let mut pos = 0;
    let code = read_wire_str(body, &mut pos).to_string();
    let msg = read_wire_str(body, &mut pos).to_string();
    let hint = read_wire_str(body, &mut pos).to_string();
    assert_eq!(pos, body.len(), "trailing bytes in 0x80 error body");
    (code, msg, hint)
}

fn decode_session_info_head(body: &[u8]) -> (String, u32, u64) {
    let mut pos = 0;
    let session_id = read_wire_str(body, &mut pos).to_string();
    let pid = u32::from_le_bytes(body[pos..pos + 4].try_into().unwrap());
    pos += 4;
    let producer_gen = u64::from_le_bytes(body[pos..pos + 8].try_into().unwrap());
    (session_id, pid, producer_gen)
}

fn write_box_script(dir: &Path, name: &str) -> PathBuf {
    fs::create_dir_all(dir).expect("create script dir");
    let path = dir.join("main.blood");
    let src = format!(
        "pub fn run(s: baku.Scene) needs {{ baku.Baku }} fails {{ baku.BaError }} {{\n    let _ = s.box(\"{name}\", 1.0, 1.0, 1.0)?\n}}\n"
    );
    fs::write(&path, src).expect("write blood script");
    path
}

fn has_exported_symbol(lib: &Path, sym: &str) -> bool {
    let mut cmd = Command::new("nm");
    if cfg!(target_os = "macos") {
        cmd.arg("-gU");
    } else {
        cmd.args(["-D", "--defined-only"]);
    }
    let out = cmd
        .arg(lib)
        .output()
        .unwrap_or_else(|e| panic!("run nm on {}: {e}", lib.display()));
    assert!(
        out.status.success(),
        "nm failed on {}: {}",
        lib.display(),
        String::from_utf8_lossy(&out.stderr)
    );
    let text = String::from_utf8_lossy(&out.stdout);
    let mac_sym = format!("_{sym}");
    text.lines().any(|line| {
        let Some(last) = line.split_whitespace().last() else {
            return false;
        };
        let bare = last.split("@@").next().unwrap_or(last);
        bare == sym || (cfg!(target_os = "macos") && bare == mac_sym)
    })
}

fn collect_tmp_files(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        let name = entry.file_name().to_string_lossy().into_owned();
        if name.contains(".tmp.") {
            out.push(path.clone());
        }
        if path.is_dir() {
            collect_tmp_files(&path, out);
        }
    }
}

fn parse_stdout_json(id: &str, out: &Output) -> Value {
    serde_json::from_slice(&out.stdout).unwrap_or_else(|e| {
        panic!(
            "{id}: stdout is not valid JSON ({e}): stdout={:?} stderr={:?}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        )
    })
}

fn compile_shared_c(id: &str, src: &Path, dst: &Path) {
    let mut cmd = Command::new("cc");
    if cfg!(target_os = "macos") {
        cmd.args(["-dynamiclib", "-fPIC"]);
    } else {
        cmd.args(["-shared", "-fPIC"]);
    }
    let out = cmd.arg(src).arg("-o").arg(dst).output().expect("invoke cc");
    assert!(
        out.status.success(),
        "{id}: cc failed compiling {}: {}",
        src.display(),
        String::from_utf8_lossy(&out.stderr)
    );
}

/// Minimal Unix-socket server that records legacy `ba_protocol::Request` frames (and rejects
/// `BKU1` probes with `0x80` `SESSION_ERROR`) so CLI wire-level flag coercion can be compared
/// between Blood `ba` and Rust `ba` without a Cycles worker.
struct CaptureServer {
    sock: PathBuf,
    stop: Arc<AtomicBool>,
    recorded: Arc<Mutex<Vec<(String, Value)>>>,
    handle: Option<thread::JoinHandle<()>>,
}

impl CaptureServer {
    fn start(dir: &Path, name: &str) -> Self {
        let sock = dir.join(name);
        let listener = UnixListener::bind(&sock).expect("bind capture socket");
        listener.set_nonblocking(true).expect("nonblocking");
        let stop = Arc::new(AtomicBool::new(false));
        let recorded = Arc::new(Mutex::new(Vec::new()));
        let s_stop = Arc::clone(&stop);
        let s_rec = Arc::clone(&recorded);
        let handle = thread::spawn(move || {
            while !s_stop.load(Ordering::SeqCst) {
                match listener.accept() {
                    Ok((mut stream, _)) => {
                        let _ = stream.set_nonblocking(false);
                        let _ = stream.set_read_timeout(Some(Duration::from_secs(2)));
                        let mut first = [0u8; 4];
                        if stream.read_exact(&mut first).is_err() {
                            continue;
                        }
                        if &first == b"BKU1" {
                            let mut body = Vec::new();
                            push_wire_str(&mut body, "SESSION_ERROR");
                            push_wire_str(&mut body, "invalid baku.bin-rpc/1 frame");
                            push_wire_str(&mut body, "");
                            let mut reply = Vec::with_capacity(12 + body.len());
                            reply.push(OP_ERROR);
                            reply.extend_from_slice(&[0, 0, 0]);
                            reply.extend_from_slice(&0u32.to_le_bytes());
                            reply.extend_from_slice(&(body.len() as u32).to_le_bytes());
                            reply.extend_from_slice(&body);
                            let _ = stream.write_all(&reply);
                            continue;
                        }
                        let mut chained = first.as_slice().chain(&mut stream);
                        if let Ok(Some(req)) = read_frame::<_, Request>(&mut chained) {
                            let id = req.id.clone();
                            s_rec
                                .lock()
                                .unwrap_or_else(|e| e.into_inner())
                                .push((req.cmd, req.params));
                            let resp = Response::ok(id, json!({"ok": true}), 0.0);
                            let _ = write_frame(&mut stream, &resp);
                        }
                    }
                    Err(e) if e.kind() == io::ErrorKind::WouldBlock => {
                        thread::sleep(Duration::from_millis(2));
                    }
                    Err(_) => break,
                }
            }
        });
        Self {
            sock,
            stop,
            recorded,
            handle: Some(handle),
        }
    }

    fn take(&self) -> Vec<(String, Value)> {
        std::mem::take(&mut *self.recorded.lock().unwrap_or_else(|e| e.into_inner()))
    }
}

impl Drop for CaptureServer {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::SeqCst);
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
        let _ = fs::remove_file(&self.sock);
    }
}

/// P-BH-1 (P0-1): Blood `ba-daemon --park-on-idle --idle-shutdown 2 --no-gpu` checkpoints an
/// unsaved dirty scene on clean idle exit and restores it on restart.
#[test]
fn p_bh_01_idle_park_preserves_dirty_scene() {
    let Some(bins) = Bins::require_blood("P-BH-1", true, false) else {
        return;
    };
    let tmp = short_tempdir();
    let rt = tmp.path().join("rt");
    let cfg = tmp.path().join("cfg");
    let sock = rt.join("d.sock");
    let session = "bh01";
    let tok = "tok-bh01";

    let mut d1 = DaemonProc::start(
        "P-BH-1",
        &bins.blood_daemon,
        &rt,
        &cfg,
        &sock,
        session,
        &["--token", tok, "--park-on-idle", "--idle-shutdown", "2"],
        &[],
        "d1",
    );
    let script = write_box_script(&tmp.path().join("sc"), "ParkedDirtyBox");
    let out = run_ba(
        &bins,
        &bins.blood_ba,
        &rt,
        &cfg,
        &sock,
        session,
        Some(tok),
        &["run", script.to_str().unwrap()],
        &[],
    );
    assert!(
        out.status.success(),
        "P-BH-1: ba run failed: stdout={:?} stderr={:?}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );

    let status = d1.wait_exit("P-BH-1", Duration::from_secs(15));
    assert_eq!(
        status.code(),
        Some(0),
        "P-BH-1: expected clean idle exit 0, got {status}; stderr={}",
        d1.stderr_log()
    );
    assert!(
        ba_supervisor::parking::is_parked(&rt, session).expect("P-BH-1: is_parked"),
        "P-BH-1: parked checkpoint missing after idle exit; stderr={}",
        d1.stderr_log()
    );

    let _d2 = DaemonProc::start(
        "P-BH-1",
        &bins.blood_daemon,
        &rt,
        &cfg,
        &sock,
        session,
        &["--token", tok, "--idle-shutdown", "0"],
        &[],
        "d2",
    );
    let insp = rpc_ok("P-BH-1", &sock, Some(tok), "scene.inspect", json!({}));
    assert!(
        insp.to_string().contains("ParkedDirtyBox"),
        "P-BH-1: ParkedDirtyBox missing after resuming parked session: {insp}"
    );
}

/// P-BH-2 (P0-2a): A failed `--socket` bind (existing directory) exits non-zero and preserves
/// the session's parked checkpoint for a subsequent normal start.
#[test]
fn p_bh_02_failed_socket_bind_preserves_checkpoint() {
    let Some(bins) = Bins::require_blood("P-BH-2", true, false) else {
        return;
    };
    let tmp = short_tempdir();
    let rt = tmp.path().join("rt");
    let cfg = tmp.path().join("cfg");
    let sock = rt.join("d.sock");
    let session = "bh02";
    let tok = "tok-bh02";

    let mut d1 = DaemonProc::start(
        "P-BH-2",
        &bins.blood_daemon,
        &rt,
        &cfg,
        &sock,
        session,
        &["--token", tok, "--park-on-idle", "--idle-shutdown", "2"],
        &[],
        "d1",
    );
    let script = write_box_script(&tmp.path().join("sc"), "SurviveBindFailBox");
    let out = run_ba(
        &bins,
        &bins.blood_ba,
        &rt,
        &cfg,
        &sock,
        session,
        Some(tok),
        &["run", script.to_str().unwrap()],
        &[],
    );
    assert!(
        out.status.success(),
        "P-BH-2: ba run failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let st1 = d1.wait_exit("P-BH-2", Duration::from_secs(15));
    assert_eq!(st1.code(), Some(0), "P-BH-2: d1 idle exit failed: {st1}");
    assert!(
        ba_supervisor::parking::is_parked(&rt, session).expect("P-BH-2: is_parked before"),
        "P-BH-2: checkpoint must exist before failed bind"
    );

    // Block bind() by placing a directory at the socket path.
    let _ = fs::remove_file(&sock);
    fs::create_dir(&sock).expect("P-BH-2: create dir at socket path");

    let mut d_fail = DaemonProc::spawn_raw(
        &bins.blood_daemon,
        &rt,
        &cfg,
        &sock,
        session,
        &["--token", tok, "--idle-shutdown", "0"],
        &[],
        "dfail",
    );
    let st_fail = d_fail.wait_exit("P-BH-2", Duration::from_secs(15));
    assert!(
        !st_fail.success(),
        "P-BH-2: daemon must exit non-zero when --socket is a directory; got {st_fail}"
    );
    assert!(
        ba_supervisor::parking::is_parked(&rt, session).expect("P-BH-2: is_parked after fail"),
        "P-BH-2: failed bind must not consume parked checkpoint"
    );

    fs::remove_dir(&sock).expect("P-BH-2: remove blocking dir");
    let _d2 = DaemonProc::start(
        "P-BH-2",
        &bins.blood_daemon,
        &rt,
        &cfg,
        &sock,
        session,
        &["--token", tok, "--idle-shutdown", "0"],
        &[],
        "d2",
    );
    let insp = rpc_ok("P-BH-2", &sock, Some(tok), "scene.inspect", json!({}));
    assert!(
        insp.to_string().contains("SurviveBindFailBox"),
        "P-BH-2: parked dirty object did not survive failed bind: {insp}"
    );
}

/// P-BH-3 (P0-2b): `LifeLock` remains held until actor join, `diag.json` (`clean_exit: true`)
/// is written, and both the socket and session record are removed.
#[test]
fn p_bh_03_lifelock_held_until_actor_join_and_diag_written() {
    let Some(bins) = Bins::require_blood("P-BH-3", false, false) else {
        return;
    };
    let tmp = short_tempdir();
    let rt = tmp.path().join("rt");
    let cfg = tmp.path().join("cfg");
    let sock = rt.join("d.sock");
    let session = "bh03";
    let tok = "tok-bh03";

    let mut d = DaemonProc::start(
        "P-BH-3",
        &bins.blood_daemon,
        &rt,
        &cfg,
        &sock,
        session,
        &["--token", tok, "--idle-shutdown", "0"],
        &[],
        "d",
    );
    let lock_path = ba_supervisor::life_lock_path(&rt, session);
    let diag_path = ba_supervisor::logs_dir(&rt).join(format!("{session}.diag.json"));
    let record_path = rt.join("sessions").join(format!("{session}.json"));

    let live = ba_supervisor::probe(&lock_path);
    assert!(
        live.is_alive() && live.pid() == Some(d.pid),
        "P-BH-3: expected LifeLock held by pid {}, got {live:?}",
        d.pid
    );

    let sock_c = sock.clone();
    let shutdown_thread = thread::spawn(move || {
        let _ = rpc_call(&sock_c, Some(tok), "session.shutdown", json!({}));
    });

    // Poll tightly until the exact moment LifeLock is no longer held, then snapshot files.
    let deadline = Instant::now() + Duration::from_secs(10);
    let (diag_at_release, sock_exists, record_exists) = loop {
        if !ba_supervisor::probe(&lock_path).is_alive() {
            break (
                fs::read_to_string(&diag_path),
                sock.exists(),
                record_path.exists(),
            );
        }
        assert!(
            Instant::now() < deadline,
            "P-BH-3: LifeLock was not released within 10s of session.shutdown"
        );
        thread::sleep(Duration::from_micros(200));
    };

    let _ = shutdown_thread.join();
    let diag_raw = diag_at_release.unwrap_or_else(|e| {
        panic!(
            "P-BH-3: {} did not exist when LifeLock was released: {e}",
            diag_path.display()
        )
    });
    let diag: Value = serde_json::from_str(&diag_raw)
        .unwrap_or_else(|e| panic!("P-BH-3: invalid diag.json ({e}): {diag_raw}"));
    assert_eq!(
        diag["clean_exit"],
        json!(true),
        "P-BH-3: diag.json must have clean_exit=true at LifeLock release: {diag}"
    );
    assert!(
        !sock_exists,
        "P-BH-3: socket {} still existed when LifeLock was released",
        sock.display()
    );
    assert!(
        !record_exists,
        "P-BH-3: session record {} still existed when LifeLock was released",
        record_path.display()
    );

    let status = d.wait_exit("P-BH-3", Duration::from_secs(10));
    assert!(status.success(), "P-BH-3: daemon exit status: {status}");
}

/// P-BH-4 (P0-3): `ba_dsock_write_all` respects its deadline on a full `AF_UNIX` `socketpair`,
/// and a stalled client that never reads does not wedge a live Blood `ba-daemon`.
#[test]
fn p_bh_04_nonblocking_write_deadline_no_wedge() {
    let tmp = short_tempdir();
    let root = repo_root();

    // (a) Direct C test against blood/ba-daemon/dsock.c.
    let c_src = tmp.path().join("dsock_deadline.c");
    fs::write(
        &c_src,
        r#"
#ifdef __APPLE__
#define _DARWIN_C_SOURCE
#else
#define _POSIX_C_SOURCE 200809L
#endif
#include <errno.h>
#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <sys/socket.h>
#include <time.h>
#include <unistd.h>

int64_t ba_dsock_write_all(int32_t fd, const uint8_t *buf, size_t buf_len, int32_t timeout_ms);

static uint64_t now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000ULL + (uint64_t)ts.tv_nsec / 1000000ULL;
}

int main(void) {
    int sv[2];
    if (socketpair(AF_UNIX, SOCK_STREAM, 0, sv) != 0) return 2;
    int snd = 4096;
    (void)setsockopt(sv[0], SOL_SOCKET, SO_SNDBUF, &snd, (socklen_t)sizeof(snd));

    int flags = fcntl(sv[0], F_GETFL);
    if (flags < 0) return 3;
    if (fcntl(sv[0], F_SETFL, flags | O_NONBLOCK) != 0) return 4;

    static uint8_t buf[65536];
    memset(buf, 0x5a, sizeof(buf));
    for (;;) {
        ssize_t n = send(sv[0], buf, 4096, 0);
        if (n < 0) {
            if (errno == EAGAIN || errno == EWOULDBLOCK) break;
            if (errno == EINTR) continue;
            return 5;
        }
    }
    /* Restore blocking mode so we prove ba_dsock_write_all itself cannot wedge. */
    if (fcntl(sv[0], F_SETFL, flags & ~O_NONBLOCK) != 0) return 6;

    uint64_t t0 = now_ms();
    int64_t rc = ba_dsock_write_all((int32_t)sv[0], buf, sizeof(buf), 80);
    uint64_t elapsed = now_ms() - t0;
    printf("rc=%lld elapsed_ms=%llu\n", (long long)rc, (unsigned long long)elapsed);
    close(sv[0]);
    close(sv[1]);
    if (rc != -1) return 10;
    if (elapsed >= 2000ULL) return 11;
    return 0;
}
"#,
    )
    .expect("write dsock_deadline.c");
    let prog = tmp.path().join("dsock_deadline");
    let cc_out = Command::new("cc")
        .arg("-std=c11")
        .arg(&c_src)
        .arg(root.join("blood/ba-daemon/dsock.c"))
        .arg("-o")
        .arg(&prog)
        .output()
        .expect("invoke cc");
    assert!(
        cc_out.status.success(),
        "P-BH-4: compiling dsock.c test failed: {}",
        String::from_utf8_lossy(&cc_out.stderr)
    );
    let t0 = Instant::now();
    let run_out = Command::new(&prog).output().expect("run dsock_deadline");
    let wall = t0.elapsed();
    assert!(
        run_out.status.success() && wall < Duration::from_millis(2000),
        "P-BH-4: dsock_deadline failed: status={} wall={wall:?} stdout={:?} stderr={:?}",
        run_out.status,
        String::from_utf8_lossy(&run_out.stdout),
        String::from_utf8_lossy(&run_out.stderr)
    );

    // (b) Stalled client against live Blood ba-daemon.
    let Some(bins) = Bins::require_blood("P-BH-4", false, false) else {
        return;
    };
    let rt = tmp.path().join("rt");
    let cfg = tmp.path().join("cfg");
    let sock = rt.join("d.sock");
    let session = "bh04";
    let tok = "tok-bh04";
    let _d = DaemonProc::start(
        "P-BH-4",
        &bins.blood_daemon,
        &rt,
        &cfg,
        &sock,
        session,
        &["--token", tok, "--idle-shutdown", "0"],
        &[],
        "d",
    );

    let mut stalled_bku1 = UnixStream::connect(&sock).expect("connect stalled bku1");
    let req_wire = encode_bku1_req(
        OP_SESSION_INFO,
        7,
        Some(tok),
        &session_info_payload(session),
    );
    stalled_bku1
        .write_all(&req_wire)
        .expect("write stalled bku1");
    let mut stalled_legacy = UnixStream::connect(&sock).expect("connect stalled legacy");
    let ping_req = Request {
        id: Some("stall".into()),
        cmd: "session.ping".into(),
        params: json!({}),
        token: Some(tok.into()),
        protocol: PROTOCOL_VERSION,
        extensions: None,
    };
    write_frame(&mut stalled_legacy, &ping_req).expect("write stalled legacy");

    let start = Instant::now();
    let ping = rpc_ok("P-BH-4", &sock, Some(tok), "session.ping", json!({}));
    assert_eq!(ping["pong"], json!(true), "P-BH-4: unexpected ping: {ping}");
    let reply = bku1_roundtrip(
        &sock,
        &encode_bku1_req(
            OP_SESSION_INFO,
            8,
            Some(tok),
            &session_info_payload(session),
        ),
        Duration::from_secs(2),
    )
    .expect("P-BH-4: BKU1 0x0f roundtrip");
    assert_eq!(reply.op, OP_SESSION_INFO_REPLY, "P-BH-4: expected 0x8f");
    assert!(
        start.elapsed() < Duration::from_secs(2),
        "P-BH-4: second client delayed by stalled client: {:?}",
        start.elapsed()
    );
    drop(stalled_bku1);
    drop(stalled_legacy);
}

/// P-BH-5 (P1-1): Slowloris partial-header clients do not head-of-line block fresh clients, and
/// a `BKU1` request queued behind a slow actor job streams `0x81` heartbeat frame(s) before its
/// final reply.
#[test]
fn p_bh_05_concurrent_clients_and_bku1_streaming() {
    let Some(bins) = Bins::require_blood("P-BH-5", false, false) else {
        return;
    };
    let tmp = short_tempdir();
    let rt = tmp.path().join("rt");
    let cfg = tmp.path().join("cfg");
    let sock = rt.join("d.sock");
    let session = "bh05";
    let tok = "tok-bh05";
    let _d = DaemonProc::start(
        "P-BH-5",
        &bins.blood_daemon,
        &rt,
        &cfg,
        &sock,
        session,
        &["--token", tok, "--idle-shutdown", "0"],
        &[],
        "d",
    );

    // (a) Slowloris clients sending partial preface and partial BKU1 envelope.
    let sock1 = sock.clone();
    let slow1 = thread::spawn(move || {
        let mut s = UnixStream::connect(&sock1).expect("slow1 connect");
        let _ = s.write_all(b"BK");
        let _ = s.flush();
        thread::sleep(Duration::from_secs(3));
    });
    let sock2 = sock.clone();
    let slow2 = thread::spawn(move || {
        let mut s = UnixStream::connect(&sock2).expect("slow2 connect");
        let _ = s.write_all(b"BKU1\x0f\x00\x00\x00");
        let _ = s.flush();
        thread::sleep(Duration::from_secs(3));
    });
    thread::sleep(Duration::from_millis(50));

    let t0 = Instant::now();
    let info_reply = bku1_roundtrip(
        &sock,
        &encode_bku1_req(
            OP_SESSION_INFO,
            11,
            Some(tok),
            &session_info_payload(session),
        ),
        Duration::from_secs(2),
    )
    .expect("P-BH-5: fresh BKU1 0x0f");
    assert_eq!(
        info_reply.op, OP_SESSION_INFO_REPLY,
        "P-BH-5: expected 0x8f"
    );
    let ping = rpc_ok("P-BH-5", &sock, Some(tok), "session.ping", json!({}));
    assert_eq!(ping["pong"], json!(true), "P-BH-5: ping failed");
    let elapsed = t0.elapsed();
    assert!(
        elapsed < Duration::from_secs(1),
        "P-BH-5: slowloris head-of-line blocked fresh client ({elapsed:?})"
    );

    // (b) Queue BKU1 0x0f behind a running daemon.selftest job (~1.5s; KEEPALIVE_INTERVAL=200ms).
    let job = rpc_ok(
        "P-BH-5",
        &sock,
        Some(tok),
        "daemon.selftest",
        json!({"steps": 15, "step_ms": 100, "background": true}),
    );
    let job_id = job["job_id"].as_str().expect("P-BH-5: job_id").to_string();
    let run_deadline = Instant::now() + Duration::from_secs(5);
    loop {
        let st = rpc_ok(
            "P-BH-5",
            &sock,
            Some(tok),
            "job.status",
            json!({"job_id": job_id}),
        );
        if st["state"] == "running" && st["frames_done"].as_u64().unwrap_or(0) >= 1 {
            break;
        }
        assert!(
            Instant::now() < run_deadline,
            "P-BH-5: selftest job never entered running state: {st}"
        );
        thread::sleep(Duration::from_millis(10));
    }

    let mut stream = UnixStream::connect(&sock).expect("P-BH-5: connect bku1 stream");
    stream
        .set_read_timeout(Some(Duration::from_secs(10)))
        .unwrap();
    stream
        .write_all(&encode_bku1_req(
            OP_SESSION_INFO,
            12,
            Some(tok),
            &session_info_payload(session),
        ))
        .expect("P-BH-5: write queued 0x0f");
    stream.flush().unwrap();

    let mut heartbeats = 0usize;
    let mut first_hb_at: Option<Instant> = None;
    let (final_frame, final_at) = loop {
        let f = read_bku1_frame(&mut stream).expect("P-BH-5: read bku1 frame");
        if f.op == OP_HEARTBEAT {
            assert_eq!(f.id, 12, "P-BH-5: heartbeat id must match request");
            heartbeats += 1;
            first_hb_at.get_or_insert_with(Instant::now);
            continue;
        }
        break (f, Instant::now());
    };
    assert_eq!(
        final_frame.op, OP_SESSION_INFO_REPLY,
        "P-BH-5: expected final 0x8f reply, got 0x{:02x}",
        final_frame.op
    );
    assert!(
        heartbeats >= 1,
        "P-BH-5: expected at least one 0x81 heartbeat before final 0x8f reply, got 0"
    );
    assert!(
        final_at > first_hb_at.unwrap(),
        "P-BH-5: heartbeat must arrive before final reply"
    );

    let _ = slow1.join();
    let _ = slow2.join();
}

/// P-BH-6 (P1-2): Unauthenticated connect+close, `session.ping`, and `BKU1` `0x1b` `HostCaps`
/// probes every 400 ms do not reset `--idle-shutdown 2`.
#[test]
fn p_bh_06_probes_do_not_reset_idle_shutdown() {
    let Some(bins) = Bins::require_blood("P-BH-6", false, false) else {
        return;
    };
    let tmp = short_tempdir();
    let rt = tmp.path().join("rt");
    let cfg = tmp.path().join("cfg");
    let sock = rt.join("d.sock");
    let session = "bh06";
    let tok = "tok-bh06";
    let mut d = DaemonProc::start(
        "P-BH-6",
        &bins.blood_daemon,
        &rt,
        &cfg,
        &sock,
        session,
        &["--token", tok, "--idle-shutdown", "2"],
        &[],
        "d",
    );

    let started = Instant::now();
    let caps_wire = encode_bku1_req(OP_HOST_CAPS, 1, Some(tok), &[]);
    let mut exit_status = None;
    let mut probes = 0usize;
    while started.elapsed() < Duration::from_secs(6) {
        if let Some(st) = d.try_wait() {
            exit_status = Some(st);
            break;
        }
        // 1. Unauthenticated connect + close.
        if let Ok(s) = UnixStream::connect(&sock) {
            drop(s);
        }
        // 2. session.ping.
        let _ = rpc_call(&sock, Some(tok), "session.ping", json!({}));
        // 3. BKU1 0x1b HostCaps.
        let _ = bku1_roundtrip(&sock, &caps_wire, Duration::from_millis(500));
        probes += 1;
        thread::sleep(Duration::from_millis(400));
    }
    let elapsed = started.elapsed();
    let status = exit_status.unwrap_or_else(|| {
        panic!(
            "P-BH-6: daemon stayed alive for {elapsed:?} across {probes} probe rounds (idle=2s); stderr={}",
            d.stderr_log()
        )
    });
    assert_eq!(
        status.code(),
        Some(0),
        "P-BH-6: expected clean idle exit 0, got {status}; stderr={}",
        d.stderr_log()
    );
    assert!(
        probes >= 3,
        "P-BH-6: expected at least 3 probe rounds before idle exit, got {probes}"
    );
}

/// P-BH-7 (P1-3): Removing or replacing a live Blood `ba-daemon`'s socket file causes the same
/// PID to rebind it and serve `session.ping` within 5 s.
#[test]
fn p_bh_07_removed_or_replaced_socket_rebound() {
    let Some(bins) = Bins::require_blood("P-BH-7", false, false) else {
        return;
    };
    let tmp = short_tempdir();
    let rt = tmp.path().join("rt");
    let cfg = tmp.path().join("cfg");
    let sock = rt.join("d.sock");
    let session = "bh07";
    let tok = "tok-bh07";
    let d = DaemonProc::start(
        "P-BH-7",
        &bins.blood_daemon,
        &rt,
        &cfg,
        &sock,
        session,
        &["--token", tok, "--idle-shutdown", "0"],
        &[],
        "d",
    );

    let ping0 = rpc_ok("P-BH-7", &sock, Some(tok), "session.ping", json!({}));
    assert_eq!(ping0["pong"], json!(true));

    let wait_rebind = |phase: &str| {
        let deadline = Instant::now() + Duration::from_secs(5);
        loop {
            let is_sock = fs::symlink_metadata(&sock)
                .map(|m| m.file_type().is_socket())
                .unwrap_or(false);
            if is_sock
                && let Ok(resp) = rpc_call(&sock, Some(tok), "session.ping", json!({}))
                && resp.ok
            {
                let info = bku1_roundtrip(
                    &sock,
                    &encode_bku1_req(
                        OP_SESSION_INFO,
                        1,
                        Some(tok),
                        &session_info_payload(session),
                    ),
                    Duration::from_secs(2),
                )
                .expect("P-BH-7: 0x0f after rebind");
                assert_eq!(info.op, OP_SESSION_INFO_REPLY);
                let (_, pid, _) = decode_session_info_head(&info.body);
                assert_eq!(
                    pid, d.pid,
                    "P-BH-7 ({phase}): rebound socket answered by different pid {pid} != {}",
                    d.pid
                );
                return;
            }
            assert!(
                Instant::now() < deadline,
                "P-BH-7 ({phase}): socket was not rebound within 5s; stderr={}",
                d.stderr_log()
            );
            thread::sleep(Duration::from_millis(50));
        }
    };

    fs::remove_file(&sock).expect("P-BH-7: remove socket");
    wait_rebind("removed");

    fs::remove_file(&sock).expect("P-BH-7: remove socket before replace");
    fs::write(&sock, b"junk").expect("P-BH-7: write junk regular file");
    wait_rebind("replaced-with-regular-file");
}

/// P-BH-8 (P0-4): `BKU1` `0x1b`/`0x9b` `HostCaps` negotiation, Blood `ba run` legacy fallback
/// against static Rust `ba-daemon`, and `BA_HOTLOAD_OTHER_BUILD` (100) rejection of direct
/// plugins with a wrong or missing `ba_blood_direct_abi_tag`.
#[test]
fn p_bh_08_direct_plugin_negotiation_and_abi_guard() {
    let Some(bins) = Bins::require_blood("P-BH-8", true, true) else {
        return;
    };
    let tmp = short_tempdir();
    let cfg = tmp.path().join("cfg");
    let rt_b = tmp.path().join("rt-b");
    let rt_r = tmp.path().join("rt-r");
    let sock_b = rt_b.join("d.sock");
    let sock_r = rt_r.join("d.sock");
    let session = "bh08";
    let tok = "tok-bh08";

    let _db = DaemonProc::start(
        "P-BH-8",
        &bins.blood_daemon,
        &rt_b,
        &cfg,
        &sock_b,
        session,
        &["--token", tok, "--idle-shutdown", "0"],
        &[],
        "db",
    );
    let _dr = DaemonProc::start(
        "P-BH-8",
        &bins.rust_daemon,
        &rt_r,
        &cfg,
        &sock_r,
        session,
        &["--token", tok, "--idle-shutdown", "0"],
        &[],
        "dr",
    );

    // (a) 0x1b HostCaps on Blood vs static Rust ba-daemon.
    let caps_req = encode_bku1_req(OP_HOST_CAPS, 99, Some(tok), &[]);
    let caps_b =
        bku1_roundtrip(&sock_b, &caps_req, Duration::from_secs(5)).expect("P-BH-8: Blood 0x1b");
    assert_eq!(caps_b.op, OP_HOST_CAPS_REPLY, "P-BH-8: expected 0x9b");
    assert_eq!(caps_b.id, 99, "P-BH-8: 0x9b id mismatch");
    assert_eq!(caps_b.body.len(), 20, "P-BH-8: 0x9b body must be 20 bytes");
    let flags = u32::from_le_bytes(caps_b.body[0..4].try_into().unwrap());
    let abi_version = u32::from_le_bytes(caps_b.body[4..8].try_into().unwrap());
    let struct_size = u32::from_le_bytes(caps_b.body[8..12].try_into().unwrap());
    let abi_tag = u64::from_le_bytes(caps_b.body[12..20].try_into().unwrap());
    assert_eq!(flags & 1, 1, "P-BH-8: HostCaps flags bit 0 must be set");
    assert_eq!(
        abi_version,
        ba_ffi::BA_HOST_ABI_VERSION,
        "P-BH-8: HostCaps abi_version mismatch"
    );
    assert_eq!(
        struct_size as usize,
        std::mem::size_of::<ba_ffi::BaHostApi>(),
        "P-BH-8: HostCaps struct_size mismatch"
    );
    assert_ne!(abi_tag, 0, "P-BH-8: HostCaps abi_tag must be non-zero");

    let caps_r =
        bku1_roundtrip(&sock_r, &caps_req, Duration::from_secs(5)).expect("P-BH-8: Rust 0x1b");
    assert_eq!(caps_r.op, OP_ERROR, "P-BH-8: Rust daemon must reject 0x1b");
    let (code_r, _, _) = decode_bku1_error(&caps_r.body);
    assert_eq!(code_r, "SESSION_ERROR", "P-BH-8: expected SESSION_ERROR");

    // (b) Blood `ba run` -> static Rust `ba-daemon` legacy fallback.
    let script = write_box_script(&tmp.path().join("sc"), "LegacyFallbackBox");
    let out = run_ba(
        &bins,
        &bins.blood_ba,
        &rt_r,
        &cfg,
        &sock_r,
        session,
        Some(tok),
        &["run", script.to_str().unwrap()],
        &[],
    );
    assert!(
        out.status.success(),
        "P-BH-8: Blood ba run -> Rust ba-daemon failed: stdout={:?} stderr={:?}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    let run_json = parse_stdout_json("P-BH-8", &out);
    let plugin_path = PathBuf::from(
        run_json["blood"]["plugin"]
            .as_str()
            .unwrap_or_else(|| panic!("P-BH-8: missing blood.plugin in {run_json}")),
    );
    assert!(
        has_exported_symbol(&plugin_path, "ba_blood_entry"),
        "P-BH-8: fallback plugin {} must export ba_blood_entry",
        plugin_path.display()
    );
    assert!(
        !has_exported_symbol(&plugin_path, "ba_blood_entry_direct"),
        "P-BH-8: fallback plugin {} must NOT export ba_blood_entry_direct",
        plugin_path.display()
    );
    let insp = rpc_ok("P-BH-8", &sock_r, Some(tok), "scene.inspect", json!({}));
    assert!(
        insp.to_string().contains("LegacyFallbackBox"),
        "P-BH-8: LegacyFallbackBox missing in Rust daemon scene: {insp}"
    );

    // (c) Direct plugin ABI tag guard on Blood ba-daemon.
    let cache_b = rt_b.join("blood-cache");
    fs::create_dir_all(&cache_b).expect("create blood-cache");
    let cases = [
        ("wrong", "a".repeat(64), true),
        ("missing", "b".repeat(64), false),
    ];
    for (label, hex, with_tag) in cases {
        let marker = tmp.path().join(format!("executed_{label}"));
        let c_src = tmp.path().join(format!("bad_{label}.c"));
        let tag_fn = if with_tag {
            "uint64_t ba_blood_direct_abi_tag(void) { return 0xDEADBEEFCAFEBABEULL; }\n"
        } else {
            ""
        };
        let code = format!(
            "#include <stdint.h>\n#include <stdio.h>\n{tag_fn}int32_t ba_blood_entry_direct(uint64_t s) {{\n    (void)s;\n    FILE *f = fopen(\"{}\", \"w\");\n    if (f) {{ fputs(\"ran\", f); fclose(f); }}\n    return 0;\n}}\n",
            marker.display()
        );
        fs::write(&c_src, code).expect("write bad plugin c");
        let plugin = cache_b.join(format!("{hex}.{LIB_EXT}"));
        compile_shared_c("P-BH-8", &c_src, &plugin);

        let resp = rpc_call(
            &sock_b,
            Some(tok),
            "program.run",
            json!({"plugin": plugin.to_string_lossy()}),
        )
        .expect("P-BH-8: program.run rpc");
        assert!(
            !resp.ok,
            "P-BH-8 ({label}): direct plugin with bad ABI tag must be rejected"
        );
        let err = resp.error.expect("P-BH-8: error body");
        let details = err
            .details
            .unwrap_or_else(|| panic!("P-BH-8 ({label}): missing error details: {}", err.message));
        assert_eq!(
            details["status"],
            json!(100),
            "P-BH-8 ({label}): expected status 100, got {details}"
        );
        assert_eq!(
            details["status_name"],
            json!("BA_HOTLOAD_OTHER_BUILD"),
            "P-BH-8 ({label}): expected BA_HOTLOAD_OTHER_BUILD, got {details}"
        );
        assert!(
            !marker.exists(),
            "P-BH-8 ({label}): ba_blood_entry_direct was executed despite ABI tag rejection!"
        );
    }
}

/// P-BH-9 (P1-4): Blood `ba program.run` parameter parity with Rust `ba program.run` for
/// `inputs`, `args`, `post_render`, `--denoise false`, `--include_qa false/true`, `--params`,
/// and `--json`.
#[test]
fn p_bh_09_program_run_param_parity() {
    let Some(bins) = Bins::require_blood("P-BH-9", true, true) else {
        return;
    };
    let tmp = short_tempdir();
    let cfg = tmp.path().join("cfg");
    let rt_b = tmp.path().join("rt-b");
    let rt_r = tmp.path().join("rt-r");
    let sock_b = rt_b.join("d.sock");
    let sock_r = rt_r.join("d.sock");
    let session = "bh09";
    let tok = "tok-bh09";

    let _db = DaemonProc::start(
        "P-BH-9",
        &bins.blood_daemon,
        &rt_b,
        &cfg,
        &sock_b,
        session,
        &["--token", tok, "--idle-shutdown", "0"],
        &[],
        "db",
    );
    let _dr = DaemonProc::start(
        "P-BH-9",
        &bins.rust_daemon,
        &rt_r,
        &cfg,
        &sock_r,
        session,
        &["--token", tok, "--idle-shutdown", "0"],
        &[],
        "dr",
    );

    let sc_dir = tmp.path().join("sc");
    fs::create_dir_all(&sc_dir).unwrap();
    let script = sc_dir.join("main.blood");
    fs::write(
        &script,
        "pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {\n    let name = baku.arg_str(\"name\", \"DefaultP9\")\n    let _ = s.box(name, 1.0, 1.0, 1.0)?\n}\n",
    )
    .unwrap();
    let script_s = script.to_str().unwrap();

    // --denoise false + --include_qa false vs --include_qa true
    for qa_flag in ["false", "true"] {
        let args = [
            "program.run",
            "--path",
            script_s,
            "--denoise",
            "false",
            "--include_qa",
            qa_flag,
        ];
        let ob = run_ba(
            &bins,
            &bins.blood_ba,
            &rt_b,
            &cfg,
            &sock_b,
            session,
            Some(tok),
            &args,
            &[],
        );
        let or = run_ba(
            &bins,
            &bins.rust_ba,
            &rt_r,
            &cfg,
            &sock_r,
            session,
            Some(tok),
            &args,
            &[],
        );
        assert_eq!(
            ob.status.code(),
            or.status.code(),
            "P-BH-9 (include_qa={qa_flag}): exit mismatch blood={:?} rust={:?} b_err={:?} r_err={:?}",
            ob.status.code(),
            or.status.code(),
            String::from_utf8_lossy(&ob.stderr),
            String::from_utf8_lossy(&or.stderr)
        );
        assert!(
            ob.status.success(),
            "P-BH-9 (include_qa={qa_flag}): failed: {}",
            String::from_utf8_lossy(&ob.stderr)
        );
        let jb = parse_stdout_json("P-BH-9", &ob);
        let jr = parse_stdout_json("P-BH-9", &or);
        assert_eq!(
            jb.get("qa").is_some_and(|v| !v.is_null()),
            jr.get("qa").is_some_and(|v| !v.is_null()),
            "P-BH-9 (include_qa={qa_flag}): qa presence mismatch blood={jb} rust={jr}"
        );
        assert_eq!(
            jb.get("qa").is_some_and(|v| !v.is_null()),
            qa_flag == "true",
            "P-BH-9 (include_qa={qa_flag}): unexpected qa field: {jb}"
        );
    }

    // Export a real .glb to pass via `inputs`.
    let glb = tmp.path().join("in.glb");
    rpc_ok(
        "P-BH-9",
        &sock_b,
        Some(tok),
        "export.glb",
        json!({"path": glb.to_string_lossy()}),
    );

    // --json and --params with inputs, args, post_render, denoise=false, include_qa=false.
    for (flag, box_name) in [("--json", "FromJsonP9"), ("--params", "FromParamsP9")] {
        let payload = json!({
            "path": script_s,
            "inputs": [glb.to_string_lossy()],
            "args": [format!("name={box_name}")],
            "post_render": {},
            "denoise": false,
            "include_qa": false,
        })
        .to_string();
        let ob = run_ba(
            &bins,
            &bins.blood_ba,
            &rt_b,
            &cfg,
            &sock_b,
            session,
            Some(tok),
            &["program.run", flag, &payload],
            &[],
        );
        let or = run_ba(
            &bins,
            &bins.rust_ba,
            &rt_r,
            &cfg,
            &sock_r,
            session,
            Some(tok),
            &["program.run", flag, &payload],
            &[],
        );
        assert_eq!(
            ob.status.code(),
            or.status.code(),
            "P-BH-9 ({flag}): exit mismatch blood={:?} rust={:?} b_err={:?} r_err={:?}",
            ob.status.code(),
            or.status.code(),
            String::from_utf8_lossy(&ob.stderr),
            String::from_utf8_lossy(&or.stderr)
        );
        if ob.status.success() {
            let insp = rpc_ok("P-BH-9", &sock_b, Some(tok), "scene.inspect", json!({}));
            assert!(
                insp.to_string().contains(box_name),
                "P-BH-9 ({flag}): {box_name} missing from scene: {insp}"
            );
        }
    }

    // Wire-level proof that `--denoise false` is forwarded as boolean `false` (not `true`).
    let cap = CaptureServer::start(tmp.path(), "cap.sock");
    let fake_plugin = rt_b
        .join("blood-cache")
        .join(format!("{}.{LIB_EXT}", "c".repeat(64)));
    let fake_plugin_s = fake_plugin.to_str().unwrap();
    let ob = run_ba(
        &bins,
        &bins.blood_ba,
        &rt_b,
        &cfg,
        &cap.sock,
        session,
        Some(tok),
        &[
            "program.run",
            "--plugin",
            fake_plugin_s,
            "--denoise",
            "false",
            "--include_qa",
            "false",
        ],
        &[],
    );
    let rec_b = cap.take();
    let or = run_ba(
        &bins,
        &bins.rust_ba,
        &rt_r,
        &cfg,
        &cap.sock,
        session,
        Some(tok),
        &[
            "program.run",
            "--plugin",
            fake_plugin_s,
            "--denoise",
            "false",
            "--include_qa",
            "false",
        ],
        &[],
    );
    let rec_r = cap.take();
    assert_eq!(
        ob.status.code(),
        or.status.code(),
        "P-BH-9 (wire): exit mismatch b_err={:?} r_err={:?}",
        String::from_utf8_lossy(&ob.stderr),
        String::from_utf8_lossy(&or.stderr)
    );
    assert_eq!(
        rec_b.len(),
        1,
        "P-BH-9 (wire): expected 1 Blood request: {rec_b:?}"
    );
    assert_eq!(
        rec_r.len(),
        1,
        "P-BH-9 (wire): expected 1 Rust request: {rec_r:?}"
    );
    assert_eq!(
        rec_b[0].1["denoise"],
        json!(false),
        "P-BH-9 (wire): --denoise false misparsed: {:?}",
        rec_b[0].1
    );
    assert_eq!(
        rec_b[0].1["include_qa"],
        json!(false),
        "P-BH-9 (wire): --include_qa false misparsed: {:?}",
        rec_b[0].1
    );
    assert_eq!(
        rec_b[0].1["denoise"], rec_r[0].1["denoise"],
        "P-BH-9 (wire): denoise mismatch vs Rust"
    );
}

/// P-BH-10 (P1-5): `ba_bridge_daemon_producer_gen` equals the exact `producer_generation`
/// reported by `BKU1` `0x0f` `SessionInfo` (not `scene_revision` 0/1/2), and stays constant
/// across reads (`session.info`, `scene.inspect`).
#[test]
fn p_bh_10_true_producer_generation() {
    let Some(bins) = Bins::require_blood("P-BH-10", false, false) else {
        return;
    };
    let tmp = short_tempdir();
    let cfg = tmp.path().join("cfg");
    let rt = tmp.path().join("rt");
    let sock = rt.join("d.sock");
    let session = "bh10";
    let tok = "tok-bh10";

    // (a) Live Blood ba-daemon: 0x0f matches session.info and is stable across reads.
    let _d = DaemonProc::start(
        "P-BH-10",
        &bins.blood_daemon,
        &rt,
        &cfg,
        &sock,
        session,
        &["--token", tok, "--idle-shutdown", "0"],
        &[],
        "d",
    );
    let f1 = bku1_roundtrip(
        &sock,
        &encode_bku1_req(
            OP_SESSION_INFO,
            1,
            Some(tok),
            &session_info_payload(session),
        ),
        Duration::from_secs(5),
    )
    .expect("P-BH-10: 0x0f #1");
    assert_eq!(f1.op, OP_SESSION_INFO_REPLY);
    let (_, _, gen1) = decode_session_info_head(&f1.body);
    assert!(
        !matches!(gen1, 0 | 1 | 2),
        "P-BH-10: producer_generation looks like scene_revision ({gen1})"
    );
    let info = rpc_ok("P-BH-10", &sock, Some(tok), "session.info", json!({}));
    if let Some(info_gen) = info.get("producer_generation").and_then(Value::as_u64) {
        assert_eq!(
            info_gen, gen1,
            "P-BH-10: session.info producer_generation {info_gen} != BKU1 0x0f {gen1}"
        );
    }
    let _ = rpc_ok("P-BH-10", &sock, Some(tok), "scene.inspect", json!({}));
    let f2 = bku1_roundtrip(
        &sock,
        &encode_bku1_req(
            OP_SESSION_INFO,
            2,
            Some(tok),
            &session_info_payload(session),
        ),
        Duration::from_secs(5),
    )
    .expect("P-BH-10: 0x0f #2");
    let (_, _, gen2) = decode_session_info_head(&f2.body);
    assert_eq!(
        gen1, gen2,
        "P-BH-10: producer_generation changed across reads: {gen1} -> {gen2}"
    );

    // (b) Direct libba_ffi check in an isolated child process (avoids in-process TMPDIR set_var).
    let rt_c = tmp.path().join("rt-c");
    fs::create_dir_all(&rt_c).unwrap();
    let sock_c = rt_c.join("c.sock");
    let mut bsl = Vec::new();
    let kvs = [
        "runtime_root",
        rt_c.to_str().unwrap(),
        "socket",
        sock_c.to_str().unwrap(),
        "session",
        "bh10c",
        "gpu",
        "false",
        "idle_shutdown_secs",
        "0",
    ];
    bsl.extend_from_slice(&(kvs.len() as u32).to_le_bytes());
    for item in kvs {
        push_wire_str(&mut bsl, item);
    }
    let bsl_path = tmp.path().join("opts.bsl");
    let req_path = tmp.path().join("req.bin");
    let out_path = tmp.path().join("reply.bin");
    fs::write(&bsl_path, &bsl).unwrap();
    fs::write(&req_path, session_info_payload("bh10c")).unwrap();

    let c_src = tmp.path().join("pgen.c");
    fs::write(
        &c_src,
        r#"
#include <dlfcn.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

static uint8_t *slurp(const char *p, size_t *out_n) {
    FILE *f = fopen(p, "rb");
    if (!f) return NULL;
    fseek(f, 0, SEEK_END);
    long n = ftell(f);
    fseek(f, 0, SEEK_SET);
    uint8_t *b = (uint8_t *)malloc((size_t)(n > 0 ? n : 1));
    if (n > 0 && fread(b, 1, (size_t)n, f) != (size_t)n) { fclose(f); free(b); return NULL; }
    fclose(f);
    *out_n = (size_t)n;
    return b;
}

int main(int argc, char **argv) {
    if (argc != 5) return 2;
    void *lib = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);
    if (!lib) { fprintf(stderr, "dlopen: %s\n", dlerror()); return 3; }
    uint64_t (*d_new)(const uint8_t *, size_t) = dlsym(lib, "ba_bridge_daemon_new");
    uint64_t (*d_gen)(uint64_t) = dlsym(lib, "ba_bridge_daemon_producer_gen");
    int32_t (*d_disp)(uint64_t, uint8_t, uint32_t, const uint8_t *, size_t) =
        dlsym(lib, "ba_bridge_daemon_bku1_dispatch");
    void (*d_free)(uint64_t) = dlsym(lib, "ba_bridge_daemon_free");
    uint64_t (*out_len)(void) = dlsym(lib, "ba_bridge_out_len");
    uint64_t (*out_copy)(uint8_t *, size_t) = dlsym(lib, "ba_bridge_out_copy");
    if (!d_new || !d_gen || !d_disp || !d_free || !out_len || !out_copy) return 4;

    size_t opts_n = 0, req_n = 0;
    uint8_t *opts = slurp(argv[2], &opts_n);
    uint8_t *req = slurp(argv[3], &req_n);
    if (!opts || !req) return 5;

    uint64_t h = d_new(opts, opts_n);
    if (h == 0) return 6;
    uint64_t g1 = d_gen(h);
    if (d_disp(h, 0x0f, 1, req, req_n) != 0) { d_free(h); return 7; }
    uint64_t n = out_len();
    uint8_t *rep = (uint8_t *)malloc((size_t)(n > 0 ? n : 1));
    out_copy(rep, (size_t)n);
    uint64_t g2 = d_gen(h);
    d_free(h);

    FILE *fo = fopen(argv[4], "wb");
    if (!fo) return 8;
    fwrite(rep, 1, (size_t)n, fo);
    fclose(fo);
    printf("%llu %llu\n", (unsigned long long)g1, (unsigned long long)g2);
    return 0;
}
"#,
    )
    .unwrap();
    let prog = tmp.path().join("pgen");
    let mut cc = Command::new("cc");
    cc.arg(&c_src).arg("-o").arg(&prog);
    if cfg!(target_os = "linux") {
        cc.arg("-ldl");
    }
    let cc_out = cc.output().expect("invoke cc");
    assert!(
        cc_out.status.success(),
        "P-BH-10: cc pgen failed: {}",
        String::from_utf8_lossy(&cc_out.stderr)
    );
    let run = Command::new(&prog)
        .arg(&bins.blood_lib)
        .arg(&bsl_path)
        .arg(&req_path)
        .arg(&out_path)
        .env("XDG_CONFIG_HOME", &cfg)
        .env("BAKU_RUNTIME_DIR", &rt_c)
        .env("BAKU_GPU", "0")
        .output()
        .expect("run pgen");
    assert!(
        run.status.success(),
        "P-BH-10: pgen failed ({}): stderr={}",
        run.status,
        String::from_utf8_lossy(&run.stderr)
    );
    let text = String::from_utf8_lossy(&run.stdout);
    let mut parts = text.split_whitespace();
    let g1: u64 = parts.next().unwrap().parse().unwrap();
    let g2: u64 = parts.next().unwrap().parse().unwrap();
    let raw = fs::read(&out_path).unwrap();
    let mut cursor = raw.as_slice();
    let frame = loop {
        let f = read_bku1_frame(&mut cursor).expect("P-BH-10: parse pgen reply");
        if f.op != OP_HEARTBEAT {
            break f;
        }
    };
    assert_eq!(frame.op, OP_SESSION_INFO_REPLY, "P-BH-10: expected 0x8f");
    let (_, _, info_gen) = decode_session_info_head(&frame.body);
    assert_eq!(
        g1, info_gen,
        "P-BH-10: daemon_producer_gen ({g1}) != 0x0f producer_generation ({info_gen})"
    );
    assert_eq!(
        g1, g2,
        "P-BH-10: daemon_producer_gen changed across 0x0f read"
    );
    assert!(
        !matches!(g1, 0 | 1 | 2),
        "P-BH-10: daemon_producer_gen looks like scene_revision ({g1})"
    );
}

/// P-BH-11 (P1-7): Explicit `--token ""` enforces authentication (requiring an empty token),
/// while `BAKU_TOKEN=""` in the environment leaves auth disabled, matching Rust `ba-daemon`.
#[test]
fn p_bh_11_explicit_empty_token_enforced() {
    let Some(bins) = Bins::require_blood("P-BH-11", false, true) else {
        return;
    };
    let tmp = short_tempdir();
    let cfg = tmp.path().join("cfg");
    let rt = tmp.path().join("rt");
    let sock = rt.join("d.sock");
    let session = "bh11";

    let _d = DaemonProc::start(
        "P-BH-11",
        &bins.blood_daemon,
        &rt,
        &cfg,
        &sock,
        session,
        &["--token", "", "--idle-shutdown", "0"],
        &[],
        "d",
    );
    let payload = session_info_payload(session);

    // No FLAG_TOKEN -> AUTH_ERROR.
    let r_none = bku1_roundtrip(
        &sock,
        &encode_bku1_req(OP_SESSION_INFO, 1, None, &payload),
        Duration::from_secs(5),
    )
    .expect("P-BH-11: no token");
    assert_eq!(r_none.op, OP_ERROR, "P-BH-11: missing token must fail");
    assert_eq!(decode_bku1_error(&r_none.body).0, "AUTH_ERROR");

    // FLAG_TOKEN with "wrong" -> AUTH_ERROR.
    let r_wrong = bku1_roundtrip(
        &sock,
        &encode_bku1_req(OP_SESSION_INFO, 2, Some("wrong"), &payload),
        Duration::from_secs(5),
    )
    .expect("P-BH-11: wrong token");
    assert_eq!(r_wrong.op, OP_ERROR, "P-BH-11: wrong token must fail");
    assert_eq!(decode_bku1_error(&r_wrong.body).0, "AUTH_ERROR");

    // FLAG_TOKEN with "" -> 0x8f success.
    let r_empty = bku1_roundtrip(
        &sock,
        &encode_bku1_req(OP_SESSION_INFO, 3, Some(""), &payload),
        Duration::from_secs(5),
    )
    .expect("P-BH-11: empty token");
    assert_eq!(
        r_empty.op, OP_SESSION_INFO_REPLY,
        "P-BH-11: explicit empty token must succeed, got 0x{:02x}",
        r_empty.op
    );

    // Blood ba --token "" -> succeeds; without --token -> AUTH_ERROR.
    let ok_out = run_ba(
        &bins,
        &bins.blood_ba,
        &rt,
        &cfg,
        &sock,
        session,
        Some(""),
        &["session.ping"],
        &[],
    );
    assert!(
        ok_out.status.success(),
        "P-BH-11: ba --token \"\" session.ping failed: {}",
        String::from_utf8_lossy(&ok_out.stderr)
    );
    let deny_out = run_ba(
        &bins,
        &bins.blood_ba,
        &rt,
        &cfg,
        &sock,
        session,
        None,
        &["session.ping"],
        &[],
    );
    assert!(
        !deny_out.status.success(),
        "P-BH-11: ba session.ping without --token must fail"
    );
    let combined = format!(
        "{}{}",
        String::from_utf8_lossy(&deny_out.stdout),
        String::from_utf8_lossy(&deny_out.stderr)
    );
    assert!(
        combined.contains("AUTH_ERROR"),
        "P-BH-11: expected AUTH_ERROR, got {combined:?}"
    );

    // BAKU_TOKEN="" env leaves auth disabled on both Blood and Rust ba-daemon.
    for (tag, bin) in [("env-b", &bins.blood_daemon), ("env-r", &bins.rust_daemon)] {
        let rt_e = tmp.path().join(tag);
        let sock_e = rt_e.join("d.sock");
        let _de = DaemonProc::start(
            "P-BH-11",
            bin,
            &rt_e,
            &cfg,
            &sock_e,
            session,
            &["--idle-shutdown", "0"],
            &[("BAKU_TOKEN", "")],
            tag,
        );
        let r = bku1_roundtrip(
            &sock_e,
            &encode_bku1_req(OP_SESSION_INFO, 4, None, &payload),
            Duration::from_secs(5),
        )
        .expect("P-BH-11: env empty token");
        assert_eq!(
            r.op, OP_SESSION_INFO_REPLY,
            "P-BH-11 ({tag}): BAKU_TOKEN=\"\" must leave auth disabled, got 0x{:02x}",
            r.op
        );
    }
}

/// P-BH-12 (P1-8): `.sdk-direct-hash` / `.verified-blood` atomic locked writes, stale-key
/// invalidation, 4-way concurrent `ba run` on a fresh cache, and `hash_blood_pkg_dir`
/// relative-path sensitivity.
#[test]
fn p_bh_12_sdk_direct_hash_invalidation_and_relpath() {
    let Some(bins) = Bins::require_blood("P-BH-12", true, false) else {
        return;
    };
    let tmp = short_tempdir();
    let cfg = tmp.path().join("cfg");
    let rt = tmp.path().join("rt");
    let sock = rt.join("d.sock");
    let session = "bh12";
    let tok = "tok-bh12";
    let script = write_box_script(&tmp.path().join("sc"), "CacheBox");
    let script_s = script.to_str().unwrap();

    let _d = DaemonProc::start(
        "P-BH-12",
        &bins.blood_daemon,
        &rt,
        &cfg,
        &sock,
        session,
        &["--token", tok, "--idle-shutdown", "0"],
        &[],
        "d",
    );

    let out1 = run_ba(
        &bins,
        &bins.blood_ba,
        &rt,
        &cfg,
        &sock,
        session,
        Some(tok),
        &["run", script_s],
        &[],
    );
    assert!(
        out1.status.success(),
        "P-BH-12: initial ba run failed: {}",
        String::from_utf8_lossy(&out1.stderr)
    );
    let cache = rt.join("blood-cache");
    let sdk_stamp = cache.join(".sdk-direct-hash");
    let ver_stamp = cache.join(".verified-blood");
    assert!(sdk_stamp.is_file(), "P-BH-12: missing .sdk-direct-hash");
    assert!(ver_stamp.is_file(), "P-BH-12: missing .verified-blood");
    let mut leftovers = Vec::new();
    collect_tmp_files(&cache, &mut leftovers);
    assert!(
        leftovers.is_empty(),
        "P-BH-12: leftover .tmp.* files: {leftovers:?}"
    );

    // Overwrite .sdk-direct-hash with a stale key and verify regeneration.
    let orig_stamp = fs::read_to_string(&sdk_stamp).unwrap();
    let stale = format!("{}\n{}", "0".repeat(64), "1".repeat(64));
    assert_ne!(orig_stamp, stale);
    fs::write(&sdk_stamp, &stale).unwrap();
    let out2 = run_ba(
        &bins,
        &bins.blood_ba,
        &rt,
        &cfg,
        &sock,
        session,
        Some(tok),
        &["run", script_s],
        &[],
    );
    assert!(
        out2.status.success(),
        "P-BH-12: re-run after stale .sdk-direct-hash failed: {}",
        String::from_utf8_lossy(&out2.stderr)
    );
    let regen_stamp = fs::read_to_string(&sdk_stamp).unwrap();
    assert_eq!(
        regen_stamp, orig_stamp,
        "P-BH-12: .sdk-direct-hash was not regenerated to the real key/hash"
    );

    // 4 concurrent Blood `ba run` invocations against a fresh blood-cache/.
    let rt2 = tmp.path().join("rt2");
    let sock2 = rt2.join("d.sock");
    let _d2 = DaemonProc::start(
        "P-BH-12",
        &bins.blood_daemon,
        &rt2,
        &cfg,
        &sock2,
        "bh12c",
        &["--token", tok, "--idle-shutdown", "0"],
        &[],
        "d2",
    );
    let bins_arc = Arc::new(bins);
    let mut handles = Vec::new();
    for _ in 0..4 {
        let b = Arc::clone(&bins_arc);
        let rt_c = rt2.clone();
        let cfg_c = cfg.clone();
        let sock_c = sock2.clone();
        let sc_c = script.clone();
        handles.push(thread::spawn(move || {
            run_ba(
                &b,
                &b.blood_ba,
                &rt_c,
                &cfg_c,
                &sock_c,
                "bh12c",
                Some(tok),
                &["run", sc_c.to_str().unwrap()],
                &[],
            )
        }));
    }
    for (i, h) in handles.into_iter().enumerate() {
        let out = h.join().expect("P-BH-12: worker thread panicked");
        assert!(
            out.status.success(),
            "P-BH-12: concurrent ba run #{i} failed: stdout={:?} stderr={:?}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
    }
    let mut leftovers2 = Vec::new();
    collect_tmp_files(&rt2.join("blood-cache"), &mut leftovers2);
    assert!(
        leftovers2.is_empty(),
        "P-BH-12: leftover .tmp.* after concurrent runs: {leftovers2:?}"
    );

    // Relative-path sensitivity of hash_blood_pkg_dir via an extension.toml [blood] package.
    let run_with_ext_subdir = |tag: &str, subdir: &str| -> String {
        let exts = tmp.path().join(format!("exts-{tag}"));
        let pkg_root = exts.join("relpkg");
        let blood_dir = pkg_root.join("blood");
        fs::create_dir_all(blood_dir.join(subdir)).unwrap();
        fs::write(
            pkg_root.join("extension.toml"),
            "[extension]\nid = \"test.relpkg\"\nversion = \"0.1.0\"\n\n[native]\nabi_version = 2\nlibrary = \"relpkg\"\n\n[blood]\npackage = \"relpkg\"\npath = \"blood\"\n",
        )
        .unwrap();
        fs::write(
            blood_dir.join("package.blood"),
            "Package {\n    name: \"relpkg\"\n    version: \"0.1.0\"\n}\n",
        )
        .unwrap();
        fs::write(
            blood_dir.join("lib.blood"),
            "namespace relpkg\npub fn root_ok() -> u32 { 0u32 }\n",
        )
        .unwrap();
        fs::write(
            blood_dir.join(subdir).join("a.blood"),
            "namespace relpkg\npub fn marker() -> u32 { 1u32 }\n",
        )
        .unwrap();
        let rt_e = tmp.path().join(format!("rt-{tag}"));
        let sock_e = rt_e.join("d.sock");
        let _de = DaemonProc::start(
            "P-BH-12",
            &bins_arc.blood_daemon,
            &rt_e,
            &cfg,
            &sock_e,
            tag,
            &["--token", tok, "--idle-shutdown", "0"],
            &[],
            tag,
        );
        let exts_s = exts.to_str().unwrap();
        let out = run_ba(
            &bins_arc,
            &bins_arc.blood_ba,
            &rt_e,
            &cfg,
            &sock_e,
            tag,
            Some(tok),
            &["run", script_s],
            &[("BA_EXTENSIONS_DIR", exts_s), ("BAKU_EXTENSIONS", exts_s)],
        );
        assert!(
            out.status.success(),
            "P-BH-12 ({tag}): ba run with ext failed: stdout={:?} stderr={:?}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
        let j = parse_stdout_json("P-BH-12", &out);
        j["blood"]["artifact_hash"]
            .as_str()
            .unwrap_or_else(|| panic!("P-BH-12 ({tag}): missing blood.artifact_hash in {j}"))
            .to_string()
    };

    let h_sub = run_with_ext_subdir("extsub", "sub");
    let h_other = run_with_ext_subdir("extother", "other");
    assert_ne!(
        h_sub, h_other,
        "P-BH-12: moving sub/a.blood to other/a.blood must change artifact_hash (both {h_sub})"
    );
}

fn malformed_bku1_cases(session: &str, id: u32) -> Vec<(&'static str, Vec<u8>)> {
    let valid_0f = session_info_payload(session);
    let mut trailing_0f = valid_0f.clone();
    trailing_0f.push(0);
    let mut trunc_0f = Vec::new();
    push_wire_str(&mut trunc_0f, session); // missing want_digest and camera
    let trunc_tok = vec![10, 0, 0, 0, b'a', b'b'];
    vec![
        ("unknown_0x0b", encode_bku1_raw(0x0b, 0, 0, id, &[])),
        ("unknown_0x7f", encode_bku1_raw(0x7f, 0, 0, id, &[])),
        (
            "reserved_1",
            encode_bku1_raw(OP_SESSION_INFO, 0, 1, id, &valid_0f),
        ),
        (
            "flags_3",
            encode_bku1_raw(OP_SESSION_INFO, 3, 0, id, &valid_0f),
        ),
        (
            "truncated_token",
            encode_bku1_raw(OP_SESSION_INFO, BKU1_FLAG_TOKEN, 0, id, &trunc_tok),
        ),
        (
            "truncated_0x0f",
            encode_bku1_raw(OP_SESSION_INFO, 0, 0, id, &trunc_0f),
        ),
        (
            "trailing_0x0f",
            encode_bku1_raw(OP_SESSION_INFO, 0, 0, id, &trailing_0f),
        ),
    ]
}

/// P-BH-13 (P1-9): Malformed `BKU1` frames with non-zero `id` return byte-for-byte identical
/// `0x80` error frames (`id == 0`, `SESSION_ERROR`, `"invalid baku.bin-rpc/1 frame"`) from Blood
/// `ba-daemon` and Rust `ba-daemon`, including unauthenticated frames on a token-protected daemon.
#[tear_pbt::test(profile = "pr")]
fn p_bh_13_bku1_malformed_frame_id_zero() {
    let Some(bins) = Bins::require_blood("P-BH-13", false, true) else {
        return;
    };
    let tmp = short_tempdir();
    let cfg = tmp.path().join("cfg");
    let session = "bh13";
    let tok = "tok-bh13";

    let rt_bo = tmp.path().join("bo");
    let rt_ro = tmp.path().join("ro");
    let rt_bt = tmp.path().join("bt");
    let rt_rt = tmp.path().join("rt");
    let sock_bo = rt_bo.join("d.sock");
    let sock_ro = rt_ro.join("d.sock");
    let sock_bt = rt_bt.join("d.sock");
    let sock_rt = rt_rt.join("d.sock");

    let _dbo = DaemonProc::start(
        "P-BH-13",
        &bins.blood_daemon,
        &rt_bo,
        &cfg,
        &sock_bo,
        session,
        &["--idle-shutdown", "0"],
        &[],
        "bo",
    );
    let _dro = DaemonProc::start(
        "P-BH-13",
        &bins.rust_daemon,
        &rt_ro,
        &cfg,
        &sock_ro,
        session,
        &["--idle-shutdown", "0"],
        &[],
        "ro",
    );
    let _dbt = DaemonProc::start(
        "P-BH-13",
        &bins.blood_daemon,
        &rt_bt,
        &cfg,
        &sock_bt,
        session,
        &["--token", tok, "--idle-shutdown", "0"],
        &[],
        "bt",
    );
    let _drt = DaemonProc::start(
        "P-BH-13",
        &bins.rust_daemon,
        &rt_rt,
        &cfg,
        &sock_rt,
        session,
        &["--token", tok, "--idle-shutdown", "0"],
        &[],
        "rt",
    );

    let check_pair = |mode: &str, sb: &Path, sr: &Path, label: &str, wire: &[u8]| {
        let fb = bku1_roundtrip(sb, wire, Duration::from_secs(5))
            .unwrap_or_else(|e| panic!("P-BH-13 ({mode}/{label}): Blood read failed: {e}"));
        let fr = bku1_roundtrip(sr, wire, Duration::from_secs(5))
            .unwrap_or_else(|e| panic!("P-BH-13 ({mode}/{label}): Rust read failed: {e}"));
        assert_eq!(fb.op, OP_ERROR, "P-BH-13 ({mode}/{label}): expected 0x80");
        assert_eq!(fb.flags, 0, "P-BH-13 ({mode}/{label}): expected flags == 0");
        assert_eq!(
            fb.reserved, 0,
            "P-BH-13 ({mode}/{label}): expected reserved == 0"
        );
        assert_eq!(fb.id, 0, "P-BH-13 ({mode}/{label}): expected id == 0");
        let (code, msg, _) = decode_bku1_error(&fb.body);
        assert_eq!(code, "SESSION_ERROR", "P-BH-13 ({mode}/{label}): code");
        assert_eq!(
            msg, "invalid baku.bin-rpc/1 frame",
            "P-BH-13 ({mode}/{label}): message"
        );
        assert_eq!(
            fb.raw, fr.raw,
            "P-BH-13 ({mode}/{label}): Blood 0x80 frame differs from Rust"
        );
    };

    // Deterministic id = 42 across all malformed cases on both open and token-protected daemons.
    for (label, wire) in malformed_bku1_cases(session, 42) {
        check_pair("open", &sock_bo, &sock_ro, label, &wire);
        check_pair("token-protected", &sock_bt, &sock_rt, label, &wire);
    }

    // Randomized non-zero ids and case selection via tear-pbt.
    property(
        r#gen::tuple((r#gen::u32_range(1..=u32::MAX), r#gen::u8_range(0..=6))),
        |_, (id, idx)| {
            let cases = malformed_bku1_cases(session, id);
            let (label, wire) = &cases[usize::from(idx)];
            check_pair("pbt-token", &sock_bt, &sock_rt, label, wire);
        },
    )
    .seed(0x5042_4813)
    .property_id("P-BH-13")
    .title("malformed BKU1 frames return identical id=0 0x80 error frames")
    .check();
}

fn scan_for_forbidden(dir: &Path, needles: &[&str], hits: &mut Vec<String>) {
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            let name = entry.file_name();
            if name == ".blood" || name == "target" {
                continue;
            }
            scan_for_forbidden(&path, needles, hits);
        } else if path.is_file()
            && let Ok(text) = fs::read_to_string(&path)
        {
            for (line_no, line) in text.lines().enumerate() {
                for needle in needles {
                    if line.contains(needle) {
                        hits.push(format!("{}:{}: {needle}", path.display(), line_no + 1));
                    }
                }
            }
        }
    }
}

/// P-BH-14 (P1-6 & P1-10): Zero JSON in `blood/ba/dispatch_cmd.blood`, `blood/`, and
/// `crates/ba-host-bridge/`; `bake` / `bake.cycles` / `bake.snow` flag parity vs Rust `ba`;
/// `libba_ffi` exports `ba_scene_set_render_engine` (slot 298) matching `ba_ffi::BA_HOST_API`,
/// and `s.render_engine(...)` runs end to end through Blood `ba` + Blood `ba-daemon`.
#[test]
fn p_bh_14_zero_json_bake_args_and_slot_298() {
    let root = repo_root();

    // (a) Static zero-JSON checks.
    let dispatch = fs::read_to_string(root.join("blood/ba/dispatch_cmd.blood"))
        .expect("read dispatch_cmd.blood");
    for forbidden in ["json", "JSON", "push_json", "escape_json", "\",\"", "\"[\""] {
        assert!(
            !dispatch.contains(forbidden),
            "P-BH-14: blood/ba/dispatch_cmd.blood contains forbidden token {forbidden:?}"
        );
    }
    let mut hits = Vec::new();
    scan_for_forbidden(
        &root.join("blood"),
        &["std.json", "serde_json", "json!"],
        &mut hits,
    );
    scan_for_forbidden(
        &root.join("crates/ba-host-bridge"),
        &["std.json", "serde_json", "json!"],
        &mut hits,
    );
    assert!(
        hits.is_empty(),
        "P-BH-14: forbidden JSON references found: {hits:?}"
    );

    let Some(bins) = Bins::require_blood("P-BH-14", true, true) else {
        return;
    };
    let tmp = short_tempdir();
    let cfg = tmp.path().join("cfg");
    let rt_b = tmp.path().join("rt-b");
    let rt_r = tmp.path().join("rt-r");
    fs::create_dir_all(&rt_b).unwrap();
    fs::create_dir_all(&rt_r).unwrap();

    // (b) Wire-level parity for bake, bake.cycles, and bake.snow flags.
    let cap = CaptureServer::start(tmp.path(), "bake.sock");
    let bake_cases: &[(&str, &[&str])] = &[
        (
            "bake_sources",
            &[
                "bake",
                "--object",
                "Cube",
                "--path",
                "/tmp/bh14.png",
                "--sources",
                "a,b",
                "--material-slots",
                "0,1",
                "--pass-filter",
                "DIRECT,COLOR",
                "--no-pass-direct",
                "--selected-to-active",
            ],
        ),
        (
            "bake_cycles_high",
            &[
                "bake.cycles",
                "--object",
                "Cube",
                "--path",
                "/tmp/bh14.png",
                "--high",
                "a,b",
                "--material-slots",
                "0,1",
                "--pass-filter",
                "DIRECT,COLOR",
                "--no-pass-direct",
                "--selected-to-active",
            ],
        ),
        (
            "bake_snow",
            &[
                "bake.snow",
                "--output-dir",
                "/tmp/bh14-snow",
                "--frame",
                "0",
                "--resolution",
                "16",
            ],
        ),
    ];
    for (label, args) in bake_cases {
        let ob = run_ba(
            &bins,
            &bins.blood_ba,
            &rt_b,
            &cfg,
            &cap.sock,
            "bh14",
            None,
            args,
            &[],
        );
        let rec_b = cap.take();
        let or = run_ba(
            &bins,
            &bins.rust_ba,
            &rt_r,
            &cfg,
            &cap.sock,
            "bh14",
            None,
            args,
            &[],
        );
        let rec_r = cap.take();
        assert_eq!(
            ob.status.code(),
            or.status.code(),
            "P-BH-14 ({label}): exit mismatch blood={:?} rust={:?} b_err={:?} r_err={:?}",
            ob.status.code(),
            or.status.code(),
            String::from_utf8_lossy(&ob.stderr),
            String::from_utf8_lossy(&or.stderr)
        );
        assert_eq!(
            rec_b, rec_r,
            "P-BH-14 ({label}): wire request mismatch\n  blood={rec_b:?}\n  rust ={rec_r:?}"
        );
    }

    // (c) dlopen libba_ffi and verify ba_scene_set_render_engine (slot 298) & BA_HOST_API.
    let c_lib = CString::new(bins.blood_lib.to_str().unwrap()).unwrap();
    // SAFETY: dlopen/dlsym/dlclose on the built libba_ffi shared library with valid C strings.
    unsafe {
        let handle = libc::dlopen(c_lib.as_ptr(), libc::RTLD_NOW | libc::RTLD_LOCAL);
        assert!(
            !handle.is_null(),
            "P-BH-14: dlopen({}) failed",
            bins.blood_lib.display()
        );
        let sym = libc::dlsym(handle, c"ba_scene_set_render_engine".as_ptr());
        assert!(
            !sym.is_null(),
            "P-BH-14: libba_ffi missing ba_scene_set_render_engine"
        );
        // Intentionally leave handle open to avoid unloading Rust TLS destructors mid-process.
    }
    assert_eq!(
        ba_ffi::BA_HOST_API.abi_version,
        ba_ffi::BA_HOST_ABI_VERSION,
        "P-BH-14: BA_HOST_API.abi_version mismatch"
    );
    assert_eq!(
        ba_ffi::BA_HOST_API.struct_size as usize,
        std::mem::size_of::<ba_ffi::BaHostApi>(),
        "P-BH-14: BA_HOST_API.struct_size mismatch"
    );
    assert_eq!(
        ba_ffi::BA_HOST_API.scene_set_render_engine as usize,
        ba_ffi::ba_scene_set_render_engine as *const () as usize,
        "P-BH-14: BA_HOST_API.scene_set_render_engine slot mismatch"
    );

    // End-to-end ba run calling s.render_engine(...) (bindings/blood/film.blood).
    let sock_b = rt_b.join("d.sock");
    let tok = "tok-bh14";
    let _d = DaemonProc::start(
        "P-BH-14",
        &bins.blood_daemon,
        &rt_b,
        &cfg,
        &sock_b,
        "bh14",
        &["--token", tok, "--idle-shutdown", "0"],
        &[],
        "d",
    );
    let sc_dir = tmp.path().join("sc");
    fs::create_dir_all(&sc_dir).unwrap();
    let script = sc_dir.join("main.blood");
    fs::write(
        &script,
        "pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {\n    s.render_engine(\"BLENDER_EEVEE\")?\n    s.render_engine(\"CYCLES\")?\n}\n",
    )
    .unwrap();
    let out = run_ba(
        &bins,
        &bins.blood_ba,
        &rt_b,
        &cfg,
        &sock_b,
        "bh14",
        Some(tok),
        &["run", script.to_str().unwrap()],
        &[],
    );
    assert!(
        out.status.success(),
        "P-BH-14: ba run s.render_engine failed: stdout={:?} stderr={:?}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
}
