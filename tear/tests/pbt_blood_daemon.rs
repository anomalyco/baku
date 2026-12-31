//! End-to-end properties for the zero-split pure-Blood `ba` and `ba-daemon` (`P-BH-1`..`P-BH-14`, `P-BD-15`..`P-BD-25`).
//!
//! Covers idle parking, failed-bind checkpoint preservation, `LifeLock` release ordering,
//! non-blocking write deadlines, concurrent/slowloris clients and `BKU1` `0x81` heartbeat
//! streaming, probe-neutral idle shutdown, socket rebinding, `0x1f`/`0x9f` `HostCaps`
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
const OP_PROGRAM_RUN: u8 = 0x1b;
const OP_HOST_CAPS: u8 = 0x1f;
const OP_ERROR: u8 = 0x80;
const OP_HEARTBEAT: u8 = 0x81;
const OP_SESSION_INFO_REPLY: u8 = 0x8f;
const OP_PROGRAM_RUN_REPLY: u8 = 0x9b;
const OP_HOST_CAPS_REPLY: u8 = 0x9f;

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
        let cand = PathBuf::from(home).join(".local/share/blood-0.0.26/blood");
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
        let bin_dir = std::env::var_os("BA_TEAR_BIN_DIR")
            .filter(|v| !v.is_empty())
            .map(PathBuf::from)
            .or_else(|| {
                let mut dirs = Vec::new();
                if let Some(td) = std::env::var_os("CARGO_TARGET_DIR").filter(|v| !v.is_empty()) {
                    dirs.push(PathBuf::from(td).join("blood-host/bin"));
                }
                dirs.push(root.join("target/blood-host/bin"));
                dirs.push(root.join("dist/blood-host/bin"));
                dirs.into_iter()
                    .find(|d| d.join(format!("ba{}", std::env::consts::EXE_SUFFIX)).is_file())
            })
            .unwrap_or_else(|| root.join("dist/blood-host/bin"));
        let lib_dir = bin_dir
            .parent()
            .map(|p| p.join("lib"))
            .unwrap_or_else(|| root.join("dist/blood-host/lib"));
        Self {
            blood_ba: env_path("BLOOD_BA", bin_dir.join("ba")),
            blood_daemon: env_path("BLOOD_DAEMON", bin_dir.join("ba-daemon")),
            blood_lib: env_path("BLOOD_LIB", lib_dir.join(format!("libba_ffi.{LIB_EXT}"))),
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
            missing.push("BLOOD_BIN (blood 0.0.26 compiler)".to_string());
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
    #[allow(clippy::too_many_arguments)]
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

#[allow(clippy::too_many_arguments)]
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

/// P-BH-4 (P0-3): `ba_os_write_all` respects its deadline on a full `AF_UNIX` `socketpair`,
/// and a stalled client that never reads does not wedge a live Blood `ba-daemon`.
#[test]
fn p_bh_04_nonblocking_write_deadline_no_wedge() {
    let tmp = short_tempdir();
    let root = repo_root();

    // (a) Direct C test against blood/ba-daemon/os_rt.c.
    let c_src = tmp.path().join("os_rt_deadline.c");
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

int64_t ba_os_write_all(int32_t fd, const uint8_t *buf, size_t buf_len, int32_t timeout_ms);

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
    /* Restore blocking mode so we prove ba_os_write_all itself cannot wedge. */
    if (fcntl(sv[0], F_SETFL, flags & ~O_NONBLOCK) != 0) return 6;

    uint64_t t0 = now_ms();
    int64_t rc = ba_os_write_all((int32_t)sv[0], buf, sizeof(buf), 80);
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
    .expect("write os_rt_deadline.c");
    let prog = tmp.path().join("os_rt_deadline");
    let mut cc = Command::new("cc");
    cc.arg("-std=c11")
        .arg("-pthread")
        .arg(&c_src)
        .arg(root.join("blood/ba-daemon/os_rt.c"))
        .arg(root.join("blood/ba-daemon/os_posix.c"))
        .arg("-o")
        .arg(&prog);
    if cfg!(target_os = "linux") {
        cc.arg("-ldl");
    }
    let cc_out = cc.output().expect("invoke cc");
    assert!(
        cc_out.status.success(),
        "P-BH-4: compiling os_rt.c test failed: {}",
        String::from_utf8_lossy(&cc_out.stderr)
    );
    let t0 = Instant::now();
    let run_out = Command::new(&prog).output().expect("run os_rt_deadline");
    let wall = t0.elapsed();
    assert!(
        run_out.status.success() && wall < Duration::from_millis(2000),
        "P-BH-4: os_rt_deadline failed: status={} wall={wall:?} stdout={:?} stderr={:?}",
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

/// P-BH-6 (P1-2): Unauthenticated connect+close, `session.ping`, and `BKU1` `0x1f` `HostCaps`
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
        // 3. BKU1 0x1f HostCaps.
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

/// P-BH-8 (P0-4): `BKU1` `0x1f`/`0x9f` `HostCaps` negotiation, Blood `ba run` legacy fallback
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

    // (a) 0x1f HostCaps on Blood vs static Rust ba-daemon.
    let caps_req = encode_bku1_req(OP_HOST_CAPS, 99, Some(tok), &[]);
    let caps_b =
        bku1_roundtrip(&sock_b, &caps_req, Duration::from_secs(5)).expect("P-BH-8: Blood 0x1f");
    assert_eq!(caps_b.op, OP_HOST_CAPS_REPLY, "P-BH-8: expected 0x9f");
    assert_eq!(caps_b.id, 99, "P-BH-8: 0x9f id mismatch");
    assert_eq!(caps_b.body.len(), 20, "P-BH-8: 0x9f body must be 20 bytes");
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
        bku1_roundtrip(&sock_r, &caps_req, Duration::from_secs(5)).expect("P-BH-8: Rust 0x1f");
    assert_eq!(caps_r.op, OP_ERROR, "P-BH-8: Rust daemon must reject 0x1f");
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
            details["entry_invoked"],
            json!(false),
            "P-BH-8 ({label}): the program must not have run, got {details}"
        );
        assert!(
            !marker.exists(),
            "P-BH-8 ({label}): ba_blood_entry_direct was executed despite ABI tag rejection!"
        );
    }
}

/// P-BH-9 (P1-4): Blood `ba program.run` parameter parity with Rust `ba program.run` for
/// `inputs`, `args`, `post_render`, `--denoise false`, `--include_qa false/true`, `--json`,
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

    let path_env = bins.path_env();
    let blood_bin_s = bins.blood_bin.as_ref().unwrap().to_str().unwrap();
    let daemon_env = [
        ("PATH", path_env.as_str()),
        ("BLOOD", blood_bin_s),
        ("BA_BLOOD_BIN", blood_bin_s),
    ];
    let _db = DaemonProc::start(
        "P-BH-9",
        &bins.blood_daemon,
        &rt_b,
        &cfg,
        &sock_b,
        session,
        &["--token", tok, "--idle-shutdown", "0"],
        &daemon_env,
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
        &daemon_env,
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

    // --json with inputs, args, post_render, denoise=false, include_qa=false.
    {
        let (flag, box_name) = ("--json", "FromJsonP9");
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

/// P-BH-10 (P1-5): `BKU1` `0x0f` `SessionInfo` reports the true `producer_generation`
/// matching `session.info` (not `scene_revision` 0/1/2), stays constant across repeated
/// reads (`session.info`, `scene.inspect`, `0x0f`), advances on a mutating `session.reset`,
/// and produces a distinct non-trivial generation when a new daemon starts.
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

    let read_0f = |s: &Path, sess: &str, id: u32| -> u64 {
        let f = bku1_roundtrip(
            s,
            &encode_bku1_req(OP_SESSION_INFO, id, Some(tok), &session_info_payload(sess)),
            Duration::from_secs(5),
        )
        .unwrap_or_else(|e| panic!("P-BH-10: 0x0f #{id} failed: {e}"));
        assert_eq!(f.op, OP_SESSION_INFO_REPLY, "P-BH-10: expected 0x8f");
        let (_, _, generation) = decode_session_info_head(&f.body);
        generation
    };

    // (a) Live Blood ba-daemon: 0x0f matches session.info and is stable across reads.
    let mut d1 = DaemonProc::start(
        "P-BH-10",
        &bins.blood_daemon,
        &rt,
        &cfg,
        &sock,
        session,
        &["--token", tok, "--idle-shutdown", "0"],
        &[],
        "d1",
    );
    let gen1 = read_0f(&sock, session, 1);
    assert!(
        !matches!(gen1, 0..=2),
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
    let gen2 = read_0f(&sock, session, 2);
    assert_eq!(
        gen1, gen2,
        "P-BH-10: producer_generation changed across reads: {gen1} -> {gen2}"
    );

    // (b) Mutating scene reset advances producer_generation and matches session.info.
    let _ = rpc_ok(
        "P-BH-10",
        &sock,
        Some(tok),
        "session.reset",
        json!({"width": 64, "height": 64}),
    );
    let gen3 = read_0f(&sock, session, 3);
    assert_ne!(
        gen3, gen2,
        "P-BH-10: producer_generation did not advance after session.reset ({gen3})"
    );
    assert_eq!(
        gen3,
        gen2.wrapping_add(1),
        "P-BH-10: expected producer_generation to advance by 1 after session.reset: {gen2} -> {gen3}"
    );
    let info_after = rpc_ok("P-BH-10", &sock, Some(tok), "session.info", json!({}));
    if let Some(info_gen) = info_after
        .get("producer_generation")
        .and_then(Value::as_u64)
    {
        assert_eq!(
            info_gen, gen3,
            "P-BH-10: post-reset session.info producer_generation {info_gen} != BKU1 0x0f {gen3}"
        );
    }
    let _ = rpc_ok("P-BH-10", &sock, Some(tok), "session.shutdown", json!({}));
    let st = d1.wait_exit("P-BH-10", Duration::from_secs(10));
    assert!(st.success(), "P-BH-10: d1 exit status: {st}");

    // (c) A freshly started producer daemon gets a distinct, non-trivial producer_generation.
    let rt2 = tmp.path().join("rt2");
    let sock2 = rt2.join("d2.sock");
    let _d2 = DaemonProc::start(
        "P-BH-10",
        &bins.blood_daemon,
        &rt2,
        &cfg,
        &sock2,
        "bh10b",
        &["--token", tok, "--idle-shutdown", "0"],
        &[],
        "d2",
    );
    let gen_fresh = read_0f(&sock2, "bh10b", 1);
    assert!(
        !matches!(gen_fresh, 0..=2),
        "P-BH-10: fresh daemon producer_generation looks like scene_revision ({gen_fresh})"
    );
    assert_ne!(
        gen_fresh, gen1,
        "P-BH-10: fresh daemon reused prior producer_generation ({gen_fresh})"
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
            "[extension]\nid = \"test.relpkg\"\nversion = \"0.1.0\"\n\n[native]\nabi_version = 3\nlibrary = \"relpkg\"\n\n[blood]\npackage = \"relpkg\"\npath = \"blood\"\n",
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

// ---------------------------------------------------------------------------
// P-BD-15..P-BD-20: Zero-split single-owner pure-Blood ba-daemon properties
// ---------------------------------------------------------------------------

const EXPECTED_BRIDGE_EXPORTS: &[&str] = &[
    "ba_eng_out_len",
    "ba_eng_out_copy",
    "ba_eng_err_len",
    "ba_eng_err_copy",
    "ba_eng_new",
    "ba_eng_free",
    "ba_eng_exec_cmd",
    "ba_eng_exec_job",
    "ba_eng_exec_bku1",
    "ba_eng_exec_bku2",
    "ba_eng_observe",
    "ba_eng_run_blood",
    "ba_eng_tick",
    "ba_eng_checkpoint",
    "ba_eng_install_hooks",
    "ba_eng_cancel_render",
    "ba_eng_proto",
    "ba_eng_runtime",
    "ba_eng_render_worker",
    "ba_farm_run",
    "ba_cli_dispatch",
];

fn collect_extern_c_fns(dir: &Path, out: &mut Vec<(String, String)>) {
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            collect_extern_c_fns(&path, out);
        } else if path.extension().is_some_and(|e| e == "rs")
            && let Ok(text) = fs::read_to_string(&path)
        {
            for (line_no, raw) in text.lines().enumerate() {
                let line = raw.split("//").next().unwrap_or("").trim();
                let Some(idx) = line.find("extern \"C\" fn ") else {
                    continue;
                };
                let rest = line[idx + "extern \"C\" fn ".len()..].trim_start();
                let name: String = rest
                    .chars()
                    .take_while(|c| c.is_ascii_alphanumeric() || *c == '_')
                    .collect();
                if !name.is_empty() {
                    out.push((name, format!("{}:{}", path.display(), line_no + 1)));
                }
            }
        }
    }
}

fn exported_symbols_with_prefix(lib: &Path, prefix: &str) -> Vec<String> {
    let mut cmd = Command::new("nm");
    if cfg!(target_os = "macos") {
        cmd.arg("-gU");
    } else {
        cmd.args(["-D", "--defined-only"]);
    }
    let out = cmd.arg(lib).output().expect("run nm");
    assert!(
        out.status.success(),
        "nm {} failed: {}",
        lib.display(),
        String::from_utf8_lossy(&out.stderr)
    );
    let mut hits = Vec::new();
    for line in String::from_utf8_lossy(&out.stdout).lines() {
        let Some(sym) = line.split_whitespace().last() else {
            continue;
        };
        let sym = sym.split('@').next().unwrap_or(sym);
        let stripped = if cfg!(target_os = "macos") {
            sym.strip_prefix('_').unwrap_or(sym)
        } else {
            sym
        };
        if stripped.starts_with(prefix) {
            hits.push(stripped.to_string());
        }
    }
    hits
}

/// P-BD-15: Zero-split architecture and FFI surface invariants.
#[test]
fn p_bd_15_zero_split_architecture_and_ffi_surface() {
    let root = repo_root();

    let old_host_bridge = root.join("crates/ba-daemon/src/host_bridge.rs");
    assert!(
        !old_host_bridge.exists(),
        "P-BD-15: {} must not exist in the zero-split design",
        old_host_bridge.display()
    );

    let bridge_src = root.join("crates/ba-host-bridge/src");
    assert!(
        bridge_src.is_dir(),
        "P-BD-15: missing {}",
        bridge_src.display()
    );
    let mut extern_fns = Vec::new();
    collect_extern_c_fns(&bridge_src, &mut extern_fns);
    assert!(
        !extern_fns.is_empty(),
        "P-BD-15: found zero extern \"C\" functions in {}",
        bridge_src.display()
    );
    let legacy: Vec<_> = extern_fns
        .iter()
        .filter(|(name, _)| name.starts_with("ba_bridge_daemon_"))
        .collect();
    assert!(
        legacy.is_empty(),
        "P-BD-15: crates/ba-host-bridge/src must export zero ba_bridge_daemon_* symbols: {legacy:?}"
    );
    assert!(
        extern_fns.len() <= EXPECTED_BRIDGE_EXPORTS.len(),
        "P-BD-15: crates/ba-host-bridge/src has {} extern \"C\" fns (max {}): {extern_fns:?}",
        extern_fns.len(),
        EXPECTED_BRIDGE_EXPORTS.len()
    );
    for (name, loc) in &extern_fns {
        assert!(
            EXPECTED_BRIDGE_EXPORTS.contains(&name.as_str()),
            "P-BD-15: unexpected extern \"C\" fn {name} at {loc} (not in blood/ba_bridge/bridge.blood)"
        );
    }

    let bridge_blood = fs::read_to_string(root.join("blood/ba_bridge/bridge.blood"))
        .expect("P-BD-15: read blood/ba_bridge/bridge.blood");
    for sym in EXPECTED_BRIDGE_EXPORTS {
        assert!(
            bridge_blood.contains(&format!("\"{sym}\"")),
            "P-BD-15: blood/ba_bridge/bridge.blood missing declaration for {sym}"
        );
    }

    let bridge_toml = fs::read_to_string(root.join("crates/ba-host-bridge/Cargo.toml"))
        .expect("P-BD-15: read crates/ba-host-bridge/Cargo.toml");
    assert!(
        !bridge_toml.contains("serde_json"),
        "P-BD-15: crates/ba-host-bridge/Cargo.toml must not depend on serde_json"
    );

    let mut json_hits = Vec::new();
    scan_for_forbidden(
        &root.join("blood"),
        &["serde_json", "json!", "std.json"],
        &mut json_hits,
    );
    scan_for_forbidden(
        &root.join("crates/ba-host-bridge"),
        &["serde_json", "json!", "std.json"],
        &mut json_hits,
    );
    assert!(
        json_hits.is_empty(),
        "P-BD-15: forbidden JSON references found: {json_hits:?}"
    );

    let Some(bins) = Bins::require_blood("P-BD-15", false, false) else {
        return;
    };
    for sym in EXPECTED_BRIDGE_EXPORTS {
        assert!(
            has_exported_symbol(&bins.blood_lib, sym),
            "P-BD-15: libba_ffi missing required export {sym}"
        );
    }
    assert!(
        has_exported_symbol(&bins.blood_lib, "ba_scene_set_render_engine"),
        "P-BD-15: libba_ffi missing ba_scene_set_render_engine"
    );
    let legacy_exports = exported_symbols_with_prefix(&bins.blood_lib, "ba_bridge_daemon_");
    assert!(
        legacy_exports.is_empty(),
        "P-BD-15: libba_ffi still exports legacy ba_bridge_daemon_* symbols: {legacy_exports:?}"
    );
}

#[cfg(target_os = "linux")]
fn proc_thread_count(pid: u32) -> Option<usize> {
    let status = fs::read_to_string(format!("/proc/{pid}/status")).ok()?;
    for line in status.lines() {
        if let Some(rest) = line.strip_prefix("Threads:") {
            return rest.trim().parse().ok();
        }
    }
    None
}

fn bku1_roundtrip_skip_hb(sock: &Path, wire: &[u8], timeout: Duration) -> io::Result<Bku1Frame> {
    let mut stream = UnixStream::connect(sock)?;
    stream.set_read_timeout(Some(timeout))?;
    stream.set_write_timeout(Some(timeout))?;
    stream.write_all(wire)?;
    stream.flush()?;
    let deadline = Instant::now() + timeout;
    loop {
        let frame = read_bku1_frame(&mut stream)?;
        if frame.op != OP_HEARTBEAT {
            return Ok(frame);
        }
        if Instant::now() >= deadline {
            return Err(io::Error::new(
                io::ErrorKind::TimedOut,
                "only heartbeats received before deadline",
            ));
        }
    }
}

/// P-BD-16: Real multi-threaded concurrency with 32 mixed clients and zero head-of-line blocking.
#[test]
fn p_bd_16_real_multithreaded_concurrency() {
    let Some(bins) = Bins::require_blood("P-BD-16", false, false) else {
        return;
    };
    let tmp = short_tempdir();
    let rt = tmp.path().join("rt");
    let cfg = tmp.path().join("cfg");
    let sock = rt.join("d.sock");
    let session = "bd16";
    let tok = "tok-bd16";

    let d = DaemonProc::start(
        "P-BD-16",
        &bins.blood_daemon,
        &rt,
        &cfg,
        &sock,
        session,
        &["--token", tok, "--idle-shutdown", "0"],
        &[],
        "d",
    );

    // Start a blocking scene-plane command (~2.0s) so control-plane calls must bypass it.
    let blocker_job = rpc_ok(
        "P-BD-16",
        &sock,
        Some(tok),
        "daemon.selftest",
        json!({"steps": 20, "step_ms": 100, "background": true}),
    );
    let blocker_id = blocker_job["job_id"]
        .as_str()
        .expect("P-BD-16: blocker job_id")
        .to_string();
    let run_deadline = Instant::now() + Duration::from_secs(5);
    loop {
        let st = rpc_ok(
            "P-BD-16",
            &sock,
            Some(tok),
            "job.status",
            json!({"job_id": blocker_id}),
        );
        if st["state"] == "running" {
            break;
        }
        assert!(
            Instant::now() < run_deadline,
            "P-BD-16: blocker job never entered running: {st}"
        );
        thread::sleep(Duration::from_millis(15));
    }

    let hold_slow = Arc::new(AtomicBool::new(true));
    let mut slow_handles = Vec::new();
    for i in 0..8 {
        let s = sock.clone();
        let hold = Arc::clone(&hold_slow);
        slow_handles.push(thread::spawn(move || {
            let mut stream = UnixStream::connect(&s).expect("P-BD-16: slow connect");
            let prefix: &[u8] = if i % 2 == 0 { b"BK" } else { b"BKU1\x0f\x00" };
            stream.write_all(prefix).expect("P-BD-16: slow write");
            let _ = stream.flush();
            while hold.load(Ordering::Acquire) {
                thread::sleep(Duration::from_millis(20));
            }
        }));
    }

    // Give the 8 slowloris connections a moment to be accepted onto worker threads.
    thread::sleep(Duration::from_millis(100));

    #[cfg(target_os = "linux")]
    let mut max_threads = proc_thread_count(d.pid).unwrap_or(0);

    let mut fast_handles = Vec::new();
    // 8 legacy session.ping clients.
    for i in 0..8 {
        let s = sock.clone();
        fast_handles.push(thread::spawn(move || {
            let t0 = Instant::now();
            let resp = rpc_ok("P-BD-16", &s, Some(tok), "session.ping", json!({}));
            assert!(resp.is_object(), "P-BD-16: ping #{i} response: {resp}");
            ("ping", i, t0.elapsed())
        }));
    }
    // 8 BKU1 0x1f HostCaps clients.
    for i in 0..8u32 {
        let s = sock.clone();
        fast_handles.push(thread::spawn(move || {
            let t0 = Instant::now();
            let wire = encode_bku1_req(OP_HOST_CAPS, 100 + i, Some(tok), &[]);
            let f = bku1_roundtrip_skip_hb(&s, &wire, Duration::from_secs(5))
                .unwrap_or_else(|e| panic!("P-BD-16: HostCaps #{i} failed: {e}"));
            assert_eq!(f.op, OP_HOST_CAPS_REPLY, "P-BD-16: HostCaps #{i} op");
            assert_eq!(f.body.len(), 20, "P-BD-16: HostCaps #{i} len");
            ("host_caps", i as usize, t0.elapsed())
        }));
    }

    // 8 BKU1 0x0f SessionInfo clients (queued on actor behind the blocker, must still finish cleanly).
    let mut info_handles = Vec::new();
    for i in 0..8u32 {
        let s = sock.clone();
        info_handles.push(thread::spawn(move || {
            let wire = encode_bku1_req(
                OP_SESSION_INFO,
                200 + i,
                Some(tok),
                &session_info_payload(session),
            );
            let f = bku1_roundtrip_skip_hb(&s, &wire, Duration::from_secs(15))
                .unwrap_or_else(|e| panic!("P-BD-16: SessionInfo #{i} failed: {e}"));
            assert_eq!(f.op, OP_SESSION_INFO_REPLY, "P-BD-16: SessionInfo #{i} op");
        }));
    }

    #[cfg(target_os = "linux")]
    for _ in 0..10 {
        if let Some(n) = proc_thread_count(d.pid) {
            max_threads = max_threads.max(n);
        }
        thread::sleep(Duration::from_millis(15));
    }

    for h in fast_handles {
        let (kind, idx, elapsed) = h.join().expect("P-BD-16: fast client panicked");
        assert!(
            elapsed < Duration::from_millis(1500),
            "P-BD-16: fast control-plane {kind} #{idx} blocked for {elapsed:?}"
        );
    }

    #[cfg(target_os = "linux")]
    assert!(
        max_threads > 2,
        "P-BD-16: expected real OS multi-threading (Threads > 2) for pid {}, observed {max_threads}",
        d.pid
    );
    let _ = d.pid;

    hold_slow.store(false, Ordering::Release);
    for h in slow_handles {
        h.join().expect("P-BD-16: slow client panicked");
    }
    for h in info_handles {
        h.join().expect("P-BD-16: info client panicked");
    }
    let done = rpc_ok(
        "P-BD-16",
        &sock,
        Some(tok),
        "job.wait",
        json!({"job_id": blocker_id, "timeout_ms": 15_000}),
    );
    assert_eq!(done["state"], "succeeded", "P-BD-16: blocker: {done}");
}

fn rpc_call_with_progress(
    sock: &Path,
    token: Option<&str>,
    cmd: &str,
    params: Value,
) -> (Response, Vec<Value>) {
    let mut stream = UnixStream::connect(sock).expect("connect for progress rpc");
    stream
        .set_read_timeout(Some(Duration::from_secs(20)))
        .unwrap();
    stream
        .set_write_timeout(Some(Duration::from_secs(20)))
        .unwrap();
    let req = Request {
        id: Some("prog-1".to_string()),
        cmd: cmd.to_string(),
        params,
        token: token.map(str::to_string),
        protocol: PROTOCOL_VERSION,
        extensions: None,
    };
    write_frame(&mut stream, &req).expect("write progress rpc");
    let mut events = Vec::new();
    let resp = Response::read(&mut stream, &mut |ev| events.push(ev))
        .expect("read progress rpc")
        .expect("daemon closed stream during progress rpc");
    (resp, events)
}

/// P-BD-17: Pure-Blood background `jobs` queue: FIFO order, list/status, streaming `job.wait`,
/// `job.cancel` on queued and running jobs, and `job_ended` task recording.
#[test]
fn p_bd_17_pure_blood_background_jobs_queue() {
    let Some(bins) = Bins::require_blood("P-BD-17", false, false) else {
        return;
    };
    let tmp = short_tempdir();
    let rt = tmp.path().join("rt");
    let cfg = tmp.path().join("cfg");
    let sock = rt.join("d.sock");
    let session = "bd17";
    let tok = "tok-bd17";

    let _d = DaemonProc::start(
        "P-BD-17",
        &bins.blood_daemon,
        &rt,
        &cfg,
        &sock,
        session,
        &["--token", tok, "--idle-shutdown", "0"],
        &[("BAKU_TASKS", "true")],
        "d",
    );

    let submit = |steps: u64, step_ms: u64, name: &str| -> String {
        let res = rpc_ok(
            "P-BD-17",
            &sock,
            Some(tok),
            "daemon.selftest",
            json!({"steps": steps, "step_ms": step_ms, "background": true, "job_name": name}),
        );
        res["job_id"]
            .as_str()
            .unwrap_or_else(|| panic!("P-BD-17: missing job_id in {res}"))
            .to_string()
    };

    let blocker = submit(500, 20, "blocker");
    let deadline = Instant::now() + Duration::from_secs(5);
    loop {
        let st = rpc_ok(
            "P-BD-17",
            &sock,
            Some(tok),
            "job.status",
            json!({"job_id": blocker}),
        );
        if st["state"] == "running" {
            break;
        }
        assert!(
            Instant::now() < deadline,
            "P-BD-17: blocker never started: {st}"
        );
        thread::sleep(Duration::from_millis(10));
    }

    let j1 = submit(5, 20, "ord-1");
    let doomed = submit(50, 20, "doomed");
    let j2 = submit(5, 20, "ord-2");

    let doomed_st = rpc_ok(
        "P-BD-17",
        &sock,
        Some(tok),
        "job.status",
        json!({"job_id": doomed}),
    );
    assert_eq!(doomed_st["state"], "queued", "P-BD-17: {doomed_st}");

    // Cancel queued job.
    let cancel_q = rpc_ok(
        "P-BD-17",
        &sock,
        Some(tok),
        "job.cancel",
        json!({"job_id": doomed}),
    );
    assert_eq!(cancel_q["cancelled"], true, "P-BD-17: {cancel_q}");
    assert_eq!(cancel_q["state"], "cancelled", "P-BD-17: {cancel_q}");

    // Cancel running job.
    let cancel_r = rpc_ok(
        "P-BD-17",
        &sock,
        Some(tok),
        "job.cancel",
        json!({"job_id": blocker}),
    );
    assert_eq!(cancel_r["cancelled"], true, "P-BD-17: {cancel_r}");
    let blocker_done = rpc_ok(
        "P-BD-17",
        &sock,
        Some(tok),
        "job.wait",
        json!({"job_id": blocker, "timeout_ms": 15_000}),
    );
    assert_eq!(
        blocker_done["state"], "cancelled",
        "P-BD-17: {blocker_done}"
    );
    assert_eq!(blocker_done["timed_out"], false);

    // Wait for j1 and j2; verify FIFO submission order.
    let j1_done = rpc_ok(
        "P-BD-17",
        &sock,
        Some(tok),
        "job.wait",
        json!({"job_id": j1, "timeout_ms": 15_000}),
    );
    let j2_done = rpc_ok(
        "P-BD-17",
        &sock,
        Some(tok),
        "job.wait",
        json!({"job_id": j2, "timeout_ms": 15_000}),
    );
    assert_eq!(j1_done["state"], "succeeded", "P-BD-17: {j1_done}");
    assert_eq!(j2_done["state"], "succeeded", "P-BD-17: {j2_done}");
    if let (Some(f1), Some(s2)) = (
        j1_done.get("finished_at").and_then(Value::as_f64),
        j2_done.get("started_at").and_then(Value::as_f64),
    ) {
        assert!(
            f1 <= s2,
            "P-BD-17: FIFO order violated: j1 finished_at={f1} > j2 started_at={s2}"
        );
    }

    // Streaming progress job.wait to completion.
    let j_prog = submit(10, 30, "progress-stream");
    let (prog_resp, events) = rpc_call_with_progress(
        &sock,
        Some(tok),
        "job.wait",
        json!({"job_id": j_prog, "stream_progress": true, "timeout_ms": 15_000}),
    );
    assert!(
        prog_resp.ok,
        "P-BD-17: job.wait failed: {:?}",
        prog_resp.error
    );
    let prog_done = prog_resp.result.expect("P-BD-17: job.wait result");
    assert_eq!(prog_done["state"], "succeeded", "P-BD-17: {prog_done}");
    assert_eq!(prog_done["progress"], 1.0, "P-BD-17: {prog_done}");
    assert!(
        !events.is_empty(),
        "P-BD-17: expected live streamed progress events for {j_prog}"
    );

    // job.list reports all submitted jobs with their terminal states.
    let list = rpc_ok(
        "P-BD-17",
        &sock,
        Some(tok),
        "job.list",
        json!({"limit": 32}),
    );
    let jobs = list["jobs"].as_array().expect("P-BD-17: jobs array");
    for (id, want_state) in [
        (&blocker, "cancelled"),
        (&doomed, "cancelled"),
        (&j1, "succeeded"),
        (&j2, "succeeded"),
        (&j_prog, "succeeded"),
    ] {
        let entry = jobs
            .iter()
            .find(|e| e["job_id"].as_str() == Some(id.as_str()))
            .unwrap_or_else(|| panic!("P-BD-17: {id} missing from job.list: {list}"));
        assert_eq!(entry["state"], want_state, "P-BD-17: {id}: {entry}");
    }

    // Verify job_ended was recorded in the task store via `ba wait --job`.
    let named = format!("{session}:{j_prog}");
    let wait_out = run_ba(
        &bins,
        &bins.blood_ba,
        &rt,
        &cfg,
        &sock,
        session,
        Some(tok),
        &[
            "wait",
            "--as",
            "blender",
            "--job",
            &named,
            "--timeout_ms",
            "10000",
        ],
        &[("BAKU_TASKS", "true")],
    );
    assert!(
        wait_out.status.success(),
        "P-BD-17: ba wait failed: stdout={:?} stderr={:?}",
        String::from_utf8_lossy(&wait_out.stdout),
        String::from_utf8_lossy(&wait_out.stderr)
    );
    let woke = parse_stdout_json("P-BD-17", &wait_out);
    let payload = woke.get("result").unwrap_or(&woke);
    assert_eq!(payload["events"][0]["kind"], "job", "P-BD-17: {woke}");
    assert_eq!(payload["events"][0]["job_id"], j_prog, "P-BD-17: {woke}");
    assert_eq!(
        payload["events"][0]["state"], "succeeded",
        "P-BD-17: {woke}"
    );
}

fn make_snow_quad_frame(frame: u32, x_min: f32, x_max: f32, z: f32) -> ba_snow_gpu::SnowFrame {
    ba_snow_gpu::SnowFrame {
        frame,
        mesh: ba_snow_gpu::SnowMesh {
            positions: vec![
                [x_min, -4.0, z],
                [x_max, -4.0, z],
                [x_max, 4.0, z],
                [x_min, 4.0, z],
            ],
            normals: vec![[0.0, 0.0, 1.0]; 4],
            indices: vec![0, 1, 2, 0, 2, 3],
            surface: vec![[0.2, 0.0, 0.05, 1.0]; 4],
            velocities: vec![[0.0, 0.0, 0.0]; 4],
            stain: vec![[0.0, 0.0, 0.0, 0.0]; 4],
            glaze: vec![0.0; 4],
        },
        air: Vec::new(),
        ..Default::default()
    }
}

/// P-BD-18: Idle park and resume preserves `.bsnow` `BASIMSRC` sim sources and completed job history.
#[test]
fn p_bd_18_idle_park_bsnow_basimsrc_and_job_history_resume() {
    use ba_core::dom::{Kind, NativeEngine, ResetSpec};
    use ba_ffi::sim_persist::{
        PersistedSimSources, PersistedSnowSource, read_persisted_sim_sources,
        write_persisted_sim_sources,
    };

    let Some(bins) = Bins::require_blood("P-BD-18", false, false) else {
        return;
    };
    let tmp = short_tempdir();
    let root = tmp.path().canonicalize().unwrap();
    let rt = root.join("rt");
    let cfg = root.join("cfg");
    let sock = rt.join("d.sock");
    let session = "bd18";
    let tok = "tok-bd18";

    let cache_dir = root.join("snow_cache");
    fs::create_dir_all(&cache_dir).unwrap();
    ba_snow_gpu::cache::write_frame(&cache_dir, &make_snow_quad_frame(0, -4.0, 4.0, 0.0)).unwrap();
    ba_snow_gpu::cache::write_frame(&cache_dir, &make_snow_quad_frame(1, -4.0, -0.2, 0.0)).unwrap();
    let f0_raw = fs::read(cache_dir.join(ba_snow_gpu::cache::frame_name(0))).unwrap();
    assert_eq!(&f0_raw[..8], &ba_snow_gpu::cache::MAGIC_V2);

    let bytes = ResetSpec {
        width: 64,
        height: 64,
        samples: 4,
        fps: 24,
        factory: true,
    }
    .encode()
    .unwrap();
    let mut eng = NativeEngine::from_bytes(&bytes).unwrap();
    let snow_mat = eng.create(Kind::Material, "Snow.Look").unwrap();
    let _ = eng.set_bool(snow_mat, "use_fake_user", true);
    eng.flush_deferred().unwrap();
    let cache_dir_str = cache_dir.to_string_lossy().into_owned();
    write_persisted_sim_sources(
        &mut eng,
        &PersistedSimSources {
            snow: vec![PersistedSnowSource {
                index: 0,
                cache_dir: cache_dir_str.clone(),
                fps: 24.0,
                last_frame: 1,
                show_powder_mesh: false,
                mist_density: 0.0,
                mist_cell: 0.1,
                snow_material: "Snow.Look".into(),
                flake_material: String::new(),
                powder_material: String::new(),
                contact_targets: Vec::new(),
            }],
            liquids: vec![],
        },
    )
    .unwrap();
    let snow_blend = root.join("snow.blend");
    eng.file_save_exact(&snow_blend).unwrap();
    drop(eng);

    let mut d1 = DaemonProc::start(
        "P-BD-18",
        &bins.blood_daemon,
        &rt,
        &cfg,
        &sock,
        session,
        &["--token", tok, "--park-on-idle", "--idle-shutdown", "2"],
        &[],
        "d1",
    );
    let pid1 = d1.pid;
    let _ = rpc_ok(
        "P-BD-18",
        &sock,
        Some(tok),
        "session.open",
        json!({"path": snow_blend}),
    );
    let saved_blend = root.join("snow_saved.blend");
    let _ = rpc_ok(
        "P-BD-18",
        &sock,
        Some(tok),
        "session.save",
        json!({"path": saved_blend}),
    );
    let job = rpc_ok(
        "P-BD-18",
        &sock,
        Some(tok),
        "daemon.selftest",
        json!({"steps": 3, "step_ms": 10, "background": true, "job_name": "pre-park"}),
    );
    let job_id = job["job_id"].as_str().expect("P-BD-18: job_id").to_string();
    let done = rpc_ok(
        "P-BD-18",
        &sock,
        Some(tok),
        "job.wait",
        json!({"job_id": job_id, "timeout_ms": 10_000}),
    );
    assert_eq!(done["state"], "succeeded", "P-BD-18: {done}");

    let st1 = d1.wait_exit("P-BD-18", Duration::from_secs(15));
    assert_eq!(
        st1.code(),
        Some(0),
        "P-BD-18: expected clean idle park exit 0, got {st1}; stderr={}",
        d1.stderr_log()
    );
    assert!(
        ba_supervisor::parking::is_parked(&rt, session).expect("P-BD-18: is_parked"),
        "P-BD-18: session was not parked on idle; stderr={}",
        d1.stderr_log()
    );

    let d2 = DaemonProc::start(
        "P-BD-18",
        &bins.blood_daemon,
        &rt,
        &cfg,
        &sock,
        session,
        &["--token", tok, "--idle-shutdown", "0"],
        &[],
        "d2",
    );
    assert_ne!(d2.pid, pid1, "P-BD-18: must resume in a fresh daemon");

    // Completed job history survives park/resume.
    let resumed_job = rpc_ok(
        "P-BD-18",
        &sock,
        Some(tok),
        "job.status",
        json!({"job_id": job_id}),
    );
    assert_eq!(
        resumed_job["state"], "succeeded",
        "P-BD-18: job history lost across park/resume: {resumed_job}"
    );
    let list = rpc_ok(
        "P-BD-18",
        &sock,
        Some(tok),
        "job.list",
        json!({"limit": 16}),
    );
    assert!(
        list["jobs"]
            .as_array()
            .is_some_and(|arr| arr.iter().any(|e| e["job_id"] == job_id)),
        "P-BD-18: {job_id} missing from resumed job.list: {list}"
    );

    // BASIMSRC .bsnow source survives park/resume.
    let resumed_blend = root.join("resumed.blend");
    let _ = rpc_ok(
        "P-BD-18",
        &sock,
        Some(tok),
        "session.save",
        json!({"path": resumed_blend}),
    );
    let resumed_bytes = fs::read(&resumed_blend).expect("P-BD-18: read resumed.blend");
    let resumed_eng = NativeEngine::from_bytes(&resumed_bytes).expect("P-BD-18: open resumed");
    let persisted = read_persisted_sim_sources(&resumed_eng)
        .expect("P-BD-18: read_persisted_sim_sources")
        .expect("P-BD-18: BASIMSRC missing after park/resume");
    assert_eq!(persisted.snow.len(), 1, "P-BD-18: expected 1 snow source");
    assert_eq!(persisted.snow[0].cache_dir, cache_dir_str);
    assert_eq!(persisted.snow[0].last_frame, 1);
    assert_eq!(persisted.snow[0].snow_material, "Snow.Look");
}

struct Bku2MiniClient {
    sock: UnixStream,
    asm: ba_ui_rpc::bku2::ChunkAssembler,
    sched: ba_ui_rpc::bku2::PriorityScheduler,
    server_hello: ba_ui_rpc::bku2::Hello,
}

impl Bku2MiniClient {
    fn connect(
        sock_path: &Path,
        caps: u32,
        inline_limit: u32,
        token: &[u8],
    ) -> anyhow::Result<Self> {
        use ba_ui_rpc::bku2::{self, ChunkAssembler, Frame, Hello, PriorityScheduler};
        let mut sock = UnixStream::connect(sock_path)?;
        sock.set_read_timeout(Some(Duration::from_secs(10)))?;
        sock.set_write_timeout(Some(Duration::from_secs(10)))?;
        sock.write_all(&bku2::MAGIC)?;
        let mut hello = Hello::new(caps, token.to_vec());
        hello.inline_limit = inline_limit;
        let mut sched = PriorityScheduler::new();
        sched.enqueue(&Frame::Hello(hello))?;
        while let Some(ch) = sched.pop_next_chunk()? {
            ch.write_to(&mut sock)?;
        }
        sock.flush()?;

        let mut asm = ChunkAssembler::new();
        let inb = Self::recv_raw(&sock, &mut asm)?
            .ok_or_else(|| anyhow::anyhow!("closed before server BKU2 Hello"))?;
        let Frame::Hello(server_hello) = inb.frame else {
            anyhow::bail!("expected server BKU2 Hello, got {:?}", inb.frame);
        };
        server_hello.validate_version_and_schema()?;
        Ok(Self {
            sock,
            asm,
            sched,
            server_hello,
        })
    }

    fn send(&mut self, frame: &ba_ui_rpc::bku2::Frame, prio: u8) -> anyhow::Result<()> {
        self.sched.enqueue_with_prio(frame, prio, None)?;
        while let Some(ch) = self.sched.pop_next_chunk()? {
            ch.write_to(&mut self.sock)?;
        }
        self.sock.flush()?;
        Ok(())
    }

    fn recv(&mut self) -> anyhow::Result<ba_ui_rpc::bku2::InboundFrame> {
        Self::recv_raw(&self.sock, &mut self.asm)?
            .ok_or_else(|| anyhow::anyhow!("unexpected EOF waiting for BKU2 frame"))
    }

    fn recv_raw(
        sock: &UnixStream,
        asm: &mut ba_ui_rpc::bku2::ChunkAssembler,
    ) -> anyhow::Result<Option<ba_ui_rpc::bku2::InboundFrame>> {
        loop {
            let Some((hdr, payload, fd)) = ba_ui_rpc::bku2::recv_chunk_unix(sock)? else {
                return Ok(None);
            };
            if let Some(inb) = asm.push_chunk(hdr, &payload, fd)? {
                return Ok(Some(inb));
            }
        }
    }
}

/// P-BD-19: `BKU2` mux handshake/auth, `Scene` snapshot + `SCM_RIGHTS` `RegionFd` blob roundtrip,
/// and attached `BKU2` UI subscriber preventing premature `--idle-shutdown` until disconnect.
#[test]
fn p_bd_19_bku2_mux_scm_rights_and_idle_hold() {
    use ba_core::dom::{NativeEngine, ResetSpec};
    use ba_ui_rpc::bku2::{
        ALL_LOCAL_CAPS, BlobPayload, BlobSliceReq, Control, Frame, GetBlobs, PRIO_CONTROL,
        PRIO_INTERACTIVE, SceneStateBody, Topic,
    };

    let Some(bins) = Bins::require_blood("P-BD-19", false, false) else {
        return;
    };
    let tmp = short_tempdir();
    let rt = tmp.path().join("rt");
    let cfg = tmp.path().join("cfg");
    let sock = rt.join("d.sock");
    let session = "bd19";
    let tok = "tok-bd19";

    // Build a deterministic factory .blend containing the default Cube mesh.
    let bytes = ResetSpec {
        width: 64,
        height: 64,
        samples: 1,
        fps: 24,
        factory: true,
    }
    .encode()
    .unwrap();
    let eng = NativeEngine::from_bytes(&bytes).unwrap();
    let scene_path = tmp.path().join("cube.blend");
    eng.file_save_exact(&scene_path).unwrap();
    drop(eng);

    let mut d = DaemonProc::start(
        "P-BD-19",
        &bins.blood_daemon,
        &rt,
        &cfg,
        &sock,
        session,
        &["--token", tok, "--idle-shutdown", "2"],
        &[],
        "d",
    );
    let _ = rpc_ok(
        "P-BD-19",
        &sock,
        Some(tok),
        "session.open",
        json!({"path": scene_path}),
    );

    // Wrong token must be rejected before server Hello.
    assert!(
        Bku2MiniClient::connect(&sock, ALL_LOCAL_CAPS, 16, b"wrong-token").is_err(),
        "P-BD-19: BKU2 accepted wrong token"
    );

    // Authenticated handshake with inline_limit=16 so Cube positions use SCM_RIGHTS RegionFd.
    let mut client = Bku2MiniClient::connect(&sock, ALL_LOCAL_CAPS, 16, tok.as_bytes())
        .expect("P-BD-19: BKU2 handshake");
    assert_eq!(
        client.server_hello.caps, ALL_LOCAL_CAPS,
        "P-BD-19: expected ALL_LOCAL_CAPS negotiated"
    );

    client
        .send(
            &Frame::Control(Control::Subscribe {
                topic: Topic::Scene,
                subject: session.into(),
                max_hz: 60,
                base_rev: 0,
            }),
            PRIO_CONTROL,
        )
        .expect("P-BD-19: subscribe Scene");

    let state_inb = client.recv().expect("P-BD-19: recv Scene state");
    let Frame::State(sf) = state_inb.frame else {
        panic!("P-BD-19: expected State(Scene), got {:?}", state_inb.frame);
    };
    assert_eq!(sf.topic, Topic::Scene);
    let body = SceneStateBody::decode(&sf.body).expect("P-BD-19: decode SceneStateBody");
    assert_eq!(body.delta.meshes, 0);
    assert!(
        !body.mesh_records.is_empty(),
        "P-BD-19: expected at least one mesh record in factory scene"
    );
    let mesh_rec = &body.mesh_records[0];
    assert!(
        mesh_rec.pos_len > 16,
        "P-BD-19: expected pos_len > 16 for SCM_RIGHTS test, got {}",
        mesh_rec.pos_len
    );

    let unauth_hash = [0xde; 32];
    let pos_hash = mesh_rec.pos_hash;
    client
        .send(
            &Frame::GetBlobs(GetBlobs {
                req_id: 7,
                prio: PRIO_INTERACTIVE,
                items: vec![
                    BlobSliceReq {
                        hash: unauth_hash,
                        offset: 0,
                        len: 0,
                    },
                    BlobSliceReq {
                        hash: pos_hash,
                        offset: 0,
                        len: 0,
                    },
                ],
            }),
            PRIO_INTERACTIVE,
        )
        .expect("P-BD-19: send GetBlobs");

    let unauth_resp = client.recv().expect("P-BD-19: recv unauth blob");
    assert!(
        matches!(
            unauth_resp.frame,
            Frame::BlobData(ref b) if b.hash == unauth_hash && b.payload == BlobPayload::Missing
        ),
        "P-BD-19: unauthorized hash must return Missing, got {:?}",
        unauth_resp.frame
    );

    let pos_resp = client.recv().expect("P-BD-19: recv pos blob");
    let Frame::BlobData(ref bd) = pos_resp.frame else {
        panic!("P-BD-19: expected BlobData, got {:?}", pos_resp.frame);
    };
    assert_eq!(bd.hash, pos_hash);
    match bd.payload {
        BlobPayload::RegionFd {
            map_len,
            slice_offset,
            slice_len,
        } => {
            assert_eq!(slice_offset, 0);
            assert_eq!(slice_len, u64::from(mesh_rec.pos_len));
            assert_eq!(map_len, slice_len);
            let fd = pos_resp
                .scm_fd
                .expect("P-BD-19: expected attached SCM_RIGHTS fd for RegionFd");
            // SAFETY: fd was just received from the daemon via SCM_RIGHTS as a read-only blob region.
            let region = unsafe { ba_scene_graph::lease::Region::from_file(fs::File::from(fd)) }
                .expect("P-BD-19: Region::from_file");
            let view = region.map(map_len as usize).expect("P-BD-19: map region");
            let bsg_hash =
                ba_scene_graph::wire::slab_hash(13, 7, 12, u64::from(mesh_rec.vertices), &view[..]);
            assert_eq!(
                bsg_hash, pos_hash,
                "P-BD-19: SCM_RIGHTS RegionFd BSG1 slab hash mismatch"
            );
        }
        ref other => panic!("P-BD-19: expected SCM_RIGHTS RegionFd, got {other:?}"),
    }

    // Attached BKU2 subscriber must prevent premature --idle-shutdown 2.
    thread::sleep(Duration::from_millis(3500));
    assert!(
        d.try_wait().is_none(),
        "P-BD-19: daemon exited on idle while BKU2 subscriber was still attached; stderr={}",
        d.stderr_log()
    );

    // Disconnecting the subscriber allows idle shutdown to proceed cleanly.
    drop(client);
    let status = d.wait_exit("P-BD-19", Duration::from_secs(12));
    assert_eq!(
        status.code(),
        Some(0),
        "P-BD-19: expected clean idle exit after BKU2 disconnect, got {status}; stderr={}",
        d.stderr_log()
    );
}

/// P-BD-20: Zero-split lifecycle invariants: `BAKU_UNCLAIMED` lease expiry vs claim,
/// `SIGTERM` clean teardown ordering (`LifeLock` released last), and explicit `session.shutdown`
/// leaving no stale parked checkpoint.
#[test]
fn p_bd_20_zero_split_lifecycle_invariants() {
    use ba_core::dom::{NativeEngine, ResetSpec};

    let Some(bins) = Bins::require_blood("P-BD-20", false, false) else {
        return;
    };
    let tmp = short_tempdir();
    let cfg = tmp.path().join("cfg");
    let tok = "tok-bd20";

    // (a) BAKU_UNCLAIMED=2 expires and exits cleanly when only probed with session.ping.
    let rt_a = tmp.path().join("rt-a");
    let sock_a = rt_a.join("a.sock");
    let mut da = DaemonProc::start(
        "P-BD-20a",
        &bins.blood_daemon,
        &rt_a,
        &cfg,
        &sock_a,
        "bd20a",
        &["--token", tok, "--idle-shutdown", "0"],
        &[("BAKU_UNCLAIMED", "2")],
        "da",
    );
    let deadline_a = Instant::now() + Duration::from_secs(8);
    let st_a = loop {
        if let Some(st) = da.try_wait() {
            break st;
        }
        assert!(
            Instant::now() < deadline_a,
            "P-BD-20a: unclaimed daemon did not expire within 8s while only pinged; stderr={}",
            da.stderr_log()
        );
        let _ = rpc_call(&sock_a, Some(tok), "session.ping", json!({}));
        thread::sleep(Duration::from_millis(400));
    };
    assert_eq!(
        st_a.code(),
        Some(0),
        "P-BD-20a: expected clean exit 0 on unclaimed lease expiry, got {st_a}"
    );
    assert!(!sock_a.exists(), "P-BD-20a: socket survived lease expiry");

    // (b) BAKU_UNCLAIMED=2 stays alive once claimed by a real command.
    let rt_b = tmp.path().join("rt-b");
    let sock_b = rt_b.join("b.sock");
    let sess_b = "bd20b";
    let mut db = DaemonProc::start(
        "P-BD-20b",
        &bins.blood_daemon,
        &rt_b,
        &cfg,
        &sock_b,
        sess_b,
        &["--token", tok, "--idle-shutdown", "0"],
        &[("BAKU_UNCLAIMED", "2")],
        "db",
    );
    let _ = rpc_ok("P-BD-20b", &sock_b, Some(tok), "scene.inspect", json!({}));
    thread::sleep(Duration::from_millis(3500));
    assert!(
        db.try_wait().is_none(),
        "P-BD-20b: claimed daemon exited unexpectedly; stderr={}",
        db.stderr_log()
    );
    let _ = rpc_ok("P-BD-20b", &sock_b, Some(tok), "session.ping", json!({}));

    // (c) SIGTERM performs clean teardown with LifeLock released last.
    let lock_b = ba_supervisor::life_lock_path(&rt_b, sess_b);
    let diag_b = ba_supervisor::logs_dir(&rt_b).join(format!("{sess_b}.diag.json"));
    let rec_b = rt_b.join("sessions").join(format!("{sess_b}.json"));
    let live_b = ba_supervisor::probe(&lock_b);
    assert!(
        live_b.is_alive() && live_b.pid() == Some(db.pid),
        "P-BD-20c: expected LifeLock held by pid {}, got {live_b:?}",
        db.pid
    );
    // SAFETY: db.pid is our live child process.
    unsafe {
        libc::kill(db.pid as libc::pid_t, libc::SIGTERM);
    }
    let deadline_c = Instant::now() + Duration::from_secs(10);
    let (diag_at_release, sock_exists, rec_exists) = loop {
        if !ba_supervisor::probe(&lock_b).is_alive() {
            break (fs::read_to_string(&diag_b), sock_b.exists(), rec_b.exists());
        }
        assert!(
            Instant::now() < deadline_c,
            "P-BD-20c: LifeLock not released within 10s of SIGTERM"
        );
        thread::sleep(Duration::from_micros(200));
    };
    let diag_raw = diag_at_release.unwrap_or_else(|e| {
        panic!(
            "P-BD-20c: {} missing when LifeLock released after SIGTERM: {e}",
            diag_b.display()
        )
    });
    let diag: Value = serde_json::from_str(&diag_raw)
        .unwrap_or_else(|e| panic!("P-BD-20c: invalid diag.json ({e}): {diag_raw}"));
    assert_eq!(
        diag["clean_exit"],
        json!(true),
        "P-BD-20c: diag.json must have clean_exit=true on SIGTERM: {diag}"
    );
    assert!(
        !sock_exists,
        "P-BD-20c: socket still existed at LifeLock release"
    );
    assert!(
        !rec_exists,
        "P-BD-20c: session record still existed at LifeLock release"
    );
    let _ = db.wait_exit("P-BD-20c", Duration::from_secs(10));

    // (d) Explicit session.shutdown after resuming a parked session leaves no stale checkpoint.
    let rt_d = tmp.path().join("rt-d");
    let sock_d = rt_d.join("d.sock");
    let sess_d = "bd20d";
    let bytes = ResetSpec {
        width: 64,
        height: 64,
        samples: 1,
        fps: 24,
        factory: true,
    }
    .encode()
    .unwrap();
    let eng = NativeEngine::from_bytes(&bytes).unwrap();
    let blend_d = tmp.path().join("d.blend");
    eng.file_save_exact(&blend_d).unwrap();
    drop(eng);

    let mut dd1 = DaemonProc::start(
        "P-BD-20d1",
        &bins.blood_daemon,
        &rt_d,
        &cfg,
        &sock_d,
        sess_d,
        &["--token", tok, "--park-on-idle", "--idle-shutdown", "2"],
        &[],
        "dd1",
    );
    let _ = rpc_ok(
        "P-BD-20d1",
        &sock_d,
        Some(tok),
        "session.open",
        json!({"path": blend_d}),
    );
    let _ = rpc_ok(
        "P-BD-20d1",
        &sock_d,
        Some(tok),
        "session.save",
        json!({"path": blend_d}),
    );
    let st_d1 = dd1.wait_exit("P-BD-20d1", Duration::from_secs(15));
    assert_eq!(st_d1.code(), Some(0), "P-BD-20d1: {st_d1}");
    assert!(
        ba_supervisor::parking::is_parked(&rt_d, sess_d).expect("P-BD-20d: is_parked after idle"),
        "P-BD-20d: expected parked checkpoint after idle exit"
    );

    let mut dd2 = DaemonProc::start(
        "P-BD-20d2",
        &bins.blood_daemon,
        &rt_d,
        &cfg,
        &sock_d,
        sess_d,
        &["--token", tok, "--park-on-idle", "--idle-shutdown", "30"],
        &[],
        "dd2",
    );
    let _ = rpc_ok(
        "P-BD-20d2",
        &sock_d,
        Some(tok),
        "session.shutdown",
        json!({}),
    );
    let st_d2 = dd2.wait_exit("P-BD-20d2", Duration::from_secs(10));
    assert!(st_d2.success(), "P-BD-20d2: {st_d2}");
    assert!(
        !ba_supervisor::parking::is_parked(&rt_d, sess_d)
            .expect("P-BD-20d: is_parked after shutdown"),
        "P-BD-20d: explicit session.shutdown left a stale parked checkpoint"
    );
}

// ---------------------------------------------------------------------------
// P-BD-21..P-BD-25: Dual-review regression properties
// ---------------------------------------------------------------------------

fn bku1_call_frame(
    sock: &Path,
    id: u32,
    token: Option<&str>,
    call: &ba_ui_rpc::binary::Call,
    timeout: Duration,
) -> io::Result<ba_ui_rpc::binary::Frame> {
    use ba_ui_rpc::binary::{Frame as BinFrame, Response as BinResponse};
    let wire = call.request(id, token, None)?;
    let mut stream = UnixStream::connect(sock)?;
    stream.set_read_timeout(Some(timeout))?;
    stream.set_write_timeout(Some(timeout))?;
    stream.write_all(&wire)?;
    stream.flush()?;
    let mut reader = io::BufReader::new(stream);
    loop {
        let frame = BinFrame::read(&mut reader, id)?;
        if matches!(frame.response, BinResponse::Heartbeat {}) {
            continue;
        }
        return Ok(frame);
    }
}

/// P-BD-21: `BKU1` `AnimKeysEdit` claims `BAKU_UNCLAIMED` lease (A-4), `BKU1` `SetFrame`
/// returns monotonic 0-based `scene_revision` rather than randomized `producer_generation`
/// (A-19), and `BKU1` `PlaybackPack` 12-byte optional bounds decode cleanly (A-17).
#[test]
fn p_bd_21_bku1_claim_scene_rev_and_playback_pack() {
    use ba_ui_rpc::binary::{BinVal, Call, Response as BinResponse};
    use std::collections::BTreeMap;

    let Some(bins) = Bins::require_blood("P-BD-21", false, false) else {
        return;
    };
    let tmp = short_tempdir();
    let rt = tmp.path().join("rt");
    let cfg = tmp.path().join("cfg");
    let sock = rt.join("d.sock");
    let session = "bd21";
    let tok = "tok-bd21";

    let mut d = DaemonProc::start(
        "P-BD-21",
        &bins.blood_daemon,
        &rt,
        &cfg,
        &sock,
        session,
        &["--token", tok, "--idle-shutdown", "0"],
        &[("BAKU_UNCLAIMED", "2")],
        "d",
    );

    // (a) BKU1 AnimKeysEdit claims the BAKU_UNCLAIMED lease (A-4).
    let edit_call = Call::AnimKeysEdit {
        session: session.to_string(),
        operation: "anim.clip.set_loop".to_string(),
        input: BinVal::Map(BTreeMap::from([("loop".into(), BinVal::Bool(true))])),
    };
    let _ = bku1_call_frame(&sock, 1, Some(tok), &edit_call, Duration::from_secs(10))
        .expect("P-BD-21a: BKU1 AnimKeysEdit roundtrip");
    thread::sleep(Duration::from_millis(3500));
    assert!(
        d.try_wait().is_none(),
        "P-BD-21a: daemon exited after BKU1 AnimKeysEdit (lease not claimed); stderr={}",
        d.stderr_log()
    );
    let _ = rpc_ok("P-BD-21a", &sock, Some(tok), "session.ping", json!({}));

    // (b) BKU1 SetFrame returns monotonic 0-based scene_revision, not producer_generation (A-19).
    let info_wire = encode_bku1_req(
        OP_SESSION_INFO,
        2,
        Some(tok),
        &session_info_payload(session),
    );
    let info_reply = bku1_roundtrip_skip_hb(&sock, &info_wire, Duration::from_secs(10))
        .expect("P-BD-21b: BKU1 SessionInfo");
    assert_eq!(info_reply.op, OP_SESSION_INFO_REPLY);
    let (_, _, prod_gen) = decode_session_info_head(&info_reply.body);

    let sf1 = bku1_call_frame(
        &sock,
        3,
        Some(tok),
        &Call::SetFrame {
            session: session.to_string(),
            frame: 5,
        },
        Duration::from_secs(10),
    )
    .expect("P-BD-21b: SetFrame(5)");
    let BinResponse::SetFrame {
        frame: f1,
        revision: r1,
    } = sf1.response
    else {
        panic!("P-BD-21b: expected SetFrame reply, got {:?}", sf1.response);
    };
    assert_eq!(f1, 5);

    let sf2 = bku1_call_frame(
        &sock,
        4,
        Some(tok),
        &Call::SetFrame {
            session: session.to_string(),
            frame: 12,
        },
        Duration::from_secs(10),
    )
    .expect("P-BD-21b: SetFrame(12)");
    let BinResponse::SetFrame {
        frame: f2,
        revision: r2,
    } = sf2.response
    else {
        panic!("P-BD-21b: expected SetFrame reply, got {:?}", sf2.response);
    };
    assert_eq!(f2, 12);
    assert!(
        r1 < 1000 && r2 < 1000 && r2 > r1 && r1 != prod_gen && r2 != prod_gen,
        "P-BD-21b: expected small monotonic scene_revision (got r1={r1}, r2={r2}, prod_gen={prod_gen})"
    );

    // (c) BKU1 PlaybackPack 12-byte optional bounds decode cleanly (A-17).
    let pp1 = bku1_call_frame(
        &sock,
        5,
        Some(tok),
        &Call::PlaybackPack {
            session: session.to_string(),
            frame_start: Some(2),
            frame_end: Some(4),
            include_skin: Some(false),
        },
        Duration::from_secs(10),
    )
    .expect("P-BD-21c: PlaybackPack(Some(2), Some(4), Some(false))");
    let BinResponse::PlaybackPack { pack: p1 } = pp1.response else {
        panic!("P-BD-21c: expected PlaybackPack, got {:?}", pp1.response);
    };
    assert_eq!(p1.start, 2, "P-BD-21c: unexpected start");
    assert_eq!(p1.end, 4, "P-BD-21c: unexpected end");
    assert!(!p1.include_skin, "P-BD-21c: expected include_skin=false");

    let pp2 = bku1_call_frame(
        &sock,
        6,
        Some(tok),
        &Call::PlaybackPack {
            session: session.to_string(),
            frame_start: None,
            frame_end: Some(3),
            include_skin: None,
        },
        Duration::from_secs(10),
    )
    .expect("P-BD-21c: PlaybackPack(None, Some(3), None)");
    let BinResponse::PlaybackPack { pack: p2 } = pp2.response else {
        panic!("P-BD-21c: expected PlaybackPack, got {:?}", pp2.response);
    };
    assert_eq!(p2.end, 3, "P-BD-21c: unexpected end for partial bounds");
}

/// P-BD-22: `job.cancel` repeat cancel reports `cancelled: false` (A-12), `job_name` and
/// `total_frames` are preserved on `daemon.selftest` (A-14), `BJHB` v2 park/resume preserves
/// `name`, `frames_done`, `total_frames`, `last_frame`, and `queued`/`running` events (A-13),
/// and non-streaming `job.wait` emits keepalives under rapid progress events (A-11).
#[test]
fn p_bd_22_jobs_cancel_meta_bjhb_v2_and_wait_keepalive() {
    use ba_core::dom::{NativeEngine, ResetSpec};

    let Some(bins) = Bins::require_blood("P-BD-22", false, false) else {
        return;
    };
    let tmp = short_tempdir();
    let cfg = tmp.path().join("cfg");
    let tok = "tok-bd22";

    // (a) Repeat job.cancel & (b) non-streaming job.wait keepalive under rapid progress.
    let rt_a = tmp.path().join("rt-a");
    let sock_a = rt_a.join("d.sock");
    let _da = DaemonProc::start(
        "P-BD-22a",
        &bins.blood_daemon,
        &rt_a,
        &cfg,
        &sock_a,
        "bd22a",
        &["--token", tok, "--idle-shutdown", "0"],
        &[],
        "da",
    );

    let submit = |sock: &Path, steps: u64, step_ms: u64, name: &str| -> String {
        let res = rpc_ok(
            "P-BD-22",
            sock,
            Some(tok),
            "daemon.selftest",
            json!({"steps": steps, "step_ms": step_ms, "background": true, "job_name": name}),
        );
        res["job_id"]
            .as_str()
            .unwrap_or_else(|| panic!("P-BD-22: missing job_id in {res}"))
            .to_string()
    };

    let blocker = submit(&sock_a, 500, 20, "blocker");
    let deadline = Instant::now() + Duration::from_secs(5);
    loop {
        let st = rpc_ok(
            "P-BD-22a",
            &sock_a,
            Some(tok),
            "job.status",
            json!({"job_id": blocker}),
        );
        if st["state"] == "running" {
            break;
        }
        assert!(
            Instant::now() < deadline,
            "P-BD-22a: blocker not running: {st}"
        );
        thread::sleep(Duration::from_millis(10));
    }
    let doomed = submit(&sock_a, 50, 20, "doomed");
    let c1 = rpc_ok(
        "P-BD-22a",
        &sock_a,
        Some(tok),
        "job.cancel",
        json!({"job_id": doomed}),
    );
    assert_eq!(c1["cancelled"], true, "P-BD-22a: first queued cancel: {c1}");
    let c2 = rpc_ok(
        "P-BD-22a",
        &sock_a,
        Some(tok),
        "job.cancel",
        json!({"job_id": doomed}),
    );
    assert_eq!(
        c2["cancelled"], false,
        "P-BD-22a: repeat queued cancel must be false: {c2}"
    );

    let cb1 = rpc_ok(
        "P-BD-22a",
        &sock_a,
        Some(tok),
        "job.cancel",
        json!({"job_id": blocker}),
    );
    assert_eq!(
        cb1["cancelled"], true,
        "P-BD-22a: first running cancel: {cb1}"
    );
    let _ = rpc_ok(
        "P-BD-22a",
        &sock_a,
        Some(tok),
        "job.wait",
        json!({"job_id": blocker, "timeout_ms": 10_000}),
    );
    let cb2 = rpc_ok(
        "P-BD-22a",
        &sock_a,
        Some(tok),
        "job.cancel",
        json!({"job_id": blocker}),
    );
    assert_eq!(
        cb2["cancelled"], false,
        "P-BD-22a: repeat cancel after terminal must be false: {cb2}"
    );

    // (b) Rapid progress (15 ms << 100 ms recv slice, ~900 ms total > 200 ms keepalive interval).
    let rapid = submit(&sock_a, 60, 15, "rapid-ka");
    let mut stream = UnixStream::connect(&sock_a).expect("P-BD-22b: connect");
    stream
        .set_read_timeout(Some(Duration::from_secs(15)))
        .unwrap();
    stream
        .set_write_timeout(Some(Duration::from_secs(15)))
        .unwrap();
    write_frame(
        &mut stream,
        &Request {
            id: Some("ka-1".to_string()),
            cmd: "job.wait".to_string(),
            params: json!({"job_id": rapid, "stream_progress": false, "timeout_ms": 15_000}),
            token: Some(tok.to_string()),
            protocol: PROTOCOL_VERSION,
            extensions: None,
        },
    )
    .expect("P-BD-22b: write job.wait");
    let mut keepalives = 0usize;
    let final_msg = loop {
        let msg: Value = read_frame(&mut stream)
            .expect("P-BD-22b: read frame")
            .expect("P-BD-22b: EOF during job.wait");
        if msg.get("keepalive") == Some(&json!(true)) {
            keepalives += 1;
            continue;
        }
        if msg.get("ok").is_some() {
            break msg;
        }
    };
    assert_eq!(final_msg["ok"], true, "P-BD-22b: {final_msg}");
    assert_eq!(
        final_msg["result"]["state"], "succeeded",
        "P-BD-22b: {final_msg}"
    );
    assert!(
        keepalives >= 1,
        "P-BD-22b: expected >= 1 keepalive during non-streaming job.wait under rapid progress, got 0"
    );

    // (c) job_name + total_frames (A-14) and BJHB v2 park/resume (A-13).
    let rt_c = tmp.path().join("rt-c");
    let sock_c = rt_c.join("d.sock");
    let sess_c = "bd22c";
    let bytes = ResetSpec {
        width: 64,
        height: 64,
        samples: 1,
        fps: 24,
        factory: true,
    }
    .encode()
    .unwrap();
    let eng = NativeEngine::from_bytes(&bytes).unwrap();
    let blend_c = tmp.path().join("c.blend");
    eng.file_save_exact(&blend_c).unwrap();
    drop(eng);

    let mut dc1 = DaemonProc::start(
        "P-BD-22c1",
        &bins.blood_daemon,
        &rt_c,
        &cfg,
        &sock_c,
        sess_c,
        &["--token", tok, "--park-on-idle", "--idle-shutdown", "2"],
        &[],
        "dc1",
    );
    let _ = rpc_ok(
        "P-BD-22c1",
        &sock_c,
        Some(tok),
        "session.open",
        json!({"path": blend_c}),
    );
    let jid = submit(&sock_c, 4, 15, "bjhb-v2-job");
    let _ = rpc_ok(
        "P-BD-22c1",
        &sock_c,
        Some(tok),
        "job.wait",
        json!({"job_id": jid, "timeout_ms": 10_000}),
    );
    let before = rpc_ok(
        "P-BD-22c1",
        &sock_c,
        Some(tok),
        "job.status",
        json!({"job_id": jid}),
    );
    assert_eq!(before["name"], "bjhb-v2-job", "P-BD-22c: {before}");
    assert_eq!(before["total_frames"], 4, "P-BD-22c: {before}");
    assert_eq!(before["frames_done"], 4, "P-BD-22c: {before}");
    let orig_frame = before["frame"].clone();

    let st1 = dc1.wait_exit("P-BD-22c1", Duration::from_secs(15));
    assert_eq!(st1.code(), Some(0), "P-BD-22c1: {st1}");
    assert!(
        ba_supervisor::parking::is_parked(&rt_c, sess_c).expect("P-BD-22c: is_parked"),
        "P-BD-22c: expected parked checkpoint"
    );

    let _dc2 = DaemonProc::start(
        "P-BD-22c2",
        &bins.blood_daemon,
        &rt_c,
        &cfg,
        &sock_c,
        sess_c,
        &["--token", tok, "--park-on-idle", "--idle-shutdown", "30"],
        &[],
        "dc2",
    );
    let after = rpc_ok(
        "P-BD-22c2",
        &sock_c,
        Some(tok),
        "job.status",
        json!({"job_id": jid}),
    );
    assert_eq!(after["state"], "succeeded", "P-BD-22c: {after}");
    assert_eq!(after["name"], "bjhb-v2-job", "P-BD-22c: {after}");
    assert_eq!(after["total_frames"], 4, "P-BD-22c: {after}");
    assert_eq!(after["frames_done"], 4, "P-BD-22c: {after}");
    assert_eq!(after["frame"], orig_frame, "P-BD-22c: {after}");

    let (wresp, events) = rpc_call_with_progress(
        &sock_c,
        Some(tok),
        "job.wait",
        json!({"job_id": jid, "stream_progress": true, "timeout_ms": 10_000}),
    );
    assert!(
        wresp.ok,
        "P-BD-22c: replay job.wait failed: {:?}",
        wresp.error
    );
    let has_ev = |label: &str| {
        events.iter().any(|ev| {
            ev.get("stage").and_then(Value::as_str) == Some(label)
                || ev.get("state").and_then(Value::as_str) == Some(label)
                || ev.get("event").and_then(Value::as_str) == Some(label)
        })
    };
    assert!(
        has_ev("queued") && has_ev("running"),
        "P-BD-22c: expected queued and running events preserved across BJHB v2 resume, got {events:?}"
    );
}

/// P-BD-23: `BKU2` malformed `Action` args returns `INVALID_ARGS` while keeping the connection
/// alive (A-21), `BKU2` `AnimKeysEdit` rejects unknown op with `INVALID_OP` (A-22), and `BKU2`
/// `PerfDump` returns a non-empty `.bperf` path (A-25).
#[test]
fn p_bd_23_bku2_invalid_args_anim_op_and_perf_dump() {
    use ba_ui_rpc::binary::BinVal;
    use ba_ui_rpc::bku2::{
        ALL_LOCAL_CAPS, Action, ActionCall, ActionOp, DEFAULT_INLINE_LIMIT, Frame,
        PRIO_INTERACTIVE, ReplyStatus, Topic,
    };
    use std::collections::BTreeMap;

    let Some(bins) = Bins::require_blood("P-BD-23", false, false) else {
        return;
    };
    let tmp = short_tempdir();
    let rt = tmp.path().join("rt");
    let cfg = tmp.path().join("cfg");
    let sock = rt.join("d.sock");
    let tok = "tok-bd23";

    let _d = DaemonProc::start(
        "P-BD-23",
        &bins.blood_daemon,
        &rt,
        &cfg,
        &sock,
        "bd23",
        &["--token", tok, "--idle-shutdown", "0"],
        &[],
        "d",
    );

    let mut client =
        Bku2MiniClient::connect(&sock, ALL_LOCAL_CAPS, DEFAULT_INLINE_LIMIT, tok.as_bytes())
            .expect("P-BD-23: BKU2 handshake");

    let recv_reply = |c: &mut Bku2MiniClient, seq: u64| -> ba_ui_rpc::bku2::Reply {
        loop {
            let inb = c.recv().expect("P-BD-23: recv BKU2 frame");
            if let Frame::Reply(r) = inb.frame
                && r.seq == seq
            {
                return r;
            }
        }
    };

    // (a) Malformed SetFrame args (1 byte instead of 4-byte i32) -> INVALID_ARGS, conn stays open.
    let bad = Action {
        seq: 1,
        trace_id: 0x2301,
        topic: Topic::Scene,
        coalesce_key: 0,
        idempotency_key: None,
        op: ActionOp::SetFrame as u16,
        args: vec![0xaa],
    };
    client
        .send(&Frame::Action(bad), PRIO_INTERACTIVE)
        .expect("P-BD-23a: send malformed Action");
    let r1 = recv_reply(&mut client, 1);
    assert_eq!(r1.status, ReplyStatus::Err, "P-BD-23a: {r1:?}");
    assert_eq!(
        r1.error.as_ref().map(|(c, _)| c.as_str()),
        Some("INVALID_ARGS"),
        "P-BD-23a: {r1:?}"
    );

    // (b) Same connection: AnimKeysEdit with unknown op -> INVALID_OP.
    let bad_op = ActionCall::AnimKeysEdit {
        operation: "anim.bogus.op".to_string(),
        input: BinVal::Map(BTreeMap::new()),
    }
    .into_action(2, 0x2302, Topic::AnimTimeline, 0, None)
    .expect("P-BD-23b: encode AnimKeysEdit");
    client
        .send(&Frame::Action(bad_op), PRIO_INTERACTIVE)
        .expect("P-BD-23b: send AnimKeysEdit");
    let r2 = recv_reply(&mut client, 2);
    assert_eq!(r2.status, ReplyStatus::Err, "P-BD-23b: {r2:?}");
    assert_eq!(
        r2.error.as_ref().map(|(c, _)| c.as_str()),
        Some("INVALID_OP"),
        "P-BD-23b: {r2:?}"
    );

    // (c) Same connection: PerfDump returns a non-empty .bperf path.
    let perf = ActionCall::PerfDump
        .into_action(3, 0x2303, Topic::Scene, 0, None)
        .expect("P-BD-23c: encode PerfDump");
    client
        .send(&Frame::Action(perf), PRIO_INTERACTIVE)
        .expect("P-BD-23c: send PerfDump");
    let r3 = recv_reply(&mut client, 3);
    assert_eq!(r3.status, ReplyStatus::Ok, "P-BD-23c: {r3:?}");
    let raw = r3.value.expect("P-BD-23c: missing PerfDump value");
    let path_str = String::from_utf8(raw).expect("P-BD-23c: PerfDump path UTF-8");
    assert!(
        !path_str.is_empty() && path_str.ends_with(".bperf"),
        "P-BD-23c: expected non-empty .bperf path, got {path_str:?}"
    );
    assert!(
        Path::new(&path_str).is_file(),
        "P-BD-23c: .bperf file missing at {path_str}"
    );
}

/// P-BD-24: `BKU1` `SetFrame` and `AnimKeysList` succeed while removed unwrapped
/// framed `session_rpc` calls are rejected with standard `Response` envelopes,
/// `SIGTERM` cancels a running `daemon.selftest` job promptly and exits cleanly (A-8), and
/// `--socket` inside a `0755` user-owned directory leaves that directory `0755` (K-14).
#[test]
fn p_bd_24_bku1_session_calls_sigterm_cancel_and_sock_dir_mode() {
    use std::os::unix::fs::PermissionsExt;

    let Some(bins) = Bins::require_blood("P-BD-24", false, false) else {
        return;
    };
    let tmp = short_tempdir();
    let rt = tmp.path().join("rt");
    let cfg = tmp.path().join("cfg");
    let sock_dir = tmp.path().join("pub0755");
    fs::create_dir_all(&sock_dir).expect("P-BD-24: create sock_dir");
    fs::set_permissions(&sock_dir, fs::Permissions::from_mode(0o755)).expect("P-BD-24: chmod 0755");
    let sock = sock_dir.join("d.sock");
    let session = "bd24";
    let tok = "tok-bd24";

    let mut d = DaemonProc::start(
        "P-BD-24",
        &bins.blood_daemon,
        &rt,
        &cfg,
        &sock,
        session,
        &["--token", tok, "--idle-shutdown", "0"],
        &[],
        "d",
    );

    // (a) Existing 0755 user-owned parent directory stays 0755 (K-14).
    let mode = fs::metadata(&sock_dir)
        .expect("P-BD-24a: stat sock_dir")
        .permissions()
        .mode()
        & 0o777;
    assert_eq!(
        mode, 0o755,
        "P-BD-24a: expected sock_dir mode 0755 preserved, got {mode:04o}"
    );

    // (b) BKU1 SetFrame and AnimKeysList succeed, and removed unwrapped framed
    //     session_rpc calls return standard Response-enveloped errors.
    {
        use ba_ui_rpc::binary::{Call, Response as BinResponse};
        let sf = bku1_call_frame(
            &sock,
            241,
            Some(tok),
            &Call::SetFrame {
                session: session.to_string(),
                frame: 7,
            },
            Duration::from_secs(10),
        )
        .expect("P-BD-24b: BKU1 SetFrame");
        match sf.response {
            BinResponse::SetFrame { frame, .. } => {
                assert_eq!(frame, 7, "P-BD-24b: unexpected SetFrame frame");
            }
            other => panic!("P-BD-24b: expected BKU1 SetFrame reply, got {other:?}"),
        }

        let kl = bku1_call_frame(
            &sock,
            242,
            Some(tok),
            &Call::AnimKeysList {
                session: session.to_string(),
            },
            Duration::from_secs(10),
        )
        .expect("P-BD-24b: BKU1 AnimKeysList");
        assert!(
            matches!(kl.response, BinResponse::AnimKeysList { .. }),
            "P-BD-24b: expected BKU1 AnimKeysList reply, got {:?}",
            kl.response
        );
    }

    let bad_sf = rpc_call(
        &sock,
        Some(tok),
        "scene.set_frame",
        json!({"session": session, "frame": 7}),
    )
    .expect("P-BD-24b: framed scene.set_frame transport");
    assert!(
        !bad_sf.ok,
        "P-BD-24b: expected scene.set_frame rejected: {bad_sf:?}"
    );
    assert_eq!(
        bad_sf.error.as_ref().map(|e| e.code),
        Some(ba_protocol::ErrorCode::UnknownCommand),
        "P-BD-24b: unexpected scene.set_frame error: {:?}",
        bad_sf.error
    );

    let bad_kl = rpc_call(
        &sock,
        Some(tok),
        "anim.keys.list",
        json!({"session": session}),
    )
    .expect("P-BD-24b: framed anim.keys.list with session transport");
    assert!(
        !bad_kl.ok,
        "P-BD-24b: expected anim.keys.list(session) rejected: {bad_kl:?}"
    );
    assert_eq!(
        bad_kl.error.as_ref().map(|e| e.code),
        Some(ba_protocol::ErrorCode::ValidationError),
        "P-BD-24b: unexpected anim.keys.list(session) error: {:?}",
        bad_kl.error
    );

    // (c) SIGTERM cancels a long-running daemon.selftest job promptly and exits cleanly (A-8).
    let sub = rpc_ok(
        "P-BD-24c",
        &sock,
        Some(tok),
        "daemon.selftest",
        json!({"steps": 2000, "step_ms": 50, "background": true, "job_name": "long-sigterm"}),
    );
    let jid = sub["job_id"]
        .as_str()
        .expect("P-BD-24c: job_id")
        .to_string();
    let deadline = Instant::now() + Duration::from_secs(5);
    loop {
        let st = rpc_ok(
            "P-BD-24c",
            &sock,
            Some(tok),
            "job.status",
            json!({"job_id": jid}),
        );
        if st["state"] == "running" {
            break;
        }
        assert!(
            Instant::now() < deadline,
            "P-BD-24c: job never started: {st}"
        );
        thread::sleep(Duration::from_millis(10));
    }
    let t0 = Instant::now();
    // SAFETY: d.pid is our live child process.
    unsafe {
        libc::kill(d.pid as libc::pid_t, libc::SIGTERM);
    }
    let exit_st = d.wait_exit("P-BD-24c", Duration::from_secs(8));
    let elapsed = t0.elapsed();
    assert!(
        exit_st.success() && elapsed < Duration::from_secs(8),
        "P-BD-24c: expected prompt clean exit on SIGTERM, got status={exit_st} elapsed={elapsed:?}"
    );
    let diag_path = ba_supervisor::logs_dir(&rt).join(format!("{session}.diag.json"));
    let diag_raw = fs::read_to_string(&diag_path).expect("P-BD-24c: read diag.json");
    let diag: Value = serde_json::from_str(&diag_raw).expect("P-BD-24c: parse diag.json");
    assert_eq!(diag["clean_exit"], json!(true), "P-BD-24c: {diag}");
}

/// P-BD-25: `ba_os_shm_create_pair` returns an `O_RDONLY` reader fd (with
/// `F_SEAL_SEAL|F_SEAL_SHRINK|F_SEAL_GROW` on Linux), exact size, and working `pwrite`/`pread`
/// (K-3/K-4), and continuous `BKU1` `Watch` delivers monotonic incremental `Cursor` revisions
/// across edits and reports `removed` on object delete (A-18).
#[test]
fn p_bd_25_watch_cursor_removed_and_shm_create_pair() {
    use ba_core::dom::{NativeEngine, ResetSpec};
    use ba_ui_rpc::binary::{Call, Frame as BinFrame, Response as BinResponse};

    let tmp = short_tempdir();
    let root = repo_root();

    // (a) Direct C probe against blood/ba-daemon/os_rt.c (K-3/K-4).
    let c_src = tmp.path().join("os_rt_shm_pair.c");
    fs::write(
        &c_src,
        r#"
#ifdef __APPLE__
#define _DARWIN_C_SOURCE
#else
#define _GNU_SOURCE
#endif
#include <errno.h>
#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

int32_t ba_os_shm_create_pair(uint64_t size, int32_t *out2, size_t out2_len);

int main(void) {
    const uint64_t sz = 65536ULL;
    int32_t pair[2] = { -1, -1 };
    if (ba_os_shm_create_pair(sz, pair, 2) != 0) {
        fprintf(stderr, "shm_create_pair failed errno=%d\n", errno);
        return 2;
    }
    int wfd = pair[0];
    int rfd = pair[1];
    if (wfd < 0 || rfd < 0) return 3;

    int wfl = fcntl(wfd, F_GETFL);
    int rfl = fcntl(rfd, F_GETFL);
    if (wfl < 0 || (wfl & O_ACCMODE) != O_RDWR) return 4;
    if (rfl < 0 || (rfl & O_ACCMODE) != O_RDONLY) return 5;

    int wfd_fl = fcntl(wfd, F_GETFD);
    int rfd_fl = fcntl(rfd, F_GETFD);
    if (wfd_fl < 0 || (wfd_fl & FD_CLOEXEC) == 0) return 6;
    if (rfd_fl < 0 || (rfd_fl & FD_CLOEXEC) == 0) return 7;

    struct stat wst, rst;
    if (fstat(wfd, &wst) != 0 || fstat(rfd, &rst) != 0) return 8;
    if ((uint64_t)wst.st_size != sz || (uint64_t)rst.st_size != sz) return 9;

#ifdef __linux__
    int seals = fcntl(rfd, F_GET_SEALS);
    int want = F_SEAL_SEAL | F_SEAL_SHRINK | F_SEAL_GROW;
    if (seals < 0 || (seals & want) != want) {
        fprintf(stderr, "bad seals=%d want=%d errno=%d\n", seals, want, errno);
        return 10;
    }
#endif

    const char msg[] = "baku-shm-pair-ok";
    if (pwrite(wfd, msg, sizeof(msg), 128) != (ssize_t)sizeof(msg)) return 11;
    char buf[sizeof(msg)];
    memset(buf, 0, sizeof(buf));
    if (pread(rfd, buf, sizeof(buf), 128) != (ssize_t)sizeof(buf)) return 12;
    if (memcmp(msg, buf, sizeof(msg)) != 0) return 13;

    errno = 0;
    if (pwrite(rfd, msg, sizeof(msg), 0) != -1 || errno != EBADF) return 14;

    close(wfd);
    close(rfd);
    return 0;
}
"#,
    )
    .expect("P-BD-25a: write os_rt_shm_pair.c");
    let prog = tmp.path().join("os_rt_shm_pair");
    let mut cc = Command::new("cc");
    cc.arg("-std=c11")
        .arg("-pthread")
        .arg(&c_src)
        .arg(root.join("blood/ba-daemon/os_rt.c"))
        .arg(root.join("blood/ba-daemon/os_posix.c"))
        .arg("-o")
        .arg(&prog);
    if cfg!(target_os = "linux") {
        cc.arg("-ldl");
    }
    let cc_out = cc.output().expect("P-BD-25a: invoke cc");
    assert!(
        cc_out.status.success(),
        "P-BD-25a: compiling os_rt.c probe failed: {}",
        String::from_utf8_lossy(&cc_out.stderr)
    );
    let run_out = Command::new(&prog).output().expect("P-BD-25a: run probe");
    assert!(
        run_out.status.success(),
        "P-BD-25a: os_rt_shm_pair failed: status={} stderr={:?}",
        run_out.status,
        String::from_utf8_lossy(&run_out.stderr)
    );

    // (b) Continuous BKU1 Watch monotonic incremental Cursor revisions and removed (A-18).
    let Some(bins) = Bins::require_blood("P-BD-25", false, false) else {
        return;
    };
    let rt = tmp.path().join("rt");
    let cfg = tmp.path().join("cfg");
    let sock = rt.join("d.sock");
    let session = "bd25";
    let tok = "tok-bd25";

    let save_blend = |name: &str, factory: bool| -> PathBuf {
        let bytes = ResetSpec {
            width: 64,
            height: 64,
            samples: 1,
            fps: 24,
            factory,
        }
        .encode()
        .unwrap();
        let eng = NativeEngine::from_bytes(&bytes).unwrap();
        let path = tmp.path().join(name);
        eng.file_save_exact(&path).unwrap();
        path
    };
    let with_cube = save_blend("with_cube.blend", true);
    let empty_scene = save_blend("empty.blend", false);

    let _d = DaemonProc::start(
        "P-BD-25b",
        &bins.blood_daemon,
        &rt,
        &cfg,
        &sock,
        session,
        &["--token", tok, "--idle-shutdown", "0"],
        &[],
        "d",
    );
    let _ = rpc_ok(
        "P-BD-25b",
        &sock,
        Some(tok),
        "session.open",
        json!({"path": with_cube}),
    );

    let watch_id = 77u32;
    let watch_wire = Call::Watch {
        session: session.to_string(),
        interval_ms: 50,
    }
    .request(watch_id, Some(tok), None)
    .expect("P-BD-25b: encode Watch");
    let mut ws = UnixStream::connect(&sock).expect("P-BD-25b: connect Watch");
    ws.set_read_timeout(Some(Duration::from_secs(10))).unwrap();
    ws.set_write_timeout(Some(Duration::from_secs(10))).unwrap();
    ws.write_all(&watch_wire).expect("P-BD-25b: write Watch");
    ws.flush().unwrap();
    let mut wr = io::BufReader::new(ws);

    let next_scene = |r: &mut io::BufReader<UnixStream>| -> ba_ui_rpc::binary::Delta {
        loop {
            let f = BinFrame::read(r, watch_id).expect("P-BD-25b: read Watch frame");
            match f.response {
                BinResponse::Heartbeat {} => continue,
                BinResponse::Scene { delta } => return delta,
                other => panic!("P-BD-25b: unexpected Watch frame: {other:?}"),
            }
        }
    };

    let d0 = next_scene(&mut wr);
    let mut prev_rev = d0.revision;

    let _ = bku1_call_frame(
        &sock,
        78,
        Some(tok),
        &Call::SetFrame {
            session: session.to_string(),
            frame: 9,
        },
        Duration::from_secs(10),
    )
    .expect("P-BD-25b: SetFrame(9)");
    let d1 = next_scene(&mut wr);
    assert!(
        d1.revision > prev_rev,
        "P-BD-25b: expected monotonic Watch revision after edit ({} <= {prev_rev})",
        d1.revision
    );
    prev_rev = d1.revision;

    // Replace with empty scene (removes Cube) and confirm incremental `removed` lists Cube.
    let _ = rpc_ok(
        "P-BD-25b",
        &sock,
        Some(tok),
        "session.open",
        json!({"path": empty_scene}),
    );
    let deadline = Instant::now() + Duration::from_secs(10);
    let mut saw_removed_cube = false;
    while Instant::now() < deadline {
        let dn = next_scene(&mut wr);
        assert!(
            dn.revision > prev_rev,
            "P-BD-25b: non-monotonic Watch revision ({} <= {prev_rev})",
            dn.revision
        );
        prev_rev = dn.revision;
        if dn
            .removed
            .iter()
            .any(|&sid| dn.strings.get(sid as usize).map(String::as_str) == Some("Cube"))
        {
            saw_removed_cube = true;
            break;
        }
    }
    assert!(
        saw_removed_cube,
        "P-BD-25b: Watch did not report removed 'Cube' after deleting it"
    );
}

/// P-BD-26: `BKU1` `0x1b`/`0x9b` `ProgramRun` and `0x1f`/`0x9f` `HostCaps` coexist on
/// Blood `ba-daemon` without collision: `0x1b` mode `1` (inline `code`) returns `0x9b`
/// with `artifact_hash` and `cache_hit` (`false` then `true`), claims a `BAKU_UNCLAIMED=2`
/// session, and returns `0x80` `BLOOD_COMPILE_ERROR` on invalid Blood code, while `0x1f`
/// `HostCaps` returns `0x9f` (20 bytes, `flags & 1 == 1`).
#[test]
fn p_bd_26_bku1_program_run_and_host_caps_coexist() {
    use ba_ui_rpc::binary::{Call, Frame as BinFrame, Response as BinResponse};

    let Some(bins) = Bins::require_blood("P-BD-26", true, false) else {
        return;
    };
    let tmp = short_tempdir();
    let rt = tmp.path().join("rt");
    let cfg = tmp.path().join("cfg");
    let work = tmp.path().join("work");
    fs::create_dir_all(&work).unwrap();
    let sock = rt.join("d.sock");
    let session = "bd26";
    let tok = "tok-bd26";

    let path_env = bins.path_env();
    let blood_bin_s = bins.blood_bin.as_ref().unwrap().to_str().unwrap();
    let mut d = DaemonProc::start(
        "P-BD-26",
        &bins.blood_daemon,
        &rt,
        &cfg,
        &sock,
        session,
        &["--token", tok, "--idle-shutdown", "0"],
        &[
            ("BAKU_UNCLAIMED", "2"),
            ("PATH", path_env.as_str()),
            ("BLOOD", blood_bin_s),
            ("BA_BLOOD_BIN", blood_bin_s),
        ],
        "d",
    );

    // (a) 0x1f HostCaps -> 0x9f (20 bytes, flags & 1 == 1) before ProgramRun.
    let caps_req = encode_bku1_req(OP_HOST_CAPS, 1, Some(tok), &[]);
    let caps_before =
        bku1_roundtrip(&sock, &caps_req, Duration::from_secs(5)).expect("P-BD-26a: 0x1f HostCaps");
    assert_eq!(
        caps_before.op, OP_HOST_CAPS_REPLY,
        "P-BD-26a: expected 0x9f"
    );
    assert_eq!(caps_before.id, 1, "P-BD-26a: id mismatch");
    assert_eq!(
        caps_before.body.len(),
        20,
        "P-BD-26a: expected 20-byte body"
    );
    let flags_before = u32::from_le_bytes(caps_before.body[0..4].try_into().unwrap());
    let abi_tag_before = u64::from_le_bytes(caps_before.body[12..20].try_into().unwrap());
    assert_eq!(flags_before & 1, 1, "P-BD-26a: flags bit 0 must be set");
    assert_ne!(abi_tag_before, 0, "P-BD-26a: abi_tag must be non-zero");

    // Helper: send a typed Call, skip 0x81 heartbeats, return (raw_op, decoded BinResponse).
    let send_typed = |id: u32, call: &Call| -> (u8, BinResponse) {
        let wire = call.request(id, Some(tok), None).expect("encode BKU1 call");
        assert_eq!(wire[4], OP_PROGRAM_RUN, "P-BD-26: expected 0x1b opcode");
        let raw = bku1_roundtrip_skip_hb(&sock, &wire, Duration::from_secs(60))
            .expect("P-BD-26: BKU1 ProgramRun roundtrip");
        let mut frame_bytes = Vec::with_capacity(12 + raw.body.len());
        frame_bytes.push(raw.op);
        frame_bytes.push(0);
        frame_bytes.extend_from_slice(&0u16.to_le_bytes());
        frame_bytes.extend_from_slice(&raw.id.to_le_bytes());
        frame_bytes.extend_from_slice(&(raw.body.len() as u32).to_le_bytes());
        frame_bytes.extend_from_slice(&raw.body);
        let mut cursor = io::Cursor::new(frame_bytes);
        let decoded = BinFrame::read(&mut cursor, id).expect("P-BD-26: decode BKU1 reply frame");
        (raw.op, decoded.response)
    };

    // (b) 0x1b ProgramRun mode=1 (inline code): first run -> 0x9b, cache_hit=false.
    let code = "use baku\npub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {\n    let _ = s.box(\"Bd26Box\", 1.0, 1.0, 1.0)?\n}\n";
    let run_call = Call::ProgramRun {
        session: session.to_string(),
        mode: 1,
        program: code.to_string(),
        cwd: work.to_string_lossy().into_owned(),
        inputs: vec![],
        args: vec![],
        denoise: false,
        include_qa: false,
    };
    let (op1, resp1) = send_typed(2, &run_call);
    assert_eq!(
        op1, OP_PROGRAM_RUN_REPLY,
        "P-BD-26b: expected 0x9b, got {resp1:?}"
    );
    let hash1 = match resp1 {
        BinResponse::ProgramRun {
            cache_hit,
            artifact_hash,
            ..
        } => {
            assert!(!cache_hit, "P-BD-26b: first run must be cache miss");
            assert_eq!(
                artifact_hash.len(),
                64,
                "P-BD-26b: expected 64-hex artifact_hash, got {artifact_hash:?}"
            );
            artifact_hash
        }
        other => panic!("P-BD-26b: expected ProgramRun reply, got {other:?}"),
    };

    // (c) Verify 0x1b ProgramRun claimed the BAKU_UNCLAIMED=2 session lease.
    thread::sleep(Duration::from_millis(3500));
    assert!(
        d.try_wait().is_none(),
        "P-BD-26c: daemon exited after BKU1 0x1b ProgramRun (lease not claimed); stderr={}",
        d.stderr_log()
    );

    // (d) Second identical 0x1b ProgramRun -> 0x9b, cache_hit=true, same artifact_hash.
    let (op2, resp2) = send_typed(3, &run_call);
    assert_eq!(
        op2, OP_PROGRAM_RUN_REPLY,
        "P-BD-26d: expected 0x9b, got {resp2:?}"
    );
    match resp2 {
        BinResponse::ProgramRun {
            cache_hit,
            artifact_hash,
            ..
        } => {
            assert!(cache_hit, "P-BD-26d: second run must be cache hit");
            assert_eq!(artifact_hash, hash1, "P-BD-26d: artifact_hash mismatch");
        }
        other => panic!("P-BD-26d: expected ProgramRun reply, got {other:?}"),
    }

    // (e) Invalid Blood code -> 0x80 BLOOD_COMPILE_ERROR.
    let bad_call = Call::ProgramRun {
        session: session.to_string(),
        mode: 1,
        program: "use baku\npub fn run(s: baku.Scene) { broken(((".to_string(),
        cwd: String::new(),
        inputs: vec![],
        args: vec![],
        denoise: false,
        include_qa: false,
    };
    let (op_bad, resp_bad) = send_typed(4, &bad_call);
    assert_eq!(op_bad, OP_ERROR, "P-BD-26e: expected 0x80 error");
    match resp_bad {
        BinResponse::Error { code, message, .. } => {
            assert_eq!(code, "BLOOD_COMPILE_ERROR", "P-BD-26e: message={message}");
            assert!(!message.is_empty(), "P-BD-26e: empty compile error message");
        }
        other => panic!("P-BD-26e: expected Error reply, got {other:?}"),
    }

    // (f) 0x1f HostCaps still returns identical 0x9f after 0x1b traffic (zero collision).
    let caps_req2 = encode_bku1_req(OP_HOST_CAPS, 5, Some(tok), &[]);
    let caps_after =
        bku1_roundtrip(&sock, &caps_req2, Duration::from_secs(5)).expect("P-BD-26f: 0x1f HostCaps");
    assert_eq!(caps_after.op, OP_HOST_CAPS_REPLY, "P-BD-26f: expected 0x9f");
    assert_eq!(caps_after.id, 5, "P-BD-26f: id mismatch");
    assert_eq!(
        caps_after.body, caps_before.body,
        "P-BD-26f: HostCaps body changed"
    );
}

/// P-BD-27: Round-2 cross-compatibility, restore, and live-observer invariants:
/// (a) plain Blood `ba run` -> static Rust ephemeral `ba-daemon` without
///     `LD_LIBRARY_PATH`/`DYLD_LIBRARY_PATH` succeeds with `engine == "ba-daemon"`,
///     `session` starting with `"run-"`, and zero leaked `run-*` sessions/sockets/locks
///     (KR-1/AR-4);
/// (b) explicit `--socket` with a separate client `BAKU_RUNTIME_DIR` succeeds and
///     creates the object in the daemon's scene (AR-6);
/// (c) `BJHB` idle park/resume preserves the restored `session.status` entity count
///     (AR-19) and continues `daemon.selftest` job ID numbering at `>= 3` after two
///     pre-park jobs (AR-20);
/// (d) `BKU1` `0x1b` `ProgramRun` invalidates a live `BKU1` `Watch` observer so a
///     subsequent frame delivers the newly created object (AR-2).
#[test]
fn p_bd_27_r2_cross_compat_playback_and_restore_invariants() {
    use ba_ui_rpc::binary::{Call, Frame as BinFrame, Response as BinResponse};

    let Some(bins) = Bins::require_blood("P-BD-27", true, true) else {
        return;
    };
    let tmp = short_tempdir();
    let cfg = tmp.path().join("cfg");
    fs::create_dir_all(&cfg).unwrap();
    let tok = "tok-bd27";
    let path_env = bins.path_env();
    let blood_bin_s = bins.blood_bin.as_ref().unwrap().to_str().unwrap();
    let compiler_env = [
        ("PATH", path_env.as_str()),
        ("BLOOD", blood_bin_s),
        ("BA_BLOOD_BIN", blood_bin_s),
    ];

    let send_program_run =
        |id_tag: &str, sock: &Path, req_id: u32, session: &str, cwd: &Path, code: &str| {
            let call = Call::ProgramRun {
                session: session.to_string(),
                mode: 1,
                program: code.to_string(),
                cwd: cwd.to_string_lossy().into_owned(),
                inputs: vec![],
                args: vec![],
                denoise: false,
                include_qa: false,
            };
            let wire = call
                .request(req_id, Some(tok), None)
                .unwrap_or_else(|e| panic!("{id_tag}: encode ProgramRun: {e}"));
            assert_eq!(wire[4], OP_PROGRAM_RUN, "{id_tag}: expected 0x1b opcode");
            let raw = bku1_roundtrip_skip_hb(sock, &wire, Duration::from_secs(60))
                .unwrap_or_else(|e| panic!("{id_tag}: BKU1 ProgramRun roundtrip: {e}"));
            let mut frame_bytes = Vec::with_capacity(12 + raw.body.len());
            frame_bytes.push(raw.op);
            frame_bytes.push(0);
            frame_bytes.extend_from_slice(&0u16.to_le_bytes());
            frame_bytes.extend_from_slice(&raw.id.to_le_bytes());
            frame_bytes.extend_from_slice(&(raw.body.len() as u32).to_le_bytes());
            frame_bytes.extend_from_slice(&raw.body);
            let mut cursor = io::Cursor::new(frame_bytes);
            let decoded = BinFrame::read(&mut cursor, req_id)
                .unwrap_or_else(|e| panic!("{id_tag}: decode ProgramRun reply: {e}"));
            assert_eq!(
                raw.op, OP_PROGRAM_RUN_REPLY,
                "{id_tag}: expected 0x9b, got {:?}",
                decoded.response
            );
        };

    // (a) Plain Blood `ba run` -> static Rust ephemeral `ba-daemon` (KR-1/AR-4).
    let rt_a = tmp.path().join("rt-a");
    fs::create_dir_all(&rt_a).unwrap();
    let script_a = write_box_script(&tmp.path().join("sc-a"), "Bd27EphemeralBox");
    let out_a = Command::new(&bins.blood_ba)
        .arg("run")
        .arg(&script_a)
        .env("PATH", &path_env)
        .env("BLOOD", blood_bin_s)
        .env("BA_BLOOD_BIN", blood_bin_s)
        .env("BAKU_RUNTIME_DIR", &rt_a)
        .env("BAKU_DAEMON_BIN", &bins.rust_daemon)
        .env("XDG_CONFIG_HOME", &cfg)
        .env("BAKU_GPU", "0")
        .env_remove("LD_LIBRARY_PATH")
        .env_remove("DYLD_LIBRARY_PATH")
        .env_remove("BAKU_TOKEN")
        .env_remove("BAKU_SESSION")
        .env_remove("BAKU_CONFIG")
        .env_remove("BA_EXTENSIONS_DIR")
        .env_remove("BAKU_EXTENSIONS")
        .env_remove("BAKU_SESSION_EXTENSIONS")
        .stdin(Stdio::null())
        .output()
        .expect("P-BD-27a: spawn Blood ba run");
    assert!(
        out_a.status.success(),
        "P-BD-27a: plain Blood ba run -> Rust ephemeral ba-daemon failed ({}): stdout={:?} stderr={:?}",
        out_a.status,
        String::from_utf8_lossy(&out_a.stdout),
        String::from_utf8_lossy(&out_a.stderr)
    );
    let json_a = parse_stdout_json("P-BD-27a", &out_a);
    assert_eq!(json_a["ok"], true, "P-BD-27a: expected ok=true in {json_a}");
    assert_eq!(
        json_a["engine"], "ba-daemon",
        "P-BD-27a: expected engine=ba-daemon in {json_a}"
    );
    let sess_a = json_a["session"]
        .as_str()
        .unwrap_or_else(|| panic!("P-BD-27a: missing session in {json_a}"));
    assert!(
        sess_a.starts_with("run-"),
        "P-BD-27a: expected ephemeral session starting with 'run-', got {sess_a:?}"
    );
    let mut leaked = Vec::new();
    for sub in ["sessions", "sockets", "locks"] {
        let dir = rt_a.join(sub);
        if let Ok(rd) = fs::read_dir(&dir) {
            for entry in rd.flatten() {
                let name = entry.file_name().to_string_lossy().into_owned();
                if name.starts_with("run-") {
                    leaked.push(entry.path());
                }
            }
        }
    }
    let ephem_sock = ba_supervisor::socket_path_for(&rt_a, sess_a);
    if ephem_sock.exists() {
        leaked.push(ephem_sock);
    }
    assert!(
        leaked.is_empty(),
        "P-BD-27a: leaked ephemeral run-* artifacts: {leaked:?}"
    );

    // (b) Explicit `--socket` with a separate client `BAKU_RUNTIME_DIR` (AR-6).
    let rt_b_daemon = tmp.path().join("rt-bd");
    let rt_b_client = tmp.path().join("rt-bc");
    fs::create_dir_all(&rt_b_client).unwrap();
    let sock_b = rt_b_daemon.join("d.sock");
    let _db = DaemonProc::start(
        "P-BD-27b",
        &bins.blood_daemon,
        &rt_b_daemon,
        &cfg,
        &sock_b,
        "bd27b",
        &["--token", tok, "--idle-shutdown", "0"],
        &compiler_env,
        "db27",
    );
    let script_b = write_box_script(&tmp.path().join("sc-b"), "Bd27SplitRtBox");
    let out_b = Command::new(&bins.blood_ba)
        .arg("--socket")
        .arg(&sock_b)
        .arg("--token")
        .arg(tok)
        .arg("run")
        .arg(&script_b)
        .env("PATH", &path_env)
        .env("BLOOD", blood_bin_s)
        .env("BA_BLOOD_BIN", blood_bin_s)
        .env("BAKU_RUNTIME_DIR", &rt_b_client)
        .env("XDG_CONFIG_HOME", &cfg)
        .env("BAKU_GPU", "0")
        .env_remove("BAKU_TOKEN")
        .env_remove("BAKU_SESSION")
        .env_remove("BAKU_CONFIG")
        .env_remove("BA_EXTENSIONS_DIR")
        .env_remove("BAKU_EXTENSIONS")
        .env_remove("BAKU_SESSION_EXTENSIONS")
        .stdin(Stdio::null())
        .output()
        .expect("P-BD-27b: spawn Blood ba --socket run");
    assert!(
        out_b.status.success(),
        "P-BD-27b: Blood ba --socket with separate BAKU_RUNTIME_DIR failed ({}): stdout={:?} stderr={:?}",
        out_b.status,
        String::from_utf8_lossy(&out_b.stdout),
        String::from_utf8_lossy(&out_b.stderr)
    );
    let insp_b = rpc_ok("P-BD-27b", &sock_b, Some(tok), "scene.inspect", json!({}));
    assert!(
        insp_b.to_string().contains("Bd27SplitRtBox"),
        "P-BD-27b: Bd27SplitRtBox missing in daemon scene: {insp_b}"
    );

    // (c) BJHB restore job ID numbering (AR-20) & restored session.status entity count (AR-19).
    let rt_c = tmp.path().join("rt-c");
    let work_c = tmp.path().join("work-c");
    fs::create_dir_all(&work_c).unwrap();
    let sock_c = rt_c.join("d.sock");
    let sess_c = "bd27c";
    let mut dc1 = DaemonProc::start(
        "P-BD-27c1",
        &bins.blood_daemon,
        &rt_c,
        &cfg,
        &sock_c,
        sess_c,
        &["--token", tok, "--park-on-idle", "--idle-shutdown", "2"],
        &compiler_env,
        "dc27_1",
    );
    let st_init = rpc_ok("P-BD-27c1", &sock_c, Some(tok), "session.status", json!({}));
    let init_entities = st_init["entities"]
        .as_u64()
        .unwrap_or_else(|| panic!("P-BD-27c1: missing entities in {st_init}"));

    let code_c = "use baku\npub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {\n    let _ = s.box(\"Bd27ParkedBox\", 1.0, 1.0, 1.0)?\n}\n";
    send_program_run("P-BD-27c1", &sock_c, 10, sess_c, &work_c, code_c);

    let st_dirty = rpc_ok("P-BD-27c1", &sock_c, Some(tok), "session.status", json!({}));
    let dirty_entities = st_dirty["entities"]
        .as_u64()
        .unwrap_or_else(|| panic!("P-BD-27c1: missing entities in {st_dirty}"));
    assert_ne!(
        dirty_entities, init_entities,
        "P-BD-27c1: expected entity count to change from factory default ({init_entities})"
    );

    let submit_and_wait = |id_tag: &str, name: &str| -> String {
        let res = rpc_ok(
            id_tag,
            &sock_c,
            Some(tok),
            "daemon.selftest",
            json!({"steps": 2, "step_ms": 10, "background": true, "job_name": name}),
        );
        let jid = res["job_id"]
            .as_str()
            .unwrap_or_else(|| panic!("{id_tag}: missing job_id in {res}"))
            .to_string();
        let _ = rpc_ok(
            id_tag,
            &sock_c,
            Some(tok),
            "job.wait",
            json!({"job_id": jid, "timeout_ms": 10_000}),
        );
        jid
    };
    let job_suffix = |id_tag: &str, jid: &str| -> u64 {
        jid.rsplit('-')
            .next()
            .and_then(|s| s.parse::<u64>().ok())
            .unwrap_or_else(|| panic!("{id_tag}: cannot parse numeric suffix from job_id {jid:?}"))
    };

    let jid1 = submit_and_wait("P-BD-27c1", "bd27-j1");
    let jid2 = submit_and_wait("P-BD-27c1", "bd27-j2");
    assert_eq!(
        job_suffix("P-BD-27c1", &jid1),
        1,
        "P-BD-27c1: expected first job suffix 1, got {jid1:?}"
    );
    assert_eq!(
        job_suffix("P-BD-27c1", &jid2),
        2,
        "P-BD-27c1: expected second job suffix 2, got {jid2:?}"
    );

    let exit1 = dc1.wait_exit("P-BD-27c1", Duration::from_secs(15));
    assert_eq!(
        exit1.code(),
        Some(0),
        "P-BD-27c1: expected clean idle exit 0, got {exit1}; stderr={}",
        dc1.stderr_log()
    );
    assert!(
        ba_supervisor::parking::is_parked(&rt_c, sess_c).expect("P-BD-27c: is_parked"),
        "P-BD-27c: expected parked checkpoint"
    );

    let _dc2 = DaemonProc::start(
        "P-BD-27c2",
        &bins.blood_daemon,
        &rt_c,
        &cfg,
        &sock_c,
        sess_c,
        &["--token", tok, "--park-on-idle", "--idle-shutdown", "30"],
        &[],
        "dc27_2",
    );
    let st_restored = rpc_ok("P-BD-27c2", &sock_c, Some(tok), "session.status", json!({}));
    let restored_entities = st_restored["entities"]
        .as_u64()
        .unwrap_or_else(|| panic!("P-BD-27c2: missing entities in {st_restored}"));
    assert_eq!(
        restored_entities, dirty_entities,
        "P-BD-27c2: session.status entity count stale after restore (got {restored_entities}, expected {dirty_entities}, initial {init_entities})"
    );
    let jid3 = submit_and_wait("P-BD-27c2", "bd27-j3");
    let n3 = job_suffix("P-BD-27c2", &jid3);
    assert!(
        n3 >= 3,
        "P-BD-27c2: expected 3rd job ID suffix >= 3 after BJHB restore, got {jid3:?} (prev: {jid1:?}, {jid2:?})"
    );

    // (d) BKU1 0x1b ProgramRun invalidates live BKU1 Watch observer (AR-2).
    let rt_d = tmp.path().join("rt-d");
    let work_d = tmp.path().join("work-d");
    fs::create_dir_all(&work_d).unwrap();
    let sock_d = rt_d.join("d.sock");
    let sess_d = "bd27d";
    let _dd = DaemonProc::start(
        "P-BD-27d",
        &bins.blood_daemon,
        &rt_d,
        &cfg,
        &sock_d,
        sess_d,
        &["--token", tok, "--idle-shutdown", "0"],
        &compiler_env,
        "dd27",
    );

    let watch_id = 77u32;
    let watch_wire = Call::Watch {
        session: sess_d.to_string(),
        interval_ms: 50,
    }
    .request(watch_id, Some(tok), None)
    .expect("P-BD-27d: encode Watch");
    let mut ws = UnixStream::connect(&sock_d).expect("P-BD-27d: connect Watch");
    ws.set_read_timeout(Some(Duration::from_secs(10))).unwrap();
    ws.set_write_timeout(Some(Duration::from_secs(10))).unwrap();
    ws.write_all(&watch_wire).expect("P-BD-27d: write Watch");
    ws.flush().unwrap();
    let mut wr = io::BufReader::new(ws);

    let next_scene = |r: &mut io::BufReader<UnixStream>| -> ba_ui_rpc::binary::Delta {
        loop {
            let f = BinFrame::read(r, watch_id).expect("P-BD-27d: read Watch frame");
            match f.response {
                BinResponse::Heartbeat {} => continue,
                BinResponse::Scene { delta } => return delta,
                other => panic!("P-BD-27d: unexpected Watch frame: {other:?}"),
            }
        }
    };

    let d0 = next_scene(&mut wr);
    let mut prev_rev = d0.revision;

    let code_d = "use baku\npub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {\n    let _ = s.box(\"Bd27ObservedBox\", 1.0, 1.0, 1.0)?\n}\n";
    send_program_run("P-BD-27d", &sock_d, 78, sess_d, &work_d, code_d);

    let deadline = Instant::now() + Duration::from_secs(10);
    let mut saw_observed_box = false;
    while Instant::now() < deadline {
        let dn = next_scene(&mut wr);
        assert!(
            dn.revision > prev_rev,
            "P-BD-27d: non-monotonic Watch revision ({} <= {prev_rev})",
            dn.revision
        );
        prev_rev = dn.revision;
        let in_objects = dn.objects.iter().any(|o| {
            dn.strings.get(o.name as usize).map(String::as_str) == Some("Bd27ObservedBox")
        });
        let in_entities = dn.entities.iter().any(|e| {
            dn.strings.get(e.name as usize).map(String::as_str) == Some("Bd27ObservedBox")
        });
        if in_objects || in_entities {
            saw_observed_box = true;
            break;
        }
    }
    assert!(
        saw_observed_box,
        "P-BD-27d: live BKU1 Watch observer did not receive 'Bd27ObservedBox' after BKU1 0x1b ProgramRun"
    );
}

/// P-BD-28: On both pure-Blood and Rust `ba-daemon`, opening a `.blend` with
/// 1-keyframe camera `location`/`rotation_euler` fcurves and calling
/// `anim.keys.list` as a standard CLI/MCP command returns a valid
/// `Response`-enveloped `baku.anim-timeline/1` reply, keeps the socket open for
/// subsequent commands, rejects unknown params (including removed `params.session`)
/// with `VALIDATION_ERROR`, rejects removed framed `scene.set_frame` with
/// `UNKNOWN_COMMAND`, serves `BKU1` `Call::AnimKeysList` with the same `Camera`
/// track, and leaves the daemon alive and responsive with the same PID.
#[test]
fn p_bd_28_anim_keys_list_command_and_watch_parity() {
    let Some(bins) = Bins::require_blood("P-BD-28", true, true) else {
        return;
    };
    let tmp = short_tempdir();
    let cfg = tmp.path().join("cfg");
    let gen_rt = tmp.path().join("rt-gen");
    fs::create_dir_all(&cfg).unwrap();
    fs::create_dir_all(&gen_rt).unwrap();

    let path_env = bins.path_env();
    let blood_bin_s = bins.blood_bin.as_ref().unwrap().to_str().unwrap();

    // Generate a .blend with a 1-keyframe camera shot (matching discovery-and-self-fix).
    let script = tmp.path().join("make_cam.blood");
    let blend = tmp.path().join("one_key_cam.blend");
    fs::write(
        &script,
        "use baku\n\npub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {\n    let _ = s.box(\"Hero\", 0.9, 0.9, 0.9)?\n    s.shot(baku.Shot {\n        frame: 0u32,\n        name: \"MainCam\",\n        camera: baku.camera(42.0).at(0.0, -4.6, 1.65).look_at(0.0, 0.0, 0.85),\n    })?\n}\n",
    )
    .expect("P-BD-28: write make_cam.blood");

    let gen_out = Command::new(&bins.blood_ba)
        .arg("run")
        .arg(&script)
        .arg("--save")
        .arg(&blend)
        .arg("--no-qa")
        .env("PATH", &path_env)
        .env("BLOOD", blood_bin_s)
        .env("BA_BLOOD_BIN", blood_bin_s)
        .env("BAKU_RUNTIME_DIR", &gen_rt)
        .env("BAKU_DAEMON_BIN", &bins.blood_daemon)
        .env("XDG_CONFIG_HOME", &cfg)
        .env("BAKU_GPU", "0")
        .env_remove("BAKU_TOKEN")
        .env_remove("BAKU_SESSION")
        .env_remove("BAKU_CONFIG")
        .env_remove("BA_EXTENSIONS_DIR")
        .env_remove("BAKU_EXTENSIONS")
        .env_remove("BAKU_SESSION_EXTENSIONS")
        .stdin(Stdio::null())
        .output()
        .expect("P-BD-28: generate one_key_cam.blend");
    assert!(
        gen_out.status.success() && blend.is_file(),
        "P-BD-28: fixture generation failed ({}): stdout={:?} stderr={:?}",
        gen_out.status,
        String::from_utf8_lossy(&gen_out.stdout),
        String::from_utf8_lossy(&gen_out.stderr),
    );
    let blend_s = blend.to_str().expect("P-BD-28: utf8 blend path");

    let assert_timeline = |tag: &str, v: &Value| {
        assert_eq!(
            v["schema"], "baku.anim-timeline/1",
            "P-BD-28 ({tag}): unexpected schema in {v}"
        );
        let tracks = v["tracks"]
            .as_array()
            .unwrap_or_else(|| panic!("P-BD-28 ({tag}): missing tracks array in {v}"));
        let cam = tracks
            .iter()
            .find(|t| t["actor"] == "Camera")
            .unwrap_or_else(|| panic!("P-BD-28 ({tag}): missing Camera track in {v}"));
        assert_eq!(
            cam["length"], 1,
            "P-BD-28 ({tag}): expected length=1 in {cam}"
        );
        let keys = cam["keys"]
            .as_array()
            .unwrap_or_else(|| panic!("P-BD-28 ({tag}): missing keys in {cam}"));
        assert_eq!(
            keys.len(),
            1,
            "P-BD-28 ({tag}): expected 1 keyframe in {cam}"
        );
        assert_eq!(
            keys[0]["frame"], 0,
            "P-BD-28 ({tag}): expected frame=0 in {cam}"
        );
        let spark = cam["sparkline"]
            .as_array()
            .unwrap_or_else(|| panic!("P-BD-28 ({tag}): missing sparkline in {cam}"));
        assert!(
            !spark.is_empty(),
            "P-BD-28 ({tag}): empty sparkline in {cam}"
        );
    };

    for (label, ba_bin, daemon_bin) in [
        ("blood", &bins.blood_ba, &bins.blood_daemon),
        ("rust", &bins.rust_ba, &bins.rust_daemon),
    ] {
        let rt = tmp.path().join(format!("rt-{label}"));
        let sock = rt.join("d.sock");
        let session = format!("bd28-{label}");
        let tok = "tok-bd28";
        let mut d = DaemonProc::start(
            "P-BD-28",
            daemon_bin,
            &rt,
            &cfg,
            &sock,
            &session,
            &["--token", tok, "--idle-shutdown", "0"],
            &[],
            label,
        );
        let ping_before = rpc_ok("P-BD-28", &sock, Some(tok), "session.ping", json!({}));
        let pid_before = ping_before["pid"]
            .as_u64()
            .unwrap_or_else(|| panic!("P-BD-28 ({label}): missing pid in {ping_before}"));

        // (a) Open the 1-keyframe camera .blend via `ba`.
        let open_out = run_ba(
            &bins,
            ba_bin,
            &rt,
            &cfg,
            &sock,
            &session,
            Some(tok),
            &["session.open", "--path", blend_s],
            &[],
        );
        assert!(
            open_out.status.success(),
            "P-BD-28 ({label}): session.open failed ({}): stdout={:?} stderr={:?}",
            open_out.status,
            String::from_utf8_lossy(&open_out.stdout),
            String::from_utf8_lossy(&open_out.stderr),
        );

        // (b) Run `ba anim.keys.list` (the exact failing CLI invocation).
        let list_out = run_ba(
            &bins,
            ba_bin,
            &rt,
            &cfg,
            &sock,
            &session,
            Some(tok),
            &["anim.keys.list"],
            &[],
        );
        assert!(
            list_out.status.success(),
            "P-BD-28 ({label}): ba anim.keys.list failed ({}): stdout={:?} stderr={:?}",
            list_out.status,
            String::from_utf8_lossy(&list_out.stdout),
            String::from_utf8_lossy(&list_out.stderr),
        );
        let cli_json = parse_stdout_json(&format!("P-BD-28 ({label})"), &list_out);
        assert_timeline(&format!("{label}/cli"), &cli_json);

        // (c) Standard Response-enveloped RPC keeps the socket open for a second request.
        let mut stream = UnixStream::connect(&sock).expect("P-BD-28: connect persistent");
        stream
            .set_read_timeout(Some(Duration::from_secs(10)))
            .unwrap();
        stream
            .set_write_timeout(Some(Duration::from_secs(10)))
            .unwrap();
        let req1 = Request {
            id: Some("bd28-1".to_string()),
            cmd: "anim.keys.list".to_string(),
            params: json!({}),
            token: Some(tok.to_string()),
            protocol: PROTOCOL_VERSION,
            extensions: None,
        };
        write_frame(&mut stream, &req1).expect("P-BD-28: write anim.keys.list");
        let resp1 = Response::read(&mut stream, &mut |_| {})
            .expect("P-BD-28: read anim.keys.list Response")
            .unwrap_or_else(|| panic!("P-BD-28 ({label}): EOF on anim.keys.list"));
        assert!(
            resp1.ok,
            "P-BD-28 ({label}): anim.keys.list error: {:?}",
            resp1.error
        );
        assert_eq!(resp1.id.as_deref(), Some("bd28-1"));
        assert_timeline(&format!("{label}/rpc"), resp1.result.as_ref().unwrap());

        let req2 = Request {
            id: Some("bd28-2".to_string()),
            cmd: "session.ping".to_string(),
            params: json!({}),
            token: Some(tok.to_string()),
            protocol: PROTOCOL_VERSION,
            extensions: None,
        };
        write_frame(&mut stream, &req2).expect("P-BD-28: write follow-up ping");
        let resp2 = Response::read(&mut stream, &mut |_| {})
            .expect("P-BD-28: read follow-up ping")
            .unwrap_or_else(|| panic!("P-BD-28 ({label}): socket closed after anim.keys.list"));
        assert!(
            resp2.ok,
            "P-BD-28 ({label}): follow-up ping error: {:?}",
            resp2.error
        );
        assert_eq!(resp2.result.as_ref().unwrap()["pong"], true);
        drop(stream);

        // (d) Unknown params return a proper VALIDATION_ERROR Response, not EOF.
        let bad = rpc_call(&sock, Some(tok), "anim.keys.list", json!({"bogus": 1}))
            .unwrap_or_else(|e| panic!("P-BD-28 ({label}): invalid-param transport error: {e}"));
        assert!(
            !bad.ok,
            "P-BD-28 ({label}): expected validation error, got {bad:?}"
        );
        assert_eq!(
            bad.error.as_ref().map(|e| e.code),
            Some(ba_protocol::ErrorCode::ValidationError),
            "P-BD-28 ({label}): unexpected error: {:?}",
            bad.error
        );

        // (e) Removed unwrapped session_rpc params/commands are rejected with
        //     standard Response envelopes; BKU1 Call::AnimKeysList is the sole
        //     typed session-scoped timeline RPC.
        let bad_sess = rpc_call(
            &sock,
            Some(tok),
            "anim.keys.list",
            json!({"session": session}),
        )
        .unwrap_or_else(|e| panic!("P-BD-28 ({label}): session-param transport error: {e}"));
        assert!(
            !bad_sess.ok,
            "P-BD-28 ({label}): expected validation error for params.session, got {bad_sess:?}"
        );
        assert_eq!(
            bad_sess.error.as_ref().map(|e| e.code),
            Some(ba_protocol::ErrorCode::ValidationError),
            "P-BD-28 ({label}): unexpected error for params.session: {:?}",
            bad_sess.error
        );

        let bad_sf = rpc_call(
            &sock,
            Some(tok),
            "scene.set_frame",
            json!({"session": session, "frame": 1}),
        )
        .unwrap_or_else(|e| panic!("P-BD-28 ({label}): scene.set_frame transport error: {e}"));
        assert!(
            !bad_sf.ok,
            "P-BD-28 ({label}): expected unknown command for scene.set_frame, got {bad_sf:?}"
        );
        assert_eq!(
            bad_sf.error.as_ref().map(|e| e.code),
            Some(ba_protocol::ErrorCode::UnknownCommand),
            "P-BD-28 ({label}): unexpected error for scene.set_frame: {:?}",
            bad_sf.error
        );

        {
            use ba_ui_rpc::binary::{Call, Response as BinResponse};
            let bku1 = bku1_call_frame(
                &sock,
                281,
                Some(tok),
                &Call::AnimKeysList {
                    session: session.clone(),
                },
                Duration::from_secs(10),
            )
            .unwrap_or_else(|e| panic!("P-BD-28 ({label}): BKU1 AnimKeysList: {e}"));
            match bku1.response {
                BinResponse::AnimKeysList { tracks, .. } => {
                    let cam = tracks
                        .iter()
                        .find(|t| t.actor == "Camera")
                        .unwrap_or_else(|| {
                            panic!("P-BD-28 ({label}/bku1): missing Camera track in {tracks:?}")
                        });
                    assert_eq!(cam.length, 1, "P-BD-28 ({label}/bku1): expected length=1");
                    assert_eq!(cam.keys.len(), 1, "P-BD-28 ({label}/bku1): expected 1 key");
                    assert_eq!(
                        cam.keys[0].frame, 0,
                        "P-BD-28 ({label}/bku1): expected frame=0"
                    );
                    assert!(
                        !cam.sparkline.is_empty(),
                        "P-BD-28 ({label}/bku1): empty sparkline"
                    );
                }
                other => panic!("P-BD-28 ({label}/bku1): expected AnimKeysList, got {other:?}"),
            }
        }

        // (f) Daemon is still alive with the exact same PID and responsive.
        assert!(
            d.try_wait().is_none(),
            "P-BD-28 ({label}): daemon exited unexpectedly; stderr={}",
            d.stderr_log()
        );
        let ping_after = rpc_ok("P-BD-28", &sock, Some(tok), "session.ping", json!({}));
        assert_eq!(
            ping_after["pid"].as_u64(),
            Some(pid_before),
            "P-BD-28 ({label}): daemon PID changed"
        );
        assert_eq!(ping_after["pong"], true);
    }
}
