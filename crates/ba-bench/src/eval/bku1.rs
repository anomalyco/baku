//! Pure-binary `BKU1` (`baku.bin-rpc/1`) helpers for the `bku1-program-run`
//! eval task and oracle. Zero JSON on the wire.

#![allow(dead_code)]

use std::fs;
use std::io::{self, BufRead, BufReader, Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

#[cfg(unix)]
use std::os::unix::net::UnixStream;
#[cfg(windows)]
use uds_windows::UnixStream;

type Stream = UnixStream;

pub const OP_SESSION_INFO_REQ: u8 = 0x0f;
pub const OP_SESSION_INFO_RESP: u8 = 0x8f;
pub const OP_PROGRAM_RUN_REQ: u8 = 0x1b;
pub const OP_PROGRAM_RUN_RESP: u8 = 0x9b;
const OP_HEARTBEAT: u8 = 0x81;
const OP_ERROR: u8 = 0x80;
const MAX_FRAME_BYTES: usize = 4 * 1024 * 1024 + 128 * 1024 * 1024;
const MAX_SOCKET_PATH_BYTES: usize = if cfg!(windows) { 107 } else { 100 };

fn invalid() -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, "invalid baku.bin-rpc/1 frame")
}

fn check(ok: bool) -> io::Result<()> {
    if ok { Ok(()) } else { Err(invalid()) }
}

struct Encoder {
    bytes: Vec<u8>,
}

impl Encoder {
    fn new() -> Self {
        Self { bytes: Vec::new() }
    }

    fn put_u8(&mut self, value: u8) {
        self.bytes.push(value);
    }

    fn put_bool(&mut self, value: bool) {
        self.put_u8(u8::from(value));
    }

    fn put_u32(&mut self, value: u32) {
        self.bytes.extend_from_slice(&value.to_le_bytes());
    }

    fn put_str(&mut self, value: &str) -> io::Result<()> {
        let len = u32::try_from(value.len()).map_err(|_| invalid())?;
        self.put_u32(len);
        self.bytes.extend_from_slice(value.as_bytes());
        check(self.bytes.len() <= MAX_FRAME_BYTES)
    }

    fn put_opt_str(&mut self, value: &Option<String>) -> io::Result<()> {
        match value {
            Some(text) => {
                self.put_bool(true);
                self.put_str(text)
            }
            None => {
                self.put_bool(false);
                Ok(())
            }
        }
    }
}

struct Decoder<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> Decoder<'a> {
    fn left(&self) -> usize {
        self.bytes.len() - self.pos
    }

    fn take(&mut self, n: usize) -> io::Result<&'a [u8]> {
        if n > self.left() {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "unexpected end of baku.bin-rpc/1 frame",
            ));
        }
        let start = self.pos;
        self.pos += n;
        Ok(&self.bytes[start..self.pos])
    }

    fn get_u8(&mut self) -> io::Result<u8> {
        Ok(self.take(1)?[0])
    }

    fn get_bool(&mut self) -> io::Result<bool> {
        match self.get_u8()? {
            0 => Ok(false),
            1 => Ok(true),
            _ => Err(invalid()),
        }
    }

    fn get_u32(&mut self) -> io::Result<u32> {
        let bytes: [u8; 4] = self.take(4)?.try_into().map_err(|_| invalid())?;
        Ok(u32::from_le_bytes(bytes))
    }

    fn get_u64(&mut self) -> io::Result<u64> {
        let bytes: [u8; 8] = self.take(8)?.try_into().map_err(|_| invalid())?;
        Ok(u64::from_le_bytes(bytes))
    }

    fn get_f64(&mut self) -> io::Result<f64> {
        let bytes: [u8; 8] = self.take(8)?.try_into().map_err(|_| invalid())?;
        let value = f64::from_le_bytes(bytes);
        check(value.is_finite())?;
        Ok(value)
    }

    fn get_str(&mut self) -> io::Result<String> {
        let len = self.get_u32()? as usize;
        check(len <= self.left())?;
        String::from_utf8(self.take(len)?.to_vec()).map_err(|_| invalid())
    }

    fn get_opt_str(&mut self) -> io::Result<Option<String>> {
        if self.get_bool()? {
            Ok(Some(self.get_str()?))
        } else {
            Ok(None)
        }
    }

}

#[derive(Debug, Clone, PartialEq)]
pub struct ProgramArg {
    pub key: String,
    pub value: String,
}

#[derive(Debug, Clone, PartialEq)]
pub enum Call {
    SessionInfo {
        session: String,
        want_digest: bool,
        camera: Option<String>,
    },
    ProgramRun {
        session: String,
        mode: u8,
        program: String,
        cwd: String,
        inputs: Vec<String>,
        args: Vec<ProgramArg>,
        denoise: bool,
        include_qa: bool,
    },
}

impl Call {
    fn op(&self) -> u8 {
        match self {
            Self::SessionInfo { .. } => OP_SESSION_INFO_REQ,
            Self::ProgramRun { .. } => OP_PROGRAM_RUN_REQ,
        }
    }

    fn session(&self) -> &str {
        match self {
            Self::SessionInfo { session, .. } | Self::ProgramRun { session, .. } => session,
        }
    }

    fn valid(&self) -> bool {
        let session = self.session();
        if session.is_empty() || session.contains('\0') {
            return false;
        }
        match self {
            Self::SessionInfo { camera, .. } => camera
                .as_ref()
                .is_none_or(|c| !c.is_empty() && !c.contains('\0')),
            Self::ProgramRun {
                mode,
                program,
                cwd,
                inputs,
                args,
                ..
            } => {
                let ok_program = if *mode == 1 {
                    !program.is_empty() && !program.contains('\0')
                } else {
                    !program.trim().is_empty() && !program.contains('\0')
                };
                *mode <= 2
                    && ok_program
                    && !cwd.contains('\0')
                    && inputs.iter().all(|s| !s.is_empty() && !s.contains('\0'))
                    && args.iter().all(|a| {
                        !a.key.is_empty() && !a.key.contains('\0') && !a.value.contains('\0')
                    })
            }
        }
    }

    fn encode(&self, out: &mut Encoder) -> io::Result<()> {
        match self {
            Self::SessionInfo {
                session,
                want_digest,
                camera,
            } => {
                out.put_str(session)?;
                out.put_bool(*want_digest);
                out.put_opt_str(camera)
            }
            Self::ProgramRun {
                session,
                mode,
                program,
                cwd,
                inputs,
                args,
                denoise,
                include_qa,
            } => {
                out.put_str(session)?;
                out.put_u8(*mode);
                out.put_str(program)?;
                out.put_str(cwd)?;
                out.put_u32(u32::try_from(inputs.len()).map_err(|_| invalid())?);
                for input in inputs {
                    out.put_str(input)?;
                }
                out.put_u32(u32::try_from(args.len()).map_err(|_| invalid())?);
                for arg in args {
                    out.put_str(&arg.key)?;
                    out.put_str(&arg.value)?;
                }
                out.put_bool(*denoise);
                out.put_bool(*include_qa);
                Ok(())
            }
        }
    }

    pub fn request(
        &self,
        id: u32,
        token: Option<&str>,
        peer: Option<&str>,
    ) -> io::Result<Vec<u8>> {
        check(self.valid() && !(token.is_some() && peer.is_some()))?;
        let mut body = Encoder::new();
        if let Some(secret) = token.or(peer) {
            body.put_str(secret)?;
        }
        self.encode(&mut body)?;
        check(body.bytes.len() <= MAX_FRAME_BYTES)?;
        let flags = u8::from(token.is_some()) | (u8::from(peer.is_some()) << 1);
        let mut bytes = Vec::with_capacity(16 + body.bytes.len());
        bytes.extend_from_slice(b"BKU1");
        bytes.push(self.op());
        bytes.push(flags);
        bytes.push(0);
        bytes.push(0);
        bytes.extend_from_slice(&id.to_le_bytes());
        bytes.extend_from_slice(&(body.bytes.len() as u32).to_le_bytes());
        bytes.extend_from_slice(&body.bytes);
        Ok(bytes)
    }
}

#[derive(Debug, Clone, PartialEq)]
pub enum Response {
    Error {
        code: String,
        message: String,
        fix_hint: String,
    },
    Heartbeat {},
    SessionInfo {
        session_id: String,
        pid: u32,
        producer_generation: u64,
        scene: String,
        filepath: String,
        dirty: bool,
        sequence_digest: Option<String>,
    },
    ProgramRun {
        cache_hit: bool,
        compile_ms: f64,
        dlopen_exec_ms: f64,
        sync_ms: f64,
        flush_ms: f64,
        worker_render_ms: f64,
        worker_pid: u32,
        artifact_hash: String,
    },
}

fn decode_frame(
    bytes: &[u8],
    expected_op: Option<u8>,
    expected_id: Option<u32>,
) -> Result<Response, String> {
    if bytes.len() < 12 {
        return Err(format!("response too short: {} bytes", bytes.len()));
    }
    if bytes[0] == b'{' {
        return Err("response starts with '{' (JSON is forbidden)".to_string());
    }
    if let Some(op) = expected_op
        && bytes[0] != op
    {
        return Err(format!(
            "expected response opcode 0x{op:02x}, got 0x{:02x}",
            bytes[0]
        ));
    }
    if bytes[1] != 0 || bytes[2] != 0 || bytes[3] != 0 {
        return Err("non-zero response envelope flags or reserved bytes".to_string());
    }
    let id = u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]);
    if let Some(expected) = expected_id
        && id != expected
    {
        return Err(format!("response id {id} does not match request id {expected}"));
    }
    let body_len = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]) as usize;
    if 12 + body_len != bytes.len() {
        return Err(format!(
            "response body_len {body_len} + 12 != {} bytes",
            bytes.len()
        ));
    }
    let mut d = Decoder {
        bytes: &bytes[12..],
        pos: 0,
    };
    let response = match bytes[0] {
        OP_ERROR => Response::Error {
            code: d.get_str().map_err(|e| e.to_string())?,
            message: d.get_str().map_err(|e| e.to_string())?,
            fix_hint: d.get_str().map_err(|e| e.to_string())?,
        },
        OP_HEARTBEAT => Response::Heartbeat {},
        OP_SESSION_INFO_RESP => Response::SessionInfo {
            session_id: d.get_str().map_err(|e| e.to_string())?,
            pid: d.get_u32().map_err(|e| e.to_string())?,
            producer_generation: d.get_u64().map_err(|e| e.to_string())?,
            scene: d.get_str().map_err(|e| e.to_string())?,
            filepath: d.get_str().map_err(|e| e.to_string())?,
            dirty: d.get_bool().map_err(|e| e.to_string())?,
            sequence_digest: d.get_opt_str().map_err(|e| e.to_string())?,
        },
        OP_PROGRAM_RUN_RESP => Response::ProgramRun {
            cache_hit: d.get_bool().map_err(|e| e.to_string())?,
            compile_ms: d.get_f64().map_err(|e| e.to_string())?,
            dlopen_exec_ms: d.get_f64().map_err(|e| e.to_string())?,
            sync_ms: d.get_f64().map_err(|e| e.to_string())?,
            flush_ms: d.get_f64().map_err(|e| e.to_string())?,
            worker_render_ms: d.get_f64().map_err(|e| e.to_string())?,
            worker_pid: d.get_u32().map_err(|e| e.to_string())?,
            artifact_hash: d.get_str().map_err(|e| e.to_string())?,
        },
        other => return Err(format!("unsupported BKU1 response opcode 0x{other:02x}")),
    };
    if d.left() != 0 {
        return Err(format!("trailing {} bytes in BKU1 response", d.left()));
    }
    Ok(response)
}

pub struct RawExchange {
    pub req_bytes: Vec<u8>,
    pub resp_bytes: Vec<u8>,
    pub response: Response,
}

/// Start a live `ba-daemon` session inside `runtime_dir` (GPU-free) and return
/// a guard that stops it on drop.
pub struct LiveDaemon {
    child: Child,
    runtime_dir: PathBuf,
    name: String,
    stopped: bool,
}

fn random_token() -> String {
    static SEQ: AtomicU64 = AtomicU64::new(0);
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos() as u64)
        .unwrap_or(0);
    let seq = SEQ.fetch_add(1, Ordering::Relaxed);
    let mut state = nanos
        ^ (u64::from(std::process::id()) << 32)
        ^ seq.wrapping_mul(0x9e37_79b9_7f4a_7c15);
    let mut out = String::with_capacity(32);
    for _ in 0..32 {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        let nibble = (state & 0xf) as u8;
        let ch = if nibble < 10 {
            b'0' + nibble
        } else {
            b'a' + nibble - 10
        };
        out.push(char::from(ch));
    }
    out
}

fn fnv1a64(bytes: &[u8]) -> u64 {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for byte in bytes {
        hash ^= u64::from(*byte);
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    hash
}

fn socket_path_for(root: &Path, session: &str) -> PathBuf {
    let candidate = root.join("sockets").join(format!("{session}.sock"));
    if candidate.as_os_str().as_encoded_bytes().len() <= MAX_SOCKET_PATH_BYTES {
        return candidate;
    }
    let mut key = Vec::new();
    key.extend_from_slice(root.as_os_str().as_encoded_bytes());
    key.push(0);
    key.extend_from_slice(session.as_bytes());
    root.join("s")
        .join(format!("{:016x}.sock", fnv1a64(&key)))
}

fn valid_session_id(session: &str) -> bool {
    if session.is_empty() || session.len() > 64 {
        return false;
    }
    let mut chars = session.chars();
    let first = chars.next().is_some_and(|c| c.is_ascii_alphanumeric());
    first
        && chars.all(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '-'))
}

impl LiveDaemon {
    pub fn start(runtime_dir: &Path, daemon_bin: &Path, session: &str) -> Result<Self, String> {
        if !valid_session_id(session) {
            return Err(format!("invalid session id {session:?}"));
        }
        let sessions = runtime_dir.join("sessions");
        let sockets = runtime_dir.join("sockets");
        let logs = runtime_dir.join("logs");
        let locks = runtime_dir.join("locks");
        let cache = runtime_dir.join("shader-cache");
        for dir in [
            runtime_dir,
            &sessions,
            &sockets,
            &logs,
            &locks,
            &cache,
        ] {
            fs::create_dir_all(dir).map_err(|e| format!("create {}: {e}", dir.display()))?;
        }
        let socket_path = socket_path_for(runtime_dir, session);
        if let Some(parent) = socket_path.parent() {
            fs::create_dir_all(parent)
                .map_err(|e| format!("create {}: {e}", parent.display()))?;
        }
        if socket_path.exists() {
            let _ = fs::remove_file(&socket_path);
        }
        let token = random_token();
        let log_file = logs.join(format!("{session}.log"));
        let mut command = Command::new(daemon_bin);
        command
            .arg("--socket")
            .arg(&socket_path)
            .arg("--session")
            .arg(session)
            .arg("--idle-shutdown")
            .arg("60")
            .env("BAKU_TOKEN", &token)
            .env("BAKU_RUNTIME_DIR", runtime_dir)
            .env("BAKU_SESSION", session)
            .env("BAKU_IDLE_SHUTDOWN_SECS", "60")
            .env("BAKU_CACHE_DIR", &cache)
            .env("BAKU_GPU", "0")
            .env("BA_OFFLINE", "1")
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::null());
        let mut child = command
            .spawn()
            .map_err(|e| format!("spawn {}: {e}", daemon_bin.display()))?;
        let stdout = child
            .stdout
            .take()
            .ok_or_else(|| format!("ba-daemon session {session:?} stdout unavailable"))?;
        let (tx, rx) = mpsc::channel::<bool>();
        std::thread::spawn(move || {
            let mut reader = BufReader::new(stdout);
            let mut sent = false;
            loop {
                let mut line = String::new();
                match reader.read_line(&mut line) {
                    Ok(0) | Err(_) => break,
                    Ok(_) => {
                        if line.starts_with("READY") {
                            sent = true;
                            let _ = tx.send(true);
                        }
                    }
                }
            }
            if !sent {
                let _ = tx.send(false);
            }
        });
        match rx.recv_timeout(Duration::from_secs(30)) {
            Ok(true) => {}
            Ok(false) => {
                let _ = child.kill();
                let _ = child.wait();
                return Err(format!("ba-daemon session {session:?} did not report READY"));
            }
            Err(_) => {
                let _ = child.kill();
                let _ = child.wait();
                return Err(format!(
                    "timed out waiting for ba-daemon session {session:?} READY"
                ));
            }
        }
        let started_at = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs_f64())
            .unwrap_or(0.0);
        let record = serde_json::json!({
            "session_id": session,
            "socket_path": socket_path,
            "token": token,
            "started_at": started_at,
            "log_file": log_file,
            "protocol": 0u32,
        });
        let payload = serde_json::to_vec(&record)
            .map_err(|e| format!("serialize session record: {e}"))?;
        let rec_path = sessions.join(format!("{session}.json"));
        fs::write(&rec_path, payload)
            .map_err(|e| format!("write {}: {e}", rec_path.display()))?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let _ = fs::set_permissions(&rec_path, fs::Permissions::from_mode(0o600));
        }
        Ok(Self {
            child,
            runtime_dir: runtime_dir.to_path_buf(),
            name: session.to_string(),
            stopped: false,
        })
    }

    fn stop_inner(&mut self) -> Result<(), String> {
        if self.stopped {
            return Ok(());
        }
        self.stopped = true;
        let _ = self.child.kill();
        let waited = self
            .child
            .wait()
            .map(|_| ())
            .map_err(|e| format!("wait ba-daemon session {:?}: {e}", self.name));
        let sessions = self.runtime_dir.join("sessions");
        let _ = fs::remove_file(sessions.join(format!("{}.json", self.name)));
        let _ = fs::remove_file(sessions.join(format!("{}.lock", self.name)));
        let _ = fs::remove_file(socket_path_for(&self.runtime_dir, &self.name));
        waited
    }

    pub fn stop(mut self) -> Result<(), String> {
        self.stop_inner()
    }
}

impl Drop for LiveDaemon {
    fn drop(&mut self) {
        let _ = self.stop_inner();
    }
}

fn observe_socket(runtime_dir: &Path, session: &str) -> Result<(Stream, String), String> {
    let rec_path = runtime_dir.join("sessions").join(format!("{session}.json"));
    let raw = fs::read_to_string(&rec_path)
        .map_err(|e| format!("read session record {}: {e}", rec_path.display()))?;
    let doc: serde_json::Value =
        serde_json::from_str(&raw).map_err(|e| format!("parse session record: {e}"))?;
    let socket_path = doc
        .get("socket_path")
        .and_then(serde_json::Value::as_str)
        .ok_or_else(|| "session record missing socket_path".to_string())?;
    let token = doc
        .get("token")
        .and_then(serde_json::Value::as_str)
        .ok_or_else(|| "session record missing token".to_string())?;
    let stream = Stream::connect(socket_path)
        .map_err(|e| format!("connect {socket_path}: {e}"))?;
    stream
        .set_read_timeout(Some(Duration::from_secs(35)))
        .map_err(|e| format!("set read timeout: {e}"))?;
    stream
        .set_write_timeout(Some(Duration::from_secs(5)))
        .map_err(|e| format!("set write timeout: {e}"))?;
    Ok((stream, token.to_owned()))
}

/// Send one `BKU1` call over the live session socket, skipping heartbeats, and
/// return the exact raw request bytes (with `BKU1` preface), raw response
/// envelope+payload bytes, and decoded `Response`.
pub fn call_raw(
    runtime_dir: &Path,
    session: &str,
    id: u32,
    call: &Call,
) -> Result<RawExchange, String> {
    let (mut sock, token) = observe_socket(runtime_dir, session)
        .map_err(|e| format!("connect BKU1 socket for {session:?}: {e}"))?;
    let req_bytes = call
        .request(id, Some(&token), None)
        .map_err(|e| format!("encode BKU1 request: {e}"))?;
    sock.write_all(&req_bytes)
        .and_then(|_| sock.flush())
        .map_err(|e| format!("write BKU1 request: {e}"))?;

    let mut reader = BufReader::new(sock);
    loop {
        let mut hdr = [0u8; 12];
        reader
            .read_exact(&mut hdr)
            .map_err(|e| format!("read BKU1 response header: {e}"))?;
        let op = hdr[0];
        let len = u32::from_le_bytes([hdr[8], hdr[9], hdr[10], hdr[11]]) as usize;
        let mut body = vec![0u8; len];
        reader
            .read_exact(&mut body)
            .map_err(|e| format!("read BKU1 response body ({len} bytes): {e}"))?;
        if op == OP_HEARTBEAT {
            continue;
        }
        let mut resp_bytes = Vec::with_capacity(12 + len);
        resp_bytes.extend_from_slice(&hdr);
        resp_bytes.extend_from_slice(&body);
        let response = decode_frame(&resp_bytes, None, Some(id))
            .map_err(|e| format!("decode BKU1 response op=0x{op:02x}: {e}"))?;
        return Ok(RawExchange {
            req_bytes,
            resp_bytes,
            response,
        });
    }
}

pub fn session_info_call(session: &str, want_digest: bool) -> Call {
    Call::SessionInfo {
        session: session.to_string(),
        want_digest,
        camera: None,
    }
}

pub fn program_run_path_call(
    session: &str,
    script: &Path,
    cwd: &Path,
    args: &[(&str, &str)],
) -> Call {
    Call::ProgramRun {
        session: session.to_string(),
        mode: 0,
        program: script.to_string_lossy().into_owned(),
        cwd: cwd.to_string_lossy().into_owned(),
        inputs: Vec::new(),
        args: args
            .iter()
            .map(|(k, v)| ProgramArg {
                key: (*k).to_string(),
                value: (*v).to_string(),
            })
            .collect(),
        denoise: false,
        include_qa: false,
    }
}

pub fn program_run_code_call(session: &str, code: &str, cwd: &Path) -> Call {
    Call::ProgramRun {
        session: session.to_string(),
        mode: 1,
        program: code.to_string(),
        cwd: cwd.to_string_lossy().into_owned(),
        inputs: Vec::new(),
        args: Vec::new(),
        denoise: false,
        include_qa: false,
    }
}

/// Validate a captured `BKU1` request frame (`BKU1` preface + 12-byte LE envelope + body).
pub fn validate_request_bytes(bytes: &[u8], expected_op: u8) -> Result<(), String> {
    if bytes.len() < 16 {
        return Err(format!("request too short: {} bytes", bytes.len()));
    }
    if bytes[0] == b'{' {
        return Err("request starts with '{' (JSON is forbidden)".to_string());
    }
    if &bytes[0..4] != b"BKU1" {
        return Err(format!("expected BKU1 preface, got {:?}", &bytes[0..4]));
    }
    if bytes[4] != expected_op {
        return Err(format!(
            "expected opcode 0x{expected_op:02x}, got 0x{:02x}",
            bytes[4]
        ));
    }
    if bytes[6..8] != [0, 0] {
        return Err("non-zero reserved envelope bytes".to_string());
    }
    let body_len = u32::from_le_bytes([bytes[12], bytes[13], bytes[14], bytes[15]]) as usize;
    if 16 + body_len != bytes.len() {
        return Err(format!(
            "envelope body_len {body_len} + 16 != {} bytes",
            bytes.len()
        ));
    }
    Ok(())
}

/// Decode and validate a captured `BKU1` response frame (12-byte LE envelope + body).
pub fn decode_response_bytes(bytes: &[u8], expected_op: u8) -> Result<Response, String> {
    if bytes.len() < 12 {
        return Err(format!("response too short: {} bytes", bytes.len()));
    }
    if bytes[0] == b'{' {
        return Err("response starts with '{' (JSON is forbidden)".to_string());
    }
    if bytes[0] != expected_op {
        return Err(format!(
            "expected response opcode 0x{expected_op:02x}, got 0x{:02x}",
            bytes[0]
        ));
    }
    let id = u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]);
    decode_frame(bytes, Some(expected_op), Some(id))
}

pub fn is_hex_64(s: &str) -> bool {
    s.len() == 64 && s.bytes().all(|b| b.is_ascii_hexdigit())
}
