//! Pure-binary `BKU1` (`baku.bin-rpc/1`) helpers for the `bku1-program-run`
//! eval task and oracle. Zero JSON on the wire.

use ba_supervisor::{DaemonLauncher, SessionManager};
use ba_ui_rpc::binary::{Call, Frame, ProgramArg, Response};
use std::io::{BufReader, Cursor, Read, Write};
use std::path::Path;

pub const OP_SESSION_INFO_REQ: u8 = 0x0f;
pub const OP_SESSION_INFO_RESP: u8 = 0x8f;
pub const OP_PROGRAM_RUN_REQ: u8 = 0x1b;
pub const OP_PROGRAM_RUN_RESP: u8 = 0x9b;
const OP_HEARTBEAT: u8 = 0x81;

pub struct RawExchange {
    pub req_bytes: Vec<u8>,
    pub resp_bytes: Vec<u8>,
    pub response: Response,
}

/// Start a live `ba-daemon` session inside `runtime_dir` (GPU-free) and return
/// a guard that stops it on drop.
pub struct LiveDaemon {
    manager: SessionManager,
    name: String,
    stopped: bool,
}

impl LiveDaemon {
    pub fn start(runtime_dir: &Path, daemon_bin: &Path, session: &str) -> Result<Self, String> {
        let mut manager = SessionManager::new(Some(runtime_dir.to_path_buf()), Default::default());
        manager.set_init_gpu(false);
        manager.set_idle_shutdown_secs(60);
        let launcher = DaemonLauncher::new(daemon_bin)
            .env("BA_OFFLINE", "1")
            .env("BAKU_GPU", "0");
        manager.set_daemon_launcher(launcher);
        manager
            .ensure_running(session)
            .map_err(|e| format!("start ba-daemon session {session:?}: {e}"))?;
        Ok(Self {
            manager,
            name: session.to_string(),
            stopped: false,
        })
    }

    pub fn stop(mut self) -> Result<(), String> {
        self.stopped = true;
        self.manager
            .stop(&self.name)
            .map(|_| ())
            .map_err(|e| format!("stop ba-daemon session {:?}: {e}", self.name))
    }
}

impl Drop for LiveDaemon {
    fn drop(&mut self) {
        if !self.stopped {
            let _ = self.manager.stop(&self.name);
        }
    }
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
    let (mut sock, token) = ba_supervisor::session::observe_socket(runtime_dir, session)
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
        let frame = Frame::read(&mut Cursor::new(&resp_bytes), id)
            .map_err(|e| format!("decode BKU1 response op=0x{op:02x}: {e}"))?;
        return Ok(RawExchange {
            req_bytes,
            resp_bytes,
            response: frame.response,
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
    let body_len = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]) as usize;
    if 12 + body_len != bytes.len() {
        return Err(format!(
            "response body_len {body_len} + 12 != {} bytes",
            bytes.len()
        ));
    }
    let frame = Frame::read(&mut Cursor::new(bytes), id)
        .map_err(|e| format!("decode BKU1 response: {e}"))?;
    Ok(frame.response)
}

pub fn is_hex_64(s: &str) -> bool {
    s.len() == 64 && s.bytes().all(|b| b.is_ascii_hexdigit())
}
