//! Independent wire-protocol clients for Baku's external socket and stdio surfaces:
//! 1. v6 length-prefixed JSON daemon RPC (`Client`, `read_frame`, `write_frame`, `ErrorCode`).
//! 2. `baku.bin-rpc/1` (`BKU1`) packed little-endian binary RPC (`Bku1Client`, `Bku1Writer`, `Bku1Reader`).
//! 3. MCP stdio newline-delimited JSON-RPC 2.0 (`McpClient`).
//!
//! Zero internal Baku crate dependencies.

use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::io::{self, BufRead, BufReader, Read, Write};
#[cfg(unix)]
use std::os::unix::net::UnixStream;
use std::path::Path;
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::mpsc::{self, Receiver};
use std::thread;
use std::time::Duration;
use tear_host::Failure;

/// Daemon JSON RPC wire version.
pub const PROTOCOL_VERSION: u32 = 6;
/// Maximum v6 JSON frame payload size (32 MiB).
pub const MAX_FRAME_BYTES: usize = 32 * 1024 * 1024;
/// Default socket read timeout (matches `SILENCE_LIMIT` with headroom).
pub const DEFAULT_TIMEOUT: Duration = Duration::from_secs(60);

/// CLI exit codes matching Baku's external contract.
pub const EXIT_OK: i32 = 0;
pub const EXIT_FAILURE: i32 = 1;
pub const EXIT_USAGE: i32 = 2;
pub const EXIT_NOT_FOUND: i32 = 3;
pub const EXIT_STATE: i32 = 5;
pub const EXIT_CHECK_FAILED: i32 = 6;

/// Stable wire error codes returned by `ba-daemon`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum ErrorCode {
    AuthError,
    ParseError,
    UnknownCommand,
    ValidationError,
    NotFound,
    InvalidState,
    DriverUnsafe,
    BlenderError,
    JobCancelled,
    SessionStopping,
    SessionCapacity,
    Timeout,
    ScriptError,
    InternalError,
}

impl ErrorCode {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::AuthError => "AUTH_ERROR",
            Self::ParseError => "PARSE_ERROR",
            Self::UnknownCommand => "UNKNOWN_COMMAND",
            Self::ValidationError => "VALIDATION_ERROR",
            Self::NotFound => "NOT_FOUND",
            Self::InvalidState => "INVALID_STATE",
            Self::DriverUnsafe => "DRIVER_UNSAFE",
            Self::BlenderError => "BLENDER_ERROR",
            Self::JobCancelled => "JOB_CANCELLED",
            Self::SessionStopping => "SESSION_STOPPING",
            Self::SessionCapacity => "SESSION_CAPACITY",
            Self::Timeout => "TIMEOUT",
            Self::ScriptError => "SCRIPT_ERROR",
            Self::InternalError => "INTERNAL_ERROR",
        }
    }

    #[must_use]
    pub const fn exit_code(self) -> i32 {
        match self {
            Self::ParseError | Self::ValidationError | Self::UnknownCommand | Self::AuthError => {
                EXIT_USAGE
            }
            Self::NotFound => EXIT_NOT_FOUND,
            Self::InvalidState
            | Self::DriverUnsafe
            | Self::JobCancelled
            | Self::SessionStopping => EXIT_STATE,
            Self::SessionCapacity
            | Self::BlenderError
            | Self::Timeout
            | Self::ScriptError
            | Self::InternalError => EXIT_FAILURE,
        }
    }
}

impl std::fmt::Display for ErrorCode {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Wire error body returned when `ok == false`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ErrorBody {
    pub code: ErrorCode,
    pub message: String,
    #[serde(default)]
    pub fix_hint: Option<String>,
    #[serde(default)]
    pub details: Option<Value>,
}

/// Write one 4-byte big-endian length-prefixed JSON frame.
pub fn write_frame<W: Write, T: Serialize>(w: &mut W, msg: &T) -> io::Result<()> {
    let payload = serde_json::to_vec(msg)
        .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e.to_string()))?;
    if payload.is_empty() || payload.len() > MAX_FRAME_BYTES {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("invalid frame length {}", payload.len()),
        ));
    }
    w.write_all(&(payload.len() as u32).to_be_bytes())?;
    w.write_all(&payload)?;
    w.flush()
}

/// Read one 4-byte big-endian length-prefixed JSON frame (`Ok(None)` on clean EOF).
pub fn read_frame<R: Read>(r: &mut R) -> io::Result<Option<Value>> {
    let mut len_buf = [0u8; 4];
    let mut got = 0usize;
    while got < 4 {
        match r.read(&mut len_buf[got..]) {
            Ok(0) if got == 0 => return Ok(None),
            Ok(0) => {
                return Err(io::Error::new(
                    io::ErrorKind::UnexpectedEof,
                    format!("truncated frame prefix ({got}/4)"),
                ));
            }
            Ok(n) => got += n,
            Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(e),
        }
    }
    let declared = u32::from_be_bytes(len_buf) as usize;
    if declared == 0 || declared > MAX_FRAME_BYTES {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("invalid declared frame length {declared}"),
        ));
    }
    let mut buf = vec![0u8; declared];
    r.read_exact(&mut buf)?;
    let val = serde_json::from_slice(&buf)
        .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e.to_string()))?;
    Ok(Some(val))
}

/// One v6 RPC reply, already checked for **M-ALL-2** on errors.
#[derive(Debug, Clone)]
pub struct Reply {
    pub cmd: String,
    pub params: Value,
    pub id: String,
    pub result: Value,
    pub error: Option<ErrorBody>,
    pub raw: Value,
}

impl Reply {
    #[must_use]
    pub fn is_ok(&self) -> bool {
        self.error.is_none()
    }

    #[must_use]
    pub fn code(&self) -> Option<ErrorCode> {
        self.error.as_ref().map(|e| e.code)
    }

    pub fn expect_ok(self, prop: &str) -> std::result::Result<Value, Failure> {
        match self.error {
            None => Ok(self.result),
            Some(e) => Err(Failure::assert(
                format!("{prop}@{}", self.cmd),
                format!(
                    "{} failed with {}: {} (params {})",
                    self.cmd, e.code, e.message, self.params
                ),
            )),
        }
    }

    pub fn ok(self) -> std::result::Result<Value, Failure> {
        self.expect_ok("unexpected-error")
    }

    pub fn expect_err(
        self,
        prop: &str,
        code: ErrorCode,
    ) -> std::result::Result<ErrorBody, Failure> {
        match self.error {
            Some(e) if e.code == code => Ok(e),
            Some(e) => Err(Failure::mismatch(
                format!("{prop}@{}", self.cmd),
                code.as_str(),
                format!("{}: {}", e.code, e.message),
            )),
            None => Err(Failure::mismatch(
                format!("{prop}@{}", self.cmd),
                code.as_str(),
                format!("ok: {}", self.result),
            )),
        }
    }
}

/// Check **M-ALL-2** on a wire error object: known `ErrorCode`, non-empty
/// `message` and `fix_hint`, never `INTERNAL_ERROR`, and `VALIDATION_ERROR`
/// names `params` or one of the offending request keys.
pub fn check_error(
    cmd: &str,
    params: &Value,
    err: &Value,
) -> std::result::Result<ErrorBody, Failure> {
    if !err.is_object() {
        return Err(Failure::assert(
            "M-ALL-2@shape",
            format!("{cmd}: error is not a JSON object: {err}"),
        ));
    }
    let code_raw = err.get("code").cloned().unwrap_or(Value::Null);
    let code: ErrorCode = serde_json::from_value(code_raw.clone()).map_err(|_| {
        Failure::assert(
            "M-ALL-2@code",
            format!("{cmd}: unknown error code {code_raw} in {err}"),
        )
    })?;
    let message = err.get("message").and_then(Value::as_str).unwrap_or("");
    if message.trim().is_empty() {
        return Err(Failure::assert(
            "M-ALL-2@message",
            format!("{cmd}: empty error message in {err}"),
        ));
    }
    let hint = err.get("fix_hint").and_then(Value::as_str).unwrap_or("");
    if hint.trim().is_empty() {
        return Err(Failure::assert(
            "M-ALL-2@fix_hint",
            format!("{cmd}: missing fix_hint on wire in {err}"),
        ));
    }
    if code == ErrorCode::InternalError {
        return Err(Failure::assert(
            "M-ALL-2@internal",
            format!("{cmd}: INTERNAL_ERROR: {message} (params {params})"),
        ));
    }
    if code == ErrorCode::ValidationError {
        let text = format!(
            "{message} {}",
            err.get("details").cloned().unwrap_or(Value::Null)
        );
        let names_key = params
            .as_object()
            .is_some_and(|o| o.keys().any(|k| text.contains(k.as_str())));
        if !text.contains("params") && !names_key {
            return Err(Failure::assert(
                "M-ALL-2@path",
                format!("{cmd}: VALIDATION_ERROR names no path: {err} (params {params})"),
            ));
        }
    }
    serde_json::from_value(err.clone())
        .map_err(|e| Failure::assert("M-ALL-2@shape", format!("{cmd}: {e}: {err}")))
}

/// Raw Unix-socket client speaking Baku's v6 length-prefixed JSON protocol.
#[cfg(unix)]
pub struct Client {
    stream: UnixStream,
    token: Option<String>,
    next_id: u64,
    /// Non-keepalive progress frames received before replies, in arrival order.
    pub progress: Vec<Value>,
}

#[cfg(unix)]
impl Client {
    pub fn connect(socket: &Path, token: Option<String>) -> std::result::Result<Self, Failure> {
        let stream = UnixStream::connect(socket).map_err(|e| {
            Failure::assert(
                "M-ALL-1@connect",
                format!("connect {}: {e}", socket.display()),
            )
        })?;
        stream
            .set_read_timeout(Some(DEFAULT_TIMEOUT))
            .map_err(|e| Failure::assert("M-ALL-1@connect", e.to_string()))?;
        stream
            .set_write_timeout(Some(DEFAULT_TIMEOUT))
            .map_err(|e| Failure::assert("M-ALL-1@connect", e.to_string()))?;
        Ok(Self {
            stream,
            token,
            next_id: 0,
            progress: Vec::new(),
        })
    }

    pub fn set_timeout(&mut self, timeout: Duration) {
        let _ = self.stream.set_read_timeout(Some(timeout));
        let _ = self.stream.set_write_timeout(Some(timeout));
    }

    /// Access the underlying stream for low-level framing/fragmentation tests.
    pub fn stream_mut(&mut self) -> &mut UnixStream {
        &mut self.stream
    }

    /// Send an arbitrary JSON value as one frame and read the next non-keepalive frame.
    pub fn call_raw(&mut self, frame: &Value) -> io::Result<Option<Value>> {
        write_frame(&mut self.stream, frame)?;
        loop {
            let Some(resp) = read_frame(&mut self.stream)? else {
                return Ok(None);
            };
            if resp.get("keepalive").is_some() && resp.get("ok").is_none() {
                continue;
            }
            return Ok(Some(resp));
        }
    }

    /// Send one v6 request and read its matching reply (checking M-ALL-1 and M-ALL-2).
    pub fn call(&mut self, cmd: &str, params: Value) -> std::result::Result<Reply, Failure> {
        self.call_with_protocol(cmd, params, PROTOCOL_VERSION)
    }

    /// Send one request with an explicit `protocol` version.
    pub fn call_with_protocol(
        &mut self,
        cmd: &str,
        params: Value,
        protocol: u32,
    ) -> std::result::Result<Reply, Failure> {
        self.next_id += 1;
        let id = format!("bb{}", self.next_id);
        let req = json!({
            "id": id,
            "cmd": cmd,
            "params": params,
            "token": self.token,
            "protocol": protocol,
        });
        write_frame(&mut self.stream, &req)
            .map_err(|e| Failure::assert("M-ALL-1@send", format!("{cmd}: {e}")))?;
        loop {
            let frame = read_frame(&mut self.stream)
                .map_err(|e| Failure::assert("M-ALL-1@reply", format!("{cmd}: {e}")))?;
            let Some(frame) = frame else {
                return Err(Failure::assert(
                    "M-ALL-1@reply",
                    format!("{cmd}: daemon closed connection without replying"),
                ));
            };
            let Some(ok) = frame.get("ok") else {
                if frame.get("keepalive").is_none() {
                    self.progress.push(frame);
                }
                continue;
            };
            if frame.get("id").and_then(Value::as_str) != Some(id.as_str()) {
                return Err(Failure::mismatch(
                    "reply-shape@id",
                    json!(id),
                    frame.get("id").cloned().unwrap_or(Value::Null),
                ));
            }
            return match ok.as_bool() {
                Some(true) => {
                    let result = frame.get("result").cloned().ok_or_else(|| {
                        Failure::assert(
                            "reply-shape@result",
                            format!("{cmd}: ok reply missing result: {frame}"),
                        )
                    })?;
                    Ok(Reply {
                        cmd: cmd.into(),
                        params,
                        id,
                        result,
                        error: None,
                        raw: frame,
                    })
                }
                Some(false) => {
                    let err = frame.get("error").ok_or_else(|| {
                        Failure::assert(
                            "M-ALL-2@error",
                            format!("{cmd}: failed reply missing error: {frame}"),
                        )
                    })?;
                    let body = check_error(cmd, &params, err)?;
                    Ok(Reply {
                        cmd: cmd.into(),
                        params,
                        id,
                        result: Value::Null,
                        error: Some(body),
                        raw: frame,
                    })
                }
                None => Err(Failure::assert(
                    "reply-shape@ok",
                    format!("{cmd}: 'ok' is not a boolean: {frame}"),
                )),
            };
        }
    }

    pub fn ok(&mut self, cmd: &str, params: Value) -> std::result::Result<Value, Failure> {
        self.call(cmd, params)?.ok()
    }

    pub fn err(
        &mut self,
        prop: &str,
        cmd: &str,
        params: Value,
        code: ErrorCode,
    ) -> std::result::Result<ErrorBody, Failure> {
        self.call(cmd, params)?.expect_err(prop, code)
    }
}

// ---------------------------------------------------------------------------
// BKU1 (`baku.bin-rpc/1`) packed little-endian binary RPC
// ---------------------------------------------------------------------------

pub const BKU1_MAGIC: &[u8; 4] = b"BKU1";
pub const BKU1_FLAG_TOKEN: u8 = 1;
pub const BKU1_FLAG_PEER: u8 = 2;
pub const BKU1_OP_ERROR: u8 = 0x80;
pub const BKU1_OP_HEARTBEAT: u8 = 0x81;

/// One `BKU1` frame: `op:u8 flags:u8 reserved:u16 id:u32 body_bytes:u32 body`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Bku1Frame {
    pub op: u8,
    pub flags: u8,
    pub reserved: u16,
    pub id: u32,
    pub body: Vec<u8>,
}

impl Bku1Frame {
    #[must_use]
    pub fn encode(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(12 + self.body.len());
        out.push(self.op);
        out.push(self.flags);
        out.extend_from_slice(&self.reserved.to_le_bytes());
        out.extend_from_slice(&self.id.to_le_bytes());
        out.extend_from_slice(&(self.body.len() as u32).to_le_bytes());
        out.extend_from_slice(&self.body);
        out
    }

    pub fn read_from<R: Read>(r: &mut R) -> io::Result<Option<Self>> {
        let mut hdr = [0u8; 12];
        let mut got = 0usize;
        while got < 12 {
            match r.read(&mut hdr[got..]) {
                Ok(0) if got == 0 => return Ok(None),
                Ok(0) => {
                    return Err(io::Error::new(
                        io::ErrorKind::UnexpectedEof,
                        format!("truncated BKU1 header ({got}/12)"),
                    ));
                }
                Ok(n) => got += n,
                Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                Err(e) => return Err(e),
            }
        }
        let op = hdr[0];
        let flags = hdr[1];
        let reserved = u16::from_le_bytes([hdr[2], hdr[3]]);
        let id = u32::from_le_bytes([hdr[4], hdr[5], hdr[6], hdr[7]]);
        let len = u32::from_le_bytes([hdr[8], hdr[9], hdr[10], hdr[11]]) as usize;
        if len > 132 * 1024 * 1024 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("BKU1 body too large: {len}"),
            ));
        }
        let mut body = vec![0u8; len];
        r.read_exact(&mut body)?;
        Ok(Some(Self {
            op,
            flags,
            reserved,
            id,
            body,
        }))
    }
}

/// Packed little-endian writer for `BKU1` payloads.
#[derive(Default, Clone, Debug)]
pub struct Bku1Writer {
    pub buf: Vec<u8>,
}

impl Bku1Writer {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }
    pub fn u8(&mut self, v: u8) -> &mut Self {
        self.buf.push(v);
        self
    }
    pub fn bool(&mut self, v: bool) -> &mut Self {
        self.buf.push(u8::from(v));
        self
    }
    pub fn u16(&mut self, v: u16) -> &mut Self {
        self.buf.extend_from_slice(&v.to_le_bytes());
        self
    }
    pub fn u32(&mut self, v: u32) -> &mut Self {
        self.buf.extend_from_slice(&v.to_le_bytes());
        self
    }
    pub fn i32(&mut self, v: i32) -> &mut Self {
        self.buf.extend_from_slice(&v.to_le_bytes());
        self
    }
    pub fn u64(&mut self, v: u64) -> &mut Self {
        self.buf.extend_from_slice(&v.to_le_bytes());
        self
    }
    pub fn i64(&mut self, v: i64) -> &mut Self {
        self.buf.extend_from_slice(&v.to_le_bytes());
        self
    }
    pub fn f32(&mut self, v: f32) -> &mut Self {
        self.buf.extend_from_slice(&v.to_le_bytes());
        self
    }
    pub fn f64(&mut self, v: f64) -> &mut Self {
        self.buf.extend_from_slice(&v.to_le_bytes());
        self
    }
    pub fn str(&mut self, s: &str) -> &mut Self {
        self.u32(s.len() as u32);
        self.buf.extend_from_slice(s.as_bytes());
        self
    }
    pub fn opt_str(&mut self, s: Option<&str>) -> &mut Self {
        match s {
            Some(v) => {
                self.bool(true);
                self.str(v)
            }
            None => self.bool(false),
        }
    }
    pub fn opt_i32(&mut self, v: Option<i32>) -> &mut Self {
        match v {
            Some(x) => {
                self.bool(true);
                self.i32(x)
            }
            None => self.bool(false),
        }
    }
    pub fn bytes(&mut self, b: &[u8]) -> &mut Self {
        self.u32(b.len() as u32);
        self.buf.extend_from_slice(b);
        self
    }
    pub fn raw(&mut self, b: &[u8]) -> &mut Self {
        self.buf.extend_from_slice(b);
        self
    }
    #[must_use]
    pub fn finish(self) -> Vec<u8> {
        self.buf
    }
}

/// Packed little-endian reader for `BKU1` payloads.
pub struct Bku1Reader<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> Bku1Reader<'a> {
    #[must_use]
    pub fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }
    #[must_use]
    pub fn remaining(&self) -> usize {
        self.data.len().saturating_sub(self.pos)
    }
    pub fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        let end = self.pos.checked_add(n).context("BKU1 offset overflow")?;
        let slice = self
            .data
            .get(self.pos..end)
            .with_context(|| format!("BKU1 truncated: need {n}, have {}", self.remaining()))?;
        self.pos = end;
        Ok(slice)
    }
    pub fn u8(&mut self) -> Result<u8> {
        Ok(self.take(1)?[0])
    }
    pub fn bool(&mut self) -> Result<bool> {
        match self.u8()? {
            0 => Ok(false),
            1 => Ok(true),
            b => bail!("invalid BKU1 bool byte {b}"),
        }
    }
    pub fn u16(&mut self) -> Result<u16> {
        Ok(u16::from_le_bytes(self.take(2)?.try_into()?))
    }
    pub fn u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into()?))
    }
    pub fn i32(&mut self) -> Result<i32> {
        Ok(i32::from_le_bytes(self.take(4)?.try_into()?))
    }
    pub fn u64(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into()?))
    }
    pub fn i64(&mut self) -> Result<i64> {
        Ok(i64::from_le_bytes(self.take(8)?.try_into()?))
    }
    pub fn f32(&mut self) -> Result<f32> {
        Ok(f32::from_le_bytes(self.take(4)?.try_into()?))
    }
    pub fn f64(&mut self) -> Result<f64> {
        Ok(f64::from_le_bytes(self.take(8)?.try_into()?))
    }
    pub fn str(&mut self) -> Result<String> {
        let n = self.u32()? as usize;
        let b = self.take(n)?;
        Ok(std::str::from_utf8(b)?.to_owned())
    }
    pub fn bytes(&mut self) -> Result<&'a [u8]> {
        let n = self.u32()? as usize;
        self.take(n)
    }
}

/// One-stream `BKU1` client over a Unix socket.
#[cfg(unix)]
pub struct Bku1Client {
    pub stream: UnixStream,
    pub heartbeats: usize,
}

#[cfg(unix)]
impl Bku1Client {
    /// Connect, optionally send a 32-byte broker capability, and write the `BKU1` magic.
    pub fn connect(socket: &Path, capability: Option<&[u8]>) -> Result<Self> {
        let mut stream = UnixStream::connect(socket)
            .with_context(|| format!("connect BKU1 {}", socket.display()))?;
        stream.set_read_timeout(Some(DEFAULT_TIMEOUT))?;
        stream.set_write_timeout(Some(DEFAULT_TIMEOUT))?;
        if let Some(cap) = capability {
            stream.write_all(cap)?;
        }
        stream.write_all(BKU1_MAGIC)?;
        stream.flush()?;
        Ok(Self {
            stream,
            heartbeats: 0,
        })
    }

    /// Send one `BKU1` request (prepending `token` with `BKU1_FLAG_TOKEN` if given).
    pub fn send(&mut self, op: u8, id: u32, token: Option<&str>, payload: &[u8]) -> Result<()> {
        let mut flags = 0u8;
        let mut w = Bku1Writer::new();
        if let Some(tok) = token {
            flags |= BKU1_FLAG_TOKEN;
            w.str(tok);
        }
        w.raw(payload);
        let frame = Bku1Frame {
            op,
            flags,
            reserved: 0,
            id,
            body: w.finish(),
        };
        self.stream.write_all(&frame.encode())?;
        self.stream.flush()?;
        Ok(())
    }

    /// Read the next non-heartbeat `BKU1` frame.
    pub fn recv(&mut self) -> Result<Option<Bku1Frame>> {
        loop {
            let Some(frame) = Bku1Frame::read_from(&mut self.stream)? else {
                return Ok(None);
            };
            if frame.op == BKU1_OP_HEARTBEAT {
                self.heartbeats += 1;
                continue;
            }
            return Ok(Some(frame));
        }
    }
}

// ---------------------------------------------------------------------------
// MCP stdio JSON-RPC 2.0 client
// ---------------------------------------------------------------------------

/// Newline-delimited JSON-RPC 2.0 client driving a real `ba mcp` subprocess.
pub struct McpClient {
    child: Child,
    stdin: Option<ChildStdin>,
    lines: Receiver<io::Result<String>>,
    stderr_rx: Receiver<String>,
    next_id: u64,
    pub timeout: Duration,
}

impl McpClient {
    /// Spawn `cmd` (typically `sandbox.ba_cmd()` with `mcp` args) with piped stdio.
    pub fn spawn(mut cmd: Command) -> Result<Self> {
        cmd.stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        let mut child = cmd.spawn().context("spawn ba mcp")?;
        let stdin = child.stdin.take().context("mcp stdin")?;
        let stdout = child.stdout.take().context("mcp stdout")?;
        let stderr = child.stderr.take().context("mcp stderr")?;

        let (tx, rx) = mpsc::channel();
        thread::spawn(move || {
            let mut reader = BufReader::new(stdout);
            loop {
                let mut line = String::new();
                match reader.read_line(&mut line) {
                    Ok(0) => break,
                    Ok(_) => {
                        if tx.send(Ok(line)).is_err() {
                            break;
                        }
                    }
                    Err(e) => {
                        let _ = tx.send(Err(e));
                        break;
                    }
                }
            }
        });

        let (etx, erx) = mpsc::channel();
        thread::spawn(move || {
            let mut reader = BufReader::new(stderr);
            let mut line = String::new();
            while matches!(reader.read_line(&mut line), Ok(n) if n > 0) {
                let _ = etx.send(std::mem::take(&mut line));
            }
        });

        Ok(Self {
            child,
            stdin: Some(stdin),
            lines: rx,
            stderr_rx: erx,
            next_id: 0,
            timeout: Duration::from_secs(60),
        })
    }

    /// Write a raw line to `ba mcp`'s stdin.
    pub fn send_raw_line(&mut self, line: &str) -> Result<()> {
        let stdin = self.stdin.as_mut().context("mcp stdin already closed")?;
        stdin.write_all(line.as_bytes())?;
        if !line.ends_with('\n') {
            stdin.write_all(b"\n")?;
        }
        stdin.flush()?;
        Ok(())
    }

    /// Send a JSON-RPC notification (no `id`, expects no reply).
    pub fn notify(&mut self, method: &str, params: Value) -> Result<()> {
        let msg = json!({
            "jsonrpc": "2.0",
            "method": method,
            "params": params,
        });
        self.send_raw_line(&serde_json::to_string(&msg)?)
    }

    /// Read the next JSON line from `ba mcp`'s stdout within `self.timeout`.
    pub fn recv_json(&self) -> Result<Value> {
        let line = self
            .lines
            .recv_timeout(self.timeout)
            .context("timed out or EOF waiting for MCP response")??;
        serde_json::from_str(line.trim())
            .with_context(|| format!("invalid MCP JSON-RPC line: {line:?}"))
    }

    /// Send a JSON-RPC request and wait for the reply with matching `id`.
    pub fn request(&mut self, method: &str, params: Value) -> Result<Value> {
        self.next_id += 1;
        let id = self.next_id;
        let msg = json!({
            "jsonrpc": "2.0",
            "id": id,
            "method": method,
            "params": params,
        });
        self.send_raw_line(&serde_json::to_string(&msg)?)?;
        loop {
            let v = self.recv_json()?;
            if v.get("id").and_then(Value::as_u64) == Some(id) {
                return Ok(v);
            }
        }
    }

    /// Perform the standard MCP `initialize` + `notifications/initialized` handshake.
    pub fn initialize(&mut self) -> Result<Value> {
        let resp = self.request(
            "initialize",
            json!({
                "protocolVersion": "2024-11-05",
                "capabilities": {},
                "clientInfo": { "name": "ba-tear-bb", "version": "0.1.0" }
            }),
        )?;
        self.notify("notifications/initialized", json!({}))?;
        Ok(resp)
    }

    /// Drain any stderr lines captured so far.
    pub fn drain_stderr(&self) -> String {
        let mut out = String::new();
        while let Ok(line) = self.stderr_rx.try_recv() {
            out.push_str(&line);
        }
        out
    }

    /// Close stdin and wait for `ba mcp` to exit cleanly.
    pub fn close(mut self, timeout: Duration) -> Result<Option<i32>> {
        drop(self.stdin.take());
        let deadline = std::time::Instant::now() + timeout;
        loop {
            if let Some(st) = self.child.try_wait()? {
                return Ok(st.code());
            }
            if std::time::Instant::now() >= deadline {
                let _ = self.child.kill();
                let _ = self.child.wait();
                bail!("ba mcp did not exit within {timeout:?} after stdin EOF");
            }
            thread::sleep(Duration::from_millis(10));
        }
    }

    #[must_use]
    pub fn pid(&self) -> u32 {
        self.child.id()
    }
}

impl Drop for McpClient {
    fn drop(&mut self) {
        drop(self.stdin.take());
        if matches!(self.child.try_wait(), Ok(None)) {
            let _ = self.child.kill();
        }
        let _ = self.child.wait();
    }
}
