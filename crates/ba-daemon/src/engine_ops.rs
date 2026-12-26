//! Strictly stateless engine-side operations and packed little-endian binary
//! codecs backing `crates/ba-host-bridge` (`libba_ffi`) for the pure-Blood
//! single-owner `ba-daemon`.
//!
//! # Invariants
//! - ZERO Rust daemon orchestration state: this module NEVER touches `Shared`,
//!   `JobQueue`, `LifeLock`, `actor::run`, `server::accept_loop`,
//!   `serve_bku2_fd`, `serve_legacy_fd`, `binary_session`, `watch_session_files`,
//!   or any parking/shutdown/idle state machine.
//! - ZERO spawned threads: every `EngineBox` call runs synchronously on the
//!   single main thread owned by Blood's actor.
//! - `crates/ba-host-bridge` itself has zero `serde_json` dependency; this
//!   module bridges packed LE binary payloads to the existing `ba-protocol`,
//!   `ba-commands`, `ba-supervisor`, `ba-ui-rpc`, `renderer`, and `farm` APIs.

use crate::ServerOptions;
use crate::server::bku2_ext::{self, ExtV2Rpc};
use crate::server::bku2_session::{
    self, ActorBku2Cache, Bku2ActorReq, Bku2SceneSample, Bku2TimelineSample, BlobCas,
};
use crate::server::{self, Work, session_rpc};
use ba_commands::handlers::{self, config, jobs as cmd_jobs};
use ba_commands::{Admitted, CommandContext, HandlerRegistry, NativeEngine, SessionState};
use ba_protocol::error::ErrorBody;
use ba_protocol::watch::{HEADER, Query, playback};
use ba_protocol::{
    BaConfig, CommandError, ErrorCode, PROTOCOL_VERSION, ProgressEvent, Request, Response,
    keepalive, write_frame_with_limit,
};
use ba_spec::{CommandPlane, SpecRegistry};
use ba_supervisor::boot::{self, Stage};
use ba_ui_rpc::binary::{self, Call, RenderedFrame, Response as BinResp};
use ba_ui_rpc::bku2::{
    self, ActionCall, ActorRole, BlobData, BlobPayload, BlobRef, ChunkHeader, Control,
    DEFAULT_CREDIT_BYTES, DEFAULT_INLINE_LIMIT, ENCODING_RAW, Ephemeral, EphemeralKind,
    EphemeralPayload, Frame, FrameKind, Hello, InlineBlob, Reply, ReplyStatus, StateFrame, Topic,
};
use serde_json::{Value, json};
use std::cell::Cell;
use std::collections::HashMap;
use std::io::Read as _;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, LazyLock, Mutex, RwLock, mpsc};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

// ---------------------------------------------------------------------------
// Result flags & opcodes (mirror `blood/ba_bridge/bridge.blood`)
// ---------------------------------------------------------------------------

pub const FLAG_OK: u32 = 1;
pub const FLAG_DIRTY: u32 = 2;
pub const FLAG_SHUTDOWN_REQ: u32 = 4;
pub const FLAG_SCENE_CHANGED: u32 = 8;
pub const FLAG_CONFIG_CHANGED: u32 = 16;
pub const FLAG_HAS_STATUS: u32 = 32;
pub const FLAG_HAS_SNAPSHOTS: u32 = 64;

pub const CKPT_RESTORE: u32 = 1;
pub const CKPT_SAVE_COMMIT: u32 = 2;
pub const CKPT_RESUMED: u32 = 3;
pub const CKPT_CLOSE: u32 = 4;
pub const CKPT_FARM_ROTATE: u32 = 5;
pub const CKPT_TRANSITION_PATH: u32 = 6;
pub const CKPT_TRANSITION_LOCK: u32 = 7;
pub const CKPT_TRANSITION_FREE: u32 = 8;

pub const BKU2_KIND_ACTOR_REQ: u32 = 1;
pub const BKU2_KIND_EXT_V2: u32 = 2;
pub const BKU2_KIND_GET_BLOB: u32 = 3;

pub const PROTO_BKU1_VALIDATE: u32 = 1;
pub const PROTO_BKU1_DECODE_CALL: u32 = 2;
pub const PROTO_BKU1_ENCODE_ERR: u32 = 3;
pub const PROTO_BKU1_ENCODE_HB: u32 = 4;
pub const PROTO_BKU1_ENCODE_SAMPLE: u32 = 5;
pub const PROTO_LEGACY_DECODE: u32 = 6;
pub const PROTO_LEGACY_ADMIT: u32 = 7;
pub const PROTO_LEGACY_ENCODE_ERR: u32 = 8;
pub const PROTO_LEGACY_ENCODE_CTRL: u32 = 9;
pub const PROTO_LEGACY_VALIDATE_JOB: u32 = 10;
pub const PROTO_LEGACY_PATCH_WAKE: u32 = 11;
pub const PROTO_LEGACY_EXTRACT_PROG: u32 = 12;
pub const PROTO_BKU2_DECODE_FRAME: u32 = 13;
pub const PROTO_BKU2_ENCODE_FRAME: u32 = 14;
pub const PROTO_BKU1_SESSION_RPC: u32 = 15;

pub const CTRL_KEEPALIVE: u32 = 1;
pub const CTRL_PING: u32 = 2;
pub const CTRL_SHUTDOWN: u32 = 3;
pub const CTRL_CONFIG_GET: u32 = 4;
pub const CTRL_SESSION_STATUS: u32 = 5;
pub const CTRL_JOB_SUBMITTED: u32 = 6;
pub const CTRL_JOB_LIST: u32 = 7;
pub const CTRL_JOB_STATUS: u32 = 8;
pub const CTRL_JOB_CANCEL: u32 = 9;
pub const CTRL_JOB_WAIT_EVENT: u32 = 10;
pub const CTRL_JOB_WAIT_DONE: u32 = 11;
pub const CTRL_UPGRADE: u32 = 12;
pub const CTRL_SESSION_BUSY: u32 = 13;
pub const CTRL_PARKING_ERR: u32 = 14;
pub const CTRL_PROTOCOL_ERR: u32 = 15;
pub const CTRL_STOPPING_ERR: u32 = 16;
pub const CTRL_AUTH_ERR: u32 = 17;
pub const CTRL_WATCH_FRAME: u32 = 18;

const BJHB_MAGIC: &[u8; 4] = b"BJHB";
const BJHB_VERSION: u32 = 2;
const HISTORY_FORMAT: &str = "ba-jobs/1";

/// Outcome of a `proto` or `exec_bku2` call that may return a non-zero status
/// code while still placing structured wire bytes in TLS `out` (e.g. `rc = 1`).
pub struct OpReply {
    pub rc: i32,
    pub out: Vec<u8>,
}

impl OpReply {
    fn ok(out: Vec<u8>) -> Self {
        Self { rc: 0, out }
    }
    fn code(rc: i32, out: Vec<u8>) -> Self {
        Self { rc, out }
    }
}

// ---------------------------------------------------------------------------
// Packed LE binary reader / writer helpers
// ---------------------------------------------------------------------------

struct Reader<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    fn remaining(&self) -> usize {
        self.buf.len().saturating_sub(self.pos)
    }

    fn rest(&self) -> &'a [u8] {
        &self.buf[self.pos..]
    }

    fn take(&mut self, n: usize) -> Result<&'a [u8], String> {
        let end = self.pos.checked_add(n).ok_or("binary offset overflow")?;
        if end > self.buf.len() {
            return Err(format!(
                "truncated binary payload: need {n} bytes at offset {}, have {}",
                self.pos,
                self.buf.len()
            ));
        }
        let s = &self.buf[self.pos..end];
        self.pos = end;
        Ok(s)
    }

    fn u8(&mut self) -> Result<u8, String> {
        Ok(self.take(1)?[0])
    }

    fn u16(&mut self) -> Result<u16, String> {
        Ok(u16::from_le_bytes(self.take(2)?.try_into().unwrap()))
    }

    fn u32(&mut self) -> Result<u32, String> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }

    fn i32(&mut self) -> Result<i32, String> {
        Ok(i32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }

    fn u64(&mut self) -> Result<u64, String> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }

    fn f32(&mut self) -> Result<f32, String> {
        Ok(f32::from_bits(self.u32()?))
    }

    fn f64(&mut self) -> Result<f64, String> {
        Ok(f64::from_bits(self.u64()?))
    }

    fn lp(&mut self) -> Result<&'a [u8], String> {
        let len = self.u32()? as usize;
        self.take(len)
    }

    fn lp_str(&mut self) -> Result<&'a str, String> {
        let bytes = self.lp()?;
        std::str::from_utf8(bytes).map_err(|e| format!("invalid UTF-8: {e}"))
    }

    fn bsl(&mut self) -> Result<Vec<String>, String> {
        let count = self.u32()? as usize;
        let mut out = Vec::with_capacity(count.min(self.remaining() / 4));
        for _ in 0..count {
            out.push(self.lp_str()?.to_owned());
        }
        Ok(out)
    }

    fn opt_id(&mut self) -> Result<Option<String>, String> {
        let has = self.u8()? != 0;
        let s = self.lp_str()?;
        Ok(has.then(|| s.to_owned()))
    }
}

fn push_lp(out: &mut Vec<u8>, bytes: &[u8]) {
    let len = u32::try_from(bytes.len()).expect("lp slice exceeds u32::MAX");
    out.extend_from_slice(&len.to_le_bytes());
    out.extend_from_slice(bytes);
}

fn push_str(out: &mut Vec<u8>, s: &str) {
    push_lp(out, s.as_bytes());
}

fn encode_bsl<I, S>(items: I) -> Vec<u8>
where
    I: IntoIterator<Item = S>,
    S: AsRef<[u8]>,
{
    let mut out = Vec::new();
    out.extend_from_slice(&0u32.to_le_bytes());
    let mut count = 0u32;
    for item in items {
        push_lp(&mut out, item.as_ref());
        count = count.checked_add(1).expect("BSL1 count overflow");
    }
    out[..4].copy_from_slice(&count.to_le_bytes());
    out
}

fn decode_bsl(data: &[u8]) -> Result<Vec<String>, String> {
    if data.is_empty() {
        return Ok(Vec::new());
    }
    Reader::new(data).bsl()
}

fn parse_bool(raw: &str) -> bool {
    matches!(
        raw.trim().to_ascii_lowercase().as_str(),
        "1" | "true" | "yes" | "on"
    )
}

fn round3(value: f64) -> f64 {
    (value * 1000.0).round() / 1000.0
}

fn now_secs() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0.0, |d| d.as_secs_f64())
}

fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| u64::try_from(d.as_millis()).unwrap_or(u64::MAX))
}

fn parse_error_code(raw: &str) -> ErrorCode {
    match raw {
        "AUTH_ERROR" => ErrorCode::AuthError,
        "PARSE_ERROR" => ErrorCode::ParseError,
        "UNKNOWN_COMMAND" => ErrorCode::UnknownCommand,
        "VALIDATION_ERROR" => ErrorCode::ValidationError,
        "NOT_FOUND" => ErrorCode::NotFound,
        "INVALID_STATE" => ErrorCode::InvalidState,
        "DRIVER_UNSAFE" => ErrorCode::DriverUnsafe,
        "BLENDER_ERROR" => ErrorCode::BlenderError,
        "JOB_CANCELLED" => ErrorCode::JobCancelled,
        "SESSION_STOPPING" => ErrorCode::SessionStopping,
        "SESSION_CAPACITY" => ErrorCode::SessionCapacity,
        "TIMEOUT" => ErrorCode::Timeout,
        "SCRIPT_ERROR" => ErrorCode::ScriptError,
        _ => ErrorCode::InternalError,
    }
}

fn to_json_bytes<T: serde::Serialize>(v: &T) -> Result<Vec<u8>, String> {
    serde_json::to_vec(v).map_err(|e| e.to_string())
}

fn cancel_ptr_is_set(cancel_ptr: u64) -> bool {
    if cancel_ptr == 0 {
        return false;
    }
    // SAFETY: caller guarantees non-zero `cancel_ptr` is a live, 4-byte-aligned
    // C11 `_Atomic uint32_t` for the duration of the FFI call.
    unsafe { (*(cancel_ptr as usize as *const AtomicU32)).load(Ordering::Acquire) != 0 }
}

fn with_cancel<T>(cancel_ptr: u64, f: impl FnOnce() -> T) -> T {
    let gone = Arc::new(AtomicBool::new(cancel_ptr_is_set(cancel_ptr)));
    // SAFETY: caller guarantees non-zero `cancel_ptr` stays valid for `f`.
    unsafe {
        cmd_jobs::with_external_cancel_ptr(cancel_ptr as usize, || {
            cmd_jobs::with_request_cancel(gone, f)
        })
    }
}

// ---------------------------------------------------------------------------
// Cross-language callback hooks (`ba_eng_install_hooks`)
// ---------------------------------------------------------------------------

pub type WriteOutFn = extern "C" fn(write_ctx: u64, ptr: *const u8, len: usize);
pub type HookCb = extern "C" fn(
    ctx: u64,
    op: u32,
    in_ptr: *const u8,
    in_len: usize,
    write_out: WriteOutFn,
    write_ctx: u64,
) -> i32;
pub type ProgressCb = extern "C" fn(ctx: u64, ptr: *const u8, len: usize);

extern "C" fn write_out_vec(write_ctx: u64, ptr: *const u8, len: usize) {
    if write_ctx == 0 || len == 0 || ptr.is_null() || len > isize::MAX as usize {
        return;
    }
    // SAFETY: `write_ctx` points to a stack-local `Vec<u8>` owned exclusively by
    // `invoke_hook` for the synchronous duration of the callback, and `ptr..ptr+len`
    // is readable per the callback ABI.
    unsafe {
        let dst = &mut *(write_ctx as usize as *mut Vec<u8>);
        let src = std::slice::from_raw_parts(ptr, len);
        dst.extend_from_slice(src);
    }
}

pub(crate) fn invoke_hook(cb: HookCb, ctx: u64, op: u32, input: &[u8]) -> (i32, Vec<u8>) {
    let mut out = Vec::new();
    let out_ptr = (&mut out as *mut Vec<u8>) as usize as u64;
    let in_ptr = if input.is_empty() {
        std::ptr::null()
    } else {
        input.as_ptr()
    };
    let rc = cb(ctx, op, in_ptr, input.len(), write_out_vec, out_ptr);
    (rc, out)
}

static RENDER_HOOK: RwLock<Option<(HookCb, u64)>> = RwLock::new(None);

const JOB_CB_LIST: u32 = 1;
const JOB_CB_STATUS: u32 = 2;
const JOB_CB_WAIT: u32 = 3;
const JOB_CB_CANCEL: u32 = 4;

struct BloodJobBackend {
    cb: HookCb,
    ctx: u64,
}

fn decode_cb_error(out: &[u8], fallback: &str) -> CommandError {
    if let Ok(items) = decode_bsl(out)
        && !items.is_empty()
    {
        let code = parse_error_code(&items[0]);
        let msg = items.get(1).cloned().unwrap_or_else(|| fallback.to_owned());
        let mut err = CommandError::new(code, msg);
        if let Some(hint) = items.get(2).filter(|s| !s.is_empty()) {
            err = err.with_hint(hint.clone());
        }
        return err;
    }
    let msg = String::from_utf8_lossy(out);
    CommandError::new(
        ErrorCode::InternalError,
        if msg.is_empty() {
            fallback.to_owned()
        } else {
            msg.into_owned()
        },
    )
}

impl cmd_jobs::JobBackend for BloodJobBackend {
    fn list(&self, filter: &cmd_jobs::JobFilter) -> Result<Value, CommandError> {
        let mut req = Vec::new();
        match &filter.states {
            Some(states) => {
                req.push(1);
                push_lp(&mut req, &encode_bsl(states));
            }
            None => {
                req.push(0);
                push_lp(&mut req, &[]);
            }
        }
        match &filter.cmd {
            Some(cmd) => {
                req.push(1);
                push_str(&mut req, cmd);
            }
            None => {
                req.push(0);
                push_lp(&mut req, &[]);
            }
        }
        match filter.limit {
            Some(n) => {
                req.push(1);
                req.extend_from_slice(&(n as u64).to_le_bytes());
            }
            None => {
                req.push(0);
                req.extend_from_slice(&0u64.to_le_bytes());
            }
        }
        let (rc, out) = invoke_hook(self.cb, self.ctx, JOB_CB_LIST, &req);
        if rc != 0 {
            return Err(decode_cb_error(&out, "job.list callback failed"));
        }
        decode_job_list_value(&mut Reader::new(&out))
            .map_err(|e| CommandError::new(ErrorCode::InternalError, e))
    }

    fn status(&self, job_id: &str) -> Result<Value, CommandError> {
        let (rc, out) = invoke_hook(self.cb, self.ctx, JOB_CB_STATUS, job_id.as_bytes());
        if rc != 0 {
            return Err(decode_cb_error(&out, "job.status callback failed"));
        }
        let rec = decode_job_view_bin(&mut Reader::new(&out))
            .map_err(|e| CommandError::new(ErrorCode::InternalError, e))?;
        Ok(rec.to_json(true))
    }

    fn wait(&self, job_id: &str, timeout: Duration) -> Result<Value, CommandError> {
        let mut req = Vec::with_capacity(8 + 4 + job_id.len());
        let ms = u64::try_from(timeout.as_millis()).unwrap_or(u64::MAX);
        req.extend_from_slice(&ms.to_le_bytes());
        push_str(&mut req, job_id);
        let (rc, out) = invoke_hook(self.cb, self.ctx, JOB_CB_WAIT, &req);
        if rc != 0 {
            return Err(decode_cb_error(&out, "job.wait callback failed"));
        }
        let mut r = Reader::new(&out);
        let timed_out = r
            .u8()
            .map_err(|e| CommandError::new(ErrorCode::InternalError, e))?
            != 0;
        let rec = decode_job_view_bin(&mut r)
            .map_err(|e| CommandError::new(ErrorCode::InternalError, e))?;
        Ok(job_wait_value(rec, timed_out))
    }

    fn cancel(&self, job_id: &str) -> Result<Value, CommandError> {
        let (rc, out) = invoke_hook(self.cb, self.ctx, JOB_CB_CANCEL, job_id.as_bytes());
        if rc != 0 {
            return Err(decode_cb_error(&out, "job.cancel callback failed"));
        }
        let mut r = Reader::new(&out);
        let cancelled = r
            .u8()
            .map_err(|e| CommandError::new(ErrorCode::InternalError, e))?
            != 0;
        let state = r
            .lp_str()
            .map_err(|e| CommandError::new(ErrorCode::InternalError, e))?;
        Ok(json!({
            "job_id": job_id,
            "cancelled": cancelled,
            "state": state,
        }))
    }
}

/// Install or uninstall Blood-owned `job_cb` and `render_cb` hooks.
///
/// # Safety
/// Non-zero `job_cb` and `render_cb` must be valid, thread-safe C ABI function
/// pointers matching [`HookCb`] that remain live until uninstalled.
pub unsafe fn install_hooks(job_cb: u64, render_cb: u64, ctx: u64) {
    if job_cb == 0 {
        cmd_jobs::clear_backend();
    } else {
        // SAFETY: caller guarantees `job_cb` is a valid `HookCb`.
        let cb: HookCb = unsafe { std::mem::transmute_copy::<usize, HookCb>(&(job_cb as usize)) };
        cmd_jobs::install_backend(Arc::new(BloodJobBackend { cb, ctx }));
    }
    let hook = if render_cb == 0 {
        None
    } else {
        // SAFETY: caller guarantees `render_cb` is a valid `HookCb`.
        let cb: HookCb =
            unsafe { std::mem::transmute_copy::<usize, HookCb>(&(render_cb as usize)) };
        Some((cb, ctx))
    };
    *RENDER_HOOK.write().unwrap_or_else(|e| e.into_inner()) = hook;
    if render_cb == 0 {
        ba_commands::render_executor::install(None);
    }
}

// ---------------------------------------------------------------------------
// Packed binary job view & `BJHB` v1 history codecs
// ---------------------------------------------------------------------------

struct JobViewBin {
    id: String,
    name: String,
    cmd: String,
    kind: u8, // 0=command, 1=selftest
    state: u8, // 0=queued, 1=running, 2=succeeded, 3=failed, 4=cancelled
    has_queue_pos: bool,
    queue_pos: u64,
    progress: f64,
    frames_done: i32,
    total_frames: i32,
    last_frame: i32,
    stage: String,
    cancel_requested: bool,
    session_id: String,
    created_ms: u64,
    started_ms: u64,
    finished_ms: u64,
    raw_params: Vec<u8>,
    raw_result: Vec<u8>,
    raw_error: Vec<u8>,
}

fn job_state_str(state: u8) -> &'static str {
    match state {
        0 => "queued",
        1 => "running",
        2 => "succeeded",
        3 => "failed",
        4 => "cancelled",
        _ => "failed",
    }
}

fn job_state_u8(id: &str, s: &str) -> Result<u8, String> {
    match cmd_jobs::normalize_state(s).as_str() {
        "queued" => Ok(0),
        "running" => Ok(1),
        "succeeded" => Ok(2),
        "failed" => Ok(3),
        "cancelled" | "canceled" => Ok(4),
        _ => Err(format!("job history: job '{id}' has unknown state '{s}'")),
    }
}

fn job_kind_str(kind: u8) -> &'static str {
    match kind {
        1 => "selftest",
        _ => "command",
    }
}

fn job_kind_u8(id: &str, s: &str) -> Result<u8, String> {
    match s {
        "command" => Ok(0),
        "selftest" => Ok(1),
        other => Err(format!("job history: job '{id}' has unknown kind '{other}'")),
    }
}

fn decode_job_view_bin(r: &mut Reader<'_>) -> Result<JobViewBin, String> {
    let id = r.lp_str()?.to_owned();
    let name = r.lp_str()?.to_owned();
    let cmd = r.lp_str()?.to_owned();
    let kind = r.u8()?;
    let state = r.u8()?;
    let has_queue_pos = r.u8()? != 0;
    let queue_pos = r.u64()?;
    let progress = r.f64()?;
    let frames_done = r.i32()?;
    let total_frames = r.i32()?;
    let last_frame = r.i32()?;
    let stage = r.lp_str()?.to_owned();
    let cancel_requested = r.u8()? != 0;
    let session_id = r.lp_str()?.to_owned();
    let created_ms = r.u64()?;
    let started_ms = r.u64()?;
    let finished_ms = r.u64()?;
    let raw_params = r.lp()?.to_vec();
    let raw_result = r.lp()?.to_vec();
    let raw_error = r.lp()?.to_vec();
    Ok(JobViewBin {
        id,
        name,
        cmd,
        kind,
        state,
        has_queue_pos,
        queue_pos,
        progress,
        frames_done,
        total_frames,
        last_frame,
        stage,
        cancel_requested,
        session_id,
        created_ms,
        started_ms,
        finished_ms,
        raw_params,
        raw_result,
        raw_error,
    })
}

fn parse_error_blob(raw: &[u8]) -> Value {
    if raw.is_empty() {
        return Value::Null;
    }
    if let Ok(v) = serde_json::from_slice::<Value>(raw) {
        return v;
    }
    if let Ok(items) = decode_bsl(raw)
        && !items.is_empty()
    {
        let code = parse_error_code(&items[0]);
        let msg = items.get(1).cloned().unwrap_or_default();
        let mut err = CommandError::new(code, msg);
        if let Some(hint) = items.get(2).filter(|s| !s.is_empty()) {
            err = err.with_hint(hint.clone());
        }
        return json!(err.to_body());
    }
    let msg = String::from_utf8_lossy(raw).into_owned();
    json!(CommandError::new(ErrorCode::JobCancelled, msg).to_body())
}

impl JobViewBin {
    fn to_json(&self, detailed: bool) -> Value {
        let created_at = self.created_ms as f64 / 1000.0;
        let started_at = (self.started_ms != 0).then_some(self.started_ms as f64 / 1000.0);
        let finished_at = (self.finished_ms != 0).then_some(self.finished_ms as f64 / 1000.0);
        let now = now_secs();
        let duration_ms = match (started_at, finished_at) {
            (Some(s), Some(f)) => round3((f - s).max(0.0) * 1000.0),
            (Some(s), None) => round3((now - s).max(0.0) * 1000.0),
            _ => 0.0,
        };
        let queued_ms = match started_at {
            Some(s) => round3((s - created_at).max(0.0) * 1000.0),
            None => round3((now - created_at).max(0.0) * 1000.0),
        };
        let position = self.has_queue_pos.then_some(self.queue_pos);
        let name = if self.name.is_empty() {
            &self.cmd
        } else {
            &self.name
        };
        let mut view = json!({
            "job_id": self.id,
            "name": name,
            "cmd": self.cmd,
            "kind": job_kind_str(self.kind),
            "state": job_state_str(self.state),
            "queue_position": position,
            "progress": round3(self.progress),
            "frames_done": self.frames_done,
            "total_frames": self.total_frames,
            "frame": self.last_frame,
            "stage": self.stage,
            "cancel_requested": self.cancel_requested,
            "session_id": self.session_id,
            "created_at": round3(created_at),
            "started_at": started_at.map(round3),
            "finished_at": finished_at.map(round3),
            "elapsed_ms": duration_ms,
            "queued_ms": queued_ms,
        });
        if self.state == 1
            && self.stage == "gpu_wait"
            && let (Some(queue), Some(obj)) = (handlers::gpu::waiting(), view.as_object_mut())
        {
            obj.insert("gpu_queue".to_string(), queue);
        }
        if detailed && let Some(obj) = view.as_object_mut() {
            let params = if self.raw_params.is_empty() {
                json!({})
            } else {
                serde_json::from_slice(&self.raw_params).unwrap_or_else(|_| json!({}))
            };
            let result = if self.raw_result.is_empty() {
                Value::Null
            } else {
                serde_json::from_slice(&self.raw_result).unwrap_or(Value::Null)
            };
            obj.insert("params".to_string(), params);
            obj.insert("result".to_string(), result);
            obj.insert("error".to_string(), parse_error_blob(&self.raw_error));
        }
        view
    }
}

fn decode_job_list_value(r: &mut Reader<'_>) -> Result<Value, String> {
    let matched = r.u64()?;
    let total = r.u64()?;
    let queued = r.u64()?;
    let running = r.u64()?;
    let count = r.u32()? as usize;
    let mut jobs = Vec::with_capacity(count.min(r.remaining() / 8));
    for _ in 0..count {
        jobs.push(decode_job_view_bin(r)?.to_json(false));
    }
    Ok(json!({
        "jobs": jobs,
        "count": jobs.len(),
        "matched": matched,
        "total": total,
        "queued": queued,
        "running": running,
        "backend": "ba-daemon",
    }))
}

fn job_wait_value(rec: JobViewBin, timed_out: bool) -> Value {
    let mut view = rec.to_json(true);
    if let Some(obj) = view.as_object_mut() {
        obj.insert("timed_out".to_string(), json!(timed_out));
        if timed_out {
            obj.insert(
                "hint".to_string(),
                json!(
                    "Job still running; call job.wait again (job.status only for a one-off peek)."
                ),
            );
        }
    }
    view
}

/// Encode `ba-jobs/1` `job_history` JSON into packed LE `BJHB` v2.
fn encode_bjhb(meta: &Value) -> Result<Vec<u8>, String> {
    let history = meta.get("job_history").unwrap_or(meta);
    match history.get("format").and_then(Value::as_str) {
        Some(HISTORY_FORMAT) => {}
        Some(other) => {
            return Err(format!(
                "job history: unsupported format '{other}' (this build writes '{HISTORY_FORMAT}')"
            ));
        }
        None => {
            return Err(format!(
                "job history: expected a '{HISTORY_FORMAT}' checkpoint or 'job_history'"
            ));
        }
    }
    let jobs = history
        .get("jobs")
        .and_then(Value::as_array)
        .ok_or_else(|| "job history: missing 'jobs' array".to_string())?;
    let next_id = history.get("next_id").and_then(Value::as_u64).unwrap_or(0);
    let next_seq = history
        .get("next_seq")
        .and_then(Value::as_u64)
        .unwrap_or(jobs.len() as u64)
        .max(next_id);
    let mut out = Vec::new();
    out.extend_from_slice(BJHB_MAGIC);
    out.extend_from_slice(&BJHB_VERSION.to_le_bytes());
    out.extend_from_slice(&next_seq.to_le_bytes());
    out.extend_from_slice(&(jobs.len() as u32).to_le_bytes());
    for row in jobs {
        let id = row["id"].as_str().unwrap_or_default();
        let cmd = row["cmd"].as_str().unwrap_or_default();
        let state_str = row["state"]
            .as_str()
            .ok_or_else(|| format!("job history: job '{id}' is missing 'state'"))?;
        let state = job_state_u8(id, state_str)?;
        let kind_str = row["kind"]
            .as_str()
            .ok_or_else(|| format!("job history: job '{id}' is missing 'kind'"))?;
        let kind = job_kind_u8(id, kind_str)?;
        let created_ms = (row["created_at"].as_f64().unwrap_or(0.0) * 1000.0).round() as u64;
        let started_ms = row["started_at"]
            .as_f64()
            .map_or(0, |s| (s * 1000.0).round() as u64);
        let finished_ms = row["finished_at"]
            .as_f64()
            .map_or(0, |s| (s * 1000.0).round() as u64);
        let progress = row["progress"].as_f64().unwrap_or(0.0);
        let stage = row["stage"].as_str().unwrap_or_default();
        let name = row["name"].as_str().unwrap_or_default();
        let raw_result = if row["result"].is_null() {
            Vec::new()
        } else {
            to_json_bytes(&row["result"])?
        };
        let raw_error = if row["error"].is_null() {
            Vec::new()
        } else {
            to_json_bytes(&row["error"])?
        };
        let raw_params = if row["params"].is_null() {
            Vec::new()
        } else {
            to_json_bytes(&row["params"])?
        };
        push_str(&mut out, id);
        push_str(&mut out, cmd);
        out.push(state);
        out.push(kind);
        out.extend_from_slice(&created_ms.to_le_bytes());
        out.extend_from_slice(&started_ms.to_le_bytes());
        out.extend_from_slice(&finished_ms.to_le_bytes());
        out.extend_from_slice(&progress.to_bits().to_le_bytes());
        push_str(&mut out, stage);
        // `message` slot carries `name` (the only extra display string in SavedJob).
        push_str(&mut out, name);
        push_lp(&mut out, &raw_result);
        push_lp(&mut out, &raw_error);
        push_lp(&mut out, &raw_params);
        let events = row["events"].as_array().map(Vec::as_slice).unwrap_or(&[]);
        out.extend_from_slice(&(events.len() as u32).to_le_bytes());
        for ev in events {
            push_lp(&mut out, &to_json_bytes(ev)?);
        }
        // BJHB v2 trailing fields.
        let frames_done = row["frames_done"].as_i64().unwrap_or(0) as i32;
        let total_frames = row["total_frames"].as_i64().unwrap_or(0) as i32;
        let last_frame = row["last_frame"].as_i64().unwrap_or(0) as i32;
        let cancel_requested = row["cancel_requested"].as_bool().unwrap_or(state == 4);
        push_str(&mut out, name);
        out.extend_from_slice(&frames_done.to_le_bytes());
        out.extend_from_slice(&total_frames.to_le_bytes());
        out.extend_from_slice(&last_frame.to_le_bytes());
        out.push(u8::from(cancel_requested));
    }
    Ok(out)
}

/// Decode packed LE `BJHB` v1/v2 into `ba-jobs/1` `job_history` JSON (for `parking::commit`).
fn decode_bjhb(data: &[u8], session_id: &str) -> Result<Value, String> {
    if data.is_empty() {
        return Ok(json!({
            "format": HISTORY_FORMAT,
            "saved_at": round3(now_secs()),
            "session": session_id,
            "next_id": 0,
            "next_seq": 0,
            "jobs": [],
            "views": [],
        }));
    }
    let mut r = Reader::new(data);
    if r.take(4)? != BJHB_MAGIC {
        return Err("job history: invalid BJHB magic".into());
    }
    let version = r.u32()?;
    if version != 1 && version != BJHB_VERSION {
        return Err(format!("job history: unsupported BJHB version {version}"));
    }
    let next_seq = r.u64()?;
    let count = r.u32()? as usize;
    let mut jobs = Vec::with_capacity(count.min(r.remaining() / 8));
    let mut views = Vec::with_capacity(jobs.capacity());
    let mut next_id = 0u64;
    for idx in 0..count {
        let id = r.lp_str()?.to_owned();
        let cmd = r.lp_str()?.to_owned();
        let state = r.u8()?;
        let kind = r.u8()?;
        let created_ms = r.u64()?;
        let started_ms = r.u64()?;
        let finished_ms = r.u64()?;
        let progress = r.f64()?;
        let stage = r.lp_str()?.to_owned();
        let message = r.lp_str()?.to_owned();
        let raw_result = r.lp()?.to_vec();
        let raw_error = r.lp()?.to_vec();
        let raw_params = r.lp()?.to_vec();
        let ev_count = r.u32()? as usize;
        let mut events: Vec<ProgressEvent> = Vec::with_capacity(ev_count.min(r.remaining() / 4));
        for _ in 0..ev_count {
            let ev_bytes = r.lp()?;
            if !ev_bytes.is_empty()
                && let Ok(ev) = serde_json::from_slice::<ProgressEvent>(ev_bytes)
            {
                events.push(ev);
            }
        }
        let (name, frames_done, total_frames, last_frame, cancel_requested) = if version == 2 {
            let v2_name = r.lp_str()?.to_owned();
            let fd = r.i32()?;
            let tf = r.i32()?;
            let lf = r.i32()?;
            let cr = r.u8()? != 0;
            let resolved_name = if !v2_name.is_empty() {
                v2_name
            } else if !message.is_empty() {
                message
            } else {
                cmd.clone()
            };
            (resolved_name, fd, tf, lf, cr)
        } else {
            let (fd, tf, lf) = events
                .last()
                .map_or((0, 0, 0), |e| (e.frames_done, e.total_frames, e.frame));
            let resolved_name = if message.is_empty() {
                cmd.clone()
            } else {
                message
            };
            (resolved_name, fd, tf, lf, state == 4)
        };
        if state < 2 {
            return Err(format!(
                "job history: '{id}' ({cmd}) is {}; a session with active work cannot be parked",
                job_state_str(state)
            ));
        }
        if let Some(n) = id.strip_prefix("job-").and_then(|s| s.parse::<u64>().ok()) {
            next_id = next_id.max(n);
        }
        let created_at = created_ms as f64 / 1000.0;
        let started_at = (started_ms != 0).then_some(started_ms as f64 / 1000.0);
        let finished_at = (finished_ms != 0).then_some(finished_ms as f64 / 1000.0);
        let total_ms = match (started_at, finished_at) {
            (Some(s), Some(f)) => Some(round3((f - s).max(0.0) * 1000.0)),
            _ => None,
        };
        let params: Value = if raw_params.is_empty() {
            json!({})
        } else {
            serde_json::from_slice(&raw_params).unwrap_or_else(|_| json!({}))
        };
        let result: Option<Value> = if raw_result.is_empty() {
            None
        } else {
            serde_json::from_slice(&raw_result).ok()
        };
        let error_val = parse_error_blob(&raw_error);
        let error: Option<ErrorBody> = if error_val.is_null() {
            None
        } else {
            serde_json::from_value(error_val).ok()
        };
        let seq = (idx as u64) + 1;
        let view_bin = JobViewBin {
            id: id.clone(),
            name: name.clone(),
            cmd: cmd.clone(),
            kind,
            state,
            has_queue_pos: false,
            queue_pos: 0,
            progress,
            frames_done,
            total_frames,
            last_frame,
            stage: stage.clone(),
            cancel_requested,
            session_id: session_id.to_owned(),
            created_ms,
            started_ms,
            finished_ms,
            raw_params,
            raw_result,
            raw_error,
        };
        views.push(view_bin.to_json(true));
        jobs.push(json!({
            "id": id,
            "seq": seq,
            "name": name,
            "cmd": cmd,
            "kind": job_kind_str(kind),
            "session_id": session_id,
            "state": job_state_str(state),
            "params": params,
            "created_at": created_at,
            "started_at": started_at,
            "finished_at": finished_at,
            "progress": progress as f32,
            "frames_done": frames_done,
            "total_frames": total_frames,
            "last_frame": last_frame,
            "stage": stage,
            "cancel_requested": cancel_requested,
            "total_ms": total_ms,
            "result": result,
            "error": error,
            "events": events,
        }));
    }
    Ok(json!({
        "format": HISTORY_FORMAT,
        "saved_at": round3(now_secs()),
        "session": session_id,
        "next_id": next_id.max(next_seq),
        "next_seq": next_seq.max(count as u64),
        "jobs": jobs,
        "views": views,
    }))
}

// ---------------------------------------------------------------------------
// Startup helpers (matching `crates/ba-daemon/src/main.rs`)
// ---------------------------------------------------------------------------

fn point_temp_at(dir: &Path) {
    // SAFETY: called during single-threaded `ba_eng_new` before any worker thread starts.
    unsafe { std::env::set_var("TMPDIR", dir) };
    #[cfg(windows)]
    for name in ["TMP", "TEMP"] {
        // SAFETY: as above.
        unsafe { std::env::set_var(name, dir) };
    }
}

fn trim_shader_cache(
    cache: &ba_supervisor::ShaderCache,
    size: u64,
) -> Result<(), ba_supervisor::SupervisorError> {
    if size == 0 {
        return Ok(());
    }
    let size = ba_supervisor::ShaderCache::spirv_budget(size);
    let report = cache.trim(size)?;
    if report.removed_entries > 0 {
        eprintln!(
            "shader cache {}: {} bytes over the SPIR-V share of {size}: removed {} entries ({} bytes)",
            cache.root.display(),
            report.bytes_before.saturating_sub(size),
            report.removed_entries,
            report.removed_bytes
        );
    }
    Ok(())
}

fn configure_cache(
    cache: &ba_supervisor::ShaderCache,
    mut size: u64,
    failure: Option<ba_supervisor::SupervisorError>,
    scratch: &Path,
) {
    let mut reason = failure.map(|e| e.to_string());
    let local = ba_supervisor::ShaderCache {
        root: scratch.join("shader-cache"),
    };
    let root = if size != 0 && reason.is_none() {
        &cache.root
    } else if let Err(error) = local.ensure() {
        let disabled = format!("session shader cache unavailable: {error}; disk caching disabled");
        reason = Some(match reason {
            Some(first) => format!("{first}; {disabled}"),
            None => disabled,
        });
        size = 0;
        scratch
    } else {
        &local.root
    };
    if let Some(reason) = reason {
        eprintln!(
            "shader cache: {reason}; using session scratch {}",
            root.display()
        );
        handlers::session::set_cache_fallback(root, reason);
    } else if ba_supervisor::ShaderCache::driver_paths(root)
        .iter()
        .any(|(key, path)| std::env::var_os(key).is_some_and(|v| v != path.as_os_str()))
    {
        eprintln!(
            "shader cache: overriding launcher cache paths with {}",
            root.display()
        );
    }
    for (name, value) in crate::shader_cache_env(
        root,
        size,
        ba_protocol::platform::gpu_vendor_present(ba_protocol::platform::GpuVendor::Nvidia),
    ) {
        // SAFETY: called during single-threaded `ba_eng_new` before any worker thread starts.
        unsafe { std::env::set_var(name, value) };
    }
}

// ---------------------------------------------------------------------------
// Opaque `EngineBox` (strictly owned by Blood's single main-thread actor)
// ---------------------------------------------------------------------------

pub struct EngineBox {
    engine: NativeEngine,
    state: SessionState,
    handlers: HandlerRegistry,
    specs: SpecRegistry,
    config: BaConfig,
    config_generation: u64,
    cached_entities: Option<(u64, u64)>,
    registered_names: Vec<String>,
    playback: handlers::watch::Playback,
    observe_cursors: HashMap<u64, (handlers::watch::Cursor, Option<u64>)>,
    bku2_cache: ActorBku2Cache,
    bku2_blobs: BlobCas,
    opts: ServerOptions,
    permit: Option<ba_supervisor::Permit>,
    pending_restore: Option<(PathBuf, Value)>,
    shader_cache: Option<(ba_supervisor::ShaderCache, u64)>,
}

impl EngineBox {
    fn idle_tuple(&self) -> (u8, u64) {
        let secs = match self.opts.idle_shutdown {
            Some(d) => d.as_secs(),
            None => self.config.idle_shutdown_secs,
        };
        (u8::from(secs > 0), secs)
    }

    fn base_flags(&self) -> u32 {
        let mut flags = 0u32;
        if self.state.dirty {
            flags |= FLAG_DIRTY;
        }
        if self.state.shutdown_requested {
            flags |= FLAG_SHUTDOWN_REQ;
        }
        if !self.state.snapshots.is_empty() {
            flags |= FLAG_HAS_SNAPSHOTS;
        }
        flags
    }

    fn capture_status_blob(&mut self) -> Result<Vec<u8>, String> {
        let generation = self.state.producer_generation();
        let cached = self
            .cached_entities
            .and_then(|(g, count)| (g == generation).then_some(count));
        let (snapshot, count) = handlers::session::capture_status_snapshot(
            &self.engine,
            &self.state,
            &self.config,
            &self.registered_names,
            cached,
        );
        self.cached_entities = Some((generation, count));
        to_json_bytes(&snapshot)
    }

    fn refresh_config(&mut self) -> bool {
        let Some((generation, next)) = config::live_config() else {
            return false;
        };
        if generation == self.config_generation {
            return false;
        }
        self.config_generation = generation;
        #[cfg(feature = "farm")]
        if next.farm != self.config.farm {
            if next.farm {
                crate::farm::install(&self.opts.runtime_root, &self.opts.session_id);
            } else {
                ba_commands::render_plan::install(None);
            }
        }
        if next.cycles_device != self.config.cycles_device
            && self.engine.gpu_enabled()
            && let Err(error) =
                handlers::render::activate_cycles_device(&mut self.engine, &next.cycles_device)
        {
            crate::actor::log(&format!(
                "config: Cycles device '{}' rejected ({}); keeping '{}'",
                next.cycles_device, error.message, self.config.cycles_device
            ));
        }
        crate::actor::set_log_quiet(next.log_level == "error");
        crate::actor::log(&format!(
            "config: {} changed; applied",
            config::config_path().display()
        ));
        self.config = next;
        true
    }

    fn dispatch(&mut self, req: &Request, admitted: &Admitted) -> Response {
        let started = Instant::now();
        let prev_ext = std::mem::replace(
            &mut self.state.extensions_project,
            req.extensions
                .as_ref()
                .filter(|s| !s.is_empty())
                .map(PathBuf::from),
        );
        let mut result = if config::is_control(admitted.cmd()) {
            let names = self.handlers.names();
            let gpu = handlers::gpu::settings(&self.config, self.engine.gpu_enabled());
            let mut ctx = CommandContext {
                engine: &mut self.engine,
                state: &mut self.state,
                config: &mut self.config,
                registry: &self.specs,
                registered_commands: &names,
            };
            handlers::gpu::run_command(gpu, || {
                config::control(admitted, &mut ctx).unwrap_or_else(|| {
                    Err(CommandError::new(
                        ErrorCode::InternalError,
                        format!("No control handler for '{}'", req.cmd),
                    ))
                })
            })
        } else {
            self.handlers.run(
                admitted,
                &mut self.engine,
                &mut self.state,
                &mut self.config,
                &self.specs,
            )
        };
        self.state.extensions_project = prev_ext;
        if matches!(
            admitted.cmd(),
            "session.reset" | "session.open" | "snapshot.restore"
        ) {
            crate::actor::trim_heap();
        }
        if admitted.cmd() == "session.info"
            && let Ok(Value::Object(ref mut info)) = result
        {
            if let Some(cache) = handlers::session::cache_fallback()
                && let Some(Value::Object(gpu)) = info.get_mut("gpu")
                && !gpu.contains_key("cache_fallback")
            {
                gpu.insert("cache_fallback".to_string(), cache.clone());
            }
            if let Some(fs) = handlers::session::runtime_fs()
                && !info.contains_key("runtime_fs")
            {
                info.insert("runtime_fs".to_string(), json!(fs));
            }
        }
        let elapsed = started.elapsed().as_secs_f64() * 1000.0;
        match result {
            Ok(value) => Response::ok(req.id.clone(), value, elapsed),
            Err(error) => Response::err(req.id.clone(), error.to_body(), elapsed),
        }
    }

    fn selftest(&mut self, steps: i32, step_ms: u64) -> Result<Value, CommandError> {
        let total = steps.max(1);
        let step_sleep = Duration::from_millis(step_ms.min(2000));
        let started = Instant::now();
        for step in 1..=total {
            if cmd_jobs::is_cancelled() {
                return Err(CommandError::new(
                    ErrorCode::JobCancelled,
                    "daemon.selftest cancelled",
                ));
            }
            std::thread::sleep(step_sleep);
            if let Some(scope) = cmd_jobs::current_scope() {
                scope.record_progress(step, total, step as f32 / total as f32, "step");
            }
        }
        Ok(json!({
            "steps": total,
            "step_ms": step_ms,
            "elapsed_ms": round3(started.elapsed().as_secs_f64() * 1000.0),
            "gpu": false,
        }))
    }

    fn encode_cmd_reply(
        &mut self,
        resp: Response,
        scene_changed: bool,
        config_changed: bool,
    ) -> Result<Vec<u8>, String> {
        let mut flags = self.base_flags() | FLAG_HAS_STATUS;
        if resp.ok {
            flags |= FLAG_OK;
        }
        if scene_changed {
            flags |= FLAG_SCENE_CHANGED;
        }
        if config_changed {
            flags |= FLAG_CONFIG_CHANGED;
        }
        let (has_idle, idle_secs) = self.idle_tuple();
        let resp_bytes = to_json_bytes(&resp)?;
        let status_blob = self.capture_status_blob()?;
        let config_blob = if config_changed {
            to_json_bytes(&self.config)?
        } else {
            Vec::new()
        };
        let mut out = Vec::with_capacity(
            4 + 1 + 8 + 1 + 1 + 8 + 12 + resp_bytes.len() + status_blob.len() + config_blob.len(),
        );
        out.extend_from_slice(&flags.to_le_bytes());
        out.push(has_idle);
        out.extend_from_slice(&idle_secs.to_le_bytes());
        out.push(u8::from(self.config.farm));
        out.push(u8::from(self.config.tasks));
        out.extend_from_slice(&self.state.producer_generation().to_le_bytes());
        push_lp(&mut out, &resp_bytes);
        push_lp(&mut out, &status_blob);
        push_lp(&mut out, &config_blob);
        Ok(out)
    }

    fn with_rt<T>(&mut self, f: impl FnOnce(&mut Self) -> T) -> T {
        let root = self.opts.runtime_root.clone();
        ba_protocol::platform::with_runtime_dir(&root, || f(self))
    }
}

/// Create a new `EngineBox` on the calling main thread.
/// Does NOT acquire `LifeLock`, bind a socket, write a session record, spawn
/// any thread, or create a `JobQueue`.
pub fn eng_new(opts_kv: &[(String, String)], direct_abi_tag: u64) -> Result<(u64, Vec<u8>), String> {
    let mut opts = ServerOptions::default();
    let mut socket: Option<PathBuf> = None;
    let mut gpu_set: Option<bool> = None;
    let mut gpu_val: Option<bool> = None;
    let mut gpu_reason: Option<String> = None;
    let mut in_process_gpu = false;
    let mut has_idle_flag: Option<bool> = None;
    let mut idle_secs_val: Option<u64> = None;
    let mut extensions = ba_ext::Policy::default();

    for (k, v) in opts_kv {
        match k.as_str() {
            "session" | "session_id" if !v.is_empty() => opts.session_id = v.clone(),
            "socket" | "socket_path" if !v.is_empty() => socket = Some(PathBuf::from(v)),
            "runtime_root" if !v.is_empty() => opts.runtime_root = PathBuf::from(v),
            "token" => opts.token = Some(v.clone()),
            "has_token" if parse_bool(v) && opts.token.is_none() => {
                opts.token = Some(String::new());
            }
            "gpu_set" => gpu_set = Some(parse_bool(v)),
            "gpu" if !v.trim().is_empty() => gpu_val = Some(parse_bool(v)),
            "gpu_reason" if !v.trim().is_empty() => gpu_reason = Some(v.clone()),
            "in_process_gpu" => in_process_gpu = parse_bool(v),
            "has_idle_shutdown" => has_idle_flag = Some(parse_bool(v)),
            "idle_shutdown_secs" if !v.trim().is_empty() => {
                let secs = v
                    .trim()
                    .parse::<u64>()
                    .map_err(|_| format!("invalid idle_shutdown_secs '{v}'"))?;
                idle_secs_val = Some(secs);
            }
            "config" | "config_path" if !v.trim().is_empty() => {
                opts.config_path = Some(PathBuf::from(v));
            }
            "max_jobs" if !v.trim().is_empty() => {
                let n = v
                    .trim()
                    .parse::<usize>()
                    .map_err(|_| format!("invalid max_jobs '{v}'"))?;
                opts.max_jobs_retained = n.max(8);
            }
            "log_level" if !v.trim().is_empty() => opts.log_level = Some(v.clone()),
            "no_default_extensions" => {
                if parse_bool(v) {
                    extensions.defaults_enabled = false;
                }
            }
            "disable_extension" if !v.is_empty() => {
                extensions.disable(v).map_err(|e| e.to_string())?;
            }
            "park_on_idle" => {}
            _ => {}
        }
    }

    if has_idle_flag != Some(false)
        && let Some(secs) = idle_secs_val
    {
        opts.idle_shutdown = Some(Duration::from_secs(secs));
    }

    let mut gpu_flag: Option<(bool, String)> = if gpu_set == Some(false) {
        None
    } else {
        gpu_val.map(|enabled| {
            let reason = gpu_reason
                .clone()
                .unwrap_or_else(|| if enabled { "--gpu" } else { "--no-gpu" }.to_owned());
            (enabled, reason)
        })
    };
    if in_process_gpu {
        if matches!(&gpu_flag, Some((false, flag)) if flag == "--no-gpu") {
            return Err("--in-process-gpu conflicts with --no-gpu".into());
        }
        gpu_flag = Some((true, "--in-process-gpu".into()));
    }

    extensions.set_process();
    opts.socket_path = socket
        .unwrap_or_else(|| ba_supervisor::socket_path_for(&opts.runtime_root, &opts.session_id));
    if let Err(error) = ba_supervisor::check_socket_path(&opts.socket_path, &opts.runtime_root) {
        return Err(format!("{error}. {}", error.hint()));
    }

    crate::install_build_identity();
    handlers::blood::set_direct_host_info(true, direct_abi_tag);
    handlers::gpu::mark_daemon_process();
    cmd_jobs::reset_stopping();

    let runtime_root = opts.runtime_root.clone();
    ba_protocol::platform::with_runtime_dir(&runtime_root, || {
        ba_core::perf_ring::global().configure(
            ba_core::perf_ring::PerfRole::Daemon,
            &opts.runtime_root,
            &opts.session_id,
        );
        if let Some(path) = &opts.config_path {
            config::set_config_path_override(Some(path.clone()));
        }
        let (initial_cfg, _) = config::load_config();
        let cli_override = in_process_gpu
            || match &gpu_flag {
                Some((false, flag)) if flag == "--no-gpu" => true,
                Some((true, flag)) if flag == "--gpu" => {
                    std::env::var("BAKU_GPU").ok().as_deref() != Some("1")
                }
                _ => false,
            };
        let mut gpu = match gpu_flag {
            Some((enabled, reason)) => ba_protocol::GpuDecision { enabled, reason },
            None => initial_cfg.gpu_decision(ba_protocol::platform::usable_gpu_device),
        };
        if !cli_override
            && let Ok(reason) = std::env::var(ba_protocol::platform::ENV_GPU_REASON)
            && !reason.trim().is_empty()
        {
            gpu.reason = reason;
        }
        opts.gpu = gpu.enabled;
        handlers::gpu::set_reason(gpu.reason);
        handlers::gpu::remember_session(
            &opts.session_id,
            ba_supervisor::life_lock_path(&opts.runtime_root, &opts.session_id),
        );

        let runtime_fs = ba_supervisor::runtime_fs_network(&opts.runtime_root);
        let runtime_fs_str = runtime_fs.clone().unwrap_or_default();
        handlers::session::set_runtime_fs(runtime_fs);

        let shader_cache = ba_supervisor::ShaderCache::resolve(&initial_cfg, &opts.runtime_root);
        let cache_size = initial_cfg.shader_cache_size;
        let cache_failure = trim_shader_cache(&shader_cache, cache_size).err();
        let persistent_cache = cache_size > 0 && cache_failure.is_none();

        let scratch_path = ba_commands::state::session_dir(
            &ba_protocol::platform::scratch_dir_in(&opts.runtime_root),
            &opts.session_id,
        );
        let scratch = ba_supervisor::OwnedDir::create(&scratch_path)
            .map_err(|e| crate::runtime_dir_error("create", &scratch_path, e))?;
        point_temp_at(scratch.path());
        configure_cache(&shader_cache, cache_size, cache_failure, scratch.path());

        let (policy, _) = config::load_config();
        policy.validate_host_policy()?;
        let parked_gpu = ba_supervisor::parking::worker_gpu(&opts.runtime_root, &opts.session_id)?;
        let restore = ba_supervisor::parking::document(&opts.runtime_root, &opts.session_id)?;
        if restore.is_none() && std::env::var_os("BAKU_REQUIRE_CHECKPOINT").is_some() {
            return Err(
                "SESSION_RESTORE_FAILED: the requested checkpoint is no longer available".into(),
            );
        }
        if let Some((_, meta)) = &restore {
            if meta["build"]["commit"] != env!("BA_BUILD_COMMIT")
                && !(meta["dirty"] == false && meta["upgrade_to"] == env!("BA_BUILD_COMMIT"))
            {
                return Err(
                    "SESSION_RESTORE_FAILED: checkpoint needs the original daemon build".into(),
                );
            }
            config::restore_session_overrides(
                serde_json::from_value(meta["overrides"].clone()).map_err(|e| e.to_string())?,
            )?;
        }

        let local_gpu = in_process_gpu && opts.gpu;
        boot::enter(Stage::Blender);
        let permit = local_gpu
            .then(|| {
                ba_supervisor::Permit::acquire_with_prefix(
                    policy.max_gpu_sessions,
                    &ba_supervisor::gpu_slot_prefix(&policy),
                )
            })
            .transpose()?;
        let mut engine =
            NativeEngine::init_default(local_gpu).map_err(|e| format!("ba_init failed: {e}"))?;
        if !local_gpu {
            handlers::gpu::renderer_state(
                json!({
                    "enabled": opts.gpu,
                    "backend": if opts.gpu { "lazy" } else { "NONE" },
                    "cycles_device": if opts.gpu { policy.cycles_device.as_str() } else { "CPU" },
                }),
                None,
            );
            if opts.gpu {
                let hook = *RENDER_HOOK.read().unwrap_or_else(|e| e.into_inner());
                let exec: Box<dyn ba_commands::render_executor::RenderExecutor> = match hook {
                    Some((cb, ctx)) => Box::new(crate::renderer::CallbackExecutor::new(
                        &opts, cb, ctx,
                    )),
                    None => Box::new(crate::renderer::Local::new(&opts)),
                };
                ba_commands::render_executor::install(Some(exec));
            }
        }
        boot::enter(Stage::Devices);
        let (cfg, cfg_status) = crate::actor::start(&mut engine, &opts);
        if restore.is_none() {
            handlers::session::init_scene_device(&mut engine, &cfg).map_err(|e| e.message)?;
        }

        let state = SessionState::in_dir(&opts.session_id, scratch);
        let handlers_reg = HandlerRegistry::new();
        let registered_names = handlers_reg.names();
        let specs = SpecRegistry::load_all();
        let blender_version = engine.version();
        let has_restore = restore.is_some();

        let mut boxed = Box::new(EngineBox {
            engine,
            state,
            handlers: handlers_reg,
            specs,
            config: cfg,
            config_generation: 0,
            cached_entities: None,
            registered_names,
            playback: Default::default(),
            observe_cursors: HashMap::new(),
            bku2_cache: Default::default(),
            bku2_blobs: Default::default(),
            opts,
            permit,
            pending_restore: restore,
            shader_cache: persistent_cache.then_some((shader_cache, cache_size)),
        });

        cmd_jobs::set_engine_ready(true);
        let (has_idle, idle_secs) = boxed.idle_tuple();
        let parked_gpu_u8 = match parked_gpu {
            None => 0u8,
            Some(false) => 1u8,
            Some(true) => 2u8,
        };
        let config_path_s = cfg_status.path.to_string_lossy().into_owned();
        let config_blob = to_json_bytes(&boxed.config)?;
        let status_blob = boxed.capture_status_blob()?;
        let producer_gen = boxed.state.producer_generation();

        let mut out = Vec::new();
        out.push(u8::from(boxed.opts.gpu));
        out.push(has_idle);
        out.extend_from_slice(&idle_secs.to_le_bytes());
        out.push(u8::from(has_restore));
        out.push(parked_gpu_u8);
        out.push(u8::from(boxed.config.farm));
        out.push(u8::from(boxed.config.tasks));
        out.push(u8::from(boxed.state.dirty));
        out.extend_from_slice(&producer_gen.to_le_bytes());
        push_str(&mut out, &blender_version);
        push_str(&mut out, &config_path_s);
        push_lp(&mut out, &config_blob);
        push_lp(&mut out, &status_blob);
        push_str(&mut out, &runtime_fs_str);

        let handle = Box::into_raw(boxed) as usize as u64;
        Ok((handle, out))
    })
}

/// # Safety
/// `handle` must be a live handle returned by [`eng_new`] and not concurrently accessed.
unsafe fn borrow_eng<'a>(handle: u64) -> Result<&'a mut EngineBox, String> {
    if handle == 0 {
        return Err("null EngineBox handle".into());
    }
    // SAFETY: caller guarantees `handle` is a unique live `Box<EngineBox>` pointer
    // on the main actor thread.
    Ok(unsafe { &mut *(handle as usize as *mut EngineBox) })
}

/// Destroy an `EngineBox` created by [`eng_new`].
///
/// # Safety
/// `handle` must be `0` or a live handle returned by [`eng_new`] that will not be used again.
pub unsafe fn eng_free(handle: u64) {
    if handle == 0 {
        return;
    }
    // SAFETY: caller transfers sole ownership of the `Box<EngineBox>`.
    let mut boxed = unsafe { Box::from_raw(handle as usize as *mut EngineBox) };
    cmd_jobs::set_engine_ready(false);
    drop(boxed.permit.take());
    ba_commands::render_executor::install(None);
    let shader_cache = boxed.shader_cache.take();
    drop(boxed);
    if let Some((cache, size)) = shader_cache
        && let Err(error) = trim_shader_cache(&cache, size)
    {
        eprintln!("shader cache {}: {error}", cache.root.display());
    }
}

/// Execute one synchronous command / panel / invoke / set_frame / farm_preflight on `eng`.
///
/// # Safety
/// `handle` must be a live `EngineBox` on the main thread; non-zero `cancel_ptr`
/// must point to a live 4-byte-aligned C11 `_Atomic uint32_t` for this call.
pub unsafe fn eng_exec_cmd(handle: u64, req_bin: &[u8], cancel_ptr: u64) -> Result<Vec<u8>, String> {
    let eng = unsafe { borrow_eng(handle) }?;
    eng.with_rt(|eng| {
        let mut r = Reader::new(req_bin);
        let work_kind = r.u8()?;
        let frame_i32 = r.i32()?;
        let pf_flags = r.u8()?;
        let raw_req = r.lp()?;
        let warnings_raw = r.lp()?;
        let warnings = decode_bsl(warnings_raw)?;
        let caller_scene_rev = if r.remaining() >= 8 {
            Some(r.u64()?)
        } else {
            None
        };

        let mut config_changed = eng.refresh_config();
        let before_cfg = to_json_bytes(&eng.config)?;
        let _ = eng.engine.flush_deferred_eval();
        let before_gen = eng.state.producer_generation();

        let is_panel = work_kind == 1;
        if !is_panel {
            handlers::session::work_started();
        }
        struct WorkDone(bool);
        impl Drop for WorkDone {
            fn drop(&mut self) {
                if self.0 {
                    handlers::session::work_finished();
                }
            }
        }
        let _wd = WorkDone(!is_panel);

        let mut req: Request = if raw_req.is_empty() && work_kind == 3 {
            Request::new("scene.set_frame", json!({"frame": frame_i32}))
        } else {
            serde_json::from_slice(raw_req).map_err(|e| format!("invalid legacy request: {e}"))?
        };
        let _ = ba_spec::deprecated::canonicalize(&req.cmd, &mut req.params);

        let mut resp = if cancel_ptr_is_set(cancel_ptr) {
            let error = CommandError::new(
                ErrorCode::JobCancelled,
                "Cancelled before it ran: the client disconnected",
            );
            Response::err(req.id.clone(), error.to_body(), 0.0)
        } else {
            with_cancel(cancel_ptr, || match work_kind {
                0..=2 => match server::admit(&req) {
                    Ok(admitted) => {
                        let admitted = admitted.queued();
                        let work = match work_kind {
                            1 => Work::Panel(admitted),
                            2 => Work::Invoke(admitted),
                            _ => Work::Command(admitted),
                        };
                        let b_doc = eng.engine.doc_generation();
                        let b_rev = eng.engine.snapshot().revision();
                        let b_touch = eng.state.script_touch_epoch;
                        #[cfg(feature = "farm")]
                        let _cloud = if work_kind != 1 {
                            Some(crate::actor::CloudPermit::enter(
                                crate::actor::CloudPermit::for_request(&req, &work),
                            ))
                        } else {
                            None
                        };
                        let adm = match &work {
                            Work::Command(a) | Work::Panel(a) | Work::Invoke(a) => a,
                            _ => unreachable!(),
                        };
                        let response = eng.dispatch(&req, adm);
                        if eng.engine.doc_generation() != b_doc
                            || eng.engine.snapshot().revision() != b_rev
                            || eng.state.script_touch_epoch != b_touch
                        {
                            eng.playback.invalidate();
                        }
                        response
                    }
                    Err(e) => Response::err(req.id.clone(), e.to_body(), 0.0),
                },
                3 => match handlers::watch::set_frame(&mut eng.engine, &mut eng.state, frame_i32) {
                    Ok(()) => {
                        eng.playback.frame_changed();
                        Response::ok(req.id.clone(), json!({"frame": frame_i32}), 0.0)
                    }
                    Err(e) => {
                        eng.playback.invalidate();
                        Response::err(req.id.clone(), e.to_body(), 0.0)
                    }
                },
                4 => {
                    #[cfg(feature = "farm")]
                    {
                        let (_, mut pf_params) = cmd_jobs::extract_job_options(&req.params);
                        let req_gpu_param = pf_params
                            .as_object_mut()
                            .and_then(|o| o.remove("_cloud_require_gpu"))
                            .and_then(|v| v.as_bool())
                            .unwrap_or(false);
                        let cloud_only_param = pf_params
                            .as_object_mut()
                            .and_then(|o| o.remove("_cloud_only"))
                            .and_then(|v| v.as_bool())
                            .unwrap_or(false);
                        let require_gpu = (pf_flags & 1) != 0 || req_gpu_param;
                        let cloud_only = (pf_flags & 2) != 0 || cloud_only_param;
                        let check_req = Request {
                            id: req.id.clone(),
                            cmd: "render.sequence".to_owned(),
                            params: pf_params,
                            token: req.token.clone(),
                            protocol: req.protocol,
                            extensions: req.extensions.clone(),
                        };
                        match server::admit(&check_req) {
                            Ok(admitted) => {
                                let started = Instant::now();
                                let names = eng.handlers.names();
                                let mut ctx = CommandContext {
                                    engine: &mut eng.engine,
                                    state: &mut eng.state,
                                    config: &mut eng.config,
                                    registry: &eng.specs,
                                    registered_commands: &names,
                                };
                                let res = handlers::render::preflight_farm_sequence_with_mode(
                                    &mut ctx,
                                    admitted.params(),
                                    require_gpu,
                                    cloud_only,
                                );
                                let elapsed = started.elapsed().as_secs_f64() * 1000.0;
                                match res {
                                    Ok(v) => Response::ok(req.id.clone(), v, elapsed),
                                    Err(e) => Response::err(req.id.clone(), e.to_body(), elapsed),
                                }
                            }
                            Err(e) => Response::err(req.id.clone(), e.to_body(), 0.0),
                        }
                    }
                    #[cfg(not(feature = "farm"))]
                    {
                        let _ = pf_flags;
                        Response::err(
                            req.id.clone(),
                            CommandError::new(
                                ErrorCode::UnknownCommand,
                                "render.farm_preflight requires the farm feature",
                            )
                            .to_body(),
                            0.0,
                        )
                    }
                }
                other => Response::err(
                    req.id.clone(),
                    CommandError::new(
                        ErrorCode::InternalError,
                        format!("unknown work_kind {other}"),
                    )
                    .to_body(),
                    0.0,
                ),
            })
        };

        let scene_changed = (resp.ok && matches!(work_kind, 2 | 3))
            || (work_kind == 0 && before_gen != eng.state.producer_generation());
        if scene_changed
            && matches!(work_kind, 2 | 3)
            && let Some(result) = resp.result.as_mut()
        {
            let rev = caller_scene_rev
                .map(|r| r.saturating_add(1))
                .unwrap_or_else(|| eng.state.producer_generation());
            result["scene_revision"] = rev.into();
        }
        if !config_changed && to_json_bytes(&eng.config)? != before_cfg {
            config_changed = true;
        }
        let resp = server::with_deprecations(resp, &warnings).with_build(server::build());
        eng.encode_cmd_reply(resp, scene_changed, config_changed)
    })
}

/// Execute one queued background job on `eng`.
///
/// # Safety
/// `handle` must be a live `EngineBox` on the main thread; non-zero `cancel_ptr`
/// and `progress_cb` must remain valid for the duration of this call.
pub unsafe fn eng_exec_job(
    handle: u64,
    job_bin: &[u8],
    cancel_ptr: u64,
    progress_cb: u64,
    progress_ctx: u64,
) -> Result<Vec<u8>, String> {
    let eng = unsafe { borrow_eng(handle) }?;
    eng.with_rt(|eng| {
        let mut r = Reader::new(job_bin);
        let _kind = r.u8()?;
        let job_id = r.lp_str()?.to_owned();
        let cmd = r.lp_str()?.to_owned();
        let raw_params = r.lp()?;
        let req_id = r.lp_str()?.to_owned();
        let ext_str = if r.remaining() >= 4 {
            let s = r.lp_str()?;
            (!s.is_empty()).then(|| s.to_owned())
        } else {
            None
        };
        let ext_dir = ext_str.as_deref().map(PathBuf::from);
        let total_frames = if r.remaining() >= 4 { r.i32()? } else { 0 };

        let params: Value = if raw_params.is_empty() {
            json!({})
        } else {
            serde_json::from_slice(raw_params).map_err(|e| format!("invalid job params: {e}"))?
        };

        let mut config_changed = eng.refresh_config();
        let before_cfg = to_json_bytes(&eng.config)?;
        let before_gen = eng.state.producer_generation();
        eng.playback.invalidate();

        let cancel = Arc::new(AtomicBool::new(cancel_ptr_is_set(cancel_ptr)));
        let seq = Arc::new(AtomicU64::new(0));
        let cb: Option<ProgressCb> = if progress_cb == 0 {
            None
        } else {
            // SAFETY: caller guarantees `progress_cb` matches `ProgressCb`.
            Some(unsafe {
                std::mem::transmute_copy::<usize, ProgressCb>(&(progress_cb as usize))
            })
        };
        let scope = Arc::new(
            cmd_jobs::JobScope::new(job_id.clone(), Arc::clone(&cancel), move |event| {
                let Some(cb) = cb else { return };
                let s = seq.fetch_add(1, Ordering::Relaxed) + 1;
                let ts = now_ms();
                let raw_ev = serde_json::to_vec(&event).unwrap_or_default();
                let mut buf = Vec::with_capacity(8 + 8 + 8 + 1 + 12 + event.stage.len() + raw_ev.len() + 12);
                buf.extend_from_slice(&s.to_le_bytes());
                buf.extend_from_slice(&ts.to_le_bytes());
                buf.extend_from_slice(&(event.progress as f64).to_bits().to_le_bytes());
                buf.push(1u8);
                push_str(&mut buf, &event.stage);
                push_str(&mut buf, "");
                push_lp(&mut buf, &raw_ev);
                buf.extend_from_slice(&event.frame.to_le_bytes());
                buf.extend_from_slice(&event.frames_done.to_le_bytes());
                buf.extend_from_slice(&event.total_frames.to_le_bytes());
                cb(progress_ctx, buf.as_ptr(), buf.len());
            })
            .with_total_frames(total_frames),
        );

        let started = Instant::now();
        handlers::session::work_started();
        let prev_ext = eng.state.extensions_project.clone();
        if let Some(dir) = ext_dir {
            eng.state.extensions_project = Some(dir);
        }

        // SAFETY: caller guarantees non-zero `cancel_ptr` stays valid for this call.
        let outcome = unsafe {
            cmd_jobs::with_external_cancel_ptr(cancel_ptr as usize, || {
                cmd_jobs::with_job_scope(Arc::clone(&scope), || {
                    if cmd == "daemon.selftest" {
                        let steps = params
                            .get("steps")
                            .and_then(Value::as_i64)
                            .unwrap_or(20)
                            .clamp(1, 5000) as i32;
                        let step_ms = params
                            .get("step_ms")
                            .and_then(Value::as_u64)
                            .unwrap_or(25)
                            .min(2000);
                        eng.selftest(steps, step_ms)
                    } else {
                        let mut req = Request::new(&cmd, params.clone());
                        if !req_id.is_empty() {
                            req.id = Some(req_id.clone());
                        }
                        req.extensions = ext_str.clone();
                        let admitted = server::admit(&req)?.queued();
                        #[cfg(feature = "farm")]
                        let _cloud = {
                            let work = Work::Command(admitted.clone());
                            crate::actor::CloudPermit::enter(
                                crate::actor::CloudPermit::for_request(&req, &work),
                            )
                        };
                        eng.handlers.run(
                            &admitted,
                            &mut eng.engine,
                            &mut eng.state,
                            &mut eng.config,
                            &eng.specs,
                        )
                    }
                })
            })
        };

        eng.state.extensions_project = prev_ext;
        handlers::session::work_finished();
        crate::actor::trim_heap();
        let elapsed = started.elapsed().as_secs_f64() * 1000.0;
        let cancelled = cancel.load(Ordering::Relaxed) || cancel_ptr_is_set(cancel_ptr);

        let (outcome_u8, payload_blob, label) = match outcome {
            Ok(val) => (0u8, to_json_bytes(&val)?, "succeeded"),
            Err(err) if cancelled || err.code == ErrorCode::JobCancelled => {
                (2u8, err.message.into_bytes(), "cancelled")
            }
            Err(err) => {
                let body = err.to_body();
                let mut blob = encode_bsl([
                    body.code.as_str(),
                    body.message.as_str(),
                    body.fix_hint.as_deref().unwrap_or(""),
                ]);
                push_lp(&mut blob, &to_json_bytes(&body)?);
                (1u8, blob, "failed")
            }
        };
        crate::actor::log(&format!("job {job_id} {label} in {elapsed:.1} ms"));

        if !config_changed && to_json_bytes(&eng.config)? != before_cfg {
            config_changed = true;
        }
        let mut flags = eng.base_flags() | FLAG_HAS_STATUS;
        if outcome_u8 == 0 {
            flags |= FLAG_OK;
        }
        if eng.state.producer_generation() != before_gen {
            flags |= FLAG_SCENE_CHANGED;
        }
        if config_changed {
            flags |= FLAG_CONFIG_CHANGED;
        }
        let status_blob = eng.capture_status_blob()?;
        let config_blob = if config_changed {
            to_json_bytes(&eng.config)?
        } else {
            Vec::new()
        };
        let mut out = Vec::new();
        out.push(outcome_u8);
        out.extend_from_slice(&flags.to_le_bytes());
        out.extend_from_slice(&eng.state.producer_generation().to_le_bytes());
        push_lp(&mut out, &payload_blob);
        push_lp(&mut out, &status_blob);
        push_lp(&mut out, &config_blob);
        Ok(out)
    })
}

fn decode_bku1_request(op: u8, id: u32, body: &[u8]) -> Result<binary::Request, String> {
    let len = u32::try_from(body.len()).map_err(|_| "BKU1 body exceeds u32::MAX")?;
    let mut header = [0u8; 12];
    header[0] = op;
    header[4..8].copy_from_slice(&id.to_le_bytes());
    header[8..12].copy_from_slice(&len.to_le_bytes());
    let mut input = header.as_slice().chain(body);
    binary::Request::read(&mut input, HEADER).map_err(|e| e.to_string())
}

fn bku1_error_frame(id: u32, code: &str, message: &str, fix_hint: &str) -> Result<Vec<u8>, String> {
    BinResp::Error {
        code: code.to_owned(),
        message: message.to_owned(),
        fix_hint: fix_hint.to_owned(),
    }
    .prefix(id, 0)
    .map_err(|e| e.to_string())
}

fn bku1_header_frame(id: u32, header: &Value) -> Result<Vec<u8>, String> {
    binary::from_header(header)
        .and_then(|r| r.prefix(id, 0))
        .map_err(|e| e.to_string())
}

/// Execute one already-authenticated `BKU1` call on `eng`.
///
/// # Safety
/// `handle` must be a live `EngineBox` on the main thread; non-zero `cancel_ptr`
/// must point to a live 4-byte-aligned C11 `_Atomic uint32_t` for this call.
pub unsafe fn eng_exec_bku1(
    handle: u64,
    op: u8,
    id: u32,
    body: &[u8],
    cancel_ptr: u64,
) -> Result<Vec<u8>, String> {
    let eng = unsafe { borrow_eng(handle) }?;
    eng.with_rt(|eng| {
        if body.len() < 8 {
            return Err("truncated eng_exec_bku1 body (missing caller_scene_rev)".into());
        }
        let caller_scene_rev = u64::from_le_bytes(body[..8].try_into().unwrap());
        let body = &body[8..];
        let req = match decode_bku1_request(op, id, body) {
            Ok(r) => r,
            Err(msg) => {
                let frame = bku1_header_frame(0, &json!({"error": msg}))?;
                let mut out = Vec::new();
                out.extend_from_slice(&eng.base_flags().to_le_bytes());
                out.extend_from_slice(&eng.state.producer_generation().to_le_bytes());
                push_lp(&mut out, &frame);
                push_lp(&mut out, &[]);
                return Ok(out);
            }
        };

        let before_gen = eng.state.producer_generation();
        let mut scene_changed = false;
        let mut ok = false;
        let _ = eng.engine.flush_deferred_eval();

        let wire = match req.call {
            call @ (Call::SessionInfo { .. }
            | Call::RenderFrame { .. }
            | Call::RenderSequence { .. }
            | Call::ProgramRun { .. }) => {
                let is_work = matches!(
                    call,
                    Call::RenderFrame { .. }
                        | Call::RenderSequence { .. }
                        | Call::ProgramRun { .. }
                );
                if is_work {
                    handlers::session::work_started();
                }
                let res = if cancel_ptr_is_set(cancel_ptr) {
                    Err(CommandError::new(
                        ErrorCode::JobCancelled,
                        "Cancelled before it ran: the client disconnected",
                    ))
                } else {
                    with_cancel(cancel_ptr, || match call {
                        Call::SessionInfo {
                            want_digest,
                            camera,
                            ..
                        } => handlers::session::session_info_binary(
                            &eng.engine,
                            &mut eng.state,
                            want_digest,
                            camera.as_deref(),
                        )
                        .map(|info| BinResp::SessionInfo {
                            session_id: info.session_id,
                            pid: info.pid,
                            producer_generation: info.producer_generation,
                            scene: info.scene,
                            filepath: info.filepath,
                            dirty: info.dirty,
                            sequence_digest: info.sequence_digest,
                        }),
                        Call::RenderFrame {
                            frame,
                            width,
                            height,
                            percentage,
                            samples,
                            engine,
                            device,
                            file_format,
                            film_transparent,
                            camera,
                            scene,
                            passes,
                            path,
                            use_cache,
                            ..
                        } => {
                            let names = eng.handlers.names();
                            let mut ctx = CommandContext {
                                engine: &mut eng.engine,
                                state: &mut eng.state,
                                config: &mut eng.config,
                                registry: &eng.specs,
                                registered_commands: &names,
                            };
                            handlers::render::render_frame_binary(
                                &mut ctx,
                                &handlers::render::BinaryRenderFrameReq {
                                    frame,
                                    width,
                                    height,
                                    percentage,
                                    samples,
                                    engine,
                                    device,
                                    file_format,
                                    film_transparent,
                                    camera,
                                    scene,
                                    passes,
                                    path,
                                    use_cache,
                                },
                            )
                            .map(|r| BinResp::RenderFrame {
                                path: r.path,
                                frame: r.frame,
                                width: r.width,
                                height: r.height,
                                file_format: r.file_format,
                                bytes: r.bytes,
                                producer_generation: r.producer_generation,
                                cached: r.cached,
                            })
                        }
                        Call::RenderSequence {
                            start,
                            end,
                            step,
                            frames,
                            width,
                            height,
                            percentage,
                            samples,
                            engine,
                            device,
                            file_format,
                            film_transparent,
                            camera,
                            scene,
                            passes,
                            output_dir,
                            use_cache,
                            ..
                        } => {
                            let names = eng.handlers.names();
                            let mut ctx = CommandContext {
                                engine: &mut eng.engine,
                                state: &mut eng.state,
                                config: &mut eng.config,
                                registry: &eng.specs,
                                registered_commands: &names,
                            };
                            handlers::render::render_sequence_binary(
                                &mut ctx,
                                &handlers::render::BinaryRenderSequenceReq {
                                    start,
                                    end,
                                    step,
                                    frames,
                                    width,
                                    height,
                                    percentage,
                                    samples,
                                    engine,
                                    device,
                                    file_format,
                                    film_transparent,
                                    camera,
                                    scene,
                                    passes,
                                    output_dir,
                                    use_cache,
                                },
                            )
                            .map(|r| BinResp::RenderSequence {
                                sequence_digest: r.sequence_digest,
                                producer_generation: r.producer_generation,
                                cached_count: r.cached_count,
                                rendered_count: r.rendered_count,
                                frames: r
                                    .frames
                                    .into_iter()
                                    .map(|f| RenderedFrame {
                                        frame: f.frame,
                                        path: f.path,
                                        cached: f.cached,
                                    })
                                    .collect(),
                            })
                        }
                        Call::ProgramRun {
                            mode,
                            program,
                            cwd,
                            inputs,
                            args,
                            denoise,
                            include_qa,
                            ..
                        } => {
                            let b_doc = eng.engine.doc_generation();
                            let b_rev = eng.engine.snapshot().revision();
                            let b_touch = eng.state.script_touch_epoch;
                            let names = eng.handlers.names();
                            let runtime_root = eng.opts.runtime_root.clone();
                            let mut ctx = CommandContext {
                                engine: &mut eng.engine,
                                state: &mut eng.state,
                                config: &mut eng.config,
                                registry: &eng.specs,
                                registered_commands: &names,
                            };
                            let req = handlers::blood::BinaryProgramRunReq {
                                mode,
                                program,
                                cwd,
                                inputs,
                                args: args.into_iter().map(|a| (a.key, a.value)).collect(),
                                denoise,
                                include_qa,
                            };
                            let out = handlers::blood::program_run_binary(
                                &mut ctx,
                                &req,
                                Some(&runtime_root),
                            );
                            if out.is_ok() {
                                ctx.state.command_count += 1;
                            }
                            if eng.engine.doc_generation() != b_doc
                                || eng.engine.snapshot().revision() != b_rev
                                || eng.state.script_touch_epoch != b_touch
                            {
                                eng.playback.invalidate();
                            }
                            out.map(|r| BinResp::ProgramRun {
                                cache_hit: r.cache_hit,
                                compile_ms: r.compile_ms,
                                dlopen_exec_ms: r.dlopen_exec_ms,
                                sync_ms: r.sync_ms,
                                flush_ms: r.flush_ms,
                                worker_render_ms: r.worker_render_ms,
                                worker_pid: r.worker_pid,
                                artifact_hash: r.artifact_hash,
                            })
                        }
                        _ => unreachable!(),
                    })
                };
                if is_work {
                    handlers::session::work_finished();
                }
                match res {
                    Ok(resp) => {
                        ok = true;
                        resp.prefix(id, 0).map_err(|e| e.to_string())?
                    }
                    Err(err) => {
                        let body = err.to_body();
                        let code = body
                            .details
                            .as_ref()
                            .and_then(|d| d.get("blood_code"))
                            .and_then(Value::as_str)
                            .unwrap_or_else(|| body.code.as_str());
                        bku1_error_frame(
                            id,
                            code,
                            &body.message,
                            body.fix_hint.as_deref().unwrap_or(""),
                        )?
                    }
                }
            }
            Call::SetFrame { frame, .. } => {
                handlers::session::work_started();
                let res = with_cancel(cancel_ptr, || {
                    handlers::watch::set_frame(&mut eng.engine, &mut eng.state, frame)
                });
                handlers::session::work_finished();
                match res {
                    Ok(()) => {
                        eng.playback.frame_changed();
                        ok = true;
                        scene_changed = true;
                        bku1_header_frame(
                            id,
                            &json!({
                                "frame": frame,
                                "scene_revision": caller_scene_rev.saturating_add(1),
                            }),
                        )?
                    }
                    Err(e) => {
                        eng.playback.invalidate();
                        bku1_header_frame(id, &json!({"error": e.to_body()}))?
                    }
                }
            }
            Call::AnimKeysList { .. } => {
                let lreq = Request::new("anim.keys.list", json!({}));
                let hdr = match server::admit(&lreq) {
                    Ok(adm) => {
                        let resp = with_cancel(cancel_ptr, || eng.dispatch(&lreq, &adm));
                        if let Some(err) = resp.error {
                            json!({"error": err})
                        } else {
                            ok = true;
                            resp.result.unwrap_or(Value::Null)
                        }
                    }
                    Err(e) => json!({"error": e.to_body()}),
                };
                bku1_header_frame(id, &hdr)?
            }
            Call::AnimKeysEdit {
                operation, input, ..
            } => {
                let hdr = if !session_rpc::BKU2_ANIM_EDIT_OPS.contains(&operation.as_str()) {
                    json!({"error": "unknown anim.keys.edit operation"})
                } else {
                    let lreq = Request::new(&operation, input.into_input());
                    match server::admit(&lreq) {
                        Ok(adm) => {
                            handlers::session::work_started();
                            let resp = with_cancel(cancel_ptr, || eng.dispatch(&lreq, &adm));
                            handlers::session::work_finished();
                            if let Some(err) = resp.error {
                                json!({"error": err})
                            } else {
                                ok = true;
                                scene_changed = true;
                                eng.playback.invalidate();
                                let mut result = resp.result.unwrap_or(Value::Null);
                                if let Some(o) = result.as_object_mut() {
                                    o.remove("scene_revision");
                                }
                                json!({
                                    "anim_edit": true,
                                    "result": result,
                                    "scene_revision": caller_scene_rev.saturating_add(1),
                                })
                            }
                        }
                        Err(e) => json!({"error": e.to_body()}),
                    }
                };
                bku1_header_frame(id, &hdr)?
            }
            Call::ExtList { .. } => {
                let hdr = match ext_list_json(None) {
                    Ok(v) => {
                        ok = true;
                        v
                    }
                    Err(e) => json!({"error": e}),
                };
                bku1_header_frame(id, &hdr)?
            }
            Call::ExtPanel { .. } | Call::ExtOverlay { .. } | Call::ExtInvoke { .. } => {
                bku1_header_frame(
                    id,
                    &json!({
                        "error": "v1 JavaScript extensions have been removed; use ba-ext v2 native Blood extensions"
                    }),
                )?
            }
            _ => bku1_error_frame(id, "VALIDATION_ERROR", "Unsupported binary RPC opcode", "")?,
        };

        if eng.state.producer_generation() != before_gen {
            scene_changed = true;
        }
        let mut flags = eng.base_flags() | FLAG_HAS_STATUS;
        if ok {
            flags |= FLAG_OK;
        }
        if scene_changed {
            flags |= FLAG_SCENE_CHANGED;
        }
        let status_blob = eng.capture_status_blob()?;
        let mut out = Vec::new();
        out.extend_from_slice(&flags.to_le_bytes());
        out.extend_from_slice(&eng.state.producer_generation().to_le_bytes());
        push_lp(&mut out, &wire);
        push_lp(&mut out, &status_blob);
        Ok(out)
    })
}

fn ext_list_json(extensions: Option<&str>) -> Result<Value, String> {
    let project = session_rpc::resolve_extensions_project(extensions);
    let registry = session_rpc::cached_registry(project).map_err(|e| e.to_string())?;
    let mut items = Vec::new();
    for m in registry.manifests().map_err(|e| e.to_string())? {
        let mut item = json!({
            "id": m.id,
            "version": m.version,
            "summary": m.summary,
            "operations": m.operations.keys().collect::<Vec<_>>(),
        });
        if let Some(spec) = m.panel {
            item["panel"] = json!(spec);
        }
        items.push(item);
    }
    Ok(json!({"extensions": items}))
}

// ---------------------------------------------------------------------------
// BKU2 engine-side execution (`ba_eng_exec_bku2`)
// ---------------------------------------------------------------------------

#[allow(clippy::too_many_arguments)]
fn pack_bku2_state_frame(
    topic: Topic,
    rev: u64,
    base_rev: u64,
    acked_seq: u64,
    trace_id: u64,
    actor_role: ActorRole,
    body: Vec<u8>,
    refs: Vec<BlobRef>,
    candidate_inlines: Vec<([u8; 32], bku2::BlobKind, Arc<Vec<u8>>)>,
    inline_limit: u32,
) -> Result<Vec<u8>, String> {
    let limit = inline_limit as usize;
    let mut inline = Vec::new();
    for (hash, kind, bytes) in candidate_inlines {
        if bytes.len() <= limit {
            inline.push(InlineBlob {
                hash,
                kind,
                data: (*bytes).clone(),
            });
        }
    }
    let frame = Frame::State(StateFrame {
        topic,
        rev,
        base_rev,
        acked_seq,
        trace_id,
        actor_role,
        superseded: 0,
        body,
        refs,
        inline,
    });
    encode_bku2_envelope(&frame)
}

/// Encode a `bku2::Frame` as `frame_kind: u8 + default_prio: u8 + lp(payload)`.
fn encode_bku2_envelope(frame: &Frame) -> Result<Vec<u8>, String> {
    let payload = frame.encode_payload().map_err(|e| e.to_string())?;
    let mut out = Vec::with_capacity(2 + 4 + payload.len());
    out.push(frame.kind().as_u8());
    out.push(frame.default_prio());
    push_lp(&mut out, &payload);
    Ok(out)
}

/// Encode a `bku2::Frame` into wire-ready chunk(s) (12-byte `ChunkHeader` + slice).
fn encode_bku2_wire_chunks(frame: &Frame, stream_id: u32, prio_override: Option<u8>) -> Result<Vec<u8>, String> {
    let payload = frame.encode_payload().map_err(|e| e.to_string())?;
    let prio = prio_override.unwrap_or_else(|| frame.default_prio());
    let lane = bku2::lane_for_prio(prio);
    let max_chunk = if lane == bku2::Lane::Bulk {
        bku2::BULK_MAX_CHUNK_LEN
    } else {
        bku2::MAX_NON_BULK_CHUNK_LEN
    };
    let mut out = Vec::new();
    if payload.is_empty() {
        let hdr = ChunkHeader {
            frame_kind: frame.kind(),
            prio,
            chunk_flags: bku2::CHUNK_FLAG_FIRST | bku2::CHUNK_FLAG_LAST,
            lane,
            stream_id,
            chunk_len: 0,
        };
        out.extend_from_slice(&hdr.to_bytes().map_err(|e| e.to_string())?);
        return Ok(out);
    }
    let mut off = 0usize;
    while off < payload.len() {
        let end = (off + max_chunk).min(payload.len());
        let mut flags = 0u8;
        if off == 0 {
            flags |= bku2::CHUNK_FLAG_FIRST;
        }
        if end == payload.len() {
            flags |= bku2::CHUNK_FLAG_LAST;
        }
        let hdr = ChunkHeader {
            frame_kind: frame.kind(),
            prio,
            chunk_flags: flags,
            lane,
            stream_id,
            chunk_len: (end - off) as u32,
        };
        out.extend_from_slice(&hdr.to_bytes().map_err(|e| e.to_string())?);
        out.extend_from_slice(&payload[off..end]);
        off = end;
    }
    Ok(out)
}

fn pack_scene_sample(
    s: Bku2SceneSample,
    trace_id: u64,
    role: ActorRole,
    inline_limit: u32,
) -> Result<Vec<u8>, String> {
    let body = s.body.encode().map_err(|e| e.to_string())?;
    pack_bku2_state_frame(
        Topic::Scene,
        s.rev,
        s.rev.saturating_sub(1),
        0,
        trace_id,
        role,
        body,
        s.refs,
        s.candidate_inlines,
        inline_limit,
    )
}

fn pack_timeline_sample(
    s: Bku2TimelineSample,
    acked_seq: u64,
    trace_id: u64,
    role: ActorRole,
    inline_limit: u32,
) -> Result<Vec<u8>, String> {
    let body = s.body.encode().map_err(|e| e.to_string())?;
    pack_bku2_state_frame(
        Topic::AnimTimeline,
        s.rev,
        s.rev.saturating_sub(1),
        acked_seq,
        trace_id,
        role,
        body,
        s.refs,
        s.candidate_inlines,
        inline_limit,
    )
}

/// Execute one engine-side `BKU2` request on `eng`.
///
/// # Safety
/// `handle` must be a live `EngineBox` on the main thread.
pub unsafe fn eng_exec_bku2(handle: u64, kind: u32, payload: &[u8]) -> Result<OpReply, String> {
    let eng = unsafe { borrow_eng(handle) }?;
    eng.with_rt(|eng| match kind {
        BKU2_KIND_GET_BLOB => {
            if payload.len() != 32 {
                return Err(format!("BKU2_KIND_GET_BLOB expects 32-byte hash, got {}", payload.len()));
            }
            let hash: [u8; 32] = payload.try_into().unwrap();
            match eng.bku2_blobs.get(&hash) {
                Some(blob) => Ok(OpReply::ok((*blob.bytes).clone())),
                None => Ok(OpReply::code(1, Vec::new())),
            }
        }
        BKU2_KIND_EXT_V2 => {
            let mut r = Reader::new(payload);
            let sub = r.u8()?;
            let op = match sub {
                0 => ExtV2Rpc::List,
                1 => ExtV2Rpc::StateGet {
                    entity: r.lp_str()?.to_owned(),
                    slot_id: r.lp_str()?.to_owned(),
                },
                2 => ExtV2Rpc::StateSet {
                    entity: r.lp_str()?.to_owned(),
                    slot_id: r.lp_str()?.to_owned(),
                    bytes: r.lp()?.to_vec(),
                    ephemeral: r.u8()? != 0,
                },
                3 => ExtV2Rpc::OpCall {
                    op_name: r.lp_str()?.to_owned(),
                    req: r.lp()?.to_vec(),
                },
                4 => ExtV2Rpc::PanelV2 {
                    panel_id: r.lp_str()?.to_owned(),
                    entity: r.lp_str()?.to_owned(),
                },
                5 => ExtV2Rpc::OverlayV2 {
                    overlay_id: r.lp_str()?.to_owned(),
                    entity: r.lp_str()?.to_owned(),
                    frame: r.f32()?,
                    event: r.lp()?.to_vec(),
                },
                other => return Err(format!("unknown ExtV2Rpc sub-op {other}")),
            };
            handlers::session::work_started();
            let before_gen = eng.state.producer_generation();
            let res = bku2_ext::execute_on_actor(&mut eng.engine, &mut eng.state, op);
            handlers::session::work_finished();

            let mut flags = eng.base_flags();
            if eng.state.producer_generation() != before_gen {
                flags |= FLAG_SCENE_CHANGED;
            }
            let mut out = Vec::new();
            match res {
                Ok(reply) => {
                    flags |= FLAG_OK;
                    let mut rep = Vec::with_capacity(8 + 4 + reply.value.len());
                    rep.extend_from_slice(&reply.rev.to_le_bytes());
                    push_lp(&mut rep, &reply.value);
                    let push_bytes = match reply.state_broadcast {
                        Some(entry) => {
                            let body = bku2::encode_ext_state_sync(&[entry]);
                            let frame = Frame::State(StateFrame {
                                topic: Topic::ExtState,
                                rev: reply.rev,
                                base_rev: reply.rev.saturating_sub(1),
                                acked_seq: 0,
                                trace_id: 0,
                                actor_role: ActorRole::Agent,
                                superseded: 0,
                                body,
                                refs: Vec::new(),
                                inline: Vec::new(),
                            });
                            encode_bku2_envelope(&frame)?
                        }
                        None => Vec::new(),
                    };
                    out.extend_from_slice(&flags.to_le_bytes());
                    out.push(1u8);
                    push_lp(&mut out, &rep);
                    push_lp(&mut out, &push_bytes);
                }
                Err((code, msg)) => {
                    let err_bsl = encode_bsl([code.as_str(), msg.as_str()]);
                    out.extend_from_slice(&flags.to_le_bytes());
                    out.push(0u8);
                    push_lp(&mut out, &err_bsl);
                    push_lp(&mut out, &[]);
                }
            }
            Ok(OpReply::ok(out))
        }
        BKU2_KIND_ACTOR_REQ => {
            let mut r = Reader::new(payload);
            let sub = r.u8()?;
            let init_rev = r.u64()?;
            let inline_limit = r.u32()?;
            let role_u8 = r.u8()?;
            let role = ActorRole::from_u8(role_u8).unwrap_or(ActorRole::Agent);

            let rev_cell = Cell::new(init_rev);
            let notify_cell = Cell::new(false);
            let bumped_cell = Cell::new(false);

            let run_req = |eng: &mut EngineBox, req: Bku2ActorReq| {
                bku2_session::handle_actor_req_with(
                    req,
                    &mut eng.bku2_cache,
                    &mut eng.playback,
                    &mut eng.engine,
                    &eng.handlers,
                    &eng.specs,
                    &mut eng.state,
                    &mut eng.config,
                    &eng.bku2_blobs,
                    || rev_cell.get(),
                    |notify| {
                        let next = rev_cell.get().saturating_add(1);
                        rev_cell.set(next);
                        bumped_cell.set(true);
                        if notify {
                            notify_cell.set(true);
                        }
                        next
                    },
                );
            };

            let mut reply_body: Result<Vec<u8>, (String, String)> = match sub {
                // 0 = SampleScene(trace_id, req_id)
                0 => {
                    let trace_id = r.u64()?;
                    let req_id = r.u64()?;
                    let (tx, rx) = mpsc::channel();
                    run_req(eng, Bku2ActorReq::SampleScene { trace_id, req_id, reply: tx });
                    match rx.recv().map_err(|_| ("INTERNAL_ERROR".into(), "no reply".into())) {
                        Ok(Ok(s)) => pack_scene_sample(s, trace_id, role, inline_limit)
                            .map_err(|e| ("INTERNAL_ERROR".into(), e)),
                        Ok(Err(e)) => Err(("INTERNAL_ERROR".into(), e)),
                        Err(e) => Err(e),
                    }
                }
                // 1 = SampleTimeline(trace_id, req_id)
                1 => {
                    let trace_id = r.u64()?;
                    let req_id = r.u64()?;
                    let (tx, rx) = mpsc::channel();
                    run_req(eng, Bku2ActorReq::SampleTimeline { trace_id, req_id, reply: tx });
                    match rx.recv().map_err(|_| ("INTERNAL_ERROR".into(), "no reply".into())) {
                        Ok(Ok(s)) => pack_timeline_sample(s, 0, trace_id, role, inline_limit)
                            .map_err(|e| ("INTERNAL_ERROR".into(), e)),
                        Ok(Err(e)) => Err(("INTERNAL_ERROR".into(), e)),
                        Err(e) => Err(e),
                    }
                }
                // 2 = SetFrame(frame: i32)
                2 => {
                    let frame = r.i32()?;
                    let (tx, rx) = mpsc::channel();
                    run_req(eng, Bku2ActorReq::SetFrame { frame, reply: tx });
                    match rx.recv() {
                        Ok(Ok(rev)) => Ok(rev.to_le_bytes().to_vec()),
                        Ok(Err(e)) => Err((e.code.as_str().to_owned(), e.message)),
                        Err(_) => Err(("INTERNAL_ERROR".into(), "no reply".into())),
                    }
                }
                // 3 = DragHandle(handle_id, phase, mode, pos[3], rot[4], trace_id, seq)
                3 => {
                    let handle_id = r.lp_str()?.to_owned();
                    let phase = r.u8()?;
                    let mode = r.u8()?;
                    let pos = [r.f32()?, r.f32()?, r.f32()?];
                    let rot = [r.f32()?, r.f32()?, r.f32()?, r.f32()?];
                    let trace_id = r.u64()?;
                    let seq = r.u64()?;
                    let (tx, rx) = mpsc::channel();
                    run_req(
                        eng,
                        Bku2ActorReq::DragHandle {
                            handle_id,
                            phase,
                            mode,
                            pos,
                            rot,
                            trace_id,
                            seq,
                            reply: tx,
                        },
                    );
                    match rx.recv() {
                        Ok(Ok(d)) => (|| -> Result<Vec<u8>, String> {
                            let meta = d.meta.to_bytes().to_vec();
                            let data = d.data.encode(d.meta.bone_count).map_err(|e| e.to_string())?;
                            let eph = Frame::Ephemeral(Ephemeral {
                                topic: Topic::StudioOverlay,
                                key: 1,
                                seq,
                                acked_seq: seq,
                                trace_id,
                                kind: EphemeralKind::LiveBonePose,
                                meta,
                                payload: EphemeralPayload::Inline(data),
                            });
                            let mut b = Vec::new();
                            push_lp(&mut b, &encode_bku2_envelope(&eph)?);
                            match d.committed_timeline {
                                Some(tl) => push_lp(
                                    &mut b,
                                    &pack_timeline_sample(
                                        tl,
                                        seq,
                                        trace_id,
                                        ActorRole::Animator,
                                        inline_limit,
                                    )?,
                                ),
                                None => push_lp(&mut b, &[]),
                            }
                            Ok(b)
                        })()
                        .map_err(|e| ("INTERNAL_ERROR".into(), e)),
                        Ok(Err(e)) => Err(("INTERNAL_ERROR".into(), e)),
                        Err(_) => Err(("INTERNAL_ERROR".into(), "no reply".into())),
                    }
                }
                // 4 = CommitDragEnd(trace_id, seq)
                4 => {
                    let trace_id = r.u64()?;
                    let seq = r.u64()?;
                    let (tx, rx) = mpsc::channel();
                    run_req(eng, Bku2ActorReq::CommitDragEnd { trace_id, seq, reply: tx });
                    match rx.recv() {
                        Ok(Ok(tl)) => pack_timeline_sample(
                            tl,
                            seq,
                            trace_id,
                            ActorRole::Animator,
                            inline_limit,
                        )
                        .map_err(|e| ("INTERNAL_ERROR".into(), e)),
                        Ok(Err(e)) => Err(("INTERNAL_ERROR".into(), e)),
                        Err(_) => Err(("INTERNAL_ERROR".into(), "no reply".into())),
                    }
                }
                // 5 = ClipSelect(actor, clip, trace_id, seq)
                5 => {
                    let actor = r.lp_str()?.to_owned();
                    let clip = r.lp_str()?.to_owned();
                    let trace_id = r.u64()?;
                    let seq = r.u64()?;
                    let (tx, rx) = mpsc::channel();
                    run_req(
                        eng,
                        Bku2ActorReq::ClipSelect {
                            actor,
                            clip,
                            trace_id,
                            seq,
                            reply: tx,
                        },
                    );
                    match rx.recv() {
                        Ok(Ok(tl)) => pack_timeline_sample(
                            tl,
                            seq,
                            trace_id,
                            ActorRole::Animator,
                            inline_limit,
                        )
                        .map_err(|e| ("INTERNAL_ERROR".into(), e)),
                        Ok(Err(e)) => Err(("INTERNAL_ERROR".into(), e)),
                        Err(_) => Err(("INTERNAL_ERROR".into(), "no reply".into())),
                    }
                }
                // 6 = NativeOverlay(selection_bsl)
                6 => {
                    let selection = r.bsl()?;
                    let (tx, rx) = mpsc::channel();
                    run_req(eng, Bku2ActorReq::NativeOverlay { selection, reply: tx });
                    match rx.recv() {
                        Ok(Ok((_rev, bytes))) => Ok(bytes),
                        Ok(Err(e)) => Err(("INTERNAL_ERROR".into(), e)),
                        Err(_) => Err(("INTERNAL_ERROR".into(), "no reply".into())),
                    }
                }
                // 7 = NativeStudioPanel(has_character_tab: u8, selection_bsl, optional lp(ext_id))
                7 => {
                    let _has_character_tab_hint = r.u8()? != 0;
                    let selection = r.bsl()?;
                    let ext_id = if r.remaining() >= 4 {
                        let s = r.lp_str()?;
                        if s.is_empty() { "baku.humanoid" } else { s }
                    } else {
                        "baku.humanoid"
                    };
                    (|| -> Result<Vec<u8>, String> {
                        let project = session_rpc::resolve_extensions_project(None);
                        let registry =
                            session_rpc::cached_registry(project).map_err(|e| e.to_string())?;
                        let spec = registry
                            .panel(ext_id)
                            .map_err(|e| e.to_string())?
                            .ok_or_else(|| "no enabled panel".to_owned())?;
                        let selector = registry
                            .selector(ext_id, Some(&spec.state_op))
                            .map_err(|e| e.to_string())?;
                        let op = registry.resolve(&selector).map_err(|e| e.to_string())?;
                        let mut input = json!({"selection": &selection});
                        if op.schema["additionalProperties"] == false
                            && op.schema["properties"].get("selection").is_none()
                        {
                            input = json!({});
                        }
                        op.validate_input(&input).map_err(|e| e.to_string())?;
                        if ext_id == "baku.humanoid" {
                            let has_character_tab =
                                ["character_preset", "face", "skin", "hair", "dress"]
                                    .iter()
                                    .all(|op_name| spec.actions.iter().any(|a| a == op_name));
                            let (tx, rx) = mpsc::channel();
                            run_req(
                                eng,
                                Bku2ActorReq::NativeStudioPanel {
                                    selection,
                                    has_character_tab,
                                    reply: tx,
                                },
                            );
                            if let Ok(Ok((_rev, val))) = rx.recv()
                                && ba_ext::validate_panel(&spec, &val).is_ok()
                                && let Ok(bytes) =
                                    binary::from_header(&val).and_then(|r| r.encode_body())
                            {
                                return Ok(bytes);
                            }
                        }
                        Err(
                            "v1 JavaScript extensions have been removed; use ba-ext v2 native Blood extensions"
                                .to_owned(),
                        )
                    })()
                    .map_err(|e| ("EXT_PANEL_ERROR".into(), e))
                }
                // 8 = AnimKeysEdit(operation, raw_params_or_action_args, trace_id, seq)
                8 => {
                    let operation = r.lp_str()?.to_owned();
                    let raw_params = r.lp()?;
                    let trace_id = r.u64()?;
                    let seq = r.u64()?;
                    if !session_rpc::BKU2_ANIM_EDIT_OPS.contains(&operation.as_str()) {
                        Err((
                            "INVALID_OP".into(),
                            format!("unknown anim.keys.edit operation '{operation}'"),
                        ))
                    } else {
                        let params: Value = if raw_params.is_empty() {
                            json!({})
                        } else {
                            serde_json::from_slice(raw_params)
                                .map_err(|e| format!("invalid AnimKeysEdit params: {e}"))?
                        };
                        let (tx, rx) = mpsc::channel();
                        run_req(
                            eng,
                            Bku2ActorReq::AnimKeysEdit {
                                operation,
                                params,
                                trace_id,
                                seq,
                                reply: tx,
                            },
                        );
                        match rx.recv() {
                            Ok(Ok((_rev, bin, tl))) => (|| -> Result<Vec<u8>, String> {
                                let val_bytes =
                                    binary::encode_binval(&bin).map_err(|e| e.to_string())?;
                                let tl_env = pack_timeline_sample(
                                    tl,
                                    seq,
                                    trace_id,
                                    ActorRole::Animator,
                                    inline_limit,
                                )?;
                                let mut b = Vec::new();
                                push_lp(&mut b, &val_bytes);
                                push_lp(&mut b, &tl_env);
                                Ok(b)
                            })()
                            .map_err(|e| ("INTERNAL_ERROR".into(), e)),
                            Ok(Err(e)) => Err((e.code.as_str().to_owned(), e.message)),
                            Err(_) => Err(("INTERNAL_ERROR".into(), "no reply".into())),
                        }
                    }
                }
                // 9 = SceneLint(include_static: u8, top: u32, rig: u8)
                9 => {
                    let include_static = r.u8()? != 0;
                    let top = r.u32()?;
                    let rig = r.u8()? != 0;
                    let (tx, rx) = mpsc::channel();
                    run_req(
                        eng,
                        Bku2ActorReq::SceneLint {
                            include_static,
                            top,
                            rig,
                            reply: tx,
                        },
                    );
                    match rx.recv() {
                        Ok(Ok((_rev, bytes))) => Ok(bytes),
                        Ok(Err(e)) => Err((e.code.as_str().to_owned(), e.message)),
                        Err(_) => Err(("INTERNAL_ERROR".into(), "no reply".into())),
                    }
                }
                // 10 = CyclesPreview(width: u32, height: u32, max_spp: u16, has_cam: u8, lp(cam), trace_id, seq)
                10 => {
                    let width = r.u32()?;
                    let height = r.u32()?;
                    let max_spp = r.u16()?;
                    let has_cam = r.u8()? != 0;
                    let cam_s = r.lp_str()?;
                    let camera = has_cam.then(|| cam_s.to_owned());
                    let trace_id = r.u64()?;
                    let seq = r.u64()?;
                    let (tx, rx) = mpsc::channel();
                    run_req(
                        eng,
                        Bku2ActorReq::CyclesPreview {
                            width,
                            height,
                            max_spp,
                            camera,
                            trace_id,
                            seq,
                            reply: tx,
                        },
                    );
                    match rx.recv() {
                        Ok(Ok(p)) => {
                            let mut b = Vec::with_capacity(8 + 4 + p.rgba.len());
                            b.extend_from_slice(&p.width.to_le_bytes());
                            b.extend_from_slice(&p.height.to_le_bytes());
                            push_lp(&mut b, &p.rgba);
                            Ok(b)
                        }
                        Ok(Err(e)) => Err(("INTERNAL_ERROR".into(), e)),
                        Err(_) => Err(("INTERNAL_ERROR".into(), "no reply".into())),
                    }
                }
                other => return Err(format!("unknown BKU2 actor sub-op {other}")),
            };

            let mut reply_bytes = Vec::new();
            let mut flags = eng.base_flags() | FLAG_HAS_STATUS;
            if bumped_cell.get() || notify_cell.get() {
                flags |= FLAG_SCENE_CHANGED;
            }
            match reply_body.as_mut() {
                Ok(data) => {
                    flags |= FLAG_OK;
                    reply_bytes.push(1u8);
                    reply_bytes.extend_from_slice(&rev_cell.get().to_le_bytes());
                    reply_bytes.push(u8::from(notify_cell.get()));
                    reply_bytes.append(data);
                }
                Err((code, msg)) => {
                    reply_bytes.push(0u8);
                    reply_bytes.extend_from_slice(&rev_cell.get().to_le_bytes());
                    reply_bytes.push(u8::from(notify_cell.get()));
                    push_str(&mut reply_bytes, code);
                    push_str(&mut reply_bytes, msg);
                }
            }
            let status_blob = eng.capture_status_blob()?;
            let mut out = Vec::new();
            out.extend_from_slice(&flags.to_le_bytes());
            out.extend_from_slice(&eng.state.producer_generation().to_le_bytes());
            push_lp(&mut out, &reply_bytes);
            push_lp(&mut out, &status_blob);
            Ok(OpReply::ok(out))
        }
        other => Err(format!("unknown BKU2 kind {other}")),
    })
}

// ---------------------------------------------------------------------------
// Observer sampling (`ba_eng_observe`)
// ---------------------------------------------------------------------------

/// Capture one observer sample on `eng`.
///
/// # Safety
/// `handle` must be a live `EngineBox` on the main thread; non-zero `cancel_ptr`
/// must point to a live 4-byte-aligned C11 `_Atomic uint32_t` for this call.
pub unsafe fn eng_observe(
    handle: u64,
    read_bin: &[u8],
    revision: u64,
    cancel_ptr: u64,
) -> Result<Vec<u8>, String> {
    let eng = unsafe { borrow_eng(handle) }?;
    eng.with_rt(|eng| {
        let mut r = Reader::new(read_bin);
        let kind = r.u8()?;
        let args = r.lp()?;
        // 4 = ReleaseCursor(cursor_id: u64 LE)
        if kind == 4 {
            if args.len() != 8 {
                return Err(format!("invalid ReleaseCursor args length {}", args.len()));
            }
            let cursor_id = u64::from_le_bytes(args.try_into().unwrap());
            eng.observe_cursors.remove(&cursor_id);
            return Ok(Vec::new());
        }
        if cancel_ptr_is_set(cancel_ptr) {
            return Err("observer cancelled".into());
        }
        with_cancel(cancel_ptr, || {
            eng.engine
                .flush_deferred_eval()
                .map_err(|e| e.to_string())?;
            let (header_bytes, payload_bytes) = match kind {
                // 0 = Scene (optional cursor_id: u64 LE; 0 = one-shot)
                0 => {
                    let cursor_id = if args.len() == 8 {
                        u64::from_le_bytes(args.try_into().unwrap())
                    } else if args.is_empty() {
                        0
                    } else {
                        return Err(format!("invalid Scene observe args length {}", args.len()));
                    };
                    let next = eng.playback.sample(&eng.engine)?;
                    let delta = if cursor_id == 0 {
                        let mut cursor = handlers::watch::Cursor::default();
                        cursor.advance_after(Arc::clone(&next), true)?
                    } else {
                        let (cursor, seen) = eng
                            .observe_cursors
                            .entry(cursor_id)
                            .or_insert_with(|| (handlers::watch::Cursor::default(), None));
                        let committed = seen.is_none_or(|prev| prev != revision);
                        let d = cursor.advance_after(Arc::clone(&next), committed)?;
                        *seen = Some(revision);
                        d
                    };
                    match delta {
                        Some(mut header) => {
                            header["scene_revision"] = revision.into();
                            if !header["camera"].is_null() && header.get("cameras").is_none() {
                                header["_bku1_cameras"] = next.scene["cameras"].clone();
                            }
                            let mut payload = Vec::new();
                            let meshes = header["meshes"]
                                .as_array()
                                .map(Vec::as_slice)
                                .unwrap_or(&[]);
                            payload.extend_from_slice(&(meshes.len() as u32).to_le_bytes());
                            for desc in meshes {
                                let hash = binary::hash(&desc["mesh_hash"])
                                    .map_err(|e| e.to_string())?;
                                let key = desc["mesh_hash"].as_str().unwrap_or_default();
                                let bytes = next
                                    .meshes
                                    .get(key)
                                    .ok_or_else(|| format!("missing mesh blob {key}"))?;
                                payload.extend_from_slice(&hash);
                                push_lp(&mut payload, bytes);
                            }
                            (to_json_bytes(&header)?, payload)
                        }
                        None => (Vec::new(), Vec::new()),
                    }
                }
                // 1 = Pack:
                //   12-byte exact: has_start:u8 + start:i32 + has_end:u8 + end:i32 + has_skin:u8 + skin:u8
                //   (or empty = all None)
                1 => {
                    let range = if args.is_empty() {
                        playback::Range {
                            frame_start: None,
                            frame_end: None,
                            include_skin: None,
                        }
                    } else if args.len() == 12 {
                        let mut ar = Reader::new(args);
                        let hs = ar.u8()? != 0;
                        let s = ar.i32()?;
                        let he = ar.u8()? != 0;
                        let e = ar.i32()?;
                        let hk = ar.u8()? != 0;
                        let k = ar.u8()? != 0;
                        playback::Range {
                            frame_start: hs.then_some(s),
                            frame_end: he.then_some(e),
                            include_skin: hk.then_some(k),
                        }
                    } else {
                        return Err(format!("invalid PlaybackPack args length {}", args.len()));
                    };
                    let (header, bytes) =
                        handlers::playback::capture(&mut eng.engine, range, revision)?;
                    (to_json_bytes(&header)?, bytes)
                }
                // 2 = Lint
                2 => {
                    let params: Value = if args.is_empty() {
                        json!({})
                    } else {
                        serde_json::from_slice(args).map_err(|e| e.to_string())?
                    };
                    let val = eng
                        .handlers
                        .dispatch(
                            "scene.lint",
                            &params,
                            &mut eng.engine,
                            &mut eng.state,
                            &mut eng.config,
                            &eng.specs,
                        )
                        .map_err(|e| e.to_string())?;
                    (to_json_bytes(&val)?, Vec::new())
                }
                // 3 = Preview
                3 => {
                    use ba_commands::render_executor::{self, Operation};
                    let params: Value = if args.is_empty() {
                        json!({})
                    } else {
                        serde_json::from_slice(args).map_err(|e| e.to_string())?
                    };
                    let png = if eng.engine.gpu_enabled() && !render_executor::enabled() {
                        let samples = params["samples"]
                            .as_u64()
                            .and_then(|n| u8::try_from(n).ok())
                            .unwrap_or_default();
                        handlers::render::watch_preview_options(
                            &mut eng.engine,
                            &eng.config,
                            samples,
                            &params,
                        )
                        .map_err(|e| e.to_string())?
                    } else {
                        let names = eng.handlers.names();
                        let mut ctx = CommandContext {
                            engine: &mut eng.engine,
                            state: &mut eng.state,
                            config: &mut eng.config,
                            registry: &eng.specs,
                            registered_commands: &names,
                        };
                        let result =
                            render_executor::dispatch(&mut ctx, Operation::Preview, &params)
                                .map_err(|e| e.to_string())?;
                        base64::Engine::decode(
                            &base64::engine::general_purpose::STANDARD,
                            result["png"].as_str().ok_or("no preview")?,
                        )
                        .map_err(|e| e.to_string())?
                    };
                    let hdr = to_json_bytes(&json!({"png_bytes": png.len()}))?;
                    (hdr, png)
                }
                other => return Err(format!("unknown observe kind {other}")),
            };
            let mut out =
                Vec::with_capacity(1 + 8 + 8 + header_bytes.len() + payload_bytes.len());
            out.push(kind);
            out.extend_from_slice(&revision.to_le_bytes());
            push_lp(&mut out, &header_bytes);
            push_lp(&mut out, &payload_bytes);
            Ok(out)
        })
    })
}

// ---------------------------------------------------------------------------
// Preloaded Blood plugin execution (`ba_eng_run_blood`)
// ---------------------------------------------------------------------------

/// Execute an already-`dlopen`'d Blood plugin inside the engine/overlay
/// checkpointed transaction with atomic rollback.
///
/// # Safety
/// `handle` must be a live `EngineBox` on the main thread, and every non-zero
/// function pointer inside `plugin_bin` must remain mapped and match the Blood
/// cdylib C ABI for the duration of this call.
pub unsafe fn eng_run_blood(handle: u64, plugin_bin: &[u8]) -> Result<Vec<u8>, String> {
    let eng = unsafe { borrow_eng(handle) }?;
    eng.with_rt(|eng| {
        let mut r = Reader::new(plugin_bin);
        let is_direct = r.u8()? != 0;
        let entry_fn = r.u64()?;
        let thread_enter_fn = r.u64()?;
        let thread_leave_fn = r.u64()?;
        let cdylib_trap_fn = r.u64()?;
        let last_trap_code_fn = r.u64()?;
        let last_trap_msg_fn = r.u64()?;
        let plugin_path = r.lp_str()?.to_owned();
        let raw_req = r.lp()?;
        let cancel_ptr = if r.remaining() >= 8 { r.u64()? } else { 0 };

        let mut req: Request = if raw_req.is_empty() {
            Request::new("program.run", json!({"plugin": plugin_path}))
        } else {
            serde_json::from_slice(raw_req).map_err(|e| format!("invalid legacy request: {e}"))?
        };
        let warnings = ba_spec::deprecated::canonicalize(&req.cmd, &mut req.params)
            .unwrap_or_default();
        if !plugin_path.is_empty()
            && let Some(obj) = req.params.as_object_mut()
            && obj.get("plugin").and_then(Value::as_str).is_none_or(str::is_empty)
        {
            obj.insert("plugin".to_owned(), Value::String(plugin_path.clone()));
        }

        let preloaded = handlers::blood::PreloadedBloodPlugin {
            is_direct,
            entry_fn,
            thread_enter_fn,
            thread_leave_fn,
            cdylib_trap_fn,
            last_trap_code_fn,
            last_trap_msg_fn,
        };

        let mut config_changed = eng.refresh_config();
        let before_cfg = to_json_bytes(&eng.config)?;
        let _ = eng.engine.flush_deferred_eval();
        let before_gen = eng.state.producer_generation();
        let b_doc = eng.engine.doc_generation();
        let b_rev = eng.engine.snapshot().revision();
        let b_touch = eng.state.script_touch_epoch;

        handlers::session::work_started();
        let resp = if cancel_ptr_is_set(cancel_ptr) {
            Response::err(
                req.id.clone(),
                CommandError::new(
                    ErrorCode::JobCancelled,
                    "Cancelled before it ran: the client disconnected",
                )
                .to_body(),
                0.0,
            )
        } else {
            match server::admit(&req) {
                Ok(admitted) => {
                    let admitted = admitted.queued();
                    with_cancel(cancel_ptr, || {
                        // SAFETY: caller guarantees `preloaded` pointers are live and match ABI.
                        unsafe {
                            handlers::blood::with_preloaded_plugin(
                                PathBuf::from(&plugin_path),
                                preloaded,
                                || eng.dispatch(&req, &admitted),
                            )
                        }
                    })
                }
                Err(e) => Response::err(req.id.clone(), e.to_body(), 0.0),
            }
        };
        handlers::session::work_finished();

        if eng.engine.doc_generation() != b_doc
            || eng.engine.snapshot().revision() != b_rev
            || eng.state.script_touch_epoch != b_touch
        {
            eng.playback.invalidate();
        }
        let scene_changed = before_gen != eng.state.producer_generation();
        if !config_changed && to_json_bytes(&eng.config)? != before_cfg {
            config_changed = true;
        }
        let resp = server::with_deprecations(resp, &warnings).with_build(server::build());
        eng.encode_cmd_reply(resp, scene_changed, config_changed)
    })
}

// ---------------------------------------------------------------------------
// Tick (`ba_eng_tick`)
// ---------------------------------------------------------------------------

/// Run `render_executor::tick()` and `refresh_config()`.
///
/// # Safety
/// `handle` must be a live `EngineBox` on the main thread.
pub unsafe fn eng_tick(handle: u64) -> Result<Vec<u8>, String> {
    let eng = unsafe { borrow_eng(handle) }?;
    eng.with_rt(|eng| {
        ba_commands::render_executor::tick();
        let config_changed = eng.refresh_config();
        let mut flags = eng.base_flags() | FLAG_OK;
        let (config_blob, status_blob) = if config_changed {
            flags |= FLAG_CONFIG_CHANGED | FLAG_HAS_STATUS;
            (to_json_bytes(&eng.config)?, eng.capture_status_blob()?)
        } else {
            (Vec::new(), Vec::new())
        };
        let (has_idle, idle_secs) = eng.idle_tuple();
        let mut out = Vec::new();
        out.extend_from_slice(&flags.to_le_bytes());
        out.push(has_idle);
        out.extend_from_slice(&idle_secs.to_le_bytes());
        out.push(u8::from(eng.config.farm));
        out.push(u8::from(eng.config.tasks));
        out.extend_from_slice(&eng.state.producer_generation().to_le_bytes());
        push_lp(&mut out, &config_blob);
        push_lp(&mut out, &status_blob);
        Ok(out)
    })
}

// ---------------------------------------------------------------------------
// Checkpointing & parking file ops (`ba_eng_checkpoint`)
// ---------------------------------------------------------------------------

static TRANSITION_LOCKS: LazyLock<Mutex<HashMap<u64, ba_supervisor::FileLock>>> =
    LazyLock::new(|| Mutex::new(HashMap::new()));
static NEXT_TRANSITION_ID: AtomicU64 = AtomicU64::new(1);

fn decode_root_session(args: &[u8]) -> Result<(PathBuf, String), String> {
    let items = decode_bsl(args)?;
    if items.len() < 2 {
        return Err(format!("expected BSL1 [root, session], got {} items", items.len()));
    }
    Ok((PathBuf::from(&items[0]), items[1].clone()))
}

/// Execute one checkpoint/parking operation.
///
/// # Safety
/// For `CKPT_RESTORE` and `CKPT_SAVE_COMMIT`, `handle` must be a live `EngineBox`
/// on the main thread. For other opcodes `handle` may be `0`.
pub unsafe fn eng_checkpoint(handle: u64, op: u32, args_bin: &[u8]) -> Result<Vec<u8>, String> {
    match op {
        CKPT_RESTORE => {
            let eng = unsafe { borrow_eng(handle) }?;
            eng.with_rt(|eng| {
                let Some((dir, mut meta)) = eng.pending_restore.take() else {
                    let status = eng.capture_status_blob()?;
                    let empty_bjhb =
                        encode_bjhb(&json!({"format": HISTORY_FORMAT, "next_seq": 0, "jobs": []}))?;
                    let mut out = Vec::new();
                    push_lp(&mut out, &empty_bjhb);
                    push_lp(&mut out, &status);
                    out.push(u8::from(eng.state.dirty));
                    out.extend_from_slice(&eng.state.producer_generation().to_le_bytes());
                    return Ok(out);
                };
                let retained = |e: String| {
                    format!(
                        "SESSION_RESTORE_FAILED: {e}; checkpoint retained at {}/scene.blend",
                        dir.display()
                    )
                };
                for row in meta["job_history"]["jobs"]
                    .as_array_mut()
                    .ok_or_else(|| retained("missing job records".into()))?
                {
                    ba_supervisor::parking::resolve_previews(
                        row,
                        &dir,
                        Some(&eng.state.scratch_dir),
                    )
                    .map_err(retained)?;
                }
                ba_commands::checkpoint::restore(&dir, &meta, &mut eng.engine, &mut eng.state)
                    .and_then(|()| eng.state.inputs.rebase(&eng.engine).map_err(|e| e.message))
                    .map_err(retained)?;
                eng.cached_entities = None;
                let bjhb = encode_bjhb(&meta["job_history"]).map_err(retained)?;
                let status = eng.capture_status_blob()?;
                let mut out = Vec::new();
                push_lp(&mut out, &bjhb);
                push_lp(&mut out, &status);
                out.push(u8::from(eng.state.dirty));
                out.extend_from_slice(&eng.state.producer_generation().to_le_bytes());
                Ok(out)
            })
        }
        CKPT_SAVE_COMMIT => {
            let eng = unsafe { borrow_eng(handle) }?;
            eng.with_rt(|eng| {
                let mut r = Reader::new(args_bin);
                let root = PathBuf::from(r.lp_str()?);
                let session = r.lp_str()?.to_owned();
                let has_upgrade = r.u8()? != 0;
                let upgrade_to = r.lp_str()?.to_owned();
                let gpu = r.u8()? != 0;
                let job_history_bin = r.lp()?;

                ba_supervisor::parking::commit(
                    &root,
                    &session,
                    &eng.config,
                    eng.state.dirty || !eng.state.snapshots.is_empty(),
                    |dir| {
                        let mut history = decode_bjhb(job_history_bin, &session)?;
                        ba_supervisor::parking::stage_previews(
                            &mut history,
                            &eng.state.scratch_dir,
                            dir,
                        )?;
                        for entry in std::fs::read_dir(&eng.state.scratch_dir)
                            .map_err(|e| e.to_string())?
                        {
                            let entry = entry.map_err(|e| e.to_string())?;
                            if entry.path().is_file()
                                && !entry.file_name().to_string_lossy().starts_with('.')
                                && !ba_supervisor::parking::preview_cache(&entry.file_name())
                                && !eng
                                    .state
                                    .snapshots
                                    .values()
                                    .any(|s| s.path == entry.path())
                            {
                                return Err(
                                    "live session scratch output cannot be relocated".into()
                                );
                            }
                        }
                        let _ = eng.engine.flush_deferred_eval();
                        let mut meta = ba_commands::checkpoint::save(
                            dir,
                            &mut eng.engine,
                            &mut eng.state,
                        )?;
                        if has_upgrade && !upgrade_to.is_empty() {
                            meta["upgrade_to"] = json!(upgrade_to);
                        }
                        meta["gpu_capable"] = json!(gpu);
                        meta["overrides"] = json!(config::session_overrides());
                        meta["job_history"] = history;
                        let file = std::fs::File::create(dir.join("state.json"))
                            .map_err(|e| e.to_string())?;
                        serde_json::to_writer(file, &meta).map_err(|e| e.to_string())?;
                        Ok(json!({
                            "file": meta["file"],
                            "dirty": meta["dirty"],
                            "gpu_capable": meta["gpu_capable"],
                        }))
                    },
                )?;
                Ok(Vec::new())
            })
        }
        CKPT_RESUMED => {
            let (root, session) = decode_root_session(args_bin)?;
            ba_supervisor::parking::resumed(&root, &session)?;
            Ok(Vec::new())
        }
        CKPT_CLOSE => {
            let (root, session) = decode_root_session(args_bin)?;
            ba_supervisor::parking::close(&root, &session)?;
            Ok(Vec::new())
        }
        CKPT_FARM_ROTATE => {
            let (root, session) = decode_root_session(args_bin)?;
            #[cfg(feature = "farm")]
            ba_supervisor::farm::rotate(&root, &session).map_err(|e| e.to_string())?;
            #[cfg(not(feature = "farm"))]
            let _ = (root, session);
            Ok(Vec::new())
        }
        CKPT_TRANSITION_PATH => {
            let (root, session) = decode_root_session(args_bin)?;
            ba_supervisor::validate_session_id(&session).map_err(|e| e.to_string())?;
            let path = root
                .join("locks")
                .join("parking")
                .join(format!("{session}.handoff"));
            Ok(path.to_string_lossy().as_bytes().to_vec())
        }
        CKPT_TRANSITION_LOCK => {
            let (root, session) = decode_root_session(args_bin)?;
            let lock = ba_supervisor::parking::transition(&root, &session)?;
            let id = NEXT_TRANSITION_ID.fetch_add(1, Ordering::Relaxed);
            if id == 0 {
                return Err("transition lock handle space exhausted".into());
            }
            TRANSITION_LOCKS
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .insert(id, lock);
            Ok(id.to_le_bytes().to_vec())
        }
        CKPT_TRANSITION_FREE => {
            let mut r = Reader::new(args_bin);
            let id = r.u64()?;
            if id != 0 {
                let lock = TRANSITION_LOCKS
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .remove(&id);
                drop(lock);
            }
            Ok(Vec::new())
        }
        other => Err(format!("unknown checkpoint op {other}")),
    }
}

// ---------------------------------------------------------------------------
// Stateless, thread-safe wire codecs (`ba_eng_proto`)
// ---------------------------------------------------------------------------

fn encode_sample_wire(sample_bin: &[u8], binary_id: Option<u32>) -> Result<Vec<u8>, String> {
    let mut r = Reader::new(sample_bin);
    let kind = r.u8()?;
    let _rev = r.u64()?;
    let hdr_bytes = r.lp()?;
    let payload = r.lp()?;
    if hdr_bytes.is_empty() {
        return Ok(Vec::new());
    }
    let mut header: Value = serde_json::from_slice(hdr_bytes).map_err(|e| e.to_string())?;
    if let Some(obj) = header.as_object_mut()
        && let Some(cams) = obj.remove("_bku1_cameras")
        && binary_id.is_some()
        && !obj.contains_key("cameras")
    {
        obj.insert("cameras".to_owned(), cams);
    }
    let mut out = Vec::new();
    if let Some(id) = binary_id {
        let bytes = ba_protocol::watch::Frame::lengths(&header)
            .map_err(|e| e.to_string())?
            .into_iter()
            .sum::<usize>();
        let descriptors = header["meshes"].as_array().map_or(0, |m| m.len() * 36);
        let prefix = binary::from_header(&header)
            .and_then(|resp| resp.prefix(id, bytes + descriptors))
            .map_err(|e| e.to_string())?;
        out.extend_from_slice(&prefix);
    } else {
        write_frame_with_limit(&mut out, &header, HEADER).map_err(|e| e.to_string())?;
    }
    if kind == 0 {
        let mut pr = Reader::new(payload);
        let count = pr.u32()? as usize;
        for _ in 0..count {
            let hash: [u8; 32] = pr.take(32)?.try_into().unwrap();
            let mesh_bytes = pr.lp()?;
            if binary_id.is_some() {
                binary::Mesh {
                    hash,
                    len: mesh_bytes.len() as u32,
                }
                .write(&mut out)
                .map_err(|e| e.to_string())?;
            }
            out.extend_from_slice(mesh_bytes);
        }
    } else {
        out.extend_from_slice(payload);
    }
    Ok(out)
}

fn decode_running_view(r: &mut Reader<'_>) -> Result<Value, String> {
    match r.u8()? {
        0 => Ok(Value::Null),
        1 => {
            let cmd = r.lp_str()?;
            let ms = r.u64()?;
            Ok(json!({"command": cmd, "ms": ms}))
        }
        2 => {
            let cmd = r.lp_str()?;
            let job_id = r.lp_str()?;
            let stage = r.lp_str()?;
            Ok(json!({"command": cmd, "job_id": job_id, "stage": stage}))
        }
        other => Err(format!("unknown running_kind {other}")),
    }
}

fn parking_error_for(session_id: &str) -> CommandError {
    CommandError::new(
        ErrorCode::InvalidState,
        format!("session '{session_id}' is parking (saving its checkpoint); this request did not run"),
    )
    .with_hint(
        "Nothing ran and repeating is safe: send the same request again. A supervisor restores a parked session before the retry runs; if the park failed, this session answers it.",
    )
    .with_details(json!({
        "reason": "PARKING",
        "retryable": true,
        "session": session_id,
    }))
}

fn encode_legacy_ctrl(payload: &[u8]) -> Result<Vec<u8>, String> {
    let mut r = Reader::new(payload);
    let ctrl = r.u32()?;
    match ctrl {
        CTRL_KEEPALIVE => to_json_bytes(&keepalive()),
        CTRL_PING => {
            let id = r.opt_id()?;
            let elapsed_ms = r.f64()?;
            let session_id = r.lp_str()?;
            let blender_version = r.lp_str()?;
            let uptime_ms = r.u64()?;
            let gpu = r.u8()? != 0;
            let stopping = r.u8()? != 0;
            let parking = r.u8()? != 0;
            let unclaimed = r.u8()? != 0;
            let lease_rem_ms = r.u64()?;
            let running = decode_running_view(&mut r)?;
            let lease_val = if unclaimed {
                json!(round3(lease_rem_ms as f64 / 1000.0))
            } else {
                Value::Null
            };
            let val = json!({
                "pong": true,
                "pid": std::process::id(),
                "session_id": session_id,
                "blender_version": blender_version,
                "uptime_s": round3(uptime_ms as f64 / 1000.0),
                "idle_seconds": handlers::session::idle_seconds(),
                "gpu": handlers::gpu::state(gpu, true),
                "gpu_queue": handlers::gpu::waiting(),
                "stopping": stopping,
                "parking": parking,
                "running": running,
                "protocol": PROTOCOL_VERSION,
                "clean_park": {
                    "format": 1,
                    "version": env!("BA_BUILD_VERSION"),
                    "commit_time": env!("BA_COMMIT_TIME"),
                },
                "unclaimed": unclaimed,
                "lease_expires_in_s": lease_val,
            });
            to_json_bytes(&Response::ok(id, val, elapsed_ms).with_build(server::build()))
        }
        CTRL_SHUTDOWN => {
            let id = r.opt_id()?;
            let elapsed_ms = r.f64()?;
            let session_id = r.lp_str()?;
            let val = json!({
                "bye": true,
                "session_id": session_id,
                "pid": std::process::id(),
            });
            to_json_bytes(&Response::ok(id, val, elapsed_ms).with_build(server::build()))
        }
        CTRL_CONFIG_GET => {
            let id = r.opt_id()?;
            let elapsed_ms = r.f64()?;
            let cfg_blob = r.lp()?;
            let cfg: BaConfig = serde_json::from_slice(cfg_blob).map_err(|e| e.to_string())?;
            let val = config::get_result(&cfg);
            to_json_bytes(&Response::ok(id, val, elapsed_ms).with_build(server::build()))
        }
        CTRL_SESSION_STATUS => {
            let id = r.opt_id()?;
            let elapsed_ms = r.f64()?;
            let uptime_ms = r.u64()?;
            let gpu = r.u8()? != 0;
            let status_blob = r.lp()?;
            let running = decode_running_view(&mut r)?;
            let mut info: Value =
                serde_json::from_slice(status_blob).map_err(|e| e.to_string())?;
            info["uptime_s"] = json!(round3(uptime_ms as f64 / 1000.0));
            info["idle_seconds"] = json!(handlers::session::idle_seconds());
            info["gpu"] = handlers::gpu::state(gpu, false);
            if let Some(cache) = handlers::session::cache_fallback() {
                info["gpu"]["cache_fallback"] = cache.clone();
            }
            if let Some(fs) = handlers::session::runtime_fs() {
                info["runtime_fs"] = json!(fs);
            }
            if let Some(path) = info["filepath"].as_str().map(str::to_owned) {
                match handlers::session::saved_file_state(&path) {
                    Some(file) => info["file"] = file,
                    None => {
                        if let Some(obj) = info.as_object_mut() {
                            obj.remove("file");
                        }
                    }
                }
            }
            if !running.is_null() {
                info["running"] = running;
            }
            to_json_bytes(&Response::ok(id, info, elapsed_ms).with_build(server::build()))
        }
        CTRL_JOB_SUBMITTED => {
            let id = r.opt_id()?;
            let elapsed_ms = r.f64()?;
            let job_id = r.lp_str()?;
            let cmd = r.lp_str()?;
            let state = r.lp_str()?;
            let session_id = r.lp_str()?;
            let val = json!({
                "accepted": true,
                "background": true,
                "job_id": job_id,
                "cmd": cmd,
                "state": state,
                "session": session_id,
                "hint": format!(
                    "Call job.wait {{\"job_id\": \"{job_id}\"}} when you need the result (stream_progress: true adds per-frame ProgressEvent frames); job.status only for a one-off peek. Jobs run on this session's actor: its later scene commands wait until the job is done (job.*, session.ping and config.get still answer), so do other scene work in another session meanwhile; job calls for this job go to this session."
                ),
                "cli": format!(
                    "ba --session <other> <command> works in another session meanwhile; ba --session {session_id} job.wait --job_id {job_id} waits for this job."
                ),
            });
            to_json_bytes(&Response::ok(id, val, elapsed_ms).with_build(server::build()))
        }
        CTRL_JOB_LIST => {
            let id = r.opt_id()?;
            let elapsed_ms = r.f64()?;
            let val = decode_job_list_value(&mut r)?;
            to_json_bytes(&Response::ok(id, val, elapsed_ms).with_build(server::build()))
        }
        CTRL_JOB_STATUS => {
            let id = r.opt_id()?;
            let elapsed_ms = r.f64()?;
            let rec = decode_job_view_bin(&mut r)?;
            to_json_bytes(&Response::ok(id, rec.to_json(true), elapsed_ms).with_build(server::build()))
        }
        CTRL_JOB_CANCEL => {
            let id = r.opt_id()?;
            let elapsed_ms = r.f64()?;
            let job_id = r.lp_str()?;
            let cancelled = r.u8()? != 0;
            let state = r.lp_str()?;
            let val = json!({
                "job_id": job_id,
                "cancelled": cancelled,
                "state": state,
            });
            to_json_bytes(&Response::ok(id, val, elapsed_ms).with_build(server::build()))
        }
        CTRL_JOB_WAIT_EVENT => {
            // Either raw_event_blob (non-empty) or structured ProgressEvent fields.
            let raw = r.lp()?;
            if !raw.is_empty() {
                Ok(raw.to_vec())
            } else {
                let job_id = r.lp_str()?.to_owned();
                let frame = r.i32()?;
                let frames_done = r.i32()?;
                let total_frames = r.i32()?;
                let progress = r.f64()? as f32;
                let stage = r.lp_str()?.to_owned();
                to_json_bytes(&ProgressEvent {
                    job_id,
                    frame,
                    frames_done,
                    total_frames,
                    progress,
                    stage,
                })
            }
        }
        CTRL_JOB_WAIT_DONE => {
            let id = r.opt_id()?;
            let elapsed_ms = r.f64()?;
            let timed_out = r.u8()? != 0;
            let rec = decode_job_view_bin(&mut r)?;
            to_json_bytes(
                &Response::ok(id, job_wait_value(rec, timed_out), elapsed_ms)
                    .with_build(server::build()),
            )
        }
        CTRL_UPGRADE => {
            let id = r.opt_id()?;
            let elapsed_ms = r.f64()?;
            let parked = r.u8()? != 0;
            to_json_bytes(
                &Response::ok(id, json!({"parked": parked}), elapsed_ms).with_build(server::build()),
            )
        }
        CTRL_SESSION_BUSY => {
            let id = r.opt_id()?;
            let elapsed_ms = r.f64()?;
            let replacing_scene = r.u8()? != 0;
            let session_id = r.lp_str()?;
            let cmd = r.lp_str()?;
            let err = if replacing_scene {
                CommandError::new(
                    ErrorCode::InvalidState,
                    format!(
                        "session '{session_id}' has a scene-replacing session.open/session.reset queued ahead; '{cmd}' was not queued."
                    ),
                )
                .with_hint(
                    "Retry the submission once that scene replacement has finished: commands without background are ordered after it automatically.",
                )
                .with_details(json!({
                    "reason": "SESSION_BUSY",
                    "session": session_id,
                    "command": cmd,
                    "replacing_scene": true,
                }))
            } else {
                let queued = r.u64()? as usize;
                let running = r.u64()? as usize;
                let job_id_s = r.lp_str()?;
                let job_state = r.lp_str()?;
                let job_id = (!job_id_s.is_empty()).then_some(job_id_s);
                let state = if job_state.is_empty() {
                    "queued"
                } else {
                    job_state
                };
                let work = match (running, queued) {
                    (0, q) => format!("{q} job(s) are queued"),
                    (rn, 0) => format!("{rn} job(s) are running"),
                    (rn, q) => format!("{rn} job(s) are running and {q} queued"),
                };
                let work = match job_id {
                    Some(jid) => format!("{work}, including {jid}"),
                    None => work,
                };
                CommandError::new(
                    ErrorCode::InvalidState,
                    format!(
                        "session '{session_id}' is busy: {work}; '{cmd}' did not run, so the job's scene is intact."
                    ),
                )
                .with_hint(format!(
                    "Wait for the job (job.wait), or stop it (job.cancel), then repeat '{cmd}' (without background)."
                ))
                .with_details(json!({
                    "reason": "SESSION_BUSY",
                    "session": session_id,
                    "command": cmd,
                    "job_id": job_id,
                    "job_state": state,
                    "queued_jobs": queued,
                    "running_jobs": running,
                }))
            };
            to_json_bytes(&Response::err(id, err.to_body(), elapsed_ms).with_build(server::build()))
        }
        CTRL_PARKING_ERR => {
            let id = r.opt_id()?;
            let elapsed_ms = r.f64()?;
            let session_id = r.lp_str()?;
            to_json_bytes(
                &Response::err(id, parking_error_for(session_id).to_body(), elapsed_ms)
                    .with_build(server::build()),
            )
        }
        CTRL_PROTOCOL_ERR => {
            let id = r.opt_id()?;
            let client_proto = r.u32()?;
            to_json_bytes(
                &Response::err(id, server::protocol_error(client_proto).to_body(), 0.0)
                    .with_build(server::build()),
            )
        }
        CTRL_STOPPING_ERR => {
            let id = r.opt_id()?;
            let elapsed_ms = r.f64()?;
            to_json_bytes(
                &Response::err(id, server::stopping_error().to_body(), elapsed_ms)
                    .with_build(server::build()),
            )
        }
        CTRL_AUTH_ERR => {
            let id = r.opt_id()?;
            let elapsed_ms = r.f64()?;
            let err = CommandError::new(ErrorCode::AuthError, "Invalid or missing session token")
                .with_hint("Pass the token the daemon was started with (--token or BAKU_TOKEN).");
            to_json_bytes(&Response::err(id, err.to_body(), elapsed_ms).with_build(server::build()))
        }
        CTRL_WATCH_FRAME => {
            // sub: 0=idle, 1=error(lp(msg)), 2=sample(lp(sample_bin)), 3=list(lp(root))
            let sub = r.u8()?;
            let mut out = Vec::new();
            match sub {
                0 => {
                    write_frame_with_limit(&mut out, &json!({"idle": true}), HEADER)
                        .map_err(|e| e.to_string())?;
                    Ok(out)
                }
                1 => {
                    let msg = r.lp_str()?;
                    write_frame_with_limit(&mut out, &json!({"error": msg}), HEADER)
                        .map_err(|e| e.to_string())?;
                    Ok(out)
                }
                2 => encode_sample_wire(r.lp()?, None),
                3 => {
                    let root = Path::new(r.lp_str()?);
                    let val = ba_supervisor::logical::list(root).map_err(|e| e.to_string())?;
                    write_frame_with_limit(&mut out, &val, HEADER).map_err(|e| e.to_string())?;
                    Ok(out)
                }
                other => Err(format!("unknown CTRL_WATCH_FRAME sub {other}")),
            }
        }
        other => Err(format!("unknown CTRL kind {other}")),
    }
}

pub fn eng_proto(op: u32, payload: &[u8]) -> Result<OpReply, String> {
    match op {
        PROTO_BKU1_VALIDATE => {
            let mut r = Reader::new(payload);
            let b_op = r.u8()?;
            let id = r.u32()?;
            let body = r.rest();
            match decode_bku1_request(b_op, id, body) {
                Ok(_) => Ok(OpReply::ok(Vec::new())),
                Err(msg) => {
                    let frame = bku1_header_frame(0, &json!({"error": msg}))?;
                    Ok(OpReply::code(1, frame))
                }
            }
        }
        PROTO_BKU1_DECODE_CALL => {
            let mut r = Reader::new(payload);
            let b_op = r.u8()?;
            let id = r.u32()?;
            let body = r.rest();
            if b_op == 0x1f {
                let mut out = Vec::new();
                out.push(3u8); // HostCaps
                out.push(0u8); // is_render
                out.push(0u8); // has_session
                push_lp(&mut out, &[]);
                out.push(5u8);
                push_lp(&mut out, &[]);
                out.push(0u8); // requires_control
                out.push(0u8); // claims_session
                return Ok(OpReply::ok(out));
            }
            let req = match decode_bku1_request(b_op, id, body) {
                Ok(req) => req,
                Err(msg) => {
                    let frame = bku1_header_frame(0, &json!({"error": msg}))?;
                    return Ok(OpReply::code(1, frame));
                }
            };
            let sess = req.call.session().map(str::to_owned);
            let requires_control = u8::from(req.call.requires_control());
            // Matches server.rs (renders + program.run) and server/session_rpc.rs:350-352
            // (!kind.read(): SetFrame uses ReplyKind::Raw so it skips claim;
            // ExtInvoke is rejected before dispatch since v1 JS extensions were removed).
            let claims_session = u8::from(matches!(
                req.call,
                Call::RenderFrame { .. }
                    | Call::RenderSequence { .. }
                    | Call::ProgramRun { .. }
                    | Call::AnimKeysEdit { .. }
            ));
            let (route, is_render, obs_kind, obs_args): (u8, u8, u8, Vec<u8>) = match req.call {
                Call::SessionInfo { .. } => (0, 0, 5, Vec::new()),
                Call::RenderFrame { .. }
                | Call::RenderSequence { .. }
                | Call::ProgramRun { .. } => (0, 1, 5, Vec::new()),
                Call::SetFrame { .. }
                | Call::ExtList { .. }
                | Call::ExtPanel { .. }
                | Call::ExtInvoke { .. }
                | Call::ExtOverlay { .. }
                | Call::AnimKeysList { .. }
                | Call::AnimKeysEdit { .. } => (1, 0, 5, Vec::new()),
                Call::Snapshot { .. } => (2, 0, 0, Vec::new()),
                Call::Watch { interval_ms, .. } => {
                    (2, 0, 4, u64::from(interval_ms).to_le_bytes().to_vec())
                }
                Call::PlaybackPack {
                    frame_start,
                    frame_end,
                    include_skin,
                    ..
                } => {
                    let mut a = Vec::with_capacity(12);
                    a.push(u8::from(frame_start.is_some()));
                    a.extend_from_slice(&frame_start.unwrap_or(0).to_le_bytes());
                    a.push(u8::from(frame_end.is_some()));
                    a.extend_from_slice(&frame_end.unwrap_or(0).to_le_bytes());
                    a.push(u8::from(include_skin.is_some()));
                    a.push(u8::from(include_skin.unwrap_or(false)));
                    (2, 0, 1, a)
                }
                Call::Lint {
                    include_static,
                    top,
                    rig,
                    ..
                } => (
                    2,
                    0,
                    2,
                    to_json_bytes(&json!({
                        "include_static": include_static,
                        "top": top,
                        "rig": rig,
                    }))?,
                ),
                Call::Preview {
                    width,
                    height,
                    camera,
                    ..
                } => {
                    let mut p = json!({"width": width, "height": height, "samples": 4});
                    if let Some(c) = camera {
                        p["camera"] = c.into();
                    }
                    (2, 0, 3, to_json_bytes(&p)?)
                }
                Call::List {} => (2, 0, 5, Vec::new()),
                _ => (2, 0, 6, Vec::new()),
            };
            let mut out = Vec::new();
            out.push(route);
            out.push(is_render);
            match sess {
                Some(s) => {
                    out.push(1u8);
                    push_str(&mut out, &s);
                }
                None => {
                    out.push(0u8);
                    push_lp(&mut out, &[]);
                }
            }
            out.push(obs_kind);
            push_lp(&mut out, &obs_args);
            out.push(requires_control);
            out.push(claims_session);
            Ok(OpReply::ok(out))
        }
        PROTO_BKU1_ENCODE_ERR => {
            let mut r = Reader::new(payload);
            let id = r.u32()?;
            let items = decode_bsl(r.rest())?;
            let code = items.first().map(String::as_str).unwrap_or("SESSION_ERROR");
            let msg = items.get(1).map(String::as_str).unwrap_or("");
            let hint = items.get(2).map(String::as_str).unwrap_or("");
            Ok(OpReply::ok(bku1_error_frame(id, code, msg, hint)?))
        }
        PROTO_BKU1_ENCODE_HB => {
            let mut r = Reader::new(payload);
            let id = r.u32()?;
            let frame = BinResp::Heartbeat {}
                .prefix(id, 0)
                .map_err(|e| e.to_string())?;
            Ok(OpReply::ok(frame))
        }
        PROTO_BKU1_ENCODE_SAMPLE => {
            let mut r = Reader::new(payload);
            let id = r.u32()?;
            Ok(OpReply::ok(encode_sample_wire(r.rest(), Some(id))?))
        }
        PROTO_LEGACY_DECODE => match serde_json::from_slice::<Request>(payload) {
            Ok(req) => {
                let params_bytes = to_json_bytes(&req.params)?;
                let mut out = Vec::new();
                out.extend_from_slice(&req.protocol.to_le_bytes());
                match &req.id {
                    Some(id) => {
                        out.push(1);
                        push_str(&mut out, id);
                    }
                    None => {
                        out.push(0);
                        push_lp(&mut out, &[]);
                    }
                }
                match &req.token {
                    Some(tok) => {
                        out.push(1);
                        push_str(&mut out, tok);
                    }
                    None => {
                        out.push(0);
                        push_lp(&mut out, &[]);
                    }
                }
                push_str(&mut out, &req.cmd);
                push_lp(&mut out, &params_bytes);
                Ok(OpReply::ok(out))
            }
            Err(e) => {
                let err = CommandError::new(ErrorCode::ParseError, format!("Invalid request: {e}"));
                let resp = Response::err(None, err.to_body(), 0.0).with_build(server::build());
                Ok(OpReply::code(1, to_json_bytes(&resp)?))
            }
        },
        PROTO_LEGACY_ADMIT => {
            let mut req: Request = match serde_json::from_slice(payload) {
                Ok(r) => r,
                Err(e) => {
                    let err =
                        CommandError::new(ErrorCode::ParseError, format!("Invalid request: {e}"));
                    let resp = Response::err(None, err.to_body(), 0.0).with_build(server::build());
                    return Ok(OpReply::code(1, to_json_bytes(&resp)?));
                }
            };
            let req_id = req.id.clone();

            // Special legacy routing checks matching `server::connection_loop`.
            if server::is_legacy_session_rpc(&req) {
                let mut extra = Vec::new();
                extra.push("route".to_owned());
                extra.push("session_rpc".to_owned());
                if let Some(ext) = &req.extensions {
                    extra.push("extensions".to_owned());
                    extra.push(ext.clone());
                }
                return Ok(OpReply::ok(pack_admit(
                    0, 0, 0, 0, 0, 0, None, None, &req.cmd,
                    &to_json_bytes(&req.params)?, &[], &extra,
                )));
            }
            if req.cmd == "session.park_clean" {
                let target = req.params["target"].as_str().unwrap_or_default().to_owned();
                let build_s = req.params["build"].as_str().unwrap_or_default().to_owned();
                let pid_s = req.params["pid"]
                    .as_u64()
                    .map(|n| n.to_string())
                    .unwrap_or_default();
                let sess_s = req.params["session"].as_str().unwrap_or_default().to_owned();
                let extra = vec![
                    "route".into(),
                    "park_clean".into(),
                    "target".into(),
                    target,
                    "build".into(),
                    build_s,
                    "pid".into(),
                    pid_s,
                    "session".into(),
                    sess_s,
                ];
                return Ok(OpReply::ok(pack_admit(
                    0, 0, 1, 0, 0, 0, None, None, &req.cmd,
                    &to_json_bytes(&req.params)?, &[], &extra,
                )));
            }
            if server::is_legacy_observe(&req.cmd) {
                let mut extra = vec!["route".to_owned(), "observe".to_owned()];
                let params_bytes = to_json_bytes(&req.params)?;
                let had_session = req.params.get("session").is_some();
                if let Ok((_, q)) = Query::parse(req.clone(), Some("__local__")) {
                    if had_session {
                        if let Some(s) = q.session() {
                            extra.extend(["session".into(), s.to_owned()]);
                        }
                    } else if q.session().is_some() {
                        extra.extend([
                            "session".into(),
                            String::new(),
                            "session_omitted".into(),
                            "1".into(),
                        ]);
                    }
                    match q {
                        Query::List {} => extra.extend(["obs_kind".into(), "4".into()]),
                        Query::Watch {
                            interval_ms, once, ..
                        } => {
                            extra.extend([
                                "obs_kind".into(),
                                "0".into(),
                                "interval_ms".into(),
                                (if once { 0 } else { interval_ms }).to_string(),
                            ]);
                        }
                        Query::Preview { samples, .. } => {
                            extra.extend([
                                "obs_kind".into(),
                                "3".into(),
                                "samples".into(),
                                samples.to_string(),
                            ]);
                        }
                        Query::PlaybackPack {
                            frame_start,
                            frame_end,
                            include_skin,
                            ..
                        } => {
                            extra.extend(["obs_kind".into(), "1".into()]);
                            if let Some(s) = frame_start {
                                extra.extend(["frame_start".into(), s.to_string()]);
                            }
                            if let Some(e) = frame_end {
                                extra.extend(["frame_end".into(), e.to_string()]);
                            }
                            if let Some(k) = include_skin {
                                extra.extend(["include_skin".into(), if k { "1" } else { "0" }.into()]);
                            }
                        }
                        _ => {}
                    }
                }
                return Ok(OpReply::ok(pack_admit(
                    0, 0, 1, 0, 0, 0, None, None, &req.cmd, &params_bytes, &[], &extra,
                )));
            }

            let warnings = match ba_spec::deprecated::canonicalize(&req.cmd, &mut req.params) {
                Ok(w) => w,
                Err(message) => {
                    let err = CommandError::new(
                        ErrorCode::ValidationError,
                        format!("Invalid parameters for '{}': {message}", req.cmd),
                    )
                    .with_hint(format!(
                        "Run `ba describe {}` to see the parameter names.",
                        req.cmd
                    ));
                    let resp = Response::err(req_id, err.to_body(), 0.0).with_build(server::build());
                    return Ok(OpReply::code(1, to_json_bytes(&resp)?));
                }
            };

            let (job_opts, cleaned_params) = cmd_jobs::extract_job_options(&req.params);
            let coerced = server::request_params(&req);
            let mut extra = Vec::new();
            if let Some(name) = &job_opts.name {
                extra.extend(["job_name".into(), name.clone()]);
            }
            if let Some(ext) = req.extensions.as_ref().filter(|s| !s.is_empty()) {
                extra.extend(["extensions".into(), ext.clone()]);
            }

            let mut wait_ms: Option<u64> = None;
            let mut job_id: Option<String> = None;

            if req.cmd.starts_with("job.") {
                if let Err(err) = server::validate_job_params(&req.cmd, &coerced) {
                    let resp = Response::err(req_id, err.to_body(), 0.0).with_build(server::build());
                    return Ok(OpReply::code(1, to_json_bytes(&resp)?));
                }
                match req.cmd.as_str() {
                    "job.list" => {
                        let f = cmd_jobs::JobFilter::from_params(&coerced);
                        if let Some(states) = f.states {
                            for st in states {
                                extra.extend(["state".into(), st]);
                            }
                        }
                        if let Some(c) = f.cmd {
                            extra.extend(["filter_cmd".into(), c]);
                        }
                        if let Some(l) = f.limit {
                            extra.extend(["limit".into(), l.to_string()]);
                        }
                    }
                    "job.status" | "job.cancel" | "job.wait" => {
                        match cmd_jobs::job_id_param(&coerced) {
                            Ok(id) => job_id = Some(id),
                            Err(err) => {
                                let resp = Response::err(req_id, err.to_body(), 0.0)
                                    .with_build(server::build());
                                return Ok(OpReply::code(1, to_json_bytes(&resp)?));
                            }
                        }
                        if req.cmd == "job.wait" {
                            wait_ms = cmd_jobs::wait_timeout_from_params(&coerced)
                                .map(|d| u64::try_from(d.as_millis()).unwrap_or(u64::MAX));
                            let stream = coerced
                                .get("stream_progress")
                                .and_then(Value::as_bool)
                                .unwrap_or(false);
                            extra.extend(["stream".into(), if stream { "1" } else { "0" }.into()]);
                        }
                    }
                    other => {
                        let err = CommandError::new(
                            ErrorCode::UnknownCommand,
                            format!("Unknown job command '{other}'"),
                        )
                        .with_hint(
                            "Available job commands: job.list, job.status, job.wait, job.cancel.",
                        );
                        let resp =
                            Response::err(req_id, err.to_body(), 0.0).with_build(server::build());
                        return Ok(OpReply::code(1, to_json_bytes(&resp)?));
                    }
                }
                return Ok(OpReply::ok(pack_admit(
                    0,
                    0,
                    u8::from(!job_opts.background),
                    0,
                    0,
                    0,
                    wait_ms,
                    job_id.as_deref(),
                    &req.cmd,
                    &to_json_bytes(&coerced)?,
                    &warnings,
                    &extra,
                )));
            }

            let wants_gpu = coerced.get("init_gpu").and_then(Value::as_bool) == Some(true);
            let is_ctrl = !job_opts.background
                && (req.cmd == "session.status"
                    || (server::specs()
                        .get(&req.cmd)
                        .is_some_and(|s| s.plane == CommandPlane::Control)
                        && !(req.cmd == "session.ping" && wants_gpu)
                        && matches!(
                            req.cmd.as_str(),
                            "session.ping" | "session.shutdown" | "config.get"
                        )));
            if is_ctrl {
                if req.cmd != "session.status"
                    && let Err(err) = server::validate_job_params(&req.cmd, &coerced)
                {
                    let resp = Response::err(req_id, err.to_body(), 0.0).with_build(server::build());
                    return Ok(OpReply::code(1, to_json_bytes(&resp)?));
                }
                return Ok(OpReply::ok(pack_admit(
                    0,
                    0,
                    1,
                    0,
                    0,
                    0,
                    None,
                    None,
                    &req.cmd,
                    &to_json_bytes(&coerced)?,
                    &warnings,
                    &extra,
                )));
            }

            let scene_replace = u8::from(server::replaces_scene(&req.cmd));
            if job_opts.background {
                let (job_kind, norm_params) = if req.cmd == "daemon.selftest" {
                    if let Err(err) = server::validate_job_params(&req.cmd, &coerced) {
                        let resp =
                            Response::err(req_id, err.to_body(), 0.0).with_build(server::build());
                        return Ok(OpReply::code(1, to_json_bytes(&resp)?));
                    }
                    let (_, selftest_params) = cmd_jobs::extract_job_options(&coerced);
                    let steps = selftest_params
                        .get("steps")
                        .and_then(Value::as_i64)
                        .unwrap_or(20)
                        .clamp(1, 5000);
                    extra.extend(["total_frames".into(), steps.to_string()]);
                    (1u8, to_json_bytes(&selftest_params)?)
                } else {
                    match server::admit(&req) {
                        Ok(admitted) => (0u8, to_json_bytes(admitted.params())?),
                        Err(err) => {
                            let resp = Response::err(req_id, err.to_body(), 0.0)
                                .with_build(server::build());
                            return Ok(OpReply::code(1, to_json_bytes(&resp)?));
                        }
                    }
                };
                return Ok(OpReply::ok(pack_admit(
                    1,
                    1,
                    0,
                    scene_replace,
                    0,
                    job_kind,
                    None,
                    None,
                    &req.cmd,
                    &norm_params,
                    &warnings,
                    &extra,
                )));
            }

            let work_kind = if req.cmd == "render.farm_preflight" {
                #[cfg(feature = "farm")]
                {
                    let mut pf = cleaned_params.clone();
                    let rg = pf
                        .as_object_mut()
                        .and_then(|o| o.remove("_cloud_require_gpu"))
                        .and_then(|v| v.as_bool())
                        .unwrap_or(false);
                    let co = pf
                        .as_object_mut()
                        .and_then(|o| o.remove("_cloud_only"))
                        .and_then(|v| v.as_bool())
                        .unwrap_or(false);
                    let check_req = Request {
                        id: req.id.clone(),
                        cmd: "render.sequence".to_owned(),
                        params: pf,
                        token: req.token.clone(),
                        protocol: req.protocol,
                        extensions: req.extensions.clone(),
                    };
                    if let Err(err) = server::admit(&check_req) {
                        let resp = server::with_deprecations(
                            Response::err(req_id, err.to_body(), 0.0),
                            &warnings,
                        )
                        .with_build(server::build());
                        return Ok(OpReply::code(1, to_json_bytes(&resp)?));
                    }
                    let pf_flags = u8::from(rg) | (u8::from(co) << 1);
                    extra.extend(["pf_flags".into(), pf_flags.to_string()]);
                    4u8
                }
                #[cfg(not(feature = "farm"))]
                {
                    let err = CommandError::new(
                        ErrorCode::UnknownCommand,
                        "Unknown command 'render.farm_preflight'",
                    );
                    let resp = Response::err(req_id, err.to_body(), 0.0).with_build(server::build());
                    return Ok(OpReply::code(1, to_json_bytes(&resp)?));
                }
            } else {
                if let Err(err) = server::admit(&req) {
                    let resp = server::with_deprecations(
                        Response::err(req_id, err.to_body(), 0.0),
                        &warnings,
                    )
                    .with_build(server::build());
                    return Ok(OpReply::code(1, to_json_bytes(&resp)?));
                }
                0u8
            };

            Ok(OpReply::ok(pack_admit(
                1,
                0,
                0,
                scene_replace,
                work_kind,
                0,
                None,
                None,
                &req.cmd,
                &to_json_bytes(&cleaned_params)?,
                &warnings,
                &extra,
            )))
        }
        PROTO_LEGACY_ENCODE_ERR => {
            let items = decode_bsl(payload)?;
            let has_id = items.first().is_some_and(|s| parse_bool(s));
            let id = has_id.then(|| items.get(1).cloned().unwrap_or_default());
            let code = parse_error_code(items.get(2).map(String::as_str).unwrap_or("INTERNAL_ERROR"));
            let msg = items.get(3).cloned().unwrap_or_default();
            let hint = items.get(4).cloned().unwrap_or_default();
            let reason = items.get(5).cloned().unwrap_or_default();
            let retryable = items.get(6).is_some_and(|s| parse_bool(s));
            let elapsed_ms = items
                .get(7)
                .and_then(|s| s.parse::<u64>().ok())
                .map_or(0.0, f64::from_bits);
            let mut err = CommandError::new(code, msg);
            if !hint.is_empty() {
                err = err.with_hint(hint);
            }
            if !reason.is_empty() || retryable {
                let mut d = serde_json::Map::new();
                if reason == "BA_HOTLOAD_OTHER_BUILD" {
                    d.insert(
                        "status".into(),
                        json!(handlers::blood::BA_HOTLOAD_OTHER_BUILD),
                    );
                    d.insert(
                        "status_name".into(),
                        Value::String("BA_HOTLOAD_OTHER_BUILD".into()),
                    );
                    d.insert("entry_invoked".into(), Value::Bool(false));
                    d.insert("trapped".into(), Value::Bool(false));
                    d.insert("trap_code".into(), json!(0));
                    d.insert("rolled_back".into(), Value::Bool(true));
                    d.insert(
                        "ba_last_error".into(),
                        Value::String(
                            "direct Blood plugin was compiled for a different Baku build/ABI"
                                .into(),
                        ),
                    );
                }
                if !reason.is_empty() {
                    d.insert("reason".into(), Value::String(reason));
                }
                if retryable {
                    d.insert("retryable".into(), Value::Bool(true));
                }
                err = err.with_details(Value::Object(d));
            }
            let resp = Response::err(id, err.to_body(), elapsed_ms).with_build(server::build());
            Ok(OpReply::ok(to_json_bytes(&resp)?))
        }
        PROTO_LEGACY_ENCODE_CTRL => Ok(OpReply::ok(encode_legacy_ctrl(payload)?)),
        PROTO_LEGACY_VALIDATE_JOB => {
            let mut r = Reader::new(payload);
            let items = r.bsl()?;
            let cmd = items.first().map(String::as_str).unwrap_or_default();
            let raw_params = r.rest();
            let params: Value = if raw_params.is_empty() {
                json!({})
            } else {
                serde_json::from_slice(raw_params).map_err(|e| e.to_string())?
            };
            match server::validate_job_params(cmd, &params) {
                Ok(()) => Ok(OpReply::ok(Vec::new())),
                Err(e) => {
                    let b = e.to_body();
                    Ok(OpReply::code(
                        1,
                        encode_bsl([
                            b.code.as_str(),
                            b.message.as_str(),
                            b.fix_hint.as_deref().unwrap_or(""),
                        ]),
                    ))
                }
            }
        }
        PROTO_LEGACY_PATCH_WAKE => {
            let mut r = Reader::new(payload);
            let flags = r.u32()?;
            let (session_id, raw_resp) = if (flags & 4) != 0 {
                let sid = r.lp_str()?.to_owned();
                (sid, r.rest())
            } else {
                (String::new(), r.rest())
            };
            if (flags & 1) == 0 {
                return Ok(OpReply::ok(raw_resp.to_vec()));
            }
            let mut resp: Response =
                serde_json::from_slice(raw_resp).map_err(|e| e.to_string())?;
            if let Some(Value::Object(result)) = resp.result.as_mut() {
                let sid = if !session_id.is_empty() {
                    session_id
                } else {
                    result
                        .get("session_id")
                        .or_else(|| result.get("session"))
                        .and_then(Value::as_str)
                        .unwrap_or("default")
                        .to_owned()
                };
                result.insert("_recovered".into(), Value::Bool(true));
                result.insert(
                    "_recovery".into(),
                    json!({
                        "session_id": sid,
                        "cause": "gpu_downgrade",
                        "warning": "This scene was parked on a GPU worker and resumed on CPU. Cycles will use the CPU; GPU-only commands are unavailable.",
                    }),
                );
                Ok(OpReply::ok(to_json_bytes(&resp)?))
            } else {
                Ok(OpReply::code(1, raw_resp.to_vec()))
            }
        }
        PROTO_LEGACY_EXTRACT_PROG => {
            let Ok(req) = serde_json::from_slice::<Request>(payload) else {
                return Ok(OpReply::code(1, Vec::new()));
            };
            if req.cmd != "program.run" {
                return Ok(OpReply::code(1, Vec::new()));
            }
            if req.params.get("code").is_some() || req.params.get("path").is_some() {
                return Ok(OpReply::code(1, Vec::new()));
            }
            let Some(plugin) = req
                .params
                .get("plugin")
                .and_then(Value::as_str)
                .filter(|s| !s.trim().is_empty())
            else {
                return Ok(OpReply::code(1, Vec::new()));
            };
            let mut out = Vec::new();
            push_str(&mut out, plugin);
            push_lp(&mut out, &encode_bsl(std::iter::empty::<&str>()));
            push_lp(&mut out, &encode_bsl(std::iter::empty::<&str>()));
            Ok(OpReply::ok(out))
        }
        PROTO_BKU2_DECODE_FRAME => {
            // in: frame_kind: u8 + raw frame payload (already chunk-reassembled)
            let mut r = Reader::new(payload);
            let kind_u8 = r.u8()?;
            let Some(kind) = FrameKind::from_u8(kind_u8) else {
                return Err(format!("unknown BKU2 frame_kind {kind_u8}"));
            };
            let frame = Frame::decode_payload(kind, r.rest()).map_err(|e| e.to_string())?;
            let mut out = Vec::new();
            out.push(kind_u8);
            match frame {
                Frame::Hello(h) => {
                    let valid = h.validate_version_and_schema().is_ok();
                    out.push(u8::from(valid));
                    out.extend_from_slice(&h.proto.to_le_bytes());
                    out.extend_from_slice(&h.caps.to_le_bytes());
                    out.extend_from_slice(&h.inline_limit.to_le_bytes());
                    out.extend_from_slice(&h.credit_bytes.to_le_bytes());
                    push_lp(&mut out, &h.auth_cap);
                }
                Frame::Control(c) => match c {
                    Control::Subscribe {
                        topic,
                        subject,
                        max_hz,
                        base_rev,
                    } => {
                        out.push(0);
                        out.push(topic.as_u8());
                        out.extend_from_slice(&max_hz.to_le_bytes());
                        out.extend_from_slice(&base_rev.to_le_bytes());
                        push_str(&mut out, &subject);
                    }
                    Control::Unsubscribe { topic, subject } => {
                        out.push(1);
                        out.push(topic.as_u8());
                        push_str(&mut out, &subject);
                    }
                    Control::Cancel { req_id } => {
                        out.push(2);
                        out.extend_from_slice(&req_id.to_le_bytes());
                    }
                    Control::Release {
                        pool,
                        slot,
                        generation,
                    } => {
                        out.push(3);
                        out.extend_from_slice(&pool.to_le_bytes());
                        out.extend_from_slice(&slot.to_le_bytes());
                        out.extend_from_slice(&generation.to_le_bytes());
                    }
                    Control::Credit { bytes } => {
                        out.push(4);
                        out.extend_from_slice(&bytes.to_le_bytes());
                    }
                },
                Frame::GetBlobs(gb) => {
                    out.extend_from_slice(&gb.req_id.to_le_bytes());
                    out.push(gb.prio);
                    out.extend_from_slice(&(gb.items.len() as u32).to_le_bytes());
                    for item in gb.items {
                        out.extend_from_slice(&item.hash);
                        out.extend_from_slice(&item.offset.to_le_bytes());
                        out.extend_from_slice(&item.len.to_le_bytes());
                    }
                }
                Frame::Action(a) => {
                    out.extend_from_slice(&a.seq.to_le_bytes());
                    out.extend_from_slice(&a.trace_id.to_le_bytes());
                    out.push(a.topic.as_u8());
                    out.extend_from_slice(&a.coalesce_key.to_le_bytes());
                    match a.idempotency_key {
                        Some(k) => {
                            out.push(1);
                            out.extend_from_slice(&k);
                        }
                        None => {
                            out.push(0);
                            out.extend_from_slice(&[0u8; 16]);
                        }
                    }
                    out.extend_from_slice(&a.op.to_le_bytes());
                    let packed_call = match pack_bku2_action_call(a.op, &a.args) {
                        Ok(b) => b,
                        Err(msg) => {
                            let mut b = Vec::with_capacity(1 + 4 + msg.len());
                            b.push(0xffu8);
                            push_str(&mut b, &msg);
                            b
                        }
                    };
                    push_lp(&mut out, &packed_call);
                }
                Frame::Ephemeral(e) => {
                    out.push(e.topic.as_u8());
                    out.extend_from_slice(&e.key.to_le_bytes());
                    out.extend_from_slice(&e.seq.to_le_bytes());
                    out.extend_from_slice(&e.acked_seq.to_le_bytes());
                    out.extend_from_slice(&e.trace_id.to_le_bytes());
                    out.push(e.kind.as_u8());
                    push_lp(&mut out, &e.meta);
                    match e.payload {
                        EphemeralPayload::Inline(b) => {
                            out.push(0);
                            push_lp(&mut out, &b);
                        }
                        EphemeralPayload::PoolSlot {
                            pool,
                            slot,
                            generation,
                            byte_len,
                        } => {
                            out.push(1);
                            out.extend_from_slice(&pool.to_le_bytes());
                            out.extend_from_slice(&slot.to_le_bytes());
                            out.extend_from_slice(&generation.to_le_bytes());
                            out.extend_from_slice(&byte_len.to_le_bytes());
                        }
                    }
                }
                _ => {
                    push_lp(&mut out, r.rest());
                }
            }
            Ok(OpReply::ok(out))
        }
        PROTO_BKU2_ENCODE_FRAME => {
            let mut r = Reader::new(payload);
            let sub = r.u32()?;
            let stream_id = r.u32()?;
            let wire = match sub {
                // 0 = Server Hello(client_caps: u32)
                0 => {
                    let client_caps = r.u32()?;
                    #[cfg(unix)]
                    let server_caps = bku2::ALL_LOCAL_CAPS;
                    #[cfg(not(unix))]
                    let server_caps = bku2::ALL_REMOTE_CAPS;
                    let frame = Frame::Hello(Hello {
                        proto: bku2::PROTO_VERSION,
                        schema_hash: bku2::SCHEMA_HASH,
                        caps: client_caps & server_caps,
                        inline_limit: DEFAULT_INLINE_LIMIT,
                        credit_bytes: DEFAULT_CREDIT_BYTES,
                        auth_cap: Vec::new(),
                    });
                    encode_bku2_wire_chunks(&frame, stream_id, None)?
                }
                // 1 = Reply(seq, trace_id, rev, status: u8, lp(code), lp(msg), has_val: u8, lp(val))
                1 => {
                    let seq = r.u64()?;
                    let trace_id = r.u64()?;
                    let rev = r.u64()?;
                    let status = r.u8()?;
                    let code = r.lp_str()?;
                    let msg = r.lp_str()?;
                    let has_val = r.u8()? != 0;
                    let val = r.lp()?;
                    let reply = match status {
                        0 => Reply::ok(seq, trace_id, rev, has_val.then(|| val.to_vec())),
                        1 => Reply::err(seq, trace_id, rev, code, msg),
                        2 => Reply::cancelled(seq, trace_id, rev),
                        3 => Reply::superseded(seq, trace_id, rev),
                        _ => Reply {
                            seq,
                            trace_id,
                            rev,
                            status: ReplyStatus::Err,
                            error: Some((code.to_owned(), msg.to_owned())),
                            value: None,
                        },
                    };
                    encode_bku2_wire_chunks(&Frame::Reply(reply), stream_id, None)?
                }
                // 2 = BlobData(req_id, hash[32], offset, total_len, present: u8, lp(bytes))
                2 => {
                    let req_id = r.u64()?;
                    let hash: [u8; 32] = r.take(32)?.try_into().unwrap();
                    let offset = r.u64()?;
                    let total_len = r.u64()?;
                    let present = r.u8()? != 0;
                    let bytes = r.lp()?;
                    let frame = Frame::BlobData(BlobData {
                        req_id,
                        hash,
                        offset,
                        total_len,
                        encoding: ENCODING_RAW,
                        payload: if present {
                            BlobPayload::Inline(bytes.to_vec())
                        } else {
                            BlobPayload::Missing
                        },
                    });
                    encode_bku2_wire_chunks(&frame, stream_id, None)?
                }
                // 3 = Wrap envelope (frame_kind: u8, prio: u8, lp(payload)) into wire chunks
                3 => {
                    let kind_u8 = r.u8()?;
                    let prio = r.u8()?;
                    let body = r.lp()?;
                    let kind = FrameKind::from_u8(kind_u8)
                        .ok_or_else(|| format!("unknown BKU2 frame_kind {kind_u8}"))?;
                    let frame = Frame::decode_payload(kind, body).map_err(|e| e.to_string())?;
                    encode_bku2_wire_chunks(&frame, stream_id, Some(prio))?
                }
                // 4 = ExtList bytes (raw value for ActionOp::ExtList reply)
                4 => bku2_session::build_ext_list_bytes().map_err(|e| e.to_string())?,
                // 5 = SessionList bytes (lp(root))
                5 => {
                    let root = Path::new(r.lp_str()?);
                    let val = ba_supervisor::logical::list(root).map_err(|e| e.to_string())?;
                    let resp = binary::from_header(&val).map_err(|e| e.to_string())?;
                    resp.encode_body().map_err(|e| e.to_string())?
                }
                other => return Err(format!("unknown PROTO_BKU2_ENCODE_FRAME sub {other}")),
            };
            Ok(OpReply::ok(wire))
        }
        PROTO_BKU1_SESSION_RPC => {
            let mut r = Reader::new(payload);
            let sub = r.u32()?;
            match sub {
                // 0 = BKU1 List(id: u32, lp(root))
                0 => {
                    let id = r.u32()?;
                    let root = Path::new(r.lp_str()?);
                    let val = ba_supervisor::logical::list(root).map_err(|e| e.to_string())?;
                    Ok(OpReply::ok(bku1_header_frame(id, &val)?))
                }
                // 1 = BKU1 ExtList(id: u32, lp(extensions))
                1 => {
                    let id = r.u32()?;
                    let ext = r.lp_str()?;
                    let val = ext_list_json((!ext.is_empty()).then_some(ext))?;
                    Ok(OpReply::ok(bku1_header_frame(id, &val)?))
                }
                // 2 = Legacy session_rpc ExtList(lp(extensions)) -> 4-byte BE framed
                2 => {
                    let ext = r.lp_str()?;
                    let val = ext_list_json((!ext.is_empty()).then_some(ext))?;
                    let mut out = Vec::new();
                    write_frame_with_limit(&mut out, &val, HEADER).map_err(|e| e.to_string())?;
                    Ok(OpReply::ok(out))
                }
                // 3 = Legacy session_rpc v1 ext.{panel,invoke,overlay} error -> 4-byte BE framed
                3 => {
                    let session_id = r.lp_str()?;
                    let raw = r.lp()?;
                    let msg = match serde_json::from_slice::<Request>(raw)
                        .map_err(|e| e.to_string())
                        .and_then(|req| {
                            Query::parse(req, Some(session_id))
                                .map(|(_, q)| q)
                                .map_err(|e| e.to_string())
                        }) {
                        Ok(q) if q.session() != Some(session_id) => {
                            std::io::Error::from(std::io::ErrorKind::InvalidInput).to_string()
                        }
                        Ok(_) => {
                            "v1 JavaScript extensions have been removed; use ba-ext v2 native Blood extensions"
                                .to_owned()
                        }
                        Err(e) => e,
                    };
                    let mut out = Vec::new();
                    write_frame_with_limit(&mut out, &json!({"error": msg}), HEADER)
                        .map_err(|e| e.to_string())?;
                    Ok(OpReply::ok(out))
                }
                // 4 = Legacy session_rpc parse/admit(lp(session_id), lp(raw_req))
                //     for scene.set_frame, anim.keys.list, anim.keys.edit
                4 => {
                    let session_id = r.lp_str()?;
                    let raw = r.lp()?;
                    struct ParsedRpc {
                        requires_control: u8,
                        claims_session: u8,
                        reply_kind: u8,
                        work_kind: u8,
                        frame_i32: i32,
                        cmd: String,
                        synth_bytes: Vec<u8>,
                    }
                    let parsed = (|| -> Result<ParsedRpc, String> {
                        let req: Request =
                            serde_json::from_slice(raw).map_err(|e| e.to_string())?;
                        let (_, q) =
                            Query::parse(req, Some(session_id)).map_err(|e| e.to_string())?;
                        if q.session() != Some(session_id) {
                            return Err(
                                std::io::Error::from(std::io::ErrorKind::InvalidInput).to_string()
                            );
                        }
                        let requires_control = u8::from(q.requires_control());
                        match q {
                            Query::SetFrame { frame, .. } => {
                                let synth =
                                    Request::new("scene.set_frame", json!({"frame": frame}));
                                Ok(ParsedRpc {
                                    requires_control,
                                    claims_session: 0, // ReplyKind::Raw skips claim
                                    reply_kind: 0,     // Raw
                                    work_kind: 3,      // Work::SetFrame
                                    frame_i32: frame,
                                    cmd: "scene.set_frame".to_owned(),
                                    synth_bytes: to_json_bytes(&synth)?,
                                })
                            }
                            Query::AnimKeysList { .. } => {
                                let synth = Request::new("anim.keys.list", json!({}));
                                server::admit(&synth).map_err(|e| e.to_string())?;
                                Ok(ParsedRpc {
                                    requires_control,
                                    claims_session: 0, // ReplyKind::Raw skips claim
                                    reply_kind: 0,     // Raw
                                    work_kind: 1,      // Work::Panel
                                    frame_i32: 0,
                                    cmd: "anim.keys.list".to_owned(),
                                    synth_bytes: to_json_bytes(&synth)?,
                                })
                            }
                            Query::AnimKeysEdit {
                                operation, input, ..
                            } => {
                                if !session_rpc::BKU2_ANIM_EDIT_OPS.contains(&operation.as_str()) {
                                    return Err("unknown anim.keys.edit operation".to_owned());
                                }
                                let synth = Request::new(&operation, input);
                                server::admit(&synth).map_err(|e| e.to_string())?;
                                Ok(ParsedRpc {
                                    requires_control,
                                    claims_session: 1, // ReplyKind::AnimEdit claims session
                                    reply_kind: 1,     // AnimEdit
                                    work_kind: 2,      // Work::Invoke
                                    frame_i32: 0,
                                    cmd: operation,
                                    synth_bytes: to_json_bytes(&synth)?,
                                })
                            }
                            _ => Err("unsupported session_rpc query".to_owned()),
                        }
                    })();
                    match parsed {
                        Ok(p) => {
                            let mut out =
                                Vec::with_capacity(8 + 8 + p.cmd.len() + p.synth_bytes.len());
                            out.push(p.requires_control);
                            out.push(p.claims_session);
                            out.push(p.reply_kind);
                            out.push(p.work_kind);
                            out.extend_from_slice(&p.frame_i32.to_le_bytes());
                            push_str(&mut out, &p.cmd);
                            push_lp(&mut out, &p.synth_bytes);
                            Ok(OpReply::ok(out))
                        }
                        Err(msg) => {
                            let mut out = Vec::new();
                            write_frame_with_limit(&mut out, &json!({"error": msg}), HEADER)
                                .map_err(|e| e.to_string())?;
                            Ok(OpReply::code(1, out))
                        }
                    }
                }
                // 5 = Legacy session_rpc format reply(reply_kind: u8, scene_rev: u64 LE, lp(resp_wire_bytes))
                5 => {
                    let reply_kind = r.u8()?;
                    let scene_rev = r.u64()?;
                    let raw_resp = r.lp()?;
                    let response: Response =
                        serde_json::from_slice(raw_resp).map_err(|e| e.to_string())?;
                    let body = if let Some(error) = response.error {
                        json!({"error": error})
                    } else if let Some(mut receipt) = response.result {
                        match reply_kind {
                            0 => {
                                if let Some(obj) = receipt.as_object_mut() {
                                    obj.remove("scene_revision");
                                }
                                receipt
                            }
                            1 => {
                                let removed = receipt
                                    .as_object_mut()
                                    .and_then(|o| o.remove("scene_revision"));
                                let rev = removed.unwrap_or_else(|| {
                                    if scene_rev != 0 {
                                        Value::from(scene_rev)
                                    } else {
                                        Value::Null
                                    }
                                });
                                json!({
                                    "anim_edit": true,
                                    "result": receipt,
                                    "scene_revision": rev,
                                })
                            }
                            other => {
                                return Err(format!(
                                    "unknown PROTO_BKU1_SESSION_RPC reply_kind {other}"
                                ));
                            }
                        }
                    } else {
                        json!({"error": "missing operation result"})
                    };
                    let mut out = Vec::new();
                    write_frame_with_limit(&mut out, &body, HEADER).map_err(|e| e.to_string())?;
                    Ok(OpReply::ok(out))
                }
                other => Err(format!("unknown PROTO_BKU1_SESSION_RPC sub {other}")),
            }
        }
        other => Err(format!("unknown proto op {other}")),
    }
}

fn pack_bku2_action_call(op: u16, args: &[u8]) -> Result<Vec<u8>, String> {
    let call = ActionCall::decode(op, args).map_err(|e| e.to_string())?;
    let mut out = Vec::new();
    match call {
        ActionCall::SetFrame { frame } => {
            out.push(1);
            out.extend_from_slice(&frame.to_le_bytes());
        }
        ActionCall::ExtList => out.push(2),
        ActionCall::ExtPanel { ext_id, selection } => {
            out.push(3);
            push_str(&mut out, &ext_id);
            push_lp(&mut out, &encode_bsl(&selection));
        }
        ActionCall::ExtOverlay { ext_id, selection } => {
            out.push(4);
            push_str(&mut out, &ext_id);
            push_lp(&mut out, &encode_bsl(&selection));
        }
        ActionCall::ExtInvoke {
            ext_id,
            operation,
            input,
        } => {
            let is_clip_select =
                operation == "clip_select" || operation.ends_with(".clip_select");
            if is_clip_select
                && let binary::BinVal::Map(ref m) = input
                && let Some(binary::BinVal::Str(clip_name)) = m.get("clip")
            {
                let actor_name = match m.get("actor") {
                    Some(binary::BinVal::Str(a)) => a.as_str(),
                    _ => "",
                };
                let out_val = binary::BinVal::Map(std::collections::BTreeMap::from([
                    ("ok".into(), binary::BinVal::Bool(true)),
                    (
                        "active_clip".into(),
                        binary::BinVal::Str(clip_name.clone()),
                    ),
                ]));
                let reply_val_bytes =
                    binary::encode_binval(&out_val).map_err(|e| e.to_string())?;
                out.push(254u8);
                push_str(&mut out, &ext_id);
                push_str(&mut out, actor_name);
                push_str(&mut out, clip_name);
                push_lp(&mut out, &reply_val_bytes);
            } else {
                out.push(5);
                push_str(&mut out, &ext_id);
                push_str(&mut out, &operation);
                push_lp(&mut out, &to_json_bytes(&input.into_input())?);
            }
        }
        ActionCall::DragHandle {
            ext_id,
            handle_id,
            phase,
            mode,
            pos,
            rot,
        } => {
            out.push(6);
            push_str(&mut out, &ext_id);
            push_str(&mut out, &handle_id);
            out.push(phase);
            out.push(mode);
            for v in pos {
                out.extend_from_slice(&v.to_bits().to_le_bytes());
            }
            for v in rot {
                out.extend_from_slice(&v.to_bits().to_le_bytes());
            }
        }
        ActionCall::ClipSelect {
            ext_id,
            actor,
            clip,
        } => {
            out.push(7);
            push_str(&mut out, &ext_id);
            push_str(&mut out, &actor);
            push_str(&mut out, &clip);
        }
        ActionCall::AnimKeysList { ext_id } => {
            out.push(8);
            push_str(&mut out, &ext_id);
        }
        ActionCall::AnimKeysEdit { operation, input } => {
            out.push(9);
            push_str(&mut out, &operation);
            push_lp(&mut out, &to_json_bytes(&input.into_input())?);
        }
        ActionCall::SceneLint {
            include_static,
            top,
            rig,
        } => {
            out.push(10);
            out.push(u8::from(include_static));
            out.extend_from_slice(&top.to_le_bytes());
            out.push(u8::from(rig));
        }
        ActionCall::CyclesPreview {
            width,
            height,
            max_spp,
            camera,
        } => {
            out.push(11);
            out.extend_from_slice(&width.to_le_bytes());
            out.extend_from_slice(&height.to_le_bytes());
            out.extend_from_slice(&max_spp.to_le_bytes());
            match camera {
                Some(c) => {
                    out.push(1);
                    push_str(&mut out, &c);
                }
                None => {
                    out.push(0);
                    push_lp(&mut out, &[]);
                }
            }
        }
        ActionCall::PerfDump => out.push(12),
        ActionCall::SessionList => out.push(13),
        ActionCall::ExtStateGet { entity, slot_id } => {
            out.push(14);
            push_str(&mut out, &entity);
            push_str(&mut out, &slot_id);
        }
        ActionCall::ExtStateSet {
            entity,
            slot_id,
            bytes,
        } => {
            out.push(15);
            push_str(&mut out, &entity);
            push_str(&mut out, &slot_id);
            push_lp(&mut out, &bytes);
        }
        ActionCall::ExtOpCall { op_name, req } => {
            out.push(16);
            push_str(&mut out, &op_name);
            push_lp(&mut out, &req);
        }
        ActionCall::ExtPanelV2 { panel_id, entity } => {
            out.push(17);
            push_str(&mut out, &panel_id);
            push_str(&mut out, &entity);
        }
        ActionCall::ExtOverlayV2 {
            overlay_id,
            entity,
            frame,
            event,
        } => {
            out.push(18);
            push_str(&mut out, &overlay_id);
            push_str(&mut out, &entity);
            out.extend_from_slice(&frame.to_bits().to_le_bytes());
            push_lp(&mut out, &event);
        }
        ActionCall::ExtV2List => out.push(19),
    }
    Ok(out)
}

#[allow(clippy::too_many_arguments)]
fn pack_admit(
    plane: u8,
    is_async: u8,
    is_probe: u8,
    scene_replace: u8,
    work_kind: u8,
    job_kind: u8,
    wait_ms: Option<u64>,
    job_id: Option<&str>,
    cmd: &str,
    params_blob: &[u8],
    warnings: &[String],
    extra: &[String],
) -> Vec<u8> {
    let mut out = vec![plane, is_async, is_probe, scene_replace, work_kind, job_kind];
    match wait_ms {
        Some(ms) => {
            out.push(1);
            out.extend_from_slice(&ms.to_le_bytes());
        }
        None => {
            out.push(0);
            out.extend_from_slice(&0u64.to_le_bytes());
        }
    }
    match job_id {
        Some(id) => {
            out.push(1);
            push_str(&mut out, id);
        }
        None => {
            out.push(0);
            push_lp(&mut out, &[]);
        }
    }
    push_str(&mut out, cmd);
    push_lp(&mut out, params_blob);
    push_lp(&mut out, &encode_bsl(warnings));
    push_lp(&mut out, &encode_bsl(extra));
    out
}

// ---------------------------------------------------------------------------
// Stateless runtime / metadata / worker / farm entrypoints
// ---------------------------------------------------------------------------

pub fn daemon_version() -> &'static str {
    env!("BA_BUILD_VERSION")
}

pub fn build_id() -> &'static str {
    env!("BA_BUILD_COMMIT")
}

pub fn set_direct_host_info(supported: bool, abi_tag: u64) {
    handlers::blood::set_direct_host_info(supported, abi_tag);
}

pub fn renamed_env_notice_current() -> Option<String> {
    let names = std::env::vars_os().filter_map(|(name, _)| name.into_string().ok());
    crate::renamed_env_notice(names)
}

pub fn boot_stage(stage: u32) {
    let s = match stage {
        0 => Stage::Setup,
        1 => Stage::Lock,
        2 => Stage::Blender,
        3 => Stage::Devices,
        4 => Stage::Socket,
        _ => return,
    };
    boot::enter(s);
}

/// Populate `BA_CYCLES_WORKER` and `OCIO` from the discovered `lib/cycles` runtime.
/// Must be called while the process is single-threaded.
pub fn seed_cycles_env() -> Result<(), String> {
    let Ok(runtime) = crate::cycles_runtime() else {
        return Ok(());
    };
    let active_worker_var = ["BA_CORE_CYCLES_WORKER", "BA_CYCLES_WORKER", "BA_CCL_WORKER"]
        .into_iter()
        .find_map(|key| {
            std::env::var_os(key)
                .filter(|v| !v.is_empty())
                .map(|v| (key, v))
        });
    let target_worker_var = match active_worker_var {
        None => Some("BA_CYCLES_WORKER"),
        Some((key, val)) if ba_core::cycles_live::is_blood_worker_selector(&val) => Some(key),
        Some(_) => None,
    };
    let need_ocio = std::env::var_os("OCIO").is_none_or(|v| v.is_empty());
    // SAFETY: called once at single-threaded process startup before any worker thread exists.
    unsafe {
        if let Some(key) = target_worker_var {
            std::env::set_var(key, &runtime.worker);
        }
        if need_ocio {
            std::env::set_var("OCIO", &runtime.ocio_config);
        }
    }
    Ok(())
}

pub fn write_diag(
    root: &Path,
    session: &str,
    pid: u32,
    last_rss: u64,
    peak_rss: u64,
    clean_exit: bool,
) {
    let path = crate::daemon_diag_path(root, session);
    crate::write_daemon_diag(&path, pid, last_rss, peak_rss, clean_exit);
}

/// Exact lock-file record bytes expected by `ba_supervisor::liveness::unix::probe`.
pub fn life_lock_record(pid: u32) -> Vec<u8> {
    let started_at = now_secs();
    #[cfg(windows)]
    let record = {
        use windows_sys::Win32::Foundation::FILETIME;
        use windows_sys::Win32::System::Threading::{GetCurrentProcess, GetProcessTimes};
        let mut creation = FILETIME {
            dwLowDateTime: 0,
            dwHighDateTime: 0,
        };
        let mut exit = creation;
        let mut kernel = creation;
        let mut user = creation;
        // SAFETY: the current-process pseudo-handle is always valid and all four FILETIMEs are writable.
        let ok = unsafe {
            GetProcessTimes(
                GetCurrentProcess(),
                &mut creation,
                &mut exit,
                &mut kernel,
                &mut user,
            )
        };
        if ok != 0 {
            let created_at =
                (u64::from(creation.dwHighDateTime) << 32) | u64::from(creation.dwLowDateTime);
            json!({
                "pid": pid,
                "started_at": started_at,
                "process_created_at": created_at,
            })
        } else {
            json!({
                "pid": pid,
                "started_at": started_at,
            })
        }
    };
    #[cfg(not(windows))]
    let record = json!({
        "pid": pid,
        "started_at": started_at,
    });
    record.to_string().into_bytes()
}

pub fn perf_ring_config(root: &Path, session: &str) {
    ba_core::perf_ring::global().configure(ba_core::perf_ring::PerfRole::Daemon, root, session);
}

pub fn perf_ring_flush(trigger: u32) -> Result<Option<PathBuf>, String> {
    let trig = u8::try_from(trigger)
        .ok()
        .and_then(ba_core::perf_ring::FlushTrigger::from_u8)
        .ok_or_else(|| format!("unknown perf ring flush trigger {trigger}"))?;
    ba_core::perf_ring::global()
        .flush(trig)
        .map_err(|e| e.to_string())
}

pub fn tasks_job_ended(root: &Path, session: &str, job_id: &str, state: &str) -> Result<(), String> {
    if config::live_config().is_none_or(|(_, cfg)| cfg.tasks)
        && let Err(error) = ba_supervisor::tasks::Store::new(root).job_ended(session, job_id, state)
    {
        return Err(error.message);
    }
    Ok(())
}

pub fn set_engine_ready(ready: bool) {
    cmd_jobs::set_engine_ready(ready);
}

pub fn mark_work() {
    handlers::session::mark_work();
}

pub fn work_idle_ms() -> u64 {
    u64::try_from(handlers::session::idle_for().as_millis()).unwrap_or(u64::MAX)
}

pub fn cancel_render(stop_all: bool) {
    if stop_all {
        cmd_jobs::stop_all();
    } else {
        cmd_jobs::render_cancel_if_ready();
    }
}

pub fn render_worker() -> Result<(), String> {
    crate::renderer::serve()
}

/// Single isolated farm entrypoint. Shares zero mutable state with `EngineBox`.
pub fn farm_run(args: &[String]) -> Result<(), String> {
    #[cfg(feature = "farm")]
    {
        ba_core::perf_ring::global().configure(
            ba_core::perf_ring::PerfRole::Farm,
            ba_supervisor::resolve_runtime_root(None),
            "farm",
        );
        let res = crate::farm::entry_with_args(args).map_err(|e| format!("{e:#}"));
        let _ = std::io::Write::flush(&mut std::io::stdout());
        let _ = std::io::Write::flush(&mut std::io::stderr());
        let _ = ba_core::perf_ring::global().flush(ba_core::perf_ring::FlushTrigger::Shutdown);
        res
    }
    #[cfg(not(feature = "farm"))]
    {
        let _ = args;
        Err("farm feature is not enabled in this build".into())
    }
}

