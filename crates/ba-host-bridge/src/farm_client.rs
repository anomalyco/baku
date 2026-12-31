//! Thin local farm broker client for the pure-Blood host bridge.
//!
//! Implements `ba_commands::farm_abi::FarmClient` over the packed BFC1 protocol
//! and the legacy-compatible BFI1 remote-run helpers. It contains no farm
//! scheduler, lease, CAS, cloud-pool or trust logic; the broker and Blood host
//! own every decision. Zero JSON is written to any new wire.

use crate::actor_support::CloudPermit;
use crate::wire_min::transport::{self, Stream};
use ba_commands::engine_os;
use ba_commands::farm_abi::remote_run::{
    IPC_TAG_COMPLETE, IPC_TAG_HEARTBEAT, IPC_TAG_PUBLISHED, IPC_TAG_PULL_DONE, IPC_TAG_PULL_SCENE,
    IPC_TAG_REFUSED, IPC_TAG_REMOTE_RUN, IPC_TAG_REMOTE_RUN_DONE, IPC_TAG_RENDERED,
    IPC_TAG_SCENE_CHUNK, IPC_TAG_START_REMOTE, IPC_TAG_UPLOAD_READY, IPC_TAG_VERIFIED_FRAME,
    Reader, RemoteRunResult, RemoteRunSpec, RemoteScenePin, Writer,
    decode_device as decode_wire_device, encode_device, read_ipc_frame, write_ipc_frame,
};
use ba_commands::farm_abi::{
    Device, FarmClient, OfflineWorker, Outcome, Product, RenderLane, Roster, RunSpec, Unit, Worker,
    encode_run_spec_le,
    ext::{ExtCaps, ExtRequirement, ExtSource, InstalledExt},
};
use ba_commands::handlers::{jobs, session};
use ba_core::engine_abi::{CommandError, ErrorCode};
use serde::Deserialize;
use serde_json::{Map, Value, json};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::fs;
use std::io::{self, BufWriter, Read, Write};
use std::net::Shutdown;
use std::path::{Path, PathBuf};
use std::sync::mpsc;
use std::thread;
use std::time::{Duration, Instant};

const BFC1_MAGIC: &[u8; 4] = b"BFC1";
const BFC1_VERSION: u8 = 1;
const BFC1_MAX_BODY: usize = 33_554_432;
const INITIAL: Duration = Duration::from_secs(10);
const HEARTBEAT: Duration = Duration::from_secs(3);
const IDLE_TIMEOUT: Duration = Duration::from_secs(120);
const STREAM_CHUNK: usize = 256 * 1024;

const TAG_SESSION_CHECK: u8 = 1;
const TAG_PREFLIGHT_EXT: u8 = 2;
const TAG_ROSTER: u8 = 3;
const TAG_QUEUE_WORKER: u8 = 4;
const TAG_RELEASE_WAITER: u8 = 5;
const TAG_LOCAL_ONLY: u8 = 6;
const TAG_INELIGIBLE: u8 = 7;
const TAG_START: u8 = 10;
const TAG_START_REPLY: u8 = 11;
const TAG_RENDER: u8 = 12;
const TAG_PIXELS: u8 = 13;
const TAG_VERIFIED: u8 = 14;
const TAG_HEARTBEAT: u8 = 15;
const TAG_RENDERED: u8 = 16;
const TAG_COMPLETE: u8 = 17;
const TAG_CLIENT_PUBLISHED: u8 = 18;
const TAG_PUBLISHED_ACK: u8 = 19;
const TAG_CLIENT_HEARTBEAT: u8 = 20;
const TAG_RENDER_FAILED: u8 = 21;

const CLOUD_ONLY_REFUSED_PREFIX: &str = "cloud-only render refused: ";

// ---------------------------------------------------------------------------
// Public client installation
// ---------------------------------------------------------------------------

pub(crate) struct BloodFarmClient {
    root: PathBuf,
    session: String,
    scope: [u8; 32],
}

pub(crate) fn install(root: &Path, session: &str) -> Result<(), String> {
    engine_os::validate_session_id(session).map_err(|e| e.to_string())?;
    let scope = scope_for(root)?;
    ba_commands::render_plan::install(Some(Box::new(BloodFarmClient {
        root: root.to_path_buf(),
        session: session.to_owned(),
        scope,
    })));
    Ok(())
}

#[allow(dead_code)]
pub(crate) fn uninstall() {
    ba_commands::render_plan::install(None);
}

pub(crate) fn scope_for(root: &Path) -> Result<[u8; 32], String> {
    if !root.is_absolute() {
        return Err(format!(
            "farm runtime root {} is not absolute",
            root.display()
        ));
    }
    let state_parent = ba_core::engine_abi::platform::state_dir();
    let state = state_parent.join("farm");
    if !state_parent.is_absolute() {
        return Err(format!(
            "farm state root {} is not absolute",
            state_parent.display()
        ));
    }
    if state_parent.is_symlink() || state.is_symlink() {
        return Err(format!(
            "farm state directory {} must not be a symbolic link",
            state.display()
        ));
    }
    let config = ba_core::engine_abi::platform::config_dir();
    if !config.is_absolute() || config == std::env::temp_dir().join("baku") || config.is_symlink() {
        return Err(format!(
            "farm configuration base {} must be a private, non-symlink local directory",
            config.display()
        ));
    }
    let config_path = ba_commands::handlers::config::config_path();
    let config_file = if config_path.is_absolute() {
        config_path
    } else {
        std::path::absolute(&config_path)
            .map_err(|e| format!("cannot resolve config path {}: {e}", config_path.display()))?
    };
    let mut domain = b"baku/farm/names/1".to_vec();
    for path in [&state, root, &config, &config_file] {
        domain.push(0);
        #[cfg(windows)]
        {
            let norm: PathBuf = path.components().collect();
            domain.extend_from_slice(norm.as_os_str().as_encoded_bytes());
        }
        #[cfg(not(windows))]
        domain.extend_from_slice(path.as_os_str().as_encoded_bytes());
    }
    let digest = Sha256::digest(&domain);
    Ok(digest.into())
}

// ---------------------------------------------------------------------------
// Error helper types
// ---------------------------------------------------------------------------

#[derive(Debug)]
struct IoFail {
    message: String,
    disconnected: bool,
}

impl IoFail {
    fn protocol(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
            disconnected: false,
        }
    }

    fn closed(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
            disconnected: true,
        }
    }

    fn from_io(context: &str, error: io::Error) -> Self {
        use io::ErrorKind;
        let disconnected = error.raw_os_error() == Some(22)
            || matches!(
                error.kind(),
                ErrorKind::UnexpectedEof
                    | ErrorKind::ConnectionReset
                    | ErrorKind::BrokenPipe
                    | ErrorKind::ConnectionAborted
                    | ErrorKind::ConnectionRefused
                    | ErrorKind::NotConnected
                    | ErrorKind::NotFound
                    | ErrorKind::TimedOut
            );
        Self {
            message: format!("{context}: {error}"),
            disconnected,
        }
    }
}

impl std::fmt::Display for IoFail {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.message)
    }
}

enum ConnErr {
    Unreachable(io::Error),
    Handshake(String),
}

impl std::fmt::Display for ConnErr {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Unreachable(error) => write!(f, "{error}"),
            Self::Handshake(message) => f.write_str(message),
        }
    }
}

fn failed(error: impl std::fmt::Display) -> CommandError {
    if jobs::is_cancelled() {
        CommandError::new(ErrorCode::JobCancelled, "Render cancelled")
    } else {
        CommandError::new(
            ErrorCode::BlenderError,
            format!("Render broker lost the run before publication: {error}"),
        )
        .with_hint("Check ba status and retry the render.")
    }
}

fn broker_failed(error: &IoFail) -> CommandError {
    let err = failed(error);
    if error.disconnected && err.code != ErrorCode::JobCancelled {
        err.with_details(json!({"reason": "broker_offline"}))
    } else {
        err
    }
}

fn broker_failed_owned(error: IoFail) -> CommandError {
    broker_failed(&error)
}

fn cloud_only_refusal(reason: &str, detail: &str, hint: Option<&str>) -> Value {
    let message = if detail.starts_with(CLOUD_ONLY_REFUSED_PREFIX) {
        detail.to_owned()
    } else {
        format!("{CLOUD_ONLY_REFUSED_PREFIX}{detail}")
    };
    let mut obj = Map::new();
    obj.insert("reason".into(), Value::String(reason.to_owned()));
    obj.insert("detail".into(), Value::String(message));
    if let Some(hint) = hint {
        obj.insert("hint".into(), Value::String(hint.to_owned()));
    }
    Value::Object(obj)
}

fn refused(detail: Value) -> CommandError {
    let is_missing_ext = detail.get("reason").and_then(Value::as_str) == Some("missing_extension");
    let is_cloud_only = detail
        .get("detail")
        .and_then(Value::as_str)
        .is_some_and(|msg| msg.starts_with(CLOUD_ONLY_REFUSED_PREFIX));
    if (is_missing_ext || is_cloud_only)
        && let Some(msg) = detail.get("detail").and_then(Value::as_str)
    {
        let mut err = CommandError::new(ErrorCode::InvalidState, msg.to_owned());
        if let Some(hint) = detail.get("hint").and_then(Value::as_str) {
            err = err.with_hint(hint.to_owned());
        }
        return err.with_details(detail);
    }
    let reason = detail
        .get("reason")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty());
    let extra = detail
        .get("detail")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty());
    let error = match (reason, extra) {
        (Some(r), Some(d)) => failed(format!("worker refused ({r}): {d}")),
        (Some(r), None) => failed(format!("worker refused: {r}")),
        (None, Some(d)) => failed(format!("worker refused: {d}")),
        (None, None) => failed("worker refused"),
    };
    error.with_details(detail)
}

fn publication_failed(error: impl std::fmt::Display) -> CommandError {
    if jobs::is_cancelled() {
        CommandError::new(ErrorCode::JobCancelled, "Render cancelled")
    } else {
        CommandError::new(
            ErrorCode::BlenderError,
            format!(
                "Render output was published but the farm broker did not confirm completion: {error}"
            ),
        )
        .with_hint("Check ba status before retrying; the verified files are already published.")
    }
}

fn complete_outcome(other: Option<Device>, refusal: Option<Value>) -> Outcome {
    if let Some(detail) = refusal {
        Outcome::HomeOnly(detail)
    } else {
        other.map_or(Outcome::Complete, Outcome::Mixed)
    }
}

fn refusal_json(
    reason: String,
    detail: String,
    hint: String,
    worker: String,
    error_code: String,
) -> Value {
    let mut obj = Map::new();
    obj.insert(
        "reason".into(),
        Value::String(if reason.is_empty() {
            "home_finished_before_delegation".to_owned()
        } else {
            reason
        }),
    );
    obj.insert("detail".into(), Value::String(detail));
    if !hint.is_empty() {
        obj.insert("hint".into(), Value::String(hint));
    }
    if !worker.is_empty() {
        obj.insert("worker".into(), Value::String(worker));
    }
    if !error_code.is_empty() {
        obj.insert("error_code".into(), Value::String(error_code));
    }
    Value::Object(obj)
}

fn read_refusal_fields(r: &mut Reader<'_>) -> Result<Value, String> {
    let reason = r.str()?;
    let detail = r.str()?;
    let hint = r.str()?;
    let worker = r.str()?;
    let error_code = r.str()?;
    let has_capacity = r.bool()?;
    let mut val = refusal_json(reason, detail, hint, worker, error_code);
    if has_capacity {
        let required = r.u64()?;
        let available = r.u64()?;
        if let Some(obj) = val.as_object_mut() {
            obj.insert("required_bytes".into(), Value::from(required));
            obj.insert("available_bytes".into(), Value::from(available));
        }
    }
    Ok(val)
}

fn static_reason(reason: &str) -> &'static str {
    match reason {
        "session_not_granted" => "session_not_granted",
        "broker_offline" => "broker_offline",
        "broker_unavailable" => "broker_unavailable",
        "stale_broker" => "stale_broker",
        "worker_offline" => "worker_offline",
        "no_compatible_worker" => "no_compatible_worker",
        "no_sandbox" => "no_sandbox",
        "worker_busy" => "worker_busy",
        "local_priority" => "local_priority",
        _ => "broker_unavailable",
    }
}

// ---------------------------------------------------------------------------
// Local socket connection and BFC1 framing
// ---------------------------------------------------------------------------

fn cap_path(path: &Path) -> PathBuf {
    let mut p = path.as_os_str().to_owned();
    p.push(".cap");
    p.into()
}

fn check_owner(stream: &Stream) -> Result<(), String> {
    #[cfg(target_os = "linux")]
    {
        use std::os::fd::AsRawFd;
        let mut cred = std::mem::MaybeUninit::<libc::ucred>::uninit();
        let mut size = std::mem::size_of::<libc::ucred>() as libc::socklen_t;
        // SAFETY: the socket stays open and cred has exactly the reported capacity.
        let rc = unsafe {
            libc::getsockopt(
                stream.as_raw_fd(),
                libc::SOL_SOCKET,
                libc::SO_PEERCRED,
                cred.as_mut_ptr().cast(),
                &mut size,
            )
        };
        if rc != 0 || size as usize != std::mem::size_of::<libc::ucred>() {
            return Err("missing peer identity".into());
        }
        // SAFETY: SO_PEERCRED returned a complete ucred.
        if unsafe { cred.assume_init() }.uid != engine_os::effective_uid() {
            return Err("wrong peer".into());
        }
    }
    #[cfg(target_os = "macos")]
    {
        use std::os::fd::AsRawFd;
        let (mut uid, mut gid) = (0, 0);
        // SAFETY: both output pointers are valid for the call.
        if unsafe { libc::getpeereid(stream.as_raw_fd(), &mut uid, &mut gid) } != 0
            || uid != engine_os::effective_uid()
        {
            return Err("wrong peer".into());
        }
    }
    stream
        .set_read_timeout(Some(INITIAL))
        .map_err(|e| e.to_string())?;
    stream
        .set_write_timeout(Some(INITIAL))
        .map_err(|e| e.to_string())?;
    Ok(())
}

fn connect_to(path: &Path) -> Result<Stream, ConnErr> {
    let mut stream = transport::connect(path).map_err(ConnErr::Unreachable)?;
    check_owner(&stream).map_err(ConnErr::Handshake)?;
    let cap = fs::read(cap_path(path))
        .map_err(|e| ConnErr::Handshake(format!("reading broker capability: {e}")))?;
    if cap.len() != 32 {
        return Err(ConnErr::Handshake("invalid broker capability".into()));
    }
    stream
        .write_all(&cap)
        .map_err(|e| ConnErr::Handshake(format!("writing broker capability: {e}")))?;
    Ok(stream)
}

fn write_bfc1(stream: &mut Stream, tag: u8, body: &[u8]) -> Result<(), IoFail> {
    if body.len() > BFC1_MAX_BODY {
        return Err(IoFail::protocol(format!(
            "farm broker frame body of {} bytes exceeds the {} byte limit",
            body.len(),
            BFC1_MAX_BODY
        )));
    }
    let len = u32::try_from(body.len())
        .map_err(|_| IoFail::protocol("farm broker frame length overflow"))?;
    let mut hdr = [0u8; 14];
    hdr[..4].copy_from_slice(BFC1_MAGIC);
    hdr[4] = BFC1_VERSION;
    hdr[5] = tag;
    hdr[6..10].copy_from_slice(&1u32.to_le_bytes());
    hdr[10..14].copy_from_slice(&len.to_le_bytes());
    stream
        .write_all(&hdr)
        .map_err(|e| IoFail::from_io("writing farm broker frame header", e))?;
    stream
        .write_all(body)
        .map_err(|e| IoFail::from_io("writing farm broker frame body", e))
}

fn read_bfc1(stream: &mut Stream) -> Result<(u8, Vec<u8>), IoFail> {
    let mut hdr = [0u8; 14];
    stream
        .read_exact(&mut hdr)
        .map_err(|e| IoFail::from_io("reading farm broker frame header", e))?;
    if &hdr[..4] != BFC1_MAGIC.as_slice() {
        return Err(IoFail::protocol("invalid farm broker frame magic"));
    }
    if hdr[4] != BFC1_VERSION {
        return Err(IoFail::protocol(format!(
            "unsupported farm broker frame version {}",
            hdr[4]
        )));
    }
    let tag = hdr[5];
    let len = u32::from_le_bytes(hdr[10..14].try_into().unwrap()) as usize;
    if len > BFC1_MAX_BODY {
        return Err(IoFail::protocol(format!(
            "farm broker frame body length {len} exceeds the limit"
        )));
    }
    let mut body = vec![0u8; len];
    if len > 0 {
        stream
            .read_exact(&mut body)
            .map_err(|e| IoFail::from_io("reading farm broker frame body", e))?;
    }
    Ok((tag, body))
}

fn call_bfc1(stream: &mut Stream, tag: u8, body: &[u8]) -> Result<(u8, Vec<u8>), IoFail> {
    write_bfc1(stream, tag, body)?;
    loop {
        let (reply_tag, reply_body) = read_bfc1(stream)?;
        if reply_tag == TAG_HEARTBEAT {
            session::mark_work();
            continue;
        }
        return Ok((reply_tag, reply_body));
    }
}

fn read_reply_with_liveness(
    stream: &mut Stream,
    idle_timeout: Duration,
) -> Result<(u8, Vec<u8>), IoFail> {
    loop {
        stream
            .set_read_timeout(Some(idle_timeout))
            .map_err(|e| IoFail::from_io("setting farm broker read timeout", e))?;
        let (tag, body) = read_bfc1(stream)?;
        if tag == TAG_HEARTBEAT {
            session::mark_work();
            if jobs::is_cancelled() {
                return Err(IoFail::protocol("cancelled"));
            }
            continue;
        }
        session::mark_work();
        return Ok((tag, body));
    }
}

fn conn_io(err: ConnErr) -> IoFail {
    match err {
        ConnErr::Unreachable(error) => IoFail {
            disconnected: true,
            message: error.to_string(),
        },
        ConnErr::Handshake(message) => IoFail::closed(message),
    }
}

fn session_check_on(
    stream: &mut Stream,
    scope: &[u8; 32],
    session_name: &str,
) -> Result<Option<[u8; 16]>, IoFail> {
    let body = (|| -> Result<Vec<u8>, String> {
        let mut w = Writer::new();
        w.raw(scope);
        w.str(session_name)?;
        Ok(w.0)
    })()
    .map_err(IoFail::protocol)?;
    let (tag, reply) = call_bfc1(stream, TAG_SESSION_CHECK, &body)?;
    if tag != TAG_SESSION_CHECK {
        return Err(IoFail::protocol(format!(
            "unexpected session check reply tag {tag}"
        )));
    }
    let mut r = Reader::new(&reply);
    let granted = r.u8().map_err(IoFail::protocol)?;
    let result = match granted {
        0 => None,
        1 => Some(r.array::<16>().map_err(IoFail::protocol)?),
        other => {
            return Err(IoFail::protocol(format!(
                "invalid session check granted flag {other}"
            )));
        }
    };
    r.finish().map_err(IoFail::protocol)?;
    Ok(result)
}

enum CheckErr {
    Connect(ConnErr),
    Io(IoFail),
}

fn session_check_socket(
    socket: &Path,
    scope: &[u8; 32],
    session_name: &str,
) -> Result<Option<[u8; 16]>, CheckErr> {
    let mut stream = connect_to(socket).map_err(CheckErr::Connect)?;
    session_check_on(&mut stream, scope, session_name).map_err(CheckErr::Io)
}

fn session_check_conn(
    socket: &Path,
    scope: &[u8; 32],
    session_name: &str,
) -> Result<Option<[u8; 16]>, IoFail> {
    match session_check_socket(socket, scope, session_name) {
        Ok(value) => Ok(value),
        Err(CheckErr::Connect(err)) => Err(conn_io(err)),
        Err(CheckErr::Io(err)) => Err(err),
    }
}

// ---------------------------------------------------------------------------
// Offline sessions.json grant fallback (read-only)
// ---------------------------------------------------------------------------

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct SessionBinding {
    nonce: [u8; 16],
    #[allow(dead_code)]
    documents: BTreeMap<String, [u8; 16]>,
}

const MAX_STATE_BYTES: usize = 256 * 1024;

fn hex_lower(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &byte in bytes {
        out.push(char::from(HEX[usize::from(byte >> 4)]));
        out.push(char::from(HEX[usize::from(byte & 0x0f)]));
    }
    out
}

fn offline_lookup_generation(scope: &[u8; 32], session_name: &str) -> Option<[u8; 16]> {
    let state_parent = ba_core::engine_abi::platform::state_dir();
    let names_dir = state_parent
        .join("farm")
        .join(format!("names-{}", hex_lower(scope)));
    if names_dir.is_symlink() {
        return None;
    }
    let path = names_dir.join("sessions.json");
    let meta = fs::symlink_metadata(&path).ok()?;
    if !meta.file_type().is_file() || meta.file_type().is_symlink() {
        return None;
    }
    let bytes = fs::read(&path).ok()?;
    if bytes.len() > MAX_STATE_BYTES {
        return None;
    }
    let index = serde_json::from_slice::<BTreeMap<String, SessionBinding>>(&bytes).ok()?;
    let binding = index.get(session_name)?;
    let mut hasher = Sha256::new();
    hasher.update(scope);
    hasher.update(binding.nonce);
    hasher.update(session_name.as_bytes());
    let digest = hasher.finalize();
    let mut out = [0u8; 16];
    out.copy_from_slice(&digest[..16]);
    Some(out)
}

fn offline_granted(scope: &[u8; 32], session_name: &str) -> bool {
    offline_lookup_generation(scope, session_name).is_some()
}

// ---------------------------------------------------------------------------
// Roster and extension wire codecs
// ---------------------------------------------------------------------------

fn decode_roster(bytes: &[u8]) -> Result<Roster, String> {
    let mut r = Reader::new(bytes);
    let worker_count = r.count(1)?;
    let mut workers = Vec::with_capacity(worker_count);
    for _ in 0..worker_count {
        let id = r.str()?;
        let hostname = r.str()?;
        let label = r.str()?;
        let state = r.str()?;
        let device = decode_wire_device(r.u8()?)?;
        let target = r.str()?;
        let has_blood = r.bool()?;
        let ext_count = r.count(1)?;
        let mut extensions = Vec::with_capacity(ext_count);
        for _ in 0..ext_count {
            let id = r.str()?;
            let version = r.str()?;
            let blake3 = r.array::<32>()?;
            extensions.push(InstalledExt {
                id,
                version,
                blake3,
            });
        }
        workers.push(Worker {
            id,
            hostname,
            label,
            state,
            device,
            target,
            has_blood,
            extensions,
        });
    }
    let alias_count = r.count(1)?;
    let mut aliases = BTreeMap::new();
    for _ in 0..alias_count {
        let name = r.str()?;
        let id = r.str()?;
        aliases.insert(name, id);
    }
    let offline_count = r.count(1)?;
    let mut offline = Vec::with_capacity(offline_count);
    for _ in 0..offline_count {
        offline.push(OfflineWorker {
            id: r.str()?,
            hostname: r.str()?,
            label: r.str()?,
        });
    }
    r.finish()?;
    Ok(Roster {
        workers,
        aliases,
        offline,
    })
}

fn write_opt_id(w: &mut Writer, id: Option<&[u8; 16]>) {
    match id {
        Some(id) => {
            w.bool(true);
            w.raw(id);
        }
        None => w.bool(false),
    }
}

fn write_ext_requirement(w: &mut Writer, req: &ExtRequirement) -> Result<(), String> {
    w.str(&req.id)?;
    w.u32(u32::try_from(req.eval_ids.len()).map_err(|_| "too many eval ids")?);
    for eval_id in &req.eval_ids {
        w.str(eval_id)?;
    }
    match &req.provenance {
        Some(provenance) => {
            w.bool(true);
            let encoded =
                ba_commands::farm_abi::ext::encode_provenance(std::slice::from_ref(provenance));
            w.bytes(&encoded)?;
        }
        None => w.bool(false),
    }
    Ok(())
}

fn write_ext_source(w: &mut Writer, source: &ExtSource) -> Result<(), String> {
    w.str(&source.id)?;
    w.str(&source.source)?;
    match &source.target {
        Some(target) => {
            w.bool(true);
            w.str(target)?;
        }
        None => w.bool(false),
    }
    Ok(())
}

fn preflight_body(
    scope: &[u8; 32],
    session_name: &str,
    required: &[ExtRequirement],
    sources: &[ExtSource],
    targets: &[ExtCaps],
) -> Result<Vec<u8>, String> {
    let mut w = Writer::new();
    w.raw(scope);
    w.str(session_name)?;
    w.u32(u32::try_from(required.len()).map_err(|_| "too many requirements")?);
    for req in required {
        write_ext_requirement(&mut w, req)?;
    }
    w.u32(u32::try_from(sources.len()).map_err(|_| "too many sources")?);
    for source in sources {
        write_ext_source(&mut w, source)?;
    }
    w.u32(u32::try_from(targets.len()).map_err(|_| "too many targets")?);
    for caps in targets {
        let encoded = caps.encode_le();
        w.bytes(&encoded)?;
    }
    Ok(w.0)
}

#[allow(clippy::too_many_arguments)]
fn start_body(
    scope: &[u8; 32],
    session_name: &str,
    generation: Option<&[u8; 16]>,
    permit: Option<&str>,
    waiter: Option<&[u8; 16]>,
    spec: &RunSpec,
    scene_label: Option<&str>,
    scene_len: u64,
) -> Result<Vec<u8>, String> {
    let mut w = Writer::new();
    w.raw(scope);
    w.str(session_name)?;
    write_opt_id(&mut w, generation);
    match permit {
        Some(p) => {
            w.bool(true);
            w.str(p)?;
        }
        None => w.bool(false),
    }
    write_opt_id(&mut w, waiter);
    match &spec.worker {
        Some(v) => {
            w.bool(true);
            w.str(v)?;
        }
        None => w.bool(false),
    }
    match &spec.job {
        Some(v) => {
            w.bool(true);
            w.str(v)?;
        }
        None => w.bool(false),
    }
    w.u8(match spec.calibration {
        ba_commands::farm_abi::Calibration::Default => 0,
        ba_commands::farm_abi::Calibration::Strict => 1,
        ba_commands::farm_abi::Calibration::Off => 2,
    });
    w.u8(match spec.recipe.product {
        Product::Sequence => 0,
        Product::Tile => 1,
    });
    w.u8(encode_device(spec.recipe.device));
    w.u32(spec.recipe.width);
    w.u32(spec.recipe.height);
    w.u32(spec.recipe.percentage);
    w.u32(spec.recipe.samples);
    w.u32(u32::try_from(spec.frames.len()).map_err(|_| "too many frames")?);
    for frame in &spec.frames {
        w.i32(*frame);
    }
    w.u32(spec.chunk_size);
    match scene_label {
        Some(label) => {
            w.bool(true);
            w.str(label)?;
        }
        None => w.bool(false),
    }
    w.u32(
        u32::try_from(spec.extensions.required.len())
            .map_err(|_| "too many required extensions")?,
    );
    for req in &spec.extensions.required {
        write_ext_requirement(&mut w, req)?;
    }
    w.u32(u32::try_from(spec.extensions.sources.len()).map_err(|_| "too many ext sources")?);
    for source in &spec.extensions.sources {
        write_ext_source(&mut w, source)?;
    }
    w.bool(spec.extensions.bake_actors);
    w.u64(scene_len);
    Ok(w.0)
}

enum StartReply {
    Upload([u8; 16]),
    Local(String),
    Refused(Value),
    DiskFull(u64, u64),
}

fn decode_start_reply(body: &[u8]) -> Result<StartReply, String> {
    let mut r = Reader::new(body);
    let kind = r.u8()?;
    let reply = match kind {
        0 => StartReply::Upload(r.array::<16>()?),
        1 => StartReply::Local(r.str()?),
        2 => StartReply::Refused(read_refusal_fields(&mut r)?),
        3 => StartReply::DiskFull(r.u64()?, r.u64()?),
        other => return Err(format!("unknown START_REPLY kind {other}")),
    };
    r.finish()?;
    Ok(reply)
}

fn decode_outcome(body: &[u8]) -> Result<(Option<Device>, Option<Value>), String> {
    let mut r = Reader::new(body);
    let dev = if r.bool()? {
        Some(decode_wire_device(r.u8()?)?)
    } else {
        None
    };
    let refusal = if r.bool()? {
        Some(read_refusal_fields(&mut r)?)
    } else {
        None
    };
    r.finish()?;
    Ok((dev, refusal))
}

fn decode_published_ack(body: &[u8]) -> Result<Option<Value>, String> {
    let mut r = Reader::new(body);
    let has_refusal = r.bool()?;
    let refusal = if has_refusal {
        Some(read_refusal_fields(&mut r)?)
    } else {
        None
    };
    r.finish()?;
    Ok(refusal)
}

fn parse_unit(r: &mut Reader<'_>) -> Result<Unit, String> {
    Ok(Unit {
        ordinal: r.u32()?,
        frame: r.i32()?,
        recipe_index: r.u32()?,
    })
}

fn write_unit(w: &mut Writer, unit: Unit) {
    w.u32(unit.ordinal);
    w.i32(unit.frame);
    w.u32(unit.recipe_index);
}

fn timestamp_us() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .as_micros() as u64
}

fn cloud_sequence(spec: &RunSpec) -> bool {
    spec.recipe.product == Product::Sequence && spec.worker.is_none() && spec.job.is_none()
}

fn local_static_reason(reason: &str) -> &'static str {
    if reason.is_empty() {
        "no_compatible_worker"
    } else {
        static_reason(reason)
    }
}

// ---------------------------------------------------------------------------
// FarmClient implementation
// ---------------------------------------------------------------------------

const MAX_SOCKET_PATH_BYTES: usize = if cfg!(windows) { 107 } else { 100 };

fn private_socket_path(root: &Path, kind: &str) -> PathBuf {
    let plain = root.join("farm").join(format!("{kind}.sock"));
    if plain.as_os_str().as_encoded_bytes().len() <= MAX_SOCKET_PATH_BYTES {
        return plain;
    }
    let mut key = Vec::new();
    key.extend_from_slice(root.as_os_str().as_encoded_bytes());
    key.push(0);
    key.extend_from_slice(kind.as_bytes());
    let hash = key.iter().fold(0xcbf2_9ce4_8422_2325u64, |hash, byte| {
        (hash ^ u64::from(*byte)).wrapping_mul(0x0000_0100_0000_01b3)
    });
    root.join("s").join(format!("f{hash:016x}.sock"))
}

fn session_path(root: &Path) -> PathBuf {
    private_socket_path(root, "s")
}

fn cloud_forward_path(root: &Path) -> PathBuf {
    private_socket_path(root, "cf")
}

impl BloodFarmClient {
    fn session_socket(&self) -> PathBuf {
        session_path(&self.root)
    }

    fn forward_socket(&self) -> PathBuf {
        cloud_forward_path(&self.root)
    }

    fn ineligible_inner(&self, session_name: &str, product: Product) -> Option<&'static str> {
        if product == Product::Sequence && CloudPermit::current().is_some() {
            return None;
        }
        let socket = self.session_socket();
        let granted = match session_check_socket(&socket, &self.scope, session_name) {
            Ok(granted) => granted,
            Err(CheckErr::Connect(ConnErr::Unreachable(_))) => {
                return Some(if offline_granted(&self.scope, session_name) {
                    "broker_offline"
                } else {
                    "session_not_granted"
                });
            }
            Err(CheckErr::Connect(ConnErr::Handshake(_))) => return Some("broker_unavailable"),
            Err(CheckErr::Io(error)) => {
                return Some(if error.disconnected {
                    "broker_offline"
                } else {
                    "broker_unavailable"
                });
            }
        };
        if granted.is_none() {
            return Some("session_not_granted");
        }
        let mut stream = match connect_to(&socket) {
            Ok(stream) => stream,
            Err(ConnErr::Unreachable(_)) => return Some("broker_offline"),
            Err(ConnErr::Handshake(_)) => return Some("broker_unavailable"),
        };
        let body = (|| -> Result<Vec<u8>, String> {
            let mut w = Writer::new();
            w.raw(&self.scope);
            w.str(session_name)?;
            w.u8(match product {
                Product::Sequence => 0,
                Product::Tile => 1,
            });
            Ok(w.0)
        })()
        .ok()?;
        let (tag, reply) = match call_bfc1(&mut stream, TAG_INELIGIBLE, &body) {
            Ok(v) => v,
            Err(error) => {
                return Some(if error.disconnected {
                    "broker_offline"
                } else {
                    "broker_unavailable"
                });
            }
        };
        if tag != TAG_INELIGIBLE {
            return Some("broker_unavailable");
        }
        let mut r = Reader::new(&reply);
        let Ok(ok) = r.u8() else {
            return Some("broker_unavailable");
        };
        if ok == 1 {
            if r.finish().is_err() {
                return Some("broker_unavailable");
            }
            return None;
        }
        if ok != 0 {
            return Some("broker_unavailable");
        }
        let Ok(reason) = r.str() else {
            return Some("broker_unavailable");
        };
        if r.finish().is_err() {
            return Some("broker_unavailable");
        }
        if reason.is_empty() {
            None
        } else {
            Some(static_reason(&reason))
        }
    }

    fn roster_inner(&self, waiter: Option<[u8; 16]>) -> Result<Roster, &'static str> {
        let socket = self.session_socket();
        match session_check_socket(&socket, &self.scope, &self.session) {
            Ok(Some(_)) => {}
            Ok(None) => return Err("session_not_granted"),
            Err(CheckErr::Connect(ConnErr::Unreachable(_))) => {
                return Err(if offline_granted(&self.scope, &self.session) {
                    "broker_offline"
                } else {
                    "session_not_granted"
                });
            }
            Err(CheckErr::Connect(ConnErr::Handshake(_))) => return Err("broker_offline"),
            Err(CheckErr::Io(error)) => {
                return Err(if error.disconnected {
                    "broker_offline"
                } else {
                    "broker_unavailable"
                });
            }
        }
        let mut stream = match connect_to(&socket) {
            Ok(stream) => stream,
            Err(_) => return Err("broker_offline"),
        };
        let body = (|| -> Result<Vec<u8>, String> {
            let mut w = Writer::new();
            w.raw(&self.scope);
            w.str(&self.session)?;
            write_opt_id(&mut w, waiter.as_ref());
            Ok(w.0)
        })()
        .map_err(|_| "broker_unavailable")?;
        let (tag, reply) = call_bfc1(&mut stream, TAG_ROSTER, &body).map_err(|e| {
            if e.disconnected {
                "broker_offline"
            } else {
                "broker_unavailable"
            }
        })?;
        if tag != TAG_ROSTER {
            return Err("broker_unavailable");
        }
        let mut r = Reader::new(&reply);
        let ok = r.u8().map_err(|_| "broker_unavailable")?;
        match ok {
            1 => {
                let packed = r.bytes().map_err(|_| "broker_unavailable")?;
                r.finish().map_err(|_| "broker_unavailable")?;
                decode_roster(&packed).map_err(|_| "broker_unavailable")
            }
            0 => {
                let reason = r.str().map_err(|_| "broker_unavailable")?;
                r.finish().map_err(|_| "broker_unavailable")?;
                Err(static_reason(&reason))
            }
            _ => Err("broker_unavailable"),
        }
    }

    fn preflight_inner(
        &self,
        required: &[ExtRequirement],
        sources: &[ExtSource],
        targets: &[ExtCaps],
    ) -> Result<(), CommandError> {
        let permit = CloudPermit::current();
        let is_forward = permit.as_ref().is_some_and(CloudPermit::is_forward);
        let socket = if is_forward {
            self.forward_socket()
        } else {
            self.session_socket()
        };
        if permit.is_none() {
            match session_check_socket(&self.session_socket(), &self.scope, &self.session) {
                Ok(Some(_)) => {}
                Ok(None) => {
                    return Err(CommandError::new(
                        ErrorCode::InvalidState,
                        "session_not_granted",
                    ));
                }
                Err(CheckErr::Connect(error)) => {
                    return Err(CommandError::new(
                        ErrorCode::InvalidState,
                        format!("farm broker is unavailable: {error}"),
                    )
                    .with_hint("Start the farm broker (check `ba status`) and retry."));
                }
                Err(CheckErr::Io(error)) => {
                    return Err(CommandError::new(
                        ErrorCode::InvalidState,
                        format!("farm broker is unavailable: {error}"),
                    )
                    .with_hint("Start the farm broker (check `ba status`) and retry."));
                }
            }
        }
        let mut stream = connect_to(&socket).map_err(|e| {
            CommandError::new(
                ErrorCode::InvalidState,
                format!("farm broker is unavailable: {e}"),
            )
            .with_hint("Start the farm broker (check `ba status`) and retry.")
        })?;
        let body = preflight_body(&self.scope, &self.session, required, sources, targets)
            .map_err(|e| CommandError::new(ErrorCode::InvalidState, e))?;
        let (tag, reply) = call_bfc1(&mut stream, TAG_PREFLIGHT_EXT, &body).map_err(|e| {
            CommandError::new(
                ErrorCode::InvalidState,
                format!("farm broker is unavailable: {e}"),
            )
            .with_hint("Start the farm broker (check `ba status`) and retry.")
        })?;
        if tag != TAG_PREFLIGHT_EXT {
            return Err(CommandError::new(
                ErrorCode::InvalidState,
                format!("unexpected extension preflight reply tag {tag}"),
            ));
        }
        let mut r = Reader::new(&reply);
        let ok = r.u8().map_err(|e| {
            CommandError::new(
                ErrorCode::InvalidState,
                format!("bad extension preflight reply: {e}"),
            )
        })?;
        if ok == 1 {
            r.finish().map_err(|e| {
                CommandError::new(
                    ErrorCode::InvalidState,
                    format!("bad extension preflight reply: {e}"),
                )
            })?;
            return Ok(());
        }
        if ok != 0 {
            return Err(CommandError::new(
                ErrorCode::InvalidState,
                format!("invalid extension preflight ok flag {ok}"),
            ));
        }
        type MissingEntries = Vec<(String, String, String)>;
        let parse = (|| -> Result<(String, String, MissingEntries), String> {
            let message = r.str()?;
            let hint = r.str()?;
            let missing = r.count(1)?;
            let mut entries = Vec::with_capacity(missing);
            for _ in 0..missing {
                entries.push((r.str()?, r.str()?, r.str()?));
            }
            r.finish()?;
            Ok((message, hint, entries))
        })();
        let (mut detail, hint, entries) = parse.map_err(|e| {
            CommandError::new(
                ErrorCode::InvalidState,
                format!("bad extension preflight reply: {e}"),
            )
        })?;
        for (index, (id, target, tried)) in entries.iter().enumerate() {
            if index == 0 {
                detail = format!("{detail}: missing ext {id} for {target} (tried {tried})");
            } else {
                detail = format!("{detail}, missing ext {id} for {target} (tried {tried})");
            }
        }
        let hint = if hint.is_empty() {
            "Install or provide the required extension bundle, then retry.".to_owned()
        } else {
            hint
        };
        Err(CommandError::new(ErrorCode::InvalidState, detail.clone())
            .with_hint(hint)
            .with_details(json!({"reason": "missing_extension", "detail": detail})))
    }

    fn run_inner(
        &self,
        spec: &RunSpec,
        scene: &[u8],
        lane: &mut dyn RenderLane,
        waiter: Option<[u8; 16]>,
    ) -> Result<Outcome, CommandError> {
        let direct = spec.worker.is_some();
        let mut spec = spec.clone();
        spec.session.clone_from(&self.session);
        if spec.job.as_deref() == Some("render") {
            spec.job = None;
        }
        let current_permit = CloudPermit::current();
        let requested_skip_home = current_permit.as_ref().is_some_and(CloudPermit::skip_home);
        let permit = if cloud_sequence(&spec) {
            current_permit
        } else {
            None
        };
        let generation: Option<[u8; 16]> = if let Some(permit) = permit.as_ref() {
            if permit.is_forward() || permit.skip_home() {
                None
            } else {
                match session_check_socket(&self.session_socket(), &self.scope, &self.session) {
                    Ok(Some(generation)) => Some(generation),
                    Ok(None) => None,
                    Err(_) => offline_lookup_generation(&self.scope, &self.session),
                }
            }
        } else {
            match session_check_socket(&self.session_socket(), &self.scope, &self.session) {
                Ok(Some(generation)) => Some(generation),
                Ok(None) => {
                    return self.admission_failure(
                        "session not granted",
                        requested_skip_home,
                        direct,
                    );
                }
                Err(CheckErr::Connect(ConnErr::Unreachable(_))) => {
                    match offline_lookup_generation(&self.scope, &self.session) {
                        Some(generation) => Some(generation),
                        None => {
                            return self.admission_failure(
                                "session not granted",
                                requested_skip_home,
                                direct,
                            );
                        }
                    }
                }
                Err(CheckErr::Connect(ConnErr::Handshake(error))) => {
                    return self.admission_failure(&error, requested_skip_home, direct);
                }
                Err(CheckErr::Io(error)) => {
                    if error.disconnected
                        && let Some(generation) =
                            offline_lookup_generation(&self.scope, &self.session)
                    {
                        Some(generation)
                    } else {
                        return self.admission_failure(
                            &error.to_string(),
                            requested_skip_home,
                            direct,
                        );
                    }
                }
            }
        };
        let skip_home = requested_skip_home || permit.as_ref().is_some_and(CloudPermit::skip_home);
        let is_forward = permit.as_ref().is_some_and(CloudPermit::is_forward);
        let socket_path = if is_forward {
            self.forward_socket()
        } else {
            self.session_socket()
        };
        let mut stream = match connect_to(&socket_path) {
            Ok(stream) => stream,
            Err(error) => {
                if is_forward {
                    return Err(failed(format!(
                        "paired worker cloud-forward broker is unavailable: {error}"
                    )));
                }
                if skip_home {
                    return Err(refused(cloud_only_refusal(
                        "broker_offline",
                        &format!("Home farm broker is unavailable: {error}"),
                        Some("Start the Home farm broker and retry the cloud-only render."),
                    )));
                }
                if direct {
                    return Err(refused(json!({"reason": "broker_offline"})));
                }
                return Ok(Outcome::Local("broker_offline"));
            }
        };
        let requested_device = spec.recipe.device;
        let total = i32::try_from(spec.frames.len()).unwrap_or(0);
        let publication = spec.recipe.product == Product::Sequence;
        let permit_str = permit
            .as_ref()
            .map(CloudPermit::as_wire_string)
            .unwrap_or_default();
        let body = start_body(
            &self.scope,
            &self.session,
            generation.as_ref(),
            permit.as_ref().map(|_| permit_str.as_str()),
            waiter.as_ref(),
            &spec,
            lane.scene_label().as_deref(),
            scene.len() as u64,
        )
        .map_err(failed)?;
        let (tag, reply) = call_bfc1(&mut stream, TAG_START, &body).map_err(broker_failed_owned)?;
        if tag != TAG_START_REPLY {
            return Err(failed(format!("unexpected farm broker reply tag {tag}")));
        }
        let start = decode_start_reply(&reply).map_err(failed)?;
        match start {
            StartReply::Upload(_run_id) => {}
            StartReply::Local(reason) => {
                if skip_home {
                    let (detail, hint) = if requested_device == Device::Cpu {
                        (
                            "no compatible cloud worker (scene requested CPU; if targeting a GPU cloud worker, pass --device GPU)".to_owned(),
                            "Pass --device GPU (or set scene.cycles.device = 'GPU'), or check `ba status`.",
                        )
                    } else {
                        (
                            format!(
                                "no compatible cloud worker for requested {} device",
                                requested_device.backend()
                            ),
                            "Check `ba status` and ensure a compatible cloud worker is idle.",
                        )
                    };
                    return Err(refused(cloud_only_refusal(
                        "no_compatible_worker",
                        &detail,
                        Some(hint),
                    )));
                }
                if direct {
                    return Err(refused(json!({"reason": "no_compatible_worker"})));
                }
                return Ok(Outcome::Local(local_static_reason(&reason)));
            }
            StartReply::Refused(detail) => {
                return Err(refused(detail));
            }
            StartReply::DiskFull(required, available) => {
                return Err(CommandError::new(
                    ErrorCode::InvalidState,
                    format!(
                        "Cannot stage farm scene on home: need {required} bytes, {available} available"
                    ),
                )
                .with_details(json!({
                    "reason": "insufficient_disk",
                    "worker": "home",
                    "required_bytes": required,
                    "available_bytes": available,
                }))
                .with_hint("Free disk space in the farm state directory and retry."));
            }
        }
        stream
            .set_read_timeout(Some(IDLE_TIMEOUT))
            .map_err(|e| broker_failed(&IoFail::from_io("setting farm broker read timeout", e)))?;
        stream
            .set_write_timeout(Some(IDLE_TIMEOUT))
            .map_err(|e| broker_failed(&IoFail::from_io("setting farm broker write timeout", e)))?;
        let interrupt = stream
            .try_clone()
            .map_err(|e| broker_failed(&IoFail::from_io("cloning farm broker socket", e)))?;
        let cancel = jobs::cancel_check();
        let (guard, signal) = mpsc::channel::<()>();
        let pump = thread::spawn(move || {
            while let Err(mpsc::RecvTimeoutError::Timeout) =
                signal.recv_timeout(Duration::from_millis(20))
            {
                if cancel() {
                    transport::interrupt(&interrupt, Shutdown::Both);
                    jobs::render_cancel_if_ready();
                    break;
                }
            }
        });
        let mut rendered = false;
        let result = (|| -> Result<Outcome, CommandError> {
            stream
                .write_all(scene)
                .map_err(|e| broker_failed(&IoFail::from_io("uploading farm scene", e)))?;
            let mut delivered = 0u32;
            loop {
                if jobs::is_cancelled() {
                    return Err(failed("cancelled"));
                }
                let (tag, body) = read_reply_with_liveness(&mut stream, IDLE_TIMEOUT)
                    .map_err(|e| broker_failed(&e))?;
                match tag {
                    TAG_START_REPLY => match decode_start_reply(&body).map_err(failed)? {
                        StartReply::Local(_) => {
                            if skip_home {
                                return Err(refused(cloud_only_refusal(
                                    "worker_unavailable",
                                    "no compatible cloud worker remained available to start the run",
                                    Some("Check `ba status` and retry the cloud-only render."),
                                )));
                            }
                            if direct {
                                return Err(refused(json!({"reason": "worker_unavailable"})));
                            }
                            if delivered == 0 {
                                return Ok(Outcome::Local("worker_unavailable"));
                            }
                            return Err(failed("invalid local receipt"));
                        }
                        StartReply::Refused(detail) => {
                            return Err(refused(detail));
                        }
                        StartReply::DiskFull(required, available) => {
                            return Err(CommandError::new(
                                ErrorCode::InvalidState,
                                format!(
                                    "Cannot stage farm scene on home: need {required} bytes, {available} available"
                                ),
                            )
                            .with_details(json!({
                                "reason": "insufficient_disk",
                                "worker": "home",
                                "required_bytes": required,
                                "available_bytes": available,
                            }))
                            .with_hint("Free disk space in the farm state directory and retry."));
                        }
                        StartReply::Upload(_) => return Err(failed("invalid local receipt")),
                    },
                    TAG_RENDER => {
                        let mut r = Reader::new(&body);
                        let attempt = r.array::<16>().map_err(failed)?;
                        let unit = parse_unit(&mut r).map_err(failed)?;
                        r.finish().map_err(failed)?;
                        if skip_home {
                            return Err(refused(cloud_only_refusal(
                                "local_render_forbidden",
                                "broker requested a local Home render during a --cloud-only run",
                                None,
                            )));
                        }
                        if direct {
                            return Err(refused(json!({
                                "reason": "local_render_forbidden",
                                "detail": "broker requested a local Home render during a pinned --worker run",
                            })));
                        }
                        let start_time = Instant::now();
                        let started_us = timestamp_us();
                        let mut beat_sock = stream.try_clone().map_err(|e| {
                            broker_failed(&IoFail::from_io("cloning farm broker socket", e))
                        })?;
                        let (stop_tx, stop_rx) = mpsc::channel::<()>();
                        let beat_thread = thread::spawn(move || {
                            while let Err(mpsc::RecvTimeoutError::Timeout) =
                                stop_rx.recv_timeout(HEARTBEAT)
                            {
                                if write_bfc1(&mut beat_sock, TAG_CLIENT_HEARTBEAT, &[1u8]).is_err()
                                {
                                    break;
                                }
                            }
                        });
                        let render_res = lane.render(unit);
                        drop(stop_tx);
                        let _ = beat_thread.join();
                        let data = match render_res {
                            Ok(data) => data,
                            Err(error) => {
                                let reason = if jobs::is_cancelled() {
                                    "cancelled".to_owned()
                                } else {
                                    error.code.as_str().to_owned()
                                };
                                let hint = error.fix_hint.clone().unwrap_or_default();
                                let body = (|| -> Result<Vec<u8>, String> {
                                    let mut w = Writer::new();
                                    w.raw(&attempt);
                                    write_unit(&mut w, unit);
                                    w.str(&reason)?;
                                    w.str(&error.message)?;
                                    w.str(&hint)?;
                                    Ok(w.0)
                                })()
                                .map_err(failed)?;
                                let _ = write_bfc1(&mut stream, TAG_RENDER_FAILED, &body);
                                return Err(error);
                            }
                        };
                        let frame = {
                            let mut w = Writer::new();
                            w.u64(started_us);
                            w.u64(timestamp_us());
                            w.raw(&attempt);
                            write_unit(&mut w, unit);
                            w.u64(data.len() as u64);
                            w.u64(start_time.elapsed().as_millis() as u64);
                            w.0
                        };
                        write_bfc1(&mut stream, TAG_PIXELS, &frame).map_err(broker_failed_owned)?;
                        stream.write_all(&data).map_err(|e| {
                            broker_failed(&IoFail::from_io("writing local pixels", e))
                        })?;
                    }
                    TAG_VERIFIED => {
                        let mut r = Reader::new(&body);
                        let unit = parse_unit(&mut r).map_err(failed)?;
                        let bytes = r.u64().map_err(failed)?;
                        let elapsed_ms = r.u64().map_err(failed)?;
                        let done = r.u32().map_err(failed)?;
                        r.finish().map_err(failed)?;
                        if done != delivered + 1 || done > total as u32 {
                            return Err(failed("invalid local receipt"));
                        }
                        let len = usize::try_from(bytes).map_err(failed)?;
                        let mut png = vec![0u8; len];
                        if len > 0 {
                            stream.read_exact(&mut png).map_err(|e| {
                                broker_failed(&IoFail::from_io("reading verified farm frame", e))
                            })?;
                        }
                        lane.verified(unit, &png, elapsed_ms)?;
                        delivered = done;
                    }
                    TAG_RENDERED if publication && delivered == total as u32 => {
                        let (other, refusal) = decode_outcome(&body).map_err(failed)?;
                        rendered = true;
                        return Ok(complete_outcome(other, refusal));
                    }
                    TAG_COMPLETE if !publication && delivered == total as u32 => {
                        let (other, refusal) = decode_outcome(&body).map_err(failed)?;
                        return Ok(complete_outcome(other, refusal));
                    }
                    _ => return Err(failed("invalid local receipt")),
                }
            }
        })();
        drop(guard);
        let _ = pump.join();
        if result.is_ok() && rendered {
            let mut socket = stream;
            let callback: ba_commands::render_plan::PublicationCallback = Box::new(move |ok| {
                let accepted = ok && !jobs::is_cancelled();
                let sent = write_bfc1(&mut socket, TAG_CLIENT_PUBLISHED, &[u8::from(accepted)]);
                if !accepted {
                    let _ = sent;
                    return Err(publication_failed("publication aborted"));
                }
                sent.map_err(broker_failed_owned)?;
                match read_reply_with_liveness(&mut socket, IDLE_TIMEOUT)
                    .map_err(broker_failed_owned)?
                {
                    (TAG_PUBLISHED_ACK, body) => {
                        decode_published_ack(&body).map_err(publication_failed)
                    }
                    _ => Err(publication_failed("invalid publication receipt")),
                }
            });
            ba_commands::render_plan::install_publication(callback)
                .map_err(|error| publication_failed(error.message))?;
        }
        result
    }

    fn admission_failure(
        &self,
        err: &str,
        requested_skip_home: bool,
        direct: bool,
    ) -> Result<Outcome, CommandError> {
        if requested_skip_home {
            return Err(refused(cloud_only_refusal(
                "session_not_granted",
                &format!("cloud permit admission failed: {err}"),
                Some("Check `ba status` and retry the cloud-only render."),
            )));
        }
        if direct {
            return Err(refused(json!({"reason": "session_not_granted"})));
        }
        Ok(Outcome::Local("session_not_granted"))
    }

    // -- BFI1 helpers -------------------------------------------------------

    fn open_bfi1(
        &self,
        permit: Option<&CloudPermit>,
    ) -> Result<(Stream, Option<[u8; 16]>), CommandError> {
        let is_forward = permit.is_some_and(CloudPermit::is_forward);
        let socket = if is_forward {
            self.forward_socket()
        } else {
            self.session_socket()
        };
        let generation = if is_forward || permit.is_some_and(CloudPermit::skip_home) {
            None
        } else {
            let result = session_check_conn(&socket, &self.scope, &self.session);
            match result {
                Ok(generation) => generation,
                Err(error) if permit.is_some() => {
                    let _ = error;
                    None
                }
                Err(error) => {
                    return Err(CommandError::new(
                        ErrorCode::InvalidState,
                        format!(
                            "Home farm broker is unavailable (refusing local fallback): {error}"
                        ),
                    )
                    .with_hint("Start the farm broker (check `ba status`) and retry."));
                }
            }
        };
        if generation.is_none() && permit.is_none() {
            return Err(CommandError::new(
                ErrorCode::InvalidState,
                format!(
                    "Cannot execute remotely for session '{}': no cloud permit and no paired worker grant.",
                    self.session
                ),
            )
            .with_hint("Pass --provider NAME --cloud-only, or grant a LAN worker with `ba --session NAME worker host <worker-id>`."));
        }
        let stream = connect_to(&socket).map_err(|error| {
            CommandError::new(
                ErrorCode::InvalidState,
                if is_forward {
                    format!("Paired worker cloud-forward broker is unavailable: {error}")
                } else {
                    format!("Home farm broker is unavailable (refusing local fallback): {error}")
                },
            )
            .with_hint("Start the farm broker (check `ba status`) and retry.")
        })?;
        stream
            .set_read_timeout(Some(IDLE_TIMEOUT))
            .map_err(|e| broker_failed(&IoFail::from_io("setting farm broker read timeout", e)))?;
        stream
            .set_write_timeout(Some(IDLE_TIMEOUT))
            .map_err(|e| broker_failed(&IoFail::from_io("setting farm broker write timeout", e)))?;
        Ok((stream, generation))
    }

    fn remote_run_inner(
        &self,
        _session_name: &str,
        worker: Option<&str>,
        spec: &RemoteRunSpec,
        bundle_path: &Path,
    ) -> Result<RemoteRunResult, CommandError> {
        let permit = CloudPermit::current();
        let (mut stream, generation) = self.open_bfi1(permit.as_ref())?;
        let bundle_len = fs::metadata(bundle_path)
            .map_err(|e| {
                CommandError::new(ErrorCode::InternalError, format!("stat input bundle: {e}"))
            })?
            .len();
        let spec_bytes = spec
            .encode_le()
            .map_err(|e| CommandError::new(ErrorCode::InternalError, e))?;
        let permit_str = permit
            .as_ref()
            .map(CloudPermit::as_wire_string)
            .unwrap_or_default();
        let body = (|| -> Result<Vec<u8>, String> {
            let mut w = Writer::new();
            w.raw(&self.scope);
            w.str(&self.session)?;
            write_opt_id(&mut w, generation.as_ref());
            w.str(&permit_str)?;
            match worker {
                Some(worker) => {
                    w.bool(true);
                    w.str(worker)?;
                }
                None => w.bool(false),
            }
            w.bytes(&spec_bytes)?;
            w.u64(bundle_len);
            Ok(w.0)
        })()
        .map_err(|e| CommandError::new(ErrorCode::InternalError, e))?;
        write_ipc_frame(&mut stream, IPC_TAG_REMOTE_RUN, &body)
            .map_err(|e| broker_failed(&IoFail::from_io("writing BFI1 remote-run frame", e)))?;
        let (tag, reply) = bfi_read_frame_with_liveness(&mut stream).map_err(bfi_failed)?;
        match tag {
            IPC_TAG_UPLOAD_READY => {}
            IPC_TAG_REFUSED => return Err(decode_bfi_refused(&reply)),
            other => {
                return Err(failed(format!("unexpected BFI1 reply tag {other}")));
            }
        }
        {
            let mut file = fs::File::open(bundle_path).map_err(|e| {
                CommandError::new(ErrorCode::InternalError, format!("open input bundle: {e}"))
            })?;
            let copied = io::copy(&mut file, &mut stream)
                .map_err(|e| broker_failed(&IoFail::from_io("uploading BFI1 bundle", e)))?;
            if copied != bundle_len {
                return Err(failed(format!(
                    "input bundle changed size during upload: expected {bundle_len}, copied {copied}"
                )));
            }
            stream
                .flush()
                .map_err(|e| broker_failed(&IoFail::from_io("flushing BFI1 upload", e)))?;
        }
        let (tag, reply) = bfi_read_frame_with_liveness(&mut stream).map_err(bfi_failed)?;
        match tag {
            IPC_TAG_REMOTE_RUN_DONE => {
                let mut r = Reader::new(&reply);
                let len = usize::try_from(r.u64().map_err(failed)?).map_err(|_| {
                    CommandError::new(
                        ErrorCode::InternalError,
                        "remote-run result length overflow",
                    )
                })?;
                let mut raw = vec![0u8; len];
                if len > 0 {
                    stream
                        .read_exact(&mut raw)
                        .map_err(|e| broker_failed(&IoFail::from_io("reading BFI1 result", e)))?;
                }
                RemoteRunResult::decode_le(&raw)
                    .map_err(|e| CommandError::new(ErrorCode::InternalError, e))
            }
            IPC_TAG_REFUSED => Err(decode_bfi_refused(&reply)),
            other => Err(failed(format!("unexpected BFI1 reply tag {other}"))),
        }
    }

    fn run_pinned_inner(
        &self,
        spec: &RunSpec,
        pin: &RemoteScenePin,
        lane: &mut dyn RenderLane,
        waiter: Option<[u8; 16]>,
    ) -> Result<Outcome, CommandError> {
        let permit = if cloud_sequence(spec) {
            CloudPermit::current()
        } else {
            None
        };
        let mut spec = spec.clone();
        spec.session.clone_from(&self.session);
        if spec.job.as_deref() == Some("render") {
            spec.job = None;
        }
        let (mut stream, generation) = self.open_bfi1(permit.as_ref())?;
        let spec_bytes = encode_run_spec_le(&spec)
            .map_err(|e| CommandError::new(ErrorCode::InternalError, e))?;
        let pin_bytes = pin
            .encode_le()
            .map_err(|e| CommandError::new(ErrorCode::InternalError, e))?;
        let permit_str = permit
            .as_ref()
            .map(CloudPermit::as_wire_string)
            .unwrap_or_default();
        let body = (|| -> Result<Vec<u8>, String> {
            let mut w = Writer::new();
            w.raw(&self.scope);
            write_opt_id(&mut w, generation.as_ref());
            w.str(&permit_str)?;
            write_opt_id(&mut w, waiter.as_ref());
            match lane.scene_label() {
                Some(label) => {
                    w.bool(true);
                    w.str(&label)?;
                }
                None => w.bool(false),
            }
            w.bytes(&spec_bytes)?;
            w.bytes(&pin_bytes)?;
            Ok(w.0)
        })()
        .map_err(|e| CommandError::new(ErrorCode::InternalError, e))?;
        write_ipc_frame(&mut stream, IPC_TAG_START_REMOTE, &body)
            .map_err(|e| broker_failed(&IoFail::from_io("writing BFI1 pinned frame", e)))?;
        let total = u32::try_from(spec.frames.len()).unwrap_or(0);
        let publication = spec.recipe.product == Product::Sequence;
        let mut delivered = 0u32;
        let mut rendered = false;
        let outcome = loop {
            if jobs::is_cancelled() {
                return Err(CommandError::new(
                    ErrorCode::JobCancelled,
                    "Render cancelled",
                ));
            }
            let (tag, reply) = bfi_read_frame_with_liveness(&mut stream).map_err(bfi_failed)?;
            match tag {
                IPC_TAG_REFUSED => return Err(decode_bfi_refused(&reply)),
                IPC_TAG_VERIFIED_FRAME => {
                    let mut r = Reader::new(&reply);
                    let unit = parse_unit(&mut r).map_err(failed)?;
                    let bytes = r.u64().map_err(failed)?;
                    let elapsed_ms = r.u64().map_err(failed)?;
                    let done = r.u32().map_err(failed)?;
                    r.finish().map_err(failed)?;
                    if done != delivered + 1 || done > total {
                        return Err(failed("out-of-sequence verified frame count"));
                    }
                    let len = usize::try_from(bytes).map_err(failed)?;
                    let mut png = vec![0u8; len];
                    if len > 0 {
                        stream.read_exact(&mut png).map_err(|e| {
                            broker_failed(&IoFail::from_io("reading BFI1 frame", e))
                        })?;
                    }
                    lane.verified(unit, &png, elapsed_ms)?;
                    delivered = done;
                }
                IPC_TAG_RENDERED if publication && delivered == total => {
                    let mut r = Reader::new(&reply);
                    let mixed = read_opt_device(&mut r).map_err(failed)?;
                    let _ = r.finish();
                    rendered = true;
                    break mixed.map_or(Outcome::Complete, Outcome::Mixed);
                }
                IPC_TAG_COMPLETE if !publication && delivered == total => {
                    let mut r = Reader::new(&reply);
                    let mixed = read_opt_device(&mut r).map_err(failed)?;
                    let _ = r.finish();
                    break mixed.map_or(Outcome::Complete, Outcome::Mixed);
                }
                other => return Err(failed(format!("unexpected BFI1 render reply tag {other}"))),
            }
        };
        if rendered {
            let callback: ba_commands::render_plan::PublicationCallback = Box::new(move |ok| {
                let accepted = ok && !jobs::is_cancelled();
                let sent = write_ipc_frame(&mut stream, IPC_TAG_PUBLISHED, &[u8::from(accepted)]);
                if !accepted {
                    let _ = sent;
                    return Err(publication_failed("publication aborted"));
                }
                sent.map_err(|e| {
                    broker_failed(&IoFail::from_io("writing BFI1 publication receipt", e))
                })?;
                let (tag, body) = bfi_read_frame_with_liveness(&mut stream).map_err(bfi_failed)?;
                match tag {
                    IPC_TAG_COMPLETE => Ok(None),
                    IPC_TAG_REFUSED => Err(decode_bfi_refused(&body)),
                    _ => Err(publication_failed("invalid publication receipt")),
                }
            });
            ba_commands::render_plan::install_publication(callback)
                .map_err(|error| publication_failed(error.message))?;
        }
        Ok(outcome)
    }

    fn pull_scene_inner(
        &self,
        _session_name: &str,
        pin: &RemoteScenePin,
        dest_path: &Path,
    ) -> Result<(u64, [u8; 32]), CommandError> {
        let permit = CloudPermit::current();
        let (mut stream, generation) = self.open_bfi1(permit.as_ref())?;
        let pin_bytes = pin
            .encode_le()
            .map_err(|e| CommandError::new(ErrorCode::InternalError, e))?;
        let permit_str = permit
            .as_ref()
            .map(CloudPermit::as_wire_string)
            .unwrap_or_default();
        let body = (|| -> Result<Vec<u8>, String> {
            let mut w = Writer::new();
            w.raw(&self.scope);
            w.str(&self.session)?;
            write_opt_id(&mut w, generation.as_ref());
            w.str(&permit_str)?;
            w.bytes(&pin_bytes)?;
            Ok(w.0)
        })()
        .map_err(|e| CommandError::new(ErrorCode::InternalError, e))?;
        write_ipc_frame(&mut stream, IPC_TAG_PULL_SCENE, &body)
            .map_err(|e| broker_failed(&IoFail::from_io("writing BFI1 pull frame", e)))?;
        if let Some(parent) = dest_path.parent().filter(|p| !p.as_os_str().is_empty()) {
            fs::create_dir_all(parent).map_err(|e| {
                CommandError::new(
                    ErrorCode::InternalError,
                    format!("creating destination dir {}: {e}", parent.display()),
                )
            })?;
        }
        let tmp_dir = dest_path
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."));
        let tmp = tempfile::NamedTempFile::new_in(tmp_dir).map_err(|e| {
            CommandError::new(
                ErrorCode::InternalError,
                format!("creating temp scene file: {e}"),
            )
        })?;
        let mut out = BufWriter::with_capacity(STREAM_CHUNK, tmp);
        let mut hasher = Sha256::new();
        let mut written = 0u64;
        let mut buf = vec![0u8; STREAM_CHUNK];
        let (expected_bytes, expected_sha) = loop {
            let (tag, reply) = bfi_read_frame_with_liveness(&mut stream).map_err(bfi_failed)?;
            match tag {
                IPC_TAG_REFUSED => return Err(decode_bfi_refused(&reply)),
                IPC_TAG_SCENE_CHUNK => {
                    let mut r = Reader::new(&reply);
                    let mut rem = r.u32().map_err(failed)? as usize;
                    while rem > 0 {
                        let want = rem.min(buf.len());
                        stream.read_exact(&mut buf[..want]).map_err(|e| {
                            broker_failed(&IoFail::from_io("reading BFI1 scene chunk", e))
                        })?;
                        hasher.update(&buf[..want]);
                        out.write_all(&buf[..want]).map_err(|e| {
                            CommandError::new(
                                ErrorCode::InternalError,
                                format!("writing pulled scene: {e}"),
                            )
                        })?;
                        written += want as u64;
                        rem -= want;
                    }
                }
                IPC_TAG_PULL_DONE => {
                    let mut r = Reader::new(&reply);
                    let bytes = r.u64().map_err(failed)?;
                    let sha = r.array::<32>().map_err(failed)?;
                    break (bytes, sha);
                }
                other => return Err(failed(format!("unexpected BFI1 pull reply tag {other}"))),
            }
        };
        out.flush().map_err(|e| {
            CommandError::new(
                ErrorCode::InternalError,
                format!("flushing pulled scene: {e}"),
            )
        })?;
        let tmp = out.into_inner().map_err(|e| {
            CommandError::new(
                ErrorCode::InternalError,
                format!("flushing pulled scene: {}", e.error()),
            )
        })?;
        let actual_sha: [u8; 32] = hasher.finalize().into();
        if written != expected_bytes || actual_sha != expected_sha {
            return Err(CommandError::new(
                ErrorCode::InternalError,
                "Pulled remote scene failed SHA-256 or length verification.",
            ));
        }
        tmp.as_file().sync_data().map_err(|e| {
            CommandError::new(
                ErrorCode::InternalError,
                format!("syncing pulled scene: {e}"),
            )
        })?;
        tmp.persist(dest_path).map_err(|e| {
            CommandError::new(
                ErrorCode::InternalError,
                format!(
                    "saving pulled scene to {}: {}",
                    dest_path.display(),
                    e.error
                ),
            )
        })?;
        Ok((written, actual_sha))
    }
}

fn bfi_failed(error: IoFail) -> CommandError {
    broker_failed(&error)
}

fn decode_bfi_refused(body: &[u8]) -> CommandError {
    let mut r = Reader::new(body);
    let reason = r.str().unwrap_or_else(|_| "refused".to_owned());
    let message = r
        .str()
        .unwrap_or_else(|_| "farm broker refused request".to_owned());
    let hint = r.str().unwrap_or_default();
    let msg = if message.is_empty() {
        format!("farm broker refused ({reason})")
    } else {
        message.clone()
    };
    let mut detail = Map::new();
    detail.insert("reason".into(), Value::String(reason));
    detail.insert("detail".into(), Value::String(message));
    if !hint.is_empty() {
        detail.insert("hint".into(), Value::String(hint.clone()));
    }
    let err = CommandError::new(ErrorCode::InvalidState, msg).with_details(Value::Object(detail));
    if hint.is_empty() {
        err
    } else {
        err.with_hint(hint)
    }
}

fn read_opt_device(r: &mut Reader<'_>) -> Result<Option<Device>, String> {
    if r.bool()? {
        Ok(Some(decode_wire_device(r.u8()?)?))
    } else {
        Ok(None)
    }
}

fn bfi_read_frame_with_liveness(stream: &mut Stream) -> Result<(u8, Vec<u8>), IoFail> {
    loop {
        stream
            .set_read_timeout(Some(IDLE_TIMEOUT))
            .map_err(|e| IoFail::from_io("setting farm broker read timeout", e))?;
        let (tag, body) =
            read_ipc_frame(stream).map_err(|e| IoFail::from_io("reading BFI1 frame", e))?;
        if tag == IPC_TAG_HEARTBEAT {
            session::mark_work();
            if jobs::is_cancelled() {
                return Err(IoFail::protocol("cancelled"));
            }
            continue;
        }
        session::mark_work();
        return Ok((tag, body));
    }
}

impl FarmClient for BloodFarmClient {
    fn skip_home(&self) -> bool {
        CloudPermit::current().is_some_and(|p| p.skip_home())
    }

    fn preflight_extensions(
        &self,
        required: &[ExtRequirement],
        sources: &[ExtSource],
        targets: &[ExtCaps],
    ) -> Result<(), CommandError> {
        self.preflight_inner(required, sources, targets)
    }

    fn roster(&self) -> Result<Roster, &'static str> {
        self.roster_inner(None)
    }

    fn roster_for(&self, waiter: Option<[u8; 16]>) -> Result<Roster, &'static str> {
        self.roster_inner(waiter)
    }

    fn queue_worker(&self, worker_id: &str, waiter: [u8; 16]) -> Result<usize, &'static str> {
        let socket = self.session_socket();
        match session_check_socket(&socket, &self.scope, &self.session) {
            Ok(Some(_)) => {}
            Ok(None) => return Err("session_not_granted"),
            Err(CheckErr::Connect(ConnErr::Unreachable(_))) => {
                return Err(if offline_granted(&self.scope, &self.session) {
                    "broker_offline"
                } else {
                    "session_not_granted"
                });
            }
            Err(CheckErr::Connect(ConnErr::Handshake(_))) => return Err("broker_offline"),
            Err(CheckErr::Io(error)) => {
                return Err(if error.disconnected {
                    "broker_offline"
                } else {
                    "broker_unavailable"
                });
            }
        }
        let mut stream = match connect_to(&socket) {
            Ok(stream) => stream,
            Err(_) => return Err("broker_offline"),
        };
        let body = (|| -> Result<Vec<u8>, String> {
            let mut w = Writer::new();
            w.raw(&self.scope);
            w.str(&self.session)?;
            w.str(worker_id)?;
            w.raw(&waiter);
            Ok(w.0)
        })()
        .map_err(|_| "broker_unavailable")?;
        let (tag, reply) = call_bfc1(&mut stream, TAG_QUEUE_WORKER, &body).map_err(|e| {
            if e.disconnected {
                "broker_offline"
            } else {
                "broker_unavailable"
            }
        })?;
        if tag != TAG_QUEUE_WORKER {
            return Err("broker_unavailable");
        }
        let mut r = Reader::new(&reply);
        let has_pos = r.u8().map_err(|_| "broker_unavailable")?;
        match has_pos {
            1 => {
                let pos = r.u64().map_err(|_| "broker_unavailable")?;
                r.finish().map_err(|_| "broker_unavailable")?;
                Ok(pos as usize)
            }
            0 => {
                let _ = r.finish();
                Err("unknown_offline_or_unauthorized")
            }
            _ => Err("broker_unavailable"),
        }
    }

    fn release_worker_waiter(&self, worker_id: &str, waiter: [u8; 16]) {
        let Ok(mut stream) = connect_to(&self.session_socket()) else {
            return;
        };
        let body = (|| -> Result<Vec<u8>, String> {
            let mut w = Writer::new();
            w.raw(&self.scope);
            w.str(&self.session)?;
            w.str(worker_id)?;
            w.raw(&waiter);
            Ok(w.0)
        })();
        if let Ok(body) = body {
            let _ = write_bfc1(&mut stream, TAG_RELEASE_WAITER, &body);
        }
    }

    fn available(&self, session_name: &str) -> bool {
        self.ineligible_inner(session_name, Product::Tile).is_none()
    }

    fn ineligible(&self, _session_name: &str, product: Product) -> Option<&'static str> {
        self.ineligible_inner(&self.session, product)
    }

    fn local_only(&self, _session_name: &str, reason: &'static str) {
        if let Ok(mut stream) = connect_to(&self.session_socket()) {
            let body = (|| -> Result<Vec<u8>, String> {
                let mut w = Writer::new();
                w.str(reason)?;
                Ok(w.0)
            })();
            if let Ok(body) = body {
                let _ = write_bfc1(&mut stream, TAG_LOCAL_ONLY, &body);
            }
        }
    }

    fn run(
        &self,
        spec: &RunSpec,
        scene: &[u8],
        lane: &mut dyn RenderLane,
    ) -> Result<Outcome, CommandError> {
        self.run_as_waiter(spec, scene, lane, None)
    }

    fn run_as_waiter(
        &self,
        spec: &RunSpec,
        scene: &[u8],
        lane: &mut dyn RenderLane,
        waiter: Option<[u8; 16]>,
    ) -> Result<Outcome, CommandError> {
        self.run_inner(spec, scene, lane, waiter)
    }

    fn run_remote_program(
        &self,
        session_name: &str,
        worker: Option<&str>,
        spec: &RemoteRunSpec,
        bundle_path: &Path,
    ) -> Result<RemoteRunResult, CommandError> {
        self.remote_run_inner(session_name, worker, spec, bundle_path)
    }

    fn run_pinned(
        &self,
        spec: &RunSpec,
        pin: &RemoteScenePin,
        lane: &mut dyn RenderLane,
        waiter: Option<[u8; 16]>,
    ) -> Result<Outcome, CommandError> {
        self.run_pinned_inner(spec, pin, lane, waiter)
    }

    fn pull_remote_scene(
        &self,
        session_name: &str,
        pin: &RemoteScenePin,
        dest_path: &Path,
    ) -> Result<(u64, [u8; 32]), CommandError> {
        self.pull_scene_inner(session_name, pin, dest_path)
    }
}
