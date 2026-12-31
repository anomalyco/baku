//! Small self-contained helpers for the tear harness: session locks, GPU slot
//! reservations and a lightweight session manager that spawns and stops `ba-daemon`.

use ba_core::engine_abi::platform;
use ba_core::engine_abi::{BaConfig, PROTOCOL_VERSION, SILENCE_LIMIT};
use ba_commands::engine_os;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::ffi::{OsStr, OsString};
use std::fs::{self, File, OpenOptions, TryLockError};
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::Mutex;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

pub use ba_commands::engine_os::{
    MAX_SOCKET_PATH_BYTES, gpu_slot_prefix, life_lock_path, locked_at, logs_dir,
    resolve_runtime_root, socket_path_for, validate_session_id,
};

/// On Unix the signal that ends a process unconditionally; on Windows a numeric stand-in.
pub const KILL: i32 = 9;
const TERM: i32 = 15;

/// What a life-lock holder wrote into its lock file.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Holder {
    pub pid: u32,
    pub started_at: f64,
    pub process_created_at: Option<u64>,
}

/// A session's daemon as its lock file says.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Liveness {
    Gone,
    Alive(Option<Holder>),
}

impl Liveness {
    pub fn is_alive(&self) -> bool {
        matches!(self, Self::Alive(_))
    }

    pub fn pid(&self) -> Option<u32> {
        match self {
            Self::Alive(Some(holder)) => Some(holder.pid),
            _ => None,
        }
    }
}

/// What a signal attempt did.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Signalled {
    Gone,
    Unknown,
    Sent(Holder),
}

fn read_holder(file: &File) -> Option<Holder> {
    let mut text = String::new();
    let mut handle = file;
    handle.read_to_string(&mut text).ok()?;
    let value: Value = serde_json::from_str(text.trim()).ok()?;
    Some(Holder {
        pid: u32::try_from(value.get("pid")?.as_u64()?).ok()?,
        started_at: value.get("started_at")?.as_f64()?,
        process_created_at: value.get("process_created_at").and_then(Value::as_u64),
    })
}

/// Whether a daemon holds the life lock at `path`, and who.
pub fn probe(path: &Path) -> Liveness {
    loop {
        let file = match File::open(path) {
            Ok(file) => file,
            Err(error) if error.kind() == io::ErrorKind::NotFound => return Liveness::Gone,
            Err(_) => return Liveness::Alive(None),
        };
        let held = match file.try_lock_shared() {
            Ok(()) => {
                let _ = file.unlock();
                false
            }
            Err(TryLockError::WouldBlock) => true,
            Err(_) => return Liveness::Alive(None),
        };
        let holder = if held { read_holder(&file) } else { None };
        match fs::metadata(path) {
            Err(error) if error.kind() == io::ErrorKind::NotFound => return Liveness::Gone,
            Ok(_) if !locked_at(&file, path) => continue,
            _ => {}
        }
        return if held {
            Liveness::Alive(holder)
        } else {
            Liveness::Gone
        };
    }
}

/// Wait until the lock at `path` is released, up to `deadline`.
pub fn wait_gone(path: &Path, deadline: Instant) -> bool {
    loop {
        if !probe(path).is_alive() {
            return true;
        }
        if Instant::now() >= deadline {
            return false;
        }
        std::thread::sleep(Duration::from_millis(10));
    }
}

/// Send `sig` to the process holding the lock at `path`.
pub fn signal(path: &Path, sig: i32) -> io::Result<Signalled> {
    let holder = match probe(path) {
        Liveness::Gone => return Ok(Signalled::Gone),
        Liveness::Alive(None) => return Ok(Signalled::Unknown),
        Liveness::Alive(Some(holder)) => holder,
    };
    if probe(path) != Liveness::Alive(Some(holder)) {
        return Ok(Signalled::Unknown);
    }
    #[cfg(unix)]
    {
        // SAFETY: kill(2) on the pid verified as the lock holder just above.
        if unsafe { libc::kill(holder.pid as libc::pid_t, sig) } == 0 {
            Ok(Signalled::Sent(holder))
        } else {
            let error = io::Error::last_os_error();
            match error.raw_os_error() {
                Some(libc::ESRCH) => Ok(Signalled::Unknown),
                _ => Err(error),
            }
        }
    }
    #[cfg(not(unix))]
    {
        let _ = sig;
        Err(io::Error::new(
            io::ErrorKind::Unsupported,
            "signalling a lock holder is unsupported on this platform",
        ))
    }
}

/// Resolved shared shader cache root.
#[derive(Debug, Clone)]
pub struct ShaderCache {
    pub root: PathBuf,
}

impl ShaderCache {
    /// `config.cache_dir`, else `<runtime_root>/shader-cache`.
    pub fn resolve(config: &BaConfig, runtime_root: &Path) -> Self {
        let root = match config.cache_dir.as_deref() {
            Some(dir) if !dir.as_os_str().as_encoded_bytes().trim_ascii().is_empty() => {
                let dir = dir
                    .to_str()
                    .map(platform::expand_home)
                    .unwrap_or_else(|| dir.to_owned());
                std::path::absolute(&dir).unwrap_or(dir)
            }
            _ => runtime_root.join("shader-cache"),
        };
        Self { root }
    }
}

/// Machine-wide GPU slot reservation helpers backed by flock on `<prefix>-<n>.lock`.
pub mod gpu_slot {
    use super::*;

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub enum WaitReason {
        Slot,
        Vram,
    }

    impl WaitReason {
        pub fn as_str(self) -> &'static str {
            match self {
                Self::Slot => "slot",
                Self::Vram => "vram",
            }
        }
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub struct Waiting {
        pub reason: WaitReason,
        pub position: usize,
        pub queued: usize,
    }

    pub trait FreeVram {
        fn free_mib(&mut self) -> Option<u64>;
    }

    impl<F: FnMut() -> Option<u64>> FreeVram for F {
        fn free_mib(&mut self) -> Option<u64> {
            self()
        }
    }

    pub fn system_free_mib() -> Option<u64> {
        engine_os::vram::query_gpu_memory().map(|m| m.free_mib)
    }

    pub fn lock_path(prefix: &Path, index: usize) -> PathBuf {
        let mut name = prefix.as_os_str().to_owned();
        name.push(format!("-{index}.lock"));
        PathBuf::from(name)
    }

    fn now_secs() -> u64 {
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_secs())
    }

    #[derive(Debug)]
    pub struct GpuSlot {
        file: File,
        pub index: usize,
        pub path: PathBuf,
    }

    impl Drop for GpuSlot {
        fn drop(&mut self) {
            let _ = self.file.set_len(0);
            let _ = self.file.unlock();
        }
    }

    pub struct Admission {
        pub slot: GpuSlot,
    }

    #[derive(Debug, Clone)]
    pub struct SlotRequest {
        pub slots: usize,
        pub min_free_mib: u64,
        pub prefix: PathBuf,
        pub holder: Option<String>,
        pub holder_lock: Option<PathBuf>,
        pub priority: i32,
        pub expected_mib: u64,
    }

    impl SlotRequest {
        pub fn new(slots: usize, min_free_mib: u64, prefix: impl Into<PathBuf>) -> Self {
            Self {
                slots,
                min_free_mib,
                prefix: prefix.into(),
                holder: None,
                holder_lock: None,
                priority: 0,
                expected_mib: 0,
            }
        }
    }

    fn try_take(prefix: &Path, index: usize, holder: &Option<String>) -> Option<GpuSlot> {
        let path = lock_path(prefix, index);
        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(&path)
            .ok()?;
        match file.try_lock() {
            Ok(()) => {}
            Err(_) => return None,
        }
        if !locked_at(&file, &path) {
            let _ = file.unlock();
            return None;
        }
        let record = json!({
            "pid": std::process::id(),
            "session": holder,
            "since": now_secs(),
        });
        let _ = file.set_len(0);
        let mut handle = &file;
        let _ = handle.write_all(record.to_string().as_bytes());
        let _ = handle.flush();
        Some(GpuSlot { file, index, path })
    }

    pub fn acquire(
        request: &SlotRequest,
        free: &mut dyn FreeVram,
        mut cancelled: impl FnMut() -> bool,
        mut on_wait: impl FnMut(Waiting),
    ) -> Result<Admission, String> {
        let slots = request.slots.max(1);
        loop {
            for index in 1..=slots {
                if let Some(slot) = try_take(&request.prefix, index, &request.holder) {
                    if request.min_free_mib > 0
                        && let Some(free_mib) = free.free_mib()
                        && free_mib < request.min_free_mib
                    {
                        drop(slot);
                        if cancelled() {
                            return Err("GPU slot wait cancelled".into());
                        }
                        on_wait(Waiting {
                            reason: WaitReason::Vram,
                            position: 0,
                            queued: 0,
                        });
                        std::thread::sleep(Duration::from_secs(1));
                        continue;
                    }
                    return Ok(Admission { slot });
                }
            }
            if cancelled() {
                return Err("GPU slot wait cancelled".into());
            }
            on_wait(Waiting {
                reason: WaitReason::Slot,
                position: 0,
                queued: 0,
            });
            std::thread::sleep(Duration::from_millis(20));
        }
    }

    pub fn try_acquire(prefix: &Path, slots: usize) -> io::Result<Option<GpuSlot>> {
        for index in 1..=slots.max(1) {
            if let Some(slot) = try_take(prefix, index, &None) {
                return Ok(Some(slot));
            }
        }
        Ok(None)
    }
}

/// Waits for a spawned daemon's boot to answer.
pub mod boot {
    use super::*;

    pub fn wait_ready(
        child: &mut Child,
        log: &Path,
        log_start: u64,
        stall: Duration,
        mut ready: impl FnMut() -> bool,
    ) -> Result<(), String> {
        let mut last_len = log_start;
        let mut progressed = Instant::now();
        loop {
            if let Ok(Some(status)) = child.try_wait() {
                return Err(format!("daemon exited during boot: {status}"));
            }
            if ready() {
                return Ok(());
            }
            let len = fs::metadata(log).map(|m| m.len()).unwrap_or(0);
            if len != last_len {
                last_len = len;
                progressed = Instant::now();
            } else if progressed.elapsed() >= stall {
                let _ = child.kill();
                let _ = child.wait();
                return Err(format!(
                    "daemon made no progress for {:.1} s during boot",
                    stall.as_secs_f64()
                ));
            }
            std::thread::sleep(Duration::from_millis(10));
        }
    }
}

fn now_secs_f64() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0.0, |d| d.as_secs_f64())
}

fn random_token() -> String {
    #[cfg(unix)]
    {
        let mut bytes = [0u8; 16];
        if let Ok(mut file) = File::open("/dev/urandom") {
            if file.read_exact(&mut bytes).is_ok() {
                return bytes.iter().map(|b| format!("{b:02x}")).collect();
            }
        }
    }
    let mut x = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0x9e37_79b9_7f4a_7c15u64, |d| d.as_nanos() as u64)
        ^ u64::from(std::process::id());
    let mut out = String::new();
    for _ in 0..4 {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        out.push_str(&format!("{x:016x}"));
    }
    out
}

/// How to launch a daemon.
#[derive(Debug, Clone, Default)]
pub struct DaemonLauncher {
    program: Option<PathBuf>,
    args: Vec<OsString>,
    env: Vec<(OsString, OsString)>,
}

impl DaemonLauncher {
    pub fn new(program: impl Into<PathBuf>) -> Self {
        Self {
            program: Some(program.into()),
            ..Self::default()
        }
    }

    pub fn arg(mut self, arg: impl Into<OsString>) -> Self {
        self.args.push(arg.into());
        self
    }

    pub fn env(mut self, key: impl AsRef<OsStr>, value: impl AsRef<OsStr>) -> Self {
        self.env.push((
            key.as_ref().to_os_string(),
            value.as_ref().to_os_string(),
        ));
        self
    }
}

/// On-disk registry entry written when a daemon is started.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SessionRecord {
    pub session_id: String,
    pub socket_path: PathBuf,
    pub token: String,
    pub started_at: f64,
    pub log_file: PathBuf,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_snapshot_path: Option<PathBuf>,
    #[serde(default)]
    pub protocol: u32,
}

/// Spawns, stops and calls sessions through the daemon sockets.
pub struct SessionManager {
    runtime_root: PathBuf,
    config: BaConfig,
    daemon: DaemonLauncher,
    init_gpu: Option<bool>,
    snapshots: Mutex<std::collections::HashMap<String, PathBuf>>,
}

fn ensure_private_dir(path: &Path) -> io::Result<()> {
    fs::create_dir_all(path)?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = fs::set_permissions(path, fs::Permissions::from_mode(0o700));
    }
    Ok(())
}

impl SessionManager {
    pub fn new(runtime_dir: Option<PathBuf>, config: BaConfig) -> Self {
        Self {
            runtime_root: resolve_runtime_root(runtime_dir.as_deref()),
            config,
            daemon: DaemonLauncher::default(),
            init_gpu: None,
            snapshots: Mutex::new(std::collections::HashMap::new()),
        }
    }

    pub fn try_new(runtime_dir: Option<PathBuf>, config: BaConfig) -> Result<Self, String> {
        let manager = Self::new(runtime_dir, config);
        manager.ensure_dirs()?;
        Ok(manager)
    }

    fn ensure_dirs(&self) -> Result<(), String> {
        for dir in [
            &self.runtime_root,
            &self.runtime_root.join("sessions"),
            &self.runtime_root.join("sockets"),
            &self.runtime_root.join("logs"),
            &self.runtime_root.join("locks"),
        ] {
            ensure_private_dir(dir).map_err(|e| format!("create {}: {e}", dir.display()))?;
        }
        Ok(())
    }

    pub fn set_daemon_launcher(&mut self, launcher: DaemonLauncher) {
        self.daemon = launcher;
    }

    pub fn set_init_gpu(&mut self, init_gpu: bool) {
        self.init_gpu = Some(init_gpu);
    }

    pub fn set_idle_shutdown_secs(&mut self, secs: u64) {
        self.config.idle_shutdown_secs = secs;
    }

    pub fn set_cache_dir(&mut self, cache_dir: Option<PathBuf>) {
        self.config.cache_dir = cache_dir;
    }

    pub fn socket_path(&self, session_id: &str) -> Result<PathBuf, String> {
        validate_session_id(session_id).map_err(|e| e.to_string())?;
        let path = socket_path_for(&self.runtime_root, session_id);
        engine_os::check_socket_path(&path, &self.runtime_root).map_err(|e| e.to_string())?;
        Ok(path)
    }

    pub fn scratch(&self) -> PathBuf {
        platform::scratch_dir_in(&self.runtime_root)
    }

    pub fn life_lock_path(&self, session_id: &str) -> Result<PathBuf, String> {
        validate_session_id(session_id).map_err(|e| e.to_string())?;
        Ok(life_lock_path(&self.runtime_root, session_id))
    }

    pub fn record_path(&self, session_id: &str) -> Result<PathBuf, String> {
        validate_session_id(session_id).map_err(|e| e.to_string())?;
        Ok(self
            .runtime_root
            .join("sessions")
            .join(format!("{session_id}.json")))
    }

    pub fn log_path(&self, session_id: &str) -> Result<PathBuf, String> {
        validate_session_id(session_id).map_err(|e| e.to_string())?;
        Ok(logs_dir(&self.runtime_root).join(format!("{session_id}.log")))
    }

    pub fn lock_path(&self, session_id: &str) -> Result<PathBuf, String> {
        validate_session_id(session_id).map_err(|e| e.to_string())?;
        Ok(self
            .runtime_root
            .join("locks")
            .join(format!("{session_id}.lock")))
    }

    pub fn read_record(&self, session_id: &str) -> Option<SessionRecord> {
        let path = self.record_path(session_id).ok()?;
        let raw = fs::read_to_string(path).ok()?;
        let record: SessionRecord = serde_json::from_str(&raw).ok()?;
        (record.session_id == session_id).then_some(record)
    }

    fn write_record(&self, record: &SessionRecord) -> Result<(), String> {
        let path = self.record_path(&record.session_id)?;
        if let Some(parent) = path.parent() {
            ensure_private_dir(parent).map_err(|e| format!("create {}: {e}", parent.display()))?;
        }
        let bytes = serde_json::to_vec(record).map_err(|e| e.to_string())?;
        engine_os::durable::write_atomic(&path, &bytes)
            .map_err(|e| format!("write {}: {e}", path.display()))
    }

    fn gpu_enabled(&self) -> bool {
        match self.init_gpu {
            Some(on) => on,
            None => matches!(self.config.gpu, ba_core::engine_abi::GpuMode::On),
        }
    }

    fn ping_record(&self, record: &SessionRecord, session_id: &str) -> Result<Value, String> {
        if !record.socket_path.exists() {
            return Err("socket missing".into());
        }
        let value = rpc_value(
            &record.socket_path,
            Some(&record.token),
            "session.ping",
            json!({}),
        )?;
        if value.get("pong").and_then(Value::as_bool) != Some(true)
            || value.get("session_id").and_then(Value::as_str) != Some(session_id)
        {
            return Err("unexpected session.ping reply".into());
        }
        Ok(value)
    }

    fn scratch_dirs(&self, session_id: &str) -> Vec<PathBuf> {
        let prefix = format!("{session_id}-");
        fs::read_dir(self.scratch())
            .into_iter()
            .flatten()
            .flatten()
            .filter_map(|entry| {
                let name = entry.file_name().to_string_lossy().into_owned();
                let rest = name.strip_prefix(&prefix)?;
                (!rest.is_empty() && rest.bytes().all(|b| b.is_ascii_digit()))
                    .then(|| entry.path())
            })
            .collect()
    }

    fn remove_scratch_dirs(&self, session_id: &str, keep: &[PathBuf]) {
        for dir in self.scratch_dirs(session_id) {
            if !keep.iter().any(|k| k == &dir) {
                let _ = fs::remove_dir_all(dir);
            }
        }
    }

    fn cleanup_files(&self, record: &SessionRecord, preserve_snapshots: bool) {
        if record.socket_path.exists() {
            let _ = fs::remove_file(&record.socket_path);
        }
        self.remove_record(&record.session_id);
        let mut keep: Vec<PathBuf> = Vec::new();
        if preserve_snapshots {
            if let Ok(map) = self.snapshots.lock() {
                keep.extend(map.values().cloned());
            }
            if let Some(path) = &record.last_snapshot_path {
                keep.push(path.clone());
            }
        }
        let keep: Vec<PathBuf> = keep
            .iter()
            .filter_map(|snapshot| {
                std::path::absolute(snapshot)
                    .ok()?
                    .parent()
                    .map(Path::to_path_buf)
            })
            .collect();
        self.remove_scratch_dirs(&record.session_id, &keep);
    }

    fn remove_record(&self, session_id: &str) {
        if let Ok(path) = self.record_path(session_id) {
            let _ = fs::remove_file(path);
        }
        let _ = fs::remove_file(
            self.runtime_root
                .join("sessions")
                .join(format!("{session_id}.adopted")),
        );
    }

    fn adopt_crash_snapshot(&self, session_id: &str) -> bool {
        let mut newest: Option<(PathBuf, SystemTime)> = None;
        for dir in self.scratch_dirs(session_id) {
            if let Ok(entries) = fs::read_dir(&dir) {
                for entry in entries.flatten() {
                    let path = entry.path();
                    if path.extension().and_then(OsStr::to_str) != Some("blend") {
                        continue;
                    }
                    let Ok(meta) = entry.metadata() else { continue };
                    let Ok(modified) = meta.modified() else { continue };
                    if newest.as_ref().is_none_or(|(_, t)| modified > *t) {
                        newest = Some((path, modified));
                    }
                }
            }
        }
        if let Some((path, _)) = newest {
            if let Ok(mut map) = self.snapshots.lock() {
                map.insert(session_id.to_string(), path);
            }
            true
        } else {
            false
        }
    }

    fn track_snapshot(
        &self,
        session_id: &str,
        cmd: &str,
        params: &Value,
        result: &Value,
    ) {
        let mut candidate: Option<String> = None;
        if cmd == "snapshot.save" {
            candidate = result
                .get("path")
                .and_then(Value::as_str)
                .map(str::to_string);
        }
        if candidate.is_none() {
            candidate = result
                .get("snapshot_path")
                .and_then(Value::as_str)
                .map(str::to_string);
        }
        if candidate.is_none() {
            candidate = params
                .get("snapshot_path")
                .and_then(Value::as_str)
                .map(str::to_string);
        }
        if let Some(path) = candidate {
            self.remember_snapshot(session_id, path);
        }
    }

    fn remember_snapshot(&self, session_id: &str, path: impl AsRef<Path>) {
        let resolved =
            std::path::absolute(path.as_ref()).unwrap_or_else(|_| path.as_ref().to_path_buf());
        if let Ok(mut map) = self.snapshots.lock() {
            map.insert(session_id.to_string(), resolved.clone());
        }
        if let Some(mut record) = self.read_record(session_id) {
            record.last_snapshot_path = Some(resolved);
            let _ = self.write_record(&record);
        }
    }

    fn last_snapshot_path(&self, session_id: &str) -> Option<PathBuf> {
        if let Ok(map) = self.snapshots.lock()
            && let Some(path) = map.get(session_id)
        {
            return Some(path.clone());
        }
        self.read_record(session_id)?.last_snapshot_path
    }

    fn restore_snapshot(&self, client: &mut super::client::Client, session_id: &str) -> (Option<String>, Option<String>) {
        let snapshot = self
            .last_snapshot_path(session_id)
            .filter(|path| path.is_file());
        let Some(snapshot) = snapshot else {
            return (None, None);
        };
        let path = snapshot.to_string_lossy().to_string();
        match client.call("session.open", json!({ "path": path })) {
            Ok(reply) if reply.error.is_none() => (Some(path), None),
            Ok(reply) => (
                None,
                Some(
                    reply
                        .error
                        .map(|e| format!("{}: {}", e.code, e.message))
                        .unwrap_or_else(|| "session.open failed".into()),
                ),
            ),
            Err(e) => (None, Some(format!("{e:?}"))),
        }
    }

    /// Start a session if it isn't running.
    pub fn start(&self, session_id: &str) -> Result<(), String> {
        validate_session_id(session_id).map_err(|e| e.to_string())?;
        self.start_internal(session_id)
    }

    fn start_internal(&self, session_id: &str) -> Result<(), String> {
        self.ensure_dirs()?;
        let life = self.life_lock_path(session_id)?;
        if probe(&life).is_alive() {
            if let Some(record) = self.read_record(session_id)
                && self.ping_record(&record, session_id).is_ok()
            {
                return Ok(());
            }
            return Err(format!("session {session_id} is already running"));
        }
        let token = random_token();
        let socket = self.socket_path(session_id)?;
        let log_file = self.log_path(session_id)?;
        if let Some(parent) = socket.parent() {
            ensure_private_dir(parent).map_err(|e| format!("create {}: {e}", parent.display()))?;
        }
        if let Some(parent) = log_file.parent() {
            ensure_private_dir(parent).map_err(|e| format!("create {}: {e}", parent.display()))?;
        }
        if socket.exists() {
            let _ = fs::remove_file(&socket);
        }
        for suffix in ["diag.json", "exit.json"] {
            let _ = fs::remove_file(
                logs_dir(&self.runtime_root).join(format!("{session_id}.{suffix}")),
            );
        }
        let log_start = fs::metadata(&log_file).map(|m| m.len()).unwrap_or(0);
        let log = OpenOptions::new()
            .create(true)
            .append(true)
            .open(&log_file)
            .map_err(|e| format!("open {}: {e}", log_file.display()))?;
        let stderr = log
            .try_clone()
            .map_err(|e| format!("clone log handle: {e}"))?;
        let program = self
            .daemon
            .program
            .clone()
            .or_else(|| std::env::var_os("BAKU_DAEMON_BIN").map(PathBuf::from))
            .unwrap_or_else(|| PathBuf::from("ba-daemon"));
        let mut command = Command::new(&program);
        if let Some(lib_dir) = fs::canonicalize(&program)
            .unwrap_or_else(|_| program.clone())
            .parent()
            .and_then(Path::parent)
            .map(|p| p.join("lib"))
            .filter(|p| p.is_dir())
        {
            #[cfg(target_os = "linux")]
            let var = "LD_LIBRARY_PATH";
            #[cfg(target_os = "macos")]
            let var = "DYLD_LIBRARY_PATH";
            #[cfg(any(target_os = "linux", target_os = "macos"))]
            {
                let mut paths: Vec<PathBuf> = std::env::var_os(var)
                    .map(|v| std::env::split_paths(&v).collect())
                    .unwrap_or_default();
                if !paths.contains(&lib_dir) {
                    paths.push(lib_dir);
                    if let Ok(joined) = std::env::join_paths(paths) {
                        command.env(var, joined);
                    }
                }
            }
        }
        command
            .env_remove("BAKU_EXTENSIONS")
            .env_remove("BAKU_NO_DEFAULT_EXTENSIONS")
            .env_remove("BAKU_DISABLE_EXTENSIONS")
            .env_remove("BAKU_EXTENSIONS_PROJECT");
        command.args(&self.daemon.args);
        command
            .arg("--socket")
            .arg(&socket)
            .arg("--session")
            .arg(session_id)
            .arg("--idle-shutdown")
            .arg(self.config.idle_shutdown_secs.to_string());
        let gpu = self.gpu_enabled();
        if gpu {
            command.arg("--gpu");
        }
        let cache = ShaderCache::resolve(&self.config, &self.runtime_root);
        command
            .env("BAKU_TOKEN", &token)
            .env("BAKU_GPU", if gpu { "1" } else { "0" })
            .env(
                platform::ENV_GPU_REASON,
                if gpu {
                    "requested by the caller (--gpu)"
                } else {
                    "requested GPU-free by the caller (--no-gpu)"
                },
            )
            .env("BAKU_CACHE_DIR", &cache.root)
            .env(
                "BAKU_SHADER_CACHE_SIZE",
                self.config.shader_cache_size.to_string(),
            )
            .env("BAKU_RUNTIME_DIR", &self.runtime_root)
            .env(
                "BAKU_IDLE_SHUTDOWN_SECS",
                self.config.idle_shutdown_secs.to_string(),
            )
            .env("BAKU_SESSION", session_id);
        for (key, value) in &self.daemon.env {
            command.env(key, value);
        }
        command
            .stdin(Stdio::null())
            .stdout(Stdio::from(log))
            .stderr(Stdio::from(stderr));
        #[cfg(unix)]
        {
            use std::os::unix::process::CommandExt;
            // SAFETY: setsid is called in the forked child before exec.
            unsafe {
                command.pre_exec(|| {
                    if libc::setsid() == -1 {
                        return Err(io::Error::last_os_error());
                    }
                    Ok(())
                });
            }
        }
        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            const DETACHED_PROCESS: u32 = 0x0000_0008;
            const CREATE_NEW_PROCESS_GROUP: u32 = 0x0000_0200;
            command.creation_flags(DETACHED_PROCESS | CREATE_NEW_PROCESS_GROUP);
        }
        let mut child = command
            .spawn()
            .map_err(|e| format!("spawn {}: {e}", program.display()))?;
        {
            let socket = socket.clone();
            let token = token.clone();
            boot::wait_ready(&mut child, &log_file, log_start, SILENCE_LIMIT, || {
                socket.exists() && rpc_ping_ok(&socket, Some(&token))
            })
            .map_err(|e| format!("daemon boot: {e}"))?;
        }
        let _ = std::thread::spawn(move || {
            let _ = child.wait();
        });
        let pong = rpc_value(&socket, Some(&token), "session.ping", json!({})).unwrap_or(Value::Null);
        let record = SessionRecord {
            session_id: session_id.to_string(),
            socket_path: socket,
            token,
            started_at: now_secs_f64(),
            log_file,
            last_snapshot_path: self.last_snapshot_path(session_id),
            protocol: pong
                .get("protocol")
                .and_then(Value::as_u64)
                .map_or(0, |v| v as u32),
        };
        self.write_record(&record)
    }

    fn terminate_daemon(&self, session_id: &str) -> Result<(), String> {
        let life = self.life_lock_path(session_id)?;
        if probe(&life).is_alive() {
            let _ = signal(&life, KILL);
            wait_gone(&life, Instant::now() + Duration::from_secs(5));
        }
        Ok(())
    }

    /// Stop a session and clean its files.
    pub fn stop(&self, session_id: &str) -> Result<bool, String> {
        validate_session_id(session_id).map_err(|e| e.to_string())?;
        let life = self.life_lock_path(session_id)?;
        let old_pid = probe(&life).pid();
        let alive = probe(&life).is_alive();
        if alive {
            if let Some(record) = self.read_record(session_id) {
                let _ = rpc_value(&record.socket_path, Some(&record.token), "session.shutdown", json!({}));
            }
            if !wait_gone(&life, Instant::now() + Duration::from_secs(5)) {
                let _ = signal(&life, TERM);
                if !wait_gone(&life, Instant::now() + Duration::from_secs(2)) {
                    let _ = signal(&life, KILL);
                    wait_gone(&life, Instant::now() + Duration::from_secs(5));
                }
            }
        }
        if let Ok(socket) = self.socket_path(session_id) {
            let _ = fs::remove_file(socket);
        }
        if let Ok(mut map) = self.snapshots.lock() {
            map.remove(session_id);
        }
        self.remove_record(session_id);
        if let Ok(lock) = self.lock_path(session_id) {
            let _ = fs::remove_file(lock);
        }
        self.remove_scratch_dirs(session_id, &[]);
        if let Some(pid) = old_pid {
            let suffix = format!("-{pid}.bin");
            for entry in fs::read_dir(self.scratch()).into_iter().flatten().flatten() {
                let name = entry.file_name().to_string_lossy().into_owned();
                if name.starts_with("mesh-") && name.ends_with(&suffix) {
                    let _ = fs::remove_file(entry.path());
                }
            }
        }
        if !probe(&life).is_alive() {
            let _ = fs::remove_file(&life);
        }
        Ok(alive)
    }

    /// Run one command, starting or recovering the session as needed.
    pub fn call(&self, session_id: &str, cmd: &str, params: Value) -> Result<Value, String> {
        validate_session_id(session_id).map_err(|e| e.to_string())?;
        let started_at = Instant::now();
        let life = self.life_lock_path(session_id)?;
        let liveness = probe(&life);
        let old_pid = liveness.pid();
        let mut replaced = false;
        let mut original_error: Option<String> = None;
        if let Some(record) = self.read_record(session_id) {
            if liveness.is_alive() {
                if let Ok(()) = self.ping_record(&record, session_id).map(|_| ()) {
                    if let Some(path) = &record.last_snapshot_path {
                        if let Ok(mut map) = self.snapshots.lock() {
                            map.insert(session_id.to_string(), path.clone());
                        }
                    }
                    let mut client = super::client::Client::connect(
                        &record.socket_path,
                        Some(record.token.clone()),
                    )
                    .map_err(|e| format!("{e:?}"))?;
                    let result = call_client(&mut client, cmd, params.clone())?;
                    self.track_snapshot(session_id, cmd, &params, &result);
                    return Ok(result);
                }
                let _ = signal(&life, KILL);
                wait_gone(&life, Instant::now() + Duration::from_secs(5));
                original_error = Some("previous daemon was alive but unresponsive".into());
            } else {
                original_error = Some("previous daemon was not running (stale registry/socket)".into());
            }
            if let Some(path) = &record.last_snapshot_path {
                let resolved = std::path::absolute(path).unwrap_or_else(|_| path.clone());
                if let Ok(mut map) = self.snapshots.lock() {
                    map.insert(session_id.to_string(), resolved);
                }
            }
            self.adopt_crash_snapshot(session_id);
            self.cleanup_files(&record, true);
            replaced = true;
        } else {
            if liveness.is_alive() {
                return Err(format!(
                    "session {session_id} is held by a daemon without a record"
                ));
            }
            if let Ok(socket) = self.socket_path(session_id)
                && socket.exists()
            {
                let _ = fs::remove_file(socket);
            }
            if self.adopt_crash_snapshot(session_id) {
                replaced = true;
                original_error = Some(
                    "previous daemon's record was pruned; its snapshot was adopted".into(),
                );
            }
        }
        self.start_internal(session_id)?;
        let record = self
            .read_record(session_id)
            .ok_or_else(|| format!("session {session_id} has no record after start"))?;
        let mut client = super::client::Client::connect(&record.socket_path, Some(record.token.clone()))
            .map_err(|e| format!("{e:?}"))?;
        let (restored, restore_error) = if replaced {
            self.restore_snapshot(&mut client, session_id)
        } else {
            (None, None)
        };
        let result = call_client(&mut client, cmd, params.clone())?;
        self.track_snapshot(session_id, cmd, &params, &result);
        if replaced {
            let new_pid = probe(&life).pid();
            let recovery = json!({
                "session_id": session_id,
                "old_pid": old_pid,
                "new_pid": new_pid,
                "cause": "crash",
                "recovery_ms": started_at.elapsed().as_secs_f64() * 1000.0,
                "original_error": original_error,
                "restored_snapshot": restored,
                "restore_error": restore_error,
            });
            Ok(attach_recovery(result, Some(recovery)))
        } else {
            Ok(result)
        }
    }
}

fn attach_recovery(result: Value, recovery: Option<Value>) -> Value {
    let Some(recovery) = recovery else {
        return result;
    };
    let mut map = match result {
        Value::Object(map) => map,
        other => {
            let mut map = serde_json::Map::new();
            map.insert("result".into(), other);
            map
        }
    };
    map.insert("_recovered".into(), Value::Bool(true));
    map.insert("_recovery".into(), recovery);
    Value::Object(map)
}

fn call_client(
    client: &mut super::client::Client,
    cmd: &str,
    params: Value,
) -> Result<Value, String> {
    let reply = client.call(cmd, params).map_err(|e| format!("{e:?}"))?;
    if let Some(error) = reply.error {
        return Err(format!("{}: {}", error.code, error.message));
    }
    Ok(reply.result)
}

fn rpc_ping_ok(socket: &Path, token: Option<&str>) -> bool {
    rpc_value(socket, token, "session.ping", json!({}))
        .is_ok_and(|v| v.get("pong").and_then(Value::as_bool) == Some(true))
}

fn rpc_value(socket: &Path, token: Option<&str>, cmd: &str, params: Value) -> Result<Value, String> {
    let mut client = super::client::Client::connect(socket, token.map(str::to_string))
        .map_err(|e| format!("{e:?}"))?;
    call_client(&mut client, cmd, params)
}
