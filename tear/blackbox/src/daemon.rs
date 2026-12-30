//! Real `ba-daemon` lifecycle manager with zero internal Baku crate imports.
//!
//! Supports both `Launch::Direct` (spawning `ba-daemon` directly with explicit
//! flags) and `Launch::Supervised` (starting through `ba --session <id> daemon
//! start` / `session.ping`, exercising the real CLI supervisor end to end).

use crate::locks::{
    is_flock_held, life_lock_path, lock_holder_pid, process_alive, send_signal,
    session_record_path, socket_path_for, wait_lock_gone,
};
use crate::sandbox::{Sandbox, SandboxOpts};
use crate::wire::{Bku1Client, Client};
use serde::{Deserialize, Serialize};
use serde_json::json;
use std::fs::{self, File};
use std::path::{Path, PathBuf};
use std::process::{Child, Stdio};
use std::time::{Duration, Instant};
use tear_host::Failure;

/// Default boot readiness budget (matches Baku's 30 s `SILENCE_LIMIT`, reset on log growth).
pub const BOOT_SILENCE_LIMIT: Duration = Duration::from_secs(30);

/// On-disk session record written by Baku's supervisor at `<rt>/sessions/<id>.json`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SessionRecord {
    pub session_id: String,
    pub socket_path: PathBuf,
    #[serde(default)]
    pub token: String,
    #[serde(default)]
    pub started_at: f64,
    #[serde(default)]
    pub log_file: PathBuf,
    #[serde(default)]
    pub last_snapshot_path: Option<PathBuf>,
    #[serde(default)]
    pub protocol: u32,
}

/// How a [`Daemon`] is launched.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Launch {
    /// Spawn `ba-daemon` directly with `--socket`, `--session`, `--no-idle`/`--idle-shutdown`.
    Direct,
    /// Start via `ba --session <id> session.ping` (exercises the real supervisor).
    Supervised,
}

/// Options for starting a [`Daemon`].
#[derive(Clone, Debug)]
pub struct DaemonOpts {
    pub session: String,
    pub launch: Launch,
    pub gpu: bool,
    pub idle_shutdown_secs: Option<u64>,
    pub park_on_idle: bool,
    pub token: Option<String>,
    pub max_jobs: Option<usize>,
    pub socket_override: Option<PathBuf>,
    pub extra_args: Vec<String>,
    pub extra_env: Vec<(String, String)>,
}

impl DaemonOpts {
    #[must_use]
    pub fn direct(session: &str) -> Self {
        Self {
            session: session.to_owned(),
            launch: Launch::Direct,
            gpu: false,
            idle_shutdown_secs: None,
            park_on_idle: false,
            token: None,
            max_jobs: None,
            socket_override: None,
            extra_args: Vec::new(),
            extra_env: Vec::new(),
        }
    }

    #[must_use]
    pub fn supervised(session: &str) -> Self {
        Self {
            launch: Launch::Supervised,
            ..Self::direct(session)
        }
    }

    #[must_use]
    pub fn gpu(mut self, on: bool) -> Self {
        self.gpu = on;
        self
    }

    #[must_use]
    pub fn idle_shutdown(mut self, secs: u64) -> Self {
        self.idle_shutdown_secs = Some(secs);
        self
    }

    #[must_use]
    pub fn park_on_idle(mut self, on: bool) -> Self {
        self.park_on_idle = on;
        self
    }

    #[must_use]
    pub fn token(mut self, token: impl Into<String>) -> Self {
        self.token = Some(token.into());
        self
    }

    #[must_use]
    pub fn max_jobs(mut self, n: usize) -> Self {
        self.max_jobs = Some(n);
        self
    }

    #[must_use]
    pub fn socket(mut self, path: PathBuf) -> Self {
        self.socket_override = Some(path);
        self
    }

    #[must_use]
    pub fn arg(mut self, a: impl Into<String>) -> Self {
        self.extra_args.push(a.into());
        self
    }

    #[must_use]
    pub fn env(mut self, k: impl Into<String>, v: impl Into<String>) -> Self {
        self.extra_env.push((k.into(), v.into()));
        self
    }
}

fn fail(msg: impl Into<String>) -> Failure {
    Failure::assert("harness@daemon", msg)
}

/// Handle to a real `ba-daemon` running inside a [`Sandbox`].
pub struct Daemon {
    /// Owned sandbox when started via [`Daemon::start_isolated`]; `None` when
    /// started inside a caller-owned sandbox via [`Daemon::start_in`].
    owned_sandbox: Option<Sandbox>,
    runtime_dir: PathBuf,
    ba_bin: PathBuf,
    stop_env: Vec<(String, PathBuf)>,
    session: String,
    launch: Launch,
    socket: PathBuf,
    lock: PathBuf,
    record: PathBuf,
    log: PathBuf,
    token: Option<String>,
    pid: u32,
    pids: Vec<u32>,
    child: Option<Child>,
    finished: bool,
}

impl Daemon {
    /// Start a daemon in a brand-new isolated [`Sandbox`].
    pub fn start_isolated(opts: DaemonOpts) -> Result<Self, Failure> {
        let sb = Sandbox::with_opts(
            &opts.session,
            SandboxOpts {
                gpu: opts.gpu,
                ..SandboxOpts::default()
            },
        )
        .map_err(|e| fail(format!("{e:#}")))?;
        let mut d = Self::start_in(&sb, opts)?;
        d.owned_sandbox = Some(sb);
        Ok(d)
    }

    /// Start a daemon inside an existing [`Sandbox`].
    pub fn start_in(sb: &Sandbox, opts: DaemonOpts) -> Result<Self, Failure> {
        if opts.gpu && !crate::env::gpu_enabled() {
            return Err(fail("GPU daemon requested without BA_TEAR_GPU=1"));
        }
        let runtime_dir = sb.runtime_dir.clone();
        let socket = opts
            .socket_override
            .clone()
            .unwrap_or_else(|| socket_path_for(&runtime_dir, &opts.session));
        if let Some(parent) = socket.parent() {
            fs::create_dir_all(parent).map_err(|e| fail(e.to_string()))?;
        }
        let lock = life_lock_path(&runtime_dir, &opts.session);
        let record = session_record_path(&runtime_dir, &opts.session);
        let log = sb.logs_dir.join(format!("{}.log", opts.session));

        let mut d = Self {
            owned_sandbox: None,
            runtime_dir,
            ba_bin: sb.bins.ba.clone(),
            stop_env: vec![
                ("HOME".into(), sb.home.clone()),
                ("XDG_CONFIG_HOME".into(), sb.config_home.clone()),
                ("BAKU_STATE_DIR".into(), sb.state_dir.clone()),
                ("BAKU_RUNTIME_DIR".into(), sb.runtime_dir.clone()),
                ("BAKU_DAEMON_BIN".into(), sb.bins.daemon.clone()),
            ]
            .into_iter()
            .chain(
                sb.bins
                    .bin_dir
                    .parent()
                    .map(|p| p.join("lib"))
                    .filter(|d| d.join("libba_ffi.so").is_file() || d.join("libba_ffi.dylib").is_file())
                    .map(|d| {
                        let var = if cfg!(target_os = "macos") {
                            "DYLD_LIBRARY_PATH"
                        } else {
                            "LD_LIBRARY_PATH"
                        };
                        (var.to_owned(), d)
                    }),
            )
            .collect(),
            session: opts.session.clone(),
            launch: opts.launch,
            socket: socket.clone(),
            lock,
            record,
            log: log.clone(),
            token: opts.token.clone(),
            pid: 0,
            pids: Vec::new(),
            child: None,
            finished: false,
        };

        match opts.launch {
            Launch::Direct => {
                let log_f = File::create(&log).map_err(|e| fail(e.to_string()))?;
                let log_f2 = log_f.try_clone().map_err(|e| fail(e.to_string()))?;
                let mut cmd = sb.daemon_cmd();
                cmd.arg("--socket")
                    .arg(&socket)
                    .arg("--session")
                    .arg(&opts.session);
                if let Some(ref cfg) = sb.config_file {
                    cmd.arg("--config").arg(cfg);
                }
                match opts.idle_shutdown_secs {
                    None => {
                        cmd.arg("--no-idle");
                    }
                    Some(secs) => {
                        cmd.arg("--idle-shutdown").arg(secs.to_string());
                    }
                }
                if opts.park_on_idle {
                    cmd.arg("--park-on-idle");
                }
                cmd.arg(if opts.gpu { "--gpu" } else { "--no-gpu" });
                if let Some(ref tok) = opts.token {
                    cmd.arg("--token").arg(tok);
                }
                if let Some(max_jobs) = opts.max_jobs {
                    cmd.arg("--max-jobs").arg(max_jobs.to_string());
                }
                cmd.args(&opts.extra_args);
                for (k, v) in &opts.extra_env {
                    cmd.env(k, v);
                }
                cmd.stdin(Stdio::null())
                    .stdout(Stdio::from(log_f))
                    .stderr(Stdio::from(log_f2));
                let child = cmd
                    .spawn()
                    .map_err(|e| fail(format!("spawn ba-daemon: {e}")))?;
                d.pid = child.id();
                d.pids.push(d.pid);
                d.child = Some(child);
                d.wait_ready(BOOT_SILENCE_LIMIT)?;
                d.refresh();
            }
            Launch::Supervised => {
                let mut cmd = sb.ba_cmd();
                cmd.args(["--session", &opts.session, "--daemon"]);
                if let Some(secs) = opts.idle_shutdown_secs {
                    cmd.arg("--idle-shutdown").arg(secs.to_string());
                } else {
                    cmd.args(["--idle-shutdown", "0"]);
                }
                cmd.args(&opts.extra_args);
                cmd.arg("session.ping");
                for (k, v) in &opts.extra_env {
                    cmd.env(k, v);
                }
                let out = crate::cli::run_command(cmd, None, Duration::from_secs(60))
                    .map_err(|e| fail(format!("supervised start: {e:#}")))?;
                if !out.success() {
                    return Err(fail(format!("supervised start failed:\n{}", out.summary())));
                }
                d.refresh();
                if d.pid == 0 {
                    return Err(fail(format!(
                        "supervised daemon reported no live lock holder at {}",
                        d.lock.display()
                    )));
                }
            }
        }
        Ok(d)
    }

    fn wait_ready(&mut self, silence_limit: Duration) -> Result<(), Failure> {
        let mut last_log_len = 0u64;
        let mut last_progress = Instant::now();
        let hard_deadline = Instant::now() + Duration::from_secs(120);
        loop {
            if let Some(ref mut ch) = self.child
                && let Ok(Some(st)) = ch.try_wait()
            {
                return Err(fail(format!(
                    "ba-daemon exited before ready ({st:?}); log:\n{}",
                    self.log_text()
                )));
            }
            let cur_len = fs::metadata(&self.log).map_or(0, |m| m.len());
            if cur_len > last_log_len {
                last_log_len = cur_len;
                last_progress = Instant::now();
            }
            if fs::symlink_metadata(&self.socket).is_ok() {
                let tok = self.token.clone().filter(|t| !t.is_empty());
                if let Ok(mut c) = Client::connect(&self.socket, tok) {
                    c.set_timeout(Duration::from_secs(5));
                    if c.call("session.ping", json!({})).is_ok_and(|r| r.is_ok()) {
                        return Ok(());
                    }
                }
            }
            let now = Instant::now();
            if now.duration_since(last_progress) >= silence_limit || now >= hard_deadline {
                return Err(fail(format!(
                    "ba-daemon did not become ready on {}; log:\n{}",
                    self.socket.display(),
                    self.log_text()
                )));
            }
            std::thread::sleep(Duration::from_millis(10));
        }
    }

    /// Refresh PID, socket, token, and log path from the life-lock and session record.
    pub fn refresh(&mut self) {
        if let Ok(text) = fs::read_to_string(&self.record)
            && let Ok(rec) = serde_json::from_str::<SessionRecord>(&text)
        {
            self.socket = rec.socket_path;
            if !rec.token.is_empty() {
                self.token = Some(rec.token);
            }
            if !rec.log_file.as_os_str().is_empty() {
                self.log = rec.log_file;
            }
        }
        if let Some(pid) = lock_holder_pid(&self.lock) {
            self.pid = pid;
            if !self.pids.contains(&pid) {
                self.pids.push(pid);
            }
        }
    }

    #[must_use]
    pub fn sandbox(&self) -> Option<&Sandbox> {
        self.owned_sandbox.as_ref()
    }

    #[must_use]
    pub fn session(&self) -> &str {
        &self.session
    }

    #[must_use]
    pub fn launch(&self) -> Launch {
        self.launch
    }

    #[must_use]
    pub fn pid(&self) -> u32 {
        self.pid
    }

    #[must_use]
    pub fn pids(&self) -> &[u32] {
        &self.pids
    }

    #[must_use]
    pub fn socket(&self) -> &Path {
        &self.socket
    }

    #[must_use]
    pub fn token(&self) -> Option<&str> {
        self.token.as_deref().filter(|t| !t.is_empty())
    }

    #[must_use]
    pub fn runtime_dir(&self) -> &Path {
        &self.runtime_dir
    }

    #[must_use]
    pub fn life_lock(&self) -> &Path {
        &self.lock
    }

    #[must_use]
    pub fn record_path(&self) -> &Path {
        &self.record
    }

    #[must_use]
    pub fn log_path(&self) -> &Path {
        &self.log
    }

    #[must_use]
    pub fn log_text(&self) -> String {
        fs::read_to_string(&self.log).unwrap_or_default()
    }

    #[must_use]
    pub fn alive(&self) -> bool {
        is_flock_held(&self.lock) || (self.pid != 0 && process_alive(self.pid))
    }

    /// Open a new v6 JSON-RPC [`Client`] connected to this daemon.
    #[cfg(unix)]
    pub fn client(&self) -> Result<Client, Failure> {
        Client::connect(&self.socket, self.token().map(str::to_owned))
    }

    /// Open a new `BKU1` binary-RPC [`Bku1Client`] connected to this daemon.
    #[cfg(unix)]
    pub fn bku1_client(&self) -> anyhow::Result<Bku1Client> {
        Bku1Client::connect(&self.socket, None)
    }

    /// Run **M-ALL-1**: verify the daemon is alive and answers `session.ping`.
    pub fn ping(&mut self) -> Result<(), Failure> {
        let mut c = self.client()?;
        c.set_timeout(Duration::from_secs(15));
        let _ = c.call("session.ping", json!({}))?.expect_ok("M-ALL-1")?;
        Ok(())
    }

    /// Send a Unix signal to this daemon's exact PID.
    #[cfg(unix)]
    pub fn signal(&self, sig: i32) -> bool {
        if let Some(pid) = lock_holder_pid(&self.lock) {
            send_signal(pid, sig)
        } else if self.pid != 0 {
            send_signal(self.pid, sig)
        } else {
            false
        }
    }

    /// SIGKILL this daemon immediately (simulating a hard crash) and reap it if direct.
    #[cfg(unix)]
    pub fn kill_hard(&mut self) {
        let _ = self.signal(libc::SIGKILL);
        if let Some(mut ch) = self.child.take() {
            let _ = ch.kill();
            let _ = ch.wait();
        }
        let _ = wait_lock_gone(&self.lock, Duration::from_secs(5));
    }

    /// Wait for the daemon to exit on its own (e.g. after `SIGTERM` or idle timeout).
    pub fn wait_exit(&mut self, timeout: Duration) -> bool {
        let deadline = Instant::now() + timeout;
        if let Some(ref mut ch) = self.child {
            loop {
                if matches!(ch.try_wait(), Ok(Some(_))) {
                    self.child = None;
                    let rem = deadline.saturating_duration_since(Instant::now());
                    return wait_lock_gone(&self.lock, rem);
                }
                if Instant::now() >= deadline {
                    return false;
                }
                std::thread::sleep(Duration::from_millis(10));
            }
        }
        wait_lock_gone(&self.lock, timeout)
    }

    /// Gracefully stop the daemon and verify **M-ALL-3** (no leaked process, lock,
    /// socket, session record, or per-PID scratch artifacts).
    pub fn finish(&mut self) -> Result<(), Failure> {
        if self.finished {
            return Ok(());
        }
        self.finished = true;
        let stopped: Result<(), Failure> = match self.launch {
            Launch::Supervised => {
                let mut cmd = if let Some(ref sb) = self.owned_sandbox {
                    sb.ba_cmd()
                } else {
                    let mut c = std::process::Command::new(&self.ba_bin);
                    for (k, _) in std::env::vars_os() {
                        if let Some(ks) = k.to_str()
                            && crate::env::is_scrubbed_env_key(ks)
                        {
                            c.env_remove(&k);
                        }
                    }
                    for (k, v) in &self.stop_env {
                        c.env(k, v);
                    }
                    c
                };
                cmd.args(["--session", &self.session, "daemon", "stop"]);
                match crate::cli::run_command(cmd, None, Duration::from_secs(20)) {
                    Ok(out) if out.success() => Ok(()),
                    Ok(out) => Err(Failure::assert("M-ALL-3@stop", out.summary())),
                    Err(e) => Err(Failure::assert("M-ALL-3@stop", format!("{e:#}"))),
                }
            }
            Launch::Direct => {
                if self.alive() {
                    self.client().and_then(|mut c| {
                        c.call("session.shutdown", json!({}))?
                            .expect_ok("M-ALL-3@stop")
                            .map(|_| ())
                    })
                } else {
                    Ok(())
                }
            }
        };
        let _ = wait_lock_gone(&self.lock, Duration::from_secs(20));
        self.reap(Duration::from_secs(10));
        stopped?;
        self.check_leaks()
    }

    fn reap(&mut self, grace: Duration) {
        let Some(mut ch) = self.child.take() else {
            return;
        };
        let deadline = Instant::now() + grace;
        while matches!(ch.try_wait(), Ok(None)) && Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(10));
        }
        if matches!(ch.try_wait(), Ok(None)) {
            let _ = ch.kill();
        }
        let _ = ch.wait();
    }

    /// Return any surviving artifacts violating **M-ALL-3**.
    #[must_use]
    pub fn leaks(&self) -> Vec<(&'static str, String)> {
        let mut out = Vec::new();
        if is_flock_held(&self.lock) {
            out.push((
                "process",
                format!(
                    "{} is still held (pid={:?})",
                    self.lock.display(),
                    lock_holder_pid(&self.lock)
                ),
            ));
        } else if self.lock.exists() {
            out.push((
                "lock-file",
                format!("{} survives clean exit", self.lock.display()),
            ));
        }
        if fs::symlink_metadata(&self.socket).is_ok() {
            out.push(("socket", format!("{} still exists", self.socket.display())));
        }
        if self.launch == Launch::Supervised && self.record.exists() {
            out.push(("record", format!("{} still exists", self.record.display())));
        }
        let scratch = self.runtime_dir.join("scratch");
        for &pid in &self.pids {
            let dir = scratch.join(format!("{}-{pid}", self.session));
            if dir.exists() {
                out.push(("scratch", format!("{} still exists", dir.display())));
            }
            let suffix = format!("-{pid}.bin");
            if let Ok(entries) = fs::read_dir(&scratch) {
                for e in entries.flatten() {
                    let name = e.file_name().to_string_lossy().into_owned();
                    if name.starts_with("mesh-") && name.ends_with(&suffix) {
                        out.push(("shm", format!("{} still exists", e.path().display())));
                    }
                }
            }
        }
        out
    }

    /// Fail with `M-ALL-3@<kind>` if any leak is present.
    pub fn check_leaks(&self) -> Result<(), Failure> {
        let leaks = self.leaks();
        match leaks.first() {
            None => Ok(()),
            Some((kind, _)) => Err(Failure::assert(
                format!("M-ALL-3@{kind}"),
                leaks
                    .iter()
                    .map(|(k, m)| format!("{k}: {m}"))
                    .collect::<Vec<_>>()
                    .join("; "),
            )),
        }
    }
}

impl Drop for Daemon {
    fn drop(&mut self) {
        if !self.finished {
            #[cfg(unix)]
            {
                let _ = crate::locks::signal_lock_holders(&self.lock, libc::SIGKILL);
            }
            self.reap(Duration::from_millis(200));
            let _ = wait_lock_gone(&self.lock, Duration::from_secs(2));
        }
    }
}
