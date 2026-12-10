//! [`Daemon`]: one real `ba-daemon` per trial, isolated in the trial's data dir.
//!
//! Layout under the trial's folder [`trial_dir`], `/tmp/ba-tear-<uid>/<fnv64>`: `rt/` (the runtime
//! folder: sessions with their records and life locks, sockets, logs, locks), `config.json`
//! (BLENDER_AGENT_CONFIG), `xdg/{config,data,state,run,cache}`, `logs/<session>.log` (direct
//! spawns) and `owner` (the data dir of the tear run it belongs to). The folder is short by
//! construction, so the supervisor's socket path (`rt/s/<fnv64>.sock` for long session names)
//! fits the Unix limit whatever TMPDIR, and with it tear's data dir, is.
//!
//! A trial's folder is removed only after every daemon whose life lock is in it has stopped
//! ([`remove_trial_dir`]): at Drop, and when a trial reuses the folder. A host tear kills (a host
//! timeout kills its process group) runs no Drop, and supervised daemons run in sessions of
//! their own, so each host process has a watchdog outside its group ([`start_trial_watchdog`])
//! that does it for that host's folders once the host is gone. A host's first trial also clears
//! the folders of runs that ended.
//!
//! Two ways to start ([`Launch`]): `Direct` spawns ba-daemon with explicit flags (`--no-idle` or
//! `--idle-shutdown N`, `--gpu` only when asked and BA_TEAR_GPU=1) from a dedicated long-lived
//! thread with PR_SET_PDEATHSIG=SIGKILL, so the daemon dies with the host; `Supervisor` starts it
//! through `ba_supervisor::SessionManager` (runtime dir = the trial's, daemon program =
//! $BA_TEAR_BIN_DIR/ba-daemon) for lifecycle and recovery tests; the supervisor setsid()s its
//! daemons, so every PID it reports is recorded and killed on Drop.
//!
//! A non-GPU daemon gets the trial's own cache dir; a GPU daemon keeps the normal persistent
//! shader cache (a cold EEVEE compile is ~45 s).
//!
//! [`Daemon::finish`] stops the daemon the documented way (`session.shutdown` direct,
//! `SessionManager::stop` supervised) and checks **M-ALL-3**: its life lock is released (no
//! daemon of the session runs) and its file gone, its socket, session record and
//! `rt/scratch/<session>-<pid>` dirs (snapshots) and `mesh-*-<pid>.bin` buffers are
//! gone, and the supervisors' lock file isn't held. A leak is a failure, never a cleanup. Drop
//! only cleans (SIGKILL to the life lock's holder through `ba_supervisor::signal`; files removed).

use super::client::Client;
use ba_protocol::{BaConfig, GpuMode};
use ba_supervisor::{
    DaemonLauncher, SessionManager, ShaderCache, Signalled, life_lock_path, probe,
    resolve_runtime_root, signal, socket_path_for, validate_session_id, wait_gone,
};
use serde_json::json;
use std::os::unix::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::mpsc::{self, Sender};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};
use tear_host::{Failure, HostCtx};

pub const SESSION_PREFIX: &str = "teartest-";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Launch {
    Direct,
    Supervisor,
}

#[derive(Clone, Debug)]
pub struct DaemonOpts {
    /// Session id suffix: the session is `teartest-<name>`; also the trial subdir.
    pub name: String,
    pub launch: Launch,
    /// Initialise Blender's GPU (refused unless BA_TEAR_GPU=1).
    pub gpu: bool,
    /// None: idle shutdown disabled (`--no-idle`); Some(n): `--idle-shutdown n`.
    pub idle_shutdown_secs: Option<u64>,
    /// Direct spawns only: require this request token (`--token`). Supervised daemons always
    /// get the supervisor's random token, which [`Daemon::client`] sends.
    pub token: Option<String>,
    pub boot_timeout: Duration,
}

impl DaemonOpts {
    pub fn direct(name: &str) -> Self {
        Self {
            name: name.into(),
            launch: Launch::Direct,
            gpu: false,
            idle_shutdown_secs: None,
            token: None,
            boot_timeout: Duration::from_secs(120),
        }
    }

    pub fn supervised(name: &str) -> Self {
        Self {
            launch: Launch::Supervisor,
            ..Self::direct(name)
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
    pub fn token(mut self, token: &str) -> Self {
        self.token = Some(token.into());
        self
    }
}

/// $BA_TEAR_BIN_DIR (tear/run.sh sets it to the release folder with ba and ba-daemon).
pub fn bin_dir() -> Result<PathBuf, Failure> {
    std::env::var_os("BA_TEAR_BIN_DIR")
        .map(PathBuf::from)
        .ok_or_else(|| {
            Failure::assert(
                "harness",
                "BA_TEAR_BIN_DIR is unset: run through tear/run.sh",
            )
        })
}

/// True when the run may start GPU daemons (tear/run.sh --gpu).
pub fn gpu_allowed() -> bool {
    std::env::var("BA_TEAR_GPU").as_deref() == Ok("1")
}

/// Where trial folders live: short and fixed (test scaffolding, never ba runtime state).
fn trials_base() -> PathBuf {
    // SAFETY: geteuid has no preconditions.
    PathBuf::from(format!("/tmp/ba-tear-{}", unsafe { libc::geteuid() }))
}

/// This host process's token, recorded in every trial folder it makes (`host`), once its
/// watchdog runs.
static HOST: OnceLock<String> = OnceLock::new();
/// The write end of the watchdog's pipe: open exactly as long as this process lives.
static WATCHDOG: OnceLock<std::io::PipeWriter> = OnceLock::new();

/// Starts this host process's watchdog: `ba-tear --trial-watchdog <token>` in a process group of
/// its own (tear's kill of the host's group misses it), reading a pipe only this process holds
/// open (both ends close-on-exec, so no daemon inherits it). When the host is gone, even
/// SIGKILLed, the pipe reaches EOF and the watchdog stops and removes the host's trial folders.
pub fn start_trial_watchdog() {
    let token = format!(
        "{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos())
    );
    let Ok((reader, writer)) = std::io::pipe() else {
        return;
    };
    let Ok(exe) = std::env::current_exe() else {
        return;
    };
    let spawned = Command::new(exe)
        .arg("--trial-watchdog")
        .arg(&token)
        .stdin(reader)
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .process_group(0)
        .spawn();
    if spawned.is_ok() {
        let _ = WATCHDOG.set(writer);
        let _ = HOST.set(token);
    }
}

/// The watchdog (`ba-tear --trial-watchdog <token>`): waits until its host is gone, then stops
/// and removes the host's trial folders.
pub fn run_trial_watchdog(token: &str) {
    let _ = std::io::copy(&mut std::io::stdin(), &mut std::io::sink());
    sweep_host_trials(token);
}

/// Stops and removes the trial folders the host with `token` made.
fn sweep_host_trials(token: &str) {
    for entry in std::fs::read_dir(trials_base())
        .into_iter()
        .flatten()
        .flatten()
    {
        if std::fs::read_to_string(entry.path().join("host")).is_ok_and(|host| host == token) {
            remove_trial_dir(&entry.path());
        }
    }
}

/// The tear run a trial belongs to: its data dir (tear removes it when the run ends).
fn trial_owner(ctx: &HostCtx) -> PathBuf {
    if ctx.data_dir.is_empty() {
        std::env::temp_dir().join(format!("ba-tear-{}", std::process::id()))
    } else {
        PathBuf::from(&ctx.data_dir)
    }
}

/// The trial's own folder for `name`, emptied: `/tmp/ba-tear-<uid>/<fnv64 of run, name, seed>`.
/// A host process's first call stops and removes what killed hosts left (see [`sweep_trials`]).
pub fn trial_dir(ctx: &HostCtx, name: &str) -> Result<PathBuf, Failure> {
    static SWEPT: std::sync::Once = std::sync::Once::new();
    let owner = trial_owner(ctx);
    SWEPT.call_once(|| sweep_trials(&owner));
    let key = format!("{}\0{name}\0{:x}", owner.display(), ctx.seed);
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for byte in key.bytes() {
        hash ^= u64::from(byte);
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    let dir = trials_base().join(format!("{hash:016x}"));
    let harness =
        |e: std::io::Error| Failure::assert("harness", format!("trial dir {}: {e}", dir.display()));
    if !remove_trial_dir(&dir) {
        return Err(Failure::assert(
            "harness",
            format!("{} still has a running daemon", dir.display()),
        ));
    }
    std::fs::create_dir_all(&dir).map_err(harness)?;
    std::fs::write(dir.join("owner"), owner.as_os_str().as_encoded_bytes()).map_err(harness)?;
    if let Some(host) = HOST.get() {
        std::fs::write(dir.join("host"), host).map_err(harness)?;
    }
    Ok(dir)
}

/// Stops and removes the trial folders of runs that ended (their data dir is gone) and of
/// `owner`'s run that a killed host left (its watchdog normally got them already). Folders of
/// other running tear runs are left alone; one being created (no owner yet) too.
fn sweep_trials(owner: &Path) {
    for entry in std::fs::read_dir(trials_base())
        .into_iter()
        .flatten()
        .flatten()
    {
        let Ok(recorded) = std::fs::read(entry.path().join("owner")) else {
            continue;
        };
        // SAFETY: the bytes were written from an OsStr by trial_dir on this platform.
        let recorded =
            PathBuf::from(unsafe { std::ffi::OsString::from_encoded_bytes_unchecked(recorded) });
        if recorded == owner || !recorded.exists() {
            remove_trial_dir(&entry.path());
        }
    }
}

/// Stops every daemon whose life lock is in the trial folder `dir` (SIGKILL to the lock holder,
/// then waits for the kernel to release the lock), and only then removes the folder, so no daemon
/// outlives its trial or runs on without its runtime folder. Leaves a folder whose lock is still
/// held in place and returns false.
pub fn remove_trial_dir(dir: &Path) -> bool {
    stop_then_remove(dir, true)
}

/// [`remove_trial_dir`]; `stop_first: false` is the planted order (the folder first) its test
/// shows wrong.
fn stop_then_remove(dir: &Path, stop_first: bool) -> bool {
    if !stop_first {
        let _ = std::fs::remove_dir_all(dir);
    }
    let sessions = dir.join("rt").join("sessions");
    for entry in std::fs::read_dir(&sessions).into_iter().flatten().flatten() {
        let lock = entry.path();
        if lock.extension().and_then(|e| e.to_str()) != Some("lock") {
            continue;
        }
        if let Ok(Signalled::Sent(_)) = signal(&lock, libc::SIGKILL) {
            wait_gone(&lock, Instant::now() + Duration::from_secs(5));
        }
        if probe(&lock).is_alive() {
            eprintln!(
                "ba-tear: {} is still held; leaving {}",
                lock.display(),
                dir.display()
            );
            return false;
        }
    }
    let _ = std::fs::remove_dir_all(dir);
    true
}

type Job = Box<dyn FnOnce() + Send>;

/// Runs `f` on one thread that lives as long as the host: PR_SET_PDEATHSIG fires when the
/// spawning *thread* exits, so spawning from a scoped round thread would kill the daemon early.
fn on_spawner<R: Send + 'static>(f: impl FnOnce() -> R + Send + 'static) -> R {
    static TX: OnceLock<Mutex<Sender<Job>>> = OnceLock::new();
    let tx = TX.get_or_init(|| {
        let (tx, rx) = mpsc::channel::<Job>();
        std::thread::Builder::new()
            .name("ba-tear-spawner".into())
            .spawn(move || {
                for job in rx {
                    job();
                }
            })
            .expect("spawn the spawner thread");
        Mutex::new(tx)
    });
    let (rtx, rrx) = mpsc::channel();
    tx.lock()
        .expect("spawner lock")
        .send(Box::new(move || {
            let _ = rtx.send(f());
        }))
        .expect("spawner alive");
    rrx.recv().expect("spawner answered")
}

pub struct Daemon {
    session: String,
    launch: Launch,
    dir: PathBuf,
    runtime_root: PathBuf,
    /// The session's life lock: held by its daemon for as long as it runs.
    lock: PathBuf,
    socket: PathBuf,
    token: Option<String>,
    log: PathBuf,
    pid: u32,
    pids: Vec<u32>,
    child: Option<Child>,
    manager: Option<SessionManager>,
    finished: bool,
}

fn fail(msg: impl Into<String>) -> Failure {
    Failure::assert("daemon-start", msg)
}

fn tail(path: &Path) -> String {
    let s = std::fs::read_to_string(path).unwrap_or_default();
    let n = s.len().saturating_sub(2000);
    s[s.char_indices()
        .map(|(i, _)| i)
        .find(|&i| i >= n)
        .unwrap_or(0)..]
        .to_string()
}

impl Daemon {
    /// Starts a daemon for this trial and waits until it answers session.ping.
    pub fn start(ctx: &HostCtx, opts: DaemonOpts) -> Result<Daemon, Failure> {
        let session = format!("{SESSION_PREFIX}{}", opts.name);
        validate_session_id(&session).map_err(|e| fail(e.to_string()))?;
        if opts.gpu && !gpu_allowed() {
            return Err(fail(
                "a GPU daemon was asked for without BA_TEAR_GPU=1 (tear/run.sh --gpu)",
            ));
        }
        let bin = bin_dir()?.join("ba-daemon");
        let dir = trial_dir(ctx, &opts.name)?;
        let runtime_root = resolve_runtime_root(Some(&dir.join("rt")));
        let socket = socket_path_for(&runtime_root, &session);
        let config = dir.join("config.json");
        let xdg = dir.join("xdg");
        for sub in ["config", "data", "state", "run", "cache"] {
            std::fs::create_dir_all(xdg.join(sub)).map_err(|e| fail(e.to_string()))?;
        }
        let _ = std::fs::set_permissions(
            xdg.join("run"),
            std::os::unix::fs::PermissionsExt::from_mode(0o700),
        );
        let cache = if opts.gpu {
            ShaderCache::resolve(&BaConfig::default()).root
        } else {
            xdg.join("cache")
        };
        let env: Vec<(&str, PathBuf)> = vec![
            ("BLENDER_AGENT_CONFIG", config.clone()),
            ("XDG_CONFIG_HOME", xdg.join("config")),
            ("XDG_DATA_HOME", xdg.join("data")),
            ("XDG_STATE_HOME", xdg.join("state")),
            ("XDG_RUNTIME_DIR", xdg.join("run")),
        ];
        let mut d = Daemon {
            session: session.clone(),
            launch: opts.launch,
            dir: dir.clone(),
            runtime_root: runtime_root.clone(),
            lock: life_lock_path(&runtime_root, &session),
            socket: socket.clone(),
            token: None,
            log: dir.join("logs").join(format!("{session}.log")),
            pid: 0,
            pids: Vec::new(),
            child: None,
            manager: None,
            finished: false,
        };
        match opts.launch {
            Launch::Direct => {
                std::fs::create_dir_all(dir.join("logs")).map_err(|e| fail(e.to_string()))?;
                let log = std::fs::File::create(&d.log).map_err(|e| fail(e.to_string()))?;
                let log2 = log.try_clone().map_err(|e| fail(e.to_string()))?;
                let mut cmd = Command::new(&bin);
                cmd.arg("--socket")
                    .arg(&socket)
                    .arg("--session")
                    .arg(&session)
                    .arg("--config")
                    .arg(&config);
                match opts.idle_shutdown_secs {
                    None => cmd.arg("--no-idle"),
                    Some(s) => cmd.arg("--idle-shutdown").arg(s.to_string()),
                };
                cmd.arg(if opts.gpu { "--gpu" } else { "--no-gpu" });
                if let Some(t) = &opts.token {
                    cmd.arg("--token").arg(t);
                }
                for (k, v) in &env {
                    cmd.env(k, v);
                }
                cmd.env("BLENDER_AGENT_GPU", if opts.gpu { "1" } else { "0" })
                    .env("BLENDER_AGENT_RUNTIME_DIR", &runtime_root)
                    .env("XDG_CACHE_HOME", &cache);
                cmd.stdin(Stdio::null())
                    .stdout(Stdio::from(log))
                    .stderr(Stdio::from(log2));
                let parent = std::process::id();
                // SAFETY: only async-signal-safe libc calls between fork and exec.
                unsafe {
                    cmd.pre_exec(move || {
                        if libc::prctl(
                            libc::PR_SET_PDEATHSIG,
                            libc::SIGKILL as libc::c_ulong,
                            0,
                            0,
                            0,
                        ) != 0
                        {
                            return Err(std::io::Error::last_os_error());
                        }
                        if libc::getppid() as u32 != parent {
                            return Err(std::io::Error::other("the host died before exec"));
                        }
                        Ok(())
                    });
                }
                let child = on_spawner(move || cmd.spawn())
                    .map_err(|e| fail(format!("spawn {}: {e}", bin.display())))?;
                d.child = Some(child);
                d.token = opts.token.clone();
                d.wait_ready(opts.boot_timeout)?;
                d.refresh();
            }
            Launch::Supervisor => {
                let mut cfg = BaConfig {
                    gpu: if opts.gpu { GpuMode::On } else { GpuMode::Off },
                    idle_shutdown_secs: opts.idle_shutdown_secs.unwrap_or(0),
                    ..BaConfig::default()
                };
                if !opts.gpu {
                    cfg.cache_dir = Some(cache.clone());
                }
                let mut m = SessionManager::try_new(Some(dir.join("rt")), cfg)
                    .map_err(|e| fail(e.to_string()))?;
                let mut launcher = DaemonLauncher::new(&bin);
                for (k, v) in &env {
                    launcher = launcher.env(*k, v);
                }
                m.set_daemon_launcher(launcher);
                m.set_init_gpu(opts.gpu);
                m.set_boot_timeout(opts.boot_timeout);
                d.log = m.log_path(&session).map_err(|e| fail(e.to_string()))?;
                let st = m.start(&session);
                d.manager = Some(m);
                st.map_err(|e| fail(format!("supervisor start: {e}")))?;
                d.refresh();
                if d.pid == 0 {
                    return Err(fail("the supervisor reported no daemon PID"));
                }
            }
        }
        Ok(d)
    }

    fn wait_ready(&mut self, timeout: Duration) -> Result<(), Failure> {
        let deadline = Instant::now() + timeout;
        loop {
            if let Some(c) = self.child.as_mut()
                && let Ok(Some(status)) = c.try_wait()
            {
                return Err(fail(format!(
                    "ba-daemon exited during boot ({status}): {}",
                    tail(&self.log)
                )));
            }
            if self.socket.exists()
                && let Ok(mut c) = Client::connect(&self.socket, self.token.clone())
                && c.call("session.ping", json!({}))
                    .map(|r| r.is_ok())
                    .unwrap_or(false)
            {
                return Ok(());
            }
            if Instant::now() >= deadline {
                return Err(fail(format!(
                    "ba-daemon didn't answer within {timeout:?}: {}",
                    tail(&self.log)
                )));
            }
            std::thread::sleep(Duration::from_millis(5));
        }
    }

    /// Re-reads who holds the session's life lock and the supervisor's record (after a restart
    /// the PID, and with it the token, change).
    pub fn refresh(&mut self) {
        if let Some(pid) = probe(&self.lock).pid() {
            if !self.pids.contains(&pid) {
                self.pids.push(pid);
            }
            self.pid = pid;
        }
        let Some(m) = &self.manager else { return };
        if let Some(rec) = m.read_record(&self.session) {
            self.socket = rec.socket_path;
            self.token = Some(rec.token);
        }
    }

    pub fn session(&self) -> &str {
        &self.session
    }

    pub fn launch(&self) -> Launch {
        self.launch
    }

    /// The current daemon PID.
    pub fn pid(&self) -> u32 {
        self.pid
    }

    /// Every PID this daemon has had (supervisor restarts add one).
    pub fn pids(&self) -> &[u32] {
        &self.pids
    }

    pub fn socket(&self) -> &Path {
        &self.socket
    }

    pub fn token(&self) -> Option<&str> {
        self.token.as_deref()
    }

    /// The trial's folder for this daemon (scratch files such as .blend saves go here).
    pub fn dir(&self) -> &Path {
        &self.dir
    }

    pub fn runtime_root(&self) -> &Path {
        &self.runtime_root
    }

    /// The session's life lock file.
    pub fn life_lock(&self) -> &Path {
        &self.lock
    }

    /// The PID holding the session's life lock: the running daemon, None when none runs.
    pub fn holder(&self) -> Option<u32> {
        probe(&self.lock).pid()
    }

    pub fn log_path(&self) -> &Path {
        &self.log
    }

    /// The runtime folder's scratch dir: the daemons' snapshot dirs and mesh buffers.
    pub fn scratch(&self) -> PathBuf {
        ba_protocol::platform::scratch_dir_in(&self.runtime_root)
    }

    /// The daemon's snapshot dir: `<scratch>/<session>-<pid>`.
    pub fn shm_dir(&self) -> PathBuf {
        self.scratch()
            .join(format!("{}-{}", self.session, self.pid))
    }

    /// The supervisor, for supervised daemons.
    pub fn manager(&self) -> Option<&SessionManager> {
        self.manager.as_ref()
    }

    /// A daemon of the session runs: its life lock is held.
    pub fn alive(&self) -> bool {
        probe(&self.lock).is_alive()
    }

    /// A new connection (with the token when there is one).
    pub fn client(&self) -> Result<Client, Failure> {
        Client::connect(&self.socket, self.token.clone())
    }

    /// M-ALL-1: a fresh connection gets a pong from this session.
    pub fn ping(&mut self) -> Result<(), Failure> {
        self.refresh();
        let mut c = self.client()?;
        let r = c.call("session.ping", json!({}))?;
        let v = r.expect_ok("M-ALL-1")?;
        if v.get("pong").and_then(serde_json::Value::as_bool) != Some(true)
            || v.get("session_id").and_then(serde_json::Value::as_str)
                != Some(self.session.as_str())
        {
            return Err(Failure::assert(
                "M-ALL-1@pong",
                format!("session.ping answered {v}"),
            ));
        }
        Ok(())
    }

    /// Sends `sig` to the process holding the session's life lock. For crash tests.
    pub fn signal(&self, sig: i32) -> bool {
        matches!(signal(&self.lock, sig), Ok(Signalled::Sent(_)))
    }

    /// Stops the daemon the documented way (unless it's already gone) and checks M-ALL-3.
    pub fn finish(&mut self) -> Result<(), Failure> {
        self.finished = true;
        self.refresh();
        if let Some(m) = &self.manager {
            m.stop(&self.session).map_err(|e| {
                Failure::assert("M-ALL-3@stop", format!("SessionManager::stop: {e}"))
            })?;
        } else if self.alive() {
            let mut c = self.client()?;
            c.call("session.shutdown", json!({}))?
                .expect_ok("M-ALL-3@stop")?;
        }
        wait_gone(&self.lock, Instant::now() + Duration::from_secs(20));
        if let Some(c) = self.child.as_mut() {
            let _ = c.try_wait();
        }
        self.check_leaks()
    }

    /// M-ALL-3 now: what of this daemon survives (empty when nothing).
    pub fn leaks(&self) -> Vec<(&'static str, String)> {
        let mut out = Vec::new();
        if let ba_supervisor::Liveness::Alive(holder) = probe(&self.lock) {
            out.push((
                "process",
                format!(
                    "{} is still held ({holder:?}): a daemon of the session runs",
                    self.lock.display()
                ),
            ));
        } else if self.lock.exists() {
            out.push((
                "lock-file",
                format!("{} survives a clean exit", self.lock.display()),
            ));
        }
        if self.socket.exists() {
            out.push(("socket", format!("{} still exists", self.socket.display())));
        }
        if let Some(m) = &self.manager {
            if let Ok(p) = m.record_path(&self.session)
                && p.exists()
            {
                out.push(("record", format!("{} still exists", p.display())));
            }
            if let Ok(p) = m.lock_path(&self.session)
                && lock_held(&p)
            {
                out.push(("lock", format!("{} is still locked", p.display())));
            }
        }
        let base = self.scratch();
        for &pid in &self.pids {
            let dir = base.join(format!("{}-{pid}", self.session));
            if dir.exists() {
                out.push(("shm", format!("{} still exists", dir.display())));
            }
            let suffix = format!("-{pid}.bin");
            for e in std::fs::read_dir(&base).into_iter().flatten().flatten() {
                let name = e.file_name().to_string_lossy().to_string();
                if name.starts_with("mesh-") && name.ends_with(&suffix) {
                    out.push(("shm", format!("{} still exists", e.path().display())));
                }
            }
        }
        out
    }

    /// [`Daemon::leaks`] as a failure `M-ALL-3@<what>`.
    pub fn check_leaks(&self) -> Result<(), Failure> {
        let leaks = self.leaks();
        match leaks.first() {
            None => Ok(()),
            Some((what, _)) => Err(Failure::assert(
                format!("M-ALL-3@{what}"),
                leaks
                    .iter()
                    .map(|(w, m)| format!("{w}: {m}"))
                    .collect::<Vec<_>>()
                    .join("; "),
            )),
        }
    }
}

fn lock_held(path: &Path) -> bool {
    use std::os::fd::AsRawFd;
    let Ok(f) = std::fs::OpenOptions::new()
        .read(true)
        .write(true)
        .open(path)
    else {
        return false;
    };
    // SAFETY: flock on a file we own; the lock (if taken) is released when f drops.
    let rc = unsafe { libc::flock(f.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) };
    rc != 0
}

impl Drop for Daemon {
    fn drop(&mut self) {
        self.refresh();
        let mut cleaned = Vec::new();
        if let Ok(Signalled::Sent(holder)) = signal(&self.lock, libc::SIGKILL) {
            wait_gone(&self.lock, Instant::now() + Duration::from_secs(5));
            cleaned.push(format!("killed pid {}", holder.pid));
        }
        if let Some(c) = self.child.as_mut() {
            let _ = c.try_wait();
        }
        if self.socket.exists() {
            let _ = std::fs::remove_file(&self.socket);
            cleaned.push("socket".into());
        }
        let base = self.scratch();
        if !self.alive() {
            for &pid in &self.pids {
                let dir = base.join(format!("{}-{pid}", self.session));
                if dir.exists() {
                    let _ = std::fs::remove_dir_all(&dir);
                    cleaned.push(dir.display().to_string());
                }
            }
        }
        if !self.finished && !cleaned.is_empty() {
            eprintln!(
                "ba-tear: cleaned up after {} at trial end: {}",
                self.session,
                cleaned.join(", ")
            );
        }
        remove_trial_dir(&self.dir);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ctx(seed: u64) -> HostCtx {
        let dir = std::env::temp_dir().join(format!("ba-tear-harness-test-{}", std::process::id()));
        HostCtx {
            seed,
            data_dir: dir.display().to_string(),
            ..Default::default()
        }
    }

    /// A context of its own: a run of its own, apart from the other tests running at the same time.
    fn ctx_in(tag: &str, seed: u64) -> HostCtx {
        let dir =
            std::env::temp_dir().join(format!("ba-tear-harness-{tag}-{}", std::process::id()));
        HostCtx {
            seed,
            data_dir: dir.display().to_string(),
            ..Default::default()
        }
    }

    fn have_bins() -> bool {
        if std::env::var_os("BA_TEAR_BIN_DIR").is_none() {
            let release = Path::new(env!("CARGO_MANIFEST_DIR")).join("../target/release");
            if !release.join("ba-daemon").exists() {
                eprintln!(
                    "skipping: no ba-daemon (build it with cargo build --release -p ba-daemon)"
                );
                return false;
            }
            // SAFETY: set before any daemon starts; the value is the same for every test.
            unsafe { std::env::set_var("BA_TEAR_BIN_DIR", release) };
        }
        true
    }

    #[test]
    fn direct_and_supervised_finish_clean() {
        if !have_bins() {
            return;
        }
        for opts in [
            DaemonOpts::direct("harness-direct"),
            DaemonOpts::supervised("harness-sup"),
        ] {
            let mut d = Daemon::start(&ctx(1), opts).unwrap();
            d.ping().unwrap();
            assert!(d.shm_dir().exists());
            d.finish().unwrap();
        }
    }

    #[test]
    fn a_killed_daemon_leaks_and_finish_says_so() {
        if !have_bins() {
            return;
        }
        let mut d = Daemon::start(&ctx(2), DaemonOpts::direct("harness-kill")).unwrap();
        assert!(d.signal(libc::SIGKILL));
        assert!(wait_gone(
            d.life_lock(),
            Instant::now() + Duration::from_secs(5)
        ));
        let e = d.finish().unwrap_err();
        assert!(e.name.as_deref().unwrap().starts_with("M-ALL-3@"), "{e:?}");
        let c = Client::connect(Path::new("/nonexistent.sock"), None)
            .err()
            .unwrap();
        assert_eq!(c.name.as_deref(), Some("M-ALL-1@connect"));
    }

    /// A daemon is stopped before its trial folder goes: SIGKILLed while its runtime folder is
    /// still there, then the folder is gone. The planted order (the folder first) leaves it to
    /// find its lock file gone and exit on its own (code 3), which this tells apart.
    #[test]
    fn a_trial_dir_goes_only_after_its_daemons_are_stopped() {
        use std::os::unix::process::ExitStatusExt;
        if !have_bins() {
            return;
        }
        for stop_first in [true, false] {
            let mut d =
                Daemon::start(&ctx_in("order", 4), DaemonOpts::direct("harness-order")).unwrap();
            let mut child = d.child.take().expect("a direct daemon's child");
            let dir = d.dir().to_path_buf();
            // Its host died: no Drop ran.
            std::mem::forget(d);
            stop_then_remove(&dir, stop_first);
            let status = child.wait().unwrap();
            assert_eq!(
                status.signal() == Some(libc::SIGKILL),
                stop_first,
                "stop first: {stop_first}, the daemon ended with {status:?}"
            );
            if stop_first {
                let left: Vec<_> = std::fs::read_dir(&dir)
                    .into_iter()
                    .flatten()
                    .flatten()
                    .map(|entry| entry.path())
                    .collect();
                assert!(!dir.exists(), "{} is still there: {left:?}", dir.display());
            } else {
                // The planted order removes the folder while the daemon still writes in it: what
                // is left depends on timing, so only its stop (above) is the property.
                let _ = std::fs::remove_dir_all(&dir);
            }
        }
    }

    /// A supervised daemon outlives a host tear killed (it runs in a session of its own): the
    /// host's watchdog stops it and removes its folder, and only that host's folders.
    #[test]
    fn a_killed_hosts_daemons_are_stopped_by_its_watchdog() {
        if !have_bins() {
            return;
        }
        let ctx = ctx_in("orphan", 5);
        let d = Daemon::start(&ctx, DaemonOpts::supervised("harness-orphan")).unwrap();
        let other = Daemon::start(&ctx, DaemonOpts::supervised("harness-other")).unwrap();
        let (dir, lock) = (d.dir().to_path_buf(), d.life_lock().to_path_buf());
        let token = format!("test-host-{}", std::process::id());
        std::fs::write(dir.join("host"), &token).unwrap();
        // Its host died: no Drop ran.
        std::mem::forget(d);
        assert!(probe(&lock).is_alive());
        sweep_host_trials(&token);
        assert!(!probe(&lock).is_alive(), "the orphan still runs");
        assert!(!dir.exists());
        assert!(other.alive(), "another host's daemon was stopped");
        drop(other);
    }

    /// Trial folders are short whatever the data dir: a long session's socket fits.
    #[test]
    fn a_long_data_dir_still_gives_sockets_that_fit() {
        let long = std::env::temp_dir().join("x".repeat(60));
        let ctx = HostCtx {
            seed: u64::MAX,
            data_dir: long.display().to_string(),
            ..Default::default()
        };
        let dir = trial_dir(&ctx, &"n".repeat(40)).unwrap();
        let socket = socket_path_for(
            &dir.join("rt"),
            &format!("{SESSION_PREFIX}{}", "n".repeat(40)),
        );
        assert!(
            socket.as_os_str().len() <= ba_supervisor::MAX_SOCKET_PATH_BYTES,
            "{} is too long",
            socket.display()
        );
        assert!(remove_trial_dir(&dir));
    }

    /// The real watchdog process: when its host is gone (its pipe's write end closed, as at a
    /// SIGKILL), it stops the host's daemons and removes their trial folders.
    #[test]
    fn the_watchdog_stops_a_dead_hosts_daemons() {
        if !have_bins() {
            return;
        }
        let Some(tear) = bin_dir()
            .ok()
            .map(|dir| dir.join("ba-tear"))
            .filter(|bin| bin.exists())
        else {
            eprintln!("skipping: no ba-tear binary (tear/run.sh builds it)");
            return;
        };
        let ctx = ctx_in("watchdog", 6);
        let d = Daemon::start(&ctx, DaemonOpts::supervised("harness-watchdog")).unwrap();
        let (dir, lock) = (d.dir().to_path_buf(), d.life_lock().to_path_buf());
        let token = format!("test-watchdog-{}", std::process::id());
        std::fs::write(dir.join("host"), &token).unwrap();
        std::mem::forget(d);
        let (reader, writer) = std::io::pipe().unwrap();
        let mut watchdog = Command::new(tear)
            .arg("--trial-watchdog")
            .arg(&token)
            .stdin(reader)
            .spawn()
            .unwrap();
        assert!(probe(&lock).is_alive());
        drop(writer);
        assert!(watchdog.wait().unwrap().success());
        assert!(
            !probe(&lock).is_alive(),
            "the dead host's daemon still runs"
        );
        assert!(!dir.exists());
    }
}
