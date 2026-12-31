use super::{Harness, check_until};
use anyhow::{Context, Result, bail, ensure};
use std::{
    fs::{self, File},
    io::{Read, Seek},
    path::Path,
    process::{Child, Command, Stdio},
    thread,
    time::{Duration, Instant},
};

// The private roots must override inherited developer/test paths. Never modify
// the controller's environment (the CLI swarm uses multiple threads).
pub fn isolated(h: &Harness, program: &str) -> Command {
    let base = h.private.path();
    let mut c = Command::new(program);
    c.envs(&h.cfg.home.extra_env)
        .env_remove("BAKU_TOKEN")
        .env_remove("BAKU_JOIN_TOKEN")
        .env_remove("BAKU_DAEMON_BIN")
        .env("HOME", base)
        .env("XDG_CONFIG_HOME", base)
        .env("XDG_CACHE_HOME", base.join("cache"))
        .env("XDG_DATA_HOME", base.join("data"))
        .env("XDG_RUNTIME_DIR", &h.rt)
        .env("TMPDIR", base.join("tmp"))
        .env("BAKU_CONFIG", base.join("baku/config.json"))
        .env("BAKU_RUNTIME_DIR", &h.rt)
        .env("BAKU_STATE_DIR", base.join("state"))
        .env_remove("BAKU_FRAME_STORE")
        .stdin(Stdio::null());
    if h.store {
        c.env("BAKU_FRAME_STORE", base.join("frames"));
    }
    c
}

pub struct Process {
    child: Child,
    out: File,
    err: File,
    deadline: Instant,
}
impl Process {
    pub fn spawn(cmd: &mut Command, deadline: Instant) -> Result<Self> {
        let out = tempfile::tempfile()?;
        let err = tempfile::tempfile()?;
        let child = cmd
            .stdout(out.try_clone()?)
            .stderr(err.try_clone()?)
            .spawn()
            .with_context(|| format!("starting {}", cmd.get_program().to_string_lossy()))?;
        Ok(Self {
            child,
            out,
            err,
            deadline,
        })
    }
    pub fn finished(&mut self) -> Result<bool> {
        check_until(self.deadline)?;
        Ok(self.child.try_wait()?.is_some())
    }
    pub fn wait(mut self) -> Result<String> {
        while !self.finished()? {
            thread::sleep(Duration::from_millis(5));
        }
        let status = self.child.wait()?;
        if !status.success() {
            self.err.rewind()?;
            let mut data = String::new();
            (&mut self.err).take(4096).read_to_string(&mut data)?;
            // CLI errors are structured; never print arbitrary child output (tickets).
            let code = serde_json::from_str::<serde_json::Value>(&data)
                .ok()
                .and_then(|v| {
                    v.pointer("/error/code")
                        .or_else(|| v.get("code"))?
                        .as_str()
                        .map(str::to_owned)
                })
                .filter(|s| s.len() < 64 && s.bytes().all(|b| b.is_ascii_uppercase() || b == b'_'));
            let msg = serde_json::from_str::<serde_json::Value>(&data)
                .ok()
                .and_then(|v| v.pointer("/error/message")?.as_str().map(str::to_owned))
                .filter(|s| !s.contains("bkt1_") && !s.contains("bakuwrk"))
                .map(|s| s.chars().take(240).collect::<String>().replace(['\r', '\n'], " "));
            match (code.as_deref(), msg.as_deref()) {
                (Some(c), Some(m)) => bail!("ba failed ({status}, {c}: {m})"),
                (Some(c), None) => bail!("ba failed ({status}, {c})"),
                (None, _) => bail!("ba failed ({status}, command error)"),
            }
        }
        self.out.rewind()?;
        let mut result = String::new();
        (&mut self.out).take(64 << 20).read_to_string(&mut result)?;
        Ok(result)
    }
}
impl Drop for Process {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}
pub fn capture(cmd: &mut Command, deadline: Instant) -> Result<String> {
    Process::spawn(cmd, deadline)?.wait()
}

/// Like [`capture`], but includes a bounded, ticket-redacted snippet of stderr
/// or stdout when a non-ticket CLI command (`ba run`, `ba image`, `ba edit`)
/// exits non-zero.
pub fn capture_diag(cmd: &mut Command, deadline: Instant) -> Result<String> {
    let mut proc = Process::spawn(cmd, deadline)?;
    while !proc.finished()? {
        thread::sleep(Duration::from_millis(5));
    }
    let status = proc.child.wait()?;
    proc.out.rewind()?;
    let mut stdout = String::new();
    (&mut proc.out).take(64 << 20).read_to_string(&mut stdout)?;
    if !status.success() {
        proc.err.rewind()?;
        let mut stderr = String::new();
        (&mut proc.err).take(16384).read_to_string(&mut stderr)?;
        bail!(
            "ba failed ({status}): {}",
            crate::scenarios::verify::redact_output(&stdout, &stderr)
        );
    }
    Ok(stdout)
}

pub fn is_locked(path: &Path) -> Result<bool> {
    locked(path)
}

fn locked(path: &Path) -> Result<bool> {
    let file = match File::options().write(true).open(path) {
        Ok(f) => f,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(false),
        Err(e) => return Err(e.into()),
    };
    match file.try_lock() {
        Ok(()) => Ok(false),
        Err(fs::TryLockError::WouldBlock) => Ok(true),
        Err(fs::TryLockError::Error(e)) => Err(e.into()),
    }
}
fn broker_for(rt: &Path, lock_name: &str, role_flag: &str) -> Result<Option<u32>> {
    let lock = rt.join("farm").join(lock_name);
    // A just-forked child can briefly hold a duplicate descriptor. Only the
    // actual broker command is eligible, and only while the lock stays held.
    for _ in 0..4 {
        if !locked(&lock)? {
            return Ok(None);
        }
        let output = Command::new("lsof")
            .args(["-nP", "-t"])
            .arg(&lock)
            .output()?;
        let mut owner = None;
        for pid in String::from_utf8(output.stdout)?
            .lines()
            .filter_map(|s| s.parse::<u32>().ok())
            .filter(|&p| p > 1)
        {
            let desc = Command::new("ps")
                .args(["-ww", "-p", &pid.to_string(), "-o", "command="])
                .output()?;
            let text = String::from_utf8(desc.stdout)?;
            if text.contains("ba-daemon") && text.contains(role_flag) {
                ensure!(owner.replace(pid).is_none(), "ambiguous {lock_name} owner");
            }
        }
        if owner.is_some() && locked(&lock)? {
            return Ok(owner);
        }
        thread::sleep(Duration::from_millis(40));
    }
    bail!("{lock_name} owner not identifiable")
}

fn broker(rt: &Path) -> Result<Option<u32>> {
    broker_for(rt, "broker.lock", "--farm-home")
}

pub fn stop_role_broker(rt: &Path, lock_name: &str, role_flag: &str, signal: &str) -> Result<()> {
    let Some(pid) = broker_for(rt, lock_name, role_flag)? else {
        ensure!(signal == "TERM", "{role_flag} was not running");
        return Ok(());
    };
    let lock = rt.join("farm").join(lock_name);
    for sig in [signal, "KILL"] {
        let Some(current) = broker_for(rt, lock_name, role_flag)? else {
            return Ok(());
        };
        ensure!(current == pid, "{lock_name} changed owner");
        let status = Command::new("kill")
            .args([&format!("-{sig}"), &pid.to_string()])
            .status()?;
        ensure!(status.success() || !locked(&lock)?, "{role_flag} signal failed");
        let end = Instant::now() + Duration::from_secs(4);
        while Instant::now() < end {
            if !locked(&lock)? {
                return Ok(());
            }
            thread::sleep(Duration::from_millis(50));
        }
        if signal == "KILL" {
            break;
        }
    }
    bail!("{lock_name} was not released")
}

pub fn stop_broker(rt: &Path, signal: &str) -> Result<()> {
    stop_role_broker(rt, "broker.lock", "--farm-home", signal)
}

pub fn session_locked(rt: &Path, session: &str) -> Result<bool> {
    locked(&rt.join(format!("sessions/{session}.lock")))
}

pub fn session_pid(rt: &Path, session: &str) -> Result<Option<u32>> {
    let lock = rt.join(format!("sessions/{session}.lock"));
    if !locked(&lock)? {
        return Ok(None);
    }
    let out = Command::new("lsof")
        .args(["-nP", "-t"])
        .arg(&lock)
        .output()?;
    for pid in String::from_utf8_lossy(&out.stdout)
        .lines()
        .filter_map(|s| s.trim().parse::<u32>().ok())
        .filter(|&p| p > 1)
    {
        let desc = Command::new("ps")
            .args(["-ww", "-p", &pid.to_string(), "-o", "command="])
            .output()?;
        if String::from_utf8_lossy(&desc.stdout).contains("ba-daemon") {
            return Ok(Some(pid));
        }
    }
    Ok(None)
}

/// Return live `ba-cycles-worker` / `ba-blood-cycles-worker` PIDs whose parent
/// is `parent_pid`.
pub fn child_cycles_workers(parent_pid: u32) -> Result<Vec<u32>> {
    let out = Command::new("ps")
        .args(["-axww", "-o", "pid=,ppid=,command="])
        .output()?;
    ensure!(out.status.success(), "process audit unavailable");
    let text = String::from_utf8_lossy(&out.stdout);
    let mut pids = Vec::new();
    for line in text.lines() {
        let mut parts = line.split_whitespace();
        let (Some(pid_s), Some(ppid_s)) = (parts.next(), parts.next()) else {
            continue;
        };
        let (Ok(pid), Ok(ppid)) = (pid_s.parse::<u32>(), ppid_s.parse::<u32>()) else {
            continue;
        };
        if ppid == parent_pid
            && pid > 1
            && (line.contains("ba-cycles-worker") || line.contains("ba-blood-cycles-worker"))
        {
            pids.push(pid);
        }
    }
    Ok(pids)
}

/// Return live `ba-cycles-worker` / `ba-blood-cycles-worker` PIDs belonging to
/// the given private `BAKU_RUNTIME_DIR`.
pub fn runtime_cycles_workers(rt: &Path) -> Result<Vec<u32>> {
    let out = Command::new("ps")
        .args(["-axww", "-o", "pid=,command="])
        .output()?;
    ensure!(out.status.success(), "process audit unavailable");
    let rt_canon = rt.canonicalize().unwrap_or_else(|_| rt.to_path_buf());
    let marker = rt_canon.to_string_lossy();
    let needle = format!("BAKU_RUNTIME_DIR={marker}");
    let mut pids = Vec::new();
    for line in String::from_utf8_lossy(&out.stdout).lines() {
        if !(line.contains("ba-cycles-worker") || line.contains("ba-blood-cycles-worker")) {
            continue;
        }
        let Some(pid) = line
            .split_whitespace()
            .next()
            .and_then(|s| s.parse::<u32>().ok())
            .filter(|&p| p > 1)
        else {
            continue;
        };
        #[cfg_attr(not(target_os = "linux"), allow(unused_mut))]
        let mut matches = line.contains(marker.as_ref());
        #[cfg(target_os = "linux")]
        if !matches && let Ok(env_bytes) = fs::read(format!("/proc/{pid}/environ")) {
            matches = env_bytes
                .split(|&b| b == 0)
                .any(|kv| kv == needle.as_bytes());
        }
        #[cfg(not(target_os = "linux"))]
        let _ = &needle;
        if matches {
            pids.push(pid);
        }
    }
    Ok(pids)
}

/// Send `SIGKILL` to the given verified PIDs and wait briefly for them to exit.
pub fn kill_pids(pids: &[u32]) -> Result<usize> {
    let mut killed = 0usize;
    for &pid in pids {
        ensure!(pid > 1, "refusing to signal pid {pid}");
        #[cfg(unix)]
        {
            let raw = i32::try_from(pid).context("pid out of range")?;
            // SAFETY: caller supplies PIDs verified from this run's own daemon tree.
            let rc = unsafe { libc::kill(raw, libc::SIGKILL) };
            if rc == 0 {
                killed += 1;
            } else {
                let err = std::io::Error::last_os_error();
                if err.raw_os_error() != Some(libc::ESRCH) {
                    return Err(err).with_context(|| format!("SIGKILL pid {pid}"));
                }
            }
        }
        #[cfg(not(unix))]
        {
            let _ = pid;
            bail!("kill_pids requires Unix");
        }
    }
    let until = Instant::now() + Duration::from_secs(5);
    while Instant::now() < until {
        let mut any_alive = false;
        for &pid in pids {
            if pid_alive_non_zombie(pid) {
                any_alive = true;
                break;
            }
        }
        if !any_alive {
            return Ok(killed);
        }
        thread::sleep(Duration::from_millis(25));
    }
    bail!("killed worker process did not exit within 5s: {pids:?}")
}

fn pid_alive_non_zombie(pid: u32) -> bool {
    let Ok(out) = Command::new("ps")
        .args(["-o", "stat=", "-p", &pid.to_string()])
        .output()
    else {
        return false;
    };
    let s = String::from_utf8_lossy(&out.stdout);
    let trimmed = s.trim();
    !trimmed.is_empty() && !trimmed.starts_with('Z') && !trimmed.starts_with('X')
}

pub fn stop_session(h: &Harness, session: &str) -> Result<()> {
    let lock = h.rt.join(format!("sessions/{session}.lock"));
    if locked(&lock)? {
        let mut cmd = isolated(h, &h.cfg.home.ba_bin);
        let mut child = cmd
            .args(["daemon", "stop", "--session", session, "--kill"])
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()?;
        let end = Instant::now() + Duration::from_secs(45);
        loop {
            if let Some(status) = child.try_wait()? {
                ensure!(
                    status.success(),
                    "session {session} supervisor failed: {status}"
                );
                break;
            }
            if Instant::now() >= end {
                let _ = child.kill();
                let _ = child.wait();
                bail!("session {session} supervisor timeout")
            }
            thread::sleep(Duration::from_millis(50));
        }
    }
    ensure!(!locked(&lock)?, "session {session} still running");
    Ok(())
}

pub fn shutdown(h: &Harness) -> Result<()> {
    // The supervisor handles graceful shutdown, followed by TERM/KILL
    // against the exact session life lock. Its budget is independent of
    // the interrupted render and the normal signal-trapped command loop.
    stop_session(h, "chaos")?;
    let sessions_dir = h.rt.join("sessions");
    if let Ok(entries) = fs::read_dir(&sessions_dir) {
        for entry in entries.flatten() {
            let path = entry.path();
            if path.extension().is_some_and(|e| e == "lock")
                && let Some(stem) = path.file_stem().and_then(|s| s.to_str())
                && stem != "chaos"
            {
                stop_session(h, stem)?;
            }
        }
    }
    ensure!(h.renderer_pids()?.is_empty(), "orphan renderer");
    let end = Instant::now() + Duration::from_secs(3);
    loop {
        let orphans = runtime_cycles_workers(&h.rt)?;
        if orphans.is_empty() {
            break;
        }
        if Instant::now() >= end {
            bail!("orphan ba-cycles-worker processes: {orphans:?}");
        }
        thread::sleep(Duration::from_millis(50));
    }
    Ok(())
}
impl Harness {
    fn home_pid(&self) -> Result<u32> {
        broker(&self.rt)?.context("no live Home broker")
    }
    pub fn home_fds(&self) -> Result<usize> {
        let pid = self.home_pid()?;
        #[cfg(target_os = "linux")]
        {
            Ok(fs::read_dir(format!("/proc/{pid}/fd"))?.count())
        }
        #[cfg(not(target_os = "linux"))]
        {
            let out = Command::new("lsof")
                .args(["-nP", "-a", "-p", &pid.to_string(), "-Ff"])
                .output()?;
            ensure!(out.status.success(), "cannot count broker descriptors");
            Ok(String::from_utf8(out.stdout)?
                .lines()
                .filter(|s| {
                    s.strip_prefix('f')
                        .is_some_and(|fd| fd.parse::<u32>().is_ok())
                })
                .count())
        }
    }
    pub fn renderer_pids(&self) -> Result<Vec<u32>> {
        let out = Command::new("ps")
            .args(["-ax", "-o", "pid=,ppid=,command="])
            .output()?;
        ensure!(out.status.success(), "process audit unavailable");
        let text = String::from_utf8(out.stdout)?;
        let marker = self.private.path().to_string_lossy();
        let session = self.rt.join("sessions/chaos.lock");
        let owner = if session.is_file() {
            String::from_utf8(
                Command::new("lsof")
                    .args(["-nP", "-t"])
                    .arg(session)
                    .output()?
                    .stdout,
            )?
            .trim()
            .parse::<u32>()
            .ok()
        } else {
            None
        };
        Ok(text
            .lines()
            .filter(|s| {
                (s.contains(marker.as_ref())
                    || owner.is_some_and(|pid| {
                        s.split_whitespace()
                            .nth(1)
                            .and_then(|p| p.parse::<u32>().ok())
                            == Some(pid)
                    }))
                    && (s.contains("--render-child") || s.contains("--render-worker"))
            })
            .filter_map(|s| s.split_whitespace().next()?.parse().ok())
            .collect())
    }
}
