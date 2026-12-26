//! Isolated local or SSH worker lanes. Every lane owns a fresh private
//! runtime, configuration, identity and trust store; broker PIDs are only
//! ever taken from that runtime's exclusive lock and verified by command line.
use crate::config::Worker;
use anyhow::{Context, Result, bail, ensure};
#[cfg(unix)]
use std::os::unix::fs::{OpenOptionsExt, PermissionsExt};
use std::{
    collections::BTreeSet,
    fs,
    io::{Read, Write},
    path::{Path, PathBuf},
    process::{Child, Command, Stdio},
    sync::{
        Mutex,
        atomic::{AtomicBool, Ordering},
    },
    thread,
    time::{Duration, Instant},
};
use tempfile::{Builder, TempDir};

const TOOL_PATH: &str = "/usr/bin:/bin:/usr/sbin:/sbin:/usr/local/bin:/opt/homebrew/bin";

fn tick(deadline: Instant, respect_stop: bool) -> Result<()> {
    if respect_stop {
        crate::check_until(deadline)
    } else {
        ensure!(
            Instant::now() < deadline,
            "worker operation deadline reached"
        );
        Ok(())
    }
}

fn min_instant(a: Instant, b: Instant) -> Instant {
    if a < b { a } else { b }
}

fn sh_quote(value: &str) -> String {
    let mut out = String::with_capacity(value.len() + 2);
    out.push('\'');
    for ch in value.chars() {
        if ch == '\'' {
            out.push_str("'\"'\"'");
        } else {
            out.push(ch);
        }
    }
    out.push('\'');
    out
}

fn remote_flag(worker: &Worker) -> Result<bool> {
    match worker.transport.as_str() {
        "local" => {
            ensure!(
                worker.host == "local",
                "worker {} is local but has a remote host",
                worker.name
            );
            Ok(false)
        }
        "ssh" => {
            ensure!(
                !worker.host.is_empty()
                    && worker.host != "local"
                    && !worker.host.starts_with('-')
                    && !worker
                        .host
                        .chars()
                        .any(|c| c.is_whitespace() || c.is_control()),
                "worker {} has an invalid SSH host",
                worker.name
            );
            Ok(true)
        }
        other => bail!("worker {} has unsupported transport {other:?}", worker.name),
    }
}

pub(crate) fn resolve_local_daemon(ba_bin: &str) -> PathBuf {
    let sibling = if cfg!(windows) {
        "ba-daemon.exe"
    } else {
        "ba-daemon"
    };
    let raw = Path::new(ba_bin.trim());
    let located = if raw.components().count() > 1 {
        Some(raw.to_path_buf())
    } else {
        std::env::var_os("PATH").and_then(|paths| {
            std::env::split_paths(&paths).find_map(|dir| {
                let candidate = dir.join(raw);
                if candidate.is_file() {
                    return Some(candidate);
                }
                #[cfg(windows)]
                {
                    let exe = dir.join(format!("{}.exe", ba_bin.trim()));
                    if exe.is_file() {
                        return Some(exe);
                    }
                }
                None
            })
        })
    };
    if let Some(found) = located {
        let resolved = found.canonicalize().unwrap_or(found);
        let adjacent = resolved.with_file_name(sibling);
        if adjacent.is_file() {
            return adjacent;
        }
    }
    raw.with_file_name(sibling)
}

fn daemon_bin(worker: &Worker, remote: bool) -> Result<String> {
    let raw = worker.ba_bin.trim();
    ensure!(
        !raw.is_empty() && !raw.contains('\0'),
        "worker {} has no binary path",
        worker.name
    );
    let path = Path::new(raw);
    let name = path.file_name().and_then(|n| n.to_str()).unwrap_or("");
    if name == "ba-daemon" || name == "ba-daemon.exe" {
        return Ok(raw.to_owned());
    }
    ensure!(
        !raw.ends_with('/') && !raw.ends_with('\\'),
        "worker {} binary path does not name a file",
        worker.name
    );
    if !remote {
        return Ok(resolve_local_daemon(raw).to_string_lossy().into_owned());
    }
    Ok(path
        .with_file_name("ba-daemon")
        .to_string_lossy()
        .into_owned())
}

fn ssh_command(host: &str, script: &str) -> Command {
    let mut cmd = Command::new("ssh");
    let prelude = r#"if [ -n "${PATH-}" ]; then PATH="$PATH:/usr/bin:/bin:/usr/sbin:/sbin:/usr/local/bin:/opt/homebrew/bin"; else PATH="/usr/bin:/bin:/usr/sbin:/sbin:/usr/local/bin:/opt/homebrew/bin"; fi; export PATH; LC_ALL=C; export LC_ALL; "#;
    cmd.args(["-o", "BatchMode=yes", "-o", "ConnectTimeout=10", "-T"])
        .arg(host)
        .arg(format!("{prelude}{script}"));
    cmd
}

fn remote_probe(host: &str, deadline: Instant) -> Result<(String, Vec<(&'static str, String)>)> {
    tick(deadline, true)?;
    let script = r#"printf '%s\n' "$PATH" "${DYLD_LIBRARY_PATH-}" "${LD_LIBRARY_PATH-}""#;
    let cap = run_capture(ssh_command(host, script), None, deadline, true)?;
    if !cap.status.success() {
        bail!(
            "read remote worker environment: {}",
            stderr_tail(&cap.stderr)
        );
    }
    let text = String::from_utf8_lossy(&cap.stdout);
    let mut lines = text.split('\n').map(|line| line.trim_end_matches('\r'));
    let path = lines.next().unwrap_or("").to_owned();
    ensure!(
        !path.is_empty() && !path.chars().any(|c| c == '\0' || c.is_control()),
        "invalid remote worker PATH"
    );
    let mut extra = Vec::new();
    for key in ["DYLD_LIBRARY_PATH", "LD_LIBRARY_PATH"] {
        let value = lines.next().unwrap_or("").to_owned();
        ensure!(!value.contains('\0'), "invalid remote worker environment");
        if !value.is_empty() {
            extra.push((key, value));
        }
    }
    Ok((path, extra))
}

fn drain<R: Read>(pipe: Option<R>) -> Vec<u8> {
    let mut buf = Vec::new();
    if let Some(reader) = pipe {
        let _ = reader.take(65536).read_to_end(&mut buf);
    }
    buf
}

struct Captured {
    status: std::process::ExitStatus,
    stdout: Vec<u8>,
    stderr: Vec<u8>,
}

fn kill_process_group(child: &mut Child) {
    #[cfg(unix)]
    if let Ok(pid) = i32::try_from(child.id())
        && pid > 1
    {
        // SAFETY: the child leads the fresh process group created below.
        unsafe {
            libc::killpg(pid, libc::SIGKILL);
        }
    }
    let _ = child.kill();
}

fn run_capture(
    mut cmd: Command,
    input: Option<&[u8]>,
    deadline: Instant,
    respect_stop: bool,
) -> Result<Captured> {
    cmd.stdin(if input.is_some() {
        Stdio::piped()
    } else {
        Stdio::null()
    })
    .stdout(Stdio::piped())
    .stderr(Stdio::piped());
    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt;
        cmd.process_group(0);
    }
    let mut child = cmd.spawn().context("start worker command")?;
    if let Some(bytes) = input
        && let Some(mut pipe) = child.stdin.take()
    {
        let _ = pipe.write_all(bytes);
    }
    let stdout = child.stdout.take();
    let stderr = child.stderr.take();
    let out_thread = thread::spawn(move || drain(stdout));
    let err_thread = thread::spawn(move || drain(stderr));
    let status = loop {
        match child.try_wait()? {
            Some(status) => break status,
            None => {
                if let Err(error) = tick(deadline, respect_stop) {
                    kill_process_group(&mut child);
                    let _ = child.wait();
                    let _ = out_thread.join();
                    let _ = err_thread.join();
                    return Err(error);
                }
                thread::sleep(Duration::from_millis(15));
            }
        }
    };
    let stdout = out_thread.join().unwrap_or_default();
    let stderr = err_thread.join().unwrap_or_default();
    Ok(Captured {
        status,
        stdout,
        stderr,
    })
}

fn stderr_tail(bytes: &[u8]) -> String {
    let text = String::from_utf8_lossy(bytes);
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return String::new();
    }
    let mut tail: Vec<char> = trimmed.chars().rev().take(400).collect();
    tail.reverse();
    tail.into_iter()
        .collect::<String>()
        .replace(['\r', '\n'], " | ")
}

fn next_word(text: &str) -> Option<(&str, &str)> {
    let text = text.trim_start_matches(|c: char| c.is_whitespace());
    if text.is_empty() {
        return None;
    }
    let end = text.find(char::is_whitespace).unwrap_or(text.len());
    Some((&text[..end], &text[end..]))
}

pub struct Lane {
    pub worker: Worker,
    pub id: String,
    root: PathBuf,
    remote: bool,
    daemon: String,
    loopback: bool,
    remote_path: String,
    remote_env: Vec<(&'static str, String)>,
    deadline: Instant,
    _local: Option<TempDir>,
    owned: Mutex<Option<Child>>,
    cleaned: AtomicBool,
}

impl std::fmt::Debug for Lane {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Lane")
            .field("worker", &self.worker)
            .field("id", &self.id)
            .field("root", &self.root)
            .field("remote", &self.remote)
            .finish_non_exhaustive()
    }
}

impl Lane {
    pub fn prepare(worker: &Worker, loopback: bool, deadline: Instant) -> Result<Self> {
        tick(deadline, true)?;
        let remote = remote_flag(worker)?;
        let daemon = daemon_bin(worker, remote)?;
        let device = worker.device.trim();
        ensure!(
            !device.is_empty() && !device.chars().any(|c| c == '\0' || c.is_control()),
            "worker {} needs a valid device",
            worker.name
        );
        let (remote_path, remote_env) = if remote {
            remote_probe(&worker.host, deadline)?
        } else {
            (String::new(), Vec::new())
        };
        let (root, local) = if remote {
            (remote_mktemp(&worker.host, deadline)?, None)
        } else {
            let base = if cfg!(unix) && Path::new("/tmp").is_dir() {
                PathBuf::from("/tmp")
            } else {
                std::env::temp_dir()
            };
            let temp = Builder::new()
                .prefix("ba-lane-")
                .tempdir_in(&base)
                .with_context(|| format!("create private directory for worker {}", worker.name))?;
            let root = temp
                .path()
                .canonicalize()
                .unwrap_or_else(|_| temp.path().to_path_buf());
            (root, Some(temp))
        };
        let mut lane = Self {
            worker: worker.clone(),
            id: String::new(),
            root,
            remote,
            daemon,
            loopback,
            remote_path,
            remote_env,
            deadline,
            _local: local,
            owned: Mutex::new(None),
            cleaned: AtomicBool::new(false),
        };
        lane.setup()?;
        lane.id = lane.read_id()?;
        Ok(lane)
    }

    pub(crate) fn root_path(&self) -> &Path {
        &self.root
    }

    pub fn join(&self, ticket: &str) -> Result<()> {
        crate::check_until(self.deadline)?;
        let ticket = ticket.trim();
        ensure!(
            (1..=8192).contains(&ticket.len())
                && !ticket.chars().any(|c| matches!(c, '\0' | '\r' | '\n')),
            "invalid worker ticket"
        );
        ensure!(
            self.broker_pid(self.deadline, true)?.is_none(),
            "worker {} already has a broker",
            self.worker.name
        );
        let input = format!("{ticket}\n");
        let cmd = self.command(&self.daemon, &["--farm-admin", "join"]);
        self.run_ok(
            cmd,
            Some(input.as_bytes()),
            self.deadline,
            true,
            "join worker",
        )?;
        let until = min_instant(self.deadline, Instant::now() + Duration::from_secs(10));
        self.wait_ready(until, self.deadline, true, false)?;
        Ok(())
    }

    pub fn signal(&self, signal: &str) -> Result<()> {
        crate::check_until(self.deadline)?;
        let signal = signal.trim();
        ensure!(
            matches!(signal, "STOP" | "CONT" | "KILL" | "TERM"),
            "unsupported worker signal {signal:?}"
        );
        let pid = self
            .broker_pid(self.deadline, true)?
            .with_context(|| format!("no worker broker for {}", self.worker.name))?;
        let kids = if signal == "KILL" {
            self.descendants(pid, self.deadline, true)?
        } else {
            Vec::new()
        };
        self.send_signal(pid, signal, self.deadline, true, false)?;
        match signal {
            "STOP" => self.wait_stopped(pid, true),
            "CONT" => self.wait_stopped(pid, false),
            _ => {
                let kid_pids: Vec<u32> = kids.iter().map(|(kid, _)| *kid).collect();
                self.wait_gone(pid, self.deadline, true)?;
                if !kid_pids.is_empty() {
                    self.wait_pids_gone(&kid_pids, self.deadline, true)?;
                }
                Ok(())
            }
        }
    }

    pub fn kill_child(&self) -> Result<()> {
        crate::check_until(self.deadline)?;
        let broker = self
            .broker_pid(self.deadline, true)?
            .with_context(|| format!("no worker broker for {}", self.worker.name))?;
        let kids = self.descendants(broker, self.deadline, true)?;
        let pids: Vec<u32> = kids.into_iter().map(|(pid, _)| pid).collect();
        ensure!(
            !pids.is_empty(),
            "worker {} has no renderer child",
            self.worker.name
        );
        for &pid in &pids {
            self.send_signal(pid, "KILL", self.deadline, true, true)?;
        }
        self.wait_pids_gone(&pids, self.deadline, true)?;
        let again = self.broker_pid(self.deadline, true)?.with_context(|| {
            format!(
                "worker {} broker exited after renderer kill",
                self.worker.name
            )
        })?;
        ensure!(
            again == broker,
            "worker {} broker identity changed",
            self.worker.name
        );
        Ok(())
    }

    pub fn restart(&self) -> Result<()> {
        crate::check_until(self.deadline)?;
        if let Some(pid) = self.broker_pid(self.deadline, true)? {
            let kids = self.descendants(pid, self.deadline, true)?;
            self.send_signal(pid, "KILL", self.deadline, true, true)?;
            let kid_pids: Vec<u32> = kids.iter().map(|(kid, _)| *kid).collect();
            self.wait_gone(pid, self.deadline, true)?;
            if !kid_pids.is_empty() {
                self.wait_pids_gone(&kid_pids, self.deadline, true)?;
            }
        }
        ensure!(
            self.broker_pid(self.deadline, true)?.is_none(),
            "worker {} broker still holds its lock",
            self.worker.name
        );
        if self.remote {
            let root = sh_quote(&self.root_str()?);
            let log = sh_quote(&format!("{}/broker.log", self.root_str()?));
            let line = format!(
                "cd {root} && ( nohup {} {} --farm-worker --resume >> {log} 2>&1 < /dev/null & )",
                self.env_prefix(true),
                sh_quote(&self.daemon)
            );
            let cap = run_capture(
                ssh_command(&self.worker.host, &line),
                None,
                self.deadline,
                true,
            )?;
            ensure!(
                cap.status.success(),
                "start worker {} broker: {}",
                self.worker.name,
                stderr_tail(&cap.stderr)
            );
        } else {
            let log = fs::OpenOptions::new()
                .create(true)
                .append(true)
                .open(self.root.join("broker.log"))
                .with_context(|| format!("open log for worker {}", self.worker.name))?;
            let mut cmd = self.command(&self.daemon, &["--farm-worker", "--resume"]);
            cmd.stdin(Stdio::null())
                .stdout(Stdio::from(log.try_clone()?))
                .stderr(Stdio::from(log));
            #[cfg(unix)]
            {
                use std::os::unix::process::CommandExt;
                cmd.process_group(0);
            }
            let child = cmd
                .spawn()
                .with_context(|| format!("start worker {} broker", self.worker.name))?;
            let mut guard = self
                .owned
                .lock()
                .map_err(|_| anyhow::anyhow!("worker state lock poisoned"))?;
            *guard = Some(child);
        }
        let until = min_instant(self.deadline, Instant::now() + Duration::from_secs(15));
        self.wait_ready(until, self.deadline, true, !self.remote)?;
        Ok(())
    }

    pub fn cleanup(&self) -> Result<()> {
        if self.cleaned.load(Ordering::Acquire) {
            return Ok(());
        }
        let deadline = Instant::now() + Duration::from_secs(8);
        let owned_pid = self
            .owned
            .lock()
            .ok()
            .and_then(|guard| guard.as_ref().map(Child::id));
        let mut primary = BTreeSet::new();
        if let Some(pid) = self.broker_pid(deadline, false)? {
            primary.insert(pid);
        }
        if let Some(pid) = owned_pid
            && self.pid_alive(pid, deadline, false).unwrap_or(false)
        {
            primary.insert(pid);
        }
        let mut all = BTreeSet::new();
        for &pid in &primary {
            all.insert(pid);
            if let Ok(kids) = self.descendants(pid, deadline, false) {
                for (kid, _) in kids {
                    all.insert(kid);
                }
            }
        }
        for &pid in &primary {
            let _ = self.send_signal(pid, "TERM", deadline, false, true);
        }
        let grace = min_instant(deadline, Instant::now() + Duration::from_millis(300));
        while Instant::now() < grace {
            self.reap_owned();
            let busy = !self.lock_owners(deadline, false)?.is_empty();
            let mut alive = false;
            for &pid in &all {
                if self.pid_alive(pid, deadline, false)? {
                    alive = true;
                    break;
                }
            }
            if !busy && !alive {
                break;
            }
            thread::sleep(Duration::from_millis(25));
        }
        // Do not signal a cached PID after its lock or parent is gone.
        // The child receives EOF (or the kernel parent-death signal) when
        // the broker exits. Audit the original descendants below.
        if let Some(pid) = self.broker_pid(deadline, false)?
            && primary.contains(&pid)
        {
            self.send_signal(pid, "KILL", deadline, false, true)?;
        }
        let until = min_instant(deadline, Instant::now() + Duration::from_secs(5));
        loop {
            self.reap_owned();
            let owners = self.lock_owners(deadline, false)?;
            let mut alive = false;
            for &pid in &all {
                if self.pid_alive(pid, deadline, false)? {
                    alive = true;
                    break;
                }
            }
            if owners.is_empty() && !alive {
                break;
            }
            ensure!(
                Instant::now() < until,
                "worker {} broker or renderer did not exit",
                self.worker.name
            );
            thread::sleep(Duration::from_millis(25));
        }
        let child = self.owned.lock().ok().and_then(|mut guard| guard.take());
        if let Some(mut child) = child {
            let _ = child.try_wait();
            let _ = child.kill();
            let _ = child.wait();
        }
        if self.remote {
            let script = format!(
                r#"set -eu
cd {root}
for f in .viewer-*; do
  [ -f "$f" ] || continue
  read -r pid < "$f"
  case "$pid" in ''|*[!0-9]*) exit 1;; esac
  [ "$pid" -gt 1 ] || exit 1
  if kill -0 "$pid" 2>/dev/null; then
    lsof -nP -a -p "$pid" -d cwd -Fn | grep -Fx "n$PWD" >/dev/null || exit 1
    kill -KILL "$pid"
  fi
done
cd /
rm -rf {root}"#,
                root = sh_quote(&self.root_str()?)
            );
            self.run_ok(
                self.shell(&script),
                None,
                deadline,
                false,
                "remove worker root",
            )?;
        } else {
            match fs::remove_dir_all(&self.root) {
                Ok(()) => {}
                Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
                Err(error) => {
                    return Err(error)
                        .with_context(|| format!("remove worker {}", self.worker.name));
                }
            }
        }
        self.cleaned.store(true, Ordering::Release);
        Ok(())
    }

    /// Keep a control pipe open to the remote supervisor. Its EOF or
    /// SIGHUP kills the exact viewer it spawned, even if SSH disconnects.
    pub fn viewer(&self, program: &str, args: &[&str], stdout: Stdio) -> Result<Viewer> {
        let mut cmd = if self.remote {
            let mut argv = vec!["-c", VIEWER_SUPERVISOR, "viewer", program];
            argv.extend_from_slice(args);
            self.command("sh", &argv)
        } else {
            self.command(program, args)
        };
        let child = cmd
            .stdin(Stdio::piped())
            .stdout(stdout)
            .stderr(Stdio::null())
            .spawn()?;
        Ok(Viewer {
            child,
            remote: self.remote,
        })
    }

    pub fn command(&self, program: &str, args: &[&str]) -> Command {
        if self.remote {
            ssh_command(&self.worker.host, &self.remote_exec_line(program, args))
        } else {
            let mut cmd = Command::new(program);
            cmd.args(args).current_dir(&self.root);
            self.apply_local_env(&mut cmd);
            cmd
        }
    }

    fn device(&self) -> &str {
        self.worker.device.trim()
    }

    fn policy_json(&self) -> String {
        serde_json::json!({
            "loopback": self.loopback,
            "relay": false,
            "mdns": false,
            "device": self.device(),
        })
        .to_string()
    }

    fn config_json(&self) -> String {
        serde_json::json!({"farm": true, "cycles_device": self.device()}).to_string()
    }

    fn root_str(&self) -> Result<String> {
        ensure!(
            self.root.is_absolute() && self.root.parent().is_some(),
            "invalid worker root"
        );
        let text = self.root.to_str().context("worker root is not UTF-8")?;
        ensure!(!text.contains('\0'), "invalid worker root");
        Ok(text.to_owned())
    }

    fn setup(&self) -> Result<()> {
        let policy = self.policy_json();
        let config = self.config_json();
        if self.remote {
            let root = self.root_str()?;
            let qroot = sh_quote(&root);
            let mut script = String::from("umask 077 && ");
            script.push_str(&format!("chmod 700 {qroot} && "));
            for sub in [
                "home",
                "config",
                "config/baku",
                "state",
                "rt",
                "cache",
                "tmp",
                "run",
            ] {
                let path = sh_quote(&format!("{root}/{sub}"));
                script.push_str(&format!("mkdir -p {path} && chmod 700 {path} && "));
            }
            let policy_path = sh_quote(&format!("{root}/config/baku/farm-policy.json"));
            let config_path = sh_quote(&format!("{root}/config/baku/config.json"));
            script.push_str(&format!(
                "printf '%s' {} > {policy_path} && ",
                sh_quote(&policy)
            ));
            script.push_str(&format!(
                "printf '%s' {} > {config_path} && ",
                sh_quote(&config)
            ));
            script.push_str(&format!("chmod 600 {policy_path} {config_path}"));
            self.run_ok(
                self.shell(&script),
                None,
                self.deadline,
                true,
                "configure worker",
            )?;
            return Ok(());
        }
        #[cfg(unix)]
        fs::set_permissions(&self.root, fs::Permissions::from_mode(0o700))?;
        for sub in [
            "home",
            "config",
            "config/baku",
            "state",
            "rt",
            "cache",
            "tmp",
            "run",
        ] {
            let path = self.root.join(sub);
            fs::create_dir_all(&path)
                .with_context(|| format!("create {sub} for worker {}", self.worker.name))?;
            #[cfg(unix)]
            fs::set_permissions(&path, fs::Permissions::from_mode(0o700))?;
        }
        self.write_private("config/baku/farm-policy.json", policy.as_bytes())?;
        self.write_private("config/baku/config.json", config.as_bytes())?;
        Ok(())
    }

    fn write_private(&self, relative: &str, bytes: &[u8]) -> Result<()> {
        let path = self.root.join(relative);
        let mut options = fs::OpenOptions::new();
        options.write(true).create(true).truncate(true);
        #[cfg(unix)]
        options.mode(0o600);
        let mut file = options
            .open(&path)
            .with_context(|| format!("write {} for worker {}", relative, self.worker.name))?;
        file.write_all(bytes)?;
        #[cfg(unix)]
        fs::set_permissions(&path, fs::Permissions::from_mode(0o600))?;
        Ok(())
    }

    fn read_id(&self) -> Result<String> {
        let cmd = self.command(&self.daemon, &["--farm-admin", "id"]);
        let output = self.run_ok(cmd, None, self.deadline, true, "read worker id")?;
        let text = String::from_utf8(output).context("worker id is not UTF-8")?;
        let mut words = text.split_whitespace();
        let id = words.next().context("worker daemon returned no id")?;
        ensure!(
            words.next().is_none(),
            "fresh worker daemon reported an unexpected status"
        );
        ensure!(
            id.len() == 64
                && id
                    .bytes()
                    .all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase()),
            "worker daemon returned an invalid id"
        );
        Ok(id.to_owned())
    }

    fn env_map(&self, remote: bool) -> Vec<(&'static str, String)> {
        let p = |sub: &str| self.root.join(sub).to_string_lossy().into_owned();
        let path = if remote {
            if self.remote_path.is_empty() {
                TOOL_PATH.to_owned()
            } else {
                self.remote_path.clone()
            }
        } else {
            std::env::var("PATH").unwrap_or_else(|_| TOOL_PATH.to_owned())
        };
        let mut env = vec![
            ("HOME", p("home")),
            ("USERPROFILE", p("home")),
            ("XDG_CONFIG_HOME", p("config")),
            ("XDG_STATE_HOME", p("state")),
            ("XDG_CACHE_HOME", p("cache")),
            ("XDG_RUNTIME_DIR", p("run")),
            ("BAKU_RUNTIME_DIR", p("rt")),
            ("BAKU_STATE_DIR", p("state")),
            ("BAKU_CONFIG", p("config/baku/config.json")),
            ("TMPDIR", p("tmp")),
            ("TMP", p("tmp")),
            ("TEMP", p("tmp")),
            ("PATH", path),
            ("LANG", "C".to_owned()),
            ("LC_ALL", "C".to_owned()),
        ];
        if remote {
            for (key, value) in &self.remote_env {
                env.push((*key, value.clone()));
            }
        }
        env
    }

    fn env_prefix(&self, remote: bool) -> String {
        let mut line = String::from("env -i");
        for (key, value) in self.env_map(remote) {
            line.push(' ');
            line.push_str(&sh_quote(&format!("{key}={value}")));
        }
        line
    }

    fn remote_exec_line(&self, program: &str, args: &[&str]) -> String {
        let mut line = format!(
            "cd {} && exec {} {}",
            sh_quote(&self.root.to_string_lossy()),
            self.env_prefix(true),
            sh_quote(program)
        );
        for arg in args {
            line.push(' ');
            line.push_str(&sh_quote(arg));
        }
        line
    }

    fn apply_local_env(&self, cmd: &mut Command) {
        cmd.env_clear();
        for (key, value) in self.env_map(false) {
            cmd.env(key, value);
        }
        for key in [
            "LD_LIBRARY_PATH",
            "DYLD_LIBRARY_PATH",
            "DYLD_FALLBACK_LIBRARY_PATH",
            "BA_CYCLES_WORKER",
            "BAKU_CYCLES_WORKER",
            "BA_BLOOD_CYCLES",
            "BAKU_EDIT_LIB_DIR",
            "BAKU_BLOOD_SDK",
        ] {
            if let Some(value) = std::env::var_os(key) {
                cmd.env(key, value);
            }
        }
        #[cfg(windows)]
        for key in ["SystemRoot", "WINDIR", "PATHEXT", "COMSPEC"] {
            if let Some(value) = std::env::var_os(key) {
                cmd.env(key, value);
            }
        }
    }

    fn shell(&self, script: &str) -> Command {
        if self.remote {
            return ssh_command(&self.worker.host, script);
        }
        let mut cmd = Command::new("/bin/sh");
        cmd.args(["-c", script])
            .env_clear()
            .env("PATH", TOOL_PATH)
            .env("LC_ALL", "C")
            .env("LANG", "C");
        cmd
    }

    fn run_ok(
        &self,
        cmd: Command,
        input: Option<&[u8]>,
        deadline: Instant,
        respect_stop: bool,
        what: &str,
    ) -> Result<Vec<u8>> {
        let cap = run_capture(cmd, input, deadline, respect_stop)
            .with_context(|| format!("{what} for worker {}", self.worker.name))?;
        if !cap.status.success() {
            let detail = stderr_tail(&cap.stderr);
            if detail.is_empty() {
                bail!(
                    "{what} for worker {} failed ({})",
                    self.worker.name,
                    cap.status
                );
            }
            bail!(
                "{what} for worker {} failed ({}): {detail}",
                self.worker.name,
                cap.status
            );
        }
        Ok(cap.stdout)
    }

    fn lock_owners(&self, deadline: Instant, respect_stop: bool) -> Result<Vec<u32>> {
        tick(deadline, respect_stop)?;
        let lock = format!("{}/rt/farm/broker.lock", self.root_str()?);
        let script = format!(
            r#"lock={lock}
[ -e "$lock" ] || exit 0
if command -v lsof >/dev/null 2>&1; then
  lsof -n -P -t "$lock" 2>/dev/null || true
elif [ -d /proc ]; then
  for f in /proc/[0-9]*/fd/*; do
    [ "$(readlink "$f" 2>/dev/null)" = "$lock" ] || continue
    p=${{f#/proc/}}
    printf '%s\n' "${{p%%/*}}"
  done
else
  echo 'no lock inspector' >&2
  exit 3
fi
"#,
            lock = sh_quote(&lock)
        );
        let cap = run_capture(self.shell(&script), None, deadline, respect_stop)?;
        if !cap.status.success() {
            bail!(
                "cannot inspect worker {} broker lock: {}",
                self.worker.name,
                stderr_tail(&cap.stderr)
            );
        }
        let text = String::from_utf8(cap.stdout).context("lock owner output is not UTF-8")?;
        let mut pids = Vec::new();
        for line in text.lines() {
            let line = line.trim();
            if line.is_empty() {
                continue;
            }
            let pid: u32 = line
                .parse()
                .with_context(|| format!("invalid lock owner for worker {}", self.worker.name))?;
            ensure!(
                pid > 1,
                "invalid lock owner pid for worker {}",
                self.worker.name
            );
            if !pids.contains(&pid) {
                pids.push(pid);
            }
        }
        pids.sort_unstable();
        Ok(pids)
    }

    fn command_line(
        &self,
        pid: u32,
        deadline: Instant,
        respect_stop: bool,
    ) -> Result<Option<String>> {
        let script = format!("ps -ww -o args= -p {pid} 2>/dev/null || true");
        let cap = run_capture(self.shell(&script), None, deadline, respect_stop)?;
        let text = String::from_utf8_lossy(&cap.stdout).trim().to_owned();
        Ok((!text.is_empty()).then_some(text))
    }

    fn verify_broker(
        &self,
        pid: u32,
        deadline: Instant,
        respect_stop: bool,
    ) -> Result<Option<bool>> {
        ensure!(
            self.remote || pid != std::process::id(),
            "worker {} lock claims this process",
            self.worker.name
        );
        let Some(cmd) = self.command_line(pid, deadline, respect_stop)? else {
            return Ok(None);
        };
        Ok(Some(
            cmd.contains("ba-daemon") && cmd.contains("--farm-worker") && cmd.contains("--resume"),
        ))
    }

    fn broker_pid(&self, deadline: Instant, respect_stop: bool) -> Result<Option<u32>> {
        for attempt in 0..3 {
            tick(deadline, respect_stop)?;
            let owners = self.lock_owners(deadline, respect_stop)?;
            if owners.is_empty() {
                return Ok(None);
            }
            ensure!(
                owners.len() == 1,
                "worker {} has multiple broker lock owners",
                self.worker.name
            );
            let pid = owners[0];
            if let Some(verified) = self.verify_broker(pid, deadline, respect_stop)? {
                ensure!(
                    verified,
                    "worker {} lock owner {pid} is not its worker broker",
                    self.worker.name
                );
                return Ok(Some(pid));
            }
            if attempt < 2 {
                thread::sleep(Duration::from_millis(10));
            }
        }
        bail!(
            "worker {} broker vanished while verifying its lock",
            self.worker.name
        )
    }

    fn process_state(
        &self,
        pid: u32,
        deadline: Instant,
        respect_stop: bool,
    ) -> Result<Option<String>> {
        let script = format!("ps -o stat= -p {pid} 2>/dev/null || true");
        let cap = run_capture(self.shell(&script), None, deadline, respect_stop)?;
        let state = String::from_utf8_lossy(&cap.stdout).trim().to_owned();
        Ok((!state.is_empty()).then_some(state))
    }

    fn pid_alive(&self, pid: u32, deadline: Instant, respect_stop: bool) -> Result<bool> {
        Ok(match self.process_state(pid, deadline, respect_stop)? {
            Some(state) => !state.starts_with('Z') && !state.starts_with('X'),
            None => false,
        })
    }

    fn descendants(
        &self,
        root: u32,
        deadline: Instant,
        respect_stop: bool,
    ) -> Result<Vec<(u32, String)>> {
        // Filter on the worker before transport. Never read the command lines
        // of unrelated processes into the controller or truncate the tree.
        let script = r#"ps -axww -o pid=,ppid=,args= | awk '/[b]a-daemon --render-child|[b]wrap .*--render-child|[b]a-cycles-worker|[b]a-blood-cycles-worker/ {print $1,$2,"renderer"}'"#;
        let cap = run_capture(self.shell(script), None, deadline, respect_stop)?;
        if !cap.status.success() {
            bail!(
                "list processes for worker {}: {}",
                self.worker.name,
                stderr_tail(&cap.stderr)
            );
        }
        let text = String::from_utf8_lossy(&cap.stdout);
        let mut rows = Vec::new();
        for line in text.lines() {
            let Some((pid_s, rest)) = next_word(line) else {
                continue;
            };
            let Some((ppid_s, rest)) = next_word(rest) else {
                continue;
            };
            let (Ok(pid), Ok(ppid)) = (pid_s.parse::<u32>(), ppid_s.parse::<u32>()) else {
                continue;
            };
            rows.push((pid, ppid, rest.trim_start().to_owned()));
        }
        let mut found = Vec::new();
        let mut seen = BTreeSet::new();
        let mut frontier = vec![root];
        while !frontier.is_empty() {
            let mut next = Vec::new();
            for &parent in &frontier {
                for (pid, ppid, args) in &rows {
                    if *ppid == parent && *pid != root && seen.insert(*pid) {
                        found.push((*pid, args.clone()));
                        next.push(*pid);
                    }
                }
            }
            frontier = next;
        }
        Ok(found)
    }

    fn send_signal(
        &self,
        pid: u32,
        signal: &str,
        deadline: Instant,
        respect_stop: bool,
        missing_ok: bool,
    ) -> Result<()> {
        ensure!(
            pid > 1 && matches!(signal, "STOP" | "CONT" | "KILL" | "TERM"),
            "invalid worker signal or pid"
        );
        let _ = (deadline, respect_stop);
        if self.remote {
            let script = if missing_ok {
                format!("kill -s {signal} {pid} 2>/dev/null || true")
            } else {
                format!("kill -s {signal} {pid}")
            };
            let cap = run_capture(self.shell(&script), None, deadline, respect_stop)?;
            if !cap.status.success() {
                bail!(
                    "signal {signal} to worker {} pid {pid} failed: {}",
                    self.worker.name,
                    stderr_tail(&cap.stderr)
                );
            }
            return Ok(());
        }
        #[cfg(unix)]
        {
            let signum = match signal {
                "STOP" => libc::SIGSTOP,
                "CONT" => libc::SIGCONT,
                "KILL" => libc::SIGKILL,
                "TERM" => libc::SIGTERM,
                _ => unreachable!(),
            };
            let pid = i32::try_from(pid).context("worker pid out of range")?;
            // SAFETY: pid was verified from the private runtime lock or its process tree.
            let rc = unsafe { libc::kill(pid, signum) };
            if rc != 0 {
                let error = std::io::Error::last_os_error();
                if missing_ok && error.raw_os_error() == Some(libc::ESRCH) {
                    return Ok(());
                }
                return Err(error)
                    .with_context(|| format!("signal {signal} to worker {}", self.worker.name));
            }
            Ok(())
        }
        #[cfg(not(unix))]
        {
            let _ = missing_ok;
            bail!("local worker signals require Unix");
        }
    }

    fn wait_stopped(&self, pid: u32, want_stopped: bool) -> Result<()> {
        let deadline = self.deadline;
        let until = min_instant(deadline, Instant::now() + Duration::from_secs(5));
        loop {
            crate::check_until(deadline)?;
            let state = self
                .process_state(pid, deadline, true)?
                .with_context(|| format!("worker {} broker {pid} exited", self.worker.name))?;
            if state.starts_with('Z') || state.starts_with('X') {
                bail!("worker {} broker {pid} exited", self.worker.name);
            }
            let stopped = state.starts_with('T') || state.starts_with('t');
            if stopped == want_stopped {
                return Ok(());
            }
            ensure!(
                Instant::now() < until,
                "worker {} broker {pid} did not {}",
                self.worker.name,
                if want_stopped { "stop" } else { "continue" }
            );
            thread::sleep(Duration::from_millis(20));
        }
    }

    fn wait_gone(&self, pid: u32, deadline: Instant, respect_stop: bool) -> Result<()> {
        let until = min_instant(deadline, Instant::now() + Duration::from_secs(10));
        loop {
            tick(deadline, respect_stop)?;
            self.reap_owned();
            let owners = self.lock_owners(deadline, respect_stop)?;
            let alive = self.pid_alive(pid, deadline, respect_stop)?;
            if owners.is_empty() && !alive {
                return Ok(());
            }
            ensure!(
                Instant::now() < until,
                "worker {} broker {pid} did not exit",
                self.worker.name
            );
            thread::sleep(Duration::from_millis(25));
        }
    }

    fn wait_pids_gone(&self, pids: &[u32], deadline: Instant, respect_stop: bool) -> Result<()> {
        let until = min_instant(deadline, Instant::now() + Duration::from_secs(10));
        loop {
            tick(deadline, respect_stop)?;
            let mut alive = false;
            for &pid in pids {
                if self.pid_alive(pid, deadline, respect_stop)? {
                    alive = true;
                    break;
                }
            }
            if !alive {
                return Ok(());
            }
            ensure!(
                Instant::now() < until,
                "worker {} renderer child did not exit",
                self.worker.name
            );
            thread::sleep(Duration::from_millis(25));
        }
    }

    fn reap_owned(&self) {
        if let Ok(mut guard) = self.owned.lock() {
            let done = match guard.as_mut() {
                Some(child) => matches!(child.try_wait(), Ok(Some(_))),
                None => false,
            };
            if done {
                *guard = None;
            }
        }
    }

    fn log_tail(&self) -> String {
        if self.remote {
            return String::new();
        }
        let bytes = fs::read(self.root.join("broker.log")).unwrap_or_default();
        let text = String::from_utf8_lossy(&bytes);
        let trimmed = text.trim();
        if trimmed.is_empty() {
            return String::new();
        }
        let mut tail: Vec<char> = trimmed.chars().rev().take(600).collect();
        tail.reverse();
        format!(
            ": {}",
            tail.into_iter()
                .collect::<String>()
                .replace(['\r', '\n'], " | ")
        )
    }

    fn wait_ready(
        &self,
        until: Instant,
        deadline: Instant,
        respect_stop: bool,
        check_owned: bool,
    ) -> Result<u32> {
        loop {
            tick(deadline, respect_stop)?;
            if let Some(pid) = self.broker_pid(deadline, respect_stop)?
                && self.pid_alive(pid, deadline, respect_stop)?
            {
                return Ok(pid);
            }
            if check_owned {
                let mut exited = None;
                if let Ok(mut guard) = self.owned.lock() {
                    let status = match guard.as_mut() {
                        Some(child) => child.try_wait()?,
                        None => None,
                    };
                    if let Some(status) = status {
                        *guard = None;
                        exited = Some(status.to_string());
                    }
                }
                if let Some(status) = exited {
                    self.reap_owned();
                    bail!(
                        "worker {} broker exited before becoming ready ({status}){}",
                        self.worker.name,
                        self.log_tail()
                    );
                }
            }
            ensure!(
                Instant::now() < until,
                "worker {} broker did not become ready{}",
                self.worker.name,
                self.log_tail()
            );
            thread::sleep(Duration::from_millis(30));
        }
    }
}

// The parent shell owns both children. A failed viewer exits immediately;
// a disconnected controller closes fd 3 and the monitor fences the viewer.
const VIEWER_SUPERVISOR: &str = r#"
set -eu
umask 077
exec 3<&0
"$@" </dev/null 3<&- &
viewer=$!
file=".viewer-$viewer"
echo "$viewer" > "$file"
cleanup() {
  trap - EXIT HUP INT TERM
  kill -KILL "$viewer" 2>/dev/null || :
  wait "$viewer" 2>/dev/null || :
  if [ -n "${monitor-}" ]; then kill "$monitor" 2>/dev/null || :; fi
  rm -f "$file"
}
trap cleanup EXIT HUP INT TERM
( read -r _ <&3 || :; kill -KILL "$viewer" 2>/dev/null || : ) &
monitor=$!
wait "$viewer" || exit $?
"#;

pub struct Viewer {
    pub child: Child,
    remote: bool,
}

impl Drop for Viewer {
    fn drop(&mut self) {
        drop(self.child.stdin.take());
        if self.remote {
            let end = Instant::now() + Duration::from_secs(3);
            while Instant::now() < end {
                if self.child.try_wait().ok().flatten().is_some() {
                    return;
                }
                thread::sleep(Duration::from_millis(20));
            }
        }
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

impl Drop for Lane {
    fn drop(&mut self) {
        let _ = self.cleanup();
    }
}

fn remote_mktemp(host: &str, deadline: Instant) -> Result<PathBuf> {
    tick(deadline, true)?;
    let script = r#"d=$(mktemp -d /tmp/ba-lane.XXXXXX) || exit 1
cd "$d" && pwd -P"#;
    let cap = run_capture(ssh_command(host, script), None, deadline, true)?;
    if !cap.status.success() {
        bail!("create remote worker root: {}", stderr_tail(&cap.stderr));
    }
    let text = String::from_utf8(cap.stdout).context("remote worker root is not UTF-8")?;
    let line = text.trim();
    ensure!(
        line.strip_prefix("/tmp/ba-lane.")
            .or_else(|| line.strip_prefix("/private/tmp/ba-lane."))
            .is_some_and(
                |suffix| suffix.len() == 6 && suffix.bytes().all(|b| b.is_ascii_alphanumeric())
            ),
        "unexpected remote worker root"
    );
    Ok(PathBuf::from(line))
}
