//! Multi-process Baku Farm cluster helper (real `ba` + `ba-daemon` brokers on
//! isolated loopback identities, zero internal Baku crate imports).

use crate::cli::run_command;
use crate::env::Bins;
use crate::locks::{lock_holder_pids, send_signal, try_flock_shared, wait_lock_gone};
use crate::sandbox::{Sandbox, SandboxOpts};
use anyhow::{Context, Result, bail, ensure};
use serde_json::{Value, json};
use std::fs::{self, File, OpenOptions};
use std::path::PathBuf;
use std::process::Stdio;
use std::time::{Duration, Instant};

/// One isolated Baku Farm node (home, worker, or dual-role).
pub struct FarmNode {
    pub name: String,
    pub sb: Sandbox,
}

impl FarmNode {
    /// Create a new loopback CPU farm node.
    pub fn new(label: &str, name: &str) -> Result<Self> {
        Self::with_policy(
            label,
            name,
            &json!({ "loopback": true, "device": "CPU" }),
            SandboxOpts::default(),
        )
    }

    /// Create a new farm node with custom `farm-policy.json` and [`SandboxOpts`].
    pub fn with_policy(
        label: &str,
        name: &str,
        policy: &Value,
        opts: SandboxOpts,
    ) -> Result<Self> {
        let sb = Sandbox::with_opts(&format!("{label}-{name}"), opts)?;
        sb.write_farm_policy(policy)?;
        Ok(Self {
            name: name.to_owned(),
            sb,
        })
    }

    /// Query this node's 64-hex public farm identity via `ba-daemon --farm-admin id`.
    pub fn id(&self) -> Result<String> {
        let mut cmd = self.sb.daemon_cmd();
        cmd.args(["--farm-admin", "id"]);
        let out = run_command(cmd, None, Duration::from_secs(30))?;
        ensure!(
            out.success(),
            "farm-admin id failed on {}:\n{}",
            self.name,
            out.summary()
        );
        let id = out.stdout.trim().to_owned();
        ensure!(
            id.len() == 64 && id.bytes().all(|b| b.is_ascii_hexdigit()),
            "expected 64-hex farm id on {}, got {id:?}",
            self.name
        );
        Ok(id)
    }

    /// Read `self_id` from `XDG_CONFIG_HOME/baku/workers.json`, if present.
    #[must_use]
    pub fn stored_self_id(&self) -> Option<String> {
        let p = self.sb.config_home.join("baku/workers.json");
        let v: Value = serde_json::from_str(&fs::read_to_string(p).ok()?).ok()?;
        v.get("self_id")?.as_str().map(str::to_owned)
    }

    /// Run `ba status` and return the parsed JSON.
    pub fn status(&self) -> Result<Value> {
        let out = self.sb.ba(&["status"])?;
        ensure!(
            out.success(),
            "ba status failed on {}:\n{}",
            self.name,
            out.summary()
        );
        out.json()
    }

    /// Poll `ba status` until `pred(&status)` returns `true` or `timeout` elapses.
    pub fn wait_status<F>(&self, timeout: Duration, desc: &str, mut pred: F) -> Result<Value>
    where
        F: FnMut(&Value) -> bool,
    {
        let deadline = Instant::now() + timeout;
        loop {
            let last = match self.status() {
                Ok(v) => {
                    if pred(&v) {
                        return Ok(v);
                    }
                    v.to_string()
                }
                Err(e) => format!("err: {e:#}"),
            };
            let now = Instant::now();
            if now >= deadline {
                bail!(
                    "timed out after {timeout:?} waiting for {desc} on node {}; last={last}",
                    self.name,
                );
            }
            std::thread::sleep(Duration::from_millis(50).min(deadline - now));
        }
    }

    /// Return all broker lock file paths in `<rt>/farm/`.
    #[must_use]
    pub fn broker_lock_paths(&self) -> Vec<PathBuf> {
        let dir = self.sb.runtime_dir.join("farm");
        let mut out = Vec::new();
        for name in ["broker.lock", "home-broker.lock", "worker-broker.lock"] {
            let p = dir.join(name);
            if p.exists() {
                out.push(p);
            }
        }
        out
    }

    /// Return all live PIDs holding any broker lock on this node.
    #[must_use]
    pub fn broker_pids(&self) -> Vec<u32> {
        let mut pids = Vec::new();
        for lock in self.broker_lock_paths() {
            for pid in lock_holder_pids(&lock) {
                if !pids.contains(&pid) {
                    pids.push(pid);
                }
            }
        }
        pids
    }

    /// Signal this node's live broker(s) (e.g. `libc::SIGKILL` for crash tests).
    #[cfg(unix)]
    pub fn kill_broker(&self, sig: i32) -> Vec<u32> {
        let locks = self.broker_lock_paths();
        let pids = self.broker_pids();
        for &pid in &pids {
            let _ = send_signal(pid, sig);
        }
        if sig == libc::SIGKILL {
            for lock in &locks {
                let _ = wait_lock_gone(lock, Duration::from_secs(5));
            }
        }
        pids
    }

    /// Spawn `ba-daemon --farm-worker --resume --cpu` in the background (tracked by `sb`).
    pub fn resume_worker(&self, extra_args: &[&str]) -> Result<u32> {
        let log_path = self.sb.logs_dir.join("farm-worker-resume.log");
        let log = OpenOptions::new()
            .create(true)
            .append(true)
            .open(&log_path)?;
        let log2 = log.try_clone()?;
        let mut cmd = self.sb.daemon_cmd();
        cmd.args(["--farm-worker", "--resume"]);
        if !self.sb.gpu {
            cmd.arg("--cpu");
        }
        cmd.args(extra_args)
            .stdin(Stdio::null())
            .stdout(Stdio::from(log))
            .stderr(Stdio::from(log2));
        let child = cmd.spawn().context("spawn --farm-worker --resume")?;
        let pid = child.id();
        self.sb.track_child(child);
        Ok(pid)
    }

    /// Spawn `ba-daemon --farm-home --resume` in the background (tracked by `sb`).
    pub fn resume_home(&self, extra_args: &[&str]) -> Result<u32> {
        let log_path = self.sb.logs_dir.join("farm-home-resume.log");
        let log = OpenOptions::new()
            .create(true)
            .append(true)
            .open(&log_path)?;
        let log2 = log.try_clone()?;
        let mut cmd = self.sb.daemon_cmd();
        cmd.args(["--farm-home", "--resume"])
            .args(extra_args)
            .stdin(Stdio::null())
            .stdout(Stdio::from(log))
            .stderr(Stdio::from(log2));
        let child = cmd.spawn().context("spawn --farm-home --resume")?;
        let pid = child.id();
        self.sb.track_child(child);
        Ok(pid)
    }

    /// Hold the shared local-priority foreground demand lock (`<rt>/farm/foreground`).
    /// Dropping the returned `File` releases the lock.
    #[cfg(unix)]
    pub fn hold_foreground_lock(&self) -> Result<File> {
        let dir = self.sb.runtime_dir.join("farm");
        fs::create_dir_all(&dir)?;
        let path = dir.join("foreground");
        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(&path)?;
        ensure!(
            try_flock_shared(&file),
            "could not acquire shared foreground lock {}",
            path.display()
        );
        Ok(file)
    }

    /// Read all logs in `<rt>/farm/` and `<root>/logs/` for failure diagnostics.
    #[must_use]
    pub fn dump_logs(&self) -> String {
        let mut out = String::new();
        for dir in [
            self.sb.logs_dir.clone(),
            self.sb.runtime_dir.join("farm"),
            self.sb.runtime_dir.join("logs"),
            self.sb.state_dir.join("farm"),
        ] {
            if let Ok(entries) = fs::read_dir(&dir) {
                for e in entries.flatten() {
                    let p = e.path();
                    if p.extension().and_then(|s| s.to_str()) == Some("log")
                        && let Ok(t) = fs::read_to_string(&p)
                    {
                        let tail = if t.len() > 2000 {
                            &t[t.len() - 2000..]
                        } else {
                            &t
                        };
                        out.push_str(&format!("--- {} ---\n{}\n", p.display(), tail));
                    }
                }
            }
        }
        out
    }
}

/// An isolated loopback cluster: one `home` node and `N` `workers`.
pub struct FarmCluster {
    pub label: String,
    pub home: FarmNode,
    pub workers: Vec<FarmNode>,
    pub worker_ids: Vec<String>,
    bins: Option<Bins>,
    policy: Value,
}

impl FarmCluster {
    /// Create a home node plus `num_workers` unpaired loopback CPU workers.
    pub fn new(label: &str, num_workers: usize) -> Result<Self> {
        Self::with_config(
            label,
            num_workers,
            json!({ "loopback": true, "device": "CPU" }),
            None,
        )
    }

    /// Create a cluster with custom `farm-policy.json` and optional `Bins`.
    pub fn with_config(
        label: &str,
        num_workers: usize,
        policy: Value,
        bins: Option<Bins>,
    ) -> Result<Self> {
        let home = FarmNode::with_policy(
            label,
            "home",
            &policy,
            SandboxOpts {
                bins: bins.clone(),
                ..SandboxOpts::default()
            },
        )?;
        let mut cluster = Self {
            label: label.to_owned(),
            home,
            workers: Vec::new(),
            worker_ids: Vec::new(),
            bins,
            policy,
        };
        for _ in 0..num_workers {
            cluster.add_worker()?;
        }
        Ok(cluster)
    }

    /// Add a new unpaired worker node and return its index.
    pub fn add_worker(&mut self) -> Result<usize> {
        let idx = self.workers.len();
        let node = FarmNode::with_policy(
            &self.label,
            &format!("w{idx}"),
            &self.policy,
            SandboxOpts {
                bins: self.bins.clone(),
                ..SandboxOpts::default()
            },
        )?;
        let id = node.id()?;
        self.workers.push(node);
        self.worker_ids.push(id);
        Ok(idx)
    }

    /// Authorize `workers[idx]` for `session` on `home` and join via private stdin pipe.
    /// Returns the ticket string (empty if already trusted).
    pub fn pair_worker(&self, session: &str, idx: usize) -> Result<String> {
        let wid = &self.worker_ids[idx];
        let host_out = self.home.sb.ba_session(session, &["worker", "host", wid])?;
        ensure!(
            host_out.success(),
            "worker host failed for w{idx} ({wid}):\n{}",
            host_out.summary()
        );
        let ticket = host_out.stdout.trim().to_owned();
        if !ticket.is_empty() {
            let mut stdin_bytes = ticket.as_bytes().to_vec();
            stdin_bytes.push(b'\n');
            let join_out = self.workers[idx]
                .sb
                .ba_stdin(&["worker", "join", "-"], &stdin_bytes)?;
            ensure!(
                join_out.success(),
                "worker join failed for w{idx}:\n{}",
                join_out.summary()
            );
        }
        Ok(ticket)
    }

    /// Pair every worker for `session` and wait until all expected workers (including
    /// home if `include_home` is true) report `state == "idle"`.
    pub fn pair_all(&self, session: &str, timeout: Duration) -> Result<Value> {
        for i in 0..self.workers.len() {
            self.pair_worker(session, i)?;
        }
        self.wait_remote_workers_idle(timeout)
    }

    /// Wait until every paired worker ID in `self.worker_ids` appears as `state == "idle"`
    /// in `home`'s `ba status`.
    pub fn wait_remote_workers_idle(&self, timeout: Duration) -> Result<Value> {
        let expected = self.worker_ids.clone();
        self.home.wait_status(
            timeout,
            &format!("{} remote workers idle", expected.len()),
            |st| {
                let Some(arr) = st.pointer("/farm/workers").and_then(Value::as_array) else {
                    return false;
                };
                expected.iter().all(|wid| {
                    arr.iter().any(|w| {
                        w.get("id").and_then(Value::as_str) == Some(wid.as_str())
                            && w.get("state").and_then(Value::as_str) == Some("idle")
                    })
                })
            },
        )
    }

    /// Wait until at least `count` entries in `.farm.workers` have `state == "idle"`.
    pub fn wait_idle_count(&self, count: usize, timeout: Duration) -> Result<Value> {
        self.home
            .wait_status(timeout, &format!("{count} idle workers"), |st| {
                st.pointer("/farm/workers")
                    .and_then(Value::as_array)
                    .is_some_and(|arr| {
                        arr.iter()
                            .filter(|w| w.get("state").and_then(Value::as_str) == Some("idle"))
                            .count()
                            == count
                    })
            })
    }
}

impl Drop for FarmCluster {
    fn drop(&mut self) {
        // Stop workers before home so no worker spins trying to reconnect;
        // each FarmNode's Sandbox::drop also kills strictly its own runtime PIDs.
        for w in &self.workers {
            w.sb.stop_all();
        }
        self.home.sb.stop_all();
    }
}
