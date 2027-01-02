//! Isolated, zero-leak per-test sandbox for running `ba` and `ba-daemon`.
//!
//! Every sandbox owns private `HOME`, `XDG_*`, `BAKU_RUNTIME_DIR`,
//! `BAKU_STATE_DIR`, `TMPDIR`, and mode-`0700` `BLOOD_DB` directories, strips
//! all ambient `BAKU_*`/`BA_*`/`BLOOD_*`/cloud-key variables, enforces a short
//! `BAKU_RUNTIME_DIR` so Unix socket paths always fit under 100 bytes, and
//! terminates strictly its own processes on `Drop`.

use crate::cli::{CmdOut, DEFAULT_CMD_TIMEOUT, run_command};
use crate::env::{Bins, is_scrubbed_env_key, keep_tmp};
use crate::locks::{TrialGuard, effective_uid, fnv1a64, kill_pids_for_runtime};
use anyhow::{Context, Result};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Child, Command};
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

static COUNTER: AtomicU64 = AtomicU64::new(0);

/// Maximum byte length of `BAKU_RUNTIME_DIR` so `<rt>/s/<16hex>.sock` (24 bytes)
/// and `<rt>/farm/worker-admin.sock` (23 bytes) comfortably stay <= 100 bytes.
const MAX_RUNTIME_ROOT_BYTES: usize = 64;

/// Configuration for creating a [`Sandbox`].
#[derive(Clone, Debug, Default)]
pub struct SandboxOpts {
    /// Enable GPU (`BAKU_GPU=1`) instead of forcing GPU-free CPU mode.
    pub gpu: bool,
    /// Optional custom `Bins` (e.g. cloud-mock or fault-injected wrapper).
    pub bins: Option<Bins>,
    /// Optional override for `BAKU_GPU_SLOT_PREFIX` (shared across sibling nodes).
    pub gpu_slot_prefix: Option<PathBuf>,
    /// Optional `BAKU_CONFIG` file path relative to sandbox; when `false`,
    /// `BAKU_CONFIG` is left unset so Baku uses `XDG_CONFIG_HOME/baku`.
    pub explicit_config: bool,
    /// Optional extra environment variables applied to every command.
    pub extra_env: Vec<(String, String)>,
    /// Optional default command timeout (defaults to 120 s).
    pub timeout: Option<Duration>,
    /// Optional shared `BLOOD_CACHE_DIR` (defaults to `<root>/bcache`).
    pub blood_cache_dir: Option<PathBuf>,
}

/// An isolated execution environment for `ba` and `ba-daemon`.
pub struct Sandbox {
    pub id: String,
    pub bins: Bins,
    pub gpu: bool,
    pub root: PathBuf,
    pub home: PathBuf,
    pub config_home: PathBuf,
    pub data_home: PathBuf,
    pub state_home: PathBuf,
    pub cache_home: PathBuf,
    pub xdg_runtime: PathBuf,
    pub runtime_dir: PathBuf,
    pub state_dir: PathBuf,
    pub tmp_dir: PathBuf,
    pub work_dir: PathBuf,
    pub logs_dir: PathBuf,
    pub blood_db: PathBuf,
    pub blood_cache: PathBuf,
    pub gpu_slot_prefix: PathBuf,
    pub config_file: Option<PathBuf>,
    pub extra_env: Vec<(String, String)>,
    pub timeout: Duration,
    separate_runtime: bool,
    children: Mutex<Vec<Child>>,
    _guard: Option<TrialGuard>,
}

fn mkdir_0700(path: &Path) -> Result<()> {
    fs::create_dir_all(path).with_context(|| format!("mkdir {}", path.display()))?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        fs::set_permissions(path, fs::Permissions::from_mode(0o700))
            .with_context(|| format!("chmod 0700 {}", path.display()))?;
    }
    Ok(())
}

fn unique_tag(label: &str) -> String {
    let seq = COUNTER.fetch_add(1, Ordering::Relaxed);
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos());
    let seed = format!("{}:{}:{}:{}", std::process::id(), seq, nanos, label);
    format!("{:012x}", fnv1a64(seed.as_bytes()) & 0xffff_ffff_ffff)
}

impl Sandbox {
    /// Create a new GPU-free sandbox with default options.
    pub fn new(label: &str) -> Result<Self> {
        Self::with_opts(label, SandboxOpts::default())
    }

    /// Create a new GPU-enabled sandbox (requires `BA_TEAR_GPU=1`).
    pub fn new_gpu(label: &str) -> Result<Self> {
        crate::env::require_gpu(label);
        Self::with_opts(
            label,
            SandboxOpts {
                gpu: true,
                ..SandboxOpts::default()
            },
        )
    }

    /// Create a new sandbox with explicit options.
    pub fn with_opts(label: &str, opts: SandboxOpts) -> Result<Self> {
        let bins = match opts.bins {
            Some(b) => b,
            None => Bins::locate()?.clone(),
        };
        if opts.gpu && !crate::env::gpu_enabled() {
            anyhow::bail!("sandbox '{label}' requested GPU without BA_TEAR_GPU=1");
        }
        let tag = unique_tag(label);
        let root = bins.tmp_base.join(format!("b{tag}"));
        mkdir_0700(&root)?;

        // Keep runtime_dir on NVMe inside `root` whenever it fits Unix socket limits;
        // otherwise place only the tiny socket/lock root in `/tmp/bb-<uid>/<tag>`.
        let inline_rt = root.join("r");
        let (runtime_dir, separate_runtime) =
            if inline_rt.as_os_str().as_encoded_bytes().len() <= MAX_RUNTIME_ROOT_BYTES {
                (inline_rt, false)
            } else {
                let short_base = PathBuf::from(format!("/tmp/bb-{}", effective_uid()));
                mkdir_0700(&short_base)?;
                (short_base.join(&tag), true)
            };

        let home = root.join("h");
        let config_home = root.join("c");
        let data_home = root.join("d");
        let state_home = root.join("xs");
        let cache_home = root.join("cache");
        let xdg_runtime = root.join("xr");
        let state_dir = root.join("s");
        let tmp_dir = root.join("tmp");
        let work_dir = root.join("w");
        let logs_dir = root.join("logs");
        let blood_db = root.join("bdb");
        let blood_cache = opts
            .blood_cache_dir
            .unwrap_or_else(|| root.join("bcache"));
        let locks_dir = root.join("locks");

        for dir in [
            &home,
            &config_home.join("baku"),
            &data_home,
            &state_home,
            &cache_home,
            &xdg_runtime,
            &runtime_dir,
            &state_dir,
            &tmp_dir,
            &work_dir,
            &logs_dir,
            &blood_db,
            &blood_cache,
            &locks_dir,
        ] {
            mkdir_0700(dir)?;
        }

        let gpu_slot_prefix = opts.gpu_slot_prefix.unwrap_or_else(|| {
            if opts.gpu
                && let Some(p) = std::env::var_os("BA_TEAR_GPU_SLOT_PREFIX")
                    .filter(|v| !v.is_empty())
            {
                PathBuf::from(p)
            } else {
                locks_dir.join("gpu")
            }
        });

        let config_file = opts
            .explicit_config
            .then(|| config_home.join("baku/config.json"));

        let guard = TrialGuard::register(&tag, &runtime_dir, &root);

        Ok(Self {
            id: tag,
            bins,
            gpu: opts.gpu,
            root,
            home,
            config_home,
            data_home,
            state_home,
            cache_home,
            xdg_runtime,
            runtime_dir,
            state_dir,
            tmp_dir,
            work_dir,
            logs_dir,
            blood_db,
            blood_cache,
            gpu_slot_prefix,
            config_file,
            extra_env: opts.extra_env,
            timeout: opts.timeout.unwrap_or(DEFAULT_CMD_TIMEOUT),
            separate_runtime,
            children: Mutex::new(Vec::new()),
            _guard: guard,
        })
    }

    /// Build a fully scrubbed, isolated [`Command`] for `program`.
    #[must_use]
    pub fn command(&self, program: &Path) -> Command {
        let mut cmd = Command::new(program);
        cmd.current_dir(&self.work_dir);
        for (k, _) in std::env::vars_os() {
            if let Some(ks) = k.to_str()
                && is_scrubbed_env_key(ks)
            {
                cmd.env_remove(&k);
            }
        }
        let mut path_parts = vec![self.bins.bin_dir.clone()];
        if let Some(ref blood) = self.bins.blood
            && let Some(parent) = blood.parent()
        {
            path_parts.push(parent.to_path_buf());
        }
        for p in std::env::split_paths(&self.bins.host_path) {
            if !path_parts.contains(&p) {
                path_parts.push(p);
            }
        }
        if let Ok(joined) = std::env::join_paths(path_parts) {
            cmd.env("PATH", joined);
        }

        cmd.env("HOME", &self.home)
            .env("XDG_CONFIG_HOME", &self.config_home)
            .env("XDG_DATA_HOME", &self.data_home)
            .env("XDG_STATE_HOME", &self.state_home)
            .env("XDG_CACHE_HOME", &self.cache_home)
            .env("XDG_RUNTIME_DIR", &self.xdg_runtime)
            .env("BAKU_RUNTIME_DIR", &self.runtime_dir)
            .env("BAKU_STATE_DIR", &self.state_dir)
            .env("BAKU_DAEMON_BIN", &self.bins.daemon)
            .env("BAKU_GPU_SLOT_PREFIX", &self.gpu_slot_prefix)
            .env("BAKU_TASKS", "false")
            .env("TMPDIR", &self.tmp_dir)
            .env("BLOOD_DB", &self.blood_db)
            .env("BLOOD_CACHE_DIR", &self.blood_cache);

        if let Some(ref cfg) = self.config_file {
            cmd.env("BAKU_CONFIG", cfg);
        }
        if self.gpu {
            cmd.env("BAKU_GPU", "1").env("BAKU_GPU_SLOTS", "1");
        } else {
            cmd.env("BAKU_GPU", "0")
                .env("BAKU_CYCLES_DEVICE", "CPU")
                .env("CUDA_VISIBLE_DEVICES", "")
                .env("HIP_VISIBLE_DEVICES", "")
                .env("ROCR_VISIBLE_DEVICES", "");
        }
        if let Some(ref blood) = self.bins.blood {
            cmd.env("BLOOD", blood).env("BA_BLOOD_BIN", blood);
        }
        if let Some(ref sdk) = self.bins.blood_sdk {
            cmd.env("BAKU_BLOOD_SDK", sdk);
        }
        if let Some(ref cw) = self.bins.cycles_worker {
            cmd.env("BA_CYCLES_WORKER", cw);
        }
        if let Some(ref ocio) = self.bins.ocio_config {
            cmd.env("OCIO", ocio);
        }
        if let Some(ref edit) = self.bins.edit_lib_dir {
            cmd.env("BAKU_EDIT_LIB_DIR", edit);
        }
        if let Some(lib_dir) = self.bins.bin_dir.parent().map(|p| p.join("lib"))
            && (lib_dir.join("libba_ffi.so").is_file() || lib_dir.join("libba_ffi.dylib").is_file())
        {
            let var = if cfg!(target_os = "macos") {
                "DYLD_LIBRARY_PATH"
            } else {
                "LD_LIBRARY_PATH"
            };
            let mut dirs = vec![lib_dir];
            if let Some(existing) = std::env::var_os(var) {
                dirs.extend(std::env::split_paths(&existing));
            }
            if let Ok(joined) = std::env::join_paths(dirs) {
                cmd.env(var, joined);
            }
        }
        for (k, v) in &self.extra_env {
            cmd.env(k, v);
        }
        cmd
    }

    /// Build a scrubbed `ba` [`Command`].
    #[must_use]
    pub fn ba_cmd(&self) -> Command {
        self.command(&self.bins.ba)
    }

    /// Build a scrubbed `ba daemon serve` [`Command`].
    #[must_use]
    pub fn daemon_cmd(&self) -> Command {
        let mut cmd = self.command(&self.bins.daemon);
        cmd.args(["daemon", "serve"]);
        cmd
    }

    /// Run `ba <args...>` with the sandbox's default timeout.
    pub fn ba(&self, args: &[&str]) -> Result<CmdOut> {
        let mut cmd = self.ba_cmd();
        cmd.args(args);
        run_command(cmd, None, self.timeout)
    }

    /// Run `ba <args...>` with `stdin` bytes.
    pub fn ba_stdin(&self, args: &[&str], stdin: &[u8]) -> Result<CmdOut> {
        let mut cmd = self.ba_cmd();
        cmd.args(args);
        run_command(cmd, Some(stdin), self.timeout)
    }

    /// Run `ba <args...>` with extra environment overrides (`None` unsets a key).
    pub fn ba_env(&self, args: &[&str], env: &[(&str, Option<&str>)]) -> Result<CmdOut> {
        let mut cmd = self.ba_cmd();
        cmd.args(args);
        for (k, v) in env {
            match v {
                Some(val) => {
                    cmd.env(k, val);
                }
                None => {
                    cmd.env_remove(k);
                }
            }
        }
        run_command(cmd, None, self.timeout)
    }

    /// Run `ba --session <session> <args...>`.
    pub fn ba_session(&self, session: &str, args: &[&str]) -> Result<CmdOut> {
        let mut cmd = self.ba_cmd();
        cmd.arg("--session").arg(session).args(args);
        run_command(cmd, None, self.timeout)
    }

    /// Run `ba --session <session> <cmd> --json <params>`.
    pub fn ba_json(
        &self,
        session: &str,
        command: &str,
        params: &serde_json::Value,
    ) -> Result<CmdOut> {
        let payload = serde_json::to_string(params)?;
        self.ba_session(session, &[command, "--json", &payload])
    }

    /// Run a Blood script from stdin: `ba run - --session <session> <extra_args...>`.
    pub fn run_blood(&self, session: &str, code: &str, extra_args: &[&str]) -> Result<CmdOut> {
        let mut cmd = self.ba_cmd();
        cmd.args(["run", "-", "--session", session]).args(extra_args);
        run_command(cmd, Some(code.as_bytes()), self.timeout)
    }

    /// Run a Blood script file: `ba run <path> --session <session> <extra_args...>`.
    pub fn run_blood_file(
        &self,
        session: &str,
        path: &Path,
        extra_args: &[&str],
    ) -> Result<CmdOut> {
        let mut cmd = self.ba_cmd();
        cmd.arg("run")
            .arg(path)
            .args(["--session", session])
            .args(extra_args);
        run_command(cmd, None, self.timeout)
    }

    /// Run a Blood script with `key=value` script arguments after `--`.
    pub fn run_blood_args(
        &self,
        session: &str,
        code: &str,
        extra_args: &[&str],
        kv_args: &[(&str, &str)],
    ) -> Result<CmdOut> {
        let mut cmd = self.ba_cmd();
        cmd.args(["run", "-", "--session", session]).args(extra_args);
        if !kv_args.is_empty() {
            cmd.arg("--");
            for (k, v) in kv_args {
                cmd.arg(format!("{k}={v}"));
            }
        }
        run_command(cmd, Some(code.as_bytes()), self.timeout)
    }

    /// Write a file relative to `work_dir` (creating parent dirs) and return its path.
    pub fn write_file(&self, rel: impl AsRef<Path>, bytes: impl AsRef<[u8]>) -> Result<PathBuf> {
        let path = self.work_dir.join(rel);
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)?;
        }
        fs::write(&path, bytes).with_context(|| format!("write {}", path.display()))?;
        Ok(path)
    }

    /// Path inside `work_dir`.
    #[must_use]
    pub fn path(&self, rel: impl AsRef<Path>) -> PathBuf {
        self.work_dir.join(rel)
    }

    /// Write `XDG_CONFIG_HOME/baku/farm-policy.json`.
    pub fn write_farm_policy(&self, policy: &serde_json::Value) -> Result<PathBuf> {
        let path = self.config_home.join("baku/farm-policy.json");
        fs::write(&path, serde_json::to_vec(policy)?)?;
        Ok(path)
    }

    /// Track a background child so it is killed and reaped when this sandbox drops.
    pub fn track_child(&self, child: Child) {
        if let Ok(mut list) = self.children.lock() {
            list.push(child);
        }
    }

    /// Read the session's `SessionRecord` (`<rt>/sessions/<session>.json`), if present.
    pub fn session_record(&self, session: &str) -> Option<crate::daemon::SessionRecord> {
        let p = crate::locks::session_record_path(&self.runtime_dir, session);
        let text = fs::read_to_string(p).ok()?;
        serde_json::from_str(&text).ok()
    }

    /// Best-effort graceful shutdown of a named session (`--no-start session.shutdown`).
    pub fn shutdown_session(&self, session: &str) {
        let mut cmd = self.ba_cmd();
        cmd.args(["--session", session, "--no-start", "session.shutdown"]);
        let _ = run_command(cmd, None, Duration::from_secs(10));
    }

    /// Force-stop all daemons/brokers owned by this sandbox's `runtime_dir`.
    pub fn stop_all(&self) {
        if let Ok(mut list) = self.children.lock() {
            for mut ch in list.drain(..) {
                if matches!(ch.try_wait(), Ok(None)) {
                    let _ = ch.kill();
                }
                let _ = ch.wait();
            }
        }
        kill_pids_for_runtime(&self.runtime_dir);
    }
}

impl Drop for Sandbox {
    fn drop(&mut self) {
        self.stop_all();
        if !keep_tmp() {
            if self.separate_runtime {
                let _ = fs::remove_dir_all(&self.runtime_dir);
            }
            let _ = fs::remove_dir_all(&self.root);
        } else {
            eprintln!("[ba-tear-bb] kept sandbox {}", self.root.display());
        }
    }
}
