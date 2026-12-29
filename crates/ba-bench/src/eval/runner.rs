//! Hermetic per-trial process runner for `ba-bench eval`.
//!
//! - Isolates each trial in a workspace with zero `.git` / parent-repo leakage,
//!   a short `/tmp/ba-ev-...` `BAKU_RUNTIME_DIR`, and an isolated `TMPDIR`
//!   (both strictly outside `work/` so `ba run` never scans cache files).
//! - Scrubs the environment to an explicit allowlist that preserves OpenCode
//!   provider auth (`HOME`, `XDG_*`, standard API key vars) while stripping
//!   nested-session, Baku-session, and git/cargo leakage.
//! - Uses POSIX `setsid` process-group isolation and `killpg` teardown.

use super::opencode::{self, AgentTelemetry};
use super::scorecard::ModelSpec;
use super::tasks::TaskContext;
use std::ffi::OsString;
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

#[cfg(unix)]
use std::os::unix::process::CommandExt;

const ENV_ALLOWLIST: &[&str] = &[
    "HOME",
    "USER",
    "LOGNAME",
    "SHELL",
    "TERM",
    "LANG",
    "LC_ALL",
    "LC_CTYPE",
    "XDG_DATA_HOME",
    "XDG_CONFIG_HOME",
    "XDG_STATE_HOME",
    "XDG_CACHE_HOME",
    "SSL_CERT_FILE",
    "SSL_CERT_DIR",
    "HTTP_PROXY",
    "HTTPS_PROXY",
    "NO_PROXY",
    "http_proxy",
    "https_proxy",
    "no_proxy",
    "DBUS_SESSION_BUS_ADDRESS",
    "BLOOD",
    "BA_BLOOD_BIN",
    "BA_CYCLES_WORKER",
    "ANTHROPIC_API_KEY",
    "OPENAI_API_KEY",
    "DEEPSEEK_API_KEY",
    "GEMINI_API_KEY",
    "GOOGLE_API_KEY",
    "OPENROUTER_API_KEY",
    "FIREWORKS_API_KEY",
    "OPENCODE_API_KEY",
    "OPENCODE_CONFIG",
    "OPENCODE_CONFIG_DIR",
    "CLAUDE_CODE_OAUTH_TOKEN",
    "CUDA_VISIBLE_DEVICES",
    "NVIDIA_VISIBLE_DEVICES",
];

pub struct AgentRunOutcome {
    pub exit_code: Option<i32>,
    pub timed_out: bool,
    pub transcript: String,
    pub telemetry: Option<AgentTelemetry>,
    pub opencode_jsonl_path: Option<PathBuf>,
    /// Process group ID spawned for the agent (when still needing post-leak-check reap).
    pub pgid: Option<u32>,
}

/// Return the first `.git` entry found at `dir` or any of its ancestors.
pub fn find_git_ancestor(dir: &Path) -> Option<PathBuf> {
    let canon = fs::canonicalize(dir).unwrap_or_else(|_| dir.to_path_buf());
    let mut cur: Option<&Path> = Some(canon.as_path());
    while let Some(p) = cur {
        let dot_git = p.join(".git");
        if dot_git.exists() || dot_git.symlink_metadata().is_ok() {
            return Some(dot_git);
        }
        cur = p.parent();
    }
    None
}

/// Verify that `work_dir` has no `.git` inside it or in any ancestor directory.
pub fn verify_no_git_leakage(work_dir: &Path) -> Result<(), String> {
    if let Some(git) = find_git_ancestor(work_dir) {
        return Err(format!(
            "workspace {} is inside a git repository ({}); parent-repo leakage is forbidden",
            work_dir.display(),
            git.display()
        ));
    }
    Ok(())
}

/// Recursively copy `src` directory contents into `dst` (used when `--out-dir`
/// sits inside a git repo so the trial runs in `/tmp/ba-ew-...` and results are
/// archived back to `<trial_dir>/work`).
pub fn copy_dir_recursive(src: &Path, dst: &Path) -> Result<(), String> {
    fs::create_dir_all(dst).map_err(|e| format!("mkdir {}: {e}", dst.display()))?;
    let entries = fs::read_dir(src).map_err(|e| format!("readdir {}: {e}", src.display()))?;
    for entry in entries.flatten() {
        let p = entry.path();
        let target = dst.join(entry.file_name());
        let Ok(meta) = fs::symlink_metadata(&p) else {
            continue;
        };
        if meta.file_type().is_symlink() {
            continue;
        }
        if meta.is_dir() {
            copy_dir_recursive(&p, &target)?;
        } else if meta.is_file() {
            let _ = fs::copy(&p, &target);
        }
    }
    Ok(())
}

/// Build the sanitized `PATH` with `ba_bin`'s directory (and optional extra bin
/// directory, e.g. `opencode`) prepended.
fn build_path(ba_bin: &Path, extra_bin: Option<&Path>) -> OsString {
    let mut dirs: Vec<PathBuf> = Vec::new();
    if let Some(d) = ba_bin.parent().filter(|p| !p.as_os_str().is_empty()) {
        dirs.push(d.to_path_buf());
    }
    if let Some(d) = extra_bin
        .and_then(Path::parent)
        .filter(|p| !p.as_os_str().is_empty())
        && !dirs.iter().any(|x| x == d)
    {
        dirs.push(d.to_path_buf());
    }
    if let Some(existing) = std::env::var_os("PATH") {
        for d in std::env::split_paths(&existing) {
            if !dirs.iter().any(|x| x == &d) {
                dirs.push(d);
            }
        }
    }
    std::env::join_paths(dirs).unwrap_or_else(|_| OsString::from("/usr/local/bin:/usr/bin:/bin"))
}

/// Apply the hermetic environment to `cmd`.
#[allow(clippy::too_many_arguments)]
pub fn apply_isolated_env(
    cmd: &mut Command,
    ctx: &TaskContext,
    task_id: &str,
    model_id: &str,
    trial: usize,
    prompt_file: &Path,
    extra_bin: Option<&Path>,
) {
    cmd.env_clear();
    for &key in ENV_ALLOWLIST {
        if let Some(val) = std::env::var_os(key)
            && !val.is_empty()
        {
            cmd.env(key, val);
        }
    }
    cmd.env("PATH", build_path(&ctx.ba_bin, extra_bin));
    cmd.env("BAKU_RUNTIME_DIR", &ctx.runtime_dir);
    cmd.env("BAKU_STATE_DIR", ctx.tmp_dir.join("baku-state"));
    cmd.env("XDG_CONFIG_HOME", ctx.tmp_dir.join("xdg-config"));
    cmd.env("BAKU_BIN", &ctx.ba_bin);
    cmd.env("BAKU_DAEMON_BIN", &ctx.daemon_bin);
    cmd.env("BA_OFFLINE", "1");
    if task_id == "farm-url-ext-single-upload" {
        cmd.env("BAKU_EXT_ALLOW_LOOPBACK", "1");
    }
    if ctx.device == "CPU" {
        cmd.env("BAKU_GPU", "0");
    }
    cmd.env("TMPDIR", &ctx.tmp_dir);
    cmd.env("TMP", &ctx.tmp_dir);
    cmd.env("TEMP", &ctx.tmp_dir);
    cmd.env("BA_EVAL_TASK", task_id);
    cmd.env("BA_EVAL_MODEL", model_id);
    cmd.env("BA_EVAL_TRIAL", trial.to_string());
    cmd.env("BA_EVAL_PROMPT_FILE", prompt_file);
    cmd.env("BA_EVAL_WORK_DIR", &ctx.work_dir);
    cmd.env("BA_EVAL_DEVICE", &ctx.device);
}

fn configure_process_group(cmd: &mut Command) {
    #[cfg(unix)]
    unsafe {
        cmd.pre_exec(|| {
            if libc::setsid() == -1 {
                return Err(std::io::Error::last_os_error());
            }
            Ok(())
        });
    }
    #[cfg(not(unix))]
    let _ = cmd;
}

/// Terminate an entire POSIX process group (`SIGTERM`, brief grace, `SIGKILL`).
pub fn kill_process_group(pgid: u32) {
    #[cfg(unix)]
    {
        if pgid == 0 {
            return;
        }
        let pid = pgid as libc::pid_t;
        unsafe {
            let rc = libc::killpg(pid, libc::SIGTERM);
            if rc == 0 {
                std::thread::sleep(Duration::from_millis(200));
                let _ = libc::killpg(pid, libc::SIGKILL);
            }
        }
    }
    #[cfg(not(unix))]
    let _ = pgid;
}

fn wait_with_timeout(
    child: &mut std::process::Child,
    pgid: u32,
    timeout: Duration,
) -> (Option<i32>, bool) {
    let deadline = Instant::now() + timeout;
    loop {
        match child.try_wait() {
            Ok(Some(status)) => return (status.code(), false),
            Ok(None) => {
                if Instant::now() >= deadline {
                    kill_process_group(pgid);
                    let _ = child.kill();
                    let _ = child.wait();
                    return (None, true);
                }
                std::thread::sleep(Duration::from_millis(100));
            }
            Err(_) => {
                kill_process_group(pgid);
                let _ = child.kill();
                let _ = child.wait();
                return (None, false);
            }
        }
    }
}

/// Minimal OpenCode v2 config written into each trial's isolated
/// `XDG_CONFIG_HOME/opencode/opencode.json` so blind agents cannot read,
/// search, or edit paths outside their trial `work/` directory (and host
/// plugins/skills cannot leak in).
pub const ISOLATED_OPENCODE_CONFIG: &str = "{\n  \"$schema\": \"https://opencode.ai/config.json\",\n  \"permissions\": [\n    { \"action\": \"external_directory\", \"resource\": \"*\", \"effect\": \"deny\" }\n  ]\n}\n";

/// Write the hermetic `opencode/opencode.json` inside `xdg_config_home`.
pub fn write_isolated_opencode_config(xdg_config_home: &Path) -> Result<PathBuf, String> {
    let dir = xdg_config_home.join("opencode");
    fs::create_dir_all(&dir).map_err(|e| format!("mkdir {}: {e}", dir.display()))?;
    let path = dir.join("opencode.json");
    fs::write(&path, ISOLATED_OPENCODE_CONFIG)
        .map_err(|e| format!("write {}: {e}", path.display()))?;
    Ok(path)
}

/// Run a headless `opencode run --format json --archived --standalone --auto` trial.
#[allow(clippy::too_many_arguments)]
pub fn run_opencode(
    opencode_bin: &Path,
    model: &ModelSpec,
    task_id: &str,
    trial: usize,
    ctx: &TaskContext,
    prompt_file: &Path,
    prompt_text: &str,
    timeout: Duration,
) -> AgentRunOutcome {
    let jsonl_path = ctx.task_dir.join("opencode.jsonl");
    let stderr_path = ctx.task_dir.join("agent_stderr.log");
    let (Ok(out_file), Ok(err_file)) = (fs::File::create(&jsonl_path), fs::File::create(&stderr_path))
    else {
        return AgentRunOutcome {
            exit_code: None,
            timed_out: false,
            transcript: "failed to create opencode.jsonl / agent_stderr.log\n".to_string(),
            telemetry: None,
            opencode_jsonl_path: None,
            pgid: None,
        };
    };

    let mut cmd = Command::new(opencode_bin);
    cmd.arg("run")
        .arg("--format")
        .arg("json")
        .arg("--archived")
        .arg("--standalone")
        .arg("--auto")
        .arg("--model")
        .arg(&model.id)
        .arg("--title")
        .arg(format!("ba-eval:{task_id}:{}:t{trial}", model.display_label()));
    if let Some(agent) = &model.agent
        && !agent.trim().is_empty()
    {
        cmd.arg("--agent").arg(agent);
    }
    for extra in &model.extra_args {
        cmd.arg(extra);
    }
    cmd.arg(prompt_text);

    cmd.current_dir(&ctx.work_dir)
        .stdin(Stdio::null())
        .stdout(Stdio::from(out_file))
        .stderr(Stdio::from(err_file));
    let xdg_config_home = ctx.tmp_dir.join("xdg-config");
    if let Err(e) = write_isolated_opencode_config(&xdg_config_home) {
        return AgentRunOutcome {
            exit_code: None,
            timed_out: false,
            transcript: format!("failed to write isolated opencode config: {e}\n"),
            telemetry: None,
            opencode_jsonl_path: None,
            pgid: None,
        };
    }
    apply_isolated_env(
        &mut cmd,
        ctx,
        task_id,
        &model.id,
        trial,
        prompt_file,
        Some(opencode_bin),
    );
    cmd.env("XDG_CONFIG_HOME", &xdg_config_home);
    cmd.env_remove("OPENCODE_CONFIG");
    cmd.env_remove("OPENCODE_CONFIG_DIR");
    configure_process_group(&mut cmd);

    let mut child = match cmd.spawn() {
        Ok(c) => c,
        Err(e) => {
            return AgentRunOutcome {
                exit_code: None,
                timed_out: false,
                transcript: format!("spawn {} failed: {e}\n", opencode_bin.display()),
                telemetry: None,
                opencode_jsonl_path: None,
                pgid: None,
            };
        }
    };
    let pgid = child.id();
    let (exit_code, timed_out) = wait_with_timeout(&mut child, pgid, timeout);

    let raw_jsonl = fs::read_to_string(&jsonl_path).unwrap_or_default();
    let raw_stderr = fs::read_to_string(&stderr_path).unwrap_or_default();
    let tel = opencode::parse_opencode_jsonl(&raw_jsonl);
    let mut transcript = opencode::format_opencode_transcript(&tel, &raw_stderr);
    if timed_out {
        transcript.push_str(&format!("\n[timeout after {}s]\n", timeout.as_secs()));
    }

    AgentRunOutcome {
        exit_code,
        timed_out,
        transcript,
        telemetry: Some(tel),
        opencode_jsonl_path: Some(jsonl_path),
        pgid: if timed_out { None } else { Some(pgid) },
    }
}

/// Run a custom `--agent-cmd` shell template inside the hermetic workspace.
#[allow(clippy::too_many_arguments)]
pub fn run_agent_cmd(
    template: &str,
    model_id: &str,
    task_id: &str,
    trial: usize,
    ctx: &TaskContext,
    prompt_file: &Path,
    prompt_text: &str,
    timeout: Duration,
) -> AgentRunOutcome {
    let expanded = template
        .replace("{prompt_file}", &prompt_file.to_string_lossy())
        .replace("{work_dir}", &ctx.work_dir.to_string_lossy())
        .replace("{task}", task_id)
        .replace("{model}", model_id)
        .replace("{trial}", &trial.to_string());

    let out_file_path = ctx.task_dir.join("agent_stdio.tmp");
    let Ok(out_file) = fs::File::create(&out_file_path) else {
        return AgentRunOutcome {
            exit_code: None,
            timed_out: false,
            transcript: "failed to create agent_stdio.tmp\n".to_string(),
            telemetry: None,
            opencode_jsonl_path: None,
            pgid: None,
        };
    };
    let Ok(err_file) = out_file.try_clone() else {
        return AgentRunOutcome {
            exit_code: None,
            timed_out: false,
            transcript: "failed to clone agent_stdio.tmp\n".to_string(),
            telemetry: None,
            opencode_jsonl_path: None,
            pgid: None,
        };
    };

    let mut cmd = if cfg!(windows) {
        let mut c = Command::new("cmd");
        c.args(["/C", &expanded]);
        c
    } else {
        let mut c = Command::new("sh");
        c.args(["-c", &expanded]);
        c
    };
    cmd.current_dir(&ctx.work_dir)
        .stdin(Stdio::piped())
        .stdout(Stdio::from(out_file))
        .stderr(Stdio::from(err_file));
    apply_isolated_env(&mut cmd, ctx, task_id, model_id, trial, prompt_file, None);
    configure_process_group(&mut cmd);

    let mut child = match cmd.spawn() {
        Ok(c) => c,
        Err(e) => {
            return AgentRunOutcome {
                exit_code: None,
                timed_out: false,
                transcript: format!("spawn agent command failed: {e}\n"),
                telemetry: None,
                opencode_jsonl_path: None,
                pgid: None,
            };
        }
    };
    if let Some(mut stdin) = child.stdin.take() {
        let _ = stdin.write_all(prompt_text.as_bytes());
    }
    let pgid = child.id();
    let (exit_code, timed_out) = wait_with_timeout(&mut child, pgid, timeout);

    let mut transcript = fs::read_to_string(&out_file_path).unwrap_or_default();
    let _ = fs::remove_file(&out_file_path);
    if timed_out {
        transcript.push_str(&format!("\n[timeout after {}s]\n", timeout.as_secs()));
    }

    AgentRunOutcome {
        exit_code,
        timed_out,
        transcript,
        telemetry: None,
        opencode_jsonl_path: None,
        pgid: if timed_out { None } else { Some(pgid) },
    }
}

/// Resolve the `opencode` binary from `--opencode`, `$OPENCODE_BIN`, `PATH`, or
/// `~/.opencode/bin/opencode`.
pub fn resolve_opencode_bin(explicit: Option<&Path>) -> Result<PathBuf, String> {
    if let Some(p) = explicit {
        return if p.is_file() {
            Ok(p.to_path_buf())
        } else {
            Err(format!("--opencode binary not found: {}", p.display()))
        };
    }
    if let Some(env_p) = std::env::var_os("OPENCODE_BIN").filter(|v| !v.is_empty()) {
        let p = PathBuf::from(env_p);
        if p.is_file() {
            return Ok(p);
        }
    }
    if let Some(path_var) = std::env::var_os("PATH") {
        for dir in std::env::split_paths(&path_var) {
            let cand = dir.join("opencode");
            if cand.is_file() {
                return Ok(cand);
            }
        }
    }
    if let Some(home) = std::env::var_os("HOME") {
        let cand = PathBuf::from(home).join(".opencode/bin/opencode");
        if cand.is_file() {
            return Ok(cand);
        }
    }
    Err("could not find `opencode` on PATH or ~/.opencode/bin/opencode (pass --opencode PATH)".to_string())
}

/// Sanitize a model ID or label into a safe filesystem directory slug.
pub fn slugify(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut prev_dash = false;
    for ch in s.chars() {
        if ch.is_ascii_alphanumeric() || ch == '.' || ch == '_' {
            out.push(ch.to_ascii_lowercase());
            prev_dash = false;
        } else if !prev_dash && !out.is_empty() {
            out.push('-');
            prev_dash = true;
        }
    }
    let trimmed = out.trim_matches('-');
    if trimmed.is_empty() {
        "model".to_string()
    } else {
        trimmed.to_string()
    }
}
