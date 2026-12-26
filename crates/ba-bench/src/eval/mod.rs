//! On-demand real-agent Baku Eval Suite (`ba-bench eval`).
//!
//! Strictly on-demand: never invoked automatically by CI or `cargo test`.
//! Outputs TOML scorecards and Markdown summaries only (zero JSON).

mod bku1;
mod oracle;
mod scorecard;
mod tasks;
#[cfg(test)]
mod tests;

use scorecard::{OracleCheck, Scorecard, TaskResult, compare_scorecards};
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};
use tasks::{ALL_TASKS, TaskContext, TaskSpec};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EvalMode {
    Agent,
    OracleSmoke,
}

impl EvalMode {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Agent => "agent",
            Self::OracleSmoke => "oracle-smoke",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EvalArgs {
    pub list: bool,
    pub all: bool,
    pub tasks: Vec<String>,
    pub mode: Option<EvalMode>,
    pub agent_cmd: Option<String>,
    pub compare: Option<(PathBuf, PathBuf)>,
    pub out_md: Option<PathBuf>,
    pub out_dir: Option<PathBuf>,
    pub ba_bin: Option<PathBuf>,
    pub daemon_bin: Option<PathBuf>,
    pub skill_path: Option<PathBuf>,
    pub device: String,
    pub timeout_secs: u64,
    pub label: Option<String>,
    pub keep: bool,
    pub help: bool,
}

impl Default for EvalArgs {
    fn default() -> Self {
        Self {
            list: false,
            all: false,
            tasks: Vec::new(),
            mode: None,
            agent_cmd: None,
            compare: None,
            out_md: None,
            out_dir: None,
            ba_bin: None,
            daemon_bin: None,
            skill_path: None,
            device: "CPU".to_string(),
            timeout_secs: 600,
            label: None,
            keep: false,
            help: false,
        }
    }
}

pub fn usage() -> &'static str {
    "\
ba-bench eval - on-demand real-agent Baku evaluation suite (TOML + Markdown, zero JSON)

USAGE:
    ba-bench eval --list
    ba-bench eval (--task <id> | --all) --mode oracle-smoke [OPTIONS]
    ba-bench eval (--task <id> | --all) --mode agent --agent-cmd CMD [OPTIONS]
    ba-bench eval --compare <baseline.toml> <candidate.toml> [--out-md PATH]

OPTIONS:
    --list                 list all available eval tasks and exit
    --task ID              run one task (repeatable)
    --all                  run all 6 eval tasks
    --mode MODE            `agent` or `oracle-smoke`
    --agent-cmd CMD        shell command to invoke the agent inside each isolated workspace
                           (receives PROMPT.md on stdin; supports {prompt_file}, {work_dir},
                           {task} placeholders and BA_EVAL_* + BAKU_RUNTIME_DIR env vars)
    --compare BASE CAND    diff two TOML scorecards side-by-side (Markdown)
    --out-md PATH          also write --compare Markdown output to PATH
    --out-dir DIR          directory for workspaces, scorecard.toml, and summary.md
    --ba PATH              path to `ba` binary (default: $BAKU_BIN or `ba` on PATH)
    --daemon PATH          path to `ba-daemon` (default: $BAKU_DAEMON_BIN or sibling of `ba`)
    --skill PATH           path to SKILL.md copied into each workspace
    --device DEV           Cycles device: CPU or GPU (default: CPU)
    --timeout-secs N       per-task timeout in seconds for --mode agent (default: 600)
    --label NAME           label recorded in scorecard.toml (default: mode name)
    --keep                 keep isolated BAKU_RUNTIME_DIR after cleanup
    -h, --help             show this help
"
}

pub fn parse(raw: &[String]) -> Result<EvalArgs, String> {
    let mut args = EvalArgs::default();
    let mut i = 0usize;
    let next_val = |raw: &[String], idx: usize, flag: &str| -> Result<String, String> {
        raw.get(idx + 1)
            .cloned()
            .ok_or_else(|| format!("{flag} needs a value"))
    };
    while i < raw.len() {
        let arg = raw[i].as_str();
        match arg {
            "--help" | "-h" => args.help = true,
            "--list" => args.list = true,
            "--all" => args.all = true,
            "--keep" => args.keep = true,
            "--task" => {
                args.tasks.push(next_val(raw, i, arg)?);
                i += 1;
            }
            "--mode" => {
                args.mode = Some(parse_mode(&next_val(raw, i, arg)?)?);
                i += 1;
            }
            "--agent-cmd" => {
                args.agent_cmd = Some(next_val(raw, i, arg)?);
                i += 1;
            }
            "--compare" => {
                let base = raw
                    .get(i + 1)
                    .ok_or_else(|| "--compare needs <baseline.toml> <candidate.toml>".to_string())?;
                let cand = raw
                    .get(i + 2)
                    .ok_or_else(|| "--compare needs <baseline.toml> <candidate.toml>".to_string())?;
                args.compare = Some((PathBuf::from(base), PathBuf::from(cand)));
                i += 2;
            }
            "--out-md" => {
                args.out_md = Some(PathBuf::from(next_val(raw, i, arg)?));
                i += 1;
            }
            "--out-dir" => {
                args.out_dir = Some(PathBuf::from(next_val(raw, i, arg)?));
                i += 1;
            }
            "--ba" => {
                args.ba_bin = Some(PathBuf::from(next_val(raw, i, arg)?));
                i += 1;
            }
            "--daemon" => {
                args.daemon_bin = Some(PathBuf::from(next_val(raw, i, arg)?));
                i += 1;
            }
            "--skill" => {
                args.skill_path = Some(PathBuf::from(next_val(raw, i, arg)?));
                i += 1;
            }
            "--device" => {
                args.device = next_val(raw, i, arg)?.to_ascii_uppercase();
                i += 1;
            }
            "--timeout-secs" => {
                args.timeout_secs = parse_timeout(&next_val(raw, i, arg)?)?;
                i += 1;
            }
            "--label" => {
                args.label = Some(next_val(raw, i, arg)?);
                i += 1;
            }
            other if other.starts_with("--task=") => {
                args.tasks.push(other["--task=".len()..].to_string());
            }
            other if other.starts_with("--mode=") => {
                args.mode = Some(parse_mode(&other["--mode=".len()..])?);
            }
            other if other.starts_with("--agent-cmd=") => {
                args.agent_cmd = Some(other["--agent-cmd=".len()..].to_string());
            }
            other if other.starts_with("--out-md=") => {
                args.out_md = Some(PathBuf::from(&other["--out-md=".len()..]));
            }
            other if other.starts_with("--out-dir=") => {
                args.out_dir = Some(PathBuf::from(&other["--out-dir=".len()..]));
            }
            other if other.starts_with("--ba=") => {
                args.ba_bin = Some(PathBuf::from(&other["--ba=".len()..]));
            }
            other if other.starts_with("--daemon=") => {
                args.daemon_bin = Some(PathBuf::from(&other["--daemon=".len()..]));
            }
            other if other.starts_with("--skill=") => {
                args.skill_path = Some(PathBuf::from(&other["--skill=".len()..]));
            }
            other if other.starts_with("--device=") => {
                args.device = other["--device=".len()..].to_ascii_uppercase();
            }
            other if other.starts_with("--timeout-secs=") => {
                args.timeout_secs = parse_timeout(&other["--timeout-secs=".len()..])?;
            }
            other if other.starts_with("--label=") => {
                args.label = Some(other["--label=".len()..].to_string());
            }
            other => {
                return Err(format!(
                    "unknown eval argument {other:?}; run `ba-bench eval --help`"
                ));
            }
        }
        i += 1;
    }

    if args.help || args.list || args.compare.is_some() {
        return Ok(args);
    }
    if !args.all && args.tasks.is_empty() {
        return Err("specify --task <id>, --all, --list, or --compare".to_string());
    }
    if args.all && !args.tasks.is_empty() {
        return Err("--all and --task are mutually exclusive".to_string());
    }
    for id in &args.tasks {
        if tasks::find_task(id).is_none() {
            return Err(format!("unknown task {id:?}; run `ba-bench eval --list`"));
        }
    }
    let Some(mode) = args.mode else {
        return Err("--mode <agent|oracle-smoke> is required".to_string());
    };
    if mode == EvalMode::Agent
        && args
            .agent_cmd
            .as_deref()
            .is_none_or(|s| s.trim().is_empty())
    {
        return Err("--mode agent requires --agent-cmd \"...\"".to_string());
    }
    Ok(args)
}

fn parse_mode(s: &str) -> Result<EvalMode, String> {
    match s {
        "agent" => Ok(EvalMode::Agent),
        "oracle-smoke" => Ok(EvalMode::OracleSmoke),
        other => Err(format!(
            "--mode expects `agent` or `oracle-smoke`, got {other:?}"
        )),
    }
}

fn parse_timeout(s: &str) -> Result<u64, String> {
    let n: u64 = s
        .parse()
        .map_err(|_| format!("--timeout-secs expects a positive integer, got {s:?}"))?;
    if n == 0 {
        return Err("--timeout-secs must be >= 1".to_string());
    }
    Ok(n)
}

pub fn run(raw: &[String]) -> i32 {
    let args = match parse(raw) {
        Ok(a) => a,
        Err(e) => {
            eprintln!("error: {e}");
            return 1;
        }
    };
    if args.help {
        print!("{}", usage());
        return 0;
    }
    if args.list {
        for t in ALL_TASKS {
            println!("{:<24} {} — {}", t.id, t.title, t.summary);
        }
        return 0;
    }
    if let Some((base_p, cand_p)) = &args.compare {
        return run_compare(base_p, cand_p, args.out_md.as_deref());
    }

    match run_suite(&args) {
        Ok(all_passed) => i32::from(!all_passed),
        Err(e) => {
            eprintln!("error: {e}");
            1
        }
    }
}

fn run_compare(base_p: &Path, cand_p: &Path, out_md: Option<&Path>) -> i32 {
    let load = |p: &Path| -> Result<Scorecard, String> {
        let raw = fs::read_to_string(p).map_err(|e| format!("read {}: {e}", p.display()))?;
        Scorecard::from_toml(&raw)
    };
    let (base, cand) = match (load(base_p), load(cand_p)) {
        (Ok(b), Ok(c)) => (b, c),
        (Err(e), _) | (_, Err(e)) => {
            eprintln!("error: {e}");
            return 1;
        }
    };
    let report = compare_scorecards(&base, &cand);
    let md = report.to_markdown();
    if let Some(p) = out_md
        && let Err(e) = fs::write(p, &md)
    {
        eprintln!("error: write {}: {e}", p.display());
        return 1;
    }
    print!("{md}");
    0
}

fn run_suite(args: &EvalArgs) -> Result<bool, String> {
    let mode = args.mode.expect("validated");
    let ba_bin = resolve_ba_bin(args.ba_bin.as_deref())?;
    let daemon_bin = resolve_daemon_bin(args.daemon_bin.as_deref(), &ba_bin)?;
    let skill_path = resolve_skill_path(args.skill_path.as_deref(), &ba_bin);
    let ba_version = query_ba_version(&ba_bin);

    let unix_secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    let run_dir = args.out_dir.clone().unwrap_or_else(|| {
        std::env::temp_dir().join(format!("ba-eval-{}-{unix_secs}", std::process::id()))
    });
    fs::create_dir_all(&run_dir).map_err(|e| format!("create {}: {e}", run_dir.display()))?;
    let run_dir = fs::canonicalize(&run_dir).unwrap_or(run_dir);

    let selected: Vec<&'static TaskSpec> = if args.all {
        ALL_TASKS.iter().collect()
    } else {
        args.tasks
            .iter()
            .filter_map(|id| tasks::find_task(id))
            .collect()
    };

    let mut results = Vec::with_capacity(selected.len());
    for (idx, spec) in selected.iter().enumerate() {
        eprintln!(
            "[eval {}/{}] running `{}` ({})...",
            idx + 1,
            selected.len(),
            spec.id,
            mode.as_str()
        );
        let res = run_one_task(
            idx,
            spec,
            mode,
            args,
            &run_dir,
            &ba_bin,
            &daemon_bin,
            skill_path.as_deref(),
        );
        eprintln!(
            "[eval {}/{}] `{}` -> {} ({:.2}s)",
            idx + 1,
            selected.len(),
            spec.id,
            if res.passed { "PASS" } else { "FAIL" },
            res.wall_ms as f64 / 1000.0
        );
        results.push(res);
    }

    let label = args
        .label
        .clone()
        .unwrap_or_else(|| mode.as_str().to_string());
    let card = Scorecard::new(
        label,
        mode.as_str().to_string(),
        args.device.clone(),
        ba_bin.display().to_string(),
        ba_version,
        args.agent_cmd.clone(),
        results,
    );

    let toml_path = run_dir.join("scorecard.toml");
    let md_path = run_dir.join("summary.md");
    let toml_text = card.to_toml()?;
    let md_text = card.to_markdown();
    fs::write(&toml_path, &toml_text)
        .map_err(|e| format!("write {}: {e}", toml_path.display()))?;
    fs::write(&md_path, &md_text).map_err(|e| format!("write {}: {e}", md_path.display()))?;

    print!("{md_text}");
    println!("\nScorecard (TOML): {}", toml_path.display());
    println!("Summary (MD):     {}", md_path.display());
    Ok(card.summary.failed == 0)
}

#[allow(clippy::too_many_arguments)]
fn run_one_task(
    idx: usize,
    spec: &TaskSpec,
    mode: EvalMode,
    args: &EvalArgs,
    run_dir: &Path,
    ba_bin: &Path,
    daemon_bin: &Path,
    skill_path: Option<&Path>,
) -> TaskResult {
    let task_dir = run_dir.join(spec.id);
    let work_dir = task_dir.join("work");
    // Keep BAKU_RUNTIME_DIR short for Unix domain socket sun_path limits.
    let runtime_dir = std::env::temp_dir().join(format!("ba-ev-{}-{idx}", std::process::id()));
    let _ = fs::remove_dir_all(&runtime_dir);
    let _ = fs::create_dir_all(&work_dir);
    let _ = fs::create_dir_all(&runtime_dir);

    if let Some(sp) = skill_path {
        let _ = fs::copy(sp, work_dir.join("SKILL.md"));
    }
    let prompt_text = tasks::prompt(spec.id, &args.device);
    let prompt_file = work_dir.join("PROMPT.md");
    let _ = fs::write(&prompt_file, &prompt_text);

    let ctx = TaskContext {
        task_dir: task_dir.clone(),
        work_dir: work_dir.clone(),
        runtime_dir: runtime_dir.clone(),
        ba_bin: ba_bin.to_path_buf(),
        daemon_bin: daemon_bin.to_path_buf(),
        device: args.device.clone(),
    };

    let transcript_path = task_dir.join("transcript.log");
    let (artifacts, visual_rubric) = tasks::artifacts_and_rubric(spec.id, &work_dir);

    if let Err(e) = tasks::setup_fixture(spec.id, &ctx) {
        let _ = fs::write(&transcript_path, format!("[fixture error] {e}\n"));
        let leak = oracle::check_daemon_leaks(&runtime_dir);
        oracle::cleanup_runtime_daemons(&runtime_dir, ba_bin);
        if !args.keep {
            let _ = fs::remove_dir_all(&runtime_dir);
        }
        return TaskResult {
            id: spec.id.to_string(),
            title: spec.title.to_string(),
            passed: false,
            exit_code: None,
            timed_out: false,
            wall_ms: 0,
            compile_errors: 0,
            retries: 0,
            ba_runs: 0,
            workspace: work_dir.display().to_string(),
            transcript: transcript_path.display().to_string(),
            daemon_leak: leak,
            artifacts,
            oracles: vec![OracleCheck::fail("fixture_setup", e)],
            visual_rubric,
        };
    }

    let started = Instant::now();
    let (exit_code, timed_out, transcript) = match mode {
        EvalMode::OracleSmoke => {
            let (code, log) = tasks::run_oracle_smoke(spec.id, &ctx);
            (Some(code), false, log)
        }
        EvalMode::Agent => run_agent_cmd(
            args.agent_cmd.as_deref().unwrap_or_default(),
            spec.id,
            &ctx,
            &prompt_file,
            &prompt_text,
            Duration::from_secs(args.timeout_secs),
        ),
    };
    let wall_ms = started.elapsed().as_millis() as u64;
    let _ = fs::write(&transcript_path, &transcript);

    // Check for daemons/sockets leaked by the task itself (before any oracle daemon starts).
    let task_leak = oracle::check_daemon_leaks(&runtime_dir);
    let mut oracles = tasks::evaluate(spec.id, &ctx, &transcript);
    let post_leak = oracle::check_daemon_leaks(&runtime_dir);

    let mut leaked_pids = task_leak.leaked_pids;
    leaked_pids.extend(post_leak.leaked_pids);
    leaked_pids.sort_unstable();
    leaked_pids.dedup();
    let mut leaked_sockets = task_leak.leaked_sockets;
    leaked_sockets.extend(post_leak.leaked_sockets);
    leaked_sockets.sort();
    leaked_sockets.dedup();
    let daemon_leak = scorecard::DaemonLeakSummary {
        clean: leaked_pids.is_empty() && leaked_sockets.is_empty(),
        leaked_pids,
        leaked_sockets,
    };

    oracles.push(if daemon_leak.clean {
        OracleCheck::pass(
            "no_leaked_daemons",
            "0 lingering ba-daemon processes and 0 lingering sockets",
        )
    } else {
        OracleCheck::fail(
            "no_leaked_daemons",
            format!(
                "leaked pids={:?}, sockets={:?}",
                daemon_leak.leaked_pids, daemon_leak.leaked_sockets
            ),
        )
    });

    if !daemon_leak.clean {
        oracle::cleanup_runtime_daemons(&runtime_dir, ba_bin);
    }
    if !args.keep {
        let _ = fs::remove_dir_all(&runtime_dir);
    }

    let metrics = oracle::parse_transcript_metrics(&transcript);
    let passed = !timed_out
        && exit_code == Some(0)
        && daemon_leak.clean
        && oracles.iter().all(|o| o.passed);

    TaskResult {
        id: spec.id.to_string(),
        title: spec.title.to_string(),
        passed,
        exit_code,
        timed_out,
        wall_ms,
        compile_errors: metrics.compile_errors,
        retries: metrics.retries,
        ba_runs: metrics.ba_runs,
        workspace: work_dir.display().to_string(),
        transcript: transcript_path.display().to_string(),
        daemon_leak,
        artifacts,
        oracles,
        visual_rubric,
    }
}

fn run_agent_cmd(
    template: &str,
    task_id: &str,
    ctx: &TaskContext,
    prompt_file: &Path,
    prompt_text: &str,
    timeout: Duration,
) -> (Option<i32>, bool, String) {
    let expanded = template
        .replace("{prompt_file}", &prompt_file.to_string_lossy())
        .replace("{work_dir}", &ctx.work_dir.to_string_lossy())
        .replace("{task}", task_id);

    let out_file_path = ctx.task_dir.join("agent_stdio.tmp");
    let Ok(out_file) = fs::File::create(&out_file_path) else {
        return (None, false, "failed to create agent_stdio.tmp".to_string());
    };
    let Ok(err_file) = out_file.try_clone() else {
        return (None, false, "failed to clone agent_stdio.tmp".to_string());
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
        .env("BAKU_RUNTIME_DIR", &ctx.runtime_dir)
        .env("BAKU_BIN", &ctx.ba_bin)
        .env("BAKU_DAEMON_BIN", &ctx.daemon_bin)
        .env("BA_EVAL_TASK", task_id)
        .env("BA_EVAL_PROMPT_FILE", prompt_file)
        .env("BA_EVAL_WORK_DIR", &ctx.work_dir)
        .env("BA_EVAL_DEVICE", &ctx.device)
        .stdin(Stdio::piped())
        .stdout(Stdio::from(out_file))
        .stderr(Stdio::from(err_file));

    let mut child = match cmd.spawn() {
        Ok(c) => c,
        Err(e) => return (None, false, format!("spawn agent command failed: {e}\n")),
    };
    if let Some(mut stdin) = child.stdin.take() {
        let _ = stdin.write_all(prompt_text.as_bytes());
    }

    let deadline = Instant::now() + timeout;
    let mut timed_out = false;
    let exit_code = loop {
        match child.try_wait() {
            Ok(Some(status)) => break status.code(),
            Ok(None) => {
                if Instant::now() >= deadline {
                    timed_out = true;
                    let _ = child.kill();
                    let _ = child.wait();
                    break None;
                }
                std::thread::sleep(Duration::from_millis(100));
            }
            Err(_) => break None,
        }
    };

    let mut transcript = fs::read_to_string(&out_file_path).unwrap_or_default();
    let _ = fs::remove_file(&out_file_path);
    if timed_out {
        transcript.push_str(&format!("\n[timeout after {}s]\n", timeout.as_secs()));
    }
    (exit_code, timed_out, transcript)
}

fn find_on_path(name: &str) -> Option<PathBuf> {
    let path_var = std::env::var_os("PATH")?;
    for dir in std::env::split_paths(&path_var) {
        let cand = dir.join(name);
        if cand.is_file() {
            return Some(cand);
        }
    }
    None
}

fn resolve_ba_bin(explicit: Option<&Path>) -> Result<PathBuf, String> {
    if let Some(p) = explicit {
        return if p.is_file() {
            Ok(p.to_path_buf())
        } else {
            Err(format!("--ba binary not found: {}", p.display()))
        };
    }
    if let Some(env_p) = std::env::var_os("BAKU_BIN").filter(|v| !v.is_empty()) {
        let p = PathBuf::from(env_p);
        if p.is_file() {
            return Ok(p);
        }
    }
    find_on_path("ba").ok_or_else(|| "could not find `ba` on PATH (pass --ba PATH)".to_string())
}

fn resolve_daemon_bin(explicit: Option<&Path>, ba_bin: &Path) -> Result<PathBuf, String> {
    if let Some(p) = explicit {
        return if p.is_file() {
            Ok(p.to_path_buf())
        } else {
            Err(format!("--daemon binary not found: {}", p.display()))
        };
    }
    if let Some(env_p) = std::env::var_os("BAKU_DAEMON_BIN").filter(|v| !v.is_empty()) {
        let p = PathBuf::from(env_p);
        if p.is_file() {
            return Ok(p);
        }
    }
    let canon = fs::canonicalize(ba_bin).unwrap_or_else(|_| ba_bin.to_path_buf());
    if let Some(dir) = canon.parent() {
        let sibling = dir.join("ba-daemon");
        if sibling.is_file() {
            return Ok(sibling);
        }
    }
    find_on_path("ba-daemon").ok_or_else(|| {
        "could not find `ba-daemon` beside `ba` or on PATH (pass --daemon PATH)".to_string()
    })
}

fn resolve_skill_path(explicit: Option<&Path>, ba_bin: &Path) -> Option<PathBuf> {
    if let Some(p) = explicit {
        return p.is_file().then(|| p.to_path_buf());
    }
    let canon = fs::canonicalize(ba_bin).unwrap_or_else(|_| ba_bin.to_path_buf());
    if let Some(prefix) = canon.parent().and_then(Path::parent) {
        for rel in ["skills/baku/SKILL.md", "bindings/blood/SKILL.md"] {
            let cand = prefix.join(rel);
            if cand.is_file() {
                return Some(cand);
            }
        }
    }
    for rel in ["bindings/blood/SKILL.md", ".opencode/skills/baku/SKILL.md"] {
        let cand = PathBuf::from(rel);
        if cand.is_file() {
            return Some(cand);
        }
    }
    None
}

fn query_ba_version(ba_bin: &Path) -> String {
    Command::new(ba_bin)
        .arg("--version")
        .output()
        .ok()
        .filter(|o| o.status.success())
        .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "unknown".to_string())
}
