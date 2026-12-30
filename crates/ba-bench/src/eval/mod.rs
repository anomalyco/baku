//! On-demand real-agent Baku Eval Suite (`ba-bench eval`).
//!
//! Strictly on-demand: never invoked automatically by CI or `cargo test`.
//! Outputs a Judge-Ready bundle of TOML (`scorecard.toml`), Markdown
//! (`summary.md`, `judge_brief.md`), and Stage HTML (`proof/index.html`).
//! Zero external JSON crate, zero Python/JS, zero `ffmpeg`/`ffprobe`.

mod bku1;
mod opencode;
mod oracle;
mod runner;
mod scorecard;
mod stage;
mod tasks;
#[cfg(test)]
mod tests;

use scorecard::{
    DaemonLeakSummary, MatrixConfig, ModelSpec, OracleCheck, Scorecard, TaskResult,
    compare_scorecards,
};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Mutex;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};
use tasks::{ALL_TASKS, TaskContext, TaskSpec};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EvalMode {
    Agent,
    OpenCode,
    OracleSmoke,
}

impl EvalMode {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Agent => "agent",
            Self::OpenCode => "opencode",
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
    pub matrix_path: Option<PathBuf>,
    pub models: Vec<String>,
    pub trials: Option<usize>,
    pub n_concurrent: Option<usize>,
    pub agent_cmd: Option<String>,
    pub opencode_bin: Option<PathBuf>,
    pub compare: Option<(PathBuf, PathBuf)>,
    pub out_md: Option<PathBuf>,
    pub out_dir: Option<PathBuf>,
    pub stage_out: Option<PathBuf>,
    pub ba_bin: Option<PathBuf>,
    pub daemon_bin: Option<PathBuf>,
    pub skill_path: Option<PathBuf>,
    pub device: String,
    pub device_explicit: bool,
    pub timeout_secs: u64,
    pub timeout_explicit: bool,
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
            matrix_path: None,
            models: Vec::new(),
            trials: None,
            n_concurrent: None,
            agent_cmd: None,
            opencode_bin: None,
            compare: None,
            out_md: None,
            out_dir: None,
            stage_out: None,
            ba_bin: None,
            daemon_bin: None,
            skill_path: None,
            device: "CPU".to_string(),
            device_explicit: false,
            timeout_secs: 600,
            timeout_explicit: false,
            label: None,
            keep: false,
            help: false,
        }
    }
}

pub fn usage() -> &'static str {
    "\
ba-bench eval - on-demand Baku Agent Eval Suite (TOML + Markdown + Stage HTML, zero JSON)

USAGE:
    ba-bench eval --list
    ba-bench eval (--task <id> | --all) --mode oracle-smoke [OPTIONS]
    ba-bench eval (--task <id> | --all) --matrix <matrix.toml> [--trials N] [OPTIONS]
    ba-bench eval (--task <id> | --all) --model <provider/model#variant> [--model ...] [--trials N] [OPTIONS]
    ba-bench eval (--task <id> | --all) --mode agent --agent-cmd CMD [OPTIONS]
    ba-bench eval --compare <baseline.toml> <candidate.toml> [--out-md PATH]

OPTIONS:
    --list                 list all 21 available eval tasks and exit
    --task ID              run one task (repeatable)
    --all                  run all 21 eval tasks
    --mode MODE            `oracle-smoke`, `opencode`, or `agent`
                           (defaults to `opencode` when --model or --matrix is given)
    --matrix PATH          TOML model matrix (see crates/ba-bench/eval-matrix.toml)
    --model ID             OpenCode `provider/model#variant` (repeatable; extends --matrix)
    --trials N             trials per (model, task) for pass@k / pass^k (default: 1 or matrix)
    --n-concurrent N       parallel trials on CPU (default: 1; forced to 1 on GPU)
    --opencode PATH        path to `opencode` binary (default: $OPENCODE_BIN, PATH, ~/.opencode/bin/opencode)
    --agent-cmd CMD        custom shell command for `--mode agent` (receives PROMPT.md on stdin;
                           supports {prompt_file}, {work_dir}, {task}, {model}, {trial})
    --compare BASE CAND    diff two TOML scorecards side-by-side (Markdown)
    --out-md PATH          also write --compare Markdown output to PATH
    --out-dir DIR          Judge Pack output dir (scorecard.toml, summary.md, judge_brief.md, proof/)
    --stage-out DIR        also write the Stage HTML proof sheet (index.html + media/) to DIR
    --ba PATH              path to `ba` binary (default: $BAKU_BIN or `ba` on PATH)
    --daemon PATH          path to `ba-daemon` (default: $BAKU_DAEMON_BIN or sibling of `ba`)
    --skill PATH           path to SKILL.md copied into each workspace
    --device DEV           Cycles device: CPU or GPU (default: CPU)
    --timeout-secs N       per-trial timeout in seconds (default: 600)
    --label NAME           label recorded in scorecard.toml
    --keep                 keep isolated BAKU_RUNTIME_DIR and TMPDIR after cleanup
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
        if let Some((k, v)) = arg.split_once('=')
            && k.starts_with("--")
        {
            apply_kv(&mut args, k, v)?;
            i += 1;
            continue;
        }
        match arg {
            "--help" | "-h" => args.help = true,
            "--list" => args.list = true,
            "--all" => args.all = true,
            "--keep" => args.keep = true,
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
            "--task" | "--mode" | "--matrix" | "--model" | "--trials" | "--n-concurrent"
            | "--agent-cmd" | "--opencode" | "--out-md" | "--out-dir" | "--stage-out" | "--ba"
            | "--daemon" | "--skill" | "--device" | "--timeout-secs" | "--label" => {
                let v = next_val(raw, i, arg)?;
                apply_kv(&mut args, arg, &v)?;
                i += 1;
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
    if args.mode.is_none() && (args.matrix_path.is_some() || !args.models.is_empty()) {
        args.mode = Some(EvalMode::OpenCode);
    }
    let Some(mode) = args.mode else {
        return Err("--mode <oracle-smoke|opencode|agent> (or --model / --matrix) is required".to_string());
    };
    if mode == EvalMode::Agent
        && args
            .agent_cmd
            .as_deref()
            .is_none_or(|s| s.trim().is_empty())
    {
        return Err("--mode agent requires --agent-cmd \"...\"".to_string());
    }
    if mode == EvalMode::OpenCode && args.matrix_path.is_none() && args.models.is_empty() {
        return Err("--mode opencode requires --model <id> or --matrix <file.toml>".to_string());
    }
    Ok(args)
}

fn apply_kv(args: &mut EvalArgs, key: &str, val: &str) -> Result<(), String> {
    match key {
        "--task" => args.tasks.push(val.to_string()),
        "--mode" => args.mode = Some(parse_mode(val)?),
        "--matrix" => args.matrix_path = Some(PathBuf::from(val)),
        "--model" => {
            if val.trim().is_empty() {
                return Err("--model must not be empty".to_string());
            }
            args.models.push(val.trim().to_string());
        }
        "--trials" => args.trials = Some(parse_pos_usize("--trials", val)?),
        "--n-concurrent" => args.n_concurrent = Some(parse_pos_usize("--n-concurrent", val)?),
        "--agent-cmd" => args.agent_cmd = Some(val.to_string()),
        "--opencode" => args.opencode_bin = Some(PathBuf::from(val)),
        "--out-md" => args.out_md = Some(PathBuf::from(val)),
        "--out-dir" => args.out_dir = Some(PathBuf::from(val)),
        "--stage-out" => args.stage_out = Some(PathBuf::from(val)),
        "--ba" => args.ba_bin = Some(PathBuf::from(val)),
        "--daemon" => args.daemon_bin = Some(PathBuf::from(val)),
        "--skill" => args.skill_path = Some(PathBuf::from(val)),
        "--device" => {
            args.device = val.to_ascii_uppercase();
            args.device_explicit = true;
        }
        "--timeout-secs" => {
            args.timeout_secs = parse_timeout(val)?;
            args.timeout_explicit = true;
        }
        "--label" => args.label = Some(val.to_string()),
        other => {
            return Err(format!(
                "unknown eval argument {other:?}; run `ba-bench eval --help`"
            ));
        }
    }
    Ok(())
}

fn parse_mode(s: &str) -> Result<EvalMode, String> {
    match s {
        "agent" => Ok(EvalMode::Agent),
        "opencode" => Ok(EvalMode::OpenCode),
        "oracle-smoke" => Ok(EvalMode::OracleSmoke),
        other => Err(format!(
            "--mode expects `oracle-smoke`, `opencode`, or `agent`, got {other:?}"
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

fn parse_pos_usize(flag: &str, s: &str) -> Result<usize, String> {
    let n: usize = s
        .parse()
        .map_err(|_| format!("{flag} expects a positive integer, got {s:?}"))?;
    if n == 0 {
        return Err(format!("{flag} must be >= 1"));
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
            println!("{:<28} {} — {}", t.id, t.title, t.summary);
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

struct TrialJob {
    job_idx: usize,
    model: ModelSpec,
    spec: &'static TaskSpec,
    trial: usize,
}

struct SuiteEnv {
    mode: EvalMode,
    run_dir: PathBuf,
    relocate_work: bool,
    ba_bin: PathBuf,
    daemon_bin: PathBuf,
    opencode_bin: Option<PathBuf>,
    skill_path: Option<PathBuf>,
    agent_cmd: Option<String>,
    device: String,
    default_timeout_secs: u64,
    keep: bool,
}

fn run_suite(args: &EvalArgs) -> Result<bool, String> {
    let mode = args.mode.expect("validated");
    let matrix_cfg = match &args.matrix_path {
        Some(p) => Some(MatrixConfig::load(p)?),
        None => None,
    };

    let device = if args.device_explicit {
        args.device.clone()
    } else {
        matrix_cfg
            .as_ref()
            .and_then(|m| m.device.as_deref())
            .map(str::to_ascii_uppercase)
            .unwrap_or_else(|| "CPU".to_string())
    };
    let trials = args
        .trials
        .or_else(|| matrix_cfg.as_ref().and_then(|m| m.trials))
        .unwrap_or(1);
    let default_timeout_secs = if args.timeout_explicit {
        args.timeout_secs
    } else {
        matrix_cfg
            .as_ref()
            .and_then(|m| m.timeout_secs)
            .unwrap_or(args.timeout_secs)
    };
    let requested_conc = args
        .n_concurrent
        .or_else(|| matrix_cfg.as_ref().and_then(|m| m.n_concurrent))
        .unwrap_or(1);
    // GPU admission control: serialize GPU trials so we never oversubscribe VRAM
    // or deadlock against ba-daemon's own ba_supervisor::gpu_slot lock.
    let n_concurrent = if device != "CPU" && requested_conc > 1 {
        eprintln!("[eval] note: clamping --n-concurrent {requested_conc} -> 1 for device {device}");
        1
    } else {
        requested_conc.max(1)
    };

    let mut models: Vec<ModelSpec> = match mode {
        EvalMode::OracleSmoke => vec![ModelSpec {
            id: "oracle-smoke".to_string(),
            label: Some("Oracle Smoke".to_string()),
            agent: None,
            timeout_secs: None,
            extra_args: Vec::new(),
        }],
        EvalMode::Agent => {
            if args.models.is_empty() && matrix_cfg.is_none() {
                vec![ModelSpec {
                    id: "custom-agent".to_string(),
                    label: args.label.clone().or_else(|| Some("Custom Agent".to_string())),
                    agent: None,
                    timeout_secs: None,
                    extra_args: Vec::new(),
                }]
            } else {
                let mut v = matrix_cfg.as_ref().map(|m| m.models.clone()).unwrap_or_default();
                for id in &args.models {
                    if !v.iter().any(|m| &m.id == id) {
                        v.push(ModelSpec::from_id(id.clone()));
                    }
                }
                v
            }
        }
        EvalMode::OpenCode => {
            let mut v = matrix_cfg.as_ref().map(|m| m.models.clone()).unwrap_or_default();
            for id in &args.models {
                if !v.iter().any(|m| &m.id == id) {
                    v.push(ModelSpec::from_id(id.clone()));
                }
            }
            v
        }
    };
    if models.is_empty() {
        models.push(ModelSpec::from_id(mode.as_str()));
    }

    let ba_bin = resolve_ba_bin(args.ba_bin.as_deref())?;
    let daemon_bin = resolve_daemon_bin(args.daemon_bin.as_deref(), &ba_bin)?;
    let opencode_bin = if mode == EvalMode::OpenCode {
        Some(runner::resolve_opencode_bin(args.opencode_bin.as_deref())?)
    } else {
        None
    };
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
    let relocate_work = runner::find_git_ancestor(&run_dir).is_some();
    if relocate_work {
        eprintln!(
            "[eval] note: {} is inside a git repo; executing trial workspaces in isolated /tmp dirs to prevent parent-repo leakage",
            run_dir.display()
        );
    }

    let selected: Vec<&'static TaskSpec> = if args.all {
        ALL_TASKS.iter().collect()
    } else {
        args.tasks
            .iter()
            .filter_map(|id| tasks::find_task(id))
            .collect()
    };

    let mut jobs = Vec::with_capacity(models.len() * selected.len() * trials);
    let mut job_idx = 0usize;
    for model in &models {
        for &spec in &selected {
            for trial in 1..=trials {
                jobs.push(TrialJob {
                    job_idx,
                    model: model.clone(),
                    spec,
                    trial,
                });
                job_idx += 1;
            }
        }
    }

    let env = SuiteEnv {
        mode,
        run_dir: run_dir.clone(),
        relocate_work,
        ba_bin: ba_bin.clone(),
        daemon_bin,
        opencode_bin,
        skill_path,
        agent_cmd: args.agent_cmd.clone(),
        device: device.clone(),
        default_timeout_secs,
        keep: args.keep,
    };

    let total_jobs = jobs.len();
    let workers = n_concurrent.min(total_jobs.max(1));
    let next_idx = Mutex::new(0usize);
    let slots: Mutex<Vec<Option<TaskResult>>> = Mutex::new(vec![None; total_jobs]);

    std::thread::scope(|scope| {
        for _ in 0..workers {
            scope.spawn(|| {
                loop {
                    let idx = {
                        let mut g = next_idx.lock().expect("queue lock");
                        if *g >= total_jobs {
                            break;
                        }
                        let cur = *g;
                        *g += 1;
                        cur
                    };
                    let job = &jobs[idx];
                    eprintln!(
                        "[eval {}/{}] `{}` | {} | t{} ({})...",
                        idx + 1,
                        total_jobs,
                        job.spec.id,
                        job.model.display_label(),
                        job.trial,
                        env.mode.as_str()
                    );
                    let res = run_one_trial(job, &env);
                    eprintln!(
                        "[eval {}/{}] `{}` | {} | t{} -> {} ({:.2}s)",
                        idx + 1,
                        total_jobs,
                        job.spec.id,
                        job.model.display_label(),
                        job.trial,
                        if res.passed {
                            "PASS"
                        } else if res.timed_out {
                            "TIMEOUT"
                        } else {
                            "FAIL"
                        },
                        res.wall_ms as f64 / 1000.0
                    );
                    slots.lock().expect("slots lock")[idx] = Some(res);
                }
            });
        }
    });

    let results: Vec<TaskResult> = slots
        .into_inner()
        .expect("slots lock")
        .into_iter()
        .flatten()
        .collect();

    let label = args
        .label
        .clone()
        .or_else(|| matrix_cfg.as_ref().and_then(|m| m.label.clone()))
        .unwrap_or_else(|| mode.as_str().to_string());
    let card = Scorecard::with_trials(
        label,
        mode.as_str().to_string(),
        device,
        ba_bin.display().to_string(),
        ba_version,
        args.agent_cmd.clone(),
        trials,
        results,
    );

    let toml_path = run_dir.join("scorecard.toml");
    let md_path = run_dir.join("summary.md");
    let brief_path = run_dir.join("judge_brief.md");
    let proof_dir = run_dir.join("proof");

    let toml_text = card.to_toml()?;
    let md_text = card.to_markdown();
    let brief_text = card.to_judge_brief();
    fs::write(&toml_path, &toml_text)
        .map_err(|e| format!("write {}: {e}", toml_path.display()))?;
    fs::write(&md_path, &md_text).map_err(|e| format!("write {}: {e}", md_path.display()))?;
    fs::write(&brief_path, &brief_text)
        .map_err(|e| format!("write {}: {e}", brief_path.display()))?;

    let (proof_html, proof_pngs) = stage::write_stage_proof(&card, &run_dir, &proof_dir)?;
    let mut extra_stage = None;
    if let Some(so) = &args.stage_out {
        let so_abs = if so.is_absolute() {
            so.clone()
        } else {
            std::env::current_dir().unwrap_or_default().join(so)
        };
        if so_abs != proof_dir {
            let (p, n) = stage::write_stage_proof(&card, &run_dir, &so_abs)?;
            extra_stage = Some((p, n));
        }
    }

    print!("{md_text}");
    println!("\nJudge Pack:       {}", run_dir.display());
    println!("Scorecard (TOML): {}", toml_path.display());
    println!("Summary (MD):     {}", md_path.display());
    println!("Judge Brief (MD): {}", brief_path.display());
    println!("Stage Proof:      {} ({proof_pngs} PNGs)", proof_html.display());
    if let Some((p, n)) = extra_stage {
        println!("Stage Out:        {} ({n} PNGs)", p.display());
    }
    Ok(card.summary.failed == 0)
}

fn rel_to(base: &Path, p: &Path) -> String {
    p.strip_prefix(base)
        .unwrap_or(p)
        .display()
        .to_string()
}

fn run_one_trial(job: &TrialJob, env: &SuiteEnv) -> TaskResult {
    let mslug = runner::slugify(&job.model.id);
    let task_dir = env
        .run_dir
        .join("trials")
        .join(&mslug)
        .join(job.spec.id)
        .join(format!("t{}", job.trial));
    let archived_work_dir = task_dir.join("work");
    let pid = std::process::id();
    let exec_work_dir = if env.relocate_work {
        std::env::temp_dir().join(format!("ba-ew-{pid}-{}", job.job_idx))
    } else {
        archived_work_dir.clone()
    };
    // Keep BAKU_RUNTIME_DIR short for Unix domain socket sun_path limits, and
    // strictly outside work_dir so `ba run` never scans blood-cache.
    let runtime_dir = std::env::temp_dir().join(format!("ba-ev-{pid}-{}", job.job_idx));
    let tmp_dir = std::env::temp_dir().join(format!("ba-et-{pid}-{}", job.job_idx));
    let _ = fs::remove_dir_all(&runtime_dir);
    let _ = fs::remove_dir_all(&tmp_dir);
    if env.relocate_work {
        let _ = fs::remove_dir_all(&exec_work_dir);
    }
    let _ = fs::create_dir_all(&task_dir);
    let _ = fs::create_dir_all(&exec_work_dir);
    let _ = fs::create_dir_all(&runtime_dir);
    let _ = fs::create_dir_all(&tmp_dir);

    let transcript_path = task_dir.join("transcript.log");

    // Guard against any .git / parent-repo leakage before running an agent.
    if let Err(e) = runner::verify_no_git_leakage(&exec_work_dir) {
        let _ = fs::write(&transcript_path, format!("[isolation error] {e}\n"));
        return failed_setup_result(job, env, &archived_work_dir, &transcript_path, &runtime_dir, &tmp_dir, "workspace_isolation", e);
    }

    if let Some(sp) = &env.skill_path {
        let _ = fs::copy(sp, exec_work_dir.join("SKILL.md"));
        if let Some(refs_dir) = sp.parent().map(|p| p.join("references"))
            && refs_dir.is_dir()
        {
            let _ = runner::copy_dir_recursive(&refs_dir, &exec_work_dir.join("references"));
        }
    }
    let prompt_text = tasks::prompt(job.spec.id, &env.device);
    let prompt_file = exec_work_dir.join("PROMPT.md");
    let _ = fs::write(&prompt_file, &prompt_text);

    let ctx = TaskContext {
        task_dir: task_dir.clone(),
        work_dir: exec_work_dir.clone(),
        runtime_dir: runtime_dir.clone(),
        tmp_dir: tmp_dir.clone(),
        ba_bin: env.ba_bin.clone(),
        daemon_bin: env.daemon_bin.clone(),
        device: env.device.clone(),
    };

    let _fixture_guard = match tasks::setup_fixture(job.spec.id, &ctx) {
        Ok(guard) => guard,
        Err(e) => {
            let _ = fs::write(&transcript_path, format!("[fixture error] {e}\n"));
            return failed_setup_result(job, env, &archived_work_dir, &transcript_path, &runtime_dir, &tmp_dir, "fixture_setup", e);
        }
    };

    let timeout = Duration::from_secs(job.model.timeout_secs.unwrap_or(env.default_timeout_secs));
    let started = Instant::now();
    let outcome = match env.mode {
        EvalMode::OracleSmoke => {
            let (code, log) = tasks::run_oracle_smoke(job.spec.id, &ctx);
            runner::AgentRunOutcome {
                exit_code: Some(code),
                timed_out: false,
                transcript: log,
                telemetry: None,
                opencode_jsonl_path: None,
                pgid: None,
            }
        }
        EvalMode::OpenCode => runner::run_opencode(
            env.opencode_bin.as_deref().expect("resolved"),
            &job.model,
            job.spec.id,
            job.trial,
            &ctx,
            &prompt_file,
            &prompt_text,
            timeout,
        ),
        EvalMode::Agent => runner::run_agent_cmd(
            env.agent_cmd.as_deref().unwrap_or_default(),
            &job.model.id,
            job.spec.id,
            job.trial,
            &ctx,
            &prompt_file,
            &prompt_text,
            timeout,
        ),
    };
    let wall_ms = started.elapsed().as_millis() as u64;
    let _ = fs::write(&transcript_path, &outcome.transcript);

    // Compute efficiency metrics & friction dossier.
    let (efficiency, friction) = match &outcome.telemetry {
        Some(tel) => opencode::analyze_tool_events(&tel.tool_events),
        None => opencode::analyze_plain_transcript(&outcome.transcript),
    };

    // 1. Check for daemons/workers/sockets leaked by the trial BEFORE reaping pgid
    //    or starting any oracle daemon.
    let task_leak = oracle::check_daemon_leaks_with_tmp(&runtime_dir, Some(&tmp_dir));

    // 2. Reap any stray background processes in the agent's process group.
    if let Some(pgid) = outcome.pgid {
        runner::kill_process_group(pgid);
    }

    // 3. Evaluate task-specific + global hard oracles.
    let mut oracles = tasks::evaluate(job.spec.id, &ctx, &outcome.transcript, &efficiency);
    oracles.push(if efficiency.prohibited_tools.is_empty() {
        OracleCheck::pass(
            "no_prohibited_tools",
            "0 invocations of ffmpeg/ffprobe/python/python3/node",
        )
    } else {
        OracleCheck::fail(
            "no_prohibited_tools",
            format!(
                "prohibited external tool(s) invoked: {:?}",
                efficiency.prohibited_tools
            ),
        )
    });
    oracles.push(oracle::check_no_prohibited_files(
        "no_prohibited_files",
        &exec_work_dir,
    ));
    oracles.push(oracle::check_no_render_workarounds(
        "no_render_workarounds",
        &exec_work_dir,
        &outcome.transcript,
        &efficiency.render_workarounds,
        &env.device,
    ));

    let post_leak = oracle::check_daemon_leaks_with_tmp(&runtime_dir, Some(&tmp_dir));
    let daemon_leak = merge_leaks(task_leak, post_leak);
    oracles.push(if daemon_leak.clean {
        OracleCheck::pass(
            "no_leaked_daemons",
            "0 lingering ba-daemon, 0 ba-cycles-worker, and 0 sockets",
        )
    } else {
        OracleCheck::fail(
            "no_leaked_daemons",
            format!(
                "leaked daemons={:?}, workers={:?}, sockets={:?}",
                daemon_leak.leaked_pids,
                daemon_leak.leaked_worker_pids,
                daemon_leak.leaked_sockets
            ),
        )
    });

    if !daemon_leak.clean {
        oracle::cleanup_runtime_daemons_with_tmp(&runtime_dir, Some(&tmp_dir), &env.ba_bin);
    }

    // Archive relocated workspace back into `<trial_dir>/work`.
    if env.relocate_work {
        let _ = runner::copy_dir_recursive(&exec_work_dir, &archived_work_dir);
        if !env.keep {
            let _ = fs::remove_dir_all(&exec_work_dir);
        }
    }
    if !env.keep {
        let _ = fs::remove_dir_all(&runtime_dir);
        let _ = fs::remove_dir_all(&tmp_dir);
    }

    let (raw_artifacts, mut visual_rubric) =
        tasks::artifacts_and_rubric(job.spec.id, &archived_work_dir);
    let artifacts: Vec<String> = raw_artifacts
        .into_iter()
        .map(|p| rel_to(&env.run_dir, Path::new(&p)))
        .collect();
    for item in &mut visual_rubric {
        item.artifact = rel_to(&env.run_dir, Path::new(&item.artifact));
    }
    let blood_sources: Vec<String> =
        oracle::collect_visible_files_by_ext(&archived_work_dir, &["blood"])
            .into_iter()
            .map(|p| rel_to(&env.run_dir, &p))
            .collect();
    let rendered_pngs: Vec<String> =
        oracle::collect_visible_files_by_ext(&archived_work_dir, &["png"])
        .into_iter()
        .map(|p| rel_to(&env.run_dir, &p))
        .collect();

    let passed = !outcome.timed_out
        && outcome.exit_code == Some(0)
        && daemon_leak.clean
        && oracles.iter().all(|o| o.passed);

    let rel_jsonl = outcome
        .opencode_jsonl_path
        .as_ref()
        .map(|p| rel_to(&env.run_dir, p));

    TaskResult {
        id: job.spec.id.to_string(),
        title: job.spec.title.to_string(),
        model: job.model.id.clone(),
        model_label: job.model.display_label().to_string(),
        trial: job.trial,
        passed,
        exit_code: outcome.exit_code,
        timed_out: outcome.timed_out,
        wall_ms,
        compile_errors: efficiency.compile_errors,
        retries: efficiency.retries,
        ba_runs: efficiency.ba_runs,
        workspace: archived_work_dir.display().to_string(),
        transcript: transcript_path.display().to_string(),
        opencode_jsonl: outcome
            .opencode_jsonl_path
            .as_ref()
            .map(|p| p.display().to_string()),
        rel_workspace: rel_to(&env.run_dir, &archived_work_dir),
        rel_transcript: rel_to(&env.run_dir, &transcript_path),
        rel_opencode_jsonl: rel_jsonl,
        blood_sources,
        rendered_pngs,
        telemetry: outcome.telemetry.as_ref().map(opencode::compact_telemetry),
        efficiency,
        friction,
        daemon_leak,
        artifacts,
        oracles,
        visual_rubric,
    }
}

#[allow(clippy::too_many_arguments)]
fn failed_setup_result(
    job: &TrialJob,
    env: &SuiteEnv,
    archived_work_dir: &Path,
    transcript_path: &Path,
    runtime_dir: &Path,
    tmp_dir: &Path,
    oracle_name: &str,
    err: String,
) -> TaskResult {
    let leak = oracle::check_daemon_leaks_with_tmp(runtime_dir, Some(tmp_dir));
    oracle::cleanup_runtime_daemons_with_tmp(runtime_dir, Some(tmp_dir), &env.ba_bin);
    if !env.keep {
        let _ = fs::remove_dir_all(runtime_dir);
        let _ = fs::remove_dir_all(tmp_dir);
    }
    let (artifacts, visual_rubric) = tasks::artifacts_and_rubric(job.spec.id, archived_work_dir);
    TaskResult {
        id: job.spec.id.to_string(),
        title: job.spec.title.to_string(),
        model: job.model.id.clone(),
        model_label: job.model.display_label().to_string(),
        trial: job.trial,
        passed: false,
        exit_code: None,
        timed_out: false,
        wall_ms: 0,
        compile_errors: 0,
        retries: 0,
        ba_runs: 0,
        workspace: archived_work_dir.display().to_string(),
        transcript: transcript_path.display().to_string(),
        opencode_jsonl: None,
        rel_workspace: rel_to(&env.run_dir, archived_work_dir),
        rel_transcript: rel_to(&env.run_dir, transcript_path),
        rel_opencode_jsonl: None,
        blood_sources: Vec::new(),
        rendered_pngs: Vec::new(),
        telemetry: None,
        efficiency: Default::default(),
        friction: Vec::new(),
        daemon_leak: leak,
        artifacts,
        oracles: vec![OracleCheck::fail(oracle_name, err)],
        visual_rubric,
    }
}

fn merge_leaks(a: DaemonLeakSummary, b: DaemonLeakSummary) -> DaemonLeakSummary {
    let mut leaked_pids = a.leaked_pids;
    leaked_pids.extend(b.leaked_pids);
    leaked_pids.sort_unstable();
    leaked_pids.dedup();
    let mut leaked_worker_pids = a.leaked_worker_pids;
    leaked_worker_pids.extend(b.leaked_worker_pids);
    leaked_worker_pids.sort_unstable();
    leaked_worker_pids.dedup();
    let mut leaked_sockets = a.leaked_sockets;
    leaked_sockets.extend(b.leaked_sockets);
    leaked_sockets.sort();
    leaked_sockets.dedup();
    DaemonLeakSummary {
        clean: leaked_pids.is_empty() && leaked_worker_pids.is_empty() && leaked_sockets.is_empty(),
        leaked_pids,
        leaked_worker_pids,
        leaked_sockets,
    }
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
