//! TOML scorecards (`baku.eval-scorecard/2`), configurable multi-model matrix
//! loading, exact unbiased `pass@k` / `pass^k`, Judge-Ready Markdown summaries
//! (`summary.md` + `judge_brief.md`), and side-by-side run comparison.
//!
//! Strictly zero JSON.

use super::opencode::{AgentTelemetry, EfficiencyMetrics, FrictionEvent};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::path::Path;

pub const SCORECARD_SCHEMA: &str = "baku.eval-scorecard/2";
pub const MATRIX_SCHEMA: &str = "baku.eval-matrix/1";

/// Configurable model entry from `--matrix <file.toml>` or `--model <id>`.
/// Zero model IDs are hardcoded or restricted in Rust.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ModelSpec {
    pub id: String,
    #[serde(default)]
    pub label: Option<String>,
    #[serde(default)]
    pub agent: Option<String>,
    #[serde(default)]
    pub timeout_secs: Option<u64>,
    #[serde(default)]
    pub extra_args: Vec<String>,
}

impl ModelSpec {
    pub fn from_id(id: impl Into<String>) -> Self {
        Self {
            id: id.into(),
            label: None,
            agent: None,
            timeout_secs: None,
            extra_args: Vec::new(),
        }
    }

    pub fn display_label(&self) -> &str {
        self.label
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or(&self.id)
    }
}

/// Configurable TOML matrix (`--matrix <path.toml>`).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, Default)]
pub struct MatrixConfig {
    #[serde(default)]
    pub schema: Option<String>,
    #[serde(default)]
    pub label: Option<String>,
    #[serde(default)]
    pub trials: Option<usize>,
    #[serde(default)]
    pub device: Option<String>,
    #[serde(default)]
    pub timeout_secs: Option<u64>,
    #[serde(default)]
    pub n_concurrent: Option<usize>,
    #[serde(default)]
    pub models: Vec<ModelSpec>,
}

impl MatrixConfig {
    pub fn from_toml(raw: &str) -> Result<Self, String> {
        let cfg: Self = toml::from_str(raw).map_err(|e| format!("parse matrix TOML: {e}"))?;
        if let Some(s) = &cfg.schema
            && s != MATRIX_SCHEMA
        {
            return Err(format!(
                "unsupported matrix schema {s:?} (expected {MATRIX_SCHEMA:?})"
            ));
        }
        if cfg.models.is_empty() {
            return Err("matrix TOML must contain at least one [[models]] entry".to_string());
        }
        for (i, m) in cfg.models.iter().enumerate() {
            if m.id.trim().is_empty() {
                return Err(format!("matrix [[models]][{i}].id must not be empty"));
            }
        }
        if cfg.trials == Some(0) {
            return Err("matrix `trials` must be >= 1".to_string());
        }
        if cfg.n_concurrent == Some(0) {
            return Err("matrix `n_concurrent` must be >= 1".to_string());
        }
        Ok(cfg)
    }

    pub fn load(path: &Path) -> Result<Self, String> {
        let raw = std::fs::read_to_string(path)
            .map_err(|e| format!("read matrix {}: {e}", path.display()))?;
        Self::from_toml(&raw)
    }
}

/// Exact, overflow-free unbiased `pass@k` estimator (Chen et al., 2021):
/// `1 - C(n - c, k) / C(n, k)`.
pub fn pass_at_k(n: usize, c: usize, k: usize) -> f64 {
    if n == 0 || k == 0 {
        return 0.0;
    }
    let k = k.min(n);
    let c = c.min(n);
    if c == 0 {
        return 0.0;
    }
    if n - c < k {
        return 1.0;
    }
    let mut prod = 1.0f64;
    for i in 0..k {
        prod *= (n - c - i) as f64 / (n - i) as f64;
    }
    (1.0 - prod).clamp(0.0, 1.0)
}

/// Exact, overflow-free unbiased `pass^k` estimator (probability that all `k`
/// sampled trials succeed without replacement): `C(c, k) / C(n, k)`.
pub fn pass_pow_k(n: usize, c: usize, k: usize) -> f64 {
    if n == 0 || k == 0 {
        return 0.0;
    }
    let k = k.min(n);
    let c = c.min(n);
    if c < k {
        return 0.0;
    }
    if c == n {
        return 1.0;
    }
    let mut prod = 1.0f64;
    for i in 0..k {
        prod *= (c - i) as f64 / (n - i) as f64;
    }
    prod.clamp(0.0, 1.0)
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct OracleCheck {
    pub name: String,
    pub passed: bool,
    pub detail: String,
}

impl OracleCheck {
    pub fn pass(name: impl Into<String>, detail: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            passed: true,
            detail: detail.into(),
        }
    }

    pub fn fail(name: impl Into<String>, detail: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            passed: false,
            detail: detail.into(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, Default)]
pub struct DaemonLeakSummary {
    pub clean: bool,
    /// Lingering `ba-daemon` PIDs tied to the trial's runtime dir.
    pub leaked_pids: Vec<u32>,
    /// Lingering `ba-cycles-worker` PIDs tied to the trial's runtime/tmp dir.
    #[serde(default)]
    pub leaked_worker_pids: Vec<u32>,
    pub leaked_sockets: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct VisualRubricItem {
    pub criterion: String,
    pub artifact: String,
}

/// One trial of `(model, task, trial_index)`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct TaskResult {
    pub id: String,
    pub title: String,
    #[serde(default = "default_model")]
    pub model: String,
    #[serde(default)]
    pub model_label: String,
    #[serde(default = "default_trial")]
    pub trial: usize,
    pub passed: bool,
    pub exit_code: Option<i32>,
    pub timed_out: bool,
    pub wall_ms: u64,
    pub compile_errors: u32,
    pub retries: u32,
    pub ba_runs: u32,
    pub workspace: String,
    pub transcript: String,
    #[serde(default)]
    pub opencode_jsonl: Option<String>,
    #[serde(default)]
    pub rel_workspace: String,
    #[serde(default)]
    pub rel_transcript: String,
    #[serde(default)]
    pub rel_opencode_jsonl: Option<String>,
    #[serde(default)]
    pub blood_sources: Vec<String>,
    #[serde(default)]
    pub rendered_pngs: Vec<String>,
    #[serde(default)]
    pub telemetry: Option<AgentTelemetry>,
    #[serde(default)]
    pub efficiency: EfficiencyMetrics,
    #[serde(default)]
    pub friction: Vec<FrictionEvent>,
    pub daemon_leak: DaemonLeakSummary,
    pub artifacts: Vec<String>,
    pub oracles: Vec<OracleCheck>,
    pub visual_rubric: Vec<VisualRubricItem>,
}

fn default_model() -> String {
    "default".to_string()
}

fn default_trial() -> usize {
    1
}

impl TaskResult {
    pub fn display_model(&self) -> &str {
        if self.model_label.trim().is_empty() {
            &self.model
        } else {
            &self.model_label
        }
    }

    pub fn transcript_display(&self) -> &str {
        if self.rel_transcript.is_empty() {
            &self.transcript
        } else {
            &self.rel_transcript
        }
    }

    pub fn workspace_display(&self) -> &str {
        if self.rel_workspace.is_empty() {
            &self.workspace
        } else {
            &self.rel_workspace
        }
    }

    pub fn failing_oracles(&self) -> Vec<&OracleCheck> {
        self.oracles.iter().filter(|o| !o.passed).collect()
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ModelSummary {
    pub model: String,
    pub label: String,
    pub tasks_count: usize,
    pub trials_total: usize,
    pub trials_passed: usize,
    pub k: usize,
    pub pass_at_1: f64,
    pub pass_at_k: f64,
    pub pass_pow_k: f64,
    pub first_try_compile_pct: Option<f64>,
    pub pre_render_qa_pct: f64,
    pub mean_wasted_render_ratio: f64,
    pub mean_turns: f64,
    pub mean_tool_calls: f64,
    pub mean_wall_s: f64,
    pub mean_usd: f64,
    pub total_usd: f64,
    pub total_tokens_input: u64,
    pub total_tokens_output: u64,
    pub total_tokens_reasoning: u64,
    pub total_compile_errors: u32,
    pub prohibited_violations: usize,
    pub daemon_leaks: usize,
    pub worker_leaks: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct TaskModelCell {
    pub task_id: String,
    pub model: String,
    pub n: usize,
    pub c: usize,
    pub k: usize,
    pub pass_at_1: f64,
    pub pass_at_k: f64,
    pub pass_pow_k: f64,
    pub mean_wall_s: f64,
    pub mean_usd: f64,
    pub mean_turns: f64,
    pub compile_errors: u32,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct RunSummary {
    pub total: usize,
    pub passed: usize,
    pub failed: usize,
    pub models_count: usize,
    pub unique_tasks: usize,
    pub trials_per_task: usize,
    pub total_wall_ms: u64,
    pub total_usd: f64,
    pub total_compile_errors: u32,
    pub total_retries: u32,
    pub total_prohibited_violations: usize,
    pub total_leaked_daemons: usize,
    pub total_leaked_workers: usize,
    pub total_leaked_sockets: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Scorecard {
    pub schema: String,
    pub label: String,
    pub mode: String,
    pub device: String,
    pub ba_bin: String,
    pub ba_version: String,
    pub agent_cmd: Option<String>,
    #[serde(default)]
    pub trials_requested: usize,
    pub summary: RunSummary,
    #[serde(default)]
    pub leaderboard: Vec<ModelSummary>,
    #[serde(default)]
    pub matrix: Vec<TaskModelCell>,
    pub tasks: Vec<TaskResult>,
}

impl Scorecard {
    #[cfg(test)]
    pub fn new(
        label: String,
        mode: String,
        device: String,
        ba_bin: String,
        ba_version: String,
        agent_cmd: Option<String>,
        tasks: Vec<TaskResult>,
    ) -> Self {
        Self::with_trials(label, mode, device, ba_bin, ba_version, agent_cmd, 1, tasks)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn with_trials(
        label: String,
        mode: String,
        device: String,
        ba_bin: String,
        ba_version: String,
        agent_cmd: Option<String>,
        trials_requested: usize,
        tasks: Vec<TaskResult>,
    ) -> Self {
        let total = tasks.len();
        let passed = tasks.iter().filter(|t| t.passed).count();
        let failed = total.saturating_sub(passed);
        let total_wall_ms = tasks.iter().map(|t| t.wall_ms).sum();
        let total_usd = tasks
            .iter()
            .filter_map(|t| t.telemetry.as_ref())
            .fold(0.0f64, |acc, tel| acc + tel.usd_cost);
        let total_compile_errors = tasks.iter().map(|t| t.compile_errors).sum();
        let total_retries = tasks.iter().map(|t| t.retries).sum();
        let total_prohibited_violations = tasks
            .iter()
            .map(|t| t.efficiency.prohibited_tools.len())
            .sum();
        let total_leaked_daemons = tasks.iter().map(|t| t.daemon_leak.leaked_pids.len()).sum();
        let total_leaked_workers = tasks
            .iter()
            .map(|t| t.daemon_leak.leaked_worker_pids.len())
            .sum();
        let total_leaked_sockets = tasks
            .iter()
            .map(|t| t.daemon_leak.leaked_sockets.len())
            .sum();

        // Preserve first-seen order of models and task IDs.
        let mut model_order: Vec<(String, String)> = Vec::new();
        let mut task_order: Vec<String> = Vec::new();
        for t in &tasks {
            if !model_order.iter().any(|(m, _)| m == &t.model) {
                model_order.push((t.model.clone(), t.display_model().to_string()));
            }
            if !task_order.iter().any(|id| id == &t.id) {
                task_order.push(t.id.clone());
            }
        }

        let mut matrix = Vec::new();
        let mut leaderboard = Vec::new();

        for (model_id, model_label) in &model_order {
            let m_trials: Vec<&TaskResult> =
                tasks.iter().filter(|t| &t.model == model_id).collect();
            let mut m_cells = Vec::new();
            for tid in &task_order {
                let cell_trials: Vec<&&TaskResult> =
                    m_trials.iter().filter(|t| &t.id == tid).collect();
                if cell_trials.is_empty() {
                    continue;
                }
                let n = cell_trials.len();
                let c = cell_trials.iter().filter(|t| t.passed).count();
                let k = n;
                let mean_wall_s = cell_trials
                    .iter()
                    .map(|t| t.wall_ms as f64 / 1000.0)
                    .sum::<f64>()
                    / n as f64;
                let mean_usd = cell_trials
                    .iter()
                    .map(|t| t.telemetry.as_ref().map_or(0.0, |x| x.usd_cost))
                    .sum::<f64>()
                    / n as f64;
                let mean_turns = cell_trials
                    .iter()
                    .map(|t| t.telemetry.as_ref().map_or(0.0, |x| x.turns as f64))
                    .sum::<f64>()
                    / n as f64;
                let compile_errors = cell_trials.iter().map(|t| t.compile_errors).sum();
                let cell = TaskModelCell {
                    task_id: tid.clone(),
                    model: model_id.clone(),
                    n,
                    c,
                    k,
                    pass_at_1: pass_at_k(n, c, 1),
                    pass_at_k: pass_at_k(n, c, k),
                    pass_pow_k: pass_pow_k(n, c, k),
                    mean_wall_s,
                    mean_usd,
                    mean_turns,
                    compile_errors,
                };
                matrix.push(cell.clone());
                m_cells.push(cell);
            }

            let tc = m_cells.len();
            let tt = m_trials.len();
            let tp = m_trials.iter().filter(|t| t.passed).count();
            let k = m_cells.iter().map(|c| c.n).min().unwrap_or(1).max(1);
            let p1 = if tc > 0 {
                m_cells.iter().map(|c| c.pass_at_1).sum::<f64>() / tc as f64
            } else {
                0.0
            };
            let pk = if tc > 0 {
                m_cells
                    .iter()
                    .map(|c| pass_at_k(c.n, c.c, k))
                    .sum::<f64>()
                    / tc as f64
            } else {
                0.0
            };
            let ppk = if tc > 0 {
                m_cells
                    .iter()
                    .map(|c| pass_pow_k(c.n, c.c, k))
                    .sum::<f64>()
                    / tc as f64
            } else {
                0.0
            };

            let ftc_vals: Vec<bool> = m_trials
                .iter()
                .filter_map(|t| t.efficiency.first_try_compile)
                .collect();
            let first_try_compile_pct = if ftc_vals.is_empty() {
                None
            } else {
                Some(
                    100.0 * ftc_vals.iter().filter(|&&b| b).count() as f64 / ftc_vals.len() as f64,
                )
            };
            let pre_render_qa_pct = if tt > 0 {
                100.0 * m_trials.iter().filter(|t| t.efficiency.pre_render_qa).count() as f64
                    / tt as f64
            } else {
                0.0
            };
            let mean_wasted_render_ratio = if tt > 0 {
                m_trials
                    .iter()
                    .map(|t| t.efficiency.wasted_render_ratio)
                    .sum::<f64>()
                    / tt as f64
            } else {
                0.0
            };
            let mean_turns = if tt > 0 {
                m_trials
                    .iter()
                    .map(|t| t.telemetry.as_ref().map_or(0.0, |x| x.turns as f64))
                    .sum::<f64>()
                    / tt as f64
            } else {
                0.0
            };
            let mean_tool_calls = if tt > 0 {
                m_trials
                    .iter()
                    .map(|t| t.telemetry.as_ref().map_or(0.0, |x| x.tool_calls as f64))
                    .sum::<f64>()
                    / tt as f64
            } else {
                0.0
            };
            let mean_wall_s = if tt > 0 {
                m_trials
                    .iter()
                    .map(|t| t.wall_ms as f64 / 1000.0)
                    .sum::<f64>()
                    / tt as f64
            } else {
                0.0
            };
            let m_total_usd: f64 = m_trials
                .iter()
                .fold(0.0f64, |acc, t| acc + t.telemetry.as_ref().map_or(0.0, |x| x.usd_cost));
            let mean_usd = if tt > 0 { m_total_usd / tt as f64 } else { 0.0 };

            leaderboard.push(ModelSummary {
                model: model_id.clone(),
                label: model_label.clone(),
                tasks_count: tc,
                trials_total: tt,
                trials_passed: tp,
                k,
                pass_at_1: p1,
                pass_at_k: pk,
                pass_pow_k: ppk,
                first_try_compile_pct,
                pre_render_qa_pct,
                mean_wasted_render_ratio,
                mean_turns,
                mean_tool_calls,
                mean_wall_s,
                mean_usd,
                total_usd: m_total_usd,
                total_tokens_input: m_trials
                    .iter()
                    .map(|t| t.telemetry.as_ref().map_or(0, |x| x.tokens.input))
                    .sum(),
                total_tokens_output: m_trials
                    .iter()
                    .map(|t| t.telemetry.as_ref().map_or(0, |x| x.tokens.output))
                    .sum(),
                total_tokens_reasoning: m_trials
                    .iter()
                    .map(|t| t.telemetry.as_ref().map_or(0, |x| x.tokens.reasoning))
                    .sum(),
                total_compile_errors: m_trials.iter().map(|t| t.compile_errors).sum(),
                prohibited_violations: m_trials
                    .iter()
                    .map(|t| t.efficiency.prohibited_tools.len())
                    .sum(),
                daemon_leaks: m_trials.iter().map(|t| t.daemon_leak.leaked_pids.len()).sum(),
                worker_leaks: m_trials
                    .iter()
                    .map(|t| t.daemon_leak.leaked_worker_pids.len())
                    .sum(),
            });
        }

        // Sort leaderboard by Pass@1 desc, Pass^k desc, Mean USD asc, Mean Wall asc.
        leaderboard.sort_by(|a, b| {
            b.pass_at_1
                .total_cmp(&a.pass_at_1)
                .then_with(|| b.pass_pow_k.total_cmp(&a.pass_pow_k))
                .then_with(|| a.mean_usd.total_cmp(&b.mean_usd))
                .then_with(|| a.mean_wall_s.total_cmp(&b.mean_wall_s))
        });

        let trials_per_task = trials_requested.max(
            matrix.iter().map(|c| c.n).max().unwrap_or(1),
        );

        Self {
            schema: SCORECARD_SCHEMA.to_string(),
            label,
            mode,
            device,
            ba_bin,
            ba_version,
            agent_cmd,
            trials_requested: trials_requested.max(1),
            summary: RunSummary {
                total,
                passed,
                failed,
                models_count: model_order.len(),
                unique_tasks: task_order.len(),
                trials_per_task,
                total_wall_ms,
                total_usd,
                total_compile_errors,
                total_retries,
                total_prohibited_violations,
                total_leaked_daemons,
                total_leaked_workers,
                total_leaked_sockets,
            },
            leaderboard,
            matrix,
            tasks,
        }
    }

    pub fn to_toml(&self) -> Result<String, String> {
        toml::to_string_pretty(self).map_err(|e| format!("serialize scorecard TOML: {e}"))
    }

    pub fn from_toml(raw: &str) -> Result<Self, String> {
        let card: Self = toml::from_str(raw).map_err(|e| format!("parse scorecard TOML: {e}"))?;
        if card.schema != SCORECARD_SCHEMA {
            return Err(format!(
                "unsupported scorecard schema {:?} (expected {SCORECARD_SCHEMA:?})",
                card.schema
            ));
        }
        Ok(card)
    }

    pub fn ordered_task_ids(&self) -> Vec<String> {
        let mut ids = Vec::new();
        for t in &self.tasks {
            if !ids.contains(&t.id) {
                ids.push(t.id.clone());
            }
        }
        ids
    }

    pub fn ordered_models(&self) -> Vec<(String, String)> {
        let mut out = Vec::new();
        for m in &self.leaderboard {
            out.push((m.model.clone(), m.label.clone()));
        }
        out
    }

    /// Render the Judge-Ready `summary.md`:
    /// 1. Header & totals
    /// 2. Multi-model leaderboard
    /// 3. Per-task × model matrix
    /// 4. Per-trial table
    /// 5. Per-trial Friction & Error Dossier
    /// 6. Oracle breakdown
    pub fn to_markdown(&self) -> String {
        let mut out = String::new();
        let _ = writeln!(out, "# Baku Eval Scorecard — {}", self.label);
        let _ = writeln!(out);
        let _ = writeln!(
            out,
            "- **Schema:** `{}` | **Mode:** `{}` | **Device:** `{}` | **Models:** {} | **Tasks:** {} | **Trials/task:** {}",
            self.schema,
            self.mode,
            self.device,
            self.summary.models_count,
            self.summary.unique_tasks,
            self.summary.trials_per_task,
        );
        let _ = writeln!(
            out,
            "- **Binary:** `{}` (`{}`)",
            self.ba_bin,
            self.ba_version.trim()
        );
        if let Some(cmd) = &self.agent_cmd {
            let _ = writeln!(out, "- **Agent command:** `{cmd}`");
        }
        let _ = writeln!(
            out,
            "- **Result:** **{}/{} PASS** | **Wall:** {:.2}s | **Total USD:** ${:.4} | **Compile errors:** {} | **Retries:** {} | **Prohibited tools:** {} | **Leaks (daemon/worker/sock):** {}/{}/{}",
            self.summary.passed,
            self.summary.total,
            self.summary.total_wall_ms as f64 / 1000.0,
            self.summary.total_usd,
            self.summary.total_compile_errors,
            self.summary.total_retries,
            self.summary.total_prohibited_violations,
            self.summary.total_leaked_daemons,
            self.summary.total_leaked_workers,
            self.summary.total_leaked_sockets,
        );

        // 1. Leaderboard
        if !self.leaderboard.is_empty() {
            let _ = writeln!(out);
            let _ = writeln!(out, "## Model Leaderboard");
            let _ = writeln!(out);
            let _ = writeln!(
                out,
                "| Model | Passed | Pass@1 | Pass@k | Pass^k | 1st-Try Compile | Pre-Render QA | Wasted Render | Mean Turns | Mean Tools | Mean Wall (s) | Mean USD | Leaks (D/W) |"
            );
            let _ = writeln!(
                out,
                "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"
            );
            for m in &self.leaderboard {
                let ftc = m
                    .first_try_compile_pct
                    .map(|p| format!("{p:.0}%"))
                    .unwrap_or_else(|| "-".to_string());
                let _ = writeln!(
                    out,
                    "| {} (`{}`) | {}/{} | {:.1}% | {:.1}% (k={}) | {:.1}% | {} | {:.0}% | {:.0}% | {:.1} | {:.1} | {:.2} | ${:.4} | {}/{} |",
                    m.label,
                    m.model,
                    m.trials_passed,
                    m.trials_total,
                    m.pass_at_1 * 100.0,
                    m.pass_at_k * 100.0,
                    m.k,
                    m.pass_pow_k * 100.0,
                    ftc,
                    m.pre_render_qa_pct,
                    m.mean_wasted_render_ratio * 100.0,
                    m.mean_turns,
                    m.mean_tool_calls,
                    m.mean_wall_s,
                    m.mean_usd,
                    m.daemon_leaks,
                    m.worker_leaks,
                );
            }
        }

        // 2. Per-Task × Model Matrix
        let models = self.ordered_models();
        let task_ids = self.ordered_task_ids();
        if !models.is_empty() && !task_ids.is_empty() {
            let _ = writeln!(out);
            let _ = writeln!(out, "## Task × Model Matrix");
            let _ = writeln!(out);
            let _ = write!(out, "| Task |");
            for (_, label) in &models {
                let _ = write!(out, " {label} |");
            }
            let _ = writeln!(out);
            let _ = write!(out, "| --- |");
            for _ in &models {
                let _ = write!(out, " --- |");
            }
            let _ = writeln!(out);
            for tid in &task_ids {
                let _ = write!(out, "| `{tid}` |");
                for (mid, _) in &models {
                    if let Some(cell) = self
                        .matrix
                        .iter()
                        .find(|c| &c.task_id == tid && &c.model == mid)
                    {
                        let badge = if cell.c == cell.n {
                            "PASS"
                        } else if cell.c == 0 {
                            "FAIL"
                        } else {
                            "MIXED"
                        };
                        let _ = write!(
                            out,
                            " **{badge}** {}/{} (p@1 {:.0}%, {:.1}s, ${:.3}) |",
                            cell.c,
                            cell.n,
                            cell.pass_at_1 * 100.0,
                            cell.mean_wall_s,
                            cell.mean_usd,
                        );
                    } else {
                        let _ = write!(out, " - |");
                    }
                }
                let _ = writeln!(out);
            }
        }

        // 3. Per-Trial Table
        let _ = writeln!(out);
        let _ = writeln!(out, "## Per-Trial Results");
        let _ = writeln!(out);
        let _ = writeln!(
            out,
            "| Task | Model | Trial | Status | Oracles | Wall (s) | Turns | Tools | USD | Compile Errs | QA | Leaks |"
        );
        let _ = writeln!(
            out,
            "| --- | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |"
        );
        for t in &self.tasks {
            let status = if t.passed {
                "PASS"
            } else if t.timed_out {
                "TIMEOUT"
            } else {
                "FAIL"
            };
            let ok_cnt = t.oracles.iter().filter(|o| o.passed).count();
            let (turns_s, tools_s, usd_s) = match &t.telemetry {
                Some(tel) => (
                    tel.turns.to_string(),
                    tel.tool_calls.to_string(),
                    format!("${:.4}", tel.usd_cost),
                ),
                None => ("-".into(), "-".into(), "-".into()),
            };
            let qa_s = if t.efficiency.pre_render_qa {
                "yes"
            } else {
                "no"
            };
            let leak_s = if t.daemon_leak.clean {
                "clean".to_string()
            } else {
                format!(
                    "{}d/{}w/{}s",
                    t.daemon_leak.leaked_pids.len(),
                    t.daemon_leak.leaked_worker_pids.len(),
                    t.daemon_leak.leaked_sockets.len()
                )
            };
            let _ = writeln!(
                out,
                "| `{}` | {} | {} | **{}** | {}/{} | {:.2} | {} | {} | {} | {} | {} | {} |",
                t.id,
                t.display_model(),
                t.trial,
                status,
                ok_cnt,
                t.oracles.len(),
                t.wall_ms as f64 / 1000.0,
                turns_s,
                tools_s,
                usd_s,
                t.compile_errors,
                qa_s,
                leak_s,
            );
        }

        // 4. Per-Trial Friction & Error Dossier
        let _ = writeln!(out);
        let _ = writeln!(out, "## Per-Trial Friction & Error Dossier");
        let _ = writeln!(out);
        let _ = writeln!(
            out,
            "Automatically extracted failed commands, `BLOOD_COMPILE_ERROR` / CLI errors, \
             `fix_hint` presence, recovery turns, prohibited-tool attempts, wasted renders, \
             failing oracles, and exact relative artifact paths for judge inspection."
        );
        for t in &self.tasks {
            let failing = t.failing_oracles();
            let _ = writeln!(out);
            let _ = writeln!(
                out,
                "### `{}` — {} (trial {}, {})",
                t.id,
                t.display_model(),
                t.trial,
                if t.passed {
                    "PASS"
                } else if t.timed_out {
                    "TIMEOUT"
                } else {
                    "FAIL"
                }
            );
            let jsonl_part = t
                .rel_opencode_jsonl
                .as_deref()
                .or(t.opencode_jsonl.as_deref())
                .map(|p| format!(" | jsonl=`{p}`"))
                .unwrap_or_default();
            let _ = writeln!(
                out,
                "- **Paths:** transcript=`{}`{jsonl_part} | work=`{}`",
                t.transcript_display(),
                t.workspace_display(),
            );
            if !t.blood_sources.is_empty() {
                let _ = writeln!(
                    out,
                    "- **Blood sources:** {}",
                    t.blood_sources
                        .iter()
                        .map(|s| format!("`{s}`"))
                        .collect::<Vec<_>>()
                        .join(", ")
                );
            }
            if !t.rendered_pngs.is_empty() {
                let _ = writeln!(
                    out,
                    "- **Rendered PNGs:** {}",
                    t.rendered_pngs
                        .iter()
                        .map(|s| format!("`{s}`"))
                        .collect::<Vec<_>>()
                        .join(", ")
                );
            }
            let ftc_s = match t.efficiency.first_try_compile {
                Some(true) => "yes",
                Some(false) => "no",
                None => "n/a",
            };
            let _ = writeln!(
                out,
                "- **Efficiency:** first_try_compile={ftc_s} | compile_errors={} | ba_runs={} | discovery_calls={} | pre_render_qa={} ({:?}) | wasted_renders={}/{} ({:.0}%) | self_correction_loop={} | prohibited={:?}",
                t.efficiency.compile_errors,
                t.efficiency.ba_runs,
                t.efficiency.discovery_calls,
                t.efficiency.pre_render_qa,
                t.efficiency.pre_render_qa_signals,
                t.efficiency.wasted_renders,
                t.efficiency.render_calls,
                t.efficiency.wasted_render_ratio * 100.0,
                t.efficiency.self_correction_loop,
                t.efficiency.prohibited_tools,
            );
            if !failing.is_empty() {
                let _ = writeln!(out, "- **Failing oracles ({}):**", failing.len());
                for o in failing {
                    let _ = writeln!(out, "  - `{}`: {}", o.name, o.detail);
                }
            }
            if t.friction.is_empty() {
                let _ = writeln!(out, "- **Friction events:** none (clean run)");
            } else {
                let _ = writeln!(out, "- **Friction events ({}):**", t.friction.len());
                for f in &t.friction {
                    let code_s = f
                        .error_code
                        .as_deref()
                        .map(|c| format!(" [{c}]"))
                        .unwrap_or_default();
                    let rec_s = match f.recovery_turns {
                        Some(n) => format!("recovered in {n} turn(s)"),
                        None if f.kind == "wasted_render" || f.kind == "prohibited_tool" => {
                            "n/a".to_string()
                        }
                        None => "unrecovered".to_string(),
                    };
                    let hint_s = match (&f.fix_hint, f.fix_hint_shown) {
                        (Some(h), _) => format!("yes (`{}`)", h.replace('\n', " ")),
                        (None, true) => "yes".to_string(),
                        (None, false) => "NO".to_string(),
                    };
                    let _ = writeln!(
                        out,
                        "  - turn {} `{}`{code_s} | {rec_s} | fix_hint: {hint_s}",
                        f.turn, f.kind
                    );
                    if !f.command.is_empty() {
                        let _ = writeln!(out, "    - cmd: `{}`", f.command.replace('\n', " "));
                    }
                    let _ = writeln!(out, "    - msg: {}", f.message.replace('\n', " | "));
                }
            }
        }

        // 5. Oracle Breakdown
        let _ = writeln!(out);
        let _ = writeln!(out, "## Oracle Breakdown");
        for t in &self.tasks {
            let _ = writeln!(out);
            let _ = writeln!(
                out,
                "### `{}` — {} [{} t{}] ({})",
                t.id,
                t.title,
                t.display_model(),
                t.trial,
                if t.passed { "PASS" } else { "FAIL" }
            );
            for o in &t.oracles {
                let mark = if o.passed { "PASS" } else { "FAIL" };
                let _ = writeln!(out, "- [{mark}] `{}`: {}", o.name, o.detail);
            }
        }

        // 6. Visual Rubric Checklist
        let _ = writeln!(out);
        let _ = writeln!(out, "## Visual Rubric Checklist (Multimodal Judge Review)");
        for t in &self.tasks {
            if t.visual_rubric.is_empty() {
                continue;
            }
            let _ = writeln!(out);
            let _ = writeln!(out, "### `{}` — {} (trial {})", t.id, t.display_model(), t.trial);
            for item in &t.visual_rubric {
                let _ = writeln!(out, "- [ ] {} — `{}`", item.criterion, item.artifact);
            }
        }
        out
    }

    /// Render a concise, self-contained `judge_brief.md` so any external judge
    /// agent (and human) handed `<out-dir>` can immediately audit the run,
    /// inspect every rendered PNG + friction dossier, and propose concrete fixes.
    pub fn to_judge_brief(&self) -> String {
        let mut out = String::new();
        let _ = writeln!(out, "# Baku Eval Judge Brief — {}", self.label);
        let _ = writeln!(out);
        let _ = writeln!(
            out,
            "You are auditing an on-demand **Baku Agent Eval Suite** run (`{}`). \
             All deterministic checks (oracles, file/container parsing, leak sweeps, \
             prohibited-tool scans, and telemetry extraction) have already run. \
             Your job is to **visually and qualitatively judge** the results and bring \
             concrete errors and actionable fixes to a human.",
            self.schema
        );
        let _ = writeln!(out);
        let _ = writeln!(out, "## Bundle Contents (relative to this directory)");
        let _ = writeln!(out, "- `scorecard.toml` — full structured metrics, leaderboard, matrix, telemetry, friction, and oracle results.");
        let _ = writeln!(out, "- `summary.md` — leaderboard, task × model matrix, per-trial **Friction & Error Dossier**, and oracle breakdown.");
        let _ = writeln!(out, "- `judge_brief.md` — this file (triage queue, artifact manifest, visual rubric).");
        let _ = writeln!(out, "- `proof/index.html` — Stage-publishable side-by-side visual comparison sheet (`stage publish proof ...`) with persistent `data-stage-field` voting/comment controls.");
        let _ = writeln!(out);
        let _ = writeln!(out, "## Audit Protocol");
        let _ = writeln!(out, "1. Read `summary.md` (Leaderboard, Task × Model Matrix, and Friction & Error Dossier).");
        let _ = writeln!(out, "2. Work through the **Priority Triage Queue** below: inspect every **FAILED** trial first, then **PASSED-WITH-FRICTION** trials, then spot-check **CLEAN PASS** renders.");
        let _ = writeln!(out, "3. **Open every rendered PNG** listed in the Visual Rubric Checklist with an image-capable read tool. Automated oracles catch blank/corrupt files, not ugly framing, clipped highlights, floating props, or bad shaders.");
        let _ = writeln!(out, "4. For each failure or friction event, read the trial's `.blood` source, `transcript.log`, and (if present) `opencode.jsonl`. Classify its root cause as one of:");
        let _ = writeln!(out, "   - `SKILL_GAP` (`SKILL.md` missing/unclear workflow or API)");
        let _ = writeln!(out, "   - `GUIDE_GAP` (`ba guide` / `ba describe` missing/stale example or flag)");
        let _ = writeln!(out, "   - `FIX_HINT_GAP` (error lacked a `fix_hint` or gave a misleading one)");
        let _ = writeln!(out, "   - `CLI_ERGONOMICS` (surprising flag/default/exit behavior, e.g. `session.close` vs `session.shutdown`)");
        let _ = writeln!(out, "   - `ENGINE_BUG` (real Baku/Blood/Cycles/daemon defect)");
        let _ = writeln!(out, "   - `EVAL_AMBIGUITY` (prompt or oracle defect — fix the eval, not Baku)");
        let _ = writeln!(out, "   - `MODEL_MISTAKE` (docs & hints were clear; model ignored them)");
        let _ = writeln!(out, "5. Note: `warm-session-recovery` intentionally triggers one failing turn (`turn2_fail.blood`) to test atomic rollback; do not flag that expected failure as a Baku bug.");

        // Priority triage queue
        let mut failed: Vec<&TaskResult> = self.tasks.iter().filter(|t| !t.passed).collect();
        let mut friction_pass: Vec<&TaskResult> = self
            .tasks
            .iter()
            .filter(|t| t.passed && (!t.friction.is_empty() || t.compile_errors > 0))
            .collect();
        let clean_pass: Vec<&TaskResult> = self
            .tasks
            .iter()
            .filter(|t| t.passed && t.friction.is_empty() && t.compile_errors == 0)
            .collect();
        failed.sort_by_key(|a| std::cmp::Reverse(a.friction.len()));
        friction_pass.sort_by(|a, b| {
            b.compile_errors
                .cmp(&a.compile_errors)
                .then_with(|| b.friction.len().cmp(&a.friction.len()))
        });

        let _ = writeln!(out);
        let _ = writeln!(
            out,
            "## Priority Triage Queue ({} failed, {} passed-with-friction, {} clean)",
            failed.len(),
            friction_pass.len(),
            clean_pass.len()
        );
        let emit_queue = |out: &mut String, heading: &str, items: &[&TaskResult]| {
            let _ = writeln!(out);
            let _ = writeln!(out, "### {heading} ({})", items.len());
            if items.is_empty() {
                let _ = writeln!(out, "- _None._");
                return;
            }
            for t in items {
                let fail_names: Vec<&str> =
                    t.failing_oracles().iter().map(|o| o.name.as_str()).collect();
                let _ = writeln!(
                    out,
                    "- [ ] `{}` | {} | t{} | compile_errs={} | friction={} | wasted_renders={}/{} | failing_oracles={:?} | `{}`",
                    t.id,
                    t.display_model(),
                    t.trial,
                    t.compile_errors,
                    t.friction.len(),
                    t.efficiency.wasted_renders,
                    t.efficiency.render_calls,
                    fail_names,
                    t.transcript_display(),
                );
            }
        };
        emit_queue(&mut out, "P0 — Failed / Timed Out", &failed);
        emit_queue(&mut out, "P1 — Passed With Friction", &friction_pass);
        emit_queue(&mut out, "P2 — Clean Passes (Visual Check)", &clean_pass);

        // Artifact Manifest & Visual Rubric
        let _ = writeln!(out);
        let _ = writeln!(out, "## Artifact Manifest & Visual Rubric Checklist");
        for t in &self.tasks {
            let _ = writeln!(out);
            let _ = writeln!(
                out,
                "### `{}` — {} (trial {}, {})",
                t.id,
                t.display_model(),
                t.trial,
                if t.passed { "PASS" } else { "FAIL" }
            );
            let _ = writeln!(out, "- Transcript: `{}`", t.transcript_display());
            if let Some(j) = t.rel_opencode_jsonl.as_deref().or(t.opencode_jsonl.as_deref()) {
                let _ = writeln!(out, "- OpenCode JSONL: `{j}`");
            }
            if !t.blood_sources.is_empty() {
                let _ = writeln!(out, "- `.blood` files: {}", t.blood_sources.iter().map(|s| format!("`{s}`")).collect::<Vec<_>>().join(", "));
            }
            if !t.rendered_pngs.is_empty() {
                let _ = writeln!(out, "- PNGs: {}", t.rendered_pngs.iter().map(|s| format!("`{s}`")).collect::<Vec<_>>().join(", "));
            }
            for item in &t.visual_rubric {
                let _ = writeln!(out, "- [ ] {} (`{}`)", item.criterion, item.artifact);
            }
        }

        let _ = writeln!(out);
        let _ = writeln!(out, "## Recommended Report Format for the Human");
        let _ = writeln!(out, "1. **Executive Verdict:** overall pass@1 / pass^k, visual quality verdict, and top 3 takeaways.");
        let _ = writeln!(out, "2. **Ranked Actionable Findings:** for each finding, state `[Category]`, affected `(task, model, trial)`, exact evidence (quote error or cite PNG), and the **exact proposed edit** (file/section in `SKILL.md`, `ba guide`, `fix_hint`, or engine).");
        let _ = writeln!(out, "3. **Visual Review Flags:** any trial that passed automated oracles but failed the visual rubric.");
        let _ = writeln!(out, "4. **Stage Link:** if published, share both Open and Review URLs for `proof/index.html`.");
        out
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TaskDeltaKind {
    UnchangedPass,
    UnchangedFail,
    Fixed,
    Regressed,
    Added,
    Removed,
}

impl TaskDeltaKind {
    pub fn label(&self) -> &'static str {
        match self {
            Self::UnchangedPass => "PASS -> PASS",
            Self::UnchangedFail => "FAIL -> FAIL",
            Self::Fixed => "FIXED (FAIL -> PASS)",
            Self::Regressed => "REGRESSED (PASS -> FAIL)",
            Self::Added => "ADDED",
            Self::Removed => "REMOVED",
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct ModelComparison {
    pub model: String,
    pub base_pass_at_1: Option<f64>,
    pub cand_pass_at_1: Option<f64>,
    pub base_pass_pow_k: Option<f64>,
    pub cand_pass_pow_k: Option<f64>,
    pub base_mean_usd: Option<f64>,
    pub cand_mean_usd: Option<f64>,
    pub base_mean_turns: Option<f64>,
    pub cand_mean_turns: Option<f64>,
    pub base_mean_wall_s: Option<f64>,
    pub cand_mean_wall_s: Option<f64>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct TaskComparison {
    pub id: String,
    pub model: String,
    pub kind: TaskDeltaKind,
    pub base_pass_rate: Option<f64>,
    pub cand_pass_rate: Option<f64>,
    pub base_wall_ms: Option<u64>,
    pub cand_wall_ms: Option<u64>,
    pub base_compile_errors: Option<u32>,
    pub cand_compile_errors: Option<u32>,
    pub base_retries: Option<u32>,
    pub cand_retries: Option<u32>,
    pub gained_oracles: Vec<String>,
    pub lost_oracles: Vec<String>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct ComparisonReport {
    pub baseline_label: String,
    pub candidate_label: String,
    pub baseline_passed: usize,
    pub baseline_total: usize,
    pub candidate_passed: usize,
    pub candidate_total: usize,
    pub baseline_wall_ms: u64,
    pub candidate_wall_ms: u64,
    pub baseline_usd: f64,
    pub candidate_usd: f64,
    pub baseline_compile_errors: u32,
    pub candidate_compile_errors: u32,
    pub baseline_retries: u32,
    pub candidate_retries: u32,
    pub baseline_leaks: usize,
    pub candidate_leaks: usize,
    pub regressions: usize,
    pub fixes: usize,
    pub models: Vec<ModelComparison>,
    pub tasks: Vec<TaskComparison>,
}

pub fn compare_scorecards(baseline: &Scorecard, candidate: &Scorecard) -> ComparisonReport {
    let single_model = baseline.summary.models_count <= 1 && candidate.summary.models_count <= 1;
    let key_of = |t: &TaskResult| -> (String, String) {
        if single_model {
            (String::new(), t.id.clone())
        } else {
            (t.model.clone(), t.id.clone())
        }
    };

    let mut base_groups: BTreeMap<(String, String), Vec<&TaskResult>> = BTreeMap::new();
    let mut cand_groups: BTreeMap<(String, String), Vec<&TaskResult>> = BTreeMap::new();
    let mut keys: Vec<(String, String)> = Vec::new();
    for t in &baseline.tasks {
        let k = key_of(t);
        if !keys.contains(&k) {
            keys.push(k.clone());
        }
        base_groups.entry(k).or_default().push(t);
    }
    for t in &candidate.tasks {
        let k = key_of(t);
        if !keys.contains(&k) {
            keys.push(k.clone());
        }
        cand_groups.entry(k).or_default().push(t);
    }

    let mut regressions = 0usize;
    let mut fixes = 0usize;
    let mut tasks = Vec::with_capacity(keys.len());

    let group_stats = |g: &[&TaskResult]| {
        let n = g.len().max(1);
        let c = g.iter().filter(|t| t.passed).count();
        let rate = c as f64 / n as f64;
        let wall = g.iter().map(|t| t.wall_ms).sum::<u64>() / n as u64;
        let ce = g.iter().map(|t| t.compile_errors).sum::<u32>();
        let rt = g.iter().map(|t| t.retries).sum::<u32>();
        let mut oracles: BTreeMap<String, bool> = BTreeMap::new();
        for t in g {
            for o in &t.oracles {
                oracles
                    .entry(o.name.clone())
                    .and_modify(|v| *v = *v && o.passed)
                    .or_insert(o.passed);
            }
        }
        (c == g.len() && !g.is_empty(), rate, wall, ce, rt, oracles)
    };

    for (model_k, id) in keys {
        match (
            base_groups.get(&(model_k.clone(), id.clone())),
            cand_groups.get(&(model_k.clone(), id.clone())),
        ) {
            (Some(bg), Some(cg)) => {
                let (b_all, b_rate, b_wall, b_ce, b_rt, b_or) = group_stats(bg);
                let (c_all, c_rate, c_wall, c_ce, c_rt, c_or) = group_stats(cg);
                let kind = match (b_all, c_all) {
                    (true, true) => TaskDeltaKind::UnchangedPass,
                    (false, false) if c_rate > b_rate + 1e-9 => {
                        fixes += 1;
                        TaskDeltaKind::Fixed
                    }
                    (false, false) if c_rate + 1e-9 < b_rate => {
                        regressions += 1;
                        TaskDeltaKind::Regressed
                    }
                    (false, false) => TaskDeltaKind::UnchangedFail,
                    (false, true) => {
                        fixes += 1;
                        TaskDeltaKind::Fixed
                    }
                    (true, false) => {
                        regressions += 1;
                        TaskDeltaKind::Regressed
                    }
                };
                let mut gained = Vec::new();
                let mut lost = Vec::new();
                for (name, &c_ok) in &c_or {
                    let b_ok = b_or.get(name).copied().unwrap_or(false);
                    if c_ok && !b_ok {
                        gained.push(name.clone());
                    } else if !c_ok && b_ok {
                        lost.push(name.clone());
                    }
                }
                tasks.push(TaskComparison {
                    id,
                    model: model_k,
                    kind,
                    base_pass_rate: Some(b_rate),
                    cand_pass_rate: Some(c_rate),
                    base_wall_ms: Some(b_wall),
                    cand_wall_ms: Some(c_wall),
                    base_compile_errors: Some(b_ce),
                    cand_compile_errors: Some(c_ce),
                    base_retries: Some(b_rt),
                    cand_retries: Some(c_rt),
                    gained_oracles: gained,
                    lost_oracles: lost,
                });
            }
            (None, Some(cg)) => {
                let (_, c_rate, c_wall, c_ce, c_rt, _) = group_stats(cg);
                tasks.push(TaskComparison {
                    id,
                    model: model_k,
                    kind: TaskDeltaKind::Added,
                    base_pass_rate: None,
                    cand_pass_rate: Some(c_rate),
                    base_wall_ms: None,
                    cand_wall_ms: Some(c_wall),
                    base_compile_errors: None,
                    cand_compile_errors: Some(c_ce),
                    base_retries: None,
                    cand_retries: Some(c_rt),
                    gained_oracles: Vec::new(),
                    lost_oracles: Vec::new(),
                });
            }
            (Some(bg), None) => {
                let (_, b_rate, b_wall, b_ce, b_rt, _) = group_stats(bg);
                tasks.push(TaskComparison {
                    id,
                    model: model_k,
                    kind: TaskDeltaKind::Removed,
                    base_pass_rate: Some(b_rate),
                    cand_pass_rate: None,
                    base_wall_ms: Some(b_wall),
                    cand_wall_ms: None,
                    base_compile_errors: Some(b_ce),
                    cand_compile_errors: None,
                    base_retries: Some(b_rt),
                    cand_retries: None,
                    gained_oracles: Vec::new(),
                    lost_oracles: Vec::new(),
                });
            }
            (None, None) => {}
        }
    }

    let mut model_ids: Vec<String> = Vec::new();
    for m in baseline.leaderboard.iter().chain(candidate.leaderboard.iter()) {
        if !model_ids.contains(&m.model) {
            model_ids.push(m.model.clone());
        }
    }
    let models = model_ids
        .into_iter()
        .map(|mid| {
            let b = baseline.leaderboard.iter().find(|m| m.model == mid);
            let c = candidate.leaderboard.iter().find(|m| m.model == mid);
            ModelComparison {
                model: mid,
                base_pass_at_1: b.map(|m| m.pass_at_1),
                cand_pass_at_1: c.map(|m| m.pass_at_1),
                base_pass_pow_k: b.map(|m| m.pass_pow_k),
                cand_pass_pow_k: c.map(|m| m.pass_pow_k),
                base_mean_usd: b.map(|m| m.mean_usd),
                cand_mean_usd: c.map(|m| m.mean_usd),
                base_mean_turns: b.map(|m| m.mean_turns),
                cand_mean_turns: c.map(|m| m.mean_turns),
                base_mean_wall_s: b.map(|m| m.mean_wall_s),
                cand_mean_wall_s: c.map(|m| m.mean_wall_s),
            }
        })
        .collect();

    ComparisonReport {
        baseline_label: baseline.label.clone(),
        candidate_label: candidate.label.clone(),
        baseline_passed: baseline.summary.passed,
        baseline_total: baseline.summary.total,
        candidate_passed: candidate.summary.passed,
        candidate_total: candidate.summary.total,
        baseline_wall_ms: baseline.summary.total_wall_ms,
        candidate_wall_ms: candidate.summary.total_wall_ms,
        baseline_usd: baseline.summary.total_usd,
        candidate_usd: candidate.summary.total_usd,
        baseline_compile_errors: baseline.summary.total_compile_errors,
        candidate_compile_errors: candidate.summary.total_compile_errors,
        baseline_retries: baseline.summary.total_retries,
        candidate_retries: candidate.summary.total_retries,
        baseline_leaks: baseline.summary.total_leaked_daemons
            + baseline.summary.total_leaked_workers
            + baseline.summary.total_leaked_sockets,
        candidate_leaks: candidate.summary.total_leaked_daemons
            + candidate.summary.total_leaked_workers
            + candidate.summary.total_leaked_sockets,
        regressions,
        fixes,
        models,
        tasks,
    }
}

impl ComparisonReport {
    pub fn to_markdown(&self) -> String {
        let mut out = String::new();
        let _ = writeln!(
            out,
            "# Baku Eval Comparison: `{}` vs `{}`",
            self.baseline_label, self.candidate_label
        );
        let _ = writeln!(out);
        let wall_delta_s =
            (self.candidate_wall_ms as f64 - self.baseline_wall_ms as f64) / 1000.0;
        let wall_ratio = if self.baseline_wall_ms > 0 {
            self.candidate_wall_ms as f64 / self.baseline_wall_ms as f64
        } else {
            0.0
        };
        let _ = writeln!(
            out,
            "- **Pass count:** {}/{} -> {}/{} (**+{} fixed, -{} regressed**)",
            self.baseline_passed,
            self.baseline_total,
            self.candidate_passed,
            self.candidate_total,
            self.fixes,
            self.regressions,
        );
        let _ = writeln!(
            out,
            "- **Total wall:** {:.2}s -> {:.2}s ({:+.2}s, {:.2}x) | **Total USD:** ${:.4} -> ${:.4} ({:+.4})",
            self.baseline_wall_ms as f64 / 1000.0,
            self.candidate_wall_ms as f64 / 1000.0,
            wall_delta_s,
            wall_ratio,
            self.baseline_usd,
            self.candidate_usd,
            self.candidate_usd - self.baseline_usd,
        );
        let _ = writeln!(
            out,
            "- **Compile errors:** {} -> {} ({:+}) | **Retries:** {} -> {} ({:+}) | **Leaks:** {} -> {}",
            self.baseline_compile_errors,
            self.candidate_compile_errors,
            self.candidate_compile_errors as i64 - self.baseline_compile_errors as i64,
            self.baseline_retries,
            self.candidate_retries,
            self.candidate_retries as i64 - self.baseline_retries as i64,
            self.baseline_leaks,
            self.candidate_leaks,
        );

        if !self.models.is_empty() {
            let _ = writeln!(out);
            let _ = writeln!(out, "## Model Deltas");
            let _ = writeln!(out);
            let _ = writeln!(
                out,
                "| Model | Pass@1 | Pass^k | Mean Turns | Mean Wall (s) | Mean USD |"
            );
            let _ = writeln!(out, "| --- | --- | --- | --- | --- | --- |");
            let fp = |a: Option<f64>, b: Option<f64>, pct: bool| -> String {
                let f = |v: f64| {
                    if pct {
                        format!("{:.1}%", v * 100.0)
                    } else {
                        format!("{v:.2}")
                    }
                };
                match (a, b) {
                    (Some(x), Some(y)) => format!("{} -> {}", f(x), f(y)),
                    (Some(x), None) => format!("{} -> -", f(x)),
                    (None, Some(y)) => format!("- -> {}", f(y)),
                    (None, None) => "-".into(),
                }
            };
            for m in &self.models {
                let usd = match (m.base_mean_usd, m.cand_mean_usd) {
                    (Some(x), Some(y)) => format!("${x:.4} -> ${y:.4}"),
                    (Some(x), None) => format!("${x:.4} -> -"),
                    (None, Some(y)) => format!("- -> ${y:.4}"),
                    (None, None) => "-".into(),
                };
                let _ = writeln!(
                    out,
                    "| `{}` | {} | {} | {} | {} | {} |",
                    m.model,
                    fp(m.base_pass_at_1, m.cand_pass_at_1, true),
                    fp(m.base_pass_pow_k, m.cand_pass_pow_k, true),
                    fp(m.base_mean_turns, m.cand_mean_turns, false),
                    fp(m.base_mean_wall_s, m.cand_mean_wall_s, false),
                    usd,
                );
            }
        }

        let _ = writeln!(out);
        let _ = writeln!(out, "## Task Deltas");
        let _ = writeln!(out);
        let _ = writeln!(
            out,
            "| Task | Outcome | Base (s) | Cand (s) | Delta (s) | Compile Errs | Retries | Oracle Diff |"
        );
        let _ = writeln!(
            out,
            "| --- | --- | ---: | ---: | ---: | --- | --- | --- |"
        );
        for t in &self.tasks {
            let label = if t.model.is_empty() {
                format!("`{}`", t.id)
            } else {
                format!("`{}` ({})", t.id, t.model)
            };
            let bs = t
                .base_wall_ms
                .map(|m| format!("{:.2}", m as f64 / 1000.0))
                .unwrap_or_else(|| "-".into());
            let cs = t
                .cand_wall_ms
                .map(|m| format!("{:.2}", m as f64 / 1000.0))
                .unwrap_or_else(|| "-".into());
            let ds = match (t.base_wall_ms, t.cand_wall_ms) {
                (Some(b), Some(c)) => format!("{:+.2}", (c as f64 - b as f64) / 1000.0),
                _ => "-".into(),
            };
            let ce = fmt_pair(t.base_compile_errors, t.cand_compile_errors);
            let rt = fmt_pair(t.base_retries, t.cand_retries);
            let mut diff_parts = Vec::new();
            for g in &t.gained_oracles {
                diff_parts.push(format!("+`{g}`"));
            }
            for l in &t.lost_oracles {
                diff_parts.push(format!("-`{l}`"));
            }
            let diff = if diff_parts.is_empty() {
                "-".to_string()
            } else {
                diff_parts.join(", ")
            };
            let _ = writeln!(
                out,
                "| {label} | {} | {bs} | {cs} | {ds} | {ce} | {rt} | {diff} |",
                t.kind.label(),
            );
        }
        out
    }
}

fn fmt_pair(a: Option<u32>, b: Option<u32>) -> String {
    match (a, b) {
        (Some(x), Some(y)) => format!("{x} -> {y}"),
        (Some(x), None) => format!("{x} -> -"),
        (None, Some(y)) => format!("- -> {y}"),
        (None, None) => "-".into(),
    }
}
