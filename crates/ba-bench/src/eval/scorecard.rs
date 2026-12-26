//! TOML scorecards, Markdown summaries, and side-by-side run comparison for
//! `ba-bench eval`. Zero JSON anywhere.

use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fmt::Write as _;

pub const SCORECARD_SCHEMA: &str = "baku.eval-scorecard/1";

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
    pub leaked_pids: Vec<u32>,
    pub leaked_sockets: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct VisualRubricItem {
    pub criterion: String,
    pub artifact: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct TaskResult {
    pub id: String,
    pub title: String,
    pub passed: bool,
    pub exit_code: Option<i32>,
    pub timed_out: bool,
    pub wall_ms: u64,
    pub compile_errors: u32,
    pub retries: u32,
    pub ba_runs: u32,
    pub workspace: String,
    pub transcript: String,
    pub daemon_leak: DaemonLeakSummary,
    pub artifacts: Vec<String>,
    pub oracles: Vec<OracleCheck>,
    pub visual_rubric: Vec<VisualRubricItem>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct RunSummary {
    pub total: usize,
    pub passed: usize,
    pub failed: usize,
    pub total_wall_ms: u64,
    pub total_compile_errors: u32,
    pub total_retries: u32,
    pub total_leaked_daemons: usize,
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
    pub summary: RunSummary,
    pub tasks: Vec<TaskResult>,
}

impl Scorecard {
    pub fn new(
        label: String,
        mode: String,
        device: String,
        ba_bin: String,
        ba_version: String,
        agent_cmd: Option<String>,
        tasks: Vec<TaskResult>,
    ) -> Self {
        let total = tasks.len();
        let passed = tasks.iter().filter(|t| t.passed).count();
        let failed = total.saturating_sub(passed);
        let total_wall_ms = tasks.iter().map(|t| t.wall_ms).sum();
        let total_compile_errors = tasks.iter().map(|t| t.compile_errors).sum();
        let total_retries = tasks.iter().map(|t| t.retries).sum();
        let total_leaked_daemons = tasks.iter().map(|t| t.daemon_leak.leaked_pids.len()).sum();
        let total_leaked_sockets = tasks
            .iter()
            .map(|t| t.daemon_leak.leaked_sockets.len())
            .sum();
        Self {
            schema: SCORECARD_SCHEMA.to_string(),
            label,
            mode,
            device,
            ba_bin,
            ba_version,
            agent_cmd,
            summary: RunSummary {
                total,
                passed,
                failed,
                total_wall_ms,
                total_compile_errors,
                total_retries,
                total_leaked_daemons,
                total_leaked_sockets,
            },
            tasks,
        }
    }

    pub fn to_toml(&self) -> Result<String, String> {
        toml::to_string_pretty(self).map_err(|e| format!("serialize scorecard TOML: {e}"))
    }

    pub fn from_toml(raw: &str) -> Result<Self, String> {
        let card: Self =
            toml::from_str(raw).map_err(|e| format!("parse scorecard TOML: {e}"))?;
        if card.schema != SCORECARD_SCHEMA {
            return Err(format!(
                "unsupported scorecard schema {:?} (expected {SCORECARD_SCHEMA:?})",
                card.schema
            ));
        }
        Ok(card)
    }

    pub fn to_markdown(&self) -> String {
        let mut out = String::new();
        let _ = writeln!(out, "# Baku Eval Scorecard — {}", self.label);
        let _ = writeln!(out);
        let _ = writeln!(
            out,
            "- **Schema:** `{}` | **Mode:** `{}` | **Device:** `{}`",
            self.schema, self.mode, self.device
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
            "- **Result:** **{}/{} PASS** | **Wall:** {:.2}s | **Compile errors:** {} | **Retries:** {} | **Leaked daemons/sockets:** {}/{}",
            self.summary.passed,
            self.summary.total,
            self.summary.total_wall_ms as f64 / 1000.0,
            self.summary.total_compile_errors,
            self.summary.total_retries,
            self.summary.total_leaked_daemons,
            self.summary.total_leaked_sockets,
        );
        let _ = writeln!(out);
        let _ = writeln!(
            out,
            "| Task | Status | Oracles | Wall (s) | Exit | Compile Errs | Retries | Daemon Leak |"
        );
        let _ = writeln!(
            out,
            "| --- | --- | --- | ---: | ---: | ---: | ---: | --- |"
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
            let exit_s = t
                .exit_code
                .map(|c| c.to_string())
                .unwrap_or_else(|| "-".to_string());
            let leak_s = if t.daemon_leak.clean {
                "clean".to_string()
            } else {
                format!(
                    "{} pid / {} sock",
                    t.daemon_leak.leaked_pids.len(),
                    t.daemon_leak.leaked_sockets.len()
                )
            };
            let _ = writeln!(
                out,
                "| `{}` | **{}** | {}/{} | {:.2} | {} | {} | {} | {} |",
                t.id,
                status,
                ok_cnt,
                t.oracles.len(),
                t.wall_ms as f64 / 1000.0,
                exit_s,
                t.compile_errors,
                t.retries,
                leak_s,
            );
        }

        let _ = writeln!(out);
        let _ = writeln!(out, "## Oracle Breakdown");
        for t in &self.tasks {
            let _ = writeln!(out);
            let _ = writeln!(
                out,
                "### `{}` — {} ({})",
                t.id,
                t.title,
                if t.passed { "PASS" } else { "FAIL" }
            );
            let _ = writeln!(out, "- Transcript: `{}`", t.transcript);
            for o in &t.oracles {
                let mark = if o.passed { "PASS" } else { "FAIL" };
                let _ = writeln!(out, "- [{mark}] `{}`: {}", o.name, o.detail);
            }
        }

        let _ = writeln!(out);
        let _ = writeln!(out, "## Visual Rubric Checklist (Multimodal Judge Review)");
        for t in &self.tasks {
            if t.visual_rubric.is_empty() {
                continue;
            }
            let _ = writeln!(out);
            let _ = writeln!(out, "### `{}`", t.id);
            for item in &t.visual_rubric {
                let _ = writeln!(out, "- [ ] {} — `{}`", item.criterion, item.artifact);
            }
        }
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
pub struct TaskComparison {
    pub id: String,
    pub kind: TaskDeltaKind,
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
    pub baseline_compile_errors: u32,
    pub candidate_compile_errors: u32,
    pub baseline_retries: u32,
    pub candidate_retries: u32,
    pub baseline_leaks: usize,
    pub candidate_leaks: usize,
    pub regressions: usize,
    pub fixes: usize,
    pub tasks: Vec<TaskComparison>,
}

pub fn compare_scorecards(baseline: &Scorecard, candidate: &Scorecard) -> ComparisonReport {
    let base_map: BTreeMap<&str, &TaskResult> =
        baseline.tasks.iter().map(|t| (t.id.as_str(), t)).collect();
    let cand_map: BTreeMap<&str, &TaskResult> = candidate
        .tasks
        .iter()
        .map(|t| (t.id.as_str(), t))
        .collect();

    let mut ids: Vec<&str> = Vec::new();
    for t in &baseline.tasks {
        if !ids.contains(&t.id.as_str()) {
            ids.push(t.id.as_str());
        }
    }
    for t in &candidate.tasks {
        if !ids.contains(&t.id.as_str()) {
            ids.push(t.id.as_str());
        }
    }

    let mut regressions = 0usize;
    let mut fixes = 0usize;
    let mut tasks = Vec::with_capacity(ids.len());

    for id in ids {
        match (base_map.get(id).copied(), cand_map.get(id).copied()) {
            (Some(b), Some(c)) => {
                let kind = match (b.passed, c.passed) {
                    (true, true) => TaskDeltaKind::UnchangedPass,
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
                let b_oracles: BTreeMap<&str, bool> = b
                    .oracles
                    .iter()
                    .map(|o| (o.name.as_str(), o.passed))
                    .collect();
                let c_oracles: BTreeMap<&str, bool> = c
                    .oracles
                    .iter()
                    .map(|o| (o.name.as_str(), o.passed))
                    .collect();
                let mut gained = Vec::new();
                let mut lost = Vec::new();
                for (&name, &c_ok) in &c_oracles {
                    let b_ok = b_oracles.get(name).copied().unwrap_or(false);
                    if c_ok && !b_ok {
                        gained.push(name.to_string());
                    } else if !c_ok && b_ok {
                        lost.push(name.to_string());
                    }
                }
                tasks.push(TaskComparison {
                    id: id.to_string(),
                    kind,
                    base_wall_ms: Some(b.wall_ms),
                    cand_wall_ms: Some(c.wall_ms),
                    base_compile_errors: Some(b.compile_errors),
                    cand_compile_errors: Some(c.compile_errors),
                    base_retries: Some(b.retries),
                    cand_retries: Some(c.retries),
                    gained_oracles: gained,
                    lost_oracles: lost,
                });
            }
            (None, Some(c)) => tasks.push(TaskComparison {
                id: id.to_string(),
                kind: TaskDeltaKind::Added,
                base_wall_ms: None,
                cand_wall_ms: Some(c.wall_ms),
                base_compile_errors: None,
                cand_compile_errors: Some(c.compile_errors),
                base_retries: None,
                cand_retries: Some(c.retries),
                gained_oracles: Vec::new(),
                lost_oracles: Vec::new(),
            }),
            (Some(b), None) => tasks.push(TaskComparison {
                id: id.to_string(),
                kind: TaskDeltaKind::Removed,
                base_wall_ms: Some(b.wall_ms),
                cand_wall_ms: None,
                base_compile_errors: Some(b.compile_errors),
                cand_compile_errors: None,
                base_retries: Some(b.retries),
                cand_retries: None,
                gained_oracles: Vec::new(),
                lost_oracles: Vec::new(),
            }),
            (None, None) => {}
        }
    }

    ComparisonReport {
        baseline_label: baseline.label.clone(),
        candidate_label: candidate.label.clone(),
        baseline_passed: baseline.summary.passed,
        baseline_total: baseline.summary.total,
        candidate_passed: candidate.summary.passed,
        candidate_total: candidate.summary.total,
        baseline_wall_ms: baseline.summary.total_wall_ms,
        candidate_wall_ms: candidate.summary.total_wall_ms,
        baseline_compile_errors: baseline.summary.total_compile_errors,
        candidate_compile_errors: candidate.summary.total_compile_errors,
        baseline_retries: baseline.summary.total_retries,
        candidate_retries: candidate.summary.total_retries,
        baseline_leaks: baseline.summary.total_leaked_daemons
            + baseline.summary.total_leaked_sockets,
        candidate_leaks: candidate.summary.total_leaked_daemons
            + candidate.summary.total_leaked_sockets,
        regressions,
        fixes,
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
            "- **Total wall:** {:.2}s -> {:.2}s ({:+.2}s, {:.2}x)",
            self.baseline_wall_ms as f64 / 1000.0,
            self.candidate_wall_ms as f64 / 1000.0,
            wall_delta_s,
            wall_ratio,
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
                "| `{}` | {} | {} | {} | {} | {} | {} | {} |",
                t.id,
                t.kind.label(),
                bs,
                cs,
                ds,
                ce,
                rt,
                diff,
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
