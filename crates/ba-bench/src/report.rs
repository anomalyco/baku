//! Benchmark metrics, target evaluation, and deterministic ASCII/Markdown/JSON
//! rendering for `ba-bench`.
//!
//! A metric is a measured value with an optional ceiling/floor, set where it is
//! measured. Rendering never includes timestamps or host paths so a run is
//! comparable between hosts.

use serde_json::{Value, json};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Comparison {
    /// Measured must be less than or equal to the target.
    AtMost,
    /// Measured must be greater than or equal to the target.
    AtLeast,
}

impl Comparison {
    pub fn symbol(self) -> &'static str {
        match self {
            Comparison::AtMost => "<=",
            Comparison::AtLeast => ">=",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Unit {
    Ms,
    Us,
    Bytes,
    Count,
    Bool,
}

impl Unit {
    pub fn as_str(self) -> &'static str {
        match self {
            Unit::Ms => "ms",
            Unit::Us => "us",
            Unit::Bytes => "bytes",
            Unit::Count => "count",
            Unit::Bool => "bool",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Status {
    Pass,
    Fail,
    /// Measured, but no target from the rewrite plan.
    Info,
    /// Not measured (missing GPU/scene/feature).
    Skip,
}

impl Status {
    pub fn label(self) -> &'static str {
        match self {
            Status::Pass => "PASS",
            Status::Fail => "FAIL",
            Status::Info => "-",
            Status::Skip => "SKIP",
        }
    }
}

#[derive(Debug, Clone)]
pub struct Metric {
    pub scene: &'static str,
    pub name: &'static str,
    pub value: Option<f64>,
    pub unit: Unit,
    pub target: Option<f64>,
    pub comparison: Comparison,
    pub note: Option<String>,
}

impl Metric {
    pub fn new(scene: &'static str, name: &'static str, value: f64, unit: Unit) -> Self {
        Self {
            scene,
            name,
            value: Some(value),
            unit,
            target: None,
            comparison: Comparison::AtMost,
            note: None,
        }
    }

    pub fn ms(scene: &'static str, name: &'static str, value: f64) -> Self {
        Self::new(scene, name, value, Unit::Ms)
    }

    pub fn us(scene: &'static str, name: &'static str, value: f64) -> Self {
        Self::new(scene, name, value, Unit::Us)
    }

    pub fn bytes(scene: &'static str, name: &'static str, value: f64) -> Self {
        Self::new(scene, name, value, Unit::Bytes)
    }

    pub fn count(scene: &'static str, name: &'static str, value: f64) -> Self {
        Self::new(scene, name, value, Unit::Count)
    }

    pub fn boolean(scene: &'static str, name: &'static str, value: bool) -> Self {
        Self::new(scene, name, if value { 1.0 } else { 0.0 }, Unit::Bool)
    }

    /// Attach a hard ceiling/floor from the rewrite plan.
    pub fn target(mut self, target: f64, comparison: Comparison) -> Self {
        self.target = Some(target);
        self.comparison = comparison;
        self
    }

    pub fn at_most(self, target: f64) -> Self {
        self.target(target, Comparison::AtMost)
    }

    pub fn with_note(mut self, note: impl Into<String>) -> Self {
        self.note = Some(note.into());
        self
    }

    pub fn skipped(scene: &'static str, name: &'static str, note: impl Into<String>) -> Self {
        Self {
            scene,
            name,
            value: None,
            unit: Unit::Count,
            target: None,
            comparison: Comparison::AtMost,
            note: Some(note.into()),
        }
    }

    pub fn status(&self) -> Status {
        let Some(value) = self.value else {
            return Status::Skip;
        };
        let Some(target) = self.target else {
            return Status::Info;
        };
        let ok = match self.comparison {
            Comparison::AtMost => value <= target,
            Comparison::AtLeast => value >= target,
        };
        if ok { Status::Pass } else { Status::Fail }
    }
}

#[derive(Debug, Clone, Default)]
pub struct Report {
    pub blender_version: String,
    pub gpu: Value,
    pub config: Value,
    pub metrics: Vec<Metric>,
    pub notes: Vec<String>,
}

impl Report {
    pub fn add(&mut self, metric: Metric) {
        self.metrics.push(metric);
    }

    pub fn note(&mut self, note: impl Into<String>) {
        self.notes.push(note.into());
    }

    pub fn failures(&self) -> usize {
        self.metrics
            .iter()
            .filter(|m| m.status() == Status::Fail)
            .count()
    }

    pub fn skipped(&self) -> usize {
        self.metrics
            .iter()
            .filter(|m| m.status() == Status::Skip)
            .count()
    }

    /// Deterministic ASCII table used by the terminal output.
    pub fn ascii_table(&self) -> String {
        let mut rows: Vec<[String; 5]> = Vec::with_capacity(self.metrics.len());
        for m in &self.metrics {
            rows.push([
                m.scene.to_string(),
                m.name.to_string(),
                m.value
                    .map(|v| format_value(m.unit, v))
                    .unwrap_or_else(|| "-".to_string()),
                match (m.target, m.comparison) {
                    (Some(t), c) => format!("{} {}", c.symbol(), format_value(m.unit, t)),
                    _ => "-".to_string(),
                },
                m.status().label().to_string(),
            ]);
        }

        let headers = ["scene", "metric", "measured", "target", "status"];
        let mut widths = [0usize; 5];
        for (i, h) in headers.iter().enumerate() {
            widths[i] = h.len();
        }
        for row in &rows {
            for (i, cell) in row.iter().enumerate() {
                widths[i] = widths[i].max(cell.len());
            }
        }

        let mut out = String::new();
        out.push_str(
            format!(
                "{:<w0$}  {:<w1$}  {:<w2$}  {:<w3$}  {:<w4$}",
                headers[0],
                headers[1],
                headers[2],
                headers[3],
                headers[4],
                w0 = widths[0],
                w1 = widths[1],
                w2 = widths[2],
                w3 = widths[3],
                w4 = widths[4],
            )
            .trim_end(),
        );
        out.push('\n');
        out.push_str(&"-".repeat(widths.iter().sum::<usize>() + 8));
        out.push('\n');
        for row in &rows {
            out.push_str(
                format!(
                    "{:<w0$}  {:<w1$}  {:<w2$}  {:<w3$}  {:<w4$}",
                    row[0],
                    row[1],
                    row[2],
                    row[3],
                    row[4],
                    w0 = widths[0],
                    w1 = widths[1],
                    w2 = widths[2],
                    w3 = widths[3],
                    w4 = widths[4],
                )
                .trim_end(),
            );
            out.push('\n');
        }
        if !self.notes.is_empty() {
            out.push('\n');
            for note in &self.notes {
                out.push_str(&format!("* {note}\n"));
            }
        }
        out
    }

    /// Markdown table for pasting into docs or a PR.
    pub fn markdown_table(&self) -> String {
        let mut out = String::from("| Scene | Metric | Measured | Target | Status |\n");
        out.push_str("| --- | --- | --- | ---: | --- |\n");
        for m in &self.metrics {
            out.push_str(&format!(
                "| {} | `{}` | {} | {} | {} |\n",
                m.scene,
                m.name,
                m.value
                    .map(|v| format_value(m.unit, v))
                    .unwrap_or_else(|| "-".to_string()),
                match (m.target, m.comparison) {
                    (Some(t), c) => format!("{} {}", c.symbol(), format_value(m.unit, t)),
                    _ => "-".to_string(),
                },
                m.status().label(),
            ));
        }
        out
    }

    pub fn to_json(&self) -> Value {
        let metrics: Vec<Value> = self
            .metrics
            .iter()
            .map(|m| {
                json!({
                    "scene": m.scene,
                    "metric": m.name,
                    "measured": m.value,
                    "unit": m.unit.as_str(),
                    "target": m.target,
                    "comparison": m.comparison.symbol(),
                    "status": m.status().label().to_ascii_lowercase(),
                    "note": m.note,
                })
            })
            .collect();
        json!({
            "tool": "ba-bench",
            "blender_version": self.blender_version,
            "gpu": self.gpu,
            "config": self.config,
            "metrics": metrics,
            "failures": self.failures(),
            "skipped": self.skipped(),
            "notes": self.notes,
        })
    }
}

pub fn format_value(unit: Unit, v: f64) -> String {
    match unit {
        Unit::Ms => {
            if v < 1.0 {
                format!("{v:.3} ms")
            } else if v < 100.0 {
                format!("{v:.2} ms")
            } else {
                format!("{v:.1} ms")
            }
        }
        Unit::Us => {
            if v < 10.0 {
                format!("{v:.2} us")
            } else {
                format!("{v:.1} us")
            }
        }
        Unit::Bytes => format_bytes(v),
        Unit::Count => format!("{}", v.round() as i64),
        Unit::Bool => {
            if v >= 0.5 {
                "yes".to_string()
            } else {
                "no".to_string()
            }
        }
    }
}

pub fn format_bytes(v: f64) -> String {
    if v >= 1024.0 * 1024.0 {
        format!("{:.2} MB", v / (1024.0 * 1024.0))
    } else if v >= 1024.0 {
        format!("{:.1} KB", v / 1024.0)
    } else {
        format!("{} B", v.round() as i64)
    }
}

pub fn round3(v: f64) -> f64 {
    (v * 1000.0).round() / 1000.0
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample() -> Report {
        let mut report = Report {
            blender_version: "5.3.0".into(),
            gpu: json!({"backend": "VULKAN"}),
            config: json!({"heavy": false}),
            ..Default::default()
        };
        report.add(Metric::ms("init", "init_no_gpu", 159.28).at_most(250.0));
        report.add(Metric::us("toy", "prop_set", 0.43).at_most(1.0));
        report.add(Metric::ms("scene", "preview_full", 1024.0).at_most(1000.0));
        report.add(Metric::bytes("scene", "inspect_bytes", 22_100.0));
        report.add(Metric::skipped("scene", "cycles", "no GPU"));
        report
    }

    #[test]
    fn statuses_follow_targets() {
        let report = sample();
        let statuses: Vec<Status> = report.metrics.iter().map(Metric::status).collect();
        assert_eq!(
            statuses,
            vec![
                Status::Pass,
                Status::Pass,
                Status::Fail,
                Status::Info,
                Status::Skip
            ]
        );
        assert_eq!(report.failures(), 1);
        assert_eq!(report.skipped(), 1);
    }

    #[test]
    fn table_is_aligned_and_deterministic() {
        let report = sample();
        let a = report.ascii_table();
        let b = report.ascii_table();
        assert_eq!(a, b);
        let lines: Vec<&str> = a.lines().collect();
        assert!(lines[0].starts_with("scene"));
        assert!(lines[1].starts_with("---"));
        assert!(a.contains("init_no_gpu"));
        assert!(a.contains("PASS"));
        assert!(a.contains("FAIL"));
        assert!(a.contains("SKIP"));
        for line in &lines[2..7] {
            assert!(line.len() <= lines[0].len());
        }
    }

    #[test]
    fn markdown_table_wraps_metric_names() {
        let report = sample();
        let md = report.markdown_table();
        assert!(md.starts_with("| Scene | Metric |"));
        assert!(md.contains("| init | `init_no_gpu` |"));
        assert!(md.contains("| FAIL |"));
    }

    #[test]
    fn json_report_has_stable_shape() {
        let report = sample();
        let value = report.to_json();
        assert_eq!(value["tool"], "ba-bench");
        assert_eq!(value["blender_version"], "5.3.0");
        assert_eq!(value["failures"], 1);
        assert_eq!(value["skipped"], 1);
        assert_eq!(value["metrics"].as_array().unwrap().len(), 5);
        assert_eq!(value["metrics"][0]["status"], "pass");
        assert_eq!(value["metrics"][2]["status"], "fail");
        assert_eq!(value["metrics"][3]["target"], Value::Null);
        assert_eq!(value["metrics"][4]["status"], "skip");
        assert_eq!(value["metrics"][1]["unit"], "us");
    }

    #[test]
    fn value_formatting_adapts_to_magnitude() {
        assert_eq!(format_value(Unit::Ms, 0.431), "0.431 ms");
        assert_eq!(format_value(Unit::Ms, 19.8), "19.80 ms");
        assert_eq!(format_value(Unit::Ms, 1024.0), "1024.0 ms");
        assert_eq!(format_value(Unit::Us, 0.43), "0.43 us");
        assert_eq!(format_value(Unit::Bytes, 22_100.0), "21.6 KB");
        assert_eq!(format_value(Unit::Count, 122.0), "122");
        assert_eq!(format_value(Unit::Bool, 1.0), "yes");
        assert_eq!(format_value(Unit::Bool, 0.0), "no");
        assert_eq!(round3(1.23456), 1.235);
    }

    #[test]
    fn at_least_comparison_works() {
        let m = Metric::count("x", "frames", 16.0).target(16.0, Comparison::AtLeast);
        assert_eq!(m.status(), Status::Pass);
        let m = Metric::count("x", "frames", 15.0).target(16.0, Comparison::AtLeast);
        assert_eq!(m.status(), Status::Fail);
    }
}
