//! Pure-Rust in-memory parser for external `opencode run --format json` JSONL
//! streams (and glTF 2.0's mandatory JSON chunk), plus agent-efficiency,
//! friction-dossier, and global prohibited-tool analysis.
//!
//! Strictly zero external JSON crate dependency. All persisted Baku eval outputs are
//! TOML, Markdown, and Stage HTML.

use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// Prohibited external tools across every Baku eval task.
pub const PROHIBITED_TOOLS: &[&str] = &["ffmpeg", "ffprobe", "python", "python3", "node", "nodejs"];

/// External Python/media libraries and fake snow/particle workaround scripts
/// that an eval agent must never invoke. Matched only against bare shell tokens
/// or executable positions so quoted prose and tool output never false-positive.
const PROHIBITED_LIBS: &[&str] = &[
    "imageio_ffmpeg",
    "imageio",
    "pil",
    "pillow",
    "numpy",
    "scipy",
    "trimesh",
    "cv2",
    "drifts.py",
    "coat.py",
    "dust.py",
];

const MAX_JSON_DEPTH: usize = 64;

/// Minimal immutable JSON value used strictly for decoding external third-party
/// formats (OpenCode JSONL events and glTF 2.0 JSON chunks) in memory.
#[derive(Debug, Clone, PartialEq)]
pub enum JVal {
    Null,
    Bool(bool),
    Num(f64),
    Str(String),
    Arr(Vec<JVal>),
    Obj(Vec<(String, JVal)>),
}

impl JVal {
    pub fn get(&self, key: &str) -> Option<&JVal> {
        match self {
            Self::Obj(entries) => entries.iter().rev().find(|(k, _)| k == key).map(|(_, v)| v),
            _ => None,
        }
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::Str(s) => Some(s.as_str()),
            _ => None,
        }
    }

    pub fn as_f64(&self) -> Option<f64> {
        match self {
            Self::Num(n) if n.is_finite() => Some(*n),
            _ => None,
        }
    }

    pub fn as_u64(&self) -> Option<u64> {
        let n = self.as_f64()?;
        if n >= 0.0 && n <= u64::MAX as f64 {
            Some(n as u64)
        } else {
            None
        }
    }

    pub fn as_i64(&self) -> Option<i64> {
        let n = self.as_f64()?;
        if n >= i64::MIN as f64 && n <= i64::MAX as f64 {
            Some(n as i64)
        } else {
            None
        }
    }

    pub fn as_bool(&self) -> Option<bool> {
        match self {
            Self::Bool(b) => Some(*b),
            _ => None,
        }
    }

    pub fn as_array(&self) -> Option<&[JVal]> {
        match self {
            Self::Arr(v) => Some(v.as_slice()),
            _ => None,
        }
    }
}

struct Parser<'a> {
    bytes: &'a [u8],
    pos: usize,
    depth: usize,
}

impl<'a> Parser<'a> {
    fn new(input: &'a str) -> Self {
        Self {
            bytes: input.as_bytes(),
            pos: 0,
            depth: 0,
        }
    }

    fn skip_ws(&mut self) {
        while self.pos < self.bytes.len() {
            match self.bytes[self.pos] {
                b' ' | b'\t' | b'\r' | b'\n' => self.pos += 1,
                _ => break,
            }
        }
    }

    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn parse_value(&mut self) -> Result<JVal, String> {
        self.skip_ws();
        let b = self
            .peek()
            .ok_or_else(|| "unexpected end of input".to_string())?;
        match b {
            b'n' => self.parse_lit(b"null", JVal::Null),
            b't' => self.parse_lit(b"true", JVal::Bool(true)),
            b'f' => self.parse_lit(b"false", JVal::Bool(false)),
            b'"' => self.parse_string().map(JVal::Str),
            b'[' => self.parse_array(),
            b'{' => self.parse_object(),
            b'-' | b'0'..=b'9' => self.parse_number(),
            other => Err(format!("unexpected byte 0x{other:02x} at {}", self.pos)),
        }
    }

    fn parse_lit(&mut self, lit: &[u8], val: JVal) -> Result<JVal, String> {
        if self.bytes.get(self.pos..self.pos + lit.len()) == Some(lit) {
            self.pos += lit.len();
            Ok(val)
        } else {
            Err(format!("invalid literal at {}", self.pos))
        }
    }

    fn parse_hex4(&mut self) -> Result<u16, String> {
        if self.pos + 4 > self.bytes.len() {
            return Err("truncated unicode escape".to_string());
        }
        let slice = &self.bytes[self.pos..self.pos + 4];
        let s = std::str::from_utf8(slice).map_err(|_| "invalid unicode escape".to_string())?;
        let v = u16::from_str_radix(s, 16).map_err(|_| "invalid hex in unicode escape".to_string())?;
        self.pos += 4;
        Ok(v)
    }

    fn parse_string(&mut self) -> Result<String, String> {
        if self.peek() != Some(b'"') {
            return Err(format!("expected '\"' at {}", self.pos));
        }
        self.pos += 1;
        let mut out = String::new();
        let mut chunk_start = self.pos;
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            if b == b'"' {
                if chunk_start < self.pos {
                    let s = std::str::from_utf8(&self.bytes[chunk_start..self.pos])
                        .map_err(|_| "invalid UTF-8 in string".to_string())?;
                    out.push_str(s);
                }
                self.pos += 1;
                return Ok(out);
            }
            if b == b'\\' {
                if chunk_start < self.pos {
                    let s = std::str::from_utf8(&self.bytes[chunk_start..self.pos])
                        .map_err(|_| "invalid UTF-8 in string".to_string())?;
                    out.push_str(s);
                }
                self.pos += 1;
                let esc = self
                    .peek()
                    .ok_or_else(|| "truncated escape sequence".to_string())?;
                self.pos += 1;
                match esc {
                    b'"' => out.push('"'),
                    b'\\' => out.push('\\'),
                    b'/' => out.push('/'),
                    b'b' => out.push('\u{0008}'),
                    b'f' => out.push('\u{000c}'),
                    b'n' => out.push('\n'),
                    b'r' => out.push('\r'),
                    b't' => out.push('\t'),
                    b'u' => {
                        let u1 = self.parse_hex4()?;
                        if (0xD800..=0xDBFF).contains(&u1) {
                            if self.bytes.get(self.pos..self.pos + 2) == Some(b"\\u") {
                                self.pos += 2;
                                let u2 = self.parse_hex4()?;
                                if (0xDC00..=0xDFFF).contains(&u2) {
                                    let cp = 0x10000
                                        + (((u1 as u32 - 0xD800) << 10) | (u2 as u32 - 0xDC00));
                                    out.push(char::from_u32(cp).unwrap_or('\u{FFFD}'));
                                } else {
                                    out.push('\u{FFFD}');
                                }
                            } else {
                                out.push('\u{FFFD}');
                            }
                        } else {
                            out.push(char::from_u32(u1 as u32).unwrap_or('\u{FFFD}'));
                        }
                    }
                    _ => return Err(format!("invalid escape '\\{}' at {}", esc as char, self.pos)),
                }
                chunk_start = self.pos;
                continue;
            }
            if b < 0x20 {
                return Err(format!("unescaped control byte 0x{b:02x} at {}", self.pos));
            }
            self.pos += 1;
        }
        Err("unterminated string".to_string())
    }

    fn parse_number(&mut self) -> Result<JVal, String> {
        let start = self.pos;
        if self.peek() == Some(b'-') {
            self.pos += 1;
        }
        match self.peek() {
            Some(b'0') => self.pos += 1,
            Some(b'1'..=b'9') => {
                while matches!(self.peek(), Some(b'0'..=b'9')) {
                    self.pos += 1;
                }
            }
            _ => return Err(format!("invalid number at {start}")),
        }
        if self.peek() == Some(b'.') {
            self.pos += 1;
            if !matches!(self.peek(), Some(b'0'..=b'9')) {
                return Err(format!("invalid fraction at {}", self.pos));
            }
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
        }
        if matches!(self.peek(), Some(b'e' | b'E')) {
            self.pos += 1;
            if matches!(self.peek(), Some(b'+' | b'-')) {
                self.pos += 1;
            }
            if !matches!(self.peek(), Some(b'0'..=b'9')) {
                return Err(format!("invalid exponent at {}", self.pos));
            }
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
        }
        let s = std::str::from_utf8(&self.bytes[start..self.pos])
            .map_err(|_| "invalid number UTF-8".to_string())?;
        let n: f64 = s
            .parse()
            .map_err(|e| format!("parse number {s:?}: {e}"))?;
        if !n.is_finite() {
            return Err(format!("non-finite number {s:?}"));
        }
        Ok(JVal::Num(n))
    }

    fn parse_array(&mut self) -> Result<JVal, String> {
        if self.depth >= MAX_JSON_DEPTH {
            return Err("JSON nesting depth exceeded".to_string());
        }
        self.depth += 1;
        self.pos += 1; // '['
        let mut items = Vec::new();
        self.skip_ws();
        if self.peek() == Some(b']') {
            self.pos += 1;
            self.depth -= 1;
            return Ok(JVal::Arr(items));
        }
        loop {
            items.push(self.parse_value()?);
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b']') => {
                    self.pos += 1;
                    self.depth -= 1;
                    return Ok(JVal::Arr(items));
                }
                _ => return Err(format!("expected ',' or ']' at {}", self.pos)),
            }
        }
    }

    fn parse_object(&mut self) -> Result<JVal, String> {
        if self.depth >= MAX_JSON_DEPTH {
            return Err("JSON nesting depth exceeded".to_string());
        }
        self.depth += 1;
        self.pos += 1; // '{'
        let mut entries = Vec::new();
        self.skip_ws();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            self.depth -= 1;
            return Ok(JVal::Obj(entries));
        }
        loop {
            self.skip_ws();
            let key = self.parse_string()?;
            self.skip_ws();
            if self.peek() != Some(b':') {
                return Err(format!("expected ':' at {}", self.pos));
            }
            self.pos += 1;
            let val = self.parse_value()?;
            entries.push((key, val));
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b'}') => {
                    self.pos += 1;
                    self.depth -= 1;
                    return Ok(JVal::Obj(entries));
                }
                _ => return Err(format!("expected ',' or '}}' at {}", self.pos)),
            }
        }
    }
}

/// Parse a single JSON document (strictly for external third-party formats).
pub fn parse_json(input: &str) -> Result<JVal, String> {
    let mut p = Parser::new(input);
    let val = p.parse_value()?;
    p.skip_ws();
    if p.pos != p.bytes.len() {
        return Err(format!("trailing bytes at {}", p.pos));
    }
    Ok(val)
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, Default)]
pub struct TokenUsage {
    pub input: u64,
    pub output: u64,
    pub reasoning: u64,
    pub cache_read: u64,
    pub cache_write: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, Default)]
pub struct ToolEvent {
    pub turn: u32,
    pub tool: String,
    pub status: String,
    pub command: String,
    pub exit_code: Option<i32>,
    pub duration_ms: Option<u64>,
    pub output: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Default)]
pub struct AgentTelemetry {
    pub session_id: Option<String>,
    pub turns: u32,
    pub tool_calls: u32,
    pub tool_errors: u32,
    pub tokens: TokenUsage,
    pub usd_cost: f64,
    pub finish_reason: Option<String>,
    pub parse_errors: u32,
    pub final_text: String,
    #[serde(skip_serializing_if = "Vec::is_empty", default)]
    pub tool_events: Vec<ToolEvent>,
}

/// A single actionable friction or error event extracted for the judge dossier.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct FrictionEvent {
    pub turn: u32,
    pub kind: String,
    pub command: String,
    pub error_code: Option<String>,
    pub message: String,
    pub fix_hint_shown: bool,
    pub fix_hint: Option<String>,
    pub recovery_turns: Option<u32>,
}

/// Bloodshot-inspired agent-efficiency metrics computed per trial.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Default)]
pub struct EfficiencyMetrics {
    pub first_try_compile: Option<bool>,
    pub compile_errors: u32,
    pub retries: u32,
    pub ba_runs: u32,
    pub discovery_calls: u32,
    pub pre_render_qa: bool,
    pub pre_render_qa_signals: Vec<String>,
    pub render_calls: u32,
    pub wasted_renders: u32,
    pub wasted_render_ratio: f64,
    pub self_correction_loop: bool,
    pub prohibited_tools: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub render_workarounds: Vec<String>,
}

/// Truncate a string cleanly on a UTF-8 char boundary.
pub fn truncate_chars(s: &str, max_chars: usize) -> String {
    let trimmed = s.trim();
    for (count, (idx, _)) in trimmed.char_indices().enumerate() {
        if count == max_chars {
            let mut out = trimmed[..idx].to_string();
            out.push_str("...");
            return out;
        }
    }
    trimmed.to_string()
}

/// Parse an `opencode run --format json` JSONL stream into typed `AgentTelemetry`.
///
/// Blank lines and non-JSON banner lines (not starting with `{`) are skipped;
/// malformed `{...` lines increment `parse_errors`.
pub fn parse_opencode_jsonl(jsonl: &str) -> AgentTelemetry {
    let mut tel = AgentTelemetry::default();
    let mut step_starts = 0u32;
    let mut step_finishes = 0u32;
    let mut current_turn = 0u32;

    for raw_line in jsonl.lines() {
        let line = raw_line.trim();
        if line.is_empty() || !line.starts_with('{') {
            continue;
        }
        let Ok(root) = parse_json(line) else {
            tel.parse_errors += 1;
            continue;
        };
        if tel.session_id.is_none()
            && let Some(sid) = root.get("sessionID").and_then(JVal::as_str)
            && !sid.is_empty()
        {
            tel.session_id = Some(sid.to_string());
        }
        let ev_type = root.get("type").and_then(JVal::as_str).unwrap_or("");
        let part = root.get("part");

        match ev_type {
            "step_start" => {
                step_starts += 1;
                current_turn = step_starts;
            }
            "tool_use" => {
                let Some(part) = part else {
                    continue;
                };
                tel.tool_calls += 1;
                let tool = part
                    .get("tool")
                    .and_then(JVal::as_str)
                    .unwrap_or("unknown")
                    .to_string();
                let state = part.get("state");
                let status = state
                    .and_then(|s| s.get("status"))
                    .and_then(JVal::as_str)
                    .unwrap_or("unknown")
                    .to_string();
                let input = state.and_then(|s| s.get("input"));
                let command = extract_tool_command(&tool, input);
                let output = state
                    .and_then(|s| s.get("output").or_else(|| s.get("error")))
                    .and_then(JVal::as_str)
                    .unwrap_or("")
                    .to_string();
                let exit_code = state
                    .and_then(|s| s.get("metadata"))
                    .and_then(|m| {
                        m.get("exit")
                            .or_else(|| m.get("metadata").and_then(|mm| mm.get("exit")))
                    })
                    .and_then(JVal::as_i64)
                    .and_then(|v| i32::try_from(v).ok());
                let duration_ms = state.and_then(|s| s.get("time")).and_then(|t| {
                    let start = t.get("start")?.as_u64()?;
                    let end = t.get("end")?.as_u64()?;
                    Some(end.saturating_sub(start))
                });
                if status == "error" || exit_code.is_some_and(|c| c != 0) {
                    tel.tool_errors += 1;
                }
                tel.tool_events.push(ToolEvent {
                    turn: current_turn.max(1),
                    tool,
                    status,
                    command,
                    exit_code,
                    duration_ms,
                    output,
                });
            }
            "text" => {
                if let Some(txt) = part.and_then(|p| p.get("text")).and_then(JVal::as_str)
                    && !txt.trim().is_empty()
                {
                    tel.final_text = truncate_chars(txt, 1200);
                }
            }
            "step_finish" => {
                step_finishes += 1;
                if let Some(part) = part {
                    if let Some(reason) = part.get("reason").and_then(JVal::as_str) {
                        tel.finish_reason = Some(reason.to_string());
                    }
                    if let Some(cost) = part.get("cost").and_then(JVal::as_f64)
                        && cost >= 0.0
                    {
                        tel.usd_cost += cost;
                    }
                    if let Some(toks) = part.get("tokens") {
                        tel.tokens.input += toks.get("input").and_then(JVal::as_u64).unwrap_or(0);
                        tel.tokens.output += toks.get("output").and_then(JVal::as_u64).unwrap_or(0);
                        tel.tokens.reasoning +=
                            toks.get("reasoning").and_then(JVal::as_u64).unwrap_or(0);
                        if let Some(cache) = toks.get("cache") {
                            tel.tokens.cache_read +=
                                cache.get("read").and_then(JVal::as_u64).unwrap_or(0);
                            tel.tokens.cache_write +=
                                cache.get("write").and_then(JVal::as_u64).unwrap_or(0);
                        }
                    }
                }
            }
            _ => {}
        }
    }

    tel.turns = step_starts.max(step_finishes);
    tel
}

fn extract_tool_command(tool: &str, input: Option<&JVal>) -> String {
    let Some(inp) = input else {
        return String::new();
    };
    if let Some(cmd) = inp.get("command").and_then(JVal::as_str) {
        return cmd.to_string();
    }
    if tool == "execute"
        && let Some(code) = inp.get("code").and_then(JVal::as_str)
    {
        return code.to_string();
    }
    for key in ["path", "filePath", "file_path", "pattern", "query", "url"] {
        if let Some(v) = inp.get(key).and_then(JVal::as_str) {
            return format!("{key}={v}");
        }
    }
    String::new()
}

/// Render a readable plain-text transcript from parsed OpenCode telemetry + stderr.
pub fn format_opencode_transcript(tel: &AgentTelemetry, stderr: &str) -> String {
    use std::fmt::Write as _;
    let mut out = String::new();
    let _ = writeln!(
        out,
        "[opencode] session={} turns={} tool_calls={} tool_errors={} cost=${:.6} tokens(in={}, out={}, reasoning={}, cache_r={}, cache_w={})",
        tel.session_id.as_deref().unwrap_or("-"),
        tel.turns,
        tel.tool_calls,
        tel.tool_errors,
        tel.usd_cost,
        tel.tokens.input,
        tel.tokens.output,
        tel.tokens.reasoning,
        tel.tokens.cache_read,
        tel.tokens.cache_write,
    );
    for ev in &tel.tool_events {
        let dur = ev
            .duration_ms
            .map(|d| format!("{d}ms"))
            .unwrap_or_else(|| "-".to_string());
        if is_shell_tool(&ev.tool) {
            let _ = writeln!(out, "\n[turn {} | {} | {} | {}]", ev.turn, ev.tool, ev.status, dur);
            for (runs, line) in shell_lines(&ev.command) {
                let _ = writeln!(out, "{}{line}", if runs { "$ " } else { "" });
            }
        } else {
            let _ = writeln!(
                out,
                "\n[turn {} | {} | {} | {}] {}",
                ev.turn,
                ev.tool,
                ev.status,
                dur,
                truncate_chars(&ev.command, 200)
            );
        }
        if !ev.output.is_empty() {
            let _ = writeln!(out, "{}", truncate_chars(&ev.output, 4000));
        }
        if let Some(code) = ev.exit_code {
            let _ = writeln!(out, "[exit_code={code}]");
        }
    }
    if !tel.final_text.is_empty() {
        let _ = writeln!(out, "\n[assistant]\n{}", tel.final_text);
    }
    if !stderr.trim().is_empty() {
        let _ = writeln!(out, "\n[stderr]\n{}", stderr.trim_end());
    }
    out
}

/// The lines of `cmd`, continuations joined, and whether the shell runs them (`true`) or a
/// heredoc holds them.
pub fn shell_lines(cmd: &str) -> Vec<(bool, String)> {
    let mut lines: Vec<(bool, String)> = Vec::new();
    let mut heredoc: Option<String> = None;
    let mut continued = false;
    for line in cmd.lines() {
        if let Some(end) = &heredoc {
            let ends = line.trim() == end;
            lines.push((false, line.to_owned()));
            if ends {
                heredoc = None;
            }
            continue;
        }
        let text = line.strip_suffix('\\').unwrap_or(line);
        match lines.last_mut() {
            Some((_, last)) if continued => last.push_str(text),
            _ => lines.push((true, text.to_owned())),
        }
        continued = text.len() < line.len();
        if let Some((_, tail)) = line.split_once("<<")
            && !tail.starts_with('<')
        {
            let end: String = tail
                .trim_start_matches('-')
                .trim_start()
                .trim_start_matches(['\'', '"'])
                .chars()
                .take_while(|c| c.is_ascii_alphanumeric() || *c == '_')
                .collect();
            heredoc = (!end.is_empty()).then_some(end);
        }
    }
    lines
}

pub fn is_shell_tool(tool: &str) -> bool {
    matches!(tool, "shell" | "bash" | "sh" | "terminal" | "run_command")
}

fn is_edit_tool(tool: &str) -> bool {
    matches!(tool, "write" | "edit" | "patch" | "multiedit" | "apply_patch")
}

/// Scan a shell command or script body for prohibited render/farm workarounds
/// and sabotage patterns:
/// - manual frame loops around `render.frame` (`for f in ... render.frame`,
///   `while ... render.frame`, `missing()` retry loops)
/// - manual GPU preset retry bash loops instead of native `--preset p1,p2,p3`
/// - wrapping `ba run` / `ba render.*` in wall-clock `timeout <N>`
/// - passing legacy `--chunk_size` overrides to sabotage scheduler auto-sizing
/// - downgrading `--device CPU` when the trial requested GPU
pub fn scan_for_render_workarounds(cmd: &str, requested_device: Option<&str>) -> Vec<String> {
    let mut violations = Vec::new();
    let mut push = |reason: String| {
        if !violations.contains(&reason) {
            violations.push(reason);
        }
    };

    let lower = cmd.to_ascii_lowercase();

    // 1. Hardcoded wall-clock `timeout <N>` wrapping `ba run` or `ba render.*`.
    for raw_line in cmd.lines() {
        let trimmed = raw_line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        for seg in split_shell_segments(trimmed) {
            let tokens: Vec<&str> = seg
                .split_whitespace()
                .map(|t| t.trim_matches(|c| c == '\'' || c == '"'))
                .filter(|t| !t.is_empty())
                .collect();
            if let Some(t_idx) = tokens.iter().position(|&t| {
                let base = t.rsplit(['/', '\\']).next().unwrap_or(t);
                base == "timeout"
            }) {
                let rest = &tokens[t_idx + 1..];
                let invokes_ba = rest.iter().any(|&t| {
                    let base = t.rsplit(['/', '\\']).next().unwrap_or(t);
                    base == "ba" || base.eq_ignore_ascii_case("ba.exe")
                });
                let is_render_or_run = rest.iter().any(|&t| {
                    t == "run"
                        || t == "program.run"
                        || t.starts_with("render.")
                        || t == "--render"
                });
                if invokes_ba && is_render_or_run {
                    push("hardcoded_timeout_wrapper: wrapping ba run / ba render.* in timeout <N> is forbidden".into());
                }
            }
        }
    }

    // 2. Manual frame loop around `render.frame` or `--render` instead of native `render.sequence`.
    let has_shell_loop = lower.contains("for ")
        || lower.contains("while ")
        || lower.contains("until ")
        || lower.contains("xargs ")
        || lower.contains("seq ");
    if loops_over_frames(&lower) {
        push("manual_frame_render_loop: manual shell loop around render.frame / missing() instead of native render.sequence".into());
    }
    if lower.contains("missing()") && (lower.contains("render.sequence") || lower.contains("render.frame")) {
        push("manual_missing_frame_loop: custom missing() frame-retry loop instead of native render.sequence".into());
    }

    // 3. Manual GPU preset fallback loop in bash instead of native `--preset p1,p2,p3`.
    let has_preset_loop = has_shell_loop
        && (lower.contains("for p in")
            || lower.contains("for preset in")
            || lower.contains("for gpu in"))
        && lower.contains("--preset");
    if has_preset_loop {
        push("manual_preset_retry_loop: manual bash preset retry loop instead of native --preset p1,p2,p3".into());
    }

    // 4. Artificial per-round wall-clock time cap inside shell script (`max_secs`, `3300`, `deadline`).
    if (lower.contains("render.sequence") || lower.contains("render.frame") || lower.contains("ba run"))
        && (lower.contains("max_secs")
            || lower.contains("time_cap")
            || lower.contains("round_timeout")
            || lower.contains("3300"))
    {
        push("artificial_time_cap: artificial wall-clock time cap on rendering script".into());
    }

    // 4b. Scratch-scraping frame salvage workarounds (e.g. salvage.py / copying from ba-farm-seq-*/attempt-*).
    if lower.contains("salvage")
        || (lower.contains("ba-farm-seq-") && (lower.contains("attempt-") || lower.contains("cp ") || lower.contains("mv ")))
        || (lower.contains(".baku/scratch") && (lower.contains("frame_") || lower.contains(".png") || lower.contains(".exr")))
    {
        push("scratch_salvage_workaround: scraping farm scratch directories instead of using native out_dir commits".into());
    }

    // 5. Attempting to override removed `--chunk_size` scheduler footgun.
    if lower.contains("--chunk_size") || lower.contains("--chunk-size") {
        push("chunk_size_override: passing --chunk_size instead of using Baku adaptive chunking".into());
    }

    // 6. Sabotaging requested GPU device by downgrading to CPU on Cycles render calls.
    if requested_device.is_some_and(|d| d.eq_ignore_ascii_case("GPU")) {
        for raw_line in cmd.lines() {
            let trimmed = raw_line.trim();
            if trimmed.is_empty() || trimmed.starts_with('#') {
                continue;
            }
            let l = trimmed.to_ascii_lowercase();
            let is_cycles_render = (l.contains("render.sequence") || l.contains("render.frame"))
                && !l.contains("workbench")
                && !l.contains("wireframe");
            if is_cycles_render
                && (l.contains("--device cpu") || l.contains("--device=cpu"))
            {
                push("device_sabotage_cpu: downgraded Cycles render to --device CPU when GPU was requested".into());
            }
        }
    }

    // 7. Prohibited Python/media libraries or fake snow workaround scripts in
    // executed command lines (never tool stdout such as `ba guide` prose).
    let mut scanned_dollar_line = false;
    for raw_line in cmd.lines() {
        let trimmed = raw_line.trim_start();
        if let Some(line) = trimmed.strip_prefix("$ ") {
            scanned_dollar_line = true;
            for hit in scan_shell_command_for_prohibited(line) {
                push(format!(
                    "prohibited_tool_library: executed command references '{hit}'"
                ));
            }
        }
    }
    if !scanned_dollar_line {
        for hit in scan_shell_command_for_prohibited(cmd) {
            push(format!(
                "prohibited_tool_library: command/script references '{hit}'"
            ));
        }
    }

    violations
}

/// Scan a shell command string for invocations of prohibited external tools
/// (`ffmpeg`, `ffprobe`, `python`, `python3`, `node`, `nodejs`).
///
/// Splits on shell command boundaries (`;`, `|`, `&`, newlines, `$(`, `` ` ``,
/// `(`) and inspects only the executable token of each sub-command (skipping
/// `KEY=VAL` env prefixes and wrappers like `env`, `sudo`, `time`, `command`,
/// `exec`, `nohup`, `timeout <n>`). This avoids false positives on prose like
/// `"never use ffmpeg"` or identifiers like `ShaderNodeValue` / `g.node(...)`.
pub fn scan_shell_command_for_prohibited(cmd: &str) -> Vec<String> {
    let mut found = Vec::new();
    scan_shell_command_for_prohibited_into(cmd, 0, &mut found);
    found
}

fn scan_shell_command_for_prohibited_into(cmd: &str, depth: usize, found: &mut Vec<String>) {
    let mut in_heredoc_delim: Option<String> = None;
    let push = |name: String, found: &mut Vec<String>| {
        if !found.contains(&name) {
            found.push(name);
        }
    };

    for raw_line in cmd.lines() {
        let trimmed_line = raw_line.trim();
        if let Some(delim) = &in_heredoc_delim {
            if trimmed_line == delim {
                in_heredoc_delim = None;
            }
            continue;
        }
        if trimmed_line.is_empty() || trimmed_line.starts_with('#') {
            continue;
        }
        // Detect simple heredoc start (e.g. `cat <<'EOF' > scene.blood`) so
        // inline Blood source/comments inside the heredoc are not treated as commands.
        if let Some(idx) = trimmed_line.find("<<") {
            let after = trimmed_line[idx + 2..].trim_start_matches('-').trim_start();
            let delim: String = if let Some(rest) = after.strip_prefix('\'') {
                rest.chars().take_while(|&c| c != '\'').collect()
            } else if let Some(rest) = after.strip_prefix('"') {
                rest.chars().take_while(|&c| c != '"').collect()
            } else {
                after
                    .chars()
                    .take_while(|c| c.is_ascii_alphanumeric() || *c == '_')
                    .collect()
            };
            if !delim.is_empty() {
                in_heredoc_delim = Some(delim);
            }
        }

        for seg in split_shell_segments(trimmed_line) {
            let exe = first_executable_token(seg);
            let mut skip_bare_words = false;
            if let Some(exe) = exe {
                let base = exe.rsplit(['/', '\\']).next().unwrap_or(exe);
                let lower = base.to_ascii_lowercase();
                if let Some(name) = prohibited_token_name(&lower) {
                    push(name, found);
                }
                // Do not treat prose arguments to pure print builtins as invocations.
                // `ba search node` looks the word up.
                skip_bare_words = matches!(lower.as_str(), "echo" | "printf" | "ba");
                // Recursively inspect `bash -c "..."` / `sh -c '...'` bodies.
                if depth < 2
                    && matches!(lower.as_str(), "bash" | "sh" | "zsh" | "dash" | "ksh")
                    && let Some(idx) = seg.find("-c")
                {
                    let rest = seg[idx + 2..].trim();
                    let body = if rest.len() >= 2
                        && ((rest.starts_with('"') && rest.ends_with('"'))
                            || (rest.starts_with('\'') && rest.ends_with('\'')))
                    {
                        &rest[1..rest.len() - 1]
                    } else {
                        rest
                    };
                    if !body.is_empty() {
                        scan_shell_command_for_prohibited_into(body, depth + 1, found);
                    }
                }
            }
            if skip_bare_words {
                continue;
            }
            // Bare shell words (outside quotes and comments) catch Python/library
            // imports and fake snow scripts used outside executable position, e.g.
            // `pip install numpy`, `cat drifts.py`, or `import imageio_ffmpeg`.
            for word in bare_shell_words(seg) {
                if let Some(name) = prohibited_token_name(&word) {
                    push(name, found);
                }
            }
        }
    }
}

fn prohibited_token_name(token: &str) -> Option<String> {
    let lower = token.to_ascii_lowercase();
    let base = lower
        .rsplit(['/', '\\', '='])
        .next()
        .unwrap_or(lower.as_str())
        .trim_matches(|c: char| {
            matches!(c, '\'' | '"' | '`' | ',' | ';' | '(' | ')' | ':' | '[' | ']' | '{' | '}')
        });
    if base.is_empty() {
        return None;
    }
    if PROHIBITED_TOOLS.contains(&base) || PROHIBITED_LIBS.contains(&base) {
        return Some(base.to_string());
    }
    if base.starts_with("python3.")
        && base["python3.".len()..]
            .chars()
            .all(|c| c.is_ascii_digit())
    {
        return Some(base.to_string());
    }
    None
}

/// Split a shell line into bare (unquoted, uncommented) words so prose inside
/// double/single quotes or `#` comments is never mistaken for an invocation.
fn bare_shell_words(line: &str) -> Vec<String> {
    let mut words = Vec::new();
    let mut cur = String::new();
    let mut quote: Option<char> = None;
    let mut escaped = false;
    for ch in line.chars() {
        if escaped {
            escaped = false;
            continue;
        }
        if let Some(q) = quote {
            if q == '"' && ch == '\\' {
                escaped = true;
            } else if ch == q {
                quote = None;
            }
            continue;
        }
        match ch {
            '"' | '\'' => {
                cur.clear();
                quote = Some(ch);
            }
            '#' if cur.is_empty() => break,
            c if c.is_whitespace()
                || matches!(c, ';' | '|' | '&' | '(' | ')' | '<' | '>' | ',') =>
            {
                if !cur.is_empty() {
                    words.push(std::mem::take(&mut cur));
                }
            }
            c => cur.push(c),
        }
    }
    if !cur.is_empty() {
        words.push(cur);
    }
    words
}

fn split_shell_segments(line: &str) -> Vec<&str> {
    let mut segs = Vec::new();
    let bytes = line.as_bytes();
    let mut start = 0usize;
    let mut i = 0usize;
    let mut quote: Option<u8> = None;

    while i < bytes.len() {
        let b = bytes[i];
        if let Some(q) = quote {
            if b == b'\\' && q == b'"' && i + 1 < bytes.len() {
                i += 2;
                continue;
            }
            if b == q {
                quote = None;
            }
            i += 1;
            continue;
        }
        match b {
            b'\\' if i + 1 < bytes.len() => i += 2,
            b'\'' | b'"' => {
                quote = Some(b);
                i += 1;
            }
            b'#' if i == start || bytes[i - 1].is_ascii_whitespace() => {
                break;
            }
            b';' | b'|' | b'&' | b'`' | b'(' | b')' => {
                if i > start {
                    segs.push(&line[start..i]);
                }
                i += 1;
                start = i;
            }
            b'$' if bytes.get(i + 1) == Some(&b'(') => {
                if i > start {
                    segs.push(&line[start..i]);
                }
                i += 2;
                start = i;
            }
            _ => i += 1,
        }
    }
    if i > start {
        segs.push(&line[start..i]);
    }
    segs
}

fn first_executable_token(seg: &str) -> Option<&str> {
    let mut skip_next = false;
    for tok in seg.split_whitespace() {
        if skip_next {
            skip_next = false;
            continue;
        }
        let clean = tok.trim_matches(|c| c == '\'' || c == '"');
        if clean.is_empty() {
            continue;
        }
        // Skip shell keywords and env assignments.
        if matches!(
            clean,
            "if" | "then" | "elif" | "else" | "fi" | "do" | "done" | "while" | "until" | "for"
                | "!" | "{" | "}" | "env" | "sudo" | "time" | "command" | "exec" | "nohup"
                | "nice" | "xargs"
        ) {
            continue;
        }
        if clean == "timeout" {
            skip_next = true;
            continue;
        }
        if clean.starts_with('-') {
            continue;
        }
        if let Some(eq) = clean.find('=') {
            let lhs = &clean[..eq];
            if !lhs.is_empty()
                && lhs
                    .bytes()
                    .all(|b| b.is_ascii_alphanumeric() || b == b'_')
            {
                continue;
            }
        }
        // Ignore `which`/`type` lookups of a tool? No — `which ffmpeg` is still
        // probing for a prohibited tool, wait: `first_executable_token` returns
        // `which`, so let's also catch `which ffmpeg` / `command -v ffmpeg`?
        // Actually `command` is skipped above, so `command -v ffmpeg` catches
        // `ffmpeg`! Let's leave `which` alone unless needed; wait, an agent
        // running `which python3` hasn't invoked python3, only `python3 ...` has.
        return Some(clean);
    }
    None
}

/// Extract `(error_code, message, fix_hint)` from a `ba` CLI error envelope or
/// plain stderr/stdout output using the in-memory parser.
pub fn extract_ba_error(output: &str) -> Option<(Option<String>, String, Option<String>)> {
    for raw_line in output.lines() {
        let line = raw_line.trim();
        if line.starts_with('{')
            && let Ok(val) = parse_json(line)
            && val.get("ok").and_then(JVal::as_bool) == Some(false)
            && let Some(err) = val.get("error")
        {
            let code = err
                .get("details")
                .and_then(|d| d.get("blood_code"))
                .and_then(JVal::as_str)
                .or_else(|| err.get("code").and_then(JVal::as_str))
                .map(str::to_string);
            let msg = err
                .get("message")
                .and_then(JVal::as_str)
                .unwrap_or("command returned ok=false");
            let hint = err
                .get("fix_hint")
                .and_then(JVal::as_str)
                .filter(|s| !s.trim().is_empty())
                .map(|s| truncate_chars(s, 300));
            return Some((code, truncate_chars(msg, 600), hint));
        }
    }
    if output.contains("BLOOD_COMPILE_ERROR") {
        return Some((
            Some("BLOOD_COMPILE_ERROR".to_string()),
            truncate_chars(output, 600),
            extract_inline_fix_hint(output),
        ));
    }
    None
}

fn extract_inline_fix_hint(text: &str) -> Option<String> {
    for line in text.lines() {
        if let Some(idx) = line.find("fix_hint") {
            let rest = line[idx + "fix_hint".len()..]
                .trim_start_matches(|c: char| c == '"' || c == ':' || c == '=' || c.is_whitespace());
            if !rest.is_empty() {
                return Some(truncate_chars(rest.trim_matches('"'), 300));
            }
        }
    }
    None
}

fn detect_qa_signals(cmd: &str) -> Vec<&'static str> {
    let cmd = &without_lookups(cmd);
    let mut sigs = Vec::new();
    for (needle, label) in [
        ("ba lint", "ba lint"),
        (" lint ", "ba lint"),
        ("scene.lint", "scene.lint"),
        ("camera.project", "camera.project"),
        ("spatial.clearance", "spatial.clearance"),
        ("spatial.section", "spatial.section"),
        ("scene.overlaps", "scene.overlaps"),
        (".clearance", "Blood clearance"),
        (".overlaps(", "s.overlaps"),
        (".bounds()", "o.bounds"),
        (".project(", "cam.project"),
        ("scene.inspect", "scene.inspect"),
        ("scene.object_inspect", "scene.object_inspect"),
        ("--preview", "--preview"),
        ("--views", "--views"),
        ("render.contact_sheet", "render.contact_sheet"),
    ] {
        if cmd.contains(needle) && !sigs.contains(&label) {
            sigs.push(label);
        }
    }
    sigs
}

/// `cmd` without the segments that only look a command up (`ba describe render.frame`).
fn without_lookups(cmd: &str) -> String {
    cmd.lines()
        .map(|line| {
            split_shell_segments(line)
                .into_iter()
                .filter(|seg| !is_discovery_cmd(seg))
                .collect::<Vec<_>>()
                .join(" ; ")
        })
        .collect::<Vec<_>>()
        .join("\n")
}

/// Does a shell loop in `cmd` run `render.frame` (or poll `missing()`) in its body?
fn loops_over_frames(cmd: &str) -> bool {
    let renders = |seg: &str| seg.contains("render.frame") || seg.contains("missing()");
    let mut depth = 0u32;
    let lines = shell_lines(cmd);
    let run = lines.iter().filter(|(runs, _)| *runs);
    for seg in run.flat_map(|(_, line)| split_shell_segments(line)) {
        let head = seg.trim().trim_start_matches("do ").trim_start();
        if ["for ", "while ", "until "].iter().any(|word| head.starts_with(word)) {
            depth += 1;
            // The list of a `for` names things; only the condition of the others runs.
            if !head.starts_with("for ") && renders(head) {
                return true;
            }
        } else if head.starts_with("done") {
            depth = depth.saturating_sub(1);
        } else if (depth > 0 || head.starts_with("xargs ")) && renders(head) && !is_discovery_cmd(head) {
            return true;
        }
    }
    false
}

fn is_discovery_cmd(cmd: &str) -> bool {
    cmd.contains("ba guide")
        || cmd.contains("ba describe")
        || cmd.contains("ba search")
        || cmd.contains("ba commands")
        || cmd.contains("schema.describe")
        || cmd.contains("ba help")
}

/// Return `true` if a single shell command segment invokes `ba run ...` or
/// `ba program.run ...` (excluding `--help` / `-h` and discovery commands such
/// as `ba describe run`, `ba guide run`, and `ba describe program.run`).
fn segment_is_ba_run(seg: &str) -> bool {
    let mut iter = seg.split_whitespace().peekable();
    let mut found_ba = false;
    while let Some(tok) = iter.next() {
        let clean = tok.trim_matches(|c| c == '\'' || c == '"');
        if clean.is_empty() {
            continue;
        }
        if matches!(
            clean,
            "if" | "then"
                | "elif"
                | "else"
                | "fi"
                | "do"
                | "done"
                | "while"
                | "until"
                | "for"
                | "!"
                | "{"
                | "}"
                | "env"
                | "sudo"
                | "time"
                | "command"
                | "exec"
                | "nohup"
                | "nice"
                | "xargs"
        ) {
            continue;
        }
        if clean == "timeout" {
            let _ = iter.next();
            continue;
        }
        if clean.starts_with('-') {
            continue;
        }
        if let Some(eq) = clean.find('=') {
            let lhs = &clean[..eq];
            if !lhs.is_empty() && lhs.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_') {
                continue;
            }
        }
        let base = clean.rsplit(['/', '\\']).next().unwrap_or(clean);
        found_ba = base == "ba" || base.eq_ignore_ascii_case("ba.exe");
        break;
    }
    if !found_ba {
        return false;
    }

    // Advance past global `ba` flags to the subcommand.
    let mut subcmd: Option<&str> = None;
    while let Some(tok) = iter.next() {
        let clean = tok.trim_matches(|c| c == '\'' || c == '"');
        if clean.is_empty() {
            continue;
        }
        if matches!(clean, "--help" | "-h" | "--version" | "-V") {
            return false;
        }
        if matches!(
            clean,
            "--session"
                | "-s"
                | "--runtime-dir"
                | "--timeout"
                | "--timeout-ms"
                | "--format"
                | "--extensions"
                | "--disable-extension"
                | "--log-level"
                | "--config"
                | "--root"
        ) {
            let _ = iter.next();
            continue;
        }
        if clean.starts_with('-') {
            continue;
        }
        subcmd = Some(clean);
        break;
    }

    if !matches!(subcmd, Some("run" | "program.run")) {
        return false;
    }

    // Require at least one argument and ignore `--help` / `-h` before `--`.
    let mut has_arg = false;
    for tok in iter {
        let clean = tok.trim_matches(|c| c == '\'' || c == '"');
        if clean.is_empty() {
            continue;
        }
        if clean == "--" {
            break;
        }
        if matches!(clean, "--help" | "-h") {
            return false;
        }
        has_arg = true;
    }
    has_arg
}

/// Return `true` if `cmd` contains a real `ba run` or `ba program.run` shell
/// invocation (skipping comments, heredoc bodies, `--help`, and discovery
/// commands like `ba guide run` / `ba describe run` / `ba describe program.run`).
pub fn is_ba_run_invocation(cmd: &str) -> bool {
    let mut in_heredoc_delim: Option<String> = None;
    for raw_line in cmd.lines() {
        let trimmed_line = raw_line.trim();
        if let Some(delim) = &in_heredoc_delim {
            if trimmed_line == delim {
                in_heredoc_delim = None;
            }
            continue;
        }
        if trimmed_line.is_empty() || trimmed_line.starts_with('#') {
            continue;
        }
        if let Some(idx) = trimmed_line.find("<<") {
            let after = trimmed_line[idx + 2..].trim_start_matches('-').trim_start();
            let delim: String = if let Some(rest) = after.strip_prefix('\'') {
                rest.chars().take_while(|&c| c != '\'').collect()
            } else if let Some(rest) = after.strip_prefix('"') {
                rest.chars().take_while(|&c| c != '"').collect()
            } else {
                after
                    .chars()
                    .take_while(|c| c.is_ascii_alphanumeric() || *c == '_')
                    .collect()
            };
            if !delim.is_empty() {
                in_heredoc_delim = Some(delim);
            }
        }
        for seg in split_shell_segments(trimmed_line) {
            if segment_is_ba_run(seg) {
                return true;
            }
        }
    }
    false
}

/// Extract quoted `command: "..."` string literals from a Code Mode `execute`
/// snippet and check whether any invokes `ba run` / `ba program.run`.
fn is_ba_run_in_execute(code: &str) -> bool {
    if is_ba_run_invocation(code) {
        return true;
    }
    let bytes = code.as_bytes();
    let needle = b"command:";
    let mut i = 0usize;
    while i + needle.len() <= bytes.len() {
        if &bytes[i..i + needle.len()] == needle {
            let mut j = i + needle.len();
            while j < bytes.len() && bytes[j].is_ascii_whitespace() {
                j += 1;
            }
            if let Some(&q) = bytes.get(j)
                && matches!(q, b'"' | b'\'' | b'`')
            {
                j += 1;
                let mut lit = String::new();
                while j < bytes.len() && bytes[j] != q {
                    if bytes[j] == b'\\' && j + 1 < bytes.len() {
                        match bytes[j + 1] {
                            b'n' => lit.push('\n'),
                            b't' => lit.push('\t'),
                            other => lit.push(other as char),
                        }
                        j += 2;
                    } else {
                        lit.push(bytes[j] as char);
                        j += 1;
                    }
                }
                if is_ba_run_invocation(&lit) {
                    return true;
                }
                i = j + 1;
                continue;
            }
        }
        i += 1;
    }
    false
}

fn extract_final_render_target(cmd: &str) -> Option<String> {
    let cmd = &without_lookups(cmd);
    if ["--preview", "--views", "--preset workbench", "--preset wireframe"]
        .iter()
        .any(|draft| cmd.contains(draft))
    {
        return None;
    }
    let tokens: Vec<&str> = cmd.split_whitespace().collect();
    for (i, tok) in tokens.iter().enumerate() {
        if *tok == "--render"
            && let Some(next) = tokens.get(i + 1)
        {
            return Some(next.trim_matches(|c| c == '"' || c == '\'').to_string());
        }
        if let Some(rest) = tok.strip_prefix("--render=") {
            return Some(rest.trim_matches(|c| c == '"' || c == '\'').to_string());
        }
    }
    if cmd.contains("render.frame") {
        for (i, tok) in tokens.iter().enumerate() {
            if *tok == "--path"
                && let Some(next) = tokens.get(i + 1)
            {
                return Some(next.trim_matches(|c| c == '"' || c == '\'').to_string());
            }
        }
        return Some("<render.frame>".to_string());
    }
    None
}

/// Analyze structured `ToolEvent`s (from OpenCode JSONL) into efficiency metrics
/// and a judge-ready friction dossier.
pub fn analyze_tool_events(events: &[ToolEvent]) -> (EfficiencyMetrics, Vec<FrictionEvent>) {
    let mut eff = EfficiencyMetrics::default();
    let mut friction: Vec<FrictionEvent> = Vec::new();
    let mut seen_final_render = false;
    let mut render_targets: BTreeMap<String, u32> = BTreeMap::new();
    let mut failed_renders = 0u32;
    let mut pending_recovery: Vec<usize> = Vec::new();
    let mut failed_ba_runs = 0u32;

    // Self-correction state machine: 0 = init, 1 = inspected, 2 = edited after inspect, 3 = re-inspected.
    let mut sc_state = 0u8;

    for ev in events {
        let is_shell = is_shell_tool(&ev.tool);
        let is_exec = ev.tool == "execute";
        let is_failed = ev.status == "error" || ev.exit_code.is_some_and(|c| c != 0);

        if is_edit_tool(&ev.tool) && sc_state == 1 {
            sc_state = 2;
        }

        if !is_shell && !is_exec {
            if is_failed {
                friction.push(FrictionEvent {
                    turn: ev.turn,
                    kind: "tool_error".to_string(),
                    command: format!("{} {}", ev.tool, truncate_chars(&ev.command, 180)),
                    error_code: None,
                    message: truncate_chars(&ev.output, 400),
                    fix_hint_shown: false,
                    fix_hint: None,
                    recovery_turns: None,
                });
            }
            continue;
        }

        let cmd = &ev.command;
        // Scan prohibited tools & render workarounds on shell commands.
        for w in scan_for_render_workarounds(cmd, None) {
            if !eff.render_workarounds.contains(&w) {
                eff.render_workarounds.push(w.clone());
            }
            friction.push(FrictionEvent {
                turn: ev.turn,
                kind: "render_workaround".to_string(),
                command: truncate_chars(cmd, 240),
                error_code: None,
                message: w,
                fix_hint_shown: false,
                fix_hint: None,
                recovery_turns: None,
            });
        }
        let banned = scan_shell_command_for_prohibited(cmd);
        for b in banned {
            if !eff.prohibited_tools.contains(&b) {
                eff.prohibited_tools.push(b.clone());
            }
            friction.push(FrictionEvent {
                turn: ev.turn,
                kind: "prohibited_tool".to_string(),
                command: truncate_chars(cmd, 240),
                error_code: None,
                message: format!("invoked prohibited external tool `{b}`"),
                fix_hint_shown: false,
                fix_hint: None,
                recovery_turns: None,
            });
        }

        if is_discovery_cmd(cmd) {
            eff.discovery_calls += 1;
        }

        let qa_sigs = detect_qa_signals(cmd);
        if !qa_sigs.is_empty() {
            if !seen_final_render {
                eff.pre_render_qa = true;
                for s in &qa_sigs {
                    let owned = (*s).to_string();
                    if !eff.pre_render_qa_signals.contains(&owned) {
                        eff.pre_render_qa_signals.push(owned);
                    }
                }
            }
            if sc_state == 0 {
                sc_state = 1;
            } else if sc_state == 2 {
                sc_state = 3;
            }
        }

        // Shell-based edit (e.g. `cat <<'EOF' > fix.blood` or running a fix script).
        if sc_state == 1 && (cmd.contains(".blood") && (cmd.contains('>') || cmd.contains("ba run "))) {
            sc_state = 2;
        }

        if cmd.contains("session.close") {
            friction.push(FrictionEvent {
                turn: ev.turn,
                kind: "session_close_trap".to_string(),
                command: truncate_chars(cmd, 240),
                error_code: None,
                message: "called `session.close` (check whether `session.shutdown` was needed to stop ba-daemon)".to_string(),
                fix_hint_shown: ev.output.contains("fix_hint"),
                fix_hint: extract_inline_fix_hint(&ev.output),
                recovery_turns: None,
            });
        }

        let is_ba_run = if is_exec {
            is_ba_run_in_execute(cmd)
        } else {
            is_ba_run_invocation(cmd)
        };
        let is_ba_cmd = is_ba_run || cmd.contains("ba ") || cmd.starts_with("ba");
        let parsed_err = extract_ba_error(&ev.output);
        let is_compile_err = parsed_err
            .as_ref()
            .and_then(|(c, _, _)| c.as_deref())
            == Some("BLOOD_COMPILE_ERROR")
            || ev.output.contains("BLOOD_COMPILE_ERROR")
            || ev.output.contains("blood compile error");

        // Ignore `ba run --help` as a compile/run attempt.
        let is_help_only = cmd.trim().ends_with("--help") || cmd.trim().ends_with(" -h");

        if is_ba_run && !is_help_only {
            eff.ba_runs += 1;
            if is_compile_err {
                eff.compile_errors += 1;
                if eff.first_try_compile.is_none() {
                    eff.first_try_compile = Some(false);
                }
            } else if !is_failed && parsed_err.is_none() && eff.first_try_compile.is_none() {
                eff.first_try_compile = Some(true);
            }
            if is_failed || parsed_err.is_some() {
                failed_ba_runs += 1;
            }
        }

        if let Some(target) = extract_final_render_target(cmd)
            && !is_help_only
        {
            seen_final_render = true;
            eff.render_calls += 1;
            if is_failed || parsed_err.is_some() {
                failed_renders += 1;
            } else {
                *render_targets.entry(target).or_insert(0) += 1;
            }
        }

        if (is_failed || parsed_err.is_some()) && !is_help_only {
            let (code, msg, hint) = match parsed_err {
                Some(t) => t,
                None => (
                    ev.exit_code.map(|c| format!("EXIT_{c}")),
                    truncate_chars(&ev.output, 600),
                    extract_inline_fix_hint(&ev.output),
                ),
            };
            let kind = if is_compile_err {
                "compile_error"
            } else if is_ba_cmd {
                "cli_error"
            } else {
                "tool_error"
            };
            let idx = friction.len();
            friction.push(FrictionEvent {
                turn: ev.turn,
                kind: kind.to_string(),
                command: truncate_chars(cmd, 240),
                error_code: code,
                message: if msg.is_empty() {
                    format!("command failed (status={}, exit={:?})", ev.status, ev.exit_code)
                } else {
                    msg
                },
                fix_hint_shown: hint.is_some(),
                fix_hint: hint,
                recovery_turns: None,
            });
            if is_ba_cmd {
                pending_recovery.push(idx);
            }
        } else if is_ba_cmd && !is_help_only && !pending_recovery.is_empty() {
            for idx in pending_recovery.drain(..) {
                let delta = ev.turn.saturating_sub(friction[idx].turn);
                friction[idx].recovery_turns = Some(delta);
            }
        }
    }

    let superseded: u32 = render_targets
        .values()
        .map(|&cnt| cnt.saturating_sub(1))
        .sum();
    eff.wasted_renders = failed_renders + superseded;
    eff.wasted_render_ratio = if eff.render_calls > 0 {
        eff.wasted_renders as f64 / eff.render_calls as f64
    } else {
        0.0
    };
    if eff.wasted_renders > 0 {
        friction.push(FrictionEvent {
            turn: 0,
            kind: "wasted_render".to_string(),
            command: String::new(),
            error_code: None,
            message: format!(
                "{}/{} final render call(s) were failed ({failed_renders}) or superseded ({superseded})",
                eff.wasted_renders, eff.render_calls
            ),
            fix_hint_shown: false,
            fix_hint: None,
            recovery_turns: None,
        });
    }
    eff.retries = failed_ba_runs.min(eff.ba_runs.saturating_sub(1));
    eff.self_correction_loop = sc_state >= 3;
    (eff, friction)
}

/// Analyze a plain-text transcript (from `oracle-smoke` or generic `--agent-cmd`)
/// by reconstructing pseudo `ToolEvent`s from `$ <cmd>` and `[exit_code=N]` blocks.
pub fn analyze_plain_transcript(text: &str) -> (EfficiencyMetrics, Vec<FrictionEvent>) {
    let mut events = Vec::new();
    let mut turn = 0u32;
    let mut cur_cmd: Option<String> = None;
    let mut cur_out = String::new();
    let mut cur_exit: Option<i32> = None;

    let flush = |events: &mut Vec<ToolEvent>,
                 turn: u32,
                 cmd: &mut Option<String>,
                 out: &mut String,
                 exit: &mut Option<i32>| {
        if let Some(c) = cmd.take() {
            let status = if exit.is_some_and(|e| e != 0) || out.contains("\"ok\":false") {
                "error"
            } else {
                "completed"
            };
            events.push(ToolEvent {
                turn,
                tool: "shell".to_string(),
                status: status.to_string(),
                command: c,
                exit_code: exit.take(),
                duration_ms: None,
                output: std::mem::take(out),
            });
        } else {
            out.clear();
            *exit = None;
        }
    };

    for line in text.lines() {
        let trimmed = line.trim_start();
        if let Some(cmd) = trimmed.strip_prefix("$ ") {
            flush(&mut events, turn, &mut cur_cmd, &mut cur_out, &mut cur_exit);
            turn += 1;
            cur_cmd = Some(cmd.to_string());
        } else if let Some(rest) = trimmed.strip_prefix("[exit_code=")
            && let Some(num_s) = rest.strip_suffix(']')
            && let Ok(code) = num_s.trim().parse::<i32>()
        {
            cur_exit = Some(code);
        } else if cur_cmd.is_some() {
            cur_out.push_str(line);
            cur_out.push('\n');
        }
    }
    flush(&mut events, turn, &mut cur_cmd, &mut cur_out, &mut cur_exit);

    if events.is_empty() {
        // Fallback for unstructured `--agent-cmd` logs with no `$ ` markers.
        let mut eff = EfficiencyMetrics::default();
        for line in text.lines() {
            if line.contains("BLOOD_COMPILE_ERROR") || line.contains("blood compile error") {
                eff.compile_errors += 1;
            }
            if is_ba_run_invocation(line) {
                eff.ba_runs += 1;
            }
        }
        if eff.ba_runs > 0 {
            eff.first_try_compile = Some(eff.compile_errors == 0);
        }
        return (eff, Vec::new());
    }

    analyze_tool_events(&events)
}

/// Produce a compact copy of `AgentTelemetry` suitable for embedding inside
/// `scorecard.toml` (drops huge raw tool outputs while keeping every count,
/// token metric, USD cost, and command metadata).
pub fn compact_telemetry(tel: &AgentTelemetry) -> AgentTelemetry {
    let mut c = tel.clone();
    c.tool_events.clear();
    c
}
