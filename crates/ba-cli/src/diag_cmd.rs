//! Native text diagnostic reader for BPRF v1 (`.bperf`) binary flight-recorder captures.
//!
//! Zero JSON parsing and zero JSON output: decodes fixed 64-byte `BperfHeader` and
//! `PerfSpan` records directly via `ba_core::perf_ring` and prints a multi-section
//! latency, throughput, cross-process waterfall, and anomaly report.

use ba_cli::args::Globals;
use ba_cli::error::CliError;
use ba_core::perf_ring::{
    BperfBatch, BperfHeader, FLAG_ANOMALY, FLAG_CACHE_HIT, FLAG_COALESCED, FLAG_ERROR,
    FLAG_POOL_SLOT, FLAG_REGION_FD, FlushTrigger, PerfRole, PerfSpan, THRESHOLD_ACTION_US,
    THRESHOLD_FRAME_US, THRESHOLD_INPUT_PHOTON_US, decode_bperf_bytes, kinds, read_bperf_file,
};
use ba_protocol::platform::expand_home;
use std::borrow::Cow;
use std::cmp::Reverse;
use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::fs;
use std::io::ErrorKind;
use std::path::{Path, PathBuf};

const DEFAULT_LIMIT: usize = 10;
const CONTEXT_WINDOW_NS: i128 = 500_000_000; // +/- 500 ms surrounding context window
const ACTIVE_PLAYBACK_GAP_NS: i128 = 250_000_000; // 250 ms active cadence cutoff

const USAGE: &str = "\
Usage: ba diag <file.bperf | dir>... [OPTIONS]

Render a native text diagnostic report from BPRF v1 (.bperf) binary flight-recorder files.

Options:
  --limit <N>            Maximum correlated waterfalls and anomaly rows to show (default: 10)
  --trace <ID>           Inspect a specific non-zero trace_id (hex 0x... or decimal)
  --anomalies-only       Filter span breakdown and trace waterfalls to anomalous spans
  -h, --help             Show this usage summary
";

#[derive(Debug, Clone)]
struct DiagOptions {
    paths: Vec<PathBuf>,
    limit: usize,
    trace_filter: Option<u64>,
    anomalies_only: bool,
    help: bool,
}

impl Default for DiagOptions {
    fn default() -> Self {
        Self {
            paths: Vec::new(),
            limit: DEFAULT_LIMIT,
            trace_filter: None,
            anomalies_only: false,
            help: false,
        }
    }
}

#[derive(Debug)]
struct ProcessCapture {
    path: PathBuf,
    filename: String,
    role: PerfRole,
    session: String,
    pid: u32,
    batches: Vec<BperfBatch>,
    total_spans: usize,
    dropped_spans: u64,
    duration_ms: f64,
    triggers: Vec<FlushTrigger>,
}

#[derive(Clone, Debug)]
struct TimedSpan {
    capture_idx: usize,
    batch_idx: usize,
    span_idx: usize,
    role: PerfRole,
    trigger: FlushTrigger,
    wall_start_ns: i128,
    wall_end_ns: i128,
    span: PerfSpan,
}

#[derive(Default)]
struct KindAccumulator {
    durs_us: Vec<u32>,
    total_bytes: u64,
    cache_hits: usize,
    anomalies: usize,
}

struct TraceGroup {
    trace_id: u64,
    spans: Vec<TimedSpan>,
    roles: Vec<PerfRole>,
    has_anomaly: bool,
    max_dur_us: u32,
    wall_span_ns: i128,
}

#[derive(Clone, Copy)]
enum Align {
    Left,
    Right,
}

pub fn run(globals: &Globals, args: &[String]) -> i32 {
    match execute(args) {
        Ok(report) => {
            crate::output::print_text(&report);
            0
        }
        Err(error) => {
            crate::output::print_error(&error, globals.pretty);
            error.exit
        }
    }
}

fn execute(args: &[String]) -> Result<String, CliError> {
    let opts = parse_args(args)?;
    if opts.help {
        return Ok(USAGE.to_owned());
    }
    let files = discover_bperf_files(&opts.paths)?;
    let captures = load_captures(files)?;
    Ok(render_report(&captures, &opts))
}

fn parse_args(args: &[String]) -> Result<DiagOptions, CliError> {
    let mut opts = DiagOptions::default();
    let mut i = 0;
    while i < args.len() {
        let arg = &args[i];
        if arg == "--" {
            for raw in &args[i + 1..] {
                opts.paths.push( resolve_input_path(raw) );
            }
            break;
        }
        match arg.as_str() {
            "-h" | "--help" => {
                opts.help = true;
                i += 1;
            }
            "--anomalies-only" => {
                opts.anomalies_only = true;
                i += 1;
            }
            "--limit" => {
                let raw = args.get(i + 1).ok_or_else(|| {
                    CliError::parse("--limit expects a positive integer").with_hint(USAGE)
                })?;
                opts.limit = parse_limit(raw)?;
                i += 2;
            }
            "--trace" => {
                let raw = args.get(i + 1).ok_or_else(|| {
                    CliError::parse("--trace expects a hex or decimal trace_id").with_hint(USAGE)
                })?;
                opts.trace_filter = Some(parse_trace_id(raw)?);
                i += 2;
            }
            other if other.starts_with("--limit=") => {
                opts.limit = parse_limit(&other["--limit=".len()..])?;
                i += 1;
            }
            other if other.starts_with("--trace=") => {
                opts.trace_filter = Some(parse_trace_id(&other["--trace=".len()..])?);
                i += 1;
            }
            other if other.starts_with('-') => {
                return Err(
                    CliError::parse(format!("unknown diag option '{other}'")).with_hint(USAGE)
                );
            }
            raw => {
                opts.paths.push(resolve_input_path(raw));
                i += 1;
            }
        }
    }

    if !opts.help && opts.paths.is_empty() {
        return Err(
            CliError::parse("expected at least one .bperf file or directory").with_hint(USAGE),
        );
    }
    Ok(opts)
}

fn resolve_input_path(raw: &str) -> PathBuf {
    if raw.starts_with('~') {
        expand_home(raw)
    } else {
        PathBuf::from(raw)
    }
}

fn parse_limit(raw: &str) -> Result<usize, CliError> {
    let n = raw.trim().parse::<usize>().map_err(|_| {
        CliError::validation(format!(
            "invalid --limit '{raw}': expected a positive integer"
        ))
        .with_hint(USAGE)
    })?;
    if n == 0 {
        return Err(
            CliError::validation("--limit must be at least 1").with_hint(USAGE)
        );
    }
    Ok(n)
}

fn parse_trace_id(raw: &str) -> Result<u64, CliError> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(
            CliError::validation("--trace expects a non-empty hex or decimal trace_id")
                .with_hint(USAGE),
        );
    }
    let parsed = if let Some(hex) = trimmed
        .strip_prefix("0x")
        .or_else(|| trimmed.strip_prefix("0X"))
    {
        u64::from_str_radix(hex, 16)
    } else if trimmed.bytes().all(|b| b.is_ascii_digit()) {
        trimmed.parse::<u64>()
    } else if trimmed.bytes().all(|b| b.is_ascii_hexdigit()) {
        u64::from_str_radix(trimmed, 16)
    } else {
        return Err(CliError::validation(format!(
            "invalid --trace '{raw}': expected hex (0x...) or decimal u64"
        ))
        .with_hint(USAGE));
    };
    let id = parsed.map_err(|_| {
        CliError::validation(format!(
            "invalid --trace '{raw}': trace_id out of u64 range"
        ))
        .with_hint(USAGE)
    })?;
    if id == 0 {
        return Err(
            CliError::validation("--trace requires a non-zero trace_id").with_hint(USAGE)
        );
    }
    Ok(id)
}

fn discover_bperf_files(inputs: &[PathBuf]) -> Result<Vec<PathBuf>, CliError> {
    let mut seen = BTreeSet::new();
    let mut files = Vec::new();
    for input in inputs {
        let meta = fs::metadata(input).map_err(|err| match err.kind() {
            ErrorKind::NotFound => {
                CliError::not_found(format!("path does not exist: '{}'", input.display()))
            }
            _ => CliError::validation(format!("cannot access '{}': {err}", input.display())),
        })?;
        if meta.is_file() {
            let key = fs::canonicalize(input).unwrap_or_else(|_| input.clone());
            if seen.insert(key) {
                files.push(input.clone());
            }
        } else if meta.is_dir() {
            collect_dir_bperf(input, &mut seen, &mut files)?;
        } else {
            return Err(CliError::validation(format!(
                "unsupported path '{}': expected .bperf file or directory",
                input.display()
            )));
        }
    }
    if files.is_empty() {
        let listed = inputs
            .iter()
            .map(|p| format!("'{}'", p.display()))
            .collect::<Vec<_>>()
            .join(", ");
        return Err(
            CliError::not_found(format!("no .bperf files found in {listed}")).with_hint(
                "Pass a .bperf file or a runtime logs directory containing *.bperf files.",
            ),
        );
    }
    Ok(files)
}

fn collect_dir_bperf(
    dir: &Path,
    seen: &mut BTreeSet<PathBuf>,
    files: &mut Vec<PathBuf>,
) -> Result<(), CliError> {
    let read_dir = fs::read_dir(dir).map_err(|err| {
        CliError::validation(format!("cannot read directory '{}': {err}", dir.display()))
    })?;
    let mut entries = Vec::new();
    for entry in read_dir {
        let entry = entry.map_err(|err| {
            CliError::validation(format!(
                "cannot read directory entry in '{}': {err}",
                dir.display()
            ))
        })?;
        entries.push(entry);
    }
    entries.sort_by_key(|e| e.file_name());
    for entry in entries {
        let ft = entry.file_type().map_err(|err| {
            CliError::validation(format!(
                "cannot inspect '{}': {err}",
                entry.path().display()
            ))
        })?;
        let path = entry.path();
        if ft.is_dir() {
            // Do not traverse directory symlinks to prevent directory cycles.
            collect_dir_bperf(&path, seen, files)?;
        } else if path
            .extension()
            .is_some_and(|ext| ext.eq_ignore_ascii_case("bperf"))
            && fs::metadata(&path).is_ok_and(|m| m.is_file())
        {
            let key = fs::canonicalize(&path).unwrap_or_else(|_| path.clone());
            if seen.insert(key) {
                files.push(path);
            }
        }
    }
    Ok(())
}

fn decode_capture_file(path: &Path) -> Result<Vec<BperfBatch>, CliError> {
    let batches = read_bperf_file(path).map_err(|err| {
        CliError::validation(format!("corrupt .bperf file '{}': {err}", path.display()))
    })?;
    if batches.is_empty() {
        // Double-check against raw bytes as well: a 0-byte file has no BPRF v1 header.
        let _ = decode_bperf_bytes(&[]);
        return Err(CliError::validation(format!(
            "corrupt .bperf file '{}': empty file (missing BPRF v1 header)",
            path.display()
        )));
    }
    Ok(batches)
}

fn load_captures(files: Vec<PathBuf>) -> Result<Vec<ProcessCapture>, CliError> {
    let mut captures = Vec::with_capacity(files.len());
    for path in files {
        let batches = decode_capture_file(&path)?;
        let first = &batches[0].header;
        let role = first.role;
        let session = first.session_str().to_owned();
        let pid = first.pid;
        let filename = path
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_else(|| path.to_string_lossy().into_owned());

        let mut total_spans = 0usize;
        let mut dropped_spans = 0u64;
        let mut triggers = Vec::new();
        let mut min_wall_ns: Option<i128> = None;
        let mut max_wall_ns: Option<i128> = None;

        for batch in &batches {
            total_spans = total_spans.saturating_add(batch.spans.len());
            dropped_spans = dropped_spans.saturating_add(batch.header.dropped_spans);
            if !triggers.contains(&batch.header.trigger) {
                triggers.push(batch.header.trigger);
            }
            for span in &batch.spans {
                let start = span_wall_start_ns(&batch.header, span);
                let end = span_wall_end_ns(&batch.header, span);
                min_wall_ns = Some(min_wall_ns.map_or(start, |cur| cur.min(start)));
                max_wall_ns = Some(max_wall_ns.map_or(end, |cur| cur.max(end)));
            }
        }

        let duration_ms = match (min_wall_ns, max_wall_ns) {
            (Some(s), Some(e)) if e > s => (e - s) as f64 / 1_000_000.0,
            _ => 0.0,
        };

        captures.push(ProcessCapture {
            path,
            filename,
            role,
            session,
            pid,
            batches,
            total_spans,
            dropped_spans,
            duration_ms,
            triggers,
        });
    }

    // Sort deterministically by (role, session, pid, filename).
    captures.sort_by(|a, b| {
        (
            a.role,
            a.session.as_str(),
            a.pid,
            a.filename.as_str(),
            a.path.as_os_str(),
        )
            .cmp(&(
                b.role,
                b.session.as_str(),
                b.pid,
                b.filename.as_str(),
                b.path.as_os_str(),
            ))
    });

    Ok(captures)
}

#[inline]
fn span_wall_start_ns(header: &BperfHeader, span: &PerfSpan) -> i128 {
    i128::from(header.wall_epoch_ns)
        + (i128::from(span.start_mono_ns) - i128::from(header.mono_base_ns))
}

#[inline]
fn span_wall_end_ns(header: &BperfHeader, span: &PerfSpan) -> i128 {
    span_wall_start_ns(header, span) + i128::from(span.dur_us) * 1_000
}

#[inline]
fn us_to_ms(dur_us: u32) -> f64 {
    f64::from(dur_us) / 1_000.0
}

fn span_kind_label(kind: u16) -> Cow<'static, str> {
    let name = kinds::name(kind);
    if name == "custom.span" {
        Cow::Owned(format!("0x{kind:04X}"))
    } else {
        Cow::Borrowed(name)
    }
}

fn format_flags(flags: u8) -> String {
    if flags == 0 {
        return "-".to_owned();
    }
    let mut parts = Vec::new();
    if (flags & FLAG_ANOMALY) != 0 {
        parts.push("ANOMALY");
    }
    if (flags & FLAG_CACHE_HIT) != 0 {
        parts.push("CACHE_HIT");
    }
    if (flags & FLAG_ERROR) != 0 {
        parts.push("ERROR");
    }
    if (flags & FLAG_COALESCED) != 0 {
        parts.push("COALESCED");
    }
    if (flags & FLAG_REGION_FD) != 0 {
        parts.push("REGION_FD");
    }
    if (flags & FLAG_POOL_SLOT) != 0 {
        parts.push("POOL_SLOT");
    }
    let known = FLAG_ANOMALY
        | FLAG_CACHE_HIT
        | FLAG_ERROR
        | FLAG_COALESCED
        | FLAG_REGION_FD
        | FLAG_POOL_SLOT;
    let extra = flags & !known;
    let mut joined = parts.join("|");
    if extra != 0 {
        if !joined.is_empty() {
            joined.push('|');
        }
        let _ = write!(joined, "0x{extra:02X}");
    }
    joined
}

fn non_empty_or_dash(s: &str) -> &str {
    if s.is_empty() { "-" } else { s }
}

fn nearest_rank_percentile(sorted_us: &[u32], pct: usize) -> u32 {
    debug_assert!(!sorted_us.is_empty());
    let n = sorted_us.len();
    let rank = (pct * n).div_ceil(100).max(1);
    sorted_us[(rank - 1).min(n - 1)]
}

const fn is_anomaly_trigger(trigger: FlushTrigger) -> bool {
    matches!(
        trigger,
        FlushTrigger::AnomalyFrame33Ms
            | FlushTrigger::AnomalyInput50Ms
            | FlushTrigger::AnomalyAction100Ms
    )
}

fn flatten_spans(captures: &[ProcessCapture]) -> Vec<TimedSpan> {
    let total: usize = captures.iter().map(|c| c.total_spans).sum();
    let mut out = Vec::with_capacity(total);
    for (capture_idx, cap) in captures.iter().enumerate() {
        for (batch_idx, batch) in cap.batches.iter().enumerate() {
            for (span_idx, span) in batch.spans.iter().enumerate() {
                let role = PerfRole::from_u8(span.role).unwrap_or(batch.header.role);
                let wall_start_ns = span_wall_start_ns(&batch.header, span);
                let wall_end_ns = span_wall_end_ns(&batch.header, span);
                out.push(TimedSpan {
                    capture_idx,
                    batch_idx,
                    span_idx,
                    role,
                    trigger: batch.header.trigger,
                    wall_start_ns,
                    wall_end_ns,
                    span: *span,
                });
            }
        }
    }
    out
}

fn render_report(captures: &[ProcessCapture], opts: &DiagOptions) -> String {
    let all_spans = flatten_spans(captures);
    let total_batches: usize = captures.iter().map(|c| c.batches.len()).sum();
    let total_dropped: u64 = captures.iter().map(|c| c.dropped_spans).sum();

    let mut out = String::with_capacity(4096);
    let _ = writeln!(
        out,
        "BPRF v1 Flight Recorder Report | files={} | batches={} | spans={} | dropped={}",
        captures.len(),
        total_batches,
        all_spans.len(),
        total_dropped,
    );
    out.push('\n');

    render_section_processes(&mut out, captures);
    out.push('\n');
    render_section_breakdown(&mut out, &all_spans, opts);
    out.push('\n');
    render_section_waterfalls(&mut out, &all_spans, opts);
    out.push('\n');
    render_section_anomalies(&mut out, captures, &all_spans, opts);

    out
}

fn render_section_processes(out: &mut String, captures: &[ProcessCapture]) {
    out.push_str("=== 1. Processes & Capture Summary ===\n");
    let headers = [
        ("ROLE", Align::Left),
        ("SESSION", Align::Left),
        ("PID", Align::Right),
        ("BATCHES", Align::Right),
        ("SPANS", Align::Right),
        ("DROPPED", Align::Right),
        ("DURATION (ms)", Align::Right),
        ("TRIGGERS", Align::Left),
        ("FILE", Align::Left),
    ];
    let rows: Vec<Vec<String>> = captures
        .iter()
        .map(|cap| {
            let triggers = if cap.triggers.is_empty() {
                "-".to_owned()
            } else {
                cap.triggers
                    .iter()
                    .map(|t| t.as_str())
                    .collect::<Vec<_>>()
                    .join(",")
            };
            vec![
                cap.role.slug().to_owned(),
                non_empty_or_dash(&cap.session).to_owned(),
                cap.pid.to_string(),
                cap.batches.len().to_string(),
                cap.total_spans.to_string(),
                cap.dropped_spans.to_string(),
                format!("{:.3}", cap.duration_ms),
                triggers,
                cap.filename.clone(),
            ]
        })
        .collect();
    render_table(out, "", &headers, &rows);
}

fn render_section_breakdown(out: &mut String, all_spans: &[TimedSpan], opts: &DiagOptions) {
    out.push_str("=== 2. Latency & Throughput Breakdown by Span Kind ===\n");

    let filtered: Vec<&TimedSpan> = all_spans
        .iter()
        .filter(|ts| !opts.anomalies_only || (ts.span.flags & FLAG_ANOMALY) != 0)
        .collect();

    if filtered.is_empty() {
        if opts.anomalies_only {
            out.push_str("No anomalous spans recorded (--anomalies-only).\n");
        } else {
            out.push_str("No spans recorded.\n");
        }
        return;
    }

    let mut by_kind: BTreeMap<(PerfRole, u16), KindAccumulator> = BTreeMap::new();
    for ts in &filtered {
        let acc = by_kind.entry((ts.role, ts.span.kind)).or_default();
        acc.durs_us.push(ts.span.dur_us);
        acc.total_bytes = acc.total_bytes.saturating_add(u64::from(ts.span.bytes));
        if (ts.span.flags & FLAG_CACHE_HIT) != 0 {
            acc.cache_hits += 1;
        }
        if (ts.span.flags & FLAG_ANOMALY) != 0 {
            acc.anomalies += 1;
        }
    }

    let headers = [
        ("ROLE", Align::Left),
        ("SPAN KIND", Align::Left),
        ("COUNT", Align::Right),
        ("P50 (ms)", Align::Right),
        ("P95 (ms)", Align::Right),
        ("P99 (ms)", Align::Right),
        ("MAX (ms)", Align::Right),
        ("BYTES", Align::Right),
        ("HITS", Align::Right),
        ("ANOM", Align::Right),
    ];

    let mut rows = Vec::with_capacity(by_kind.len());
    for ((role, kind), mut acc) in by_kind {
        acc.durs_us.sort_unstable();
        let p50 = nearest_rank_percentile(&acc.durs_us, 50);
        let p95 = nearest_rank_percentile(&acc.durs_us, 95);
        let p99 = nearest_rank_percentile(&acc.durs_us, 99);
        let max = *acc.durs_us.last().unwrap_or(&0);
        rows.push(vec![
            role.slug().to_owned(),
            span_kind_label(kind).into_owned(),
            acc.durs_us.len().to_string(),
            format!("{:.3}", us_to_ms(p50)),
            format!("{:.3}", us_to_ms(p95)),
            format!("{:.3}", us_to_ms(p99)),
            format!("{:.3}", us_to_ms(max)),
            acc.total_bytes.to_string(),
            acc.cache_hits.to_string(),
            acc.anomalies.to_string(),
        ]);
    }
    render_table(out, "", &headers, &rows);

    render_key_interaction_highlights(out, &filtered);
}

fn render_key_interaction_highlights(out: &mut String, spans: &[&TimedSpan]) {
    let mut mode_switches: Vec<&TimedSpan> = spans
        .iter()
        .copied()
        .filter(|ts| ts.span.kind == kinds::UI_MODE_SWITCH)
        .collect();
    let mut clip_selects: Vec<&TimedSpan> = spans
        .iter()
        .copied()
        .filter(|ts| ts.span.kind == kinds::UI_CLIP_SELECT)
        .collect();
    let mut playback_frames: Vec<&TimedSpan> = spans
        .iter()
        .copied()
        .filter(|ts| ts.span.kind == kinds::UI_PLAYBACK_FRAME)
        .collect();
    let drag_handles: Vec<&TimedSpan> = spans
        .iter()
        .copied()
        .filter(|ts| ts.span.kind == kinds::UI_DRAG_HANDLE)
        .collect();

    if mode_switches.is_empty()
        && clip_selects.is_empty()
        && playback_frames.is_empty()
        && drag_handles.is_empty()
    {
        return;
    }

    let order_key = |ts: &&TimedSpan| (ts.wall_start_ns, ts.capture_idx, ts.batch_idx, ts.span_idx);
    mode_switches.sort_by_key(order_key);
    clip_selects.sort_by_key(order_key);
    playback_frames.sort_by_key(order_key);

    out.push_str("\n--- Key Interaction Highlights ---\n");
    let mut rows: Vec<Vec<String>> = Vec::new();

    for ts in mode_switches {
        let label = non_empty_or_dash(ts.span.aux_str());
        rows.push(vec![
            "ui.mode_switch".to_owned(),
            format!(
                "{label} | dur={:.3} ms | rpcs={}",
                us_to_ms(ts.span.dur_us),
                ts.span.arg1
            ),
        ]);
    }

    for ts in clip_selects {
        let label = non_empty_or_dash(ts.span.aux_str());
        let state = if (ts.span.flags & FLAG_CACHE_HIT) != 0 {
            "CACHE_HIT"
        } else {
            "COLD"
        };
        rows.push(vec![
            "ui.clip_select".to_owned(),
            format!(
                "{label} | dur={:.3} ms | blob_bytes={} | {state}",
                us_to_ms(ts.span.dur_us),
                ts.span.arg0
            ),
        ]);
    }

    if !playback_frames.is_empty() {
        let frames = playback_frames.len();
        let fps = compute_playback_fps(&playback_frames);
        let max_us = playback_frames
            .iter()
            .map(|ts| ts.span.dur_us)
            .max()
            .unwrap_or(0);
        let total_rpcs: u64 = playback_frames
            .iter()
            .map(|ts| u64::from(ts.span.arg1))
            .sum();
        rows.push(vec![
            "ui.playback_frame".to_owned(),
            format!(
                "frames={frames} | fps={fps:.2} | max={:.3} ms | rpcs={total_rpcs}",
                us_to_ms(max_us)
            ),
        ]);
    }

    if !drag_handles.is_empty() {
        let mut durs: Vec<u32> = drag_handles.iter().map(|ts| ts.span.dur_us).collect();
        durs.sort_unstable();
        let p50 = nearest_rank_percentile(&durs, 50);
        let p95 = nearest_rank_percentile(&durs, 95);
        let p99 = nearest_rank_percentile(&durs, 99);
        let max = *durs.last().unwrap_or(&0);
        rows.push(vec![
            "ui.drag_handle".to_owned(),
            format!(
                "count={} | p50={:.3} ms | p95={:.3} ms | p99={:.3} ms | max={:.3} ms",
                durs.len(),
                us_to_ms(p50),
                us_to_ms(p95),
                us_to_ms(p99),
                us_to_ms(max),
            ),
        ]);
    }

    render_table(
        out,
        "  ",
        &[("INTERACTION", Align::Left), ("HIGHLIGHT", Align::Left)],
        &rows,
    );
}

fn compute_playback_fps(sorted_frames: &[&TimedSpan]) -> f64 {
    if sorted_frames.is_empty() {
        return 0.0;
    }
    if sorted_frames.len() >= 2 {
        let mut active_intervals = 0usize;
        let mut active_ns: i128 = 0;
        for pair in sorted_frames.windows(2) {
            let dt = pair[1].wall_start_ns - pair[0].wall_start_ns;
            if dt > 0 && dt <= ACTIVE_PLAYBACK_GAP_NS {
                active_intervals += 1;
                active_ns += dt;
            }
        }
        if active_intervals > 0 && active_ns > 0 {
            return (active_intervals as f64) * 1_000_000_000.0 / (active_ns as f64);
        }
        let first = sorted_frames.first().unwrap().wall_start_ns;
        let last = sorted_frames.last().unwrap().wall_start_ns;
        if last > first {
            return ((sorted_frames.len() - 1) as f64) * 1_000_000_000.0 / ((last - first) as f64);
        }
    }
    let total_dur_us: u64 = sorted_frames
        .iter()
        .map(|ts| u64::from(ts.span.dur_us))
        .sum();
    if total_dur_us > 0 {
        (sorted_frames.len() as f64) * 1_000_000.0 / (total_dur_us as f64)
    } else {
        0.0
    }
}

fn render_section_waterfalls(out: &mut String, all_spans: &[TimedSpan], opts: &DiagOptions) {
    out.push_str("=== 3. Correlated Cross-Process trace_id Waterfalls ===\n");

    let mut grouped: BTreeMap<u64, Vec<TimedSpan>> = BTreeMap::new();
    for ts in all_spans {
        if ts.span.trace_id == 0 {
            continue;
        }
        if let Some(target) = opts.trace_filter
            && ts.span.trace_id != target
        {
            continue;
        }
        grouped.entry(ts.span.trace_id).or_default().push(ts.clone());
    }

    let mut traces = Vec::new();
    for (trace_id, mut spans) in grouped {
        if opts.trace_filter.is_none() && spans.len() < 2 {
            continue;
        }
        spans.sort_by(|a, b| {
            (
                a.wall_start_ns,
                a.role,
                a.span.req_id,
                a.span.kind,
                a.capture_idx,
                a.batch_idx,
                a.span_idx,
            )
                .cmp(&(
                    b.wall_start_ns,
                    b.role,
                    b.span.req_id,
                    b.span.kind,
                    b.capture_idx,
                    b.batch_idx,
                    b.span_idx,
                ))
        });

        let has_anomaly = spans
            .iter()
            .any(|ts| (ts.span.flags & FLAG_ANOMALY) != 0);
        if opts.anomalies_only && !has_anomaly {
            continue;
        }

        let mut roles = Vec::new();
        for ts in &spans {
            if !roles.contains(&ts.role) {
                roles.push(ts.role);
            }
        }
        let max_dur_us = spans.iter().map(|ts| ts.span.dur_us).max().unwrap_or(0);
        let base_ns = spans.first().map_or(0, |ts| ts.wall_start_ns);
        let end_ns = spans
            .iter()
            .map(|ts| ts.wall_end_ns)
            .max()
            .unwrap_or(base_ns);
        let wall_span_ns = (end_ns - base_ns).max(0);

        traces.push(TraceGroup {
            trace_id,
            spans,
            roles,
            has_anomaly,
            max_dur_us,
            wall_span_ns,
        });
    }

    if traces.is_empty() {
        if let Some(target) = opts.trace_filter {
            let _ = writeln!(
                out,
                "No spans matched trace_id 0x{target:016x} ({target})."
            );
        } else if opts.anomalies_only {
            out.push_str("No anomalous correlated multi-span traces found.\n");
        } else {
            out.push_str("No correlated multi-span traces found.\n");
        }
        return;
    }

    // Prioritize traces with anomalies first, then multi-process hops, then latency.
    traces.sort_by(|a, b| {
        (
            Reverse(a.has_anomaly),
            Reverse(a.roles.len() > 1),
            Reverse(a.roles.len()),
            Reverse(a.max_dur_us),
            Reverse(a.wall_span_ns),
            a.trace_id,
        )
            .cmp(&(
                Reverse(b.has_anomaly),
                Reverse(b.roles.len() > 1),
                Reverse(b.roles.len()),
                Reverse(b.max_dur_us),
                Reverse(b.wall_span_ns),
                b.trace_id,
            ))
    });

    let total_traces = traces.len();
    let display_count = if opts.trace_filter.is_some() {
        total_traces
    } else {
        total_traces.min(opts.limit)
    };

    let headers = [
        ("OFFSET", Align::Right),
        ("ROLE", Align::Left),
        ("SPAN KIND", Align::Left),
        ("DUR (ms)", Align::Right),
        ("BYTES", Align::Right),
        ("REQ_ID", Align::Right),
        ("FLAGS", Align::Left),
        ("AUX", Align::Left),
    ];

    for (idx, trace) in traces.iter().take(display_count).enumerate() {
        if idx > 0 {
            out.push('\n');
        }
        let hops = trace
            .roles
            .iter()
            .map(|r| r.slug())
            .collect::<Vec<_>>()
            .join(" -> ");
        let status = if trace.has_anomaly { " | ANOMALY" } else { "" };
        let _ = writeln!(
            out,
            "Trace 0x{:016x} ({}) | spans={} | wall_span={:.3} ms | hops={hops}{status}",
            trace.trace_id,
            trace.trace_id,
            trace.spans.len(),
            trace.wall_span_ns as f64 / 1_000_000.0,
        );

        let base_ns = trace.spans.first().map_or(0, |ts| ts.wall_start_ns);
        let rows: Vec<Vec<String>> = trace
            .spans
            .iter()
            .map(|ts| {
                let offset_ms = ((ts.wall_start_ns - base_ns).max(0) as f64) / 1_000_000.0;
                vec![
                    format!("+{offset_ms:.3} ms"),
                    ts.role.slug().to_owned(),
                    span_kind_label(ts.span.kind).into_owned(),
                    format!("{:.3}", us_to_ms(ts.span.dur_us)),
                    ts.span.bytes.to_string(),
                    ts.span.req_id.to_string(),
                    format_flags(ts.span.flags),
                    non_empty_or_dash(ts.span.aux_str()).to_owned(),
                ]
            })
            .collect();
        render_table(out, "  ", &headers, &rows);
    }

    if total_traces > display_count {
        let _ = writeln!(
            out,
            "Showing {display_count} of {total_traces} correlated traces (pass --limit <N> for more)."
        );
    }
}

fn render_section_anomalies(
    out: &mut String,
    captures: &[ProcessCapture],
    all_spans: &[TimedSpan],
    opts: &DiagOptions,
) {
    out.push_str("=== 4. Anomaly Report ===\n");

    let mut anomaly_spans: Vec<&TimedSpan> = all_spans
        .iter()
        .filter(|ts| {
            (ts.span.flags & FLAG_ANOMALY) != 0
                && opts
                    .trace_filter
                    .is_none_or(|target| ts.span.trace_id == target)
        })
        .collect();

    let mut anomaly_batches = Vec::new();
    if opts.trace_filter.is_none() {
        for cap in captures {
            for batch in &cap.batches {
                if is_anomaly_trigger(batch.header.trigger) {
                    anomaly_batches.push((cap, batch));
                }
            }
        }
    }

    if opts.trace_filter.is_none() && anomaly_spans.is_empty() && anomaly_batches.is_empty() {
        let _ = writeln!(
            out,
            "ANOMALIES: 0 (all frames <= {:.1} ms, input-to-photon <= {:.1} ms, daemon actions <= {:.1} ms)",
            f64::from(THRESHOLD_FRAME_US) / 1_000.0,
            f64::from(THRESHOLD_INPUT_PHOTON_US) / 1_000.0,
            f64::from(THRESHOLD_ACTION_US) / 1_000.0,
        );
        return;
    }

    if let Some(target) = opts.trace_filter
        && anomaly_spans.is_empty()
    {
        let _ = writeln!(out, "ANOMALIES (trace 0x{target:016x}): 0");
        return;
    }

    let _ = writeln!(
        out,
        "ANOMALIES: {} anomalous span(s), {} anomaly-triggered batch(es)",
        anomaly_spans.len(),
        anomaly_batches.len(),
    );

    if !anomaly_batches.is_empty() {
        let summaries: Vec<String> = anomaly_batches
            .iter()
            .map(|(cap, batch)| {
                format!(
                    "{}(pid={}, trigger={}, spans={})",
                    cap.role.slug(),
                    cap.pid,
                    batch.header.trigger.as_str(),
                    batch.spans.len()
                )
            })
            .collect();
        let _ = writeln!(out, "Triggered Batches: {}", summaries.join(", "));
    }

    if anomaly_spans.is_empty() {
        return;
    }

    anomaly_spans.sort_by(|a, b| {
        (
            Reverse(a.span.dur_us),
            a.wall_start_ns,
            a.span.trace_id,
            a.span.req_id,
        )
            .cmp(&(
                Reverse(b.span.dur_us),
                b.wall_start_ns,
                b.span.trace_id,
                b.span.req_id,
            ))
    });

    let total_anomalies = anomaly_spans.len();
    let shown = total_anomalies.min(opts.limit);

    let headers = [
        ("TRACE_ID", Align::Left),
        ("REQ_ID", Align::Right),
        ("ROLE", Align::Left),
        ("SPAN KIND", Align::Left),
        ("DUR (ms)", Align::Right),
        ("ARG0", Align::Right),
        ("ARG1", Align::Right),
        ("AUX", Align::Left),
        ("CONTEXT", Align::Left),
    ];

    let rows: Vec<Vec<String>> = anomaly_spans
        .iter()
        .take(shown)
        .map(|anom| {
            vec![
                format!("0x{:016x}", anom.span.trace_id),
                anom.span.req_id.to_string(),
                anom.role.slug().to_owned(),
                span_kind_label(anom.span.kind).into_owned(),
                format!("{:.3}", us_to_ms(anom.span.dur_us)),
                anom.span.arg0.to_string(),
                anom.span.arg1.to_string(),
                non_empty_or_dash(anom.span.aux_str()).to_owned(),
                build_anomaly_context(anom, all_spans),
            ]
        })
        .collect();
    render_table(out, "", &headers, &rows);

    if total_anomalies > shown {
        let _ = writeln!(
            out,
            "Showing {shown} of {total_anomalies} anomalous spans (pass --limit <N> for more)."
        );
    }
}

fn build_anomaly_context(anom: &TimedSpan, all_spans: &[TimedSpan]) -> String {
    let mut parts = Vec::with_capacity(4);
    parts.push(format!("trigger={}", anom.trigger.as_str()));

    if let Some((limit_us, _)) = kinds::anomaly_threshold_us(anom.span.kind) {
        parts.push(format!("threshold={:.1}ms", f64::from(limit_us) / 1_000.0));
    }

    if anom.span.trace_id != 0 {
        let trace_peers = all_spans
            .iter()
            .filter(|ts| {
                ts.span.trace_id == anom.span.trace_id
                    && (ts.capture_idx, ts.batch_idx, ts.span_idx)
                        != (anom.capture_idx, anom.batch_idx, anom.span_idx)
            })
            .count();
        if trace_peers > 0 {
            parts.push(format!("trace_peers={trace_peers}"));
        }
    }

    let win_start = anom.wall_start_ns - CONTEXT_WINDOW_NS;
    let win_end = anom.wall_end_ns + CONTEXT_WINDOW_NS;
    let mut nearby_count = 0usize;
    let mut slowest_peer: Option<&TimedSpan> = None;

    for ts in all_spans {
        if (ts.capture_idx, ts.batch_idx, ts.span_idx)
            == (anom.capture_idx, anom.batch_idx, anom.span_idx)
        {
            continue;
        }
        if ts.wall_end_ns >= win_start && ts.wall_start_ns <= win_end {
            nearby_count += 1;
            if slowest_peer.is_none_or(|cur| ts.span.dur_us > cur.span.dur_us) {
                slowest_peer = Some(ts);
            }
        }
    }

    if let Some(peer) = slowest_peer {
        parts.push(format!(
            "window(+/-500ms)={nearby_count} spans (max {}:{} {:.3}ms)",
            peer.role.slug(),
            span_kind_label(peer.span.kind),
            us_to_ms(peer.span.dur_us),
        ));
    } else {
        parts.push("window(+/-500ms)=0 spans".to_owned());
    }

    parts.join(", ")
}

fn render_table(out: &mut String, indent: &str, headers: &[(&str, Align)], rows: &[Vec<String>]) {
    let cols = headers.len();
    let mut widths: Vec<usize> = headers.iter().map(|(h, _)| h.len()).collect();
    for row in rows {
        for (i, cell) in row.iter().enumerate().take(cols) {
            widths[i] = widths[i].max(cell.len());
        }
    }

    let write_line = |buf: &mut String, cells: &[(&str, Align)]| {
        buf.push_str(indent);
        for (i, (cell, align)) in cells.iter().enumerate() {
            if i > 0 {
                buf.push_str("  ");
            }
            let is_last = i + 1 == cols;
            match align {
                Align::Left if is_last => buf.push_str(cell),
                Align::Left => {
                    let _ = write!(buf, "{:<width$}", cell, width = widths[i]);
                }
                Align::Right => {
                    let _ = write!(buf, "{:>width$}", cell, width = widths[i]);
                }
            }
        }
        buf.push('\n');
    };

    write_line(out, headers);
    for row in rows {
        let paired: Vec<(&str, Align)> = headers
            .iter()
            .enumerate()
            .map(|(i, (_, align))| (row.get(i).map_or("", String::as_str), *align))
            .collect();
        write_line(out, &paired);
    }
}