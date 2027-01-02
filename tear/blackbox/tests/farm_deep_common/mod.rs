//! Shared transport-agnostic helpers for the deep Baku Farm black-box and
//! Chaos Monkey suites (`t22_farm_topology_deep` .. `t26_farm_chaos_monkey`).
//!
//! Zero internal Baku crate imports, zero transport-internal assertions, zero
//! blocking sleep calls, and strictly sandbox-scoped process operations that
//! work identically on macOS and Linux.
#![allow(dead_code)]

pub mod cloud_mock;

use anyhow::{Context, Result, bail, ensure};
use ba_tear_bb::locks::{
    is_flock_held, pids_with_runtime_env, process_alive, send_signal, wait_lock_gone,
};
use ba_tear_bb::oracles::{ImageStats, file_blake3, file_sha256, image_diff, read_image};
use ba_tear_bb::{
    Bins, CmdOut, FarmCluster, FarmNode, Sandbox, SandboxOpts, run_command, wait_until,
    wait_until_some,
};
use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, File, OpenOptions};
use std::io::Read;
use std::os::unix::fs::{MetadataExt, PermissionsExt, symlink};
use std::os::unix::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, ExitStatus, Stdio};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

pub const BOOT_WAIT: Duration = Duration::from_secs(60);
pub const RESUME_SIDECAR: &str = ".baku-farm-resume.bin";

/// Canonical animated Cycles scene: every frame in `0..=24` moves the red cube
/// across the frame so frames are visually distinct and deterministic.
pub const ANIM_CUBE_BLOOD: &str = r#"use baku;

pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    s.render_engine("CYCLES")?
    s.frame_range(0i32, 24i32)?
    s.sky(0.08, 0.12, 0.18)?
    let mat = s.material("Mat", baku.pbr(0.85, 0.2, 0.18, 0.05, 0.45))?
    let b = s.box("Cube", 1.2, 1.2, 1.2)?.at(0.0, 0.0, 0.6)?.mat(mat)?
    let _ = b.key_loc(0u32, -1.4, 0.0, 0.6)?
    let _ = b.key_loc(24u32, 1.4, 0.0, 0.6)?
    let _ = s.light(baku.point(600.0, 0.15).at(2.0, -2.5, 3.0))?
    s.shot(baku.Shot {
        frame: 0u32,
        name: "Cam",
        camera: baku.camera(42.0).at(0.0, -4.8, 1.8).look_at(0.0, 0.0, 0.6),
    })?
}
"#;

/// Build a strongly colored, animated Cycles scene for cross-job / cross-home
/// isolation tests (`shape` is `"box"`, `"sphere"`, or `"cylinder"`).
pub fn colored_scene_blood(shape: &str, r: f32, g: f32, b: f32, last_frame: u32) -> String {
    let prim = match shape {
        "sphere" => r#"s.sphere("Hero", 0.95, 20u32)?"#,
        "cylinder" => r#"s.cylinder("Hero", 0.75, 1.6, 20u32)?"#,
        "cone" => r#"s.cone("Hero", 0.85, 1.6, 20u32)?"#,
        _ => r#"s.box("Hero", 1.6, 1.6, 1.6)?"#,
    };
    let end = last_frame.max(1);
    format!(
        r#"use baku;

pub fn run(s: baku.Scene) needs {{ baku.Baku }} fails {{ baku.BaError }} {{
    s.render_engine("CYCLES")?
    s.frame_range(0i32, {end}i32)?
    s.sky(0.02, 0.02, 0.02)?
    let mat = s.material("HeroMat", baku.pbr({r:.3}, {g:.3}, {b:.3}, 0.0, 0.6))?
    let h = {prim}.at(0.0, 0.0, 0.6)?.mat(mat)?
    let _ = h.key_loc(0u32, -0.6, 0.0, 0.6)?
    let _ = h.key_loc({end}u32, 0.6, 0.0, 0.6)?
    let _ = s.light(baku.point(900.0, 0.2).at(0.5, -3.0, 2.5))?
    s.shot(baku.Shot {{
        frame: 0u32,
        name: "Cam",
        camera: baku.camera(45.0).at(0.0, -4.0, 1.0).look_at(0.0, 0.0, 0.6),
    }})?
}}
"#
    )
}

pub fn path_str(path: &Path) -> String {
    path.to_string_lossy().into_owned()
}

pub fn blood_lit(raw: &str) -> String {
    raw.replace('\\', "\\\\").replace('"', "\\\"")
}

pub fn unix_now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
}

pub fn mkdir_0700(path: &Path) -> Result<()> {
    fs::create_dir_all(path).with_context(|| format!("mkdir {}", path.display()))?;
    fs::set_permissions(path, fs::Permissions::from_mode(0o700))
        .with_context(|| format!("chmod 0700 {}", path.display()))?;
    Ok(())
}

pub fn is_lower_hex(s: &str, len: usize) -> bool {
    s.len() == len
        && s.bytes()
            .all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

pub fn read_json(path: &Path) -> Value {
    let bytes = fs::read(path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
    serde_json::from_slice(&bytes).unwrap_or_else(|e| panic!("parse {}: {e}", path.display()))
}

pub fn ok_json(out: &CmdOut, prop: &str) -> Value {
    out.assert_ok(prop);
    out.assert_no_legacy_error_codes(prop);
    out.result()
        .unwrap_or_else(|e| panic!("{prop}: stdout is not JSON: {e:#}\n{}", out.summary()))
}

pub fn err_envelope(out: &CmdOut, prop: &str) -> Value {
    out.assert_err(prop);
    out.assert_no_legacy_error_codes(prop);
    let value = out
        .err_json()
        .unwrap_or_else(|e| panic!("{prop}: missing JSON error envelope: {e:#}\n{}", out.summary()));
    assert_eq!(value["ok"], false, "{prop}: envelope ok must be false: {value}");
    assert!(
        value
            .pointer("/error/code")
            .and_then(Value::as_str)
            .is_some_and(|c| !c.is_empty()),
        "{prop}: missing error.code: {value}"
    );
    assert!(
        value
            .pointer("/error/message")
            .and_then(Value::as_str)
            .is_some_and(|m| !m.is_empty()),
        "{prop}: missing error.message: {value}"
    );
    value
}

pub fn err_envelope_code(out: &CmdOut, prop: &str, code: &str, exit: i32) -> Value {
    out.assert_exit(prop, exit);
    let value = err_envelope(out, prop);
    assert_eq!(
        value.pointer("/error/code").and_then(Value::as_str),
        Some(code),
        "{prop}: unexpected error.code: {value}"
    );
    value
}

pub fn install_scene(sb: &Sandbox, session: &str, prop: &str, script: &str) {
    let out = sb
        .run_blood(session, script, &["--no-qa"])
        .unwrap_or_else(|e| panic!("{prop}: run Blood scene: {e:#}"));
    out.assert_ok(prop);
}

pub fn open_blend(sb: &Sandbox, session: &str, prop: &str, blend_path: &Path) {
    let out = sb
        .ba_json(session, "session.open", &json!({ "path": path_str(blend_path) }))
        .unwrap_or_else(|e| panic!("{prop}: session.open {}: {e:#}", blend_path.display()));
    out.assert_ok(prop);
}

// ---------------------------------------------------------------------------
// Farm admin, pairing, cloud invite & status helpers
// ---------------------------------------------------------------------------

pub fn trust_dir(node: &FarmNode) -> PathBuf {
    node.sb.config_home.join("baku")
}

pub fn farm_path(sb: &Sandbox, name: &str) -> PathBuf {
    sb.runtime_dir.join("farm").join(name)
}

pub fn admin_cmd(sb: &Sandbox, args: &[&str]) -> CmdOut {
    let mut cmd = sb.daemon_cmd();
    cmd.arg("--farm-admin").args(args);
    run_command(cmd, None, Duration::from_secs(35))
        .unwrap_or_else(|e| panic!("spawn --farm-admin {args:?}: {e:#}"))
}

/// Call `ba-daemon --farm-admin id` (worker/fresh installs ONLY; calling it on
/// a home-only install creates the secondary dual-role worker store).
pub fn admin_id(sb: &Sandbox) -> (String, bool) {
    let out = admin_cmd(sb, &["id"]);
    out.assert_ok("farm-admin id");
    let mut words = out.stdout.split_whitespace();
    let id = words.next().unwrap_or_default().to_owned();
    let paired = match words.next() {
        None => false,
        Some("paired") => true,
        Some(other) => panic!("unexpected --farm-admin id token {other:?}: {}", out.summary()),
    };
    assert!(words.next().is_none(), "extra --farm-admin id tokens: {}", out.summary());
    assert!(is_lower_hex(&id, 64), "expected 64-hex id: {}", out.summary());
    (id, paired)
}

pub fn host_ticket(home: &FarmNode, session: &str, worker_id: &str) -> CmdOut {
    home.sb
        .ba_session(session, &["worker", "host", worker_id])
        .expect("run ba worker host")
}

/// Parse `(home_id, invite_id, expires_unix)` from `ba worker host` stderr.
pub fn parse_host_stderr(out: &CmdOut) -> (String, String, u64) {
    let mut home_id = None;
    let mut invite_id = None;
    let mut expires = None;
    for line in out.stderr.lines() {
        let words: Vec<&str> = line.split_whitespace().collect();
        if words.len() >= 2 && words[0] == "home" && is_lower_hex(words[1], 64) {
            home_id = Some(words[1].to_owned());
        }
        if words.len() >= 5
            && words[0] == "invite"
            && words[2] == "expires"
            && words[3] == "at"
            && is_lower_hex(words[1], 32)
            && let Ok(secs) = words[4].parse::<u64>()
        {
            invite_id = Some(words[1].to_owned());
            expires = Some(secs);
        }
    }
    (
        home_id.unwrap_or_else(|| panic!("missing home <64hex> in stderr:\n{}", out.summary())),
        invite_id.unwrap_or_else(|| panic!("missing invite <32hex> in stderr:\n{}", out.summary())),
        expires.unwrap_or_else(|| panic!("missing invite expiry in stderr:\n{}", out.summary())),
    )
}

pub fn join_stdin(worker: &FarmNode, ticket: &str) -> CmdOut {
    let mut buf = ticket.as_bytes().to_vec();
    buf.push(b'\n');
    worker
        .sb
        .ba_stdin(&["worker", "join", "-"], &buf)
        .expect("run ba worker join -")
}

/// Issue a single-use cloud/ephemeral invitation on `home` for `session`.
/// Returns `(invite_id_32hex, token)`.
pub fn invite_cloud(home: &FarmNode, session: &str, lifetime_s: u64, prop: &str) -> (String, String) {
    let lt = lifetime_s.to_string();
    let out = home
        .sb
        .ba_session(session, &["worker", "invite", "--lifetime", &lt])
        .unwrap_or_else(|e| panic!("{prop}: run ba worker invite: {e:#}"));
    out.assert_ok(prop);
    let token = out.stdout.trim().to_owned();
    assert!(!token.is_empty(), "{prop}: empty invite token\n{}", out.summary());
    let invite_id = out
        .stderr
        .lines()
        .find_map(|line| {
            let mut w = line.split_whitespace();
            if w.next() == Some("invite")
                && let Some(id) = w.next()
                && is_lower_hex(id, 32)
            {
                Some(id.to_owned())
            } else {
                None
            }
        })
        .unwrap_or_else(|| panic!("{prop}: missing invite id in stderr:\n{}", out.summary()));
    (invite_id, token)
}

/// Query `ba-daemon --farm-admin inspect <invite_id>` (returns trimmed state).
pub fn inspect_invite(home: &FarmNode, invite_id: &str) -> String {
    let out = admin_cmd(&home.sb, &["inspect", invite_id]);
    out.assert_ok("farm-admin inspect");
    out.stdout.trim().to_owned()
}

pub fn wait_invite_state(
    home: &FarmNode,
    invite_id: &str,
    timeout: Duration,
    prop: &str,
    mut pred: impl FnMut(&str) -> bool,
) -> String {
    let mut last = String::new();
    wait_until_some(
        timeout,
        Duration::from_millis(40),
        &format!("{prop}: invite {invite_id} state"),
        || {
            let out = admin_cmd(&home.sb, &["inspect", invite_id]);
            if !out.success() {
                last = format!("err: {}", out.stderr.trim());
                return None;
            }
            let st = out.stdout.trim().to_owned();
            last.clone_from(&st);
            pred(&st).then_some(st)
        },
    )
    .unwrap_or_else(|e| panic!("{prop}: {e:#} (last={last:?})\n{}", home.dump_logs()))
}

pub fn farm_worker<'a>(status: &'a Value, id: &str) -> Option<&'a Value> {
    status
        .pointer("/farm/workers")
        .and_then(Value::as_array)?
        .iter()
        .find(|w| w.get("id").and_then(Value::as_str) == Some(id))
}

pub fn farm_job<'a>(status: &'a Value, job_id: &str) -> Option<&'a Value> {
    status
        .pointer("/farm/jobs")
        .and_then(Value::as_array)?
        .iter()
        .find(|j| j.get("job").and_then(Value::as_str) == Some(job_id))
}

fn job_row_fingerprint(j: &Value) -> String {
    let mut copy = j.clone();
    if let Some(obj) = copy.as_object_mut() {
        // Only index 0 retains `provenance` in `ba status`; strip it so a
        // completed row's fingerprint stays stable as newer jobs arrive.
        obj.remove("provenance");
    }
    blake3::hash(copy.to_string().as_bytes()).to_hex().to_string()
}

/// Snapshot currently visible `/farm/jobs` entries so `wait_new_complete_job`
/// (and equality checks like `farm_job_ids(home) == before`) work for BOTH
/// background jobs (`job: "<id>"`) and foreground jobs (`job: null`).
pub fn farm_job_ids(home: &FarmNode) -> BTreeSet<String> {
    let mut out = BTreeSet::new();
    let Ok(st) = home.status() else {
        return out;
    };
    let Some(arr) = st.pointer("/farm/jobs").and_then(Value::as_array) else {
        return out;
    };
    let mut counts: BTreeMap<String, usize> = BTreeMap::new();
    let mut seq_fp = blake3::Hasher::new();
    let mut has_fg = false;
    for j in arr {
        if let Some(id) = j.get("job").and_then(Value::as_str) {
            out.insert(id.to_owned());
        } else {
            let fp = job_row_fingerprint(j);
            let n = counts.entry(fp.clone()).or_insert(0);
            *n += 1;
            out.insert(format!("__fg:{fp}:{}", *n));
            // Hash only completed foreground rows so an in-flight row cannot
            // shift the completed-history sequence before it finishes.
            if j.get("stage").and_then(Value::as_str) == Some("complete") {
                has_fg = true;
                seq_fp.update(fp.as_bytes());
            }
        }
    }
    if has_fg {
        out.insert(format!("__fg_seq:{}", seq_fp.finalize().to_hex()));
    }
    out
}

pub fn wait_farm_job(
    home: &FarmNode,
    timeout: Duration,
    desc: &str,
    prop: &str,
    mut pred: impl FnMut(&Value) -> bool,
) -> Value {
    let mut last = String::new();
    wait_until_some(timeout, Duration::from_millis(40), desc, || {
        let st = home.status().ok()?;
        let jobs = st.pointer("/farm/jobs").and_then(Value::as_array)?;
        last = Value::Array(jobs.clone()).to_string();
        jobs.iter().find(|j| pred(j)).cloned()
    })
    .unwrap_or_else(|e| panic!("{prop}: {desc}: {e:#}\nlast_jobs={last}\n{}", home.dump_logs()))
}

/// Wait for a newly completed farm job matching `session` and not in `seen_ids`.
/// Handles both background jobs (`job: "<id>"`) and foreground jobs (`job: null`,
/// pushed to the front of the broker's completed history).
pub fn wait_new_complete_job(
    home: &FarmNode,
    session: &str,
    seen_ids: &BTreeSet<String>,
    timeout: Duration,
    prop: &str,
) -> Value {
    let mut last = String::new();
    let desc = format!("new complete job for session {session}");
    wait_until_some(timeout, Duration::from_millis(40), &desc, || {
        let st = home.status().ok()?;
        let jobs = st.pointer("/farm/jobs").and_then(Value::as_array)?;
        last = Value::Array(jobs.clone()).to_string();
        // 1. Prefer an unseen background job with an explicit `job` string ID.
        for j in jobs {
            if j.get("session").and_then(Value::as_str) == Some(session)
                && j.get("stage").and_then(Value::as_str) == Some("complete")
                && let Some(id) = j.get("job").and_then(Value::as_str)
                && !seen_ids.contains(id)
            {
                return Some(j.clone());
            }
        }
        // 2. For foreground jobs (`job: null`), count occurrences of each row
        //    fingerprint and return the newest (first in `history`) whose
        //    multiplicity increased or whose ordered foreground sequence shifted.
        let mut totals: BTreeMap<String, usize> = BTreeMap::new();
        let mut seq_fp = blake3::Hasher::new();
        let mut has_complete_fg = false;
        for j in jobs {
            if j.get("job").and_then(Value::as_str).is_none()
                && j.get("stage").and_then(Value::as_str) == Some("complete")
            {
                has_complete_fg = true;
                let fp = job_row_fingerprint(j);
                *totals.entry(fp.clone()).or_insert(0) += 1;
                seq_fp.update(fp.as_bytes());
            }
        }
        let seq_tag = format!("__fg_seq:{}", seq_fp.finalize().to_hex());
        let seq_changed = has_complete_fg && !seen_ids.contains(&seq_tag);
        for j in jobs {
            if j.get("session").and_then(Value::as_str) == Some(session)
                && j.get("stage").and_then(Value::as_str) == Some("complete")
                && j.get("job").and_then(Value::as_str).is_none()
            {
                let fp = job_row_fingerprint(j);
                let total = totals.get(&fp).copied().unwrap_or(0);
                if !seen_ids.contains(&format!("__fg:{fp}:{total}")) {
                    return Some(j.clone());
                }
            }
        }
        if seq_changed {
            for j in jobs {
                if j.get("session").and_then(Value::as_str) == Some(session)
                    && j.get("stage").and_then(Value::as_str) == Some("complete")
                    && j.get("job").and_then(Value::as_str).is_none()
                {
                    return Some(j.clone());
                }
            }
        }
        None
    })
    .unwrap_or_else(|e| panic!("{prop}: {desc}: {e:#}\nlast_jobs={last}\n{}", home.dump_logs()))
}

pub fn wait_worker_state(
    home: &FarmNode,
    wid: &str,
    timeout: Duration,
    desc: &str,
    prop: &str,
    mut pred: impl FnMut(Option<&Value>) -> bool,
) -> Value {
    home.wait_status(timeout, desc, |st| pred(farm_worker(st, wid)))
        .unwrap_or_else(|e| panic!("{prop}: {desc}: {e:#}\n{}", home.dump_logs()))
}

pub fn wait_worker_idle(home: &FarmNode, wid: &str, timeout: Duration, prop: &str) -> Value {
    wait_worker_state(
        home,
        wid,
        timeout,
        &format!("worker {wid} idle"),
        prop,
        |w| w.is_some_and(|row| row.get("state").and_then(Value::as_str) == Some("idle")),
    )
}

pub fn wait_worker_not_idle(home: &FarmNode, wid: &str, timeout: Duration, prop: &str) -> Value {
    wait_worker_state(
        home,
        wid,
        timeout,
        &format!("worker {wid} not idle"),
        prop,
        |w| w.is_none_or(|row| row.get("state").and_then(Value::as_str) != Some("idle")),
    )
}

pub fn wait_lock_held(path: &Path, timeout: Duration, prop: &str) {
    wait_until(
        timeout,
        Duration::from_millis(20),
        &format!("lock held {}", path.display()),
        || is_flock_held(path),
    )
    .unwrap_or_else(|e| panic!("{prop}: {e:#}"));
}

pub fn submit_bg_sequence(sb: &Sandbox, session: &str, mut params: Value, prop: &str) -> String {
    params["background"] = json!(true);
    let out = sb
        .ba_json(session, "render.sequence", &params)
        .unwrap_or_else(|e| panic!("{prop}: submit render.sequence: {e:#}"));
    let val = ok_json(&out, prop);
    val.get("job_id")
        .and_then(Value::as_str)
        .unwrap_or_else(|| panic!("{prop}: missing job_id in {val}"))
        .to_owned()
}

pub fn wait_job(sb: &Sandbox, session: &str, job_id: &str, timeout_ms: u64, prop: &str) -> Value {
    let mut cmd = sb.ba_cmd();
    let payload = json!({ "job_id": job_id, "timeout_ms": timeout_ms }).to_string();
    cmd.args(["--session", session, "job.wait", "--json", &payload]);
    let wall = Duration::from_millis(timeout_ms) + Duration::from_secs(20);
    let out = run_command(cmd, None, wall)
        .unwrap_or_else(|e| panic!("{prop}: job.wait {job_id}: {e:#}"));
    ok_json(&out, prop)
}

pub fn cancel_job(sb: &Sandbox, session: &str, job_id: &str, prop: &str) -> Value {
    let out = sb
        .ba_json(session, "job.cancel", &json!({ "job_id": job_id }))
        .unwrap_or_else(|e| panic!("{prop}: job.cancel {job_id}: {e:#}"));
    ok_json(&out, prop)
}

// ---------------------------------------------------------------------------
// ABI-identical, per-node-tunable Cycles worker wrapper
// ---------------------------------------------------------------------------

/// A temporary Cycles runtime directory whose `ba-cycles-worker` wrapper has
/// identical bytes across every node in a cluster (preserving identical native
/// ABI and profile digests) while reading per-node delay and recording
/// invocation counts under each node's own `BAKU_RUNTIME_DIR`.
pub struct SlowCyclesRuntime {
    pub dir: tempfile::TempDir,
    pub bins: Bins,
}

impl SlowCyclesRuntime {
    pub fn new(real_worker: &Path, default_delay_s: f64, tag: &str) -> Result<Self> {
        let base = Bins::locate()?;
        Self::from_bins(base, real_worker, default_delay_s, tag)
    }

    pub fn from_bins(
        base: &Bins,
        real_worker: &Path,
        default_delay_s: f64,
        tag: &str,
    ) -> Result<Self> {
        let real = fs::canonicalize(real_worker)
            .with_context(|| format!("canonicalize {}", real_worker.display()))?;
        let real_dir = real.parent().context("cycles worker has no parent dir")?;
        let dir = tempfile::Builder::new()
            .prefix(&format!("cw-{tag}-"))
            .tempdir_in(&base.tmp_base)
            .context("create cycles wrapper dir")?;
        let root = fs::canonicalize(dir.path()).unwrap_or_else(|_| dir.path().to_path_buf());

        for entry in fs::read_dir(real_dir)? {
            let entry = entry?;
            let name = entry.file_name();
            if name == "ba-cycles-worker" {
                continue;
            }
            symlink(entry.path(), root.join(name))?;
        }
        let ocio = root.join("colormanagement").join("config.ocio");
        ensure!(
            ocio.is_file(),
            "wrapped Cycles runtime missing colormanagement/config.ocio at {}",
            ocio.display()
        );

        let wrapper = root.join("ba-cycles-worker");
        let real_q = real.to_string_lossy().replace('\'', "'\\''");
        let default_s = format!("{:.3}", default_delay_s.max(0.0));
        let script = format!(
            r#"#!/bin/sh
PATH="/usr/bin:/bin:${{PATH:-}}"
export PATH
case "${{1:-}}" in
  --version|--help|--list-devices|--features) exec '{real_q}' "$@" ;;
esac
record_inv() {{
  if [ -n "${{BAKU_RUNTIME_DIR:-}}" ] && [ -d "$BAKU_RUNTIME_DIR" ]; then
    printf '1 %s\n' "$*" >> "$BAKU_RUNTIME_DIR/cycles-invocations" 2>/dev/null || true
  fi
}}
check_fail() {{
  if [ -n "${{BAKU_RUNTIME_DIR:-}}" ] && [ -f "$BAKU_RUNTIME_DIR/cycles-fail" ]; then
    printf 'injected cycles worker failure\n' >&2
    return 1
  fi
  return 0
}}
apply_delay() {{
  d='{default_s}'
  if [ -n "${{BAKU_RUNTIME_DIR:-}}" ] && [ -f "$BAKU_RUNTIME_DIR/cycles-delay-s" ]; then
    read -r rd < "$BAKU_RUNTIME_DIR/cycles-delay-s" 2>/dev/null || rd=""
    if [ -n "$rd" ]; then d="$rd"; fi
  fi
  case "$d" in
    ""|0|0.0|0.00|0.000) ;;
    *) sleep "$d" ;;
  esac
}}
# Warm render children (Linux single-offer pool, macOS Metal) keep one
# `--serve stdio` process alive across frames; apply delay and failure
# injection per JSON render request line as well as on startup.
if [ "${{1:-}}" = "--serve" ] && [ "${{2:-}}" = "stdio" ]; then
  record_inv "$@"
  check_fail || exit 1
  fifo="${{TMPDIR:-/tmp}}/ba-cw-$$.fifo"
  rm -f "$fifo"
  mkfifo "$fifo" || exit 1
  '{real_q}' "$@" < "$fifo" &
  wpid=$!
  trap 'exec 3>&- 2>/dev/null || true; kill -9 "$wpid" 2>/dev/null || true; rm -f "$fifo"' EXIT INT TERM HUP
  exec 3>"$fifo"
  rm -f "$fifo"
  while IFS= read -r line; do
    case "$line" in
      *'"bsg_path"'*)
        record_inv "$@"
        check_fail || exit 1
        apply_delay
        check_fail || exit 1
        ;;
    esac
    printf '%s\n' "$line" >&3 || break
  done
  exec 3>&-
  trap - EXIT INT TERM HUP
  wait "$wpid"
  exit $?
fi
record_inv "$@"
check_fail || exit 1
apply_delay
check_fail || exit 1
exec '{real_q}' "$@"
"#
        );
        fs::write(&wrapper, script)?;
        fs::set_permissions(&wrapper, fs::Permissions::from_mode(0o755))?;

        let mut bins = base.clone();
        bins.cycles_worker = Some(wrapper);
        bins.ocio_config = Some(ocio);
        Ok(Self { dir, bins })
    }
}

/// Set (or clear when `secs <= 0.0`) the per-invocation Cycles delay for `sb`.
/// Call after `pair_all` so startup probes remain instant.
pub fn set_node_cycles_delay(sb: &Sandbox, secs: f64) {
    let path = sb.runtime_dir.join("cycles-delay-s");
    if secs <= 0.0 {
        let _ = fs::write(&path, "0\n");
    } else {
        let _ = fs::write(&path, format!("{secs:.3}\n"));
    }
}

pub fn set_node_cycles_fail(sb: &Sandbox, fail: bool) {
    let path = sb.runtime_dir.join("cycles-fail");
    if fail {
        let _ = fs::write(&path, "1\n");
    } else {
        let _ = fs::remove_file(&path);
    }
}

pub fn node_cycles_invocations(sb: &Sandbox) -> usize {
    fs::read_to_string(sb.runtime_dir.join("cycles-invocations"))
        .map(|s| s.lines().filter(|l| !l.trim().is_empty()).count())
        .unwrap_or(0)
}

pub fn clear_node_cycles_invocations(sb: &Sandbox) {
    let _ = fs::remove_file(sb.runtime_dir.join("cycles-invocations"));
}

// ---------------------------------------------------------------------------
// Strictly sandbox-scoped process inspection & RAII signal guards (macOS+Linux)
// ---------------------------------------------------------------------------

pub fn sandbox_pids(sb: &Sandbox) -> Vec<u32> {
    pids_with_runtime_env(&sb.runtime_dir)
}

pub fn pid_command(pid: u32) -> String {
    let Ok(out) = Command::new("ps")
        .args(["-ww", "-p", &pid.to_string(), "-o", "command="])
        .stdin(Stdio::null())
        .stderr(Stdio::null())
        .output()
    else {
        return String::new();
    };
    String::from_utf8_lossy(&out.stdout).trim().to_owned()
}

pub fn pid_stat(pid: u32) -> String {
    let Ok(out) = Command::new("ps")
        .args(["-p", &pid.to_string(), "-o", "stat="])
        .stdin(Stdio::null())
        .stderr(Stdio::null())
        .output()
    else {
        return String::new();
    };
    String::from_utf8_lossy(&out.stdout).trim().to_owned()
}

pub fn is_pid_stopped(pid: u32) -> bool {
    pid_stat(pid).starts_with('T')
}

pub fn is_pid_zombie(pid: u32) -> bool {
    pid_stat(pid).starts_with('Z')
}

pub fn wait_pid_stopped(pid: u32, timeout: Duration, prop: &str) {
    wait_until(
        timeout,
        Duration::from_millis(15),
        &format!("pid {pid} stopped"),
        || is_pid_stopped(pid),
    )
    .unwrap_or_else(|e| panic!("{prop}: {e:#} (stat={:?})", pid_stat(pid)));
}

pub fn wait_pid_dead(pid: u32, timeout: Duration, prop: &str) {
    wait_until(
        timeout,
        Duration::from_millis(20),
        &format!("pid {pid} exited"),
        || !process_alive(pid),
    )
    .unwrap_or_else(|e| {
        panic!(
            "{prop}: {e:#} (stat={:?}, cmd={:?})",
            pid_stat(pid),
            pid_command(pid)
        )
    });
}

/// Broker PIDs holding a lock inside `node.sb.runtime_dir/farm/` whose command
/// line matches `ba-daemon` and `role_flag` (e.g. `"--farm-worker"` or `"--farm-home"`).
pub fn verified_broker_pids(node: &FarmNode, role_flag: &str) -> Vec<u32> {
    node.broker_pids()
        .into_iter()
        .filter(|&pid| {
            let cmd = pid_command(pid);
            (cmd.contains("daemon serve") || cmd.contains("daemon\0serve") || cmd.contains("ba-daemon")) && cmd.contains(role_flag)
        })
        .collect()
}

/// Live `ba-daemon --render-child` PIDs strictly owning `node.sb.runtime_dir`.
pub fn render_child_pids(node: &FarmNode) -> Vec<u32> {
    sandbox_pids(&node.sb)
        .into_iter()
        .filter(|&pid| pid_command(pid).contains("--render-child"))
        .collect()
}

/// Live `ba-cycles-worker` PIDs strictly owning `node.sb.runtime_dir`.
pub fn cycles_worker_pids(node: &FarmNode) -> Vec<u32> {
    sandbox_pids(&node.sb)
        .into_iter()
        .filter(|&pid| pid_command(pid).contains("ba-cycles-worker"))
        .collect()
}

/// Return `pid`'s parent PID via `ps`, or `None` if unavailable.
pub fn pid_ppid(pid: u32) -> Option<u32> {
    let out = Command::new("ps")
        .args(["-p", &pid.to_string(), "-o", "ppid="])
        .stdin(Stdio::null())
        .stderr(Stdio::null())
        .output()
        .ok()?;
    String::from_utf8_lossy(&out.stdout).trim().parse::<u32>().ok()
}

/// Live session-daemon PIDs holding `<rt>/sessions/*.lock` on `node`.
fn live_session_daemon_pids(node: &FarmNode) -> BTreeSet<u32> {
    let mut out = BTreeSet::new();
    let dir = node.sb.runtime_dir.join("sessions");
    if let Ok(entries) = fs::read_dir(dir) {
        for e in entries.flatten() {
            let p = e.path();
            if p.extension().and_then(|x| x.to_str()) == Some("lock") {
                for pid in ba_tear_bb::locks::lock_holder_pids(&p) {
                    out.insert(pid);
                }
            }
        }
    }
    out
}

/// Assert `node` has zero leftover `ba-daemon --render-child` processes and
/// zero orphaned `ba-cycles-worker` processes. A warm `ba-cycles-worker --serve`
/// whose parent is a still-live authoring session daemon on `node` is expected
/// (it exits when that session shuts down); any `ba-cycles-worker` on a worker
/// node or reparented after a session/broker kill is flagged as a leak.
pub fn assert_no_render_children(node: &FarmNode, timeout: Duration, prop: &str) {
    let mut last = Vec::new();
    wait_until(
        timeout,
        Duration::from_millis(40),
        &format!("no render children on {}", node.name),
        || {
            let mut pids = render_child_pids(node);
            let live_sessions = live_session_daemon_pids(node);
            for cpid in cycles_worker_pids(node) {
                let owned_by_live_session = !live_sessions.is_empty()
                    && pid_command(cpid).contains("--serve")
                    && pid_ppid(cpid).is_some_and(|ppid| {
                        live_sessions.contains(&ppid)
                            || (pid_command(ppid).contains("ba-cycles-worker")
                                && pid_command(ppid).contains("--serve")
                                && pid_ppid(ppid).is_some_and(|gp| live_sessions.contains(&gp)))
                    });
                if !owned_by_live_session {
                    pids.push(cpid);
                }
            }
            pids.sort_unstable();
            pids.dedup();
            last = pids;
            last.is_empty()
        },
    )
    .unwrap_or_else(|e| {
        let desc: Vec<String> = last
            .iter()
            .map(|&p| {
                format!(
                    "{p} (ppid={:?}) [{}] {}",
                    pid_ppid(p),
                    pid_stat(p),
                    pid_command(p)
                )
            })
            .collect();
        panic!("{prop}: {e:#}; leftover={desc:?}");
    });
}

pub fn assert_no_sandbox_procs(sb: &Sandbox, timeout: Duration, prop: &str) {
    let mut last = Vec::new();
    wait_until(
        timeout,
        Duration::from_millis(40),
        &format!("no live processes in sandbox {}", sb.id),
        || {
            last = sandbox_pids(sb);
            last.is_empty()
        },
    )
    .unwrap_or_else(|e| {
        let desc: Vec<String> = last
            .iter()
            .map(|&p| format!("{p} [{}] {}", pid_stat(p), pid_command(p)))
            .collect();
        panic!("{prop}: {e:#}; leftover={desc:?}");
    });
}

/// RAII guard for `SIGSTOP`-frozen sandbox processes. Always verifies ownership
/// inside `sb` before stopping, and always sends `SIGCONT` (and `SIGKILL` if
/// `kill_on_drop` is true) on `Drop` so panics never leave frozen processes.
pub struct StoppedGuard {
    pids: Vec<u32>,
    kill_on_drop: bool,
}

impl StoppedGuard {
    pub fn new(kill_on_drop: bool) -> Self {
        Self {
            pids: Vec::new(),
            kill_on_drop,
        }
    }

    /// Freeze `pid` after verifying it belongs to `sb` (either by
    /// `BAKU_RUNTIME_DIR` env or by holding a lock under `sb.runtime_dir`).
    pub fn stop(&mut self, sb: &Sandbox, pid: u32) -> Result<()> {
        let owned = sandbox_pids(sb).contains(&pid);
        ensure!(
            owned,
            "refusing to SIGSTOP pid {pid}: not owned by sandbox {}",
            sb.runtime_dir.display()
        );
        ensure!(
            send_signal(pid, libc::SIGSTOP),
            "SIGSTOP failed for pid {pid}"
        );
        if !self.pids.contains(&pid) {
            self.pids.push(pid);
        }
        Ok(())
    }

    pub fn pids(&self) -> &[u32] {
        &self.pids
    }

    /// Thaw all currently stopped PIDs and clear the guard.
    pub fn thaw_all(&mut self) {
        for pid in self.pids.drain(..) {
            let _ = send_signal(pid, libc::SIGCONT);
        }
    }
}

impl Drop for StoppedGuard {
    fn drop(&mut self) {
        for pid in self.pids.drain(..) {
            let _ = send_signal(pid, libc::SIGCONT);
            if self.kill_on_drop {
                let _ = send_signal(pid, libc::SIGKILL);
            }
        }
    }
}

/// RAII wrapper around a spawned foreground `Child` in its own process group.
pub struct ChildGuard {
    pub child: Child,
    pub pid: u32,
    pub stdout_path: PathBuf,
    pub stderr_path: PathBuf,
    reaped: Option<ExitStatus>,
}

impl ChildGuard {
    pub fn spawn(mut cmd: Command, log_dir: &Path, tag: &str) -> Result<Self> {
        fs::create_dir_all(log_dir)?;
        let stdout_path = log_dir.join(format!("{tag}.out"));
        let stderr_path = log_dir.join(format!("{tag}.err"));
        let out_f = File::create(&stdout_path)?;
        let err_f = File::create(&stderr_path)?;
        cmd.stdin(Stdio::null())
            .stdout(Stdio::from(out_f))
            .stderr(Stdio::from(err_f))
            .process_group(0);
        let child = cmd.spawn().with_context(|| format!("spawn {tag}"))?;
        let pid = child.id();
        Ok(Self {
            child,
            pid,
            stdout_path,
            stderr_path,
            reaped: None,
        })
    }

    pub fn try_wait(&mut self) -> Option<ExitStatus> {
        if self.reaped.is_some() {
            return self.reaped;
        }
        if let Ok(Some(st)) = self.child.try_wait() {
            self.reaped = Some(st);
        }
        self.reaped
    }

    pub fn wait_exit(&mut self, timeout: Duration) -> Result<ExitStatus> {
        wait_until_some(timeout, Duration::from_millis(25), "child exit", || {
            self.try_wait()
        })
    }

    pub fn signal(&self, sig: i32) -> bool {
        if self.reaped.is_some() {
            return false;
        }
        send_signal(self.pid, sig)
    }

    pub fn kill_group(&mut self) {
        if self.reaped.is_none()
            && let Ok(pgid) = i32::try_from(self.pid)
            && pgid > 1
        {
            // SAFETY: `child` leads its own process group and has not been reaped.
            unsafe {
                libc::killpg(pgid, libc::SIGCONT);
                libc::killpg(pgid, libc::SIGKILL);
            }
        }
        if self.reaped.is_none() {
            self.reaped = self.child.wait().ok();
        }
    }

    pub fn stdout_text(&self) -> String {
        fs::read_to_string(&self.stdout_path).unwrap_or_default()
    }

    pub fn stderr_text(&self) -> String {
        fs::read_to_string(&self.stderr_path).unwrap_or_default()
    }
}

impl Drop for ChildGuard {
    fn drop(&mut self) {
        self.kill_group();
    }
}

/// Spawn `ba worker join --token --ephemeral` with `BAKU_JOIN_TOKEN` inside `sb`.
pub fn spawn_ephemeral(sb: &Sandbox, token: &str, tag: &str) -> Result<ChildGuard> {
    let mut cmd = sb.ba_cmd();
    cmd.args(["worker", "join", "--token", "--ephemeral"])
        .env("BAKU_JOIN_TOKEN", token);
    ChildGuard::spawn(cmd, &sb.logs_dir, tag)
}

/// Kill `node`'s broker with `SIGKILL` and wait for its lock files to release.
pub fn kill_broker_hard(node: &FarmNode, prop: &str) -> Vec<u32> {
    let locks = node.broker_lock_paths();
    let pids = node.kill_broker(libc::SIGKILL);
    assert!(
        !pids.is_empty(),
        "{prop}: expected live broker lock holder on {}",
        node.name
    );
    for lock in &locks {
        assert!(
            wait_lock_gone(lock, Duration::from_secs(10)),
            "{prop}: broker lock {} still held after SIGKILL",
            lock.display()
        );
    }
    pids
}

/// Restart `cluster.workers[idx]` cleanly (optionally wiping `state_dir/farm/cache`)
/// and wait for it to return `idle` on `cluster.home`.
pub fn restart_worker(cluster: &FarmCluster, idx: usize, wipe_cache: bool, prop: &str) -> u32 {
    let worker = &cluster.workers[idx];
    let _ = worker.kill_broker(libc::SIGKILL);
    if wipe_cache {
        let cache = worker.sb.state_dir.join("farm/cache");
        if cache.exists() {
            fs::remove_dir_all(&cache)
                .unwrap_or_else(|e| panic!("{prop}: wipe worker cache: {e:#}"));
        }
    }
    let pid = worker
        .resume_worker(&[])
        .unwrap_or_else(|e| panic!("{prop}: resume worker {idx}: {e:#}"));
    wait_worker_idle(&cluster.home, &cluster.worker_ids[idx], BOOT_WAIT, prop);
    pid
}

// ---------------------------------------------------------------------------
// Frame, output directory & image oracles
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FrameMeta {
    pub len: u64,
    pub ino: u64,
    pub mtime_ns: i128,
    pub blake3: String,
    pub sha256: String,
}

pub fn frame_meta(path: &Path) -> Result<FrameMeta> {
    let m = fs::metadata(path).with_context(|| format!("stat {}", path.display()))?;
    let mtime_ns = i128::from(m.mtime()) * 1_000_000_000 + i128::from(m.mtime_nsec());
    Ok(FrameMeta {
        len: m.len(),
        ino: m.ino(),
        mtime_ns,
        blake3: file_blake3(path)?,
        sha256: file_sha256(path)?,
    })
}

pub fn snapshot_pngs(dir: &Path) -> BTreeMap<String, FrameMeta> {
    let mut out = BTreeMap::new();
    let Ok(entries) = fs::read_dir(dir) else {
        return out;
    };
    for e in entries.flatten() {
        let name = e.file_name().to_string_lossy().into_owned();
        if !name.starts_with('.')
            && name.ends_with(".png")
            && let Ok(meta) = frame_meta(&e.path())
        {
            out.insert(name, meta);
        }
    }
    out
}

pub fn check_png(path: &Path, width: u32, height: u32, prop: &str) -> ImageStats {
    let stats = read_image(path)
        .unwrap_or_else(|e| panic!("{prop}: {} is not a valid PNG: {e:#}", path.display()));
    assert_eq!(
        (stats.width, stats.height),
        (width, height),
        "{prop}: {} dimensions",
        path.display()
    );
    assert!(
        stats.mean_luma > 0.1,
        "{prop}: {} is blank/black (mean_luma={})",
        path.display(),
        stats.mean_luma
    );
    assert!(
        stats.luma_stddev > 0.5,
        "{prop}: {} lacks variance (stddev={})",
        path.display(),
        stats.luma_stddev
    );
    stats
}

pub fn assert_parity(a: &ImageStats, b: &ImageStats, max_mae: f64, prop: &str) {
    let diff = image_diff(a, b).unwrap_or_else(|e| panic!("{prop}: image_diff: {e:#}"));
    assert!(
        diff.mae <= max_mae,
        "{prop}: image parity exceeded: mae={:.3} > {max_mae:.3} (max_err={}, changed_frac={:.4})",
        diff.mae,
        diff.max_err,
        diff.changed_frac
    );
}

pub fn dir_entries(dir: &Path) -> Vec<String> {
    let mut names: Vec<String> = fs::read_dir(dir)
        .map(|it| {
            it.flatten()
                .map(|e| e.file_name().to_string_lossy().into_owned())
                .collect()
        })
        .unwrap_or_default();
    names.sort();
    names
}

pub fn frame_names(frames: &[i32], ext: &str) -> Vec<String> {
    let mut names: Vec<String> = frames
        .iter()
        .map(|f| format!("frame_{f:04}.{ext}"))
        .collect();
    names.sort();
    names
}

pub fn assert_no_temp(entries: &[String], prop: &str) {
    for name in entries {
        assert!(
            !name.contains(".part") && !name.ends_with(".tmp") && !name.starts_with(".tmp"),
            "{prop}: stray temporary file {name} in {entries:?}"
        );
    }
}

pub fn assert_files(dir: &Path, expected: &[String], prop: &str) {
    let entries = dir_entries(dir);
    assert_no_temp(&entries, prop);
    assert!(
        !entries.iter().any(|n| n == RESUME_SIDECAR),
        "{prop}: resume sidecar survived completion in {}: {entries:?}",
        dir.display()
    );
    assert_eq!(entries, expected, "{prop}: output set in {}", dir.display());
}

/// Write a deterministic, poorly-compressible RGBA PNG tinted toward `tint`
/// (useful for multi-MiB CAS / single-upload / P2P fan-out tests).
pub fn write_noise_png(path: &Path, w: u32, h: u32, seed: u64, tint: [u8; 3]) -> Result<()> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    let mut state = seed ^ 0x9e37_79b9_7f4a_7c15;
    let mut next_u8 = || -> u8 {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        (state >> 24) as u8
    };
    let mut buf = vec![0u8; (w as usize) * (h as usize) * 4];
    for px in buf.as_chunks_mut::<4>().0 {
        px[0] = ((u16::from(tint[0]) * 3 + u16::from(next_u8())) / 4) as u8;
        px[1] = ((u16::from(tint[1]) * 3 + u16::from(next_u8())) / 4) as u8;
        px[2] = ((u16::from(tint[2]) * 3 + u16::from(next_u8())) / 4) as u8;
        px[3] = 255;
    }
    let file = OpenOptions::new()
        .create(true)
        .truncate(true)
        .write(true)
        .open(path)?;
    let enc = image::codecs::png::PngEncoder::new_with_quality(
        file,
        image::codecs::png::CompressionType::Fast,
        image::codecs::png::FilterType::NoFilter,
    );
    use image::ImageEncoder;
    enc.write_image(&buf, w, h, image::ExtendedColorType::Rgba8)?;
    Ok(())
}

// ---------------------------------------------------------------------------
// Filesystem, secret-scanning & shared-CAS helpers
// ---------------------------------------------------------------------------

/// Recursively collect regular files under `root` without following symlinks.
pub fn walk_regular_files(root: &Path) -> Vec<PathBuf> {
    let mut out = Vec::new();
    let mut stack = vec![root.to_path_buf()];
    while let Some(dir) = stack.pop() {
        let Ok(entries) = fs::read_dir(&dir) else {
            continue;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            let Ok(meta) = fs::symlink_metadata(&path) else {
                continue;
            };
            let ft = meta.file_type();
            if ft.is_dir() {
                stack.push(path);
            } else if ft.is_file() {
                out.push(path);
            }
        }
    }
    out.sort();
    out
}

pub fn file_contains(path: &Path, needle: &[u8]) -> bool {
    if needle.is_empty() {
        return false;
    }
    let Ok(mut f) = File::open(path) else {
        return false;
    };
    let chunk_cap = (512 * 1024).max(needle.len() * 2);
    let mut buf = vec![0u8; chunk_cap];
    let mut carry = 0usize;
    loop {
        let Ok(n) = f.read(&mut buf[carry..]) else {
            return false;
        };
        if n == 0 {
            return false;
        }
        let end = carry + n;
        if end >= needle.len() && buf[..end].windows(needle.len()).any(|w| w == needle) {
            return true;
        }
        carry = end.min(needle.len() - 1);
        buf.copy_within(end - carry..end, 0);
    }
}

pub fn find_files_containing(root: &Path, needle: &[u8]) -> Vec<PathBuf> {
    walk_regular_files(root)
        .into_iter()
        .filter(|p| file_contains(p, needle))
        .collect()
}

pub fn scan_no_secret(dirs: &[&Path], needles: &[&[u8]], allow_exact: &[&Path], prop: &str) {
    let allowed: BTreeSet<PathBuf> = allow_exact
        .iter()
        .map(|p| fs::canonicalize(p).unwrap_or_else(|_| (*p).to_path_buf()))
        .collect();
    for dir in dirs {
        for path in walk_regular_files(dir) {
            let canon = fs::canonicalize(&path).unwrap_or_else(|_| path.clone());
            if allowed.contains(&canon) {
                continue;
            }
            for needle in needles {
                if !needle.is_empty() && file_contains(&path, needle) {
                    panic!(
                        "{prop}: secret ({} bytes) leaked into {}",
                        needle.len(),
                        path.display()
                    );
                }
            }
        }
    }
}

pub fn assert_no_login_service(sb: &Sandbox, prop: &str) {
    for rel in [
        sb.home.join("Library/LaunchAgents"),
        sb.config_home.join("systemd/user"),
        sb.home.join(".config/systemd/user"),
    ] {
        let files = walk_regular_files(&rel);
        assert!(
            files.is_empty(),
            "{prop}: unexpected login service files in {}: {files:?}",
            rel.display()
        );
    }
}

/// Create a canonicalized mode-`0700` directory suitable for `BAKU_SHARED_CACHE_DIR`
/// (avoids macOS `/tmp` -> `/private/tmp` symlink-ancestor rejection).
pub fn make_shared_cas_dir(parent: &Path, name: &str) -> Result<PathBuf> {
    let dir = parent.join(name);
    mkdir_0700(&dir)?;
    fs::canonicalize(&dir).with_context(|| format!("canonicalize {}", dir.display()))
}

/// Validate Baku's documented `BAKU_SHARED_CACHE_DIR` `<2hex>/<64hex>.chunk`
/// layout (BLAKE3-verified, no leftover `.tmp.*` files).
pub fn check_shared_cas(root: &Path) -> Result<BTreeMap<String, Vec<u8>>, String> {
    let mut map = BTreeMap::new();
    for path in walk_regular_files(root) {
        let name = path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("")
            .to_owned();
        if name.starts_with(".tmp.") {
            return Err(format!("orphan shared CAS temp file {}", path.display()));
        }
        let Some(stem) = name.strip_suffix(".chunk") else {
            continue;
        };
        if !is_lower_hex(stem, 64) {
            return Err(format!("invalid shared CAS chunk name {name}"));
        }
        let bytes = fs::read(&path).map_err(|e| format!("read {}: {e}", path.display()))?;
        let actual = blake3::hash(&bytes).to_hex().to_string();
        if actual != stem {
            return Err(format!(
                "shared CAS chunk {} BLAKE3 mismatch: name {stem}, actual {actual}",
                path.display()
            ));
        }
        let bucket = path
            .parent()
            .and_then(|p| p.file_name())
            .and_then(|s| s.to_str())
            .unwrap_or("");
        if bucket != &actual[..2] {
            return Err(format!(
                "shared CAS chunk {} in bucket {bucket}, expected {}",
                path.display(),
                &actual[..2]
            ));
        }
        map.insert(actual, bytes);
    }
    Ok(map)
}

pub fn wait_shared_settled(root: &Path, prop: &str) -> BTreeMap<String, Vec<u8>> {
    let mut last_len = usize::MAX;
    let mut stable = 0u32;
    wait_until_some(
        Duration::from_secs(30),
        Duration::from_millis(50),
        &format!("{prop}: shared CAS settles"),
        || {
            let Ok(map) = check_shared_cas(root) else {
                stable = 0;
                last_len = usize::MAX;
                return None;
            };
            if map.is_empty() {
                stable = 0;
                last_len = 0;
                return None;
            }
            if map.len() == last_len {
                stable += 1;
            } else {
                last_len = map.len();
                stable = 0;
            }
            (stable >= 2).then_some(map)
        },
    )
    .unwrap_or_else(|e| panic!("{prop}: {e:#}"))
}

// ---------------------------------------------------------------------------
// GPU-enabled FarmCluster helper (shared GPU slot prefix)
// ---------------------------------------------------------------------------

pub struct GpuFarm {
    pub home: FarmNode,
    pub workers: Vec<FarmNode>,
    pub worker_ids: Vec<String>,
}

impl GpuFarm {
    pub fn new(label: &str, home_policy: &Value, worker_specs: &[(&str, &Value, bool)]) -> Result<Self> {
        let home = FarmNode::with_policy(
            label,
            "home",
            home_policy,
            SandboxOpts {
                gpu: true,
                ..SandboxOpts::default()
            },
        )?;
        let slot_prefix = home.sb.gpu_slot_prefix.clone();
        let mut workers = Vec::new();
        let mut worker_ids = Vec::new();
        for &(name, policy, gpu) in worker_specs {
            let node = FarmNode::with_policy(
                label,
                name,
                policy,
                SandboxOpts {
                    gpu,
                    gpu_slot_prefix: gpu.then(|| slot_prefix.clone()),
                    ..SandboxOpts::default()
                },
            )?;
            let id = node.id()?;
            workers.push(node);
            worker_ids.push(id);
        }
        Ok(Self {
            home,
            workers,
            worker_ids,
        })
    }

    pub fn pair_all(&self, session: &str, timeout: Duration) -> Result<()> {
        for (i, wid) in self.worker_ids.iter().enumerate() {
            let out = host_ticket(&self.home, session, wid);
            if !out.success() {
                bail!("worker host failed for w{i}: {}", out.summary());
            }
            let ticket = out.stdout.trim();
            if !ticket.is_empty() {
                let j = join_stdin(&self.workers[i], ticket);
                if !j.success() {
                    bail!("worker join failed for w{i}: {}", j.summary());
                }
            }
        }
        for wid in &self.worker_ids {
            self.home.wait_status(timeout, &format!("gpu worker {wid} idle"), |st| {
                farm_worker(st, wid)
                    .is_some_and(|w| w.get("state").and_then(Value::as_str) == Some("idle"))
            })?;
        }
        Ok(())
    }
}

impl Drop for GpuFarm {
    fn drop(&mut self) {
        for w in &self.workers {
            w.sb.stop_all();
        }
        self.home.sb.stop_all();
    }
}