//! M-BB-26: seeded, shrinkable Chaos Monkey model over a real paired LAN farm
//! cluster (home + workers + shared CAS). Drives sequence renders, worker
//! SIGKILL/SIGSTOP/resume/spawn/revoke, shared CAS corruption/self-heal,
//! background cancellation, home restart and reconciliation with strict
//! per-step liveness, output, job-ledger and zero-orphan oracles.

use anyhow::{Context, Result as AnyResult, ensure};
use ba_tear_bb::locks::{
    is_flock_held, pids_with_runtime_env, process_alive, send_signal,
};
use ba_tear_bb::oracles::read_image;
use ba_tear_bb::{
    AppTest, Bins, Choice, CmdOut, Ctx, FarmCluster, FarmNode, Sandbox, gpu_enabled,
    run_command, test, wait_until, wait_until_some,
};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::os::unix::fs::{PermissionsExt, symlink};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};
use tear_host::{ErasedTest, Failure, TestInfo, g};

const BUG: &str = "chaos-corrupt-completed-frame";
const PROP: &str = "M-BB-26";
const SESSION: &str = "monkey";
const FRAME_W: u32 = 128;
const FRAME_H: u32 = 128;
const MAX_ACTIVE: usize = 3;
const MAX_SLOTS: usize = 5;

const SCENE_BLOOD: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    s.render_engine("CYCLES")?
    s.frame_range(1i32, 4i32)?
    s.sky(0.08, 0.12, 0.18)?
    let mat = s.material("Mat", baku.pbr(0.85, 0.2, 0.18, 0.05, 0.45))?
    let b = s.box("Cube", 1.2, 1.2, 1.2)?.at(-1.0, 0.0, 0.6)?.mat(mat)?
    let _ = b.key_loc(1u32, -1.0, 0.0, 0.6)?
    let _ = b.key_loc(4u32, 1.2, 0.0, 0.6)?
    let _ = s.light(baku.point(600.0, 0.15).at(2.0, -2.5, 3.0))?
    s.shot(baku.Shot {
        frame: 1u32,
        name: "Cam",
        camera: baku.camera(42.0).at(0.0, -4.8, 1.8).look_at(0.0, 0.0, 0.6),
    })?
}
"#;

fn fail(tag: &str, msg: impl Into<String>) -> Failure {
    Failure::assert(format!("{PROP}@{tag}"), msg)
}

fn pstr(path: &Path) -> String {
    path.to_string_lossy().into_owned()
}

fn ok_json(out: &CmdOut, tag: &str) -> Result<Value, Failure> {
    out.expect_ok(&format!("{PROP}@{tag}"))?;
    out.result()
        .map_err(|e| fail(tag, format!("{e:#}\n{}", out.summary())))
}

fn home_status(home: &FarmNode) -> Result<Value, String> {
    let mut cmd = home.sb.ba_cmd();
    cmd.arg("status");
    let out = run_command(cmd, None, Duration::from_secs(8)).map_err(|e| format!("{e:#}"))?;
    if !out.success() {
        return Err(format!("ba status failed: {}", out.summary()));
    }
    out.json().map_err(|e| format!("{e:#}"))
}

fn status_query(home: &FarmNode, tag: &str) -> Result<Value, Failure> {
    home_status(home).map_err(|e| fail(tag, e))
}

fn find_job<'a>(status: &'a Value, job_id: &str) -> Option<&'a Value> {
    status
        .pointer("/farm/jobs")?
        .as_array()?
        .iter()
        .find(|j| j.get("job").and_then(Value::as_str) == Some(job_id))
}

fn wait_farm_job<F>(
    home: &FarmNode,
    timeout: Duration,
    tag: &str,
    mut pred: F,
) -> Result<Value, Failure>
where
    F: FnMut(&Value) -> bool,
{
    wait_until_some(
        timeout,
        Duration::from_millis(40),
        &format!("{PROP}@{tag}: farm job"),
        || {
            let status = home_status(home).ok()?;
            let jobs = status.pointer("/farm/jobs")?.as_array()?;
            jobs.iter().find(|j| pred(j)).cloned()
        },
    )
    .map_err(|e| fail(tag, format!("{e:#}\n{}", home.dump_logs())))
}


fn wait_job_stage(
    home: &FarmNode,
    job_id: &str,
    stage: &str,
    timeout: Duration,
    tag: &str,
) -> Result<Value, Failure> {
    let stage_owned = stage.to_owned();
    wait_farm_job(home, timeout, tag, |j| {
        j.get("job").and_then(Value::as_str) == Some(job_id)
            && j.get("stage").and_then(Value::as_str) == Some(stage_owned.as_str())
    })
}

fn live_ids(app: &App, state: &ModelState) -> Vec<String> {
    app.cluster
        .worker_ids
        .iter()
        .enumerate()
        .filter(|(idx, _)| state.statuses.get(*idx) == Some(&WorkerStatus::Live))
        .map(|(_, wid)| wid.clone())
        .collect()
}

fn wait_ids_idle(
    home: &FarmNode,
    ids: &[String],
    timeout: Duration,
    tag: &str,
) -> Result<Value, Failure> {
    let expected = ids.to_vec();
    wait_until_some(
        timeout,
        Duration::from_millis(40),
        &format!("{PROP}@{tag}: workers idle"),
        || {
            let status = home_status(home).ok()?;
            let rows = status.pointer("/farm/workers")?.as_array()?;
            let all_idle = expected.iter().all(|wid| {
                rows.iter().any(|w| {
                    w.get("id").and_then(Value::as_str) == Some(wid.as_str())
                        && w.get("state").and_then(Value::as_str) == Some("idle")
                        && w.get("leased")
                            .and_then(Value::as_array)
                            .is_some_and(Vec::is_empty)
                })
            });
            all_idle.then_some(status)
        },
    )
    .map_err(|e| fail(tag, format!("{e:#}\n{}", home.dump_logs())))
}

fn pid_command(pid: u32) -> String {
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

fn pid_stat(pid: u32) -> String {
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

fn pid_stopped(pid: u32) -> bool {
    pid_stat(pid).starts_with('T')
}

fn render_or_cycles_pids(node: &FarmNode) -> Vec<u32> {
    pids_with_runtime_env(&node.sb.runtime_dir)
        .into_iter()
        .filter(|&pid| {
            let cmd = pid_command(pid);
            cmd.contains("--render-child") || cmd.contains("ba-cycles-worker")
        })
        .collect()
}

fn wait_no_children(
    app: &App,
    state: &ModelState,
    timeout: Duration,
    tag: &str,
) -> Result<(), Failure> {
    let indices: Vec<usize> = state
        .statuses
        .iter()
        .enumerate()
        .filter(|(_, s)| matches!(s, WorkerStatus::Live))
        .map(|(idx, _)| idx)
        .collect();
    let mut leftover = String::new();
    wait_until(
        timeout,
        Duration::from_millis(40),
        &format!("{PROP}@{tag}: no render children"),
        || {
            let mut pids = Vec::new();
            for &idx in &indices {
                if let Some(node) = app.cluster.workers.get(idx) {
                    for pid in render_or_cycles_pids(node) {
                        pids.push(format!("w{idx}:{pid}"));
                    }
                }
            }
            leftover = pids.join(",");
            leftover.is_empty()
        },
    )
    .map_err(|e| fail(tag, format!("{e:#}; leftover={leftover}")))
}

fn worker_lock_held(node: &FarmNode) -> bool {
    node.broker_lock_paths()
        .iter()
        .any(|path| is_flock_held(path))
}

fn home_lock_held(node: &FarmNode) -> bool {
    node.broker_lock_paths()
        .iter()
        .any(|path| is_flock_held(path))
}

fn wait_lock_not_held(node: &FarmNode, timeout: Duration, tag: &str) -> Result<(), Failure> {
    wait_until(
        timeout,
        Duration::from_millis(40),
        &format!("{PROP}@{tag}: broker lock released"),
        || !worker_lock_held(node),
    )
    .map_err(|e| fail(tag, format!("{e:#}\n{}", node.dump_logs())))
}

fn worker_broker_pid(node: &FarmNode) -> Option<u32> {
    let runtime = pids_with_runtime_env(&node.sb.runtime_dir);
    node.broker_pids().into_iter().find(|pid| {
        runtime.contains(pid) && {
            let cmd = pid_command(*pid);
            (cmd.contains("daemon serve") || cmd.contains("daemon\0serve") || cmd.contains("ba-daemon")) && cmd.contains("--farm-worker")
        }
    })
}

fn set_cycles_delay(sb: &Sandbox, secs: f64) {
    let path = sb.runtime_dir.join("cycles-delay-s");
    let _ = fs::write(&path, format!("{secs:.3}\n"));
}

fn clear_all_delays(app: &App) {
    set_cycles_delay(&app.cluster.home.sb, 0.0);
    for node in &app.cluster.workers {
        set_cycles_delay(&node.sb, 0.0);
    }
}

fn hold_duration(duration: Duration, tag: &str) -> Result<(), Failure> {
    let until = Instant::now() + duration;
    wait_until(
        duration + Duration::from_secs(2),
        Duration::from_millis(25),
        &format!("{PROP}@{tag}: settle"),
        || Instant::now() >= until,
    )
    .map_err(|e| fail(tag, format!("{e:#}")))
}

fn walk_files(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if entry.file_type().is_ok_and(|t| t.is_dir()) {
            walk_files(&path, out);
        } else {
            out.push(path);
        }
    }
}

fn check_shared_cas(
    root: &Path,
    allowed: Option<&DirtyChunk>,
    allow_tmp: bool,
) -> Result<(), String> {
    let mut files = Vec::new();
    walk_files(root, &mut files);
    for path in files {
        let name = path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("")
            .to_owned();
        if name.starts_with(".tmp.") {
            if allow_tmp {
                continue;
            }
            return Err(format!("orphan shared CAS temp file {}", path.display()));
        }
        if !name.ends_with(".chunk") {
            continue;
        }
        let stem = name.trim_end_matches(".chunk");
        if stem.len() != 64 || !stem.bytes().all(|b| b.is_ascii_hexdigit()) {
            return Err(format!("invalid shared CAS chunk name {name}"));
        }
        if let Some(dirty) = allowed
            && (dirty.hash == stem || dirty.path == path)
        {
            continue;
        }
        let bytes = fs::read(&path).map_err(|e| format!("read {}: {e}", path.display()))?;
        let actual = blake3::hash(&bytes).to_hex().to_string();
        if actual != stem {
            return Err(format!(
                "shared CAS chunk {} BLAKE3 mismatch: name {stem}, bytes {actual}",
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
    }
    Ok(())
}

fn list_valid_chunks(root: &Path) -> Result<Vec<(String, PathBuf, Vec<u8>)>, String> {
    let mut files = Vec::new();
    walk_files(root, &mut files);
    files.sort();
    let mut out = Vec::new();
    for path in files {
        let name = path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("")
            .to_owned();
        if name.starts_with(".tmp.") || !name.ends_with(".chunk") {
            continue;
        }
        let stem = name.trim_end_matches(".chunk").to_owned();
        if stem.len() != 64 || !stem.bytes().all(|b| b.is_ascii_hexdigit()) {
            return Err(format!("invalid shared CAS chunk name {name}"));
        }
        let bytes = fs::read(&path).map_err(|e| format!("read {}: {e}", path.display()))?;
        let actual = blake3::hash(&bytes).to_hex().to_string();
        if actual != stem {
            return Err(format!(
                "shared CAS chunk {} BLAKE3 mismatch: name {stem}, bytes {actual}",
                path.display()
            ));
        }
        out.push((stem, path, bytes));
    }
    Ok(out)
}

fn wait_shared_settled(root: &Path, timeout: Duration, tag: &str) -> Result<(), Failure> {
    let mut last_len = usize::MAX;
    let mut stable = 0u32;
    wait_until_some(
        timeout,
        Duration::from_millis(50),
        &format!("{PROP}@{tag}: shared CAS settled"),
        || {
            let Ok(chunks) = list_valid_chunks(root) else {
                stable = 0;
                last_len = usize::MAX;
                return None;
            };
            if chunks.is_empty() || check_shared_cas(root, None, false).is_err() {
                stable = 0;
                last_len = usize::MAX;
                return None;
            }
            if chunks.len() == last_len {
                stable += 1;
            } else {
                last_len = chunks.len();
                stable = 0;
            }
            (stable >= 2).then_some(())
        },
    )
    .map_err(|e| fail(tag, format!("{e:#}")))
}

fn verify_dirty_repaired(
    app: &mut App,
    state: &mut ModelState,
    tag: &str,
) -> Result<(), Failure> {
    if state.cas_dirty {
        let Some(dirty) = app.dirty.as_ref() else {
            return Err(fail(tag, "model marked shared CAS dirty without a recorded chunk"));
        };
        let path = dirty.path.clone();
        let hash = dirty.hash.clone();
        wait_until(
            Duration::from_secs(20),
            Duration::from_millis(50),
            &format!("{PROP}@{tag}: corrupt chunk repaired"),
            || {
                fs::read(&path).is_ok_and(|bytes| {
                    blake3::hash(&bytes).to_hex().to_string() == hash
                })
            },
        )
        .map_err(|e| fail(tag, format!("{e:#}")))?;
    }
    app.dirty = None;
    state.cas_dirty = false;
    check_shared_cas(&app.shared, None, false)
        .map_err(|e| fail(tag, format!("shared CAS invalid: {e}")))
}

fn maybe_corrupt_frame(dir: &Path, frames: &[u32], tag: &str) -> Result<(), Failure> {
    let Some(&frame) = frames.first() else {
        return Ok(());
    };
    let path = dir.join(format!("frame_{frame:04}.png"));
    let bytes = fs::read(&path).map_err(|e| fail(tag, format!("{}: {e}", path.display())))?;
    let cut = (bytes.len() / 3).clamp(1, 24);
    fs::write(&path, &bytes[..cut])
        .map_err(|e| fail(tag, format!("{}: {e}", path.display())))
}

fn dir_entry_set(dir: &Path) -> BTreeSet<String> {
    let mut names = BTreeSet::new();
    if let Ok(entries) = fs::read_dir(dir) {
        for entry in entries.flatten() {
            names.insert(entry.file_name().to_string_lossy().into_owned());
        }
    }
    names
}

fn dir_entries_sorted(dir: &Path) -> Vec<String> {
    dir_entry_set(dir).into_iter().collect()
}

fn mark_primed(app: &App, state: &mut ModelState, job: &Value, target: Option<usize>) {
    if let Some(idx) = target
        && idx < state.primed.len()
    {
        state.primed[idx] = true;
    }
    if let Some(lanes) = job.get("lanes").and_then(Value::as_array) {
        for (idx, wid) in app.cluster.worker_ids.iter().enumerate() {
            if idx < state.primed.len()
                && lanes
                    .iter()
                    .any(|lane| lane.get("id").and_then(Value::as_str) == Some(wid.as_str()))
            {
                state.primed[idx] = true;
            }
        }
    }
}

fn record_completed(
    app: &mut App,
    state: &mut ModelState,
    job: &Value,
    dir: &Path,
    frames: &[u32],
    target: Option<usize>,
    inject: bool,
) -> Result<(), Failure> {
    let job_id = job
        .get("job")
        .and_then(Value::as_str)
        .ok_or_else(|| fail("job-id", "completed farm job missing job id"))?
        .to_owned();
    mark_primed(app, state, job, target);
    app.completed.push(CompletedOutput {
        dir: dir.to_path_buf(),
        frames: frames.to_vec(),
        job_id,
        epoch: state.restarts,
    });
    state.sequences_succeeded += 1;
    if inject {
        maybe_corrupt_frame(dir, frames, "bug-inject")?;
    }
    Ok(())
}

fn record_cancelled(
    app: &mut App,
    state: &mut ModelState,
    job: &Value,
    dir: &Path,
    frames: &[u32],
) -> Result<(), Failure> {
    let job_id = job
        .get("job")
        .and_then(Value::as_str)
        .ok_or_else(|| fail("job-id", "cancelled farm job missing job id"))?
        .to_owned();
    hold_duration(Duration::from_millis(350), "cancel-settle")?;
    let entries = dir_entry_set(dir);
    app.cancelled.push(CancelledOutput {
        dir: dir.to_path_buf(),
        frames: frames.to_vec(),
        job_id,
        entries,
        epoch: state.restarts,
    });
    state.cancelled_jobs += 1;
    Ok(())
}

fn job_wait(
    home: &FarmNode,
    job_id: &str,
    timeout_ms: u64,
    tag: &str,
) -> Result<Value, Failure> {
    let out = home
        .sb
        .ba_json(
            SESSION,
            "job.wait",
            &json!({ "job_id": job_id, "timeout_ms": timeout_ms }),
        )
        .map_err(|e| fail(tag, format!("{e:#}")))?;
    ok_json(&out, tag)
}

fn check_completed_output(
    out: &CompletedOutput,
    status: &Value,
    check_ledger: bool,
) -> Result<(), Failure> {
    let mut expected: Vec<String> = out
        .frames
        .iter()
        .map(|frame| format!("frame_{frame:04}.png"))
        .collect();
    expected.sort();
    let actual = dir_entries_sorted(&out.dir);
    if actual != expected {
        return Err(fail(
            "output-set",
            format!(
                "output directory {} has {actual:?}, expected {expected:?}",
                out.dir.display()
            ),
        ));
    }
    let mut hashes = BTreeSet::new();
    for frame in &out.frames {
        let path = out.dir.join(format!("frame_{frame:04}.png"));
        let stats = read_image(&path)
            .map_err(|e| fail("output-valid", format!("{}: {e:#}", path.display())))?;
        if (stats.width, stats.height) != (FRAME_W, FRAME_H)
            || stats.mean_luma <= 0.1
            || stats.luma_stddev <= 1.0
            || stats.non_black_frac <= 0.05
        {
            return Err(fail(
                "output-valid",
                format!(
                    "{} invalid image: {}x{} mean_luma={} stddev={} non_black={}",
                    path.display(),
                    stats.width,
                    stats.height,
                    stats.mean_luma,
                    stats.luma_stddev,
                    stats.non_black_frac
                ),
            ));
        }
        let bytes =
            fs::read(&path).map_err(|e| fail("output-valid", format!("{}: {e}", path.display())))?;
        hashes.insert(blake3::hash(&bytes).to_hex().to_string());
    }
    if hashes.len() != out.frames.len() {
        return Err(fail(
            "output-distinct",
            format!(
                "rendered frames in {} are not distinct ({}/{})",
                out.dir.display(),
                hashes.len(),
                out.frames.len()
            ),
        ));
    }
    if check_ledger {
        let Some(job) = find_job(status, &out.job_id) else {
            return Err(fail(
                "job-ledger",
                format!("completed farm job {} missing from status", out.job_id),
            ));
        };
        if job.get("session").and_then(Value::as_str) != Some(SESSION)
            || job.get("stage").and_then(Value::as_str) != Some("complete")
            || job.get("total").and_then(Value::as_u64) != Some(out.frames.len() as u64)
            || job.get("verified").and_then(Value::as_u64) != Some(out.frames.len() as u64)
        {
            return Err(fail(
                "job-ledger",
                format!("completed farm job {} mismatch: {job}", out.job_id),
            ));
        }
    }
    Ok(())
}

fn check_cancelled_output(
    out: &CancelledOutput,
    status: &Value,
    check_ledger: bool,
) -> Result<(), Failure> {
    let actual = dir_entry_set(&out.dir);
    if actual != out.entries {
        return Err(fail(
            "cancel-late-output",
            format!(
                "cancelled output {} changed after cancel: {actual:?} != {:?}",
                out.dir.display(),
                out.entries
            ),
        ));
    }
    let mut allowed: BTreeSet<String> = out
        .frames
        .iter()
        .map(|frame| format!("frame_{frame:04}.png"))
        .collect();
    allowed.insert(".baku-farm-resume.bin".into());
    for name in &actual {
        if name.contains(".part") || name.starts_with(".tmp.") || name.ends_with(".tmp") {
            return Err(fail(
                "cancel-temp",
                format!("cancelled output {} left temp file {name}", out.dir.display()),
            ));
        }
        if !allowed.contains(name) {
            return Err(fail(
                "cancel-extra",
                format!("cancelled output {} left unexpected file {name}", out.dir.display()),
            ));
        }
    }
    let mut png_count = 0u32;
    for frame in &out.frames {
        let name = format!("frame_{frame:04}.png");
        if actual.contains(&name) {
            png_count += 1;
            let path = out.dir.join(&name);
            let stats = read_image(&path)
                .map_err(|e| fail("cancel-frame", format!("{}: {e:#}", path.display())))?;
            if (stats.width, stats.height) != (FRAME_W, FRAME_H)
                || stats.mean_luma <= 0.1
                || stats.luma_stddev <= 1.0
                || stats.non_black_frac <= 0.05
            {
                return Err(fail(
                    "cancel-frame",
                    format!("{} invalid partial frame image", path.display()),
                ));
            }
        }
    }
    let sidecar = out.dir.join(".baku-farm-resume.bin");
    if sidecar.exists() {
        let bytes = fs::read(&sidecar)
            .map_err(|e| fail("cancel-sidecar", format!("{}: {e}", sidecar.display())))?;
        if bytes.len() < 44 || &bytes[..8] != b"BARS0001" {
            return Err(fail(
                "cancel-sidecar",
                format!("{} invalid resume sidecar header", sidecar.display()),
            ));
        }
        let count = u32::from_le_bytes(
            bytes[40..44]
                .try_into()
                .map_err(|_| fail("cancel-sidecar", "sidecar count bytes"))?,
        );
        if bytes.len() != 44 + count as usize * 4 || count != png_count {
            return Err(fail(
                "cancel-sidecar",
                format!(
                    "{} sidecar count {count} len {} does not match {png_count} verified frames",
                    sidecar.display(),
                    bytes.len()
                ),
            ));
        }
    } else if png_count > 0 {
        return Err(fail(
            "cancel-sidecar",
            format!(
                "partial cancelled output {} with {png_count} frames lacks resume sidecar",
                out.dir.display()
            ),
        ));
    }
    if check_ledger {
        let Some(job) = find_job(status, &out.job_id) else {
            return Err(fail(
                "job-ledger",
                format!("cancelled farm job {} missing from status", out.job_id),
            ));
        };
        let verified = job.get("verified").and_then(Value::as_u64).unwrap_or(u64::MAX);
        let total = job.get("total").and_then(Value::as_u64).unwrap_or(0);
        if job.get("session").and_then(Value::as_str) != Some(SESSION)
            || job.get("stage").and_then(Value::as_str) != Some("cancelled")
            || verified > total
            || verified > out.frames.len() as u64
        {
            return Err(fail(
                "job-ledger",
                format!("cancelled farm job {} mismatch: {job}", out.job_id),
            ));
        }
    }
    Ok(())
}

fn corrupt_shared_chunk(
    app: &mut App,
    state: &mut ModelState,
    mode: i32,
    tag: &str,
) -> Result<Value, Failure> {
    let chunks = list_valid_chunks(&app.shared)
        .map_err(|e| fail(tag, format!("list shared chunks: {e}")))?;
    if chunks.is_empty() {
        return Err(fail(tag, "shared CAS has no valid chunks to corrupt"));
    }
    let pick = (state.corruptions as usize) % chunks.len();
    let (hash, path, original) = chunks[pick].clone();
    match mode {
        0 => {
            let mut bad = original.clone();
            if let Some(first) = bad.first_mut() {
                *first ^= 0xff;
            }
            fs::write(&path, &bad).map_err(|e| fail(tag, format!("{}: {e}", path.display())))?;
        }
        1 => {
            let cut = original.len() / 2;
            fs::write(&path, &original[..cut])
                .map_err(|e| fail(tag, format!("{}: {e}", path.display())))?;
        }
        2 => {
            let mut bad = original.clone();
            bad.extend_from_slice(b"chaos-extra");
            fs::write(&path, &bad).map_err(|e| fail(tag, format!("{}: {e}", path.display())))?;
        }
        3 => {
            fs::remove_file(&path)
                .map_err(|e| fail(tag, format!("{}: {e}", path.display())))?;
        }
        other => return Err(fail(tag, format!("unknown corruption mode {other}"))),
    }
    if mode != 3 {
        let now = fs::read(&path).map_err(|e| fail(tag, format!("{}: {e}", path.display())))?;
        if now == original {
            return Err(fail(tag, "corruption did not change chunk bytes"));
        }
    }
    app.dirty = Some(DirtyChunk {
        hash: hash.clone(),
        path,
        original,
    });
    state.corruptions += 1;
    state.cas_dirty = true;
    Ok(json!({ "hash": hash, "mode": mode }))
}

struct SlowCycles {
    _dir: tempfile::TempDir,
    bins: Bins,
}

impl SlowCycles {
    fn new(real_worker: &Path, tag: &str) -> AnyResult<Self> {
        let base = Bins::locate()?;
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
        let script = format!(
            r#"#!/bin/sh
PATH="/usr/bin:/bin:${{PATH:-}}"
export PATH
case "${{1:-}}" in
  --version|--help|--list-devices|--features) exec '{real_q}' "$@" ;;
esac
apply_delay() {{
  d='0.000'
  if [ -n "${{BAKU_RUNTIME_DIR:-}}" ] && [ -f "$BAKU_RUNTIME_DIR/cycles-delay-s" ]; then
    read -r rd < "$BAKU_RUNTIME_DIR/cycles-delay-s" 2>/dev/null || rd=""
    if [ -n "$rd" ]; then d="$rd"; fi
  fi
  case "$d" in
    ""|0|0.0|0.00|0.000) ;;
    *) sleep "$d" ;;
  esac
}}
if [ "${{1:-}}" = "--serve" ] && [ "${{2:-}}" = "stdio" ]; then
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
      *'"bsg_path"'*) apply_delay ;;
    esac
    printf '%s\n' "$line" >&3 || break
  done
  exec 3>&-
  trap - EXIT INT TERM HUP
  wait "$wpid"
  exit $?
fi
apply_delay
exec '{real_q}' "$@"
"#
        );
        fs::write(&wrapper, script)?;
        fs::set_permissions(&wrapper, fs::Permissions::from_mode(0o755))?;
        let mut bins = base.clone();
        bins.cycles_worker = Some(wrapper);
        bins.ocio_config = Some(ocio);
        Ok(Self { _dir: dir, bins })
    }
}

struct StoppedGuard {
    pid: u32,
    armed: bool,
}

impl StoppedGuard {
    fn new(pid: u32) -> Self {
        Self { pid, armed: true }
    }

    fn pid(&self) -> u32 {
        self.pid
    }

    fn thaw(&mut self) {
        if self.armed {
            let _ = send_signal(self.pid, libc::SIGCONT);
            self.armed = false;
        }
    }
}

impl Drop for StoppedGuard {
    fn drop(&mut self) {
        if self.armed {
            let _ = send_signal(self.pid, libc::SIGCONT);
            let _ = send_signal(self.pid, libc::SIGKILL);
            self.armed = false;
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
enum WorkerStatus {
    Live,
    Paused,
    Killed,
    Revoked,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
struct ModelState {
    statuses: Vec<WorkerStatus>,
    primed: Vec<bool>,
    sequences_submitted: u32,
    sequences_succeeded: u32,
    cancelled_jobs: u32,
    cancels: u32,
    kills: u32,
    pauses: u32,
    resumes: u32,
    spawns: u32,
    revokes: u32,
    corruptions: u32,
    restarts: u32,
    reconciles: u32,
    cas_dirty: bool,
    in_flight: bool,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "op")]
enum Action {
    SubmitSequence { frames: i32 },
    KillWorker { idx: usize },
    PauseWorker { idx: usize },
    ResumeWorker { idx: usize },
    SpawnWorker,
    RevokeWorker { idx: usize },
    CorruptWorkerCas { idx: usize, mode: i32 },
    CancelJob,
    RestartHome,
    Reconcile,
}

#[derive(Default)]
struct WorkerRuntime {
    stopped: Option<StoppedGuard>,
    killed_pid: Option<u32>,
}

struct CompletedOutput {
    dir: PathBuf,
    frames: Vec<u32>,
    job_id: String,
    epoch: u32,
}

struct CancelledOutput {
    dir: PathBuf,
    frames: Vec<u32>,
    job_id: String,
    entries: BTreeSet<String>,
    epoch: u32,
}

struct InFlight {
    job_id: String,
    dir: PathBuf,
    frames: Vec<u32>,
    target: Option<usize>,
}

struct DirtyChunk {
    hash: String,
    path: PathBuf,
    original: Vec<u8>,
}

struct App {
    workers: Vec<WorkerRuntime>,
    shared: PathBuf,
    completed: Vec<CompletedOutput>,
    cancelled: Vec<CancelledOutput>,
    revoked_jobs: BTreeMap<String, BTreeSet<String>>,
    in_flight: Option<InFlight>,
    dirty: Option<DirtyChunk>,
    shared_populated: bool,
    cluster: FarmCluster,
    _slow: SlowCycles,
}

impl Drop for App {
    fn drop(&mut self) {
        for worker in &mut self.workers {
            if let Some(mut guard) = worker.stopped.take() {
                guard.thaw();
            }
        }
    }
}

struct FarmChaosMonkey;

fn drain_inflight(
    app: &mut App,
    action_cancel: bool,
    ctx: &mut Ctx<ModelState>,
) -> Result<Value, Failure> {
        let Some(iflight) = app.in_flight.take() else {
            return Err(fail("inflight", "no background job in flight"));
        };
        clear_all_delays(app);
        if action_cancel {
            let cancel_out = app
                .cluster
                .home
                .sb
                .ba_json(
                    SESSION,
                    "job.cancel",
                    &json!({ "job_id": &iflight.job_id }),
                )
                .map_err(|e| fail("cancel", format!("{e:#}")))?;
            ok_json(&cancel_out, "cancel")?;
        }
        let terminal = job_wait(&app.cluster.home, &iflight.job_id, 20_000, "job-wait")?;
        let state_name = terminal
            .get("state")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_owned();
        let live = live_ids(app, &ctx.state);
        match state_name.as_str() {
            "succeeded" => {
                let job = wait_job_stage(
                    &app.cluster.home,
                    &iflight.job_id,
                    "complete",
                    Duration::from_secs(20),
                    "job-complete",
                )?;
                let _ = wait_ids_idle(
                    &app.cluster.home,
                    &live,
                    Duration::from_secs(20),
                    "job-idle",
                )?;
                wait_no_children(app, &ctx.state, Duration::from_secs(15), "job-children")?;
                if ctx.state.cas_dirty {
                    verify_dirty_repaired(app, &mut ctx.state, "job-repair")?;
                }
                wait_shared_settled(&app.shared, Duration::from_secs(15), "job-cas")?;
                let inject = ctx.bug(BUG);
                record_completed(
                    app,
                    &mut ctx.state,
                    &job,
                    &iflight.dir,
                    &iflight.frames,
                    iflight.target,
                    inject,
                )?;
                app.shared_populated = true;
            }
            "cancelled" => {
                if terminal.pointer("/error/code").and_then(Value::as_str) != Some("JOB_CANCELLED")
                {
                    return Err(fail(
                        "job-wait",
                        format!("cancelled job missing JOB_CANCELLED code: {terminal}"),
                    ));
                }
                let job = wait_job_stage(
                    &app.cluster.home,
                    &iflight.job_id,
                    "cancelled",
                    Duration::from_secs(20),
                    "job-cancelled",
                )?;
                let _ = wait_ids_idle(
                    &app.cluster.home,
                    &live,
                    Duration::from_secs(20),
                    "cancel-idle",
                )?;
                wait_no_children(app, &ctx.state, Duration::from_secs(15), "cancel-children")?;
                record_cancelled(
                    app,
                    &mut ctx.state,
                    &job,
                    &iflight.dir,
                    &iflight.frames,
                )?;
            }
            other => {
                return Err(fail(
                    "job-wait",
                    format!("unexpected terminal job state {other:?}: {terminal}"),
                ));
            }
        }
    ctx.state.in_flight = false;
    if action_cancel {
        ctx.state.cancels += 1;
    }
    Ok(terminal)
}

fn resume_worker(
    app: &mut App,
    ctx: &mut Ctx<ModelState>,
    idx: usize,
) -> Result<(), Failure> {
        let Some(status) = ctx.state.statuses.get(idx).copied() else {
            return Err(fail("resume", format!("worker index {idx} out of range")));
        };
        match status {
            WorkerStatus::Paused => {
                let Some(mut guard) = app.workers[idx].stopped.take() else {
                    return Err(fail("resume", "paused worker lacks stopped guard"));
                };
                let pid = guard.pid();
                guard.thaw();
                wait_until(
                    Duration::from_secs(4),
                    Duration::from_millis(25),
                    &format!("{PROP}@resume: pid {pid} running"),
                    || !pid_stopped(pid),
                )
                .map_err(|e| fail("resume", format!("{e:#}")))?;
                ctx.state.statuses[idx] = WorkerStatus::Live;
                let wid = app.cluster.worker_ids[idx].clone();
                let _ = wait_ids_idle(
                    &app.cluster.home,
                    &[wid],
                    Duration::from_secs(30),
                    "resume-idle",
                )?;
                ctx.state.resumes += 1;
                Ok(())
            }
            WorkerStatus::Killed => {
                let old_pid = app.workers[idx].killed_pid;
                let new_pid = app.cluster.workers[idx]
                    .resume_worker(&[])
                    .map_err(|e| fail("resume", format!("{e:#}")))?;
                if old_pid == Some(new_pid) {
                    return Err(fail("resume", "resumed worker reused killed pid"));
                }
                let node = &app.cluster.workers[idx];
                wait_until(
                    Duration::from_secs(15),
                    Duration::from_millis(40),
                    &format!("{PROP}@resume: worker broker lock"),
                    || worker_lock_held(node),
                )
                .map_err(|e| fail("resume", format!("{e:#}\n{}", node.dump_logs())))?;
                wait_until(
                    Duration::from_secs(15),
                    Duration::from_millis(40),
                    &format!("{PROP}@resume: worker runtime pid"),
                    || pids_with_runtime_env(&node.sb.runtime_dir).contains(&new_pid),
                )
                .map_err(|e| fail("resume", format!("{e:#}")))?;
                app.workers[idx].killed_pid = None;
                ctx.state.statuses[idx] = WorkerStatus::Live;
                let wid = app.cluster.worker_ids[idx].clone();
                let _ = wait_ids_idle(
                    &app.cluster.home,
                    &[wid],
                    Duration::from_secs(30),
                    "resume-idle",
                )?;
                ctx.state.resumes += 1;
                Ok(())
            }
        _ => Err(fail("resume", "ResumeWorker requires a paused or killed worker")),
    }
}

impl AppTest for FarmChaosMonkey {
    type App = App;
    type Action = Action;
    type Reply = Value;
    type State = ModelState;

    fn info(&self) -> TestInfo {
        TestInfo {
            id: "bb_t26_farm_chaos_monkey".into(),
            description: Some(
                "Farm chaos monkey: multi-fault sequence renders, worker kill/pause/resume/spawn/revoke, shared-CAS corruption self-heal, cancellation, home restart and reconciliation".into(),
            ),
            max_steps: Some(8),
            bug: Some(BUG.into()),
            ..Default::default()
        }
    }

    fn open(&self, ctx: &mut Ctx<ModelState>) -> Result<App, Failure> {
        let Some(real) = ba_tear_bb::require_cycles(PROP) else {
            return Err(fail("cycles", "ba-cycles-worker is required"));
        };
        ba_tear_bb::require_blood(PROP);
        let slow =
            SlowCycles::new(&real, "chaos").map_err(|e| fail("wrapper", format!("{e:#}")))?;
        let mut cluster = FarmCluster::with_config(
            "bb26",
            2,
            json!({"loopback": true, "device": "CPU"}),
            Some(slow.bins.clone()),
        )
        .map_err(|e| fail("cluster", format!("{e:#}")))?;
        cluster.home.sb.timeout = Duration::from_secs(45);
        for node in &mut cluster.workers {
            node.sb.timeout = Duration::from_secs(45);
        }
        let shared_raw = cluster.home.sb.root.join("chaos-shared");
        fs::create_dir_all(&shared_raw)
            .map_err(|e| fail("shared", format!("{e:#}")))?;
        fs::set_permissions(&shared_raw, fs::Permissions::from_mode(0o700))
            .map_err(|e| fail("shared", format!("{e:#}")))?;
        let shared = fs::canonicalize(&shared_raw).unwrap_or(shared_raw);
        let shared_s = pstr(&shared);
        for node in &mut cluster.workers {
            node.sb
                .extra_env
                .push(("BAKU_SHARED_CACHE_DIR".into(), shared_s.clone()));
            set_cycles_delay(&node.sb, 0.0);
        }
        set_cycles_delay(&cluster.home.sb, 0.0);
        cluster
            .pair_all(SESSION, Duration::from_secs(60))
            .map_err(|e| fail("pair", format!("{e:#}\n{}", cluster.home.dump_logs())))?;
        let scene_out = cluster
            .home
            .sb
            .run_blood(SESSION, SCENE_BLOOD, &["--no-qa"])
            .map_err(|e| fail("scene", format!("{e:#}")))?;
        scene_out.expect_ok(&format!("{PROP}@scene"))?;
        let n = cluster.workers.len();
        ctx.state.statuses = vec![WorkerStatus::Live; n];
        ctx.state.primed = vec![false; n];
        let workers = (0..n).map(|_| WorkerRuntime::default()).collect();
        Ok(App {
            workers,
            shared,
            completed: Vec::new(),
            cancelled: Vec::new(),
            revoked_jobs: BTreeMap::new(),
            in_flight: None,
            dirty: None,
            shared_populated: false,
            cluster,
            _slow: slow,
        })
    }

    fn choices(&self, app: &App, ctx: &Ctx<ModelState>) -> Vec<Choice<Action>> {
        let mut out = Vec::new();
        if ctx.state.in_flight {
            out.push(Choice::exact(Action::CancelJob).weight(6));
            out.push(Choice::exact(Action::Reconcile).weight(2));
            return out;
        }
        let active = ctx
            .state
            .statuses
            .iter()
            .filter(|s| !matches!(s, WorkerStatus::Revoked))
            .count();
        let live: Vec<usize> = ctx
            .state
            .statuses
            .iter()
            .enumerate()
            .filter(|(_, s)| matches!(s, WorkerStatus::Live))
            .map(|(idx, _)| idx)
            .collect();
        let fresh: Option<usize> = live
            .iter()
            .copied()
            .find(|&idx| ctx.state.primed.get(idx) == Some(&false));
        if ctx.state.cas_dirty {
            if fresh.is_some() {
                out.push(
                    Choice::generated(
                        "SubmitSequence",
                        g::object([
                            ("op", g::constant("SubmitSequence")),
                            ("frames", g::int(2, 4)),
                        ]),
                    )
                    .weight(10),
                );
            }
            out.push(Choice::exact(Action::Reconcile).weight(2));
            return out;
        }
        if !live.is_empty() {
            let submit_weight = if ctx.step == 0 { 50 } else { 12 };
            out.push(
                Choice::generated(
                    "SubmitSequence",
                    g::object([
                        ("op", g::constant("SubmitSequence")),
                        ("frames", g::int(2, 4)),
                    ]),
                )
                .weight(submit_weight),
            );
        }
        for &idx in &live {
            out.push(Choice::exact(Action::KillWorker { idx }).weight(3));
            out.push(Choice::exact(Action::PauseWorker { idx }).weight(3));
            if active > 1 {
                out.push(Choice::exact(Action::RevokeWorker { idx }).weight(3));
            }
        }
        for (idx, status) in ctx.state.statuses.iter().enumerate() {
            if matches!(status, WorkerStatus::Paused | WorkerStatus::Killed) {
                out.push(Choice::exact(Action::ResumeWorker { idx }).weight(5));
                if active > 1 {
                    out.push(Choice::exact(Action::RevokeWorker { idx }).weight(2));
                }
            }
        }
        if (1..MAX_ACTIVE).contains(&active) && ctx.state.statuses.len() < MAX_SLOTS {
            out.push(Choice::exact(Action::SpawnWorker).weight(5));
        }
        if app.shared_populated
            && let Some(idx) = fresh
        {
            out.push(
                Choice::generated(
                    "CorruptWorkerCas",
                    g::object([
                        ("op", g::constant("CorruptWorkerCas")),
                        ("idx", g::constant(idx as i64)),
                        ("mode", g::int(0, 3)),
                    ]),
                )
                .weight(5),
            );
        }
        if active >= 1 {
            out.push(Choice::exact(Action::RestartHome).weight(2));
        }
        out.push(Choice::exact(Action::Reconcile).weight(2));
        out
    }

    fn act(
        &self,
        app: &mut App,
        action: Action,
        ctx: &mut Ctx<ModelState>,
    ) -> Result<Value, Failure> {
        match action {
            Action::SubmitSequence { frames } => {
                if !(2..=4).contains(&frames) {
                    return Err(fail("submit", format!("frames out of range: {frames}")));
                }
                if ctx.state.in_flight || app.in_flight.is_some() {
                    return Err(fail("submit", "cannot submit while background job is in flight"));
                }
                let live: Vec<usize> = ctx
                    .state
                    .statuses
                    .iter()
                    .enumerate()
                    .filter(|(_, s)| matches!(s, WorkerStatus::Live))
                    .map(|(idx, _)| idx)
                    .collect();
                if live.is_empty() {
                    return Err(fail("submit", "no live worker available for render"));
                }
                let all_active_live = ctx
                    .state
                    .statuses
                    .iter()
                    .all(|s| matches!(s, WorkerStatus::Live | WorkerStatus::Revoked));
                let target: Option<usize> = if ctx.state.cas_dirty {
                    Some(
                        live.iter()
                            .copied()
                            .find(|&idx| ctx.state.primed.get(idx) == Some(&false))
                            .ok_or_else(|| {
                                fail("submit", "dirty shared CAS requires a fresh worker")
                            })?,
                    )
                } else if !app.shared_populated || !all_active_live || ctx.state.sequences_submitted % 2 == 1 {
                    Some(live[0])
                } else {
                    None
                };
                let background = !ctx.state.cas_dirty && app.shared_populated && ctx.state.sequences_submitted % 2 == 1;
                let frames_u32: Vec<u32> = (1..=frames as u32).collect();
                let frames_i32: Vec<i32> = (1..=frames).collect();
                let out_dir = app
                    .cluster
                    .home
                    .sb
                    .path(format!("seq-{}", ctx.state.sequences_submitted));
                let out_s = pstr(&out_dir);
                let mut params = json!({
                    "out_dir": out_s,
                    "frames": frames_i32,
                    "width": FRAME_W,
                    "height": FRAME_H,
                    "samples": 1u32,
                    "engine": "CYCLES",
                    "device": "CPU",
                    "job_name": format!("chaos-seq-{}", ctx.state.sequences_submitted),
                });
                if background {
                    let idx = target.ok_or_else(|| fail("submit", "background render needs a pin"))?;
                    set_cycles_delay(&app.cluster.workers[idx].sb, 0.45);
                    params["worker"] = json!(app.cluster.worker_ids[idx]);
                    params["background"] = json!(true);
                    let out = app
                        .cluster
                        .home
                        .sb
                        .ba_json(SESSION, "render.sequence", &params)
                        .map_err(|e| {
                            set_cycles_delay(&app.cluster.workers[idx].sb, 0.0);
                            fail("submit", format!("{e:#}"))
                        })?;
                    let reply = match ok_json(&out, "submit") {
                        Ok(v) => v,
                        Err(e) => {
                            set_cycles_delay(&app.cluster.workers[idx].sb, 0.0);
                            return Err(e);
                        }
                    };
                    let Some(job_id) = reply.get("job_id").and_then(Value::as_str).map(str::to_owned)
                    else {
                        set_cycles_delay(&app.cluster.workers[idx].sb, 0.0);
                        return Err(fail(
                            "submit",
                            format!("background reply missing job_id: {reply}"),
                        ));
                    };
                    ctx.state.sequences_submitted += 1;
                    ctx.state.in_flight = true;
                    app.in_flight = Some(InFlight {
                        job_id: job_id.clone(),
                        dir: out_dir,
                        frames: frames_u32,
                        target: Some(idx),
                    });
                    Ok(json!({ "job_id": job_id, "background": true }))
                } else {
                    if let Some(idx) = target {
                        params["worker"] = json!(app.cluster.worker_ids[idx]);
                    }
                    // Submit as a tracked job and wait immediately so `/farm/jobs`
                    // carries a deterministic non-null `job` identifier.
                    params["background"] = json!(true);
                    let out = app
                        .cluster
                        .home
                        .sb
                        .ba_json(SESSION, "render.sequence", &params)
                        .map_err(|e| fail("submit", format!("{e:#}")))?;
                    let sub = ok_json(&out, "submit")?;
                    let job_id = sub
                        .get("job_id")
                        .and_then(Value::as_str)
                        .ok_or_else(|| fail("submit", format!("missing job_id: {sub}")))?
                        .to_owned();
                    let terminal = job_wait(&app.cluster.home, &job_id, 30_000, "submit-wait")?;
                    if terminal.get("state").and_then(Value::as_str) != Some("succeeded") {
                        return Err(fail(
                            "submit",
                            format!("render job {job_id} did not succeed: {terminal}"),
                        ));
                    }
                    let reply = terminal.get("result").cloned().unwrap_or(Value::Null);
                    if reply.get("frames_rendered").and_then(Value::as_u64)
                        != Some(frames as u64)
                    {
                        return Err(fail(
                            "submit",
                            format!("render reported unexpected frames: {terminal}"),
                        ));
                    }
                    let want = frames_i32.len() as u64;
                    let job = wait_farm_job(
                        &app.cluster.home,
                        Duration::from_secs(20),
                        "submit-job",
                        |j| {
                            j.get("job").and_then(Value::as_str) == Some(job_id.as_str())
                                && j.get("stage").and_then(Value::as_str) == Some("complete")
                                && j.get("verified").and_then(Value::as_u64) == Some(want)
                        },
                    )?;
                    let live_now = live_ids(app, &ctx.state);
                    let _ = wait_ids_idle(
                        &app.cluster.home,
                        &live_now,
                        Duration::from_secs(20),
                        "submit-idle",
                    )?;
                    wait_no_children(
                        app,
                        &ctx.state,
                        Duration::from_secs(15),
                        "submit-children",
                    )?;
                    if ctx.state.cas_dirty {
                        verify_dirty_repaired(app, &mut ctx.state, "submit-repair")?;
                    }
                    let remote_verified: u64 = job
                        .get("lanes")
                        .and_then(Value::as_array)
                        .map(|lanes| {
                            lanes
                                .iter()
                                .filter_map(|l| l.get("verified").and_then(Value::as_u64))
                                .sum()
                        })
                        .unwrap_or(0);
                    if remote_verified > 0 || app.shared_populated {
                        wait_shared_settled(&app.shared, Duration::from_secs(15), "submit-cas")?;
                        app.shared_populated = true;
                    }
                    ctx.state.sequences_submitted += 1;
                    let inject = ctx.bug(BUG);
                    record_completed(
                        app,
                        &mut ctx.state,
                        &job,
                        &out_dir,
                        &frames_u32,
                        target,
                        inject,
                    )?;
                    Ok(reply)
                }
            }
            Action::KillWorker { idx } => {
                if ctx.state.statuses.get(idx) != Some(&WorkerStatus::Live) {
                    return Err(fail("kill", "KillWorker requires a live worker"));
                }
                let node = &app.cluster.workers[idx];
                let pid = worker_broker_pid(node)
                    .ok_or_else(|| fail("kill", "no verified worker broker pid found"))?;
                if !send_signal(pid, libc::SIGKILL) {
                    return Err(fail("kill", format!("SIGKILL failed for pid {pid}")));
                }
                wait_lock_not_held(node, Duration::from_secs(6), "kill-lock")?;
                wait_until(
                    Duration::from_secs(6),
                    Duration::from_millis(25),
                    &format!("{PROP}@kill: pid {pid} exited"),
                    || !process_alive(pid),
                )
                .map_err(|e| fail("kill", format!("{e:#}")))?;
                app.workers[idx].killed_pid = Some(pid);
                app.workers[idx].stopped = None;
                ctx.state.statuses[idx] = WorkerStatus::Killed;
                ctx.state.kills += 1;
                Ok(json!({ "killed": true }))
            }
            Action::PauseWorker { idx } => {
                if ctx.state.statuses.get(idx) != Some(&WorkerStatus::Live) {
                    return Err(fail("pause", "PauseWorker requires a live worker"));
                }
                let node = &app.cluster.workers[idx];
                let pid = worker_broker_pid(node)
                    .ok_or_else(|| fail("pause", "no verified worker broker pid found"))?;
                if !send_signal(pid, libc::SIGSTOP) {
                    return Err(fail("pause", format!("SIGSTOP failed for pid {pid}")));
                }
                wait_until(
                    Duration::from_secs(4),
                    Duration::from_millis(25),
                    &format!("{PROP}@pause: pid {pid} stopped"),
                    || pid_stopped(pid),
                )
                .map_err(|e| fail("pause", format!("{e:#}")))?;
                app.workers[idx].stopped = Some(StoppedGuard::new(pid));
                app.workers[idx].killed_pid = None;
                ctx.state.statuses[idx] = WorkerStatus::Paused;
                ctx.state.pauses += 1;
                Ok(json!({ "paused": true }))
            }
            Action::ResumeWorker { idx } => {
                if idx >= app.workers.len() {
                    return Err(fail("resume", format!("worker index {idx} out of range")));
                }
                resume_worker(app, ctx, idx)?;
                Ok(json!({ "resumed": true }))
            }
            Action::SpawnWorker => {
                let active = ctx
                    .state
                    .statuses
                    .iter()
                    .filter(|s| !matches!(s, WorkerStatus::Revoked))
                    .count();
                if active == 0 || active >= MAX_ACTIVE || ctx.state.statuses.len() >= MAX_SLOTS {
                    return Err(fail("spawn", "SpawnWorker limits exceeded"));
                }
                let idx = app
                    .cluster
                    .add_worker()
                    .map_err(|e| fail("spawn", format!("{e:#}")))?;
                let shared_s = pstr(&app.shared);
                {
                    let node = &mut app.cluster.workers[idx];
                    node.sb.timeout = Duration::from_secs(45);
                    node.sb
                        .extra_env
                        .push(("BAKU_SHARED_CACHE_DIR".into(), shared_s));
                    set_cycles_delay(&node.sb, 0.0);
                }
                app.cluster
                    .pair_worker(SESSION, idx)
                    .map_err(|e| fail("spawn", format!("{e:#}")))?;
                app.workers.push(WorkerRuntime::default());
                ctx.state.statuses.push(WorkerStatus::Live);
                ctx.state.primed.push(false);
                let wid = app.cluster.worker_ids[idx].clone();
                let _ = wait_ids_idle(
                    &app.cluster.home,
                    std::slice::from_ref(&wid),
                    Duration::from_secs(30),
                    "spawn-idle",
                )?;
                ctx.state.spawns += 1;
                Ok(json!({ "worker": wid }))
            }
            Action::RevokeWorker { idx } => {
                let Some(status) = ctx.state.statuses.get(idx).copied() else {
                    return Err(fail("revoke", format!("worker index {idx} out of range")));
                };
                if matches!(status, WorkerStatus::Revoked) {
                    return Err(fail("revoke", "worker already revoked"));
                }
                let active = ctx
                    .state
                    .statuses
                    .iter()
                    .filter(|s| !matches!(s, WorkerStatus::Revoked))
                    .count();
                if active <= 1 {
                    return Err(fail("revoke", "refusing to revoke the last active worker"));
                }
                if matches!(status, WorkerStatus::Paused)
                    && let Some(mut guard) = app.workers[idx].stopped.take()
                {
                    let pid = guard.pid();
                    guard.thaw();
                    wait_until(
                        Duration::from_secs(4),
                        Duration::from_millis(25),
                        &format!("{PROP}@revoke: pid {pid} running"),
                        || !pid_stopped(pid),
                    )
                    .map_err(|e| fail("revoke", format!("{e:#}")))?;
                }
                let before = status_query(&app.cluster.home, "revoke-status")?;
                let before_ids: BTreeSet<String> = before
                    .pointer("/farm/jobs")
                    .and_then(Value::as_array)
                    .map(|jobs| {
                        jobs.iter()
                            .filter_map(|j| j.get("job").and_then(Value::as_str).map(str::to_owned))
                            .collect()
                    })
                    .unwrap_or_default();
                let wid = app.cluster.worker_ids[idx].clone();
                let out = app
                    .cluster
                    .home
                    .sb
                    .ba(&["worker", "revoke", wid.as_str()])
                    .map_err(|e| fail("revoke", format!("{e:#}")))?;
                out.expect_ok(&format!("{PROP}@revoke"))?;
                if out.stdout.trim() != format!("revoked {wid}") {
                    return Err(fail(
                        "revoke",
                        format!("unexpected revoke output: {}", out.summary()),
                    ));
                }
                let node = &app.cluster.workers[idx];
                if wait_lock_not_held(node, Duration::from_secs(8), "revoke-lock").is_err()
                    && let Some(home_id) = app.cluster.home.stored_self_id()
                {
                    let wout = node
                        .sb
                        .ba(&["worker", "revoke", home_id.as_str()])
                        .map_err(|e| fail("revoke", format!("{e:#}")))?;
                    if !wout.success() && !wout.stderr.contains("unknown worker, home or invitation") {
                        wout.expect_ok(&format!("{PROP}@revoke-worker"))?;
                    }
                    wait_lock_not_held(node, Duration::from_secs(8), "revoke-lock")?;
                }
                wait_until(
                    Duration::from_secs(8),
                    Duration::from_millis(40),
                    &format!("{PROP}@revoke: worker runtime pids gone"),
                    || pids_with_runtime_env(&node.sb.runtime_dir).is_empty(),
                )
                .map_err(|e| fail("revoke", format!("{e:#}\n{}", node.dump_logs())))?;
                wait_until_some(
                    Duration::from_secs(10),
                    Duration::from_millis(40),
                    &format!("{PROP}@revoke: worker row removed"),
                    || {
                        let status = home_status(&app.cluster.home).ok()?;
                        let rows = status.pointer("/farm/workers")?.as_array()?;
                        let present = rows
                            .iter()
                            .any(|w| w.get("id").and_then(Value::as_str) == Some(wid.as_str()));
                        (!present).then_some(())
                    },
                )
                .map_err(|e| fail("revoke", format!("{e:#}")))?;
                app.workers[idx].stopped = None;
                app.workers[idx].killed_pid = None;
                app.revoked_jobs.insert(wid, before_ids);
                ctx.state.statuses[idx] = WorkerStatus::Revoked;
                ctx.state.revokes += 1;
                Ok(json!({ "revoked": true }))
            }
            Action::CorruptWorkerCas { idx, mode } => {
                if ctx.state.in_flight || app.in_flight.is_some() {
                    return Err(fail("corrupt", "cannot corrupt shared CAS while job in flight"));
                }
                if ctx.state.cas_dirty {
                    return Err(fail("corrupt", "shared CAS already marked dirty"));
                }
                if idx >= app.cluster.workers.len() {
                    return Err(fail("corrupt", format!("worker index {idx} out of range")));
                }
                let fresh_exists = ctx.state.statuses.iter().enumerate().any(|(i, s)| {
                    matches!(s, WorkerStatus::Live) && ctx.state.primed.get(i) == Some(&false)
                });
                if !fresh_exists {
                    return Err(fail("corrupt", "no fresh worker available to repair corruption"));
                }
                corrupt_shared_chunk(app, &mut ctx.state, mode, "corrupt")
            }
            Action::CancelJob => drain_inflight(app, true, ctx),
            Action::RestartHome => {
                if ctx.state.in_flight || app.in_flight.is_some() {
                    return Err(fail("home", "cannot restart home while job in flight"));
                }
                let active = ctx
                    .state
                    .statuses
                    .iter()
                    .filter(|s| !matches!(s, WorkerStatus::Revoked))
                    .count();
                if active == 0 {
                    return Err(fail("home", "RestartHome requires an active worker"));
                }
                let home = &app.cluster.home;
                let killed = home.kill_broker(libc::SIGKILL);
                if killed.is_empty() {
                    return Err(fail("home", "no home broker lock holder to SIGKILL"));
                }
                for pid in &killed {
                    let _ = wait_until(
                        Duration::from_secs(5),
                        Duration::from_millis(25),
                        &format!("{PROP}@home: old home pid {pid} dead"),
                        || !process_alive(*pid),
                    );
                }
                let new_pid = home
                    .resume_home(&[])
                    .map_err(|e| fail("home", format!("{e:#}")))?;
                if killed.contains(&new_pid) {
                    return Err(fail("home", "resumed home reused killed pid"));
                }
                wait_until(
                    Duration::from_secs(15),
                    Duration::from_millis(40),
                    &format!("{PROP}@home: home broker lock"),
                    || home_lock_held(home),
                )
                .map_err(|e| fail("home", format!("{e:#}\n{}", home.dump_logs())))?;
                wait_until(
                    Duration::from_secs(15),
                    Duration::from_millis(60),
                    &format!("{PROP}@home: home status ready"),
                    || {
                        home_status(home).is_ok_and(|st| {
                            st.pointer("/farm/role").and_then(Value::as_str) == Some("home")
                                && st.pointer("/farm/stale").and_then(Value::as_bool) == Some(false)
                        })
                    },
                )
                .map_err(|e| fail("home", format!("{e:#}\n{}", home.dump_logs())))?;
                let live = live_ids(app, &ctx.state);
                let _ = wait_ids_idle(
                    &app.cluster.home,
                    &live,
                    Duration::from_secs(35),
                    "home-reconnect",
                )?;
                ctx.state.restarts += 1;
                Ok(json!({ "restarted": true }))
            }
            Action::Reconcile => {
                if ctx.state.in_flight || app.in_flight.is_some() {
                    let _ = drain_inflight(app, false, ctx)?;
                }
                clear_all_delays(app);
                let paused: Vec<usize> = ctx
                    .state
                    .statuses
                    .iter()
                    .enumerate()
                    .filter(|(_, s)| matches!(s, WorkerStatus::Paused))
                    .map(|(idx, _)| idx)
                    .collect();
                for idx in paused {
                    if let Some(mut guard) = app.workers[idx].stopped.take() {
                        let pid = guard.pid();
                        guard.thaw();
                        wait_until(
                            Duration::from_secs(4),
                            Duration::from_millis(25),
                            &format!("{PROP}@reconcile: pid {pid} running"),
                            || !pid_stopped(pid),
                        )
                        .map_err(|e| fail("reconcile", format!("{e:#}")))?;
                        ctx.state.statuses[idx] = WorkerStatus::Live;
                        ctx.state.resumes += 1;
                    }
                }
                let killed: Vec<usize> = ctx
                    .state
                    .statuses
                    .iter()
                    .enumerate()
                    .filter(|(_, s)| matches!(s, WorkerStatus::Killed))
                    .map(|(idx, _)| idx)
                    .collect();
                for idx in killed {
                    let old_pid = app.workers[idx].killed_pid;
                    let new_pid = app.cluster.workers[idx]
                        .resume_worker(&[])
                        .map_err(|e| fail("reconcile", format!("{e:#}")))?;
                    if old_pid == Some(new_pid) {
                        return Err(fail("reconcile", "resumed worker reused killed pid"));
                    }
                    app.workers[idx].killed_pid = None;
                    ctx.state.statuses[idx] = WorkerStatus::Live;
                    ctx.state.resumes += 1;
                }
                let live = live_ids(app, &ctx.state);
                if !live.is_empty() {
                    let _ = wait_ids_idle(
                        &app.cluster.home,
                        &live,
                        Duration::from_secs(30),
                        "reconcile-idle",
                    )?;
                }
                wait_no_children(app, &ctx.state, Duration::from_secs(15), "reconcile-children")?;
                match (ctx.state.cas_dirty, app.dirty.as_ref()) {
                    (true, Some(dirty)) => check_shared_cas(&app.shared, Some(dirty), false)
                        .map_err(|e| fail("reconcile", format!("shared CAS invalid: {e}")))?,
                    (true, None) => {
                        return Err(fail(
                            "reconcile",
                            "dirty shared CAS model state lacks a recorded chunk",
                        ));
                    }
                    (false, _) => check_shared_cas(&app.shared, None, false)
                        .map_err(|e| fail("reconcile", format!("shared CAS invalid: {e}")))?,
                }
                ctx.state.reconciles += 1;
                Ok(json!({ "reconciled": true }))
            }
        }
    }

    fn check(&self, app: &App, ctx: &Ctx<ModelState>) -> Result<(), Failure> {
        if app.workers.len() != ctx.state.statuses.len()
            || app.workers.len() != ctx.state.primed.len()
            || app.workers.len() != app.cluster.workers.len()
            || app.workers.len() != app.cluster.worker_ids.len()
        {
            return Err(fail("model", "worker model/app length mismatch"));
        }
        if ctx.state.in_flight != app.in_flight.is_some() {
            return Err(fail("model", "in_flight model/app mismatch"));
        }
        if !home_lock_held(&app.cluster.home) {
            return Err(fail("home", "home broker lock is not held"));
        }
        let status = status_query(&app.cluster.home, "status")?;
        if status.pointer("/farm/role").and_then(Value::as_str) != Some("home")
            || status.pointer("/farm/stale").and_then(Value::as_bool) != Some(false)
        {
            return Err(fail("status", format!("invalid home status snapshot: {status}")));
        }
        let Some(rows) = status.pointer("/farm/workers").and_then(Value::as_array) else {
            return Err(fail("status", format!("status missing /farm/workers: {status}")));
        };
        let jobs = status
            .pointer("/farm/jobs")
            .and_then(Value::as_array)
            .cloned()
            .unwrap_or_default();
        for (idx, wid) in app.cluster.worker_ids.iter().enumerate() {
            let kind = ctx.state.statuses[idx];
            let node = &app.cluster.workers[idx];
            match kind {
                WorkerStatus::Revoked => {
                    if rows
                        .iter()
                        .any(|w| w.get("id").and_then(Value::as_str) == Some(wid.as_str()))
                    {
                        return Err(fail(
                            "revoked-visible",
                            format!("revoked worker {wid} still appears in /farm/workers"),
                        ));
                    }
                    if worker_lock_held(node) {
                        return Err(fail(
                            "revoked-lock",
                            format!("revoked worker {wid} still holds a broker lock"),
                        ));
                    }
                    if !pids_with_runtime_env(&node.sb.runtime_dir).is_empty() {
                        return Err(fail(
                            "revoked-proc",
                            format!("revoked worker {wid} still has live sandbox processes"),
                        ));
                    }
                }
                WorkerStatus::Killed => {
                    if worker_lock_held(node) {
                        return Err(fail(
                            "killed-lock",
                            format!("killed worker {wid} still holds its broker lock"),
                        ));
                    }
                    if let Some(pid) = app.workers[idx].killed_pid
                        && process_alive(pid)
                    {
                        return Err(fail(
                            "killed-pid",
                            format!("killed worker {wid} pid {pid} is still alive"),
                        ));
                    }
                }
                WorkerStatus::Paused => {
                    if !worker_lock_held(node) {
                        return Err(fail(
                            "paused-lock",
                            format!("paused worker {wid} lost its broker lock"),
                        ));
                    }
                    let Some(guard) = app.workers[idx].stopped.as_ref() else {
                        return Err(fail(
                            "paused-guard",
                            format!("paused worker {wid} is not tracked by a stopped guard"),
                        ));
                    };
                    let pid = guard.pid();
                    if !process_alive(pid) || !pid_stopped(pid) {
                        return Err(fail(
                            "paused-state",
                            format!("paused worker {wid} pid {pid} is not stopped"),
                        ));
                    }
                }
                WorkerStatus::Live => {
                    if !worker_lock_held(node) {
                        return Err(fail(
                            "live-lock",
                            format!("live worker {wid} broker lock missing"),
                        ));
                    }
                    if !ctx.state.in_flight {
                        let row = rows
                            .iter()
                            .find(|w| w.get("id").and_then(Value::as_str) == Some(wid.as_str()))
                            .ok_or_else(|| {
                                fail(
                                    "live-idle",
                                    format!("live worker {wid} missing from status rows"),
                                )
                            })?;
                        if row.get("state").and_then(Value::as_str) != Some("idle")
                            || !row
                                .get("leased")
                                .and_then(Value::as_array)
                                .is_some_and(Vec::is_empty)
                        {
                            return Err(fail(
                                "live-idle",
                                format!("live worker {wid} is not idle/unleased: {row}"),
                            ));
                        }
                        let orphans = render_or_cycles_pids(node);
                        if !orphans.is_empty() {
                            return Err(fail(
                                "live-children",
                                format!(
                                    "live worker {wid} has leftover render children {orphans:?}"
                                ),
                            ));
                        }
                    }
                }
            }
        }
        for (wid, before) in &app.revoked_jobs {
            for job in &jobs {
                let jid = job.get("job").and_then(Value::as_str).unwrap_or("");
                if before.contains(jid) {
                    continue;
                }
                if job.get("lanes").and_then(Value::as_array).is_some_and(|lanes| {
                    lanes
                        .iter()
                        .any(|lane| lane.get("id").and_then(Value::as_str) == Some(wid.as_str()))
                }) {
                    return Err(fail(
                        "revoked-lane",
                        format!("revoked worker {wid} appeared in job {jid} lanes after revocation"),
                    ));
                }
            }
        }
        for out in &app.completed {
            check_completed_output(out, &status, out.epoch == ctx.state.restarts)?;
        }
        for out in &app.cancelled {
            check_cancelled_output(out, &status, out.epoch == ctx.state.restarts)?;
        }
        let allowed = if ctx.state.cas_dirty {
            app.dirty.as_ref()
        } else {
            None
        };
        check_shared_cas(&app.shared, allowed, ctx.state.in_flight)
            .map_err(|e| fail("cas", e))?;
        Ok(())
    }

    fn finish(&self, app: &mut App, ctx: &mut Ctx<ModelState>) -> Result<(), Failure> {
        let mut result: Result<(), Failure> = Ok(());
        for (idx, worker) in app.workers.iter_mut().enumerate() {
            if let Some(mut guard) = worker.stopped.take() {
                guard.thaw();
                if ctx.state.statuses.get(idx) == Some(&WorkerStatus::Paused) {
                    ctx.state.statuses[idx] = WorkerStatus::Live;
                }
            }
        }
        if let Some(iflight) = app.in_flight.take() {
            clear_all_delays(app);
            let _ = app.cluster.home.sb.ba_json(
                SESSION,
                "job.cancel",
                &json!({ "job_id": &iflight.job_id }),
            );
            let waited = app
                .cluster
                .home
                .sb
                .ba_json(
                    SESSION,
                    "job.wait",
                    &json!({ "job_id": &iflight.job_id, "timeout_ms": 20_000 }),
                )
                .map_err(|e| fail("finish-job", format!("{e:#}")));
            if let Err(e) = waited {
                result = Err(e);
            }
            ctx.state.in_flight = false;
        }
        clear_all_delays(app);
        let killed: Vec<usize> = ctx
            .state
            .statuses
            .iter()
            .enumerate()
            .filter(|(_, s)| matches!(s, WorkerStatus::Killed))
            .map(|(idx, _)| idx)
            .collect();
        for idx in killed {
            if let Ok(_pid) = app.cluster.workers[idx].resume_worker(&[]) {
                app.workers[idx].killed_pid = None;
                ctx.state.statuses[idx] = WorkerStatus::Live;
            }
        }
        let live = live_ids(app, &ctx.state);
        if !live.is_empty()
            && let Err(e) = wait_ids_idle(
                &app.cluster.home,
                &live,
                Duration::from_secs(20),
                "finish-idle",
            )
            && result.is_ok()
        {
            result = Err(e);
        }
        if let Err(e) = wait_no_children(app, &ctx.state, Duration::from_secs(15), "finish-children")
            && result.is_ok()
        {
            result = Err(e);
        }
        if let Some(dirty) = app.dirty.take() {
            if let Some(parent) = dirty.path.parent() {
                let _ = fs::create_dir_all(parent);
            }
            let _ = fs::write(&dirty.path, &dirty.original);
            ctx.state.cas_dirty = false;
        }
        if let Err(e) = check_shared_cas(&app.shared, None, false)
            && result.is_ok()
        {
            result = Err(fail("finish-cas", e));
        }
        for node in app
            .cluster
            .workers
            .iter()
            .chain(std::iter::once(&app.cluster.home))
        {
            node.sb.stop_all();
        }
        for node in std::iter::once(&app.cluster.home).chain(app.cluster.workers.iter()) {
            let mut pids = Vec::new();
            let waited = wait_until(
                Duration::from_secs(10),
                Duration::from_millis(40),
                &format!("{PROP}@finish: sandbox processes gone"),
                || {
                    pids = pids_with_runtime_env(&node.sb.runtime_dir);
                    pids.is_empty()
                },
            );
            if waited.is_err() && result.is_ok() {
                result = Err(fail(
                    "finish-pids",
                    format!("node {} still has sandbox pids {pids:?}", node.name),
                ));
            }
            for lock in node.broker_lock_paths() {
                if is_flock_held(&lock) && result.is_ok() {
                    result = Err(fail(
                        "finish-lock",
                        format!("node {} still holds broker lock {}", node.name, lock.display()),
                    ));
                }
            }
        }
        result
    }
}

pub fn tests() -> Vec<Box<dyn ErasedTest>> {
    if gpu_enabled() {
        return Vec::new();
    }
    vec![test(FarmChaosMonkey)]
}