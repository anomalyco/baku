use crate::config::Workload;
use crate::lan::Lane;
use crate::{Harness, Render};
use anyhow::{Context, Result, ensure};
use image::GenericImageView;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

const WAIT_ACTIVE: Duration = Duration::from_secs(300);
const WAIT_FINISH: Duration = Duration::from_secs(900);
const MIN_STALE_FREEZE: Duration = Duration::from_secs(66);
const MIN_STALE_LIVE_SECS: f64 = 120.0;
const TARGET_STALE_LIVE_SECS: f64 = 160.0;
/// Matches the `ba-farm` broker and `config::Workload::frames` upper bound.
const MAX_WORKLOAD_FRAMES: u32 = 100_000;

pub fn exercise(h: &Harness, w: &Workload, lane: &Lane, fault: &str) -> Result<Value> {
    match fault {
        "flap" => flap(h, w, lane),
        "stale_freeze" => stale_freeze(h, w, lane),
        "sigkill" | "child_kill" => kill_recovery(h, w, lane, fault),
        other => {
            ensure!(false, "unsupported LAN fault: {other}");
            unreachable!()
        }
    }
}

struct StopGuard<'a> {
    lane: &'a Lane,
    held: bool,
}

impl<'a> StopGuard<'a> {
    fn stop(lane: &'a Lane) -> Result<Self> {
        lane.signal("STOP")?;
        Ok(Self { lane, held: true })
    }

    fn resume(&mut self) -> Result<()> {
        if self.held {
            self.lane.signal("CONT")?;
            self.held = false;
        }
        Ok(())
    }
}

impl Drop for StopGuard<'_> {
    fn drop(&mut self) {
        if self.held {
            let _ = self.lane.signal("CONT");
        }
    }
}

fn sanitize(value: &str) -> String {
    let mut out = String::new();
    for ch in value.chars() {
        if ch.is_ascii_alphanumeric() || ch == '-' || ch == '_' {
            out.push(ch);
        } else {
            out.push('_');
        }
        if out.len() >= 48 {
            break;
        }
    }
    if out.is_empty() {
        out.push('x');
    }
    out
}

fn unique_out(h: &Harness, w: &Workload, lane: &Lane, tag: &str) -> PathBuf {
    let stem = format!(
        "{}-{}-{}-{}",
        tag,
        sanitize(&lane.worker.name),
        sanitize(&lane.id),
        sanitize(&w.name)
    );
    let mut path = h.root.join(&stem);
    let mut n = 1u32;
    while path.exists() {
        n += 1;
        path = h.root.join(format!("{stem}-{n}"));
    }
    path
}

fn status(h: &Harness) -> Result<Value> {
    let mut last = None;
    for _ in 0..5 {
        match h.status() {
            Ok(value) => return Ok(value),
            Err(err) => {
                last = Some(err);
                h.pause(Duration::from_millis(25))?;
            }
        }
    }
    if let Some(err) = last {
        return Err(err);
    }
    ensure!(false, "farm status unavailable");
    unreachable!()
}

fn id_match(candidate: Option<&str>, lane_id: &str) -> bool {
    let Some(id) = candidate else {
        return false;
    };
    !lane_id.is_empty() && (id == lane_id || id.starts_with(lane_id) || lane_id.starts_with(id))
}

fn worker_list(s: &Value) -> &[Value] {
    s.get("workers")
        .and_then(Value::as_array)
        .map_or(&[], |v| v.as_slice())
}

fn lane_worker<'a>(s: &'a Value, lane: &Lane) -> Option<&'a Value> {
    worker_list(s)
        .iter()
        .find(|worker| id_match(worker.get("id").and_then(Value::as_str), &lane.id))
}

fn lane_entries(s: &Value, lane: &Lane) -> usize {
    worker_list(s)
        .iter()
        .filter(|worker| id_match(worker.get("id").and_then(Value::as_str), &lane.id))
        .count()
}

fn worker_leased(worker: &Value) -> Vec<u32> {
    worker
        .get("leased")
        .and_then(Value::as_array)
        .map(|items| {
            items
                .iter()
                .filter_map(Value::as_u64)
                .filter_map(|n| u32::try_from(n).ok())
                .collect()
        })
        .unwrap_or_default()
}

fn job_active<'a>(s: &'a Value, w: &Workload) -> Option<&'a Value> {
    let total = u64::from(w.frames);
    s.get("jobs")?.as_array()?.iter().find(|job| {
        job.get("total").and_then(Value::as_u64) == Some(total)
            && job.get("stage").and_then(Value::as_str) == Some("render")
    })
}

fn job_current<'a>(s: &'a Value, w: &Workload) -> Option<&'a Value> {
    if let Some(job) = job_active(s, w) {
        return Some(job);
    }
    let total = u64::from(w.frames);
    let jobs = s.get("jobs")?.as_array()?;
    if let Some(first) = jobs.first()
        && first.get("total").and_then(Value::as_u64) == Some(total)
    {
        return Some(first);
    }
    jobs.iter()
        .find(|job| job.get("total").and_then(Value::as_u64) == Some(total))
}

fn provenance(job: &Value) -> BTreeMap<u32, (String, u64)> {
    let mut out = BTreeMap::new();
    let Some(items) = job.get("provenance").and_then(Value::as_array) else {
        return out;
    };
    for item in items {
        let Some(frame) = item
            .get("frame")
            .and_then(Value::as_i64)
            .and_then(|n| u32::try_from(n).ok())
        else {
            continue;
        };
        let Some(sha) = item.get("sha256").and_then(Value::as_str) else {
            continue;
        };
        let received = item.get("received_ms").and_then(Value::as_u64).unwrap_or(0);
        out.insert(frame, (sha.to_owned(), received));
    }
    out
}

fn lane_contrib(job: &Value, lane: &Lane) -> u64 {
    let mut total = 0u64;
    if let Some(items) = job.get("lanes").and_then(Value::as_array) {
        for item in items {
            if id_match(item.get("id").and_then(Value::as_str), &lane.id) {
                total =
                    total.saturating_add(item.get("verified").and_then(Value::as_u64).unwrap_or(0));
            }
        }
    }
    total
}

fn job_u64(job: &Value, key: &str) -> u64 {
    job.get(key).and_then(Value::as_u64).unwrap_or(0)
}

fn hex_sha(bytes: &[u8]) -> String {
    use std::fmt::Write as _;
    let mut out = String::with_capacity(64);
    for b in Sha256::digest(bytes) {
        let _ = write!(&mut out, "{b:02x}");
    }
    out
}

fn verify_frame_file(out: &Path, frame: u32, expected: &str, w: &Workload) -> Result<()> {
    let path = out.join(format!("frame_{frame:04}.png"));
    let bytes = std::fs::read(&path).map_err(|err| {
        anyhow::Error::msg(format!("replacement frame {frame} unreadable: {err}"))
    })?;
    let got = hex_sha(&bytes);
    ensure!(
        got.eq_ignore_ascii_case(expected),
        "replacement frame {frame} SHA-256 does not match provenance"
    );
    let image = image::load_from_memory(&bytes).map_err(|err| {
        anyhow::Error::msg(format!("replacement frame {frame} does not decode: {err}"))
    })?;
    let (width, height) = image.dimensions();
    ensure!(
        width == w.width && height == w.height,
        "replacement frame {frame} dimensions differ from workload"
    );
    Ok(())
}

fn final_status(h: &Harness, w: &Workload) -> Result<Value> {
    let started = Instant::now();
    loop {
        h.check()?;
        let snapshot = status(h)?;
        if let Some(job) = job_current(&snapshot, w) {
            let total = job_u64(job, "total");
            let verified = job_u64(job, "verified");
            let in_flight = job_u64(job, "in_flight");
            let stage = job.get("stage").and_then(Value::as_str).unwrap_or("");
            if total == u64::from(w.frames)
                && verified == total
                && in_flight == 0
                && stage == "complete"
            {
                return Ok(snapshot);
            }
        }
        ensure!(
            started.elapsed() < Duration::from_secs(15),
            "job did not reach complete status"
        );
        h.pause(Duration::from_millis(100))?;
    }
}

fn wait_lane_render(
    h: &Harness,
    r: &mut Render,
    w: &Workload,
    lane: &Lane,
    exclude: &BTreeSet<u32>,
) -> Result<(Value, Vec<u32>)> {
    let started = Instant::now();
    loop {
        h.check()?;
        let snapshot = status(h)?;
        if let (Some(job), Some(worker)) = (job_active(&snapshot, w), lane_worker(&snapshot, lane))
            && worker.get("state").and_then(Value::as_str) == Some("rendering")
        {
            let prov = provenance(job);
            let targets: Vec<u32> = worker_leased(worker)
                .into_iter()
                .filter(|frame| {
                    *frame >= 1
                        && *frame <= w.frames
                        && !exclude.contains(frame)
                        && !prov.contains_key(frame)
                })
                .collect();
            if !targets.is_empty() {
                return Ok((snapshot, targets));
            }
        }
        ensure!(
            started.elapsed() < WAIT_ACTIVE,
            "timed out waiting for lane production lease"
        );
        if r.finished()? {
            ensure!(
                false,
                "render finished before lane acquired production work"
            );
        }
        h.pause(Duration::from_millis(80))?;
    }
}

fn wait_finish(h: &Harness, r: &mut Render) -> Result<()> {
    let started = Instant::now();
    loop {
        h.check()?;
        if r.finished()? {
            return Ok(());
        }
        ensure!(
            started.elapsed() < WAIT_FINISH,
            "render did not finish in time"
        );
        h.pause(Duration::from_millis(60))?;
    }
}

fn flap(h: &Harness, w: &Workload, lane: &Lane) -> Result<Value> {
    let out = unique_out(h, w, lane, "f1_flap");
    let mut r = h.render(w, &out, &[])?;
    let mut wave_frames: Vec<Vec<u32>> = Vec::new();
    let mut wave_seconds: Vec<f64> = Vec::new();
    let mut wave_reconnecting: Vec<bool> = Vec::new();
    let mut previous_targets = BTreeSet::new();
    let mut lane_verified_before = 0u64;
    let mut seized = false;

    for wave in 0..2usize {
        let (snapshot, targets) = wait_lane_render(h, &mut r, w, lane, &previous_targets)?;
        if wave == 0
            && let Some(job) = job_active(&snapshot, w)
        {
            lane_verified_before = lane_contrib(job, lane);
        }
        let target_set: BTreeSet<u32> = targets.iter().copied().collect();
        let stop_at = Instant::now();
        let mut guard = StopGuard::stop(lane)?;
        let target_seconds = if wave == 0 { 12u64 } else { 20u64 };
        let mut held = false;
        let mut reconnecting = false;
        loop {
            h.check()?;
            let current = status(h)?;
            if let Some(job) = job_active(&current, w) {
                ensure!(
                    job_u64(job, "retries") == 0,
                    "retry recorded during STOP wave {}",
                    wave + 1
                );
            }
            let worker = lane_worker(&current, lane);
            ensure!(worker.is_some(), "lane identity vanished during STOP wave");
            if let Some(worker) = worker {
                let leased = worker_leased(worker);
                if targets.iter().any(|frame| leased.contains(frame)) {
                    held = true;
                }
                if worker.get("state").and_then(Value::as_str) == Some("reconnecting") {
                    reconnecting = true;
                }
            }
            for other in worker_list(&current) {
                if id_match(other.get("id").and_then(Value::as_str), &lane.id) {
                    continue;
                }
                let leased = worker_leased(other);
                if targets.iter().any(|frame| leased.contains(frame)) {
                    seized = true;
                }
            }
            if stop_at.elapsed() >= Duration::from_secs(target_seconds) {
                break;
            }
            if r.finished()? {
                ensure!(false, "render finished during STOP wave");
            }
            h.pause(Duration::from_millis(80))?;
        }
        let held_seconds = stop_at.elapsed().as_secs_f64();
        ensure!(
            held_seconds >= target_seconds as f64,
            "STOP wave was shorter than required"
        );
        ensure!(held, "lane lease was not held during STOP wave");
        ensure!(!seized, "paused lane lease was reassigned");
        guard.resume()?;
        wave_seconds.push(held_seconds);
        wave_reconnecting.push(reconnecting);
        wave_frames.push(targets);
        previous_targets.extend(target_set);
    }

    wait_finish(h, &mut r)?;
    let _summary = r.wait()?;
    let hashes = h.audit(w, &out)?;
    ensure!(
        hashes.len() == w.frames as usize,
        "audited frame count differs from workload"
    );
    let snapshot = final_status(h, w)?;
    let job = job_current(&snapshot, w).context("completed job missing from status")?;
    ensure!(
        job_u64(job, "verified") == u64::from(w.frames),
        "job verified count differs from workload"
    );
    ensure!(
        job_u64(job, "retries") == 0,
        "false retry recorded after resumed pauses"
    );
    let lane_verified_after = lane_contrib(job, lane);
    let target_count: usize = wave_frames
        .iter()
        .flat_map(|frames| frames.iter().copied())
        .collect::<BTreeSet<_>>()
        .len();
    ensure!(
        lane_verified_after >= lane_verified_before.saturating_add(target_count as u64),
        "paused frames were not verified by the same lane identity"
    );
    ensure!(
        lane_entries(&snapshot, lane) == 1,
        "lane identity count changed after pause waves"
    );
    for worker in worker_list(&snapshot) {
        ensure!(
            worker_leased(worker).is_empty(),
            "lease still present after completion"
        );
    }

    Ok(json!({
        "fault": "flap",
        "waves": wave_seconds.len(),
        "stop_seconds": wave_seconds,
        "target_frames": wave_frames,
        "reconnecting_observed": wave_reconnecting,
        "same_owner": true,
        "retries": job_u64(job, "retries"),
        "verified": job_u64(job, "verified"),
        "lane_verified_before": lane_verified_before,
        "lane_verified_after": lane_verified_after,
        "audit_frames": hashes.len(),
    }))
}

/// Scale the frame count (rather than `samples`, which Cycles adaptive sampling
/// can cap early on simple scenes) when the unfrozen lanes would drain the
/// configured workload before the ~65–80 s freeze, replacement, and thaw window.
fn size_stale_freeze_frames(base_frames: u32, frame_ms: f64, active_lanes: usize) -> u32 {
    if !frame_ms.is_finite() || frame_ms <= 0.0 {
        return base_frames;
    }
    let lanes = active_lanes.max(1) as f64;
    let frame_s = frame_ms.max(4.0) / 1000.0;
    let estimated_s = (f64::from(base_frames) * frame_s) / lanes;
    if estimated_s >= MIN_STALE_LIVE_SECS {
        return base_frames;
    }
    let needed = ((TARGET_STALE_LIVE_SECS * lanes) / frame_s).ceil();
    let clamped = needed.min(f64::from(MAX_WORKLOAD_FRAMES)) as u32;
    clamped.max(base_frames)
}

fn probe_home_frame_ms(h: &Harness, w: &Workload) -> Result<f64> {
    let probe_dir = h.private.path().join("tmp/f2-probe");
    std::fs::create_dir_all(&probe_dir)?;
    let probe_png = probe_dir.join("probe.png");
    let probe_str = probe_png.to_string_lossy().into_owned();
    let device = if h.cfg.home.device == "CPU" {
        "CPU"
    } else {
        "GPU"
    };
    let width = w.width.to_string();
    let height = w.height.to_string();
    let warmup_spp = w.samples.min(4).to_string();
    let samples = w.samples.to_string();
    // Warm the daemon renderer worker once (BVH/kernel cache) before timing.
    let _ = h.ba(&[
        "--daemon",
        "render.frame",
        "--device",
        device,
        "--width",
        &width,
        "--height",
        &height,
        "--samples",
        &warmup_spp,
        "--path",
        &probe_str,
    ])?;
    // Take the fastest of up to 3 warm probes so a transient spike on a shared
    // GPU does not under-size the workload; stop early on genuinely slow hosts.
    let mut best_ms = f64::INFINITY;
    for _ in 0..3 {
        let t0 = Instant::now();
        let out = h.ba(&[
            "--daemon",
            "render.frame",
            "--device",
            device,
            "--width",
            &width,
            "--height",
            &height,
            "--samples",
            &samples,
            "--path",
            &probe_str,
        ])?;
        let wall_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let ms = serde_json::from_str::<Value>(&out)
            .ok()
            .and_then(|v| v.get("render_ms").and_then(Value::as_f64))
            .filter(|v| v.is_finite() && *v > 0.0)
            .unwrap_or(wall_ms);
        best_ms = best_ms.min(ms);
        if best_ms >= 5_000.0 {
            break;
        }
    }
    Ok(best_ms)
}

fn stale_freeze(h: &Harness, w: &Workload, lane: &Lane) -> Result<Value> {
    let probe_ms = probe_home_frame_ms(h, w)?;
    let mut sized = w.clone();
    // While `lane` is stopped, Home plus the remaining paired workers stay active.
    sized.frames = size_stale_freeze_frames(w.frames, probe_ms, h.workers.len());
    let w = &sized;
    let out = unique_out(h, w, lane, "f2_stale_freeze");
    let mut r = h.render(w, &out, &[])?;
    let (snapshot, targets) = wait_lane_render(h, &mut r, w, lane, &BTreeSet::new())?;
    let stop_snapshot_job = job_active(&snapshot, w).context("active job missing before freeze")?;
    let mut prov_seen: BTreeSet<u32> = provenance(stop_snapshot_job).keys().copied().collect();
    let target_set: BTreeSet<u32> = targets.iter().copied().collect();

    let stop_at = Instant::now();
    let mut guard = StopGuard::stop(lane)?;
    let mut saw_reconnecting = false;
    let mut expired = false;
    let mut candidates: BTreeSet<u32> = BTreeSet::new();
    let mut replacement: Option<(u32, String)> = None;
    let mut replacement_at: Option<f64> = None;

    loop {
        h.check()?;
        let current = status(h)?;
        let job = match job_active(&current, w) {
            Some(job) => job,
            None => {
                ensure!(false, "render job left live state before stale replacement");
                unreachable!()
            }
        };
        ensure!(
            stop_at.elapsed() < Duration::from_secs(180),
            "timed out waiting for expired lease replacement"
        );
        let worker = lane_worker(&current, lane);
        let lane_state = worker
            .and_then(|item| item.get("state"))
            .and_then(Value::as_str)
            .unwrap_or("");
        if lane_state == "reconnecting" {
            saw_reconnecting = true;
        }
        let lane_holds = worker
            .map(worker_leased)
            .unwrap_or_default()
            .iter()
            .any(|frame| target_set.contains(frame));
        let other_holds = worker_list(&current).iter().any(|item| {
            !id_match(item.get("id").and_then(Value::as_str), &lane.id)
                && worker_leased(item)
                    .iter()
                    .any(|frame| target_set.contains(frame))
        });
        let gone = worker.is_none() || matches!(lane_state, "offline");
        let prov = provenance(job);

        if !expired {
            if (saw_reconnecting && !lane_holds)
                || (gone && !lane_holds)
                || (other_holds && !lane_holds)
            {
                expired = true;
                candidates = targets
                    .iter()
                    .copied()
                    .filter(|frame| !prov_seen.contains(frame))
                    .collect();
                ensure!(
                    !candidates.is_empty(),
                    "all paused frames committed before lease expiry"
                );
            } else {
                prov_seen.extend(prov.keys().copied());
            }
        }

        if expired && replacement.is_none() {
            for frame in &candidates {
                let Some((sha, _)) = prov.get(frame) else {
                    continue;
                };
                ensure!(
                    job.get("stage").and_then(Value::as_str) == Some("render"),
                    "replacement was published after job left live state"
                );
                let verified = job_u64(job, "verified");
                let total = job_u64(job, "total");
                ensure!(
                    verified < total,
                    "replacement frame committed last instead of prior to fresh frames"
                );
                // Before publication the journal SHA is authoritative; the
                // public path must remain absent until the whole run is ready.
                replacement = Some((*frame, sha.clone()));
                replacement_at = Some(stop_at.elapsed().as_secs_f64());
                break;
            }
        }
        if replacement.is_some() {
            break;
        }
        if r.finished()? {
            ensure!(
                false,
                "render finished while frozen before replacement completed"
            );
        }
        h.pause(Duration::from_millis(80))?;
    }

    let (frame, pre_sha) = replacement.context("replacement frame missing")?;
    let replacement_at = replacement_at.unwrap_or_else(|| stop_at.elapsed().as_secs_f64());
    loop {
        h.check()?;
        if stop_at.elapsed() >= MIN_STALE_FREEZE {
            let current = status(h)?;
            let job = job_active(&current, w).context("job not live at thaw")?;
            ensure!(
                job_u64(job, "verified") < u64::from(w.frames),
                "job completed before thaw, expected live run"
            );

            ensure!(
                provenance(job).get(&frame).map(|item| item.0.as_str()) == Some(pre_sha.as_str()),
                "replacement provenance changed before thaw"
            );
            break;
        }
        if r.finished()? {
            ensure!(
                false,
                "render finished before expired freeze exceeded 65 seconds while live"
            );
        }
        h.pause(Duration::from_millis(60))?;
    }
    let stop_seconds = stop_at.elapsed().as_secs_f64();
    ensure!(
        stop_seconds > 65.0,
        "stale freeze was not held beyond 65 seconds"
    );

    let before_thaw = status(h)?;
    let job_before = job_current(&before_thaw, w)
        .and_then(|job| job.get("stale_rejections"))
        .and_then(Value::as_u64)
        .unwrap_or(0);
    guard.resume()?;
    let thaw_at = Instant::now();
    let mut finished = false;
    let mut job_stale = job_before;

    loop {
        h.check()?;
        let current = status(h)?;
        if let Some(job) = job_current(&current, w) {
            job_stale = job_stale.max(
                job.get("stale_rejections")
                    .and_then(Value::as_u64)
                    .unwrap_or(0),
            );
        }
        let stale_ok = job_stale > job_before;
        if !finished && r.finished()? {
            finished = true;
        }
        if finished && stale_ok {
            break;
        }
        if !stale_ok {
            ensure!(
                thaw_at.elapsed() < Duration::from_secs(45),
                "no server stale_rejections recorded after thaw"
            );
        }
        h.pause(Duration::from_millis(80))?;
    }

    let _summary = r.wait()?;
    let hashes = h.audit(w, &out)?;
    ensure!(
        hashes.len() == w.frames as usize,
        "audited frame count differs from workload"
    );
    verify_frame_file(&out, frame, &pre_sha, w)?;
    let final_hash = hashes
        .get((frame - 1) as usize)
        .context("replacement frame missing from audit")?;
    ensure!(
        final_hash.eq_ignore_ascii_case(&pre_sha),
        "final replacement SHA changed after thaw"
    );
    let current = final_status(h, w)?;
    let job = job_current(&current, w).context("completed job missing from status")?;
    ensure!(
        job_u64(job, "verified") == u64::from(w.frames),
        "job verified count differs from workload"
    );
    ensure!(job_stale > job_before, "server stale_rejections below one");
    for worker in worker_list(&current) {
        ensure!(
            worker_leased(worker).is_empty(),
            "lease still present after completion"
        );
    }

    Ok(json!({
        "fault": "stale_freeze",
        "frame": frame,
        "stop_seconds": stop_seconds,
        "expired_observed": expired,
        "replacement_seconds": replacement_at,
        "replacement_count": candidates.len(),
        "replacement_sha256": pre_sha,
        "replacement_verified_before_thaw": true,
        "priority_replacement_live": true,
        "stale_rejections_job": job_stale,
        "stale_rejections": job_stale - job_before,
        "final_sha_unchanged": true,
        "retries": job_u64(job, "retries"),
        "verified": job_u64(job, "verified"),
        "audit_frames": hashes.len(),
    }))
}

fn lane_disrupted(
    job: &Value,
    worker: Option<&Value>,
    before_leased: &BTreeSet<u32>,
    before_retries: u64,
) -> bool {
    if job_u64(job, "retries") > before_retries {
        return true;
    }
    let Some(worker) = worker else {
        return true;
    };
    if worker
        .get("ineligibility")
        .is_some_and(|value| !value.is_null())
    {
        return true;
    }
    if worker.get("state").and_then(Value::as_str) != Some("rendering") {
        return true;
    }
    let leased = worker_leased(worker);
    !before_leased.is_empty() && !leased.iter().any(|frame| before_leased.contains(frame))
}

fn kill_recovery(h: &Harness, w: &Workload, lane: &Lane, fault: &str) -> Result<Value> {
    let out = unique_out(h, w, lane, &format!("f3_{fault}"));
    let mut r = h.render(w, &out, &[])?;
    let (snapshot, _) = wait_lane_render(h, &mut r, w, lane, &BTreeSet::new())?;
    let job = job_active(&snapshot, w).context("active job missing before kill")?;
    let initial = provenance(job);
    let initial_contrib = lane_contrib(job, lane);
    let initial_retries = job_u64(job, "retries");
    let initial_leased: BTreeSet<u32> = lane_worker(&snapshot, lane)
        .map(worker_leased)
        .unwrap_or_default()
        .into_iter()
        .collect();

    // Full `sigkill` restarts the worker daemon, reconnects (potentially over
    // an iroh relay), runs the GPU warmup probe (e.g. 64x64 OptiX), re-leases,
    // and finishes a production frame on a possibly shared GPU.
    let deadline_s = if fault == "sigkill" { 60.0 } else { 35.0 };
    let fault_at = Instant::now();
    match fault {
        "sigkill" => {
            lane.signal("KILL")?;
            lane.restart()?;
        }
        "child_kill" => {
            lane.kill_child()?;
        }
        _ => unreachable!(),
    }
    let restart_s = fault_at.elapsed().as_secs_f64();

    let settle_until = Instant::now() + Duration::from_millis(150);
    let (base_frames, base_contrib, base_max_received, disrupted) = loop {
        h.check()?;
        let current = status(h)?;
        let job_now = job_current(&current, w).context("job missing after kill")?;
        let disrupted = lane_disrupted(
            job_now,
            lane_worker(&current, lane),
            &initial_leased,
            initial_retries,
        );
        if disrupted || Instant::now() >= settle_until {
            let frames = provenance(job_now);
            let contrib = lane_contrib(job_now, lane);
            let max_received = frames.values().map(|item| item.1).max().unwrap_or(0);
            break (frames, contrib, max_received, disrupted);
        }
        if r.finished()? {
            ensure!(false, "render finished before killed lane could recover");
        }
        h.pause(Duration::from_millis(20))?;
    };

    let mut production_frame = None;
    let mut production_seconds = None;
    let mut post_leased: BTreeSet<u32> = BTreeSet::new();
    let mut first_rejoin_s: Option<f64> = None;
    let mut first_render_s: Option<f64> = None;
    let mut last_state: String;
    let mut last_reason: String;
    let mut last_leased: Vec<u32> = Vec::new();
    loop {
        h.check()?;
        let current = status(h)?;
        let job_now = match job_current(&current, w) {
            Some(job) => job,
            None => {
                ensure!(false, "job disappeared during recovery");
                unreachable!()
            }
        };
        let elapsed = fault_at.elapsed().as_secs_f64();
        if let Some(worker) = lane_worker(&current, lane) {
            let state = worker
                .get("state")
                .and_then(Value::as_str)
                .unwrap_or("unknown");
            last_state = state.to_owned();
            last_reason = worker
                .get("ineligibility")
                .filter(|v| !v.is_null())
                .or_else(|| worker.get("reason").filter(|v| !v.is_null()))
                .map(Value::to_string)
                .unwrap_or_else(|| "none".to_owned());
            last_leased = worker_leased(worker);
            if matches!(state, "idle" | "rendering") {
                first_rejoin_s.get_or_insert(elapsed);
            }
            if state == "rendering" {
                first_render_s.get_or_insert(elapsed);
                if disrupted {
                    post_leased.extend(last_leased.iter().copied());
                }
            }
        } else {
            last_state = "missing".to_owned();
            last_reason = "none".to_owned();
            last_leased.clear();
        }
        let prov = provenance(job_now);
        let contrib = lane_contrib(job_now, lane);
        if contrib > base_contrib {
            for (frame, (_, received)) in &prov {
                if base_frames.contains_key(frame) {
                    continue;
                }
                let observed_lease = post_leased.contains(frame);
                if *received > base_max_received || observed_lease {
                    production_frame = Some(*frame);
                    production_seconds = Some(fault_at.elapsed().as_secs_f64());
                    break;
                }
            }
        }
        if production_frame.is_some() {
            break;
        }
        let elapsed = fault_at.elapsed().as_secs_f64();
        ensure!(
            elapsed < deadline_s,
            "restarted lane did not publish production work within {deadline_s:.0} seconds \
             (fault={fault}, elapsed={elapsed:.2}s, restart={restart_s:.2}s, \
             first_rejoin={first_rejoin_s:?}, first_render={first_render_s:?}, \
             disrupted={disrupted}, state={last_state}, reason={last_reason}, \
             leased={last_leased:?}, contrib={base_contrib}->{contrib}, \
             job_verified={}, job_in_flight={})",
            job_u64(job_now, "verified"),
            job_u64(job_now, "in_flight")
        );
        if r.finished()? {
            ensure!(
                false,
                "render finished before restarted lane published production work \
                 (fault={fault}, elapsed={elapsed:.2}s, state={last_state}, reason={last_reason})"
            );
        }
        h.pause(Duration::from_millis(25))?;
    }

    let production_frame = production_frame.context("production frame missing")?;
    let production_seconds = production_seconds.context("production time missing")?;
    ensure!(
        production_seconds < deadline_s,
        "restarted lane production took {production_seconds:.3}s (limit {deadline_s:.0}s, \
         fault={fault}, restart={restart_s:.2}s, first_rejoin={first_rejoin_s:?}, \
         first_render={first_render_s:?}, state={last_state}, reason={last_reason})"
    );

    wait_finish(h, &mut r)?;
    let _summary = r.wait()?;
    let hashes = h.audit(w, &out)?;
    ensure!(
        hashes.len() == w.frames as usize,
        "audited frame count differs from workload"
    );
    let snapshot = final_status(h, w)?;
    let job = job_current(&snapshot, w).context("completed job missing from status")?;
    ensure!(
        job_u64(job, "verified") == u64::from(w.frames),
        "job verified count differs from workload"
    );
    ensure!(
        job_u64(job, "in_flight") == 0,
        "job still reports in-flight work after completion"
    );
    let entries = lane_entries(&snapshot, lane);
    ensure!(entries == 1, "ghost or missing lane identity after restart");
    for worker in worker_list(&snapshot) {
        ensure!(
            worker_leased(worker).is_empty(),
            "ghost lease remains after restart and completion"
        );
    }
    let lane_state = lane_worker(&snapshot, lane)
        .and_then(|worker| worker.get("state"))
        .and_then(Value::as_str)
        .unwrap_or("");
    ensure!(
        lane_state != "offline" && lane_state != "reconnecting",
        "lane remains disconnected after restart"
    );

    Ok(json!({
        "fault": fault,
        "disruption_observed": disrupted,
        "production_frame": production_frame,
        "recovery_seconds": production_seconds,
        "initial_frames": initial.len(),
        "initial_lane_verified": initial_contrib,
        "final_lane_verified": lane_contrib(job, lane),
        "retries": job_u64(job, "retries"),
        "verified": job_u64(job, "verified"),
        "audit_frames": hashes.len(),
        "lane_identities": entries,
        "ghost_leases": 0,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn size_stale_freeze_frames_scales_fast_hosts_and_preserves_slow_ones() {
        // 0.24 s/frame * 120 = 28.8 s (< 120 s) -> ceil(160 / 0.24) = 667 frames.
        let fast = size_stale_freeze_frames(120, 240.0, 1);
        assert_eq!(fast, 667);
        assert!(f64::from(fast) * 0.24 >= TARGET_STALE_LIVE_SECS);
        assert!(f64::from(fast - 1) * 0.24 < TARGET_STALE_LIVE_SECS);

        // Just under vs. at/above the 120 s threshold.
        assert_eq!(size_stale_freeze_frames(120, 999.0, 1), 161);
        assert_eq!(size_stale_freeze_frames(120, 1_000.0, 1), 120);
        assert_eq!(size_stale_freeze_frames(120, 5_000.0, 1), 120);

        // Multiple unfrozen lanes drain proportionally faster.
        assert_eq!(size_stale_freeze_frames(120, 1_000.0, 2), 320);

        // Degenerate measurements never shrink or overflow.
        assert_eq!(size_stale_freeze_frames(120, 0.0, 1), 120);
        assert_eq!(size_stale_freeze_frames(120, -10.0, 1), 120);
        assert_eq!(size_stale_freeze_frames(120, f64::NAN, 1), 120);
        assert_eq!(size_stale_freeze_frames(120, f64::INFINITY, 1), 120);
        assert_eq!(size_stale_freeze_frames(120, 240.0, 0), 667);
        assert_eq!(size_stale_freeze_frames(120, 0.5, 4), MAX_WORKLOAD_FRAMES);
    }
}
