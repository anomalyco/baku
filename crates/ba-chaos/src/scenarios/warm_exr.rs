//! H1 (`warm_exr_chaos`): pure-Blood `ba run` + warm `s.render_exr` (scene-linear
//! ZIP16 `beauty.{R,G,B,A}`) + mid-run resolution switch + `session.reset` +
//! worker kill/restart fault injection, verified end-to-end through
//! `ba image stats` / `ba image diff` and `ba edit conform` / `verify` / `sheet`.

use crate::{Harness, Profile, process, scenarios::verify, workloads};
use anyhow::{Context, Result, ensure};
use serde_json::{Value, json};
use std::{
    fs,
    path::Path,
    time::{Duration, Instant},
};

const SESSION: &str = "chaos-exr";

struct SessionGuard<'a> {
    h: &'a Harness,
    name: &'static str,
    stopped: bool,
}

impl<'a> SessionGuard<'a> {
    fn new(h: &'a Harness, name: &'static str) -> Self {
        Self {
            h,
            name,
            stopped: false,
        }
    }

    fn stop(&mut self) -> Result<()> {
        if !self.stopped {
            process::stop_session(self.h, self.name)?;
            self.stopped = true;
        }
        Ok(())
    }
}

impl Drop for SessionGuard<'_> {
    fn drop(&mut self) {
        if !self.stopped {
            let _ = process::stop_session(self.h, self.name);
        }
    }
}

fn run_ba_in(h: &Harness, cwd: &Path, args: &[&str], label: &str) -> Result<String> {
    h.check()?;
    let mut cmd = process::isolated(h, &h.cfg.home.ba_bin);
    cmd.current_dir(cwd).args(args);
    process::capture_diag(&mut cmd, h.deadline).with_context(|| label.to_owned())
}

fn parse_stats_lines(text: &str) -> Result<Vec<Value>> {
    text.lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| serde_json::from_str(l).context("parse ba image stats JSON line"))
        .collect()
}

fn assert_non_blank_stats(row: &Value, expected: (u32, u32), label: &str) -> Result<()> {
    ensure!(
        (row["width"].as_u64(), row["height"].as_u64())
            == (Some(u64::from(expected.0)), Some(u64::from(expected.1))),
        "{label}: stats dimensions mismatch: {row}"
    );
    let mean = row["luma"]["mean"]
        .as_f64()
        .with_context(|| format!("{label}: missing luma.mean in {row}"))?;
    let min = row["luma"]["min"]
        .as_f64()
        .with_context(|| format!("{label}: missing luma.min in {row}"))?;
    let max = row["luma"]["max"]
        .as_f64()
        .with_context(|| format!("{label}: missing luma.max in {row}"))?;
    ensure!(
        mean > 1.0 && max > min && max > 20.0,
        "{label}: EXR appears blank (mean={mean}, min={min}, max={max})"
    );
    Ok(())
}

pub fn run(h: &Harness) -> Result<Value> {
    let started = Instant::now();
    let (frames, width, height, sw_w, sw_h, samples) = match h.cfg.run.profile {
        Profile::Quick => (4u32, 128u32, 96u32, 160u32, 120u32, 4u32),
        Profile::Standard => (6u32, 256u32, 192u32, 320u32, 240u32, 8u32),
        Profile::Nightmare => (10u32, 384u32, 288u32, 512u32, 384u32, 12u32),
    };
    let half = frames / 2;
    let device = if h.cfg.home.device == "CPU" {
        "CPU"
    } else {
        "GPU"
    };

    let work = h.root.join("h1-warm-exr");
    let exr_dir = work.join("exr");
    fs::create_dir_all(&exr_dir)?;

    let mut guard = SessionGuard::new(h, SESSION);

    // 1. First half on a warm session: beauty EXRs + mid-run resolution switch + multi-AOV EXR.
    let part1 = work.join("part1.blood");
    fs::write(
        &part1,
        workloads::warm_exr_blood(
            1,
            half,
            frames,
            width,
            height,
            sw_w,
            sw_h,
            samples,
            device,
            "switch_before.exr",
            Some("multi.exr"),
        ),
    )?;
    run_ba_in(
        h,
        &work,
        &[
            "--session",
            SESSION,
            "run",
            part1.to_str().context("part1 path")?,
            "--no-qa",
        ],
        "ba run part1.blood (warm EXR)",
    )?;

    let daemon_pid_before =
        process::session_pid(&h.rt, SESSION)?.context("warm chaos-exr daemon not running")?;

    // 2. Fault injection: SIGKILL the warm session's persistent Cycles worker(s),
    //    SIGKILL + restart a paired farm worker (when present), and reset the session.
    let workers_before = process::child_cycles_workers(daemon_pid_before)?;
    let killed_cycles_workers = if workers_before.is_empty() {
        0
    } else {
        process::kill_pids(&workers_before)?
    };
    let mut restarted_lane = None;
    if let Some(lane) = h.workers.first() {
        lane.signal("KILL")?;
        lane.restart()?;
        restarted_lane = Some(lane.worker.name.clone());
    }
    run_ba_in(
        h,
        &work,
        &["--session", SESSION, "session.reset"],
        "session.reset on warm EXR session",
    )?;

    // 3. Second half on the SAME warm session: must respawn the killed Cycles
    //    worker cleanly, handle another resolution switch, and finish all frames.
    let part2 = work.join("part2.blood");
    fs::write(
        &part2,
        workloads::warm_exr_blood(
            half + 1,
            frames,
            frames,
            width,
            height,
            sw_w,
            sw_h,
            samples,
            device,
            "switch_after.exr",
            None,
        ),
    )?;
    run_ba_in(
        h,
        &work,
        &[
            "--session",
            SESSION,
            "run",
            part2.to_str().context("part2 path")?,
            "--no-qa",
        ],
        "ba run part2.blood (post-fault warm EXR)",
    )?;

    let daemon_pid_after =
        process::session_pid(&h.rt, SESSION)?.context("warm chaos-exr daemon vanished")?;
    ensure!(
        daemon_pid_before == daemon_pid_after,
        "warm session daemon restarted unexpectedly ({daemon_pid_before} -> {daemon_pid_after})"
    );

    // 4. Verify every EXR header (OpenEXR v2, ZIP16, beauty.{A,B,G,R}, exact size).
    let mut exr_hashes = Vec::with_capacity(frames as usize);
    let mut rel_frames = Vec::with_capacity(frames as usize);
    for f in 1..=frames {
        let rel = format!("exr/frame_{f:04}.exr");
        let (_, sha) = verify::verify_beauty_exr(&work.join(&rel), (width, height), true)?;
        exr_hashes.push(sha);
        rel_frames.push(rel);
    }
    verify::verify_beauty_exr(&work.join("switch_before.exr"), (sw_w, sw_h), true)?;
    verify::verify_beauty_exr(&work.join("switch_after.exr"), (sw_w, sw_h), true)?;

    // 5. Verify `ba image stats` (default + `--layer beauty` + `--layer normal`) and `ba image diff`.
    let mut stats_args: Vec<&str> = vec!["image", "stats"];
    stats_args.extend(rel_frames.iter().map(String::as_str));
    let stats_rows = parse_stats_lines(&run_ba_in(h, &work, &stats_args, "ba image stats EXRs")?)?;
    ensure!(
        stats_rows.len() == frames as usize,
        "expected {frames} stats rows, got {}",
        stats_rows.len()
    );
    for (i, row) in stats_rows.iter().enumerate() {
        assert_non_blank_stats(row, (width, height), &format!("frame_{:04}", i + 1))?;
    }

    let mut beauty_args: Vec<&str> = vec!["image", "stats", "--layer", "beauty"];
    beauty_args.extend(rel_frames.iter().map(String::as_str));
    let beauty_rows = parse_stats_lines(&run_ba_in(
        h,
        &work,
        &beauty_args,
        "ba image stats --layer beauty",
    )?)?;
    ensure!(
        beauty_rows.len() == frames as usize,
        "expected {frames} --layer beauty stats rows"
    );

    let sw_rows = parse_stats_lines(&run_ba_in(
        h,
        &work,
        &["image", "stats", "switch_before.exr", "switch_after.exr"],
        "ba image stats switched EXRs",
    )?)?;
    ensure!(sw_rows.len() == 2, "expected 2 switched EXR stats rows");
    for (i, row) in sw_rows.iter().enumerate() {
        assert_non_blank_stats(row, (sw_w, sw_h), &format!("switch_{i}"))?;
    }

    let norm_rows = parse_stats_lines(&run_ba_in(
        h,
        &work,
        &["image", "stats", "multi.exr", "--layer", "normal"],
        "ba image stats multi.exr --layer normal",
    )?)?;
    ensure!(norm_rows.len() == 1, "expected 1 normal-layer stats row");
    ensure!(
        (norm_rows[0]["width"].as_u64(), norm_rows[0]["height"].as_u64())
            == (Some(u64::from(width)), Some(u64::from(height))),
        "multi.exr normal layer dimensions mismatch"
    );

    let diff_rows = parse_stats_lines(&run_ba_in(
        h,
        &work,
        &["image", "diff", "--sequence", "exr/*.exr", "--layer", "beauty"],
        "ba image diff --sequence exr/*.exr",
    )?)?;
    ensure!(
        diff_rows.len() == (frames - 1) as usize,
        "expected {} sequence diff rows, got {}",
        frames - 1,
        diff_rows.len()
    );
    let mut animated_pairs = 0usize;
    for row in &diff_rows {
        if row["identical"] == false && row["changed_pixels"].as_u64().unwrap_or(0) > 0 {
            animated_pairs += 1;
        }
    }
    ensure!(
        animated_pairs == (frames - 1) as usize,
        "expected all {} consecutive EXR pairs to show motion, got {animated_pairs}",
        frames - 1
    );

    // 6. Verify `ba edit conform` -> MP4, `ba edit verify`, and `ba edit sheet` (non-blank).
    let size_arg = format!("{width}x{height}");
    run_ba_in(
        h,
        &work,
        &[
            "edit",
            "conform",
            "--project",
            ".",
            "--images",
            "exr/*.exr",
            "--fps",
            "24",
            "--size",
            &size_arg,
            "--gpu",
            "false",
            "--out",
            "shot.mp4",
        ],
        "ba edit conform EXR -> MP4",
    )?;
    let (mp4_bytes, mdat_bytes) = verify::verify_mp4_boxes(&work.join("shot.mp4"))?;
    run_ba_in(
        h,
        &work,
        &["edit", "verify", "--project", "."],
        "ba edit verify",
    )?;
    let rows_arg = frames.div_ceil(2).to_string();
    run_ba_in(
        h,
        &work,
        &[
            "edit",
            "sheet",
            "--project",
            ".",
            "--images",
            "exr/*.exr",
            "--cols",
            "2",
            "--rows",
            &rows_arg,
            "--labels",
            "--out",
            "sheet.png",
        ],
        "ba edit sheet EXRs",
    )?;
    let sheet_sha = verify::verify_png(&work.join("sheet.png"), None, true)?;

    // 7. Cleanly stop the warm session and confirm zero leaked daemon/workers.
    let workers_before_stop = process::child_cycles_workers(daemon_pid_after)?;
    guard.stop()?;
    ensure!(
        !process::session_locked(&h.rt, SESSION)?,
        "session {SESSION} lock remained held after stop"
    );
    let end = Instant::now() + Duration::from_secs(3);
    loop {
        let live = process::runtime_cycles_workers(&h.rt)?;
        if !workers_before_stop.iter().any(|p| live.contains(p)) {
            break;
        }
        ensure!(
            Instant::now() < end,
            "warm EXR session leaked ba-cycles-worker: {workers_before_stop:?}"
        );
        h.pause(Duration::from_millis(50))?;
    }
    if restarted_lane.is_some() {
        h.ready()?;
    }

    Ok(json!({
        "frames": frames,
        "width": width,
        "height": height,
        "switch_width": sw_w,
        "switch_height": sw_h,
        "device": device,
        "zip16_verified": true,
        "killed_cycles_workers": killed_cycles_workers,
        "restarted_lane": restarted_lane,
        "daemon_pid_preserved": true,
        "animated_pairs": animated_pairs,
        "mp4_bytes": mp4_bytes,
        "mp4_mdat_bytes": mdat_bytes,
        "sheet_sha256": sheet_sha,
        "exr_sha256": exr_hashes,
        "elapsed_s": started.elapsed().as_secs_f64(),
    }))
}