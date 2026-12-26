//! Jobs are queued on one session. Two separate CLI processes race the
//! cancellation; a third submits its replacement without waiting for either.
use crate::{Harness, Process, Workload};
use anyhow::{Context, Result, ensure};
use serde_json::{Value, json};
use std::{
    fs,
    path::Path,
    time::{Duration, Instant},
};

fn job_id(receipt: Value) -> Result<String> {
    Ok(receipt["job_id"]
        .as_str()
        .context("missing job id")?
        .to_owned())
}
fn submit(h: &Harness, w: &Workload, out: &Path) -> Result<Process> {
    Process::spawn(
        h.command()
            .args(h.render_args(w, out))
            .args(["--background", "true"]),
        h.deadline,
    )
}
fn wait(h: &Harness, id: &str, state: &str) -> Result<Value> {
    loop {
        let text = h.ba(&["job.wait", "--job_id", id, "--timeout_ms", "3000"])?;
        let done: Value = serde_json::from_str(&text)?;
        if done["timed_out"] == true {
            continue;
        }
        ensure!(
            done["state"] == state,
            "job {id} expected {state}, got {}",
            done["state"]
        );
        return Ok(done);
    }
}
fn cancel_submitted_best_effort(h: &Harness, ids: &[String]) {
    let budget = Instant::now() + Duration::from_secs(10);
    for id in ids {
        let _ = crate::process::capture(
            h.command().args(["job.cancel", "--job_id", id]),
            budget,
        );
    }
    for id in ids {
        while Instant::now() < budget {
            let Ok(text) = crate::process::capture(
                h.command()
                    .args(["job.wait", "--job_id", id, "--timeout_ms", "2000"]),
                budget,
            ) else {
                break;
            };
            let Ok(done) = serde_json::from_str::<Value>(&text) else {
                break;
            };
            if done["timed_out"] != true {
                break;
            }
        }
    }
}

pub fn cancel(h: &Harness, w: &Workload, extra: &[&str]) -> Result<Value> {
    if !extra.is_empty() {
        // Cloud renders (`--provider ...`) require foreground execution so the
        // CLI holds the pod lease lock; exercise live cancel-on-disconnect and
        // replacement submission against the real cloud workers.
        return cancel_cloud(h, w, extra);
    }
    let mut submitted = Vec::new();
    let result = cancel_inner(h, w, &mut submitted);
    if result.is_err() && !submitted.is_empty() {
        cancel_submitted_best_effort(h, &submitted);
    }
    result
}

fn check_background_job_alive(h: &Harness, id: &str) -> Result<()> {
    let text = h.ba(&["job.status", "--job_id", id])?;
    let status: Value = serde_json::from_str(&text).context("invalid job.status reply")?;
    let state = status["state"].as_str().unwrap_or("");
    if matches!(state, "succeeded" | "failed" | "cancelled") {
        let inelig = status
            .pointer("/result/farm_ineligibility")
            .or_else(|| status.get("farm_ineligibility"));
        let err = status.get("error").filter(|v| !v.is_null());
        anyhow::bail!(
            "job {id} exited with state={state} before appearing on farm watch (farm_ineligibility={inelig:?}, error={err:?})"
        );
    }
    Ok(())
}

fn cancel_cloud(h: &Harness, w: &Workload, extra: &[&str]) -> Result<Value> {
    let [a, c] = ["cancelled", "replacement"].map(|s| h.root.join(s));
    let mut long = w.clone();
    long.frames = long.frames.max(64);
    let mut stream = super::watch::subscribe_poll(h)?;
    let _initial = super::watch::initial_snapshot(&mut stream)?;
    let mut render = h.render(&long, &a, extra)?;
    loop {
        h.check()?;
        if let Some(sample) = stream.next().context("watch closed before cancel")?? {
            if sample.jobs.first().is_some_and(|j| {
                j.total == long.frames && j.stage == "render" && j.verified > 0 && j.in_flight > 0
            }) {
                break;
            }
            if sample
                .jobs
                .first()
                .is_some_and(|j| j.total == long.frames && j.stage == "complete")
            {
                anyhow::bail!("could not cancel before completion");
            }
        }
        if render.finished()? {
            match render.wait() {
                Ok(receipt) => anyhow::bail!(
                    "cloud render exited before cancel (farm_ineligibility={:?})",
                    receipt.get("farm_ineligibility")
                ),
                Err(err) => anyhow::bail!("cloud render failed before cancel: {err:#}"),
            }
        }
    }
    let old = h.renderer_pids()?;
    let cancel_start = Instant::now();
    // Dropping `render` terminates the foreground CLI, closing its session RPC
    // socket so `ba-daemon` cancels the active render and releases the OS `.use`
    // locks on the warm cloud pods.
    drop(render);
    let drain_until = Instant::now() + Duration::from_secs(60);
    loop {
        h.check()?;
        if let Some(sample) = stream.next().context("watch closed during cancel")?? {
            let active = sample.jobs.first().is_some_and(|j| {
                j.total == long.frames && matches!(j.stage.as_str(), "render" | "publishing")
            });
            if !active {
                let completed = sample
                    .jobs
                    .first()
                    .is_some_and(|j| j.total == long.frames && j.stage == "complete");
                ensure!(!completed, "cancelled cloud job completed instead of stopping");
                break;
            }
        }
        ensure!(
            Instant::now() < drain_until,
            "cancelled cloud job did not stop within 60s"
        );
    }
    let cancel_s = cancel_start.elapsed().as_secs_f64();
    drop(stream);

    let resubmit_start = Instant::now();
    let replacement = h.render(w, &c, extra)?;
    let delay = resubmit_start.elapsed();
    let done = replacement.wait()?;
    let rendered = done
        .get("frame_count")
        .or_else(|| done.get("frames_rendered"))
        .or_else(|| done.pointer("/detail/frames_rendered"))
        .and_then(Value::as_u64);
    ensure!(
        rendered == Some(u64::from(w.frames)),
        "incomplete replacement job receipt (expected {}, got {rendered:?})",
        w.frames
    );
    h.audit(w, &c)?;
    ensure!(
        !a.exists() || fs::read_dir(&a)?.next().is_none(),
        "cancelled job published files"
    );
    let current = h.renderer_pids()?;
    ensure!(
        !old.iter().any(|pid| current.contains(pid)),
        "old renderer survived cancel"
    );
    Ok(json!({
        "mode": "cloud_foreground",
        "cancel_s": cancel_s,
        "resubmit_ms": delay.as_secs_f64() * 1000.0,
        "frames": w.frames,
        "pre_cancel_renderers": old.len(),
    }))
}

fn cancel_inner(h: &Harness, w: &Workload, submitted: &mut Vec<String>) -> Result<Value> {
    let [a, b, c] = ["cancelled", "queued", "replacement"].map(|s| h.root.join(s));
    let mut long = w.clone();
    long.frames = long.frames.max(64);
    // Subscribe before submitting so a missing/refused `watch.sock` fails
    // without leaving a 64-frame background job running on the session.
    let mut stream = super::watch::subscribe_poll(h)?;
    let _initial = super::watch::initial_snapshot(&mut stream)?;
    let id = job_id(serde_json::from_str(&submit(h, &long, &a)?.wait()?)?)?;
    submitted.push(id.clone());
    let mut last_status_check = Instant::now();
    loop {
        h.check()?;
        let update = stream.next().context("watch closed before cancel")??;
        let is_heartbeat = update.is_none();
        if let Some(sample) = update {
            if sample.jobs.first().is_some_and(|j| {
                j.total == long.frames && j.stage == "render" && j.verified > 0 && j.in_flight > 0
            }) {
                break;
            }
            if sample
                .jobs
                .first()
                .is_some_and(|j| j.total == long.frames && j.stage == "complete")
            {
                anyhow::bail!("could not cancel before completion")
            }
        }
        if is_heartbeat || last_status_check.elapsed() >= Duration::from_millis(500) {
            check_background_job_alive(h, &id)?;
            last_status_check = Instant::now();
        }
    }
    drop(stream);
    let old = h.renderer_pids()?;
    let queued: Value = serde_json::from_str(&submit(h, w, &b)?.wait()?)?;
    let second_is_queued = queued["state"] == "queued";
    let second = job_id(queued)?;
    submitted.push(second.clone());
    ensure!(second_is_queued, "second submission did not overlap");
    let cancel = || {
        Process::spawn(
            h.command().args(["job.cancel", "--job_id", &id]),
            h.deadline,
        )
    };
    let start = Instant::now();
    let requests = [cancel()?, cancel()?];
    let new = submit(h, w, &c)?;
    let delay = start.elapsed();
    // Always collect the third submission's job ID before checking `delay` or
    // cancel receipts so an early failure cancels it instead of leaving the
    // session busy for the next scenario.
    let third_res = new
        .wait()
        .and_then(|text| Ok(serde_json::from_str::<Value>(&text)?))
        .and_then(job_id);
    if let Ok(ref third_id) = third_res {
        submitted.push(third_id.clone());
    }
    ensure!(
        delay < Duration::from_millis(100),
        "cancel to resubmit took {delay:?}"
    );
    let mut accepted = false;
    for request in requests {
        let v: Value = serde_json::from_str(&request.wait()?)?;
        ensure!(v["job_id"] == id, "unexpected cancellation target");
        accepted |= v["cancelled"] == true;
    }
    ensure!(accepted, "no cancellation acknowledged");
    let third = third_res?;
    ensure!(
        id != second && second != third && third != id,
        "job id collision"
    );
    wait(h, &id, "cancelled")?;
    for (job, out) in [(&second, &b), (&third, &c)] {
        let done = wait(h, job, "succeeded")?;
        ensure!(
            done["result"]["frame_count"] == w.frames,
            "incomplete job receipt"
        );
        h.audit(w, out)?;
    }
    ensure!(
        !a.exists() || fs::read_dir(&a)?.next().is_none(),
        "cancelled job published files"
    );
    let current = h.renderer_pids()?;
    ensure!(
        !old.iter().any(|pid| current.contains(pid)),
        "old renderer survived cancel"
    );
    Ok(
        json!({"resubmit_ms":delay.as_secs_f64()*1000.0,"jobs":[id,second,third],"frames":2*w.frames,"pre_cancel_renderers":old.len()}),
    )
}

pub fn repair(h: &Harness, w: &Workload) -> Result<Value> {
    let src = h.root.join("prime");
    let dst = h.root.join("corrupt");
    let receipt = h.render(w, &src, &[])?.wait()?;
    ensure!(
        receipt["frame_reuse"]["enabled"] == true,
        "verified store unavailable: {}",
        receipt["frame_reuse"]
    );
    let hashes = h.audit(w, &src)?;
    let wrong = hashes
        .iter()
        .position(|s| s != &hashes[0])
        .context("need two different frames")?
        + 1;
    fs::create_dir(&dst)?;
    fs::copy(
        src.join(format!("frame_{wrong:04}.png")),
        dst.join("frame_0001.png"),
    )?;
    fs::write(dst.join("frame_0002.png"), [])?;
    fs::write(dst.join("frame_0003.png"), b"garbage")?;
    let data = fs::read(src.join("frame_0004.png"))?;
    for name in ["frame_0004.png", "frame_0004.png.tmp"] {
        fs::write(dst.join(name), &data[..data.len() / 2])?;
    }
    h.render(w, &dst, &[])?.wait()?;
    let report: Value = serde_json::from_slice(&fs::read(dst.join("frame-report.json"))?)?;
    ensure!(
        report["hit_verified"] == w.frames
            && report["rematerialized"] == w.frames
            && report["rendered"] == 0
            && report["rejected"] == 0,
        "failed rematerialization: {report}"
    );
    ensure!(
        hashes == h.audit(w, &dst)?,
        "cache restore changed frame bytes"
    );
    Ok(report)
}
