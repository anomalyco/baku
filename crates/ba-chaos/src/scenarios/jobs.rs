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

pub fn cancel(h: &Harness, w: &Workload) -> Result<Value> {
    let mut submitted = Vec::new();
    let result = cancel_inner(h, w, &mut submitted);
    if result.is_err() && !submitted.is_empty() {
        cancel_submitted_best_effort(h, &submitted);
    }
    result
}

fn cancel_inner(h: &Harness, w: &Workload, submitted: &mut Vec<String>) -> Result<Value> {
    let [a, b, c] = ["cancelled", "queued", "replacement"].map(|s| h.root.join(s));
    let mut long = w.clone();
    long.frames = long.frames.max(64);
    // Subscribe before submitting so a missing/refused `watch.sock` fails
    // without leaving a 64-frame background job running on the session.
    let mut stream = super::watch::subscribe(h)?;
    let _initial = stream.next().context("missing initial snapshot")??;
    let id = job_id(serde_json::from_str(&submit(h, &long, &a)?.wait()?)?)?;
    submitted.push(id.clone());
    loop {
        let sample = stream.next().context("watch closed before cancel")??;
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
