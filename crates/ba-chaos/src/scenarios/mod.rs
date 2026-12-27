pub mod cloud;
pub mod dual_role;
pub mod ext_reconcile;
pub mod jobs;
pub mod lan;
pub mod physics;
pub mod preview_bku1;
pub mod swarm_cloud;
pub mod udp_proxy;
pub mod verify;
pub mod warm_exr;
pub mod watch;

use crate::{Harness, Profile, Workload, process};
use anyhow::{Context, Result, ensure};
use serde_json::{Value, json};
use std::{
    fs,
    path::Path,
    time::{Duration, Instant},
};

/// Read the public stream before starting the job; the history also contains
/// older completions for this session, so require a live transition first.
pub fn endurance(h: &Harness, w: &Workload, extra: &[&str]) -> Result<Value> {
    let mut full = w.clone();
    if h.cfg.run.profile == Profile::Nightmare {
        full.width = full.width.max(1920);
        full.height = full.height.max(1080);
        full.samples = full.samples.max(256);
    }
    let w = &full;
    let out = h.root.join(format!("endurance-{}", w.name));
    let mut stream = watch::subscribe_poll(h)?;
    let _initial = watch::initial_snapshot(&mut stream)?;
    let mut render = h.render(w, &out, extra)?;
    let mut live = false;
    let mut exited = None;
    let mut audit = None;
    for update in stream {
        h.check()?;
        if let Some(snapshot) = update?
            && let Some(job) = snapshot
                .jobs
                .first()
                .filter(|j| j.session == "chaos" && j.total == w.frames)
        {
            if job.stage == "render" || job.stage == "publishing" {
                live = true;
            }
            if live && job.stage == "complete" {
                ensure!(
                    job.verified == job.total && job.in_flight == 0,
                    "invalid completion counters"
                );
                // No CLI wait, sleep or retry before enumerating the directory.
                audit = Some(h.audit(w, &out)?);
                break;
            }
        }
        if render.finished()?
            && exited.get_or_insert_with(Instant::now).elapsed() > Duration::from_secs(3)
        {
            break;
        }
    }
    let receipt = render.wait()?;
    let hashes = audit.with_context(|| {
        format!(
            "missing live BKU1 completion ({:?})",
            receipt.get("farm_ineligibility")
        )
    })?;
    let mut parity = vec![];
    // Per-worker `--worker <id>` parity compares paired LAN workers against
    // Home; in cloud-only topologies there are no paired LAN workers, so skip
    // LAN-only parity cleanly.
    if h.cfg.run.strict_parity_db > 0.0 && !h.workers.is_empty() {
        let mut pair = w.clone();
        pair.frames = pair.frames.min(4);
        let reference = h.root.join(format!("ref-{}", w.name));
        h.render(&pair, &reference, &["--worker", "home"])?.wait()?;
        h.audit(&pair, &reference)?;
        for lane in &h.workers {
            let test = h
                .root
                .join(format!("compare-{}-{}", w.name, lane.worker.name));
            h.render(&pair, &test, &["--worker", &lane.id])?.wait()?;
            h.audit(&pair, &test)?;
            let db = psnr(&reference, &test, pair.frames)?;
            ensure!(
                db >= h.cfg.run.strict_parity_db,
                "{} parity {db:.2} dB",
                lane.worker.name
            );
            parity.push(json!({"worker":lane.worker.name,"db":db.min(200.0)}));
        }
        ensure!(!parity.is_empty(), "parity needs a comparison worker");
    }
    Ok(
        json!({"published":hashes.len(),"width":w.width,"height":w.height,"samples":w.samples,"sha256":hashes,"parity":parity}),
    )
}

pub(super) fn psnr(a: &Path, b: &Path, frames: u32) -> Result<f64> {
    let (mut sum, mut n) = (0.0, 0u64);
    for i in 1..=frames {
        let path = format!("frame_{i:04}.png");
        let a = image::open(a.join(&path))?.into_rgb8();
        let b = image::open(b.join(&path))?.into_rgb8();
        ensure!(
            a.dimensions() == b.dimensions(),
            "mismatched frame geometry"
        );
        for (&x, &y) in a.iter().zip(b.iter()) {
            sum += f64::from(x.abs_diff(y)).powi(2);
        }
        n += a.len() as u64;
    }
    Ok(10.0 * (255.0 * 255.0 * n as f64 / sum).log10())
}

pub fn crash(h: &Harness, w: &Workload, flags: &[&str]) -> Result<Value> {
    let first = h.root.join("interrupted");
    let mut stream = watch::subscribe_poll(h)?;
    let _initial = watch::initial_snapshot(&mut stream)?;
    let mut render = h.render(w, &first, flags)?;
    loop {
        h.check()?;
        if let Some(state) = stream.next().context("watch ended")??
            && state
                .jobs
                .first()
                .is_some_and(|j| j.stage == "render" && j.in_flight > 0 && j.verified > 0)
            && (flags.is_empty()
                || state
                    .nodes
                    .iter()
                    .any(|n| n.role == "cloud" && !n.leased_frames.is_empty()))
        {
            break;
        }
        if render.finished()? {
            match render.wait() {
                Ok(receipt) => anyhow::bail!(
                    "no live lease for Home crash (render exited early; farm_ineligibility={:?})",
                    receipt.get("farm_ineligibility")
                ),
                Err(err) => anyhow::bail!("no live lease for Home crash: {err:#}"),
            }
        }
    }
    drop(stream);
    process::stop_broker(&h.rt, "KILL")?;
    ensure!(
        render.wait().is_err(),
        "interrupted render reported success"
    );
    ensure!(
        !first.exists()
            || !fs::read_dir(&first)?
                .flatten()
                .any(|f| f.path().extension().is_some_and(|e| e == "png")),
        "interrupted job leaked frames"
    );
    let start = Instant::now();
    let snapshot = h.resume_home_broker()?;
    h.ready()?;
    ensure!(
        snapshot.active_pods == 0,
        "cloud capacity remained after restart"
    );
    for child in &h.viewers {
        ensure!(
            child.borrow_mut().child.try_wait()?.is_none(),
            "native viewer exited"
        )
    }
    let rejoined = start.elapsed().as_secs_f64();
    // The restart must deliver a new, full snapshot on each paired route,
    // not just leave a viewer process waiting for its broker.
    if h.cfg
        .watchers
        .iter()
        .any(|v| v.kind == "iroh" || v.kind == "baku_ui")
    {
        watch::verify_routes(h)?;
    }
    let retry = h.root.join("recovered");
    h.render(w, &retry, &[])?.wait()?;
    h.audit(w, &retry)?;
    Ok(json!({"rejoined_s":rejoined,"recovered":w.frames,"viewers_alive":h.viewers.len()}))
}
