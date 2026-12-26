//! H3 (`physics_farm_chaos`): deterministic animated physics workload covering
//! `ba-links` (rods/chains, coupled 6-DOF rigid body, point joints, and
//! triangle-mesh collider), `SoftSolver` (`Obj.soft_body`), and `ba-cloth-gpu`
//! (`Obj.cloth` on GPU-enabled hosts), rendered across the farm (local, mixed
//! LAN+cloud, or cloud-only) with mid-flight worker `SIGKILL` & lease recovery,
//! frame completeness, deterministic checksum/PSNR parity, and zero stale
//! leases.

use crate::{
    Harness, Profile,
    config::Workload,
    process,
    scenarios::{psnr, verify, watch},
    workloads,
};
use anyhow::{Context, Result, ensure};
use serde_json::{Value, json};
use std::{
    fs,
    path::Path,
    time::{Duration, Instant},
};

fn run_ba_session(h: &Harness, cwd: &Path, args: &[&str], label: &str) -> Result<String> {
    h.check()?;
    let mut cmd = h.command();
    cmd.current_dir(cwd).args(args);
    process::capture_diag(&mut cmd, h.deadline).with_context(|| label.to_owned())
}

fn physics_workload(h: &Harness, base: &Workload) -> Workload {
    let (width, height, samples, frames, chunk_size) = match h.cfg.run.profile {
        Profile::Quick => (192u32, 128u32, 16u32, 16u32, 1u32),
        Profile::Standard => (320u32, 200u32, 24u32, 24u32, 2u32),
        Profile::Nightmare => (
            base.width.clamp(640, 1280),
            base.height.clamp(360, 720),
            base.samples.clamp(32, 128),
            base.frames.clamp(32, 96),
            2u32,
        ),
    };
    Workload {
        name: "physics-chaos".into(),
        scene: "physics".into(),
        width,
        height,
        samples,
        frames,
        chunk_size,
        calibration: base.calibration.clone(),
    }
}

fn worker_leased_frames(status: &Value, lane_id: &str) -> Vec<u32> {
    let Some(ws) = status.get("workers").and_then(Value::as_array) else {
        return Vec::new();
    };
    for w in ws {
        let id = w.get("id").and_then(Value::as_str).unwrap_or("");
        if id == lane_id || id.starts_with(lane_id) || lane_id.starts_with(id) {
            if w.get("state").and_then(Value::as_str) != Some("rendering") {
                return Vec::new();
            }
            return w
                .get("leased")
                .and_then(Value::as_array)
                .map(|arr| {
                    arr.iter()
                        .filter_map(Value::as_u64)
                        .filter_map(|n| u32::try_from(n).ok())
                        .collect()
                })
                .unwrap_or_default();
        }
    }
    Vec::new()
}

fn status_has_cloud_lease(status: &Value) -> bool {
    status
        .get("workers")
        .and_then(Value::as_array)
        .is_some_and(|ws| {
            ws.iter().any(|w| {
                w.get("role").and_then(Value::as_str) == Some("cloud")
                    && w.get("leased")
                        .and_then(Value::as_array)
                        .is_some_and(|arr| !arr.is_empty())
            })
        })
}

fn watch_has_cloud_lease(snap: &ba_ui_rpc::binary::farm::Snapshot) -> bool {
    snap.nodes
        .iter()
        .any(|n| n.role == "cloud" && !n.leased_frames.is_empty())
}

fn stale_status_leases(snap: &Value) -> Vec<(String, usize)> {
    let Some(ws) = snap.get("workers").and_then(Value::as_array) else {
        return Vec::new();
    };
    ws.iter()
        .filter_map(|w| {
            let leased = w
                .get("leased")
                .and_then(Value::as_array)
                .map_or(0, Vec::len);
            (leased > 0).then(|| {
                let id = w
                    .get("id")
                    .and_then(Value::as_str)
                    .unwrap_or("<unknown>")
                    .to_owned();
                (id, leased)
            })
        })
        .collect()
}

fn stale_watch_leases(snap: &ba_ui_rpc::binary::farm::Snapshot) -> Vec<(String, usize)> {
    snap.nodes
        .iter()
        .filter(|n| !n.leased_frames.is_empty())
        .map(|n| (n.id.clone(), n.leased_frames.len()))
        .collect()
}

fn assert_no_stale_leases(h: &Harness) -> Result<()> {
    h.ready()?;
    // Wait past `ba-daemon`'s 100 ms `status.json` publish coalesce window and
    // 1 s broker tick, verifying both a live `BKU1` `FarmWatch` snapshot (when
    // reachable) and `status.json`.
    let until = Instant::now() + Duration::from_secs(3);
    loop {
        let watch_stale = watch::probe_snapshot(h)
            .ok()
            .map(|s| stale_watch_leases(&s))
            .unwrap_or_default();
        let status_stale = h
            .status()
            .ok()
            .map(|s| stale_status_leases(&s))
            .unwrap_or_default();
        if watch_stale.is_empty() && status_stale.is_empty() {
            return Ok(());
        }
        if Instant::now() >= until {
            let (id, leased) = watch_stale
                .first()
                .or_else(|| status_stale.first())
                .expect("checked non-empty");
            anyhow::bail!("stale lease remained on worker {id:?}: {leased} frame(s)");
        }
        h.pause(Duration::from_millis(100))?;
    }
}

pub fn run(h: &Harness, base: &Workload, tag: &str, cloud_flags: &[&str]) -> Result<Value> {
    let started = Instant::now();
    let pw = physics_workload(h, base);
    let work = h.root.join(format!("h3-physics-{tag}"));
    fs::create_dir_all(&work)?;

    // GPU cloth (`ba-cloth-gpu` Solver) requires a GPU; `ba-links` is pure CPU
    // and `SoftSolver` uses GPU with a deterministic CPU XPBD fallback.
    let include_gpu_cloth = h.cfg.home.device != "CPU";

    // 1. Solve `ba-links` + `SoftSolver` (+ `ba-cloth-gpu` on GPU) twice to
    //    verify deterministic simulation and emit the farm-distributable `.blend`.
    let blend_a = work.join("physics_a.blend");
    let script_a = work.join("physics_a.blood");
    fs::write(
        &script_a,
        workloads::physics_blood(
            pw.frames,
            true,
            include_gpu_cloth,
            Some(&blend_a),
            Some("sim_a"),
        ),
    )?;
    run_ba_session(h, &work, &["session.reset"], "session.reset (physics a)")?;
    run_ba_session(
        h,
        &work,
        &["run", script_a.to_str().context("script_a path")?, "--no-qa"],
        "ba run physics_a.blood",
    )?;
    let sim_a_f1 = verify::verify_png(&work.join("sim_a_f1.png"), Some((128, 96)), true)?;
    let sim_a_fend = verify::verify_png(&work.join("sim_a_fend.png"), Some((128, 96)), true)?;
    ensure!(
        sim_a_f1 != sim_a_fend,
        "physics simulation produced identical frame 1 and frame {}",
        pw.frames
    );
    ensure!(
        blend_a.is_file() && fs::metadata(&blend_a)?.len() > 0,
        "physics_a.blend was not written"
    );

    // Second deterministic `ba-links` + `SoftSolver` solve (CPU-deterministic
    // check on the saved `.blend` and Workbench snapshots).
    let blend_b = work.join("physics_b.blend");
    let script_b = work.join("physics_b.blood");
    fs::write(
        &script_b,
        workloads::physics_blood(
            pw.frames,
            false,
            false,
            Some(&blend_b),
            Some("sim_b"),
        ),
    )?;
    run_ba_session(h, &work, &["session.reset"], "session.reset (physics b)")?;
    run_ba_session(
        h,
        &work,
        &["run", script_b.to_str().context("script_b path")?, "--no-qa"],
        "ba run physics_b.blood",
    )?;
    let blend_a_sha = verify::sha256_hex(&fs::read(&blend_a)?);
    let blend_b_sha = verify::sha256_hex(&fs::read(&blend_b)?);
    let links_blend_identical = blend_a_sha == blend_b_sha;
    let sim_b_f1 = verify::verify_png(&work.join("sim_b_f1.png"), Some((128, 96)), true)?;
    let sim_b_fend = verify::verify_png(&work.join("sim_b_fend.png"), Some((128, 96)), true)?;
    ensure!(
        sim_b_f1 != sim_b_fend,
        "ba-links chain did not animate between frame 1 and frame {}",
        pw.frames
    );

    // 2. Open the baked `physics_a.blend` in the main session so Home and every
    //    local/LAN/cloud worker evaluate the exact same document.
    run_ba_session(
        h,
        &work,
        &["session.open", "--path", blend_a.to_str().context("blend_a path")?],
        "session.open physics_a.blend",
    )?;

    // 3. Render across the farm with mid-flight SIGKILL + lease recovery.
    let out = work.join("farm-out");
    let mut render = h.render(&pw, &out, cloud_flags)?;
    let mut killed_lane = None;
    let mut killed_leased_frames: Vec<u32> = Vec::new();
    let mut saw_cloud_lease = false;

    if let Some(lane) = h.workers.first() {
        let wait_until = Instant::now() + Duration::from_secs(180);
        loop {
            h.check()?;
            if let Ok(snap) = h.status() {
                saw_cloud_lease |= status_has_cloud_lease(&snap);
                let leased = worker_leased_frames(&snap, &lane.id);
                if !leased.is_empty() {
                    killed_leased_frames = leased;
                    lane.signal("KILL")?;
                    lane.restart()?;
                    killed_lane = Some(lane.worker.name.clone());
                    break;
                }
            }
            if render.finished()? || Instant::now() >= wait_until {
                break;
            }
            h.pause(Duration::from_millis(50))?;
        }
    }
    if !saw_cloud_lease
        && !cloud_flags.is_empty()
        && !render.finished()?
        && let Ok(mut stream) = watch::subscribe_poll(h)
    {
        while !render.finished()? {
            h.check()?;
            if let Some(Ok(Some(snap))) = stream.next()
                && watch_has_cloud_lease(&snap)
            {
                saw_cloud_lease = true;
                break;
            }
        }
    }

    let _receipt = render.wait().context("physics farm render.sequence")?;
    let hashes = h.audit(&pw, &out)?;
    ensure!(
        hashes.first() != hashes.last(),
        "farm-rendered physics frame 1 and frame {} were identical",
        pw.frames
    );

    if !h.workers.is_empty() {
        h.ready()?;
    }
    assert_no_stale_leases(h)?;

    // 4. Deterministic checksum / PSNR parity across local Home vs remote/cloud.
    let mut parity = Vec::new();
    let cloud_only = cloud_flags.contains(&"--cloud-only");
    if h.cfg.run.strict_parity_db > 0.0 {
        let mut pair = pw.clone();
        pair.frames = pw.frames.min(4);
        let reference = work.join("ref-home");
        h.render(&pair, &reference, &["--worker", "home"])?
            .wait()
            .context("physics reference render on home")?;
        let ref_hashes = h.audit(&pair, &reference)?;

        let farm_db = psnr(&reference, &out, pair.frames)?;
        let farm_exact = ref_hashes
            .iter()
            .zip(hashes.iter())
            .filter(|(a, b)| a == b)
            .count();
        ensure!(
            farm_db >= h.cfg.run.strict_parity_db,
            "physics farm-vs-home parity {farm_db:.2} dB < {:.2} dB",
            h.cfg.run.strict_parity_db
        );
        parity.push(json!({
            "target": if cloud_only { "cloud-only" } else if !cloud_flags.is_empty() { "mixed-farm" } else { "farm" },
            "db": farm_db.min(200.0),
            "exact_sha256_frames": farm_exact,
            "compared_frames": pair.frames,
        }));

        for lane in &h.workers {
            let cmp_dir = work.join(format!("cmp-{}", lane.worker.name));
            h.render(&pair, &cmp_dir, &["--worker", &lane.id])?
                .wait()
                .with_context(|| format!("physics parity render on {}", lane.worker.name))?;
            let cmp_hashes = h.audit(&pair, &cmp_dir)?;
            let db = psnr(&reference, &cmp_dir, pair.frames)?;
            let exact = ref_hashes
                .iter()
                .zip(cmp_hashes.iter())
                .filter(|(a, b)| a == b)
                .count();
            ensure!(
                db >= h.cfg.run.strict_parity_db,
                "physics worker {} parity {db:.2} dB < {:.2} dB",
                lane.worker.name,
                h.cfg.run.strict_parity_db
            );
            parity.push(json!({
                "target": lane.worker.name,
                "db": db.min(200.0),
                "exact_sha256_frames": exact,
                "compared_frames": pair.frames,
            }));
        }
    }

    assert_no_stale_leases(h)?;

    Ok(json!({
        "frames": pw.frames,
        "width": pw.width,
        "height": pw.height,
        "samples": pw.samples,
        "softbody_verified": true,
        "gpu_cloth_verified": include_gpu_cloth,
        "links_blend_identical": links_blend_identical,
        "blend_sha256": blend_a_sha,
        "killed_lane": killed_lane,
        "killed_leased_frames": killed_leased_frames,
        "saw_cloud_lease": saw_cloud_lease,
        "cloud_flags_used": !cloud_flags.is_empty(),
        "stale_leases": 0,
        "parity": parity,
        "elapsed_s": started.elapsed().as_secs_f64(),
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use ba_ui_rpc::binary::farm::{Node, Snapshot};

    #[test]
    fn stale_lease_extractors_ignore_empty_and_report_active() {
        let status = json!({
            "workers": [
                {"id": "w-idle", "leased": []},
                {"id": "w-busy", "leased": [3, 4]},
                {"id": "w-none"}
            ]
        });
        assert_eq!(stale_status_leases(&status), vec![("w-busy".to_owned(), 2)]);
        assert!(stale_status_leases(&json!({})).is_empty());

        let make_node = |id: String, leased_frames: Vec<i32>| Node {
            id,
            label: String::new(),
            role: "worker".into(),
            cycles: String::new(),
            state: "idle".into(),
            path: String::new(),
            congestion: String::new(),
            active_job_session: String::new(),
            provider: String::new(),
            preset: String::new(),
            last_error: String::new(),
            leased_frames,
            verified_frames: 0,
            frame_ms_ema: 0,
            rtt_us: 0,
            rtt_baseline_us: 0,
            tx_bps: 0,
            rx_bps: 0,
            peer_tx_bps: 0,
            peer_rx_bps: 0,
            cache_used_bytes: 0,
            cache_budget_bytes: 0,
            cache_hit_bytes: 0,
            warm_remaining_s: 0,
            rate_micro_hr: 0,
            relay_peer_id: String::new(),
            health_status: "healthy".into(),
            outbox_frames: 0,
            grace_remaining_s: 0,
        };
        let snap = Snapshot {
            nodes: vec![make_node("a".repeat(64), vec![]), make_node("b".repeat(64), vec![7])],
            ..Snapshot::default()
        };
        assert_eq!(stale_watch_leases(&snap), vec![("b".repeat(64), 1)]);
        assert!(!watch_has_cloud_lease(&snap));
        let mut cloud_node = make_node("c".repeat(64), vec![3]);
        cloud_node.role = "cloud".into();
        let mixed_snap = Snapshot {
            nodes: vec![make_node("a".repeat(64), vec![1]), cloud_node],
            ..Snapshot::default()
        };
        assert!(watch_has_cloud_lease(&mixed_snap));
    }

    #[test]
    fn status_cloud_lease_detects_cloud_alongside_lan_workers() {
        let lan_only = json!({
            "workers": [
                {"id": "home", "role": "home", "leased": [1]},
                {"id": "lan-1", "role": "lan", "leased": [2]},
                {"id": "cloud-1", "role": "cloud", "leased": []},
            ]
        });
        assert!(!status_has_cloud_lease(&lan_only));

        let mixed = json!({
            "workers": [
                {"id": "lan-1", "role": "lan", "leased": [2]},
                {"id": "cloud-1", "role": "cloud", "leased": [5]},
            ]
        });
        assert!(status_has_cloud_lease(&mixed));
    }
}