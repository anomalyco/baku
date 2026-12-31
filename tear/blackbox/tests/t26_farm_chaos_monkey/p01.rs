//! T26 p01: Baku Farm Chaos Monkey — sequential/simultaneous broker SIGKILLs,
//! natural disconnect-grace expiry, render-child SIGKILL recovery and decline,
//! a survivor-completeness property, and a loopback cloud-only pod kill storm.
//!
//! Zero internal crate imports; drives real \`ba\`/\`ba-daemon\` processes only.

use crate::farm_deep_common::cloud_mock::{
    Api, CloudMock, KEY, assert_redacted, farm_down, farm_reconcile, install_lab, new_cloud_home,
    no_use_locks, read_ledger,
};
use crate::farm_deep_common::*;
use ba_tear_bb::locks::{is_flock_held, process_alive, send_signal, wait_lock_gone};
use ba_tear_bb::oracles::image_diff;
use ba_tear_bb::{
    FarmCluster, FarmNode, Sandbox, bb_property, require_blood, require_cloud_mock, require_cycles,
    wait_until, wait_until_some,
};
use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;
use std::time::Duration;
use tear_pbt::prelude::*;

const SCENE_SCRIPT: &str = r#"use baku;

pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    s.render_engine("CYCLES")?
    s.sky(0.08, 0.12, 0.18)?
    let mat = s.material("Mat", baku.pbr(0.8, 0.25, 0.2, 0.1, 0.4))?
    let b = s.box("Cube", 1.2, 1.2, 1.2)?.at(0.0, 0.0, 0.6)?.mat(mat)?
    let _ = b.key_loc(0u32, -1.5, 0.0, 0.6)?
    let _ = b.key_loc(11u32, 1.5, 0.0, 0.6)?
    let _ = s.light(baku.point(500.0, 0.1).at(2.0, -2.0, 3.0))?
    s.shot(baku.Shot {
        frame: 0u32,
        name: "Cam",
        camera: baku.camera(42.0).at(0.0, -4.5, 1.8).look_at(0.0, 0.0, 0.6),
    })?
}
"#;

fn build_cluster(label: &str, workers: usize, slow: &SlowCyclesRuntime, prop: &str) -> FarmCluster {
    let cluster = FarmCluster::with_config(
        label,
        workers,
        json!({"loopback": true, "device": "CPU"}),
        Some(slow.bins.clone()),
    )
    .unwrap_or_else(|e| panic!("{prop}: create {workers}-worker cluster: {e:#}"));
    cluster
        .pair_all("film", Duration::from_secs(90))
        .unwrap_or_else(|e| panic!("{prop}: pair workers: {e:#}\n{}", cluster.home.dump_logs()));
    install_scene(&cluster.home.sb, "film", prop, SCENE_SCRIPT);
    cluster
}

fn local_oracle(frames: &[i32], width: u32, height: u32, prop: &str) -> tempfile::TempDir {
    let dir = tempfile::tempdir().expect("tempdir for local oracle");
    let local =
        Sandbox::new("t26-p01-oracle").unwrap_or_else(|e| panic!("{prop}: local sandbox: {e:#}"));
    install_scene(&local, "film", prop, SCENE_SCRIPT);
    let out = local
        .ba_json(
            "film",
            "render.sequence",
            &json!({
                "out_dir": path_str(dir.path()),
                "frames": frames,
                "width": width,
                "height": height,
                "samples": 1u32,
                "engine": "CYCLES",
                "device": "CPU"
            }),
        )
        .unwrap_or_else(|e| panic!("{prop}: local oracle render: {e:#}"));
    let result = ok_json(&out, prop);
    assert_eq!(
        result["frames_rendered"].as_u64(),
        Some(frames.len() as u64),
        "{prop}: local oracle did not render every frame: {result}"
    );
    dir
}

fn wait_worker_leased(
    home: &FarmNode,
    wid: &str,
    job_id: &str,
    total: u64,
    min_retries: u64,
    timeout: Duration,
    prop: &str,
) -> Vec<i64> {
    wait_until_some(
        timeout,
        Duration::from_millis(40),
        &format!("worker {wid} holds a lease on job {job_id}"),
        || {
            let st = home.status().ok()?;
            let job = farm_job(&st, job_id)?;
            if job["stage"].as_str() != Some("render")
                || job["verified"].as_u64()? >= total
                || job["retries"].as_u64().unwrap_or(0) < min_retries
            {
                return None;
            }
            let leased = farm_worker(&st, wid)?["leased"].as_array()?;
            if leased.is_empty() {
                return None;
            }
            Some(leased.iter().filter_map(Value::as_i64).collect())
        },
    )
    .unwrap_or_else(|e| panic!("{prop}: {e:#}\n{}", home.dump_logs()))
}

fn wait_worker_gone_or_offline(home: &FarmNode, wid: &str, timeout: Duration, prop: &str) {
    wait_worker_state(
        home,
        wid,
        timeout,
        &format!("worker {wid} absent or offline"),
        prop,
        |w| {
            w.is_none_or(|row| {
                matches!(row["state"].as_str(), Some("offline" | "reconnecting"))
                    && row["leased"].as_array().is_some_and(Vec::is_empty)
            })
        },
    );
}

fn wait_worker_idle_empty(home: &FarmNode, wid: &str, timeout: Duration, prop: &str) {
    wait_worker_state(
        home,
        wid,
        timeout,
        &format!("worker {wid} idle with empty lease"),
        prop,
        |w| {
            w.is_some_and(|row| {
                row["state"].as_str() == Some("idle")
                    && row["leased"].as_array().is_some_and(Vec::is_empty)
            })
        },
    );
}

fn revoke_worker(home: &FarmNode, wid: &str, prop: &str) {
    let out = home
        .sb
        .ba(&["worker", "revoke", wid])
        .unwrap_or_else(|e| panic!("{prop}: run worker revoke {wid}: {e:#}"));
    out.assert_ok(prop);
}

fn kill_and_revoke_worker(home: &FarmNode, node: &FarmNode, wid: &str, prop: &str) {
    let pids = kill_broker_hard(node, prop);
    assert!(
        !pids.is_empty(),
        "{prop}: killed no broker PIDs on {}",
        node.name
    );
    // Best-effort observation of the disconnect; revocation fences the dead
    // worker immediately if transport loss has not propagated yet.
    let _ = wait_until(
        Duration::from_millis(250),
        Duration::from_millis(25),
        &format!("worker {wid} disconnect state"),
        || {
            home.status().ok().is_some_and(|st| {
                farm_worker(&st, wid)
                    .is_none_or(|w| matches!(w["state"].as_str(), Some("reconnecting" | "offline")))
            })
        },
    );
    revoke_worker(home, wid, prop);
    wait_worker_gone_or_offline(home, wid, Duration::from_secs(15), prop);
}

fn kill_broker_pair_simultaneous(
    node0: &FarmNode,
    node1: &FarmNode,
    prop: &str,
) -> (Vec<u32>, Vec<u32>) {
    let mut pids0 = verified_broker_pids(node0, "--farm-worker");
    let mut pids1 = verified_broker_pids(node1, "--farm-worker");
    pids0.sort_unstable();
    pids1.sort_unstable();
    assert!(
        !pids0.is_empty() && !pids1.is_empty(),
        "{prop}: expected live worker brokers on {} and {}",
        node0.name,
        node1.name
    );
    for &pid in pids0.iter().chain(pids1.iter()) {
        assert!(
            send_signal(pid, libc::SIGKILL),
            "{prop}: SIGKILL failed for broker pid {pid}"
        );
    }
    for node in [node0, node1] {
        for lock in node.broker_lock_paths() {
            assert!(
                wait_lock_gone(&lock, Duration::from_secs(10)),
                "{prop}: broker lock {} still held after simultaneous SIGKILL",
                lock.display()
            );
        }
    }
    (pids0, pids1)
}

fn broker_pids_sorted(node: &FarmNode, role: &str, prop: &str) -> Vec<u32> {
    let mut pids = verified_broker_pids(node, role);
    assert!(
        !pids.is_empty(),
        "{prop}: no verified {role} broker on {}",
        node.name
    );
    pids.sort_unstable();
    pids
}

fn assert_broker_unchanged(node: &FarmNode, role: &str, before: &[u32], prop: &str) {
    let mut now = verified_broker_pids(node, role);
    now.sort_unstable();
    assert_eq!(
        now.as_slice(),
        before,
        "{prop}: broker PIDs changed on {}",
        node.name
    );
    for &pid in before {
        assert!(
            process_alive(pid),
            "{prop}: broker pid {pid} died on {}",
            node.name
        );
    }
    let locks = node.broker_lock_paths();
    assert!(
        !locks.is_empty(),
        "{prop}: broker locks missing on {}",
        node.name
    );
    for lock in &locks {
        assert!(
            is_flock_held(lock),
            "{prop}: broker lock {} no longer held on {}",
            lock.display(),
            node.name
        );
    }
}

fn kill_one_render_child(node: &FarmNode, prop: &str) -> u32 {
    let pids = render_child_pids(node);
    assert!(
        !pids.is_empty(),
        "{prop}: no live render child on {}",
        node.name
    );
    let pid = pids[0];
    assert!(
        send_signal(pid, libc::SIGKILL),
        "{prop}: SIGKILL render child {pid} on {} failed",
        node.name
    );
    wait_until(
        Duration::from_secs(10),
        Duration::from_millis(20),
        &format!("render child {pid} exited on {}", node.name),
        || !process_alive(pid),
    )
    .unwrap_or_else(|e| panic!("{prop}: {e:#}"));
    pid
}

fn kill_fresh_render_child(node: &FarmNode, exclude: &[u32], prop: &str) -> u32 {
    let pid = wait_until_some(
        Duration::from_secs(25),
        Duration::from_millis(25),
        &format!("fresh render child on {}", node.name),
        || {
            render_child_pids(node)
                .into_iter()
                .find(|p| !exclude.contains(p))
        },
    )
    .unwrap_or_else(|e| panic!("{prop}: {e:#}"));
    assert!(
        send_signal(pid, libc::SIGKILL),
        "{prop}: SIGKILL render child {pid} on {} failed",
        node.name
    );
    wait_until(
        Duration::from_secs(10),
        Duration::from_millis(20),
        &format!("render child {pid} exited on {}", node.name),
        || !process_alive(pid),
    )
    .unwrap_or_else(|e| panic!("{prop}: {e:#}"));
    pid
}

fn wait_job_complete(
    home: &FarmNode,
    job_id: &str,
    total: u64,
    timeout: Duration,
    prop: &str,
) -> Value {
    wait_farm_job(
        home,
        timeout,
        &format!("job {job_id} complete"),
        prop,
        |j| {
            j["job"] == json!(job_id)
                && j["stage"] == json!("complete")
                && j["verified"] == json!(total)
        },
    )
}

fn assert_job_succeeded(sb: &Sandbox, job_id: &str, timeout_ms: u64, expected: u64, prop: &str) {
    let served = wait_job(sb, "film", job_id, timeout_ms, prop);
    assert_eq!(
        served["state"].as_str(),
        Some("succeeded"),
        "{prop}: job {job_id} did not succeed: {served}"
    );
    assert_eq!(
        served["result"]["frames_rendered"].as_u64(),
        Some(expected),
        "{prop}: job {job_id} result: {served}"
    );
}

fn lane_verified(job: &Value, wid: &str) -> u64 {
    job["lanes"].as_array().map_or(0, |lanes| {
        lanes
            .iter()
            .filter(|lane| lane["id"].as_str() == Some(wid))
            .map(|lane| lane["verified"].as_u64().unwrap_or(0))
            .sum()
    })
}

fn verify_partition(job: &Value, total: u64, prop: &str) {
    let home_frames = job["home_frames"].as_u64().unwrap_or(0);
    let lane_sum: u64 = job["lanes"].as_array().map_or(0, |lanes| {
        lanes
            .iter()
            .map(|lane| lane["verified"].as_u64().unwrap_or(0))
            .sum()
    });
    assert_eq!(
        home_frames + lane_sum,
        total,
        "{prop}: home_frames + lanes must partition total: {job}"
    );
}

fn snapshot_valid_pngs(
    dir: &Path,
    width: u32,
    height: u32,
    prop: &str,
) -> BTreeMap<String, FrameMeta> {
    let mut out = BTreeMap::new();
    for name in dir_entries(dir) {
        if name.starts_with('.') {
            continue;
        }
        assert!(
            !name.contains(".part") && !name.ends_with(".tmp") && !name.starts_with(".tmp"),
            "{prop}: visible temporary file {name} in {}",
            dir.display()
        );
        if !name.ends_with(".png") {
            continue;
        }
        assert!(
            name.starts_with("frame_"),
            "{prop}: unexpected visible output {name} in {}",
            dir.display()
        );
        let path = dir.join(&name);
        check_png(&path, width, height, prop);
        let meta = frame_meta(&path)
            .unwrap_or_else(|e| panic!("{prop}: frame_meta {}: {e:#}", path.display()));
        out.insert(name, meta);
    }
    out
}

fn verify_frame_dir(dir: &Path, frames: &[i32], width: u32, height: u32, prop: &str) {
    assert_files(dir, &frame_names(frames, "png"), prop);
    let mut hashes = BTreeSet::new();
    for &frame in frames {
        let path = dir.join(format!("frame_{frame:04}.png"));
        check_png(&path, width, height, prop);
        let meta = frame_meta(&path)
            .unwrap_or_else(|e| panic!("{prop}: frame_meta {}: {e:#}", path.display()));
        assert!(
            hashes.insert(meta.sha256),
            "{prop}: duplicate frame hash at frame {frame} in {}",
            dir.display()
        );
    }
}

fn verify_oracle_parity(
    dir: &Path,
    oracle: &Path,
    frames: &[i32],
    width: u32,
    height: u32,
    prop: &str,
) {
    for &frame in frames {
        let name = format!("frame_{frame:04}.png");
        let got = check_png(&dir.join(&name), width, height, prop);
        let want = check_png(&oracle.join(&name), width, height, prop);
        let diff = image_diff(&got, &want)
            .unwrap_or_else(|e| panic!("{prop}: image_diff frame {frame}: {e:#}"));
        assert!(
            diff.mae <= 1.0,
            "{prop}: frame {frame} differs from local oracle (mae={:.3})",
            diff.mae
        );
        assert!(
            diff.max_err <= 32,
            "{prop}: frame {frame} max_err {} > 32",
            diff.max_err
        );
        assert!(
            diff.changed_frac <= 0.05,
            "{prop}: frame {frame} changed_frac {:.4} > 0.05",
            diff.changed_frac
        );
    }
}

fn verify_provenance(job: &Value, dir: &Path, prop: &str) {
    if let Some(rows) = job.get("provenance").and_then(Value::as_array)
        && !rows.is_empty()
    {
        for row in rows {
            let frame = row["frame"]
                .as_i64()
                .unwrap_or_else(|| panic!("{prop}: provenance row missing frame: {row}"));
            let expected = row["sha256"]
                .as_str()
                .unwrap_or_else(|| panic!("{prop}: provenance row missing sha256: {row}"));
            let path = dir.join(format!("frame_{frame:04}.png"));
            let meta = frame_meta(&path)
                .unwrap_or_else(|e| panic!("{prop}: frame_meta {}: {e:#}", path.display()));
            assert_eq!(
                meta.sha256, expected,
                "{prop}: provenance sha256 mismatch for frame {frame}"
            );
        }
    }
}

/// P-BB-26-01-A: three real workers, sequential broker SIGKILL + revocation of
/// W0 then W1; the surviving W2 and home complete every frame, keep the lane
/// partition, and leave no render children behind.
#[test]
fn p_bb_26_01_three_worker_sequential_sigkill_storm() {
    let prop = "P-BB-26-01-A";
    let Some(real) = require_cycles(prop) else {
        return;
    };
    require_blood(prop);
    let slow = SlowCyclesRuntime::new(&real, 0.0, "p01-t1").expect("slow cycles runtime");
    let cluster = build_cluster("t26-p01-storm", 3, &slow, prop);
    let home = &cluster.home;
    let w0 = &cluster.workers[0];
    let w1 = &cluster.workers[1];
    let w2 = &cluster.workers[2];
    let wid0 = cluster.worker_ids[0].clone();
    let wid1 = cluster.worker_ids[1].clone();
    let wid2 = cluster.worker_ids[2].clone();
    for worker in &cluster.workers {
        set_node_cycles_delay(&worker.sb, 0.6);
    }
    set_node_cycles_delay(&home.sb, 1.5);
    let frames: Vec<i32> = (0..12).collect();
    let oracle = local_oracle(&frames, 128, 128, prop);
    let out_dir = home.sb.path("storm-out");
    let job_id = submit_bg_sequence(
        &home.sb,
        "film",
        json!({
            "out_dir": path_str(&out_dir),
            "frames": frames,
            "width": 128u32,
            "height": 128u32,
            "samples": 1u32,
            "engine": "CYCLES",
            "device": "CPU",
            "job_name": "p01-storm"
        }),
        prop,
    );
    let w0_leased = wait_worker_leased(home, &wid0, &job_id, 12, 0, Duration::from_secs(25), prop);
    assert!(
        !w0_leased.is_empty(),
        "{prop}: W0 never held a non-empty leased chunk"
    );
    kill_and_revoke_worker(home, w0, &wid0, prop);
    let w1_leased = wait_worker_leased(home, &wid1, &job_id, 12, 1, Duration::from_secs(25), prop);
    assert!(
        !w1_leased.is_empty(),
        "{prop}: W1 never held a non-empty leased chunk after W0 was revoked"
    );
    kill_and_revoke_worker(home, w1, &wid1, prop);
    set_node_cycles_delay(&w2.sb, 0.0);
    set_node_cycles_delay(&home.sb, 0.2);
    let job = wait_job_complete(home, &job_id, 12, Duration::from_secs(90), prop);
    assert_job_succeeded(&home.sb, &job_id, 30_000, 12, prop);
    assert_eq!(job["total"].as_u64(), Some(12), "{prop}: {job}");
    assert_eq!(job["in_flight"].as_u64(), Some(0), "{prop}: {job}");
    assert!(
        job["retries"].as_u64().unwrap_or(0) >= 2,
        "{prop}: two killed worker leases must be retried: {job}"
    );
    verify_partition(&job, 12, prop);
    let w2_verified = lane_verified(&job, &wid2);
    assert!(
        w2_verified > 0,
        "{prop}: surviving W2 must verify frames: {job}"
    );
    verify_frame_dir(&out_dir, &frames, 128, 128, prop);
    verify_oracle_parity(&out_dir, oracle.path(), &frames, 128, 128, prop);
    verify_provenance(&job, &out_dir, prop);
    wait_worker_idle_empty(home, &wid2, Duration::from_secs(20), prop);
    wait_worker_gone_or_offline(home, &wid0, Duration::from_secs(10), prop);
    wait_worker_gone_or_offline(home, &wid1, Duration::from_secs(10), prop);
    for worker in &cluster.workers {
        assert_no_render_children(worker, Duration::from_secs(20), prop);
    }
}

/// P-BB-26-01-B: simultaneous broker SIGKILL of W0 and W1 with NO revocation;
/// home expires both dead leases through the real stock disconnect grace, keeps
/// every previously-streamed PNG byte-identical, and W2 + home finish all 10.
#[test]
fn p_bb_26_01_simultaneous_double_sigkill_natural_grace_no_revoke() {
    let prop = "P-BB-26-01-B";
    let Some(real) = require_cycles(prop) else {
        return;
    };
    require_blood(prop);
    let slow = SlowCyclesRuntime::new(&real, 0.0, "p01-t2").expect("slow cycles runtime");
    let cluster = build_cluster("t26-p01-grace", 3, &slow, prop);
    let home = &cluster.home;
    let w0 = &cluster.workers[0];
    let w1 = &cluster.workers[1];
    let w2 = &cluster.workers[2];
    let wid0 = cluster.worker_ids[0].clone();
    let wid1 = cluster.worker_ids[1].clone();
    let wid2 = cluster.worker_ids[2].clone();
    for worker in &cluster.workers {
        set_node_cycles_delay(&worker.sb, 0.6);
    }
    set_node_cycles_delay(&home.sb, 1.2);
    let frames: Vec<i32> = (0..10).collect();
    let out_dir = home.sb.path("grace-out");
    let job_id = submit_bg_sequence(
        &home.sb,
        "film",
        json!({
            "out_dir": path_str(&out_dir),
            "frames": frames,
            "width": 128u32,
            "height": 128u32,
            "samples": 1u32,
            "engine": "CYCLES",
            "device": "CPU",
            "job_name": "p01-grace"
        }),
        prop,
    );
    let before = wait_until_some(
        Duration::from_secs(30),
        Duration::from_millis(40),
        "W0 and W1 hold leases while at least one frame is streamed",
        || {
            let st = home.status().ok()?;
            let job = farm_job(&st, &job_id)?;
            if job["stage"].as_str() != Some("render") || job["verified"].as_u64()? >= 10 {
                return None;
            }
            let w0_leased = farm_worker(&st, &wid0)
                .and_then(|w| w["leased"].as_array())
                .is_some_and(|leased| !leased.is_empty());
            let w1_leased = farm_worker(&st, &wid1)
                .and_then(|w| w["leased"].as_array())
                .is_some_and(|leased| !leased.is_empty());
            if !w0_leased || !w1_leased {
                return None;
            }
            let snapshot = snapshot_valid_pngs(&out_dir, 128, 128, prop);
            if snapshot.is_empty() {
                return None;
            }
            Some(snapshot)
        },
    )
    .unwrap_or_else(|e| panic!("{prop}: {e:#}\n{}", home.dump_logs()));
    let (pids0, pids1) = kill_broker_pair_simultaneous(w0, w1, prop);
    assert!(
        !pids0.is_empty() && !pids1.is_empty(),
        "{prop}: simultaneous kill missed a broker"
    );
    set_node_cycles_delay(&w2.sb, 0.0);
    let after = snapshot_valid_pngs(&out_dir, 128, 128, prop);
    for (name, meta) in &before {
        let now = after
            .get(name)
            .unwrap_or_else(|| panic!("{prop}: streamed frame {name} vanished after SIGKILL"));
        assert_eq!(
            now.sha256, meta.sha256,
            "{prop}: streamed frame {name} changed after SIGKILL"
        );
    }
    assert_job_succeeded(&home.sb, &job_id, 150_000, 10, prop);
    let job = wait_job_complete(home, &job_id, 10, Duration::from_secs(30), prop);
    assert_eq!(job["total"].as_u64(), Some(10), "{prop}: {job}");
    assert!(
        job["retries"].as_u64().unwrap_or(0) > 0,
        "{prop}: grace-expired leases must be retried: {job}"
    );
    verify_partition(&job, 10, prop);
    let w2_verified = lane_verified(&job, &wid2);
    assert!(
        w2_verified > 0,
        "{prop}: surviving W2 must verify frames after grace expiry: {job}"
    );
    let final_snap = snapshot_valid_pngs(&out_dir, 128, 128, prop);
    for (name, meta) in &before {
        let now = final_snap
            .get(name)
            .unwrap_or_else(|| panic!("{prop}: streamed frame {name} vanished after completion"));
        assert_eq!(
            now.sha256, meta.sha256,
            "{prop}: previously streamed frame {name} changed"
        );
    }
    verify_frame_dir(&out_dir, &frames, 128, 128, prop);
    wait_worker_gone_or_offline(home, &wid0, Duration::from_secs(15), prop);
    wait_worker_gone_or_offline(home, &wid1, Duration::from_secs(15), prop);
    wait_worker_idle_empty(home, &wid2, Duration::from_secs(20), prop);
    for worker in [w0, w1] {
        assert_no_render_children(worker, Duration::from_secs(30), prop);
    }
}

/// P-BB-26-01-C: killing only W0's render child leaves W0's broker PID and lock
/// intact; the pinned chunk is retried and all four frames match the local
/// oracle before W0 returns idle with zero render children.
#[test]
fn p_bb_26_01_render_child_sigkill_broker_survives_and_recovers() {
    let prop = "P-BB-26-01-C";
    let Some(real) = require_cycles(prop) else {
        return;
    };
    require_blood(prop);
    let slow = SlowCyclesRuntime::new(&real, 0.0, "p01-t3").expect("slow cycles runtime");
    let cluster = build_cluster("t26-p01-child", 1, &slow, prop);
    let home = &cluster.home;
    let w0 = &cluster.workers[0];
    let wid0 = cluster.worker_ids[0].clone();
    set_node_cycles_delay(&w0.sb, 1.2);
    let locks = w0.broker_lock_paths();
    assert!(!locks.is_empty(), "{prop}: worker broker locks missing");
    for lock in &locks {
        assert!(
            is_flock_held(lock),
            "{prop}: broker lock {} not held before kill",
            lock.display()
        );
    }
    let broker_before = broker_pids_sorted(w0, "--farm-worker", prop);
    let frames: Vec<i32> = (0..4).collect();
    let oracle = local_oracle(&frames, 128, 128, prop);
    // (a) Unpinned distributed run: a single external SIGKILL of W0's render
    // child keeps W0's broker alive and automatically retries the chunk.
    set_node_cycles_delay(&home.sb, 1.5);
    let out_dir = home.sb.path("child-out");
    let job_id = submit_bg_sequence(
        &home.sb,
        "film",
        json!({
            "out_dir": path_str(&out_dir),
            "frames": frames,
            "width": 128u32,
            "height": 128u32,
            "samples": 1u32,
            "engine": "CYCLES",
            "device": "CPU",
            "job_name": "p01-child"
        }),
        prop,
    );
    let _ = wait_worker_leased(home, &wid0, &job_id, 4, 0, Duration::from_secs(25), prop);
    wait_until_some(
        Duration::from_secs(25),
        Duration::from_millis(25),
        "W0 render child appears",
        || {
            let pids = render_child_pids(w0);
            (!pids.is_empty()).then_some(())
        },
    )
    .unwrap_or_else(|e| panic!("{prop}: {e:#}\n{}", home.dump_logs()));
    let killed = kill_one_render_child(w0, prop);
    assert_ne!(killed, 0, "{prop}: bad killed child pid");
    assert_broker_unchanged(w0, "--farm-worker", &broker_before, prop);
    set_node_cycles_delay(&w0.sb, 0.0);
    set_node_cycles_delay(&home.sb, 0.0);
    assert_job_succeeded(&home.sb, &job_id, 45_000, 4, prop);
    let job = wait_job_complete(home, &job_id, 4, Duration::from_secs(30), prop);
    assert_eq!(job["verified"].as_u64(), Some(4), "{prop}: {job}");
    assert_eq!(job["total"].as_u64(), Some(4), "{prop}: {job}");
    assert!(
        job["retries"].as_u64().unwrap_or(0) >= 1,
        "{prop}: killed chunk must be retried: {job}"
    );
    verify_partition(&job, 4, prop);
    verify_frame_dir(&out_dir, &frames, 128, 128, prop);
    verify_oracle_parity(&out_dir, oracle.path(), &frames, 128, 128, prop);
    verify_provenance(&job, &out_dir, prop);
    wait_worker_idle_empty(home, &wid0, Duration::from_secs(20), prop);
    assert_broker_unchanged(w0, "--farm-worker", &broker_before, prop);
    assert_no_render_children(w0, Duration::from_secs(20), prop);

    // (b) Pinned run intentionally fails closed on render-child SIGKILL with
    // structured diagnostic, keeping the broker alive so a subsequent pinned
    // frame still succeeds on the same broker PID.
    set_node_cycles_delay(&w0.sb, 1.2);
    let pin_dir = home.sb.path("child-pinned-fail");
    let pin_id = submit_bg_sequence(
        &home.sb,
        "film",
        json!({
            "out_dir": path_str(&pin_dir),
            "frames": [0, 1],
            "width": 128u32,
            "height": 128u32,
            "samples": 1u32,
            "engine": "CYCLES",
            "device": "CPU",
            "worker": wid0.as_str(),
            "job_name": "p01-child-pinned"
        }),
        prop,
    );
    wait_until_some(
        Duration::from_secs(25),
        Duration::from_millis(25),
        "pinned W0 render child appears",
        || (!render_child_pids(w0).is_empty()).then_some(()),
    )
    .unwrap_or_else(|e| panic!("{prop}: {e:#}\n{}", home.dump_logs()));
    let _ = kill_one_render_child(w0, prop);
    set_node_cycles_delay(&w0.sb, 0.0);
    let pin_done = wait_job(&home.sb, "film", &pin_id, 30_000, prop);
    assert_eq!(pin_done["state"].as_str(), Some("failed"), "{prop}: {pin_done}");
    assert_eq!(
        pin_done.pointer("/error/details/reason").and_then(Value::as_str),
        Some("worker_render_failed"),
        "{prop}: {pin_done}"
    );
    wait_worker_idle_empty(home, &wid0, Duration::from_secs(20), prop);
    assert_broker_unchanged(w0, "--farm-worker", &broker_before, prop);
    assert_no_render_children(w0, Duration::from_secs(20), prop);
    let rec_png = home.sb.path("child-pinned-recover.png");
    let rec = home
        .sb
        .ba_json(
            "film",
            "render.frame",
            &json!({
                "path": path_str(&rec_png),
                "frame": 0,
                "width": 128u32,
                "height": 128u32,
                "samples": 1u32,
                "engine": "CYCLES",
                "device": "CPU",
                "worker": wid0.as_str(),
                "attach": "none"
            }),
        )
        .expect("follow-up pinned frame");
    let _ = ok_json(&rec, prop);
    check_png(&rec_png, 128, 128, prop);
    assert_broker_unchanged(w0, "--farm-worker", &broker_before, prop);
    assert_no_render_children(w0, Duration::from_secs(20), prop);
}

/// P-BB-26-01-D: two unpinned workers; killing W0's render child twice (distinct
/// PIDs) keeps W0's broker alive, declines W0 for that run only, lets W1 + home
/// finish all 8 frames, and W0 still renders a later pinned frame cleanly.
#[test]
fn p_bb_26_01_render_child_repeated_sigkill_declines_and_sibling_finishes() {
    let prop = "P-BB-26-01-D";
    let Some(real) = require_cycles(prop) else {
        return;
    };
    require_blood(prop);
    let slow = SlowCyclesRuntime::new(&real, 0.0, "p01-t4").expect("slow cycles runtime");
    let cluster = build_cluster("t26-p01-decline", 2, &slow, prop);
    let home = &cluster.home;
    let w0 = &cluster.workers[0];
    let w1 = &cluster.workers[1];
    let wid0 = cluster.worker_ids[0].clone();
    let wid1 = cluster.worker_ids[1].clone();
    set_node_cycles_delay(&w0.sb, 1.0);
    set_node_cycles_delay(&w1.sb, 0.3);
    set_node_cycles_delay(&home.sb, 2.0);
    let broker_before = broker_pids_sorted(w0, "--farm-worker", prop);
    let frames: Vec<i32> = (0..8).collect();
    let out_dir = home.sb.path("decline-out");
    let job_id = submit_bg_sequence(
        &home.sb,
        "film",
        json!({
            "out_dir": path_str(&out_dir),
            "frames": frames,
            "width": 128u32,
            "height": 128u32,
            "samples": 1u32,
            "engine": "CYCLES",
            "device": "CPU",
            "job_name": "p01-decline"
        }),
        prop,
    );
    wait_until_some(
        Duration::from_secs(30),
        Duration::from_millis(25),
        "W0 rendering with a live render child",
        || {
            let pids = render_child_pids(w0);
            if pids.is_empty() {
                return None;
            }
            let st = home.status().ok()?;
            let job = farm_job(&st, &job_id)?;
            if job["stage"].as_str() != Some("render") || job["verified"].as_u64()? >= 8 {
                return None;
            }
            let leased = farm_worker(&st, &wid0)?["leased"].as_array()?;
            if leased.is_empty() {
                return None;
            }
            Some(())
        },
    )
    .unwrap_or_else(|e| panic!("{prop}: {e:#}\n{}", home.dump_logs()));
    let first = kill_one_render_child(w0, prop);
    assert_broker_unchanged(w0, "--farm-worker", &broker_before, prop);
    wait_until_some(
        Duration::from_secs(30),
        Duration::from_millis(25),
        "W0 restarted with a fresh render child after first crash",
        || {
            let st = home.status().ok()?;
            let job = farm_job(&st, &job_id)?;
            if job["stage"].as_str() != Some("render")
                || job["verified"].as_u64()? >= 8
                || job["retries"].as_u64().unwrap_or(0) < 1
            {
                return None;
            }
            let leased = farm_worker(&st, &wid0)?["leased"].as_array()?;
            if leased.is_empty() {
                return None;
            }
            let fresh = render_child_pids(w0).into_iter().any(|p| p != first);
            fresh.then_some(())
        },
    )
    .unwrap_or_else(|e| panic!("{prop}: {e:#}\n{}", home.dump_logs()));
    let second = kill_fresh_render_child(w0, &[first], prop);
    assert_ne!(
        second, first,
        "{prop}: second kill must hit a distinct child"
    );
    assert_broker_unchanged(w0, "--farm-worker", &broker_before, prop);
    set_node_cycles_delay(&w1.sb, 0.1);
    set_node_cycles_delay(&w0.sb, 0.0);
    set_node_cycles_delay(&home.sb, 0.2);
    let job = wait_job_complete(home, &job_id, 8, Duration::from_secs(60), prop);
    assert_job_succeeded(&home.sb, &job_id, 30_000, 8, prop);
    assert_eq!(job["total"].as_u64(), Some(8), "{prop}: {job}");
    verify_partition(&job, 8, prop);
    let home_frames = job["home_frames"].as_u64().unwrap_or(0);
    let w0_verified = lane_verified(&job, &wid0);
    let w1_verified = lane_verified(&job, &wid1);
    assert!(
        w0_verified < 8,
        "{prop}: twice-crashed W0 must be declined for the rest of the run: {job}"
    );
    assert!(
        home_frames >= 1,
        "{prop}: home lane must contribute after W0 decline: {job}"
    );
    assert!(
        w1_verified >= 1,
        "{prop}: sibling W1 must contribute after W0 decline: {job}"
    );
    verify_frame_dir(&out_dir, &frames, 128, 128, prop);
    assert_broker_unchanged(w0, "--farm-worker", &broker_before, prop);
    wait_worker_idle_empty(home, &wid0, Duration::from_secs(25), prop);
    assert_no_render_children(w0, Duration::from_secs(20), prop);
    let pinned_png = home.sb.path("w0-pinned.png");
    let pinned_out = home
        .sb
        .ba_json(
            "film",
            "render.frame",
            &json!({
                "path": path_str(&pinned_png),
                "frame": 0,
                "width": 64u32,
                "height": 48u32,
                "samples": 1u32,
                "engine": "CYCLES",
                "device": "CPU",
                "worker": wid0.as_str(),
                "attach": "none"
            }),
        )
        .unwrap_or_else(|e| panic!("{prop}: pinned render.frame on W0: {e:#}"));
    let pinned = ok_json(&pinned_out, prop);
    assert_eq!(pinned["frame"].as_i64(), Some(0), "{prop}: {pinned}");
    assert_eq!(pinned["width"].as_u64(), Some(64), "{prop}: {pinned}");
    assert_eq!(pinned["height"].as_u64(), Some(48), "{prop}: {pinned}");
    assert_eq!(
        pinned["engine"].as_str(),
        Some("CYCLES"),
        "{prop}: {pinned}"
    );
    assert_eq!(pinned["device"].as_str(), Some("CPU"), "{prop}: {pinned}");
    check_png(&pinned_png, 64, 48, prop);
    let pinned_job = wait_farm_job(
        home,
        Duration::from_secs(20),
        "pinned render.frame on W0 complete",
        prop,
        |j| {
            j["session"] == json!("film")
                && j["total"] == json!(1)
                && j["stage"] == json!("complete")
                && j["verified"] == json!(1)
                && j["home_frames"] == json!(0)
                && j["lanes"].as_array().is_some_and(|lanes| {
                    lanes.iter().any(|lane| {
                        lane["id"].as_str() == Some(wid0.as_str()) && lane["verified"] == json!(1)
                    })
                })
        },
    );
    assert_eq!(
        pinned_job["verified"].as_u64(),
        Some(1),
        "{prop}: {pinned_job}"
    );
    assert_broker_unchanged(w0, "--farm-worker", &broker_before, prop);
    wait_worker_idle_empty(home, &wid0, Duration::from_secs(20), prop);
    assert_no_render_children(w0, Duration::from_secs(20), prop);
}

/// P-BB-26-01-PBT: generates which two of three workers are SIGKILLed, whether
/// the pair dies simultaneously or sequentially, and the frame count; every
/// case must commit all frames, keep the lane partition, return the survivor to
/// idle, and leave zero orphaned render children.
#[test]
fn p_bb_26_01_pbt_two_worker_kill_order_survivor_completeness() {
    let prop = "P-BB-26-01-PBT";
    let Some(real) = require_cycles(prop) else {
        return;
    };
    require_blood(prop);
    let slow = SlowCyclesRuntime::new(&real, 0.0, "p01-pbt").expect("slow cycles runtime");
    let generator = gens::tuple((gens::u8_range(0..=5), gens::bool(), gens::u8_range(6..=10)));
    bb_property(
        prop,
        3,
        generator,
        |_cx, (choice, simultaneous, frame_count)| {
            let survivor = usize::from(choice % 3);
            let victims: Vec<usize> = (0usize..3).filter(|idx| *idx != survivor).collect();
            let cluster = build_cluster("t26-p01-pbt", 3, &slow, prop);
            let home = &cluster.home;
            for worker in &cluster.workers {
                set_node_cycles_delay(&worker.sb, 0.6);
            }
            set_node_cycles_delay(&home.sb, 2.0);
            let frames: Vec<i32> = (0..i32::from(frame_count)).collect();
            let total = frames.len() as u64;
            let out_dir = home
                .sb
                .path(format!("pbt-out-{choice}-{frame_count}-{simultaneous}"));
            let job_id = submit_bg_sequence(
                &home.sb,
                "film",
                json!({
                    "out_dir": path_str(&out_dir),
                    "frames": frames,
                    "width": 128u32,
                    "height": 128u32,
                    "samples": 1u32,
                    "engine": "CYCLES",
                    "device": "CPU",
                    "job_name": "p01-pbt"
                }),
                prop,
            );
            let victim0 = victims[0];
            let victim1 = victims[1];
            let wid_v0 = cluster.worker_ids[victim0].clone();
            let wid_v1 = cluster.worker_ids[victim1].clone();
            if simultaneous {
                let _ = wait_worker_leased(
                    home,
                    &wid_v0,
                    &job_id,
                    total,
                    0,
                    Duration::from_secs(25),
                    prop,
                );
                let _ = wait_worker_leased(
                    home,
                    &wid_v1,
                    &job_id,
                    total,
                    0,
                    Duration::from_secs(25),
                    prop,
                );
                let (pids0, pids1) = kill_broker_pair_simultaneous(
                    &cluster.workers[victim0],
                    &cluster.workers[victim1],
                    prop,
                );
                prop_assert!(
                    !pids0.is_empty() && !pids1.is_empty(),
                    "{prop}: simultaneous kill missed a broker"
                );
                revoke_worker(home, &wid_v0, prop);
                revoke_worker(home, &wid_v1, prop);
            } else {
                let _ = wait_worker_leased(
                    home,
                    &wid_v0,
                    &job_id,
                    total,
                    0,
                    Duration::from_secs(25),
                    prop,
                );
                kill_and_revoke_worker(home, &cluster.workers[victim0], &wid_v0, prop);
                let _ = wait_worker_leased(
                    home,
                    &wid_v1,
                    &job_id,
                    total,
                    1,
                    Duration::from_secs(25),
                    prop,
                );
                kill_and_revoke_worker(home, &cluster.workers[victim1], &wid_v1, prop);
            }
            let wid_survivor = cluster.worker_ids[survivor].clone();
            set_node_cycles_delay(&cluster.workers[survivor].sb, 0.0);
            set_node_cycles_delay(&home.sb, 0.2);
            let job = wait_job_complete(home, &job_id, total, Duration::from_secs(90), prop);
            assert_job_succeeded(&home.sb, &job_id, 30_000, total, prop);
            prop_assert_eq!(job["total"].as_u64(), Some(total), "{prop}: total frames");
            prop_assert_eq!(
                job["verified"].as_u64(),
                Some(total),
                "{prop}: verified frames"
            );
            verify_partition(&job, total, prop);
            verify_frame_dir(&out_dir, &frames, 128, 128, prop);
            wait_worker_idle_empty(home, &wid_survivor, Duration::from_secs(20), prop);
            for worker in &cluster.workers {
                assert_no_render_children(worker, Duration::from_secs(20), prop);
            }
            wait_worker_gone_or_offline(home, &wid_v0, Duration::from_secs(10), prop);
            wait_worker_gone_or_offline(home, &wid_v1, Duration::from_secs(10), prop);
        },
    )
    .check();
}

fn sandbox_status(sb: &Sandbox, prop: &str) -> Value {
    let out = sb
        .ba(&["status"])
        .unwrap_or_else(|e| panic!("{prop}: ba status: {e:#}"));
    ok_json(&out, prop)
}


fn pod_invite(sb: &Sandbox, pod_id: &str, prop: &str) -> String {
    wait_until_some(
        Duration::from_secs(10),
        Duration::from_millis(50),
        &format!("{prop}: ledger row for pod {pod_id}"),
        || {
            let ledger = read_ledger(sb, "lab").ok()?;
            ledger["instances"]
                .as_array()?
                .iter()
                .find(|row| row["id"].as_str() == Some(pod_id))?["invite"]
                .as_str()
                .map(str::to_owned)
        },
    )
    .unwrap_or_else(|e| panic!("{prop}: {e:#}"))
}

fn retire_dead_cloud_pod(
    sb: &Sandbox,
    mock: &CloudMock,
    pod_id: &str,
    invite: &str,
    expected_owned: usize,
    prop: &str,
) {
    assert!(
        mock.kill_pod(pod_id, Some("FAILED")),
        "{prop}: kill pod {pod_id} failed"
    );
    let revoke = admin_cmd(sb, &["revoke", invite]);
    revoke.assert_ok(prop);
    let rec = farm_reconcile(sb, "film", "lab");
    assert_redacted(&rec, prop);
    let _ = ok_json(&rec, prop);
    wait_until(
        Duration::from_secs(20),
        Duration::from_millis(50),
        &format!("{prop}: active owned pods == {expected_owned}"),
        || mock.active_owned_pods() == expected_owned,
    )
    .unwrap_or_else(|e| panic!("{prop}: {e:#}"));
    assert_eq!(
        mock.active_owned_pods(),
        expected_owned,
        "{prop}: unexpected owned pod count after retiring {pod_id}"
    );
}

/// P-BB-26-01-CLOUD: loopback cloud-only render with 3 ephemeral pods; killing
/// and retiring pods 1 and 2 leaves pod 3 to finish every frame with zero home
/// frames, then all pods and ledger rows tear down cleanly.
#[test]
#[ignore = "cloud-mock"]
fn cloud_mock_bb_26_01_three_pod_sigkill_storm_zero_home_frames() {
    let prop = "P-BB-26-01-CLOUD";
    let bins = require_cloud_mock(prop);
    let Some(real) = require_cycles(prop) else {
        return;
    };
    require_blood(prop);
    let slow = SlowCyclesRuntime::from_bins(&bins, &real, 0.0, "p01-cloud")
        .expect("slow cycles runtime for cloud");
    let mock = CloudMock::new(Api::Runpod, slow.bins.clone()).expect("cloud mock");
    let sb = new_cloud_home("t26-p01-cloud", &slow.bins, &mock).expect("cloud home sandbox");
    let _ = install_lab(&sb, Api::Runpod, &["--max-instances", "3"], prop);
    install_scene(&sb, "film", prop, SCENE_SCRIPT);
    mock.lock().pod_cycles_delay_s = 0.8;
    clear_node_cycles_invocations(&sb);
    let frames: Vec<i32> = (0..8).collect();
    let out_dir = sb.path("cloud-storm-out");
    let out_dir_s = path_str(&out_dir);
    let mut cmd = sb.ba_cmd();
    cmd.args([
        "--session",
        "film",
        "render.sequence",
        "--provider",
        "lab",
        "--preset",
        "rtx5090",
        "--count",
        "3",
        "--cloud-only",
        "--width",
        "128",
        "--height",
        "128",
        "--frame_start",
        "0",
        "--frame_end",
        "7",
        "--samples",
        "1",
        "--out_dir",
        out_dir_s.as_str(),
    ]);
    let mut child =
        ChildGuard::spawn(cmd, &sb.logs_dir, "cloud-storm-render").expect("spawn cloud render");
    wait_until_some(
        Duration::from_secs(60),
        Duration::from_millis(100),
        "three cloud pods rendering a streamed frame",
        || {
            if mock.live_worker_pods() != 3 || mock.active_owned_pods() != 3 {
                return None;
            }
            let entries = dir_entries(&out_dir);
            if !entries.iter().any(|name| {
                !name.starts_with('.') && name.starts_with("frame_") && name.ends_with(".png")
            }) {
                return None;
            }
            Some(())
        },
    )
    .unwrap_or_else(|e| {
        panic!(
            "{prop}: cloud render did not start: {e:#}\nstdout:\n{}\nstderr:\n{}",
            child.stdout_text(),
            child.stderr_text()
        )
    });
    let mut pod_ids = mock.active_pod_ids();
    assert_eq!(
        pod_ids.len(),
        3,
        "{prop}: expected 3 owned pods: {pod_ids:?}"
    );
    pod_ids.sort();
    let pod1 = pod_ids[0].clone();
    let pod2 = pod_ids[1].clone();
    let invite1 = pod_invite(&sb, &pod1, prop);
    retire_dead_cloud_pod(&sb, &mock, &pod1, &invite1, 2, prop);
    let invite2 = pod_invite(&sb, &pod2, prop);
    retire_dead_cloud_pod(&sb, &mock, &pod2, &invite2, 1, prop);
    // Observe the live/completed job row BEFORE the CLI drops the final pod
    // lease (revoking the last cloud worker stops an idle cloud-only home
    // broker and clears `/farm` from `ba status`).
    let mut observed_job: Option<Value> = None;
    let status = wait_until_some(
        Duration::from_secs(150),
        Duration::from_millis(50),
        &format!("{prop}: cloud render exit"),
        || {
            if let Ok(out) = sb.ba(&["status"])
                && out.success()
                && let Ok(st) = out.json()
                && let Some(jobs) = st.pointer("/farm/jobs").and_then(Value::as_array)
                && let Some(j) = jobs.iter().find(|j| j["total"] == json!(8))
            {
                observed_job = Some(j.clone());
            }
            child.try_wait()
        },
    )
    .unwrap_or_else(|e| {
        panic!(
            "{prop}: wait render exit: {e:#}\nstdout:\n{}\nstderr:\n{}",
            child.stdout_text(),
            child.stderr_text()
        )
    });
    let stdout = child.stdout_text();
    let stderr = child.stderr_text();
    assert!(
        status.success(),
        "{prop}: cloud-only render failed ({status:?})\nstdout:\n{stdout}\nstderr:\n{stderr}"
    );
    assert!(
        !stdout.contains(KEY) && !stderr.contains(KEY),
        "{prop}: mock credential leaked in CLI output"
    );
    assert!(
        !stdout.contains("bkt1_") && !stderr.contains("bkt1_"),
        "{prop}: join token leaked in CLI output"
    );
    let raw: Value = serde_json::from_str(stdout.trim()).unwrap_or_else(|e| {
        panic!("{prop}: stdout is not JSON: {e:#}\nstdout:\n{stdout}\nstderr:\n{stderr}")
    });
    let res = if raw.get("ok").and_then(Value::as_bool) == Some(true)
        && let Some(inner) = raw.get("result")
    {
        inner.clone()
    } else {
        raw.clone()
    };
    assert_eq!(res["frames_rendered"].as_u64(), Some(8), "{prop}: {res}");
    assert_eq!(res["frame_count"].as_u64(), Some(8), "{prop}: {res}");
    // Verify home's local Cycles renderer was never invoked at all.
    let home_inv = std::fs::read_to_string(sb.runtime_dir.join("cycles-invocations")).unwrap_or_default();
    assert_eq!(
        node_cycles_invocations(&sb),
        0,
        "{prop}: cloud-only render invoked home's local Cycles worker: {home_inv:?}"
    );
    let job = observed_job
        .filter(|j| j["stage"] == json!("complete") && j["verified"] == json!(8))
        .or_else(|| {
            sandbox_status(&sb, prop)
                .pointer("/farm/jobs")
                .and_then(Value::as_array)
                .and_then(|jobs| {
                    jobs.iter()
                        .find(|j| j["total"] == json!(8) && j["stage"] == json!("complete"))
                        .cloned()
                })
        });
    if let Some(job) = job {
        assert_eq!(
            job["home_frames"].as_u64(),
            Some(0),
            "{prop}: cloud-only job ran frames on home: {job}"
        );
        assert_eq!(
            job["skip_home"],
            json!(true),
            "{prop}: cloud-only job must skip home: {job}"
        );
        verify_partition(&job, 8, prop);
        let lane_sum: u64 = job["lanes"].as_array().map_or(0, |lanes| {
            lanes
                .iter()
                .map(|lane| lane["verified"].as_u64().unwrap_or(0))
                .sum()
        });
        assert!(
            lane_sum > 0,
            "{prop}: no cloud worker verified frames: {job}"
        );
    }
    verify_frame_dir(&out_dir, &frames, 128, 128, prop);
    wait_until(
        Duration::from_secs(45),
        Duration::from_millis(100),
        &format!("{prop}: cloud pods retired"),
        || {
            mock.active_owned_pods() == 0
                && mock.live_worker_pods() == 0
                && mock.all_recorded_pids_dead()
        },
    )
    .unwrap_or_else(|e| panic!("{prop}: {e:#}"));
    let ledger = read_ledger(&sb, "lab").unwrap_or_else(|e| panic!("{prop}: read ledger: {e:#}"));
    assert_eq!(
        ledger["instances"],
        json!([]),
        "{prop}: ledger instances not empty: {ledger}"
    );
    assert!(
        ledger["spent_micro"]
            .as_u64()
            .is_some_and(|spent| spent > 0),
        "{prop}: ledger spend not settled: {ledger}"
    );
    let down = farm_down(&sb, "film", "lab");
    assert_redacted(&down, prop);
    let down_json = ok_json(&down, prop);
    assert_eq!(
        down_json["instances"],
        json!([]),
        "{prop}: farm down instances: {down_json}"
    );
    assert_eq!(
        mock.active_owned_pods(),
        0,
        "{prop}: owned pods remain after farm down"
    );
    assert_eq!(
        mock.counts().creates,
        3,
        "{prop}: expected exactly 3 pod creates: {:?}",
        mock.counts()
    );
    assert!(no_use_locks(&sb), "{prop}: orphan cloud use lock remains");
    mock.assert_clean(prop);
    sb.shutdown_session("film");
}
