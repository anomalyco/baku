//! T26 p03: Chaos Monkey mid-sequence worker membership and local-priority
//! churn tests. Exactly five-plus-one black-box scenarios driving real
//! `ba`/`ba-daemon` processes only; zero internal crate imports, zero
//! transport-specific assertions, zero blocking sleep calls.

use crate::farm_deep_common::*;
use ba_tear_bb::locks::{is_flock_held, process_alive, wait_lock_gone};
use ba_tear_bb::oracles::{file_sha256, image_diff};
use ba_tear_bb::{FarmCluster, FarmNode, Sandbox, bb_property, require_blood, require_cycles, wait_until};
use serde_json::{Value, json};
use std::collections::BTreeSet;
use std::path::Path;
use std::time::Duration;
use tear_pbt::prelude::*;

fn wait_job_worker_lease(
    home: &FarmNode,
    job_id: &str,
    wid: &str,
    min_verified: u64,
    timeout: Duration,
    prop: &str,
) -> Value {
    home.wait_status(
        timeout,
        &format!("job {job_id} rendering with {wid} lease and verified>={min_verified}"),
        |st| {
            let job_ok = farm_job(st, job_id).is_some_and(|j| {
                j["stage"] == json!("render")
                    && j["verified"].as_u64().unwrap_or(0) >= min_verified
            });
            let leased = farm_worker(st, wid).is_some_and(|w| {
                w["leased"]
                    .as_array()
                    .is_some_and(|leased| !leased.is_empty())
            });
            job_ok && leased
        },
    )
    .unwrap_or_else(|e| panic!("{prop}: {e:#}\n{}", home.dump_logs()))
}

fn wait_job_complete(
    home: &FarmNode,
    job_id: &str,
    total: u64,
    timeout: Duration,
    prop: &str,
) -> Value {
    let job = wait_farm_job(
        home,
        timeout,
        &format!("job {job_id} complete with {total} verified frames"),
        prop,
        |j| {
            j["job"] == json!(job_id)
                && j["stage"] == json!("complete")
                && j["verified"] == json!(total)
                && j["total"] == json!(total)
        },
    );
    let waited = wait_job(&home.sb, "film", job_id, 30_000, prop);
    assert_eq!(
        waited["state"].as_str(),
        Some("succeeded"),
        "{prop}: job {job_id} did not succeed: {waited}"
    );
    assert_eq!(
        waited["result"]["frames_rendered"].as_u64(),
        Some(total),
        "{prop}: job {job_id} rendered wrong frame count: {waited}"
    );
    job
}

fn lane_verified(job: &Value, wid: &str) -> u64 {
    job["lanes"]
        .as_array()
        .and_then(|lanes| {
            lanes
                .iter()
                .find(|lane| lane["id"] == json!(wid))
                .and_then(|lane| lane["verified"].as_u64())
        })
        .unwrap_or(0)
}

fn assert_partition(job: &Value, total: u64, prop: &str) {
    let home_frames = job["home_frames"].as_u64().unwrap_or(u64::MAX);
    let lanes = job["lanes"]
        .as_array()
        .unwrap_or_else(|| panic!("{prop}: job missing lanes array: {job}"));
    let mut lane_sum = 0u64;
    for lane in lanes {
        lane_sum += lane["verified"].as_u64().unwrap_or(0);
    }
    assert_eq!(
        home_frames + lane_sum,
        total,
        "{prop}: home_frames plus lane verified must partition {total}: {job}"
    );
}

fn wait_workers_idle(
    cluster: &FarmCluster,
    ids: &[String],
    timeout: Duration,
    prop: &str,
) -> Value {
    cluster
        .home
        .wait_status(timeout, &format!("workers idle {ids:?}"), |st| {
            ids.iter().all(|wid| {
                farm_worker(st, wid).is_some_and(|w| {
                    w["state"] == json!("idle")
                        && w["leased"]
                            .as_array()
                            .is_some_and(Vec::is_empty)
                })
            })
        })
        .unwrap_or_else(|e| panic!("{prop}: {e:#}\n{}", cluster.home.dump_logs()))
}

fn assert_png_set(
    dir: &Path,
    frames: &[i32],
    width: u32,
    height: u32,
    prop: &str,
) -> BTreeSet<String> {
    assert_files(dir, &frame_names(frames, "png"), prop);
    let mut hashes = BTreeSet::new();
    for frame in frames {
        let path = dir.join(format!("frame_{frame:04}.png"));
        check_png(&path, width, height, prop);
        let hash = file_sha256(&path)
            .unwrap_or_else(|e| panic!("{prop}: hash {}: {e:#}", path.display()));
        assert_eq!(hash.len(), 64, "{prop}: bad sha256 length for {}", path.display());
        hashes.insert(hash);
    }
    assert_eq!(
        hashes.len(),
        frames.len(),
        "{prop}: expected {} visually distinct frames in {}",
        frames.len(),
        dir.display()
    );
    hashes
}

fn render_local_oracle(
    prop: &str,
    label: &str,
    frames: &[i32],
    width: u32,
    height: u32,
    samples: u32,
) -> (Sandbox, tempfile::TempDir) {
    let local = Sandbox::new(label)
        .unwrap_or_else(|e| panic!("{prop}: create local oracle sandbox: {e:#}"));
    install_scene(&local, "local", prop, ANIM_CUBE_BLOOD);
    let dir = tempfile::tempdir().unwrap_or_else(|e| panic!("{prop}: oracle tempdir: {e:#}"));
    let out = local
        .ba_json(
            "local",
            "render.sequence",
            &json!({
                "out_dir": path_str(dir.path()),
                "frames": frames,
                "width": width,
                "height": height,
                "samples": samples,
                "engine": "CYCLES",
                "device": "CPU"
            }),
        )
        .unwrap_or_else(|e| panic!("{prop}: local oracle render.sequence: {e:#}"));
    let result = ok_json(&out, prop);
    let expected = u64::try_from(frames.len()).expect("frame count fits u64");
    assert_eq!(
        result["frames_rendered"].as_u64(),
        Some(expected),
        "{prop}: local oracle result {result}"
    );
    (local, dir)
}

fn assert_local_parity(
    distributed_dir: &Path,
    local_dir: &Path,
    frames: &[i32],
    width: u32,
    height: u32,
    prop: &str,
) {
    for frame in frames {
        let name = format!("frame_{frame:04}.png");
        let distributed_path = distributed_dir.join(&name);
        let local_path = local_dir.join(&name);
        let distributed = check_png(&distributed_path, width, height, prop);
        let oracle = check_png(&local_path, width, height, prop);
        let diff = image_diff(&distributed, &oracle)
            .unwrap_or_else(|e| panic!("{prop}: image_diff frame {frame}: {e:#}"));
        assert!(
            diff.mae <= 1.0,
            "{prop}: frame {frame} differs from local render (mae={}, max_err={}, changed_frac={})",
            diff.mae,
            diff.max_err,
            diff.changed_frac
        );
        assert!(
            diff.max_err <= 32,
            "{prop}: frame {frame} max pixel error {} > 32",
            diff.max_err
        );
        assert!(
            diff.changed_frac <= 0.05,
            "{prop}: frame {frame} changed_frac {} > 0.05",
            diff.changed_frac
        );
    }
}

fn foreground_yield_cycle(
    cluster: &FarmCluster,
    idx: usize,
    timeout: Duration,
    prop: &str,
) {
    let wid = cluster.worker_ids[idx].as_str();
    let fg_path = farm_path(&cluster.workers[idx].sb, "foreground");
    let lock = cluster.workers[idx]
        .hold_foreground_lock()
        .unwrap_or_else(|e| panic!("{prop}: hold foreground lock on w{idx}: {e:#}"));
    assert!(
        is_flock_held(&fg_path),
        "{prop}: foreground lock not held on w{idx}"
    );
    cluster
        .home
        .wait_status(timeout, &format!("worker w{idx} yielded"), |st| {
            farm_worker(st, wid).is_some_and(|w| {
                w["state"] == json!("yielded") && w["reason"] == json!("local_priority")
            })
        })
        .unwrap_or_else(|e| {
            panic!(
                "{prop}: worker w{idx} did not yield: {e:#}\n{}",
                cluster.home.dump_logs()
            )
        });
    drop(lock);
    assert!(
        !is_flock_held(&fg_path),
        "{prop}: foreground lock not released on w{idx}"
    );
    cluster
        .home
        .wait_status(
            timeout,
            &format!("worker w{idx} recovered after yield"),
            |st| {
                farm_worker(st, wid).is_some_and(|w| {
                    w["state"] != json!("yielded") && w["reason"] != json!("local_priority")
                })
            },
        )
        .unwrap_or_else(|e| {
            panic!(
                "{prop}: worker w{idx} did not recover after yield: {e:#}\n{}",
                cluster.home.dump_logs()
            )
        });
}

fn wait_broker_exited(node: &FarmNode, prop: &str) {
    let name = node.name.as_str();
    let lock = farm_path(&node.sb, "broker.lock");
    assert!(
        wait_lock_gone(&lock, Duration::from_secs(15)),
        "{prop}: broker lock {} still held",
        lock.display()
    );
    wait_until(
        Duration::from_secs(15),
        Duration::from_millis(40),
        &format!("{prop}: {name} broker pids empty"),
        || node.broker_pids().is_empty(),
    )
    .unwrap_or_else(|e| panic!("{prop}: {e:#}\n{}", node.dump_logs()));
}

/// P-BB-26-03-1: workers added and paired while a 16-frame sequence is already
/// rendering are admitted into the active run, verify frames, partition the
/// total with home, and all three workers return idle. Every frame is a valid,
/// distinct PNG matching a local single-node render.
#[test]
fn p_bb_26_03_late_joining_workers_admitted_mid_sequence() {
    let prop = "P-BB-26-03-1";
    let Some(real) = require_cycles(prop) else {
        return;
    };
    require_blood(prop);
    let slow = SlowCyclesRuntime::new(&real, 0.0, "latejoin")
        .unwrap_or_else(|e| panic!("{prop}: slow cycles runtime: {e:#}"));
    let mut cluster = FarmCluster::with_config(
        "t26-03-late",
        1,
        json!({ "loopback": true, "device": "CPU" }),
        Some(slow.bins.clone()),
    )
    .unwrap_or_else(|e| panic!("{prop}: create cluster: {e:#}"));
    cluster
        .pair_all("film", Duration::from_secs(90))
        .unwrap_or_else(|e| {
            panic!(
                "{prop}: pair initial worker: {e:#}\n{}",
                cluster.home.dump_logs()
            )
        });
    install_scene(&cluster.home.sb, "film", prop, ANIM_CUBE_BLOOD);
    let wid0 = cluster.worker_ids[0].clone();
    // Hold home's initial persistent --serve worker launch so both late-joining
    // workers can pair, warm up, and lease frames before home drains the queue.
    set_node_cycles_delay(&cluster.home.sb, 10.0);
    set_node_cycles_delay(&cluster.workers[0].sb, 1.5);

    let frames: Vec<i32> = (0..16).collect();
    let out_dir = cluster.home.sb.path("late-join-out");
    let job_id = submit_bg_sequence(
        &cluster.home.sb,
        "film",
        json!({
            "out_dir": path_str(&out_dir),
            "frames": frames,
            "width": 128u32,
            "height": 128u32,
            "samples": 1u32,
            "engine": "CYCLES",
            "device": "CPU",
            "job_name": "late-join-job"
        }),
        prop,
    );
    wait_job_worker_lease(
        &cluster.home,
        &job_id,
        &wid0,
        1,
        Duration::from_secs(40),
        prop,
    );

    let idx1 = cluster.add_worker().expect("add late worker 1");
    let wid1 = cluster.worker_ids[idx1].clone();
    let ticket1 = cluster
        .pair_worker("film", idx1)
        .unwrap_or_else(|e| panic!("{prop}: pair late worker 1: {e:#}"));
    assert!(
        !ticket1.is_empty(),
        "{prop}: fresh late worker 1 must receive a pairing ticket"
    );
    set_node_cycles_delay(&cluster.workers[idx1].sb, 0.8);

    let idx2 = cluster.add_worker().expect("add late worker 2");
    let wid2 = cluster.worker_ids[idx2].clone();
    let ticket2 = cluster
        .pair_worker("film", idx2)
        .unwrap_or_else(|e| panic!("{prop}: pair late worker 2: {e:#}"));
    assert!(
        !ticket2.is_empty(),
        "{prop}: fresh late worker 2 must receive a pairing ticket"
    );
    set_node_cycles_delay(&cluster.workers[idx2].sb, 0.0);

    cluster
        .home
        .wait_status(
            Duration::from_secs(30),
            "late workers admitted while sequence runs",
            |st| {
                [wid1.as_str(), wid2.as_str()].into_iter().all(|wid| {
                    farm_worker(st, wid).is_some_and(|w| {
                        matches!(
                            w["state"].as_str(),
                            Some("idle" | "warming" | "staging" | "rendering")
                        )
                    })
                })
            },
        )
        .unwrap_or_else(|e| {
            panic!(
                "{prop}: late workers not admitted: {e:#}\n{}",
                cluster.home.dump_logs()
            )
        });

    let job = wait_job_complete(&cluster.home, &job_id, 16, Duration::from_secs(90), prop);
    assert!(
        lane_verified(&job, &wid1) > 0,
        "{prop}: late worker 1 verified no frames: {job}"
    );
    assert!(
        lane_verified(&job, &wid2) > 0,
        "{prop}: late worker 2 verified no frames: {job}"
    );
    assert_partition(&job, 16, prop);
    let home_frames = job["home_frames"].as_u64().unwrap_or(u64::MAX);
    assert!(
        home_frames < 16,
        "{prop}: home must not render every frame: {job}"
    );

    assert_png_set(&out_dir, &frames, 128, 128, prop);
    let (_local, oracle_dir) =
        render_local_oracle(prop, "t26-03-late-local", &frames, 128, 128, 1);
    assert_local_parity(&out_dir, oracle_dir.path(), &frames, 128, 128, prop);
    wait_workers_idle(&cluster, &cluster.worker_ids, Duration::from_secs(30), prop);
}

/// P-BB-26-03-2: killing and resuming the same worker twice mid-sequence
/// without revoking preserves its identity, retries in-flight leases, finishes
/// all 14 frames with matching local parity, leaves no stuck leases or orphaned
/// render children, and returns both workers idle.
#[test]
fn p_bb_26_03_flapping_worker_kill_resume_churn_mid_sequence() {
    let prop = "P-BB-26-03-2";
    let Some(real) = require_cycles(prop) else {
        return;
    };
    require_blood(prop);
    let slow = SlowCyclesRuntime::new(&real, 0.0, "churn")
        .unwrap_or_else(|e| panic!("{prop}: slow cycles runtime: {e:#}"));
    let cluster = FarmCluster::with_config(
        "t26-03-churn",
        2,
        json!({ "loopback": true, "device": "CPU" }),
        Some(slow.bins.clone()),
    )
    .unwrap_or_else(|e| panic!("{prop}: create cluster: {e:#}"));
    cluster
        .pair_all("film", Duration::from_secs(90))
        .unwrap_or_else(|e| {
            panic!(
                "{prop}: pair workers: {e:#}\n{}",
                cluster.home.dump_logs()
            )
        });
    install_scene(&cluster.home.sb, "film", prop, ANIM_CUBE_BLOOD);
    let wid0 = cluster.worker_ids[0].clone();
    let wid1 = cluster.worker_ids[1].clone();
    let home_pids = cluster.home.broker_pids();
    assert_eq!(home_pids.len(), 1, "{prop}: expected one home broker");
    set_node_cycles_delay(&cluster.home.sb, 5.0);
    set_node_cycles_delay(&cluster.workers[0].sb, 0.5);
    set_node_cycles_delay(&cluster.workers[1].sb, 1.0);

    let frames: Vec<i32> = (0..14).collect();
    let out_dir = cluster.home.sb.path("churn-out");
    let job_id = submit_bg_sequence(
        &cluster.home.sb,
        "film",
        json!({
            "out_dir": path_str(&out_dir),
            "frames": frames,
            "width": 128u32,
            "height": 128u32,
            "samples": 3u32,
            "engine": "CYCLES",
            "device": "CPU",
            "job_name": "churn-job"
        }),
        prop,
    );

    for cycle in 0..2 {
        wait_job_worker_lease(
            &cluster.home,
            &job_id,
            &wid0,
            0,
            Duration::from_secs(30),
            prop,
        );
        let killed = kill_broker_hard(&cluster.workers[0], prop);
        cluster.workers[0].sb.stop_all();
        let resumed = cluster.workers[0]
            .resume_worker(&[])
            .unwrap_or_else(|e| panic!("{prop}: resume W0 cycle {cycle}: {e:#}"));
        assert!(
            !killed.contains(&resumed) && process_alive(resumed),
            "{prop}: resumed W0 pid {resumed} invalid (killed={killed:?})"
        );
        wait_lock_held(
            &farm_path(&cluster.workers[0].sb, "broker.lock"),
            Duration::from_secs(15),
            prop,
        );
        assert_eq!(
            cluster.workers[0].stored_self_id().as_deref(),
            Some(wid0.as_str()),
            "{prop}: W0 identity changed after kill/resume cycle {cycle}"
        );
        wait_job_worker_lease(
            &cluster.home,
            &job_id,
            &wid0,
            0,
            Duration::from_secs(30),
            prop,
        );
    }
    set_node_cycles_delay(&cluster.home.sb, 0.0);
    set_node_cycles_delay(&cluster.workers[0].sb, 0.0);
    set_node_cycles_delay(&cluster.workers[1].sb, 0.0);

    let job = wait_job_complete(&cluster.home, &job_id, 14, Duration::from_secs(90), prop);
    assert!(
        job["retries"].as_u64().unwrap_or(0) > 0,
        "{prop}: killed mid-render leases must be retried: {job}"
    );
    assert_eq!(
        job["in_flight"].as_u64().unwrap_or(0),
        0,
        "{prop}: completed job must have no in-flight units: {job}"
    );
    assert!(
        lane_verified(&job, &wid0) > 0,
        "{prop}: W0 verified no frames after resume: {job}"
    );
    assert!(
        lane_verified(&job, &wid1) > 0,
        "{prop}: W1 verified no frames: {job}"
    );
    assert_partition(&job, 14, prop);
    assert_png_set(&out_dir, &frames, 128, 128, prop);
    let (_local, oracle_dir) =
        render_local_oracle(prop, "t26-03-churn-local", &frames, 128, 128, 3);
    assert_local_parity(&out_dir, oracle_dir.path(), &frames, 128, 128, prop);

    let final_status = wait_workers_idle(
        &cluster,
        &cluster.worker_ids,
        Duration::from_secs(30),
        prop,
    );
    assert_eq!(
        cluster.home.broker_pids(),
        home_pids,
        "{prop}: home broker must not restart during worker churn"
    );
    for wid in [&wid0, &wid1] {
        assert!(
            farm_worker(&final_status, wid).is_some_and(|w| {
                w["state"] == json!("idle")
                    && w["leased"].as_array().is_some_and(Vec::is_empty)
            }),
            "{prop}: worker {wid} not idle with zero leases: {final_status}"
        );
    }
    for node in [&cluster.home, &cluster.workers[0], &cluster.workers[1]] {
        assert_no_render_children(node, Duration::from_secs(15), prop);
    }
}

/// P-BB-26-03-3: rolling replacement of both original workers mid-sequence
/// (kill+revoke each, then pair a fresh worker) completes every frame, gives
/// both fresh workers verified frames, removes revoked workers from the roster,
/// returns survivors idle, and leaves no orphaned render children.
#[test]
fn p_bb_26_03_rolling_worker_replacement_mid_sequence() {
    let prop = "P-BB-26-03-3";
    let Some(real) = require_cycles(prop) else {
        return;
    };
    require_blood(prop);
    let slow = SlowCyclesRuntime::new(&real, 0.0, "rolling")
        .unwrap_or_else(|e| panic!("{prop}: slow cycles runtime: {e:#}"));
    let mut cluster = FarmCluster::with_config(
        "t26-03-rolling",
        2,
        json!({ "loopback": true, "device": "CPU" }),
        Some(slow.bins.clone()),
    )
    .unwrap_or_else(|e| panic!("{prop}: create cluster: {e:#}"));
    cluster
        .pair_all("film", Duration::from_secs(90))
        .unwrap_or_else(|e| {
            panic!(
                "{prop}: pair workers: {e:#}\n{}",
                cluster.home.dump_logs()
            )
        });
    install_scene(&cluster.home.sb, "film", prop, ANIM_CUBE_BLOOD);
    let wid0 = cluster.worker_ids[0].clone();
    let wid1 = cluster.worker_ids[1].clone();
    // Keep home's initial local Cycles worker launch slow enough for the
    // rolling W0->W2 and W1->W3 swaps (each ~1-2s) to happen while plenty of
    // frames remain queued (home reuses a persistent --serve worker after its
    // first launch, so the initial delay holds home back during the swap).
    set_node_cycles_delay(&cluster.home.sb, 14.0);
    set_node_cycles_delay(&cluster.workers[0].sb, 2.0);
    set_node_cycles_delay(&cluster.workers[1].sb, 2.0);

    let frames: Vec<i32> = (0..20).collect();
    let out_dir = cluster.home.sb.path("rolling-out");
    let job_id = submit_bg_sequence(
        &cluster.home.sb,
        "film",
        json!({
            "out_dir": path_str(&out_dir),
            "frames": frames,
            "width": 128u32,
            "height": 128u32,
            "samples": 8u32,
            "engine": "CYCLES",
            "device": "CPU",
            "job_name": "rolling-job"
        }),
        prop,
    );

    wait_job_worker_lease(
        &cluster.home,
        &job_id,
        &wid0,
        0,
        Duration::from_secs(30),
        prop,
    );
    kill_broker_hard(&cluster.workers[0], prop);
    cluster.workers[0].sb.stop_all();
    let revoke0 = cluster
        .home
        .sb
        .ba(&["worker", "revoke", &wid0])
        .expect("revoke W0");
    revoke0.assert_ok(prop);
    assert_eq!(
        revoke0.stdout.trim(),
        format!("revoked {wid0}"),
        "{prop}: revoke W0 output: {}",
        revoke0.summary()
    );
    wait_broker_exited(&cluster.workers[0], prop);

    let idx2 = cluster.add_worker().expect("add replacement worker W2");
    let wid2 = cluster.worker_ids[idx2].clone();
    let ticket2 = cluster
        .pair_worker("film", idx2)
        .unwrap_or_else(|e| panic!("{prop}: pair W2: {e:#}"));
    assert!(
        !ticket2.is_empty(),
        "{prop}: fresh W2 must receive a pairing ticket"
    );
    set_node_cycles_delay(&cluster.workers[idx2].sb, 1.0);
    cluster
        .home
        .wait_status(
            Duration::from_secs(30),
            "W2 admitted mid-sequence",
            |st| {
                farm_worker(st, &wid2).is_some_and(|w| {
                    matches!(w["state"].as_str(), Some("idle" | "rendering"))
                })
            },
        )
        .unwrap_or_else(|e| {
            panic!(
                "{prop}: W2 not admitted: {e:#}\n{}",
                cluster.home.dump_logs()
            )
        });

    wait_job_worker_lease(
        &cluster.home,
        &job_id,
        &wid1,
        0,
        Duration::from_secs(30),
        prop,
    );
    kill_broker_hard(&cluster.workers[1], prop);
    cluster.workers[1].sb.stop_all();
    let revoke1 = cluster
        .home
        .sb
        .ba(&["worker", "revoke", &wid1])
        .expect("revoke W1");
    revoke1.assert_ok(prop);
    assert_eq!(
        revoke1.stdout.trim(),
        format!("revoked {wid1}"),
        "{prop}: revoke W1 output: {}",
        revoke1.summary()
    );
    wait_broker_exited(&cluster.workers[1], prop);

    let idx3 = cluster.add_worker().expect("add replacement worker W3");
    let wid3 = cluster.worker_ids[idx3].clone();
    let ticket3 = cluster
        .pair_worker("film", idx3)
        .unwrap_or_else(|e| panic!("{prop}: pair W3: {e:#}"));
    assert!(
        !ticket3.is_empty(),
        "{prop}: fresh W3 must receive a pairing ticket"
    );
    set_node_cycles_delay(&cluster.workers[idx3].sb, 0.0);
    cluster
        .home
        .wait_status(
            Duration::from_secs(30),
            "W3 admitted mid-sequence",
            |st| {
                farm_worker(st, &wid3).is_some_and(|w| {
                    matches!(w["state"].as_str(), Some("idle" | "rendering"))
                })
            },
        )
        .unwrap_or_else(|e| {
            panic!(
                "{prop}: W3 not admitted: {e:#}\n{}",
                cluster.home.dump_logs()
            )
        });
    set_node_cycles_delay(&cluster.workers[idx2].sb, 0.5);
    set_node_cycles_delay(&cluster.workers[idx3].sb, 0.0);
    set_node_cycles_delay(&cluster.home.sb, 0.0);

    let job = wait_job_complete(&cluster.home, &job_id, 20, Duration::from_secs(90), prop);
    assert!(
        job["retries"].as_u64().unwrap_or(0) > 0,
        "{prop}: revoked workers' in-flight leases must be retried: {job}"
    );
    assert!(
        lane_verified(&job, &wid2) > 0,
        "{prop}: replacement W2 verified no frames: {job}"
    );
    assert!(
        lane_verified(&job, &wid3) > 0,
        "{prop}: replacement W3 verified no frames: {job}"
    );
    assert_partition(&job, 20, prop);
    assert_png_set(&out_dir, &frames, 128, 128, prop);

    wait_worker_state(
        &cluster.home,
        &wid0,
        Duration::from_secs(10),
        "revoked W0 absent from roster",
        prop,
        |w| w.is_none(),
    );
    wait_worker_state(
        &cluster.home,
        &wid1,
        Duration::from_secs(10),
        "revoked W1 absent from roster",
        prop,
        |w| w.is_none(),
    );
    let final_status = wait_workers_idle(
        &cluster,
        &[wid2.clone(), wid3.clone()],
        Duration::from_secs(30),
        prop,
    );
    assert!(
        farm_worker(&final_status, &wid0).is_none(),
        "{prop}: revoked W0 still present in roster: {final_status}"
    );
    assert!(
        farm_worker(&final_status, &wid1).is_none(),
        "{prop}: revoked W1 still present in roster: {final_status}"
    );
    for node in [
        &cluster.home,
        &cluster.workers[0],
        &cluster.workers[1],
        &cluster.workers[idx2],
        &cluster.workers[idx3],
    ] {
        assert_no_render_children(node, Duration::from_secs(15), prop);
    }
}

/// P-BB-26-03-4 PBT: alternating foreground-lock flapping on both workers
/// during an unpinned 8-frame sequence never deadlocks or loses a frame; every
/// run yields valid distinct PNGs and returns both workers idle.
#[test]
fn p_bb_26_03_pbt_foreground_lock_flapping_mid_sequence() {
    let prop = "P-BB-26-03-4";
    let Some(real) = require_cycles(prop) else {
        return;
    };
    require_blood(prop);
    let slow = SlowCyclesRuntime::new(&real, 0.0, "fgflap")
        .unwrap_or_else(|e| panic!("{prop}: slow cycles runtime: {e:#}"));
    let cluster = FarmCluster::with_config(
        "t26-03-fgflap",
        2,
        json!({ "loopback": true, "device": "CPU" }),
        Some(slow.bins.clone()),
    )
    .unwrap_or_else(|e| panic!("{prop}: create cluster: {e:#}"));
    cluster
        .pair_all("film", Duration::from_secs(90))
        .unwrap_or_else(|e| {
            panic!(
                "{prop}: pair workers: {e:#}\n{}",
                cluster.home.dump_logs()
            )
        });
    install_scene(&cluster.home.sb, "film", prop, ANIM_CUBE_BLOOD);
    let wid0 = cluster.worker_ids[0].clone();
    let wid1 = cluster.worker_ids[1].clone();
    let ids = cluster.worker_ids.clone();
    let mut case = 0u32;
    let cases = gens::tuple((gens::bool(), gens::u8_range(2..=3)));
    bb_property(prop, 3, cases, |_cx, (start_w0, rounds)| {
        let run_idx = case;
        case += 1;
        set_node_cycles_delay(&cluster.home.sb, 0.4);
        for worker in &cluster.workers {
            set_node_cycles_delay(&worker.sb, 0.4);
        }
        let frames: Vec<i32> = (0..8).collect();
        let out_dir = cluster.home.sb.path(format!("fg-out-{run_idx}"));
        let job_id = submit_bg_sequence(
            &cluster.home.sb,
            "film",
            json!({
                "out_dir": path_str(&out_dir),
                "frames": frames,
                "width": 128u32,
                "height": 128u32,
                "samples": 2u32,
                "engine": "CYCLES",
                "device": "CPU",
                "job_name": format!("fg-job-{run_idx}")
            }),
            prop,
        );
        cluster
            .home
            .wait_status(
                Duration::from_secs(30),
                "both workers actively leased while render runs",
                |st| {
                    farm_job(st, &job_id).is_some_and(|j| j["stage"] == json!("render"))
                        && [wid0.as_str(), wid1.as_str()].into_iter().all(|wid| {
                            farm_worker(st, wid).is_some_and(|w| {
                                w["leased"]
                                    .as_array()
                                    .is_some_and(|leased| !leased.is_empty())
                            })
                        })
                },
            )
            .unwrap_or_else(|e| {
                panic!(
                    "{prop}: run {run_idx} never dispatched both workers: {e:#}\n{}",
                    cluster.home.dump_logs()
                )
            });
        let order = if start_w0 { [0usize, 1] } else { [1usize, 0] };
        let mut saw_running = false;
        for _round in 0..rounds {
            for &idx in &order {
                let before = cluster
                    .home
                    .status()
                    .unwrap_or_else(|e| panic!("{prop}: run {run_idx} status: {e:#}"));
                if farm_job(&before, &job_id).is_some_and(|j| j["stage"] == json!("render")) {
                    saw_running = true;
                }
                foreground_yield_cycle(&cluster, idx, Duration::from_secs(20), prop);
            }
        }
        for worker in &cluster.workers {
            let worker_name = worker.name.as_str();
            assert!(
                !is_flock_held(&farm_path(&worker.sb, "foreground")),
                "{prop}: run {run_idx} foreground lock left held on {worker_name}"
            );
        }
        set_node_cycles_delay(&cluster.home.sb, 0.0);
        for worker in &cluster.workers {
            set_node_cycles_delay(&worker.sb, 0.0);
        }
        assert!(
            saw_running,
            "{prop}: run {run_idx} foreground flapping did not overlap running sequence"
        );
        let job = wait_job_complete(&cluster.home, &job_id, 8, Duration::from_secs(60), prop);
        assert_partition(&job, 8, prop);
        assert_png_set(&out_dir, &frames, 128, 128, prop);
        wait_workers_idle(&cluster, &ids, Duration::from_secs(30), prop);
    })
    .check();
}

/// P-BB-26-03-5: revoking a live worker while it holds a lease (without killing
/// it) reassigns its chunk, completes all 10 frames matching local parity,
/// removes it from the roster, stops its broker, rejects replay of its original
/// pairing ticket, and leaves the surviving worker idle.
#[test]
fn p_bb_26_03_revoke_live_worker_mid_sequence_and_block_replay() {
    let prop = "P-BB-26-03-5";
    let Some(real) = require_cycles(prop) else {
        return;
    };
    require_blood(prop);
    let slow = SlowCyclesRuntime::new(&real, 0.0, "revoke")
        .unwrap_or_else(|e| panic!("{prop}: slow cycles runtime: {e:#}"));
    let cluster = FarmCluster::with_config(
        "t26-03-revoke",
        2,
        json!({ "loopback": true, "device": "CPU" }),
        Some(slow.bins.clone()),
    )
    .unwrap_or_else(|e| panic!("{prop}: create cluster: {e:#}"));
    let ticket0 = cluster
        .pair_worker("film", 0)
        .unwrap_or_else(|e| panic!("{prop}: pair W0: {e:#}"));
    assert!(
        !ticket0.is_empty(),
        "{prop}: fresh W0 must receive a pairing ticket"
    );
    let ticket1 = cluster
        .pair_worker("film", 1)
        .unwrap_or_else(|e| panic!("{prop}: pair W1: {e:#}"));
    assert!(
        !ticket1.is_empty(),
        "{prop}: fresh W1 must receive a pairing ticket"
    );
    cluster
        .wait_remote_workers_idle(Duration::from_secs(90))
        .unwrap_or_else(|e| {
            panic!(
                "{prop}: workers idle after pair: {e:#}\n{}",
                cluster.home.dump_logs()
            )
        });
    install_scene(&cluster.home.sb, "film", prop, ANIM_CUBE_BLOOD);
    let wid0 = cluster.worker_ids[0].clone();
    let wid1 = cluster.worker_ids[1].clone();
    set_node_cycles_delay(&cluster.home.sb, 0.6);
    set_node_cycles_delay(&cluster.workers[0].sb, 0.6);
    set_node_cycles_delay(&cluster.workers[1].sb, 0.6);

    let frames: Vec<i32> = (0..10).collect();
    let out_dir = cluster.home.sb.path("revoke-out");
    let job_id = submit_bg_sequence(
        &cluster.home.sb,
        "film",
        json!({
            "out_dir": path_str(&out_dir),
            "frames": frames,
            "width": 128u32,
            "height": 128u32,
            "samples": 2u32,
            "engine": "CYCLES",
            "device": "CPU",
            "job_name": "revoke-job"
        }),
        prop,
    );
    wait_job_worker_lease(
        &cluster.home,
        &job_id,
        &wid0,
        0,
        Duration::from_secs(30),
        prop,
    );
    let revoke = cluster
        .home
        .sb
        .ba(&["worker", "revoke", &wid0])
        .expect("revoke live W0");
    revoke.assert_ok(prop);
    assert_eq!(
        revoke.stdout.trim(),
        format!("revoked {wid0}"),
        "{prop}: revoke output: {}",
        revoke.summary()
    );
    set_node_cycles_delay(&cluster.home.sb, 0.0);
    set_node_cycles_delay(&cluster.workers[1].sb, 0.0);

    let job = wait_job_complete(&cluster.home, &job_id, 10, Duration::from_secs(60), prop);
    assert!(
        job["retries"].as_u64().unwrap_or(0) > 0,
        "{prop}: revoked in-flight lease must be reassigned: {job}"
    );
    assert!(
        lane_verified(&job, &wid1) > 0,
        "{prop}: surviving W1 verified no frames: {job}"
    );
    assert_partition(&job, 10, prop);
    assert_png_set(&out_dir, &frames, 128, 128, prop);
    let (_local, oracle_dir) =
        render_local_oracle(prop, "t26-03-revoke-local", &frames, 128, 128, 2);
    assert_local_parity(&out_dir, oracle_dir.path(), &frames, 128, 128, prop);

    wait_worker_state(
        &cluster.home,
        &wid0,
        Duration::from_secs(10),
        "revoked W0 removed from roster",
        prop,
        |w| w.is_none(),
    );
    wait_broker_exited(&cluster.workers[0], prop);

    let replay = join_stdin(&cluster.workers[0], &ticket0);
    replay.assert_err(prop);
    assert!(
        !replay.stdout.contains(&ticket0) && !replay.stderr.contains(&ticket0),
        "{prop}: revoked pairing ticket echoed on replay: {}",
        replay.summary()
    );
    cluster
        .home
        .wait_status(
            Duration::from_secs(10),
            "revoked W0 stays absent after ticket replay",
            |st| farm_worker(st, &wid0).is_none(),
        )
        .unwrap_or_else(|e| {
            panic!(
                "{prop}: revoked W0 re-entered roster after replay: {e:#}\n{}",
                cluster.home.dump_logs()
            )
        });
    let final_status = wait_workers_idle(
        &cluster,
        std::slice::from_ref(&wid1),
        Duration::from_secs(30),
        prop,
    );
    assert!(
        farm_worker(&final_status, &wid0).is_none(),
        "{prop}: revoked W0 present after replay: {final_status}"
    );
    cluster.workers[0].sb.stop_all();
    for node in [&cluster.home, &cluster.workers[0], &cluster.workers[1]] {
        assert_no_render_children(node, Duration::from_secs(15), prop);
    }
}

/// P-BB-26-03-6: three mid-render foreground-lock yields on the same frame of
/// a pinned-worker sequence must not fail the job (cooperative local-priority
/// yields must not burn retry attempts). Suspected live bug probe.
#[test]
fn p_bb_26_03_pinned_worker_three_foreground_yields_must_not_fail() {
    let prop = "P-BB-26-03-6";
    let Some(real) = require_cycles(prop) else {
        return;
    };
    require_blood(prop);
    let slow = SlowCyclesRuntime::new(&real, 0.0, "pinned")
        .unwrap_or_else(|e| panic!("{prop}: slow cycles runtime: {e:#}"));
    let cluster = FarmCluster::with_config(
        "t26-03-pinned",
        1,
        json!({ "loopback": true, "device": "CPU" }),
        Some(slow.bins.clone()),
    )
    .unwrap_or_else(|e| panic!("{prop}: create cluster: {e:#}"));
    cluster
        .pair_all("film", Duration::from_secs(90))
        .unwrap_or_else(|e| {
            panic!(
                "{prop}: pair worker: {e:#}\n{}",
                cluster.home.dump_logs()
            )
        });
    install_scene(&cluster.home.sb, "film", prop, ANIM_CUBE_BLOOD);
    let wid0 = cluster.worker_ids[0].clone();
    set_node_cycles_delay(&cluster.workers[0].sb, 1.0);

    let frames = vec![0i32, 12i32];
    let out_dir = cluster.home.sb.path("pinned-out");
    let job_id = submit_bg_sequence(
        &cluster.home.sb,
        "film",
        json!({
            "out_dir": path_str(&out_dir),
            "frames": frames,
            "width": 128u32,
            "height": 128u32,
            "samples": 1u32,
            "engine": "CYCLES",
            "device": "CPU",
            "worker": wid0,
            "job_name": "pinned-three-yields"
        }),
        prop,
    );
    for cycle in 0..3 {
        cluster
            .home
            .wait_status(
                Duration::from_secs(30),
                &format!("pinned W0 rendering lease cycle {cycle}"),
                |st| {
                    farm_job(st, &job_id).is_some_and(|j| j["stage"] == json!("render"))
                        && farm_worker(st, &wid0).is_some_and(|w| {
                            w["state"] == json!("rendering")
                                && w["leased"]
                                    .as_array()
                                    .is_some_and(|leased| !leased.is_empty())
                        })
                },
            )
            .unwrap_or_else(|e| {
                panic!(
                    "{prop}: pinned W0 never reached rendering lease in cycle {cycle}: {e:#}\n{}",
                    cluster.home.dump_logs()
                )
            });
        foreground_yield_cycle(&cluster, 0, Duration::from_secs(20), prop);
    }
    set_node_cycles_delay(&cluster.workers[0].sb, 0.0);

    let job = wait_farm_job(
        &cluster.home,
        Duration::from_secs(45),
        "pinned job terminal after three foreground yields",
        prop,
        |j| {
            j["job"] == json!(job_id)
                && matches!(j["stage"].as_str(), Some("complete" | "failed"))
        },
    );
    assert_eq!(
        job["stage"].as_str(),
        Some("complete"),
        "{prop}: pinned job failed after three cooperative local_priority yields: {job}"
    );
    assert_eq!(job["verified"].as_u64(), Some(2), "{prop}: {job}");
    let waited = wait_job(&cluster.home.sb, "film", &job_id, 30_000, prop);
    assert_eq!(
        waited["state"].as_str(),
        Some("succeeded"),
        "{prop}: pinned job wait result: {waited}"
    );
    assert_eq!(
        waited["result"]["frames_rendered"].as_u64(),
        Some(2),
        "{prop}: pinned job wait result: {waited}"
    );
    assert_png_set(&out_dir, &frames, 128, 128, prop);
    wait_workers_idle(&cluster, &cluster.worker_ids, Duration::from_secs(30), prop);
}
