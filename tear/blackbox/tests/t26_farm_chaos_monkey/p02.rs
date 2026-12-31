//! T26 p02: SIGSTOP/SIGCONT split-brain Chaos Monkey tests.
//!
//! Every scenario freezes a real Farm process inside a strictly isolated
//! sandbox (broker or render child), exercises lease/grace/eviction/stale
//! semantics through the public CLI and filesystem output contract, and
//! verifies recovery, frame integrity, and parity against a local render.
//! Zero internal crate imports; transport-agnostic assertions only.

use crate::farm_deep_common::*;
use ba_tear_bb::oracles::{file_sha256, image_diff};
use ba_tear_bb::{
    FarmCluster, FarmNode, Sandbox, bb_property, require_blood, require_cycles, wait_until,
    wait_until_some,
};
use serde_json::{Value, json};
use std::collections::BTreeSet;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};
use tear_pbt::prelude::*;

const SESSION: &str = "film";

const SCENE_SCRIPT: &str = r#"use baku;

pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    s.render_engine("CYCLES")?
    s.sky(0.08, 0.12, 0.18)?
    let mat = s.material("Mat", baku.pbr(0.8, 0.25, 0.2, 0.1, 0.4))?
    let b = s.box("Cube", 1.2, 1.2, 1.2)?.at(0.0, 0.0, 0.6)?.mat(mat)?
    let _ = b.key_loc(0u32, -0.8, 0.0, 0.6)?
    let _ = b.key_loc(11u32, 0.8, 0.0, 0.6)?
    let _ = s.light(baku.point(500.0, 0.1).at(2.0, -2.0, 3.0))?
    s.shot(baku.Shot {
        frame: 0u32,
        name: "Cam",
        camera: baku.camera(42.0).at(0.0, -4.5, 1.8).look_at(0.0, 0.0, 0.6),
    })?
}
"#;

const P_BRIEF: &str = "P-BB-26-02-1";
const P_REBIND: &str = "P-BB-26-02-2";
const P_FLAGSHIP: &str = "P-BB-26-02-3";
const P_RACE: &str = "P-BB-26-02-4";
const P_CHILD: &str = "P-BB-26-02-5";

fn frame_path(dir: &Path, frame: i32) -> PathBuf {
    dir.join(format!("frame_{frame:04}.png"))
}

fn leased_frames(worker: &Value) -> Vec<i64> {
    worker
        .get("leased")
        .and_then(Value::as_array)
        .map(|frames| frames.iter().filter_map(Value::as_i64).collect())
        .unwrap_or_default()
}

fn leased_intersects(worker: &Value, frames: &[i64]) -> bool {
    let leased = leased_frames(worker);
    frames.iter().any(|frame| leased.contains(frame))
}

fn lane_verified(job: &Value, wid: &str) -> u64 {
    job.get("lanes")
        .and_then(Value::as_array)
        .map_or(0, |lanes| {
            lanes
                .iter()
                .find(|lane| lane.get("id").and_then(Value::as_str) == Some(wid))
                .and_then(|lane| lane.get("verified").and_then(Value::as_u64))
                .unwrap_or(0)
        })
}

fn stale_total(home: &FarmNode) -> Option<u64> {
    let status = home.status().ok()?;
    status
        .pointer("/farm/stale_rejections")
        .and_then(Value::as_u64)
}

fn worker_stale_snapshot(node: &FarmNode) -> Option<u64> {
    let status = node.status().ok()?;
    status
        .pointer("/farm/workers/0/stale_rejections")
        .and_then(Value::as_u64)
}

fn sole_worker_broker_pid(node: &FarmNode, prop: &str) -> u32 {
    let pids = verified_broker_pids(node, "--farm-worker");
    assert_eq!(
        pids.len(),
        1,
        "{prop}: expected exactly one worker broker on {}, got {pids:?}",
        node.name
    );
    pids[0]
}

fn freeze_worker_broker(node: &FarmNode, prop: &str) -> (StoppedGuard, u32) {
    let pid = sole_worker_broker_pid(node, prop);
    let mut guard = StoppedGuard::new(true);
    guard
        .stop(&node.sb, pid)
        .unwrap_or_else(|error| panic!("{prop}: freeze worker broker pid {pid}: {error:#}"));
    wait_pid_stopped(pid, Duration::from_secs(10), prop);
    (guard, pid)
}

fn wait_worker_clean_idle(home: &FarmNode, wid: &str, prop: &str) {
    wait_worker_state(
        home,
        wid,
        Duration::from_secs(30),
        &format!("worker {wid} idle clean"),
        prop,
        |row| {
            row.is_some_and(|worker| {
                worker.get("state").and_then(Value::as_str) == Some("idle")
                    && worker
                        .get("leased")
                        .and_then(Value::as_array)
                        .is_some_and(Vec::is_empty)
                    && worker
                        .get("outbox_frames")
                        .and_then(Value::as_u64)
                        .unwrap_or(0)
                        == 0
            })
        },
    );
}

fn wait_job_by_id(
    cluster: &FarmCluster,
    job_id: &str,
    frames: &[i32],
    timeout: Duration,
    prop: &str,
) -> Value {
    let total = u64::try_from(frames.len()).expect("frame count");
    let job = wait_farm_job(
        &cluster.home,
        timeout,
        &format!("farm job {job_id} complete"),
        prop,
        |row| {
            row.get("job").and_then(Value::as_str) == Some(job_id)
                && row.get("stage").and_then(Value::as_str) == Some("complete")
                && row.get("verified").and_then(Value::as_u64) == Some(total)
        },
    );
    let served = wait_job(&cluster.home.sb, SESSION, job_id, 30_000, prop);
    assert_eq!(
        served["state"].as_str(),
        Some("succeeded"),
        "{prop}: job.wait state: {served}"
    );
    assert_eq!(
        served["result"]["frames_rendered"].as_u64(),
        Some(total),
        "{prop}: frames_rendered: {served}"
    );
    job
}

fn local_oracle_sequence(
    prop: &str,
    frames: &[i32],
    width: u32,
    height: u32,
    samples: u32,
) -> tempfile::TempDir {
    let dir = tempfile::tempdir().unwrap_or_else(|error| panic!("{prop}: oracle dir: {error:#}"));
    let local = Sandbox::new("t26-p02-oracle")
        .unwrap_or_else(|error| panic!("{prop}: oracle sandbox: {error:#}"));
    local
        .run_blood("local", SCENE_SCRIPT, &["--no-qa"])
        .unwrap_or_else(|error| panic!("{prop}: oracle scene: {error:#}"))
        .assert_ok(prop);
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
        .unwrap_or_else(|error| panic!("{prop}: oracle render.sequence: {error:#}"));
    let result = ok_json(&out, prop);
    assert_eq!(
        result["frames_rendered"].as_u64(),
        Some(u64::try_from(frames.len()).expect("frame count")),
        "{prop}: oracle frames_rendered: {result}"
    );
    dir
}

fn assert_valid_sequence(out_dir: &Path, frames: &[i32], width: u32, height: u32, prop: &str) {
    assert_files(out_dir, &frame_names(frames, "png"), prop);
    let mut hashes = BTreeSet::new();
    for frame in frames {
        let path = frame_path(out_dir, *frame);
        check_png(&path, width, height, prop);
        let hash = file_sha256(&path)
            .unwrap_or_else(|error| panic!("{prop}: hash {}: {error:#}", path.display()));
        assert_eq!(hash.len(), 64, "{prop}: frame {frame} sha256 length");
        hashes.insert(hash);
    }
    assert_eq!(
        hashes.len(),
        frames.len(),
        "{prop}: sequence frames must have distinct hashes"
    );
}

fn assert_sequence_matches_local(
    out_dir: &Path,
    oracle_dir: &Path,
    frames: &[i32],
    width: u32,
    height: u32,
    prop: &str,
) {
    assert_valid_sequence(out_dir, frames, width, height, prop);
    let mut oracle_hashes = BTreeSet::new();
    for frame in frames {
        let dist = check_png(&frame_path(out_dir, *frame), width, height, prop);
        let oracle_path = frame_path(oracle_dir, *frame);
        let oracle = check_png(&oracle_path, width, height, prop);
        assert_parity(&dist, &oracle, 1.0, prop);
        let diff = image_diff(&dist, &oracle)
            .unwrap_or_else(|error| panic!("{prop}: image_diff frame {frame}: {error:#}"));
        assert!(
            diff.max_err <= 32 && diff.changed_frac <= 0.05,
            "{prop}: frame {frame} parity mae={:.3} max_err={} changed_frac={:.4}",
            diff.mae,
            diff.max_err,
            diff.changed_frac
        );
        oracle_hashes.insert(file_sha256(&oracle_path).unwrap_or_else(|error| {
            panic!("{prop}: oracle hash {}: {error:#}", oracle_path.display())
        }));
    }
    assert_eq!(
        oracle_hashes.len(),
        frames.len(),
        "{prop}: local oracle frames must be distinct"
    );
}

fn assert_provenance_matches_files(job: &Value, dir: &Path, frames: &[i32], prop: &str) {
    let provenance = job
        .get("provenance")
        .and_then(Value::as_array)
        .unwrap_or_else(|| panic!("{prop}: job row missing provenance: {job}"));
    let mut seen = BTreeSet::new();
    for entry in provenance {
        let frame = entry
            .get("frame")
            .and_then(Value::as_i64)
            .unwrap_or_else(|| panic!("{prop}: provenance entry missing frame: {entry}"));
        assert!(
            frames
                .iter()
                .any(|candidate| i64::from(*candidate) == frame),
            "{prop}: unexpected provenance frame {frame}: {entry}"
        );
        assert!(
            seen.insert(frame),
            "{prop}: duplicate provenance frame {frame}: {provenance:?}"
        );
        let path = frame_path(dir, i32::try_from(frame).expect("frame fits i32"));
        let actual = file_sha256(&path)
            .unwrap_or_else(|error| panic!("{prop}: hash {}: {error:#}", path.display()));
        assert_eq!(
            entry.get("sha256").and_then(Value::as_str),
            Some(actual.as_str()),
            "{prop}: provenance sha256 mismatch for frame {frame}"
        );
    }
    assert_eq!(
        seen.len(),
        frames.len(),
        "{prop}: provenance must cover every frame: {provenance:?}"
    );
}

fn run_brief_sigstop_case(cluster: &FarmCluster, wid: &str, pause_ms: u64, out_dir: &Path) {
    let prop = P_BRIEF;
    set_node_cycles_delay(&cluster.workers[0].sb, 0.8);
    let frames = [0i32, 1, 2];
    let job_id = submit_bg_sequence(
        &cluster.home.sb,
        SESSION,
        json!({
            "out_dir": path_str(out_dir),
            "frames": frames,
            "width": 128u32,
            "height": 128u32,
            "samples": 1u32,
            "engine": "CYCLES",
            "device": "CPU",
            "worker": wid,
            "job_name": "pbt-brief"
        }),
        prop,
    );
    let target_frames = wait_until_some(
        Duration::from_secs(20),
        Duration::from_millis(25),
        "brief pause worker lease",
        || {
            let status = cluster.home.status().ok()?;
            let worker = farm_worker(&status, wid)?;
            if worker["state"] != json!("rendering") {
                return None;
            }
            let leased = leased_frames(worker);
            if leased.is_empty() {
                return None;
            }
            let job = farm_job(&status, &job_id)?;
            (job["stage"] == json!("render")).then_some(leased)
        },
    )
    .unwrap_or_else(|error| panic!("{prop}: {error:#}\n{}", cluster.home.dump_logs()));

    let (mut guard, broker_pid) = freeze_worker_broker(&cluster.workers[0], prop);
    let until = Instant::now() + Duration::from_millis(pause_ms);
    wait_until(
        Duration::from_millis(pause_ms) + Duration::from_secs(2),
        Duration::from_millis(100),
        "brief pause elapsed",
        || {
            let status = cluster
                .home
                .status()
                .unwrap_or_else(|error| panic!("{prop}: home status during pause: {error:#}"));
            let worker = farm_worker(&status, wid)
                .unwrap_or_else(|| panic!("{prop}: worker row missing during pause: {status}"));
            assert_ne!(
                worker["state"],
                json!("reconnecting"),
                "{prop}: brief pause must not enter reconnecting: {worker}"
            );
            assert_eq!(
                worker["grace_remaining_s"].as_u64().unwrap_or(u64::MAX),
                0,
                "{prop}: brief pause must not arm grace: {worker}"
            );
            let leased = leased_frames(worker);
            for frame in &target_frames {
                assert!(
                    leased.contains(frame),
                    "{prop}: frame {frame} lost during brief pause: {worker}"
                );
            }
            Instant::now() >= until
        },
    )
    .unwrap_or_else(|error| panic!("{prop}: {error:#}"));

    guard.thaw_all();
    wait_until(
        Duration::from_secs(10),
        Duration::from_millis(25),
        "brief pause broker thawed",
        || !is_pid_stopped(broker_pid),
    )
    .unwrap_or_else(|error| panic!("{prop}: {error:#}"));
    set_node_cycles_delay(&cluster.workers[0].sb, 0.0);

    let job = wait_job_by_id(cluster, &job_id, &frames, Duration::from_secs(60), prop);
    assert_eq!(
        job["retries"].as_u64().unwrap_or(u64::MAX),
        0,
        "{prop}: retries after brief pause: {job}"
    );
    assert_eq!(
        job["stale_rejections"].as_u64().unwrap_or(u64::MAX),
        0,
        "{prop}: job stale after brief pause: {job}"
    );
    assert_eq!(
        job["home_frames"].as_u64().unwrap_or(u64::MAX),
        0,
        "{prop}: pinned job ran on home: {job}"
    );
    assert_eq!(
        lane_verified(&job, wid),
        3,
        "{prop}: pinned lane verified: {job}"
    );
    assert!(
        stale_total(&cluster.home).is_none_or(|n| n == 0),
        "{prop}: top-level stale after brief pause"
    );
    wait_worker_clean_idle(&cluster.home, wid, prop);
    assert_valid_sequence(out_dir, &frames, 128, 128, prop);
}

/// P-BB-26-02-1: a brief broker freeze (300..=2500 ms, well inside the lease
/// window) never trips reconnection/grace or reassignment; after thaw the same
/// pinned worker finishes all 3 frames with zero retries and zero stale frames.
#[test]
fn p_bb_26_02_pbt_brief_sigstop_pause_recovers_without_loss() {
    let Some(real) = require_cycles(P_BRIEF) else {
        return;
    };
    require_blood(P_BRIEF);
    let _slow = SlowCyclesRuntime::new(&real, 0.0, "p02-brief")
        .unwrap_or_else(|error| panic!("{P_BRIEF}: slow cycles runtime: {error:#}"));
    let cluster = FarmCluster::with_config(
        "t26-p02-brief",
        1,
        json!({"loopback": true, "device": "CPU"}),
        Some(_slow.bins.clone()),
    )
    .unwrap_or_else(|error| panic!("{P_BRIEF}: cluster: {error:#}"));
    cluster
        .pair_all(SESSION, Duration::from_secs(90))
        .unwrap_or_else(|error| panic!("{P_BRIEF}: pair: {error:#}\n{}", cluster.home.dump_logs()));
    install_scene(&cluster.home.sb, SESSION, P_BRIEF, SCENE_SCRIPT);
    let wid0 = cluster.worker_ids[0].clone();
    let mut case = 0u32;
    bb_property(
        P_BRIEF,
        3,
        gens::u64_range(300..=2500),
        |_cx, pause_ms| -> Result<(), String> {
            let out_dir = cluster.home.sb.path(format!("pbt-brief-{case}"));
            case += 1;
            run_brief_sigstop_case(&cluster, &wid0, pause_ms, &out_dir);
            Ok(())
        },
    )
    .check();
}

/// P-BB-26-02-2: a pinned worker frozen past the lease window but still inside
/// the disconnect grace window keeps its lease suspended; thawing it rebinds
/// and commits every frame with zero retries and zero stale rejections.
#[test]
fn p_bb_26_02_sigstop_past_lease_ttl_within_grace_rebinds_and_commits() {
    let Some(real) = require_cycles(P_REBIND) else {
        return;
    };
    require_blood(P_REBIND);
    let _slow = SlowCyclesRuntime::new(&real, 0.0, "p02-rebind")
        .unwrap_or_else(|error| panic!("{P_REBIND}: slow cycles runtime: {error:#}"));
    let cluster = FarmCluster::with_config(
        "t26-p02-rebind",
        1,
        json!({"loopback": true, "device": "CPU"}),
        Some(_slow.bins.clone()),
    )
    .unwrap_or_else(|error| panic!("{P_REBIND}: cluster: {error:#}"));
    cluster
        .pair_all(SESSION, Duration::from_secs(90))
        .unwrap_or_else(|error| {
            panic!("{P_REBIND}: pair: {error:#}\n{}", cluster.home.dump_logs())
        });
    install_scene(&cluster.home.sb, SESSION, P_REBIND, SCENE_SCRIPT);
    let wid0 = cluster.worker_ids[0].clone();
    set_node_cycles_delay(&cluster.workers[0].sb, 0.8);
    let frames = [0i32, 1, 2, 3];
    let out_dir = cluster.home.sb.path("rebind-out");
    let job_id = submit_bg_sequence(
        &cluster.home.sb,
        SESSION,
        json!({
            "out_dir": path_str(&out_dir),
            "frames": frames,
            "width": 128u32,
            "height": 128u32,
            "samples": 2u32,
            "engine": "CYCLES",
            "device": "CPU",
            "worker": wid0,
            "job_name": "rebind"
        }),
        P_REBIND,
    );
    let target_frames = wait_until_some(
        Duration::from_secs(20),
        Duration::from_millis(25),
        "rebind worker lease",
        || {
            let status = cluster.home.status().ok()?;
            let worker = farm_worker(&status, &wid0)?;
            if worker["state"] != json!("rendering") {
                return None;
            }
            let leased = leased_frames(worker);
            if leased.is_empty() {
                return None;
            }
            let job = farm_job(&status, &job_id)?;
            (job["stage"] == json!("render")).then_some(leased)
        },
    )
    .unwrap_or_else(|error| panic!("{P_REBIND}: {error:#}\n{}", cluster.home.dump_logs()));

    let stop_at = Instant::now();
    let (mut guard, broker_pid) = freeze_worker_broker(&cluster.workers[0], P_REBIND);

    wait_until_some(
        Duration::from_secs(25),
        Duration::from_millis(50),
        "worker reconnecting within grace",
        || {
            let status = cluster.home.status().ok()?;
            let worker = farm_worker(&status, &wid0)?;
            let state = worker.get("state").and_then(Value::as_str)?;
            let reason = worker.get("reason").and_then(Value::as_str).unwrap_or("");
            let grace = worker.get("grace_remaining_s").and_then(Value::as_u64)?;
            let leased = leased_frames(worker);
            let held = target_frames.iter().all(|frame| leased.contains(frame));
            (state == "reconnecting"
                && reason == "reconnecting"
                && (1..=60).contains(&grace)
                && held)
                .then_some(())
        },
    )
    .unwrap_or_else(|error| panic!("{P_REBIND}: {error:#}\n{}", cluster.home.dump_logs()));

    wait_until(
        Duration::from_secs(30),
        Duration::from_millis(100),
        "hold past lease ttl within grace",
        || {
            let status = cluster
                .home
                .status()
                .unwrap_or_else(|error| panic!("{P_REBIND}: home status: {error:#}"));
            let worker = farm_worker(&status, &wid0)
                .unwrap_or_else(|| panic!("{P_REBIND}: worker row missing: {status}"));
            assert_eq!(
                worker.get("state").and_then(Value::as_str),
                Some("reconnecting"),
                "{P_REBIND}: worker must stay reconnecting inside grace: {worker}"
            );
            assert_eq!(
                worker.get("reason").and_then(Value::as_str),
                Some("reconnecting"),
                "{P_REBIND}: worker reason inside grace: {worker}"
            );
            let grace = worker
                .get("grace_remaining_s")
                .and_then(Value::as_u64)
                .unwrap_or(0);
            assert!(
                (1..=60).contains(&grace),
                "{P_REBIND}: grace_remaining_s out of range: {worker}"
            );
            let leased = leased_frames(worker);
            for frame in &target_frames {
                assert!(
                    leased.contains(frame),
                    "{P_REBIND}: frame {frame} lost inside grace: {worker}"
                );
            }
            if let Some(rows) = status.pointer("/farm/workers").and_then(Value::as_array) {
                for row in rows {
                    if row.get("id").and_then(Value::as_str) == Some(wid0.as_str()) {
                        continue;
                    }
                    let other = leased_frames(row);
                    for frame in &target_frames {
                        assert!(
                            !other.contains(frame),
                            "{P_REBIND}: frame {frame} reassigned inside grace to {row}"
                        );
                    }
                }
            }
            let job = farm_job(&status, &job_id)
                .unwrap_or_else(|| panic!("{P_REBIND}: job row missing: {status}"));
            assert_eq!(
                job.get("stage").and_then(Value::as_str),
                Some("render"),
                "{P_REBIND}: job must not complete while pinned worker is frozen: {job}"
            );
            assert!(
                job.get("verified").and_then(Value::as_u64).unwrap_or(0) < 4,
                "{P_REBIND}: job verified advanced while frozen: {job}"
            );
            stop_at.elapsed() >= Duration::from_secs(20)
        },
    )
    .unwrap_or_else(|error| panic!("{P_REBIND}: {error:#}\n{}", cluster.home.dump_logs()));

    guard.thaw_all();
    wait_until(
        Duration::from_secs(10),
        Duration::from_millis(25),
        "rebind broker thawed",
        || !is_pid_stopped(broker_pid),
    )
    .unwrap_or_else(|error| panic!("{P_REBIND}: {error:#}"));
    set_node_cycles_delay(&cluster.workers[0].sb, 0.0);

    let job = wait_job_by_id(
        &cluster,
        &job_id,
        &frames,
        Duration::from_secs(60),
        P_REBIND,
    );
    assert_eq!(
        job["retries"].as_u64().unwrap_or(u64::MAX),
        0,
        "{P_REBIND}: in-grace rebind must not retry: {job}"
    );
    assert_eq!(
        job["stale_rejections"].as_u64().unwrap_or(u64::MAX),
        0,
        "{P_REBIND}: in-grace rebind stale: {job}"
    );
    assert!(
        stale_total(&cluster.home).is_none_or(|n| n == 0),
        "{P_REBIND}: top-level stale after in-grace rebind"
    );
    assert_eq!(
        job["home_frames"].as_u64().unwrap_or(u64::MAX),
        0,
        "{P_REBIND}: pinned job ran on home: {job}"
    );
    assert_eq!(
        lane_verified(&job, &wid0),
        4,
        "{P_REBIND}: pinned lane verified: {job}"
    );
    wait_worker_clean_idle(&cluster.home, &wid0, P_REBIND);
    let oracle = local_oracle_sequence(P_REBIND, &frames, 128, 128, 2);
    assert_sequence_matches_local(&out_dir, oracle.path(), &frames, 128, 128, P_REBIND);
}

/// P-BB-26-02-3: flagship split-brain. The victim broker is frozen through the
/// full grace expiry while its render child finishes locally; surviving lanes
/// reassign and complete all 6 frames. Thawing the evicted zombie afterward
/// must reject its stale frame, leave every completed file's bytes, inode and
/// mtime completely unchanged, and allow a fresh pinned render on that worker.
#[test]
fn p_bb_26_02_sigstop_full_grace_expiry_reassign_and_late_thaw_no_overwrite() {
    let Some(real) = require_cycles(P_FLAGSHIP) else {
        return;
    };
    require_blood(P_FLAGSHIP);
    let _slow = SlowCyclesRuntime::new(&real, 0.0, "p02-flagship")
        .unwrap_or_else(|error| panic!("{P_FLAGSHIP}: slow cycles runtime: {error:#}"));
    let cluster = FarmCluster::with_config(
        "t26-p02-flagship",
        2,
        json!({"loopback": true, "device": "CPU"}),
        Some(_slow.bins.clone()),
    )
    .unwrap_or_else(|error| panic!("{P_FLAGSHIP}: cluster: {error:#}"));
    cluster
        .pair_all(SESSION, Duration::from_secs(90))
        .unwrap_or_else(|error| {
            panic!(
                "{P_FLAGSHIP}: pair: {error:#}\n{}",
                cluster.home.dump_logs()
            )
        });
    install_scene(&cluster.home.sb, SESSION, P_FLAGSHIP, SCENE_SCRIPT);
    let wid0 = cluster.worker_ids[0].clone();
    let wid1 = cluster.worker_ids[1].clone();
    set_node_cycles_delay(&cluster.workers[0].sb, 0.8);
    set_node_cycles_delay(&cluster.workers[1].sb, 0.3);
    set_node_cycles_delay(&cluster.home.sb, 1.0);
    let frames: Vec<i32> = (0..6).collect();
    let out_dir = cluster.home.sb.path("flagship-out");
    let job_id = submit_bg_sequence(
        &cluster.home.sb,
        SESSION,
        json!({
            "out_dir": path_str(&out_dir),
            "frames": frames,
            "width": 128u32,
            "height": 128u32,
            "samples": 1u32,
            "engine": "CYCLES",
            "device": "CPU",
            "job_name": "flagship"
        }),
        P_FLAGSHIP,
    );
    let frozen_frames = wait_until_some(
        Duration::from_secs(20),
        Duration::from_millis(25),
        "flagship worker lease",
        || {
            let status = cluster.home.status().ok()?;
            let worker = farm_worker(&status, &wid0)?;
            if worker["state"] != json!("rendering") {
                return None;
            }
            let leased = leased_frames(worker);
            if leased.is_empty() {
                return None;
            }
            let job = farm_job(&status, &job_id)?;
            (job["stage"] == json!("render")).then_some(leased)
        },
    )
    .unwrap_or_else(|error| panic!("{P_FLAGSHIP}: {error:#}\n{}", cluster.home.dump_logs()));
    assert!(
        !frozen_frames.is_empty(),
        "{P_FLAGSHIP}: victim must hold at least one lease"
    );

    let worker_stale_before = wait_until_some(
        Duration::from_secs(10),
        Duration::from_millis(100),
        "flagship worker snapshot",
        || worker_stale_snapshot(&cluster.workers[0]),
    )
    .unwrap_or_else(|error| panic!("{P_FLAGSHIP}: {error:#}\n{}", cluster.home.dump_logs()));

    let (mut guard, broker_pid) = freeze_worker_broker(&cluster.workers[0], P_FLAGSHIP);
    set_node_cycles_delay(&cluster.workers[1].sb, 0.0);
    set_node_cycles_delay(&cluster.home.sb, 0.0);

    wait_worker_state(
        &cluster.home,
        &wid0,
        Duration::from_secs(140),
        "flagship worker evicted after grace",
        P_FLAGSHIP,
        |row| {
            row.is_some_and(|worker| {
                worker.get("state").and_then(Value::as_str) == Some("offline")
                    && worker.get("reason").and_then(Value::as_str) == Some("worker_offline")
                    && worker
                        .get("leased")
                        .and_then(Value::as_array)
                        .is_some_and(Vec::is_empty)
            })
        },
    );
    let job = wait_job_by_id(
        &cluster,
        &job_id,
        &frames,
        Duration::from_secs(140),
        P_FLAGSHIP,
    );
    assert!(
        job["retries"].as_u64().unwrap_or(0) >= 1,
        "{P_FLAGSHIP}: evicted leases must be retried: {job}"
    );
    assert_eq!(
        job["stale_rejections"].as_u64().unwrap_or(u64::MAX),
        0,
        "{P_FLAGSHIP}: stale counter before zombie thaw: {job}"
    );
    assert!(
        is_pid_stopped(broker_pid),
        "{P_FLAGSHIP}: victim must stay frozen through completion"
    );
    wait_worker_clean_idle(&cluster.home, &wid1, P_FLAGSHIP);
    assert_valid_sequence(&out_dir, &frames, 128, 128, P_FLAGSHIP);
    let baseline: Vec<FrameMeta> = frames
        .iter()
        .map(|frame| {
            let path = frame_path(&out_dir, *frame);
            frame_meta(&path).unwrap_or_else(|error| {
                panic!("{P_FLAGSHIP}: baseline meta {}: {error:#}", path.display())
            })
        })
        .collect();
    assert_provenance_matches_files(&job, &out_dir, &frames, P_FLAGSHIP);
    // Note: ba-supervisor/src/farm.rs:438-460 omits top-level /farm/stale_rejections
    // from the sanitized snapshot; verify it when present and always verify the
    // worker-side stale_rejections counter plus immutable FrameMeta below.
    let stale_before = stale_total(&cluster.home);

    guard.thaw_all();
    wait_until(
        Duration::from_secs(10),
        Duration::from_millis(25),
        "flagship broker thawed",
        || !is_pid_stopped(broker_pid),
    )
    .unwrap_or_else(|error| panic!("{P_FLAGSHIP}: {error:#}"));
    set_node_cycles_delay(&cluster.workers[0].sb, 0.0);
    if let Some(before) = stale_before {
        wait_until(
            Duration::from_secs(30),
            Duration::from_millis(100),
            "flagship home stale_rejections increments",
            || stale_total(&cluster.home).is_some_and(|count| count > before),
        )
        .unwrap_or_else(|error| panic!("{P_FLAGSHIP}: {error:#}\n{}", cluster.home.dump_logs()));
    }
    wait_until(
        Duration::from_secs(30),
        Duration::from_millis(150),
        "flagship worker stale snapshot increments",
        || {
            worker_stale_snapshot(&cluster.workers[0])
                .is_some_and(|count| count > worker_stale_before)
        },
    )
    .unwrap_or_else(|error| panic!("{P_FLAGSHIP}: {error:#}\n{}", cluster.home.dump_logs()));
    wait_worker_clean_idle(&cluster.home, &wid0, P_FLAGSHIP);

    assert_files(&out_dir, &frame_names(&frames, "png"), P_FLAGSHIP);
    for (frame, before) in frames.iter().zip(&baseline) {
        let path = frame_path(&out_dir, *frame);
        let after = frame_meta(&path).unwrap_or_else(|error| {
            panic!("{P_FLAGSHIP}: post-thaw meta {}: {error:#}", path.display())
        });
        assert_eq!(
            &after, before,
            "{P_FLAGSHIP}: frame {frame} changed after late zombie thaw"
        );
        check_png(&path, 128, 128, P_FLAGSHIP);
    }
    assert_provenance_matches_files(&job, &out_dir, &frames, P_FLAGSHIP);
    assert_no_render_children(&cluster.workers[0], Duration::from_secs(15), P_FLAGSHIP);

    let followup = cluster.home.sb.path("flagship-followup.png");
    let out = cluster
        .home
        .sb
        .ba_json(
            SESSION,
            "render.frame",
            &json!({
                "path": path_str(&followup),
                "frame": 0,
                "width": 64u32,
                "height": 48u32,
                "samples": 1u32,
                "engine": "CYCLES",
                "device": "CPU",
                "worker": wid0,
                "attach": "none"
            }),
        )
        .unwrap_or_else(|error| panic!("{P_FLAGSHIP}: follow-up render.frame: {error:#}"));
    let result = ok_json(&out, P_FLAGSHIP);
    assert_eq!(
        result["width"].as_u64(),
        Some(64),
        "{P_FLAGSHIP}: follow-up result: {result}"
    );
    check_png(&followup, 64, 48, P_FLAGSHIP);
    wait_worker_clean_idle(&cluster.home, &wid0, P_FLAGSHIP);
}

/// P-BB-26-02-4: the victim is thawed while a slow replacement render of one
/// of its reassigned frames is still in flight (concurrent duplicate
/// execution). The sequence must complete with valid parity PNGs, no temp or
/// duplicate commits, a rejected stale upload, and both workers idle.
#[test]
fn p_bb_26_02_sigstop_thaw_while_replacement_in_flight() {
    let Some(real) = require_cycles(P_RACE) else {
        return;
    };
    require_blood(P_RACE);
    let _slow = SlowCyclesRuntime::new(&real, 0.0, "p02-race")
        .unwrap_or_else(|error| panic!("{P_RACE}: slow cycles runtime: {error:#}"));
    let cluster = FarmCluster::with_config(
        "t26-p02-race",
        2,
        json!({"loopback": true, "device": "CPU"}),
        Some(_slow.bins.clone()),
    )
    .unwrap_or_else(|error| panic!("{P_RACE}: cluster: {error:#}"));
    cluster
        .pair_all(SESSION, Duration::from_secs(90))
        .unwrap_or_else(|error| panic!("{P_RACE}: pair: {error:#}\n{}", cluster.home.dump_logs()));
    install_scene(&cluster.home.sb, SESSION, P_RACE, SCENE_SCRIPT);
    let wid0 = cluster.worker_ids[0].clone();
    let wid1 = cluster.worker_ids[1].clone();
    set_node_cycles_delay(&cluster.workers[0].sb, 0.8);
    set_node_cycles_delay(&cluster.workers[1].sb, 0.3);
    set_node_cycles_delay(&cluster.home.sb, 0.3);
    let frames = [0i32, 1, 2, 3];
    let out_dir = cluster.home.sb.path("race-out");
    let job_id = submit_bg_sequence(
        &cluster.home.sb,
        SESSION,
        json!({
            "out_dir": path_str(&out_dir),
            "frames": frames,
            "width": 128u32,
            "height": 128u32,
            "samples": 1u32,
            "engine": "CYCLES",
            "device": "CPU",
            "job_name": "race"
        }),
        P_RACE,
    );
    let frozen_frames = wait_until_some(
        Duration::from_secs(20),
        Duration::from_millis(25),
        "race worker lease",
        || {
            let status = cluster.home.status().ok()?;
            let worker = farm_worker(&status, &wid0)?;
            if worker["state"] != json!("rendering") {
                return None;
            }
            let leased = leased_frames(worker);
            if leased.is_empty() {
                return None;
            }
            let job = farm_job(&status, &job_id)?;
            (job["stage"] == json!("render")).then_some(leased)
        },
    )
    .unwrap_or_else(|error| panic!("{P_RACE}: {error:#}\n{}", cluster.home.dump_logs()));

    let (mut guard, broker_pid) = freeze_worker_broker(&cluster.workers[0], P_RACE);
    set_node_cycles_delay(&cluster.workers[1].sb, 2.5);
    set_node_cycles_delay(&cluster.home.sb, 2.5);
    set_node_cycles_delay(&cluster.workers[0].sb, 0.0);

    wait_until_some(
        Duration::from_secs(140),
        Duration::from_millis(40),
        "race grace expiry with replacement in flight",
        || {
            let status = cluster.home.status().ok()?;
            let worker0 = farm_worker(&status, &wid0)?;
            if worker0["state"] != json!("offline") {
                return None;
            }
            let job = farm_job(&status, &job_id)?;
            if job["stage"] != json!("render") {
                return None;
            }
            let rows = status.pointer("/farm/workers").and_then(Value::as_array)?;
            let replacement_active = rows.iter().any(|row| {
                row.get("id").and_then(Value::as_str) != Some(wid0.as_str())
                    && leased_intersects(row, &frozen_frames)
            });
            if !replacement_active {
                return None;
            }
            let pending = frozen_frames.iter().any(|frame| {
                !frame_path(&out_dir, i32::try_from(*frame).expect("frame fits i32")).exists()
            });
            pending.then_some(())
        },
    )
    .unwrap_or_else(|error| panic!("{P_RACE}: {error:#}\n{}", cluster.home.dump_logs()));

    guard.thaw_all();
    wait_until(
        Duration::from_secs(10),
        Duration::from_millis(25),
        "race broker thawed",
        || !is_pid_stopped(broker_pid),
    )
    .unwrap_or_else(|error| panic!("{P_RACE}: {error:#}"));
    set_node_cycles_delay(&cluster.workers[1].sb, 0.0);
    set_node_cycles_delay(&cluster.home.sb, 0.0);

    let job = wait_job_by_id(&cluster, &job_id, &frames, Duration::from_secs(120), P_RACE);
    assert!(
        job["retries"].as_u64().unwrap_or(0) >= 1,
        "{P_RACE}: evicted leases must be retried: {job}"
    );
    wait_until(
        Duration::from_secs(30),
        Duration::from_millis(100),
        "race stale rejection recorded",
        || {
            stale_total(&cluster.home).is_some_and(|count| count >= 1)
                || job["stale_rejections"].as_u64().is_some_and(|count| count >= 1)
                || worker_stale_snapshot(&cluster.workers[0]).is_some_and(|count| count >= 1)
        },
    )
    .unwrap_or_else(|error| panic!("{P_RACE}: {error:#}\n{}", cluster.home.dump_logs()));
    wait_worker_clean_idle(&cluster.home, &wid0, P_RACE);
    wait_worker_clean_idle(&cluster.home, &wid1, P_RACE);
    let oracle = local_oracle_sequence(P_RACE, &frames, 128, 128, 1);
    assert_sequence_matches_local(&out_dir, oracle.path(), &frames, 128, 128, P_RACE);
    assert_provenance_matches_files(&job, &out_dir, &frames, P_RACE);
    assert_no_render_children(&cluster.workers[0], Duration::from_secs(15), P_RACE);
    assert_no_render_children(&cluster.workers[1], Duration::from_secs(15), P_RACE);
}

/// P-BB-26-02-5: freezing only the render child (broker alive) across the
/// lease window must keep the worker connected, rendering and renewing its
/// lease; thawing the child completes all 3 frames cleanly with no orphans.
/// A permanently frozen child has no stall timer because lease renewal stays
/// alive, so this test encodes the brief-stall integrity bound.
#[test]
fn p_bb_26_02_sigstop_render_child_only_thaw_completes() {
    let Some(real) = require_cycles(P_CHILD) else {
        return;
    };
    require_blood(P_CHILD);
    let _slow = SlowCyclesRuntime::new(&real, 0.0, "p02-child")
        .unwrap_or_else(|error| panic!("{P_CHILD}: slow cycles runtime: {error:#}"));
    let cluster = FarmCluster::with_config(
        "t26-p02-child",
        1,
        json!({"loopback": true, "device": "CPU"}),
        Some(_slow.bins.clone()),
    )
    .unwrap_or_else(|error| panic!("{P_CHILD}: cluster: {error:#}"));
    cluster
        .pair_all(SESSION, Duration::from_secs(90))
        .unwrap_or_else(|error| panic!("{P_CHILD}: pair: {error:#}\n{}", cluster.home.dump_logs()));
    install_scene(&cluster.home.sb, SESSION, P_CHILD, SCENE_SCRIPT);
    let wid0 = cluster.worker_ids[0].clone();
    set_node_cycles_delay(&cluster.workers[0].sb, 1.2);
    let frames = [0i32, 1, 2];
    let out_dir = cluster.home.sb.path("child-out");
    let job_id = submit_bg_sequence(
        &cluster.home.sb,
        SESSION,
        json!({
            "out_dir": path_str(&out_dir),
            "frames": frames,
            "width": 192u32,
            "height": 144u32,
            "samples": 16u32,
            "engine": "CYCLES",
            "device": "CPU",
            "worker": wid0,
            "job_name": "child-freeze"
        }),
        P_CHILD,
    );
    let target = wait_until_some(
        Duration::from_secs(20),
        Duration::from_millis(25),
        "child freeze worker lease",
        || {
            let status = cluster.home.status().ok()?;
            let worker = farm_worker(&status, &wid0)?;
            if worker["state"] != json!("rendering") {
                return None;
            }
            leased_frames(worker).first().copied()
        },
    )
    .unwrap_or_else(|error| panic!("{P_CHILD}: {error:#}\n{}", cluster.home.dump_logs()));
    let broker_pid = sole_worker_broker_pid(&cluster.workers[0], P_CHILD);
    let child_pid = wait_until_some(
        Duration::from_secs(20),
        Duration::from_millis(20),
        "render child spawned",
        || render_child_pids(&cluster.workers[0]).into_iter().next(),
    )
    .unwrap_or_else(|error| panic!("{P_CHILD}: {error:#}\n{}", cluster.home.dump_logs()));

    let mut child_guard = StoppedGuard::new(true);
    child_guard
        .stop(&cluster.workers[0].sb, child_pid)
        .unwrap_or_else(|error| panic!("{P_CHILD}: freeze render child {child_pid}: {error:#}"));
    wait_pid_stopped(child_pid, Duration::from_secs(10), P_CHILD);

    let stop_at = Instant::now();
    wait_until(
        Duration::from_secs(25),
        Duration::from_millis(100),
        "child freeze hold beyond lease ttl",
        || {
            let status = cluster
                .home
                .status()
                .unwrap_or_else(|error| panic!("{P_CHILD}: home status: {error:#}"));
            let worker = farm_worker(&status, &wid0)
                .unwrap_or_else(|| panic!("{P_CHILD}: worker row missing: {status}"));
            assert_eq!(
                worker.get("state").and_then(Value::as_str),
                Some("rendering"),
                "{P_CHILD}: child-only freeze must keep worker rendering: {worker}"
            );
            assert_eq!(
                worker
                    .get("grace_remaining_s")
                    .and_then(Value::as_u64)
                    .unwrap_or(u64::MAX),
                0,
                "{P_CHILD}: child-only freeze must not arm grace: {worker}"
            );
            let leased = leased_frames(worker);
            assert!(
                leased.contains(&target),
                "{P_CHILD}: lease {target} lost during child freeze: {worker}"
            );
            let job = farm_job(&status, &job_id)
                .unwrap_or_else(|| panic!("{P_CHILD}: job row missing: {status}"));
            assert_eq!(
                job.get("stage").and_then(Value::as_str),
                Some("render"),
                "{P_CHILD}: job finished while child was frozen: {job}"
            );
            assert!(
                job.get("verified").and_then(Value::as_u64).unwrap_or(0) < 3,
                "{P_CHILD}: verified advanced while child was frozen: {job}"
            );
            assert_eq!(
                job.get("retries").and_then(Value::as_u64).unwrap_or(u64::MAX),
                0,
                "{P_CHILD}: child freeze caused retries: {job}"
            );
            assert_eq!(
                job.get("stale_rejections").and_then(Value::as_u64).unwrap_or(u64::MAX),
                0,
                "{P_CHILD}: child freeze caused stale rejections: {job}"
            );
            let broker_state = pid_stat(broker_pid);
            assert!(
                !broker_state.is_empty()
                    && !broker_state.starts_with('Z')
                    && !broker_state.starts_with('X'),
                "{P_CHILD}: broker pid {broker_pid} exited during child freeze (stat={broker_state:?})"
            );
            stop_at.elapsed() >= Duration::from_secs(17)
        },
    )
    .unwrap_or_else(|error| panic!("{P_CHILD}: {error:#}\n{}", cluster.home.dump_logs()));

    child_guard.thaw_all();
    wait_until(
        Duration::from_secs(10),
        Duration::from_millis(25),
        "render child thawed",
        || !is_pid_stopped(child_pid),
    )
    .unwrap_or_else(|error| panic!("{P_CHILD}: {error:#}"));
    set_node_cycles_delay(&cluster.workers[0].sb, 0.0);

    let job = wait_job_by_id(&cluster, &job_id, &frames, Duration::from_secs(90), P_CHILD);
    assert_eq!(
        job["retries"].as_u64().unwrap_or(u64::MAX),
        0,
        "{P_CHILD}: retries after child thaw: {job}"
    );
    assert_eq!(
        job["stale_rejections"].as_u64().unwrap_or(u64::MAX),
        0,
        "{P_CHILD}: stale after child thaw: {job}"
    );
    assert!(
        stale_total(&cluster.home).is_none_or(|n| n == 0),
        "{P_CHILD}: top-level stale after child thaw"
    );
    assert_eq!(
        job["home_frames"].as_u64().unwrap_or(u64::MAX),
        0,
        "{P_CHILD}: pinned job ran on home: {job}"
    );
    assert_eq!(
        lane_verified(&job, &wid0),
        3,
        "{P_CHILD}: pinned lane verified: {job}"
    );
    wait_worker_clean_idle(&cluster.home, &wid0, P_CHILD);
    assert_valid_sequence(&out_dir, &frames, 192, 144, P_CHILD);
    assert_no_render_children(&cluster.workers[0], Duration::from_secs(15), P_CHILD);
    wait_until(
        Duration::from_secs(10),
        Duration::from_millis(25),
        "frozen child exited",
        || {
            let state = pid_stat(child_pid);
            state.is_empty() || state.starts_with('Z') || state.starts_with('X')
        },
    )
    .unwrap_or_else(|error| panic!("{P_CHILD}: {error:#} (stat={:?})", pid_stat(child_pid)));
}
