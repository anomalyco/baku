//! T26 Chaos Monkey (p05): seeded multi-fault farm properties, shared-CAS
//! corruption with fresh-worker repair, compound output-dir/orphan invariants,
//! and seeded cloud-provider fault sequences over loopback mocks.

use crate::farm_deep_common::cloud_mock::*;
use crate::farm_deep_common::*;
use ba_tear_bb::locks::{is_flock_held, pids_with_runtime_env, process_alive};
use ba_tear_bb::mock_http::{HttpAction, HttpResponse};
use ba_tear_bb::oracles::{ImageStats, file_sha256, image_diff, read_image};
use ba_tear_bb::{
    CmdOut, FarmCluster, FarmNode, Sandbox, bb_property, require_blood, require_cloud_mock,
    require_cycles, wait_until, wait_until_some,
};
use serde_json::{Value, json};
use std::collections::BTreeSet;
use std::fs::{self, File};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};
use tear_pbt::prelude::*;

const WIDTH: u32 = 128;
const HEIGHT: u32 = 128;
const FRAMES: [i32; 4] = [0, 1, 2, 3];
const CLOUD_GPU: &str = "NVIDIA GeForce RTX 5090";

const SCENE_BLOOD: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    s.render_engine("CYCLES")?
    s.frame_range(0i32, 8i32)?
    s.sky(0.08, 0.12, 0.18)?
    let mat = s.material("Mat", baku.pbr(0.85, 0.2, 0.18, 0.05, 0.45))?
    let b = s.box("Cube", 1.2, 1.2, 1.2)?.at(0.0, 0.0, 0.6)?.mat(mat)?
    let _ = b.key_loc(0u32, -1.3, 0.0, 0.6)?
    let _ = b.key_loc(8u32, 1.3, 0.0, 0.6)?
    let _ = s.light(baku.point(600.0, 0.15).at(2.0, -2.5, 3.0))?
    s.shot(baku.Shot {
        frame: 0u32,
        name: "Cam",
        camera: baku.camera(42.0).at(0.0, -4.8, 1.8).look_at(0.0, 0.0, 0.6),
    })?
}
"#;

const CLOUD_SCENE_BLOOD: &str = r#"use baku;
pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    s.render_engine("CYCLES")?
    s.frame_range(1i32, 2i32)?
    s.sky(0.08, 0.12, 0.18)?
    let mat = s.material("Mat", baku.pbr(0.8, 0.25, 0.2, 0.1, 0.4))?
    let _ = s.box("Cube", 1.2, 1.2, 1.2)?.at(0.0, 0.0, 0.6)?.mat(mat)?
    let _ = s.light(baku.point(500.0, 0.1).at(2.0, -2.0, 3.0))?
    s.shot(baku.Shot {
        frame: 1u32,
        name: "Cam",
        camera: baku.camera(42.0).at(0.0, -4.5, 1.8).look_at(0.0, 0.0, 0.6),
    })?
}
"#;

fn sequence_params(out_dir: &Path, frames: &[i32], worker: Option<&str>) -> Value {
    let mut params = json!({
        "out_dir": path_str(out_dir),
        "frames": frames,
        "width": WIDTH,
        "height": HEIGHT,
        "samples": 1u32,
        "engine": "CYCLES",
        "device": "CPU",
    });
    if let Some(id) = worker {
        params["worker"] = json!(id);
    }
    params
}

fn run_sequence(sb: &Sandbox, session: &str, params: Value, prop: &str) -> Value {
    let out = sb
        .ba_json(session, "render.sequence", &params)
        .unwrap_or_else(|e| panic!("{prop}: spawn render.sequence: {e:#}"));
    ok_json(&out, prop)
}

fn read_frames(dir: &Path, frames: &[i32], prop: &str) -> Vec<ImageStats> {
    assert_files(dir, &frame_names(frames, "png"), prop);
    let mut hashes = BTreeSet::new();
    let mut stats = Vec::with_capacity(frames.len());
    for &frame in frames {
        let path = dir.join(format!("frame_{frame:04}.png"));
        stats.push(check_png(&path, WIDTH, HEIGHT, prop));
        hashes.insert(
            file_sha256(&path).unwrap_or_else(|e| panic!("{prop}: hash frame {frame}: {e:#}")),
        );
    }
    assert_eq!(
        hashes.len(),
        frames.len(),
        "{prop}: rendered frames must be distinct"
    );
    stats
}

fn check_output_frames(dir: &Path, frames: &[i32], expected: &[ImageStats], prop: &str) {
    assert_eq!(expected.len(), frames.len(), "{prop}: oracle frame count");
    let got = read_frames(dir, frames, prop);
    for ((frame, observed), want) in frames.iter().zip(&got).zip(expected) {
        let diff = image_diff(observed, want)
            .unwrap_or_else(|e| panic!("{prop}: frame {frame} image diff: {e:#}"));
        assert!(
            diff.mae <= 1.0,
            "{prop}: frame {frame} diverged from oracle (mae={}, max_err={}, changed_frac={})",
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

fn local_oracle(label: &str, session: &str, frames: &[i32]) -> Vec<ImageStats> {
    let sb = Sandbox::new(label).unwrap_or_else(|e| panic!("{label}: oracle sandbox: {e:#}"));
    let scene = sb
        .run_blood(session, SCENE_BLOOD, &["--no-qa"])
        .unwrap_or_else(|e| panic!("{label}: local scene: {e:#}"));
    scene.assert_ok(label);
    let dir = sb.path("local-out");
    let result = run_sequence(&sb, session, sequence_params(&dir, frames, None), label);
    assert_eq!(
        result["frames_rendered"].as_u64(),
        Some(frames.len() as u64),
        "{label}: local oracle result {result}"
    );
    read_frames(&dir, frames, label)
}

fn corrupt_shared_chunk(path: &Path, original: &[u8], mode: u8, prop: &str) {
    match mode {
        0 => {
            let mut bytes = original.to_vec();
            if bytes.is_empty() {
                bytes.push(1);
            } else {
                let mid = bytes.len() / 2;
                bytes[mid] ^= 0xff;
            }
            fs::write(path, &bytes)
                .unwrap_or_else(|e| panic!("{prop}: write flipped chunk {}: {e}", path.display()));
        }
        1 => {
            fs::write(path, b"")
                .unwrap_or_else(|e| panic!("{prop}: truncate chunk {}: {e}", path.display()));
        }
        2 => {
            let half = original.len() / 2;
            fs::write(path, &original[..half])
                .unwrap_or_else(|e| panic!("{prop}: halve chunk {}: {e}", path.display()));
        }
        3 => {
            let mut bytes = original.to_vec();
            bytes.extend_from_slice(b"tamper");
            fs::write(path, &bytes)
                .unwrap_or_else(|e| panic!("{prop}: append chunk {}: {e}", path.display()));
        }
        _ => {
            fs::remove_file(path)
                .unwrap_or_else(|e| panic!("{prop}: delete chunk {}: {e}", path.display()));
        }
    }
}

fn set_cluster_delay(cluster: &FarmCluster, secs: f64) {
    set_node_cycles_delay(&cluster.home.sb, secs);
    for worker in &cluster.workers {
        set_node_cycles_delay(&worker.sb, secs);
    }
}

fn wait_worker_available(home: &FarmNode, wid: &str, timeout: Duration, prop: &str) {
    wait_worker_state(
        home,
        wid,
        timeout,
        &format!("worker {wid} available"),
        prop,
        |row| row.is_some_and(|w| matches!(w["state"].as_str(), Some("idle" | "yielded"))),
    );
}

fn wait_workers_settled(cluster: &FarmCluster, allow_yielded: bool, prop: &str) {
    let ids = cluster.worker_ids.clone();
    cluster
        .home
        .wait_status(BOOT_WAIT, "all farm workers settled", |st| {
            let Some(workers) = st.pointer("/farm/workers").and_then(Value::as_array) else {
                return false;
            };
            ids.iter().all(|wid| {
                workers.iter().any(|row| {
                    if row.get("id").and_then(Value::as_str) != Some(wid.as_str()) {
                        return false;
                    }
                    let state = row.get("state").and_then(Value::as_str);
                    matches!(state, Some("idle"))
                        || (allow_yielded && matches!(state, Some("yielded")))
                })
            })
        })
        .unwrap_or_else(|e| panic!("{prop}: {e:#}\n{}", cluster.home.dump_logs()));
}

// ---------------------------------------------------------------------------
// P-BB-26-05: seeded multi-fault sequence over a real farm cluster
// ---------------------------------------------------------------------------

#[derive(Clone, Copy)]
enum ChaosOp {
    KillAndResumeWorker,
    BriefPauseResumeWorker,
    ToggleForeground,
    CorruptSharedCas,
    SpawnExtraWorker,
    CancelAndResubmit,
    RestartHome,
}

impl ChaosOp {
    fn from_code(code: u8) -> Self {
        match code % 7 {
            0 => Self::KillAndResumeWorker,
            1 => Self::BriefPauseResumeWorker,
            2 => Self::ToggleForeground,
            3 => Self::CorruptSharedCas,
            4 => Self::SpawnExtraWorker,
            5 => Self::CancelAndResubmit,
            _ => Self::RestartHome,
        }
    }
}

fn execute_chaos_op(
    cluster: &mut FarmCluster,
    shared: &Path,
    op: ChaosOp,
    step: usize,
    foreground: &mut Option<(usize, File)>,
    stopped: &mut StoppedGuard,
    prop: &str,
) {
    match op {
        ChaosOp::KillAndResumeWorker => {
            let idx = step % cluster.workers.len();
            let worker_id = cluster.worker_ids[idx].clone();
            let worker = &cluster.workers[idx];
            let killed = kill_broker_hard(worker, prop);
            assert!(!killed.is_empty(), "{prop}: expected a worker broker pid");
            let pid = worker
                .resume_worker(&[])
                .unwrap_or_else(|e| panic!("{prop}: resume worker {idx}: {e:#}"));
            assert!(process_alive(pid), "{prop}: resumed worker pid not alive");
            wait_lock_held(
                &farm_path(&worker.sb, "broker.lock"),
                Duration::from_secs(15),
                prop,
            );
            wait_worker_available(&cluster.home, &worker_id, BOOT_WAIT, prop);
        }
        ChaosOp::BriefPauseResumeWorker => {
            let idx = step % cluster.workers.len();
            let worker = &cluster.workers[idx];
            let pids = verified_broker_pids(worker, "--farm-worker");
            assert!(
                !pids.is_empty(),
                "{prop}: no verified worker broker pid for w{idx}"
            );
            for &pid in &pids {
                stopped
                    .stop(&worker.sb, pid)
                    .unwrap_or_else(|e| panic!("{prop}: stop worker pid {pid}: {e:#}"));
                wait_pid_stopped(pid, Duration::from_secs(5), prop);
            }
            let until = Instant::now() + Duration::from_millis(650);
            wait_until(
                Duration::from_secs(3),
                Duration::from_millis(25),
                "brief pause elapsed",
                || Instant::now() >= until,
            )
            .unwrap_or_else(|e| panic!("{prop}: {e:#}"));
            stopped.thaw_all();
            for &pid in &pids {
                wait_until(
                    Duration::from_secs(5),
                    Duration::from_millis(20),
                    "worker pid resumed",
                    || !is_pid_stopped(pid),
                )
                .unwrap_or_else(|e| panic!("{prop}: {e:#}"));
            }
            wait_worker_available(&cluster.home, &cluster.worker_ids[idx], BOOT_WAIT, prop);
        }
        ChaosOp::ToggleForeground => {
            if let Some((idx, lock)) = foreground.take() {
                let path = farm_path(&cluster.workers[idx].sb, "foreground");
                drop(lock);
                assert!(
                    !is_flock_held(&path),
                    "{prop}: foreground lock still held after release"
                );
                wait_worker_idle(&cluster.home, &cluster.worker_ids[idx], BOOT_WAIT, prop);
            } else {
                let idx = step % cluster.workers.len();
                let worker = &cluster.workers[idx];
                let lock = worker
                    .hold_foreground_lock()
                    .unwrap_or_else(|e| panic!("{prop}: hold foreground lock: {e:#}"));
                let path = farm_path(&worker.sb, "foreground");
                assert!(
                    is_flock_held(&path),
                    "{prop}: foreground lock not held after acquisition"
                );
                wait_worker_state(
                    &cluster.home,
                    &cluster.worker_ids[idx],
                    Duration::from_secs(15),
                    "worker yielded for local priority",
                    prop,
                    |row| {
                        row.is_some_and(|w| {
                            w["state"] == json!("yielded")
                                && w["reason"] == json!("local_priority")
                        })
                    },
                );
                *foreground = Some((idx, lock));
            }
        }
        ChaosOp::CorruptSharedCas => {
            let chunks: Vec<PathBuf> = walk_regular_files(shared)
                .into_iter()
                .filter(|path| {
                    path.file_name()
                        .and_then(|name| name.to_str())
                        .is_some_and(|name| name.ends_with(".chunk"))
                })
                .collect();
            if chunks.is_empty() {
                assert!(
                    check_shared_cas(shared).is_ok(),
                    "{prop}: shared CAS invalid with no chunks present"
                );
                return;
            }
            let target = &chunks[step % chunks.len()];
            let bytes = fs::read(target)
                .unwrap_or_else(|e| panic!("{prop}: read chunk {}: {e}", target.display()));
            let mode = ((step as u8) + 2) % 5;
            corrupt_shared_chunk(target, &bytes, mode, prop);
            if mode == 4 {
                assert!(!target.exists(), "{prop}: deleted shared chunk still exists");
            } else {
                assert!(
                    check_shared_cas(shared).is_err(),
                    "{prop}: corrupted shared chunk still passes validation"
                );
            }
        }
        ChaosOp::SpawnExtraWorker => {
            if cluster.workers.len() < 3 {
                let idx = cluster
                    .add_worker()
                    .unwrap_or_else(|e| panic!("{prop}: add extra worker: {e:#}"));
                cluster.workers[idx]
                    .sb
                    .extra_env
                    .push(("BAKU_SHARED_CACHE_DIR".to_owned(), path_str(shared)));
                cluster
                    .pair_worker("film", idx)
                    .unwrap_or_else(|e| panic!("{prop}: pair extra worker: {e:#}"));
                set_node_cycles_delay(&cluster.workers[idx].sb, 0.0);
                wait_worker_idle(&cluster.home, &cluster.worker_ids[idx], BOOT_WAIT, prop);
            } else {
                assert_eq!(cluster.workers.len(), 3, "{prop}: worker cap exceeded");
                let last = cluster.workers.len() - 1;
                wait_worker_available(
                    &cluster.home,
                    &cluster.worker_ids[last],
                    BOOT_WAIT,
                    prop,
                );
            }
        }
        ChaosOp::CancelAndResubmit => {
            let frames: Vec<i32> = (0..6).collect();
            static CANCEL_SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
            let cseq = CANCEL_SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            let out_dir = cluster.home.sb.path(format!("cancel-{cseq}-{step}"));
            set_cluster_delay(cluster, 0.6);
            let params = sequence_params(&out_dir, &frames, None);
            let job_id = submit_bg_sequence(&cluster.home.sb, "film", params, prop);
            wait_until_some(
                Duration::from_secs(20),
                Duration::from_millis(25),
                "cancel job leased a frame",
                || {
                    let status = cluster.home.status().ok()?;
                    let job = farm_job(&status, &job_id)?;
                    if job.get("stage").and_then(Value::as_str) != Some("render") {
                        return None;
                    }
                    let leased = status
                        .pointer("/farm/workers")
                        .and_then(Value::as_array)
                        .is_some_and(|rows| {
                            rows.iter().any(|row| {
                                row.get("leased")
                                    .and_then(Value::as_array)
                                    .is_some_and(|leased| !leased.is_empty())
                            })
                        });
                    let verified = job
                        .get("verified")
                        .and_then(Value::as_u64)
                        .unwrap_or(0)
                        >= 1;
                    (leased || verified).then_some(())
                },
            )
            .unwrap_or_else(|e| {
                panic!(
                    "{prop}: {e:#}\n{}",
                    cluster.home.dump_logs()
                )
            });
            let cancelled = cancel_job(&cluster.home.sb, "film", &job_id, prop);
            assert_eq!(
                cancelled["cancelled"].as_bool(),
                Some(true),
                "{prop}: cancel rejected while running: {cancelled}"
            );
            let terminal = wait_job(&cluster.home.sb, "film", &job_id, 30_000, prop);
            assert_eq!(
                terminal["state"].as_str(),
                Some("cancelled"),
                "{prop}: cancelled job terminal state: {terminal}"
            );
            assert_eq!(
                terminal["error"]["code"].as_str(),
                Some("JOB_CANCELLED"),
                "{prop}: cancelled job error: {terminal}"
            );
            wait_farm_job(
                &cluster.home,
                Duration::from_secs(15),
                "cancelled farm job stage",
                prop,
                |job| job["job"] == json!(job_id) && job["stage"] == json!("cancelled"),
            );
            set_cluster_delay(cluster, 0.0);
            wait_workers_settled(cluster, true, prop);
            // Wait until at least one worker is idle (not merely yielded) or pin
            // to an idle worker so the retry exercises farm resume rather than
            // the local-fallback sidecar bug pinned in
            // p_bb_26_05_local_fallback_retry_clears_resume_sidecar.
            let idle_wid = cluster.home.status().ok().and_then(|st| {
                cluster.worker_ids.iter().find(|wid| {
                    farm_worker(&st, wid).is_some_and(|w| w["state"] == json!("idle"))
                }).cloned()
            });
            let resumed = run_sequence(
                &cluster.home.sb,
                "film",
                sequence_params(&out_dir, &frames, idle_wid.as_deref()),
                prop,
            );
            assert_eq!(
                resumed["frames_rendered"].as_u64(),
                Some(frames.len() as u64),
                "{prop}: resubmitted sequence result {resumed}"
            );
            assert_files(&out_dir, &frame_names(&frames, "png"), prop);
            let mut hashes = BTreeSet::new();
            for &frame in &frames {
                let path = out_dir.join(format!("frame_{frame:04}.png"));
                check_png(&path, WIDTH, HEIGHT, prop);
                hashes.insert(
                    file_sha256(&path)
                        .unwrap_or_else(|e| panic!("{prop}: hash frame {frame}: {e:#}")),
                );
            }
            assert_eq!(
                hashes.len(),
                frames.len(),
                "{prop}: resubmitted frames must be distinct"
            );
            wait_workers_settled(cluster, true, prop);
        }
        ChaosOp::RestartHome => {
            let killed = kill_broker_hard(&cluster.home, prop);
            assert!(!killed.is_empty(), "{prop}: expected a home broker pid");
            let pid = cluster
                .home
                .resume_home(&[])
                .unwrap_or_else(|e| panic!("{prop}: resume home: {e:#}"));
            assert!(process_alive(pid), "{prop}: resumed home pid not alive");
            wait_lock_held(
                &farm_path(&cluster.home.sb, "broker.lock"),
                Duration::from_secs(15),
                prop,
            );
            wait_workers_settled(cluster, true, prop);
        }
    }
}

fn quiesce_farm(
    cluster: &mut FarmCluster,
    foreground: &mut Option<(usize, File)>,
    stopped: &mut StoppedGuard,
    prop: &str,
) {
    stopped.thaw_all();
    if let Some((idx, lock)) = foreground.take() {
        let path = farm_path(&cluster.workers[idx].sb, "foreground");
        drop(lock);
        assert!(
            !is_flock_held(&path),
            "{prop}: foreground lock survived quiesce"
        );
    }
    if cluster.home.broker_pids().is_empty() {
        let pid = cluster
            .home
            .resume_home(&[])
            .unwrap_or_else(|e| panic!("{prop}: quiesce resume home: {e:#}"));
        assert!(process_alive(pid), "{prop}: quiesce home pid not alive");
    }
    wait_lock_held(
        &farm_path(&cluster.home.sb, "broker.lock"),
        Duration::from_secs(15),
        prop,
    );
    for (idx, node) in cluster.workers.iter().enumerate().skip(1) {
        if node.broker_pids().is_empty() {
            node.resume_worker(&[])
                .unwrap_or_else(|e| panic!("{prop}: quiesce resume worker {idx}: {e:#}"));
        }
    }
    set_cluster_delay(cluster, 0.0);
    restart_worker(cluster, 0, true, prop);
    wait_workers_settled(cluster, false, prop);
}

#[test]
fn p_bb_26_05_pbt_seeded_farm_multi_fault_sequence() {
    let prop = "P-BB-26-05";
    let Some(real) = require_cycles(prop) else {
        return;
    };
    require_blood(prop);
    let slow = SlowCyclesRuntime::new(&real, 0.0, "w25-multi").expect("slow cycles runtime");
    let shared_tmp = tempfile::Builder::new()
        .prefix("t26-w25-multi-cas-")
        .tempdir()
        .expect("shared cas tempdir");
    let shared = make_shared_cas_dir(shared_tmp.path(), "cas").expect("make shared cas");
    let oracle = local_oracle("t26-w25-multi-oracle", "film", FRAMES.as_slice());
    let mut cluster = FarmCluster::with_config(
        "t26-w25-multi",
        2,
        json!({"loopback": true, "device": "CPU"}),
        Some(slow.bins.clone()),
    )
    .expect("create multi-fault cluster");
    cluster
        .home
        .sb
        .extra_env
        .push(("BAKU_SHARED_CACHE_DIR".to_owned(), path_str(&shared)));
    for worker in &mut cluster.workers {
        worker
            .sb
            .extra_env
            .push(("BAKU_SHARED_CACHE_DIR".to_owned(), path_str(&shared)));
    }
    cluster
        .pair_all("film", Duration::from_secs(90))
        .unwrap_or_else(|e| panic!("{prop}: pair cluster: {e:#}\n{}", cluster.home.dump_logs()));
    install_scene(&cluster.home.sb, "film", prop, SCENE_BLOOD);
    let wid0 = cluster.worker_ids[0].clone();
    let base_dir = cluster.home.sb.path("baseline");
    let baseline = run_sequence(
        &cluster.home.sb,
        "film",
        sequence_params(&base_dir, FRAMES.as_slice(), Some(&wid0)),
        prop,
    );
    assert_eq!(
        baseline["frames_rendered"].as_u64(),
        Some(FRAMES.len() as u64),
        "{prop}: baseline result {baseline}"
    );
    check_output_frames(&base_dir, FRAMES.as_slice(), &oracle, prop);
    let baseline_cas = wait_shared_settled(&shared, prop);
    assert!(
        !baseline_cas.is_empty(),
        "{prop}: shared CAS never populated"
    );
    wait_worker_idle(&cluster.home, &wid0, Duration::from_secs(20), prop);

    let mut trial = 0u32;
    bb_property(
        prop,
        3,
        gens::vec(gens::u8_range(0..=6), 2..=4),
        |_cx, raw_ops: Vec<u8>| {
            let ops: Vec<ChaosOp> = raw_ops.iter().map(|code| ChaosOp::from_code(*code)).collect();
            let mut foreground: Option<(usize, File)> = None;
            let mut stopped = StoppedGuard::new(false);
            for (step, op) in ops.iter().enumerate() {
                execute_chaos_op(
                    &mut cluster,
                    &shared,
                    *op,
                    step,
                    &mut foreground,
                    &mut stopped,
                    prop,
                );
            }
            quiesce_farm(&mut cluster, &mut foreground, &mut stopped, prop);

            let verify_dir = cluster.home.sb.path(format!("verify-{trial}"));
            trial += 1;
            let seen = farm_job_ids(&cluster.home);
            let result = run_sequence(
                &cluster.home.sb,
                "film",
                sequence_params(&verify_dir, FRAMES.as_slice(), Some(&wid0)),
                prop,
            );
            assert_eq!(
                result["frames_rendered"].as_u64(),
                Some(FRAMES.len() as u64),
                "{prop}: verification result {result}"
            );
            check_output_frames(&verify_dir, FRAMES.as_slice(), &oracle, prop);
            let job = wait_new_complete_job(
                &cluster.home,
                "film",
                &seen,
                Duration::from_secs(30),
                prop,
            );
            assert_eq!(
                job["total"].as_u64(),
                Some(FRAMES.len() as u64),
                "{prop}: verification job total {job}"
            );
            assert_eq!(
                job["verified"].as_u64(),
                Some(FRAMES.len() as u64),
                "{prop}: verification job verified {job}"
            );
            assert_eq!(
                job["home_frames"].as_u64(),
                Some(0),
                "{prop}: pinned verification rendered on home: {job}"
            );
            let repaired = wait_shared_settled(&shared, prop);
            for (hash, bytes) in &baseline_cas {
                assert_eq!(
                    repaired.get(hash),
                    Some(bytes),
                    "{prop}: shared CAS chunk {hash} not restored to baseline bytes"
                );
            }
            wait_workers_settled(&cluster, false, prop);
            for node in std::iter::once(&cluster.home).chain(cluster.workers.iter()) {
                assert_no_render_children(node, Duration::from_secs(10), prop);
            }
        },
    )
    .check();

    cluster.home.sb.stop_all();
    for worker in &cluster.workers {
        worker.sb.stop_all();
    }
    assert_no_sandbox_procs(&cluster.home.sb, Duration::from_secs(10), prop);
    let home_runtime = cluster.home.sb.runtime_dir.clone();
    assert!(
        pids_with_runtime_env(&home_runtime).is_empty(),
        "{prop}: leaked process for home runtime"
    );
    for worker in &cluster.workers {
        assert_no_sandbox_procs(&worker.sb, Duration::from_secs(10), prop);
        assert!(
            pids_with_runtime_env(&worker.sb.runtime_dir).is_empty(),
            "{prop}: leaked process for worker runtime"
        );
    }
}

// ---------------------------------------------------------------------------
// P-BB-26-05: shared-CAS corruption + kill/revoke + fresh worker repair
// ---------------------------------------------------------------------------

#[test]
fn p_bb_26_05_pbt_cas_corruption_plus_kill_fresh_worker_repair() {
    let prop = "P-BB-26-05";
    let Some(_real) = require_cycles(prop) else {
        return;
    };
    require_blood(prop);
    let shared_tmp = tempfile::Builder::new()
        .prefix("t26-w25-cas-")
        .tempdir()
        .expect("shared cas tempdir");
    let shared = make_shared_cas_dir(shared_tmp.path(), "cas").expect("make shared cas");
    let mut cluster = FarmCluster::new("t26-w25-cas", 1).expect("create cas cluster");
    cluster.workers[0]
        .sb
        .extra_env
        .push(("BAKU_SHARED_CACHE_DIR".to_owned(), path_str(&shared)));
    cluster
        .pair_all("film", Duration::from_secs(90))
        .unwrap_or_else(|e| panic!("{prop}: pair cas cluster: {e:#}"));
    install_scene(&cluster.home.sb, "film", prop, SCENE_BLOOD);
    let wid0 = cluster.worker_ids[0].clone();
    let base_dir = cluster.home.sb.path("baseline");
    let baseline = run_sequence(
        &cluster.home.sb,
        "film",
        sequence_params(&base_dir, FRAMES.as_slice(), Some(&wid0)),
        prop,
    );
    assert_eq_usize(&baseline, FRAMES.len(), prop, "baseline");
    let baseline_stats = read_frames(&base_dir, FRAMES.as_slice(), prop);
    let baseline_cas = wait_shared_settled(&shared, prop);
    assert!(!baseline_cas.is_empty(), "{prop}: shared CAS never populated");
    wait_worker_idle(&cluster.home, &wid0, Duration::from_secs(20), prop);

    let mut current_idx = 0usize;
    let mut iter = 0u32;
    bb_property(
        prop,
        3,
        gens::tuple((gens::u8_range(0..=4), gens::u32_range(0..=997))),
        |_cx, (mode, pick): (u8, u32)| {
            let old_idx = current_idx;
            let old_wid = cluster.worker_ids[old_idx].clone();
            let hash = baseline_cas
                .keys()
                .nth(pick as usize % baseline_cas.len())
                .expect("chunk hash")
                .clone();
            let bytes = baseline_cas.get(&hash).expect("chunk bytes").clone();
            let chunk_path = shared.join(&hash[..2]).join(format!("{hash}.chunk"));
            corrupt_shared_chunk(&chunk_path, &bytes, mode, prop);
            if mode == 4 {
                assert!(!chunk_path.exists(), "{prop}: deleted shared chunk exists");
            } else {
                assert!(
                    check_shared_cas(&shared).is_err(),
                    "{prop}: corrupted shared chunk validates"
                );
            }
            {
                let old_node = &cluster.workers[old_idx];
                let killed = kill_broker_hard(old_node, prop);
                assert!(!killed.is_empty(), "{prop}: expected old worker broker pid");
                old_node.sb.stop_all();
                assert_no_sandbox_procs(&old_node.sb, Duration::from_secs(10), prop);
            }
            let revoke = cluster
                .home
                .sb
                .ba(&["worker", "revoke", &old_wid])
                .unwrap_or_else(|e| panic!("{prop}: revoke old worker: {e:#}"));
            revoke.assert_ok(prop);
            cluster
                .home
                .wait_status(Duration::from_secs(15), "revoked worker removed", |st| {
                    farm_worker(st, &old_wid).is_none_or(|w| {
                        matches!(w["state"].as_str(), Some("offline" | "reconnecting"))
                    })
                })
                .unwrap_or_else(|e| panic!("{prop}: {e:#}\n{}", cluster.home.dump_logs()));
            let new_idx = cluster
                .add_worker()
                .unwrap_or_else(|e| panic!("{prop}: add fresh worker: {e:#}"));
            cluster.workers[new_idx]
                .sb
                .extra_env
                .push(("BAKU_SHARED_CACHE_DIR".to_owned(), path_str(&shared)));
            cluster
                .pair_worker("film", new_idx)
                .unwrap_or_else(|e| panic!("{prop}: pair fresh worker: {e:#}"));
            let new_wid = cluster.worker_ids[new_idx].clone();
            wait_worker_idle(&cluster.home, &new_wid, BOOT_WAIT, prop);
            current_idx = new_idx;

            let verify_dir = cluster.home.sb.path(format!("verify-{iter}"));
            iter += 1;
            let result = run_sequence(
                &cluster.home.sb,
                "film",
                sequence_params(&verify_dir, FRAMES.as_slice(), Some(&new_wid)),
                prop,
            );
            assert_eq!(
                result["frames_rendered"].as_u64(),
                Some(FRAMES.len() as u64),
                "{prop}: repair render result {result}"
            );
            check_output_frames(&verify_dir, FRAMES.as_slice(), &baseline_stats, prop);
            let repaired = wait_shared_settled(&shared, prop);
            for (hash, want) in &baseline_cas {
                assert_eq!(
                    repaired.get(hash),
                    Some(want),
                    "{prop}: fresh worker did not restore shared chunk {hash}"
                );
            }
            wait_worker_idle(&cluster.home, &new_wid, Duration::from_secs(20), prop);
            assert_no_render_children(
                &cluster.workers[new_idx],
                Duration::from_secs(10),
                prop,
            );
            assert_no_sandbox_procs(
                &cluster.workers[old_idx].sb,
                Duration::from_secs(10),
                prop,
            );
        },
    )
    .check();

    cluster.home.sb.stop_all();
    for worker in &cluster.workers {
        worker.sb.stop_all();
    }
    assert_no_sandbox_procs(&cluster.home.sb, Duration::from_secs(10), prop);
    for worker in &cluster.workers {
        assert_no_sandbox_procs(&worker.sb, Duration::from_secs(10), prop);
        assert!(
            pids_with_runtime_env(&worker.sb.runtime_dir).is_empty(),
            "{prop}: leaked process for worker runtime"
        );
    }
}

fn assert_eq_usize(value: &Value, want: usize, prop: &str, label: &str) {
    assert_eq!(
        value["frames_rendered"].as_u64(),
        Some(want as u64),
        "{prop}: {label} result {value}"
    );
}

// ---------------------------------------------------------------------------
// P-BB-26-05: compound chaos output-dir invariant and zero-orphan check
// ---------------------------------------------------------------------------

#[test]
fn p_bb_26_05_output_dir_invariant_and_zero_orphan_after_compound_chaos() {
    let prop = "P-BB-26-05";
    let Some(real) = require_cycles(prop) else {
        return;
    };
    require_blood(prop);
    let slow = SlowCyclesRuntime::new(&real, 0.0, "w25-compound").expect("slow runtime");
    let frames: Vec<i32> = (0..8).collect();
    let oracle = local_oracle("t26-w25-compound-oracle", "film", &frames);
    let cluster = FarmCluster::with_config(
        "t26-w25-compound",
        2,
        json!({"loopback": true, "device": "CPU"}),
        Some(slow.bins.clone()),
    )
    .expect("create compound cluster");
    cluster
        .pair_all("film", Duration::from_secs(90))
        .unwrap_or_else(|e| panic!("{prop}: pair cluster: {e:#}\n{}", cluster.home.dump_logs()));
    install_scene(&cluster.home.sb, "film", prop, SCENE_BLOOD);
    set_cluster_delay(&cluster, 0.6);
    let out_dir = cluster.home.sb.path("compound-out");
    let seen = farm_job_ids(&cluster.home);
    let job_id = submit_bg_sequence(
        &cluster.home.sb,
        "film",
        sequence_params(&out_dir, &frames, None),
        prop,
    );
    let w0id = cluster.worker_ids[0].clone();
    let w1id = cluster.worker_ids[1].clone();
    wait_until_some(
        Duration::from_secs(20),
        Duration::from_millis(25),
        "worker0 leased a frame",
        || {
            let status = cluster.home.status().ok()?;
            let worker = farm_worker(&status, &w0id)?;
            worker["leased"]
                .as_array()
                .is_some_and(|leased| !leased.is_empty())
                .then_some(())
        },
    )
    .unwrap_or_else(|e| panic!("{prop}: {e:#}\n{}", cluster.home.dump_logs()));
    let w0_pids = verified_broker_pids(&cluster.workers[0], "--farm-worker");
    assert!(!w0_pids.is_empty(), "{prop}: no verified W0 broker pid");
    let mut stopped = StoppedGuard::new(false);
    for &pid in &w0_pids {
        stopped
            .stop(&cluster.workers[0].sb, pid)
            .unwrap_or_else(|e| panic!("{prop}: stop W0 pid {pid}: {e:#}"));
        wait_pid_stopped(pid, Duration::from_secs(5), prop);
    }
    let until = Instant::now() + Duration::from_millis(200);
    wait_until(
        Duration::from_secs(2),
        Duration::from_millis(25),
        "frozen worker hold",
        || Instant::now() >= until,
    )
    .unwrap_or_else(|e| panic!("{prop}: {e:#}"));
    let cancelled = cancel_job(&cluster.home.sb, "film", &job_id, prop);
    assert_eq!(
        cancelled["cancelled"].as_bool(),
        Some(true),
        "{prop}: cancel with W0 frozen failed: {cancelled}"
    );
    let terminal = wait_job(&cluster.home.sb, "film", &job_id, 30_000, prop);
    assert_eq!(
        terminal["state"].as_str(),
        Some("cancelled"),
        "{prop}: terminal state {terminal}"
    );
    assert_eq!(
        terminal["error"]["code"].as_str(),
        Some("JOB_CANCELLED"),
        "{prop}: terminal error {terminal}"
    );
    let cancelled_job = wait_farm_job(
        &cluster.home,
        Duration::from_secs(15),
        "cancelled compound farm job",
        prop,
        |job| job["job"] == json!(job_id) && job["stage"] == json!("cancelled"),
    );
    assert!(
        cancelled_job["verified"].as_u64().unwrap_or(0) < frames.len() as u64,
        "{prop}: cancelled job completed all frames: {cancelled_job}"
    );
    stopped.thaw_all();
    for &pid in &w0_pids {
        wait_until(
            Duration::from_secs(5),
            Duration::from_millis(20),
            "W0 pid resumed",
            || !is_pid_stopped(pid),
        )
        .unwrap_or_else(|e| panic!("{prop}: {e:#}"));
    }
    wait_worker_idle(&cluster.home, &w0id, Duration::from_secs(30), prop);
    set_cluster_delay(&cluster, 0.0);
    let killed_w1 = kill_broker_hard(&cluster.workers[1], prop);
    assert!(!killed_w1.is_empty(), "{prop}: expected W1 broker pid");
    cluster.workers[1].sb.stop_all();
    let killed_home = kill_broker_hard(&cluster.home, prop);
    assert!(!killed_home.is_empty(), "{prop}: expected home broker pid");
    let home_pid = cluster
        .home
        .resume_home(&[])
        .unwrap_or_else(|e| panic!("{prop}: resume home: {e:#}"));
    assert!(process_alive(home_pid), "{prop}: resumed home pid not alive");
    wait_lock_held(
        &farm_path(&cluster.home.sb, "broker.lock"),
        Duration::from_secs(15),
        prop,
    );
    let w1_pid = cluster.workers[1]
        .resume_worker(&[])
        .unwrap_or_else(|e| panic!("{prop}: resume W1: {e:#}"));
    assert!(process_alive(w1_pid), "{prop}: resumed W1 pid not alive");
    wait_lock_held(
        &farm_path(&cluster.workers[1].sb, "broker.lock"),
        Duration::from_secs(15),
        prop,
    );
    wait_worker_idle(&cluster.home, &w0id, Duration::from_secs(45), prop);
    wait_worker_idle(&cluster.home, &w1id, Duration::from_secs(45), prop);
    let resumed = run_sequence(
        &cluster.home.sb,
        "film",
        sequence_params(&out_dir, &frames, None),
        prop,
    );
    assert_eq!(
        resumed["frames_rendered"].as_u64(),
        Some(frames.len() as u64),
        "{prop}: retry result {resumed}"
    );
    check_output_frames(&out_dir, &frames, &oracle, prop);
    let retry_job = wait_new_complete_job(
        &cluster.home,
        "film",
        &seen,
        Duration::from_secs(30),
        prop,
    );
    assert_eq!(
        retry_job["verified"], retry_job["total"],
        "{prop}: retry job not fully verified: {retry_job}"
    );
    assert!(
        retry_job["total"]
            .as_u64()
            .is_some_and(|total| (1..=frames.len() as u64).contains(&total)),
        "{prop}: retry job total out of range: {retry_job}"
    );
    wait_workers_settled(&cluster, false, prop);
    for node in std::iter::once(&cluster.home).chain(cluster.workers.iter()) {
        assert_no_render_children(node, Duration::from_secs(10), prop);
    }
    let dirs: Vec<PathBuf> = std::iter::once(&cluster.home)
        .chain(cluster.workers.iter())
        .map(|node| node.sb.runtime_dir.clone())
        .collect();
    cluster.home.sb.stop_all();
    for worker in &cluster.workers {
        worker.sb.stop_all();
    }
    for node in std::iter::once(&cluster.home).chain(cluster.workers.iter()) {
        assert_no_sandbox_procs(&node.sb, Duration::from_secs(10), prop);
    }
    for dir in &dirs {
        assert!(
            pids_with_runtime_env(dir).is_empty(),
            "{prop}: leaked process for runtime {}",
            dir.display()
        );
    }
    drop(cluster);
    for dir in &dirs {
        wait_until(
            Duration::from_secs(10),
            Duration::from_millis(50),
            "runtime dir has no surviving processes",
            || pids_with_runtime_env(dir).is_empty(),
        )
        .unwrap_or_else(|e| panic!("{prop}: {e:#} ({})", dir.display()));
    }
}

// ---------------------------------------------------------------------------
// P-BB-26-05 cloud-mock seeded fault sequence
// ---------------------------------------------------------------------------

#[derive(Clone, Copy)]
enum CloudOp {
    Up(u32),
    CloudRender,
    Stockout503,
    Http500,
    Rate429,
    DropCreateReply,
    KillLivePod,
    Reconcile,
    Down,
}

impl CloudOp {
    fn from_code(code: u8) -> Self {
        match code % 10 {
            0 => Self::Up(1),
            1 => Self::Up(2),
            2 => Self::CloudRender,
            3 => Self::Stockout503,
            4 => Self::Http500,
            5 => Self::Rate429,
            6 => Self::DropCreateReply,
            7 => Self::KillLivePod,
            8 => Self::Reconcile,
            _ => Self::Down,
        }
    }
}

fn accept_or_err(out: &CmdOut, prop: &str) -> Option<Value> {
    if out.success() {
        Some(ok_json(out, prop))
    } else {
        let _ = err_envelope(out, prop);
        None
    }
}

fn bytes_contain(haystack: &[u8], needle: &[u8]) -> bool {
    !needle.is_empty() && haystack.windows(needle.len()).any(|window| window == needle)
}

fn execute_cloud_op(
    sb: &Sandbox,
    mock: &CloudMock,
    op: CloudOp,
    label: &str,
    prop: &str,
) -> Option<CmdOut> {
    match op {
        CloudOp::Up(count) => {
            let out = farm_up(sb, "film", "lab", "rtx5090", count, "300s", &[]);
            if let Some(value) = accept_or_err(&out, prop) {
                assert_eq!(
                    value["provider"].as_str(),
                    Some("lab"),
                    "{prop}: {label}: farm up result {value}"
                );
                assert!(
                    value["created"].is_u64() && value["reused"].is_u64(),
                    "{prop}: {label}: farm up counts {value}"
                );
                assert!(
                    value["invites"]
                        .as_array()
                        .is_some_and(|invites| invites.len() <= 2),
                    "{prop}: {label}: farm up invites exceed cap: {value}"
                );
            }
            Some(out)
        }
        CloudOp::CloudRender => {
            let out_dir = sb.work_dir.join(format!("cloud-render-{label}"));
            let out_dir_s = out_dir.to_string_lossy().into_owned();
            let args = [
                "--session",
                "film",
                "render.sequence",
                "--provider",
                "lab",
                "--preset",
                "rtx5090",
                "--count",
                "1",
                "--cloud-only",
                "--width",
                "64",
                "--height",
                "36",
                "--frame_start",
                "1",
                "--frame_end",
                "2",
                "--samples",
                "1",
                "--out_dir",
                out_dir_s.as_str(),
            ];
            let out = sb
                .ba(&args)
                .unwrap_or_else(|e| panic!("{prop}: {label}: spawn cloud render: {e:#}"));
            if let Some(value) = accept_or_err(&out, prop) {
                assert_eq!(
                    value["frames_rendered"].as_u64(),
                    Some(2),
                    "{prop}: {label}: cloud render result {value}"
                );
                for frame in [1u32, 2u32] {
                    let path = out_dir.join(format!("frame_{frame:04}.png"));
                    let img = read_image(&path).unwrap_or_else(|e| {
                        panic!("{prop}: {label}: decode frame {frame}: {e:#}")
                    });
                    assert_eq!(
                        (img.width, img.height),
                        (64, 36),
                        "{prop}: {label}: frame {frame} dimensions"
                    );
                    assert!(
                        img.mean_luma > 0.0 && img.non_black_frac > 0.0,
                        "{prop}: {label}: frame {frame} is blank"
                    );
                }
            }
            Some(out)
        }
        CloudOp::Stockout503 => {
            mock.stockout_gpu(CLOUD_GPU, 503, "out of stock capacity");
            None
        }
        CloudOp::Http500 => {
            mock.lock().create_faults.push_back(CreateFault::BeforeCommit(
                HttpAction::Reply(HttpResponse::json(500, &json!({"detail": "internal error"}))),
            ));
            None
        }
        CloudOp::Rate429 => {
            mock.lock().create_faults.push_back(CreateFault::BeforeCommit(
                HttpAction::Reply(HttpResponse::json(429, &json!({"detail": "too many requests"}))),
            ));
            None
        }
        CloudOp::DropCreateReply => {
            mock.lock()
                .create_faults
                .push_back(CreateFault::CommitThen(HttpAction::DropConnection));
            None
        }
        CloudOp::KillLivePod => {
            let target = {
                let state = mock.lock();
                state
                    .machines
                    .iter()
                    .find(|machine| machine.exists && machine.pod.is_some())
                    .map(|machine| (machine.id.clone(), machine.pid))
            };
            if let Some((id, pid)) = target {
                assert!(
                    mock.kill_pod(&id, Some("EXITED")),
                    "{prop}: {label}: kill_pod could not find {id}"
                );
                if let Some(pid) = pid {
                    wait_until(
                        Duration::from_secs(5),
                        Duration::from_millis(20),
                        "killed pod process exited",
                        || !process_alive(pid),
                    )
                    .unwrap_or_else(|e| panic!("{prop}: {label}: {e:#}"));
                }
            }
            None
        }
        CloudOp::Reconcile => {
            let out = farm_reconcile(sb, "film", "lab");
            let _ = accept_or_err(&out, prop);
            Some(out)
        }
        CloudOp::Down => {
            let out = farm_down(sb, "film", "lab");
            let _ = accept_or_err(&out, prop);
            Some(out)
        }
    }
}

fn audit_cloud_step(
    step: &str,
    sb: &Sandbox,
    mock: &CloudMock,
    prop: &str,
    seen_spent: &mut u64,
    out: Option<&CmdOut>,
) {
    if let Some(out) = out {
        assert_redacted(out, prop);
    }
    assert!(
        mock.active_owned_pods() <= 2,
        "{prop}: {step}: owned pod count {} exceeds cap 2",
        mock.active_owned_pods()
    );
    assert_eq!(
        mock.foreign_pods_alive(),
        1,
        "{prop}: {step}: foreign pod state changed"
    );
    let provider_file = sb.config_home.join("baku/farm/providers/lab.json");
    if let Ok(raw) = fs::read(&provider_file) {
        assert!(
            !bytes_contain(&raw, KEY.as_bytes()),
            "{prop}: {step}: credential leaked into provider config"
        );
        assert!(
            !bytes_contain(&raw, b"bkt1_"),
            "{prop}: {step}: bootstrap token leaked into provider config"
        );
    }
    let path = ledger_path(sb, "lab");
    if path.exists() {
        let raw = fs::read(&path)
            .unwrap_or_else(|e| panic!("{prop}: {step}: read ledger {}: {e:#}", path.display()));
        assert!(
            !bytes_contain(&raw, KEY.as_bytes()),
            "{prop}: {step}: credential leaked into ledger"
        );
        assert!(
            !bytes_contain(&raw, b"bkt1_"),
            "{prop}: {step}: bootstrap token leaked into ledger"
        );
        let ledger = read_ledger(sb, "lab")
            .unwrap_or_else(|e| panic!("{prop}: {step}: ledger integrity: {e:#}"));
        let spent = ledger["spent_micro"]
            .as_u64()
            .unwrap_or_else(|| panic!("{prop}: {step}: ledger spent_micro missing: {ledger}"));
        assert!(
            spent >= *seen_spent,
            "{prop}: {step}: spent_micro regressed {spent} < {}",
            *seen_spent
        );
        *seen_spent = spent;
    }
}

fn finish_cloud_trial(sb: &Sandbox, mock: &CloudMock, prop: &str, seen_spent: &mut u64) {
    {
        let mut state = mock.lock();
        state.stockout.clear();
        state.quote_faults.clear();
        state.create_faults.clear();
        state.list_faults.clear();
        state.status_faults.clear();
        state.delete_faults.clear();
    }
    mock.publish_all_hidden();
    let down = farm_down(sb, "film", "lab");
    assert_redacted(&down, prop);
    let down_json = ok_json(&down, prop);
    assert_eq!(
        down_json["instances"],
        json!([]),
        "{prop}: down left instances: {down_json}"
    );
    let rec = farm_reconcile(sb, "film", "lab");
    assert_redacted(&rec, prop);
    let rec_json = ok_json(&rec, prop);
    assert_eq!(
        rec_json["instances"],
        json!([]),
        "{prop}: reconcile left instances: {rec_json}"
    );
    audit_cloud_step("cleanup", sb, mock, prop, seen_spent, None);
    assert_eq!(
        mock.active_owned_pods(),
        0,
        "{prop}: owned pods survived down+reconcile"
    );
    assert_eq!(
        mock.live_worker_pods(),
        0,
        "{prop}: live pod workers survived down+reconcile"
    );
    assert!(
        mock.all_recorded_pids_dead(),
        "{prop}: leaked pod process after down+reconcile"
    );
    assert!(no_use_locks(sb), "{prop}: leaked .use lock after down+reconcile");
    assert_eq!(
        mock.foreign_pods_alive(),
        1,
        "{prop}: foreign pod touched during cleanup"
    );
    mock.assert_clean(prop);
    let ledger = read_ledger(sb, "lab")
        .unwrap_or_else(|e| panic!("{prop}: final ledger: {e:#}"));
    assert_eq!(
        ledger["instances"],
        json!([]),
        "{prop}: final ledger instances: {ledger}"
    );
    assert!(
        ledger["spent_micro"]
            .as_u64()
            .is_some_and(|spent| spent >= *seen_spent),
        "{prop}: final ledger spent regressed: {ledger}"
    );
    let status = farm_status(sb, "film", "lab", prop);
    assert_eq!(
        status["instances"],
        json!([]),
        "{prop}: final status instances: {status}"
    );
    let status_bytes = status.to_string();
    assert!(
        !bytes_contain(status_bytes.as_bytes(), KEY.as_bytes())
            && !bytes_contain(status_bytes.as_bytes(), b"bkt1_"),
        "{prop}: secret leaked into final farm status"
    );
    sb.shutdown_session("film");
    sb.stop_all();
    assert_no_sandbox_procs(sb, Duration::from_secs(10), prop);
}

/// When a cancelled farm sequence leaves `.baku-farm-resume.bin` in `out_dir`
/// and a subsequent unpinned `render.sequence` completes locally (e.g. while
/// no worker is ready or only 1 frame remains / `farm == None`), the stale
/// `.baku-farm-resume.bin` sidecar must still be removed on full completion.
#[test]
#[ignore = "known-bug: crates/ba-commands/src/handlers/render/farm.rs:1195 only calls clear_resume_sidecar inside SequenceFarm::publish; when an unpinned retry falls back to local rendering (crates/ba-commands/src/handlers/render.rs:9982-9999, farm == None, e.g. right after cancel/worker-yield when no worker is idle), all frames complete yet .baku-farm-resume.bin is left behind in out_dir"]
fn p_bb_26_05_local_fallback_retry_clears_resume_sidecar() {
    let prop = "P-BB-26-05-SIDECAR";
    let Some(real) = require_cycles(prop) else {
        return;
    };
    require_blood(prop);
    let slow = SlowCyclesRuntime::new(&real, 0.0, "p05-sidecar").expect("slow cycles");
    let cluster = FarmCluster::with_config(
        "t26-p05-sc",
        1,
        json!({"loopback": true, "device": "CPU"}),
        Some(slow.bins.clone()),
    )
    .expect("cluster");
    cluster.pair_all("film", BOOT_WAIT).expect("pair worker");
    install_scene(&cluster.home.sb, "film", prop, SCENE_BLOOD);
    let wid0 = cluster.worker_ids[0].clone();
    set_node_cycles_delay(&cluster.workers[0].sb, 0.6);
    let frames: Vec<i32> = (0..6).collect();
    let out_dir = cluster.home.sb.path("sidecar-out");
    let job_id = submit_bg_sequence(
        &cluster.home.sb,
        "film",
        sequence_params(&out_dir, &frames, Some(&wid0)),
        prop,
    );
    wait_until(
        Duration::from_secs(30),
        Duration::from_millis(25),
        "at least 1 streamed frame",
        || !snapshot_pngs(&out_dir).is_empty(),
    )
    .expect("streamed frame");
    let _ = cancel_job(&cluster.home.sb, "film", &job_id, prop);
    let _ = wait_job(&cluster.home.sb, "film", &job_id, 30_000, prop);
    assert!(
        out_dir.join(RESUME_SIDECAR).is_file(),
        "{prop}: expected partial resume sidecar after cancel"
    );
    // Yield the only worker so the unpinned retry completes locally (farm == None).
    let _fg = cluster.workers[0].hold_foreground_lock().expect("hold fg");
    wait_worker_state(&cluster.home, &wid0, Duration::from_secs(15), "yielded", prop, |w| {
        w.is_some_and(|r| r["state"] == json!("yielded"))
    });
    set_node_cycles_delay(&cluster.home.sb, 0.0);
    let done = run_sequence(
        &cluster.home.sb,
        "film",
        sequence_params(&out_dir, &frames, None),
        prop,
    );
    assert_eq!(done["frames_rendered"].as_u64(), Some(6), "{prop}: {done}");
    assert_files(&out_dir, &frame_names(&frames, "png"), prop);
}

#[test]
#[ignore = "cloud-mock"]
fn cloud_mock_bb_26_05_pbt_seeded_cloud_fault_sequence() {
    let prop = "P-BB-26-05";
    let bins = require_cloud_mock(prop);
    let Some(_real) = require_cycles(prop) else {
        return;
    };
    require_blood(prop);
    bb_property(
        prop,
        4,
        gens::vec(gens::u8_range(0..=9), 3..=6),
        |_cx, raw_ops: Vec<u8>| {
            let ops: Vec<CloudOp> = raw_ops.iter().map(|code| CloudOp::from_code(*code)).collect();
            let mock = CloudMock::new(Api::Runpod, bins.clone())
                .unwrap_or_else(|e| panic!("{prop}: cloud mock: {e:#}"));
            mock.add_foreign_pod("foreign-pod-0001", "other-tenant", CLOUD_GPU);
            let sb = new_cloud_home("t26-w25-cloud", &bins, &mock)
                .unwrap_or_else(|e| panic!("{prop}: cloud sandbox: {e:#}"));
            assert_eq!(
                mock.foreign_pods_alive(),
                1,
                "{prop}: seeded foreign pod not alive"
            );
            let _ = install_lab(&sb, Api::Runpod, &["--max-instances", "2"], prop);
            if ops.iter().any(|op| matches!(op, CloudOp::CloudRender)) {
                install_scene(&sb, "film", prop, CLOUD_SCENE_BLOOD);
            }
            let mut seen_spent = 0u64;
            for (step, op) in ops.iter().enumerate() {
                let label = format!("step-{step}");
                let out = execute_cloud_op(&sb, &mock, *op, &label, prop);
                audit_cloud_step(&label, &sb, &mock, prop, &mut seen_spent, out.as_ref());
            }
            finish_cloud_trial(&sb, &mock, prop, &mut seen_spent);
        },
    )
    .check();
}
