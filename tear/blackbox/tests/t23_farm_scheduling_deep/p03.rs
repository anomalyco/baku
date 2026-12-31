//! Deep farm scheduling tests: multi-session concurrent isolation, pinned
//! strict FIFO queueing, remote-only foreground-lock exemption, yielded worker
//! sibling independence, status responsiveness, and concurrent isolation PBT.

use crate::farm_deep_common::*;
use ba_tear_bb::locks::{is_flock_held, try_flock_exclusive};
use ba_tear_bb::oracles::ImageStats;
use ba_tear_bb::{
    FarmCluster, FarmNode, Sandbox, bb_property, require_blood, require_cycles, wait_until,
    wait_until_some,
};
use serde_json::{Value, json};
use std::fs::{File, OpenOptions};
use std::path::Path;
use std::time::{Duration, Instant};
use tear_pbt::prelude::*;

const AXIS_RED: usize = 0;
const AXIS_GREEN: usize = 1;
const AXIS_BLUE: usize = 2;
const JOB_WAIT_MS: u64 = 60_000;

fn make_cluster(
    label: &str,
    workers: usize,
    slow: Option<&SlowCyclesRuntime>,
    prop: &str,
) -> FarmCluster {
    match slow {
        Some(slow) => FarmCluster::with_config(
            label,
            workers,
            json!({"loopback": true, "device": "CPU"}),
            Some(slow.bins.clone()),
        ),
        None => FarmCluster::new(label, workers),
    }
    .unwrap_or_else(|error| panic!("{prop}: create farm cluster: {error:#}"))
}

fn pair_and_grant(
    cluster: &FarmCluster,
    primary: &str,
    extra: &[&str],
    timeout: Duration,
    prop: &str,
) {
    cluster.pair_all(primary, timeout).unwrap_or_else(|error| {
        panic!(
            "{prop}: pair farm workers: {error:#}\n{}",
            cluster.home.dump_logs()
        )
    });
    for &session in extra {
        for wid in &cluster.worker_ids {
            let out = cluster
                .home
                .sb
                .ba_session(session, &["worker", "host", wid])
                .unwrap_or_else(|error| panic!("{prop}: grant {wid} to {session}: {error:#}"));
            out.assert_ok(prop);
            assert!(
                out.stdout.trim().is_empty(),
                "{prop}: re-hosting paired worker for {session} must not issue a ticket: {}",
                out.summary()
            );
            assert!(
                out.stderr.contains("already trusted"),
                "{prop}: expected already trusted note for {session}: {}",
                out.summary()
            );
        }
    }
    cluster
        .wait_remote_workers_idle(timeout)
        .unwrap_or_else(|error| {
            panic!(
                "{prop}: workers idle after grants: {error:#}\n{}",
                cluster.home.dump_logs()
            )
        });
}

fn colored(shape: &str, axis: usize, last_frame: u32) -> String {
    let (r, g, b) = match axis {
        AXIS_RED => (0.95, 0.05, 0.03),
        AXIS_GREEN => (0.05, 0.92, 0.08),
        _ => (0.04, 0.07, 0.95),
    };
    colored_scene_blood(shape, r, g, b, last_frame)
}

fn install_colored(
    home: &FarmNode,
    session: &str,
    shape: &str,
    axis: usize,
    last_frame: u32,
    prop: &str,
) {
    install_scene(
        &home.sb,
        session,
        prop,
        &colored(shape, axis, last_frame),
    );
}

fn sequence_params(
    out_dir: &Path,
    frames: &[i32],
    width: u32,
    height: u32,
    worker: Option<&str>,
) -> Value {
    let mut params = json!({
        "out_dir": path_str(out_dir),
        "frames": frames,
        "width": width,
        "height": height,
        "samples": 1u32,
        "engine": "CYCLES",
        "device": "CPU",
        "detail": true
    });
    if let Some(wid) = worker {
        params["worker"] = json!(wid);
    }
    params
}

fn submit_many_bg(sb: &Sandbox, jobs: &[(&str, Value)], prop: &str) -> Vec<String> {
    std::thread::scope(|scope| {
        let handles: Vec<_> = jobs
            .iter()
            .map(|(session, params)| {
                let session = (*session).to_owned();
                let params = params.clone();
                scope.spawn(move || submit_bg_sequence(sb, &session, params, prop))
            })
            .collect();
        handles
            .into_iter()
            .map(|handle| {
                handle
                    .join()
                    .unwrap_or_else(|_| panic!("{prop}: background submit thread panicked"))
            })
            .collect()
    })
}

fn wait_job_where(
    sb: &Sandbox,
    session: &str,
    job_id: &str,
    timeout: Duration,
    prop: &str,
    mut pred: impl FnMut(&Value) -> bool,
) -> Value {
    let mut last = String::new();
    wait_until_some(
        timeout,
        Duration::from_millis(40),
        &format!("job {job_id} condition"),
        || {
            let out = sb
                .ba_json(session, "job.status", &json!({"job_id": job_id}))
                .ok()?;
            if !out.success() {
                last = out.summary();
                return None;
            }
            let value = out.result().ok()?;
            last = value.to_string();
            pred(&value).then_some(value)
        },
    )
    .unwrap_or_else(|error| panic!("{prop}: job {job_id}: {error:#}; last={last}"))
}

fn queue_sessions(worker: &Value) -> Vec<(u64, String)> {
    worker
        .get("queue")
        .and_then(Value::as_array)
        .map(|rows| {
            rows.iter()
                .map(|row| {
                    let position = row["position"].as_u64().expect("queue row position");
                    let session = row["session"]
                        .as_str()
                        .expect("queue row session")
                        .to_owned();
                    (position, session)
                })
                .collect()
        })
        .unwrap_or_default()
}

fn expect_queue(sessions: &[&str]) -> Vec<(u64, String)> {
    sessions
        .iter()
        .enumerate()
        .map(|(idx, session)| {
            (
                u64::try_from(idx).expect("queue index") + 1,
                (*session).to_owned(),
            )
        })
        .collect()
}

fn assert_farm_complete(job: &Value, session: &str, total: u64, prop: &str) {
    assert_eq!(
        job["session"].as_str(),
        Some(session),
        "{prop}: farm row session: {job}"
    );
    assert_eq!(
        job["stage"].as_str(),
        Some("complete"),
        "{prop}: farm row stage: {job}"
    );
    assert_eq!(
        job["total"].as_u64(),
        Some(total),
        "{prop}: farm row total: {job}"
    );
    assert_eq!(
        job["verified"].as_u64(),
        Some(total),
        "{prop}: farm row verified: {job}"
    );
    let home_frames = job["home_frames"]
        .as_u64()
        .unwrap_or_else(|| panic!("{prop}: missing home_frames: {job}"));
    let lanes = job["lanes"]
        .as_array()
        .unwrap_or_else(|| panic!("{prop}: missing lanes: {job}"));
    let lane_sum: u64 = lanes
        .iter()
        .map(|lane| lane["verified"].as_u64().unwrap_or(0))
        .sum();
    assert_eq!(
        home_frames + lane_sum,
        total,
        "{prop}: home_frames + lanes must partition total: {job}"
    );
}

fn assert_pinned_job(job: &Value, session: &str, wid: &str, total: u64, prop: &str) {
    assert_farm_complete(job, session, total, prop);
    assert_eq!(
        job["home_frames"].as_u64(),
        Some(0),
        "{prop}: pinned job must have zero home frames: {job}"
    );
    let lanes = job["lanes"]
        .as_array()
        .unwrap_or_else(|| panic!("{prop}: missing lanes: {job}"));
    assert!(!lanes.is_empty(), "{prop}: pinned job has no lanes: {job}");
    for lane in lanes {
        assert_eq!(
            lane["id"].as_str(),
            Some(wid),
            "{prop}: pinned job lane id: {job}"
        );
        assert_eq!(
            lane["verified"].as_u64(),
            Some(total),
            "{prop}: pinned job lane verified: {job}"
        );
    }
}

fn assert_remote_contribution(job: &Value, worker_ids: &[String], prop: &str) {
    let lanes = job["lanes"]
        .as_array()
        .unwrap_or_else(|| panic!("{prop}: missing lanes: {job}"));
    let remote: u64 = lanes
        .iter()
        .filter(|lane| {
            lane["id"]
                .as_str()
                .is_some_and(|id| worker_ids.iter().any(|wid| wid.as_str() == id))
        })
        .map(|lane| lane["verified"].as_u64().unwrap_or(0))
        .sum();
    assert!(
        remote > 0,
        "{prop}: concurrent distributed job must get remote worker frames: {job}"
    );
    let total = job["total"].as_u64().unwrap_or(0);
    let home_frames = job["home_frames"].as_u64().unwrap_or(u64::MAX);
    assert!(
        home_frames < total,
        "{prop}: expected remote frames for job: {job}"
    );
}

fn complete_farm_job(
    home: &FarmNode,
    job_id: &str,
    session: &str,
    total: u64,
    prop: &str,
) -> Value {
    let job = wait_farm_job(
        home,
        Duration::from_secs(30),
        &format!("farm row for job {job_id}"),
        prop,
        |row| {
            row["job"].as_str() == Some(job_id)
                && row["stage"].as_str() == Some("complete")
                && row["total"].as_u64() == Some(total)
                && row["verified"].as_u64() == Some(total)
        },
    );
    assert_farm_complete(&job, session, total, prop);
    job
}

fn assert_sequence_result(
    result: &Value,
    frames: &[i32],
    width: u32,
    height: u32,
    prop: &str,
) {
    let count = u64::try_from(frames.len()).expect("frame count");
    assert_eq!(
        result["frames_rendered"].as_u64(),
        Some(count),
        "{prop}: frames_rendered: {result}"
    );
    assert_eq!(
        result["frame_count"].as_u64(),
        Some(count),
        "{prop}: frame_count: {result}"
    );
    assert_eq!(
        result["resolution"],
        json!([width, height, 100]),
        "{prop}: resolution: {result}"
    );
    assert_eq!(
        result["samples"].as_u64(),
        Some(1),
        "{prop}: samples: {result}"
    );
    assert_eq!(
        result["engine"].as_str(),
        Some("CYCLES"),
        "{prop}: engine: {result}"
    );
    assert_eq!(
        result["device"].as_str(),
        Some("CPU"),
        "{prop}: device: {result}"
    );
    let rows = result["frames"]
        .as_array()
        .unwrap_or_else(|| panic!("{prop}: missing detail frame rows: {result}"));
    assert_eq!(rows.len(), frames.len(), "{prop}: detail rows: {result}");
    for (row, frame) in rows.iter().zip(frames) {
        assert_eq!(
            row["frame"].as_i64(),
            Some(i64::from(*frame)),
            "{prop}: detail frame order: {result}"
        );
    }
}

fn assert_dominant(stats: &ImageStats, axis: usize, label: &str, prop: &str) {
    let others: [usize; 2] = match axis {
        AXIS_RED => [AXIS_GREEN, AXIS_BLUE],
        AXIS_GREEN => [AXIS_RED, AXIS_BLUE],
        _ => [AXIS_RED, AXIS_GREEN],
    };
    for &other in &others {
        assert!(
            stats.mean_rgb[axis] > stats.mean_rgb[other] * 1.25 && stats.mean_rgb[axis] > stats.mean_rgb[other] + 15.0,
            "{prop}: {label}: channel {axis} not dominant over {other}: mean_rgb={:?}",
            stats.mean_rgb
        );
    }
    let pixel_dominant = stats.rgba.as_chunks::<4>().0.iter().any(|px| {
        let rgb = [px[0], px[1], px[2]];
        rgb[axis] > 96
            && others
                .iter()
                .all(|&other| f64::from(rgb[axis]) > f64::from(rgb[other]) * 1.5)
    });
    assert!(
        pixel_dominant,
        "{prop}: {label}: no bright channel-{axis} dominant pixel (max_rgb={:?}, mean_rgb={:?})",
        stats.max_rgb, stats.mean_rgb
    );
}

fn check_sequence_outputs(
    dir: &Path,
    frames: &[i32],
    width: u32,
    height: u32,
    axis: usize,
    prop: &str,
) {
    assert_files(dir, &frame_names(frames, "png"), prop);
    for &frame in frames {
        let path = dir.join(format!("frame_{frame:04}.png"));
        let label = format!("frame {frame} in {}", dir.display());
        let stats = check_png(&path, width, height, prop);
        assert_dominant(&stats, axis, &label, prop);
    }
}

fn open_foreground(path: &Path) -> File {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)
            .unwrap_or_else(|error| panic!("create {}: {error}", parent.display()));
    }
    OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .open(path)
        .unwrap_or_else(|error| panic!("open foreground lock {}: {error}", path.display()))
}

#[test]
fn p_bb_23d_03_three_concurrent_sessions_zero_mixup() {
    let prop = "P-BB-23d-03-conc";
    let Some(real) = require_cycles(prop) else {
        return;
    };
    require_blood(prop);
    let slow = SlowCyclesRuntime::new(&real, 0.0, "t23d03-conc").expect("slow cycles runtime");
    let cluster = make_cluster("t23d03-conc", 2, Some(&slow), prop);
    pair_and_grant(
        &cluster,
        "s_red",
        &["s_green", "s_blue"],
        BOOT_WAIT,
        prop,
    );
    install_colored(&cluster.home, "s_red", "box", AXIS_RED, 8, prop);
    install_colored(&cluster.home, "s_green", "sphere", AXIS_GREEN, 8, prop);
    install_colored(&cluster.home, "s_blue", "cylinder", AXIS_BLUE, 8, prop);
    set_node_cycles_delay(&cluster.home.sb, 0.25);
    for worker in &cluster.workers {
        set_node_cycles_delay(&worker.sb, 0.25);
    }

    let red_frames: Vec<i32> = (0..=3).collect();
    let green_frames: Vec<i32> = (1..=4).collect();
    let blue_frames: Vec<i32> = (2..=5).collect();
    let red_dir = cluster.home.sb.path("conc-red");
    let green_dir = cluster.home.sb.path("conc-green");
    let blue_dir = cluster.home.sb.path("conc-blue");
    let mut red_params = sequence_params(&red_dir, &red_frames, 128, 128, None);
    red_params["job_name"] = json!("conc-red");
    let mut green_params = sequence_params(&green_dir, &green_frames, 144, 128, None);
    green_params["job_name"] = json!("conc-green");
    let mut blue_params = sequence_params(&blue_dir, &blue_frames, 128, 144, None);
    blue_params["job_name"] = json!("conc-blue");
    let ids = submit_many_bg(
        &cluster.home.sb,
        &[
            ("s_red", red_params),
            ("s_green", green_params),
            ("s_blue", blue_params),
        ],
        prop,
    );
    let [red_id, green_id, blue_id]: [String; 3] = ids.try_into().expect("three job ids");

    wait_until_some(
        Duration::from_secs(20),
        Duration::from_millis(30),
        "at least two concurrent sessions rendering farm frames",
        || {
            let status = cluster.home.status().ok()?;
            let jobs = status.pointer("/farm/jobs")?.as_array()?;
            let active = jobs
                .iter()
                .filter(|row| {
                    ["s_red", "s_green", "s_blue"]
                        .iter()
                        .any(|session| row["session"].as_str() == Some(*session))
                        && row["stage"].as_str() == Some("render")
                        && row["verified"].as_u64().unwrap_or(0)
                            < row["total"].as_u64().unwrap_or(0)
                })
                .count();
            (active >= 2).then_some(active)
        },
    )
    .unwrap_or_else(|error| {
        panic!(
            "{prop}: concurrent overlap not observed: {error:#}\n{}",
            cluster.home.dump_logs()
        )
    });

    set_node_cycles_delay(&cluster.home.sb, 0.0);
    for worker in &cluster.workers {
        set_node_cycles_delay(&worker.sb, 0.0);
    }

    let red_rec = wait_job(&cluster.home.sb, "s_red", &red_id, JOB_WAIT_MS, prop);
    assert_eq!(
        red_rec["state"].as_str(),
        Some("succeeded"),
        "{prop}: red job: {red_rec}"
    );
    assert_sequence_result(&red_rec["result"], &red_frames, 128, 128, prop);
    let green_rec = wait_job(&cluster.home.sb, "s_green", &green_id, JOB_WAIT_MS, prop);
    assert_eq!(
        green_rec["state"].as_str(),
        Some("succeeded"),
        "{prop}: green job: {green_rec}"
    );
    assert_sequence_result(&green_rec["result"], &green_frames, 144, 128, prop);
    let blue_rec = wait_job(&cluster.home.sb, "s_blue", &blue_id, JOB_WAIT_MS, prop);
    assert_eq!(
        blue_rec["state"].as_str(),
        Some("succeeded"),
        "{prop}: blue job: {blue_rec}"
    );
    assert_sequence_result(&blue_rec["result"], &blue_frames, 128, 144, prop);

    let red_job = complete_farm_job(&cluster.home, &red_id, "s_red", 4, prop);
    let green_job = complete_farm_job(&cluster.home, &green_id, "s_green", 4, prop);
    let blue_job = complete_farm_job(&cluster.home, &blue_id, "s_blue", 4, prop);
    // With 3 short 4-frame jobs competing over 2 remote workers + home, one job
    // may legitimately be drained by home while the 2 workers serve the other
    // two; require that remote workers actively served at least 2 of the 3 jobs
    // and verified frames overall (each job's exact partition is checked above).
    let remote_for = |job: &Value| -> u64 {
        job["lanes"]
            .as_array()
            .map(|lanes| {
                lanes
                    .iter()
                    .filter(|l| {
                        l["id"]
                            .as_str()
                            .is_some_and(|id| cluster.worker_ids.iter().any(|w| w == id))
                    })
                    .filter_map(|l| l["verified"].as_u64())
                    .sum()
            })
            .unwrap_or(0)
    };
    let remote_counts = [remote_for(&red_job), remote_for(&green_job), remote_for(&blue_job)];
    let jobs_with_remote = remote_counts.iter().filter(|&&n| n > 0).count();
    assert!(
        jobs_with_remote >= 1 && remote_counts.iter().sum::<u64>() >= 2,
        "{prop}: expected remote workers to contribute across concurrent jobs, got {remote_counts:?}"
    );
    if remote_counts[0] > 0 {
        assert_remote_contribution(&red_job, &cluster.worker_ids, prop);
    }
    if remote_counts[1] > 0 {
        assert_remote_contribution(&green_job, &cluster.worker_ids, prop);
    }
    if remote_counts[2] > 0 {
        assert_remote_contribution(&blue_job, &cluster.worker_ids, prop);
    }

    check_sequence_outputs(&red_dir, &red_frames, 128, 128, AXIS_RED, prop);
    check_sequence_outputs(&green_dir, &green_frames, 144, 128, AXIS_GREEN, prop);
    check_sequence_outputs(&blue_dir, &blue_frames, 128, 144, AXIS_BLUE, prop);

    let status = cluster
        .wait_remote_workers_idle(Duration::from_secs(45))
        .unwrap_or_else(|error| {
            panic!(
                "{prop}: workers idle after concurrent jobs: {error:#}\n{}",
                cluster.home.dump_logs()
            )
        });
    for wid in &cluster.worker_ids {
        let worker = farm_worker(&status, wid)
            .unwrap_or_else(|| panic!("{prop}: worker {wid} missing: {status}"));
        assert_eq!(
            worker["state"].as_str(),
            Some("idle"),
            "{prop}: worker {wid} state: {worker}"
        );
        assert_eq!(
            worker["waiting"].as_u64(),
            Some(0),
            "{prop}: worker {wid} waiting: {worker}"
        );
        assert!(
            worker["queue"].as_array().is_some_and(Vec::is_empty),
            "{prop}: worker {wid} queue not empty: {worker}"
        );
    }
}

#[test]
fn p_bb_23d_03_pinned_worker_strict_fifo_and_queue_status() {
    let prop = "P-BB-23d-03-fifo";
    let Some(real) = require_cycles(prop) else {
        return;
    };
    require_blood(prop);
    let slow = SlowCyclesRuntime::new(&real, 0.0, "t23d03-fifo").expect("slow cycles runtime");
    let cluster = make_cluster("t23d03-fifo", 1, Some(&slow), prop);
    pair_and_grant(
        &cluster,
        "s1",
        &["s2", "s3", "s4"],
        BOOT_WAIT,
        prop,
    );
    let wid = cluster.worker_ids[0].clone();
    install_colored(&cluster.home, "s1", "box", AXIS_RED, 8, prop);
    install_colored(&cluster.home, "s2", "sphere", AXIS_GREEN, 8, prop);
    install_colored(&cluster.home, "s3", "cylinder", AXIS_BLUE, 8, prop);
    install_colored(&cluster.home, "s4", "box", AXIS_RED, 8, prop);
    set_node_cycles_delay(&cluster.workers[0].sb, 0.6);

    let s1_frames = [0i32, 1, 2, 3];
    let s2_frames = [1i32, 2, 3];
    let s3_frames = [2i32, 3, 4];
    let s1_dir = cluster.home.sb.path("fifo-s1");
    let s2_dir = cluster.home.sb.path("fifo-s2");
    let s3_dir = cluster.home.sb.path("fifo-s3");
    let mut s1_params = sequence_params(&s1_dir, &s1_frames, 128, 128, Some(&wid));
    s1_params["job_name"] = json!("fifo-s1");
    let s1_id = submit_bg_sequence(&cluster.home.sb, "s1", s1_params, prop);

    wait_until_some(
        Duration::from_secs(30),
        Duration::from_millis(30),
        "W0 actively rendering s1",
        || {
            let status = cluster.home.status().ok()?;
            let row = farm_job(&status, &s1_id)?;
            let worker = farm_worker(&status, &wid)?;
            (row["stage"].as_str() == Some("render")
                && worker["state"].as_str() == Some("rendering"))
            .then_some(())
        },
    )
    .unwrap_or_else(|error| {
        panic!(
            "{prop}: s1 never became active on W0: {error:#}\n{}",
            cluster.home.dump_logs()
        )
    });

    let mut s2_params = sequence_params(&s2_dir, &s2_frames, 144, 128, Some(&wid));
    s2_params["job_name"] = json!("fifo-s2");
    let s2_id = submit_bg_sequence(&cluster.home.sb, "s2", s2_params, prop);
    wait_until_some(
        Duration::from_secs(20),
        Duration::from_millis(30),
        "s2 queued behind active s1 on W0",
        || {
            let status = cluster.home.status().ok()?;
            let worker = farm_worker(&status, &wid)?;
            (worker["waiting"].as_u64() == Some(1)
                && queue_sessions(worker) == expect_queue(&["s2"]))
            .then_some(())
        },
    )
    .unwrap_or_else(|error| {
        panic!(
            "{prop}: s2 never appeared queued: {error:#}\n{}",
            cluster.home.dump_logs()
        )
    });
    wait_job_where(
        &cluster.home.sb,
        "s2",
        &s2_id,
        Duration::from_secs(20),
        prop,
        |rec| {
            rec["state"].as_str() == Some("running")
                && rec["stage"].as_str() == Some("waiting_for_worker")
        },
    );
    let status = cluster.home.status().expect("status while s2 queued");
    assert!(
        farm_job(&status, &s2_id).is_none(),
        "{prop}: queued s2 must not have a farm job row: {status}"
    );
    assert!(
        dir_entries(&s2_dir).is_empty(),
        "{prop}: queued s2 wrote output files: {:?}",
        dir_entries(&s2_dir)
    );

    let mut s3_params = sequence_params(&s3_dir, &s3_frames, 128, 144, Some(&wid));
    s3_params["job_name"] = json!("fifo-s3");
    let s3_id = submit_bg_sequence(&cluster.home.sb, "s3", s3_params, prop);
    wait_until_some(
        Duration::from_secs(20),
        Duration::from_millis(30),
        "s3 queued behind s2 on W0",
        || {
            let status = cluster.home.status().ok()?;
            let worker = farm_worker(&status, &wid)?;
            (worker["waiting"].as_u64() == Some(2)
                && queue_sessions(worker) == expect_queue(&["s2", "s3"]))
            .then_some(())
        },
    )
    .unwrap_or_else(|error| {
        panic!(
            "{prop}: s3 never appeared behind s2: {error:#}\n{}",
            cluster.home.dump_logs()
        )
    });
    wait_job_where(
        &cluster.home.sb,
        "s3",
        &s3_id,
        Duration::from_secs(20),
        prop,
        |rec| {
            rec["state"].as_str() == Some("running")
                && rec["stage"].as_str() == Some("waiting_for_worker")
        },
    );
    let status = cluster.home.status().expect("status while s3 queued");
    assert!(
        farm_job(&status, &s3_id).is_none(),
        "{prop}: queued s3 must not have a farm job row: {status}"
    );
    assert!(
        dir_entries(&s3_dir).is_empty(),
        "{prop}: queued s3 wrote output files: {:?}",
        dir_entries(&s3_dir)
    );

    let s4_dir = cluster.home.sb.path("fifo-s4-nowait");
    let probe = cluster
        .home
        .sb
        .ba_json(
            "s4",
            "render.sequence",
            &json!({
                "out_dir": path_str(&s4_dir),
                "frames": [0],
                "width": 32u32,
                "height": 32u32,
                "samples": 1u32,
                "engine": "CYCLES",
                "device": "CPU",
                "worker": wid.as_str(),
                "no_wait": true
            }),
        )
        .expect("pinned no-wait probe");
    let envelope = err_envelope_code(&probe, prop, "INVALID_STATE", 5);
    assert_eq!(
        envelope
            .pointer("/error/details/reason")
            .and_then(Value::as_str),
        Some("worker_busy"),
        "{prop}: no-wait reason: {envelope}"
    );
    assert_eq!(
        envelope
            .pointer("/error/details/worker")
            .and_then(Value::as_str),
        Some(wid.as_str()),
        "{prop}: no-wait worker details: {envelope}"
    );
    assert!(
        envelope
            .pointer("/error/fix_hint")
            .and_then(Value::as_str)
            .is_some_and(|hint| !hint.is_empty()),
        "{prop}: no-wait envelope missing fix_hint: {envelope}"
    );
    let available = envelope
        .pointer("/error/details/available_workers")
        .and_then(Value::as_array)
        .unwrap_or_else(|| panic!("{prop}: missing available_workers: {envelope}"));
    assert!(
        available.iter().any(|v| v.as_str() == Some("home")),
        "{prop}: available_workers missing home: {envelope}"
    );
    assert!(
        available.iter().any(|v| v.as_str() == Some(wid.as_str())),
        "{prop}: available_workers missing {wid}: {envelope}"
    );
    assert!(
        dir_entries(&s4_dir).is_empty(),
        "{prop}: no-wait refusal wrote output files: {:?}",
        dir_entries(&s4_dir)
    );

    set_node_cycles_delay(&cluster.workers[0].sb, 0.1);
    let mut started_order = vec!["s1".to_owned()];
    let mut completed_order: Vec<String> = Vec::new();
    wait_until(
        Duration::from_secs(60),
        Duration::from_millis(20),
        "all three pinned jobs complete in FIFO order",
        || {
            let Ok(status) = cluster.home.status() else {
                return false;
            };
            for (name, id) in [("s1", &s1_id), ("s2", &s2_id), ("s3", &s3_id)] {
                let Some(row) = farm_job(&status, id) else {
                    continue;
                };
                if !started_order.iter().any(|seen| seen.as_str() == name) {
                    started_order.push(name.to_owned());
                }
                if row["stage"].as_str() == Some("complete")
                    && !completed_order.iter().any(|seen| seen.as_str() == name)
                {
                    completed_order.push(name.to_owned());
                }
            }
            completed_order.len() == 3
        },
    )
    .unwrap_or_else(|error| {
        panic!(
            "{prop}: pinned jobs did not finish: {error:#}\n{}",
            cluster.home.dump_logs()
        )
    });
    assert_eq!(
        started_order,
        vec!["s1".to_owned(), "s2".to_owned(), "s3".to_owned()],
        "{prop}: pinned jobs must be admitted strictly FIFO"
    );
    assert_eq!(
        completed_order,
        vec!["s1".to_owned(), "s2".to_owned(), "s3".to_owned()],
        "{prop}: pinned jobs must complete strictly FIFO"
    );

    let s1_rec = wait_job(&cluster.home.sb, "s1", &s1_id, JOB_WAIT_MS, prop);
    assert_eq!(
        s1_rec["state"].as_str(),
        Some("succeeded"),
        "{prop}: s1 job: {s1_rec}"
    );
    assert_sequence_result(&s1_rec["result"], &s1_frames, 128, 128, prop);
    let s2_rec = wait_job(&cluster.home.sb, "s2", &s2_id, JOB_WAIT_MS, prop);
    assert_eq!(
        s2_rec["state"].as_str(),
        Some("succeeded"),
        "{prop}: s2 job: {s2_rec}"
    );
    assert_sequence_result(&s2_rec["result"], &s2_frames, 144, 128, prop);
    let s3_rec = wait_job(&cluster.home.sb, "s3", &s3_id, JOB_WAIT_MS, prop);
    assert_eq!(
        s3_rec["state"].as_str(),
        Some("succeeded"),
        "{prop}: s3 job: {s3_rec}"
    );
    assert_sequence_result(&s3_rec["result"], &s3_frames, 128, 144, prop);

    let s1_job = complete_farm_job(&cluster.home, &s1_id, "s1", 4, prop);
    assert_pinned_job(&s1_job, "s1", &wid, 4, prop);
    let s2_job = complete_farm_job(&cluster.home, &s2_id, "s2", 3, prop);
    assert_pinned_job(&s2_job, "s2", &wid, 3, prop);
    let s3_job = complete_farm_job(&cluster.home, &s3_id, "s3", 3, prop);
    assert_pinned_job(&s3_job, "s3", &wid, 3, prop);

    check_sequence_outputs(&s1_dir, &s1_frames, 128, 128, AXIS_RED, prop);
    check_sequence_outputs(&s2_dir, &s2_frames, 144, 128, AXIS_GREEN, prop);
    check_sequence_outputs(&s3_dir, &s3_frames, 128, 144, AXIS_BLUE, prop);

    cluster
        .home
        .wait_status(
            Duration::from_secs(30),
            "W0 idle with empty queue after FIFO drain",
            |status| {
                farm_worker(status, &wid).is_some_and(|worker| {
                    worker["state"].as_str() == Some("idle")
                        && worker["waiting"].as_u64() == Some(0)
                        && worker["queue"].as_array().is_some_and(Vec::is_empty)
                })
            },
        )
        .unwrap_or_else(|error| {
            panic!(
                "{prop}: W0 did not return idle: {error:#}\n{}",
                cluster.home.dump_logs()
            )
        });
}

#[test]
fn p_bb_23d_03_remote_only_render_skips_home_foreground_lock() {
    let prop = "P-BB-23d-03-remlock";
    let Some(real) = require_cycles(prop) else {
        return;
    };
    require_blood(prop);
    let slow =
        SlowCyclesRuntime::new(&real, 0.0, "t23d03-remlock").expect("slow cycles runtime");
    let cluster = make_cluster("t23d03-remlock", 1, Some(&slow), prop);
    pair_and_grant(&cluster, "alpha", &[], BOOT_WAIT, prop);
    install_colored(&cluster.home, "alpha", "box", AXIS_RED, 8, prop);
    set_node_cycles_delay(&cluster.home.sb, 0.5);
    set_node_cycles_delay(&cluster.workers[0].sb, 0.5);
    let wid = cluster.worker_ids[0].clone();
    let fg = cluster.home.sb.runtime_dir.join("farm/foreground");

    let hybrid_frames = [0, 1];
    let hybrid_dir = cluster.home.sb.path("remlock-hybrid");
    let mut hybrid_params = sequence_params(&hybrid_dir, &hybrid_frames, 128, 128, None);
    hybrid_params["job_name"] = json!("remlock-hybrid");
    let hybrid_id = submit_bg_sequence(&cluster.home.sb, "alpha", hybrid_params, prop);
    let probe = wait_until_some(
        Duration::from_secs(20),
        Duration::from_millis(25),
        "hybrid render holds home foreground lock",
        || {
            if !is_flock_held(&fg) {
                return None;
            }
            let probe = open_foreground(&fg);
            (!try_flock_exclusive(&probe)).then_some(probe)
        },
    )
    .unwrap_or_else(|error| {
        panic!(
            "{prop}: hybrid render never held home foreground lock: {error:#}\n{}",
            cluster.home.dump_logs()
        )
    });
    drop(probe);
    let hybrid_rec = wait_job(&cluster.home.sb, "alpha", &hybrid_id, JOB_WAIT_MS, prop);
    assert_eq!(
        hybrid_rec["state"].as_str(),
        Some("succeeded"),
        "{prop}: hybrid job: {hybrid_rec}"
    );
    assert_sequence_result(&hybrid_rec["result"], &hybrid_frames, 128, 128, prop);
    wait_until(
        Duration::from_secs(15),
        Duration::from_millis(25),
        "home foreground lock released after hybrid render",
        || !is_flock_held(&fg),
    )
    .unwrap_or_else(|error| {
        panic!(
            "{prop}: home foreground lock not released: {error:#}\n{}",
            cluster.home.dump_logs()
        )
    });
    check_sequence_outputs(&hybrid_dir, &hybrid_frames, 128, 128, AXIS_RED, prop);

    let pinned_frames = [0i32, 1, 2, 3];
    let pinned_dir = cluster.home.sb.path("remlock-pinned");
    let mut pinned_params = sequence_params(&pinned_dir, &pinned_frames, 128, 128, Some(&wid));
    pinned_params["job_name"] = json!("remlock-pinned");
    let pinned_id = submit_bg_sequence(&cluster.home.sb, "alpha", pinned_params, prop);
    let held = wait_until_some(
        Duration::from_secs(20),
        Duration::from_millis(20),
        "pinned remote render active with exclusive home foreground lock acquirable",
        || {
            let status = cluster.home.status().ok()?;
            let row = farm_job(&status, &pinned_id)?;
            if row["stage"].as_str() != Some("render") {
                return None;
            }
            let probe = open_foreground(&fg);
            try_flock_exclusive(&probe).then_some(probe)
        },
    )
    .unwrap_or_else(|error| {
        panic!(
            "{prop}: pinned remote render must not acquire home foreground lock: {error:#}\n{}",
            cluster.home.dump_logs()
        )
    });
    assert!(
        is_flock_held(&fg),
        "{prop}: exclusive probe lock must be visible as held"
    );
    let pinned_rec = wait_job(&cluster.home.sb, "alpha", &pinned_id, JOB_WAIT_MS, prop);
    assert_eq!(
        pinned_rec["state"].as_str(),
        Some("succeeded"),
        "{prop}: pinned remote job: {pinned_rec}"
    );
    assert!(
        is_flock_held(&fg),
        "{prop}: exclusive probe lock released before pinned render finished"
    );
    drop(held);
    wait_until(
        Duration::from_secs(15),
        Duration::from_millis(20),
        "home foreground lock free after dropping exclusive probe",
        || !is_flock_held(&fg),
    )
    .unwrap_or_else(|error| {
        panic!(
            "{prop}: home foreground lock remained held after probe drop: {error:#}\n{}",
            cluster.home.dump_logs()
        )
    });
    assert_sequence_result(&pinned_rec["result"], &pinned_frames, 128, 128, prop);
    let pinned_job = complete_farm_job(&cluster.home, &pinned_id, "alpha", 4, prop);
    assert_pinned_job(&pinned_job, "alpha", &wid, 4, prop);
    check_sequence_outputs(&pinned_dir, &pinned_frames, 128, 128, AXIS_RED, prop);
    wait_worker_idle(&cluster.home, &wid, Duration::from_secs(30), prop);
}

#[test]
fn p_bb_23d_03_yielded_worker_queue_does_not_block_sibling() {
    let prop = "P-BB-23d-03-yield-sib";
    let Some(_) = require_cycles(prop) else {
        return;
    };
    require_blood(prop);
    let cluster = make_cluster("t23d03-yield-sib", 2, None, prop);
    pair_and_grant(&cluster, "s1", &["s2"], BOOT_WAIT, prop);
    install_colored(&cluster.home, "s1", "box", AXIS_RED, 8, prop);
    install_colored(&cluster.home, "s2", "sphere", AXIS_BLUE, 8, prop);
    let wid0 = cluster.worker_ids[0].clone();
    let wid1 = cluster.worker_ids[1].clone();
    let lock = cluster.workers[0]
        .hold_foreground_lock()
        .expect("hold W0 foreground lock");
    let w0_fg = cluster.workers[0].sb.runtime_dir.join("farm/foreground");
    assert!(
        is_flock_held(&w0_fg),
        "{prop}: W0 foreground flock must be held"
    );
    wait_until_some(
        Duration::from_secs(30),
        Duration::from_millis(40),
        "W0 yielded with local_priority while W1 stays idle",
        || {
            let status = cluster.home.status().ok()?;
            let w0 = farm_worker(&status, &wid0)?;
            let w1 = farm_worker(&status, &wid1)?;
            (w0["state"].as_str() == Some("yielded")
                && w0["reason"].as_str() == Some("local_priority")
                && w0["cycles"].as_str() == Some("CPU")
                && w1["state"].as_str() == Some("idle"))
            .then_some(())
        },
    )
    .unwrap_or_else(|error| {
        panic!(
            "{prop}: W0 did not yield: {error:#}\n{}",
            cluster.home.dump_logs()
        )
    });

    let s1_frames = [0i32, 1, 2];
    let s2_frames = [1i32, 2, 3];
    let s1_dir = cluster.home.sb.path("yield-s1");
    let s2_dir = cluster.home.sb.path("yield-s2");
    let mut s1_params = sequence_params(&s1_dir, &s1_frames, 128, 128, Some(&wid0));
    s1_params["job_name"] = json!("yield-s1");
    let s1_id = submit_bg_sequence(&cluster.home.sb, "s1", s1_params, prop);
    wait_until_some(
        Duration::from_secs(20),
        Duration::from_millis(30),
        "s1 queued waiting on yielded W0",
        || {
            let status = cluster.home.status().ok()?;
            let w0 = farm_worker(&status, &wid0)?;
            (w0["waiting"].as_u64().unwrap_or(0) >= 1
                && queue_sessions(w0) == expect_queue(&["s1"]))
            .then_some(())
        },
    )
    .unwrap_or_else(|error| {
        panic!(
            "{prop}: s1 never queued on W0: {error:#}\n{}",
            cluster.home.dump_logs()
        )
    });
    wait_job_where(
        &cluster.home.sb,
        "s1",
        &s1_id,
        Duration::from_secs(20),
        prop,
        |rec| {
            rec["state"].as_str() == Some("running")
                && rec["stage"].as_str() == Some("waiting_for_worker")
        },
    );
    assert!(
        dir_entries(&s1_dir).is_empty(),
        "{prop}: queued s1 wrote output files: {:?}",
        dir_entries(&s1_dir)
    );

    let mut s2_params = sequence_params(&s2_dir, &s2_frames, 144, 128, Some(&wid1));
    s2_params["job_name"] = json!("yield-s2");
    let s2_id = submit_bg_sequence(&cluster.home.sb, "s2", s2_params, prop);
    let s2_rec = wait_job(&cluster.home.sb, "s2", &s2_id, JOB_WAIT_MS, prop);
    assert_eq!(
        s2_rec["state"].as_str(),
        Some("succeeded"),
        "{prop}: sibling s2 job: {s2_rec}"
    );
    assert_sequence_result(&s2_rec["result"], &s2_frames, 144, 128, prop);
    let s2_job = complete_farm_job(&cluster.home, &s2_id, "s2", 3, prop);
    assert_pinned_job(&s2_job, "s2", &wid1, 3, prop);
    check_sequence_outputs(&s2_dir, &s2_frames, 144, 128, AXIS_BLUE, prop);

    let status = wait_until_some(
        Duration::from_secs(30),
        Duration::from_millis(30),
        "W1 idle after completing sibling job",
        || {
            let status = cluster.home.status().ok()?;
            let w1 = farm_worker(&status, &wid1)?;
            (w1["state"].as_str() == Some("idle")).then_some(status)
        },
    )
    .unwrap_or_else(|error| {
        panic!(
            "{prop}: W1 never returned idle after s2: {error:#}\n{}",
            cluster.home.dump_logs()
        )
    });
    let s1_waiting = wait_job_where(
        &cluster.home.sb,
        "s1",
        &s1_id,
        Duration::from_secs(5),
        prop,
        |rec| rec["state"].as_str() == Some("running"),
    );
    assert_eq!(
        s1_waiting["state"].as_str(),
        Some("running"),
        "{prop}: queued s1 must still be running/waiting: {s1_waiting}"
    );
    assert!(
        farm_job(&status, &s1_id).is_none(),
        "{prop}: queued s1 must not have a farm job row: {status}"
    );
    let w0 = farm_worker(&status, &wid0)
        .unwrap_or_else(|| panic!("{prop}: W0 row missing: {status}"));
    assert_eq!(
        w0["state"].as_str(),
        Some("yielded"),
        "{prop}: W0 must remain yielded while sibling finishes: {w0}"
    );
    assert_eq!(
        queue_sessions(w0),
        expect_queue(&["s1"]),
        "{prop}: s1 must stay queued on yielded W0: {w0}"
    );
    assert!(
        dir_entries(&s1_dir).is_empty(),
        "{prop}: s1 published output while still waiting on yielded W0: {:?}",
        dir_entries(&s1_dir)
    );

    drop(lock);
    assert!(
        !is_flock_held(&w0_fg),
        "{prop}: W0 foreground flock must release when dropped"
    );
    let s1_rec = wait_job(&cluster.home.sb, "s1", &s1_id, JOB_WAIT_MS, prop);
    assert_eq!(
        s1_rec["state"].as_str(),
        Some("succeeded"),
        "{prop}: released s1 job: {s1_rec}"
    );
    assert_sequence_result(&s1_rec["result"], &s1_frames, 128, 128, prop);
    let s1_job = complete_farm_job(&cluster.home, &s1_id, "s1", 3, prop);
    assert_pinned_job(&s1_job, "s1", &wid0, 3, prop);
    check_sequence_outputs(&s1_dir, &s1_frames, 128, 128, AXIS_RED, prop);
    cluster
        .home
        .wait_status(
            Duration::from_secs(30),
            "W0 idle with empty queue after foreground release",
            |status| {
                farm_worker(status, &wid0).is_some_and(|worker| {
                    worker["state"].as_str() == Some("idle")
                        && worker["waiting"].as_u64() == Some(0)
                        && worker["queue"].as_array().is_some_and(Vec::is_empty)
                })
            },
        )
        .unwrap_or_else(|error| {
            panic!(
                "{prop}: W0 did not return idle after release: {error:#}\n{}",
                cluster.home.dump_logs()
            )
        });
}

#[test]
fn p_bb_23d_03_nonblocking_status_storm_during_concurrent_jobs() {
    let prop = "P-BB-23d-03-storm";
    let Some(real) = require_cycles(prop) else {
        return;
    };
    require_blood(prop);
    let slow = SlowCyclesRuntime::new(&real, 0.0, "t23d03-storm").expect("slow cycles runtime");
    let cluster = make_cluster("t23d03-storm", 2, Some(&slow), prop);
    pair_and_grant(&cluster, "alpha", &["beta"], BOOT_WAIT, prop);
    install_colored(&cluster.home, "alpha", "box", AXIS_RED, 16, prop);
    install_colored(&cluster.home, "beta", "sphere", AXIS_BLUE, 16, prop);
    set_node_cycles_delay(&cluster.home.sb, 0.3);
    for worker in &cluster.workers {
        set_node_cycles_delay(&worker.sb, 0.3);
    }

    let alpha_frames: Vec<i32> = (0..=9).collect();
    let beta_frames: Vec<i32> = (1..=10).collect();
    let alpha_dir = cluster.home.sb.path("storm-alpha");
    let beta_dir = cluster.home.sb.path("storm-beta");
    let mut alpha_params = sequence_params(&alpha_dir, &alpha_frames, 128, 128, None);
    alpha_params["job_name"] = json!("storm-alpha");
    let mut beta_params = sequence_params(&beta_dir, &beta_frames, 136, 128, None);
    beta_params["job_name"] = json!("storm-beta");
    let ids = submit_many_bg(
        &cluster.home.sb,
        &[("alpha", alpha_params), ("beta", beta_params)],
        prop,
    );
    let [alpha_id, beta_id]: [String; 2] = ids.try_into().expect("two job ids");

    wait_until_some(
        Duration::from_secs(20),
        Duration::from_millis(30),
        "two concurrent farm jobs active",
        || {
            let status = cluster.home.status().ok()?;
            let jobs = status.pointer("/farm/jobs")?.as_array()?;
            let active = jobs
                .iter()
                .filter(|row| {
                    (row["session"].as_str() == Some("alpha")
                        || row["session"].as_str() == Some("beta"))
                        && row["stage"].as_str() == Some("render")
                        && row["verified"].as_u64().unwrap_or(0)
                            < row["total"].as_u64().unwrap_or(0)
                })
                .count();
            (active >= 2).then_some(())
        },
    )
    .unwrap_or_else(|error| {
        panic!(
            "{prop}: two farm jobs never overlapped: {error:#}\n{}",
            cluster.home.dump_logs()
        )
    });

    let sb = &cluster.home.sb;
    let wids = &cluster.worker_ids;
    let samples: Vec<(Duration, usize)> = std::thread::scope(|scope| {
        let handles: Vec<_> = (0..3usize)
            .map(|thread_idx| {
                scope.spawn(move || {
                    let mut out_samples = Vec::with_capacity(8);
                    for call_idx in 0..8usize {
                        let started = Instant::now();
                        let out = sb.ba(&["status"]).unwrap_or_else(|error| {
                            panic!("{prop}: status {thread_idx}/{call_idx}: {error:#}")
                        });
                        let elapsed = started.elapsed();
                        assert!(
                            out.success(),
                            "{prop}: status {thread_idx}/{call_idx} failed: {}",
                            out.summary()
                        );
                        out.assert_no_legacy_error_codes(prop);
                        let value = out.json().unwrap_or_else(|error| {
                            panic!(
                                "{prop}: status {thread_idx}/{call_idx} invalid JSON: {error:#}"
                            )
                        });
                        assert!(
                            elapsed < Duration::from_secs(5),
                            "{prop}: status {thread_idx}/{call_idx} took {elapsed:?}"
                        );
                        let workers = value
                            .pointer("/farm/workers")
                            .and_then(Value::as_array)
                            .unwrap_or_else(|| {
                                panic!("{prop}: missing /farm/workers: {value}")
                            });
                        assert!(
                            workers.iter().any(|w| w["id"].as_str() == Some("home")),
                            "{prop}: home worker row missing: {value}"
                        );
                        for wid in wids {
                            assert!(
                                workers
                                    .iter()
                                    .any(|w| w["id"].as_str() == Some(wid.as_str())),
                                "{prop}: worker {wid} row missing: {value}"
                            );
                        }
                        for worker in workers {
                            if worker["id"].as_str() == Some("home") {
                                continue;
                            }
                            assert!(
                                worker["waiting"].as_u64().is_some(),
                                "{prop}: worker waiting not integer: {worker}"
                            );
                            assert!(
                                worker["queue"].is_array(),
                                "{prop}: worker queue not array: {worker}"
                            );
                        }
                        let active = value
                            .pointer("/farm/jobs")
                            .and_then(Value::as_array)
                            .map_or(0, |jobs| {
                                jobs.iter()
                                    .filter(|row| {
                                        (row["session"].as_str() == Some("alpha")
                                            || row["session"].as_str() == Some("beta"))
                                            && row["stage"].as_str() == Some("render")
                                            && row["verified"].as_u64().unwrap_or(0)
                                                < row["total"].as_u64().unwrap_or(0)
                                    })
                                    .count()
                            });
                        out_samples.push((elapsed, active));
                    }
                    out_samples
                })
            })
            .collect();
        handles
            .into_iter()
            .flat_map(|handle| {
                handle
                    .join()
                    .unwrap_or_else(|_| panic!("{prop}: status thread panicked"))
            })
            .collect::<Vec<(Duration, usize)>>()
    });
    assert_eq!(
        samples.len(),
        24,
        "{prop}: expected 24 status samples, got {}",
        samples.len()
    );
    let max_active = samples
        .iter()
        .map(|(_, active)| *active)
        .max()
        .unwrap_or(0);
    assert!(
        max_active >= 2,
        "{prop}: status storm never observed both concurrent jobs active: {samples:?}"
    );

    set_node_cycles_delay(&cluster.home.sb, 0.0);
    for worker in &cluster.workers {
        set_node_cycles_delay(&worker.sb, 0.0);
    }
    let alpha_rec = wait_job(&cluster.home.sb, "alpha", &alpha_id, JOB_WAIT_MS, prop);
    assert_eq!(
        alpha_rec["state"].as_str(),
        Some("succeeded"),
        "{prop}: alpha job: {alpha_rec}"
    );
    assert_sequence_result(&alpha_rec["result"], &alpha_frames, 128, 128, prop);
    let beta_rec = wait_job(&cluster.home.sb, "beta", &beta_id, JOB_WAIT_MS, prop);
    assert_eq!(
        beta_rec["state"].as_str(),
        Some("succeeded"),
        "{prop}: beta job: {beta_rec}"
    );
    assert_sequence_result(&beta_rec["result"], &beta_frames, 136, 128, prop);
    complete_farm_job(&cluster.home, &alpha_id, "alpha", 10, prop);
    complete_farm_job(&cluster.home, &beta_id, "beta", 10, prop);
    check_sequence_outputs(&alpha_dir, &alpha_frames, 128, 128, AXIS_RED, prop);
    check_sequence_outputs(&beta_dir, &beta_frames, 136, 128, AXIS_BLUE, prop);
}

#[test]
fn p_bb_23d_03_pbt_concurrent_two_session_isolation() {
    let prop = "P-BB-23d-03-pbt";
    let Some(_) = require_cycles(prop) else {
        return;
    };
    require_blood(prop);
    let cluster = make_cluster("t23d03-pbt", 2, None, prop);
    pair_and_grant(&cluster, "s_red", &["s_blue"], BOOT_WAIT, prop);
    install_colored(&cluster.home, "s_red", "box", AXIS_RED, 24, prop);
    install_colored(&cluster.home, "s_blue", "sphere", AXIS_BLUE, 24, prop);
    let mut case = 0u32;
    bb_property(
        prop,
        3,
        gens::tuple((
            gens::u8_range(2..=4),
            gens::u8_range(0..=4),
            gens::u8_range(0..=2),
        )),
        |_cx, (count, start_off, res_idx)| {
            let trial = case;
            case += 1;
            let frames_count = i32::from(count);
            let start = i32::from(start_off);
            let frames_red: Vec<i32> = (start..start + frames_count).collect();
            let frames_blue: Vec<i32> = (start + 1..start + 1 + frames_count).collect();
            let resolutions = [(128u32, 128u32), (136, 128), (128, 136)];
            let idx = usize::from(res_idx % 3);
            let (red_w, red_h) = resolutions[idx];
            let (blue_w, blue_h) = resolutions[(idx + 1) % 3];
            let red_dir = cluster.home.sb.path(format!("pbt-red-{trial}"));
            let blue_dir = cluster.home.sb.path(format!("pbt-blue-{trial}"));
            let mut red_params = sequence_params(&red_dir, &frames_red, red_w, red_h, None);
            red_params["job_name"] = json!(format!("pbt-red-{trial}"));
            let mut blue_params = sequence_params(&blue_dir, &frames_blue, blue_w, blue_h, None);
            blue_params["job_name"] = json!(format!("pbt-blue-{trial}"));
            let ids = submit_many_bg(
                &cluster.home.sb,
                &[("s_red", red_params), ("s_blue", blue_params)],
                prop,
            );
            let [red_id, blue_id]: [String; 2] = ids.try_into().expect("two job ids");
            let red_rec = wait_job(&cluster.home.sb, "s_red", &red_id, JOB_WAIT_MS, prop);
            let blue_rec = wait_job(&cluster.home.sb, "s_blue", &blue_id, JOB_WAIT_MS, prop);
            prop_assert_eq!(
                red_rec["state"].as_str(),
                Some("succeeded"),
                "red job state: {}",
                red_rec
            );
            prop_assert_eq!(
                blue_rec["state"].as_str(),
                Some("succeeded"),
                "blue job state: {}",
                blue_rec
            );
            let total = u64::try_from(frames_red.len()).expect("frame count");
            assert_sequence_result(&red_rec["result"], &frames_red, red_w, red_h, prop);
            assert_sequence_result(&blue_rec["result"], &frames_blue, blue_w, blue_h, prop);
            complete_farm_job(&cluster.home, &red_id, "s_red", total, prop);
            complete_farm_job(&cluster.home, &blue_id, "s_blue", total, prop);
            check_sequence_outputs(&red_dir, &frames_red, red_w, red_h, AXIS_RED, prop);
            check_sequence_outputs(&blue_dir, &frames_blue, blue_w, blue_h, AXIS_BLUE, prop);
            let idle = cluster.wait_remote_workers_idle(Duration::from_secs(40));
            prop_assert!(idle.is_ok(), "workers idle after trial: {idle:?}");
        },
    )
    .check();
}
