//! T23-deep p04: cancellation semantics for farm scheduling jobs — concurrent
//! job isolation, foreground CLI signal/disconnect cancellation, queued and
//! FIFO-waiting pinned cancellation, session shutdown release, and repeated
//! cancel/resubmit property testing on stock GPU-free binaries.

use crate::farm_deep_common::*;
use ba_tear_bb::locks::process_alive;
use ba_tear_bb::oracles::{ImageStats, file_sha256};
use ba_tear_bb::{
    FarmCluster, FarmNode, Sandbox, bb_property, require_blood, require_cycles, wait_until_some,
};
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::fs;
use std::os::unix::process::ExitStatusExt;
use std::path::{Path, PathBuf};
use std::time::Duration;
use tear_pbt::prelude::*;

const PROP: &str = "P-BB-23d-04";
const IDLE_WAIT: Duration = Duration::from_secs(30);
const ACTIVE_WAIT: Duration = Duration::from_secs(45);
const CLEAN_WAIT: Duration = Duration::from_secs(10);

fn frame_vec(count: i32) -> Vec<i32> {
    (0..count).collect()
}

fn seq_params(
    out_dir: &Path,
    frames: &[i32],
    width: u32,
    height: u32,
    samples: u32,
    worker: Option<&str>,
) -> Value {
    let mut params = json!({
        "out_dir": path_str(out_dir),
        "frames": frames,
        "width": width,
        "height": height,
        "samples": samples,
        "engine": "CYCLES",
        "device": "CPU",
    });
    if let Some(wid) = worker {
        params["worker"] = json!(wid);
    }
    params
}

fn job_status(sb: &Sandbox, session: &str, job_id: &str, prop: &str) -> Value {
    let out = sb
        .ba_json(session, "job.status", &json!({"job_id": job_id}))
        .unwrap_or_else(|error| panic!("{prop}: job.status {job_id}: {error:#}"));
    ok_json(&out, prop)
}

fn wait_job_status(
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
            let value = job_status(sb, session, job_id, prop);
            last = value.to_string();
            pred(&value).then_some(value)
        },
    )
    .unwrap_or_else(|error| panic!("{prop}: job {job_id}: {error:#}; last={last}"))
}

fn wait_worker_idle_empty(home: &FarmNode, wid: &str, timeout: Duration, prop: &str) {
    wait_worker_state(
        home,
        wid,
        timeout,
        &format!("worker {wid} idle with no leases or waiters"),
        prop,
        |worker| {
            worker.is_some_and(|row| {
                row["state"] == json!("idle")
                    && row["leased"].as_array().is_some_and(Vec::is_empty)
                    && row["waiting"] == json!(0)
                    && row["queue"].as_array().is_some_and(Vec::is_empty)
            })
        },
    );
}

fn assert_clean_nodes(cluster: &FarmCluster, prop: &str) {
    for worker in &cluster.workers {
        assert_no_render_children(worker, CLEAN_WAIT, prop);
    }
    assert_no_render_children(&cluster.home, CLEAN_WAIT, prop);
}

fn snapshot_dir(dir: &Path) -> BTreeMap<String, String> {
    let mut out = BTreeMap::new();
    let Ok(entries) = fs::read_dir(dir) else {
        return out;
    };
    for entry in entries.flatten() {
        let name = entry.file_name().to_string_lossy().into_owned();
        let path = entry.path();
        if path.is_file() {
            let hash = file_sha256(&path)
                .unwrap_or_else(|error| panic!("hash {}: {error:#}", path.display()));
            out.insert(name, hash);
        } else {
            out.insert(name, "<non-file>".to_owned());
        }
    }
    out
}

fn read_sidecar(out_dir: &Path, expected_frames: &[i32], prop: &str) -> usize {
    let path = out_dir.join(RESUME_SIDECAR);
    let bytes = fs::read(&path)
        .unwrap_or_else(|error| panic!("{prop}: missing resume sidecar {}: {error}", path.display()));
    assert!(
        bytes.len() >= 44 && &bytes[..8] == b"BARS0001",
        "{prop}: invalid resume sidecar header in {}",
        path.display()
    );
    let count = u32::from_le_bytes(bytes[40..44].try_into().expect("sidecar count bytes"))
        as usize;
    assert_eq!(
        bytes.len(),
        44 + count * 4,
        "{prop}: resume sidecar payload length for count {count}"
    );
    let mut listed = Vec::with_capacity(count);
    for chunk in bytes[44..].as_chunks::<4>().0 {
        let frame = i32::from_le_bytes(*chunk);
        assert!(
            expected_frames.contains(&frame),
            "{prop}: resume sidecar lists unexpected frame {frame}"
        );
        listed.push(frame);
    }
    listed.sort_unstable();
    let before = listed.len();
    listed.dedup();
    assert_eq!(listed.len(), before, "{prop}: resume sidecar lists duplicate frames");
    assert_eq!(listed.len(), count, "{prop}: resume sidecar frame count mismatch");
    count
}

fn assert_partial_output(
    out_dir: &Path,
    frames: &[i32],
    width: u32,
    height: u32,
    prop: &str,
) -> BTreeMap<String, String> {
    let entries = dir_entries(out_dir);
    assert_no_temp(&entries, prop);
    assert!(
        !entries.is_empty(),
        "{prop}: partial output dir {} is empty",
        out_dir.display()
    );
    assert!(
        entries.iter().any(|name| name == RESUME_SIDECAR),
        "{prop}: partial output dir {} missing resume sidecar: {entries:?}",
        out_dir.display()
    );
    let mut pngs = BTreeMap::new();
    for name in &entries {
        if name == RESUME_SIDECAR {
            continue;
        }
        let Some(frame_text) = name
            .strip_prefix("frame_")
            .and_then(|rest| rest.strip_suffix(".png"))
        else {
            panic!("{prop}: unexpected output entry {name} in {entries:?}");
        };
        let frame: i32 = frame_text
            .parse()
            .unwrap_or_else(|error| panic!("{prop}: invalid frame file name {name}: {error}"));
        assert!(
            frames.contains(&frame),
            "{prop}: unexpected frame {frame} in {entries:?}"
        );
        let path = out_dir.join(name);
        check_png(&path, width, height, prop);
        let hash = file_sha256(&path)
            .unwrap_or_else(|error| panic!("{prop}: hash {}: {error:#}", path.display()));
        pngs.insert(name.clone(), hash);
    }
    assert!(
        !pngs.is_empty(),
        "{prop}: partial output has no frame PNGs: {entries:?}"
    );
    let sidecar_count = read_sidecar(out_dir, frames, prop);
    assert_eq!(
        sidecar_count,
        pngs.len(),
        "{prop}: resume sidecar count {sidecar_count} does not match {} committed PNGs",
        pngs.len()
    );
    pngs
}

fn assert_tint(stats: &ImageStats, dominant: usize, label: &str, prop: &str) {
    for (other, &value) in stats.mean_rgb.iter().enumerate() {
        if other == dominant {
            continue;
        }
        assert!(
            stats.mean_rgb[dominant] > value * 1.18 && stats.mean_rgb[dominant] > value + 15.0,
            "{prop}: {label}: channel {dominant} is not dominant over {other}: mean_rgb={:?}",
            stats.mean_rgb
        );
    }
}

/// P-BB-23d-04: cancelling one pinned job on worker A while a concurrent pinned
/// job renders on worker B must leave B's frames, worker state, and child
/// processes intact; A's cancelled output must freeze with zero late frames,
/// and the same session must still render a follow-up sequence.
#[test]
fn p_bb_23d_04_cancel_job_a_leaves_concurrent_job_b_intact() {
    let Some(real) = require_cycles(PROP) else {
        return;
    };
    require_blood(PROP);
    let slow = SlowCyclesRuntime::new(&real, 0.0, "t23d04-conc").expect("slow cycles runtime");
    let cluster = FarmCluster::with_config(
        "t23d04-conc",
        2,
        json!({"loopback": true, "device": "CPU"}),
        Some(slow.bins.clone()),
    )
    .expect("farm cluster");
    cluster
        .pair_all("filmA", BOOT_WAIT)
        .unwrap_or_else(|error| panic!("{PROP}: pair filmA: {error:#}"));
    cluster
        .pair_all("filmB", BOOT_WAIT)
        .unwrap_or_else(|error| panic!("{PROP}: pair filmB: {error:#}"));
    install_scene(
        &cluster.home.sb,
        "filmA",
        PROP,
        &colored_scene_blood("box", 0.9, 0.12, 0.12, 9),
    );
    install_scene(
        &cluster.home.sb,
        "filmB",
        PROP,
        &colored_scene_blood("box", 0.12, 0.16, 0.9, 3),
    );
    for worker in &cluster.workers {
        set_node_cycles_delay(&worker.sb, 0.5);
    }
    let wid_a = cluster.worker_ids[0].clone();
    let wid_b = cluster.worker_ids[1].clone();
    let frames_a = frame_vec(10);
    let frames_b = frame_vec(4);
    let out_a = cluster.home.sb.path("conc-a");
    let out_b = cluster.home.sb.path("conc-b");
    let a_id = submit_bg_sequence(
        &cluster.home.sb,
        "filmA",
        seq_params(&out_a, &frames_a, 128, 128, 2, Some(&wid_a)),
        PROP,
    );
    let b_id = submit_bg_sequence(
        &cluster.home.sb,
        "filmB",
        seq_params(&out_b, &frames_b, 128, 128, 2, Some(&wid_b)),
        PROP,
    );
    wait_until_some(
        ACTIVE_WAIT,
        Duration::from_millis(40),
        "concurrent pinned renders active on both workers",
        || {
            let status = cluster.home.status().ok()?;
            let job_a = farm_job(&status, &a_id)?;
            let job_b = farm_job(&status, &b_id)?;
            let worker_a = farm_worker(&status, &wid_a)?;
            let worker_b = farm_worker(&status, &wid_b)?;
            let a_active = job_a["stage"] == json!("render")
                && job_a["total"] == json!(10)
                && job_a["verified"].as_u64().is_some_and(|verified| verified >= 1)
                && worker_a["leased"]
                    .as_array()
                    .is_some_and(|leased| !leased.is_empty());
            let b_active = job_b["stage"] == json!("render")
                && worker_b["leased"]
                    .as_array()
                    .is_some_and(|leased| !leased.is_empty());
            let a_png = dir_entries(&out_a).iter().any(|name| name.ends_with(".png"));
            (a_active && b_active && a_png).then_some(())
        },
    )
    .unwrap_or_else(|error| {
        panic!(
            "{PROP}: concurrent renders never became active: {error:#}\n{}",
            cluster.home.dump_logs()
        )
    });

    let cancel_a = cancel_job(&cluster.home.sb, "filmA", &a_id, PROP);
    assert_eq!(
        cancel_a["job_id"].as_str(),
        Some(a_id.as_str()),
        "{PROP}: cancel result: {cancel_a}"
    );
    assert_eq!(
        cancel_a["cancelled"].as_bool(),
        Some(true),
        "{PROP}: cancel running job A: {cancel_a}"
    );
    assert_eq!(
        cancel_a["state"].as_str(),
        Some("running"),
        "{PROP}: cancel A immediate state: {cancel_a}"
    );
    let terminal_a = wait_job(&cluster.home.sb, "filmA", &a_id, 30_000, PROP);
    assert_eq!(
        terminal_a["timed_out"],
        json!(false),
        "{PROP}: A job.wait result: {terminal_a}"
    );
    assert_eq!(
        terminal_a["state"].as_str(),
        Some("cancelled"),
        "{PROP}: A terminal state: {terminal_a}"
    );
    assert_eq!(
        terminal_a["error"]["code"].as_str(),
        Some("JOB_CANCELLED"),
        "{PROP}: A terminal error: {terminal_a}"
    );
    assert!(
        terminal_a["error"]["fix_hint"]
            .as_str()
            .is_some_and(|hint| !hint.is_empty()),
        "{PROP}: cancelled A missing fix_hint: {terminal_a}"
    );
    let snap_a = snapshot_dir(&out_a);
    assert_no_temp(&snap_a.keys().cloned().collect::<Vec<_>>(), PROP);
    assert!(
        snap_a.keys().any(|name| name.ends_with(".png")),
        "{PROP}: cancelled A left no PNG snapshot: {snap_a:?}"
    );

    for worker in &cluster.workers {
        set_node_cycles_delay(&worker.sb, 0.0);
    }
    let terminal_b = wait_job(&cluster.home.sb, "filmB", &b_id, 60_000, PROP);
    assert_eq!(
        terminal_b["timed_out"],
        json!(false),
        "{PROP}: B job.wait result: {terminal_b}"
    );
    assert_eq!(
        terminal_b["state"].as_str(),
        Some("succeeded"),
        "{PROP}: B must finish untouched: {terminal_b}"
    );
    assert_eq!(
        terminal_b["cancel_requested"].as_bool(),
        Some(false),
        "{PROP}: B cancel flag: {terminal_b}"
    );
    assert_eq!(
        terminal_b["result"]["frames_rendered"].as_u64(),
        Some(4),
        "{PROP}: B result: {terminal_b}"
    );
    let farm_a = wait_farm_job(
        &cluster.home,
        Duration::from_secs(20),
        "farm job A cancelled",
        PROP,
        |job| {
            job["job"] == json!(a_id)
                && job["session"] == json!("filmA")
                && job["stage"] == json!("cancelled")
        },
    );
    let verified_a = farm_a["verified"].as_u64().unwrap_or(0);
    assert!(
        (1..10).contains(&verified_a),
        "{PROP}: farm A cancelled verified: {farm_a}"
    );
    let farm_b = wait_farm_job(
        &cluster.home,
        Duration::from_secs(20),
        "farm job B complete",
        PROP,
        |job| {
            job["job"] == json!(b_id)
                && job["session"] == json!("filmB")
                && job["stage"] == json!("complete")
                && job["verified"] == json!(4)
                && job["total"] == json!(4)
                && job["home_frames"] == json!(0)
                && job["lanes"].as_array().is_some_and(|lanes| {
                    lanes
                        .iter()
                        .any(|lane| lane["id"] == json!(wid_b) && lane["verified"] == json!(4))
                })
        },
    );
    assert_eq!(
        farm_b["in_flight"].as_u64(),
        Some(0),
        "{PROP}: B farm in_flight: {farm_b}"
    );

    wait_worker_idle_empty(&cluster.home, &wid_a, IDLE_WAIT, PROP);
    wait_worker_idle_empty(&cluster.home, &wid_b, IDLE_WAIT, PROP);
    assert_clean_nodes(&cluster, PROP);

    assert_files(&out_b, &frame_names(&frames_b, "png"), PROP);
    for frame in &frames_b {
        let path = out_b.join(format!("frame_{frame:04}.png"));
        let stats = check_png(&path, 128, 128, PROP);
        assert_tint(&stats, 2, &format!("job B frame {frame}"), PROP);
    }

    assert_eq!(
        snapshot_dir(&out_a),
        snap_a,
        "{PROP}: cancelled job A wrote late frames after cancellation"
    );
    let entries_a = dir_entries(&out_a);
    assert_no_temp(&entries_a, PROP);
    let pngs_a = assert_partial_output(&out_a, &frames_a, 128, 128, PROP);
    let committed_a = u64::try_from(pngs_a.len()).expect("A png count");
    assert!(
        committed_a <= verified_a,
        "{PROP}: A committed {committed_a} > verified {verified_a}"
    );
    assert!(
        pngs_a.len() < frames_a.len(),
        "{PROP}: A must not finish all frames after cancel: {pngs_a:?}"
    );
    for name in pngs_a.keys() {
        let stats = check_png(&out_a.join(name), 128, 128, PROP);
        assert_tint(&stats, 0, name, PROP);
    }

    let follow_frames = frame_vec(2);
    let out_follow = cluster.home.sb.path("conc-a-followup");
    let follow_params = seq_params(&out_follow, &follow_frames, 64, 48, 1, Some(&wid_a));
    let follow = ok_json(
        &cluster
            .home
            .sb
            .ba_json("filmA", "render.sequence", &follow_params)
            .expect("follow-up render on filmA"),
        PROP,
    );
    assert_eq!(
        follow["frames_rendered"].as_u64(),
        Some(2),
        "{PROP}: follow-up result: {follow}"
    );
    assert_eq!(
        follow["frame_count"].as_u64(),
        Some(2),
        "{PROP}: follow-up result: {follow}"
    );
    assert_files(&out_follow, &frame_names(&follow_frames, "png"), PROP);
    for frame in &follow_frames {
        let path = out_follow.join(format!("frame_{frame:04}.png"));
        let stats = check_png(&path, 64, 48, PROP);
        assert_tint(&stats, 0, &format!("follow-up frame {frame}"), PROP);
    }
    let follow_job = wait_farm_job(
        &cluster.home,
        Duration::from_secs(20),
        "follow-up farm job complete",
        PROP,
        |job| {
            job["session"] == json!("filmA")
                && job["job"].is_null()
                && job["stage"] == json!("complete")
                && job["verified"] == json!(2)
                && job["total"] == json!(2)
                && job["home_frames"] == json!(0)
                && job["lanes"].as_array().is_some_and(|lanes| {
                    lanes
                        .iter()
                        .any(|lane| lane["id"] == json!(wid_a) && lane["verified"] == json!(2))
                })
        },
    );
    assert_eq!(
        follow_job["in_flight"].as_u64(),
        Some(0),
        "{PROP}: follow-up farm in_flight: {follow_job}"
    );
    wait_worker_idle_empty(&cluster.home, &wid_a, IDLE_WAIT, PROP);
    assert_clean_nodes(&cluster, PROP);
    assert_eq!(
        snapshot_dir(&out_a),
        snap_a,
        "{PROP}: cancelled job A output changed after follow-up render"
    );
}

/// P-BB-23d-04: SIGINT and SIGKILL of a foreground pinned render CLI terminate
/// the client by signal, cancel the foreground render with its partial frames
/// preserved, release the worker lease and render children, and leave the
/// session/worker healthy enough for a full follow-up pinned sequence.
#[test]
fn p_bb_23d_04_sigint_and_sigkill_foreground_cli_cancels_and_releases() {
    let Some(real) = require_cycles(PROP) else {
        return;
    };
    require_blood(PROP);
    let slow = SlowCyclesRuntime::new(&real, 0.0, "t23d04-sig").expect("slow cycles runtime");
    let cluster = FarmCluster::with_config(
        "t23d04-sig",
        1,
        json!({"loopback": true, "device": "CPU"}),
        Some(slow.bins.clone()),
    )
    .expect("farm cluster");
    for session in ["sigint-film", "sigkill-film"] {
        cluster
            .pair_all(session, BOOT_WAIT)
            .unwrap_or_else(|error| {
                panic!(
                    "{PROP}: pair {session}: {error:#}\n{}",
                    cluster.home.dump_logs()
                )
            });
        install_scene(
            &cluster.home.sb,
            session,
            PROP,
            &colored_scene_blood("box", 0.85, 0.2, 0.15, 9),
        );
    }
    let wid = cluster.worker_ids[0].clone();
    let frames = frame_vec(10);
    let mut snaps: Vec<(PathBuf, BTreeMap<String, String>)> = Vec::new();
    for (signal, session, tag) in [
        (libc::SIGINT, "sigint-film", "sigint"),
        (libc::SIGKILL, "sigkill-film", "sigkill"),
    ] {
        set_node_cycles_delay(&cluster.workers[0].sb, 0.6);
        wait_worker_idle_empty(&cluster.home, &wid, IDLE_WAIT, PROP);
        let out_dir = cluster.home.sb.path(format!("{tag}-out"));
        let params = seq_params(&out_dir, &frames, 128, 128, 2, Some(&wid));
        let payload = params.to_string();
        let mut cmd = cluster.home.sb.ba_cmd();
        cmd.arg("--session")
            .arg(session)
            .args(["render.sequence", "--json", &payload]);
        let mut cli = ChildGuard::spawn(cmd, &cluster.home.sb.logs_dir, &format!("fg-{tag}"))
            .unwrap_or_else(|error| panic!("{PROP}: {tag}: spawn foreground ba: {error:#}"));
        wait_until_some(
            ACTIVE_WAIT,
            Duration::from_millis(40),
            &format!("{tag}: foreground render active with worker lease"),
            || {
                let status = cluster.home.status().ok()?;
                let worker = farm_worker(&status, &wid)?;
                let job = status
                    .pointer("/farm/jobs")
                    .and_then(Value::as_array)?
                    .iter()
                    .find(|row| {
                        row["session"] == json!(session)
                            && row["job"].is_null()
                            && row["stage"] == json!("render")
                    })?;
                let active = job["verified"]
                    .as_u64()
                    .is_some_and(|verified| (1..10).contains(&verified))
                    && job["total"] == json!(10)
                    && worker["leased"]
                        .as_array()
                        .is_some_and(|leased| !leased.is_empty());
                let pngs = dir_entries(&out_dir)
                    .into_iter()
                    .filter(|name| name.ends_with(".png"))
                    .count();
                (active && pngs >= 1).then_some(())
            },
        )
        .unwrap_or_else(|error| {
            panic!(
                "{PROP}: {tag}: foreground render never became active: {error:#}\n{}",
                cluster.home.dump_logs()
            )
        });
        let listed = ok_json(
            &cluster
                .home
                .sb
                .ba_json(session, "job.list", &json!({}))
                .expect("job.list"),
            PROP,
        );
        assert_eq!(
            listed["count"].as_u64(),
            Some(0),
            "{PROP}: {tag}: foreground render must not create a job record: {listed}"
        );
        assert_eq!(
            listed["total"].as_u64(),
            Some(0),
            "{PROP}: {tag}: foreground render job history: {listed}"
        );
        let cli_pid = cli.pid;
        assert!(
            cli.signal(signal),
            "{PROP}: {tag}: signal CLI pid {cli_pid}"
        );
        let status = cli
            .wait_exit(Duration::from_secs(10))
            .unwrap_or_else(|error| panic!("{PROP}: {tag}: wait CLI exit: {error:#}"));
        assert_eq!(
            status.signal(),
            Some(signal),
            "{PROP}: {tag}: CLI must terminate by signal {signal}, status={status:?}"
        );
        let farm_cancelled = wait_farm_job(
            &cluster.home,
            Duration::from_secs(20),
            &format!("{tag}: foreground farm job cancelled"),
            PROP,
            |row| {
                row["session"] == json!(session)
                    && row["job"].is_null()
                    && row["stage"] == json!("cancelled")
            },
        );
        let verified = farm_cancelled["verified"].as_u64().unwrap_or(0);
        assert!(
            (1..10).contains(&verified),
            "{PROP}: {tag}: cancelled foreground verified: {farm_cancelled}"
        );
        wait_worker_idle_empty(&cluster.home, &wid, IDLE_WAIT, PROP);
        assert_clean_nodes(&cluster, PROP);
        let pngs = assert_partial_output(&out_dir, &frames, 128, 128, PROP);
        let committed = u64::try_from(pngs.len()).expect("partial png count");
        assert!(
            committed <= verified,
            "{PROP}: {tag}: committed {committed} > verified {verified}"
        );
        assert!(
            pngs.len() < frames.len(),
            "{PROP}: {tag}: CLI disconnect must not finish all 10 frames: {pngs:?}"
        );
        let snapshot = snapshot_dir(&out_dir);
        snaps.push((out_dir, snapshot));
    }

    set_node_cycles_delay(&cluster.workers[0].sb, 0.0);
    wait_worker_idle_empty(&cluster.home, &wid, IDLE_WAIT, PROP);
    let follow_frames = frame_vec(2);
    let out_follow = cluster.home.sb.path("sig-followup");
    let follow_params = seq_params(&out_follow, &follow_frames, 64, 48, 1, Some(&wid));
    let follow = ok_json(
        &cluster
            .home
            .sb
            .ba_json("sigkill-film", "render.sequence", &follow_params)
            .expect("follow-up pinned render.sequence"),
        PROP,
    );
    assert_eq!(
        follow["frames_rendered"].as_u64(),
        Some(2),
        "{PROP}: follow-up result: {follow}"
    );
    assert_eq!(
        follow["frame_count"].as_u64(),
        Some(2),
        "{PROP}: follow-up result: {follow}"
    );
    assert_files(&out_follow, &frame_names(&follow_frames, "png"), PROP);
    for frame in &follow_frames {
        check_png(
            &out_follow.join(format!("frame_{frame:04}.png")),
            64,
            48,
            PROP,
        );
    }
    let follow_job = wait_farm_job(
        &cluster.home,
        Duration::from_secs(20),
        "follow-up foreground farm job complete",
        PROP,
        |row| {
            row["session"] == json!("sigkill-film")
                && row["job"].is_null()
                && row["stage"] == json!("complete")
                && row["verified"] == json!(2)
                && row["total"] == json!(2)
                && row["home_frames"] == json!(0)
                && row["lanes"].as_array().is_some_and(|lanes| {
                    lanes
                        .iter()
                        .any(|lane| lane["id"] == json!(wid) && lane["verified"] == json!(2))
                })
        },
    );
    assert_eq!(
        follow_job["in_flight"].as_u64(),
        Some(0),
        "{PROP}: follow-up farm in_flight: {follow_job}"
    );
    wait_worker_idle_empty(&cluster.home, &wid, IDLE_WAIT, PROP);
    assert_clean_nodes(&cluster, PROP);
    for (dir, snapshot) in &snaps {
        assert_eq!(
            snapshot_dir(dir),
            *snapshot,
            "{PROP}: cancelled foreground output {} changed after follow-up render",
            dir.display()
        );
    }
}

/// P-BB-23d-04: cancelling a queued same-session job before it starts never
/// dispatches it, and cancelling a pinned job waiting at the head of a worker's
/// FIFO queue withdraws its ticket immediately so the next waiter completes
/// after the active job.
#[test]
fn p_bb_23d_04_cancel_queued_same_session_and_waiting_pinned_fifo() {
    let Some(real) = require_cycles(PROP) else {
        return;
    };
    require_blood(PROP);
    let slow = SlowCyclesRuntime::new(&real, 0.0, "t23d04-fifo").expect("slow cycles runtime");
    let cluster = FarmCluster::with_config(
        "t23d04-fifo",
        1,
        json!({"loopback": true, "device": "CPU"}),
        Some(slow.bins.clone()),
    )
    .expect("farm cluster");
    for session in ["filmA", "filmB", "filmC"] {
        cluster
            .pair_all(session, BOOT_WAIT)
            .unwrap_or_else(|error| {
                panic!(
                    "{PROP}: pair {session}: {error:#}\n{}",
                    cluster.home.dump_logs()
                )
            });
    }
    let scene = colored_scene_blood("box", 0.8, 0.25, 0.2, 5);
    for session in ["filmA", "filmB", "filmC"] {
        install_scene(&cluster.home.sb, session, PROP, &scene);
    }
    set_node_cycles_delay(&cluster.workers[0].sb, 0.6);
    let wid = cluster.worker_ids[0].clone();
    let frames_a = frame_vec(6);
    let frames_b = frame_vec(4);
    let frames_c = frame_vec(2);
    let out_a = cluster.home.sb.path("fifo-a");
    let out_b = cluster.home.sb.path("fifo-b");
    let out_c = cluster.home.sb.path("fifo-c");
    let out_d = cluster.home.sb.path("fifo-d-queued");
    let a_id = submit_bg_sequence(
        &cluster.home.sb,
        "filmA",
        seq_params(&out_a, &frames_a, 128, 128, 2, Some(&wid)),
        PROP,
    );
    wait_until_some(
        ACTIVE_WAIT,
        Duration::from_millis(40),
        "pinned job A active on W0",
        || {
            let status = cluster.home.status().ok()?;
            let job = farm_job(&status, &a_id)?;
            let worker = farm_worker(&status, &wid)?;
            (job["stage"] == json!("render")
                && worker["state"] == json!("rendering")
                && worker["leased"]
                    .as_array()
                    .is_some_and(|leased| !leased.is_empty()))
            .then_some(())
        },
    )
    .unwrap_or_else(|error| {
        panic!(
            "{PROP}: job A never became active: {error:#}\n{}",
            cluster.home.dump_logs()
        )
    });

    let d_frames = frame_vec(2);
    let d_id = submit_bg_sequence(
        &cluster.home.sb,
        "filmA",
        seq_params(&out_d, &d_frames, 64, 48, 1, Some(&wid)),
        PROP,
    );
    let d_queued = wait_job_status(
        &cluster.home.sb,
        "filmA",
        &d_id,
        Duration::from_secs(10),
        PROP,
        |record| record["state"].as_str() == Some("queued"),
    );
    assert_eq!(
        d_queued["stage"].as_str(),
        Some("queued"),
        "{PROP}: same-session job D stage: {d_queued}"
    );
    assert_eq!(
        d_queued["queue_position"],
        json!(0),
        "{PROP}: same-session job D queue_position: {d_queued}"
    );
    assert!(
        d_queued["started_at"].is_null(),
        "{PROP}: queued job D must not have started: {d_queued}"
    );
    let status_queued = cluster.home.status().expect("status while D queued");
    assert!(
        farm_job(&status_queued, &d_id).is_none(),
        "{PROP}: queued D must not reach farm: {status_queued}"
    );
    let worker_queued = farm_worker(&status_queued, &wid).expect("worker while D queued");
    assert_eq!(
        worker_queued["waiting"],
        json!(0),
        "{PROP}: queued same-session job D must not enter worker FIFO: {worker_queued}"
    );
    assert!(
        dir_entries(&out_d).is_empty(),
        "{PROP}: queued D wrote output files"
    );
    let d_cancel = cancel_job(&cluster.home.sb, "filmA", &d_id, PROP);
    assert_eq!(
        d_cancel["job_id"].as_str(),
        Some(d_id.as_str()),
        "{PROP}: queued D cancel result: {d_cancel}"
    );
    assert_eq!(
        d_cancel["cancelled"].as_bool(),
        Some(true),
        "{PROP}: queued D cancel result: {d_cancel}"
    );
    assert_eq!(
        d_cancel["state"].as_str(),
        Some("cancelled"),
        "{PROP}: queued D cancel result: {d_cancel}"
    );
    let d_terminal = wait_job(&cluster.home.sb, "filmA", &d_id, 15_000, PROP);
    assert_eq!(
        d_terminal["state"].as_str(),
        Some("cancelled"),
        "{PROP}: queued D terminal: {d_terminal}"
    );
    assert_eq!(
        d_terminal["cancel_requested"].as_bool(),
        Some(true),
        "{PROP}: queued D cancel_requested: {d_terminal}"
    );
    assert!(
        d_terminal["started_at"].is_null(),
        "{PROP}: queued D started_at: {d_terminal}"
    );
    assert!(
        d_terminal["finished_at"].as_f64().is_some(),
        "{PROP}: queued D finished_at: {d_terminal}"
    );
    assert!(
        d_terminal["result"].is_null(),
        "{PROP}: queued D result: {d_terminal}"
    );
    assert_eq!(
        d_terminal["error"]["code"].as_str(),
        Some("JOB_CANCELLED"),
        "{PROP}: queued D error: {d_terminal}"
    );
    assert!(
        d_terminal["error"]["message"]
            .as_str()
            .is_some_and(|m| !m.is_empty()),
        "{PROP}: queued D error message: {d_terminal}"
    );
    assert!(
        d_terminal["error"]["fix_hint"]
            .as_str()
            .is_some_and(|hint| !hint.is_empty()),
        "{PROP}: queued D missing fix_hint: {d_terminal}"
    );
    let status_after_d = cluster.home.status().expect("status after D cancel");
    assert!(
        farm_job(&status_after_d, &d_id).is_none(),
        "{PROP}: cancelled queued D reached farm: {status_after_d}"
    );
    assert!(
        dir_entries(&out_d).is_empty(),
        "{PROP}: cancelled queued D wrote frames"
    );

    let b_id = submit_bg_sequence(
        &cluster.home.sb,
        "filmB",
        seq_params(&out_b, &frames_b, 128, 128, 2, Some(&wid)),
        PROP,
    );
    wait_until_some(
        Duration::from_secs(20),
        Duration::from_millis(40),
        "job B waiting at head of worker FIFO",
        || {
            let status = cluster.home.status().ok()?;
            let worker = farm_worker(&status, &wid)?;
            (worker["waiting"] == json!(1)
                && worker["queue"] == json!([{"position": 1, "session": "filmB"}]))
            .then_some(())
        },
    )
    .unwrap_or_else(|error| {
        panic!(
            "{PROP}: job B never queued behind A: {error:#}\n{}",
            cluster.home.dump_logs()
        )
    });
    let b_waiting = wait_job_status(
        &cluster.home.sb,
        "filmB",
        &b_id,
        Duration::from_secs(20),
        PROP,
        |record| {
            record["state"].as_str() == Some("running")
                && record["stage"].as_str() == Some("waiting_for_worker")
        },
    );
    assert_eq!(
        b_waiting["cancel_requested"].as_bool(),
        Some(false),
        "{PROP}: waiting B record: {b_waiting}"
    );
    let status_b = cluster.home.status().expect("status while B queued");
    assert!(
        farm_job(&status_b, &b_id).is_none(),
        "{PROP}: waiting B must not have a farm row: {status_b}"
    );
    assert!(
        dir_entries(&out_b).is_empty(),
        "{PROP}: waiting B wrote output files"
    );

    let c_id = submit_bg_sequence(
        &cluster.home.sb,
        "filmC",
        seq_params(&out_c, &frames_c, 128, 128, 2, Some(&wid)),
        PROP,
    );
    wait_until_some(
        Duration::from_secs(20),
        Duration::from_millis(40),
        "job C queued behind B in worker FIFO",
        || {
            let status = cluster.home.status().ok()?;
            let worker = farm_worker(&status, &wid)?;
            (worker["waiting"] == json!(2)
                && worker["queue"]
                    == json!([
                        {"position": 1, "session": "filmB"},
                        {"position": 2, "session": "filmC"}
                    ]))
            .then_some(())
        },
    )
    .unwrap_or_else(|error| {
        panic!(
            "{PROP}: job C never queued behind B: {error:#}\n{}",
            cluster.home.dump_logs()
        )
    });
    let c_waiting = wait_job_status(
        &cluster.home.sb,
        "filmC",
        &c_id,
        Duration::from_secs(20),
        PROP,
        |record| {
            record["state"].as_str() == Some("running")
                && record["stage"].as_str() == Some("waiting_for_worker")
        },
    );
    assert_eq!(
        c_waiting["cancel_requested"].as_bool(),
        Some(false),
        "{PROP}: waiting C record: {c_waiting}"
    );

    let b_cancel = cancel_job(&cluster.home.sb, "filmB", &b_id, PROP);
    assert_eq!(
        b_cancel["job_id"].as_str(),
        Some(b_id.as_str()),
        "{PROP}: waiting B cancel result: {b_cancel}"
    );
    assert_eq!(
        b_cancel["cancelled"].as_bool(),
        Some(true),
        "{PROP}: waiting B cancel result: {b_cancel}"
    );
    assert_eq!(
        b_cancel["state"].as_str(),
        Some("running"),
        "{PROP}: waiting B cancel result: {b_cancel}"
    );
    let b_terminal = wait_job(&cluster.home.sb, "filmB", &b_id, 30_000, PROP);
    assert_eq!(
        b_terminal["timed_out"],
        json!(false),
        "{PROP}: waiting B terminal: {b_terminal}"
    );
    assert_eq!(
        b_terminal["state"].as_str(),
        Some("cancelled"),
        "{PROP}: waiting B terminal: {b_terminal}"
    );
    assert_eq!(
        b_terminal["error"]["code"].as_str(),
        Some("JOB_CANCELLED"),
        "{PROP}: waiting B error: {b_terminal}"
    );
    assert!(
        b_terminal["error"]["message"]
            .as_str()
            .is_some_and(|message| !message.is_empty()),
        "{PROP}: waiting B missing cancel message: {b_terminal}"
    );
    wait_until_some(
        Duration::from_secs(8),
        Duration::from_millis(40),
        "cancelled waiter B withdrawn from worker FIFO",
        || {
            let status = cluster.home.status().ok()?;
            let worker = farm_worker(&status, &wid)?;
            (worker["waiting"] == json!(1)
                && worker["queue"] == json!([{"position": 1, "session": "filmC"}]))
            .then_some(())
        },
    )
    .unwrap_or_else(|error| {
        panic!(
            "{PROP}: cancelled waiter B did not withdraw promptly: {error:#}\n{}",
            cluster.home.dump_logs()
        )
    });
    let status_after_b = cluster.home.status().expect("status after B cancel");
    assert!(
        farm_job(&status_after_b, &b_id).is_none(),
        "{PROP}: cancelled waiter B reached farm: {status_after_b}"
    );
    assert!(
        dir_entries(&out_b).is_empty(),
        "{PROP}: cancelled waiter B wrote frames"
    );

    set_node_cycles_delay(&cluster.workers[0].sb, 0.0);
    let a_terminal = wait_job(&cluster.home.sb, "filmA", &a_id, 60_000, PROP);
    assert_eq!(
        a_terminal["timed_out"],
        json!(false),
        "{PROP}: job A terminal: {a_terminal}"
    );
    assert_eq!(
        a_terminal["state"].as_str(),
        Some("succeeded"),
        "{PROP}: job A terminal: {a_terminal}"
    );
    assert_eq!(
        a_terminal["result"]["frames_rendered"].as_u64(),
        Some(6),
        "{PROP}: job A result: {a_terminal}"
    );
    let c_terminal = wait_job(&cluster.home.sb, "filmC", &c_id, 60_000, PROP);
    assert_eq!(
        c_terminal["timed_out"],
        json!(false),
        "{PROP}: job C terminal: {c_terminal}"
    );
    assert_eq!(
        c_terminal["state"].as_str(),
        Some("succeeded"),
        "{PROP}: job C terminal after B withdrawn: {c_terminal}"
    );
    assert_eq!(
        c_terminal["result"]["frames_rendered"].as_u64(),
        Some(2),
        "{PROP}: job C result: {c_terminal}"
    );
    let farm_a = wait_farm_job(
        &cluster.home,
        Duration::from_secs(20),
        "job A farm complete",
        PROP,
        |row| {
            row["job"] == json!(a_id)
                && row["session"] == json!("filmA")
                && row["stage"] == json!("complete")
                && row["verified"] == json!(6)
                && row["total"] == json!(6)
                && row["home_frames"] == json!(0)
                && row["lanes"].as_array().is_some_and(|lanes| {
                    lanes
                        .iter()
                        .any(|lane| lane["id"] == json!(wid) && lane["verified"] == json!(6))
                })
        },
    );
    assert_eq!(
        farm_a["in_flight"].as_u64(),
        Some(0),
        "{PROP}: job A farm in_flight: {farm_a}"
    );
    let farm_c = wait_farm_job(
        &cluster.home,
        Duration::from_secs(20),
        "job C farm complete after B withdrawn",
        PROP,
        |row| {
            row["job"] == json!(c_id)
                && row["session"] == json!("filmC")
                && row["stage"] == json!("complete")
                && row["verified"] == json!(2)
                && row["total"] == json!(2)
                && row["home_frames"] == json!(0)
                && row["lanes"].as_array().is_some_and(|lanes| {
                    lanes
                        .iter()
                        .any(|lane| lane["id"] == json!(wid) && lane["verified"] == json!(2))
                })
        },
    );
    assert_eq!(
        farm_c["in_flight"].as_u64(),
        Some(0),
        "{PROP}: job C farm in_flight: {farm_c}"
    );

    assert_files(&out_a, &frame_names(&frames_a, "png"), PROP);
    for frame in &frames_a {
        check_png(
            &out_a.join(format!("frame_{frame:04}.png")),
            128,
            128,
            PROP,
        );
    }
    assert_files(&out_c, &frame_names(&frames_c, "png"), PROP);
    for frame in &frames_c {
        check_png(
            &out_c.join(format!("frame_{frame:04}.png")),
            128,
            128,
            PROP,
        );
    }
    assert!(
        dir_entries(&out_b).is_empty(),
        "{PROP}: cancelled waiter B directory is not empty"
    );
    assert!(
        dir_entries(&out_d).is_empty(),
        "{PROP}: cancelled queued D directory is not empty"
    );
    let final_status = cluster.home.status().expect("final status");
    assert!(
        farm_job(&final_status, &b_id).is_none(),
        "{PROP}: B farm row reappeared: {final_status}"
    );
    assert!(
        farm_job(&final_status, &d_id).is_none(),
        "{PROP}: D farm row reappeared: {final_status}"
    );
    wait_worker_idle_empty(&cluster.home, &wid, IDLE_WAIT, PROP);
    assert_clean_nodes(&cluster, PROP);
}

/// P-BB-23d-04: shutting down a session mid-sequence releases every worker
/// lease, kills all render children, leaves the home broker alive, preserves
/// the cancelled partial output, and lets a fresh session render cleanly.
#[test]
fn p_bb_23d_04_session_shutdown_mid_sequence_releases_workers() {
    let Some(real) = require_cycles(PROP) else {
        return;
    };
    require_blood(PROP);
    let slow = SlowCyclesRuntime::new(&real, 0.0, "t23d04-shutdown").expect("slow cycles runtime");
    let cluster = FarmCluster::with_config(
        "t23d04-shutdown",
        2,
        json!({"loopback": true, "device": "CPU"}),
        Some(slow.bins.clone()),
    )
    .expect("farm cluster");
    cluster
        .pair_all("s1", BOOT_WAIT)
        .unwrap_or_else(|error| {
            panic!(
                "{PROP}: pair s1: {error:#}\n{}",
                cluster.home.dump_logs()
            )
        });
    install_scene(
        &cluster.home.sb,
        "s1",
        PROP,
        &colored_scene_blood("box", 0.8, 0.25, 0.2, 11),
    );
    for worker in &cluster.workers {
        set_node_cycles_delay(&worker.sb, 0.6);
    }
    let home_brokers = cluster.home.broker_pids();
    assert!(
        !home_brokers.is_empty(),
        "{PROP}: home broker must be live before shutdown"
    );
    let wid0 = cluster.worker_ids[0].clone();
    let wid1 = cluster.worker_ids[1].clone();
    let frames = frame_vec(10);
    let out_old = cluster.home.sb.path("shutdown-old");
    let job_id = submit_bg_sequence(
        &cluster.home.sb,
        "s1",
        seq_params(&out_old, &frames, 128, 128, 2, None),
        PROP,
    );
    wait_until_some(
        ACTIVE_WAIT,
        Duration::from_millis(40),
        "distributed sequence active on both workers",
        || {
            let status = cluster.home.status().ok()?;
            let job = farm_job(&status, &job_id)?;
            let worker0 = farm_worker(&status, &wid0)?;
            let worker1 = farm_worker(&status, &wid1)?;
            let job_ok = job["session"] == json!("s1")
                && job["stage"] == json!("render")
                && job["total"] == json!(10)
                && job["verified"]
                    .as_u64()
                    .is_some_and(|verified| (1..10).contains(&verified));
            let leased0 = worker0["leased"]
                .as_array()
                .is_some_and(|leased| !leased.is_empty());
            let leased1 = worker1["leased"]
                .as_array()
                .is_some_and(|leased| !leased.is_empty());
            let png = dir_entries(&out_old)
                .iter()
                .any(|name| name.ends_with(".png"));
            (job_ok && leased0 && leased1 && png).then_some(())
        },
    )
    .unwrap_or_else(|error| {
        panic!(
            "{PROP}: distributed sequence never became active on both workers: {error:#}\n{}",
            cluster.home.dump_logs()
        )
    });

    let shutdown = ok_json(
        &cluster
            .home
            .sb
            .ba_json("s1", "session.shutdown", &json!({}))
            .expect("session.shutdown s1"),
        PROP,
    );
    assert_eq!(
        shutdown["bye"].as_bool(),
        Some(true),
        "{PROP}: shutdown response: {shutdown}"
    );
    assert_eq!(
        shutdown["session_id"].as_str(),
        Some("s1"),
        "{PROP}: shutdown response: {shutdown}"
    );
    let daemon_pid =
        u32::try_from(shutdown["pid"].as_u64().expect("daemon pid")).expect("pid fits u32");
    assert!(daemon_pid > 1, "{PROP}: shutdown response: {shutdown}");
    wait_pid_dead(daemon_pid, Duration::from_secs(15), PROP);
    wait_worker_idle_empty(&cluster.home, &wid0, IDLE_WAIT, PROP);
    wait_worker_idle_empty(&cluster.home, &wid1, IDLE_WAIT, PROP);
    assert_clean_nodes(&cluster, PROP);
    assert_eq!(
        cluster.home.broker_pids(),
        home_brokers,
        "{PROP}: home broker must survive session shutdown"
    );
    for &pid in &home_brokers {
        assert!(
            process_alive(pid),
            "{PROP}: home broker pid {pid} exited after session shutdown"
        );
    }

    let farm_old = wait_farm_job(
        &cluster.home,
        Duration::from_secs(20),
        "shutdown job cancelled on farm",
        PROP,
        |row| {
            row["job"] == json!(job_id)
                && row["session"] == json!("s1")
                && row["stage"] == json!("cancelled")
        },
    );
    let verified_old = farm_old["verified"].as_u64().unwrap_or(0);
    assert!(
        (1..10).contains(&verified_old),
        "{PROP}: shutdown farm job verified: {farm_old}"
    );
    let pngs_old = assert_partial_output(&out_old, &frames, 128, 128, PROP);
    assert!(
        u64::try_from(pngs_old.len()).expect("partial png count") <= verified_old,
        "{PROP}: committed {} > verified {verified_old}",
        pngs_old.len()
    );
    assert!(
        pngs_old.len() < frames.len(),
        "{PROP}: shutdown did not stop the sequence early: {pngs_old:?}"
    );
    let snap_old = snapshot_dir(&out_old);

    for worker in &cluster.workers {
        set_node_cycles_delay(&worker.sb, 0.0);
    }
    cluster
        .pair_all("s2", BOOT_WAIT)
        .unwrap_or_else(|error| {
            panic!(
                "{PROP}: grant s2: {error:#}\n{}",
                cluster.home.dump_logs()
            )
        });
    install_scene(
        &cluster.home.sb,
        "s2",
        PROP,
        &colored_scene_blood("box", 0.25, 0.75, 0.3, 11),
    );
    let new_frames = frame_vec(2);
    let out_new = cluster.home.sb.path("shutdown-new");
    let new_params = seq_params(&out_new, &new_frames, 128, 128, 2, None);
    let rendered = ok_json(
        &cluster
            .home
            .sb
            .ba_json("s2", "render.sequence", &new_params)
            .expect("fresh session render.sequence"),
        PROP,
    );
    assert_eq!(
        rendered["frames_rendered"].as_u64(),
        Some(2),
        "{PROP}: fresh session result: {rendered}"
    );
    assert_eq!(
        rendered["frame_count"].as_u64(),
        Some(2),
        "{PROP}: fresh session result: {rendered}"
    );
    assert_files(&out_new, &frame_names(&new_frames, "png"), PROP);
    for frame in &new_frames {
        check_png(
            &out_new.join(format!("frame_{frame:04}.png")),
            128,
            128,
            PROP,
        );
    }
    let new_job = wait_farm_job(
        &cluster.home,
        Duration::from_secs(20),
        "fresh session farm job complete",
        PROP,
        |row| {
            row["session"] == json!("s2")
                && row["job"].is_null()
                && row["stage"] == json!("complete")
                && row["verified"] == json!(2)
                && row["total"] == json!(2)
        },
    );
    assert_eq!(
        new_job["in_flight"].as_u64(),
        Some(0),
        "{PROP}: fresh session farm in_flight: {new_job}"
    );
    wait_worker_idle_empty(&cluster.home, &wid0, IDLE_WAIT, PROP);
    wait_worker_idle_empty(&cluster.home, &wid1, IDLE_WAIT, PROP);
    // Shut down s2 so its persistent local --serve stdio Cycles worker exits too.
    cluster.home.sb.shutdown_session("s2");
    assert_clean_nodes(&cluster, PROP);
    assert_eq!(
        cluster.home.broker_pids(),
        home_brokers,
        "{PROP}: home broker changed after fresh session render"
    );
    assert_eq!(
        snapshot_dir(&out_old),
        snap_old,
        "{PROP}: shut-down job wrote late frames"
    );
}

/// P-BB-23d-04 PBT: repeated cancel/resubmit cycles on one worker always cancel
/// with preserved verified PNGs + sidecar, leave the worker idle with no stuck
/// waiters or jobs, and then finish all remaining frames while keeping the
/// previously committed PNG bytes intact and removing the sidecar.
#[test]
fn p_bb_23d_04_pbt_repeated_cancel_and_resubmit_cycles() {
    let Some(real) = require_cycles(PROP) else {
        return;
    };
    require_blood(PROP);
    let slow = SlowCyclesRuntime::new(&real, 0.0, "t23d04-pbt").expect("slow cycles runtime");
    let cluster = FarmCluster::with_config(
        "t23d04-pbt",
        1,
        json!({"loopback": true, "device": "CPU"}),
        Some(slow.bins.clone()),
    )
    .expect("farm cluster");
    cluster
        .pair_all("film", BOOT_WAIT)
        .unwrap_or_else(|error| {
            panic!(
                "{PROP}: pair film: {error:#}\n{}",
                cluster.home.dump_logs()
            )
        });
    install_scene(
        &cluster.home.sb,
        "film",
        PROP,
        &colored_scene_blood("box", 0.8, 0.25, 0.2, 7),
    );
    let wid = cluster.worker_ids[0].clone();
    let frames = frame_vec(8);
    let total_frames = u64::try_from(frames.len()).expect("frame count");
    let mut case = 0u32;
    bb_property(PROP, 3, gens::u8_range(1..=3), |_cx, k| {
        let this_case = case;
        case += 1;
        let out_dir = cluster.home.sb.path(format!("pbt-cycle-{this_case}"));
        let want = usize::from(k);
        set_node_cycles_delay(&cluster.workers[0].sb, 0.45);
        wait_worker_idle_empty(&cluster.home, &wid, IDLE_WAIT, PROP);
        let j1_id = submit_bg_sequence(
            &cluster.home.sb,
            "film",
            seq_params(&out_dir, &frames, 128, 128, 2, Some(&wid)),
            PROP,
        );
        wait_until_some(
            ACTIVE_WAIT,
            Duration::from_millis(25),
            "cycle: k frames committed before cancel",
            || {
                let status = cluster.home.status().ok()?;
                let job = farm_job(&status, &j1_id)?;
                let verified = job["verified"].as_u64()?;
                let committed = dir_entries(&out_dir)
                    .into_iter()
                    .filter(|name| name.ends_with(".png"))
                    .count();
                (job["stage"] == json!("render")
                    && (u64::from(k)..total_frames).contains(&verified)
                    && committed >= want)
                    .then_some(())
            },
        )
        .unwrap_or_else(|error| {
            panic!(
                "{PROP}: cycle {this_case} (k={k}): render never reached {k} frames: {error:#}\n{}",
                cluster.home.dump_logs()
            )
        });
        let cancel = cancel_job(&cluster.home.sb, "film", &j1_id, PROP);
        assert_eq!(
            cancel["cancelled"].as_bool(),
            Some(true),
            "{PROP}: cycle {this_case}: cancel result: {cancel}"
        );
        assert_eq!(
            cancel["state"].as_str(),
            Some("running"),
            "{PROP}: cycle {this_case}: cancel result: {cancel}"
        );
        let terminal = wait_job(&cluster.home.sb, "film", &j1_id, 30_000, PROP);
        assert_eq!(
            terminal["timed_out"],
            json!(false),
            "{PROP}: cycle {this_case}: terminal: {terminal}"
        );
        assert_eq!(
            terminal["state"].as_str(),
            Some("cancelled"),
            "{PROP}: cycle {this_case}: terminal: {terminal}"
        );
        assert_eq!(
            terminal["error"]["code"].as_str(),
            Some("JOB_CANCELLED"),
            "{PROP}: cycle {this_case}: terminal error: {terminal}"
        );
        wait_worker_idle_empty(&cluster.home, &wid, IDLE_WAIT, PROP);
        assert_clean_nodes(&cluster, PROP);
        let farm_j1 = wait_farm_job(
            &cluster.home,
            Duration::from_secs(20),
            "cycle: cancelled farm job",
            PROP,
            |row| {
                row["job"] == json!(j1_id)
                    && row["session"] == json!("film")
                    && row["stage"] == json!("cancelled")
            },
        );
        let verified = farm_j1["verified"].as_u64().unwrap_or(0);
        let partial = assert_partial_output(&out_dir, &frames, 128, 128, PROP);
        assert!(
            partial.len() >= want,
            "{PROP}: cycle {this_case}: preserved {} frames < {want}",
            partial.len()
        );
        assert!(
            u64::try_from(partial.len()).expect("partial count") <= verified,
            "{PROP}: cycle {this_case}: preserved {} > verified {verified}",
            partial.len()
        );
        assert!(
            partial.len() < frames.len(),
            "{PROP}: cycle {this_case}: render completed before cancel"
        );

        set_node_cycles_delay(&cluster.workers[0].sb, 0.0);
        let j2_id = submit_bg_sequence(
            &cluster.home.sb,
            "film",
            seq_params(&out_dir, &frames, 128, 128, 2, Some(&wid)),
            PROP,
        );
        assert_ne!(
            j2_id, j1_id,
            "{PROP}: cycle {this_case}: resubmit reused job id"
        );
        let resumed = wait_job(&cluster.home.sb, "film", &j2_id, 60_000, PROP);
        assert_eq!(
            resumed["timed_out"],
            json!(false),
            "{PROP}: cycle {this_case}: resumed: {resumed}"
        );
        assert_eq!(
            resumed["state"].as_str(),
            Some("succeeded"),
            "{PROP}: cycle {this_case}: resumed: {resumed}"
        );
        assert_eq!(
            resumed["cancel_requested"].as_bool(),
            Some(false),
            "{PROP}: cycle {this_case}: resumed: {resumed}"
        );
        assert_eq!(
            resumed["result"]["frames_rendered"].as_u64(),
            Some(8),
            "{PROP}: cycle {this_case}: resumed: {resumed}"
        );
        assert_files(&out_dir, &frame_names(&frames, "png"), PROP);
        for (name, old_hash) in &partial {
            let path = out_dir.join(name);
            check_png(&path, 128, 128, PROP);
            assert_eq!(
                file_sha256(&path).expect("hash preserved frame"),
                *old_hash,
                "{PROP}: cycle {this_case}: resubmit rewrote preserved frame {name}"
            );
        }
        for frame in &frames {
            check_png(
                &out_dir.join(format!("frame_{frame:04}.png")),
                128,
                128,
                PROP,
            );
        }
        let farm_j2 = wait_farm_job(
            &cluster.home,
            Duration::from_secs(20),
            "cycle: resumed farm job complete",
            PROP,
            |row| {
                row["job"] == json!(j2_id)
                    && row["session"] == json!("film")
                    && row["stage"] == json!("complete")
                    && row["verified"] == row["total"]
                    && row["home_frames"] == json!(0)
                    && row["lanes"].as_array().is_some_and(|lanes| {
                        lanes.iter().any(|lane| {
                            lane["id"] == json!(wid) && lane["verified"] == row["total"]
                        })
                    })
            },
        );
        let missing =
            u64::try_from(frames.len() - partial.len()).expect("missing frame count");
        assert_eq!(
            farm_j2["total"].as_u64(),
            Some(missing),
            "{PROP}: cycle {this_case}: resumed farm job total: {farm_j2}"
        );
        wait_worker_idle_empty(&cluster.home, &wid, IDLE_WAIT, PROP);
        assert_clean_nodes(&cluster, PROP);
        let listed = ok_json(
            &cluster
                .home
                .sb
                .ba_json("film", "job.list", &json!({}))
                .expect("job.list"),
            PROP,
        );
        assert_eq!(
            listed["queued"].as_u64(),
            Some(0),
            "{PROP}: cycle {this_case}: stuck queued jobs: {listed}"
        );
        assert_eq!(
            listed["running"].as_u64(),
            Some(0),
            "{PROP}: cycle {this_case}: stuck running jobs: {listed}"
        );
    })
    .check();
}
