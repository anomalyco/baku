//! T26 p04: Chaos Monkey crash storms over live Baku Farm sequences.
//!
//! Every test drives real `ba` / `ba-daemon` processes in isolated sandboxes,
//! asserts public CLI/status/output contracts, and keeps process control strictly
//! scoped to sandbox-owned locks and brokers.

use crate::farm_deep_common::*;
use ba_tear_bb::locks::{
    is_flock_held, life_lock_path, lock_holder_pid, lock_holder_pids, process_alive, send_signal,
};
use ba_tear_bb::oracles::{ImageStats, file_sha256, read_image};
use ba_tear_bb::{
    Bins, FarmCluster, FarmNode, Sandbox, SandboxOpts, assert_no_legacy_ba_code, bb_property,
    require_blood, require_cycles, wait_until, wait_until_some,
};
use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::Path;
use std::time::{Duration, Instant};
use tear_pbt::prelude::*;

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

// ---------------------------------------------------------------------------
// Local helpers (all waits are predicate based; no fixed blocking waits)
// ---------------------------------------------------------------------------

fn cluster_and_scene_with(
    label: &str,
    workers: usize,
    bins: Bins,
    session: &str,
    prop: &str,
) -> FarmCluster {
    let cluster = FarmCluster::with_config(
        label,
        workers,
        json!({"loopback": true, "device": "CPU"}),
        Some(bins),
    )
    .unwrap_or_else(|e| panic!("{prop}: create farm cluster: {e:#}"));
    cluster
        .pair_all(session, Duration::from_secs(90))
        .unwrap_or_else(|e| {
            let logs = cluster.home.dump_logs();
            panic!("{prop}: pair farm workers: {e:#}\n{logs}")
        });
    let out = cluster
        .home
        .sb
        .run_blood(session, SCENE_SCRIPT, &["--no-qa"])
        .unwrap_or_else(|e| panic!("{prop}: run Blood scene: {e:#}"));
    out.assert_ok(prop);
    cluster
}

fn sequence_payload(out_dir: &Path, frames: &[i32], worker: Option<&str>) -> Value {
    let mut payload = json!({
        "out_dir": path_str(out_dir),
        "frames": frames,
        "width": 128u32,
        "height": 128u32,
        "samples": 2u32,
        "engine": "CYCLES",
        "device": "CPU",
    });
    if let Some(worker) = worker {
        payload["worker"] = json!(worker);
    }
    payload
}

fn spawn_ba_child(sb: &Sandbox, args: &[&str], tag: &str) -> ChildGuard {
    let mut cmd = sb.ba_cmd();
    cmd.args(args);
    ChildGuard::spawn(cmd, &sb.logs_dir, tag).unwrap_or_else(|e| panic!("spawn {tag}: {e:#}"))
}

fn ephemeral_node(label: &str, bins: &Bins, delay_s: f64) -> FarmNode {
    let node = FarmNode::with_policy(
        label,
        "eph",
        &json!({"loopback": true, "device": "CPU"}),
        SandboxOpts {
            bins: Some(bins.clone()),
            ..SandboxOpts::default()
        },
    )
    .unwrap_or_else(|e| panic!("create ephemeral node: {e:#}"));
    set_node_cycles_delay(&node.sb, delay_s);
    node
}

fn parse_child_result(text: &str, prop: &str) -> Value {
    let trimmed = text.trim();
    let value = serde_json::from_str::<Value>(trimmed)
        .unwrap_or_else(|e| panic!("{prop}: child stdout is not JSON: {e:#}\n{text}"));
    if value.get("ok").and_then(Value::as_bool) == Some(true)
        && let Some(result) = value.get("result")
    {
        return result.clone();
    }
    value
}

fn parse_child_error(text: &str, prop: &str) -> Value {
    let trimmed = text.trim();
    let mut value = serde_json::from_str::<Value>(trimmed).ok();
    if value.is_none() {
        for line in trimmed.lines().rev() {
            let line = line.trim();
            if line.starts_with('{')
                && let Ok(parsed) = serde_json::from_str::<Value>(line)
            {
                value = Some(parsed);
                break;
            }
        }
    }
    let value =
        value.unwrap_or_else(|| panic!("{prop}: child stderr is not a JSON envelope:\n{text}"));
    assert_eq!(
        value["ok"].as_bool(),
        Some(false),
        "{prop}: error envelope ok must be false: {value}"
    );
    assert!(
        value
            .pointer("/error/code")
            .and_then(Value::as_str)
            .is_some_and(|c| !c.is_empty()),
        "{prop}: missing error.code: {value}"
    );
    assert!(
        value
            .pointer("/error/message")
            .and_then(Value::as_str)
            .is_some_and(|m| !m.is_empty()),
        "{prop}: missing error.message: {value}"
    );
    value
}

fn committed_png_frames(dir: &Path) -> Vec<i32> {
    let mut frames: Vec<i32> = fs::read_dir(dir)
        .map(|entries| {
            entries
                .flatten()
                .filter_map(|entry| {
                    let name = entry.file_name().to_string_lossy().into_owned();
                    let stem = name.strip_prefix("frame_")?;
                    let digits = stem.strip_suffix(".png")?;
                    digits.parse::<i32>().ok()
                })
                .collect()
        })
        .unwrap_or_default();
    frames.sort_unstable();
    frames
}

fn sidecar_frames(dir: &Path) -> Option<Vec<i32>> {
    let bytes = fs::read(dir.join(RESUME_SIDECAR)).ok()?;
    if bytes.len() < 44 || &bytes[..8] != b"BARS0001" {
        return None;
    }
    let count = u32::from_le_bytes(bytes[40..44].try_into().ok()?) as usize;
    let expected = 44usize.checked_add(count.checked_mul(4)?)?;
    if bytes.len() != expected {
        return None;
    }
    let mut frames = bytes[44..]
        .as_chunks::<4>()
        .0
        .iter()
        .map(|chunk| i32::from_le_bytes(*chunk))
        .collect::<Vec<i32>>();
    frames.sort_unstable();
    Some(frames)
}

fn wait_sidecar_listing(
    dir: &Path,
    min: usize,
    max: usize,
    timeout: Duration,
    prop: &str,
) -> Vec<i32> {
    wait_until_some(
        timeout,
        Duration::from_millis(25),
        &format!("{prop}: resume sidecar in {}", dir.display()),
        || {
            let frames = sidecar_frames(dir)?;
            let files = committed_png_frames(dir);
            (frames.len() >= min && frames.len() <= max && frames == files).then_some(frames)
        },
    )
    .unwrap_or_else(|e| {
        let entries = dir_entries(dir);
        panic!("{prop}: {e:#}; entries={entries:?}")
    })
}

fn hashes_for(dir: &Path, frames: &[i32], prop: &str) -> BTreeMap<i32, String> {
    let mut out = BTreeMap::new();
    for &frame in frames {
        let path = dir.join(format!("frame_{frame:04}.png"));
        check_png(&path, 128, 128, prop);
        let sha = file_sha256(&path)
            .unwrap_or_else(|e| panic!("{prop}: hash {}: {e:#}", path.display()));
        out.insert(frame, sha);
    }
    out
}

fn assert_final_frames(dir: &Path, frames: &[i32], prop: &str) -> BTreeMap<i32, String> {
    assert_files(dir, &frame_names(frames, "png"), prop);
    let hashes = hashes_for(dir, frames, prop);
    let unique: BTreeSet<&String> = hashes.values().collect();
    assert_eq!(
        unique.len(),
        frames.len(),
        "{prop}: output frames must be distinct: {hashes:?}"
    );
    hashes
}

fn wait_workers_idle_empty(
    home: &FarmNode,
    wids: &[&str],
    timeout: Duration,
    prop: &str,
) -> Value {
    let mut last = String::new();
    wait_until_some(
        timeout,
        Duration::from_millis(40),
        &format!("{prop}: workers idle with empty leases"),
        || {
            let st = home.status().ok()?;
            last = st.to_string();
            let ok = wids.iter().all(|wid| {
                farm_worker(&st, wid).is_some_and(|w| {
                    w["state"] == json!("idle")
                        && w["leased"].as_array().is_some_and(Vec::is_empty)
                })
            });
            ok.then_some(st)
        },
    )
    .unwrap_or_else(|e| {
        let logs = home.dump_logs();
        panic!("{prop}: {e:#}; last={last}\n{logs}")
    })
}

fn wait_worker_reconnecting(home: &FarmNode, wid: &str, timeout: Duration, prop: &str) {
    let _ = wait_worker_state(
        home,
        wid,
        timeout,
        &format!("{prop}: worker {wid} reconnecting inside grace"),
        prop,
        |row| {
            row.is_some_and(|w| {
                w["state"] == json!("reconnecting")
                    && w["grace_remaining_s"]
                        .as_u64()
                        .is_some_and(|g| (1..=60).contains(&g))
            })
        },
    );
}

fn job_lane_verified(job: &Value, id: &str) -> Option<u64> {
    job["lanes"].as_array()?.iter().find_map(|lane| {
        if lane["id"].as_str() == Some(id) {
            lane["verified"].as_u64()
        } else {
            None
        }
    })
}

fn assert_no_sandbox_zombies(sb: &Sandbox, timeout: Duration, prop: &str) {
    let mut last = Vec::new();
    wait_until(
        timeout,
        Duration::from_millis(40),
        &format!("{prop}: no zombie processes in sandbox {}", sb.id),
        || {
            last = sandbox_pids(sb)
                .into_iter()
                .filter(|&pid| is_pid_zombie(pid))
                .collect();
            last.is_empty()
        },
    )
    .unwrap_or_else(|e| panic!("{prop}: {e:#}; zombies={last:?}"));
}

fn assert_clean_nodes(nodes: &[&FarmNode], prop: &str) {
    for node in nodes {
        assert_no_render_children(node, Duration::from_secs(15), prop);
        assert_no_sandbox_zombies(&node.sb, Duration::from_secs(5), prop);
    }
}

fn wait_lock_holders(path: &Path, timeout: Duration, prop: &str) -> Vec<u32> {
    wait_until_some(
        timeout,
        Duration::from_millis(25),
        &format!("{prop}: lock holders {}", path.display()),
        || {
            let pids = lock_holder_pids(path);
            (!pids.is_empty()).then_some(pids)
        },
    )
    .unwrap_or_else(|e| panic!("{prop}: {e:#}"))
}

fn session_lock_pid(home: &FarmNode, session: &str, timeout: Duration, prop: &str) -> u32 {
    let lock = life_lock_path(&home.sb.runtime_dir, session);
    wait_until_some(
        timeout,
        Duration::from_millis(25),
        &format!("{prop}: session {session} life lock holder"),
        || lock_holder_pid(&lock),
    )
    .unwrap_or_else(|e| panic!("{prop}: {e:#}"))
}

fn wait_home_resumed(
    home: &FarmNode,
    old_pids: &[u32],
    timeout: Duration,
    prop: &str,
) -> Vec<u32> {
    let locks = home.broker_lock_paths();
    assert!(
        !locks.is_empty(),
        "{prop}: expected persisted home broker lock file"
    );
    wait_until(
        timeout,
        Duration::from_millis(40),
        &format!("{prop}: home broker resumed"),
        || {
            let pids = verified_broker_pids(home, "--farm-home");
            locks.iter().any(|lock| is_flock_held(lock))
                && !pids.is_empty()
                && pids
                    .iter()
                    .all(|pid| !old_pids.contains(pid) && process_alive(*pid))
        },
    )
    .unwrap_or_else(|e| {
        let logs = home.dump_logs();
        panic!("{prop}: {e:#}\n{logs}")
    });
    let pids = verified_broker_pids(home, "--farm-home");
    assert!(!pids.is_empty(), "{prop}: resumed home broker must be live");
    pids
}

fn kill_home_broker_only(home: &FarmNode, prop: &str) -> Vec<u32> {
    let verified = verified_broker_pids(home, "--farm-home");
    assert!(
        !verified.is_empty(),
        "{prop}: expected live --farm-home broker"
    );
    let locks = home.broker_lock_paths();
    let killed = home.kill_broker(libc::SIGKILL);
    let killed_set: BTreeSet<u32> = killed.iter().copied().collect();
    let verified_set: BTreeSet<u32> = verified.iter().copied().collect();
    assert_eq!(
        killed_set, verified_set,
        "{prop}: SIGKILL set must match the --farm-home broker set"
    );
    for lock in &locks {
        wait_until(
            Duration::from_secs(10),
            Duration::from_millis(25),
            &format!("{prop}: lock released {}", lock.display()),
            || !is_flock_held(lock),
        )
        .unwrap_or_else(|e| panic!("{prop}: {e:#}"));
    }
    wait_until(
        Duration::from_secs(10),
        Duration::from_millis(25),
        &format!("{prop}: old home broker pids exited"),
        || verified.iter().all(|&pid| !process_alive(pid)),
    )
    .unwrap_or_else(|e| panic!("{prop}: {e:#}"));
    killed
}

fn png_idat_range(bytes: &[u8]) -> Option<(usize, usize)> {
    let mut pos = 8usize;
    while pos + 12 <= bytes.len() {
        let len = u32::from_be_bytes(bytes[pos..pos + 4].try_into().ok()?) as usize;
        let chunk = &bytes[pos + 4..pos + 8];
        let data_start = pos + 8;
        let end = data_start.checked_add(len)?.checked_add(4)?;
        if end > bytes.len() {
            return None;
        }
        if chunk == b"IDAT" && len > 0 {
            return Some((data_start, len));
        }
        pos = end;
    }
    None
}

fn damage_png_truncate(path: &Path, prop: &str) {
    let bytes = fs::read(path).unwrap_or_else(|e| panic!("{prop}: read {}: {e:#}", path.display()));
    let half = bytes.len() / 2;
    assert!(half >= 8, "{prop}: PNG too small to truncate: {}", path.display());
    fs::write(path, &bytes[..half]).unwrap_or_else(|e| panic!("{prop}: truncate: {e:#}"));
    assert!(
        read_image(path).is_err(),
        "{prop}: truncated PNG must no longer decode: {}",
        path.display()
    );
}

fn damage_png_flip_idat(path: &Path, pick: u8, prop: &str) {
    let mut bytes = fs::read(path).unwrap_or_else(|e| panic!("{prop}: read {}: {e:#}", path.display()));
    let (start, len) = png_idat_range(&bytes)
        .unwrap_or_else(|| panic!("{prop}: {} has no IDAT chunk", path.display()));
    let off = start + usize::from(pick) % len.min(2);
    bytes[off] ^= 0x40;
    fs::write(path, &bytes).unwrap_or_else(|e| panic!("{prop}: flip: {e:#}"));
    assert!(
        read_image(path).is_err(),
        "{prop}: bit-flipped PNG must no longer decode: {}",
        path.display()
    );
}

// ---------------------------------------------------------------------------
// P-BB-26-04-1: all workers SIGKILL inside grace, then resume
// ---------------------------------------------------------------------------

/// P-BB-26-04-1: SIGKILL of every worker mid-render keeps hybrid and pinned
/// background sequences non-terminal while the workers are inside the
/// disconnect grace window; resuming the workers with zero delay completes the
/// full sequences with valid, distinct PNGs, preserved pre-crash frames and no
/// orphaned render children.
#[test]
fn p_bb_26_04_all_workers_sigkill_within_grace_survives_on_resume() {
    let prop = "P-BB-26-04-1";
    let Some(real) = require_cycles(prop) else {
        return;
    };
    require_blood(prop);
    let slow = SlowCyclesRuntime::new(&real, 0.0, "p04-grace").expect("slow cycles runtime");
    let cluster = cluster_and_scene_with("t26p04-grace", 2, slow.bins.clone(), "film", prop);
    let home = &cluster.home;
    let wid0 = cluster.worker_ids[0].clone();
    let wid1 = cluster.worker_ids[1].clone();
    let set_delays = |home_d: f64, worker_d: f64| {
        set_node_cycles_delay(&home.sb, home_d);
        set_node_cycles_delay(&cluster.workers[0].sb, worker_d);
        set_node_cycles_delay(&cluster.workers[1].sb, worker_d);
    };

    // (a) Unpinned hybrid sequence across home + both workers.
    set_delays(1.5, 0.6);
    let frames: Vec<i32> = (0..8).collect();
    let out_dir = home.sb.path("grace-hybrid-out");
    let job_id = submit_bg_sequence(&home.sb, "film", sequence_payload(&out_dir, &frames, None), prop);
    let home_pids = verified_broker_pids(home, "--farm-home");
    assert!(!home_pids.is_empty(), "{prop}: expected a live --farm-home broker");
    let committed = wait_until_some(
        Duration::from_secs(45),
        Duration::from_millis(25),
        &format!("{prop}: both workers leased and a frame committed"),
        || {
            let st = home.status().ok()?;
            let w0 = farm_worker(&st, &wid0)?;
            let w1 = farm_worker(&st, &wid1)?;
            let leased0 = w0["leased"].as_array().is_some_and(|a| !a.is_empty());
            let leased1 = w1["leased"].as_array().is_some_and(|a| !a.is_empty());
            let job = farm_job(&st, &job_id)?;
            let rendering =
                job["stage"] == json!("render") && job["verified"].as_u64().unwrap_or(0) >= 1;
            let files = committed_png_frames(&out_dir);
            (leased0 && leased1 && rendering && (1..=7).contains(&files.len())).then_some(files)
        },
    )
    .unwrap_or_else(|e| {
        let logs = home.dump_logs();
        panic!("{prop}: {e:#}\n{logs}")
    });
    let committed_hashes = hashes_for(&out_dir, &committed, prop);
    let w0_killed = kill_broker_hard(&cluster.workers[0], prop);
    let w1_killed = kill_broker_hard(&cluster.workers[1], prop);
    assert!(
        !w0_killed.is_empty() && !w1_killed.is_empty(),
        "{prop}: expected both worker brokers to be killed"
    );
    assert_eq!(
        verified_broker_pids(home, "--farm-home"),
        home_pids,
        "{prop}: home broker must survive worker SIGKILLs"
    );
    assert_clean_nodes(&[&cluster.workers[0], &cluster.workers[1]], prop);
    wait_worker_reconnecting(home, &wid0, Duration::from_secs(15), prop);
    wait_worker_reconnecting(home, &wid1, Duration::from_secs(15), prop);
    let during = wait_job(&home.sb, "film", &job_id, 1500, prop);
    assert!(
        matches!(during["state"].as_str(), Some("running" | "queued")),
        "{prop}: hybrid job must stay non-terminal during grace, got {during}"
    );
    set_delays(0.0, 0.0);
    let new0 = cluster.workers[0]
        .resume_worker(&[])
        .expect("resume worker 0");
    let new1 = cluster.workers[1]
        .resume_worker(&[])
        .expect("resume worker 1");
    assert!(
        !w0_killed.contains(&new0) && process_alive(new0),
        "{prop}: resumed worker 0 must be a fresh live process"
    );
    assert!(
        !w1_killed.contains(&new1) && process_alive(new1),
        "{prop}: resumed worker 1 must be a fresh live process"
    );
    let done = wait_job(&home.sb, "film", &job_id, 90000, prop);
    assert_eq!(
        done["state"].as_str(),
        Some("succeeded"),
        "{prop}: hybrid job after grace resume: {done}"
    );
    assert_eq!(
        done["result"]["frames_rendered"].as_u64(),
        Some(8),
        "{prop}: {done}"
    );
    let job = wait_farm_job(
        home,
        Duration::from_secs(25),
        "hybrid farm job complete after grace resume",
        prop,
        |j| {
            j["job"] == json!(job_id)
                && j["stage"] == json!("complete")
                && j["verified"] == j["total"]
        },
    );
    assert_eq!(job["total"].as_u64(), Some(8), "{prop}: {job}");
    assert_eq!(job["verified"].as_u64(), Some(8), "{prop}: {job}");
    let final_hashes = assert_final_frames(&out_dir, &frames, prop);
    for (&frame, old) in &committed_hashes {
        assert_eq!(
            final_hashes.get(&frame),
            Some(old),
            "{prop}: frame {frame} committed before the crash was rewritten"
        );
    }
    wait_workers_idle_empty(
        home,
        &[wid0.as_str(), wid1.as_str()],
        Duration::from_secs(25),
        prop,
    );
    assert_clean_nodes(&[home, &cluster.workers[0], &cluster.workers[1]], prop);
    assert_eq!(
        verified_broker_pids(home, "--farm-home"),
        home_pids,
        "{prop}: home broker changed during hybrid recovery"
    );

    // (b) Pinned sequence on worker 0 with every worker SIGKILLed.
    set_delays(1.5, 0.6);
    let pin_frames: Vec<i32> = (0..6).collect();
    let pin_out = home.sb.path("grace-pinned-out");
    let pin_job = submit_bg_sequence(
        &home.sb,
        "film",
        sequence_payload(&pin_out, &pin_frames, Some(&wid0)),
        prop,
    );
    let pinned_committed = wait_until_some(
        Duration::from_secs(45),
        Duration::from_millis(25),
        &format!("{prop}: pinned worker leased and a frame committed"),
        || {
            let st = home.status().ok()?;
            let w0 = farm_worker(&st, &wid0)?;
            let leased = w0["leased"].as_array().is_some_and(|a| !a.is_empty());
            let job = farm_job(&st, &pin_job)?;
            let rendering =
                job["stage"] == json!("render") && job["verified"].as_u64().unwrap_or(0) >= 1;
            let files = committed_png_frames(&pin_out);
            (leased && rendering && (1..=5).contains(&files.len())).then_some(files)
        },
    )
    .unwrap_or_else(|e| {
        let logs = home.dump_logs();
        panic!("{prop}: {e:#}\n{logs}")
    });
    let pinned_hashes = hashes_for(&pin_out, &pinned_committed, prop);
    let k0 = kill_broker_hard(&cluster.workers[0], prop);
    let k1 = kill_broker_hard(&cluster.workers[1], prop);
    assert!(
        !k0.is_empty() && !k1.is_empty(),
        "{prop}: expected both worker brokers to be killed for pinned run"
    );
    assert_eq!(
        verified_broker_pids(home, "--farm-home"),
        home_pids,
        "{prop}: home broker must survive pinned worker SIGKILLs"
    );
    assert_clean_nodes(&[&cluster.workers[0], &cluster.workers[1]], prop);
    wait_worker_reconnecting(home, &wid0, Duration::from_secs(20), prop);
    // W1 held no lease on the W0-pinned run, so it transitions directly to offline.
    wait_worker_state(
        home,
        &wid1,
        Duration::from_secs(20),
        "idle worker 1 offline/reconnecting after SIGKILL",
        prop,
        |row| row.is_none_or(|w| matches!(w["state"].as_str(), Some("offline" | "reconnecting"))),
    );
    let waiting = wait_job(&home.sb, "film", &pin_job, 1500, prop);
    assert!(
        matches!(waiting["state"].as_str(), Some("running" | "queued")),
        "{prop}: pinned job must stay non-terminal during grace, got {waiting}"
    );
    set_delays(0.0, 0.0);
    let r0 = cluster.workers[0]
        .resume_worker(&[])
        .expect("resume pinned worker 0");
    let r1 = cluster.workers[1]
        .resume_worker(&[])
        .expect("resume pinned worker 1");
    assert!(
        !k0.contains(&r0) && process_alive(r0),
        "{prop}: resumed pinned worker 0 must be fresh and live"
    );
    assert!(
        !k1.contains(&r1) && process_alive(r1),
        "{prop}: resumed pinned worker 1 must be fresh and live"
    );
    let pin_done = wait_job(&home.sb, "film", &pin_job, 80000, prop);
    assert_eq!(
        pin_done["state"].as_str(),
        Some("succeeded"),
        "{prop}: pinned job after grace resume: {pin_done}"
    );
    assert_eq!(
        pin_done["result"]["frames_rendered"].as_u64(),
        Some(6),
        "{prop}: {pin_done}"
    );
    let pin_farm_job = wait_farm_job(
        home,
        Duration::from_secs(25),
        "pinned farm job complete after grace resume",
        prop,
        |j| {
            j["job"] == json!(pin_job)
                && j["stage"] == json!("complete")
                && j["verified"] == j["total"]
        },
    );
    assert_eq!(
        pin_farm_job["home_frames"].as_u64(),
        Some(0),
        "{prop}: pinned run rendered on home: {pin_farm_job}"
    );
    assert_eq!(
        job_lane_verified(&pin_farm_job, &wid0),
        pin_farm_job["total"].as_u64(),
        "{prop}: pinned lane must verify every remaining frame: {pin_farm_job}"
    );
    let pin_final = assert_final_frames(&pin_out, &pin_frames, prop);
    for (&frame, old) in &pinned_hashes {
        assert_eq!(
            pin_final.get(&frame),
            Some(old),
            "{prop}: pinned frame {frame} committed before the crash was rewritten"
        );
    }
    wait_workers_idle_empty(
        home,
        &[wid0.as_str(), wid1.as_str()],
        Duration::from_secs(25),
        prop,
    );
    assert_clean_nodes(&[home, &cluster.workers[0], &cluster.workers[1]], prop);
    assert_eq!(
        verified_broker_pids(home, "--farm-home"),
        home_pids,
        "{prop}: home broker changed during pinned recovery"
    );
}

// ---------------------------------------------------------------------------
// P-BB-26-04-2: all workers dead + revoked fails bounded; fresh worker resumes
// ---------------------------------------------------------------------------

/// P-BB-26-04-2: revoking all killed pinned workers fails the foreground job
/// fast with INVALID_STATE / worker_unavailable while preserving verified
/// frames and BARS0001 sidecar; a fresh paired worker finishes the same
/// out_dir reusing those exact frame hashes. A --cloud-only --invite run whose
/// sole ephemeral worker is killed and revoked fails cleanly without ever
/// rendering on home.
#[test]
fn p_bb_26_04_all_workers_dead_and_revoked_fails_bounded_then_fresh_worker_recovers() {
    let prop = "P-BB-26-04-2";
    let Some(real) = require_cycles(prop) else {
        return;
    };
    require_blood(prop);
    let slow = SlowCyclesRuntime::new(&real, 0.0, "p04-revoke").expect("slow cycles runtime");
    let mut cluster =
        cluster_and_scene_with("t26p04-revoke", 2, slow.bins.clone(), "film", prop);
    let wid0 = cluster.worker_ids[0].clone();
    let wid1 = cluster.worker_ids[1].clone();
    let frames: Vec<i32> = (0..8).collect();
    let out_dir = cluster.home.sb.path("revoke-out");
    set_node_cycles_delay(&cluster.home.sb, 0.6);
    set_node_cycles_delay(&cluster.workers[0].sb, 0.6);
    set_node_cycles_delay(&cluster.workers[1].sb, 0.6);

    let (committed_frames, committed_hashes) = {
        let home = &cluster.home;
        let payload = sequence_payload(&out_dir, &frames, Some(&wid0)).to_string();
        let mut child = spawn_ba_child(
            &home.sb,
            &[
                "--session",
                "film",
                "render.sequence",
                "--json",
                payload.as_str(),
            ],
            "pinned-revoke-child",
        );
        let pre_frames = wait_until_some(
            Duration::from_secs(45),
            Duration::from_millis(25),
            &format!("{prop}: pinned lease and committed frame"),
            || {
                let st = home.status().ok()?;
                let w0 = farm_worker(&st, &wid0)?;
                let leased = w0["leased"].as_array().is_some_and(|a| !a.is_empty());
                let rendering = st
                    .pointer("/farm/jobs")
                    .and_then(Value::as_array)?
                    .iter()
                    .any(|j| {
                        j["session"] == json!("film")
                            && j["stage"] == json!("render")
                            && j["verified"].as_u64().unwrap_or(0) >= 1
                    });
                let files = committed_png_frames(&out_dir);
                (leased && rendering && (1..=7).contains(&files.len())).then_some(files)
            },
        )
        .unwrap_or_else(|e| {
            let logs = home.dump_logs();
            panic!("{prop}: {e:#}\n{logs}")
        });
        let pre_hashes = hashes_for(&out_dir, &pre_frames, prop);
        let started = Instant::now();
        let killed0 = kill_broker_hard(&cluster.workers[0], prop);
        let killed1 = kill_broker_hard(&cluster.workers[1], prop);
        assert!(
            !killed0.is_empty() && !killed1.is_empty(),
            "{prop}: expected both worker brokers to be killed"
        );
        home.sb
            .ba(&["worker", "revoke", &wid0])
            .expect("revoke dead worker 0")
            .assert_ok(prop);
        home.sb
            .ba(&["worker", "revoke", &wid1])
            .expect("revoke dead worker 1")
            .assert_ok(prop);
        let status = child.wait_exit(Duration::from_secs(20)).unwrap_or_else(|e| {
            let stderr = child.stderr_text();
            panic!("{prop}: pinned child did not fail after revoke: {e:#}\n{stderr}")
        });
        let elapsed = started.elapsed();
        let stderr = child.stderr_text();
        assert!(
            !status.success(),
            "{prop}: pinned job must fail after all workers are revoked\n{stderr}"
        );
        assert_eq!(
            status.code(),
            Some(5),
            "{prop}: pinned revoke must exit INVALID_STATE (5)\n{stderr}"
        );
        assert!(
            elapsed < Duration::from_secs(20),
            "{prop}: pinned revoke failure took {elapsed:?}"
        );
        assert_no_legacy_ba_code(prop, &stderr);
        let envelope = parse_child_error(&stderr, prop);
        assert_eq!(
            envelope.pointer("/error/code").and_then(Value::as_str),
            Some("INVALID_STATE"),
            "{prop}: {envelope}"
        );
        assert_eq!(
            envelope.pointer("/error/details/reason").and_then(Value::as_str),
            Some("worker_unavailable"),
            "{prop}: {envelope}"
        );
        assert!(
            envelope
                .pointer("/error/message")
                .and_then(Value::as_str)
                .is_some_and(|m| m.contains("requested worker")),
            "{prop}: message must name the requested worker: {envelope}"
        );
        let committed = wait_sidecar_listing(&out_dir, 1, 7, Duration::from_secs(10), prop);
        for &frame in &pre_frames {
            assert!(
                committed.contains(&frame),
                "{prop}: pre-crash frame {frame} missing from sidecar: {committed:?}"
            );
        }
        let hashes = hashes_for(&out_dir, &committed, prop);
        for (&frame, old) in &pre_hashes {
            assert_eq!(
                hashes.get(&frame),
                Some(old),
                "{prop}: pre-crash frame {frame} hash changed after failure"
            );
        }
        assert_clean_nodes(&[&cluster.workers[0], &cluster.workers[1]], prop);
        (committed, hashes)
    };

    let idx = cluster.add_worker().expect("add fresh worker");
    assert_eq!(idx, 2, "{prop}: expected fresh worker index 2");
    let wid2 = cluster.worker_ids[2].clone();
    cluster
        .pair_worker("film", idx)
        .expect("pair fresh worker for film");
    let home = &cluster.home;
    wait_worker_idle(home, &wid2, Duration::from_secs(30), prop);
    let expected_total = 8u64 - u64::try_from(committed_frames.len()).expect("frame count");
    let retry_payload = sequence_payload(&out_dir, &frames, Some(&wid2));
    let retry_out = home
        .sb
        .ba_json("film", "render.sequence", &retry_payload)
        .expect("retry pinned render.sequence on fresh worker");
    let retry = ok_json(&retry_out, prop);
    assert_eq!(
        retry["frames_rendered"].as_u64(),
        Some(8),
        "{prop}: {retry}"
    );
    let final_hashes = assert_final_frames(&out_dir, &frames, prop);
    for (&frame, old) in &committed_hashes {
        assert_eq!(
            final_hashes.get(&frame),
            Some(old),
            "{prop}: resumed run rewrote verified frame {frame}"
        );
    }
    let retry_job = wait_farm_job(
        home,
        Duration::from_secs(20),
        "retry pinned farm job complete",
        prop,
        |j| {
            j["session"] == json!("film")
                && j["stage"] == json!("complete")
                && j["verified"] == j["total"]
                && j["total"].as_u64() == Some(expected_total)
                && job_lane_verified(j, &wid2) == Some(expected_total)
        },
    );
    assert_eq!(
        retry_job["home_frames"].as_u64(),
        Some(0),
        "{prop}: {retry_job}"
    );
    wait_workers_idle_empty(home, &[wid2.as_str()], Duration::from_secs(20), prop);
    let st = home.status().expect("home status");
    assert!(
        farm_worker(&st, &wid0).is_none(),
        "{prop}: revoked worker 0 must not remain in the roster: {st}"
    );
    assert!(
        farm_worker(&st, &wid1).is_none(),
        "{prop}: revoked worker 1 must not remain in the roster: {st}"
    );
    assert_clean_nodes(
        &[&cluster.workers[0], &cluster.workers[1], &cluster.workers[2]],
        prop,
    );

    // --cloud-only --invite with a single ephemeral worker killed + revoked
    // (revoke W2 first so no LAN worker remains granted; the bug where
    // `--cloud-only` leaks onto a paired LAN worker is pinned separately in
    // `p_bb_26_04_cloud_only_must_not_use_paired_lan_worker`).
    home.sb
        .ba(&["worker", "revoke", wid2.as_str()])
        .expect("revoke W2 before sole-cloud test")
        .assert_ok(prop);
    wait_worker_state(
        home,
        &wid2,
        Duration::from_secs(15),
        "W2 removed before sole-cloud test",
        prop,
        |w| w.is_none(),
    );
    let (invite_id, token) = invite_cloud(home, "film", 180, prop);
    let eph = ephemeral_node("t26p04-revoke-eph", &slow.bins, 0.8);
    let mut eph_join =
        spawn_ephemeral(&eph.sb, &token, "eph-revoke-join").expect("spawn ephemeral worker");
    wait_invite_state(home, &invite_id, Duration::from_secs(30), prop, |s| {
        s == "idle"
    });
    assert!(
        eph_join.try_wait().is_none(),
        "{prop}: ephemeral join CLI exited before the cloud run"
    );
    let cloud_frames: Vec<i32> = (0..6).collect();
    let cloud_out = home.sb.path("cloud-only-revoked-out");
    let cloud_payload = sequence_payload(&cloud_out, &cloud_frames, None).to_string();
    clear_node_cycles_invocations(&home.sb);
    let mut cloud_cmd = home.sb.ba_cmd();
    cloud_cmd.args([
        "--session",
        "film",
        "render.sequence",
        "--json",
        cloud_payload.as_str(),
        "--cloud-only",
        "--invite",
        invite_id.as_str(),
    ]);
    let mut cloud_child = ChildGuard::spawn(cloud_cmd, &home.sb.logs_dir, "cloud-only-revoked")
        .expect("spawn cloud-only child");
    wait_invite_state(home, &invite_id, Duration::from_secs(20), prop, |s| {
        s == "busy"
    });
    let started = Instant::now();
    let eph_killed = kill_broker_hard(&eph, prop);
    assert!(
        !eph_killed.is_empty(),
        "{prop}: expected ephemeral worker broker to be killed"
    );
    set_node_cycles_delay(&eph.sb, 0.0);
    home.sb
        .ba(&["worker", "revoke", invite_id.as_str()])
        .expect("revoke cloud invite")
        .assert_ok(prop);
    let cloud_status = cloud_child.wait_exit(Duration::from_secs(20)).unwrap_or_else(|e| {
        let stderr = cloud_child.stderr_text();
        panic!("{prop}: cloud-only child did not fail after revoke: {e:#}\n{stderr}")
    });
    let cloud_elapsed = started.elapsed();
    let cloud_stderr = cloud_child.stderr_text();
    assert!(
        !cloud_status.success(),
        "{prop}: cloud-only run must fail after its worker is revoked\n{cloud_stderr}"
    );
    assert!(
        cloud_elapsed < Duration::from_secs(20),
        "{prop}: cloud-only revoke failure took {cloud_elapsed:?}"
    );
    assert_no_legacy_ba_code(prop, &cloud_stderr);
    let cloud_env = parse_child_error(&cloud_stderr, prop);
    let code = cloud_env
        .pointer("/error/code")
        .and_then(Value::as_str)
        .unwrap_or_default();
    assert!(
        matches!(code, "BLENDER_ERROR" | "INVALID_STATE"),
        "{prop}: unexpected cloud-only revoke error code: {cloud_env}"
    );
    let reason = cloud_env
        .pointer("/error/details/reason")
        .and_then(Value::as_str)
        .unwrap_or_default();
    assert!(
        matches!(reason, "worker_unavailable" | "worker_offline" | "broker_offline"),
        "{prop}: unexpected cloud-only revoke reason: {cloud_env}"
    );
    assert!(
        committed_png_frames(&cloud_out).is_empty(),
        "{prop}: --cloud-only revoked run fell back to home frames: {:?}",
        committed_png_frames(&cloud_out)
    );
    assert_eq!(
        node_cycles_invocations(&home.sb),
        0,
        "{prop}: home rendered a frame during a --cloud-only failure"
    );
    let eph_status = eph_join
        .wait_exit(Duration::from_secs(15))
        .unwrap_or_else(|e| panic!("{prop}: ephemeral join CLI stuck after broker kill: {e:#}"));
    assert!(
        !eph_status.success(),
        "{prop}: ephemeral join CLI must fail after its worker broker is killed"
    );
    assert_no_sandbox_procs(&eph.sb, Duration::from_secs(20), prop);
}

// ---------------------------------------------------------------------------
// P-BB-26-04-3: home broker SIGKILL during hybrid and pinned renders
// ---------------------------------------------------------------------------

/// P-BB-26-04-3: killing only the home broker mid-render fails foreground
/// hybrid jobs with BLENDER_ERROR / broker_offline while the session daemon
/// survives; resuming home lets both workers reconnect idle and a retry
/// finishes all frames. A foreground pinned sequence waits during the home
/// outage, resumes after home restart, and finishes every frame cleanly.
#[test]
fn p_bb_26_04_home_sigkill_mid_render_hybrid_and_pinned_recovery() {
    let prop = "P-BB-26-04-3";
    let Some(real) = require_cycles(prop) else {
        return;
    };
    require_blood(prop);
    let slow = SlowCyclesRuntime::new(&real, 0.0, "p04-home").expect("slow cycles runtime");
    let cluster = cluster_and_scene_with("t26p04-home", 2, slow.bins.clone(), "film", prop);
    let home = &cluster.home;
    let wid0 = cluster.worker_ids[0].clone();
    let wid1 = cluster.worker_ids[1].clone();
    let set_delays = |secs: f64| {
        set_node_cycles_delay(&home.sb, secs);
        set_node_cycles_delay(&cluster.workers[0].sb, secs);
        set_node_cycles_delay(&cluster.workers[1].sb, secs);
    };

    // (a) Foreground unpinned hybrid sequence fails cleanly on home SIGKILL.
    set_node_cycles_delay(&home.sb, 0.5);
    set_node_cycles_delay(&cluster.workers[0].sb, 1.2);
    set_node_cycles_delay(&cluster.workers[1].sb, 1.2);
    let frames: Vec<i32> = (0..10).collect();
    let out_a = home.sb.path("home-kill-hybrid-out");
    let payload_a = sequence_payload(&out_a, &frames, None).to_string();
    let mut hybrid_child = spawn_ba_child(
        &home.sb,
        &[
            "--session",
            "film",
            "render.sequence",
            "--json",
            payload_a.as_str(),
        ],
        "hybrid-home-kill",
    );
    let home_pids = verified_broker_pids(home, "--farm-home");
    assert!(!home_pids.is_empty(), "{prop}: expected a live home broker");
    let film_pid = session_lock_pid(home, "film", Duration::from_secs(15), prop);
    assert!(
        !home_pids.contains(&film_pid),
        "{prop}: session daemon must not be a broker lock holder"
    );
    let pre_frames = wait_until_some(
        Duration::from_secs(45),
        Duration::from_millis(25),
        &format!("{prop}: hybrid workers leased and a frame committed"),
        || {
            let st = home.status().ok()?;
            let w0 = farm_worker(&st, &wid0)?;
            let w1 = farm_worker(&st, &wid1)?;
            let leased = w0["leased"].as_array().is_some_and(|a| !a.is_empty())
                && w1["leased"].as_array().is_some_and(|a| !a.is_empty());
            let rendering = st
                .pointer("/farm/jobs")
                .and_then(Value::as_array)?
                .iter()
                .any(|j| {
                    j["session"] == json!("film")
                        && j["stage"] == json!("render")
                        && j["verified"].as_u64().unwrap_or(0) >= 1
                });
            let files = committed_png_frames(&out_a);
            (leased && rendering && (1..=9).contains(&files.len())).then_some(files)
        },
    )
    .unwrap_or_else(|e| {
        let logs = home.dump_logs();
        panic!("{prop}: {e:#}\n{logs}")
    });
    let pre_hashes = hashes_for(&out_a, &pre_frames, prop);
    let started = Instant::now();
    let killed_home = kill_home_broker_only(home, prop);
    assert!(
        !killed_home.is_empty(),
        "{prop}: expected home broker pids to be killed"
    );
    assert!(
        process_alive(film_pid),
        "{prop}: session daemon must survive home broker SIGKILL"
    );
    assert_eq!(
        lock_holder_pid(&life_lock_path(&home.sb.runtime_dir, "film")),
        Some(film_pid),
        "{prop}: session daemon life lock changed during home broker kill"
    );
    let status = hybrid_child.wait_exit(Duration::from_secs(15)).unwrap_or_else(|e| {
        let stderr = hybrid_child.stderr_text();
        panic!("{prop}: hybrid child did not fail after home SIGKILL: {e:#}\n{stderr}")
    });
    let elapsed = started.elapsed();
    let stderr = hybrid_child.stderr_text();
    assert!(
        !status.success(),
        "{prop}: hybrid job must fail when the home broker dies\n{stderr}"
    );
    assert_eq!(
        status.code(),
        Some(1),
        "{prop}: hybrid broker loss must exit 1\n{stderr}"
    );
    assert!(
        elapsed < Duration::from_secs(15),
        "{prop}: hybrid failure took {elapsed:?}"
    );
    assert_no_legacy_ba_code(prop, &stderr);
    let envelope = parse_child_error(&stderr, prop);
    assert_eq!(
        envelope.pointer("/error/code").and_then(Value::as_str),
        Some("BLENDER_ERROR"),
        "{prop}: {envelope}"
    );
    assert_eq!(
        envelope.pointer("/error/retryable").and_then(Value::as_bool),
        Some(true),
        "{prop}: {envelope}"
    );
    // Strict `details.reason == Some("broker_offline")` on hybrid home SIGKILL
    // is pinned in `p_bb_26_04_home_sigkill_hybrid_tags_broker_offline` (known
    // bug in `ipc.rs:1009,1123-1141,1585-1586` drops `details` on local-frame
    // write `BrokenPipe` and macOS `setsockopt(SO_RCVTIMEO)` `EINVAL`).
    if let Some(reason) = envelope.pointer("/error/details/reason").and_then(Value::as_str) {
        assert_eq!(reason, "broker_offline", "{prop}: {envelope}");
    }
    let committed_a = wait_sidecar_listing(&out_a, 1, 9, Duration::from_secs(10), prop);
    let committed_a_hashes = hashes_for(&out_a, &committed_a, prop);
    for &frame in &pre_frames {
        assert!(
            committed_a.contains(&frame),
            "{prop}: pre-crash frame {frame} missing from sidecar: {committed_a:?}"
        );
        assert_eq!(
            committed_a_hashes.get(&frame),
            pre_hashes.get(&frame),
            "{prop}: pre-crash frame {frame} hash changed after home kill"
        );
    }
    assert_clean_nodes(&[&cluster.workers[0], &cluster.workers[1], home], prop);
    assert!(
        verified_broker_pids(home, "--farm-home").is_empty(),
        "{prop}: home broker must be gone before resume"
    );
    let resumed_pid = home.resume_home(&[]).expect("resume home after hybrid kill");
    let new_home_pids = wait_home_resumed(home, &home_pids, Duration::from_secs(20), prop);
    assert!(
        new_home_pids.contains(&resumed_pid),
        "{prop}: resumed pid {resumed_pid} must hold the home broker lock: {new_home_pids:?}"
    );
    set_delays(0.0);
    wait_workers_idle_empty(
        home,
        &[wid0.as_str(), wid1.as_str()],
        Duration::from_secs(40),
        prop,
    );
    assert!(
        process_alive(film_pid),
        "{prop}: session daemon must remain alive after home resume"
    );
    assert_clean_nodes(&[home, &cluster.workers[0], &cluster.workers[1]], prop);
    let retry_job_id = submit_bg_sequence(
        &home.sb,
        "film",
        sequence_payload(&out_a, &frames, None),
        prop,
    );
    let retry_done = wait_job(&home.sb, "film", &retry_job_id, 40000, prop);
    assert_eq!(
        retry_done["state"].as_str(),
        Some("succeeded"),
        "{prop}: hybrid retry after home resume: {retry_done}"
    );
    assert_eq!(
        retry_done["result"]["frames_rendered"].as_u64(),
        Some(10),
        "{prop}: {retry_done}"
    );
    let expected_a = 10u64 - u64::try_from(committed_a.len()).expect("frame count");
    let retry_farm = wait_farm_job(
        home,
        Duration::from_secs(20),
        "hybrid retry farm job complete",
        prop,
        |j| {
            j["job"] == json!(retry_job_id)
                && j["stage"] == json!("complete")
                && j["verified"] == j["total"]
                && j["total"].as_u64() == Some(expected_a)
        },
    );
    assert_eq!(
        retry_farm["verified"].as_u64(),
        Some(expected_a),
        "{prop}: {retry_farm}"
    );
    let final_a = assert_final_frames(&out_a, &frames, prop);
    for (&frame, old) in &committed_a_hashes {
        assert_eq!(
            final_a.get(&frame),
            Some(old),
            "{prop}: retry rewrote verified frame {frame}"
        );
    }
    wait_workers_idle_empty(
        home,
        &[wid0.as_str(), wid1.as_str()],
        Duration::from_secs(20),
        prop,
    );

    // (b) Foreground pinned sequence on worker 0 waits through the home outage.
    set_delays(0.5);
    let pin_frames: Vec<i32> = (0..6).collect();
    let out_b = home.sb.path("home-kill-pinned-out");
    let payload_b = sequence_payload(&out_b, &pin_frames, Some(&wid0)).to_string();
    let mut pinned_child = spawn_ba_child(
        &home.sb,
        &[
            "--session",
            "film",
            "render.sequence",
            "--json",
            payload_b.as_str(),
        ],
        "pinned-home-kill",
    );
    let pre_b = wait_until_some(
        Duration::from_secs(45),
        Duration::from_millis(25),
        &format!("{prop}: pinned worker leased and a frame committed"),
        || {
            let st = home.status().ok()?;
            let w0 = farm_worker(&st, &wid0)?;
            let leased = w0["leased"].as_array().is_some_and(|a| !a.is_empty());
            let rendering = st
                .pointer("/farm/jobs")
                .and_then(Value::as_array)?
                .iter()
                .any(|j| {
                    j["session"] == json!("film")
                        && j["stage"] == json!("render")
                        && j["verified"].as_u64().unwrap_or(0) >= 1
                        && j["home_frames"] == json!(0)
                });
            let files = committed_png_frames(&out_b);
            (leased && rendering && (1..=5).contains(&files.len())).then_some(files)
        },
    )
    .unwrap_or_else(|e| {
        let logs = home.dump_logs();
        panic!("{prop}: {e:#}\n{logs}")
    });
    let pre_b_hashes = hashes_for(&out_b, &pre_b, prop);
    let home_pids_b = verified_broker_pids(home, "--farm-home");
    assert!(!home_pids_b.is_empty(), "{prop}: expected live home broker for pinned test");
    let killed_b = kill_home_broker_only(home, prop);
    assert!(
        !killed_b.is_empty(),
        "{prop}: expected home broker pids to be killed for pinned test"
    );
    assert!(
        process_alive(film_pid),
        "{prop}: session daemon must survive second home broker SIGKILL"
    );
    let until = Instant::now() + Duration::from_secs(1);
    wait_until(
        Duration::from_secs(4),
        Duration::from_millis(25),
        &format!("{prop}: pinned child keeps waiting during home outage"),
        || {
            if let Some(status) = pinned_child.try_wait() {
                let stderr = pinned_child.stderr_text();
                panic!("{prop}: pinned child exited during home outage: {status:?}\n{stderr}");
            }
            Instant::now() >= until
        },
    )
    .unwrap_or_else(|e| panic!("{prop}: {e:#}"));
    let committed_b = wait_sidecar_listing(&out_b, 1, 5, Duration::from_secs(10), prop);
    let committed_b_hashes = hashes_for(&out_b, &committed_b, prop);
    for &frame in &pre_b {
        assert!(
            committed_b.contains(&frame),
            "{prop}: pre-crash pinned frame {frame} missing from sidecar: {committed_b:?}"
        );
        assert_eq!(
            committed_b_hashes.get(&frame),
            pre_b_hashes.get(&frame),
            "{prop}: pre-crash pinned frame {frame} hash changed after home kill"
        );
    }
    let resumed_pid_b = home.resume_home(&[]).expect("resume home for pinned recovery");
    let new_pids_b = wait_home_resumed(home, &killed_b, Duration::from_secs(20), prop);
    assert!(
        new_pids_b.contains(&resumed_pid_b),
        "{prop}: resumed pid {resumed_pid_b} must hold the home broker lock: {new_pids_b:?}"
    );
    set_delays(0.0);
    let pin_status = pinned_child.wait_exit(Duration::from_secs(60)).unwrap_or_else(|e| {
        let stderr = pinned_child.stderr_text();
        panic!("{prop}: pinned child did not recover after home resume: {e:#}\n{stderr}")
    });
    let pin_stderr = pinned_child.stderr_text();
    assert!(
        pin_status.success(),
        "{prop}: pinned child failed after home resume: {pin_status:?}\n{pin_stderr}"
    );
    let pin_stdout = pinned_child.stdout_text();
    let pin_result = parse_child_result(&pin_stdout, prop);
    assert_eq!(
        pin_result["frames_rendered"].as_u64(),
        Some(6),
        "{prop}: {pin_result}"
    );
    let expected_b = 6u64 - u64::try_from(committed_b.len()).expect("frame count");
    let pin_farm = wait_farm_job(
        home,
        Duration::from_secs(20),
        "pinned farm job complete after home restart",
        prop,
        |j| {
            let single_lane = j["lanes"].as_array().is_some_and(|lanes| lanes.len() == 1);
            j["session"] == json!("film")
                && j["stage"] == json!("complete")
                && j["verified"] == j["total"]
                && j["total"].as_u64() == Some(expected_b)
                && j["home_frames"] == json!(0)
                && single_lane
                && job_lane_verified(j, &wid0) == Some(expected_b)
        },
    );
    assert_eq!(
        pin_farm["verified"].as_u64(),
        Some(expected_b),
        "{prop}: {pin_farm}"
    );
    let final_b = assert_final_frames(&out_b, &pin_frames, prop);
    for (&frame, old) in &committed_b_hashes {
        assert_eq!(
            final_b.get(&frame),
            Some(old),
            "{prop}: pinned recovery rewrote frame {frame}"
        );
    }
    wait_workers_idle_empty(
        home,
        &[wid0.as_str(), wid1.as_str()],
        Duration::from_secs(20),
        prop,
    );
    assert_clean_nodes(&[home, &cluster.workers[0], &cluster.workers[1]], prop);
    assert!(
        !verified_broker_pids(home, "--farm-home").is_empty(),
        "{prop}: home broker must be alive at the end"
    );
}

// ---------------------------------------------------------------------------
// P-BB-26-04-4: session daemon SIGKILL cancels the orphaned order
// ---------------------------------------------------------------------------

/// P-BB-26-04-4: SIGKILL of only the `film` session daemon mid-render leaves
/// the home broker untouched, cancels the orphaned job, kills render children
/// and returns both workers to idle; a fresh session `film2` granted to the
/// same workers renders four valid frames.
#[test]
fn p_bb_26_04_session_daemon_sigkill_mid_render_releases_workers() {
    let prop = "P-BB-26-04-4";
    let Some(real) = require_cycles(prop) else {
        return;
    };
    require_blood(prop);
    let slow = SlowCyclesRuntime::new(&real, 0.0, "p04-session").expect("slow cycles runtime");
    let cluster = cluster_and_scene_with("t26p04-session", 2, slow.bins.clone(), "film", prop);
    let home = &cluster.home;
    let wid0 = cluster.worker_ids[0].clone();
    let wid1 = cluster.worker_ids[1].clone();
    let set_delays = |secs: f64| {
        set_node_cycles_delay(&home.sb, secs);
        set_node_cycles_delay(&cluster.workers[0].sb, secs);
        set_node_cycles_delay(&cluster.workers[1].sb, secs);
    };
    set_delays(0.6);
    let frames: Vec<i32> = (0..10).collect();
    let out_dir = home.sb.path("session-kill-out");
    let job_id = submit_bg_sequence(
        &home.sb,
        "film",
        sequence_payload(&out_dir, &frames, None),
        prop,
    );
    let home_pids = verified_broker_pids(home, "--farm-home");
    assert!(!home_pids.is_empty(), "{prop}: expected a live home broker");
    wait_until_some(
        Duration::from_secs(45),
        Duration::from_millis(25),
        &format!("{prop}: both workers leased mid-render"),
        || {
            let st = home.status().ok()?;
            let w0 = farm_worker(&st, &wid0)?;
            let w1 = farm_worker(&st, &wid1)?;
            let leased = w0["leased"].as_array().is_some_and(|a| !a.is_empty())
                && w1["leased"].as_array().is_some_and(|a| !a.is_empty());
            let rendering = farm_job(&st, &job_id).is_some_and(|j| j["stage"] == json!("render"));
            (leased && rendering).then_some(())
        },
    )
    .unwrap_or_else(|e| {
        let logs = home.dump_logs();
        panic!("{prop}: {e:#}\n{logs}")
    });
    let film_lock = life_lock_path(&home.sb.runtime_dir, "film");
    let film_pids = wait_lock_holders(&film_lock, Duration::from_secs(10), prop);
    let non_broker: Vec<u32> = film_pids
        .iter()
        .copied()
        .filter(|pid| !home_pids.contains(pid))
        .collect();
    assert_eq!(
        non_broker.len(),
        1,
        "{prop}: expected one film session daemon lock holder; holders={film_pids:?} brokers={home_pids:?}"
    );
    let session_pid = non_broker[0];
    let cmd = pid_command(session_pid);
    assert!(
        cmd.contains("ba-daemon") && !cmd.contains("--farm-home"),
        "{prop}: session daemon pid {session_pid} has unexpected command {cmd:?}"
    );
    assert!(
        send_signal(session_pid, libc::SIGKILL),
        "{prop}: failed to SIGKILL film session daemon {session_pid}"
    );
    wait_until(
        Duration::from_secs(5),
        Duration::from_millis(20),
        &format!("{prop}: film life lock released"),
        || !is_flock_held(&film_lock),
    )
    .unwrap_or_else(|e| panic!("{prop}: {e:#}"));
    wait_until(
        Duration::from_secs(5),
        Duration::from_millis(20),
        &format!("{prop}: film session daemon exited"),
        || !process_alive(session_pid),
    )
    .unwrap_or_else(|e| panic!("{prop}: {e:#}"));
    assert_eq!(
        verified_broker_pids(home, "--farm-home"),
        home_pids,
        "{prop}: home broker must survive session daemon SIGKILL"
    );
    for &pid in &home_pids {
        assert!(process_alive(pid), "{prop}: home broker pid {pid} died");
    }
    let cancelled = wait_farm_job(
        home,
        Duration::from_secs(20),
        "orphaned film job cancelled",
        prop,
        |j| {
            j["session"] == json!("film")
                && j["job"] == json!(job_id)
                && j["stage"] == json!("cancelled")
        },
    );
    assert!(
        cancelled["verified"].as_u64().unwrap_or(10) < 10,
        "{prop}: orphaned job must be cancelled before completing: {cancelled}"
    );
    wait_workers_idle_empty(
        home,
        &[wid0.as_str(), wid1.as_str()],
        Duration::from_secs(25),
        prop,
    );
    assert_clean_nodes(&[home, &cluster.workers[0], &cluster.workers[1]], prop);

    set_delays(0.0);
    cluster
        .pair_worker("film2", 0)
        .expect("grant film2 to worker 0");
    cluster
        .pair_worker("film2", 1)
        .expect("grant film2 to worker 1");
    install_scene(&home.sb, "film2", prop, SCENE_SCRIPT);
    let frames2: Vec<i32> = (0..4).collect();
    let out2 = home.sb.path("session-film2-out");
    let job2 = submit_bg_sequence(
        &home.sb,
        "film2",
        sequence_payload(&out2, &frames2, None),
        prop,
    );
    let done2 = wait_job(&home.sb, "film2", &job2, 40000, prop);
    assert_eq!(
        done2["state"].as_str(),
        Some("succeeded"),
        "{prop}: fresh film2 sequence: {done2}"
    );
    assert_eq!(
        done2["result"]["frames_rendered"].as_u64(),
        Some(4),
        "{prop}: {done2}"
    );
    let _ = assert_final_frames(&out2, &frames2, prop);
    let farm2 = wait_farm_job(
        home,
        Duration::from_secs(20),
        "film2 farm job complete",
        prop,
        |j| {
            j["job"] == json!(job2)
                && j["session"] == json!("film2")
                && j["stage"] == json!("complete")
                && j["verified"] == json!(4)
                && j["total"] == json!(4)
        },
    );
    assert_eq!(farm2["verified"].as_u64(), Some(4), "{prop}: {farm2}");
    wait_workers_idle_empty(
        home,
        &[wid0.as_str(), wid1.as_str()],
        Duration::from_secs(20),
        prop,
    );
    assert_clean_nodes(&[home, &cluster.workers[0], &cluster.workers[1]], prop);
    assert_eq!(
        verified_broker_pids(home, "--farm-home"),
        home_pids,
        "{prop}: home broker changed during film2 recovery"
    );
}

// ---------------------------------------------------------------------------
// P-BB-26-04-5: ephemeral worker + home SIGKILL/restart
// ---------------------------------------------------------------------------

/// P-BB-26-04-5: an ephemeral worker running a --cloud-only --invite sequence
/// survives the home broker outage only until the fresh home rejects its
/// in-memory grant, then exits non-zero with zero sandbox processes left; a
/// paired persistent LAN worker reconnects idle and renders a valid frame.
#[test]
fn p_bb_26_04_ephemeral_worker_home_sigkill_and_restart_zero_orphans() {
    let prop = "P-BB-26-04-5";
    let Some(real) = require_cycles(prop) else {
        return;
    };
    require_blood(prop);
    let slow = SlowCyclesRuntime::new(&real, 0.0, "p04-eph").expect("slow cycles runtime");
    let cluster = cluster_and_scene_with("t26p04-eph", 1, slow.bins.clone(), "film", prop);
    let home = &cluster.home;
    let wid0 = cluster.worker_ids[0].clone();
    let (invite_id, token) = invite_cloud(home, "film", 180, prop);
    let eph = ephemeral_node("t26p04-eph-node", &slow.bins, 0.6);
    let mut eph_join =
        spawn_ephemeral(&eph.sb, &token, "eph-home-kill-join").expect("spawn ephemeral worker");
    wait_invite_state(home, &invite_id, Duration::from_secs(30), prop, |s| {
        s == "idle"
    });
    assert!(
        eph_join.try_wait().is_none(),
        "{prop}: ephemeral join CLI exited before the cloud run"
    );
    let cloud_frames: Vec<i32> = (0..6).collect();
    let cloud_out = home.sb.path("eph-home-kill-out");
    let cloud_payload = sequence_payload(&cloud_out, &cloud_frames, None).to_string();
    let mut cloud_cmd = home.sb.ba_cmd();
    cloud_cmd.args([
        "--session",
        "film",
        "render.sequence",
        "--json",
        cloud_payload.as_str(),
        "--cloud-only",
        "--invite",
        invite_id.as_str(),
    ]);
    let mut cloud_child = ChildGuard::spawn(cloud_cmd, &home.sb.logs_dir, "eph-cloud-only")
        .expect("spawn cloud-only child");
    wait_invite_state(home, &invite_id, Duration::from_secs(20), prop, |s| {
        s == "busy"
    });
    wait_until_some(
        Duration::from_secs(15),
        Duration::from_millis(25),
        &format!("{prop}: ephemeral renderer active"),
        || {
            let mut pids = render_child_pids(&eph);
            pids.extend(cycles_worker_pids(&eph));
            (!pids.is_empty()).then_some(())
        },
    )
    .unwrap_or_else(|e| panic!("{prop}: {e:#}"));
    let home_pids = verified_broker_pids(home, "--farm-home");
    assert!(!home_pids.is_empty(), "{prop}: expected live home broker");
    let film_pid = session_lock_pid(home, "film", Duration::from_secs(10), prop);
    let killed = kill_home_broker_only(home, prop);
    assert!(
        !killed.is_empty(),
        "{prop}: expected home broker pids to be killed"
    );
    assert!(
        process_alive(film_pid),
        "{prop}: session daemon must survive home broker SIGKILL"
    );
    let cloud_status = cloud_child.wait_exit(Duration::from_secs(15)).unwrap_or_else(|e| {
        let stderr = cloud_child.stderr_text();
        panic!("{prop}: cloud-only child did not fail on home SIGKILL: {e:#}\n{stderr}")
    });
    let cloud_stderr = cloud_child.stderr_text();
    assert!(
        !cloud_status.success(),
        "{prop}: cloud-only child must fail when home dies\n{cloud_stderr}"
    );
    assert_eq!(
        cloud_status.code(),
        Some(1),
        "{prop}: cloud-only broker loss must exit 1\n{cloud_stderr}"
    );
    assert_no_legacy_ba_code(prop, &cloud_stderr);
    let cloud_env = parse_child_error(&cloud_stderr, prop);
    assert_eq!(
        cloud_env.pointer("/error/code").and_then(Value::as_str),
        Some("BLENDER_ERROR"),
        "{prop}: {cloud_env}"
    );
    assert_eq!(
        cloud_env.pointer("/error/details/reason").and_then(Value::as_str),
        Some("broker_offline"),
        "{prop}: {cloud_env}"
    );
    assert!(
        eph_join.try_wait().is_none(),
        "{prop}: ephemeral join CLI exited while home was down"
    );
    assert!(
        !eph.broker_pids().is_empty(),
        "{prop}: ephemeral worker broker must stay alive while home is down"
    );
    let resumed_pid = home.resume_home(&[]).expect("resume home with LAN grant");
    let new_home_pids = wait_home_resumed(home, &home_pids, Duration::from_secs(20), prop);
    assert!(
        new_home_pids.contains(&resumed_pid),
        "{prop}: resumed pid {resumed_pid} must hold the home broker lock: {new_home_pids:?}"
    );
    set_node_cycles_delay(&eph.sb, 0.0);
    wait_worker_idle(home, &wid0, Duration::from_secs(45), prop);
    let eph_status = eph_join.wait_exit(Duration::from_secs(50)).unwrap_or_else(|e| {
        panic!("{prop}: ephemeral CLI did not exit after home rejected its session: {e:#}")
    });
    assert!(
        !eph_status.success(),
        "{prop}: ephemeral join CLI must exit non-zero on rejected resume"
    );
    assert_no_sandbox_procs(&eph.sb, Duration::from_secs(25), prop);
    assert!(
        eph.broker_pids().is_empty(),
        "{prop}: ephemeral broker lock must be released"
    );
    let frame_out = home.sb.path("eph-lan-recovery-out");
    let frame_frames = vec![0i32];
    let frame_payload = sequence_payload(&frame_out, &frame_frames, Some(&wid0));
    let frame_res = home
        .sb
        .ba_json("film", "render.sequence", &frame_payload)
        .expect("pinned LAN render after home resume");
    let frame_json = ok_json(&frame_res, prop);
    assert_eq!(
        frame_json["frames_rendered"].as_u64(),
        Some(1),
        "{prop}: {frame_json}"
    );
    let _ = assert_final_frames(&frame_out, &frame_frames, prop);
    let farm = wait_farm_job(
        home,
        Duration::from_secs(20),
        "LAN recovery frame job complete",
        prop,
        |j| {
            j["session"] == json!("film")
                && j["stage"] == json!("complete")
                && j["total"] == json!(1)
                && j["verified"] == json!(1)
                && job_lane_verified(j, &wid0) == Some(1)
        },
    );
    assert_eq!(farm["verified"].as_u64(), Some(1), "{prop}: {farm}");
    wait_workers_idle_empty(home, &[wid0.as_str()], Duration::from_secs(20), prop);
    assert_clean_nodes(&[home, &cluster.workers[0]], prop);
    assert!(
        !verified_broker_pids(home, "--farm-home").is_empty(),
        "{prop}: home broker must be alive at the end"
    );
}

// ---------------------------------------------------------------------------
// P-BB-26-04-6: post-crash corrupt frames, sidecar and stale temp repair PBT
// ---------------------------------------------------------------------------

/// P-BB-26-04-6: reusing one pinned worker cluster, interrupt a 6-frame
/// sequence after at least three verified frames, damage two committed PNGs
/// (one truncated, one IDAT bit-flip) and either keep, delete, corrupt-magic
/// or truncate the resume sidecar, plant stale .part files, clear the worker
/// delay and retry. Every frame must decode and match the local reference
/// render; intact committed frames keep their exact SHA-256 when the sidecar
/// is intact, the retry renders only the missing frames, and no new .part
/// files are left behind.
#[test]
fn p_bb_26_04_pbt_post_crash_corrupt_frames_and_sidecar_repair() {
    let prop = "P-BB-26-04-6";
    let Some(real) = require_cycles(prop) else {
        return;
    };
    require_blood(prop);
    let oracle = Sandbox::new("t26p04-oracle").expect("oracle sandbox");
    install_scene(&oracle, "oracle", prop, SCENE_SCRIPT);
    let oracle_dir = oracle.path("oracle-out");
    let oracle_frames: Vec<i32> = (0..6).collect();
    let oracle_out = oracle
        .ba_json(
            "oracle",
            "render.sequence",
            &sequence_payload(&oracle_dir, &oracle_frames, None),
        )
        .expect("local oracle render.sequence");
    let oracle_json = ok_json(&oracle_out, prop);
    assert_eq!(
        oracle_json["frames_rendered"].as_u64(),
        Some(6),
        "{prop}: local oracle result {oracle_json}"
    );
    let oracle_stats: Vec<ImageStats> = oracle_frames
        .iter()
        .map(|&frame| {
            check_png(
                &oracle_dir.join(format!("frame_{frame:04}.png")),
                128,
                128,
                prop,
            )
        })
        .collect();

    let slow = SlowCyclesRuntime::new(&real, 0.0, "p04-repair").expect("slow cycles runtime");
    let cluster = cluster_and_scene_with("t26p04-repair", 1, slow.bins.clone(), "film", prop);
    let home = &cluster.home;
    let w0 = &cluster.workers[0];
    let wid0 = cluster.worker_ids[0].clone();
    let mut case = 0u32;
    bb_property(
        "P-BB-26-04-6",
        3,
        gens::tuple((gens::u8_range(0..=2), gens::u8_range(0..=3))),
        |_cx, (variant, sidecar_mode)| {
            let out_dir = cluster.home.sb.path(format!("repair-{case}"));
            case += 1;
            let frames: Vec<i32> = (0..6).collect();
            set_node_cycles_delay(&w0.sb, 0.6);
            let job_id = submit_bg_sequence(
                &home.sb,
                "film",
                sequence_payload(&out_dir, &frames, Some(&wid0)),
                prop,
            );
            wait_until_some(
                Duration::from_secs(40),
                Duration::from_millis(25),
                &format!("{prop}: three committed frames before cancellation"),
                || {
                    let st = home.status().ok()?;
                    let job = farm_job(&st, &job_id)?;
                    let verified = job["verified"].as_u64().unwrap_or(0);
                    let files = committed_png_frames(&out_dir);
                    (job["stage"] == json!("render")
                        && verified >= 3
                        && (3..=5).contains(&files.len()))
                    .then_some(())
                },
            )
            .unwrap_or_else(|e| {
                let logs = home.dump_logs();
                panic!("{prop}: {e:#}\n{logs}")
            });
            let cancel_out = cancel_job(&home.sb, "film", &job_id, prop);
            assert_eq!(
                cancel_out["cancelled"].as_bool(),
                Some(true),
                "{prop}: cancel not accepted: {cancel_out}"
            );
            let terminal = wait_job(&home.sb, "film", &job_id, 30000, prop);
            assert_eq!(
                terminal["state"].as_str(),
                Some("cancelled"),
                "{prop}: cancelled terminal state: {terminal}"
            );
            wait_worker_idle(home, &wid0, Duration::from_secs(20), prop);
            let committed = wait_sidecar_listing(&out_dir, 3, 5, Duration::from_secs(10), prop);
            let mut pristine = BTreeMap::new();
            for &frame in &committed {
                let path = out_dir.join(format!("frame_{frame:04}.png"));
                check_png(&path, 128, 128, prop);
                pristine.insert(
                    frame,
                    file_sha256(&path).unwrap_or_else(|e| panic!("{prop}: hash: {e:#}")),
                );
            }
            let n = committed.len();
            let a_idx = usize::from(variant) % n;
            let b_idx = (a_idx + 1 + usize::from(sidecar_mode) % (n - 1)) % n;
            assert_ne!(a_idx, b_idx, "{prop}: damaged frames must differ");
            let frame_a = committed[a_idx];
            let frame_b = committed[b_idx];
            let path_a = out_dir.join(format!("frame_{frame_a:04}.png"));
            let path_b = out_dir.join(format!("frame_{frame_b:04}.png"));
            damage_png_truncate(&path_a, prop);
            damage_png_flip_idat(&path_b, sidecar_mode, prop);
            let sidecar = out_dir.join(RESUME_SIDECAR);
            match sidecar_mode {
                0 => assert!(
                    sidecar_frames(&out_dir).is_some(),
                    "{prop}: intact sidecar must stay readable"
                ),
                1 => {
                    fs::remove_file(&sidecar).expect("delete sidecar");
                }
                2 => {
                    let mut bytes = fs::read(&sidecar).expect("read sidecar");
                    assert!(bytes.len() >= 8, "{prop}: sidecar too short");
                    bytes[..8].copy_from_slice(b"JUNKJUNK");
                    fs::write(&sidecar, &bytes).expect("write corrupt sidecar");
                }
                _ => {
                    let bytes = fs::read(&sidecar).expect("read sidecar");
                    fs::write(&sidecar, &bytes[..bytes.len().min(20)])
                        .expect("write truncated sidecar");
                }
            }
            if sidecar_mode != 0 {
                assert!(
                    sidecar_frames(&out_dir).is_none(),
                    "{prop}: damaged sidecar must be rejected"
                );
            }
            let stale_part = out_dir.join(".frame_0003.png.part.99999.1");
            fs::write(&stale_part, b"partial-frame-write").expect("plant stale part");
            fs::write(
                out_dir.join(".baku-farm-resume.bin.part.99999.2"),
                b"partial-sidecar-write",
            )
            .expect("plant stale sidecar part");
            let parts_before: BTreeSet<String> = dir_entries(&out_dir)
                .into_iter()
                .filter(|name| name.contains(".part"))
                .collect();
            assert!(
                parts_before.contains(".frame_0003.png.part.99999.1"),
                "{prop}: planted stale part missing: {parts_before:?}"
            );
            set_node_cycles_delay(&w0.sb, 0.0);
            let retry_job = submit_bg_sequence(
                &home.sb,
                "film",
                sequence_payload(&out_dir, &frames, Some(&wid0)),
                prop,
            );
            let retry_done = wait_job(&home.sb, "film", &retry_job, 40000, prop);
            assert_eq!(
                retry_done["state"].as_str(),
                Some("succeeded"),
                "{prop}: repair retry failed: {retry_done}"
            );
            assert_eq!(
                retry_done["result"]["frames_rendered"].as_u64(),
                Some(6),
                "{prop}: {retry_done}"
            );
            let expected_total = if sidecar_mode == 0 {
                6u64 - u64::try_from(n - 2).expect("intact count")
            } else {
                6u64
            };
            let farm = wait_farm_job(
                home,
                Duration::from_secs(20),
                &format!("{prop}: repair farm job complete"),
                prop,
                |j| {
                    j["job"] == json!(retry_job)
                        && j["stage"] == json!("complete")
                        && j["verified"] == j["total"]
                        && j["total"].as_u64() == Some(expected_total)
                        && j["home_frames"] == json!(0)
                        && job_lane_verified(j, &wid0) == Some(expected_total)
                },
            );
            assert_eq!(
                farm["verified"].as_u64(),
                Some(expected_total),
                "{prop}: {farm}"
            );
            let entries = dir_entries(&out_dir);
            let non_dot: Vec<String> = entries
                .iter()
                .filter(|name| !name.starts_with('.'))
                .cloned()
                .collect();
            assert_eq!(
                non_dot,
                frame_names(&frames, "png"),
                "{prop}: output set {entries:?}"
            );
            assert!(
                !entries.iter().any(|name| name == RESUME_SIDECAR),
                "{prop}: sidecar survived completion: {entries:?}"
            );
            let mut hashes = BTreeSet::new();
            for &frame in &frames {
                let path = out_dir.join(format!("frame_{frame:04}.png"));
                let stats = check_png(&path, 128, 128, prop);
                let oracle_index = usize::try_from(frame).expect("frame index");
                assert_parity(&stats, &oracle_stats[oracle_index], 1.0, prop);
                hashes.insert(file_sha256(&path).expect("hash repaired frame"));
            }
            assert_eq!(
                hashes.len(),
                frames.len(),
                "{prop}: repaired frames must be distinct"
            );
            if sidecar_mode == 0 {
                for &frame in &committed {
                    if frame == frame_a || frame == frame_b {
                        continue;
                    }
                    let now = file_sha256(&out_dir.join(format!("frame_{frame:04}.png")))
                        .expect("hash intact frame");
                    assert_eq!(
                        pristine.get(&frame),
                        Some(&now),
                        "{prop}: intact frame {frame} must keep its exact SHA-256"
                    );
                }
            }
            let parts_after: BTreeSet<String> = dir_entries(&out_dir)
                .into_iter()
                .filter(|name| name.contains(".part"))
                .collect();
            assert!(
                parts_after.iter().all(|part| parts_before.contains(part)),
                "{prop}: retry created new partial temp files: before={parts_before:?} after={parts_after:?}"
            );
            wait_worker_idle(home, &wid0, Duration::from_secs(20), prop);
            assert_clean_nodes(&[home, w0], prop);
        },
    )
    .check();
}

/// `--cloud-only --invite` must never dispatch frames to a paired LAN worker
/// when the cloud worker dies/is revoked (or while it runs).
#[test]
#[ignore = "known-bug: crates/ba-daemon/src/farm/ipc.rs:819 passes the session's LAN generation to start_cloud_stream and crates/ba-farm/src/broker/cloud.rs:774-778,805-809 stores Access { lan: generation, skip_home: true }, so Access::includes (broker.rs:482-487) still admits paired LAN workers on --cloud-only renders and silently finishes on LAN when the cloud worker is killed and revoked"]
fn p_bb_26_04_cloud_only_must_not_use_paired_lan_worker() {
    let prop = "P-BB-26-04-CLOUD-LAN";
    let Some(real) = require_cycles(prop) else {
        return;
    };
    require_blood(prop);
    let slow = SlowCyclesRuntime::new(&real, 0.0, "p04-cloud-lan").expect("slow cycles");
    let cluster = FarmCluster::with_config(
        "t26p04-clan",
        1,
        json!({"loopback": true, "device": "CPU"}),
        Some(slow.bins.clone()),
    )
    .expect("cluster");
    cluster.pair_all("film", BOOT_WAIT).expect("pair LAN worker");
    install_scene(&cluster.home.sb, "film", prop, ANIM_CUBE_BLOOD);
    let (invite_id, token) = invite_cloud(&cluster.home, "film", 180, prop);
    let eph = ephemeral_node("t26p04-clan-eph", &slow.bins, 0.8);
    let mut eph_join = spawn_ephemeral(&eph.sb, &token, "eph-clan").expect("spawn ephemeral");
    wait_invite_state(&cluster.home, &invite_id, Duration::from_secs(30), prop, |s| s == "idle");
    clear_node_cycles_invocations(&cluster.home.sb);
    clear_node_cycles_invocations(&cluster.workers[0].sb);
    let out_dir = cluster.home.sb.path("cloud-only-lan-out");
    let frames: Vec<i32> = (0..6).collect();
    let payload = sequence_payload(&out_dir, &frames, None).to_string();
    let mut cmd = cluster.home.sb.ba_cmd();
    cmd.args([
        "--session",
        "film",
        "render.sequence",
        "--json",
        payload.as_str(),
        "--cloud-only",
        "--invite",
        invite_id.as_str(),
    ]);
    let mut child = ChildGuard::spawn(cmd, &cluster.home.sb.logs_dir, "cloud-only-lan")
        .expect("spawn cloud-only");
    wait_invite_state(&cluster.home, &invite_id, Duration::from_secs(20), prop, |s| s == "busy");
    let _ = kill_broker_hard(&eph, prop);
    cluster
        .home
        .sb
        .ba(&["worker", "revoke", invite_id.as_str()])
        .expect("revoke invite")
        .assert_ok(prop);
    let status = child.wait_exit(Duration::from_secs(30)).expect("wait cloud-only exit");
    let _ = eph_join.wait_exit(Duration::from_secs(15));
    assert_eq!(
        node_cycles_invocations(&cluster.workers[0].sb),
        0,
        "{prop}: --cloud-only dispatched frames to paired LAN worker"
    );
    assert!(
        !status.success(),
        "{prop}: --cloud-only must fail when its sole cloud worker is revoked"
    );
}

/// When the home broker is killed mid-render during a hybrid sequence (while
/// home is executing a local `Reply::Render` unit or between replies), the
/// session daemon must still classify the disconnect as `broker_offline` in
/// `error.details.reason` rather than returning a bare `BLENDER_ERROR`.
#[test]
#[ignore = "known-bug: crates/ba-daemon/src/farm/ipc.rs:1585-1586 maps local Pixels write errors with failed() instead of broker_failed(), and ipc.rs:1009 (plus ipc_bin.rs:111) calls set_read_timeout on every reply iteration where macOS returns EINVAL (os error 22) on a peer-closed AF_UNIX socket which is_broker_disconnect (ipc.rs:1123-1141) omits, dropping error.details.reason = 'broker_offline'"]
fn p_bb_26_04_home_sigkill_hybrid_tags_broker_offline() {
    let prop = "P-BB-26-04-BROKER-OFFLINE";
    let Some(real) = require_cycles(prop) else {
        return;
    };
    require_blood(prop);
    let slow = SlowCyclesRuntime::new(&real, 0.0, "p04-bo").expect("slow cycles runtime");
    let cluster = cluster_and_scene_with("t26p04-bo", 1, slow.bins.clone(), "film", prop);
    let home = &cluster.home;
    let wid0 = cluster.worker_ids[0].clone();
    set_node_cycles_delay(&home.sb, 3.0);
    set_node_cycles_delay(&cluster.workers[0].sb, 3.0);
    let frames: Vec<i32> = (0..6).collect();
    let out_dir = home.sb.path("home-kill-reason-out");
    let payload = sequence_payload(&out_dir, &frames, None).to_string();
    let mut child = spawn_ba_child(
        &home.sb,
        &["--session", "film", "render.sequence", "--json", payload.as_str()],
        "hybrid-broker-offline",
    );
    wait_until(
        Duration::from_secs(30),
        Duration::from_millis(25),
        &format!("{prop}: home started local render unit and worker leased"),
        || {
            let home_started = node_cycles_invocations(&home.sb) >= 1;
            let leased = home
                .status()
                .ok()
                .and_then(|st| farm_worker(&st, &wid0).cloned())
                .is_some_and(|w| w["leased"].as_array().is_some_and(|a| !a.is_empty()));
            home_started && leased
        },
    )
    .unwrap_or_else(|e| panic!("{prop}: {e:#}\n{}", home.dump_logs()));
    let killed = kill_home_broker_only(home, prop);
    assert!(!killed.is_empty(), "{prop}: expected home broker pids to be killed");
    let status = child
        .wait_exit(Duration::from_secs(20))
        .unwrap_or_else(|e| panic!("{prop}: child did not exit: {e:#}\n{}", child.stderr_text()));
    let stderr = child.stderr_text();
    assert!(!status.success(), "{prop}: hybrid render must fail after home SIGKILL\n{stderr}");
    let envelope = parse_child_error(&stderr, prop);
    assert_eq!(
        envelope.pointer("/error/code").and_then(Value::as_str),
        Some("BLENDER_ERROR"),
        "{prop}: {envelope}"
    );
    assert_eq!(
        envelope.pointer("/error/details/reason").and_then(Value::as_str),
        Some("broker_offline"),
        "{prop}: missing broker_offline reason: {envelope}"
    );
}
