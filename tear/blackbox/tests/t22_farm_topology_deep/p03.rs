//! T22-deep p03: multi-home and multi-session isolation, cross-home ticket,
//! join and revoke refusals, loopback route policy conflicts, and session
//! namespace property testing (stock GPU-free processes only).

use crate::farm_deep_common::*;
use ba_tear_bb::locks::{is_flock_held, wait_lock_gone};
use ba_tear_bb::oracles::{ImageStats, image_diff};
use ba_tear_bb::{
    CmdOut, FarmCluster, FarmNode, SandboxOpts, bb_property, require_blood, require_cycles,
    wait_path_gone,
};
use serde_json::{Value, json};
use std::collections::BTreeSet;
use std::fs;
use std::path::Path;
use std::time::Duration;
use tear_pbt::prelude::*;

const AXIS_RED: usize = 0;
const AXIS_GREEN: usize = 1;
const AXIS_BLUE: usize = 2;

fn pair_new_worker(
    home: &FarmNode,
    worker: &FarmNode,
    session: &str,
    wid: &str,
    prop: &str,
) -> (String, String, String) {
    let out = host_ticket(home, session, wid);
    out.assert_ok(prop);
    out.assert_no_legacy_error_codes(prop);
    let ticket = out.stdout.trim().to_owned();
    assert_eq!(
        out.stdout.lines().count(),
        1,
        "{prop}: host must emit exactly one ticket line: {}",
        out.summary()
    );
    assert!(
        !ticket.is_empty(),
        "{prop}: host must emit a ticket for a new worker: {}",
        out.summary()
    );
    let (home_id, invite_id, _expires) = parse_host_stderr(&out);
    assert!(is_lower_hex(&home_id, 64), "{prop}: bad home id {home_id}");
    assert!(is_lower_hex(&invite_id, 32), "{prop}: bad invite id {invite_id}");
    assert!(
        !out.stderr.contains(&ticket),
        "{prop}: host ticket echoed on stderr: {}",
        out.summary()
    );
    let join = join_stdin(worker, &ticket);
    join.assert_ok(prop);
    assert!(
        !join.stdout.contains(&ticket) && !join.stderr.contains(&ticket),
        "{prop}: join echoed ticket material: {}",
        join.summary()
    );
    assert!(
        join.stderr.contains(wid),
        "{prop}: join did not report worker id {wid}: {}",
        join.summary()
    );
    assert!(
        join.stderr.contains(&home_id),
        "{prop}: join did not report home id {home_id}: {}",
        join.summary()
    );
    (ticket, home_id, invite_id)
}

fn ensure_grant(home: &FarmNode, worker: &FarmNode, session: &str, wid: &str, prop: &str) {
    let out = host_ticket(home, session, wid);
    out.assert_ok(prop);
    let ticket = out.stdout.trim().to_owned();
    if ticket.is_empty() {
        assert!(
            out.stderr.contains("already trusted"),
            "{prop}: re-hosting paired worker for {session:?} must note already trusted: {}",
            out.summary()
        );
    } else {
        let join = join_stdin(worker, &ticket);
        join.assert_ok(prop);
    }
}

fn revoke_on_home(home: &FarmNode, id: &str, prop: &str) {
    let out = home
        .sb
        .ba(&["worker", "revoke", id])
        .unwrap_or_else(|error| panic!("{prop}: run worker revoke {id}: {error:#}"));
    out.assert_ok(prop);
    assert_eq!(
        out.stdout.trim(),
        format!("revoked {id}"),
        "{prop}: unexpected revoke output: {}",
        out.summary()
    );
}

fn wait_node_down(node: &FarmNode, prop: &str) {
    let lock = farm_path(&node.sb, "broker.lock");
    assert!(
        wait_lock_gone(&lock, Duration::from_secs(15)),
        "{prop}: broker lock {} still held on {}\n{}",
        lock.display(),
        node.name,
        node.dump_logs()
    );
    let socket = farm_path(&node.sb, "admin.sock");
    wait_path_gone(&socket, Duration::from_secs(5)).unwrap_or_else(|error| {
        panic!(
            "{prop}: admin socket {} not withdrawn on {}: {error:#}",
            socket.display(),
            node.name
        )
    });
}

fn revoke_worker_and_wait(home: &FarmNode, worker: &FarmNode, wid: &str, prop: &str) {
    revoke_on_home(home, wid, prop);
    wait_node_down(home, prop);
    wait_node_down(worker, prop);
}

fn assert_broker_up(node: &FarmNode, prop: &str) {
    let lock = farm_path(&node.sb, "broker.lock");
    assert!(
        is_flock_held(&lock),
        "{prop}: broker lock not held on {}: {}",
        node.name,
        node.dump_logs()
    );
    let socket = farm_path(&node.sb, "admin.sock");
    assert!(
        socket.exists(),
        "{prop}: admin socket missing on {}: {}",
        node.name,
        node.dump_logs()
    );
}

fn roster_remote_ids(status: &Value) -> Vec<String> {
    status
        .pointer("/farm/workers")
        .and_then(Value::as_array)
        .map(|workers| {
            workers
                .iter()
                .filter_map(|worker| worker.get("id").and_then(Value::as_str))
                .filter(|id| *id != "home")
                .map(str::to_owned)
                .collect()
        })
        .unwrap_or_default()
}

fn assert_roster_own_worker(status: &Value, wid: &str, prop: &str) {
    assert_eq!(
        status.pointer("/farm/role").and_then(Value::as_str),
        Some("home"),
        "{prop}: unexpected farm role: {status}"
    );
    assert_eq!(
        roster_remote_ids(status),
        vec![wid.to_owned()],
        "{prop}: roster must contain only its own worker {wid}: {status}"
    );
}

fn trust_snapshot(node: &FarmNode) -> Value {
    read_json(&trust_dir(node).join("workers.json"))
}

fn pinned_frame_params(png: &Path, worker: &str, frame: i32, no_wait: bool) -> Value {
    json!({
        "path": path_str(png),
        "frame": frame,
        "width": 64u32,
        "height": 48u32,
        "samples": 1u32,
        "engine": "CYCLES",
        "device": "CPU",
        "worker": worker,
        "attach": "none",
        "farm_calibration": "off",
        "no_wait": no_wait,
    })
}

fn assert_pinned_job(job: &Value, session: &str, wid: &str, prop: &str) {
    assert_eq!(
        job["session"].as_str(),
        Some(session),
        "{prop}: job session: {job}"
    );
    assert_eq!(job["total"].as_u64(), Some(1), "{prop}: job total: {job}");
    assert_eq!(
        job["verified"].as_u64(),
        Some(1),
        "{prop}: job verified: {job}"
    );
    assert_eq!(
        job["home_frames"].as_u64(),
        Some(0),
        "{prop}: pinned job used home frames: {job}"
    );
    assert_eq!(
        job["stage"].as_str(),
        Some("complete"),
        "{prop}: job stage: {job}"
    );
    let lanes = job["lanes"]
        .as_array()
        .unwrap_or_else(|| panic!("{prop}: job missing lanes: {job}"));
    assert!(!lanes.is_empty(), "{prop}: job has empty lanes: {job}");
    assert!(
        lanes.iter().all(|lane| lane["id"].as_str() == Some(wid)),
        "{prop}: job rendered on a foreign lane for {wid}: {job}"
    );
    let lane = lanes
        .iter()
        .find(|lane| lane["id"].as_str() == Some(wid))
        .unwrap_or_else(|| panic!("{prop}: job lane {wid} missing: {job}"));
    assert_eq!(
        lane["verified"].as_u64(),
        Some(1),
        "{prop}: lane verified count: {job}"
    );
}

fn render_pinned_and_check(
    home: &FarmNode,
    session: &str,
    wid: &str,
    png: &Path,
    frame: i32,
    prop: &str,
) -> ImageStats {
    let seen = farm_job_ids(home);
    let out = home
        .sb
        .ba_json(
            session,
            "render.frame",
            &pinned_frame_params(png, wid, frame, false),
        )
        .unwrap_or_else(|error| panic!("{prop}: pinned render.frame on {wid}: {error:#}"));
    let value = ok_json(&out, prop);
    assert_eq!(
        value["frame"].as_i64(),
        Some(i64::from(frame)),
        "{prop}: frame result: {value}"
    );
    assert_eq!(
        value["width"].as_u64(),
        Some(64),
        "{prop}: width result: {value}"
    );
    assert_eq!(
        value["height"].as_u64(),
        Some(48),
        "{prop}: height result: {value}"
    );
    assert_eq!(
        value["engine"].as_str(),
        Some("CYCLES"),
        "{prop}: engine result: {value}"
    );
    assert_eq!(
        value["device"].as_str(),
        Some("CPU"),
        "{prop}: device result: {value}"
    );
    let stats = check_png(png, 64, 48, prop);
    let job = wait_new_complete_job(home, session, &seen, Duration::from_secs(20), prop);
    assert_pinned_job(&job, session, wid, prop);
    wait_worker_idle(home, wid, Duration::from_secs(20), prop);
    stats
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

/// P-BB-22D-03-01: three independent homes with the same session name "main"
/// render distinct red/green/blue pinned frames concurrently without pixel or
/// job contamination; revoking home A leaves B and C paired, locked, idle and
/// still able to render a second frame.
#[test]
fn p_bb_22d_03_three_homes_same_session_concurrent_render_and_revoke_isolation() {
    let prop = "P-BB-22D-03-01";
    let Some(_) = require_cycles(prop) else {
        return;
    };
    require_blood(prop);

    let a = FarmCluster::new("t22d03-three-a", 1).expect("cluster A");
    let b = FarmCluster::new("t22d03-three-b", 1).expect("cluster B");
    let c = FarmCluster::new("t22d03-three-c", 1).expect("cluster C");
    let wid_a = a.worker_ids[0].clone();
    let wid_b = b.worker_ids[0].clone();
    let wid_c = c.worker_ids[0].clone();
    let (ticket_a, home_id_a, invite_a) =
        pair_new_worker(&a.home, &a.workers[0], "main", &wid_a, prop);
    let (ticket_b, home_id_b, invite_b) =
        pair_new_worker(&b.home, &b.workers[0], "main", &wid_b, prop);
    let (ticket_c, home_id_c, invite_c) =
        pair_new_worker(&c.home, &c.workers[0], "main", &wid_c, prop);
    let tickets = BTreeSet::from([ticket_a.as_str(), ticket_b.as_str(), ticket_c.as_str()]);
    let home_ids = BTreeSet::from([home_id_a.as_str(), home_id_b.as_str(), home_id_c.as_str()]);
    let invites = BTreeSet::from([invite_a.as_str(), invite_b.as_str(), invite_c.as_str()]);
    let all_ids = BTreeSet::from([
        home_id_a.as_str(),
        home_id_b.as_str(),
        home_id_c.as_str(),
        wid_a.as_str(),
        wid_b.as_str(),
        wid_c.as_str(),
    ]);
    assert_eq!(tickets.len(), 3, "{prop}: host tickets must be distinct");
    assert_eq!(home_ids.len(), 3, "{prop}: home IDs must be distinct");
    assert_eq!(invites.len(), 3, "{prop}: invite IDs must be distinct");
    assert_eq!(all_ids.len(), 6, "{prop}: home and worker IDs must be disjoint");

    wait_worker_idle(&a.home, &wid_a, Duration::from_secs(30), prop);
    wait_worker_idle(&b.home, &wid_b, Duration::from_secs(30), prop);
    wait_worker_idle(&c.home, &wid_c, Duration::from_secs(30), prop);
    assert_eq!(
        a.home.stored_self_id().as_deref(),
        Some(home_id_a.as_str()),
        "{prop}: home A identity mismatch"
    );
    assert_eq!(
        b.home.stored_self_id().as_deref(),
        Some(home_id_b.as_str()),
        "{prop}: home B identity mismatch"
    );
    assert_eq!(
        c.home.stored_self_id().as_deref(),
        Some(home_id_c.as_str()),
        "{prop}: home C identity mismatch"
    );
    assert_eq!(
        a.workers[0].stored_self_id().as_deref(),
        Some(wid_a.as_str()),
        "{prop}: worker A identity mismatch"
    );
    assert_eq!(
        b.workers[0].stored_self_id().as_deref(),
        Some(wid_b.as_str()),
        "{prop}: worker B identity mismatch"
    );
    assert_eq!(
        c.workers[0].stored_self_id().as_deref(),
        Some(wid_c.as_str()),
        "{prop}: worker C identity mismatch"
    );

    let nodes = [
        &a.home,
        &a.workers[0],
        &b.home,
        &b.workers[0],
        &c.home,
        &c.workers[0],
    ];
    let roots: BTreeSet<&Path> = nodes.iter().map(|node| node.sb.root.as_path()).collect();
    let runtimes: BTreeSet<&Path> = nodes
        .iter()
        .map(|node| node.sb.runtime_dir.as_path())
        .collect();
    let states: BTreeSet<&Path> = nodes
        .iter()
        .map(|node| node.sb.state_dir.as_path())
        .collect();
    let configs: BTreeSet<&Path> = nodes
        .iter()
        .map(|node| node.sb.config_home.as_path())
        .collect();
    let locks: BTreeSet<_> = nodes
        .iter()
        .map(|node| farm_path(&node.sb, "broker.lock"))
        .collect();
    assert_eq!(roots.len(), 6, "{prop}: sandbox roots must be distinct");
    assert_eq!(runtimes.len(), 6, "{prop}: runtime dirs must be distinct");
    assert_eq!(states.len(), 6, "{prop}: state dirs must be distinct");
    assert_eq!(configs.len(), 6, "{prop}: config dirs must be distinct");
    assert_eq!(locks.len(), 6, "{prop}: broker lock paths must be distinct");
    for node in nodes {
        assert_broker_up(node, prop);
        assert_no_login_service(&node.sb, prop);
    }
    let mut broker_pids = Vec::new();
    for (node, flag) in [
        (&a.home, "--farm-home"),
        (&a.workers[0], "--farm-worker"),
        (&b.home, "--farm-home"),
        (&b.workers[0], "--farm-worker"),
        (&c.home, "--farm-home"),
        (&c.workers[0], "--farm-worker"),
    ] {
        let found = verified_broker_pids(node, flag);
        assert_eq!(
            found.len(),
            1,
            "{prop}: expected one {flag} broker on {}: {}",
            node.name,
            node.dump_logs()
        );
        broker_pids.extend(found);
    }
    let unique_pids: BTreeSet<u32> = broker_pids.iter().copied().collect();
    assert_eq!(
        unique_pids.len(),
        broker_pids.len(),
        "{prop}: independent clusters shared a broker process: {broker_pids:?}"
    );
    for (home, wid) in [(&a.home, &wid_a), (&b.home, &wid_b), (&c.home, &wid_c)] {
        let status = home.status().expect("home status");
        assert_roster_own_worker(&status, wid, prop);
    }

    install_scene(
        &a.home.sb,
        "main",
        prop,
        &colored_scene_blood("box", 0.85, 0.05, 0.05, 1),
    );
    install_scene(
        &b.home.sb,
        "main",
        prop,
        &colored_scene_blood("sphere", 0.05, 0.85, 0.05, 1),
    );
    install_scene(
        &c.home.sb,
        "main",
        prop,
        &colored_scene_blood("cylinder", 0.05, 0.05, 0.85, 1),
    );

    let out_a = a.home.sb.path("out-a");
    let out_b = b.home.sb.path("out-b");
    let out_c = c.home.sb.path("out-c");
    for dir in [&out_a, &out_b, &out_c] {
        fs::create_dir_all(dir).unwrap_or_else(|error| panic!("{prop}: create output dir: {error:#}"));
    }
    let png_a0 = out_a.join("frame_0000.png");
    let png_b0 = out_b.join("frame_0000.png");
    let png_c0 = out_c.join("frame_0000.png");
    let seen_a = farm_job_ids(&a.home);
    let seen_b = farm_job_ids(&b.home);
    let seen_c = farm_job_ids(&c.home);
    let specs = [
        (&a.home.sb, wid_a.as_str(), png_a0.as_path(), 0i32),
        (&b.home.sb, wid_b.as_str(), png_b0.as_path(), 0i32),
        (&c.home.sb, wid_c.as_str(), png_c0.as_path(), 0i32),
    ];
    let barrier = std::sync::Barrier::new(3);
    let results: Vec<CmdOut> = std::thread::scope(|scope| {
        let barrier_ref = &barrier;
        let handles: Vec<_> = specs
            .iter()
            .map(|spec| {
                let (sb, wid, path, frame) = *spec;
                let params = pinned_frame_params(path, wid, frame, false);
                scope.spawn(move || {
                    barrier_ref.wait();
                    sb.ba_json("main", "render.frame", &params).unwrap_or_else(|error| {
                        panic!("{prop}: concurrent pinned render.frame: {error:#}")
                    })
                })
            })
            .collect();
        handles
            .into_iter()
            .map(|handle| handle.join().unwrap_or_else(|_| panic!("{prop}: render thread panicked")))
            .collect()
    });
    let checks = [
        ("A red box", AXIS_RED, png_a0.as_path()),
        ("B green sphere", AXIS_GREEN, png_b0.as_path()),
        ("C blue cylinder", AXIS_BLUE, png_c0.as_path()),
    ];
    let mut stats = Vec::new();
    for (out, (label, axis, path)) in results.iter().zip(checks) {
        let value = ok_json(out, prop);
        assert_eq!(
            value["frame"].as_i64(),
            Some(0),
            "{prop}: {label}: {value}"
        );
        assert_eq!(
            value["width"].as_u64(),
            Some(64),
            "{prop}: {label}: {value}"
        );
        assert_eq!(
            value["height"].as_u64(),
            Some(48),
            "{prop}: {label}: {value}"
        );
        assert_eq!(
            value["engine"].as_str(),
            Some("CYCLES"),
            "{prop}: {label}: {value}"
        );
        assert_eq!(
            value["device"].as_str(),
            Some("CPU"),
            "{prop}: {label}: {value}"
        );
        let image = check_png(path, 64, 48, prop);
        assert_dominant(&image, axis, label, prop);
        stats.push(image);
    }
    let diff_ab = image_diff(&stats[0], &stats[1]).expect("diff A/B");
    let diff_ac = image_diff(&stats[0], &stats[2]).expect("diff A/C");
    let diff_bc = image_diff(&stats[1], &stats[2]).expect("diff B/C");
    for (name, diff) in [("A/B", &diff_ab), ("A/C", &diff_ac), ("B/C", &diff_bc)] {
        assert!(
            diff.changed_frac > 0.1,
            "{prop}: renders {name} not visually distinct: changed_frac={}",
            diff.changed_frac
        );
    }
    let job_a = wait_new_complete_job(&a.home, "main", &seen_a, Duration::from_secs(20), prop);
    let job_b = wait_new_complete_job(&b.home, "main", &seen_b, Duration::from_secs(20), prop);
    let job_c = wait_new_complete_job(&c.home, "main", &seen_c, Duration::from_secs(20), prop);
    assert_pinned_job(&job_a, "main", &wid_a, prop);
    assert_pinned_job(&job_b, "main", &wid_b, prop);
    assert_pinned_job(&job_c, "main", &wid_c, prop);

    revoke_worker_and_wait(&a.home, &a.workers[0], &wid_a, prop);
    assert_eq!(
        admin_id(&a.workers[0].sb),
        (wid_a.clone(), false),
        "{prop}: revoked worker A must be unpaired"
    );
    for (cluster, wid, label) in [(&b, &wid_b, "B"), (&c, &wid_c, "C")] {
        assert_broker_up(&cluster.home, prop);
        assert_broker_up(&cluster.workers[0], prop);
        assert_eq!(
            admin_id(&cluster.workers[0].sb),
            (wid.clone(), true),
            "{prop}: {label} worker must stay paired after revoking A"
        );
        wait_worker_idle(&cluster.home, wid, Duration::from_secs(20), prop);
        let status = cluster.home.status().expect("home status");
        assert_roster_own_worker(&status, wid, prop);
    }
    assert!(
        !is_flock_held(&farm_path(&a.home.sb, "broker.lock")),
        "{prop}: revoked cluster A home broker restarted unexpectedly"
    );
    assert!(
        !is_flock_held(&farm_path(&a.workers[0].sb, "broker.lock")),
        "{prop}: revoked cluster A worker broker restarted unexpectedly"
    );

    let out_b2 = b.home.sb.path("out-b2");
    let out_c2 = c.home.sb.path("out-c2");
    for dir in [&out_b2, &out_c2] {
        fs::create_dir_all(dir).unwrap_or_else(|error| panic!("{prop}: create second output dir: {error:#}"));
    }
    let png_b1 = out_b2.join("frame_0001.png");
    let png_c1 = out_c2.join("frame_0001.png");
    let seen_b2 = farm_job_ids(&b.home);
    let seen_c2 = farm_job_ids(&c.home);
    let specs2 = [
        (&b.home.sb, wid_b.as_str(), png_b1.as_path(), 1i32),
        (&c.home.sb, wid_c.as_str(), png_c1.as_path(), 1i32),
    ];
    let barrier = std::sync::Barrier::new(2);
    let results2: Vec<CmdOut> = std::thread::scope(|scope| {
        let barrier_ref = &barrier;
        let handles: Vec<_> = specs2
            .iter()
            .map(|spec| {
                let (sb, wid, path, frame) = *spec;
                let params = pinned_frame_params(path, wid, frame, false);
                scope.spawn(move || {
                    barrier_ref.wait();
                    sb.ba_json("main", "render.frame", &params).unwrap_or_else(|error| {
                        panic!("{prop}: second-frame pinned render.frame: {error:#}")
                    })
                })
            })
            .collect();
        handles
            .into_iter()
            .map(|handle| handle.join().unwrap_or_else(|_| panic!("{prop}: render thread panicked")))
            .collect()
    });
    for (out, (label, axis, path)) in results2.iter().zip([
        ("B green sphere frame1", AXIS_GREEN, png_b1.as_path()),
        ("C blue cylinder frame1", AXIS_BLUE, png_c1.as_path()),
    ]) {
        let value = ok_json(out, prop);
        assert_eq!(
            value["frame"].as_i64(),
            Some(1),
            "{prop}: {label}: {value}"
        );
        assert_eq!(
            value["width"].as_u64(),
            Some(64),
            "{prop}: {label}: {value}"
        );
        assert_eq!(
            value["height"].as_u64(),
            Some(48),
            "{prop}: {label}: {value}"
        );
        let image = check_png(path, 64, 48, prop);
        assert_dominant(&image, axis, label, prop);
    }
    let job_b2 = wait_new_complete_job(&b.home, "main", &seen_b2, Duration::from_secs(20), prop);
    let job_c2 = wait_new_complete_job(&c.home, "main", &seen_c2, Duration::from_secs(20), prop);
    assert_pinned_job(&job_b2, "main", &wid_b, prop);
    assert_pinned_job(&job_c2, "main", &wid_c, prop);
    for (cluster, wid) in [(&b, &wid_b), (&c, &wid_c)] {
        wait_worker_idle(&cluster.home, wid, Duration::from_secs(20), prop);
        assert_broker_up(&cluster.home, prop);
        assert_broker_up(&cluster.workers[0], prop);
    }

    revoke_worker_and_wait(&b.home, &b.workers[0], &wid_b, prop);
    revoke_worker_and_wait(&c.home, &c.workers[0], &wid_c, prop);
}

/// P-BB-22D-03-02: cross-home tickets, joins, revokes and unhosts are refused
/// without mutating either trust store or the other home's pairing; a cloud
/// invite on A is unknown on B; a pinned render on B's worker is unauthorized
/// on A.
#[test]
fn p_bb_22d_03_cross_home_ticket_join_and_revoke_refusals() {
    let prop = "P-BB-22D-03-02";
    let a = FarmCluster::new("t22d03-cross-a", 1).expect("cluster A");
    let b = FarmCluster::new("t22d03-cross-b", 1).expect("cluster B");
    let wid_a = a.worker_ids[0].clone();
    let wid_b = b.worker_ids[0].clone();
    let (_ticket_a, home_id_a, _invite_a) =
        pair_new_worker(&a.home, &a.workers[0], "main", &wid_a, prop);
    let (_ticket_b, home_id_b, _invite_b) =
        pair_new_worker(&b.home, &b.workers[0], "main", &wid_b, prop);
    assert_ne!(home_id_a, home_id_b, "{prop}: home IDs must differ");
    assert_ne!(wid_a, wid_b, "{prop}: worker IDs must differ");
    wait_worker_idle(&a.home, &wid_a, Duration::from_secs(30), prop);
    wait_worker_idle(&b.home, &wid_b, Duration::from_secs(30), prop);
    let u = FarmNode::new("t22d03-cross-u", "u").expect("fresh node U");
    let uid = u.id().expect("fresh worker id");
    assert!(is_lower_hex(&uid, 64), "{prop}: bad fresh worker id {uid}");
    assert_ne!(uid, wid_a, "{prop}: fresh worker id collides with A");
    assert_ne!(uid, wid_b, "{prop}: fresh worker id collides with B");

    // (a) A's paired worker refuses a ticket from B for its own identity.
    let host_b_for_a = host_ticket(&b.home, "main", &wid_a);
    host_b_for_a.assert_ok(prop);
    let ticket_b_for_a = host_b_for_a.stdout.trim().to_owned();
    assert!(
        !ticket_b_for_a.is_empty(),
        "{prop}: B must issue a ticket for A's worker id: {}",
        host_b_for_a.summary()
    );
    let (host_b_home, inv_b_for_a, _) = parse_host_stderr(&host_b_for_a);
    assert_eq!(host_b_home, home_id_b, "{prop}: B ticket home id");
    let join_b_on_a = join_stdin(&a.workers[0], &ticket_b_for_a);
    join_b_on_a.assert_exit(prop, 1);
    assert!(
        !join_b_on_a.stdout.contains(&ticket_b_for_a)
            && !join_b_on_a.stderr.contains(&ticket_b_for_a),
        "{prop}: refused join echoed ticket material: {}",
        join_b_on_a.summary()
    );
    assert!(
        join_b_on_a.stderr.contains("already paired"),
        "{prop}: paired worker join refusal must mention already paired: {}",
        join_b_on_a.summary()
    );
    assert!(
        !join_b_on_a.stderr.contains("panicked at "),
        "{prop}: paired worker join refusal panicked: {}",
        join_b_on_a.summary()
    );
    assert_eq!(
        admin_id(&a.workers[0].sb),
        (wid_a.clone(), true),
        "{prop}: worker A must remain paired to A"
    );
    wait_worker_idle(&a.home, &wid_a, Duration::from_secs(20), prop);
    assert_roster_own_worker(&a.home.status().expect("A status"), &wid_a, prop);
    assert_roster_own_worker(&b.home.status().expect("B status"), &wid_b, prop);

    // (b) A's ticket for a fresh worker identity is refused by B's worker.
    let host_a_for_u = host_ticket(&a.home, "main", &uid);
    host_a_for_u.assert_ok(prop);
    let ticket_a_for_u = host_a_for_u.stdout.trim().to_owned();
    assert!(
        !ticket_a_for_u.is_empty(),
        "{prop}: A must issue a ticket for U: {}",
        host_a_for_u.summary()
    );
    let (host_a_home, inv_a_for_u, _) = parse_host_stderr(&host_a_for_u);
    assert_eq!(host_a_home, home_id_a, "{prop}: A ticket home id");
    let join_u_on_b = join_stdin(&b.workers[0], &ticket_a_for_u);
    join_u_on_b.assert_exit(prop, 1);
    assert!(
        !join_u_on_b.stdout.contains(&ticket_a_for_u)
            && !join_u_on_b.stderr.contains(&ticket_a_for_u),
        "{prop}: misbound join echoed ticket material: {}",
        join_u_on_b.summary()
    );
    assert!(
        join_u_on_b
            .stderr
            .contains("different worker identity"),
        "{prop}: misbound join must report identity mismatch: {}",
        join_u_on_b.summary()
    );
    assert!(
        !join_u_on_b.stderr.contains("panicked at "),
        "{prop}: misbound join panicked: {}",
        join_u_on_b.summary()
    );
    assert_eq!(
        admin_id(&b.workers[0].sb),
        (wid_b.clone(), true),
        "{prop}: worker B must remain paired to B"
    );
    wait_worker_idle(&b.home, &wid_b, Duration::from_secs(20), prop);
    // `--farm-admin inspect` tracks cloud invites only; verify the LAN invite
    // for U is still pending in A's trust state after B's misbound join.
    let a_trust_after_u = trust_snapshot(&a.home);
    assert!(
        a_trust_after_u.to_string().contains(&inv_a_for_u),
        "{prop}: unredeemed LAN invite {inv_a_for_u} for U must stay pending on A: {a_trust_after_u}"
    );
    assert_roster_own_worker(&a.home.status().expect("A status"), &wid_a, prop);
    assert_roster_own_worker(&b.home.status().expect("B status"), &wid_b, prop);

    // (d, part 1) A's cloud invitation is unknown on B.
    let (inv_cloud, token) = invite_cloud(&a.home, "main", 60, prop);
    assert!(!token.is_empty(), "{prop}: cloud invite token is empty");
    assert_eq!(
        inspect_invite(&a.home, &inv_cloud),
        "pending",
        "{prop}: cloud invite must be pending on A"
    );
    assert_eq!(
        inspect_invite(&b.home, &inv_cloud),
        "gone",
        "{prop}: A's cloud invite id must be gone on B"
    );

    let snapshot_before = [
        trust_snapshot(&a.home),
        trust_snapshot(&a.workers[0]),
        trust_snapshot(&b.home),
        trust_snapshot(&b.workers[0]),
    ];

    // (c) A cannot revoke or unhost B's worker.
    let rev_b_on_a = a
        .home
        .sb
        .ba(&["worker", "revoke", &wid_b])
        .expect("revoke B worker on A");
    rev_b_on_a.assert_err(prop);
    assert!(
        rev_b_on_a.stdout.trim().is_empty(),
        "{prop}: refused revoke wrote stdout: {}",
        rev_b_on_a.summary()
    );
    assert!(
        rev_b_on_a.stderr.contains("unknown worker or invitation"),
        "{prop}: cross-home revoke refusal text: {}",
        rev_b_on_a.summary()
    );
    let un_b_on_a = a
        .home
        .sb
        .ba_session("main", &["worker", "unhost", &wid_b])
        .expect("unhost B worker on A");
    un_b_on_a.assert_err(prop);
    assert!(
        un_b_on_a.stdout.trim().is_empty(),
        "{prop}: refused unhost wrote stdout: {}",
        un_b_on_a.summary()
    );
    assert!(
        un_b_on_a.stderr.contains("not hosted for session 'main'"),
        "{prop}: cross-home unhost refusal text: {}",
        un_b_on_a.summary()
    );

    // (d, part 2) B cannot revoke A's cloud invitation and A's stays pending.
    let rev_cloud_on_b = b
        .home
        .sb
        .ba(&["worker", "revoke", &inv_cloud])
        .expect("revoke A invite on B");
    rev_cloud_on_b.assert_err(prop);
    assert!(
        rev_cloud_on_b.stdout.trim().is_empty(),
        "{prop}: refused cloud invite revoke wrote stdout: {}",
        rev_cloud_on_b.summary()
    );
    assert!(
        rev_cloud_on_b
            .stderr
            .contains("unknown worker or invitation"),
        "{prop}: cross-home invite revoke refusal text: {}",
        rev_cloud_on_b.summary()
    );
    assert_eq!(
        inspect_invite(&a.home, &inv_cloud),
        "pending",
        "{prop}: B's refused revoke must leave A's invite pending"
    );

    // (e) A cannot pin-render on B's worker without a session grant.
    a.home
        .sb
        .ba_json("main", "session.reset", &json!({}))
        .expect("reset session main on A")
        .assert_ok(prop);
    let blocked_png = a.home.sb.path("cross-home-blocked.png");
    let mut params = pinned_frame_params(&blocked_png, &wid_b, 0, true);
    params["view"] = json!({
        "location": [0.0, -5.0, 2.0],
        "target": [0.0, 0.0, 0.0],
    });
    let blocked = a
        .home
        .sb
        .ba_json("main", "render.frame", &params)
        .expect("cross-home pinned render");
    let envelope = err_envelope_code(&blocked, prop, "INVALID_STATE", 5);
    assert_eq!(
        envelope.pointer("/error/details/reason").and_then(Value::as_str),
        Some("unknown_offline_or_unauthorized"),
        "{prop}: unexpected cross-home render reason: {envelope}"
    );
    let available = envelope
        .pointer("/error/details/available_workers")
        .and_then(Value::as_array)
        .unwrap_or_else(|| panic!("{prop}: missing available_workers: {envelope}"));
    let ids: Vec<&str> = available.iter().filter_map(Value::as_str).collect();
    assert!(ids.contains(&"home"), "{prop}: {envelope}");
    assert!(
        ids.contains(&wid_a.as_str()),
        "{prop}: available_workers missing own worker: {envelope}"
    );
    assert!(
        !ids.contains(&wid_b.as_str()),
        "{prop}: unauthorized foreign worker listed: {envelope}"
    );
    assert!(!blocked_png.exists(), "{prop}: refused render wrote output");
    assert!(
        !envelope.to_string().contains(&wid_b),
        "{prop}: refused render echoed the unauthorized worker id: {envelope}"
    );

    assert_eq!(
        admin_id(&b.workers[0].sb),
        (wid_b.clone(), true),
        "{prop}: worker B pairing changed after cross-home refusals"
    );
    wait_worker_idle(&b.home, &wid_b, Duration::from_secs(20), prop);
    assert_roster_own_worker(&b.home.status().expect("B status"), &wid_b, prop);
    for node in [&a.home, &a.workers[0], &b.home, &b.workers[0]] {
        assert_broker_up(node, prop);
    }
    let snapshot_after = [
        trust_snapshot(&a.home),
        trust_snapshot(&a.workers[0]),
        trust_snapshot(&b.home),
        trust_snapshot(&b.workers[0]),
    ];
    assert_eq!(
        snapshot_after, snapshot_before,
        "{prop}: refused cross-home operations mutated a trust store"
    );

    revoke_on_home(&b.home, &inv_b_for_a, prop);
    revoke_on_home(&a.home, &inv_a_for_u, prop);
    revoke_on_home(&a.home, &inv_cloud, prop);
    revoke_worker_and_wait(&a.home, &a.workers[0], &wid_a, prop);
    revoke_worker_and_wait(&b.home, &b.workers[0], &wid_b, prop);
    assert!(
        !is_flock_held(&farm_path(&u.sb, "broker.lock")),
        "{prop}: fresh unpaired node U never runs a broker"
    );
}

/// P-BB-22D-03-03: per-session grants isolate pinned dispatch; unhosting S1
/// from a worker shared with S2 fences and reconnects that worker, after which
/// S2 still renders on it while S1 continues on its own worker.
#[test]
fn p_bb_22d_03_multi_session_grant_and_unhost_isolation() {
    let prop = "P-BB-22D-03-03";
    let Some(_) = require_cycles(prop) else {
        return;
    };
    require_blood(prop);
    let cluster = FarmCluster::new("t22d03-sessions", 2).expect("two-worker cluster");
    let home = &cluster.home;
    let w0 = &cluster.workers[0];
    let w1 = &cluster.workers[1];
    let wid0 = cluster.worker_ids[0].clone();
    let wid1 = cluster.worker_ids[1].clone();
    let (_t0, home_id0, _inv0) = pair_new_worker(home, w0, "s1", &wid0, prop);
    let (_t1, home_id1, _inv1) = pair_new_worker(home, w1, "s1", &wid1, prop);
    assert_eq!(
        home_id0, home_id1,
        "{prop}: both workers must pair with the same home"
    );
    ensure_grant(home, w1, "s2", &wid1, prop);
    wait_worker_idle(home, &wid0, Duration::from_secs(30), prop);
    wait_worker_idle(home, &wid1, Duration::from_secs(30), prop);
    let roster: BTreeSet<String> = roster_remote_ids(&home.status().expect("home status"))
        .into_iter()
        .collect();
    assert_eq!(
        roster,
        BTreeSet::from([wid0.clone(), wid1.clone()]),
        "{prop}: home roster must contain exactly both own workers"
    );

    install_scene(
        &home.sb,
        "s1",
        prop,
        &colored_scene_blood("box", 0.85, 0.05, 0.05, 1),
    );
    install_scene(
        &home.sb,
        "s2",
        prop,
        &colored_scene_blood("cylinder", 0.05, 0.05, 0.85, 1),
    );

    let cross_png = home.sb.path("s2-on-w0.png");
    let cross = home
        .sb
        .ba_json(
            "s2",
            "render.frame",
            &pinned_frame_params(&cross_png, &wid0, 0, true),
        )
        .expect("s2 pinned to w0");
    let envelope = err_envelope_code(&cross, prop, "INVALID_STATE", 5);
    assert_eq!(
        envelope.pointer("/error/details/reason").and_then(Value::as_str),
        Some("unknown_offline_or_unauthorized"),
        "{prop}: cross-session pin reason: {envelope}"
    );
    let available = envelope
        .pointer("/error/details/available_workers")
        .and_then(Value::as_array)
        .unwrap_or_else(|| panic!("{prop}: missing available_workers: {envelope}"));
    let ids: Vec<&str> = available.iter().filter_map(Value::as_str).collect();
    assert!(ids.contains(&"home"), "{prop}: {envelope}");
    assert!(
        ids.contains(&wid1.as_str()),
        "{prop}: available_workers missing s2 worker: {envelope}"
    );
    assert!(
        !ids.contains(&wid0.as_str()),
        "{prop}: ungranted worker w0 listed for s2: {envelope}"
    );
    assert!(!cross_png.exists(), "{prop}: refused s2 render wrote output");

    let s1_w0_png = home.sb.path("s1-w0.png");
    let red_w0 = render_pinned_and_check(home, "s1", &wid0, &s1_w0_png, 0, prop);
    assert_dominant(&red_w0, AXIS_RED, "s1/w0", prop);
    let s1_w1_png = home.sb.path("s1-w1.png");
    let red_w1 = render_pinned_and_check(home, "s1", &wid1, &s1_w1_png, 0, prop);
    assert_dominant(&red_w1, AXIS_RED, "s1/w1", prop);
    let s2_w1_png = home.sb.path("s2-w1.png");
    let blue_w1 = render_pinned_and_check(home, "s2", &wid1, &s2_w1_png, 0, prop);
    assert_dominant(&blue_w1, AXIS_BLUE, "s2/w1", prop);
    let diff = image_diff(&red_w0, &blue_w1).expect("diff red/blue");
    assert!(
        diff.changed_frac > 0.1,
        "{prop}: red and blue session frames are not distinct: {}",
        diff.changed_frac
    );

    let unhost = home
        .sb
        .ba_session("s1", &["worker", "unhost", &wid1])
        .expect("unhost s1 from w1");
    unhost.assert_ok(prop);
    assert_eq!(
        unhost.stdout.trim(),
        format!("unhosted {wid1} from s1"),
        "{prop}: unexpected unhost output: {}",
        unhost.summary()
    );
    assert!(
        is_flock_held(&farm_path(&home.sb, "broker.lock")),
        "{prop}: home broker must stay active while s2 grant remains"
    );
    assert_eq!(
        admin_id(&w1.sb),
        (wid1.clone(), true),
        "{prop}: unhost must keep worker pairing"
    );

    let refused_png = home.sb.path("s1-after-unhost-w1.png");
    let refused = home
        .sb
        .ba_json(
            "s1",
            "render.frame",
            &pinned_frame_params(&refused_png, &wid1, 0, true),
        )
        .expect("s1 pinned to unhosted w1");
    let envelope = err_envelope_code(&refused, prop, "INVALID_STATE", 5);
    assert_eq!(
        envelope.pointer("/error/details/reason").and_then(Value::as_str),
        Some("unknown_offline_or_unauthorized"),
        "{prop}: unhosted pin reason: {envelope}"
    );
    let available = envelope
        .pointer("/error/details/available_workers")
        .and_then(Value::as_array)
        .unwrap_or_else(|| panic!("{prop}: missing available_workers: {envelope}"));
    let ids: Vec<&str> = available.iter().filter_map(Value::as_str).collect();
    assert!(ids.contains(&"home"), "{prop}: {envelope}");
    assert!(
        ids.contains(&wid0.as_str()),
        "{prop}: available_workers missing s1 worker: {envelope}"
    );
    assert!(
        !ids.contains(&wid1.as_str()),
        "{prop}: unhosted worker w1 still listed for s1: {envelope}"
    );
    assert!(!refused_png.exists(), "{prop}: refused s1 render wrote output");

    wait_worker_idle(home, &wid1, Duration::from_secs(30), prop);
    let s2_after_png = home.sb.path("s2-w1-after.png");
    let blue_after = render_pinned_and_check(home, "s2", &wid1, &s2_after_png, 0, prop);
    assert_dominant(&blue_after, AXIS_BLUE, "s2/w1 after s1 unhost", prop);
    let s1_after_png = home.sb.path("s1-w0-after.png");
    let red_after = render_pinned_and_check(home, "s1", &wid0, &s1_after_png, 0, prop);
    assert_dominant(&red_after, AXIS_RED, "s1/w0 after w1 unhost", prop);

    revoke_on_home(home, &wid1, prop);
    wait_node_down(w1, prop);
    assert!(
        is_flock_held(&farm_path(&home.sb, "broker.lock")),
        "{prop}: surviving w0 must keep home broker active"
    );
    assert_broker_up(home, prop);
    revoke_worker_and_wait(home, w0, &wid0, prop);
    assert_eq!(
        admin_id(&w1.sb),
        (wid1.clone(), false),
        "{prop}: revoked w1 must be unpaired"
    );
    assert_eq!(
        admin_id(&w0.sb),
        (wid0.clone(), false),
        "{prop}: revoked w0 must be unpaired"
    );
}

/// P-BB-22D-03-04: loopback route policy rejects mDNS and/or relay combinations
/// cleanly without leaving locks or sockets; a valid loopback cluster operates
/// normally and neither invalid nor valid nodes write login-service files.
#[test]
fn p_bb_22d_03_loopback_policy_forbids_mdns_and_relay_and_no_global_state() {
    let prop = "P-BB-22D-03-04";
    let fake = "a".repeat(64);
    let policies = [
        ("mdns", json!({"loopback": true, "mdns": true})),
        ("relay", json!({"loopback": true, "relay": true})),
        (
            "both",
            json!({"loopback": true, "relay": true, "mdns": true}),
        ),
    ];
    for (name, policy) in policies {
        let node = FarmNode::with_policy("t22d03-policy", name, &policy, SandboxOpts::default())
            .unwrap_or_else(|error| panic!("{prop}: create invalid policy node {name}: {error:#}"));
        let out = node
            .sb
            .ba_session("main", &["worker", "host", &fake])
            .unwrap_or_else(|error| panic!("{prop}: host under invalid policy {name}: {error:#}"));
        out.assert_exit(prop, 1);
        assert!(
            !out.stderr.contains("panicked at "),
            "{prop}: invalid policy {name} panicked: {}",
            out.summary()
        );
        assert!(
            out.stderr.contains("invalid route policy"),
            "{prop}: invalid policy {name} must report invalid route policy: {}",
            out.summary()
        );
        assert!(
            out.stdout.trim().is_empty(),
            "{prop}: invalid policy {name} wrote stdout: {}",
            out.summary()
        );
        assert!(
            !is_flock_held(&farm_path(&node.sb, "broker.lock")),
            "{prop}: invalid policy {name} left a broker lock"
        );
        assert!(
            !farm_path(&node.sb, "admin.sock").exists(),
            "{prop}: invalid policy {name} left an admin socket"
        );
        assert_no_login_service(&node.sb, prop);
    }

    let cluster = FarmCluster::new("t22d03-loopback", 1).expect("loopback cluster");
    let wid = cluster.worker_ids[0].clone();
    let (_ticket, home_id, _invite) =
        pair_new_worker(&cluster.home, &cluster.workers[0], "main", &wid, prop);
    wait_worker_idle(&cluster.home, &wid, Duration::from_secs(30), prop);
    assert_eq!(
        cluster.home.stored_self_id().as_deref(),
        Some(home_id.as_str()),
        "{prop}: loopback home identity mismatch"
    );
    let status = cluster.home.status().expect("loopback status");
    assert_roster_own_worker(&status, &wid, prop);
    for node in [&cluster.home, &cluster.workers[0]] {
        assert_broker_up(node, prop);
        assert_no_login_service(&node.sb, prop);
    }
    revoke_worker_and_wait(&cluster.home, &cluster.workers[0], &wid, prop);
    assert_eq!(
        admin_id(&cluster.workers[0].sb),
        (wid.clone(), false),
        "{prop}: revoked loopback worker still paired"
    );
}

/// P-BB-22D-03-05: generated session names (shared prefix, hyphens, underscores
/// and digits) granted on two reused independent homes stay disjoint across
/// grant, cross-home unhost refusal and unhost; unhost on one home never
/// removes the same-named grant on the other.
#[test]
fn p_bb_22d_03_pbt_multi_home_session_namespace_isolation() {
    let prop = "P-BB-22D-03-05";
    let a = FarmCluster::new("t22d03-pbt-a", 1).expect("pbt cluster A");
    let b = FarmCluster::new("t22d03-pbt-b", 1).expect("pbt cluster B");
    let wid_a = a.worker_ids[0].clone();
    let wid_b = b.worker_ids[0].clone();
    let (_ticket_a, home_id_a, _invite_a) =
        pair_new_worker(&a.home, &a.workers[0], "seed", &wid_a, prop);
    let (_ticket_b, home_id_b, _invite_b) =
        pair_new_worker(&b.home, &b.workers[0], "seed", &wid_b, prop);
    assert_ne!(home_id_a, home_id_b, "{prop}: homes must have distinct IDs");
    assert_ne!(wid_a, wid_b, "{prop}: workers must have distinct IDs");
    wait_worker_idle(&a.home, &wid_a, Duration::from_secs(30), prop);
    wait_worker_idle(&b.home, &wid_b, Duration::from_secs(30), prop);

    let first = gens::string_of(
        gens::constant_from(vec!['a', 'b', 'c', 'd', '1', '2', '3']),
        1..=3,
    );
    let rest = gens::string_of(
        gens::constant_from(vec!['a', 'b', 'c', '1', '2', '3', '-', '_']),
        0..=6,
    );
    let cases = gens::tuple((first, rest, gens::u32_range(0..=1)));
    bb_property(prop, 4, cases, |_cx, (first, rest, order)| {
        let session = format!("home_{first}{rest}");
        ensure_grant(&a.home, &a.workers[0], &session, &wid_a, prop);
        ensure_grant(&b.home, &b.workers[0], &session, &wid_b, prop);
        wait_worker_idle(&a.home, &wid_a, Duration::from_secs(20), prop);
        wait_worker_idle(&b.home, &wid_b, Duration::from_secs(20), prop);
        let status_a = a.home.status().expect("pbt A status");
        let status_b = b.home.status().expect("pbt B status");
        prop_assert_eq!(
            roster_remote_ids(&status_a),
            vec![wid_a.clone()],
            "{prop}: A roster leaked foreign workers for {session:?}: {status_a}"
        );
        prop_assert_eq!(
            roster_remote_ids(&status_b),
            vec![wid_b.clone()],
            "{prop}: B roster leaked foreign workers for {session:?}: {status_b}"
        );
        for (label, cluster, wid) in [("A", &a, &wid_a), ("B", &b, &wid_b)] {
            prop_assert!(
                is_flock_held(&farm_path(&cluster.home.sb, "broker.lock")),
                "{prop}: {label} home lock released during {session:?}"
            );
            prop_assert!(
                is_flock_held(&farm_path(&cluster.workers[0].sb, "broker.lock")),
                "{prop}: {label} worker lock released during {session:?}"
            );
            prop_assert_eq!(
                admin_id(&cluster.workers[0].sb),
                (wid.clone(), true),
                "{prop}: {label} worker unpaired during {session:?}"
            );
        }

        let cross_a = a
            .home
            .sb
            .ba_session(&session, &["worker", "unhost", wid_b.as_str()])
            .expect("pbt cross unhost on A");
        prop_assert!(
            !cross_a.success(),
            "{prop}: A unhosted B's worker for {session:?}: {}",
            cross_a.summary()
        );
        prop_assert!(
            cross_a.stderr.contains("not hosted for session"),
            "{prop}: A cross unhost refusal text for {session:?}: {}",
            cross_a.summary()
        );
        let cross_b = b
            .home
            .sb
            .ba_session(&session, &["worker", "unhost", wid_a.as_str()])
            .expect("pbt cross unhost on B");
        prop_assert!(
            !cross_b.success(),
            "{prop}: B unhosted A's worker for {session:?}: {}",
            cross_b.summary()
        );
        prop_assert!(
            cross_b.stderr.contains("not hosted for session"),
            "{prop}: B cross unhost refusal text for {session:?}: {}",
            cross_b.summary()
        );

        let (first_cluster, first_wid, second_cluster, second_wid) = if order == 0 {
            (&a, &wid_a, &b, &wid_b)
        } else {
            (&b, &wid_b, &a, &wid_a)
        };
        let un_first = first_cluster
            .home
            .sb
            .ba_session(&session, &["worker", "unhost", first_wid.as_str()])
            .expect("pbt unhost first");
        prop_assert!(
            un_first.success(),
            "{prop}: unhost first failed for {session:?}: {}",
            un_first.summary()
        );
        prop_assert_eq!(
            un_first.stdout.trim().to_owned(),
            format!("unhosted {first_wid} from {session}"),
            "{prop}: unexpected first unhost output for {session:?}"
        );
        let repeat_first = first_cluster
            .home
            .sb
            .ba_session(&session, &["worker", "unhost", first_wid.as_str()])
            .expect("pbt repeat unhost first");
        prop_assert!(
            !repeat_first.success(),
            "{prop}: repeated unhost succeeded for {session:?}: {}",
            repeat_first.summary()
        );
        prop_assert!(
            repeat_first.stderr.contains("not hosted for session"),
            "{prop}: repeated unhost refusal text for {session:?}: {}",
            repeat_first.summary()
        );
        let un_second = second_cluster
            .home
            .sb
            .ba_session(&session, &["worker", "unhost", second_wid.as_str()])
            .expect("pbt unhost second");
        prop_assert!(
            un_second.success(),
            "{prop}: second home grant lost for {session:?}: {}",
            un_second.summary()
        );
        prop_assert_eq!(
            un_second.stdout.trim().to_owned(),
            format!("unhosted {second_wid} from {session}"),
            "{prop}: unexpected second unhost output for {session:?}"
        );
        let repeat_second = second_cluster
            .home
            .sb
            .ba_session(&session, &["worker", "unhost", second_wid.as_str()])
            .expect("pbt repeat unhost second");
        prop_assert!(
            !repeat_second.success(),
            "{prop}: repeated second unhost succeeded for {session:?}: {}",
            repeat_second.summary()
        );
        prop_assert!(
            repeat_second.stderr.contains("not hosted for session"),
            "{prop}: repeated second unhost refusal text for {session:?}: {}",
            repeat_second.summary()
        );

        wait_worker_idle(&a.home, &wid_a, Duration::from_secs(30), prop);
        wait_worker_idle(&b.home, &wid_b, Duration::from_secs(30), prop);
        let status_a_after = a.home.status().expect("pbt A status after unhost");
        let status_b_after = b.home.status().expect("pbt B status after unhost");
        prop_assert_eq!(
            roster_remote_ids(&status_a_after),
            vec![wid_a.clone()],
            "{prop}: A roster changed after unhost for {session:?}: {status_a_after}"
        );
        prop_assert_eq!(
            roster_remote_ids(&status_b_after),
            vec![wid_b.clone()],
            "{prop}: B roster changed after unhost for {session:?}: {status_b_after}"
        );
        prop_assert!(
            is_flock_held(&farm_path(&a.home.sb, "broker.lock")),
            "{prop}: A home lock released after unhost for {session:?}"
        );
        prop_assert!(
            is_flock_held(&farm_path(&b.home.sb, "broker.lock")),
            "{prop}: B home lock released after unhost for {session:?}"
        );
    })
    .check();

    revoke_worker_and_wait(&a.home, &a.workers[0], &wid_a, prop);
    revoke_worker_and_wait(&b.home, &b.workers[0], &wid_b, prop);
}
