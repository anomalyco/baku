//! T22-deep p01: farm topology scaling, capability/status contract,
//! worker leave/signal lifecycle, busy-worker grace recovery, dual-role
//! reciprocal rendering, and policy-variant property coverage.

use crate::farm_deep_common::*;
use ba_tear_bb::locks::{is_flock_held, process_alive, send_signal, wait_lock_gone};
use ba_tear_bb::oracles::image_diff;
use ba_tear_bb::{
    Bins, CmdOut, FarmCluster, FarmNode, SandboxOpts, bb_property, require_blood, require_cycles,
    wait_path_gone, wait_until_some,
};
use serde_json::{Value, json};
use std::collections::BTreeSet;
use std::fmt::Write as _;
use std::fs;
use std::time::{Duration, Instant};
use tear_pbt::prelude::*;

fn read_trust(node: &FarmNode) -> Value {
    read_json(&trust_dir(node).join("workers.json"))
}

fn trust_peer<'a>(state: &'a Value, id: &str) -> Option<&'a Value> {
    state
        .get("peers")?
        .as_array()?
        .iter()
        .find(|peer| peer.get("id").and_then(Value::as_str) == Some(id))
}

fn config_farm_enabled(node: &FarmNode) -> bool {
    let path = trust_dir(node).join("config.json");
    fs::read(path)
        .ok()
        .and_then(|bytes| serde_json::from_slice::<Value>(&bytes).ok())
        .and_then(|cfg| cfg.get("farm").and_then(Value::as_bool))
        .unwrap_or(false)
}

fn broker_pid(node: &FarmNode, role_flag: &str, prop: &str) -> u32 {
    wait_until_some(
        Duration::from_secs(10),
        Duration::from_millis(25),
        &format!("single {role_flag} broker on {}", node.name),
        || {
            let pids = verified_broker_pids(node, role_flag);
            (pids.len() == 1).then_some(pids[0])
        },
    )
    .unwrap_or_else(|error| panic!("{prop}: {error:#}\n{}", node.dump_logs()))
}

fn lock_names(node: &FarmNode) -> BTreeSet<String> {
    node.broker_lock_paths()
        .iter()
        .filter_map(|path| {
            path.file_name()
                .map(|name| name.to_string_lossy().into_owned())
        })
        .collect()
}

fn wait_scale_idle(home: &FarmNode, wids: &[String], timeout: Duration, prop: &str) -> Value {
    home.wait_status(
        timeout,
        &format!("{} remote workers idle", wids.len()),
        |status| {
            if status.pointer("/farm/role").and_then(Value::as_str) != Some("home") {
                return false;
            }
            if status.pointer("/farm/stale").and_then(Value::as_bool) != Some(false) {
                return false;
            }
            if !status
                .pointer("/farm/age_ms")
                .and_then(Value::as_u64)
                .is_some_and(|age| age < 5000)
            {
                return false;
            }
            let Some(workers) = status.pointer("/farm/workers").and_then(Value::as_array)
            else {
                return false;
            };
            if workers.len() != wids.len() + 1 {
                return false;
            }
            let local_ok = workers.iter().any(|row| {
                row.get("id").and_then(Value::as_str) == Some("home")
                    && row.get("state").and_then(Value::as_str) == Some("idle")
                    && row.get("role").and_then(Value::as_str) == Some("home")
                    && row.get("cycles").and_then(Value::as_str) == Some("CPU")
                    && row
                        .get("leased")
                        .and_then(Value::as_array)
                        .is_some_and(Vec::is_empty)
            });
            local_ok
                && wids.iter().all(|wid| {
                    workers.iter().any(|row| {
                        row.get("id").and_then(Value::as_str) == Some(wid.as_str())
                            && row.get("state").and_then(Value::as_str) == Some("idle")
                            && row
                                .get("leased")
                                .and_then(Value::as_array)
                                .is_some_and(Vec::is_empty)
                    })
                })
        },
    )
    .unwrap_or_else(|error| panic!("{prop}: {error:#}\n{}", home.dump_logs()))
}

fn assert_lan_worker_row(row: &Value, wid: &str, prop: &str) {
    assert_eq!(row["id"].as_str(), Some(wid), "{prop}: row id: {row}");
    assert_eq!(
        row["state"].as_str(),
        Some("idle"),
        "{prop}: row state: {row}"
    );
    assert_eq!(
        row["role"].as_str(),
        Some("lan"),
        "{prop}: row role: {row}"
    );
    assert_eq!(
        row["cycles"].as_str(),
        Some("CPU"),
        "{prop}: row cycles: {row}"
    );
    assert!(
        row["hostname"].as_str().is_some_and(|name| !name.is_empty()),
        "{prop}: row hostname missing: {row}"
    );
    assert_eq!(
        row["label"].as_str(),
        Some(std::env::consts::OS),
        "{prop}: row label: {row}"
    );
    assert!(
        row["reason"].is_null(),
        "{prop}: idle row reason: {row}"
    );
    assert_eq!(row["leased"], json!([]), "{prop}: idle row leased: {row}");
    assert_eq!(
        row["waiting"].as_u64(),
        Some(0),
        "{prop}: row waiting: {row}"
    );
    assert_eq!(row["queue"], json!([]), "{prop}: row queue: {row}");
    assert_eq!(
        row["health_status"].as_str(),
        Some("unknown"),
        "{prop}: row health: {row}"
    );
    assert_eq!(
        row["grace_remaining_s"].as_u64(),
        Some(0),
        "{prop}: row grace: {row}"
    );
    assert!(
        row["path"].as_str().is_some_and(|path| !path.is_empty()),
        "{prop}: row path missing: {row}"
    );
}

fn wait_worker_offline(home: &FarmNode, wid: &str, timeout: Duration, prop: &str) -> Value {
    let st = wait_worker_state(
        home,
        wid,
        timeout,
        &format!("worker {wid} offline"),
        prop,
        |row| {
            row.is_some_and(|value| {
                value["state"].as_str() == Some("offline")
                    && value["reason"].as_str() == Some("worker_offline")
            })
        },
    );
    farm_worker(&st, wid).expect("offline worker row").clone()
}

fn wait_worker_idle_grace_zero(
    home: &FarmNode,
    wid: &str,
    timeout: Duration,
    prop: &str,
) -> Value {
    let st = wait_worker_state(
        home,
        wid,
        timeout,
        &format!("worker {wid} idle with zero grace"),
        prop,
        |row| {
            row.is_some_and(|value| {
                value["state"].as_str() == Some("idle")
                    && value["reason"].is_null()
                    && value["grace_remaining_s"].as_u64() == Some(0)
            })
        },
    );
    farm_worker(&st, wid).expect("idle worker row").clone()
}

fn hex_lower(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len() * 2);
    for byte in bytes {
        let _ = write!(out, "{byte:02x}");
    }
    out
}

fn assert_no_denied_status_keys(value: &Value, path: &str, prop: &str) {
    match value {
        Value::Object(map) => {
            for (key, child) in map {
                let lower = key.to_ascii_lowercase();
                let denied = lower == "key"
                    || lower == "identity_key"
                    || lower.contains("secret")
                    || lower.contains("token")
                    || lower.contains("ticket")
                    || lower.contains("socket")
                    || lower.contains("private");
                assert!(
                    !denied,
                    "{prop}: status must not expose field {path}.{key}"
                );
                assert_no_denied_status_keys(child, &format!("{path}.{key}"), prop);
            }
        }
        Value::Array(items) => {
            for (index, item) in items.iter().enumerate() {
                assert_no_denied_status_keys(item, &format!("{path}[{index}]"), prop);
            }
        }
        _ => {}
    }
}

fn assert_no_status_secrets(node: &FarmNode, text: &str, tickets: &[&str], prop: &str) {
    for ticket in tickets {
        assert!(!ticket.is_empty(), "{prop}: empty ticket probe");
        assert!(
            !text.contains(ticket),
            "{prop}: status leaked a pairing ticket"
        );
    }
    assert!(
        !text.contains("bakuwrk"),
        "{prop}: status leaked a ticket prefix"
    );
    assert!(
        !text.contains("PRIVATE KEY"),
        "{prop}: status leaked key material"
    );
    let key_path = trust_dir(node).join("identity.key");
    if let Ok(key) = fs::read(&key_path)
        && key.len() >= 54
    {
        let secret = hex_lower(&key[22..54]);
        assert!(
            !text.contains(&secret) && !text.contains(&secret.to_ascii_uppercase()),
            "{prop}: status leaked identity secret bytes"
        );
    }
}

/// P-BB-22D-01-SCALE: one home scales 1 -> 2 -> 4 workers (the last two joining
/// concurrently from threads); distinct identities, all four workers idle with
/// documented rows, every broker lock held, no login service, and a distributed
/// render whose PNGs and status agree with clean post-job idle lanes.
#[test]
fn p_bb_22d_01_scale_one_two_four_and_concurrent_joins() {
    let prop = "P-BB-22D-01-SCALE";
    let mut cluster = FarmCluster::new("p01-scale", 0).expect("create empty farm cluster");

    cluster.add_worker().expect("add worker 0");
    let wid0 = cluster.worker_ids[0].clone();
    let host0 = host_ticket(&cluster.home, "film", &wid0);
    host0.assert_ok(prop);
    let ticket0 = host0.stdout.trim().to_owned();
    assert!(ticket0.starts_with("bakuwrk"), "{prop}: host ticket prefix");
    let (home_id, invite0, _) = parse_host_stderr(&host0);
    assert!(
        is_lower_hex(&home_id, 64),
        "{prop}: home id must be 64-hex: {home_id:?}"
    );
    assert!(is_lower_hex(&invite0, 32), "{prop}: invite id must be 32-hex");
    let join0 = join_stdin(&cluster.workers[0], &ticket0);
    join0.assert_ok(prop);
    assert!(
        join0.stderr.contains(&format!("home {home_id}")),
        "{prop}: join must report home id: {}",
        join0.summary()
    );
    wait_scale_idle(
        &cluster.home,
        &cluster.worker_ids,
        Duration::from_secs(30),
        prop,
    );
    let home_pid = broker_pid(&cluster.home, "--farm-home", prop);
    assert_eq!(
        read_trust(&cluster.home)["peers"].as_array().map(Vec::len),
        Some(1),
        "{prop}: one peer after first join"
    );

    cluster.add_worker().expect("add worker 1");
    let wid1 = cluster.worker_ids[1].clone();
    let host1 = host_ticket(&cluster.home, "film", &wid1);
    host1.assert_ok(prop);
    let ticket1 = host1.stdout.trim().to_owned();
    let (home_id1, _, _) = parse_host_stderr(&host1);
    assert_eq!(home_id1, home_id, "{prop}: home id stable across joins");
    assert_ne!(ticket1, ticket0, "{prop}: tickets must be distinct");
    let join1 = join_stdin(&cluster.workers[1], &ticket1);
    join1.assert_ok(prop);
    wait_scale_idle(
        &cluster.home,
        &cluster.worker_ids,
        Duration::from_secs(30),
        prop,
    );
    assert_eq!(
        read_trust(&cluster.home)["peers"].as_array().map(Vec::len),
        Some(2),
        "{prop}: two peers after second join"
    );
    assert_eq!(
        broker_pid(&cluster.home, "--farm-home", prop),
        home_pid,
        "{prop}: home broker must not restart while scaling"
    );

    cluster.add_worker().expect("add worker 2");
    cluster.add_worker().expect("add worker 3");
    let wid2 = cluster.worker_ids[2].clone();
    let wid3 = cluster.worker_ids[3].clone();
    let (host2, host3) = std::thread::scope(|scope| {
        let thread2 = scope.spawn(|| host_ticket(&cluster.home, "film", &wid2));
        let thread3 = scope.spawn(|| host_ticket(&cluster.home, "film", &wid3));
        (
            thread2
                .join()
                .unwrap_or_else(|_| panic!("{prop}: host thread 2 panicked")),
            thread3
                .join()
                .unwrap_or_else(|_| panic!("{prop}: host thread 3 panicked")),
        )
    });
    host2.assert_ok(prop);
    host3.assert_ok(prop);
    let ticket2 = host2.stdout.trim().to_owned();
    let ticket3 = host3.stdout.trim().to_owned();
    assert!(ticket2.starts_with("bakuwrk") && ticket3.starts_with("bakuwrk"));
    assert_ne!(ticket2, ticket3, "{prop}: concurrent tickets distinct");
    let (home_id2, _, _) = parse_host_stderr(&host2);
    let (home_id3, _, _) = parse_host_stderr(&host3);
    assert_eq!(home_id2, home_id, "{prop}: concurrent host home id 2");
    assert_eq!(home_id3, home_id, "{prop}: concurrent host home id 3");

    let (join2, join3) = std::thread::scope(|scope| {
        let thread2 = scope.spawn(|| join_stdin(&cluster.workers[2], &ticket2));
        let thread3 = scope.spawn(|| join_stdin(&cluster.workers[3], &ticket3));
        (
            thread2
                .join()
                .unwrap_or_else(|_| panic!("{prop}: join thread 2 panicked")),
            thread3
                .join()
                .unwrap_or_else(|_| panic!("{prop}: join thread 3 panicked")),
        )
    });
    join2.assert_ok(prop);
    join3.assert_ok(prop);
    for (join, wid) in [(&join2, &wid2), (&join3, &wid3)] {
        assert!(
            join.stderr.contains(&format!("home {home_id}")),
            "{prop}: concurrent join must report home id: {}",
            join.summary()
        );
        assert!(
            join.stderr.lines().any(|line| line.trim() == wid.as_str()),
            "{prop}: concurrent join must report worker id: {}",
            join.summary()
        );
    }

    let home = &cluster.home;
    let status = wait_scale_idle(
        home,
        &cluster.worker_ids,
        Duration::from_secs(45),
        prop,
    );
    assert_eq!(
        status.pointer("/farm/role").and_then(Value::as_str),
        Some("home"),
        "{prop}: home role: {status}"
    );
    let workers = status
        .pointer("/farm/workers")
        .and_then(Value::as_array)
        .expect("workers array");
    assert_eq!(workers.len(), 5, "{prop}: local row plus four workers");
    let local = workers
        .iter()
        .find(|row| row["id"] == json!("home"))
        .expect("local home row");
    assert_eq!(local["state"], json!("idle"), "{prop}: local row: {local}");
    assert_eq!(local["role"], json!("home"), "{prop}: local row: {local}");
    assert_eq!(local["cycles"], json!("CPU"), "{prop}: local row: {local}");
    assert_eq!(local["leased"], json!([]), "{prop}: local row: {local}");

    let remote_ids: BTreeSet<&str> = workers
        .iter()
        .filter(|row| row["id"] != json!("home"))
        .filter_map(|row| row["id"].as_str())
        .collect();
    let expected_ids: BTreeSet<&str> = cluster.worker_ids.iter().map(String::as_str).collect();
    assert_eq!(expected_ids.len(), 4, "{prop}: four distinct worker ids");
    assert_eq!(
        remote_ids, expected_ids,
        "{prop}: remote ids must match worker identities"
    );
    for wid in &cluster.worker_ids {
        assert!(is_lower_hex(wid, 64), "{prop}: worker id 64-hex: {wid}");
    }
    let stored_home = home.stored_self_id().expect("home stored self id");
    assert_eq!(stored_home, home_id, "{prop}: stored home id");
    assert!(
        !cluster.worker_ids.iter().any(|wid| wid == &home_id),
        "{prop}: home id distinct from all worker ids"
    );

    for (node, wid) in cluster.workers.iter().zip(&cluster.worker_ids) {
        let row = workers
            .iter()
            .find(|candidate| candidate["id"].as_str() == Some(wid.as_str()))
            .unwrap_or_else(|| panic!("{prop}: missing worker row {wid}: {status}"));
        assert_lan_worker_row(row, wid, prop);
        assert!(
            row["cache_budget_bytes"].as_u64().is_some_and(|bytes| bytes > 0),
            "{prop}: worker row cache budget: {row}"
        );
        let (id_line, paired) = admin_id(&node.sb);
        assert_eq!(id_line.as_str(), wid.as_str(), "{prop}: worker identity");
        assert!(paired, "{prop}: worker {wid} must report paired");
        let worker_status = node
            .wait_status(
                Duration::from_secs(20),
                &format!("worker {wid} own status idle"),
                |state| {
                    farm_worker(state, wid).is_some_and(|row| {
                        row["id"].as_str() == Some(wid.as_str())
                            && row["state"] == json!("idle")
                            && row["cycles"] == json!("CPU")
                            && row["leased"] == json!([])
                    })
                },
            )
            .unwrap_or_else(|error| panic!("{prop}: {error:#}\n{}", node.dump_logs()));
        assert_eq!(
            worker_status.pointer("/farm/role").and_then(Value::as_str),
            Some("worker"),
            "{prop}: worker status role: {worker_status}"
        );
        assert!(
            is_flock_held(&farm_path(&node.sb, "broker.lock")),
            "{prop}: worker {wid} broker lock must be held"
        );
        assert_no_login_service(&node.sb, prop);
    }
    assert!(
        is_flock_held(&farm_path(&home.sb, "broker.lock")),
        "{prop}: home broker lock must be held"
    );
    assert_eq!(
        broker_pid(home, "--farm-home", prop),
        home_pid,
        "{prop}: home broker pid unchanged across all joins"
    );
    assert_no_login_service(&home.sb, prop);
    let trust = read_trust(home);
    assert_eq!(trust["role"].as_str(), Some("home"));
    assert_eq!(trust["self_id"].as_str(), Some(home_id.as_str()));
    let peers = trust["peers"].as_array().expect("trust peers");
    assert_eq!(peers.len(), 4, "{prop}: four paired workers in trust");
    for wid in &cluster.worker_ids {
        let peer = trust_peer(&trust, wid).expect("paired trust peer");
        assert!(peer["paired_at"].as_u64().is_some());
        assert!(peer["revoked_at"].is_null());
        assert!(
            peer["grants"]
                .as_array()
                .is_some_and(|grants| !grants.is_empty()),
            "{prop}: paired peer must carry a named grant: {peer}"
        );
    }

    let render_ready = Bins::locate().is_ok_and(|bins| {
        bins.cycles_worker.is_some() && bins.blood.is_some()
    });
    if render_ready {
        install_scene(&home.sb, "film", prop, ANIM_CUBE_BLOOD);
        let frames: Vec<i32> = (0..4).collect();
        let out_dir = home.sb.path("scale-out");
        let seen = farm_job_ids(home);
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
                "job_name": "p01-scale"
            }),
            prop,
        );
        let job = wait_new_complete_job(home, "film", &seen, Duration::from_secs(90), prop);
        assert_eq!(
            job["job"].as_str(),
            Some(job_id.as_str()),
            "{prop}: job id match: {job}"
        );
        assert_eq!(job["stage"], json!("complete"), "{prop}: job stage: {job}");
        assert_eq!(job["total"].as_u64(), Some(4), "{prop}: job total: {job}");
        assert_eq!(job["verified"].as_u64(), Some(4), "{prop}: job verified: {job}");
        let home_frames = job["home_frames"].as_u64().unwrap_or(u64::MAX);
        let lane_sum: u64 = job["lanes"]
            .as_array()
            .map(|lanes| {
                lanes
                    .iter()
                    .map(|lane| lane["verified"].as_u64().unwrap_or(0))
                    .sum()
            })
            .unwrap_or(0);
        assert_eq!(
            home_frames + lane_sum,
            4,
            "{prop}: verified frames must partition total: {job}"
        );
        let expected_files = frame_names(&frames, "png");
        assert_files(&out_dir, &expected_files, prop);
        for name in &expected_files {
            check_png(&out_dir.join(name), 128, 128, prop);
        }
        let after = wait_scale_idle(
            home,
            &cluster.worker_ids,
            Duration::from_secs(30),
            prop,
        );
        assert_eq!(
            after
                .pointer("/farm/workers")
                .and_then(Value::as_array)
                .map(Vec::len),
            Some(5),
            "{prop}: all workers remain visible after render: {after}"
        );
        assert_eq!(
            broker_pid(home, "--farm-home", prop),
            home_pid,
            "{prop}: home broker pid unchanged after render"
        );
    }
}

/// P-BB-22D-01-CAP: capability and status snapshot contract on home and worker:
/// OS label, hostname, cycles, state/leased/waiting/health/grace fields,
/// optional bsg1 schema, offline row shape, trust records, and zero leakage of
/// tickets or identity secret bytes.
#[test]
fn p_bb_22d_01_capability_and_health_snapshot_contract() {
    let prop = "P-BB-22D-01-CAP";
    let cluster = FarmCluster::new("p01-cap", 2).expect("create farm cluster");
    let home = &cluster.home;
    let w0 = &cluster.workers[0];
    let w1 = &cluster.workers[1];
    let wid0 = cluster.worker_ids[0].clone();
    let wid1 = cluster.worker_ids[1].clone();

    let mut tickets = Vec::new();
    let mut home_id = String::new();
    for (node, wid) in cluster.workers.iter().zip(&cluster.worker_ids) {
        let host = host_ticket(home, "film", wid);
        host.assert_ok(prop);
        let ticket = host.stdout.trim().to_owned();
        assert!(ticket.starts_with("bakuwrk"), "{prop}: ticket prefix");
        let (reported, _, _) = parse_host_stderr(&host);
        if home_id.is_empty() {
            home_id = reported;
        } else {
            assert_eq!(reported, home_id, "{prop}: stable home id");
        }
        let join = join_stdin(node, &ticket);
        join.assert_ok(prop);
        tickets.push(ticket);
    }
    cluster
        .wait_remote_workers_idle(Duration::from_secs(45))
        .unwrap_or_else(|error| {
            panic!(
                "{prop}: pair workers: {error:#}\n{}",
                cluster.home.dump_logs()
            )
        });
    assert_eq!(
        home.stored_self_id().as_deref(),
        Some(home_id.as_str()),
        "{prop}: stored home id matches host output"
    );
    let ticket_refs: Vec<&str> = tickets.iter().map(String::as_str).collect();

    let home_status = home
        .wait_status(
            Duration::from_secs(15),
            "home capability snapshot",
            |status| {
                status.pointer("/farm/role").and_then(Value::as_str) == Some("home")
                    && status.pointer("/farm/stale").and_then(Value::as_bool) == Some(false)
                    && status
                        .pointer("/farm/age_ms")
                        .and_then(Value::as_u64)
                        .is_some_and(|age| age < 5000)
                    && status
                        .pointer("/farm/workers")
                        .and_then(Value::as_array)
                        .is_some_and(|workers| {
                            workers.len() == 3
                                && workers
                                    .iter()
                                    .filter(|row| row["id"] != json!("home"))
                                    .all(|row| row["state"] == json!("idle"))
                        })
            },
        )
        .unwrap_or_else(|error| panic!("{prop}: {error:#}\n{}", home.dump_logs()));
    assert!(
        home_status
            .pointer("/farm/epoch")
            .and_then(Value::as_u64)
            .is_some_and(|epoch| epoch >= 1),
        "{prop}: home epoch: {home_status}"
    );
    assert_no_denied_status_keys(&home_status, "farm", prop);
    assert_no_status_secrets(home, &home_status.to_string(), &ticket_refs, prop);

    let row0 = farm_worker(&home_status, &wid0).expect("w0 row");
    assert_lan_worker_row(row0, &wid0, prop);
    assert!(
        row0["cache_budget_bytes"]
            .as_u64()
            .is_some_and(|bytes| bytes > 0),
        "{prop}: worker cache budget: {row0}"
    );
    if let Some(bsg) = row0.get("bsg1") {
        assert!(bsg.is_object(), "{prop}: bsg1 must be an object: {bsg}");
        assert_eq!(
            bsg["cycles_worker_version"].as_u64(),
            Some(1),
            "{prop}: bsg1 version: {bsg}"
        );
        let gpu = bsg["gpu"].as_str().unwrap_or_default();
        assert!(
            matches!(gpu, "CPU" | "METAL" | "OPTIX"),
            "{prop}: bsg1 backend: {bsg}"
        );
        for field in ["bsg1_schema_hash", "ocio_hash"] {
            let array = bsg[field]
                .as_array()
                .unwrap_or_else(|| panic!("{prop}: missing bsg1 field {field}: {bsg}"));
            assert_eq!(array.len(), 32, "{prop}: {field} length: {bsg}");
            assert!(
                array
                    .iter()
                    .all(|value| value.as_u64().is_some_and(|byte| byte <= 255)),
                "{prop}: {field} bytes: {bsg}"
            );
        }
    }

    let home_trust = read_trust(home);
    assert_eq!(home_trust["role"].as_str(), Some("home"));
    let peer0 = trust_peer(&home_trust, &wid0).expect("home peer w0");
    assert_eq!(
        peer0["grants"].as_array().map(Vec::len),
        Some(1),
        "{prop}: home grants: {peer0}"
    );
    assert!(peer0["paired_at"].as_u64().is_some());
    assert!(peer0["revoked_at"].is_null());

    let worker_status = w0
        .wait_status(
            Duration::from_secs(15),
            "worker own capability snapshot",
            |status| {
                status.pointer("/farm/role").and_then(Value::as_str) == Some("worker")
                    && status.pointer("/farm/stale").and_then(Value::as_bool) == Some(false)
                    && status
                        .pointer("/farm/age_ms")
                        .and_then(Value::as_u64)
                        .is_some_and(|age| age < 5000)
                    && farm_worker(status, &wid0).is_some_and(|row| {
                        row["state"] == json!("idle")
                            && row["cache_budget_bytes"]
                                .as_u64()
                                .is_some_and(|bytes| bytes > 0)
                    })
            },
        )
        .unwrap_or_else(|error| panic!("{prop}: {error:#}\n{}", w0.dump_logs()));
    assert!(
        worker_status
            .pointer("/farm/epoch")
            .and_then(Value::as_u64)
            .is_some_and(|epoch| epoch >= 1),
        "{prop}: worker epoch: {worker_status}"
    );
    let wrow = farm_worker(&worker_status, &wid0).expect("worker row");
    assert_eq!(wrow["id"].as_str(), Some(wid0.as_str()));
    assert_eq!(wrow["state"], json!("idle"), "{prop}: worker state: {wrow}");
    assert_eq!(wrow["cycles"], json!("CPU"), "{prop}: worker cycles: {wrow}");
    assert!(wrow["reason"].is_null(), "{prop}: worker reason: {wrow}");
    assert_eq!(wrow["leased"], json!([]), "{prop}: worker leased: {wrow}");
    assert!(wrow["ineligibility"].is_null(), "{prop}: worker ineligibility");
    assert_eq!(wrow["outbox_frames"].as_u64(), Some(0));
    assert_eq!(wrow["stale_rejections"].as_u64(), Some(0));
    assert!(
        wrow["cache_budget_bytes"]
            .as_u64()
            .is_some_and(|bytes| bytes > 0),
        "{prop}: worker cache budget: {wrow}"
    );
    assert!(
        wrow["path"].as_str().is_some_and(|path| !path.is_empty()),
        "{prop}: worker path: {wrow}"
    );
    assert_no_denied_status_keys(&worker_status, "worker", prop);
    assert_no_status_secrets(w0, &worker_status.to_string(), &[], prop);

    let worker_trust = read_trust(w0);
    assert_eq!(worker_trust["role"].as_str(), Some("worker"));
    assert_eq!(worker_trust["self_id"].as_str(), Some(wid0.as_str()));
    let wpeer = trust_peer(&worker_trust, &home_id).expect("worker home peer");
    assert!(wpeer["paired_at"].as_u64().is_some());
    assert!(wpeer["revoked_at"].is_null());
    assert!(wpeer["grants"].as_array().is_some_and(Vec::is_empty));
    let (line, paired) = admin_id(&w0.sb);
    assert_eq!(line.as_str(), wid0.as_str());
    assert!(paired, "{prop}: w0 must report paired");

    let home_pid = broker_pid(home, "--farm-home", prop);
    let cloud_id = "0123456789abcdef0123456789abcdef";
    let health = admin_cmd(&home.sb, &["health", cloud_id, "healthy"]);
    health.assert_ok(prop);
    assert!(
        health.stdout.trim().is_empty(),
        "{prop}: health admin command must print nothing: {}",
        health.summary()
    );
    let after_health = home.status().expect("home status after health");
    assert_lan_worker_row(
        farm_worker(&after_health, &wid0).expect("w0 row after health"),
        &wid0,
        prop,
    );
    assert_eq!(
        broker_pid(home, "--farm-home", prop),
        home_pid,
        "{prop}: health admin command must not restart home broker"
    );

    let leave = w1
        .sb
        .ba(&["worker", "revoke", &home_id])
        .expect("worker clean leave");
    leave.assert_ok(prop);
    assert_eq!(
        leave.stdout.trim(),
        format!("revoked {home_id}"),
        "{prop}: worker revoke output"
    );
    let offline = wait_worker_offline(home, &wid1, Duration::from_secs(20), prop);
    let fields = offline.as_object().expect("offline row object");
    let keys: BTreeSet<&str> = fields.keys().map(String::as_str).collect();
    assert_eq!(
        keys,
        BTreeSet::from(["id", "state", "reason", "leased", "waiting", "queue"]),
        "{prop}: offline row shape: {offline}"
    );
    assert_eq!(offline["id"], json!(wid1));
    assert_eq!(offline["state"], json!("offline"));
    assert_eq!(offline["reason"], json!("worker_offline"));
    assert_eq!(offline["leased"], json!([]));
    assert_eq!(offline["waiting"].as_u64(), Some(0));
    assert_eq!(offline["queue"], json!([]));

    let offline_status = home.status().expect("home status with offline row");
    assert_lan_worker_row(
        farm_worker(&offline_status, &wid0).expect("w0 row with w1 offline"),
        &wid0,
        prop,
    );
    assert_no_denied_status_keys(&offline_status, "farm", prop);
    assert_no_status_secrets(
        home,
        &offline_status.to_string(),
        &ticket_refs,
        prop,
    );
    assert!(
        is_flock_held(&farm_path(&home.sb, "broker.lock")),
        "{prop}: home broker lock survives a single worker leaving"
    );
    assert_eq!(
        broker_pid(home, "--farm-home", prop),
        home_pid,
        "{prop}: home broker pid survives a single worker leaving"
    );
    let trust_after = read_trust(home);
    let still_paired = trust_peer(&trust_after, &wid1).expect("w1 paired on home");
    assert!(still_paired["paired_at"].as_u64().is_some());
    assert!(still_paired["revoked_at"].is_null());
    assert_eq!(
        still_paired["grants"].as_array().map(Vec::len),
        Some(1),
        "{prop}: home keeps w1 grant until home revokes"
    );
    let w1_trust = read_trust(w1);
    let tomb = trust_peer(&w1_trust, &home_id).expect("w1 tombstone");
    assert!(tomb["revoked_at"].as_u64().is_some());
    assert!(tomb["paired_at"].is_null());
    let (line1, paired1) = admin_id(&w1.sb);
    assert_eq!(line1.as_str(), wid1.as_str());
    assert!(!paired1, "{prop}: w1 is unpaired after leaving");
    for node in [home, w0, w1] {
        assert_no_login_service(&node.sb, prop);
    }
}

/// P-BB-22D-01-LIFE: worker-initiated clean leave plus the asymmetric rehost
/// trap (home must revoke before issuing a fresh ticket), then idle SIGTERM
/// and SIGKILL comparison: home leaves idle, locks release, pairing survives,
/// and a fresh resume reconnects idle without restarting the home broker.
#[test]
fn p_bb_22d_01_clean_leave_rejoin_vs_sigterm_and_sigkill() {
    let prop = "P-BB-22D-01-LIFE";
    let cluster = FarmCluster::new("p01-life", 1).expect("create farm cluster");
    let home = &cluster.home;
    let worker = &cluster.workers[0];
    let wid = cluster.worker_ids[0].clone();

    let host0 = host_ticket(home, "film", &wid);
    host0.assert_ok(prop);
    let ticket0 = host0.stdout.trim().to_owned();
    assert!(ticket0.starts_with("bakuwrk"), "{prop}: host ticket prefix");
    let (home_id, _, _) = parse_host_stderr(&host0);
    assert!(is_lower_hex(&home_id, 64));
    let join0 = join_stdin(worker, &ticket0);
    join0.assert_ok(prop);
    wait_worker_idle(home, &wid, Duration::from_secs(30), prop);
    let home_pid_before = broker_pid(home, "--farm-home", prop);
    let original_worker_pid = broker_pid(worker, "--farm-worker", prop);

    let leave = worker
        .sb
        .ba(&["worker", "revoke", &home_id])
        .expect("worker clean leave");
    leave.assert_ok(prop);
    assert_eq!(
        leave.stdout.trim(),
        format!("revoked {home_id}"),
        "{prop}: worker revoke output"
    );
    assert!(
        wait_lock_gone(
            &farm_path(&worker.sb, "broker.lock"),
            Duration::from_secs(15)
        ),
        "{prop}: worker broker lock must release on clean leave"
    );
    wait_path_gone(&farm_path(&worker.sb, "admin.sock"), Duration::from_secs(5))
        .expect("worker admin socket withdrawn on clean leave");
    let worker_trust = read_trust(worker);
    let home_peer = trust_peer(&worker_trust, &home_id).expect("worker tombstoned home");
    assert!(home_peer["revoked_at"].as_u64().is_some());
    assert!(home_peer["paired_at"].is_null());
    let (line_after_leave, paired_after_leave) = admin_id(&worker.sb);
    assert_eq!(line_after_leave.as_str(), wid.as_str());
    assert!(!paired_after_leave, "{prop}: worker unpaired after leave");
    assert!(
        !config_farm_enabled(worker),
        "{prop}: worker farm flag disabled after leave"
    );
    wait_worker_offline(home, &wid, Duration::from_secs(20), prop);
    assert!(
        is_flock_held(&farm_path(&home.sb, "broker.lock")),
        "{prop}: home broker lock survives worker leave"
    );
    assert_eq!(
        broker_pid(home, "--farm-home", prop),
        home_pid_before,
        "{prop}: home broker pid survives worker leave"
    );
    let home_trust = read_trust(home);
    let home_peer_entry = trust_peer(&home_trust, &wid).expect("home still trusts worker");
    assert!(home_peer_entry["paired_at"].as_u64().is_some());
    assert!(home_peer_entry["revoked_at"].is_null());
    assert_eq!(
        home_peer_entry["grants"].as_array().map(Vec::len),
        Some(1),
        "{prop}: home keeps grant after worker-side leave"
    );

    let already = host_ticket(home, "film", &wid);
    already.assert_ok(prop);
    assert!(
        already.stdout.trim().is_empty(),
        "{prop}: already-trusted host must emit no ticket: {}",
        already.summary()
    );
    assert!(
        already.stderr.contains("already trusted"),
        "{prop}: already-trusted host must explain: {}",
        already.summary()
    );
    assert!(
        already
            .stderr
            .contains(&format!("session authorized for {wid}")),
        "{prop}: host must report session authorization: {}",
        already.summary()
    );

    let revoke = home
        .sb
        .ba(&["worker", "revoke", &wid])
        .expect("home revoke worker");
    revoke.assert_ok(prop);
    assert_eq!(
        revoke.stdout.trim(),
        format!("revoked {wid}"),
        "{prop}: home revoke output"
    );
    assert!(
        wait_lock_gone(
            &farm_path(&home.sb, "broker.lock"),
            Duration::from_secs(15)
        ),
        "{prop}: home broker lock must release on last revoke"
    );
    wait_path_gone(&farm_path(&home.sb, "admin.sock"), Duration::from_secs(5))
        .expect("home admin socket withdrawn on last revoke");
    assert!(
        !config_farm_enabled(home),
        "{prop}: home farm flag disabled after revoke"
    );
    let home_trust_revoked = read_trust(home);
    let tombstone = trust_peer(&home_trust_revoked, &wid).expect("home tombstone");
    assert!(tombstone["revoked_at"].as_u64().is_some());
    assert!(tombstone["paired_at"].is_null());
    assert!(tombstone["grants"].as_array().is_some_and(Vec::is_empty));

    let host2 = host_ticket(home, "film", &wid);
    host2.assert_ok(prop);
    let ticket2 = host2.stdout.trim().to_owned();
    assert!(ticket2.starts_with("bakuwrk"), "{prop}: fresh ticket prefix");
    assert_ne!(ticket2, ticket0, "{prop}: fresh ticket differs");
    let (home_id2, _, _) = parse_host_stderr(&host2);
    assert_eq!(home_id2, home_id, "{prop}: home id persists across revoke");
    let join2 = join_stdin(worker, &ticket2);
    join2.assert_ok(prop);
    assert!(join2.stderr.contains(&format!("home {home_id}")));
    assert!(join2.stderr.lines().any(|line| line.trim() == wid.as_str()));
    wait_worker_idle(home, &wid, Duration::from_secs(30), prop);
    assert!(
        config_farm_enabled(home) && config_farm_enabled(worker),
        "{prop}: both farm flags enabled after fresh join"
    );
    assert_eq!(
        home.stored_self_id().as_deref(),
        Some(home_id.as_str()),
        "{prop}: home identity stable across fresh join"
    );
    let home_trust_rejoined = read_trust(home);
    let hpeer = trust_peer(&home_trust_rejoined, &wid).expect("home peer rejoined");
    assert!(hpeer["paired_at"].as_u64().is_some());
    assert!(hpeer["revoked_at"].is_null());
    assert_eq!(hpeer["grants"].as_array().map(Vec::len), Some(1));
    let worker_trust_rejoined = read_trust(worker);
    let wpeer = trust_peer(&worker_trust_rejoined, &home_id).expect("worker peer rejoined");
    assert!(wpeer["paired_at"].as_u64().is_some());
    assert!(wpeer["revoked_at"].is_null());
    assert!(wpeer["grants"].as_array().is_some_and(Vec::is_empty));
    let (rejoined_id, rejoined_paired) = admin_id(&worker.sb);
    assert_eq!(rejoined_id.as_str(), wid.as_str());
    assert!(rejoined_paired);
    assert!(is_flock_held(&farm_path(&home.sb, "broker.lock")));
    assert!(is_flock_held(&farm_path(&worker.sb, "broker.lock")));
    let home_pid = broker_pid(home, "--farm-home", prop);
    assert_ne!(
        home_pid, home_pid_before,
        "{prop}: revoked home broker must be a fresh process"
    );

    for (label, signal) in [("SIGTERM", libc::SIGTERM), ("SIGKILL", libc::SIGKILL)] {
        let worker_pid = broker_pid(worker, "--farm-worker", prop);
        assert_ne!(
            worker_pid, original_worker_pid,
            "{prop}: {label}: rejoined worker has fresh broker pid"
        );
        assert!(
            send_signal(worker_pid, signal),
            "{prop}: {label}: signal worker broker {worker_pid}"
        );
        wait_pid_dead(worker_pid, Duration::from_secs(10), prop);
        assert!(
            wait_lock_gone(
                &farm_path(&worker.sb, "broker.lock"),
                Duration::from_secs(10)
            ),
            "{prop}: {label}: worker broker lock released"
        );
        wait_worker_offline(home, &wid, Duration::from_secs(20), prop);
        assert!(
            is_flock_held(&farm_path(&home.sb, "broker.lock")),
            "{prop}: {label}: home broker lock survives"
        );
        assert_eq!(
            broker_pid(home, "--farm-home", prop),
            home_pid,
            "{prop}: {label}: home broker pid stable"
        );
        let (id_line, paired) = admin_id(&worker.sb);
        assert_eq!(id_line.as_str(), wid.as_str(), "{prop}: {label}: identity survives");
        assert!(paired, "{prop}: {label}: pairing survives");
        let new_pid = worker.resume_worker(&[]).expect("resume worker");
        assert_ne!(new_pid, worker_pid, "{prop}: {label}: fresh resumed broker pid");
        assert!(process_alive(new_pid), "{prop}: {label}: resumed broker live");
        wait_lock_held(
            &farm_path(&worker.sb, "broker.lock"),
            Duration::from_secs(15),
            prop,
        );
        wait_worker_idle_grace_zero(home, &wid, Duration::from_secs(40), prop);
        assert_eq!(
            broker_pid(home, "--farm-home", prop),
            home_pid,
            "{prop}: {label}: home broker pid unchanged after resume"
        );
        let trust_after_signal = read_trust(home);
        let peer_after_signal = trust_peer(&trust_after_signal, &wid).expect("peer remains");
        assert!(peer_after_signal["revoked_at"].is_null());
        assert_eq!(
            peer_after_signal["grants"].as_array().map(Vec::len),
            Some(1),
            "{prop}: {label}: grant preserved across signal recovery"
        );
    }
}

/// P-BB-22D-01-BUSY: while a single slow worker is rendering a distributed
/// sequence, concurrent `ba status` and admin id calls return promptly and
/// fresh; SIGKILLing the busy worker yields a reconnecting row with positive
/// grace and capabilities intact, and resuming within grace completes all
/// frames as valid distinct PNGs without restarting the home broker.
#[test]
fn p_bb_22d_01_busy_worker_grace_state_and_nonblocking_status() {
    let prop = "P-BB-22D-01-BUSY";
    let Some(real) = require_cycles(prop) else {
        return;
    };
    require_blood(prop);
    let slow = SlowCyclesRuntime::new(&real, 0.0, "p01-busy").expect("slow cycles runtime");
    let cluster = FarmCluster::with_config(
        "p01-busy",
        1,
        json!({ "loopback": true, "device": "CPU" }),
        Some(slow.bins.clone()),
    )
    .expect("create busy farm cluster");
    let home = &cluster.home;
    let worker = &cluster.workers[0];
    let wid = cluster.worker_ids[0].clone();
    cluster
        .pair_all("film", Duration::from_secs(90))
        .unwrap_or_else(|error| {
            panic!("{prop}: pair all: {error:#}\n{}", home.dump_logs())
        });
    install_scene(&home.sb, "film", prop, ANIM_CUBE_BLOOD);
    set_node_cycles_delay(&worker.sb, 2.0);

    let frames: Vec<i32> = (0..8).collect();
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
    home.wait_status(
        Duration::from_secs(30),
        "worker leases a frame mid-sequence",
        |status| {
            farm_worker(status, &wid).is_some_and(|row| {
                row["leased"]
                    .as_array()
                    .is_some_and(|leased| !leased.is_empty())
            }) && farm_job(status, &job_id).is_some_and(|job| job["stage"] == json!("render"))
        },
    )
    .unwrap_or_else(|error| panic!("{prop}: {error:#}\n{}", home.dump_logs()));

    let sb = &home.sb;
    let samples: Vec<(Duration, CmdOut)> = std::thread::scope(|scope| {
        let handles: Vec<_> = (0..3)
            .map(|_| {
                scope.spawn(move || {
                    let started = Instant::now();
                    let out = sb.ba(&["status"]).unwrap_or_else(|error| {
                        panic!("{prop}: concurrent status failed to run: {error:#}")
                    });
                    (started.elapsed(), out)
                })
            })
            .collect();
        handles
            .into_iter()
            .map(|handle| {
                handle
                    .join()
                    .unwrap_or_else(|_| panic!("{prop}: status thread panicked"))
            })
            .collect()
    });
    let worker_sb = &worker.sb;
    let (admin_elapsed, admin_out) = std::thread::scope(|scope| {
        scope
            .spawn(move || {
                let started = Instant::now();
                let out = admin_cmd(worker_sb, &["id"]);
                (started.elapsed(), out)
            })
            .join()
            .unwrap_or_else(|_| panic!("{prop}: admin id thread panicked"))
    });
    for (elapsed, out) in &samples {
        assert!(
            out.success(),
            "{prop}: status while busy failed: {}",
            out.summary()
        );
        assert!(
            *elapsed < Duration::from_secs(5),
            "{prop}: status took {elapsed:?} while busy"
        );
        let status = out
            .json()
            .unwrap_or_else(|error| panic!("{prop}: status json: {error:#}"));
        assert_eq!(
            status.pointer("/farm/stale").and_then(Value::as_bool),
            Some(false),
            "{prop}: stale status while busy: {status}"
        );
        assert!(
            status
                .pointer("/farm/age_ms")
                .and_then(Value::as_u64)
                .is_some_and(|age| age < 5000),
            "{prop}: old status while busy: {status}"
        );
        let row = farm_worker(&status, &wid).unwrap_or_else(|| {
            panic!("{prop}: missing worker row while busy: {status}")
        });
        assert_ne!(
            row["state"].as_str(),
            Some("offline"),
            "{prop}: busy worker row went offline: {status}"
        );
    }
    assert!(
        admin_out.success(),
        "{prop}: admin id while busy failed: {}",
        admin_out.summary()
    );
    assert!(
        admin_elapsed < Duration::from_secs(5),
        "{prop}: admin id took {admin_elapsed:?} while busy"
    );
    let mut words = admin_out.stdout.split_whitespace();
    assert_eq!(words.next(), Some(wid.as_str()));
    assert_eq!(words.next(), Some("paired"));
    assert!(words.next().is_none());

    let home_pid = broker_pid(home, "--farm-home", prop);
    let worker_pid = broker_pid(worker, "--farm-worker", prop);
    assert!(
        send_signal(worker_pid, libc::SIGKILL),
        "{prop}: SIGKILL busy worker broker {worker_pid}"
    );
    set_node_cycles_delay(&worker.sb, 0.0);
    wait_pid_dead(worker_pid, Duration::from_secs(10), prop);
    assert!(
        wait_lock_gone(
            &farm_path(&worker.sb, "broker.lock"),
            Duration::from_secs(10)
        ),
        "{prop}: killed worker broker lock released"
    );
    worker.sb.stop_all();

    let reconnecting_st = wait_worker_state(
        home,
        &wid,
        Duration::from_secs(20),
        "busy worker reconnecting",
        prop,
        |row| row.is_some_and(|value| value["state"].as_str() == Some("reconnecting")),
    );
    let reconnecting = farm_worker(&reconnecting_st, &wid)
        .expect("reconnecting worker row")
        .clone();
    assert_eq!(reconnecting["reason"], json!("reconnecting"));
    assert_eq!(reconnecting["health_status"], json!("unknown"));
    let grace = reconnecting["grace_remaining_s"]
        .as_u64()
        .unwrap_or_else(|| {
            panic!("{prop}: grace_remaining_s must be an integer: {reconnecting}")
        });
    assert!(
        (1..=60).contains(&grace),
        "{prop}: grace_remaining_s {grace} outside 1..=60: {reconnecting}"
    );
    assert!(
        reconnecting["hostname"]
            .as_str()
            .is_some_and(|name| !name.is_empty()),
        "{prop}: reconnecting row lost hostname: {reconnecting}"
    );
    assert_eq!(
        reconnecting["label"].as_str(),
        Some(std::env::consts::OS),
        "{prop}: reconnecting row label: {reconnecting}"
    );
    assert_eq!(reconnecting["cycles"], json!("CPU"));

    let started = Instant::now();
    let grace_status_out = home.sb.ba(&["status"]).expect("status during grace");
    assert!(
        grace_status_out.success(),
        "{prop}: status during grace failed: {}",
        grace_status_out.summary()
    );
    assert!(
        started.elapsed() < Duration::from_secs(5),
        "{prop}: status during grace took {:?}",
        started.elapsed()
    );
    let grace_status = grace_status_out.json().expect("grace status json");
    assert_eq!(
        grace_status.pointer("/farm/stale").and_then(Value::as_bool),
        Some(false),
        "{prop}: stale status during grace: {grace_status}"
    );
    assert!(
        grace_status
            .pointer("/farm/age_ms")
            .and_then(Value::as_u64)
            .is_some_and(|age| age < 5000),
        "{prop}: old status during grace: {grace_status}"
    );
    assert_eq!(
        farm_worker(&grace_status, &wid).and_then(|row| row["state"].as_str()),
        Some("reconnecting"),
        "{prop}: row left reconnecting before resume: {grace_status}"
    );

    let new_pid = worker.resume_worker(&[]).expect("resume worker within grace");
    assert_ne!(new_pid, worker_pid, "{prop}: resumed broker is a new pid");
    assert!(process_alive(new_pid), "{prop}: resumed broker live");
    let idle_row = wait_worker_idle_grace_zero(home, &wid, Duration::from_secs(40), prop);
    assert_eq!(idle_row["state"], json!("idle"));
    assert!(idle_row["reason"].is_null());
    assert_eq!(broker_pid(home, "--farm-home", prop), home_pid);

    let job = wait_farm_job(
        home,
        Duration::from_secs(45),
        "sequence completes after grace resume",
        prop,
        |candidate| {
            candidate["job"].as_str() == Some(job_id.as_str())
                && candidate["stage"] == json!("complete")
                && candidate["verified"].as_u64() == Some(8)
        },
    );
    assert_eq!(job["total"].as_u64(), Some(8), "{prop}: job total: {job}");
    let home_frames = job["home_frames"].as_u64().unwrap_or(u64::MAX);
    let lanes = job["lanes"].as_array().cloned().unwrap_or_default();
    let lane_sum: u64 = lanes
        .iter()
        .map(|lane| lane["verified"].as_u64().unwrap_or(0))
        .sum();
    assert_eq!(
        home_frames + lane_sum,
        8,
        "{prop}: verified frames must partition total: {job}"
    );
    // On an unpinned 8-frame run, home may legitimately drain the remaining
    // frames while the killed worker is reconnecting; verify the recovered
    // worker is genuinely ready by executing a pinned frame on it afterwards.
    if let Some(wid_lane) = lanes.iter().find(|lane| lane["id"].as_str() == Some(wid.as_str())) {
        assert!(
            wid_lane["verified"].as_u64().is_some_and(|verified| verified > 0),
            "{prop}: recovered worker lane reported zero verified: {job}"
        );
    }
    let post_png = home.sb.path("post-grace-worker.png");
    let post_seen = farm_job_ids(home);
    let post_out = home
        .sb
        .ba_json(
            "film",
            "render.frame",
            &json!({
                "path": path_str(&post_png),
                "frame": 1,
                "width": 64u32,
                "height": 48u32,
                "samples": 1u32,
                "engine": "CYCLES",
                "device": "CPU",
                "worker": wid,
                "attach": "none"
            }),
        )
        .expect("post-grace pinned render.frame");
    let _ = ok_json(&post_out, prop);
    check_png(&post_png, 64, 48, prop);
    let post_job = wait_new_complete_job(home, "film", &post_seen, Duration::from_secs(30), prop);
    assert_eq!(post_job["home_frames"].as_u64(), Some(0), "{prop}: {post_job}");
    assert!(
        post_job["lanes"].as_array().is_some_and(|ls| {
            ls.iter().any(|l| l["id"].as_str() == Some(wid.as_str()) && l["verified"] == json!(1))
        }),
        "{prop}: recovered worker did not render post-grace frame: {post_job}"
    );
    let expected_files = frame_names(&frames, "png");
    assert_files(&out_dir, &expected_files, prop);
    for name in &expected_files {
        check_png(&out_dir.join(name), 128, 128, prop);
    }
    let served = wait_job(&home.sb, "film", &job_id, 30_000, prop);
    assert_eq!(
        served["state"].as_str(),
        Some("succeeded"),
        "{prop}: job.wait state: {served}"
    );
    assert_eq!(
        served.pointer("/result/frames_rendered").and_then(Value::as_u64),
        Some(8),
        "{prop}: job.wait result: {served}"
    );
}

fn dual_scene_blood(r: f32, g: f32, b: f32) -> String {
    format!(
        r#"use baku;

pub fn run(s: baku.Scene) needs {{ baku.Baku }} fails {{ baku.BaError }} {{
    s.render_engine("CYCLES")?
    s.frame_range(0i32, 2i32)?
    s.sky(0.22, 0.24, 0.26)?
    let mat = s.material("HeroMat", baku.pbr({r:.3}, {g:.3}, {b:.3}, 0.0, 0.6))?
    let h = s.box("Hero", 1.5, 1.5, 1.5)?.at(0.0, 0.0, 0.6)?.mat(mat)?
    let _ = h.key_loc(0u32, -0.4, 0.0, 0.6)?
    let _ = h.key_loc(2u32, 0.4, 0.0, 0.6)?
    let _ = s.light(baku.point(900.0, 0.2).at(2.0, -2.5, 3.0))?
    s.shot(baku.Shot {{
        frame: 0u32,
        name: "Cam",
        camera: baku.camera(42.0).at(0.0, -4.5, 1.8).look_at(0.0, 0.0, 0.6),
    }})?
}}
"#
    )
}

/// P-BB-22D-01-DUAL: two dual-role nodes A (home-first) and B (worker-first)
/// host each other. Disjoint role locks and admin sockets are held; reciprocal
/// pinned frames render concurrently as distinct valid red/blue PNGs recorded
/// on each home; killing A's worker-role broker leaves A's home-role broker
/// alive and able to render through B's surviving base worker.
#[test]
fn p_bb_22d_01_dual_role_reciprocal_render_and_isolation() {
    let prop = "P-BB-22D-01-DUAL";
    let Some(_) = require_cycles(prop) else {
        return;
    };
    require_blood(prop);
    let a = FarmNode::with_policy(
        "p01-dual",
        "a",
        &json!({ "loopback": true, "device": "CPU" }),
        SandboxOpts::default(),
    )
    .expect("create dual node A");
    let b = FarmNode::with_policy(
        "p01-dual",
        "b",
        &json!({ "loopback": true, "device": "CPU" }),
        SandboxOpts::default(),
    )
    .expect("create dual node B");

    let (b_wid, b_paired) = admin_id(&b.sb);
    assert!(!b_paired, "{prop}: fresh B must be unpaired");
    assert!(is_lower_hex(&b_wid, 64), "{prop}: B worker id 64-hex");
    let b_worker_store = read_trust(&b);
    assert_eq!(b_worker_store["role"].as_str(), Some("worker"));
    assert_eq!(b_worker_store["self_id"].as_str(), Some(b_wid.as_str()));

    let host_b = host_ticket(&a, "dual-a", &b_wid);
    host_b.assert_ok(prop);
    let ticket_a = host_b.stdout.trim().to_owned();
    assert!(ticket_a.starts_with("bakuwrk"), "{prop}: A host ticket");
    let (a_home_id, _, _) = parse_host_stderr(&host_b);
    assert!(is_lower_hex(&a_home_id, 64));
    let join_b = join_stdin(&b, &ticket_a);
    join_b.assert_ok(prop);
    assert!(join_b.stderr.contains(&format!("home {a_home_id}")));
    wait_worker_idle(&a, &b_wid, Duration::from_secs(30), prop);
    let a_home_store = read_trust(&a);
    assert_eq!(a_home_store["role"].as_str(), Some("home"));
    assert_eq!(a_home_store["self_id"].as_str(), Some(a_home_id.as_str()));

    let (a_wid, a_paired) = admin_id(&a.sb);
    assert!(!a_paired, "{prop}: fresh A worker role unpaired");
    assert!(is_lower_hex(&a_wid, 64));
    assert_ne!(a_wid, a_home_id, "{prop}: A dual role ids distinct");
    let a_worker_store = read_json(&trust_dir(&a).join("worker/workers.json"));
    assert_eq!(a_worker_store["role"].as_str(), Some("worker"));
    assert_eq!(a_worker_store["self_id"].as_str(), Some(a_wid.as_str()));

    let host_a = host_ticket(&b, "dual-b", &a_wid);
    host_a.assert_ok(prop);
    let ticket_b = host_a.stdout.trim().to_owned();
    assert!(ticket_b.starts_with("bakuwrk"), "{prop}: B host ticket");
    let (b_home_id, _, _) = parse_host_stderr(&host_a);
    assert!(is_lower_hex(&b_home_id, 64));
    assert_ne!(b_home_id, b_wid, "{prop}: B dual role ids distinct");
    let join_a = join_stdin(&a, &ticket_b);
    join_a.assert_ok(prop);
    assert!(join_a.stderr.contains(&format!("home {b_home_id}")));
    wait_worker_idle(&b, &a_wid, Duration::from_secs(30), prop);
    wait_worker_idle(&a, &b_wid, Duration::from_secs(30), prop);
    let b_home_store = read_json(&trust_dir(&b).join("home/workers.json"));
    assert_eq!(b_home_store["role"].as_str(), Some("home"));
    assert_eq!(b_home_store["self_id"].as_str(), Some(b_home_id.as_str()));
    let b_worker_store_again = read_trust(&b);
    assert_eq!(b_worker_store_again["role"].as_str(), Some("worker"));
    assert_eq!(b_worker_store_again["self_id"].as_str(), Some(b_wid.as_str()));

    assert_eq!(
        lock_names(&a),
        BTreeSet::from(["broker.lock".to_owned(), "worker-broker.lock".to_owned()]),
        "{prop}: A dual role lock files"
    );
    assert_eq!(
        lock_names(&b),
        BTreeSet::from(["broker.lock".to_owned(), "home-broker.lock".to_owned()]),
        "{prop}: B dual role lock files"
    );
    for (node, names) in [
        (&a, ["broker.lock", "worker-broker.lock"]),
        (&b, ["broker.lock", "home-broker.lock"]),
    ] {
        for name in names {
            assert!(
                is_flock_held(&farm_path(&node.sb, name)),
                "{prop}: {} {name} must be held",
                node.name
            );
        }
    }
    assert!(farm_path(&a.sb, "admin.sock").exists());
    assert!(farm_path(&a.sb, "worker-admin.sock").exists());
    assert!(farm_path(&b.sb, "admin.sock").exists());
    assert!(farm_path(&b.sb, "home-admin.sock").exists());

    let a_home_pid = broker_pid(&a, "--farm-home", prop);
    let a_worker_pid = broker_pid(&a, "--farm-worker", prop);
    let b_home_pid = broker_pid(&b, "--farm-home", prop);
    let b_worker_pid = broker_pid(&b, "--farm-worker", prop);
    assert_ne!(a_home_pid, a_worker_pid);
    assert_ne!(b_home_pid, b_worker_pid);

    let a_status = a
        .wait_status(Duration::from_secs(20), "A home serves B idle", |status| {
            status.pointer("/farm/role").and_then(Value::as_str) == Some("home")
                && farm_worker(status, &b_wid).is_some_and(|row| row["state"] == json!("idle"))
        })
        .unwrap_or_else(|error| panic!("{prop}: {error:#}\n{}", a.dump_logs()));
    assert_lan_worker_row(
        farm_worker(&a_status, &b_wid).expect("B row on A"),
        &b_wid,
        prop,
    );
    let b_status = b
        .wait_status(Duration::from_secs(20), "B home serves A idle", |status| {
            status.pointer("/farm/role").and_then(Value::as_str) == Some("home")
                && farm_worker(status, &a_wid).is_some_and(|row| row["state"] == json!("idle"))
        })
        .unwrap_or_else(|error| panic!("{prop}: {error:#}\n{}", b.dump_logs()));
    assert_lan_worker_row(
        farm_worker(&b_status, &a_wid).expect("A row on B"),
        &a_wid,
        prop,
    );

    install_scene(&a.sb, "dual-a", prop, &dual_scene_blood(0.85, 0.12, 0.10));
    install_scene(&b.sb, "dual-b", prop, &dual_scene_blood(0.10, 0.18, 0.85));
    let out_ab = a.sb.path("a-to-b.png");
    let out_ba = b.sb.path("b-to-a.png");
    let params_ab = json!({
        "path": path_str(&out_ab),
        "frame": 1,
        "width": 64u32,
        "height": 48u32,
        "samples": 1u32,
        "engine": "CYCLES",
        "device": "CPU",
        "worker": b_wid,
        "attach": "none"
    });
    let params_ba = json!({
        "path": path_str(&out_ba),
        "frame": 1,
        "width": 64u32,
        "height": 48u32,
        "samples": 1u32,
        "engine": "CYCLES",
        "device": "CPU",
        "worker": a_wid,
        "attach": "none"
    });
    let (run_ab, run_ba) = std::thread::scope(|scope| {
        let thread_ab = scope.spawn(|| a.sb.ba_json("dual-a", "render.frame", &params_ab));
        let thread_ba = scope.spawn(|| b.sb.ba_json("dual-b", "render.frame", &params_ba));
        (
            thread_ab
                .join()
                .unwrap_or_else(|_| panic!("{prop}: A->B render thread panicked")),
            thread_ba
                .join()
                .unwrap_or_else(|_| panic!("{prop}: B->A render thread panicked")),
        )
    });
    let cmd_ab = run_ab
        .unwrap_or_else(|error| panic!("{prop}: A->B render.frame spawn: {error:#}"));
    let res_ab = ok_json(&cmd_ab, prop);
    assert_eq!(res_ab["frame"].as_i64(), Some(1), "{prop}: A->B frame: {res_ab}");
    assert_eq!(res_ab["width"].as_u64(), Some(64), "{prop}: A->B width: {res_ab}");
    assert_eq!(res_ab["height"].as_u64(), Some(48), "{prop}: A->B height: {res_ab}");
    assert_eq!(res_ab["engine"].as_str(), Some("CYCLES"));
    assert_eq!(res_ab["device"].as_str(), Some("CPU"));
    let stats_ab = check_png(&out_ab, 64, 48, prop);
    let cmd_ba = run_ba
        .unwrap_or_else(|error| panic!("{prop}: B->A render.frame spawn: {error:#}"));
    let res_ba = ok_json(&cmd_ba, prop);
    assert_eq!(res_ba["frame"].as_i64(), Some(1), "{prop}: B->A frame: {res_ba}");
    assert_eq!(res_ba["width"].as_u64(), Some(64), "{prop}: B->A width: {res_ba}");
    assert_eq!(res_ba["height"].as_u64(), Some(48), "{prop}: B->A height: {res_ba}");
    assert_eq!(res_ba["engine"].as_str(), Some("CYCLES"));
    assert_eq!(res_ba["device"].as_str(), Some("CPU"));
    let stats_ba = check_png(&out_ba, 64, 48, prop);
    let diff = image_diff(&stats_ab, &stats_ba)
        .unwrap_or_else(|error| panic!("{prop}: image diff: {error:#}"));
    assert!(
        diff.mae > 5.0,
        "{prop}: reciprocal red/blue frames must differ (mae={:.3})",
        diff.mae
    );

    let job_a = wait_farm_job(&a, Duration::from_secs(45), "A home pinned frame job", prop, |job| {
        job["session"] == json!("dual-a")
            && job["total"] == json!(1)
            && job["stage"] == json!("complete")
            && job["verified"] == json!(1)
            && job["home_frames"] == json!(0)
            && job["lanes"].as_array().is_some_and(|lanes| {
                lanes.iter().any(|lane| {
                    lane["id"].as_str() == Some(b_wid.as_str()) && lane["verified"] == json!(1)
                })
            })
    });
    assert_eq!(job_a["verified"].as_u64(), Some(1));
    let job_b = wait_farm_job(&b, Duration::from_secs(45), "B home pinned frame job", prop, |job| {
        job["session"] == json!("dual-b")
            && job["total"] == json!(1)
            && job["stage"] == json!("complete")
            && job["verified"] == json!(1)
            && job["home_frames"] == json!(0)
            && job["lanes"].as_array().is_some_and(|lanes| {
                lanes.iter().any(|lane| {
                    lane["id"].as_str() == Some(a_wid.as_str()) && lane["verified"] == json!(1)
                })
            })
    });
    assert_eq!(job_b["verified"].as_u64(), Some(1));

    assert!(
        send_signal(a_worker_pid, libc::SIGKILL),
        "{prop}: kill A worker-role broker {a_worker_pid}"
    );
    wait_pid_dead(a_worker_pid, Duration::from_secs(10), prop);
    assert!(
        wait_lock_gone(
            &farm_path(&a.sb, "worker-broker.lock"),
            Duration::from_secs(10)
        ),
        "{prop}: A worker-role broker lock released"
    );
    assert!(
        is_flock_held(&farm_path(&a.sb, "broker.lock")),
        "{prop}: A home-role broker lock survives"
    );
    assert!(
        process_alive(a_home_pid),
        "{prop}: A home-role broker process survives"
    );
    assert_eq!(
        broker_pid(&a, "--farm-home", prop),
        a_home_pid,
        "{prop}: A home-role broker pid unchanged"
    );
    assert!(process_alive(b_home_pid), "{prop}: B home broker survives");
    assert!(process_alive(b_worker_pid), "{prop}: B worker broker survives");
    assert!(is_flock_held(&farm_path(&b.sb, "broker.lock")));
    assert!(is_flock_held(&farm_path(&b.sb, "home-broker.lock")));
    wait_worker_state(
        &b,
        &a_wid,
        Duration::from_secs(20),
        "A worker leaves B home idle roster",
        prop,
        |row| row.is_some_and(|value| value["state"].as_str() != Some("idle")),
    );

    let seen = farm_job_ids(&a);
    let survive_out = a.sb.path("a-to-b-after-kill.png");
    let survive = a
        .sb
        .ba_json(
            "dual-a",
            "render.frame",
            &json!({
                "path": path_str(&survive_out),
                "frame": 1,
                "width": 64u32,
                "height": 48u32,
                "samples": 1u32,
                "engine": "CYCLES",
                "device": "CPU",
                "worker": b_wid,
                "attach": "none"
            }),
        )
        .expect("A->B render.frame after killing A worker role");
    let survive_res = ok_json(&survive, prop);
    assert_eq!(survive_res["width"].as_u64(), Some(64));
    assert_eq!(survive_res["height"].as_u64(), Some(48));
    check_png(&survive_out, 64, 48, prop);
    let job_survive = wait_new_complete_job(&a, "dual-a", &seen, Duration::from_secs(45), prop);
    assert_eq!(job_survive["verified"].as_u64(), Some(1));
    assert_eq!(job_survive["home_frames"], json!(0));
    assert!(
        job_survive["lanes"].as_array().is_some_and(|lanes| {
            lanes.iter().any(|lane| {
                lane["id"].as_str() == Some(b_wid.as_str()) && lane["verified"] == json!(1)
            })
        }),
        "{prop}: surviving A home lanes: {job_survive}"
    );
    let a_status_after = a
        .wait_status(Duration::from_secs(20), "A home still serves B", |status| {
            status.pointer("/farm/role").and_then(Value::as_str) == Some("home")
                && farm_worker(status, &b_wid).is_some_and(|row| {
                    row["state"] == json!("idle") && row["leased"] == json!([])
                })
        })
        .unwrap_or_else(|error| panic!("{prop}: {error:#}\n{}", a.dump_logs()));
    assert_eq!(
        a_status_after.pointer("/farm/role").and_then(Value::as_str),
        Some("home")
    );
    assert_eq!(
        broker_pid(&a, "--farm-home", prop),
        a_home_pid,
        "{prop}: A home-role broker pid unchanged after fallback render"
    );
}

/// P-BB-22D-01-POLICY: property over valid farm-policy variants
/// (`cache_budget_gb`, `max_scene_bytes`, `cluster_id`, `read_only`,
/// `peer_names`): each variant joins cleanly, reports consistent home/worker
/// capabilities and cache budget, preserves trust, and holds both broker locks.
#[test]
fn p_bb_22d_01_pbt_policy_variant_capabilities() {
    let prop = "P-BB-22D-01-POLICY";
    bb_property(
        prop,
        4,
        gens::tuple((
            gens::u64_range(1..=6),
            gens::u64_range(1_000_000..=8_000_000),
            gens::u8_range(0..=2),
            gens::bool(),
            gens::u8_range(0..=1),
        )),
        |_cx, (budget_gb, max_scene_bytes, cluster_tag, read_only, names_flag)| {
            let cluster_id = match cluster_tag {
                0 => None,
                1 => Some("p01-policy-alpha"),
                _ => Some("cloud:local:region-1"),
            };
            let mut policy = json!({
                "loopback": true,
                "device": "CPU",
                "cache_budget_gb": budget_gb,
                "max_scene_bytes": max_scene_bytes,
                "read_only": read_only
            });
            if let Some(id) = cluster_id {
                policy["cluster_id"] = json!(id);
            }
            if names_flag == 1 {
                policy["peer_names"] = json!({
                    "0123456789abcdef0123456789abcdef": "policy-lab"
                });
            }
            let cluster = FarmCluster::with_config("p01-policy", 1, policy, None)
                .unwrap_or_else(|error| panic!("{prop}: create policy cluster: {error:#}"));
            let wid = cluster
                .worker_ids
                .first()
                .expect("policy cluster worker id")
                .clone();
            cluster
                .pair_all("film", Duration::from_secs(90))
                .unwrap_or_else(|error| {
                    panic!(
                        "{prop}: pair policy cluster: {error:#}\n{}",
                        cluster.home.dump_logs()
                    )
                });
            let home_status = cluster
                .home
                .wait_status(
                    Duration::from_secs(20),
                    "policy worker idle with announced budget",
                    |status| {
                        status.pointer("/farm/role").and_then(Value::as_str) == Some("home")
                            && status.pointer("/farm/stale").and_then(Value::as_bool)
                                == Some(false)
                            && status
                                .pointer("/farm/age_ms")
                                .and_then(Value::as_u64)
                                .is_some_and(|age| age < 5000)
                            && farm_worker(status, &wid).is_some_and(|row| {
                                row["state"] == json!("idle")
                                    && row["cache_budget_bytes"]
                                        .as_u64()
                                        .is_some_and(|bytes| bytes > 0)
                            })
                    },
                )
                .unwrap_or_else(|error| {
                    panic!(
                        "{prop}: {error:#}\n{}",
                        cluster.home.dump_logs()
                    )
                });
            let row = farm_worker(&home_status, &wid)
                .unwrap_or_else(|| panic!("{prop}: missing policy worker row: {home_status}"));
            prop_assert_eq!(row["id"].as_str(), Some(wid.as_str()), "{prop}: row id");
            prop_assert_eq!(row["state"].as_str(), Some("idle"), "{prop}: row state: {row}");
            prop_assert_eq!(row["role"].as_str(), Some("lan"), "{prop}: row role: {row}");
            prop_assert_eq!(row["cycles"].as_str(), Some("CPU"), "{prop}: row cycles: {row}");
            prop_assert_eq!(
                row["label"].as_str(),
                Some(std::env::consts::OS),
                "{prop}: row label: {row}"
            );
            prop_assert!(
                row["hostname"].as_str().is_some_and(|name| !name.is_empty()),
                "{prop}: row hostname: {row}"
            );
            prop_assert_eq!(
                row["health_status"].as_str(),
                Some("unknown"),
                "{prop}: row health: {row}"
            );
            prop_assert_eq!(
                row["grace_remaining_s"].as_u64(),
                Some(0),
                "{prop}: row grace: {row}"
            );
            prop_assert_eq!(row["leased"], json!([]), "{prop}: row leased: {row}");
            prop_assert_eq!(row["waiting"].as_u64(), Some(0), "{prop}: row waiting: {row}");
            prop_assert_eq!(row["queue"], json!([]), "{prop}: row queue: {row}");
            prop_assert!(row["reason"].is_null(), "{prop}: row reason: {row}");
            prop_assert!(
                row["path"].as_str().is_some_and(|path| !path.is_empty()),
                "{prop}: row path: {row}"
            );

            let worker = &cluster.workers[0];
            let worker_status = worker
                .wait_status(
                    Duration::from_secs(20),
                    "policy worker own status idle",
                    |status| {
                        status.pointer("/farm/role").and_then(Value::as_str) == Some("worker")
                            && status.pointer("/farm/stale").and_then(Value::as_bool)
                                == Some(false)
                            && status
                                .pointer("/farm/age_ms")
                                .and_then(Value::as_u64)
                                .is_some_and(|age| age < 5000)
                            && farm_worker(status, &wid).is_some_and(|value| {
                                value["state"] == json!("idle")
                                    && value["cache_budget_bytes"]
                                        .as_u64()
                                        .is_some_and(|bytes| bytes > 0)
                            })
                    },
                )
                .unwrap_or_else(|error| {
                    panic!("{prop}: {error:#}\n{}", worker.dump_logs())
                });
            let worker_row = farm_worker(&worker_status, &wid)
                .unwrap_or_else(|| panic!("{prop}: missing worker row: {worker_status}"));
            prop_assert_eq!(worker_row["id"].as_str(), Some(wid.as_str()));
            prop_assert_eq!(worker_row["state"].as_str(), Some("idle"));
            prop_assert_eq!(worker_row["cycles"].as_str(), Some("CPU"));
            prop_assert_eq!(worker_row["leased"], json!([]));
            prop_assert_eq!(worker_row["outbox_frames"].as_u64(), Some(0));

            let cap = budget_gb << 30;
            let worker_budget = worker_row["cache_budget_bytes"].as_u64().unwrap_or(0);
            let home_budget = row["cache_budget_bytes"].as_u64().unwrap_or(0);
            prop_assert!(
                worker_budget > 0 && worker_budget <= cap,
                "{prop}: worker budget {worker_budget} outside 1..={cap}"
            );
            prop_assert!(
                home_budget > 0 && home_budget <= cap,
                "{prop}: home row budget {home_budget} outside 1..={cap}"
            );
            prop_assert_eq!(
                worker_budget,
                home_budget,
                "{prop}: home and worker cache budget must agree"
            );

            let home_trust = read_trust(&cluster.home);
            prop_assert_eq!(home_trust["role"].as_str(), Some("home"));
            prop_assert_eq!(
                home_trust["peers"].as_array().map(Vec::len),
                Some(1),
                "{prop}: home trust peers"
            );
            prop_assert_eq!(
                home_trust["peers"][0]["grants"].as_array().map(Vec::len),
                Some(1),
                "{prop}: home trust grants"
            );
            prop_assert!(
                home_trust["peers"][0]["paired_at"].as_u64().is_some(),
                "{prop}: home paired_at"
            );
            let worker_trust = read_trust(worker);
            prop_assert_eq!(worker_trust["role"].as_str(), Some("worker"));
            prop_assert_eq!(
                worker_trust["peers"].as_array().map(Vec::len),
                Some(1),
                "{prop}: worker trust peers"
            );
            prop_assert!(
                worker_trust["peers"][0]["paired_at"].as_u64().is_some(),
                "{prop}: worker paired_at"
            );
            prop_assert!(
                is_flock_held(&farm_path(&cluster.home.sb, "broker.lock")),
                "{prop}: home broker lock"
            );
            prop_assert!(
                is_flock_held(&farm_path(&worker.sb, "broker.lock")),
                "{prop}: worker broker lock"
            );
            assert_no_login_service(&cluster.home.sb, prop);
            assert_no_login_service(&worker.sb, prop);
        },
    )
    .check();
}
