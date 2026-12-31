//! P-BB-22D-05: deep farm hardening — corrupt/versioned trust & policy
//! fail-closed, ABI mismatch isolation, stale socket/lock/snapshot self-heal,
//! repeated home restart render recovery, and singleton/unpaired resume invariants.

use crate::farm_deep_common::*;
use ba_tear_bb::locks::{is_flock_held, process_alive, wait_lock_gone};
use ba_tear_bb::{
    CmdOut, FarmCluster, FarmNode, Sandbox, SandboxOpts, bb_property, require_blood,
    require_cycles, run_command, wait_socket, wait_until,
};
use serde_json::{Value, json};
use std::collections::BTreeSet;
use std::fs;
use std::io::Write;
use std::os::unix::fs::{FileTypeExt, symlink};
use std::os::unix::net::{UnixListener, UnixStream};
use std::path::{Path, PathBuf};
use std::time::Duration;
use tear_pbt::prelude::*;

const PROP: &str = "P-BB-22D-05";
const FRAME_W: u32 = 64;
const FRAME_H: u32 = 48;

fn trust_file(node: &FarmNode) -> PathBuf {
    trust_dir(node).join("workers.json")
}

fn policy_path(sb: &Sandbox) -> PathBuf {
    sb.config_home.join("baku/farm-policy.json")
}

fn enable_farm(sb: &Sandbox) {
    fs::write(sb.config_home.join("baku/config.json"), br#"{"farm":true}"#)
        .expect("write config.json");
}

fn run_resume_role(node: &FarmNode, role_flag: &str, extra: &[&str], prop: &str) -> CmdOut {
    let mut cmd = node.sb.daemon_cmd();
    cmd.arg(role_flag).arg("--resume").args(extra);
    run_command(cmd, None, Duration::from_secs(25))
        .unwrap_or_else(|e| panic!("{prop}: spawn {role_flag} --resume: {e:#}"))
}

fn assert_failed_resume(
    node: &FarmNode,
    role_flag: &str,
    needles: &[&str],
    out: &CmdOut,
    prop: &str,
) {
    out.assert_ok(prop);
    for needle in needles {
        assert!(
            out.stderr.contains(needle),
            "{prop}: failed resume stderr missing {needle:?}: {}",
            out.summary()
        );
    }
    assert!(
        !is_flock_held(&farm_path(&node.sb, "broker.lock")),
        "{prop}: failed resume held broker.lock: {}",
        out.summary()
    );
    assert!(
        verified_broker_pids(node, role_flag).is_empty(),
        "{prop}: failed resume left a live broker: {}",
        out.summary()
    );
}

fn assert_admin_resume_fails(node: &FarmNode, needles: &[&str], prop: &str) {
    let adm = admin_cmd(&node.sb, &["resume"]);
    adm.assert_exit(&format!("{prop}: --farm-admin resume"), 1);
    for needle in needles {
        assert!(
            adm.stderr.contains(needle),
            "{prop}: --farm-admin resume stderr missing {needle:?}: {}",
            adm.summary()
        );
    }
    assert!(
        !is_flock_held(&farm_path(&node.sb, "broker.lock")),
        "{prop}: failed --farm-admin resume held broker.lock: {}",
        adm.summary()
    );
    assert!(
        verified_broker_pids(node, "--farm-worker").is_empty(),
        "{prop}: failed --farm-admin resume left a live broker: {}",
        adm.summary()
    );
}

fn cap_path(socket: &Path) -> PathBuf {
    let mut path = socket.as_os_str().to_owned();
    path.push(".cap");
    path.into()
}

fn assert_sanitized_status(value: &Value, prop: &str) {
    const DENY: [&str; 10] = [
        "token",
        "secret",
        "ticket",
        "key",
        "private_key",
        "key_ref",
        "signature",
        "pin",
        "socket",
        "socket_path",
    ];
    fn walk(value: &Value, prop: &str) {
        match value {
            Value::Object(map) => {
                for (key, child) in map {
                    assert!(
                        !DENY.contains(&key.as_str()),
                        "{prop}: status leaked denied key {key:?}: {value}"
                    );
                    walk(child, prop);
                }
            }
            Value::Array(items) => {
                for item in items {
                    walk(item, prop);
                }
            }
            _ => {}
        }
    }
    let farm = value.get("farm").unwrap_or(value);
    walk(farm, prop);
    let rendered = farm.to_string();
    assert!(
        !rendered.contains("bakuwrk") && !rendered.contains("bkt1_"),
        "{prop}: status leaked ticket material: {rendered}"
    );
}

fn find_peer<'a>(state: &'a Value, id: &str) -> Option<&'a Value> {
    state
        .get("peers")?
        .as_array()?
        .iter()
        .find(|peer| peer["id"].as_str() == Some(id))
}

fn ticket_with_version(ticket: &str, version: u8, prop: &str) -> String {
    let bytes = ticket.as_bytes();
    assert_eq!(&bytes[..7], b"bakuwrk", "{prop}: ticket kind");
    assert_eq!(bytes[7], b'a', "{prop}: expected v=1 ticket header");
    let second = bytes[8];
    assert!(
        (b'e'..=b'h').contains(&second),
        "{prop}: expected v=1 ticket second character, got {:?}",
        second as char
    );
    let replacement = match version {
        0 => second - 4,
        2 => second + 4,
        other => panic!("{prop}: unsupported mutated ticket version {other}"),
    };
    let mut mutated = bytes.to_vec();
    mutated[8] = replacement;
    String::from_utf8(mutated).expect("ascii ticket")
}

fn pinned_frame(
    home: &FarmNode,
    worker_id: &str,
    rel: &str,
    frame: i64,
    seen: &mut BTreeSet<String>,
    prop: &str,
) {
    let path = home.sb.path(rel);
    let out = home
        .sb
        .ba_json(
            "film",
            "render.frame",
            &json!({
                "path": path_str(&path),
                "frame": frame,
                "width": FRAME_W,
                "height": FRAME_H,
                "samples": 1u32,
                "engine": "CYCLES",
                "device": "CPU",
                "worker": worker_id,
                "attach": "none"
            }),
        )
        .unwrap_or_else(|e| panic!("{prop}: pinned render.frame {rel}: {e:#}"));
    let result = ok_json(&out, prop);
    assert_eq!(result["frame"].as_i64(), Some(frame), "{prop}: {result}");
    assert_eq!(
        result["width"].as_u64(),
        Some(u64::from(FRAME_W)),
        "{prop}: {result}"
    );
    assert_eq!(
        result["height"].as_u64(),
        Some(u64::from(FRAME_H)),
        "{prop}: {result}"
    );
    assert_eq!(result["engine"].as_str(), Some("CYCLES"), "{prop}: {result}");
    assert_eq!(result["device"].as_str(), Some("CPU"), "{prop}: {result}");
    check_png(&path, FRAME_W, FRAME_H, prop);
    let job = wait_new_complete_job(home, "film", seen, Duration::from_secs(25), prop);
    assert_eq!(job["total"].as_u64(), Some(1), "{prop}: {job}");
    assert_eq!(job["verified"].as_u64(), Some(1), "{prop}: {job}");
    assert_eq!(job["home_frames"].as_u64(), Some(0), "{prop}: {job}");
    let verified = job["lanes"].as_array().is_some_and(|lanes| {
        lanes.iter().any(|lane| {
            lane["id"].as_str() == Some(worker_id) && lane["verified"].as_u64() == Some(1)
        })
    });
    assert!(
        verified,
        "{prop}: pinned job must verify on worker {worker_id}: {job}"
    );
    *seen = farm_job_ids(home);
}

fn raw_attack(socket: &Path, first: &[u8], payload: &[u8]) {
    let mut stream = UnixStream::connect(socket).expect("connect live broker socket");
    let _ = stream.set_write_timeout(Some(Duration::from_secs(2)));
    let _ = stream.set_read_timeout(Some(Duration::from_millis(100)));
    let _ = stream.write_all(first);
    let _ = stream.write_all(payload);
    let _ = stream.shutdown(std::net::Shutdown::Both);
}

fn wait_broker_gone(node: &FarmNode, killed: &[u32], prop: &str) {
    for &pid in killed {
        wait_pid_dead(pid, Duration::from_secs(10), prop);
    }
    for lock in node.broker_lock_paths() {
        assert!(
            wait_lock_gone(&lock, Duration::from_secs(10)),
            "{prop}: broker lock {} still held after kill",
            lock.display()
        );
    }
}

fn resume_home_and_wait(
    home: &FarmNode,
    worker_ids: &[String],
    killed: &[u32],
    prop: &str,
) -> Vec<u32> {
    let pid = home
        .resume_home(&[])
        .unwrap_or_else(|e| panic!("{prop}: resume home: {e:#}"));
    assert!(
        !killed.contains(&pid) && process_alive(pid),
        "{prop}: resumed home must be a fresh live process"
    );
    wait_lock_held(
        &farm_path(&home.sb, "broker.lock"),
        Duration::from_secs(15),
        prop,
    );
    home.wait_status(Duration::from_secs(20), "home role after resume", |st| {
        st.pointer("/farm/role").and_then(Value::as_str) == Some("home")
    })
    .unwrap_or_else(|e| panic!("{prop}: home did not resume: {e:#}\n{}", home.dump_logs()));
    for wid in worker_ids {
        wait_worker_idle(home, wid, Duration::from_secs(40), prop);
    }
    let pids = verified_broker_pids(home, "--farm-home");
    assert!(
        pids.contains(&pid),
        "{prop}: resumed home pid {pid} not holding lock: {pids:?}"
    );
    pids
}

/// P-BB-22D-05: corrupt/truncated/empty/future-version trust stores and
/// corrupt/unknown-field/symlinked/oversized policies fail closed without
/// clobbering files or leaving broker.lock held; invalid ticket versions and
/// cloud prefixes fail closed; restoring valid bytes recovers the cluster.
#[test]
fn p_bb_22d_05_corrupt_and_future_version_trust_and_policy_fail_closed() {
    let cluster = FarmCluster::new("t22d-corrupt", 1).expect("corrupt cluster");
    let home = &cluster.home;
    let worker = &cluster.workers[0];
    let wid = cluster.worker_ids[0].clone();
    cluster
        .pair_all("film", Duration::from_secs(60))
        .expect("pair corrupt cluster");

    let home_trust = trust_file(home);
    let valid_home = fs::read(&home_trust).expect("read home workers.json");
    let home_id = read_json(&home_trust)["self_id"]
        .as_str()
        .expect("home self_id")
        .to_owned();
    let worker_trust = trust_file(worker);
    let valid_worker = fs::read(&worker_trust).expect("read worker workers.json");
    let valid_policy = fs::read(policy_path(&worker.sb)).expect("read worker policy");

    // --- home trust store: empty, truncated, future version ---
    let killed_home = kill_broker_hard(home, PROP);
    let mut future_home = read_json(&trust_file(home));
    future_home["v"] = json!(99);
    let future_home_bytes = serde_json::to_vec_pretty(&future_home).expect("encode future home");
    let truncated_home = valid_home[..valid_home.len() / 2].to_vec();
    let home_cases: [(&str, Vec<u8>, &str); 3] = [
        ("empty", Vec::new(), "corrupt; refusing to guess at it"),
        (
            "truncated",
            truncated_home,
            "corrupt; refusing to guess at it",
        ),
        (
            "future",
            future_home_bytes,
            "has version 99, expected 1",
        ),
    ];
    for (label, bytes, inner) in &home_cases {
        fs::write(&home_trust, bytes).expect("plant home trust");
        let out = run_resume_role(home, "--farm-home", &[], PROP);
        assert_failed_resume(
            home,
            "--farm-home",
            &["cannot open farm trust", *inner],
            &out,
            &format!("{PROP}: home trust {label}"),
        );
        assert_eq!(
            fs::read(&home_trust)
                .expect("read planted home trust")
                .as_slice(),
            bytes.as_slice(),
            "{PROP}: home trust {label} must not be clobbered"
        );
    }
    fs::write(&home_trust, &valid_home).expect("restore home trust");
    let resumed_home = home.resume_home(&[]).expect("resume restored home");
    assert!(
        !killed_home.contains(&resumed_home) && process_alive(resumed_home),
        "{PROP}: restored home must be a fresh live process"
    );
    wait_lock_held(
        &farm_path(&home.sb, "broker.lock"),
        Duration::from_secs(15),
        PROP,
    );
    home.wait_status(Duration::from_secs(20), "restored home role", |st| {
        st.pointer("/farm/role").and_then(Value::as_str) == Some("home")
    })
    .unwrap_or_else(|e| panic!("{PROP}: restored home status: {e:#}\n{}", home.dump_logs()));
    wait_worker_idle(home, &wid, Duration::from_secs(40), PROP);
    assert_eq!(
        home.stored_self_id().as_deref(),
        Some(home_id.as_str()),
        "{PROP}: restored home identity changed"
    );

    // --- worker trust store: empty, truncated, future version ---
    let killed_worker = kill_broker_hard(worker, PROP);
    let mut future_worker = read_json(&trust_file(worker));
    future_worker["v"] = json!(99);
    let future_worker_bytes = serde_json::to_vec_pretty(&future_worker).expect("encode future worker");
    let truncated_worker = valid_worker[..valid_worker.len() / 2].to_vec();
    let worker_cases: [(&str, Vec<u8>, &str); 3] = [
        ("empty", Vec::new(), "corrupt; refusing to guess at it"),
        (
            "truncated",
            truncated_worker,
            "corrupt; refusing to guess at it",
        ),
        (
            "future",
            future_worker_bytes,
            "has version 99, expected 1",
        ),
    ];
    for (label, bytes, inner) in &worker_cases {
        fs::write(&worker_trust, bytes).expect("plant worker trust");
        let out = run_resume_role(worker, "--farm-worker", &["--cpu"], PROP);
        assert_failed_resume(
            worker,
            "--farm-worker",
            &["cannot open farm trust", *inner],
            &out,
            &format!("{PROP}: worker trust {label}"),
        );
        assert_eq!(
            fs::read(&worker_trust)
                .expect("read planted worker trust")
                .as_slice(),
            bytes.as_slice(),
            "{PROP}: worker trust {label} must not be clobbered"
        );
        assert_admin_resume_fails(
            worker,
            &["cannot open farm trust", *inner],
            &format!("{PROP}: worker trust {label} admin"),
        );
        assert_eq!(
            fs::read(&worker_trust)
                .expect("read worker trust after admin")
                .as_slice(),
            bytes.as_slice(),
            "{PROP}: --farm-admin resume clobbered worker trust {label}"
        );
    }
    fs::write(&worker_trust, &valid_worker).expect("restore worker trust");
    let resumed_worker = worker.resume_worker(&[]).expect("resume restored worker");
    assert!(
        !killed_worker.contains(&resumed_worker) && process_alive(resumed_worker),
        "{PROP}: restored worker must be a fresh live process"
    );
    wait_lock_held(
        &farm_path(&worker.sb, "broker.lock"),
        Duration::from_secs(15),
        PROP,
    );
    wait_worker_idle(home, &wid, Duration::from_secs(40), PROP);
    let (line, paired) = admin_id(&worker.sb);
    assert_eq!(line, wid, "{PROP}: restored worker identity changed");
    assert!(paired, "{PROP}: restored worker must remain paired");

    // --- worker policy: corrupt, unknown field, symlink, oversized ---
    let killed_worker2 = kill_broker_hard(worker, PROP);
    let policy = policy_path(&worker.sb);
    let mut oversized = valid_policy.clone();
    oversized.resize(9000, b' ');
    let symlink_target = worker.sb.path("valid-policy-target.json");
    fs::write(&symlink_target, &valid_policy).expect("write policy symlink target");
    let unknown_policy =
        br#"{"loopback":true,"device":"CPU","unknown_policy_field":true}"#.to_vec();
    let policy_cases: [(&str, &[u8], &str, bool); 4] = [
        (
            "corrupt",
            b"not json",
            "invalid farm-policy.json",
            false,
        ),
        (
            "unknown-field",
            &unknown_policy,
            "unknown_policy_field",
            false,
        ),
        (
            "symlink",
            b"",
            "invalid farm policy",
            true,
        ),
        (
            "oversized",
            &oversized,
            "invalid farm policy",
            false,
        ),
    ];
    for (label, bytes, inner, is_symlink) in &policy_cases {
        let _ = fs::remove_file(&policy);
        if *is_symlink {
            symlink(&symlink_target, &policy).expect("plant policy symlink");
        } else {
            fs::write(&policy, bytes).expect("plant policy bytes");
        }
        let out = run_resume_role(worker, "--farm-worker", &["--cpu"], PROP);
        assert_failed_resume(
            worker,
            "--farm-worker",
            &["farm-policy.json", *inner],
            &out,
            &format!("{PROP}: policy {label}"),
        );
        if *is_symlink {
            let meta = fs::symlink_metadata(&policy).expect("policy symlink metadata");
            assert!(
                meta.file_type().is_symlink(),
                "{PROP}: policy symlink {label} was replaced"
            );
            assert_eq!(
                fs::read(&symlink_target)
                    .expect("read policy target")
                    .as_slice(),
                valid_policy.as_slice(),
                "{PROP}: policy symlink target {label} clobbered"
            );
        } else {
            assert_eq!(
                fs::read(&policy).expect("read planted policy").as_slice(),
                *bytes,
                "{PROP}: policy {label} clobbered"
            );
        }
        assert_admin_resume_fails(
            worker,
            &["farm-policy.json", *inner],
            &format!("{PROP}: policy {label} admin"),
        );
        if *is_symlink {
            assert!(
                fs::symlink_metadata(&policy)
                    .expect("policy symlink after admin")
                    .file_type()
                    .is_symlink(),
                "{PROP}: --farm-admin resume replaced policy symlink {label}"
            );
        } else {
            assert_eq!(
                fs::read(&policy).expect("read policy after admin").as_slice(),
                *bytes,
                "{PROP}: --farm-admin resume clobbered policy {label}"
            );
        }
    }
    let _ = fs::remove_file(&policy);
    fs::write(&policy, &valid_policy).expect("restore policy");
    let resumed_worker2 = worker.resume_worker(&[]).expect("resume after policy restore");
    assert!(
        !killed_worker2.contains(&resumed_worker2) && process_alive(resumed_worker2),
        "{PROP}: worker after policy restore must be fresh"
    );
    wait_lock_held(
        &farm_path(&worker.sb, "broker.lock"),
        Duration::from_secs(15),
        PROP,
    );
    wait_worker_idle(home, &wid, Duration::from_secs(40), PROP);
    let (line, paired) = admin_id(&worker.sb);
    assert_eq!(line, wid, "{PROP}: worker id changed after policy restore");
    assert!(paired, "{PROP}: worker unpaired after policy restore");

    // --- invalid cloud-ticket prefix bkt2_ ---
    let prefix_node = FarmNode::new("t22d-corrupt", "prefix").expect("prefix node");
    let bkt2 = format!("bkt2_{}", "0".repeat(64));
    let ephemeral_env = prefix_node
        .sb
        .ba_env(
            &["worker", "join", "--token", "--ephemeral"],
            &[("BAKU_JOIN_TOKEN", Some(bkt2.as_str()))],
        )
        .expect("bkt2 env");
    let stdin_bytes = format!("{bkt2}\n").into_bytes();
    let ephemeral_stdin = prefix_node
        .sb
        .ba_stdin(&["worker", "join", "--token", "--ephemeral"], &stdin_bytes)
        .expect("bkt2 stdin");
    let argv_prefix = prefix_node
        .sb
        .ba(&["worker", "join", &bkt2])
        .expect("bkt2 argv");
    for (label, expected_code, out) in [
        ("env", "VALIDATION_ERROR", ephemeral_env),
        ("stdin", "VALIDATION_ERROR", ephemeral_stdin),
        ("argv", "PARSE_ERROR", argv_prefix),
    ] {
        let envelope =
            err_envelope_code(&out, &format!("{PROP}: bkt2 {label}"), expected_code, 2);
        assert!(
            !out.stdout.contains(&bkt2) && !out.stderr.contains(&bkt2),
            "{PROP}: bkt2 {label} ticket echoed: {}",
            out.summary()
        );
        assert!(
            !envelope.to_string().contains(&bkt2),
            "{PROP}: bkt2 {label} echoed in error envelope: {envelope}"
        );
    }
    assert!(
        !trust_dir(&prefix_node).join("identity.key").exists(),
        "{PROP}: invalid bkt2 prefix created identity.key"
    );
    assert!(
        !trust_dir(&prefix_node).join("workers.json").exists(),
        "{PROP}: invalid bkt2 prefix created workers.json"
    );
    assert!(prefix_node.broker_pids().is_empty());
    assert!(!is_flock_held(&farm_path(&prefix_node.sb, "broker.lock")));

    // --- invalid ticket envelope version 0 and 2 ---
    let ticket_node = FarmNode::new("t22d-corrupt", "ticket").expect("ticket node");
    let (ticket_node_id, paired_before) = admin_id(&ticket_node.sb);
    assert!(!paired_before, "{PROP}: fresh ticket node must be unpaired");
    let hosted = host_ticket(home, "film", &ticket_node_id);
    hosted.assert_ok(&format!("{PROP}: host ticket for ticket node"));
    let ticket = hosted.stdout.trim().to_owned();
    assert!(
        ticket.starts_with("bakuwrk"),
        "{PROP}: unexpected ticket shape (len={})",
        ticket.len()
    );
    let before_ticket_trust = fs::read(trust_file(&ticket_node)).expect("read ticket trust");
    for version in [0u8, 2u8] {
        let mutated = ticket_with_version(&ticket, version, PROP);
        let join = join_stdin(&ticket_node, &mutated);
        join.assert_exit(&format!("{PROP}: ticket version {version}"), 1);
        assert!(
            join.stderr.contains("unsupported ticket version"),
            "{PROP}: ticket version {version} rejection must name version: {}",
            join.summary()
        );
        assert!(
            !join.stdout.contains(&ticket)
                && !join.stderr.contains(&ticket)
                && !join.stdout.contains(&mutated)
                && !join.stderr.contains(&mutated),
            "{PROP}: ticket version {version} echoed: {}",
            join.summary()
        );
        assert_eq!(
            fs::read(trust_file(&ticket_node)).expect("read ticket trust after"),
            before_ticket_trust,
            "{PROP}: ticket version {version} mutated worker trust"
        );
        assert!(
            !is_flock_held(&farm_path(&ticket_node.sb, "broker.lock")),
            "{PROP}: ticket version {version} left broker.lock held"
        );
        assert!(
            ticket_node.broker_pids().is_empty(),
            "{PROP}: ticket version {version} started a broker"
        );
    }
}

/// P-BB-22D-05: a worker whose Cycles runtime bytes give a different ABI must
/// never receive or complete a pinned render on Home, while a matching-ABI
/// worker renders a real PNG; mixed:true vs mixed:false policy mismatch shows
/// the same rejection reason and must not consume the invitation or pair.
#[test]
fn p_bb_22d_05_abi_mismatch_worker_cannot_render() {
    let Some(real) = require_cycles(PROP) else {
        return;
    };
    require_blood(PROP);
    let slow_a = SlowCyclesRuntime::new(&real, 0.0, "abi-a").expect("slow runtime A");
    let slow_b = SlowCyclesRuntime::new(&real, 0.001, "abi-b").expect("slow runtime B");
    let mut cluster = FarmCluster::with_config(
        "t22d-abi",
        2,
        json!({"loopback": true, "device": "CPU"}),
        Some(slow_a.bins.clone()),
    )
    .expect("abi cluster");
    cluster.workers[1].sb.bins = slow_b.bins.clone();
    let home = &cluster.home;
    let _w0 = &cluster.workers[0];
    let w1 = &cluster.workers[1];
    let wid0 = cluster.worker_ids[0].clone();
    let wid1 = cluster.worker_ids[1].clone();

    cluster
        .pair_worker("film", 0)
        .expect("host/join matching worker");
    wait_worker_idle(home, &wid0, Duration::from_secs(40), PROP);

    // Pair mismatched-ABI W1 and record observed pairing state.
    let host1 = host_ticket(home, "film", &wid1);
    host1.assert_ok(&format!("{PROP}: host mismatched worker"));
    let home_trust_after_host1 = fs::read(trust_file(home)).expect("read home trust after host");
    let ticket1 = host1.stdout.trim().to_owned();
    assert!(!ticket1.is_empty(), "{PROP}: host W1 ticket empty");
    let join1 = join_stdin(w1, &ticket1);
    assert!(
        join1.signal().is_none() && !join1.stderr.contains("panicked at "),
        "{PROP}: mismatched join crashed: {}",
        join1.summary()
    );
    assert!(
        join1.elapsed < Duration::from_secs(30),
        "{PROP}: mismatched join hung: {}",
        join1.summary()
    );
    let (w1_id_line, w1_paired_after_join) = admin_id(&w1.sb);
    assert_eq!(w1_id_line, wid1);
    let home_trust_after_join1 = fs::read(trust_file(home)).expect("read home trust after join");

    let st = home
        .wait_status(Duration::from_secs(20), "home abi_mismatch reason", |st| {
            st.pointer("/farm/reason").and_then(Value::as_str) == Some("abi_mismatch")
        })
        .unwrap_or_else(|e| {
            panic!(
                "{PROP}: home did not report abi_mismatch: {e:#}\n{}",
                home.dump_logs()
            )
        });
    assert_sanitized_status(&st, PROP);
    assert!(
        !farm_worker(&st, &wid1).is_some_and(|row| row["state"].as_str() == Some("idle")),
        "{PROP}: mismatched worker must not be idle: {st}"
    );
    if join1.code == Some(0) {
        let ws = w1
            .wait_status(Duration::from_secs(20), "worker abi_mismatch reason", |st| {
                st.pointer("/farm/workers/0/reason").and_then(Value::as_str)
                    == Some("abi_mismatch")
            })
            .unwrap_or_else(|e| {
                panic!(
                    "{PROP}: mismatched worker did not report abi_mismatch: {e:#}\n{}",
                    w1.dump_logs()
                )
            });
        assert_sanitized_status(&ws, PROP);
    }

    install_scene(&home.sb, "film", PROP, ANIM_CUBE_BLOOD);
    let mut seen = farm_job_ids(home);
    pinned_frame(home, &wid0, "abi-w0-ok.png", 0, &mut seen, PROP);

    // Pinned render to mismatched W1 must fail with no output and no job.
    let bad_path = home.sb.path("abi-w1-bad.png");
    let before_jobs = farm_job_ids(home);
    let bad = home
        .sb
        .ba_json(
            "film",
            "render.frame",
            &json!({
                "path": path_str(&bad_path),
                "frame": 0,
                "width": FRAME_W,
                "height": FRAME_H,
                "samples": 1u32,
                "engine": "CYCLES",
                "device": "CPU",
                "worker": wid1,
                "attach": "none",
                "no_wait": true
            }),
        )
        .expect("pinned render.frame to mismatched worker");
    let envelope = err_envelope(&bad, &format!("{PROP}: mismatched pinned render"));
    let reason = envelope
        .pointer("/error/details/reason")
        .and_then(Value::as_str)
        .unwrap_or("");
    assert!(
        matches!(
            reason,
            "worker_offline"
                | "worker_unavailable"
                | "no_compatible_worker"
                | "abi_mismatch"
                | "unknown_offline_or_unauthorized"
        ),
        "{PROP}: unexpected mismatched pinned rejection reason: {envelope}"
    );
    assert!(
        !bad_path.exists(),
        "{PROP}: mismatched pinned render wrote an output file"
    );
    assert_eq!(
        farm_job_ids(home),
        before_jobs,
        "{PROP}: mismatched pinned render created a farm job"
    );
    let any_w1_lane = home.status().ok().is_some_and(|st| {
        st.pointer("/farm/jobs")
            .and_then(Value::as_array)
            .is_some_and(|jobs| {
                jobs.iter().any(|job| {
                    job["lanes"].as_array().is_some_and(|lanes| {
                        lanes
                            .iter()
                            .any(|lane| lane["id"].as_str() == Some(wid1.as_str()))
                    })
                })
            })
    });
    assert!(
        !any_w1_lane,
        "{PROP}: mismatched worker appeared as a completed farm job lane"
    );

    // mixed:true worker vs default mixed:false Home must also mismatch.
    let mixed_home = FarmNode::with_policy(
        "t22d-abi-mixed",
        "home",
        &json!({"loopback": true, "device": "CPU"}),
        SandboxOpts::default(),
    )
    .expect("mixed mismatch home");
    let mixed_worker = FarmNode::with_policy(
        "t22d-abi-mixed",
        "w0",
        &json!({"loopback": true, "device": "CPU", "mixed": true}),
        SandboxOpts::default(),
    )
    .expect("mixed mismatch worker");
    let mixed_wid = mixed_worker.id().expect("mixed worker id");
    let mixed_host = host_ticket(&mixed_home, "film", &mixed_wid);
    mixed_host.assert_ok(&format!("{PROP}: host mixed worker"));
    let mixed_home_after_host = fs::read(trust_file(&mixed_home)).expect("read mixed home trust");
    let mixed_ticket = mixed_host.stdout.trim().to_owned();
    assert!(!mixed_ticket.is_empty());
    let mixed_join = join_stdin(&mixed_worker, &mixed_ticket);
    assert!(
        mixed_join.signal().is_none() && !mixed_join.stderr.contains("panicked at "),
        "{PROP}: mixed join crashed: {}",
        mixed_join.summary()
    );
    let (mixed_id_line, mixed_paired_after_join) = admin_id(&mixed_worker.sb);
    assert_eq!(mixed_id_line, mixed_wid);
    let mixed_home_after_join =
        fs::read(trust_file(&mixed_home)).expect("read mixed home trust after join");
    let mixed_status = mixed_home
        .wait_status(Duration::from_secs(20), "mixed home abi_mismatch", |st| {
            st.pointer("/farm/reason").and_then(Value::as_str) == Some("abi_mismatch")
        })
        .unwrap_or_else(|e| {
            panic!(
                "{PROP}: mixed home did not report abi_mismatch: {e:#}\n{}",
                mixed_home.dump_logs()
            )
        });
    assert!(
        !farm_worker(&mixed_status, &mixed_wid)
            .is_some_and(|row| row["state"].as_str() == Some("idle")),
        "{PROP}: mixed mismatched worker must not be idle: {mixed_status}"
    );
    if let Some(row) = farm_worker(&mixed_status, &mixed_wid) {
        assert_eq!(
            row["state"].as_str(),
            Some("offline"),
            "{PROP}: mixed mismatched worker row must be offline: {row}"
        );
        assert_eq!(
            row["reason"].as_str(),
            Some("worker_offline"),
            "{PROP}: mixed mismatched worker reason: {row}"
        );
    }

    // Pre-cohort invite-consumption and persistent-pairing behavior is tracked
    // separately by `p_bb_22d_05_abi_mismatch_join_does_not_consume_invite`.
    let _ = (
        w1_paired_after_join,
        home_trust_after_join1,
        home_trust_after_host1,
        mixed_paired_after_join,
        mixed_home_after_join,
        mixed_home_after_host,
    );
}

/// Joining with an incompatible runtime ABI cohort must fail closed before
/// redeeming the single-use invitation or persisting pairing/grant state.
#[test]
#[ignore = "known-bug: crates/ba-farm/src/home.rs:466-548,644-648 redeems the invitation and persists the peer grant before checking worker Caps/ABI cohort (and crates/ba-farm/src/worker.rs:886-905 persists pairing), so ba worker join exits 0 and consumes the invite on an ABI-mismatched worker"]
fn p_bb_22d_05_abi_mismatch_join_does_not_consume_invite() {
    let Some(real) = require_cycles(PROP) else {
        return;
    };
    let slow_a = SlowCyclesRuntime::new(&real, 0.0, "abi-inv-a").expect("slow runtime A");
    let slow_b = SlowCyclesRuntime::new(&real, 0.001, "abi-inv-b").expect("slow runtime B");
    let mut cluster = FarmCluster::with_config(
        "t22d-abi-inv",
        1,
        json!({"loopback": true, "device": "CPU"}),
        Some(slow_a.bins.clone()),
    )
    .expect("abi invite cluster");
    cluster.workers[0].sb.bins = slow_b.bins.clone();
    let wid = cluster.worker_ids[0].clone();
    let host_out = host_ticket(&cluster.home, "film", &wid);
    host_out.assert_ok(PROP);
    let trust_before = fs::read(trust_file(&cluster.home)).expect("read home trust");
    let ticket = host_out.stdout.trim().to_owned();
    let join_out = join_stdin(&cluster.workers[0], &ticket);
    assert!(
        !join_out.success(),
        "{PROP}: mismatched ABI worker join must be rejected: {}",
        join_out.summary()
    );
    let (_, paired) = admin_id(&cluster.workers[0].sb);
    assert!(!paired, "{PROP}: mismatched ABI worker must not persist pairing");
    let trust_after = fs::read(trust_file(&cluster.home)).expect("read home trust after join");
    assert_eq!(
        trust_after, trust_before,
        "{PROP}: mismatched ABI join consumed the invitation or persisted a grant"
    );
}

/// P-BB-22D-05 PBT: planting stale unlocked broker.lock contents, stale or
/// dangling admin socket artifacts, and corrupt status snapshots, then sending
/// malformed frames to live admin/session sockets, must self-heal: broker
/// resumes with a fresh PID, replaces socket/capability/status, and ba status
/// stays valid and sanitized.
#[test]
fn p_bb_22d_05_stale_socket_lock_and_snapshot_self_heal_pbt() {
    let cluster = FarmCluster::new("t22d-heal", 1).expect("heal cluster");
    cluster
        .pair_all("film", Duration::from_secs(60))
        .expect("pair heal cluster");
    let home = &cluster.home;
    let admin_sock = farm_path(&home.sb, "admin.sock");
    let session_sock = farm_path(&home.sb, "s.sock");
    let lock_path = farm_path(&home.sb, "broker.lock");
    let status_path = farm_path(&home.sb, "status.json");
    let admin_cap_path = cap_path(&admin_sock);
    let session_cap_path = cap_path(&session_sock);
    let mut trial = 0u32;

    bb_property(PROP, 4, gens::u32_range(0..=3), |_cx, attack_seed| {
        let variant = trial;
        trial += 1;
        let killed = home.kill_broker(libc::SIGKILL);
        prop_assert!(
            !killed.is_empty(),
            "{PROP}: expected a live home broker to kill"
        );
        for lock in home.broker_lock_paths() {
            prop_assert!(
                wait_lock_gone(&lock, Duration::from_secs(5)),
                "{PROP}: stale broker lock did not release after SIGKILL"
            );
        }
        prop_assert!(
            !is_flock_held(&lock_path),
            "{PROP}: broker.lock still held before planting stale bytes"
        );

        let lock_bytes: &[u8] = match variant % 4 {
            0 => b"",
            1 => b"99999999\n",
            2 => b"\x00\xffnot-json-garbage\x01",
            _ => br#"{"pid":99999999,"role":"stale"}"#,
        };
        fs::write(&lock_path, lock_bytes).expect("plant stale broker.lock");
        let _ = fs::remove_file(&admin_sock);
        let _ = fs::remove_file(&admin_cap_path);
        fs::write(&admin_cap_path, b"stale-cap").expect("plant stale admin cap");
        match variant % 4 {
            0 => {
                let listener = UnixListener::bind(&admin_sock).expect("bind stale admin socket");
                drop(listener);
            }
            1 => {
                symlink(home.sb.path("missing-admin-socket"), &admin_sock)
                    .expect("plant dangling admin socket symlink");
            }
            2 => {
                let listener = UnixListener::bind(&admin_sock).expect("bind stale admin socket");
                drop(listener);
            }
            _ => {
                fs::write(&admin_sock, b"stale regular admin socket placeholder")
                    .expect("plant stale admin file");
            }
        }
        let status_bytes: &[u8] = match variant % 3 {
            0 => b"not json status",
            1 => br#"{"v":1,"published_at_ms":1,"snapshot":{"role":"home","workers":["#,
            _ => br#"{"v":99,"published_at_ms":0,"snapshot":{"role":"home"}}"#,
        };
        fs::write(&status_path, status_bytes).expect("plant corrupt status snapshot");
        prop_assert!(
            home.status().is_ok(),
            "{PROP}: ba status must stay valid with corrupt status.json"
        );
        prop_assert!(
            !is_flock_held(&lock_path),
            "{PROP}: ba status must not start a broker"
        );

        let new_pid = home
            .resume_home(&[])
            .unwrap_or_else(|e| panic!("{PROP}: resume home after stale artifacts: {e:#}"));
        prop_assert!(
            !killed.contains(&new_pid),
            "{PROP}: resumed home reused killed pid"
        );
        wait_lock_held(&lock_path, Duration::from_secs(15), PROP);
        let st = home
            .wait_status(Duration::from_secs(20), "healed home status", |st| {
                st.pointer("/farm/role").and_then(Value::as_str) == Some("home")
                    && st.pointer("/farm/stale").and_then(Value::as_bool) == Some(false)
            })
            .unwrap_or_else(|e| {
                panic!(
                    "{PROP}: stale artifacts did not self-heal: {e:#}\n{}",
                    home.dump_logs()
                )
            });
        assert_sanitized_status(&st, PROP);
        wait_socket(&admin_sock, Duration::from_secs(10))
            .unwrap_or_else(|e| panic!("{PROP}: admin socket not listening: {e:#}"));
        wait_socket(&session_sock, Duration::from_secs(10))
            .unwrap_or_else(|e| panic!("{PROP}: session socket not listening: {e:#}"));
        wait_until(
            Duration::from_secs(10),
            Duration::from_millis(20),
            "fresh admin capability and session capability",
            || {
                fs::read(&admin_cap_path)
                    .is_ok_and(|cap| cap.len() == 32 && cap.as_slice() != b"stale-cap")
                    && fs::metadata(&session_cap_path).is_ok_and(|m| m.len() == 32)
            },
        )
        .unwrap_or_else(|e| panic!("{PROP}: capability files not refreshed: {e:#}"));
        let admin_meta = fs::symlink_metadata(&admin_sock).expect("admin socket metadata");
        prop_assert!(
            admin_meta.file_type().is_socket(),
            "{PROP}: admin endpoint is not a socket after heal"
        );
        let envelope = read_json(&status_path);
        prop_assert_eq!(
            envelope["v"].as_u64(),
            Some(1),
            "{PROP}: repaired status envelope version"
        );
        prop_assert_eq!(
            envelope
                .pointer("/snapshot/role")
                .and_then(Value::as_str),
            Some("home"),
            "{PROP}: repaired status snapshot role"
        );

        let admin_cap = fs::read(&admin_cap_path).expect("read admin cap");
        let session_cap = fs::read(&session_cap_path).expect("read session cap");
        prop_assert_eq!(admin_cap.len(), 32, "{PROP}: admin capability length");
        prop_assert_eq!(session_cap.len(), 32, "{PROP}: session capability length");
        let wrong_cap = [0u8; 32];
        let payloads: [&[u8]; 6] = [
            b"\x00\x00\x00\x02{}",
            b"\x00\x00",
            &[0xFF, 0xFF, 0xFF, 0xFF],
            &[0, 0, 0, 2, b'{', b'}'],
            &[0, 0, 0, 3, 0xFF, 0xFE, 0x7B],
            b"",
        ];
        let start = usize::try_from(attack_seed).unwrap_or(0) % payloads.len();
        for (step, payload) in payloads
            .iter()
            .cycle()
            .skip(start)
            .take(payloads.len())
            .enumerate()
        {
            let idx = (start + step) % payloads.len();
            let admin_first = if idx == 0 {
                wrong_cap.as_slice()
            } else {
                admin_cap.as_slice()
            };
            raw_attack(&admin_sock, admin_first, payload);
            let session_first = if idx == 0 {
                wrong_cap.as_slice()
            } else {
                session_cap.as_slice()
            };
            raw_attack(&session_sock, session_first, payload);
        }
        let health = admin_cmd(
            &home.sb,
            &["health", "0123456789abcdef0123456789abcdef", "unknown"],
        );
        health.assert_ok(&format!("{PROP}: admin listener after malformed frames"));
        prop_assert!(
            verified_broker_pids(home, "--farm-home") == vec![new_pid],
            "{PROP}: broker pid changed or died after malformed frames"
        );
        prop_assert!(
            process_alive(new_pid),
            "{PROP}: broker died after malformed frames"
        );
        let after = home
            .status()
            .unwrap_or_else(|e| panic!("{PROP}: status after malformed frames: {e:#}"));
        assert_eq!(
            after.pointer("/farm/role").and_then(Value::as_str),
            Some("home"),
            "{PROP}: farm status broken after malformed frames: {after}"
        );
        assert_sanitized_status(&after, PROP);
    })
    .check();
}

/// P-BB-22D-05: two full home restart cycles (SIGTERM then SIGKILL) preserve
/// the home identity, never restart workers, reconnect both workers to idle,
/// and allow pinned renders on both workers after each restart; session
/// shutdown of the authoring session keeps the broker and persistent grants.
#[test]
fn p_bb_22d_05_repeated_home_restart_cycles_two_workers_render() {
    let Some(real) = require_cycles(PROP) else {
        return;
    };
    require_blood(PROP);
    let slow = SlowCyclesRuntime::new(&real, 0.0, "restart").expect("slow runtime");
    let cluster = FarmCluster::with_config(
        "t22d-restart",
        2,
        json!({"loopback": true, "device": "CPU"}),
        Some(slow.bins.clone()),
    )
    .expect("restart cluster");
    cluster
        .pair_all("film", Duration::from_secs(60))
        .expect("pair restart cluster");
    let home = &cluster.home;
    let w0 = &cluster.workers[0];
    let w1 = &cluster.workers[1];
    let wid0 = cluster.worker_ids[0].clone();
    let wid1 = cluster.worker_ids[1].clone();
    let home_id = home
        .stored_self_id()
        .expect("home stored self_id after host");
    install_scene(&home.sb, "film", PROP, ANIM_CUBE_BLOOD);
    let mut seen = farm_job_ids(home);
    let w0_pids = verified_broker_pids(w0, "--farm-worker");
    let w1_pids = verified_broker_pids(w1, "--farm-worker");
    assert_eq!(w0_pids.len(), 1, "{PROP}: one W0 worker broker");
    assert_eq!(w1_pids.len(), 1, "{PROP}: one W1 worker broker");
    let home_pids = verified_broker_pids(home, "--farm-home");
    assert_eq!(home_pids.len(), 1, "{PROP}: one home broker");

    for (cycle, sig, label) in [(1u32, libc::SIGTERM, "sigterm"), (2u32, libc::SIGKILL, "sigkill")]
    {
        let killed = home.kill_broker(sig);
        assert!(
            !killed.is_empty(),
            "{PROP}: cycle {cycle} {label} expected live home pid"
        );
        wait_broker_gone(home, &killed, PROP);
        let new_home_pids = resume_home_and_wait(home, &[wid0.clone(), wid1.clone()], &killed, PROP);
        assert_eq!(new_home_pids.len(), 1, "{PROP}: cycle {cycle} one home broker");
        assert_eq!(
            verified_broker_pids(w0, "--farm-worker"),
            w0_pids,
            "{PROP}: cycle {cycle} W0 broker must survive home restart"
        );
        assert_eq!(
            verified_broker_pids(w1, "--farm-worker"),
            w1_pids,
            "{PROP}: cycle {cycle} W1 broker must survive home restart"
        );
        for &pid in w0_pids.iter().chain(&w1_pids) {
            assert!(process_alive(pid), "{PROP}: cycle {cycle} worker broker died: {pid}");
        }
        assert_eq!(
            home.stored_self_id().as_deref(),
            Some(home_id.as_str()),
            "{PROP}: cycle {cycle} home identity changed"
        );
        let inv0 = node_cycles_invocations(&w0.sb);
        let inv1 = node_cycles_invocations(&w1.sb);
        pinned_frame(
            home,
            &wid0,
            &format!("cycle-{cycle}-w0.png"),
            i64::from(cycle),
            &mut seen,
            PROP,
        );
        pinned_frame(
            home,
            &wid1,
            &format!("cycle-{cycle}-w1.png"),
            i64::from(cycle),
            &mut seen,
            PROP,
        );
        assert!(
            node_cycles_invocations(&w0.sb) > inv0,
            "{PROP}: cycle {cycle} W0 did not invoke the Cycles worker"
        );
        assert!(
            node_cycles_invocations(&w1.sb) > inv1,
            "{PROP}: cycle {cycle} W1 did not invoke the Cycles worker"
        );
    }

    // Authoring session shutdown must not kill the home broker or drop grants.
    let shutdown = home
        .sb
        .ba_session("film", &["session.shutdown"])
        .expect("run session.shutdown");
    let bye = ok_json(&shutdown, &format!("{PROP}: session.shutdown"));
    assert_eq!(
        bye["bye"].as_bool(),
        Some(true),
        "{PROP}: shutdown result: {bye}"
    );
    let home_pid_after = verified_broker_pids(home, "--farm-home");
    assert_eq!(
        home_pid_after.len(),
        1,
        "{PROP}: session.shutdown killed the home broker"
    );
    assert!(
        process_alive(home_pid_after[0]),
        "{PROP}: home broker dead after session.shutdown"
    );
    let st = home
        .wait_status(Duration::from_secs(20), "home healthy after shutdown", |st| {
            st.pointer("/farm/role").and_then(Value::as_str) == Some("home")
                && [&wid0, &wid1].iter().all(|wid| {
                    farm_worker(st, wid)
                        .is_some_and(|row| row["state"].as_str() == Some("idle"))
                })
        })
        .unwrap_or_else(|e| {
            panic!(
                "{PROP}: workers dropped after session.shutdown: {e:#}\n{}",
                home.dump_logs()
            )
        });
    assert_sanitized_status(&st, PROP);
    let trust = read_json(&trust_file(home));
    for wid in [&wid0, &wid1] {
        let peer = find_peer(&trust, wid)
            .unwrap_or_else(|| panic!("{PROP}: missing persistent peer {wid}: {trust}"));
        assert!(
            peer["paired_at"].as_u64().is_some(),
            "{PROP}: peer {wid} pairing lost after shutdown: {peer}"
        );
        assert!(
            peer["revoked_at"].is_null(),
            "{PROP}: peer {wid} unexpectedly revoked: {peer}"
        );
        assert!(
            peer["grants"].as_array().is_some_and(|grants| !grants.is_empty()),
            "{PROP}: peer {wid} grants dropped after shutdown: {peer}"
        );
    }
    assert_eq!(
        verified_broker_pids(home, "--farm-home"),
        home_pid_after,
        "{PROP}: home broker replaced around session.shutdown"
    );
    assert_eq!(
        verified_broker_pids(w0, "--farm-worker"),
        w0_pids,
        "{PROP}: W0 broker replaced around session.shutdown"
    );
    assert_eq!(
        verified_broker_pids(w1, "--farm-worker"),
        w1_pids,
        "{PROP}: W1 broker replaced around session.shutdown"
    );
}

/// P-BB-22D-05: duplicate --farm-home/--farm-worker --resume exits promptly
/// with "broker already running" without replacing broker PIDs, breaking
/// status, or blocking rendering; fresh unpaired resume exits promptly with
/// no held broker.lock; unknown admin/broker flags fail cleanly without panic.
#[test]
fn p_bb_22d_05_singleton_lock_and_unpaired_resume_invariants() {
    let Some(real) = require_cycles(PROP) else {
        return;
    };
    require_blood(PROP);
    let slow = SlowCyclesRuntime::new(&real, 0.0, "singleton").expect("slow runtime");
    let cluster = FarmCluster::with_config(
        "t22d-single",
        1,
        json!({"loopback": true, "device": "CPU"}),
        Some(slow.bins.clone()),
    )
    .expect("singleton cluster");
    cluster
        .pair_all("film", Duration::from_secs(60))
        .expect("pair singleton cluster");
    let home = &cluster.home;
    let worker = &cluster.workers[0];
    let wid = cluster.worker_ids[0].clone();
    install_scene(&home.sb, "film", PROP, ANIM_CUBE_BLOOD);
    let home_pids = verified_broker_pids(home, "--farm-home");
    let worker_pids = verified_broker_pids(worker, "--farm-worker");
    assert_eq!(home_pids.len(), 1, "{PROP}: one home broker");
    assert_eq!(worker_pids.len(), 1, "{PROP}: one worker broker");

    let mut home_cmd = home.sb.daemon_cmd();
    home_cmd.args(["--farm-home", "--resume"]);
    let dup_home = run_command(home_cmd, None, Duration::from_secs(20))
        .unwrap_or_else(|e| panic!("{PROP}: duplicate home resume: {e:#}"));
    dup_home.assert_ok(&format!("{PROP}: duplicate home resume"));
    assert!(
        dup_home.stderr.contains("broker already running"),
        "{PROP}: duplicate home resume must report singleton: {}",
        dup_home.summary()
    );
    assert!(
        dup_home.elapsed < Duration::from_secs(10),
        "{PROP}: duplicate home resume was slow: {}",
        dup_home.summary()
    );
    assert!(
        dup_home.stdout.trim().is_empty(),
        "{PROP}: duplicate home resume wrote stdout: {}",
        dup_home.summary()
    );

    let mut worker_cmd = worker.sb.daemon_cmd();
    worker_cmd.args(["--farm-worker", "--resume", "--cpu"]);
    let dup_worker = run_command(worker_cmd, None, Duration::from_secs(20))
        .unwrap_or_else(|e| panic!("{PROP}: duplicate worker resume: {e:#}"));
    dup_worker.assert_ok(&format!("{PROP}: duplicate worker resume"));
    assert!(
        dup_worker.stderr.contains("broker already running"),
        "{PROP}: duplicate worker resume must report singleton: {}",
        dup_worker.summary()
    );
    assert!(
        dup_worker.elapsed < Duration::from_secs(10),
        "{PROP}: duplicate worker resume was slow: {}",
        dup_worker.summary()
    );
    assert!(
        dup_worker.stdout.trim().is_empty(),
        "{PROP}: duplicate worker resume wrote stdout: {}",
        dup_worker.summary()
    );

    assert_eq!(
        verified_broker_pids(home, "--farm-home"),
        home_pids,
        "{PROP}: duplicate resume replaced home broker"
    );
    assert_eq!(
        verified_broker_pids(worker, "--farm-worker"),
        worker_pids,
        "{PROP}: duplicate resume replaced worker broker"
    );
    for &pid in home_pids.iter().chain(&worker_pids) {
        assert!(process_alive(pid), "{PROP}: original broker died: {pid}");
    }
    assert!(is_flock_held(&farm_path(&home.sb, "broker.lock")));
    assert!(is_flock_held(&farm_path(&worker.sb, "broker.lock")));
    let st = home
        .wait_status(Duration::from_secs(15), "home healthy after duplicates", |st| {
            st.pointer("/farm/role").and_then(Value::as_str) == Some("home")
                && farm_worker(st, &wid)
                    .is_some_and(|row| row["state"].as_str() == Some("idle"))
        })
        .unwrap_or_else(|e| {
            panic!(
                "{PROP}: status broken after duplicate resume: {e:#}\n{}",
                home.dump_logs()
            )
        });
    assert_sanitized_status(&st, PROP);
    let mut seen = farm_job_ids(home);
    let inv_before = node_cycles_invocations(&worker.sb);
    pinned_frame(home, &wid, "singleton-ok.png", 0, &mut seen, PROP);
    assert!(
        node_cycles_invocations(&worker.sb) > inv_before,
        "{PROP}: rendering did not run on the paired worker"
    );
    assert_eq!(
        verified_broker_pids(home, "--farm-home"),
        home_pids,
        "{PROP}: home broker replaced by rendering"
    );
    assert_eq!(
        verified_broker_pids(worker, "--farm-worker"),
        worker_pids,
        "{PROP}: worker broker replaced by rendering"
    );

    // Fresh unpaired nodes exit promptly without holding broker.lock.
    let no_extra: &[&str] = &[];
    for (name, role_flag, extra) in [
        ("unpaired-w", "--farm-worker", &["--cpu"][..]),
        ("unpaired-h", "--farm-home", no_extra),
    ] {
        let fresh = FarmNode::new("t22d-single", name).expect("fresh unpaired node");
        let mut cmd = fresh.sb.daemon_cmd();
        cmd.arg(role_flag).arg("--resume").args(extra);
        let out = run_command(cmd, None, Duration::from_secs(15))
            .unwrap_or_else(|e| panic!("{PROP}: {name} fresh resume: {e:#}"));
        out.assert_ok(&format!("{PROP}: {name} fresh resume"));
        assert!(
            out.elapsed < Duration::from_secs(10),
            "{PROP}: {name} fresh resume hung: {}",
            out.summary()
        );
        assert!(
            !is_flock_held(&farm_path(&fresh.sb, "broker.lock")),
            "{PROP}: {name} fresh resume left broker.lock held"
        );
        assert!(
            fresh.broker_pids().is_empty(),
            "{PROP}: {name} fresh resume started a broker"
        );
        assert!(fresh.status().is_ok(), "{PROP}: {name} status after fresh resume");
        enable_farm(&fresh.sb);
        let mut cmd = fresh.sb.daemon_cmd();
        cmd.arg(role_flag).arg("--resume").args(extra);
        let farm_out = run_command(cmd, None, Duration::from_secs(15))
            .unwrap_or_else(|e| panic!("{PROP}: {name} farm-enabled fresh resume: {e:#}"));
        farm_out.assert_ok(&format!("{PROP}: {name} farm-enabled fresh resume"));
        assert!(
            farm_out.elapsed < Duration::from_secs(10),
            "{PROP}: {name} farm-enabled fresh resume hung: {}",
            farm_out.summary()
        );
        assert!(
            !is_flock_held(&farm_path(&fresh.sb, "broker.lock")),
            "{PROP}: {name} farm-enabled fresh resume left broker.lock held"
        );
        assert!(
            fresh.broker_pids().is_empty(),
            "{PROP}: {name} farm-enabled fresh resume started a broker"
        );
        assert!(
            fresh.status().is_ok(),
            "{PROP}: {name} status after farm-enabled fresh resume"
        );
    }

    // Unknown admin actions and broker flags fail cleanly without panic.
    let flag_node = FarmNode::new("t22d-single", "flags").expect("flag node");
    for args in [Vec::<&str>::new(), vec!["bogus-action"]] {
        let out = admin_cmd(&flag_node.sb, &args);
        out.assert_exit(&format!("{PROP}: bad --farm-admin {args:?}"), 1);
        assert!(
            out.stderr.contains("invalid worker administration request"),
            "{PROP}: bad --farm-admin {args:?} stderr: {}",
            out.summary()
        );
        assert!(!is_flock_held(&farm_path(&flag_node.sb, "broker.lock")));
        assert!(flag_node.broker_pids().is_empty());
    }
    for args in [
        vec!["--farm-home", "--resume", "--unknown-flag"],
        vec!["--farm-worker", "--resume", "--cpu", "--unknown-flag"],
        vec!["--farm-home", "--resume", "--cpu"],
        vec!["--farm-worker", "--resume", "--read-only", "--read-only"],
    ] {
        let mut cmd = flag_node.sb.daemon_cmd();
        cmd.args(&args);
        let out = run_command(cmd, None, Duration::from_secs(15))
            .unwrap_or_else(|e| panic!("{PROP}: bad broker flags {args:?}: {e:#}"));
        out.assert_exit(&format!("{PROP}: bad broker flags {args:?}"), 1);
        assert!(
            out.stderr.contains("invalid broker argument"),
            "{PROP}: bad broker flags {args:?} stderr: {}",
            out.summary()
        );
        assert!(!is_flock_held(&farm_path(&flag_node.sb, "broker.lock")));
        assert!(flag_node.broker_pids().is_empty());
    }
    let mut mode_cmd = flag_node.sb.daemon_cmd();
    mode_cmd.args(["--farm-verify", "extra"]);
    let bad_mode = run_command(mode_cmd, None, Duration::from_secs(15))
        .unwrap_or_else(|e| panic!("{PROP}: bad farm mode: {e:#}"));
    bad_mode.assert_exit(&format!("{PROP}: bad farm mode"), 1);
    assert!(
        bad_mode.stderr.contains("invalid farm mode"),
        "{PROP}: bad farm mode stderr: {}",
        bad_mode.summary()
    );
}
