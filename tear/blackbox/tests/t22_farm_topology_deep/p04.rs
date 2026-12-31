//! T22 deep: ephemeral disposable cloud-worker lifecycle (join, single-shot
//! cloud render, session-rotation expiry, lifetime expiry, parent death,
//! resume no-op, toolchain environment forwarding and secret stripping).
use crate::farm_deep_common::*;
use ba_tear_bb::locks::{is_flock_held, send_signal, wait_lock_gone};
use ba_tear_bb::oracles::read_image;
use ba_tear_bb::{
    FarmNode, Sandbox, SandboxOpts, assert_no_legacy_ba_code, require_blood, require_cycles,
    run_command, wait_file_nonempty,
    wait_path_gone,
};
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::fs;
use std::os::unix::fs::PermissionsExt;
use std::os::unix::process::ExitStatusExt;
use std::path::{Path, PathBuf};
use std::time::Duration;

fn tree_entries(root: &Path) -> Vec<String> {
    let mut out = Vec::new();
    let mut stack = vec![root.to_path_buf()];
    while let Some(dir) = stack.pop() {
        let Ok(entries) = fs::read_dir(&dir) else {
            continue;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            let rel = path
                .strip_prefix(root)
                .unwrap_or(&path)
                .to_string_lossy()
                .into_owned();
            if entry.file_type().is_ok_and(|ft| ft.is_dir()) {
                stack.push(path);
            }
            out.push(rel);
        }
    }
    out.sort();
    out
}

fn path_eq(a: &Path, b: &Path) -> bool {
    let ca = fs::canonicalize(a).unwrap_or_else(|_| a.to_path_buf());
    let cb = fs::canonicalize(b).unwrap_or_else(|_| b.to_path_buf());
    ca == cb
}

fn wait_state(
    home: &FarmNode,
    invite_id: &str,
    want: &str,
    timeout: Duration,
    prop: &str,
) -> String {
    wait_invite_state(home, invite_id, timeout, prop, |state| state == want)
}

fn is_idle_cloud(row: &Value) -> bool {
    row.get("role").and_then(Value::as_str) == Some("cloud")
        && row.get("state").and_then(Value::as_str) == Some("idle")
}

fn wait_cloud_worker_idle(home: &FarmNode, prop: &str) -> String {
    let status = home
        .wait_status(Duration::from_secs(60), "ephemeral cloud worker idle", |st| {
            st.pointer("/farm/workers")
                .and_then(Value::as_array)
                .is_some_and(|rows| rows.iter().any(is_idle_cloud))
        })
        .unwrap_or_else(|e| panic!("{prop}: cloud worker idle: {e:#}\n{}", home.dump_logs()));
    let rows = status
        .pointer("/farm/workers")
        .and_then(Value::as_array)
        .unwrap_or_else(|| panic!("{prop}: missing worker roster: {status}"));
    let idx = rows
        .iter()
        .position(is_idle_cloud)
        .unwrap_or_else(|| panic!("{prop}: missing idle cloud worker row: {status}"));
    let row = &rows[idx];
    let id = row
        .get("id")
        .and_then(Value::as_str)
        .unwrap_or_else(|| panic!("{prop}: cloud worker row without id: {row}"));
    assert!(
        is_lower_hex(id, 64),
        "{prop}: cloud worker id must be 64 lowercase hex: {row}"
    );
    id.to_owned()
}

fn start_home_session(home: &FarmNode, session: &str, prop: &str) {
    let out = home
        .sb
        .ba_session(session, &["daemon", "start"])
        .unwrap_or_else(|e| panic!("{prop}: daemon start: {e:#}"));
    out.assert_ok(prop);
    let status = out
        .result()
        .unwrap_or_else(|e| panic!("{prop}: daemon start result: {e:#}\n{}", out.summary()));
    assert_eq!(
        status["running"],
        json!(true),
        "{prop}: session did not start: {status}"
    );
}

fn assert_ephemeral_clean(worker: &FarmNode, config_before: &[String], prop: &str) {
    assert_ephemeral_clean_inner(worker, config_before, false, prop);
}

fn assert_ephemeral_clean_inner(
    worker: &FarmNode,
    config_before: &[String],
    allow_remote_run_cache: bool,
    prop: &str,
) {
    assert_eq!(
        tree_entries(&worker.sb.config_home),
        config_before,
        "{prop}: ephemeral worker mutated its config tree"
    );
    let trust = trust_dir(worker);
    for legacy in ["identity.key", "workers.json"] {
        assert!(
            !trust.join(legacy).exists(),
            "{prop}: ephemeral worker persisted {legacy}"
        );
    }
    assert_no_login_service(&worker.sb, prop);
    if !allow_remote_run_cache {
        let state_entries = tree_entries(&worker.sb.state_dir);
        assert!(
            state_entries.iter().all(|entry| entry == "farm"),
            "{prop}: unexpected state entries after ephemeral exit: {state_entries:?}"
        );
        let state_files = walk_regular_files(&worker.sb.state_dir);
        assert!(
            state_files.is_empty(),
            "{prop}: ephemeral worker left state files: {state_files:?}"
        );
    } else {
        // Known bug tracked by `p_bb_22d_04_ephemeral_remote_run_leaves_zero_state`:
        // `remote-run-runtime` and `remote-run-out` are placed under `state_dir`
        // instead of the disposable `cloud-*` tempdir; still assert no `cloud-*`
        // cache or trust/identity files remain.
        let state_entries = tree_entries(&worker.sb.state_dir);
        assert!(
            state_entries.iter().all(|entry| {
                entry == "farm"
                    || entry == "farm/remote-run-out"
                    || entry.starts_with("farm/remote-run-out/")
                    || entry == "farm/remote-run-runtime"
                    || entry.starts_with("farm/remote-run-runtime/")
            }),
            "{prop}: unexpected non-remote-run state entries after ephemeral exit: {state_entries:?}"
        );
    }
    let tmp_entries = tree_entries(&worker.sb.tmp_dir);
    if !allow_remote_run_cache {
        assert!(
            tmp_entries.is_empty(),
            "{prop}: ephemeral worker left temp entries: {tmp_entries:?}"
        );
    } else {
        assert!(
            tmp_entries.iter().all(|entry| {
                entry.starts_with("ba-remote-run-") || entry.starts_with("blood-publish-")
            }),
            "{prop}: ephemeral worker left unexpected temp entries: {tmp_entries:?}"
        );
    }
    for lock in [
        "farm/broker.lock",
        "farm/worker-broker.lock",
        "farm/home-broker.lock",
    ] {
        let path = worker.sb.runtime_dir.join(lock);
        assert!(
            !is_flock_held(&path),
            "{prop}: ephemeral worker lock {} still held",
            path.display()
        );
    }
    let sockets: Vec<PathBuf> = tree_entries(&worker.sb.runtime_dir)
        .into_iter()
        .filter(|entry| entry.ends_with(".sock"))
        .map(|entry| worker.sb.runtime_dir.join(entry))
        .collect();
    assert!(
        sockets.is_empty(),
        "{prop}: ephemeral worker left sockets: {sockets:?}"
    );
}

fn assert_resume_noop(worker: &FarmNode, config_before: &[String], prop: &str) {
    let mut cmd = worker.sb.daemon_cmd();
    cmd.args(["--farm-worker", "--resume"]);
    let out = run_command(cmd, None, Duration::from_secs(20))
        .unwrap_or_else(|e| panic!("{prop}: run --farm-worker --resume: {e:#}"));
    out.assert_exit(prop, 0);
    out.assert_no_legacy_error_codes(prop);
    assert!(
        !out.stderr.contains("panicked at "),
        "{prop}: resume panicked: {}",
        out.summary()
    );
    assert_ephemeral_clean(worker, config_before, prop);
    assert_no_sandbox_procs(&worker.sb, Duration::from_secs(10), prop);
}

fn expect_ephemeral_exit(eph: &mut ChildGuard, timeout: Duration, prop: &str) -> String {
    let status = match eph.wait_exit(timeout) {
        Ok(status) => status,
        Err(e) => panic!(
            "{prop}: ephemeral worker did not exit: {e:#}\nstderr:\n{}",
            eph.stderr_text()
        ),
    };
    assert!(
        !status.success(),
        "{prop}: ephemeral worker must exit nonzero, got {status}"
    );
    assert_eq!(status.code(), Some(1), "{prop}: ephemeral CLI exit code");
    assert_eq!(status.signal(), None, "{prop}: ephemeral CLI died to a signal");
    let stderr = eph.stderr_text();
    assert!(
        stderr.contains("cloud worker failed"),
        "{prop}: missing cloud worker diagnostic: {stderr}"
    );
    assert!(!stderr.contains("panicked at "), "{prop}: panicked: {stderr}");
    assert_no_legacy_ba_code(prop, &stderr);
    stderr
}

fn wait_home_broker_stopped(home: &FarmNode, no_procs: bool, prop: &str) {
    assert!(
        wait_lock_gone(
            &farm_path(&home.sb, "broker.lock"),
            Duration::from_secs(15)
        ),
        "{prop}: home broker lock still held"
    );
    wait_path_gone(&farm_path(&home.sb, "admin.sock"), Duration::from_secs(10))
        .unwrap_or_else(|e| panic!("{prop}: home admin socket not withdrawn: {e:#}"));
    if no_procs {
        assert_no_sandbox_procs(&home.sb, Duration::from_secs(10), prop);
    }
}

fn stop_home(home: &FarmNode, prop: &str) {
    home.sb.stop_all();
    assert!(
        wait_lock_gone(
            &farm_path(&home.sb, "broker.lock"),
            Duration::from_secs(15)
        ),
        "{prop}: home broker lock still held after stop"
    );
    assert_no_sandbox_procs(&home.sb, Duration::from_secs(10), prop);
}

fn check_frame(path: &Path, prop: &str) {
    let stats = read_image(path)
        .unwrap_or_else(|e| panic!("{prop}: {} is not a valid PNG: {e:#}", path.display()));
    assert_eq!(
        (stats.width, stats.height),
        (64, 36),
        "{prop}: {} dimensions",
        path.display()
    );
    assert!(stats.mean_luma > 0.0, "{prop}: {} is blank", path.display());
    assert!(
        stats.non_black_frac > 0.0,
        "{prop}: {} is all black",
        path.display()
    );
}

fn assert_pids_no_secret(sb: &Sandbox, needles: &[&str], prop: &str) {
    for pid in sandbox_pids(sb) {
        let cmd = pid_command(pid);
        for needle in needles {
            assert!(
                needle.is_empty() || !cmd.contains(needle),
                "{prop}: process {pid} argv leaked a secret: {cmd}"
            );
        }
    }
}

const SECRET_SENTINEL: &str = "p04-secret-sentinel";
const SECRET_KEY: &str = "sentinel-secret-999";
const SECRET_TOKEN: &str = "sentinel-tok-888";

fn write_blood_wrapper(worker: &FarmNode, real_blood: &Path) -> (PathBuf, PathBuf) {
    let wrapper = worker.sb.root.join("blood-wrapper.sh");
    let marker = worker.sb.root.join("blood-env-marker.txt");
    let real_q = real_blood.to_string_lossy().replace('\'', "'\\''");
    let marker_q = marker.to_string_lossy().replace('\'', "'\\''");
    let script = format!(
        r#"#!/bin/sh
{{
  printf 'BLOOD=%s\n' "${{BLOOD-__UNSET__}}"
  printf 'PATH=%s\n' "${{PATH-__UNSET__}}"
  printf 'BA_CYCLES_WORKER=%s\n' "${{BA_CYCLES_WORKER-__UNSET__}}"
  printf 'BLOOD_CACHE_DIR=%s\n' "${{BLOOD_CACHE_DIR-__UNSET__}}"
  printf 'BAKU_SHARED_CACHE_DIR=%s\n' "${{BAKU_SHARED_CACHE_DIR-__UNSET__}}"
  printf 'LIBRARY_PATH=%s\n' "${{LIBRARY_PATH-__UNSET__}}"
  printf 'SECRET_SENTINEL=%s\n' "${{SECRET_SENTINEL-__UNSET__}}"
  printf 'BAKU_TEST_API_KEY=%s\n' "${{BAKU_TEST_API_KEY-__UNSET__}}"
  printf 'BAKU_TOKEN=%s\n' "${{BAKU_TOKEN-__UNSET__}}"
  printf 'BAKU_JOIN_TOKEN=%s\n' "${{BAKU_JOIN_TOKEN-__UNSET__}}"
  printf 'SSH_AUTH_SOCK=%s\n' "${{SSH_AUTH_SOCK-__UNSET__}}"
}} >> '{marker_q}'
exec '{real_q}' "$@"
"#
    );
    fs::write(&wrapper, script).expect("write blood wrapper");
    fs::set_permissions(&wrapper, fs::Permissions::from_mode(0o755)).expect("chmod blood wrapper");
    (wrapper, marker)
}

/// Ephemeral worker redeems a loopback invite, renders a real two-frame
/// sequence without Home frames, auto-exits on revoke, and leaves zero state.
#[test]
fn p_bb_22d_04_ephemeral_single_shot_render_revoke_autoexit_zero_state() {
    let prop = "P-BB-22d-04-1";
    let Some(_) = require_cycles(prop) else {
        return;
    };
    require_blood(prop);
    let home = FarmNode::new("t22d04-1", "home").expect("home node");
    let worker = FarmNode::new("t22d04-1", "eph").expect("ephemeral worker node");
    let (invite_id, token) = invite_cloud(&home, "film", 120, prop);
    wait_state(&home, &invite_id, "pending", Duration::from_secs(15), prop);
    install_scene(&home.sb, "film", prop, ANIM_CUBE_BLOOD);
    let config_before = tree_entries(&worker.sb.config_home);
    assert!(
        tree_entries(&worker.sb.state_dir).is_empty(),
        "{prop}: fresh worker state dir is not empty"
    );
    assert!(
        tree_entries(&worker.sb.tmp_dir).is_empty(),
        "{prop}: fresh worker temp dir is not empty"
    );

    let mut eph = spawn_ephemeral(&worker.sb, &token, "eph").expect("spawn ephemeral worker");
    wait_state(&home, &invite_id, "idle", Duration::from_secs(60), prop);
    let cloud_id = wait_cloud_worker_idle(&home, prop);
    let seen_jobs = farm_job_ids(&home);
    let out_dir = home.sb.path("out");
    let out_s = path_str(&out_dir);
    let out = home
        .sb
        .ba_session(
            "film",
            &[
                "render.sequence",
                "--invite",
                &invite_id,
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
                &out_s,
            ],
        )
        .expect("render.sequence on cloud invite");
    let result = ok_json(&out, prop);
    assert_eq!(
        result["frames_rendered"].as_u64(),
        Some(2),
        "{prop}: {result}"
    );
    assert_eq!(result["frame_count"].as_u64(), Some(2), "{prop}: {result}");
    for frame in [1u32, 2] {
        check_frame(&out_dir.join(format!("frame_{frame:04}.png")), prop);
    }
    let job = wait_new_complete_job(&home, "film", &seen_jobs, Duration::from_secs(30), prop);
    assert_eq!(job["total"].as_u64(), Some(2), "{prop}: {job}");
    assert_eq!(job["verified"].as_u64(), Some(2), "{prop}: {job}");
    assert_eq!(job["home_frames"].as_u64(), Some(0), "{prop}: {job}");
    let lanes = job["lanes"]
        .as_array()
        .unwrap_or_else(|| panic!("{prop}: missing lanes: {job}"));
    assert!(
        lanes.iter().any(|lane| {
            lane["id"].as_str() == Some(cloud_id.as_str())
                && lane["verified"].as_u64() == Some(2)
        }),
        "{prop}: cloud worker {cloud_id} did not verify frames: {job}"
    );
    wait_state(&home, &invite_id, "idle", Duration::from_secs(15), prop);

    let rev = home
        .sb
        .ba(&["worker", "revoke", &invite_id])
        .expect("revoke invite");
    rev.assert_ok(prop);
    assert_eq!(rev.stdout.trim(), format!("revoked {invite_id}"));
    let stderr = expect_ephemeral_exit(&mut eph, Duration::from_secs(20), prop);
    assert!(!stderr.contains(&token), "{prop}: token leaked in stderr");
    assert_no_sandbox_procs(&worker.sb, Duration::from_secs(15), prop);
    assert_ephemeral_clean(&worker, &config_before, prop);
    wait_home_broker_stopped(&home, false, prop);
    assert_resume_noop(&worker, &config_before, prop);
}

/// Shutting down the granted session rotates its generation; the invite
/// becomes gone and the ephemeral worker exits cleanly with zero state.
#[test]
fn p_bb_22d_04_ephemeral_exits_on_session_shutdown_or_rotation() {
    let prop = "P-BB-22d-04-2";
    let home = FarmNode::new("t22d04-2", "home").expect("home node");
    let worker = FarmNode::new("t22d04-2", "eph").expect("ephemeral worker node");
    let (invite_id, token) = invite_cloud(&home, "film", 120, prop);
    let cfg = read_json(&trust_dir(&home).join("config.json"));
    assert_eq!(
        cfg["farm"].as_bool(),
        Some(true),
        "{prop}: invite enables the farm flag: {cfg}"
    );
    start_home_session(&home, "film", prop);
    let config_before = tree_entries(&worker.sb.config_home);
    let mut eph = spawn_ephemeral(&worker.sb, &token, "eph").expect("spawn ephemeral worker");
    wait_state(&home, &invite_id, "idle", Duration::from_secs(60), prop);
    let _cloud_id = wait_cloud_worker_idle(&home, prop);

    let bye = home
        .sb
        .ba_session("film", &["session.shutdown"])
        .expect("session.shutdown");
    bye.assert_ok(prop);
    let bye_json = bye
        .result()
        .unwrap_or_else(|e| panic!("{prop}: shutdown result: {e:#}\n{}", bye.summary()));
    assert_eq!(bye_json["bye"], json!(true), "{prop}: {bye_json}");
    wait_state(&home, &invite_id, "gone", Duration::from_secs(20), prop);
    let stderr = expect_ephemeral_exit(&mut eph, Duration::from_secs(20), prop);
    assert!(!stderr.contains(&token), "{prop}: token leaked in stderr");
    assert_no_sandbox_procs(&worker.sb, Duration::from_secs(15), prop);
    assert_ephemeral_clean(&worker, &config_before, prop);
    stop_home(&home, prop);
}

/// SIGKILL of only the parent CLI closes the ticket pipe; the ephemeral
/// daemon exits on EOF, releases its lock, and a later resume is a no-op.
#[test]
fn p_bb_22d_04_ephemeral_parent_cli_sigkill_reaps_daemon_and_resume_noop() {
    let prop = "P-BB-22d-04-3";
    let home = FarmNode::new("t22d04-3", "home").expect("home node");
    let worker = FarmNode::new("t22d04-3", "eph").expect("ephemeral worker node");
    let (invite_id, token) = invite_cloud(&home, "film", 120, prop);
    let config_before = tree_entries(&worker.sb.config_home);
    let mut eph = spawn_ephemeral(&worker.sb, &token, "eph").expect("spawn ephemeral worker");
    wait_state(&home, &invite_id, "idle", Duration::from_secs(60), prop);
    let _cloud_id = wait_cloud_worker_idle(&home, prop);
    let lock_path = farm_path(&worker.sb, "broker.lock");
    wait_lock_held(&lock_path, Duration::from_secs(15), prop);
    assert!(is_flock_held(&lock_path), "{prop}: ephemeral broker lock not held");

    let pids = sandbox_pids(&worker.sb);
    let cli_pid = eph.pid;
    assert!(
        pids.contains(&cli_pid),
        "{prop}: CLI pid {cli_pid} not in sandbox: {pids:?}"
    );
    let cli_cmd = pid_command(cli_pid);
    assert!(
        cli_cmd.contains("worker") && cli_cmd.contains("join"),
        "{prop}: unexpected CLI command: {cli_cmd}"
    );
    let daemon_pids: Vec<u32> = pids
        .iter()
        .copied()
        .filter(|&pid| {
            let cmd = pid_command(pid);
            cmd.contains("--farm-worker") && cmd.contains("--ephemeral")
        })
        .collect();
    assert_eq!(
        daemon_pids.len(),
        1,
        "{prop}: expected one ephemeral daemon process: {daemon_pids:?}"
    );

    assert!(
        send_signal(cli_pid, libc::SIGKILL),
        "{prop}: SIGKILL of CLI pid {cli_pid} failed"
    );
    let cli_status = match eph.wait_exit(Duration::from_secs(10)) {
        Ok(status) => status,
        Err(e) => panic!("{prop}: CLI did not die: {e:#}\n{}", eph.stderr_text()),
    };
    assert_eq!(
        cli_status.signal(),
        Some(libc::SIGKILL),
        "{prop}: CLI must die to SIGKILL, got {cli_status}"
    );
    assert_no_sandbox_procs(&worker.sb, Duration::from_secs(20), prop);
    assert!(
        !is_flock_held(&lock_path),
        "{prop}: broker lock still held after EOF exit"
    );
    assert_ephemeral_clean(&worker, &config_before, prop);
    assert_resume_noop(&worker, &config_before, prop);

    let rev = home
        .sb
        .ba(&["worker", "revoke", &invite_id])
        .expect("revoke invite");
    rev.assert_ok(prop);
    assert_eq!(rev.stdout.trim(), format!("revoked {invite_id}"));
    wait_home_broker_stopped(&home, true, prop);
}

/// A redeemed invite with a short lifetime expires on Home, becomes gone, and
/// auto-exits the ephemeral worker with zero processes, locks or state.
#[test]
fn p_bb_22d_04_ephemeral_lifetime_expiry_autoexit_after_redeem() {
    let prop = "P-BB-22d-04-4";
    let home = FarmNode::new("t22d04-4", "home").expect("home node");
    let worker = FarmNode::new("t22d04-4", "eph").expect("ephemeral worker node");
    let (invite_id, token) = invite_cloud(&home, "film", 10, prop);
    let config_before = tree_entries(&worker.sb.config_home);
    let mut eph = spawn_ephemeral(&worker.sb, &token, "eph").expect("spawn ephemeral worker");
    wait_state(&home, &invite_id, "idle", Duration::from_secs(25), prop);
    let _cloud_id = wait_cloud_worker_idle(&home, prop);
    wait_state(&home, &invite_id, "gone", Duration::from_secs(25), prop);
    let stderr = expect_ephemeral_exit(&mut eph, Duration::from_secs(20), prop);
    assert!(!stderr.contains(&token), "{prop}: token leaked in stderr");
    assert_no_sandbox_procs(&worker.sb, Duration::from_secs(15), prop);
    assert_ephemeral_clean(&worker, &config_before, prop);
    stop_home(&home, prop);
}

/// The disposable worker keeps the toolchain environment (Blood, Cycles
/// wrapper, shared CAS) for a real remote run and strips credential secrets.
#[test]
fn p_bb_22d_04_ephemeral_preserves_toolchain_env_and_strips_secrets() {
    let prop = "P-BB-22d-04-5";
    let Some(cycles) = require_cycles(prop) else {
        return;
    };
    let real_blood = require_blood(prop);
    let slow = SlowCyclesRuntime::new(&cycles, 0.0, "p04").expect("cycles wrapper runtime");
    let home = FarmNode::with_policy(
        "t22d04-5",
        "home",
        &json!({"loopback": true, "device": "CPU"}),
        SandboxOpts {
            bins: Some(slow.bins.clone()),
            ..SandboxOpts::default()
        },
    )
    .expect("home node");
    let mut worker = FarmNode::with_policy(
        "t22d04-5",
        "eph",
        &json!({"loopback": true, "device": "CPU"}),
        SandboxOpts {
            bins: Some(slow.bins.clone()),
            ..SandboxOpts::default()
        },
    )
    .expect("ephemeral worker node");
    let shared = make_shared_cas_dir(&worker.sb.root, "shared-cas").expect("shared cas dir");
    let (wrapper, marker) = write_blood_wrapper(&worker, &real_blood);
    worker.sb.extra_env.extend([
        ("BLOOD".to_owned(), path_str(&wrapper)),
        ("BAKU_SHARED_CACHE_DIR".to_owned(), path_str(&shared)),
        ("LIBRARY_PATH".to_owned(), "/p04/library".to_owned()),
        ("SECRET_SENTINEL".to_owned(), SECRET_SENTINEL.to_owned()),
        ("BAKU_TEST_API_KEY".to_owned(), SECRET_KEY.to_owned()),
        ("BAKU_TOKEN".to_owned(), SECRET_TOKEN.to_owned()),
        ("SSH_AUTH_SOCK".to_owned(), "/p04/ssh.sock".to_owned()),
    ]);
    let config_before = tree_entries(&worker.sb.config_home);
    let scene = home
        .sb
        .write_file("scene.blood", ANIM_CUBE_BLOOD)
        .expect("write scene.blood");
    let (invite_id, token) = invite_cloud(&home, "film", 120, prop);
    start_home_session(&home, "film", prop);
    let mut eph = spawn_ephemeral(&worker.sb, &token, "eph").expect("spawn ephemeral worker");
    wait_state(&home, &invite_id, "idle", Duration::from_secs(60), prop);
    let _cloud_id = wait_cloud_worker_idle(&home, prop);
    let token_needles = [SECRET_SENTINEL, SECRET_KEY, SECRET_TOKEN, token.as_str()];
    assert_pids_no_secret(&worker.sb, &token_needles, prop);
    clear_node_cycles_invocations(&worker.sb);

    let out_dir = home.sb.path("out");
    let out_s = path_str(&out_dir);
    let scene_s = path_str(&scene);
    let run = home
        .sb
        .ba_session(
            "film",
            &[
                "run",
                &scene_s,
                "--invite",
                &invite_id,
                "--cloud-only",
                "--frame_start",
                "1",
                "--frame_end",
                "2",
                "--width",
                "64",
                "--height",
                "36",
                "--samples",
                "1",
                "--out_dir",
                &out_s,
            ],
        )
        .expect("remote ba run");
    let receipt = ok_json(&run, prop);
    assert_eq!(receipt["ok"], json!(true), "{prop}: receipt: {receipt}");
    assert_eq!(receipt["remote"], json!(true), "{prop}: receipt: {receipt}");
    assert_eq!(
        receipt["sequence"]["frames_rendered"].as_u64(),
        Some(2),
        "{prop}: receipt: {receipt}"
    );
    for frame in [1u32, 2] {
        check_frame(&out_dir.join(format!("frame_{frame:04}.png")), prop);
    }

    wait_file_nonempty(&marker, Duration::from_secs(10)).expect("blood wrapper marker");
    let marker_text = fs::read_to_string(&marker).expect("read marker");
    let env: BTreeMap<&str, &str> = marker_text
        .lines()
        .filter_map(|line| line.split_once('='))
        .collect();
    let blood_seen = env.get("BLOOD").copied().unwrap_or("");
    assert!(
        path_eq(Path::new(blood_seen), &wrapper),
        "{prop}: BLOOD not forwarded: {marker_text}"
    );
    assert_eq!(
        env.get("LIBRARY_PATH").copied(),
        Some("/p04/library"),
        "{prop}: LIBRARY_PATH not forwarded: {marker_text}"
    );
    let expected_cycles = slow
        .bins
        .cycles_worker
        .as_deref()
        .expect("cycles wrapper path");
    let cycles_seen = env.get("BA_CYCLES_WORKER").copied().unwrap_or("");
    assert!(
        path_eq(Path::new(cycles_seen), expected_cycles),
        "{prop}: BA_CYCLES_WORKER not forwarded: {marker_text}"
    );
    let shared_seen = env.get("BAKU_SHARED_CACHE_DIR").copied().unwrap_or("");
    assert!(
        path_eq(Path::new(shared_seen), &shared),
        "{prop}: BAKU_SHARED_CACHE_DIR not forwarded: {marker_text}"
    );
    let cache_seen = env.get("BLOOD_CACHE_DIR").copied().unwrap_or("");
    assert!(
        path_eq(Path::new(cache_seen), &worker.sb.blood_cache),
        "{prop}: BLOOD_CACHE_DIR not forwarded: {marker_text}"
    );
    let path_seen = env.get("PATH").copied().unwrap_or("");
    let path_parts: Vec<PathBuf> = std::env::split_paths(path_seen).collect();
    assert!(
        path_parts.iter().any(|part| path_eq(part, &slow.bins.bin_dir)),
        "{prop}: PATH lost bin dir: {marker_text}"
    );
    let blood_parent = real_blood.parent().expect("blood parent dir");
    assert!(
        path_parts.iter().any(|part| path_eq(part, blood_parent)),
        "{prop}: PATH lost blood dir: {marker_text}"
    );
    for key in [
        "SECRET_SENTINEL",
        "BAKU_TEST_API_KEY",
        "BAKU_TOKEN",
        "BAKU_JOIN_TOKEN",
        "SSH_AUTH_SOCK",
    ] {
        assert_eq!(
            env.get(key).copied(),
            Some("__UNSET__"),
            "{prop}: {key} was not stripped: {marker_text}"
        );
    }
    assert!(
        node_cycles_invocations(&worker.sb) > 0,
        "{prop}: forwarded Cycles wrapper never ran on the ephemeral worker"
    );
    let chunks = wait_shared_settled(&shared, prop);
    assert!(
        !chunks.is_empty(),
        "{prop}: BAKU_SHARED_CACHE_DIR received no chunks"
    );
    assert_pids_no_secret(&worker.sb, &token_needles, prop);

    let rev = home
        .sb
        .ba(&["worker", "revoke", &invite_id])
        .expect("revoke invite");
    rev.assert_ok(prop);
    assert_eq!(rev.stdout.trim(), format!("revoked {invite_id}"));
    let stderr = expect_ephemeral_exit(&mut eph, Duration::from_secs(20), prop);
    assert!(!stderr.contains(&token), "{prop}: token leaked in stderr");
    assert_no_sandbox_procs(&worker.sb, Duration::from_secs(20), prop);
    assert_ephemeral_clean_inner(&worker, &config_before, true, prop);
    let final_chunks = check_shared_cas(&shared)
        .unwrap_or_else(|e| panic!("{prop}: shared CAS invalid after ephemeral exit: {e}"));
    assert!(
        !final_chunks.is_empty(),
        "{prop}: shared CAS was emptied after ephemeral exit"
    );
    let secret_needles: [&[u8]; 4] = [
        SECRET_SENTINEL.as_bytes(),
        SECRET_KEY.as_bytes(),
        SECRET_TOKEN.as_bytes(),
        token.as_bytes(),
    ];
    let secret_dirs: [&Path; 2] = [&worker.sb.root, &home.sb.root];
    scan_no_secret(&secret_dirs, &secret_needles, &[], prop);
    wait_home_broker_stopped(&home, false, prop);
}

/// After an ephemeral worker executes a remote `ba run` and exits on revoke,
/// its `BAKU_STATE_DIR` must contain zero leftover files (including compiled
/// `remote-run-runtime` / `user_script.blood` / `remote-run-out`).
#[test]
#[ignore = "known-bug: crates/ba-daemon/src/farm.rs:1291-1296 passes persistent state_dir to worker_launcher and crates/ba-daemon/src/farm/remote_child.rs:274-289,310,464 never removes TMPDIR/ba-remote-run-<pid> (including project/scene.blood), farm/remote-run-runtime (including user_script.blood and compiled .dylib), or farm/remote-run-out on ephemeral worker exit"]
fn p_bb_22d_04_ephemeral_remote_run_leaves_zero_state() {
    let prop = "P-BB-22d-04-6";
    let Some(_) = require_cycles(prop) else {
        return;
    };
    require_blood(prop);
    let home = FarmNode::new("t22d04-6", "home").expect("home node");
    let worker = FarmNode::new("t22d04-6", "eph").expect("ephemeral worker node");
    let config_before = tree_entries(&worker.sb.config_home);
    let scene = home
        .sb
        .write_file("scene.blood", ANIM_CUBE_BLOOD)
        .expect("write scene.blood");
    let (invite_id, token) = invite_cloud(&home, "film", 120, prop);
    start_home_session(&home, "film", prop);
    let mut eph = spawn_ephemeral(&worker.sb, &token, "eph").expect("spawn ephemeral worker");
    wait_state(&home, &invite_id, "idle", Duration::from_secs(60), prop);
    let out = home
        .sb
        .run_blood_file(
            "film",
            &scene,
            &["--cloud-only", "--invite", &invite_id, "--no-qa"],
        )
        .expect("remote ba run");
    out.assert_ok(prop);
    let rev = home
        .sb
        .ba(&["worker", "revoke", &invite_id])
        .expect("revoke invite");
    rev.assert_ok(prop);
    let _ = expect_ephemeral_exit(&mut eph, Duration::from_secs(20), prop);
    assert_no_sandbox_procs(&worker.sb, Duration::from_secs(20), prop);
    assert_ephemeral_clean(&worker, &config_before, prop);
}
