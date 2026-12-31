//! T22-deep p02: LAN and cloud invitation security, single-use redemption,
//! short-TTL expiry, concurrent redemption race, selective revocation, and
//! malformed cloud-token property testing (stock GPU-free processes only).

use crate::farm_deep_common::*;
use ba_tear_bb::locks::{is_flock_held, process_alive, wait_lock_gone};
use ba_tear_bb::{
    FarmCluster, FarmNode, bb_property, require_blood, require_cycles, wait_path_gone, wait_until,
    wait_until_some,
};
use serde_json::json;
use std::path::{Path, PathBuf};
use std::sync::Barrier;
use std::time::{Duration, Instant};
use tear_pbt::prelude::*;

const SCENE_BLOOD: &str = r#"use baku;

pub fn run(s: baku.Scene) needs { baku.Baku } fails { baku.BaError } {
    s.render_engine("CYCLES")?
    s.sky(0.08, 0.12, 0.18)?
    let mat = s.material("Mat", baku.pbr(0.8, 0.25, 0.2, 0.1, 0.4))?
    let b = s.box("Cube", 1.2, 1.2, 1.2)?.at(0.0, 0.0, 0.6)?.mat(mat)?
    let _ = s.light(baku.point(500.0, 0.1).at(2.0, -2.0, 3.0))?
    s.shot(baku.Shot {
        frame: 0u32,
        name: "Cam",
        camera: baku.camera(42.0).at(0.0, -4.5, 1.8).look_at(0.0, 0.0, 0.6),
    })?
}
"#;

fn mint_cloud(home: &FarmNode, session: &str, lifetime: u64, prop: &str) -> (String, String) {
    let lt = lifetime.to_string();
    let out = home
        .sb
        .ba_session(session, &["worker", "invite", "--lifetime", &lt])
        .unwrap_or_else(|e| panic!("{prop}: run cloud invite: {e:#}"));
    out.assert_ok(prop);
    out.assert_no_legacy_error_codes(prop);
    assert_eq!(
        out.stdout.lines().count(),
        1,
        "{prop}: cloud invite token must be exactly one line: {}",
        out.summary()
    );
    let token = out.stdout.trim().to_owned();
    assert!(
        token.len() <= 8192,
        "{prop}: cloud token must fit 8192 bytes: {}",
        out.summary()
    );
    let body = token.strip_prefix("bkt1_").unwrap_or_else(|| {
        panic!(
            "{prop}: cloud token must carry the cloud kind prefix: {}",
            out.summary()
        )
    });
    assert!(
        !body.is_empty()
            && body.len().is_multiple_of(2)
            && body
                .bytes()
                .all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f')),
        "{prop}: cloud token body must be lowercase even-length hex: {}",
        out.summary()
    );
    assert!(
        !out.stderr.contains(&token),
        "{prop}: cloud token echoed on stderr: {}",
        out.summary()
    );
    let invite_id = out
        .stderr
        .lines()
        .find_map(|line| {
            let mut words = line.split_whitespace();
            if words.next() == Some("invite")
                && let Some(id) = words.next()
                && is_lower_hex(id, 32)
            {
                Some(id.to_owned())
            } else {
                None
            }
        })
        .unwrap_or_else(|| panic!("{prop}: missing invite id on stderr:\n{}", out.summary()));
    (invite_id, token)
}

fn node_scan_dirs(node: &FarmNode) -> Vec<PathBuf> {
    vec![
        node.sb.config_home.clone(),
        node.sb.state_dir.clone(),
        node.sb.runtime_dir.clone(),
        node.sb.tmp_dir.clone(),
        node.sb.logs_dir.clone(),
    ]
}

fn assert_no_secrets(nodes: &[&FarmNode], needles: &[&str], prop: &str) {
    let owned: Vec<PathBuf> = nodes
        .iter()
        .flat_map(|node| node_scan_dirs(node))
        .collect();
    let dirs: Vec<&Path> = owned.iter().map(PathBuf::as_path).collect();
    let raw: Vec<&[u8]> = needles.iter().map(|needle| needle.as_bytes()).collect();
    scan_no_secret(&dirs, &raw, &[], prop);
}

fn assert_ephemeral_failed(child: &mut ChildGuard, token: &str, prop: &str, what: &str) {
    let status = child
        .wait_exit(Duration::from_secs(30))
        .unwrap_or_else(|e| panic!("{prop}: {what}: ephemeral worker did not exit: {e:#}"));
    let stderr = child.stderr_text();
    let stdout = child.stdout_text();
    assert!(
        !status.success() && status.code().is_some(),
        "{prop}: {what}: ephemeral worker must fail cleanly, got {status:?}\nstderr={stderr}"
    );
    assert!(
        !stderr.contains("panicked at "),
        "{prop}: {what}: ephemeral worker panicked:\n{stderr}"
    );
    assert!(
        !stdout.contains(token) && !stderr.contains(token),
        "{prop}: {what}: ephemeral worker echoed the token:\nstdout={stdout}\nstderr={stderr}"
    );
}

fn host_for_worker(
    home: &FarmNode,
    session: &str,
    wid: &str,
    prop: &str,
) -> (String, String, String) {
    let before = unix_now();
    let out = host_ticket(home, session, wid);
    out.assert_ok(prop);
    let after = unix_now();
    let ticket = out.stdout.trim().to_owned();
    assert_eq!(
        out.stdout.lines().count(),
        1,
        "{prop}: host ticket must be exactly one line: {}",
        out.summary()
    );
    assert!(
        ticket.starts_with("bakuwrk"),
        "{prop}: host ticket must carry the LAN kind prefix: {}",
        out.summary()
    );
    assert!(
        ticket.len() <= 8192 && ticket.bytes().all(|b| b.is_ascii_graphic()),
        "{prop}: host ticket must be <= 8192 graphic ASCII bytes: {}",
        out.summary()
    );
    assert!(
        !out.stderr.contains(&ticket),
        "{prop}: host ticket echoed on stderr: {}",
        out.summary()
    );
    let (home_id, invite_id, expires) = parse_host_stderr(&out);
    assert!(
        expires >= before.saturating_add(290) && expires <= after.saturating_add(310),
        "{prop}: host expiry {expires} must be about now+300 (now {before}..{after})"
    );
    (ticket, home_id, invite_id)
}

/// P-BB-22D-02-01: hosting the same unpaired worker again supersedes its
/// pending LAN ticket; a ticket minted for one worker cannot be redeemed by
/// another; restarting home clears unredeemed pending invites; a redeemed
/// ticket cannot be replayed after revocation; no ticket bytes persist or
/// appear in sandbox logs/state/runtime.
#[test]
fn p_bb_22d_02_lan_invite_supersede_restart_and_single_use() {
    let prop = "P-BB-22D-02-01";
    let cluster = FarmCluster::new("t22-p02-01", 3).expect("LAN invite cluster");
    let home = &cluster.home;
    let w0 = &cluster.workers[0];
    let w1 = &cluster.workers[1];
    let w2 = &cluster.workers[2];
    let wid0 = cluster.worker_ids[0].clone();
    let wid1 = cluster.worker_ids[1].clone();
    let wid2 = cluster.worker_ids[2].clone();

    let t0 = cluster.pair_worker("film", 0).expect("pair w0");
    assert!(t0.starts_with("bakuwrk"), "{prop}: w0 ticket shape");
    wait_worker_idle(home, &wid0, Duration::from_secs(20), prop);

    let (t1, home_a, _e1) = host_for_worker(home, "film", &wid1, prop);
    let (t2, home_b, _e2) = host_for_worker(home, "film", &wid1, prop);
    assert_eq!(home_a, home_b, "{prop}: home id stable across host calls");
    assert_ne!(t1, t2, "{prop}: re-host must supersede the prior ticket");

    // Worker B cannot redeem worker A's ticket, and the failed attempt must not
    // consume the still-valid ticket.
    let misbound = join_stdin(w2, &t2);
    misbound.assert_err(prop);
    assert!(
        !misbound.stdout.contains(&t2) && !misbound.stderr.contains(&t2),
        "{prop}: misbound ticket echoed: {}",
        misbound.summary()
    );
    assert_eq!(
        admin_id(&w2.sb),
        (wid2.clone(), false),
        "{prop}: misbound redemption changed worker B pairing"
    );
    assert!(
        home.status().ok().is_none_or(|st| {
            farm_worker(&st, &wid2).is_none_or(|w| w["state"].as_str() != Some("idle"))
        }),
        "{prop}: worker B must not appear idle on home"
    );

    // The superseded first ticket fails; the replacement succeeds.
    let stale = join_stdin(w1, &t1);
    stale.assert_err(prop);
    assert!(
        !stale.stdout.contains(&t1) && !stale.stderr.contains(&t1),
        "{prop}: superseded ticket echoed: {}",
        stale.summary()
    );
    assert_eq!(
        admin_id(&w1.sb),
        (wid1.clone(), false),
        "{prop}: superseded ticket must not pair worker A"
    );
    let joined = join_stdin(w1, &t2);
    joined.assert_ok(prop);
    wait_worker_idle(home, &wid1, Duration::from_secs(30), prop);
    assert_eq!(admin_id(&w1.sb), (wid1.clone(), true));

    // Restarting home drops the unredeemed pending invite for w2.
    let (t3, _home_c, _e3) = host_for_worker(home, "film", &wid2, prop);
    kill_broker_hard(home, prop);
    let _resumed = home.resume_home(&[]).expect("resume home");
    wait_lock_held(
        &farm_path(&home.sb, "broker.lock"),
        Duration::from_secs(15),
        prop,
    );
    wait_worker_idle(home, &wid0, Duration::from_secs(40), prop);
    wait_worker_idle(home, &wid1, Duration::from_secs(40), prop);

    let after_restart = join_stdin(w2, &t3);
    after_restart.assert_err(prop);
    assert!(
        !after_restart.stdout.contains(&t3) && !after_restart.stderr.contains(&t3),
        "{prop}: pre-restart ticket echoed: {}",
        after_restart.summary()
    );
    assert_eq!(
        admin_id(&w2.sb),
        (wid2.clone(), false),
        "{prop}: pre-restart ticket must not pair w2"
    );
    assert!(
        home.status().ok().is_none_or(|st| {
            farm_worker(&st, &wid2).is_none_or(|w| w["state"].as_str() != Some("idle"))
        }),
        "{prop}: w2 must not become idle after rejected pre-restart ticket"
    );

    let (t4, home_d, _e4) = host_for_worker(home, "film", &wid2, prop);
    assert_eq!(home_d, home_a, "{prop}: home id survives restart");
    assert_ne!(t4, t3, "{prop}: fresh post-restart ticket differs");
    join_stdin(w2, &t4).assert_ok(prop);
    wait_worker_idle(home, &wid2, Duration::from_secs(30), prop);
    assert_eq!(admin_id(&w2.sb), (wid2.clone(), true));

    // Revoking a connected worker and replaying its redeemed ticket fails.
    wait_worker_idle(home, &wid1, Duration::from_secs(30), prop);
    let revoke = home.sb.ba(&["worker", "revoke", &wid1]).expect("revoke w1");
    revoke.assert_ok(prop);
    assert_eq!(revoke.stdout.trim(), format!("revoked {wid1}"));
    assert!(
        wait_lock_gone(&farm_path(&w1.sb, "broker.lock"), Duration::from_secs(30)),
        "{prop}: revoked w1 broker lock must release (w1_id={:?}, logs={})",
        admin_id(&w1.sb),
        w1.dump_logs()
    );
    wait_path_gone(&farm_path(&w1.sb, "admin.sock"), Duration::from_secs(5))
        .expect("revoked w1 admin socket withdrawn");
    assert_eq!(admin_id(&w1.sb), (wid1.clone(), false));
    let replay = join_stdin(w1, &t2);
    replay.assert_err(prop);
    assert!(
        !replay.stdout.contains(&t2) && !replay.stderr.contains(&t2),
        "{prop}: replayed ticket echoed: {}",
        replay.summary()
    );
    assert_eq!(admin_id(&w1.sb), (wid1.clone(), false));
    assert!(
        is_flock_held(&farm_path(&home.sb, "broker.lock")),
        "{prop}: surrounding workers keep home broker active"
    );
    wait_worker_idle(home, &wid0, Duration::from_secs(15), prop);
    wait_worker_idle(home, &wid2, Duration::from_secs(15), prop);
    assert!(
        home.status().ok().is_none_or(|st| {
            farm_worker(&st, &wid1).is_none_or(|w| w["state"].as_str() != Some("idle"))
        }),
        "{prop}: revoked w1 must never appear idle on home"
    );

    assert_no_secrets(
        &[home, w0, w1, w2],
        &[
            t1.as_str(),
            t2.as_str(),
            t3.as_str(),
            t4.as_str(),
            t0.as_str(),
        ],
        prop,
    );
}

/// P-BB-22D-02-02: a short-TTL cloud invitation expires cleanly and its token
/// is rejected without persisting identity/trust state; a valid single-use
/// invitation admits exactly one ephemeral worker and rejects replay while the
/// original worker stays alive and idle.
#[test]
fn p_bb_22d_02_cloud_invite_short_expiry_and_single_use_replay() {
    let prop = "P-BB-22D-02-02";
    let home = FarmNode::new("t22-p02-02", "home").expect("cloud expiry home");
    let (id1, tok1) = mint_cloud(&home, "film", 2, prop);
    assert_eq!(
        inspect_invite(&home, &id1),
        "pending",
        "{prop}: fresh short-lived invite must be pending"
    );
    assert!(
        is_flock_held(&farm_path(&home.sb, "broker.lock")),
        "{prop}: issuing a cloud invite must start the home broker"
    );
    let expired_state = wait_invite_state(&home, &id1, Duration::from_secs(15), prop, |s| {
        s == "gone"
    });
    assert_eq!(expired_state, "gone", "{prop}: short invite must expire");

    let expired_node = FarmNode::new("t22-p02-02", "expired").expect("expired worker node");
    let mut expired_child =
        spawn_ephemeral(&expired_node.sb, &tok1, "expired").expect("spawn expired ephemeral");
    assert_ephemeral_failed(&mut expired_child, &tok1, prop, "expired token");
    assert!(
        !trust_dir(&expired_node).join("identity.key").exists(),
        "{prop}: expired ephemeral attempt must not persist identity"
    );
    assert!(
        !trust_dir(&expired_node).join("workers.json").exists(),
        "{prop}: expired ephemeral attempt must not persist trust state"
    );
    assert_eq!(
        inspect_invite(&home, &id1),
        "gone",
        "{prop}: expired invite stays gone after rejected redemption"
    );

    let (id2, tok2) = mint_cloud(&home, "film", 120, prop);
    assert_ne!(id1, id2, "{prop}: distinct cloud invitations");
    assert_ne!(tok1, tok2, "{prop}: distinct cloud tokens");
    assert_eq!(inspect_invite(&home, &id2), "pending");

    let worker_a = FarmNode::new("t22-p02-02", "worker-a").expect("worker A node");
    let mut child_a =
        spawn_ephemeral(&worker_a.sb, &tok2, "worker-a").expect("spawn worker A");
    let state = wait_invite_state(&home, &id2, Duration::from_secs(30), prop, |s| s == "idle");
    assert_eq!(state, "idle", "{prop}: first redemption must reach idle");
    assert!(
        child_a.try_wait().is_none(),
        "{prop}: admitted ephemeral worker must stay alive:\n{}",
        child_a.stderr_text()
    );

    let worker_b = FarmNode::new("t22-p02-02", "worker-b").expect("worker B node");
    let mut child_b =
        spawn_ephemeral(&worker_b.sb, &tok2, "worker-b").expect("spawn replay worker B");
    assert_ephemeral_failed(&mut child_b, &tok2, prop, "replayed token");
    assert!(
        !trust_dir(&worker_b).join("identity.key").exists(),
        "{prop}: replay attempt must not persist identity"
    );
    assert!(
        !trust_dir(&worker_b).join("workers.json").exists(),
        "{prop}: replay attempt must not persist trust state"
    );
    assert!(
        child_a.try_wait().is_none(),
        "{prop}: replay must not evict the admitted worker:\n{}",
        child_a.stderr_text()
    );
    assert_eq!(
        inspect_invite(&home, &id2),
        "idle",
        "{prop}: admitted worker remains idle after replay attempt"
    );
    assert_no_secrets(
        &[&home, &expired_node, &worker_a, &worker_b],
        &[tok1.as_str(), tok2.as_str()],
        prop,
    );
    drop(child_b);
    child_a.kill_group();
}

/// P-BB-22D-02-03: two ephemeral workers racing for one cloud invitation with a
/// synchronized start admit exactly one: home lists one non-home idle worker,
/// the winner stays alive, and the loser exits non-zero without echoing the
/// token.
#[test]
fn p_bb_22d_02_concurrent_cloud_token_race_admits_at_most_one() {
    let prop = "P-BB-22D-02-03";
    let home = FarmNode::new("t22-p02-03", "home").expect("race home");
    let (id, tok) = mint_cloud(&home, "film", 120, prop);
    let node_a = FarmNode::new("t22-p02-03", "race-a").expect("race A node");
    let node_b = FarmNode::new("t22-p02-03", "race-b").expect("race B node");

    let barrier = Barrier::new(2);
    let (res_a, res_b) = std::thread::scope(|scope| {
        let ta = scope.spawn(|| {
            barrier.wait();
            spawn_ephemeral(&node_a.sb, &tok, "race-a")
        });
        let tb = scope.spawn(|| {
            barrier.wait();
            spawn_ephemeral(&node_b.sb, &tok, "race-b")
        });
        (
            ta.join().expect("race A thread"),
            tb.join().expect("race B thread"),
        )
    });
    let mut a = res_a.expect("spawn racing worker A");
    let mut b = res_b.expect("spawn racing worker B");

    let mut both_exited = false;
    let winner_idx = wait_until_some(
        Duration::from_secs(40),
        Duration::from_millis(50),
        "one racing ephemeral worker exits",
        || {
            let a_done = a.try_wait();
            let b_done = b.try_wait();
            match (a_done, b_done) {
                (Some(_), Some(_)) => {
                    both_exited = true;
                    Some(usize::MAX)
                }
                (Some(_), None) => Some(1),
                (None, Some(_)) => Some(0),
                (None, None) => None,
            }
        },
    )
    .unwrap_or_else(|e| {
        panic!(
            "{prop}: neither racing worker exited: {e:#}\nA:\n{}\nB:\n{}",
            a.stderr_text(),
            b.stderr_text()
        )
    });
    assert!(
        !both_exited && winner_idx != usize::MAX,
        "{prop}: both racing workers exited non-zero:\nA:\n{}\nB:\n{}",
        a.stderr_text(),
        b.stderr_text()
    );
    let (winner, loser, winner_name) = if winner_idx == 0 {
        (&mut a, &mut b, "race-a")
    } else {
        (&mut b, &mut a, "race-b")
    };
    let loser_status = loser.try_wait().expect("loser already exited");
    assert!(
        !loser_status.success() && loser_status.code().is_some(),
        "{prop}: losing racer must fail cleanly, got {loser_status:?}\nstderr={}",
        loser.stderr_text()
    );
    assert!(
        !loser.stderr_text().contains("panicked at "),
        "{prop}: losing racer panicked:\n{}",
        loser.stderr_text()
    );
    assert!(
        !loser.stdout_text().contains(&tok) && !loser.stderr_text().contains(&tok),
        "{prop}: losing racer echoed the token:\nstdout={}\nstderr={}",
        loser.stdout_text(),
        loser.stderr_text()
    );

    let state = wait_invite_state(&home, &id, Duration::from_secs(30), prop, |s| {
        s == "idle"
    });
    assert_eq!(state, "idle", "{prop}: winner must become idle");
    assert!(
        winner.try_wait().is_none(),
        "{prop}: winner {winner_name} must stay alive:\n{}",
        winner.stderr_text()
    );
    wait_until(
        Duration::from_secs(20),
        Duration::from_millis(50),
        "exactly one non-home idle worker on home",
        || {
            home.status().ok().is_some_and(|st| {
                let Some(arr) = st.pointer("/farm/workers").and_then(|v| v.as_array()) else {
                    return false;
                };
                let remote: Vec<_> = arr.iter().filter(|w| w["id"] != "home").collect();
                remote.len() == 1 && remote[0]["state"].as_str() == Some("idle")
            })
        },
    )
    .unwrap_or_else(|e| {
        panic!(
            "{prop}: home did not show exactly one idle worker: {e:#}\n{}",
            home.dump_logs()
        )
    });
    assert_eq!(inspect_invite(&home, &id), "idle");
    assert!(
        !trust_dir(&node_a).join("identity.key").exists()
            && !trust_dir(&node_b).join("identity.key").exists(),
        "{prop}: ephemeral racers must not persist identity"
    );
    assert_no_secrets(&[&home, &node_a, &node_b], &[tok.as_str()], prop);
    a.kill_group();
    b.kill_group();
}

/// P-BB-22D-02-04: revoking one of two paired LAN workers removes its access
/// and prevents resume/replay while the surviving sibling stays idle and
/// renders a real pinned CPU Cycles frame; a fresh host/join re-pairs the
/// revoked worker.
#[test]
fn p_bb_22d_02_selective_revoke_blocks_reconnect_and_keeps_sibling_rendering() {
    let prop = "P-BB-22D-02-04";
    let Some(_) = require_cycles(prop) else {
        return;
    };
    require_blood(prop);
    let cluster = FarmCluster::new("t22-p02-04", 2).expect("selective revoke cluster");
    let home = &cluster.home;
    let w0 = &cluster.workers[0];
    let w1 = &cluster.workers[1];
    let wid0 = cluster.worker_ids[0].clone();
    let wid1 = cluster.worker_ids[1].clone();
    let t0 = cluster.pair_worker("film", 0).expect("pair w0");
    let t1 = cluster.pair_worker("film", 1).expect("pair w1");
    assert!(t0.starts_with("bakuwrk"), "{prop}: w0 ticket shape");
    assert!(t1.starts_with("bakuwrk"), "{prop}: w1 ticket shape");
    wait_worker_idle(home, &wid0, Duration::from_secs(20), prop);
    wait_worker_idle(home, &wid1, Duration::from_secs(20), prop);
    let scene = home
        .sb
        .run_blood("film", SCENE_BLOOD, &["--no-qa"])
        .expect("run scene");
    scene.assert_ok(prop);
    wait_worker_idle(home, &wid0, Duration::from_secs(20), prop);
    wait_worker_idle(home, &wid1, Duration::from_secs(20), prop);
    let w1_pids = w1.broker_pids();
    assert_eq!(w1_pids.len(), 1, "{prop}: w1 should own one broker lock");

    let revoke = home.sb.ba(&["worker", "revoke", &wid0]).expect("revoke w0");
    revoke.assert_ok(prop);
    assert_eq!(revoke.stdout.trim(), format!("revoked {wid0}"));
    assert!(
        wait_lock_gone(&farm_path(&w0.sb, "broker.lock"), Duration::from_secs(15)),
        "{prop}: revoked w0 broker lock must release"
    );
    wait_path_gone(&farm_path(&w0.sb, "admin.sock"), Duration::from_secs(5))
        .expect("revoked w0 admin socket withdrawn");
    assert_eq!(admin_id(&w0.sb), (wid0.clone(), false));
    assert!(
        is_flock_held(&farm_path(&home.sb, "broker.lock")),
        "{prop}: surviving w1 keeps home broker active"
    );
    wait_worker_idle(home, &wid1, Duration::from_secs(15), prop);
    wait_worker_not_idle(home, &wid0, Duration::from_secs(15), prop);

    // Direct resume of a locally revoked worker exits without opening a broker.
    let resumed_pid = w0.resume_worker(&[]).expect("resume revoked w0");
    wait_until(
        Duration::from_secs(10),
        Duration::from_millis(25),
        "revoked worker resume exits",
        || !process_alive(resumed_pid),
    )
    .unwrap_or_else(|e| {
        panic!(
            "{prop}: {e:#}: revoked worker resume did not exit\n{}",
            home.dump_logs()
        )
    });
    assert!(
        !is_flock_held(&farm_path(&w0.sb, "broker.lock")),
        "{prop}: resumed revoked worker must not hold a broker lock"
    );
    assert!(
        !farm_path(&w0.sb, "admin.sock").exists(),
        "{prop}: resumed revoked worker must not open an admin endpoint"
    );
    assert_eq!(admin_id(&w0.sb), (wid0.clone(), false));

    // Bounded soak: the revoked worker never becomes idle on home.
    let mut saw_w0_idle = false;
    let soak_until = Instant::now() + Duration::from_secs(2);
    wait_until(
        Duration::from_secs(5),
        Duration::from_millis(50),
        "revoked worker stays non-idle on home",
        || {
            if let Ok(st) = home.status()
                && farm_worker(&st, &wid0).is_some_and(|w| w["state"].as_str() == Some("idle"))
            {
                saw_w0_idle = true;
            }
            Instant::now() >= soak_until
        },
    )
    .expect("bounded soak deadline");
    assert!(
        !saw_w0_idle,
        "{prop}: revoked w0 became idle on home while stopped/resumed"
    );

    // Replaying the original consumed ticket fails and leaves trust unchanged.
    let replay = join_stdin(w0, &t0);
    replay.assert_err(prop);
    assert!(
        !replay.stdout.contains(&t0) && !replay.stderr.contains(&t0),
        "{prop}: replayed w0 ticket echoed: {}",
        replay.summary()
    );
    assert_eq!(admin_id(&w0.sb), (wid0.clone(), false));
    assert!(
        home.status().ok().is_none_or(|st| {
            farm_worker(&st, &wid0).is_none_or(|w| w["state"].as_str() != Some("idle"))
        }),
        "{prop}: replayed ticket must not make w0 idle"
    );
    let _ = w0.kill_broker(libc::SIGKILL);
    let _ = wait_lock_gone(&farm_path(&w0.sb, "broker.lock"), Duration::from_secs(5));

    // A pinned render on the revoked worker fails with INVALID_STATE.
    let bad_png = home.sb.path("revoked-worker.png");
    let bad_out = home
        .sb
        .ba_json(
            "film",
            "render.frame",
            &json!({
                "path": path_str(&bad_png),
                "frame": 0u32,
                "width": 64u32,
                "height": 48u32,
                "samples": 1u32,
                "engine": "CYCLES",
                "device": "CPU",
                "worker": wid0,
                "no_wait": true,
                "attach": "none"
            }),
        )
        .expect("pinned render on revoked worker");
    err_envelope_code(&bad_out, prop, "INVALID_STATE", 5);
    assert!(
        !bad_png.exists(),
        "{prop}: failed pinned render on revoked worker wrote a file"
    );

    // The surviving sibling stays idle, renders a verified PNG, and keeps its broker.
    let seen = farm_job_ids(home);
    let png = home.sb.path("survivor-w1.png");
    let out = home
        .sb
        .ba_json(
            "film",
            "render.frame",
            &json!({
                "path": path_str(&png),
                "frame": 0u32,
                "width": 64u32,
                "height": 48u32,
                "samples": 1u32,
                "engine": "CYCLES",
                "device": "CPU",
                "worker": wid1,
                "attach": "none"
            }),
        )
        .expect("pinned render on surviving w1");
    let result = ok_json(&out, prop);
    assert_eq!(result["frame"].as_i64(), Some(0), "{prop}: {result}");
    assert_eq!(result["width"].as_u64(), Some(64), "{prop}: {result}");
    assert_eq!(result["height"].as_u64(), Some(48), "{prop}: {result}");
    assert_eq!(result["engine"].as_str(), Some("CYCLES"), "{prop}: {result}");
    assert_eq!(result["device"].as_str(), Some("CPU"), "{prop}: {result}");
    check_png(&png, 64, 48, prop);
    let job = wait_new_complete_job(home, "film", &seen, Duration::from_secs(20), prop);
    assert_eq!(job["total"].as_u64(), Some(1), "{prop}: {job}");
    assert_eq!(job["verified"].as_u64(), Some(1), "{prop}: {job}");
    assert_eq!(job["home_frames"].as_u64(), Some(0), "{prop}: {job}");
    let lanes = job["lanes"].as_array().expect("job lanes");
    assert!(
        lanes.iter().any(|lane| {
            lane["id"].as_str() == Some(wid1.as_str()) && lane["verified"].as_u64() == Some(1)
        }),
        "{prop}: surviving w1 lane missing: {job}"
    );
    assert!(
        !lanes.iter().any(|lane| lane["id"].as_str() == Some(wid0.as_str())),
        "{prop}: revoked w0 lane must not appear: {job}"
    );
    assert_eq!(w1.broker_pids(), w1_pids, "{prop}: surviving w1 broker changed");
    wait_worker_idle(home, &wid1, Duration::from_secs(15), prop);

    // Fresh host/join re-pairs the revoked worker.
    let (fresh, home_new, _expires) = host_for_worker(home, "film", &wid0, prop);
    assert_ne!(fresh, t0, "{prop}: re-pair ticket must be fresh");
    assert_eq!(
        home_new,
        home.stored_self_id().unwrap_or_default(),
        "{prop}: re-pair home id stable"
    );
    join_stdin(w0, &fresh).assert_ok(prop);
    wait_worker_idle(home, &wid0, Duration::from_secs(30), prop);
    assert_eq!(admin_id(&w0.sb), (wid0.clone(), true));
    assert!(
        is_flock_held(&farm_path(&home.sb, "broker.lock")),
        "{prop}: home broker stays live after re-pair"
    );
}

/// P-BB-22D-02-05: a worker killed while offline, revoked on home, and then
/// resumed must clear its local pairing and stop retrying once home refuses it,
/// while its paired sibling stays idle.
#[test]
#[ignore = "known-bug: crates/ba-farm/src/home.rs:92-95 closes offline-revoked LAN peers with reason 'denied' while crates/ba-farm/src/worker.rs:7353-7357 only clears local pairing on 'revoked', so a resumed worker stays paired=true and retries indefinitely"]
fn p_bb_22d_02_offline_revoked_worker_clears_pairing() {
    let prop = "P-BB-22D-02-05";
    let cluster = FarmCluster::new("t22-p02-05", 2).expect("offline revoke cluster");
    let home = &cluster.home;
    let w0 = &cluster.workers[0];
    let _w1 = &cluster.workers[1];
    let wid0 = cluster.worker_ids[0].clone();
    let wid1 = cluster.worker_ids[1].clone();
    let _t0 = cluster.pair_worker("film", 0).expect("pair w0");
    let _t1 = cluster.pair_worker("film", 1).expect("pair w1");
    wait_worker_idle(home, &wid0, Duration::from_secs(20), prop);
    wait_worker_idle(home, &wid1, Duration::from_secs(20), prop);

    kill_broker_hard(w0, prop);
    wait_worker_not_idle(home, &wid0, Duration::from_secs(15), prop);
    assert_eq!(
        admin_id(&w0.sb),
        (wid0.clone(), true),
        "{prop}: pairing persists on the offline worker before revocation"
    );

    let revoke = home.sb.ba(&["worker", "revoke", &wid0]).expect("revoke offline w0");
    revoke.assert_ok(prop);
    assert_eq!(revoke.stdout.trim(), format!("revoked {wid0}"));
    wait_worker_idle(home, &wid1, Duration::from_secs(15), prop);
    assert!(
        is_flock_held(&farm_path(&home.sb, "broker.lock")),
        "{prop}: paired sibling keeps home broker active"
    );

    let _resumed = w0.resume_worker(&[]).expect("resume offline-revoked w0");
    let mut last_paired = true;
    let mut last_lock_held = false;
    wait_until(
        Duration::from_secs(20),
        Duration::from_millis(100),
        "offline-revoked worker clears pairing",
        || {
            let (_, paired) = admin_id(&w0.sb);
            last_paired = paired;
            last_lock_held = is_flock_held(&farm_path(&w0.sb, "broker.lock"));
            !paired && !last_lock_held
        },
    )
    .unwrap_or_else(|e| {
        panic!(
            "{prop}: {e:#}: offline-revoked worker kept local pairing (paired={last_paired}, broker_lock_held={last_lock_held})\n{}",
            home.dump_logs()
        )
    });
    let status = home.status().expect("home status");
    assert!(
        farm_worker(&status, &wid0).is_none_or(|w| w["state"].as_str() != Some("idle")),
        "{prop}: offline-revoked worker appeared idle on home: {status}"
    );
    assert!(
        is_flock_held(&farm_path(&home.sb, "broker.lock")),
        "{prop}: sibling keeps home broker active"
    );
    wait_worker_idle(home, &wid1, Duration::from_secs(15), prop);
}

/// P-BB-22D-02-06: revoking one pending LAN invitation and one pending cloud
/// invitation by 32-hex invite id rejects those tickets while sibling invites
/// remain redeemable, and no ticket/token bytes are persisted anywhere.
#[test]
fn p_bb_22d_02_pending_invite_revocation_and_secret_redaction() {
    let prop = "P-BB-22D-02-06";
    let cluster = FarmCluster::new("t22-p02-06", 2).expect("invite revoke cluster");
    let home = &cluster.home;
    let w0 = &cluster.workers[0];
    let w1 = &cluster.workers[1];
    let wid0 = cluster.worker_ids[0].clone();
    let wid1 = cluster.worker_ids[1].clone();

    let (t_a, home_a, id_a) = host_for_worker(home, "film", &wid0, prop);
    let (t_b, home_b, id_b) = host_for_worker(home, "film", &wid1, prop);
    assert_eq!(home_a, home_b, "{prop}: home id stable");
    assert_ne!(t_a, t_b, "{prop}: distinct LAN tickets");
    assert_ne!(id_a, id_b, "{prop}: distinct LAN invite ids");

    let rev_a = home.sb.ba(&["worker", "revoke", &id_a]).expect("revoke LAN invite A");
    rev_a.assert_ok(prop);
    assert_eq!(rev_a.stdout.trim(), format!("revoked {id_a}"));
    assert!(
        is_flock_held(&farm_path(&home.sb, "broker.lock")),
        "{prop}: sibling LAN invite keeps home broker active"
    );

    let ja = join_stdin(w0, &t_a);
    ja.assert_err(prop);
    assert!(
        !ja.stdout.contains(&t_a) && !ja.stderr.contains(&t_a),
        "{prop}: revoked LAN ticket echoed: {}",
        ja.summary()
    );
    assert_eq!(admin_id(&w0.sb), (wid0.clone(), false));
    join_stdin(w1, &t_b).assert_ok(prop);
    wait_worker_idle(home, &wid1, Duration::from_secs(30), prop);
    assert_eq!(admin_id(&w1.sb), (wid1.clone(), true));

    let (id_c, tok_c) = mint_cloud(home, "film", 120, prop);
    let (id_d, tok_d) = mint_cloud(home, "film", 120, prop);
    assert_ne!(id_c, id_d, "{prop}: distinct cloud invite ids");
    assert_ne!(tok_c, tok_d, "{prop}: distinct cloud tokens");
    assert_eq!(inspect_invite(home, &id_c), "pending");
    assert_eq!(inspect_invite(home, &id_d), "pending");
    let rev_c = home.sb.ba(&["worker", "revoke", &id_c]).expect("revoke cloud invite C");
    rev_c.assert_ok(prop);
    assert_eq!(rev_c.stdout.trim(), format!("revoked {id_c}"));
    let gone = wait_invite_state(home, &id_c, Duration::from_secs(10), prop, |s| s == "gone");
    assert_eq!(gone, "gone", "{prop}: revoked cloud invite must be gone");
    assert_eq!(
        inspect_invite(home, &id_d),
        "pending",
        "{prop}: sibling cloud invite remains pending"
    );
    assert!(
        is_flock_held(&farm_path(&home.sb, "broker.lock")),
        "{prop}: sibling cloud invite keeps home broker active"
    );

    let cloud_c = FarmNode::new("t22-p02-06", "cloud-c").expect("cloud C node");
    let mut child_c =
        spawn_ephemeral(&cloud_c.sb, &tok_c, "cloud-c").expect("spawn revoked cloud ephemeral");
    assert_ephemeral_failed(&mut child_c, &tok_c, prop, "revoked cloud token");
    assert!(
        !trust_dir(&cloud_c).join("identity.key").exists()
            && !trust_dir(&cloud_c).join("workers.json").exists(),
        "{prop}: revoked cloud attempt must not persist identity/trust"
    );
    assert_eq!(inspect_invite(home, &id_c), "gone");
    assert_eq!(inspect_invite(home, &id_d), "pending");

    let cloud_d = FarmNode::new("t22-p02-06", "cloud-d").expect("cloud D node");
    let mut child_d =
        spawn_ephemeral(&cloud_d.sb, &tok_d, "cloud-d").expect("spawn sibling cloud ephemeral");
    let state = wait_invite_state(home, &id_d, Duration::from_secs(30), prop, |s| {
        s == "idle"
    });
    assert_eq!(state, "idle", "{prop}: sibling cloud invite must redeem");
    assert!(
        child_d.try_wait().is_none(),
        "{prop}: sibling cloud worker must stay alive:\n{}",
        child_d.stderr_text()
    );
    assert_eq!(inspect_invite(home, &id_c), "gone");

    assert_no_secrets(
        &[home, w0, w1, &cloud_c, &cloud_d],
        &[t_a.as_str(), t_b.as_str(), tok_c.as_str(), tok_d.as_str()],
        prop,
    );
    drop(child_c);
    child_d.kill_group();
}

struct MalformedEnv<'a> {
    home: &'a FarmNode,
    node: &'a FarmNode,
    invite_id: &'a str,
    token: &'a str,
    prop: &'a str,
}

struct Mutation {
    bytes: Vec<u8>,
    env_safe: bool,
}

fn mutate_cloud_token(token: &str, kind: u32, idx: usize) -> Mutation {
    let src = token.as_bytes();
    let body_len = src.len().saturating_sub(5).max(1);
    let body_pos = 5 + (idx % body_len);
    let mut env_safe = true;
    let bytes = match kind {
        0 => {
            let cut = idx % src.len();
            src[..cut].to_vec()
        }
        1 => {
            let mut b = src.to_vec();
            let slot = &mut b[body_pos];
            *slot = if *slot == b'a' { b'b' } else { b'a' };
            b
        }
        2 => token.to_ascii_uppercase().into_bytes(),
        3 => {
            let mut b = src.to_vec();
            b.remove(body_pos);
            b
        }
        4 => {
            let prefixes = ["bakuwrk", "bkt0_", "bkt_", "kt1_", "bkt1-"];
            let prefix = prefixes[idx % prefixes.len()];
            let body = &token[5..];
            format!("{prefix}{body}").into_bytes()
        }
        5 => match idx % 6 {
            0 => format!(" {token}").into_bytes(),
            1 => format!("{token} ").into_bytes(),
            2 => format!("\n{token}").into_bytes(),
            3 => {
                let mut b = src.to_vec();
                b.insert(body_pos, b'\n');
                b
            }
            4 => format!("\r{token}").into_bytes(),
            _ => {
                let mut b = src.to_vec();
                b.insert(body_pos, b'\r');
                b
            }
        },
        6 => {
            let mut b = src.to_vec();
            b.splice(body_pos..body_pos, "\u{00e9}".bytes());
            b
        }
        7 => {
            let filler = "a".repeat(8200);
            format!("bkt1_{filler}").into_bytes()
        }
        8 => Vec::new(),
        _ => {
            let controls = [0x00u8, 0x01, 0x09, 0x7f];
            let control = controls[idx % controls.len()];
            env_safe = control != 0;
            let mut b = src.to_vec();
            b.insert(body_pos, control);
            b
        }
    };
    Mutation { bytes, env_safe }
}

impl MalformedEnv<'_> {
    fn check(&self, kind: u32, idx: usize, use_env: bool) -> Result<(), String> {
        let prop = self.prop;
        let mutated = mutate_cloud_token(self.token, kind, idx);
        let via_env = use_env && mutated.env_safe;
        let out = if via_env {
            let text = std::str::from_utf8(&mutated.bytes)
                .map_err(|e| format!("{prop}: env mutation is not UTF-8: {e}"))?;
            self.node
                .sb
                .ba_env(
                    &["worker", "join", "--token", "--ephemeral"],
                    &[("BAKU_JOIN_TOKEN", Some(text))],
                )
                .map_err(|e| format!("{prop}: run ephemeral join via env: {e:#}"))?
        } else {
            let mut stdin = mutated.bytes.clone();
            stdin.push(b'\n');
            self.node
                .sb
                .ba_stdin(&["worker", "join", "--token", "--ephemeral"], &stdin)
                .map_err(|e| format!("{prop}: run ephemeral join via stdin: {e:#}"))?
        };
        if out.success() {
            return Err(format!(
                "{prop}: malformed token accepted (kind={kind}, idx={idx}, via_env={via_env}): {}",
                out.summary()
            ));
        }
        if out.signal().is_some() {
            return Err(format!(
                "{prop}: malformed token crashed (kind={kind}, idx={idx}, via_env={via_env}): {}",
                out.summary()
            ));
        }
        if out.stderr.contains("panicked at ") {
            return Err(format!(
                "{prop}: malformed token panicked (kind={kind}, idx={idx}): {}",
                out.summary()
            ));
        }
        if out.stdout.contains(self.token) || out.stderr.contains(self.token) {
            return Err(format!(
                "{prop}: malformed attempt echoed the original token (kind={kind}, idx={idx}, via_env={via_env}): {}",
                out.summary()
            ));
        }
        if mutated.bytes.len() >= 8 {
            let presented = String::from_utf8_lossy(&mutated.bytes);
            if out.stdout.contains(presented.as_ref()) || out.stderr.contains(presented.as_ref()) {
                return Err(format!(
                    "{prop}: malformed attempt echoed the presented mutation (kind={kind}, idx={idx}, via_env={via_env}): {}",
                    out.summary()
                ));
            }
        }
        if out.code == Some(2) {
            let envelope = out.err_json().map_err(|e| {
                format!(
                    "{prop}: exit 2 without JSON envelope (kind={kind}, idx={idx}): {e:#}\n{}",
                    out.summary()
                )
            })?;
            let code = envelope
                .pointer("/error/code")
                .and_then(|v| v.as_str())
                .unwrap_or("");
            if code != "VALIDATION_ERROR" {
                return Err(format!(
                    "{prop}: malformed token exit-2 error code {code:?} (kind={kind}, idx={idx}): {}",
                    out.summary()
                ));
            }
        }
        let trust = trust_dir(self.node);
        if trust.join("identity.key").exists() {
            return Err(format!(
                "{prop}: malformed attempt persisted identity.key (kind={kind}, idx={idx})"
            ));
        }
        if trust.join("workers.json").exists() {
            return Err(format!(
                "{prop}: malformed attempt persisted workers.json (kind={kind}, idx={idx})"
            ));
        }
        let held: Vec<PathBuf> = self
            .node
            .broker_lock_paths()
            .into_iter()
            .filter(|path| is_flock_held(path))
            .collect();
        if !held.is_empty() {
            return Err(format!(
                "{prop}: malformed attempt left a held broker lock (kind={kind}, idx={idx}): {held:?}"
            ));
        }
        for dir in node_scan_dirs(self.node) {
            let hits = find_files_containing(&dir, self.token.as_bytes());
            if !hits.is_empty() {
                return Err(format!(
                    "{prop}: malformed attempt persisted token bytes (kind={kind}, idx={idx}): {hits:?}"
                ));
            }
            if mutated.bytes.len() >= 8 {
                let hits = find_files_containing(&dir, &mutated.bytes);
                if !hits.is_empty() {
                    return Err(format!(
                        "{prop}: malformed attempt persisted mutation bytes (kind={kind}, idx={idx}): {hits:?}"
                    ));
                }
            }
        }
        let inspect = admin_cmd(&self.home.sb, &["inspect", self.invite_id]);
        if !inspect.success() {
            return Err(format!(
                "{prop}: inspect failed after malformed attempt (kind={kind}, idx={idx}): {}",
                inspect.summary()
            ));
        }
        let state = inspect.stdout.trim();
        if state != "pending" {
            return Err(format!(
                "{prop}: malformed attempt changed the live invite to {state:?} (kind={kind}, idx={idx}): {}",
                inspect.summary()
            ));
        }
        Ok(())
    }
}

/// P-BB-22D-02-07: property over malformed cloud tokens (truncation, hex flip,
/// uppercase, odd length, wrong prefix, whitespace/newline/CR, unicode,
/// oversized, empty, control characters) through env and stdin channels plus
/// invalid --lifetime values: every attempt exits non-zero without echoing the
/// token or mutation, leaves no persisted identity/trust/held lock, and the
/// original invitation stays pending and redeemable.
#[test]
fn p_bb_22d_02_pbt_malformed_cloud_token_rejection() {
    let prop = "P-BB-22D-02-07";
    let home = FarmNode::new("t22-p02-07", "home").expect("malformed token home");
    let (invite_id, token) = mint_cloud(&home, "film", 120, prop);
    assert_eq!(inspect_invite(&home, &invite_id), "pending");

    for bad in ["-1", "1h", "18446744073709551616", "1.5"] {
        let out = home
            .sb
            .ba_session("film", &["worker", "invite", "--lifetime", bad])
            .unwrap_or_else(|e| panic!("{prop}: bad lifetime {bad}: {e:#}"));
        out.assert_exit(&format!("{prop} lifetime {bad}"), 2);
        out.assert_no_legacy_error_codes(prop);
        assert!(
            out.stdout.trim().is_empty(),
            "{prop}: invalid lifetime {bad} emitted a token: {}",
            out.summary()
        );
        assert_eq!(
            inspect_invite(&home, &invite_id),
            "pending",
            "{prop}: invalid lifetime {bad} changed the live invite"
        );
    }

    let node = FarmNode::new("t22-p02-07", "w").expect("malformed token worker node");
    let env = MalformedEnv {
        home: &home,
        node: &node,
        invite_id: &invite_id,
        token: &token,
        prop,
    };

    let deterministic = [
        (0u32, 3usize, false),
        (0, 7, true),
        (1, 8, true),
        (2, 2, true),
        (3, 4, false),
        (4, 5, true),
        (5, 1, true),
        (5, 6, false),
        (5, 7, true),
        (5, 8, false),
        (5, 9, true),
        (5, 10, false),
        (5, 11, true),
        (6, 2, false),
        (7, 7, true),
        (8, 0, false),
        (9, 0, true),
        (9, 1, false),
        (9, 2, true),
        (9, 3, false),
        (9, 5, true),
    ];
    for (kind, idx, use_env) in deterministic {
        env.check(kind, idx, use_env)
            .unwrap_or_else(|message| panic!("{message}"));
    }

    let cases = gens::tuple((
        gens::u32_range(0..=9),
        gens::usize_range(0..=128),
        gens::bool(),
    ));
    bb_property(
        prop,
        12,
        cases,
        |_cx, (kind, idx, use_env)| -> Result<(), String> {
            env.check(kind, idx, use_env)?;
            Ok(())
        },
    )
    .check();

    assert_eq!(
        inspect_invite(&home, &invite_id),
        "pending",
        "{prop}: original invite must stay pending after all rejected attempts"
    );
    let final_node = FarmNode::new("t22-p02-07", "final").expect("final worker node");
    let mut final_child =
        spawn_ephemeral(&final_node.sb, &token, "final").expect("spawn final ephemeral");
    let state = wait_invite_state(&home, &invite_id, Duration::from_secs(30), prop, |s| {
        s == "idle"
    });
    assert_eq!(
        state, "idle",
        "{prop}: original invite must still be redeemable at the end"
    );
    assert!(
        final_child.try_wait().is_none(),
        "{prop}: redeemed worker must stay alive:\n{}",
        final_child.stderr_text()
    );
    assert!(
        !trust_dir(&final_node).join("identity.key").exists(),
        "{prop}: final ephemeral worker must not persist identity"
    );
    assert_no_secrets(&[&home, &final_node], &[token.as_str()], prop);
    final_child.kill_group();
}
