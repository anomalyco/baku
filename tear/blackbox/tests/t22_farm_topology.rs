//! T22: Farm topology — identity, pairing tickets, named grants, broker
//! revocation, crash/resume, dual-role layouts, invites, and isolated policy
//! contracts (zero internal Baku crate dependencies).
#![cfg(unix)]

use ba_tear_bb::locks::{is_flock_held, process_alive, wait_lock_gone};
use ba_tear_bb::{
    CmdOut, FarmCluster, FarmNode, Sandbox, SandboxOpts, bb_property, run_command, wait_path_gone,
    wait_until,
};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::collections::BTreeSet;
use std::fs;
use std::os::unix::fs::{MetadataExt, PermissionsExt};
use std::path::{Path, PathBuf};
use std::time::{Duration, SystemTime, UNIX_EPOCH};
use tear_pbt::prelude::*;

fn unix_now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .ok()
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

fn trust_dir(node: &FarmNode) -> PathBuf {
    node.sb.config_home.join("baku")
}

fn farm_path(sb: &Sandbox, name: &str) -> PathBuf {
    sb.runtime_dir.join("farm").join(name)
}

fn read_json(path: &Path) -> Value {
    let bytes = fs::read(path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
    serde_json::from_slice(&bytes).unwrap_or_else(|e| panic!("parse {}: {e}", path.display()))
}

fn read_trust(node: &FarmNode) -> Value {
    read_json(&trust_dir(node).join("workers.json"))
}

fn is_lower_hex(s: &str, len: usize) -> bool {
    s.len() == len
        && s.bytes()
            .all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase())
}

fn admin(sb: &Sandbox, args: &[&str]) -> CmdOut {
    let mut cmd = sb.daemon_cmd();
    cmd.arg("--farm-admin").args(args);
    run_command(cmd, None, Duration::from_secs(30))
        .unwrap_or_else(|e| panic!("spawn --farm-admin {args:?}: {e:#}"))
}

fn parse_admin_id(out: &CmdOut) -> (String, bool) {
    assert!(
        out.success() && !out.stderr.contains("panicked at "),
        "P-BB-22: --farm-admin id failed:\n{}",
        out.summary()
    );
    let mut words = out.stdout.split_whitespace();
    let id = words.next().unwrap_or_default().to_owned();
    let paired = match words.next() {
        None => false,
        Some("paired") => true,
        Some(other) => panic!(
            "P-BB-22: unexpected --farm-admin id token {other:?}: {}",
            out.summary()
        ),
    };
    assert!(
        words.next().is_none(),
        "P-BB-22: extra --farm-admin id tokens: {}",
        out.summary()
    );
    assert!(
        is_lower_hex(&id, 64),
        "P-BB-22: --farm-admin id must be 64 lowercase hex: {}",
        out.summary()
    );
    (id, paired)
}

fn admin_id(sb: &Sandbox) -> (String, bool) {
    parse_admin_id(&admin(sb, &["id"]))
}

fn host_ticket(node: &FarmNode, session: &str, worker_id: &str) -> CmdOut {
    node.sb
        .ba_session(session, &["worker", "host", worker_id])
        .expect("run ba worker host")
}

fn parse_host(out: &CmdOut) -> (String, String, u64) {
    let mut home_id = None;
    let mut invite_id = None;
    let mut expires = None;
    for line in out.stderr.lines() {
        let words: Vec<&str> = line.split_whitespace().collect();
        if words.len() >= 2 && words[0] == "home" && is_lower_hex(words[1], 64) {
            home_id = Some(words[1].to_owned());
        }
        if words.len() >= 5
            && words[0] == "invite"
            && words[2] == "expires"
            && words[3] == "at"
            && is_lower_hex(words[1], 32)
            && let Ok(seconds) = words[4].parse::<u64>()
        {
            invite_id = Some(words[1].to_owned());
            expires = Some(seconds);
        }
    }
    (
        home_id.expect("host stderr must report home <64hex>"),
        invite_id.expect("host stderr must report invite <32hex> expires at <unix>"),
        expires.expect("host stderr must report invite expiry seconds"),
    )
}

fn join_stdin(sb: &Sandbox, ticket: &str) -> CmdOut {
    let mut stdin = ticket.as_bytes().to_vec();
    stdin.push(b'\n');
    sb.ba_stdin(&["worker", "join", "-"], &stdin)
        .expect("run ba worker join -")
}

fn join_new_worker(
    home: &FarmNode,
    worker: &FarmNode,
    session: &str,
    wid: &str,
    prop: &str,
) -> (String, String, String) {
    let out = host_ticket(home, session, wid);
    out.assert_ok(prop);
    let ticket = out.stdout.trim().to_owned();
    assert!(
        !ticket.is_empty(),
        "{prop}: host must emit a ticket for a new worker"
    );
    let (home_id, invite_id, _) = parse_host(&out);
    let join = join_stdin(&worker.sb, &ticket);
    join.assert_ok(prop);
    (ticket, home_id, invite_id)
}

fn find_peer<'a>(state: &'a Value, id: &str) -> Option<&'a Value> {
    state
        .get("peers")?
        .as_array()?
        .iter()
        .find(|p| p.get("id").and_then(Value::as_str) == Some(id))
}

fn read_generation(home: &FarmNode, session: &str) -> Option<String> {
    let path = home
        .sb
        .runtime_dir
        .join("sessions/logical/.supervisor/generations")
        .join(session);
    let text = fs::read_to_string(path).ok()?;
    let trimmed = text.trim();
    let raw = trimmed.strip_prefix('+').unwrap_or(trimmed);
    if is_lower_hex(raw, 32) {
        Some(raw.to_owned())
    } else {
        None
    }
}

fn hex_bytes(text: &str) -> Option<Vec<u8>> {
    if !text.len().is_multiple_of(2) || !text.bytes().all(|b| b.is_ascii_hexdigit()) {
        return None;
    }
    text.as_bytes()
        .as_chunks::<2>().0.iter()
        .map(|pair| {
            let hi = (pair[0] as char).to_digit(16)? as u8;
            let lo = (pair[1] as char).to_digit(16)? as u8;
            Some((hi << 4) | lo)
        })
        .collect()
}

fn hex_lower(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &byte in bytes {
        out.push(HEX[(byte >> 4) as usize] as char);
        out.push(HEX[(byte & 0x0f) as usize] as char);
    }
    out
}

fn id_bytes(value: &Value) -> Option<Vec<u8>> {
    match value {
        Value::String(text) => hex_bytes(text),
        Value::Array(items) => items
            .iter()
            .map(|item| u8::try_from(item.as_u64()?).ok())
            .collect(),
        _ => None,
    }
}

/// The per-session grant id the daemon derives from the named binding in
/// `names-<scope>/sessions.json`: SHA-256(scope || nonce || session)[..16].
fn named_grant(home: &FarmNode, session: &str) -> Option<String> {
    let farm = home.sb.state_dir.join("farm");
    for entry in fs::read_dir(farm).ok()?.flatten() {
        let dir_name = entry.file_name().to_string_lossy().into_owned();
        let Some(scope_hex) = dir_name.strip_prefix("names-") else {
            continue;
        };
        if !entry.path().is_dir() {
            continue;
        }
        let scope = hex_bytes(scope_hex)?;
        if scope.len() != 32 {
            continue;
        }
        let bytes = fs::read(entry.path().join("sessions.json")).ok()?;
        let index: Value = serde_json::from_slice(&bytes).ok()?;
        let Some(binding) = index.get(session) else {
            continue;
        };
        let nonce = id_bytes(binding.get("nonce")?)?;
        if nonce.len() != 16 {
            continue;
        }
        let mut data = Vec::with_capacity(scope.len() + nonce.len() + session.len());
        data.extend_from_slice(&scope);
        data.extend_from_slice(&nonce);
        data.extend_from_slice(session.as_bytes());
        let digest = Sha256::digest(&data);
        return Some(hex_lower(&digest[..16]));
    }
    None
}

fn names_keys(home: &FarmNode) -> BTreeSet<String> {
    let farm = home.sb.state_dir.join("farm");
    let Ok(entries) = fs::read_dir(&farm) else {
        return BTreeSet::new();
    };
    for entry in entries.flatten() {
        let name = entry.file_name().to_string_lossy().into_owned();
        if name.starts_with("names-") && entry.path().is_dir() {
            let ok = fs::read(entry.path().join("sessions.json"))
                .ok()
                .and_then(|b| serde_json::from_slice::<Value>(&b).ok());
            if let Some(Value::Object(map)) = ok {
                return map.keys().cloned().collect();
            }
            return BTreeSet::new();
        }
    }
    BTreeSet::new()
}

fn wait_lock_held(path: &Path, timeout: Duration, prop: &str) {
    wait_until(
        timeout,
        Duration::from_millis(25),
        "farm broker lock held",
        || is_flock_held(path),
    )
    .unwrap_or_else(|e| panic!("{prop}: {e:#} ({})", path.display()));
}

fn wait_lock_released(path: &Path, timeout: Duration, prop: &str) {
    assert!(
        wait_lock_gone(path, timeout),
        "{prop}: lock {} still held after {timeout:?}",
        path.display()
    );
}

fn wait_worker_idle(home: &FarmNode, wid: &str, prop: &str, timeout: Duration) {
    home.wait_status(timeout, &format!("worker {wid} idle"), |st| {
        st.pointer("/farm/workers")
            .and_then(Value::as_array)
            .is_some_and(|arr| {
                arr.iter().any(|w| {
                    w.get("id").and_then(Value::as_str) == Some(wid)
                        && w.get("state").and_then(Value::as_str) == Some("idle")
                })
            })
    })
    .unwrap_or_else(|e| panic!("{prop}: {e:#}"));
}

fn wait_worker_not_idle(home: &FarmNode, wid: &str, prop: &str, timeout: Duration) {
    home.wait_status(timeout, &format!("worker {wid} not idle"), |st| {
        st.pointer("/farm/workers")
            .and_then(Value::as_array)
            .is_some_and(|arr| {
                arr.iter().any(|w| {
                    w.get("id").and_then(Value::as_str) == Some(wid)
                        && w.get("state").and_then(Value::as_str) != Some("idle")
                })
            })
    })
    .unwrap_or_else(|e| panic!("{prop}: {e:#}"));
}

fn walk_files(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let Ok(kind) = entry.file_type() else {
            continue;
        };
        let path = entry.path();
        if kind.is_dir() {
            walk_files(&path, out);
        } else if kind.is_file() {
            out.push(path);
        }
    }
}

fn assert_no_file_contains(dir: &Path, needle: &[u8], prop: &str) {
    let mut files = Vec::new();
    walk_files(dir, &mut files);
    for path in files {
        let Ok(bytes) = fs::read(&path) else {
            continue;
        };
        if bytes.len() >= needle.len() && bytes.windows(needle.len()).any(|w| w == needle) {
            panic!(
                "{prop}: secret ticket bytes persisted in {}",
                path.display()
            );
        }
    }
}

fn assert_no_login_service(home_dir: &Path, prop: &str) {
    let mut files = Vec::new();
    walk_files(home_dir, &mut files);
    for path in files {
        let name = path
            .file_name()
            .and_then(std::ffi::OsStr::to_str)
            .unwrap_or_default();
        assert!(
            !name.contains("baku-farm") && !name.contains("dev.baku.farm"),
            "{prop}: login service artefact written under isolated HOME: {}",
            path.display()
        );
    }
    let systemd = home_dir.join(".config/systemd/user");
    assert!(
        !systemd.join("baku-farm-home.service").exists()
            && !systemd.join("baku-farm-worker.service").exists(),
        "{prop}: farm login unit installed under isolated HOME"
    );
}

/// P-BB-22-1: 64-hex identity generation, 0700/0600 trust-store permissions,
/// 86-byte keyed identity persistence across executable path replacement, and
/// fail-closed corruption/missing-key handling (never regenerates a key).
#[test]
fn p_bb_22_1_identity_generation_persistence_and_permissions() {
    let node = FarmNode::new("t22-id", "node").expect("farm node");
    let td = trust_dir(&node);
    assert!(
        !td.join("identity.key").exists(),
        "P-BB-22-1: identity.key must not exist before any farm operation"
    );

    let id1 = node.id().expect("initial farm-admin id");
    assert!(
        is_lower_hex(&id1, 64),
        "P-BB-22-1: identity must be 64 lowercase hex: {id1:?}"
    );

    let key_path = td.join("identity.key");
    let key_meta = fs::symlink_metadata(&key_path).expect("identity.key metadata");
    assert!(
        key_meta.file_type().is_file(),
        "P-BB-22-1: key must be a regular file"
    );
    assert_eq!(
        key_meta.permissions().mode() & 0o777,
        0o600,
        "P-BB-22-1: identity.key must be 0600"
    );
    assert_eq!(
        key_meta.nlink(),
        1,
        "P-BB-22-1: identity.key must have one link"
    );
    assert_eq!(
        key_meta.len(),
        86,
        "P-BB-22-1: identity.key must be 86 bytes"
    );
    let key = fs::read(&key_path).expect("read identity.key");
    assert_eq!(
        &key[..22],
        b"baku.farm.identity.v1\n",
        "P-BB-22-1: identity key header"
    );
    let digest = Sha256::digest(&key[..54]);
    assert_eq!(
        &key[54..],
        digest.as_slice(),
        "P-BB-22-1: identity key trailing SHA-256 must cover header+secret"
    );

    let dir_meta = fs::symlink_metadata(&td).expect("trust dir metadata");
    assert!(
        dir_meta.file_type().is_dir(),
        "P-BB-22-1: trust base must be a directory"
    );
    assert_eq!(
        dir_meta.permissions().mode() & 0o777,
        0o700,
        "P-BB-22-1: trust dir must be 0700"
    );
    for name in ["lock", "workers.json"] {
        let meta = fs::symlink_metadata(td.join(name)).unwrap_or_else(|e| panic!("{name}: {e}"));
        assert_eq!(
            meta.permissions().mode() & 0o777,
            0o600,
            "P-BB-22-1: {name} must be 0600"
        );
        assert_eq!(meta.nlink(), 1, "P-BB-22-1: {name} must have one link");
    }
    let state = read_trust(&node);
    assert_eq!(state["v"].as_u64(), Some(1), "P-BB-22-1: store version");
    assert_eq!(
        state["role"].as_str(),
        Some("worker"),
        "P-BB-22-1: fresh admin id opens worker role"
    );
    assert_eq!(state["self_id"].as_str(), Some(id1.as_str()));
    assert_eq!(state["epoch"].as_u64(), Some(1));
    assert!(state["peers"].as_array().is_some_and(Vec::is_empty));
    assert!(state["invites"].as_array().is_some_and(Vec::is_empty));
    assert!(state["pending_home"].is_null());
    for entry in fs::read_dir(&td).expect("read trust dir").flatten() {
        let name = entry.file_name().to_string_lossy().into_owned();
        assert!(
            !name.ends_with(".tmp") && !name.starts_with('.'),
            "P-BB-22-1: unexpected residue {name:?} in trust dir"
        );
    }

    assert_eq!(
        node.id().expect("repeat id"),
        id1,
        "P-BB-22-1: identity must persist"
    );
    assert_eq!(fs::read(&key_path).expect("key bytes"), key);

    // Replacing the executable path (symlinked bin dir) must not change identity
    // or rewrite the key: both come from XDG_CONFIG_HOME, not the binary folder.
    let alt_dir = node.sb.root.join("alt-bin");
    fs::create_dir_all(&alt_dir).expect("alt bin dir");
    let alt_daemon = alt_dir.join("ba");
    std::os::unix::fs::symlink(&node.sb.bins.daemon, &alt_daemon).expect("symlink ba");
    let mut cmd = node.sb.command(&alt_daemon);
    cmd.args(["daemon", "serve", "--farm-admin", "id"]);
    let alt_out = run_command(cmd, None, Duration::from_secs(30)).expect("run alt daemon");
    alt_out.assert_ok("P-BB-22-1");
    assert_eq!(
        alt_out.stdout.trim(),
        id1,
        "P-BB-22-1: replaced executable path must reuse the same identity"
    );
    assert_eq!(fs::read(&key_path).expect("key bytes"), key);

    // Corrupt checksum must fail closed and never rewrite identity.key.
    let mut bad = key.clone();
    bad[5] ^= 0x01;
    fs::write(&key_path, &bad).expect("write corrupt key");
    let corrupt = admin(&node.sb, &["id"]);
    corrupt.assert_err("P-BB-22-1");
    assert!(
        corrupt.stdout.trim().is_empty(),
        "P-BB-22-1: corrupt key must not print an identity: {}",
        corrupt.summary()
    );
    assert_eq!(
        fs::read(&key_path).expect("corrupt key bytes"),
        bad,
        "P-BB-22-1: corrupt key must never be regenerated"
    );

    // Restoring the key works; deleting it while workers.json exists must refuse
    // to mint a replacement identity.
    fs::write(&key_path, &key).expect("restore key");
    assert_eq!(node.id().expect("restored identity"), id1);
    fs::remove_file(&key_path).expect("remove key");
    let missing = admin(&node.sb, &["id"]);
    missing.assert_err("P-BB-22-1");
    assert!(
        !key_path.exists(),
        "P-BB-22-1: a missing key beside an existing store must not be recreated"
    );
}

/// P-BB-22-2: pairing via `ba worker host` + `ba worker join -` for two workers;
/// one-line signed ticket shape/expiry; trust state (paired_at, grants, digest
/// only, no raw ticket persisted); both workers reach idle.
#[test]
fn p_bb_22_2_pairing_two_workers_ticket_contract_and_trust_state() {
    let cluster = FarmCluster::new("t22-pair", 2).expect("pair cluster");
    let home = &cluster.home;
    let w0 = &cluster.workers[0];
    let w1 = &cluster.workers[1];
    let wid0 = cluster.worker_ids[0].clone();
    let wid1 = cluster.worker_ids[1].clone();
    assert_ne!(
        wid0, wid1,
        "P-BB-22-2: workers must have distinct identities"
    );
    assert!(is_lower_hex(&wid0, 64) && is_lower_hex(&wid1, 64));

    let before = unix_now();
    let out = host_ticket(home, "film", &wid0);
    out.assert_ok("P-BB-22-2");
    let after = unix_now();
    let ticket = out.stdout.trim().to_owned();
    assert_eq!(
        out.stdout.lines().count(),
        1,
        "P-BB-22-2: host ticket must be exactly one line: {}",
        out.summary()
    );
    assert!(
        ticket.starts_with("bakuwrk"),
        "P-BB-22-2: ticket must carry the LAN kind prefix"
    );
    assert!(
        ticket.len() <= 8192,
        "P-BB-22-2: ticket must be <= 8192 bytes"
    );
    assert!(
        ticket.bytes().all(|b| b.is_ascii_graphic()),
        "P-BB-22-2: ticket must be graphic ASCII with no whitespace"
    );
    let (home_id, invite_id, expires) = parse_host(&out);
    assert!(is_lower_hex(&home_id, 64), "P-BB-22-2: home id");
    assert!(is_lower_hex(&invite_id, 32), "P-BB-22-2: invite id");
    assert!(
        expires >= before.saturating_add(290) && expires <= after.saturating_add(310),
        "P-BB-22-2: expiry {expires} must be ~now+300 (now {before}..{after})"
    );

    let td = trust_dir(home);
    let state = read_trust(home);
    assert_eq!(state["role"].as_str(), Some("home"));
    assert_eq!(state["self_id"].as_str(), Some(home_id.as_str()));
    let invites = state["invites"].as_array().expect("invites array");
    assert_eq!(invites.len(), 1, "P-BB-22-2: one pending invite");
    assert_eq!(invites[0]["id"].as_str(), Some(invite_id.as_str()));
    assert_eq!(invites[0]["expires_at"].as_u64(), Some(expires));
    let digest = invites[0]["token_digest"].as_str().expect("token digest");
    assert!(
        is_lower_hex(digest, 64),
        "P-BB-22-2: digest must be 64 lowercase hex"
    );
    assert!(
        read_generation(home, "film").is_some(),
        "P-BB-22-2: host creates session generation"
    );
    let film_grant = named_grant(home, "film").expect("named grant for film");
    assert_eq!(
        invites[0]["grant"].as_str(),
        Some(film_grant.as_str()),
        "P-BB-22-2: invite carries the named session grant"
    );
    assert_eq!(
        names_keys(home),
        BTreeSet::from(["film".to_owned()]),
        "P-BB-22-2: names index records the hosted session"
    );
    for dir in [
        home.sb.config_home.clone(),
        home.sb.state_dir.clone(),
        home.sb.runtime_dir.clone(),
    ] {
        assert_no_file_contains(&dir, ticket.as_bytes(), "P-BB-22-2");
    }

    // Join via private stdin pipe; CRLF and trailing bytes after the first line
    // are tolerated by the bounded single-line reader.
    let mut stdin = ticket.as_bytes().to_vec();
    stdin.extend_from_slice(b"\r\nTRAILING-IGNORED\n");
    let join = w0
        .sb
        .ba_stdin(&["worker", "join", "-"], &stdin)
        .expect("join run");
    join.assert_ok("P-BB-22-2");
    assert!(
        join.stderr.contains(&format!("home {home_id}")),
        "P-BB-22-2: join must report home id for out-of-band compare: {}",
        join.summary()
    );
    assert!(
        join.stderr.lines().any(|l| l.trim() == wid0),
        "P-BB-22-2: join must report this worker's public id: {}",
        join.summary()
    );

    for dir in [
        w0.sb.config_home.clone(),
        w0.sb.state_dir.clone(),
        w0.sb.runtime_dir.clone(),
    ] {
        assert_no_file_contains(&dir, ticket.as_bytes(), "P-BB-22-2");
    }

    let wstate = read_trust(w0);
    assert_eq!(wstate["role"].as_str(), Some("worker"));
    assert_eq!(wstate["self_id"].as_str(), Some(wid0.as_str()));
    let wpeer = find_peer(&wstate, &home_id).expect("worker paired home record");
    assert!(
        wpeer["paired_at"].as_u64().is_some(),
        "P-BB-22-2: worker paired_at"
    );
    assert!(wpeer["grants"].as_array().is_some_and(Vec::is_empty));
    assert!(wpeer["revoked_at"].is_null());
    assert!(wstate["pending_home"].is_null());
    let (id_line, paired) = admin_id(&w0.sb);
    assert_eq!(id_line, wid0);
    assert!(
        paired,
        "P-BB-22-2: --farm-admin id must report paired after join"
    );

    let state2 = read_trust(home);
    let peer = find_peer(&state2, &wid0).expect("redeemed peer record");
    assert!(peer["paired_at"].as_u64().is_some());
    assert_eq!(peer["grants"], json!([film_grant.clone()]));
    assert!(peer["revoked_at"].is_null());
    assert!(state2["invites"].as_array().is_some_and(Vec::is_empty));
    assert!(
        !path_has_bytes(&td, ticket.as_bytes()),
        "P-BB-22-2: home trust dir must never persist the raw ticket"
    );

    // Second worker, same session.
    let (ticket1, home1, _) = join_new_worker(home, w1, "film", &wid1, "P-BB-22-2");
    assert_ne!(
        ticket1, ticket,
        "P-BB-22-2: each worker needs its own ticket"
    );
    assert_eq!(home1, home_id);
    assert!(ticket1.starts_with("bakuwrk"));
    wait_worker_idle(home, &wid0, "P-BB-22-2", Duration::from_secs(20));
    wait_worker_idle(home, &wid1, "P-BB-22-2", Duration::from_secs(20));

    let state3 = read_trust(home);
    assert_eq!(
        find_peer(&state3, &wid0).expect("peer0")["grants"],
        json!([film_grant])
    );
    assert_eq!(
        find_peer(&state3, &wid1).expect("peer1")["grants"],
        json!([film_grant])
    );
    assert!(is_flock_held(&farm_path(&home.sb, "broker.lock")));
    assert!(is_flock_held(&farm_path(&w0.sb, "broker.lock")));
    assert!(is_flock_held(&farm_path(&w1.sb, "broker.lock")));
}

fn path_has_bytes(dir: &Path, needle: &[u8]) -> bool {
    let mut files = Vec::new();
    walk_files(dir, &mut files);
    files.iter().any(|path| {
        fs::read(path).ok().is_some_and(|bytes| {
            bytes.len() >= needle.len() && bytes.windows(needle.len()).any(|w| w == needle)
        })
    })
}

/// P-BB-22-3: re-hosting an already-trusted worker emits no ticket; per-session
/// named grants are isolated; unhost removes only the named grant while the
/// pairing survives; unhosting the last grant stops the home broker and
/// re-hosting restarts it with the worker returning idle.
#[test]
fn p_bb_22_3_rehost_second_session_and_unhost_isolation() {
    let cluster = FarmCluster::new("t22-grant", 1).expect("grant cluster");
    let home = &cluster.home;
    let worker = &cluster.workers[0];
    let wid = cluster.worker_ids[0].clone();
    let (_ticket, _home_id, _) = join_new_worker(home, worker, "film", &wid, "P-BB-22-3");
    wait_worker_idle(home, &wid, "P-BB-22-3", Duration::from_secs(20));
    let gen_film = read_generation(home, "film").expect("film generation");
    let grant_film = named_grant(home, "film").expect("film named grant");

    let re = host_ticket(home, "film", &wid);
    re.assert_ok("P-BB-22-3");
    assert!(
        re.stdout.trim().is_empty(),
        "P-BB-22-3: re-hosting an already-trusted worker must emit an empty ticket: {}",
        re.summary()
    );
    assert!(
        !re.stderr.contains("bakuwrk"),
        "P-BB-22-3: re-host must not emit ticket material"
    );
    assert!(
        re.stderr.contains("already trusted"),
        "P-BB-22-3: CLI must note the worker was already trusted: {}",
        re.summary()
    );
    let state = read_trust(home);
    assert_eq!(
        find_peer(&state, &wid).expect("peer")["grants"],
        json!([grant_film])
    );
    assert_eq!(names_keys(home), BTreeSet::from(["film".to_owned()]));

    // A different session is not granted: unhost must be rejected without state change.
    let bad = home
        .sb
        .ba_session("second", &["worker", "unhost", &wid])
        .expect("unhost second");
    bad.assert_err("P-BB-22-3");
    assert!(
        bad.stdout.trim().is_empty(),
        "P-BB-22-3: failed unhost stdout"
    );
    assert!(
        bad.stderr.contains("not hosted for session 'second'"),
        "P-BB-22-3: rejection must name the ungranted session: {}",
        bad.summary()
    );
    assert_eq!(read_generation(home, "second"), None);
    let state = read_trust(home);
    assert_eq!(
        find_peer(&state, &wid).expect("peer")["grants"],
        json!([grant_film])
    );
    assert_eq!(names_keys(home), BTreeSet::from(["film".to_owned()]));

    // Hosting a second session for the already-paired worker grants locally with no ticket.
    let second = host_ticket(home, "second", &wid);
    second.assert_ok("P-BB-22-3");
    assert!(
        second.stdout.trim().is_empty(),
        "P-BB-22-3: second session for a paired worker must not issue a ticket: {}",
        second.summary()
    );
    assert!(second.stderr.contains("already trusted"));
    let gen_second = read_generation(home, "second").expect("second generation");
    assert_ne!(gen_second, gen_film);
    let grant_second = named_grant(home, "second").expect("second named grant");
    assert_ne!(grant_second, grant_film);
    let state = read_trust(home);
    let grants: BTreeSet<String> = find_peer(&state, &wid).expect("peer")["grants"]
        .as_array()
        .expect("grants")
        .iter()
        .map(|v| v.as_str().expect("grant hex").to_owned())
        .collect();
    assert_eq!(
        grants,
        BTreeSet::from([grant_film, grant_second.clone()]),
        "P-BB-22-3: both named grants persisted"
    );
    assert_eq!(
        names_keys(home),
        BTreeSet::from(["film".to_owned(), "second".to_owned()])
    );

    // Unhost one session only: the pairing and the other grant survive.
    let un = home
        .sb
        .ba_session("film", &["worker", "unhost", &wid])
        .expect("unhost film");
    un.assert_ok("P-BB-22-3");
    assert!(un.stdout.contains(&format!("unhosted {wid} from film")));
    let state = read_trust(home);
    assert_eq!(
        find_peer(&state, &wid).expect("peer")["grants"],
        json!([grant_second])
    );
    assert_eq!(names_keys(home), BTreeSet::from(["second".to_owned()]));
    let (id_line, paired) = admin_id(&worker.sb);
    assert_eq!(id_line, wid);
    assert!(paired, "P-BB-22-3: unhost keeps pairing");
    assert!(is_flock_held(&farm_path(&home.sb, "broker.lock")));

    // Unhost the last grant: pairing survives, the home broker stops.
    let un2 = home
        .sb
        .ba_session("second", &["worker", "unhost", &wid])
        .expect("unhost second");
    un2.assert_ok("P-BB-22-3");
    wait_lock_released(
        &farm_path(&home.sb, "broker.lock"),
        Duration::from_secs(10),
        "P-BB-22-3",
    );
    wait_path_gone(&farm_path(&home.sb, "admin.sock"), Duration::from_secs(5))
        .expect("admin socket withdrawn after last unhost");
    let state = read_trust(home);
    let peer = find_peer(&state, &wid).expect("peer retained");
    assert!(
        peer["paired_at"].as_u64().is_some(),
        "P-BB-22-3: pairing survives unhost"
    );
    assert!(peer["grants"].as_array().is_some_and(Vec::is_empty));
    assert!(peer["revoked_at"].is_null());
    assert!(names_keys(home).is_empty());
    let (id_line, paired) = admin_id(&worker.sb);
    assert_eq!(id_line, wid);
    assert!(
        paired,
        "P-BB-22-3: pairing survives unhosting every session"
    );

    // Re-host after the broker stopped: no ticket, broker restarts, worker reconnects.
    let re2 = host_ticket(home, "film", &wid);
    re2.assert_ok("P-BB-22-3");
    assert!(
        re2.stdout.trim().is_empty(),
        "P-BB-22-3: re-host after unhost must not issue a ticket: {}",
        re2.summary()
    );
    wait_lock_held(
        &farm_path(&home.sb, "broker.lock"),
        Duration::from_secs(10),
        "P-BB-22-3",
    );
    wait_worker_idle(home, &wid, "P-BB-22-3", Duration::from_secs(25));
    let state = read_trust(home);
    let rehost_grant = named_grant(home, "film").expect("rehosted film named grant");
    assert_eq!(
        find_peer(&state, &wid).expect("peer")["grants"],
        json!([rehost_grant])
    );
    assert_eq!(names_keys(home), BTreeSet::from(["film".to_owned()]));
}

/// P-BB-22-4: revoking a worker removes every grant, leaves a tombstone, stops
/// the home broker and disables the farm flag; revoking the home on the worker
/// clears its pairing and stops the worker broker; unknown ids fail cleanly.
#[test]
fn p_bb_22_4_revoke_stops_brokers_and_removes_access() {
    let cluster = FarmCluster::new("t22-revoke", 1).expect("revoke cluster");
    let home = &cluster.home;
    let worker = &cluster.workers[0];
    let wid = cluster.worker_ids[0].clone();
    let (_ticket, home_id, _) = join_new_worker(home, worker, "film", &wid, "P-BB-22-4");
    wait_worker_idle(home, &wid, "P-BB-22-4", Duration::from_secs(20));

    let unknown = "0".repeat(64);
    let bad = home
        .sb
        .ba(&["worker", "revoke", &unknown])
        .expect("revoke unknown");
    bad.assert_err("P-BB-22-4");
    assert!(
        bad.stderr.contains("unknown worker"),
        "P-BB-22-4: unknown revoke must report the unknown id: {}",
        bad.summary()
    );
    assert_eq!(
        find_peer(&read_trust(home), &wid).expect("peer")["grants"]
            .as_array()
            .map(Vec::len),
        Some(1)
    );

    let rev = home
        .sb
        .ba(&["worker", "revoke", &wid])
        .expect("revoke worker");
    rev.assert_ok("P-BB-22-4");
    assert_eq!(rev.stdout.trim(), format!("revoked {wid}"));
    wait_lock_released(
        &farm_path(&home.sb, "broker.lock"),
        Duration::from_secs(10),
        "P-BB-22-4",
    );
    wait_path_gone(&farm_path(&home.sb, "admin.sock"), Duration::from_secs(5))
        .expect("home admin socket withdrawn on last revoke");

    let state = read_trust(home);
    let peer = find_peer(&state, &wid).expect("revocation tombstone kept");
    assert!(
        peer["revoked_at"].as_u64().is_some(),
        "P-BB-22-4: tombstone"
    );
    assert!(peer["paired_at"].is_null());
    assert!(peer["grants"].as_array().is_some_and(Vec::is_empty));
    assert!(names_keys(home).is_empty());
    let cfg = read_json(&trust_dir(home).join("config.json"));
    assert!(
        cfg.get("farm").is_none_or(|v| v == &Value::Bool(false)),
        "P-BB-22-4: farm flag disabled after last revoke: {cfg}"
    );

    // Revoking a connected worker on home automatically propagates revocation
    // and stops the worker broker (per `ba guide farm`).
    wait_lock_released(
        &farm_path(&worker.sb, "broker.lock"),
        Duration::from_secs(10),
        "P-BB-22-4",
    );
    wait_path_gone(&farm_path(&worker.sb, "admin.sock"), Duration::from_secs(5))
        .expect("worker admin socket withdrawn on revoke");
    let wstate = read_trust(worker);
    let wpeer = find_peer(&wstate, &home_id).expect("worker tombstone");
    assert!(wpeer["revoked_at"].as_u64().is_some());
    assert!(wpeer["paired_at"].is_null());
    let (id_line, paired) = admin_id(&worker.sb);
    assert_eq!(id_line, wid);
    assert!(!paired, "P-BB-22-4: worker unpaired after revoking home");
    let wcfg = read_json(&trust_dir(worker).join("config.json"));
    assert!(
        wcfg.get("farm").is_none_or(|v| v == &Value::Bool(false)),
        "P-BB-22-4: worker farm flag disabled: {wcfg}"
    );
}

/// P-BB-22-5: tampering any byte/offset of a live signed ticket, extending or
/// truncating it, or presenting it to a different worker identity is rejected
/// before trust changes, and the ticket is never echoed in any error output.
#[test]
fn p_bb_22_5_tampered_and_misbound_tickets_rejected_without_leak() {
    let cluster = FarmCluster::new("t22-tamper", 2).expect("tamper cluster");
    let home = &cluster.home;
    let w0 = &cluster.workers[0];
    let w1 = &cluster.workers[1];
    let wid0 = cluster.worker_ids[0].clone();
    let wid1 = cluster.worker_ids[1].clone();
    let cases = gens::tuple((
        gens::usize_range(0..=300),
        gens::u32_range(0..=3),
        gens::u32_range(0..=1),
    ));
    bb_property("P-BB-22-5", 8, cases, |_cx, (idx, damage, target)| {
        let host_out = host_ticket(home, "film", &wid0);
        prop_assert!(
            host_out.success(),
            "P-BB-22-5: host failed: {}",
            host_out.summary()
        );
        let ticket = host_out.stdout.trim().to_owned();
        prop_assert!(ticket.starts_with("bakuwrk"), "P-BB-22-5: bad ticket shape");
        let mut bytes = ticket.clone().into_bytes();
        let mutated: String = match damage {
            0 => {
                let cut = idx % bytes.len();
                bytes.truncate(cut);
                String::from_utf8(bytes).expect("ascii prefix")
            }
            1 => {
                let at = idx % bytes.len();
                bytes[at] = if bytes[at] == b'a' { b'b' } else { b'a' };
                String::from_utf8(bytes).expect("ascii substitution")
            }
            2 => {
                bytes.push(b'a');
                String::from_utf8(bytes).expect("ascii extension")
            }
            _ => {
                let at = idx % (bytes.len() + 1);
                bytes.insert(at, b'7');
                String::from_utf8(bytes).expect("ascii insertion")
            }
        };
        let mut stdin = mutated.as_bytes().to_vec();
        stdin.push(b'\n');
        let (worker, target_id) = if target == 0 { (w0, &wid0) } else { (w1, &wid1) };
        let out = worker
            .sb
            .ba_stdin(&["worker", "join", "-"], &stdin)
            .expect("join tampered");
        prop_assert!(
            !out.success(),
            "P-BB-22-5: tampered/misbound ticket accepted (idx={idx}, damage={damage}, target={target}): {}",
            out.summary()
        );
        prop_assert!(
            !out.stderr.contains("panicked at ") && out.signal().is_none(),
            "P-BB-22-5: rejection crashed: {}",
            out.summary()
        );
        prop_assert!(
            !out.stdout.contains(&ticket) && !out.stderr.contains(&ticket),
            "P-BB-22-5: original ticket echoed in output: {}",
            out.summary()
        );
        if mutated.len() >= 8 {
            prop_assert!(
                !out.stdout.contains(&mutated) && !out.stderr.contains(&mutated),
                "P-BB-22-5: presented ticket echoed in output: {}",
                out.summary()
            );
        }
        let (line, paired) = admin_id(&worker.sb);
        prop_assert_eq!(line, target_id.clone(), "P-BB-22-5: target identity changed");
        prop_assert!(
            !paired,
            "P-BB-22-5: rejected ticket changed worker pairing state: {}",
            out.summary()
        );
        let state = read_trust(home);
        let admitted = find_peer(&state, target_id).is_some_and(|p| {
            p["revoked_at"].is_null() && p["paired_at"].as_u64().is_some()
        });
        prop_assert!(
            !admitted,
            "P-BB-22-5: rejected ticket admitted a worker: {}",
            out.summary()
        );
    })
    .check();
}

/// P-BB-22-6: a consumed ticket cannot be replayed; malformed tickets, ticket
/// bytes in argv, bearer tokens in argv, non-ASCII/empty/oversized stdin, and
/// malformed host/unhost/revoke ids are rejected with exit 2 and never echoed.
#[test]
fn p_bb_22_6_replayed_and_malformed_ticket_inputs_rejected() {
    let cluster = FarmCluster::new("t22-replay", 1).expect("replay cluster");
    let home = &cluster.home;
    let worker = &cluster.workers[0];
    let wid = cluster.worker_ids[0].clone();
    let (ticket, home_id, _) = join_new_worker(home, worker, "film", &wid, "P-BB-22-6");
    wait_worker_idle(home, &wid, "P-BB-22-6", Duration::from_secs(20));

    let replay = join_stdin(&worker.sb, &ticket);
    replay.assert_err("P-BB-22-6");
    assert!(
        !replay.stdout.contains(&ticket) && !replay.stderr.contains(&ticket),
        "P-BB-22-6: replayed ticket echoed: {}",
        replay.summary()
    );
    let state = read_trust(home);
    assert_eq!(
        find_peer(&state, &wid).expect("peer")["grants"]
            .as_array()
            .map(Vec::len),
        Some(1),
        "P-BB-22-6: replay must not add grants"
    );
    let wstate = read_trust(worker);
    assert!(
        find_peer(&wstate, &home_id).expect("home peer")["paired_at"]
            .as_u64()
            .is_some()
    );

    let argv_ticket = worker
        .sb
        .ba(&["worker", "join", &ticket])
        .expect("argv ticket");
    argv_ticket.assert_exit("P-BB-22-6", 2);
    assert!(argv_ticket.stdout.trim().is_empty());
    assert!(
        !argv_ticket.stdout.contains(&ticket) && !argv_ticket.stderr.contains(&ticket),
        "P-BB-22-6: ticket in argv echoed: {}",
        argv_ticket.summary()
    );

    let secret = "super-secret-token-value";
    let argv_token = worker
        .sb
        .ba(&["--token", secret, "worker", "join", "-"])
        .expect("argv token");
    argv_token.assert_exit("P-BB-22-6", 2);
    assert!(
        !argv_token.stdout.contains(secret) && !argv_token.stderr.contains(secret),
        "P-BB-22-6: bearer token echoed: {}",
        argv_token.summary()
    );

    let non_hex_64 = format!("{}zz", "a".repeat(62));
    let bad_ids = vec![
        "abc".to_owned(),
        "a".repeat(63),
        "g".repeat(64),
        "a".repeat(65),
        "a".repeat(31),
        non_hex_64,
    ];
    for bad in &bad_ids {
        let host = home
            .sb
            .ba_session("film", &["worker", "host", bad])
            .expect("bad host");
        host.assert_exit("P-BB-22-6", 2);
        assert!(host.stdout.trim().is_empty());
        assert!(
            !host.stderr.contains(bad),
            "P-BB-22-6: malformed id echoed: {}",
            host.summary()
        );
        let unhost = home
            .sb
            .ba_session("film", &["worker", "unhost", bad])
            .expect("bad unhost");
        unhost.assert_exit("P-BB-22-6", 2);
        let revoke = worker
            .sb
            .ba(&["worker", "revoke", bad])
            .expect("bad revoke");
        revoke.assert_exit("P-BB-22-6", 2);
    }
    let bad_session = home
        .sb
        .ba_session("../bad", &["worker", "host", &wid])
        .expect("bad session");
    bad_session.assert_exit("P-BB-22-6", 2);

    for (label, input) in [
        ("empty", Vec::new()),
        ("spaces", b"secret ticket value 9f3c1b7e".to_vec()),
        ("non-ascii", "ticket-\u{00e9}".as_bytes().to_vec()),
        ("too-long", vec![b'a'; 8193]),
        ("max-len", vec![b'a'; 8192]),
    ] {
        let mut stdin = input.clone();
        stdin.push(b'\n');
        let out = worker
            .sb
            .ba_stdin(&["worker", "join", "-"], &stdin)
            .unwrap_or_else(|e| panic!("P-BB-22-6 {label}: {e:#}"));
        out.assert_err(&format!("P-BB-22-6 {label}"));
        assert!(
            out.stdout.trim().is_empty(),
            "P-BB-22-6 {label}: stdout: {}",
            out.summary()
        );
        if input.len() >= 8 {
            let needle = String::from_utf8_lossy(&input).into_owned();
            assert!(
                !out.stdout.contains(&needle) && !out.stderr.contains(&needle),
                "P-BB-22-6 {label}: malformed ticket echoed: {}",
                out.summary()
            );
        }
        if label == "empty" || label == "spaces" || label == "non-ascii" || label == "too-long" {
            out.assert_exit(&format!("P-BB-22-6 {label}"), 2);
        }
    }

    let state = read_trust(home);
    assert_eq!(
        find_peer(&state, &wid).expect("peer")["grants"]
            .as_array()
            .map(Vec::len),
        Some(1),
        "P-BB-22-6: rejected inputs must not alter home trust"
    );
    let (id_line, paired) = admin_id(&worker.sb);
    assert_eq!(id_line, wid);
    assert!(paired);
}

/// P-BB-22-7: cloud invite issuance/format, read-only inspect states, closed
/// health vocabulary, lifetime validation, and invite-id revoke stopping the
/// broker; inspect/health never start a broker.
#[test]
fn p_bb_22_7_cloud_invite_inspect_health_contract() {
    let home = FarmNode::new("t22-invite", "home").expect("invite node");
    let probe_id = "a".repeat(32);
    let fresh = admin(&home.sb, &["inspect", &probe_id]);
    fresh.assert_ok("P-BB-22-7");
    assert_eq!(
        fresh.stdout.trim(),
        "gone",
        "P-BB-22-7: inspect on empty node is gone"
    );
    assert!(
        home.broker_pids().is_empty(),
        "P-BB-22-7: inspect must never start a broker"
    );

    let health_id = "0".repeat(32);
    for status in ["healthy", "unhealthy", "terminated", "unknown"] {
        let out = admin(&home.sb, &["health", &health_id, status]);
        out.assert_ok("P-BB-22-7");
        assert!(
            out.stdout.trim().is_empty(),
            "P-BB-22-7: health emits no stdout"
        );
        assert!(
            home.broker_pids().is_empty(),
            "P-BB-22-7: health must never start a broker"
        );
    }
    for bad_status in ["HEALTHY", "ok", "", "healthy "] {
        let out = admin(&home.sb, &["health", &health_id, bad_status]);
        out.assert_err("P-BB-22-7");
    }
    for bad_id in [
        "0".repeat(31),
        "0".repeat(33),
        "A".repeat(32),
        "g".repeat(32),
    ] {
        admin(&home.sb, &["inspect", &bad_id]).assert_err("P-BB-22-7");
        admin(&home.sb, &["health", &bad_id, "healthy"]).assert_err("P-BB-22-7");
    }
    assert!(home.broker_pids().is_empty());

    let inv = home
        .sb
        .ba_session("film", &["worker", "invite", "--lifetime", "60"])
        .expect("invite");
    inv.assert_ok("P-BB-22-7");
    let token = inv.stdout.trim().to_owned();
    assert_eq!(
        inv.stdout.lines().count(),
        1,
        "P-BB-22-7: invite token is one line"
    );
    assert!(
        token.starts_with("bkt1_"),
        "P-BB-22-7: cloud token prefix: {}",
        inv.summary()
    );
    let body = &token[5..];
    assert!(
        !body.is_empty()
            && body.len().is_multiple_of(2)
            && body
                .bytes()
                .all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase()),
        "P-BB-22-7: cloud ticket body must be lowercase even-length hex: {}",
        inv.summary()
    );
    let line = inv
        .stderr
        .lines()
        .find(|l| l.trim_start().starts_with("invite "))
        .expect("invite stderr names public selector");
    let words: Vec<&str> = line.split_whitespace().collect();
    assert_eq!(words[0], "invite");
    assert!(
        words.get(1).is_some_and(|w| is_lower_hex(w, 32)),
        "P-BB-22-7: invite id must be 32 lowercase hex: {}",
        inv.summary()
    );
    let invite_id = words[1].to_owned();
    assert!(
        is_flock_held(&farm_path(&home.sb, "broker.lock")),
        "P-BB-22-7: invite launches the home broker"
    );
    let pending = admin(&home.sb, &["inspect", &invite_id]);
    pending.assert_ok("P-BB-22-7");
    assert_eq!(
        pending.stdout.trim(),
        "pending",
        "P-BB-22-7: live invite state"
    );

    for bad in ["-1", "1h", "18446744073709551616"] {
        let out = home
            .sb
            .ba_session("film", &["worker", "invite", "--lifetime", bad])
            .expect("bad lifetime");
        out.assert_exit("P-BB-22-7", 2);
        assert!(
            !out.stdout.contains("bkt1_"),
            "P-BB-22-7: failed invite leaked token"
        );
    }

    let rev = home
        .sb
        .ba(&["worker", "revoke", &invite_id])
        .expect("revoke invite");
    rev.assert_ok("P-BB-22-7");
    assert_eq!(rev.stdout.trim(), format!("revoked {invite_id}"));
    wait_lock_released(
        &farm_path(&home.sb, "broker.lock"),
        Duration::from_secs(10),
        "P-BB-22-7",
    );
    let gone = admin(&home.sb, &["inspect", &invite_id]);
    gone.assert_ok("P-BB-22-7");
    assert_eq!(
        gone.stdout.trim(),
        "gone",
        "P-BB-22-7: revoked invite is gone"
    );
    let unknown = admin(&home.sb, &["revoke", &"b".repeat(32)]);
    unknown.assert_err("P-BB-22-7");
    assert!(
        home.broker_pids().is_empty(),
        "P-BB-22-7: inspect after revoke must not resurrect the broker"
    );
}

/// P-BB-22-8: SIGKILL of a worker broker makes it disappear from idle in the
/// home roster; `resume_worker()` reuses its identity and pairing and returns
/// it to idle without disturbing the home broker.
#[test]
fn p_bb_22_8_worker_crash_resume_reconnects_idle() {
    let cluster = FarmCluster::new("t22-wkill", 1).expect("worker kill cluster");
    let home = &cluster.home;
    let worker = &cluster.workers[0];
    let wid = cluster.worker_ids[0].clone();
    let (_ticket, home_id, _) = join_new_worker(home, worker, "film", &wid, "P-BB-22-8");
    wait_worker_idle(home, &wid, "P-BB-22-8", Duration::from_secs(20));
    let home_pids = home.broker_pids();
    assert_eq!(home_pids.len(), 1, "P-BB-22-8: one home broker");

    let killed = worker.kill_broker(libc::SIGKILL);
    assert!(
        !killed.is_empty(),
        "P-BB-22-8: worker broker lock holder killed"
    );
    wait_worker_not_idle(home, &wid, "P-BB-22-8", Duration::from_secs(15));
    assert!(worker.broker_pids().is_empty());

    let (line, paired) = admin_id(&worker.sb);
    assert_eq!(line, wid);
    assert!(paired, "P-BB-22-8: pairing survives a worker SIGKILL");

    let new_pid = worker.resume_worker(&[]).expect("resume worker");
    assert!(
        !killed.contains(&new_pid) && process_alive(new_pid),
        "P-BB-22-8: resumed worker must be a fresh live process"
    );
    wait_lock_held(
        &farm_path(&worker.sb, "broker.lock"),
        Duration::from_secs(15),
        "P-BB-22-8",
    );
    wait_worker_idle(home, &wid, "P-BB-22-8", Duration::from_secs(30));
    assert_eq!(
        home.broker_pids(),
        home_pids,
        "P-BB-22-8: home broker must not restart during worker recovery"
    );
    let (line, paired) = admin_id(&worker.sb);
    assert_eq!(line, wid);
    assert!(paired);
    let state = read_trust(home);
    assert_eq!(
        find_peer(&state, &wid).expect("peer")["grants"]
            .as_array()
            .map(Vec::len),
        Some(1)
    );
    let wstate = read_trust(worker);
    assert!(
        find_peer(&wstate, &home_id).expect("home peer")["paired_at"]
            .as_u64()
            .is_some()
    );
}

/// P-BB-22-9: SIGKILL of the home broker; `resume_home()` keeps the home id and
/// grants, re-binds the persisted UDP port, and the surviving worker broker
/// automatically reconnects to idle.
#[test]
fn p_bb_22_9_home_crash_resume_reconnects_worker() {
    let cluster = FarmCluster::new("t22-hkill", 1).expect("home kill cluster");
    let home = &cluster.home;
    let worker = &cluster.workers[0];
    let wid = cluster.worker_ids[0].clone();
    let (_ticket, home_id, _) = join_new_worker(home, worker, "film", &wid, "P-BB-22-9");
    wait_worker_idle(home, &wid, "P-BB-22-9", Duration::from_secs(20));
    let port_before =
        fs::read_to_string(home.sb.state_dir.join("farm/home.port")).expect("home.port after host");
    let worker_pids = worker.broker_pids();
    assert_eq!(worker_pids.len(), 1, "P-BB-22-9: one worker broker");

    let killed = home.kill_broker(libc::SIGKILL);
    assert!(
        !killed.is_empty(),
        "P-BB-22-9: home broker lock holder killed"
    );
    assert!(home.broker_pids().is_empty());

    let (line, paired) = admin_id(&worker.sb);
    assert_eq!(line, wid);
    assert!(paired, "P-BB-22-9: worker keeps pairing while home is down");

    let new_pid = home.resume_home(&[]).expect("resume home");
    assert!(
        !killed.contains(&new_pid) && process_alive(new_pid),
        "P-BB-22-9: resumed home must be a fresh live process"
    );
    wait_lock_held(
        &farm_path(&home.sb, "broker.lock"),
        Duration::from_secs(15),
        "P-BB-22-9",
    );
    wait_worker_idle(home, &wid, "P-BB-22-9", Duration::from_secs(35));
    assert_eq!(
        worker.broker_pids(),
        worker_pids,
        "P-BB-22-9: worker broker must survive a home restart"
    );
    let state = read_trust(home);
    assert_eq!(state["self_id"].as_str(), Some(home_id.as_str()));
    assert_eq!(
        find_peer(&state, &wid).expect("peer")["grants"]
            .as_array()
            .map(Vec::len),
        Some(1)
    );
    let port_after = fs::read_to_string(home.sb.state_dir.join("farm/home.port"))
        .expect("home.port after resume");
    assert_eq!(
        port_after.trim(),
        port_before.trim(),
        "P-BB-22-9: resumed home must bind the persisted port"
    );
}

/// P-BB-22-10: dual-role single installation in both initialization orders.
/// First role stays in the base trust dir; the second gets `<base>/<role>`;
/// identities, locks and admin sockets are disjoint; both roles run and render
/// independently; revoking the secondary worker role stops only that broker.
#[test]
fn p_bb_22_10_dual_role_disjoint_stores_sockets_locks_and_revocation() {
    let mut cluster = FarmCluster::new("t22-dual", 1).expect("dual cluster");
    // --- Home-first order ---
    let dual = FarmNode::new("t22-dual", "dual").expect("dual node");
    let w0_id = cluster.worker_ids[0].clone();
    let (_, d_home_id, _) = {
        let w0 = &cluster.workers[0];
        let out = host_ticket(&dual, "dhome", &w0_id);
        out.assert_ok("P-BB-22-10");
        let ticket = out.stdout.trim().to_owned();
        let (home_id, invite_id, _) = parse_host(&out);
        let join = join_stdin(&w0.sb, &ticket);
        join.assert_ok("P-BB-22-10");
        (ticket, home_id, invite_id)
    };
    wait_worker_idle(&dual, &w0_id, "P-BB-22-10", Duration::from_secs(20));
    let base_state = read_trust(&dual);
    assert_eq!(base_state["role"].as_str(), Some("home"));
    assert_eq!(base_state["self_id"].as_str(), Some(d_home_id.as_str()));

    // Creating the worker role now must place it in base/worker with its own id.
    let (dual_wid, paired) = admin_id(&dual.sb);
    assert!(!paired);
    assert!(is_lower_hex(&dual_wid, 64));
    assert_ne!(
        dual_wid, d_home_id,
        "P-BB-22-10: dual roles must have distinct ids"
    );
    let worker_state = read_json(&trust_dir(&dual).join("worker/workers.json"));
    assert_eq!(worker_state["role"].as_str(), Some("worker"));
    assert_eq!(worker_state["self_id"].as_str(), Some(dual_wid.as_str()));

    // Pair D as a Worker to the cluster home H while D still hosts w0.
    let (_, h_home_id, _) = {
        let out = host_ticket(&cluster.home, "film", &dual_wid);
        out.assert_ok("P-BB-22-10");
        let ticket = out.stdout.trim().to_owned();
        let (home_id, invite_id, _) = parse_host(&out);
        let join = join_stdin(&dual.sb, &ticket);
        join.assert_ok("P-BB-22-10");
        (ticket, home_id, invite_id)
    };
    wait_worker_idle(
        &cluster.home,
        &dual_wid,
        "P-BB-22-10",
        Duration::from_secs(20),
    );

    // Both roles active simultaneously with distinct locks, sockets and status.
    let lock_names: BTreeSet<String> = dual
        .broker_lock_paths()
        .iter()
        .map(|p| {
            p.file_name()
                .unwrap_or_default()
                .to_string_lossy()
                .into_owned()
        })
        .collect();
    assert_eq!(
        lock_names,
        BTreeSet::from(["broker.lock".to_owned(), "worker-broker.lock".to_owned()]),
        "P-BB-22-10: dual-role lock files"
    );
    for name in ["broker.lock", "worker-broker.lock"] {
        assert!(
            is_flock_held(&farm_path(&dual.sb, name)),
            "P-BB-22-10: {name} must be held"
        );
    }
    assert_eq!(dual.broker_pids().len(), 2, "P-BB-22-10: two live brokers");
    assert!(farm_path(&dual.sb, "admin.sock").exists());
    assert!(farm_path(&dual.sb, "worker-admin.sock").exists());
    let (line, paired) = admin_id(&dual.sb);
    assert_eq!(line, dual_wid);
    assert!(paired, "P-BB-22-10: dual worker role reports paired");
    let dstatus = dual.status().expect("dual status");
    assert_eq!(dstatus["farm"]["role"].as_str(), Some("home"));
    assert!(
        dstatus["farm"]["workers"]
            .as_array()
            .is_some_and(|a| a
                .iter()
                .any(|w| w["id"].as_str() == Some(w0_id.as_str())
                    && w["state"].as_str() == Some("idle"))),
        "P-BB-22-10: dual home role still serves w0: {dstatus}"
    );
    let hstatus = cluster.home.status().expect("remote home status");
    assert!(
        hstatus["farm"]["workers"].as_array().is_some_and(|a| a
            .iter()
            .any(|w| w["id"].as_str() == Some(dual_wid.as_str())
                && w["state"].as_str() == Some("idle"))),
        "P-BB-22-10: remote home sees dual worker idle: {hstatus}"
    );

    // Revoke only the worker role's home on D: worker broker stops, home stays live.
    let wrev = dual
        .sb
        .ba(&["worker", "revoke", &h_home_id])
        .expect("revoke dual worker home");
    wrev.assert_ok("P-BB-22-10");
    assert_eq!(wrev.stdout.trim(), format!("revoked {h_home_id}"));
    wait_lock_released(
        &farm_path(&dual.sb, "worker-broker.lock"),
        Duration::from_secs(15),
        "P-BB-22-10",
    );
    wait_path_gone(
        &farm_path(&dual.sb, "worker-admin.sock"),
        Duration::from_secs(5),
    )
    .expect("worker admin socket withdrawn");
    assert!(
        is_flock_held(&farm_path(&dual.sb, "broker.lock")),
        "P-BB-22-10: home broker survives worker revocation"
    );
    assert!(farm_path(&dual.sb, "admin.sock").exists());
    assert_eq!(dual.broker_pids().len(), 1);
    let (line, paired) = admin_id(&dual.sb);
    assert_eq!(line, dual_wid);
    assert!(!paired, "P-BB-22-10: dual worker role unpaired");
    let base_after = read_trust(&dual);
    assert_eq!(base_after["role"].as_str(), Some("home"));
    assert_eq!(
        find_peer(&base_after, &w0_id).expect("home peer w0")["grants"]
            .as_array()
            .map(Vec::len),
        Some(1)
    );
    let worker_after = read_json(&trust_dir(&dual).join("worker/workers.json"));
    let tomb = find_peer(&worker_after, &h_home_id).expect("worker tombstone");
    assert!(tomb["revoked_at"].as_u64().is_some());
    assert!(tomb["paired_at"].is_null());
    let cfg = read_json(&trust_dir(&dual).join("config.json"));
    assert_eq!(
        cfg["farm"].as_bool(),
        Some(true),
        "P-BB-22-10: farm stays enabled for the live home role"
    );
    let dstatus2 = dual.status().expect("dual status after worker revoke");
    assert_eq!(dstatus2["farm"]["role"].as_str(), Some("home"));
    assert!(
        dstatus2["farm"]["workers"]
            .as_array()
            .is_some_and(|a| a
                .iter()
                .any(|w| w["id"].as_str() == Some(w0_id.as_str())
                    && w["state"].as_str() == Some("idle"))),
        "P-BB-22-10: dual home role continues serving w0: {dstatus2}"
    );

    // --- Worker-first order ---
    let d2 = FarmNode::new("t22-dual", "d2").expect("dual node 2");
    let (d2_wid, paired0) = admin_id(&d2.sb);
    assert!(!paired0);
    assert!(is_lower_hex(&d2_wid, 64));
    let d2_worker_state = read_json(&trust_dir(&d2).join("workers.json"));
    assert_eq!(d2_worker_state["role"].as_str(), Some("worker"));
    assert_eq!(d2_worker_state["self_id"].as_str(), Some(d2_wid.as_str()));

    let w1_idx = cluster.add_worker().expect("second cluster worker");
    let w1_id = cluster.worker_ids[w1_idx].clone();
    let (_, d2_home_id, _) = {
        let w1 = &cluster.workers[w1_idx];
        let out = host_ticket(&d2, "home2", &w1_id);
        out.assert_ok("P-BB-22-10");
        let ticket = out.stdout.trim().to_owned();
        let (home_id, invite_id, _) = parse_host(&out);
        let join = join_stdin(&w1.sb, &ticket);
        join.assert_ok("P-BB-22-10");
        (ticket, home_id, invite_id)
    };
    wait_worker_idle(&d2, &w1_id, "P-BB-22-10", Duration::from_secs(20));
    assert_ne!(d2_wid, d2_home_id, "P-BB-22-10: worker-first ids distinct");
    let d2_home_state = read_json(&trust_dir(&d2).join("home/workers.json"));
    assert_eq!(d2_home_state["role"].as_str(), Some("home"));
    assert_eq!(d2_home_state["self_id"].as_str(), Some(d2_home_id.as_str()));
    let d2_worker_again = read_json(&trust_dir(&d2).join("workers.json"));
    assert_eq!(d2_worker_again["role"].as_str(), Some("worker"));
    assert!(
        farm_path(&d2.sb, "home-admin.sock").exists(),
        "P-BB-22-10: secondary home role uses home-admin.sock"
    );
    assert!(
        is_flock_held(&farm_path(&d2.sb, "home-broker.lock")),
        "P-BB-22-10: secondary home role holds home-broker.lock"
    );
    assert!(!farm_path(&d2.sb, "admin.sock").exists());
    let d2_locks: BTreeSet<String> = d2
        .broker_lock_paths()
        .iter()
        .map(|p| {
            p.file_name()
                .unwrap_or_default()
                .to_string_lossy()
                .into_owned()
        })
        .collect();
    assert_eq!(d2_locks, BTreeSet::from(["home-broker.lock".to_owned()]));
    let d2_status = d2.status().expect("d2 status");
    assert_eq!(d2_status["farm"]["role"].as_str(), Some("home"));
    assert!(
        d2_status["farm"]["workers"]
            .as_array()
            .is_some_and(|a| a
                .iter()
                .any(|w| w["id"].as_str() == Some(w1_id.as_str())
                    && w["state"].as_str() == Some("idle"))),
        "P-BB-22-10: worker-first home serves w1: {d2_status}"
    );
}

/// P-BB-22-11: disposable cloud worker CLI validation and isolation: invalid
/// or malformed cloud tickets fail without echo, no persistent identity.key is
/// created, and the private stdin pipe path matches the env path.
#[test]
fn p_bb_22_11_ephemeral_join_validation_and_isolation() {
    let node = FarmNode::new("t22-eph", "node").expect("ephemeral node");
    let key = trust_dir(&node).join("identity.key");

    let bad = "not-a-cloud-ticket";
    let out = node
        .sb
        .ba_env(
            &["worker", "join", "--token", "--ephemeral"],
            &[("BAKU_JOIN_TOKEN", Some(bad))],
        )
        .expect("ephemeral invalid env");
    out.assert_exit("P-BB-22-11", 2);
    assert!(!out.stdout.contains(bad) && !out.stderr.contains(bad));
    assert!(
        !key.exists(),
        "P-BB-22-11: invalid token must not create identity"
    );

    let zeros = "0".repeat(64);
    let token = format!("bkt1_{zeros}");
    let shaped = node
        .sb
        .ba_env(
            &["worker", "join", "--token", "--ephemeral"],
            &[("BAKU_JOIN_TOKEN", Some(token.as_str()))],
        )
        .expect("ephemeral shaped env");
    shaped.assert_err("P-BB-22-11");
    assert!(
        !shaped.stdout.contains(&token) && !shaped.stderr.contains(&token),
        "P-BB-22-11: cloud ticket echoed: {}",
        shaped.summary()
    );
    assert!(
        !key.exists(),
        "P-BB-22-11: disposable worker must not persist identity.key"
    );

    let mut stdin = token.as_bytes().to_vec();
    stdin.push(b'\n');
    let piped = node
        .sb
        .ba_stdin(&["worker", "join", "--token", "--ephemeral"], &stdin)
        .expect("ephemeral pipe");
    piped.assert_err("P-BB-22-11");
    assert!(!piped.stdout.contains(&token) && !piped.stderr.contains(&token));
    assert!(
        !key.exists(),
        "P-BB-22-11: piped disposable worker persists no key"
    );

    let argv_ticket = node
        .sb
        .ba(&["worker", "join", &token])
        .expect("argv cloud ticket");
    argv_ticket.assert_exit("P-BB-22-11", 2);
    assert!(
        !argv_ticket.stdout.contains(&token) && !argv_ticket.stderr.contains(&token),
        "P-BB-22-11: argv cloud ticket echoed: {}",
        argv_ticket.summary()
    );
}

/// P-BB-22-12: policy failure contracts (loopback/relay conflict, invite policy,
/// invalid policy file -> EXIT_STOPPED on --resume, malformed broker flags) and
/// proof that isolated roots never install login services.
#[test]
fn p_bb_22_12_policy_failures_and_no_login_service_installation() {
    let cluster = FarmCluster::new("t22-policy", 1).expect("policy cluster");
    let wid = cluster.worker_ids[0].clone();
    let (_t, _h, _) = join_new_worker(
        &cluster.home,
        &cluster.workers[0],
        "film",
        &wid,
        "P-BB-22-12",
    );
    wait_worker_idle(&cluster.home, &wid, "P-BB-22-12", Duration::from_secs(20));
    for node in [&cluster.home, &cluster.workers[0]] {
        assert_no_login_service(&node.sb.home, "P-BB-22-12");
    }
    let cfg = read_json(&trust_dir(&cluster.home).join("config.json"));
    assert_eq!(
        cfg["farm"].as_bool(),
        Some(true),
        "P-BB-22-12: host enables farm flag"
    );

    let fake = "a".repeat(64);
    let conflict = FarmNode::with_policy(
        "t22-policy",
        "conflict",
        &json!({"loopback": true, "relay": true}),
        SandboxOpts::default(),
    )
    .expect("conflict node");
    let out = conflict
        .sb
        .ba_session("film", &["worker", "host", &fake])
        .expect("conflict host");
    out.assert_err("P-BB-22-12");
    assert!(
        conflict.broker_pids().is_empty(),
        "P-BB-22-12: rejected route policy must not leave a broker"
    );

    let neither = FarmNode::with_policy(
        "t22-policy",
        "neither",
        &json!({"loopback": false, "relay": false}),
        SandboxOpts::default(),
    )
    .expect("neither node");
    let inv = neither
        .sb
        .ba_session("film", &["worker", "invite", "--lifetime", "0"])
        .expect("neither invite");
    inv.assert_err("P-BB-22-12");
    assert!(
        inv.stdout.trim().is_empty(),
        "P-BB-22-12: failed invite prints no token"
    );
    assert!(neither.broker_pids().is_empty());

    let bad = FarmNode::new("t22-policy", "bad").expect("bad policy node");
    fs::write(trust_dir(&bad).join("config.json"), br#"{"farm":true}"#).expect("config farm true");
    fs::write(trust_dir(&bad).join("farm-policy.json"), b"not json").expect("bad policy");
    let mut cmd = bad.sb.daemon_cmd();
    cmd.args(["--farm-worker", "--resume", "--cpu"]);
    let stopped = run_command(cmd, None, Duration::from_secs(20)).expect("resume invalid policy");
    assert_eq!(
        stopped.code,
        Some(0),
        "P-BB-22-12: permanent policy error must exit 0 (EXIT_STOPPED): {}",
        stopped.summary()
    );
    assert!(
        stopped.stderr.contains("farm-policy.json"),
        "P-BB-22-12: policy error must name farm-policy.json: {}",
        stopped.summary()
    );
    let adm = admin(&bad.sb, &["resume"]);
    adm.assert_err("P-BB-22-12");
    assert!(
        adm.stderr.contains("farm-policy.json"),
        "P-BB-22-12: interactive admin resume must surface policy error: {}",
        adm.summary()
    );

    let flags = FarmNode::new("t22-policy", "flags").expect("flags node");
    for args in [
        vec!["--farm-home", "--resume", "--bogus"],
        vec!["--farm-home", "--resume", "--cpu"],
        vec!["--farm-worker", "--resume", "--read-only", "--read-only"],
    ] {
        let mut c = flags.sb.daemon_cmd();
        c.args(&args);
        let o = run_command(c, None, Duration::from_secs(20)).expect("run bad flags");
        o.assert_err("P-BB-22-12");
        assert!(
            o.stderr.contains("invalid broker argument"),
            "P-BB-22-12: flags {args:?} must be rejected as invalid broker argument: {}",
            o.summary()
        );
    }
}

/// P-BB-22-13: generated named-grant sets are independent per session: an
/// ungranted session cannot be unhosted, hosting extra sessions for a paired
/// worker never issues tickets, grants/names match the set, and unhosting each
/// one stops the home broker at the last while the pairing survives.
#[test]
fn p_bb_22_13_named_session_grants_are_isolated_and_independent() {
    let cases = gens::tuple((
        gens::alphanumeric().min_len(1).max_len(6),
        gens::alphanumeric().min_len(1).max_len(6),
        gens::u32_range(1..=3),
    ));
    bb_property("P-BB-22-13", 4, cases, |_cx, (a, b, extra)| {
        let mut sa = a.to_ascii_lowercase();
        if sa.is_empty() {
            sa.push('s');
        }
        let mut sb = b.to_ascii_lowercase();
        if sb.is_empty() {
            sb.push('t');
        }
        if sb == sa {
            sb.push('2');
        }
        let mut expected = BTreeSet::from([sa.clone(), sb.clone()]);
        for i in 0..extra {
            expected.insert(format!("{sa}-{i}"));
        }

        let cluster = FarmCluster::new("t22-sgrant", 1).expect("grant property cluster");
        let home = &cluster.home;
        let worker = &cluster.workers[0];
        let wid = cluster.worker_ids[0].clone();
        let (_t, _h, _) = join_new_worker(home, worker, &sa, &wid, "P-BB-22-13");
        wait_worker_idle(home, &wid, "P-BB-22-13", Duration::from_secs(20));

        let bad = home
            .sb
            .ba_session(&sb, &["worker", "unhost", &wid])
            .expect("unhost ungranted");
        prop_assert!(
            !bad.success(),
            "P-BB-22-13: unhost of ungranted session {sb:?} succeeded: {}",
            bad.summary()
        );
        prop_assert!(
            read_generation(home, &sa).is_some(),
            "P-BB-22-13: sa generation missing"
        );
        prop_assert!(
            read_generation(home, &sb).is_none(),
            "P-BB-22-13: sb generation exists"
        );

        for session in &expected {
            if session == &sa {
                continue;
            }
            let out = host_ticket(home, session, &wid);
            prop_assert!(
                out.success(),
                "P-BB-22-13: host {session:?} failed: {}",
                out.summary()
            );
            prop_assert!(
                out.stdout.trim().is_empty(),
                "P-BB-22-13: paired worker got a ticket for extra session {session:?}: {}",
                out.summary()
            );
            prop_assert!(
                read_generation(home, session).is_some(),
                "P-BB-22-13: extra session generation missing"
            );
        }
        prop_assert_eq!(
            names_keys(home),
            expected,
            "P-BB-22-13: names index must equal granted sessions"
        );
        let state = read_trust(home);
        prop_assert_eq!(
            find_peer(&state, &wid).expect("peer")["grants"]
                .as_array()
                .map(Vec::len),
            Some(expected.len()),
            "P-BB-22-13: grant count must equal named sessions"
        );

        let un = home
            .sb
            .ba_session(&sa, &["worker", "unhost", &wid])
            .expect("unhost sa");
        prop_assert!(
            un.success(),
            "P-BB-22-13: unhost sa failed: {}",
            un.summary()
        );
        let mut remaining = expected;
        remaining.remove(&sa);
        prop_assert_eq!(
            names_keys(home),
            remaining,
            "P-BB-22-13: unhost must remove only the named session"
        );
        let total = remaining.len();
        for (idx, session) in remaining.iter().enumerate() {
            let out = home
                .sb
                .ba_session(session, &["worker", "unhost", &wid])
                .expect("unhost remaining");
            prop_assert!(
                out.success(),
                "P-BB-22-13: unhost {session:?} failed: {}",
                out.summary()
            );
            if idx + 1 == total {
                prop_assert!(
                    wait_lock_gone(&farm_path(&home.sb, "broker.lock"), Duration::from_secs(10)),
                    "P-BB-22-13: last unhost must stop the home broker"
                );
            }
        }
        prop_assert!(
            names_keys(home).is_empty(),
            "P-BB-22-13: names index empty after all unhosts"
        );
        let state = read_trust(home);
        let peer = find_peer(&state, &wid).expect("peer survives unhost all");
        prop_assert!(
            peer["paired_at"].as_u64().is_some(),
            "P-BB-22-13: pairing survives unhosting all sessions"
        );
        prop_assert!(
            peer["grants"].as_array().is_some_and(Vec::is_empty),
            "P-BB-22-13: all grants removed"
        );
        let (line, paired) = admin_id(&worker.sb);
        prop_assert_eq!(line, wid, "P-BB-22-13: worker identity stable");
        prop_assert!(paired, "P-BB-22-13: worker still paired");
    })
    .check();
}

/// P-BB-22-14: generated malformed ids for host/unhost/revoke are rejected by
/// the CLI with exit 2, empty stdout, no panic, and are never echoed back.
#[test]
fn p_bb_22_14_malformed_ids_and_flags_rejected_without_echo() {
    let node = FarmNode::new("t22-cli", "node").expect("cli node");
    let cases = gens::tuple((
        gens::alphanumeric().min_len(0).max_len(16),
        gens::u32_range(0..=2),
    ));
    bb_property("P-BB-22-14", 25, cases, |_cx, (suffix, which)| {
        let bad = format!("xyz{suffix}");
        let out = match which {
            0 => node
                .sb
                .ba_session("film", &["worker", "host", &bad])
                .expect("bad host"),
            1 => node
                .sb
                .ba_session("film", &["worker", "unhost", &bad])
                .expect("bad unhost"),
            _ => node.sb.ba(&["worker", "revoke", &bad]).expect("bad revoke"),
        };
        prop_assert_eq!(
            out.code,
            Some(2),
            "P-BB-22-14: malformed id must exit 2 (which={which}): {}",
            out.summary()
        );
        prop_assert!(
            out.stdout.trim().is_empty(),
            "P-BB-22-14: malformed id wrote stdout: {}",
            out.summary()
        );
        prop_assert!(
            !out.stderr.contains(&bad),
            "P-BB-22-14: malformed id echoed in stderr: {}",
            out.summary()
        );
        prop_assert!(
            !out.stderr.contains("panicked at "),
            "P-BB-22-14: panic on malformed id: {}",
            out.summary()
        );
    })
    .check();
}

/// P-BB-22-15: `--farm-admin health` accepts only the closed status vocabulary
/// and exact lowercase 32-hex ids; rejected values never panic, and health /
/// inspect never start a broker or leave a lock held.
#[test]
fn p_bb_22_15_health_status_closed_vocabulary() {
    let node = FarmNode::new("t22-health", "node").expect("health node");
    let valid = ["healthy", "unhealthy", "terminated", "unknown"];
    let id = "0123456789abcdef0123456789abcdef";
    let cases = gens::tuple((
        gens::alphanumeric().min_len(1).max_len(14),
        gens::u32_range(0..=3),
    ));
    bb_property("P-BB-22-15", 25, cases, |_cx, (raw, tag)| {
        let status = match tag {
            0 => raw.clone(),
            1 => raw.to_ascii_uppercase(),
            2 => format!("{raw} "),
            _ => format!("healthy{raw}"),
        };
        let expected_ok = tag == 0 && valid.contains(&status.as_str());
        let out = admin(&node.sb, &["health", id, &status]);
        prop_assert_eq!(
            out.success(),
            expected_ok,
            "P-BB-22-15: health {:?} success mismatch: {}",
            status,
            out.summary()
        );
        if expected_ok {
            prop_assert!(
                out.stdout.trim().is_empty(),
                "P-BB-22-15: accepted health must print nothing: {}",
                out.summary()
            );
        } else {
            prop_assert!(
                !out.stderr.contains("panicked at "),
                "P-BB-22-15: invalid health status panicked: {}",
                out.summary()
            );
        }
        let insp = admin(&node.sb, &["inspect", id]);
        prop_assert!(
            insp.success(),
            "P-BB-22-15: inspect failed: {}",
            insp.summary()
        );
        prop_assert_eq!(
            insp.stdout.trim(),
            "gone",
            "P-BB-22-15: inspect on brokerless node must be gone"
        );
        prop_assert!(
            node.broker_pids().is_empty(),
            "P-BB-22-15: health/inspect must never start a broker"
        );
    })
    .check();
}
