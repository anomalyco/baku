//! M-BB-22-1: model-based test for farm topology — pairing, named grants,
//! unhosting, worker crash/resume, and revocation against real `ba` and
//! `ba-daemon` brokers on an isolated loopback runtime.

use ba_tear_bb::locks::is_flock_held;
use ba_tear_bb::{
    AppTest, Choice, CmdOut, Ctx, FarmCluster, FarmNode, Sandbox, run_command, test, wait_until,
};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::collections::BTreeSet;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Duration;
use tear_host::{ErasedTest, Failure, TestInfo, g};

const BUG: &str = "farm-revoke-keeps-grant";
const PROP: &str = "M-BB-22-1";

fn farm_path(sb: &Sandbox, name: &str) -> PathBuf {
    sb.runtime_dir.join("farm").join(name)
}

fn trust_state(node: &FarmNode) -> Option<Value> {
    let bytes = fs::read(node.sb.config_home.join("baku/workers.json")).ok()?;
    serde_json::from_slice(&bytes).ok()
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

fn find_peer<'a>(state: &'a Value, id: &str) -> Option<&'a Value> {
    state
        .get("peers")?
        .as_array()?
        .iter()
        .find(|p| p.get("id").and_then(Value::as_str) == Some(id))
}

fn admin_id(sb: &Sandbox) -> Result<(String, bool), Failure> {
    let mut cmd = sb.daemon_cmd();
    cmd.args(["--farm-admin", "id"]);
    let out = run_command(cmd, None, Duration::from_secs(30))
        .map_err(|e| Failure::assert(format!("{PROP}@admin-id-spawn"), format!("{e:#}")))?;
    if !out.success() || out.stderr.contains("panicked at ") {
        return Err(Failure::assert(format!("{PROP}@admin-id"), out.summary()));
    }
    let mut words = out.stdout.split_whitespace();
    let id = words.next().unwrap_or_default().to_owned();
    let paired = match words.next() {
        None => false,
        Some("paired") => true,
        Some(other) => {
            return Err(Failure::assert(format!("{PROP}@admin-id-line"), {
                let summary = out.summary();
                format!("unexpected token {other:?}: {summary}")
            }));
        }
    };
    let valid = words.next().is_none()
        && id.len() == 64
        && id
            .bytes()
            .all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase());
    if !valid {
        return Err(Failure::assert(
            format!("{PROP}@admin-id-line"),
            out.summary(),
        ));
    }
    Ok((id, paired))
}

fn check_ok(out: &CmdOut, field: &str) -> Result<(), Failure> {
    if !out.success() || out.signal().is_some() || out.stderr.contains("panicked at ") {
        return Err(Failure::assert(format!("{PROP}@{field}"), out.summary()));
    }
    Ok(())
}

fn ba_call(
    sb: &Sandbox,
    session: Option<&str>,
    args: &[&str],
    field: &str,
) -> Result<CmdOut, Failure> {
    let res = match session {
        Some(s) => sb.ba_session(s, args),
        None => sb.ba(args),
    };
    res.map_err(|e| Failure::assert(format!("{PROP}@{field}"), format!("{e:#}")))
}

fn ba_stdin_call(
    sb: &Sandbox,
    args: &[&str],
    stdin: &[u8],
    field: &str,
) -> Result<CmdOut, Failure> {
    sb.ba_stdin(args, stdin)
        .map_err(|e| Failure::assert(format!("{PROP}@{field}"), format!("{e:#}")))
}

fn wait_lock(path: &Path, timeout: Duration, field: &str) -> Result<(), Failure> {
    wait_until(
        timeout,
        Duration::from_millis(25),
        "farm broker lock",
        || is_flock_held(path),
    )
    .map_err(|e| Failure::assert(format!("{PROP}@{field}"), format!("{e:#}")))
}

fn wait_lock_gone(path: &Path, timeout: Duration, field: &str) -> Result<(), Failure> {
    if ba_tear_bb::locks::wait_lock_gone(path, timeout) {
        Ok(())
    } else {
        Err(Failure::assert(format!("{PROP}@{field}"), {
            let shown = path.display();
            format!("lock {shown} stayed held for {timeout:?}")
        }))
    }
}

fn wait_idle(home: &FarmNode, wid: &str, timeout: Duration) -> Result<(), Failure> {
    home.wait_status(timeout, "worker idle", |st| {
        st.pointer("/farm/workers")
            .and_then(Value::as_array)
            .is_some_and(|arr| {
                arr.iter().any(|w| {
                    w.get("id").and_then(Value::as_str) == Some(wid)
                        && w.get("state").and_then(Value::as_str) == Some("idle")
                })
            })
    })
    .map(|_| ())
    .map_err(|e| Failure::assert(format!("{PROP}@wait-idle"), format!("{e:#}")))
}

fn read_home_id(home: &FarmNode) -> Result<String, Failure> {
    let state = trust_state(home).ok_or_else(|| {
        Failure::assert(
            format!("{PROP}@home-store"),
            "home trust store missing while paired",
        )
    })?;
    state
        .get("self_id")
        .and_then(Value::as_str)
        .map(str::to_owned)
        .ok_or_else(|| Failure::assert(format!("{PROP}@home-id"), "missing self_id"))
}

#[derive(Default, Serialize)]
pub struct State {
    paired: bool,
    grants: BTreeSet<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "op")]
pub enum Op {
    Pair { session: String },
    HostAgain { session: String },
    Unhost { session: String },
    KillWorkerResume,
    Revoke,
}

pub struct FarmApp {
    cluster: FarmCluster,
    worker_id: String,
}

pub struct FarmTopologyModel;

impl AppTest for FarmTopologyModel {
    type App = FarmApp;
    type Action = Op;
    type Reply = Value;
    type State = State;

    fn info(&self) -> TestInfo {
        TestInfo {
            id: "bb_t22_farm_topology".into(),
            description: Some(
                "Farm topology: pair/grant/unhost/kill-worker/resume/revoke with trust, names, lock and pairing oracles".into(),
            ),
            max_steps: Some(4),
            bug: Some(BUG.into()),
            ..Default::default()
        }
    }

    fn open(&self, _ctx: &mut Ctx<State>) -> Result<FarmApp, Failure> {
        let cluster = FarmCluster::new("bb22-mbt", 1)
            .map_err(|e| Failure::assert(format!("{PROP}@open"), format!("{e:#}")))?;
        let worker_id = cluster.worker_ids[0].clone();
        Ok(FarmApp { cluster, worker_id })
    }

    fn choices(&self, _app: &FarmApp, ctx: &Ctx<State>) -> Vec<Choice<Op>> {
        let pair = || {
            Choice::generated(
                "Pair",
                g::object([
                    ("op", g::constant("Pair")),
                    ("session", g::alphanumeric().min_len(1).max_len(6)),
                ]),
            )
        };
        if !ctx.state.paired {
            return vec![pair().weight(8)];
        }
        let mut out = vec![
            pair().weight(6),
            Choice::generated(
                "HostAgain",
                g::object([
                    ("op", g::constant("HostAgain")),
                    ("session", g::alphanumeric().min_len(1).max_len(6)),
                ]),
            )
            .weight(4),
            Choice::exact(Op::KillWorkerResume).weight(3),
            Choice::exact(Op::Revoke).weight(9),
        ];
        if !ctx.state.grants.is_empty() {
            out.push(
                Choice::generated(
                    "Unhost",
                    g::object([
                        ("op", g::constant("Unhost")),
                        ("session", g::alphanumeric().min_len(1).max_len(6)),
                    ]),
                )
                .weight(4),
            );
        }
        out
    }

    fn act(&self, app: &mut FarmApp, action: Op, ctx: &mut Ctx<State>) -> Result<Value, Failure> {
        let wid = app.worker_id.clone();
        match action {
            Op::Pair { session } => {
                let out = ba_call(
                    &app.cluster.home.sb,
                    Some(&session),
                    &["worker", "host", &wid],
                    "host",
                )?;
                check_ok(&out, "host")?;
                let ticket = out.stdout.trim().to_owned();
                if ctx.state.paired && !ticket.is_empty() {
                    return Err(Failure::assert(
                        format!("{PROP}@rehost-ticket"),
                        format!(
                            "paired worker received a ticket for session {session:?}: {} bytes",
                            ticket.len()
                        ),
                    ));
                }
                if !ctx.state.paired {
                    if ticket.is_empty() {
                        return Err(Failure::assert(
                            format!("{PROP}@pair-ticket"),
                            "new worker received no ticket from host",
                        ));
                    }
                    let mut stdin = ticket.as_bytes().to_vec();
                    stdin.push(b'\n');
                    let join = ba_stdin_call(
                        &app.cluster.workers[0].sb,
                        &["worker", "join", "-"],
                        &stdin,
                        "join",
                    )?;
                    check_ok(&join, "join")?;
                    ctx.state.paired = true;
                    wait_idle(&app.cluster.home, &wid, Duration::from_secs(20))?;
                }
                ctx.state.grants.insert(session);
                Ok(json!({
                    "paired": ctx.state.paired,
                    "grants": ctx.state.grants.len(),
                }))
            }
            Op::HostAgain { session } => {
                if !ctx.state.paired {
                    return Err(Failure::assert(
                        format!("{PROP}@hostagain-state"),
                        "HostAgain requires a paired worker",
                    ));
                }
                let out = ba_call(
                    &app.cluster.home.sb,
                    Some(&session),
                    &["worker", "host", &wid],
                    "host-again",
                )?;
                check_ok(&out, "host-again")?;
                if !out.stdout.trim().is_empty() {
                    return Err(Failure::assert(format!("{PROP}@hostagain-ticket"), {
                        let summary = out.summary();
                        format!("already-trusted worker received ticket: {summary}")
                    }));
                }
                ctx.state.grants.insert(session);
                Ok(json!({ "grants": ctx.state.grants.len() }))
            }
            Op::Unhost { session } => {
                let was_granted = ctx.state.grants.contains(&session);
                let before = ctx.state.grants.clone();
                let out = ba_call(
                    &app.cluster.home.sb,
                    Some(&session),
                    &["worker", "unhost", &wid],
                    "unhost",
                )?;
                if was_granted {
                    check_ok(&out, "unhost")?;
                    if !out.stdout.contains("unhosted") {
                        return Err(Failure::assert(
                            format!("{PROP}@unhost-output"),
                            out.summary(),
                        ));
                    }
                    ctx.state.grants.remove(&session);
                    if ctx.state.grants.is_empty() {
                        wait_lock_gone(
                            &farm_path(&app.cluster.home.sb, "broker.lock"),
                            Duration::from_secs(10),
                            "unhost-last-lock",
                        )?;
                    }
                } else {
                    if out.success() {
                        return Err(Failure::assert(
                            format!("{PROP}@unhost-ungranted"),
                            format!(
                                "unhost of ungranted session {session:?} succeeded: {}",
                                out.summary()
                            ),
                        ));
                    }
                    if out.stderr.contains("panicked at ") || out.signal().is_some() {
                        return Err(Failure::assert(
                            format!("{PROP}@unhost-crash"),
                            out.summary(),
                        ));
                    }
                    if before != ctx.state.grants {
                        return Err(Failure::assert(
                            format!("{PROP}@unhost-state"),
                            "model grants changed on rejected unhost",
                        ));
                    }
                }
                Ok(json!({ "grants": ctx.state.grants.len() }))
            }
            Op::KillWorkerResume => {
                if !ctx.state.paired {
                    return Err(Failure::assert(
                        format!("{PROP}@kill-state"),
                        "KillWorkerResume requires a paired worker",
                    ));
                }
                let worker = &app.cluster.workers[0];
                let killed = worker.kill_broker(libc::SIGKILL);
                if killed.is_empty() {
                    return Err(Failure::assert(
                        format!("{PROP}@kill"),
                        "no worker broker lock holder to SIGKILL",
                    ));
                }
                let pid = worker.resume_worker(&[]).map_err(|e| {
                    Failure::assert(format!("{PROP}@resume-worker"), format!("{e:#}"))
                })?;
                if killed.contains(&pid) {
                    return Err(Failure::assert(
                        format!("{PROP}@resume-pid"),
                        "resumed worker reused a killed pid",
                    ));
                }
                wait_lock(
                    &farm_path(&worker.sb, "broker.lock"),
                    Duration::from_secs(15),
                    "worker-relock",
                )?;
                wait_until(
                    Duration::from_secs(15),
                    Duration::from_millis(25),
                    "worker admin ready",
                    || admin_id(&worker.sb).is_ok(),
                )
                .map_err(|e| {
                    Failure::assert(format!("{PROP}@worker-admin-ready"), format!("{e:#}"))
                })?;
                if !ctx.state.grants.is_empty() {
                    wait_idle(&app.cluster.home, &wid, Duration::from_secs(30))?;
                }
                Ok(json!({ "killed": killed.len() }))
            }
            Op::Revoke => {
                if !ctx.state.paired {
                    return Err(Failure::assert(
                        format!("{PROP}@revoke-state"),
                        "Revoke requires a paired worker",
                    ));
                }
                let home_id = read_home_id(&app.cluster.home)?;
                if !ctx.bug(BUG) {
                    let out = ba_call(
                        &app.cluster.home.sb,
                        None,
                        &["worker", "revoke", &wid],
                        "revoke-home",
                    )?;
                    check_ok(&out, "revoke-home")?;
                    if out.stdout.trim() != format!("revoked {wid}") {
                        return Err(Failure::assert(
                            format!("{PROP}@revoke-home-output"),
                            out.summary(),
                        ));
                    }
                    wait_lock_gone(
                        &farm_path(&app.cluster.home.sb, "broker.lock"),
                        Duration::from_secs(10),
                        "revoke-home-lock",
                    )?;
                }
                // Revoking a connected worker on home automatically revokes and stops
                // the worker; run worker-side revoke only when it is still paired (e.g.
                // disconnected or when the planted bug skipped home-side revoke).
                let (_, still_paired) = admin_id(&app.cluster.workers[0].sb)?;
                if still_paired {
                    let wout = ba_call(
                        &app.cluster.workers[0].sb,
                        None,
                        &["worker", "revoke", &home_id],
                        "revoke-worker",
                    )?;
                    if !wout.success() && !wout.stderr.contains("unknown worker, home or invitation") {
                        check_ok(&wout, "revoke-worker")?;
                    }
                }
                wait_lock_gone(
                    &farm_path(&app.cluster.workers[0].sb, "broker.lock"),
                    Duration::from_secs(10),
                    "revoke-worker-lock",
                )?;
                ctx.state.paired = false;
                ctx.state.grants.clear();
                Ok(json!({ "paired": false }))
            }
        }
    }

    fn check(&self, app: &FarmApp, ctx: &Ctx<State>) -> Result<(), Failure> {
        let home = &app.cluster.home;
        let worker = &app.cluster.workers[0];
        let wid = app.worker_id.as_str();

        let (id_line, paired) = admin_id(&worker.sb)?;
        if id_line != wid {
            return Err(Failure::mismatch(format!("{PROP}@worker-id"), wid, id_line));
        }
        if paired != ctx.state.paired {
            return Err(Failure::mismatch(
                format!("{PROP}@worker-paired"),
                ctx.state.paired,
                paired,
            ));
        }

        let state_opt = trust_state(home);
        match (ctx.state.paired, state_opt) {
            (false, None) => {}
            (true, None) => {
                return Err(Failure::assert(
                    format!("{PROP}@home-store"),
                    "paired model expects a home trust store",
                ));
            }
            (_, Some(state)) => {
                let role = state.get("role").and_then(Value::as_str).unwrap_or("");
                if role != "home" {
                    return Err(Failure::mismatch(format!("{PROP}@home-role"), "home", role));
                }
                let self_id = state
                    .get("self_id")
                    .and_then(Value::as_str)
                    .unwrap_or_default();
                if self_id.len() != 64
                    || !self_id
                        .bytes()
                        .all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase())
                {
                    return Err(Failure::assert(
                        format!("{PROP}@home-id"),
                        format!("invalid home self_id {self_id:?}"),
                    ));
                }
                let keys = names_keys(home);
                let peer = find_peer(&state, wid);
                if ctx.state.paired {
                    let Some(peer) = peer else {
                        return Err(Failure::assert(
                            format!("{PROP}@home-peer"),
                            "paired worker missing from home trust",
                        ));
                    };
                    if !peer["revoked_at"].is_null() || peer["paired_at"].as_u64().is_none() {
                        return Err(Failure::assert(
                            format!("{PROP}@home-peer-state"),
                            format!("home peer not live-paired: {peer}"),
                        ));
                    }
                    let grants: BTreeSet<String> = peer["grants"]
                        .as_array()
                        .map(|a| {
                            a.iter()
                                .filter_map(|v| v.as_str().map(str::to_owned))
                                .collect()
                        })
                        .unwrap_or_default();
                    let expected_grants: BTreeSet<String> = ctx
                        .state
                        .grants
                        .iter()
                        .map(|session| {
                            named_grant(home, session).ok_or_else(|| {
                                Failure::assert(
                                    format!("{PROP}@named-grant"),
                                    format!("missing named grant for session {session:?}"),
                                )
                            })
                        })
                        .collect::<Result<_, Failure>>()?;
                    if grants != expected_grants {
                        return Err(Failure::mismatch(
                            format!("{PROP}@home-grants"),
                            &expected_grants,
                            &grants,
                        ));
                    }
                    if keys != ctx.state.grants {
                        return Err(Failure::mismatch(
                            format!("{PROP}@session-index"),
                            &ctx.state.grants,
                            &keys,
                        ));
                    }
                } else if let Some(peer) = peer {
                    let revoked = peer["revoked_at"].as_u64().is_some();
                    let empty_grants = peer["grants"].as_array().is_some_and(Vec::is_empty);
                    let unpaired = peer["paired_at"].is_null();
                    if !(revoked && empty_grants && unpaired) {
                        return Err(Failure::assert(
                            format!("{PROP}@home-tombstone"),
                            format!("revoked worker still holds access: {peer}"),
                        ));
                    }
                    if !keys.is_empty() {
                        return Err(Failure::mismatch(
                            format!("{PROP}@session-index"),
                            Vec::<String>::new(),
                            &keys,
                        ));
                    }
                } else if !keys.is_empty() {
                    return Err(Failure::mismatch(
                        format!("{PROP}@session-index"),
                        Vec::<String>::new(),
                        &keys,
                    ));
                }
            }
        }

        let home_live = is_flock_held(&farm_path(&home.sb, "broker.lock"));
        let expect_home = ctx.state.paired && !ctx.state.grants.is_empty();
        if home_live != expect_home {
            return Err(Failure::mismatch(
                format!("{PROP}@home-broker"),
                expect_home,
                home_live,
            ));
        }
        let worker_live = is_flock_held(&farm_path(&worker.sb, "broker.lock"));
        if worker_live != ctx.state.paired {
            return Err(Failure::mismatch(
                format!("{PROP}@worker-broker"),
                ctx.state.paired,
                worker_live,
            ));
        }
        Ok(())
    }
}

pub fn tests() -> Vec<Box<dyn ErasedTest>> {
    if ba_tear_bb::gpu_enabled() {
        return Vec::new();
    }
    vec![test(FarmTopologyModel)]
}
