//! A reservation precedes every POST. Neither a timeout nor a successful DELETE proves
//! that billing has stopped. Failed cleanup leaves a durable, non-reusable liability.
use super::{
    Config, Globals, Launch, Selection,
    adapter::{
        Client, Creation, Presence, expand_region_preference, is_transient_capacity_refusal,
    },
    billing::{Instance, Plan, Request, Store},
    key, micro, registry,
};
use anyhow::{Context, Result, bail, ensure};
use ba_protocol::platform::{self, OwnerOnly};
use ba_supervisor::durable::now_secs;
use serde::Deserialize;
use serde_json::{Value, json};
use std::{
    fs::{File, OpenOptions},
    io::{Read, Write},
    path::Path,
    process::{Command, Stdio},
    thread,
    time::{Duration, Instant},
};

const BOOT_S: u64 = 300;
const CAPACITY_RETRY_BACKOFF: [Duration; 5] = [
    Duration::from_millis(500),
    Duration::from_millis(1000),
    Duration::from_millis(1500),
    Duration::from_millis(2000),
    Duration::from_millis(2000),
];

fn format_refusal(code: u16, detail: Option<&str>) -> String {
    match detail {
        Some(detail) if !detail.is_empty() => {
            format!("provider refused create (HTTP {code}): {detail}")
        }
        _ => format!("provider refused create (HTTP {code})"),
    }
}

/// Build placement attempts (at least 3: 1 initial + 2 retries, up to 6 when
/// advancing across a multi-datacenter preference) for transient HTTP
/// 400/429/503 capacity/placement refusals. When `allow_region_fallback` is
/// true (i.e. no datacenter-pinned network volume), try any remaining fallback
/// datacenters and advance past each leading datacenter in `initial` so a
/// depleted or unhealthy host/DC is not immediately re-selected. Single-DC,
/// unset-region, and volume-pinned presets retry `initial` with short backoff
/// so the provider can pick another machine.
fn capacity_retry_plans(
    initial: &[String],
    fallback: &[String],
    allow_region_fallback: bool,
) -> Vec<Vec<String>> {
    const MIN_ATTEMPTS: usize = 3;
    const MAX_ATTEMPTS: usize = 1 + CAPACITY_RETRY_BACKOFF.len();
    let mut plans = vec![initial.to_vec()];
    if allow_region_fallback {
        let extra: Vec<String> = fallback
            .iter()
            .filter(|dc| !initial.contains(dc))
            .cloned()
            .collect();
        if !extra.is_empty() {
            plans.push(extra);
        }
        for start in 1..initial.len() {
            let tail = initial[start..].to_vec();
            if !plans.contains(&tail) {
                plans.push(tail);
            }
        }
    }
    while plans.len() < MIN_ATTEMPTS {
        plans.push(initial.to_vec());
    }
    plans.truncate(MAX_ATTEMPTS);
    plans
}

/// Execute a single reserved `create`, retrying ONLY on definitive, transient
/// HTTP 400/429/503 capacity/placement refusals (never on unconfirmed `Err`,
/// timeouts, or non-capacity refusals).
fn create_with_capacity_retry(
    plans: &[Vec<String>],
    backoff: &[Duration],
    mut attempt: impl FnMut(&[String]) -> Result<Creation>,
    mut sleep: impl FnMut(Duration),
) -> Result<Creation> {
    let total = plans.len().max(1);
    for idx in 0..total {
        let dcs = plans.get(idx).map(Vec::as_slice).unwrap_or(&[]);
        match attempt(dcs)? {
            Creation::Refused { code, detail }
                if idx + 1 < total && is_transient_capacity_refusal(code, detail.as_deref()) =>
            {
                if let Some(&delay) = backoff.get(idx).or_else(|| backoff.last())
                    && !delay.is_zero()
                {
                    sleep(delay);
                }
            }
            outcome => return Ok(outcome),
        }
    }
    unreachable!("loop always returns on the final attempt")
}

// Resolve the installation before replacing the filename: on macOS the
// user's bin directory can contain a symlink to `ba` alone.
fn installed() -> Result<std::path::PathBuf> {
    Ok(std::env::current_exe()?.canonicalize()?)
}

fn admin(g: &Globals, args: &[&str]) -> Result<String> {
    let mut cmd = Command::new(installed()?.with_file_name(if cfg!(windows) {
        "ba-daemon.exe"
    } else {
        "ba-daemon"
    }));
    let output = cmd
        .arg("--farm-admin")
        .args(args)
        .env("BAKU_RUNTIME_DIR", crate::session::runtime_root(g))
        .env_remove("BAKU_TOKEN")
        .env_remove("BAKU_JOIN_TOKEN")
        .stdin(Stdio::null())
        .stderr(Stdio::null())
        .output()?;
    ensure!(
        output.status.success() && output.stdout.len() <= 16384,
        "farm broker refused the request; check the session, relay policy, identity and worker readiness"
    );
    Ok(String::from_utf8(output.stdout)
        .map_err(|_| anyhow::anyhow!("invalid private broker reply"))?
        .trim()
        .to_owned())
}
fn hex_id(id: &str) -> bool {
    id.len() == 32 && id.bytes().all(|c| c.is_ascii_hexdigit())
}

#[derive(Deserialize)]
struct Invite {
    id: String,
    token: String,
}

/// Hold all the necessary grant slots before sending the first paid POST.
/// Until an intent is durable, roll back unused invitations locally.
struct Batch<'a> {
    globals: &'a Globals,
    pending: Vec<Invite>,
}

impl Drop for Batch<'_> {
    fn drop(&mut self) {
        for ticket in &self.pending {
            let _ = admin(self.globals, &["revoke", &ticket.id]);
        }
    }
}

fn invite(g: &Globals, session: &str, lifetime: u64) -> Result<Invite> {
    let text = admin(g, &["invite", session, &lifetime.to_string()])?;
    let ticket: Invite =
        serde_json::from_str(&text).map_err(|_| anyhow::anyhow!("invalid broker invitation"))?;
    ensure!(
        hex_id(&ticket.id) && ticket.token.starts_with("bkt1_"),
        "invalid broker invitation"
    );
    Ok(ticket)
}

pub(super) fn permit(g: &Globals, ids: &str, manual: bool, cloud_only: bool) -> Result<String> {
    ensure!(
        ids.len() <= ba_protocol::farm::MAX_PEERS * 33 && ids.split(',').all(hex_id),
        "expected public invite ID(s)"
    );
    if manual {
        // The invite-only path has no provider lease to wait on. In the
        // gap between the last receipt and Ready the grant is still busy.
        await_ready(g, ids.split(','))?;
    }
    let session = g.session_name();
    let id = if cloud_only {
        admin(g, &["permit", &session, ids, "--cloud-only"])?
    } else {
        admin(g, &["permit", &session, ids])?
    };
    ensure!(hex_id(&id), "invalid operation permit");
    Ok(id)
}

fn inspect(g: &Globals, id: &str) -> Result<String> {
    let state = admin(g, &["inspect", id])?;
    ensure!(
        matches!(
            state.as_str(),
            "idle" | "busy" | "reconnecting" | "pending" | "gone"
        ),
        "unknown broker state"
    );
    Ok(state)
}

fn api(c: &Config) -> Result<Client<'_>> {
    Ok(Client {
        adapter: &c.adapter,
        key: key(&c.api_key_env)?,
    })
}

fn lock_file(path: &Path) -> Result<Option<File>> {
    ensure!(!path.is_symlink(), "invalid farm lock");
    let file = OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .owner_only()
        .open(path)?;
    match file.try_lock() {
        Ok(()) => Ok(Some(file)),
        Err(std::fs::TryLockError::WouldBlock) => Ok(None),
        Err(std::fs::TryLockError::Error(e)) => Err(e.into()),
    }
}
fn claim(store: &Store, row: &Instance) -> Result<Option<File>> {
    lock_file(&store.directory().join(format!("{}.use", row.tag)))
}

fn cost<'a>(
    s: &'a Selection,
    session: &'a str,
    c: &Config,
    render: bool,
    count: u32,
) -> Result<Request<'a>> {
    let preset = c
        .presets
        .get(&s.preset)
        .context("unknown provider preset")?;
    let keep_warm_s = s
        .keep
        .unwrap_or(if render { 0 } else { c.limits.idle_shutdown_s });
    ensure!(
        render || keep_warm_s > 0,
        "farm up needs a positive idle duration"
    );
    Ok(Request {
        session,
        preset: &s.preset,
        count,
        rate_micro: micro(&preset.max_usd_per_hour)?,
        keep_warm_s,
        now: now_secs(),
        max_usd_micro: s.cap,
    })
}

#[path = "reuse.rs"]
mod reuse;

// A pending worker whose token never reached readiness may be reaped after
// the startup bound. Any row touched after creation has already been leased;
// pending/warming afterwards is a reconnect or scene switch, not a dead boot.
fn pending_stale(row: &Instance, now: u64) -> bool {
    row.last_active == row.started_at && now.saturating_sub(row.started_at) >= BOOT_S
}

fn preflight(s: &Selection, session: &str, c: &Config, store: &Store) -> Result<(Plan, u32)> {
    let reusable = reuse::reusable(
        &store.ledger.instances,
        session,
        &s.preset,
        s.count,
        now_secs(),
        |row| Ok::<_, anyhow::Error>(claim(store, row)?.map(|file| (file, 0))),
    )?;
    let count = s.count - reusable.len() as u32;
    let plan = store
        .ledger
        .plan(c.policy()?, cost(s, session, c, true, count)?)?;
    Ok((plan, count))
}

fn configured_cloud_region() -> Option<String> {
    if let Ok(env_region) = std::env::var("BAKU_CLOUD_REGION") {
        let trimmed = env_region.trim();
        if !trimmed.is_empty() {
            return Some(trimmed.to_owned());
        }
    }
    for path in [
        ba_protocol::BaConfig::config_path(),
        platform::config_dir().join("farm-policy.json"),
    ] {
        if let Ok(raw) = std::fs::read_to_string(&path)
            && let Ok(val) = serde_json::from_str::<Value>(&raw)
            && let Some(region) = val
                .pointer("/cloud/region")
                .or_else(|| val.get("cloud_region"))
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
        {
            return Some(region.to_owned());
        }
    }
    None
}

fn effective_preset(c: &Config, s: &Selection) -> Result<super::Preset> {
    let mut preset = c
        .presets
        .get(&s.preset)
        .cloned()
        .context("unknown provider preset")?;
    if let Some(region) = s.region.clone().or_else(configured_cloud_region) {
        if c.adapter.supports_region_override() {
            preset.region = region;
        } else if s.region.is_some() {
            bail!("provider does not support --cloud-region placement overrides");
        }
    }
    if let Some(id) = &s.volume_id {
        preset.volume_id = id.clone();
    }
    if let Some(mount) = &s.volume_mount {
        preset.volume_mount = mount.clone();
    }
    c.adapter.check_preset(&preset, &c.namespace)?;
    Ok(preset)
}

pub(super) fn preset_is_gpu(s: &Selection) -> Result<bool> {
    let (c, _store) = registry::open(&s.provider, false)?;
    let preset = effective_preset(&c, s)?;
    Ok(preset.vram_gb > 0)
}

pub(super) fn new_instance_plan(g: &Globals, s: &Selection) -> Result<(u32, bool)> {
    let (c, store) = registry::open(&s.provider, false)?;
    let preset = effective_preset(&c, s)?;
    let (_plan, count) = preflight(s, &g.session_name(), &c, &store)?;
    Ok((count, !preset.volume_id.is_empty()))
}

pub(super) fn estimate(g: &Globals, s: &Selection) -> Result<Value> {
    let (c, store) = registry::open(&s.provider, false)?;
    let preset = effective_preset(&c, s)?;
    let (plan, count) = preflight(s, &g.session_name(), &c, &store)?;
    let mut out = json!({
        "dry_run": true,
        "provider": s.provider,
        "preset": s.preset,
        "new": count,
        "reusable_if_ready": s.count - count,
        "reservation": plan,
        "max_lifetime_s": c.limits.max_lifetime_s
    });
    if !preset.region.is_empty() {
        out["region"] = json!(preset.region);
    }
    if !preset.volume_id.is_empty() {
        out["volume_id"] = json!(preset.volume_id);
        out["volume_mount"] = json!(preset.volume_mount);
    }
    if let Some(image) = &s.image {
        out["image"] = json!(image);
    }
    Ok(out)
}

/// Reconfirm exact ownership even for an ID returned by a create. A 409 while starting
/// or an asynchronous cancel does not free the reservation.
fn settled(status: Presence, listed: bool, observed: bool, age: u64) -> bool {
    // A positive list result and a missing detail are contradictory. An
    // asynchronous receipt may also predate both indexes for up to BOOT_S.
    !listed
        && match status {
            Presence::Live => false,
            Presence::Terminal => true,
            Presence::Missing => observed || age >= BOOT_S,
        }
}

fn destroy(c: &Config, store: &mut Store, row: &Instance) -> Result<bool> {
    let api = api(c)?;
    let ns = &c.namespace;
    let listing = api.list(ns, &row.tag);
    // Pagination or a temporary list failure cannot prevent us from issuing
    // a verified delete for an ID we already know. Keep the liability until
    // the complete list is available to rule out a second matching instance.
    let complete = listing.is_ok();
    let mut ids = listing.unwrap_or_default();
    let listed = ids.len();
    if let Some(id) = &row.id
        && !ids.contains(id)
    {
        ids.push(id.clone());
    }
    if ids.is_empty() {
        // No acknowledgement: an eventually consistent list may miss the instance.
        // Never replay the POST or substitute a different launch.
        // With no acknowledgement at all retain the full charge through
        // the provider deadline and stop allowance, even if a list is empty.
        return Ok(complete && now_secs() >= row.expires_at.saturating_add(120));
    }
    let mut done = complete;
    for (index, id) in ids.into_iter().enumerate() {
        let status = api.status(ns, &id, &row.tag)?;
        if status == Presence::Live {
            if row.id.is_none() || !row.observed_live {
                ensure!(!id.contains(key(&c.api_key_env)?), "invalid recovered ID");
                let entry = store
                    .ledger
                    .instances
                    .iter_mut()
                    .find(|r| r.tag == row.tag)
                    .context("missing reservation")?;
                if entry.id.is_none() {
                    entry.id = Some(id.clone());
                    entry.recovered = true;
                }
                if entry.id.as_ref() == Some(&id) {
                    entry.observed_live = true;
                }
                // An asynchronous delete may outlive this process. Persist
                // the recovered ID before it can vanish from list results.
                store.save()?;
            }
            api.terminate(ns, &id)?;
            done &= api.status(ns, &id, &row.tag)? != Presence::Live;
        } else {
            done &= settled(
                status,
                index < listed,
                row.observed_live,
                now_secs().saturating_sub(row.started_at),
            );
        }
    }
    // Always confirm against a fresh, complete list. Even an initially empty
    // list can be stale: a known ID may have returned Live and triggered DELETE.
    Ok(done && api.list(ns, &row.tag)?.is_empty())
}

fn retire(g: &Globals, store: &mut Store, c: &Config, tag: &str) -> Result<()> {
    let Some(row) = store.ledger.instances.iter_mut().find(|r| r.tag == tag) else {
        return Ok(());
    };
    row.retiring = true;
    let row = row.clone();
    store.save()?;
    let revoked = inspect(g, &row.invite).is_ok_and(|state| state == "gone")
        || admin(g, &["revoke", &row.invite]).is_ok();
    // Loss of contact with the broker must not prevent an independent API delete.
    let terminal = destroy(c, store, &row)?;
    ensure!(
        terminal && revoked,
        "cloud termination still pending; run ba farm reconcile"
    );
    store.ledger.release(tag, now_secs())?;
    store.save()?;
    let _ = std::fs::remove_file(store.directory().join(format!("{tag}.use")));
    Ok(())
}

fn reconcile(g: &Globals, store: &mut Store, c: &Config, all: bool, live: bool) -> Result<()> {
    let mut failed = false;
    for row in store.ledger.instances.clone() {
        let now = now_secs();
        let mut remove = all
            || row.retiring
            || row.id.is_none()
            || now >= row.expires_at
            || now < row.last_active;
        if !remove {
            match inspect(g, &row.invite).as_deref() {
                Ok(state @ ("idle" | "busy")) => {
                    // An explicit --invite job holds the grant, not a provider
                    // file lock. Its active lease is not idle time either.
                    if state == "busy" || claim(store, &row)?.is_none() {
                        let entry = store
                            .ledger
                            .instances
                            .iter_mut()
                            .find(|r| r.tag == row.tag)
                            .unwrap();
                        entry.touch(now);
                        store.ledger.updated_at = store.ledger.updated_at.max(now);
                        store.save()?;
                    } else {
                        remove = row.due(now);
                    }
                }
                Ok("reconnecting") => {
                    // Worker disconnected mid-lease and is in the >= 60 s grace
                    // window. Probe provider health immediately and push verdict
                    // to the broker: dead/unhealthy pods fail fast, healthy pods
                    // keep their lease while mesh/direct self-healing runs. An
                    // unclaimed survivor still obeys its idle/hard deadline.
                    let mut dead = false;
                    if let Some(id) = &row.id
                        && let Ok(client) = api(c)
                    {
                        let verdict = client.health(&c.namespace, id, &row.tag);
                        let _ = admin(g, &["health", &row.invite, verdict.as_str()]);
                        dead = matches!(
                            verdict,
                            super::adapter::Health::Unhealthy | super::adapter::Health::Terminated
                        );
                    }
                    remove = dead || (claim(store, &row)?.is_some() && row.due(now));
                }
                Ok("pending") => {
                    // A paired worker may need a new probe after reconnect.
                    // BOOT_S bounds unclaimed startup, not the age of a live
                    // render. acquire() enforces its own readiness deadline.
                    remove =
                        claim(store, &row)?.is_some() && (pending_stale(&row, now) || row.due(now));
                }
                Ok(_) => remove = true,
                Err(_) => {
                    // An inaccessible broker is not a confirmed lost grant.
                    failed = true;
                    remove = row.due(now) && claim(store, &row)?.is_some();
                }
            }
        }
        if live
            && !remove
            && let Some(id) = &row.id
        {
            match api(c)?.status(&c.namespace, id, &row.tag) {
                Ok(Presence::Live) => {
                    if !row.observed_live {
                        let entry = store
                            .ledger
                            .instances
                            .iter_mut()
                            .find(|r| r.tag == row.tag)
                            .context("missing reservation")?;
                        entry.observed_live = true;
                        store.save()?;
                    }
                }
                Ok(Presence::Missing)
                    if !row.observed_live && now.saturating_sub(row.started_at) < BOOT_S =>
                {
                    failed = true
                }
                Ok(Presence::Missing | Presence::Terminal) => remove = true,
                Err(_) => failed = true,
            }
        }
        if remove && retire(g, store, c, &row.tag).is_err() {
            failed = true;
        }
    }
    ensure!(
        !failed,
        "provider or grant cleanup unconfirmed; reservations retained, run ba farm reconcile"
    );
    Ok(())
}

pub(super) fn control(g: &Globals, name: &str, verb: &str) -> Result<Value> {
    let (c, mut store) = registry::open(name, verb != "status")?;
    if verb != "status" && !store.ledger.instances.is_empty() {
        // A failed restart must not prevent the operator from returning machines.
        let watcher = start_watcher(g, name, &c);
        reconcile(g, &mut store, &c, verb == "down", true)?;
        if !store.ledger.instances.is_empty() {
            watcher?;
        }
    }
    // The ledger is a provider-specific liability, not a live roster.
    // Report the broker-wide live total from the same sample as the UI.
    // Status stays read-only and never needs provider credentials or traffic.
    let live = ba_supervisor::farm::snapshot(&crate::session::runtime_root(g), true)
        .filter(|s| s["role"] == "home" && s["stale"] == false)
        .and_then(|mut s| s.get_mut("cloud_summary").map(Value::take));
    Ok(
        json!({"provider":name,"cloud_summary":live,"instances":store.ledger.instances,"spent_micro":store.ledger.spent_micro,
        "limits":c.limits}),
    )
}

/// Reaper handshake precedes any create. We hold the ledger until the new watcher is
/// running or confirms a current owner. An owner exits under that same ledger lock.
fn start_watcher(g: &Globals, name: &str, c: &Config) -> Result<()> {
    let mut cmd = Command::new(installed()?);
    cmd.env_clear();
    for var in [
        "HOME",
        "USERPROFILE",
        "APPDATA",
        "LOCALAPPDATA",
        "SystemRoot",
        "PATH",
        "TEMP",
        "TMP",
        "TMPDIR",
        "XDG_CONFIG_HOME",
        "XDG_STATE_HOME",
        "BAKU_CONFIG",
        "BAKU_GPU",
        "BAKU_CYCLES_DEVICE",
    ] {
        if let Some(value) = std::env::var_os(var) {
            cmd.env(var, value);
        }
    }
    #[cfg(feature = "test-hooks")]
    if let Some(v) = std::env::var_os("BAKU_FARM_MOCK_HTTP") {
        cmd.env("BAKU_FARM_MOCK_HTTP", v);
    }
    cmd.env("BAKU_STATE_DIR", platform::state_dir())
        .env("BAKU_RUNTIME_DIR", crate::session::runtime_root(g))
        .env(&c.api_key_env, key(&c.api_key_env)?)
        .args(["farm", "__reap", "--provider", name])
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null());
    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt;
        cmd.process_group(0);
    }
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(0x0800_0000);
    }
    let mut child = cmd.spawn()?;
    let mut ready = [0];
    child
        .stdout
        .take()
        .context("missing reaper pipe")?
        .read_exact(&mut ready)?;
    ensure!(ready == [1], "cloud reaper failed to start");
    thread::spawn(move || {
        let _ = child.wait();
    });
    Ok(())
}

pub(super) fn watch(g: &Globals, name: &str) -> Result<()> {
    let ownership = lock_file(&registry::watcher_lock(name)?)?;
    std::io::stdout().write_all(&[1])?;
    std::io::stdout().flush()?;
    let Some(ownership) = ownership else {
        return Ok(());
    };
    let mut next = Instant::now();
    loop {
        {
            let (c, mut store) = registry::open(name, true)?;
            let live = Instant::now() >= next;
            if live {
                next = Instant::now() + Duration::from_secs(30);
            }
            let _ = reconcile(g, &mut store, &c, false, live);
            if store.ledger.instances.is_empty() {
                drop(ownership);
                return Ok(());
            }
        }
        thread::sleep(Duration::from_secs(2));
    }
}

/// OS locks disappear on client death. While held, idle expiry cannot interrupt
/// staging or publication. Hard expiry always wins. Drop starts the warm clock.
pub(super) struct Lease<'a> {
    globals: &'a Globals,
    selection: &'a Selection,
    pub(super) ids: Vec<String>,
    claims: Vec<File>,
    created: Vec<String>,
    committed: bool,
    keep: u64,
}
impl Lease<'_> {
    pub(super) fn summary(&self) -> Value {
        json!({"provider":self.selection.provider,"created":self.created.len(),
            "reused":self.ids.len()-self.created.len(),"invites":self.ids})
    }
    fn finish(&self) -> Result<()> {
        let (c, mut store) = registry::open(&self.selection.provider, true)?;
        let now = now_secs();
        let mut tags = Vec::new();
        for row in &mut store.ledger.instances {
            if !self.ids.contains(&row.invite) {
                continue;
            }
            if !self.committed {
                if self.created.contains(&row.tag) {
                    tags.push(row.tag.clone());
                }
            } else if self.keep == 0 || now >= row.expires_at {
                tags.push(row.tag.clone());
            } else {
                row.keep_warm_s = self.keep;
                row.touch(now);
            }
        }
        store.ledger.updated_at = store.ledger.updated_at.max(now);
        store.save()?;
        let mut failed = false;
        for tag in tags {
            if retire(self.globals, &mut store, &c, &tag).is_err() {
                failed = true;
            }
        }
        ensure!(!failed, "cloud termination pending");
        Ok(())
    }
}
impl Drop for Lease<'_> {
    fn drop(&mut self) {
        if !self.ids.is_empty() && self.finish().is_err() {
            eprintln!("Cloud cleanup pending; check ba farm status and run ba farm reconcile.");
        }
    }
}

pub(super) fn acquire<'a>(g: &'a Globals, s: &'a Selection, render: bool) -> Result<Lease<'a>> {
    let mut lease = Lease {
        globals: g,
        selection: s,
        ids: Vec::new(),
        claims: Vec::new(),
        created: Vec::new(),
        committed: false,
        keep: 0,
    };
    let session = g.session_name();
    {
        // Declared after the lease so rollback always runs after this lock is released.
        let (c, mut store) = registry::open(&s.provider, true)?;
        if let Err(error) = preflight(s, &session, &c, &store) {
            // A different session's revoked or expired row can fill the
            // last slot. Settle it before retrying admission. Never subtract
            // it speculatively, or contact a provider for a healthy full pool.
            let now = now_secs();
            store.ledger.check_clock(now)?;
            if !store.ledger.instances.iter().any(|row| {
                row.due(now)
                    || row.id.is_none()
                    || matches!(
                        inspect(g, &row.invite).as_deref(),
                        Ok("gone" | "reconnecting" | "pending")
                    )
            }) {
                return Err(error);
            }
            // The mandatory reconcile and ledger.plan below run under this
            // same transaction, before inviting or provisioning any worker.
        }
        let policy = c.policy()?;
        let resolved_preset = effective_preset(&c, s)?;
        let preset = &resolved_preset;
        start_watcher(g, &s.provider, &c)?;
        reconcile(g, &mut store, &c, false, true)?;
        let mut gone = Vec::new();
        let candidates = reuse::reusable(
            &store.ledger.instances,
            &session,
            &s.preset,
            s.count,
            now_secs(),
            |row| -> Result<_> {
                let Some(file) = claim(&store, row)? else {
                    return Ok(None);
                };
                let state = inspect(g, &row.invite)?;
                if state == "gone" {
                    gone.push(row.tag.clone());
                }
                Ok(reuse::rank(&state).map(|rank| (file, rank)))
            },
        )?;
        for tag in gone {
            retire(g, &mut store, &c, &tag)?;
        }
        for (invite, file) in candidates {
            lease.claims.push(file);
            lease.ids.push(invite);
        }
        let count = s.count - lease.ids.len() as u32;
        let req = cost(s, &session, &c, render, count)?;
        lease.keep = req.keep_warm_s;
        let plan = store.ledger.plan(policy, req)?;
        let api = api(&c)?;
        let data_centers = if count > 0 {
            api.resolve_data_centers(preset)?
        } else {
            Vec::new()
        };
        let fallback_dcs = if count > 0 && !data_centers.is_empty() && !preset.region.is_empty() {
            expand_region_preference(&preset.region)
                .map(|(_, dcs)| dcs)
                .unwrap_or_default()
        } else {
            Vec::new()
        };
        let retry_plans =
            capacity_retry_plans(&data_centers, &fallback_dcs, preset.volume_id.is_empty());
        let mut batch = Batch {
            globals: g,
            pending: Vec::new(),
        };
        for _ in 0..count {
            batch
                .pending
                .push(invite(g, &session, policy.max_lifetime_s)?);
        }
        batch.pending.reverse();
        while let Some(ticket) = batch.pending.last() {
            let quote = api.quote(preset, &c.namespace)?;
            ensure!(
                quote != 0 && quote <= req.rate_micro,
                "live quote {quote} micro-USD/h exceeds preset ceiling {} micro-USD/h",
                req.rate_micro
            );
            ensure!(
                inspect(g, &ticket.id)? == "pending",
                "grant expired during batch admission"
            );
            let now = now_secs();
            let tag = store.ledger.reserve(
                policy,
                Request {
                    count: 1,
                    now,
                    ..req
                },
                &ticket.id,
            )?;
            lease.ids.push(ticket.id.clone());
            lease.created.push(tag.clone());
            let row = store
                .ledger
                .instances
                .last()
                .context("missing reservation")?;
            lease
                .claims
                .push(claim(&store, row)?.context("machine already reserved")?);
            store.save()?;
            let ticket = batch.pending.pop().context("missing batch invitation")?;
            let expires_at = row.expires_at;
            let outcome = create_with_capacity_retry(
                &retry_plans,
                &CAPACITY_RETRY_BACKOFF,
                |dcs| {
                    let launch = Launch {
                        namespace: &c.namespace,
                        preset,
                        data_centers: dcs.to_vec(),
                        image: s.image.as_deref().unwrap_or(&c.image),
                        tag: &tag,
                        token: &ticket.token,
                        expires_at,
                        lifetime_s: policy.max_lifetime_s,
                        budget_micro: plan.unit_micro,
                    };
                    api.create(&launch)
                },
                thread::sleep,
            )
            .context("create unconfirmed; reserved for reconciliation")?;
            let (id, observed_live) = match outcome {
                Creation::Accepted { id, observed_live } => (id, observed_live),
                Creation::Refused { code, detail } => {
                    // We still hold the ledger lock and this is precisely the
                    // intent just appended. No machine, hence no elapsed charge.
                    // Roll back earlier launches normally, even mid-batch.
                    admin(g, &["revoke", &ticket.id])?;
                    store.ledger.instances.pop();
                    store.save()?;
                    lease.claims.pop();
                    lease.ids.pop();
                    lease.created.pop();
                    let _ = std::fs::remove_file(store.directory().join(format!("{tag}.use")));
                    bail!("{}", format_refusal(code, detail.as_deref()));
                }
            };
            ensure!(
                !id.contains(&ticket.token) && !id.contains(key(&c.api_key_env)?),
                "invalid provider identity"
            );
            let row = store.ledger.instances.last_mut().unwrap();
            row.id = Some(id);
            row.observed_live = observed_live;
            store.save()?;
        }
    }
    await_ready(g, lease.ids.iter().map(String::as_str))?;
    lease.committed = true;
    Ok(lease)
}

fn await_ready<'a>(g: &Globals, ids: impl Iterator<Item = &'a str> + Clone) -> Result<()> {
    let started = Instant::now();
    loop {
        let mut ready = true;
        for id in ids.clone() {
            let state = inspect(g, id)?;
            match state.as_str() {
                "idle" => (),
                state if reuse::rank(state).is_some() => ready = false,
                _ => bail!("cloud worker disappeared or became unavailable"),
            }
        }
        if ready {
            return Ok(());
        }
        ensure!(
            started.elapsed() < Duration::from_secs(BOOT_S),
            "cloud worker readiness timed out; check relay, ABI, GPU and sandbox"
        );
        thread::sleep(Duration::from_millis(350));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn instance(started: u64, keep_warm_s: u64) -> Instance {
        Instance {
            tag: format!("ba-001122334455-{:016x}", started),
            invite: format!("{:032x}", started),
            id: Some("pod-1".into()),
            observed_live: true,
            recovered: false,
            preset: "render".into(),
            session: "shot".into(),
            rate_micro: 1_000_000,
            started_at: started,
            last_active: started,
            keep_warm_s,
            keep_warm_until: started + keep_warm_s,
            expires_at: started + 600,
            retiring: false,
            reserved_micro: 1,
        }
    }

    #[test]
    fn pending_startup_is_bounded_only_until_the_first_lease_touch() {
        let mut pod = instance(100, 360);
        assert!(!pending_stale(&pod, 100 + BOOT_S - 1));
        assert!(pending_stale(&pod, 100 + BOOT_S));
        pod.touch(350);
        // Reconnect at age 310s: idle for only 60s, not an expired boot.
        assert!(!pending_stale(&pod, 410));
        assert!(!pod.due(410));
        assert!(pod.due(pod.expires_at));
    }

    #[test]
    fn terminal_before_first_live_poll_and_eventually_consistent_reads() {
        assert!(settled(Presence::Terminal, false, false, 1));
        assert!(!settled(Presence::Missing, false, false, BOOT_S - 1));
        assert!(settled(Presence::Missing, false, false, BOOT_S));
        assert!(!settled(Presence::Missing, true, true, BOOT_S + 1));
        assert!(!settled(Presence::Terminal, true, true, BOOT_S + 1));
        assert!(!settled(Presence::Live, false, true, BOOT_S + 1));
    }

    #[test]
    fn capacity_retry_falls_back_across_regions_and_respects_volume_pinning() {
        let initial = vec!["EU-RO-1".to_owned(), "EU-NL-1".to_owned()];
        let fallback = vec![
            "EU-RO-1".to_owned(),
            "EU-NL-1".to_owned(),
            "EU-CZ-1".to_owned(),
        ];
        assert_eq!(
            capacity_retry_plans(&initial, &fallback, true),
            vec![
                vec!["EU-RO-1".to_owned(), "EU-NL-1".to_owned()],
                vec!["EU-CZ-1".to_owned()],
                vec!["EU-NL-1".to_owned()],
            ]
        );
        // Volume-pinned preset must not drift to other datacenters.
        assert_eq!(
            capacity_retry_plans(&initial, &fallback, false),
            vec![initial.clone(), initial.clone(), initial.clone()]
        );

        let plans = capacity_retry_plans(&initial, &fallback, true);
        let mut seen = Vec::new();
        let mut sleeps = 0usize;
        let res = create_with_capacity_retry(
            &plans,
            &[Duration::from_millis(1), Duration::from_millis(2)],
            |dcs| {
                seen.push(dcs.to_vec());
                if seen.len() == 1 {
                    Ok(Creation::Refused {
                        code: 400,
                        detail: Some("no available machines in EU-RO-1".into()),
                    })
                } else {
                    Ok(Creation::Accepted {
                        id: "pod-ok".into(),
                        observed_live: true,
                    })
                }
            },
            |_| sleeps += 1,
        )
        .unwrap();
        assert!(matches!(res, Creation::Accepted { ref id, .. } if id == "pod-ok"));
        assert_eq!(seen.len(), 2);
        assert_eq!(seen[1], vec!["EU-CZ-1".to_owned()]);
        assert_eq!(sleeps, 1);

        // Non-capacity 400 and unconfirmed Err must never retry.
        let mut calls = 0usize;
        let refused = create_with_capacity_retry(
            &plans,
            &[Duration::ZERO, Duration::ZERO],
            |_| {
                calls += 1;
                Ok(Creation::Refused {
                    code: 400,
                    detail: Some("insufficient funds".into()),
                })
            },
            |_| panic!("must not sleep on non-capacity refusal"),
        )
        .unwrap();
        assert_eq!(calls, 1);
        assert!(matches!(refused, Creation::Refused { code: 400, .. }));

        let mut err_calls = 0usize;
        let err = create_with_capacity_retry(
            &plans,
            &[Duration::ZERO, Duration::ZERO],
            |_| {
                err_calls += 1;
                bail!("provider did not confirm creation")
            },
            |_| panic!("must not sleep on unconfirmed error"),
        );
        assert!(err.is_err());
        assert_eq!(err_calls, 1);

        assert_eq!(
            format_refusal(400, Some("no available machines")),
            "provider refused create (HTTP 400): no available machines"
        );
        assert_eq!(format_refusal(400, None), "provider refused create (HTTP 400)");
    }

    #[test]
    fn capacity_retry_advances_across_multi_dc_and_retries_runpod_host_refusals() {
        let (_, dcs) =
            expand_region_preference("EU-RO-1,EUR-IS-1,EUR-IS-2,US-IL-1,US-NC-1").unwrap();
        let plans = capacity_retry_plans(&dcs, &dcs, true);
        assert_eq!(
            plans,
            vec![
                dcs[0..].to_vec(),
                dcs[1..].to_vec(),
                dcs[2..].to_vec(),
                dcs[3..].to_vec(),
                dcs[4..].to_vec(),
            ]
        );

        let refusals = [
            (
                400,
                "This machine does not have the resources to deploy your pod. Please try a different machine",
            ),
            (
                400,
                "There are no longer any instances available with the requested specifications",
            ),
            (429, "no available machines right now"),
            (503, "out of stock in US-IL-1"),
        ];
        let mut seen = Vec::new();
        let mut delays = Vec::new();
        let res = create_with_capacity_retry(
            &plans,
            &[Duration::from_millis(1), Duration::from_millis(2)],
            |attempt_dcs| {
                let idx = seen.len();
                seen.push(attempt_dcs.to_vec());
                if let Some(&(code, msg)) = refusals.get(idx) {
                    Ok(Creation::Refused {
                        code,
                        detail: Some(msg.into()),
                    })
                } else {
                    Ok(Creation::Accepted {
                        id: "pod-us-nc".into(),
                        observed_live: true,
                    })
                }
            },
            |d| delays.push(d),
        )
        .unwrap();
        assert!(matches!(res, Creation::Accepted { ref id, .. } if id == "pod-us-nc"));
        assert_eq!(seen.len(), 5);
        assert_eq!(seen[4], vec!["US-NC-1".to_owned()]);
        assert_eq!(
            delays,
            vec![
                Duration::from_millis(1),
                Duration::from_millis(2),
                Duration::from_millis(2),
                Duration::from_millis(2),
            ]
        );

        // Single-DC retries the same datacenter so the provider can pick another host.
        let single = vec!["EU-RO-1".to_owned()];
        let single_plans = capacity_retry_plans(&single, &single, true);
        assert_eq!(single_plans, vec![single.clone(), single.clone(), single]);
        let mut single_calls = 0usize;
        let single_res = create_with_capacity_retry(
            &single_plans,
            &[Duration::from_millis(1)],
            |_| {
                single_calls += 1;
                if single_calls == 1 {
                    Ok(Creation::Refused {
                        code: 400,
                        detail: Some(
                            "This machine does not have the resources to deploy your pod. Please try a different machine".into(),
                        ),
                    })
                } else {
                    Ok(Creation::Accepted {
                        id: "pod-eu-2".into(),
                        observed_live: true,
                    })
                }
            },
            |_| {},
        )
        .unwrap();
        assert!(matches!(single_res, Creation::Accepted { ref id, .. } if id == "pod-eu-2"));
        assert_eq!(single_calls, 2);

        // Genuine config / auth errors must fail fast without retrying.
        for (code, msg) in [
            (400, "invalid image digest"),
            (400, "invalid gpuTypeId: BAD_GPU"),
            (401, "unauthorized"),
            (403, "forbidden"),
            (422, "unknown gpu type"),
        ] {
            let mut calls = 0usize;
            let out = create_with_capacity_retry(
                &plans,
                &[Duration::from_millis(1)],
                |_| {
                    calls += 1;
                    Ok(Creation::Refused {
                        code,
                        detail: Some(msg.into()),
                    })
                },
                |_| panic!("must not retry ({code}, {msg})"),
            )
            .unwrap();
            assert_eq!(calls, 1, "expected fail-fast for ({code}, {msg})");
            assert!(matches!(out, Creation::Refused { code: c, .. } if c == code));
        }
    }
}
