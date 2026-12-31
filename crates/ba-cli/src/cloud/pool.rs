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

/// True when a provider refusal on a preset means that GPU SKU / preset is
/// unavailable or out of stock and provisioning should advance immediately to
/// the next preset in the ordered fallback list. Never masks billing, auth, or
/// invalid-image errors.
fn is_preset_fallback_refusal(code: u16, detail: Option<&str>) -> bool {
    if is_transient_capacity_refusal(code, detail) {
        return true;
    }
    if matches!(code, 400 | 404 | 409 | 422 | 429 | 503)
        && let Some(d) = detail
    {
        let lower = d.to_ascii_lowercase();
        let non_capacity = [
            "fund", "balance", "credit", "billing", "payment", "unauthorized", "forbidden",
            "api key", "invalid token", "invalid image",
        ];
        if non_capacity.iter().any(|w| lower.contains(w)) {
            return false;
        }
        return [
            "stock",
            "capacity",
            "unavailable",
            "available",
            "supply",
            "no gpu",
            "not found",
            "no resources",
            "insufficient",
        ]
        .iter()
        .any(|w| lower.contains(w));
    }
    false
}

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

fn daemon_exe() -> Result<std::path::PathBuf> {
    Ok(installed()?.with_file_name(if cfg!(windows) {
        "ba-daemon.exe"
    } else {
        "ba-daemon"
    }))
}

fn admin(g: &Globals, args: &[&str]) -> Result<String> {
    let mut cmd = Command::new(daemon_exe()?);
    cmd.arg("--farm-admin")
        .args(args)
        .env("BAKU_RUNTIME_DIR", crate::session::runtime_root(g))
        .env_remove("BAKU_TOKEN")
        .env_remove("BAKU_JOIN_TOKEN")
        .stdin(Stdio::null())
        .stderr(Stdio::piped());
    // When `invite` launches a Home broker on this machine, forward Home's
    // captured cloud keys so Home can also broker paired LAN-peer requests.
    if args.first() == Some(&"invite") {
        super::apply_captured_keys(&mut cmd);
    }
    let output = cmd.output().context("spawning ba-daemon --farm-admin")?;
    if !output.status.success() {
        let verb = args.first().copied().unwrap_or("request");
        let stderr = String::from_utf8_lossy(&output.stderr);
        let detail = stderr.trim();
        if detail.is_empty() {
            bail!(
                "farm broker refused '{verb}' (status {}); check the session, relay policy, identity and worker readiness",
                output.status
            );
        }
        bail!(
            "farm broker refused '{verb}' (status {}): {detail}",
            output.status
        );
    }
    ensure!(
        output.stdout.len() <= 16384,
        "farm broker reply exceeded expected size"
    );
    Ok(String::from_utf8(output.stdout)
        .map_err(|_| anyhow::anyhow!("invalid private broker reply"))?
        .trim()
        .to_owned())
}

/// Query paired Home's strictly non-secret cloud provider catalog over `BCB1`.
pub(super) fn remote_catalog(
    g: &Globals,
) -> Result<ba_protocol::farm::cloud_broker::ProviderCatalog> {
    let output = Command::new(daemon_exe()?)
        .args(["--farm-admin", "cloud-providers"])
        .env("BAKU_RUNTIME_DIR", crate::session::runtime_root(g))
        .env_remove("BAKU_TOKEN")
        .env_remove("BAKU_JOIN_TOKEN")
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .output()?;
    if !output.status.success() {
        let err = String::from_utf8_lossy(&output.stderr).trim().to_owned();
        bail!(
            "{}",
            if err.is_empty() {
                "failed to query paired Home cloud providers".to_owned()
            } else {
                err
            }
        );
    }
    ba_protocol::farm::cloud_broker::ProviderCatalog::decode_le(&output.stdout)
        .map_err(anyhow::Error::msg)
}

/// Register a one-shot `BCB1`-encoded `CloudSelection` with the local paired
/// worker broker and return its 32-hex operation permit ID.
pub(super) fn prepare_remote_forward(
    g: &Globals,
    selection: &ba_protocol::farm::cloud_broker::CloudSelection,
) -> Result<String> {
    let encoded = selection.encode_le().map_err(anyhow::Error::msg)?;
    let mut child = Command::new(daemon_exe()?)
        .args(["--farm-admin", "cloud-forward-prepare"])
        .env("BAKU_RUNTIME_DIR", crate::session::runtime_root(g))
        .env_remove("BAKU_TOKEN")
        .env_remove("BAKU_JOIN_TOKEN")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()?;
    if let Some(mut stdin) = child.stdin.take() {
        stdin.write_all(&encoded)?;
        stdin.flush()?;
    }
    let output = child.wait_with_output()?;
    if !output.status.success() {
        let err = String::from_utf8_lossy(&output.stderr).trim().to_owned();
        bail!(
            "{}",
            if err.is_empty() {
                "failed to prepare forwarded cloud render on paired worker broker".to_owned()
            } else {
                err
            }
        );
    }
    let id = String::from_utf8(output.stdout)
        .map_err(|_| anyhow::anyhow!("invalid cloud-forward permit"))?
        .trim()
        .to_owned();
    ensure!(hex_id(&id), "invalid cloud-forward permit");
    Ok(id)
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
    let ready_ids;
    let active_ids = if manual {
        // The invite-only path has no provider lease to wait on. In the
        // gap between the last receipt and Ready the grant is still busy.
        let requested: Vec<String> = ids.split(',').map(str::to_owned).collect();
        let outcome = await_ready(g, &requested)?;
        if !outcome.dead.is_empty() {
            eprintln!(
                "warning: dropping {} unavailable cloud worker(s), continuing with {}: {}",
                outcome.dead.len(),
                outcome.ready.len(),
                format_dead(&outcome.dead)
            );
        }
        ready_ids = outcome.ready.join(",");
        ready_ids.as_str()
    } else {
        ids
    };
    let session = g.session_name();
    let id = if cloud_only {
        admin(g, &["permit", &session, active_ids, "--cloud-only"])?
    } else {
        admin(g, &["permit", &session, active_ids])?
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

/// Resolve the ordered preset candidate list for `s`: explicit
/// comma-separated `--preset a,b,c` when given, else provider's
/// `default_presets`. Every candidate is validated against `c.presets`.
pub(super) fn preset_candidates(c: &Config, s: &Selection) -> Result<Vec<String>> {
    let list = if !s.preset.is_empty() {
        super::parse_preset_list(&s.preset)?
    } else if !c.default_presets.is_empty() {
        c.default_presets.clone()
    } else {
        bail!("missing --preset (and provider '{}' has no default_presets); see ba farm --help", s.provider);
    };
    for name in &list {
        ensure!(
            c.presets.contains_key(name),
            "unknown provider preset '{name}' for provider '{}'",
            s.provider
        );
    }
    Ok(list)
}

fn cost_for<'a>(
    s: &Selection,
    session: &'a str,
    preset_name: &'a str,
    c: &Config,
    render: bool,
    count: u32,
) -> Result<Request<'a>> {
    let preset = c
        .presets
        .get(preset_name)
        .with_context(|| format!("unknown provider preset '{preset_name}'"))?;
    let keep_warm_s = s
        .keep
        .unwrap_or(if render { 0 } else { c.limits.idle_shutdown_s });
    ensure!(
        render || keep_warm_s > 0,
        "farm up needs a positive idle duration"
    );
    Ok(Request {
        session,
        preset: preset_name,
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
    let candidates = preset_candidates(c, s)?;
    let reusable = reuse::reusable(
        &store.ledger.instances,
        session,
        &candidates,
        s.count,
        now_secs(),
        |row| Ok::<_, anyhow::Error>(claim(store, row)?.map(|file| (file, 0))),
    )?;
    let count = s.count - reusable.len() as u32;
    let policy = c.policy()?;
    // Succeed preflight if at least one ordered preset candidate fits the
    // ledger policy/budget (using the first fitting candidate for the plan).
    let mut last_err = None;
    for preset_name in &candidates {
        match store
            .ledger
            .plan(policy, cost_for(s, session, preset_name, c, true, count)?)
        {
            Ok(plan) => return Ok((plan, count)),
            Err(err) => last_err = Some(err),
        }
    }
    Err(last_err.unwrap().into())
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

fn effective_preset_named(c: &Config, s: &Selection, preset_name: &str) -> Result<super::Preset> {
    let mut preset = c
        .presets
        .get(preset_name)
        .cloned()
        .with_context(|| format!("unknown provider preset '{preset_name}'"))?;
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

fn effective_presets(c: &Config, s: &Selection) -> Result<Vec<(String, super::Preset)>> {
    let names = preset_candidates(c, s)?;
    let mut out = Vec::with_capacity(names.len());
    for name in names {
        let preset = effective_preset_named(c, s, &name)?;
        out.push((name, preset));
    }
    Ok(out)
}

pub(super) fn preset_is_gpu(s: &Selection) -> Result<bool> {
    let (c, _store) = registry::open(&s.provider, false)?;
    let list = effective_presets(&c, s)?;
    Ok(list.iter().any(|(_, p)| p.vram_gb > 0))
}

pub(super) fn new_instance_plan(g: &Globals, s: &Selection) -> Result<(u32, bool)> {
    let (c, store) = registry::open(&s.provider, false)?;
    let list = effective_presets(&c, s)?;
    let (_plan, count) = preflight(s, &g.session_name(), &c, &store)?;
    Ok((count, list.first().is_some_and(|(_, p)| !p.volume_id.is_empty())))
}

pub(super) fn estimate(g: &Globals, s: &Selection) -> Result<Value> {
    let (c, store) = registry::open(&s.provider, false)?;
    let list = effective_presets(&c, s)?;
    let (first_name, preset) = list.first().context("empty preset list")?;
    let (plan, count) = preflight(s, &g.session_name(), &c, &store)?;
    let preset_names: Vec<&str> = list.iter().map(|(n, _)| n.as_str()).collect();
    let mut out = json!({
        "dry_run": true,
        "provider": s.provider,
        "preset": if preset_names.len() == 1 { first_name.clone() } else { preset_names.join(",") },
        "presets": preset_names,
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

/// Minimal broker operations used by `retire` / `reconcile` so cleanup can be
/// exercised deterministically in unit and Tear tests without duplicating logic.
pub trait BrokerOps {
    fn inspect(&self, invite: &str) -> Result<String>;
    fn revoke(&self, invite: &str) -> Result<()>;
    fn report_health(&self, invite: &str, verdict: &str);
}

/// Minimal provider operations used by `destroy` / `reconcile`.
pub trait ProviderOps {
    fn list(&self, namespace: &str, tag: &str) -> Result<Vec<String>>;
    fn status(&self, namespace: &str, id: &str, tag: &str) -> Result<Presence>;
    fn terminate(&self, namespace: &str, id: &str) -> Result<()>;
    fn health(&self, namespace: &str, id: &str, tag: &str) -> Option<super::adapter::Health>;
    fn validate_recovered_id(&self, id: &str) -> Result<()>;
}

struct DaemonBroker<'a>(&'a Globals);

impl BrokerOps for DaemonBroker<'_> {
    fn inspect(&self, invite: &str) -> Result<String> {
        inspect(self.0, invite)
    }
    fn revoke(&self, invite: &str) -> Result<()> {
        admin(self.0, &["revoke", invite]).map(|_| ())
    }
    fn report_health(&self, invite: &str, verdict: &str) {
        let _ = admin(self.0, &["health", invite, verdict]);
    }
}

struct LiveProvider<'a>(&'a Config);

impl ProviderOps for LiveProvider<'_> {
    fn list(&self, namespace: &str, tag: &str) -> Result<Vec<String>> {
        api(self.0)?.list(namespace, tag)
    }
    fn status(&self, namespace: &str, id: &str, tag: &str) -> Result<Presence> {
        api(self.0)?.status(namespace, id, tag)
    }
    fn terminate(&self, namespace: &str, id: &str) -> Result<()> {
        api(self.0)?.terminate(namespace, id)
    }
    fn health(&self, namespace: &str, id: &str, tag: &str) -> Option<super::adapter::Health> {
        api(self.0).ok().map(|c| c.health(namespace, id, tag))
    }
    fn validate_recovered_id(&self, id: &str) -> Result<()> {
        ensure!(
            !id.contains(key(&self.0.api_key_env)?),
            "invalid recovered ID"
        );
        Ok(())
    }
}

/// Check whether a live process currently holds `<tag>.use` without creating
/// a new lock file when none exists.
fn use_lock_held(store: &Store, tag: &str) -> Result<bool> {
    let path = store.directory().join(format!("{tag}.use"));
    if !path.exists() && !path.is_symlink() {
        return Ok(false);
    }
    Ok(lock_file(&path)?.is_none())
}

/// Remove `<tag>.use` only when it exists and no live process holds it.
fn remove_unheld_use_lock(store: &Store, tag: &str) {
    let path = store.directory().join(format!("{tag}.use"));
    if !path.exists() && !path.is_symlink() {
        return;
    }
    if let Ok(Some(guard)) = lock_file(&path) {
        let _ = std::fs::remove_file(&path);
        drop(guard);
    }
}

/// Remove any orphaned, unheld `ba-<provider_id>-*.use` lock files left behind
/// by cleared or aborted reservations belonging to this provider.
fn prune_orphaned_use_locks(store: &Store) {
    let prefix = format!("ba-{}-", store.ledger.provider_id);
    let Ok(entries) = std::fs::read_dir(store.directory()) else {
        return;
    };
    for entry in entries.flatten() {
        let name = entry.file_name();
        let Some(name) = name.to_str() else {
            continue;
        };
        let Some(tag) = name.strip_suffix(".use") else {
            continue;
        };
        if !tag.starts_with(&prefix) {
            continue;
        }
        if store.ledger.instances.iter().any(|r| r.tag == tag) {
            continue;
        }
        remove_unheld_use_lock(store, tag);
    }
}

/// Whether a broker revocation error definitively confirms the grant/invite or
/// its owning session is already absent (making grant cleanup idempotent).
fn is_grant_absent_error(err: &anyhow::Error) -> bool {
    let lower = format!("{err:#}").to_ascii_lowercase();
    if lower.contains("spawning ba-daemon") || lower.contains("command not found") {
        return false;
    }
    [
        "unknown worker or invite",
        "unknown invite",
        "invite not found",
        "grant not found",
        "already revoked",
        "session no longer exists",
        "unknown session",
        "not found",
    ]
    .iter()
    .any(|needle| lower.contains(needle))
}

/// Confirm that `invite` is no longer held by the Home broker, treating
/// already-gone, not-found, already-revoked, and missing-session responses as
/// idempotently clean while preserving genuine broker/transport errors.
fn revoke_grant(broker: &dyn BrokerOps, invite: &str) -> Result<()> {
    match broker.inspect(invite) {
        Ok(state) if state == "gone" => Ok(()),
        Ok(_) => match broker.revoke(invite) {
            Ok(()) => Ok(()),
            Err(rev_err) if is_grant_absent_error(&rev_err) => Ok(()),
            Err(rev_err) => {
                // The invite may have expired or been revoked concurrently
                // between inspect and revoke (live broker returns Rejected).
                if broker.inspect(invite).is_ok_and(|s| s == "gone") {
                    Ok(())
                } else {
                    Err(rev_err).context(format!("broker revoke for invite {invite}"))
                }
            }
        },
        Err(insp_err) => match broker.revoke(invite) {
            Ok(()) => Ok(()),
            Err(rev_err) if is_grant_absent_error(&rev_err) => Ok(()),
            Err(rev_err) => bail!(
                "broker inspect for invite {invite} failed ({insp_err:#}); revoke failed ({rev_err:#})"
            ),
        },
    }
}

enum DestroyOutcome {
    Confirmed,
    Pending(String),
}

fn destroy_with(
    provider: &dyn ProviderOps,
    ns: &str,
    store: &mut Store,
    row: &Instance,
    explicit: bool,
    now: u64,
) -> Result<DestroyOutcome> {
    let listing = provider.list(ns, &row.tag);
    // Pagination or a temporary list failure cannot prevent us from issuing
    // a verified delete for an ID we already know. Keep the liability until
    // the complete list is available to rule out a second matching instance.
    let (mut ids, list_err) = match listing {
        Ok(ids) => (ids, None),
        Err(err) => (Vec::new(), Some(err)),
    };
    let complete = list_err.is_none();
    let listed = ids.len();
    if let Some(id) = &row.id
        && !ids.contains(id)
    {
        ids.push(id.clone());
    }
    if ids.is_empty() {
        if let Some(err) = list_err {
            return Err(err).context(format!("provider list failed for tag {}", row.tag));
        }
        // Unacknowledged create (id: None) and the provider returned a complete
        // empty listing (0 live pods matching tag). Never clear while a live
        // process still holds <tag>.use. An explicit operator reconcile/down
        // clears immediately once confirmed absent; automatic background/acquire
        // checks wait out BOOT_S (matching settled()) so an in-flight indexing
        // delay cannot trigger a duplicate POST right after a lost response.
        if use_lock_held(store, &row.tag)? {
            return Ok(DestroyOutcome::Pending(
                "unacknowledged reservation still has an active .use lock".to_owned(),
            ));
        }
        let age = now.saturating_sub(row.started_at);
        let past_grace =
            age >= BOOT_S || (row.expires_at != 0 && now >= row.expires_at.saturating_add(120));
        if explicit || past_grace {
            return Ok(DestroyOutcome::Confirmed);
        }
        return Ok(DestroyOutcome::Pending(format!(
            "unacknowledged create (id=null) absent from provider list; waiting {}s indexing grace (run ba farm reconcile to clear now)",
            BOOT_S.saturating_sub(age)
        )));
    }
    let mut pending_reasons = Vec::new();
    if let Some(err) = list_err {
        pending_reasons.push(format!("initial provider list failed: {err:#}"));
    }
    let mut done = complete;
    for (index, id) in ids.into_iter().enumerate() {
        let status = provider
            .status(ns, &id, &row.tag)
            .with_context(|| format!("provider status failed for {id}"))?;
        if status == Presence::Live {
            if row.id.is_none() || !row.observed_live {
                provider.validate_recovered_id(&id)?;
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
            provider
                .terminate(ns, &id)
                .with_context(|| format!("provider terminate failed for {id}"))?;
            let after = provider
                .status(ns, &id, &row.tag)
                .with_context(|| format!("provider post-terminate status failed for {id}"))?;
            if after == Presence::Live {
                done = false;
                pending_reasons.push(format!("instance {id} still live after terminate"));
            }
        } else {
            let age = now.saturating_sub(row.started_at);
            if !settled(status, index < listed, row.observed_live, age) {
                done = false;
                pending_reasons.push(format!(
                    "instance {id} not yet settled (status={status:?}, listed={}, observed_live={}, age={age}s)",
                    index < listed,
                    row.observed_live
                ));
            }
        }
    }
    if !done {
        return Ok(DestroyOutcome::Pending(pending_reasons.join(", ")));
    }
    // Always confirm against a fresh, complete list. Even an initially empty
    // list can be stale: a known ID may have returned Live and triggered DELETE.
    let remaining = provider
        .list(ns, &row.tag)
        .with_context(|| format!("provider confirmation list failed for tag {}", row.tag))?;
    if !remaining.is_empty() {
        return Ok(DestroyOutcome::Pending(format!(
            "provider still lists matching instance(s): {}",
            remaining.join(", ")
        )));
    }
    Ok(DestroyOutcome::Confirmed)
}

fn retire(g: &Globals, store: &mut Store, c: &Config, tag: &str) -> Result<()> {
    retire_with(
        &DaemonBroker(g),
        &LiveProvider(c),
        &c.namespace,
        store,
        tag,
        false,
        now_secs(),
    )
}

fn retire_with(
    broker: &dyn BrokerOps,
    provider: &dyn ProviderOps,
    ns: &str,
    store: &mut Store,
    tag: &str,
    explicit: bool,
    now: u64,
) -> Result<()> {
    let Some(row) = store.ledger.instances.iter_mut().find(|r| r.tag == tag) else {
        remove_unheld_use_lock(store, tag);
        return Ok(());
    };
    row.retiring = true;
    let row = row.clone();
    store.save()?;
    let revoke_res = revoke_grant(broker, &row.invite);
    // Loss of contact with the broker must not prevent an independent API delete.
    let destroy_res = destroy_with(provider, ns, store, &row, explicit, now);
    let mut reasons = Vec::new();
    if let Err(err) = revoke_res {
        reasons.push(format!("grant cleanup failed: {err:#}"));
    }
    match destroy_res {
        Ok(DestroyOutcome::Confirmed) => {}
        Ok(DestroyOutcome::Pending(why)) => reasons.push(why),
        Err(err) => reasons.push(format!("provider cleanup failed: {err:#}")),
    }
    ensure!(
        reasons.is_empty(),
        "cloud termination still pending for {tag}: {}; run ba farm reconcile",
        reasons.join("; ")
    );
    store.ledger.release(tag, now)?;
    store.save()?;
    remove_unheld_use_lock(store, tag);
    Ok(())
}

fn reconcile(g: &Globals, store: &mut Store, c: &Config, all: bool, live: bool) -> Result<()> {
    reconcile_with(
        &DaemonBroker(g),
        &LiveProvider(c),
        &c.namespace,
        store,
        all,
        live,
        false,
        &now_secs,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn reconcile_with(
    broker: &dyn BrokerOps,
    provider: &dyn ProviderOps,
    ns: &str,
    store: &mut Store,
    all: bool,
    live: bool,
    explicit: bool,
    now_fn: &dyn Fn() -> u64,
) -> Result<()> {
    let mut failures = Vec::new();
    for row in store.ledger.instances.clone() {
        let now = now_fn();
        // Never kill an actively progressing (busy or locally claimed) pod due
        // to an arbitrary wall-clock lifetime ceiling: active pods are governed
        // strictly by progress-based liveness, idle_shutdown_s (when idle), and
        // explicit cost caps (--max-usd / --max-total-usd / --max-usd-per-hour).
        let mut remove = all
            || row.retiring
            || row.id.is_none()
            || now < row.last_active;
        if !remove {
            match broker.inspect(&row.invite).as_deref() {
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
                        && let Some(verdict) = provider.health(ns, id, &row.tag)
                    {
                        broker.report_health(&row.invite, verdict.as_str());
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
                Err(err) => {
                    // An inaccessible broker is not a confirmed lost grant.
                    failures.push(format!(
                        "{}: broker inspect for invite {} failed: {err:#}",
                        row.tag, row.invite
                    ));
                    remove = row.due(now) && claim(store, &row)?.is_some();
                }
            }
        }
        if live
            && !remove
            && let Some(id) = &row.id
        {
            match provider.status(ns, id, &row.tag) {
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
                    failures.push(format!(
                        "{}: instance {id} missing before first live poll (age {}s < {BOOT_S}s)",
                        row.tag,
                        now.saturating_sub(row.started_at)
                    ));
                }
                Ok(Presence::Missing | Presence::Terminal) => remove = true,
                Err(err) => failures.push(format!(
                    "{}: provider status for {id} failed: {err:#}",
                    row.tag
                )),
            }
        }
        if remove
            && let Err(err) = retire_with(broker, provider, ns, store, &row.tag, explicit, now_fn())
        {
            failures.push(format!("{}: {err:#}", row.tag));
        }
    }
    prune_orphaned_use_locks(store);
    ensure!(
        failures.is_empty(),
        "provider or grant cleanup unconfirmed; reservations retained, run ba farm reconcile ({})",
        failures.join("; ")
    );
    Ok(())
}

pub(super) fn control(g: &Globals, name: &str, verb: &str) -> Result<Value> {
    let (c, mut store) = registry::open(name, verb != "status")?;
    if verb != "status" {
        if !store.ledger.instances.is_empty() {
            // A failed restart must not prevent the operator from returning machines.
            let watcher = start_watcher(g, name, &c);
            reconcile_with(
                &DaemonBroker(g),
                &LiveProvider(&c),
                &c.namespace,
                &mut store,
                verb == "down",
                true,
                true,
                &now_secs,
            )?;
            if !store.ledger.instances.is_empty() {
                watcher?;
            }
        } else {
            prune_orphaned_use_locks(&store);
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
pub(crate) struct Lease<'a> {
    globals: &'a Globals,
    provider: String,
    pub(super) ids: Vec<String>,
    pub(super) presets: Vec<String>,
    claims: Vec<File>,
    created: Vec<String>,
    committed: bool,
    keep: u64,
}
impl Lease<'_> {
    pub(super) fn summary(&self) -> Value {
        let mut out = json!({
            "provider": self.provider,
            "created": self.created.len(),
            "reused": self.ids.len().saturating_sub(self.created.len()),
            "invites": self.ids,
        });
        if !self.presets.is_empty() {
            out["presets"] = json!(self.presets);
        }
        out
    }
    fn drop_dead(&mut self, dead: &[(String, String)]) {
        if dead.is_empty() {
            return;
        }
        let is_dead = |id: &str| dead.iter().any(|(d, _)| d == id);
        // Hold the provider's exclusive ledger lock before releasing dead
        // `.use` flock handles so cleanup cannot race a peer claim or reap.
        let opened = registry::open(&self.provider, true);
        let mut i = 0;
        while i < self.ids.len() {
            if is_dead(&self.ids[i]) {
                self.ids.remove(i);
                if i < self.claims.len() {
                    self.claims.remove(i);
                }
            } else {
                i += 1;
            }
        }
        let Ok((c, mut store)) = opened else {
            eprintln!(
                "warning: could not open provider '{}' ledger to retire dropped worker(s); run ba farm reconcile",
                self.provider
            );
            return;
        };
        let tags: Vec<String> = store
            .ledger
            .instances
            .iter()
            .filter(|row| is_dead(&row.invite))
            .map(|row| row.tag.clone())
            .collect();
        self.created.retain(|tag| !tags.contains(tag));
        for tag in tags {
            if let Err(err) = retire(self.globals, &mut store, &c, &tag) {
                eprintln!("warning: failed to retire dropped cloud worker {tag}: {err:#}");
            }
        }
    }
    fn finish(&mut self) -> Result<()> {
        let (c, mut store) = registry::open(&self.provider, true)?;
        self.finish_with(
            &DaemonBroker(self.globals),
            &LiveProvider(&c),
            &c.namespace,
            &mut store,
            now_secs(),
        )
    }
    fn finish_with(
        &mut self,
        broker: &dyn BrokerOps,
        provider: &dyn ProviderOps,
        ns: &str,
        store: &mut Store,
        now: u64,
    ) -> Result<()> {
        let mut tags = Vec::new();
        for row in &mut store.ledger.instances {
            if !self.ids.contains(&row.invite) {
                continue;
            }
            if !self.committed {
                if self.created.contains(&row.tag) {
                    tags.push(row.tag.clone());
                }
            } else if self.keep == 0 {
                tags.push(row.tag.clone());
            } else {
                row.keep_warm_s = self.keep;
                row.touch(now);
            }
        }
        store.ledger.updated_at = store.ledger.updated_at.max(now);
        store.save()?;
        // `store` still holds the exclusive ledger lock, so no peer can claim,
        // reuse or reap these rows mid-retire. Dropping our own `.use` flock
        // handles lets `retire_with` unlink `<tag>.use` and avoids self-blocking
        // `use_lock_held` in `destroy_with`.
        self.claims.clear();
        let mut failed = false;
        for tag in tags {
            if retire_with(broker, provider, ns, store, &tag, false, now).is_err() {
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

pub(super) fn acquire<'a>(g: &'a Globals, s: &Selection, render: bool) -> Result<Lease<'a>> {
    acquire_inner(g, s, render, None, false)
}

/// Best-effort acquisition used when scaling out extra render workers after a
/// single-pod `remote_run` has already succeeded: keeps whatever subset of
/// `s.count` can be provisioned (including 0) instead of aborting the batch.
pub(super) fn acquire_partial<'a>(g: &'a Globals, s: &Selection, render: bool) -> Result<Lease<'a>> {
    acquire_inner(g, s, render, None, true)
}

fn acquire_inner<'a>(
    g: &'a Globals,
    s: &Selection,
    render: bool,
    cancel: Option<&std::sync::atomic::AtomicBool>,
    allow_partial: bool,
) -> Result<Lease<'a>> {
    let mut lease = Lease {
        globals: g,
        provider: s.provider.clone(),
        ids: Vec::new(),
        presets: Vec::new(),
        claims: Vec::new(),
        created: Vec::new(),
        committed: false,
        keep: 0,
    };
    let session = g.session_name();
    {
        // Declared after the lease so rollback always runs after this lock is released.
        let (c, mut store) = registry::open(&s.provider, true)?;
        if !allow_partial && let Err(error) = preflight(s, &session, &c, &store) {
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
        let ordered_presets = effective_presets(&c, s)?;
        let preset_names: Vec<String> = ordered_presets.iter().map(|(n, _)| n.clone()).collect();
        start_watcher(g, &s.provider, &c)?;
        reconcile(g, &mut store, &c, false, true)?;
        let mut gone = Vec::new();
        let candidates = reuse::reusable(
            &store.ledger.instances,
            &session,
            &preset_names,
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
        let keep_warm_s = s
            .keep
            .unwrap_or(if render { 0 } else { c.limits.idle_shutdown_s });
        ensure!(
            render || keep_warm_s > 0,
            "farm up needs a positive idle duration"
        );
        lease.keep = keep_warm_s;
        let api = api(&c)?;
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

        // Ordered preset fallback: advance through user/provider preset order
        // monotonically whenever a preset hits stockout/capacity exhaustion so
        // partial fulfillment (e.g. 1x rtx5090 + 1x rtx4090) and full fallback
        // (0x rtx5090 -> 2x rtx4090) both complete fast with zero stalls.
        let mut preset_idx = 0usize;
        let mut cached_plans: Vec<Option<Vec<Vec<String>>>> = vec![None; ordered_presets.len()];
        let mut attempts_log: Vec<(String, String)> = Vec::new();
        let mut provisioned_presets: Vec<String> = Vec::new();
        while !batch.pending.is_empty() {
            let mut created_one = false;
            while preset_idx < ordered_presets.len() {
                let (preset_name, preset) = &ordered_presets[preset_idx];
                let req = cost_for(s, &session, preset_name, &c, render, 1)?;
                let plan = match store.ledger.plan(policy, req) {
                    Ok(p) => p,
                    Err(err) => {
                        let msg = err.to_string();
                        attempts_log.push((preset_name.clone(), msg.clone()));
                        if preset_idx + 1 < ordered_presets.len() {
                            eprintln!(
                                "warning: preset_fallback provider={} from={} to={} reason={}",
                                s.provider,
                                preset_name,
                                ordered_presets[preset_idx + 1].0,
                                msg
                            );
                            preset_idx += 1;
                            continue;
                        }
                        break;
                    }
                };
                let quote = match api.quote(preset, &c.namespace) {
                    Ok(q) if q != 0 && q <= req.rate_micro => q,
                    Ok(q) => {
                        let msg = format!(
                            "live quote {q} micro-USD/h exceeds preset ceiling {} micro-USD/h",
                            req.rate_micro
                        );
                        attempts_log.push((preset_name.clone(), msg.clone()));
                        if preset_idx + 1 < ordered_presets.len() {
                            eprintln!(
                                "warning: preset_fallback provider={} from={} to={} reason={}",
                                s.provider,
                                preset_name,
                                ordered_presets[preset_idx + 1].0,
                                msg
                            );
                            preset_idx += 1;
                            continue;
                        }
                        break;
                    }
                    Err(err) => {
                        let msg = format!("{err:#}");
                        attempts_log.push((preset_name.clone(), msg.clone()));
                        if preset_idx + 1 < ordered_presets.len() {
                            eprintln!(
                                "warning: preset_fallback provider={} from={} to={} reason={}",
                                s.provider,
                                preset_name,
                                ordered_presets[preset_idx + 1].0,
                                msg
                            );
                            preset_idx += 1;
                            continue;
                        }
                        break;
                    }
                };
                let _ = quote;
                let retry_plans = if let Some(cached) = &cached_plans[preset_idx] {
                    cached.clone()
                } else {
                    let data_centers = api.resolve_data_centers(preset)?;
                    let fallback_dcs = if !data_centers.is_empty() && !preset.region.is_empty() {
                        expand_region_preference(&preset.region)
                            .map(|(_, dcs)| dcs)
                            .unwrap_or_default()
                    } else {
                        Vec::new()
                    };
                    let plans = if preset_idx + 1 < ordered_presets.len() {
                        // When a fallback preset is available, fail fast on
                        // stockout: try each distinct datacenter preference
                        // once without repeating 3x backoff on a depleted SKU.
                        let mut fast = vec![data_centers.clone()];
                        if preset.volume_id.is_empty() {
                            let extra: Vec<String> = fallback_dcs
                                .iter()
                                .filter(|dc| !data_centers.contains(dc))
                                .cloned()
                                .collect();
                            if !extra.is_empty() {
                                fast.push(extra);
                            }
                        }
                        fast
                    } else {
                        capacity_retry_plans(
                            &data_centers,
                            &fallback_dcs,
                            preset.volume_id.is_empty(),
                        )
                    };
                    cached_plans[preset_idx] = Some(plans.clone());
                    plans
                };
                let ticket_id = batch
                    .pending
                    .last()
                    .context("missing batch invitation")?
                    .id
                    .clone();
                ensure!(
                    inspect(g, &ticket_id)? == "pending",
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
                    &ticket_id,
                )?;
                lease.ids.push(ticket_id.clone());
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
                let expires_at = row.expires_at;
                let token = batch
                    .pending
                    .last()
                    .context("missing batch invitation")?
                    .token
                    .clone();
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
                            token: &token,
                            expires_at,
                            lifetime_s: policy.max_lifetime_s,
                            budget_micro: plan.unit_micro,
                        };
                        api.create(&launch)
                    },
                    thread::sleep,
                )
                .context("create unconfirmed; reserved for reconciliation")?;
                match outcome {
                    Creation::Accepted {
                        id,
                        observed_live,
                        rate_micro,
                    } => {
                        let ticket = batch.pending.pop().context("missing batch invitation")?;
                        ensure!(
                            !id.contains(&ticket.token) && !id.contains(key(&c.api_key_env)?),
                            "invalid provider identity"
                        );
                        let row = store.ledger.instances.last_mut().unwrap();
                        row.id = Some(id);
                        row.observed_live = observed_live;
                        row.actual_rate_micro = rate_micro;
                        store.save()?;
                        provisioned_presets.push(preset_name.clone());
                        created_one = true;
                        break;
                    }
                    Creation::Refused { code, detail } => {
                        // Cleanly undo this uncreated reservation while keeping
                        // any earlier pods and the unused invite ticket intact
                        // if we can advance to the next fallback preset.
                        store.ledger.instances.pop();
                        store.save()?;
                        lease.claims.pop();
                        lease.ids.pop();
                        lease.created.pop();
                        let _ = std::fs::remove_file(store.directory().join(format!("{tag}.use")));
                        let refusal_msg = format_refusal(code, detail.as_deref());
                        attempts_log.push((preset_name.clone(), refusal_msg.clone()));
                        if preset_idx + 1 < ordered_presets.len()
                            && is_preset_fallback_refusal(code, detail.as_deref())
                        {
                            eprintln!(
                                "warning: preset_fallback provider={} from={} to={} reason={}",
                                s.provider,
                                preset_name,
                                ordered_presets[preset_idx + 1].0,
                                refusal_msg
                            );
                            preset_idx += 1;
                            continue;
                        }
                        if let Some(ticket) = batch.pending.pop() {
                            admin(g, &["revoke", &ticket.id])?;
                        }
                        if allow_partial {
                            break;
                        }
                        if ordered_presets.len() > 1 {
                            let summary = attempts_log
                                .iter()
                                .map(|(p, e)| format!("{p}: {e}"))
                                .collect::<Vec<_>>()
                                .join("; ");
                            bail!(
                                "all requested presets exhausted for provider '{}': {summary}",
                                s.provider
                            );
                        }
                        bail!("{refusal_msg}");
                    }
                }
            }
            if !created_one {
                let summary = attempts_log
                    .iter()
                    .map(|(p, e)| format!("{p}: {e}"))
                    .collect::<Vec<_>>()
                    .join("; ");
                if allow_partial {
                    eprintln!(
                        "warning: partial cloud scale-out for provider '{}' ({}/{}): {summary}",
                        s.provider,
                        lease.ids.len(),
                        s.count
                    );
                    break;
                }
                if ordered_presets.len() > 1 {
                    bail!(
                        "all requested presets exhausted for provider '{}': {summary}",
                        s.provider
                    );
                }
                bail!("{summary}");
            }
        }
        lease.presets = provisioned_presets;
    }
    if lease.ids.is_empty() && allow_partial {
        lease.committed = true;
        return Ok(lease);
    }
    let outcome = await_ready_cancellable(g, &lease.ids, cancel)?;
    if !outcome.dead.is_empty() {
        eprintln!(
            "warning: dropping {} unavailable cloud worker(s), continuing with {}: {}",
            outcome.dead.len(),
            outcome.ready.len(),
            format_dead(&outcome.dead)
        );
        lease.drop_dead(&outcome.dead);
    }
    lease.committed = true;
    Ok(lease)
}

/// Internal Home-broker helper (`ba farm __lease`): acquires or reuses pods on
/// Home's single authoritative ledger, prints `READY <image> <reused> <ids>\n`,
/// and holds the lease until stdin delivers `1` (commit / honour keep-warm) or
/// `0`/EOF (abort and retire newly created pods).
pub(super) fn hold_lease(g: &Globals, s: &Selection) -> Result<()> {
    use std::sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
        mpsc,
    };
    let cancel = Arc::new(AtomicBool::new(false));
    let (tx, rx) = mpsc::sync_channel::<bool>(1);
    let cancel_watch = cancel.clone();
    thread::spawn(move || {
        let mut byte = [0u8; 1];
        let committed = match std::io::stdin().read_exact(&mut byte) {
            Ok(()) => byte[0] == b'1',
            Err(_) => false,
        };
        if !committed {
            cancel_watch.store(true, Ordering::Release);
        }
        let _ = tx.send(committed);
    });
    let image = match &s.image {
        Some(img) => img.clone(),
        None => registry::open(&s.provider, false)?.0.image,
    };
    let mut lease = acquire_inner(g, s, true, Some(&cancel), false)?;
    let reused = lease.ids.len().saturating_sub(lease.created.len());
    {
        let mut out = std::io::stdout().lock();
        writeln!(out, "READY {image} {reused} {}", lease.ids.join(","))?;
        out.flush()?;
    }
    let committed = rx.recv().unwrap_or(false);
    lease.committed = committed;
    let res = lease.finish();
    // Prevent `Drop` from running `finish()` a second time.
    lease.ids.clear();
    res
}

#[derive(Debug, PartialEq, Eq)]
struct ReadyOutcome {
    ready: Vec<String>,
    dead: Vec<(String, String)>,
}

fn format_dead(dead: &[(String, String)]) -> String {
    dead.iter()
        .map(|(id, reason)| format!("{id} ({reason})"))
        .collect::<Vec<_>>()
        .join(", ")
}

fn await_ready(g: &Globals, ids: &[String]) -> Result<ReadyOutcome> {
    await_ready_cancellable(g, ids, None)
}

fn await_ready_cancellable(
    g: &Globals,
    ids: &[String],
    cancel: Option<&std::sync::atomic::AtomicBool>,
) -> Result<ReadyOutcome> {
    let started = Instant::now();
    await_ready_with(
        ids,
        cancel,
        Duration::from_secs(BOOT_S),
        || started.elapsed(),
        |id| inspect(g, id),
        thread::sleep,
    )
}

fn await_ready_with(
    ids: &[String],
    cancel: Option<&std::sync::atomic::AtomicBool>,
    timeout: Duration,
    mut elapsed: impl FnMut() -> Duration,
    mut inspect_fn: impl FnMut(&str) -> Result<String>,
    mut sleep_fn: impl FnMut(Duration),
) -> Result<ReadyOutcome> {
    let mut dead: Vec<(String, String)> = Vec::new();
    loop {
        if cancel.is_some_and(|c| c.load(std::sync::atomic::Ordering::Acquire)) {
            bail!("cloud lease cancelled while waiting for worker readiness");
        }
        let mut ready = Vec::new();
        let mut pending = Vec::new();
        for id in ids {
            if dead.iter().any(|(d, _)| d == id) {
                continue;
            }
            let state = inspect_fn(id)?;
            match state.as_str() {
                "idle" => ready.push(id.clone()),
                s if reuse::rank(s).is_some() => pending.push((id.clone(), s.to_owned())),
                other => dead.push((id.clone(), format!("state={other}"))),
            }
        }
        if pending.is_empty() {
            if !ready.is_empty() {
                return Ok(ReadyOutcome { ready, dead });
            }
            bail!(
                "all cloud workers disappeared or became unavailable: {}",
                format_dead(&dead)
            );
        }
        if elapsed() >= timeout {
            for (id, state) in pending {
                dead.push((id, format!("timed out in state={state}")));
            }
            if !ready.is_empty() {
                return Ok(ReadyOutcome { ready, dead });
            }
            bail!(
                "cloud worker readiness timed out; check relay, ABI, GPU and sandbox ({})",
                format_dead(&dead)
            );
        }
        sleep_fn(Duration::from_millis(350));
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
            actual_rate_micro: None,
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
                        rate_micro: None,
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
                        rate_micro: None,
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
                        rate_micro: None,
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

    struct MockBroker {
        inspect_reply: std::cell::RefCell<Vec<std::result::Result<String, String>>>,
        revoke_reply: std::result::Result<(), String>,
    }

    impl BrokerOps for MockBroker {
        fn inspect(&self, _invite: &str) -> Result<String> {
            let mut q = self.inspect_reply.borrow_mut();
            let next = if q.len() > 1 {
                q.remove(0)
            } else {
                q.first().cloned().unwrap_or_else(|| Ok("gone".into()))
            };
            next.map_err(anyhow::Error::msg)
        }
        fn revoke(&self, _invite: &str) -> Result<()> {
            self.revoke_reply.clone().map_err(anyhow::Error::msg)
        }
        fn report_health(&self, _invite: &str, _verdict: &str) {}
    }

    struct MockProvider {
        list_reply: std::result::Result<Vec<String>, String>,
    }

    impl ProviderOps for MockProvider {
        fn list(&self, _ns: &str, _tag: &str) -> Result<Vec<String>> {
            self.list_reply.clone().map_err(anyhow::Error::msg)
        }
        fn status(&self, _ns: &str, _id: &str, _tag: &str) -> Result<Presence> {
            Ok(Presence::Missing)
        }
        fn terminate(&self, _ns: &str, _id: &str) -> Result<()> {
            Ok(())
        }
        fn health(&self, _ns: &str, _id: &str, _tag: &str) -> Option<super::super::adapter::Health> {
            None
        }
        fn validate_recovered_id(&self, _id: &str) -> Result<()> {
            Ok(())
        }
    }

    fn wedged_row(provider_id: &str) -> Instance {
        // Matches the exact production wedged ledger entry:
        // id: null, observed_live: false, retiring: true, session: p2b-cloud-half.
        Instance {
            tag: format!("ba-{provider_id}-86e75275a3b5f2ef"),
            invite: "ddce95b96b15ffbcd294c67af185f500".into(),
            id: None,
            observed_live: false,
            recovered: false,
            preset: "rtx5090".into(),
            session: "p2b-cloud-half".into(),
            rate_micro: 2_500_000,
            actual_rate_micro: None,
            started_at: 1_798_332_798,
            last_active: 1_798_332_798,
            keep_warm_s: 0,
            keep_warm_until: 1_798_332_798,
            expires_at: 1_798_336_398,
            retiring: true,
            reserved_micro: 2_583_334,
        }
    }

    #[test]
    fn explicit_reconcile_unwedges_dead_null_id_reservation_and_removes_use_lock() {
        for (inspect_seq, revoke_res) in [
            (vec![Ok("gone".into())], Err("unknown worker or invite".into())),
            (
                vec![Ok("pending".into())],
                Err("unknown worker or invite".into()),
            ),
            (
                vec![Ok("pending".into())],
                Err("invite already revoked".into()),
            ),
            (
                vec![Ok("pending".into())],
                Err("session no longer exists".into()),
            ),
            // Concurrent expiry between inspect ("pending") and revoke (Rejected) -> re-inspect ("gone").
            (
                vec![Ok("pending".into()), Ok("gone".into())],
                Err("worker request refused; check the identity, grant and invite expiry".into()),
            ),
            (
                vec![Err("broker offline".into())],
                Err("unknown worker or invite".into()),
            ),
        ] {
            let dir = tempfile::tempdir().unwrap();
            let mut store = Store::open(dir.path(), "studio").unwrap();
            let pid = store.ledger.provider_id.clone();
            let row = wedged_row(&pid);
            let tag = row.tag.clone();
            store.ledger.spent_micro = 11_900_008;
            store.ledger.updated_at = 1_798_332_823;
            store.ledger.instances.push(row);
            store.save().unwrap();

            // Orphaned unheld <tag>.use lock file + another orphaned lock for same provider.
            let use_path = store.directory().join(format!("{tag}.use"));
            std::fs::write(&use_path, b"").unwrap();
            let stale_use = store
                .directory()
                .join(format!("ba-{pid}-0000000000000001.use"));
            std::fs::write(&stale_use, b"").unwrap();
            // Another provider's .use file must remain untouched.
            let other_use = store
                .directory()
                .join("ba-ffffffffffff-0000000000000002.use");
            std::fs::write(&other_use, b"").unwrap();

            let broker = MockBroker {
                inspect_reply: std::cell::RefCell::new(inspect_seq),
                revoke_reply: revoke_res,
            };
            let provider = MockProvider {
                list_reply: Ok(Vec::new()),
            };
            // Only 25s after started_at (nearly an hour before expires_at!).
            reconcile_with(
                &broker,
                &provider,
                "studio",
                &mut store,
                false,
                true,
                true,
                &|| 1_798_332_823,
            )
            .expect("explicit reconcile must unwedge dead id=null reservation");
            assert!(store.ledger.instances.is_empty());
            assert!(!use_path.exists(), "cleared tag .use lock must be removed");
            assert!(!stale_use.exists(), "orphaned .use lock must be removed");
            assert!(other_use.exists(), "other provider .use lock must stay");
        }
    }

    #[test]
    fn automatic_reconcile_respects_boot_grace_then_clears_and_reports_exact_errors() {
        let dir = tempfile::tempdir().unwrap();
        let mut store = Store::open(dir.path(), "studio").unwrap();
        let pid = store.ledger.provider_id.clone();
        let row = wedged_row(&pid);
        let tag = row.tag.clone();
        let started = row.started_at;
        store.ledger.updated_at = started + 5;
        store.ledger.instances.push(row);
        store.save().unwrap();

        let broker = MockBroker {
            inspect_reply: std::cell::RefCell::new(vec![Ok("gone".into())]),
            revoke_reply: Ok(()),
        };
        let empty_provider = MockProvider {
            list_reply: Ok(Vec::new()),
        };

        // 1. Automatic (non-explicit) reconcile within BOOT_S retains the row so
        //    a lost-response create cannot be duplicated during indexing delay.
        let err = reconcile_with(
            &broker,
            &empty_provider,
            "studio",
            &mut store,
            false,
            true,
            false,
            &|| started + 10,
        )
        .unwrap_err();
        assert!(err.to_string().contains(&tag), "{err}");
        assert_eq!(store.ledger.instances.len(), 1);

        // 2. Genuine transient provider API error retains the row and surfaces
        //    the exact pod tag and API error.
        let down_provider = MockProvider {
            list_reply: Err("HTTP 503: upstream RunPod API timeout".into()),
        };
        let err = reconcile_with(
            &broker,
            &down_provider,
            "studio",
            &mut store,
            false,
            true,
            true,
            &|| started + 20,
        )
        .unwrap_err();
        let msg = err.to_string();
        assert!(msg.contains(&tag), "missing tag: {msg}");
        assert!(
            msg.contains("HTTP 503: upstream RunPod API timeout"),
            "missing API error: {msg}"
        );
        assert_eq!(store.ledger.instances.len(), 1);

        // 3. Genuine active broker error retains the row and surfaces exact cause.
        let bad_broker = MockBroker {
            inspect_reply: std::cell::RefCell::new(vec![Err("permission denied on admin.cap".into())]),
            revoke_reply: Err("permission denied on admin.cap".into()),
        };
        let err = reconcile_with(
            &bad_broker,
            &empty_provider,
            "studio",
            &mut store,
            false,
            true,
            true,
            &|| started + 20,
        )
        .unwrap_err();
        let msg = err.to_string();
        assert!(msg.contains(&tag), "missing tag: {msg}");
        assert!(
            msg.contains("permission denied on admin.cap"),
            "missing broker error: {msg}"
        );
        assert_eq!(store.ledger.instances.len(), 1);

        // 4. Held .use lock prevents clearing even during explicit reconcile.
        let use_path = store.directory().join(format!("{tag}.use"));
        let held = lock_file(&use_path).unwrap().expect("acquire .use lock");
        let err = reconcile_with(
            &broker,
            &empty_provider,
            "studio",
            &mut store,
            false,
            true,
            true,
            &|| started + BOOT_S + 10,
        )
        .unwrap_err();
        assert!(err.to_string().contains(".use lock"), "{err}");
        assert_eq!(store.ledger.instances.len(), 1);
        drop(held);

        // 5. Once BOOT_S elapses (well before expires_at = started + 3600) and
        //    .use is unheld, even automatic reaper reconcile clears it cleanly.
        reconcile_with(
            &broker,
            &empty_provider,
            "studio",
            &mut store,
            false,
            true,
            false,
            &|| started + BOOT_S,
        )
        .expect("reaper must clear dead id=null reservation after BOOT_S");
        assert!(store.ledger.instances.is_empty());
        assert!(!use_path.exists());
    }

    #[test]
    fn reconcile_keeps_unbounded_active_pod_alive_past_3600s_and_retires_when_idle() {
        use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
        let root = tempfile::tempdir().unwrap();
        let mut store = Store::open(root.path(), "runpod").unwrap();
        let limits = super::super::billing::Limits {
            max_instances: 2,
            max_hourly_micro: 10_000_000,
            max_total_micro: 50_000_000,
            idle_shutdown_s: 600,
            max_lifetime_s: 0,
        };
        let started = 1_800_000_000u64;
        let invite = "0123456789abcdef0123456789abcdef";
        let tag = store
            .ledger
            .reserve(
                limits,
                Request {
                    session: "fargo",
                    preset: "rtx5090",
                    rate_micro: 2_500_000,
                    count: 1,
                    keep_warm_s: 600,
                    now: started,
                    max_usd_micro: None,
                },
                invite,
            )
            .unwrap();
        store.ledger.instances[0].id = Some("pod-live-1".into());
        store.ledger.instances[0].observed_live = true;
        store.save().unwrap();

        struct BusyThenIdleBroker {
            busy: AtomicBool,
            revoked: AtomicUsize,
        }
        impl BrokerOps for BusyThenIdleBroker {
            fn inspect(&self, _invite: &str) -> Result<String> {
                Ok(if self.busy.load(Ordering::SeqCst) {
                    "busy".into()
                } else {
                    "idle".into()
                })
            }
            fn revoke(&self, _invite: &str) -> Result<()> {
                self.revoked.fetch_add(1, Ordering::SeqCst);
                Ok(())
            }
            fn report_health(&self, _invite: &str, _verdict: &str) {}
        }

        struct LiveThenGoneProvider {
            terminated: AtomicBool,
        }
        impl ProviderOps for LiveThenGoneProvider {
            fn list(&self, _ns: &str, _tag: &str) -> Result<Vec<String>> {
                Ok(if self.terminated.load(Ordering::SeqCst) {
                    Vec::new()
                } else {
                    vec!["pod-live-1".into()]
                })
            }
            fn status(&self, _ns: &str, _id: &str, _tag: &str) -> Result<Presence> {
                Ok(if self.terminated.load(Ordering::SeqCst) {
                    Presence::Terminal
                } else {
                    Presence::Live
                })
            }
            fn terminate(&self, _ns: &str, _id: &str) -> Result<()> {
                self.terminated.store(true, Ordering::SeqCst);
                Ok(())
            }
            fn health(&self, _ns: &str, _id: &str, _tag: &str) -> Option<super::super::adapter::Health> {
                Some(super::super::adapter::Health::Healthy)
            }
            fn validate_recovered_id(&self, _id: &str) -> Result<()> {
                Ok(())
            }
        }

        let broker = BusyThenIdleBroker {
            busy: AtomicBool::new(true),
            revoked: AtomicUsize::new(0),
        };
        let provider = LiveThenGoneProvider {
            terminated: AtomicBool::new(false),
        };
        // Actively rendering at 3,604 s and 10,800 s: never retired!
        for elapsed in [3_604u64, 7_200, 10_800] {
            reconcile_with(
                &broker,
                &provider,
                "",
                &mut store,
                false,
                true,
                false,
                &|| started + elapsed,
            )
            .unwrap();
            assert_eq!(store.ledger.instances.len(), 1);
            assert_eq!(store.ledger.instances[0].tag, tag);
            assert!(!provider.terminated.load(Ordering::SeqCst));
            assert_eq!(broker.revoked.load(Ordering::SeqCst), 0);
        }
        // Transitions to idle: stays warm until idle_shutdown_s elapses, then retires.
        broker.busy.store(false, Ordering::SeqCst);
        reconcile_with(
            &broker,
            &provider,
            "",
            &mut store,
            false,
            true,
            false,
            &|| started + 10_800 + 599,
        )
        .unwrap();
        assert_eq!(store.ledger.instances.len(), 1);
        reconcile_with(
            &broker,
            &provider,
            "",
            &mut store,
            false,
            true,
            false,
            &|| started + 10_800 + 600,
        )
        .unwrap();
        assert!(store.ledger.instances.is_empty());
        assert!(provider.terminated.load(Ordering::SeqCst));
        assert_eq!(broker.revoked.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn await_ready_drops_single_dead_pod_and_keeps_healthy_peers() {
        let ids: Vec<String> = ["pod-0", "pod-1", "pod-2", "pod-3"]
            .into_iter()
            .map(String::from)
            .collect();
        let mut polls: std::collections::HashMap<String, usize> = std::collections::HashMap::new();
        let outcome = await_ready_with(
            &ids,
            None,
            Duration::from_secs(BOOT_S),
            || Duration::from_secs(1),
            |id| {
                let n = polls.entry(id.to_owned()).or_insert(0);
                *n += 1;
                let state = match (id, *n) {
                    ("pod-2", _) => "gone",
                    ("pod-3", 1) => "pending",
                    _ => "idle",
                };
                Ok(state.to_owned())
            },
            |_| {},
        )
        .expect("3 healthy pods should succeed");
        assert_eq!(outcome.ready, vec!["pod-0", "pod-1", "pod-3"]);
        assert_eq!(outcome.dead, vec![("pod-2".to_owned(), "state=gone".to_owned())]);
        assert_eq!(polls["pod-2"], 1, "dead pod must not be re-polled");
    }

    #[test]
    fn await_ready_fails_with_all_ids_when_every_pod_disappears() {
        let ids: Vec<String> = ["pod-0", "pod-1", "pod-2", "pod-3"]
            .into_iter()
            .map(String::from)
            .collect();
        let err = await_ready_with(
            &ids,
            None,
            Duration::from_secs(BOOT_S),
            || Duration::from_secs(1),
            |_| Ok("gone".to_owned()),
            |_| {},
        )
        .expect_err("all 4 dead pods must fail");
        let msg = err.to_string();
        for id in &ids {
            assert!(msg.contains(id), "missing {id} in {msg}");
        }
        assert!(msg.contains("state=gone"), "missing reason in {msg}");
    }

    #[test]
    fn await_ready_timeout_keeps_ready_subset_and_fails_when_none_ready() {
        let ids: Vec<String> = ["pod-0", "pod-1", "pod-2", "pod-3"]
            .into_iter()
            .map(String::from)
            .collect();
        let outcome = await_ready_with(
            &ids,
            None,
            Duration::from_secs(BOOT_S),
            || Duration::from_secs(BOOT_S),
            |id| Ok(if id == "pod-1" { "pending" } else { "idle" }.to_owned()),
            |_| {},
        )
        .expect("3 idle pods should survive 1 stuck pod at timeout");
        assert_eq!(outcome.ready, vec!["pod-0", "pod-2", "pod-3"]);
        assert_eq!(
            outcome.dead,
            vec![("pod-1".to_owned(), "timed out in state=pending".to_owned())]
        );

        let err = await_ready_with(
            &ids,
            None,
            Duration::from_secs(BOOT_S),
            || Duration::from_secs(BOOT_S),
            |id| Ok(if id == "pod-0" { "gone" } else { "pending" }.to_owned()),
            |_| {},
        )
        .expect_err("0 idle pods at timeout must fail");
        let msg = err.to_string();
        assert!(msg.contains("pod-0 (state=gone)"), "{msg}");
        assert!(msg.contains("pod-1 (timed out in state=pending)"), "{msg}");
    }

    fn finish_fixture(unacknowledged: bool) -> (tempfile::TempDir, Store, Instance) {
        let dir = tempfile::tempdir().unwrap();
        let mut store = Store::open(dir.path(), "studio").unwrap();
        let pid = store.ledger.provider_id.clone();
        let mut row = wedged_row(&pid);
        row.retiring = false;
        if unacknowledged {
            row.id = None;
            row.observed_live = false;
        } else {
            row.id = Some("pod-1".into());
            row.observed_live = true;
        }
        store.ledger.updated_at = row.started_at;
        store.ledger.instances.push(row.clone());
        store.save().unwrap();
        (dir, store, row)
    }

    fn finish_lease<'a>(
        globals: &'a Globals,
        store: &Store,
        row: &Instance,
        committed: bool,
        keep: u64,
    ) -> Lease<'a> {
        Lease {
            globals,
            provider: "studio".to_owned(),
            ids: vec![row.invite.clone()],
            presets: Vec::new(),
            claims: vec![claim(store, row).unwrap().expect("acquire .use lock")],
            created: vec![row.tag.clone()],
            committed,
            keep,
        }
    }

    #[test]
    fn finish_with_releases_use_locks_under_the_ledger_lock() {
        let broker = MockBroker {
            inspect_reply: std::cell::RefCell::new(vec![Ok("gone".into())]),
            revoke_reply: Ok(()),
        };
        let provider = MockProvider {
            list_reply: Ok(Vec::new()),
        };
        let globals = Globals::default();

        // (a) Committed with keep=0 retires the worker and removes its .use lock.
        let (_dir_a, mut store_a, row_a) = finish_fixture(false);
        let tag_a = row_a.tag.clone();
        let now_a = row_a.started_at + 10;
        let mut lease_a = finish_lease(&globals, &store_a, &row_a, true, 0);
        lease_a
            .finish_with(&broker, &provider, "studio", &mut store_a, now_a)
            .unwrap();
        lease_a.ids.clear();
        assert!(store_a.ledger.instances.is_empty());
        assert!(!store_a.directory().join(format!("{tag_a}.use")).exists());

        // (b) Uncommitted create retires its created worker and removes .use.
        let (_dir_b, mut store_b, row_b) = finish_fixture(false);
        let tag_b = row_b.tag.clone();
        let now_b = row_b.started_at + 10;
        let mut lease_b = finish_lease(&globals, &store_b, &row_b, false, 0);
        lease_b
            .finish_with(&broker, &provider, "studio", &mut store_b, now_b)
            .unwrap();
        lease_b.ids.clear();
        assert!(store_b.ledger.instances.is_empty());
        assert!(!store_b.directory().join(format!("{tag_b}.use")).exists());

        // (c) Committed keep-warm retains the row but releases the .use lock.
        let (_dir_c, mut store_c, row_c) = finish_fixture(false);
        let tag_c = row_c.tag.clone();
        let now_c = row_c.started_at + 10;
        let mut lease_c = finish_lease(&globals, &store_c, &row_c, true, 300);
        lease_c
            .finish_with(&broker, &provider, "studio", &mut store_c, now_c)
            .unwrap();
        lease_c.ids.clear();
        assert_eq!(store_c.ledger.instances.len(), 1);
        assert_eq!(store_c.ledger.instances[0].keep_warm_s, 300);
        assert!(!use_lock_held(&store_c, &tag_c).unwrap());

        // (d) Unacknowledged create within BOOT_S stays pending (and retiring)
        // while its .use lock is released.
        let (_dir_d, mut store_d, row_d) = finish_fixture(true);
        let tag_d = row_d.tag.clone();
        let now_d = row_d.started_at + 10;
        let mut lease_d = finish_lease(&globals, &store_d, &row_d, false, 0);
        let err = lease_d
            .finish_with(&broker, &provider, "studio", &mut store_d, now_d)
            .unwrap_err();
        lease_d.ids.clear();
        assert_eq!(err.to_string(), "cloud termination pending");
        assert_eq!(store_d.ledger.instances.len(), 1);
        assert!(store_d.ledger.instances[0].retiring);
        assert!(!use_lock_held(&store_d, &tag_d).unwrap());
    }
}
